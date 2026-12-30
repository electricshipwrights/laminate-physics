#!/usr/bin/env python3
"""
64-bit Reference Oracle & Test/Fixture Generator for `lam_interfoam/interfoam.lam`:
3D Two-Phase Free-Surface Volume-of-Fluid (Van Leer TVD + Weller Interface Compression + MULES) +
Balanced-Force Variable-Density (833:1 Water/Air) Pressure-Poisson (`p_rgh`) +
Free-Surface-Damped Spalart-Allmaras URANS (`interFoam` PIMPLE Pipeline).

7 Progressive Milestones (1-to-1 with OpenFOAM `interFoam` + 2-Pass Zalesak-MULES + 3D CICSAM):
  1a. `@if1a_cicsam_limiters` <-> `alphaEqn.H` Pass 1 (Rhie-Chow face flux + 3D CICSAM/TVD/Weller + Zalesak R+, R- in `(p_prev, rhs)`)
  1b. `@if1b_cicsam_advance`  <-> `alphaEqn.H` Pass 2 (Symmetric Zalesak-limited VOF integration + sponge BC)
  2.  `@if2_mom_sa_predict`   <-> `UEqn.H` + `SpalartAllmaras.C` (3D momentum + Egorov-damped SA eddy viscosity)
  2b. `@if2_mom_les_predict`  <-> `UEqn.H` + `Vreman.C` (2nd-order Favre TVD-LW momentum + interface-damped Vreman SGS + Patankar harmonic viscosity)
  3.  `@if3_prgh_rhs_init`    <-> `pEqn.H` (`phiHbyA` + balanced-force `ghf * snGrad(rho)` divergence RHS)
  4.  `@if4_prgh_poisson`     <-> `p_rghEqn.solve()` (variable-density 833:1 Heavy-Ball elliptic Poisson sweep)
  5.  `@if5_vel_correct`      <-> `pEqn.H` velocity reconstruction (`U = U* - dt * beta_f * (grad p_rgh - gz_f grad rho)`)
  6.  `@if6_two_phase_forces` <-> `postProcessing/forces` (water volume, mixture KE/momentum, 3D craft pressure+viscous force)

Cell Layout (10 floats, balanced 2x2 pair tree):
  Cell = ( ((alpha, nu_t), (gz, bc)), ((u, (v, w)), (p_rgh, (p_prev, rhs))) )
"""
import json
import math
import os
import random
import struct
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IF_DIR = os.path.join(ROOT, "lam_interfoam")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lbm_sdf_py import (
    grid_pts_py,
    make_test_brick_and_craft,
    pack_foil3d,
    pack_pose,
    pack_two_level_dims,
    pack_two_level_geom,
    quat_to_rot_transpose,
    spalding_yplus_deriv_py,
    wall_tan_component_py,
)
from sdf_brick_py import sample_two_level_brick_py
from sdf_foil_py import eval_two_level_craft_py

RHO_A = 1.2
DRHO  = 998.8      # RHO_W = 1000.0 -> 833.33:1 water/air density ratio!
MU_A  = 1.8e-5
DMU   = 9.82e-4    # MU_W  = 1.0e-3
GRAV  = 9.81


def jint(n):
    return {"int": int(n)}


def jpair(a, b):
    return {"pair": [a, b]}


def j_dims(dims):
    nx, ny, nz = dims
    return jpair(jint(nx), jpair(jint(ny), jint(nz)))


def j_cfg(cfg):
    dt, dx, u_inf, c_alpha, omega_j, beta_hb = cfg
    return jpair(
        jpair(float(dt), float(dx)),
        jpair(jpair(float(u_inf), float(c_alpha)), jpair(float(omega_j), float(beta_hb))),
    )


def j_cell(c):
    alpha, nu_t, gz, bc, u, v, w, p_rgh, p_prev, rhs = [float(x) for x in c]
    meta4 = jpair(jpair(alpha, nu_t), jpair(gz, bc))
    dyn6  = jpair(jpair(u, jpair(v, w)), jpair(p_rgh, jpair(p_prev, rhs)))
    return jpair(meta4, dyn6)


def pack_input_binary(path, cells_flat_10, dims, cfg):
    """Writes binary float32 input buffer matching Laminate's FlattenValue((StateGrid, Dims, Cfg))."""
    dt, dx, u_inf, c_alpha, omega_j, beta_hb = cfg
    nx, ny, nz = dims
    tail = [
        float(nx), float(ny), float(nz),
        float(dt), float(dx), float(u_inf), float(c_alpha), float(omega_j), float(beta_hb),
    ]
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(cells_flat_10)}f", *cells_flat_10))
        f.write(struct.pack(f"<{len(tail)}f", *tail))
    return len(cells_flat_10) + len(tail)


# =============================================================================
# Exact 64-bit Reference Physics Matching Concatenative Laminate Primitives
# =============================================================================

def rho_of(a):
    return RHO_A + DRHO * a


def mu_of(a):
    return MU_A + DMU * a


def is_atm_of(bc):
    return 1.0 if bc < -1.75 else 0.0


def is_fluid_of(bc):
    return 1.0 if bc > -0.5 else 0.0


def not_solid_of(bc):
    return is_fluid_of(bc) + is_atm_of(bc)


def is_craft_of(bc):
    # 1.0 strictly for bc == -1.25 (immersed obstacle / hull / foil / strut)
    return (1.0 if bc < -1.125 else 0.0) * (1.0 - is_atm_of(bc))


def sponge_of(bc):
    return max(bc, 0.0)


def clamp_py(x, lo, hi):
    return min(max(x, lo), hi)


def shift3d_grid(grid, dims, delta):
    nx, ny, nz = dims
    dx, dy, dz = delta
    out = [None] * len(grid)
    for ix in range(nx):
        sx = (ix + dx) % nx
        for iy in range(ny):
            sy = (iy + dy) % ny
            for iz in range(nz):
                sz = (iz + dz) % nz
                out[(ix * ny + iy) * nz + iz] = grid[(sx * ny + sy) * nz + sz]
    return out


def lerp_py(a, b, t):
    return a + (b - a) * t


def compute_if_gsq_grid(grid, dims):
    """
    Computes 3D isotropic `|grad(alpha)|^2` (in dimensionless cell units) with zero-Neumann
    reflection across solid/atmosphere boundaries (`bc <= -0.5`) so submerged walls never induce
    spurious interface normals.
    """
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np_ = [shift3d_grid(grid, dims, d) for d in axes]
    gsq = []
    for i, c in enumerate(grid):
        a_c = c[0]
        s = 0.0
        for ax in range(3):
            cm = nm[ax][i]
            cp = np_[ax][i]
            am = lerp_py(a_c, cm[0], is_fluid_of(cm[3]))
            ap = lerp_py(a_c, cp[0], is_fluid_of(cp[3]))
            da = 0.5 * (ap - am)
            s += da * da
        gsq.append(s)
    return gsq


def if_cicsam_east_fluxes_py(c_ll, gsq_l, c_l, c_r, gsq_r, c_rr, axis_idx, dt, dx, c_alpha):
    """
    Zero-`sqrt`, zero-NVD-division 3D CICSAM / Van Leer TVD face decomposition `(f_upw, a_anti)`
    across East face `(L -> R)`:
      - `c_alpha == 0.0` -> Pure 2nd-Order Van Leer TVD + 2-Pass Zalesak MULES
      - `c_alpha == 1.0` -> Pure 3D Isotropic CICSAM (Ubbink & Issa Hyper-C / ULTIMATE-QUICKEST) + 2-Pass Zalesak MULES
      - `0 < c_alpha < 1` -> Continuous blend between Van Leer TVD and 3D CICSAM
    """
    a_l, _, gz_l, bc_l, u_l, v_l, w_l, p_l, _, _ = c_l
    a_r, _, gz_r, bc_r, u_r, v_r, w_r, p_r, _, _ = c_r
    vel_l = (u_l, v_l, w_l)[axis_idx]
    vel_r = (u_r, v_r, w_r)[axis_idx]

    # Zero-Neumann ghost reflection for 2-hop donor-upwind neighbors across solid boundaries
    a_ll = lerp_py(a_l, c_ll[0], is_fluid_of(c_ll[3]))
    a_rr = lerp_py(a_r, c_rr[0], is_fluid_of(c_rr[3]))

    open_vof = is_fluid_of(bc_l) * is_fluid_of(bc_r)
    lam = (0.5 * dt) / dx

    rho_l = rho_of(a_l)
    rho_r = rho_of(a_r)
    beta_f = 2.0 / (rho_l + rho_r)
    gz_f = 0.5 * (gz_l + gz_r)
    dp_bf = (p_r - p_l) - gz_f * (rho_r - rho_l)
    phi_raw = (0.5 * (vel_l + vel_r) - (2.0 * lam) * beta_f * dp_bf) * open_vof
    phi_lam = clamp_py(lam * phi_raw, -0.165, 0.165)

    pos = phi_lam >= 0.0
    donor = a_l if pos else a_r
    accep = a_r if pos else a_l
    uprev = a_ll if pos else a_rr

    f_upw = phi_lam * donor
    c = min(abs(phi_lam), 1.0)
    omc = 1.0 - c
    p_c = c * omc

    d_up = donor - uprev
    d_dn = accep - donor
    da_lr = a_r - a_l
    da_sq = da_lr * da_lr
    g3d_sq = max(da_sq, 0.5 * (gsq_l + gsq_r))
    gamma_f = min(1.0, (1.5 * da_sq) / (g3d_sq + 1e-8))

    s_up = 1.0 if d_up >= 0.0 else -1.0
    s_ph = 1.0 if pos else -1.0
    sigma = s_ph * s_up
    u = s_up * d_up
    d = max(0.0, s_up * d_dn)

    mag_vl = (p_c * u * d) / (u + d + 1e-6)
    c_hi = min(c * d, omc * u)
    c_uq = min(c_hi, p_c * (u + 3.0 * d) * 0.125)
    mag_cic = lerp_py(c_uq, c_hi, gamma_f)

    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    a_anti = sigma * lerp_py(mag_vl, mag_cic, w_cic)
    return f_upw, a_anti


def oracle_if1a_cicsam_limiters(grid, dims, cfg):
    """
    Pass 1 of 2-Pass Zalesak-MULES + 3D CICSAM (`alphaEqn.H`):
    Evaluates low-order donor solution `a_low = alpha - div(f_upw)` and exact multidimensional
    cell inflow/outflow allowances `(r_plus, r_minus)`, storing them zero-overhead inside `(p_prev, rhs)`!
    """
    dt, dx, _, c_alpha, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

    gsq = compute_if_gsq_grid(grid, dims)
    gsq_m1 = [shift3d_grid(gsq, dims, (-d[0], -d[1], -d[2])) for d in axes]
    gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, u, v, w, p_rgh, _, _ = c
        div_upw = 0.0
        p_in = 0.0
        p_out = 0.0
        for ax in range(3):
            cm1 = nbr_m1[ax][idx]
            cp1 = nbr_p1[ax][idx]
            cm2 = nbr_m2[ax][idx]
            cp2 = nbr_p2[ax][idx]
            ue, ae = if_cicsam_east_fluxes_py(cm1, gsq[idx], c, cp1, gsq_p1[ax][idx], cp2, ax, dt, dx, c_alpha)
            uw, aw = if_cicsam_east_fluxes_py(cm2, gsq_m1[ax][idx], cm1, c, gsq[idx], cp1, ax, dt, dx, c_alpha)
            div_upw += (ue - uw)
            p_in  += max(-ae, 0.0) + max(aw, 0.0)
            p_out += max(ae, 0.0) + max(-aw, 0.0)

        a_low = alpha - div_upw
        r_plus  = min(1.0, max(0.0, 1.0 - a_low) / (p_in + 1e-12))
        r_minus = min(1.0, max(0.0, a_low) / (p_out + 1e-12))
        out.append((alpha, nu_t, gz, bc, u, v, w, p_rgh, r_plus, r_minus))
    return out


def oracle_if1b_cicsam_advance(grid, dims, cfg):
    """
    Pass 2 of 2-Pass Zalesak-MULES + 3D CICSAM (`alphaEqn.H`):
    Reads `(r_plus, r_minus)` from `(p_prev, rhs)`, forms symmetric face limiters `lam_f(L, R)`,
    integrates `alpha^{n+1}` with exact telescoping conservation & strict [0,1] bounds, and applies
    far-field sponge relaxation.
    """
    dt, dx, _, c_alpha, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

    gsq = compute_if_gsq_grid(grid, dims)
    gsq_m1 = [shift3d_grid(gsq, dims, (-d[0], -d[1], -d[2])) for d in axes]
    gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, u, v, w, p_rgh, rp_c, rm_c = c
        div_tot = 0.0
        for ax in range(3):
            cm1 = nbr_m1[ax][idx]
            cp1 = nbr_p1[ax][idx]
            cm2 = nbr_m2[ax][idx]
            cp2 = nbr_p2[ax][idx]
            ue, ae = if_cicsam_east_fluxes_py(cm1, gsq[idx], c, cp1, gsq_p1[ax][idx], cp2, ax, dt, dx, c_alpha)
            uw, aw = if_cicsam_east_fluxes_py(cm2, gsq_m1[ax][idx], cm1, c, gsq[idx], cp1, ax, dt, dx, c_alpha)
            lam_e = min(rm_c, cp1[8]) if ae >= 0.0 else min(cp1[9], rp_c)
            lam_w = min(cm1[9], rp_c) if aw >= 0.0 else min(rm_c, cm1[8])
            div_tot += (ue + lam_e * ae) - (uw + lam_w * aw)

        a_adv = clamp_py(alpha - div_tot, 0.0, 1.0)
        sp = sponge_of(bc)
        a_inf = 1.0 if gz < 0.0 else 0.0
        a_sp = (1.0 - sp) * a_adv + sp * a_inf
        a_new = clamp_py(a_sp, 0.0, 1.0) * is_fluid_of(bc)
        out.append((a_new, nu_t, gz, bc, u, v, w, p_rgh, rp_c, rm_c))
    return out


def eff_mu_cell_py(alpha, nu_t, s_mag_est_or_0=0.0):
    return mu_of(alpha) + rho_of(alpha) * nu_t


def vof_air_stab_nu_py(alpha, vel, dx):
    if alpha < 0.25:
        u_mag = math.sqrt(vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2] + 1e-12)
        w_spd = clamp_py((u_mag - 3.5) * 0.4, 0.0, 1.0)
        w_air = clamp_py((0.25 - alpha) * 4.0, 0.0, 1.0)
        w_air *= w_air
        return w_air * w_spd * 0.04 * dx * u_mag
    return 0.0


def vof_mom_visc_denom_py(d_diff):
    return 1.0 + max(d_diff - 0.5, 0.0)


def vof_mom_adv_denom_py(vel, dt_over_dx):
    co3d = (abs(vel[0]) + abs(vel[1]) + abs(vel[2])) * dt_over_dx
    return 1.0 + max(0.0, co3d - 0.55)


def vof_adaptive_subcycles_py(max_phi_full):
    if max_phi_full <= 0.33:
        return 2
    return int(math.floor(clamp_py((max_phi_full / 0.16) + 0.99999, 3.0, 16.0)))


def vof_adaptive_plic_pairs_py(max_phi_full):
    if max_phi_full <= 0.33:
        return 1
    return int(math.floor(clamp_py((max_phi_full / 0.32) + 0.99999, 2.0, 8.0)))


def harm_mean_py(a, b):
    return (2.0 * a * b) / (a + b + 1e-12)


def vreman_ratio_if_py(du_d):
    a0 = math.sqrt(sum(du_d[ax][ci] ** 2 for ax in range(3) for ci in range(3)) + 1e-24)
    inv_a0 = 1.0 / a0
    r = [[du_d[0][ci] * inv_a0, du_d[1][ci] * inv_a0, du_d[2][ci] * inv_a0] for ci in range(3)]

    def pdet(a, b):
        cx = a[1] * b[2] - a[2] * b[1]
        cy = a[2] * b[0] - a[0] * b[2]
        cz = a[0] * b[1] - a[1] * b[0]
        return cx * cx + cy * cy + cz * cz

    bb = max(0.0, pdet(r[0], r[1]) + pdet(r[0], r[2]) + pdet(r[1], r[2]))
    return 0.036 * a0 * math.sqrt(bb + 1e-24)


def les_f_rot_py(du_d):
    om2 = (
        (du_d[1][0] - du_d[0][1]) ** 2
        + (du_d[2][0] - du_d[0][2]) ** 2
        + (du_d[2][1] - du_d[1][2]) ** 2
    )
    s2 = (
        2.0 * (du_d[0][0] ** 2 + du_d[1][1] ** 2 + du_d[2][2] ** 2)
        + (du_d[1][0] + du_d[0][1]) ** 2
        + (du_d[2][0] + du_d[0][2]) ** 2
        + (du_d[2][1] + du_d[1][2]) ** 2
    )
    return min(1.0, om2 / (s2 + 1e-12))


def spalding_axis_wall_nut_py(vel_c, ax, nu_mol, dx, n_wall_faces):
    if n_wall_faces <= 0.5:
        return 0.0
    u_tan = [0.0 if c == ax else vel_c[c] for c in range(3)]
    u_tan_sq = sum(v * v for v in u_tan)
    if u_tan_sq <= 1e-24:
        return 0.0
    _, nu_t = spalding_wall_law_py(math.sqrt(u_tan_sq + 1e-24), 0.5 * dx, nu_mol)
    return nu_t


def spalding_voxel_wall_nut_py(vel_c, op_m, op_p, nu_mol, dx):
    return max(
        spalding_axis_wall_nut_py(vel_c, ax, nu_mol, dx, 2.0 - op_p[ax] - op_m[ax])
        for ax in range(3)
    )


def sa_des_step_cell_py(nu_t, nu_mol, du_d, d_alpha_dz, inv_rho_c, trans_pos, trans_diag, fs_damp, d_des2, d_vol2, dt, wall_nu_t, nu_cap):
    w1 = (du_d[1][0] - du_d[0][1]) ** 2
    w2 = (du_d[2][0] - du_d[0][2]) ** 2
    w3 = (du_d[2][1] - du_d[1][2]) ** 2
    om2 = w1 + w2 + w3
    n2_buoy = (9.81 * 998.8 * inv_rho_c) * max(0.0, -d_alpha_dz)
    om2_eff = max(0.0, om2 - n2_buoy / 0.85)
    om_mag = math.sqrt(om2_eff + 1e-12)
    nu_p = max(0.0, nu_t)
    chi = nu_p / max(nu_mol, 1e-12)
    ft2 = 1.2 * math.exp(-0.5 * min(chi * chi, 50.0))
    prod_rate = 0.1355 * (1.0 - ft2) * om_mag * fs_damp
    dest_rate = ((3.2391 / (0.65 * 0.65)) / max(d_des2, 1e-12)) * nu_p
    nu_raw = (nu_p + dt * (max(0.0, prod_rate) * nu_p + max(0.0, trans_pos))) / (
        1.0 + dt * (max(0.0, -prod_rate) + dest_rate + max(0.0, trans_diag))
    )
    s2_v = (
        2.0 * (du_d[0][0] ** 2 + du_d[1][1] ** 2 + du_d[2][2] ** 2)
        + (du_d[1][0] + du_d[0][1]) ** 2
        + (du_d[2][0] + du_d[0][2]) ** 2
        + (du_d[2][1] + du_d[1][2]) ** 2
    )
    f_rot = min(1.0, om2_eff / (s2_v + 1e-12))
    nu_vreman = d_vol2 * vreman_ratio_if_py(du_d) * f_rot
    sgs_floor = min(max(1e-6, max(nu_vreman, wall_nu_t) * fs_damp), nu_cap)
    return clamp_py(nu_raw, sgs_floor, nu_cap)


def oracle_if2_mom_sa_predict(grid, dims, cfg):
    """
    Single-hop 6-neighbor Momentum + Simplified Free-Surface-Damped SA-Style Predictor:
      - Updates `nu_t` via simplified wall-distance-free SA-style production (with Egorov free-surface
        interface damping), diffusion, upwind advection, and grid-scale destruction `0.0625 * nu_t^2 / dx^2`,
        plus subgrid Smagorinsky floor `(0.16*dx)^2 * |S| * fs_damp`, capped strictly within the 3D explicit
        diffusive CFL limit `nuCap = max(0, 0.08 * dx^2 / dt - nu_mol)` [m^2/s].
      - Updates `(u*, v*, w*)` via 3D upwind advection, Patankar harmonic-mean dynamic viscosity
        `mu_f = 2*mu_P*mu_N/(mu_P + mu_N + 1e-12)` stress divergence, consistent no-slip tangential
        wall shear `tau_w = -mu_P * u_tan / (0.5*dx)` on solid faces, wave-sponge relaxation, and
        top-atmosphere zero-gradient venting from `cz_m` (`z - 1`).
    """
    dt, dx, u_inf, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    inv_dx = 1.0 / dx
    inv_2dx = 0.5 / dx
    inv_dx2 = 1.0 / (dx * dx)

    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, u, v, w, p_rgh, p_prev, rhs = c
        fl = is_fluid_of(bc)
        atm = is_atm_of(bc)
        ns_c = not_solid_of(bc)
        sp = sponge_of(bc)
        rho_c = rho_of(alpha)
        vel_c = (u, v, w)

        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]

        # Open non-solid faces and solid wall faces on (-x/+x, -y/+y, -z/+z)
        op_m = [ns_c * not_solid_of(cm[ax][3]) for ax in range(3)]
        op_p = [ns_c * not_solid_of(cp[ax][3]) for ax in range(3)]
        wall_m = [ns_c - op_m[ax] for ax in range(3)]
        wall_p = [ns_c - op_p[ax] for ax in range(3)]

        # Central velocity gradients & M-matrix Patankar-implicit Favre SA diffusion/advection
        du_d = []  # du_d[ax] = (du/dx_ax, dv/dx_ax, dw/dx_ax)
        grad_a_sq = 0.0
        trans_pos = 0.0
        trans_diag = 0.0
        d_alpha_dz = 0.0
        mu_eff_sa = mu_of(alpha) + rho_c * nu_t
        for ax in range(3):
            a_m = cm[ax][0] if op_m[ax] > 0.5 else alpha
            a_p = cp[ax][0] if op_p[ax] > 0.5 else alpha
            da_d = (a_p - a_m) * inv_2dx
            grad_a_sq += da_d * da_d
            if ax == 2:
                d_alpha_dz = da_d

            nu_m = cm[ax][1] if op_m[ax] > 0.5 else nu_t
            nu_p = cp[ax][1] if op_p[ax] > 0.5 else nu_t
            mu_eff_m = (mu_of(a_m) + rho_of(a_m) * nu_m) if op_m[ax] > 0.5 else mu_eff_sa
            mu_eff_p = (mu_of(a_p) + rho_of(a_p) * nu_p) if op_p[ax] > 0.5 else mu_eff_sa
            g_m = (1.5 * harm_mean_py(mu_eff_m, mu_eff_sa) * (inv_dx2 / rho_c)) if op_m[ax] > 0.5 else 0.0
            g_p = (1.5 * harm_mean_py(mu_eff_sa, mu_eff_p) * (inv_dx2 / rho_c)) if op_p[ax] > 0.5 else 0.0
            va = vel_c[ax]
            a_upw = a_m if va >= 0.0 else a_p
            w_adv_rho = min(rho_of(a_upw) / rho_c, 1.0)
            a_rate = (op_m[ax] if va >= 0.0 else op_p[ax]) * (abs(va) * inv_dx * w_adv_rho)
            nu_upw = nu_m if va >= 0.0 else nu_p
            trans_pos += g_m * nu_m + g_p * nu_p + a_rate * nu_upw
            trans_diag += g_m + g_p + a_rate

            vm_vec = (cm[ax][4], cm[ax][5], cm[ax][6])
            vp_vec = (cp[ax][4], cp[ax][5], cp[ax][6])
            g_vec = tuple(
                ((vp_vec[c_i] if op_p[ax] > 0.5 else vel_c[c_i]) -
                 (vm_vec[c_i] if op_m[ax] > 0.5 else vel_c[c_i])) * inv_2dx
                for c_i in range(3)
            )
            du_d.append(g_vec)

        fs_damp = 1.0 / (1.0 + 0.5 * (dx * dx) * grad_a_sq)
        nu_mol = mu_of(alpha) / rho_c
        nu_cap = max(0.0, 0.08 * (dx * dx) / dt - nu_mol)
        wall_nu_t = spalding_voxel_wall_nut_py(vel_c, op_m, op_p, nu_mol, dx)
        nu_new = sa_des_step_cell_py(nu_t, nu_mol, du_d, d_alpha_dz, 1.0 / rho_c, trans_pos, trans_diag, fs_damp, dx * dx, dx * dx, dt, wall_nu_t, nu_cap) * fl

        # Two-phase mixture viscous stress divergence (Patankar harmonic mean) + Spalding wall shear + upwind advection
        mu_c = mu_of(alpha) + rho_c * (nu_new + vof_air_stab_nu_py(alpha, vel_c, dx))
        mu_m = [(mu_of(cm[ax][0]) + rho_of(cm[ax][0]) * (cm[ax][1] + vof_air_stab_nu_py(cm[ax][0], (cm[ax][4], cm[ax][5], cm[ax][6]), dx))) for ax in range(3)]
        mu_p = [(mu_of(cp[ax][0]) + rho_of(cp[ax][0]) * (cp[ax][1] + vof_air_stab_nu_py(cp[ax][0], (cp[ax][4], cp[ax][5], cp[ax][6]), dx))) for ax in range(3)]
        wall_tau = [
            spalding_axis_wall_stress_py(vel_c, ax, rho_c, nu_mol, dx, wall_p[ax] + wall_m[ax])
            for ax in range(3)
        ]
        muf_p_ax = [((2.0 * mu_c * mu_p[ax]) / (mu_c + mu_p[ax] + 1e-12)) * op_p[ax] for ax in range(3)]
        muf_m_ax = [((2.0 * mu_c * mu_m[ax]) / (mu_c + mu_m[ax] + 1e-12)) * op_m[ax] for ax in range(3)]
        denom_visc = vof_mom_visc_denom_py((sum(muf_p_ax) + sum(muf_m_ax)) * inv_dx2 / rho_c * dt)
        denom_adv = vof_mom_adv_denom_py(vel_c, dt * inv_dx)

        vel_out = []
        targets = (u_inf, 0.0, 0.0)
        cz_m_vel = (cm[2][4], cm[2][5], cm[2][6])
        for c_i in range(3):
            qc = vel_c[c_i]
            adv_q = 0.0
            visc_diff = 0.0
            wall_sum = 0.0
            for ax in range(3):
                qm = cm[ax][4 + c_i] if op_m[ax] > 0.5 else qc
                qp = cp[ax][4 + c_i] if op_p[ax] > 0.5 else qc
                va = vel_c[ax]
                dq_upw = (qc - qm) if va >= 0.0 else (qp - qc)
                adv_q += va * dq_upw * inv_dx

                fp = muf_p_ax[ax] * (cp[ax][4 + c_i] - qc) * inv_dx
                fm = muf_m_ax[ax] * (qc - cm[ax][4 + c_i]) * inv_dx
                visc_diff += (fp - fm)
                wall_sum += wall_tau[ax][c_i]
            visc_acc = (visc_diff / denom_visc - wall_sum) * inv_dx / rho_c
            q_pred = qc + dt * (-adv_q / denom_adv + visc_acc)
            q_sp = (1.0 - sp) * q_pred + sp * targets[c_i]
            q_final = fl * q_sp + atm * cz_m_vel[c_i]
            vel_out.append(q_final)

        out.append((alpha, nu_new, gz, bc, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs))
    return out


def oracle_if2_mom_sa_visc(grid, dims, cfg):
    """Viscous + SA + Spalding wall-shear predictor (NO velocity advection), paired with `if1_plic_advect`."""
    dt, dx, u_inf, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    inv_dx, inv_2dx, inv_dx2 = 1.0 / dx, 0.5 / dx, 1.0 / (dx * dx)
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, u, v, w, p_rgh, p_prev, rhs = c
        fl = is_fluid_of(bc)
        atm = is_atm_of(bc)
        ns_c = not_solid_of(bc)
        sp = sponge_of(bc)
        rho_c = rho_of(alpha)
        vel_c = (u, v, w)
        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]
        op_m = [ns_c * not_solid_of(cm[ax][3]) for ax in range(3)]
        op_p = [ns_c * not_solid_of(cp[ax][3]) for ax in range(3)]
        wall_m = [ns_c - op_m[ax] for ax in range(3)]
        wall_p = [ns_c - op_p[ax] for ax in range(3)]
        du_d = []
        grad_a_sq = trans_pos = trans_diag = d_alpha_dz = 0.0
        mu_eff_sa = mu_of(alpha) + rho_c * nu_t
        for ax in range(3):
            a_m = cm[ax][0] if op_m[ax] > 0.5 else alpha
            a_p = cp[ax][0] if op_p[ax] > 0.5 else alpha
            da_d = (a_p - a_m) * inv_2dx
            grad_a_sq += da_d * da_d
            if ax == 2:
                d_alpha_dz = da_d
            nu_m = cm[ax][1] if op_m[ax] > 0.5 else nu_t
            nu_p = cp[ax][1] if op_p[ax] > 0.5 else nu_t
            mu_eff_m = (mu_of(a_m) + rho_of(a_m) * nu_m) if op_m[ax] > 0.5 else mu_eff_sa
            mu_eff_p = (mu_of(a_p) + rho_of(a_p) * nu_p) if op_p[ax] > 0.5 else mu_eff_sa
            g_m = (1.5 * harm_mean_py(mu_eff_m, mu_eff_sa) * (inv_dx2 / rho_c)) if op_m[ax] > 0.5 else 0.0
            g_p = (1.5 * harm_mean_py(mu_eff_sa, mu_eff_p) * (inv_dx2 / rho_c)) if op_p[ax] > 0.5 else 0.0
            va = vel_c[ax]
            a_upw = a_m if va >= 0.0 else a_p
            w_adv_rho = min(rho_of(a_upw) / rho_c, 1.0)
            a_rate = (op_m[ax] if va >= 0.0 else op_p[ax]) * (abs(va) * inv_dx * w_adv_rho)
            nu_upw = nu_m if va >= 0.0 else nu_p
            trans_pos += g_m * nu_m + g_p * nu_p + a_rate * nu_upw
            trans_diag += g_m + g_p + a_rate
            vm_vec = (cm[ax][4], cm[ax][5], cm[ax][6])
            vp_vec = (cp[ax][4], cp[ax][5], cp[ax][6])
            du_d.append(tuple(((vp_vec[ci] if op_p[ax] > 0.5 else vel_c[ci]) - (vm_vec[ci] if op_m[ax] > 0.5 else vel_c[ci])) * inv_2dx for ci in range(3)))
        fs_damp = 1.0 / (1.0 + 0.5 * (dx * dx) * grad_a_sq)
        nu_mol = mu_of(alpha) / rho_c
        nu_cap = max(0.0, 0.08 * (dx * dx) / dt - nu_mol)
        wall_nu_t = spalding_voxel_wall_nut_py(vel_c, op_m, op_p, nu_mol, dx)
        nu_new = sa_des_step_cell_py(nu_t, nu_mol, du_d, d_alpha_dz, 1.0 / rho_c, trans_pos, trans_diag, fs_damp, dx * dx, dx * dx, dt, wall_nu_t, nu_cap) * fl
        mu_c = mu_of(alpha) + rho_c * (nu_new + vof_air_stab_nu_py(alpha, vel_c, dx))
        mu_m = [(mu_of(cm[ax][0]) + rho_of(cm[ax][0]) * (cm[ax][1] + vof_air_stab_nu_py(cm[ax][0], (cm[ax][4], cm[ax][5], cm[ax][6]), dx))) for ax in range(3)]
        mu_p = [(mu_of(cp[ax][0]) + rho_of(cp[ax][0]) * (cp[ax][1] + vof_air_stab_nu_py(cp[ax][0], (cp[ax][4], cp[ax][5], cp[ax][6]), dx))) for ax in range(3)]
        wall_tau = [spalding_axis_wall_stress_py(vel_c, ax, rho_c, nu_mol, dx, wall_p[ax] + wall_m[ax]) for ax in range(3)]
        muf_p_ax = [((2.0 * mu_c * mu_p[ax]) / (mu_c + mu_p[ax] + 1e-12)) * op_p[ax] for ax in range(3)]
        muf_m_ax = [((2.0 * mu_c * mu_m[ax]) / (mu_c + mu_m[ax] + 1e-12)) * op_m[ax] for ax in range(3)]
        denom_visc = vof_mom_visc_denom_py((sum(muf_p_ax) + sum(muf_m_ax)) * inv_dx2 / rho_c * dt)
        vel_out = []
        targets = (u_inf, 0.0, 0.0)
        cz_m_vel = (cm[2][4], cm[2][5], cm[2][6])
        for ci in range(3):
            qc = vel_c[ci]
            visc_diff = 0.0
            wall_sum = 0.0
            for ax in range(3):
                fp = muf_p_ax[ax] * (cp[ax][4 + ci] - qc) * inv_dx
                fm = muf_m_ax[ax] * (qc - cm[ax][4 + ci]) * inv_dx
                visc_diff += (fp - fm)
                wall_sum += wall_tau[ax][ci]
            q_pred = qc + dt * ((visc_diff / denom_visc - wall_sum) * inv_dx / rho_c)
            q_sp = (1.0 - sp) * q_pred + sp * targets[ci]
            vel_out.append(fl * q_sp + atm * cz_m_vel[ci])
        out.append((alpha, nu_new, gz, bc, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs))
    return out


def tvd_lw_face_py(q_l, q_r, dup_pos, dup_neg, u_fn, w_f):
    if u_fn >= 0.0:
        q_d = q_l
        ddn = q_r - q_l
        dup = dup_pos
    else:
        q_d = q_r
        ddn = q_l - q_r
        dup = dup_neg
    s = 1.0 if dup >= 0.0 else -1.0
    a = s * dup
    b = max(0.0, s * ddn)
    return q_d + w_f * s * ((a * b) / (a + b + 1e-8))


def oracle_if2_mom_les_predict(grid, dims, cfg):
    """
    2nd-Order Two-Phase LES Momentum + Interface-Consistent Vreman (2004) SGS Predictor:
      - Evaluates Vreman (2004) algebraic subgrid eddy viscosity `nu_vreman = 0.07225 * dx^2 * sqrt(B_beta / (A + 1e-12))`
        (vanishing identically in pure shear & at walls) multiplied by sharp free-surface interface damping
        `f_fs = 1 / (1 + 4 * dx^2 * |grad alpha|^2)` and capped at explicit 3D diffusive CFL ceiling
        `max(0, 0.08 * dx^2 / dt - nu_mol)` [m^2/s].
      - Advances `(u*, v*, w*)` via 2nd-order Favre mass-weighted, 3D-Courant-stabilized Van Leer TVD-LW
        flux-difference convection (`|G| <= 1`, strict 3D discrete maximum principle across 833:1 air-water jumps),
        Patankar harmonic-mean dynamic viscosity `mu_f = 2 * mu_P * mu_N / (mu_P + mu_N + 1e-12)` stress divergence,
        and consistent no-slip tangential wall shear `tau_w = -mu_P * u_tan / (0.5*dx)` on solid faces.
    """
    dt, dx, u_inf, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

    inv_dx = 1.0 / dx
    inv_2dx = 0.5 / dx
    dx2 = dx * dx
    dt_over_dx = dt * inv_dx

    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, u, v, w, p_rgh, p_prev, rhs = c
        fl = is_fluid_of(bc)
        atm = is_atm_of(bc)
        ns_c = not_solid_of(bc)
        sp = sponge_of(bc)
        rho_c = rho_of(alpha)
        nu_mol = mu_of(alpha) / rho_c
        nu_cap = max(0.0, 0.08 * dx2 / dt - nu_mol)
        vel_c = (u, v, w)

        cm1 = [nbr_m1[ax][idx] for ax in range(3)]
        cp1 = [nbr_p1[ax][idx] for ax in range(3)]
        cm2 = [nbr_m2[ax][idx] for ax in range(3)]
        cp2 = [nbr_p2[ax][idx] for ax in range(3)]

        ns_m1 = [not_solid_of(cm1[ax][3]) for ax in range(3)]
        ns_p1 = [not_solid_of(cp1[ax][3]) for ax in range(3)]
        op_m1 = [ns_c * ns_m1[ax] for ax in range(3)]
        op_p1 = [ns_c * ns_p1[ax] for ax in range(3)]
        wall_m1 = [ns_c - op_m1[ax] for ax in range(3)]
        wall_p1 = [ns_c - op_p1[ax] for ax in range(3)]
        op_m2 = [ns_m1[ax] * not_solid_of(cm2[ax][3]) for ax in range(3)]
        op_p2 = [ns_p1[ax] * not_solid_of(cp2[ax][3]) for ax in range(3)]

        du_d = []
        grad_a_sq = 0.0
        for ax in range(3):
            a_m = cm1[ax][0] if op_m1[ax] > 0.5 else alpha
            a_p = cp1[ax][0] if op_p1[ax] > 0.5 else alpha
            da_d = (a_p - a_m) * inv_2dx
            grad_a_sq += da_d * da_d

            vm_vec = (cm1[ax][4], cm1[ax][5], cm1[ax][6])
            vp_vec = (cp1[ax][4], cp1[ax][5], cp1[ax][6])
            g_vec = tuple(
                ((vp_vec[c_i] if op_p1[ax] > 0.5 else vel_c[c_i]) -
                 (vm_vec[c_i] if op_m1[ax] > 0.5 else vel_c[c_i])) * inv_2dx
                for c_i in range(3)
            )
            du_d.append(g_vec)

        # Columns c_j = grad(u_j) = (du_j/dx, du_j/dy, du_j/dz) for j = 0, 1, 2
        c0 = (du_d[0][0], du_d[1][0], du_d[2][0])
        c1 = (du_d[0][1], du_d[1][1], du_d[2][1])
        c2 = (du_d[0][2], du_d[1][2], du_d[2][2])

        b11 = c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]
        b22 = c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]
        b33 = c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2]
        b12 = c0[0] * c1[0] + c0[1] * c1[1] + c0[2] * c1[2]
        b13 = c0[0] * c2[0] + c0[1] * c2[1] + c0[2] * c2[2]
        b23 = c1[0] * c2[0] + c1[1] * c2[1] + c1[2] * c2[2]

        a_frob = b11 + b22 + b33
        b_inv = max(
            0.0,
            (b11 * b22 - b12 * b12) + (b11 * b33 - b13 * b13) + (b22 * b33 - b23 * b23),
        )
        nu_vreman = dx2 * vreman_ratio_if_py(du_d) * les_f_rot_py(du_d)
        f_fs = 1.0 / (1.0 + 4.0 * dx2 * grad_a_sq)
        nu_sgs = min(nu_vreman * f_fs, nu_cap) * fl

        mu_c = mu_of(alpha) + rho_c * (nu_sgs + vof_air_stab_nu_py(alpha, vel_c, dx))
        mu_m = [(mu_of(cm1[ax][0]) + rho_of(cm1[ax][0]) * (cm1[ax][1] + vof_air_stab_nu_py(cm1[ax][0], (cm1[ax][4], cm1[ax][5], cm1[ax][6]), dx))) for ax in range(3)]
        mu_p = [(mu_of(cp1[ax][0]) + rho_of(cp1[ax][0]) * (cp1[ax][1] + vof_air_stab_nu_py(cp1[ax][0], (cp1[ax][4], cp1[ax][5], cp1[ax][6]), dx))) for ax in range(3)]

        # Precompute West & East face Favre transport velocities, 3D Courant weights, and Patankar harmonic viscosities
        u_wn = []
        w_wf = []
        muf_w = []
        u_en = []
        w_ef = []
        muf_e = []
        for ax in range(3):
            rho_m = rho_of(cm1[ax][0])
            rho_p = rho_of(cp1[ax][0])
            inv_rm = 1.0 / (rho_m + rho_c)
            inv_rp = 1.0 / (rho_c + rho_p)

            ufw = tuple((rho_m * cm1[ax][4 + j] + rho_c * vel_c[j]) * inv_rm for j in range(3))
            ufe = tuple((rho_c * vel_c[j] + rho_p * cp1[ax][4 + j]) * inv_rp for j in range(3))

            cw3 = min(1.0, (abs(ufw[0]) + abs(ufw[1]) + abs(ufw[2])) * dt_over_dx)
            ce3 = min(1.0, (abs(ufe[0]) + abs(ufe[1]) + abs(ufe[2])) * dt_over_dx)

            u_wn.append(ufw[ax] * op_m1[ax])
            w_wf.append((1.0 - cw3) * op_m1[ax])
            muf_w.append(((2.0 * mu_m[ax] * mu_c) / (mu_m[ax] + mu_c + 1e-12)) * op_m1[ax])

            u_en.append(ufe[ax] * op_p1[ax])
            w_ef.append((1.0 - ce3) * op_p1[ax])
            muf_e.append(((2.0 * mu_c * mu_p[ax]) / (mu_c + mu_p[ax] + 1e-12)) * op_p1[ax])

        wall_tau = [
            spalding_axis_wall_stress_py(vel_c, ax, rho_c, nu_mol, dx, wall_p1[ax] + wall_m1[ax])
            for ax in range(3)
        ]

        denom_visc = vof_mom_visc_denom_py((sum(muf_w) + sum(muf_e)) * (inv_dx * inv_dx) / rho_c * dt)
        denom_adv = vof_mom_adv_denom_py(vel_c, dt_over_dx)

        vel_out = []
        targets = (u_inf, 0.0, 0.0)
        cz_m_vel = (cm1[2][4], cm1[2][5], cm1[2][6])
        for c_i in range(3):
            qc = vel_c[c_i]
            adv_q = 0.0
            visc_diff = 0.0
            wall_sum = 0.0
            for ax in range(3):
                q_m2 = cm2[ax][4 + c_i]
                q_m1 = cm1[ax][4 + c_i]
                q_p1 = cp1[ax][4 + c_i]
                q_p2 = cp2[ax][4 + c_i]

                qw = tvd_lw_face_py(
                    q_m1, qc,
                    op_m2[ax] * (q_m1 - q_m2),
                    op_p1[ax] * (qc - q_p1),
                    u_wn[ax], w_wf[ax],
                )
                qe = tvd_lw_face_py(
                    qc, q_p1,
                    op_m1[ax] * (qc - q_m1),
                    op_p2[ax] * (q_p1 - q_p2),
                    u_en[ax], w_ef[ax],
                )
                adv_q += (u_en[ax] * (qe - qc) + u_wn[ax] * (qc - qw)) * inv_dx

                fp = muf_e[ax] * (q_p1 - qc) * inv_dx
                fm = muf_w[ax] * (qc - q_m1) * inv_dx
                visc_diff += (fp - fm)
                wall_sum += wall_tau[ax][c_i]

            visc_acc = (visc_diff / denom_visc - wall_sum) * inv_dx / rho_c
            q_pred = qc + dt * (-adv_q / denom_adv + visc_acc)
            q_sp = (1.0 - sp) * q_pred + sp * targets[c_i]
            q_final = fl * q_sp + atm * cz_m_vel[c_i]
            vel_out.append(q_final)

        out.append((alpha, nu_sgs, gz, bc, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs))
    return out


def oracle_if2_mom_les_visc(grid, dims, cfg):
    """Viscous + Vreman SGS + Spalding wall-shear predictor (NO velocity advection), paired with `if1_plic_advect`."""
    dt, dx, u_inf, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    inv_dx, inv_2dx, dx2 = 1.0 / dx, 0.5 / dx, dx * dx
    out = []
    for idx, c in enumerate(grid):
        alpha, _, gz, bc, u, v, w, p_rgh, p_prev, rhs = c
        fl = is_fluid_of(bc)
        atm = is_atm_of(bc)
        ns_c = not_solid_of(bc)
        sp = sponge_of(bc)
        rho_c = rho_of(alpha)
        nu_mol = mu_of(alpha) / rho_c
        nu_cap = max(0.0, 0.08 * dx2 / dt - nu_mol)
        vel_c = (u, v, w)
        cm1 = [nbr_m1[ax][idx] for ax in range(3)]
        cp1 = [nbr_p1[ax][idx] for ax in range(3)]
        op_m1 = [ns_c * not_solid_of(cm1[ax][3]) for ax in range(3)]
        op_p1 = [ns_c * not_solid_of(cp1[ax][3]) for ax in range(3)]
        wall_m1 = [ns_c - op_m1[ax] for ax in range(3)]
        wall_p1 = [ns_c - op_p1[ax] for ax in range(3)]
        du_d = []
        grad_a_sq = 0.0
        for ax in range(3):
            a_m = cm1[ax][0] if op_m1[ax] > 0.5 else alpha
            a_p = cp1[ax][0] if op_p1[ax] > 0.5 else alpha
            da_d = (a_p - a_m) * inv_2dx
            grad_a_sq += da_d * da_d
            vm_vec = (cm1[ax][4], cm1[ax][5], cm1[ax][6])
            vp_vec = (cp1[ax][4], cp1[ax][5], cp1[ax][6])
            du_d.append(tuple(((vp_vec[ci] if op_p1[ax] > 0.5 else vel_c[ci]) - (vm_vec[ci] if op_m1[ax] > 0.5 else vel_c[ci])) * inv_2dx for ci in range(3)))
        c0 = (du_d[0][0], du_d[1][0], du_d[2][0])
        c1 = (du_d[0][1], du_d[1][1], du_d[2][1])
        c2 = (du_d[0][2], du_d[1][2], du_d[2][2])
        b11 = c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]
        b22 = c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]
        b33 = c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2]
        b12 = c0[0] * c1[0] + c0[1] * c1[1] + c0[2] * c1[2]
        b13 = c0[0] * c2[0] + c0[1] * c2[1] + c0[2] * c2[2]
        b23 = c1[0] * c2[0] + c1[1] * c2[1] + c1[2] * c2[2]
        a_frob = b11 + b22 + b33
        b_inv = max(0.0, (b11 * b22 - b12 * b12) + (b11 * b33 - b13 * b13) + (b22 * b33 - b23 * b23))
        nu_vreman = dx2 * vreman_ratio_if_py(du_d) * les_f_rot_py(du_d)
        f_fs = 1.0 / (1.0 + 4.0 * dx2 * grad_a_sq)
        nu_sgs = min(nu_vreman * f_fs, nu_cap) * fl
        mu_c = mu_of(alpha) + rho_c * (nu_sgs + vof_air_stab_nu_py(alpha, vel_c, dx))
        mu_m = [(mu_of(cm1[ax][0]) + rho_of(cm1[ax][0]) * (cm1[ax][1] + vof_air_stab_nu_py(cm1[ax][0], (cm1[ax][4], cm1[ax][5], cm1[ax][6]), dx))) for ax in range(3)]
        mu_p = [(mu_of(cp1[ax][0]) + rho_of(cp1[ax][0]) * (cp1[ax][1] + vof_air_stab_nu_py(cp1[ax][0], (cp1[ax][4], cp1[ax][5], cp1[ax][6]), dx))) for ax in range(3)]
        wall_tau = [spalding_axis_wall_stress_py(vel_c, ax, rho_c, nu_mol, dx, wall_p1[ax] + wall_m1[ax]) for ax in range(3)]
        muf_e_ax = [((2.0 * mu_c * mu_p[ax]) / (mu_c + mu_p[ax] + 1e-12)) * op_p1[ax] for ax in range(3)]
        muf_w_ax = [((2.0 * mu_m[ax] * mu_c) / (mu_m[ax] + mu_c + 1e-12)) * op_m1[ax] for ax in range(3)]
        denom_visc = vof_mom_visc_denom_py((sum(muf_e_ax) + sum(muf_w_ax)) * (inv_dx * inv_dx) / rho_c * dt)
        vel_out = []
        targets = (u_inf, 0.0, 0.0)
        cz_m_vel = (cm1[2][4], cm1[2][5], cm1[2][6])
        for ci in range(3):
            qc = vel_c[ci]
            visc_diff = 0.0
            wall_sum = 0.0
            for ax in range(3):
                fp = muf_e_ax[ax] * (cp1[ax][4 + ci] - qc) * inv_dx
                fm = muf_w_ax[ax] * (qc - cm1[ax][4 + ci]) * inv_dx
                visc_diff += (fp - fm)
                wall_sum += wall_tau[ax][ci]
            q_pred = qc + dt * ((visc_diff / denom_visc - wall_sum) * inv_dx / rho_c)
            q_sp = (1.0 - sp) * q_pred + sp * targets[ci]
            vel_out.append(fl * q_sp + atm * cz_m_vel[ci])
        out.append((alpha, nu_sgs, gz, bc, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs))
    return out


def oracle_if3_prgh_rhs_init(grid, dims, cfg):
    """
    Assembles `pEqn.H` divergence RHS from predicted velocities `(u*, v*, w*)` + balanced-force
    buoyancy face flux `+dt * beta_f * gz_f * (rho_N - rho_P) / dx`, and initializes `p_prev = p_clean`.
    """
    dt, dx, _, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, us, vs, ws, p_rgh, _, _ = c
        fl = is_fluid_of(bc)
        ns_c = not_solid_of(bc)
        sp = sponge_of(bc)
        rho_c = rho_of(alpha)
        vel_c = (us, vs, ws)

        div_uf = 0.0
        for ax in range(3):
            cm = nbr_m[ax][idx]
            cp = nbr_p[ax][idx]
            op_p = ns_c * not_solid_of(cp[3])
            op_m = ns_c * not_solid_of(cm[3])

            rho_p = rho_of(cp[0])
            rho_m = rho_of(cm[0])
            bp = (2.0 / (rho_c + rho_p)) * op_p
            bm = (2.0 / (rho_c + rho_m)) * op_m
            gzf_p = 0.5 * (gz + cp[2])
            gzf_m = 0.5 * (cm[2] + gz)

            uf_east = (0.5 * (vel_c[ax] + cp[4 + ax]) + dt * bp * gzf_p * (rho_p - rho_c) / dx) * op_p
            uf_west = (0.5 * (cm[4 + ax] + vel_c[ax]) + dt * bm * gzf_m * (rho_c - rho_m) / dx) * op_m
            div_uf += (uf_east - uf_west)

        rhs_new = (dx / dt) * div_uf * fl
        p_clean = p_rgh * (1.0 - sp) * fl
        out.append((alpha, nu_t, gz, bc, us, vs, ws, p_clean, p_clean, rhs_new))
    return out


def oracle_if4_prgh_poisson(grid, dims, cfg):
    """
    One translation-invariant Heavy-Ball Accelerated Variable-Density (833:1) Elliptic Poisson Sweep:
      sum_f beta_f * (p_N - p_P) = rhs_P
    """
    _, _, _, _, omega_j, beta_hb = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, us, vs, ws, p_rgh, p_prev, rhs = c
        fl = is_fluid_of(bc)
        ns_c = not_solid_of(bc)
        sp = sponge_of(bc)
        rho_c = rho_of(alpha)

        b_tot = 1e-12
        p_weighted = 0.0
        for ax in range(3):
            cm = nbr_m[ax][idx]
            cp = nbr_p[ax][idx]
            op_p = ns_c * not_solid_of(cp[3])
            op_m = ns_c * not_solid_of(cm[3])
            bp = (2.0 / (rho_c + rho_of(cp[0]))) * op_p
            bm = (2.0 / (rho_c + rho_of(cm[0]))) * op_m
            b_tot += (bp + bm)
            p_weighted += bp * cp[7] + bm * cm[7]

        p_star = (p_weighted - rhs) / b_tot
        p_jac = (1.0 - omega_j) * p_rgh + omega_j * p_star
        active = fl * (1.0 - 0.5 * sp)
        p_next = (p_jac + beta_hb * (p_jac - p_prev)) * active
        out.append((alpha, nu_t, gz, bc, us, vs, ws, p_next, p_rgh, rhs))
    return out


def oracle_if4_prgh_poisson_pcg(grid, dims, cfg):
    """
    Exact 64-bit direct solve of the SPD variable-density `p_rgh` elliptic system solved by
    `if4_prgh_poisson_pcg`, including the exact Jacobi fixed-point sponge Robin penalty in the
    operator and automatic reference-cell pinning on pure-Neumann closed tanks.
    """
    nx, ny, nz = dims
    n = nx * ny * nz
    omega_eff = max((1.0 + cfg[5]) * cfg[4], 0.1)
    eps_reg = 1e-12
    active = [is_fluid_of(c[3]) for c in grid]
    nbr_offsets = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

    diag_extra = [0.0] * n
    b_face_sum = [0.0] * n
    total_ext = 0.0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                idx = (ix * ny + iy) * nz + iz
                ac = active[idx]
                if ac < 0.5:
                    continue
                c = grid[idx]
                rho_c = rho_of(c[0])
                ns_c = not_solid_of(c[3])
                b_sum = 0.0
                ext_i = 0.0
                for dx_i, dy_i, dz_i in nbr_offsets:
                    jdx = (((ix + dx_i) % nx) * ny + ((iy + dy_i) % ny)) * nz + ((iz + dz_i) % nz)
                    cn = grid[jdx]
                    bf = (2.0 / (rho_c + rho_of(cn[0]))) * (ns_c * not_solid_of(cn[3]))
                    b_sum += bf
                    if active[jdx] < 0.5:
                        ext_i += bf
                b_face_sum[idx] = b_sum
                w = 0.5 * sponge_of(c[3])
                gamma = (w / ((1.0 - w) * omega_eff)) * (b_sum + eps_reg)
                diag_extra[idx] = gamma
                total_ext += ext_i + gamma

    is_closed = total_ext <= 1e-12
    pin_idx = n
    if is_closed:
        max_b = max((b_face_sum[idx] for idx in range(n) if active[idx] > 0.5), default=0.0)
        thresh_b = 0.5 * max_b
        for idx in range(n):
            if active[idx] > 0.5 and b_face_sum[idx] >= thresh_b and b_face_sum[idx] > 0.0:
                pin_idx = idx
                break
    active_eff = [0.0 if (is_closed and idx == pin_idx) else active[idx] for idx in range(n)]
    n_act = max(sum(active), 1.0)
    rhs_raw = [-grid[idx][9] * active[idx] for idx in range(n)]
    rhs_mean = sum(rhs_raw) / n_act

    A = np.zeros((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                idx = (ix * ny + iy) * nz + iz
                ae = active_eff[idx]
                if ae < 0.5:
                    A[idx, idx] = 1.0
                    b[idx] = 0.0
                    continue
                c = grid[idx]
                rho_c = rho_of(c[0])
                ns_c = not_solid_of(c[3])
                b_sum = eps_reg + diag_extra[idx]
                for dx_i, dy_i, dz_i in nbr_offsets:
                    jdx = (((ix + dx_i) % nx) * ny + ((iy + dy_i) % ny)) * nz + ((iz + dz_i) % nz)
                    cn = grid[jdx]
                    bf = (2.0 / (rho_c + rho_of(cn[0]))) * (ns_c * not_solid_of(cn[3]))
                    b_sum += bf
                    if active_eff[jdx] > 0.5:
                        A[idx, jdx] -= bf
                A[idx, idx] += b_sum
                b[idx] = (rhs_raw[idx] - (rhs_mean if is_closed else 0.0)) * ae
    p_sol = np.linalg.solve(A, b)
    rel = float(np.linalg.norm(b - A @ p_sol) / max(np.linalg.norm(b), 1.0))
    assert rel < 1e-12, f"if4_prgh_poisson_pcg oracle residual {rel}"
    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, us, vs, ws, p_rgh, p_prev, rhs = c
        p_next = float(p_sol[idx]) * active_eff[idx]
        out.append((alpha, nu_t, gz, bc, us, vs, ws, p_next, p_rgh, rhs))
    return out


def cut_mg_coarse_dims_py(dims):
    nx, ny, nz = dims
    out = []
    for _ in range(4):
        nx, ny, nz = (nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2
        out.append((nx, ny, nz))
    return out


def cut_mg_coarse_shapes_j(dims):
    return [[jint(0)] * (cd[0] * cd[1] * cd[2]) for cd in cut_mg_coarse_dims_py(dims)]


def cut_mg_solve_periodic_5s_py(active_a, bx_a, by_a, bz_a, dex_extra, b0, p0, d3):
    """
    64-bit reference oracle for `cutMgSolvePeriodic5S` in `stdlib/cutcell.lay`:
    right-sized 5-level Exact-Galerkin Multigrid (`3 x V(1, 2)` with L4 `5 + 5` symmetric RB-SOR
    `omega = 1.45` and zero host reductions).
    """
    def build_l0():
        nx, ny, nz = d3
        nyz = ny * nz
        cX, cY, cZ, diag = [], [], [], []
        for idx in range(nx * nyz):
            ac = active_a[idx]
            if ac > 0.5:
                cx = idx // nyz
                rem = idx - cx * nyz
                cy = rem // nz
                cz = rem - cy * nz
                axm = active_a[(((cx - 1) % nx) * ny + cy) * nz + cz]
                axp = active_a[(((cx + 1) % nx) * ny + cy) * nz + cz]
                aym = active_a[(cx * ny + ((cy - 1) % ny)) * nz + cz]
                ayp = active_a[(cx * ny + ((cy + 1) % ny)) * nz + cz]
                azm = active_a[(cx * ny + cy) * nz + ((cz - 1) % nz)]
                azp = active_a[(cx * ny + cy) * nz + ((cz + 1) % nz)]
                bx, by, bz = bx_a[idx], by_a[idx], bz_a[idx]
                dEx = dex_extra[idx]
                aSgn = 1.0 if ((cx + cy + cz) % 2 == 0) else -1.0
                cxC = (bx[0] * axm, bx[1] * axp)
                cyC = (by[0] * aym, by[1] * ayp)
                czC = (bz[0] * azm, bz[1] * azp)
                dexAct = (
                    bx[0] * (1.0 - axm) + bx[1] * (1.0 - axp)
                    + by[0] * (1.0 - aym) + by[1] * (1.0 - ayp)
                    + bz[0] * (1.0 - azm) + bz[1] * (1.0 - azp) + dEx
                )
                dTot = bx[0] + bx[1] + by[0] + by[1] + bz[0] + bz[1] + dEx
                invD = (1.0 / dTot) if dTot > 1e-12 else 0.0
                cX.append(cxC); cY.append(cyC); cZ.append(czC); diag.append((invD, dexAct, aSgn))
            else:
                cX.append((0.0, 0.0)); cY.append((0.0, 0.0)); cZ.append((0.0, 0.0)); diag.append((0.0, 0.0, 0.0))
        return (d3, (cX, cY, cZ, diag))

    def coarsen(lvl):
        (nx, ny, nz), (cX, cY, cZ, diag) = lvl
        nx2, ny2, nz2 = (nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2
        nyz2 = ny2 * nz2
        cX2, cY2, cZ2, diag2 = [], [], [], []
        zV = (0.0, 0.0, 0.0)
        for idx in range(nx2 * nyz2):
            cx = idx // nyz2
            rem = idx - cx * nyz2
            cy = rem // nz2
            cz = rem - cy * nz2
            x0, y0, z0 = 2 * cx, 2 * cy, 2 * cz
            hx, hy, hz = (x0 + 1 < nx), (y0 + 1 < ny), (z0 + 1 < nz)
            i000 = (x0 * ny + y0) * nz + z0
            i001 = i000 + 1
            i010 = (x0 * ny + y0 + 1) * nz + z0
            i011 = i010 + 1
            i100 = ((x0 + 1) * ny + y0) * nz + z0
            i101 = i100 + 1
            i110 = ((x0 + 1) * ny + y0 + 1) * nz + z0
            i111 = i110 + 1
            d000 = diag[i000]
            d001 = diag[i001] if hz else zV
            d010 = diag[i010] if hy else zV
            d011 = diag[i011] if (hy and hz) else zV
            d100 = diag[i100] if hx else zV
            d101 = diag[i101] if (hx and hz) else zV
            d110 = diag[i110] if (hx and hy) else zV
            d111 = diag[i111] if (hx and hy and hz) else zV
            a = [d[2] != 0.0 for d in (d000, d001, d010, d011, d100, d101, d110, d111)]
            if any(a):
                if nx2 > 1:
                    mx = (cX[i000][0] if a[0] else 0.0) + (cX[i001][0] if a[1] else 0.0) + (cX[i010][0] if a[2] else 0.0) + (cX[i011][0] if a[3] else 0.0)
                    p00i = i100 if hx else i000
                    p10i = i110 if hx else i010
                    px = (cX[p00i][1] if (a[4] if hx else a[0]) else 0.0) + (cX[p00i + 1][1] if (a[5] if hx else a[1]) else 0.0) + (cX[p10i][1] if (a[6] if hx else a[2]) else 0.0) + (cX[p10i + 1][1] if (a[7] if hx else a[3]) else 0.0)
                    bx = (mx, px)
                else:
                    bx = (0.0, 0.0)
                if ny2 > 1:
                    my = (cY[i000][0] if a[0] else 0.0) + (cY[i001][0] if a[1] else 0.0) + (cY[i100][0] if a[4] else 0.0) + (cY[i101][0] if a[5] else 0.0)
                    p00i = i010 if hy else i000
                    p10i = i110 if hy else i100
                    py = (cY[p00i][1] if (a[2] if hy else a[0]) else 0.0) + (cY[p00i + 1][1] if (a[3] if hy else a[1]) else 0.0) + (cY[p10i][1] if (a[6] if hy else a[4]) else 0.0) + (cY[p10i + 1][1] if (a[7] if hy else a[5]) else 0.0)
                    by = (my, py)
                else:
                    by = (0.0, 0.0)
                if nz2 > 1:
                    mz = (cZ[i000][0] if a[0] else 0.0) + (cZ[i010][0] if a[2] else 0.0) + (cZ[i100][0] if a[4] else 0.0) + (cZ[i110][0] if a[6] else 0.0)
                    dzH = 1 if hz else 0
                    pz = (cZ[i000 + dzH][1] if (a[1] if hz else a[0]) else 0.0) + (cZ[i010 + dzH][1] if (a[3] if hz else a[2]) else 0.0) + (cZ[i100 + dzH][1] if (a[5] if hz else a[4]) else 0.0) + (cZ[i110 + dzH][1] if (a[7] if hz else a[6]) else 0.0)
                    bz = (mz, pz)
                else:
                    bz = (0.0, 0.0)
                dexC = d000[1] + d001[1] + d010[1] + d011[1] + d100[1] + d101[1] + d110[1] + d111[1]
                diagC = bx[0] + bx[1] + by[0] + by[1] + bz[0] + bz[1] + dexC
                invDC = (1.0 / diagC) if diagC > 1e-12 else 0.0
                aSgnC = 1.0 if ((cx + cy + cz) % 2 == 0) else -1.0
                cX2.append(bx); cY2.append(by); cZ2.append(bz); diag2.append((invDC, dexC, aSgnC))
            else:
                cX2.append((0.0, 0.0)); cY2.append((0.0, 0.0)); cZ2.append((0.0, 0.0)); diag2.append((0.0, 0.0, 0.0))
        return ((nx2, ny2, nz2), (cX2, cY2, cZ2, diag2))

    def rb_half(lvl, z, r, parity, omega=1.0):
        (nx, ny, nz), (cX, cY, cZ, diag) = lvl
        out = [0.0] * (nx * ny * nz)
        for cx in range(nx):
            for cy in range(ny):
                for cz in range(nz):
                    idx = (cx * ny + cy) * nz + cz
                    di = diag[idx]
                    aSgn = di[2]
                    is_t = (aSgn > 0.5) if (parity == 0) else (aSgn < -0.5)
                    if is_t:
                        xm = z[(((cx - 1) % nx) * ny + cy) * nz + cz]
                        xp = z[(((cx + 1) % nx) * ny + cy) * nz + cz]
                        ym = z[(cx * ny + ((cy - 1) % ny)) * nz + cz]
                        yp = z[(cx * ny + ((cy + 1) % ny)) * nz + cz]
                        zm = z[(cx * ny + cy) * nz + ((cz - 1) % nz)]
                        zp = z[(cx * ny + cy) * nz + ((cz + 1) % nz)]
                        bx, by, bz = cX[idx], cY[idx], cZ[idx]
                        off = bx[0] * xm + bx[1] * xp + by[0] * ym + by[1] * yp + bz[0] * zm + bz[1] * zp
                        zGs = (r[idx] + off) * di[0]
                        out[idx] = (z[idx] + omega * (zGs - z[idx])) if di[0] > 0.0 else 0.0
                    elif aSgn != 0.0:
                        out[idx] = z[idx]
        return out

    def init_rb(lvl, r):
        (nx, ny, nz), _ = lvl
        zr = rb_half(lvl, [0.0] * (nx * ny * nz), r, 0, 1.0)
        return rb_half(lvl, zr, r, 1, 1.0)

    def res_restrict(lvl, r, z):
        (nx, ny, nz), (cX, cY, cZ, diag) = lvl
        res_f = [0.0] * (nx * ny * nz)
        for cx in range(nx):
            for cy in range(ny):
                for cz in range(nz):
                    idx = (cx * ny + cy) * nz + cz
                    di = diag[idx]
                    if di[2] != 0.0:
                        zc = z[idx]
                        bx, by, bz = cX[idx], cY[idx], cZ[idx]
                        xm = z[(((cx - 1) % nx) * ny + cy) * nz + cz]
                        xp = z[(((cx + 1) % nx) * ny + cy) * nz + cz]
                        ym = z[(cx * ny + ((cy - 1) % ny)) * nz + cz]
                        yp = z[(cx * ny + ((cy + 1) % ny)) * nz + cz]
                        zm = z[(cx * ny + cy) * nz + ((cz - 1) % nz)]
                        zp = z[(cx * ny + cy) * nz + ((cz + 1) % nz)]
                        az = di[1] * zc + bx[0] * (zc - xm) + bx[1] * (zc - xp) + by[0] * (zc - ym) + by[1] * (zc - yp) + bz[0] * (zc - zm) + bz[1] * (zc - zp)
                        res_f[idx] = r[idx] - az
        nx2, ny2, nz2 = (nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2
        rc = [0.0] * (nx2 * ny2 * nz2)
        for cx in range(nx2):
            for cy in range(ny2):
                for cz in range(nz2):
                    s = 0.0
                    for dx_i in (0, 1):
                        if 2 * cx + dx_i < nx:
                            for dy_i in (0, 1):
                                if 2 * cy + dy_i < ny:
                                    for dz_i in (0, 1):
                                        if 2 * cz + dz_i < nz:
                                            s += res_f[((2 * cx + dx_i) * ny + (2 * cy + dy_i)) * nz + (2 * cz + dz_i)]
                    rc[(cx * ny2 + cy) * nz2 + cz] = s
        return rc, res_f

    def prolong_black(lvl, z, ec, r):
        (nx, ny, nz), (_, _, _, diag) = lvl
        ny2, nz2 = (ny + 1) // 2, (nz + 1) // 2
        zp = [0.0] * (nx * ny * nz)
        for cx in range(nx):
            for cy in range(ny):
                for cz in range(nz):
                    idx = (cx * ny + cy) * nz + cz
                    if diag[idx][2] != 0.0:
                        zp[idx] = z[idx] + ec[((cx // 2) * ny2 + (cy // 2)) * nz2 + (cz // 2)]
        return rb_half(lvl, zp, r, 1, 1.0)

    l0 = build_l0()
    l1 = coarsen(l0)
    l2 = coarsen(l1)
    l3 = coarsen(l2)
    l4 = coarsen(l3)

    def coarse14(r1):
        if l1[0][0] * l1[0][1] * l1[0][2] <= 1:
            return init_rb(l1, r1)
        z1a = init_rb(l1, r1)
        r2, _ = res_restrict(l1, r1, z1a)
        if l2[0][0] * l2[0][1] * l2[0][2] <= 1:
            e2 = init_rb(l2, r2)
        else:
            z2a = init_rb(l2, r2)
            r3, _ = res_restrict(l2, r2, z2a)
            if l3[0][0] * l3[0][1] * l3[0][2] <= 1:
                e3 = init_rb(l3, r3)
            else:
                z3a = init_rb(l3, r3)
                r4, _ = res_restrict(l3, r3, z3a)
                if l4[0][0] * l4[0][1] * l4[0][2] <= 1:
                    e4 = init_rb(l4, r4)
                else:
                    e4 = init_rb(l4, r4)
                    for _ in range(5):
                        e4 = rb_half(l4, rb_half(l4, e4, r4, 0, 1.45), r4, 1, 1.45)
                    for _ in range(5):
                        e4 = rb_half(l4, rb_half(l4, e4, r4, 1, 1.45), r4, 0, 1.45)
                e3 = rb_half(l3, prolong_black(l3, z3a, e4, r3), r3, 0, 1.0)
            e2 = rb_half(l2, prolong_black(l2, z2a, e3, r2), r2, 0, 1.0)
        e1b = rb_half(l1, prolong_black(l1, z1a, e2, r1), r1, 0, 1.0)
        return rb_half(l1, rb_half(l1, e1b, r1, 1, 1.0), r1, 0, 1.0)

    p = list(p0)
    _, res0 = res_restrict(l0, b0, p)
    for _ in range(3):
        p0a = rb_half(l0, rb_half(l0, p, b0, 0, 1.0), b0, 1, 1.0)
        r1, _ = res_restrict(l0, b0, p0a)
        e1 = coarse14(r1)
        p0b = rb_half(l0, prolong_black(l0, p0a, e1, b0), b0, 0, 1.0)
        p = rb_half(l0, rb_half(l0, p0b, b0, 1, 1.0), b0, 0, 1.0)
    _, res_end = res_restrict(l0, b0, p)
    norm0 = math.sqrt(sum(v * v for v in res0))
    norm1 = math.sqrt(sum(v * v for v in res_end))
    return p, norm0, norm1


def oracle_if4_prgh_mg(grid, dims, cfg):
    """
    64-bit reference oracle for sync-free 5-level `if4_prgh_mg` (`3 x V(1, 2)` + L4 SSOR).
    """
    omega_eff = max((1.0 + cfg[5]) * cfg[4], 0.1)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    active, bx_a, by_a, bz_a, dex_a, b0, p0 = [], [], [], [], [], [], []
    for idx, c in enumerate(grid):
        bc = c[3]
        rho_c = rho_of(c[0])
        ns_c = not_solid_of(bc)
        xm, xp = nbr_m[0][idx], nbr_p[0][idx]
        ym, yp = nbr_m[1][idx], nbr_p[1][idx]
        zm, zp = nbr_m[2][idx], nbr_p[2][idx]
        bx = ((2.0 / (rho_c + rho_of(xm[0]))) * (ns_c * not_solid_of(xm[3])), (2.0 / (rho_c + rho_of(xp[0]))) * (ns_c * not_solid_of(xp[3])))
        by = ((2.0 / (rho_c + rho_of(ym[0]))) * (ns_c * not_solid_of(ym[3])), (2.0 / (rho_c + rho_of(yp[0]))) * (ns_c * not_solid_of(yp[3])))
        bz = ((2.0 / (rho_c + rho_of(zm[0]))) * (ns_c * not_solid_of(zm[3])), (2.0 / (rho_c + rho_of(zp[0]))) * (ns_c * not_solid_of(zp[3])))
        b_sum = bx[0] + bx[1] + by[0] + by[1] + bz[0] + bz[1]
        ac = 1.0 if (is_fluid_of(bc) > 0.5 and b_sum > 1.0e-12) else 0.0
        w = 0.5 * sponge_of(bc)
        d_ex = ac * (w / ((1.0 - w) * omega_eff)) * b_sum
        active.append(ac)
        bx_a.append(bx); by_a.append(by); bz_a.append(bz); dex_a.append(d_ex)
        b0.append(-c[9] * ac)
        p0.append(c[7] * ac)
    p_sol, norm0, norm1 = cut_mg_solve_periodic_5s_py(active, bx_a, by_a, bz_a, dex_a, b0, p0, dims)
    assert norm1 < 2e-3 * max(norm0, 1e-12), f"if4_prgh_mg residual {norm0:.3e} -> {norm1:.3e}"
    return [
        (c[0], c[1], c[2], c[3], c[4], c[5], c[6], p_sol[i] * active[i], c[7], c[9])
        for i, c in enumerate(grid)
    ]


def oracle_if5_vel_correct(grid, dims, cfg):
    """
    Balanced-force cell velocity projection from converged `p_rgh` + sponge/atmosphere BCs,
    with CFL-derived overflow velocity safety guard `u_cap = 2.5 * dx / max(dt, 1e-12)` (`Co_axis <= 2.5`).
    """
    dt, dx, u_inf, _, _, _ = cfg
    u_cap = 2.5 * dx / max(dt, 1e-12)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    out = []
    targets = (u_inf, 0.0, 0.0)
    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, us, vs, ws, p_rgh, p_prev, rhs = c
        fl = is_fluid_of(bc)
        atm = is_atm_of(bc)
        ns_c = not_solid_of(bc)
        sp = sponge_of(bc)
        rho_c = rho_of(alpha)
        vel_s = (us, vs, ws)
        cz_m = nbr_m[2][idx]
        cz_m_vel = (cz_m[4], cz_m[5], cz_m[6])

        vel_new = []
        for ax in range(3):
            cm = nbr_m[ax][idx]
            cp = nbr_p[ax][idx]
            op_p = ns_c * not_solid_of(cp[3])
            op_m = ns_c * not_solid_of(cm[3])
            rho_p = rho_of(cp[0])
            rho_m = rho_of(cm[0])
            bp = (2.0 / (rho_c + rho_p)) * op_p
            bm = (2.0 / (rho_c + rho_m)) * op_m
            gzf_p = 0.5 * (gz + cp[2])
            gzf_m = 0.5 * (cm[2] + gz)
            gp_p = bp * ((cp[7] - p_rgh) - gzf_p * (rho_p - rho_c)) / dx
            gp_m = bm * ((p_rgh - cm[7]) - gzf_m * (rho_c - rho_m)) / dx
            wt = max(1.0, op_p + op_m)
            vc = clamp_py((vel_s[ax] - dt * (gp_p + gp_m) / wt) * fl, -u_cap, u_cap)
            v_sp = (1.0 - sp) * vc + sp * targets[ax] * fl
            vel_new.append(fl * v_sp + atm * cz_m_vel[ax])

        out.append((alpha, nu_t, gz, bc, vel_new[0], vel_new[1], vel_new[2], p_rgh, p_prev, rhs))
    return out


def oracle_if5_vof_vel_step(grid, dims, cfg):
    """
    Consistent coupled VOF 2-subcycle advance + matched velocity correction from post-Poisson
    state `(alpha^n, u*, p_rgh^n)`:
      1. Computes frozen projected face Courant numbers `phi_lam = clamp((0.5*dt/dx)*u_f^proj, -0.165, 0.165)`
         and east-face VOF openness masks ONCE from `(alpha^n, u*, p_rgh^n)`.
      2. Runs 2 subcycles of 2-pass Zalesak-MULES + 3D CICSAM on `alpha` using that frozen flux.
      3. Corrects velocity `u* -> u^{n+1}` with `oracle_if5_vel_correct` using the ORIGINAL `alpha^n`.
      4. Shifts `p_rgh` continuously by `(rho(alpha^{n+1}) - rho(alpha^n)) * gz` on fluid cells to keep
         `p_tot = p_rgh - rho*gz` continuous and preserve exact `z_ref` shift invariance across finite sweeps.
    """
    dt, dx, _, c_alpha, _, _ = cfg
    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]

    # 1. Precompute frozen unclipped full-step (open_vof, phi_full) on east faces
    op_axes = []
    phi_full_axes = []
    max_phi = 0.0
    for ax in range(3):
        ops = []
        phis = []
        for idx, cL in enumerate(grid):
            cR = nbr_p1[ax][idx]
            aL, _, gzL, bcL, uL, vL, wL, pL, _, _ = cL
            aR, _, gzR, bcR, uR, vR, wR, pR, _, _ = cR
            velL = (uL, vL, wL)[ax]
            velR = (uR, vR, wR)[ax]
            open_vof = is_fluid_of(bcL) * is_fluid_of(bcR)
            rhoL = rho_of(aL)
            rhoR = rho_of(aR)
            betaF = 2.0 / (rhoL + rhoR)
            gzF = 0.5 * (gzL + gzR)
            dpBf = (pR - pL) - gzF * (rhoR - rhoL)
            phiRaw = (0.5 * (velL + velR) - (dt / dx) * betaF * dpBf) * open_vof
            phiFull = (dt / dx) * phiRaw * open_vof
            max_phi = max(max_phi, abs(phiFull))
            ops.append(open_vof)
            phis.append(phiFull)
        op_axes.append(ops)
        phi_full_axes.append(phis)

    n_sub = vof_adaptive_subcycles_py(max_phi)
    inv_n = 1.0 / float(n_sub)
    phi_axes = [[clamp_py(p * inv_n, -0.165, 0.165) for p in phis] for phis in phi_full_axes]

    op_w_axes = [shift3d_grid(op_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    op_ee_axes = [shift3d_grid(op_axes[ax], dims, d) for ax, d in enumerate(axes)]

    # 2. Adaptive Zalesak-MULES + 3D CICSAM subcycles with frozen (op, phi_sub)
    a_cur = [c[0] for c in grid]
    for _ in range(n_sub):
        am1 = [shift3d_grid(a_cur, dims, (-d[0], -d[1], -d[2])) for d in axes]
        ap1 = [shift3d_grid(a_cur, dims, d) for d in axes]
        ap2 = [shift3d_grid(a_cur, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

        gsq = []
        for idx, ac in enumerate(a_cur):
            s = 0.0
            for ax in range(3):
                am_ref = lerp_py(ac, am1[ax][idx], op_w_axes[ax][idx])
                ap_ref = lerp_py(ac, ap1[ax][idx], op_axes[ax][idx])
                da = 0.5 * (ap_ref - am_ref)
                s += da * da
            gsq.append(s)
        gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

        # Compute east fluxes once
        ex_axes = []
        for ax in range(3):
            ef = []
            for idx, aL in enumerate(a_cur):
                aLL = am1[ax][idx]
                aR = ap1[ax][idx]
                aRR = ap2[ax][idx]
                aLL_ref = lerp_py(aL, aLL, op_w_axes[ax][idx])
                aRR_ref = lerp_py(aR, aRR, op_ee_axes[ax][idx])
                phiLam = phi_axes[ax][idx]
                pos = phiLam >= 0.0
                don = aL if pos else aR
                acc = aR if pos else aL
                upr = aLL_ref if pos else aRR_ref
                f_upw = phiLam * don
                c_cfl = min(abs(phiLam), 1.0)
                omc = 1.0 - c_cfl
                pc = c_cfl * omc
                d_up = don - upr
                d_dn = acc - don
                da_sq = (aR - aL) ** 2
                g3d = max(da_sq, 0.5 * (gsq[idx] + gsq_p1[ax][idx]))
                gam = min(1.0, (1.5 * da_sq) / (g3d + 1e-8))
                s_up = 1.0 if d_up >= 0.0 else -1.0
                s_ph = 1.0 if pos else -1.0
                uV = s_up * d_up
                dV = max(0.0, s_up * d_dn)
                mVl = (pc * uV * dV) / (uV + dV + 1e-6)
                chiC = min(c_cfl * dV, omc * uV)
                cuq = min(chiC, pc * (uV + 3.0 * dV) * 0.125)
                mCic = lerp_py(cuq, chiC, gam)
                a_anti = (s_ph * s_up) * lerp_py(mVl, mCic, w_cic)
                ef.append((f_upw, a_anti))
            ex_axes.append(ef)

        wx_axes = [shift3d_grid(ex_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
        r_lims = []
        for idx, ac in enumerate(a_cur):
            div_upw = 0.0
            p_in = 0.0
            p_out = 0.0
            for ax in range(3):
                ue, ae = ex_axes[ax][idx]
                uw, aw = wx_axes[ax][idx]
                div_upw += ue - uw
                p_in += max(-ae, 0.0) + max(aw, 0.0)
                p_out += max(ae, 0.0) + max(-aw, 0.0)
            a_low = ac - div_upw
            rP = min(1.0, max(0.0, 1.0 - a_low) / (p_in + 1e-12))
            rM = min(1.0, max(0.0, a_low) / (p_out + 1e-12))
            r_lims.append((rP, rM))

        r_p1 = [shift3d_grid(r_lims, dims, d) for d in axes]
        ftot_axes = []
        for ax in range(3):
            ft = []
            for idx in range(len(a_cur)):
                ue, ae = ex_axes[ax][idx]
                rL = r_lims[idx]
                rR = r_p1[ax][idx]
                lim = min(rL[1], rR[0]) if ae >= 0.0 else min(rL[0], rR[1])
                ft.append(ue + ae * lim)
            ftot_axes.append(ft)
        ftot_w = [shift3d_grid(ftot_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]

        a_next = []
        for idx, (ac, c) in enumerate(zip(a_cur, grid)):
            div_tot = sum(ftot_axes[ax][idx] - ftot_w[ax][idx] for ax in range(3))
            gz, bc = c[2], c[3]
            a_adv = clamp_py(ac - div_tot, 0.0, 1.0)
            sp = sponge_of(bc)
            a_inf = 1.0 if gz < 0.0 else 0.0
            a_sp = lerp_py(a_adv, a_inf, sp)
            a_next.append(clamp_py(a_sp, 0.0, 1.0) * is_fluid_of(bc))
        a_cur = a_next

    # 3. Velocity correction using ORIGINAL grid (alpha^n, u*, p_rgh^n) + continuous p_rgh shift
    vel_cells = oracle_if5_vel_correct(grid, dims, cfg)
    out = []
    for c_old, c_vel, a_new in zip(grid, vel_cells, a_cur):
        a_old, nu_t, gz, bc, _, _, _, p_old, _, rhs = c_old
        _, _, _, _, u_n, v_n, w_n, _, _, _ = c_vel
        p_warm = (p_old + (rho_of(a_new) - rho_of(a_old)) * gz) * is_fluid_of(bc)
        out.append((a_new, nu_t, gz, bc, u_n, v_n, w_n, p_warm, p_old, rhs))
    return out


def oracle_if1_plic_advect(grid, dims, cfg):
    import plic_vof_oracle as pvo
    dt, dx, _, _, _, _ = cfg
    dt_inv_dx = dt / dx
    u_cap = 2.5 * dx / max(dt, 1e-12)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    g_pres = []
    for idx, c in enumerate(grid):
        if c[3] <= -0.5:
            g_pres.append((0.0, 0.0, 0.0))
            continue
        rho_c = rho_of(c[0])
        gz = c[2]
        p_rgh = c[7]
        gp_vec = []
        for ax in range(3):
            cm = nbr_m1[ax][idx]
            cp = nbr_p1[ax][idx]
            op_p = not_solid_of(cp[3])
            op_m = not_solid_of(cm[3])
            gp_p = (2.0 / (rho_c + rho_of(cp[0]))) * ((cp[7] - p_rgh) - 0.5 * (gz + cp[2]) * (rho_of(cp[0]) - rho_c)) if op_p > 0.5 else 0.0
            gp_m = (2.0 / (rho_c + rho_of(cm[0]))) * ((p_rgh - cm[7]) - 0.5 * (cm[2] + gz) * (rho_c - rho_of(cm[0]))) if op_m > 0.5 else 0.0
            dt_step = 0.5 * dt_inv_dx if (op_p + op_m) > 1.5 else dt_inv_dx
            gp_vec.append(dt_step * (gp_p + gp_m))
        g_pres.append((gp_vec[0], gp_vec[1], gp_vec[2]))
    g_p1 = [shift3d_grid(g_pres, dims, d) for d in axes]

    op_full_x, op_full_y, op_full_z = [], [], []
    a0, v0 = [], []
    max_phi = 0.0
    for idx, cL in enumerate(grid):
        aL, _, gzL, bcL, uL, vL, wL, pL, _, _ = cL
        gc = g_pres[idx]
        for ax, lst in ((0, op_full_x), (1, op_full_y), (2, op_full_z)):
            cR = nbr_p1[ax][idx]
            aR, _, gzR, bcR, uR, vR, wR, pR, _, _ = cR
            if bcL <= -0.5 or bcR <= -0.5:
                lst.append((0.0, 0.0))
            else:
                gr = g_p1[ax][idx]
                u_star_l = (uL + gc[0], vL + gc[1], wL + gc[2])[ax]
                u_star_r = (uR + gr[0], vR + gr[1], wR + gr[2])[ax]
                rhoL, rhoR = rho_of(aL), rho_of(aR)
                betaF = 2.0 / (rhoL + rhoR)
                gzF = 0.5 * (gzL + gzR)
                dpBf = (pR - pL) - gzF * (rhoR - rhoL)
                phiRaw = 0.5 * (u_star_l + u_star_r) - dt_inv_dx * betaF * dpBf
                phiFull = dt_inv_dx * phiRaw
                max_phi = max(max_phi, abs(phiFull))
                lst.append((1.0, phiFull))
        a0.append(aL)
        v0.append((uL, vL, wL))

    n_pairs = vof_adaptive_plic_pairs_py(max_phi)
    inv_n = 0.5 / float(n_pairs)
    op_x = [(o, clamp_py(p * inv_n, -0.165, 0.165)) for o, p in op_full_x]
    op_y = [(o, clamp_py(p * inv_n, -0.165, 0.165)) for o, p in op_full_y]
    op_z = [(o, clamp_py(p * inv_n, -0.165, 0.165)) for o, p in op_full_z]

    ones = [1.0] * len(grid)
    a_cur, v_cur = a0, v0
    for _ in range(n_pairs):
        a1_raw, v1_raw = pvo.plic_mom_wy_step_volfrac_xyz(a_cur, v_cur, ones, op_x, op_y, op_z, dims, u_cap, cancel_dil3=True, f32=True, gate_open=False)
        a1, v1 = [], []
        for c, a, v in zip(grid, a1_raw, v1_raw):
            gz, bc = c[2], c[3]
            if bc <= -0.5:
                a1.append(0.0)
                v1.append(v if bc < -1.75 else (0.0, 0.0, 0.0))
            else:
                a_adv = clamp_py(a, 0.0, 1.0)
                a_inf = 1.0 if gz < 0.0 else 0.0
                a1.append(clamp_py(lerp_py(a_adv, a_inf, sponge_of(bc)), 0.0, 1.0))
                v1.append(v)

        a2_raw, v2_raw = pvo.plic_mom_wy_step_volfrac_zyx(a1, v1, ones, op_x, op_y, op_z, dims, u_cap, cancel_dil3=True, f32=True, gate_open=False)
        v2_zm = shift3d_grid(v2_raw, dims, (0, 0, -1))
        a_next, v_next = [], []
        for c, a, v, vzm in zip(grid, a2_raw, v2_raw, v2_zm):
            gz, bc = c[2], c[3]
            if bc <= -0.5:
                a_next.append(0.0)
                v_next.append(vzm if bc < -1.75 else (0.0, 0.0, 0.0))
            else:
                a_adv = clamp_py(a, 0.0, 1.0)
                a_inf = 1.0 if gz < 0.0 else 0.0
                a_next.append(clamp_py(lerp_py(a_adv, a_inf, sponge_of(bc)), 0.0, 1.0))
                v_next.append(v)
        a_cur, v_cur = a_next, v_next

    out = []
    for c, a_new, v_new in zip(grid, a_cur, v_cur):
        a_old, nu_t, gz, bc, _, _, _, p_old, _, rhs = c
        if bc <= -0.5:
            out.append((a_new, nu_t, gz, bc, v_new[0], v_new[1], v_new[2], 0.0, p_old, rhs))
        else:
            p_warm = p_old + (rho_of(a_new) - rho_of(a_old)) * gz
            out.append((a_new, nu_t, gz, bc, v_new[0], v_new[1], v_new[2], p_warm, p_old, rhs))
    return out


def oracle_if6_cfl_diag(grid, dims, cfg):
    dt, dx = cfg[0], cfg[1]
    dt_over_dx = dt / dx
    u_cap = 2.5 * dx / max(dt, 1e-12)
    u_clip_thr = 0.99 * u_cap
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    max_co = max_uw = max_ua = vel_hits = vof_hits = max_phi = 0.0
    for idx, c in enumerate(grid):
        bc = c[3]
        if bc <= -0.5:
            continue
        vx, vy, vz = abs(c[4]), abs(c[5]), abs(c[6])
        um = max(vx, vy, vz)
        max_co = max(max_co, um * dt_over_dx)
        if c[0] >= 0.5:
            max_uw = max(max_uw, um)
        else:
            max_ua = max(max_ua, um)
        vel_hits += (1.0 if vx >= u_clip_thr else 0.0) + (1.0 if vy >= u_clip_thr else 0.0) + (1.0 if vz >= u_clip_thr else 0.0)
        for ax in range(3):
            cR = nbr_p[ax][idx]
            if cR[3] <= -0.5:
                pf = 0.0
            else:
                pf = abs(0.5 * (c[4 + ax] + cR[4 + ax]) * dt_over_dx)
            max_phi = max(max_phi, pf)
            if pf > 2.64:
                vof_hits += 1.0
    return ((max_co, max_uw), ((max_ua, vel_hits), (vof_hits, max_phi)))


def oracle_if6_two_phase_forces(grid, dims, cfg):
    """
    OpenFOAM `postProcessing/forces` + global two-phase conservation reducer:
      Returns: ((water_vol, mixture_ke), ((px_mom, pz_mom), (fx_craft, fz_craft)))
      where:
        - water_vol  = sum_{fluid} alpha * dx^3
        - mixture_ke = sum_{fluid} 0.5 * rho(alpha) * |u|^2 * dx^3
        - px_mom     = sum_{fluid} rho(alpha) * u * dx^3
        - pz_mom     = sum_{fluid} rho(alpha) * w * dx^3
        - (fx_craft, fz_craft) = total static pressure p = p_rgh - rho(alpha)*gz + VOF-mixture viscous
          shear force exerted by fluid cells on adjacent immersed craft/obstacle faces (bc == -1.25)!
    """
    _, dx, _, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    dv = dx * dx * dx
    area = dx * dx
    water_vol = 0.0
    mix_ke = 0.0
    px_mom = 0.0
    pz_mom = 0.0
    fx_craft = 0.0
    fz_craft = 0.0

    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, u, v, w, p_rgh, _, _ = c
        fl = is_fluid_of(bc)
        rho_c = rho_of(alpha)
        nu_mol = mu_of(alpha) / rho_c
        p_tot = p_rgh - rho_c * gz

        water_vol += fl * alpha * dv
        mix_ke    += fl * 0.5 * rho_c * (u * u + v * v + w * w) * dv
        px_mom    += fl * rho_c * u * dv
        pz_mom    += fl * rho_c * w * dv

        # Check adjacent immersed craft/obstacle faces (`is_craft == 1`) along x (ax=0), y (ax=1), z (ax=2)
        # Plus Spalding (1961) tangential wall shear force (exact Newton's 3rd law counterpart to if2)!
        cr_xp = is_craft_of(nbr_p[0][idx][3])
        cr_xm = is_craft_of(nbr_m[0][idx][3])
        cr_yp = is_craft_of(nbr_p[1][idx][3])
        cr_ym = is_craft_of(nbr_m[1][idx][3])
        cr_zp = is_craft_of(nbr_p[2][idx][3])
        cr_zm = is_craft_of(nbr_m[2][idx][3])

        vel_c = (u, v, w)
        tau_x = spalding_axis_wall_stress_py(vel_c, 0, rho_c, nu_mol, dx, fl * (cr_xp + cr_xm))
        tau_y = spalding_axis_wall_stress_py(vel_c, 1, rho_c, nu_mol, dx, fl * (cr_yp + cr_ym))
        tau_z = spalding_axis_wall_stress_py(vel_c, 2, rho_c, nu_mol, dx, fl * (cr_zp + cr_zm))
        fx_craft += fl * (cr_xp - cr_xm) * p_tot * area + (tau_x[0] + tau_y[0] + tau_z[0]) * area
        fz_craft += fl * (cr_zp - cr_zm) * p_tot * area + (tau_x[2] + tau_y[2] + tau_z[2]) * area

    return ((water_vol, mix_ke), ((px_mom, pz_mom), (fx_craft, fz_craft)))


def j_diag6(d):
    (wv, ke), ((px, pz), (fx, fz)) = d
    return jpair(jpair(float(wv), float(ke)), jpair(jpair(float(px), float(pz)), jpair(float(fx), float(fz))))


def j_wrench8(w):
    (wv, ke), ((fx, fy, fz), (mx, my, mz)) = w
    return jpair(
        jpair(float(wv), float(ke)),
        jpair(
            jpair(float(fx), jpair(float(fy), float(fz))),
            jpair(float(mx), jpair(float(my), float(mz))),
        ),
    )


# =============================================================================
# 64-bit Reference Oracles for SDF Cut-Cell + Shared Spalding interFoam (`if0_sdf`..`if6_sdf`)
# Cell tuple (15 floats): (alpha, nu_t, gz, bc, phi, chi, u, v, w, p_rgh, p_prev, rhs, open_x, open_y, open_z)
# =============================================================================

def j_sdf_cell(c):
    alpha, nu_t, gz, bc, phi, chi, u, v, w, p_rgh, p_prev, rhs, ox, oy, oz = [float(x) for x in c]
    meta6 = jpair(jpair(jpair(alpha, nu_t), jpair(gz, bc)), jpair(phi, chi))
    dyn9 = jpair(jpair(u, jpair(v, w)), jpair(jpair(p_rgh, jpair(p_prev, rhs)), jpair(ox, jpair(oy, oz))))
    return jpair(meta6, dyn9)


def j_cav_cfg(cav):
    dp_cav, p_reg, c_v, c_c, n0, a_nuc = [float(x) for x in cav]
    return jpair(jpair(dp_cav, p_reg), jpair(jpair(c_v, c_c), jpair(n0, a_nuc)))


def pack_sdf_cav_input_binary(path, cells_flat_15, dims, cfg, cav):
    dt, dx, u_inf, c_alpha, omega_j, beta_hb = cfg
    dp_cav, p_reg, c_v, c_c, n0, a_nuc = cav
    nx, ny, nz = dims
    tail = [
        float(nx), float(ny), float(nz),
        float(dt), float(dx), float(u_inf), float(c_alpha), float(omega_j), float(beta_hb),
        float(dp_cav), float(p_reg), float(c_v), float(c_c), float(n0), float(a_nuc),
    ]
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(cells_flat_15)}f", *cells_flat_15))
        f.write(struct.pack(f"<{len(tail)}f", *tail))
    return len(cells_flat_15) + len(tail)


def pack_sdf_input_binary(path, cells_flat_15, dims, cfg):
    dt, dx, u_inf, c_alpha, omega_j, beta_hb = cfg
    nx, ny, nz = dims
    tail = [
        float(nx), float(ny), float(nz),
        float(dt), float(dx), float(u_inf), float(c_alpha), float(omega_j), float(beta_hb),
    ]
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(cells_flat_15)}f", *cells_flat_15))
        f.write(struct.pack(f"<{len(tail)}f", *tail))
    return len(cells_flat_15) + len(tail)


def sdf_smoothstep_chi_py(phi, eps_sdf):
    sig = clamp_py(0.5 - phi / (2.0 * eps_sdf), 0.0, 1.0)
    return sig * sig * (3.0 - 2.0 * sig)


def sdf_fluid_ap_py(chi):
    return clamp_py(1.0 - chi, 0.0, 1.0)


def sdf_cell_vol_frac_py(chi):
    return 1.0


def sdf_is_fluid_py(c):
    return c[3] > -0.5 and c[4] > 0.0


def sdf_is_p_active_py(c):
    return sdf_is_fluid_py(c) or c[3] < -1.75


def sdf_face_open_bin_py(nb, op_geom):
    return 1.0 if (sdf_is_p_active_py(nb) and op_geom > 0.0) else 0.0


def sdf_face_open_vof_py(nb, op_geom):
    return 1.0 if (sdf_is_fluid_py(nb) and op_geom > 0.0) else 0.0


def sdf_face_is_body_cut_py(nb, op_geom):
    return nb[3] > -0.5 and (nb[4] <= 0.0 or op_geom <= 0.0)


def sdf_face_openings(phi_at, dx, bc=None):
    """
    Open-area fractions of every cell's east faces in x, y and z, matching the `if0_sdf*` geometry kernels.

    Each face takes 5x5 sub-cell geometric samples and seals thin-body crossings:
      - strictly between two fluid cell centers (`phi_l > 0 & phi_r > 0 & min_{1/6..5/6}(phi) <= 0`), or
      - centered on a 1-cell-thick sheet (`phi_l <= 0` or `phi_r <= 0` flanked by fluid on both sides),
        sealing the nearer/equal face so the active cut-cell never short-circuits across a thin sheet.
    """
    def nbr(a, k, ax):
        return np.roll(a, -k, ax)

    phi = np.asarray(phi_at((0.0, 0.0, 0.0)), dtype=float)
    steps = [0.2 * i - 0.4 for i in range(5)]
    eps_tie = 1.0e-4 * dx
    out = []
    for ax in range(3):
        area = np.zeros_like(phi)
        for u in steps:
            for v in steps:
                off = [u, v]
                off.insert(ax, 0.5)
                area += np.clip(0.5 + np.asarray(phi_at(tuple(off)), dtype=float) * 5.0 / dx, 0.0, 1.0)
        fc_min = np.full_like(phi, np.inf)
        for t in (1.0 / 6.0, 2.0 / 6.0, 0.5, 4.0 / 6.0, 5.0 / 6.0):
            s_off = [0.0, 0.0]
            s_off.insert(ax, t)
            fc_min = np.minimum(fc_min, np.asarray(phi_at(tuple(s_off)), dtype=float))
        phi_ll, phi_l, phi_r, phi_rr = nbr(phi, -1, ax), phi, nbr(phi, 1, ax), nbr(phi, 2, ax)
        thin_between = (phi_l > 0.0) & (phi_r > 0.0) & (fc_min <= 0.0)
        thin_at_l = (phi_l <= 0.0) & (phi_ll > 0.0) & (phi_r > 0.0) & (phi_r <= phi_ll + eps_tie)
        thin_at_r = (phi_r <= 0.0) & (phi_l > 0.0) & (phi_rr > 0.0) & (phi_l <= phi_rr + eps_tie)
        out.append(np.where(thin_between | thin_at_l | thin_at_r, 0.0, area / 25.0))
    return np.stack(out, axis=-1)


def spalding_wall_law_py(u_tan, y_wall, nu_mol, kappa=0.41, inv_e=1.0 / 9.8):
    e_val = 1.0 / inv_e
    inv_k = 1.0 / kappa
    nu_safe = max(nu_mol, 1e-12)
    y_safe = max(y_wall, 1e-12)
    u_pos = max(u_tan, 0.0)
    rey = (u_pos * y_safe) / nu_safe
    if rey <= 0.0:
        u_plus = 0.0
    else:
        u_visc = math.sqrt(rey)
        u_rough = max(1.0, inv_k * math.log(1.0 + e_val * rey * 0.05))
        u_log = max(1.0, inv_k * math.log(1.0 + e_val * (rey / u_rough)))
        u_plus = min(u_visc, u_log)
        for _ in range(6):
            yp, dyp, _ = spalding_yplus_deriv_py(u_plus, kappa, inv_e)
            u_plus = clamp_py(u_plus - (u_plus * yp - rey) / max(yp + u_plus * dyp, 1e-12), 0.0, 60.0)
    y_plus, _, exc = spalding_yplus_deriv_py(u_plus, kappa, inv_e)
    u_tau = (nu_safe * y_plus) / y_safe
    nu_t_wall = (nu_safe * (inv_e * exc) / max(u_plus, 1e-12)) if u_plus > 1e-12 else 0.0
    return u_tau, nu_t_wall


def spalding_axis_wall_stress_py(vel_c, ax, rho_c, nu_mol, dx, n_wall_faces):
    if n_wall_faces > 0.5:
        u_tan = (
            0.0 if ax == 0 else vel_c[0],
            0.0 if ax == 1 else vel_c[1],
            0.0 if ax == 2 else vel_c[2],
        )
        u_tan_sq = u_tan[0] * u_tan[0] + u_tan[1] * u_tan[1] + u_tan[2] * u_tan[2]
        u_tan_mag = math.sqrt(u_tan_sq + 1e-24)
        u_tau, _ = spalding_wall_law_py(u_tan_mag if u_tan_sq > 1e-24 else 0.0, 0.5 * dx, nu_mol)
        tau_mag = rho_c * (u_tau * u_tau) * n_wall_faces
        scale = (tau_mag / u_tan_mag) if u_tan_sq > 1e-24 else 0.0
        return (u_tan[0] * scale, u_tan[1] * scale, u_tan[2] * scale)
    return (0.0, 0.0, 0.0)


def gcibm_axis_grad_fluid_py(phi_c, phi_m, phi_p, bad_m, bad_p):
    g_cen = 0.5 * (phi_p - phi_m)
    if not bad_m and not bad_p:
        return g_cen
    if bad_m and not bad_p:
        return phi_p - phi_c
    if not bad_m and bad_p:
        return phi_c - phi_m
    return g_cen


def gcibm_fluid_normal_py(phi_c, pxm, pxp, pym, pyp, pzm, pzp, bad_xm, bad_xp, bad_ym, bad_yp, bad_zm, bad_zp):
    gx = gcibm_axis_grad_fluid_py(phi_c, pxm, pxp, bad_xm, bad_xp)
    gy = gcibm_axis_grad_fluid_py(phi_c, pym, pyp, bad_ym, bad_yp)
    gz = gcibm_axis_grad_fluid_py(phi_c, pzm, pzp, bad_zm, bad_zp)
    inv_mag = 1.0 / math.sqrt(gx * gx + gy * gy + gz * gz + 1e-12)
    return [gx * inv_mag, gy * inv_mag, gz * inv_mag]


def gcibm_ghost_mirror_py(phi_c, dx, rx, ry, rz, n_hat, d_ip_min=0.25):
    d_c = phi_c / dx
    d_g_raw = d_c + rx * n_hat[0] + ry * n_hat[1] + rz * n_hat[2]
    d_g = min(d_g_raw, -0.02)
    d_ip = max(-d_g, max(d_c, d_ip_min))
    s = d_ip - d_g
    off = [
        clamp_py(rx + s * n_hat[0], -1.0, 1.0),
        clamp_py(ry + s * n_hat[1], -1.0, 1.0),
        clamp_py(rz + s * n_hat[2], -1.0, 1.0),
    ]
    return off, d_g / d_ip, d_ip


def gcibm_interp_fluid8_vec3_py(u000, u100, u010, u001, u110, u101, u011, u111,
                                ok100, ok010, ok001, ok110, ok101, ok011, ok111, off):
    ax = min(abs(off[0]), 1.0)
    ay = min(abs(off[1]), 1.0)
    az = min(abs(off[2]), 1.0)
    mx, my, mz = 1.0 - ax, 1.0 - ay, 1.0 - az
    w000 = mx * my * mz
    w100 = ax * my * mz if ok100 else 0.0
    w010 = mx * ay * mz if ok010 else 0.0
    w001 = mx * my * az if ok001 else 0.0
    w110 = ax * ay * mz if ok110 else 0.0
    w101 = ax * my * az if ok101 else 0.0
    w011 = mx * ay * az if ok011 else 0.0
    w111 = ax * ay * az if ok111 else 0.0
    inv_w = 1.0 / max(w000 + w100 + w010 + w001 + w110 + w101 + w011 + w111, 1.0e-12)
    return [
        (u000[j] * w000 + u100[j] * w100 + u010[j] * w010 + u001[j] * w001 +
         u110[j] * w110 + u101[j] * w101 + u011[j] * w011 + u111[j] * w111) * inv_w
        for j in range(3)
    ]


def if_sdf_interp_fluid8_py(grid, dims, idx, c, cm1, cp1, off):
    nx, ny, nz = dims
    yz = ny * nz
    ix = idx // yz
    rem = idx % yz
    iy = rem // nz
    iz = rem % nz
    xm, ym, zm = cm1
    xp, yp, zp = cp1

    sx_pos = off[0] >= 0.0
    sy_pos = off[1] >= 0.0
    sz_pos = off[2] >= 0.0
    ix1 = (ix + 1 if ix + 1 < nx else 0) if sx_pos else (ix - 1 if ix > 0 else nx - 1)
    iy1 = (iy + 1 if iy + 1 < ny else 0) if sy_pos else (iy - 1 if iy > 0 else ny - 1)
    iz1 = (iz + 1 if iz + 1 < nz else 0) if sz_pos else (iz - 1 if iz > 0 else nz - 1)

    c100 = xp if sx_pos else xm
    c010 = yp if sy_pos else ym
    c001 = zp if sz_pos else zm
    ok100 = (sdf_is_p_active_py(xp) and c[12] > 0.0) if sx_pos else (sdf_is_p_active_py(xm) and xm[12] > 0.0)
    ok010 = (sdf_is_p_active_py(yp) and c[13] > 0.0) if sy_pos else (sdf_is_p_active_py(ym) and ym[13] > 0.0)
    ok001 = (sdf_is_p_active_py(zp) and c[14] > 0.0) if sz_pos else (sdf_is_p_active_py(zm) and zm[14] > 0.0)

    need_xy = off[0] != 0.0 and off[1] != 0.0
    need_xz = off[0] != 0.0 and off[2] != 0.0
    need_yz = off[1] != 0.0 and off[2] != 0.0
    need_xyz = need_xy and off[2] != 0.0

    c110 = grid[(ix1 * ny + iy1) * nz + iz] if need_xy else c
    c101 = grid[(ix1 * ny + iy) * nz + iz1] if need_xz else c
    c011 = grid[(ix * ny + iy1) * nz + iz1] if need_yz else c
    c111 = grid[(ix1 * ny + iy1) * nz + iz1] if need_xyz else c

    op100_110 = (c100[13] > 0.0) if sy_pos else (c110[13] > 0.0)
    op010_110 = (c010[12] > 0.0) if sx_pos else (c110[12] > 0.0)
    ok110 = need_xy and sdf_is_p_active_py(c110) and ((ok100 and op100_110) or (ok010 and op010_110))

    op100_101 = (c100[14] > 0.0) if sz_pos else (c101[14] > 0.0)
    op001_101 = (c001[12] > 0.0) if sx_pos else (c101[12] > 0.0)
    ok101 = need_xz and sdf_is_p_active_py(c101) and ((ok100 and op100_101) or (ok001 and op001_101))

    op010_011 = (c010[14] > 0.0) if sz_pos else (c011[14] > 0.0)
    op001_011 = (c001[13] > 0.0) if sy_pos else (c011[13] > 0.0)
    ok011 = need_yz and sdf_is_p_active_py(c011) and ((ok010 and op010_011) or (ok001 and op001_011))

    op110_111 = (c110[14] > 0.0) if sz_pos else (c111[14] > 0.0)
    op101_111 = (c101[13] > 0.0) if sy_pos else (c111[13] > 0.0)
    op011_111 = (c011[12] > 0.0) if sx_pos else (c111[12] > 0.0)
    ok111 = need_xyz and sdf_is_p_active_py(c111) and ((ok110 and op110_111) or (ok101 and op101_111) or (ok011 and op011_111))

    u_ip = gcibm_interp_fluid8_vec3_py(
        c[6:9], c100[6:9], c010[6:9], c001[6:9], c110[6:9], c101[6:9], c011[6:9], c111[6:9],
        ok100, ok010, ok001, ok110, ok101, ok011, ok111, off,
    )
    has_nb = (ok100 and off[0] != 0.0) or (ok010 and off[1] != 0.0) or (ok001 and off[2] != 0.0) or ok110 or ok101 or ok011 or ok111
    return u_ip, has_nb


def gcibm_ghost_vel_py(u_ip, u_w, n_hat, alpha_n, slip=1.0):
    u_rel = [u_ip[j] - u_w[j] for j in range(3)]
    u_n = u_rel[0] * n_hat[0] + u_rel[1] * n_hat[1] + u_rel[2] * n_hat[2]
    u_t = [u_rel[j] - n_hat[j] * u_n for j in range(3)]
    alpha_t = alpha_n + (1.0 - alpha_n) * slip
    return [u_w[j] + n_hat[j] * (alpha_n * u_n) + u_t[j] * alpha_t for j in range(3)]


def if_sdf_gcibm_prep_py(grid, dims, idx, c, cm1, cp1, phi2_m, phi2_p, dx):
    xm, ym, zm = cm1
    xp, yp, zp = cp1
    cut_xm = sdf_face_is_body_cut_py(xm, xm[12])
    cut_xp = sdf_face_is_body_cut_py(xp, c[12])
    cut_ym = sdf_face_is_body_cut_py(ym, ym[13])
    cut_yp = sdf_face_is_body_cut_py(yp, c[13])
    cut_zm = sdf_face_is_body_cut_py(zm, zm[14])
    cut_zp = sdf_face_is_body_cut_py(zp, c[14])

    u_m = [[n[6], n[7], n[8]] for n in cm1]
    u_p = [[n[6], n[7], n[8]] for n in cp1]
    if not (cut_xm or cut_xp or cut_ym or cut_yp or cut_zm or cut_zp):
        return [0.0, 0.0, 0.0], 0.0, u_m, u_p, ([0.0, 0.0, 0.0], False)

    phi_c = c[4]
    bad_xm = cut_xm and (xm[4] > 0.0 or phi2_m[0] > 0.0)
    bad_xp = cut_xp and (xp[4] > 0.0 or phi2_p[0] > 0.0)
    bad_ym = cut_ym and (ym[4] > 0.0 or phi2_m[1] > 0.0)
    bad_yp = cut_yp and (yp[4] > 0.0 or phi2_p[1] > 0.0)
    bad_zm = cut_zm and (zm[4] > 0.0 or phi2_m[2] > 0.0)
    bad_zp = cut_zp and (zp[4] > 0.0 or phi2_p[2] > 0.0)
    n_hat = gcibm_fluid_normal_py(
        phi_c, xm[4], xp[4], ym[4], yp[4], zm[4], zp[4],
        bad_xm, bad_xp, bad_ym, bad_yp, bad_zm, bad_zp,
    )
    cx = (1.0 if cut_xm else 0.0) + (1.0 if cut_xp else 0.0)
    cy = (1.0 if cut_ym else 0.0) + (1.0 if cut_yp else 0.0)
    cz = (1.0 if cut_zm else 0.0) + (1.0 if cut_zp else 0.0)
    d_area = (cx * abs(n_hat[0]) + cy * abs(n_hat[1]) + cz * abs(n_hat[2])) * (dx * dx)

    def _ghost(rx, ry, rz):
        off, alpha_n, _ = gcibm_ghost_mirror_py(phi_c, dx, rx, ry, rz, n_hat, 0.25)
        u_ip, _ = if_sdf_interp_fluid8_py(grid, dims, idx, c, cm1, cp1, off)
        return gcibm_ghost_vel_py(u_ip, [0.0, 0.0, 0.0], n_hat, alpha_n, 1.0)

    u_m_eff = [
        _ghost(-1.0, 0.0, 0.0) if cut_xm else u_m[0],
        _ghost(0.0, -1.0, 0.0) if cut_ym else u_m[1],
        _ghost(0.0, 0.0, -1.0) if cut_zm else u_m[2],
    ]
    u_p_eff = [
        _ghost(1.0, 0.0, 0.0) if cut_xp else u_p[0],
        _ghost(0.0, 1.0, 0.0) if cut_yp else u_p[1],
        _ghost(0.0, 0.0, 1.0) if cut_zp else u_p[2],
    ]
    probe = if_sdf_interp_fluid8_py(grid, dims, idx, c, cm1, cp1, n_hat) if d_area > 0.0 else ([0.0, 0.0, 0.0], False)
    return n_hat, d_area, u_m_eff, u_p_eff, probe


def if_sdf_spalding_from_probe_py(phi_c, probe, n_hat, d_area, dx, nu_mol):
    if d_area <= 0.0:
        return 0.0, 0.0, [0.0, 0.0, 0.0]
    u_ref, has_nb = probe
    y_ref = (phi_c + dx) if has_nb else max(phi_c, 1e-4 * dx)
    u_tan_vec, u_tan_mag = wall_tan_component_py(u_ref, n_hat)
    inv_ut = (1.0 / max(u_tan_mag, 1e-12)) if u_tan_mag > 1e-12 else 0.0
    t_hat = [v * inv_ut for v in u_tan_vec]
    u_tau, nu_t_wall = spalding_wall_law_py(u_tan_mag, y_ref, nu_mol)
    return u_tau, nu_t_wall, t_hat


def if_sdf_apply_wall_bc_active_py(vel_pred, bc, u_tau, d_area, t_hat, u_inf, dt, dx):
    if d_area > 0.0:
        dv = dx * dx * dx
        scale = -(u_tau * u_tau) * d_area * dt / dv
        vel_d = [vel_pred[j] + t_hat[j] * scale for j in range(3)]
    else:
        vel_d = list(vel_pred)
    if bc > 0.0:
        targets = (u_inf, 0.0, 0.0)
        return [lerp_py(vel_d[j], targets[j], bc) for j in range(3)]
    return vel_d


def _if0_sdf_cells(grid, phi_of, dims, grid_origin, dx_phys, eps_sdf):
    def phi_at(off):
        origin = tuple(o + d * dx_phys for o, d in zip(grid_origin, off))
        return np.array([phi_of(p) for p in grid_pts_py(dims, origin, dx_phys)]).reshape(dims)

    bc_grid = np.array([c[3] for c in grid], dtype=float).reshape(dims)
    opens = sdf_face_openings(phi_at, dx_phys, bc=bc_grid).reshape(-1, 3).tolist()
    phis = phi_at((0.0, 0.0, 0.0)).reshape(-1).tolist()
    return [
        (*c[:4], phi, sdf_smoothstep_chi_py(phi, eps_sdf) * is_fluid_of(c[3]), *c[6:12], *op)
        for c, phi, op in zip(grid, phis, opens)
    ]


def oracle_if0_sdf_two_level_geom(grid, bk, pose, dims, grid_origin, dx_phys, eps_sdf):
    cg, piv, quat, demi = pose
    rot_t = quat_to_rot_transpose(quat)
    return _if0_sdf_cells(
        grid, lambda p: sample_two_level_brick_py(bk, cg, piv, rot_t, demi, p)[0], dims, grid_origin, dx_phys, eps_sdf,
    )


def oracle_if0_sdf_two_level_craft_geom(grid, bk, pose, foils, dims, grid_origin, dx_phys, eps_sdf):
    cg, piv, quat, demi = pose
    return _if0_sdf_cells(
        grid, lambda p: eval_two_level_craft_py(bk, cg, piv, quat, demi, foils, p, use_obb_skip=True)[0],
        dims, grid_origin, dx_phys, eps_sdf,
    )


def compute_if_sdf_gsq_grid(grid, dims, dx):
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np_ = [shift3d_grid(grid, dims, d) for d in axes]
    gsq = []
    for i, c in enumerate(grid):
        if not sdf_is_fluid_py(c):
            gsq.append(0.0)
            continue
        a_c = c[0]
        s = 0.0
        for ax in range(3):
            cm = nm[ax][i]
            cp = np_[ax][i]
            am = lerp_py(a_c, cm[0], sdf_face_open_vof_py(cm, cm[12 + ax]))
            ap = lerp_py(a_c, cp[0], sdf_face_open_vof_py(cp, c[12 + ax]))
            da = 0.5 * (ap - am)
            s += da * da
        gsq.append(s)
    return gsq


def if_sdf_cicsam_east_flux_py(c_ll, gsq_l, c_l, c_r, gsq_r, c_rr, axis_idx, dt, dx, c_alpha):
    op = c_l[12 + axis_idx]
    if not sdf_is_fluid_py(c_l) or not sdf_is_fluid_py(c_r) or op <= 0.0:
        return 0.0, 0.0
    a_l, gz_l, p_l = c_l[0], c_l[2], c_l[9]
    a_r, gz_r, p_r = c_r[0], c_r[2], c_r[9]
    vel_l = c_l[6 + axis_idx]
    vel_r = c_r[6 + axis_idx]
    op_ll = sdf_face_open_vof_py(c_ll, c_ll[12 + axis_idx])
    op_rr = sdf_face_open_vof_py(c_rr, c_r[12 + axis_idx])
    a_ll = lerp_py(a_l, c_ll[0], op_ll)
    a_rr = lerp_py(a_r, c_rr[0], op_rr)
    lam = (0.5 * dt) / dx
    rho_l = rho_of(a_l)
    rho_r = rho_of(a_r)
    beta_f = 2.0 / (rho_l + rho_r)
    gz_f = 0.5 * (gz_l + gz_r)
    dp_bf = (p_r - p_l) - gz_f * (rho_r - rho_l)
    phi_raw = 0.5 * (vel_l + vel_r) - (2.0 * lam) * beta_f * dp_bf
    phi_lam = clamp_py(lam * phi_raw, -0.165, 0.165)

    pos = phi_lam >= 0.0
    donor = a_l if pos else a_r
    accep = a_r if pos else a_l
    uprev = a_ll if pos else a_rr
    f_upw = phi_lam * donor
    c = min(abs(phi_lam), 1.0)
    omc = 1.0 - c
    p_c = c * omc
    d_up = donor - uprev
    d_dn = accep - donor
    da_sq = (a_r - a_l) ** 2
    g3d_sq = max(da_sq, 0.5 * (gsq_l + gsq_r))
    gamma_f = min(1.0, (1.5 * da_sq) / (g3d_sq + 1e-8))
    s_up = 1.0 if d_up >= 0.0 else -1.0
    s_ph = 1.0 if pos else -1.0
    u = s_up * d_up
    d = max(0.0, s_up * d_dn)
    mag_vl = (p_c * u * d) / (u + d + 1e-6)
    c_hi = min(c * d, omc * u)
    c_uq = min(c_hi, p_c * (u + 3.0 * d) * 0.125)
    mag_cic = lerp_py(c_uq, c_hi, gamma_f)
    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    a_anti = (s_ph * s_up) * lerp_py(mag_vl, mag_cic, w_cic)
    return f_upw, a_anti


def oracle_if1a_sdf_cicsam_limiters(grid, dims, cfg):
    dt, dx, _, c_alpha, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    gsq = compute_if_sdf_gsq_grid(grid, dims, dx)
    gsq_m1 = [shift3d_grid(gsq, dims, (-d[0], -d[1], -d[2])) for d in axes]
    gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

    out = []
    for idx, c in enumerate(grid):
        alpha = c[0]
        div_upw = p_in = p_out = 0.0
        for ax in range(3):
            ue, ae = if_sdf_cicsam_east_flux_py(nbr_m1[ax][idx], gsq[idx], c, nbr_p1[ax][idx], gsq_p1[ax][idx], nbr_p2[ax][idx], ax, dt, dx, c_alpha)
            uw, aw = if_sdf_cicsam_east_flux_py(nbr_m2[ax][idx], gsq_m1[ax][idx], nbr_m1[ax][idx], c, gsq[idx], nbr_p1[ax][idx], ax, dt, dx, c_alpha)
            div_upw += ue - uw
            p_in += max(-ae, 0.0) + max(aw, 0.0)
            p_out += max(ae, 0.0) + max(-aw, 0.0)
        a_low = alpha - div_upw
        r_plus = min(1.0, max(0.0, 1.0 - a_low) / (p_in + 1e-12))
        r_minus = min(1.0, max(0.0, a_low) / (p_out + 1e-12))
        out.append((c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], r_plus, r_minus, *c[12:15]))
    return out


def oracle_if1b_sdf_cicsam_advance(grid, dims, cfg):
    dt, dx, _, c_alpha, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    gsq = compute_if_sdf_gsq_grid(grid, dims, dx)
    gsq_m1 = [shift3d_grid(gsq, dims, (-d[0], -d[1], -d[2])) for d in axes]
    gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, phi, chi = c[0], c[1], c[2], c[3], c[4], c[5]
        rp_c, rm_c = c[10], c[11]
        if bc <= -0.5:
            a_new = 0.0
        elif phi > 0.0:
            div_tot = 0.0
            for ax in range(3):
                cm1, cp1 = nbr_m1[ax][idx], nbr_p1[ax][idx]
                ue, ae = if_sdf_cicsam_east_flux_py(cm1, gsq[idx], c, cp1, gsq_p1[ax][idx], nbr_p2[ax][idx], ax, dt, dx, c_alpha)
                uw, aw = if_sdf_cicsam_east_flux_py(nbr_m2[ax][idx], gsq_m1[ax][idx], cm1, c, gsq[idx], cp1, ax, dt, dx, c_alpha)
                lam_e = min(rm_c, cp1[10]) if ae >= 0.0 else min(cp1[11], rp_c)
                lam_w = min(cm1[11], rp_c) if aw >= 0.0 else min(rm_c, cm1[10])
                div_tot += (ue + lam_e * ae) - (uw + lam_w * aw)
            a_adv = clamp_py(alpha - div_tot, 0.0, 1.0)
            a_inf = 1.0 if gz < 0.0 else 0.0
            a_new = clamp_py(lerp_py(a_adv, a_inf, bc), 0.0, 1.0) if bc > 0.0 else a_adv
        else:
            a_inf = 1.0 if gz < 0.0 else 0.0
            ws_nb = wa_nb = 0.0
            for ax in range(3):
                cm1, cp1 = nbr_m1[ax][idx], nbr_p1[ax][idx]
                wm = 1.0 if sdf_is_fluid_py(cm1) else 0.0
                wp = 1.0 if sdf_is_fluid_py(cp1) else 0.0
                ws_nb += wm + wp
                wa_nb += wm * cm1[0] + wp * cp1[0]
            a_ext = (wa_nb / max(ws_nb, 1e-5)) if ws_nb > 1e-5 else a_inf
            a_new = clamp_py(lerp_py(a_ext, a_inf, bc) if bc > 0.0 else a_ext, 0.0, 1.0)
        out.append((a_new, nu_t, gz, bc, phi, chi, c[6], c[7], c[8], c[9], rp_c, rm_c, *c[12:15]))
    return out


def sdf_quick_tvd_face_py(q_l, q_r, dup_pos, dup_neg, u_fn, dt_over_dx, w_quick):
    dq = q_r - q_l
    pos = u_fn >= 0.0
    q_d = q_l if pos else q_r
    d_dn = dq if pos else -dq
    d_up = dup_pos if pos else dup_neg
    co_f = abs(u_fn) * dt_over_dx
    w_f = 1.0 - min(0.5 * co_f + max(0.0, co_f - 0.65) * 1.45, 1.0)
    s = 1.0 if d_up >= 0.0 else -1.0
    a = s * d_up
    b = max(0.0, s * d_dn)
    q_tvd = q_d + w_f * s * min(a, b, 0.25 * (a + b))
    q_quick_raw = q_d + w_f * (0.375 * d_dn + 0.125 * d_up)
    q_lo = min(q_l, q_r) - 0.25 * abs(dq)
    q_hi = max(q_l, q_r) + 0.25 * abs(dq)
    q_quick = clamp_py(q_quick_raw, q_lo, q_hi)
    return lerp_py(q_tvd, q_quick, w_quick)


def if_sdf_mom_axes_py(c, u_inf, cm1, cp1, cm2, cp2, u_m_eff, u_p_eff, rho_c, nu_mol, mu_c, dx, dt_over_dx, inv_dx, w_quick, zero_wall_slope=False):
    vel_c = [c[6], c[7], c[8]]
    vel_rel_wall = [vel_c[0] - u_inf, vel_c[1], vel_c[2]]
    adv_tot = [0.0, 0.0, 0.0]
    vd_tot = [0.0, 0.0, 0.0]
    wf_tot = [0.0, 0.0, 0.0]
    diag_muf = 0.0
    for ax in range(3):
        op_m1 = sdf_face_open_bin_py(cm1[ax], cm1[ax][12 + ax])
        op_p1 = sdf_face_open_bin_py(cp1[ax], c[12 + ax])
        cut_m1 = sdf_face_is_body_cut_py(cm1[ax], cm1[ax][12 + ax])
        cut_p1 = sdf_face_is_body_cut_py(cp1[ax], c[12 + ax])
        has_m = op_m1 > 0.0 or cut_m1
        has_p = op_p1 > 0.0 or cut_p1
        um = u_m_eff[ax]
        up = u_p_eff[ax]

        if op_m1 > 0.0:
            a_m = cm1[ax][0]
            rho_m = rho_of(a_m)
            ufw = [(um[j] * rho_m + vel_c[j] * rho_c) / (rho_m + rho_c) for j in range(3)]
            u_wn = ufw[ax]
            op_m2 = sdf_face_open_bin_py(cm2[ax], cm2[ax][12 + ax])
            mu_m = mu_of(a_m) + rho_m * (cm1[ax][1] + (0.0 if zero_wall_slope else vof_air_stab_nu_py(a_m, um, dx)))
            muf_w = (2.0 * mu_m * mu_c) / (mu_m + mu_c + 1e-12)
        else:
            u_wn = 0.0
            op_m2 = 0.0
            muf_w = 0.0

        if op_p1 > 0.0:
            a_p = cp1[ax][0]
            rho_p = rho_of(a_p)
            ufe = [(vel_c[j] * rho_c + up[j] * rho_p) / (rho_c + rho_p) for j in range(3)]
            u_en = ufe[ax]
            op_p2 = sdf_face_open_bin_py(cp2[ax], cp1[ax][12 + ax])
            mu_p = mu_of(a_p) + rho_p * (cp1[ax][1] + (0.0 if zero_wall_slope else vof_air_stab_nu_py(a_p, up, dx)))
            muf_e = (2.0 * mu_c * mu_p) / (mu_c + mu_p + 1e-12)
        else:
            u_en = 0.0
            op_p2 = 0.0
            muf_e = 0.0

        diag_muf += muf_w + muf_e
        if not has_p or not has_m:
            wall_m1 = 0.0 if has_m else (1.0 - not_solid_of(cm1[ax][3]))
            wall_p1 = 0.0 if has_p else (1.0 - not_solid_of(cp1[ax][3]))
            wall_tau = spalding_axis_wall_stress_py(vel_rel_wall, ax, rho_c, nu_mol, dx, wall_p1 + wall_m1)
        else:
            wall_tau = (0.0, 0.0, 0.0)

        for j in range(3):
            qc = vel_c[j]
            dq_w = qc - um[j]
            dq_e = up[j] - qc
            if op_m1 > 0.0 and u_wn != 0.0:
                dup_pos_w = (um[j] - cm2[ax][6 + j]) if op_m2 > 0.0 else dq_w
                wall_neg_w = 0.0 if zero_wall_slope else (-dq_w)
                dup_neg_w = (-dq_e) if (has_p and ((not zero_wall_slope) or op_p1 > 0.0)) else wall_neg_w
                qw = sdf_quick_tvd_face_py(um[j], qc, dup_pos_w, dup_neg_w, u_wn, dt_over_dx, w_quick)
                adv_w = (qc - qw) * u_wn
            else:
                adv_w = 0.0

            if op_p1 > 0.0 and u_en != 0.0:
                wall_pos_e = 0.0 if zero_wall_slope else dq_e
                dup_pos_e = dq_w if (has_m and ((not zero_wall_slope) or op_m1 > 0.0)) else wall_pos_e
                dup_neg_e = (up[j] - cp2[ax][6 + j]) if op_p2 > 0.0 else (-dq_e)
                qe = sdf_quick_tvd_face_py(qc, up[j], dup_pos_e, dup_neg_e, u_en, dt_over_dx, w_quick)
                adv_e = (qe - qc) * u_en
            else:
                adv_e = 0.0

            adv_tot[j] += (adv_e + adv_w) * inv_dx
            vd_tot[j] += (dq_e * muf_e - dq_w * muf_w) * inv_dx
            wf_tot[j] += wall_tau[j]
    return adv_tot, vd_tot, wf_tot, diag_muf


def oracle_if2_sdf_mom_sa_predict(grid, dims, cfg):
    dt, dx, u_inf, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    inv_dx = 1.0 / dx
    inv_2dx = 0.5 / dx
    inv_dx2 = 1.0 / (dx * dx)
    dt_over_dx = dt * inv_dx

    out = []
    for idx, c in enumerate(grid):
        alpha, nu_t, gz, bc, phi, chi, u, v, w, p_rgh, p_prev, rhs = c[:12]
        cm1 = [nbr_m1[ax][idx] for ax in range(3)]
        cp1 = [nbr_p1[ax][idx] for ax in range(3)]
        cm2 = [nbr_m2[ax][idx] for ax in range(3)]
        cp2 = [nbr_p2[ax][idx] for ax in range(3)]
        if bc <= -0.5:
            vel_out = (cm1[2][6], cm1[2][7], cm1[2][8]) if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append((alpha, 0.0, gz, bc, phi, chi, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs, *c[12:15]))
            continue
        if phi <= 0.0:
            out.append((alpha, 0.0, gz, bc, phi, chi, 0.0, 0.0, 0.0, p_rgh, p_prev, rhs, *c[12:15]))
            continue

        rho_c = rho_of(alpha)
        nu_mol = mu_of(alpha) / rho_c
        vel_c = [u, v, w]
        phi2_m = [cm2[ax][4] for ax in range(3)]
        phi2_p = [cp2[ax][4] for ax in range(3)]
        n_hat, d_area, u_m_eff, u_p_eff, u_ref = if_sdf_gcibm_prep_py(grid, dims, idx, c, cm1, cp1, phi2_m, phi2_p, dx)

        da_sq = trans_pos = trans_diag = d_alpha_dz = 0.0
        inv_rho_c = 1.0 / rho_c
        mu_eff_sa = mu_of(alpha) + rho_c * nu_t
        g_rows = []
        for ax in range(3):
            op_m = sdf_face_open_bin_py(cm1[ax], cm1[ax][12 + ax])
            op_p = sdf_face_open_bin_py(cp1[ax], c[12 + ax])
            cut_m = sdf_face_is_body_cut_py(cm1[ax], cm1[ax][12 + ax])
            cut_p = sdf_face_is_body_cut_py(cp1[ax], c[12 + ax])
            a_m = lerp_py(alpha, cm1[ax][0], op_m)
            a_p = lerp_py(alpha, cp1[ax][0], op_p)
            da_d = (a_p - a_m) * inv_2dx
            da_sq += da_d * da_d
            if ax == 2:
                d_alpha_dz = da_d
            nu_m = lerp_py(nu_t, cm1[ax][1], op_m)
            nu_p = lerp_py(nu_t, cp1[ax][1], op_p)
            mu_eff_m = (mu_of(a_m) + rho_of(a_m) * nu_m) if op_m > 0.0 else mu_eff_sa
            mu_eff_p = (mu_of(a_p) + rho_of(a_p) * nu_p) if op_p > 0.0 else mu_eff_sa
            g_m = op_m * 1.5 * harm_mean_py(mu_eff_m, mu_eff_sa) * (inv_dx2 * inv_rho_c)
            g_p = op_p * 1.5 * harm_mean_py(mu_eff_sa, mu_eff_p) * (inv_dx2 * inv_rho_c)
            va = vel_c[ax]
            a_upw = a_m if va >= 0.0 else a_p
            w_adv_rho = min(rho_of(a_upw) * inv_rho_c, 1.0)
            a_rate = (op_m if va >= 0.0 else op_p) * (abs(va) * inv_dx * w_adv_rho)
            nu_upw = nu_m if va >= 0.0 else nu_p
            trans_pos += g_m * nu_m + g_p * nu_p + a_rate * nu_upw
            trans_diag += g_m + g_p + a_rate
            v_m = u_m_eff[ax] if (op_m > 0.0 or cut_m) else vel_c
            v_p = u_p_eff[ax] if (op_p > 0.0 or cut_p) else vel_c
            g_rows.append([(v_p[j] - v_m[j]) * inv_2dx for j in range(3)])

        fs_damp = 1.0 / (1.0 + 0.5 * dx * dx * da_sq)
        co3d = (abs(vel_c[0]) + abs(vel_c[1]) + abs(vel_c[2])) * dt_over_dx
        w_quick = (1.0 / (1.0 + 4.0 * dx * dx * da_sq)) * clamp_py((0.65 - co3d) * 4.0, 0.0, 1.0)

        u_tau, nu_t_wall, t_hat = if_sdf_spalding_from_probe_py(phi, u_ref, n_hat, d_area, dx, nu_mol)
        nu_cap = max(0.0, 0.08 * (dx * dx) / dt - nu_mol)
        nu_new = sa_des_step_cell_py(nu_t, nu_mol, g_rows, d_alpha_dz, inv_rho_c, trans_pos, trans_diag, fs_damp, dx * dx, dx * dx, dt, nu_t_wall, nu_cap)

        mu_c = mu_of(alpha) + rho_c * (nu_new + vof_air_stab_nu_py(alpha, vel_c, dx))
        adv_tot, vd_tot, wf_tot, diag_muf = if_sdf_mom_axes_py(c, u_inf, cm1, cp1, cm2, cp2, u_m_eff, u_p_eff, rho_c, nu_mol, mu_c, dx, dt_over_dx, inv_dx, w_quick)
        denom_visc = vof_mom_visc_denom_py((diag_muf * inv_dx2 / rho_c) * dt)
        denom_adv = vof_mom_adv_denom_py(vel_c, dt_over_dx)
        q_pred = [vel_c[j] + ((vd_tot[j] / denom_visc - wf_tot[j]) * (inv_dx / rho_c) - adv_tot[j] / denom_adv) * dt for j in range(3)]
        vel_out = if_sdf_apply_wall_bc_active_py(q_pred, bc, u_tau, d_area, t_hat, u_inf, dt, dx)
        out.append((alpha, nu_new, gz, bc, phi, chi, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs, *c[12:15]))
    return out


def _sst_tanh_pos_py(x):
    xc = max(0.0, min(12.0, x))
    em = math.exp(-2.0 * xc)
    return (1.0 - em) / (1.0 + em)


def _sst_freestream_init_py(u_ref, nu_mol):
    u_eff = max(abs(u_ref), 0.25)
    k_inf = max(1.5 * (0.01 * u_eff) ** 2, 1e-6)
    w_inf = max(1.0, min(1e5, k_inf / (0.1 * max(nu_mol, 1e-12))))
    return (k_inf, w_inf)


def _sst_step_cell_py(
    k_in, w_in, y_wall, g_rows, grad_a_sq,
    lap_k, lap_w, adv_k, adv_w, gkw,
    nu_mol, u_tau, nu_tw, has_wall,
    dx, dt, nu_cap, lam2=0.05, fs_damp=0.5, gamma_eff=1.0,
):
    beta_star, sqrt_bs, a1, kappa = 0.09, 0.3, 0.31, 0.41
    sk1, sk2, sw1, sw2 = 0.85, 1.0, 0.5, 0.856
    b1, b2, g1, g2 = 0.075, 0.0828, 5.0 / 9.0, 0.44
    k_min, w_min, w_max = 1e-8, 1e-3, 1e6
    k_cur = max(k_in, k_min)
    w_cur = max(w_min, min(w_max, w_in))
    r0, r1, r2 = g_rows
    s2 = 2.0 * (r0[0] ** 2 + r1[1] ** 2 + r2[2] ** 2) + (r1[0] + r0[1]) ** 2 + (r2[0] + r0[2]) ** 2 + (r2[1] + r1[2]) ** 2
    om2 = (r1[0] - r0[1]) ** 2 + (r2[0] - r0[2]) ** 2 + (r2[1] - r1[2]) ** 2
    s_mag = math.sqrt(s2 + 1e-12)

    y = max(y_wall, 1e-6)
    y2 = y * y
    np_ = max(nu_mol, 1e-12)
    sk_cur = math.sqrt(max(k_cur, 1e-12))
    cd = max(2.0 * sw2 * gkw / max(w_cur, 1e-6), 1e-10)
    tv = 500.0 * np_ / (y2 * max(w_cur, 1e-6))
    arg1 = min(min(max(sk_cur / (beta_star * max(w_cur, 1e-6) * y), tv), 4.0 * sw2 * max(k_cur, 1e-12) / (cd * y2)), 10.0)
    a1sq = arg1 * arg1
    f1 = _sst_tanh_pos_py(a1sq * a1sq)
    arg2 = min(max(2.0 * sk_cur / (beta_star * max(w_cur, 1e-6) * y), tv), 10.0)
    f2 = _sst_tanh_pos_py(arg2 * arg2)

    sk = sk2 + f1 * (sk1 - sk2)
    sw = sw2 + f1 * (sw1 - sw2)
    beta = b2 + f1 * (b1 - b2)
    gamma = g2 + f1 * (g1 - g2)

    def _ev(k_v, w_v, f2_v):
        kp = max(k_v, 0.0)
        wp = max(w_v, 1e-6)
        if lam2 > 0.0:
            pr = min(s2 / (om2 + 1e-10 * s2 + 1e-12), 1e6)
            wlf = (lam2 * (b2 / (beta_star * g2))) * pr * wp
        else:
            wlf = 0.0
        weff = max(wp, wlf)
        denom = max(max(a1 * weff, s_mag * f2_v), 1e-12)
        return (a1 * kp) / denom, weff

    nut_cur, weff = _ev(k_cur, w_cur, f2)
    nut_cur = min(nut_cur, nu_cap)
    dx2 = dx * dx
    a_int = max(0.0, min(1.0, max(fs_damp, 0.0) * grad_a_sq * dx2)) ** 2
    w_tgt = min(600.0 * np_ / (b1 * max(dx2, 1e-12)), 1e4)
    s_fs_w = a_int * beta * w_tgt * w_tgt
    w_dest_ref = max(w_cur, a_int * w_tgt)

    g_eff = clamp_py(gamma_eff, 0.0, 1.0)
    use_trans = g_eff < 1.0
    pk_raw = min(nut_cur * s2, 10.0 * beta_star * k_cur * w_cur)
    pk = (g_eff * pk_raw) if use_trans else pk_raw
    pw = gamma * min(s2, 10.0 * beta_star * w_cur * max(weff, s_mag * f2 / a1))
    cd_term = (2.0 * (1.0 - f1) * sw2 * gkw) / w_cur
    cd_pos, cd_neg = max(cd_term, 0.0), max(-cd_term, 0.0)
    nd_k = min(nu_mol + sk * nut_cur, nu_cap)
    nd_w = min(nu_mol + sw * nut_cur, nu_cap)
    k_free = max(k_min, min(100.0, max(k_cur + dt * (pk + nd_k * lap_k - adv_k), k_min) / (1.0 + dt * beta_star * w_cur)))
    w_free = max(w_min, min(w_max, max(w_cur + dt * (pw + cd_pos + nd_w * lap_w - adv_w + s_fs_w), w_min) / (1.0 + dt * (beta * w_dest_ref + cd_neg / w_cur))))
    if has_wall > 0.5:
        ut = max(u_tau, 0.0)
        w_vis = 6.0 * np_ / (b1 * y2)
        w_log = ut / (sqrt_bs * kappa * y)
        w_wall = math.hypot(w_vis, w_log)
        f_log = (w_log / max(w_wall, 1e-12)) ** 2
        k_wall = (ut * ut / sqrt_bs) * f_log
        k_wall_eff = (g_eff * k_wall) if use_trans else k_wall
        k_new = max(k_min, min(100.0, k_free * (1.0 - f_log) + k_wall_eff))
        w_new = max(w_min, min(w_max, w_wall))
    else:
        k_new, w_new = k_free, w_free
    arg2_new = min(max(2.0 * math.sqrt(max(k_new, 1e-12)) / (beta_star * max(w_new, 1e-6) * y), 500.0 * np_ / (y2 * max(w_new, 1e-6))), 10.0)
    f2_new = _sst_tanh_pos_py(arg2_new * arg2_new)
    nut_sst, _ = _ev(k_new, w_new, f2_new)
    nut_raw = max(nut_sst, nu_tw) if has_wall > 0.5 else nut_sst
    nut_out = max(0.0, min(nu_cap, nut_raw))
    return (k_new, w_new), nut_out


def cav_reboud_factor_py(alpha_l, rho_l, rho_v):
    a = clamp_py(alpha_l, 0.0, 1.0)
    a2 = a * a
    a4 = a2 * a2
    a10 = a4 * a4 * a2
    rho = max(a * rho_l + (1.0 - a) * rho_v, rho_v)
    f_rho = rho_v + a10 * max(rho_l - rho_v, 0.0)
    return clamp_py(f_rho / rho, 0.0, 1.0)


def oracle_if2_sdf_mom_sst_predict(grid, kw_in, dims, cfg, use_cav=False, gt_in=None, tu_inf=0.0):
    dt, dx, u_inf, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    kw_m1 = [shift3d_grid(kw_in, dims, (-d[0], -d[1], -d[2])) for d in axes]
    kw_p1 = [shift3d_grid(kw_in, dims, d) for d in axes]
    if gt_in is not None:
        gt_m1 = [shift3d_grid(gt_in, dims, (-d[0], -d[1], -d[2])) for d in axes]
        gt_p1 = [shift3d_grid(gt_in, dims, d) for d in axes]
    else:
        gt_m1 = gt_p1 = None
    gt_def = (1.0, 0.0) if tu_inf <= 0.0 else (0.0, 0.0)
    out_gt = []
    inv_dx = 1.0 / dx
    inv_2dx = 0.5 / dx
    inv_dx2 = 1.0 / (dx * dx)
    dt_over_dx = dt * inv_dx

    def _rkw(kv, kinf):
        return kv if (kv[0] > 0.0 and kv[1] > 0.0) else kinf

    out_grid = []
    out_kw = []
    for idx, c in enumerate(grid):
        alpha, _, gz, bc, phi, chi, u, v, w, p_rgh, p_prev, rhs = c[:12]
        cm1 = [nbr_m1[ax][idx] for ax in range(3)]
        cp1 = [nbr_p1[ax][idx] for ax in range(3)]
        cm2 = [nbr_m2[ax][idx] for ax in range(3)]
        cp2 = [nbr_p2[ax][idx] for ax in range(3)]
        if bc <= -0.5:
            vel_out = (cm1[2][6], cm1[2][7], cm1[2][8]) if bc < -1.75 else (0.0, 0.0, 0.0)
            out_grid.append((alpha, 0.0, gz, bc, phi, chi, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs, *c[12:15]))
            out_kw.append((0.0, 0.0))
            out_gt.append(gt_def)
            continue
        if phi <= 0.0:
            out_grid.append((alpha, 0.0, gz, bc, phi, chi, 0.0, 0.0, 0.0, p_rgh, p_prev, rhs, *c[12:15]))
            out_kw.append((0.0, 0.0))
            out_gt.append(gt_def)
            continue

        rho_c = rho_of(alpha)
        nu_mol = mu_of(alpha) / rho_c
        nu_cap = max(0.0, 0.08 * (dx * dx) / dt - nu_mol)
        vel_c = [u, v, w]
        kw_inf = _sst_freestream_init_py(u_inf, nu_mol)
        k_c, w_c = _rkw(kw_in[idx], kw_inf)

        phi2_m = [cm2[ax][4] for ax in range(3)]
        phi2_p = [cp2[ax][4] for ax in range(3)]
        n_hat, d_area, u_m_eff, u_p_eff, u_ref = if_sdf_gcibm_prep_py(grid, dims, idx, c, cm1, cp1, phi2_m, phi2_p, dx)

        da_sq = lap_k = lap_w = adv_k = adv_w = gkw = 0.0
        g_rows = []
        for ax in range(3):
            op_m = sdf_face_open_bin_py(cm1[ax], cm1[ax][12 + ax])
            op_p = sdf_face_open_bin_py(cp1[ax], c[12 + ax])
            cut_m = sdf_face_is_body_cut_py(cm1[ax], cm1[ax][12 + ax])
            cut_p = sdf_face_is_body_cut_py(cp1[ax], c[12 + ax])
            a_m = lerp_py(alpha, cm1[ax][0], op_m)
            a_p = lerp_py(alpha, cp1[ax][0], op_p)
            da_sq += ((a_p - a_m) * inv_2dx) ** 2
            km_raw = _rkw(kw_m1[ax][idx], kw_inf)
            kp_raw = _rkw(kw_p1[ax][idx], kw_inf)
            k_m = lerp_py(k_c, km_raw[0], op_m)
            k_p = lerp_py(k_c, kp_raw[0], op_p)
            w_m = lerp_py(w_c, km_raw[1], op_m)
            w_p = lerp_py(w_c, kp_raw[1], op_p)
            lap_k += (k_p + k_m - 2.0 * k_c) * inv_dx2
            lap_w += (w_p + w_m - 2.0 * w_c) * inv_dx2
            va = vel_c[ax]
            adv_k += va * ((k_c - k_m) if va >= 0.0 else (k_p - k_c)) * inv_dx
            adv_w += va * ((w_c - w_m) if va >= 0.0 else (w_p - w_c)) * inv_dx
            gkw += ((k_p - k_m) * inv_2dx) * ((w_p - w_m) * inv_2dx)
            v_m = u_m_eff[ax] if (op_m > 0.0 or cut_m) else vel_c
            v_p = u_p_eff[ax] if (op_p > 0.0 or cut_p) else vel_c
            g_rows.append([(v_p[j] - v_m[j]) * inv_2dx for j in range(3)])

        f_reb = cav_reboud_factor_py(alpha, 1000.0, 1.2) if use_cav else 1.0
        co3d = (abs(vel_c[0]) + abs(vel_c[1]) + abs(vel_c[2])) * dt_over_dx
        w_quick = (1.0 / (1.0 + 4.0 * dx * dx * da_sq)) * (clamp_py(alpha, 0.0, 1.0) * f_reb if use_cav else 1.0) * clamp_py((0.65 - co3d) * 4.0, 0.0, 1.0)
        if gt_in is not None:
            import trans_oracle as to
            d3 = [dx, dx, dx]
            if tu_inf > 0.0 and d_area > 0.0 and alpha >= 0.5:
                gt_up_wall, r_up_wall = to.if_sdf_trans_upwind_octant_py(
                    grid, gt_in, dims, idx, c, cm1, cp1,
                    [gt_m1[ax][idx] for ax in range(3)], [gt_p1[ax][idx] for ax in range(3)],
                    u_ref, n_hat, d3, d3,
                )
            else:
                gt_up_wall, r_up_wall = (0.0, 0.0), 0.0
            gt_out, gamma_sst, u_tau, nu_t_wall, t_hat = to.if_sdf_trans_step_py(
                c, cm1, cp1, gt_in[idx], [gt_m1[ax][idx] for ax in range(3)], [gt_p1[ax][idx] for ax in range(3)],
                gt_up_wall, r_up_wall,
                d3, d3, d3, d3, d3, dx, dx, phi, bc, u_ref, n_hat, d_area, dx, rho_c, nu_mol, dt, tu_inf, if_sdf_spalding_from_probe_py,
            )
            out_gt.append(gt_out)
        else:
            u_tau, nu_t_wall, t_hat = if_sdf_spalding_from_probe_py(phi, u_ref, n_hat, d_area, dx, nu_mol)
            gamma_sst = 1.0
        has_wall = 1.0 if d_area > 0.0 else 0.0
        y_wall = max(phi, 0.5 * dx)
        kw_st, nu_sst_raw = _sst_step_cell_py(
            k_c, w_c, y_wall, g_rows, da_sq,
            lap_k, lap_w, adv_k, adv_w, gkw,
            nu_mol, u_tau, nu_t_wall, has_wall,
            dx, dt, nu_cap, 0.05, 4.0, gamma_eff=gamma_sst,
        )
        kw_out = (lerp_py(kw_st[0], kw_inf[0], bc), lerp_py(kw_st[1], kw_inf[1], bc)) if bc > 0.0 else kw_st
        nu_new = nu_sst_raw * f_reb

        mu_c = mu_of(alpha) + rho_c * (nu_new + (0.0 if use_cav else vof_air_stab_nu_py(alpha, vel_c, dx)))
        adv_tot, vd_tot, wf_tot, diag_muf = if_sdf_mom_axes_py(c, u_inf, cm1, cp1, cm2, cp2, u_m_eff, u_p_eff, rho_c, nu_mol, mu_c, dx, dt_over_dx, inv_dx, w_quick, zero_wall_slope=use_cav)
        denom_visc = vof_mom_visc_denom_py((diag_muf * inv_dx2 / rho_c) * dt)
        denom_adv = vof_mom_adv_denom_py(vel_c, dt_over_dx)
        q_pred = [vel_c[j] + ((vd_tot[j] / denom_visc - wf_tot[j]) * (inv_dx / rho_c) - adv_tot[j] / denom_adv) * dt for j in range(3)]
        vel_out = if_sdf_apply_wall_bc_active_py(q_pred, bc, u_tau, d_area, t_hat, u_inf, dt, dx)
        out_grid.append((alpha, nu_new, gz, bc, phi, chi, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs, *c[12:15]))
        out_kw.append(kw_out)
    if gt_in is not None:
        return out_grid, out_kw, out_gt
    return out_grid, out_kw


def oracle_if2_sdf_mom_sst_trans_predict(grid, kw_in, gt_in, dims, cfg, tu_inf):
    return oracle_if2_sdf_mom_sst_predict(grid, kw_in, dims, cfg, use_cav=False, gt_in=gt_in, tu_inf=tu_inf)


def oracle_if2_sdf_mom_sst_cav_predict(grid, kw_in, dims, cfg, cav):
    use_cav = (cav[2] > 0.0) or (cav[3] > 0.0)
    return oracle_if2_sdf_mom_sst_predict(grid, kw_in, dims, cfg, use_cav=use_cav)


def oracle_if2_sdf_mom_les_predict(grid, dims, cfg, use_cav=False):
    dt, dx, u_inf, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p1 = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    inv_dx = 1.0 / dx
    inv_2dx = 0.5 / dx
    dx2 = dx * dx
    dt_over_dx = dt * inv_dx

    out = []
    for idx, c in enumerate(grid):
        alpha, _, gz, bc, phi, chi, u, v, w, p_rgh, p_prev, rhs = c[:12]
        cm1 = [nbr_m1[ax][idx] for ax in range(3)]
        cp1 = [nbr_p1[ax][idx] for ax in range(3)]
        cm2 = [nbr_m2[ax][idx] for ax in range(3)]
        cp2 = [nbr_p2[ax][idx] for ax in range(3)]
        if bc <= -0.5:
            vel_out = (cm1[2][6], cm1[2][7], cm1[2][8]) if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append((alpha, 0.0, gz, bc, phi, chi, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs, *c[12:15]))
            continue
        if phi <= 0.0:
            out.append((alpha, 0.0, gz, bc, phi, chi, 0.0, 0.0, 0.0, p_rgh, p_prev, rhs, *c[12:15]))
            continue

        rho_c = rho_of(alpha)
        nu_mol = mu_of(alpha) / rho_c
        nu_cap = max(0.0, 0.08 * dx2 / dt - nu_mol)
        vel_c = [u, v, w]
        phi2_m = [cm2[ax][4] for ax in range(3)]
        phi2_p = [cp2[ax][4] for ax in range(3)]
        n_hat, d_area, u_m_eff, u_p_eff, u_ref = if_sdf_gcibm_prep_py(grid, dims, idx, c, cm1, cp1, phi2_m, phi2_p, dx)

        du_d = []
        grad_a_sq = 0.0
        for ax in range(3):
            op_m1 = sdf_face_open_bin_py(cm1[ax], cm1[ax][12 + ax])
            op_p1 = sdf_face_open_bin_py(cp1[ax], c[12 + ax])
            cut_m1 = sdf_face_is_body_cut_py(cm1[ax], cm1[ax][12 + ax])
            cut_p1 = sdf_face_is_body_cut_py(cp1[ax], c[12 + ax])
            a_m = lerp_py(alpha, cm1[ax][0], op_m1)
            a_p = lerp_py(alpha, cp1[ax][0], op_p1)
            grad_a_sq += ((a_p - a_m) * inv_2dx) ** 2
            v_m = u_m_eff[ax] if (op_m1 > 0.0 or cut_m1) else vel_c
            v_p = u_p_eff[ax] if (op_p1 > 0.0 or cut_p1) else vel_c
            du_d.append([(v_p[j] - v_m[j]) * inv_2dx for j in range(3)])

        c0 = (du_d[0][0], du_d[1][0], du_d[2][0])
        c1 = (du_d[0][1], du_d[1][1], du_d[2][1])
        c2 = (du_d[0][2], du_d[1][2], du_d[2][2])
        b11 = sum(x * x for x in c0)
        b22 = sum(x * x for x in c1)
        b33 = sum(x * x for x in c2)
        b12 = sum(x * y for x, y in zip(c0, c1))
        b13 = sum(x * y for x, y in zip(c0, c2))
        b23 = sum(x * y for x, y in zip(c1, c2))
        a_frob = b11 + b22 + b33
        b_inv = max(0.0, (b11 * b22 - b12 * b12) + (b11 * b33 - b13 * b13) + (b22 * b33 - b23 * b23))
        nu_vreman = dx2 * vreman_ratio_if_py(du_d) * les_f_rot_py(du_d)
        f_fs = 1.0 / (1.0 + 4.0 * dx2 * grad_a_sq)
        f_reb = cav_reboud_factor_py(alpha, 1000.0, 1.2) if use_cav else 1.0
        co3d = (abs(vel_c[0]) + abs(vel_c[1]) + abs(vel_c[2])) * dt_over_dx
        w_quick = f_fs * (clamp_py(alpha, 0.0, 1.0) * f_reb if use_cav else 1.0) * clamp_py((0.65 - co3d) * 4.0, 0.0, 1.0)

        u_tau, nu_t_wall, t_hat = if_sdf_spalding_from_probe_py(phi, u_ref, n_hat, d_area, dx, nu_mol)
        nu_sgs = min(max(nu_vreman, nu_t_wall) * f_fs, nu_cap) * f_reb

        mu_c = mu_of(alpha) + rho_c * (nu_sgs + (0.0 if use_cav else vof_air_stab_nu_py(alpha, vel_c, dx)))
        adv_tot, vd_tot, wf_tot, diag_muf = if_sdf_mom_axes_py(c, u_inf, cm1, cp1, cm2, cp2, u_m_eff, u_p_eff, rho_c, nu_mol, mu_c, dx, dt_over_dx, inv_dx, w_quick, zero_wall_slope=use_cav)
        denom_visc = vof_mom_visc_denom_py((diag_muf * (inv_dx * inv_dx) / rho_c) * dt)
        denom_adv = vof_mom_adv_denom_py(vel_c, dt_over_dx)
        q_pred = [vel_c[j] + ((vd_tot[j] / denom_visc - wf_tot[j]) * (inv_dx / rho_c) - adv_tot[j] / denom_adv) * dt for j in range(3)]
        vel_out = if_sdf_apply_wall_bc_active_py(q_pred, bc, u_tau, d_area, t_hat, u_inf, dt, dx)
        out.append((alpha, nu_sgs, gz, bc, phi, chi, vel_out[0], vel_out[1], vel_out[2], p_rgh, p_prev, rhs, *c[12:15]))
    return out


def oracle_if2_sdf_mom_les_cav_predict(grid, dims, cfg, cav):
    use_cav = (cav[2] > 0.0) or (cav[3] > 0.0)
    return oracle_if2_sdf_mom_les_predict(grid, dims, cfg, use_cav=use_cav)


def oracle_if3_sdf_prgh_rhs_init(grid, dims, cfg):
    dt, dx, _, _, _, _ = cfg
    dt_over_dx = dt / dx
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

    out = []
    for idx, c in enumerate(grid):
        if not sdf_is_fluid_py(c):
            out.append((c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], 0.0, 0.0, 0.0, *c[12:15]))
            continue
        rho_c = rho_of(c[0])
        gz, bc = c[2], c[3]
        cm1 = [nbr_m[ax][idx] for ax in range(3)]
        cp1 = [nbr_p[ax][idx] for ax in range(3)]
        phi2_m = [nbr_m2[ax][idx][4] for ax in range(3)]
        phi2_p = [nbr_p2[ax][idx][4] for ax in range(3)]
        n_hat, _, u_m_eff, u_p_eff, _ = if_sdf_gcibm_prep_py(grid, dims, idx, c, cm1, cp1, phi2_m, phi2_p, dx)
        vel_c = [c[6], c[7], c[8]]
        phi_over_dx = c[4] / dx

        div_uf = 0.0
        for ax in range(3):
            cm, cp = cm1[ax], cp1[ax]
            vc = vel_c[ax]
            op_p = sdf_face_open_bin_py(cp, c[12 + ax])
            op_m = sdf_face_open_bin_py(cm, cm[12 + ax])
            cut_p = sdf_face_is_body_cut_py(cp, c[12 + ax])
            cut_m = sdf_face_is_body_cut_py(cm, cm[12 + ax])
            if op_p > 0.0:
                rho_p = rho_of(cp[0])
                uf_e = 0.5 * (vc + u_p_eff[ax][ax]) + dt_over_dx * (2.0 / (rho_c + rho_p)) * (0.5 * (gz + cp[2])) * (rho_p - rho_c)
            elif cut_p:
                u_mid = [0.5 * (vel_c[j] + u_p_eff[ax][j]) for j in range(3)]
                d_f = phi_over_dx + 0.5 * n_hat[ax]
                if d_f > 0.0:
                    uf_e = u_mid[ax]
                else:
                    dot_n = u_mid[0] * n_hat[0] + u_mid[1] * n_hat[1] + u_mid[2] * n_hat[2]
                    uf_e = u_mid[ax] - n_hat[ax] * dot_n
            else:
                uf_e = 0.0
            if op_m > 0.0:
                rho_m = rho_of(cm[0])
                uf_w = 0.5 * (u_m_eff[ax][ax] + vc) + dt_over_dx * (2.0 / (rho_c + rho_m)) * (0.5 * (cm[2] + gz)) * (rho_c - rho_m)
            elif cut_m:
                u_mid = [0.5 * (vel_c[j] + u_m_eff[ax][j]) for j in range(3)]
                d_f = phi_over_dx - 0.5 * n_hat[ax]
                if d_f > 0.0:
                    uf_w = u_mid[ax]
                else:
                    dot_n = u_mid[0] * n_hat[0] + u_mid[1] * n_hat[1] + u_mid[2] * n_hat[2]
                    uf_w = u_mid[ax] - n_hat[ax] * dot_n
            else:
                uf_w = 0.0
            div_uf += uf_e - uf_w
        rhs_new = (dx / dt) * div_uf
        p_clean = c[9] * (1.0 - bc) if bc > 0.0 else c[9]
        out.append((c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], p_clean, p_clean, rhs_new, *c[12:15]))
    return out


def oracle_if4_sdf_prgh_poisson(grid, dims, cfg):
    _, dx, _, _, omega_j, beta_hb = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    out = []
    for idx, c in enumerate(grid):
        bc = c[3]
        p_rgh, p_prev, rhs = c[9], c[10], c[11]
        if not sdf_is_fluid_py(c):
            out.append((c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], 0.0, p_rgh, rhs, *c[12:15]))
            continue
        rho_c = rho_of(c[0])
        w_re = w_im = 0.0
        for ax in range(3):
            cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
            op_p = sdf_face_open_bin_py(cp, c[12 + ax])
            op_m = sdf_face_open_bin_py(cm, cm[12 + ax])
            bp = (2.0 / (rho_c + rho_of(cp[0]))) * op_p if op_p > 0.0 else 0.0
            bm = (2.0 / (rho_c + rho_of(cm[0]))) * op_m if op_m > 0.0 else 0.0
            w_re += bp + bm
            w_im += bp * cp[9] + bm * cm[9]
        p_star = (w_im - rhs) / (1e-9 + w_re)
        p_jac = lerp_py(p_rgh, p_star, omega_j)
        p_raw = p_jac + beta_hb * (p_jac - p_prev)
        p_next = p_raw * (1.0 - 0.5 * bc) if bc > 0.0 else p_raw
        out.append((c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], p_next, p_rgh, rhs, *c[12:15]))
    return out


def oracle_if4_sdf_prgh_poisson_pcg(grid, dims, cfg):
    """
    64-bit direct linear-solve reference oracle for sharp GCIBM `if4_sdf_prgh_poisson_pcg`.
    """
    _, dx, _, _, omega_j, beta_hb = cfg
    nx, ny, nz = dims
    n = nx * ny * nz
    omega_eff = max((1.0 + beta_hb) * omega_j, 0.1)
    eps_reg = 1.0e-12
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    active = [0.0] * n
    b_face_sum = [0.0] * n
    diag_extra = [0.0] * n
    total_ext = 0.0
    face_b = [[(0.0, 0.0)] * 3 for _ in range(n)]

    for idx, c in enumerate(grid):
        rho_c = rho_of(c[0])
        bc = c[3]
        act_p_c = 1.0 if sdf_is_p_active_py(c) else 0.0
        b_sum = 0.0
        aper_sum = 0.0
        for ax in range(3):
            cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
            op_m = act_p_c * sdf_face_open_bin_py(cm, cm[12 + ax])
            op_p = act_p_c * sdf_face_open_bin_py(cp, c[12 + ax])
            bm = (2.0 / (rho_c + rho_of(cm[0]))) * op_m if op_m > 0.0 else 0.0
            bp = (2.0 / (rho_c + rho_of(cp[0]))) * op_p if op_p > 0.0 else 0.0
            face_b[idx][ax] = (bm, bp)
            b_sum += bm + bp
            aper_sum += op_m + op_p
        b_face_sum[idx] = b_sum
        ac = 1.0 if (sdf_is_fluid_py(c) and aper_sum > 0.0) else 0.0
        active[idx] = ac
        if ac > 0.5:
            w = 0.5 * sponge_of(bc)
            diag_extra[idx] = (w / ((1.0 - w) * omega_eff)) * (b_sum + eps_reg)

    for idx in range(n):
        if active[idx] > 0.5:
            ext_i = diag_extra[idx]
            for ax in range(3):
                bm, bp = face_b[idx][ax]
                ix = idx // (ny * nz)
                rem = idx % (ny * nz)
                iy = rem // nz
                iz = rem % nz
                d = axes[ax]
                jm = (((ix - d[0]) % nx) * ny + ((iy - d[1]) % ny)) * nz + ((iz - d[2]) % nz)
                jp = (((ix + d[0]) % nx) * ny + ((iy + d[1]) % ny)) * nz + ((iz + d[2]) % nz)
                ext_i += bm * (1.0 - active[jm]) + bp * (1.0 - active[jp])
            total_ext += ext_i

    is_closed = total_ext <= 1e-12
    pin_idx = n
    if is_closed:
        max_b = max((b_face_sum[i] for i in range(n) if active[i] > 0.5), default=0.0)
        thresh_b = 0.5 * max_b
        for i in range(n):
            if active[i] > 0.5 and b_face_sum[i] >= thresh_b and b_face_sum[i] > 0.0:
                pin_idx = i
                break
    active_eff = [0.0 if (is_closed and i == pin_idx) else active[i] for i in range(n)]
    n_act = max(sum(active), 1.0)
    rhs_raw = [-grid[i][11] * active[i] for i in range(n)]
    rhs_mean = sum(rhs_raw) / n_act

    A = np.zeros((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                idx = (ix * ny + iy) * nz + iz
                ae = active_eff[idx]
                if ae < 0.5:
                    A[idx, idx] = 1.0
                    b[idx] = 0.0
                    continue
                A[idx, idx] = b_face_sum[idx] + eps_reg + diag_extra[idx]
                for ax, d in enumerate(axes):
                    bm, bp = face_b[idx][ax]
                    jm = (((ix - d[0]) % nx) * ny + ((iy - d[1]) % ny)) * nz + ((iz - d[2]) % nz)
                    jp = (((ix + d[0]) % nx) * ny + ((iy + d[1]) % ny)) * nz + ((iz + d[2]) % nz)
                    if active_eff[jm] > 0.5 and bm > 0.0:
                        A[idx, jm] -= bm
                    if active_eff[jp] > 0.5 and bp > 0.0:
                        A[idx, jp] -= bp
                b[idx] = (rhs_raw[idx] - (rhs_mean if is_closed else 0.0)) * ae
    p_sol = np.linalg.solve(A, b)
    rel = float(np.linalg.norm(b - A @ p_sol) / max(np.linalg.norm(b), 1.0))
    assert rel < 1e-12, f"if4_sdf_prgh_poisson_pcg oracle residual {rel}"
    out = []
    for idx, c in enumerate(grid):
        p_next = float(p_sol[idx]) * active_eff[idx]
        out.append((c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], p_next, c[9], c[11], *c[12:15]))
    return out


def oracle_if4_sdf_prgh_mg(grid, dims, cfg):
    """
    64-bit reference oracle for sync-free 5-level sharp GCIBM `if4_sdf_prgh_mg` (`3 x V(1, 2)` + L4 SSOR).
    """
    _, dx, _, _, omega_j, beta_hb = cfg
    omega_eff = max((1.0 + beta_hb) * omega_j, 0.1)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    active, bx_a, by_a, bz_a, dex_a, b0, p0 = [], [], [], [], [], [], []
    for idx, c in enumerate(grid):
        rho_c = rho_of(c[0])
        bc = c[3]
        act_p_c = 1.0 if sdf_is_p_active_py(c) else 0.0
        f_axes = []
        aper_sum = 0.0
        for ax in range(3):
            cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
            op_m = act_p_c * sdf_face_open_bin_py(cm, cm[12 + ax])
            op_p = act_p_c * sdf_face_open_bin_py(cp, c[12 + ax])
            bm = (2.0 / (rho_c + rho_of(cm[0]))) * op_m if op_m > 0.0 else 0.0
            bp = (2.0 / (rho_c + rho_of(cp[0]))) * op_p if op_p > 0.0 else 0.0
            f_axes.append((bm, bp))
            aper_sum += op_m + op_p
        bx, by, bz = f_axes
        b_sum = bx[0] + bx[1] + by[0] + by[1] + bz[0] + bz[1]
        ac = 1.0 if (sdf_is_fluid_py(c) and aper_sum > 0.0) else 0.0
        w = 0.5 * sponge_of(bc)
        d_ex = ac * (w / ((1.0 - w) * omega_eff)) * b_sum
        active.append(ac)
        bx_a.append(bx); by_a.append(by); bz_a.append(bz); dex_a.append(d_ex)
        b0.append(-c[11] * ac)
        p0.append(c[9] * ac)
    p_sol, norm0, norm1 = cut_mg_solve_periodic_5s_py(active, bx_a, by_a, bz_a, dex_a, b0, p0, dims)
    assert norm1 < 1e-2 * max(norm0, 1e-12), f"if4_sdf_prgh_mg residual {norm0:.3e} -> {norm1:.3e}"
    return [
        (c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], p_sol[i] * active[i], c[9], c[11], *c[12:15])
        for i, c in enumerate(grid)
    ]


def oracle_if5_sdf_vel_correct(grid, dims, cfg):
    dt, dx, u_inf, _, _, _ = cfg
    half_dt_inv_dx = 0.5 * dt / dx
    u_cap = 2.5 * dx / max(dt, 1e-12)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    targets = (u_inf, 0.0, 0.0)

    out = []
    for idx, c in enumerate(grid):
        bc = c[3]
        if not sdf_is_fluid_py(c):
            czm = nbr_m[2][idx]
            v_new = (czm[6], czm[7], czm[8]) if bc < -1.75 else (0.0, 0.0, 0.0)
            out.append((c[0], c[1], c[2], c[3], c[4], c[5], v_new[0], v_new[1], v_new[2], c[9], c[10], c[11], *c[12:15]))
            continue
        rho_c = rho_of(c[0])
        gz, p_rgh = c[2], c[9]
        sp = sponge_of(bc)
        v_new = []
        for ax in range(3):
            cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
            op_p = sdf_face_open_bin_py(cp, c[12 + ax])
            op_m = sdf_face_open_bin_py(cm, cm[12 + ax])
            if op_p > 0.0:
                rho_p = rho_of(cp[0])
                gp_p = (2.0 / (rho_c + rho_p)) * op_p * ((cp[9] - p_rgh) - 0.5 * (gz + cp[2]) * (rho_p - rho_c))
            else:
                gp_p = 0.0
            if op_m > 0.0:
                rho_m = rho_of(cm[0])
                gp_m = (2.0 / (rho_c + rho_m)) * op_m * ((p_rgh - cm[9]) - 0.5 * (cm[2] + gz) * (rho_c - rho_m))
            else:
                gp_m = 0.0
            vc = clamp_py(c[6 + ax] - half_dt_inv_dx * (gp_p + gp_m), -u_cap, u_cap)
            v_new.append((1.0 - sp) * vc + sp * targets[ax] if sp > 0.0 else vc)
        out.append((c[0], c[1], c[2], c[3], c[4], c[5], v_new[0], v_new[1], v_new[2], p_rgh, c[10], c[11], *c[12:15]))
    return out


def oracle_if5_sdf_vof_vel_step(grid, dims, cfg):
    dt, dx, _, c_alpha, _, _ = cfg
    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    op_axes = []
    phi_full_axes = []
    max_phi = 0.0
    for ax in range(3):
        ops = []
        phis = []
        for idx, cL in enumerate(grid):
            cR = nbr_p[ax][idx]
            op = cL[12 + ax]
            if not sdf_is_fluid_py(cL) or not sdf_is_fluid_py(cR) or op <= 0.0:
                ops.append(0.0)
                phis.append(0.0)
            else:
                rhoL, rhoR = rho_of(cL[0]), rho_of(cR[0])
                betaF = 2.0 / (rhoL + rhoR)
                gzF = 0.5 * (cL[2] + cR[2])
                dpBf = (cR[9] - cL[9]) - gzF * (rhoR - rhoL)
                phiRaw = 0.5 * (cL[6 + ax] + cR[6 + ax]) - (dt / dx) * betaF * dpBf
                phiFull = (dt / dx) * phiRaw
                max_phi = max(max_phi, abs(phiFull))
                ops.append(1.0)
                phis.append(phiFull)
        op_axes.append(ops)
        phi_full_axes.append(phis)

    n_sub = vof_adaptive_subcycles_py(max_phi)
    inv_n = 1.0 / float(n_sub)
    phi_axes = [[clamp_py(p * inv_n, -0.165, 0.165) for p in phis] for phis in phi_full_axes]

    op_w_axes = [shift3d_grid(op_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    op_ee_axes = [shift3d_grid(op_axes[ax], dims, d) for ax, d in enumerate(axes)]
    phi_w_axes = [shift3d_grid(phi_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    import plic_vof_oracle as pvo
    body_cut = pvo.sdf_body_cut_mask_grid(grid, nbr_m, nbr_p, sdf_is_fluid_py, sdf_face_is_body_cut_py)
    op_x_pairs = list(zip(op_axes[0], phi_axes[0]))
    op_y_pairs = list(zip(op_axes[1], phi_axes[1]))
    op_z_pairs = list(zip(op_axes[2], phi_axes[2]))
    div_phi_raw = [
        sum(phi_axes[ax][idx] - phi_w_axes[ax][idx] for ax in range(3))
        for idx in range(len(grid))
    ]

    a_cur = [c[0] for c in grid]
    for _ in range(n_sub):
        dm_dyn = pvo.plic_dynamic_dil_mask(a_cur, body_cut, op_x_pairs, op_y_pairs, op_z_pairs, dims)
        div_phi = [dm_dyn[idx] * div_phi_raw[idx] for idx in range(len(grid))]
        am1 = [shift3d_grid(a_cur, dims, (-d[0], -d[1], -d[2])) for d in axes]
        ap1 = [shift3d_grid(a_cur, dims, d) for d in axes]
        ap2 = [shift3d_grid(a_cur, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

        gsq = []
        for idx, ac in enumerate(a_cur):
            s = 0.0
            for ax in range(3):
                am_ref = lerp_py(ac, am1[ax][idx], op_w_axes[ax][idx])
                ap_ref = lerp_py(ac, ap1[ax][idx], op_axes[ax][idx])
                da = 0.5 * (ap_ref - am_ref)
                s += da * da
            gsq.append(s)
        gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

        ex_axes = []
        for ax in range(3):
            ef = []
            for idx, aL in enumerate(a_cur):
                aLL = am1[ax][idx]
                aR = ap1[ax][idx]
                aRR = ap2[ax][idx]
                aLL_ref = lerp_py(aL, aLL, op_w_axes[ax][idx])
                aRR_ref = lerp_py(aR, aRR, op_ee_axes[ax][idx])
                phiLam = phi_axes[ax][idx]
                pos = phiLam >= 0.0
                don = aL if pos else aR
                acc = aR if pos else aL
                upr = aLL_ref if pos else aRR_ref
                f_upw = phiLam * don
                c_cfl = min(abs(phiLam), 1.0)
                omc = 1.0 - c_cfl
                pc = c_cfl * omc
                d_up = don - upr
                d_dn = acc - don
                da_sq = (aR - aL) ** 2
                g3d = max(da_sq, 0.5 * (gsq[idx] + gsq_p1[ax][idx]))
                gam = min(1.0, (1.5 * da_sq) / (g3d + 1e-8))
                s_up = 1.0 if d_up >= 0.0 else -1.0
                s_ph = 1.0 if pos else -1.0
                uV = s_up * d_up
                dV = max(0.0, s_up * d_dn)
                mVl = (pc * uV * dV) / (uV + dV + 1e-6)
                chiC = min(c_cfl * dV, omc * uV)
                cuq = min(chiC, pc * (uV + 3.0 * dV) * 0.125)
                mCic = lerp_py(cuq, chiC, gam)
                a_anti = (s_ph * s_up) * lerp_py(mVl, mCic, w_cic)
                ef.append((f_upw, a_anti))
            ex_axes.append(ef)

        wx_axes = [shift3d_grid(ex_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
        r_lims = []
        for idx, ac in enumerate(a_cur):
            div_upw = p_in = p_out = 0.0
            for ax in range(3):
                ue, ae = ex_axes[ax][idx]
                uw, aw = wx_axes[ax][idx]
                div_upw += ue - uw
                p_in += max(-ae, 0.0) + max(aw, 0.0)
                p_out += max(ae, 0.0) + max(-aw, 0.0)
            a_low = ac - (div_upw - ac * div_phi[idx])
            rP = min(1.0, max(0.0, 1.0 - a_low) / (p_in + 1e-12))
            rM = min(1.0, max(0.0, a_low) / (p_out + 1e-12))
            r_lims.append((rP, rM))

        r_p1 = [shift3d_grid(r_lims, dims, d) for d in axes]
        ftot_axes = []
        for ax in range(3):
            ft = []
            for idx in range(len(a_cur)):
                ue, ae = ex_axes[ax][idx]
                rL = r_lims[idx]
                rR = r_p1[ax][idx]
                lim = min(rL[1], rR[0]) if ae >= 0.0 else min(rL[0], rR[1])
                ft.append(ue + ae * lim)
            ftot_axes.append(ft)
        ftot_w = [shift3d_grid(ftot_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]

        a_next = []
        for idx, (ac, c) in enumerate(zip(a_cur, grid)):
            gz, bc, phi = c[2], c[3], c[4]
            if bc <= -0.5:
                a_next.append(0.0)
            elif phi > 0.0:
                div_tot = sum(ftot_axes[ax][idx] - ftot_w[ax][idx] for ax in range(3))
                div_net = div_tot - ac * div_phi[idx]
                a_adv = clamp_py(ac - div_net, 0.0, 1.0)
                a_inf = 1.0 if gz < 0.0 else 0.0
                a_next.append(clamp_py(lerp_py(a_adv, a_inf, bc), 0.0, 1.0) if bc > 0.0 else a_adv)
            else:
                a_inf = 1.0 if gz < 0.0 else 0.0
                ws_nb = wa_nb = 0.0
                for ax in range(3):
                    cm1, cp1 = nbr_m[ax][idx], nbr_p[ax][idx]
                    wm = 1.0 if sdf_is_fluid_py(cm1) else 0.0
                    wp = 1.0 if sdf_is_fluid_py(cp1) else 0.0
                    ws_nb += wm + wp
                    wa_nb += wm * am1[ax][idx] + wp * ap1[ax][idx]
                a_ext = (wa_nb / max(ws_nb, 1e-5)) if ws_nb > 1e-5 else a_inf
                a_next.append(clamp_py(lerp_py(a_ext, a_inf, bc) if bc > 0.0 else a_ext, 0.0, 1.0))
        a_cur = a_next

    vel_cells = oracle_if5_sdf_vel_correct(grid, dims, cfg)
    out = []
    for c_old, c_vel, a_new in zip(grid, vel_cells, a_cur):
        a_old, nu_t, gz, bc, phi, chi = c_old[0], c_old[1], c_old[2], c_old[3], c_old[4], c_old[5]
        p_old, rhs = c_old[9], c_old[11]
        p_warm = (p_old + (rho_of(a_new) - rho_of(a_old)) * gz) if sdf_is_fluid_py(c_old) else 0.0
        out.append((a_new, nu_t, gz, bc, phi, chi, c_vel[6], c_vel[7], c_vel[8], p_warm, p_old, rhs, *c_old[12:15]))
    return out


def oracle_if5_sdf_plic_vof_vel_step(grid, dims, cfg):
    import plic_vof_oracle as pvo
    dt, dx, _, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    op_full_x, op_full_y, op_full_z = [], [], []
    a0, vfs = [], []
    max_phi = 0.0
    for idx, cL in enumerate(grid):
        for ax, lst in ((0, op_full_x), (1, op_full_y), (2, op_full_z)):
            cR = nbr_p[ax][idx]
            op = cL[12 + ax]
            if not sdf_is_fluid_py(cL) or not sdf_is_fluid_py(cR) or op <= 0.0:
                lst.append((0.0, 0.0))
            else:
                rhoL, rhoR = rho_of(cL[0]), rho_of(cR[0])
                betaF = 2.0 / (rhoL + rhoR)
                gzF = 0.5 * (cL[2] + cR[2])
                dpBf = (cR[9] - cL[9]) - gzF * (rhoR - rhoL)
                phiRaw = 0.5 * (cL[6 + ax] + cR[6 + ax]) - (dt / dx) * betaF * dpBf
                phiFull = (dt / dx) * phiRaw
                max_phi = max(max_phi, abs(phiFull))
                lst.append((1.0, phiFull))
        a0.append(cL[0])
        vfs.append(1.0)

    n_pairs = vof_adaptive_plic_pairs_py(max_phi)
    inv_n = 0.5 / float(n_pairs)
    op_x = [(o, clamp_py(p * inv_n, -0.165, 0.165)) for o, p in op_full_x]
    op_y = [(o, clamp_py(p * inv_n, -0.165, 0.165)) for o, p in op_full_y]
    op_z = [(o, clamp_py(p * inv_n, -0.165, 0.165)) for o, p in op_full_z]

    def sdf_substep(a_raw):
        am1 = [shift3d_grid(a_raw, dims, (-d[0], -d[1], -d[2])) for d in axes]
        ap1 = [shift3d_grid(a_raw, dims, d) for d in axes]
        res = []
        for idx, (ac, c) in enumerate(zip(a_raw, grid)):
            gz, bc, phi = c[2], c[3], c[4]
            if bc <= -0.5:
                res.append(0.0)
            elif phi > 0.0:
                a_adv = clamp_py(ac, 0.0, 1.0)
                a_inf = 1.0 if gz < 0.0 else 0.0
                res.append(clamp_py(lerp_py(a_adv, a_inf, bc), 0.0, 1.0) if bc > 0.0 else a_adv)
            else:
                a_inf = 1.0 if gz < 0.0 else 0.0
                ws_nb = wa_nb = 0.0
                for ax in range(3):
                    cm1, cp1 = nbr_m[ax][idx], nbr_p[ax][idx]
                    wm = 1.0 if sdf_is_fluid_py(cm1) else 0.0
                    wp = 1.0 if sdf_is_fluid_py(cp1) else 0.0
                    ws_nb += wm + wp
                    wa_nb += wm * am1[ax][idx] + wp * ap1[ax][idx]
                a_ext = (wa_nb / max(ws_nb, 1e-5)) if ws_nb > 1e-5 else a_inf
                res.append(clamp_py(lerp_py(a_ext, a_inf, bc) if bc > 0.0 else a_ext, 0.0, 1.0))
        return res

    body_cut = pvo.sdf_body_cut_mask_grid(grid, nbr_m, nbr_p, sdf_is_fluid_py, sdf_face_is_body_cut_py)
    a2 = a0
    for _ in range(n_pairs):
        a1_raw = pvo.plic_wy_step_volfrac_xyz(a2, vfs, op_x, op_y, op_z, dims, cancel_dil3=True, f32=True, body_cut=body_cut)
        a1 = sdf_substep(a1_raw)
        a2_raw = pvo.plic_wy_step_volfrac_zyx(a1, vfs, op_x, op_y, op_z, dims, cancel_dil3=True, f32=True, body_cut=body_cut)
        a2 = sdf_substep(a2_raw)

    vel_cells = oracle_if5_sdf_vel_correct(grid, dims, cfg)
    out = []
    for c_old, c_vel, a_new in zip(grid, vel_cells, a2):
        a_old, nu_t, gz, bc, phi, chi = c_old[0], c_old[1], c_old[2], c_old[3], c_old[4], c_old[5]
        p_old, rhs = c_old[9], c_old[11]
        p_warm = (p_old + (rho_of(a_new) - rho_of(a_old)) * gz) if sdf_is_fluid_py(c_old) else 0.0
        out.append((a_new, nu_t, gz, bc, phi, chi, c_vel[6], c_vel[7], c_vel[8], p_warm, p_old, rhs, *c_old[12:15]))
    return out


def _cross3_py(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _if6_sdf_wrench_core(grid, dims, cfg, grid_origin, x_ref, gt_in=None, tu_inf=0.0, shear_only=False):
    _, dx, _, _, _, _ = cfg
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    nbr_m2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    nbr_p2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]
    pts = grid_pts_py(dims, grid_origin, dx) if grid_origin is not None else None
    area = dx * dx
    dv = dx * area

    def _med_ax_grad(pc, pm, pp, dm, dp):
        gm = (pc - pm) / max(dm, 1.0e-12)
        gp = (pp - pc) / max(dp, 1.0e-12)
        gc = (pp - pm) / max(dm + dp, 1.0e-12)
        if gm * gp < -0.05:
            return gp if abs(gp) >= abs(gm) else gm
        return gc

    n_buf = []
    for idx, c in enumerate(grid):
        phi_c = c[4]
        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]
        gx = _med_ax_grad(phi_c, cm[0][4], cp[0][4], dx, dx)
        gy = _med_ax_grad(phi_c, cm[1][4], cp[1][4], dx, dx)
        gz_n = _med_ax_grad(phi_c, cm[2][4], cp[2][4], dx, dx)
        invm = 1.0 / math.sqrt(gx * gx + gy * gy + gz_n * gz_n + 1.0e-12)
        has_cut = (
            c[12] < 1.0 or c[13] < 1.0 or c[14] < 1.0 or
            cm[0][12] < 1.0 or cm[1][13] < 1.0 or cm[2][14] < 1.0 or
            any(nb[3] > -0.5 and not sdf_is_p_active_py(nb) for nb in (*cm, *cp))
        )
        near_body = 1.0 if (phi_c <= 0.0 or (sdf_is_fluid_py(c) and has_cut)) else 0.0
        n_buf.append(((gx * invm, gy * invm, gz_n * invm), near_body))
    n_m = [shift3d_grid(n_buf, dims, (-d[0], -d[1], -d[2])) for d in axes]
    n_p = [shift3d_grid(n_buf, dims, d) for d in axes]

    pw_buf = []
    for idx, c in enumerate(grid):
        p_c, phi_c = c[9], c[4]
        n_c, near_c = n_buf[idx]
        if not sdf_is_fluid_py(c) or near_c < 0.5:
            pw_buf.append((p_c, 0.0))
            continue
        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]
        dp_loc = max((abs(nb[9] - p_c) if sdf_is_p_active_py(nb) else 0.0) for nb in (*cm, *cp))
        if dp_loc <= 1.0e-6:
            pw_buf.append((p_c, 0.0))
            continue
        da_sq = sum((cp[ax][0] - cm[ax][0]) ** 2 for ax in range(3))
        fs_clean = clamp_py(1.0 - 4.0 * da_sq, 0.0, 1.0)
        vel = c[6:9]
        vn = sum(vel[j] * n_c[j] for j in range(3))
        u_imp = max(-vn, 0.0)
        ut = [vel[j] - n_c[j] * vn for j in range(3)]
        ut2 = sum(u_j * u_j for u_j in ut)
        dn = []
        for ax in range(3):
            (nm_a, near_m), (np_a, near_p) = n_m[ax][idx], n_p[ax][idx]
            ok_m = (near_m > 0.5) and (sum(n_c[j] * nm_a[j] for j in range(3)) > 0.45) and (cm[ax][3] > -0.5) and (cm[ax][4] < 1.6 * dx)
            ok_p = (near_p > 0.5) and (sum(n_c[j] * np_a[j] for j in range(3)) > 0.45) and (cp[ax][3] > -0.5) and (cp[ax][4] < 1.6 * dx)
            if ok_m and ok_p:
                dn.append([(np_a[j] - nm_a[j]) / (2.0 * dx) for j in range(3)])
            elif ok_p:
                dn.append([(np_a[j] - n_c[j]) / dx for j in range(3)])
            elif ok_m:
                dn.append([(n_c[j] - nm_a[j]) / dx for j in range(3)])
            else:
                dn.append([0.0, 0.0, 0.0])
        ut_grad_n = [dn[0][j] * ut[0] + dn[1][j] * ut[1] + dn[2][j] * ut[2] for j in range(3)]
        cent = max(sum(ut[j] * ut_grad_n[j] for j in range(3)), 0.0)
        kap_c = (cent / ut2) if ut2 > 1.0e-8 else 0.0
        kap_iso = max(dn[0][0] + dn[1][1] + dn[2][2], 0.0)
        d_wall = max(math.sqrt(sum((n_c[j] * dx) ** 2 for j in range(3))), dx)
        kap_trans = max(kap_iso - kap_c, 0.0)
        w_res = clamp_py((0.45 - kap_trans * d_wall) * 5.0, 0.0, 1.0)
        phi_eff = min(max(phi_c, 0.0), 0.80 * d_wall)
        w_stag = clamp_py(kap_iso * phi_eff * 6.0, 0.0, 1.0)
        k_phi = min(kap_c * phi_eff, 0.36)
        suct_fac = k_phi / (1.0 - k_phi)
        rho_c = rho_of(c[0])
        dp_bern = fs_clean * w_res * rho_c * (0.5 * w_stag * (u_imp * u_imp) - ut2 * suct_fac)
        pw_buf.append((p_c + dp_bern, w_res))

    pw_m = [shift3d_grid(pw_buf, dims, (-d[0], -d[1], -d[2])) for d in axes]
    pw_p = [shift3d_grid(pw_buf, dims, d) for d in axes]

    ap = []
    for idx, c in enumerate(grid):
        alpha, phi = c[0], c[4]
        if phi > 0.0:
            ap.append((alpha, c[9], pw_buf[idx][0]))
        else:
            n_c = n_buf[idx][0]
            cm = [nbr_m[ax][idx] for ax in range(3)]
            cp = [nbr_p[ax][idx] for ax in range(3)]
            g_xy = a_g_xy = w_xy = a_w_xy = 0.0
            g_sum = p_g = g_sum0 = p_g0 = p_g0_b = w_res_g0 = s_sum = p_s = p_s_b = 0.0
            is_sheet = False
            for ax in range(3):
                wm = 1.0 if sdf_is_fluid_py(cm[ax]) else 0.0
                wp = 1.0 if sdf_is_fluid_py(cp[ax]) else 0.0
                if wm > 0.0 and wp > 0.0:
                    is_sheet = True
                gm0 = wm * cm[ax][12 + ax]
                gp0 = wp * c[12 + ax]
                if ax < 2:
                    g_xy += gm0 + gp0
                    a_g_xy += gm0 * cm[ax][0] + gp0 * cp[ax][0]
                    w_xy += wm + wp
                    a_w_xy += wm * cm[ax][0] + wp * cp[ax][0]
                gm = gm0 * (max(-n_c[ax], 0.0) ** 4)
                gp = gp0 * (max(n_c[ax], 0.0) ** 4)
                g_sum += gm + gp
                p_g += gm * pw_m[ax][idx][0] + gp * pw_p[ax][idx][0]
                g_sum0 += gm0 + gp0
                p_g0 += gm0 * pw_m[ax][idx][0] + gp0 * pw_p[ax][idx][0]
                w_res_g0 += gm0 * pw_m[ax][idx][1] + gp0 * pw_p[ax][idx][1]
                p_g0_b += gm0 * cm[ax][9] + gp0 * cp[ax][9]
                sm = 0.0 if (wp > 0.0 and cm[ax][4] < cp[ax][4]) else wm
                sp = 0.0 if (wm > 0.0 and cp[ax][4] <= cm[ax][4]) else wp
                s_sum += sm + sp
                p_s += sm * pw_m[ax][idx][0] + sp * pw_p[ax][idx][0]
                p_s_b += sm * cm[ax][9] + sp * cp[ax][9]
            if g_xy > 1e-6:
                a_eff = a_g_xy / g_xy
            elif w_xy > 1e-6:
                a_eff = a_w_xy / w_xy
            else:
                a_eff = alpha
            if g_sum0 > 1e-6:
                p_ext_base = p_g0_b / g_sum0
            elif s_sum > 1e-6:
                p_ext_base = p_s_b / s_sum
            else:
                p_ext_base = 0.0
            if g_sum0 > 1e-6:
                p_iso = p_g0 / g_sum0
                if g_sum > 1e-6 and not is_sheet:
                    w_res_nb = w_res_g0 / g_sum0
                    p_norm = p_g / g_sum
                    p_ext_curv = p_iso + w_res_nb * (p_norm - p_iso)
                else:
                    p_ext_curv = p_iso
            elif s_sum > 1e-6:
                p_ext_curv = p_s / s_sum
            else:
                p_ext_curv = 0.0
            ap.append((a_eff, p_ext_base, p_ext_curv))
    ap_zp = shift3d_grid(ap, dims, (0, 0, 1))

    water_vol = mix_ke = px_mom = pz_mom = 0.0
    fx_craft = fy_craft = fz_craft = 0.0
    mx_craft = my_craft = mz_craft = 0.0
    for idx, c in enumerate(grid):
        alpha, _, gz, bc, phi, chi, u, v, w = c[:9]
        if -1.75 <= bc <= -0.5:
            continue
        pos = pts[idx] if pts is not None else (0.0, 0.0, 0.0)
        r_arm = (pos[0] - x_ref[0], pos[1] - x_ref[1], pos[2] - x_ref[2])
        cm = [nbr_m[ax][idx] for ax in range(3)]
        cp = [nbr_p[ax][idx] for ax in range(3)]
        a_eff_c, p_base_c, p_curv_c = ap[idx]
        a_eff_zp = ap_zp[idx][0]
        if bc < -1.75:
            op_tank_zp = not_solid_of(cp[2][3])
            op_block_zp = op_tank_zp * (1.0 - c[14])
            if op_block_zp != 0.0 and not shear_only:
                fz_if = area * op_block_zp * (0.5 * (gz + cp[2][2])) * (rho_of(a_eff_zp) - rho_of(a_eff_c))
                fz_craft += fz_if
                dm = _cross3_py(r_arm, (0.0, 0.0, fz_if))
                mx_craft += dm[0]
                my_craft += dm[1]
                mz_craft += dm[2]
            continue

        ns_m = [not_solid_of(cm[ax][3]) for ax in range(3)]
        ns_p = [not_solid_of(cp[ax][3]) for ax in range(3)]
        op_xm = ns_m[0] * cm[0][12]
        op_xp = ns_p[0] * c[12]
        op_ym = ns_m[1] * cm[1][13]
        op_yp = ns_p[1] * c[13]
        op_zm = ns_m[2] * cm[2][14]
        op_zp = ns_p[2] * c[14]
        wall_xm = 1.0 - ns_m[0]
        wall_xp = 1.0 - ns_p[0]
        wall_ym = 1.0 - ns_m[1]
        wall_yp = 1.0 - ns_p[1]
        wall_zm = 1.0 - ns_m[2]
        wall_zp = 1.0 - ns_p[2]
        wall_wet = 1.0 if phi > -0.49 * dx else 0.0
        op_block_zp = ns_p[2] - op_zp
        dop_x = (op_xm + wall_xm * wall_wet * cm[0][12]) - (op_xp + wall_xp * wall_wet * c[12])
        dop_y = (op_ym + wall_ym * wall_wet * cm[1][13]) - (op_yp + wall_yp * wall_wet * c[13])
        dop_z = (op_zm + wall_zm * wall_wet * cm[2][14]) - (op_zp + wall_zp * wall_wet * c[14])

        rho_eff_c = rho_of(a_eff_c)
        fx_pres = area * dop_x * (p_curv_c - rho_eff_c * gz) if dop_x != 0.0 else 0.0
        fx_pres_base = area * dop_x * (p_base_c - rho_eff_c * gz) if dop_x != 0.0 else 0.0
        fy_pres = area * dop_y * (p_base_c - rho_eff_c * gz) if dop_y != 0.0 else 0.0
        fz_dyn = area * dop_z * p_base_c if dop_z != 0.0 else 0.0
        fz_iface = area * op_block_zp * (0.5 * (gz + cp[2][2])) * (rho_of(a_eff_zp) - rho_eff_c) if op_block_zp != 0.0 else 0.0
        fz_buoy = rho_eff_c * ((cp[2][2] - cm[2][2]) / (2.0 * dx)) * chi * dv if chi > 0.0 else 0.0
        if wall_zm > 0.0 or wall_zp > 0.0:
            fz_contact = area * rho_eff_c * (
                wall_zm * (1.0 - wall_wet * cm[2][14]) * (0.5 * (gz + cm[2][2]))
                - wall_zp * (1.0 - wall_wet * c[14]) * (0.5 * (gz + cp[2][2]))
            )
        else:
            fz_contact = 0.0
        fz_pres = fz_dyn + fz_iface + fz_buoy + fz_contact

        if not shear_only:
            fx_craft += fx_pres
            fy_craft += fy_pres
            fz_craft += fz_pres
            if fx_pres_base != 0.0 or fy_pres != 0.0 or fz_pres != 0.0:
                dm_p = _cross3_py(r_arm, (fx_pres_base, fy_pres, fz_pres))
                mx_craft += dm_p[0]
                my_craft += dm_p[1]
                mz_craft += dm_p[2]

        if phi > 0.0:
            rho_c = rho_of(alpha)
            rho_dv = rho_c * dv
            water_vol += alpha * dv
            mix_ke += 0.5 * rho_dv * (u * u + v * v + w * w)
            px_mom += rho_dv * u
            pz_mom += rho_dv * w
            phi2_m = [nbr_m2[ax][idx][4] for ax in range(3)]
            phi2_p = [nbr_p2[ax][idx][4] for ax in range(3)]
            n_hat, d_area, _, _, u_ref = if_sdf_gcibm_prep_py(grid, dims, idx, c, cm, cp, phi2_m, phi2_p, dx)
            if d_area > 0.0:
                nu_mol = mu_of(alpha) / rho_c
                if tu_inf > 0.0 and gt_in is not None:
                    import trans_oracle as to
                    d3 = [dx, dx, dx]
                    u_tau, _, t_hat = to.if_sdf_trans_wall_utau_py(
                        c, cm, cp, d3, d3, d3, d3, d3, dx, phi, u_ref, n_hat, d_area, dx, rho_c, nu_mol, gt_in[idx], tu_inf, if_sdf_spalding_from_probe_py,
                    )
                else:
                    u_tau, _, t_hat = if_sdf_spalding_from_probe_py(phi, u_ref, n_hat, d_area, dx, nu_mol)
                tau_area = rho_c * (u_tau * u_tau) * d_area
                df_s = (t_hat[0] * tau_area, t_hat[1] * tau_area, t_hat[2] * tau_area)
                fx_craft += df_s[0]
                fy_craft += df_s[1]
                fz_craft += df_s[2]
                step_surf = min(phi, dx)
                r_surf = (
                    r_arm[0] - n_hat[0] * step_surf,
                    r_arm[1] - n_hat[1] * step_surf,
                    r_arm[2] - n_hat[2] * step_surf,
                )
                dm_s = _cross3_py(r_surf, df_s)
                mx_craft += dm_s[0]
                my_craft += dm_s[1]
                mz_craft += dm_s[2]

    return water_vol, mix_ke, px_mom, pz_mom, (fx_craft, fy_craft, fz_craft), (mx_craft, my_craft, mz_craft)


def oracle_if6_sdf_two_phase_forces(grid, dims, cfg):
    wv, ke, px, pz, f_vec, _ = _if6_sdf_wrench_core(grid, dims, cfg, None, (0.0, 0.0, 0.0))
    return ((wv, ke), ((px, pz), (f_vec[0], f_vec[2])))


def oracle_if6_sdf_forces_moments(grid, dims, cfg, grid_origin, x_ref):
    wv, ke, _, _, f_vec, m_vec = _if6_sdf_wrench_core(grid, dims, cfg, grid_origin, x_ref)
    return ((wv, ke), (f_vec, m_vec))


def oracle_if6_sdf_two_phase_forces_trans(grid, gt_in, dims, cfg, trans_cfg):
    tu_inf, sh_flag = trans_cfg
    wv, ke, px, pz, f_vec, _ = _if6_sdf_wrench_core(grid, dims, cfg, None, (0.0, 0.0, 0.0), gt_in=gt_in, tu_inf=tu_inf, shear_only=(sh_flag > 0.5))
    return ((wv, ke), ((px, pz), (f_vec[0], f_vec[2])))


def oracle_if6_sdf_forces_moments_trans(grid, gt_in, dims, cfg, grid_origin, x_ref, trans_cfg):
    tu_inf, sh_flag = trans_cfg
    wv, ke, _, _, f_vec, m_vec = _if6_sdf_wrench_core(grid, dims, cfg, grid_origin, x_ref, gt_in=gt_in, tu_inf=tu_inf, shear_only=(sh_flag > 0.5))
    return ((wv, ke), (f_vec, m_vec))


def cav_bubble_radius_py(alpha_l, n0, a_nuc):
    a_l = clamp_py(alpha_l, 0.0, 1.0)
    a_v = max(1.0 - a_l, max(a_nuc, 1e-7))
    vol_ratio = (3.0 * a_v) / (4.0 * 3.141592653589793 * max(a_l, 1e-4))
    r_num = vol_ratio ** (1.0 / 3.0) if vol_ratio > 1e-28 else 0.0
    r_den = max(max(n0, 1.0) ** (1.0 / 3.0), 1.0)
    return max(r_num / r_den, 1e-7)


def cav_schnerr_sauer_rates_py(alpha_l, p_rel, rho_l, rho_v, c_v, c_c, n0, a_nuc, p_reg):
    if c_v <= 0.0 and c_c <= 0.0:
        return (0.0, 0.0), (0.0, 0.0)
    a_l = clamp_py(alpha_l, 0.0, 1.0)
    a_v = 1.0 - a_l
    a_fl = max(a_nuc, 1e-7)
    a_ve = max(a_v, a_fl)
    a_le = max(a_l, a_fl)
    rho = max(a_l * rho_l + a_v * rho_v, rho_v)
    r_b = cav_bubble_radius_py(a_l, n0, a_fl)
    three_rb = 3.0 / r_b
    p_fl = max(p_reg, 1.0)
    two_third = (2.0 / 3.0) / max(rho_l, 1.0)
    rho_diff = max(rho_l - rho_v, 0.0) / rho
    rho_prod = (rho_l * rho_v) / rho
    if p_rel < 0.0 and c_v > 0.0:
        dp = -p_rel
        v_bub = math.sqrt(two_third * dp)
        lam_v = c_v * three_rb * a_ve * v_bub
        k_cav = c_v * rho_diff * three_rb * a_le * a_ve * math.sqrt(two_third / max(dp, p_fl))
        m_dot = rho_prod * lam_v * a_l
        return (k_cav, m_dot), (lam_v, 0.0)
    if p_rel > 0.0 and c_c > 0.0:
        dp = p_rel
        v_bub = math.sqrt(two_third * dp)
        lam_c = c_c * three_rb * a_le * v_bub
        k_cav = c_c * rho_diff * three_rb * a_le * a_v * math.sqrt(two_third / max(dp, p_fl))
        m_dot = -rho_prod * lam_c * a_v
        return (k_cav, m_dot), (0.0, lam_c)
    return (0.0, 0.0), (0.0, 0.0)


def cav_alpha_implicit_update_py(a_adv, lam_v, lam_c, dt_s):
    a = clamp_py(a_adv, 0.0, 1.0)
    dtp = max(dt_s, 0.0)
    lv = max(lam_v, 0.0)
    lc = max(lam_c, 0.0)
    return clamp_py((a + dtp * lc) / (1.0 + dtp * (lc + lv)), 0.0, 1.0)


def if_sdf_cav_poisson_terms_py(c, ac, b_face_sum, cfg, cav):
    dt, dx = cfg[0], cfg[1]
    dp_cav, p_reg, c_v, c_c, n0, a_nuc = cav
    bc = c[3]
    if ac <= 0.5 or bc != 0.0 or (c_v <= 0.0 and c_c <= 0.0):
        return (0.0, 0.0)
    alpha_l, gz, chi, p_rgh = c[0], c[2], c[5], c[9]
    p_rgh_v = rho_of(alpha_l) * gz - dp_cav
    p_rel = p_rgh - p_rgh_v
    (k_cav, _), _ = cav_schnerr_sauer_rates_py(alpha_l, p_rel, 1000.0, 1.2, c_v, c_c, n0, a_nuc, p_reg)
    vol_frac = sdf_cell_vol_frac_py(chi)
    d_raw = vol_frac * ((dx * dx) / max(dt, 1e-12)) * k_cav
    d_cap = 500.0 * max(b_face_sum, 1e-6)
    d_cav = min(d_raw, d_cap)
    return (d_cav, d_cav * p_rgh_v)


def oracle_if4_sdf_prgh_poisson_pcg_cav(grid, dims, cfg, cav):
    _, dx, _, _, omega_j, beta_hb = cfg
    nx, ny, nz = dims
    n = nx * ny * nz
    omega_eff = max((1.0 + beta_hb) * omega_j, 0.1)
    eps_reg = 1.0e-12
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    active = [0.0] * n
    b_face_sum = [0.0] * n
    diag_extra = [0.0] * n
    b_cav = [0.0] * n
    total_ext = 0.0
    face_b = [[(0.0, 0.0)] * 3 for _ in range(n)]

    for idx, c in enumerate(grid):
        rho_c = rho_of(c[0])
        bc = c[3]
        act_p_c = 1.0 if sdf_is_p_active_py(c) else 0.0
        b_sum = 0.0
        ap_sum = 0.0
        for ax in range(3):
            cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
            op_m = act_p_c * sdf_face_open_bin_py(cm, cm[12 + ax])
            op_p = act_p_c * sdf_face_open_bin_py(cp, c[12 + ax])
            bm = (2.0 / (rho_c + rho_of(cm[0]))) * op_m if op_m > 0.0 else 0.0
            bp = (2.0 / (rho_c + rho_of(cp[0]))) * op_p if op_p > 0.0 else 0.0
            face_b[idx][ax] = (bm, bp)
            b_sum += bm + bp
            ap_sum += op_m + op_p
        b_face_sum[idx] = b_sum
        ac = 1.0 if (sdf_is_fluid_py(c) and ap_sum > 0.0) else 0.0
        active[idx] = ac
        if ac > 0.5:
            w = 0.5 * sponge_of(bc)
            d_ex = (w / ((1.0 - w) * omega_eff)) * (b_sum + eps_reg)
            d_cav, bcav = if_sdf_cav_poisson_terms_py(c, ac, b_sum, cfg, cav)
            diag_extra[idx] = d_ex + d_cav
            b_cav[idx] = bcav

    for idx in range(n):
        if active[idx] > 0.5:
            ext_i = diag_extra[idx]
            for ax in range(3):
                bm, bp = face_b[idx][ax]
                ix = idx // (ny * nz)
                rem = idx % (ny * nz)
                iy = rem // nz
                iz = rem % nz
                d = axes[ax]
                jm = (((ix - d[0]) % nx) * ny + ((iy - d[1]) % ny)) * nz + ((iz - d[2]) % nz)
                jp = (((ix + d[0]) % nx) * ny + ((iy + d[1]) % ny)) * nz + ((iz + d[2]) % nz)
                ext_i += bm * (1.0 - active[jm]) + bp * (1.0 - active[jp])
            total_ext += ext_i

    is_closed = total_ext <= 1e-12
    pin_idx = n
    if is_closed:
        max_b = max((b_face_sum[i] for i in range(n) if active[i] > 0.5), default=0.0)
        thresh_b = 0.5 * max_b
        for i in range(n):
            if active[i] > 0.5 and b_face_sum[i] >= thresh_b and b_face_sum[i] > 0.0:
                pin_idx = i
                break
    active_eff = [0.0 if (is_closed and i == pin_idx) else active[i] for i in range(n)]
    n_act = max(sum(active), 1.0)
    rhs_raw = [-grid[i][11] * active[i] for i in range(n)]
    rhs_mean = sum(rhs_raw) / n_act

    A = np.zeros((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                idx = (ix * ny + iy) * nz + iz
                ae = active_eff[idx]
                if ae < 0.5:
                    A[idx, idx] = 1.0
                    b[idx] = 0.0
                    continue
                A[idx, idx] = b_face_sum[idx] + eps_reg + diag_extra[idx]
                for ax, d in enumerate(axes):
                    bm, bp = face_b[idx][ax]
                    jm = (((ix - d[0]) % nx) * ny + ((iy - d[1]) % ny)) * nz + ((iz - d[2]) % nz)
                    jp = (((ix + d[0]) % nx) * ny + ((iy + d[1]) % ny)) * nz + ((iz + d[2]) % nz)
                    if active_eff[jm] > 0.5 and bm > 0.0:
                        A[idx, jm] -= bm
                    if active_eff[jp] > 0.5 and bp > 0.0:
                        A[idx, jp] -= bp
                b[idx] = ((rhs_raw[idx] - rhs_mean) if is_closed else (rhs_raw[idx] + b_cav[idx])) * ae
    p_sol = np.linalg.solve(A, b)
    rel = float(np.linalg.norm(b - A @ p_sol) / max(np.linalg.norm(b), 1.0))
    assert rel < 1e-12, f"if4_sdf_prgh_poisson_pcg_cav oracle residual {rel}"
    return [
        (c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], float(p_sol[i]) * active_eff[i], c[9], c[11], *c[12:15])
        for i, c in enumerate(grid)
    ]


def oracle_if4_sdf_prgh_mg_cav(grid, dims, cfg, cav):
    _, dx, _, _, omega_j, beta_hb = cfg
    omega_eff = max((1.0 + beta_hb) * omega_j, 0.1)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    active, bx_a, by_a, bz_a, dex_a, b0, p0 = [], [], [], [], [], [], []
    for idx, c in enumerate(grid):
        rho_c = rho_of(c[0])
        bc = c[3]
        act_p_c = 1.0 if sdf_is_p_active_py(c) else 0.0
        f_axes = []
        ap_sum = 0.0
        for ax in range(3):
            cm, cp = nbr_m[ax][idx], nbr_p[ax][idx]
            op_m = act_p_c * sdf_face_open_bin_py(cm, cm[12 + ax])
            op_p = act_p_c * sdf_face_open_bin_py(cp, c[12 + ax])
            bm = (2.0 / (rho_c + rho_of(cm[0]))) * op_m if op_m > 0.0 else 0.0
            bp = (2.0 / (rho_c + rho_of(cp[0]))) * op_p if op_p > 0.0 else 0.0
            f_axes.append((bm, bp))
            ap_sum += op_m + op_p
        bx, by, bz = f_axes
        b_sum = bx[0] + bx[1] + by[0] + by[1] + bz[0] + bz[1]
        ac = 1.0 if (sdf_is_fluid_py(c) and ap_sum > 0.0) else 0.0
        w = 0.5 * sponge_of(bc)
        d_ex = ac * (w / ((1.0 - w) * omega_eff)) * b_sum
        d_cav, bcav = if_sdf_cav_poisson_terms_py(c, ac, b_sum, cfg, cav)
        active.append(ac)
        bx_a.append(bx); by_a.append(by); bz_a.append(bz); dex_a.append(d_ex + d_cav)
        b0.append((-c[11] + bcav) * ac)
        p0.append(c[9] * ac)
    p_sol, norm0, norm1 = cut_mg_solve_periodic_5s_py(active, bx_a, by_a, bz_a, dex_a, b0, p0, dims)
    assert norm1 < 2e-3 * max(norm0, 1e-12), f"if4_sdf_prgh_mg_cav residual {norm0:.3e} -> {norm1:.3e}"
    return [
        (c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], p_sol[i] * active[i], c[9], c[11], *c[12:15])
        for i, c in enumerate(grid)
    ]


def oracle_if6_sdf_cfl_diag(grid, dims, cfg):
    dt, dx = cfg[0], cfg[1]
    dt_over_dx = dt / dx
    u_cap = 2.5 * dx / max(dt, 1e-12)
    u_clip_thr = 0.99 * u_cap
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]
    max_co = max_uw = max_ua = vel_hits = vof_hits = max_phi = 0.0
    for idx, c in enumerate(grid):
        if not sdf_is_fluid_py(c):
            continue
        vx, vy, vz = abs(c[6]), abs(c[7]), abs(c[8])
        um = max(vx, vy, vz)
        max_co = max(max_co, um * dt_over_dx)
        if c[0] >= 0.5:
            max_uw = max(max_uw, um)
        else:
            max_ua = max(max_ua, um)
        vel_hits += (1.0 if vx >= u_clip_thr else 0.0) + (1.0 if vy >= u_clip_thr else 0.0) + (1.0 if vz >= u_clip_thr else 0.0)
        for ax in range(3):
            cR = nbr_p[ax][idx]
            op = c[12 + ax]
            if not sdf_is_fluid_py(cR) or op <= 0.0:
                pf = 0.0
            else:
                pf = abs(0.5 * (c[6 + ax] + cR[6 + ax]) * dt_over_dx)
            max_phi = max(max_phi, pf)
            if pf > 2.64:
                vof_hits += 1.0
    return ((max_co, max_uw), ((max_ua, vel_hits), (vof_hits, max_phi)))


def oracle_if5_sdf_cav_vof_vel_step(grid, dims, cfg, cav):
    dt, dx, _, c_alpha, _, _ = cfg
    dp_cav, p_reg, c_v, c_c, n0, a_nuc = cav
    w_cic = clamp_py(c_alpha, 0.0, 1.0)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nbr_m = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    nbr_p = [shift3d_grid(grid, dims, d) for d in axes]

    op_axes, phi_full_axes = [], []
    max_phi = 0.0
    for ax in range(3):
        ops, phis = [], []
        for idx, cL in enumerate(grid):
            cR = nbr_p[ax][idx]
            op = cL[12 + ax]
            if not sdf_is_fluid_py(cL) or not sdf_is_fluid_py(cR) or op <= 0.0:
                ops.append(0.0)
                phis.append(0.0)
            else:
                rhoL, rhoR = rho_of(cL[0]), rho_of(cR[0])
                betaF = 2.0 / (rhoL + rhoR)
                gzF = 0.5 * (cL[2] + cR[2])
                dpBf = (cR[9] - cL[9]) - gzF * (rhoR - rhoL)
                phiRaw = 0.5 * (cL[6 + ax] + cR[6 + ax]) - (dt / dx) * betaF * dpBf
                phiFull = (dt / dx) * phiRaw
                max_phi = max(max_phi, abs(phiFull))
                ops.append(1.0)
                phis.append(phiFull)
        op_axes.append(ops)
        phi_full_axes.append(phis)

    n_sub = vof_adaptive_subcycles_py(max_phi)
    inv_n = 1.0 / float(n_sub)
    phi_axes = [[clamp_py(p * inv_n, -0.165, 0.165) for p in phis] for phis in phi_full_axes]

    op_w_axes = [shift3d_grid(op_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    op_ee_axes = [shift3d_grid(op_axes[ax], dims, d) for ax, d in enumerate(axes)]
    phi_w_axes = [shift3d_grid(phi_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    div_phi = [sum(phi_axes[ax][idx] - phi_w_axes[ax][idx] for ax in range(3)) for idx in range(len(grid))]

    a_cur = [c[0] for c in grid]
    for _ in range(n_sub):
        am1 = [shift3d_grid(a_cur, dims, (-d[0], -d[1], -d[2])) for d in axes]
        ap1 = [shift3d_grid(a_cur, dims, d) for d in axes]
        ap2 = [shift3d_grid(a_cur, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

        gsq = []
        for idx, ac in enumerate(a_cur):
            s = 0.0
            for ax in range(3):
                am_ref = lerp_py(ac, am1[ax][idx], op_w_axes[ax][idx])
                ap_ref = lerp_py(ac, ap1[ax][idx], op_axes[ax][idx])
                da = 0.5 * (ap_ref - am_ref)
                s += da * da
            gsq.append(s)
        gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

        ex_axes = []
        for ax in range(3):
            ef = []
            for idx, aL in enumerate(a_cur):
                aLL = am1[ax][idx]
                aR = ap1[ax][idx]
                aRR = ap2[ax][idx]
                aLL_ref = lerp_py(aL, aLL, op_w_axes[ax][idx])
                aRR_ref = lerp_py(aR, aRR, op_ee_axes[ax][idx])
                phiLam = phi_axes[ax][idx]
                pos = phiLam >= 0.0
                don = aL if pos else aR
                acc = aR if pos else aL
                upr = aLL_ref if pos else aRR_ref
                f_upw = phiLam * don
                c_cfl = min(abs(phiLam), 1.0)
                omc = 1.0 - c_cfl
                pc = c_cfl * omc
                d_up = don - upr
                d_dn = acc - don
                da_sq = (aR - aL) ** 2
                g3d = max(da_sq, 0.5 * (gsq[idx] + gsq_p1[ax][idx]))
                gam = min(1.0, (1.5 * da_sq) / (g3d + 1e-8))
                s_up = 1.0 if d_up >= 0.0 else -1.0
                s_ph = 1.0 if pos else -1.0
                uV = s_up * d_up
                dV = max(0.0, s_up * d_dn)
                mVl = (pc * uV * dV) / (uV + dV + 1e-6)
                chiC = min(c_cfl * dV, omc * uV)
                cuq = min(chiC, pc * (uV + 3.0 * dV) * 0.125)
                mCic = lerp_py(cuq, chiC, gam)
                a_anti = (s_ph * s_up) * lerp_py(mVl, mCic, w_cic)
                ef.append((f_upw, a_anti))
            ex_axes.append(ef)

        wx_axes = [shift3d_grid(ex_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
        r_lims = []
        for idx, (ac, c) in enumerate(zip(a_cur, grid)):
            inv_vf = 1.0 / sdf_cell_vol_frac_py(c[5])
            div_upw = p_in = p_out = 0.0
            for ax in range(3):
                ue, ae = ex_axes[ax][idx]
                uw, aw = wx_axes[ax][idx]
                div_upw += ue - uw
                p_in += max(-ae, 0.0) + max(aw, 0.0)
                p_out += max(ae, 0.0) + max(-aw, 0.0)
            div_upw = (div_upw - ac * div_phi[idx]) * inv_vf
            p_in *= inv_vf
            p_out *= inv_vf
            a_low = ac - div_upw
            rP = min(1.0, max(0.0, 1.0 - a_low) / (p_in + 1e-12))
            rM = min(1.0, max(0.0, a_low) / (p_out + 1e-12))
            r_lims.append((rP, rM))

        r_p1 = [shift3d_grid(r_lims, dims, d) for d in axes]
        ftot_axes = []
        for ax in range(3):
            ft = []
            for idx in range(len(a_cur)):
                ue, ae = ex_axes[ax][idx]
                rL = r_lims[idx]
                rR = r_p1[ax][idx]
                lim = min(rL[1], rR[0]) if ae >= 0.0 else min(rL[0], rR[1])
                ft.append(ue + ae * lim)
            ftot_axes.append(ft)
        ftot_w = [shift3d_grid(ftot_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]

        a_next = []
        for idx, (ac, c) in enumerate(zip(a_cur, grid)):
            div_flux = sum(ftot_axes[ax][idx] - ftot_w[ax][idx] for ax in range(3))
            div_adv = div_flux - ac * div_phi[idx]
            gz, bc, phi = c[2], c[3], c[4]
            if bc <= -0.5:
                a_next.append(0.0)
            elif phi > 0.0:
                a_adv = clamp_py(ac - div_adv, 0.0, 1.0)
                a_inf = 1.0 if gz < 0.0 else 0.0
                a_next.append(clamp_py(lerp_py(a_adv, a_inf, bc), 0.0, 1.0) if bc > 0.0 else a_adv)
            else:
                a_inf = 1.0 if gz < 0.0 else 0.0
                ws_nb = wa_nb = 0.0
                for ax in range(3):
                    cm1, cp1 = nbr_m[ax][idx], nbr_p[ax][idx]
                    wm = 1.0 if sdf_is_fluid_py(cm1) else 0.0
                    wp = 1.0 if sdf_is_fluid_py(cp1) else 0.0
                    ws_nb += wm + wp
                    wa_nb += wm * am1[ax][idx] + wp * ap1[ax][idx]
                a_ext = (wa_nb / max(ws_nb, 1e-5)) if ws_nb > 1e-5 else a_inf
                a_next.append(clamp_py(lerp_py(a_ext, a_inf, bc) if bc > 0.0 else a_ext, 0.0, 1.0))
        a_cur = a_next

    # Post-advection implicit Schnerr-Sauer phase change on interior active fluid cells
    a_cav = []
    for ac, c in zip(a_cur, grid):
        bc, phi = c[3], c[4]
        if bc != 0.0 or phi <= 0.0 or (c_v <= 0.0 and c_c <= 0.0):
            a_cav.append(ac)
        else:
            p_rgh_v = rho_of(c[0]) * c[2] - dp_cav
            p_rel = c[9] - p_rgh_v
            _, (lam_v, lam_c) = cav_schnerr_sauer_rates_py(ac, p_rel, 1000.0, 1.2, c_v, c_c, n0, a_nuc, p_reg)
            a_cav.append(cav_alpha_implicit_update_py(ac, lam_v, lam_c, dt))

    # Solid-shell extrapolation without re-applying sponge relaxation on active fluid cells
    am1_c = [shift3d_grid(a_cav, dims, (-d[0], -d[1], -d[2])) for d in axes]
    ap1_c = [shift3d_grid(a_cav, dims, d) for d in axes]
    a_fin = []
    for idx, (ac, c) in enumerate(zip(a_cav, grid)):
        gz, bc, phi = c[2], c[3], c[4]
        if bc <= -0.5:
            a_fin.append(0.0)
        elif phi > 0.0:
            a_fin.append(ac)
        else:
            a_inf = 1.0 if gz < 0.0 else 0.0
            ws_nb = wa_nb = 0.0
            for ax in range(3):
                cm1, cp1 = nbr_m[ax][idx], nbr_p[ax][idx]
                wm = 1.0 if sdf_is_fluid_py(cm1) else 0.0
                wp = 1.0 if sdf_is_fluid_py(cp1) else 0.0
                ws_nb += wm + wp
                wa_nb += wm * am1_c[ax][idx] + wp * ap1_c[ax][idx]
            a_ext = (wa_nb / max(ws_nb, 1e-5)) if ws_nb > 1e-5 else a_inf
            a_sp = lerp_py(a_ext, a_inf, bc) if bc > 0.0 else a_ext
            a_fin.append(clamp_py(a_sp, 0.0, 1.0))

    vel_cells = oracle_if5_sdf_vel_correct(grid, dims, cfg)
    out = []
    for c_old, c_vel, a_new in zip(grid, vel_cells, a_fin):
        a_old, nu_t, gz, bc, phi, chi = c_old[0], c_old[1], c_old[2], c_old[3], c_old[4], c_old[5]
        p_old, rhs = c_old[9], c_old[11]
        p_warm = (p_old + (rho_of(a_new) - rho_of(a_old)) * gz) if sdf_is_fluid_py(c_old) else 0.0
        out.append((a_new, nu_t, gz, bc, phi, chi, c_vel[6], c_vel[7], c_vel[8], p_warm, p_old, rhs, *c_old[12:15]))
    return out


def make_sdf_fixture_grid(seed, towing=False):
    rng = random.Random(seed)
    dims = (5, 4, 4)
    nx, ny, nz = dims
    dx = 0.05
    dt = 0.003
    u_inf = 1.95 if towing else 0.0
    cfg = (dt, dx, u_inf, 1.0 if not towing else 0.65, 0.78, 0.58)
    eps_sdf = 0.65 * dx
    cx, cy, cz, rad = 0.135, 0.095, 0.088, 0.048

    def phi_at(off):
        i, j, k = np.meshgrid(*[np.arange(m) + 0.5 for m in dims], indexing="ij")
        return np.sqrt(((i + off[0]) * dx - cx) ** 2 + ((j + off[1]) * dx - cy) ** 2 + ((k + off[2]) * dx - cz) ** 2) - rad

    opens = sdf_face_openings(phi_at, dx)
    grid = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                x = (ix + 0.5) * dx
                y = (iy + 0.5) * dx
                z = (iz + 0.5) * dx
                gz = GRAV * (z - 0.105)
                if iz == nz - 1 and towing:
                    bc = -2.0
                elif iz == 0 or (iz == nz - 1 and not towing):
                    bc = -1.0
                elif (not towing) and (ix == 0 or ix == nx - 1):
                    bc = -1.0
                elif towing and ix == 0:
                    bc = 0.35
                else:
                    bc = 0.0

                phi = math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) - rad
                chi = sdf_smoothstep_chi_py(phi, eps_sdf) * is_fluid_of(bc)
                fl = is_fluid_of(bc)
                atm = is_atm_of(bc)
                if fl > 0.5:
                    alpha = 0.995 if (iz == 1 and (ix + iy) % 2 == 0) else (0.005 if (iz == 2 and (ix + iy) % 2 == 1) else rng.uniform(0.05, 0.95))
                    nu_t = rng.uniform(5e-5, 8e-4) * (1.0 - chi)
                    scale_v = max(0.0, 1.0 - chi)
                    u = ((u_inf if towing else 0.0) + rng.uniform(-0.45, 0.55)) * scale_v
                    v = rng.uniform(-0.25, 0.25) * scale_v
                    w = rng.uniform(-0.30, 0.30) * scale_v
                    p_rgh = rng.uniform(-35.0, 45.0) * scale_v
                    p_prev = p_rgh + rng.uniform(-5.0, 5.0) * scale_v
                    rhs = rng.uniform(-12.0, 12.0) * scale_v
                elif atm > 0.5:
                    alpha = nu_t = p_rgh = p_prev = rhs = 0.0
                    u = u_inf if towing else 0.15
                    v, w = -0.05, 0.08
                else:
                    alpha = nu_t = u = v = w = p_rgh = p_prev = rhs = 0.0
                grid.append((alpha, nu_t, gz, bc, phi, chi, u, v, w, p_rgh, p_prev, rhs, *opens[ix, iy, iz].tolist()))
    return grid, dims, cfg


# =============================================================================
# Build 4x3x4 = 48-Cell Non-Trivial 3D Test Fixtures (Closed Tank + Towing Tank)
# =============================================================================

def make_fixture_grid(seed, towing=False):
    rng = random.Random(seed)
    dims = (4, 3, 4)
    nx, ny, nz = dims
    dx = 0.05
    dt = 0.003
    u_inf = 1.65 if towing else 0.0
    cfg = (dt, dx, u_inf, 1.2, 0.78, 0.58)

    grid = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                z = (iz + 0.5) * dx
                gz = GRAV * (z - 0.10)
                # Assign rich boundary codes covering all regimes
                if iz == nz - 1 and towing:
                    bc = -2.0  # top open atmosphere (tested on Test #2!)
                elif iz == 0 or (iz == nz - 1 and not towing):
                    bc = -1.0  # tank floor (& closed roof on Test #1 for exact mass-conservation oracle!)
                elif (not towing) and (ix == 0 or ix == nx - 1):
                    bc = -1.0  # closed tank end walls -> guarantees exact mass conservation!
                elif ix == 2 and iy == 1 and iz == 1:
                    bc = -1.25  # immersed 3D craft / obstacle cell!
                elif towing and ix == 0:
                    bc = 0.35   # towing tank wave-sponge cell!
                else:
                    bc = 0.0    # interior two-phase fluid cell

                fl = is_fluid_of(bc)
                atm = is_atm_of(bc)
                if fl > 0.5:
                    if iz == 1 and (ix + iy) % 2 == 0:
                        alpha = 0.9995
                    elif iz == 2 and (ix + iy) % 2 == 1:
                        alpha = 0.0005
                    elif iz == 1:
                        alpha = rng.uniform(0.65, 0.98)
                    else:
                        alpha = rng.uniform(0.02, 0.55)
                    nu_t = rng.uniform(5e-5, 8e-4)
                    u = (u_inf if towing else 0.0) + rng.uniform(-0.45, 0.55)
                    v = rng.uniform(-0.25, 0.25)
                    w = rng.uniform(-0.30, 0.30)
                    p_rgh = rng.uniform(-35.0, 45.0)
                    p_prev = p_rgh + rng.uniform(-5.0, 5.0)
                    rhs = rng.uniform(-12.0, 12.0)
                elif atm > 0.5:
                    alpha = 0.0
                    nu_t = 0.0
                    u = u_inf if towing else 0.15
                    v = -0.05
                    w = 0.08
                    p_rgh = 0.0
                    p_prev = 0.0
                    rhs = 0.0
                else:
                    alpha = 0.0
                    nu_t = 0.0
                    u = 0.0; v = 0.0; w = 0.0
                    p_rgh = 0.0; p_prev = 0.0; rhs = 0.0

                grid.append((alpha, nu_t, gz, bc, u, v, w, p_rgh, p_prev, rhs))
    return grid, dims, cfg


def generate_problems():
    os.makedirs(IF_DIR, exist_ok=True)
    # Test #1: Closed tank with pure 3D Isotropic CICSAM (c_alpha = 1.0) projected onto divergence-free manifold
    f1_raw, f1_dims, f1_cfg = make_fixture_grid(101, towing=False)
    f1_cfg = (0.025, f1_cfg[1], f1_cfg[2], 1.0, f1_cfg[4], f1_cfg[5])
    f1_rhs = oracle_if3_prgh_rhs_init(f1_raw, f1_dims, f1_cfg)
    f1_grid = f1_rhs
    for _ in range(100):
        f1_grid = oracle_if4_prgh_poisson(f1_grid, f1_dims, f1_cfg)

    # Test #2: Towing tank with pure Van Leer / CICSAM blend (c_alpha = 0.65, active CFL) so all 3 branches + Zalesak limiters are tested!
    f2_grid, f2_dims, f2_cfg = make_fixture_grid(202, towing=True)
    f2_cfg = (0.015, f2_cfg[1], f2_cfg[2], 0.65, f2_cfg[4], f2_cfg[5])

    # Dedicated `if5` fixtures so normal projection cases stay strictly unclamped
    # while a 3rd explicit fixture intentionally triggers both `+u_cap` and `-u_cap` (`2.5 * dx / dt`)!
    f2_if5_cfg = (0.005, f2_cfg[1], f2_cfg[2], 0.65, f2_cfg[4], f2_cfg[5])  # u_cap = 25.0 m/s
    f_clamp_grid = list(f2_grid)
    interior_fl_idxs = [i for i, c in enumerate(f_clamp_grid) if c[3] == 0.0]
    assert len(interior_fl_idxs) >= 2
    for idx_sp, spike_vel in [(interior_fl_idxs[0], (80.0, -80.0, 80.0)), (interior_fl_idxs[-1], (-90.0, 90.0, -90.0))]:
        a, nu_t, gz, bc, _, _, _, pr, pp, rh = f_clamp_grid[idx_sp]
        f_clamp_grid[idx_sp] = (a, nu_t, gz, bc, spike_vel[0], spike_vel[1], spike_vel[2], pr, pp, rh)

    for tag_if5, g_if5, d_if5, c_if5, expect_hits in [
        ("f1_unclamped", f1_grid, f1_dims, f1_cfg, False),
        ("f2_unclamped", f2_grid, f2_dims, f2_if5_cfg, False),
        ("f3_clamp_guard", f_clamp_grid, f2_dims, f2_if5_cfg, True),
    ]:
        u_cap_chk = 2.5 * c_if5[1] / max(c_if5[0], 1e-12)
        out_chk = oracle_if5_vel_correct(g_if5, d_if5, c_if5)
        pos_hits = sum(1 for c in out_chk if c[3] > -0.5 for ax in range(3) if c[4 + ax] >= 0.999 * u_cap_chk)
        neg_hits = sum(1 for c in out_chk if c[3] > -0.5 for ax in range(3) if c[4 + ax] <= -0.999 * u_cap_chk)
        if expect_hits:
            assert pos_hits > 0 and neg_hits > 0, f"{tag_if5} expected both +/-u_cap hits, got ({pos_hits}, {neg_hits})"
        else:
            assert pos_hits == 0 and neg_hits == 0, f"{tag_if5} unexpectedly hit u_cap={u_cap_chk}: ({pos_hits}, {neg_hits})"

    if5_grids = [
        (f1_grid, f1_dims, f1_cfg),
        (f2_grid, f2_dims, f2_if5_cfg),
        (f_clamp_grid, f2_dims, f2_if5_cfg),
    ]

    # Open-atmosphere + wave-sponge elliptic fixture for `if4_prgh_poisson_pcg`
    f3_grid, f3_dims, f3_cfg = make_fixture_grid(303, towing=True)
    f3_cfg = (0.012, f3_cfg[1], 0.0, 1.0, f3_cfg[4], f3_cfg[5])
    f3_grid = oracle_if3_prgh_rhs_init(f3_grid, f3_dims, f3_cfg)

    # Sanity check: converged Jacobi (`if4_prgh_poisson`) MUST match `if4_prgh_poisson_pcg` on ALL cells
    # (interior AND active sponge cells `bc = 0.35`)!
    f2_jac = f2_grid
    for _ in range(1500):
        f2_jac = oracle_if4_prgh_poisson(f2_jac, f2_dims, f2_cfg)
    f2_pcg = oracle_if4_prgh_poisson_pcg(f2_grid, f2_dims, f2_cfg)
    p_jac_max = max(abs(c[7]) for c in f2_pcg)
    sp_diff = max(abs(a[7] - b[7]) for a, b in zip(f2_jac, f2_pcg)) / max(p_jac_max, 1.0)
    assert sp_diff < 1e-8, f"if4 sponge Jacobi-vs-PCG fixed-point mismatch: {sp_diff:.3e}"

    # Sanity check: closed-tank Test #1 MUST conserve water mass sum(alpha) to machine precision across Pass 1 + Pass 2!
    f1_lim = oracle_if1a_cicsam_limiters(f1_grid, f1_dims, f1_cfg)
    f1_vof = oracle_if1b_cicsam_advance(f1_lim, f1_dims, f1_cfg)
    f2_lim = oracle_if1a_cicsam_limiters(f2_grid, f2_dims, f2_cfg)
    m_before = sum(c[0] for c in f1_grid)
    m_after  = sum(c[0] for c in f1_vof)
    assert abs(m_after - m_before) < 1e-13, f"Mass conservation bug: {m_before} -> {m_after}"
    assert all(0.0 <= c[0] <= 1.0 for c in f1_vof), "VOF boundedness [0,1] violated"

    def make_tc(fn, is_diag=False, grids=None, with_mg_shapes=False):
        src = grids if grids is not None else [(f1_grid, f1_dims, f1_cfg), (f2_grid, f2_dims, f2_cfg)]
        tcs = []
        for g, d, c in src:
            res = fn(g, d, c)
            extra = cut_mg_coarse_shapes_j(d) if with_mg_shapes else []
            j_in = [[j_cell(cell) for cell in g], j_dims(d), j_cfg(c), *extra]
            j_out = j_diag6(res) if is_diag else [j_cell(cell) for cell in res]
            tcs.append({"in": j_in, "out": j_out})
        return tcs

    problems = [
        {
            "id": "if1a_cicsam_limiters",
            "title": "3D CICSAM + Isotropic Weller + Zalesak MULES Pass 1: Limiters (alphaEqn.H)",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Evaluates Rhie-Chow balanced-force face fluxes, 3D CICSAM / Van Leer / isotropic-normal Weller anti-diffusive fluxes, and exact Zalesak MULES cell allowances (R+, R-) stored zero-overhead in (p_prev, rhs).",
            "tests": make_tc(oracle_if1a_cicsam_limiters),
        },
        {
            "id": "if1b_cicsam_advance",
            "title": "3D CICSAM + Isotropic Weller + Zalesak MULES Pass 2: Advance (alphaEqn.H)",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Applies symmetric Zalesak face limiters min(R-_donor, R+_acceptor), updates strictly bounded & conservative Volume-of-Fluid alpha in [0,1], and applies wave-sponge relaxation.",
            "tests": make_tc(oracle_if1b_cicsam_advance, grids=[(f1_lim, f1_dims, f1_cfg), (f2_lim, f2_dims, f2_cfg)]),
        },
        {
            "id": "if2_mom_sa_predict",
            "title": "3D Two-Phase Mixture Momentum + Free-Surface-Damped Spalart-Allmaras Predictor (UEqn.H)",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Updates 3D Spalart-Allmaras eddy viscosity with Egorov free-surface damping and predicts (u*, v*, w*) across an 833:1 water-air density & viscosity jump.",
            "tests": make_tc(oracle_if2_mom_sa_predict),
        },
        {
            "id": "if2_mom_les_predict",
            "title": "3D Two-Phase Favre TVD-LW Momentum + Interface-Damped Vreman LES Predictor (UEqn.H + Vreman SGS)",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Evaluates Vreman (2004) algebraic subgrid eddy viscosity with sharp free-surface interface damping and advances (u*, v*, w*) via 2nd-order Favre mass-weighted, 3D-Courant-stabilized Van Leer TVD-LW convection and Patankar harmonic dynamic viscosity.",
            "tests": make_tc(oracle_if2_mom_les_predict),
        },
        {
            "id": "if2_mom_les_visc",
            "title": "3D Viscous + Free-Surface-Damped Vreman SGS + Spalding Wall-Shear Predictor (Consistent PLIC)",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Viscous and Vreman SGS momentum predictor without non-conservative velocity advection, paired with start-of-step consistent PLIC mass-momentum transport in if1_plic_advect.",
            "tests": make_tc(oracle_if2_mom_les_visc),
        },
        {
            "id": "if2_mom_sa_visc",
            "title": "3D Viscous + Free-Surface-Damped SA + Spalding Wall-Shear Predictor (Consistent PLIC)",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Viscous and SA momentum predictor without non-conservative velocity advection, paired with start-of-step consistent PLIC mass-momentum transport in if1_plic_advect.",
            "tests": make_tc(oracle_if2_mom_sa_visc),
        },
        {
            "id": "if3_prgh_rhs_init",
            "title": "3D Balanced-Force Buoyancy + Velocity Divergence Poisson RHS Assembly (pEqn.H)",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Forms the variable-density p_rgh elliptic RHS from predicted face velocities + balanced-force ghf*snGrad(rho) buoyancy and initializes Heavy-Ball pressure history.",
            "tests": make_tc(oracle_if3_prgh_rhs_init),
        },
        {
            "id": "if4_prgh_poisson",
            "title": "3D Variable-Density (833:1) Heavy-Ball Elliptic p_rgh Pressure-Poisson Sweep",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Executes one translation-invariant Heavy-Ball accelerated variable-density div((1/rho_f) grad p_rgh) = rhs elliptic sweep.",
            "tol": 5e-6,
            "g3_budget": "F32 833:1 air-water density-weighted Jacobi Poisson division (~1.6e-6 rel vs 64-bit C99 oracle)",
            "tests": make_tc(oracle_if4_prgh_poisson),
        },
        {
            "id": "if4_prgh_poisson_pcg",
            "title": "3D Variable-Density (833:1) MG-Preconditioned Solver.pcg p_rgh Pressure Projection",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Solves the strictly SPD variable-density p_rgh elliptic system (with exact fixed-point sponge penalty and automatic closed-tank reference pinning) to V1 residual <= 1e-6 via 4-level Exact-Galerkin geometric multigrid V-cycle preconditioned Solver.pcg.",
            "tol": 2e-4,
            "g3_budget": "F32 833:1 air-water MG-PCG iterative solve to 5e-7 relative residual vs 64-bit direct LU oracle across closed-tank, sponge, and open-atmosphere domains (kappa * 5e-7 solution error)",
            "tests": make_tc(oracle_if4_prgh_poisson_pcg, grids=[(f1_rhs, f1_dims, f1_cfg), (f2_grid, f2_dims, f2_cfg), (f3_grid, f3_dims, f3_cfg)]),
        },
        {
            "id": "if4_prgh_mg",
            "title": "3D Variable-Density (833:1) Sync-Free 5-Level Exact-Galerkin Multigrid p_rgh Projection",
            "effect": "( StateGrid Dims Cfg S1 S2 S3 S4 -- StateGrid )",
            "description": "Executes 3 right-sized 5-level Exact-Galerkin V(1, 2) multigrid cycles (with L4 symmetric RB-SOR) for variable-density p_rgh pressure projection with zero host reductions and zero GPU command-buffer waits.",
            "tol": 5e-5,
            "g3_budget": "F32 833:1 air-water 3-V-cycle 5-level MG (66 sweeps) rounding accumulation vs 64-bit Python oracle (~1e-5 rel)",
            "tests": make_tc(oracle_if4_prgh_mg, grids=[(f1_rhs, f1_dims, f1_cfg), (f2_grid, f2_dims, f2_cfg), (f3_grid, f3_dims, f3_cfg)], with_mg_shapes=True),
        },
        {
            "id": "if5_vel_correct",
            "title": "3D Balanced-Force Two-Phase Velocity Reconstruction & Boundary Projection",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Projects predicted (u*, v*, w*) onto a divergence-free two-phase velocity field using face-weighted (1/rho_f)*(grad p_rgh - gz_f grad rho) with a CFL-derived +/-0.5*dx/dt safety guard (2 unclamped projection fixtures + 1 explicit guard-trip fixture).",
            "tests": make_tc(oracle_if5_vel_correct, grids=if5_grids),
        },
        {
            "id": "if6_two_phase_forces",
            "title": "3D Two-Phase Conservation & VOF-Mixture Craft Force Diagnostics (postProcessing/forces)",
            "effect": "( StateGrid Dims Cfg -- Diag6 )",
            "description": "Reduces total water volume, two-phase mixture kinetic energy & momentum, and 3D craft pressure + mixture-viscous forces (Fx, Fz).",
            "tests": make_tc(oracle_if6_two_phase_forces, is_diag=True),
        },
        {
            "id": "if5_vof_vel_step",
            "title": "3D Consistent Coupled 2-Subcycle Frozen-Flux CICSAM/MULES VOF + Matched Velocity Projection",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Computes the solenoidal projected face Courant flux ONCE from post-Poisson (alpha^n, u*, p_rgh^n), runs 2 Zalesak-MULES + 3D CICSAM subcycles on alpha with that frozen flux, corrects velocity using alpha^n with CFL-derived +/-0.5*dx/dt guard, and shifts p_rgh continuously by (rho(alpha^{n+1}) - rho(alpha^n))*gz for exact z_ref shift invariance.",
            "tol": 5e-6,
            "g3_budget": "F32 hydrostatic warm-start shift p_old + (rho(a_new) - rho(a_old)) * gz amplifies 1-ULP F32 alpha quantization by ~245 Pa (~1.6e-6 rel vs 64-bit C99 oracle)",
            "tests": make_tc(oracle_if5_vof_vel_step, grids=if5_grids),
        },
        {
            "id": "if1_plic_advect",
            "title": "3D Start-of-Step Geometric VOF (MYC-PLIC + Weymouth-Yue) + Consistent Mass-Momentum Transport",
            "effect": "( StateGrid Dims Cfg -- StateGrid )",
            "description": "Reconstructs solenoidal Rhie-Chow face Courant fluxes from projected state (alpha^n, u^n, p_rgh^n), runs 2 Strang-symmetric (XYZ/ZYX) dilatation-cancelled MYC-PLIC sweeps advecting both alpha and velocity with exact geometric mass flux m_f = rho_a*phi_f + drho*F_PLIC, and shifts p_rgh continuously.",
            "tol": 2e-5,
            "g3_budget": "F32 3D PLIC slab plane inversion + Rhie-Chow face flux + 833:1 hydrostatic warm-start shift p_old + (rho(a_new) - rho(a_old)) * gz amplifies F32 alpha rounding",
            "tests": make_tc(oracle_if1_plic_advect, grids=if5_grids),
        },
    ]

    # =========================================================================
    # SDF Cut-Cell + Shared Spalding Wall-Modelled interFoam Milestones (`if0_sdf`..`if6_sdf`)
    # =========================================================================
    s1_raw, s1_dims, s1_cfg = make_sdf_fixture_grid(303, towing=False)
    s1_cfg = (0.020, s1_cfg[1], s1_cfg[2], 1.0, s1_cfg[4], s1_cfg[5])
    s1_grid = oracle_if3_sdf_prgh_rhs_init(s1_raw, s1_dims, s1_cfg)
    for _ in range(40):
        s1_grid = oracle_if4_sdf_prgh_poisson(s1_grid, s1_dims, s1_cfg)

    s2_grid, s2_dims, s2_cfg = make_sdf_fixture_grid(404, towing=True)
    s2_cfg = (0.012, s2_cfg[1], s2_cfg[2], 0.65, s2_cfg[4], s2_cfg[5])

    # SDF MG-PCG fixtures: closed tank (s1_rhs), wave-sponge towing tank (s2_rhs), and open-atmosphere + isolated zero-open cut-cell (s3_rhs)
    s1_rhs = oracle_if3_sdf_prgh_rhs_init(s1_raw, s1_dims, s1_cfg)
    s1_act_rhs = [c[11] for c in s1_rhs if sdf_is_fluid_py(c)]
    s1_rhs_mean = sum(s1_act_rhs) / max(len(s1_act_rhs), 1)
    s1_mg_rhs = [
        (*c[:11], (c[11] - s1_rhs_mean) if sdf_is_fluid_py(c) else 0.0, *c[12:15])
        for c in s1_rhs
    ]
    s2_rhs = oracle_if3_sdf_prgh_rhs_init(s2_grid, s2_dims, s2_cfg)
    s3_raw, s3_dims, s3_cfg = make_sdf_fixture_grid(606, towing=True)
    s3_cfg = (0.012, s3_cfg[1], 0.0, 1.0, s3_cfg[4], s3_cfg[5])
    # Seal all 6 faces of one interior fluid cell to test isolated zero-open cut-cell exclusion
    s3_mod = [list(c) for c in s3_raw]
    iso_ix, iso_iy, iso_iz = 2, 2, 1
    snx, sny, snz = s3_dims
    iso_idx = (iso_ix * sny + iso_iy) * snz + iso_iz
    s3_mod[iso_idx][12:15] = [0.0, 0.0, 0.0]
    s3_mod[((iso_ix - 1) * sny + iso_iy) * snz + iso_iz][12] = 0.0
    s3_mod[(iso_ix * sny + (iso_iy - 1)) * snz + iso_iz][13] = 0.0
    s3_mod[(iso_ix * sny + iso_iy) * snz + (iso_iz - 1)][14] = 0.0
    s3_rhs = oracle_if3_sdf_prgh_rhs_init([tuple(c) for c in s3_mod], s3_dims, s3_cfg)

    # Sanity check: converged SDF Jacobi (`if4_sdf_prgh_poisson`, 1e-9 denom reg) matches `if4_sdf_prgh_poisson_pcg` (1e-12 epsReg) on ALL cells!
    s2_jac = s2_rhs
    for _ in range(2500):
        s2_jac = oracle_if4_sdf_prgh_poisson(s2_jac, s2_dims, s2_cfg)
    s2_pcg = oracle_if4_sdf_prgh_poisson_pcg(s2_rhs, s2_dims, s2_cfg)
    sp_sdf_diff = max(abs(a[9] - b[9]) for a, b in zip(s2_jac, s2_pcg)) / max(max(abs(c[9]) for c in s2_pcg), 1.0)
    assert sp_sdf_diff < 2e-6, f"if4_sdf sponge Jacobi-vs-PCG fixed-point mismatch: {sp_sdf_diff:.3e}"

    s1_lim = oracle_if1a_sdf_cicsam_limiters(s1_grid, s1_dims, s1_cfg)
    s2_lim = oracle_if1a_sdf_cicsam_limiters(s2_grid, s2_dims, s2_cfg)

    bk, foils4, pose = make_test_brick_and_craft()
    g0_dims = (5, 4, 4)
    g0_origin = (-0.28, -0.22, -0.26)
    g0_dx = 0.11
    g0_eps = 0.65 * g0_dx
    g0_in, _, _ = make_sdf_fixture_grid(505, towing=True)
    g0_brick_out = oracle_if0_sdf_two_level_geom(g0_in, bk, pose, g0_dims, g0_origin, g0_dx, g0_eps)
    g0_craft_out = oracle_if0_sdf_two_level_craft_geom(g0_in, bk, pose, foils4, g0_dims, g0_origin, g0_dx, g0_eps)
    j_origin = jpair(float(g0_origin[0]), jpair(float(g0_origin[1]), float(g0_origin[2])))

    def make_sdf_tc(fn, is_diag=False, grids=None, with_mg_shapes=False):
        src = grids if grids is not None else [(s1_grid, s1_dims, s1_cfg), (s2_grid, s2_dims, s2_cfg)]
        tcs = []
        for g, d, c in src:
            res = fn(g, d, c)
            extra = cut_mg_coarse_shapes_j(d) if with_mg_shapes else []
            j_in = [[j_sdf_cell(cell) for cell in g], j_dims(d), j_cfg(c), *extra]
            j_out = j_diag6(res) if is_diag else [j_sdf_cell(cell) for cell in res]
            tcs.append({"in": j_in, "out": j_out})
        return tcs

    problems.extend([
        {
            "id": "if0_sdf_two_level_geom",
            "title": "Two-Level Sparse-Fine + Coarse SDFBrick Cut-Cell Sampler (phi, chi)",
            "effect": "( SdfGrid Pool Slots Coarse BrickDims BrickGeom Pose Dims Origin Dx Eps -- SdfGrid )",
            "description": "Samples a format-v2 two-level SDFBrick directly into IfSdfCell (phi, chi) in 1 GPU dispatch.",
            "tests": [{
                "in": [
                    [j_sdf_cell(c) for c in g0_in],
                    [float(x) for x in bk["pool_f32"]],
                    [jint(int(x)) for x in bk["slots"]],
                    [float(x) for x in bk["coarse_f32"]],
                    pack_two_level_dims(bk),
                    pack_two_level_geom(bk),
                    pack_pose(*pose),
                    j_dims(g0_dims),
                    j_origin,
                    float(g0_dx),
                    float(g0_eps),
                ],
                "out": [j_sdf_cell(c) for c in g0_brick_out],
            }],
        },
        {
            "id": "if0_sdf_two_level_craft_geom",
            "title": "Hybrid Two-Level SDFBrick Hull + 4 Analytic H105 Foils Cut-Cell Sampler",
            "effect": "( SdfGrid Pool Slots Coarse BrickDims BrickGeom Pose Foils4 Dims Origin Dx Eps -- SdfGrid )",
            "description": "Samples a hybrid two-level SDFBrick hull + up to 4 analytic H105 foils/struts into IfSdfCell (phi, chi).",
            "tests": [{
                "in": [
                    [j_sdf_cell(c) for c in g0_in],
                    [float(x) for x in bk["pool_f32"]],
                    [jint(int(x)) for x in bk["slots"]],
                    [float(x) for x in bk["coarse_f32"]],
                    pack_two_level_dims(bk),
                    pack_two_level_geom(bk),
                    pack_pose(*pose),
                    [pack_foil3d(f) for f in foils4],
                    j_dims(g0_dims),
                    j_origin,
                    float(g0_dx),
                    float(g0_eps),
                ],
                "out": [j_sdf_cell(c) for c in g0_craft_out],
            }],
        },
        {
            "id": "if1a_sdf_cicsam_limiters",
            "title": "SDF Cut-Cell 3D CICSAM + Zalesak MULES Pass 1 Limiters",
            "effect": "( SdfGrid Dims Cfg -- SdfGrid )",
            "description": "Cut-cell aperture CICSAM / Rhie-Chow fluxes and Zalesak MULES allowances (R+, R-).",
            "tests": make_sdf_tc(oracle_if1a_sdf_cicsam_limiters),
        },
        {
            "id": "if1b_sdf_cicsam_advance",
            "title": "SDF Cut-Cell 3D CICSAM + Zalesak MULES Pass 2 Advance",
            "effect": "( SdfGrid Dims Cfg -- SdfGrid )",
            "description": "Cut-cell flux-limited VOF integration with smooth wet-neighbor solid-core extrapolation.",
            "tests": make_sdf_tc(oracle_if1b_sdf_cicsam_advance, grids=[(s1_lim, s1_dims, s1_cfg), (s2_lim, s2_dims, s2_cfg)]),
        },
        {
            "id": "if2_sdf_mom_sa_predict",
            "title": "SDF Cut-Cell Two-Phase Momentum + Shared Spalding Wall-Modelled SA Predictor",
            "effect": "( SdfGrid Dims Cfg -- SdfGrid )",
            "description": "Cut-cell SA momentum predictor with implicit Spalding wall shear sink and Spalding wall eddy viscosity floor.",
            "tests": make_sdf_tc(oracle_if2_sdf_mom_sa_predict),
        },
        {
            "id": "if2_sdf_mom_les_predict",
            "title": "SDF Cut-Cell Two-Phase Favre TVD-LW Momentum + Spalding Wall-Modelled Vreman LES Predictor",
            "effect": "( SdfGrid Dims Cfg -- SdfGrid )",
            "description": "Cut-cell 2nd-order Favre TVD-LW Vreman LES predictor with implicit Spalding wall shear sink and WMLES wall viscosity.",
            "tests": make_sdf_tc(oracle_if2_sdf_mom_les_predict),
        },
        {
            "id": "if2_sdf_mom_sst_predict",
            "title": "SDF Cut-Cell Two-Phase Momentum + Menter (2003) k-omega SST Predictor",
            "effect": "( SdfGrid KwBuf Dims Cfg -- (SdfGrid, KwBuf) )",
            "description": "Cut-cell Menter (2003) k-omega SST predictor with automatic wall-function blending, Larsen-Fuhrman (2018) irrotational wave-stability limiter, and Egorov (2004) free-surface damping.",
            "tol": 5e-5,
            "g3_budget": "F32 k-omega SST stiff omega_vis = 6*nu/(beta1*y^2) & Patankar reciprocal division across wall-adjacent and free-surface cells (~1e-5 rel vs 64-bit Python oracle)",
            "tests": [
                {
                    "in": [
                        [j_sdf_cell(cell) for cell in g],
                        [jpair(float(k), float(w)) for k, w in kw_g],
                        j_dims(d),
                        j_cfg(c),
                    ],
                    "out": jpair(
                        [j_sdf_cell(cell) for cell in og],
                        [jpair(float(k), float(w)) for k, w in okw],
                    ),
                }
                for (g, d, c), kw_g in [
                    ((s1_grid, s1_dims, s1_cfg), [(0.0, 0.0)] * len(s1_grid)),
                    (
                        (s2_grid, s2_dims, s2_cfg),
                        [(0.005 + 0.002 * ((i * 7) % 5), 25.0 + 15.0 * ((i * 3) % 7)) for i in range(len(s2_grid))],
                    ),
                ]
                for og, okw in [oracle_if2_sdf_mom_sst_predict(g, kw_g, d, c)]
            ],
        },
        {
            "id": "if3_sdf_prgh_rhs_init",
            "title": "SDF Cut-Cell Balanced-Force Buoyancy + Divergence Poisson RHS Assembly",
            "effect": "( SdfGrid Dims Cfg -- SdfGrid )",
            "description": "Cut-cell aperture variable-density p_rgh divergence RHS and Heavy-Ball history init.",
            "tol": 5e-6,
            "g3_budget": "F32 pressure p_rgh (~30 Pa) * (1 - chi) 1-ULP quantization (~9e-8 rel vs 64-bit C99 oracle)",
            "tests": make_sdf_tc(oracle_if3_sdf_prgh_rhs_init),
        },
        {
            "id": "if4_sdf_prgh_poisson",
            "title": "SDF Cut-Cell Variable-Density (833:1) Heavy-Ball Elliptic p_rgh Poisson Sweep",
            "effect": "( SdfGrid Dims Cfg -- SdfGrid )",
            "description": "Cut-cell aperture variable-density Heavy-Ball elliptic p_rgh pressure-Poisson sweep.",
            "tol": 5e-6,
            "g3_budget": "F32 833:1 cut-cell density-weighted Jacobi Poisson division (~2e-6 rel vs 64-bit C99 oracle)",
            "tests": make_sdf_tc(oracle_if4_sdf_prgh_poisson),
        },
        {
            "id": "if4_sdf_prgh_poisson_pcg",
            "title": "SDF Cut-Cell Variable-Density (833:1) MG-Preconditioned Solver.pcg p_rgh Pressure Projection",
            "effect": "( SdfGrid Dims Cfg -- SdfGrid )",
            "description": "Solves the strictly SPD cut-cell variable-density p_rgh elliptic system (with exact fixed-point sponge penalty, zero-open cell exclusion, and automatic closed-tank reference pinning) to V1 residual <= 1e-6 via 4-level Exact-Galerkin geometric multigrid V-cycle preconditioned Solver.pcg.",
            "tol": 2e-4,
            "g3_budget": "F32 833:1 cut-cell air-water MG-PCG iterative solve to 5e-7 relative residual vs 64-bit direct LU oracle across closed-tank, sponge, and open-atmosphere/isolated-cell domains (kappa * 5e-7 solution error)",
            "tests": make_sdf_tc(oracle_if4_sdf_prgh_poisson_pcg, grids=[(s1_rhs, s1_dims, s1_cfg), (s2_rhs, s2_dims, s2_cfg), (s3_rhs, s3_dims, s3_cfg)]),
        },
        {
            "id": "if4_sdf_prgh_mg",
            "title": "SDF Cut-Cell Variable-Density (833:1) Sync-Free 5-Level Exact-Galerkin Multigrid p_rgh Projection",
            "effect": "( SdfGrid Dims Cfg S1 S2 S3 S4 -- SdfGrid )",
            "description": "Executes 3 right-sized 5-level Exact-Galerkin V(1, 2) multigrid cycles (with L4 symmetric RB-SOR) for SDF cut-cell variable-density p_rgh pressure projection with zero host reductions and zero GPU command-buffer waits.",
            "tol": 5e-5,
            "g3_budget": "F32 833:1 cut-cell air-water 3-V-cycle 5-level MG (66 sweeps) rounding accumulation vs 64-bit Python oracle (~1e-5 rel)",
            "tests": make_sdf_tc(oracle_if4_sdf_prgh_mg, grids=[(s1_mg_rhs, s1_dims, s1_cfg), (s2_rhs, s2_dims, s2_cfg), (s3_rhs, s3_dims, s3_cfg)], with_mg_shapes=True),
        },
        {
            "id": "if5_sdf_vel_correct",
            "title": "SDF Cut-Cell Balanced-Force Two-Phase Velocity Reconstruction & Brinkman Projection",
            "effect": "( SdfGrid Dims Cfg -- SdfGrid )",
            "description": "Cut-cell balanced-force velocity correction with CFL-derived +/-0.5*dx/dt guard.",
            "tests": make_sdf_tc(oracle_if5_sdf_vel_correct),
        },
        {
            "id": "if5_sdf_vof_vel_step",
            "title": "SDF Cut-Cell Coupled Frozen-Flux 2-Subcycle CICSAM/MULES VOF + Matched Velocity Projection",
            "effect": "( SdfGrid Dims Cfg -- SdfGrid )",
            "description": "Freezes solenoidal projected face Courant flux ONCE with linear cut-cell aperture, advances 2 volFrac-scaled Zalesak-MULES/CICSAM subcycles, corrects velocity using alpha^n with CFL guard, and shifts p_rgh continuously.",
            "tol": 5e-6,
            "g3_budget": "F32 hydrostatic warm-start shift p_old + (rho(a_new) - rho(a_old)) * gz amplifies 1-ULP F32 alpha quantization (~1.6e-6 rel vs 64-bit C99 oracle)",
            "tests": make_sdf_tc(oracle_if5_sdf_vof_vel_step),
        },
        {
            "id": "if5_sdf_plic_vof_vel_step",
            "title": "SDF Cut-Cell Coupled Geometric VOF (MYC-PLIC + Weymouth-Yue) + Matched Velocity Projection",
            "effect": "( SdfGrid Dims Cfg -- SdfGrid )",
            "description": "Freezes solenoidal projected face Courant flux ONCE with cut-cell aperture, runs 2 Strang-symmetric (XYZ/ZYX) volFrac-scaled MYC-PLIC sweeps with solid-core extrapolation, corrects velocity using alpha^n, and shifts p_rgh continuously.",
            "tol": 1e-5,
            "g3_budget": "F32 cut-cell PLIC slab plane inversion + 833:1 hydrostatic warm-start shift amplifies F32 alpha rounding",
            "tests": make_sdf_tc(oracle_if5_sdf_plic_vof_vel_step),
        },
        {
            "id": "if6_sdf_two_phase_forces",
            "title": "SDF Cut-Cell Conservation + Divergence-Exact Pressure & Spalding Wall-Shear Forces",
            "effect": "( SdfGrid Dims Cfg -- Diag6 )",
            "description": "Pore-weighted water volume / KE / momentum + exact cut-cell pressure ds*pTot + Spalding tau_w*dA friction.",
            "tests": make_sdf_tc(oracle_if6_sdf_two_phase_forces, is_diag=True),
        },
        {
            "id": "if6_sdf_forces_moments",
            "title": "SDF Cut-Cell 6-Component Force & Moment Wrench Reducer",
            "effect": "( SdfGrid Dims Cfg Origin XRef -- Wrench8 )",
            "description": "Reduces water volume, mixture KE, 3D force (fx, fy, fz), and 3D moment (mx, my, mz) about xRef including surface-extrapolated pressure and Spalding wall shear.",
            "tests": [
                {
                    "in": [
                        [j_sdf_cell(cell) for cell in g],
                        j_dims(d),
                        j_cfg(c),
                        jpair(-0.25, jpair(-0.18, -0.20)),
                        jpair(0.05, jpair(-0.02, -0.04)),
                    ],
                    "out": j_wrench8(
                        oracle_if6_sdf_forces_moments(g, d, c, (-0.25, -0.18, -0.20), (0.05, -0.02, -0.04))
                    ),
                }
                for g, d, c in [(s1_grid, s1_dims, s1_cfg), (s2_grid, s2_dims, s2_cfg)]
            ],
        },
    ])

    # Optional Schnerr-Sauer (2001) cavitation SDF cut-cell milestones:
    # verify BOTH active vaporization/condensation coupling AND disabled (`cV = cC = 0`) exact parity!
    cav_active = (20.0, 10.0, 1.0, 1.0, 1.0e11, 5.0e-4)
    cav_off = (20.0, 10.0, 0.0, 0.0, 1.0e11, 5.0e-4)
    # Verify exact zero-cavitation parity for MG & PCG against non-cavitating oracles
    _pcg_off = oracle_if4_sdf_prgh_poisson_pcg_cav(s2_rhs, s2_dims, s2_cfg, cav_off)
    _pcg_ref = oracle_if4_sdf_prgh_poisson_pcg(s2_rhs, s2_dims, s2_cfg)
    assert max(abs(a[9] - b[9]) for a, b in zip(_pcg_off, _pcg_ref)) < 1e-13
    _mg_off = oracle_if4_sdf_prgh_mg_cav(s2_rhs, s2_dims, s2_cfg, cav_off)
    _mg_ref = oracle_if4_sdf_prgh_mg(s2_rhs, s2_dims, s2_cfg)
    assert max(abs(a[9] - b[9]) for a, b in zip(_mg_off, _mg_ref)) < 1e-13
    # Verify exact zero-cavitation parity for Reboud/wall-safe LES & SST predictors
    _les_off = oracle_if2_sdf_mom_les_cav_predict(s2_grid, s2_dims, s2_cfg, cav_off)
    _les_ref = oracle_if2_sdf_mom_les_predict(s2_grid, s2_dims, s2_cfg)
    assert max(abs(a[j] - b[j]) for a, b in zip(_les_off, _les_ref) for j in range(15)) < 1e-14
    _kw_s2 = [(0.005 + 0.002 * ((i * 7) % 5), 25.0 + 15.0 * ((i * 3) % 7)) for i in range(len(s2_grid))]
    _sst_off_g, _sst_off_kw = oracle_if2_sdf_mom_sst_cav_predict(s2_grid, _kw_s2, s2_dims, s2_cfg, cav_off)
    _sst_ref_g, _sst_ref_kw = oracle_if2_sdf_mom_sst_predict(s2_grid, _kw_s2, s2_dims, s2_cfg)
    assert max(abs(a[j] - b[j]) for a, b in zip(_sst_off_g, _sst_ref_g) for j in range(15)) < 1e-14
    assert max(abs(a[k] - b[k]) for a, b in zip(_sst_off_kw, _sst_ref_kw) for k in range(2)) < 1e-14

    def make_sdf_cav_tc(fn, cases, with_mg_shapes=False):
        tcs = []
        for g, d, c, cv in cases:
            res = fn(g, d, c, cv)
            extra = cut_mg_coarse_shapes_j(d) if with_mg_shapes else []
            j_in = [[j_sdf_cell(cell) for cell in g], j_dims(d), j_cfg(c), j_cav_cfg(cv), *extra]
            j_out = [j_sdf_cell(cell) for cell in res]
            tcs.append({"in": j_in, "out": j_out})
        return tcs

    cav_poisson_cases = [
        (s1_rhs, s1_dims, s1_cfg, cav_active),
        (s2_rhs, s2_dims, s2_cfg, cav_active),
        (s2_rhs, s2_dims, s2_cfg, cav_off),
    ]
    cav_vof_cases = [
        (s1_grid, s1_dims, s1_cfg, cav_active),
        (s2_grid, s2_dims, s2_cfg, cav_active),
        (s1_grid, s1_dims, s1_cfg, cav_off),
    ]
    problems.extend([
        {
            "id": "if2_sdf_mom_les_cav_predict",
            "title": "SDF Cut-Cell Cavitating (Reboud + Wall-Safe TVD) Vreman LES Momentum Predictor",
            "effect": "( SdfGrid Dims Cfg CavCfg -- SdfGrid )",
            "description": "Cut-cell Vreman LES momentum predictor with Reboud (1998) n=10 density-ratio eddy-viscosity damping and solid-wall upwind slope limiting under cavitation expansion; bit-identical to if2_sdf_mom_les_predict when cV = cC = 0.",
            "tests": make_sdf_cav_tc(oracle_if2_sdf_mom_les_cav_predict, cav_vof_cases),
        },
        {
            "id": "if2_sdf_mom_sst_cav_predict",
            "title": "SDF Cut-Cell Cavitating (Reboud + Wall-Safe TVD) Menter k-omega SST Predictor",
            "effect": "( SdfGrid KwBuf Dims Cfg CavCfg -- (SdfGrid, KwBuf) )",
            "description": "Cut-cell Menter (2003) k-omega SST momentum predictor with Reboud (1998) n=10 density-ratio eddy-viscosity damping and solid-wall upwind slope limiting under cavitation expansion; bit-identical to if2_sdf_mom_sst_predict when cV = cC = 0.",
            "tol": 5e-5,
            "g3_budget": "F32 k-omega SST stiff omega_vis & Reboud density-ratio damping across wall-adjacent cavitating cells",
            "tests": [
                {
                    "in": [
                        [j_sdf_cell(cell) for cell in g],
                        [jpair(float(k), float(w)) for k, w in kw_g],
                        j_dims(d),
                        j_cfg(c),
                        j_cav_cfg(cv),
                    ],
                    "out": jpair(
                        [j_sdf_cell(cell) for cell in og],
                        [jpair(float(k), float(w)) for k, w in okw],
                    ),
                }
                for (g, d, c, cv), kw_g in [
                    ((s1_grid, s1_dims, s1_cfg, cav_active), [(0.0, 0.0)] * len(s1_grid)),
                    ((s2_grid, s2_dims, s2_cfg, cav_active), _kw_s2),
                    ((s2_grid, s2_dims, s2_cfg, cav_off), _kw_s2),
                ]
                for og, okw in [oracle_if2_sdf_mom_sst_cav_predict(g, kw_g, d, c, cv)]
            ],
        },
        {
            "id": "if4_sdf_prgh_poisson_pcg_cav",
            "title": "SDF Cut-Cell Cavitating (Schnerr-Sauer) 8-Level FV MG-PCG Pressure Projection",
            "effect": "( SdfGrid Dims Cfg CavCfg -- SdfGrid )",
            "description": "Solves the strictly SPD cut-cell variable-density p_rgh elliptic system with implicit Schnerr-Sauer continuity Robin coupling dCav*(p_rgh - p_rgh_v); reduces identically to if4_sdf_prgh_poisson_pcg when cV = cC = 0.",
            "tol": 2e-4,
            "g3_budget": "F32 833:1 cut-cell cavitating MG-PCG iterative solve to 5e-7 relative residual vs 64-bit direct LU oracle",
            "tests": make_sdf_cav_tc(oracle_if4_sdf_prgh_poisson_pcg_cav, cav_poisson_cases),
        },
        {
            "id": "if4_sdf_prgh_mg_cav",
            "title": "SDF Cut-Cell Cavitating (Schnerr-Sauer) Sync-Free 5-Level Exact-Galerkin MG Projection",
            "effect": "( SdfGrid Dims Cfg CavCfg S1 S2 S3 S4 -- SdfGrid )",
            "description": "Executes 3 right-sized 5-level Exact-Galerkin V(1, 2) multigrid cycles with implicit Schnerr-Sauer Robin cavitation coupling and zero GPU-CPU waits; reduces identically to if4_sdf_prgh_mg when cV = cC = 0.",
            "tol": 5e-5,
            "g3_budget": "F32 833:1 cut-cell cavitating 3-V-cycle 5-level MG rounding accumulation vs 64-bit Python oracle",
            "tests": make_sdf_cav_tc(oracle_if4_sdf_prgh_mg_cav, cav_poisson_cases, with_mg_shapes=True),
        },
        {
            "id": "if5_sdf_cav_vof_vel_step",
            "title": "SDF Cut-Cell Cavitating Non-Solenoidal MULES VOF + Implicit Schnerr-Sauer + Velocity Projection",
            "effect": "( SdfGrid Dims Cfg CavCfg -- SdfGrid )",
            "description": "Runs 2 cut-cell non-solenoidal bounded advective MULES + 3D CICSAM subcycles, applies unconditionally [0, 1]-bounded implicit Schnerr-Sauer vaporization/condensation, extrapolates alpha into solid shell cells, corrects velocity, and shifts p_rgh continuously.",
            "tol": 2e-5,
            "g3_budget": "F32 Schnerr-Sauer cube-root bubble radius + implicit phase change + 833:1 hydrostatic warm-start shift p_old + (rho(a_new) - rho(a_old)) * gz",
            "tests": make_sdf_cav_tc(oracle_if5_sdf_cav_vof_vel_step, cav_vof_cases),
        },
        {
            "id": "if6_cfl_diag",
            "title": "On-GPU CFL & Velocity/VOF-Clipping Diagnostic Reducer",
            "effect": "( Grid Dims Cfg -- Diag6 )",
            "description": "Single-dispatch GPU reducer returning (maxCoAxis, maxUWater, maxUAir, velClipHits, vofClipHits, maxPhiFull) across active fluid cells.",
            "tests": make_tc(oracle_if6_cfl_diag, is_diag=True, grids=if5_grids),
        },
        {
            "id": "if6_sdf_cfl_diag",
            "title": "SDF Cut-Cell On-GPU CFL & Velocity/VOF-Clipping Diagnostic Reducer",
            "effect": "( SdfGrid Dims Cfg -- Diag6 )",
            "description": "Single-dispatch GPU reducer returning (maxCoAxis, maxUWater, maxUAir, velClipHits, vofClipHits, maxPhiFull) across active SDF fluid cells.",
            "tests": make_sdf_tc(oracle_if6_sdf_cfl_diag, is_diag=True),
        },
    ])

    # =========================================================================
    # Rectilinear Stretched-Grid Sharp-GCIBM SDF Milestones (`if0..if6_sdf_stretched_*`)
    # =========================================================================
    import stretched_oracles as so

    def j_vec3_s(v):
        return jpair(float(v[0]), jpair(float(v[1]), float(v[2])))

    def j_sdf_scell(sc):
        return jpair(j_sdf_cell(sc[0]), j_vec3_s(sc[1]))

    if_s_helpers = {
        "quat_to_rot_transpose": quat_to_rot_transpose,
        "sample_two_level_brick_py": sample_two_level_brick_py,
        "eval_two_level_craft_py": eval_two_level_craft_py,
        "sdf_smoothstep_chi_py": sdf_smoothstep_chi_py,
        "is_fluid_of": is_fluid_of,
        "not_solid_of": not_solid_of,
        "sponge_of": sponge_of,
        "sdf_is_fluid_py": sdf_is_fluid_py,
        "sdf_act_p_py": lambda c: 1.0 if sdf_is_p_active_py(c) else 0.0,
        "sdf_act_vof_py": lambda c: 1.0 if sdf_is_fluid_py(c) else 0.0,
        "sdf_face_open_bin_py": sdf_face_open_bin_py,
        "sdf_face_is_body_cut_py": sdf_face_is_body_cut_py,
        "if_sdf_interp_fluid8_py": if_sdf_interp_fluid8_py,
        "gcibm_ghost_vel_py": gcibm_ghost_vel_py,
        "if_sdf_spalding_from_probe_py": if_sdf_spalding_from_probe_py,
        "spalding_wall_law_py": spalding_wall_law_py,
        "if_sdf_adv_face_py": sdf_quick_tvd_face_py,
        "spalding_axis_wall_stress_py": spalding_axis_wall_stress_py,
        "cut_mg_solve_periodic_5s_py": cut_mg_solve_periodic_5s_py,
        "sdf_cell_vol_frac_py": sdf_cell_vol_frac_py,
        "cav_reboud_factor_py": cav_reboud_factor_py,
        "cav_schnerr_sauer_rates_py": cav_schnerr_sauer_rates_py,
        "cav_alpha_implicit_update_py": cav_alpha_implicit_update_py,
    }

    def _axis_centers(widths, origin):
        cs = []
        acc = origin
        for w in widths:
            cs.append(acc + 0.5 * w)
            acc += w
        return cs

    def wrap_stretched_sdf(grid, dims, wx, wy, wz, orig=(-0.28, -0.22, -0.26)):
        nx_s, ny_s, nz_s = dims
        cx = _axis_centers(wx, orig[0])
        cy = _axis_centers(wy, orig[1])
        cz = _axis_centers(wz, orig[2])
        sgrid = []
        pos_list = []
        for ix in range(nx_s):
            for iy in range(ny_s):
                for iz in range(nz_s):
                    idx = (ix * ny_s + iy) * nz_s + iz
                    c = grid[idx]
                    gz_s = 9.81 * cz[iz]
                    c_s = (c[0], c[1], gz_s, *c[3:])
                    sgrid.append((c_s, (wx[ix], wy[iy], wz[iz])))
                    pos_list.append((cx[ix], cy[iy], cz[iz]))
        return sgrid, pos_list

    wx_s = [0.080, 0.091, 0.104, 0.118, 0.132]
    wy_s = [0.075, 0.085, 0.097, 0.110]
    wz_s = [0.065, 0.074, 0.084, 0.096]

    sg0_in, sg0_pos = wrap_stretched_sdf(g0_in, g0_dims, wx_s, wy_s, wz_s, g0_origin)
    sg0_eps_scale = 0.65
    sg0_out = so.oracle_if0_sdf_stretched_two_level_geom(sg0_in, sg0_pos, bk, pose, g0_dims, sg0_eps_scale, if_s_helpers)
    sg0_craft_out = so.oracle_if0_sdf_stretched_two_level_craft_geom(sg0_in, sg0_pos, bk, pose, foils4, g0_dims, sg0_eps_scale, if_s_helpers)

    # Uniform-limit parity check: stretched craft sampler at constant dxyz == g0_dx matches uniform craft sampler
    _ug0_in, _ug0_pos = wrap_stretched_sdf(g0_in, g0_dims, [g0_dx] * g0_dims[0], [g0_dx] * g0_dims[1], [g0_dx] * g0_dims[2], g0_origin)
    _ug0_craft = so.oracle_if0_sdf_stretched_two_level_craft_geom(_ug0_in, _ug0_pos, bk, pose, foils4, g0_dims, sg0_eps_scale, if_s_helpers)
    assert max(abs(a[0][j] - b[j]) for a, b in zip(_ug0_craft, g0_craft_out) for j in (4, 5, 12, 13, 14)) < 1e-13

    ss1_raw, ss1_pos = wrap_stretched_sdf(s1_raw, s1_dims, wx_s, wy_s, wz_s)
    ss1_rhs = so.oracle_if3_sdf_stretched_prgh_rhs_init(ss1_raw, s1_dims, s1_cfg, if_s_helpers)
    ss1_act_rhs = [sc[0][11] for sc in ss1_rhs if sdf_is_fluid_py(sc[0])]
    ss1_rhs_mean = sum(ss1_act_rhs) / max(len(ss1_act_rhs), 1)
    ss1_mg_rhs = [
        ((*sc[0][:11], (sc[0][11] - ss1_rhs_mean) if sdf_is_fluid_py(sc[0]) else 0.0, *sc[0][12:15]), sc[1])
        for sc in ss1_rhs
    ]
    ss1_grid = so.oracle_if4_sdf_stretched_prgh_poisson_pcg(ss1_rhs, s1_dims, s1_cfg, if_s_helpers)

    ss2_raw, ss2_pos = wrap_stretched_sdf(s2_grid, s2_dims, wx_s, wy_s, wz_s)
    ss2_rhs = so.oracle_if3_sdf_stretched_prgh_rhs_init(ss2_raw, s2_dims, s2_cfg, if_s_helpers)
    ss2_grid = so.oracle_if4_sdf_stretched_prgh_poisson_pcg(ss2_rhs, s2_dims, s2_cfg, if_s_helpers)

    ss3_raw, _ = wrap_stretched_sdf([tuple(c) for c in s3_mod], s3_dims, wx_s, wy_s, wz_s)
    ss3_rhs = so.oracle_if3_sdf_stretched_prgh_rhs_init(ss3_raw, s3_dims, s3_cfg, if_s_helpers)

    def make_stretched_sdf_tc(fn, is_diag=False, grids=None, with_mg_shapes=False):
        src = grids if grids is not None else [(ss1_grid, s1_dims, s1_cfg), (ss2_grid, s2_dims, s2_cfg)]
        tcs = []
        for g, d, c in src:
            res = fn(g, d, c, if_s_helpers)
            extra = cut_mg_coarse_shapes_j(d) if with_mg_shapes else []
            j_in = [[j_sdf_scell(sc) for sc in g], j_dims(d), j_cfg(c), *extra]
            j_out = j_diag6(res) if is_diag else [j_sdf_scell(sc) for sc in res]
            tcs.append({"in": j_in, "out": j_out})
        return tcs

    problems.extend([
        {
            "id": "if0_sdf_stretched_two_level_geom",
            "title": "Rectilinear Stretched-Grid Two-Level SDFBrick Cut-Cell Sampler (phi, chi, open)",
            "effect": "( SdfSGrid Pos Pool Slots Coarse BrickDims BrickGeom Pose Dims EpsScale -- SdfSGrid )",
            "description": "Samples a format-v2 two-level SDFBrick directly onto rectilinear stretched cells (pos, dxyz) with anisotropic 5x5 east-face open areas and thin-wall sealing.",
            "tests": [{
                "in": [
                    [j_sdf_scell(sc) for sc in sg0_in],
                    [j_vec3_s(p) for p in sg0_pos],
                    [float(x) for x in bk["pool_f32"]],
                    [jint(int(x)) for x in bk["slots"]],
                    [float(x) for x in bk["coarse_f32"]],
                    pack_two_level_dims(bk),
                    pack_two_level_geom(bk),
                    pack_pose(*pose),
                    j_dims(g0_dims),
                    float(sg0_eps_scale),
                ],
                "out": [j_sdf_scell(sc) for sc in sg0_out],
            }],
        },
        {
            "id": "if0_sdf_stretched_two_level_craft_geom",
            "title": "Rectilinear Stretched-Grid Hybrid Two-Level SDFBrick + 4 Analytic H105 Foils Cut-Cell Sampler",
            "effect": "( SdfSGrid Pos Pool Slots Coarse BrickDims BrickGeom Pose Foils4 Dims EpsScale -- SdfSGrid )",
            "description": "Samples a hybrid format-v2 two-level SDFBrick hull + up to 4 analytic 3D H105 foils/struts onto rectilinear stretched cells (pos, dxyz) with anisotropic 5x5 east-face open areas and 5-point segment thin-foil sealing.",
            "tests": [{
                "in": [
                    [j_sdf_scell(sc) for sc in sg0_in],
                    [j_vec3_s(p) for p in sg0_pos],
                    [float(x) for x in bk["pool_f32"]],
                    [jint(int(x)) for x in bk["slots"]],
                    [float(x) for x in bk["coarse_f32"]],
                    pack_two_level_dims(bk),
                    pack_two_level_geom(bk),
                    pack_pose(*pose),
                    [pack_foil3d(f) for f in foils4],
                    j_dims(g0_dims),
                    float(sg0_eps_scale),
                ],
                "out": [j_sdf_scell(sc) for sc in sg0_craft_out],
            }],
        },
        {
            "id": "if2_sdf_stretched_mom_sa_predict",
            "title": "Stretched-Grid SDF Cut-Cell Two-Phase Momentum + Spalding Wall-Modelled SA Predictor",
            "effect": "( SdfSGrid Dims Cfg -- SdfSGrid )",
            "description": "Rectilinear stretched-grid SA momentum predictor with anisotropic GC-IBM ghost mirroring, non-uniform face interpolation, and Spalding wall-shear sink.",
            "tests": make_stretched_sdf_tc(so.oracle_if2_sdf_stretched_mom_sa_predict),
        },
        {
            "id": "if2_sdf_stretched_mom_les_predict",
            "title": "Stretched-Grid SDF Cut-Cell Favre TVD-LW Momentum + Spalding Wall-Modelled Vreman LES Predictor",
            "effect": "( SdfSGrid Dims Cfg -- SdfSGrid )",
            "description": "Rectilinear stretched-grid Vreman LES momentum predictor with anisotropic GC-IBM ghost mirroring, non-uniform face interpolation, and Spalding wall-shear sink.",
            "tests": make_stretched_sdf_tc(so.oracle_if2_sdf_stretched_mom_les_predict),
        },
        {
            "id": "if2_sdf_stretched_mom_sst_predict",
            "title": "Stretched-Grid SDF Cut-Cell Two-Phase Momentum + Menter k-omega SST Predictor",
            "effect": "( SdfSGrid KwBuf Dims Cfg -- (SdfSGrid, KwBuf) )",
            "description": "Rectilinear stretched-grid Menter (2003) k-omega SST momentum predictor with anisotropic GC-IBM ghost mirroring, Larsen-Fuhrman (2018) wave limiter, and directional Egorov (2004) free-surface damping.",
            "tol": 5e-5,
            "g3_budget": "F32 stretched k-omega SST stiff omega_vis & Patankar reciprocal division across wall-adjacent and free-surface cells",
            "tests": [
                {
                    "in": [
                        [j_sdf_scell(sc) for sc in g],
                        [jpair(float(k), float(w)) for k, w in kw_g],
                        j_dims(d),
                        j_cfg(c),
                    ],
                    "out": jpair(
                        [j_sdf_scell(sc) for sc in og],
                        [jpair(float(k), float(w)) for k, w in okw],
                    ),
                }
                for (g, d, c), kw_g in [
                    ((ss1_grid, s1_dims, s1_cfg), [(0.0, 0.0)] * len(ss1_grid)),
                    ((ss2_grid, s2_dims, s2_cfg), _kw_s2),
                ]
                for og, okw in [so.oracle_if2_sdf_stretched_mom_sst_predict(g, kw_g, d, c, if_s_helpers)]
            ],
        },
        {
            "id": "if2_sdf_stretched_mom_sst_visc",
            "title": "Stretched-Grid SDF Cut-Cell Viscous + Menter k-omega SST Predictor (for Consistent PLIC)",
            "effect": "( SdfSGrid KwBuf Dims Cfg -- (SdfSGrid, KwBuf) )",
            "description": "Viscous + Menter (2003) k-omega SST + GCIBM Spalding wall-shear predictor without velocity advection, paired with start-of-step consistent mass-momentum PLIC in if1_sdf_stretched_plic_advect.",
            "tol": 5e-5,
            "g3_budget": "F32 stretched k-omega SST stiff omega_vis & Patankar reciprocal division across wall-adjacent and free-surface cells",
            "tests": [
                {
                    "in": [
                        [j_sdf_scell(sc) for sc in g],
                        [jpair(float(k), float(w)) for k, w in kw_g],
                        j_dims(d),
                        j_cfg(c),
                    ],
                    "out": jpair(
                        [j_sdf_scell(sc) for sc in og],
                        [jpair(float(k), float(w)) for k, w in okw],
                    ),
                }
                for (g, d, c), kw_g in [
                    ((ss1_grid, s1_dims, s1_cfg), [(0.0, 0.0)] * len(ss1_grid)),
                    ((ss2_grid, s2_dims, s2_cfg), _kw_s2),
                ]
                for og, okw in [so.oracle_if2_sdf_stretched_mom_sst_visc(g, kw_g, d, c, if_s_helpers)]
            ],
        },
        {
            "id": "if1_sdf_stretched_plic_advect",
            "title": "Stretched-Grid SDF Cut-Cell Start-of-Step Consistent Mass-Momentum MYC-PLIC Advance",
            "effect": "( SdfSGrid Dims Cfg -- SdfSGrid )",
            "description": "Advances alpha and momentum together with physical-metric MYC-PLIC + Strang-symmetric Weymouth-Yue volumetric mass flux across stretched SDF cut-cells.",
            "tol": 2e-5,
            "g3_budget": "F32 stretched cut-cell PLIC slab plane inversion + 833:1 hydrostatic warm-start shift amplifies F32 alpha rounding",
            "tests": make_stretched_sdf_tc(so.oracle_if1_sdf_stretched_plic_advect),
        },
        {
            "id": "if3_sdf_stretched_prgh_rhs_init",
            "title": "Stretched-Grid SDF Cut-Cell Balanced-Force Buoyancy + Divergence Poisson RHS Assembly",
            "effect": "( SdfSGrid Dims Cfg -- SdfSGrid )",
            "description": "Assembles the exact volumetric flux-divergence p_rgh RHS on rectilinear stretched cells with tangential immersed cut-face velocity projection.",
            "tol": 5e-6,
            "g3_budget": "F32 stretched-cell area-weighted divergence and balanced-force buoyancy scaling (~1e-6 rel vs 64-bit oracle)",
            "tests": make_stretched_sdf_tc(so.oracle_if3_sdf_stretched_prgh_rhs_init, grids=[(ss1_raw, s1_dims, s1_cfg), (ss2_raw, s2_dims, s2_cfg)]),
        },
        {
            "id": "if4_sdf_stretched_prgh_mg",
            "title": "Stretched-Grid SDF Cut-Cell Sync-Free 5-Level Exact-Galerkin Multigrid p_rgh Projection",
            "effect": "( SdfSGrid Dims Cfg S1 S2 S3 S4 -- SdfSGrid )",
            "description": "Executes 3 right-sized 5-level Exact-Galerkin V(1, 2) multigrid cycles with exact stretched FV face conductance (A_f / dist_f) / dxRef and zero GPU-CPU waits.",
            "tol": 5e-5,
            "g3_budget": "F32 833:1 stretched cut-cell 3-V-cycle 5-level MG rounding accumulation vs 64-bit Python oracle",
            "tests": make_stretched_sdf_tc(so.oracle_if4_sdf_stretched_prgh_mg, grids=[(ss1_mg_rhs, s1_dims, s1_cfg), (ss2_rhs, s2_dims, s2_cfg), (ss3_rhs, s3_dims, s3_cfg)], with_mg_shapes=True),
        },
        {
            "id": "if4_sdf_stretched_prgh_poisson_pcg",
            "title": "Stretched-Grid SDF Cut-Cell 8-Level FV MG-Preconditioned Solver.pcg p_rgh Projection",
            "effect": "( SdfSGrid Dims Cfg -- SdfSGrid )",
            "description": "Solves the strictly SPD stretched-grid cut-cell variable-density p_rgh elliptic system to 5e-7 relative residual via 8-level FV MG-preconditioned Solver.pcg.",
            "tol": 2e-4,
            "g3_budget": "F32 833:1 stretched cut-cell MG-PCG iterative solve to 5e-7 relative residual vs 64-bit direct LU oracle",
            "tests": make_stretched_sdf_tc(so.oracle_if4_sdf_stretched_prgh_poisson_pcg, grids=[(ss1_rhs, s1_dims, s1_cfg), (ss2_rhs, s2_dims, s2_cfg), (ss3_rhs, s3_dims, s3_cfg)]),
        },
        {
            "id": "if5_sdf_stretched_vel_correct",
            "title": "Stretched-Grid SDF Cut-Cell Balanced-Force Velocity Reconstruction & Sponge Projection",
            "effect": "( SdfSGrid Dims Cfg -- SdfSGrid )",
            "description": "Corrects cell velocities using non-uniform stretched face distances dist_f and per-axis CFL safety cap 2.5*d_ax/dt.",
            "tests": make_stretched_sdf_tc(so.oracle_if5_sdf_stretched_vel_correct),
        },
        {
            "id": "if5_sdf_stretched_vof_vel_step",
            "title": "Stretched-Grid SDF Cut-Cell Coupled Conservative VOF (CICSAM/MULES) + Velocity Projection",
            "effect": "( SdfSGrid Dims Cfg -- SdfSGrid )",
            "description": "Advances strictly conservative volumetric-flux CICSAM/MULES VOF across non-uniform stretched cells, corrects velocity, and shifts p_rgh continuously.",
            "tol": 1e-5,
            "g3_budget": "F32 stretched-cell volumetric flux + hydrostatic warm-start shift p_old + (rho(a_new) - rho(a_old)) * gz amplifies F32 alpha rounding",
            "tests": make_stretched_sdf_tc(so.oracle_if5_sdf_stretched_vof_vel_step),
        },
        {
            "id": "if5_sdf_stretched_plic_vof_vel_step",
            "title": "Stretched-Grid SDF Cut-Cell Coupled Geometric VOF (MYC-PLIC + Weymouth-Yue) + Velocity Projection",
            "effect": "( SdfSGrid Dims Cfg -- SdfSGrid )",
            "description": "Advances strictly conservative physical-metric MYC-PLIC + Strang-symmetric Weymouth-Yue VOF across stretched SDF cut-cells, corrects velocity, and shifts p_rgh continuously.",
            "tol": 2e-5,
            "g3_budget": "F32 stretched cut-cell PLIC slab plane inversion + 833:1 hydrostatic warm-start shift amplifies F32 alpha rounding",
            "tests": make_stretched_sdf_tc(so.oracle_if5_sdf_stretched_plic_vof_vel_step),
        },
        {
            "id": "if6_sdf_stretched_two_phase_forces",
            "title": "Stretched-Grid SDF Cut-Cell Conservation + Exact Pressure & Spalding Wall-Shear Forces",
            "effect": "( SdfSGrid Dims Cfg -- Diag6 )",
            "description": "Reduces stretched-cell water volume, mixture KE, momentum, divergence-exact cut-cell pressure force, and Spalding wall shear.",
            "tests": make_stretched_sdf_tc(so.oracle_if6_sdf_stretched_two_phase_forces, is_diag=True),
        },
        {
            "id": "if6_sdf_stretched_forces_moments",
            "title": "Stretched-Grid SDF Cut-Cell 6-Component Force & Moment Wrench Reducer",
            "effect": "( SdfSGrid Pos Dims Cfg XRef -- Wrench8 )",
            "description": "Reduces stretched-cell water volume, mixture KE, 3D force (fx, fy, fz), and 3D moment (mx, my, mz) about xRef including surface-extrapolated pressure and Spalding wall shear.",
            "tests": [
                {
                    "in": [
                        [j_sdf_scell(sc) for sc in g],
                        [j_vec3_s(p) for p in p_lst],
                        j_dims(d),
                        j_cfg(c),
                        j_vec3_s((0.05, -0.02, -0.04)),
                    ],
                    "out": j_wrench8(
                        so.oracle_if6_sdf_stretched_forces_moments(g, p_lst, d, c, (0.05, -0.02, -0.04), if_s_helpers)
                    ),
                }
                for g, p_lst, d, c in [
                    (ss1_grid, ss1_pos, s1_dims, s1_cfg),
                    (ss2_grid, ss2_pos, s2_dims, s2_cfg),
                ]
            ],
        },
        {
            "id": "if2_sdf_stretched_mom_sst_apg_predict",
            "title": "Stretched-Grid SDF Cut-Cell Two-Phase Momentum + APG Wall-Law Menter k-omega SST Predictor",
            "effect": "( SdfSGrid KwBuf Dims Cfg F32 -- (SdfSGrid, KwBuf) )",
            "description": "Opt-in Townsend/Mellor/Stratford pressure-gradient-aware Spalding wall-law k-omega SST momentum predictor on rectilinear stretched grids (apgScale=0 gives 0-ULP stock parity; apgScale=1 enables open-face hydrostatic-balanced APG wall law).",
            "tol": 5e-5,
            "g3_budget": "F32 stretched k-omega SST + safeguarded Newton APG wall law across wall-adjacent and free-surface cells",
            "tests": [
                {
                    "in": [
                        [j_sdf_scell(sc) for sc in g],
                        [jpair(float(k), float(w)) for k, w in kw_g],
                        j_dims(d),
                        j_cfg(c),
                        float(apg_s),
                    ],
                    "out": jpair(
                        [j_sdf_scell(sc) for sc in og],
                        [jpair(float(k), float(w)) for k, w in okw],
                    ),
                }
                for (g, d, c), kw_g, apg_s in [
                    ((ss1_grid, s1_dims, s1_cfg), [(0.0, 0.0)] * len(ss1_grid), 0.0),
                    ((ss2_grid, s2_dims, s2_cfg), _kw_s2, 1.0),
                ]
                for og, okw in [so.oracle_if2_sdf_stretched_mom_sst_apg_predict(g, kw_g, d, c, apg_s, if_s_helpers)]
            ],
        },
        {
            "id": "if6_sdf_stretched_forces_moments_apg",
            "title": "Stretched-Grid SDF Cut-Cell APG Wall-Law 6-Component Force & Moment Wrench Reducer",
            "effect": "( SdfSGrid Pos Dims Cfg XRef F32 -- Wrench8 )",
            "description": "Opt-in 6-component wrench reducer paired with if2_sdf_stretched_mom_sst_apg_predict using the identical open-face hydrostatic-balanced APG wall law for exact Newton's 3rd law wall-shear parity.",
            "tol": 5e-5,
            "g3_budget": "F32 stretched APG wall-law Newton solve + parallel wrench reduction",
            "tests": [
                {
                    "in": [
                        [j_sdf_scell(sc) for sc in g],
                        [j_vec3_s(p) for p in p_lst],
                        j_dims(d),
                        j_cfg(c),
                        j_vec3_s((0.05, -0.02, -0.04)),
                        float(apg_s),
                    ],
                    "out": j_wrench8(
                        so.oracle_if6_sdf_stretched_forces_moments_apg(g, p_lst, d, c, (0.05, -0.02, -0.04), apg_s, if_s_helpers)
                    ),
                }
                for g, p_lst, d, c, apg_s in [
                    (ss1_grid, ss1_pos, s1_dims, s1_cfg, 0.0),
                    (ss2_grid, ss2_pos, s2_dims, s2_cfg, 1.0),
                ]
            ],
        },
        {
            "id": "if2_sdf_mom_sst_trans_predict",
            "title": "SDF Cut-Cell k-omega SST + Wall-Modeled Transition (gamma - theta^2) Predictor",
            "effect": "( SdfGrid KwBuf TransBuf Dims Cfg TuInf -- (SdfGrid, KwBuf, TransBuf) )",
            "description": "Opt-in wall-modeled Thwaites theta^2 + Langtry-Menter/Dhawan-Narasimha/Mayle intermittency extension for uniform SDF k-omega SST (0-ULP parity at tuInf=0).",
            "tol": 5e-5,
            "g3_budget": "F32 k-omega SST + wall-modeled Thwaites/intermittency transition Patankar update across wall-adjacent cells",
            "tests": [
                {
                    "in": [
                        [j_sdf_cell(c) for c in g],
                        [jpair(float(k), float(w)) for k, w in kw_g],
                        [jpair(float(gm), float(th2)) for gm, th2 in gt_g],
                        j_dims(d),
                        j_cfg(c),
                        float(tu),
                    ],
                    "out": jpair(
                        [j_sdf_cell(c) for c in og],
                        jpair(
                            [jpair(float(k), float(w)) for k, w in okw],
                            [jpair(float(gm), float(th2)) for gm, th2 in ogt],
                        ),
                    ),
                }
                for (g, d, c), kw_g, gt_g, tu in [
                    ((s1_grid, s1_dims, s1_cfg), [(0.0, 0.0)] * len(s1_grid), [(0.25, 2.0e-7)] * len(s1_grid), 0.0),
                    ((s2_grid, s2_dims, s2_cfg), _kw_s2, [(0.35, 3.5e-7)] * len(s2_grid), 0.5),
                ]
                for og, okw, ogt in [oracle_if2_sdf_mom_sst_trans_predict(g, kw_g, gt_g, d, c, tu)]
            ],
        },
        {
            "id": "if6_sdf_two_phase_forces_trans",
            "title": "SDF Cut-Cell Transition-Consistent Force & Conservation Diagnostic",
            "effect": "( SdfGrid TransBuf Dims Cfg TransCfg -- Diag6 )",
            "description": "Uniform-grid if6 force diagnostic matching if2_sdf_mom_sst_trans_predict blended laminar/turbulent wall stress (exact Newton's 3rd law parity; transCfg.im > 0.5 returns shear-only without mutating p_rgh).",
            "tests": [
                {
                    "in": [
                        [j_sdf_cell(c) for c in g],
                        [jpair(float(gm), float(th2)) for gm, th2 in gt_g],
                        j_dims(d),
                        j_cfg(c),
                        jpair(float(tcfg[0]), float(tcfg[1])),
                    ],
                    "out": j_diag6(oracle_if6_sdf_two_phase_forces_trans(g, gt_g, d, c, tcfg)),
                }
                for (g, d, c), gt_g, tcfg in [
                    ((s1_grid, s1_dims, s1_cfg), [(0.25, 2.0e-7)] * len(s1_grid), (0.0, 0.0)),
                    ((s2_grid, s2_dims, s2_cfg), [(0.35, 3.5e-7)] * len(s2_grid), (0.5, 0.0)),
                    ((s2_grid, s2_dims, s2_cfg), [(0.35, 3.5e-7)] * len(s2_grid), (0.5, 1.0)),
                ]
            ],
        },
        {
            "id": "if6_sdf_forces_moments_trans",
            "title": "SDF Cut-Cell Transition-Consistent 6-Component Force & Moment Wrench",
            "effect": "( SdfGrid TransBuf Dims Cfg GridOrigin XRef TransCfg -- Wrench8 )",
            "description": "Uniform-grid if6 6-DOF wrench matching if2_sdf_mom_sst_trans_predict blended laminar/turbulent wall stress.",
            "tests": [
                {
                    "in": [
                        [j_sdf_cell(c) for c in g],
                        [jpair(float(gm), float(th2)) for gm, th2 in gt_g],
                        j_dims(d),
                        j_cfg(c),
                        j_vec3_s((-0.10, -0.05, -0.08)),
                        j_vec3_s((0.05, -0.02, -0.04)),
                        jpair(float(tcfg[0]), float(tcfg[1])),
                    ],
                    "out": j_wrench8(
                        oracle_if6_sdf_forces_moments_trans(g, gt_g, d, c, (-0.10, -0.05, -0.08), (0.05, -0.02, -0.04), tcfg)
                    ),
                }
                for (g, d, c), gt_g, tcfg in [
                    ((s1_grid, s1_dims, s1_cfg), [(0.25, 2.0e-7)] * len(s1_grid), (0.0, 0.0)),
                    ((s2_grid, s2_dims, s2_cfg), [(0.35, 3.5e-7)] * len(s2_grid), (0.5, 0.0)),
                ]
            ],
        },
        {
            "id": "if2_sdf_stretched_mom_sst_trans_predict",
            "title": "Stretched-Grid SDF Cut-Cell k-omega SST + Wall-Modeled Transition Predictor",
            "effect": "( SdfSGrid KwBuf TransBuf Dims Cfg TuInf -- (SdfSGrid, KwBuf, TransBuf) )",
            "description": "Opt-in wall-modeled Thwaites theta^2 + Langtry-Menter/Dhawan-Narasimha/Mayle intermittency extension for stretched SDF k-omega SST (0-ULP parity at tuInf=0).",
            "tol": 5e-5,
            "g3_budget": "F32 stretched k-omega SST + wall-modeled Thwaites/intermittency transition Patankar update across wall-adjacent cells",
            "tests": [
                {
                    "in": [
                        [j_sdf_scell(sc) for sc in g],
                        [jpair(float(k), float(w)) for k, w in kw_g],
                        [jpair(float(gm), float(th2)) for gm, th2 in gt_g],
                        j_dims(d),
                        j_cfg(c),
                        float(tu),
                    ],
                    "out": jpair(
                        [j_sdf_scell(sc) for sc in og],
                        jpair(
                            [jpair(float(k), float(w)) for k, w in okw],
                            [jpair(float(gm), float(th2)) for gm, th2 in ogt],
                        ),
                    ),
                }
                for (g, d, c), kw_g, gt_g, tu in [
                    ((ss1_grid, s1_dims, s1_cfg), [(0.0, 0.0)] * len(ss1_grid), [(0.25, 2.0e-7)] * len(ss1_grid), 0.0),
                    ((ss2_grid, s2_dims, s2_cfg), _kw_s2, [(0.35, 3.5e-7)] * len(ss2_grid), 0.5),
                ]
                for og, okw, ogt in [so.oracle_if2_sdf_stretched_mom_sst_trans_predict(g, kw_g, gt_g, d, c, tu, if_s_helpers)]
            ],
        },
        {
            "id": "if6_sdf_stretched_two_phase_forces_trans",
            "title": "Stretched-Grid SDF Cut-Cell Transition-Consistent Force & Conservation Diagnostic",
            "effect": "( SdfSGrid TransBuf Dims Cfg TransCfg -- Diag6 )",
            "description": "Stretched-grid if6 force diagnostic matching if2_sdf_stretched_mom_sst_trans_predict blended laminar/turbulent wall stress (exact Newton's 3rd law parity; transCfg.im > 0.5 returns shear-only without mutating p_rgh).",
            "tests": [
                {
                    "in": [
                        [j_sdf_scell(sc) for sc in g],
                        [jpair(float(gm), float(th2)) for gm, th2 in gt_g],
                        j_dims(d),
                        j_cfg(c),
                        jpair(float(tcfg[0]), float(tcfg[1])),
                    ],
                    "out": j_diag6(so.oracle_if6_sdf_stretched_two_phase_forces_trans(g, gt_g, d, c, tcfg, if_s_helpers)),
                }
                for (g, d, c), gt_g, tcfg in [
                    ((ss1_grid, s1_dims, s1_cfg), [(0.25, 2.0e-7)] * len(ss1_grid), (0.0, 0.0)),
                    ((ss2_grid, s2_dims, s2_cfg), [(0.35, 3.5e-7)] * len(ss2_grid), (0.5, 0.0)),
                    ((ss2_grid, s2_dims, s2_cfg), [(0.35, 3.5e-7)] * len(ss2_grid), (0.5, 1.0)),
                ]
            ],
        },
        {
            "id": "if6_sdf_stretched_forces_moments_trans",
            "title": "Stretched-Grid SDF Cut-Cell Transition-Consistent 6-Component Force & Moment Wrench",
            "effect": "( SdfSGrid TransBuf Pos Dims Cfg XRef TransCfg -- Wrench8 )",
            "description": "Stretched-grid if6 6-DOF wrench matching if2_sdf_stretched_mom_sst_trans_predict blended laminar/turbulent wall stress.",
            "tests": [
                {
                    "in": [
                        [j_sdf_scell(sc) for sc in g],
                        [jpair(float(gm), float(th2)) for gm, th2 in gt_g],
                        [j_vec3_s(p) for p in p_lst],
                        j_dims(d),
                        j_cfg(c),
                        j_vec3_s((0.05, -0.02, -0.04)),
                        jpair(float(tcfg[0]), float(tcfg[1])),
                    ],
                    "out": j_wrench8(
                        so.oracle_if6_sdf_stretched_forces_moments_trans(g, gt_g, p_lst, d, c, (0.05, -0.02, -0.04), tcfg, if_s_helpers)
                    ),
                }
                for (g, p_lst, d, c), gt_g, tcfg in [
                    ((ss1_grid, ss1_pos, s1_dims, s1_cfg), [(0.25, 2.0e-7)] * len(ss1_grid), (0.0, 0.0)),
                    ((ss2_grid, ss2_pos, s2_dims, s2_cfg), [(0.35, 3.5e-7)] * len(ss2_grid), (0.5, 0.0)),
                ]
            ],
        },
    ])

    def make_stretched_sdf_cav_tc(fn, cases, with_mg_shapes=False):
        tcs = []
        for g, d, c, cv in cases:
            res = fn(g, d, c, cv, if_s_helpers)
            extra = cut_mg_coarse_shapes_j(d) if with_mg_shapes else []
            j_in = [[j_sdf_scell(sc) for sc in g], j_dims(d), j_cfg(c), j_cav_cfg(cv), *extra]
            tcs.append({"in": j_in, "out": [j_sdf_scell(sc) for sc in res]})
        return tcs

    scav_poisson_cases = [
        (ss1_mg_rhs, s1_dims, s1_cfg, cav_active),
        (ss2_rhs, s2_dims, s2_cfg, cav_active),
        (ss2_rhs, s2_dims, s2_cfg, cav_off),
    ]
    scav_vof_cases = [
        (ss1_grid, s1_dims, s1_cfg, cav_active),
        (ss2_grid, s2_dims, s2_cfg, cav_active),
        (ss1_grid, s1_dims, s1_cfg, cav_off),
    ]
    problems.extend([
        {
            "id": "if2_sdf_stretched_mom_sst_cav_predict",
            "title": "Stretched-Grid SDF Cut-Cell Cavitating (Reboud) Menter k-omega SST Predictor",
            "effect": "( SdfSGrid KwBuf Dims Cfg CavCfg -- (SdfSGrid, KwBuf) )",
            "description": "Stretched-grid Menter (2003) k-omega SST predictor with Reboud (1998) n=10 density-ratio eddy-viscosity damping; 0-ULP identical to if2_sdf_stretched_mom_sst_predict when cV = cC = 0.",
            "tol": 5e-5,
            "g3_budget": "F32 stretched k-omega SST stiff omega_vis & Reboud damping across wall-adjacent cavitating cells",
            "tests": [
                {
                    "in": [
                        [j_sdf_scell(sc) for sc in g],
                        [jpair(float(k), float(w)) for k, w in kw_g],
                        j_dims(d),
                        j_cfg(c),
                        j_cav_cfg(cv),
                    ],
                    "out": jpair(
                        [j_sdf_scell(sc) for sc in og],
                        [jpair(float(k), float(w)) for k, w in okw],
                    ),
                }
                for (g, d, c, cv), kw_g in [
                    ((ss1_grid, s1_dims, s1_cfg, cav_active), [(0.0, 0.0)] * len(ss1_grid)),
                    ((ss2_grid, s2_dims, s2_cfg, cav_active), _kw_s2),
                    ((ss2_grid, s2_dims, s2_cfg, cav_off), _kw_s2),
                ]
                for og, okw in [so.oracle_if2_sdf_stretched_mom_sst_cav_predict(g, kw_g, d, c, cv, if_s_helpers)]
            ],
        },
        {
            "id": "if4_sdf_stretched_prgh_mg_cav",
            "title": "Stretched-Grid SDF Cut-Cell Cavitating (Schnerr-Sauer) 5-Level Exact-Galerkin MG Projection",
            "effect": "( SdfSGrid Dims Cfg CavCfg S1 S2 S3 S4 -- SdfSGrid )",
            "description": "Stretched-grid 5-level Exact-Galerkin MG with implicit Schnerr-Sauer Robin cavitation coupling scaled by exact FV cell volume V_c / dxRef.",
            "tol": 5e-5,
            "g3_budget": "F32 833:1 stretched cut-cell cavitating 3-V-cycle 5-level MG rounding accumulation vs 64-bit Python oracle",
            "tests": make_stretched_sdf_cav_tc(so.oracle_if4_sdf_stretched_prgh_mg_cav, scav_poisson_cases, with_mg_shapes=True),
        },
        {
            "id": "if4_sdf_stretched_prgh_poisson_pcg_cav",
            "title": "Stretched-Grid SDF Cut-Cell Cavitating (Schnerr-Sauer) 8-Level FV MG-PCG Pressure Projection",
            "effect": "( SdfSGrid Dims Cfg CavCfg -- SdfSGrid )",
            "description": "Stretched-grid 8-level FV MG-PCG pressure projection with implicit SPD Schnerr-Sauer Robin cavitation coupling; 0-ULP identical to if4_sdf_stretched_prgh_poisson_pcg when disabled.",
            "tol": 2e-4,
            "g3_budget": "F32 833:1 stretched cut-cell cavitating MG-PCG iterative solve to 5e-7 relative residual vs 64-bit direct LU oracle",
            "tests": make_stretched_sdf_cav_tc(so.oracle_if4_sdf_stretched_prgh_poisson_pcg_cav, scav_poisson_cases),
        },
        {
            "id": "if5_sdf_stretched_cav_vof_vel_step",
            "title": "Stretched-Grid SDF Cut-Cell Cavitating MULES VOF + Implicit Schnerr-Sauer + Velocity Projection",
            "effect": "( SdfSGrid Dims Cfg CavCfg -- SdfSGrid )",
            "description": "Stretched-grid conservative volumetric-flux MULES/CICSAM VOF + unconditionally [0,1]-bounded implicit Schnerr-Sauer phase change + matched stretched velocity projection.",
            "tol": 2e-5,
            "g3_budget": "F32 stretched-cell volumetric flux + Schnerr-Sauer implicit phase change + hydrostatic warm-start shift",
            "tests": make_stretched_sdf_cav_tc(so.oracle_if5_sdf_stretched_cav_vof_vel_step, scav_vof_cases),
        },
    ])

    import csf_oracle as co
    c1_curv = co.oracle_if0_csf_curvature(f1_grid, f1_dims, float(f1_cfg[1]))
    c2_curv = co.oracle_if0_csf_curvature(f2_grid, f2_dims, float(f2_cfg[1]))
    # 12x12x12 periodic droplet fixture exercising the 9-cell 3D Height-Function path
    d3_dims = (12, 12, 12)
    d3_dx = 0.01
    d3_R = 3.5 * d3_dx
    d3_grid = []
    for ix in range(12):
        for iy in range(12):
            for iz in range(12):
                rx = (ix + 0.5 - 6.1) * d3_dx
                ry = (iy + 0.5 - 5.9) * d3_dx
                rz = (iz + 0.5 - 6.05) * d3_dx
                r = math.sqrt(rx * rx + ry * ry + rz * rz)
                a_drop = clamp_py(0.5 + (d3_R - r) / d3_dx, 0.0, 1.0)
                d3_grid.append((a_drop, 1e-6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    d3_curv = co.oracle_if0_csf_curvature(d3_grid, d3_dims, d3_dx)
    assert sum(1 for k in d3_curv if k[1] > 0.5) > 50, "Expected droplet interface cells in d3_curv"

    problems.extend([
        {
            "id": "if0_csf_curvature",
            "title": "Balanced-Force CSF 3D 9-Cell Height-Function + Smoothed-VOF Interface Curvature",
            "effect": "( Grid Dims Dx -- CurvBuf )",
            "description": "Computes 2nd-order 3D 9-cell Height-Function curvature (Cummins 2005 / Popinet 2009) with 1-cell grazing propagation and twice-smoothed VOF fallback.",
            "tol": 2e-5,
            "g3_budget": "F32 9-cell height-function second derivative / dx (~1e-5 rel vs 64-bit Python oracle)",
            "tests": [
                {
                    "in": [[j_cell(c) for c in g], j_dims(d), float(dx_v)],
                    "out": [jpair(float(k[0]), float(k[1])) for k in kv],
                }
                for g, d, dx_v, kv in [
                    (f1_grid, f1_dims, f1_cfg[1], c1_curv),
                    (d3_grid, d3_dims, d3_dx, d3_curv),
                ]
            ],
        },
        {
            "id": "if3_prgh_rhs_csf",
            "title": "Balanced-Force CSF Pressure-Poisson RHS Assembly (Francois et al. 2006)",
            "effect": "( Grid Curv Dims Cfg Sigma -- Grid )",
            "description": "Assembles the balanced-force p_rgh Poisson RHS with exact face-collocated capillary jump sigma*kappa_f*(aR - aL) (0-ULP identical to if3_prgh_rhs_init at sigma=0).",
            "tol": 5e-6,
            "g3_budget": "F32 balanced-force CSF face pressure jump subtraction vs 64-bit Python oracle",
            "tests": [
                {
                    "in": [[j_cell(c) for c in g], [jpair(float(k[0]), float(k[1])) for k in kv], j_dims(d), j_cfg(c), float(sig)],
                    "out": [j_cell(c) for c in co.oracle_if3_prgh_rhs_csf(g, kv, d, c, float(sig))],
                }
                for g, kv, d, c, sig in [
                    (f1_grid, c1_curv, f1_dims, f1_cfg, 0.0728),
                    (f2_grid, c2_curv, f2_dims, f2_cfg, 0.0),
                ]
            ],
        },
        {
            "id": "if5_vel_correct_csf",
            "title": "Balanced-Force CSF Velocity Projection & Sponge Relaxation",
            "effect": "( Grid Curv Dims Cfg Sigma -- Grid )",
            "description": "Projects cell velocity with exact face-collocated CSF capillary gradient matching if3_prgh_rhs_csf (0-ULP identical to if5_vel_correct at sigma=0).",
            "tol": 5e-6,
            "g3_budget": "F32 balanced-force CSF velocity projection vs 64-bit Python oracle",
            "tests": [
                {
                    "in": [[j_cell(c) for c in g], [jpair(float(k[0]), float(k[1])) for k in kv], j_dims(d), j_cfg(c), float(sig)],
                    "out": [j_cell(c) for c in co.oracle_if5_vel_correct_csf(g, kv, d, c, float(sig))],
                }
                for g, kv, d, c, sig in [
                    (f1_grid, c1_curv, f1_dims, f1_cfg, 0.0728),
                    (f2_grid, c2_curv, f2_dims, f2_cfg, 0.0),
                ]
            ],
        },
        {
            "id": "if5_vof_vel_step_csf",
            "title": "Balanced-Force CSF Coupled CICSAM/MULES VOF + Velocity Projection",
            "effect": "( Grid Curv Dims Cfg Sigma -- Grid )",
            "description": "CFL-adaptive Zalesak-MULES/CICSAM VOF + balanced-force CSF velocity projection and continuous Laplace/hydrostatic p_rgh warm-start shift.",
            "tol": 2e-5,
            "g3_budget": "F32 balanced-force CSF + hydrostatic warm-start shift amplifies 1-ULP alpha quantization",
            "tests": [
                {
                    "in": [[j_cell(c) for c in g], [jpair(float(k[0]), float(k[1])) for k in kv], j_dims(d), j_cfg(c), float(sig)],
                    "out": [j_cell(c) for c in co.oracle_if5_vof_vel_step_csf(g, kv, d, c, float(sig), vof_adaptive_subcycles_py)],
                }
                for g, kv, d, c, sig in [
                    (f1_grid, c1_curv, f1_dims, f1_cfg, 0.0728),
                    (f2_grid, c2_curv, f2_dims, f2_cfg, 0.0),
                ]
            ],
        },
        {
            "id": "if1_plic_advect_csf",
            "title": "Consistent Geometric VOF (MYC-PLIC) + Balanced-Force CSF Mass-Momentum Advection",
            "effect": "( Grid Curv Dims Cfg Sigma -- Grid )",
            "description": "Start-of-step consistent MYC-PLIC + Weymouth-Yue advection driven by balanced-force CSF Rhie-Chow face fluxes.",
            "tol": 2e-5,
            "g3_budget": "F32 3D PLIC slab plane inversion + balanced-force CSF Rhie-Chow flux + warm-start shift",
            "tests": [
                {
                    "in": [[j_cell(c) for c in g], [jpair(float(k[0]), float(k[1])) for k in kv], j_dims(d), j_cfg(c), float(sig)],
                    "out": [j_cell(c) for c in co.oracle_if1_plic_advect_csf(g, kv, d, c, float(sig), vof_adaptive_plic_pairs_py)],
                }
                for g, kv, d, c, sig in [
                    (f1_grid, c1_curv, f1_dims, f1_cfg, 0.0728),
                    (f2_grid, c2_curv, f2_dims, f2_cfg, 0.0),
                ]
            ],
        },
    ])

    # =========================================================================
    # Opt-in Stretched-Grid Balanced-Force CSF Surface Tension Milestones
    # =========================================================================
    import stretched_csf_oracle as scsf

    ss1_curv = scsf.oracle_if0_sdf_stretched_csf_curvature(ss1_grid, s1_dims, if_s_helpers)
    ss2_curv = scsf.oracle_if0_sdf_stretched_csf_curvature(ss2_grid, s2_dims, if_s_helpers)
    ss1_raw_curv = scsf.oracle_if0_sdf_stretched_csf_curvature(ss1_raw, s1_dims, if_s_helpers)
    ss2_raw_curv = scsf.oracle_if0_sdf_stretched_csf_curvature(ss2_raw, s2_dims, if_s_helpers)

    # Verify exact sigma = 0.0 parity against stock stretched kernels
    _s_rhs_off = scsf.oracle_if3_sdf_stretched_prgh_rhs_csf_init(ss1_raw, ss1_raw_curv, s1_dims, s1_cfg, 0.0, if_s_helpers)
    assert max(abs(a[0][j] - b[0][j]) for a, b in zip(_s_rhs_off, ss1_rhs) for j in range(15)) < 1e-14
    _s_vel_off = scsf.oracle_if5_sdf_stretched_vel_csf_correct(ss1_grid, ss1_curv, s1_dims, s1_cfg, 0.0, if_s_helpers)
    _s_vel_ref = so.oracle_if5_sdf_stretched_vel_correct(ss1_grid, s1_dims, s1_cfg, if_s_helpers)
    assert max(abs(a[0][j] - b[0][j]) for a, b in zip(_s_vel_off, _s_vel_ref) for j in range(15)) < 1e-14
    _s_vof_off = scsf.oracle_if5_sdf_stretched_vof_vel_csf_step(ss1_grid, ss1_curv, s1_dims, s1_cfg, 0.0, if_s_helpers)
    _s_vof_ref = so.oracle_if5_sdf_stretched_vof_vel_step(ss1_grid, s1_dims, s1_cfg, if_s_helpers)
    assert max(abs(a[0][j] - b[0][j]) for a, b in zip(_s_vof_off, _s_vof_ref) for j in range(15)) < 1e-14
    _s_plic_off = scsf.oracle_if5_sdf_stretched_plic_vof_vel_csf_step(ss1_grid, ss1_curv, s1_dims, s1_cfg, 0.0, if_s_helpers)
    _s_plic_ref = so.oracle_if5_sdf_stretched_plic_vof_vel_step(ss1_grid, s1_dims, s1_cfg, if_s_helpers)
    assert max(abs(a[0][j] - b[0][j]) for a, b in zip(_s_plic_off, _s_plic_ref) for j in range(15)) < 1e-14

    def make_stretched_csf_tc(fn, cases):
        tcs = []
        for g, k, d, c, sig in cases:
            res = fn(g, k, d, c, sig, if_s_helpers)
            tcs.append({
                "in": [
                    [j_sdf_scell(sc) for sc in g],
                    [jpair(float(kv[0]), float(kv[1])) for kv in k],
                    j_dims(d),
                    j_cfg(c),
                    float(sig),
                ],
                "out": [j_sdf_scell(sc) for sc in res],
            })
        return tcs

    scsf_rhs_cases = [
        (ss1_raw, ss1_raw_curv, s1_dims, s1_cfg, 0.0728),
        (ss2_raw, ss2_raw_curv, s2_dims, s2_cfg, 0.0728),
        (ss1_raw, ss1_raw_curv, s1_dims, s1_cfg, 0.0),
    ]
    scsf_step_cases = [
        (ss1_grid, ss1_curv, s1_dims, s1_cfg, 0.0728),
        (ss2_grid, ss2_curv, s2_dims, s2_cfg, 0.0728),
        (ss1_grid, ss1_curv, s1_dims, s1_cfg, 0.0),
    ]

    problems.extend([
        {
            "id": "if0_sdf_stretched_csf_curvature",
            "title": "Stretched-Grid 3D Height-Function + Smoothed-VOF Interface Curvature Field",
            "effect": "( SdfSGrid Dims -- CurvBuf )",
            "description": "Computes physical-metric 9-cell Height-Function curvature (exact 2nd-order non-uniform Lagrange derivatives + H_uv) with stretched smoothed-VOF fallback, solid masking (sdfActP), and dims>=9 wraparound guard.",
            "tol": 2e-5,
            "g3_budget": "F32 stretched smoothed-VOF normal gradient normalization & 2nd-order Lagrange HF curvature vs 64-bit oracle",
            "tests": [
                {
                    "in": [[j_sdf_scell(sc) for sc in g], j_dims(d)],
                    "out": [jpair(float(kv[0]), float(kv[1])) for kv in k],
                }
                for g, d, k in [(ss1_grid, s1_dims, ss1_curv), (ss2_grid, s2_dims, ss2_curv)]
            ],
        },
        {
            "id": "if3_sdf_stretched_prgh_rhs_csf_init",
            "title": "Stretched-Grid SDF Cut-Cell Balanced-Force CSF + Buoyancy Poisson RHS Assembly",
            "effect": "( SdfSGrid CurvBuf Dims Cfg Sigma -- SdfSGrid )",
            "description": "Opt-in stretched-grid balanced-force CSF pressure-Poisson RHS with exact distance-weighted face curvature; reduces bit-identically (0-ULP) to if3_sdf_stretched_prgh_rhs_init when sigma <= 0.",
            "tol": 5e-6,
            "g3_budget": "F32 stretched-cell area-weighted divergence and balanced-force buoyancy + CSF capillary pressure scaling",
            "tests": make_stretched_csf_tc(scsf.oracle_if3_sdf_stretched_prgh_rhs_csf_init, scsf_rhs_cases),
        },
        {
            "id": "if5_sdf_stretched_vel_csf_correct",
            "title": "Stretched-Grid SDF Cut-Cell Balanced-Force CSF Velocity Reconstruction & Sponge Projection",
            "effect": "( SdfSGrid CurvBuf Dims Cfg Sigma -- SdfSGrid )",
            "description": "Opt-in stretched-grid balanced-force CSF velocity correction matching if3_sdf_stretched_prgh_rhs_csf_init face-for-face; reduces bit-identically (0-ULP) to if5_sdf_stretched_vel_correct when sigma <= 0.",
            "tests": make_stretched_csf_tc(scsf.oracle_if5_sdf_stretched_vel_csf_correct, scsf_step_cases),
        },
        {
            "id": "if5_sdf_stretched_vof_vel_csf_step",
            "title": "Stretched-Grid SDF Cut-Cell Coupled Balanced-Force CSF CICSAM/MULES VOF + Velocity Projection",
            "effect": "( SdfSGrid CurvBuf Dims Cfg Sigma -- SdfSGrid )",
            "description": "Opt-in coupled stretched-grid conservative CICSAM/MULES VOF + matched balanced-force CSF velocity correction & capillary warm-start; reduces bit-identically (0-ULP) to if5_sdf_stretched_vof_vel_step when sigma <= 0.",
            "tol": 2e-5,
            "g3_budget": "F32 stretched-cell volumetric CSF flux + ~10x cancellation in hydrostatic & capillary warm-start shift (pOld + dRho*gz + sigma*k*dAlpha)",
            "tests": make_stretched_csf_tc(scsf.oracle_if5_sdf_stretched_vof_vel_csf_step, scsf_step_cases),
        },
        {
            "id": "if5_sdf_stretched_plic_vof_vel_csf_step",
            "title": "Stretched-Grid SDF Cut-Cell Coupled Balanced-Force CSF MYC-PLIC VOF + Velocity Projection",
            "effect": "( SdfSGrid CurvBuf Dims Cfg Sigma -- SdfSGrid )",
            "description": "Opt-in coupled stretched-grid physical-metric MYC-PLIC + Weymouth-Yue VOF + matched balanced-force CSF velocity correction & capillary warm-start; reduces bit-identically (0-ULP) to if5_sdf_stretched_plic_vof_vel_step when sigma <= 0.",
            "tol": 2e-5,
            "g3_budget": "F32 stretched cut-cell PLIC slab plane inversion + hydrostatic & capillary warm-start shift",
            "tests": make_stretched_csf_tc(scsf.oracle_if5_sdf_stretched_plic_vof_vel_csf_step, scsf_step_cases),
        },
    ])


    perf_budgets = {
        "if2_sdf_stretched_mom_sst_cav_predict": (2, 1400.0),
        "if4_sdf_stretched_prgh_mg_cav": (181, 950.0),
        "if4_sdf_stretched_prgh_poisson_pcg_cav": (365, 3400.0),
        "if5_sdf_stretched_cav_vof_vel_step": (48, 1900.0),
        "if0_csf_curvature": (12, 500.0),
        "if3_prgh_rhs_csf": (2, 80.0),
        "if5_vel_correct_csf": (2, 110.0),
        "if5_vof_vel_step_csf": (95, 3200.0),
        "if1_plic_advect_csf": (235, 10000.0),
        "if1a_cicsam_limiters": (4, 200.0),
        "if1b_cicsam_advance": (4, 165.0),
        "if2_mom_sa_predict": (2, 460.0),
        "if2_mom_les_predict": (2, 560.0),
        "if2_mom_les_visc": (2, 305.0),
        "if2_mom_sa_visc": (2, 440.0),
        "if3_prgh_rhs_init": (2, 51.0),
        "if4_prgh_poisson": (2, 39.0),
        "if4_prgh_poisson_pcg": (350, 3100.0),
        "if4_prgh_mg": (181, 865.0),
        "if5_vel_correct": (2, 77.0),
        "if6_two_phase_forces": (3, 59.0),
        "if6_cfl_diag": (3, 72.0),
        "if5_vof_vel_step": (95, 2900.0),
        "if1_plic_advect": (235, 9500.0),
        "if0_sdf_two_level_geom": (4, 12400.0),
        "if0_sdf_two_level_craft_geom": (4, 35700.0),
        "if1a_sdf_cicsam_limiters": (4, 300.0),
        "if1b_sdf_cicsam_advance": (4, 257.0),
        "if2_sdf_mom_sa_predict": (2, 950.0),
        "if2_sdf_mom_les_predict": (2, 845.0),
        "if2_sdf_mom_sst_predict": (2, 1040.0),
        "if3_sdf_prgh_rhs_init": (2, 255.0),
        "if4_sdf_prgh_poisson": (2, 63.0),
        "if4_sdf_prgh_poisson_pcg": (365, 3200.0),
        "if4_sdf_prgh_mg": (181, 865.0),
        "if5_sdf_vel_correct": (2, 85.0),
        "if5_sdf_vof_vel_step": (48, 2250.0),
        "if5_sdf_plic_vof_vel_step": (98, 4200.0),
        "if6_sdf_two_phase_forces": (5, 450.0),
        "if6_sdf_forces_moments": (5, 480.0),
        "if6_sdf_cfl_diag": (3, 75.0),
        "if2_sdf_mom_les_cav_predict": (2, 900.0),
        "if2_sdf_mom_sst_cav_predict": (2, 1100.0),
        "if4_sdf_prgh_poisson_pcg_cav": (365, 3200.0),
        "if4_sdf_prgh_mg_cav": (181, 900.0),
        "if5_sdf_cav_vof_vel_step": (48, 1900.0),
        "if0_sdf_stretched_two_level_geom": (4, 14500.0),
        "if0_sdf_stretched_two_level_craft_geom": (4, 37500.0),
        "if1_sdf_stretched_plic_advect": (120, 9500.0),
        "if2_sdf_stretched_mom_sa_predict": (2, 1060.0),
        "if2_sdf_stretched_mom_les_predict": (2, 1040.0),
        "if2_sdf_stretched_mom_sst_predict": (2, 1260.0),
        "if2_sdf_stretched_mom_sst_visc": (2, 1080.0),
        "if3_sdf_stretched_prgh_rhs_init": (2, 340.0),
        "if4_sdf_stretched_prgh_mg": (181, 865.0),
        "if4_sdf_stretched_prgh_poisson_pcg": (365, 3200.0),
        "if5_sdf_stretched_vel_correct": (2, 115.0),
        "if5_sdf_stretched_vof_vel_step": (32, 1650.0),
        "if5_sdf_stretched_plic_vof_vel_step": (110, 5200.0),
        "if6_sdf_stretched_two_phase_forces": (5, 510.0),
        "if6_sdf_stretched_forces_moments": (5, 520.0),
        "if2_sdf_stretched_mom_sst_apg_predict": (2, 1800.0),
        "if6_sdf_stretched_forces_moments_apg": (5, 1100.0),
        "if2_sdf_mom_sst_trans_predict": (2, 1400.0),
        "if6_sdf_two_phase_forces_trans": (5, 560.0),
        "if6_sdf_forces_moments_trans": (5, 600.0),
        "if2_sdf_stretched_mom_sst_trans_predict": (2, 1650.0),
        "if6_sdf_stretched_two_phase_forces_trans": (5, 620.0),
        "if6_sdf_stretched_forces_moments_trans": (5, 640.0),
        "if0_sdf_stretched_csf_curvature": (12, 700.0),
        "if3_sdf_stretched_prgh_rhs_csf_init": (2, 420.0),
        "if5_sdf_stretched_vel_csf_correct": (2, 160.0),
        "if5_sdf_stretched_vof_vel_csf_step": (32, 1800.0),
        "if5_sdf_stretched_plic_vof_vel_csf_step": (110, 5400.0),
    }
    for prob in problems:
        md, mw = perf_budgets[prob["id"]]
        prob["max_dispatches"] = md
        prob["max_w_dyn"] = mw

    out_path = os.path.join(IF_DIR, "problems.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, indent=2)
    print(f"Wrote {out_path} ({os.path.getsize(out_path):,} bytes, {len(problems)} milestones, closed-tank dMass={m_after - m_before:.2e})!")


if __name__ == "__main__":
    generate_problems()
