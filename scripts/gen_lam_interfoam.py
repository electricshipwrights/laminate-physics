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


def _cicsam_nvd_flux_py(a_l, a_r, a_ll, a_rr, gsq_l, gsq_r, phi_lam, w_cic):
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
    return f_upw, (s_ph * s_up) * lerp_py(mag_vl, mag_cic, w_cic)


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
    return _cicsam_nvd_flux_py(a_l, a_r, a_ll, a_rr, gsq_l, gsq_r, phi_lam, clamp_py(c_alpha, 0.0, 1.0))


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


def sdf_cell_vol_frac_py(chi):
    return 1.0


def sdf_is_fluid_py(c):
    return c[3] > -0.5 and c[4] > 0.0


def sdf_is_p_active_py(c):
    return sdf_is_fluid_py(c) or c[3] < -1.75


def sdf_face_open_bin_py(nb, op_geom):
    return 1.0 if (sdf_is_p_active_py(nb) and op_geom > 0.0) else 0.0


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


def _spalding_solve_u_plus_py(u_tan, y_wall, nu_mol, kappa=0.41, inv_e=1.0 / 9.8):
    e_val = 1.0 / inv_e
    inv_k = 1.0 / kappa
    nu_safe = max(nu_mol, 1e-12)
    y_safe = max(y_wall, 1e-12)
    rey = (max(u_tan, 0.0) * y_safe) / nu_safe
    if rey <= 0.0:
        return 0.0, nu_safe, y_safe
    u_visc = math.sqrt(rey)
    u_rough = max(1.0, inv_k * math.log(1.0 + e_val * rey * 0.05))
    u_log = max(1.0, inv_k * math.log(1.0 + e_val * (rey / u_rough)))
    u_plus = min(u_visc, u_log)
    for _ in range(6):
        yp, dyp, _ = spalding_yplus_deriv_py(u_plus, kappa, inv_e)
        u_plus = clamp_py(u_plus - (u_plus * yp - rey) / max(yp + u_plus * dyp, 1e-12), 0.0, 60.0)
    return u_plus, nu_safe, y_safe


def spalding_wall_law_py(u_tan, y_wall, nu_mol, kappa=0.41, inv_e=1.0 / 9.8):
    u_plus, nu_safe, y_safe = _spalding_solve_u_plus_py(u_tan, y_wall, nu_mol, kappa, inv_e)
    y_plus, _, exc = spalding_yplus_deriv_py(u_plus, kappa, inv_e)
    u_tau = (nu_safe * y_plus) / y_safe
    nu_t_wall = (nu_safe * (inv_e * exc) / max(u_plus, 1e-12)) if u_plus > 1e-12 else 0.0
    return u_tau, nu_t_wall


def spalding_slip_frac_py(u_tan, y_wall, nu_mol, kappa=0.41, inv_e=1.0 / 9.8):
    if u_tan <= 0.0:
        return 0.0
    u_plus, _, _ = _spalding_solve_u_plus_py(u_tan, y_wall, nu_mol, kappa, inv_e)
    _, _, exc = spalding_yplus_deriv_py(u_plus, kappa, inv_e)
    ie_exc = inv_e * exc
    ku = min(kappa * u_plus, 25.0)
    ku4_over_6e = (inv_e / 6.0) * (ku ** 4)
    num = max(0.0, (ku - 1.0) * ie_exc + ku4_over_6e)
    den = u_plus + ku * ie_exc + ku4_over_6e
    return 0.0 if den <= 1e-12 else clamp_py(num / den, 0.0, 1.0)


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


def if_sdf_gcibm_prep_py(grid, dims, idx, c, cm1, cp1, phi2_m, phi2_p, dx, need_probe=True):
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
    nu_mol_c = mu_of(c[0]) / rho_of(c[0])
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
        off, alpha_n, d_ip = gcibm_ghost_mirror_py(phi_c, dx, rx, ry, rz, n_hat, 0.25)
        u_ip, _ = if_sdf_interp_fluid8_py(grid, dims, idx, c, cm1, cp1, off)
        if need_probe:
            un = u_ip[0] * n_hat[0] + u_ip[1] * n_hat[1] + u_ip[2] * n_hat[2]
            ut_sq = (u_ip[0] - n_hat[0] * un) ** 2 + (u_ip[1] - n_hat[1] * un) ** 2 + (u_ip[2] - n_hat[2] * un) ** 2
            sf = spalding_slip_frac_py(math.sqrt(ut_sq), d_ip * dx, nu_mol_c)
        else:
            sf = 1.0
        return gcibm_ghost_vel_py(u_ip, [0.0, 0.0, 0.0], n_hat, alpha_n, sf)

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


def cav_reboud_factor_py(alpha_l, rho_l, rho_v):
    a = clamp_py(alpha_l, 0.0, 1.0)
    a2 = a * a
    a4 = a2 * a2
    a10 = a4 * a4 * a2
    rho = max(a * rho_l + (1.0 - a) * rho_v, rho_v)
    f_rho = rho_v + a10 * max(rho_l - rho_v, 0.0)
    return clamp_py(f_rho / rho, 0.0, 1.0)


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
        n_hat, _, u_m_eff, u_p_eff, _ = if_sdf_gcibm_prep_py(grid, dims, idx, c, cm1, cp1, phi2_m, phi2_p, dx, need_probe=False)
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

    problems = []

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

    bk, foils4, pose = make_test_brick_and_craft()
    g0_dims = (5, 4, 4)
    g0_origin = (-0.28, -0.22, -0.26)
    g0_in, _, _ = make_sdf_fixture_grid(505, towing=True)

    # =========================================================================
    # Rectilinear Stretched-Grid Sharp-GCIBM SDF Milestones (`if0..if6_sdf_stretched_*`)
    # =========================================================================
    _kw_s2 = [(0.005 + 0.002 * ((i * 7) % 5), 25.0 + 15.0 * ((i * 3) % 7)) for i in range(len(s2_grid))]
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
        "spalding_slip_frac_py": spalding_slip_frac_py,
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
    ])

    perf_budgets = {
        "if0_sdf_stretched_two_level_geom": (4, 14500.0),
        "if0_sdf_stretched_two_level_craft_geom": (4, 37500.0),
        "if2_sdf_stretched_mom_les_predict": (2, 1040.0),
        "if2_sdf_stretched_mom_sst_predict": (2, 1260.0),
        "if3_sdf_stretched_prgh_rhs_init": (2, 340.0),
        "if4_sdf_stretched_prgh_mg": (181, 865.0),
        "if4_sdf_stretched_prgh_poisson_pcg": (365, 3200.0),
        "if5_sdf_stretched_vel_correct": (2, 115.0),
        "if5_sdf_stretched_plic_vof_vel_step": (110, 5200.0),
        "if6_sdf_stretched_two_phase_forces": (5, 510.0),
        "if6_sdf_stretched_forces_moments": (5, 520.0),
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
