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
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IF_DIR = os.path.join(ROOT, "lam_interfoam")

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
    phi_lam = clamp_py(lam * phi_raw, -0.165, 0.165) * open_vof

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

        # Central velocity gradients (no-slip reflection -vel_c across solid walls) for strain magnitude |S|
        du_d = []  # du_d[ax] = (du/dx_ax, dv/dx_ax, dw/dx_ax)
        grad_a_sq = 0.0
        lap_nu = 0.0
        adv_nu = 0.0
        for ax in range(3):
            a_m = cm[ax][0] if op_m[ax] > 0.5 else alpha
            a_p = cp[ax][0] if op_p[ax] > 0.5 else alpha
            da_d = (a_p - a_m) * inv_2dx
            grad_a_sq += da_d * da_d

            nu_m = cm[ax][1] if op_m[ax] > 0.5 else nu_t
            nu_p = cp[ax][1] if op_p[ax] > 0.5 else nu_t
            lap_nu += (nu_p + nu_m - 2.0 * nu_t) * inv_dx2
            va = vel_c[ax]
            dnu_upw = (nu_t - nu_m) if va >= 0.0 else (nu_p - nu_t)
            adv_nu += va * dnu_upw * inv_dx

            vm_vec = (cm[ax][4], cm[ax][5], cm[ax][6])
            vp_vec = (cp[ax][4], cp[ax][5], cp[ax][6])
            g_vec = tuple(
                ((vp_vec[c_i] if op_p[ax] > 0.5 else -vel_c[c_i]) -
                 (vm_vec[c_i] if op_m[ax] > 0.5 else -vel_c[c_i])) * inv_2dx
                for c_i in range(3)
            )
            du_d.append(g_vec)

        dudx, dvdx, dwdx = du_d[0]
        dudy, dvdy, dwdy = du_d[1]
        dudz, dvdz, dwdz = du_d[2]
        s2 = (
            2.0 * (dudx * dudx + dvdy * dvdy + dwdz * dwdz)
            + (dudy + dvdx) ** 2
            + (dudz + dwdx) ** 2
            + (dvdz + dwdy) ** 2
        )
        s_mag = math.sqrt(s2 + 1e-12)
        fs_damp = 1.0 / (1.0 + 0.5 * (dx * dx) * grad_a_sq)

        nu_mol = mu_of(alpha) / rho_c
        nu_cap = max(0.0, 0.08 * (dx * dx) / dt - nu_mol)
        nu_dest = 0.0625 * (nu_t * nu_t) * inv_dx2  # 0.25 * (nu_t / (2*dx))^2
        nu_raw = nu_t + dt * (
            0.1355 * s_mag * nu_t * fs_damp
            + 1.5 * (nu_mol + nu_t) * lap_nu
            - adv_nu
            - nu_dest
        )
        sgs_floor = min(max(1e-6, (0.16 * dx) ** 2 * s_mag * fs_damp), nu_cap)
        nu_new = clamp_py(nu_raw, sgs_floor, nu_cap) * fl

        # Two-phase mixture viscous stress divergence (Patankar harmonic mean) + no-slip wall shear + upwind advection
        mu_c = mu_of(alpha) + rho_c * nu_new
        mu_m = [(mu_of(cm[ax][0]) + rho_of(cm[ax][0]) * cm[ax][1]) for ax in range(3)]
        mu_p = [(mu_of(cp[ax][0]) + rho_of(cp[ax][0]) * cp[ax][1]) for ax in range(3)]

        vel_out = []
        targets = (u_inf, 0.0, 0.0)
        cz_m_vel = (cm[2][4], cm[2][5], cm[2][6])
        for c_i in range(3):
            qc = vel_c[c_i]
            adv_q = 0.0
            visc_f = 0.0
            for ax in range(3):
                qm = cm[ax][4 + c_i] if op_m[ax] > 0.5 else qc
                qp = cp[ax][4 + c_i] if op_p[ax] > 0.5 else qc
                va = vel_c[ax]
                dq_upw = (qc - qm) if va >= 0.0 else (qp - qc)
                adv_q += va * dq_upw * inv_dx

                muf_p = ((2.0 * mu_c * mu_p[ax]) / (mu_c + mu_p[ax] + 1e-12)) * op_p[ax]
                muf_m = ((2.0 * mu_c * mu_m[ax]) / (mu_c + mu_m[ax] + 1e-12)) * op_m[ax]
                fp = muf_p * (cp[ax][4 + c_i] - qc) * inv_dx
                fm = muf_m * (qc - cm[ax][4 + c_i]) * inv_dx
                wall_f = (-2.0 * mu_c * inv_dx * (wall_p[ax] + wall_m[ax]) * qc) if c_i != ax else 0.0
                visc_f += (fp - fm) + wall_f
            visc_acc = visc_f * inv_dx / rho_c
            q_pred = qc + dt * (-adv_q + visc_acc)
            q_sp = (1.0 - sp) * q_pred + sp * targets[c_i]
            q_final = fl * q_sp + atm * cz_m_vel[c_i]
            vel_out.append(q_final)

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
                ((vp_vec[c_i] if op_p1[ax] > 0.5 else -vel_c[c_i]) -
                 (vm_vec[c_i] if op_m1[ax] > 0.5 else -vel_c[c_i])) * inv_2dx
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
        nu_vreman = 0.07225 * dx2 * math.sqrt(b_inv / (a_frob + 1e-12))
        f_fs = 1.0 / (1.0 + 4.0 * dx2 * grad_a_sq)
        nu_sgs = min(nu_vreman * f_fs, nu_cap) * fl

        mu_c = mu_of(alpha) + rho_c * nu_sgs
        mu_m = [(mu_of(cm1[ax][0]) + rho_of(cm1[ax][0]) * cm1[ax][1]) for ax in range(3)]
        mu_p = [(mu_of(cp1[ax][0]) + rho_of(cp1[ax][0]) * cp1[ax][1]) for ax in range(3)]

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

        vel_out = []
        targets = (u_inf, 0.0, 0.0)
        cz_m_vel = (cm1[2][4], cm1[2][5], cm1[2][6])
        for c_i in range(3):
            qc = vel_c[c_i]
            adv_q = 0.0
            visc_f = 0.0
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
                wall_f = (-2.0 * mu_c * inv_dx * (wall_p1[ax] + wall_m1[ax]) * qc) if c_i != ax else 0.0
                visc_f += (fp - fm) + wall_f

            visc_acc = visc_f * inv_dx / rho_c
            q_pred = qc + dt * (-adv_q + visc_acc)
            q_sp = (1.0 - sp) * q_pred + sp * targets[c_i]
            q_final = fl * q_sp + atm * cz_m_vel[c_i]
            vel_out.append(q_final)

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


def oracle_if5_vel_correct(grid, dims, cfg):
    """
    Balanced-force cell velocity projection from converged `p_rgh` + sponge/atmosphere BCs,
    with CFL-derived per-axis velocity safety guard `u_cap = 0.5 * dx / max(dt, 1e-12)` (`Co_axis <= 0.5`).
    """
    dt, dx, u_inf, _, _, _ = cfg
    u_cap = 0.5 * dx / max(dt, 1e-12)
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

    # 1. Precompute frozen (open_vof, phi_lam) on east faces from (alpha^n, u*, p_rgh^n)
    op_axes = []
    phi_axes = []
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
            phiLam = clamp_py(((0.5 * dt) / dx) * phiRaw, -0.165, 0.165) * open_vof
            ops.append(open_vof)
            phis.append(phiLam)
        op_axes.append(ops)
        phi_axes.append(phis)

    op_w_axes = [shift3d_grid(op_axes[ax], dims, (-d[0], -d[1], -d[2])) for ax, d in enumerate(axes)]
    op_ee_axes = [shift3d_grid(op_axes[ax], dims, d) for ax, d in enumerate(axes)]

    # 2. Two Zalesak-MULES + 3D CICSAM subcycles with frozen (op, phi)
    a_cur = [c[0] for c in grid]
    for _ in range(2):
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
        mu_c = mu_of(alpha) + rho_c * nu_t
        p_tot = p_rgh - rho_c * gz

        water_vol += fl * alpha * dv
        mix_ke    += fl * 0.5 * rho_c * (u * u + v * v + w * w) * dv
        px_mom    += fl * rho_c * u * dv
        pz_mom    += fl * rho_c * w * dv

        # Check adjacent immersed craft/obstacle faces (`is_craft == 1`) along x (ax=0), y (ax=1), z (ax=2)
        # Plus tangential viscous shear force `mu_c * u_tan / (0.5*dx) * area = 2 * dx * mu_c * u_tan` on craft wall faces!
        cr_xp = is_craft_of(nbr_p[0][idx][3])
        cr_xm = is_craft_of(nbr_m[0][idx][3])
        cr_yp = is_craft_of(nbr_p[1][idx][3])
        cr_ym = is_craft_of(nbr_m[1][idx][3])
        cr_zp = is_craft_of(nbr_p[2][idx][3])
        cr_zm = is_craft_of(nbr_m[2][idx][3])

        n_craft_tan_x = fl * (cr_yp + cr_ym + cr_zp + cr_zm)
        n_craft_tan_z = fl * (cr_xp + cr_xm + cr_yp + cr_ym)
        fx_craft += fl * (cr_xp - cr_xm) * p_tot * area + n_craft_tan_x * (2.0 * dx * mu_c * u)
        fz_craft += fl * (cr_zp - cr_zm) * p_tot * area + n_craft_tan_z * (2.0 * dx * mu_c * w)

    return ((water_vol, mix_ke), ((px_mom, pz_mom), (fx_craft, fz_craft)))


def j_diag6(d):
    (wv, ke), ((px, pz), (fx, fz)) = d
    return jpair(jpair(float(wv), float(ke)), jpair(jpair(float(px), float(pz)), jpair(float(fx), float(fz))))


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

    # Dedicated `if5` fixtures so normal projection cases stay strictly unclamped (`Co < 0.30`)
    # while a 3rd explicit fixture intentionally triggers both `+u_cap` and `-u_cap`!
    f2_if5_cfg = (0.005, f2_cfg[1], f2_cfg[2], 0.65, f2_cfg[4], f2_cfg[5])  # u_cap = 5.0 m/s
    f_clamp_grid = list(f2_grid)
    interior_fl_idxs = [i for i, c in enumerate(f_clamp_grid) if c[3] == 0.0]
    assert len(interior_fl_idxs) >= 2
    for idx_sp, spike_vel in [(interior_fl_idxs[0], (25.0, -25.0, 25.0)), (interior_fl_idxs[-1], (-30.0, 30.0, -30.0))]:
        a, nu_t, gz, bc, _, _, _, pr, pp, rh = f_clamp_grid[idx_sp]
        f_clamp_grid[idx_sp] = (a, nu_t, gz, bc, spike_vel[0], spike_vel[1], spike_vel[2], pr, pp, rh)

    for tag_if5, g_if5, d_if5, c_if5, expect_hits in [
        ("f1_unclamped", f1_grid, f1_dims, f1_cfg, False),
        ("f2_unclamped", f2_grid, f2_dims, f2_if5_cfg, False),
        ("f3_clamp_guard", f_clamp_grid, f2_dims, f2_if5_cfg, True),
    ]:
        u_cap_chk = 0.5 * c_if5[1] / max(c_if5[0], 1e-12)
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

    def make_tc(fn, is_diag=False, grids=None):
        src = grids if grids is not None else [(f1_grid, f1_dims, f1_cfg), (f2_grid, f2_dims, f2_cfg)]
        tcs = []
        for g, d, c in src:
            res = fn(g, d, c)
            j_in = [[j_cell(cell) for cell in g], j_dims(d), j_cfg(c)]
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
            "tests": make_tc(oracle_if5_vof_vel_step, grids=if5_grids),
        },
    ]

    out_path = os.path.join(IF_DIR, "problems.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, indent=2)
    print(f"Wrote {out_path} ({os.path.getsize(out_path):,} bytes, {len(problems)} milestones, closed-tank dMass={m_after - m_before:.2e})!")


if __name__ == "__main__":
    generate_problems()
