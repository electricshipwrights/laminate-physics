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


def gcibm_interp_fluid8_vec3_with_nb_py(u000, u100, u010, u001, u110, u101, u011, u111,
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
    w_nb = w100 + w010 + w001 + w110 + w101 + w011 + w111
    w000_eff = w000 if (w000 + w_nb) > 1.0e-6 else 1.0
    inv_w = 1.0 / (w000_eff + w_nb)
    u_ip = [
        (u000[j] * w000_eff + u100[j] * w100 + u010[j] * w010 + u001[j] * w001 +
         u110[j] * w110 + u101[j] * w101 + u011[j] * w011 + u111[j] * w111) * inv_w
        for j in range(3)
    ]
    return u_ip, (w_nb > 1.0e-6)


def gcibm_interp_fluid8_vec3_py(u000, u100, u010, u001, u110, u101, u011, u111,
                                ok100, ok010, ok001, ok110, ok101, ok011, ok111, off):
    return gcibm_interp_fluid8_vec3_with_nb_py(
        u000, u100, u010, u001, u110, u101, u011, u111,
        ok100, ok010, ok001, ok110, ok101, ok011, ok111, off,
    )[0]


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
    def _same_ph(nb):
        return (nb[0] > 0.1) if (c[0] > 0.1) else (nb[0] < 0.9)
    ok100 = (sdf_is_p_active_py(xp) and _same_ph(xp) and c[12] > 0.0) if sx_pos else (sdf_is_p_active_py(xm) and _same_ph(xm) and xm[12] > 0.0)
    ok010 = (sdf_is_p_active_py(yp) and _same_ph(yp) and c[13] > 0.0) if sy_pos else (sdf_is_p_active_py(ym) and _same_ph(ym) and ym[13] > 0.0)
    ok001 = (sdf_is_p_active_py(zp) and _same_ph(zp) and c[14] > 0.0) if sz_pos else (sdf_is_p_active_py(zm) and _same_ph(zm) and zm[14] > 0.0)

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
    ok110 = need_xy and sdf_is_p_active_py(c110) and _same_ph(c110) and ((ok100 and op100_110) or (ok010 and op010_110))

    op100_101 = (c100[14] > 0.0) if sz_pos else (c101[14] > 0.0)
    op001_101 = (c001[12] > 0.0) if sx_pos else (c101[12] > 0.0)
    ok101 = need_xz and sdf_is_p_active_py(c101) and _same_ph(c101) and ((ok100 and op100_101) or (ok001 and op001_101))

    op010_011 = (c010[14] > 0.0) if sz_pos else (c011[14] > 0.0)
    op001_011 = (c001[13] > 0.0) if sy_pos else (c011[13] > 0.0)
    ok011 = need_yz and sdf_is_p_active_py(c011) and _same_ph(c011) and ((ok010 and op010_011) or (ok001 and op001_011))

    op110_111 = (c110[14] > 0.0) if sz_pos else (c111[14] > 0.0)
    op101_111 = (c101[13] > 0.0) if sy_pos else (c111[13] > 0.0)
    op011_111 = (c011[12] > 0.0) if sx_pos else (c111[12] > 0.0)
    ok111 = need_xyz and sdf_is_p_active_py(c111) and _same_ph(c111) and ((ok110 and op110_111) or (ok101 and op101_111) or (ok011 and op011_111))

    return gcibm_interp_fluid8_vec3_with_nb_py(
        c[6:9], c100[6:9], c010[6:9], c001[6:9], c110[6:9], c101[6:9], c011[6:9], c111[6:9],
        ok100, ok010, ok001, ok110, ok101, ok011, ok111, off,
    )


def gcibm_ghost_vel_py(u_ip, u_w, n_hat, alpha_n, slip=1.0):
    u_rel = [u_ip[j] - u_w[j] for j in range(3)]
    u_n = u_rel[0] * n_hat[0] + u_rel[1] * n_hat[1] + u_rel[2] * n_hat[2]
    u_t = [u_rel[j] - n_hat[j] * u_n for j in range(3)]
    alpha_t = alpha_n + (1.0 - alpha_n) * slip
    return [u_w[j] + n_hat[j] * (alpha_n * u_n) + u_t[j] * alpha_t for j in range(3)]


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
    w_q = clamp_py(1.0 - max(0.0, co_f - 0.65) * 2.5, 0.0, 1.0)
    s = 1.0 if d_up >= 0.0 else -1.0
    a = s * d_up
    b = max(0.0, s * d_dn)
    q_tvd = q_d + w_f * s * min(a, b, 0.25 * (a + b))
    q_quick_raw = q_d + w_q * (0.375 * d_dn + 0.125 * d_up)
    q_lo = min(q_l, q_r)
    q_hi = max(q_l, q_r)
    q_quick = clamp_py(q_quick_raw, q_lo, q_hi)
    return lerp_py(q_tvd, q_quick, w_quick)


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


def generate_problems():
    os.makedirs(IF_DIR, exist_ok=True)
    problems = []

    # =========================================================================
    # Rectilinear Stretched-Grid Sharp-GCIBM SDF Milestones (`if0..if6_sdf_stretched_*`)
    # =========================================================================
    s1_raw, s1_dims, s1_cfg = make_sdf_fixture_grid(303, towing=False)
    s1_cfg = (0.020, s1_cfg[1], s1_cfg[2], 1.0, s1_cfg[4], s1_cfg[5])

    s2_grid, s2_dims, s2_cfg = make_sdf_fixture_grid(404, towing=True)
    s2_cfg = (0.012, s2_cfg[1], s2_cfg[2], 0.65, s2_cfg[4], s2_cfg[5])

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

    bk, foils4, pose = make_test_brick_and_craft()
    g0_dims = (5, 4, 4)
    g0_origin = (-0.28, -0.22, -0.26)
    g0_in, _, _ = make_sdf_fixture_grid(505, towing=True)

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
        "if2_sdf_stretched_mom_les_predict": (2, 1850.0),
        "if2_sdf_stretched_mom_sst_predict": (2, 2000.0),
        "if3_sdf_stretched_prgh_rhs_init": (2, 340.0),
        "if4_sdf_stretched_prgh_mg": (181, 865.0),
        "if4_sdf_stretched_prgh_poisson_pcg": (365, 3200.0),
        "if5_sdf_stretched_vel_correct": (2, 115.0),
        "if5_sdf_stretched_plic_vof_vel_step": (110, 5200.0),
        "if6_sdf_stretched_two_phase_forces": (5, 520.0),
        "if6_sdf_stretched_forces_moments": (5, 520.0),
    }
    for prob in problems:
        md, mw = perf_budgets[prob["id"]]
        prob["max_dispatches"] = md
        prob["max_w_dyn"] = mw

    out_path = os.path.join(IF_DIR, "problems.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, indent=2)
    print(f"Wrote {out_path} ({os.path.getsize(out_path):,} bytes, {len(problems)} milestones)!")


if __name__ == "__main__":
    generate_problems()
