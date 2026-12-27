#!/usr/bin/env python3
"""
Generates golden 64-bit oracle verification fixtures (`lam_wave_ib/problems.json`)
for `lam_wave_ib/wave_ib.lay`:
  1. `wave_ib_solve_phi_f64`: full 3D perturbation potential `phi` (verified vs direct NumPy LU)
  2. `wave_ib_forces_f64`: monohull + catamaran `(R_W, F_z, M_y)`
  3. `wave_ib_objective_f64`: `@grad` end-to-end single-solve BiCGSTAB transpose adjoint +
     O(27*N) `scatterAdd` two-level `SDFBrick` pullback `(dPool, dCoarse, dGeom, dPose)`.
"""
from __future__ import annotations

import json
import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from gen_two_level_sdf_fixtures import (
    encode_pose,
    encode_two_level_dims,
    encode_two_level_geom,
    euler_to_quat,
    jint,
    pair,
    q_mul,
    quat_to_rot_transpose,
    rtuple,
    smoothstep_chi,
    vec3,
)
from sdf_brick_py import (
    analytic_wigley_phi_body,
    build_two_level_brick_py,
    sample_two_level_brick_py,
)
from validate_wave_ib import lagrange_d2_3pt, lagrange_d2_4pt, lagrange_d2_central_3pt


def encode_complex(re: float, im: float):
    return pair(float(re), float(im))


def encode_wave_cell_metric(row):
    """Encodes 28-leaf row into right-nested `WaveCellMetric[F64]` JSON."""
    return rtuple(
        vec3(row[0:3]),
        vec3(row[3:6]),
        encode_complex(row[6], row[7]),
        encode_complex(row[8], row[9]),
        encode_complex(row[10], row[11]),
        encode_complex(row[12], row[13]),
        encode_complex(row[14], row[15]),
        encode_complex(row[16], row[17]),
        encode_complex(row[18], row[19]),
        float(row[20]),
        float(row[21]),
        float(row[22]),
        encode_complex(row[23], row[24]),
        float(row[25]),
        float(row[26]),
        jint(int(round(row[27]))),
    )


def encode_wave_flow_cfg(flow: dict):
    return rtuple(
        float(flow["uInf"]),
        float(flow["g"]),
        float(flow["rho"]),
        float(flow["symFactor"]),
        float(flow["epsScale"]),
        float(flow["aMin"]),
        float(flow["diagReg"]),
        jint(flow["bicgMaxIt"]),
    )


def encode_wave_forces(rw: float, rp: float, fz: float, my: float):
    return rtuple(float(rw), float(rp), float(fz), float(my))


def encode_wave_eq_cfg(eq: dict):
    return rtuple(
        float(eq["kHeave"]),
        float(eq["kPitch"]),
        float(eq["kCross"]),
        float(eq["sink0"]),
        float(eq["trim0"]),
        jint(eq["eqMaxIt"]),
    )


def encode_wave_eq_result(sink: float, trim: float, forces):
    return rtuple(float(sink), float(trim), encode_wave_forces(*forces))


def solve_wave_ib_equilibrium_py(dims, rows, flow, brick, cg0, piv0, q0, demi0, eq_cfg, eq_tol):
    """Independent 64-bit NumPy direct-LU fixed-point oracle matching `wave_ib_equilibrium_f64`."""
    kH, kP, kC = eq_cfg["kHeave"], eq_cfg["kPitch"], eq_cfg["kCross"]
    detK = max(kH * kP - kC * kC, 1e-9)
    invDetK = 1.0 / detK
    lScale = max(math.sqrt(kP / max(kH, 1e-9)), 1.0)
    sink = float(eq_cfg["sink0"])
    trim = float(eq_cfg["trim0"])

    def eval_at(s_val, t_val):
        cg_at = (cg0[0], cg0[1], cg0[2] - s_val)
        q_pitch = (math.cos(0.5 * t_val), 0.0, math.sin(0.5 * t_val), 0.0)
        q_at = q_mul(q_pitch, q0)
        rot_t = quat_to_rot_transpose(q_at)
        _, forces, _ = solve_wave_ib_exact_py(dims, rows, flow, brick, cg_at, piv0, rot_t, demi0)
        return forces

    for it in range(int(eq_cfg["eqMaxIt"])):
        forces = eval_at(sink, trim)
        fz, my = forces[2], forces[3]
        rZ = fz + kH * sink + kC * trim
        rM = my - kC * sink - kP * trim
        ds = max(-0.25, min(0.25, (kP * rZ + kC * rM) * invDetK))
        dth = max(-0.15, min(0.15, (-kC * rZ - kH * rM) * invDetK))
        s_next = sink - 0.7 * ds
        th_next = max(-0.4, min(0.4, trim - 0.7 * dth))
        fScale = max(kH * 0.1, abs(fz), 1.0)
        relRes = max(abs(rZ) / fScale, abs(rM) / (fScale * lScale))
        sink, trim = s_next, th_next
        if relRes <= eq_tol:
            break
    return sink, trim, it + 1


def build_compact_stretched_metrics(xc, yc, zc_fl, dx, dy, dz_fl, u_inf: float, g: float, cut_ix: int, dawson_blend: float = 0.25):
    """Builds exact `WaveCellMetric` array matching `wave_ib.lay` with dedicated `z = 0` top plane."""
    zc = np.append(zc_fl, 0.0)
    dz = np.append(dz_fl, dz_fl[-1])
    nx, ny, nz = len(xc), len(yc), len(zc)
    dawson = np.zeros((nx, 5), dtype=np.float64)
    for ix in range(nx):
        if dawson_blend > 0.0 and 3 <= ix < nx - 1:
            cp1, c0c, cm1 = lagrange_d2_central_3pt(xc[ix - 1], xc[ix], xc[ix + 1])
            b0, b1, b2, b3 = lagrange_d2_4pt(xc[ix], xc[ix - 1], xc[ix - 2], xc[ix - 3])
            a = dawson_blend
            dawson[ix] = (
                a * c0c + (1.0 - a) * b0,
                a * cm1 + (1.0 - a) * b1,
                (1.0 - a) * b2,
                (1.0 - a) * b3,
                a * cp1,
            )
        elif ix >= 3:
            b0, b1, b2, b3 = lagrange_d2_4pt(xc[ix], xc[ix - 1], xc[ix - 2], xc[ix - 3])
            dawson[ix] = (b0, b1, b2, b3, 0.0)
        elif ix == 2:
            b0, b1, b2, b3 = lagrange_d2_3pt(xc[ix], xc[ix - 1], xc[ix - 2])
            dawson[ix] = (b0, b1, b2, b3, 0.0)

    inv_k0 = (u_inf * u_inf) / g
    rows = np.zeros((nx, ny, nz, 28), dtype=np.float64)
    for ix in range(nx):
        xi = xc[ix]
        dxi = dx[ix]
        dxm = (xi - xc[ix - 1]) if ix > 0 else dxi
        dxp = (xc[ix + 1] - xi) if ix < nx - 1 else dxi
        inv_2dx = (1.0 / (xc[ix + 1] - xc[ix - 1])) if (0 < ix < nx - 1) else 0.0
        inv_dxm_grad = (1.0 / dxm) if ix == nx - 1 else 0.0
        inv_dxm_sp = (1.0 / dxm) if ix > 0 else 0.0
        inlet = 1.0 if ix == 0 else 0.0
        sp_x = 1.0 if ix == nx - 1 else (0.35 if ix == nx - 2 else 0.0)
        c0, c1, c2, c3, cp1 = dawson[ix]
        cw = 1.0 if ix == cut_ix else 0.0

        for iy in range(ny):
            yj = yc[iy]
            dyj = dy[iy]
            dym = (yj - yc[iy - 1]) if iy > 0 else dyj
            dyp = (yc[iy + 1] - yj) if iy < ny - 1 else dyj
            inv_2dy = (1.0 / (yc[iy + 1] - yc[iy - 1])) if (0 < iy < ny - 1) else 0.0
            sp_y = 0.25 if iy == ny - 1 else 0.0
            sp = min(1.0, sp_x + sp_y)
            fs_col = float(ix * ny + iy)

            for iz in range(nz):
                zk = zc[iz]
                dzk = dz[iz]
                dzm = (zk - zc[iz - 1]) if iz > 0 else dzk
                dzp = (zc[iz + 1] - zk) if iz < nz - 1 else dzk
                inv_2dz = (1.0 / (zc[iz + 1] - zc[iz - 1])) if (0 < iz < nz - 1) else 0.0
                sx = dyj * dzk
                sy = dxi * dzk
                sz = dxi * dyj
                is_fs = (iz == nz - 1)
                if is_fs:
                    # Normalized 2D harmonic-extension weights for hull-waterplane cells (`chi > 0`) on z = 0
                    wx_m = (dyj / dxm) if ix > 0 else 0.0
                    wx_p = (dyj / dxp) if (0 < ix < nx - 1) else 0.0
                    wy_m = (dxi / dym) if (ix > 0 and iy > 0) else 0.0
                    wy_p = (dxi / dyp) if (ix > 0 and iy < ny - 1) else 0.0
                    w_tot = wx_m + wx_p + wy_m + wy_p
                    h_sc = (sz / dzm) / w_tot if w_tot > 0.0 else 0.0
                    tx_m, tx_p, ty_m, ty_p = wx_m * h_sc, wx_p * h_sc, wy_m * h_sc, wy_p * h_sc
                else:
                    tx_m = (sx / dxm) if ix > 0 else 0.0
                    tx_p = (sx / dxp) if (0 < ix < nx - 1) else 0.0
                    ty_m = (sy / dym) if iy > 0 else 0.0
                    ty_p = (sy / dyp) if iy < ny - 1 else 0.0
                tz_m = (sz / dzm) if iz > 0 else 0.0
                tz_p = (sz / dzp) if iz < nz - 1 else 0.0
                fs_m = 1.0 if (is_fs and ix > 0) else 0.0
                sp_mu = 1.2 * math.sqrt(inv_k0) * sp * sz * inv_dxm_sp
                sp_sig = 0.5 * sp * sz
                rb = 1.0 if ((ix + iy + iz) % 2 == 0) else 0.0
                rows[ix, iy, iz] = (
                    xi, yj, zk, dxi, dyj, dzk,
                    tx_m, tx_p, ty_m, ty_p, tz_m, tz_p,
                    inv_2dx, inv_dxm_grad, inv_2dy, inv_2dz,
                    c0, c1, c2, c3, cp1, fs_m, inlet, sp_mu, sp_sig, cw, rb, fs_col,
                )
    return (nx, ny, nz), rows


def solve_wave_ib_exact_py(dims, rows, flow, brick, cg, piv, rot_t, demi):
    """Independent 64-bit NumPy direct-LU oracle matching `lam_wave_ib/wave_ib.lay` 1-to-1."""
    nx, ny, nz = dims
    N = nx * ny * nz
    a_min = flow["aMin"]
    inv_k0 = (flow["uInf"] ** 2) / flow["g"]

    chi = np.zeros(dims, dtype=np.float64)
    n_fine = 0
    n_coarse = 0
    n_smooth = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                r = rows[ix, iy, iz]
                p = (r[0], r[1], r[2])
                eps = flow["epsScale"] * min(r[3], r[4], r[5])
                phi_sdf, _ = sample_two_level_brick_py(brick, cg, piv, rot_t, demi, p)
                c = smoothstep_chi(phi_sdf, eps)
                chi[ix, iy, iz] = c
                if 0.02 < c < 0.98:
                    n_smooth += 1
                # Track fine vs coarse
                dw = (p[0] - cg[0], p[1] - cg[1], p[2] - cg[2])
                r1, r2, r3 = rot_t
                bx = piv[0] + r1[0] * dw[0] + r1[1] * dw[1] + r1[2] * dw[2]
                by = piv[1] + r2[0] * dw[0] + r2[1] * dw[1] + r2[2] * dw[2]
                bz = piv[2] + r3[0] * dw[0] + r3[1] * dw[1] + r3[2] * dw[2]
                sv = brick["sym_value"]
                c1 = (sv - (by - sv)) if by < sv else by
                c2 = c1 - demi
                by_f = (sv - (c2 - sv)) if c2 < sv else c2
                fnx, fny, fnz = brick["fine_dims"]
                fo, fs = brick["fine_origin"], brick["fine_spacing"]
                ux, uy, uz = (bx - fo[0]) / fs[0], (by_f - fo[1]) / fs[1], (bz - fo[2]) / fs[2]
                if 0.0 <= ux <= fnx - 1 and 0.0 <= uy <= fny - 1 and 0.0 <= uz <= fnz - 1:
                    B = brick["block_size"]
                    _, bdy, bdz = brick["block_dims"]
                    ixn = max(0, min(fnx - 1, int(math.floor(ux + 0.5))))
                    iyn = max(0, min(fny - 1, int(math.floor(uy + 0.5))))
                    izn = max(0, min(fnz - 1, int(math.floor(uz + 0.5))))
                    if int(brick["slots"][((ixn // B) * bdy + (iyn // B)) * bdz + (izn // B)]) >= 0:
                        n_fine += 1
                    else:
                        n_coarse += 1
                else:
                    n_coarse += 1

    def face_ap(cL, cR):
        return a_min + (1.0 - a_min) * (1.0 - 0.5 * (cL + cR))

    def idx(i, j, k):
        return (i * ny + j) * nz + k

    A = np.zeros((N, N), dtype=np.float64)
    b = np.zeros(N, dtype=np.float64)

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                r = rows[ix, iy, iz]
                row = idx(ix, iy, iz)
                if r[22] > 0.5:
                    A[row, row] = 1.0
                    b[row] = 0.0
                    continue
                ci = chi[ix, iy, iz]
                cxm = chi[ix - 1, iy, iz] if ix > 0 else 0.0
                cxp = chi[ix + 1, iy, iz] if ix < nx - 1 else 0.0
                cym = chi[ix, iy - 1, iz] if iy > 0 else 0.0
                cyp = chi[ix, iy + 1, iz] if iy < ny - 1 else 0.0
                czm = chi[ix, iy, iz - 1] if iz > 0 else 0.0
                czp = chi[ix, iy, iz + 1] if iz < nz - 1 else 0.0

                fs_m = r[21]
                o0 = 1.0 - ci
                a_open = a_min + (1.0 - a_min) * o0
                gxm = r[6] * (ci if fs_m > 0.5 else face_ap(ci, cxm))
                gxp = r[7] * (ci if fs_m > 0.5 else face_ap(ci, cxp))
                gym = r[8] * (ci if fs_m > 0.5 else face_ap(ci, cym))
                gyp = r[9] * (ci if fs_m > 0.5 else face_ap(ci, cyp))
                gzm = r[10] * (a_open if fs_m > 0.5 else face_ap(ci, czm))
                gzp = r[11] * face_ap(ci, czp)

                d0, d1, d2, d3, dp1 = o0 * r[16], o0 * r[17], o0 * r[18], o0 * r[19], o0 * r[20]

                fs_scale = fs_m * (r[3] * r[4]) * inv_k0
                sp_mu = fs_m * o0 * r[23]
                sp_sig = fs_m * o0 * r[24]
                dreg = flow["diagReg"] * ci * (r[4] * r[5] / r[3] + r[3] * r[5] / r[4] + r[3] * r[4] / r[5])

                A[row, row] += gxm + gxp + gym + gyp + gzm + gzp + fs_scale * d0 + sp_mu + sp_sig + dreg
                if ix > 0:
                    A[row, idx(ix - 1, iy, iz)] += -gxm + fs_scale * d1 - sp_mu
                if ix < nx - 1:
                    A[row, idx(ix + 1, iy, iz)] += -gxp + fs_scale * dp1
                if iy > 0:
                    A[row, idx(ix, iy - 1, iz)] += -gym
                if iy < ny - 1:
                    A[row, idx(ix, iy + 1, iz)] += -gyp
                if iz > 0:
                    A[row, idx(ix, iy, iz - 1)] += -gzm
                if iz < nz - 1:
                    A[row, idx(ix, iy, iz + 1)] += -gzp
                if ix >= 2:
                    A[row, idx(ix - 2, iy, iz)] += fs_scale * d2
                if ix >= 3:
                    A[row, idx(ix - 3, iy, iz)] += fs_scale * d3

                if fs_m <= 0.5:
                    b[row] = flow["uInf"] * (r[4] * r[5]) * (face_ap(ci, cxp) - face_ap(ci, cxm))

    phi_flat = np.linalg.solve(A, b)
    phi = phi_flat.reshape(dims)

    rw = rp = fz = my = 0.0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                r = rows[ix, iy, iz]
                pi = phi[ix, iy, iz]
                pxm = phi[ix - 1, iy, iz] if ix > 0 else 0.0
                pxp = phi[ix + 1, iy, iz] if ix < nx - 1 else 0.0
                pym = phi[ix, iy - 1, iz] if iy > 0 else 0.0
                pyp = phi[ix, iy + 1, iz] if iy < ny - 1 else 0.0
                pzm = phi[ix, iy, iz - 1] if iz > 0 else 0.0
                pzp = phi[ix, iy, iz + 1] if iz < nz - 1 else 0.0
                cxm = chi[ix - 1, iy, iz] if ix > 0 else 0.0
                cxp = chi[ix + 1, iy, iz] if ix < nx - 1 else 0.0
                czm = chi[ix, iy, iz - 1] if iz > 0 else 0.0
                czp = chi[ix, iy, iz + 1] if iz < nz - 1 else 0.0

                fs_m = r[21]
                phi_x = (pxp - pxm) * r[12] + (pi - pxm) * r[13]
                phi_y = (pyp - pym) * r[14]
                phi_z = (pzp - pzm) * r[15] + fs_m * (pi - pzm) * (r[10] / (r[3] * r[4]))
                dchi_dx = (cxp - cxm) * r[12]
                dchi_dz = (czp - czm) * r[15]

                a_open = a_min + (1.0 - a_min) * (1.0 - chi[ix, iy, iz])
                cw = r[25]
                ke = 0.5 * flow["rho"] * (phi_y ** 2 + phi_z ** 2 - phi_x ** 2) * r[4] * r[5] * a_open * (1.0 - fs_m)
                eta = -(flow["uInf"] / flow["g"]) * phi_x
                pe = 0.5 * flow["rho"] * flow["g"] * (eta ** 2) * r[4] * fs_m * a_open
                rw += flow["symFactor"] * cw * (ke + pe)

                dV = r[3] * r[4] * r[5] * (1.0 - fs_m)
                p_lin = -flow["rho"] * flow["uInf"] * phi_x
                p_dyn = p_lin - 0.5 * flow["rho"] * (phi_x ** 2 + phi_y ** 2 + phi_z ** 2)
                rp += flow["symFactor"] * p_lin * dV * dchi_dx
                sc = flow["symFactor"] * p_dyn * dV
                fz += sc * dchi_dz
                my += sc * ((r[2] - cg[2]) * dchi_dx - (r[0] - cg[0]) * dchi_dz)

    return phi_flat, (rw, rp, fz, my), (n_fine, n_coarse, n_smooth)


def make_compact_brick():
    hull_fn = lambda x, y, z: analytic_wigley_phi_body(x, y, z, 1.1, 0.26, 0.18, 0.12, 0.25)
    brick = build_two_level_brick_py(
        exact_fn=hull_fn,
        fine_dims=(4, 3, 3),
        fine_origin=(-0.60, 0.02, -0.28),
        fine_spacing=(0.40, 0.42, 0.42),
        coarse_dims=(3, 3, 3),
        coarse_origin=(-1.05, 0.02, -0.58),
        coarse_spacing=(1.05, 0.72, 0.68),
        block_size=2,
        band=0.02,
        sym_axis=1,
        sym_value=0.02,
    )
    assert int(np.sum(brick["slots"] >= 0)) > 0 and int(np.sum(brick["slots"] < 0)) > 0
    return brick


def build_problems():
    brick = make_compact_brick()

    # --- Problem 1 & 2 Test A: Monohull stretched 6x4x4 grid ---
    xc_a = np.array([-1.25, -0.68, -0.18, 0.34, 0.92, 1.65])
    dx_a = np.array([0.62, 0.52, 0.48, 0.54, 0.64, 0.80])
    yc_a = np.array([0.09, 0.29, 0.58, 1.02])
    dy_a = np.array([0.18, 0.22, 0.34, 0.54])
    zc_a = np.array([-0.52, -0.24, -0.07])
    dz_a = np.array([0.34, 0.22, 0.14])
    flow_a = dict(uInf=1.45, g=9.80665, rho=1025.0, symFactor=2.0, epsScale=1.6, aMin=1e-4, diagReg=0.0, bicgTol=1e-12, bicgMaxIt=200)
    dims_a, rows_a = build_compact_stretched_metrics(xc_a, yc_a, zc_a, dx_a, dy_a, dz_a, flow_a["uInf"], flow_a["g"], cut_ix=4)
    cg_a = (0.02, 0.0, 0.01)
    piv_a = (0.01, 0.0, -0.01)
    q_a = euler_to_quat(0.03, -0.04, 0.02)
    rot_ta = quat_to_rot_transpose(q_a)
    demi_a = 0.0
    phi_a, forces_a, cov_a = solve_wave_ib_exact_py(dims_a, rows_a, flow_a, brick, cg_a, piv_a, rot_ta, demi_a)
    print(f"Test A (mono {dims_a}): R_W={forces_a[0]:.6f} R_p={forces_a[1]:.6f} Fz={forces_a[2]:.6f} My={forces_a[3]:.6f} cov(fine,coarse,smooth)={cov_a}")

    # --- Problem 2 Test B: Catamaran stretched 6x4x4 grid ---
    cg_b = (-0.03, 0.02, -0.01)
    piv_b = (0.01, -0.01, 0.01)
    q_b = euler_to_quat(-0.04, 0.03, -0.05)
    rot_tb = quat_to_rot_transpose(q_b)
    demi_b = 0.34
    phi_b, forces_b, cov_b = solve_wave_ib_exact_py(dims_a, rows_a, flow_a, brick, cg_b, piv_b, rot_tb, demi_b)
    print(f"Test B (cat  {dims_a}): R_W={forces_b[0]:.6f} R_p={forces_b[1]:.6f} Fz={forces_b[2]:.6f} My={forces_b[3]:.6f} cov(fine,coarse,smooth)={cov_b}")

    # --- Problem 2 Test C: Monohull nx=10 (10x2x3 = 60 cells; crosses `nx > 8` -> `m3..m6` + non-zero stride-8 from ix=1) ---
    xc_10 = np.linspace(-1.20, 1.95, 10)
    dx_10 = np.full(10, xc_10[1] - xc_10[0])
    yc_2 = np.array([0.12, 0.56])
    dy_2 = np.array([0.24, 0.64])
    zc_2 = np.array([-0.34, -0.10])
    dz_2 = np.array([0.28, 0.20])
    dims_10, rows_10 = build_compact_stretched_metrics(xc_10, yc_2, zc_2, dx_10, dy_2, dz_2, flow_a["uInf"], flow_a["g"], cut_ix=8)
    _, forces_10, cov_10 = solve_wave_ib_exact_py(dims_10, rows_10, flow_a, brick, cg_a, piv_a, rot_ta, demi_a)
    assert cov_10[2] >= 6 and abs(forces_10[0]) > 1e-4, f"Test C (nx=10) trivial: forces={forces_10} cov={cov_10}"
    print(f"Test C (ks>8  {dims_10}): R_W={forces_10[0]:.6f} R_p={forces_10[1]:.6f} Fz={forces_10[2]:.6f} My={forces_10[3]:.6f} cov={cov_10}")

    # --- Problem 2 Test D: Monohull nx=130 (130x1x2 = 260 cells; crosses `nx > 128` -> `m7..m8` + non-zero stride-128 from ix=1) ---
    # Lean 1D-span + 2-layer grid (`260` cells) with pure 4-pt upwind Dawson (`dawson_blend=0.0`) converges in
    # a handful of BiCGSTAB iterations across all 4 backends (keeps VM `lam check` & CI fast) while directly
    # exercising `m7..m8` assembly and non-zero `stride = 128` propagation from `ix = 1` to `ix = 129`.
    xc_130 = np.linspace(-1.20, 14.28, 130)
    dx_130 = np.full(130, xc_130[1] - xc_130[0])
    yc_130 = np.array([0.12])
    dy_130 = np.array([0.24])
    zc_130 = np.array([-0.14])
    dz_130 = np.array([0.28])
    flow_130 = dict(flow_a, uInf=2.2, epsScale=3.0, bicgTol=1e-11, bicgMaxIt=200)
    dims_130, rows_130 = build_compact_stretched_metrics(
        xc_130, yc_130, zc_130, dx_130, dy_130, dz_130, flow_130["uInf"], flow_130["g"], cut_ix=12, dawson_blend=0.0,
    )
    _, forces_130, cov_130 = solve_wave_ib_exact_py(dims_130, rows_130, flow_130, brick, cg_a, piv_a, rot_ta, demi_a)
    assert cov_130[2] >= 6 and abs(forces_130[0]) > 1e-4, f"Test D (nx=130) trivial: forces={forces_130} cov={cov_130}"
    print(f"Test D (ks>128 {dims_130}): R_W={forces_130[0]:.6f} R_p={forces_130[1]:.6f} Fz={forces_130[2]:.6f} My={forces_130[3]:.6f} cov={cov_130}")

    def pack_base_in(dims, rows, flow, cg, piv, q, demi):
        nx, ny, nz = dims
        fs_map = [jint(f * nz + (nz - 1)) for f in range(nx * ny)]
        return [
            [encode_wave_cell_metric(r) for r in rows.reshape(-1, 28)],
            fs_map,
            rtuple(jint(nx), jint(ny), jint(nz)),
            encode_wave_flow_cfg(flow),
            float(flow["bicgTol"]),
            [float(x) for x in brick["pool_f64"]],
            [jint(int(s)) for s in brick["slots"]],
            [float(x) for x in brick["coarse_f64"]],
            encode_two_level_dims(brick),
            encode_two_level_geom(brick, as_f32=False),
            encode_pose(cg, piv, q, demi, as_f32=False),
        ]

    # --- Problem 3: @grad wave_ib_objective_f64 (compact 5x3x4 = 60 cells, smooth everywhere for G4 FD!) ---
    xc_g = np.array([-0.88, -0.34, 0.16, 0.72, 1.38])
    dx_g = np.array([0.56, 0.50, 0.52, 0.60, 0.72])
    yc_g = np.array([0.12, 0.42, 0.88])
    dy_g = np.array([0.24, 0.36, 0.56])
    zc_g = np.array([-0.46, -0.22, -0.06])
    dz_g = np.array([0.28, 0.20, 0.12])
    # Wide epsScale and well-conditioned aMin/diagReg so smoothstep chi stays strictly away from
    # clamp corners and BiCGSTAB reaches <1e-14 VM-vs-C parity across all VJP coordinates.
    flow_g = dict(uInf=1.55, g=9.80665, rho=1025.0, symFactor=2.0, epsScale=8.5, aMin=0.02, diagReg=0.01, bicgTol=1e-14, bicgMaxIt=200)
    dims_g, rows_g = build_compact_stretched_metrics(xc_g, yc_g, zc_g, dx_g, dy_g, dz_g, flow_g["uInf"], flow_g["g"], cut_ix=3)
    cg_g = (0.03, -0.02, 0.01)
    piv_g = (0.01, 0.01, -0.01)
    q_g = euler_to_quat(0.04, -0.03, 0.05)
    rot_tg = quat_to_rot_transpose(q_g)
    demi_g = 0.32
    _, forces_g, cov_g = solve_wave_ib_exact_py(dims_g, rows_g, flow_g, brick, cg_g, piv_g, rot_tg, demi_g)
    assert cov_g[0] >= 4 and cov_g[1] >= 4 and cov_g[2] >= 20, f"grad grid coverage too low: {cov_g}"
    w_rp, w_fz, w_my = 0.35, 0.15, 0.25
    obj_g = forces_g[0] + w_rp * forces_g[1] + w_fz * forces_g[2] + w_my * forces_g[3]
    print(f"Grad test ({dims_g}): obj={obj_g:.9f} (R_W={forces_g[0]:.6f}, R_p={forces_g[1]:.6f}, Fz={forces_g[2]:.6f}, My={forces_g[3]:.6f}) cov={cov_g}")

    # --- Problem 4: @grad wave_ib_equilibrium_f64 (coupled 2-DOF sinkage-trim via Solver.converge + IFT @grad) ---
    # Compact 4x3x4 = 48-cell grid so exhaustive G4 central-FD across all active coords runs fast.
    xc_e = np.array([-0.82, -0.22, 0.42, 1.18])
    dx_e = np.array([0.60, 0.56, 0.64, 0.80])
    dims_e, rows_e = build_compact_stretched_metrics(xc_e, yc_g, zc_g, dx_e, dy_g, dz_g, flow_g["uInf"], flow_g["g"], cut_ix=2)
    eq_cfg_g = dict(kHeave=12000.0, kPitch=9000.0, kCross=800.0, sink0=0.0, trim0=0.0, eqMaxIt=40)
    eq_tol_g = 1e-11
    sink_eq, trim_eq, eq_iters = solve_wave_ib_equilibrium_py(
        dims_e, rows_e, flow_g, brick, cg_g, piv_g, q_g, demi_g, eq_cfg_g, eq_tol_g
    )
    print(f"Eq test   ({dims_e}): iters={eq_iters} sink={sink_eq:+.8f} m trim={trim_eq:+.8f} rad")

    return [
        {
            "id": "wave_ib_solve_phi_f64",
            "tol": 1e-10,
            "max_dispatches": 960,
            "max_w_dyn": 19500.0,
            "tests": [{
                "in": pack_base_in(dims_a, rows_a, flow_a, cg_a, piv_a, q_a, demi_a),
                "out": [float(x) for x in phi_a],
            }],
        },
        {
            "id": "wave_ib_forces_f64",
            "tol": 1e-10,
            "max_dispatches": 5600,
            "max_w_dyn": 48500.0,
            "tests": [
                {
                    "in": pack_base_in(dims_a, rows_a, flow_a, cg_a, piv_a, q_a, demi_a),
                    "out": encode_wave_forces(*forces_a),
                },
                {
                    "in": pack_base_in(dims_a, rows_a, flow_a, cg_b, piv_b, q_b, demi_b),
                    "out": encode_wave_forces(*forces_b),
                },
                {
                    "in": pack_base_in(dims_10, rows_10, flow_a, cg_a, piv_a, q_a, demi_a),
                    "out": encode_wave_forces(*forces_10),
                },
                {
                    "in": pack_base_in(dims_130, rows_130, flow_130, cg_a, piv_a, q_a, demi_a),
                    "out": encode_wave_forces(*forces_130),
                },
            ],
        },
        {
            "id": "wave_ib_objective_f64",
            "tol": 1e-10,
            "max_dispatches": 1280,
            "max_w_dyn": 6950.0,
            # Exclude only non-differentiable Krylov convergence tolerance `bicgTol` (slot 4) from FD perturbation
            # (perturbing 1e-14 by -1e-6 hits FAULT_DOMAIN); all other float coordinates remain active.
            "grad_active": [True, True, True, True, False, True, True, True, True, True, True, True, True, True],
            "tests": [{
                "in": pack_base_in(dims_g, rows_g, flow_g, cg_g, piv_g, q_g, demi_g) + [w_rp, w_fz, w_my],
                "out": float(obj_g),
            }],
        },
        {
            "id": "wave_ib_equilibrium_f64",
            "tol": 1e-9,
            "max_dispatches": 5500,
            "max_w_dyn": 24000.0,
            # Exclude non-differentiable solver tolerances `bicgTol` (slot 4) and `eqTol` (slot 12) from FD perturbation.
            "grad_active": [True, True, True, True, False, True, True, True, True, True, True, True, False],
            "tests": [{
                "in": pack_base_in(dims_e, rows_e, flow_g, cg_g, piv_g, q_g, demi_g) + [encode_wave_eq_cfg(eq_cfg_g), eq_tol_g],
                "out": pair(float(sink_eq), float(trim_eq)),
            }],
        },
    ]


def main() -> int:
    out_path = os.path.join(ROOT, "archive", "lam_wave_ib", "problems.json")
    probs = build_problems()
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(probs, f)
    print(f"Wrote {len(probs)} problems to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
