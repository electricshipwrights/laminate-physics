#!/usr/bin/env python3
"""
Generates golden verification fixtures for:
  - `lam_seakeeping/problems.json`: `sk0_sdf_two_level_hull` and `@grad sk_evolve_two_level_fsi_f64`
  - `lam_vof/problems.json`: `@grad vof3_evolve_two_level_f64`

Idempotent: updates/appends only these problem IDs while preserving all existing tests.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from sdf_brick_py import (
    analytic_wigley_phi_body,
    build_two_level_brick_py,
    sample_two_level_brick_py,
)
from gen_two_level_sdf_fixtures import (
    encode_pose,
    encode_two_level_dims,
    encode_two_level_geom,
    euler_to_quat,
    jint,
    quat_to_rot_transpose,
    rtuple,
    smoothstep_chi,
    vec3,
)

SK_NEW_IDS = {"sk0_sdf_two_level_hull", "sk_evolve_two_level_fsi_f64"}
VOF_NEW_IDS = {"vof3_evolve_two_level_f64"}


def unpack_vec3(v):
    return (float(v["pair"][0]), float(v["pair"][1]["pair"][0]), float(v["pair"][1]["pair"][1]))


def unpack_complex(c):
    return (float(c["pair"][0]), float(c["pair"][1]))


def shift3d_periodic(arr: np.ndarray, dx: int, dy: int, dz: int) -> np.ndarray:
    """Matches Laminate `shift3d(dims, (dx, dy, dz), Halo.Periodic)`: reads `(x+dx, y+dy, z+dz)`."""
    return np.roll(np.roll(np.roll(arr, -dx, axis=0), -dy, axis=1), -dz, axis=2)


def cut_laplacian_3d(f: np.ndarray, chi: np.ndarray, inv_dx2: float) -> np.ndarray:
    fxm = shift3d_periodic(f, -1, 0, 0)
    fxp = shift3d_periodic(f, 1, 0, 0)
    fym = shift3d_periodic(f, 0, -1, 0)
    fyp = shift3d_periodic(f, 0, 1, 0)
    fzm = shift3d_periodic(f, 0, 0, -1)
    fzp = shift3d_periodic(f, 0, 0, 1)
    cxm = shift3d_periodic(chi, -1, 0, 0)
    cxp = shift3d_periodic(chi, 1, 0, 0)
    cym = shift3d_periodic(chi, 0, -1, 0)
    cyp = shift3d_periodic(chi, 0, 1, 0)
    czm = shift3d_periodic(chi, 0, 0, -1)
    czp = shift3d_periodic(chi, 0, 0, 1)
    axm = 1.0 - 0.5 * (chi + cxm)
    axp = 1.0 - 0.5 * (chi + cxp)
    aym = 1.0 - 0.5 * (chi + cym)
    ayp = 1.0 - 0.5 * (chi + cyp)
    azm = 1.0 - 0.5 * (chi + czm)
    azp = 1.0 - 0.5 * (chi + czp)
    return inv_dx2 * (
        axp * (fxp - f) - axm * (f - fxm)
        + ayp * (fyp - f) - aym * (f - fym)
        + azp * (fzp - f) - azm * (f - fzm)
    )


def make_compact_two_level_brick():
    """Compact two-level brick with both active fine blocks and inactive coarse-fallback blocks."""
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


def build_smooth_grid_3x3x3(brick, cg, piv, rot_t, demi, eps_sdf):
    """3x3x3 grid whose points stay comfortably away from fine/coarse/block/sym boundaries
    while covering BOTH active fine blocks and coarse-fallback blocks inside `0 < chi < 1`."""
    nx, ny, nz = 3, 3, 3
    xs = [-0.78, -0.24, 0.78]
    ys = [-0.48, 0.14, 0.56]
    zs = [-0.14, -0.02, 0.16]
    pts = []
    chi = np.zeros((nx, ny, nz), dtype=np.float64)
    n_fine = 0
    n_coarse = 0
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            for iz, z in enumerate(zs):
                p = (x, y, z)
                pts.append(p)
                phi, _ = sample_two_level_brick_py(brick, cg, piv, rot_t, demi, p)
                c_val = smoothstep_chi(phi, eps_sdf)
                assert 0.02 < c_val < 0.98, f"pt {(ix,iy,iz)}={p} phi={phi} chi={c_val}"
                chi[ix, iy, iz] = c_val
                # Track fine vs coarse coverage
                dx_w, dy_w, dz_w = p[0] - cg[0], p[1] - cg[1], p[2] - cg[2]
                r1, r2, r3 = rot_t
                bx = piv[0] + r1[0] * dx_w + r1[1] * dy_w + r1[2] * dz_w
                by = piv[1] + r2[0] * dx_w + r2[1] * dy_w + r2[2] * dz_w
                bz = piv[2] + r3[0] * dx_w + r3[1] * dy_w + r3[2] * dz_w
                sv = brick["sym_value"]
                c1 = (sv - (by - sv)) if by < sv else by
                c2 = c1 - demi
                by_f = (sv - (c2 - sv)) if c2 < sv else c2
                fx_n, fy_n, fz_n = brick["fine_dims"]
                fo = brick["fine_origin"]
                fs = brick["fine_spacing"]
                ux, uy, uz = (bx - fo[0]) / fs[0], (by_f - fo[1]) / fs[1], (bz - fo[2]) / fs[2]
                in_f = (0.0 <= ux <= fx_n - 1) and (0.0 <= uy <= fy_n - 1) and (0.0 <= uz <= fz_n - 1)
                if in_f:
                    B = brick["block_size"]
                    _, bdy, bdz = brick["block_dims"]
                    ixn = max(0, min(fx_n - 1, int(math.floor(ux + 0.5))))
                    iyn = max(0, min(fy_n - 1, int(math.floor(uy + 0.5))))
                    izn = max(0, min(fz_n - 1, int(math.floor(uz + 0.5))))
                    sl = int(brick["slots"][((ixn // B) * bdy + (iyn // B)) * bdz + (izn // B)])
                    if sl >= 0:
                        n_fine += 1
                    else:
                        n_coarse += 1
                else:
                    n_coarse += 1
    assert n_fine >= 4 and n_coarse >= 4, f"need both fine ({n_fine}) and coarse ({n_coarse}) cells"
    return (nx, ny, nz), pts, chi, n_fine, n_coarse


def build_sk0_two_level_tests(existing_sk_probs):
    """Builds 2 `sk0_sdf_two_level_hull` tests reusing the grids & configs of `sk0_sdf_brick_hull`."""
    ref_entry = next(p for p in existing_sk_probs if p["id"] == "sk0_sdf_brick_hull")
    hull_fn = lambda x, y, z: analytic_wigley_phi_body(x, y, z, 2.0, 0.30, 0.22, 0.14, 0.25)

    specs = [
        (
            build_two_level_brick_py(
                exact_fn=hull_fn,
                fine_dims=(6, 4, 4),
                fine_origin=(-1.10, 0.0, -0.35),
                fine_spacing=(0.44, 0.35, 0.35),
                coarse_dims=(4, 3, 3),
                coarse_origin=(-1.60, 0.0, -0.70),
                coarse_spacing=(1.05, 0.80, 0.80),
                block_size=2,
                band=0.05,
                sym_axis=1,
                sym_value=0.0,
            ),
            0.0,
        ),
        (
            build_two_level_brick_py(
                exact_fn=hull_fn,
                fine_dims=(5, 4, 4),
                fine_origin=(-1.05, 0.02, -0.32),
                fine_spacing=(0.52, 0.38, 0.36),
                coarse_dims=(4, 3, 3),
                coarse_origin=(-1.55, 0.02, -0.68),
                coarse_spacing=(1.02, 0.85, 0.80),
                block_size=2,
                band=0.06,
                sym_axis=1,
                sym_value=0.02,
            ),
            0.42,
        ),
    ]

    tests = []
    for t_idx, (brick, demi_off) in enumerate(specs):
        ref_t = ref_entry["tests"][t_idx]
        grid_in = copy.deepcopy(ref_t["in"][0])
        cfg = copy.deepcopy(ref_t["in"][6])

        # Extract epsSdf, cg, quat from SkCfg = ((sim6, wave6), (geom6, (pose7, vel6)))
        hull19 = cfg["pair"][1]
        eps_sdf = float(np.float32(hull19["pair"][0]["pair"][1]["pair"][1]))
        pose7 = hull19["pair"][1]["pair"][0]
        cg = tuple(float(np.float32(x)) for x in unpack_vec3(pose7["pair"][0]))
        q1 = unpack_complex(pose7["pair"][1]["pair"][0])
        q2 = unpack_complex(pose7["pair"][1]["pair"][1])
        q32 = tuple(float(np.float32(x)) for x in (q1[0], q1[1], q2[0], q2[1]))
        rot_t32 = quat_to_rot_transpose(q32)
        demi32 = float(np.float32(demi_off))

        b32 = dict(brick)
        b32["pool_f64"] = brick["pool_f32"].astype(np.float64)
        b32["coarse_f64"] = brick["coarse_f32"].astype(np.float64)
        b32["fine_origin"] = tuple(float(np.float32(x)) for x in brick["fine_origin"])
        b32["fine_spacing"] = tuple(float(np.float32(x)) for x in brick["fine_spacing"])
        b32["coarse_origin"] = tuple(float(np.float32(x)) for x in brick["coarse_origin"])
        b32["coarse_spacing"] = tuple(float(np.float32(x)) for x in brick["coarse_spacing"])
        b32["sym_value"] = float(np.float32(brick["sym_value"]))

        grid_out = copy.deepcopy(grid_in)
        for cell in grid_out:
            bc = float(cell["pair"][0]["pair"][1]["pair"][1])
            pos = tuple(float(np.float32(x)) for x in unpack_vec3(cell["pair"][1]["pair"][0]))
            phi, _ = sample_two_level_brick_py(b32, cg, (0.0, 0.0, 0.0), rot_t32, demi32, pos)
            is_fluid = 1.0 if bc > -1.125 else 0.0
            chi_new = smoothstep_chi(phi, eps_sdf) * is_fluid
            cell["pair"][0]["pair"][1]["pair"][0] = float(chi_new)

        tests.append({
            "in": [
                grid_in,
                [float(x) for x in brick["pool_f32"]],
                [jint(int(s)) for s in brick["slots"]],
                [float(x) for x in brick["coarse_f32"]],
                encode_two_level_dims(brick),
                encode_two_level_geom(brick, as_f32=True),
                demi32,
                cfg,
            ],
            "out": grid_out,
        })
    return {"id": "sk0_sdf_two_level_hull", "tests": tests}


def build_sk_evolve_two_level_fsi_test():
    brick = make_compact_two_level_brick()
    cg = (0.03, -0.02, 0.01)
    piv = (0.01, 0.01, -0.01)
    q = euler_to_quat(0.04, -0.03, 0.06)
    rot_t = quat_to_rot_transpose(q)
    demi = 0.34
    eps_sdf = 1.15

    dims, pts, chi, n_fine, n_coarse = build_smooth_grid_3x3x3(brick, cg, piv, rot_t, demi, eps_sdf)
    nx, ny, nz = dims
    dx = 0.45
    dt = 0.015
    steps = 6

    alpha = np.zeros(dims, dtype=np.float64)
    ux = np.zeros(dims, dtype=np.float64)
    uy = np.zeros(dims, dtype=np.float64)
    uz = np.zeros(dims, dtype=np.float64)
    p_arr = np.zeros(dims, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                alpha[ix, iy, iz] = 0.55 - 0.18 * (iz - 1) + 0.05 * math.sin(0.9 * ix + 0.7 * iy)
                ux[ix, iy, iz] = 0.35 + 0.06 * math.cos(0.8 * iy + 0.5 * iz)
                uy[ix, iy, iz] = 0.04 * math.sin(1.1 * ix - 0.6 * iz)
                uz[ix, iy, iz] = -0.03 * math.cos(0.7 * ix + 0.9 * iy)
                p_arr[ix, iy, iz] = 0.12 + 0.05 * (1 - iz) + 0.03 * math.sin(0.6 * ix + 0.8 * iy)

    alpha0_flat = [float(x) for x in alpha.reshape(-1)]
    vel0_flat = [vec3((ux.reshape(-1)[i], uy.reshape(-1)[i], uz.reshape(-1)[i])) for i in range(nx * ny * nz)]
    p0_flat = [float(x) for x in p_arr.reshape(-1)]

    inv_2dx = 0.5 / dx
    inv_dx2 = 1.0 / (dx * dx)
    nu = 0.04
    nu_alpha = 0.03
    gamma_brink = 12.0
    cp_sq = 0.35
    kappa_p = 0.04

    cxm = shift3d_periodic(chi, -1, 0, 0)
    cxp = shift3d_periodic(chi, 1, 0, 0)
    cym = shift3d_periodic(chi, 0, -1, 0)
    cyp = shift3d_periodic(chi, 0, 1, 0)
    czm = shift3d_periodic(chi, 0, 0, -1)
    czp = shift3d_periodic(chi, 0, 0, 1)

    a = alpha.copy()
    u_x, u_y, u_z = ux.copy(), uy.copy(), uz.copy()
    p = p_arr.copy()
    for _ in range(steps):
        lap_a = cut_laplacian_3d(a, chi, inv_dx2)
        fx = (1.0 - 0.5 * (chi + cxp)) * shift3d_periodic(u_x, 1, 0, 0) * shift3d_periodic(a, 1, 0, 0) - (
            1.0 - 0.5 * (chi + cxm)
        ) * shift3d_periodic(u_x, -1, 0, 0) * shift3d_periodic(a, -1, 0, 0)
        fy = (1.0 - 0.5 * (chi + cyp)) * shift3d_periodic(u_y, 0, 1, 0) * shift3d_periodic(a, 0, 1, 0) - (
            1.0 - 0.5 * (chi + cym)
        ) * shift3d_periodic(u_y, 0, -1, 0) * shift3d_periodic(a, 0, -1, 0)
        fz = (1.0 - 0.5 * (chi + czp)) * shift3d_periodic(u_z, 0, 0, 1) * shift3d_periodic(a, 0, 0, 1) - (
            1.0 - 0.5 * (chi + czm)
        ) * shift3d_periodic(u_z, 0, 0, -1) * shift3d_periodic(a, 0, 0, -1)
        a_next = a + dt * (-inv_2dx * (fx + fy + fz) + nu_alpha * lap_a)

        lap_ux = cut_laplacian_3d(u_x, chi, inv_dx2)
        lap_uy = cut_laplacian_3d(u_y, chi, inv_dx2)
        lap_uz = cut_laplacian_3d(u_z, chi, inv_dx2)
        gpx = (shift3d_periodic(p, 1, 0, 0) - shift3d_periodic(p, -1, 0, 0)) * inv_2dx
        gpy = (shift3d_periodic(p, 0, 1, 0) - shift3d_periodic(p, 0, -1, 0)) * inv_2dx
        gpz = (shift3d_periodic(p, 0, 0, 1) - shift3d_periodic(p, 0, 0, -1)) * inv_2dx
        rho = 0.2 + 0.8 * a
        inv_rho = 1.0 / rho
        denom = 1.0 + dt * gamma_brink * chi
        ux_next = (u_x + dt * (-gpx * inv_rho + nu * lap_ux + 0.25)) / denom
        uy_next = (u_y + dt * (-gpy * inv_rho + nu * lap_uy)) / denom
        uz_next = (u_z + dt * (-gpz * inv_rho + nu * lap_uz - 0.15 * a)) / denom

        lap_p = cut_laplacian_3d(p, chi, inv_dx2)
        div_u = inv_2dx * (
            (1.0 - 0.5 * (chi + cxp)) * shift3d_periodic(ux_next, 1, 0, 0)
            - (1.0 - 0.5 * (chi + cxm)) * shift3d_periodic(ux_next, -1, 0, 0)
            + (1.0 - 0.5 * (chi + cyp)) * shift3d_periodic(uy_next, 0, 1, 0)
            - (1.0 - 0.5 * (chi + cym)) * shift3d_periodic(uy_next, 0, -1, 0)
            + (1.0 - 0.5 * (chi + czp)) * shift3d_periodic(uz_next, 0, 0, 1)
            - (1.0 - 0.5 * (chi + czm)) * shift3d_periodic(uz_next, 0, 0, -1)
        )
        p_next = p + dt * (-cp_sq * div_u + kappa_p * lap_p)
        a, u_x, u_y, u_z, p = a_next, ux_next, uy_next, uz_next, p_next

    pos_x = np.array([pt[0] for pt in pts], dtype=np.float64).reshape(dims)
    cell_vol = dx ** 3
    rho_f = 0.2 + 0.8 * a
    out = float(np.sum(cell_vol * (gamma_brink * chi * rho_f * u_x + chi * p * (1.0 + 0.2 * pos_x) + 0.1 * a * u_z)))

    print(f"sk_evolve_two_level_fsi_f64: fine_cells={n_fine}, coarse_cells={n_coarse}, out={out:.12f}")
    return {
        "id": "sk_evolve_two_level_fsi_f64",
        "tol": 1e-11,
        "tests": [{
            "in": [
                [vec3(pt) for pt in pts],
                alpha0_flat,
                vel0_flat,
                p0_flat,
                rtuple(jint(nx), jint(ny), jint(nz)),
                dx,
                dt,
                jint(steps),
                [float(x) for x in brick["pool_f64"]],
                [jint(int(s)) for s in brick["slots"]],
                [float(x) for x in brick["coarse_f64"]],
                encode_two_level_dims(brick),
                encode_two_level_geom(brick, as_f32=False),
                encode_pose(cg, piv, q, demi, as_f32=False),
                eps_sdf,
            ],
            "out": out,
        }],
    }


def build_vof3_evolve_two_level_test():
    brick = make_compact_two_level_brick()
    cg = (0.03, -0.02, 0.01)
    piv = (0.01, 0.01, -0.01)
    q = euler_to_quat(0.04, -0.03, 0.06)
    rot_t = quat_to_rot_transpose(q)
    demi = 0.34
    eps_sdf = 1.15

    dims, pts, chi, n_fine, n_coarse = build_smooth_grid_3x3x3(brick, cg, piv, rot_t, demi, eps_sdf)
    nx, ny, nz = dims
    dx = 0.45
    dt = 0.018
    steps = 6
    diff = 0.03

    alpha = np.zeros(dims, dtype=np.float64)
    ux = np.zeros(dims, dtype=np.float64)
    uy = np.zeros(dims, dtype=np.float64)
    uz = np.zeros(dims, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                alpha[ix, iy, iz] = 0.52 - 0.16 * (iz - 1) + 0.06 * math.cos(0.8 * ix - 0.6 * iy)
                ux[ix, iy, iz] = 0.28 + 0.05 * math.sin(0.9 * iy + 0.4 * iz)
                uy[ix, iy, iz] = 0.05 * math.cos(0.7 * ix + 0.8 * iz)
                uz[ix, iy, iz] = -0.04 * math.sin(0.6 * ix - 0.9 * iy)

    alpha0_flat = [float(x) for x in alpha.reshape(-1)]
    vel_flat = [vec3((ux.reshape(-1)[i], uy.reshape(-1)[i], uz.reshape(-1)[i])) for i in range(nx * ny * nz)]

    axm = 1.0 - 0.5 * (chi + shift3d_periodic(chi, -1, 0, 0))
    axp = 1.0 - 0.5 * (chi + shift3d_periodic(chi, 1, 0, 0))
    aym = 1.0 - 0.5 * (chi + shift3d_periodic(chi, 0, -1, 0))
    ayp = 1.0 - 0.5 * (chi + shift3d_periodic(chi, 0, 1, 0))
    azm = 1.0 - 0.5 * (chi + shift3d_periodic(chi, 0, 0, -1))
    azp = 1.0 - 0.5 * (chi + shift3d_periodic(chi, 0, 0, 1))

    fuxm = 0.5 * (ux + shift3d_periodic(ux, -1, 0, 0))
    fuxp = 0.5 * (ux + shift3d_periodic(ux, 1, 0, 0))
    fuym = 0.5 * (uy + shift3d_periodic(uy, 0, -1, 0))
    fuyp = 0.5 * (uy + shift3d_periodic(uy, 0, 1, 0))
    fuzm = 0.5 * (uz + shift3d_periodic(uz, 0, 0, -1))
    fuzp = 0.5 * (uz + shift3d_periodic(uz, 0, 0, 1))

    inv_dx = 1.0 / dx
    inv_dx2 = inv_dx * inv_dx
    a = alpha.copy()
    for _ in range(steps):
        a_xm = shift3d_periodic(a, -1, 0, 0)
        a_xp = shift3d_periodic(a, 1, 0, 0)
        a_ym = shift3d_periodic(a, 0, -1, 0)
        a_yp = shift3d_periodic(a, 0, 1, 0)
        a_zm = shift3d_periodic(a, 0, 0, -1)
        a_zp = shift3d_periodic(a, 0, 0, 1)
        div_adv = inv_dx * (
            axp * fuxp * 0.5 * (a + a_xp) - axm * fuxm * 0.5 * (a + a_xm)
            + ayp * fuyp * 0.5 * (a + a_yp) - aym * fuym * 0.5 * (a + a_ym)
            + azp * fuzp * 0.5 * (a + a_zp) - azm * fuzm * 0.5 * (a + a_zm)
        )
        lap = inv_dx2 * (
            axp * (a_xp - a) - axm * (a - a_xm)
            + ayp * (a_yp - a) - aym * (a - a_ym)
            + azp * (a_zp - a) - azm * (a - a_zm)
        )
        a = a + dt * (-div_adv + diff * lap)

    pos_x = np.array([pt[0] for pt in pts], dtype=np.float64).reshape(dims)
    out = float(np.sum((dx ** 3) * (a * (1.0 - chi) + 0.5 * a * chi * (1.0 + 0.25 * pos_x))))

    print(f"vof3_evolve_two_level_f64: fine_cells={n_fine}, coarse_cells={n_coarse}, out={out:.12f}")
    return {
        "id": "vof3_evolve_two_level_f64",
        "tol": 1e-11,
        "tests": [{
            "in": [
                [vec3(pt) for pt in pts],
                alpha0_flat,
                vel_flat,
                rtuple(jint(nx), jint(ny), jint(nz)),
                dx,
                dt,
                jint(steps),
                [float(x) for x in brick["pool_f64"]],
                [jint(int(s)) for s in brick["slots"]],
                [float(x) for x in brick["coarse_f64"]],
                encode_two_level_dims(brick),
                encode_two_level_geom(brick, as_f32=False),
                encode_pose(cg, piv, q, demi, as_f32=False),
                eps_sdf,
            ],
            "out": out,
        }],
    }


def main() -> int:
    sk_path = os.path.join(ROOT, "lam_seakeeping", "problems.json")
    with open(sk_path, "r", encoding="utf-8") as f:
        sk_probs = json.load(f)
    sk_kept = [p for p in sk_probs if p["id"] not in SK_NEW_IDS]
    sk_new = [build_sk0_two_level_tests(sk_kept), build_sk_evolve_two_level_fsi_test()]
    with open(sk_path, "w", encoding="utf-8") as f:
        json.dump(sk_kept + sk_new, f)
    print(f"Wrote {len(sk_kept) + len(sk_new)} problems to {sk_path}")

    vof_path = os.path.join(ROOT, "lam_vof", "problems.json")
    with open(vof_path, "r", encoding="utf-8") as f:
        vof_probs = json.load(f)
    vof_kept = [p for p in vof_probs if p["id"] not in VOF_NEW_IDS]
    vof_new = [build_vof3_evolve_two_level_test()]
    with open(vof_path, "w", encoding="utf-8") as f:
        json.dump(vof_kept + vof_new, f, indent=2)
        f.write("\n")
    print(f"Wrote {len(vof_kept) + len(vof_new)} problems to {vof_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
