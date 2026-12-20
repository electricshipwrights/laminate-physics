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


def shift3d_zero(arr: np.ndarray, dx: int, dy: int, dz: int) -> np.ndarray:
    """Matches Laminate `shift3d(dims, (dx, dy, dz), Halo.Zero)`: reads `(x+dx, y+dy, z+dz)`, 0 out of bounds."""
    nx, ny, nz = arr.shape
    out = np.zeros_like(arr)
    xs_dst = slice(max(0, -dx), min(nx, nx - dx))
    xs_src = slice(max(0, dx), min(nx, nx + dx))
    ys_dst = slice(max(0, -dy), min(ny, ny - dy))
    ys_src = slice(max(0, dy), min(ny, ny + dy))
    zs_dst = slice(max(0, -dz), min(nz, nz - dz))
    zs_src = slice(max(0, dz), min(nz, nz + dz))
    out[xs_dst, ys_dst, zs_dst] = arr[xs_src, ys_src, zs_src]
    return out


def compute_face_apertures(chi: np.ndarray, fm: np.ndarray):
    cxm = shift3d_zero(chi, -1, 0, 0)
    cxp = shift3d_zero(chi, 1, 0, 0)
    cym = shift3d_zero(chi, 0, -1, 0)
    cyp = shift3d_zero(chi, 0, 1, 0)
    czm = shift3d_zero(chi, 0, 0, -1)
    czp = shift3d_zero(chi, 0, 0, 1)
    fmxm = shift3d_zero(fm, -1, 0, 0)
    fmxp = shift3d_zero(fm, 1, 0, 0)
    fmym = shift3d_zero(fm, 0, -1, 0)
    fmyp = shift3d_zero(fm, 0, 1, 0)
    fmzm = shift3d_zero(fm, 0, 0, -1)
    fmzp = shift3d_zero(fm, 0, 0, 1)
    axm = fm * fmxm * (1.0 - 0.5 * (chi + cxm))
    axp = fm * fmxp * (1.0 - 0.5 * (chi + cxp))
    aym = fm * fmym * (1.0 - 0.5 * (chi + cym))
    ayp = fm * fmyp * (1.0 - 0.5 * (chi + cyp))
    azm = fm * fmzm * (1.0 - 0.5 * (chi + czm))
    azp = fm * fmzp * (1.0 - 0.5 * (chi + czp))
    return (axm, axp, aym, ayp, azm, azp), (cxm, cxp, fmxm, fmxp)


def cut_laplacian_from_ap(f: np.ndarray, aps, inv_dx2: float) -> np.ndarray:
    axm, axp, aym, ayp, azm, azp = aps
    fxm = shift3d_zero(f, -1, 0, 0)
    fxp = shift3d_zero(f, 1, 0, 0)
    fym = shift3d_zero(f, 0, -1, 0)
    fyp = shift3d_zero(f, 0, 1, 0)
    fzm = shift3d_zero(f, 0, 0, -1)
    fzp = shift3d_zero(f, 0, 0, 1)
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


def classify_point_fine_or_coarse(brick, cg, piv, rot_t, demi, p):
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
    # Verify smooth margin from symmetry fold, fine AABB, and block/cell boundaries
    in_f = (0.0 <= ux <= fx_n - 1) and (0.0 <= uy <= fy_n - 1) and (0.0 <= uz <= fz_n - 1)
    if in_f:
        B = brick["block_size"]
        _, bdy, bdz = brick["block_dims"]
        ixn = max(0, min(fx_n - 1, int(math.floor(ux + 0.5))))
        iyn = max(0, min(fy_n - 1, int(math.floor(uy + 0.5))))
        izn = max(0, min(fz_n - 1, int(math.floor(uz + 0.5))))
        sl = int(brick["slots"][((ixn // B) * bdy + (iyn // B)) * bdz + (izn // B)])
        return sl >= 0, (bx, by, c1, c2, by_f, ux, uy, uz)
    return False, (bx, by, c1, c2, by_f, ux, uy, uz)


def build_uniform_smooth_grid_3x3x3(brick, cg, piv, rot_t, demi, eps_sdf):
    """3x3x3 strictly uniform lattice `origin + (ix, iy, iz) * dx` whose points stay away from
    fine/coarse/block/sym boundaries while covering BOTH active fine and coarse-fallback blocks
    with `0.02 < chi < 0.98`, plus non-fluid `bc = -2.0` corner cells to verify `bc` masking."""
    nx, ny, nz = 3, 3, 3
    dx = 0.22
    origin = (-0.65, -0.37, -0.25)
    pts = []
    bc = np.zeros((nx, ny, nz), dtype=np.float64)
    # Mark two corner cells as wall (`bc = -2.0`) so `isFluidDomOf(bc)` masking is exercised.
    bc[0, 0, 0] = -2.0
    bc[2, 2, 2] = -2.0
    fm = (bc > -1.125).astype(np.float64)
    chi = np.zeros((nx, ny, nz), dtype=np.float64)
    n_fine = 0
    n_coarse = 0
    sv = brick["sym_value"]
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                p = (origin[0] + ix * dx, origin[1] + iy * dx, origin[2] + iz * dx)
                pts.append(p)
                phi, _ = sample_two_level_brick_py(brick, cg, piv, rot_t, demi, p)
                c_raw = smoothstep_chi(phi, eps_sdf)
                assert 0.02 < c_raw < 0.98, f"pt {(ix, iy, iz)}={p} phi={phi} chi={c_raw}"
                chi[ix, iy, iz] = c_raw * fm[ix, iy, iz]
                is_fine, dbg = classify_point_fine_or_coarse(brick, cg, piv, rot_t, demi, p)
                _, by, _, c2, _, ux, uy, uz = dbg
                # Keep comfortable margin from symmetry folds and fine-grid half-integer switches for G4 FD
                assert abs(by - sv) > 0.015, f"pt {(ix, iy, iz)} too close to sym1: by={by}, sv={sv}"
                assert abs(c2 - sv) > 0.015, f"pt {(ix, iy, iz)} too close to sym2: c2={c2}, sv={sv}"
                for u_coord, n_dim in ((ux, brick["fine_dims"][0]), (uy, brick["fine_dims"][1]), (uz, brick["fine_dims"][2])):
                    assert abs(u_coord - 0.0) > 0.015 and abs(u_coord - (n_dim - 1)) > 0.015, (
                        f"pt {(ix, iy, iz)} too close to fine AABB: u={u_coord}, n={n_dim}"
                    )
                    frac_half = abs((u_coord + 0.5) - round(u_coord + 0.5))
                    assert frac_half > 0.015, f"pt {(ix, iy, iz)} too close to cell switch: u={u_coord}"
                if fm[ix, iy, iz] > 0.5:
                    if is_fine:
                        n_fine += 1
                    else:
                        n_coarse += 1
    assert n_fine >= 4 and n_coarse >= 4, f"need both fine ({n_fine}) and coarse ({n_coarse}) fluid cells"
    return (nx, ny, nz), dx, pts, bc, fm, chi, n_fine, n_coarse


def build_sk0_two_level_tests(existing_sk_probs):
    """Builds 2 `sk0_sdf_two_level_hull` tests (monohull + catamaran) reusing the grids & configs of
    `sk0_sdf_brick_hull`, verifying that both tests cross the hull surface (`0 < chi < 1`) and hit the fine pool."""
    ref_entry = next(p for p in existing_sk_probs if p["id"] == "sk0_sdf_brick_hull")
    mono_fn = lambda x, y, z: analytic_wigley_phi_body(x, y, z, 2.0, 0.30, 0.22, 0.14, 0.25)
    # Catamaran demihull with demi_off = 0.08 so the ref grid y in [-0.12, 0.12] cuts across both demihulls
    cat_fn = lambda x, y, z: analytic_wigley_phi_body(x, y, z, 2.0, 0.14, 0.22, 0.14, 0.25)

    specs = [
        (
            build_two_level_brick_py(
                exact_fn=mono_fn,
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
                exact_fn=cat_fn,
                fine_dims=(6, 4, 4),
                fine_origin=(-1.05, 0.0, -0.32),
                fine_spacing=(0.44, 0.14, 0.30),
                coarse_dims=(4, 3, 3),
                coarse_origin=(-1.55, 0.0, -0.68),
                coarse_spacing=(1.02, 0.40, 0.72),
                block_size=2,
                band=0.06,
                sym_axis=1,
                sym_value=0.0,
            ),
            0.08,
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
        n_partial = 0
        n_solid = 0
        n_fine = 0
        max_demi_delta = 0.0
        for cell in grid_out:
            bc = float(cell["pair"][0]["pair"][1]["pair"][1])
            pos = tuple(float(np.float32(x)) for x in unpack_vec3(cell["pair"][1]["pair"][0]))
            phi, _ = sample_two_level_brick_py(b32, cg, (0.0, 0.0, 0.0), rot_t32, demi32, pos)
            is_fluid = 1.0 if bc > -1.125 else 0.0
            chi_new = smoothstep_chi(phi, eps_sdf) * is_fluid
            cell["pair"][0]["pair"][1]["pair"][0] = float(chi_new)
            if is_fluid > 0.5:
                if 0.0 < chi_new < 1.0:
                    n_partial += 1
                if chi_new >= 1.0:
                    n_solid += 1
                is_f, _ = classify_point_fine_or_coarse(b32, cg, (0.0, 0.0, 0.0), rot_t32, demi32, pos)
                if is_f:
                    n_fine += 1
                if demi_off > 0.0:
                    phi0, _ = sample_two_level_brick_py(b32, cg, (0.0, 0.0, 0.0), rot_t32, 0.0, pos)
                    chi0 = smoothstep_chi(phi0, eps_sdf) * is_fluid
                    max_demi_delta = max(max_demi_delta, abs(chi_new - chi0))

        assert n_partial >= 4, f"sk0 test {t_idx}: expected >=4 partial cells (0<chi<1), got {n_partial}"
        assert n_fine >= 4, f"sk0 test {t_idx}: expected >=4 fine-pool cells, got {n_fine}"
        if demi_off > 0.0:
            assert max_demi_delta > 0.1, f"sk0 catamaran test {t_idx} insensitive to demi_off: delta={max_demi_delta}"
        print(
            f"sk0_sdf_two_level_hull[{t_idx}] (demi={demi_off}): "
            f"partial={n_partial}, solid={n_solid}, fine={n_fine}, max_demi_delta={max_demi_delta:.4f}"
        )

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
    demi = 0.28
    eps_sdf = 1.15

    dims, dx, pts, bc, fm, chi, n_fine, n_coarse = build_uniform_smooth_grid_3x3x3(
        brick, cg, piv, rot_t, demi, eps_sdf
    )
    nx, ny, nz = dims
    dt = 0.008
    steps = 6

    rho_water = 1.0
    rho_air = 0.2
    nu = 0.04
    nu_alpha = 0.03
    gamma_brink = 12.0
    cp_sq = 0.35
    kappa_p = 0.04
    grav_z = 0.15

    alpha = np.zeros(dims, dtype=np.float64)
    ux = np.zeros(dims, dtype=np.float64)
    uy = np.zeros(dims, dtype=np.float64)
    uz = np.zeros(dims, dtype=np.float64)
    p_arr = np.zeros(dims, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                alpha[ix, iy, iz] = 0.55 - 0.16 * (iz - 1) + 0.05 * math.sin(0.9 * ix + 0.7 * iy)
                ux[ix, iy, iz] = 0.35 + 0.06 * math.cos(0.8 * iy + 0.5 * iz)
                uy[ix, iy, iz] = 0.04 * math.sin(1.1 * ix - 0.6 * iz)
                uz[ix, iy, iz] = -0.03 * math.cos(0.7 * ix + 0.9 * iy)
                p_arr[ix, iy, iz] = 0.12 + 0.05 * (1 - iz) + 0.03 * math.sin(0.6 * ix + 0.8 * iy)

    bc_flat = [float(x) for x in bc.reshape(-1)]
    alpha0_flat = [float(x) for x in alpha.reshape(-1)]
    vel0_flat = [vec3((ux.reshape(-1)[i], uy.reshape(-1)[i], uz.reshape(-1)[i])) for i in range(nx * ny * nz)]
    p0_flat = [float(x) for x in p_arr.reshape(-1)]

    inv_dx = 1.0 / dx
    inv_2dx = 0.5 * inv_dx
    inv_dx2 = inv_dx * inv_dx

    aps, (cxm, cxp, fmxm, fmxp) = compute_face_apertures(chi, fm)
    axm, axp, aym, ayp, azm, azp = aps
    grad_chi_x = fm * inv_2dx * (fmxp * (cxp - chi) + fmxm * (chi - cxm))

    # Sanity check: uniform alpha == 1.0 stays identically 1.0 across cut-cell apertures!
    a_uni = np.ones(dims, dtype=np.float64)
    fuxm0 = 0.5 * (ux + shift3d_zero(ux, -1, 0, 0))
    fuxp0 = 0.5 * (ux + shift3d_zero(ux, 1, 0, 0))
    fuym0 = 0.5 * (uy + shift3d_zero(uy, 0, -1, 0))
    fuyp0 = 0.5 * (uy + shift3d_zero(uy, 0, 1, 0))
    fuzm0 = 0.5 * (uz + shift3d_zero(uz, 0, 0, -1))
    fuzp0 = 0.5 * (uz + shift3d_zero(uz, 0, 0, 1))
    adv_uni = inv_2dx * (
        axp * fuxp0 * (shift3d_zero(a_uni, 1, 0, 0) - a_uni) + axm * fuxm0 * (a_uni - shift3d_zero(a_uni, -1, 0, 0))
        + ayp * fuyp0 * (shift3d_zero(a_uni, 0, 1, 0) - a_uni) + aym * fuym0 * (a_uni - shift3d_zero(a_uni, 0, -1, 0))
        + azp * fuzp0 * (shift3d_zero(a_uni, 0, 0, 1) - a_uni) + azm * fuzm0 * (a_uni - shift3d_zero(a_uni, 0, 0, -1))
    )
    assert np.max(np.abs(adv_uni)) < 1e-15, f"uniform fluid drift: {np.max(np.abs(adv_uni))}"

    a = alpha.copy()
    u_x, u_y, u_z = ux.copy(), uy.copy(), uz.copy()
    p = p_arr.copy()
    for _ in range(steps):
        lap_a = cut_laplacian_from_ap(a, aps, inv_dx2)
        fuxm = 0.5 * (u_x + shift3d_zero(u_x, -1, 0, 0))
        fuxp = 0.5 * (u_x + shift3d_zero(u_x, 1, 0, 0))
        fuym = 0.5 * (u_y + shift3d_zero(u_y, 0, -1, 0))
        fuyp = 0.5 * (u_y + shift3d_zero(u_y, 0, 1, 0))
        fuzm = 0.5 * (u_z + shift3d_zero(u_z, 0, 0, -1))
        fuzp = 0.5 * (u_z + shift3d_zero(u_z, 0, 0, 1))
        ax_m, ax_p = shift3d_zero(a, -1, 0, 0), shift3d_zero(a, 1, 0, 0)
        ay_m, ay_p = shift3d_zero(a, 0, -1, 0), shift3d_zero(a, 0, 1, 0)
        az_m, az_p = shift3d_zero(a, 0, 0, -1), shift3d_zero(a, 0, 0, 1)
        adv_term = inv_2dx * (
            axp * fuxp * (ax_p - a) + axm * fuxm * (a - ax_m)
            + ayp * fuyp * (ay_p - a) + aym * fuym * (a - ay_m)
            + azp * fuzp * (az_p - a) + azm * fuzm * (a - az_m)
        )
        a_next = a + dt * fm * (-adv_term + nu_alpha * lap_a)

        lap_ux = cut_laplacian_from_ap(u_x, aps, inv_dx2)
        lap_uy = cut_laplacian_from_ap(u_y, aps, inv_dx2)
        lap_uz = cut_laplacian_from_ap(u_z, aps, inv_dx2)
        pxm, pxp = shift3d_zero(p, -1, 0, 0), shift3d_zero(p, 1, 0, 0)
        pym, pyp = shift3d_zero(p, 0, -1, 0), shift3d_zero(p, 0, 1, 0)
        pzm, pzp = shift3d_zero(p, 0, 0, -1), shift3d_zero(p, 0, 0, 1)
        gpx = inv_2dx * (axp * (pxp - p) + axm * (p - pxm))
        gpy = inv_2dx * (ayp * (pyp - p) + aym * (p - pym))
        gpz = inv_2dx * (azp * (pzp - p) + azm * (p - pzm))
        a_safe = np.clip(a, 0.0, 1.0)
        # Keep strictly interior to (0, 1) during fixture for smooth G4 FD across clamp
        assert np.all((a > 0.02) & (a < 0.98)), f"alpha left smooth clamp range: [{a.min()}, {a.max()}]"
        inv_rho = 1.0 / (rho_air + (rho_water - rho_air) * a_safe)
        denom = 1.0 + dt * gamma_brink * chi
        ux_next = fm * (u_x + dt * (-gpx * inv_rho + nu * lap_ux)) / denom
        uy_next = fm * (u_y + dt * (-gpy * inv_rho + nu * lap_uy)) / denom
        uz_next = fm * (u_z + dt * (-gpz * inv_rho + nu * lap_uz - grav_z)) / denom

        lap_p = cut_laplacian_from_ap(p, aps, inv_dx2)
        div_u = inv_2dx * (
            axp * (ux_next + shift3d_zero(ux_next, 1, 0, 0)) - axm * (ux_next + shift3d_zero(ux_next, -1, 0, 0))
            + ayp * (uy_next + shift3d_zero(uy_next, 0, 1, 0)) - aym * (uy_next + shift3d_zero(uy_next, 0, -1, 0))
            + azp * (uz_next + shift3d_zero(uz_next, 0, 0, 1)) - azm * (uz_next + shift3d_zero(uz_next, 0, 0, -1))
        )
        p_next = p + dt * fm * (-cp_sq * div_u + kappa_p * lap_p)
        a, u_x, u_y, u_z, p = a_next, ux_next, uy_next, uz_next, p_next

    assert np.all((a > 0.02) & (a < 0.98)), f"final alpha left smooth clamp range: [{a.min()}, {a.max()}]"
    cell_vol = dx ** 3
    rho_f = rho_air + (rho_water - rho_air) * np.clip(a, 0.0, 1.0)
    out = float(np.sum(cell_vol * fm * (p * grad_chi_x + gamma_brink * chi * rho_f * u_x)))

    phys_enc = rtuple(rho_water, rho_air, nu, nu_alpha, gamma_brink, cp_sq, kappa_p, grav_z)
    print(f"sk_evolve_two_level_fsi_f64: dx={dx}, fine_cells={n_fine}, coarse_cells={n_coarse}, out={out:.12f}")
    return {
        "id": "sk_evolve_two_level_fsi_f64",
        "tol": 1e-11,
        "tests": [{
            "in": [
                [vec3(pt) for pt in pts],
                bc_flat,
                alpha0_flat,
                vel0_flat,
                p0_flat,
                rtuple(jint(nx), jint(ny), jint(nz)),
                dx,
                dt,
                jint(steps),
                phys_enc,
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
    demi = 0.28
    eps_sdf = 1.15

    dims, dx, pts, bc, fm, chi, n_fine, n_coarse = build_uniform_smooth_grid_3x3x3(
        brick, cg, piv, rot_t, demi, eps_sdf
    )
    nx, ny, nz = dims
    dt = 0.010
    diff = 0.03
    steps = 6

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

    bc_flat = [float(x) for x in bc.reshape(-1)]
    alpha0_flat = [float(x) for x in alpha.reshape(-1)]
    vel_flat = [vec3((ux.reshape(-1)[i], uy.reshape(-1)[i], uz.reshape(-1)[i])) for i in range(nx * ny * nz)]

    aps, _ = compute_face_apertures(chi, fm)
    axm, axp, aym, ayp, azm, azp = aps

    fuxm = 0.5 * (ux + shift3d_zero(ux, -1, 0, 0))
    fuxp = 0.5 * (ux + shift3d_zero(ux, 1, 0, 0))
    fuym = 0.5 * (uy + shift3d_zero(uy, 0, -1, 0))
    fuyp = 0.5 * (uy + shift3d_zero(uy, 0, 1, 0))
    fuzm = 0.5 * (uz + shift3d_zero(uz, 0, 0, -1))
    fuzp = 0.5 * (uz + shift3d_zero(uz, 0, 0, 1))

    inv_dx = 1.0 / dx
    inv_2dx = 0.5 * inv_dx
    inv_dx2 = inv_dx * inv_dx
    a = alpha.copy()
    for _ in range(steps):
        a_xm = shift3d_zero(a, -1, 0, 0)
        a_xp = shift3d_zero(a, 1, 0, 0)
        a_ym = shift3d_zero(a, 0, -1, 0)
        a_yp = shift3d_zero(a, 0, 1, 0)
        a_zm = shift3d_zero(a, 0, 0, -1)
        a_zp = shift3d_zero(a, 0, 0, 1)
        adv_term = inv_2dx * (
            axp * fuxp * (a_xp - a) + axm * fuxm * (a - a_xm)
            + ayp * fuyp * (a_yp - a) + aym * fuym * (a - a_ym)
            + azp * fuzp * (a_zp - a) + azm * fuzm * (a - a_zm)
        )
        lap = inv_dx2 * (
            axp * (a_xp - a) - axm * (a - a_xm)
            + ayp * (a_yp - a) - aym * (a - a_ym)
            + azp * (a_zp - a) - azm * (a - a_zm)
        )
        a = a + dt * fm * (-adv_term + diff * lap)

    out = float(np.sum((dx ** 3) * fm * a * (1.0 - chi)))

    print(f"vof3_evolve_two_level_f64: dx={dx}, fine_cells={n_fine}, coarse_cells={n_coarse}, out={out:.12f}")
    return {
        "id": "vof3_evolve_two_level_f64",
        "tol": 1e-11,
        "tests": [{
            "in": [
                [vec3(pt) for pt in pts],
                bc_flat,
                alpha0_flat,
                vel_flat,
                rtuple(jint(nx), jint(ny), jint(nz)),
                dx,
                dt,
                diff,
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
