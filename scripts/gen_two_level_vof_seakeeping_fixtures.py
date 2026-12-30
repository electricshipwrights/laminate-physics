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

from gen_sdf_foil_fixtures import pack_foil3d
from sdf_foil_py import Foil3D, eval_two_level_craft_py

SK_FWD_NEW_IDS = {
    "sk0_sdf_two_level_hull",
    "sk0_sdf_two_level_craft",
}
SK_FSI_GRAD_IDS = {
    "sk_evolve_two_level_fsi_f64",
    "sk_evolve_two_level_fsi_f32",
    "sk_step_two_level_6dof_f64",
    "sk_evolve_two_level_6dof_f64",
    "sk_evolve_two_level_6dof_f32",
}
SK_NEW_IDS = SK_FWD_NEW_IDS | SK_FSI_GRAD_IDS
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
    with `0.02 < chi < 0.98`, plus non-fluid `bcTag = BcAtmosphere (2)` corner cells to verify masking."""
    nx, ny, nz = 3, 3, 3
    dx = 0.22
    origin = (-0.65, -0.37, -0.25)
    pts = []
    # Discrete BC topology tags matching stdlib/cutcell.lay:
    #   BcFluid=0, BcWall=1, BcAtmosphere=2, BcOpenOutlet=3, BcDirichletInlet=4
    bc_tag = np.zeros((nx, ny, nz), dtype=np.int32)
    # Mark two corner cells as atmosphere (`BcAtmosphere = 2`) so `cutIsFluidDom(bcTag)` masking is exercised.
    bc_tag[0, 0, 0] = 2
    bc_tag[2, 2, 2] = 2
    fm = np.isin(bc_tag, (0, 3, 4)).astype(np.float64)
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
    return (nx, ny, nz), dx, pts, bc_tag, fm, chi, n_fine, n_coarse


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

        # Extract dx, epsSdf, cg, quat from SkCfg = ((sim6, wave6), (geom6, (pose7, vel6)))
        dx = float(np.float32(cfg["pair"][0]["pair"][0]["pair"][0]["pair"][1]))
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
            bc = float(cell["pair"][0]["pair"][0]["pair"][1])
            pos = tuple(float(np.float32(x)) for x in unpack_vec3(cell["pair"][1]["pair"][0]))
            phi, _ = sample_two_level_brick_py(b32, cg, (0.0, 0.0, 0.0), rot_t32, demi32, pos)
            is_fluid = 1.0 if bc > -1.125 else 0.0
            if bc < -1.75 or phi >= 1.05 * dx:
                op = (1.0, 1.0, 1.0)
                chi_new = 0.0
            elif phi <= -1.05 * dx:
                op = (0.0, 0.0, 0.0)
                chi_new = is_fluid
            else:
                acc = [0.0, 0.0, 0.0]
                for n_s in range(75):
                    ax = n_s // 25
                    r_s = n_s % 25
                    u_s = ((r_s // 5) - 2) * 0.2
                    v_s = ((r_s % 5) - 2) * 0.2
                    off = (0.5, u_s, v_s) if ax == 0 else ((u_s, 0.5, v_s) if ax == 1 else (u_s, v_s, 0.5))
                    pt = (pos[0] + off[0] * dx, pos[1] + off[1] * dx, pos[2] + off[2] * dx)
                    ph_s, _ = sample_two_level_brick_py(b32, cg, (0.0, 0.0, 0.0), rot_t32, demi32, pt)
                    acc[ax] += min(max(0.5 + ph_s * (5.0 / dx), 0.0), 1.0)
                op = (acc[0] * 0.04, acc[1] * 0.04, acc[2] * 0.04)
                if is_fluid <= 0.5:
                    chi_new = 0.0
                else:
                    inv3 = 1.0 / 3.0
                    c_sum = 0.0
                    for ix in (0, -1, 1):
                        for iz in (0, -1, 1):
                            for iy in (0, -1, 1):
                                pt = (pos[0] + ix * inv3 * dx, pos[1] + iy * inv3 * dx, pos[2] + iz * inv3 * dx)
                                ph_c, _ = sample_two_level_brick_py(b32, cg, (0.0, 0.0, 0.0), rot_t32, demi32, pt)
                                c_sum += min(max(0.5 - ph_c * (3.0 / dx), 0.0), 1.0)
                    chi_new = (c_sum / 27.0) * is_fluid
            cell["pair"][0]["pair"][1]["pair"][0] = float(phi)
            cell["pair"][0]["pair"][1]["pair"][1] = float(chi_new)
            cell["pair"][1]["pair"][1]["pair"][1]["pair"][1] = vec3(op)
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
    return {
        "id": "sk0_sdf_two_level_hull",
        "max_dispatches": 1,
        "max_w_dyn": 16500.0,
        "tests": tests,
    }


def build_sk0_two_level_craft_tests(existing_sk_problems: list[dict]) -> dict:
    """Golden fixture for `sk0_sdf_two_level_craft` (TwoLevelBrick hull + analytic 3D H105 hydrofoil/strut CSG)."""
    ref_entry = next(p for p in existing_sk_problems if p["id"] == "sk0_sdf_brick_hull")
    ref_t = ref_entry["tests"][0]
    grid_in = copy.deepcopy(ref_t["in"][0])
    cfg = copy.deepcopy(ref_t["in"][6])

    dx = float(np.float32(cfg["pair"][0]["pair"][0]["pair"][0]["pair"][1]))
    hull19 = cfg["pair"][1]
    eps_sdf = float(np.float32(hull19["pair"][0]["pair"][1]["pair"][1]))
    pose7 = hull19["pair"][1]["pair"][0]
    cg = tuple(float(np.float32(x)) for x in unpack_vec3(pose7["pair"][0]))
    q1 = unpack_complex(pose7["pair"][1]["pair"][0])
    q2 = unpack_complex(pose7["pair"][1]["pair"][1])
    q32 = tuple(float(np.float32(x)) for x in (q1[0], q1[1], q2[0], q2[1]))
    demi32 = float(np.float32(0.0))

    brick = build_two_level_brick_py(
        exact_fn=lambda x, y, z: analytic_wigley_phi_body(x, y, z, 0.36, 0.08, 0.05, 0.04, 0.0),
        fine_dims=(8, 6, 6),
        fine_origin=(-0.22, 0.0, -0.08),
        fine_spacing=(0.44 / 7.0, 0.14 / 5.0, 0.18 / 5.0),
        coarse_dims=(6, 4, 4),
        coarse_origin=(-0.35, 0.0, -0.20),
        coarse_spacing=(0.70 / 5.0, 0.24 / 3.0, 0.40 / 3.0),
        block_size=4,
        band=0.06,
        sym_axis=1,
        sym_value=0.0,
    )
    b32 = dict(brick)
    b32["pool_f64"] = brick["pool_f32"].astype(np.float64)
    b32["coarse_f64"] = brick["coarse_f32"].astype(np.float64)
    b32["fine_origin"] = tuple(float(np.float32(x)) for x in brick["fine_origin"])
    b32["fine_spacing"] = tuple(float(np.float32(x)) for x in brick["fine_spacing"])
    b32["coarse_origin"] = tuple(float(np.float32(x)) for x in brick["coarse_origin"])
    b32["coarse_spacing"] = tuple(float(np.float32(x)) for x in brick["coarse_spacing"])
    b32["sym_value"] = float(np.float32(brick["sym_value"]))

    q_strut = (math.cos(-0.25 * math.pi), math.sin(-0.25 * math.pi), 0.0, 0.0)
    main_wing = Foil3D(
        section_kwargs=dict(thickness=0.14, camber=0.025),
        span_min=0.0, span_max=0.11,
        chord_root=0.12, chord_tip=0.08,
        sweep_tip=0.03, dihedral_tip=0.015,
        twist_root=math.radians(3.0), twist_tip=math.radians(0.0),
        tip_radius=0.002, cap_min=False,
        mount_origin=(-0.05, 0.0, -0.10), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.015, active=True,
    )
    t_strut = Foil3D(
        section_kwargs=dict(thickness=0.12, camber=0.0, teThickness=0.004),
        span_min=0.0, span_max=0.10,
        chord_root=0.08, chord_tip=0.06,
        tip_radius=0.002, cap_min=True,
        mount_origin=(-0.02, 0.0, 0.0), mount_quat=q_strut,
        sym_axis=-1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.012, active=True,
    )
    foils4 = [main_wing, t_strut, Foil3D(active=False), Foil3D(active=False)]

    grid_out = copy.deepcopy(grid_in)
    n_foil_changed = 0
    for cell in grid_out:
        bc = float(cell["pair"][0]["pair"][0]["pair"][1])
        pos = tuple(float(np.float32(x)) for x in unpack_vec3(cell["pair"][1]["pair"][0]))
        phi_craft, _ = eval_two_level_craft_py(b32, cg, (0.0, 0.0, 0.0), q32, demi32, foils4, pos, use_obb_skip=True)
        phi_hull, _ = sample_two_level_brick_py(b32, cg, (0.0, 0.0, 0.0), quat_to_rot_transpose(q32), demi32, pos)
        is_fluid = 1.0 if bc > -1.125 else 0.0
        if bc < -1.75 or phi_craft >= 1.05 * dx:
            op = (1.0, 1.0, 1.0)
            chi_craft = 0.0
        elif phi_craft <= -1.05 * dx:
            op = (0.0, 0.0, 0.0)
            chi_craft = is_fluid
        else:
            acc = [0.0, 0.0, 0.0]
            for n_s in range(75):
                ax = n_s // 25
                r_s = n_s % 25
                u_s = ((r_s // 5) - 2) * 0.2
                v_s = ((r_s % 5) - 2) * 0.2
                off = (0.5, u_s, v_s) if ax == 0 else ((u_s, 0.5, v_s) if ax == 1 else (u_s, v_s, 0.5))
                pt = (pos[0] + off[0] * dx, pos[1] + off[1] * dx, pos[2] + off[2] * dx)
                ph_s, _ = eval_two_level_craft_py(b32, cg, (0.0, 0.0, 0.0), q32, demi32, foils4, pt, use_obb_skip=True)
                acc[ax] += min(max(0.5 + ph_s * (5.0 / dx), 0.0), 1.0)
            op = (acc[0] * 0.04, acc[1] * 0.04, acc[2] * 0.04)
            if is_fluid <= 0.5:
                chi_craft = 0.0
            else:
                inv3 = 1.0 / 3.0
                c_sum = 0.0
                for ix in (0, -1, 1):
                    for iz in (0, -1, 1):
                        for iy in (0, -1, 1):
                            pt = (pos[0] + ix * inv3 * dx, pos[1] + iy * inv3 * dx, pos[2] + iz * inv3 * dx)
                            ph_c, _ = eval_two_level_craft_py(b32, cg, (0.0, 0.0, 0.0), q32, demi32, foils4, pt, use_obb_skip=True)
                            c_sum += min(max(0.5 - ph_c * (3.0 / dx), 0.0), 1.0)
                chi_craft = (c_sum / 27.0) * is_fluid
        chi_hull = smoothstep_chi(phi_hull, eps_sdf) * is_fluid
        if abs(chi_craft - chi_hull) > 1e-3:
            n_foil_changed += 1
        cell["pair"][0]["pair"][1]["pair"][0] = float(phi_craft)
        cell["pair"][0]["pair"][1]["pair"][1] = float(chi_craft)
        cell["pair"][1]["pair"][1]["pair"][1]["pair"][1] = vec3(op)
    assert n_foil_changed >= 2, f"sk0_sdf_two_level_craft: expected >=2 cells affected by foils, got {n_foil_changed}"
    print(f"sk0_sdf_two_level_craft[0]: foil-affected cells={n_foil_changed}")

    return {
        "id": "sk0_sdf_two_level_craft",
        "tol": 5e-5,
        "g3_budget": "F32 hybrid TwoLevelBrick + 3D H105 foil/strut CSG 3x3x3 cell-volume chi",
        "max_dispatches": 1,
        "max_w_dyn": 28000.0,
        "tests": [{
            "in": [
                grid_in,
                [float(x) for x in brick["pool_f32"]],
                [jint(int(s)) for s in brick["slots"]],
                [float(x) for x in brick["coarse_f32"]],
                encode_two_level_dims(brick),
                encode_two_level_geom(brick, as_f32=True),
                [pack_foil3d(f) for f in foils4],
                demi32,
                cfg,
            ],
            "out": grid_out,
        }],
    }


def _pos_smooth(v: np.ndarray, eps_u: float = 1e-6) -> np.ndarray:
    return 0.5 * (v + np.sqrt(v * v + eps_u * eps_u))


def _neg_smooth(v: np.ndarray, eps_u: float = 1e-6) -> np.ndarray:
    return 0.5 * (v - np.sqrt(v * v + eps_u * eps_u))


def _advect_upwind(q, fuxm, fuxp, fuym, fuyp, fuzm, fuzp, aps, inv_dx):
    axm, axp, aym, ayp, azm, azp = aps
    qxm, qxp = shift3d_zero(q, -1, 0, 0), shift3d_zero(q, 1, 0, 0)
    qym, qyp = shift3d_zero(q, 0, -1, 0), shift3d_zero(q, 0, 1, 0)
    qzm, qzp = shift3d_zero(q, 0, 0, -1), shift3d_zero(q, 0, 0, 1)
    return inv_dx * (
        axm * _pos_smooth(fuxm) * (q - qxm) + axp * _neg_smooth(fuxp) * (qxp - q)
        + aym * _pos_smooth(fuym) * (q - qym) + ayp * _neg_smooth(fuyp) * (qyp - q)
        + azm * _pos_smooth(fuzm) * (q - qzm) + azp * _neg_smooth(fuzp) * (qzp - q)
    )


def _vof_compress_face_flux(a_l, a_r, ux_l, uy_l, uz_l, ux_r, uy_r, uz_r, n_l, n_r, c_alpha_smooth):
    ufx = 0.5 * (ux_l + ux_r)
    ufy = 0.5 * (uy_l + uy_r)
    ufz = 0.5 * (uz_l + uz_r)
    u_mag = np.sqrt(ufx * ufx + ufy * ufy + ufz * ufz + 1.0e-12)
    vc = u_mag * 0.5 * (n_l + n_r)
    vc_pos = _pos_smooth(vc)
    vc_neg = _neg_smooth(vc)
    f_pos = _pos_smooth(a_l) * _pos_smooth(1.0 - a_r)
    f_neg = _pos_smooth(a_r) * _pos_smooth(1.0 - a_l)
    return c_alpha_smooth * (vc_pos * f_pos + vc_neg * f_neg)


def _vof_compress_div(a, ux, uy, uz, aps, gs_fm, inv_dx, c_alpha_smooth):
    axm, axp, aym, ayp, azm, azp = aps
    gsx, gsy, gsz = gs_fm
    inv_2dx = 0.5 * inv_dx
    eps_n2 = 1.0e-8 * inv_dx * inv_dx

    ax_m, ax_p = shift3d_zero(a, -1, 0, 0), shift3d_zero(a, 1, 0, 0)
    ay_m, ay_p = shift3d_zero(a, 0, -1, 0), shift3d_zero(a, 0, 1, 0)
    az_m, az_p = shift3d_zero(a, 0, 0, -1), shift3d_zero(a, 0, 0, 1)

    gx = inv_2dx * gsx * (axp * (ax_p - a) + axm * (a - ax_m))
    gy = inv_2dx * gsy * (ayp * (ay_p - a) + aym * (a - ay_m))
    gz = inv_2dx * gsz * (azp * (az_p - a) + azm * (a - az_m))
    inv_mag = 1.0 / np.sqrt(gx * gx + gy * gy + gz * gz + eps_n2)
    nx_h, ny_h, nz_h = gx * inv_mag, gy * inv_mag, gz * inv_mag

    ux_xm, ux_xp = shift3d_zero(ux, -1, 0, 0), shift3d_zero(ux, 1, 0, 0)
    uy_xm, uy_xp = shift3d_zero(uy, -1, 0, 0), shift3d_zero(uy, 1, 0, 0)
    uz_xm, uz_xp = shift3d_zero(uz, -1, 0, 0), shift3d_zero(uz, 1, 0, 0)
    ux_ym, ux_yp = shift3d_zero(ux, 0, -1, 0), shift3d_zero(ux, 0, 1, 0)
    uy_ym, uy_yp = shift3d_zero(uy, 0, -1, 0), shift3d_zero(uy, 0, 1, 0)
    uz_ym, uz_yp = shift3d_zero(uz, 0, -1, 0), shift3d_zero(uz, 0, 1, 0)
    ux_zm, ux_zp = shift3d_zero(ux, 0, 0, -1), shift3d_zero(ux, 0, 0, 1)
    uy_zm, uy_zp = shift3d_zero(uy, 0, 0, -1), shift3d_zero(uy, 0, 0, 1)
    uz_zm, uz_zp = shift3d_zero(uz, 0, 0, -1), shift3d_zero(uz, 0, 0, 1)

    nx_m, nx_p = shift3d_zero(nx_h, -1, 0, 0), shift3d_zero(nx_h, 1, 0, 0)
    ny_m, ny_p = shift3d_zero(ny_h, 0, -1, 0), shift3d_zero(ny_h, 0, 1, 0)
    nz_m, nz_p = shift3d_zero(nz_h, 0, 0, -1), shift3d_zero(nz_h, 0, 0, 1)

    fx_p = axp * _vof_compress_face_flux(a, ax_p, ux, uy, uz, ux_xp, uy_xp, uz_xp, nx_h, nx_p, c_alpha_smooth)
    fx_m = axm * _vof_compress_face_flux(ax_m, a, ux_xm, uy_xm, uz_xm, ux, uy, uz, nx_m, nx_h, c_alpha_smooth)
    fy_p = ayp * _vof_compress_face_flux(a, ay_p, ux, uy, uz, ux_yp, uy_yp, uz_yp, ny_h, ny_p, c_alpha_smooth)
    fy_m = aym * _vof_compress_face_flux(ay_m, a, ux_ym, uy_ym, uz_ym, ux, uy, uz, ny_m, ny_h, c_alpha_smooth)
    fz_p = azp * _vof_compress_face_flux(a, az_p, ux, uy, uz, ux_zp, uy_zp, uz_zp, nz_h, nz_p, c_alpha_smooth)
    fz_m = azm * _vof_compress_face_flux(az_m, a, ux_zm, uy_zm, uz_zm, ux, uy, uz, nz_m, nz_h, c_alpha_smooth)
    return inv_dx * ((fx_p - fx_m) + (fy_p - fy_m) + (fz_p - fz_m))


def _pcg_solve_f64(apply_a, diag_a, rhs, x0, tol, max_it):
    x = x0.copy()
    r = rhs - apply_a(x)
    bnorm = float(np.linalg.norm(rhs))
    scale = max(bnorm, 1.0)
    if float(np.linalg.norm(r)) <= tol * scale:
        return x, 0
    z = r / diag_a
    p = z.copy()
    rz = float(np.sum(r * z))
    for it in range(1, max_it + 1):
        ap = apply_a(p)
        pap = float(np.sum(p * ap))
        if abs(pap) < 1e-30:
            break
        alpha = rz / pap
        x = x + alpha * p
        r = r - alpha * ap
        if float(np.linalg.norm(r)) <= tol * scale:
            return x, it
        z = r / diag_a
        rz_new = float(np.sum(r * z))
        beta = rz_new / rz if abs(rz) > 1e-30 else 0.0
        p = z + beta * p
        rz = rz_new
    return x, max_it


def _softplus_min(x: np.ndarray, floor: float, tau: float) -> np.ndarray:
    u = (x - floor) / tau
    uc = np.clip(u, -20.0, 20.0)
    sp = np.log(np.exp(uc) + 1.0)
    lo = np.where(u < -20.0, 0.0, sp)
    su = np.where(u > 20.0, u, lo)
    return floor + tau * su


def _wave_vert_profile_smooth(z_rel: np.ndarray, eta: np.ndarray, k: float, depth: float):
    d = z_rel - eta
    tau = 1.0e-3 * max(depth, 1.0e-2)
    zw = 0.5 * (d - np.sqrt(d * d + tau * tau))
    s_lo = _softplus_min(zw + depth, 0.0, tau)
    sz = depth - _softplus_min(depth - s_lo, 0.0, tau)
    kh_safe = float(_softplus_min(np.array(k * depth), 0.05, 0.01))
    ep = np.exp(k * (sz - depth))
    em = np.exp(-k * (sz + depth))
    e0 = math.exp(-2.0 * kh_safe)
    return ep, em, max(1.0 - e0, 1.0e-6), 1.0 + e0


def _wave_alpha_smooth(z_rel: np.ndarray, eta: np.ndarray, width: float) -> np.ndarray:
    u = np.clip((2.0 * (z_rel - eta)) / max(width, 1.0e-6), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(u))


def _encode_wave(wave: dict):
    return rtuple(
        rtuple(float(wave["amp"]), rtuple(float(wave["kx"]), float(wave["ky"]))),
        rtuple(
            rtuple(float(wave["omega0"]), float(wave["omegaE"])),
            rtuple(float(wave["phase0"]), float(wave["depth"])),
        ),
    )


def _encode_sea_comp(c: dict):
    return rtuple(
        rtuple(float(c["amp"]), rtuple(float(c["kx"]), float(c["ky"]))),
        rtuple(float(c["omega0"]), rtuple(float(c["omegaE"]), float(c["phase0"]))),
    )


def _eval_stokes_sea_target(px, py, z_rel, sp_wave, t_next, dx, u_inf, rho_water, grav_z, wave, sea_comps, sea_enable):
    active = sp_wave > 0.0
    w_amp = wave["amp"]
    w_kx, w_ky = wave["kx"], wave["ky"]
    w_om0, w_ome = wave["omega0"], wave["omegaE"]
    w_ph0, w_depth = wave["phase0"], wave["depth"]
    w_k = math.sqrt(w_kx * w_kx + w_ky * w_ky + 1.0e-12)
    psi = w_kx * px + w_ky * py - (w_ph0 + w_ome * t_next)
    cp = np.cos(psi)
    sp = np.sin(psi)
    eta_p = w_amp * cp + 0.5 * w_k * (w_amp ** 2) * (2.0 * cp * cp - 1.0)
    eta_s = np.zeros_like(eta_p)
    if sea_enable != 0:
        for c in sea_comps:
            psi_c = c["kx"] * px + c["ky"] * py - (c["phase0"] + c["omegaE"] * t_next)
            eta_s = eta_s + np.where(active, c["amp"] * np.cos(psi_c), 0.0)
    eta = np.where(active, eta_p + eta_s, 0.0)
    a_w = _wave_alpha_smooth(z_rel, eta, dx)
    ep, em, den_s, den_c = _wave_vert_profile_smooth(z_rel, eta, w_k, w_depth)
    u_orb = w_amp * w_om0 * ((ep + em) / den_s) * cp
    vx = u_inf + u_orb * (w_kx / w_k)
    vy = u_orb * (w_ky / w_k)
    vz = w_amp * w_om0 * ((ep - em) / den_s) * sp
    prgh = rho_water * grav_z * eta_p * ((ep + em) / den_c) * a_w
    if sea_enable != 0:
        vx_s = np.zeros_like(vx)
        vy_s = np.zeros_like(vy)
        vz_s = np.zeros_like(vz)
        p_s = np.zeros_like(prgh)
        for c in sea_comps:
            kc = math.sqrt(c["kx"] ** 2 + c["ky"] ** 2 + 1.0e-12)
            psi_c = c["kx"] * px + c["ky"] * py - (c["phase0"] + c["omegaE"] * t_next)
            ep_c, em_c, ds_c, dc_c = _wave_vert_profile_smooth(z_rel, eta, kc, w_depth)
            uo_c = c["amp"] * c["omega0"] * ((ep_c + em_c) / ds_c) * np.cos(psi_c)
            vx_s = vx_s + np.where(active, uo_c * (c["kx"] / kc), 0.0)
            vy_s = vy_s + np.where(active, uo_c * (c["ky"] / kc), 0.0)
            vz_s = vz_s + np.where(active, c["amp"] * c["omega0"] * ((ep_c - em_c) / ds_c) * np.sin(psi_c), 0.0)
            p_s = p_s + np.where(active, c["amp"] * np.cos(psi_c) * ((ep_c + em_c) / dc_c), 0.0)
        vx = vx + vx_s
        vy = vy + vy_s
        vz = vz + vz_s
        prgh = prgh + rho_water * grav_z * p_s * a_w
    a_w = np.where(active, a_w, 0.0)
    vx = np.where(active, vx, 0.0)
    vy = np.where(active, vy, 0.0)
    vz = np.where(active, vz, 0.0)
    prgh = np.where(active, prgh, 0.0)
    return a_w, vx, vy, vz, prgh


def build_sk_evolve_two_level_fsi_test(as_f32: bool = False):
    brick = make_compact_two_level_brick()
    cg = (0.03, -0.02, 0.01)
    piv = (0.01, 0.01, -0.01)
    q = euler_to_quat(0.04, -0.03, 0.06)
    rot_t = quat_to_rot_transpose(q)
    demi = 0.28
    eps_sdf = 1.15

    dims, dx, pts, _, _, _, _, _ = build_uniform_smooth_grid_3x3x3(
        brick, cg, piv, rot_t, demi, eps_sdf
    )
    nx, ny, nz = dims

    # Exercise all 5 discrete BC topology tags (`BcFluid=0`, `BcWall=1`, `BcAtmosphere=2`,
    # `BcOpenOutlet=3`, `BcDirichletInlet=4`) decoupled from continuous `spongeW in [-1, 1]`.
    bc_tag = np.zeros(dims, dtype=np.int32)
    bc_tag[0, :, :] = 4      # BcDirichletInlet (outer x-min)
    bc_tag[2, :, :] = 3      # BcOpenOutlet
    bc_tag[0, 0, 0] = 1      # BcWall
    bc_tag[1, 2, 2] = 2      # BcAtmosphere

    # Active wave-maker (`spongeW > 0`) and calm absorbing beach (`spongeW < 0`):
    # `cutSpongeWaveWeight(w) = smooth5(w)`, `cutSpongeCalmWeight(w) = smooth5(-w)`
    # so inactive `spongeW == 0` and saturated `spongeW == ±1` cells are C^2-smooth for G4 central-FD.
    sponge_w = np.zeros(dims, dtype=np.float64)
    sponge_w[1, 0, :] = 0.45    # active incident wave-maker relaxation
    sponge_w[1, 1, 0] = 0.40    # active incident wave-maker relaxation
    sponge_w[1, 1, 2] = -0.45   # active calm absorbing beach relaxation

    def _smooth5(x: np.ndarray) -> np.ndarray:
        u = np.clip(x, 0.0, 1.0)
        return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)

    is_x_min = 1.0 - shift3d_zero(np.ones(dims, dtype=np.float64), -1, 0, 0)
    fm = np.isin(bc_tag, (0, 3, 4)).astype(np.float64)
    nw = (bc_tag != 1).astype(np.float64)
    in_mask = is_x_min * (bc_tag == 4).astype(np.float64)
    out_mask = (bc_tag == 3).astype(np.float64)
    p_free = fm * (1.0 - out_mask)
    sp_wave = fm * _smooth5(sponge_w)
    sp_calm = fm * _smooth5(-sponge_w)

    # Active analytic 3D H105 main hydrofoil + vertical strut composed with the two-level hull via smooth-union CSG.
    # Placed smoothly relative to the 3x3x3 test grid so active fluid cells stay inside 0.02 < chi < 0.98 and
    # away from span-cap/OBB/symmetry boundaries for exact G4 central-FD vs .vjp parity.
    q_strut = euler_to_quat(-0.5 * math.pi, 0.0, 0.0)
    main_wing = Foil3D(
        section_kwargs=dict(thickness=0.14, camber=0.025, xCamber=0.62),
        span_min=0.0, span_max=0.55,
        chord_root=0.28, chord_tip=0.18,
        sweep_tip=0.10, dihedral_tip=0.04,
        twist_root=math.radians(3.0), twist_tip=math.radians(0.5),
        d_thickness_tip=-0.02, d_camber_tip=-0.005,
        tip_radius=0.008, cap_min=False,
        mount_origin=(-0.50, 0.0, -0.35), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.18, active=True,
    )
    t_strut = Foil3D(
        section_kwargs=dict(thickness=0.12, camber=0.0, teThickness=0.004),
        span_min=0.0, span_max=0.38,
        chord_root=0.20, chord_tip=0.15,
        sweep_tip=0.02, dihedral_tip=0.0,
        twist_root=0.0, twist_tip=0.0,
        tip_radius=0.006, cap_min=True,
        mount_origin=(-0.48, 0.0, 0.02), mount_quat=q_strut,
        sym_axis=-1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.14, active=True,
    )
    foils4 = [main_wing, t_strut, Foil3D(active=False), Foil3D(active=False)]

    chi = np.zeros(dims, dtype=np.float64)
    n_fine = 0
    n_coarse = 0
    n_foil_affected = 0
    idx = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                phi_hull, _ = sample_two_level_brick_py(brick, cg, piv, rot_t, demi, pts[idx])
                phi_craft, _ = eval_two_level_craft_py(brick, cg, piv, q, demi, foils4, pts[idx], use_obb_skip=True)
                chi_hull = smoothstep_chi(phi_hull, eps_sdf) * fm[ix, iy, iz]
                chi_craft = smoothstep_chi(phi_craft, eps_sdf) * fm[ix, iy, iz]
                if fm[ix, iy, iz] > 0.5:
                    assert 0.01 < chi_craft < 0.99, (
                        f"sk_evolve pt {(ix, iy, iz)} left smooth chi band: phi_craft={phi_craft}, chi={chi_craft}"
                    )
                    if abs(chi_craft - chi_hull) > 1e-3:
                        n_foil_affected += 1
                    is_fine, _ = classify_point_fine_or_coarse(brick, cg, piv, rot_t, demi, pts[idx])
                    if is_fine:
                        n_fine += 1
                    else:
                        n_coarse += 1
                chi[ix, iy, iz] = chi_craft
                idx += 1
    assert n_fine >= 4 and n_coarse >= 4, f"need both fine ({n_fine}) and coarse ({n_coarse}) fluid cells"
    assert n_foil_affected >= 4, f"expected >=4 fluid cells modified by active foils, got {n_foil_affected}"

    dt = 0.012
    steps = 5

    rho_water = 1.0
    rho_air = 0.2
    nu = 0.03
    nu_alpha = 0.025
    gamma_brink = 10.0
    u_inf = 0.45
    grav_z = 0.15
    z_ref = 0.08
    c_alpha_smooth = 0.75
    pcg_max_it = 80
    pcg_tol = 5.0e-7 if as_f32 else 1.0e-10
    sigma_factor = 1.0e-6 if as_f32 else 1.0e-10

    # Primary directional Stokes wave + 2 irregular linear Airy components (small K=2 keeps G4 FD fast)
    wave = dict(
        amp=0.045, kx=1.40, ky=0.35,
        omega0=1.25, omegaE=1.25 + 1.40 * u_inf,
        phase0=0.40, depth=1.10,
    )
    sea_comps = [
        dict(amp=0.018, kx=1.85, ky=-0.25, omega0=1.45, omegaE=1.45 + 1.85 * u_inf, phase0=0.90),
        dict(amp=0.014, kx=1.15, ky=0.55, omega0=1.12, omegaE=1.12 + 1.15 * u_inf, phase0=-0.50),
    ]
    sea_enable = 1

    alpha = np.zeros(dims, dtype=np.float64)
    ux = np.zeros(dims, dtype=np.float64)
    uy = np.zeros(dims, dtype=np.float64)
    uz = np.zeros(dims, dtype=np.float64)
    p_arr = np.zeros(dims, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                alpha[ix, iy, iz] = 0.55 - 0.16 * (iz - 1) + 0.05 * math.sin(0.9 * ix + 0.7 * iy)
                ux[ix, iy, iz] = 0.40 + 0.06 * math.cos(0.8 * iy + 0.5 * iz)
                uy[ix, iy, iz] = 0.05 * math.sin(1.1 * ix - 0.6 * iz)
                uz[ix, iy, iz] = -0.04 * math.cos(0.7 * ix + 0.9 * iy)
                p_arr[ix, iy, iz] = 0.12 + 0.05 * (1 - iz) + 0.03 * math.sin(0.6 * ix + 0.8 * iy)

    bc_tag_flat = [jint(int(x)) for x in bc_tag.reshape(-1)]
    sponge_w_flat = [float(x) for x in sponge_w.reshape(-1)]
    alpha0_flat = [float(x) for x in alpha.reshape(-1)]
    vel0_flat = [vec3((ux.reshape(-1)[i], uy.reshape(-1)[i], uz.reshape(-1)[i])) for i in range(nx * ny * nz)]
    p0_flat = [float(x) for x in p_arr.reshape(-1)]

    inv_dx = 1.0 / dx
    inv_2dx = 0.5 * inv_dx
    inv_dx2 = inv_dx * inv_dx
    inv_dt = 1.0 / dt
    sigma_reg = sigma_factor * inv_dx2 / rho_water
    d_pin = inv_dx2 / rho_water

    aps, (cxm, cxp, fmxm, fmxp) = compute_face_apertures(chi, fm)
    fmym, fmyp = shift3d_zero(fm, 0, -1, 0), shift3d_zero(fm, 0, 1, 0)
    fmzm, fmzp = shift3d_zero(fm, 0, 0, -1), shift3d_zero(fm, 0, 0, 1)

    ap_ps, (_, _, nwxm, nwxp) = compute_face_apertures(chi, nw)
    apx_re, apx_im, apy_re, apy_im, apz_re, apz_im = ap_ps
    nwym, nwyp = shift3d_zero(nw, 0, -1, 0), shift3d_zero(nw, 0, 1, 0)
    nwzm, nwzp = shift3d_zero(nw, 0, 0, -1), shift3d_zero(nw, 0, 0, 1)

    gx_scale = 2.0 / np.maximum(nw * (nwxm + nwxp), 1.0)
    gy_scale = 2.0 / np.maximum(nw * (nwym + nwyp), 1.0)
    gz_scale = 2.0 / np.maximum(nw * (nwzm + nwzp), 1.0)

    gs_fm = (
        2.0 / np.maximum(fm * (fmxm + fmxp), 1.0),
        2.0 / np.maximum(fm * (fmym + fmyp), 1.0),
        2.0 / np.maximum(fm * (fmzm + fmzp), 1.0),
    )

    in_flux_w = in_mask * (1.0 - nwxm) * (1.0 - chi) * u_inf
    chi_in = _smooth5(2.0 * chi - 1.0)
    brink_denom = 1.0 + dt * gamma_brink * chi_in
    px_arr = np.array([pt[0] for pt in pts], dtype=np.float64).reshape(dims)
    py_arr = np.array([pt[1] for pt in pts], dtype=np.float64).reshape(dims)
    z_arr = np.array([pt[2] - z_ref for pt in pts], dtype=np.float64).reshape(dims)
    alpha_calm = _wave_alpha_smooth(z_arr, np.zeros_like(z_arr), dx)
    gz_xm = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, -1, 0, 0))
    gz_xp = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, 1, 0, 0))
    gz_ym = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, 0, -1, 0))
    gz_yp = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, 0, 1, 0))
    gz_zm = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, 0, 0, -1))
    gz_zp = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, 0, 0, 1))
    dt_over_dx = dt * inv_dx
    cym, cyp = shift3d_zero(chi, 0, -1, 0), shift3d_zero(chi, 0, 1, 0)
    czm, czp = shift3d_zero(chi, 0, 0, -1), shift3d_zero(chi, 0, 0, 1)
    grad_chi_x = fm * inv_2dx * (fmxp * (cxp - chi) + fmxm * (chi - cxm))
    grad_chi_y = fm * inv_2dx * (fmyp * (cyp - chi) + fmym * (chi - cym))
    grad_chi_z = fm * inv_2dx * (fmzp * (czp - chi) + fmzm * (chi - czm))

    # Sanity check: uniform scalar stays identically constant under smooth-upwind advection across cut cells!
    a_uni = np.ones(dims, dtype=np.float64)
    fuxm0 = 0.5 * (ux + shift3d_zero(ux, -1, 0, 0))
    fuxp0 = 0.5 * (ux + shift3d_zero(ux, 1, 0, 0))
    fuym0 = 0.5 * (uy + shift3d_zero(uy, 0, -1, 0))
    fuyp0 = 0.5 * (uy + shift3d_zero(uy, 0, 1, 0))
    fuzm0 = 0.5 * (uz + shift3d_zero(uz, 0, 0, -1))
    fuzp0 = 0.5 * (uz + shift3d_zero(uz, 0, 0, 1))
    adv_uni = _advect_upwind(a_uni, fuxm0, fuxp0, fuym0, fuyp0, fuzm0, fuzp0, aps, inv_dx)
    assert np.max(np.abs(adv_uni)) < 1e-15, f"uniform fluid drift: {np.max(np.abs(adv_uni))}"

    a = alpha.copy()
    u_x, u_y, u_z = ux.copy(), uy.copy(), uz.copy()
    p = p_arr.copy()
    t_cur = 0.0
    max_pcg_it = 0
    for _ in range(steps):
        t_next = t_cur + dt
        fuxm = 0.5 * (u_x + shift3d_zero(u_x, -1, 0, 0))
        fuxp = 0.5 * (u_x + shift3d_zero(u_x, 1, 0, 0))
        fuym = 0.5 * (u_y + shift3d_zero(u_y, 0, -1, 0))
        fuyp = 0.5 * (u_y + shift3d_zero(u_y, 0, 1, 0))
        fuzm = 0.5 * (u_z + shift3d_zero(u_z, 0, 0, -1))
        fuzp = 0.5 * (u_z + shift3d_zero(u_z, 0, 0, 1))

        a_w, vx_w, vy_w, vz_w, prgh_w = _eval_stokes_sea_target(
            px_arr, py_arr, z_arr, sp_wave, t_next, dx, u_inf, rho_water, grav_z, wave, sea_comps, sea_enable
        )

        # 1. Smooth-upwind VOF advection + C-infinity conservative compression + diffusion + wave/beach relaxation
        adv_a = _advect_upwind(a, fuxm, fuxp, fuym, fuyp, fuzm, fuzp, aps, inv_dx)
        div_c = _vof_compress_div(a, u_x, u_y, u_z, aps, gs_fm, inv_dx, c_alpha_smooth)
        assert abs(float(np.sum(fm * div_c))) < 1e-13, f"compression flux non-conservative: {np.sum(fm * div_c)}"
        lap_a = cut_laplacian_from_ap(a, aps, inv_dx2)
        a_step = a + dt * fm * (-adv_a - div_c + nu_alpha * lap_a)
        a_sp1 = a_step + (a_w - a_step) * sp_wave
        a_sp2 = a_sp1 + (alpha_calm - a_sp1) * sp_calm
        a_next = in_mask * alpha + (1.0 - in_mask) * a_sp2
        assert np.all((a_next > 0.02) & (a_next < 0.98)), f"alpha left smooth clamp range: [{a_next.min()}, {a_next.max()}]"

        # 2. Nonlinear momentum predictor (u*) + wave/beach velocity relaxation
        adv_ux = _advect_upwind(u_x, fuxm, fuxp, fuym, fuyp, fuzm, fuzp, aps, inv_dx)
        adv_uy = _advect_upwind(u_y, fuxm, fuxp, fuym, fuyp, fuzm, fuzp, aps, inv_dx)
        adv_uz = _advect_upwind(u_z, fuxm, fuxp, fuym, fuyp, fuzm, fuzp, aps, inv_dx)
        lap_ux = cut_laplacian_from_ap(u_x, aps, inv_dx2)
        lap_uy = cut_laplacian_from_ap(u_y, aps, inv_dx2)
        lap_uz = cut_laplacian_from_ap(u_z, aps, inv_dx2)

        ux_pred = fm * (u_x + dt * (-adv_ux + nu * lap_ux)) / brink_denom
        uy_pred = fm * (u_y + dt * (-adv_uy + nu * lap_uy)) / brink_denom
        uz_pred = fm * (u_z + dt * (-adv_uz + nu * lap_uz)) / brink_denom

        ux_in = (1.0 - chi) * u_inf
        ux_sp = (ux_pred + ((1.0 - chi) * vx_w - ux_pred) * sp_wave)
        ux_sp = ux_sp + (ux_in - ux_sp) * sp_calm
        uy_sp = (uy_pred + ((1.0 - chi) * vy_w - uy_pred) * sp_wave) * (1.0 - sp_calm)
        uz_sp = (uz_pred + ((1.0 - chi) * vz_w - uz_pred) * sp_wave) * (1.0 - sp_calm)

        ux_s = in_mask * ux_in + (1.0 - in_mask) * ux_sp
        uy_s = (1.0 - in_mask) * uy_sp
        uz_s = (1.0 - in_mask) * uz_sp

        # 3. SPD variable-density Brinkman-consistent p_rgh pressure-Poisson projection
        rho_phys = rho_air + (rho_water - rho_air) * np.clip(a_next, 0.0, 1.0)
        rho_eff = rho_phys * brink_denom
        rxm, rxp = shift3d_zero(rho_eff, -1, 0, 0), shift3d_zero(rho_eff, 1, 0, 0)
        rym, ryp = shift3d_zero(rho_eff, 0, -1, 0), shift3d_zero(rho_eff, 0, 1, 0)
        rzm, rzp = shift3d_zero(rho_eff, 0, 0, -1), shift3d_zero(rho_eff, 0, 0, 1)

        bx_re = apx_re * 2.0 / (rho_eff + fmxm * rxm + (1.0 - fmxm) * rho_eff)
        bx_im = apx_im * 2.0 / (rho_eff + fmxp * rxp + (1.0 - fmxp) * rho_eff)
        by_re = apy_re * 2.0 / (rho_eff + fmym * rym + (1.0 - fmym) * rho_eff)
        by_im = apy_im * 2.0 / (rho_eff + fmyp * ryp + (1.0 - fmyp) * rho_eff)
        bz_re = apz_re * 2.0 / (rho_eff + fmzm * rzm + (1.0 - fmzm) * rho_eff)
        bz_im = apz_im * 2.0 / (rho_eff + fmzp * rzp + (1.0 - fmzp) * rho_eff)

        rpxm, rpxp = shift3d_zero(rho_phys, -1, 0, 0), shift3d_zero(rho_phys, 1, 0, 0)
        rpym, rpyp = shift3d_zero(rho_phys, 0, -1, 0), shift3d_zero(rho_phys, 0, 1, 0)
        rpzm, rpzp = shift3d_zero(rho_phys, 0, 0, -1), shift3d_zero(rho_phys, 0, 0, 1)
        qx_re, qx_im = gz_xm * fmxm * (rho_phys - rpxm), gz_xp * fmxp * (rpxp - rho_phys)
        qy_re, qy_im = gz_ym * fmym * (rho_phys - rpym), gz_yp * fmyp * (rpyp - rho_phys)
        qz_re, qz_im = gz_zm * fmzm * (rho_phys - rpzm), gz_zp * fmzp * (rpzp - rho_phys)

        usxm, usxp = shift3d_zero(ux_s, -1, 0, 0), shift3d_zero(ux_s, 1, 0, 0)
        usym, usyp = shift3d_zero(uy_s, 0, -1, 0), shift3d_zero(uy_s, 0, 1, 0)
        uszm, uszp = shift3d_zero(uz_s, 0, 0, -1), shift3d_zero(uz_s, 0, 0, 1)

        flx_e = apx_im * (ux_s + 0.5 * fmxp * (usxp - ux_s)) + dt_over_dx * bx_im * qx_im
        flx_w = apx_re * (ux_s + 0.5 * fmxm * (usxm - ux_s)) + dt_over_dx * bx_re * qx_re + in_flux_w
        fly_n = apy_im * (uy_s + 0.5 * fmyp * (usyp - uy_s)) + dt_over_dx * by_im * qy_im
        fly_s = apy_re * (uy_s + 0.5 * fmym * (usym - uy_s)) + dt_over_dx * by_re * qy_re
        flz_t = apz_im * (uz_s + 0.5 * fmzp * (uszp - uz_s)) + dt_over_dx * bz_im * qz_im
        flz_b = apz_re * (uz_s + 0.5 * fmzm * (uszm - uz_s)) + dt_over_dx * bz_re * qz_re

        div_us = inv_dx * ((flx_e - flx_w) + (fly_n - fly_s) + (flz_t - flz_b))
        rhs = p_free * (-inv_dt * div_us)
        diag_a = p_free * (inv_dx2 * (bx_re + bx_im + by_re + by_im + bz_re + bz_im) + sigma_reg) + (1.0 - p_free) * d_pin

        def apply_a(v):
            vm = p_free * v
            vxm, vxp = shift3d_zero(vm, -1, 0, 0), shift3d_zero(vm, 1, 0, 0)
            vym, vyp = shift3d_zero(vm, 0, -1, 0), shift3d_zero(vm, 0, 1, 0)
            vzm, vzp = shift3d_zero(vm, 0, 0, -1), shift3d_zero(vm, 0, 0, 1)
            av_free = inv_dx2 * (
                bx_re * (vm - vxm) + bx_im * (vm - vxp)
                + by_re * (vm - vym) + by_im * (vm - vyp)
                + bz_re * (vm - vzm) + bz_im * (vm - vzp)
            ) + sigma_reg * vm
            return p_free * av_free + (1.0 - p_free) * (d_pin * v)

        p_solved, it_used = _pcg_solve_f64(apply_a, diag_a, rhs, p_free * p, pcg_tol, pcg_max_it)
        max_pcg_it = max(max_pcg_it, it_used)
        p_base = p_free * p_solved
        p_sp = (p_base + (prgh_w - p_base) * sp_wave) * (1.0 - sp_calm)
        p_next = p_free * p_sp

        # 4. Matched face-mobility p_rgh velocity correction + wave/beach relaxation
        pxm, pxp = shift3d_zero(p_next, -1, 0, 0), shift3d_zero(p_next, 1, 0, 0)
        pym, pyp = shift3d_zero(p_next, 0, -1, 0), shift3d_zero(p_next, 0, 1, 0)
        pzm, pzp = shift3d_zero(p_next, 0, 0, -1), shift3d_zero(p_next, 0, 0, 1)

        gpx = inv_2dx * gx_scale * (bx_im * ((pxp - p_next) - qx_im) + bx_re * ((p_next - pxm) - qx_re))
        gpy = inv_2dx * gy_scale * (by_im * ((pyp - p_next) - qy_im) + by_re * ((p_next - pym) - qy_re))
        gpz = inv_2dx * gz_scale * (bz_im * ((pzp - p_next) - qz_im) + bz_re * ((p_next - pzm) - qz_re))

        ux_c = fm * (ux_s - dt * gpx)
        uy_c = fm * (uy_s - dt * gpy)
        uz_c = fm * (uz_s - dt * gpz)
        ux_cs = ux_c + ((1.0 - chi) * vx_w - ux_c) * sp_wave
        ux_cs = ux_cs + (ux_in - ux_cs) * sp_calm
        uy_cs = (uy_c + ((1.0 - chi) * vy_w - uy_c) * sp_wave) * (1.0 - sp_calm)
        uz_cs = (uz_c + ((1.0 - chi) * vz_w - uz_c) * sp_wave) * (1.0 - sp_calm)

        ux_next = in_mask * ux_in + (1.0 - in_mask) * ux_cs
        uy_next = (1.0 - in_mask) * uy_cs
        uz_next = (1.0 - in_mask) * uz_cs
        cell_vol = dx ** 3
        p_tot = p_next - rho_phys * grav_z * z_arr
        g_sq = grad_chi_x ** 2 + grad_chi_y ** 2 + grad_chi_z ** 2
        ds_mag = (g_sq / np.sqrt(g_sq + 1.0e-12)) * cell_vol
        visc_x = ux_next * (nu * rho_phys * ds_mag * inv_dx)
        brink_x = (gamma_brink * ux_next + (ux_next - u_x) * inv_dt) * (chi_in * rho_phys * cell_vol)
        fx_step = float(np.sum(fm * (p_tot * grad_chi_x * cell_vol + visc_x + brink_x)))
        a, u_x, u_y, u_z, p, t_cur = a_next, ux_next, uy_next, uz_next, p_next, t_next

    out = fx_step

    phys_enc = rtuple(
        rho_water, rho_air, nu, nu_alpha, gamma_brink, u_inf, grav_z, z_ref, c_alpha_smooth, jint(pcg_max_it)
    )
    prob_id = "sk_evolve_two_level_fsi_f32" if as_f32 else "sk_evolve_two_level_fsi_f64"
    print(
        f"{prob_id}: dx={dx}, fine_cells={n_fine}, coarse_cells={n_coarse}, "
        f"foil_cells={n_foil_affected}, max_pcg_it={max_pcg_it}, out={out:.12f}"
    )
    prob = {
        "id": prob_id,
        "tol": 5e-5 if as_f32 else 1e-10,
        "max_dispatches": 580 if as_f32 else 650,
        "max_w_dyn": 3100.0 if as_f32 else 13950.0,
        "tests": [{
            "in": [
                [vec3(pt) for pt in pts],
                bc_tag_flat,
                sponge_w_flat,
                alpha0_flat,
                vel0_flat,
                p0_flat,
                rtuple(jint(nx), jint(ny), jint(nz)),
                dx,
                dt,
                jint(steps),
                phys_enc,
                _encode_wave(wave),
                [_encode_sea_comp(c) for c in sea_comps],
                jint(sea_enable),
                [float(x) for x in brick["pool_f64"]],
                [jint(int(s)) for s in brick["slots"]],
                [float(x) for x in brick["coarse_f64"]],
                encode_two_level_dims(brick),
                encode_two_level_geom(brick, as_f32=False),
                encode_pose(cg, piv, q, demi, as_f32=False),
                [pack_foil3d(f) for f in foils4],
                eps_sdf,
            ],
            "out": out,
        }],
    }
    if as_f32:
        prob["g3_budget"] = (
            "F32 5-step cut-cell two-phase VOF + Brinkman + 4-level MG-PCG (tol=5e-7) "
            "vs 64-bit Python oracle (~1e-5 rel F32 accumulation across 5 coupled steps)"
        )
    return prob


def _quat_normalize_py(q):
    qw, qx, qy, qz = q
    inv = 1.0 / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz + 1.0e-24)
    return (qw * inv, qx * inv, qy * inv, qz * inv)


def _quat_mul_py(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_to_euler_zyx_py(q):
    qw, qx, qy, qz = q
    roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    sinp = max(-0.999999, min(0.999999, 2.0 * (qw * qy - qz * qx)))
    pitch = math.atan2(sinp, math.sqrt(1.0 - sinp * sinp))
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return (roll, pitch, yaw)


def _rigid6_step_py(st, force_w, moment_w, cfg, dt):
    cg, quat, vel, omega, acc_eff, alpha_b_eff, limit_hits = st
    mass, ib, gravity, gamma, omega_moor, f_tare, m_tare, pos_lim, cg_ref, dof_mask = cfg
    act_t = [1.0 if ((dof_mask >> a) & 1) else 0.0 for a in range(3)]
    act_r = [1.0 if ((dof_mask >> (3 + a)) & 1) else 0.0 for a in range(3)]
    any_t = 1.0 if sum(act_t) > 0.5 else 0.0
    inv_m = any_t / (mass if any_t > 0.5 else 1.0)
    om = max(omega_moor, 0.0)
    k_xy = 1.25 * mass * om * om
    c_xy = 2.0 * 0.42 * 1.25 * mass * om
    k_psi = 1.25 * ib[2] * om * om
    c_psi = 2.0 * 0.42 * 1.25 * ib[2] * om
    _, _, yaw_cur = _quat_to_euler_zyx_py(quat)

    f_net = (
        force_w[0] - f_tare[0] - k_xy * (cg[0] - cg_ref[0]) - c_xy * vel[0],
        force_w[1] - f_tare[1] - k_xy * (cg[1] - cg_ref[1]) - c_xy * vel[1],
        force_w[2] - mass * gravity - f_tare[2],
    )
    m_world = (
        moment_w[0] - m_tare[0],
        moment_w[1] - m_tare[1],
        moment_w[2] - m_tare[2] - k_psi * yaw_cur - c_psi * omega[2],
    )

    cg_n, vel_n, acc_n = [], [], []
    hits_n = int(limit_hits)
    for a in range(3):
        act = act_t[a]
        a_new = act * ((1.0 - gamma) * acc_eff[a] + gamma * (f_net[a] * inv_m))
        v_raw = act * (vel[a] + dt * a_new)
        p_raw = cg[a] + act * (dt * v_raw)
        d_raw = p_raw - cg_ref[a]
        lim = pos_lim[a]
        d_clamped = max(-lim, min(lim, d_raw))
        p_new = (cg_ref[a] + d_clamped) if act > 0.5 else cg[a]
        over_hi = act > 0.5 and d_raw > lim
        over_lo = act > 0.5 and d_raw < -lim
        if over_hi or over_lo:
            hits_n += 1
        v_new = 0.0 if ((over_hi and v_raw > 0.0) or (over_lo and v_raw < 0.0)) else v_raw
        cg_n.append(p_new)
        vel_n.append(v_new)
        acc_n.append(a_new)

    rot_t = quat_to_rot_transpose(quat)
    wb_raw = [sum(rot_t[a][j] * omega[j] for j in range(3)) for a in range(3)]
    mb = [sum(rot_t[a][j] * m_world[j] for j in range(3)) for a in range(3)]
    wb = [act_r[a] * wb_raw[a] for a in range(3)]
    gyro = [
        (ib[2] - ib[1]) * wb[1] * wb[2],
        (ib[0] - ib[2]) * wb[2] * wb[0],
        (ib[1] - ib[0]) * wb[0] * wb[1],
    ]
    wb_new, ab_n = [], []
    for a in range(3):
        inv_i = act_r[a] / (ib[a] if act_r[a] > 0.5 else 1.0)
        a_new = act_r[a] * ((1.0 - gamma) * alpha_b_eff[a] + gamma * ((mb[a] - gyro[a]) * inv_i))
        wn = act_r[a] * (wb[a] + dt * a_new)
        wb_new.append(wn)
        ab_n.append(a_new)

    dth = [wb_new[a] * dt for a in range(3)]
    th2 = sum(x * x for x in dth)
    if th2 > 1.0e-16:
        th = math.sqrt(th2)
        c = math.cos(0.5 * th)
        s = math.sin(0.5 * th) / th
    else:
        c = 1.0 - 0.125 * th2
        s = 0.5 - th2 / 48.0
    dq = (c, s * dth[0], s * dth[1], s * dth[2])
    q_n = _quat_normalize_py(_quat_mul_py(quat, dq))
    rot_tn = quat_to_rot_transpose(q_n)
    # R_n = rot_tn^T maps body -> world
    omega_n = tuple(sum(rot_tn[j][i] * wb_new[j] for j in range(3)) for i in range(3))
    return (tuple(cg_n), q_n, tuple(vel_n), omega_n, tuple(acc_n), tuple(ab_n), hits_n)


def _encode_quat(q):
    return rtuple(rtuple(float(q[0]), float(q[1])), rtuple(float(q[2]), float(q[3])))


def _encode_rigid6_state(st):
    cg, q, vel, omega, acc, ab, limit_hits = st
    return rtuple(vec3(cg), _encode_quat(q), vec3(vel), vec3(omega), vec3(acc), vec3(ab), jint(limit_hits))


def _encode_rigid6_cfg(cfg):
    mass, ib, gravity, gamma, om, f_tare, m_tare, pos_lim, cg_ref, dof_mask = cfg
    return rtuple(
        float(mass), vec3(ib), float(gravity), float(gamma), float(om),
        vec3(f_tare), vec3(m_tare), vec3(pos_lim), vec3(cg_ref), jint(dof_mask),
    )


def _encode_fluid_state(a, ux, uy, uz, p):
    n = a.size
    return rtuple(
        [float(x) for x in a.reshape(-1)],
        [vec3((ux.reshape(-1)[i], uy.reshape(-1)[i], uz.reshape(-1)[i])) for i in range(n)],
        [float(x) for x in p.reshape(-1)],
    )


def _encode_6dof_out(cg, rpy, vel, omega, mean_f, mean_m, mean_mot_sq, limit_hits, wall_hits):
    return rtuple(
        vec3(cg), vec3(rpy), vec3(vel), vec3(omega),
        vec3(mean_f), vec3(mean_m), vec3(mean_mot_sq), jint(limit_hits), jint(wall_hits),
    )


def _run_6dof_step_py(
    a, u_x, u_y, u_z, p, rig, t_cur,
    pts, dims, dx, dt, alpha0,
    fm, nw, in_mask, p_free, sp_wave, sp_calm,
    fmxm, fmxp, fmym, fmyp, fmzm, fmzp,
    nwxm, nwxp, nwym, nwyp, nwzm, nwzp,
    gx_scale, gy_scale, gz_scale, gs_fm,
    px_arr, py_arr, z_arr, alpha_calm,
    gz_xm, gz_xp, gz_ym, gz_yp, gz_zm, gz_zp,
    phys, wave, sea_comps, sea_enable, rig_cfg,
    brick, piv, demi, foils4, eps_sdf,
    move_scale,
    sigma_factor: float = 1.0e-10,
    pcg_tol: float = 1.0e-10,
):
    rho_water, rho_air, nu, nu_alpha, gamma_brink, u_inf, grav_z, z_ref, c_alpha_smooth, pcg_max_it = phys
    nx, ny, nz = dims
    inv_dx = 1.0 / dx
    inv_2dx = 0.5 * inv_dx
    inv_dx2 = inv_dx * inv_dx
    inv_dt = 1.0 / dt
    dt_over_dx = dt * inv_dx
    sigma_reg = sigma_factor * inv_dx2 / rho_water
    d_pin = inv_dx2 / rho_water

    cg, q, vel_cg, omega_cg, _, _, _ = rig
    t_next = t_cur + dt

    # Evaluate hybrid craft chi at live pose
    chi = np.zeros(dims, dtype=np.float64)
    idx = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                phi_c, _ = eval_two_level_craft_py(brick, cg, piv, q, demi, foils4, pts[idx], use_obb_skip=True)
                chi_c = smoothstep_chi(phi_c, eps_sdf) * fm[ix, iy, iz]
                if fm[ix, iy, iz] > 0.5:
                    assert 0.01 < chi_c < 0.99, f"6dof pt {(ix, iy, iz)} left smooth chi band: chi={chi_c}"
                chi[ix, iy, iz] = chi_c
                idx += 1

    # 1 when the hull covers the center of a water cell next to a tank wall
    wall = 1.0 - nw
    next_to_wall = fm * np.maximum.reduce([
        shift3d_zero(wall, *(s * (ax == j) for j in range(3))) for ax in range(3) for s in (-1, 1)
    ])
    touch = int(np.any(chi * next_to_wall > 0.5))

    aps, (cxm, cxp, _, _) = compute_face_apertures(chi, fm)
    cym, cyp = shift3d_zero(chi, 0, -1, 0), shift3d_zero(chi, 0, 1, 0)
    czm, czp = shift3d_zero(chi, 0, 0, -1), shift3d_zero(chi, 0, 0, 1)
    ap_ps, _ = compute_face_apertures(chi, nw)
    apx_re, apx_im, apy_re, apy_im, apz_re, apz_im = ap_ps
    u_in = np.clip(2.0 * chi - 1.0, 0.0, 1.0)
    chi_in = u_in * u_in * u_in * (u_in * (u_in * 6.0 - 15.0) + 10.0)
    brink_denom = 1.0 + dt * gamma_brink * chi_in
    grad_chi_x = fm * inv_2dx * (fmxp * (cxp - chi) + fmxm * (chi - cxm))
    grad_chi_y = fm * inv_2dx * (fmyp * (cyp - chi) + fmym * (chi - cym))
    grad_chi_z = fm * inv_2dx * (fmzp * (czp - chi) + fmzm * (chi - czm))
    in_flux_w = in_mask * (1.0 - nwxm) * (1.0 - chi) * u_inf

    # Rigid-body velocity field ub = move_scale * (vel_cg + omega_cg x (pt - cg))
    rx = px_arr - cg[0]
    ry = py_arr - cg[1]
    rz = (z_arr + z_ref) - cg[2]
    ub_x = move_scale * (vel_cg[0] + omega_cg[1] * rz - omega_cg[2] * ry)
    ub_y = move_scale * (vel_cg[1] + omega_cg[2] * rx - omega_cg[0] * rz)
    ub_z = move_scale * (vel_cg[2] + omega_cg[0] * ry - omega_cg[1] * rx)

    fuxm = 0.5 * (u_x + shift3d_zero(u_x, -1, 0, 0))
    fuxp = 0.5 * (u_x + shift3d_zero(u_x, 1, 0, 0))
    fuym = 0.5 * (u_y + shift3d_zero(u_y, 0, -1, 0))
    fuyp = 0.5 * (u_y + shift3d_zero(u_y, 0, 1, 0))
    fuzm = 0.5 * (u_z + shift3d_zero(u_z, 0, 0, -1))
    fuzp = 0.5 * (u_z + shift3d_zero(u_z, 0, 0, 1))

    a_w, vx_w, vy_w, vz_w, prgh_w = _eval_stokes_sea_target(
        px_arr, py_arr, z_arr, sp_wave, t_next, dx, u_inf, rho_water, grav_z, wave, sea_comps, sea_enable
    )

    # 1. Flux-form conservative VOF advection + compression + diffusion + wave/beach sponge
    adv_a = _advect_upwind(a, fuxm, fuxp, fuym, fuyp, fuzm, fuzp, aps, inv_dx)
    div_c = _vof_compress_div(a, u_x, u_y, u_z, aps, gs_fm, inv_dx, c_alpha_smooth)
    lap_a = cut_laplacian_from_ap(a, aps, inv_dx2)
    a_adv = a + dt * fm * (-adv_a - div_c + nu_alpha * lap_a)
    a_sp1 = a_adv + (a_w - a_adv) * sp_wave
    a_sp2 = a_sp1 + (alpha_calm - a_sp1) * sp_calm
    a_next = in_mask * alpha0 + (1.0 - in_mask) * a_sp2
    assert np.all((a_next > 0.02) & (a_next < 0.98)), f"6dof alpha left smooth band: [{a_next.min()}, {a_next.max()}]"

    # 2. Momentum predictor with moving-hull Brinkman penalization towards ub
    adv_ux = _advect_upwind(u_x, fuxm, fuxp, fuym, fuyp, fuzm, fuzp, aps, inv_dx)
    adv_uy = _advect_upwind(u_y, fuxm, fuxp, fuym, fuyp, fuzm, fuzp, aps, inv_dx)
    adv_uz = _advect_upwind(u_z, fuxm, fuxp, fuym, fuyp, fuzm, fuzp, aps, inv_dx)
    lap_ux = cut_laplacian_from_ap(u_x, aps, inv_dx2)
    lap_uy = cut_laplacian_from_ap(u_y, aps, inv_dx2)
    lap_uz = cut_laplacian_from_ap(u_z, aps, inv_dx2)
    pen = dt * gamma_brink * chi_in
    ux_pred = fm * (u_x + dt * (-adv_ux + nu * lap_ux) + pen * ub_x) / brink_denom
    uy_pred = fm * (u_y + dt * (-adv_uy + nu * lap_uy) + pen * ub_y) / brink_denom
    uz_pred = fm * (u_z + dt * (-adv_uz + nu * lap_uz) + pen * ub_z) / brink_denom

    ux_in = (1.0 - chi) * u_inf
    ux_sp = ux_pred + ((1.0 - chi) * vx_w - ux_pred) * sp_wave
    ux_sp = ux_sp + (ux_in - ux_sp) * sp_calm
    uy_sp = (uy_pred + ((1.0 - chi) * vy_w - uy_pred) * sp_wave) * (1.0 - sp_calm)
    uz_sp = (uz_pred + ((1.0 - chi) * vz_w - uz_pred) * sp_wave) * (1.0 - sp_calm)
    ux_s = in_mask * ux_in + (1.0 - in_mask) * ux_sp
    uy_s = (1.0 - in_mask) * uy_sp
    uz_s = (1.0 - in_mask) * uz_sp

    # 3. Variable-density p_rgh Poisson projection with moving-hull piston face fluxes
    rho_phys = rho_air + (rho_water - rho_air) * np.clip(a_next, 0.0, 1.0)
    rho_eff = rho_phys * brink_denom
    rxm, rxp = shift3d_zero(rho_eff, -1, 0, 0), shift3d_zero(rho_eff, 1, 0, 0)
    rym, ryp = shift3d_zero(rho_eff, 0, -1, 0), shift3d_zero(rho_eff, 0, 1, 0)
    rzm, rzp = shift3d_zero(rho_eff, 0, 0, -1), shift3d_zero(rho_eff, 0, 0, 1)
    bx_re = apx_re * 2.0 / (rho_eff + fmxm * rxm + (1.0 - fmxm) * rho_eff)
    bx_im = apx_im * 2.0 / (rho_eff + fmxp * rxp + (1.0 - fmxp) * rho_eff)
    by_re = apy_re * 2.0 / (rho_eff + fmym * rym + (1.0 - fmym) * rho_eff)
    by_im = apy_im * 2.0 / (rho_eff + fmyp * ryp + (1.0 - fmyp) * rho_eff)
    bz_re = apz_re * 2.0 / (rho_eff + fmzm * rzm + (1.0 - fmzm) * rho_eff)
    bz_im = apz_im * 2.0 / (rho_eff + fmzp * rzp + (1.0 - fmzp) * rho_eff)

    rpxm, rpxp = shift3d_zero(rho_phys, -1, 0, 0), shift3d_zero(rho_phys, 1, 0, 0)
    rpym, rpyp = shift3d_zero(rho_phys, 0, -1, 0), shift3d_zero(rho_phys, 0, 1, 0)
    rpzm, rpzp = shift3d_zero(rho_phys, 0, 0, -1), shift3d_zero(rho_phys, 0, 0, 1)
    qx_re, qx_im = gz_xm * fmxm * (rho_phys - rpxm), gz_xp * fmxp * (rpxp - rho_phys)
    qy_re, qy_im = gz_ym * fmym * (rho_phys - rpym), gz_yp * fmyp * (rpyp - rho_phys)
    qz_re, qz_im = gz_zm * fmzm * (rho_phys - rpzm), gz_zp * fmzp * (rpzp - rho_phys)

    usxm, usxp = shift3d_zero(ux_s, -1, 0, 0), shift3d_zero(ux_s, 1, 0, 0)
    usym, usyp = shift3d_zero(uy_s, 0, -1, 0), shift3d_zero(uy_s, 0, 1, 0)
    uszm, uszp = shift3d_zero(uz_s, 0, 0, -1), shift3d_zero(uz_s, 0, 0, 1)
    ubxm, ubxp = shift3d_zero(ub_x, -1, 0, 0), shift3d_zero(ub_x, 1, 0, 0)
    ubym, ubyp = shift3d_zero(ub_y, 0, -1, 0), shift3d_zero(ub_y, 0, 1, 0)
    ubzm, ubzp = shift3d_zero(ub_z, 0, 0, -1), shift3d_zero(ub_z, 0, 0, 1)

    hx_e, hx_w = nw * nwxp - apx_im, nw * nwxm - apx_re
    hy_n, hy_s = nw * nwyp - apy_im, nw * nwym - apy_re
    hz_t, hz_b = nw * nwzp - apz_im, nw * nwzm - apz_re

    flx_e = apx_im * (ux_s + 0.5 * fmxp * (usxp - ux_s)) + hx_e * (0.5 * (ub_x + ubxp)) + dt_over_dx * bx_im * qx_im
    flx_w = apx_re * (ux_s + 0.5 * fmxm * (usxm - ux_s)) + hx_w * (0.5 * (ubxm + ub_x)) + dt_over_dx * bx_re * qx_re + in_flux_w
    fly_n = apy_im * (uy_s + 0.5 * fmyp * (usyp - uy_s)) + hy_n * (0.5 * (ub_y + ubyp)) + dt_over_dx * by_im * qy_im
    fly_s = apy_re * (uy_s + 0.5 * fmym * (usym - uy_s)) + hy_s * (0.5 * (ubym + ub_y)) + dt_over_dx * by_re * qy_re
    flz_t = apz_im * (uz_s + 0.5 * fmzp * (uszp - uz_s)) + hz_t * (0.5 * (ub_z + ubzp)) + dt_over_dx * bz_im * qz_im
    flz_b = apz_re * (uz_s + 0.5 * fmzm * (uszm - uz_s)) + hz_b * (0.5 * (ubzm + ub_z)) + dt_over_dx * bz_re * qz_re
    div_us = inv_dx * ((flx_e - flx_w) + (fly_n - fly_s) + (flz_t - flz_b))
    rhs = p_free * (-inv_dt * div_us)
    diag_a = p_free * (inv_dx2 * (bx_re + bx_im + by_re + by_im + bz_re + bz_im) + sigma_reg) + (1.0 - p_free) * d_pin

    def apply_a(v):
        vm = p_free * v
        vxm, vxp = shift3d_zero(vm, -1, 0, 0), shift3d_zero(vm, 1, 0, 0)
        vym, vyp = shift3d_zero(vm, 0, -1, 0), shift3d_zero(vm, 0, 1, 0)
        vzm, vzp = shift3d_zero(vm, 0, 0, -1), shift3d_zero(vm, 0, 0, 1)
        av_free = inv_dx2 * (
            bx_re * (vm - vxm) + bx_im * (vm - vxp)
            + by_re * (vm - vym) + by_im * (vm - vyp)
            + bz_re * (vm - vzm) + bz_im * (vm - vzp)
        ) + sigma_reg * vm
        return p_free * av_free + (1.0 - p_free) * (d_pin * v)

    p_solved, it_used = _pcg_solve_f64(apply_a, diag_a, rhs, p_free * p, pcg_tol, pcg_max_it)
    p_base = p_free * p_solved
    p_sp = (p_base + (prgh_w - p_base) * sp_wave) * (1.0 - sp_calm)
    p_next = p_free * p_sp

    # 4. Matched face-mobility velocity correction
    pxm, pxp = shift3d_zero(p_next, -1, 0, 0), shift3d_zero(p_next, 1, 0, 0)
    pym, pyp = shift3d_zero(p_next, 0, -1, 0), shift3d_zero(p_next, 0, 1, 0)
    pzm, pzp = shift3d_zero(p_next, 0, 0, -1), shift3d_zero(p_next, 0, 0, 1)
    gpx = inv_2dx * gx_scale * (bx_im * ((pxp - p_next) - qx_im) + bx_re * ((p_next - pxm) - qx_re))
    gpy = inv_2dx * gy_scale * (by_im * ((pyp - p_next) - qy_im) + by_re * ((p_next - pym) - qy_re))
    gpz = inv_2dx * gz_scale * (bz_im * ((pzp - p_next) - qz_im) + bz_re * ((p_next - pzm) - qz_re))
    ux_c = fm * (ux_s - dt * gpx)
    uy_c = fm * (uy_s - dt * gpy)
    uz_c = fm * (uz_s - dt * gpz)
    ux_cs = ux_c + ((1.0 - chi) * vx_w - ux_c) * sp_wave
    ux_cs = ux_cs + (ux_in - ux_cs) * sp_calm
    uy_cs = (uy_c + ((1.0 - chi) * vy_w - uy_c) * sp_wave) * (1.0 - sp_calm)
    uz_cs = (uz_c + ((1.0 - chi) * vz_w - uz_c) * sp_wave) * (1.0 - sp_calm)
    ux_next = in_mask * ux_in + (1.0 - in_mask) * ux_cs
    uy_next = (1.0 - in_mask) * uy_cs
    uz_next = (1.0 - in_mask) * uz_cs

    # 5. Unified momentum-consistent Gauss-Green + interior Brinkman 6-wrench around live cg
    cell_vol = dx ** 3
    p_tot = p_next - rho_phys * grav_z * z_arr
    g_sq = grad_chi_x ** 2 + grad_chi_y ** 2 + grad_chi_z ** 2
    ds_mag = (g_sq / np.sqrt(g_sq + 1.0e-12)) * cell_vol
    visc_k = nu * rho_phys * ds_mag * inv_dx
    brink_k = chi_in * rho_phys * cell_vol
    df_x = fm * (p_tot * grad_chi_x * cell_vol + visc_k * (ux_next - ub_x) + brink_k * (gamma_brink * (ux_next - ub_x) + (ux_next - u_x) * inv_dt))
    df_y = fm * (p_tot * grad_chi_y * cell_vol + visc_k * (uy_next - ub_y) + brink_k * (gamma_brink * (uy_next - ub_y) + (uy_next - u_y) * inv_dt))
    df_z = fm * (p_tot * grad_chi_z * cell_vol + visc_k * (uz_next - ub_z) + brink_k * (gamma_brink * (uz_next - ub_z) + (uz_next - u_z) * inv_dt))
    force_w = (float(np.sum(df_x)), float(np.sum(df_y)), float(np.sum(df_z)))
    dm_x = ry * df_z - rz * df_y
    dm_y = rz * df_x - rx * df_z
    dm_z = rx * df_y - ry * df_x
    moment_w = (float(np.sum(dm_x)), float(np.sum(dm_y)), float(np.sum(dm_z)))

    # 6. 6-DOF principal-axis quaternion Newton-Euler + soft-mooring step
    rig_next = _rigid6_step_py(rig, force_w, moment_w, rig_cfg, dt)
    return a_next, ux_next, uy_next, uz_next, p_next, rig_next, t_next, force_w, moment_w, it_used, touch


def build_sk_6dof_two_level_tests(as_f32: bool = False):
    """Golden fixtures for `sk_step_two_level_6dof_f64` and `@grad sk_evolve_two_level_6dof_{f64,f32}`."""
    brick = make_compact_two_level_brick()
    cg0 = (0.03, -0.02, 0.01)
    piv = (0.01, 0.01, -0.01)
    q0 = euler_to_quat(0.05, -0.04, 0.06)
    vel0_cg = (0.02, -0.015, 0.012)
    omega0_cg = (0.04, -0.03, 0.025)
    acc0_cg = (0.01, -0.008, 0.005)
    ab0_cg = (0.02, -0.015, 0.01)
    rig0 = (cg0, q0, vel0_cg, omega0_cg, acc0_cg, ab0_cg, 0)
    demi = 0.28
    eps_sdf = 1.15

    rot_t0 = quat_to_rot_transpose(q0)
    dims, dx, pts, _, _, _, _, _ = build_uniform_smooth_grid_3x3x3(
        brick, cg0, piv, rot_t0, demi, eps_sdf
    )
    nx, ny, nz = dims
    bc_tag = np.zeros(dims, dtype=np.int32)
    bc_tag[0, :, :] = 4      # BcDirichletInlet (outer x-min)
    bc_tag[2, :, :] = 3      # BcOpenOutlet
    bc_tag[0, 0, 0] = 1      # BcWall
    bc_tag[1, 2, 2] = 2      # BcAtmosphere

    sponge_w = np.zeros(dims, dtype=np.float64)
    sponge_w[1, 0, :] = 0.45    # active incident wave-maker relaxation
    sponge_w[1, 1, 0] = 0.40    # active incident wave-maker relaxation
    sponge_w[1, 1, 2] = -0.45   # active calm absorbing beach relaxation

    def _smooth5(x: np.ndarray) -> np.ndarray:
        u = np.clip(x, 0.0, 1.0)
        return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)

    is_x_min = 1.0 - shift3d_zero(np.ones(dims, dtype=np.float64), -1, 0, 0)
    fm = np.isin(bc_tag, (0, 3, 4)).astype(np.float64)
    nw = (bc_tag != 1).astype(np.float64)
    in_mask = is_x_min * (bc_tag == 4).astype(np.float64)
    out_mask = (bc_tag == 3).astype(np.float64)
    p_free = fm * (1.0 - out_mask)
    sp_wave = fm * _smooth5(sponge_w)
    sp_calm = fm * _smooth5(-sponge_w)

    q_strut = euler_to_quat(-0.5 * math.pi, 0.0, 0.0)
    main_wing = Foil3D(
        section_kwargs=dict(thickness=0.14, camber=0.025, xCamber=0.62),
        span_min=0.0, span_max=0.55,
        chord_root=0.28, chord_tip=0.18,
        sweep_tip=0.10, dihedral_tip=0.04,
        twist_root=math.radians(3.0), twist_tip=math.radians(0.5),
        d_thickness_tip=-0.02, d_camber_tip=-0.005,
        tip_radius=0.008, cap_min=False,
        mount_origin=(-0.50, 0.0, -0.35), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.18, active=True,
    )
    t_strut = Foil3D(
        section_kwargs=dict(thickness=0.12, camber=0.0, teThickness=0.004),
        span_min=0.0, span_max=0.38,
        chord_root=0.20, chord_tip=0.15,
        sweep_tip=0.02, dihedral_tip=0.0,
        twist_root=0.0, twist_tip=0.0,
        tip_radius=0.006, cap_min=True,
        mount_origin=(-0.48, 0.0, 0.02), mount_quat=q_strut,
        sym_axis=-1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.14, active=True,
    )
    foils4 = [main_wing, t_strut, Foil3D(active=False), Foil3D(active=False)]

    dt = 0.012
    steps = 3
    phys = (1.0, 0.2, 0.03, 0.025, 10.0, 0.45, 0.15, 0.08, 0.75, 80)
    rho_water, _, _, _, _, u_inf, grav_z, z_ref, _, _ = phys
    wave = dict(
        amp=0.045, kx=1.40, ky=0.35,
        omega0=1.25, omegaE=1.25 + 1.40 * u_inf,
        phase0=0.40, depth=1.10,
    )
    sea_comps = [
        dict(amp=0.018, kx=1.85, ky=-0.25, omega0=1.45, omegaE=1.45 + 1.85 * u_inf, phase0=0.90),
        dict(amp=0.014, kx=1.15, ky=0.55, omega0=1.12, omegaE=1.12 + 1.15 * u_inf, phase0=-0.50),
    ]
    sea_enable = 1
    rig_cfg = (
        12.0,                   # mass
        (1.6, 3.2, 3.8),        # inertiaB
        0.15,                   # gravity (matches phys.gravZ to test explicit -mass*gravity weight!)
        0.55,                   # gammaRelax
        0.75,                   # omegaMoor (active soft surge/sway/yaw mooring)
        (0.05, -0.02, 0.10),    # fTare
        (0.01, -0.015, 0.005),  # mTare
        (0.50, 0.50, 0.50),     # posLim (displacement limit around cgRef)
        (0.01, -0.01, 0.005),   # cgRef (non-zero reference CG to test mooring & displacement clamp!)
        63,                     # dofMask: all 6 DOFs active!
    )

    alpha = np.zeros(dims, dtype=np.float64)
    ux = np.zeros(dims, dtype=np.float64)
    uy = np.zeros(dims, dtype=np.float64)
    uz = np.zeros(dims, dtype=np.float64)
    p_arr = np.zeros(dims, dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                alpha[ix, iy, iz] = 0.55 - 0.16 * (iz - 1) + 0.05 * math.sin(0.9 * ix + 0.7 * iy)
                ux[ix, iy, iz] = 0.40 + 0.06 * math.cos(0.8 * iy + 0.5 * iz)
                uy[ix, iy, iz] = 0.05 * math.sin(1.1 * ix - 0.6 * iz)
                uz[ix, iy, iz] = -0.04 * math.cos(0.7 * ix + 0.9 * iy)
                p_arr[ix, iy, iz] = 0.12 + 0.05 * (1 - iz) + 0.03 * math.sin(0.6 * ix + 0.8 * iy)

    fmxm, fmxp = shift3d_zero(fm, -1, 0, 0), shift3d_zero(fm, 1, 0, 0)
    fmym, fmyp = shift3d_zero(fm, 0, -1, 0), shift3d_zero(fm, 0, 1, 0)
    fmzm, fmzp = shift3d_zero(fm, 0, 0, -1), shift3d_zero(fm, 0, 0, 1)
    nwxm, nwxp = shift3d_zero(nw, -1, 0, 0), shift3d_zero(nw, 1, 0, 0)
    nwym, nwyp = shift3d_zero(nw, 0, -1, 0), shift3d_zero(nw, 0, 1, 0)
    nwzm, nwzp = shift3d_zero(nw, 0, 0, -1), shift3d_zero(nw, 0, 0, 1)
    gx_scale = 2.0 / np.maximum(nw * (nwxm + nwxp), 1.0)
    gy_scale = 2.0 / np.maximum(nw * (nwym + nwyp), 1.0)
    gz_scale = 2.0 / np.maximum(nw * (nwzm + nwzp), 1.0)
    gs_fm = (
        2.0 / np.maximum(fm * (fmxm + fmxp), 1.0),
        2.0 / np.maximum(fm * (fmym + fmyp), 1.0),
        2.0 / np.maximum(fm * (fmzm + fmzp), 1.0),
    )
    px_arr = np.array([pt[0] for pt in pts], dtype=np.float64).reshape(dims)
    py_arr = np.array([pt[1] for pt in pts], dtype=np.float64).reshape(dims)
    z_arr = np.array([pt[2] - z_ref for pt in pts], dtype=np.float64).reshape(dims)
    alpha_calm = _wave_alpha_smooth(z_arr, np.zeros_like(z_arr), dx)
    gz_xm = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, -1, 0, 0))
    gz_xp = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, 1, 0, 0))
    gz_ym = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, 0, -1, 0))
    gz_yp = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, 0, 1, 0))
    gz_zm = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, 0, 0, -1))
    gz_zp = 0.5 * grav_z * (z_arr + shift3d_zero(z_arr, 0, 0, 1))

    # Run 3 coupled steps; capture step-1 output for `sk_step_two_level_6dof_f64` and 3-step summary for `sk_evolve_two_level_6dof_f64`
    a, u_x, u_y, u_z, p, rig, t_cur = alpha.copy(), ux.copy(), uy.copy(), uz.copy(), p_arr.copy(), rig0, 0.0
    sum_f = [0.0, 0.0, 0.0]
    sum_m = [0.0, 0.0, 0.0]
    sum_mot = [0.0, 0.0, 0.0]
    step1_out = None
    wall_hits = 0
    max_it = 0
    sigma_factor = 1.0e-6 if as_f32 else 1.0e-10
    pcg_tol = 5.0e-7 if as_f32 else 1.0e-10
    for k in range(steps):
        a, u_x, u_y, u_z, p, rig, t_cur, fw, mw, it_used, touch = _run_6dof_step_py(
            a, u_x, u_y, u_z, p, rig, t_cur,
            pts, dims, dx, dt, alpha,
            fm, nw, in_mask, p_free, sp_wave, sp_calm,
            fmxm, fmxp, fmym, fmyp, fmzm, fmzp,
            nwxm, nwxp, nwym, nwyp, nwzm, nwzp,
            gx_scale, gy_scale, gz_scale, gs_fm,
            px_arr, py_arr, z_arr, alpha_calm,
            gz_xm, gz_xp, gz_ym, gz_yp, gz_zm, gz_zp,
            phys, wave, sea_comps, sea_enable, rig_cfg,
            brick, piv, demi, foils4, eps_sdf,
            1.0,
            sigma_factor=sigma_factor,
            pcg_tol=pcg_tol,
        )
        max_it = max(max_it, it_used)
        wall_hits += touch
        if k == 0:
            step1_out = rtuple(
                _encode_fluid_state(a, u_x, u_y, u_z, p),
                rtuple(_encode_rigid6_state(rig), rtuple(float(t_cur), rtuple(vec3(fw), rtuple(vec3(mw), jint(touch))))),
            )
        rpy = _quat_to_euler_zyx_py(rig[1])
        d_heave = rig[0][2] - cg0[2]
        for j in range(3):
            sum_f[j] += fw[j]
            sum_m[j] += mw[j]
        sum_mot[0] += d_heave * d_heave
        sum_mot[1] += rpy[0] * rpy[0]
        sum_mot[2] += rpy[1] * rpy[1]

    inv_s = 1.0 / steps
    ev_out = _encode_6dof_out(
        rig[0], _quat_to_euler_zyx_py(rig[1]), rig[2], rig[3],
        tuple(x * inv_s for x in sum_f),
        tuple(x * inv_s for x in sum_m),
        tuple(x * inv_s for x in sum_mot),
        rig[6],
        wall_hits,
    )

    bc_tag_flat = [jint(int(x)) for x in bc_tag.reshape(-1)]
    sponge_w_flat = [float(x) for x in sponge_w.reshape(-1)]
    alpha0_flat = [float(x) for x in alpha.reshape(-1)]
    vel0_flat = [vec3((ux.reshape(-1)[i], uy.reshape(-1)[i], uz.reshape(-1)[i])) for i in range(nx * ny * nz)]
    p0_flat = [float(x) for x in p_arr.reshape(-1)]
    phys_enc = rtuple(*phys[:9], jint(phys[9]))
    pts_enc = [vec3(pt) for pt in pts]
    pool_enc = [float(x) for x in brick["pool_f64"]]
    slots_enc = [jint(int(s)) for s in brick["slots"]]
    coarse_enc = [float(x) for x in brick["coarse_f64"]]
    bdims_enc = encode_two_level_dims(brick)
    bgeom_enc = encode_two_level_geom(brick, as_f32=False)
    foils_enc = [pack_foil3d(f) for f in foils4]
    wave_enc = _encode_wave(wave)
    sea_enc = [_encode_sea_comp(c) for c in sea_comps]
    rig0_enc = _encode_rigid6_state(rig0)
    rig_cfg_enc = _encode_rigid6_cfg(rig_cfg)

    ev_id = "sk_evolve_two_level_6dof_f32" if as_f32 else "sk_evolve_two_level_6dof_f64"
    print(
        f"{ev_id}: steps={steps}, dofMask=63, max_pcg_it={max_it}, wall_hits={wall_hits}, "
        f"cg_end={[round(x, 6) for x in rig[0]]}, meanF={[round(x * inv_s, 6) for x in sum_f]}"
    )

    step_prob = {
        "id": "sk_step_two_level_6dof_f64",
        "tol": 1e-10,
        "max_dispatches": 144,
        "max_w_dyn": 7750.0,
        "tests": [{
            "in": [
                pts_enc, bc_tag_flat, sponge_w_flat, alpha0_flat,
                _encode_fluid_state(alpha, ux, uy, uz, p_arr),
                rig0_enc, 0.0,
                rtuple(jint(nx), jint(ny), jint(nz)), dx, dt,
                phys_enc, wave_enc, sea_enc, jint(sea_enable), rig_cfg_enc,
                pool_enc, slots_enc, coarse_enc, bdims_enc, bgeom_enc,
                vec3(piv), demi, foils_enc, eps_sdf,
            ],
            "out": step1_out,
        }],
    }
    evolve_prob = {
        "id": ev_id,
        "tol": 5e-5 if as_f32 else 1e-9,
        "max_dispatches": 390 if as_f32 else 430,
        "max_w_dyn": 4650.0 if as_f32 else 23250.0,
        "tests": [{
            "in": [
                pts_enc, bc_tag_flat, sponge_w_flat, alpha0_flat, vel0_flat, p0_flat,
                rig0_enc,
                rtuple(jint(nx), jint(ny), jint(nz)), dx, dt, jint(steps),
                phys_enc, wave_enc, sea_enc, jint(sea_enable), rig_cfg_enc,
                pool_enc, slots_enc, coarse_enc, bdims_enc, bgeom_enc,
                vec3(piv), demi, foils_enc, eps_sdf,
            ],
            "out": ev_out,
        }],
    }
    if as_f32:
        evolve_prob["g3_budget"] = (
            "F32 3-step coupled 6-DOF cut-cell VOF + Brinkman + 4-level MG-PCG (tol=5e-7) "
            "vs 64-bit Python oracle (~1e-5 rel F32 accumulation across 3 coupled steps)"
        )
    return step_prob, evolve_prob


def build_vof3_evolve_two_level_test():
    brick = make_compact_two_level_brick()
    cg = (0.03, -0.02, 0.01)
    piv = (0.01, 0.01, -0.01)
    q = euler_to_quat(0.04, -0.03, 0.06)
    rot_t = quat_to_rot_transpose(q)
    demi = 0.28
    eps_sdf = 1.15

    dims, dx, pts, bc_tag, fm, chi, n_fine, n_coarse = build_uniform_smooth_grid_3x3x3(
        brick, cg, piv, rot_t, demi, eps_sdf
    )
    nx, ny, nz = dims
    dt = 0.010
    diff = 0.03
    c_alpha_smooth = 0.85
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

    bc_tag_flat = [jint(int(x)) for x in bc_tag.reshape(-1)]
    alpha0_flat = [float(x) for x in alpha.reshape(-1)]
    vel_flat = [vec3((ux.reshape(-1)[i], uy.reshape(-1)[i], uz.reshape(-1)[i])) for i in range(nx * ny * nz)]

    aps, (_, _, fmxm, fmxp) = compute_face_apertures(chi, fm)
    fmym, fmyp = shift3d_zero(fm, 0, -1, 0), shift3d_zero(fm, 0, 1, 0)
    fmzm, fmzp = shift3d_zero(fm, 0, 0, -1), shift3d_zero(fm, 0, 0, 1)
    gs_fm = (
        2.0 / np.maximum(fm * (fmxm + fmxp), 1.0),
        2.0 / np.maximum(fm * (fmym + fmyp), 1.0),
        2.0 / np.maximum(fm * (fmzm + fmzp), 1.0),
    )

    fuxm = 0.5 * (ux + shift3d_zero(ux, -1, 0, 0))
    fuxp = 0.5 * (ux + shift3d_zero(ux, 1, 0, 0))
    fuym = 0.5 * (uy + shift3d_zero(uy, 0, -1, 0))
    fuyp = 0.5 * (uy + shift3d_zero(uy, 0, 1, 0))
    fuzm = 0.5 * (uz + shift3d_zero(uz, 0, 0, -1))
    fuzp = 0.5 * (uz + shift3d_zero(uz, 0, 0, 1))

    inv_dx = 1.0 / dx
    inv_dx2 = inv_dx * inv_dx
    a = alpha.copy()
    for _ in range(steps):
        adv_a = _advect_upwind(a, fuxm, fuxp, fuym, fuyp, fuzm, fuzp, aps, inv_dx)
        div_c = _vof_compress_div(a, ux, uy, uz, aps, gs_fm, inv_dx, c_alpha_smooth)
        assert abs(float(np.sum(fm * div_c))) < 1e-13, f"vof3 compression flux non-conservative: {np.sum(fm * div_c)}"
        lap = cut_laplacian_from_ap(a, aps, inv_dx2)
        a = a + dt * fm * (-adv_a - div_c + diff * lap)

    out = float(np.sum((dx ** 3) * fm * a * (1.0 - chi)))

    print(f"vof3_evolve_two_level_f64: dx={dx}, fine_cells={n_fine}, coarse_cells={n_coarse}, cAlphaSmooth={c_alpha_smooth}, out={out:.12f}")
    return {
        "id": "vof3_evolve_two_level_f64",
        "tol": 1e-11,
        "tests": [{
            "in": [
                [vec3(pt) for pt in pts],
                bc_tag_flat,
                alpha0_flat,
                vel_flat,
                rtuple(jint(nx), jint(ny), jint(nz)),
                dx,
                dt,
                diff,
                c_alpha_smooth,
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
    sk_fwd_new = [
        build_sk0_two_level_tests(sk_kept),
        build_sk0_two_level_craft_tests(sk_kept),
    ]
    with open(sk_path, "w", encoding="utf-8") as f:
        json.dump(sk_kept + sk_fwd_new, f)
    print(f"Wrote {len(sk_kept) + len(sk_fwd_new)} problems to {sk_path}")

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
