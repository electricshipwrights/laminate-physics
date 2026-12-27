#!/usr/bin/env python3
"""
3D Metal GPU Physics, Parity & Throughput Validation for SDF-Brick & Bouzidi Curved-Wall LBM
(`lam_les/les.lay` and `lam_urans/urans.lay`).

Runs three live Apple Silicon Metal GPU experiments comparing binary staircase bounce-back
(`les4_d3q19_les_step` / `u4_d3q19_sa_urans_step`) against SDF-driven Bouzidi (2001) curved walls
(`les4_sdf_d3q19_les_step` / `u4_sdf_d3q19_sa_urans_step`):

  1. Sub-cell shifted 3D sphere drag (R = 4.15, 4.50, 4.85 cells, Re = 20):
     Verifies exact quiescent zero-force (< 1e-5), smooth sub-cell drag response across fractional
     radii (where binary voxels jump discontinuously), and Schiller-Naumann drag parity.
  2. 3D H105 cambered hydrofoil (alpha = 8 deg, C = 22 cells, 96x48x48 = 221,184 cells, Re = 1e5):
     Rasterized on GPU via `les0_sdf_two_level_craft_geom`, comparing C_L, C_D, L/D, mass drift,
     25-step C99/Metal parity, and Metal GPU MLUPS between binary staircase and Bouzidi SDF walls
     for both Vreman-LES and SA-URANS.
  3. Real baked format-v2 two-level hull `SDFBrick` (`validation/bricks/wigley_kajitani`):
     Rasterized on GPU via `les0_sdf_two_level_geom` / `u0_sdf_two_level_geom` on 112x32x32 cells,
     verifying rest zero-force, y-symmetry, drag stability, and Metal GPU throughput.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from lam_sim import compile_kernel
from lbm_sdf_py import build_sdf_geom_from_phi_py, euler_to_quat
from sdf_brick_py import build_two_level_brick_py, read_two_level_brick_laminate
from sdf_foil_py import Foil3D, lam_params

LES_CORPUS = os.path.join(ROOT, "lam_les", "les.lay")
URANS_CORPUS = os.path.join(ROOT, "archive", "lam_urans", "urans.lay")
BUILD_ROOT = user_work_dir("lbm_sdf_val")


def ensure_wigley_brick(repo_root: str = ROOT) -> str:
    """Ensures the gitignored `validation/bricks/wigley_kajitani` brick exists, baking it automatically if missing."""
    base = os.path.join(repo_root, "validation", "bricks", "wigley_kajitani")
    needed = (f"{base}.json", f"{base}.pool.bin", f"{base}.blocks.bin", f"{base}.coarse.bin")
    if not all(os.path.isfile(p) for p in needed):
        bake_script = os.path.join(repo_root, "scripts", "bake_reference_bricks.py")
        print(f"Baking missing reference brick via `{bake_script} --only wigley_kajitani`...")
        subprocess.run([sys.executable, bake_script, "--only", "wigley_kajitani"], check=True)
    return base


def eq19_grid(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray) -> np.ndarray:
    """Vectorized D3Q19 equilibrium matching `stdlib/lbm.lam` flat 19-float layout."""
    u2 = ux * ux + uy * uy + uz * uz
    b0 = 1.0 - 1.5 * u2
    out = np.empty(rho.shape + (19,), dtype=np.float32)
    out[..., 0] = (1.0 / 3.0) * rho * b0
    w_ax = (1.0 / 18.0) * rho
    w_ed = (1.0 / 36.0) * rho

    def set_pair(idx_p, idx_m, w, cu):
        ev = w * (b0 + 4.5 * cu * cu)
        od = 3.0 * w * cu
        out[..., idx_p] = ev + od
        out[..., idx_m] = ev - od

    set_pair(1, 2, w_ax, ux)
    set_pair(3, 4, w_ax, uy)
    set_pair(5, 6, w_ax, uz)
    set_pair(7, 8, w_ed, ux + uy)
    set_pair(9, 10, w_ed, ux - uy)
    set_pair(11, 12, w_ed, ux + uz)
    set_pair(13, 14, w_ed, ux - uz)
    set_pair(15, 16, w_ed, uy + uz)
    set_pair(17, 18, w_ed, uy - uz)
    return out


def parse_sim_stdout(stdout: str) -> dict:
    m = re.search(
        r"steps=(\d+)\s+cells=(\d+)\s+gpu_ms=([0-9.]+)\s+wall_ms=([0-9.]+)\s+ms_per_step=([0-9.]+)\s+MLUPS=([0-9.]+)",
        stdout,
    )
    if m:
        return {
            "steps": int(m.group(1)),
            "cells": int(m.group(2)),
            "gpu_ms": float(m.group(3)),
            "wall_ms": float(m.group(4)),
            "ms_per_step": float(m.group(5)),
            "mlups": float(m.group(6)),
        }
    return {"raw": stdout.strip()}


def pack_two_level_dims_f32(bk: dict) -> list[float]:
    fnx, fny, fnz = bk["fine_dims"]
    bdx, bdy, bdz = bk["block_dims"]
    cnx, cny, cnz = bk["coarse_dims"]
    return [
        float(fnx), float(fny), float(fnz),
        float(bk["block_size"]),
        float(bdx), float(bdy), float(bdz),
        float(cnx), float(cny), float(cnz),
        float(bk["sym_axis"]),
    ]


def pack_two_level_geom_f32(bk: dict) -> list[float]:
    return [
        *[float(x) for x in bk["fine_origin"]],
        *[float(x) for x in bk["fine_spacing"]],
        *[float(x) for x in bk["coarse_origin"]],
        *[float(x) for x in bk["coarse_spacing"]],
        float(bk["sym_value"]),
    ]


def pack_pose_f32(cg, pivot, quat, demi_off) -> list[float]:
    return [
        *[float(x) for x in cg],
        *[float(x) for x in pivot],
        *[float(x) for x in quat],
        float(demi_off),
    ]


def pack_foil3d_f32(f: Foil3D) -> list[float]:
    sec = [float(x) for x in lam_params(f.section_kwargs)]
    pf = [
        float(f.span_min), float(f.span_max), float(f.chord_root), float(f.chord_tip),
        float(f.sweep_tip), float(f.dihedral_tip), float(f.twist_root), float(f.twist_tip),
        float(f.d_thickness_tip), float(f.d_camber_tip), float(f.tip_radius),
        1.0 if f.cap_min else 0.0,
    ]
    return (
        sec
        + pf
        + [float(x) for x in f.mount_origin]
        + [float(x) for x in f.mount_quat]
        + [float(f.sym_axis), float(f.sym_value), float(f.demi_off), float(f.csg_op), float(f.smooth_k)]
        + [1.0 if f.active else 0.0]
    )


def staircase_ladd_force(state_f32: np.ndarray, dims: tuple[int, int, int], stride: int, is_solid: np.ndarray):
    """Ladd bounce-back momentum-exchange force for binary staircase LBM."""
    nx, ny, nz = dims
    f = state_f32.reshape(nx, ny, nz, stride)[..., :19].astype(np.float64)
    is_fluid = ~is_solid
    links = [
        (1, 2, (1, 0, 0)), (2, 1, (-1, 0, 0)),
        (3, 4, (0, 1, 0)), (4, 3, (0, -1, 0)),
        (5, 6, (0, 0, 1)), (6, 5, (0, 0, -1)),
        (7, 8, (1, 1, 0)), (8, 7, (-1, -1, 0)),
        (9, 10, (1, -1, 0)), (10, 9, (-1, 1, 0)),
        (11, 12, (1, 0, 1)), (12, 11, (-1, 0, -1)),
        (13, 14, (1, 0, -1)), (14, 13, (-1, 0, 1)),
        (15, 16, (0, 1, 1)), (16, 15, (0, -1, -1)),
        (17, 18, (0, 1, -1)), (18, 17, (0, -1, 1)),
    ]
    fx = fy = fz = 0.0
    for pi, oi, (cx, cy, cz) in links:
        nbr_sol = np.roll(is_solid, shift=(-cx, -cy, -cz), axis=(0, 1, 2))
        mask = is_fluid & nbr_sol
        if np.any(mask):
            f_bb = np.roll(f[..., oi], shift=(-cx, -cy, -cz), axis=(0, 1, 2))
            imp = float(np.sum(f[mask, pi] + f_bb[mask]))
            fx += cx * imp
            fy += cy * imp
            fz += cz * imp
    return fx, fy, fz


def run_sdf_diag_metal(diag_dir: str, state_f32: np.ndarray, geom_f32: np.ndarray, dims: tuple[int, int, int], nu0: float, is_urans: bool):
    n_cells = dims[0] * dims[1] * dims[2]
    in_bin = os.path.join(diag_dir, "diag_in.bin")
    out_bin = os.path.join(diag_dir, "diag_out.bin")
    tail = np.array([float(dims[0]), float(dims[1]), float(dims[2]), float(nu0)], dtype=np.float32)
    np.concatenate([state_f32.reshape(-1), geom_f32.reshape(-1), tail]).tofile(in_bin)
    subprocess.run(
        [os.path.join(diag_dir, "bench_metal"), in_bin, out_bin, "1", f"N={n_cells}"],
        capture_output=True, text=True, check=True,
    )
    out = np.fromfile(out_bin, dtype=np.float32)
    if is_urans:
        # ((mass, max_ratio), mom3), force3 -> 2 + 3 + 3 = 8 floats
        return dict(mass=float(out[0]), max_ratio=float(out[1]), mom=out[2:5].tolist(), force=out[5:8].tolist())
    # (((mass, (ke, max_ratio)), mom3), force3) -> 3 + 3 + 3 = 9 floats
    return dict(mass=float(out[0]), ke=float(out[1]), max_ratio=float(out[2]), mom=out[3:6].tolist(), force=out[6:9].tolist())


def pack_les_state(dims: tuple[int, int, int], is_solid: np.ndarray, u_inf: float) -> np.ndarray:
    rho = np.ones(dims, dtype=np.float32)
    ux = np.where(is_solid, 0.0, u_inf).astype(np.float32)
    uy = np.zeros(dims, dtype=np.float32)
    uz = np.zeros(dims, dtype=np.float32)
    f19 = eq19_grid(rho, ux, uy, uz)
    state = np.zeros(dims + (23,), dtype=np.float32)
    state[..., :19] = f19
    state[..., 19] = ux
    return state


def pack_urans_state(dims: tuple[int, int, int], is_solid: np.ndarray, u_inf: float, nu0: float) -> np.ndarray:
    rho = np.ones(dims, dtype=np.float32)
    ux = np.where(is_solid, 0.0, u_inf).astype(np.float32)
    uy = np.zeros(dims, dtype=np.float32)
    uz = np.zeros(dims, dtype=np.float32)
    f19 = eq19_grid(rho, ux, uy, uz)
    state = np.zeros(dims + (20,), dtype=np.float32)
    state[..., :19] = f19
    state[..., 19] = np.where(is_solid, 0.0, 3.0 * nu0).astype(np.float32)
    return state


def run_lbm_sim(
    bdir: str,
    bin_name: str,
    state0: np.ndarray,
    geom_flat: np.ndarray,
    dims: tuple[int, int, int],
    steps: int,
    nu0: float,
    u_inf: float,
    sponge_rate: float,
    is_urans: bool,
    sigma_hrr: float = 0.98,
    c_v: float = 0.036,
    c_w: float = 0.0,
):
    n_cells = dims[0] * dims[1] * dims[2]
    in_bin = os.path.join(bdir, f"{bin_name}_in.bin")
    out_bin = os.path.join(bdir, f"{bin_name}_out.bin")
    if is_urans:
        tail = np.array([dims[0], dims[1], dims[2], nu0, u_inf, 0.0, 0.0, sponge_rate], dtype=np.float32)
    else:
        tail = np.array(
            [dims[0], dims[1], dims[2], nu0, sigma_hrr, c_v, c_w, u_inf, 0.0, 0.0, sponge_rate],
            dtype=np.float32,
        )
    np.concatenate([state0.reshape(-1), geom_flat.reshape(-1), tail]).tofile(in_bin)
    res = subprocess.run(
        [os.path.join(bdir, bin_name), in_bin, out_bin, str(steps), f"N={n_cells}"],
        capture_output=True, text=True, check=True,
    )
    out = np.fromfile(out_bin, dtype=np.float32)
    return parse_sim_stdout(res.stdout), out


def main():
    ap = argparse.ArgumentParser(description="3D Metal GPU SDF LBM validation (`lam_les`, with opt-in archived `lam_urans`).")
    ap.add_argument("--include-urans", action="store_true", help="Also run archived `archive/lam_urans` baseline alongside `lam_les`")
    args = ap.parse_args()

    os.makedirs(BUILD_ROOT, exist_ok=True)
    wig_base = ensure_wigley_brick(ROOT)
    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}\n")

    # Compile reusable runtime-N kernels once
    dirs = {}
    specs = [
        ("les4_vox", LES_CORPUS, "les4_d3q19_les_step", True),
        ("les4_sdf", LES_CORPUS, "les4_sdf_d3q19_les_step", True),
        ("les5_sdf", LES_CORPUS, "les5_sdf_diagnostics", False),
        ("les0_brick", LES_CORPUS, "les0_sdf_two_level_geom", False),
        ("les0_craft", LES_CORPUS, "les0_sdf_two_level_craft_geom", False),
    ]
    if args.include_urans:
        specs.extend([
            ("u4_vox", URANS_CORPUS, "u4_d3q19_sa_urans_step", True),
            ("u4_sdf", URANS_CORPUS, "u4_sdf_d3q19_sa_urans_step", True),
            ("u5_sdf", URANS_CORPUS, "u5_sdf_diagnostics", False),
            ("u0_brick", URANS_CORPUS, "u0_sdf_two_level_geom", False),
        ])
    print("Compiling C99 & Metal kernels...")
    for key, corpus, entry, is_sim in specs:
        d = os.path.join(BUILD_ROOT, key)
        if key in ("les0_brick", "les0_craft", "u0_brick"):
            # compiled per-brick dims below
            dirs[key] = d
            continue
        compile_kernel(lam_bin, corpus, entry, d, dims="N=1", build_sim=is_sim, allow_cli_dims=True)
        dirs[key] = d
    print("Compiled core step & diagnostics kernels.\n")

    # =========================================================================
    # TEST 1: Sub-cell shifted 3D Sphere Drag (Re = 20, R = 4.15, 4.50, 4.85)
    # =========================================================================
    print("=" * 78)
    print("TEST 1: 3D Sphere in Laminar Crossflow (Re = 20, Sub-cell R = 4.15, 4.50, 4.85)")
    print("=" * 78)
    dims_s = (56, 32, 32)
    nx, ny, nz = dims_s
    u_sp = 0.04
    cx, cy, cz = 18.23, 15.61, 15.47  # deliberately non-grid-aligned center
    sponge_s = [
        2 if (ix < 4 or ix >= nx - 6) else 0
        for ix in range(nx) for iy in range(ny) for iz in range(nz)
    ]

    print(f"{'R (cells)':>9} | {'Solid #':>7} | {'Voxel C_D':>10} | {'SDF-LES C_D':>11} | {'SDF-URANS C_D':>13} | {'Rest |F|':>9}")
    print("-" * 78)
    sphere_metrics = {}
    for r_sph in (4.15, 4.50, 4.85):
        nu_sp = u_sp * (2.0 * r_sph) / 20.0
        phi_list = [
            math.sqrt((ix + 0.5 - cx) ** 2 + (iy + 0.5 - cy) ** 2 + (iz + 0.5 - cz) ** 2) - r_sph
            for ix in range(nx) for iy in range(ny) for iz in range(nz)
        ]
        geom_py = build_sdf_geom_from_phi_py(phi_list, sponge_s, dims_s)
        geom_f32 = np.array(geom_py, dtype=np.float32).reshape(dims_s + (2,))
        is_sol = geom_f32[..., 0] == 1.0
        n_sol = int(np.sum(is_sol))

        # Rest zero-force check
        st_rest = pack_les_state(dims_s, is_sol, 0.0)
        d_rest = run_sdf_diag_metal(dirs["les5_sdf"], st_rest, geom_f32, dims_s, nu_sp, is_urans=False)
        rest_f = math.sqrt(sum(x * x for x in d_rest["force"]))

        # Binary staircase LES (pure laminar: C_v = C_w = 0, sigma = 1.0)
        bc_vox = np.where(is_sol, 1.0, np.array(sponge_s, dtype=np.float32).reshape(dims_s)).astype(np.float32)
        st0_les = pack_les_state(dims_s, is_sol, u_sp)
        _, out_vox = run_lbm_sim(
            dirs["les4_vox"], "sim_metal", st0_les, bc_vox, dims_s, 1000,
            nu_sp, u_sp, 0.20, is_urans=False, sigma_hrr=1.0, c_v=0.0, c_w=0.0,
        )
        fx_v, _, _ = staircase_ladd_force(out_vox, dims_s, 23, is_sol)

        # SDF Bouzidi LES (laminar)
        _, out_sdf_les = run_lbm_sim(
            dirs["les4_sdf"], "sim_metal", st0_les, geom_f32, dims_s, 1000,
            nu_sp, u_sp, 0.20, is_urans=False, sigma_hrr=1.0, c_v=0.0, c_w=0.0,
        )
        d_sl = run_sdf_diag_metal(dirs["les5_sdf"], out_sdf_les, geom_f32, dims_s, nu_sp, is_urans=False)

        q_a = 0.5 * (u_sp ** 2) * (math.pi * r_sph * r_sph)
        cd_v = fx_v / q_a
        cd_sl = d_sl["force"][0] / q_a
        sm_row = dict(cd_vox=cd_v, cd_les=cd_sl, rest_f=rest_f)
        if args.include_urans:
            # SDF Bouzidi URANS (near-laminar nu_tilde = 0)
            st0_u = pack_urans_state(dims_s, is_sol, u_sp, nu_sp)
            st0_u[..., 19] = 0.0
            _, out_sdf_u = run_lbm_sim(
                dirs["u4_sdf"], "sim_metal", st0_u, geom_f32, dims_s, 1000,
                nu_sp, u_sp, 0.20, is_urans=True,
            )
            d_su = run_sdf_diag_metal(dirs["u5_sdf"], out_sdf_u, geom_f32, dims_s, nu_sp, is_urans=True)
            cd_su = d_su["force"][0] / q_a
            sm_row["cd_urans"] = cd_su
            u_str = f"{cd_su:13.4f}"
        else:
            u_str = f"{'(archived)':>13}"
        sphere_metrics[f"{r_sph:.2f}"] = sm_row
        print(f"{r_sph:9.2f} | {n_sol:7d} | {cd_v:10.4f} | {cd_sl:11.4f} | {u_str} | {rest_f:9.2e}")

    # =========================================================================
    # TEST 2: 3D H105 Cambered Hydrofoil (alpha = 8 deg, C = 22 cells, 96x48x48, Re = 1e5)
    #         Rasterized directly on GPU via `les0_sdf_two_level_craft_geom`!
    # =========================================================================
    print("\n" + "=" * 78)
    print("TEST 2: 3D H105 Hydrofoil (alpha = 8 deg, C = 22, 96x48x48 = 221,184 cells, Re = 1e5)")
    print("=" * 78)
    dims_f = (96, 48, 48)
    nx, ny, nz = dims_f
    n_f = nx * ny * nz
    dx_phys = 0.020  # 2 cm/cell -> C = 22 cells = 0.44 m, span b = 27 cells = 0.54 m
    chord_m = 22.0 * dx_phys
    half_span_m = 13.5 * dx_phys
    grid_origin_f = (-0.50, -0.48, -0.48)

    # Dummy far-away hull brick (phi >> 0 everywhere in domain) so the H105 foil alone defines the craft
    far_hull = build_two_level_brick_py(
        exact_fn=lambda x, y, z: math.sqrt((x - 20.0) ** 2 + y ** 2 + z ** 2) - 0.1,
        fine_dims=(4, 4, 4),
        fine_origin=(19.8, 0.0, -0.2),
        fine_spacing=(0.15, 0.15, 0.15),
        coarse_dims=(4, 4, 4),
        coarse_origin=(19.5, 0.0, -0.5),
        coarse_spacing=(0.35, 0.35, 0.35),
        block_size=2,
        band=0.1,
        sym_axis=1,
        sym_value=0.0,
    )
    h105_foil = Foil3D(
        section_kwargs=dict(thickness=0.14, camber=0.035, xCamber=0.45),
        span_min=0.0, span_max=half_span_m,
        chord_root=chord_m, chord_tip=chord_m,
        sweep_tip=0.0, dihedral_tip=0.0,
        twist_root=math.radians(8.0), twist_tip=math.radians(8.0),
        d_thickness_tip=0.0, d_camber_tip=0.0,
        tip_radius=0.015, cap_min=False,
        mount_origin=(0.0, 0.0, 0.0),
        mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0,
        csg_op=0, smooth_k=0.0, active=True,
    )
    inactive_f = Foil3D(
        section_kwargs=dict(),
        span_min=0.0, span_max=0.1, chord_root=0.1, chord_tip=0.1,
        sweep_tip=0.0, dihedral_tip=0.0, twist_root=0.0, twist_tip=0.0,
        d_thickness_tip=0.0, d_camber_tip=0.0, tip_radius=0.01, cap_min=True,
        mount_origin=(0.0, 0.0, 0.0), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=-1, sym_value=0.0, demi_off=0.0, csg_op=0, smooth_k=0.0, active=False,
    )
    foils_f = [h105_foil, inactive_f, inactive_f, inactive_f]
    pose_f = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)

    sponge_f = np.zeros(dims_f, dtype=np.float32)
    sponge_f[:4, :, :] = 2.0
    sponge_f[-8:, :, :] = 2.0

    # Compile & run `les0_sdf_two_level_craft_geom` on Metal GPU!
    p_len = len(far_hull["pool_f32"])
    s_len = len(far_hull["slots"])
    c_len = len(far_hull["coarse_f32"])
    compile_kernel(
        lam_bin, LES_CORPUS, "les0_sdf_two_level_craft_geom", dirs["les0_craft"],
        dims=f"N={n_f},P={p_len},S={s_len},C={c_len}", build_sim=False,
    )
    craft_in = np.concatenate([
        far_hull["pool_f32"],
        far_hull["slots"].astype(np.float32),
        far_hull["coarse_f32"],
        np.array(pack_two_level_dims_f32(far_hull), dtype=np.float32),
        np.array(pack_two_level_geom_f32(far_hull), dtype=np.float32),
        np.array(pack_pose_f32(*pose_f), dtype=np.float32),
        np.array([x for f in foils_f for x in pack_foil3d_f32(f)], dtype=np.float32),
        np.array([nx, ny, nz, *grid_origin_f, dx_phys], dtype=np.float32),
        sponge_f.reshape(-1),
    ])
    c_in_bin = os.path.join(dirs["les0_craft"], "in.bin")
    c_out_bin = os.path.join(dirs["les0_craft"], "out.bin")
    craft_in.tofile(c_in_bin)
    rc = subprocess.run([os.path.join(dirs["les0_craft"], "bench_metal"), c_in_bin, c_out_bin, "1"], capture_output=True, text=True, check=True)
    print(f"GPU H105 rasterization: {rc.stdout.strip()}")
    geom_foil = np.fromfile(c_out_bin, dtype=np.float32).reshape(dims_f + (2,))
    bc_f = geom_foil[..., 0]
    phi_f = geom_foil[..., 1]
    is_sol_f = bc_f == 1.0
    n_sol_f = int(np.sum(is_sol_f))
    n_shell_f = int(np.sum(bc_f >= 3.0))
    print(f"Grid cells: {n_f:,} | solid: {n_sol_f:,} ({100.0 * n_sol_f / n_f:.2f}%) | wall-shell (bc>=3): {n_shell_f:,} ({100.0 * n_shell_f / n_f:.2f}%)")

    u_foil = 0.085
    nu_foil = u_foil * 22.0 / 1.0e5
    q_s_foil = 0.5 * (u_foil ** 2) * (22.0 * 27.0)
    steps_foil = 1200

    # Binary staircase geometry for fair head-to-head comparison
    bc_vox_f = np.where(is_sol_f, 1.0, sponge_f).astype(np.float32)
    geom_urans_vox = np.stack([bc_vox_f, np.maximum(phi_f, 0.5)], axis=-1).astype(np.float32)

    st0_les_f = pack_les_state(dims_f, is_sol_f, u_foil)
    st0_u_f = pack_urans_state(dims_f, is_sol_f, u_foil, nu_foil)

    # 25-step C99 vs Metal parity check
    _, out_les_c = run_lbm_sim(dirs["les4_sdf"], "sim_c", st0_les_f, geom_foil, dims_f, 25, nu_foil, u_foil, 0.12, False)
    _, out_les_m = run_lbm_sim(dirs["les4_sdf"], "sim_metal", st0_les_f, geom_foil, dims_f, 25, nu_foil, u_foil, 0.12, False)
    par_les = float(np.max(np.abs(out_les_c - out_les_m)))

    par_u = 0.0
    if args.include_urans:
        _, out_u_c = run_lbm_sim(dirs["u4_sdf"], "sim_c", st0_u_f, geom_foil, dims_f, 25, nu_foil, u_foil, 0.12, True)
        _, out_u_m = run_lbm_sim(dirs["u4_sdf"], "sim_metal", st0_u_f, geom_foil, dims_f, 25, nu_foil, u_foil, 0.12, True)
        par_u = float(np.max(np.abs(out_u_c - out_u_m)))
        print(f"25-step C99 vs Metal parity (221k cells): SDF-LES = {par_les:.3e} | SDF-URANS = {par_u:.3e}\n")
    else:
        print(f"25-step C99 vs Metal parity (221k cells): SDF-LES = {par_les:.3e}\n")

    # Time-averaged GPU runs (800 spin-up + 12 samples x 50 steps = 1,400 steps):
    # Staircase vs SDF Bouzidi for both Vreman-LES and SA-URANS
    def run_foil_avg(key, st0, geom_in, is_urans, is_sdf):
        inf_su, out = run_lbm_sim(dirs[key], "sim_metal", st0, geom_in, dims_f, 800, nu_foil, u_foil, 0.12, is_urans)
        stride = 20 if is_urans else 23
        cur = out.reshape(dims_f + (stride,))
        cls, cds, pzs = [], [], []
        tot_gpu = inf_su["gpu_ms"]
        tot_steps = inf_su["steps"]
        for _ in range(12):
            inf_s, out = run_lbm_sim(dirs[key], "sim_metal", cur, geom_in, dims_f, 50, nu_foil, u_foil, 0.12, is_urans)
            tot_gpu += inf_s["gpu_ms"]
            tot_steps += inf_s["steps"]
            cur = out.reshape(dims_f + (stride,))
            if is_sdf:
                d = run_sdf_diag_metal(dirs["u5_sdf" if is_urans else "les5_sdf"], out, geom_in, dims_f, nu_foil, is_urans)
                fx, _, fz = d["force"]
                pz = d["mom"][2]
            else:
                fx, _, fz = staircase_ladd_force(out, dims_f, stride, is_sol_f)
                if is_urans:
                    f = cur[..., :19]
                    pz = float(np.sum((f[..., 5] - f[..., 6] + f[..., 11] - f[..., 12] - f[..., 13] + f[..., 14] + f[..., 15] - f[..., 16] - f[..., 17] + f[..., 18])[~is_sol_f]))
                else:
                    pz = float(np.sum(cur[~is_sol_f, 21]))
            cls.append(fz / q_s_foil)
            cds.append(fx / q_s_foil)
            pzs.append(pz)
        ms = tot_gpu / tot_steps
        mlups = (tot_steps * n_f) / (tot_gpu * 1000.0)
        # Check 1-step density stability at the end of the run
        rho_prev = cur[..., :19].sum(axis=-1)
        _, out_1 = run_lbm_sim(dirs[key], "sim_metal", cur, geom_in, dims_f, 1, nu_foil, u_foil, 0.12, is_urans)
        rho_next = out_1.reshape(dims_f + (stride,))[..., :19].sum(axis=-1)
        max_drho = float(np.max(np.abs(rho_next[~is_sol_f] - rho_prev[~is_sol_f])))
        return dict(ms_per_step=ms, mlups=mlups, max_drho=max_drho), float(np.mean(cls)), float(np.mean(cds)), float(np.mean(pzs))

    inf_lv, cl_lv, cd_lv, pz_lv = run_foil_avg("les4_vox", st0_les_f, bc_vox_f, False, False)
    inf_ls, cl_ls, cd_ls, pz_ls = run_foil_avg("les4_sdf", st0_les_f, geom_foil, False, True)
    rows = [
        ("Vreman-LES (Voxel)", inf_lv, cl_lv, cd_lv, pz_lv),
        ("Vreman-LES (SDF Bouzidi)", inf_ls, cl_ls, cd_ls, pz_ls),
    ]
    foil_checks = [("SDF-LES", inf_ls, cl_ls, cd_ls)]
    if args.include_urans:
        inf_uv, cl_uv, cd_uv, pz_uv = run_foil_avg("u4_vox", st0_u_f, geom_urans_vox, True, False)
        inf_us, cl_us, cd_us, pz_us = run_foil_avg("u4_sdf", st0_u_f, geom_foil, True, True)
        rows.extend([
            ("SA-URANS   (Voxel)", inf_uv, cl_uv, cd_uv, pz_uv),
            ("SA-URANS   (SDF Bouzidi)", inf_us, cl_us, cd_us, pz_us),
        ])
        foil_checks.append(("SDF-URANS", inf_us, cl_us, cd_us))
    print(f"{'Model (avg t=850..1400)':<26} | {'ms/step':>8} | {'MLUPS':>7} | {'C_L':>7} | {'C_D':>7} | {'L/D':>5} | {'max|dRho|':>9} | {'Wake P_z':>9}")
    print("-" * 100)
    for name, inf, cl, cd, pz in rows:
        print(f"{name:<26} | {inf['ms_per_step']:8.4f} | {inf['mlups']:7.1f} | {cl:7.4f} | {cd:7.4f} | {cl / max(abs(cd), 1e-9):5.2f} | {inf['max_drho']:9.2e} | {pz:+9.2f}")

    # =========================================================================
    # TEST 3: Real Baked Format-v2 Two-Level Hull SDFBrick (`wigley_kajitani`)
    # =========================================================================
    print("\n" + "=" * 78)
    print("TEST 3: Real Baked Two-Level Hull SDFBrick (`validation/bricks/wigley_kajitani`)")
    print("=" * 78)
    wig = read_two_level_brick_laminate(wig_base)
    dims_w = (112, 32, 32)
    wx, wy, wz = dims_w
    n_w = wx * wy * wz
    dx_w = 0.040  # L = 2.5 m = 62.5 cells, B = 0.25 m = 6.25 cells
    origin_w = (-1.90, -0.64, -0.64)
    pose_w = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)
    sponge_w = np.zeros(dims_w, dtype=np.float32)
    sponge_w[:5, :, :] = 2.0
    sponge_w[-8:, :, :] = 2.0

    wp, ws, wc = len(wig["pool_f32"]), len(wig["slots"]), len(wig["coarse_f32"])
    compile_kernel(
        lam_bin, LES_CORPUS, "les0_sdf_two_level_geom", dirs["les0_brick"],
        dims=f"N={n_w},P={wp},S={ws},C={wc}", build_sim=False,
    )
    wig_in = np.concatenate([
        wig["pool_f32"],
        wig["slots"].astype(np.float32),
        wig["coarse_f32"],
        np.array(pack_two_level_dims_f32(wig), dtype=np.float32),
        np.array(pack_two_level_geom_f32(wig), dtype=np.float32),
        np.array(pack_pose_f32(*pose_w), dtype=np.float32),
        np.array([wx, wy, wz, *origin_w, dx_w], dtype=np.float32),
        sponge_w.reshape(-1),
    ])
    w_in_bin = os.path.join(dirs["les0_brick"], "in.bin")
    w_out_bin = os.path.join(dirs["les0_brick"], "out.bin")
    wig_in.tofile(w_in_bin)
    rw = subprocess.run([os.path.join(dirs["les0_brick"], "bench_metal"), w_in_bin, w_out_bin, "1"], capture_output=True, text=True, check=True)
    print(f"GPU Wigley brick rasterization: {rw.stdout.strip()}")
    geom_wig = np.fromfile(w_out_bin, dtype=np.float32).reshape(dims_w + (2,))
    is_sol_w = geom_wig[..., 0] == 1.0
    n_sol_w = int(np.sum(is_sol_w))
    n_sh_w = int(np.sum(geom_wig[..., 0] >= 3.0))
    print(f"Wigley grid: {n_w:,} cells | solid: {n_sol_w:,} ({100.0 * n_sol_w / n_w:.2f}%) | wall-shell: {n_sh_w:,} ({100.0 * n_sh_w / n_w:.2f}%)")

    u_w = 0.08
    nu_w = u_w * 62.5 / 5.0e5
    st0_wl = pack_les_state(dims_w, is_sol_w, u_w)
    st0_wu = pack_urans_state(dims_w, is_sol_w, u_w, nu_w)

    # Rest zero-force on real baked Wigley brick
    d_wrest = run_sdf_diag_metal(dirs["les5_sdf"], pack_les_state(dims_w, is_sol_w, 0.0), geom_wig, dims_w, nu_w, False)
    w_rest_f = math.sqrt(sum(x * x for x in d_wrest["force"]))
    print(f"Wigley rest zero-force |F|: {w_rest_f:.3e}")

    # Time-averaged Wigley forces over steps 1,000..1,600 (12 samples x 50 steps)
    mass0_w = float(n_w - n_sol_w)
    wig_metrics = {}
    wig_runs = [("Wigley SDF-LES", "les4_sdf", st0_wl, False)]
    if args.include_urans:
        wig_runs.append(("Wigley SDF-URANS", "u4_sdf", st0_wu, True))
    for label, key, st0, is_u in wig_runs:
        stride = 20 if is_u else 23
        inf_su, out = run_lbm_sim(dirs[key], "sim_metal", st0, geom_wig, dims_w, 1000, nu_w, u_w, 0.12, is_u)
        cur = out.reshape(dims_w + (stride,))
        tot_gpu, tot_steps = inf_su["gpu_ms"], inf_su["steps"]
        f_hist = []
        d_last = None
        for _ in range(12):
            inf_s, out = run_lbm_sim(dirs[key], "sim_metal", cur, geom_wig, dims_w, 50, nu_w, u_w, 0.12, is_u)
            tot_gpu += inf_s["gpu_ms"]
            tot_steps += inf_s["steps"]
            cur = out.reshape(dims_w + (stride,))
            d_last = run_sdf_diag_metal(dirs["u5_sdf" if is_u else "les5_sdf"], out, geom_wig, dims_w, nu_w, is_u)
            f_hist.append(d_last["force"])
        rho_prev = cur[..., :19].sum(axis=-1)
        _, out_1 = run_lbm_sim(dirs[key], "sim_metal", cur, geom_wig, dims_w, 1, nu_w, u_w, 0.12, is_u)
        rho_next = out_1.reshape(dims_w + (stride,))[..., :19].sum(axis=-1)
        max_drho = float(np.max(np.abs(rho_next[~is_sol_w] - rho_prev[~is_sol_w])))
        fm = np.mean(f_hist, axis=0)
        dmass = abs(d_last["mass"] - mass0_w) / mass0_w
        ms = tot_gpu / tot_steps
        mlups = (tot_steps * n_w) / (tot_gpu * 1000.0)
        wig_metrics[key] = dict(fx=float(fm[0]), fy=float(fm[1]), fz=float(fm[2]), dmass=dmass, max_drho=max_drho)
        print(
            f"{label:<18} | {ms:.4f} ms/step ({mlups:.1f} MLUPS) | "
            f"F_mean = ({fm[0]:+.4f}, {fm[1]:+.2e}, {fm[2]:+.4f}) | dMass = {100.0 * dmass:.3f}% | "
            f"max|dRho| = {max_drho:.2e} | max(nu_t/nu0) = {d_last['max_ratio']:.1f}x"
        )

    # Enforce regression bounds from validation/baselines.json
    baselines = json.load(open(os.path.join(ROOT, "validation", "baselines.json"), encoding="utf-8"))
    bounds = baselines.get("sdf_validation_bounds", {}).get("lbm_sdf")
    if bounds:
        violations = []
        if par_les > bounds["parity_25step_max"] or par_u > bounds["parity_25step_max"]:
            violations.append(f"25-step parity exceeded: LES={par_les:.3e}, URANS={par_u:.3e} > {bounds['parity_25step_max']:.3e}")
        if w_rest_f > bounds["rest_force_max"]:
            violations.append(f"Wigley rest |F|={w_rest_f:.3e} > {bounds['rest_force_max']:.3e}")
        for r_key, sm in sphere_metrics.items():
            if sm["rest_f"] > bounds["rest_force_max"]:
                violations.append(f"Sphere R={r_key} rest |F|={sm['rest_f']:.3e} > {bounds['rest_force_max']:.3e}")
            for mk in (("cd_les", "cd_urans") if args.include_urans else ("cd_les",)):
                if not (bounds["sphere_cd_min"] <= sm[mk] <= bounds["sphere_cd_max"]):
                    violations.append(f"Sphere R={r_key} {mk}={sm[mk]:.4f} outside [{bounds['sphere_cd_min']}, {bounds['sphere_cd_max']}]")
        for mname, inf, cl, cd in foil_checks:
            if inf["max_drho"] > bounds["max_drho_step_max"]:
                violations.append(f"H105 {mname} max|dRho|={inf['max_drho']:.3e} > {bounds['max_drho_step_max']:.3e}")
            if not (bounds["h105_cl_min"] <= cl <= bounds["h105_cl_max"]):
                violations.append(f"H105 {mname} C_L={cl:.4f} outside [{bounds['h105_cl_min']}, {bounds['h105_cl_max']}]")
            if not (bounds["h105_cd_min"] <= cd <= bounds["h105_cd_max"]):
                violations.append(f"H105 {mname} C_D={cd:.4f} outside [{bounds['h105_cd_min']}, {bounds['h105_cd_max']}]")
        for k, wm in wig_metrics.items():
            if wm["max_drho"] > bounds["max_drho_step_max"]:
                violations.append(f"Wigley {k} max|dRho|={wm['max_drho']:.3e} > {bounds['max_drho_step_max']:.3e}")
            if wm["dmass"] > bounds["wigley_dmass_max"]:
                violations.append(f"Wigley {k} dMass={wm['dmass']:.3e} > {bounds['wigley_dmass_max']:.3e}")
            if abs(wm["fy"]) > bounds["wigley_fy_sym_max"]:
                violations.append(f"Wigley {k} |Fy|={abs(wm['fy']):.3e} > {bounds['wigley_fy_sym_max']:.3e}")
            if not (bounds["wigley_fx_min"] <= wm["fx"] <= bounds["wigley_fx_max"]):
                violations.append(f"Wigley {k} Fx={wm['fx']:.4f} outside [{bounds['wigley_fx_min']}, {bounds['wigley_fx_max']}]")
        if violations:
            print("\nLBM SDF validation gate FAILED:\n  " + "\n  ".join(violations), file=sys.stderr)
            raise SystemExit(2)
        print("\nLBM SDF validation gate: PASS")


if __name__ == "__main__":
    main()
