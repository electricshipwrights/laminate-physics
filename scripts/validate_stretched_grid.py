#!/usr/bin/env python3
"""
Issue #176 Rectilinear Stretched-Grid End-to-End Validation Suite (`lam_interfoam` & `lam_seakeeping`).

Verifies all Issue #176 acceptance criteria on Apple Metal GPU (with C99 fallback/parity):
  1. parity      — Exact C99 vs Metal parity on stretched `lam_interfoam` & `lam_seakeeping`
                   kernels + exact uniform-limit equivalence when `dxyz = (dx, dx, dx)`.
  2. hydrostatic — Exact still-water hydrostatic equilibrium (`|Fx| < 1e-3 N`, buoyancy error `<= 1%`)
                   and mass conservation (`|dVol| <= 0.2%`) on stretched grids in both solvers.
  3. suboff      — DARPA SUBOFF AFF-1 single-phase drag on a stretched grid at the same cell count
                   (`144 x 40 x 40 = 230,400` cells, packing fine `dy, dz` across `D = 0.508 m`),
                   bringing drag from uniform `2.2-2.8x` EFD down within `+-15%` of EFD.
  4. series62    — DTMB Series 62 Model 4667-1 running in deep water (`Fnh < 0.5` across all speeds
                   `Fn_nabla = 1.21..2.73`) on `144 x 32 x 44 = 202,752` cells (identical to uniform
                   `176 x 32 x 36 = 202,752`, zero cell-count increase) with 2-DOF heave+pitch FSI.

Usage:
  python3 scripts/validate_stretched_grid.py --only parity,hydrostatic,suboff,series62
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import irregular_sea
from lam_cli import find_lam_bin
from lam_sim import (
    _clang_cmd,
    _patch_metal_driver_for_batching,
    compile_kernel,
    compile_kernel_modules,
    compile_pipeline,
    count_leaves,
    emit_embedded_msl_source,
    emit_read_val,
    emit_write_val,
    parse_c_abi,
    parse_metal_abi,
    parse_schedule,
)
from run_interfoam_dambreak import parse_pipe_metrics
from sdf_brick_py import read_two_level_brick_laminate
from sdf_foil_py import Foil3D
from stretched_grid import make_dual_focus_axis, make_stretched_axis, make_stretched_grid_3d
from validate_interfoam_sdf import (
    INACTIVE_FOIL,
    far_away_hull,
    pack_foil3d_f32,
    pack_pose_f32,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
)
from validate_literature_viscous import G, bake_suboff_brick, load_lit

IF_CORPUS = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")
SK_CORPUS = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")
BRICKS_DIR = os.path.join(ROOT, "validation", "bricks")

IF_SCELL_FLOATS = 18  # 15-float IfSdfCell + 3-float dxyz
SK_SCELL_FLOATS = 20  # 17-float SkCell + 3-float dxyz
IF_TAIL_FLOATS = 9    # 3 dims + 6 IfCfg
SK_TAIL_FLOATS = 3 + 31 + 161  # 195 floats (dims + SkCfg + SkSea)


def _run(cmd: list[str], label: str) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{label} failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    if "fault=0x0" not in r.stdout and "fault=0x" in r.stdout:
        raise RuntimeError(f"{label} reported non-zero Laminate fault:\n{r.stdout}")
    return r.stdout.strip()


def _pack_if_tail(dims: tuple[int, int, int], cfg6: tuple[float, ...]) -> np.ndarray:
    return np.array([float(dims[0]), float(dims[1]), float(dims[2])] + [float(x) for x in cfg6], dtype=np.float32)


def _pack_sk_tail(dims: tuple[int, int, int], cfg31: list[float], with_sea: bool = True) -> np.ndarray:
    base = [float(dims[0]), float(dims[1]), float(dims[2])] + [float(x) for x in cfg31]
    if with_sea:
        base += irregular_sea.sea_tail_floats(None)
    return np.array(base, dtype=np.float32)


def _build_stretched_if_base(
    dims: tuple[int, int, int],
    pos: np.ndarray,
    dxyz: np.ndarray,
    z_wl: float,
    u_inf: float,
    rigid_top: bool = False,
    sponge_cells: int = 12,
) -> np.ndarray:
    nx, ny, nz = dims
    cells = np.zeros((nx, ny, nz, IF_SCELL_FLOATS), dtype=np.float32)
    z = pos[..., 2].astype(np.float64)
    dz = dxyz[..., 2].astype(np.float64)
    alpha = np.clip(0.5 + (z_wl - z) / np.maximum(dz, 1e-6), 0.0, 1.0)
    gz = 9.81 * (z - z_wl) if abs(z_wl) < 50.0 else 9.81 * z

    bc = np.zeros(dims, dtype=np.float64)
    if sponge_cells > 0:
        for i in range(nx):
            if i == 0:
                bc[i, :, :] = 1.0
            elif i < sponge_cells:
                bc[i, :, :] = ((sponge_cells - i) / float(sponge_cells)) ** 2
            elif i == nx - 1:
                bc[i, :, :] = 1.0
            elif i >= nx - sponge_cells:
                bc[i, :, :] = ((i - (nx - 1 - sponge_cells)) / float(sponge_cells)) ** 2
    else:
        bc[0, :, :] = -1.0
        bc[-1, :, :] = -1.0
    bc[:, 0, :] = -1.0
    bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -1.0 if rigid_top else -2.0

    fl = bc > -0.5
    cells[..., 0] = np.where(fl, alpha, 0.0)
    cells[..., 1] = np.where(fl, 1e-5, 0.0)
    cells[..., 2] = gz
    cells[..., 3] = bc
    cells[..., 4] = 1.0  # phi
    cells[..., 5] = 0.0  # chi
    cells[..., 6] = np.where(fl | (bc < -1.75), u_inf, 0.0)
    cells[..., 12:15] = 1.0  # open
    cells[..., 15:18] = dxyz
    return cells


def _apply_if_solid_vel(st: np.ndarray) -> np.ndarray:
    out = st.copy()
    solid = out[..., 4] <= 0.0
    out[..., 6][solid] = 0.0
    out[..., 7][solid] = 0.0
    out[..., 8][solid] = 0.0
    return out


def _run_if6_stretched(diag_bin: str, st: np.ndarray, dims: tuple[int, int, int], cfg6: tuple[float, ...], work_dir: str, tag: str) -> dict:
    ip = os.path.join(work_dir, f"{tag}_if6_in.bin")
    op = os.path.join(work_dir, f"{tag}_if6_out.bin")
    with open(ip, "wb") as f:
        st.astype(np.float32).ravel().tofile(f)
        _pack_if_tail(dims, cfg6).tofile(f)
    _run([diag_bin, ip, op, "1"], f"{tag}_if6")
    vals = np.fromfile(op, dtype=np.float32)
    return {
        "water_vol": float(vals[0]),
        "mix_ke": float(vals[1]),
        "px": float(vals[2]),
        "pz": float(vals[3]),
        "fx": float(vals[4]),
        "fz": float(vals[5]),
    }


def _shifted_brick(brick: dict, dx: float, dy: float, dz: float) -> dict:
    b = dict(brick)
    fo = brick["fine_origin"]
    co = brick["coarse_origin"]
    b["fine_origin"] = (fo[0] + dx, fo[1] + dy, fo[2] + dz)
    b["coarse_origin"] = (co[0] + dx, co[1] + dy, co[2] + dz)
    return b


# =============================================================================
# SUITE 1: EXACT C99 vs METAL PARITY + UNIFORM-LIMIT EQUIVALENCE
# =============================================================================

def run_suite_parity(lam_bin: str, work_dir: str, use_metal: bool) -> None:
    print("\n=== Suite 1: Stretched-Grid C99 vs Metal Parity & Uniform-Limit Equivalence ===")
    dims = (16, 12, 12)
    nx, ny, nz = dims
    n_cells = nx * ny * nz

    cx, wx, _ = make_stretched_axis(nx, -0.2, 0.2, 0.04, lo_target=-0.5, hi_target=0.5, max_ratio=1.15)
    cy, wy, _ = make_stretched_axis(ny, -0.1, 0.1, 0.03, lo_target=-0.3, hi_target=0.3, max_ratio=1.15)
    cz, wz, _ = make_stretched_axis(nz, -0.06, 0.06, 0.02, lo_target=-0.25, hi_target=0.18, max_ratio=1.15, snap_face=0.0)
    pos, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)

    rng = np.random.default_rng(176)
    dt = 0.002
    dx_ref = 0.03
    if_cfg = (dt, dx_ref, 2.5, 1.0, 0.78, 0.42)
    if_st = _build_stretched_if_base(dims, pos, dxyz, z_wl=0.0, u_inf=2.5, rigid_top=False, sponge_cells=2)
    # Place a small solid sphere at origin for cut-cell coverage
    r_sph = np.sqrt(pos[..., 0] ** 2 + pos[..., 1] ** 2 + (pos[..., 2] + 0.04) ** 2) - 0.055
    if_st[..., 4] = r_sph
    dmin = np.min(dxyz, axis=-1)
    sig = np.clip(0.5 - r_sph / (2.0 * 0.65 * dmin), 0.0, 1.0)
    if_st[..., 5] = np.where(if_st[..., 3] > -0.5, sig * sig * (3.0 - 2.0 * sig), 0.0)
    if_st[..., 6] += 0.3 * rng.standard_normal(dims).astype(np.float32) * (r_sph > 0.0)
    if_st[..., 7] += 0.2 * rng.standard_normal(dims).astype(np.float32) * (r_sph > 0.0)
    if_st[..., 8] += 0.2 * rng.standard_normal(dims).astype(np.float32) * (r_sph > 0.0)
    if_st[..., 9] = (15.0 * rng.standard_normal(dims)).astype(np.float32) * (r_sph > 0.0) * (if_st[..., 3] > -0.5)

    if_kw = np.zeros((nx, ny, nz, 2), dtype=np.float32)
    if_kw[..., 0] = np.where(if_st[..., 3] > -0.5, 0.008 + 0.002 * np.abs(rng.standard_normal(dims)), 0.0)
    if_kw[..., 1] = np.where(if_st[..., 3] > -0.5, 35.0 + 10.0 * np.abs(rng.standard_normal(dims)), 0.0)

    if_kernels = [
        ("if1_sdf_stretched_plic_advect", False, False),
        ("if2_sdf_stretched_mom_sa_predict", False, False),
        ("if2_sdf_stretched_mom_les_predict", False, False),
        ("if2_sdf_stretched_mom_sst_predict", False, True),
        ("if2_sdf_stretched_mom_sst_visc", False, True),
        ("if3_sdf_stretched_prgh_rhs_init", False, False),
        ("if4_sdf_stretched_prgh_mg", True, False),
        ("if4_sdf_stretched_prgh_poisson_pcg", False, False),
        ("if5_sdf_stretched_vel_correct", False, False),
        ("if5_sdf_stretched_vof_vel_step", False, False),
        ("if5_sdf_stretched_plic_vof_vel_step", False, False),
        ("if6_sdf_stretched_two_phase_forces", False, False),
    ]
    if_tail = _pack_if_tail(dims, if_cfg)
    for kname, needs_mg, has_kw in if_kernels:
        kdir = os.path.join(work_dir, f"par_{kname}")
        dims_str = f"N={n_cells}"
        if needs_mg:
            mx, my, mz = nx, ny, nz
            ns = []
            for _ in range(4):
                mx, my, mz = (mx + 1) // 2, (my + 1) // 2, (mz + 1) // 2
                ns.append(mx * my * mz)
            dims_str += f",N1={ns[0]},N2={ns[1]},N3={ns[2]},N4={ns[3]}"
        compile_kernel(lam_bin, IF_CORPUS, kname, kdir, dims=dims_str, build_sim=False, build_metal=use_metal)
        ip = os.path.join(kdir, "in.bin")
        oc = os.path.join(kdir, "out_c.bin")
        om = os.path.join(kdir, "out_m.bin")
        with open(ip, "wb") as f:
            if_st.ravel().tofile(f)
            if has_kw:
                if_kw.ravel().tofile(f)
            if_tail.tofile(f)
            if needs_mg:
                mx, my, mz = nx, ny, nz
                for _ in range(4):
                    mx, my, mz = (mx + 1) // 2, (my + 1) // 2, (mz + 1) // 2
                    np.zeros(mx * my * mz, dtype=np.float32).tofile(f)
        _run([os.path.join(kdir, "bench_c"), ip, oc, "1"], f"{kname}_c")
        vc = np.fromfile(oc, dtype=np.float32)
        assert np.all(np.isfinite(vc)), f"{kname} C99 non-finite"
        if use_metal:
            _run([os.path.join(kdir, "bench_metal"), ip, om, "1"], f"{kname}_m")
            vm = np.fromfile(om, dtype=np.float32)
            assert np.all(np.isfinite(vm)), f"{kname} Metal non-finite"
            rel = float(np.max(np.abs(vc - vm)) / max(float(np.max(np.abs(vc))), 1.0))
            print(f"  [PASS] {kname:38s} | C99 vs Metal max_rel={rel:.3e}")
            assert rel < 1e-4, f"{kname} C99/Metal mismatch: {rel}"

    # Stretched craft SDF sampler (`if0_sdf_stretched_two_level_craft_geom`) C99 vs Metal parity
    fh_par = far_away_hull()
    fp_p, fs_p, fc_p = len(fh_par["pool_f32"]), len(fh_par["slots"]), len(fh_par["coarse_f32"])
    foil_par = Foil3D(
        section_kwargs=dict(thickness=0.12, xThickness=0.30, camber=0.02, xCamber=0.40),
        span_min=-0.12, span_max=0.12,
        chord_root=0.18, chord_tip=0.12,
        sweep_tip=0.02, dihedral_tip=0.0,
        twist_root=math.radians(4.0), twist_tip=math.radians(4.0),
        d_thickness_tip=0.0, d_camber_tip=0.0,
        tip_radius=0.004, cap_min=True,
        mount_origin=(-0.06, 0.0, -0.02),
        mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=-1, sym_value=0.0, demi_off=0.0,
        csg_op=0, smooth_k=0.0, active=True,
    )
    foils_par_f32 = np.array(
        [x for fo in (foil_par, INACTIVE_FOIL, INACTIVE_FOIL, INACTIVE_FOIL) for x in pack_foil3d_f32(fo)],
        dtype=np.float32,
    )
    pose_par_f32 = np.array(pack_pose_f32((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0), dtype=np.float32)
    kdir_if0c = os.path.join(work_dir, "par_if0_sdf_stretched_two_level_craft_geom")
    compile_kernel(
        lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_craft_geom", kdir_if0c,
        dims=f"N={n_cells},P={fp_p},S={fs_p},C={fc_p}", build_sim=False, build_metal=use_metal,
    )
    ip_if0c = os.path.join(kdir_if0c, "in.bin")
    oc_if0c = os.path.join(kdir_if0c, "out_c.bin")
    om_if0c = os.path.join(kdir_if0c, "out_m.bin")
    with open(ip_if0c, "wb") as f:
        if_st.ravel().tofile(f)
        pos.astype(np.float32).ravel().tofile(f)
        fh_par["pool_f32"].tofile(f)
        fh_par["slots"].astype(np.float32).tofile(f)
        fh_par["coarse_f32"].tofile(f)
        np.array(pack_two_level_dims_f32(fh_par), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(fh_par), dtype=np.float32).tofile(f)
        pose_par_f32.tofile(f)
        foils_par_f32.tofile(f)
        np.array([*dims, 0.65], dtype=np.float32).tofile(f)
    _run([os.path.join(kdir_if0c, "bench_c"), ip_if0c, oc_if0c, "1"], "if0_sdf_stretched_two_level_craft_geom_c")
    vc_if0c = np.fromfile(oc_if0c, dtype=np.float32)
    assert np.all(np.isfinite(vc_if0c)), "if0_sdf_stretched_two_level_craft_geom C99 non-finite"
    if use_metal:
        _run([os.path.join(kdir_if0c, "bench_metal"), ip_if0c, om_if0c, "1"], "if0_sdf_stretched_two_level_craft_geom_m")
        vm_if0c = np.fromfile(om_if0c, dtype=np.float32)
        assert np.all(np.isfinite(vm_if0c)), "if0_sdf_stretched_two_level_craft_geom Metal non-finite"
        rel_if0c = float(np.max(np.abs(vc_if0c - vm_if0c)) / max(float(np.max(np.abs(vc_if0c))), 1.0))
        print(f"  [PASS] {'if0_sdf_stretched_two_level_craft_geom':38s} | C99 vs Metal max_rel={rel_if0c:.3e}")
        assert rel_if0c < 1e-4, f"if0_sdf_stretched_two_level_craft_geom C99/Metal mismatch: {rel_if0c}"

    # Seakeeping stretched kernels parity
    sk_cfg31 = [
        dt, dx_ref, 2.5, 1.0, 0.78, 0.42,
        0.0, 1.0, 0.0, 1.0, 0.0, 0.25,
        0.4, 0.12, 0.06, 0.06, 0.0, 0.85 * dx_ref,
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    sk_st = np.zeros((nx, ny, nz, SK_SCELL_FLOATS), dtype=np.float32)
    sk_st[..., 0] = if_st[..., 0]
    sk_st[..., 1] = if_st[..., 1]
    sk_bc = np.where(if_st[..., 3] < -1.5, -2.0, np.where(if_st[..., 3] < -0.5, -1.25, if_st[..., 3]))
    sk_st[..., 2] = sk_bc
    sk_st[..., 3] = r_sph
    sk_st[..., 4] = if_st[..., 5]
    sk_st[..., 5:8] = pos
    sk_st[..., 8:11] = if_st[..., 6:9]
    sk_st[..., 11] = if_st[..., 9]
    sk_st[..., 14:17] = 1.0
    sk_st[..., 17:20] = dxyz

    sk_kw = np.zeros((nx, ny, nz, 2), dtype=np.float32)
    sk_kw[..., 0] = np.where(sk_bc > -1.125, if_kw[..., 0], 0.0)
    sk_kw[..., 1] = np.where(sk_bc > -1.125, if_kw[..., 1], 0.0)

    sk_tail_sea = _pack_sk_tail(dims, sk_cfg31, with_sea=True)
    sk_tail_nosea = _pack_sk_tail(dims, sk_cfg31, with_sea=False)
    sk_kernels = [
        ("sk1_stretched_plic_advect", False, True, False),
        ("sk2_stretched_mom_sa_predict", False, True, False),
        ("sk2_stretched_mom_sst_predict", False, True, True),
        ("sk2_stretched_mom_sst_visc", False, True, True),
        ("sk3_stretched_prgh_rhs_init", False, True, False),
        ("sk4_stretched_prgh_mg", True, True, False),
        ("sk4_stretched_prgh_poisson_pcg", False, True, False),
        ("sk5_stretched_vel_correct", False, True, False),
        ("sk5_stretched_vof_vel_step", False, True, False),
        ("sk6_stretched_forces_moments", False, False, False),
    ]
    for kname, needs_mg, has_sea, has_kw in sk_kernels:
        kdir = os.path.join(work_dir, f"par_{kname}")
        dims_str = f"N={n_cells}"
        if needs_mg:
            mx, my, mz = nx, ny, nz
            ns = []
            for _ in range(4):
                mx, my, mz = (mx + 1) // 2, (my + 1) // 2, (mz + 1) // 2
                ns.append(mx * my * mz)
            dims_str += f",N1={ns[0]},N2={ns[1]},N3={ns[2]},N4={ns[3]}"
        compile_kernel(lam_bin, SK_CORPUS, kname, kdir, dims=dims_str, build_sim=False, build_metal=use_metal)
        ip = os.path.join(kdir, "in.bin")
        oc = os.path.join(kdir, "out_c.bin")
        om = os.path.join(kdir, "out_m.bin")
        with open(ip, "wb") as f:
            sk_st.ravel().tofile(f)
            if has_kw:
                sk_kw.ravel().tofile(f)
            (sk_tail_sea if has_sea else sk_tail_nosea).tofile(f)
            if needs_mg:
                mx, my, mz = nx, ny, nz
                for _ in range(4):
                    mx, my, mz = (mx + 1) // 2, (my + 1) // 2, (mz + 1) // 2
                    np.zeros(mx * my * mz, dtype=np.float32).tofile(f)
        _run([os.path.join(kdir, "bench_c"), ip, oc, "1"], f"{kname}_c")
        vc = np.fromfile(oc, dtype=np.float32)
        assert np.all(np.isfinite(vc)), f"{kname} C99 non-finite"
        if use_metal:
            _run([os.path.join(kdir, "bench_metal"), ip, om, "1"], f"{kname}_m")
            vm = np.fromfile(om, dtype=np.float32)
            assert np.all(np.isfinite(vm)), f"{kname} Metal non-finite"
            rel = float(np.max(np.abs(vc - vm)) / max(float(np.max(np.abs(vc))), 1.0))
            print(f"  [PASS] {kname:38s} | C99 vs Metal max_rel={rel:.3e}")
            assert rel < 1e-4, f"{kname} C99/Metal mismatch: {rel}"

    # Persistent `(k, omega)` aux-buffer checkpoint continuity (`10 + 10 == 20` steps) on stretched SST
    for ptag, corpus, sched_s, st_arr, tail_arr, c_floats in [
        (
            "IF-Stretched-SST",
            IF_CORPUS,
            "if2_sdf_stretched_mom_sst_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vel_correct:1",
            if_st,
            if_tail,
            IF_SCELL_FLOATS,
        ),
        (
            "SK-Stretched-SST",
            SK_CORPUS,
            "sk2_stretched_mom_sst_predict:1,sk3_stretched_prgh_rhs_init:1,sk4_stretched_prgh_mg:1,sk5_stretched_vel_correct:1",
            sk_st,
            sk_tail_sea,
            SK_SCELL_FLOATS,
        ),
    ]:
        adir = os.path.join(work_dir, f"aux_{ptag}")
        pc_b, pm_b = compile_pipeline(lam_bin, corpus, sched_s, n_cells, adir, build_metal=use_metal)
        pbin = pm_b if use_metal else pc_b
        p_in = os.path.join(adir, "in.bin")
        p_20 = os.path.join(adir, "out_20.bin")
        p_10 = os.path.join(adir, "out_10.bin")
        p_in10 = os.path.join(adir, "in_10.bin")
        p_aux = os.path.join(adir, "aux_10.bin")
        p_10_10 = os.path.join(adir, "out_10_10.bin")
        with open(p_in, "wb") as f:
            st_arr.ravel().tofile(f)
            tail_arr.tofile(f)
        _run([pbin, p_in, p_20, "20"], f"{ptag}_20")
        _run([pbin, p_in, p_10, "10", "--aux-out", p_aux], f"{ptag}_10")
        with open(p_in10, "wb") as f:
            np.fromfile(p_10, dtype=np.float32).tofile(f)
            tail_arr.tofile(f)
        _run([pbin, p_in10, p_10_10, "10", "--aux-in", p_aux], f"{ptag}_10_10")
        a20 = np.fromfile(p_20, dtype=np.float32).reshape((nx, ny, nz, c_floats))
        a10_10 = np.fromfile(p_10_10, dtype=np.float32).reshape((nx, ny, nz, c_floats))
        cdiff = float(np.max(np.abs(a10_10 - a20)))
        print(f"  [PASS] {ptag:38s} | 10+10 aux-checkpoint diff={cdiff:.3e}")
        assert cdiff <= 1e-6, f"{ptag} aux checkpoint continuity broken: {cdiff}"

    # Stretched oblique-sphere Newton's-3rd-law wall-shear check (`if2_sdf_stretched_mom_sst_*` vs `if6`)
    if_n3 = np.zeros((nx, ny, nz, IF_SCELL_FLOATS), dtype=np.float32)
    bc_n3 = np.zeros(dims, dtype=np.float32)
    bc_n3[:, 0, :] = -1.0; bc_n3[:, -1, :] = -1.0; bc_n3[:, :, 0] = -1.0; bc_n3[:, :, -1] = -1.0
    fl_n3 = bc_n3 > -0.5
    r_n3 = (np.sqrt(pos[..., 0] ** 2 + pos[..., 1] ** 2 + pos[..., 2] ** 2) - 0.048).astype(np.float32)
    dmin_n3 = np.min(dxyz, axis=-1)
    sig_n3 = np.clip(0.5 - r_n3 / (2.0 * 0.65 * dmin_n3), 0.0, 1.0)
    if_n3[..., 0] = np.where(fl_n3, 1.0, 0.0)
    if_n3[..., 1] = np.where(fl_n3 & (r_n3 > 0.0), 1e-5, 0.0)
    if_n3[..., 2] = 0.0  # gz = 0, p_rgh = 0 => pressure force identically 0 on any stretched grid
    if_n3[..., 3] = bc_n3
    if_n3[..., 4] = r_n3
    if_n3[..., 5] = np.where(fl_n3, sig_n3 * sig_n3 * (3.0 - 2.0 * sig_n3), 0.0)
    if_n3[..., 6] = np.where(fl_n3 & (r_n3 > 0.0), 2.5, 0.0)
    if_n3[..., 12] = np.where((r_n3 > 0.0) & (np.roll(r_n3, -1, axis=0) > 0.0), 1.0, 0.0)
    if_n3[..., 13] = np.where((r_n3 > 0.0) & (np.roll(r_n3, -1, axis=1) > 0.0), 1.0, 0.0)
    if_n3[..., 14] = np.where((r_n3 > 0.0) & (np.roll(r_n3, -1, axis=2) > 0.0), 1.0, 0.0)
    if_n3[..., 15:18] = dxyz
    dt_n3 = 0.05  # Larger probe dt avoids float32 `2.5f + O(1e-5f)` ULP cancellation noise while advTot == 0
    tail_n3 = _pack_if_tail(dims, (dt_n3, dx_ref, 2.5, 1.0, 0.78, 0.42))
    k_f6 = os.path.join(work_dir, "par_if6_sdf_stretched_two_phase_forces")
    ip_f6, op_f6 = os.path.join(k_f6, "in_n3.bin"), os.path.join(k_f6, "out_n3.bin")
    with open(ip_f6, "wb") as f:
        if_n3.ravel().tofile(f)
        tail_n3.tofile(f)
    _run([os.path.join(k_f6, "bench_c"), ip_f6, op_f6, "1"], "if6_n3")
    fx_body_n3 = float(np.fromfile(op_f6, dtype=np.float32)[4])
    assert fx_body_n3 > 1e-3, f"Expected positive oblique-sphere wall shear Fx, got {fx_body_n3}"
    dv_n3 = np.prod(dxyz.astype(np.float64), axis=-1)
    interior_mask = np.zeros(dims, dtype=bool)
    interior_mask[2:-2, 2:-2, 2:-2] = True
    active_n3 = interior_mask & (r_n3 > 0.0)
    for sst_k in ("if2_sdf_stretched_mom_sst_predict", "if2_sdf_stretched_mom_sst_visc"):
        k_s = os.path.join(work_dir, f"par_{sst_k}")
        ip_n3, op_n3 = os.path.join(k_s, "in_n3.bin"), os.path.join(k_s, "out_n3.bin")
        with open(ip_n3, "wb") as f:
            if_n3.ravel().tofile(f)
            np.zeros((nx, ny, nz, 2), dtype=np.float32).ravel().tofile(f)
            tail_n3.tofile(f)
        _run([os.path.join(k_s, "bench_c"), ip_n3, op_n3, "1"], f"{sst_k}_n3")
        out_n3 = np.fromfile(op_n3, dtype=np.float32)[: n_cells * 18].reshape((nx, ny, nz, 18))
        du_x = (out_n3[..., 6].astype(np.float64) - if_n3[..., 6].astype(np.float64)) * active_n3
        fx_fluid_sink = float(-np.sum(1000.0 * dv_n3 * du_x) / dt_n3)
        n3_rel = abs(fx_fluid_sink - fx_body_n3) / abs(fx_body_n3)
        print(f"  [PASS] Newton-3rd oblique wall shear {sst_k:30s} | sink={fx_fluid_sink:.5f} N vs if6={fx_body_n3:.5f} N (rel={n3_rel:.3e})")
        assert n3_rel < 1e-5, f"Broken Newton-3rd wall shear in {sst_k}: {fx_fluid_sink} vs {fx_body_n3} (rel={n3_rel})"

    # Uniform-limit equivalence: stretched(dx, dx, dx) == uniform(dx) across vel, SST, and MYC-PLIC
    # Includes an embedded surface-piercing SDF slab (IF) and oblique SDF sphere (SK) so GCIBM wall
    # cells (`dArea > 0`, `ifSdfSpaldingFromProbe` / `skStretchedSpaldingWall`, `yWall`) and solid-cell
    # `alpha` extrapolation are actively exercised alongside free-surface fluid cells.
    dx_u = 0.04
    pos_u = np.zeros((nx, ny, nz, 3), dtype=np.float32)
    pos_u[..., 0] = ((np.arange(nx) - 0.5 * nx + 0.5) * dx_u)[:, None, None]
    pos_u[..., 1] = ((np.arange(ny) - 0.5 * ny + 0.5) * dx_u)[None, :, None]
    pos_u[..., 2] = ((np.arange(nz) - nz // 2 + 0.5) * dx_u)[None, None, :]
    dxyz_u = np.full((nx, ny, nz, 3), dx_u, dtype=np.float32)
    if_u_s = _build_stretched_if_base(dims, pos_u, dxyz_u, z_wl=0.0, u_inf=1.5, rigid_top=False, sponge_cells=2)
    phi_slab = (np.abs(pos_u[..., 0]) - 0.05).astype(np.float32)
    sig_slab = np.clip(0.5 - phi_slab / (2.0 * 0.65 * dx_u), 0.0, 1.0)
    fl_u = if_u_s[..., 3] > -0.5
    if_u_s[..., 4] = phi_slab
    if_u_s[..., 5] = np.where(fl_u, sig_slab * sig_slab * (3.0 - 2.0 * sig_slab), 0.0)
    if_u_s[..., 6] = np.where(phi_slab > 0.0, if_u_s[..., 6] + 0.25 * rng.standard_normal(dims).astype(np.float32) * fl_u, 0.0)
    if_u_s[..., 7] = np.where(phi_slab > 0.0, 0.15 * rng.standard_normal(dims).astype(np.float32) * fl_u, 0.0)
    if_u_s[..., 8] = np.where(phi_slab > 0.0, 0.15 * rng.standard_normal(dims).astype(np.float32) * fl_u, 0.0)
    if_u_s[..., 9] = (10.0 * rng.standard_normal(dims)).astype(np.float32) * fl_u * (phi_slab > 0.0)
    if_u_s[..., 12] = np.where((phi_slab > 0.0) & (np.roll(phi_slab, -1, axis=0) > 0.0), 1.0, 0.0)
    if_u_s[..., 13] = np.where(phi_slab > 0.0, 1.0, 0.0)
    if_u_s[..., 14] = np.where(phi_slab > 0.0, 1.0, 0.0)
    if_u_plain = if_u_s[..., :15].copy()
    if_kw_u = np.where((fl_u & (phi_slab > 0.0))[..., None], if_kw, 0.0).astype(np.float32)
    cfg_u = (dt, dx_u, 1.5, 1.0, 0.78, 0.42)
    tail_u = _pack_if_tail(dims, cfg_u)

    for u_name, s_name, has_kw_u, tol_u in [
        ("if5_sdf_vel_correct", "if5_sdf_stretched_vel_correct", False, 1e-6),
        ("if5_sdf_plic_vof_vel_step", "if5_sdf_stretched_plic_vof_vel_step", False, 1e-5),
        ("if2_sdf_mom_sst_predict", "if2_sdf_stretched_mom_sst_predict", True, 1e-5),
    ]:
        k_uni = os.path.join(work_dir, f"uni_{u_name}")
        compile_kernel(lam_bin, IF_CORPUS, u_name, k_uni, dims=f"N={n_cells}", build_sim=False, build_metal=False)
        ip_u, op_u = os.path.join(k_uni, "in.bin"), os.path.join(k_uni, "out.bin")
        with open(ip_u, "wb") as f:
            if_u_plain.ravel().tofile(f)
            if has_kw_u:
                if_kw_u.ravel().tofile(f)
            tail_u.tofile(f)
        _run([os.path.join(k_uni, "bench_c"), ip_u, op_u, "1"], f"uni_{u_name}")
        k_str = os.path.join(work_dir, f"par_{s_name}")
        ip_s, op_s = os.path.join(k_str, "in_u.bin"), os.path.join(k_str, "out_u.bin")
        with open(ip_s, "wb") as f:
            if_u_s.ravel().tofile(f)
            if has_kw_u:
                if_kw_u.ravel().tofile(f)
            tail_u.tofile(f)
        _run([os.path.join(k_str, "bench_c"), ip_s, op_s, "1"], f"str_{s_name}_u")
        raw_u = np.fromfile(op_u, dtype=np.float32)
        raw_s = np.fromfile(op_s, dtype=np.float32)
        v_u = raw_u[: n_cells * 15].reshape((nx, ny, nz, 15))
        v_s = raw_s[: n_cells * 18].reshape((nx, ny, nz, 18))[..., :15]
        rel_u = float(np.max(np.abs(v_u - v_s)) / max(float(np.max(np.abs(v_u))), 1.0))
        if has_kw_u:
            kw_u = raw_u[n_cells * 15 :]
            kw_s = raw_s[n_cells * 18 :]
            rel_u = max(rel_u, float(np.max(np.abs(kw_u - kw_s)) / max(float(np.max(np.abs(kw_u))), 1.0)))
        print(f"  [PASS] Uniform-limit {s_name:32s} | max_rel={rel_u:.3e}")
        assert rel_u < tol_u, f"Uniform-limit mismatch on {s_name}: {rel_u}"

    # Uniform-limit equivalence for `if0_sdf_stretched_two_level_craft_geom` vs `if0_sdf_two_level_craft_geom`
    orig_u = (-0.5 * nx * dx_u, -0.5 * ny * dx_u, -(nz // 2) * dx_u)
    k_if0c_uni = os.path.join(work_dir, "uni_if0_sdf_two_level_craft_geom")
    compile_kernel(
        lam_bin, IF_CORPUS, "if0_sdf_two_level_craft_geom", k_if0c_uni,
        dims=f"N={n_cells},P={fp_p},S={fs_p},C={fc_p}", build_sim=False, build_metal=False,
    )
    ip_cu, op_cu = os.path.join(k_if0c_uni, "in.bin"), os.path.join(k_if0c_uni, "out.bin")
    with open(ip_cu, "wb") as f:
        if_u_plain.ravel().tofile(f)
        fh_par["pool_f32"].tofile(f)
        fh_par["slots"].astype(np.float32).tofile(f)
        fh_par["coarse_f32"].tofile(f)
        np.array(pack_two_level_dims_f32(fh_par), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(fh_par), dtype=np.float32).tofile(f)
        pose_par_f32.tofile(f)
        foils_par_f32.tofile(f)
        np.array([*dims, *orig_u, dx_u, 0.65 * dx_u], dtype=np.float32).tofile(f)
    _run([os.path.join(k_if0c_uni, "bench_c"), ip_cu, op_cu, "1"], "uni_if0_craft")
    ip_cs, op_cs = os.path.join(kdir_if0c, "in_u.bin"), os.path.join(kdir_if0c, "out_u.bin")
    with open(ip_cs, "wb") as f:
        if_u_s.ravel().tofile(f)
        pos_u.astype(np.float32).ravel().tofile(f)
        fh_par["pool_f32"].tofile(f)
        fh_par["slots"].astype(np.float32).tofile(f)
        fh_par["coarse_f32"].tofile(f)
        np.array(pack_two_level_dims_f32(fh_par), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(fh_par), dtype=np.float32).tofile(f)
        pose_par_f32.tofile(f)
        foils_par_f32.tofile(f)
        np.array([*dims, 0.65], dtype=np.float32).tofile(f)
    _run([os.path.join(kdir_if0c, "bench_c"), ip_cs, op_cs, "1"], "str_if0_craft_u")
    cu_arr = np.fromfile(op_cu, dtype=np.float32).reshape((nx, ny, nz, 15))
    cs_arr = np.fromfile(op_cs, dtype=np.float32).reshape((nx, ny, nz, 18))[..., :15]
    rel_if0c_u = float(np.max(np.abs(cu_arr - cs_arr)) / max(float(np.max(np.abs(cu_arr))), 1.0))
    print(f"  [PASS] Uniform-limit {'if0_sdf_stretched_two_level_craft_geom':32s} | max_rel={rel_if0c_u:.3e}")
    assert rel_if0c_u < 1e-6, f"Uniform-limit mismatch on if0_sdf_stretched_two_level_craft_geom: {rel_if0c_u}"

    r_sph_u = (np.sqrt(pos_u[..., 0] ** 2 + pos_u[..., 1] ** 2 + (pos_u[..., 2] + 0.02) ** 2) - 0.075).astype(np.float32)
    sig_sph_u = np.clip(0.5 - r_sph_u / (2.0 * 0.85 * dx_u), 0.0, 1.0)
    sk_u_s = np.zeros((nx, ny, nz, SK_SCELL_FLOATS), dtype=np.float32)
    sk_u_s[..., 0] = if_u_s[..., 0]
    sk_u_s[..., 1] = if_u_s[..., 1]
    sk_u_s[..., 2] = np.where(if_u_s[..., 3] < -1.5, -2.0, np.where(if_u_s[..., 3] < -0.5, -1.25, if_u_s[..., 3]))
    sk_u_s[..., 3] = r_sph_u
    sk_u_s[..., 4] = np.where(sk_u_s[..., 2] > -1.125, sig_sph_u * sig_sph_u * (3.0 - 2.0 * sig_sph_u), 0.0)
    sk_u_s[..., 5:8] = pos_u
    sk_u_s[..., 8:11] = np.where((r_sph_u > -0.45 * dx_u)[..., None], if_u_s[..., 6:9], 0.0)
    sk_u_s[..., 11] = if_u_s[..., 9]
    sk_u_s[..., 14] = np.where((r_sph_u > 0.0) & (np.roll(r_sph_u, -1, axis=0) > 0.0), 1.0, 0.0)
    sk_u_s[..., 15] = np.where((r_sph_u > 0.0) & (np.roll(r_sph_u, -1, axis=1) > 0.0), 1.0, 0.0)
    sk_u_s[..., 16] = np.where((r_sph_u > 0.0) & (np.roll(r_sph_u, -1, axis=2) > 0.0), 1.0, 0.0)
    sk_u_s[..., 17:20] = dxyz_u
    sk_u_plain = sk_u_s[..., :17].copy()
    sk_kw_u = np.where(((sk_u_s[..., 2] > -1.125) & (r_sph_u > -0.45 * dx_u))[..., None], sk_kw, 0.0).astype(np.float32)
    sk_cfg_u = list(sk_cfg31)
    sk_cfg_u[1] = dx_u
    sk_cfg_u[2] = 1.5
    sk_cfg_u[17] = 0.85 * dx_u
    sk_tail_u = _pack_sk_tail(dims, sk_cfg_u, with_sea=True)
    for u_name, s_name, has_kw_u, tol_u in [
        ("sk2_mom_sst_predict", "sk2_stretched_mom_sst_predict", True, 1e-5),
        ("sk1_plic_advect", "sk1_stretched_plic_advect", False, 1e-5),
    ]:
        k_uni = os.path.join(work_dir, f"uni_{u_name}")
        compile_kernel(lam_bin, SK_CORPUS, u_name, k_uni, dims=f"N={n_cells}", build_sim=False, build_metal=False)
        ip_u, op_u = os.path.join(k_uni, "in.bin"), os.path.join(k_uni, "out.bin")
        with open(ip_u, "wb") as f:
            sk_u_plain.ravel().tofile(f)
            if has_kw_u:
                sk_kw_u.ravel().tofile(f)
            sk_tail_u.tofile(f)
        _run([os.path.join(k_uni, "bench_c"), ip_u, op_u, "1"], f"uni_{u_name}")
        k_str = os.path.join(work_dir, f"par_{s_name}")
        ip_s, op_s = os.path.join(k_str, "in_u.bin"), os.path.join(k_str, "out_u.bin")
        with open(ip_s, "wb") as f:
            sk_u_s.ravel().tofile(f)
            if has_kw_u:
                sk_kw_u.ravel().tofile(f)
            sk_tail_u.tofile(f)
        _run([os.path.join(k_str, "bench_c"), ip_s, op_s, "1"], f"str_{s_name}_u")
        raw_u = np.fromfile(op_u, dtype=np.float32)
        raw_s = np.fromfile(op_s, dtype=np.float32)
        v_u = raw_u[: n_cells * 17].reshape((nx, ny, nz, 17))
        v_s = raw_s[: n_cells * 20].reshape((nx, ny, nz, 20))[..., :17]
        rel_u = float(np.max(np.abs(v_u - v_s)) / max(float(np.max(np.abs(v_u))), 1.0))
        if has_kw_u:
            kw_u = raw_u[n_cells * 17 :]
            kw_s = raw_s[n_cells * 20 :]
            rel_u = max(rel_u, float(np.max(np.abs(kw_u - kw_s)) / max(float(np.max(np.abs(kw_u))), 1.0)))
        print(f"  [PASS] Uniform-limit {s_name:32s} | max_rel={rel_u:.3e}")
        assert rel_u < tol_u, f"Uniform-limit mismatch on {s_name}: {rel_u}"


# =============================================================================
# SUITE 2: STILL-WATER HYDROSTATIC EQUILIBRIUM & MASS CONSERVATION ON STRETCHED GRIDS
# =============================================================================

def run_suite_hydrostatic(lam_bin: str, work_dir: str, use_metal: bool) -> None:
    print("\n=== Suite 2: Stretched-Grid Still-Water Hydrostatic Equilibrium & Mass Conservation ===")
    dims = (48, 28, 32)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    cx, wx, _ = make_stretched_axis(nx, -0.6, 0.6, 0.04, lo_target=-1.5, hi_target=1.5, max_ratio=1.15)
    cy, wy, _ = make_stretched_axis(ny, -0.18, 0.18, 0.020, lo_target=-0.7, hi_target=0.7, max_ratio=1.15, snap_face=0.0)
    cz, wz, _ = make_stretched_axis(nz, -0.105, 0.090, 0.015, lo_target=-0.8, hi_target=0.4, max_ratio=1.15, snap_face=0.0)
    pos, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)

    # Bake analytical submerged/surface-piercing ellipsoid or reuse DTMB Series 62 brick (exact volume 0.006 m^3!)
    bpath = os.path.join(BRICKS_DIR, "dtmb_series62_4667")
    bk_raw = read_two_level_brick_laminate(bpath)
    Lp = 1.023
    lcg_s = 0.528
    # `dtmb_series62_4667` brick already has static waterline at z = 0 (keel at -0.04495 m).
    bk = _shifted_brick(bk_raw, -lcg_s, 0.0, 0.0)
    exact_buoy = 6.0 * G  # 58.84 N (6.0 kg displacement at static waterline)

    # 2a. `lam_interfoam` stretched hydrostatic equilibrium (100 steps, closed stretched tank)
    dt = 0.003
    dx_ref = 0.035
    if_cfg = (dt, dx_ref, 0.0, 1.0, 0.78, 0.42)
    base_if = _build_stretched_if_base(dims, pos, dxyz, z_wl=0.0, u_inf=0.0, rigid_top=False, sponge_cells=0)
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])
    gdir = os.path.join(work_dir, "hyd_if0")
    ddir = os.path.join(work_dir, "hyd_if6")
    pdir = os.path.join(work_dir, "hyd_if_pipe")
    compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_geom", gdir, dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False, build_metal=use_metal)
    compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces", ddir, dims=f"N={n_cells}", build_sim=False, build_metal=use_metal)
    sched_if = "if2_sdf_stretched_mom_sa_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vof_vel_step:1"
    if_c, if_m = compile_pipeline(lam_bin, IF_CORPUS, sched_if, n_cells, pdir, build_metal=use_metal)
    if_bin = if_m if use_metal else if_c
    g_bin = os.path.join(gdir, "bench_metal" if use_metal else "bench_c")
    d_bin = os.path.join(ddir, "bench_metal" if use_metal else "bench_c")

    pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)
    in_g = os.path.join(gdir, "in.bin")
    out_g = os.path.join(gdir, "out.bin")
    with open(in_g, "wb") as f:
        base_if.ravel().tofile(f)
        pos.ravel().tofile(f)
        bk["pool_f32"].tofile(f)
        bk["slots"].astype(np.float32).tofile(f)
        bk["coarse_f32"].tofile(f)
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_pose_f32(*pose), dtype=np.float32).tofile(f)
        np.array([nx, ny, nz, 0.65], dtype=np.float32).tofile(f)
    _run([g_bin, in_g, out_g, "1"], "hyd_if0")
    st0 = _apply_if_solid_vel(np.fromfile(out_g, dtype=np.float32).reshape((nx, ny, nz, IF_SCELL_FLOATS)))
    d0 = _run_if6_stretched(d_bin, st0, dims, if_cfg, work_dir, "hyd_if0")

    ip_p = os.path.join(pdir, "in.bin")
    op_p = os.path.join(pdir, "out.bin")
    with open(ip_p, "wb") as f:
        st0.ravel().tofile(f)
        _pack_if_tail(dims, if_cfg).tofile(f)
    _run([if_bin, ip_p, op_p, "100"], "hyd_if_100")
    st1 = np.fromfile(op_p, dtype=np.float32).reshape((nx, ny, nz, IF_SCELL_FLOATS))
    d1 = _run_if6_stretched(d_bin, st1, dims, if_cfg, work_dir, "hyd_if100")
    u_max_if = float(np.max(np.abs(st1[..., 6:9])))
    dvol_if = (d1["water_vol"] - d0["water_vol"]) / max(d0["water_vol"], 1e-12) * 100.0
    buoy_err_if = (d1["fz"] - exact_buoy) / exact_buoy * 100.0
    print(
        f"  [IF Stretched Rest 100 steps] |Fx|={abs(d1['fx']):.3e} N (<1e-3), Fz={d1['fz']:.2f} N vs {exact_buoy:.2f} N "
        f"({buoy_err_if:+.2f}%), dVol={dvol_if:+.4f}% (<=0.2%), |u|_max={u_max_if:.3e} m/s"
    )
    assert abs(d1["fx"]) < 1e-3, f"IF stretched hydrostatic |Fx|={abs(d1['fx']):.3e} >= 1e-3 N"
    assert abs(buoy_err_if) <= 1.0, f"IF stretched buoyancy err {buoy_err_if:+.2f}% > 1%"
    assert abs(dvol_if) <= 0.2, f"IF stretched mass drift {dvol_if:+.4f}% > 0.2%"

    # 2b. `lam_interfoam` stretched 3D sloshing wave mass conservation (100 steps, active free-surface flow!)
    base_sl = base_if.copy()
    eta_sl = 0.04 * np.cos(math.pi * (pos[..., 0] - cx[0]) / (cx[-1] - cx[0]))
    fl_sl = base_sl[..., 3] > -0.5
    base_sl[..., 0] = np.where(fl_sl, np.clip(0.5 + (eta_sl - pos[..., 2]) / np.maximum(dxyz[..., 2], 1e-6), 0.0, 1.0), 0.0)
    vol0_sl = float(np.sum(base_sl[..., 0][fl_sl] * np.prod(dxyz[fl_sl], axis=-1), dtype=np.float64))
    with open(ip_p, "wb") as f:
        base_sl.ravel().tofile(f)
        _pack_if_tail(dims, if_cfg).tofile(f)
    _run([if_bin, ip_p, op_p, "100"], "slosh_if_100")
    st_sl1 = np.fromfile(op_p, dtype=np.float32).reshape((nx, ny, nz, IF_SCELL_FLOATS))
    vol1_sl = float(np.sum(st_sl1[..., 0][fl_sl] * np.prod(dxyz[fl_sl], axis=-1), dtype=np.float64))
    dvol_sl = (vol1_sl - vol0_sl) / max(vol0_sl, 1e-12) * 100.0
    print(f"  [IF Stretched Slosh 100 steps] dVol={dvol_sl:+.5f}% (<=0.2%), |u|_max={float(np.max(np.abs(st_sl1[..., 6:9]))):.3f} m/s")
    assert abs(dvol_sl) <= 0.2, f"IF stretched slosh mass drift {dvol_sl:+.4f}% > 0.2%"

    # 2b2. `lam_interfoam` stretched SST + consistent MYC-PLIC rest & sloshing (100 steps each)
    pdir_sst = os.path.join(work_dir, "hyd_if_pipe_sst_plic")
    sched_if_sst = (
        "if1_sdf_stretched_plic_advect:1,if2_sdf_stretched_mom_sst_visc:1,"
        "if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vel_correct:1"
    )
    ifs_c, ifs_m = compile_pipeline(lam_bin, IF_CORPUS, sched_if_sst, n_cells, pdir_sst, build_metal=use_metal)
    ifs_bin = ifs_m if use_metal else ifs_c
    ip_s = os.path.join(pdir_sst, "in.bin")
    op_s = os.path.join(pdir_sst, "out.bin")
    with open(ip_s, "wb") as f:
        st0.ravel().tofile(f)
        _pack_if_tail(dims, if_cfg).tofile(f)
    _run([ifs_bin, ip_s, op_s, "100"], "hyd_if_sst_plic_100")
    st1_sst = np.fromfile(op_s, dtype=np.float32).reshape((nx, ny, nz, IF_SCELL_FLOATS))
    d1_sst = _run_if6_stretched(d_bin, st1_sst, dims, if_cfg, work_dir, "hyd_if100_sst_plic")
    dvol_ifs = (d1_sst["water_vol"] - d0["water_vol"]) / max(d0["water_vol"], 1e-12) * 100.0
    buoy_err_ifs = (d1_sst["fz"] - exact_buoy) / exact_buoy * 100.0
    print(
        f"  [IF Stretched SST+PLIC Rest 100] |Fx|={abs(d1_sst['fx']):.3e} N (<1e-3), Fz={d1_sst['fz']:.2f} N "
        f"({buoy_err_ifs:+.2f}%), dVol={dvol_ifs:+.4f}% (<=0.2%), |u|_max={float(np.max(np.abs(st1_sst[..., 6:9]))):.3e} m/s"
    )
    assert abs(d1_sst["fx"]) < 1e-3, f"IF stretched SST+PLIC |Fx|={abs(d1_sst['fx']):.3e} >= 1e-3 N"
    assert abs(buoy_err_ifs) <= 1.0, f"IF stretched SST+PLIC buoyancy err {buoy_err_ifs:+.2f}% > 1%"
    assert abs(dvol_ifs) <= 0.2, f"IF stretched SST+PLIC mass drift {dvol_ifs:+.4f}% > 0.2%"

    with open(ip_s, "wb") as f:
        base_sl.ravel().tofile(f)
        _pack_if_tail(dims, if_cfg).tofile(f)
    _run([ifs_bin, ip_s, op_s, "100"], "slosh_if_sst_plic_100")
    st_sl_sst = np.fromfile(op_s, dtype=np.float32).reshape((nx, ny, nz, IF_SCELL_FLOATS))
    vol1_sl_sst = float(np.sum(st_sl_sst[..., 0][fl_sl] * np.prod(dxyz[fl_sl], axis=-1), dtype=np.float64))
    dvol_sl_sst = (vol1_sl_sst - vol0_sl) / max(vol0_sl, 1e-12) * 100.0
    print(f"  [IF Stretched SST+PLIC Slosh 100] dVol={dvol_sl_sst:+.5f}% (<=0.2%), |u|_max={float(np.max(np.abs(st_sl_sst[..., 6:9]))):.3f} m/s")
    assert abs(dvol_sl_sst) <= 0.2, f"IF stretched SST+PLIC slosh mass drift {dvol_sl_sst:+.4f}% > 0.2%"

    # 2c. `lam_seakeeping` stretched hydrostatic equilibrium (100 steps)
    sk_cfg31 = [
        dt, dx_ref, 0.0, 1.0, 0.78, 0.42,
        0.0, 1.0, 0.0, 1.0, 0.0, float(-cz[0] + 0.5 * wz[0]),
        Lp, 0.24, 0.045, 0.09, 0.0, 0.65 * dx_ref,
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    sk_bc = np.zeros(dims, dtype=np.float32)
    sk_bc[0, :, :] = -1.25
    sk_bc[-1, :, :] = -1.25
    sk_bc[:, 0, :] = -1.25
    sk_bc[:, -1, :] = -1.25
    sk_bc[:, :, 0] = -1.25
    sk_bc[:, :, -1] = -2.00
    sk_fl = sk_bc > -1.125
    sk_base = np.zeros((nx, ny, nz, SK_SCELL_FLOATS), dtype=np.float32)
    sk_base[..., 0] = np.where(sk_fl, np.clip(0.5 - pos[..., 2] / np.maximum(dxyz[..., 2], 1e-6), 0.0, 1.0), 0.0)
    sk_base[..., 1] = np.where(sk_fl, 1e-5, 0.0)
    sk_base[..., 2] = sk_bc
    sk_base[..., 3] = 1.0
    sk_base[..., 5:8] = pos
    sk_base[..., 14:17] = 1.0
    sk_base[..., 17:20] = dxyz

    sk0_dir = os.path.join(work_dir, "hyd_sk0")
    sk6_dir = os.path.join(work_dir, "hyd_sk6")
    skp_dir = os.path.join(work_dir, "hyd_sk_pipe")
    compile_kernel(lam_bin, SK_CORPUS, "sk0_sdf_stretched_two_level_hull", sk0_dir, dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False, build_metal=use_metal)
    compile_kernel(lam_bin, SK_CORPUS, "sk6_stretched_forces_moments", sk6_dir, dims=f"N={n_cells}", build_sim=False, build_metal=use_metal)
    sched_sk = "sk2_stretched_mom_sa_predict:1,sk3_stretched_prgh_rhs_init:1,sk4_stretched_prgh_mg:1,sk5_stretched_vof_vel_step:1"
    sk_c, sk_m = compile_pipeline(lam_bin, SK_CORPUS, sched_sk, n_cells, skp_dir, build_metal=use_metal)
    sk_bin = sk_m if use_metal else sk_c
    sk0_bin = os.path.join(sk0_dir, "bench_metal" if use_metal else "bench_c")
    sk6_bin = os.path.join(sk6_dir, "bench_metal" if use_metal else "bench_c")

    sk0_in, sk0_out = os.path.join(sk0_dir, "in.bin"), os.path.join(sk0_dir, "out.bin")
    with open(sk0_in, "wb") as f:
        sk_base.ravel().tofile(f)
        bk["pool_f32"].tofile(f)
        bk["slots"].astype(np.float32).tofile(f)
        bk["coarse_f32"].tofile(f)
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
        np.array([0.0], dtype=np.float32).tofile(f)
        np.array([float(x) for x in sk_cfg31], dtype=np.float32).tofile(f)
    _run([sk0_bin, sk0_in, sk0_out, "1"], "hyd_sk0")
    sk_st0 = np.fromfile(sk0_out, dtype=np.float32).reshape((nx, ny, nz, SK_SCELL_FLOATS))

    sk6_in, sk6_out = os.path.join(sk6_dir, "in.bin"), os.path.join(sk6_dir, "out.bin")
    with open(sk6_in, "wb") as f:
        sk_st0.ravel().tofile(f)
        _pack_sk_tail(dims, sk_cfg31, with_sea=False).tofile(f)
    _run([sk6_bin, sk6_in, sk6_out, "1"], "hyd_sk6_0")
    fm0 = np.fromfile(sk6_out, dtype=np.float32)

    skp_in, skp_out = os.path.join(skp_dir, "in.bin"), os.path.join(skp_dir, "out.bin")
    with open(skp_in, "wb") as f:
        sk_st0.ravel().tofile(f)
        _pack_sk_tail(dims, sk_cfg31, with_sea=True).tofile(f)
    _run([sk_bin, skp_in, skp_out, "100"], "hyd_sk_100")
    sk_st1 = np.fromfile(skp_out, dtype=np.float32).reshape((nx, ny, nz, SK_SCELL_FLOATS))
    with open(sk6_in, "wb") as f:
        sk_st1.ravel().tofile(f)
        _pack_sk_tail(dims, sk_cfg31, with_sea=False).tofile(f)
    _run([sk6_bin, sk6_in, sk6_out, "1"], "hyd_sk6_100")
    fm1 = np.fromfile(sk6_out, dtype=np.float32)
    fx_sk, fz_sk = float(fm1[2]), float(fm1[4])
    dvol_sk = (float(fm1[0]) - float(fm0[0])) / max(float(fm0[0]), 1e-12) * 100.0
    buoy_err_sk = (fz_sk - exact_buoy) / exact_buoy * 100.0
    u_max_sk = float(np.max(np.abs(sk_st1[..., 8:11])))
    print(
        f"  [SK Stretched Rest 100 steps] |Fx|={abs(fx_sk):.3e} N (<1e-3), Fz={fz_sk:.2f} N vs {exact_buoy:.2f} N "
        f"({buoy_err_sk:+.2f}%), dVol={dvol_sk:+.4f}% (<=0.2%), |u|_max={u_max_sk:.3e} m/s"
    )
    assert abs(fx_sk) < 1e-3, f"SK stretched hydrostatic |Fx|={abs(fx_sk):.3e} >= 1e-3 N"
    assert abs(buoy_err_sk) <= 1.0, f"SK stretched buoyancy err {buoy_err_sk:+.2f}% > 1%"
    assert abs(dvol_sk) <= 0.2, f"SK stretched mass drift {dvol_sk:+.4f}% > 0.2%"

    # 2d. `lam_seakeeping` stretched SST + consistent MYC-PLIC hydrostatic equilibrium (100 steps)
    skp_sst_dir = os.path.join(work_dir, "hyd_sk_pipe_sst_plic")
    sched_sk_sst = (
        "sk1_stretched_plic_advect:1,sk2_stretched_mom_sst_visc:1,"
        "sk3_stretched_prgh_rhs_init:1,sk4_stretched_prgh_mg:1,sk5_stretched_vel_correct:1"
    )
    sks_c, sks_m = compile_pipeline(lam_bin, SK_CORPUS, sched_sk_sst, n_cells, skp_sst_dir, build_metal=use_metal)
    sks_bin = sks_m if use_metal else sks_c
    sks_in, sks_out = os.path.join(skp_sst_dir, "in.bin"), os.path.join(skp_sst_dir, "out.bin")
    with open(sks_in, "wb") as f:
        sk_st0.ravel().tofile(f)
        _pack_sk_tail(dims, sk_cfg31, with_sea=True).tofile(f)
    _run([sks_bin, sks_in, sks_out, "100"], "hyd_sk_sst_plic_100")
    sk_st1_sst = np.fromfile(sks_out, dtype=np.float32).reshape((nx, ny, nz, SK_SCELL_FLOATS))
    with open(sk6_in, "wb") as f:
        sk_st1_sst.ravel().tofile(f)
        _pack_sk_tail(dims, sk_cfg31, with_sea=False).tofile(f)
    _run([sk6_bin, sk6_in, sk6_out, "1"], "hyd_sk6_sst_plic_100")
    fm1_sst = np.fromfile(sk6_out, dtype=np.float32)
    fx_sks, fz_sks = float(fm1_sst[2]), float(fm1_sst[4])
    dvol_sks = (float(fm1_sst[0]) - float(fm0[0])) / max(float(fm0[0]), 1e-12) * 100.0
    buoy_err_sks = (fz_sks - exact_buoy) / exact_buoy * 100.0
    print(
        f"  [SK Stretched SST+PLIC Rest 100] |Fx|={abs(fx_sks):.3e} N (<1e-3), Fz={fz_sks:.2f} N "
        f"({buoy_err_sks:+.2f}%), dVol={dvol_sks:+.4f}% (<=0.2%), |u|_max={float(np.max(np.abs(sk_st1_sst[..., 8:11]))):.3e} m/s"
    )
    assert abs(fx_sks) < 1e-3, f"SK stretched SST+PLIC |Fx|={abs(fx_sks):.3e} >= 1e-3 N"
    assert abs(buoy_err_sks) <= 1.0, f"SK stretched SST+PLIC buoyancy err {buoy_err_sks:+.2f}% > 1%"
    assert abs(dvol_sks) <= 0.2, f"SK stretched SST+PLIC mass drift {dvol_sks:+.4f}% > 0.2%"


# =============================================================================
# SUITE 3: DARPA SUBOFF AFF-1 SINGLE-PHASE DRAG ON STRETCHED GRID (SAME CELL COUNT)
# =============================================================================

def run_suite_suboff(lam_bin: str, work_dir: str, use_metal: bool) -> dict:
    print("\n=== Suite 3: DARPA SUBOFF AFF-1 Single-Phase Drag on Stretched Grid (92x50x50 = 230,000 cells) ===")
    sub = load_lit("darpa_suboff.json")
    L = sub["bare_hull_particulars"]["L_total_m"]
    S_ref = sub["bare_hull_particulars"]["wetted_surface_m2"]
    V_ref = sub["bare_hull_particulars"]["volume_m3"]
    efd_pts = sub["table14_dtmb_tow_tank_resistance"]["AFF1_bare_hull"]["points"]

    bk = bake_suboff_brick(h=0.012)
    # 92 x 50 x 50 = 230,000 cells (< uniform baseline 144 x 40 x 40 = 230,400 cells!):
    #   - x: dual-focus bow [-0.04, 1.02] & stern [3.24, L+0.04] (~48-50 mm), relaxed parallel midbody
    #        and far-field [-1.52, 5.94] at ratio <= 1.15, with 5-cell sponges strictly clear of bow/stern.
    #   - y,z: 20 uniform cells at 27.5 mm strictly enclosing R = 0.254 m + boundary layer ([-0.275, +0.275]),
    #          stretching smoothly at ratio <= 1.15 to [-1.67, +1.67] m (blockage = 1.60% vs uniform 4.19%).
    cx, wx, _ = make_dual_focus_axis(-0.04, 1.02, 22, 3.24, L + 0.04, 23, 23, 12, 12, max_ratio=1.15)
    ny = nz = 50
    nx = len(wx)
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    cy, wy, _ = make_stretched_axis(ny, -0.275, 0.275, 0.0275, lo_target=-2.5, hi_target=2.5, max_ratio=1.15, snap_face=0.0)
    cz, wz = cy.copy(), wy.copy()
    pos, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)
    dx_ref = float(np.cbrt(wx.min() * wy.min() * wz.min()))
    sp_n = 5
    dom_y = cy[-1] - cy[0] + wy[0]
    blk_pct = (math.pi * 0.254 ** 2) / (dom_y * dom_y) * 100.0
    print(
        f"  Stretched grid {dims} ({n_cells:,} cells): "
        f"x=[{cx[0]:.2f},{cx[-1]:.2f}] dx=[{wx.min()*1e3:.1f},{wx.max()*1e3:.1f}]mm | "
        f"y,z=[{cy[0]:.2f},{cy[-1]:.2f}] dy,dz=[{wy.min()*1e3:.1f},{wy.max()*1e3:.1f}]mm (D/dy_min={0.508/wy.min():.1f}, blk={blk_pct:.2f}%)"
    )

    sdir = os.path.join(work_dir, "suboff_stretched")
    gdir = os.path.join(sdir, "if0")
    ddir = os.path.join(sdir, "if6")
    pdir_sa = os.path.join(sdir, "pipe_sa")
    pdir_les = os.path.join(sdir, "pipe_les")
    pdir_sst = os.path.join(sdir, "pipe_sst")
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])
    compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_geom", gdir, dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False, build_metal=use_metal)
    compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces", ddir, dims=f"N={n_cells}", build_sim=False, build_metal=use_metal)
    sched_sa = "if2_sdf_stretched_mom_sa_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vel_correct:1"
    sched_les = "if2_sdf_stretched_mom_les_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vel_correct:1"
    sched_sst = "if2_sdf_stretched_mom_sst_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vel_correct:1"
    sa_c, sa_m = compile_pipeline(lam_bin, IF_CORPUS, sched_sa, n_cells, pdir_sa, build_metal=use_metal)
    les_c, les_m = compile_pipeline(lam_bin, IF_CORPUS, sched_les, n_cells, pdir_les, build_metal=use_metal)
    sst_c, sst_m = compile_pipeline(lam_bin, IF_CORPUS, sched_sst, n_cells, pdir_sst, build_metal=use_metal)
    g_bin = os.path.join(gdir, "bench_metal" if use_metal else "bench_c")
    d_bin = os.path.join(ddir, "bench_metal" if use_metal else "bench_c")
    sa_bin = sa_m if use_metal else sa_c
    les_bin = les_m if use_metal else les_c
    sst_bin = sst_m if use_metal else sst_c

    pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)
    in_g, out_g = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")

    # Rest buoyancy check
    base0 = _build_stretched_if_base(dims, pos, dxyz, z_wl=100.0, u_inf=0.0, rigid_top=True, sponge_cells=sp_n)
    with open(in_g, "wb") as f:
        base0.ravel().tofile(f)
        pos.ravel().tofile(f)
        bk["pool_f32"].tofile(f)
        bk["slots"].astype(np.float32).tofile(f)
        bk["coarse_f32"].tofile(f)
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_pose_f32(*pose), dtype=np.float32).tofile(f)
        np.array([nx, ny, nz, 0.65], dtype=np.float32).tofile(f)
    _run([g_bin, in_g, out_g, "1"], "suboff_if0_rest")
    st_rest = _apply_if_solid_vel(np.fromfile(out_g, dtype=np.float32).reshape((nx, ny, nz, IF_SCELL_FLOATS)))
    d_rest = _run_if6_stretched(d_bin, st_rest, dims, (0.002, dx_ref, 0.0, 0.0, 0.78, 0.58), sdir, "rest")
    exact_buoy = 1000.0 * 9.81 * V_ref
    print(f"  Rest check: Buoy={d_rest['fz']:.1f} N vs exact {exact_buoy:.1f} N ({(d_rest['fz']-exact_buoy)/exact_buoy:+.2%}), Fx_rest={d_rest['fx']:+.3e} N")

    selected = [efd_pts[0], efd_pts[2], efd_pts[-1]]  # 5.92, 11.85, 17.99 kt
    rows = []
    for pt in selected:
        U = pt["U_m_s"]
        r_efd = pt["R_N"]
        dt = 0.30 * float(min(wx.min(), wy.min())) / U
        cfg = (dt, dx_ref, U, 0.0, 0.78, 0.58)
        base_u = _build_stretched_if_base(dims, pos, dxyz, z_wl=100.0, u_inf=U, rigid_top=True, sponge_cells=sp_n)
        with open(in_g, "wb") as f:
            base_u.ravel().tofile(f)
            pos.ravel().tofile(f)
            bk["pool_f32"].tofile(f)
            bk["slots"].astype(np.float32).tofile(f)
            bk["coarse_f32"].tofile(f)
            np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
            np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
            np.array(pack_pose_f32(*pose), dtype=np.float32).tofile(f)
            np.array([nx, ny, nz, 0.65], dtype=np.float32).tofile(f)
        _run([g_bin, in_g, out_g, "1"], f"suboff_if0_{U:.2f}")
        st0 = _apply_if_solid_vel(np.fromfile(out_g, dtype=np.float32).reshape((nx, ny, nz, IF_SCELL_FLOATS)))

        res = {"speed_kn": pt["speed_kn"], "U_m_s": U, "R_efd_N": r_efd}
        for tag, pbin, pdir, has_aux in [
            ("SA", sa_bin, pdir_sa, False),
            ("LES", les_bin, pdir_les, False),
            ("SST", sst_bin, pdir_sst, True),
        ]:
            ip, op = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
            aux_p = os.path.join(pdir, "aux.bin")
            with open(ip, "wb") as f:
                st0.ravel().tofile(f)
                _pack_if_tail(dims, cfg).tofile(f)
            n_steps = 600  # ~2.0 hull lengths flow-through
            cmd0 = [pbin, ip, op, str(n_steps)] + (["--aux-out", aux_p] if has_aux else [])
            out_txt = _run(cmd0, f"suboff_{tag}_{U:.2f}")
            met = parse_pipe_metrics(out_txt)
            cur_in, cur_out = os.path.join(pdir, "cur.bin"), os.path.join(pdir, "cur_out.bin")
            st_cur = np.fromfile(op, dtype=np.float32)
            fxs = []
            for s_i in range(4):
                with open(cur_in, "wb") as f:
                    st_cur.tofile(f)
                    _pack_if_tail(dims, cfg).tofile(f)
                cmd_s = [pbin, cur_in, cur_out, "15"] + (["--aux-in", aux_p, "--aux-out", aux_p] if has_aux else [])
                _run(cmd_s, f"suboff_{tag}_avg_{s_i}")
                st_cur = np.fromfile(cur_out, dtype=np.float32)
                d_s = _run_if6_stretched(d_bin, st_cur, dims, cfg, sdir, f"{tag}_{s_i}")
                fxs.append(d_s["fx"])
            fx_mean = float(np.mean(fxs))
            rel = (fx_mean - r_efd) / r_efd
            res[f"R_{tag}_N"] = fx_mean
            res[f"rel_{tag}"] = rel
            res[f"mcups_{tag}"] = met["mcups"]
        print(
            f"  V={pt['speed_kn']:5.2f} kt (U={U:.2f} m/s, EFD={r_efd:6.1f} N): "
            f"SA={res['R_SA_N']:6.1f} N ({res['rel_SA']:+.1%}, {res['mcups_SA']:.0f} MCUPS) | "
            f"LES={res['R_LES_N']:6.1f} N ({res['rel_LES']:+.1%}, {res['mcups_LES']:.0f} MCUPS) | "
            f"SST={res['R_SST_N']:6.1f} N ({res['rel_SST']:+.1%}, {res['mcups_SST']:.0f} MCUPS)"
        )
        assert abs(res["rel_SA"]) <= 0.15, f"SUBOFF SA drag error {res['rel_SA']:+.1%} exceeds +-15% at {pt['speed_kn']} kt"
        assert abs(res["rel_LES"]) <= 0.15, f"SUBOFF LES drag error {res['rel_LES']:+.1%} exceeds +-15% at {pt['speed_kn']} kt"
        assert abs(res["rel_SST"]) <= 0.15, f"SUBOFF SST drag error {res['rel_SST']:+.1%} exceeds +-15% at {pt['speed_kn']} kt"
        rows.append(res)
    return {"rest_buoy_N": d_rest["fz"], "rest_fx_N": d_rest["fx"], "speeds": rows}


# =============================================================================
# SUITE 4: DTMB SERIES 62 MODEL 4667-1 DEEP WATER (Fnh < 0.5) AT SAME CELL COUNT
# =============================================================================

def _compile_stretched_sk0_module(lam_bin: str, n_cells: int, kdir: str) -> dict:
    """Compile `sk0_sdf_stretched_two_level_hull` into a Metal module object for 2-DOF FSI."""
    os.makedirs(kdir, exist_ok=True)
    subprocess.run(
        [
            lam_bin, "compile",
            "-corpus", SK_CORPUS,
            "-entry", "sk0_sdf_stretched_two_level_hull",
            "-dims", f"N={n_cells},P=1024,S=64,C=420",
            "-out", kdir,
        ],
        check=True,
    )
    m_abi, m_driver = parse_metal_abi(kdir)
    c_abi = parse_c_abi(kdir)
    # Inputs: [0] grid, [1] pool, [2] slots, [3] coarse, [4] brickDims, [5] brickGeom, [6] demiOff, [7] cfg
    meta_leaves = sum(count_leaves(p.c_type, c_abi.structs) for p in c_abi.inputs[4:7])
    patched = _patch_metal_driver_for_batching(m_driver, m_abi.fn_name)
    n_psos = max(1, len(m_abi.pso_names))
    m_mod = [
        patched,
        *emit_embedded_msl_source(m_abi.metal_path, var_prefix="_lam_msl_sk0s"),
        f"static id<MTLComputePipelineState> _sk0s_psos[{n_psos}];",
        "static int32_t _sk0s_P = 0, _sk0s_S = 0, _sk0s_C = 0;",
        "static id<MTLBuffer> _sk0s_pool = nil;",
        "static id<MTLBuffer> _sk0s_slots = nil;",
        "static id<MTLBuffer> _sk0s_coarse = nil;",
        f"static {m_abi.inputs[4].c_type} _sk0s_bdims;",
        f"static {m_abi.inputs[5].c_type} _sk0s_bgeom;",
        f"static {m_abi.inputs[6].c_type} _sk0s_demi;",
        "",
        "void lam_mod_sk0s_m_init(id<MTLDevice> dev) {",
        "    NSError* err = nil;",
        "    NSString* mslSrc = _lam_msl_sk0s_source();",
        "    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];",
        "#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000",
        "    if (@available(macOS 15.0, *)) { opts.mathMode = MTLMathModeSafe; opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; }",
        "    else { opts.fastMathEnabled = NO; }",
        "#else",
        "    opts.fastMathEnabled = NO;",
        "#endif",
        "    id<MTLLibrary> lib = [dev newLibraryWithSource:mslSrc options:opts error:&err];",
        '    if (!lib) { fprintf(stderr, "Metal lib error: %s\\n", [[err localizedDescription] UTF8String]); exit(5); }',
    ]
    for pi, sn in enumerate(m_abi.pso_names):
        m_mod.append(f'    _sk0s_psos[{pi}] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"{sn}"] error:&err];')
        m_mod.append(f"    if (!_sk0s_psos[{pi}]) exit(6);")
    m_mod.extend([
        "}",
        "void lam_mod_sk0s_m_load(id<MTLDevice> dev, const char* path) {",
        '    FILE* f = fopen(path, "rb");',
        '    if (!f) { fprintf(stderr, "cannot open hull.bin %s\\n", path); exit(11); }',
        "    int32_t hdr[3] = {0, 0, 0};",
        "    if (fread(hdr, sizeof(int32_t), 3, f) != 3) exit(12);",
        "    _sk0s_P = hdr[0]; _sk0s_S = hdr[1]; _sk0s_C = hdr[2];",
        f"    size_t body_n = (size_t)_sk0s_P + (size_t)_sk0s_S + (size_t)_sk0s_C + {meta_leaves}u;",
        "    float* raw = (float*)malloc(body_n * sizeof(float));",
        "    if (!raw || fread(raw, sizeof(float), body_n, f) != body_n) exit(13);",
        "    fclose(f);",
        "    _sk0s_pool = [dev newBufferWithLength:(size_t)(_sk0s_P > 0 ? _sk0s_P : 1) * sizeof(float) options:MTLResourceStorageModeShared];",
        "    _sk0s_slots = [dev newBufferWithLength:(size_t)(_sk0s_S > 0 ? _sk0s_S : 1) * sizeof(int32_t) options:MTLResourceStorageModeShared];",
        "    _sk0s_coarse = [dev newBufferWithLength:(size_t)(_sk0s_C > 0 ? _sk0s_C : 1) * sizeof(float) options:MTLResourceStorageModeShared];",
        "    const float* _rp = raw;",
        "    memcpy([_sk0s_pool contents], _rp, (size_t)_sk0s_P * sizeof(float)); _rp += _sk0s_P;",
        "    int32_t* sp = (int32_t*)[_sk0s_slots contents];",
        "    for (int32_t i = 0; i < _sk0s_S; i++) sp[i] = (int32_t)lroundf(*_rp++);",
        "    memcpy([_sk0s_coarse contents], _rp, (size_t)_sk0s_C * sizeof(float)); _rp += _sk0s_C;",
        "    memset(&_sk0s_bdims, 0, sizeof(_sk0s_bdims));",
        *emit_read_val(m_abi.inputs[4].c_type, "_sk0s_bdims", "_rp", m_abi.structs, "    "),
        "    memset(&_sk0s_bgeom, 0, sizeof(_sk0s_bgeom));",
        *emit_read_val(m_abi.inputs[5].c_type, "_sk0s_bgeom", "_rp", m_abi.structs, "    "),
        "    memset(&_sk0s_demi, 0, sizeof(_sk0s_demi));",
        *emit_read_val(m_abi.inputs[6].c_type, "_sk0s_demi", "_rp", m_abi.structs, "    "),
        "    free(raw);",
        "}",
        "void lam_mod_sk0s_m_encode(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLCommandBuffer>* cb, id<MTLComputeCommandEncoder>* enc, id<MTLBuffer> flt, int32_t dim_N, id<MTLBuffer> state_in, const float* tail_in, id<MTLBuffer> state_out, uint32_t* fault_out) {",
        "    const float* _tp = tail_in + 3;",
        f"    {m_abi.inputs[7].c_type} _cfg; memset(&_cfg, 0, sizeof(_cfg));",
        *emit_read_val(m_abi.inputs[7].c_type, "_cfg", "_tp", m_abi.structs, "    "),
        "    uint32_t _flt = 0u;",
        f"    {m_abi.fn_name}_metal_encode(dev, q, cb, enc, flt, _sk0s_psos, dim_N, _sk0s_P, _sk0s_S, _sk0s_C, state_in, _sk0s_pool, _sk0s_slots, _sk0s_coarse, _sk0s_bdims, _sk0s_bgeom, _sk0s_demi, _cfg, state_out, &_flt);",
        "    if (fault_out) *fault_out |= _flt;",
        "}",
    ])
    m_src = os.path.join(kdir, "mod_sk0s.m")
    m_obj = os.path.join(kdir, "mod_sk0s.o")
    with open(m_src, "w", encoding="utf-8") as f:
        f.write("\n".join(m_mod) + "\n")
    subprocess.run(
        _clang_cmd() + ["-O3", "-fobjc-arc", "-c", "-o", m_obj, m_src],
        check=True,
    )
    return {"m_obj": m_obj}


def _compile_stretched_sk_2dof_runner(lam_bin: str, work_dir: str, nx: int, ny: int, nz: int) -> str:
    n_cells = nx * ny * nz
    rdir = os.path.join(work_dir, f"sk_stretched_2dof_{nx}x{ny}x{nz}")
    os.makedirs(rdir, exist_ok=True)
    sk0_info = _compile_stretched_sk0_module(lam_bin, n_cells, os.path.join(rdir, "sk0s"))
    stages = [
        "sk2_stretched_mom_sa_predict",
        "sk3_stretched_prgh_rhs_init",
        "sk4_stretched_prgh_mg",
        "sk5_stretched_vof_vel_step",
        "sk6_stretched_forces_moments",
    ]
    mods = compile_kernel_modules(lam_bin, SK_CORPUS, stages, n_cells, os.path.join(rdir, "mods"), build_metal=True)
    state_floats = SK_SCELL_FLOATS * n_cells
    in_floats = state_floats + SK_TAIL_FLOATS
    src = f"""#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void lam_mod_sk0s_m_init(id<MTLDevice>);
extern void lam_mod_sk0s_m_load(id<MTLDevice>, const char*);
extern void lam_mod_sk0s_m_encode(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
extern void lam_mod_m_init_0(id<MTLDevice>);
extern void lam_mod_m_init_1(id<MTLDevice>);
extern void lam_mod_m_init_2(id<MTLDevice>);
extern void lam_mod_m_init_3(id<MTLDevice>);
extern void lam_mod_m_init_4(id<MTLDevice>);
extern void lam_mod_m_encode_0(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
extern void lam_mod_m_encode_1(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
extern void lam_mod_m_encode_2(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
extern void lam_mod_m_encode_3(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
extern double lam_mod_m_take_gpu_ms_0(void);
extern double lam_mod_m_take_gpu_ms_1(void);
extern double lam_mod_m_take_gpu_ms_2(void);
extern double lam_mod_m_take_gpu_ms_3(void);
extern void lam_mod_m_reduce_4(id<MTLDevice>, id<MTLCommandQueue>, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, float*, uint32_t*);

static void pitch_to_quat(double pitch, float* q4) {{
    q4[0] = (float)cos(0.5 * pitch);
    q4[1] = 0.0f;
    q4[2] = (float)sin(0.5 * pitch);
    q4[3] = 0.0f;
}}

int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 11) {{ fprintf(stderr, "args\\n"); return 1; }}
        const char* in_path = argv[1];
        const char* hull_path = argv[2];
        int steps = atoi(argv[3]);
        double mass_full = atof(argv[4]);
        double I55_full = atof(argv[5]);
        double fz_tare = atof(argv[6]);
        double gamma_r = atof(argv[7]);
        int free_step = atoi(argv[8]);
        const char* trace_path = argv[9];
        const char* out_path = argv[10];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        lam_mod_sk0s_m_init(dev);
        lam_mod_sk0s_m_load(dev, hull_path);
        lam_mod_m_init_0(dev); lam_mod_m_init_1(dev); lam_mod_m_init_2(dev); lam_mod_m_init_3(dev); lam_mod_m_init_4(dev);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> fault_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t*)[fault_buf contents] = 0u;

        size_t bufBytes = (size_t){in_floats} * sizeof(float);
        id<MTLBuffer> bufA = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        float* bA = (float*)[bufA contents];
        float* bB = (float*)[bufB contents];
        FILE* fi = fopen(in_path, "rb");
        if (!fi || fread(bA, sizeof(float), {in_floats}, fi) != {in_floats}) return 3;
        fclose(fi);
        memcpy(bB + {state_floats}, bA + {state_floats}, {SK_TAIL_FLOATS} * sizeof(float));

        float* tailA = bA + {state_floats};
        float* tailB = bB + {state_floats};
        double dt = (double)tailA[3];
        double z_cg = (double)tailA[23];
        double z_cg0 = z_cg;
        double pitch = 0.0, vz = 0.0, wy = 0.0, az_eff = 0.0, ay_eff = 0.0;
        double z_lim = 0.25;

        FILE* ft = fopen(trace_path, "w");
        fprintf(ft, "step,t_s,heave_m,pitch_deg,fx_N,fz_N,my_Nm,water_vol\\n");
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        uint32_t flt = 0u;
        double gpu_ms_total = 0.0;

        for (int step = 0; step < steps; step++) {{
            id<MTLCommandBuffer> cmd = nil;
            id<MTLComputeCommandEncoder> enc = nil;
            id<MTLBuffer> src = bufA, dst = bufB;
            lam_mod_sk0s_m_encode(dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
            {{ id<MTLBuffer> t = src; src = dst; dst = t; }}
            lam_mod_m_encode_0(dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
            {{ id<MTLBuffer> t = src; src = dst; dst = t; }}
            lam_mod_m_encode_1(dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
            {{ id<MTLBuffer> t = src; src = dst; dst = t; }}
            lam_mod_m_encode_2(dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
            {{ id<MTLBuffer> t = src; src = dst; dst = t; }}
            lam_mod_m_encode_3(dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
            {{ id<MTLBuffer> t = src; src = dst; dst = t; }}
            if (enc != nil) {{ [enc endEncoding]; enc = nil; }}
            if (cmd != nil) {{
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.GPUEndTime > cmd.GPUStartTime) gpu_ms_total += (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
            }}
            gpu_ms_total += lam_mod_m_take_gpu_ms_0() + lam_mod_m_take_gpu_ms_1() + lam_mod_m_take_gpu_ms_2() + lam_mod_m_take_gpu_ms_3();
            flt |= *(const uint32_t*)[fault_buf contents];
            if (src != bufA) {{
                id<MTLBuffer> t = bufA; bufA = bufB; bufB = t;
                bA = (float*)[bufA contents]; bB = (float*)[bufB contents];
                tailA = bA + {state_floats}; tailB = bB + {state_floats};
            }}
            float sk6[8] = {{0}};
            lam_mod_m_reduce_4(dev, q, fault_buf, {n_cells}, bufA, tailA, sk6, &flt);
            if (flt != 0u) {{ fprintf(stderr, "FAULT step=%d flt=0x%x\\n", step + 1, flt); fclose(ft); return 10; }}

            if (free_step >= 0 && step >= free_step) {{
                double az_raw = ((double)sk6[4] - fz_tare) / mass_full;
                az_eff = gamma_r * az_raw + (1.0 - gamma_r) * az_eff;
                double vz_new = vz + dt * az_eff;
                z_cg += 0.5 * dt * (vz + vz_new);
                vz = vz_new;
                if (z_cg - z_cg0 > z_lim) {{ z_cg = z_cg0 + z_lim; if (vz > 0) vz = 0; }}
                if (z_cg - z_cg0 < -z_lim) {{ z_cg = z_cg0 - z_lim; if (vz < 0) vz = 0; }}

                double al_raw = (double)sk6[6] / I55_full;
                ay_eff = gamma_r * al_raw + (1.0 - gamma_r) * ay_eff;
                double wy_new = wy + dt * ay_eff;
                pitch += 0.5 * dt * (wy + wy_new);
                wy = wy_new;
                if (pitch > 0.65) {{ pitch = 0.65; if (wy > 0) wy = 0; }}
                if (pitch < -0.65) {{ pitch = -0.65; if (wy < 0) wy = 0; }}
            }}

            tailA[23] = (float)z_cg;
            pitch_to_quat(pitch, tailA + 24);
            tailA[30] = (float)vz;
            tailA[32] = (float)wy;
            memcpy(tailB, tailA, 34 * sizeof(float));

            fprintf(ft, "%d,%.6f,%.6f,%.5f,%.4f,%.4f,%.4f,%.6f\\n",
                step + 1, (step + 1) * dt, z_cg - z_cg0, pitch * 180.0 / M_PI,
                (double)sk6[2], (double)sk6[4], (double)sk6[6], (double)sk6[0]);
        }}
        fclose(ft);
        FILE* fo = fopen(out_path, "wb");
        if (fo) {{ fwrite(bA, sizeof(float), {state_floats}, fo); fclose(fo); }}
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double wall_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
        double mcups = ((double){n_cells} * (double)steps) / (fmax(gpu_ms_total, 1e-6) * 1e3);
        printf("steps=%d cells=%d gpu_ms=%.2f wall_ms=%.2f MCUPS=%.2f fault=0x%x\\n", steps, {n_cells}, gpu_ms_total, wall_ms, mcups, flt);
        return 0;
    }}
}}
"""
    main_m = os.path.join(rdir, "runner.m")
    bin_m = os.path.join(rdir, "sk_stretched_2dof_metal")
    with open(main_m, "w", encoding="utf-8") as f:
        f.write(src)
    subprocess.run(
        _clang_cmd()
        + ["-O3", "-fobjc-arc", main_m, sk0_info["m_obj"]]
        + mods["m_objs"]
        + ["-framework", "Foundation", "-framework", "Metal", "-lm", "-o", bin_m],
        check=True,
    )
    return bin_m


def run_suite_series62(lam_bin: str, work_dir: str) -> dict:
    print("\n=== Suite 4: DTMB Series 62 Model 4667-1 Deep-Water Stretched Grid (144x32x44 = 202,752 cells, Fnh < 0.5) ===")
    s62 = load_lit("dtmb_series62_4667.json")
    p = s62["model_4667_1_particulars"]["scaled_newcastle_model"]
    Lp = p["Lp_m"]
    Bp = p["Bpx_m"]
    mass = p["displacement_kg"]
    W = mass * G
    lcg_from_bow = Lp - p["LCG_fwd_transom_m"]  # 0.528 m
    vcg_s62 = float(p["VCG_above_keel_m"]) - 0.04495
    cb_map = {round(r["Fn_nabla"], 2): r["interp_4667_1"] for r in s62["clement_blount_1963_deep_water_R_over_W"]["by_Lp_over_Bpx_and_Ap_over_vol23"]}

    # EXACT same total cell count as uniform `176 x 32 x 36 = 202,752 cells`!
    dims = (144, 32, 44)
    nx, ny, nz = dims
    assert nx * ny * nz == 176 * 32 * 36, "Cell count must match uniform 202,752!"
    cx, wx, fx = make_stretched_axis(nx, -0.58, 0.52, 0.018, lo_target=-1.60, hi_target=2.40, max_ratio=1.15)
    cy, wy, fy = make_stretched_axis(ny, -0.144, 0.144, 0.018, lo_target=-0.55, hi_target=0.55, max_ratio=1.15, snap_face=0.0)
    # 9 fine water/hull cells below z=0 (0.162m) + 27 stretched deep-water cells (r=1.15 -> h ~ 6.0 m!) + 8 air cells
    cz, wz, fz = make_stretched_axis(nz, -0.144, 0.036, 0.018, n_lo=27, n_hi=7, max_ratio=1.15, snap_face=0.0)
    pos, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)
    water_depth = float(-fz[0])
    dx_ref = 0.018
    print(
        f"  Stretched grid {dims} ({nx*ny*nz:,} cells == uniform 176x32x36!): "
        f"h={water_depth:.2f} m (vs uniform 0.49 m) | "
        f"dx_min={wx.min()*1e3:.1f}mm, dy_min={wy.min()*1e3:.1f}mm, dz_min={wz.min()*1e3:.1f}mm, dz_max={wz.max()*1e3:.0f}mm"
    )

    bpath = os.path.join(BRICKS_DIR, "dtmb_series62_4667")
    bk_raw = read_two_level_brick_laminate(bpath)
    bk = _shifted_brick(bk_raw, -lcg_from_bow, 0.0, -vcg_s62)
    hull_bin = os.path.join(work_dir, "s62_hull.bin")
    with open(hull_bin, "wb") as f:
        np.array([len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])], dtype=np.int32).tofile(f)
        bk["pool_f32"].tofile(f)
        bk["slots"].astype(np.float32).tofile(f)
        bk["coarse_f32"].tofile(f)
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
        np.array([0.0], dtype=np.float32).tofile(f)

    runner_bin = _compile_stretched_sk_2dof_runner(lam_bin, work_dir, nx, ny, nz)

    # Sponge & BC array
    bc_x = np.zeros(nx, dtype=np.float64)
    for i in range(nx):
        if i <= 2:
            bc_x[i] = 1.0
        elif i <= 18:
            bc_x[i] = ((19.0 - i) / 16.0) ** 2
        elif i >= nx - 3:
            bc_x[i] = -1.0
        elif i >= nx - 19:
            bc_x[i] = -(((i - (nx - 20.0)) / 16.0) ** 2)
    bc = np.broadcast_to(bc_x[:, None, None], dims).copy()
    bc[:, 0, :] = -1.25
    bc[:, -1, :] = -1.25
    bc[:, :, 0] = -1.25
    bc[:, :, -1] = -2.00

    # Tare static buoyancy at step 1 (U=0)
    sk_base_t = np.zeros((nx, ny, nz, SK_SCELL_FLOATS), dtype=np.float32)
    fl = bc > -1.125
    sk_base_t[..., 0] = np.where(fl, np.clip(0.5 - pos[..., 2] / np.maximum(dxyz[..., 2], 1e-6), 0.0, 1.0), 0.0)
    sk_base_t[..., 1] = np.where(fl, 1e-5, 0.0)
    sk_base_t[..., 2] = bc
    sk_base_t[..., 3] = 1.0
    sk_base_t[..., 5:8] = pos
    sk_base_t[..., 14:17] = 1.0
    sk_base_t[..., 17:20] = dxyz

    cfg_tare = [
        0.002, dx_ref, 0.0, 1.0, 0.78, 0.42,
        0.0, 1.0, 0.0, 1.0, 0.0, water_depth,
        Lp, Bp, 0.045, 0.09, 0.0, 0.85 * dx_ref,
        0.0, 0.0, vcg_s62, 1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    tare_in = os.path.join(work_dir, "s62_tare_in.bin")
    tare_tr = os.path.join(work_dir, "s62_tare.csv")
    tare_out = os.path.join(work_dir, "s62_tare_out.bin")
    with open(tare_in, "wb") as f:
        sk_base_t.ravel().tofile(f)
        _pack_sk_tail(dims, cfg_tare, with_sea=True).tofile(f)
    _run([runner_bin, tare_in, hull_bin, "1", str(mass), str(mass * (0.25 * Lp) ** 2), str(W), "0.25", "-1", tare_tr, tare_out], "s62_tare")
    with open(tare_tr, encoding="utf-8") as fr:
        fz_tare = float(list(csv.DictReader(fr))[0]["fz_N"])
    print(f"  Static tare buoyancy: Fz_tare={fz_tare:.2f} N vs W={W:.2f} N ({(fz_tare-W)/W:+.2%})")

    rows = []
    I55 = mass * (0.25 * Lp) ** 2
    for row in s62["newcastle_tank_scaled_4667_1_bare"]:
        fn_v = row["Fn_nabla"]
        if round(fn_v, 2) not in (1.21, 1.68, 2.08, 2.50, 2.73):
            continue
        U = row["V_m_s"]
        fnh = U / math.sqrt(G * water_depth)
        assert fnh < 0.50, f"Expected deep water Fnh < 0.50, got {fnh:.3f} at U={U:.2f}"
        dt = 0.25 * dx_ref / U
        n_steps = 520
        sk_st = sk_base_t.copy()
        sk_st[..., 8] = np.where(fl | (bc < -1.75), U, 0.0)
        cfg_u = list(cfg_tare)
        cfg_u[0] = dt
        cfg_u[2] = U
        in_p = os.path.join(work_dir, f"s62_fn{fn_v:.2f}_in.bin")
        tr_p = os.path.join(work_dir, f"s62_fn{fn_v:.2f}.csv")
        out_p = os.path.join(work_dir, f"s62_fn{fn_v:.2f}_out.bin")
        with open(in_p, "wb") as f:
            sk_st.ravel().tofile(f)
            _pack_sk_tail(dims, cfg_u, with_sea=True).tofile(f)
        out_txt = _run([runner_bin, in_p, hull_bin, str(n_steps), str(mass), str(I55), str(fz_tare), "0.25", "20", tr_p, out_p], f"s62_fn{fn_v:.2f}")
        with open(tr_p, encoding="utf-8") as fr:
            tr = list(csv.DictReader(fr))
        tail = tr[int(0.65 * len(tr)):]
        fx_m = float(np.mean([float(r["fx_N"]) for r in tail]))
        heave_mm = float(np.mean([float(r["heave_m"]) for r in tail])) * 1e3
        trim_deg = float(np.mean([float(r["pitch_deg"]) for r in tail]))
        r_over_w = fx_m / W
        cb_ref = cb_map[round(fn_v, 2)]
        cb_err = (r_over_w - cb_ref) / cb_ref
        print(
            f"  Fn_v={fn_v:.2f} (U={U:.2f} m/s, Fnh={fnh:.3f} < 0.5): R/W={r_over_w:.3f} vs C&B63 {cb_ref:.3f} ({cb_err:+.1%}) | "
            f"trim={trim_deg:+.2f} deg | rise={heave_mm:+.1f} mm | {out_txt}"
        )
        rows.append({
            "Fn_nabla": fn_v, "U_m_s": U, "Fnh": fnh,
            "R_N": fx_m, "R_over_W": r_over_w, "CB1963_R_over_W": cb_ref, "CB1963_rel_err": cb_err,
            "trim_deg": trim_deg, "rise_mm": heave_mm,
        })
    return {"water_depth_m": water_depth, "cells": nx * ny * nz, "fz_tare_N": fz_tare, "speeds": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="parity,hydrostatic,suboff,series62")
    ap.add_argument("--backend", choices=("metal", "c"), default="metal" if sys.platform == "darwin" else "c")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    suites = {s.strip() for s in args.only.split(",") if s.strip()}
    lam_bin = find_lam_bin(ROOT)
    use_metal = args.backend == "metal"
    print(f"Using lam CLI: {lam_bin} | backend={args.backend}")
    results = {}

    with tempfile.TemporaryDirectory(prefix="validate_stretched_grid_") as work_dir:
        if "parity" in suites:
            run_suite_parity(lam_bin, work_dir, use_metal)
        if "hydrostatic" in suites:
            run_suite_hydrostatic(lam_bin, work_dir, use_metal)
        if "suboff" in suites:
            results["suboff"] = run_suite_suboff(lam_bin, work_dir, use_metal)
        if "series62" in suites:
            if not use_metal:
                raise RuntimeError("Suite 4 (series62) requires --backend metal")
            results["series62"] = run_suite_series62(lam_bin, work_dir)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    print("\nALL ISSUE #176 STRETCHED-GRID VALIDATION SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
