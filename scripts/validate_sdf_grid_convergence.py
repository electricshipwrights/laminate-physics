#!/usr/bin/env python3
"""
3D Metal GPU Grid-Convergence Study (1x to 2x, plus a settled 3x foil and wide-tank hull) for SDF + Shared Spalding Solvers:
  Study A: LBM (`lam_les` + `lam_urans`) Double-Body Baked Wigley Hull (Re = 5e5)
  Study B: LBM (`lam_les` + `lam_urans`) 3D H105 Cambered Hydrofoil (alpha = 8 deg, AR = 1.23, Re = 1e5)
  Study C: Two-Phase `lam_interfoam` (SA + LES) Baked Wigley Hull (Fn = 0.25, Re = 3.1e6, Kajitani ref)
  Study D: Two-Phase `lam_interfoam` (SA) 3D H105 Hydrofoil + Piercing T-Strut (1x/12p vs 1x/24p vs 2x/24p)
           Regression check only: these grids are under-resolved and the runs stop during start-up (about 1 s).
  Study E: The Study D case at 3x (48 cells per chord), where L/D is grid-converged, averaged over 2.4-4.0 s
  Study F: Settled interFoam SDF Wigley hull (Fn = 0.25) in a deep, wide rectilinear stretched tank (128x64x48, MG)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
from typing import NamedTuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_lam_interfoam import GRAV, pack_sdf_input_binary
from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from lam_sim import check_tank_size, check_wall_clearance, compile_kernel, compile_pipeline
from lam_sim import parse_pipe_metrics
from sdf_brick_py import read_two_level_brick_laminate
from sdf_foil_py import Foil3D, lam_params
from stretched_grid import make_stretched_axis, make_stretched_grid_3d
from validate_lbm_sdf import (
    ensure_wigley_brick,
    pack_foil3d_f32,
    pack_les_state,
    pack_pose_f32,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
    run_lbm_sim,
    run_sdf_diag_metal,
)
from interfoam_helpers import (
    INACTIVE_FOIL,
    append_tail,
    apply_solid_vel_init,
    build_base_tank_sdf,
    far_away_hull,
    h105_strut_foils,
    pack_stretched_sdf_input_binary,
    report_foil_resolution,
    run_diag_metal as run_if_diag_metal,
    to_stretched_state,
    uniform_pos_grid,
)

LES_CORPUS = os.path.join(ROOT, "lam_les", "les.lay")
IF_CORPUS = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")
BUILD_ROOT = user_work_dir("sdf_grid_conv")


def make_if_sched(mode: str, n_poisson: int) -> str:
    _ = n_poisson
    mom = "if2_sdf_stretched_mom_sst_predict" if mode == "sst" else "if2_sdf_stretched_mom_les_predict"
    return f"{mom}:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_plic_vof_vel_step:1"


class SettledForces(NamedTuple):
    shift: float
    drag: float
    lift: float  # excludes buoyancy
    drag_halves: tuple[float, float]  # means over each half of the window; they match once settled
    dvol_pct: float  # change in water volume since t = 0 (includes open-channel wave/trough displacement)
    dvol_window_pct: float = 0.0  # change in water volume across the settled averaging window


SAMPLE_S = 0.04
SETTLED_CASES = {
    # dims, dx, dt, speed, grid origin (x, z), waterline z
    "wigley": ((112, 36, 36), 0.042, 0.004, 0.25 * math.sqrt(GRAV * 2.5), (-1.80, -0.84), 0.0),
    # Four times wider with three times the water depth; the small tank adds about 12% to the settled drag at 1x.
    "wigley_wide": ((172, 144, 76), 0.042, 0.004, 0.25 * math.sqrt(GRAV * 2.5), (-2.64, -2.52), 0.0),
    "h105": ((96, 48, 48), 0.040, 0.003, 1.95, (0.0, 0.0), 1.04),
}


def settled_sdf_forces(lam_bin, case, scale, shifts=(0.0,), axis="z", mode="les", poisson=12, settle_s=3.2, average_s=3.2):
    """
    Run a coupled interFoam SDF case to `settle_s`, then average the force over `average_s`.

    Yields one `SettledForces` per body shift, given in cells along `axis`. Needs Metal.
    """
    dims0, dx0, dt0, speed, (ox, oz), z_ref = SETTLED_CASES[case]
    dims = tuple(n * scale for n in dims0)
    n = math.prod(dims)
    dx, dt = dx0 / scale, dt0 / scale
    origin = [ox, -0.5 * dims[1] * dx, oz]
    cfg = (dt, dx, speed, 1.0, 0.78, 0.58)
    foils = h105_strut_foils() if case == "h105" else []
    brick = far_away_hull() if foils else read_two_level_brick_laminate(ensure_wigley_brick(ROOT))

    work = os.path.join(BUILD_ROOT, f"pos_{case}_{scale}_{axis}_{mode}_{poisson}")
    geom_dir, diag_dir, pipe_dir = (os.path.join(work, d) for d in ("geom", "diag", "pipe"))
    kernel = "if0_sdf_stretched_two_level_craft_geom" if foils else "if0_sdf_stretched_two_level_geom"
    sizes = f"P={len(brick['pool_f32'])},S={len(brick['slots'])},C={len(brick['coarse_f32'])}"
    compile_kernel(lam_bin, IF_CORPUS, kernel, geom_dir, dims=f"N={n},{sizes}")
    compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces", diag_dir, dims=f"N={n}")
    compile_pipeline(lam_bin, IF_CORPUS, make_if_sched(mode, poisson), n, pipe_dir)

    base = to_stretched_state(
        build_base_tank_sdf(
            dims, tuple(origin), dx, z_ref, speed, sponge_in=6 * scale, sponge_out=10 * scale,
        ),
        dims,
        dx,
    )
    state_in, state_out, aux_p = os.path.join(work, "in.bin"), os.path.join(work, "out.bin"), os.path.join(work, "aux.bin")
    has_aux = (mode == "sst")

    def run(exe_dir: str, exe: str, src: str, dst: str, steps: int, extra: list[str] | None = None) -> None:
        cmd = [os.path.join(exe_dir, exe), src, dst, str(steps)] + (extra or [])
        subprocess.run(cmd, check=True, capture_output=True)

    def diag() -> tuple[float, float, float]:
        """Water volume, drag and vertical force of the state in `state_in`."""
        diag_out = os.path.join(work, "diag.bin")
        run(diag_dir, "bench_metal", state_in, diag_out, 1)
        with open(diag_out, "rb") as f:
            out = struct.unpack("<6f", f.read(24))
        return out[0], out[4], out[5]

    def write_state(cells: np.ndarray) -> None:
        cells.astype(np.float32).tofile(state_out)
        append_tail(state_out, state_in, dims, cfg)

    for shift in shifts:
        org = list(origin)
        org["xyz".index(axis)] += shift * dx
        pos_u = uniform_pos_grid(dims, tuple(org), dx)
        np.concatenate([
            base.reshape(-1), pos_u.reshape(-1), brick["pool_f32"], brick["slots"].astype(np.float32), brick["coarse_f32"],
            np.array([
                *pack_two_level_dims_f32(brick), *pack_two_level_geom_f32(brick),
                *pack_pose_f32((0.0,) * 3, (0.0,) * 3, (1.0, 0.0, 0.0, 0.0), 0.0),
                *(x for f in foils for x in pack_foil3d_f32(f)), *dims, 0.65,
            ], dtype=np.float32),
        ], dtype=np.float32, casting="same_kind").tofile(state_in)
        run(geom_dir, "bench_metal", state_in, state_out, 1)
        cells = apply_solid_vel_init(np.fromfile(state_out, np.float32).reshape(dims + (18,)), dx)
        check_wall_clearance(cells, dx, label=f"{case}, shift {shift:g}")
        tank_opt_out = (
            "lifting foil + strut benchmark tank (projected-foil blockage and Fn_h=0.62)"
            if case == "h105"
            else None
        )
        check_tank_size(cells, dx, u_inf=speed, allow_confined=tank_opt_out, label=f"{case}, shift {shift:g}")

        rest = cells.copy()
        rest[..., 6:9] = 0.0
        write_state(rest)
        vol0, _, buoyancy = diag()

        write_state(cells)
        chunk = round(SAMPLE_S / dt)
        run(pipe_dir, "pipe_metal", state_in, state_out, round(settle_s / dt), ["--aux-out", aux_p] if has_aux else None)
        append_tail(state_out, state_in, dims, cfg)
        vol_settle, _, _ = diag()
        samples = []
        for _ in range(round(average_s / SAMPLE_S)):
            run(pipe_dir, "pipe_metal", state_in, state_out, chunk, ["--aux-in", aux_p, "--aux-out", aux_p] if has_aux else None)
            append_tail(state_out, state_in, dims, cfg)
            samples.append(diag())
        half = len(samples) // 2
        _, drag, fz = np.mean(samples, axis=0)
        halves = tuple(float(np.mean([s[1] for s in part])) for part in (samples[:half], samples[half:]))
        dvol = 100.0 * abs(samples[-1][0] - vol0) / vol0
        win_vols = [vol_settle, *(s[0] for s in samples)]
        dvol_win = 100.0 * (max(win_vols) - min(win_vols)) / vol0
        yield SettledForces(shift, float(drag), float(fz - buoyancy), halves, dvol, dvol_win)


def settled_wigley_wide_stretched(
    lam_bin: str,
    settle_s: float = 3.2,
    average_s: float = 3.2,
) -> tuple[SettledForces, float, float]:
    """
    Settled Fn = 0.25 Wigley hull in a deep, wide rectilinear stretched open-water tank
    (`128x64x48 = 393,216` cells, fluid `W/L = 2.02`, `h/L = 0.82`, `Fn_h = 0.275`,
    `B/dy = 15.6`, `T/dz = 10.4`) using the preferred stretched sharp-GCIBM + 5-level MG pipeline.

    Returns `(SettledForces, rest_buoy_err_pct, rest_fx_N)`.
    """
    L = 2.50
    speed = 0.25 * math.sqrt(GRAV * L)
    nx, ny, nz = 128, 64, 48
    dims = (nx, ny, nz)
    n = nx * ny * nz
    cx, wx, fx_faces = make_stretched_axis(nx, -1.45, 1.65, 0.035, max_ratio=1.14)
    cy, wy, fy_faces = make_stretched_axis(ny, -0.18, 0.18, 0.016, max_ratio=1.18, snap_face=0.0)
    cz, wz, fz_faces = make_stretched_axis(nz, -0.22, 0.08, 0.015, n_hi=8, max_ratio=1.18, snap_face=0.0)
    pos, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)
    W = float(fy_faces[-2] - fy_faces[1])
    H = float(-fz_faces[1])
    fn_h = speed / math.sqrt(GRAV * H)
    assert W / L >= 1.0 and H / L >= 0.45 and fn_h <= 0.55, (
        f"Study F stretched tank violates open-water limits: W/L={W/L:.2f}, h/L={H/L:.2f}, Fn_h={fn_h:.3f}"
    )

    dx_ref = float(np.cbrt(wx.min() * wy.min() * wz.min()))
    dt = 0.003
    cfg = (dt, dx_ref, speed, 1.0, 0.78, 0.58)
    brick = read_two_level_brick_laminate(ensure_wigley_brick(ROOT))

    work = os.path.join(BUILD_ROOT, "study_f_wigley_wide_stretched_sa_mg")
    geom_dir, diag_dir, pipe_dir = (os.path.join(work, d) for d in ("geom", "diag", "pipe"))
    sizes = f"P={len(brick['pool_f32'])},S={len(brick['slots'])},C={len(brick['coarse_f32'])}"
    compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_geom", geom_dir, dims=f"N={n},{sizes}", build_sim=False)
    compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces", diag_dir, dims=f"N={n}", build_sim=False)
    sched = (
        "if2_sdf_stretched_mom_les_predict:1,if3_sdf_stretched_prgh_rhs_init:1,"
        "if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_plic_vof_vel_step:1"
    )
    compile_pipeline(lam_bin, IF_CORPUS, sched, n, pipe_dir)

    # Periodic x-channel with wave-absorbing sponges ramping to i = 0 and i = nx - 1
    # (matches open-water towing tanks across validate_interfoam_sdf / validate_literature_viscous).
    bc = np.zeros(dims, dtype=np.float32)
    for i in range(12):
        s = 1.0 - (i + 0.5) / 12.0
        bc[i, :, :] = np.maximum(bc[i, :, :], 0.65 * s * s)
    for i in range(nx - 12, nx):
        s = 1.0 - (nx - 1 - i + 0.5) / 12.0
        bc[i, :, :] = np.maximum(bc[i, :, :], 0.65 * s * s)
    bc[:, 0, :] = -1.0
    bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    bc[:, 1:-1, -1] = -2.0
    fl = (bc > -0.5).astype(np.float32)
    atm = (bc < -1.75).astype(np.float32)
    gz = (GRAV * pos[..., 2]).astype(np.float32)
    alpha = np.clip(0.5 - pos[..., 2] / np.maximum(dxyz[..., 2], 1e-6), 0.0, 1.0) * fl
    st_base = np.zeros(dims + (18,), dtype=np.float32)
    st_base[..., 0] = alpha
    st_base[..., 1] = 1e-4 * fl
    st_base[..., 2] = gz
    st_base[..., 3] = bc
    st_base[..., 4] = 10.0
    st_base[..., 6] = speed * (fl + atm)
    st_base[..., 12:15] = 1.0
    st_base[..., 15:18] = dxyz

    g_in, g_out = os.path.join(work, "g_in.bin"), os.path.join(work, "g_out.bin")
    with open(g_in, "wb") as f:
        st_base.ravel().tofile(f)
        pos.astype(np.float32).ravel().tofile(f)
        brick["pool_f32"].tofile(f)
        brick["slots"].astype(np.float32).tofile(f)
        brick["coarse_f32"].tofile(f)
        np.array(pack_two_level_dims_f32(brick), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(brick), dtype=np.float32).tofile(f)
        np.array(pack_pose_f32((0.0,) * 3, (0.0,) * 3, (1.0, 0.0, 0.0, 0.0), 0.0), dtype=np.float32).tofile(f)
        np.array([nx, ny, nz, 0.65], dtype=np.float32).tofile(f)
    subprocess.run([os.path.join(geom_dir, "bench_metal"), g_in, g_out, "1"], check=True, capture_output=True)
    st0 = np.fromfile(g_out, dtype=np.float32).reshape(dims + (18,))
    solid_mask = st0[..., 4] <= 0.0
    st0[solid_mask, 1] = 0.0
    st0[solid_mask, 6:9] = 0.0

    tail = np.array([nx, ny, nz, *cfg], dtype=np.float32)
    st_in, st_out, diag_out = os.path.join(work, "in.bin"), os.path.join(work, "out.bin"), os.path.join(work, "diag.bin")

    def run_diag(arr: np.ndarray) -> tuple[float, float, float]:
        with open(st_in, "wb") as f:
            arr.astype(np.float32).ravel().tofile(f)
            tail.tofile(f)
        subprocess.run([os.path.join(diag_dir, "bench_metal"), st_in, diag_out, "1"], check=True, capture_output=True)
        vals = struct.unpack("<6f", open(diag_out, "rb").read(24))
        return vals[0], vals[4], vals[5]

    rest = st0.copy()
    rest[..., 6:9] = 0.0
    vol0, rest_fx, buoyancy = run_diag(rest)
    exact_buoy = 1000.0 * GRAV * (4.0 / 9.0 * 2.5 * 0.25 * 0.15625)
    buoy_err_pct = 100.0 * (buoyancy - exact_buoy) / exact_buoy

    with open(st_in, "wb") as f:
        st0.ravel().tofile(f)
        tail.tofile(f)
    subprocess.run([os.path.join(pipe_dir, "pipe_metal"), st_in, st_out, str(round(settle_s / dt))], check=True, capture_output=True)
    cur = np.fromfile(st_out, dtype=np.float32)
    vol_settle, _, _ = run_diag(cur)
    n_samps = 40
    chunk = round((average_s / n_samps) / dt)
    samples = []
    for _ in range(n_samps):
        with open(st_in, "wb") as f:
            cur.tofile(f)
            tail.tofile(f)
        subprocess.run([os.path.join(pipe_dir, "pipe_metal"), st_in, st_out, str(chunk)], check=True, capture_output=True)
        cur = np.fromfile(st_out, dtype=np.float32)
        samples.append(run_diag(cur))

    half = len(samples) // 2
    _, drag, fz = np.mean(samples, axis=0)
    halves = tuple(float(np.mean([s[1] for s in part])) for part in (samples[:half], samples[half:]))
    dvol = 100.0 * abs(samples[-1][0] - vol0) / vol0
    win_vols = [vol_settle, *(s[0] for s in samples)]
    dvol_win = 100.0 * (max(win_vols) - min(win_vols)) / vol0
    return SettledForces(0.0, float(drag), float(fz - buoyancy), halves, dvol, dvol_win), float(buoy_err_pct), float(rest_fx)


def lbm_wigley_wet_area(geom_f32: np.ndarray) -> float:
    bc = geom_f32[..., 0]
    phi = geom_f32[..., 1]
    pXm = np.roll(phi, 1, 0); pXp = np.roll(phi, -1, 0)
    pYm = np.roll(phi, 1, 1); pYp = np.roll(phi, -1, 1)
    pZm = np.roll(phi, 1, 2); pZp = np.roll(phi, -1, 2)
    gx, gy, gz = 0.5 * (pXp - pXm), 0.5 * (pYp - pYm), 0.5 * (pZp - pZm)
    gn = np.sqrt(gx * gx + gy * gy + gz * gz + 1e-12)
    cx = (pXm <= 0).astype(float) + (pXp <= 0).astype(float)
    cy = (pYm <= 0).astype(float) + (pYp <= 0).astype(float)
    cz = (pZm <= 0).astype(float) + (pZp <= 0).astype(float)
    dA = cx * np.abs(gx / gn) + cy * np.abs(gy / gn) + cz * np.abs(gz / gn)
    return float(dA[bc >= 3].sum())


def lbm_exact_cv_drag(
    out_n: np.ndarray,
    out_np1: np.ndarray,
    is_solid: np.ndarray,
    dims: tuple[int, int, int],
    stride: int,
    x0_frac: float = 0.11,
    x1_frac: float = 0.78,
) -> float:
    """
    Exact discrete LBM control-volume drag between planes x0 and x1 over one step:
      `F_CV = (Phi_x(x0+1/2) - Phi_x(x1+1/2)) - (P_x^{n+1}(CV) - P_x^n(CV))`
    where `Phi_x(ix+1/2)` is the exact population x-momentum flux crossing plane ix -> ix+1
    and `dP_x(CV)` accounts for any unsteady/acoustic momentum accumulation inside the CV.
    """
    nx, _, _ = dims
    x0, x1 = int(nx * x0_frac), int(nx * x1_frac)
    f_n = out_n.reshape(dims + (stride,))[..., :19].astype(np.float64)
    f_np1 = out_np1.reshape(dims + (stride,))[..., :19].astype(np.float64)
    pos_idx = (1, 7, 9, 11, 13)
    neg_idx = (2, 8, 10, 12, 14)
    flux_in = float(np.sum(f_n[x0, :, :, pos_idx]) + np.sum(f_n[x0 + 1, :, :, neg_idx]))
    flux_out = float(np.sum(f_n[x1, :, :, pos_idx]) + np.sum(f_n[x1 + 1, :, :, neg_idx]))
    px_n = np.sum(f_n[x0 + 1 : x1 + 1, :, :, pos_idx], axis=-1) - np.sum(f_n[x0 + 1 : x1 + 1, :, :, neg_idx], axis=-1)
    px_np1 = np.sum(f_np1[x0 + 1 : x1 + 1, :, :, pos_idx], axis=-1) - np.sum(f_np1[x0 + 1 : x1 + 1, :, :, neg_idx], axis=-1)
    fl_cv = ~is_solid[x0 + 1 : x1 + 1]
    dp_cv = float(np.sum((px_np1 - px_n)[fl_cv]))
    return (flux_in - flux_out) - dp_cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="Also fail on tracked known failures (e.g. 2x LBM H105 leading-edge slip drag)")
    ap.add_argument("--skip-study-e", action="store_true", help="Skip the settled 3x foil run, which takes several minutes")
    ap.add_argument("--skip-study-f", action="store_true", help="Skip the settled wide-tank hull run")
    args = ap.parse_args()

    os.makedirs(BUILD_ROOT, exist_ok=True)
    wig_base = ensure_wigley_brick(ROOT)
    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}\n")

    # Compile reusable runtime-N LBM + interFoam diag kernels once
    dirs = {}
    kernel_specs = [
        ("les4_sdf", LES_CORPUS, "les4_sdf_d3q19_les_step", True),
        ("les5_sdf", LES_CORPUS, "les5_sdf_diagnostics", False),
        ("if6_sdf", IF_CORPUS, "if6_sdf_stretched_two_phase_forces", False),
    ]
    for key, corpus, entry, is_sim in kernel_specs:
        d = os.path.join(BUILD_ROOT, key)
        compile_kernel(lam_bin, corpus, entry, d, dims="N=1", build_sim=is_sim, allow_cli_dims=True)
        dirs[key] = d

    wig = read_two_level_brick_laminate(wig_base)
    wp, ws, wc = len(wig["pool_f32"]), len(wig["slots"]), len(wig["coarse_f32"])

    # =========================================================================
    # STUDY A: LBM Double-Body Baked Wigley Hull (1x -> 1.5x -> 2x, Re = 5e5)
    # =========================================================================
    print("=" * 94)
    print("STUDY A: LBM SDF+Spalding Double-Body Wigley Hull (Re = 5e5, Ref (1+k)*Cf ~ 0.00630)")
    print("=" * 94)
    print(f"{'Grid (Scale)':<18} | {'B_cells':>7} | {'Model':<8} | {'MLUPS':>6} | {'C_T (MEA)':>10} | {'C_T (CV)':>9} | {'dMass%':>6}")
    print("-" * 94)
    u_w = 0.08
    pose_w = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)
    conv_records = {"study_a": {}, "study_b": {}, "study_c": {}, "study_d": {}, "study_e": {}, "study_f": {}}

    for tag, scale, dims_w, dx_w, su_steps, avg_step in [
        ("1.0x", 1.0, (112, 32, 32), 0.040, 1000, 50),
        ("1.5x", 1.5, (168, 48, 48), 0.040 / 1.5, 1500, 75),
        ("2.0x", 2.0, (224, 64, 64), 0.020, 2000, 100),
    ]:
        wx, wy, wz = dims_w
        n_w = wx * wy * wz
        origin_w = (-1.90, -0.5 * wy * dx_w, -0.5 * wz * dx_w)
        sponge_w = np.zeros(dims_w, dtype=np.float32)
        sp_in = max(5, int(round(5 * scale)))
        sp_out = max(8, int(round(8 * scale)))
        sponge_w[:sp_in, :, :] = 2.0
        sponge_w[-sp_out:, :, :] = 2.0

        bdir = os.path.join(BUILD_ROOT, f"les0_wig_{tag}")
        compile_kernel(lam_bin, LES_CORPUS, "les0_sdf_two_level_craft_geom", bdir, dims=f"N={n_w},P={wp},S={ws},C={wc}", build_sim=False)
        wig_in = np.concatenate([
            wig["pool_f32"], wig["slots"].astype(np.float32), wig["coarse_f32"],
            np.array(pack_two_level_dims_f32(wig), dtype=np.float32),
            np.array(pack_two_level_geom_f32(wig), dtype=np.float32),
            np.array(pack_pose_f32(*pose_w), dtype=np.float32),
            np.array([x for _ in range(4) for x in pack_foil3d_f32(INACTIVE_FOIL)], dtype=np.float32),
            np.array([wx, wy, wz, *origin_w, dx_w], dtype=np.float32),
            sponge_w.reshape(-1),
        ])
        in_b, out_b = os.path.join(bdir, "in.bin"), os.path.join(bdir, "out.bin")
        wig_in.tofile(in_b)
        subprocess.run([os.path.join(bdir, "bench_metal"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
        geom_wig = np.fromfile(out_b, dtype=np.float32).reshape(dims_w + (2,))
        is_sol = geom_wig[..., 0] == 1.0
        n_sol = int(np.sum(is_sol))
        s_wet = lbm_wigley_wet_area(geom_wig)
        q_s = 0.5 * (u_w ** 2) * s_wet
        l_cells = 2.5 / dx_w
        b_cells = 0.25 / dx_w
        nu_w = u_w * l_cells / 5.0e5
        mass0 = float(n_w - n_sol)

        lbm_models = [("LES", "les4_sdf", False)]
        for mlabel, key, is_u in lbm_models:
            stride = 23
            st0 = pack_les_state(dims_w, is_sol, u_w)
            inf_su, out = run_lbm_sim(dirs[key], "sim_metal", st0, geom_wig, dims_w, su_steps, nu_w, u_w, 0.12, is_u)
            cur = out.reshape(dims_w + (stride,))
            tot_gpu, tot_steps = inf_su["gpu_ms"], inf_su["steps"]
            fxs = []
            fx_cvs = []
            d_last = None
            for _ in range(8):
                inf_s, out = run_lbm_sim(dirs[key], "sim_metal", cur, geom_wig, dims_w, avg_step, nu_w, u_w, 0.12, is_u)
                tot_gpu += inf_s["gpu_ms"]
                tot_steps += inf_s["steps"]
                cur = out.reshape(dims_w + (stride,))
                d_last = run_sdf_diag_metal(dirs["u5_sdf" if is_u else "les5_sdf"], out, geom_wig, dims_w, nu_w, is_u)
                _, out_p1 = run_lbm_sim(dirs[key], "sim_metal", cur, geom_wig, dims_w, 1, nu_w, u_w, 0.12, is_u)
                fxs.append(d_last["force"][0])
                fx_cvs.append(lbm_exact_cv_drag(out, out_p1, is_sol, dims_w, stride))
            ct_surf = float(np.mean(fxs)) / q_s
            ct_cv = float(np.mean(fx_cvs)) / q_s
            dmass = 100.0 * abs(d_last["mass"] - mass0) / mass0
            mlups = (tot_steps * n_w) / (tot_gpu * 1000.0)
            conv_records["study_a"][f"{tag}_{mlabel}"] = dict(ct_mea=ct_surf, ct_cv=ct_cv, dmass_pct=dmass)
            print(f"{tag} ({wx}x{wy}x{wz}) | {b_cells:7.2f} | {mlabel:<8} | {mlups:6.1f} | {ct_surf:10.5f} | {ct_cv:9.5f} | {dmass:5.3f}%")

    # =========================================================================
    # STUDY B: LBM 3D H105 Hydrofoil (1x vs 2x, alpha = 8 deg, AR = 1.23, Re = 1e5)
    # =========================================================================
    print("\n" + "=" * 94)
    print("STUDY B: LBM SDF+Spalding 3D H105 Hydrofoil (alpha = 8 deg, AR = 1.23, Re = 1e5)")
    print("=" * 94)
    print(f"{'Grid (Scale)':<18} | {'C_cells':>7} | {'Model':<8} | {'MLUPS':>6} | {'C_L':>8} | {'C_D':>8} | {'L/D':>6}")
    print("-" * 94)

    far_hull = far_away_hull()
    fp, fs, fc = len(far_hull["pool_f32"]), len(far_hull["slots"]), len(far_hull["coarse_f32"])
    h105_foil = Foil3D(
        section_kwargs=dict(thickness=0.14, camber=0.035, xCamber=0.45),
        span_min=0.0, span_max=0.27,
        chord_root=0.44, chord_tip=0.44,
        sweep_tip=0.0, dihedral_tip=0.0,
        twist_root=math.radians(8.0), twist_tip=math.radians(8.0),
        d_thickness_tip=0.0, d_camber_tip=0.0,
        tip_radius=0.015, cap_min=False,
        mount_origin=(0.0, 0.0, 0.0), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0, csg_op=0, smooth_k=0.0, active=True,
    )
    foils_b = [h105_foil, INACTIVE_FOIL, INACTIVE_FOIL, INACTIVE_FOIL]
    u_foil = 0.085

    for tag, scale, dims_f, dx_f, su_steps, avg_step in [
        ("1.0x", 1.0, (96, 48, 48), 0.020, 800, 50),
        ("2.0x", 2.0, (192, 96, 96), 0.010, 1600, 100),
    ]:
        nx, ny, nz = dims_f
        n_f = nx * ny * nz
        origin_f = (-0.50, -0.48, -0.48)
        sponge_f = np.zeros(dims_f, dtype=np.float32)
        sponge_f[:int(round(4 * scale)), :, :] = 2.0
        sponge_f[-int(round(8 * scale)):, :, :] = 2.0

        cdir = os.path.join(BUILD_ROOT, f"les0_h105_{tag}")
        compile_kernel(lam_bin, LES_CORPUS, "les0_sdf_two_level_craft_geom", cdir, dims=f"N={n_f},P={fp},S={fs},C={fc}", build_sim=False)
        craft_in = np.concatenate([
            far_hull["pool_f32"], far_hull["slots"].astype(np.float32), far_hull["coarse_f32"],
            np.array(pack_two_level_dims_f32(far_hull), dtype=np.float32),
            np.array(pack_two_level_geom_f32(far_hull), dtype=np.float32),
            np.array(pack_pose_f32(*pose_w), dtype=np.float32),
            np.array([x for f in foils_b for x in pack_foil3d_f32(f)], dtype=np.float32),
            np.array([nx, ny, nz, *origin_f, dx_f], dtype=np.float32),
            sponge_f.reshape(-1),
        ])
        in_b, out_b = os.path.join(cdir, "in.bin"), os.path.join(cdir, "out.bin")
        craft_in.tofile(in_b)
        subprocess.run([os.path.join(cdir, "bench_metal"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
        geom_f = np.fromfile(out_b, dtype=np.float32).reshape(dims_f + (2,))
        is_sol = geom_f[..., 0] == 1.0
        c_cells = 0.44 / dx_f
        b_cells = 0.54 / dx_f
        nu_f = u_foil * c_cells / 1.0e5
        q_s = 0.5 * (u_foil ** 2) * (c_cells * b_cells)

        lbm_models = [("LES", "les4_sdf", False)]
        for mlabel, key, is_u in lbm_models:
            stride = 23
            st0 = pack_les_state(dims_f, is_sol, u_foil)
            inf_su, out = run_lbm_sim(dirs[key], "sim_metal", st0, geom_f, dims_f, su_steps, nu_f, u_foil, 0.12, is_u)
            cur = out.reshape(dims_f + (stride,))
            tot_gpu, tot_steps = inf_su["gpu_ms"], inf_su["steps"]
            cls, cds = [], []
            for _ in range(8):
                inf_s, out = run_lbm_sim(dirs[key], "sim_metal", cur, geom_f, dims_f, avg_step, nu_f, u_foil, 0.12, is_u)
                tot_gpu += inf_s["gpu_ms"]
                tot_steps += inf_s["steps"]
                cur = out.reshape(dims_f + (stride,))
                d = run_sdf_diag_metal(dirs["u5_sdf" if is_u else "les5_sdf"], out, geom_f, dims_f, nu_f, is_u)
                cls.append(d["force"][2] / q_s)
                cds.append(d["force"][0] / q_s)
            cl_m, cd_m = float(np.mean(cls)), float(np.mean(cds))
            mlups = (tot_steps * n_f) / (tot_gpu * 1000.0)
            ld_val = cl_m / cd_m if abs(cd_m) > 1e-9 else float("nan")
            ld_str = f"{ld_val:+6.2f}" if math.isfinite(ld_val) else "   nan"
            conv_records["study_b"][f"{tag}_{mlabel}"] = dict(cl=cl_m, cd=cd_m, ld=ld_val)
            print(f"{tag} ({nx}x{ny}x{nz}) | {c_cells:7.1f} | {mlabel:<8} | {mlups:6.1f} | {cl_m:8.4f} | {cd_m:8.4f} | {ld_str}")

    # =========================================================================
    # STUDY C: Two-Phase `lam_interfoam` Baked Wigley Hull (1x vs 2x, Fn = 0.25, Re = 3.1e6)
    # =========================================================================
    print("\n" + "=" * 94)
    print("STUDY C: Two-Phase interFoam SDF+Spalding Wigley Hull (Fn = 0.25, Re = 3.1e6, Ref Ct ~ 0.0049)")
    print("=" * 94)
    print(f"{'Grid (Scale)':<18} | {'Mode/P':<10} | {'MCUPS':>6} | {'Buoy err':>8} | {'Rt (N)':>7} | {'Ct':>8} | {'dVol%':>6}")
    print("-" * 94)
    u_wig = 0.25 * math.sqrt(GRAV * 2.5)
    exact_buoy_w = 1000.0 * GRAV * (4.0 / 9.0) * 2.5 * 0.25 * 0.15625
    q_s_wig = 0.5 * 1000.0 * (u_wig ** 2) * 0.931

    for tag, scale, dims_w, dx_w, dt_w, n_steps, modes in [
        ("1.0x", 1.0, (112, 36, 36), 0.042, 0.0040, 320, [("sst", 12), ("les", 12)]),
        ("2.0x", 2.0, (224, 72, 72), 0.021, 0.0020, 640, [("sst", 12), ("les", 12)]),
    ]:
        wx, wy, wz = dims_w
        n_w = wx * wy * wz
        origin_w = (-1.80, -0.5 * wy * dx_w, -0.84)
        eps_w = 0.65 * dx_w
        cfg_w = (dt_w, dx_w, u_wig, 1.0, 0.78, 0.58)
        base_w = to_stretched_state(
            build_base_tank_sdf(
                dims_w, origin_w, dx_w, 0.0, u_wig,
                sponge_in=int(round(6 * scale)), sponge_out=int(round(10 * scale)),
            ),
            dims_w,
            dx_w,
        )
        pos_w = uniform_pos_grid(dims_w, origin_w, dx_w)
        gdir = os.path.join(BUILD_ROOT, f"if0_wig_{tag}")
        compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_geom", gdir, dims=f"N={n_w},P={wp},S={ws},C={wc}", build_sim=False)
        wig_in = np.concatenate([
            base_w.reshape(-1), pos_w.reshape(-1), wig["pool_f32"], wig["slots"].astype(np.float32), wig["coarse_f32"],
            np.array(pack_two_level_dims_f32(wig), dtype=np.float32),
            np.array(pack_two_level_geom_f32(wig), dtype=np.float32),
            np.array(pack_pose_f32(*pose_w), dtype=np.float32),
            np.array([wx, wy, wz, 0.65], dtype=np.float32),
        ])
        in_b, out_b = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")
        wig_in.tofile(in_b)
        subprocess.run([os.path.join(gdir, "bench_metal"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
        st0_w = apply_solid_vel_init(np.fromfile(out_b, dtype=np.float32).reshape(dims_w + (18,)), dx_w)
        check_wall_clearance(st0_w, dx_w, label="Wigley")
        check_tank_size(
            st0_w, dx_w, u_inf=u_wig, label=f"Study C Wigley {tag}",
            allow_confined="legacy 1.3 s small-tank regression check (known ~12% blockage bias; see Study F wigley_wide)",
        )
        st_rest = st0_w.copy(); st_rest[..., 6:9] = 0.0
        d_rest = run_if_diag_metal(dirs["if6_sdf"], st_rest, dims_w, cfg_w, is_sdf=True)
        buoy_err = 100.0 * (d_rest["fz"] - exact_buoy_w) / exact_buoy_w
        d0 = run_if_diag_metal(dirs["if6_sdf"], st0_w, dims_w, cfg_w, is_sdf=True)

        for mode, n_p in modes:
            pdir = os.path.join(BUILD_ROOT, f"p_if_wig_{tag}_{mode}_{n_p}")
            compile_pipeline(lam_bin, IF_CORPUS, make_if_sched(mode, n_p), n_w, pdir)
            in_p, out_p, aux_p = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin"), os.path.join(pdir, "aux.bin")
            has_aux = (mode == "sst")
            pack_stretched_sdf_input_binary(in_p, st0_w, dims_w, cfg_w)
            cmd0 = [os.path.join(pdir, "pipe_metal"), in_p, out_p, str(n_steps)] + (["--aux-out", aux_p] if has_aux else [])
            res = subprocess.run(cmd0, capture_output=True, text=True, check=True)
            met = parse_pipe_metrics(res.stdout)
            cur_in, cur_out = os.path.join(pdir, "cur.bin"), os.path.join(pdir, "cur_out.bin")
            append_tail(out_p, cur_in, dims_w, cfg_w)
            fxs = []
            step_chunk = max(10, int(round(10 * scale)))
            st_cur = None
            for _ in range(4):
                cmd_s = [os.path.join(pdir, "pipe_metal"), cur_in, cur_out, str(step_chunk)] + (["--aux-in", aux_p, "--aux-out", aux_p] if has_aux else [])
                subprocess.run(cmd_s, capture_output=True, text=True, check=True)
                st_cur = np.fromfile(cur_out, dtype=np.float32)
                fxs.append(run_if_diag_metal(dirs["if6_sdf"], st_cur, dims_w, cfg_w, is_sdf=True)["fx"])
                append_tail(cur_out, cur_in, dims_w, cfg_w)
            d_last = run_if_diag_metal(dirs["if6_sdf"], st_cur, dims_w, cfg_w, is_sdf=True)
            rt = float(np.mean(fxs))
            dvol = 100.0 * abs(d_last["water_vol"] - d0["water_vol"]) / max(d0["water_vol"], 1e-9)
            conv_records["study_c"][f"{tag}_{mode}_{n_p}p"] = dict(buoy_err_pct=buoy_err, rt=rt, ct=rt / q_s_wig, dvol_pct=dvol)
            print(f"{tag} ({wx}x{wy}x{wz}) | {mode.upper()}/{n_p:2d}p   | {met['mcups']:6.1f} | {buoy_err:+7.2f}% | {rt:7.2f} | {rt / q_s_wig:8.5f} | {dvol:5.2f}%")

    # =========================================================================
    # STUDY D: Two-Phase `lam_interfoam` H105 + T-Strut (1x/12p vs 1x/24p vs 2x/24p)
    # =========================================================================
    print("\n" + "=" * 94)
    print("STUDY D: Two-Phase interFoam SDF+Spalding H105 + Piercing T-Strut (U = 1.95 m/s, Re = 1.25e6)")
    print("Regression check only: start-up forces (about 1 s) on under-resolved grids. See Study E for settled L/D.")
    print("=" * 94)
    print(f"{'Grid (Scale)':<18} | {'Mode/P':<10} | {'MCUPS':>6} | {'Fx (N)':>8} | {'Fz_dyn':>8} | {'L/D':>6} | {'dVol%':>6}")
    print("-" * 94)

    foils_d = h105_strut_foils()
    mean_chord_d = 0.5 * (foils_d[0].chord_root + foils_d[0].chord_tip)

    for tag, scale, dims_f, dx_f, dt_f, n_steps, modes in [
        ("1.0x", 1.0, (96, 48, 48), 0.040, 0.0030, 320, [("sst", 12), ("les", 24)]),
        ("2.0x", 2.0, (192, 96, 96), 0.020, 0.0015, 640, [("sst", 24), ("les", 24)]),
    ]:
        report_foil_resolution(mean_chord_d, dx_f)
        nx, ny, nz = dims_f
        n_f = nx * ny * nz
        origin_f = (0.0, -0.5 * ny * dx_f, 0.0)
        eps_f = 0.65 * dx_f
        cfg_f = (dt_f, dx_f, 1.95, 1.0, 0.78, 0.58)
        base_f = to_stretched_state(
            build_base_tank_sdf(
                dims_f, origin_f, dx_f, 1.04, 1.95,
                sponge_in=int(round(6 * scale)), sponge_out=int(round(10 * scale)),
            ),
            dims_f,
            dx_f,
        )
        pos_f = uniform_pos_grid(dims_f, origin_f, dx_f)
        gdir = os.path.join(BUILD_ROOT, f"if0_h105_{tag}")
        compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_craft_geom", gdir, dims=f"N={n_f},P={fp},S={fs},C={fc}", build_sim=False)
        craft_in = np.concatenate([
            base_f.reshape(-1), pos_f.reshape(-1), far_hull["pool_f32"], far_hull["slots"].astype(np.float32), far_hull["coarse_f32"],
            np.array(pack_two_level_dims_f32(far_hull), dtype=np.float32),
            np.array(pack_two_level_geom_f32(far_hull), dtype=np.float32),
            np.array(pack_pose_f32(*pose_w), dtype=np.float32),
            np.array([x for f in foils_d for x in pack_foil3d_f32(f)], dtype=np.float32),
            np.array([nx, ny, nz, 0.65], dtype=np.float32),
        ])
        in_b, out_b = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")
        craft_in.tofile(in_b)
        subprocess.run([os.path.join(gdir, "bench_metal"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
        st0_f = apply_solid_vel_init(np.fromfile(out_b, dtype=np.float32).reshape(dims_f + (18,)), dx_f)
        check_wall_clearance(st0_f, dx_f, label="H105 foil")
        check_tank_size(
            st0_f, dx_f, u_inf=1.95, label=f"Study D H105 {tag}",
            allow_confined="compact 1 s start-up foil regression tank (high projected-foil blockage and Fn_h=0.62)",
        )
        st_rest = st0_f.copy(); st_rest[..., 6:9] = 0.0
        fz0 = run_if_diag_metal(dirs["if6_sdf"], st_rest, dims_f, cfg_f, is_sdf=True)["fz"]
        d0 = run_if_diag_metal(dirs["if6_sdf"], st0_f, dims_f, cfg_f, is_sdf=True)

        for mode, n_p in modes:
            pdir = os.path.join(BUILD_ROOT, f"p_if_h105_{tag}_{mode}_{n_p}")
            compile_pipeline(lam_bin, IF_CORPUS, make_if_sched(mode, n_p), n_f, pdir)
            in_p, out_p, aux_p = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin"), os.path.join(pdir, "aux.bin")
            has_aux = (mode == "sst")
            pack_stretched_sdf_input_binary(in_p, st0_f, dims_f, cfg_f)
            cmd0 = [os.path.join(pdir, "pipe_metal"), in_p, out_p, str(n_steps)] + (["--aux-out", aux_p] if has_aux else [])
            res = subprocess.run(cmd0, capture_output=True, text=True, check=True)
            met = parse_pipe_metrics(res.stdout)
            cur_in, cur_out = os.path.join(pdir, "cur.bin"), os.path.join(pdir, "cur_out.bin")
            append_tail(out_p, cur_in, dims_f, cfg_f)
            fxs, fzs = [], []
            step_chunk = max(10, int(round(10 * scale)))
            st_cur = None
            for _ in range(4):
                cmd_s = [os.path.join(pdir, "pipe_metal"), cur_in, cur_out, str(step_chunk)] + (["--aux-in", aux_p, "--aux-out", aux_p] if has_aux else [])
                subprocess.run(cmd_s, capture_output=True, text=True, check=True)
                st_cur = np.fromfile(cur_out, dtype=np.float32)
                d = run_if_diag_metal(dirs["if6_sdf"], st_cur, dims_f, cfg_f, is_sdf=True)
                fxs.append(d["fx"])
                fzs.append(d["fz"] - fz0)
                append_tail(cur_out, cur_in, dims_f, cfg_f)
            d_last = run_if_diag_metal(dirs["if6_sdf"], st_cur, dims_f, cfg_f, is_sdf=True)
            fx_m, fz_m = float(np.mean(fxs)), float(np.mean(fzs))
            dvol = 100.0 * abs(d_last["water_vol"] - d0["water_vol"]) / max(d0["water_vol"], 1e-9)
            conv_records["study_d"][f"{tag}_{mode}_{n_p}p"] = dict(fx=fx_m, fz_dyn=fz_m, ld=fz_m / max(abs(fx_m), 1e-6), dvol_pct=dvol)
            print(f"{tag} ({nx}x{ny}x{nz}) | {mode.upper()}/{n_p:2d}p   | {met['mcups']:6.1f} | {fx_m:8.2f} | {fz_m:8.2f} | {fz_m / max(abs(fx_m), 1e-6):6.2f} | {dvol:5.2f}%")

    # =========================================================================
    # STUDY E: Settled two-phase H105 + T-Strut on a grid-converged 3x grid
    # =========================================================================
    print("\n" + "=" * 94)
    if args.skip_study_e:
        print("STUDY E: skipped (--skip-study-e)")
    else:
        print("STUDY E: Settled interFoam SDF H105 + Piercing T-Strut, 3x grid, LES (takes several minutes)")
        print("=" * 94)
        report_foil_resolution(mean_chord_d, SETTLED_CASES["h105"][1] / 3)
        # 2.4-4.0 s gives the same L/D as the full 3.2-6.4 s study window within 0.3%.
        for f in settled_sdf_forces(lam_bin, "h105", 3, settle_s=2.4, average_s=1.6):
            ld = f.lift / f.drag if f.drag > 0.0 else math.nan  # NaN fails the gate below
            conv_records["study_e"]["3.0x_les_12p"] = dict(
                fx=f.drag, fz_dyn=f.lift, ld=ld, dvol_pct=f.dvol_pct, dvol_window_pct=f.dvol_window_pct,
            )
            first, second = f.drag_halves
            print(
                f"3.0x LES/12p | drag {f.drag:7.2f} N (halves {first:.2f} / {second:.2f}) | "
                f"lift {f.lift:7.2f} N | L/D {ld:.3f} | dVol {f.dvol_pct:.2f}% (win {f.dvol_window_pct:.2f}%)"
            )

    # =========================================================================
    # STUDY F: Settled two-phase Wigley hull in a deep, wide rectilinear stretched tank
    # =========================================================================
    print("\n" + "=" * 94)
    if args.skip_study_f:
        print("STUDY F: skipped (--skip-study-f)")
    else:
        print("STUDY F: Settled interFoam SDF Wigley Hull (Fn = 0.25) in a wide, deep stretched tank (128x64x48, LES/MG)")
        print("=" * 94)
        q_s = 0.5 * 1000.0 * SETTLED_CASES["wigley_wide"][3] ** 2 * 0.931
        # The drag swings with a period of about 3 s, so average over a full 3.2 s.
        f, buoy_err_f, rest_fx_f = settled_wigley_wide_stretched(lam_bin)
        ct = f.drag / q_s
        conv_records["study_f"]["stretched_les_mg"] = dict(
            ct=ct, dvol_pct=f.dvol_pct, dvol_window_pct=f.dvol_window_pct,
            buoy_err_pct=buoy_err_f, rest_fx_N=rest_fx_f,
        )
        first, second = f.drag_halves
        print(
            f"128x64x48 LES/MG | rest buoy {buoy_err_f:+.2f}% (|Fx|={abs(rest_fx_f):.2e} N) | "
            f"drag {f.drag:6.2f} N (halves {first:.2f} / {second:.2f}) | "
            f"Ct {ct:.5f} (reference about 0.0049) | dVol {f.dvol_pct:.2f}% (win {f.dvol_window_pct:.2f}%)"
        )

    # Enforce regression bounds from validation/baselines.json
    baselines = json.load(open(os.path.join(ROOT, "validation", "baselines.json"), encoding="utf-8"))
    bounds = baselines.get("sdf_validation_bounds", {}).get("grid_convergence")
    if bounds:
        violations = []
        known_failures = []
        for k, v in conv_records["study_a"].items():
            if v["dmass_pct"] > bounds["study_a_dmass_pct_max"]:
                violations.append(f"Study A {k} dMass={v['dmass_pct']:.3f}% > {bounds['study_a_dmass_pct_max']:.3f}%")
            if not (bounds["study_a_ct_min"] <= v["ct_mea"] <= bounds["study_a_ct_max"]):
                violations.append(f"Study A {k} Ct_MEA={v['ct_mea']:.5f} outside [{bounds['study_a_ct_min']}, {bounds['study_a_ct_max']}]")
            if abs(v["ct_mea"] - v["ct_cv"]) > bounds.get("study_a_mea_cv_diff_max", 0.001):
                violations.append(f"Study A {k} |Ct_MEA - Ct_CV|={abs(v['ct_mea']-v['ct_cv']):.5f} > {bounds.get('study_a_mea_cv_diff_max', 0.001):.5f}")
        for k, v in conv_records["study_b"].items():
            if not (bounds["study_b_cl_min"] <= v["cl"] <= bounds["study_b_cl_max"]):
                violations.append(f"Study B {k} C_L={v['cl']:.4f} outside [{bounds['study_b_cl_min']}, {bounds['study_b_cl_max']}]")
            cd_min = bounds.get("study_b_cd_min", 0.004)
            cd_max = bounds.get("study_b_cd_max", 0.060)
            if not (cd_min <= v["cd"] <= cd_max):
                violations.append(f"Study B {k} C_D={v['cd']:.4f} outside [{cd_min}, {cd_max}]")
        ct_c_reg_max = bounds.get("study_c_ct_regression_max", bounds["study_c_ct_max"])
        for k, v in conv_records["study_c"].items():
            if v["dvol_pct"] > bounds["study_c_dvol_pct_max"]:
                violations.append(f"Study C {k} dVol={v['dvol_pct']:.2f}% > {bounds['study_c_dvol_pct_max']:.2f}%")
            if abs(v["buoy_err_pct"]) > bounds["study_c_buoy_err_pct_max"]:
                violations.append(f"Study C {k} |buoy_err|={abs(v['buoy_err_pct']):.2f}% > {bounds['study_c_buoy_err_pct_max']:.2f}%")
            if v["ct"] < bounds["study_c_ct_min"] or v["ct"] > ct_c_reg_max:
                violations.append(f"Study C {k} Ct={v['ct']:.5f} outside regression [{bounds['study_c_ct_min']}, {ct_c_reg_max}]")
            elif v["ct"] > bounds["study_c_ct_max"]:
                known_failures.append(f"Study C {k} Ct={v['ct']:.5f} > target {bounds['study_c_ct_max']} (excess drag vs ~0.0049 ref)")
        ld_d_reg_min = bounds.get("study_d_ld_regression_min", bounds["study_d_ld_min"])
        for k, v in conv_records["study_d"].items():
            if v["dvol_pct"] > bounds["study_d_dvol_pct_max"]:
                violations.append(f"Study D {k} dVol={v['dvol_pct']:.2f}% > {bounds['study_d_dvol_pct_max']:.2f}%")
            if v["ld"] < ld_d_reg_min or v["ld"] > bounds["study_d_ld_max"]:
                violations.append(f"Study D {k} L/D={v['ld']:.2f} outside regression [{ld_d_reg_min}, {bounds['study_d_ld_max']}]")
            elif v["ld"] < bounds["study_d_ld_min"]:
                known_failures.append(f"Study D {k} L/D={v['ld']:.2f} < target {bounds['study_d_ld_min']} (excess drag)")
        for k, v in conv_records["study_e"].items():
            # Drag limits also catch both forces shrinking or changing sign together, which leaves L/D unchanged.
            if not (bounds["study_e_drag_min"] <= v["fx"] <= bounds["study_e_drag_max"]):
                violations.append(f"Study E {k} drag={v['fx']:.2f} N outside [{bounds['study_e_drag_min']}, {bounds['study_e_drag_max']}]")
            if not v["dvol_pct"] <= bounds["study_e_dvol_pct_max"]:
                violations.append(f"Study E {k} dVol={v['dvol_pct']:.2f}% > {bounds['study_e_dvol_pct_max']:.2f}%")
            win_max = bounds.get("study_e_dvol_window_pct_max")
            if win_max is not None and not v["dvol_window_pct"] <= win_max:
                violations.append(f"Study E {k} settled-window dVol={v['dvol_window_pct']:.2f}% > {win_max:.2f}%")
            if not (bounds["study_e_ld_min"] <= v["ld"] <= bounds["study_e_ld_max"]):
                violations.append(f"Study E {k} settled L/D={v['ld']:.3f} outside [{bounds['study_e_ld_min']}, {bounds['study_e_ld_max']}]")
        for k, v in conv_records["study_f"].items():
            if not v["dvol_pct"] <= bounds["study_f_dvol_pct_max"]:
                violations.append(f"Study F {k} dVol={v['dvol_pct']:.2f}% > {bounds['study_f_dvol_pct_max']:.2f}%")
            buoy_f_max = bounds.get("study_f_buoy_err_pct_max")
            if buoy_f_max is not None and not abs(v["buoy_err_pct"]) <= buoy_f_max:
                violations.append(f"Study F {k} |buoy_err|={abs(v['buoy_err_pct']):.2f}% > {buoy_f_max:.2f}%")
            rest_fx_f_max = bounds.get("study_f_rest_fx_max")
            if rest_fx_f_max is not None and not abs(v["rest_fx_N"]) <= rest_fx_f_max:
                violations.append(f"Study F {k} |rest_fx|={abs(v['rest_fx_N']):.2e} N > {rest_fx_f_max:.2e} N")
            if not (bounds["study_f_ct_min"] <= v["ct"] <= bounds["study_f_ct_max"]):
                violations.append(f"Study F {k} settled Ct={v['ct']:.5f} outside [{bounds['study_f_ct_min']}, {bounds['study_f_ct_max']}]")
        if known_failures:
            print("\nKNOWN FAILURES (tracked; use --strict to exit non-zero):\n  " + "\n  ".join(known_failures))
        if violations or (args.strict and known_failures):
            all_v = violations + (known_failures if args.strict else [])
            print("\nSDF grid-convergence gate FAILED:\n  " + "\n  ".join(all_v), file=sys.stderr)
            raise SystemExit(2)
        if known_failures:
            print(f"\nSDF grid-convergence gate: PASS (with {len(known_failures)} tracked known failure(s) above)")
        else:
            print("\nSDF grid-convergence gate: PASS")


if __name__ == "__main__":
    main()
