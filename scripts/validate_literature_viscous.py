#!/usr/bin/env python3
"""
Expanded Viscous & Seakeeping Empirical Literature Validation Suite (Metal GPU).

Validates `lam_interfoam` (3D Two-Phase VOF + Single-Phase SDF Cut-Cell + Spalding Wall Law,
SA URANS & Vreman LES) and `lam_seakeeping` (3D Two-Phase 2-DOF Regular Head-Wave VOF) against
our newly harvested primary towing-tank datasets:

  [suboff]      DARPA SUBOFF AFF-1 bare hull (Liu & Huang 1998 Table 14, DTMB Model 5470):
                Single-phase 100%-water `lam_interfoam` SDF SA, LES & SST at 5.92, 11.85, 17.99 kt.
  [interfoam]   3D Two-Phase VOF SDF + Spalding on 6 baked hull SDF bricks (open-water stretched grid):
                Series 60 Cb=0.60 (Fn=0.28, 0.316), DSYHS Sysser 01 (Fn=0.30, 0.40),
                KCS (Fn=0.260), DTC (Fn=0.218), KVLCC2 (Fn=0.142), Fridsma Model A (V/sqrt(L)=4).
  [wet_transom] Wet-to-dry transom resistance across R/V Athena Model 5365 (Fn=0.25, 0.29, 0.36 wet,
                0.43 transitional, 0.62, 0.72 dry), Southampton NPL Model 4b (Fn=0.30 wet,
                0.45 transitional, 0.60, 0.80 dry), and DTMB 5415 (Fn=0.28 wet, 0.41 dry).
  [wadlin]      Wadlin et al. (1955, NACA Report 1232) NACA 641A412 finite-submergence hydrofoil:
                Two-phase free-surface `lam_interfoam` SDF lift-loss curve vs submergence h/c.
  [seakeeping]  3D Two-Phase 2-DOF Regular Head-Wave `lam_seakeeping` on Metal GPU:
                - KCS Case 2.10 (T2015 FORCE EFD: C0 calm + C2, C3, C4, C5 head waves)
                - ITTC S-175 Container Ship (1:50 model, Fn=0.275, lambda/L = 1.0, 1.2, 1.5)
                - Fridsma (1969) Model A Planing Hull (Table 2 Config A: lambda/L = 2.0, 3.0, 4.0)

Usage:
  python3 scripts/validate_literature_viscous.py --only suboff,interfoam,wet_transom,wadlin
  python3 scripts/validate_literature_viscous.py --only seakeeping
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_lam_interfoam import pack_sdf_input_binary
from hull_sdf_baker import bake_two_level_brick
from lam_cache import compute_source_digest, user_work_dir, verify_work_digest, write_work_digest
from lam_cli import find_lam_bin
from lam_sim import _clang_cmd, compile_kernel, compile_kernel_modules, compile_pipeline, parse_fault_bits, parse_schedule
from lbm_sdf_py import euler_to_quat
from run_interfoam_dambreak import parse_pipe_metrics
from sdf_brick_py import build_two_level_brick_py, read_two_level_brick_laminate
from sdf_foil_py import Foil3D
from stretched_grid import make_stretched_axis, make_stretched_grid_3d
from validate_interfoam_sdf import (
    CORPUS as IF_CORPUS,
    INACTIVE_FOIL,
    SCHED_SDF_LES,
    SCHED_SDF_SA,
    append_tail,
    apply_solid_vel_init,
    build_base_tank_sdf,
    far_away_hull,
    pack_foil3d_f32,
    pack_pose_f32,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
    run_diag_metal,
)

LIT_DIR = os.path.join(ROOT, "validation", "literature")
BRICKS_DIR = os.path.join(ROOT, "validation", "bricks")
G = 9.80665

# Closures the uniform-grid SUBOFF suite runs. SA and LES are the attached-flow baselines; SST is the
# closure AGENTS.md names as preferred for viscous hulls. The surface-hull and SWATH suites run their
# own four closures (SA, LES, SST, SST + PLIC) on stretched grids.
_SP_TAIL = "if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_mg:1,if5_sdf_vel_correct:1"
SINGLE_PHASE_VARIANTS = (
    ("SA", f"if2_sdf_mom_sa_predict:1,{_SP_TAIL}"),
    ("LES", f"if2_sdf_mom_les_predict:1,{_SP_TAIL}"),
    ("SST", f"if2_sdf_mom_sst_predict:1,{_SP_TAIL}"),
)


def settle_and_sample_fx(pdir: str, ddir: str, st0: np.ndarray, dims: tuple, cfg: tuple, n_spin: int, n_samples: int = 4, chunk: int = 10) -> dict:
    """Spin up for `n_spin` steps, then average hull `Fx` over `n_samples` chunks of `chunk` steps.

    The persistent `(k, omega)` buffer is checkpointed across pipe invocations (`--aux-in` /
    `--aux-out`), so SST is not cold-restarted between sampling chunks; closures without an
    auxiliary buffer ignore the flags. A runtime fault or non-finite state is returned as
    `{"error": ...}` instead of raised, so one diverging closure does not hide the others.
    """
    pipe = os.path.join(pdir, "pipe_metal")
    ip, op = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
    cur_in, cur_out = os.path.join(pdir, "cur.bin"), os.path.join(pdir, "cur_out.bin")
    aux_cur, aux_nxt = os.path.join(pdir, "aux_cur.bin"), os.path.join(pdir, "aux_nxt.bin")
    pack_sdf_input_binary(ip, st0.reshape(-1).tolist(), dims, cfg)
    try:
        r_run = subprocess.run([pipe, ip, op, str(n_spin), "--aux-out", aux_cur], capture_output=True, text=True, check=True)
        parse_fault_bits(r_run.stdout, "spin-up")
        met = parse_pipe_metrics(r_run.stdout)
        append_tail(op, cur_in, dims, cfg)
        fxs, fx_vs, d_last = [], [], None
        for _ in range(n_samples):
            r_chunk = subprocess.run([pipe, cur_in, cur_out, str(chunk), "--aux-in", aux_cur, "--aux-out", aux_nxt], capture_output=True, text=True, check=True)
            parse_fault_bits(r_chunk.stdout, "sample")
            os.replace(aux_nxt, aux_cur)
            st_cur = np.fromfile(cur_out, dtype=np.float32)
            if not np.all(np.isfinite(st_cur)):
                raise RuntimeError("non-finite state")
            d_last = run_diag_metal(ddir, st_cur, dims, cfg, is_sdf=True)
            if not math.isfinite(d_last["fx"]):
                raise RuntimeError(f"non-finite fx: {d_last['fx']}")
            fxs.append(d_last["fx"])
            st_v = st_cur.reshape(dims + (15,)).copy()
            st_v[..., 9] = 0.0
            st_v[..., 2] = 0.0
            d_visc = run_diag_metal(ddir, st_v, dims, cfg, is_sdf=True)
            fx_vs.append(float(d_visc["fx"]))
            append_tail(cur_out, cur_in, dims, cfg)
        fx_v = float(np.mean(fx_vs))
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or e.stdout or "").strip().splitlines()[-1:] or [""]
        return {"error": f"pipeline exited {e.returncode}: {tail[0][:160]}"}
    except RuntimeError as e:
        return {"error": str(e).splitlines()[0][:160]}
    fx_mean = float(np.mean(fxs))
    return {
        "fx": fx_mean,
        "fx_v": fx_v,
        "fx_p": fx_mean - fx_v,
        "mcups": met["mcups"],
        "ms_per_step": met["ms_per_step"],
        "diag": d_last,
    }


def load_lit(name: str) -> dict:
    with open(os.path.join(LIT_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def ittc57_cf(re_l: float) -> float:
    return 0.075 / ((math.log10(max(re_l, 1e3)) - 2.0) ** 2)


# =============================================================================
# 6a. DARPA SUBOFF AFF-1 Single-Phase Viscous Drag (`lam_interfoam` SDF SA & LES)
# =============================================================================

def suboff_radius_m(x_m: np.ndarray) -> np.ndarray:
    """Exact Groves et al. (1989) Table 1 axisymmetric bare-hull radius r(x) in metres (0 <= x <= 4.3561 m)."""
    ft = 0.3048
    x = np.asarray(x_m, dtype=np.float64) / ft  # in feet, 0 at nose, 14.291667 at tail
    rmax = 5.0 / 6.0
    r = np.zeros_like(x)
    # 1. Forebody: 0 <= x <= 3.333333 ft
    m1 = (x >= 0.0) & (x <= 10.0 / 3.0)
    if np.any(m1):
        xm = x[m1]
        t = 0.3 * xm - 1.0
        val = (
            1.126395101 * xm * (t ** 4)
            + 0.442874707 * (xm ** 2) * (t ** 3)
            + 1.0 - (t ** 4) * (1.2 * xm + 1.0)
        )
        r[m1] = rmax * (np.maximum(val, 0.0) ** (1.0 / 2.1))
    # 2. Parallel midbody: 3.333333 < x <= 10.645833 ft
    m2 = (x > 10.0 / 3.0) & (x <= 10.6458333333)
    r[m2] = rmax
    # 3. Afterbody: 10.645833 < x <= 13.979167 ft
    m3 = (x > 10.6458333333) & (x <= 13.9791666667)
    if np.any(m3):
        xi = (13.9791666667 - x[m3]) / (10.0 / 3.0)
        r_h = 0.1175
        k0 = 10.0
        k1 = 44.6244
        r[m3] = rmax * np.sqrt(
            np.maximum(
                r_h ** 2
                + r_h * k0 * (xi ** 2)
                + (20.0 - 20.0 * r_h ** 2 - 4.0 * r_h * k0 - (1.0 / 3.0) * k1) * (xi ** 3)
                + (-45.0 + 45.0 * r_h ** 2 + 6.0 * r_h * k0 + k1) * (xi ** 4)
                + (36.0 - 36.0 * r_h ** 2 - 4.0 * r_h * k0 - k1) * (xi ** 5)
                + (-10.0 + 10.0 * r_h ** 2 + r_h * k0 + (1.0 / 3.0) * k1) * (xi ** 6),
                0.0,
            )
        )
    # 4. Afterbody cap: 13.979167 < x <= 14.291667 ft
    m4 = (x > 13.9791666667) & (x <= 14.2916666667)
    if np.any(m4):
        s = (x[m4] - 13.9791666667) / 0.3125
        r[m4] = rmax * 0.1175 * np.sqrt(np.maximum(1.0 - s * s, 0.0))
    return r * ft


def bake_suboff_brick(h: float = 0.016) -> dict:
    """Build exact analytical two-level SDF brick for DARPA SUBOFF AFF-1 centered at x in [0, 4.3561], axis y=0, z=0."""
    L = 4.3561
    Rmax = 0.2540
    xs_prof = np.linspace(0.0, L, 801)
    rs_prof = suboff_radius_m(xs_prof)

    class SuboffAnalytic:
        def __init__(self):
            self.box = ((0.0, 0.0, -Rmax), (L, Rmax, Rmax))

        def signed_distance(self, pts: np.ndarray, **kwargs) -> np.ndarray:
            px = pts[:, 0]
            pr = np.sqrt(pts[:, 1] ** 2 + pts[:, 2] ** 2)
            # Distance to 2D profile curve (xs_prof, rs_prof) in (x, r) half-plane
            # Use vectorized chunked exact distance to profile segments!
            n = len(px)
            out = np.empty(n, dtype=np.float64)
            ax, ar = xs_prof[:-1], rs_prof[:-1]
            bx, br = xs_prof[1:], rs_prof[1:]
            dx_s, dr_s = bx - ax, br - ar
            len2 = dx_s * dx_s + dr_s * dr_s + 1e-24
            r_interp = np.interp(px, xs_prof, rs_prof, left=0.0, right=0.0)
            inside = (px >= 0.0) & (px <= L) & (pr <= r_interp)
            for s0 in range(0, n, 4096):
                s1 = min(n, s0 + 4096)
                qx = px[s0:s1, None]
                qr = pr[s0:s1, None]
                t = np.clip(((qx - ax) * dx_s + (qr - ar) * dr_s) / len2, 0.0, 1.0)
                ex = qx - (ax + t * dx_s)
                er = qr - (ar + t * dr_s)
                d = np.sqrt(np.min(ex * ex + er * er, axis=1))
                out[s0:s1] = np.where(inside[s0:s1], -d, d)
            return out

    return bake_two_level_brick(SuboffAnalytic(), h=h, coarse_factor=2)


def run_suboff_suite(lam_bin: str, work_dir: str) -> dict:
    print("\n" + "=" * 78)
    print("SUITE 6a: DARPA SUBOFF AFF-1 SINGLE-PHASE VISCOUS DRAG (`lam_interfoam` Metal GPU)")
    print("=" * 78)
    sub = load_lit("darpa_suboff.json")
    L = sub["bare_hull_particulars"]["L_total_m"]
    S_ref = sub["bare_hull_particulars"]["wetted_surface_m2"]
    V_ref = sub["bare_hull_particulars"]["volume_m3"]
    efd_pts = sub["table14_dtmb_tow_tank_resistance"]["AFF1_bare_hull"]["points"]

    t0 = time.perf_counter()
    bk = bake_suboff_brick(h=0.016)
    print(f"  Baked analytical SUBOFF AFF-1 SDF brick in {time.perf_counter() - t0:.1f}s: fine={bk['fine_dims']}")

    # Full-span single-phase closed tunnel: 144 x 40 x 40 = 230,400 cells, y in [-1.1, +1.1], z in [-1.1, +1.1]
    dx = 0.055
    dims = (144, 40, 40)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    origin = (-1.50, -0.5 * ny * dx, -0.5 * nz * dx)
    eps = 0.65 * dx
    pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)

    sdir = os.path.join(work_dir, "suboff_sp")
    ddir = os.path.join(sdir, "if6")
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])
    gdir = os.path.join(sdir, "if0_full")
    pdirs = {tag: os.path.join(sdir, f"pipe_{tag.lower()}_full") for tag, _ in SINGLE_PHASE_VARIANTS}
    compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_two_phase_forces", ddir, dims="N=1", allow_cli_dims=True)
    compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_two_level_geom", gdir, dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False)
    for tag, sched in SINGLE_PHASE_VARIANTS:
        compile_pipeline(lam_bin, IF_CORPUS, sched, n_cells, pdirs[tag])

    # Check rest buoyancy & rest Fx first
    base_0 = build_base_tank_sdf(dims, origin, dx, z_ref=100.0, u_inf=0.0)
    base_0[:, :, -1, 3] = -1.0  # rigid top wall for single-phase closed tunnel
    in_0 = np.concatenate([
        base_0.reshape(-1), bk["pool_f32"], bk["slots"].astype(np.float32), bk["coarse_f32"],
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32),
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32),
        np.array(pack_pose_f32(*pose), dtype=np.float32),
        np.array([nx, ny, nz, *origin, dx, eps], dtype=np.float32),
    ])
    in_b, out_b = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")
    in_0.tofile(in_b)
    subprocess.run([os.path.join(gdir, "bench_metal"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
    st_rest = apply_solid_vel_init(np.fromfile(out_b, dtype=np.float32).reshape(dims + (15,)), dx)
    d_rest = run_diag_metal(ddir, st_rest, dims, (0.002, dx, 0.0, 0.0, 0.78, 0.58), is_sdf=True)
    exact_buoy = 1000.0 * 9.81 * V_ref
    print(f"  Rest check ({dims}, dx={dx*1e3:.0f}mm): Buoy={d_rest['fz']:.1f} N vs exact {exact_buoy:.1f} N ({(d_rest['fz']-exact_buoy)/exact_buoy:+.2%}), Fx_rest={d_rest['fx']:+.3e} N")

    # Run 3 DTMB speeds: 5.92 kt, 11.85 kt, 17.99 kt
    selected = [efd_pts[0], efd_pts[2], efd_pts[-1]]
    rows = []
    for pt in selected:
        U = pt["U_m_s"]
        r_efd = pt["R_N"]
        dt = 0.28 * dx / U
        cfg = (dt, dx, U, 0.0, 0.78, 0.58)
        base_st = build_base_tank_sdf(dims, origin, dx, z_ref=100.0, u_inf=U)
        base_st[:, :, -1, 3] = -1.0  # rigid top wall
        arr_in = np.concatenate([
            base_st.reshape(-1), bk["pool_f32"], bk["slots"].astype(np.float32), bk["coarse_f32"],
            np.array(pack_two_level_dims_f32(bk), dtype=np.float32),
            np.array(pack_two_level_geom_f32(bk), dtype=np.float32),
            np.array(pack_pose_f32(*pose), dtype=np.float32),
            np.array([nx, ny, nz, *origin, dx, eps], dtype=np.float32),
        ])
        arr_in.tofile(in_b)
        subprocess.run([os.path.join(gdir, "bench_metal"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
        st0 = apply_solid_vel_init(np.fromfile(out_b, dtype=np.float32).reshape(dims + (15,)), dx)

        res_speed = {"speed_kn": pt["speed_kn"], "U_m_s": U, "R_efd_N": r_efd, "CT_efd_e3": r_efd / (0.5 * 999.0 * U * U * S_ref) * 1e3}
        parts = []
        for tag, _ in SINGLE_PHASE_VARIANTS:
            run = settle_and_sample_fx(pdirs[tag], ddir, st0, dims, cfg, n_spin=450)  # ~1.6 hull lengths flow-through
            if "error" in run:
                res_speed[f"error_{tag}"] = run["error"]
                parts.append(f"{tag}=FAILED ({run['error']})")
                continue
            fx_mean = run["fx"]
            fx_p = run["fx_p"]
            fx_v = run["fx_v"]
            qS = 0.5 * 1000.0 * U * U * S_ref
            res_speed[f"R_{tag}_N"] = fx_mean
            res_speed[f"R_p_{tag}_N"] = fx_p
            res_speed[f"R_v_{tag}_N"] = fx_v
            res_speed[f"CT_{tag}_e3"] = fx_mean / qS * 1e3
            res_speed[f"CT_p_{tag}_e3"] = fx_p / qS * 1e3
            res_speed[f"CT_v_{tag}_e3"] = fx_v / qS * 1e3
            res_speed[f"rel_{tag}"] = (fx_mean - r_efd) / r_efd
            res_speed[f"mcups_{tag}"] = run["mcups"]
            parts.append(f"{tag}={fx_mean:6.1f} N [p={fx_p:5.1f}+v={fx_v:5.1f}] ({res_speed[f'rel_{tag}']:+.1%}, {run['mcups']:.0f} MCUPS)")
        print(f"  V={pt['speed_kn']:5.2f} kt (U={U:.2f} m/s, EFD={r_efd:6.1f} N, CT={res_speed['CT_efd_e3']:.3f}e-3): " + " | ".join(parts), flush=True)
        rows.append(res_speed)
    return {"rest_buoy_N": d_rest["fz"], "rest_buoy_exact_N": exact_buoy, "rest_fx_N": d_rest["fx"], "speeds": rows}


# =============================================================================
# 6b & 6b-transom. Open-Water Stretched 3D Two-Phase VOF SDF + Spalding (`lam_interfoam`)
# =============================================================================

def _build_open_water_hull_grid(
    nx: int,
    ny: int,
    nz: int,
    L: float,
    B: float,
    T: float,
    U: float,
    x_lo_hull: float = -0.05,
    x_hi_hull: float = 1.06,
):
    """Open-water stretched grid: uniform dx on hull, Kelvin-reflection-free width, and Fnh <= 0.48 depth."""
    n_lo, n_hi = 20, 24
    n_fine = nx - (n_lo + n_hi)
    hx = (x_hi_hull - x_lo_hull) * L / float(n_fine)
    cx, wx, fx = make_stretched_axis(
        nx, x_lo_hull * L, x_hi_hull * L, hx,
        n_lo=n_lo, n_hi=n_hi, max_ratio=1.20,
    )
    hy = B / 16.0
    y_tgt = max(5.0 * B, 0.75 * L)
    cy, wy, fy = make_stretched_axis(
        ny, -0.5625 * B, 0.5625 * B, hy,
        lo_target=-y_tgt, hi_target=y_tgt, max_ratio=1.23, snap_face=0.0,
    )
    hz = T / 8.0
    h_tgt = max(8.5 * T, 0.65 * L, (U ** 2) / (0.38 ** 2 * G))
    cz, wz, fz = make_stretched_axis(
        nz, -1.125 * T, 0.375 * T, hz, n_hi=6,
        lo_target=-h_tgt, hi_target=max(2.0 * T, 0.10 * L), max_ratio=1.26, snap_face=0.0,
    )
    pos, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)
    return (cx, wx, fx), (cy, wy, fy), (cz, wz, fz), pos, dxyz


def _build_open_water_if_base_s(pos: np.ndarray, dxyz: np.ndarray, L: float, u_inf: float) -> np.ndarray:
    """Physical-coordinate cubic wave-absorbing far-field sponge (0.65 * s^3 outside [-1.3 L, +2.5 L])."""
    nx, ny, nz, _ = pos.shape
    cells = np.zeros((nx, ny, nz, 18), dtype=np.float32)
    z = pos[..., 2].astype(np.float64)
    dz = dxyz[..., 2].astype(np.float64)
    alpha = np.clip(0.5 - z / np.maximum(dz, 1e-6), 0.0, 1.0)

    x_sp_in = -1.30 * L
    x_sp_out = 2.50 * L
    bc_x = np.zeros(nx, dtype=np.float64)
    cx_1d = pos[:, 0, 0, 0].astype(np.float64)
    for i in range(nx):
        if cx_1d[i] < x_sp_in:
            s = (x_sp_in - cx_1d[i]) / max(x_sp_in - cx_1d[0], 1e-6)
            bc_x[i] = 0.65 * (s ** 3)
        elif cx_1d[i] > x_sp_out:
            s = (cx_1d[i] - x_sp_out) / max(cx_1d[-1] - x_sp_out, 1e-6)
            bc_x[i] = 0.65 * (s ** 3)
    bc = np.broadcast_to(bc_x[:, None, None], (nx, ny, nz)).copy()
    bc[:, 0, :] = -1.0
    bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    bc[:, 1:-1, -1] = -2.0
    fl = bc > -0.5
    cells[..., 0] = np.where(fl, alpha, 0.0)
    cells[..., 1] = np.where(fl, 1.0e-5, 0.0)
    cells[..., 2] = 9.81 * z
    cells[..., 3] = bc
    cells[..., 4] = 10.0
    cells[..., 6] = np.where(fl | (bc < -1.75), u_inf, 0.0)
    cells[..., 12:15] = 1.0
    cells[..., 15:18] = dxyz
    return cells


def _run_stretched_hull_cases(lam_bin: str, work_dir: str, cases: list[dict]) -> dict:
    """Shared open-water 128x48x40 stretched VOF hull runner across SA, LES, SST, and SST_PLIC."""
    dims = (128, 48, 40)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    if_scell_floats = 18

    idir = os.path.join(work_dir, f"if_hulls_stretched_{nx}x{ny}x{nz}")
    ddir = os.path.join(idir, "if6_s")
    pdir_init = os.path.join(idir, "pipe_init_s")
    pdir_sa = os.path.join(idir, "pipe_sa_s")
    pdir_les = os.path.join(idir, "pipe_les_s")
    pdir_sst = os.path.join(idir, "pipe_sst_s")
    pdir_sst_plic = os.path.join(idir, "pipe_sst_plic_s")
    sched_init = "if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vel_correct:1"
    sched_sa = "if2_sdf_stretched_mom_sa_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vof_vel_step:1"
    sched_les = "if2_sdf_stretched_mom_les_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vof_vel_step:1"
    sched_sst = "if2_sdf_stretched_mom_sst_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vof_vel_step:1"
    sched_sst_plic = "if2_sdf_stretched_mom_sst_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_plic_vof_vel_step:1"
    os.makedirs(idir, exist_ok=True)
    if_digest = compute_source_digest(
        lam_bin, IF_CORPUS,
        f"if_hulls_s:{nx}x{ny}x{nz}:{sched_init}:{sched_sa}:{sched_les}:{sched_sst}:{sched_sst_plic}",
    )
    need_pipes = True
    if all(os.path.isfile(p) for p in (
        os.path.join(ddir, "bench_metal"),
        os.path.join(pdir_init, "pipe_metal"),
        os.path.join(pdir_sa, "pipe_metal"),
        os.path.join(pdir_les, "pipe_metal"),
        os.path.join(pdir_sst, "pipe_metal"),
        os.path.join(pdir_sst_plic, "pipe_metal"),
    )):
        try:
            verify_work_digest(idir, if_digest, context="if_hulls_s")
            need_pipes = False
        except Exception:
            need_pipes = True
    if need_pipes:
        compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces", ddir, dims=f"N={n_cells}", build_sim=False)
        compile_pipeline(lam_bin, IF_CORPUS, sched_init, n_cells, pdir_init)
        compile_pipeline(lam_bin, IF_CORPUS, sched_sa, n_cells, pdir_sa)
        compile_pipeline(lam_bin, IF_CORPUS, sched_les, n_cells, pdir_les)
        compile_pipeline(lam_bin, IF_CORPUS, sched_sst, n_cells, pdir_sst)
        compile_pipeline(lam_bin, IF_CORPUS, sched_sst_plic, n_cells, pdir_sst_plic)
        write_work_digest(idir, if_digest, context="if_hulls_s")
    diag_bin = os.path.join(ddir, "bench_metal")

    def _pack_if_tail_s(cfg6: tuple[float, ...]) -> np.ndarray:
        return np.array([float(nx), float(ny), float(nz), *[float(v) for v in cfg6]], dtype=np.float32)

    def _run_if6_s(st: np.ndarray, cfg6: tuple[float, ...], tag_s: str) -> dict:
        ip_d = os.path.join(idir, f"diag_{tag_s}_in.bin")
        op_d = os.path.join(idir, f"diag_{tag_s}_out.bin")
        with open(ip_d, "wb") as f:
            st.astype(np.float32).ravel().tofile(f)
            _pack_if_tail_s(cfg6).tofile(f)
        subprocess.run([diag_bin, ip_d, op_d, "1"], capture_output=True, text=True, check=True)
        vals = np.fromfile(op_d, dtype=np.float32)
        return {"water_vol": float(vals[0]), "fx": float(vals[4]), "fz": float(vals[5])}

    def _rasterize(gdir: str, base_cells: np.ndarray, pos: np.ndarray, bk: dict, pose: tuple) -> np.ndarray:
        in_b, out_b = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")
        with open(in_b, "wb") as f:
            base_cells.ravel().tofile(f)
            pos.ravel().tofile(f)
            bk["pool_f32"].tofile(f)
            bk["slots"].astype(np.float32).tofile(f)
            bk["coarse_f32"].tofile(f)
            np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
            np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
            np.array(pack_pose_f32(*pose), dtype=np.float32).tofile(f)
            np.array([nx, ny, nz, 0.65], dtype=np.float32).tofile(f)
        subprocess.run([os.path.join(gdir, "bench_metal"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
        return np.fromfile(out_b, dtype=np.float32).reshape((nx, ny, nz, if_scell_floats))

    results = {}
    if0_cache: dict[tuple[int, int, int], str] = {}
    for spec in cases:
        label = spec["label"]
        bname = spec["brick"]
        L, B, T = spec["L"], spec["B"], spec["T"]
        S_wet, V_ref, U, r_efd = spec["S_wet"], spec["V_ref"], spec["U"], spec["R_efd_N"]
        pitch_deg = spec.get("pitch_deg", 0.0)
        z_shift = spec.get("z_shift", 0.0)
        z_static = spec.get("z_static", 0.0)
        bx0 = spec.get("bx0", 0.5 * L)
        cg_x = spec.get("cg_x", 0.5 * L)
        x_lo_h = spec.get("x_lo_h", -0.05)
        x_hi_h = spec.get("x_hi_h", 1.06)

        bk = read_two_level_brick_laminate(os.path.join(BRICKS_DIR, bname))
        bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])
        key = (bp, bs, bc_len)
        if key not in if0_cache:
            gdir = os.path.join(idir, f"if0_s_{bp}_{bs}_{bc_len}")
            g_dig = compute_source_digest(lam_bin, IF_CORPUS, f"if0_s:{n_cells}:{bp}:{bs}:{bc_len}")
            need_g = True
            if os.path.isfile(os.path.join(gdir, "bench_metal")):
                try:
                    verify_work_digest(gdir, g_dig, context="if0_s")
                    need_g = False
                except Exception:
                    need_g = True
            if need_g:
                compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_geom", gdir, dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False)
                write_work_digest(gdir, g_dig, context="if0_s")
            if0_cache[key] = gdir
        gdir = if0_cache[key]

        (cx, wx, fx), (cy, wy, fy), (cz, wz, fz), pos, dxyz = _build_open_water_hull_grid(nx, ny, nz, L, B, T, U, x_lo_h, x_hi_h)
        dx_ref = float(np.cbrt(wx.min() * wy.min() * wz.min()))
        dt = min(0.30 * float(wx.min()) / U, 0.50 * float(min(wy.min(), wz.min())) / U)
        cfg = (dt, dx_ref, U, 1.0, 0.78, 0.58)
        tail_arr = _pack_if_tail_s(cfg)

        # Upright zero-speed rest buoyancy check
        pose_0 = ((cg_x, 0.0, z_static), (bx0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)
        st_rest = _rasterize(gdir, _build_open_water_if_base_s(pos, dxyz, L, 0.0), pos, bk, pose_0)
        d_rest = _run_if6_s(st_rest, cfg, f"{label}_rest")
        buoy_err = (d_rest["fz"] - 1000.0 * 9.81 * V_ref) / (1000.0 * 9.81 * V_ref)

        # Dynamic running attitude + 12-sweep frozen-VOF initial potential-flow projection
        q_rot = euler_to_quat(0.0, math.radians(+pitch_deg), 0.0)
        pose = ((cg_x, 0.0, z_static + z_shift), (bx0, 0.0, 0.0), q_rot, 0.0)
        st0 = _rasterize(gdir, _build_open_water_if_base_s(pos, dxyz, L, U), pos, bk, pose)
        st0[..., 6:9][st0[..., 4] <= 0.0] = 0.0
        d0 = _run_if6_s(st0, cfg, f"{label}_0")

        ip_init = os.path.join(pdir_init, "in.bin")
        op_init = os.path.join(pdir_init, "out.bin")
        with open(ip_init, "wb") as f:
            st0.ravel().tofile(f)
            tail_arr.tofile(f)
        subprocess.run([os.path.join(pdir_init, "pipe_metal"), ip_init, op_init, "12"], capture_output=True, text=True, check=True)
        st_proj = np.fromfile(op_init, dtype=np.float32).reshape((nx, ny, nz, if_scell_floats))
        st_proj[..., 9:12] = 0.0

        # Spin up 3.2 L, then sample 16 points over [3.2 L .. 5.6 L] (full 2.4 L Brard wave period)
        n_spin = max(320, min(900, int(round(3.2 * L / (U * dt)))))
        chunk = max(14, int(round(0.15 * L / (U * dt))))

        water_depth = float(-fz[0])
        tank_width = float(fy[-1] - fy[0])
        row_out = {
            "brick": bname, "grid": f"{nx}x{ny}x{nz}", "cells": n_cells,
            "Fn": float(spec.get("Fn", U / math.sqrt(G * L))),
            "L_m": L, "B_m": B, "T_m": T, "U_m_s": U,
            "dx_fine_mm": float(wx.min() * 1e3), "dy_fine_mm": float(wy.min() * 1e3), "dz_fine_mm": float(wz.min() * 1e3),
            "T_over_dz": float(T / wz.min()), "B_over_dy": float(B / wy.min()),
            "Fnh": float(U / math.sqrt(G * water_depth)),
            "blockage_pct": float((B * T) / (tank_width * water_depth) * 100.0),
            "R_efd_N": r_efd, "CT_efd_e3": r_efd / (0.5 * 999.0 * U * U * S_wet) * 1e3,
            "rest_buoy_err": buoy_err, "rest_fx_N": d_rest["fx"],
        }
        if "regime" in spec:
            row_out["regime"] = spec["regime"]

        parts = []
        for tag, pdir, has_aux in [
            ("SA", pdir_sa, False),
            ("LES", pdir_les, False),
            ("SST", pdir_sst, True),
            ("SST_PLIC", pdir_sst_plic, True),
        ]:
            ip, op = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
            cur_in, cur_out = os.path.join(pdir, "cur.bin"), os.path.join(pdir, "cur_out.bin")
            aux_cur, aux_nxt = os.path.join(pdir, "aux_cur.bin"), os.path.join(pdir, "aux_nxt.bin")
            for p_rm in (aux_cur, aux_nxt):
                if os.path.exists(p_rm):
                    os.remove(p_rm)
            with open(ip, "wb") as f:
                st_proj.ravel().tofile(f)
                tail_arr.tofile(f)
            try:
                cmd0 = [os.path.join(pdir, "pipe_metal"), ip, op, str(n_spin)] + (["--aux-out", aux_cur] if has_aux else [])
                r_run = subprocess.run(cmd0, capture_output=True, text=True, check=True)
                parse_fault_bits(r_run.stdout, f"{label} {tag} spin-up")
                met = parse_pipe_metrics(r_run.stdout)
                st_cur = np.fromfile(op, dtype=np.float32)
                fxs, fx_vs = [], []
                for s_i in range(16):
                    with open(cur_in, "wb") as f:
                        st_cur.tofile(f)
                        tail_arr.tofile(f)
                    cmd_s = [os.path.join(pdir, "pipe_metal"), cur_in, cur_out, str(chunk)] + (
                        ["--aux-in", aux_cur, "--aux-out", aux_nxt] if has_aux else []
                    )
                    r_chunk = subprocess.run(cmd_s, capture_output=True, text=True, check=True)
                    parse_fault_bits(r_chunk.stdout, f"{label} {tag} sample")
                    if has_aux:
                        os.replace(aux_nxt, aux_cur)
                    st_cur = np.fromfile(cur_out, dtype=np.float32)
                    if not np.all(np.isfinite(st_cur)):
                        raise RuntimeError("non-finite state")
                    d = _run_if6_s(st_cur, cfg, f"{label}_{tag}_{s_i}")
                    if not math.isfinite(d["fx"]):
                        raise RuntimeError(f"non-finite fx: {d['fx']}")
                    fxs.append(d["fx"])
                    st_v = st_cur.reshape((nx, ny, nz, if_scell_floats)).copy()
                    st_v[..., 9] = 0.0
                    st_v[..., 2] = 0.0
                    d_visc = _run_if6_s(st_v, cfg, f"{label}_{tag}_{s_i}_visc")
                    fx_vs.append(float(d_visc["fx"]))
                d_last = _run_if6_s(st_cur, cfg, f"{label}_{tag}_last")
                fx_mean = float(np.mean(fxs))
                fx_v = float(np.mean(fx_vs))
                fx_p = fx_mean - fx_v
                qS = 0.5 * 1000.0 * U * U * S_wet
                dvol_pct = 100.0 * abs(d_last["water_vol"] - d0["water_vol"]) / max(d0["water_vol"], 1e-9)
                row_out[f"R_{tag}_N"] = fx_mean
                row_out[f"R_p_{tag}_N"] = fx_p
                row_out[f"R_v_{tag}_N"] = fx_v
                row_out[f"CT_{tag}_e3"] = fx_mean / qS * 1e3
                row_out[f"CT_p_{tag}_e3"] = fx_p / qS * 1e3
                row_out[f"CT_v_{tag}_e3"] = fx_v / qS * 1e3
                row_out[f"rel_{tag}"] = (fx_mean - r_efd) / r_efd
                row_out[f"dvol_{tag}_pct"] = dvol_pct
                row_out[f"mcups_{tag}"] = met["mcups"]
                parts.append(f"{tag}={fx_mean:6.1f} [p={fx_p:5.1f}+v={fx_v:5.1f}] ({row_out[f'rel_{tag}']:+.1%})")
            except subprocess.CalledProcessError as e:
                tail = (e.stderr or e.stdout or "").strip().splitlines()[-1:] or [""]
                row_out[f"error_{tag}"] = f"pipeline exited {e.returncode}: {tail[0][:160]}"
                parts.append(f"{tag}=FAILED")
            except RuntimeError as e:
                row_out[f"error_{tag}"] = str(e).splitlines()[0][:160]
                parts.append(f"{tag}=FAILED")
        print(
            f"  [{label:19s}] dz={wz.min()*1e3:4.1f}mm (T/dz={T/wz.min():.1f}, Fnh={row_out['Fnh']:.2f}) buoy={buoy_err:+.1%} | EFD={r_efd:6.1f} N | "
            + " | ".join(parts),
            flush=True,
        )
        results[label] = row_out
    return results


def run_interfoam_hulls_suite(lam_bin: str, work_dir: str) -> dict:
    print("\n" + "=" * 78)
    print("SUITE 6b: 3D TWO-PHASE VOF SDF + SPALDING (`lam_interfoam` Metal GPU, 6 Hulls)")
    print("=" * 78)
    s60 = load_lit("series60_cb060.json")
    s60_L = s60["particulars_cb060_iihr_scale"]["Lpp_m"]
    s60_V = s60["particulars_cb060_iihr_scale"]["volume_table_m3"]
    s60_S = 1.539  # Todd (1963) DTMB Report 1712 Cb=0.60 wetted surface S = 2.55*sqrt(V*L)
    sri = s60["efd_cb060_sri"]

    def s60_sri_case(label: str, fn_val: float) -> dict:
        # Interpolate EFD Ct, sinkage (h/L * 1e3, downward negative), and trim (bow-down positive in SRI Fig 13b -> bow-up pitch_deg < 0)
        u_val = fn_val * math.sqrt(G * s60_L)
        ct_e3 = float(np.interp(fn_val, [p["Fn"] for p in sri["Ct_e3_vs_Fn"]], [p["Ct_e3"] for p in sri["Ct_e3_vs_Fn"]]))
        sink_hL_e3 = float(np.interp(fn_val, [p["Fn"] for p in sri["sinkage_h_over_L_vs_Fn"]], [p["h_over_L"] for p in sri["sinkage_h_over_L_vs_Fn"]]))
        trim_bow_down_deg = float(np.interp(fn_val, [p["Fn"] for p in sri["trim_mrad_vs_Fn"]], [p["trim_deg"] for p in sri["trim_mrad_vs_Fn"]]))
        return dict(
            label=label, brick="series60_cb060", Fn=fn_val, L=s60_L, B=0.4064, T=0.1626, S_wet=s60_S, V_ref=s60_V,
            U=u_val, R_efd_N=ct_e3 * 1e-3 * 0.5 * 999.0 * u_val ** 2 * s60_S,
            pitch_deg=-trim_bow_down_deg, z_shift=sink_hL_e3 * 1e-3 * s60_L, x_lo_h=-0.05, x_hi_h=1.06,
        )

    dsyhs = load_lit("dsyhs_yachts.json")
    hs1 = [r for r in dsyhs["hydrostatics_model_scale"] if r["Sysser"] == 1][0]
    uci1 = [h for h in dsyhs["uci_upright_resistance"]["hulls"] if h["uci_hull_index"] == 1][0]

    def uci_rt(fn_val: float) -> tuple[float, float]:
        U = fn_val * math.sqrt(G * hs1["lwl0"])
        rr = float(np.interp(fn_val, [p["Fn"] for p in uci1["points"]], [p["Rr_over_W_e3"] for p in uci1["points"]])) * 1e-3 * (999.0 * G * hs1["volc0"])
        rf = ittc57_cf(U * hs1["lwl0"] / 1.139e-6) * 0.5 * 999.0 * U * U * hs1["sc0"]
        return U, rr + rf

    u_y30, rt_y30 = uci_rt(0.30)
    u_y40, rt_y40 = uci_rt(0.40)

    lit_cad = load_lit("literature_validation.json")["cad_hull_benchmarks"]
    kcs_meta = lit_cad["kcs_tokyo_2015"]
    kcs_pt = [p for p in kcs_meta["points"] if abs(p["Fn"] - 0.260) < 1e-4][0]
    u_kcs = 0.260 * math.sqrt(G * kcs_meta["Lpp_m"])
    rt_kcs = kcs_pt["Ct_efd_e3"] * 1e-3 * 0.5 * 999.0 * u_kcs ** 2 * kcs_meta["wetted_surface_m2"]

    dtc_meta = lit_cad["dtc_el_moctar_2012"]
    dtc_pt = [p for p in dtc_meta["points"] if abs(p["Fn"] - 0.218) < 1e-4][0]

    u_kvl = 0.142 * math.sqrt(G * 5.5172)
    rt_kvl = 4.11e-3 * 0.5 * 999.0 * u_kvl ** 2 * 8.084

    fr_V = 0.608 * (0.2286 ** 3)
    fr_R_efd = 0.158 * (999.0 * G * fr_V)

    cases = [
        s60_sri_case("Series60_Fn028", 0.280),
        s60_sri_case("Series60_Fn0316", 0.316),
        dict(label="DSYHS01_Fn030", brick="dsyhs_sysser01", Fn=0.300, L=hs1["lwl0"], B=0.5072, T=0.12704, S_wet=hs1["sc0"], V_ref=hs1["volc0"],
             U=u_y30, R_efd_N=rt_y30, pitch_deg=0.0, z_shift=0.0, x_lo_h=-0.18, x_hi_h=1.20),
        dict(label="DSYHS01_Fn040", brick="dsyhs_sysser01", Fn=0.400, L=hs1["lwl0"], B=0.5072, T=0.12704, S_wet=hs1["sc0"], V_ref=hs1["volc0"],
             U=u_y40, R_efd_N=rt_y40, pitch_deg=0.0, z_shift=0.0, x_lo_h=-0.18, x_hi_h=1.20),
        dict(label="KCS_Fn0260", brick="kcs", Fn=0.260, L=kcs_meta["Lpp_m"], B=kcs_meta["Bwl_m"], T=kcs_meta["T_m"],
             S_wet=kcs_meta["wetted_surface_m2"], V_ref=kcs_meta["volume_m3"], U=u_kcs, R_efd_N=rt_kcs,
             pitch_deg=kcs_pt["trim_deg"], z_shift=0.01 * kcs_pt["sinkage_cm"], x_lo_h=-0.06, x_hi_h=1.06),
        # el Moctar et al. (2012) Table 6 / OpenFOAM DTCHull SVA Potsdam 1:59.407 running attitude at V_s = 25 kn (Fn = 0.218):
        # dynamic sinkage z/Lpp = -1.5e-3 (-9.0 mm) and bow-down trim -0.10 deg.
        dict(label="DTC_Fn0218", brick="dtc", Fn=0.218, L=dtc_meta["Lpp_m"], B=dtc_meta["Bwl_m"], T=dtc_meta["T_m"],
             S_wet=dtc_meta["wetted_surface_m2"], V_ref=dtc_meta["volume_m3"], U=dtc_pt["U_m_s"], R_efd_N=dtc_pt["Rt_efd_N"],
             pitch_deg=-0.10, z_shift=-0.009, x_lo_h=-0.05, x_hi_h=1.06),
        # Larsson et al. (2014) Gothenburg 2010 Case 1.1a MOERI 1:58 model (Lpp = 5.5172 m, Fn = 0.142, Ct = 4.11e-3):
        # EFD free sinkage sigma/Lpp = -0.099% (-5.5 mm) and bow-down trim tau = -0.132 deg.
        dict(label="KVLCC2_Fn0142", brick="kvlcc2", Fn=0.142, L=5.5172, B=1.0000, T=0.3586, S_wet=8.084, V_ref=1.6023,
             U=u_kvl, R_efd_N=rt_kvl, pitch_deg=-0.132, z_shift=-0.0055, x_lo_h=-0.05, x_hi_h=1.06),
        # Fridsma (1969) Report SIT-DL-69-9-1255 Table I Model A (C_Delta = 0.608, L/B = 5, LCG = 0.59 L from bow):
        # running trim tau = +4.0 deg, CG rise +0.066 B (+15.1 mm) at V/sqrt(L) = 4.0 (U = 3.985 m/s, R/Delta = 0.158).
        dict(label="FridsmaA_V4", brick="fridsma_a", Fn=3.985 / math.sqrt(G * 1.143), L=1.143, B=0.2286, T=0.0720,
             S_wet=0.240, V_ref=fr_V, U=3.985, R_efd_N=fr_R_efd, pitch_deg=4.0, z_shift=0.015,
             bx0=0.59 * 1.143, cg_x=0.59 * 1.143, x_lo_h=-0.05, x_hi_h=1.08),
    ]
    return _run_stretched_hull_cases(lam_bin, work_dir, cases)


def run_wet_transom_suite(lam_bin: str, work_dir: str) -> dict:
    print("\n" + "=" * 78)
    print("SUITE 6b-transom: WET -> TRANSITIONAL -> DRY TRANSOM RESISTANCE (`lam_interfoam`)")
    print("=" * 78)
    ath = load_lit("athena_5365_compendium_2007.json")
    ath_p = ath["model_particulars"]
    ath_L, ath_B, ath_T = ath_p["Lpp_m"], 0.836, ath_p["T_hull_m"]
    ath_V = ath_p["displacement_kg"] / 1000.0  # 0.397 m^3 (Ratcliffe et al. 2007 bare-hull condition)
    ath_S = 4.12
    ath_by_fn = {round(r["Fn"], 2): r for r in ath["tables_4_5_6_8_measurements"]}

    npl = load_lit("southampton_npl_r71.json")
    npl_L = float(npl["L_m"])
    npl_4b = npl["models"]["4b"]
    npl_B = npl_L / float(npl_4b["LB"])
    npl_T = npl_B / float(npl_4b["BT"])
    npl_S = float(npl_4b["area_m2"])
    npl_V = float(npl["Cb"]) * npl_L * npl_B * npl_T
    npl_by_fn = {
        round(r["Fn"], 2): r
        for r in npl["records"]
        if r["model"] == "4b" and r["config"] == "mono"
    }

    dt5415 = load_lit("literature_validation.json")["cad_hull_benchmarks"]["dtmb_5415"]
    dt_by_fn = {round(p["Fn"], 2): p for p in dt5415["points"]}

    cases = []
    # 1. R/V Athena Model 5365 (NSWCCD-50-TR-2007/002): wet (0.25, 0.29, 0.36) -> transitional (0.43) -> dry (0.62, 0.72)
    # Brick was baked at Jenkins (1984) 374 kg waterline; z_static = -0.0073 m matches Ratcliffe (2007) 397 kg displacement.
    for fn_val, regime in [
        (0.25, "wet"),
        (0.29, "wet"),
        (0.36, "wet"),
        (0.43, "transitional"),
        (0.62, "dry"),
        (0.72, "dry"),
    ]:
        r = ath_by_fn[fn_val]
        cases.append(dict(
            label=f"Athena_Fn{fn_val:.2f}".replace(".", ""),
            brick="athena_5365", Fn=fn_val, regime=regime,
            L=ath_L, B=ath_B, T=ath_T, S_wet=ath_S, V_ref=ath_V,
            U=float(r["V_model_m_s"]), R_efd_N=float(r["mean_kistler_total_N"]),
            pitch_deg=float(r["trim_bow_up_deg"]), z_shift=0.01 * float(r["midship_sinkage_cm"]),
            z_static=-0.0073, bx0=0.5 * ath_L, x_lo_h=-0.04, x_hi_h=1.06,
        ))

    # 2. Southampton NPL Model 4b (Molland et al. 1994 Report 71): wet (0.30) -> transitional (0.45) -> dry (0.60, 0.80)
    # Brick is centered at midships (bx0 = 0.0).
    for fn_val, regime in [
        (0.30, "wet"),
        (0.45, "transitional"),
        (0.60, "dry"),
        (0.80, "dry"),
    ]:
        r = npl_by_fn[fn_val]
        u_npl = fn_val * math.sqrt(G * npl_L)
        rt_npl = float(r["CT_e3"]) * 1e-3 * 0.5 * 999.0 * u_npl ** 2 * npl_S
        cases.append(dict(
            label=f"NPL4b_Fn{fn_val:.2f}".replace(".", ""),
            brick="npl4b", Fn=fn_val, regime=regime,
            L=npl_L, B=npl_B, T=npl_T, S_wet=npl_S, V_ref=npl_V,
            U=u_npl, R_efd_N=rt_npl,
            pitch_deg=float(r["trim_deg"]), z_shift=-0.01 * float(r["sinkage_pct_T"]) * npl_T,
            z_static=0.0, bx0=0.0, x_lo_h=-0.05, x_hi_h=1.06,
        ))

    # 3. DTMB 5415 (Olivieri et al. 2001 IIHR Report 421, INSEAN Model 2340, Lpp = 5.720 m; Table 4 / Gothenburg 2010 Case 3.1a):
    # Fn = 0.28: dynamic sinkage sigma/Lpp = -1.82e-3 (-10.4 mm), bow-down trim tau = -0.108 deg;
    # Fn = 0.41: dynamic sinkage sigma/Lpp = -0.70e-3 (-4.0 mm), bow-up trim tau = +0.420 deg.
    for fn_val, regime, pitch_deg, z_shift in [
        (0.28, "wet", -0.108, -0.0104),
        (0.41, "dry", +0.420, -0.0040),
    ]:
        r = dt_by_fn[fn_val]
        u_dt = fn_val * math.sqrt(G * dt5415["Lpp_m"])
        rt_dt = float(r["Ct_efd_e3"]) * 1e-3 * 0.5 * 999.0 * u_dt ** 2 * dt5415["wetted_surface_m2"]
        cases.append(dict(
            label=f"DTMB5415_Fn{fn_val:.2f}".replace(".", ""),
            brick="dtmb5415", Fn=fn_val, regime=regime,
            L=dt5415["Lpp_m"], B=dt5415["Bwl_m"], T=dt5415["T_m"],
            S_wet=dt5415["wetted_surface_m2"], V_ref=dt5415["volume_m3"],
            U=u_dt, R_efd_N=rt_dt,
            pitch_deg=pitch_deg, z_shift=z_shift,
            z_static=0.0, bx0=0.5 * dt5415["Lpp_m"], x_lo_h=-0.08, x_hi_h=1.06,
        ))

    return _run_stretched_hull_cases(lam_bin, work_dir, cases)


# =============================================================================
# 6c. Wadlin et al. (1955, NACA 1232) Finite-Submergence Hydrofoil (`lam_interfoam`)
# =============================================================================

def run_wadlin_hydrofoil_suite(lam_bin: str, work_dir: str) -> dict:
    print("\n" + "=" * 78)
    print("SUITE 6c: WADLIN (1955, NACA 1232) NACA 641A412 FINITE-SUBMERGENCE HYDROFOIL")
    print("=" * 78)
    # Load geometry & tank parameters directly from wadlin_1955_naca1232.json (Table I: NACA 64_1 A412)
    wad = load_lit("wadlin_1955_naca1232.json")
    pts_w = wad["table1_naca_641A412_pct_chord"]
    xu = np.array([p["x_upper"] for p in pts_w], dtype=np.float64)
    yu = np.array([p["y_upper"] for p in pts_w], dtype=np.float64)
    xl = np.array([p["x_lower"] for p in pts_w], dtype=np.float64)
    yl = np.array([p["y_lower"] for p in pts_w], dtype=np.float64)
    xq = np.linspace(0.0, 100.0, 1001)
    t_curve = np.interp(xq, xu, yu) - np.interp(xq, xl, yl)
    c_curve = 0.5 * (np.interp(xq, xu, yu) + np.interp(xq, xl, yl))
    it, ic = int(np.argmax(t_curve)), int(np.argmax(c_curve))
    t_ratio = float(t_curve[it] / 100.0)     # 0.1218 from Table I
    x_t = float(xq[it] / 100.0)              # 0.350 from Table I
    camber = float(c_curve[ic] / 100.0)      # 0.0192 from Table I
    x_c = float(xq[ic] / 100.0)              # 0.500 from Table I
    ar4_depths = wad["models_and_tanks"]["ar4_submergence_h_over_c"]  # [0.59, 4.09]
    print(f"  Loaded Table I NACA 64_1 A412: t/c={t_ratio:.4f} @ {x_t:.2f}c, camber={camber:.4f} @ {x_c:.2f}c, AR=4 test depths={ar4_depths}")

    c = 0.2032  # 8.0 in chord
    half_span = 0.4064  # AR = 4 (32 in span)
    # Wadlin (1955) Langley Tank 1 supercritical biplane regime: U = 30 fps = 9.144 m/s
    # (inside speed_range_fps = [5, 45]; Fn_c = 6.48 >> 1 suppresses gravity-wave depression so
    # free-surface lift loss matches the phi=0 biplane anti-image asymptote, and Fn_h = 2.18 >> 1
    # avoids the Fn_h ~ 1.0 transcritical standing-wave trough of the legacy U=3 m/s, H=0.94 m box).
    U = 9.144
    aoa_deg = 4.0
    # Stretched 3D grid (112x64x128, multiples of 16 for 5-level MG):
    # - Interior fluid depth H = -fz[1] = 1.632 m (k = 0 is solid floor) -> Fn_h = U/sqrt(g*H) = 2.29
    #   (supercritical, cleanly clear of the Fn_h ~ 1.0 transcritical standing-wave trough).
    # - Fine core dx = dz = c/24 = 8.47 mm (~3 cells across thickness, 14 cells to FS at h/c=0.59)
    #   covering all test depths [-0.76, +0.06] m, wide spanwise domain W >= 2.2 m (> 2.7*span).
    dx_fine = c / 24.0
    dz_fine = c / 24.0
    dy_fine = 0.024
    nx, ny, nz = 112, 64, 128
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    cx, wx, _ = make_stretched_axis(nx, -0.10, 0.26, dx_fine, lo_target=-1.10, hi_target=2.00, n_lo=26, max_ratio=1.15)
    cy, wy, _ = make_stretched_axis(ny, -0.46, 0.46, dy_fine, lo_target=-1.15, hi_target=1.15, max_ratio=1.15, snap_face=0.0)
    cz, wz, fz = make_stretched_axis(nz, -0.76, 0.06, dz_fine, lo_target=-2.25, hi_target=0.55, n_lo=18, max_ratio=1.18, snap_face=0.0)
    pos_3d, dxyz_3d = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)
    h_tank = float(-fz[1])
    fnh_tank = U / math.sqrt(G * h_tank)
    dt = 0.28 * dz_fine / U
    n_steps = int(round(7.0 * c / (U * dt)))
    cfg = (dt, dz_fine, U, 0.65, 0.78, 0.58)
    print(
        f"  Stretched 3D tank {nx}x{ny}x{nz}: H={h_tank:.2f} m (Fn_h={fnh_tank:.3f}, {'supercritical' if fnh_tank > 1.0 else 'subcritical'}), "
        f"dx=dz={dz_fine*1e3:.2f} mm (c/dz=24), W={float(cy[-1]-cy[0]+wy[-1]):.2f} m, steps={n_steps}"
    )

    wdir = os.path.join(work_dir, f"wadlin_naca1232_s_{nx}x{ny}x{nz}")
    gdir = os.path.join(wdir, "if0_s")
    ddir = os.path.join(wdir, "if6_s")
    pdir = os.path.join(wdir, "pipe_sst_plic_s")
    far_hull = far_away_hull()
    fp, fs, fc = len(far_hull["pool_f32"]), len(far_hull["slots"]), len(far_hull["coarse_f32"])
    compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_craft_geom", gdir, dims=f"N={n_cells},P={fp},S={fs},C={fc}", build_sim=False)
    compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces", ddir, dims="N=1", allow_cli_dims=True)
    sched_w = "if2_sdf_stretched_mom_sst_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_plic_vof_vel_step:1"
    compile_pipeline(lam_bin, IF_CORPUS, sched_w, n_cells, pdir)

    bc_c = np.zeros(dims, dtype=np.float32)
    sp_in, sp_out = 16, 20
    bc_c[:sp_in, :, :] = (((sp_in - np.arange(sp_in)) / float(sp_in)) ** 2 * 0.65)[:, None, None]
    bc_c[nx - sp_out :, :, :] = (((np.arange(sp_out) + 1) / float(sp_out)) ** 2 * 0.65)[:, None, None]
    bc_c[0, :, :] = 1.0
    bc_c[-1, :, :] = 1.0
    bc_c[:, 0, :] = -1.0
    bc_c[:, -1, :] = -1.0
    bc_c[:, :, 0] = -1.0
    bc_c[:, 1:-1, -1] = -2.0
    fl_c = bc_c > -0.5
    z_c = pos_3d[..., 2].astype(np.float64)
    dz_c = dxyz_3d[..., 2].astype(np.float64)
    alpha_c = np.clip(0.5 - z_c / np.maximum(dz_c, 1e-6), 0.0, 1.0).astype(np.float32)
    base_st = np.zeros(dims + (18,), dtype=np.float32)
    base_st[..., 0] = np.where(fl_c, alpha_c, 0.0)
    base_st[..., 1] = np.where(fl_c, 1e-5, 0.0)
    base_st[..., 2] = (G * z_c).astype(np.float32)
    base_st[..., 3] = bc_c
    base_st[..., 4] = 1.0
    base_st[..., 6] = np.where(fl_c | (bc_c < -1.75), U, 0.0)
    base_st[..., 12:15] = 1.0
    base_st[..., 15:18] = dxyz_3d
    tail_arr = np.array([float(nx), float(ny), float(nz), *[float(v) for v in cfg]], dtype=np.float32)

    pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)
    planform_area = 2.0 * half_span * c
    q_s = 0.5 * 1000.0 * U * U * planform_area
    rows = []
    cl_deep = None
    # Submergence sweep bracketed by Wadlin (1955) AR=4 test depths (deep 3.50..shallow 0.59)
    for h_over_c in [3.50, 2.00, 1.00, float(ar4_depths[0])]:
        z_c_foil = -h_over_c * c
        foil = Foil3D(
            section_kwargs=dict(thickness=t_ratio, xThickness=x_t, camber=camber, xCamber=x_c),
            span_min=0.0, span_max=half_span,
            chord_root=c, chord_tip=c,
            sweep_tip=0.0, dihedral_tip=0.0,
            twist_root=math.radians(aoa_deg), twist_tip=math.radians(aoa_deg),
            d_thickness_tip=0.0, d_camber_tip=0.0,
            tip_radius=0.005, cap_min=False,
            mount_origin=(-0.25 * c, 0.0, z_c_foil),
            mount_quat=(1.0, 0.0, 0.0, 0.0),
            sym_axis=1, sym_value=0.0, demi_off=0.0,
            csg_op=0, smooth_k=0.0, active=True,
        )
        foils = [foil, INACTIVE_FOIL, INACTIVE_FOIL, INACTIVE_FOIL]
        in_b, out_b = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")
        with open(in_b, "wb") as f:
            base_st.ravel().tofile(f)
            pos_3d.ravel().tofile(f)
            far_hull["pool_f32"].tofile(f)
            far_hull["slots"].astype(np.float32).tofile(f)
            far_hull["coarse_f32"].tofile(f)
            np.array(pack_two_level_dims_f32(far_hull), dtype=np.float32).tofile(f)
            np.array(pack_two_level_geom_f32(far_hull), dtype=np.float32).tofile(f)
            np.array(pack_pose_f32(*pose), dtype=np.float32).tofile(f)
            for fl_i in foils:
                np.array(pack_foil3d_f32(fl_i), dtype=np.float32).tofile(f)
            np.array([float(nx), float(ny), float(nz), 0.65], dtype=np.float32).tofile(f)
        subprocess.run([os.path.join(gdir, "bench_metal"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
        st0 = np.fromfile(out_b, dtype=np.float32).reshape(dims + (18,))
        solid = st0[..., 4] <= 0.0
        st0[..., 6][solid] = 0.0
        st0[..., 7][solid] = 0.0
        st0[..., 8][solid] = 0.0

        # Rest buoyancy tare (subtract Archimedes buoyancy of submerged foil to isolate dynamic lift!)
        st_rest = st0.copy(); st_rest[..., 6:9] = 0.0
        d_in, d_out = os.path.join(ddir, "in.bin"), os.path.join(ddir, "out.bin")
        with open(d_in, "wb") as f:
            st_rest.ravel().tofile(f)
            tail_arr.tofile(f)
        subprocess.run([os.path.join(ddir, "bench_metal"), d_in, d_out, "1", f"N={n_cells}"], capture_output=True, text=True, check=True)
        fz_rest = float(np.fromfile(d_out, dtype=np.float32)[5])

        ip, op = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
        with open(ip, "wb") as f:
            st0.ravel().tofile(f)
            tail_arr.tofile(f)
        r_run = subprocess.run([os.path.join(pdir, "pipe_metal"), ip, op, str(n_steps)], capture_output=True, text=True, check=True)
        flt = parse_fault_bits(r_run.stdout + "\n" + r_run.stderr)
        if flt:
            raise RuntimeError(f"wadlin h/c={h_over_c:.2f} pipe fault=0x{flt:x}")
        met = parse_pipe_metrics(r_run.stdout)
        st_out = np.fromfile(op, dtype=np.float32)
        if not np.all(np.isfinite(st_out)):
            raise RuntimeError(f"wadlin h/c={h_over_c:.2f} produced non-finite state")
        with open(d_in, "wb") as f:
            st_out.tofile(f)
            tail_arr.tofile(f)
        subprocess.run([os.path.join(ddir, "bench_metal"), d_in, d_out, "1", f"N={n_cells}"], capture_output=True, text=True, check=True)
        diag_v = np.fromfile(d_out, dtype=np.float32)
        lift_dyn = float(diag_v[5]) - fz_rest
        drag_dyn = float(diag_v[4])
        if not (math.isfinite(lift_dyn) and math.isfinite(drag_dyn)):
            raise RuntimeError(f"wadlin h/c={h_over_c:.2f} produced non-finite forces")
        cl = lift_dyn / q_s
        cd = drag_dyn / q_s
        if cl_deep is None:
            cl_deep = cl
        ratio = cl / cl_deep if abs(cl_deep) > 1e-6 else 0.0
        # Wadlin (1955) / Hough-Moran biplane free-surface lift-loss theory: CL(h/c)/CL_inf ~ (1 + 16*(h/c)^2)/(2 + 16*(h/c)^2)
        biplane_ratio = (1.0 + 16.0 * h_over_c**2) / (2.0 + 16.0 * h_over_c**2)
        rows.append({"h_over_c": h_over_c, "CL": cl, "CD": cd, "CL_ratio": ratio, "biplane_theory_ratio": biplane_ratio, "mcups": met["mcups"]})
        print(f"  h/c={h_over_c:4.2f}: CL={cl:.3f} (CL/CL_deep={ratio:.3f}, Wadlin/biplane ~{biplane_ratio:.3f}) | CD={cd:.4f} | L/D={cl/max(cd,1e-6):.1f} ({met['mcups']:.0f} MCUPS)")
    return {"chord_m": c, "AR": 4.0, "aoa_deg": aoa_deg, "U_m_s": U, "Fn_h": round(fnh_tank, 3), "grid": f"{nx}x{ny}x{nz}", "depths": rows}


# =============================================================================
# 7. 3D TWO-PHASE 2-DOF REGULAR HEAD-WAVE SEAKEEPING (`lam_seakeeping` Stretched Metal)
# =============================================================================

# Uniform-grid 6-DOF schedule retained for downstream callers (`validate_literature_pass2.py`,
# `demo_self_propelled_fpp.py`, `render_validation_videos.py`).
SK_SCHEDULE = "sk0_sdf_hull:1,sk2_mom_sa_predict:1,sk3_prgh_rhs_init:1,sk4_prgh_mg:1,sk5_vof_vel_step:1"

SK_STRETCHED_STAGES = [
    "sk2_stretched_mom_sa_predict",
    "sk3_stretched_prgh_rhs_init",
    "sk4_stretched_prgh_mg",
    "sk5_stretched_vof_vel_step",
    "sk6_stretched_forces_moments",
]


def _shift_brick_origin(brick: dict, lcg_m: float, vcg_m: float) -> dict:
    b = dict(brick)
    b["fine_origin"] = (
        float(brick["fine_origin"][0]) - lcg_m,
        float(brick["fine_origin"][1]),
        float(brick["fine_origin"][2]) - vcg_m,
    )
    b["coarse_origin"] = (
        float(brick["coarse_origin"][0]) - lcg_m,
        float(brick["coarse_origin"][1]),
        float(brick["coarse_origin"][2]) - vcg_m,
    )
    return b


def _harmonic_dc_fit(ts: np.ndarray, y: np.ndarray, omega_e: float) -> float:
    """2-harmonic least-squares DC extraction `[1, cos, sin, cos2, sin2]`."""
    M = np.column_stack([
        np.ones_like(ts),
        np.cos(omega_e * ts), np.sin(omega_e * ts),
        np.cos(2.0 * omega_e * ts), np.sin(2.0 * omega_e * ts),
    ])
    c, *_ = np.linalg.lstsq(M, y, rcond=None)
    return float(c[0])


def _make_stretched_sk_metal_src(nx: int, ny: int, nz: int) -> str:
    n_cells = nx * ny * nz
    scell_floats = 20  # 17-float SkCell + 3-float dxyz
    tail_floats = 3 + 31 + 161  # dims + SkCfg + SkSea = 195
    state_floats = scell_floats * n_cells
    in_floats = state_floats + tail_floats

    return f"""#import <Foundation/Foundation.h>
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
extern void lam_mod_m_reduce_4(id<MTLDevice>, id<MTLCommandQueue>, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, float*, uint32_t*);

int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 14) {{ fprintf(stderr, "args\\n"); return 1; }}
        const char* in_path = argv[1];
        const char* hull_path = argv[2];
        int steps = atoi(argv[3]);
        int dof_mask = atoi(argv[4]);
        double mass_full = atof(argv[5]);
        double I55_full = atof(argv[6]);
        double omega_e = atof(argv[7]);
        double fz_tare = atof(argv[8]);
        double my_tare = atof(argv[9]);
        int ramp_steps = atoi(argv[10]);
        int free_step = atoi(argv[11]);
        int fsi_iters = atoi(argv[12]);
        const char* trace_path = argv[13];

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
        id<MTLBuffer> buf0 = (fsi_iters > 1 && dof_mask != 0 && free_step >= 0)
            ? [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared]
            : nil;
        float* bA = (float*)[bufA contents];
        float* bB = (float*)[bufB contents];
        FILE* fi = fopen(in_path, "rb");
        if (!fi || fread(bA, sizeof(float), {in_floats}, fi) != {in_floats}) return 3;
        fclose(fi);
        memcpy(bB + {state_floats}, bA + {state_floats}, {tail_floats} * sizeof(float));

        float* tailA = bA + {state_floats};
        float* tailB = bB + {state_floats};
        double dt = (double)tailA[3];
        double w_amp_target = (double)tailA[9];
        double L_hull = (double)tailA[15];
        double B_hull = (double)tailA[16];
        double z_cg = (double)tailA[23];
        double z_cg0 = z_cg;
        double pitch = 0.0, vz = 0.0, wy = 0.0, az_eff = 0.0, ay_eff = 0.0;
        double z_lim = 0.45 * L_hull;
        if (z_lim < 0.25) z_lim = 0.25;
        // Strip-theory virtual added-mass preconditioner for implicit FSI fixed-point sub-iterations:
        // (M + A_virt) * a^(k+1) = F_net(a^k) + A_virt * a^k; cancels identically at convergence.
        double av_z = fmax(mass_full, (M_PI / 8.0) * 1000.0 * B_hull * B_hull * L_hull);
        double av_y = fmax(I55_full, (M_PI / 96.0) * 1000.0 * B_hull * B_hull * L_hull * L_hull * L_hull);

        FILE* ft = fopen(trace_path, "w");
        if (!ft) return 4;
        fprintf(ft, "step,t_s,heave_m,pitch_deg,fx_N,fz_N,my_Nm\\n");
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        uint32_t flt = 0u;
        int clamp_hits = 0;
        long fsi_steps = 0, fsi_total_iters = 0, fsi_unconverged = 0;

        for (int step = 0; step < steps; step++) {{
            double t_next = (step + 1) * dt;
            double ramp = (ramp_steps > 0 && step < ramp_steps) ? ((double)(step + 1) / (double)ramp_steps) : 1.0;
            int use_implicit_fsi = (free_step >= 0 && step >= free_step && dof_mask != 0 && fsi_iters > 1);
            int n_fsi = use_implicit_fsi ? fsi_iters : 1;

            double z0 = z_cg, p0 = pitch, vz0 = vz, wy0 = wy;
            double az_k = az_eff, ay_k = ay_eff;
            float sk6[8] = {{0}};
            int iters_used = 0, converged = 0;

            if (use_implicit_fsi) {{
                memcpy([buf0 contents], [bufA contents], bufBytes);
            }}

            for (int it = 0; it < n_fsi; it++) {{
                if (use_implicit_fsi) {{
                    if (it > 0) {{
                        memcpy([bufA contents], [buf0 contents], bufBytes);
                        bA = (float*)[bufA contents];
                        tailA = bA + {state_floats};
                        memcpy(tailB, tailA, {tail_floats} * sizeof(float));
                    }}
                    double vz_t = (dof_mask & 4) ? (vz0 + dt * az_k) : 0.0;
                    double z_t = (dof_mask & 4) ? (z0 + 0.5 * dt * (vz0 + vz_t)) : z0;
                    if (z_t - z_cg0 > z_lim) {{ z_t = z_cg0 + z_lim; if (vz_t > 0) vz_t = 0; }}
                    if (z_t - z_cg0 < -z_lim) {{ z_t = z_cg0 - z_lim; if (vz_t < 0) vz_t = 0; }}
                    double wy_t = (dof_mask & 16) ? (wy0 + dt * ay_k) : 0.0;
                    double p_t = (dof_mask & 16) ? (p0 + 0.5 * dt * (wy0 + wy_t)) : p0;
                    if (p_t > 0.65) {{ p_t = 0.65; if (wy_t > 0) wy_t = 0; }}
                    if (p_t < -0.65) {{ p_t = -0.65; if (wy_t < 0) wy_t = 0; }}
                    tailA[23] = (float)z_t;
                    tailA[24] = (float)cos(0.5 * p_t);
                    tailA[25] = 0.0f;
                    tailA[26] = (float)sin(0.5 * p_t);
                    tailA[27] = 0.0f;
                    tailA[30] = (float)vz_t;
                    tailA[32] = (float)wy_t;
                    memcpy(tailB, tailA, 34 * sizeof(float));
                }}

                id<MTLCommandBuffer> cmd = nil;
                id<MTLComputeCommandEncoder> enc = nil;
                id<MTLBuffer> src = bufA, dst = bufB;
                lam_mod_sk0s_m_encode(dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
                {{ id<MTLBuffer> tmp = src; src = dst; dst = tmp; }}
                lam_mod_m_encode_0(dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
                {{ id<MTLBuffer> tmp = src; src = dst; dst = tmp; }}
                lam_mod_m_encode_1(dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
                {{ id<MTLBuffer> tmp = src; src = dst; dst = tmp; }}
                lam_mod_m_encode_2(dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
                {{ id<MTLBuffer> tmp = src; src = dst; dst = tmp; }}
                lam_mod_m_encode_3(dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
                {{ id<MTLBuffer> tmp = src; src = dst; dst = tmp; }}
                if (enc != nil) {{ [enc endEncoding]; enc = nil; }}
                if (cmd != nil) {{
                    [cmd commit];
                    [cmd waitUntilCompleted];
                }}
                flt |= *(const uint32_t*)[fault_buf contents];
                if (src != bufA) {{
                    id<MTLBuffer> tmp = bufA; bufA = bufB; bufB = tmp;
                    bA = (float*)[bufA contents]; bB = (float*)[bufB contents];
                    tailA = bA + {state_floats}; tailB = bB + {state_floats};
                }}

                memset(sk6, 0, sizeof(sk6));
                lam_mod_m_reduce_4(dev, q, fault_buf, {n_cells}, bufA, tailA, sk6, &flt);
                if (flt != 0u) {{ fprintf(stderr, "FAULT step=%d flt=0x%x\\n", step + 1, flt); fclose(ft); return 10; }}

                if (use_implicit_fsi) {{
                    double az_n = (dof_mask & 4) ? (((double)sk6[4] - fz_tare + av_z * az_k) / (mass_full + av_z)) : 0.0;
                    double ay_n = (dof_mask & 16) ? (((double)sk6[6] - my_tare + av_y * ay_k) / (I55_full + av_y)) : 0.0;
                    double dz_r = fabs(az_n - az_k) / (fabs(az_n) + 0.1);
                    double dy_r = fabs(ay_n - ay_k) / (fabs(ay_n) + 0.1);
                    double rmax = fmax(dz_r, dy_r);
                    iters_used = it + 1;
                    az_k = az_n; ay_k = ay_n;
                    if (it >= 1 && rmax < 0.02) {{ converged = 1; break; }}
                }}
            }}
            if (use_implicit_fsi) {{
                fsi_steps++;
                fsi_total_iters += iters_used;
                if (!converged) fsi_unconverged++;
            }}

            if (free_step >= 0 && step >= free_step) {{
                if (use_implicit_fsi) {{
                    az_eff = az_k; ay_eff = ay_k;
                    if (dof_mask & 4) {{
                        double vz_new = vz0 + dt * az_eff;
                        z_cg = z0 + 0.5 * dt * (vz0 + vz_new);
                        vz = vz_new;
                        if (z_cg - z_cg0 > z_lim) {{ z_cg = z_cg0 + z_lim; if (vz > 0) vz = 0; clamp_hits++; }}
                        if (z_cg - z_cg0 < -z_lim) {{ z_cg = z_cg0 - z_lim; if (vz < 0) vz = 0; clamp_hits++; }}
                    }}
                    if (dof_mask & 16) {{
                        double wy_new = wy0 + dt * ay_eff;
                        pitch = p0 + 0.5 * dt * (wy0 + wy_new);
                        wy = wy_new;
                        if (pitch > 0.65) {{ pitch = 0.65; if (wy > 0) wy = 0; clamp_hits++; }}
                        if (pitch < -0.65) {{ pitch = -0.65; if (wy < 0) wy = 0; clamp_hits++; }}
                    }}
                }} else {{
                    if (dof_mask & 4) {{
                        double az_raw = ((double)sk6[4] - fz_tare) / mass_full;
                        az_eff = az_raw;
                        double vz_new = vz + dt * az_eff;
                        z_cg += 0.5 * dt * (vz + vz_new);
                        vz = vz_new;
                        if (z_cg - z_cg0 > z_lim) {{ z_cg = z_cg0 + z_lim; if (vz > 0) vz = 0; clamp_hits++; }}
                        if (z_cg - z_cg0 < -z_lim) {{ z_cg = z_cg0 - z_lim; if (vz < 0) vz = 0; clamp_hits++; }}
                    }}
                    if (dof_mask & 16) {{
                        double al_raw = ((double)sk6[6] - my_tare) / I55_full;
                        ay_eff = al_raw;
                        double wy_new = wy + dt * ay_eff;
                        pitch += 0.5 * dt * (wy + wy_new);
                        wy = wy_new;
                        if (pitch > 0.65) {{ pitch = 0.65; if (wy > 0) wy = 0; clamp_hits++; }}
                        if (pitch < -0.65) {{ pitch = -0.65; if (wy < 0) wy = 0; clamp_hits++; }}
                    }}
                }}
            }}

            float vals[34];
            memcpy(vals, tailA, 34 * sizeof(float));
            vals[9]  = (float)(w_amp_target * ramp);
            vals[13] = (float)(omega_e * t_next);
            vals[23] = (float)z_cg;
            vals[24] = (float)cos(0.5 * pitch);
            vals[25] = 0.0f;
            vals[26] = (float)sin(0.5 * pitch);
            vals[27] = 0.0f;
            vals[30] = (float)vz;
            vals[32] = (float)wy;
            memcpy(tailA, vals, 34 * sizeof(float));
            memcpy(tailB, vals, 34 * sizeof(float));

            fprintf(ft, "%d,%.5f,%.6f,%.5f,%.4f,%.4f,%.4f\\n",
                step + 1, t_next, z_cg - z_cg0, pitch * 57.29577951308232, sk6[2], sk6[4], sk6[6]);
        }}
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fclose(ft);
        double wall_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
        double avg_it = (fsi_steps > 0) ? ((double)fsi_total_iters / (double)fsi_steps) : 1.0;
        printf("steps=%d wall_ms=%.1f ms_per_step=%.2f MCUPS=%.1f clamp_hits=%d fsi_avg_it=%.2f fsi_unconv=%ld fault=0x%x\\n",
            steps, wall_ms, wall_ms / steps, ((double){n_cells} * steps) / (wall_ms * 1e3), clamp_hits, avg_it, fsi_unconverged, flt);
        return 0;
    }}
}}
"""


def run_seakeeping_suite(lam_bin: str, work_dir: str, sk_hulls: set[str] | None = None) -> dict:
    import glob
    import shutil
    import irregular_sea
    from run_seakeeping_waves import CORPUS as SK_CORPUS
    from validate_stretched_grid import _compile_stretched_sk0_module

    print("\n" + "=" * 78)
    print("SUITE 7: 3D TWO-PHASE 2-DOF REGULAR HEAD-WAVE SEAKEEPING (`lam_seakeeping` Stretched 4-Wall Basin)")
    print("=" * 78)
    nx, ny, nz = 144, 40, 40
    n_cells = nx * ny * nz
    scell_floats = 20

    bdir = os.path.join(work_dir, f"sk_stretched_{nx}x{ny}x{nz}")
    sk0_dir = os.path.join(bdir, "sk0s")
    st_dir = os.path.join(bdir, "stages")
    host_m = os.path.join(bdir, "lit_sk_stretched_metal.m")
    host_bin = os.path.join(bdir, "lit_sk_stretched_metal")
    os.makedirs(bdir, exist_ok=True)
    k_digest = compute_source_digest(
        lam_bin, SK_CORPUS, f"lit_sk_stretched_k:{nx}x{ny}x{nz}:{','.join(SK_STRETCHED_STAGES)}",
        extra_files=[os.path.join(ROOT, "scripts", "validate_stretched_grid.py")],
    )
    need_kernels = True
    if os.path.isdir(sk0_dir) and os.path.isdir(st_dir) and not os.path.islink(sk0_dir) and not os.path.islink(st_dir):
        try:
            verify_work_digest(bdir, k_digest, context="lit_sk_stretched_k")
            need_kernels = False
        except Exception:
            need_kernels = True
    if need_kernels:
        for d in (sk0_dir, st_dir):
            if os.path.islink(d):
                os.unlink(d)
            elif os.path.exists(d):
                shutil.rmtree(d)
        sk0_objs = [_compile_stretched_sk0_module(lam_bin, n_cells, sk0_dir)["m_obj"]]
        st_objs = compile_kernel_modules(lam_bin, SK_CORPUS, SK_STRETCHED_STAGES, n_cells, st_dir, build_metal=True)["m_objs"]
        write_work_digest(bdir, k_digest, context="lit_sk_stretched_k")
    else:
        sk0_objs = sorted(o for o in glob.glob(os.path.join(sk0_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))
        st_objs = sorted(o for o in glob.glob(os.path.join(st_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))

    host_src = _make_stretched_sk_metal_src(nx, ny, nz)
    prev_src = None
    if os.path.isfile(host_m):
        with open(host_m, encoding="utf-8") as fh:
            prev_src = fh.read()
    if need_kernels or not os.path.isfile(host_bin) or prev_src != host_src:
        with open(host_m, "w", encoding="utf-8") as f:
            f.write(host_src)
        subprocess.run(
            [*_clang_cmd(), "-O3", "-ffp-contract=off", "-fobjc-arc", host_m, *sk0_objs, *st_objs,
             "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", host_bin],
            check=True,
        )

    def _build_hull_basin(brick_name: str, L: float, B: float, T: float, F: float, lcg: float, vcg: float, mass_full: float, kyy: float, amp_max: float) -> dict:
        """Build a shared stretched 4-wall-absorbing deep-water basin and static rest tare for one hull."""
        bk_raw = read_two_level_brick_laminate(os.path.join(BRICKS_DIR, brick_name))
        bk_sh = _shift_brick_origin(bk_raw, lcg, vcg)
        hull_path = os.path.join(bdir, f"hull_{brick_name}.bin")
        with open(hull_path, "wb") as f:
            np.array([len(bk_sh["pool_f32"]), len(bk_sh["slots"]), len(bk_sh["coarse_f32"])], dtype=np.int32).tofile(f)
            bk_sh["pool_f32"].tofile(f)
            bk_sh["slots"].astype(np.float32).tofile(f)
            bk_sh["coarse_f32"].tofile(f)
            np.array(pack_two_level_dims_f32(bk_sh), dtype=np.float32).tofile(f)
            np.array(pack_two_level_geom_f32(bk_sh), dtype=np.float32).tofile(f)
            np.array([0.0], dtype=np.float32).tofile(f)

        # Stretched 144x40x40 open-ocean basin with near-isotropic fine core (`dx/dz <= 1.55`)
        # so 3D point-smoothed multigrid (`sk4_stretched_prgh_mg`) converges cleanly in 1 V-cycle:
        # - Fine core around hull: dx = L/56, dy = min(B/9, dx), dz = clip(T/4, 0.65*dx, dx) -> T/dz >= 3.9
        # - Wide W ~ 1.9..2.4 L with lateral Stokes-wave sponges (`bc > 0` on j = 1..7, ny-8..ny-2)
        #   bounded by impermeable side shells (`bc[:, 0, :] = bc[:, -1, :] = -1.25`) so `Halo.Periodic`
        #   never wraps across y, eliminating the legacy W = 0.64 L transverse sloshing resonance.
        # - Deep water h = -fz[1] ~ 0.95..1.0 L avoiding finite-depth amplification.
        dx_f = L / 56.0
        dy_f = min(B / 9.0, dx_f)
        dz_f = min(max(T / 4.0, 0.65 * dx_f), dx_f)
        z_lo_f = -max(1.20 * T, 2.0 * amp_max)
        z_hi_f = max(0.70 * F, 2.0 * amp_max)
        cx, wx, fx = make_stretched_axis(nx, -lcg - 0.10 * L, (L - lcg) + 0.10 * L, dx_f, lo_target=-2.2 * L, hi_target=2.4 * L, n_lo=36, max_ratio=1.10)
        cy, wy, fy = make_stretched_axis(ny, -0.75 * B, 0.75 * B, dy_f, lo_target=-1.5 * L, hi_target=1.5 * L, max_ratio=1.22, snap_face=0.0)
        cz, wz, fz = make_stretched_axis(nz, z_lo_f, z_hi_f, dz_f, lo_target=-1.1 * L, hi_target=0.5 * L, n_lo=18, max_ratio=1.22, snap_face=0.0)
        pos, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)
        water_depth = float(-fz[1])

        # 4-wall Stokes perimeter relaxation frame (`bc > 0` relaxes smoothly to exact undisturbed incoming
        # Stokes wave on inlet, outlet, and lateral sponges; side walls j = 0, ny-1 are impermeable `-1.25`
        # so periodic halos never wrap across y).
        wx_sp = np.zeros(nx, dtype=np.float64)
        wy_sp = np.zeros(ny, dtype=np.float64)
        nx_sp = 20
        ny_sp = 8
        for i in range(nx):
            if i <= 2:
                wx_sp[i] = 1.0
            elif i < nx_sp:
                wx_sp[i] = ((float(nx_sp) - i) / float(nx_sp - 2)) ** 2
            elif i >= nx - 3:
                wx_sp[i] = 1.0
            elif i >= nx - nx_sp:
                wx_sp[i] = ((i - float(nx - 1 - nx_sp)) / float(nx_sp - 2)) ** 2
        for j in range(1, ny - 1):
            if j < ny_sp:
                wy_sp[j] = ((float(ny_sp) - j) / float(ny_sp - 1)) ** 2
            elif j >= ny - ny_sp:
                wy_sp[j] = ((j - float(ny - 1 - ny_sp)) / float(ny_sp - 1)) ** 2
        w_perim = np.maximum(wx_sp[:, None], wy_sp[None, :])
        bc = np.broadcast_to(w_perim[:, :, None], (nx, ny, nz)).copy()
        bc[:, 0, :] = -1.25      # impermeable starboard outer shell (no y-periodic wrap)
        bc[:, ny - 1, :] = -1.25 # impermeable port outer shell (no y-periodic wrap)
        bc[:, :, 0] = -1.25      # impermeable tank bed
        bc[:, :, nz - 1] = -2.00  # open atmosphere

        dx_ref = min(dx_f, dy_f, dz_f)
        eps_sdf = 0.85 * dx_ref
        basin = {
            "brick_name": brick_name, "hull_path": hull_path,
            "L": L, "B": B, "T": T, "F": F, "lcg": lcg, "vcg": vcg,
            "mass_full": mass_full, "I55_full": mass_full * (kyy ** 2),
            "dx_f": dx_f, "dy_f": dy_f, "dz_f": dz_f, "dx_ref": dx_ref, "eps_sdf": eps_sdf,
            "pos": pos, "dxyz": dxyz, "bc": bc, "water_depth": water_depth,
        }

        def write_tank(path: str, dt: float, u_val: float, w_a: float, w_kx: float, w_om0: float):
            x = pos[..., 0].astype(np.float64)
            z = pos[..., 2].astype(np.float64)
            dz_c = np.maximum(dxyz[..., 2].astype(np.float64), 1e-6)
            fl = (bc > -1.125).astype(np.float64)
            k_safe = max(abs(w_kx), 1e-4)
            psi = w_kx * x
            cp, sp = np.cos(psi), np.sin(psi)
            eta = w_a * cp + 0.5 * k_safe * (w_a * w_a) * (2.0 * cp * cp - 1.0)
            a_wave = np.clip(0.5 + (eta - z) / dz_c, 0.0, 1.0)
            alpha = a_wave * fl
            zw = np.minimum(z - eta, 0.0)
            sz = np.clip(zw + water_depth, 0.0, water_depth)
            kh_safe = max(k_safe * water_depth, 0.05)
            ep = np.exp(k_safe * (sz - water_depth))
            em = np.exp(-k_safe * (sz + water_depth))
            e0 = math.exp(-2.0 * kh_safe)
            du_w = w_a * w_om0 * ((ep + em) / max(1.0 - e0, 1e-6)) * cp
            w_w = w_a * w_om0 * ((ep - em) / max(1.0 - e0, 1e-6)) * sp
            p_w = a_wave * eta * ((ep + em) / (1.0 + e0)) * (1000.0 * G)

            cells = np.zeros((nx, ny, nz, scell_floats), dtype=np.float32)
            cells[..., 0] = alpha
            cells[..., 1] = 1e-5 * fl
            cells[..., 2] = bc
            cells[..., 3] = 1.0
            cells[..., 5:8] = pos
            cells[..., 8] = (u_val + du_w) * fl
            cells[..., 10] = w_w * fl
            cells[..., 11] = p_w * fl
            cells[..., 12] = cells[..., 11]
            cells[..., 14:17] = 1.0
            cells[..., 17:20] = dxyz
            cells[bc < -1.75, 8] = u_val
            cfg31 = [
                dt, dx_ref, u_val, 1.0, 0.78, 0.42,
                w_a, w_kx, 0.0, w_om0, 0.0, water_depth,
                L, B, T, F, 0.0, eps_sdf,
                0.0, 0.0, vcg, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ]
            tail = np.array([float(nx), float(ny), float(nz)] + [float(v0) for v0 in cfg31] + irregular_sea.sea_tail_floats(None), dtype=np.float32)
            with open(path, "wb") as fh:
                cells.ravel().tofile(fh)
                tail.tofile(fh)

        basin["write_tank"] = write_tank

        # Static rest calibration (U = 0, amp = 0) for exact full-ship (Fz_tare, My_tare)
        in_cal = os.path.join(bdir, f"cal_{brick_name}.bin")
        tr_cal = os.path.join(bdir, f"cal_{brick_name}.csv")
        write_tank(in_cal, 0.005 * math.sqrt(L), 0.0, 0.0, 0.0, 0.0)
        r_cal = subprocess.run(
            [host_bin, in_cal, hull_path, "2", "0", str(mass_full), str(basin["I55_full"]), "0", "0", "0", "0", "-1", "0", tr_cal],
            capture_output=True, text=True, check=True,
        )
        flt_cal = parse_fault_bits(r_cal.stdout + "\n" + r_cal.stderr)
        if flt_cal:
            raise RuntimeError(f"seakeeping {brick_name} rest cal fault=0x{flt_cal:x}")
        with open(tr_cal, encoding="utf-8") as fc:
            cal_row = list(csv.DictReader(fc))[-1]
            basin["fz_tare"] = float(cal_row["fz_N"])
            basin["my_tare"] = float(cal_row["my_Nm"])
        return basin

    def run_basin_case(
        basin: dict, tag: str, U: float, lam_over_L: float | None, amp_m: float,
        n_enc_periods: float = 5.0, t_end_override: float | None = None, dt_override: float | None = None, fsi_iters: int = 6,
    ) -> dict:
        L = basin["L"]
        water_depth = basin["water_depth"]
        cfl_fac = 0.14 if (U / math.sqrt(G * L)) > 0.6 else 0.24
        if lam_over_L is None:
            w_kx, w_om0, w_ome, T_e = 0.0, 0.0, 0.0, 1.5 * L / max(U, 0.5)
            dt = dt_override if dt_override is not None else min(cfl_fac * basin["dx_f"] / max(U, 0.5), 0.012 * math.sqrt(L))
            t_target = t_end_override if t_end_override is not None else (3.5 * L / max(U, 0.5))
            n_steps = int(round(t_target / dt))
        else:
            lam = lam_over_L * L
            w_kx = 2.0 * math.pi / lam
            w_om0 = math.sqrt(G * w_kx * math.tanh(w_kx * water_depth))
            w_ome = w_om0 + w_kx * U
            T_e = 2.0 * math.pi / w_ome
            w_est = max(2.5 * w_om0 * amp_m, 0.35)
            dt = dt_override if dt_override is not None else min(
                cfl_fac * basin["dx_f"] / max(U, 0.5),
                0.22 * basin["dz_f"] / w_est,
                0.012 * math.sqrt(L),
            )
            n_steps = int(round(n_enc_periods * T_e / dt))
        n_steps = max(350, min(n_steps, 6000))

        in_run = os.path.join(bdir, f"in_{tag}.bin")
        tr_run = os.path.join(bdir, f"tr_{tag}.csv")
        basin["write_tank"](in_run, dt, U, amp_m, w_kx, w_om0)
        r_sim = subprocess.run(
            [
                host_bin, in_run, basin["hull_path"], str(n_steps), "20",
                str(basin["mass_full"]), str(basin["I55_full"]), str(w_ome),
                str(basin["fz_tare"]), str(basin["my_tare"]), "0", "20", str(fsi_iters), tr_run,
            ],
            capture_output=True, text=True, check=True,
        )
        flt = parse_fault_bits(r_sim.stdout + "\n" + r_sim.stderr)
        if flt:
            raise RuntimeError(f"seakeeping {tag} fault=0x{flt:x}")
        with open(tr_run, encoding="utf-8") as fr_csv:
            rows_csv = list(csv.DictReader(fr_csv))
        ts = np.array([float(r["t_s"]) for r in rows_csv])
        hv = np.array([float(r["heave_m"]) for r in rows_csv])
        pt = np.array([float(r["pitch_deg"]) for r in rows_csv])
        fx = np.array([float(r["fx_N"]) for r in rows_csv])
        if not (np.all(np.isfinite(hv)) and np.all(np.isfinite(pt)) and np.all(np.isfinite(fx))):
            raise RuntimeError(f"seakeeping {tag} produced non-finite trace")
        if lam_over_L is None:
            m = ts >= 0.70 * ts[-1]
            return {
                "tag": tag, "mean_fx_N": float(np.mean(fx[m])),
                "mean_heave_mm": float(np.mean(hv[m]) * 1e3),
                "mean_pitch_deg": float(np.mean(pt[m])),
                "stdout": r_sim.stdout.strip(),
                "_ts": ts, "_fx": fx,
            }
        t_win_lo = float(ts[-1]) - 2.0 * T_e
        m = ts >= t_win_lo
        M_mat = np.column_stack([np.ones(np.sum(m)), np.cos(w_ome * ts[m]), np.sin(w_ome * ts[m])])
        ch, *_ = np.linalg.lstsq(M_mat, hv[m], rcond=None)
        cp_fit, *_ = np.linalg.lstsq(M_mat, np.radians(pt[m]), rcond=None)
        rao_h = math.hypot(ch[1], ch[2]) / max(amp_m, 1e-9)
        rao_p = math.hypot(cp_fit[1], cp_fit[2]) / max(w_kx * amp_m, 1e-9)
        fx_dc = _harmonic_dc_fit(ts[m], fx[m], w_ome)
        return {
            "tag": tag, "lam_over_L": lam_over_L,
            "rao_heave": rao_h, "rao_pitch": rao_p,
            "mean_fx_N": fx_dc, "mean_heave_mm": float(ch[0] * 1e3),
            "mean_pitch_deg": float(math.degrees(cp_fit[0])),
            "stdout": r_sim.stdout.strip(),
            "_ts_m": ts[m], "_fx_m": fx[m], "_w_ome": w_ome,
        }

    hulls_sel = sk_hulls if sk_hulls is not None else {"kcs", "s175", "fridsma"}
    results = {}

    # 7a. KCS Case 2.10 Regular Head Waves (T2015 FORCE EFD: C0 calm + C2, C3, C4, C5)
    if "kcs" in hulls_sel:
        kcs_lit = load_lit("t2015_kcs_seakeeping.json")
        L_k, B_k, T_k, F_k, V_k, S_k = 7.2786, 1.0190, 0.3418, 0.25, 1.6490, 9.4379
        U_k = 0.261 * math.sqrt(G * L_k)
        q_k = 0.5 * 1000.0 * U_k * U_k * S_k
        kcs_specs = []
        max_amp_k = 0.0
        for cname in ["C2", "C3", "C4", "C5"]:
            cd = [c for c in kcs_lit["case_2_10_head_waves"]["cases"] if c["case"] == cname][0]
            lam_L = cd["lambda_over_Lpp"]
            k_val = 2.0 * math.pi / (lam_L * L_k)
            amp = cd["Ak"] / k_val
            max_amp_k = max(max_amp_k, amp)
            kcs_specs.append((cname, cd, lam_L, amp))
        kcs_basin = _build_hull_basin("kcs", L_k, B_k, T_k, F_k, 0.5148 * L_k, 0.0, 1000.0 * V_k, 0.252 * L_k, max_amp_k)
        # Run C0 calm baseline long enough to cover EVERY wave case window [t_end - 2 Te, t_end]
        t_calm_k = max(3.5 * L_k / U_k, 11.0)
        c0_k = run_basin_case(kcs_basin, "kcs_C0", U_k, None, 0.0, t_end_override=t_calm_k)
        c0_ts, c0_fx = c0_k.pop("_ts"), c0_k.pop("_fx")
        c0_k.update({"CT_e3": c0_k["mean_fx_N"] / q_k * 1e3, "efd_CT_e3": 3.835})
        print(f"  [KCS Case 2.10] C0 calm (h={kcs_basin['water_depth']/L_k:.2f}L, dz={kcs_basin['dz_f']*1e3:.1f}mm): Fx={c0_k['mean_fx_N']:.1f} N (CT={c0_k['mean_fx_N']/q_k*1e3:.3f}e-3 vs FORCE 3.835e-3) | {c0_k['stdout']}")
        kcs_rows = [c0_k]
        for cname, cd, lam_L, amp in kcs_specs:
            res_c = run_basin_case(kcs_basin, f"kcs_{cname}", U_k, lam_L, amp)
            ts_m, fx_m, w_ome_c = res_c.pop("_ts_m"), res_c.pop("_fx_m"), res_c.pop("_w_ome")
            # Window-matched calm drag subtraction on the identical mesh & time window
            fx_calm_matched = np.interp(ts_m, c0_ts, c0_fx)
            r_aw = _harmonic_dc_fit(ts_m, fx_m - fx_calm_matched, w_ome_c)
            efd_h = cd["efd_time_history_summary"]["heave"]["amp_1st"]
            efd_p = cd["efd_time_history_summary"]["pitch"]["amp_1st"]
            efd_dct = (cd["efd_time_history_summary"]["ct"]["mean_0th"] - 0.003835) * 1e3
            pred_dct = r_aw / q_k * 1e3
            res_c.update({"efd_heave_rao": efd_h, "efd_pitch_rao": efd_p, "pred_dCT_e3": pred_dct, "efd_dCT_e3": efd_dct})
            print(f"    {cname} (lam/L={lam_L:.2f}): Heave RAO={res_c['rao_heave']:.3f} (EFD {efd_h:.3f}) | Pitch RAO={res_c['rao_pitch']:.3f} (EFD {efd_p:.3f}) | dCT={pred_dct:+.2f}e-3 (EFD {efd_dct:+.2f}e-3) | {res_c['stdout']}")
            kcs_rows.append(res_c)
        results["kcs_case_2_10"] = kcs_rows

    # 7b. ITTC S-175 Regular Head Waves (1:50 model scale, loaded from s175_container_ship.json)
    if "s175" in hulls_sel:
        s175_lit = load_lit("s175_container_ship.json")
        s175_ft = s175_lit["ittc_seakeeping_conditions"]["fujii_takahashi_1975_head_waves_Fn0275"]
        L_s, B_s, T_s, F_s, V_s = 3.50, 0.508, 0.190, 0.118, 0.1918
        U_s = float(s175_ft["Fn"]) * math.sqrt(G * L_s)
        max_amp_s = max(0.5 * float(s175_ft["H_over_lambda"]) * (float(pt_s["lambda_over_Lpp"]) * L_s) for pt_s in s175_ft["points"])
        s175_basin = _build_hull_basin("s175", L_s, B_s, T_s, F_s, 0.5146 * L_s, 0.0, 1000.0 * V_s, 0.24 * L_s, max_amp_s)
        s175_rows = []
        print(f"  [ITTC S-175] 1:50 Model Scale (Lpp={L_s} m, Fn={s175_ft['Fn']}, h={s175_basin['water_depth']/L_s:.2f}L, dz={s175_basin['dz_f']*1e3:.1f}mm):")
        for pt_s in s175_ft["points"]:
            lam_L = float(pt_s["lambda_over_Lpp"])
            ref_h = float(pt_s["heave_rao_z_over_A"])
            ref_p = float(pt_s["pitch_rao_th_over_kA"])
            amp = 0.5 * float(s175_ft["H_over_lambda"]) * (lam_L * L_s)
            res_s = run_basin_case(s175_basin, f"s175_{lam_L:.1f}", U_s, lam_L, amp)
            res_s.pop("_ts_m", None); res_s.pop("_fx_m", None); res_s.pop("_w_ome", None)
            res_s.update({"ittc_ref_heave": ref_h, "ittc_ref_pitch": ref_p})
            print(f"    lam/L={lam_L:.1f}: Heave RAO={res_s['rao_heave']:.3f} (ITTC ~{ref_h:.2f}) | Pitch RAO={res_s['rao_pitch']:.3f} (ITTC ~{ref_p:.2f}) | {res_s['stdout']}")
            s175_rows.append(res_s)
        results["s175_head_waves"] = s175_rows

    # 7c. Fridsma (1969) Model A Planing Hull (Config A: C_Delta = 0.608 -> V = 0.007263 m^3, 7.26 kg, W = 71.22 N)
    if "fridsma" in hulls_sel:
        fr_lit = load_lit("fridsma_planing_series.json")
        L_f, B_f, T_f, F_f = 1.143, 0.2286, 0.0521, 0.091
        V_f = 0.608 * (B_f ** 3)  # exact C_Delta = 0.608 -> 0.00726258 m^3 (7.26 kg = 16.01 lb)
        U_f = 3.985  # V/sqrt(L_ft) = 4.0
        W_f = 1000.0 * G * V_f
        amp_f = 0.5 * 0.111 * B_f
        fr_basin = _build_hull_basin("fridsma_a", L_f, B_f, T_f, F_f, 0.59 * L_f, 0.02, 1000.0 * V_f, 0.251 * L_f, amp_f)
        c0_f = run_basin_case(fr_basin, "fridsma_calm", U_f, None, 0.0)
        c0_f.pop("_ts", None); c0_f.pop("_fx", None)
        c0_f.update({"R_over_Delta": c0_f["mean_fx_N"] / W_f, "efd_R_over_Delta": 0.158, "efd_trim_deg": 4.0})
        print(f"  [Fridsma Model A] Smooth water (C_Delta=0.608, 7.26 kg, V/sqrt(L)=4): R/Delta={c0_f['mean_fx_N']/W_f:.3f} (EFD 0.158) | trim={c0_f['mean_pitch_deg']:+.2f} deg (EFD +4.0 deg) | rise={c0_f['mean_heave_mm']:+.1f} mm | {c0_f['stdout']}")
        fr_rows = [c0_f]
        t2_a = {r["lambda_over_L"]: r for r in fr_lit["table2_regular_head_waves"] if r["config"] == "A" and abs(r["H_over_b"] - 0.111) < 0.01}
        for lam_L in [2.0, 3.0, 4.0]:
            res_f = run_basin_case(fr_basin, f"fridsma_l{lam_L:.0f}", U_f, lam_L, amp_f)
            res_f.pop("_ts_m", None); res_f.pop("_fx_m", None); res_f.pop("_w_ome", None)
            efd = t2_a[lam_L]
            rw_d = res_f["mean_fx_N"] / W_f
            res_f.update({"Rw_over_Delta": rw_d, "efd_Rw_over_Delta": efd["Rw_over_Delta"], "efd_heave_rao": efd["heave_over_H"], "efd_pitch_rao": efd["pitch_rao_slope"]})
            print(f"    lam/L={lam_L:.1f}: Heave RAO={res_f['rao_heave']:.3f} (EFD {efd['heave_over_H']:.2f}) | Pitch RAO={res_f['rao_pitch']:.3f} (EFD {efd['pitch_rao_slope']:.2f}) | Rw/Delta={rw_d:.3f} (EFD {efd['Rw_over_Delta']:.3f}) | {res_f['stdout']}")
            fr_rows.append(res_f)
        results["fridsma_a_waves"] = fr_rows
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="suboff,interfoam,wet_transom,wadlin", help="comma-separated suites")
    ap.add_argument("--sk-hulls", default="kcs,s175,fridsma", help="comma-separated seakeeping hulls (kcs,s175,fridsma)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    VALID_SUITES = {"suboff", "interfoam", "wet_transom", "wadlin", "seakeeping"}
    suites = [s.strip() for s in args.only.split(",") if s.strip()]
    unknown = [s for s in suites if s not in VALID_SUITES]
    if unknown:
        print(f"Unknown suite(s): {', '.join(unknown)}; valid: {', '.join(sorted(VALID_SUITES))}", file=sys.stderr)
        return 2
    lam_bin = find_lam_bin(ROOT)
    work_dir = user_work_dir("lit_viscous")
    os.makedirs(work_dir, exist_ok=True)

    out = {"suites": {}}
    if "suboff" in suites:
        out["suites"]["suboff"] = run_suboff_suite(lam_bin, work_dir)
    if "interfoam" in suites:
        out["suites"]["interfoam"] = run_interfoam_hulls_suite(lam_bin, work_dir)
    if "wet_transom" in suites:
        out["suites"]["wet_transom"] = run_wet_transom_suite(lam_bin, work_dir)
    if "wadlin" in suites:
        out["suites"]["wadlin"] = run_wadlin_hydrofoil_suite(lam_bin, work_dir)
    if "seakeeping" in suites:
        sk_hulls = {h.strip().lower() for h in args.sk_hulls.split(",") if h.strip()}
        out["suites"]["seakeeping"] = run_seakeeping_suite(lam_bin, work_dir, sk_hulls=sk_hulls)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
