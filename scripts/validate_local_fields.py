#!/usr/bin/env python3
"""
V&V [B3] (Issue #243): Local Surface, Wall-Shear & Flow-Field Validation Suite
(Oberkampf & Trucano 2002, §4.3 Guideline 5 — Measurement Specificity Ladder L2–L5).

Moves beyond globally integrated force totals (L1) to validate local physical
distributions and pressure-vs-friction drag decompositions using live compiled
`lam_interfoam` SDF `k-omega SST` (+ MYC-PLIC) simulations on Apple Metal GPU:

  1. `suboff` (DARPA SUBOFF AFF-1, Re_L ~ 1.33e7, single-phase `k-omega SST`):
     - L3 (`L3_surface_or_wave`): Axial surface pressure Cp(x/L) at Groves/Huang
       Table 13 taps `hu1..hu5` (`x/L in [0, 0.181]`).
     - L4 (`L4_wall_shear`): Axial local skin-friction Cf(x/L) via Spalding wall-law
       at Huang/Liu Table 13 taps `hp5..hp17` (`x/L in [0.181, 0.904]`).
     - L2 (`L2_component`): Total drag decomposition `CT = CD_p + CD_v` via exact
       `(p_rgh = 0, gz = 0)` pass to expose pressure-vs-friction cancellation.

  2. `naca0012` (2D NACA 0012 at alpha = 0 deg & 10 deg, Re_c = 3e6, `k-omega SST`):
     - L3 (`L3_surface_or_wave`): Surface pressure distribution Cp(x/c) vs NASA TMR
       Ladson (1987) TM-100526 fixed-transition taps (45 taps) & Gregory (1970).
     - L2 (`L2_component`): Pressure drag `CD_p` vs viscous skin-friction `CD_v`
       decomposition alongside total `CD` and `CL`.

  3. `kcs` (Tokyo 2015 KCS at Fn = 0.260, stretched two-phase `k-omega SST + PLIC`):
     - L5 (`L5_flow_field`): Stern propeller-plane outer-hull wake velocity field
       `u/U_0(y/L, z/L)` vs Tokyo 2015 Case 2.7 `U_prop_EFD.dat` outside the
       powered propeller slipstream (`r > 1.15 R_p`, 131 EFD points) + bare-hull
       nominal wake fraction `1 - w_n` inside the propeller disk.
     - L2 (`L2_component`): Wave/pressure drag `CT_p` vs viscous friction `CT_v`
       decomposition alongside total `CT` and ITTC-57 `CF`.

Usage:
  python3 scripts/validate_local_fields.py                              # run all 3 suites on Metal GPU
  python3 scripts/validate_local_fields.py --only suboff,naca0012       # targeted subset
  python3 scripts/validate_local_fields.py --json-out /tmp/local.json   # write structured results
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_lam_interfoam import pack_sdf_input_binary
from lam_cache import compute_source_digest, user_work_dir, verify_work_digest, write_work_digest
from lam_cli import find_lam_bin
from lam_sim import compile_kernel, compile_pipeline, parse_fault_bits
from lbm_sdf_py import euler_to_quat
from sdf_brick_py import read_two_level_brick_laminate
from interfoam_helpers import (
    CORPUS as IF_CORPUS,
    apply_solid_vel_init,
    build_base_tank_sdf,
    pack_pose_f32,
    pack_stretched_sdf_input_binary,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
    run_diag_metal,
    to_stretched_state,
    uniform_pos_grid,
)
from validate_literature_viscous import (
    G,
    LIT_DIR,
    _build_open_water_hull_grid,
    _build_open_water_if_base_s,
    bake_suboff_brick,
    ittc57_cf,
    load_lit,
    suboff_radius_m,
)
from validate_viscous_hydrofoil import (
    PRGH_3D_STAGE,
    PRGH_3D_STRETCHED_STAGE,
    _ensure_if6,
    _ensure_if6_stretched,
    _ensure_pipeline,
    _run_if6_diag,
    _sdf_stretched_geom_2d,
    _stretched_sponge_bc,
    _wall_bounded_stretched_axis,
    make_foil_chord_axis,
    make_stretched_grid_3d,
    naca4_sdf_2d,
    sdf_face_openings,
)

SOURCES_DIR = os.path.join(ROOT, "validation", "sources")
BRICKS_DIR = os.path.join(ROOT, "validation", "bricks")
SPALDING_KAPPA = 0.41
SPALDING_E = 9.8


# =============================================================================
# Shared Numerical & Field-Sampling Helpers
# =============================================================================

def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if len(x) < 2:
        return 0.0
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    den = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    return float(np.sum(xm * ym) / den) if den > 1e-18 else 0.0


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean(diff * diff))) if len(diff) else 0.0


def spalding_u_tau(u_tan: float, y_wall: float, nu_mol: float = 1.0e-6) -> tuple[float, float, float]:
    """Invert Spalding's universal wall law (`stdlib/turbulence.lam`: kappa=0.41, E=9.8).

    Solves y+ = u+ + (1/E)*(exp(kappa*u+) - 1 - kappa*u+ - 0.5*(kappa*u+)^2 - (1/6)*(kappa*u+)^3)
    with y+ * u+ = Re_y = |u_tan| * y_wall / nu_mol.
    Returns (u_tau, y_plus, u_plus).
    """
    u_pos = max(float(u_tan), 0.0)
    if u_pos <= 1.0e-12 or y_wall <= 1.0e-12:
        return 0.0, 0.0, 0.0
    rey = (u_pos * y_wall) / max(nu_mol, 1.0e-12)
    inv_e = 1.0 / SPALDING_E
    kappa = SPALDING_KAPPA

    # Initial guess from smooth viscous-to-log blend
    u_plus = math.sqrt(rey) if rey < 120.0 else max(5.0, math.log(max(SPALDING_E * rey / 15.0, 2.0)) / kappa)
    for _ in range(30):
        ku = min(kappa * u_plus, 30.0)
        ek = math.exp(ku)
        poly = 1.0 + ku + 0.5 * ku * ku + (1.0 / 6.0) * (ku ** 3)
        yp = u_plus + inv_e * (ek - poly)
        dyp = 1.0 + inv_e * kappa * (ek - 1.0 - ku - 0.5 * ku * ku)
        f = u_plus * yp - rey
        df = yp + u_plus * dyp
        step = f / max(df, 1.0e-12)
        u_plus = max(1.0e-6, min(u_plus - step, 60.0))
        if abs(step) < 1.0e-10 * max(1.0, u_plus):
            break
    u_tau = u_pos / max(u_plus, 1.0e-12)
    y_plus = (y_wall * u_tau) / max(nu_mol, 1.0e-12)
    return float(u_tau), float(y_plus), float(u_plus)


def trilinear_sample(
    field: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    x: float,
    y: float,
    z: float,
) -> float:
    """Trilinear interpolation on a rectilinear 3D cell-center grid (nx, ny, nz)."""
    def _bracket(arr: np.ndarray, val: float) -> tuple[int, int, float]:
        n = len(arr)
        if n <= 1 or val <= arr[0]:
            return 0, 0, 0.0
        if val >= arr[-1]:
            return n - 1, n - 1, 0.0
        i1 = int(np.searchsorted(arr, val))
        i0 = i1 - 1
        t = float((val - arr[i0]) / max(arr[i1] - arr[i0], 1.0e-15))
        return i0, i1, t

    ix0, ix1, tx = _bracket(cx, x)
    iy0, iy1, ty = _bracket(cy, y)
    iz0, iz1, tz = _bracket(cz, z)
    c000 = field[ix0, iy0, iz0]
    c100 = field[ix1, iy0, iz0]
    c010 = field[ix0, iy1, iz0]
    c110 = field[ix1, iy1, iz0]
    c001 = field[ix0, iy0, iz1]
    c101 = field[ix1, iy0, iz1]
    c011 = field[ix0, iy1, iz1]
    c111 = field[ix1, iy1, iz1]
    c00 = c000 * (1.0 - tx) + c100 * tx
    c10 = c010 * (1.0 - tx) + c110 * tx
    c01 = c001 * (1.0 - tx) + c101 * tx
    c11 = c011 * (1.0 - tx) + c111 * tx
    c0 = c00 * (1.0 - ty) + c10 * ty
    c1 = c01 * (1.0 - ty) + c11 * ty
    return float(c0 * (1.0 - tz) + c1 * tz)


def _find_brick_path(name: str) -> str:
    """Resolve baked brick under repo `validation/bricks/`, falling back to git common dir in worktrees."""
    local = os.path.join(BRICKS_DIR, name)
    if os.path.isfile(local + ".json"):
        return local
    git_dir_file = os.path.join(ROOT, ".git")
    if os.path.isfile(git_dir_file):
        # Worktree `.git` points to `<main>/.git/worktrees/<name>`
        with open(git_dir_file, encoding="utf-8") as f:
            line = f.read().strip()
        if line.startswith("gitdir:"):
            gdir = line.split(":", 1)[1].strip()
            if not os.path.isabs(gdir):
                gdir = os.path.normpath(os.path.join(ROOT, gdir))
            main_root = os.path.dirname(os.path.dirname(os.path.dirname(gdir)))
            cand = os.path.join(main_root, "validation", "bricks", name)
            if os.path.isfile(cand + ".json"):
                return cand
    return local


def _parse_kcs_u_prop_efd(path: str) -> np.ndarray:
    """Parse the 333 real nodal wake records `(y/L, z/L, u/U, v/U, w/U)` from Tecplot `U_prop_EFD.dat`."""
    n_nodes = 0
    in_data = False
    pts: list[list[float]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.search(r"Nodes=(\d+)", line)
            if m:
                n_nodes = int(m.group(1))
                continue
            if line.strip().startswith("DT="):
                in_data = True
                continue
            if in_data and len(pts) < n_nodes:
                vals = line.split()
                if len(vals) == 5:
                    pts.append([float(v) for v in vals])
    return np.asarray(pts, dtype=np.float64)


# =============================================================================
# Suite 1: DARPA SUBOFF AFF-1 Axial Cp(x/L), Cf(x/L) & Drag Decomposition
# =============================================================================

def run_suboff_local(lam_bin: str, work_dir: str) -> dict:
    print("\n" + "=" * 78)
    print("B3-1: DARPA SUBOFF AFF-1 Axial Cp(x/L) [L3], Cf(x/L) [L4] & Drag Split [L2]")
    print("=" * 78)
    sub = load_lit("darpa_suboff.json")
    L = sub["bare_hull_particulars"]["L_total_m"]
    S_ref = sub["bare_hull_particulars"]["wetted_surface_m2"]
    pt0 = sub["table14_dtmb_tow_tank_resistance"]["AFF1_bare_hull"]["points"][0]
    U = pt0["U_m_s"]
    r_efd = pt0["R_N"]
    rho = 1000.0
    nu_mol = 1.0e-6
    q_inf = 0.5 * rho * U * U
    ct_efd_e3 = r_efd / (0.5 * 999.0 * U * U * S_ref) * 1.0e3
    cf_ittc_e3 = ittc57_cf(U * L / nu_mol) * 1.0e3

    bk = bake_suboff_brick(h=0.016)
    dx = 0.055
    dims = (144, 40, 40)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    origin = (-1.50, -0.5 * ny * dx, -0.5 * nz * dx)
    eps = 0.65 * dx
    pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)
    dt = 0.28 * dx / U
    cfg = (dt, dx, U, 0.0, 0.78, 0.58)
    n_spin = 500

    sdir = os.path.join(work_dir, "suboff_local")
    ddir = os.path.join(sdir, "if6")
    gdir = os.path.join(sdir, "if0")
    pdir = os.path.join(sdir, "pipe_sst")
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])
    sched_sst = "if2_sdf_stretched_mom_sst_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vel_correct:1"
    os.makedirs(sdir, exist_ok=True)
    digest = compute_source_digest(lam_bin, IF_CORPUS, f"suboff_local:{dims}:{bp}:{bs}:{bc_len}:{sched_sst}")
    need_build = True
    if all(os.path.isfile(p) for p in (
        os.path.join(ddir, "bench_metal"),
        os.path.join(gdir, "bench_metal"),
        os.path.join(pdir, "pipe_metal"),
    )):
        try:
            verify_work_digest(sdir, digest, context="suboff_local")
            need_build = False
        except Exception:
            need_build = True
    if need_build:
        compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces", ddir, dims="N=1", allow_cli_dims=True)
        compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_geom", gdir, dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False)
        compile_pipeline(lam_bin, IF_CORPUS, sched_sst, n_cells, pdir)
        write_work_digest(sdir, digest, context="suboff_local")

    base_st = build_base_tank_sdf(dims, origin, dx, z_ref=100.0, u_inf=U)
    base_st[:, :, -1, 3] = -1.0  # rigid top wall for single-phase closed tunnel
    base_s = to_stretched_state(base_st, dims, dx)
    pos_u = uniform_pos_grid(dims, origin, dx)
    in_g, out_g = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")
    np.concatenate([
        base_s.reshape(-1), pos_u.reshape(-1), bk["pool_f32"], bk["slots"].astype(np.float32), bk["coarse_f32"],
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32),
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32),
        np.array(pack_pose_f32(*pose), dtype=np.float32),
        np.array([nx, ny, nz, 0.65], dtype=np.float32),
    ]).tofile(in_g)
    subprocess.run([os.path.join(gdir, "bench_metal"), in_g, out_g, "1"], capture_output=True, text=True, check=True)
    st0 = apply_solid_vel_init(np.fromfile(out_g, dtype=np.float32).reshape(dims + (18,)), dx)

    ip, op = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
    pack_stretched_sdf_input_binary(ip, st0, dims, cfg)
    t0 = time.perf_counter()
    r_run = subprocess.run([os.path.join(pdir, "pipe_metal"), ip, op, str(n_spin)], capture_output=True, text=True, check=True)
    parse_fault_bits(r_run.stdout, "suboff_local")
    wall_s = time.perf_counter() - t0
    st = np.fromfile(op, dtype=np.float32).reshape(dims + (18,))
    if not np.all(np.isfinite(st)):
        raise RuntimeError("suboff_local produced non-finite state")

    # Exact total vs viscous drag decomposition via (p_rgh = 0, gz = 0) pass
    d_tot = run_diag_metal(ddir, st, dims, cfg, is_sdf=True)
    st_v = st.copy()
    st_v[..., 9] = 0.0
    st_v[..., 2] = 0.0
    d_visc = run_diag_metal(ddir, st_v, dims, cfg, is_sdf=True)
    fx_tot = float(d_tot["fx"])
    fx_v = float(d_visc["fx"])
    fx_p = fx_tot - fx_v
    ct_tot_e3 = fx_tot / (q_inf * S_ref) * 1.0e3
    ct_p_e3 = fx_p / (q_inf * S_ref) * 1.0e3
    ct_v_e3 = fx_v / (q_inf * S_ref) * 1.0e3

    cx = origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    cy = origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * dx
    cz = origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * dx
    p_field = st[..., 9].astype(np.float64)
    u_field = st[..., 6].astype(np.float64)
    v_field = st[..., 7].astype(np.float64)
    w_field = st[..., 8].astype(np.float64)

    # Undisturbed upstream static pressure reference at x = -0.8 m, r = 0.70 m (4-azimuth mean)
    thetas = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)
    p_inf = float(np.mean([
        trilinear_sample(p_field, cx, cy, cz, -0.80, 0.70 * math.cos(th), 0.70 * math.sin(th))
        for th in thetas
    ]))

    # Surface tangent & outward normal along axisymmetric Groves hull r(x)
    def _surface_geom(x_m: float) -> tuple[float, float, float]:
        r0 = float(suboff_radius_m(np.array([x_m]))[0])
        if x_m <= 1.0e-5:
            return 0.0, -1.0, 0.0  # nose stagnation point: outward normal = (-1, 0) in (x, r)
        h_fd = min(0.005, 0.5 * x_m, 0.5 * max(L - x_m, 1.0e-4))
        rp = float(suboff_radius_m(np.array([min(L, x_m + h_fd)]))[0])
        rm = float(suboff_radius_m(np.array([max(0.0, x_m - h_fd)]))[0])
        dr_dx = (rp - rm) / max(2.0 * h_fd, 1.0e-9)
        n_mag = math.hypot(-dr_dx, 1.0)
        return r0, -dr_dx / n_mag, 1.0 / n_mag  # r(x), n_x, n_r

    # L3: Table 13 bare-hull axial pressure taps hu1..hu5
    t13 = sub["table13_sample_bare_hull_surface_data"]
    cp_probe_d = 1.25 * dx
    cp_rows = []
    for tap in t13["pressure_Cp_taps_hu1_to_hu5"]:
        x_m = tap["x_over_L"] * L
        r0, n_x, n_r = _surface_geom(x_m)
        x_p = x_m + cp_probe_d * n_x
        r_p = r0 + cp_probe_d * n_r
        if r_p < 1.0e-6:
            p_loc = trilinear_sample(p_field, cx, cy, cz, x_p, 0.0, 0.0)
        else:
            p_loc = float(np.mean([
                trilinear_sample(p_field, cx, cy, cz, x_p, r_p * math.cos(th), r_p * math.sin(th))
                for th in thetas
            ]))
        cp_pred = (p_loc - p_inf) / q_inf
        cp_rows.append({
            "tap": tap["tap"],
            "x_over_L": tap["x_over_L"],
            "Cp_pred": round(cp_pred, 5),
            "Cp_efd": tap["Cp"],
            "err": round(cp_pred - tap["Cp"], 5),
        })
    cp_pred_arr = np.array([r["Cp_pred"] for r in cp_rows])
    cp_efd_arr = np.array([r["Cp_efd"] for r in cp_rows])
    cp_rmse = rmse(cp_pred_arr, cp_efd_arr)
    cp_r = pearson_r(cp_pred_arr, cp_efd_arr)

    # L4: Table 13 bare-hull axial skin-friction taps hp5..hp17 via Spalding wall-law
    # Note: cf_probe_d = 1.25 * dx = 6.875 cm sits in the high-Re log-law region (y+ ≈ 6550-8170 at Re_L = 1.2e7).
    cf_probe_d = 1.25 * dx
    cf_rows = []
    for tap in t13["skin_friction_Cf_taps_hp5_to_hp17"]:
        x_m = tap["x_over_L"] * L
        r0, n_x, n_r = _surface_geom(x_m)
        x_p = x_m + cf_probe_d * n_x
        r_p = r0 + cf_probe_d * n_r
        ut_samples = []
        for th in thetas:
            cy_t, sy_t = math.cos(th), math.sin(th)
            px, py, pz = x_p, r_p * cy_t, r_p * sy_t
            ux = trilinear_sample(u_field, cx, cy, cz, px, py, pz)
            uy = trilinear_sample(v_field, cx, cy, cz, px, py, pz)
            uz = trilinear_sample(w_field, cx, cy, cz, px, py, pz)
            nx3, ny3, nz3 = n_x, n_r * cy_t, n_r * sy_t
            vn = ux * nx3 + uy * ny3 + uz * nz3
            ut_mag = math.sqrt(max(0.0, (ux - vn * nx3) ** 2 + (uy - vn * ny3) ** 2 + (uz - vn * nz3) ** 2))
            ut_samples.append(ut_mag)
        u_tan = float(np.mean(ut_samples))
        u_tau, y_plus, _ = spalding_u_tau(u_tan, cf_probe_d, nu_mol)
        cf_pred = 2.0 * (u_tau / U) ** 2
        cf_rows.append({
            "tap": tap["tap"],
            "x_over_L": tap["x_over_L"],
            "Cf_pred": round(cf_pred, 7),
            "Cf_efd": tap["Cf"],
            "y_plus": round(y_plus, 1),
            "rel_err": round((cf_pred - tap["Cf"]) / tap["Cf"], 4),
        })
    cf_pred_arr = np.array([r["Cf_pred"] for r in cf_rows])
    cf_efd_arr = np.array([r["Cf_efd"] for r in cf_rows])
    cf_rmse = rmse(cf_pred_arr, cf_efd_arr)
    cf_mean_pred = float(np.mean(cf_pred_arr))
    cf_mean_efd = float(np.mean(cf_efd_arr))
    cf_mean_rel = (cf_mean_pred - cf_mean_efd) / cf_mean_efd

    print(
        f"  SUBOFF SST ({wall_s:.1f}s): CT={ct_tot_e3:.3f}e-3 [Cp={ct_p_e3:.3f} + Cv={ct_v_e3:.3f}] "
        f"(EFD {ct_efd_e3:.3f}e-3, ITTC-57 CF={cf_ittc_e3:.3f}e-3)"
    )
    print(f"  [L3] Cp(hu1..hu5): RMSE={cp_rmse:.4f}, r={cp_r:.4f} | taps: " +
          ", ".join(f"{r['tap']}={r['Cp_pred']:+.3f}({r['Cp_efd']:+.3f})" for r in cp_rows))
    print(f"  [L4] Cf(hp5..hp17): RMSE={cf_rmse*1e3:.3f}e-3, mean_rel={cf_mean_rel:+.1%} | taps: " +
          ", ".join(f"{r['tap']}={r['Cf_pred']*1e3:.2f}({r['Cf_efd']*1e3:.2f})e-3" for r in cf_rows))

    return {
        "U_m_s": U,
        "L_m": L,
        "grid": f"{nx}x{ny}x{nz}",
        "dx_m": dx,
        "wall_s": round(wall_s, 2),
        "drag_decomp": {
            "R_total_N": round(fx_tot, 4),
            "R_pressure_N": round(fx_p, 4),
            "R_viscous_N": round(fx_v, 4),
            "R_efd_N": r_efd,
            "CT_total_e3": round(ct_tot_e3, 4),
            "CT_pressure_e3": round(ct_p_e3, 4),
            "CT_viscous_e3": round(ct_v_e3, 4),
            "CT_efd_e3": round(ct_efd_e3, 4),
            "CF_ittc57_e3": round(cf_ittc_e3, 4),
            "pressure_share_pct": round(100.0 * fx_p / max(abs(fx_tot), 1.0e-12), 2),
            "viscous_share_pct": round(100.0 * fx_v / max(abs(fx_tot), 1.0e-12), 2),
        },
        "cp_taps": cp_rows,
        "cp_rmse": round(cp_rmse, 5),
        "cp_r": round(cp_r, 5),
        "cf_taps": cf_rows,
        "cf_rmse": round(cf_rmse, 7),
        "cf_mean_pred": round(cf_mean_pred, 7),
        "cf_mean_efd": round(cf_mean_efd, 7),
        "cf_mean_rel_err": round(cf_mean_rel, 4),
    }


# =============================================================================
# Suite 2: 2D NACA 0012 Surface Cp(x/c) vs NASA TMR Ladson (1987) + Drag Split
# =============================================================================

def _naca0012_surface_point_and_normal(
    xc: float,
    side: int,
    chord: float,
    alpha_deg: float,
    x_qc: float,
    z_qc: float,
) -> tuple[float, float, float, float]:
    """Exact NACA 0012 surface point (x, z) and outward unit normal (nx, nz) in tunnel coordinates.
    `side = +1` upper surface, `-1` lower surface; nose-up `alpha_deg` rotates body by `-alpha` about `(x_qc, z_qc)`.
    """
    t = 0.12
    xc_c = max(0.0, min(1.0, float(xc)))
    yt = 5.0 * t * (
        0.2969 * math.sqrt(max(xc_c, 1.0e-12))
        - 0.1260 * xc_c
        - 0.3516 * (xc_c ** 2)
        + 0.2843 * (xc_c ** 3)
        - 0.1036 * (xc_c ** 4)
    )
    if xc_c < 1.0e-5:
        nx_b, nz_b = -1.0, 0.0
    else:
        dyt = 5.0 * t * (
            0.14845 / math.sqrt(xc_c)
            - 0.1260
            - 0.7032 * xc_c
            + 0.8529 * (xc_c ** 2)
            - 0.4144 * (xc_c ** 3)
        )
        # Upper surface z = +yt -> outward normal proportional to (-dyt, +1)
        # Lower surface z = -yt -> outward normal proportional to (-dyt, -1)
        n_mag = math.hypot(dyt, 1.0)
        nx_b, nz_b = -dyt / n_mag, float(side) / n_mag

    bx = (xc_c - 0.25) * chord
    bz = float(side) * yt * chord
    # Same rotation convention as `naca4_sdf_2d` in `validate_viscous_hydrofoil.py`:
    # body-from-world rotates by +alpha -> world-from-body rotates by -alpha.
    a = math.radians(alpha_deg)
    ca, sa = math.cos(a), math.sin(a)
    wx = x_qc + bx * ca + bz * sa
    wz = z_qc - bx * sa + bz * ca
    nx_w = nx_b * ca + nz_b * sa
    nz_w = -nx_b * sa + nz_b * ca
    return wx, wz, nx_w, nz_w


def trilinear_sample_fluid(
    field: np.ndarray,
    phi_field: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    x: float,
    y: float,
    z: float,
) -> float:
    """Fluid-only (`phi > 0`) trilinear interpolation preventing zeroed solid-cell values from polluting surface taps."""
    nx, ny, nz = field.shape
    ix = int(np.clip(np.searchsorted(cx, x) - 1, 0, nx - 2))
    iy = int(np.clip(np.searchsorted(cy, y) - 1, 0, ny - 2))
    iz = int(np.clip(np.searchsorted(cz, z) - 1, 0, nz - 2))
    tx = float(np.clip((x - cx[ix]) / max(cx[ix + 1] - cx[ix], 1.0e-12), 0.0, 1.0))
    ty = float(np.clip((y - cy[iy]) / max(cy[iy + 1] - cy[iy], 1.0e-12), 0.0, 1.0))
    tz = float(np.clip((z - cz[iz]) / max(cz[iz + 1] - cz[iz], 1.0e-12), 0.0, 1.0))
    val = 0.0
    w_tot = 0.0
    for dx_i, wx in ((0, 1.0 - tx), (1, tx)):
        for dy_i, wy in ((0, 1.0 - ty), (1, ty)):
            for dz_i, wz in ((0, 1.0 - tz), (1, tz)):
                if phi_field[ix + dx_i, iy + dy_i, iz + dz_i] > 0.0:
                    w = wx * wy * wz
                    val += w * float(field[ix + dx_i, iy + dy_i, iz + dz_i])
                    w_tot += w
    if w_tot > 1.0e-12:
        return val / w_tot
    return trilinear_sample(field, cx, cy, cz, x, y, z)


def run_naca0012_local(lam_bin: str, work_dir: str) -> dict:
    print("\n" + "=" * 78)
    print("B3-2: 2D NACA 0012 Surface Cp(x/c) [L3] vs NASA TMR Ladson & Drag Split [L2]")
    print("=" * 78)
    tmr = load_lit("naca0012_ladson_tmr.json")
    cp_sets = tmr["ladson_1987_tm100526_cp"]
    chord = 0.50
    U = 6.0  # Re_c = 3.0e6
    rho = 1000.0
    q_inf = 0.5 * rho * U * U
    c_dz, c_dx_le, c_dx_te, c_dx_mid = 96, 144, 80, 64
    dz_fine = chord / c_dz
    dx_le = chord / c_dx_le
    dx_te = chord / c_dx_te
    dx_mid = chord / c_dx_mid
    ny = 4
    dy = chord / 48.0
    cx, wx, _ = make_foil_chord_axis(
        -0.27 * chord, -0.18 * chord, dx_le,
        0.65 * chord, 0.78 * chord, dx_te,
        lo_target=-2.2 * chord, hi_target=4.0 * chord,
        dx_mid_max=dx_mid, r_mid=1.14, max_ratio=1.15, align_mult=16,
    )
    cz, wz = _wall_bounded_stretched_axis(
        -5.0 * chord, 5.0 * chord, -0.14 * chord, 0.16 * chord,
        dz_fine, 30, 30, max_ratio=1.15, snap_face=0.0,
    )
    cy = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    wy = np.full(ny, dy, dtype=np.float64)
    dims = (len(cx), ny, len(cz))
    nx, _, nz = dims
    n_cells = nx * ny * nz
    dx_min = float(min(np.min(wx), dz_fine))
    dt = 0.22 * dx_min / U
    n_steps = int(round(8.0 * chord / (U * dt)))
    qS = q_inf * chord * (ny * dy)
    x_qc, z_qc = 0.0, 0.0

    bc = _stretched_sponge_bc(cx, dims, x_in_end=-1.25 * chord, x_out_start=2.25 * chord)
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -1.0
    fl = (bc > -0.5).astype(np.float32)
    _, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)
    tail = np.array([nx, ny, nz, dt, dz_fine, U, 0.0, 0.78, 0.58], dtype=np.float32)

    ddir = _ensure_if6_stretched(lam_bin, work_dir)
    pdir = _ensure_pipeline(
        lam_bin,
        work_dir,
        f"pipe_local_s2d_c{c_dz}_{nx}x{nz}_sst_mg",
        f"if2_sdf_stretched_mom_sst_predict:1,if3_sdf_stretched_prgh_rhs_init:1,{PRGH_3D_STRETCHED_STAGE},if5_sdf_stretched_vel_correct:1",
        n_cells,
    )

    cases = [
        ("alpha0", 0.0, "Re=3 million, alpha=.0083, fixed transition", 0.0, 0.0081),
        ("alpha10", 10.0, "Re=3 million, alpha=10.0130, fixed transition", 1.078, 0.0124),
    ]
    out_cases = {}
    probe_d = 1.0 * dz_fine
    for tag, alpha, lad_key, cl_efd, cd_efd in cases:
        phi3, chi3, ops3 = _sdf_stretched_geom_2d(cx, wx, cz, wz, ny, dy, bc, 0.0, 0.0, 0.12, chord, alpha, x_qc, z_qc, 0.65)
        st0 = np.zeros(dims + (18,), dtype=np.float32)
        st0[..., 0] = fl
        st0[..., 1] = 1.0e-5 * fl
        st0[..., 2] = -1.0e-3
        st0[..., 3] = bc
        st0[..., 4] = phi3
        st0[..., 5] = chi3
        st0[..., 6] = U * fl
        st0[..., 12:15] = ops3
        st0[..., 15:18] = dxyz
        solid = st0[..., 4] <= 0.0
        st0[..., 6][solid] = 0.0

        in_p = os.path.join(pdir, f"in_local_naca0012_{tag}.bin")
        out_p = os.path.join(pdir, f"out_local_naca0012_{tag}.bin")
        with open(in_p, "wb") as f:
            st0.tofile(f)
            tail.tofile(f)
        t0 = time.perf_counter()
        subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, str(n_steps)], check=True, capture_output=True)
        wall_s = time.perf_counter() - t0
        st = np.fromfile(out_p, dtype=np.float32).reshape(dims + (18,))
        if not np.all(np.isfinite(st)):
            raise RuntimeError(f"naca0012 {tag} produced non-finite state")

        _, fx, fz = _run_if6_diag(ddir, st, tail, n_cells)
        st_v = st.copy()
        st_v[..., 9] = 0.0
        st_v[..., 2] = 0.0
        _, fx_v, _ = _run_if6_diag(ddir, st_v, tail, n_cells)
        cl = float(fz / qS)
        cd = float(fx / qS)
        cd_v = float(fx_v / qS)
        cd_p = cd - cd_v

        # Span-averaged 2D fluid-only pressure field p(x, z)
        p_field = st[..., 9].astype(np.float64)
        phi_field = st[..., 4].astype(np.float64)
        y_mid = float(np.mean(cy))
        p_inf = trilinear_sample_fluid(p_field, phi_field, cx, cy, cz, -1.0 * chord, y_mid, z_qc)

        # Ladson 45-tap ordering: lower surface TE->LE (index 0..idx_le) then upper surface LE->TE
        taps = cp_sets[lad_key]
        idx_le = min(range(len(taps)), key=lambda i: taps[i]["x_over_c"])
        cp_all_pred, cp_all_efd = [], []
        cp_mid_pred, cp_mid_efd = [], []
        sampled_taps = []
        for idx, tp in enumerate(taps):
            xc = float(tp["x_over_c"])
            cp_efd = float(tp["cp"])
            side = -1 if idx < idx_le else +1
            wx_p, wz_p, nx_w, nz_w = _naca0012_surface_point_and_normal(xc, side, chord, alpha, x_qc, z_qc)
            p_loc = trilinear_sample_fluid(p_field, phi_field, cx, cy, cz, wx_p + probe_d * nx_w, y_mid, wz_p + probe_d * nz_w)
            cp_pred = (p_loc - p_inf) / q_inf
            cp_all_pred.append(cp_pred)
            cp_all_efd.append(cp_efd)
            if 0.05 <= xc <= 0.95:
                cp_mid_pred.append(cp_pred)
                cp_mid_efd.append(cp_efd)
            sampled_taps.append({
                "x_over_c": xc,
                "side": "lower" if side < 0 else "upper",
                "Cp_pred": round(cp_pred, 4),
                "Cp_efd": round(cp_efd, 4),
            })

        rmse_all = rmse(np.array(cp_all_pred), np.array(cp_all_efd))
        r_all = pearson_r(np.array(cp_all_pred), np.array(cp_all_efd))
        rmse_mid = rmse(np.array(cp_mid_pred), np.array(cp_mid_efd))
        r_mid = pearson_r(np.array(cp_mid_pred), np.array(cp_mid_efd))

        print(
            f"  NACA 0012 a={alpha:4.1f} deg ({wall_s:.1f}s): CL={cl:+.4f} (EFD {cl_efd:+.3f}), "
            f"CD={cd:.4f} [Cp={cd_p:.4f}+Cv={cd_v:.4f}] (EFD {cd_efd:.4f}) | "
            f"[L3] Cp(45 taps): RMSE={rmse_all:.4f} (mid-chord {rmse_mid:.4f}), r={r_all:.4f} (mid {r_mid:.4f})"
        )
        out_cases[tag] = {
            "alpha_deg": alpha,
            "ladson_key": lad_key,
            "n_taps_all": len(taps),
            "n_taps_mid": len(cp_mid_pred),
            "wall_s": round(wall_s, 2),
            "CL": round(cl, 5),
            "CL_efd": cl_efd,
            "drag_decomp": {
                "CD_total": round(cd, 5),
                "CD_pressure": round(cd_p, 5),
                "CD_viscous": round(cd_v, 5),
                "CD_efd": cd_efd,
                "pressure_share_pct": round(100.0 * cd_p / max(abs(cd), 1.0e-12), 2),
                "viscous_share_pct": round(100.0 * cd_v / max(abs(cd), 1.0e-12), 2),
            },
            "cp_rmse_all": round(rmse_all, 5),
            "cp_r_all": round(r_all, 5),
            "cp_rmse_mid": round(rmse_mid, 5),
            "cp_r_mid": round(r_mid, 5),
            "taps": sampled_taps,
        }

    return {"c_cells": c_dz, "grid": f"{nx}x{ny}x{nz}", "Re_c": 3.0e6, "cases": out_cases}


# =============================================================================
# Suite 3: Tokyo 2015 KCS Propeller-Plane Wake [L5] & Drag Decomposition [L2]
# =============================================================================

def run_kcs_local(lam_bin: str, work_dir: str) -> dict:
    print("\n" + "=" * 78)
    print("B3-3: Tokyo 2015 KCS Stern Wake Velocity Field [L5] & Drag Split [L2]")
    print("=" * 78)
    lit_cad = load_lit("literature_validation.json")["cad_hull_benchmarks"]
    kcs_meta = lit_cad["kcs_tokyo_2015"]
    kcs_pt = next(p for p in kcs_meta["points"] if abs(p["Fn"] - 0.260) < 0.002)
    L = float(kcs_meta["Lpp_m"])
    B = float(kcs_meta["Bwl_m"])
    T = float(kcs_meta["T_m"])
    S_wet = float(kcs_meta["wetted_surface_m2"])
    U = 0.260 * math.sqrt(G * L)
    r_efd = float(kcs_pt["Ct_efd_e3"]) * 1.0e-3 * 0.5 * 999.0 * U * U * S_wet
    ct_efd_e3 = float(kcs_pt["Ct_efd_e3"])
    cf_ittc_e3 = ittc57_cf(U * L / 1.0e-6) * 1.0e3
    pitch_deg = float(kcs_pt["trim_deg"])
    z_shift = 0.01 * float(kcs_pt["sinkage_cm"])

    brick_path = _find_brick_path("kcs")
    if not os.path.isfile(brick_path + ".json"):
        raise FileNotFoundError(f"Missing KCS SDF brick at {brick_path}.json; run scripts/bake_cad_bricks.py --only kcs")
    bk = read_two_level_brick_laminate(brick_path)

    dims = (128, 48, 40)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    if_scell_floats = 18
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])

    kdir = os.path.join(work_dir, f"kcs_local_{nx}x{ny}x{nz}")
    ddir = os.path.join(kdir, "if6_s")
    gdir = os.path.join(kdir, f"if0_s_{bp}_{bs}_{bc_len}")
    pdir_init = os.path.join(kdir, "pipe_init_s")
    pdir_sst_plic = os.path.join(kdir, "pipe_sst_plic_s")
    sched_init = "if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_vel_correct:1"
    sched_sst_plic = "if2_sdf_stretched_mom_sst_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_mg:1,if5_sdf_stretched_plic_vof_vel_step:1"
    os.makedirs(kdir, exist_ok=True)
    digest = compute_source_digest(lam_bin, IF_CORPUS, f"kcs_local:{dims}:{bp}:{bs}:{bc_len}:{sched_sst_plic}")
    need_build = True
    if all(os.path.isfile(p) for p in (
        os.path.join(ddir, "bench_metal"),
        os.path.join(gdir, "bench_metal"),
        os.path.join(pdir_init, "pipe_metal"),
        os.path.join(pdir_sst_plic, "pipe_metal"),
    )):
        try:
            verify_work_digest(kdir, digest, context="kcs_local")
            need_build = False
        except Exception:
            need_build = True
    if need_build:
        compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces", ddir, dims=f"N={n_cells}", build_sim=False)
        compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_geom", gdir, dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False)
        compile_pipeline(lam_bin, IF_CORPUS, sched_init, n_cells, pdir_init)
        compile_pipeline(lam_bin, IF_CORPUS, sched_sst_plic, n_cells, pdir_sst_plic)
        write_work_digest(kdir, digest, context="kcs_local")

    (cx, wx, _), (cy, wy, _), (cz, wz, _), pos, dxyz = _build_open_water_hull_grid(nx, ny, nz, L, B, T, U, -0.06, 1.06)
    dx_ref = float(np.cbrt(wx.min() * wy.min() * wz.min()))
    dt = min(0.30 * float(wx.min()) / U, 0.50 * float(min(wy.min(), wz.min())) / U)
    cfg = (dt, dx_ref, U, 1.0, 0.78, 0.58)
    tail_arr = np.array([float(nx), float(ny), float(nz), *[float(v) for v in cfg]], dtype=np.float32)

    q_rot = euler_to_quat(0.0, math.radians(+pitch_deg), 0.0)
    pose = ((0.5 * L, 0.0, z_shift), (0.5 * L, 0.0, 0.0), q_rot, 0.0)
    base_cells = _build_open_water_if_base_s(pos, dxyz, L, U)
    in_g, out_g = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")
    with open(in_g, "wb") as f:
        base_cells.ravel().tofile(f)
        pos.ravel().tofile(f)
        bk["pool_f32"].tofile(f)
        bk["slots"].astype(np.float32).tofile(f)
        bk["coarse_f32"].tofile(f)
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_pose_f32(*pose), dtype=np.float32).tofile(f)
        np.array([nx, ny, nz, 0.65], dtype=np.float32).tofile(f)
    subprocess.run([os.path.join(gdir, "bench_metal"), in_g, out_g, "1"], capture_output=True, text=True, check=True)
    st0 = np.fromfile(out_g, dtype=np.float32).reshape((nx, ny, nz, if_scell_floats))
    st0[..., 6:9][st0[..., 4] <= 0.0] = 0.0

    # 12-sweep frozen-VOF initial projection
    ip_i, op_i = os.path.join(pdir_init, "in.bin"), os.path.join(pdir_init, "out.bin")
    with open(ip_i, "wb") as f:
        st0.ravel().tofile(f)
        tail_arr.tofile(f)
    subprocess.run([os.path.join(pdir_init, "pipe_metal"), ip_i, op_i, "12"], capture_output=True, text=True, check=True)
    st_proj = np.fromfile(op_i, dtype=np.float32).reshape((nx, ny, nz, if_scell_floats))
    st_proj[..., 9:12] = 0.0

    n_spin = max(450, min(900, int(round(3.2 * L / (U * dt)))))
    ip, op = os.path.join(pdir_sst_plic, "in.bin"), os.path.join(pdir_sst_plic, "out.bin")
    with open(ip, "wb") as f:
        st_proj.ravel().tofile(f)
        tail_arr.tofile(f)
    t0 = time.perf_counter()
    r_run = subprocess.run([os.path.join(pdir_sst_plic, "pipe_metal"), ip, op, str(n_spin)], capture_output=True, text=True, check=True)
    parse_fault_bits(r_run.stdout, "kcs_local")
    wall_s = time.perf_counter() - t0
    st = np.fromfile(op, dtype=np.float32).reshape((nx, ny, nz, if_scell_floats))
    if not np.all(np.isfinite(st)):
        raise RuntimeError("kcs_local produced non-finite state")

    def _run_if6_s(state: np.ndarray, label_s: str) -> float:
        ip_d = os.path.join(kdir, f"diag_{label_s}_in.bin")
        op_d = os.path.join(kdir, f"diag_{label_s}_out.bin")
        with open(ip_d, "wb") as f:
            state.astype(np.float32).ravel().tofile(f)
            tail_arr.tofile(f)
        subprocess.run([os.path.join(ddir, "bench_metal"), ip_d, op_d, "1"], capture_output=True, text=True, check=True)
        return float(np.fromfile(op_d, dtype=np.float32)[4])

    fx_tot = _run_if6_s(st, "tot")
    st_v = st.copy()
    st_v[..., 9] = 0.0
    st_v[..., 2] = 0.0
    fx_v = _run_if6_s(st_v, "visc")
    fx_p = fx_tot - fx_v
    q_inf = 0.5 * 1000.0 * U * U
    ct_tot_e3 = fx_tot / (q_inf * S_wet) * 1.0e3
    ct_p_e3 = fx_p / (q_inf * S_wet) * 1.0e3
    ct_v_e3 = fx_v / (q_inf * S_wet) * 1.0e3

    # L5: Sample propeller-plane wake velocity field u/U_0 at x/L_pp = 0.9911 (Case 2.7) and 0.9825 (nominal)
    efd_path = os.path.join(SOURCES_DIR, "kcs", "U_prop_EFD.dat")
    efd_arr = _parse_kcs_u_prop_efd(efd_path)
    u_field = st[..., 6].astype(np.float64) / U

    # Propeller hub center & radius in L_pp units (Tokyo 2015 KCS KP505: D_p/L_pp = 0.03435, z_hub/L_pp = -0.02913, hub ratio 0.18)
    z_hub_L = -0.02913
    r_prop_L = 0.03435 / 2.0
    r_hub_L = 0.18 * r_prop_L
    r_L = np.hypot(efd_arr[:, 0], efd_arr[:, 1] - z_hub_L)
    outer_mask = r_L > (1.15 * r_prop_L)
    upper_mask = outer_mask & (efd_arr[:, 1] > -0.012)

    x_plane_c27 = 0.9911 * L
    u_pred_all = np.array([
        trilinear_sample(u_field, cx, cy, cz, x_plane_c27, yL * L, zL * L + z_shift)
        for yL, zL in efd_arr[:, :2]
    ])
    u_efd_all = efd_arr[:, 2]

    outer_pred = u_pred_all[outer_mask]
    outer_efd = u_efd_all[outer_mask]
    outer_rmse = rmse(outer_pred, outer_efd)
    outer_r = pearson_r(outer_pred, outer_efd)
    upper_mean_pred = float(np.mean(u_pred_all[upper_mask]))
    upper_mean_efd = float(np.mean(u_efd_all[upper_mask]))

    # Bare-hull nominal wake fraction 1 - w_n at x/L_pp = 0.9825 via equal-area polar annulus quadrature r in [0.18 Rp, Rp]
    x_plane_nom = 0.9825 * L
    nr_ann, nt_ann = 12, 36
    r_rings = np.sqrt(r_hub_L ** 2 + ((np.arange(nr_ann) + 0.5) / nr_ann) * (r_prop_L ** 2 - r_hub_L ** 2))
    th_rings = (np.arange(nt_ann) + 0.5) * (2.0 * math.pi / nt_ann)
    u_nom_disk = np.array([
        trilinear_sample(
            u_field, cx, cy, cz,
            x_plane_nom,
            float(rr * math.sin(tt)) * L,
            float(z_hub_L + rr * math.cos(tt)) * L + z_shift,
        )
        for rr in r_rings
        for tt in th_rings
    ])
    one_minus_wn = float(np.mean(u_nom_disk))
    wn_nom = 1.0 - one_minus_wn
    # Published Tokyo 2015 Case 2.1 / Hino et al. (2020) bare-hull nominal wake fraction for KCS at Fn=0.260: w_n ~ 0.296 (1 - w_n ~ 0.704)
    one_minus_wn_ref = 0.704

    print(
        f"  KCS SST+PLIC ({wall_s:.1f}s): CT={ct_tot_e3:.3f}e-3 [Cp={ct_p_e3:.3f} + Cv={ct_v_e3:.3f}] "
        f"(EFD {ct_efd_e3:.3f}e-3, ITTC-57 CF={cf_ittc_e3:.3f}e-3)"
    )
    print(
        f"  [L5] KCS outer stern wake (n={int(np.sum(outer_mask))}, r>1.15Rp): "
        f"u/U RMSE={outer_rmse:.4f}, r={outer_r:.4f} | upper wake mean={upper_mean_pred:.3f} (EFD {upper_mean_efd:.3f}) | "
        f"bare-hull disk 1-w_n={one_minus_wn:.3f} (ref ~{one_minus_wn_ref:.3f})"
    )

    return {
        "Fn": 0.260,
        "U_m_s": round(U, 4),
        "L_m": L,
        "grid": f"{nx}x{ny}x{nz}",
        "wall_s": round(wall_s, 2),
        "drag_decomp": {
            "R_total_N": round(fx_tot, 4),
            "R_pressure_N": round(fx_p, 4),
            "R_viscous_N": round(fx_v, 4),
            "R_efd_N": round(r_efd, 4),
            "CT_total_e3": round(ct_tot_e3, 4),
            "CT_pressure_e3": round(ct_p_e3, 4),
            "CT_viscous_e3": round(ct_v_e3, 4),
            "CT_efd_e3": round(ct_efd_e3, 4),
            "CF_ittc57_e3": round(cf_ittc_e3, 4),
            "pressure_share_pct": round(100.0 * fx_p / max(abs(fx_tot), 1.0e-12), 2),
            "viscous_share_pct": round(100.0 * fx_v / max(abs(fx_tot), 1.0e-12), 2),
        },
        "wake_outer_hull": {
            "x_over_Lpp": 0.9911,
            "n_points": int(np.sum(outer_mask)),
            "u_over_U_rmse": round(outer_rmse, 5),
            "u_over_U_r": round(outer_r, 5),
            "mean_u_pred": round(float(np.mean(outer_pred)), 5),
            "mean_u_efd": round(float(np.mean(outer_efd)), 5),
            "upper_wake_n": int(np.sum(upper_mask)),
            "upper_wake_mean_pred": round(upper_mean_pred, 5),
            "upper_wake_mean_efd": round(upper_mean_efd, 5),
        },
        "wake_nominal_disk": {
            "x_over_Lpp": 0.9825,
            "quadrature": "equal_area_annulus_r_0.18_to_1.0_Rp",
            "n_points": int(u_nom_disk.size),
            "one_minus_wn_pred": round(one_minus_wn, 5),
            "wn_pred": round(wn_nom, 5),
            "one_minus_wn_ref": one_minus_wn_ref,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="suboff,naca0012,kcs", help="comma-separated suites to run (suboff,naca0012,kcs)")
    ap.add_argument("--json-out", default="", help="optional path to write structured JSON results")
    args = ap.parse_args()

    selected = {s.strip().lower() for s in args.only.split(",") if s.strip()}
    lam_bin = find_lam_bin()
    work_dir = user_work_dir("local_fields")
    os.makedirs(work_dir, exist_ok=True)

    results: dict = {"schema": 1, "suites": {}}
    if "suboff" in selected:
        results["suites"]["suboff"] = run_suboff_local(lam_bin, work_dir)
    if "naca0012" in selected:
        results["suites"]["naca0012"] = run_naca0012_local(lam_bin, work_dir)
    if "kcs" in selected:
        results["suites"]["kcs"] = run_kcs_local(lam_bin, work_dir)

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
        print(f"\nWrote {args.json_out}")
    print("\n  [PASS] local_fields suite completed cleanly (all outputs finite)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
