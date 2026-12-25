#!/usr/bin/env python3
"""
Journée (1992, TU Delft Report No. 0909) Wigley Model IV Deep-Water Head-Wave EFD
Validation for `lam_seakeeping` (`sk0_sdf_two_level_craft`..`sk6`, Apple Silicon Metal GPU).

Bakes the true Delft Model IV geometry (`L = 3.00 m`, `B = 0.60 m`, `T = 0.1875 m`,
`a2 = 0.2`, `V = 0.1560 m^3`, `m = 156.0 kg`, `KG = T = 0.1875 m`, `k_yy = 0.25 L`)
into a two-level SDF brick and runs a deep-water (`h = 1.80 m`, `W = 4.80 m`, `dx = 5 cm`)
4-wall absorbing basin campaign at `Fn = 0.20` (`U = 1.0850 m/s`, `gamma = 1.0`):

  1. Hydrostatic buoyancy check vs exact `rho * g * 0.1560 = 1530.36 N`
  2. Calm-water 2-DOF (`heave + pitch`) resistance tare (`12 s`) vs Journée EFD `5.30 N`
  3. Regular head-wave sweep at `lambda/L in {1.00, 1.25, 1.50, 2.00}` using each row's
     exact Group 2 experimental wave amplitude (`2.36, 2.26, 2.61, 2.59 cm`), settled
     within `2%` over 3 consecutive periods, scored against `validation/literature/journee_1992_wigley.json`
     (`S1_seakeeping` targets: `<= 10%` heave/pitch RAO, `<= 20%` added resistance `sigma_aw`).

Writes `lam_seakeeping/journee_efd_results.json`.

Usage:
  python3 scripts/validate_seakeeping_journee.py [--skip-compile] [--lambdas 1.00,1.25,1.50,2.00]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

import run_seakeeping_waves as rsw  # noqa: E402
from sdf_brick_py import build_two_level_brick_py  # noqa: E402

JOURNEE_JSON = os.path.join(ROOT, "validation", "literature", "journee_1992_wigley.json")
OUT_JSON = os.path.join(rsw.SK_DIR, "journee_efd_results.json")

# Deep Delft-scale basin: 160 x 96 x 44 = 675,840 cells (8.0 m x 4.8 m x 2.2 m, dx = 5 cm).
# iz=0 bed center at -1.825 m (bed face z = -1.80 m, h = 1.80 m), iz=1..36 water (1.80 m),
# iz=37..42 air (0.30 m), iz=43 atm. At lambda/L in [1.0, 2.0], kh in [1.88, 3.77] (tanh(kh) >= 0.955).
GRID_JOURNEE = {
    "tag": "journee676k",
    "nx": 160,
    "ny": 96,
    "nz": 44,
    "n_cells": 160 * 96 * 44,
    "x_min_cell": -3.575,
    "y_min_cell": -2.375,
    "z_min_cell": -1.825,
    "water_depth_m": 1.80,
    "ix_probe_up": 28,
    "iy_probe_up": 20,
    "ix_probe_mid": 72,
    "iy_probe_mid": 20,
}

# Journée (1992) Model IV exact particulars (a2 = 0.2, freshwater rho = 1000 kg/m^3, g = 9.81 m/s^2)
L_M4 = 3.000
B_M4 = 0.600
T_M4 = 0.1875
F_M4 = 0.160
A2_M4 = 0.2
VOL_M4 = (104.0 / 225.0) * L_M4 * B_M4 * T_M4  # 0.156000 m^3
MASS_M4 = rsw.RHO_W * VOL_M4                    # 156.0 kg
KYY_M4 = 0.25 * L_M4                            # 0.75 m
I55_M4 = MASS_M4 * (KYY_M4 ** 2)                # 87.75 kg*m^2
I44_M4 = MASS_M4 * ((0.35 * B_M4) ** 2)
I66_M4 = I55_M4
FN_TARGET = 0.20
U_M4 = FN_TARGET * math.sqrt(rsw.GRAV * L_M4)   # 1.084988 m/s


def analytic_wigley_model4_phi(x, y, z, L_h=L_M4, B_h=B_M4, T_h=T_M4, F_h=F_M4, a2=A2_M4):
    """Sampson-normalized SDF for Journée Model IV: y_h = (B/2)*(1 - xi^2)*(1 + a2*xi^2)*(1 - s^2)."""
    half_L = 0.5 * L_h
    hx = max(-half_L, min(half_L, x))
    hz = max(-T_h, min(F_h, z))
    dx_box = abs(x) - half_L
    dz_box = max(-T_h - z, z - F_h)

    xi = (2.0 * hx) / L_h
    xi2 = xi * xi
    fx = max(0.0, (1.0 - xi2) * (1.0 + a2 * xi2))
    dfx_dx = -(4.0 / L_h) * xi * (1.0 - a2 + 2.0 * a2 * xi2)

    s = max(0.0, -hz / T_h)
    fz = 1.0 - s * s
    w_sub = max(0.0, min(1.0, 0.5 - z / (0.5 * T_h)))
    dfz_dz = w_sub * (2.0 * s / T_h)

    half_B = 0.5 * B_h
    yh = half_B * fx * fz
    hy_x = half_B * dfx_dx * fz
    hy_z = half_B * fx * dfz_dz

    g_side = abs(y) - yh
    grad_norm = math.sqrt(1.0 + hy_x * hy_x + hy_z * hy_z)
    d_side = g_side / grad_norm
    d_max = max(d_side, max(dx_box, dz_box))
    if d_max > 0.0:
        return math.sqrt(max(d_side, 0.0) ** 2 + max(dx_box, 0.0) ** 2 + max(dz_box, 0.0) ** 2)
    return d_max


def bake_model4_two_level_brick():
    return build_two_level_brick_py(
        exact_fn=analytic_wigley_model4_phi,
        fine_dims=(96, 24, 24),
        fine_origin=(-0.55 * L_M4, 0.0, -T_M4 - 0.13),
        fine_spacing=((1.10 * L_M4) / 95.0, (0.5 * B_M4 + 0.15) / 23.0, (T_M4 + F_M4 + 0.27) / 23.0),
        coarse_dims=(16, 8, 8),
        coarse_origin=(-0.80 * L_M4, 0.0, -0.80),
        coarse_spacing=((1.60 * L_M4) / 15.0, 1.20 / 7.0, 1.50 / 7.0),
        block_size=4,
        band=0.12,
        sym_axis=1,
        sym_value=0.0,
    )


def run_craft_metal_case(
    craft_bins, craft_bin_path, tag, steps, w_amp, w_kx, w_om0, ome, fz_tare, my_tare,
    settle_cfg=None, bc_mode="basin_stokes_4wall",
):
    build_dir = rsw.get_build_dir()
    in_p = os.path.join(build_dir, f"jm4_{tag}_in.bin")
    out_p = os.path.join(build_dir, f"jm4_{tag}_out.bin")
    tr_p = os.path.join(build_dir, f"jm4_{tag}_trace.csv")
    rsw.build_craft_initial_buffer(
        craft_bins, craft_bin_path, in_p,
        w_amp=w_amp, w_kx=w_kx, w_ky=0.0, w_om0=w_om0, u_inf=U_M4, bc_mode=bc_mode,
    )
    cmd = [
        craft_bins["fsi_metal"],
        craft_bins["pipe_metal_shader"],
        in_p,
        out_p,
        str(steps),
        str(rsw.DOF_2DOF_HEAVE_PITCH),
        f"{MASS_M4:.6f}",
        f"{I44_M4:.6f}",
        f"{I55_M4:.6f}",
        f"{I66_M4:.6f}",
        f"{ome:.6f}",
        "0.000000",
        f"{rsw.DEFAULT_ACC_FILTER_GAMMA_2DOF:.6f}",
        "0.000000",
        f"{fz_tare:.6f}",
        f"{my_tare:.6f}",
        "0",
        "25",
        tr_p,
        "0.000000",
        craft_bin_path,
    ]
    if settle_cfg is not None:
        cmd.extend([
            f"{settle_cfg['tol']:.6f}",
            f"{settle_cfg['k_wave']:.6f}",
            str(int(settle_cfg.get("min_periods", rsw.DEFAULT_SETTLE_MIN_PERIODS))),
            str(int(settle_cfg.get("consec_diffs", rsw.DEFAULT_SETTLE_CONSEC_DIFFS))),
            "0.000000",
        ])
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    if res.stderr.strip():
        print(res.stderr.strip(), file=sys.stderr)
    perf = rsw.parse_perf_line(res.stdout)
    rows = rsw.read_trace_csv(tr_p)
    return perf, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--lambdas", default="1.00,1.25,1.50,2.00", help="Comma-separated lambda/L ratios to run")
    ap.add_argument("--calm-duration", type=float, default=12.0, help="Calm-water tare duration [s]")
    args = ap.parse_args()

    ratios = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]
    with open(JOURNEE_JSON, encoding="utf-8") as f:
        jdata = json.load(f)["models"]["IV"]
    efd_g2 = {
        round(row["lambda_over_L"], 3): row
        for row in jdata["table8_motions_added_resistance"]["Fn_0.20"]
        if row["amplitude_group"] == 2
    }

    craft_bins = rsw.load_existing_craft_bins(GRID_JOURNEE)
    if not (args.skip_compile and rsw.craft_bins_match_digest(craft_bins)):
        craft_bins = rsw.compile_craft_fsi_binaries_for_grid(GRID_JOURNEE)

    print("\n=== Baking Journée (1992) Model IV (a2 = 0.2, V = 0.156 m^3) Two-Level SDFBrick ===")
    brick = bake_model4_two_level_brick()
    craft_bin_path = os.path.join(rsw.get_build_dir(), "journee_model4_a2_0p2.bin")
    meta = rsw.write_craft_bin(craft_bin_path, brick, foils=rsw.make_default_craft_foils(False), demi_off=0.0)
    print(f"  Brick: P={meta['P']} fine pool, S={meta['S']} slots, C={meta['C']} coarse")

    exact_buoy = MASS_M4 * rsw.GRAV
    fz_tare, my_tare = rsw.eval_craft_calm_tare(
        craft_bins, craft_bin_path, u_inf=U_M4, bc_mode="basin_stokes_4wall",
    )
    buoy_err_pct = 100.0 * (fz_tare - exact_buoy) / exact_buoy
    print(f"  Rest buoyancy: {fz_tare:.2f} N vs exact {exact_buoy:.2f} N ({buoy_err_pct:+.2f}%), My_tare={my_tare:+.4f} N*m")

    # 1. Calm-water Fr = 0.20 tare
    calm_steps = int(round(args.calm_duration / rsw.DT))
    print(f"\n=== Calm-Water Fr = 0.20 Reference ({GRID_JOURNEE['tag']}, h = {GRID_JOURNEE['water_depth_m']:.2f} m, {args.calm_duration:.0f} s) ===")
    perf_calm, rows_calm = run_craft_metal_case(
        craft_bins, craft_bin_path, "calm", calm_steps,
        w_amp=0.0, w_kx=2.0, w_om0=4.4, ome=5.0,
        fz_tare=fz_tare, my_tare=my_tare,
    )
    tail_n = max(1, int(round(4.0 / rsw.DT)))
    r_calm = float(np.mean([r["fx"] for r in rows_calm[-tail_n:]]))
    r_calm_std = float(np.std([r["fx"] for r in rows_calm[-tail_n:]]))
    z_calm_mm = float(np.mean([r["z_cg"] for r in rows_calm[-tail_n:]])) * 1e3
    th_calm_deg = math.degrees(float(np.mean([r["pitch"] for r in rows_calm[-tail_n:]])))
    r_efd_calm = float(jdata["calm_resistance_N"]["Fn_0.20"])
    print(
        f"  R_calm (last 4 s) = {r_calm:.3f} +- {r_calm_std:.3f} N vs Journée EFD {r_efd_calm:.2f} N "
        f"({r_calm / r_efd_calm:.2f}x) | squat = {z_calm_mm:+.2f} mm, trim = {th_calm_deg:+.3f} deg "
        f"| {perf_calm['gpu_ms']/1e3:.1f} s GPU ({perf_calm['ms_per_step']:.2f} ms/step)"
    )

    # 2. Regular head-wave sweep vs Journée Table 8-IV Group 2 EFD
    h_depth = GRID_JOURNEE["water_depth_m"]
    sweep = []
    clamp_violations = []
    print("\n=== Journée (1992) Table 8-IV Head-Wave Sweep (Model IV a2 = 0.2, Fn = 0.20, Deep Water) ===")
    print(f"{'lam/L':>6} | {'A_0 (cm)':>8} | {'A_up (cm)':>9} | {'Heave VOF/EFD (err)':>21} | {'Pitch VOF/EFD (err)':>21} | {'sig_aw VOF/EFD':>15} | {'T/per':>9}")
    print("-" * 106)
    max_steps_2dof = int(round(rsw.DEFAULT_MAX_SIM_TIME_2DOF_S / rsw.DT))
    for r_lam in ratios:
        ref = efd_g2[round(r_lam, 3)]
        w_amp = 0.01 * float(ref["wave_amp_cm"])
        lam = r_lam * L_M4
        k_w = 2.0 * math.pi / lam
        om0 = math.sqrt(rsw.GRAV * k_w * math.tanh(k_w * h_depth))
        ome = om0 + k_w * U_M4
        tag = f"lam_{str(r_lam).replace('.', 'p')}"
        perf, rows = run_craft_metal_case(
            craft_bins, craft_bin_path, tag, max_steps_2dof,
            w_amp=w_amp, w_kx=k_w, w_om0=om0, ome=ome,
            fz_tare=fz_tare, my_tare=my_tare,
            settle_cfg={"tol": rsw.DEFAULT_SETTLE_TOL, "k_wave": k_w},
        )
        hits = rsw.extract_position_limit_hits(perf)
        if hits["total"] > 0:
            clamp_violations.append(f"journee_{tag}: position_limit_hits={hits}")
        m = rsw.analyze_wave_run(
            rows, ome, k_w, w_amp, B_M4, r_calm,
            position_limit_hits=hits, acc_filter_gamma=rsw.DEFAULT_ACC_FILTER_GAMMA_2DOF,
            label=f"journee_{tag}", max_sim_time_s=rsw.DEFAULT_MAX_SIM_TIME_2DOF_S,
        )
        heave_vof = m["heave_rao_probe"]
        pitch_vof = m["pitch_rao_probe"]
        sig_vof = m["sigma_aw"]
        heave_efd = float(ref["heave_rao"])
        pitch_efd = float(ref["pitch_rao_slope"])
        sig_efd = float(ref["added_res_sigma_aw"])
        eh = 100.0 * (heave_vof - heave_efd) / heave_efd
        ep = 100.0 * (pitch_vof - pitch_efd) / pitch_efd
        te_s = 2.0 * math.pi / ome
        sim_s = rows[-1]["t"]
        n_per = sim_s / te_s
        print(
            f"{r_lam:6.2f} | {w_amp*100:8.2f} | {m['a_probe_up_m']*100.0:9.2f} | "
            f"{heave_vof:5.3f}/{heave_efd:5.3f} ({eh:+6.1f}%) | "
            f"{pitch_vof:5.3f}/{pitch_efd:5.3f} ({ep:+6.1f}%) | "
            f"{sig_vof:6.2f}/{sig_efd:6.2f} | {sim_s:4.1f}s/{n_per:3.0f}T"
        )
        sweep.append({
            "lambda_over_L": r_lam,
            "kh": round(k_w * h_depth, 3),
            "tanh_kh": round(math.tanh(k_w * h_depth), 4),
            "omega0_rad_s": round(om0, 4),
            "omega_e_rad_s": round(ome, 4),
            "wave_amp_m": round(w_amp, 5),
            "sim_time_s": round(sim_s, 3),
            "periods": round(n_per, 2),
            "perf": perf,
            "vof_cfd": m,
            "journee_efd_group2": ref,
            "heave_rel_err": round(abs(heave_vof - heave_efd) / heave_efd, 4),
            "pitch_rel_err": round(abs(pitch_vof - pitch_efd) / pitch_efd, 4),
            "sigma_aw_rel_err": round(abs(sig_vof - sig_efd) / sig_efd, 4) if sig_efd > 0 else None,
        })

    out = {
        "benchmark": "Journee (1992, DUT Report 0909) Wigley Model IV Deep-Water Head Waves (Fn = 0.20, Group 2)",
        "grid": {
            "tag": GRID_JOURNEE["tag"],
            "nx": GRID_JOURNEE["nx"],
            "ny": GRID_JOURNEE["ny"],
            "nz": GRID_JOURNEE["nz"],
            "cells": GRID_JOURNEE["n_cells"],
            "dx_m": rsw.DX,
            "dt_s": rsw.DT,
            "width_m": GRID_JOURNEE["ny"] * rsw.DX,
            "water_depth_m": h_depth,
            "bc_mode": "basin_stokes_4wall",
        },
        "vessel": {
            "model": "Wigley IV (a2 = 0.2)",
            "L_m": L_M4,
            "B_m": B_M4,
            "T_m": T_M4,
            "a2": A2_M4,
            "hydrostatics": {
                "volume_m3": round(VOL_M4, 6),
                "mass_kg": round(MASS_M4, 3),
                "I55_kgm2": round(I55_M4, 3),
                "exact_buoyancy_N": round(exact_buoy, 3),
                "sdf_buoyancy_N": round(fz_tare, 3),
                "buoyancy_err_pct": round(buoy_err_pct, 3),
            },
        },
        "acc_filter_gamma": rsw.DEFAULT_ACC_FILTER_GAMMA_2DOF,
        "calm_water_reference": {
            "duration_s": args.calm_duration,
            "R_calm_N": round(r_calm, 4),
            "R_calm_std_N": round(r_calm_std, 4),
            "R_efd_N": r_efd_calm,
            "ratio_vs_efd": round(r_calm / r_efd_calm, 3),
            "squat_mm": round(z_calm_mm, 3),
            "trim_deg": round(th_calm_deg, 4),
            "perf": perf_calm,
        },
        "wigley_head_wave_sweep": sweep,
        "position_limit_gate": {"passed": len(clamp_violations) == 0, "violations": clamp_violations},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT_JSON}")
    if clamp_violations:
        raise RuntimeError("Position/attitude limit gate failed (clamped RAO invalid):\n  " + "\n  ".join(clamp_violations))


if __name__ == "__main__":
    main()
