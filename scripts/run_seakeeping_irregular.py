#!/usr/bin/env python3
"""
Long-crested JONSWAP irregular head-sea campaign for `lam_seakeeping` (160 x 32 x 20 head-wave tank, Fr = 0.20).

  1. C99 vs. Apple Metal parity (10 steps, irregular sea + free heave/pitch Wigley IV) and an exact check that the
     host-advanced component phases in the output tail equal omega_e,i t + eps_i (mod 2 pi).
  2. Wave-only tank run (hull lifted 3 m clear of the domain): measured probe elevation vs. the analytic linear
     superposition at the same points (Hs, correlation, lag, encounter-frequency spectrum).
  3. Wigley IV free heave + pitch (`dof_mask = 20`) in the same deterministic sea (same seed => same incident
     waves): motion standard deviations vs. linear Salvesen-Tuck-Faltinsen strip theory integrated over the
     discrete spectrum, plus H1 cross-spectral heave/pitch transfer-function estimates over the whole band.

Usage:
  python3 scripts/run_seakeeping_irregular.py [--duration 60] [--hs 0.06] [--tp 1.45] [--gamma 3.3] [--seed 7]
                                              [--skip-compile] [--parity-only]
Build products go to $LAM_SEAKEEPING_BUILD_DIR (default /tmp/lam_seakeeping_build).
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import irregular_sea as isea  # noqa: E402
import run_seakeeping_waves as rsw  # noqa: E402

GRID = rsw.GRID_HEAD
RESULTS_PATH = os.path.join(rsw.SK_DIR, "irregular_results.json")


def probe_xy(grid, which):
    ix, iy = grid[f"ix_probe_{which}"], grid[f"iy_probe_{which}"]
    return grid["x_min_cell"] + ix * rsw.DX, grid["y_min_cell"] + iy * rsw.DX


def fsi_args(steps, dof_mask, hyd, ome, fz_tare, my_tare, free_step, gamma_relax=0.45):
    return [
        str(steps), str(dof_mask),
        f"{hyd['mass_kg']:.6f}", f"{hyd['I44_kgm2']:.6f}", f"{hyd['I55_kgm2']:.6f}", f"{hyd['I66_kgm2']:.6f}",
        f"{ome:.6f}", "0.0", f"{gamma_relax:.6f}", "0.0", f"{fz_tare:.6f}", f"{my_tare:.6f}",
        "0", str(free_step),
    ]


def build_case(path, sea, hull_in_water=True):
    return rsw.build_initial_tank_buffer(
        path, w_amp=0.0, w_kx=1.0, w_ky=0.0, w_om0=math.sqrt(rsw.GRAV),
        u_inf=sea["u_inf"], B_h=rsw.B_WIGLEY, chine=0.0,
        z_cg=0.0 if hull_in_water else 3.0,
        grid=GRID, bc_mode="channel_head", sea=sea,
    )


def run_parity(bins, sea, hyd, fz_tare, my_tare):
    n_cells = GRID["n_cells"]
    sf = 13 * n_cells
    in_p = os.path.join(rsw.BUILD_DIR, "irr_parity_in.bin")
    out_c = os.path.join(rsw.BUILD_DIR, "irr_parity_out_c.bin")
    out_m = os.path.join(rsw.BUILD_DIR, "irr_parity_out_m.bin")
    tr_c = os.path.join(rsw.BUILD_DIR, "irr_parity_c.csv")
    tr_m = os.path.join(rsw.BUILD_DIR, "irr_parity_m.csv")
    build_case(in_p, sea)
    steps = 10
    a = fsi_args(steps, rsw.DOF_2DOF_HEAVE_PITCH, hyd, 1.0, fz_tare, my_tare, free_step=0)
    subprocess.run([bins["fsi_c"], in_p, out_c, *a, tr_c], check=True, capture_output=True, text=True)
    res_m = subprocess.run([bins["fsi_metal"], bins["pipe_metal_shader"], in_p, out_m, *a, tr_m],
                           check=True, capture_output=True, text=True)
    raw_c = np.fromfile(out_c, dtype=np.float32)
    raw_m = np.fromfile(out_m, dtype=np.float32)
    ac = raw_c[:sf].reshape((n_cells, 13))
    am = raw_m[:sf].reshape((n_cells, 13))
    assert np.all(np.isfinite(ac)) and np.all(np.isfinite(am)), "Non-finite state after parity run"
    d_kin = float(np.max(np.abs(ac[:, :10] - am[:, :10])))
    d_p = float(np.max(np.abs(ac[:, 10] - am[:, 10])))
    rc, rm = rsw.read_trace_csv(tr_c)[-1], rsw.read_trace_csv(tr_m)[-1]

    # Host phase stepping: tail phase_i must equal (omega_e,i * t + eps_i) mod 2 pi at t = steps * dt (f32).
    tail = raw_m[sf:]
    t_end = steps * rsw.DT
    ph_err = 0.0
    for i, c in enumerate(sea["comps"]):
        o = rsw.CFG_TAIL_FLOATS + 1 + 5 * i
        ph_ref = isea.omega_e_of(c, sea["u_inf"]) * t_end + c[4]
        # Wrapped angular difference: the f32 host and f64 reference may wrap on opposite sides of 2 pi.
        d_ph = (float(tail[o + 4]) - ph_ref + math.pi) % (2.0 * math.pi) - math.pi
        ph_err = max(ph_err, abs(d_ph))
        assert abs(float(tail[o]) - c[0]) <= 1e-6 * max(1.0, c[0])
    out = {
        "steps": steps,
        "max_abs_alpha_chi_vel": d_kin,
        "max_abs_prgh_pa": d_p,
        "heave_diff_mm": abs(rc["z_cg"] - rm["z_cg"]) * 1e3,
        "pitch_diff_deg": abs(math.degrees(rc["pitch"] - rm["pitch"])),
        "max_tail_phase_err_rad": ph_err,
        "metal_perf": rsw.parse_perf_line(res_m.stdout),
    }
    print(f"  C99 vs Metal (10 steps, irregular sea + free heave/pitch): max|alpha,chi,u| = {d_kin:.3e}, "
          f"max|p_rgh| = {d_p:.3e} Pa, dz = {out['heave_diff_mm']:.2e} mm, dpitch = {out['pitch_diff_deg']:.2e} deg, "
          f"max tail phase err = {ph_err:.2e} rad")
    assert d_kin < 1e-4 and d_p < 0.15, "C99 vs Metal parity exceeded tolerance"
    assert ph_err < 2e-6, "Host irregular-sea phase stepping mismatch"
    return out


def run_metal_case(bins, tag, sea, steps, dof_mask, hyd, fz_tare, my_tare, hull_in_water):
    in_p = os.path.join(rsw.BUILD_DIR, f"{tag}_in.bin")
    out_p = os.path.join(rsw.BUILD_DIR, f"{tag}_out.bin")
    tr_p = os.path.join(rsw.BUILD_DIR, f"{tag}_trace.csv")
    build_case(in_p, sea, hull_in_water=hull_in_water)
    a = fsi_args(steps, dof_mask, hyd, 1.0, fz_tare, my_tare, free_step=25)
    res = subprocess.run([bins["fsi_metal"], bins["pipe_metal_shader"], in_p, out_p, *a, tr_p],
                         check=True, capture_output=True, text=True)
    raw = np.fromfile(out_p, dtype=np.float32)[: 13 * GRID["n_cells"]]
    assert np.all(np.isfinite(raw)), f"NaN/Inf in {tag}"
    return rsw.parse_perf_line(res.stdout), rsw.read_trace_csv(tr_p)


def analyze_wave_only(rows, sea, settle_s):
    t = np.array([r["t"] for r in rows])
    m = t >= settle_s
    dt = float(t[1] - t[0])
    out = {}
    for which in ("up", "mid"):
        px, py = probe_xy(GRID, which)
        meas = np.array([r[f"eta_{which}"] for r in rows])[m]
        meas = meas - np.mean(meas)
        ana = isea.eta_linear(sea, px, py, t[m])
        corr = float(np.corrcoef(meas, ana)[0, 1])
        # Lag (s) maximising cross-correlation within +-0.25 s (numerical phase error of the propagated waves):
        lags = np.arange(-50, 51)
        cc = [np.dot(np.roll(meas, -L)[60:-60], ana[60:-60]) for L in lags]
        lag_s = float(lags[int(np.argmax(cc))] * dt)
        wm, sm = isea.welch_psd(meas, dt)
        wa, sa = isea.welch_psd(ana, dt)
        st_m, st_a = isea.spectral_stats(wm, sm), isea.spectral_stats(wa, sa)
        out[which] = {
            "x_m": round(px, 4), "y_m": round(py, 4),
            "hs_measured_m": round(4.0 * float(np.std(meas)), 5),
            "hs_analytic_m": round(4.0 * float(np.std(ana)), 5),
            "hs_ratio": round(float(np.std(meas) / np.std(ana)), 4),
            "correlation": round(corr, 4),
            "best_lag_s": round(lag_s, 4),
            "omega_e_peak_measured": round(st_m["omega_peak"], 3),
            "omega_e_peak_analytic": round(st_a["omega_peak"], 3),
            "omega_e_mean_measured": round(st_m["omega_mean_m1"], 3),
            "omega_e_mean_analytic": round(st_a["omega_mean_m1"], 3),
            "spectrum": {
                "omega_e": [round(float(v), 4) for v in wm if v <= 25.0],
                "S_measured": [float(f"{v:.4e}") for v, w in zip(sm, wm) if w <= 25.0],
                "S_analytic": [float(f"{v:.4e}") for v, w in zip(sa, wa) if w <= 25.0],
            },
        }
        print(f"  probe {which:>3} (x = {px:+.3f} m): Hs meas {out[which]['hs_measured_m']*100:.2f} cm vs analytic "
              f"{out[which]['hs_analytic_m']*100:.2f} cm (ratio {out[which]['hs_ratio']:.3f}), corr = {corr:.3f}, "
              f"lag = {lag_s*1e3:+.0f} ms, peak omega_e {st_m['omega_peak']:.2f} vs {st_a['omega_peak']:.2f} rad/s")
    return out


def stf_component_table(sea):
    tab = []
    for c in sea["comps"]:
        k = math.hypot(c[1], c[2])
        lam_over_L = (2.0 * math.pi / k) / rsw.L_HULL
        stf = rsw.stf_strip_theory_rao(lam_over_L, B_h=rsw.B_WIGLEY, chine=0.0)
        tab.append({"omega0": c[3], "omega_e": isea.omega_e_of(c, sea["u_inf"]), "k": k, "amp": c[0],
                    "lambda_over_L": lam_over_L, "heave_rao": stf["heave_rao"], "pitch_rao_per_kA": stf["pitch_rao"]})
    return tab


def analyze_hull_run(rows, rows_wave, sea, settle_s):
    t = np.array([r["t"] for r in rows])
    m = t >= settle_s
    dt = float(t[1] - t[0])
    z = np.array([r["z_cg"] for r in rows])[m]
    th = np.array([r["pitch"] for r in rows])[m]
    z = z - np.mean(z)
    th = th - np.mean(th)
    sig_z, sig_th = float(np.std(z)), float(np.std(th))

    tab = stf_component_table(sea)
    var_z_lin = sum(0.5 * (e["heave_rao"] * e["amp"]) ** 2 for e in tab)
    var_th_lin = sum(0.5 * (e["pitch_rao_per_kA"] * e["k"] * e["amp"]) ** 2 for e in tab)

    # Incident wave at the hull station: analytic linear sea at (x, y) = (0, 0), and the same deterministic sea
    # measured at the midship lateral gauge in the wave-only run (includes the tank's numerical wave decay).
    eta_ana = isea.eta_linear(sea, 0.0, 0.0, t[m])
    eta_meas = np.array([r["eta_mid"] for r in rows_wave])[m]
    eta_meas = eta_meas - np.mean(eta_meas)
    hs_inc_ratio = float(np.std(eta_meas) / np.std(eta_ana))

    # Frequency-dependent incident-wave reference: numerical decay along the tank is strongly frequency
    # dependent (short components lose far more than the peak band), so a single broadband ratio over-scales
    # the band the hull actually responds to. Scale each component by the measured/analytic midship amplitude
    # ratio sqrt(S_meas / S_ana) at its encounter frequency (Welch spectra over the same window).
    w_s, s_meas = isea.welch_psd(eta_meas, dt)
    _, s_ana = isea.welch_psd(eta_ana, dt)
    band = s_ana >= 1e-3 * np.max(s_ana)
    amp_ratio = np.sqrt(s_meas[band] / s_ana[band])
    w_band = w_s[band]
    for e in tab:
        e["amp_ratio_midship"] = float(np.interp(e["omega_e"], w_band, amp_ratio))
    var_z_meas = sum(0.5 * (e["heave_rao"] * e["amp"] * e["amp_ratio_midship"]) ** 2 for e in tab)
    var_th_meas = sum(0.5 * (e["pitch_rao_per_kA"] * e["k"] * e["amp"] * e["amp_ratio_midship"]) ** 2 for e in tab)

    tf = {}
    for name, sig in (("heave", z), ("pitch", th)):
        w, sxx, syy, sxy = isea.welch_csd(eta_meas, sig, dt)
        h1 = np.abs(sxy) / np.maximum(sxx, 1e-30)
        coh = np.abs(sxy) ** 2 / np.maximum(sxx * syy, 1e-30)
        keep = (sxx >= 0.08 * np.max(sxx)) & (coh >= 0.6)
        pts = []
        for wi, hi, ci in zip(w[keep], h1[keep], coh[keep]):
            # Map encounter frequency -> wave number (head seas: omega_e = omega0(k) + k U is monotone in k):
            k_lo, k_hi = 1e-3, 60.0
            for _ in range(80):
                km = 0.5 * (k_lo + k_hi)
                om = math.sqrt(rsw.GRAV * km * math.tanh(km * rsw.WATER_DEPTH_H)) + km * sea["u_inf"]
                k_lo, k_hi = (km, k_hi) if om < wi else (k_lo, km)
            k = 0.5 * (k_lo + k_hi)
            stf = rsw.stf_strip_theory_rao((2.0 * math.pi / k) / rsw.L_HULL, B_h=rsw.B_WIGLEY, chine=0.0)
            rao_cfd = hi if name == "heave" else hi / k
            rao_stf = stf["heave_rao"] if name == "heave" else stf["pitch_rao"]
            pts.append({"omega_e": round(float(wi), 3), "lambda_over_L": round((2.0 * math.pi / k) / rsw.L_HULL, 3),
                        "rao_cfd_irregular": round(float(rao_cfd), 4), "rao_stf": round(float(rao_stf), 4),
                        "coherence": round(float(ci), 3)})
        tf[name] = pts

    out = {
        "sigma_heave_mm": round(sig_z * 1e3, 3),
        "sigma_pitch_deg": round(math.degrees(sig_th), 4),
        "sigma_heave_linear_stf_mm": round(math.sqrt(var_z_lin) * 1e3, 3),
        "sigma_pitch_linear_stf_deg": round(math.degrees(math.sqrt(var_th_lin)), 4),
        "sigma_heave_linear_stf_broadband_scaled_mm": round(math.sqrt(var_z_lin) * hs_inc_ratio * 1e3, 3),
        "sigma_pitch_linear_stf_broadband_scaled_deg": round(math.degrees(math.sqrt(var_th_lin)) * hs_inc_ratio, 4),
        "sigma_heave_linear_stf_measured_sea_mm": round(math.sqrt(var_z_meas) * 1e3, 3),
        "sigma_pitch_linear_stf_measured_sea_deg": round(math.degrees(math.sqrt(var_th_meas)), 4),
        "incident_hs_ratio_measured_over_analytic": round(hs_inc_ratio, 4),
        "transfer_functions_H1": tf,
        "component_stf_table": [{k: round(v, 5) for k, v in e.items()} for e in tab],
    }
    print(f"  sigma_heave: CFD {out['sigma_heave_mm']:.2f} mm | linear STF x spectrum {out['sigma_heave_linear_stf_mm']:.2f} mm "
          f"| x measured midship sea (per-frequency) {out['sigma_heave_linear_stf_measured_sea_mm']:.2f} mm "
          f"(broadband x{hs_inc_ratio:.3f}: {out['sigma_heave_linear_stf_broadband_scaled_mm']:.2f} mm)")
    print(f"  sigma_pitch: CFD {out['sigma_pitch_deg']:.3f} deg | linear STF x spectrum {out['sigma_pitch_linear_stf_deg']:.3f} deg "
          f"| x measured midship sea {out['sigma_pitch_linear_stf_measured_sea_deg']:.3f} deg "
          f"(broadband: {out['sigma_pitch_linear_stf_broadband_scaled_deg']:.3f} deg)")
    for name in ("heave", "pitch"):
        for p in tf[name]:
            print(f"    {name} H1 @ omega_e = {p['omega_e']:5.2f} (lambda/L = {p['lambda_over_L']:.2f}): "
                  f"CFD {p['rao_cfd_irregular']:.3f} vs STF {p['rao_stf']:.3f} (coh {p['coherence']:.2f})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60.0, help="Simulated seconds per GPU run")
    ap.add_argument("--settle", type=float, default=6.0, help="Discard this initial transient (s)")
    ap.add_argument("--hs", type=float, default=0.06)
    ap.add_argument("--tp", type=float, default=1.45)
    ap.add_argument("--gamma", type=float, default=3.3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--parity-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(rsw.BUILD_DIR, exist_ok=True)
    gdir = os.path.join(rsw.BUILD_DIR, GRID["tag"])
    bins = {
        "grid": GRID,
        "pipe_metal_shader": os.path.join(gdir, "pipe", "pipeline.metal"),
        "sk6_bench_c": os.path.join(gdir, "sk6", "bench_c"),
        "fsi_c": os.path.join(gdir, "seakeeping_fsi_c"),
        "fsi_metal": os.path.join(gdir, "seakeeping_fsi_metal"),
    }
    if not (args.skip_compile and os.path.isfile(bins["fsi_metal"])):
        bins = rsw.compile_fsi_binaries_for_grid(GRID, copy_shader=True)

    sea = isea.synthesize_jonswap(args.hs, args.tp, args.gamma, 180.0, rsw.WATER_DEPTH_H, rsw.U_INF, seed=args.seed)
    w_lo, w_hi = sea["omega_range"]
    print(f"\n=== JONSWAP head sea: Hs = {args.hs*100:.1f} cm, Tp = {args.tp:.2f} s, gamma = {args.gamma}, "
          f"{isea.SEA_K} components in omega0 [{w_lo:.2f}, {w_hi:.2f}] rad/s (discrete Hs = {sea['hs_discrete']*100:.2f} cm), "
          f"Fr = {rsw.FROUDE:.2f}, seed {args.seed} ===")

    hyd = rsw.exact_hull_hydrostatics(rsw.L_HULL, rsw.B_WIGLEY, rsw.T_DRAFT, 0.0)
    fz_tare, my_tare = rsw.eval_calm_hydrostatic_tare(bins["sk6_bench_c"], rsw.B_WIGLEY, 0.0, u_inf=rsw.U_INF, grid=GRID)
    parity = run_parity(bins, sea, hyd, fz_tare, my_tare)
    if args.parity_only:
        return

    steps = int(round(args.duration / rsw.DT))
    print(f"\n=== [1] Wave-only tank ({steps} steps = {args.duration:.0f} s, hull lifted clear) ===")
    perf_w, rows_w = run_metal_case(bins, "irr_waveonly", sea, steps, 0, hyd, 0.0, 0.0, hull_in_water=False)
    print(f"  {perf_w['gpu_ms']/1e3:.1f} s GPU, {perf_w['ms_per_step']:.2f} ms/step")
    wave_only = analyze_wave_only(rows_w, sea, args.settle)

    print(f"\n=== [2] Wigley IV free heave + pitch in the same sea ({steps} steps) ===")
    perf_h, rows_h = run_metal_case(bins, "irr_wigley4", sea, steps, rsw.DOF_2DOF_HEAVE_PITCH, hyd, fz_tare, my_tare,
                                    hull_in_water=True)
    print(f"  {perf_h['gpu_ms']/1e3:.1f} s GPU, {perf_h['ms_per_step']:.2f} ms/step")
    hull = analyze_hull_run(rows_h, rows_w, sea, args.settle)

    sub = slice(3, None, 4)  # 50 Hz samples at t = 0.020, 0.040, ... (same as run_seakeeping_waves.py)
    results = {
        "sea": {k: (v if k != "comps" else [[round(x, 6) for x in c] for c in v]) for k, v in sea.items()},
        "grid": GRID["tag"],
        "duration_s": args.duration,
        "settle_s": args.settle,
        "c99_vs_metal_parity": parity,
        "wave_only": {"perf": perf_w, "probes": wave_only},
        "wigley4_heave_pitch": {
            "perf": perf_h,
            **hull,
            "trace_50hz": {
                "t": [round(r["t"], 3) for r in rows_h[sub]],
                "z_mm": [round(r["z_cg"] * 1e3, 2) for r in rows_h[sub]],
                "pitch_deg": [round(math.degrees(r["pitch"]), 3) for r in rows_h[sub]],
                "eta_mid_waveonly_mm": [round(r["eta_mid"] * 1e3, 2) for r in rows_w[sub]],
            },
        },
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, separators=(",", ":"))
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
