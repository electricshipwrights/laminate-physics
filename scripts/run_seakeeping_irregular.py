#!/usr/bin/env python3
"""
JONSWAP irregular-sea campaigns for `lam_seakeeping` (Fr = 0.20).

Both campaigns run in the wide 128 x 64 x 20 (3.20 m) 4-wall absorbing relaxation basin (`GRID_BASIN` /
`basin_stokes_4wall`), avoiding the transverse standing-wave resonance of the narrow 1.60 m channel,
and inherit `gamma_relax = 1.0` (`DEFAULT_ACC_FILTER_GAMMA_*`, overridable via `--acc-filter-gamma`).

`--tank head` (default): long-crested head seas in the 128 x 64 x 20 4-wall basin -> irregular_results.json
  1. C99 vs. Apple Metal parity (10 steps, irregular sea + free heave/pitch Wigley IV) and an exact check that the
     host-advanced component phases in the output tail equal omega_e,i t + eps_i (mod 2 pi).
  2. Wave-only basin run (hull lifted 3 m clear of the domain): measured probe elevation vs. the analytic linear
     superposition at the same points (Hs, correlation, lag, encounter-frequency spectrum).
  3. Wigley IV free heave + pitch (`dof_mask = 20`) in the same deterministic sea (same seed => same incident
     waves): motion standard deviations vs. linear Salvesen-Tuck-Faltinsen strip theory integrated over the
     discrete spectrum, plus H1 cross-spectral heave/pitch transfer-function estimates over the whole band.

`--tank basin`: 128 x 64 x 20 4-wall relaxation basin -> irregular_basin_results.json
  1. C99 vs. Metal parity (short-crested sea, full 6-DOF + soft mooring).
  2. Wave-only runs of each sea (long-crested 180 / 135 deg, short-crested 135 deg with cos-2s spreading `--spread-s`).
  3. Calm-water Fr = 0.20 surge-force tare, then Wigley IV full 6-DOF on the soft mooring in long_135 and short_135:
     sigma of all 6 DOF vs. linear 6-DOF strip theory summed per component heading, with the CFD split into
     wave-frequency and slow-drift parts.

Usage:
  python3 scripts/run_seakeeping_irregular.py [--tank head|basin] [--duration 60] [--settle 6] [--hs 0.06]
                                              [--tp 1.45] [--gamma 3.3] [--seed 7] [--spread-s 8]
                                              [--acc-filter-gamma 1.0] [--skip-compile] [--parity-only]
Build products go to $LAM_SEAKEEPING_BUILD_DIR (default: private per-user cache via lam_cache.user_work_dir).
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

# Both head-sea and multi-directional irregular campaigns default to the wide 3.20 m 4-wall absorbing basin.
GRID = rsw.GRID_BASIN
BC_MODE = "basin_stokes_4wall"
RESULTS_PATH = os.path.join(rsw.SK_DIR, "irregular_results.json")
BASIN_RESULTS_PATH = os.path.join(rsw.SK_DIR, "irregular_basin_results.json")


def probe_xy(grid, which):
    ix, iy = grid[f"ix_probe_{which}"], grid[f"iy_probe_{which}"]
    return grid["x_min_cell"] + ix * rsw.DX, grid["y_min_cell"] + iy * rsw.DX


def fsi_args(steps, dof_mask, hyd, ome, fz_tare, my_tare, free_step,
             gamma_relax=rsw.DEFAULT_ACC_FILTER_GAMMA_2DOF, omega_moor=0.0, fx_tare=0.0):
    return [
        str(steps), str(dof_mask),
        f"{hyd['mass_kg']:.6f}", f"{hyd['I44_kgm2']:.6f}", f"{hyd['I55_kgm2']:.6f}", f"{hyd['I66_kgm2']:.6f}",
        f"{ome:.6f}", f"{omega_moor:.6f}", f"{gamma_relax:.6f}", f"{fx_tare:.6f}", f"{fz_tare:.6f}", f"{my_tare:.6f}",
        "0", str(free_step),
    ]


def trailing_munk_args(k_munk):
    if k_munk > 0.0:
        return [
            "0.000000", "1.000000",
            str(rsw.DEFAULT_SETTLE_MIN_PERIODS), str(rsw.DEFAULT_SETTLE_CONSEC_DIFFS),
            f"{k_munk:.6f}",
        ]
    return []


def build_case(path, sea, hull_in_water=True, u_inf=None):
    return rsw.build_initial_tank_buffer(
        path, w_amp=0.0, w_kx=1.0, w_ky=0.0, w_om0=math.sqrt(rsw.GRAV),
        u_inf=sea["u_inf"] if sea is not None else u_inf, B_h=rsw.B_WIGLEY, chine=0.0,
        z_cg=0.0 if hull_in_water else 3.0,
        grid=GRID, bc_mode=BC_MODE, sea=sea,
    )


MODES_6DOF = (
    ("surge", "x_cg", "surge_rao", False),
    ("sway", "y_cg", "sway_rao", False),
    ("heave", "z_cg", "heave_rao", False),
    ("roll", "roll", "roll_rao", True),
    ("pitch", "pitch", "pitch_rao", True),
    ("yaw", "yaw", "yaw_rao", True),
)


def run_parity(bins, sea, hyd, fz_tare, my_tare, dof_mask=rsw.DOF_2DOF_HEAVE_PITCH, omega_moor=0.0, mx_tare=0.0,
               gamma_relax=rsw.DEFAULT_ACC_FILTER_GAMMA_2DOF, k_munk=0.0):
    n_cells = GRID["n_cells"]
    sf = rsw.CELL_FLOATS * n_cells
    build_dir = rsw.get_build_dir()
    in_p = os.path.join(build_dir, "irr_parity_in.bin")
    out_c = os.path.join(build_dir, "irr_parity_out_c.bin")
    out_m = os.path.join(build_dir, "irr_parity_out_m.bin")
    tr_c = os.path.join(build_dir, "irr_parity_c.csv")
    tr_m = os.path.join(build_dir, "irr_parity_m.csv")
    build_case(in_p, sea)
    steps = 10
    a = fsi_args(steps, dof_mask, hyd, 1.0, fz_tare, my_tare, free_step=0,
                 gamma_relax=gamma_relax, omega_moor=omega_moor)
    mx_arg = f"{mx_tare:.6f}"
    munk_extra = trailing_munk_args(k_munk)
    res_c = subprocess.run([bins["fsi_c"], in_p, out_c, *a, tr_c, mx_arg, *munk_extra],
                           check=True, capture_output=True, text=True)
    res_m = subprocess.run([bins["fsi_metal"], bins["pipe_metal_shader"], in_p, out_m, *a, tr_m, mx_arg, *munk_extra],
                           check=True, capture_output=True, text=True)
    if res_c.stderr.strip():
        print(res_c.stderr.strip(), file=sys.stderr)
    if res_m.stderr.strip():
        print(res_m.stderr.strip(), file=sys.stderr)
    rsw.parse_perf_line(res_c.stdout)
    perf_m = rsw.parse_perf_line(res_m.stdout)
    hits_m = rsw.extract_position_limit_hits(perf_m)
    raw_c = np.fromfile(out_c, dtype=np.float32)
    raw_m = np.fromfile(out_m, dtype=np.float32)
    ac = raw_c[:sf].reshape((n_cells, rsw.CELL_FLOATS))
    am = raw_m[:sf].reshape((n_cells, rsw.CELL_FLOATS))
    assert np.all(np.isfinite(ac)) and np.all(np.isfinite(am)), "Non-finite state after parity run"
    d_kin = float(np.max(np.abs(ac[:, :11] - am[:, :11])))
    d_p = float(np.max(np.abs(ac[:, 11] - am[:, 11])))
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
        **{f"{name}_diff_{'deg' if ang else 'mm'}": (abs(math.degrees(rc[col] - rm[col])) if ang
                                                    else abs(rc[col] - rm[col]) * 1e3)
           for name, col, _, ang in MODES_6DOF},
        "max_tail_phase_err_rad": ph_err,
        "position_limit_hits": hits_m,
        "metal_perf": perf_m,
    }
    print(f"  C99 vs Metal (10 steps, irregular sea, dof_mask = {dof_mask}): max|alpha,chi,u| = {d_kin:.3e}, "
          f"max|p_rgh| = {d_p:.3e} Pa, max tail phase err = {ph_err:.2e} rad")
    print("    rigid-body diffs: " + ", ".join(
        f"{name} {out[f'{name}_diff_' + ('deg' if ang else 'mm')]:.2e} {'deg' if ang else 'mm'}"
        for name, _, _, ang in MODES_6DOF))
    assert d_kin < 1e-4 and d_p < 0.15, "C99 vs Metal parity exceeded tolerance"
    assert ph_err < 2e-6, "Host irregular-sea phase stepping mismatch"
    return out


def run_metal_case(bins, tag, sea, steps, dof_mask, hyd, fz_tare, my_tare, hull_in_water,
                   omega_moor=0.0, fx_tare=0.0, mx_tare=0.0,
                   gamma_relax=rsw.DEFAULT_ACC_FILTER_GAMMA_2DOF, u_inf=None, k_munk=0.0):
    build_dir = rsw.get_build_dir()
    in_p = os.path.join(build_dir, f"{tag}_in.bin")
    out_p = os.path.join(build_dir, f"{tag}_out.bin")
    tr_p = os.path.join(build_dir, f"{tag}_trace.csv")
    build_case(in_p, sea, hull_in_water=hull_in_water, u_inf=u_inf)
    a = fsi_args(steps, dof_mask, hyd, 1.0, fz_tare, my_tare, free_step=25,
                 gamma_relax=gamma_relax, omega_moor=omega_moor, fx_tare=fx_tare)
    munk_extra = trailing_munk_args(k_munk)
    res = subprocess.run(
        [bins["fsi_metal"], bins["pipe_metal_shader"], in_p, out_p, *a, tr_p, f"{mx_tare:.6f}", *munk_extra],
        check=True, capture_output=True, text=True,
    )
    if res.stderr.strip():
        print(res.stderr.strip(), file=sys.stderr)
    raw = np.fromfile(out_p, dtype=np.float32)[: rsw.CELL_FLOATS * GRID["n_cells"]]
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


def _eval_clamp_validity(position_limit_hits, label=""):
    hits = (
        dict(position_limit_hits)
        if position_limit_hits is not None
        else {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0, "wall": 0, "total": 0}
    )
    hits.setdefault("total", sum(int(hits.get(k, 0)) for k in ("x", "y", "z", "roll", "pitch", "yaw", "wall")))
    rao_valid = int(hits["total"]) == 0
    invalid_reason = None
    if not rao_valid:
        tag_str = f"[{label}] " if label else ""
        invalid_reason = (
            f"position/attitude limit or tank wall hit {hits['total']} times "
            f"(x={hits.get('x', 0)}, y={hits.get('y', 0)}, z={hits.get('z', 0)}, "
            f"roll={hits.get('roll', 0)}, pitch={hits.get('pitch', 0)}, yaw={hits.get('yaw', 0)}, wall={hits.get('wall', 0)})"
        )
        print(f"WARNING {tag_str}Irregular-sea response/RAO INVALID: {invalid_reason}", file=sys.stderr)
    return hits, rao_valid, invalid_reason


def analyze_hull_run(rows, rows_wave, sea, settle_s, position_limit_hits=None, label=""):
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

    hits, rao_valid, invalid_reason = _eval_clamp_validity(position_limit_hits, label=label)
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
        "position_limit_hits": hits,
        "rao_valid": rao_valid,
        "transfer_functions_H1": tf,
        "component_stf_table": [{k: round(v, 5) for k, v in e.items()} for e in tab],
    }
    if invalid_reason is not None:
        out["rao_invalid_reason"] = invalid_reason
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


def slow_drift_cutoff(sea, omega_moor):
    """Split frequency between slow drift and wave-frequency response: midway between the mooring natural
    frequency and the lowest component encounter frequency (2.5 rad/s for the default sea). Fails loudly if
    the two bands overlap (e.g. a much longer --tp), where the split would be meaningless."""
    w_e_min = min(abs(isea.omega_e_of(c, sea["u_inf"])) for c in sea["comps"])
    assert w_e_min > omega_moor, f"No spectral gap: min omega_e {w_e_min:.2f} <= omega_moor {omega_moor:.2f}"
    return 0.5 * (omega_moor + w_e_min)


def analyze_6dof_irregular(rows, sea, settle_s, inc_ratio, position_limit_hits=None, label=""):
    """Motion standard deviations (all 6 DOF) vs. linear 6-DOF strip theory summed over the discrete components,
    each evaluated at its own heading (so short-crested spreading enters the prediction exactly)."""
    t = np.array([r["t"] for r in rows])
    m = t >= settle_s
    w_cut = slow_drift_cutoff(sea, rsw.OMEGA_MOOR_6DOF)
    hits, rao_valid, invalid_reason = _eval_clamp_validity(position_limit_hits, label=label)
    out = {"incident_hs_ratio_measured_over_analytic": round(inc_ratio, 4),
           "slow_drift_cutoff_rad_s": round(w_cut, 3),
           "position_limit_hits": hits,
           "rao_valid": rao_valid,
           "modes": {}}
    if invalid_reason is not None:
        out["rao_invalid_reason"] = invalid_reason
    stf_tab = []
    for c, beta_i in zip(sea["comps"], sea["component_beta_deg"]):
        k = math.hypot(c[1], c[2])
        stf = rsw.stf_6dof_oblique_rao((2.0 * math.pi / k) / rsw.L_HULL, beta_deg=beta_i, B_h=rsw.B_WIGLEY,
                                       chine=0.0, u0=sea["u_inf"], omega_moor=rsw.OMEGA_MOOR_6DOF)
        stf_tab.append((c[0], k, stf))
    for name, col, key, angular in MODES_6DOF:
        sig = np.array([r[col] for r in rows])[m]
        sig = sig - np.mean(sig)
        var_lin = sum(0.5 * (stf[key] * (k if angular else 1.0) * a) ** 2 for (a, k, stf) in stf_tab)
        conv = math.degrees if angular else (lambda v: v * 1e3)
        unit = "deg" if angular else "mm"
        # Split CFD variance at w_cut: below it is slow drift on the soft mooring (omega_moor = 1.15 rad/s),
        # a 2nd-order difference-frequency response that linear strip theory does not contain.
        w, s_psd = isea.welch_psd(sig, float(t[1] - t[0]), seg_s=27.0)
        dw = w[1] - w[0]
        var_tot, var_lo = float(np.sum(s_psd) * dw), float(np.sum(s_psd[w < w_cut]) * dw)
        # Use the PSD only for the low-frequency share; scale the plain sample std so sigma_wf <= sigma always.
        sig_wf = float(np.std(sig)) * math.sqrt(max(1.0 - var_lo / max(var_tot, 1e-30), 0.0))
        out["modes"][name] = {
            f"sigma_cfd_{unit}": round(conv(float(np.std(sig))), 4),
            f"sigma_cfd_wave_freq_{unit}": round(conv(sig_wf), 4),
            "low_freq_variance_share": round(var_lo / max(var_tot, 1e-30), 3),
            f"sigma_linear_stf_{unit}": round(conv(math.sqrt(var_lin)), 4),
            f"sigma_linear_stf_scaled_{unit}": round(conv(math.sqrt(var_lin)) * inc_ratio, 4),
        }
        print(f"    {name:>5}: sigma CFD {conv(float(np.std(sig))):8.3f} {unit} (wave-freq {conv(sig_wf):7.3f}, "
              f"{100.0 * var_lo / max(var_tot, 1e-30):3.0f}% slow drift) | linear STF x spectrum "
              f"{conv(math.sqrt(var_lin)):8.3f} {unit} (x incident ratio {inc_ratio:.3f}: {conv(math.sqrt(var_lin)) * inc_ratio:8.3f})")
    sub = rows[3::4]
    out["trace_50hz"] = {
        "t": [round(r["t"], 3) for r in sub],
        **{name: [round(conv_v, 4) for conv_v in ((math.degrees(r[col]) if ang else r[col] * 1e3) for r in sub)]
           for name, col, _, ang in MODES_6DOF},
    }
    return out


def run_basin_campaign(bins, args, gamma_2dof, gamma_6dof):
    hyd = rsw.exact_hull_hydrostatics(rsw.L_HULL, rsw.B_WIGLEY, rsw.T_DRAFT, 0.0)
    tares = rsw.eval_calm_hydrostatic_tare_6dof(bins["sk6_bench_c"], rsw.B_WIGLEY, 0.0, u_inf=rsw.U_INF,
                                                grid=GRID, bc_mode=BC_MODE)
    fz_tare, mx_tare, my_tare = tares["fz_tare_N"], tares["mx_tare_Nm"], tares["my_tare_Nm"]
    k_munk = rsw.WIGLEY_BASIN_MUNK_NM_PER_RAD
    steps = int(round(args.duration / rsw.DT))
    beta_oblique = float(args.beta_deg)
    ob_tag = str(int(round(beta_oblique)))
    k_long_ob = f"long_{ob_tag}"
    k_short_ob = f"short_{ob_tag}"
    mk = lambda beta, s_spread: isea.synthesize_jonswap(  # noqa: E731
        args.hs, args.tp, args.gamma, beta, rsw.WATER_DEPTH_H, rsw.U_INF, seed=args.seed, spread_s=s_spread)
    seas = {
        "long_180": mk(180.0, None),
        k_long_ob: mk(beta_oblique, None),
        k_short_ob: mk(beta_oblique, args.spread_s),
    }
    for key, sea in seas.items():
        bb = np.array(sea["component_beta_deg"])
        print(f"  sea {key}: discrete Hs {sea['hs_discrete']*100:.2f} cm, component headings {bb.mean():.1f} +- {bb.std():.1f} deg "
              f"[{bb.min():.0f}, {bb.max():.0f}]")

    print("\n=== Basin C99 vs Metal parity (short-crested, full 6-DOF, mooring) ===")
    parity = run_parity(bins, seas[k_short_ob], hyd, fz_tare, my_tare, dof_mask=rsw.DOF_6DOF_ALL,
                        omega_moor=rsw.OMEGA_MOOR_6DOF, mx_tare=mx_tare, gamma_relax=gamma_6dof, k_munk=k_munk)
    if args.parity_only:
        return None

    clamp_violations = []
    results = {"grid": GRID["tag"], "bc_mode": BC_MODE, "duration_s": args.duration, "settle_s": args.settle,
               "beta_deg": beta_oblique, "spread_s": args.spread_s,
               "acc_filter_gamma_2dof": gamma_2dof, "acc_filter_gamma_6dof": gamma_6dof,
               "k_munk_nm_per_rad": k_munk,
               "equilibrium_accounting": rsw.resolve_gravity_tares(hyd, tares),
               "c99_vs_metal_parity": parity, "seas": {}, "wave_only": {}, "wigley4_6dof": {}}
    for key, sea in seas.items():
        results["seas"][key] = {k: (v if k != "comps" else [[round(x, 6) for x in c] for c in v]) for k, v in sea.items()}

    wave_keys = list(dict.fromkeys(("long_180", k_long_ob, k_short_ob)))
    for key in wave_keys:
        print(f"\n=== Basin wave-only: {key} ({steps} steps) ===")
        perf, rows = run_metal_case(bins, f"irrb_wave_{key}", seas[key], steps, 0, hyd, 0.0, 0.0,
                                    hull_in_water=False, gamma_relax=gamma_2dof)
        print(f"  {perf['gpu_ms']/1e3:.1f} s GPU, {perf['ms_per_step']:.2f} ms/step")
        results["wave_only"][key] = {"perf": perf, "probes": analyze_wave_only(rows, seas[key], args.settle)}

    print("\n=== Basin calm-water Fr = 0.20 tare (2400 steps = 12 s) ===")
    _, rows_calm = run_metal_case(bins, "irrb_calm", None, 2400, rsw.DOF_2DOF_HEAVE_PITCH, hyd, fz_tare, my_tare,
                                  hull_in_water=True, mx_tare=mx_tare, gamma_relax=gamma_2dof, u_inf=rsw.U_INF)
    r_calm_fx = float(np.mean([r["fx"] for r in rows_calm[-800:]]))
    print(f"  R_calm_fx (8-12 s mean) = {r_calm_fx:.3f} N")
    results["calm_fx_tare_N"] = round(r_calm_fx, 4)

    # Incident-wave correction: mean Hs ratio (measured / analytic) of the two probes in each sea's own
    # wave-only run, applied to the linear prediction for that sea.
    for key in (k_long_ob, k_short_ob):
        sea = seas[key]
        print(f"\n=== Basin Wigley IV full 6-DOF (soft mooring) in {key} ({steps} steps) ===")
        perf, rows = run_metal_case(bins, f"irrb_6dof_{key}", sea, steps, rsw.DOF_6DOF_ALL, hyd, fz_tare, my_tare,
                                    hull_in_water=True, omega_moor=rsw.OMEGA_MOOR_6DOF, fx_tare=r_calm_fx,
                                    mx_tare=mx_tare, gamma_relax=gamma_6dof, k_munk=k_munk)
        hits = rsw.extract_position_limit_hits(perf)
        if hits["total"] > 0:
            clamp_violations.append(f"irrb_6dof_{key}: position_limit_hits={hits}")
        print(f"  {perf['gpu_ms']/1e3:.1f} s GPU, {perf['ms_per_step']:.2f} ms/step, clamp_hits={hits['total']}")
        mid = results["wave_only"][key]["probes"]["mid"]["hs_ratio"]
        up = results["wave_only"][key]["probes"]["up"]["hs_ratio"]
        inc = 0.5 * (mid + up)
        results["wigley4_6dof"][key] = {
            "perf": perf,
            **analyze_6dof_irregular(rows, sea, args.settle, inc, position_limit_hits=hits, label=f"irrb_6dof_{key}"),
        }
    results["position_limit_gate"] = {"passed": len(clamp_violations) == 0, "violations": clamp_violations}
    with open(BASIN_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, separators=(",", ":"))
    print(f"\nWrote {BASIN_RESULTS_PATH}")
    if clamp_violations:
        raise RuntimeError("Position/attitude limit gate failed (clamped RAO invalid):\n  " + "\n  ".join(clamp_violations))
    return results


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
    ap.add_argument("--tank", choices=("head", "basin"), default="head",
                    help="head: long-crested head seas in 128x64x20 4-wall basin; basin: multi-directional 6-DOF campaign in 128x64x20 4-wall basin")
    ap.add_argument("--acc-filter-gamma", type=float, default=None,
                    help=(f"Override 6-DOF acceleration low-pass factor gamma in (0, 1] "
                          f"(default: {rsw.DEFAULT_ACC_FILTER_GAMMA_2DOF} for 2-DOF head / "
                          f"{rsw.DEFAULT_ACC_FILTER_GAMMA_6DOF} for 6-DOF basin)"))
    ap.add_argument("--spread-s", type=float, default=8.0, help="cos-2s spreading exponent for basin short-crested seas")
    ap.add_argument("--beta-deg", type=float, default=None, help="Encounter heading [deg] for basin campaign (default: fitted buoy heading or 135.0)")
    ap.add_argument("--buoy-spec", default=None, help="Configure JONSWAP (Hs, Tp, gamma, beta_deg, spread-s) by fitting a buoy spectrum file (NDBC .data_spec/.swden, CSV, Spotter/CDIP JSON)")
    ap.add_argument("--swdir", default=None, help="Optional paired NDBC .swdir directional file for --buoy-spec")
    ap.add_argument("--swr1", default=None, help="Optional paired NDBC .swr1 directional spread file for --buoy-spec")
    ap.add_argument("--row-index", type=int, default=0, help="Row index in multi-row NDBC file (default: 0)")
    ap.add_argument("--froude-scale", type=float, default=1.0, help="Froude length scale L_full/L_model for --buoy-spec (default: 1.0)")
    ap.add_argument("--vessel-heading", type=float, default=0.0, help="Vessel compass heading [deg] for directional --buoy-spec (default: 0.0)")
    ap.add_argument("--write-metal-snapshot", action="store_true",
                    help="Overwrite tracked lam_seakeeping/generated_seakeeping_pipeline.metal during compilation (off by default)")
    args = ap.parse_args()

    if args.buoy_spec:
        buoy = isea.load_buoy_spectrum(
            args.buoy_spec, row_index=args.row_index, swdir_path=args.swdir, swr1_path=args.swr1
        )
        bfit = isea.fit_jonswap_from_buoy_spectrum(
            buoy["freq_hz"], buoy["S_f"],
            dir_deg=buoy.get("dir_deg"), spread_deg=buoy.get("spread_deg"), r1=buoy.get("r1"),
            vessel_heading_deg=args.vessel_heading, froude_scale=args.froude_scale,
        )
        args.hs = bfit["hs"]
        args.tp = bfit["tp"]
        args.gamma = bfit["gamma"]
        if bfit["spread_s"] is not None:
            args.spread_s = bfit["spread_s"]
        if args.beta_deg is None and bfit["beta_deg"] is not None:
            args.beta_deg = bfit["beta_deg"]
        heading_note = (
            f" beta={bfit['beta_deg']:.1f}deg (wave_from={bfit['mean_wave_dir_deg']:.1f}deg, vessel={args.vessel_heading:.1f}deg)"
            if bfit["beta_deg"] is not None
            else " beta=unidirectional(default)"
        )
        print(
            f"Fitted JONSWAP from buoy {args.buoy_spec} (scale 1:{args.froude_scale:.1f}, R2={bfit['r2']:.4f}): "
            f"full Hs={bfit['hs_full']:.2f}m Tp={bfit['tp_full']:.2f}s -> "
            f"model Hs={args.hs*100:.2f}cm Tp={args.tp:.2f}s gamma={args.gamma:.2f} spread_s={args.spread_s:.2f}{heading_note}"
        )

    if args.tank == "head":
        if args.beta_deg is not None:
            head_err = abs(((float(args.beta_deg) - 180.0 + 180.0) % 360.0) - 180.0)
            if head_err > 5.0:
                raise ValueError(
                    f"Head tank only supports head seas (beta=180 deg), but got encounter heading "
                    f"beta={float(args.beta_deg):.1f} deg. Use `--tank basin` for oblique/beam/following headings."
                )
    else:
        if args.beta_deg is None:
            args.beta_deg = 135.0

    gamma_2dof = (
        float(args.acc_filter_gamma) if args.acc_filter_gamma is not None else rsw.DEFAULT_ACC_FILTER_GAMMA_2DOF
    )
    gamma_6dof = (
        float(args.acc_filter_gamma) if args.acc_filter_gamma is not None else rsw.DEFAULT_ACC_FILTER_GAMMA_6DOF
    )
    if not (0.0 < gamma_2dof <= 1.0 and 0.0 < gamma_6dof <= 1.0):
        raise ValueError(f"--acc-filter-gamma must be in (0, 1], got {args.acc_filter_gamma}")

    global GRID, BC_MODE
    GRID, BC_MODE = rsw.GRID_BASIN, "basin_stokes_4wall"

    build_dir = rsw.get_build_dir()
    gdir = os.path.join(build_dir, GRID["tag"])
    bins = {
        "grid": GRID,
        "gdir": gdir,
        "pipe_metal_shader": os.path.join(gdir, "pipe", "pipeline.metal"),
        "sk6_bench_c": os.path.join(gdir, "sk6", "bench_c"),
        "fsi_c": os.path.join(gdir, "seakeeping_fsi_c"),
        "fsi_metal": os.path.join(gdir, "seakeeping_fsi_metal"),
    }
    if not (args.skip_compile and rsw.bins_match_digest({"active": bins})):
        bins = rsw.compile_fsi_binaries_for_grid(
            GRID, copy_shader=(args.write_metal_snapshot and args.tank == "head")
        )
    if args.tank == "basin":
        run_basin_campaign(bins, args, gamma_2dof=gamma_2dof, gamma_6dof=gamma_6dof)
        return

    sea = isea.synthesize_jonswap(args.hs, args.tp, args.gamma, 180.0, rsw.WATER_DEPTH_H, rsw.U_INF, seed=args.seed)
    w_lo, w_hi = sea["omega_range"]
    print(f"\n=== JONSWAP head sea ({GRID['tag']}, {BC_MODE}, gamma={gamma_2dof}): Hs = {args.hs*100:.1f} cm, "
          f"Tp = {args.tp:.2f} s, gamma = {args.gamma}, {isea.SEA_K} components in omega0 [{w_lo:.2f}, {w_hi:.2f}] rad/s "
          f"(discrete Hs = {sea['hs_discrete']*100:.2f} cm), Fr = {rsw.FROUDE:.2f}, seed {args.seed} ===")

    hyd = rsw.exact_hull_hydrostatics(rsw.L_HULL, rsw.B_WIGLEY, rsw.T_DRAFT, 0.0)
    tares = rsw.eval_calm_hydrostatic_tare_6dof(bins["sk6_bench_c"], rsw.B_WIGLEY, 0.0, u_inf=rsw.U_INF,
                                                grid=GRID, bc_mode=BC_MODE)
    fz_tare, mx_tare, my_tare = tares["fz_tare_N"], tares["mx_tare_Nm"], tares["my_tare_Nm"]
    parity = run_parity(bins, sea, hyd, fz_tare, my_tare, mx_tare=mx_tare, gamma_relax=gamma_2dof)
    if args.parity_only:
        return

    steps = int(round(args.duration / rsw.DT))
    print(f"\n=== [1] Wave-only basin ({steps} steps = {args.duration:.0f} s, hull lifted clear) ===")
    perf_w, rows_w = run_metal_case(bins, "irr_waveonly", sea, steps, 0, hyd, 0.0, 0.0,
                                    hull_in_water=False, gamma_relax=gamma_2dof)
    print(f"  {perf_w['gpu_ms']/1e3:.1f} s GPU, {perf_w['ms_per_step']:.2f} ms/step")
    wave_only = analyze_wave_only(rows_w, sea, args.settle)

    print(f"\n=== [2] Wigley IV free heave + pitch in the same sea ({steps} steps) ===")
    perf_h, rows_h = run_metal_case(bins, "irr_wigley4", sea, steps, rsw.DOF_2DOF_HEAVE_PITCH, hyd, fz_tare, my_tare,
                                    hull_in_water=True, mx_tare=mx_tare, gamma_relax=gamma_2dof)
    hits_h = rsw.extract_position_limit_hits(perf_h)
    print(f"  {perf_h['gpu_ms']/1e3:.1f} s GPU, {perf_h['ms_per_step']:.2f} ms/step, clamp_hits={hits_h['total']}")
    hull = analyze_hull_run(rows_h, rows_w, sea, args.settle, position_limit_hits=hits_h, label="irr_wigley4")
    clamp_violations = [f"irr_wigley4: position_limit_hits={hits_h}"] if hits_h["total"] > 0 else []

    sub = slice(3, None, 4)  # 50 Hz samples at t = 0.020, 0.040, ... (same as run_seakeeping_waves.py)
    results = {
        "sea": {k: (v if k != "comps" else [[round(x, 6) for x in c] for c in v]) for k, v in sea.items()},
        "grid": GRID["tag"],
        "bc_mode": BC_MODE,
        "acc_filter_gamma": gamma_2dof,
        "duration_s": args.duration,
        "settle_s": args.settle,
        "equilibrium_accounting": rsw.resolve_gravity_tares(hyd, tares),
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
        "position_limit_gate": {"passed": len(clamp_violations) == 0, "violations": clamp_violations},
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, separators=(",", ":"))
    print(f"\nWrote {RESULTS_PATH}")
    if clamp_violations:
        raise RuntimeError("Position/attitude limit gate failed (clamped RAO invalid):\n  " + "\n  ".join(clamp_violations))


if __name__ == "__main__":
    main()
