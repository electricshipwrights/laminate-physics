#!/usr/bin/env python3
"""Score recorded GPU benchmark results against the targets in validation/baselines.json.

This does not run any solver. It reads the result JSONs written by:
  run_vof_convergence.py, run_les_taylor_green.py, run_interfoam_les_validation.py,
  run_seakeeping_waves.py, run_seakeeping_irregular.py

Usage: python3 scripts/check_validation_targets.py [--root DIR]
Exit status: 0 if every target is met, 1 if any is missed, 2 if results are missing or unreadable.
"""
import argparse
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        return json.load(f)


def rel(got, ref):
    return abs(got - ref) / abs(ref)


def vof(root, gates):
    g = gates["A1_vof_advection"]
    d = load(root, "lam_vof/convergence_results.json")
    r = d["runs"]["128"]["cicsam_3d_sub3"]
    yield "swirl: shape error", r["rel_l1_pct"] / 100, "<=", g["swirl_shape_error_rel"]
    yield "swirl: interface thickness (cells)", r["end_thickness_cells"], "<=", g["swirl_interface_thickness_cells"]
    yield "swirl: volume drift", abs(r["rel_vol_drift"]), "<=", g["volume_drift_rel"]
    yield "swirl: convergence order", d["convergence"]["cicsam_3d_sub3"]["order_fit"], ">=", g["swirl_convergence_order_min"]


def les(root, gates):
    g = gates["L1_les_tgv"]
    runs = load(root, "lam_les/tgv_validation_results.json")["runs"]
    dns = max(p["eps_dns"] for p in load(REPO, "lam_les/tgv_dns_re1600_ref.json")["series"])
    none = runs["128_hrr_nosgs"]["rmse_ek_vs_dns"]
    for name in ("vreman_les", "wale_les"):
        r = runs[f"128_{name}"]
        e0 = r["series"][0]["ek"]
        yield f"{name}: energy RMSE / E0", r["rmse_ek_vs_dns"] / e0, "<=", g["ek_rmse_over_e0"]
        yield f"{name}: peak dissipation error", rel(r["peak_dissipation_rate"], dns), "<=", g["peak_dissipation_rel"]
        yield f"{name}: energy RMSE / no-model RMSE", r["rmse_ek_vs_dns"] / none, "<=", g["sgs_over_no_model_ek_rmse_max"]


def interfoam(root, gates):
    g = gates["V1_vof_stage3"]
    d = load(root, "lam_interfoam/les_validation_results.json")
    p1_ref = max(p["p_25ms_avg_kpa"] for p in load(REPO, "lam_interfoam/marin_highres_results.json")["marin_experiment"]["P1"])
    for name, stokes, marin in (("SA", "sa_upwind", "baseline_sa_upwind"), ("LES", "vreman_les", "vreman_les")):
        w = d["stokes_wave_31k"]["models"][stokes]
        m = d["marin_573k"][marin]
        yield f"{name}: Stokes amplitude loss", 1 - w["amplitude_retention"], "<=", g["stokes_3period_amplitude_loss_rel"]
        yield f"{name}: MARIN P1 peak error", rel(m["P1_peak_kPa"], p1_ref), "<=", g["marin_p1_peak_rel"]
        yield f"{name}: MARIN H4 RMSE (mm)", 1e3 * m["H4_rmse_m"], "<=", g["marin_h4_rmse_mm"]
        yield f"{name}: MARIN H2 RMSE (mm)", 1e3 * m["H2_rmse_m"], "<=", g["marin_h2_rmse_mm"]


def seakeeping(root, gates):
    g = gates["S1_seakeeping"]
    d = load(root, "lam_seakeeping/seakeeping_results.json")
    b = d["cutcell_vs_voxel_benchmark"]
    c = b["sdf_cutcell"]
    yield "buoyancy", rel(c["calm_buoyancy_N"], b["exact_buoyancy_N"]), "<=", g["buoyancy_rel"]
    yield "roll stiffness C44", rel(c["roll_restoring_C44_Nm_per_rad"], b["exact_C44_Nm_per_rad"]), "<=", g["restoring_stiffness_rel"]
    yield "pitch stiffness C55", rel(c["pitch_restoring_C55_Nm_per_rad"], b["exact_C55_Nm_per_rad"]), "<=", g["restoring_stiffness_rel"]
    decay = d["roll_decay_6dof"]["wigley"]["decay"]
    yield "roll period", rel(decay["natural_period_Tn_s"], decay["analytical_Tn_est_s"]), "<=", g["roll_period_rel"]
    for r in d["wigley_head_wave_sweep"]:
        if r["lambda_over_L"] < g["strip_theory_min_lambda_over_L"]:
            continue
        for dof in ("heave", "pitch"):
            err = rel(r["vof_cfd"][f"{dof}_rao_probe"], r["strip_theory_ref"][f"{dof}_rao"])
            yield f"{dof} RAO vs strip theory, lambda/L={r['lambda_over_L']:.2f}", err, "<=", g["strip_theory_rao_rel"]


def irregular(root, gates):
    g = gates["S1_seakeeping"]["irregular_hs_rel"]
    tank = load(root, "lam_seakeeping/irregular_results.json")["wave_only"]
    seas = {"head-sea tank": tank, **load(root, "lam_seakeeping/irregular_basin_results.json")["wave_only"]}
    for name, sea in seas.items():
        yield f"{name}: midship Hs error", abs(sea["probes"]["mid"]["hs_ratio"] - 1), "<=", g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=REPO, help="directory holding the lam_*/ result JSONs (default: this repo)")
    root = ap.parse_args().root
    gates = load(REPO, "validation/baselines.json")["future_phase_gates"]
    met = total = broken = 0
    for group in (vof, les, interfoam, seakeeping, irregular):
        print(f"\n{group.__name__}")
        try:
            rows = list(group(root, gates))
        except (OSError, ValueError, KeyError) as e:
            print(f"  [ERROR] {type(e).__name__}: {e}")
            broken += 1
            continue
        for label, got, op, target in rows:
            tie = math.isclose(got, target, rel_tol=1e-9)  # e.g. 1e3 * 0.0122 vs 12.2
            ok = math.isfinite(got) and (tie or (got <= target if op == "<=" else got >= target))
            met += ok
            total += 1
            print(f"  [{'MET ' if ok else 'MISS'}] {label}: {got:.4g} (target {op} {target:g})")
    print(f"\n{met}/{total} targets met" + (f"; {broken} group(s) could not be read" if broken else ""))
    return 2 if broken else int(met < total)


if __name__ == "__main__":
    sys.exit(main())
