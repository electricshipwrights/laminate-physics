#!/usr/bin/env python3
"""
Tests for the validation scorecard (`scripts/scorecard.py`, `scripts/scorecard_suites.py`).

No solver or compiler is run. Verifies:
  1. `Check` scoring: relative, absolute and bound checks, sign convention, ties, non-finite values.
  2. Every `scripts/validate_*.py` / `run_*.py` is a registered suite or an explained exclusion.
  3. Log scraping and result scrubbing.
  4. Extractors turn a diverged closure into a missed target instead of dropping it.
  5. `diff` compares checks suite by suite, since two suites may reuse a check id.
  6. An end-to-end run of a stand-in runner in a temporary tree: record, score, render, check,
     and detection of a result file or a source file that changed after it was recorded.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import textwrap

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
# The stand-in runner's helper is rewritten within one second at the same size, which a cached .pyc would mask.
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import scorecard as sc  # noqa: E402
import scorecard_suites as reg  # noqa: E402


def test_check_scoring() -> None:
    assert reg.rel("a", "a", 110.0, 100.0, 0.15).status == "met"
    assert reg.rel("a", "a", 120.0, 100.0, 0.15).status == "miss"
    assert reg.rel("a", "a", 115.0, 100.0, 0.15).status == "met", "a value on the target counts as met"
    assert reg.rel("a", "a", 120.0, 100.0).status == "info", "no target means reported only"
    # Negative quantities: the sign says whether the magnitude is too large or too small.
    low = reg.rel("a", "a", -37.0, -66.0, 0.15)
    assert low.status == "miss" and low.error < 0, low.error
    assert reg.rel("a", "a", -70.0, -66.0, 0.15).error > 0
    assert reg.rel("a", "a", float("nan"), 1.0, 0.15).status == "miss"
    assert reg.Check("a", "a", None, 1.0, target=0.15).status == "miss", "a run with no number misses its target"
    assert reg.absolute("a", "a", 2.2, 2.0, 0.25).status == "met"
    assert reg.absolute("a", "a", 2.2, 2.0, 0.1).status == "miss"
    assert reg.bound("a", "a", 0.9, ">=", 1.0).status == "miss"
    assert reg.bound("a", "a", 1.2, ">=", 1.0).status == "met"
    assert reg.bound("a", "a", 0.04, "<=", 0.05).status == "met"
    j = reg.rel("x.y", "label", 1.23456789, 1.0, 0.1, variant="SST", units="N", e4_gci=0.0123456, e4_shift_spread=0.0025).to_json()
    assert j["measured"] == 1.23457 and j["status"] == "miss" and j["variant"] == "SST" and j["op"] == "<="
    assert j["e4_gci"] == 0.0123456 and j["e4_shift_spread"] == 0.0025
    assert j["vv"] == reg.VV_VALIDATION
    assert reg.rel("c", "c", 1.0, 1.0, 0.1, ref=reg.REF_CROSS).to_json()["vv"] == reg.VV_CODE
    assert reg.bound("s", "s", 2.0, ">=", 1.0, ref=reg.REF_ANALYTIC, vv=reg.VV_SOLUTION).to_json()["vv"] == reg.VV_SOLUTION
    assert "target" not in reg.info("i", "i", 1.0).to_json()
    assert "e4_gci" not in reg.info("i", "i", 1.0).to_json()
    print("  [PASS] check scoring: rel / abs / bound, sign convention, ties, missing values, V&V tags, E4 bounds")


def test_registry_is_complete() -> None:
    problems = sc.registry_problems()
    assert not problems, "\n".join(problems)
    for suite in reg.SUITES:
        assert suite.tier in ("fast", "full"), suite.id
        assert suite.vv in reg.VV_KINDS, f"{suite.id}: unknown vv category {suite.vv}"
        assert suite.test_role in reg.ROLE_KINDS, f"{suite.id}: unknown test_role {suite.test_role}"
        assert not (suite.json_flag and suite.result_path), f"{suite.id}: give json_flag or result_path, not both"
        if suite.tier == "fast":
            assert suite.no_metal_args is not None, f"{suite.id}: a fast suite must run without Metal"
    # Cross-code Hummingbird comparison is verification, not empirical validation.
    assert reg.by_id()["hummingbird"].vv == reg.VV_CODE
    assert reg.by_id()["sdf_grid"].vv == reg.VV_SOLUTION
    assert reg.by_id()["journee"].vv == reg.VV_VALIDATION
    # Every empirical validation suite carries Oberkampf & Trucano 4-tier tags, application pyramid(s),
    # calibration_dev vs blind_validation split, and measurement-specificity level (L1-L5).
    for suite in reg.SUITES:
        if suite.vv == reg.VV_VALIDATION:
            assert suite.val_tier in reg.VAL_TIERS, f"{suite.id}: invalid val_tier {suite.val_tier!r}"
            assert suite.val_split in reg.VAL_SPLITS, f"{suite.id}: invalid val_split {suite.val_split!r}"
            assert suite.measurement_level in reg.MEAS_LEVELS, f"{suite.id}: invalid measurement_level {suite.measurement_level!r}"
            assert suite.applications and all(a in reg.APP_PYRAMIDS for a in suite.applications), f"{suite.id}: invalid applications {suite.applications!r}"
    assert reg.by_id()["interfoam_dambreak"].val_tier == reg.VAL_TIER_UNIT
    assert reg.by_id()["journee"].val_tier == reg.VAL_TIER_BENCHMARK
    assert reg.by_id()["self_propulsion"].val_tier == reg.VAL_TIER_SUBSYSTEM
    assert reg.by_id()["journee"].val_split == reg.SPLIT_CALIBRATION
    assert reg.by_id()["u1_foil"].val_split == reg.SPLIT_CALIBRATION
    assert reg.by_id()["self_propulsion"].val_split == reg.SPLIT_BLIND
    assert reg.by_id()["hullwave_foiling_efd"].val_split == reg.SPLIT_BLIND
    assert reg.by_id()["local_fields"].measurement_level == reg.MEAS_L3_SURFACE_WAVE
    assert reg.by_id()["interfoam_les"].measurement_level == reg.MEAS_L3_SURFACE_WAVE
    # Partition invariants on live scorecard: blind + calib == total AND L1..L5 == total (overall & per solver).
    if os.path.isfile(sc._abs(sc.BASELINES)):
        live = sc.build_scorecard()
        val = live["summary"]["validation"]
        by_sp = val["by_split"]
        assert by_sp[reg.SPLIT_BLIND]["total"] + by_sp[reg.SPLIT_CALIBRATION]["total"] == val["total"]["total"]
        assert by_sp[reg.SPLIT_BLIND]["met"] + by_sp[reg.SPLIT_CALIBRATION]["met"] == val["total"]["met"]
        by_ml = val["by_measurement_level"]
        assert sum(by_ml[m]["total"] for m in reg.MEAS_LEVELS) == val["total"]["total"]
        assert sum(by_ml[m]["met"] for m in reg.MEAS_LEVELS) == val["total"]["met"]
        for solver, cell in val["by_solver"].items():
            scells = val["by_solver_split"].get(solver, {})
            tot_s = sum(scells.get(sp, {}).get("total", 0) for sp in reg.VAL_SPLITS)
            met_s = sum(scells.get(sp, {}).get("met", 0) for sp in reg.VAL_SPLITS)
            assert tot_s == cell["total"] and met_s == cell["met"], (solver, cell, scells)
            mcells = val["by_solver_measurement_level"].get(solver, {})
            tot_m = sum(mcells.get(m, {}).get("total", 0) for m in reg.MEAS_LEVELS)
            met_m = sum(mcells.get(m, {}).get("met", 0) for m in reg.MEAS_LEVELS)
            assert tot_m == cell["total"] and met_m == cell["met"], (solver, cell, mcells)
    # Test-role hygiene separates regression-stability suites from algorithm-verification and empirical-validation suites.
    assert reg.by_id()["high_speed_cfl"].test_role == reg.ROLE_REGRESSION
    assert reg.by_id()["mms_consistency"].test_role == reg.ROLE_ALGORITHM
    assert reg.by_id()["journee"].test_role == reg.ROLE_VALIDATION
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        sc.cmd_list(argparse.Namespace(vv="", role=reg.ROLE_REGRESSION))
    assert "high_speed_cfl" in out.getvalue() and "journee" not in out.getvalue(), out.getvalue()
    for script, why in reg.EXCLUDED.items():
        assert why.strip(), f"{script} is excluded without a reason"
    print(f"  [PASS] registry: {len(reg.SUITES)} suites, {len(reg.EXCLUDED)} explained exclusions, every runner accounted for")


def test_log_scraping_and_scrub() -> None:
    log = "\n".join([
        "  [PASS] buoyancy within 1%",
        "\x1b[32m[ MET ]\x1b[0m   drag   within  15%",
        "  [FAIL] pitch RAO 19.7% > 15%",
        "[GAP] roadmap gate not met",
        "[MISS] target",
        "[SKIP] no bricks",
        "nothing [here]",
        "  -> Test 6.1 PASSED",
        "  >> TEST 4.1 PASSED (exact discrete FV Jacobian inverse on GPU)!",
        "  PASS Test 7.4 (max error = 2.47%)",
        "  -> Test 8.2 FAILED",
        "  -> PASS Wadlin (1955) EFD gate: max_rel_err = 3.95% (<= 8%)",
        "  >> ALL LEVEL 2 BODY-FREE WAVE TESTS PASSED!",
        "ALL MILESTONE 6 SURFACE + WLS VALIDATION TESTS PASSED!",
        "  PASS 2 SUITE 1: 3D WINGS & MARINE RUDDERS",
        "  Green water test: GW sub-tris = 126 (> 0 PASS)",
    ])
    lines = sc.parse_status_lines(log)
    assert [ln["status"] for ln in lines] == ["pass", "met", "fail", "gap", "miss", "skip", "pass", "pass", "pass", "fail", "pass"], lines
    assert lines[1]["text"] == "drag within 15%"
    assert [ln["text"] for ln in lines[6:]] == ["Test 6.1", "TEST 4.1 (exact discrete FV Jacobian inverse on GPU)", "Test 7.4 (max error = 2.47%)", "Test 8.2",
                                            "Wadlin (1955) EFD gate: max_rel_err = 3.95% (<= 8%)"], lines[6:]
    raw = {"a": 1.5, "stdout": "steps=3", "trace_csv": "/var/folders/x/trace.csv", "rows": [{"p": "/Users/someone/x", "v": 2}], "rel": "lam_vof/x.json"}
    assert sc.scrub(raw) == {"a": 1.5, "rows": [{"v": 2}], "rel": "lam_vof/x.json"}
    print("  [PASS] log status lines parsed; machine-local paths and raw stdout scrubbed from results")


def test_failure_tail_is_fit_to_commit() -> None:
    log = "\n".join([
        "lam: compiling",
        "  C99 header:   /var/folders/xx/T/cache/kernel.h",
        "  wrote /Users/someone/scratch/out.bin",
        "Traceback (most recent call last):",
        f'  File "{os.path.join(sc.REPO, "scripts", "x.py")}", line 3, in <module>',
        "",
        "gate FAILED:",
        "  drift 1.19% > 0.50%",
    ])
    tail = sc.failure_tail(log)
    assert tail == ["Traceback (most recent call last):", '  File "scripts/x.py", line 3, in <module>', "gate FAILED:", "  drift 1.19% > 0.50%"], tail
    assert len(sc.failure_tail("\n".join(f"line {i}" for i in range(100)))) == sc.MAX_TAIL_LINES
    print("  [PASS] a failed run's closing lines: compiler chatter and machine-local paths left out, repo paths relative")


def test_failed_closure_is_a_miss() -> None:
    row = {"R_efd_N": 100.0, "R_SA_N": 120.0, "R_SST_N": 104.0, "error_SST_PLIC": "pipeline exited 1: fault=0x4"}
    checks = {c.id: c for c in reg._per_closure("hull.rt", "Hull resistance", row, "R_{tag}_N", row["R_efd_N"], 0.15)}
    assert set(checks) == {"hull.rt.sa", "hull.rt.sst", "hull.rt.sst_plic"}, sorted(checks)
    assert checks["hull.rt.sa"].status == "miss" and checks["hull.rt.sst"].status == "met"
    failed = checks["hull.rt.sst_plic"]
    assert failed.status == "miss" and failed.measured is None and "fault=0x4" in failed.label
    assert failed.variant == "SST + PLIC"

    # Side by side: the failed pipeline counts as run but not met, and the median uses only the case all three finished.
    other = {"R_efd_N": 50.0, "R_SA_N": 51.0, "R_SST_N": 60.0, "R_SST_PLIC_N": 45.0}
    both = [c.to_json() for r, tag in ((row, "a"), (other, "b")) for c in reg._per_closure(f"hull.{tag}.rt", f"Hull {tag}", r, "R_{tag}_N", r["R_efd_N"], 0.15)]
    (cmp_row,) = sc.closure_comparison([{"id": "hulls", "checks": both}])
    assert cmp_row["variants"] == ["SA", "SST", "SST + PLIC"] and cmp_row["cases"] == 2 and cmp_row["compared"] == 1, cmp_row
    assert cmp_row["vv"] == reg.VV_VALIDATION
    assert cmp_row["by_variant"]["SST + PLIC"] == {"met": 1, "failed": 1, "median_abs_error": 0.1}, cmp_row
    assert cmp_row["by_variant"]["SA"]["met"] == 1 and abs(cmp_row["by_variant"]["SA"]["median_abs_error"] - 0.02) < 1e-12
    # Verification and empirical validation checks in the same suite are not pooled into one comparison row.
    code_case = [c.to_json() for c in reg._per_closure("wave.hs", "Wave Hs", {"R_SA_N": 99.0, "R_SST_N": 100.0}, "R_{tag}_N", 100.0, 0.05, ref=reg.REF_ANALYTIC)]
    mixed_rows = sc.closure_comparison([{"id": "mixed", "checks": both + code_case}])
    assert len(mixed_rows) == 2 and {r["vv"] for r in mixed_rows} == {reg.VV_VALIDATION, reg.VV_CODE}, mixed_rows
    print("  [PASS] a closure that diverged is scored as a missed target, not dropped, and is compared like for like (split by V&V)")


def test_render_orders_gaps_and_is_stable() -> None:
    def suite(sid, checks, vv=reg.VV_VALIDATION, val_tier=reg.VAL_TIER_BENCHMARK, val_split=reg.SPLIT_BLIND, measurement_level=reg.MEAS_L1_GLOBAL):
        d = {"id": sid, "title": "T", "solver": "interfoam", "vv": vv, "script": "scripts/x.py", "run": {"status": "ok", "command": "python3 scripts/x.py", "wall_s": 12.0},
             "status_lines": {"pass": 1, "fail": 0, "failing": []}, "checks": [c.to_json() for c in checks]}
        if vv == reg.VV_VALIDATION:
            d["val_tier"] = val_tier
            d["val_split"] = val_split
            d["measurement_level"] = measurement_level
        return d

    suites = [
        suite(
            "one",
            [
                reg.rel("small", "small miss", 117.0, 100.0, 0.15, val_tier=reg.VAL_TIER_UNIT, val_split=reg.SPLIT_CALIBRATION, measurement_level=reg.MEAS_L3_SURFACE_WAVE),
                reg.rel("ok", "fine", 101.0, 100.0, 0.15),
            ],
            val_tier=reg.VAL_TIER_BENCHMARK,
            val_split=reg.SPLIT_BLIND,
            measurement_level=reg.MEAS_L1_GLOBAL,
        ),
        suite(
            "two",
            [
                reg.rel("big", "big miss", 190.0, 100.0, 0.15, val_tier=reg.VAL_TIER_SUBSYSTEM, val_split=reg.SPLIT_BLIND, measurement_level=reg.MEAS_L5_FLOW_FIELD),
                reg.bound("b", "order", 0.5, ">=", 1.0, ref=reg.REF_ANALYTIC, vv=reg.VV_SOLUTION),
                reg.rel("cc", "cross ok", 102.0, 100.0, 0.15, ref=reg.REF_CROSS),
                reg.info("i", "note", 3.0),
            ],
            vv=reg.VV_SOLUTION,
        ),
    ]
    card = {"schema": sc.SCHEMA, "summary": sc.summarize(suites), "suites": suites}
    assert card["summary"]["targets"][reg.REF_EFD] == {"met": 1, "total": 3}
    assert card["summary"]["targets"][reg.REF_ANALYTIC] == {"met": 0, "total": 1}
    assert card["summary"]["targets"][reg.REF_CROSS] == {"met": 1, "total": 1}
    # Solution verification and cross-code verification are kept separate from empirical validation without double-counting.
    assert card["summary"]["targets_by_vv"][reg.VV_VALIDATION] == {"met": 1, "total": 3}
    assert card["summary"]["targets_by_vv"][reg.VV_CODE] == {"met": 1, "total": 1}
    assert card["summary"]["targets_by_vv"][reg.VV_SOLUTION] == {"met": 0, "total": 1}
    assert card["summary"]["verification"]["totals"] == {
        "code_analytic": {"met": 0, "total": 0},
        "code_cross": {"met": 1, "total": 1},
        "solution": {"met": 0, "total": 1},
    }
    assert card["summary"]["validation"]["total"] == {"met": 1, "total": 3}
    assert card["summary"]["validation"]["by_tier"] == {
        reg.VAL_TIER_UNIT: {"met": 0, "total": 1},
        reg.VAL_TIER_BENCHMARK: {"met": 1, "total": 1},
        reg.VAL_TIER_SUBSYSTEM: {"met": 0, "total": 1},
        reg.VAL_TIER_SYSTEM: {"met": 0, "total": 0},
    }
    assert card["summary"]["validation"]["by_split"] == {
        reg.SPLIT_BLIND: {"met": 1, "total": 2},
        reg.SPLIT_CALIBRATION: {"met": 0, "total": 1},
    }
    assert card["summary"]["validation"]["by_measurement_level"] == {
        reg.MEAS_L1_GLOBAL: {"met": 1, "total": 1},
        reg.MEAS_L2_COMPONENT: {"met": 0, "total": 0},
        reg.MEAS_L3_SURFACE_WAVE: {"met": 0, "total": 1},
        reg.MEAS_L4_WALL_SHEAR: {"met": 0, "total": 0},
        reg.MEAS_L5_FLOW_FIELD: {"met": 0, "total": 1},
    }
    md = sc.render(card)
    assert md == sc.render(json.loads(json.dumps(card))), "render must be a pure function of the JSON"
    assert "### Verification (Code & Solution Verification" in md
    assert "### Empirical Validation (Physical Experiments" in md
    assert "| Solver | Blind validation (held-out) | Calibration / dev | All Lab / EFD |" in md
    assert "#### Empirical validation by Oberkampf & Trucano 4-tier hierarchy" in md
    assert "#### Empirical validation by measurement specificity" in md
    assert "| 4. Complete system | none | 0 / 0 |" in md
    gaps = md[md.index("## Missed targets"):md.index("## Results by suite")]
    assert gaps.index("big miss") < gaps.index("order") < gaps.index("small miss"), gaps
    assert "fine" not in gaps and "note" not in gaps and "cross ok" not in gaps
    assert "+17.0%" in md and "±15%" in md and "≥ 1" in md
    # A miss that would round onto its target is printed with enough digits to show it is a miss, and pipes are escaped.
    near = suite("near", [
        reg.rel("n", "near | pipe", 115.02, 100.0, 0.15, e4_gci=0.012, e4_shift_spread=0.003),
        reg.rel("v.sa", "variant e4", 102.0, 100.0, 0.15, variant="SA", e4_gci=0.005),
    ])
    near_md = sc.render({"schema": sc.SCHEMA, "summary": sc.summarize([near]), "suites": [near]})
    assert "+15.02%" in near_md and r"near \| pipe" in near_md, near_md
    assert "| E4 bound |" in near_md and "GCI ±1.2%; shift ±0.3%" in near_md, near_md
    assert "GCI ±0.5%" in near_md, near_md
    # E1 (±) and UQ (±) columns render in both plain and variant tables when populated.
    uq_checks = [
        {**reg.rel("uq.jbc", "JBC n_SP", 7.837, 7.80, 0.15, units="rps", val_tier=reg.VAL_TIER_SUBSYSTEM, val_split=reg.SPLIT_BLIND, e1_uncert=0.00943, uq_input_ci=0.014).to_json(), "v_metric": 0.995},
        {**reg.rel("uq.v.sa", "Athena RT", 45.0, 43.7, 0.15, units="N", variant="SA", val_tier=reg.VAL_TIER_BENCHMARK, val_split=reg.SPLIT_CALIBRATION, e1_uncert=0.0225).to_json(), "v_metric": 0.970},
        {**reg.rel("uq.v.sst", "Athena RT", 44.1, 43.7, 0.15, units="N", variant="SST", val_tier=reg.VAL_TIER_BENCHMARK, val_split=reg.SPLIT_CALIBRATION, e1_uncert=0.0225).to_json(), "v_metric": 0.991},
    ]
    uq_suite = {
        "id": "uq_demo",
        "title": "suite uq_demo",
        "solver": "interfoam",
        "vv": reg.VV_VALIDATION,
        "val_tier": reg.VAL_TIER_BENCHMARK,
        "val_split": reg.SPLIT_BLIND,
        "script": "scripts/validate_uq_demo.py",
        "run": {"status": "ok", "wall_s": 1.0, "command": "python3 scripts/validate_uq_demo.py"},
        "status_lines": {"pass": 0, "fail": 0, "failing": []},
        "checks": uq_checks,
        "validation_metrics": {"n_v": 4, "v_mean": 0.989, "v_min": 0.97, "n_emp_v": 3, "v_emp_mean": 0.985, "v_emp_min": 0.97, "n_verif_v": 1, "v_verif_mean": 1.0, "e1_max_rel": 0.0225},
    }
    uq_md = sc.render({"schema": sc.SCHEMA, "summary": sc.summarize([uq_suite]), "suites": [uq_suite]})
    assert "| E1 (±) | UQ (±) |" in uq_md and "| V |" in uq_md, uq_md
    assert "±0.943%" in uq_md and "±1.4%" in uq_md and "±2.25%" in uq_md and "0.995" in uq_md, uq_md
    assert "(E4, E1, V)" in uq_md and "V_emp = **0.985**" in uq_md and "V_verif = 1.000" in uq_md and "V=0.991" in uq_md, uq_md
    # Unknown vv categories must not crash summarize() before extract_error is reported, and old schema < sc.SCHEMA fails clearly in render().
    bad_suite = suite("bad", [reg.Check("b.bad", "bad vv", 101.0, 100.0, error=0.01, target=0.05, vv="bogus_vv")])
    bad_sum = sc.summarize([bad_suite])
    assert bad_sum["validation"]["total"] == {"met": 0, "total": 0}
    try:
        sc.render({"schema": sc.SCHEMA - 1, "summary": bad_sum, "suites": []})
        raise AssertionError("expected ValueError for stale schema")
    except ValueError as e:
        assert "scorecard.py score" in str(e), e
    # Non-ok suites in suites_by_val_tier render cleanly (e.g. failed / skipped).
    failed_suite = {**suite("fail_sys", [], vv=reg.VV_VALIDATION, val_tier=reg.VAL_TIER_SYSTEM), "run": {"status": "failed"}}
    fail_md = sc.render({"schema": sc.SCHEMA, "summary": sc.summarize([failed_suite]), "suites": [failed_suite]})
    assert "| 4. Complete system | 1 failed | 0 / 0 |" in fail_md, fail_md
    print("  [PASS] render: deterministic, V&V split summary, gap list sorted by overshoot, info rows, invalid vv, tier+blind/calib summary & E4 column")


def test_diff_keeps_suites_apart() -> None:
    """Two suites may report a check under the same id; a change in one must not be read off the other."""
    def card(two_measured):
        def suite(sid, measured):
            return {"id": sid, "run": {"status": "ok"}, "checks": [reg.rel("shared", "drag", measured, 100.0, 0.15).to_json()]}
        return {"suites": [suite("one", 101.0), suite("two", two_measured)]}

    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for name, measured in (("old.json", 102.0), ("new.json", 130.0)):
            paths.append(os.path.join(tmp, name))
            with open(paths[-1], "w", encoding="utf-8") as f:
                json.dump(card(measured), f)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sc.cmd_diff(argparse.Namespace(old=paths[0], new=paths[1], min_move=0.01, flips_only=False))
    text = out.getvalue()
    assert "checks: 2 -> 2" in text, text
    assert " met -> miss two/shared" in text and "moved two/shared: +2.0% -> +30.0%" in text, text
    assert "moved V two/shared:" in text and "suite two V:" in text, text
    assert "one/shared" not in text, text
    # Also verify diff reports continuous V changes even when a binary qualification gate does NOT flip.
    with tempfile.TemporaryDirectory() as tmp:
        p_old, p_new = os.path.join(tmp, "o.json"), os.path.join(tmp, "n.json")
        with open(p_old, "w", encoding="utf-8") as fo:
            json.dump(card(102.0), fo)   # met (+2%), V=0.980
        with open(p_new, "w", encoding="utf-8") as fn:
            json.dump(card(112.0), fn)   # still met (+12%), V=0.881
        out2 = io.StringIO()
        with contextlib.redirect_stdout(out2):
            sc.cmd_diff(argparse.Namespace(old=p_old, new=p_new, min_move=0.01, min_v_move=0.005, flips_only=False))
    text2 = out2.getvalue()
    assert "met -> miss" not in text2 and "moved V two/shared:" in text2 and "suite two V:" in text2, text2
    print("  [PASS] diff: checks with the same id in two suites are compared separately, and continuous V moves are tracked without gate flips")


_FAKE_RUNNER = '''
import json, sys
import fake_helper
print("  [PASS] first gate")
print("  [FAIL] second gate")
out = sys.argv[sys.argv.index("--json-out") + 1]
json.dump({"drag_N": fake_helper.DRAG, "efd_N": 100.0, "stdout": "noise", "trace": "/tmp/t.csv"}, open(out, "w"))
sys.exit(int(sys.argv[1]))
'''


def _fake_extract(raw, ctx):
    yield reg.rel("fake.drag", "Fake hull drag", raw["drag_N"], raw["efd_N"], ctx.targets["resistance_rel"], units="N")


def test_end_to_end_in_a_temporary_tree() -> None:
    saved = (sc.REPO, reg.SUITES, reg.EXCLUDED)
    with tempfile.TemporaryDirectory(prefix="test_scorecard_") as tmp:
        for d in ("scripts", "validation", "lam_hydro", "stdlib"):
            os.makedirs(os.path.join(tmp, d))
        with open(os.path.join(tmp, "scripts", "validate_fake.py"), "w") as f:
            f.write(textwrap.dedent(_FAKE_RUNNER))
        with open(os.path.join(tmp, "scripts", "fake_helper.py"), "w") as f:
            f.write("DRAG = 112.0\nREF = 'fake_ref.json'\nGATE = 'future_phase_gates'\n")
        with open(os.path.join(tmp, "lam_hydro", "fake_ref.json"), "w") as f:
            f.write('{"ref": 100.0}\n')
        with open(os.path.join(tmp, "lam_hydro", "hydro.lay"), "w") as f:
            f.write("// solver source\n")
        with open(os.path.join(tmp, "lam_hydro", "results.json"), "w") as f:
            f.write("{}\n")  # result files next to the solver are not sources
        with open(os.path.join(tmp, "laminate.toml"), "w") as f:
            f.write('laminate @ "' + "0" * 40 + '"\n')
        with open(os.path.join(tmp, "validation", "baselines.json"), "w") as f:
            json.dump({"future_phase_gates": {}, "scorecard_targets": {"resistance_rel": 0.15}}, f)
        fake = reg.Suite("fake", "Stand-in runner", "hydro", "validate_fake.py", args=("0",), no_metal_args=("0",), json_flag="--json-out", tier="fast", extract=_fake_extract, vv=reg.VV_VALIDATION, val_tier=reg.VAL_TIER_BENCHMARK, val_split=reg.SPLIT_BLIND, measurement_level=reg.MEAS_L1_GLOBAL, applications=(reg.APP_MONOHULL,))
        try:
            sc.REPO, reg.SUITES, reg.EXCLUDED = tmp, [fake], {}
            assert not sc.registry_problems(), sc.registry_problems()
            files = sc.source_files(fake)
            assert sorted(files) == ["lam_hydro/fake_ref.json", "lam_hydro/hydro.lay", "laminate.toml", "scripts/fake_helper.py", "scripts/validate_fake.py"], files
            assert sc.baseline_sections(fake) == ["future_phase_gates"]

            meta = sc.run_suite(fake, lam_bin="unused", pinned=False, host={})
            assert meta["status"] == "ok" and meta["exit_code"] == 0, meta
            assert [ln["status"] for ln in meta["status_lines"]] == ["pass", "fail"]
            assert meta["sources_digest"] == sc.sources_digest(fake)
            sc._dump(f"{sc.RUNS_DIR}/fake.json", meta)
            raw = sc._load(fake.raw_path)
            assert raw == {"drag_N": 112.0, "efd_N": 100.0}, raw

            with contextlib.redirect_stdout(io.StringIO()):
                assert sc.cmd_score(None) == 0 and sc.cmd_render(None) == 0
                assert sc.cmd_check(None) == 0
            card = sc._load(sc.SCORECARD_JSON)
            (check,) = card["suites"][0]["checks"]
            assert check["status"] == "met" and math.isclose(check["error"], 0.12), check
            assert card["suites"][0]["status_lines"] == {"pass": 1, "fail": 1, "failing": ["second gate"]}
            assert "Fake hull drag" in open(os.path.join(tmp, sc.SCORECARD_MD), encoding="utf-8").read()
            assert sc.stale_suites() == []

            # A source edit makes the suite stale without touching the recorded score.
            with open(os.path.join(tmp, "scripts", "fake_helper.py"), "w") as f:
                f.write("DRAG = 140.0\n")
            stale = sc.stale_suites()
            assert [sid for sid, _ in stale] == ["fake"], stale
            with contextlib.redirect_stdout(io.StringIO()):
                assert sc.cmd_check(None) == 0

            # A result file edited behind the scorecard's back is refused rather than scored.
            sc._dump(fake.raw_path, {"drag_N": 100.0, "efd_N": 100.0})
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                assert sc.cmd_check(None) == 1
            assert "has changed since this suite was recorded" in err.getvalue(), err.getvalue()

            # Re-running records the new sources; a failing exit code is kept alongside the numbers.
            failing = reg.Suite("fake", "Stand-in runner", "hydro", "validate_fake.py", args=("3",), no_metal_args=("3",), json_flag="--json-out", tier="fast", extract=_fake_extract, vv=reg.VV_VALIDATION, val_tier=reg.VAL_TIER_BENCHMARK, val_split=reg.SPLIT_BLIND, measurement_level=reg.MEAS_L1_GLOBAL, applications=(reg.APP_MONOHULL,))
            reg.SUITES = [failing]
            meta = sc.run_suite(failing, lam_bin="unused", pinned=False, host={})
            assert meta["status"] == "failed" and meta["exit_code"] == 3 and meta["log_tail"], meta
            sc._dump(f"{sc.RUNS_DIR}/fake.json", meta)
            entry = sc.build_scorecard()["suites"][0]
            assert entry["run"]["status"] == "failed" and entry["checks"][0]["status"] == "miss", entry
            assert sc.stale_suites() == []

            # A failed runner that crashes before writing its result file is recorded without an extract_error.
            with open(os.path.join(tmp, "scripts", "validate_fake.py"), "w") as f:
                f.write("import sys\nprint('[FAIL] crashed early')\nsys.exit(2)\n")
            meta = sc.run_suite(failing, lam_bin="unused", pinned=False, host={})
            assert meta["status"] == "failed" and "result_sha256" not in meta, meta
            sc._dump(f"{sc.RUNS_DIR}/fake.json", meta)
            with contextlib.redirect_stdout(io.StringIO()):
                assert sc.cmd_score(None) == 0 and sc.cmd_render(None) == 0 and sc.cmd_check(None) == 0
            crashed_entry = sc._load(sc.SCORECARD_JSON)["suites"][0]
            assert crashed_entry["run"]["status"] == "failed" and "extract_error" not in crashed_entry and crashed_entry["checks"] == []

            # Empirical validation check emitted by a non-VV_VALIDATION suite without val_tier/val_split/measurement_level (or with unknown/stray tags) must produce extract_error.
            sc._dump(f"{sc.RUNS_DIR}/fake.json", {"status": "ok", "exit_code": 0, "status_lines": []})
            sc._dump(fake.raw_path, {"drag_N": 100.0, "efd_N": 100.0})
            miss_suite = reg.Suite(
                "fake", "Stand-in", "hydro", "validate_fake.py", json_flag="--json-out", tier="fast", no_metal_args=(),
                vv=reg.VV_CODE,
                extract=lambda _r, _c: [
                    reg.rel("emp.missing", "Missing tier, split, meas", 100.0, 100.0, 0.1),
                    reg.rel("emp.bad", "Bad tier, split, meas", 100.0, 100.0, 0.1, val_tier="bogus", val_split="bogus", measurement_level="bogus"),
                    reg.rel("code.stray", "Stray tier, split, meas", 100.0, 100.0, 0.1, ref=reg.REF_ANALYTIC, val_tier=reg.VAL_TIER_UNIT, val_split=reg.SPLIT_BLIND, measurement_level=reg.MEAS_L1_GLOBAL),
                ],
            )
            err_entry = sc.score_suite(miss_suite, sc.make_ctx())
            ex_err = err_entry.get("extract_error", "")
            assert "missing val_tier" in ex_err and "unknown val_tier" in ex_err and "val_tier set on non-empirical" in ex_err, ex_err
            assert "missing val_split" in ex_err and "unknown val_split" in ex_err and "val_split set on non-empirical" in ex_err, ex_err
            assert "missing measurement_level" in ex_err and "unknown measurement_level" in ex_err and "measurement_level set on non-empirical" in ex_err, ex_err

            # Calibration manifest audit: missing manifest, missing/duplicate/invalid entries, and blind provenance drift.
            lit_dir = os.path.join(tmp, "validation", "literature")
            os.makedirs(lit_dir, exist_ok=True)
            with open(os.path.join(lit_dir, "ds_a.json"), "w", encoding="utf-8") as f:
                f.write("{}\n")
            with open(os.path.join(lit_dir, "ds_b.json"), "w", encoding="utf-8") as f:
                f.write("{}\n")
            reg.SUITES = [fake]
            probs = sc.registry_problems()
            assert any("CALIBRATION_MANIFEST.json is missing" in p for p in probs), probs
            with open(os.path.join(tmp, sc.CALIBRATION_MANIFEST), "w", encoding="utf-8") as f:
                json.dump({
                    "datasets": [
                        {"file": "ds_a.json", "split": "blind_validation", "solvers": ["hydro"], "rationale": "ok"},
                        {"file": "ds_a.json", "split": "calibration_dev", "solvers": ["hydro"], "rationale": "dup"},
                        {"split": "bogus", "solvers": [], "rationale": ""},
                        {"file": "ghost.json", "split": "bogus", "solvers": ["hydro"], "rationale": "extra"},
                    ],
                    "model_parameter_ledger": [
                        {"id": "m1", "files": ["does/not/exist.lam"], "informed_by_datasets": ["ds_a.json", "unknown.json"]},
                    ],
                }, f)
            probs = "\n".join(sc.registry_problems())
            assert "duplicate dataset entry `ds_a.json`" in probs, probs
            assert "missing non-empty string `file`" in probs, probs
            assert "invalid split 'bogus'" in probs, probs
            assert "validation/literature/ds_b.json is missing" in probs, probs
            assert "nonexistent dataset validation/literature/ghost.json" in probs, probs
            assert "missing file `does/not/exist.lam`" in probs, probs
            assert "unknown dataset `unknown.json`" in probs, probs
            assert "classified as `blind_validation`" in probs, probs
            # Malformed experimental_uncertainty block and unparseable JSON in validation/literature/ are flagged by registry_problems().
            with open(os.path.join(lit_dir, "ds_a.json"), "w", encoding="utf-8") as f:
                json.dump({"experimental_uncertainty": {"schema": 99, "confidence_level": 2.0, "quantities": {}}}, f)
            with open(os.path.join(lit_dir, "ds_b.json"), "w", encoding="utf-8") as f:
                f.write("{not valid json\n")
            e1_probs = "\n".join(sc.registry_problems())
            assert "experimental_uncertainty.schema must be 1" in e1_probs, e1_probs
            assert "experimental_uncertainty.confidence_level" in e1_probs, e1_probs
            assert "ds_b.json could not be parsed" in e1_probs, e1_probs

            # _e1_val cross-converts combined_abs <-> combined_rel when ref is provided.
            with open(os.path.join(lit_dir, "ds_a.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "experimental_uncertainty": {
                        "schema": 1,
                        "confidence_level": 0.95,
                        "quantities": {
                            "abs_only": {"random_abs": 0.03, "bias_abs": 0.04, "combined_abs": 0.05, "source_note": "ok"},
                            "rel_only": {"random_rel": 0.03, "bias_rel": 0.04, "combined_rel": 0.05, "source_note": "ok"},
                        },
                        "source_note": "ok",
                    }
                }, f)
            reg._E1_CACHE.clear()
            ctx_tmp = reg.Ctx(gates={}, targets={}, baselines={}, root=tmp)
            assert math.isclose(reg._e1_val(ctx_tmp, "ds_a.json", "abs_only", mode="rel", ref=2.0), 0.025)
            assert math.isclose(reg._e1_val(ctx_tmp, "ds_a.json", "rel_only", mode="abs", ref=-4.0), 0.20)
        finally:
            sc.REPO, reg.SUITES, reg.EXCLUDED = saved
    print("  [PASS] end to end: run, score, render, check; stale sources and edited results are detected")


def test_rust_runner_integration() -> None:
    """`--runner rust` / `auto` invokes `lamx validate run`, avoids footer double-counting,
    tracks Rust sources in `sources_digest`, and rejects/falls back on stale `lamx` binaries."""
    saved = (sc.REPO, reg.SUITES, reg.EXCLUDED)
    with tempfile.TemporaryDirectory(prefix="test_scorecard_rust_") as tmp:
        for d in ("scripts", "validation", "lam_hydro", "stdlib", "crates/lam-validate/src"):
            os.makedirs(os.path.join(tmp, d))
        with open(os.path.join(tmp, "scripts", "validate_fake.py"), "w") as f:
            f.write(
                "import json, os, sys\n"
                "os.makedirs('validation/results', exist_ok=True)\n"
                "print('  [PASS] python fallback gate')\n"
                "json.dump({'drag_N': 108.0, 'efd_N': 100.0}, open('validation/results/fake_rust.json', 'w'))\n"
            )
        with open(os.path.join(tmp, "laminate.toml"), "w") as f:
            f.write('laminate @ "' + "0" * 40 + '"\n')
        with open(os.path.join(tmp, "lam_hydro", "hydro.lay"), "w") as f:
            f.write("// solver v1\n")
        with open(os.path.join(tmp, "crates/lam-validate/src/fake_rust.rs"), "w") as f:
            f.write("// rust runner v1\n")
        with open(os.path.join(tmp, "validation", "baselines.json"), "w") as f:
            json.dump({"future_phase_gates": {}, "scorecard_targets": {"resistance_rel": 0.15}}, f)
        fake_lamx = os.path.join(tmp, "fake_lamx")
        with open(fake_lamx, "w", encoding="utf-8") as f:
            f.write(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "assert sys.argv[1:4] == ['validate', 'run', 'fake_rust'], sys.argv\n"
                "out = sys.argv[sys.argv.index('--json-out') + 1]\n"
                "os.makedirs(os.path.dirname(out), exist_ok=True)\n"
                "print('=== fake_rust — Stand-in rust suite (cpu, 0.01s) ===')\n"
                "print('  [PASS] rust fake gate')\n"
                "print('Summary: fake_rust OK (1/1 checks, 0.01s)')\n"
                "json.dump({'drag_N': 105.0, 'efd_N': 100.0}, open(out, 'w'))\n"
            )
        os.chmod(fake_lamx, 0o755)
        # Ensure `fake_lamx` mtime is strictly newer than sources.
        newer = os.path.getmtime(os.path.join(tmp, "crates/lam-validate/src/fake_rust.rs")) + 5.0
        os.utime(fake_lamx, (newer, newer))
        suite = reg.Suite(
            "fake",
            "Stand-in rust suite",
            "hydro",
            "validate_fake.py",
            no_metal_args=(),
            result_path="validation/results/fake_rust.json",
            tier="fast",
            extract=_fake_extract,
            vv=reg.VV_VALIDATION,
            val_tier=reg.VAL_TIER_BENCHMARK,
            val_split=reg.SPLIT_BLIND,
            measurement_level=reg.MEAS_L1_GLOBAL,
            applications=(reg.APP_MONOHULL,),
            rust_suite="fake_rust",
        )
        try:
            sc.REPO, reg.SUITES, reg.EXCLUDED = tmp, [suite], {}
            # Verify `Summary: ... OK / FAILED` footer is never double-counted by parse_status_lines.
            assert len(sc.parse_status_lines("  [FAIL] one failure\nSummary: fake FAILED (0/1 checks, 0.01s)\n")) == 1

            meta = sc.run_suite(suite, lam_bin="unused", pinned=True, host={}, runner="rust", lamx_bin=fake_lamx)
            assert meta["status"] == "ok" and meta["command"].startswith("lamx validate run fake_rust"), meta
            assert meta["runner"] == "rust" and meta["lam_bin_pinned"] is False, meta
            assert meta["status_lines"] == [{"status": "pass", "text": "rust fake gate"}], meta
            sc._dump(f"{sc.RUNS_DIR}/fake.json", meta)
            with contextlib.redirect_stdout(io.StringIO()):
                assert sc.cmd_score(None) == 0 and sc.cmd_render(None) == 0 and sc.cmd_check(None) == 0
            card = sc._load(sc.SCORECARD_JSON)
            assert card["suites"][0]["checks"][0]["status"] == "met", card
            assert sc.stale_suites() == []

            # Editing the Rust suite source makes the recorded Rust run stale and blocks stale `lamx`.
            rs_path = os.path.join(tmp, "crates/lam-validate/src/fake_rust.rs")
            with open(rs_path, "w") as f:
                f.write("// rust runner v2\n")
            os.utime(rs_path, (newer + 10.0, newer + 10.0))
            assert [sid for sid, _ in sc.stale_suites()] == ["fake"]
            assert sc.lamx_stale_sources(fake_lamx, suite) == ["crates/lam-validate/src/fake_rust.rs"]
            try:
                sc.run_suite(suite, lam_bin="unused", pinned=True, host={}, runner="rust", lamx_bin=fake_lamx)
                raise AssertionError("expected RuntimeError for stale lamx under --runner rust")
            except RuntimeError as e:
                assert "bazel build" in str(e), e

            # Under `--runner auto`, stale `lamx` warns and falls back cleanly to Python.
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                fb_meta = sc.run_suite(suite, lam_bin="unused", pinned=True, host={}, runner="auto", lamx_bin=fake_lamx)
            assert fb_meta["status"] == "ok" and fb_meta["command"].startswith("python3 "), fb_meta
            assert "falling back to Python" in err_buf.getvalue()
        finally:
            sc.REPO, reg.SUITES, reg.EXCLUDED = saved
    print("  [PASS] rust runner integration: `lamx validate run`, no footer double-count, Rust staleness & fallback")


def main() -> int:
    test_check_scoring()
    test_registry_is_complete()
    test_log_scraping_and_scrub()
    test_failure_tail_is_fit_to_commit()
    test_failed_closure_is_a_miss()
    test_render_orders_gaps_and_is_stable()
    test_diff_keeps_suites_apart()
    test_end_to_end_in_a_temporary_tree()
    test_rust_runner_integration()
    print("ALL scorecard TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
