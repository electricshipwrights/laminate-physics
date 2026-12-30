#!/usr/bin/env python3
"""
Verifies that deterministic fixture generators reproduce the checked-in `problems*.json`
files without mutating the working tree.

Each generator is executed in an isolated temporary copy of the repository. The regenerated
JSON is compared structurally (identical keys, list lengths, types, strings, ints, bools)
and numerically against the checked-in fixture with a tight relative/absolute tolerance
(absorbing 1-ULP cross-platform libm differences between macOS arm64 and Linux x86_64 while
catching formula drift, missing problems, or truncated fixtures).

Usage:
  python3 scripts/check_fixtures.py                                  # Check all 19 generators
  python3 scripts/check_fixtures.py --only stdlib/problems.json      # Check one or more fixtures
  python3 scripts/check_fixtures.py --verify-registered <a,b,...>    # Verify Bazel target list matches SAFE_GENERATORS
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cli import find_lam_bin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (generator_script_rel, generator_args, fixture_json_rel, float_tol)
# Omitted due to external toolchain requirement:
#   - scripts/gen_sdf_brick_fixtures.mjs (requires Node.js + sibling ../network-surface)
SAFE_GENERATORS: list[tuple[str, tuple[str, ...], str, float]] = [
    ("scripts/gen_stdlib_problems.py", (), "stdlib/problems.json", 1e-12),
    ("scripts/gen_lam_hydro.py", (), "lam_hydro/problems.json", 1e-12),
    ("scripts/gen_hull_roll_opt.py", ("--gen-fixtures",), "lam_hydro/problems_hull_roll_opt.json", 1e-12),
    ("scripts/gen_lam_les.py", (), "lam_les/problems.json", 1e-12),
    ("scripts/gen_lam_vof.py", (), "lam_vof/problems.json", 1e-12),
    ("scripts/gen_lam_interfoam.py", (), "lam_interfoam/problems.json", 1e-12),
    ("scripts/gen_lam_seakeeping.py", (), "lam_seakeeping/problems.json", 1e-12),
    ("scripts/gen_sdf_foil_fixtures.py", (), "lam_sdf_foil/problems.json", 1e-12),
    ("scripts/gen_lam_hullwave.py", (), "lam_hullwave/problems.json", 1e-5),
    ("scripts/gen_lam_hullwave_rk4.py", (), "lam_hullwave/problems_rk4.json", 1e-5),
    ("scripts/gen_lam_hullwave_coupled.py", (), "lam_hullwave/problems_coupled.json", 1e-5),
    ("scripts/gen_lam_hullwave_steady.py", (), "lam_hullwave/problems_steady.json", 1e-5),
    ("scripts/gen_lam_hullwave_grad.py", ("--only-0dof",), "lam_hullwave/problems_grad.json", 1e-8),
    ("scripts/gen_lam_hullwave_grad.py", ("--only-2dof",), "lam_hullwave/problems_grad_2dof.json", 1e-8),
    ("scripts/gen_lam_hullwave_grad_foiling.py", (), "lam_hullwave/problems_grad_foiling.json", 1e-8),
    ("scripts/gen_lam_hullwave_grad_td.py", (), "lam_hullwave/problems_grad_td.json", 1e-8),
    ("scripts/gen_lam_hullwave_surface.py", (), "lam_hullwave/problems_surface.json", 1e-5),
    ("scripts/gen_lam_hullwave_vlm.py", (), "lam_hullwave/problems_vlm.json", 1e-10),
    ("scripts/gen_lam_hullwave_vlm_grad.py", (), "lam_hullwave/problems_vlm_grad.json", 1e-10),
]


def compare_json(a, b, tol: float, path: str = "$") -> tuple[str | None, float]:
    if type(a) is bool or type(b) is bool:
        if type(a) is not type(b) or a != b:
            return f"{path}: {a!r} != {b!r}", 0.0
        return None, 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                return f"{path}: {a!r} != {b!r}", 0.0
            return None, 0.0
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return None, 0.0
        diff = abs(fa - fb)
        scale = max(1.0, abs(fa), abs(fb))
        if diff > tol * scale:
            return f"{path}: checked-in {fa!r} vs regenerated {fb!r} (diff={diff:.3e}, tol={tol:.1e})", diff / scale
        return None, diff / scale
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}", 0.0
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            missing = sorted(set(a.keys()) - set(b.keys()))
            extra = sorted(set(b.keys()) - set(a.keys()))
            return f"{path}: key mismatch (missing={missing}, extra={extra})", 0.0
        max_rel = 0.0
        for k in a:
            err, rel = compare_json(a[k], b[k], tol, f"{path}.{k}")
            if err:
                return err, rel
            max_rel = max(max_rel, rel)
        return None, max_rel
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}", 0.0
        max_rel = 0.0
        for i, (x, y) in enumerate(zip(a, b)):
            err, rel = compare_json(x, y, tol, f"{path}[{i}]")
            if err:
                return err, rel
            max_rel = max(max_rel, rel)
        return None, max_rel
    if a != b:
        return f"{path}: {a!r} != {b!r}", 0.0
    return None, 0.0


def stage_scratch_repo(dst: str) -> None:
    shutil.copy2(os.path.join(ROOT, "laminate.toml"), os.path.join(dst, "laminate.toml"))
    for name in ("scripts", "stdlib", "validation"):
        src = os.path.join(ROOT, name)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(dst, name))
    for path in sorted(glob.glob(os.path.join(ROOT, "lam_*"))):
        if os.path.isdir(path):
            shutil.copytree(path, os.path.join(dst, os.path.basename(path)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify deterministic fixture generators reproduce checked-in JSONs.")
    ap.add_argument(
        "--only",
        action="append",
        default=[],
        help="Restrict to specific fixture path(s) (comma-separated or repeated, e.g. stdlib/problems.json).",
    )
    ap.add_argument(
        "--verify-registered",
        default="",
        help="Comma-separated list of fixture paths registered in scripts/BUILD.bazel; exit non-zero on drift.",
    )
    args = ap.parse_args(argv)

    if args.verify_registered:
        expected = sorted(fix_rel for _, _, fix_rel, _ in SAFE_GENERATORS)
        registered = sorted(x.strip() for x in args.verify_registered.split(",") if x.strip())
        if expected != registered:
            missing = sorted(set(expected) - set(registered))
            extra = sorted(set(registered) - set(expected))
            print("FAIL  scripts/BUILD.bazel per-fixture targets out of sync with SAFE_GENERATORS:", file=sys.stderr)
            if missing:
                print(f"  missing in BUILD.bazel: {missing}", file=sys.stderr)
            if extra:
                print(f"  extra in BUILD.bazel:   {extra}", file=sys.stderr)
            return 1
        print(f"PASS  scripts/BUILD.bazel registers all {len(expected)} SAFE_GENERATORS fixtures.")
        return 0

    selected = SAFE_GENERATORS
    if args.only:
        wanted: set[str] = set()
        for item in args.only:
            for part in item.split(","):
                part = part.strip()
                if part:
                    wanted.add(part)
        selected = [g for g in SAFE_GENERATORS if g[2] in wanted or g[0] in wanted]
        matched_keys = {g[2] for g in selected} | {g[0] for g in selected}
        unknown = sorted(wanted - matched_keys)
        if unknown:
            print(f"FAIL  Unknown --only fixture target(s): {unknown}", file=sys.stderr)
            return 2
        if not selected:
            print("FAIL  --only specified no fixture targets.", file=sys.stderr)
            return 2

    env = os.environ.copy()
    try:
        env["LAM_BIN"] = find_lam_bin(ROOT)
    except (FileNotFoundError, RuntimeError):
        # Pure-Python fixture generators do not need the `lam` binary (e.g., Bazel `needs_lam = False`).
        pass

    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="lam_fixture_check_") as scratch:
        stage_scratch_repo(scratch)
        for gen_rel, gen_args, fix_rel, tol in selected:
            orig_path = os.path.join(ROOT, fix_rel)
            regen_path = os.path.join(scratch, fix_rel)
            with open(orig_path, encoding="utf-8") as f:
                orig_data = json.load(f)

            label = " ".join([gen_rel, *gen_args])
            res = subprocess.run(
                [sys.executable, os.path.join(scratch, gen_rel), *gen_args],
                cwd=scratch,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if res.returncode != 0:
                print(f"FAIL  {label} (exit {res.returncode})", file=sys.stderr)
                if res.stderr:
                    print(res.stderr[-1000:], file=sys.stderr)
                failures.append(f"{label} (exit {res.returncode})")
                continue

            with open(regen_path, encoding="utf-8") as f:
                regen_data = json.load(f)

            err, max_rel = compare_json(orig_data, regen_data, tol=tol)
            if err:
                print(f"FAIL  {label} -> {fix_rel}: {err}", file=sys.stderr)
                failures.append(f"{label} -> {fix_rel}: {err}")
            else:
                print(f"PASS  {label:46s} -> {fix_rel:32s} (max_rel={max_rel:.2e}, tol={tol:.0e})")

    if failures:
        print(f"\nFAILED {len(failures)}/{len(selected)} fixture generator checks:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print(f"\nAll {len(selected)} deterministic fixture generator(s) match checked-in fixtures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
