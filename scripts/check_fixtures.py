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
  python3 scripts/check_fixtures.py
"""
from __future__ import annotations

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

# (generator_script_rel, fixture_json_rel, float_tol)
# Generators omitted until PR #42 makes them non-destructive:
#   - scripts/gen_lam_ad.py (currently drops kochinCoeffsRw / kochinCoeffsRwF32)
#   - scripts/gen_lam_hydro.py (currently drops m2_hull_equilibrium)
#   - scripts/gen_lam_seakeeping.py + gen_two_level_vof_seakeeping_fixtures.py
#   - scripts/gen_lam_vof.py + gen_two_level_vof_seakeeping_fixtures.py
# Omitted due to external toolchain requirement:
#   - scripts/gen_sdf_brick_fixtures.mjs (requires Node.js + sibling ../network-surface)
SAFE_GENERATORS: list[tuple[str, str, float]] = [
    ("scripts/gen_stdlib_problems.py", "stdlib/problems.json", 1e-12),
    ("scripts/gen_lam_kochin.py", "lam_kochin/problems.json", 1e-12),
    # Finite-difference reference generators amplify 1-ULP cross-platform libm differences
    # (macOS arm64 vs Linux x86_64) by ~1 / (2 * eps_fd):
    #   - gen_froude_problems.py (eps=1e-6 -> ~1e-10)
    #   - gen_froude_stage1_problems.py (central-FD Dual2 -> ~3e-11)
    #   - gen_lam_rankine.py (quad_sd_dx_fd h=1e-7 -> ~1e-9)
    ("scripts/gen_froude_problems.py", "lam_froude/problems.json", 1e-9),
    ("scripts/gen_froude_stage1_problems.py", "lam_froude/problems_stage1.json", 1e-9),
    ("scripts/gen_lam_rankine.py", "lam_rankine/problems.json", 1e-8),
    ("scripts/gen_lam_wave_ib.py", "lam_wave_ib/problems.json", 1e-12),
    ("scripts/gen_lam_urans.py", "lam_urans/problems.json", 1e-12),
    ("scripts/gen_lam_les.py", "lam_les/problems.json", 1e-12),
    ("scripts/gen_lam_interfoam.py", "lam_interfoam/problems.json", 1e-12),
    ("scripts/gen_sdf_foil_fixtures.py", "lam_sdf_foil/problems.json", 1e-12),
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


def main() -> int:
    lam_bin = find_lam_bin(ROOT)
    env = os.environ.copy()
    env["LAM_BIN"] = lam_bin

    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="lam_fixture_check_") as scratch:
        stage_scratch_repo(scratch)
        for gen_rel, fix_rel, tol in SAFE_GENERATORS:
            orig_path = os.path.join(ROOT, fix_rel)
            regen_path = os.path.join(scratch, fix_rel)
            with open(orig_path, encoding="utf-8") as f:
                orig_data = json.load(f)

            res = subprocess.run(
                [sys.executable, os.path.join(scratch, gen_rel)],
                cwd=scratch,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if res.returncode != 0:
                print(f"FAIL  {gen_rel} (exit {res.returncode})", file=sys.stderr)
                if res.stderr:
                    print(res.stderr[-1000:], file=sys.stderr)
                failures.append(f"{gen_rel} (exit {res.returncode})")
                continue

            with open(regen_path, encoding="utf-8") as f:
                regen_data = json.load(f)

            err, max_rel = compare_json(orig_data, regen_data, tol=tol)
            if err:
                print(f"FAIL  {gen_rel} -> {fix_rel}: {err}", file=sys.stderr)
                failures.append(f"{gen_rel} -> {fix_rel}: {err}")
            else:
                print(f"PASS  {gen_rel:40s} -> {fix_rel:32s} (max_rel={max_rel:.2e}, tol={tol:.0e})")

    if failures:
        print(f"\nFAILED {len(failures)}/{len(SAFE_GENERATORS)} fixture generator checks:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print(f"\nAll {len(SAFE_GENERATORS)} deterministic fixture generators match checked-in fixtures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
