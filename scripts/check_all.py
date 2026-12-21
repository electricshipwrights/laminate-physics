#!/usr/bin/env python3
"""
Verifies all ten Laminate v2 physics & 3D CFD simulation corpora using the `lam` CLI.

Usage:
  python3 scripts/check_all.py                    # Fast VM + shape + Metal syntax gate
  python3 scripts/check_all.py --backend both     # VM + compiled C99 (-O3 -ffp-contract=off) IEEE parity
  python3 scripts/check_all.py --backend all      # VM + C99 + live Apple Silicon Metal GPU parity
  python3 scripts/check_all.py --grad             # Exhaustive G4 central-FD gradient & VJP parity
  python3 scripts/check_all.py --target-swift     # Compile Swift 6 Metal bindings for hydro corpora
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cli import find_lam_bin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CORPORA = [
    ("stdlib", "tests.lay", "problems.json", True, False),
    ("lam_sdf_brick", "sdf_brick_test.lay", "problems.json", True, True),
    # Gradient and Swift checks need laminate PR #35 (fix/lay-assoc-residual-folds): older `.lay` fold analysis
    # unrolls the foil's Newton loops and overflows the SSA budget.
    ("lam_sdf_foil", "sdf_foil_test.lay", "problems.json", True, True),
    ("lam_hydro", "hydrostatics.lay", "problems.json", True, True),
    ("lam_kochin", "kochin.lay", "problems.json", True, True),
    ("lam_ad", "kochin_ad.lay", "problems.json", True, True),
    ("lam_froude", "froude.lay", "problems.json", True, True),
    ("lam_froude", "froude_stage1.lay", "problems_stage1.json", False, True),
    ("lam_rankine", "rankine.lay", "problems.json", True, True),
    ("lam_wave_ib", "wave_ib.lay", "problems.json", True, True),
    ("lam_urans", "urans.lay", "problems.json", False, False),
    ("lam_les", "les.lay", "problems.json", False, False),
    ("lam_vof", "vof3d.lay", "problems.json", True, True),
    ("lam_interfoam", "interfoam.lay", "problems.json", False, False),
    ("lam_seakeeping", "seakeeping.lay", "problems.json", True, True),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify all Laminate v2 physics corpora.")
    ap.add_argument(
        "--backend",
        default="vm",
        choices=["vm", "c", "c-emu", "metal", "both", "all"],
        help="Execution backend passed to `lam check -backend` (default: vm)",
    )
    ap.add_argument(
        "--grad",
        action="store_true",
        help="Also run exhaustive G4 central-FD `-grad` checks on `@grad`-annotated corpora",
    )
    ap.add_argument(
        "--target-swift",
        action="store_true",
        help="Also compile Swift 6 Metal bindings (`lam compile -target swift`) for hydro corpora",
    )
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin} (backend={args.backend})\n")

    failures = []
    for subdir, lay_file, prob_file, has_grad, has_swift in CORPORA:
        corpus_path = os.path.join(ROOT, subdir, lay_file)
        probs_path = os.path.join(ROOT, subdir, prob_file)
        print(f"=== {subdir}/{lay_file} ===")
        cmd = [lam_bin, "check", "-all", "-backend", args.backend, "-corpus", corpus_path, "-problems", probs_path]
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            failures.append(f"{subdir}/{lay_file} (check exit {res.returncode})")

        if args.grad and has_grad:
            grad_backend = "c" if args.backend in ("c", "both", "all") else args.backend
            grad_cmd = [
                lam_bin,
                "check",
                "-all",
                "-grad",
                "-backend",
                grad_backend,
                "-corpus",
                corpus_path,
                "-problems",
                probs_path,
            ]
            gres = subprocess.run(grad_cmd, cwd=ROOT)
            if gres.returncode != 0:
                failures.append(f"{subdir}/{lay_file} (grad exit {gres.returncode})")

        if args.target_swift and has_swift:
            with tempfile.TemporaryDirectory(prefix=f"lam_swift_{subdir}_") as out_dir:
                sw = subprocess.run(
                    [lam_bin, "compile", "-target", "swift", corpus_path, "-out", out_dir],
                    cwd=ROOT,
                )
                if sw.returncode != 0:
                    failures.append(f"{subdir}/{lay_file} (swift exit {sw.returncode})")
        print()

    if failures:
        print(f"FAILED {len(failures)} check(s) across {len(CORPORA)} corpora ({args.backend}):")
        for f in failures:
            print(f"  - {f}")
        return 1

    print(f"All {len(CORPORA)} Laminate v2 physics corpora passed ({args.backend}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
