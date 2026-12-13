#!/usr/bin/env python3
"""
Verifies all nine Laminate physics & 3D CFD simulation corpora using the `lam` CLI.

Usage:
  python3 scripts/check_all.py                    # Fast VM + shape + Metal syntax gate
  python3 scripts/check_all.py --backend both     # VM + compiled C99 (-O3) IEEE parity
  python3 scripts/check_all.py --backend all      # VM + C99 + live Apple Metal GPU parity
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cli import find_lam_bin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CORPORA = [
    ("stdlib", "tests.lam", "problems.json"),
    ("lam_hydro", "hydrostatics.lam", "problems.json"),
    ("lam_kochin", "kochin.lam", "problems.json"),
    ("lam_ad", "kochin_ad.lam", "problems.json"),
    ("lam_urans", "urans.lam", "problems.json"),
    ("lam_les", "les.lam", "problems.json"),
    ("lam_vof", "vof3d.lam", "problems.json"),
    ("lam_interfoam", "interfoam.lam", "problems.json"),
    ("lam_froude", "froude.lam", "problems.json"),
    ("lam_seakeeping", "seakeeping.lam", "problems.json"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify all Laminate physics corpora.")
    ap.add_argument(
        "--backend",
        default="vm",
        choices=["vm", "c", "metal", "both", "all"],
        help="Execution backend passed to `lam check -backend` (default: vm)",
    )
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin} (backend={args.backend})\n")

    for subdir, lam_file, prob_file in CORPORA:
        corpus_path = os.path.join(ROOT, subdir, lam_file)
        probs_path = os.path.join(ROOT, subdir, prob_file)
        print(f"=== {subdir}/{lam_file} ===")
        res = subprocess.run(
            [lam_bin, "check", "-all", "-backend", args.backend, "-corpus", corpus_path, "-problems", probs_path],
            cwd=ROOT,
        )
        if res.returncode != 0:
            return res.returncode
        print()

    print(f"All {len(CORPORA)} physics corpora passed ({args.backend}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
