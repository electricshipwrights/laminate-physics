#!/usr/bin/env python3
"""
Verifies `lam_froude/froude.{lam,lay}` on Laminate v2 and compiles Swift 6 + Metal
bindings (`FroudeKernels.swift` + `froude.metal` with SHA-256 provenance headers, G1/C8).

Replaces Laminate v1's MDL-compressed checked-in AD soup (`ad_ply_*` / `~10..~N`)
and retires `scripts/gen_chine_froude_shaders.py`.
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cache import user_work_dir
from lam_cli import find_lam_bin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LF_DIR = os.path.join(ROOT, "lam_froude")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify lam_froude and compile Swift 6 Metal bindings.")
    ap.add_argument("--backend", default="both", choices=["vm", "c", "c-emu", "metal", "both", "all"])
    ap.add_argument(
        "--out",
        default=None,
        help="Output directory for FroudeKernels.swift + froude.metal (default: per-user private work dir)",
    )
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    lay_path = os.path.join(LF_DIR, "froude.lay")
    probs_path = os.path.join(LF_DIR, "problems.json")

    res = subprocess.run(
        [lam_bin, "check", "-all", "-backend", args.backend, "-corpus", lay_path, "-problems", probs_path],
        cwd=ROOT,
    )
    if res.returncode != 0:
        return res.returncode

    if not args.skip_compile:
        out_dir = args.out if args.out is not None else user_work_dir("lam_froude_swift")
        sw = subprocess.run(
            [lam_bin, "compile", "-target", "swift", lay_path, "-out", out_dir],
            cwd=ROOT,
        )
        if sw.returncode != 0:
            return sw.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
