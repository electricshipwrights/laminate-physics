#!/usr/bin/env python3
"""
Bazel build action helper for compiling Laminate kernels and pipelines via `scripts/lam_sim.py`.
Produces relocatable, disk-cacheable output directories (C99 + optional embedded-MSL Metal).
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lam_sim  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Bazel build helper for Laminate kernels & pipelines.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_k = sub.add_parser("kernel", help="Compile a single kernel via lam_sim.compile_kernel")
    p_k.add_argument("--lam", required=True)
    p_k.add_argument("--corpus", required=True)
    p_k.add_argument("--entry", required=True)
    p_k.add_argument("--out", required=True)
    p_k.add_argument("--dims", default="")
    p_k.add_argument("--io-dtype", default="f32", choices=["f32", "f64"])
    p_k.add_argument("--allow-cli-dims", action="store_true")
    p_k.add_argument("--build-sim", action="store_true")
    p_k.add_argument("--build-metal", action="store_true")

    p_p = sub.add_parser("pipeline", help="Compile a multi-stage pipeline via lam_sim.compile_pipeline")
    p_p.add_argument("--lam", required=True)
    p_p.add_argument("--corpus", required=True)
    p_p.add_argument("--schedule", required=True)
    p_p.add_argument("--n-cells", type=int, required=True)
    p_p.add_argument("--out", required=True)
    p_p.add_argument("--build-metal", action="store_true")

    args = ap.parse_args()
    lam_bin = os.path.abspath(args.lam)
    corpus_lay = os.path.abspath(args.corpus)
    out_dir = os.path.abspath(args.out)

    # Clear LAM_PREBUILT_MANIFEST inside build actions so we actually compile.
    os.environ.pop("LAM_PREBUILT_MANIFEST", None)

    if args.cmd == "kernel":
        lam_sim.compile_kernel(
            lam_bin=lam_bin,
            corpus_lay=corpus_lay,
            entry=args.entry,
            out_dir=out_dir,
            dims=args.dims,
            build_sim=args.build_sim,
            io_dtype=args.io_dtype,
            allow_cli_dims=args.allow_cli_dims,
            build_metal=args.build_metal,
        )
        return 0

    if args.cmd == "pipeline":
        lam_sim.compile_pipeline(
            lam_bin=lam_bin,
            corpus_lay=corpus_lay,
            schedule=args.schedule,
            n_cells=args.n_cells,
            out_dir=out_dir,
            build_metal=args.build_metal,
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
