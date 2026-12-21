#!/usr/bin/env python3
"""
Verifies all 16 Laminate v2 physics, geometry & 3D CFD corpora using the `lam` CLI:
  - 15 fixture-verified `.lay` corpora (106 kernels) via `lam check`
  - 1 compile-verified raymarcher corpus (`lam_sdf_brick/sdf_raymarch.lay` + `sdf_raymarch.lam`, 3 kernels)

Also verifies that every `.lay` file with `kernel def` under `stdlib/` and `lam_*/` is
registered, auto-detects `@grad` kernels from source for `--grad`, and compiles Swift 6
Metal bindings for all corpora under `--target-swift`.

Usage:
  python3 scripts/check_all.py                    # Fast VM + shape + raymarcher stats gate
  python3 scripts/check_all.py --backend both     # VM + compiled C99 (-O3 -ffp-contract=off) parity + raymarcher C99 compile
  python3 scripts/check_all.py --backend all      # VM + C99 + live Apple Silicon Metal GPU parity
  python3 scripts/check_all.py --grad             # Auto-detected exhaustive G4 central-FD gradient & VJP parity
  python3 scripts/check_all.py --target-swift     # Compile Swift 6 Metal bindings for all 16 corpora
  python3 scripts/check_all.py --validate         # Also run Python SDF oracle, reference bricks, and M1 C99 validation
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cli import find_lam_bin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Fixture-verified corpora: (subdir, lay_file, problems_file)
# `@grad` kernels are auto-detected from each `.lay` file; `--target-swift` compiles all corpora.
CORPORA: list[tuple[str, str, str]] = [
    ("stdlib", "tests.lay", "problems.json"),
    ("lam_sdf_brick", "sdf_brick_test.lay", "problems.json"),
    # Gradient and Swift checks need laminate >= c68f6de (PR #35, fix/lay-assoc-residual-folds):
    # older `.lay` fold analysis unrolls the foil's Newton loops and overflows the SSA budget.
    ("lam_sdf_foil", "sdf_foil_test.lay", "problems.json"),
    ("lam_hydro", "hydrostatics.lay", "problems.json"),
    ("lam_kochin", "kochin.lay", "problems.json"),
    ("lam_ad", "kochin_ad.lay", "problems.json"),
    ("lam_froude", "froude.lay", "problems.json"),
    ("lam_froude", "froude_stage1.lay", "problems_stage1.json"),
    ("lam_rankine", "rankine.lay", "problems.json"),
    ("lam_wave_ib", "wave_ib.lay", "problems.json"),
    ("lam_urans", "urans.lay", "problems.json"),
    ("lam_les", "les.lay", "problems.json"),
    ("lam_vof", "vof3d.lay", "problems.json"),
    ("lam_interfoam", "interfoam.lay", "problems.json"),
    ("lam_seakeeping", "seakeeping.lay", "problems.json"),
]

# Corpora with `kernel def`s that have no `problems.json` fixtures (verified via `lam stats`,
# per-kernel `lam compile`, and `lam compile -target swift`).
COMPILE_ONLY_CORPORA: list[tuple[str, str]] = [
    ("lam_sdf_brick", "sdf_raymarch.lay"),
]

REFERENCE_BRICKS = (
    "athena_5365",
    "series64_5s",
    "npl4b",
    "wigley_kajitani",
    "wigley_thin_michell",
    "wigley_catamaran",
)

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_KERNEL_DEF_RE = re.compile(r"\bkernel\s+def\s+(\w+)")
_GRAD_KERNEL_DEF_RE = re.compile(r"@grad\b(?:\s+@\w+)*\s+kernel\s+def\s+(\w+)")


def strip_comments(src: str) -> str:
    src = _BLOCK_COMMENT_RE.sub("", src)
    return _LINE_COMMENT_RE.sub("", src)


def corpus_kernels(lay_path: str) -> list[str]:
    with open(lay_path, encoding="utf-8") as f:
        return _KERNEL_DEF_RE.findall(strip_comments(f.read()))


def corpus_grad_kernels(lay_path: str) -> list[str]:
    with open(lay_path, encoding="utf-8") as f:
        return _GRAD_KERNEL_DEF_RE.findall(strip_comments(f.read()))


def find_unregistered_corpora(root: str) -> list[str]:
    registered = {f"{sub}/{lay}" for sub, lay, _ in CORPORA} | {
        f"{sub}/{lay}" for sub, lay in COMPILE_ONLY_CORPORA
    }
    patterns = [
        os.path.join(root, "stdlib", "*.lay"),
        os.path.join(root, "lam_*", "*.lay"),
    ]
    unregistered: list[str] = []
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            if corpus_kernels(path):
                rel = os.path.relpath(path, root).replace(os.sep, "/")
                if rel not in registered:
                    unregistered.append(rel)
    return unregistered


def reference_bricks_present(bricks_dir: str) -> bool:
    for name in REFERENCE_BRICKS:
        for ext in (".json", ".blocks.bin", ".pool.bin", ".coarse.bin"):
            if not os.path.isfile(os.path.join(bricks_dir, f"{name}{ext}")):
                return False
    return True


def run_compile_only_corpus(
    lam_bin: str,
    subdir: str,
    lay_file: str,
    backend: str,
    check_grad: bool,
    target_swift: bool,
) -> list[str]:
    failures: list[str] = []
    corpus_path = os.path.join(ROOT, subdir, lay_file)
    kernels = corpus_kernels(corpus_path)
    grad_kernels = corpus_grad_kernels(corpus_path)

    print(f"=== {subdir}/{lay_file} (compile-only: {len(kernels)} kernel(s)) ===")
    if not kernels:
        failures.append(f"{subdir}/{lay_file} (no kernels found)")
        return failures

    # Always run `lam stats` to parse, resolve companion `.lam`/stdlib imports, typecheck, and lower stages.
    st = subprocess.run(
        [lam_bin, "stats", "-corpus", corpus_path],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if st.returncode != 0:
        if st.stdout:
            print(st.stdout)
        if st.stderr:
            print(st.stderr, file=sys.stderr)
        failures.append(f"{subdir}/{lay_file} (stats exit {st.returncode})")
    else:
        for ln in st.stdout.splitlines():
            if ln.startswith("=== Helper Methods"):
                break
            if ln.strip():
                print(ln)

    if check_grad and grad_kernels:
        failures.append(
            f"{subdir}/{lay_file} (has @grad kernels {grad_kernels} but no problems.json fixture)"
        )

    # When a compiled backend is requested, compile every kernel through C99 (and Metal on macOS).
    if backend != "vm":
        for kernel in kernels:
            with tempfile.TemporaryDirectory(prefix=f"lam_compile_{subdir}_{kernel}_") as out_dir:
                cp = subprocess.run(
                    [lam_bin, "compile", "-corpus", corpus_path, "-entry", kernel, "-out", out_dir],
                    cwd=ROOT,
                )
                if cp.returncode != 0:
                    failures.append(f"{subdir}/{lay_file}:{kernel} (compile exit {cp.returncode})")

    if target_swift:
        with tempfile.TemporaryDirectory(prefix=f"lam_swift_{subdir}_") as out_dir:
            sw = subprocess.run(
                [lam_bin, "compile", "-target", "swift", corpus_path, "-out", out_dir],
                cwd=ROOT,
            )
            if sw.returncode != 0:
                failures.append(f"{subdir}/{lay_file} (swift exit {sw.returncode})")

    return failures


def run_validation_scripts(lam_bin: str) -> list[str]:
    failures: list[str] = []
    env = os.environ.copy()
    env["LAM_BIN"] = lam_bin

    print("=== validation: scripts/check_sdf_foil_py.py ===")
    r_foil = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_sdf_foil_py.py")], cwd=ROOT, env=env)
    if r_foil.returncode != 0:
        failures.append(f"scripts/check_sdf_foil_py.py (exit {r_foil.returncode})")
    print()

    bricks_dir = os.path.join(ROOT, "validation", "bricks")
    if reference_bricks_present(bricks_dir):
        print("=== validation: scripts/bake_reference_bricks.py --check-only ===")
        r_bricks = subprocess.run(
            [sys.executable, os.path.join(ROOT, "scripts", "bake_reference_bricks.py"), "--check-only"],
            cwd=ROOT,
            env=env,
        )
        if r_bricks.returncode != 0:
            failures.append(f"scripts/bake_reference_bricks.py --check-only (exit {r_bricks.returncode})")
    else:
        print("=== validation: scripts/bake_reference_bricks.py --spacing-scale 2 (clean checkout) ===")
        with tempfile.TemporaryDirectory(prefix="lam_ref_bricks_") as tmp_bricks:
            r_bricks = subprocess.run(
                [
                    sys.executable,
                    os.path.join(ROOT, "scripts", "bake_reference_bricks.py"),
                    "--spacing-scale",
                    "2",
                    "--out",
                    tmp_bricks,
                ],
                cwd=ROOT,
                env=env,
            )
            if r_bricks.returncode != 0:
                failures.append(f"scripts/bake_reference_bricks.py (exit {r_bricks.returncode})")
    print()

    print("=== validation: scripts/run_validation.py --backend c ===")
    r_val = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "run_validation.py"), "--backend", "c"],
        cwd=ROOT,
        env=env,
    )
    if r_val.returncode != 0:
        failures.append(f"scripts/run_validation.py --backend c (exit {r_val.returncode})")
    print()

    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify all Laminate v2 physics & geometry corpora.")
    ap.add_argument(
        "--backend",
        default="vm",
        choices=["vm", "c", "c-emu", "metal", "both", "all"],
        help="Execution backend passed to `lam check -backend` (default: vm)",
    )
    ap.add_argument(
        "--grad",
        action="store_true",
        help="Also run exhaustive G4 central-FD `-grad` checks on all corpora containing `@grad` kernels",
    )
    ap.add_argument(
        "--target-swift",
        action="store_true",
        help="Also compile Swift 6 Metal bindings (`lam compile -target swift`) for all corpora",
    )
    ap.add_argument(
        "--validate",
        "--full",
        dest="validate",
        action="store_true",
        help="Also run check_sdf_foil_py.py, bake_reference_bricks.py, and run_validation.py --backend c",
    )
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    total_corpora = len(CORPORA) + len(COMPILE_ONLY_CORPORA)
    print(f"Using lam CLI: {lam_bin} (backend={args.backend}, corpora={total_corpora})\n")

    failures: list[str] = []

    unregistered = find_unregistered_corpora(ROOT)
    if unregistered:
        for rel in unregistered:
            msg = f"{rel} (contains kernel def(s) but is not registered in scripts/check_all.py)"
            print(f"ERROR: {msg}", file=sys.stderr)
            failures.append(msg)
        print()

    for subdir, lay_file, prob_file in CORPORA:
        corpus_path = os.path.join(ROOT, subdir, lay_file)
        probs_path = os.path.join(ROOT, subdir, prob_file)
        grad_kernels = corpus_grad_kernels(corpus_path)
        print(f"=== {subdir}/{lay_file} ===")
        cmd = [lam_bin, "check", "-all", "-backend", args.backend, "-corpus", corpus_path, "-problems", probs_path]
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            failures.append(f"{subdir}/{lay_file} (check exit {res.returncode})")

        if args.grad and grad_kernels:
            grad_backend = "c" if args.backend in ("c", "both", "all") else args.backend
            print(f"--- @grad ({len(grad_kernels)} kernel(s): {', '.join(grad_kernels)}) ---")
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

        if args.target_swift:
            with tempfile.TemporaryDirectory(prefix=f"lam_swift_{subdir}_") as out_dir:
                sw = subprocess.run(
                    [lam_bin, "compile", "-target", "swift", corpus_path, "-out", out_dir],
                    cwd=ROOT,
                )
                if sw.returncode != 0:
                    failures.append(f"{subdir}/{lay_file} (swift exit {sw.returncode})")
        print()

    for subdir, lay_file in COMPILE_ONLY_CORPORA:
        failures.extend(
            run_compile_only_corpus(
                lam_bin,
                subdir,
                lay_file,
                backend=args.backend,
                check_grad=args.grad,
                target_swift=args.target_swift,
            )
        )
        print()

    if args.validate:
        failures.extend(run_validation_scripts(lam_bin))

    if failures:
        print(f"FAILED {len(failures)} check(s) across {total_corpora} corpora ({args.backend}):")
        for f in failures:
            print(f"  - {f}")
        return 1

    extra = " + validation" if args.validate else ""
    print(f"All {total_corpora} Laminate v2 corpora passed ({args.backend}{extra}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
