#!/usr/bin/env python3
"""
Verifies all 23 Laminate v2 physics, geometry & 3D CFD corpora using the `lam` CLI:
  - 22 fixture-verified `.lay` corpora (182 kernels) via `lam check`
  - 1 compile-verified raymarcher corpus (`lam_sdf_brick/sdf_raymarch.lay` + `sdf_raymarch.lam`, 3 kernels)

Also verifies that every `.lay` file with `kernel def` under `stdlib/` and `lam_*/` is
registered, auto-detects `@grad` kernels from source for `--grad` / `--grad-only`, fails
if any `@grad`-annotated kernel is skipped or missing from `lam check -grad` passed output,
and compiles Swift 6 Metal bindings for all 22 corpora under `--target-swift` / `--swift-only`.

Usage:
  python3 scripts/check_all.py                          # Fast VM + shape + raymarcher stats gate
  python3 scripts/check_all.py --backend both           # VM + compiled C99 (-O3 -ffp-contract=off) parity + raymarcher C99 compile
  python3 scripts/check_all.py --backend all            # VM + C99 + live Apple Silicon Metal GPU parity
  python3 scripts/check_all.py --grad                   # Primal + auto-detected exhaustive G4 central-FD gradient & VJP parity
  python3 scripts/check_all.py --backend c --grad-only  # Exhaustive G4 central-FD gradient & VJP parity only
  python3 scripts/check_all.py --swift-only             # Compile Swift 6 Metal bindings for all 20 corpora only
  python3 scripts/check_all.py --only lam_rankine       # Restrict to one or more corpora (subdir or subdir/file.lay)
  python3 scripts/check_all.py --validate               # Also run Python SDF oracle, reference bricks, M1/G7/M2 & focused physics tests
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
# `@grad` kernels are auto-detected from each `.lay` file; `--target-swift` / `--swift-only` compiles all corpora.
CORPORA: list[tuple[str, str, str]] = [
    ("stdlib", "tests.lay", "problems.json"),
    ("lam_sdf_brick", "sdf_brick_test.lay", "problems.json"),
    ("lam_sdf_brick", "sdf_mesh_bake.lay", "problems_mesh_bake.json"),
    # Gradient and Swift checks need laminate >= c68f6de (PR #35, fix/lay-assoc-residual-folds):
    # older `.lay` fold analysis unrolls the foil's Newton loops and overflows the SSA budget.
    ("lam_sdf_foil", "sdf_foil_test.lay", "problems.json"),
    ("lam_hydro", "hydrostatics.lay", "problems.json"),
    ("lam_hydro", "hull_cad.lay", "problems_hull_cad.json"),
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
    ("lam_seakeeping", "seakeeping_fsi_grad.lay", "problems_fsi_grad.json"),
    ("lam_seakeeping", "seakeeping_strip.lay", "problems_strip.json"),
    ("lam_hullwave", "hullwave.lay", "problems.json"),
    ("lam_hullwave", "hullwave_rk4.lay", "problems_rk4.json"),
    ("lam_hullwave", "hullwave_coupled.lay", "problems_coupled.json"),
    ("lam_hullwave", "hullwave_steady.lay", "problems_steady.json"),
    ("lam_hullwave", "hullwave_grad.lay", "problems_grad.json"),
    ("lam_hullwave", "hullwave_grad_2dof.lay", "problems_grad_2dof.json"),
    ("lam_hullwave", "hullwave_grad_foiling.lay", "problems_grad_foiling.json"),
    ("lam_hullwave", "hullwave_surface.lay", "problems_surface.json"),
    ("lam_hullwave", "hullwave_vlm.lay", "problems_vlm.json"),
    ("lam_hullwave", "prop_vlm_grad.lay", "problems_prop_grad.json"),
    ("lam_hullwave", "prop_cad.lay", "problems_prop_cad.json"),
    ("lam_hullwave", "self_propulsion.lay", "problems_self_propulsion.json"),
    ("lam_hullwave", "hullwave_vlm_grad.lay", "problems_vlm_grad.json"),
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
_GRAD_PASS_RE = re.compile(r"^\s+PASS\s+(\w+)\s+->\s+")
_GRAD_SKIP_RE = re.compile(r"^\s+SKIP\s+(\w+)\s+\((.+)\)\s*$")


def strip_comments(src: str) -> str:
    src = _BLOCK_COMMENT_RE.sub("", src)
    return _LINE_COMMENT_RE.sub("", src)


def corpus_kernels(lay_path: str) -> list[str]:
    with open(lay_path, encoding="utf-8") as f:
        return _KERNEL_DEF_RE.findall(strip_comments(f.read()))


def corpus_grad_kernels(lay_path: str) -> list[str]:
    with open(lay_path, encoding="utf-8") as f:
        return _GRAD_KERNEL_DEF_RE.findall(strip_comments(f.read()))


def parse_grad_check_output(output: str) -> tuple[bool, set[str], dict[str, str]]:
    """Parses the `=== Exhaustive Gradient & VJP Parity Check` section from `lam check -grad`."""
    saw_section = False
    in_section = False
    passed: set[str] = set()
    skipped: dict[str, str] = {}
    for line in output.splitlines():
        if line.startswith("=== Exhaustive Gradient & VJP Parity Check"):
            saw_section = True
            in_section = True
            continue
        if not in_section:
            continue
        if line.startswith("Grad Summary:"):
            in_section = False
            continue
        mp = _GRAD_PASS_RE.match(line)
        if mp:
            passed.add(mp.group(1))
            continue
        ms = _GRAD_SKIP_RE.match(line)
        if ms:
            skipped[ms.group(1)] = ms.group(2)
    return saw_section, passed, skipped


def run_streaming(cmd: list[str], cwd: str) -> tuple[int, str]:
    """Runs a command, streaming combined stdout+stderr live while capturing it for inspection."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    chunks: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        chunks.append(line)
    rc = proc.wait()
    return rc, "".join(chunks)


def run_grad_check(
    lam_bin: str,
    subdir: str,
    lay_file: str,
    corpus_path: str,
    probs_path: str,
    grad_backend: str,
    grad_kernels: list[str],
) -> list[str]:
    failures: list[str] = []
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
    rc, output = run_streaming(grad_cmd, cwd=ROOT)
    if rc != 0:
        failures.append(f"{subdir}/{lay_file} (grad exit {rc})")
        return failures

    saw_section, passed, skipped = parse_grad_check_output(output)
    if not saw_section:
        failures.append(
            f"{subdir}/{lay_file} (lam check -grad exited 0 without running Exhaustive Gradient section)"
        )
        return failures

    missing = [k for k in grad_kernels if k not in passed]
    if missing:
        details = []
        for k in missing:
            reason = skipped.get(k, "not reported by lam check -grad")
            details.append(f"{k} ({reason})")
        msg = f"{subdir}/{lay_file} (@grad kernel(s) skipped/unverified: {', '.join(details)})"
        print(f"ERROR: {msg}", file=sys.stderr)
        failures.append(msg)
    else:
        print(f"Verified all {len(grad_kernels)}/{len(grad_kernels)} @grad kernel(s) passed.")
    return failures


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


def filter_corpora(
    only_arg: str,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str]], list[str]]:
    if not only_arg.strip():
        return list(CORPORA), list(COMPILE_ONLY_CORPORA), []
    tokens = [t.strip().strip("/") for t in only_arg.split(",") if t.strip()]
    matched_tokens: set[str] = set()

    def matches(subdir: str, lay_file: str) -> bool:
        rel = f"{subdir}/{lay_file}"
        hit = False
        for tok in tokens:
            if tok == rel or tok == subdir:
                matched_tokens.add(tok)
                hit = True
        return hit

    sel_fixture = [c for c in CORPORA if matches(c[0], c[1])]
    sel_compile = [c for c in COMPILE_ONLY_CORPORA if matches(c[0], c[1])]
    unknown = [tok for tok in tokens if tok not in matched_tokens]
    return sel_fixture, sel_compile, unknown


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
    run_primal: bool,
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

    if run_primal:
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

    if check_grad and grad_kernels:
        failures.append(
            f"{subdir}/{lay_file} (has @grad kernels {grad_kernels} but no problems.json fixture)"
        )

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

    print("=== validation: scripts/check_sdf_foil_py.py --check-laminate ===")
    r_foil = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "check_sdf_foil_py.py"), "--check-laminate"],
        cwd=ROOT,
        env=env,
    )
    if r_foil.returncode != 0:
        failures.append(f"scripts/check_sdf_foil_py.py --check-laminate (exit {r_foil.returncode})")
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

    print("=== validation: scripts/verify_stage1_g7.py --backend c ===")
    r_g7 = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", "verify_stage1_g7.py"), "--backend", "c"],
        cwd=ROOT,
        env=env,
    )
    if r_g7.returncode != 0:
        failures.append(f"scripts/verify_stage1_g7.py --backend c (exit {r_g7.returncode})")
    print()

    test_scripts = sorted(
        os.path.relpath(p, ROOT).replace(os.sep, "/")
        for p in glob.glob(os.path.join(ROOT, "scripts", "test_*.py"))
    )
    if not test_scripts:
        failures.append("scripts/test_*.py (no focused test scripts discovered)")
    focused_checks: list[tuple[str, list[str]]] = [
        *[(s, []) for s in test_scripts],
        ("scripts/gen_lam_urans.py", ["--verify-only"]),
        ("scripts/validate_rankine_m2.py", ["--mode", "regression"]),
    ]
    for script_rel, script_args in focused_checks:
        label = " ".join([script_rel, *script_args])
        print(f"=== validation: {label} ===")
        r_chk = subprocess.run(
            [sys.executable, os.path.join(ROOT, script_rel), *script_args],
            cwd=ROOT,
            env=env,
        )
        if r_chk.returncode != 0:
            failures.append(f"{label} (exit {r_chk.returncode})")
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
        "--grad-only",
        action="store_true",
        help="Run only the exhaustive G4 `-grad` checks (skipping the separate primal pass)",
    )
    ap.add_argument(
        "--target-swift",
        action="store_true",
        help="Also compile Swift 6 Metal bindings (`lam compile -target swift`) for all corpora",
    )
    ap.add_argument(
        "--swift-only",
        action="store_true",
        help="Run only `lam compile -target swift` across selected corpora",
    )
    ap.add_argument(
        "--only",
        default="",
        help="Comma-separated list of corpora to run (by `subdir` or `subdir/file.lay`)",
    )
    ap.add_argument(
        "--list-grad-corpora",
        action="store_true",
        help="Print one `subdir/file.lay` per line for every corpus containing `@grad` kernels and exit",
    )
    ap.add_argument(
        "--validate",
        "--full",
        dest="validate",
        action="store_true",
        help="Also run check_sdf_foil_py.py, bake_reference_bricks.py, run_validation.py, verify_stage1_g7.py, and focused physics/M2 regression tests",
    )
    args = ap.parse_args()

    if args.list_grad_corpora:
        for subdir, lay_file, _ in CORPORA:
            if corpus_grad_kernels(os.path.join(ROOT, subdir, lay_file)):
                print(f"{subdir}/{lay_file}")
        for subdir, lay_file in COMPILE_ONLY_CORPORA:
            if corpus_grad_kernels(os.path.join(ROOT, subdir, lay_file)):
                print(f"{subdir}/{lay_file}")
        return 0

    if args.grad_only and args.swift_only:
        print("ERROR: --grad-only and --swift-only are mutually exclusive", file=sys.stderr)
        return 2

    sel_fixture, sel_compile, unknown = filter_corpora(args.only)
    if unknown:
        valid = [f"{s}/{l}" for s, l, _ in CORPORA] + [f"{s}/{l}" for s, l in COMPILE_ONLY_CORPORA]
        print(f"ERROR: unknown corpus selector(s) in --only: {', '.join(unknown)}", file=sys.stderr)
        print(f"Valid corpora: {', '.join(valid)}", file=sys.stderr)
        return 2

    run_primal = not args.grad_only and not args.swift_only
    run_grad = args.grad or args.grad_only
    run_swift = args.target_swift or args.swift_only

    lam_bin = find_lam_bin(ROOT)
    total_corpora = len(sel_fixture) + len(sel_compile)
    mode_bits = []
    if run_primal:
        mode_bits.append(f"backend={args.backend}")
    if run_grad:
        grad_backend = "c" if args.backend in ("c", "both", "all") else args.backend
        mode_bits.append(f"grad={grad_backend}")
    if run_swift:
        mode_bits.append("swift")
    print(f"Using lam CLI: {lam_bin} ({', '.join(mode_bits)}, corpora={total_corpora})\n")

    failures: list[str] = []

    unregistered = find_unregistered_corpora(ROOT)
    if unregistered:
        for rel in unregistered:
            msg = f"{rel} (contains kernel def(s) but is not registered in scripts/check_all.py)"
            print(f"ERROR: {msg}", file=sys.stderr)
            failures.append(msg)
        print()

    grad_corpora_run = 0
    for subdir, lay_file, prob_file in sel_fixture:
        corpus_path = os.path.join(ROOT, subdir, lay_file)
        probs_path = os.path.join(ROOT, subdir, prob_file)
        grad_kernels = corpus_grad_kernels(corpus_path)

        if args.grad_only and not grad_kernels:
            if args.only:
                msg = f"{subdir}/{lay_file} (selected with --grad-only, but contains no @grad kernels)"
                print(f"ERROR: {msg}", file=sys.stderr)
                failures.append(msg)
            continue

        print(f"=== {subdir}/{lay_file} ===")
        if run_primal:
            cmd = [lam_bin, "check", "-all", "-backend", args.backend, "-corpus", corpus_path, "-problems", probs_path]
            res = subprocess.run(cmd, cwd=ROOT)
            if res.returncode != 0:
                failures.append(f"{subdir}/{lay_file} (check exit {res.returncode})")

        if run_grad and grad_kernels:
            grad_corpora_run += 1
            grad_backend = "c" if args.backend in ("c", "both", "all") else args.backend
            failures.extend(
                run_grad_check(lam_bin, subdir, lay_file, corpus_path, probs_path, grad_backend, grad_kernels)
            )

        if run_swift:
            with tempfile.TemporaryDirectory(prefix=f"lam_swift_{subdir}_") as out_dir:
                sw = subprocess.run(
                    [lam_bin, "compile", "-target", "swift", corpus_path, "-out", out_dir],
                    cwd=ROOT,
                )
                if sw.returncode != 0:
                    failures.append(f"{subdir}/{lay_file} (swift exit {sw.returncode})")
        print()

    for subdir, lay_file in sel_compile:
        if args.grad_only:
            grad_kernels = corpus_grad_kernels(os.path.join(ROOT, subdir, lay_file))
            if grad_kernels:
                failures.append(
                    f"{subdir}/{lay_file} (has @grad kernels {grad_kernels} but no problems.json fixture)"
                )
            elif args.only:
                failures.append(f"{subdir}/{lay_file} (selected with --grad-only, but contains no @grad kernels)")
            continue
        failures.extend(
            run_compile_only_corpus(
                lam_bin,
                subdir,
                lay_file,
                backend=args.backend,
                run_primal=run_primal,
                check_grad=run_grad,
                target_swift=run_swift,
            )
        )
        print()

    if args.grad_only and grad_corpora_run == 0 and not failures:
        failures.append("no @grad corpora matched selection")

    if args.validate:
        failures.extend(run_validation_scripts(lam_bin))

    if failures:
        print(f"FAILED {len(failures)} check(s) across {total_corpora} corpus/corpora ({', '.join(mode_bits)}):")
        for f in failures:
            print(f"  - {f}")
        return 1

    extra = " + validation" if args.validate else ""
    print(f"All {total_corpora} Laminate v2 corpus/corpora passed ({', '.join(mode_bits)}{extra}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
