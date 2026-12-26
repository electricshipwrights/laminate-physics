#!/usr/bin/env python3
"""
Bazel test runner for Laminate corpora:
  - check:        `lam check -all -backend <backend> -corpus <lay> -problems <json>`
  - grad:         `lam check -all -grad -backend <backend>` + verifies all `@grad` kernels passed
  - compile_only: `lam stats` + per-kernel `lam compile` (for compiled backends)
  - swift_verify: verifies a prebuilt `lam_swift_compile` directory emitted `.swift` outputs
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_KERNEL_DEF_RE = re.compile(r"\bkernel\s+def\s+(\w+)")
_GRAD_KERNEL_DEF_RE = re.compile(r"@grad\b(?:\s*\([^)]*\))?(?:\s+@\w+(?:\s*\([^)]*\))?)*\s+kernel\s+def\s+(\w+)")
_GRAD_PASS_RE = re.compile(r"^\s+PASS\s+(\w+)\s+->\s+")
_GRAD_SKIP_RE = re.compile(r"^\s+SKIP\s+(\w+)\s+\((.+)\)\s*$")

# Temporarily exempt until in-flight PR #158 (cutcell / interfoam / seakeeping) lands and migrates.
_STRICT_PERF_EXEMPT_CORPORA = frozenset({
    "stdlib/tests.lay",
    "lam_interfoam/interfoam.lay",
    "lam_seakeeping/seakeeping.lay",
})


def _is_strict_perf_corpus(corpus_path: str) -> bool:
    norm = os.path.normpath(corpus_path).replace("\\", "/")
    return not any(norm == ex or norm.endswith("/" + ex) for ex in _STRICT_PERF_EXEMPT_CORPORA)


def _strip_comments(src: str) -> str:
    return _LINE_COMMENT_RE.sub("", _BLOCK_COMMENT_RE.sub("", src))


def _corpus_kernels(lay_path: str) -> list[str]:
    with open(lay_path, encoding="utf-8") as f:
        return _KERNEL_DEF_RE.findall(_strip_comments(f.read()))


def _corpus_grad_kernels(lay_path: str) -> list[str]:
    with open(lay_path, encoding="utf-8") as f:
        return _GRAD_KERNEL_DEF_RE.findall(_strip_comments(f.read()))


def _parse_grad_output(output: str) -> tuple[bool, set[str], dict[str, str]]:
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


def _run_streaming(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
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
    return proc.wait(), "".join(chunks)


def main() -> int:
    ap = argparse.ArgumentParser(description="Bazel test runner for Laminate corpora.")
    ap.add_argument(
        "--no-strict-perf",
        action="store_true",
        default=False,
        help="Disable default -strict-perf static performance warning enforcement.",
    )
    sub = ap.add_subparsers(dest="mode", required=True)

    p_chk = sub.add_parser("check")
    p_chk.add_argument("--lam", required=True)
    p_chk.add_argument("--corpus", required=True)
    p_chk.add_argument("--problems", required=True)
    p_chk.add_argument("--backend", required=True)
    p_chk.add_argument("--no-strict-perf", action="store_true", default=argparse.SUPPRESS)

    p_grad = sub.add_parser("grad")
    p_grad.add_argument("--lam", required=True)
    p_grad.add_argument("--corpus", required=True)
    p_grad.add_argument("--problems", required=True)
    p_grad.add_argument("--backend", default="c")
    p_grad.add_argument("--no-strict-perf", action="store_true", default=argparse.SUPPRESS)

    p_co = sub.add_parser("compile_only")
    p_co.add_argument("--lam", required=True)
    p_co.add_argument("--corpus", required=True)
    p_co.add_argument("--backend", default="vm")
    p_co.add_argument("--no-strict-perf", action="store_true", default=argparse.SUPPRESS)

    p_sw = sub.add_parser("swift_verify")
    p_sw.add_argument("--swift-dir", required=True)
    p_sw.add_argument("--corpus", required=True)

    args = ap.parse_args()
    strict_perf = (not getattr(args, "no_strict_perf", False)) and _is_strict_perf_corpus(args.corpus)

    if args.mode == "check":
        cmd = [
            os.path.abspath(args.lam),
            "check",
            "-all",
            *(["-strict-perf"] if strict_perf else []),
            "-backend",
            args.backend,
            "-corpus",
            args.corpus,
            "-problems",
            args.problems,
        ]
        return subprocess.run(cmd).returncode

    if args.mode == "grad":
        grad_kernels = _corpus_grad_kernels(args.corpus)
        if not grad_kernels:
            print(f"ERROR: {args.corpus} has no @grad kernels", file=sys.stderr)
            return 1
        print(f"=== @grad {args.corpus} ({len(grad_kernels)} kernel(s): {', '.join(grad_kernels)}) ===")
        cmd = [
            os.path.abspath(args.lam),
            "check",
            "-all",
            "-grad",
            *(["-strict-perf"] if strict_perf else []),
            "-backend",
            args.backend,
            "-corpus",
            args.corpus,
            "-problems",
            args.problems,
        ]
        rc, output = _run_streaming(cmd)
        if rc != 0:
            return rc
        saw_section, passed, skipped = _parse_grad_output(output)
        if not saw_section:
            print(
                f"ERROR: {args.corpus}: lam check -grad exited 0 without Exhaustive Gradient section",
                file=sys.stderr,
            )
            return 1
        missing = [k for k in grad_kernels if k not in passed]
        if missing:
            details = [f"{k} ({skipped.get(k, 'not reported by lam check -grad')})" for k in missing]
            print(
                f"ERROR: {args.corpus}: @grad kernel(s) skipped/unverified: {', '.join(details)}",
                file=sys.stderr,
            )
            return 1
        print(f"Verified all {len(grad_kernels)}/{len(grad_kernels)} @grad kernel(s) passed.")
        return 0

    if args.mode == "compile_only":
        lam_bin = os.path.abspath(args.lam)
        kernels = _corpus_kernels(args.corpus)
        if not kernels:
            print(f"ERROR: {args.corpus} contains no kernel defs", file=sys.stderr)
            return 1
        st_rc, st_out = _run_streaming([lam_bin, "stats", "-corpus", args.corpus])
        if st_rc != 0:
            return st_rc
        if strict_perf and "[PERF_" in st_out:
            print(
                f"ERROR: {args.corpus}: static performance warnings ([PERF_*]) detected under strict-perf",
                file=sys.stderr,
            )
            return 1
        if args.backend != "vm":
            for kernel in kernels:
                with tempfile.TemporaryDirectory(prefix=f"lam_compile_{kernel}_") as out_dir:
                    cp = subprocess.run(
                        [lam_bin, "compile", "-corpus", args.corpus, "-entry", kernel, "-out", out_dir]
                    )
                    if cp.returncode != 0:
                        return cp.returncode
        return 0

    if args.mode == "swift_verify":
        if not os.path.isdir(args.swift_dir):
            print(f"ERROR: Swift output dir missing for {args.corpus}: {args.swift_dir}", file=sys.stderr)
            return 1
        swift_files = sorted(glob.glob(os.path.join(args.swift_dir, "**", "*.swift"), recursive=True))
        if not swift_files:
            print(f"ERROR: No .swift files emitted for {args.corpus} in {args.swift_dir}", file=sys.stderr)
            return 1
        print(f"Verified Swift 6 codegen for {args.corpus}: {len(swift_files)} .swift file(s).")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
