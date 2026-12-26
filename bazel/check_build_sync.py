#!/usr/bin/env python3
"""
Verifies that Bazel `BUILD.bazel` files stay strictly in sync with Laminate `.lam`/`.lay`
sources:
  1. Every `.lay` file with `kernel def` under `stdlib/` and `lam_*/` is registered as a
     `lam_corpus(...)` target in its package's `BUILD.bazel`.
  2. `has_grad = True` matches the presence of `@grad ... kernel def` in each corpus.
  3. Every `import pkg.mod.*` statement in every `.lam`/`.lay` file has a corresponding
     dependency declared in its `lam_library(...)` or `lam_corpus(...)` target.
  4. Every `scripts/test_*.py` file has a corresponding `lam_py_test(script = ...)` target
     in `scripts/BUILD.bazel`.
"""
from __future__ import annotations

import ast
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)")
_KERNEL_DEF_RE = re.compile(r"\bkernel\s+def\s+(\w+)")
_GRAD_KERNEL_DEF_RE = re.compile(r"@grad\b(?:\s*\([^)]*\))?(?:\s+@\w+(?:\s*\([^)]*\))?)*\s+kernel\s+def\s+(\w+)")


def strip_comments(src: str) -> str:
    return _LINE_COMMENT_RE.sub("", _BLOCK_COMMENT_RE.sub("", src))


def parse_lam_file(path: str) -> tuple[set[tuple[str, str]], list[str], list[str]]:
    clean = strip_comments(open(path, encoding="utf-8").read())
    imports: set[tuple[str, str]] = set()
    for line in clean.splitlines():
        m = _IMPORT_RE.match(line)
        if m:
            imports.add((m.group(1), m.group(2)))
    kernels = _KERNEL_DEF_RE.findall(clean)
    grad_kernels = _GRAD_KERNEL_DEF_RE.findall(clean)
    return imports, kernels, grad_kernels


def normalize_dep_label(pkg: str, label: str) -> tuple[str, str] | None:
    if label.startswith(":"):
        return pkg, label[1:]
    if label.startswith("//"):
        rest = label[2:]
        if ":" in rest:
            p, t = rest.split(":", 1)
            return p, t
        return rest, os.path.basename(rest)
    return None


def parse_build_file(pkg: str, build_path: str):
    tree = ast.parse(open(build_path, encoding="utf-8").read(), filename=build_path)
    corpora: dict[str, dict] = {}
    libraries: dict[str, dict] = {}

    for node in tree.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        fn = node.value.func
        if not isinstance(fn, ast.Name):
            continue
        kw = {}
        for k in node.value.keywords:
            if k.arg is None:
                continue
            try:
                kw[k.arg] = ast.literal_eval(k.value)
            except Exception:
                pass
        if fn.id == "lam_corpus":
            lay = kw.get("lay")
            if isinstance(lay, str):
                corpora[lay] = kw
        elif fn.id == "lam_library":
            name = kw.get("name")
            if isinstance(name, str):
                libraries[name] = kw
    return corpora, libraries


def main() -> int:
    failures: list[str] = []
    pkg_dirs = [os.path.join(ROOT, "stdlib")] + sorted(glob.glob(os.path.join(ROOT, "lam_*")))
    pkg_dirs = [d for d in pkg_dirs if os.path.isdir(d)]

    checked_corpora = 0
    checked_modules = 0

    for pkg_dir in pkg_dirs:
        pkg = os.path.basename(pkg_dir)
        build_path = os.path.join(pkg_dir, "BUILD.bazel")
        if not os.path.isfile(build_path):
            failures.append(f"{pkg}/BUILD.bazel is missing")
            continue
        corpora, libraries = parse_build_file(pkg, build_path)

        # Map each source file -> declared deps (pkg, target)
        src_to_deps: dict[str, set[tuple[str, str]]] = {}
        for lib_name, kw in libraries.items():
            deps = {
                nd for d in kw.get("deps", []) if (nd := normalize_dep_label(pkg, d)) is not None
            }
            for s in kw.get("srcs", []):
                src_to_deps[s] = deps
        for lay, kw in corpora.items():
            deps = {
                nd for d in kw.get("deps", []) if (nd := normalize_dep_label(pkg, d)) is not None
            }
            src_to_deps[lay] = deps
            if isinstance(kw.get("lam"), str):
                src_to_deps[kw["lam"]] = deps

        for src_path in sorted(glob.glob(os.path.join(pkg_dir, "*.lam")) + glob.glob(os.path.join(pkg_dir, "*.lay"))):
            fname = os.path.basename(src_path)
            rel = f"{pkg}/{fname}"
            imports, kernels, grad_kernels = parse_lam_file(src_path)
            checked_modules += 1

            if fname not in src_to_deps:
                failures.append(f"{rel}: not listed in any lam_library or lam_corpus in {pkg}/BUILD.bazel")
                continue

            declared_deps = src_to_deps[fname]
            for imp_pkg, imp_mod in sorted(imports):
                if (imp_pkg, imp_mod) not in declared_deps:
                    failures.append(
                        f"{rel}: imports `{imp_pkg}.{imp_mod}.*` but `//{imp_pkg}:{imp_mod}` is missing from deps in {pkg}/BUILD.bazel"
                    )

            if fname.endswith(".lay") and kernels:
                checked_corpora += 1
                if fname not in corpora:
                    failures.append(f"{rel}: defines {len(kernels)} kernel(s) but has no lam_corpus() in {pkg}/BUILD.bazel")
                else:
                    declared_grad = bool(corpora[fname].get("has_grad", False))
                    actual_grad = bool(grad_kernels)
                    if declared_grad != actual_grad:
                        failures.append(
                            f"{rel}: has_grad={declared_grad} in {pkg}/BUILD.bazel, but source has {len(grad_kernels)} @grad kernel(s)"
                        )

    # Check that every scripts/test_*.py file is registered as a lam_py_test in scripts/BUILD.bazel.
    scripts_dir = os.path.join(ROOT, "scripts")
    scripts_build = os.path.join(scripts_dir, "BUILD.bazel")
    checked_py_tests = 0
    if not os.path.isfile(scripts_build):
        failures.append("scripts/BUILD.bazel is missing")
    else:
        tree = ast.parse(open(scripts_build, encoding="utf-8").read(), filename=scripts_build)
        registered_scripts: set[str] = set()
        for node in tree.body:
            if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
                continue
            fn = node.value.func
            if not isinstance(fn, ast.Name) or fn.id != "lam_py_test":
                continue
            for k in node.value.keywords:
                if k.arg == "script":
                    try:
                        val = ast.literal_eval(k.value)
                        if isinstance(val, str):
                            registered_scripts.add(val)
                    except Exception:
                        pass
        for test_path in sorted(glob.glob(os.path.join(scripts_dir, "test_*.py"))):
            fname = os.path.basename(test_path)
            checked_py_tests += 1
            if fname not in registered_scripts:
                failures.append(
                    f"scripts/{fname}: missing lam_py_test(script = {fname!r}, ...) target in scripts/BUILD.bazel"
                )

    if failures:
        print(f"FAILED Bazel build-graph sync check ({len(failures)} issue(s)):", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print(
        f"PASS: Bazel build graph is in sync across {checked_modules} Laminate source file(s), "
        f"{checked_corpora} kernel corpora, and {checked_py_tests} scripts/test_*.py suite(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
