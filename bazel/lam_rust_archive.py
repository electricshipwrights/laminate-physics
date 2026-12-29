#!/usr/bin/env python3
"""
Bazel build action helper that compiles a `lam compile -target rust` directory (`bundle_registry.c`,
`c_k*.c`, and macOS `bundle_metal.m`) in parallel into a deterministic static library `.a`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import os
import shutil
import subprocess
import sys
import tempfile


def find_cc(explicit_cc: str) -> str:
    if explicit_cc and os.path.exists(explicit_cc):
        return explicit_cc
    for cand in ("/Library/Developer/CommandLineTools/usr/bin/clang", "/usr/bin/clang", "/usr/bin/cc"):
        if os.path.exists(cand):
            return cand
    found = shutil.which("clang") or shutil.which("cc")
    if not found:
        raise RuntimeError("Could not locate C compiler (`clang` or `cc`)")
    return found


def find_ar(explicit_ar: str) -> str:
    if explicit_ar and os.path.exists(explicit_ar):
        return explicit_ar
    for cand in ("/Library/Developer/CommandLineTools/usr/bin/ar", "/usr/bin/ar"):
        if os.path.exists(cand):
            return cand
    found = shutil.which("ar")
    if not found:
        raise RuntimeError("Could not locate archiver (`ar`)")
    return found


def macos_sdk_flags() -> list[str]:
    for cand in (
        "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
    ):
        if os.path.isdir(cand):
            return ["-isysroot", cand]
    try:
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        if sdk and os.path.isdir(sdk):
            return ["-isysroot", sdk]
    except Exception:
        pass
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", default="")
    ap.add_argument("--objc-src", default="")
    ap.add_argument("--out-archive", required=True)
    ap.add_argument("--cc", default="")
    ap.add_argument("--ar", default="")
    ap.add_argument("--macos", action="store_true")
    args = ap.parse_args()

    out_archive = os.path.abspath(args.out_archive)
    cc = find_cc(args.cc)
    ar = find_ar(args.ar)
    sysroot_flags = macos_sdk_flags() if (args.macos or args.objc_src) else []

    with tempfile.TemporaryDirectory(prefix="lam_rust_objs_") as obj_dir:
        tasks: list[tuple[list[str], str]] = []
        if args.objc_src:
            src = os.path.abspath(args.objc_src)
            obj = os.path.join(obj_dir, "0000_objc.o")
            cmd = [
                cc,
                *sysroot_flags,
                "-fobjc-arc",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-c",
                src,
                "-o",
                obj,
            ]
            tasks.append((cmd, obj))
        else:
            gen_dir = os.path.abspath(args.gen_dir)
            c_sources = [os.path.join(gen_dir, "bundle_registry.c")] + sorted(
                glob.glob(os.path.join(gen_dir, "c_k*.c"))
            )
            for idx, src in enumerate(c_sources):
                stem = os.path.splitext(os.path.basename(src))[0]
                obj = os.path.join(obj_dir, f"{idx:04d}_{stem}.o")
                cmd = [
                    cc,
                    *sysroot_flags,
                    "-std=c99",
                    "-O3",
                    "-ffp-contract=off",
                    "-fPIC",
                    "-Wno-unused-parameter",
                    "-Wno-unused-variable",
                    "-Wno-unused-function",
                    "-I",
                    gen_dir,
                    "-c",
                    src,
                    "-o",
                    obj,
                ]
                tasks.append((cmd, obj))

            if args.macos:
                metal_m = os.path.join(gen_dir, "bundle_metal.m")
                if os.path.isfile(metal_m):
                    obj = os.path.join(obj_dir, "9999_bundle_metal.o")
                    cmd = [
                        cc,
                        *sysroot_flags,
                        "-fobjc-arc",
                        "-O3",
                        "-ffp-contract=off",
                        "-fPIC",
                        "-I",
                        gen_dir,
                        "-c",
                        metal_m,
                        "-o",
                        obj,
                    ]
                    tasks.append((cmd, obj))

        def compile_one(item: tuple[list[str], str]) -> str:
            cmd, obj = item
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Command failed ({res.returncode}): {' '.join(cmd)}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
                )
            return obj

        max_workers = min(len(tasks), max(1, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            objs = list(pool.map(compile_one, tasks))

        os.makedirs(os.path.dirname(out_archive), exist_ok=True)
        if os.path.exists(out_archive):
            os.remove(out_archive)
        ar_env = os.environ.copy()
        ar_env["ZERO_AR_DATE"] = "1"
        if os.path.basename(ar) == "libtool":
            ar_cmd = [ar, "-static", "-no_warning_for_no_symbols", "-o", out_archive, *objs]
            ar_res = subprocess.run(ar_cmd, capture_output=True, text=True, env=ar_env)
        else:
            # Prefer deterministic mode (`rcsD` for GNU/LLVM ar); fall back to `rcs` + ZERO_AR_DATE=1 on Apple/BSD ar.
            ar_res = subprocess.run([ar, "rcsD", out_archive, *objs], capture_output=True, text=True, env=ar_env)
            if ar_res.returncode != 0:
                if os.path.exists(out_archive):
                    os.remove(out_archive)
                ar_res = subprocess.run([ar, "rcs", out_archive, *objs], capture_output=True, text=True, env=ar_env)
        if ar_res.returncode != 0:
            raise RuntimeError(f"ar failed:\n{ar_res.stdout}\n{ar_res.stderr}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
