"""Shared lightweight C99/Metal kernel-compilation cache & numeric helpers for remaining Python scripts."""
from __future__ import annotations

import os
import re
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_sim import compile_kernel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_f64(path: str, vals: list[float]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(vals)}d", *vals))


def require(cond: bool, msg: str) -> None:
    """Hard runtime check that cannot be stripped by `python -O`."""
    if not cond:
        raise RuntimeError(msg)


def parse_fault(stdout: str, stderr: str, ctx: str) -> int:
    m = re.search(r"fault=0x([0-9a-fA-F]+)", stdout)
    if m is None:
        raise RuntimeError(
            f"Missing fault=0x... line in runner output for {ctx}.\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        )
    return int(m.group(1), 16)


def read_f64(path: str) -> list[float]:
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 8
    return list(struct.unpack(f"<{n}d", data))


class KernelCache:
    """Compiles each `.lay` kernel once with runtime CLI dims & f64 binary I/O."""

    def __init__(self, lam_bin: str, work_dir: str, build_metal: bool):
        self.lam_bin = lam_bin
        self.work_dir = work_dir
        self.build_metal = build_metal
        self._dirs: dict[tuple[str, str], str] = {}

    def get(self, corpus_rel: str, entry: str) -> str:
        key = (corpus_rel, entry)
        if key not in self._dirs:
            out_dir = os.path.join(self.work_dir, f"{corpus_rel.replace('/', '_')}__{entry}")
            compile_kernel(
                self.lam_bin,
                os.path.join(ROOT, corpus_rel),
                entry,
                out_dir,
                dims="",
                io_dtype="f64",
                allow_cli_dims=True,
                build_metal=self.build_metal,
            )
            self._dirs[key] = out_dir
        return self._dirs[key]

    def run(
        self,
        corpus_rel: str,
        entry: str,
        vals: list[float],
        dims: dict[str, int] | None = None,
        backend: str = "c",
    ) -> tuple[list[float], int]:
        kdir = self.get(corpus_rel, entry)
        in_bin = os.path.join(kdir, "in.bin")
        out_bin = os.path.join(kdir, "out.bin")
        write_f64(in_bin, vals)
        bin_name = "bench_metal" if backend == "metal" else "bench_c"
        cmd = [os.path.join(kdir, bin_name), in_bin, out_bin, "1"]
        if dims:
            for k, v in dims.items():
                cmd.append(f"{k}={v}")
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        flt = parse_fault(res.stdout, res.stderr, f"{corpus_rel}:{entry} ({backend})")
        return read_f64(out_bin), flt


def rel_err(a: float, b: float, floor: float = 1e-12) -> float:
    return abs(a - b) / max(abs(b), floor)


def pad_poly8(poly: list[tuple[float, float]]) -> list[float]:
    pts = list(poly)
    require(3 <= len(pts) <= 8, f"pad_poly8 expects 3..8 vertices, got {len(pts)}")
    while len(pts) < 8:
        pts.append(pts[-1])
    return [c for p in pts for c in p]
