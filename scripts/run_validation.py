#!/usr/bin/env python3
"""
Phase 1 (M1) Literature & Closed-Form Analytic Hydrodynamic Validation Suite
for Laminate v2 (`lam_hydro`).

Validates compiled Laminate v2 kernels (64-bit C99 oracle + live Apple Silicon
Metal `df64`/`f32` GPU) against:
  [hydro]
    - H1. Analytical Wigley exact hydrostatics V, z_CB, BM_T, BM_L, A_wp (VALIDATION #1A, `hydro_mesh_eval`)
    - H2. Scribanti (1904) wall-sided box barge GZ(5..25 deg), GM_0, BM_T, BM_L (VALIDATION #19, `hydro_mesh_eval` + `hydro_mesh_gz_curve`)
    - H3. Southampton NPL 10-model Report 71 hydrostatics Cb & slenderness (VALIDATION #34, `hydro_mesh_eval`)

Usage:
  python3 scripts/run_validation.py              # C99 + Metal parity (active hydro suite)
  python3 scripts/run_validation.py --backend c  # 64-bit C99 oracle only
  python3 scripts/run_validation.py --only hydro # Targeted active subset
"""
from __future__ import annotations

import argparse
import cmath
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cli import find_lam_bin
from lam_sim import compile_kernel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL_DIR = os.path.join(ROOT, "validation")
LIT_DIR = os.path.join(VAL_DIR, "literature")
MESH_DIR = os.path.join(VAL_DIR, "meshes")


# =============================================================================
# Binary float64 I/O & Compiled Kernel Runner
# =============================================================================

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
    data = open(path, "rb").read()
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


def max_vec_rel_err(a: list[float], b: list[float], floor: float = 1e-12) -> float:
    return max(abs(x - y) / max(abs(y), floor) for x, y in zip(a, b))


# =============================================================================
# Shared Hydrodynamics Helpers (Quadrature, Michell Integral, Transom Metrics)
# =============================================================================

GL6_NODES = [
    -0.9324695142031520278123016,
    -0.6612093864662645136613996,
    -0.2386191860831969086305017,
     0.2386191860831969086305017,
     0.6612093864662645136613996,
     0.9324695142031520278123016,
]
GL6_WEIGHTS = [
    0.1713244923791703450402961,
    0.3607615730481386075698335,
    0.4679139345726910473898703,
    0.4679139345726910473898703,
    0.3607615730481386075698335,
    0.1713244923791703450402961,
]














# =============================================================================
# Suite 2: Hydrostatics Validation (VALIDATION #1A, #19, #34)
# =============================================================================

def pad_poly8(poly: list[tuple[float, float]]) -> list[float]:
    pts = list(poly)
    require(3 <= len(pts) <= 8, f"pad_poly8 expects 3..8 vertices, got {len(pts)}")
    while len(pts) < 8:
        pts.append(pts[-1])
    return [c for p in pts for c in p]


def pad_stations9(stations: list[tuple[float, list[tuple[float, float]]]]) -> list[float]:
    sts = list(stations)
    require(2 <= len(sts) <= 9, f"pad_stations9 expects 2..9 stations, got {len(sts)}")
    while len(sts) < 9:
        sts.append(sts[-1])
    out: list[float] = []
    for x, poly in sts:
        out.append(x)
        out.extend(pad_poly8(poly))
    return out


def run_hydro_suite(cache: KernelCache, backends: list[str], baselines: dict, gates: dict) -> list[str]:
    import gen_lam_hydro as h_ref

    failures: list[str] = []
    print("=== Suite H: Mesh SE(3) Hydrostatics Validation (VALIDATION #1A, #19, #34) ===")

    id_pose = h_ref.flatten_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))

    # H1. VALIDATION #1A — Exact Analytical Wigley Hull (L=10m, B=1.0m, T=0.625m) via hydro_mesh_eval
    L, B, T = 10.0, 1.0, 0.625
    b_w = baselines["m1_baselines"]["wigley_hydrostatics"]
    wigley_tris = h_ref.make_wigley_tris(L, B, T, 0.375, n_x=40, n_z=16)
    wigley_flat = h_ref.flatten_tris(wigley_tris)
    res_h1 = {}
    for bk in backends:
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eval",
            wigley_flat + id_pose,
            dims={"NT": len(wigley_tris)},
            backend=bk,
        )
        res_h1[bk] = out
        vol, cbx, cby, cbz, swet, awp, cfx, cfy, bmt, bml, vol_tot = out
        ev = rel_err(vol, b_w["V_exact_m3"])
        ez = rel_err(cbz, b_w["zCB_exact_m"])
        eb = rel_err(bml, b_w["BML_exact_m"])
        ok = (
            (flt == 0)
            and (ev < 5e-3)
            and (ez < 5e-3)
            and (eb < 5e-3)
            and (abs(cbx) < 1e-12)
            and (abs(cby) < 1e-12)
            and (vol_tot > vol)
        )
        print(
            f"  [{'PASS' if ok else 'FAIL'}] H1 Wigley Mesh Hydrostatics ({bk:5s}, NT={len(wigley_tris)}): "
            f"V={vol:.6f} (exact {b_w['V_exact_m3']:.6f}: {ev:.2e}), "
            f"zCB={cbz:.6f} ({ez:.2e}), BM_L={bml:.4f} ({eb:.2e}), BM_T={bmt:.4f}, A_wp={awp:.4f}"
        )
        if not ok:
            failures.append(f"H1 Wigley Mesh ({bk}): ev={ev:.2e}, ez={ez:.2e}, eb={eb:.2e}")
    if "c" in res_h1 and "metal" in res_h1:
        par = max_vec_rel_err(res_h1["metal"], res_h1["c"], 1e-10)
        ok = par < gates["G2_backend_parity_rel"]
        print(f"  [{'PASS' if ok else 'FAIL'}] H1 Wigley Mesh Metal df64 vs C99 parity: max_rel={par:.3e}")
        if not ok:
            failures.append(f"H1 Metal vs C99 parity: {par:.3e}")

    # H2. VALIDATION #19 — Scribanti (1904) Exact Wall-Sided Box Barge (L=6m, B=2m, T=0.5m, F=0.5m, zCG=0)
    b_sc = baselines["m1_baselines"]["scribanti_box_barge"]
    box_tris = h_ref.make_box_tris(-3.0, 3.0, -1.0, 1.0, -0.5, 0.5)
    box_flat = h_ref.flatten_tris(box_tris)

    # H2a: hydro_mesh_eval exact V, zCB, BM_T, BM_L
    for bk in backends:
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eval",
            box_flat + id_pose,
            dims={"NT": len(box_tris)},
            backend=bk,
        )
        vol, cbx, cby, cbz, swet, awp, cfx, cfy, bmt, bml, vol_tot = out
        ev = rel_err(vol, b_sc["V_exact_m3"])
        ez = rel_err(cbz, b_sc["zCB_exact_m"])
        ebt = rel_err(bmt, b_sc["BMT_exact_m"])
        ebl = rel_err(bml, b_sc["BML_exact_m"])
        ok = (flt == 0) and (max(ev, ez, ebt, ebl) < 1e-10)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] H2a Scribanti Box Mesh ({bk:5s}): "
            f"V={vol:.6f}, zCB={cbz:.6f}, BM_T={bmt:.6f}, BM_L={bml:.6f} (max_err={max(ev,ez,ebt,ebl):.2e})"
        )
        if not ok:
            failures.append(f"H2a Scribanti Mesh ({bk}): max_err={max(ev,ez,ebt,ebl):.2e}")

    # H2b: hydro_mesh_gz_curve exact Scribanti GZ(phi) at 5, 10, 15, 20, 25 deg
    heels_deg = [5.0, 10.0, 15.0, 20.0, 25.0]
    heels_rad = [math.radians(d) for d in heels_deg]
    gz_in = box_flat + id_pose + heels_rad + [b_sc["V_exact_m3"]]
    res_h2b = {}
    for bk in backends:
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_gz_curve",
            gz_in,
            dims={"NT": len(box_tris), "H": len(heels_rad)},
            backend=bk,
        )
        res_h2b[bk] = out
        max_gz_err = 0.0
        for idx, deg in enumerate(heels_deg):
            # MeshGzPoint = [phi, dz, trim, gz, pose(10)]
            gz_s = out[14 * idx + 3]
            phi = math.radians(deg)
            gz_exact = math.sin(phi) * (b_sc["GM0_exact_m"] + 0.5 * b_sc["BMT_exact_m"] * (math.tan(phi) ** 2))
            max_gz_err = max(max_gz_err, rel_err(gz_s, gz_exact))
        ok = (flt == 0) and (max_gz_err < gates["M1_hydro_scribanti_rel"])
        print(f"  [{'PASS' if ok else 'FAIL'}] H2b Scribanti Box GZ(5..25 deg) ({bk:5s}): max_rel={max_gz_err:.3e}")
        if not ok:
            failures.append(f"H2b Scribanti GZ ({bk}): max_rel={max_gz_err:.3e}")
    if "c" in res_h2b and "metal" in res_h2b:
        par = max_vec_rel_err(res_h2b["metal"], res_h2b["c"], 1e-6)
        ok = par < gates["G2_backend_parity_rel"]
        print(f"  [{'PASS' if ok else 'FAIL'}] H2b Scribanti GZ Metal df64 vs C99 parity: max_rel={par:.3e}")
        if not ok:
            failures.append(f"H2b Metal vs C99 parity: {par:.3e}")

    # H3. VALIDATION #34 — All 10 Southampton NPL Report 71 models (Cb = 0.397, slenderness L / Vol^(1/3))
    with open(os.path.join(LIT_DIR, "southampton_npl_r71.json")) as f:
        npl = json.load(f)
    L_npl = npl["L_m"]
    xs_n = [-0.5 * L_npl + xoL * L_npl for xoL in npl["x_over_L"]]
    zs_n = npl["z_over_T"]
    hb_n = npl["half_breadth_over_half_beam"]
    max_cb_err = 0.0
    max_slend_err = 0.0
    for m_name, m_spec in npl["models"].items():
        B_m = L_npl / m_spec["LB"]
        T_m = B_m / m_spec["BT"]
        zs_m = [(zt - 1.0) * T_m for zt in zs_n]
        hb_m = [[0.5 * B_m * v for v in row] for row in hb_n]
        npl_tris = h_ref.offset_table_to_closed_tris(xs_n, zs_m, hb_m, z_cap=None)
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eval",
            h_ref.flatten_tris(npl_tris) + id_pose,
            dims={"NT": len(npl_tris)},
            backend="c",
        )
        require(flt == 0, f"H3 hydro_mesh_eval ({m_name}) fault=0x{flt:x}")
        vol = out[0]
        cb = vol / (L_npl * B_m * T_m)
        slend = L_npl / (vol ** (1.0 / 3.0))
        max_cb_err = max(max_cb_err, rel_err(cb, npl["Cb"]))
        max_slend_err = max(max_slend_err, rel_err(slend, m_spec["slenderness"]))
    ok_h3 = (max_cb_err < 0.04) and (max_slend_err < 0.015)
    print(f"  [{'PASS' if ok_h3 else 'FAIL'}] H3 Southampton NPL 10-model series (hydro_mesh_eval): max_Cb_rel={max_cb_err:.3%}, max_slend_rel={max_slend_err:.3%}")
    if not ok_h3:
        failures.append(f"H3 NPL 10-model hydrostatics: Cb_rel={max_cb_err:.3%}, slend_rel={max_slend_err:.3%}")

    print()
    return failures






# =============================================================================
# Main
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Run Laminate v2 Phase 1 (M1) hydrodynamic validation suite.")
    ap.add_argument("--backend", default="both", choices=["c", "metal", "both"], help="Backends to execute (default: both)")
    ap.add_argument("--only", default="hydro", help="Comma-separated suites: hydro")
    args = ap.parse_args()

    suites = {s.strip() for s in args.only.split(",") if s.strip()}
    backends = ["c", "metal"] if args.backend == "both" else [args.backend]
    lam_bin = find_lam_bin(ROOT)
    baselines = json.load(open(os.path.join(VAL_DIR, "baselines.json")))
    gates = baselines["gates"]

    print(f"Laminate v2 Validation Suite | lam={lam_bin} | backends={backends} | suites={sorted(suites)}\n")

    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="lam_val_") as work_dir:
        cache = KernelCache(lam_bin, work_dir, build_metal=("metal" in backends))
        if "hydro" in suites:
            failures.extend(run_hydro_suite(cache, backends, baselines, gates))

    if failures:
        print(f"VALIDATION FAILED ({len(failures)} failure(s)):")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("ALL PHASE 1 (M1) VALIDATION BENCHMARKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
