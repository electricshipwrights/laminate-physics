#!/usr/bin/env python3
"""
Exports real 3D Kelvin-wake free-surface elevation `eta(x, y)` AND reverse-mode `@grad`
SDF brick shape sensitivities `(dPool, dCoarse)` of wave resistance `R_W` from `lam_wave_ib`
for rendering in `scripts/render_sdf_craft.py`.

Usage:
  python3 scripts/export_wave_ib_render_fields.py validation/bricks/wigley_kajitani --fn 0.35
  python3 scripts/export_wave_ib_render_fields.py validation/bricks/athena_5365 --fn 0.48
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lam_cache import compute_source_digest, user_cache_root, user_work_dir
from lam_cli import find_lam_bin
from lam_sim import compile_kernel
from sdf_brick_py import read_two_level_brick_laminate
from validate_wave_ib import build_wave_ib_grid, pack_wave_ib_forces_input


_EXTRA_MAIN = """

@grad
def waveIbObjectiveCore[N, P, S, C](
  metrics:   Buf[WaveCellMetric[F64], N],
  dims:      (I32, I32, I32),
  flow:      WaveFlowCfg[F64],
  bicgTol:   F64,
  pool:      Buf[F64, P],
  slots:     Buf[I32, S],
  coarse:    Buf[F64, C],
  brickDims: SdfTwoLevelDims,
  brickGeom: SdfTwoLevelGeom[F64],
  pose:      SdfPose[F64],
  wFz:       F64,
  wMy:       F64,
): F64 = {
  val sys = waveIbAssembleCutSystem(metrics, dims, flow, pool, slots, coarse, brickDims, brickGeom, pose)
  val phi = waveIbSolveCore(sys, metrics, dims, bicgTol, flow.bicgMaxIt)
  val forces = waveIbExtractForces(phi, sys.chi, metrics, dims, flow, pose.cg)
  forces.rw + wFz * forces.fz + wMy * forces.my
}

case class WaveIbFieldExport[N, P, C](
  phi:     Buf[F64, N],
  dPool:   Buf[F64, P],
  dCoarse: Buf[F64, C],
  obj:     F64,
)

kernel def wave_ib_export_fields_f64[N, P, S, C](
  metrics:   Buf[WaveCellMetric[F64], N],
  dims:      (I32, I32, I32),
  flow:      WaveFlowCfg[F64],
  bicgTol:   F64,
  pool:      Buf[F64, P],
  slots:     Buf[I32, S],
  coarse:    Buf[F64, C],
  brickDims: SdfTwoLevelDims,
  brickGeom: SdfTwoLevelGeom[F64],
  pose:      SdfPose[F64],
  wFz:       F64,
  wMy:       F64,
): WaveIbFieldExport[N, P, C] = {
  val sys = waveIbAssembleCutSystem(metrics, dims, flow, pool, slots, coarse, brickDims, brickGeom, pose)
  val phi = waveIbSolveCore(sys, metrics, dims, bicgTol, flow.bicgMaxIt)
  val (obj, tape) = waveIbObjectiveCore.fwd(metrics, dims, flow, bicgTol, pool, slots, coarse, brickDims, brickGeom, pose, wFz, wMy)
  val one: F64 = 1.0
  val g = waveIbObjectiveCore.bwd(tape, one)
  WaveIbFieldExport(phi, g.pool, g.coarse, obj)
}
"""

_EXTRA_FSMAP = """

@grad
def waveIbObjectiveCore[N, NF, P, S, C](
  metrics:   Buf[WaveCellMetric[F64], N],
  fsMap:     Buf[I32, NF],
  dims:      (I32, I32, I32),
  flow:      WaveFlowCfg[F64],
  bicgTol:   F64,
  pool:      Buf[F64, P],
  slots:     Buf[I32, S],
  coarse:    Buf[F64, C],
  brickDims: SdfTwoLevelDims,
  brickGeom: SdfTwoLevelGeom[F64],
  pose:      SdfPose[F64],
  wRp:       F64,
  wFz:       F64,
  wMy:       F64,
): F64 = {
  val grid = waveIbPrepareStaticGrid(metrics, fsMap)
  val sys = waveIbAssembleCutSystem(metrics, grid, fsMap, dims, flow, pool, slots, coarse, brickDims, brickGeom, pose)
  val phi = waveIbSolveCoreGrad(sys, fsMap, dims, bicgTol, flow.bicgMaxIt)
  val forces = waveIbExtractForces(phi, sys.chi, metrics, dims, flow, pose.cg)
  forces.rw + wRp * forces.rp + wFz * forces.fz + wMy * forces.my
}

case class WaveIbFieldExport[NF, P, C](
  phiFs:   Buf[F64, NF],
  dPool:   Buf[F64, P],
  dCoarse: Buf[F64, C],
  obj:     F64,
)

kernel def wave_ib_export_fields_f64[N, NF, P, S, C](
  metrics:   Buf[WaveCellMetric[F64], N],
  fsMap:     Buf[I32, NF],
  dims:      (I32, I32, I32),
  flow:      WaveFlowCfg[F64],
  bicgTol:   F64,
  pool:      Buf[F64, P],
  slots:     Buf[I32, S],
  coarse:    Buf[F64, C],
  brickDims: SdfTwoLevelDims,
  brickGeom: SdfTwoLevelGeom[F64],
  pose:      SdfPose[F64],
  wRp:       F64,
  wFz:       F64,
  wMy:       F64,
): WaveIbFieldExport[NF, P, C] = {
  val grid = waveIbPrepareStaticGrid(metrics, fsMap)
  val sys = waveIbAssembleCutSystem(metrics, grid, fsMap, dims, flow, pool, slots, coarse, brickDims, brickGeom, pose)
  val phi = waveIbSolveCoreGrad(sys, fsMap, dims, bicgTol, flow.bicgMaxIt)
  val phiFs = fsMap.map { idx => phi(idx) }
  val (obj, tape) = waveIbObjectiveCore.fwd(metrics, fsMap, dims, flow, bicgTol, pool, slots, coarse, brickDims, brickGeom, pose, wRp, wFz, wMy)
  val one: F64 = 1.0
  val g = waveIbObjectiveCore.bwd(tape, one)
  WaveIbFieldExport(phiFs, g.pool, g.coarse, obj)
}
"""


def _resample_bilinear_2d(xc: np.ndarray, yc: np.ndarray, field: np.ndarray,
                          x_unif: np.ndarray, y_unif: np.ndarray) -> np.ndarray:
    """Bilinearly resamples a stretched rectilinear 2D grid `(xc, yc) -> field` onto uniform `(x_unif, y_unif)`."""
    nx, ny = field.shape
    ix = np.clip(np.searchsorted(xc, x_unif) - 1, 0, nx - 2)
    iy = np.clip(np.searchsorted(yc, y_unif) - 1, 0, ny - 2)
    tx = np.clip((x_unif - xc[ix]) / np.maximum(xc[ix + 1] - xc[ix], 1e-12), 0.0, 1.0)
    ty = np.clip((y_unif - yc[iy]) / np.maximum(yc[iy + 1] - yc[iy], 1e-12), 0.0, 1.0)
    f00 = field[ix[:, None], iy[None, :]]
    f10 = field[ix[:, None] + 1, iy[None, :]]
    f01 = field[ix[:, None], iy[None, :] + 1]
    f11 = field[ix[:, None] + 1, iy[None, :] + 1]
    a = f00 + (f10 - f00) * tx[:, None]
    b = f01 + (f11 - f01) * tx[:, None]
    return a + (b - a) * ty[None, :]


def main() -> int:
    ap = argparse.ArgumentParser(description="Export lam_wave_ib Kelvin wake eta(x,y) and @grad (dPool, dCoarse) for rendering.")
    ap.add_argument("brick", help="Format-v2 brick base path or .json (e.g. validation/bricks/wigley_kajitani)")
    ap.add_argument("--fn", type=float, default=0.35, help="Froude number Fn = U / sqrt(g L) (default: 0.35)")
    ap.add_argument("--demi", type=float, default=0.0, help="Catamaran demihullOffset S/2 in meters (default: 0.0)")
    ap.add_argument("--w-rp", type=float, default=0.0, help="Weight on pressure resistance R_p if supported (default: 0.0 -> pure R_W)")
    ap.add_argument("--out-dir", default=None, help="Output directory for .npz files (default: per-user work dir)")
    ap.add_argument("--build-dir", default=None, help="Build cache directory (default: digest-keyed per-user cache)")
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = user_work_dir("lam_wave_ib_fields")

    base = args.brick[:-5] if args.brick.endswith(".json") else args.brick
    name = os.path.basename(base)
    meta = json.load(open(f"{base}.json", "r", encoding="utf-8"))
    ref = meta.get("reference", {})
    brick = read_two_level_brick_laminate(base)

    nx_f, ny_f, nz_f = brick["fine_dims"]
    ox_f, oy_f, oz_f = brick["fine_origin"]
    hx_f, hy_f, hz_f = brick["fine_spacing"]
    x_lo, x_hi = ox_f, ox_f + (nx_f - 1) * hx_f
    ctr_x = 0.5 * (x_lo + x_hi)
    L = float(ref.get("L_m", ref.get("Lpp_m", (x_hi - x_lo) * 0.92)))
    B = float(ref.get("B_m", ref.get("Bmax_m", 2.0 * (ny_f - 1) * hy_f * 0.8)))
    T = float(ref.get("T_m", ref.get("H_m", max(-oz_f * 0.8, 0.05 * L))))

    pivot = (ctr_x, 0.0, 0.0)
    g = 9.80665
    rho = 1025.0
    U = args.fn * math.sqrt(g * L)
    flow = dict(
        uInf=U, g=g, rho=rho, symFactor=2.0,
        epsScale=0.55, aMin=1e-5, diagReg=0.0,
        bicgTol=1e-7, bicgMaxIt=1000,
    )
    grid = build_wave_ib_grid(
        L, B, T, U, g=g, demi_off=args.demi,
        dx_core=0.036 * L, dy_core=0.018 * L, dz_core=0.012 * L,
    )
    print(f"Building wave_ib export for {name}: L={L:.3f} m, Fn={args.fn:.2f}, U={U:.3f} m/s, grid={grid['dims']}")

    corpus = os.path.join(ROOT, "archive", "lam_wave_ib", "wave_ib.lay")
    base_src = open(corpus, "r", encoding="utf-8").read()
    has_fsmap = "fsMap:" in base_src
    lam_bin = find_lam_bin(ROOT)
    digest = compute_source_digest(
        lam_bin,
        corpus,
        f"wave_ib_export_fields_f64:fsmap={int(has_fsmap)}",
        extra_files=[os.path.abspath(__file__)],
    )
    build_dir = args.build_dir or os.path.join(user_cache_root(), f"lam_wave_ib_export_{digest}")
    os.makedirs(build_dir, mode=0o700, exist_ok=True)
    bench_c = os.path.join(build_dir, "bench_c")
    stamp_path = os.path.join(build_dir, ".build_stamp")
    need_build = not (
        os.path.isfile(bench_c)
        and os.access(bench_c, os.X_OK)
        and os.path.isfile(stamp_path)
        and open(stamp_path, "r", encoding="utf-8").read().strip() == digest
    )
    if need_build:
        wrapper_lay = os.path.join(ROOT, "archive", "lam_wave_ib", "_tmp_wave_ib_export.lay")
        wrapper_lam = os.path.join(ROOT, "archive", "lam_wave_ib", "_tmp_wave_ib_export.lam")
        src_lam = os.path.join(ROOT, "archive", "lam_wave_ib", "wave_ib.lam")
        extra = _EXTRA_FSMAP if has_fsmap else _EXTRA_MAIN
        try:
            with open(wrapper_lay, "w", encoding="utf-8") as wf:
                wf.write(base_src + extra)
            if os.path.isfile(src_lam):
                with open(src_lam, "r", encoding="utf-8") as sf, open(wrapper_lam, "w", encoding="utf-8") as df:
                    df.write(sf.read())
            compile_kernel(
                lam_bin,
                wrapper_lay,
                "wave_ib_export_fields_f64",
                build_dir,
                dims="",
                io_dtype="f64",
                allow_cli_dims=True,
                build_metal=False,
            )
            with open(stamp_path, "w", encoding="utf-8") as sf:
                sf.write(digest + "\n")
        finally:
            for tmp_p in (wrapper_lay, wrapper_lam):
                if os.path.exists(tmp_p):
                    os.unlink(tmp_p)

    vals, dims = pack_wave_ib_forces_input(grid, flow, brick, demi_off=args.demi, pivot=pivot)
    if has_fsmap:
        vals.extend([float(args.w_rp), 0.0, 0.0])
    else:
        vals.extend([0.0, 0.0])

    os.makedirs(args.out_dir, exist_ok=True)
    in_bin = os.path.join(build_dir, "in.bin")
    out_bin = os.path.join(build_dir, "out.bin")
    np.asarray(vals, dtype="<f8").tofile(in_bin)

    dim_args = [f"{k}={v}" for k, v in dims.items()]
    t0 = time.perf_counter()
    res = subprocess.run([bench_c, in_bin, out_bin, "1"] + dim_args, check=True, capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    print(res.stdout.strip() + f" (total {elapsed_ms:.0f} ms)")

    raw = np.fromfile(out_bin, dtype="<f8")
    nx, ny, nz = grid["dims"]
    p_len, c_len = dims["P"], dims["C"]
    if has_fsmap:
        nf = dims["NF"]
        phi_fs = raw[:nf].reshape((nx, ny))
        off = nf
    else:
        n_len = dims["N"]
        phi_fs = raw[:n_len].reshape((nx, ny, nz))[:, :, -1]
        off = n_len

    d_pool = raw[off : off + p_len].astype(np.float32)
    d_coarse = raw[off + p_len : off + p_len + c_len].astype(np.float32)
    obj = float(raw[-1])

    xc = grid["xc"]
    yc = grid["yc"]
    dphi_dx = np.gradient(phi_fs, xc, axis=0, edge_order=2)
    eta_stretched = -(U / g) * dphi_dx

    x_lo_w = max(float(xc[1]), -0.85 * L)
    x_hi_w = min(float(xc[-2]), 2.0 * L)
    y_hi_w = min(float(yc[-1]), 1.15 * L)
    wnx, wny = 220, 110
    x_unif = np.linspace(x_lo_w, x_hi_w, wnx)
    y_unif = np.linspace(0.0, y_hi_w, wny)
    eta_unif = _resample_bilinear_2d(xc, yc, eta_stretched, x_unif, y_unif).astype(np.float32)

    wake_npz = os.path.join(args.out_dir, f"{name}_fn{args.fn:.2f}_wake.npz")
    adj_npz = os.path.join(args.out_dir, f"{name}_fn{args.fn:.2f}_adjoint.npz")
    np.savez(
        wake_npz,
        eta=eta_unif,
        origin_x=np.float32(x_lo_w + ctr_x),
        origin_y=np.float32(0.0),
        dx=np.float32((x_hi_w - x_lo_w) / (wnx - 1)),
        dy=np.float32(y_hi_w / (wny - 1)),
        sym_y=np.int32(1),
        fn=np.float32(args.fn),
        rw=np.float32(obj),
    )
    np.savez(
        adj_npz,
        dPool=d_pool,
        dCoarse=d_coarse,
        fn=np.float32(args.fn),
        rw=np.float32(obj),
    )
    print(f"R_W = {obj:.3f} N | max|eta| = {np.max(np.abs(eta_unif))*1e3:.2f} mm | max|dPool| = {np.max(np.abs(d_pool)):.3e}")
    print(f"Saved {wake_npz}")
    print(f"Saved {adj_npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
