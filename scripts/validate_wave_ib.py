#!/usr/bin/env python3
"""
Phase 1 Physics Validation & Benchmark Suite for `lam_wave_ib/wave_ib.lay`:
3D Stretched-Grid Cut-Cell Immersed-Boundary Potential Flow driven by Two-Level `SDFBrick`.

Validates compiled Laminate v2 C99 (and optional live Apple Silicon Metal GPU `df64`)
against published analytical & experimental benchmarks:
  [michell]  1. Thin Wigley (B/L = 0.02, T/L = 0.0625) vs exact Michell (1898) integral
  [kajitani] 2. Standard Wigley (L/B = 10, B/T = 1.6) vs Kajitani et al. (1983) / Michell
  [cat]      3. Wigley catamaran interference tau(S/L, Fn) via `demihullOffset > 0`

Usage:
  python3 scripts/validate_wave_ib.py
  python3 scripts/validate_wave_ib.py --backend metal --only michell
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lam_cli import find_lam_bin
from lam_sim import compile_kernel
from run_validation import exact_michell_wigley
from sdf_brick_py import (
    analytic_wigley_phi_body,
    build_two_level_brick_py,
    read_two_level_brick_laminate,
)


def write_f64(path: str, vals: list[float]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(vals)}d", *vals))


def read_f64(path: str) -> list[float]:
    data = open(path, "rb").read()
    n = len(data) // 8
    return list(struct.unpack(f"<{n}d", data))


def parse_fault(stdout: str, stderr: str, ctx: str) -> int:
    m = re.search(r"fault=0x([0-9a-fA-F]+)", stdout)
    if m is None:
        raise RuntimeError(
            f"Missing fault=0x... line in runner output for {ctx}.\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        )
    return int(m.group(1), 16)


def lagrange_d2_4pt(x0: float, x1: float, x2: float, x3: float) -> tuple[float, float, float, float]:
    """Exact 2nd-order 4-point upstream finite-difference weights for phi_xx(x0) on stretched x-grid."""
    xs = (x0, x1, x2, x3)
    out = []
    for m in range(4):
        denom = 1.0
        for k in range(4):
            if k != m:
                denom *= xs[m] - xs[k]
        others = [k for k in range(4) if k != m]
        # Sum of (x0 - xs[c]) over all 3 choices of c in others
        num = 2.0 * sum(x0 - xs[c] for c in others)
        out.append(num / denom)
    return (out[0], out[1], out[2], out[3])


def lagrange_d2_3pt(x0: float, x1: float, x2: float) -> tuple[float, float, float, float]:
    xs = (x0, x1, x2)
    out = []
    for m in range(3):
        denom = 1.0
        for k in range(3):
            if k != m:
                denom *= xs[m] - xs[k]
        out.append(2.0 / denom)
    return (out[0], out[1], out[2], 0.0)


def lagrange_d2_central_3pt(xm: float, x0: float, xp: float) -> tuple[float, float, float]:
    """Exact 2nd-order 3-point central d2/dx2 weights (c_p1, c_0, c_m1) at x0 on stretched x-grid."""
    hm = x0 - xm
    hp = xp - x0
    ht = xp - xm
    return (2.0 / (hp * ht), -2.0 / (hm * hp), 2.0 / (hm * ht))


def make_stretched_1d_symmetric(core_lo: float, core_hi: float, dx_core: float, ext_lo: float, ext_hi: float, ratio: float = 1.12):
    """Uniform core [core_lo, core_hi] with sliver-free geometric stretching outward past [ext_lo, ext_hi]."""
    n_core = max(2, int(round((core_hi - core_lo) / dx_core)))
    dx_c = (core_hi - core_lo) / n_core
    edges_core = [core_lo + i * dx_c for i in range(n_core + 1)]

    edges_lo = []
    x = core_lo
    step = dx_c * ratio
    while x > ext_lo:
        x -= step
        edges_lo.append(x)
        step *= ratio
    edges_lo.reverse()

    edges_hi = []
    x = core_hi
    step = dx_c * ratio
    while x < ext_hi:
        x += step
        edges_hi.append(x)
        step *= ratio

    edges = np.array(edges_lo + edges_core + edges_hi, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]
    return edges, centers, widths


def make_stretched_1d_onesided(start: float, core_end: float, dx_core: float, far_end: float, ratio: float = 1.15):
    """Uniform core [start, core_end] then sliver-free geometric stretch past far_end."""
    sgn = 1.0 if far_end > start else -1.0
    n_core = max(2, int(round(abs(core_end - start) / dx_core)))
    dx_c = abs(core_end - start) / n_core
    edges = [start + sgn * i * dx_c for i in range(n_core + 1)]
    x = core_end
    step = dx_c * ratio
    while sgn * (far_end - x) > 0:
        x += sgn * step
        edges.append(x)
        step *= ratio
    if sgn < 0:
        edges.reverse()
    edges = np.array(edges, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]
    return edges, centers, widths


def build_wave_ib_grid(
    L: float,
    B: float,
    T: float,
    U: float,
    g: float = 9.80665,
    demi_off: float = 0.0,
    dx_core: float | None = None,
    dy_core: float | None = None,
    dz_core: float | None = None,
    dawson_blend: float = 0.15,
):
    """Builds a stretched 3D rectilinear grid tailored to hull (L, B, T) and Kelvin wavelength lam = 2*pi*U^2/g."""
    lam = 2.0 * math.pi * U * U / g
    if dx_core is None:
        dx_core = min(L / 40.0, lam / 24.0)
    if dy_core is None:
        dy_core = max(0.008 * L, min(B / 4.0, lam / 28.0))
    if dz_core is None:
        dz_core = min(T / 5.0, lam / 30.0)

    # X: uniform from -0.7*L to max(0.9*L, 0.5*L + 1.2*lam), stretched to [-1.8*L, 0.5*L + 2.6*lam]
    x_core_lo = -0.75 * L
    x_core_hi = max(0.95 * L, 0.5 * L + 1.15 * lam)
    x_ext_lo = min(-1.8 * L, -0.5 * L - 1.0 * lam)
    x_sponge_start = x_core_hi + 0.15 * lam
    x_ext_hi = x_sponge_start + max(1.2 * lam, 1.0 * L)
    _, xc, dx = make_stretched_1d_symmetric(x_core_lo, x_core_hi, dx_core, x_ext_lo, x_ext_hi, ratio=1.14)

    # Y (half-domain y >= 0): fine across hull + demihull, stretched smoothly to far side W
    y_core_hi = demi_off + 0.65 * B + 2.0 * dy_core
    y_ext_hi = max(1.8 * L, 1.4 * lam + demi_off)
    y_sponge_start = 0.72 * y_ext_hi
    _, yc, dy = make_stretched_1d_onesided(0.0, y_core_hi, dy_core, y_ext_hi, ratio=1.22)

    # Z (z <= 0): fluid cells cover [-H, 0], plus 1 dedicated free-surface boundary plane at z = 0.0 (iz = nz - 1).
    z_core_lo = -max(1.25 * T, 0.12 * L)
    z_ext_lo = -max(1.0 * L, 0.75 * lam)
    _, zc_fl, dz_fl = make_stretched_1d_onesided(0.0, z_core_lo, dz_core, z_ext_lo, ratio=1.22)
    zc = np.append(zc_fl, 0.0)
    dz = np.append(dz_fl, dz_fl[-1])

    nx, ny, nz = len(xc), len(yc), len(zc)
    if nx > 512:
        raise ValueError(f"lam_wave_ib 9-level Kogge-Stone Dawson preconditioner requires nx <= 512, got nx={nx}")

    # Choose a 3-plane clean transverse wave-cut slab between stern (+0.5*L) and sponge start
    x_cut_target = 0.5 * L + min(0.65 * lam, 0.5 * (x_core_hi - 0.5 * L))
    cut_idx = int(np.argmin(np.abs(xc - x_cut_target)))
    cut_indices = [i for i in (cut_idx - 1, cut_idx, cut_idx + 1) if 3 <= i < nx - 2]
    cut_w_arr = np.zeros(nx, dtype=np.float64)
    for i in cut_indices:
        cut_w_arr[i] = 1.0 / len(cut_indices)

    # Precompute stretched 4-pt / core-blended 5-pt upwind Dawson weights (c0, c1, c2, c3, c_p1) along x.
    # Blending `dawson_blend` (e.g. 0.25) central 3-pt + (1 - dawson_blend) 4-pt backward strictly inside
    # the uniform core (upstream of sponge) keeps c0 > 0 and |c_p1 / c0| <= 0.25 while cutting wave-cut damping.
    dawson = np.zeros((nx, 5), dtype=np.float64)
    for ix in range(nx):
        unif_core = (
            dawson_blend > 0.0
            and 3 <= ix < nx - 1
            and abs(dx[ix + 1] - dx[ix]) <= 0.02 * dx[ix]
            and abs(dx[ix] - dx[ix - 1]) <= 0.02 * dx[ix]
            and xc[ix] < x_sponge_start
        )
        if unif_core:
            cp1, c0c, cm1 = lagrange_d2_central_3pt(xc[ix - 1], xc[ix], xc[ix + 1])
            b0, b1, b2, b3 = lagrange_d2_4pt(xc[ix], xc[ix - 1], xc[ix - 2], xc[ix - 3])
            a = dawson_blend
            dawson[ix] = (
                a * c0c + (1.0 - a) * b0,
                a * cm1 + (1.0 - a) * b1,
                (1.0 - a) * b2,
                (1.0 - a) * b3,
                a * cp1,
            )
        elif ix >= 3:
            b0, b1, b2, b3 = lagrange_d2_4pt(xc[ix], xc[ix - 1], xc[ix - 2], xc[ix - 3])
            dawson[ix] = (b0, b1, b2, b3, 0.0)
        elif ix == 2:
            b0, b1, b2, b3 = lagrange_d2_3pt(xc[ix], xc[ix - 1], xc[ix - 2])
            dawson[ix] = (b0, b1, b2, b3, 0.0)

    # Pack WaveCellMetric[F64] (28 fields per cell):
    # pos(3), dxyz(3), tx(2), ty(2), tz(2), invDistX(2), invDistYZ(2), dawson01(2), dawson23(2),
    # dawsonP1(1), fsMask(1), inletMask(1), sponge(2), cutWeight(1), rbColor(1), fsCol(1) => 28 leaves/cell.
    metrics_flat = np.empty((nx, ny, nz, 28), dtype=np.float64)
    inv_k0 = (U * U) / g
    mu_max = 1.8 * math.sqrt(inv_k0)  # gentle dimensionless-scaled Rayleigh damping
    sig_max = 0.6 / max(lam, 0.5 * L)

    for ix in range(nx):
        xi = xc[ix]
        dxi = dx[ix]
        dxm = (xi - xc[ix - 1]) if ix > 0 else dxi
        dxp = (xc[ix + 1] - xi) if ix < nx - 1 else dxi
        inv_2dx = (1.0 / (xc[ix + 1] - xc[ix - 1])) if (0 < ix < nx - 1) else 0.0
        inv_dxm_grad = (1.0 / dxm) if ix == nx - 1 else 0.0
        inv_dxm_sp = (1.0 / dxm) if ix > 0 else 0.0
        inlet = 1.0 if ix == 0 else 0.0
        sp_x = 0.0
        if xi > x_sponge_start:
            s = min(1.0, (xi - x_sponge_start) / max(x_ext_hi - x_sponge_start, 1e-6))
            sp_x = math.sin(0.5 * math.pi * s) ** 2
        c0, c1, c2, c3, cp1 = dawson[ix]
        cw = cut_w_arr[ix]

        for iy in range(ny):
            yj = yc[iy]
            dyj = dy[iy]
            dym = (yj - yc[iy - 1]) if iy > 0 else dyj
            dyp = (yc[iy + 1] - yj) if iy < ny - 1 else dyj
            inv_2dy = (1.0 / (yc[iy + 1] - yc[iy - 1])) if (0 < iy < ny - 1) else 0.0
            sp_y = 0.0
            if yj > y_sponge_start:
                s = min(1.0, (yj - y_sponge_start) / max(y_ext_hi - y_sponge_start, 1e-6))
                sp_y = math.sin(0.5 * math.pi * s) ** 2
            sp = min(1.0, sp_x + sp_y)
            fs_col = float(ix * ny + iy)

            for iz in range(nz):
                zk = zc[iz]
                dzk = dz[iz]
                dzm = (zk - zc[iz - 1]) if iz > 0 else dzk
                dzp = (zc[iz + 1] - zk) if iz < nz - 1 else dzk
                inv_2dz = (1.0 / (zc[iz + 1] - zc[iz - 1])) if (0 < iz < nz - 1) else 0.0

                sx = dyj * dzk
                sy = dxi * dzk
                sz = dxi * dyj

                is_fs = (iz == nz - 1)
                if is_fs:
                    # Normalized 2D harmonic-extension weights for hull-waterplane cells (`chi > 0`) on z = 0
                    wx_m = (dyj / dxm) if ix > 0 else 0.0
                    wx_p = (dyj / dxp) if (0 < ix < nx - 1) else 0.0
                    wy_m = (dxi / dym) if (ix > 0 and iy > 0) else 0.0
                    wy_p = (dxi / dyp) if (ix > 0 and iy < ny - 1) else 0.0
                    w_tot = wx_m + wx_p + wy_m + wy_p
                    h_sc = (sz / dzm) / w_tot if w_tot > 0.0 else 0.0
                    tx_m, tx_p, ty_m, ty_p = wx_m * h_sc, wx_p * h_sc, wy_m * h_sc, wy_p * h_sc
                else:
                    tx_m = (sx / dxm) if ix > 0 else 0.0
                    tx_p = (sx / dxp) if (0 < ix < nx - 1) else 0.0
                    ty_m = (sy / dym) if iy > 0 else 0.0
                    ty_p = (sy / dyp) if iy < ny - 1 else 0.0
                tz_m = (sz / dzm) if iz > 0 else 0.0
                tz_p = (sz / dzp) if iz < nz - 1 else 0.0

                fs_m = 1.0 if (is_fs and ix > 0) else 0.0
                sp_mu = mu_max * sp * sz * inv_dxm_sp
                sp_sig = sig_max * sp * sz
                rb = 1.0 if ((ix + iy + iz) % 2 == 0) else 0.0

                metrics_flat[ix, iy, iz] = (
                    xi, yj, zk,
                    dxi, dyj, dzk,
                    tx_m, tx_p,
                    ty_m, ty_p,
                    tz_m, tz_p,
                    inv_2dx, inv_dxm_grad,
                    inv_2dy, inv_2dz,
                    c0, c1, c2, c3, cp1,
                    fs_m, inlet,
                    sp_mu, sp_sig,
                    cw, rb, fs_col,
                )

    fs_map = np.array([f * nz + (nz - 1) for f in range(nx * ny)], dtype=np.int32)
    return {
        "dims": (nx, ny, nz),
        "xc": xc,
        "yc": yc,
        "zc": zc,
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "cut_indices": cut_indices,
        "fs_map": fs_map,
        "metrics_flat": metrics_flat.reshape(-1),
    }


def pack_wave_ib_forces_input(
    grid: dict,
    flow: dict,
    brick: dict,
    demi_off: float = 0.0,
    pivot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    cg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    trim_rad: float = 0.0,
):
    """Packs binary f64 input vector matching `wave_ib_forces_f64` parameter order."""
    nx, ny, nz = grid["dims"]
    vals = []
    vals.extend(grid["metrics_flat"].tolist())
    vals.extend([float(int(i)) for i in grid["fs_map"]])
    vals.extend([float(nx), float(ny), float(nz)])
    vals.extend([
        flow["uInf"],
        flow["g"],
        flow["rho"],
        flow["symFactor"],
        flow["epsScale"],
        flow["aMin"],
        flow["diagReg"],
        float(flow["bicgMaxIt"]),
        flow["bicgTol"],
    ])
    vals.extend(brick["pool_f64"].tolist())
    vals.extend([float(int(s)) for s in brick["slots"]])
    vals.extend(brick["coarse_f64"].tolist())
    fnx, fny, fnz = brick["fine_dims"]
    bdx, bdy, bdz = brick["block_dims"]
    cnx, cny, cnz = brick["coarse_dims"]
    vals.extend([
        float(fnx), float(fny), float(fnz),
        float(brick["block_size"]),
        float(bdx), float(bdy), float(bdz),
        float(cnx), float(cny), float(cnz),
        float(brick["sym_axis"]),
    ])
    vals.extend(list(brick["fine_origin"]))
    vals.extend(list(brick["fine_spacing"]))
    vals.extend(list(brick["coarse_origin"]))
    vals.extend(list(brick["coarse_spacing"]))
    vals.append(float(brick["sym_value"]))
    # SdfPose: cg(3), pivot(3), quat(4), demihullOffset(1)
    q_w = math.cos(0.5 * trim_rad)
    q_y = math.sin(0.5 * trim_rad)
    vals.extend([
        float(cg[0]), float(cg[1]), float(cg[2]),
        float(pivot[0]), float(pivot[1]), float(pivot[2]),
        q_w, 0.0, q_y, 0.0,
        float(demi_off),
    ])
    dims = {
        "N": nx * ny * nz,
        "NF": nx * ny,
        "P": len(brick["pool_f64"]),
        "S": len(brick["slots"]),
        "C": len(brick["coarse_f64"]),
    }
    return vals, dims


def load_reference_brick(bricks_dir: str, name: str):
    """Loads a baked PR #12 format-v2 brick (`<bricks_dir>/<name>.{json,blocks.bin,pool.bin,coarse.bin}`),
    returning `(brick_dict, reference_meta)` or `(None, None)` if not present."""
    base = os.path.join(bricks_dir, name)
    json_path = f"{base}.json"
    if not os.path.isfile(json_path):
        return None, None
    brick = read_two_level_brick_laminate(base)
    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return brick, meta.get("reference", {})


def bake_wigley_two_level(L: float, B: float, T: float):
    hull_fn = lambda x, y, z: analytic_wigley_phi_body(x, y, z, L, B, T, 0.15 * L, 0.0)
    # Fine grid resolves beam & draft cleanly; sparse blocks keep only hull surface band
    fnx = 41
    fny = 13
    fnz = 17
    f_ox, f_oy, f_oz = -0.58 * L, 0.0, -1.25 * T
    f_hx = (1.16 * L) / (fnx - 1)
    f_hy = (0.75 * B + 0.04 * L) / (fny - 1)
    f_hz = (1.25 * T + 0.14 * L) / (fnz - 1)

    cnx, cny, cnz = 13, 7, 7
    c_ox, c_oy, c_oz = -0.8 * L, 0.0, -1.8 * T
    c_hx = (1.6 * L) / (cnx - 1)
    c_hy = (1.2 * B + 0.25 * L) / (cny - 1)
    c_hz = (1.8 * T + 0.30 * L) / (cnz - 1)

    return build_two_level_brick_py(
        exact_fn=hull_fn,
        fine_dims=(fnx, fny, fnz),
        fine_origin=(f_ox, f_oy, f_oz),
        fine_spacing=(f_hx, f_hy, f_hz),
        coarse_dims=(cnx, cny, cnz),
        coarse_origin=(c_ox, c_oy, c_oz),
        coarse_spacing=(c_hx, c_hy, c_hz),
        block_size=4,
        band=0.05 * L,
        sym_axis=1,
        sym_value=0.0,
    )


def compute_waterplane_stiffness(stations_m, levels_m, half_breadths_m, rho: float = 1025.0, g: float = 9.80665):
    """Computes exact waterplane center of flotation `x_lcf` and hydrostatic stiffness `(kHeave, kPitch, kCross=0)` about `x_lcf`."""
    st = np.asarray(stations_m, dtype=np.float64)
    lv = np.asarray(levels_m, dtype=np.float64)
    hb = np.asarray(half_breadths_m, dtype=np.float64)
    trap = getattr(np, "trapezoid", None) or np.trapz
    k = int(np.searchsorted(lv, 0.0))
    if k <= 0:
        y_wl = hb[:, 0]
    elif k >= len(lv):
        y_wl = hb[:, -1]
    else:
        t = (0.0 - lv[k - 1]) / max(lv[k] - lv[k - 1], 1e-12)
        y_wl = (1.0 - t) * hb[:, k - 1] + t * hb[:, k]
    awp = float(2.0 * trap(y_wl, st))
    x_lcf = float(2.0 * trap(st * y_wl, st) / max(awp, 1e-12))
    xr = st - x_lcf
    i_l = float(2.0 * trap(xr * xr * y_wl, st))
    return x_lcf, rho * g * awp, rho * g * i_l, 0.0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Validate lam_wave_ib against Michell, Kajitani, Catamaran, NPL 4b, Athena 5365, Series 64 5s, and 2-DOF equilibrium."
    )
    ap.add_argument("--backend", default="c", choices=["c", "metal"], help="Compiled backend (default: c)")
    ap.add_argument(
        "--only",
        default="michell,kajitani,cat,npl4b,athena,series64,eq",
        help="Comma-separated benchmarks: michell,kajitani,cat,npl4b,athena,series64,eq (default: all)",
    )
    ap.add_argument(
        "--bricks-dir",
        default=os.path.join(ROOT, "validation", "bricks"),
        help="Directory containing baked format-v2 reference bricks (default: validation/bricks)",
    )
    ap.add_argument(
        "--skip-missing-bricks",
        action="store_true",
        help="Skip benchmarks 4-7 if their baked bricks are absent (otherwise missing bricks fail validation)",
    )
    args = ap.parse_args()
    valid_benches = {"michell", "kajitani", "cat", "npl4b", "athena", "series64", "eq"}
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    unknown = only - valid_benches
    if unknown:
        raise ValueError(f"Unknown --only benchmark(s): {sorted(unknown)}; valid: {sorted(valid_benches)}")

    baselines = json.load(open(os.path.join(ROOT, "validation", "baselines.json")))
    w1_gates = baselines["future_phase_gates"]["W1_wave_ib"]
    w1_numeric = {k: v for k, v in w1_gates.items() if not k.startswith("_")}
    print(f"Enforced W1_wave_ib gates from validation/baselines.json: {json.dumps(w1_numeric)}")

    lam_bin = find_lam_bin(ROOT)
    rho = 1025.0
    g = 9.80665
    failures: list[str] = []
    skipped: list[str] = []

    with tempfile.TemporaryDirectory(prefix="wave_ib_val_") as work_dir:
        kdir = os.path.join(work_dir, "wave_ib_forces")
        compile_kernel(
            lam_bin,
            os.path.join(ROOT, "archive", "lam_wave_ib", "wave_ib.lay"),
            "wave_ib_forces_f64",
            kdir,
            dims="",
            io_dtype="f64",
            allow_cli_dims=True,
            build_metal=(args.backend == "metal"),
        )
        bin_path = os.path.join(kdir, "bench_metal" if args.backend == "metal" else "bench_c")

        def run_forces(grid, flow, brick, demi_off=0.0, pivot=(0.0, 0.0, 0.0), cg=(0.0, 0.0, 0.0), trim_rad=0.0):
            vals, dims = pack_wave_ib_forces_input(
                grid, flow, brick, demi_off=demi_off, pivot=pivot, cg=cg, trim_rad=trim_rad
            )
            in_b = os.path.join(kdir, "in.bin")
            out_b = os.path.join(kdir, "out.bin")
            write_f64(in_b, vals)
            cmd = [bin_path, in_b, out_b, "1"] + [f"{k}={v}" for k, v in dims.items()]
            t0 = time.perf_counter()
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            ms = (time.perf_counter() - t0) * 1000.0
            flt = parse_fault(res.stdout, res.stderr, "wave_ib_forces_f64")
            out = read_f64(out_b)
            return out[0], out[1], out[2], out[3], flt, ms

        if "michell" in only:
            gate_rp = float(w1_gates["michell_rp_rel"])
            gate_rw = float(w1_gates["michell_rw_rel"])
            brick, ref = load_reference_brick(args.bricks_dir, "wigley_thin_michell")
            if brick is not None:
                L, B, T = float(ref["L_m"]), float(ref["B_m"]), float(ref["T_m"])
                src_tag = f"baked {args.bricks_dir}/wigley_thin_michell"
            else:
                L, B, T = 2.5, 0.05, 0.15625
                brick = bake_wigley_two_level(L, B, T)
                src_tag = "on-the-fly analytic Wigley"
            print(f"=== Benchmark 1: Thin Wigley (B/L={B/L:.3f}, L={L} m, T={T} m) vs Exact Michell [{src_tag}] (gates: Rp <= {gate_rp:.1%}, Rw <= {gate_rw:.1%}) ===")
            print(f"  Brick: fine={brick['fine_dims']}, active={int(np.sum(brick['slots']>=0))}/{len(brick['slots'])}, pool={len(brick['pool_f64'])}")
            for fn in [0.36, 0.40, 0.45, 0.50]:
                U = fn * math.sqrt(g * L)
                grid = build_wave_ib_grid(L, B, T, U, g=g, dx_core=0.026 * L, dy_core=0.0032 * L, dz_core=0.0105 * L)
                flow = dict(
                    uInf=U, g=g, rho=rho, symFactor=2.0,
                    epsScale=0.55, aMin=1e-5, diagReg=0.0,
                    bicgTol=1e-7, bicgMaxIt=1200,
                )
                rw, rp, fz, my, flt, ms = run_forces(grid, flow, brick)
                rw_michell = exact_michell_wigley(L, B, T, U, rho=rho, g=g)
                rel_w = (rw - rw_michell) / rw_michell
                rel_p = (rp - rw_michell) / rw_michell
                pt_ok = (
                    flt == 0
                    and all(math.isfinite(v) for v in (rw, rp, fz, my))
                    and rw > 0.0
                    and rp > 0.0
                    and fz < 0.0
                    and abs(rel_p) <= gate_rp
                    and abs(rel_w) <= gate_rw
                )
                status = "PASS" if pt_ok else "FAIL"
                print(
                    f"  [{status}] Fn={fn:.2f} grid={grid['dims']} (N={int(np.prod(grid['dims']))}): "
                    f"R_W={rw:.4f} ({rel_w*100:+.1f}%)  R_p={rp:.4f} ({rel_p*100:+.1f}%)  Michell={rw_michell:.4f} N  "
                    f"Fz={fz:+.2f} N  My={my:+.2f} Nm  fault=0x{flt:x}  {ms:.0f} ms"
                )
                if not pt_ok:
                    failures.append(
                        f"michell Fn={fn:.2f}: R_W err={rel_w:+.1%} (gate <= {gate_rw:.1%}), "
                        f"R_p err={rel_p:+.1%} (gate <= {gate_rp:.1%}), fault=0x{flt:x}"
                    )

        if "kajitani" in only:
            gate_cw = float(w1_gates["wigley_kajitani_cw_rel"])
            brick, ref = load_reference_brick(args.bricks_dir, "wigley_kajitani")
            if brick is not None:
                L, B, T = float(ref["L_m"]), float(ref["B_m"]), float(ref["T_m"])
                src_tag = f"baked {args.bricks_dir}/wigley_kajitani"
            else:
                L, B, T = 2.5, 0.25, 0.15625
                brick = bake_wigley_two_level(L, B, T)
                src_tag = "on-the-fly analytic Wigley"
            print(f"\n=== Benchmark 2: Standard Kajitani (1983) Wigley (L={L} m, B={B} m, T={T} m) [{src_tag}] (gates: Cw_Rp & Cw_Rw <= {gate_cw:.1%} vs EFD) ===")
            print(f"  Brick: fine={brick['fine_dims']}, active={int(np.sum(brick['slots']>=0))}/{len(brick['slots'])}, pool={len(brick['pool_f64'])}")
            S_w = 0.9293 * (L / 2.5) ** 2
            lit = json.load(open(os.path.join(ROOT, "validation", "literature", "literature_validation.json")))
            kaj_pts = {p["Fn"]: p["Cnorm_ref_e3"] for p in lit["wigley_kajitani_1983"]["points"]}
            cp_by_fn: dict[float, float] = {}
            for fn in [0.316, 0.354, 0.408]:
                U = fn * math.sqrt(g * L)
                grid = build_wave_ib_grid(L, B, T, U, g=g, dx_core=0.030 * L, dy_core=0.013 * L, dz_core=0.0105 * L)
                flow = dict(
                    uInf=U, g=g, rho=rho, symFactor=2.0,
                    epsScale=0.55, aMin=1e-5, diagReg=0.0,
                    bicgTol=1e-7, bicgMaxIt=1200,
                )
                rw, rp, fz, my, flt, ms = run_forces(grid, flow, brick)
                cw_e3 = rw / (0.5 * rho * U * U * S_w) * 1e3
                cp_e3 = rp / (0.5 * rho * U * U * S_w) * 1e3
                cp_by_fn[fn] = cp_e3
                rw_michell = exact_michell_wigley(L, B, T, U, rho=rho, g=g)
                cw_m_e3 = rw_michell / (0.5 * rho * U * U * S_w) * 1e3
                cw_efd_e3 = kaj_pts[fn]
                rel_cw = (cw_e3 - cw_efd_e3) / cw_efd_e3
                rel_cp = (cp_e3 - cw_efd_e3) / cw_efd_e3
                pt_ok = (
                    flt == 0
                    and all(math.isfinite(v) for v in (rw, rp, fz, my))
                    and cw_e3 > 0.0
                    and cp_e3 > 0.0
                    and abs(rel_cp) <= gate_cw
                    and abs(rel_cw) <= gate_cw
                )
                status = "PASS" if pt_ok else "FAIL"
                print(
                    f"  [{status}] Fn={fn:.3f} grid={grid['dims']} (N={int(np.prod(grid['dims']))}): "
                    f"Cw_Rw={cw_e3:.3f} ({rel_cw*100:+.1f}%)  Cw_Rp={cp_e3:.3f} ({rel_cp*100:+.1f}%)  "
                    f"Michell={cw_m_e3:.3f}  Kajitani_EFD={cw_efd_e3:.3f}  fault=0x{flt:x}  {ms:.0f} ms"
                )
                if not pt_ok:
                    failures.append(
                        f"kajitani Fn={fn:.3f}: Cw_Rw={cw_e3:.3f} ({rel_cw:+.1%}), Cw_Rp={cp_e3:.3f} ({rel_cp:+.1%}) "
                        f"vs EFD {cw_efd_e3:.3f} (gate <= {gate_cw:.1%}), fault=0x{flt:x}"
                    )
            if cp_by_fn.get(0.408, 0.0) <= cp_by_fn.get(0.316, 0.0):
                failures.append(f"kajitani hump ordering failed: Cw_Rp(0.408)={cp_by_fn.get(0.408):.3f} <= Cw_Rp(0.316)={cp_by_fn.get(0.316):.3f}")

        if "cat" in only:
            brick, ref = load_reference_brick(args.bricks_dir, "wigley_catamaran")
            if brick is not None:
                L, B, T = float(ref["L_m"]), float(ref["B_m"]), float(ref["T_m"])
                src_tag = f"baked {args.bricks_dir}/wigley_catamaran"
            else:
                L, B, T = 2.5, 0.25, 0.15625
                brick = bake_wigley_two_level(L, B, T)
                src_tag = "on-the-fly analytic Wigley"
            print(f"\n=== Benchmark 3: Wigley Catamaran Wave Interference tau(S/L, Fn=0.45, L={L} m) [{src_tag}] ===")
            U = 0.45 * math.sqrt(g * L)
            flow = dict(
                uInf=U, g=g, rho=rho, symFactor=2.0,
                epsScale=0.55, aMin=1e-5, diagReg=0.0,
                bicgTol=1e-7, bicgMaxIt=1200,
            )
            g_mono = build_wave_ib_grid(L, B, T, U, g=g, demi_off=0.0, dx_core=0.036 * L, dy_core=0.016 * L, dz_core=0.012 * L)
            rw_mono, rp_mono, _, _, flt_m, ms_m = run_forces(g_mono, flow, brick, demi_off=0.0)
            mono_ok = flt_m == 0 and math.isfinite(rw_mono) and math.isfinite(rp_mono) and rw_mono > 0.0 and rp_mono > 0.0
            print(f"  [{'PASS' if mono_ok else 'FAIL'}] Monohull (demi=0):    R_W={rw_mono:.3f} N  R_p={rp_mono:.3f} N  fault=0x{flt_m:x}  {ms_m:.0f} ms")
            if not mono_ok:
                failures.append(f"cat monohull: R_W={rw_mono:.3f}, R_p={rp_mono:.3f}, fault=0x{flt_m:x}")
            taus_w: dict[float, float] = {}
            taus_p: dict[float, float] = {}
            for s_over_l in [0.25, 0.35, 0.50]:
                demi = 0.5 * s_over_l * L
                g_cat = build_wave_ib_grid(L, B, T, U, g=g, demi_off=demi, dx_core=0.036 * L, dy_core=0.016 * L, dz_core=0.012 * L)
                rw_cat, rp_cat, _, _, flt_c, ms_c = run_forces(g_cat, flow, brick, demi_off=demi)
                tau = rw_cat / (2.0 * rw_mono) if rw_mono > 1e-12 else 0.0
                tau_p = rp_cat / (2.0 * rp_mono) if abs(rp_mono) > 1e-12 else 0.0
                taus_w[s_over_l] = tau
                taus_p[s_over_l] = tau_p
                pt_ok = flt_c == 0 and math.isfinite(tau) and math.isfinite(tau_p) and tau > 0.5 and tau_p > 0.5
                print(
                    f"  [{'PASS' if pt_ok else 'FAIL'}] Catamaran S/L={s_over_l:.2f} (demi={demi:.3f} m): "
                    f"R_W={rw_cat:.3f} N (tau={tau:.3f})  R_p={rp_cat:.3f} N (tau_p={tau_p:.3f})  fault=0x{flt_c:x}  {ms_c:.0f} ms"
                )
                if not pt_ok:
                    failures.append(f"cat S/L={s_over_l:.2f}: tau={tau:.3f}, tau_p={tau_p:.3f}, fault=0x{flt_c:x}")
            decay_ok = (taus_w[0.25] > taus_w[0.35] > taus_w[0.50] > 1.0) and (taus_p[0.25] > taus_p[0.35] > taus_p[0.50] > 1.0)
            print(f"  [{'PASS' if decay_ok else 'FAIL'}] Catamaran interference decay: tau_W={taus_w[0.25]:.3f}>{taus_w[0.35]:.3f}>{taus_w[0.50]:.3f}>1.0, tau_p={taus_p[0.25]:.3f}>{taus_p[0.35]:.3f}>{taus_p[0.50]:.3f}>1.0")
            if not decay_ok:
                failures.append(f"cat monotonic interference decay failed: tau_W={taus_w}, tau_p={taus_p}")

        if "npl4b" in only:
            gate_tau = float(w1_gates["npl4b_catamaran_tau_rel"])
            brick, ref = load_reference_brick(args.bricks_dir, "npl4b")
            if brick is None:
                msg = f"npl4b: missing baked brick {args.bricks_dir}/npl4b.json (run scripts/bake_reference_bricks.py)"
                if args.skip_missing_bricks:
                    print(f"\n=== Benchmark 4: NPL 4b [SKIPPED via --skip-missing-bricks: {msg}] ===")
                    skipped.append(msg)
                else:
                    print(f"\n=== Benchmark 4: NPL 4b [FAIL: {msg}] ===")
                    failures.append(msg)
            else:
                L, B, T = float(ref["L_m"]), float(ref["B_m"]), float(ref["T_m"])
                npl = json.load(open(os.path.join(ROOT, "validation", "literature", "southampton_npl_r71.json")))
                S_mono = float(npl["models"]["4b"]["area_m2"])
                cwp_map = {(r["config"], r["Fn"]): r["CWP_e3"] for r in npl["records"] if r["model"] == "4b"}
                fn = 0.50
                U = fn * math.sqrt(g * L)
                print(f"\n=== Benchmark 4: Southampton NPL 4b Mono + Catamaran (L={L} m, Fn={fn:.2f}) [baked npl4b] (gate: tau <= {gate_tau:.1%} vs EFD) ===")
                print(f"  Brick: fine={brick['fine_dims']}, active={int(np.sum(brick['slots']>=0))}/{len(brick['slots'])}, pool={len(brick['pool_f64'])}")
                flow = dict(
                    uInf=U, g=g, rho=rho, symFactor=2.0,
                    epsScale=0.55, aMin=1e-5, diagReg=0.0,
                    bicgTol=1e-7, bicgMaxIt=1200,
                )
                g_mono = build_wave_ib_grid(L, B, T, U, g=g, demi_off=0.0, dx_core=0.036 * L, dy_core=0.016 * L, dz_core=0.012 * L)
                rw_mono, _, _, _, flt_m, ms_m = run_forces(g_mono, flow, brick, demi_off=0.0)
                cwp_m = rw_mono / (0.5 * rho * U * U * S_mono) * 1e3
                mono_ok = flt_m == 0 and math.isfinite(rw_mono) and rw_mono > 0.0
                print(
                    f"  [{'PASS' if mono_ok else 'FAIL'}] mono    grid={g_mono['dims']}: Cw*1e3={cwp_m:.3f}  EFD_CWP={cwp_map[('mono', fn)]:.3f}  "
                    f"R_W={rw_mono:.3f} N  fault=0x{flt_m:x}  {ms_m:.0f} ms"
                )
                if not mono_ok:
                    failures.append(f"npl4b mono: R_W={rw_mono:.3f}, fault=0x{flt_m:x}")
                for cfg_name, s_over_l in [("s0.2", 0.20), ("s0.3", 0.30), ("s0.4", 0.40), ("s0.5", 0.50)]:
                    demi = 0.5 * s_over_l * L
                    g_cat = build_wave_ib_grid(L, B, T, U, g=g, demi_off=demi, dx_core=0.036 * L, dy_core=0.016 * L, dz_core=0.012 * L)
                    rw_cat, _, _, _, flt_c, ms_c = run_forces(g_cat, flow, brick, demi_off=demi)
                    cwp_c = rw_cat / (0.5 * rho * U * U * (2.0 * S_mono)) * 1e3
                    tau = rw_cat / (2.0 * rw_mono) if rw_mono > 1e-12 else 0.0
                    tau_efd = cwp_map[(cfg_name, fn)] / cwp_map[("mono", fn)]
                    rel_tau = abs(tau - tau_efd) / tau_efd
                    pt_ok = flt_c == 0 and math.isfinite(tau) and tau > 1.0 and rel_tau <= gate_tau
                    print(
                        f"  [{'PASS' if pt_ok else 'FAIL'}] {cfg_name:7s} grid={g_cat['dims']}: Cw*1e3={cwp_c:.3f}  EFD_CWP={cwp_map[(cfg_name, fn)]:.3f}  "
                        f"tau={tau:.3f} (EFD {tau_efd:.3f}, err={rel_tau:.1%})  fault=0x{flt_c:x}  {ms_c:.0f} ms"
                    )
                    if not pt_ok:
                        failures.append(f"npl4b {cfg_name}: tau={tau:.3f} vs EFD {tau_efd:.3f} (rel={rel_tau:.1%} > {gate_tau:.1%}), fault=0x{flt_c:x}")

        if "athena" in only:
            gate_cwp = float(w1_gates["athena_cwp_rel"])
            brick, ref = load_reference_brick(args.bricks_dir, "athena_5365")
            if brick is None:
                msg = f"athena: missing baked brick {args.bricks_dir}/athena_5365.json (run scripts/bake_reference_bricks.py)"
                if args.skip_missing_bricks:
                    print(f"\n=== Benchmark 5: Athena 5365 [SKIPPED via --skip-missing-bricks: {msg}] ===")
                    skipped.append(msg)
                else:
                    print(f"\n=== Benchmark 5: Athena 5365 [FAIL: {msg}] ===")
                    failures.append(msg)
            else:
                ath = json.load(open(os.path.join(ROOT, "validation", "literature", "athena_5365.json")))
                L, B, T, S_w = float(ath["Lpp_m"]), float(ath["Bmax_m"]), float(ath["H_m"]), float(ath["S_m2"])
                # Athena brick origin is at FP (x=0, bow), transom at x=Lpp -> pivot=(0.5*L, 0, 0) centers hull at [-L/2, +L/2].
                pivot = (0.5 * L, 0.0, 0.0)
                cwp_map = {r["Fn"]: r["CWP_fixed_e3"] for r in ath["resistance_and_attitude"] if r.get("CWP_fixed_e3") is not None}
                print(f"\n=== Benchmark 5: R/V Athena Model 5365 Fixed-Attitude CWP (Lpp={L} m, transom) [baked athena_5365] (gate: Cw_Rp <= {gate_cwp:.1%} vs EFD) ===")
                print(f"  Brick: fine={brick['fine_dims']}, active={int(np.sum(brick['slots']>=0))}/{len(brick['slots'])}, pool={len(brick['pool_f64'])}")
                for fn in [0.41, 0.48, 0.65]:
                    U = fn * math.sqrt(g * L)
                    grid = build_wave_ib_grid(L, B, T, U, g=g, dx_core=0.036 * L, dy_core=0.018 * L, dz_core=0.011 * L)
                    flow = dict(
                        uInf=U, g=g, rho=rho, symFactor=2.0,
                        epsScale=0.55, aMin=1e-5, diagReg=0.0,
                        bicgTol=1e-7, bicgMaxIt=1200,
                    )
                    rw, rp, fz, my, flt, ms = run_forces(grid, flow, brick, pivot=pivot)
                    cwp = rw / (0.5 * rho * U * U * S_w) * 1e3
                    cp = rp / (0.5 * rho * U * U * S_w) * 1e3
                    efd = cwp_map[fn]
                    rel_cp = abs(cp - efd) / efd
                    pt_ok = flt == 0 and all(math.isfinite(v) for v in (rw, rp, fz, my)) and cp > 0.0 and rel_cp <= gate_cwp
                    print(
                        f"  [{'PASS' if pt_ok else 'FAIL'}] Fn={fn:.2f} grid={grid['dims']}: Cw_Rw={cwp:.3f}  Cw_Rp={cp:.3f} ({rel_cp:.1%} vs EFD)  "
                        f"EFD_CWP_fixed={efd:.3f}  Fz={fz:+.1f} N  My={my:+.1f} Nm  fault=0x{flt:x}  {ms:.0f} ms"
                    )
                    if not pt_ok:
                        failures.append(f"athena Fn={fn:.2f}: Cw_Rp={cp:.3f} vs EFD {efd:.3f} (rel={rel_cp:.1%} > {gate_cwp:.1%}), fault=0x{flt:x}")

        if "series64" in only:
            brick, ref = load_reference_brick(args.bricks_dir, "series64_5s")
            if brick is None:
                msg = f"series64: missing baked brick {args.bricks_dir}/series64_5s.json (run scripts/bake_reference_bricks.py)"
                if args.skip_missing_bricks:
                    print(f"\n=== Benchmark 6: Series 64 5s [SKIPPED via --skip-missing-bricks: {msg}] ===")
                    skipped.append(msg)
                else:
                    print(f"\n=== Benchmark 6: Series 64 5s [FAIL: {msg}] ===")
                    failures.append(msg)
            else:
                s64 = json.load(open(os.path.join(ROOT, "validation", "literature", "series64_5s.json")))
                L, B, T, S_w = float(s64["L_m"]), float(s64["B_m"]), float(s64["T_m"]), float(s64["S_m2"])
                # Series 64 brick origin is at FP (x=0, bow) -> pivot=(0.5*L, 0, 0) centers hull at [-L/2, +L/2].
                pivot = (0.5 * L, 0.0, 0.0)
                print(f"\n=== Benchmark 6: Series 64 Model 5s Mono + Catamaran (L={L} m, Fn=0.50) [baked series64_5s] ===")
                print(f"  Brick: fine={brick['fine_dims']}, active={int(np.sum(brick['slots']>=0))}/{len(brick['slots'])}, pool={len(brick['pool_f64'])}")
                fn = 0.50
                U = fn * math.sqrt(g * L)
                flow = dict(
                    uInf=U, g=g, rho=rho, symFactor=2.0,
                    epsScale=0.55, aMin=1e-5, diagReg=0.0,
                    bicgTol=1e-7, bicgMaxIt=1200,
                )
                g_mono = build_wave_ib_grid(L, B, T, U, g=g, demi_off=0.0, dx_core=0.036 * L, dy_core=0.015 * L, dz_core=0.011 * L)
                rw_mono, rp_mono, fz_m, my_m, flt_m, ms_m = run_forces(g_mono, flow, brick, demi_off=0.0, pivot=pivot)
                cw_m = rw_mono / (0.5 * rho * U * U * S_w) * 1e3
                mono_ok = flt_m == 0 and all(math.isfinite(v) for v in (rw_mono, rp_mono, fz_m, my_m)) and rw_mono > 0.0
                print(
                    f"  [{'PASS' if mono_ok else 'FAIL'}] mono    grid={g_mono['dims']}: Cw*1e3={cw_m:.3f}  R_W={rw_mono:.3f} N  "
                    f"Fz={fz_m:+.2f} N  My={my_m:+.2f} Nm  fault=0x{flt_m:x}  {ms_m:.0f} ms"
                )
                if not mono_ok:
                    failures.append(f"series64 mono: R_W={rw_mono:.3f}, fault=0x{flt_m:x}")
                s64_taus: dict[float, float] = {}
                for s_over_l in [0.20, 0.30, 0.40]:
                    demi = 0.5 * s_over_l * L
                    g_cat = build_wave_ib_grid(L, B, T, U, g=g, demi_off=demi, dx_core=0.036 * L, dy_core=0.015 * L, dz_core=0.011 * L)
                    rw_cat, rp_cat, fz_c, my_c, flt_c, ms_c = run_forces(g_cat, flow, brick, demi_off=demi, pivot=pivot)
                    tau = rw_cat / (2.0 * rw_mono) if rw_mono > 1e-12 else 0.0
                    s64_taus[s_over_l] = tau
                    pt_ok = flt_c == 0 and math.isfinite(tau) and tau > 0.5
                    print(
                        f"  [{'PASS' if pt_ok else 'FAIL'}] S/L={s_over_l:.2f} grid={g_cat['dims']}: R_W={rw_cat:.3f} N  tau={tau:.3f}  "
                        f"Fz={fz_c:+.2f} N  My={my_c:+.2f} Nm  fault=0x{flt_c:x}  {ms_c:.0f} ms"
                    )
                    if not pt_ok:
                        failures.append(f"series64 S/L={s_over_l:.2f}: tau={tau:.3f}, fault=0x{flt_c:x}")
                if not (s64_taus[0.20] > s64_taus[0.40] and s64_taus[0.20] > 1.0):
                    failures.append(f"series64 catamaran interference ordering failed: {s64_taus}")

        if "eq" in only:
            gate_ath_trim = float(w1_gates["athena_trim_deg"])
            gate_s64_trim = float(w1_gates["series64_trim_deg"])
            bk_ath, _ = load_reference_brick(args.bricks_dir, "athena_5365")
            bk_s64, _ = load_reference_brick(args.bricks_dir, "series64_5s")
            if bk_ath is None:
                msg = f"eq/athena: missing baked brick {args.bricks_dir}/athena_5365.json (run scripts/bake_reference_bricks.py)"
                if args.skip_missing_bricks:
                    print(f"\n=== Benchmark 7a: Athena 5365 2-DOF Eq [SKIPPED via --skip-missing-bricks: {msg}] ===")
                    skipped.append(msg)
                else:
                    print(f"\n=== Benchmark 7a: Athena 5365 2-DOF Eq [FAIL: {msg}] ===")
                    failures.append(msg)
            if bk_s64 is None:
                msg = f"eq/series64: missing baked brick {args.bricks_dir}/series64_5s.json (run scripts/bake_reference_bricks.py)"
                if args.skip_missing_bricks:
                    print(f"\n=== Benchmark 7b: Series 64 5s 2-DOF Eq [SKIPPED via --skip-missing-bricks: {msg}] ===")
                    skipped.append(msg)
                else:
                    print(f"\n=== Benchmark 7b: Series 64 5s 2-DOF Eq [FAIL: {msg}] ===")
                    failures.append(msg)

            if bk_ath is not None or bk_s64 is not None:
                eq_dir = os.path.join(work_dir, "wave_ib_eq")
                compile_kernel(
                    lam_bin,
                    os.path.join(ROOT, "archive", "lam_wave_ib", "wave_ib.lay"),
                    "wave_ib_equilibrium_f64",
                    eq_dir,
                    dims="",
                    io_dtype="f64",
                    allow_cli_dims=True,
                    build_metal=(args.backend == "metal"),
                )
                eq_bin = os.path.join(eq_dir, "bench_metal" if args.backend == "metal" else "bench_c")

                def run_eq(grid, flow, brick, eq_cfg, eq_tol=1e-4, demi_off=0.0, pivot=(0.0, 0.0, 0.0), cg0=(0.0, 0.0, 0.0)):
                    vals, dims = pack_wave_ib_forces_input(grid, flow, brick, demi_off=demi_off, pivot=pivot, cg=cg0)
                    vals.extend([
                        eq_cfg["kHeave"], eq_cfg["kPitch"], eq_cfg["kCross"],
                        eq_cfg["sink0"], eq_cfg["trim0"], float(eq_cfg["eqMaxIt"]),
                        eq_tol,
                    ])
                    in_b = os.path.join(eq_dir, "in.bin")
                    out_b = os.path.join(eq_dir, "out.bin")
                    write_f64(in_b, vals)
                    cmd = [eq_bin, in_b, out_b, "1"] + [f"{k}={v}" for k, v in dims.items()]
                    t0 = time.perf_counter()
                    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
                    ms = (time.perf_counter() - t0) * 1000.0
                    flt = parse_fault(res.stdout, res.stderr, "wave_ib_equilibrium_f64")
                    out = read_f64(out_b)
                    return out[0], out[1], flt, ms

                # 7a. R/V Athena 5365 coupled 2-DOF equilibrium (pivoted at LCF so kCross == 0)
                if bk_ath is not None:
                    ath = json.load(open(os.path.join(ROOT, "validation", "literature", "athena_5365.json")))
                    L, B, T, S_w = float(ath["Lpp_m"]), float(ath["Bmax_m"]), float(ath["H_m"]), float(ath["S_m2"])
                    x_lcf, kH, kP, kC = compute_waterplane_stiffness(ath["stations_m"], ath["levels_m"], ath["half_breadths_m"], rho=rho, g=g)
                    cg0 = (x_lcf - 0.5 * L, 0.0, 0.0)
                    piv = (x_lcf, 0.0, 0.0)
                    att_map = {r["Fn"]: r for r in ath["resistance_and_attitude"]}
                    print(f"\n=== Benchmark 7a: R/V Athena 5365 Coupled 2-DOF Equilibrium (x_lcf={x_lcf:.3f}m, kH={kH:.0f}, kP={kP:.0f}, trim gate <= {gate_ath_trim:.2f} deg) ===")
                    for fn in [0.28, 0.41, 0.48]:
                        U = fn * math.sqrt(g * L)
                        grid = build_wave_ib_grid(L, B, T, U, g=g, dx_core=0.036 * L, dy_core=0.018 * L, dz_core=0.011 * L)
                        flow = dict(uInf=U, g=g, rho=rho, symFactor=2.0, epsScale=0.55, aMin=1e-5, diagReg=0.0, bicgTol=1e-5, bicgMaxIt=1200)
                        eq_cfg = dict(kHeave=kH, kPitch=kP, kCross=kC, sink0=0.0, trim0=0.0, eqMaxIt=20)
                        sink, trim, flt, ms = run_eq(grid, flow, bk_ath, eq_cfg, eq_tol=1e-3, pivot=piv, cg0=cg0)
                        rw, rp, _, _, flt_f, _ = run_forces(grid, flow, bk_ath, pivot=piv, cg=(cg0[0], 0.0, -sink), trim_rad=trim)
                        row = att_map[fn]
                        sink_mid = sink - (x_lcf - 0.5 * L) * math.sin(trim)
                        sink_efd_mm = -row["Cs_e2"] * 1e-2 * L * 1e3
                        trim_deg = math.degrees(trim)
                        trim_efd_deg = math.degrees(math.asin(row["Ctau_e2"] * 1e-2))
                        trim_err = abs(trim_deg - trim_efd_deg)
                        cw_eq = rw / (0.5 * rho * U * U * S_w) * 1e3
                        pt_ok = flt == 0 and flt_f == 0 and math.isfinite(sink) and math.isfinite(trim) and trim_err <= gate_ath_trim
                        print(
                            f"  [{'PASS' if pt_ok else 'FAIL'}] Fn={fn:.2f}: sink_mid={sink_mid*1e3:+6.2f} mm (EFD {sink_efd_mm:+6.2f} mm) | "
                            f"trim={trim_deg:+5.2f} deg (EFD {trim_efd_deg:+5.2f} deg, |err|={trim_err:.2f} deg) | "
                            f"Cw_eq={cw_eq:.3f} (EFD_fixed={row['CWP_fixed_e3']:.3f}) | fault=0x{flt:x}/0x{flt_f:x}  {ms:.0f} ms"
                        )
                        if not pt_ok:
                            failures.append(f"eq/athena Fn={fn:.2f}: |trim_err|={trim_err:.3f}deg > {gate_ath_trim:.2f}deg, fault=0x{flt:x}/0x{flt_f:x}")

                # 7b. Series 64 Model 5s coupled 2-DOF equilibrium (pivoted at LCF so kCross == 0)
                if bk_s64 is not None:
                    s64 = json.load(open(os.path.join(ROOT, "validation", "literature", "series64_5s.json")))
                    L, B, T, S_w = float(s64["L_m"]), float(s64["B_m"]), float(s64["T_m"]), float(s64["S_m2"])
                    x_lcf, kH, kP, kC = compute_waterplane_stiffness(s64["stations_m"], s64["levels_m"], s64["half_breadths_m"], rho=rho, g=g)
                    cg0 = (x_lcf - 0.5 * L, 0.0, 0.0)
                    piv = (x_lcf, 0.0, 0.0)
                    att64 = {r["Fn"]: r for r in s64["attitude_r106"]}
                    print(f"\n=== Benchmark 7b: Series 64 Model 5s Coupled 2-DOF Equilibrium (x_lcf={x_lcf:.3f}m, kH={kH:.1f}, kP={kP:.1f}, trim gate <= {gate_s64_trim:.2f} deg) ===")
                    for fn in [0.30, 0.45, 0.50]:
                        U = fn * math.sqrt(g * L)
                        grid = build_wave_ib_grid(L, B, T, U, g=g, dx_core=0.036 * L, dy_core=0.015 * L, dz_core=0.011 * L)
                        flow = dict(uInf=U, g=g, rho=rho, symFactor=2.0, epsScale=0.55, aMin=1e-5, diagReg=0.0, bicgTol=1e-5, bicgMaxIt=1200)
                        eq_cfg = dict(kHeave=kH, kPitch=kP, kCross=kC, sink0=0.0, trim0=0.0, eqMaxIt=20)
                        sink, trim, flt, ms = run_eq(grid, flow, bk_s64, eq_cfg, eq_tol=1e-3, pivot=piv, cg0=cg0)
                        rw, rp, _, _, flt_f, _ = run_forces(grid, flow, bk_s64, pivot=piv, cg=(cg0[0], 0.0, -sink), trim_rad=trim)
                        row = att64[fn]
                        sink_mid = sink - (x_lcf - 0.5 * L) * math.sin(trim)
                        sink_pct = (sink_mid / T) * 100.0
                        trim_deg = math.degrees(trim)
                        trim_err = abs(trim_deg - float(row["mono_trim"]))
                        cw_eq = rw / (0.5 * rho * U * U * S_w) * 1e3
                        pt_ok = flt == 0 and flt_f == 0 and math.isfinite(sink) and math.isfinite(trim) and trim_err <= gate_s64_trim
                        print(
                            f"  [{'PASS' if pt_ok else 'FAIL'}] Fn={fn:.2f}: sink_mid={sink_pct:+6.2f}%T (EFD {row['mono_sinkage']:+6.2f}%T) | "
                            f"trim={trim_deg:+5.2f} deg (EFD {row['mono_trim']:+5.2f} deg, |err|={trim_err:.2f} deg) | "
                            f"Cw_eq={cw_eq:.3f} | fault=0x{flt:x}/0x{flt_f:x}  {ms:.0f} ms"
                        )
                        if not pt_ok:
                            failures.append(f"eq/series64 Fn={fn:.2f}: |trim_err|={trim_err:.3f}deg > {gate_s64_trim:.2f}deg, fault=0x{flt:x}/0x{flt_f:x}")

    print("\n=== wave_ib Validation Summary ===")
    if skipped:
        print(f"Skipped ({len(skipped)}):")
        for s in skipped:
            print(f"  [SKIP] {s}")
    if failures:
        print(f"FAILED ({len(failures)} failure(s)):")
        for f in failures:
            print(f"  [FAIL] {f}")
        return 1
    print("ALL EXECUTED wave_ib VALIDATION GATES PASSED." + (f" ({len(skipped)} skipped)" if skipped else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
