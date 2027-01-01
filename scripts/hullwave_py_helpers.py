#!/usr/bin/env python3
"""
Shared pure-Python SDF brick, stretched grid, Fornberg stencil, Kelvin preconditioner,
and C99/Metal fixture-runner helpers for HullWave fixture generators and Python demos.

The M1, M2-M3 RK4, and M4 steady validation suites themselves run natively in Rust via
`lamx validate run hullwave_m1`, `hullwave_rk4`, and `hullwave_steady`
(`crates/lam-validate/src/hullwave_{m1,rk4,steady}.rs`).
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from hullwave_metal_common import (  # noqa: F401 (re-exported for callers)
    _make_kernel_unit_m,
    anderson_extrapolate,
    measure_heave_pitch_stiffness,
)
from lam_sim import compile_kernel
from sdf_brick_py import analytic_wigley_phi_body, build_two_level_brick_py

GRAV = 9.81
RHO = 1000.0

# HullWave sphere dipole benchmark constants (HullWave/test/helpers.jl)
A_RAD = 0.2
CENTER = np.array([0.0, 0.0, -0.4], dtype=np.float64)
H_DEPTH = 0.8
MU = np.array([0.3, -0.2, 0.25], dtype=np.float64) * (A_RAD ** 2)


def dipole_phi(pts: np.ndarray) -> np.ndarray:
    r = pts - CENTER
    R = np.maximum(np.linalg.norm(r, axis=-1), 1e-30)
    return np.sum(r * MU, axis=-1) / (R ** 3)


def dipole_grad(pts: np.ndarray) -> np.ndarray:
    r = pts - CENTER
    R = np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-30)
    mr = np.sum(r * MU, axis=-1, keepdims=True)
    return MU / (R ** 3) - 3.0 * mr * r / (R ** 5)


def bake_sphere_brick(fine_spacing: float = 0.005):
    r = A_RAD
    pad = 0.06
    lo = -r - pad
    hi = r + pad
    nx = int(math.ceil((hi - lo) / fine_spacing)) + 1
    ny = int(math.ceil((hi - 0.0) / fine_spacing)) + 1
    nz = nx
    ch = fine_spacing * 4.0
    cnx = int(math.ceil((hi - lo) / ch)) + 1
    cny = int(math.ceil((hi - 0.0) / ch)) + 1
    cnz = cnx

    def exact_sphere(x, y, z):
        return math.sqrt(x * x + y * y + z * z) - r

    return build_two_level_brick_py(
        exact_fn=exact_sphere,
        fine_dims=(nx, ny, nz),
        fine_origin=(lo, 0.0, lo),
        fine_spacing=(fine_spacing, fine_spacing, fine_spacing),
        coarse_dims=(cnx, cny, cnz),
        coarse_origin=(lo, 0.0, lo),
        coarse_spacing=(ch, ch, ch),
        block_size=8,
        band=0.05,
        sym_axis=1,
        sym_value=0.0,
    )


def bake_wigley_brick(L: float = 2.0, B: float = 0.2, T: float = 0.125, F: float = 0.1, fine_spacing: float = 0.01):
    pad = 0.10
    x0, x1 = -0.5 * L - pad, 0.5 * L + pad
    y0, y1 = 0.0, 0.5 * B + pad
    z0, z1 = -T - pad, F + pad
    nx = int(math.ceil((x1 - x0) / fine_spacing)) + 1
    ny = int(math.ceil((y1 - y0) / fine_spacing)) + 1
    nz = int(math.ceil((z1 - z0) / fine_spacing)) + 1
    ch = fine_spacing * 4.0
    cnx = int(math.ceil((x1 - x0) / ch)) + 1
    cny = int(math.ceil((y1 - y0) / ch)) + 1
    cnz = int(math.ceil((z1 - z0) / ch)) + 1

    def exact_wigley(x, y, z):
        return analytic_wigley_phi_body(x, y, z, L, B, T, F, 0.0)

    return build_two_level_brick_py(
        exact_fn=exact_wigley,
        fine_dims=(nx, ny, nz),
        fine_origin=(x0, y0, z0),
        fine_spacing=(fine_spacing, fine_spacing, fine_spacing),
        coarse_dims=(cnx, cny, cnz),
        coarse_origin=(x0, y0, z0),
        coarse_spacing=(ch, ch, ch),
        block_size=8,
        band=0.06,
        sym_axis=1,
        sym_value=0.0,
    )


def bake_dummy_far_brick():
    """Tiny valid two-level brick with phi = +10.0 everywhere (body-free waves, zero sub-quad cost)."""
    def far_phi(x, y, z):
        return 10.0

    return build_two_level_brick_py(
        exact_fn=far_phi,
        fine_dims=(5, 5, 5),
        fine_origin=(-1.0, 0.0, -1.0),
        fine_spacing=(0.5, 0.5, 0.5),
        coarse_dims=(3, 3, 3),
        coarse_origin=(-1.0, 0.0, -1.0),
        coarse_spacing=(1.0, 1.0, 1.0),
        block_size=4,
        band=0.1,
        sym_axis=1,
        sym_value=0.0,
    )


def stretched_nodes(a: float, b: float, delta: float, core: tuple[float, float], ratio: float = 1.06) -> np.ndarray:
    """Matches HullWave's `stretched_nodes` for stretched sigma-tank grids."""
    ca, cb = core
    nc = max(1, round((cb - ca) / delta))
    dc = (cb - ca) / nc
    xc = np.linspace(ca, cb, nc + 1)

    def grow(lout):
        if lout <= 0:
            return np.array([], dtype=np.float64)
        n = 1
        while dc * sum(ratio ** m for m in range(1, n + 1)) < lout:
            n += 1
        if dc * n >= lout:
            return np.linspace(lout / n, lout, n)
        lo, hi = 1.0, float(ratio)
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if dc * sum(mid ** m for m in range(1, n + 1)) - lout > 0:
                hi = mid
            else:
                lo = mid
        r = 0.5 * (lo + hi)
        s = np.cumsum([dc * (r ** m) for m in range(1, n + 1)])
        s[-1] = lout
        return s

    left = grow(ca - a)
    right = grow(b - cb)
    return np.concatenate([ca - left[::-1], xc, cb + right])


def sigma_nodes_stretched(nz: int, ratio: float = 1.05) -> np.ndarray:
    d = np.array([ratio ** m for m in range(nz)], dtype=np.float64)
    d /= d.sum()
    s = np.concatenate([[0.0], -np.cumsum(d)])
    s[-1] = -1.0
    return s[::-1]


def parse_runner_metrics(stdout: str, stderr: str, ctx: str) -> tuple[int, float, float]:
    m_f = re.search(r"fault=0x([0-9a-fA-F]+)", stdout)
    if m_f is None:
        raise RuntimeError(f"Missing fault=0x... in {ctx}:\nstdout:\n{stdout}\nstderr:\n{stderr}")
    flt = int(m_f.group(1), 16)
    m_w = re.search(r"([0-9.eE+-]+)\s*ms/iter", stdout)
    if m_w is None:
        m_w = re.search(r"wall_ms=([0-9.eE+-]+)", stdout)
    m_g = re.search(r"gpu=([0-9.eE+-]+)\s*ms", stdout)
    if m_g is None:
        m_g = re.search(r"gpu_ms=([0-9.eE+-]+)", stdout)
    wall_ms = float(m_w.group(1)) if m_w else 0.0
    gpu_ms = float(m_g.group(1)) if m_g else wall_ms
    return flt, wall_ms, gpu_ms


def pack_brick_meta(brick: dict, cg: tuple[float, float, float]) -> np.ndarray:
    """Packs SdfTwoLevelDims (11) + SdfTwoLevelGeom (13) + SdfPose (11) = 35 scalar values."""
    nx, ny, nz = brick["fine_dims"]
    bdx, bdy, bdz = brick["block_dims"]
    cnx, cny, cnz = brick["coarse_dims"]
    dims_vals = [
        nx, ny, nz, brick["block_size"],
        bdx, bdy, bdz,
        cnx, cny, cnz,
        brick["sym_axis"],
    ]
    geom_vals = [
        *brick["fine_origin"],
        *brick["fine_spacing"],
        *brick["coarse_origin"],
        *brick["coarse_spacing"],
        brick["sym_value"],
    ]
    pose_vals = [
        cg[0], cg[1], cg[2],
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
        0.0,
    ]
    return np.array(dims_vals + geom_vals + pose_vals, dtype=np.float64)


class KernelRunner:
    def __init__(self, lam_bin: str, corpus_lay: str, work_dir: str, dtype: str, backend: str):
        self.lam_bin = lam_bin
        self.corpus_lay = corpus_lay
        self.work_dir = work_dir
        self.dtype = dtype
        self.np_dtype = np.float32 if dtype == "f32" else np.float64
        self.backend = backend
        self._bins: dict[str, str] = {}

    def get_bin(self, entry: str) -> str:
        if entry not in self._bins:
            kdir = os.path.join(self.work_dir, f"{entry}_{self.backend}")
            compile_kernel(
                self.lam_bin,
                self.corpus_lay,
                entry,
                kdir,
                dims="",
                io_dtype=self.dtype,
                allow_cli_dims=True,
                build_metal=(self.backend == "metal"),
            )
            self._bins[entry] = os.path.join(kdir, "bench_metal" if self.backend == "metal" else "bench_c")
        return self._bins[entry]

    def run(
        self, entry: str, arrays: list[np.ndarray], dims: dict[str, int], reps: int = 1, allow_noconverge: bool = False
    ) -> tuple[np.ndarray, float, float, int]:
        bin_path = self.get_bin(entry)
        kdir = os.path.dirname(bin_path)
        in_b = os.path.join(kdir, "in.bin")
        out_b = os.path.join(kdir, "out.bin")
        flat = np.concatenate([np.asarray(a, dtype=self.np_dtype).ravel() for a in arrays])
        flat.tofile(in_b)
        cmd = [bin_path, in_b, out_b, str(reps)] + [f"{k}={v}" for k, v in dims.items()]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        flt, wall_ms, gpu_ms = parse_runner_metrics(res.stdout, res.stderr, entry)
        bad_flt = flt & ~0x10 if allow_noconverge else flt
        if bad_flt != 0:
            raise RuntimeError(f"{entry} returned fault=0x{flt:x}\n{res.stdout}\n{res.stderr}")
        out = np.fromfile(out_b, dtype=self.np_dtype)
        return out, wall_ms, gpu_ms, flt


def build_cutcell_rhs(
    x: np.ndarray, y: np.ndarray, sig: np.ndarray, eta: np.ndarray, h: float,
    cut_data: np.ndarray, phi_D: np.ndarray, g_hull_fn, wall_grad_fn=None,
) -> np.ndarray:
    """Builds RHS for Wall Treatment 1 from GPU-assembled HwCutCellData[N, 20]."""
    Nx, Ny, Nz = len(x), len(y), len(sig)
    D2 = eta + h
    X3 = np.broadcast_to(x[:, None, None], (Nx, Ny, Nz))
    Y3 = np.broadcast_to(y[None, :, None], (Nx, Ny, Nz))
    Z3 = -h + (sig[None, None, :] + 1.0) * D2[:, :, None]
    pts = np.stack([X3, Y3, Z3], axis=-1)

    xc = np.concatenate([[x[0]], 0.5 * (x[:-1] + x[1:]), [x[-1]]])
    yc = np.concatenate([[y[0]], 0.5 * (y[:-1] + y[1:]), [y[-1]]])
    sc = np.concatenate([[sig[0]], 0.5 * (sig[:-1] + sig[1:]), [sig[-1]]])
    wx, wy, ws = np.diff(xc), np.diff(yc), np.diff(sc)

    cd = cut_data.reshape(Nx, Ny, Nz, 20).astype(np.float64)
    cXs = cd[..., 6]
    cYs = cd[..., 7]
    dex = cd[..., 8]
    act = cd[..., 9]
    hullS = cd[..., 11:14]
    hullXB = cd[..., 14:17]

    b = np.zeros((Nx, Ny, Nz), dtype=np.float64)
    b[:, :, -2] += dex[:, :, -2] * phi_D * act[:, :, -2]
    if np.any(eta != 0.0):
        k2 = Nz - 2
        b[:-1, :, k2] += 2.0 * cXs[:-1, :, k2] * phi_D[1:, :] * act[:-1, :, k2]
        b[1:, :, k2] -= 2.0 * cXs[:-1, :, k2] * phi_D[:-1, :] * act[1:, :, k2]
        b[:, :-1, k2] += 2.0 * cYs[:, :-1, k2] * phi_D[:, 1:] * act[:, :-1, k2]
        b[:, 1:, k2] -= 2.0 * cYs[:, :-1, k2] * phi_D[:, :-1] * act[:, 1:, k2]

    if wall_grad_fn is not None:
        b[0, :, :] += -wall_grad_fn(pts[0, :, :, :])[..., 0] * (wy[:, None] * ws[None, :] * D2[0, :, None])
        b[-1, :, :] += +wall_grad_fn(pts[-1, :, :, :])[..., 0] * (wy[:, None] * ws[None, :] * D2[-1, :, None])
        b[:, 0, :] += -wall_grad_fn(pts[:, 0, :, :])[..., 1] * (wx[:, None] * ws[None, :] * D2[:, 0, None])
        b[:, -1, :] += +wall_grad_fn(pts[:, -1, :, :])[..., 1] * (wx[:, None] * ws[None, :] * D2[:, -1, None])
        b[:, :, 0] += -wall_grad_fn(pts[:, :, 0, :])[..., 2] * (wx[:, None] * wy[None, :])

    s_norm = np.linalg.norm(hullS, axis=-1)
    cut_mask = (act > 0.5) & (s_norm > 1e-14)
    if np.any(cut_mask):
        g_vals = g_hull_fn(hullXB[cut_mask])
        b[cut_mask] -= np.sum(g_vals * hullS[cut_mask], axis=-1)

    b *= act
    return b.ravel()


def _shift3d_zero(a: np.ndarray, dx: int, dy: int, dz: int) -> np.ndarray:
    nx, ny, nz = a.shape
    out = np.zeros_like(a)
    sx0, sx1 = max(0, -dx), min(nx, nx - dx)
    sy0, sy1 = max(0, -dy), min(ny, ny - dy)
    sz0, sz1 = max(0, -dz), min(nz, nz - dz)
    if sx0 < sx1 and sy0 < sy1 and sz0 < sz1:
        out[sx0:sx1, sy0:sy1, sz0:sz1] = a[sx0 + dx:sx1 + dx, sy0 + dy:sy1 + dy, sz0 + dz:sz1 + dz]
    return out


def apply_cutcell_op(
    v: np.ndarray, op_arr: np.ndarray, nx: int, ny: int, nz: int, use_cross: int
) -> np.ndarray:
    dt = v.dtype
    v3 = v.reshape(nx, ny, nz).astype(np.float64)
    o = op_arr.reshape(nx, ny, nz, 10).astype(np.float64)
    bxm, bxp, bym, byp, bzm, bzp = o[..., 0], o[..., 1], o[..., 2], o[..., 3], o[..., 4], o[..., 5]
    cxs, cys, dex, act = o[..., 6], o[..., 7], o[..., 8], o[..., 9]
    active = act != 0.0
    diag = bxm + bxp + bym + byp + bzm + bzp + dex
    res = diag * v3 - (
        bxm * _shift3d_zero(v3, -1, 0, 0) + bxp * _shift3d_zero(v3, 1, 0, 0)
        + bym * _shift3d_zero(v3, 0, -1, 0) + byp * _shift3d_zero(v3, 0, 1, 0)
        + bzm * _shift3d_zero(v3, 0, 0, -1) + bzp * _shift3d_zero(v3, 0, 0, 1)
    )
    if use_cross != 0:
        va = np.where(active, v3, 0.0)
        cx_mm = _shift3d_zero(cxs, -1, 0, -1)
        cx_m0 = _shift3d_zero(cxs, -1, 0, 0)
        cx_0m = _shift3d_zero(cxs, 0, 0, -1)
        cy_mm = _shift3d_zero(cys, 0, -1, -1)
        cy_m0 = _shift3d_zero(cys, 0, -1, 0)
        cy_0m = _shift3d_zero(cys, 0, 0, -1)
        x_cross = 2.0 * (
            cxs * (v3 - _shift3d_zero(va, 1, 0, 1))
            + cx_mm * (v3 - _shift3d_zero(va, -1, 0, -1))
            + cx_m0 * (_shift3d_zero(va, -1, 0, 1) - v3)
            + cx_0m * (_shift3d_zero(va, 1, 0, -1) - v3)
        )
        y_cross = 2.0 * (
            cys * (v3 - _shift3d_zero(va, 0, 1, 1))
            + cy_mm * (v3 - _shift3d_zero(va, 0, -1, -1))
            + cy_m0 * (_shift3d_zero(va, 0, -1, 1) - v3)
            + cy_0m * (_shift3d_zero(va, 0, 1, -1) - v3)
        )
        res = res + x_cross + y_cross
    out = np.where(active, res, v3)
    return out.astype(dt).ravel()


def mg_level_dims(nx: int, ny: int, nz: int) -> list[tuple[int, int, int]]:
    d = [(nx, ny, nz)]
    for _ in range(4):
        px, py, pz = d[-1]
        d.append(((px + 1) // 2, (py + 1) // 2, (pz + 1) // 2))
    return d


def pack_mg_level0_cutcell(op_arr: np.ndarray) -> np.ndarray:
    o = op_arr.astype(np.float64)
    d = o[:, 0] + o[:, 1] + o[:, 2] + o[:, 3] + o[:, 4] + o[:, 5] + o[:, 8]
    inv_d = np.where(d > 0.0, 1.0 / np.maximum(d, 1e-24), 0.0)
    out = np.empty((len(o), 9), dtype=np.float64)
    out[:, 0:6] = o[:, 0:6]
    out[:, 6] = inv_d
    out[:, 7] = o[:, 8]
    out[:, 8] = o[:, 9]
    return out


def build_mg_hierarchy_gpu(
    runner: KernelRunner, l0_cells: np.ndarray, dims0: tuple[int, int, int], dtype: str
) -> tuple[list[np.ndarray], dict[str, int], float]:
    lvls = mg_level_dims(*dims0)
    cur = l0_cells
    mgs: list[np.ndarray] = []
    tot_ms = 0.0
    for k in range(4):
        fx, fy, fz = lvls[k]
        cx, cy, cz = lvls[k + 1]
        nf = fx * fy * fz
        nc = cx * cy * cz
        nxt, w_ms, _, _ = runner.run(
            f"hw_mg_coarsen_{dtype}",
            [cur, np.zeros(nc, dtype=np.int32), np.array([fx, fy, fz])],
            dict(NF=nf, NC=nc),
        )
        mgs.append(nxt.reshape(nc, 9))
        tot_ms += w_ms
        cur = nxt
    mg_dims = dict(
        N1=lvls[1][0] * lvls[1][1] * lvls[1][2],
        N2=lvls[2][0] * lvls[2][1] * lvls[2][2],
        N3=lvls[3][0] * lvls[3][1] * lvls[3][2],
        N4=lvls[4][0] * lvls[4][1] * lvls[4][2],
    )
    return mgs, mg_dims, tot_ms


def find_min_iters(solve_fn, apply_fn, rhs: np.ndarray, rtol: float = 2e-7, hi_max: int = 40) -> tuple[int, float, np.ndarray, int]:
    bnorm = float(np.linalg.norm(rhs.astype(np.float64)))
    lo, hi = 1, hi_max
    x_hi, flt_hi = solve_fn(hi_max)
    r_hi = float(np.linalg.norm(apply_fn(x_hi).astype(np.float64) - rhs.astype(np.float64))) / max(bnorm, 1e-30)
    if flt_hi != 0:
        return hi_max, r_hi, x_hi, flt_hi
    best_it, best_res, best_x = hi_max, r_hi, x_hi
    while lo <= hi:
        mid = (lo + hi) // 2
        xm, flt_m = solve_fn(mid)
        if flt_m == 0:
            rm = float(np.linalg.norm(apply_fn(xm).astype(np.float64) - rhs.astype(np.float64))) / max(bnorm, 1e-30)
            best_it, best_res, best_x = mid, rm, xm
            hi = mid - 1
        else:
            lo = mid + 1
    return best_it, best_res, best_x, 0


# ---------------------------------------------------------------------------
# Fornberg 1D finite-difference weights, sponge & Airy wave helpers
# ---------------------------------------------------------------------------
def fornberg_weights(z: float, x: np.ndarray, m_max: int) -> np.ndarray:
    n = len(x)
    c = np.zeros((n, m_max + 1), dtype=np.float64)
    c1 = 1.0
    c4 = x[0] - z
    c[0, 0] = 1.0
    for i in range(1, n):
        mn = min(i, m_max)
        c2 = 1.0
        c5 = c4
        c4 = x[i] - z
        for j in range(i):
            c3 = x[i] - x[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[i, k] = c1 * (k * c[i - 1, k - 1] - c5 * c[i - 1, k]) / c2
                c[i, 0] = -c1 * c5 * c[i - 1, 0] / c2
            for k in range(mn, 0, -1):
                c[j, k] = (c4 * c[j, k] - k * c[j, k - 1]) / c3
            c[j, 0] = c4 * c[j, 0] / c3
        c1 = c2
    return c


def build_hstencil(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    idx = np.zeros((n, 5), dtype=np.int32)
    d1 = np.zeros((n, 5), dtype=np.float64)
    d4 = np.zeros((n, 5), dtype=np.float64)
    if n == 1:
        return idx.ravel(), d1.ravel(), d4.ravel()
    l4 = np.array([1.0, -4.0, 6.0, -4.0, 1.0], dtype=np.float64) / 12.0
    for i in range(n):
        pos = np.zeros(5, dtype=np.float64)
        for m, o in enumerate((-2, -1, 0, 1, 2)):
            j = i + o
            if j < 0:
                jm = -j
                if jm >= n:
                    jm = n - 1
                pos[m] = 2.0 * x[0] - x[jm]
                idx[i, m] = jm
            elif j >= n:
                jm = 2 * (n - 1) - j
                if jm < 0:
                    jm = 0
                pos[m] = 2.0 * x[-1] - x[jm]
                idx[i, m] = jm
            else:
                pos[m] = x[j]
                idx[i, m] = j
        w = fornberg_weights(x[i], pos, 4)
        d1[i, :] = w[:, 1]
        h = (x[1] - x[0]) if i == 0 else ((x[-1] - x[-2]) if i == n - 1 else 0.5 * (x[i + 1] - x[i - 1]))
        d4[i, :] = (w[:, 4] * (h ** 3) / 12.0) if n >= 3 else (l4 / h)
    return idx.ravel(), d1.ravel(), d4.ravel()


def build_wsig(sig: np.ndarray) -> np.ndarray:
    return fornberg_weights(0.0, sig[-1:-6:-1], 1)[:, 1]


def relaxation_coeff(x: np.ndarray, y: np.ndarray, nu_max: float, xmin=0.0, xmax=0.0, ymin=0.0, ymax=0.0) -> np.ndarray:
    Nx, Ny = len(x), len(y)
    x0, x1, y0, y1 = float(x[0]), float(x[-1]), float(y[0]), float(y[-1])
    nu = np.zeros((Nx, Ny), dtype=np.float64)

    def ramp(d, w):
        return np.clip(1.0 - d / w, 0.0, 1.0) if w > 0.0 else np.zeros_like(d)

    rx = np.maximum(ramp(x - x0, xmin), ramp(x1 - x, xmax))[:, None]
    ry = np.maximum(ramp(y - y0, ymin), ramp(y1 - y, ymax))[None, :] if Ny > 1 else np.zeros((1, Ny))
    rho = np.maximum(rx, ry)
    nu[:, :] = nu_max * (rho ** 3)
    return nu


def speed_ramp(u_inf: float, t_ramp: float, t: float) -> tuple[float, float]:
    if t_ramp <= 0.0 or t >= t_ramp:
        return u_inf, 0.0
    if t <= 0.0:
        return 0.0, 0.0
    return 0.5 * u_inf * (1.0 - math.cos(math.pi * t / t_ramp)), 0.5 * u_inf * (math.pi / t_ramp) * math.sin(math.pi * t / t_ramp)


def airy_target(A: float, k: float, beta: float, h: float, x: np.ndarray, y: np.ndarray, t: float, s: float, g: float = GRAV):
    omega0 = math.sqrt(g * k * math.tanh(k * h))
    kx = k * math.cos(beta)
    ky = k * math.sin(beta)
    X2, Y2 = np.meshgrid(x, y, indexing="ij")
    phase = kx * (X2 + s) + ky * Y2 - omega0 * t
    etaT = A * np.cos(phase)
    ratio = np.exp(k * etaT) * (1.0 + np.exp(-2.0 * k * (h + etaT))) / (1.0 + np.exp(-2.0 * k * h))
    phiT = (g * A / omega0) * ratio * np.sin(phase)
    return etaT, phiT


def discrete_dispersion_1d(sig: np.ndarray, h: float, k: float, dx: float, wsig: np.ndarray, g: float = GRAV):
    Nz = len(sig)
    ke2 = (2.0 * math.sin(0.5 * k * dx) / dx) ** 2
    sc = np.concatenate([[sig[0]], 0.5 * (sig[:-1] + sig[1:]), [sig[-1]]])
    ws = np.diff(sc)
    ds = np.diff(sig)
    n = Nz - 1
    A = np.zeros((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for iz in range(n):
        A[iz, iz] += ke2 * h * ws[iz]
        if iz > 0:
            c = 1.0 / (h * ds[iz - 1])
            A[iz, iz] += c
            A[iz, iz - 1] -= c
        if iz + 1 < n:
            c = 1.0 / (h * ds[iz])
            A[iz, iz] += c
            A[iz, iz + 1] -= c
        else:
            c = 1.0 / (h * ds[iz])
            A[iz, iz] += c
            b[iz] += c
    phi_col = np.linalg.solve(A, b)
    phi_all = np.append(phi_col, 1.0)
    Kh = float(np.dot(wsig, phi_all[-1:-6:-1])) / h
    omega_h = math.sqrt(g * Kh)
    omega_ex = math.sqrt(g * k * math.tanh(k * h))
    return omega_h, omega_ex, Kh


def build_hullwave_wigley_grid(delta: float, avoid_hull_x: bool = True):
    c0, c1 = -2.6, 1.3
    if avoid_hull_x:
        k_lo = math.floor((c0 - (-1.0 + 0.5 * delta)) / delta)
        k_hi = math.ceil((c1 - (-1.0 + 0.5 * delta)) / delta)
        xc = (-1.0 + 0.5 * delta) + np.arange(k_lo, k_hi + 1) * delta
    else:
        nc = max(2, round((c1 - c0) / delta))
        xc = np.linspace(c0, c1, nc + 1)
    dx = xc[1] - xc[0]
    ratio = 1.06
    left, cur, step = [], float(xc[0]), dx * ratio
    while cur - step > -4.5 + 0.5 * step:
        cur -= step
        left.append(cur)
        step *= ratio
    left.append(-4.5)
    left.reverse()
    right, cur, step = [], float(xc[-1]), dx * ratio
    while cur + step < 2.6 - 0.5 * step:
        cur += step
        right.append(cur)
        step *= ratio
    right.append(2.6)
    xw = np.concatenate([left, xc, right])

    yw = stretched_nodes(-2.4, 2.4, delta, core=(-0.9, 0.9), ratio=ratio)
    h = 0.8
    s = [0.0]
    cur = 0.0
    step = delta / h
    while cur + step < 1.0 - 0.5 * step:
        cur += step
        s.append(cur)
        step *= 1.05
    s.append(1.0)
    sigw = -np.array(s[::-1], dtype=np.float64)
    return xw, yw, sigw, h


def build_wigley_grid_face_aligned(delta: float):
    xw, _, sigw, h = build_hullwave_wigley_grid(delta, avoid_hull_x=True)
    nhalf = max(2, int(round(0.9 / delta)))
    yc = (np.arange(-nhalf, nhalf) + 0.5) * delta
    ratio = 1.06
    left, cur, step = [], float(yc[0]), delta * ratio
    while cur - step > -2.4 + 0.5 * step:
        cur -= step
        left.append(cur)
        step *= ratio
    left.append(-2.4)
    left.reverse()
    right, cur, step = [], float(yc[-1]), delta * ratio
    while cur + step < 2.4 - 0.5 * step:
        cur += step
        right.append(cur)
        step *= ratio
    right.append(2.4)
    yw = np.concatenate([left, yc, right])
    return xw, yw, sigw, h


def wigley_wetted_area(L=2.0, B=0.2, T=0.125):
    xi = np.linspace(-1.0, 1.0, 401)
    zt = np.linspace(-1.0, 0.0, 201)
    XI, ZT = np.meshgrid(xi, zt, indexing="ij")
    dydx = (B / L) * (-2.0 * XI) * (1.0 - ZT * ZT)
    dydz = (B / (2.0 * T)) * (1.0 - XI * XI) * (-2.0 * ZT)
    return 2.0 * float(np.trapezoid(np.trapezoid(np.sqrt(1.0 + dydx ** 2 + dydz ** 2), zt * T, axis=1), xi * (0.5 * L), axis=0))


# ---------------------------------------------------------------------------
# Flat-Tank Cut-Cell FV Kelvin Preconditioner & Anderson Helpers
# ---------------------------------------------------------------------------
def _second_diff_modes_fv(x: np.ndarray):
    N = len(x)
    if N == 1:
        return np.array([0.0]), np.ones((1, 1)), np.ones((1, 1)), np.array([1.0])
    dx = np.diff(x)
    W = np.empty(N, dtype=np.float64)
    W[0] = 0.5 * dx[0]
    W[-1] = 0.5 * dx[-1]
    W[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    S = np.zeros((N, N), dtype=np.float64)
    for i in range(N - 1):
        c = 1.0 / dx[i]
        S[i, i + 1] = c
        S[i + 1, i] = c
        S[i, i] -= c
        S[i + 1, i + 1] -= c
    sw = np.sqrt(W)
    B = (S / sw[:, None]) / sw[None, :]
    evals, Q = np.linalg.eigh(B)
    first = np.argmax(np.abs(Q) > 1e-8, axis=0)
    signs = np.where(Q[first, np.arange(Q.shape[1])] < 0.0, -1.0, 1.0)
    Q = Q * signs[None, :]
    V = Q / sw[:, None]
    Vinv = Q.T * sw[None, :]
    return evals, V, Vinv, W


def _column_dtn_fv(lam_s: np.ndarray, sig: np.ndarray, h: float, wsig: np.ndarray) -> np.ndarray:
    Nz = len(sig)
    n = Nz - 1
    sc = np.concatenate([[sig[0]], 0.5 * (sig[:-1] + sig[1:]), [sig[-1]]])
    ws = np.diff(sc)
    ds = np.diff(sig)
    K_base = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)
    for iz in range(n):
        if iz > 0:
            c = 1.0 / (h * ds[iz - 1])
            K_base[iz, iz] += c
            K_base[iz, iz - 1] -= c
        c_p = 1.0 / (h * ds[iz])
        K_base[iz, iz] += c_p
        if iz + 1 < n:
            K_base[iz, iz + 1] -= c_p
        else:
            rhs[iz] = c_p
    kappa = np.empty(len(lam_s), dtype=np.float64)
    diag_w = h * ws[:n]
    for q, lam in enumerate(lam_s):
        M = K_base.copy()
        M[np.arange(n), np.arange(n)] -= lam * diag_w
        phi_col = np.linalg.solve(M, rhs)
        phi_all = np.append(phi_col, 1.0)
        kappa[q] = float(np.dot(wsig, phi_all[-1:-6:-1])) / h
    return kappa


def build_kelvin_precond_data(
    x: np.ndarray, y: np.ndarray, sig: np.ndarray, h: float, nu: np.ndarray, U: float,
    upwind: float = 1.0, grav: float = GRAV,
):
    Nx, Ny = len(x), len(y)
    sx_i, sx_d1, sx_d4 = build_hstencil(x)
    wsig = build_wsig(sig)
    D1 = np.zeros((Nx, Nx), dtype=np.float64)
    D4 = np.zeros((Nx, Nx), dtype=np.float64)
    sx_i2 = sx_i.reshape(Nx, 5)
    sx_d12 = sx_d1.reshape(Nx, 5)
    sx_d42 = sx_d4.reshape(Nx, 5)
    for i in range(Nx):
        for m in range(5):
            D1[i, sx_i2[i, m]] += sx_d12[i, m]
            D4[i, sx_i2[i, m]] += sx_d42[i, m]

    nu_x = np.min(nu, axis=1)
    nu_y = np.min(nu, axis=0)
    A = U * D1 - (upwind * abs(U)) * D4 - np.diag(nu_x)

    lam_x, Vx, Vxinv, Wx = _second_diff_modes_fv(x)
    lam_y, Vy, Vyinv, Wy = _second_diff_modes_fv(y)
    nu_m = np.array([float(np.sum(Wy * nu_y * (Vy[:, m] ** 2))) for m in range(Ny)], dtype=np.float64)

    k_inv = np.empty((Ny, Nx, Nx), dtype=np.float64)
    eye_x = np.eye(Nx, dtype=np.float64)
    for m in range(Ny):
        kap = _column_dtn_fv(lam_x + lam_y[m], sig, h, wsig)
        Am = A - nu_m[m] * eye_x
        Km = (Am @ Am) / grav + (Vx * kap[None, :]) @ Vxinv
        k_inv[m] = np.linalg.inv(Km)

    sW = np.sqrt(Wx[:, None] * Wy[None, :])
    return A, k_inv, Vy, Vyinv, nu_m, sW


def solve_steady_anderson(
    solver,
    free_heave_pitch: bool = False,
    mass: float = 0.0,
    A_wp: float = 0.0,
    I_L: float = 0.0,
    maxiter: int = 35,
    depth: int = 8,
    mixing: float = 0.85,
    tol: float = 1e-5,
    rtol: float = 2e-3,
    verbose: bool = False,
    tare_static: bool = False,
):
    """Kelvin-preconditioned Anderson steady equilibrium helper for remaining Python demos."""
    NF = solver.NF
    U = solver.U
    nb = 2 if free_heave_pitch else 0
    L_th = math.sqrt(I_L / A_wp) if free_heave_pitch else 1.0
    rho_g = RHO * GRAV

    C_inv = None
    fz_tare = mass * GRAV
    my_tare = 0.0
    if free_heave_pitch:
        z_0 = np.zeros(NF, dtype=np.float64)
        if tare_static:
            _, _, _, _, f_stat = solver.eval_and_precond(
                z_0, z_0, z_off=0.0, pitch_rad=0.0, do_forces=True, do_precond=False, u_override=0.0,
            )
            fz_tare = float(f_stat[2])
            my_tare = float(f_stat[4])
        C_inv = measure_heave_pitch_stiffness(
            lambda dz_v, dth_v: solver.eval_and_precond(z_0, z_0, z_off=dz_v, pitch_rad=dth_v, do_forces=True, do_precond=False)[4],
            A_wp, I_L, rho_g, dz=0.002, dth=0.002,
        )
        solver.reset_warm()

    sW_flat = solver.sW.ravel()
    weights = np.concatenate([sW_flat, sW_flat, np.full(nb, math.sqrt(A_wp) if free_heave_pitch else 1.0)])
    u = np.zeros(2 * NF + nb, dtype=np.float64)

    def eval_u(u_vec):
        eta = u_vec[:NF]
        phiS = u_vec[NF:2 * NF] * U
        z_off = float(u_vec[2 * NF]) if free_heave_pitch else 0.0
        pitch = float(u_vec[2 * NF + 1] / L_th) if free_heave_pitch else 0.0
        re, rp, de, dp, frc = solver.eval_and_precond(eta, phiS, z_off=z_off, pitch_rad=pitch, do_forces=True, do_precond=True)
        if free_heave_pitch:
            rb = np.array([
                (frc[2] - fz_tare) / (rho_g * math.sqrt(A_wp)),
                (frc[4] - my_tare) / (rho_g * math.sqrt(I_L)),
            ], dtype=np.float64)
            db = C_inv @ rb
            r = np.concatenate([re, rp, rb])
            f = -np.concatenate([de, dp, db])
        else:
            r = np.concatenate([re, rp])
            f = -np.concatenate([de, dp])
        return r, f, frc

    t0 = time.perf_counter()
    r, f, frc = eval_u(u)
    rms0 = float(np.linalg.norm(r)) / math.sqrt(solver.area)
    best = (rms0, u.copy(), frc.copy())

    X_hist, F_hist = [], []
    xprev = u.copy()
    fprev = f.copy()
    beta = float(mixing)
    fresh = True
    converged = False
    iters_done = 0

    for k in range(1, maxiter + 1):
        iters_done = k
        if fresh:
            unew = u + beta * f
            fresh = False
        else:
            X_hist.append(u - xprev)
            F_hist.append(f - fprev)
            unew = anderson_extrapolate(X_hist, F_hist, u, f, weights, beta, depth)
            if unew is None:
                unew = u + beta * f

        xprev = u.copy()
        fprev = f.copy()
        u = unew
        r, f, frc = eval_u(u)
        rms = float(np.linalg.norm(r)) / math.sqrt(solver.area)
        if rms < best[0]:
            best = (rms, u.copy(), frc.copy())
        if rms > 10.0 * best[0]:
            u = best[1].copy()
            beta *= 0.5
            X_hist.clear()
            F_hist.clear()
            r, f, frc = eval_u(u)
            fresh = True
            continue
        if rms <= tol or rms <= rtol * rms0:
            converged = True
            break

    wall_s = time.perf_counter() - t0
    rms_b, u_b, frc_b = best
    z_out = float(u_b[2 * NF]) if free_heave_pitch else 0.0
    th_out = float(u_b[2 * NF + 1] / L_th) if free_heave_pitch else 0.0
    return dict(
        converged=converged, iters=iters_done, wall_s=wall_s,
        rms0=rms0, rms=rms_b, R=-float(frc_b[0]), forces=frc_b,
        eta=u_b[:NF].reshape(solver.Nx, solver.Ny),
        z=z_out, pitch=th_out,
    )
