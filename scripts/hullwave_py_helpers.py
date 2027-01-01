#!/usr/bin/env python3
"""
Shared pure-Python dipole, Fornberg stencil, Kelvin preconditioner, and C99 fixture-runner
helpers for HullWave golden fixture generators (`scripts/gen_lam_hullwave*.py`).

The M1, M2-M3 RK4, and M4 steady validation suites themselves run natively in Rust via
`lamx validate run hullwave_m1`, `hullwave_rk4`, and `hullwave_steady`
(`crates/lam-validate/src/hullwave_{m1,rk4,steady}.rs`).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lam_sim import compile_kernel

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
            if self.backend != "c":
                raise RuntimeError(f"KernelRunner only supports backend='c' (got {self.backend!r})")
            kdir = os.path.join(self.work_dir, f"{entry}_{self.backend}")
            compile_kernel(
                self.lam_bin,
                self.corpus_lay,
                entry,
                kdir,
                dims="",
                io_dtype=self.dtype,
                allow_cli_dims=True,
            )
            self._bins[entry] = os.path.join(kdir, "bench_c")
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


# ---------------------------------------------------------------------------
# Fornberg 1D finite-difference weights & sponge helpers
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


# ---------------------------------------------------------------------------
# Flat-Tank Cut-Cell FV Kelvin Preconditioner Helpers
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
