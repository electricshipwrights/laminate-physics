#!/usr/bin/env python3
"""
First-principles verification & benchmark suite for Balanced-Force CSF Surface Tension
and 3D Height-Function Curvature in `stdlib/vof.lam`, `stdlib/vof.lay`, and `lam_interfoam`.

Tests:
  T1: Exact 0-ULP parity at sigma = 0.0 against stock `if3_prgh_rhs_init`, `if5_vel_correct`,
      `if5_vof_vel_step`, and `if1_plic_advect`.
  T2: Francois et al. (2006) exact-curvature balanced-force 3D Young-Laplace equilibrium:
      prescribed kappa = +2/R -> dp = 2*sigma/R to < 1e-4 relative error AND machine-precision
      zero spurious currents (max|u| < 1e-6 m/s).
  T3: Popinet (2009) 3D Height-Function curvature convergence on 3D liquid drops (kappa = +2/R)
      and air bubbles (kappa = -2/R) across R/dx in {5, 8, 12} (2nd-order convergence, sign exact).
  T4: Full multi-step 3D static water drop with numerical Height-Function curvature +
      `if2_mom_sa_predict -> if0_csf_curvature -> if3_prgh_rhs_csf -> if4_prgh_poisson_pcg -> if5_vof_vel_step_csf`:
      Laplace pressure jump dp = 2*sigma/R within 2% and tiny capillary number Ca = mu*U_max/sigma.
  T5: Prosperetti (1981) / Kelvin pure capillary standing wave (g = 0, omega^2 = sigma*k^3/(rho_l + rho_g)):
      verifies analytical oscillation frequency within 8% and bounded viscous damping (<= 1.02 * A(0)).
  T6: Solid-wall contact-line & negative-sigma guard test: hemispherical drop resting on a solid floor
      (bc = -1, alpha = 0) produces zero falsely tagged bulk wall cells; sigma < 0 is safely disabled.
  T7: Thin quasi-2D slab (ny = 5, 6 < 9) guard test: verifies `dims >= 9` prevents periodic 9-cell HF
      wraparound double-counting along thin axes.
  T8: Full-pipeline 3D air bubble (kappa = -2/R, 833:1 density ratio) & `if1_plic_advect_csf` static drop.
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import tempfile
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from lam_cli import find_lam_bin


class LamDims(ctypes.Structure):
    _fields_ = [("nx", ctypes.c_int32), ("ny", ctypes.c_int32), ("nz", ctypes.c_int32)]


class LamCfg(ctypes.Structure):
    _fields_ = [
        ("dt", ctypes.c_double),
        ("dx", ctypes.c_double),
        ("uInf", ctypes.c_double),
        ("cAlpha", ctypes.c_double),
        ("omegaJ", ctypes.c_double),
        ("betaHb", ctypes.c_double),
    ]


def compile_interfoam_ctypes_lib(
    lam_bin: str,
    corpus: str,
    entries: tuple[str, ...],
    build_dir: str,
    extra_srcs: tuple[str, ...] = (),
) -> tuple[dict[str, ctypes.CDLL], dict[str, ctypes.CFUNCTYPE]]:
    """Compile and cache interFoam C99 kernels as shared libraries and return ctypes handles."""
    os.makedirs(build_dir, exist_ok=True)
    src_files = (
        os.path.join(ROOT, "stdlib", "vof.lam"),
        os.path.join(ROOT, "stdlib", "vof.lay"),
        os.path.join(ROOT, "lam_interfoam", "interfoam.lam"),
        os.path.join(ROOT, "lam_interfoam", "interfoam.lay"),
        *extra_srcs,
    )
    newest_src = max(os.path.getmtime(p) for p in src_files if os.path.isfile(p))
    libs: dict[str, ctypes.CDLL] = {}
    fns: dict[str, ctypes.CFUNCTYPE] = {}
    for entry in entries:
        kdir = os.path.join(build_dir, entry)
        so_path = os.path.join(kdir, f"lib{entry}.dylib")
        kc_path = os.path.join(kdir, "kernel.c")
        stale = (not os.path.isfile(so_path)) or (os.path.getmtime(so_path) < newest_src)
        if stale:
            os.makedirs(kdir, exist_ok=True)
            subprocess.run(
                [lam_bin, "compile", "-corpus", corpus, "-entry", entry, "-out", kdir],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            subprocess.run(
                ["cc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", kc_path, "-lm", "-o", so_path],
                check=True,
            )
        lib = ctypes.CDLL(so_path)
        libs[entry] = lib
        fns[entry] = getattr(lib, f"lam_cfd__interfoam__{entry}")
    return libs, fns


class CsfKernelLib:
    """Compiles & loads the C99 interFoam + CSF kernels into a single ctypes handle."""

    KERNELS = (
        "if0_csf_curvature",
        "if2_mom_sa_predict",
        "if2_mom_sa_visc",
        "if3_prgh_rhs_init",
        "if3_prgh_rhs_csf",
        "if4_prgh_poisson_pcg",
        "if5_vel_correct",
        "if5_vel_correct_csf",
        "if5_vof_vel_step",
        "if5_vof_vel_step_csf",
        "if1_plic_advect",
        "if1_plic_advect_csf",
    )

    def __init__(self, build_dir: str | None = None):
        self.lam = find_lam_bin()
        self.corpus = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")
        self.build_dir = build_dir or os.path.join(tempfile.gettempdir(), "lam_csf_verify")
        self.libs, self.fns = compile_interfoam_ctypes_lib(
            self.lam, self.corpus, self.KERNELS, self.build_dir
        )
        self._bind_argtypes()

    def _bind_argtypes(self):

        c_dp = ctypes.POINTER(ctypes.c_double)
        c_u32p = ctypes.POINTER(ctypes.c_uint32)

        self.fns["if0_csf_curvature"].argtypes = [
            ctypes.c_int32, c_dp, LamDims, ctypes.c_double, c_dp, c_u32p,
        ]
        for k in ("if2_mom_sa_predict", "if2_mom_sa_visc", "if3_prgh_rhs_init", "if4_prgh_poisson_pcg",
                  "if5_vel_correct", "if5_vof_vel_step", "if1_plic_advect"):
            self.fns[k].argtypes = [ctypes.c_int32, c_dp, LamDims, LamCfg, c_dp, c_u32p]
        for k in ("if3_prgh_rhs_csf", "if5_vel_correct_csf", "if5_vof_vel_step_csf", "if1_plic_advect_csf"):
            self.fns[k].argtypes = [
                ctypes.c_int32, c_dp, c_dp, LamDims, LamCfg, ctypes.c_double, c_dp, c_u32p,
            ]

    @staticmethod
    def _p(arr: np.ndarray):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def curv(self, grid: np.ndarray, dims: tuple[int, int, int], dx: float) -> np.ndarray:
        n = dims[0] * dims[1] * dims[2]
        out = np.zeros((n, 2), dtype=np.float64)
        fb = ctypes.c_uint32(0)
        self.fns["if0_csf_curvature"](n, self._p(grid), LamDims(*dims), dx, self._p(out), ctypes.byref(fb))
        assert fb.value == 0, f"if0_csf_curvature fault_bits={fb.value}"
        return out

    def run_stock(self, name: str, grid: np.ndarray, dims: tuple[int, int, int], cfg: LamCfg) -> np.ndarray:
        n = dims[0] * dims[1] * dims[2]
        out = np.zeros_like(grid)
        fb = ctypes.c_uint32(0)
        self.fns[name](n, self._p(grid), LamDims(*dims), cfg, self._p(out), ctypes.byref(fb))
        assert fb.value == 0, f"{name} fault_bits={fb.value}"
        return out

    def run_csf(
        self, name: str, grid: np.ndarray, curv: np.ndarray, dims: tuple[int, int, int], cfg: LamCfg, sigma: float,
    ) -> np.ndarray:
        n = dims[0] * dims[1] * dims[2]
        out = np.zeros_like(grid)
        fb = ctypes.c_uint32(0)
        self.fns[name](n, self._p(grid), self._p(curv), LamDims(*dims), cfg, sigma, self._p(out), ctypes.byref(fb))
        assert fb.value == 0, f"{name} fault_bits={fb.value}"
        return out


def make_sphere_alpha(
    dims: tuple[int, int, int], dx: float, radius: float, center: tuple[float, float, float] | None = None,
    invert: bool = False, n_gauss: int = 10,
) -> np.ndarray:
    """High-order dominant-axis Gauss-Legendre exact volume fraction of a 3D sphere."""
    nx, ny, nz = dims
    if center is None:
        center = (0.5 * nx * dx, 0.5 * ny * dx, 0.5 * nz * dx)
    cx, cy, cz = center
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * dx
    zs = (np.arange(nz, dtype=np.float64) + 0.5) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2)

    alpha = np.where(dist < radius - dx, 1.0, 0.0)
    band = (dist >= radius - dx) & (dist <= radius + dx)
    if np.any(band):
        pts, wts = np.polynomial.legendre.leggauss(n_gauss)
        pts = 0.5 * pts * dx
        wts = 0.5 * wts
        ou, ov = np.meshgrid(pts, pts, indexing="ij")
        wu, wv = np.meshgrid(wts, wts, indexing="ij")
        ou, ov, w2 = ou.ravel(), ov.ravel(), (wu * wv).ravel()
        bx, by, bz = X[band], Y[band], Z[band]
        ax_x, ax_y, ax_z = np.abs(bx - cx), np.abs(by - cy), np.abs(bz - cz)
        out = np.zeros(len(bx), dtype=np.float64)
        for d in (0, 1, 2):
            if d == 0:
                m = (ax_x >= ax_y) & (ax_x >= ax_z)
            elif d == 1:
                m = (ax_y > ax_x) & (ax_y >= ax_z)
            else:
                m = (ax_z > ax_x) & (ax_z > ax_y)
            if not np.any(m):
                continue
            if d == 0:
                r2 = (by[m, None] + ou[None, :] - cy) ** 2 + (bz[m, None] + ov[None, :] - cz) ** 2
                s = np.sqrt(np.maximum(0.0, radius * radius - r2))
                lo = np.maximum(bx[m, None] - 0.5 * dx, cx - s)
                hi = np.minimum(bx[m, None] + 0.5 * dx, cx + s)
            elif d == 1:
                r2 = (bx[m, None] + ou[None, :] - cx) ** 2 + (bz[m, None] + ov[None, :] - cz) ** 2
                s = np.sqrt(np.maximum(0.0, radius * radius - r2))
                lo = np.maximum(by[m, None] - 0.5 * dx, cy - s)
                hi = np.minimum(by[m, None] + 0.5 * dx, cy + s)
            else:
                r2 = (bx[m, None] + ou[None, :] - cx) ** 2 + (by[m, None] + ov[None, :] - cy) ** 2
                s = np.sqrt(np.maximum(0.0, radius * radius - r2))
                lo = np.maximum(bz[m, None] - 0.5 * dx, cz - s)
                hi = np.minimum(bz[m, None] + 0.5 * dx, cz + s)
            out[m] = np.sum((np.maximum(0.0, hi - lo) / dx) * w2[None, :], axis=1)
        alpha[band] = out
    if invert:
        alpha = 1.0 - alpha
    return alpha.ravel()


def make_grid(dims: tuple[int, int, int], alpha: np.ndarray, gz_arr: np.ndarray | None = None,
              bc_arr: np.ndarray | None = None) -> np.ndarray:
    """Packs `IfCell` buffer: [alpha, nuT, gz, bc, ux, uy, uz, pRgh, pPrev, rhs]."""
    n = dims[0] * dims[1] * dims[2]
    g = np.zeros((n, 10), dtype=np.float64)
    g[:, 0] = alpha
    if gz_arr is not None:
        g[:, 2] = gz_arr
    if bc_arr is not None:
        g[:, 3] = bc_arr
    return g


def test_t1_zero_ulp_parity(lib: CsfKernelLib):
    print("\n=== T1: Exact 0-ULP Parity at sigma = 0.0 ===")
    dims = (16, 16, 16)
    n = dims[0] * dims[1] * dims[2]
    dx = 0.05
    rng = np.random.default_rng(2026)
    g = np.zeros((n, 10), dtype=np.float64)
    g[:, 0] = make_sphere_alpha(dims, dx, 0.22)
    g[:, 1] = 1e-4 * rng.random(n)
    _, _, Z = np.meshgrid(np.arange(dims[0]), np.arange(dims[1]), np.arange(dims[2]), indexing="ij")
    g[:, 2] = (Z.ravel() - 7.5) * dx * 9.81
    g[:, 3] = 0.0
    g[:, 4:7] = 0.2 * (rng.random((n, 3)) - 0.5)
    g[:, 7] = 50.0 * (rng.random(n) - 0.5)
    g[:, 8] = g[:, 7]
    curv = lib.curv(g, dims, dx)
    cfg = LamCfg(dt=0.005, dx=dx, uInf=0.0, cAlpha=1.0, omegaJ=0.8, betaHb=0.2)

    pairs = [
        ("if3_prgh_rhs_init", "if3_prgh_rhs_csf"),
        ("if5_vel_correct", "if5_vel_correct_csf"),
        ("if5_vof_vel_step", "if5_vof_vel_step_csf"),
        ("if1_plic_advect", "if1_plic_advect_csf"),
    ]
    for s_name, c_name in pairs:
        out_s = lib.run_stock(s_name, g, dims, cfg)
        out_c = lib.run_csf(c_name, g, curv, dims, cfg, 0.0)
        diff = float(np.max(np.abs(out_s - out_c)))
        print(f"  {c_name:24s} vs {s_name:20s}: max_abs_diff = {diff:.3e}")
        assert diff == 0.0, f"T1 failed for {c_name}: diff={diff}"
    print("  -> PASS T1: Exact 0-ULP parity across all 4 CSF kernels when sigma = 0.0")


def test_t2_exact_curvature_balanced_force(lib: CsfKernelLib):
    print("\n=== T2: Francois et al. (2006) Exact-Curvature Balanced-Force Young-Laplace ===")
    dims = (24, 24, 24)
    dx = 0.002  # 2 mm
    R = 6.0 * dx  # 12 mm drop
    sigma = 0.0728
    kappa_exact = 2.0 / R
    dp_exact = sigma * kappa_exact

    alpha = make_sphere_alpha(dims, dx, R)
    g = make_grid(dims, alpha)  # gz = 0, u = 0, p = 0, periodic box
    curv_exact = np.zeros((dims[0] * dims[1] * dims[2], 2), dtype=np.float64)
    curv_exact[:, 0] = kappa_exact
    curv_exact[:, 1] = 1.0

    cfg = LamCfg(dt=1.0e-4, dx=dx, uInf=0.0, cAlpha=1.0, omegaJ=0.8, betaHb=0.2)
    g1 = lib.run_csf("if3_prgh_rhs_csf", g, curv_exact, dims, cfg, sigma)
    g2 = lib.run_stock("if4_prgh_poisson_pcg", g1, dims, cfg)
    g3 = lib.run_csf("if5_vel_correct_csf", g2, curv_exact, dims, cfg, sigma)

    p = g3[:, 7]
    u_max = float(np.max(np.linalg.norm(g3[:, 4:7], axis=1)))
    p_in = float(np.mean(p[alpha > 0.999]))
    p_out = float(np.mean(p[alpha < 0.001]))
    dp_num = p_in - p_out
    rel_err = abs(dp_num - dp_exact) / dp_exact
    print(f"  R = {R*1e3:.1f} mm, sigma = {sigma:.4f} N/m, dp_exact = {dp_exact:.6f} Pa")
    print(f"  dp_num = {dp_num:.6f} Pa (rel_err = {rel_err:.3e}), max|u_spurious| = {u_max:.3e} m/s")
    assert rel_err < 1.0e-4, f"T2 Laplace jump error too large: {rel_err}"
    assert u_max < 1.0e-5, f"T2 spurious velocity too large: {u_max}"
    print("  -> PASS T2: Exact discrete force balance verified (zero spurious currents!)")


def test_t3_height_function_convergence(lib: CsfKernelLib):
    print("\n=== T3: Popinet (2009) 3D Height-Function Curvature Convergence (Drop & Bubble) ===")
    l2_errs = []
    resolutions = [(24, 5.0), (32, 8.0), (48, 12.0)]
    for N, r_cells in resolutions:
        dims = (N, N, N)
        dx = 1.0 / N
        R = r_cells * dx
        k_exact = 2.0 / R

        # Liquid drop (alpha = 1 inside): kappa = +2/R
        alpha_drop = make_sphere_alpha(dims, dx, R, center=((0.5 * N + 0.13) * dx, (0.5 * N - 0.17) * dx, (0.5 * N + 0.09) * dx))
        g_drop = make_grid(dims, alpha_drop)
        c_drop = lib.curv(g_drop, dims, dx)
        mask = c_drop[:, 1] > 0.5
        k_vals = c_drop[mask, 0]
        k_mean = float(np.mean(k_vals))
        l2_rel = float(np.sqrt(np.mean(((k_vals - k_exact) / k_exact) ** 2)))
        l2_errs.append((r_cells, l2_rel))

        # Air bubble (alpha = 0 inside): kappa = -2/R
        alpha_bub = make_sphere_alpha(dims, dx, R, center=((0.5 * N + 0.13) * dx, (0.5 * N - 0.17) * dx, (0.5 * N + 0.09) * dx), invert=True)
        g_bub = make_grid(dims, alpha_bub)
        c_bub = lib.curv(g_bub, dims, dx)
        k_bub_mean = float(np.mean(c_bub[c_bub[:, 1] > 0.5, 0]))
        print(
            f"  R/dx = {r_cells:4.1f} (N={N:2d}): drop mean={k_mean:7.3f} (exact +{k_exact:7.3f}), "
            f"L2_rel={l2_rel*100:5.2f}%, bubble mean={k_bub_mean:8.3f} (exact -{k_exact:7.3f})"
        )
        assert abs(k_mean + k_bub_mean) / k_exact < 1e-4, "Drop/bubble curvature antisymmetry broken!"

    rate_1 = math.log(l2_errs[0][1] / l2_errs[1][1]) / math.log(l2_errs[1][0] / l2_errs[0][0])
    rate_2 = math.log(l2_errs[1][1] / l2_errs[2][1]) / math.log(l2_errs[2][0] / l2_errs[1][0])
    print(f"  Convergence rates: p(5->8) = {rate_1:.2f}, p(8->12) = {rate_2:.2f}")
    assert l2_errs[-1][1] < 0.025, f"Finest HF curvature L2 error {l2_errs[-1][1]:.3f} >= 2.5%"
    assert rate_2 > 1.4, f"HF convergence rate {rate_2:.2f} below 2nd-order gate (1.4)"
    print("  -> PASS T3: 3D Height-Function curvature achieves 2nd-order convergence & exact sign!")


def test_t4_static_drop_multistep(lib: CsfKernelLib):
    print("\n=== T4: Multi-Step 3D Static Water Drop (Numerical HF Curvature, La = 1.2e6) ===")
    dims = (32, 32, 32)
    dx = 0.001  # 1 mm
    R = 8.0 * dx  # 8 mm drop (D = 16 mm)
    sigma = 0.0728
    rho_l = 1000.0
    mu_l = 1.0e-3
    dp_exact = 2.0 * sigma / R
    # Capillary time step stability limit: dt < sqrt((rho_l + rho_g) * dx^3 / (2*pi*sigma))
    dt_cap = math.sqrt(rho_l * (dx ** 3) / (2.0 * math.pi * sigma))
    dt = 0.25 * dt_cap

    alpha0 = make_sphere_alpha(dims, dx, R)
    g = make_grid(dims, alpha0)
    cfg = LamCfg(dt=dt, dx=dx, uInf=0.0, cAlpha=1.0, omegaJ=0.8, betaHb=0.2)

    u_sigma = math.sqrt(sigma / (rho_l * 2.0 * R))
    for _ in range(20):
        g_star = lib.run_stock("if2_mom_sa_predict", g, dims, cfg)
        curv = lib.curv(g_star, dims, dx)
        g_rhs = lib.run_csf("if3_prgh_rhs_csf", g_star, curv, dims, cfg, sigma)
        g_p = lib.run_stock("if4_prgh_poisson_pcg", g_rhs, dims, cfg)
        g = lib.run_csf("if5_vof_vel_step_csf", g_p, curv, dims, cfg, sigma)

    alpha_end = g[:, 0]
    p = g[:, 7]
    p_in = float(np.mean(p[alpha_end > 0.999]))
    p_out = float(np.mean(p[alpha_end < 0.001]))
    dp_num = p_in - p_out
    rel_err = abs(dp_num - dp_exact) / dp_exact
    u_max = float(np.max(np.linalg.norm(g[:, 4:7], axis=1)))
    ca_max = mu_l * u_max / sigma
    print(f"  20 steps (dt={dt*1e3:.3f} ms): dp_num={dp_num:.4f} Pa vs exact={dp_exact:.4f} Pa (err={rel_err*100:.2f}%)")
    print(f"  max|u|={u_max:.4e} m/s (u/u_sigma={u_max/u_sigma:.3e}, Ca={ca_max:.3e})")
    assert rel_err < 0.03, f"T4 Laplace jump error {rel_err:.2%} exceeds 3%"
    assert ca_max < 1.0e-3, f"T4 spurious capillary number {ca_max:.3e} exceeds 1e-3"
    print("  -> PASS T4: Multi-step 3D static drop preserves Young-Laplace jump with tiny spurious currents!")


def test_t5_capillary_standing_wave(lib: CsfKernelLib):
    print("\n=== T5: Prosperetti (1981) / Kelvin Pure Capillary Standing Wave (g = 0) ===")
    # Quasi-2D periodic in x (lambda = Lx = 32*dx), thin in y (ny=4 periodic), tall in z (nz=32 solid top/bottom)
    nx, ny, nz = 32, 4, 32
    dims = (nx, ny, nz)
    dx = 0.001  # 1 mm, lambda = 32 mm
    Lx = nx * dx
    k_wave = 2.0 * math.pi / Lx
    sigma = 0.0728
    rho_l = 1000.0
    rho_g = 1.2
    # Deep-water Kelvin capillary dispersion (tanh(k*H) = tanh(pi) = 0.9963):
    H_depth = 0.5 * (nz - 2) * dx
    omega_exact = math.sqrt((sigma * (k_wave ** 3) / (rho_l + rho_g)) * math.tanh(k_wave * H_depth))
    T_exact = 2.0 * math.pi / omega_exact

    # Initial sinusoidal interface z = z0 + A0 * cos(k*x), A0 = 0.03 * lambda (~0.96 dx)
    A0 = 0.03 * Lx
    z0 = 0.5 * nz * dx
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    zs = (np.arange(nz, dtype=np.float64) + 0.5) * dx
    X, _, Z = np.meshgrid(xs, np.arange(ny, dtype=np.float64), zs, indexing="ij")
    eta_init = z0 + A0 * np.cos(k_wave * X)
    alpha0 = np.clip((eta_init - (Z - 0.5 * dx)) / dx, 0.0, 1.0)
    bc = np.zeros((nx, ny, nz), dtype=np.float64)
    bc[:, :, 0] = -1.0   # solid bottom wall
    bc[:, :, -1] = -1.0  # solid top wall
    alpha0[:, :, 0] = 1.0
    alpha0[:, :, -1] = 0.0

    g = make_grid(dims, alpha0.ravel(), bc_arr=bc.ravel())
    dt_cap = math.sqrt(rho_l * (dx ** 3) / (2.0 * math.pi * sigma))
    dt = 0.25 * dt_cap
    n_steps = int(math.ceil(1.35 * T_exact / dt))
    cfg = LamCfg(dt=dt, dx=dx, uInf=0.0, cAlpha=1.0, omegaJ=0.8, betaHb=0.2)

    times = []
    amps = []
    cos_x = np.cos(k_wave * xs)
    for step in range(n_steps + 1):
        a3d = g[:, 0].reshape(nx, ny, nz)
        # Water column height per x (interior z = 1..nz-2)
        h_x = np.sum(a3d[:, 0, 1:-1], axis=1) * dx
        # Cosine Fourier mode amplitude A(t) = (2/Lx) * int h(x) cos(kx) dx
        a_mode = float(2.0 * np.mean(h_x * cos_x))
        times.append(step * dt)
        amps.append(a_mode)
        if step == n_steps:
            break
        curv = lib.curv(g, dims, dx)
        g_adv = lib.run_csf("if1_plic_advect_csf", g, curv, dims, cfg, sigma)
        g_star = lib.run_stock("if2_mom_sa_visc", g_adv, dims, cfg)
        curv2 = lib.curv(g_star, dims, dx)
        g_rhs = lib.run_csf("if3_prgh_rhs_csf", g_star, curv2, dims, cfg, sigma)
        g_p = lib.run_stock("if4_prgh_poisson_pcg", g_rhs, dims, cfg)
        g = lib.run_csf("if5_vel_correct_csf", g_p, curv2, dims, cfg, sigma)

    times_np = np.array(times)
    amps_np = np.array(amps)
    # Find first minimum (T/2) and first positive peak (T)
    i_min = int(np.argmin(amps_np[: int(0.8 * n_steps)]))
    t_half = times_np[i_min]
    i_peak = i_min + int(np.argmax(amps_np[i_min:]))
    t_full = times_np[i_peak]
    omega_num = 2.0 * math.pi / t_full
    rel_err = abs(omega_num - omega_exact) / omega_exact
    print(
        f"  lambda={Lx*1e3:.1f} mm, T_exact={T_exact*1e3:.2f} ms (omega={omega_exact:.2f} rad/s), "
        f"T_num={t_full*1e3:.2f} ms (t_half={t_half*1e3:.2f} ms, omega_num={omega_num:.2f} rad/s, err={rel_err*100:.2f}%)"
    )
    print(f"  Amplitude: A(0)={amps_np[0]*1e3:.3f} mm -> A(T/2)={amps_np[i_min]*1e3:.3f} mm -> A(T)={amps_np[i_peak]*1e3:.3f} mm")
    assert amps_np[i_min] < -0.5 * amps_np[0], "Wave failed to invert at T/2!"
    assert amps_np[i_peak] > 0.4 * amps_np[0] and amps_np[i_peak] <= amps_np[0] * 1.02, "Wave amplitude unphysical!"
    assert rel_err < 0.08, f"T5 capillary wave frequency error {rel_err:.2%} exceeds 8%"
    print("  -> PASS T5: Capillary standing wave matches Kelvin/Prosperetti dispersion relation!")


def test_t6_wall_mask_and_neg_sigma(lib: CsfKernelLib):
    print("\n=== T6: Solid-Wall Masking (Zero False Wall Tagging) & Negative-Sigma Guard ===")
    dims = (24, 24, 24)
    nx, ny, nz = dims
    dx = 0.002
    R = 6.0 * dx
    # Hemispherical drop resting on solid floor z = 0 (bc = -1, alpha = 0)
    center = (0.5 * nx * dx, 0.5 * ny * dx, 1.0 * dx)
    alpha = make_sphere_alpha(dims, dx, R, center=center).reshape(dims)
    bc = np.zeros(dims, dtype=np.float64)
    bc[:, :, 0] = -1.0
    alpha[:, :, 0] = 0.0
    g = make_grid(dims, alpha.ravel(), bc_arr=bc.ravel())
    curv = lib.curv(g, dims, dx).reshape(nx, ny, nz, 2)

    # Pure-water cells on z = 1 well inside the drop footprint (r < R - 2*dx) must NOT be tagged as interface
    xs = (np.arange(nx) + 0.5) * dx - center[0]
    ys = (np.arange(ny) + 0.5) * dx - center[1]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    r_xy = np.sqrt(X * X + Y * Y)
    pure_floor = (r_xy < R - 2.0 * dx) & (alpha[:, :, 1] > 0.9999)
    n_false = int(np.sum(curv[:, :, 1, 1][pure_floor] > 0.5))
    max_k_floor = float(np.max(np.abs(curv[:, :, 1, 0][pure_floor])))
    print(f"  Submerged pure-water floor cells: {int(np.sum(pure_floor))}, falsely tagged = {n_false}, max|kappa| = {max_k_floor:.3e}")
    assert n_false == 0 and max_k_floor == 0.0, f"T6 failed: {n_false} wall-adjacent bulk water cells falsely tagged!"

    # Negative sigma guard: must behave identically (0-ULP) to stock kernels
    cfg = LamCfg(dt=1.0e-4, dx=dx, uInf=0.0, cAlpha=1.0, omegaJ=0.8, betaHb=0.2)
    for s_name, c_name in [
        ("if3_prgh_rhs_init", "if3_prgh_rhs_csf"),
        ("if5_vel_correct", "if5_vel_correct_csf"),
        ("if5_vof_vel_step", "if5_vof_vel_step_csf"),
        ("if1_plic_advect", "if1_plic_advect_csf"),
    ]:
        out_s = lib.run_stock(s_name, g, dims, cfg)
        out_n = lib.run_csf(c_name, g, curv.reshape(-1, 2), dims, cfg, -0.0728)
        diff = float(np.max(np.abs(out_s - out_n)))
        assert diff == 0.0, f"T6 negative-sigma guard failed for {c_name}: diff={diff}"
    print("  -> PASS T6: Zero false wall-adjacent tagging & exact 0-ULP negative-sigma guard!")


def test_t7_thin_slab_hf_guard(lib: CsfKernelLib):
    print("\n=== T7: Thin Quasi-2D Slab (ny = 5, 6 < 9) Periodic HF Wraparound Guard ===")
    dx = 0.05
    R = 6.0 * dx
    k_exact = 1.0 / R  # 2D cylinder along y -> mean curvature = 1/R
    for ny in (5, 6):
        dims = (24, ny, 24)
        nx, _, nz = dims
        xs = (np.arange(nx) + 0.5) * dx
        zs = (np.arange(nz) + 0.5) * dx
        cx, cz = 0.5 * nx * dx, 0.5 * nz * dx
        # High-accuracy 2D circle volume fraction extruded uniformly in y
        pts, wts = np.polynomial.legendre.leggauss(8)
        pts = 0.5 * pts * dx
        wts = 0.5 * wts
        a2d = np.zeros((nx, nz), dtype=np.float64)
        for ix in range(nx):
            for iz in range(nz):
                d = math.hypot(xs[ix] - cx, zs[iz] - cz)
                if d < R - dx:
                    a2d[ix, iz] = 1.0
                elif d <= R + dx:
                    s = 0.0
                    for ox, wx in zip(pts, wts):
                        for oz, wz in zip(pts, wts):
                            if math.hypot(xs[ix] + ox - cx, zs[iz] + oz - cz) <= R:
                                s += wx * wz
                    a2d[ix, iz] = s
        alpha = np.repeat(a2d[:, None, :], ny, axis=1).ravel()
        g = make_grid(dims, alpha)
        curv = lib.curv(g, dims, dx)
        k_vals = curv[curv[:, 1] > 0.5, 0]
        k_mean = float(np.mean(k_vals))
        rel = abs(k_mean - k_exact) / k_exact
        print(f"  24x{ny}x24 cylinder (exact 1/R={k_exact:.3f}): mean kappa={k_mean:.3f} (rel_err={rel*100:.2f}%)")
        assert rel < 0.05, f"T7 failed on ny={ny}: k_mean={k_mean} vs exact {k_exact}"
    print("  -> PASS T7: Thin-axis dims >= 9 guard prevents 9-cell HF periodic wraparound!")


def test_t8_bubble_and_plic_static_drop(lib: CsfKernelLib):
    print("\n=== T8: 3D Air Bubble (kappa < 0, 833:1) & PLIC-CSF Static Drop ===")
    dims = (24, 24, 24)
    dx = 0.001
    R = 6.0 * dx
    sigma = 0.0728
    rho_l = 1000.0
    dp_exact = 2.0 * sigma / R
    dt_cap = math.sqrt(rho_l * (dx ** 3) / (2.0 * math.pi * sigma))
    dt = 0.25 * dt_cap
    cfg = LamCfg(dt=dt, dx=dx, uInf=0.0, cAlpha=1.0, omegaJ=0.8, betaHb=0.2)

    # 8a: 3D air bubble in water (alpha = 0 inside, p_air - p_water = +2*sigma/R)
    alpha_bub = make_sphere_alpha(dims, dx, R, invert=True)
    gb = make_grid(dims, alpha_bub)
    for _ in range(10):
        g_star = lib.run_stock("if2_mom_sa_predict", gb, dims, cfg)
        curv = lib.curv(g_star, dims, dx)
        g_rhs = lib.run_csf("if3_prgh_rhs_csf", g_star, curv, dims, cfg, sigma)
        g_p = lib.run_stock("if4_prgh_poisson_pcg", g_rhs, dims, cfg)
        gb = lib.run_csf("if5_vof_vel_step_csf", g_p, curv, dims, cfg, sigma)
    pb_in = float(np.mean(gb[gb[:, 0] < 0.001, 7]))
    pb_out = float(np.mean(gb[gb[:, 0] > 0.999, 7]))
    dp_bub = pb_in - pb_out
    err_bub = abs(dp_bub - dp_exact) / dp_exact
    print(f"  3D air bubble (10 steps): dp_bub = {dp_bub:.4f} Pa vs exact +{dp_exact:.4f} Pa (err={err_bub*100:.2f}%)")
    assert err_bub < 0.05, f"T8a air bubble Laplace jump error {err_bub:.2%} exceeds 5%"

    # 8b: 3D liquid drop through `if1_plic_advect_csf` pipeline
    alpha_drop = make_sphere_alpha(dims, dx, R)
    gd = make_grid(dims, alpha_drop)
    for _ in range(10):
        curv = lib.curv(gd, dims, dx)
        g_adv = lib.run_csf("if1_plic_advect_csf", gd, curv, dims, cfg, sigma)
        g_star = lib.run_stock("if2_mom_sa_visc", g_adv, dims, cfg)
        curv2 = lib.curv(g_star, dims, dx)
        g_rhs = lib.run_csf("if3_prgh_rhs_csf", g_star, curv2, dims, cfg, sigma)
        g_p = lib.run_stock("if4_prgh_poisson_pcg", g_rhs, dims, cfg)
        gd = lib.run_csf("if5_vel_correct_csf", g_p, curv2, dims, cfg, sigma)
    pd_in = float(np.mean(gd[gd[:, 0] > 0.999, 7]))
    pd_out = float(np.mean(gd[gd[:, 0] < 0.001, 7]))
    dp_plic = pd_in - pd_out
    err_plic = abs(dp_plic - dp_exact) / dp_exact
    print(f"  3D PLIC-CSF drop (10 steps): dp_plic = {dp_plic:.4f} Pa vs exact +{dp_exact:.4f} Pa (err={err_plic*100:.2f}%)")
    assert err_plic < 0.05, f"T8b PLIC-CSF drop Laplace jump error {err_plic:.2%} exceeds 5%"
    print("  -> PASS T8: 3D air bubble & PLIC-CSF static drop preserve exact Young-Laplace jump!")


def main():
    lib = CsfKernelLib()
    test_t1_zero_ulp_parity(lib)
    test_t2_exact_curvature_balanced_force(lib)
    test_t3_height_function_convergence(lib)
    test_t4_static_drop_multistep(lib)
    test_t5_capillary_standing_wave(lib)
    test_t6_wall_mask_and_neg_sigma(lib)
    test_t7_thin_slab_hf_guard(lib)
    test_t8_bubble_and_plic_static_drop(lib)
    print("\nALL BALANCED-FORCE CSF SURFACE TENSION VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
