#!/usr/bin/env python3
"""
First-principles verification suite for Stretched-Grid Schnerr-Sauer (2001) Cavitation
+ Reboud (1998) Density-Ratio Damping in `lam_interfoam` (`IfSdfSCell`):

  C1: Exact 0-ULP parity when cavitation is disabled (`cV = cC = 0`) against stock
      `if2_sdf_stretched_mom_sst_predict`, `if4_sdf_stretched_prgh_mg`,
      `if4_sdf_stretched_prgh_poisson_pcg`, and `if5_sdf_stretched_vof_vel_step`.
  C2: Exact uniform-grid limit (`dxyz == (dx, dx, dx)`) parity between stretched cavitation
      kernels and uniform `if2_sdf_mom_sst_cav_predict`, `if4_sdf_prgh_mg_cav`,
      `if4_sdf_prgh_poisson_pcg_cav`, and `if5_sdf_cav_vof_vel_step`, plus constant-`alpha`
      non-solenoidal expansion/contraction invariance (no dilatation double-counting).
  C3: Stretched-grid vapor-pressure pinning (`p_abs >= p_v`), coupled `if4 -> if5` bounded
      vapor pocket growth & condensation (`alpha_l in [0, 1]`), solid-body & hydrostatic `gz`
      safety, and Reboud eddy-viscosity damping on an anisotropic `AR = 4:1` stretched grid.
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


class LamCav(ctypes.Structure):
    _fields_ = [
        ("dpCav", ctypes.c_double),
        ("pReg", ctypes.c_double),
        ("cV", ctypes.c_double),
        ("cC", ctypes.c_double),
        ("n0", ctypes.c_double),
        ("aNuc", ctypes.c_double),
    ]


class StretchedCavLib:
    KERNELS = (
        "if2_sdf_stretched_mom_sst_predict",
        "if2_sdf_stretched_mom_sst_cav_predict",
        "if4_sdf_stretched_prgh_mg",
        "if4_sdf_stretched_prgh_mg_cav",
        "if4_sdf_stretched_prgh_poisson_pcg",
        "if4_sdf_stretched_prgh_poisson_pcg_cav",
        "if5_sdf_stretched_vof_vel_step",
        "if5_sdf_stretched_cav_vof_vel_step",
        "if2_sdf_mom_sst_cav_predict",
        "if4_sdf_prgh_mg_cav",
        "if4_sdf_prgh_poisson_pcg_cav",
        "if5_sdf_cav_vof_vel_step",
    )

    def __init__(self, build_dir: str | None = None):
        self.lam = find_lam_bin()
        self.corpus = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")
        self.build_dir = build_dir or os.path.join(tempfile.gettempdir(), "lam_scav_verify")
        os.makedirs(self.build_dir, exist_ok=True)
        src_files = (
            os.path.join(ROOT, "stdlib", "vof.lam"),
            os.path.join(ROOT, "stdlib", "vof.lay"),
            os.path.join(ROOT, "stdlib", "turbulence.lam"),
            os.path.join(ROOT, "lam_interfoam", "interfoam.lam"),
            os.path.join(ROOT, "lam_interfoam", "interfoam.lay"),
        )
        newest_src = max(os.path.getmtime(p) for p in src_files if os.path.isfile(p))
        self.libs, self.fns = {}, {}
        for entry in self.KERNELS:
            kdir = os.path.join(self.build_dir, entry)
            so_path = os.path.join(kdir, f"lib{entry}.dylib")
            kc_path = os.path.join(kdir, "kernel.c")
            stale = (not os.path.isfile(so_path)) or (os.path.getmtime(so_path) < newest_src)
            if stale:
                os.makedirs(kdir, exist_ok=True)
                subprocess.run(
                    [self.lam, "compile", "-corpus", self.corpus, "-entry", entry, "-out", kdir],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                )
                subprocess.run(
                    ["cc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", kc_path, "-lm", "-o", so_path],
                    check=True,
                )
            lib = ctypes.CDLL(so_path)
            self.libs[entry] = lib
            self.fns[entry] = getattr(lib, f"lam_cfd__interfoam__{entry}")

        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_u32p = ctypes.POINTER(ctypes.c_uint32)
        self.fns["if2_sdf_stretched_mom_sst_predict"].argtypes = [ctypes.c_int32, c_dp, c_dp, LamDims, LamCfg, c_dp, c_dp, c_u32p]
        self.fns["if2_sdf_stretched_mom_sst_cav_predict"].argtypes = [ctypes.c_int32, c_dp, c_dp, LamDims, LamCfg, LamCav, c_dp, c_dp, c_u32p]
        self.fns["if2_sdf_mom_sst_cav_predict"].argtypes = [ctypes.c_int32, c_dp, c_dp, LamDims, LamCfg, LamCav, c_dp, c_dp, c_u32p]
        self.fns["if4_sdf_stretched_prgh_mg"].argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_dp, LamDims, LamCfg, c_i32p, c_i32p, c_i32p, c_i32p, c_dp, c_u32p,
        ]
        for k in ("if4_sdf_stretched_prgh_mg_cav", "if4_sdf_prgh_mg_cav"):
            self.fns[k].argtypes = [
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                c_dp, LamDims, LamCfg, LamCav, c_i32p, c_i32p, c_i32p, c_i32p, c_dp, c_u32p,
            ]
        for k in ("if4_sdf_stretched_prgh_poisson_pcg", "if5_sdf_stretched_vof_vel_step"):
            self.fns[k].argtypes = [ctypes.c_int32, c_dp, LamDims, LamCfg, c_dp, c_u32p]
        for k in (
            "if4_sdf_stretched_prgh_poisson_pcg_cav",
            "if5_sdf_stretched_cav_vof_vel_step",
            "if4_sdf_prgh_poisson_pcg_cav",
            "if5_sdf_cav_vof_vel_step",
        ):
            self.fns[k].argtypes = [ctypes.c_int32, c_dp, LamDims, LamCfg, LamCav, c_dp, c_u32p]

    @staticmethod
    def _p(arr: np.ndarray):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    @staticmethod
    def _pi(arr: np.ndarray):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    def call(self, name: str, *args):
        fb = ctypes.c_uint32(0)
        self.fns[name](*args, ctypes.byref(fb))
        assert fb.value == 0, f"{name} fault_bits={fb.value}"


def make_stretched_grid(dims, dx_arr, dy_arr, dz_arr, uniform_p=0.0, with_solid_and_gz=False):
    nx, ny, nz = dims
    n = nx * ny * nz
    g = np.zeros((n, 18), dtype=np.float64)
    z_centers = np.cumsum(dz_arr) - 0.5 * dz_arr
    z_mid = 0.5 * float(np.sum(dz_arr))
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                idx = (ix * ny + iy) * nz + iz
                is_solid = with_solid_and_gz and (ix == 4 and iy == 3 and iz == 2)
                g[idx, 0] = 0.995 if (2 <= ix <= nx - 3 and 2 <= iy <= ny - 3 and 2 <= iz <= nz - 3) else 1.0
                g[idx, 1] = 1.0e-4
                g[idx, 2] = 9.81 * (z_centers[iz] - z_mid) if with_solid_and_gz else 0.0
                g[idx, 3] = 0.25 if (ix == 0 or ix == nx - 1) else 0.0
                g[idx, 4] = -0.005 if is_solid else 0.5
                g[idx, 5] = 1.0 if is_solid else 0.0
                g[idx, 6] = 0.0 if is_solid else 8.0
                g[idx, 7] = 0.0 if is_solid else 0.2 * math.sin(ix + iy)
                g[idx, 8] = 0.0 if is_solid else 0.1 * math.cos(iy - iz)
                g[idx, 9] = 0.0 if is_solid else (uniform_p if (3 <= ix <= nx - 4 and 2 <= iy <= ny - 3 and 2 <= iz <= nz - 3) else 0.0)
                g[idx, 10] = g[idx, 9]
                g[idx, 11] = 0.0
                g[idx, 12:15] = 0.0 if is_solid else 1.0
                g[idx, 15] = dx_arr[ix]
                g[idx, 16] = dy_arr[iy]
                g[idx, 17] = dz_arr[iz]
    return g


def main():
    lib = StretchedCavLib()
    dims = (10, 8, 8)
    n = dims[0] * dims[1] * dims[2]
    d_st = LamDims(*dims)

    def _mg_lvl_sizes(nx, ny, nz):
        out = []
        cx, cy, cz = nx, ny, nz
        for _ in range(4):
            cx = max((cx + 1) // 2, 1)
            cy = max((cy + 1) // 2, 1)
            cz = max((cz + 1) // 2, 1)
            out.append(cx * cy * cz)
        return out

    n1, n2, n3, n4 = _mg_lvl_sizes(*dims)
    s1 = np.zeros(n1, dtype=np.int32)
    s2 = np.zeros(n2, dtype=np.int32)
    s3 = np.zeros(n3, dtype=np.int32)
    s4 = np.zeros(n4, dtype=np.int32)
    dx_a = np.array([0.04, 0.03, 0.02, 0.015, 0.01, 0.01, 0.015, 0.02, 0.03, 0.04])
    dy_a = np.full(dims[1], 0.04)
    dz_a = np.array([0.04, 0.03, 0.02, 0.01, 0.01, 0.02, 0.03, 0.04])
    g = make_stretched_grid(dims, dx_a, dy_a, dz_a, uniform_p=-6000.0, with_solid_and_gz=True)
    kw = np.zeros((n, 2), dtype=np.float64)
    kw[:, 0] = 0.01
    kw[:, 1] = 50.0

    cfg = LamCfg(dt=2.0e-4, dx=0.02, uInf=8.0, cAlpha=1.0, omegaJ=0.8, betaHb=0.2)
    cav_off = LamCav(dpCav=4000.0, pReg=100.0, cV=0.0, cC=0.0, n0=1.0e11, aNuc=5.0e-4)
    cav_on = LamCav(dpCav=4000.0, pReg=100.0, cV=1.0, cC=1.0, n0=1.0e11, aNuc=5.0e-4)

    # C1: 0-ULP parity when cavitation disabled
    print("=== C1: Exact 0-ULP Parity When Cavitation Disabled (cV = cC = 0) ===")
    g_s, kw_s = np.zeros_like(g), np.zeros_like(kw)
    g_c, kw_c = np.zeros_like(g), np.zeros_like(kw)
    lib.call("if2_sdf_stretched_mom_sst_predict", n, lib._p(g), lib._p(kw), d_st, cfg, lib._p(g_s), lib._p(kw_s))
    lib.call("if2_sdf_stretched_mom_sst_cav_predict", n, lib._p(g), lib._p(kw), d_st, cfg, cav_off, lib._p(g_c), lib._p(kw_c))
    d2 = max(float(np.max(np.abs(g_s - g_c))), float(np.max(np.abs(kw_s - kw_c))))
    print(f"  if2_sdf_stretched_mom_sst_cav_predict vs stock: max_diff = {d2:.3e}")
    assert d2 == 0.0

    m_s, m_c = np.zeros_like(g), np.zeros_like(g)
    lib.call("if4_sdf_stretched_prgh_mg", n, n1, n2, n3, n4, lib._p(g), d_st, cfg, lib._pi(s1), lib._pi(s2), lib._pi(s3), lib._pi(s4), lib._p(m_s))
    lib.call("if4_sdf_stretched_prgh_mg_cav", n, n1, n2, n3, n4, lib._p(g), d_st, cfg, cav_off, lib._pi(s1), lib._pi(s2), lib._pi(s3), lib._pi(s4), lib._p(m_c))
    dm = float(np.max(np.abs(m_s - m_c)))
    print(f"  if4_sdf_stretched_prgh_mg_cav vs stock:         max_diff = {dm:.3e}")
    assert dm == 0.0

    p_s, p_c = np.zeros_like(g), np.zeros_like(g)
    lib.call("if4_sdf_stretched_prgh_poisson_pcg", n, lib._p(g), d_st, cfg, lib._p(p_s))
    lib.call("if4_sdf_stretched_prgh_poisson_pcg_cav", n, lib._p(g), d_st, cfg, cav_off, lib._p(p_c))
    d4 = float(np.max(np.abs(p_s - p_c)))
    print(f"  if4_sdf_stretched_prgh_poisson_pcg_cav vs stock: max_diff = {d4:.3e}")
    assert d4 == 0.0

    v_s, v_c = np.zeros_like(g), np.zeros_like(g)
    lib.call("if5_sdf_stretched_vof_vel_step", n, lib._p(g), d_st, cfg, lib._p(v_s))
    lib.call("if5_sdf_stretched_cav_vof_vel_step", n, lib._p(g), d_st, cfg, cav_off, lib._p(v_c))
    d5 = float(np.max(np.abs(v_s - v_c)))
    print(f"  if5_sdf_stretched_cav_vof_vel_step vs stock:    max_diff = {d5:.3e}")
    assert d5 == 0.0
    print("  -> PASS C1: Exact 0-ULP parity across all 4 stretched cavitation kernels when disabled!")

    # C2: Uniform-grid limit (`dxyz == (dx, dx, dx)`) parity vs uniform `*_cav` kernels + non-solenoidal constant-alpha invariance
    print("\n=== C2: Uniform-Grid Limit (dxyz == dx) Parity & Non-Solenoidal Dilatation Exactness ===")
    gu = make_stretched_grid(dims, np.full(dims[0], 0.02), np.full(dims[1], 0.02), np.full(dims[2], 0.02), uniform_p=-6000.0)
    gu[:, 0] = 0.65  # mixture so Reboud damping & dilatation term are strongly active
    gu15 = np.ascontiguousarray(gu[:, :15])
    out_sc, kw_sc = np.zeros_like(gu), np.zeros_like(kw)
    out_uc, kw_uc = np.zeros_like(gu15), np.zeros_like(kw)
    lib.call("if2_sdf_stretched_mom_sst_cav_predict", n, lib._p(gu), lib._p(kw), d_st, cfg, cav_on, lib._p(out_sc), lib._p(kw_sc))
    lib.call("if2_sdf_mom_sst_cav_predict", n, lib._p(gu15), lib._p(kw), d_st, cfg, cav_on, lib._p(out_uc), lib._p(kw_uc))
    du2 = max(float(np.max(np.abs(out_sc[:, :15] - out_uc))), float(np.max(np.abs(kw_sc - kw_uc))))
    print(f"  if2_sdf_stretched_mom_sst_cav vs uniform:       max_diff = {du2:.3e}")
    assert du2 < 1e-11

    mu_sc, mu_uc = np.zeros_like(gu), np.zeros_like(gu15)
    lib.call("if4_sdf_stretched_prgh_mg_cav", n, n1, n2, n3, n4, lib._p(gu), d_st, cfg, cav_on, lib._pi(s1), lib._pi(s2), lib._pi(s3), lib._pi(s4), lib._p(mu_sc))
    lib.call("if4_sdf_prgh_mg_cav", n, n1, n2, n3, n4, lib._p(gu15), d_st, cfg, cav_on, lib._pi(s1), lib._pi(s2), lib._pi(s3), lib._pi(s4), lib._p(mu_uc))
    dum = float(np.max(np.abs(mu_sc[:, :15] - mu_uc)))
    print(f"  if4_sdf_stretched_prgh_mg_cav vs uniform:       max_diff = {dum:.3e}")
    assert dum < 1e-11

    pu_sc, pu_uc = np.zeros_like(gu), np.zeros_like(gu15)
    lib.call("if4_sdf_stretched_prgh_poisson_pcg_cav", n, lib._p(gu), d_st, cfg, cav_on, lib._p(pu_sc))
    lib.call("if4_sdf_prgh_poisson_pcg_cav", n, lib._p(gu15), d_st, cfg, cav_on, lib._p(pu_uc))
    du4 = float(np.max(np.abs(pu_sc[:, :15] - pu_uc)))
    print(f"  if4_sdf_stretched_prgh_poisson_pcg_cav vs unif: max_diff = {du4:.3e}")
    assert du4 < 1e-11

    vu_sc, vu_uc = np.zeros_like(gu), np.zeros_like(gu15)
    lib.call("if5_sdf_stretched_cav_vof_vel_step", n, lib._p(pu_sc), d_st, cfg, cav_on, lib._p(vu_sc))
    lib.call("if5_sdf_cav_vof_vel_step", n, lib._p(pu_uc), d_st, cfg, cav_on, lib._p(vu_uc))
    du5 = float(np.max(np.abs(vu_sc[:, :15] - vu_uc)))
    print(f"  if5_sdf_stretched_cav_vof_vel_step vs uniform:  max_diff = {du5:.3e}")
    assert du5 < 1e-11

    # Pure non-solenoidal constant-alpha = 0.50 expansion/contraction at p == p_v (zero mass transfer):
    # exact advective form d(alpha)/dt + div(alpha*u) - alpha*div(u) = 0 MUST preserve alpha == 0.500000!
    g_ns = make_stretched_grid(dims, dx_a, dy_a, dz_a, uniform_p=-4000.0)
    g_ns[:, 0] = 0.50
    g_ns[:, 3] = 0.0
    g_ns[:, 9] = -4000.0  # exactly p_v -> lamV = lamC = 0 while useCav == true!
    g_ns[:, 10] = -4000.0
    for ix in range(dims[0]):
        for iy in range(dims[1]):
            for iz in range(dims[2]):
                idx = (ix * dims[1] + iy) * dims[2] + iz
                g_ns[idx, 6] = 2.0 * math.sin(2.0 * math.pi * ix / dims[0])
                g_ns[idx, 7] = 0.0
                g_ns[idx, 8] = 0.0
    v_ns = np.zeros_like(g_ns)
    lib.call("if5_sdf_stretched_cav_vof_vel_step", n, lib._p(g_ns), d_st, cfg, cav_on, lib._p(v_ns))
    ns_drift = float(np.max(np.abs(v_ns[:, 0] - 0.50)))
    print(f"  Non-solenoidal constant-alpha=0.50 drift on 4:1 grid: max|alpha - 0.5| = {ns_drift:.3e}")
    assert ns_drift < 1e-12
    print("  -> PASS C2: Exact uniform-grid parity & zero non-solenoidal dilatation drift verified!")

    # C3: Active cavitation pinning + coupled if4->if5 vaporization + condensation + Reboud damping on 4:1 grid
    print("\n=== C3: Stretched 4:1 Grid Pinning, Coupled Vaporization, Condensation & Reboud Damping ===")
    g_cav = make_stretched_grid(dims, dx_a, dy_a, dz_a, uniform_p=-7000.0, with_solid_and_gz=True)
    g_cav[:, 11] = np.where((g_cav[:, 4] > 0.0) & (g_cav[:, 9] < -5000.0), 50.0, 0.0)
    p_nocav = np.zeros_like(g_cav)
    p_withcav = np.zeros_like(g_cav)
    lib.call("if4_sdf_stretched_prgh_poisson_pcg", n, lib._p(g_cav), d_st, cfg, lib._p(p_nocav))
    lib.call("if4_sdf_stretched_prgh_poisson_pcg_cav", n, lib._p(g_cav), d_st, cfg, cav_on, lib._p(p_withcav))
    fluid = g_cav[:, 4] > 0.0
    pmin_no = float(np.min(p_nocav[fluid, 9]))
    pmin_cav = float(np.min(p_withcav[fluid, 9]))

    # Coupled if4 -> if5 vaporization
    v_vap = np.zeros_like(g_cav)
    lib.call("if5_sdf_stretched_cav_vof_vel_step", n, lib._p(p_withcav), d_st, cfg, cav_on, lib._p(v_vap))
    a_vap_min = float(np.min(v_vap[fluid, 0]))
    a_vap_max = float(np.max(v_vap[fluid, 0]))

    # Condensation: vapor pocket alpha = 0.50 subjected to high pressure p_rgh = +2000 Pa > p_v (-4000 Pa)
    g_cond = make_stretched_grid(dims, dx_a, dy_a, dz_a, uniform_p=2000.0, with_solid_and_gz=True)
    g_cond[:, 0] = 0.50
    g_cond[:, 6:9] = 0.0
    v_cond = np.zeros_like(g_cond)
    lib.call("if5_sdf_stretched_cav_vof_vel_step", n, lib._p(g_cond), d_st, cfg, cav_on, lib._p(v_cond))
    interior = (g_cond[:, 4] > 0.0) & (g_cond[:, 3] == 0.0)
    a_cond_min = float(np.min(v_cond[interior, 0]))
    a_cond_max = float(np.max(v_cond[interior, 0]))

    # Check Reboud damping on a 50% vapor-liquid mixture cell
    g_mix = g_cav.copy()
    g_mix[:, 0] = 0.50
    o_no, kw_no = np.zeros_like(g_mix), np.zeros_like(kw)
    o_rb, kw_rb = np.zeros_like(g_mix), np.zeros_like(kw)
    lib.call("if2_sdf_stretched_mom_sst_cav_predict", n, lib._p(g_mix), lib._p(kw), d_st, cfg, cav_off, lib._p(o_no), lib._p(kw_no))
    lib.call("if2_sdf_stretched_mom_sst_cav_predict", n, lib._p(g_mix), lib._p(kw), d_st, cfg, cav_on, lib._p(o_rb), lib._p(kw_rb))
    idx_mid = (5 * dims[1] + 4) * dims[2] + 4
    nu_ratio = float(o_rb[idx_mid, 1] / max(o_no[idx_mid, 1], 1e-18))
    rho_m = 1.2 + 0.50 * (1000.0 - 1.2)
    f_reb_exact = (1.2 + (0.50 ** 10) * (1000.0 - 1.2)) / rho_m

    print(f"  Throat min p_rgh: no-cav = {pmin_no:.1f} Pa -> with-cav = {pmin_cav:.1f} Pa (p_v ~ -4000.0 Pa)")
    print(f"  Coupled vaporization alpha_l range: [{a_vap_min:.4f}, {a_vap_max:.4f}] (vapor generated!)")
    print(f"  Condensation from 0.50 at +2 kPa:   [{a_cond_min:.4f}, {a_cond_max:.4f}] (strictly > 0.50, <= 1.0)")
    print(f"  Reboud (1998) nu_t ratio at alpha=0.50: {nu_ratio:.4f} (exact theory = {f_reb_exact:.4f})")
    assert pmin_cav > pmin_no + 1000.0 and pmin_cav > -4500.0
    assert 0.0 <= a_vap_min < 0.99 and a_vap_max <= 1.0
    assert 0.505 < a_cond_min and a_cond_max <= 1.0
    assert abs(nu_ratio - f_reb_exact) / f_reb_exact < 0.05
    print("  -> PASS C3: Stretched-grid cavitation physics verified!")

    print("\nALL STRETCHED-GRID CAVITATION VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
