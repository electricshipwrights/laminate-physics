#!/usr/bin/env python3
"""
Phase 1 (M1) Literature & Closed-Form Analytic Hydrodynamic Validation Suite
for Laminate v2 (`lam_kochin`, `lam_ad`, `lam_hydro`, `lam_froude`).

Validates compiled Laminate v2 kernels (64-bit C99 oracle + live Apple Silicon
Metal `df64`/`f32` GPU) against:
  [analytic]
    - A1. Exact closed-form single-panel Kochin Fourier-Laplace integral (`k1` + `k3`)
    - A2. Exact closed-form Katz-Plotkin / Hess-Smith square-panel potential (`f7`, `f2`, `f1`)
          + Wieselsberger rigid-lid / zero-potential free-surface duality (VALIDATION #20)
          + extreme G2 geometry checks (thin foil panel, near-waterline, transom corner)
  [hydro]
    - H1. Analytical Wigley exact hydrostatics V, z_CB, BM_L (VALIDATION #1A, `m1_hull_hydro_bml`)
    - H2. Scribanti (1904) wall-sided box barge GZ(5..25 deg), GM_0, BM_L (VALIDATION #19, `m1` + `g5`)
    - H3. Southampton NPL 10-model Report 71 hydrostatics Cb & slenderness (VALIDATION #34, `m1`)
  [kochin]
    - K1. Thin Wigley (B/L=0.02) vs exact Michell (1898) integral (VALIDATION #1B, `<= 0.6%`)
    - K2. Standard Wigley (L=2.5m) vs Kajitani et al. (1983) / ITTC (VALIDATION #2)
    - K3. Wigley Catamaran wave interference tau(S/L, Fn) (Insel & Molland 1992, VALIDATION #3A)
    - K4. Exact Digitized Southampton NPL 4b Catamaran spacing sweep (Molland et al. 1994, VALIDATION #35)
    - K5. Kelvin wake (`k5_kelvin_wake`) energy-flux vs `k4`, Wehausen & Laitone stationary phase,
          and 2D Fourier Kelvin Green's function (via `scripts/validate_kelvin_wake.py`)
  [ad]
    - AD1. `lam_ad/kochin_ad.lay` `kochinMeshRw` parity vs `k4_wave_resistance` + central-FD vertex
           gradient check on Thin Wigley panel mesh

Usage:
  python3 scripts/run_validation.py                        # C99 + Metal parity (all suites)
  python3 scripts/run_validation.py --backend c            # 64-bit C99 oracle only
  python3 scripts/run_validation.py --only analytic,hydro  # Targeted subset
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


def gl9_grid_flat() -> list[float]:
    s = math.sqrt(3.0 / 5.0)
    g1 = [-s, 0.0, s]
    w1 = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
    out: list[float] = []
    for i in range(3):
        for j in range(3):
            out.extend([g1[i], g1[j], w1[i] * w1[j]])
    return out


def wave_quadrature_nodes(
    nu: float,
    y_extent: float,
    x_extent: float,
    min_depth: float,
    phase_per_panel: float = 2.0,
    kappa_tail_factor: float = 300.0,
    max_panels: int = 600,
) -> tuple[list[float], list[float]]:
    """Matches Chine `waveQuadratureNodes` (6-node composite Gauss-Legendre)."""
    y_ext = max(y_extent, 1e-6)
    x_ext = max(x_extent, 1e-6)
    min_d = max(min_depth, 1e-4)

    def phase_rate(sig: float) -> float:
        root = math.sqrt(nu + sig * sig)
        return y_ext * (nu + 2.0 * sig * sig) / root + x_ext * math.sqrt(nu) * sig / root

    edges = [0.0]
    sig_decayed = math.sqrt(12.0 / min_d)
    sig_max = math.sqrt(kappa_tail_factor / min_d)
    while edges[-1] < sig_decayed and len(edges) <= max_panels + 1:
        sig = edges[-1]
        step = phase_per_panel / max(phase_rate(sig), 1e-12)
        step = phase_per_panel / max(phase_rate(sig + step), 1e-12)
        edges.append(sig + step)
    while edges[-1] < sig_max:
        edges.append(edges[-1] * 1.25)

    nodes, weights = [], []
    for p in range(len(edges) - 1):
        half = 0.5 * (edges[p + 1] - edges[p])
        mid = 0.5 * (edges[p + 1] + edges[p])
        for k in range(6):
            nodes.append(mid + half * GL6_NODES[k])
            weights.append(half * GL6_WEIGHTS[k])
    return nodes, weights


def exact_michell_wigley(
    L: float,
    B: float,
    T: float,
    U: float,
    rho: float = 1025.0,
    g: float = 9.80665,
    n_quad: int = 2000,
) -> float:
    """Exact Michell (1898) thin-ship wave resistance integral for a Wigley hull."""
    k0 = g / (U * U)
    u_max = max(4.2, math.acosh(max(1.0, math.sqrt(25.0 / max(k0 * T, 1e-4)))))

    def integrand(u: float) -> float:
        lam = math.cosh(u)
        lam2 = lam * lam
        kx = k0 * lam
        kappa = k0 * lam2
        a = 0.5 * kx * L
        if abs(a) < 1e-4:
            jx_f = (a / 3.0) * (1.0 - a * a / 10.0)
        else:
            jx_f = (math.sin(a) - a * math.cos(a)) / (a * a)
        jx = -2.0 * B * jx_f
        b = kappa * T
        if b < 1e-3:
            iz_f = (2.0 / 3.0) - 0.25 * b + (1.0 / 15.0) * b * b
        else:
            eb = 0.0 if b > 80.0 else math.exp(-b)
            iz_f = (1.0 / b) - (2.0 / (b ** 3)) + (2.0 / (b ** 3)) * (1.0 + b) * eb
        jt = jx * (T * iz_f)
        return lam2 * jt * jt

    m = n_quad if n_quad % 2 == 0 else n_quad + 1
    h = u_max / m
    total = integrand(0.0) + integrand(u_max)
    for i in range(1, m):
        total += (4.0 if i % 2 == 1 else 2.0) * integrand(i * h)
    return (4.0 * rho * g * g / (math.pi * U * U)) * total * (h / 3.0)


def transom_closure_params(depth: float, U: float, g: float = 9.80665, mode: str = "auto") -> tuple[float, float]:
    """Returns (closureWeight, hollowLength) matching HullMesh.swift."""
    if depth <= 1e-9 or mode == "none":
        return 0.0, 0.0
    nu = g / max(U * U, 1e-12)
    hollow = 0.30 * 2.0 * math.pi / nu
    if mode == "auto":
        fr_t = 1.0 / math.sqrt(nu * (depth + 1e-9))
        t = max(0.0, min(1.0, (fr_t - 2.0) / (3.5 - 2.0)))
        dryness = t * t * (3.0 - 2.0 * t)
        return dryness, hollow
    if mode == "doctorsMaki":
        fn_t2 = 1.0 / (nu * (depth + 1e-6))
        arg = 0.30 * fn_t2 * ((fn_t2 + 1e-6) ** 0.25)
        dryness = 1.0 if arg > 18.0 else math.tanh(arg)
        return dryness, hollow
    return 1.0, 0.0


def eval_kochin_rw(
    cache: KernelCache,
    mesh: dict,
    U: float,
    rho: float,
    g: float,
    length_scales: list[float] | None = None,
    tr_mode: str = "none",
    backends: list[str] = ["c", "metal"],
    quad9_cache: dict[int, list[float]] | None = None,
) -> dict[str, float]:
    """Evaluates `k1_quad_gauss9` + `k4_wave_resistance` on requested backends."""
    quads = mesh["quads"]
    P = len(quads)
    mesh_id = id(mesh)
    if quad9_cache is not None and mesh_id in quad9_cache:
        q9_c = quad9_cache[mesh_id]
    else:
        flat_quads = [c for q in quads for p in q for c in p]
        q9_c, flt_k1 = cache.run(
            "lam_kochin/kochin.lay",
            "k1_quad_gauss9",
            flat_quads + gl9_grid_flat() + [0.0],
            dims={"P": P},
            backend="c",
        )
        require(flt_k1 == 0, f"k1_quad_gauss9 C99 fault=0x{flt_k1:x}")
        if "metal" in backends:
            q9_m, flt_k1m = cache.run(
                "lam_kochin/kochin.lay",
                "k1_quad_gauss9",
                flat_quads + gl9_grid_flat() + [0.0],
                dims={"P": P},
                backend="metal",
            )
            require(flt_k1m == 0, f"k1_quad_gauss9 Metal fault=0x{flt_k1m:x}")
            require(max_vec_rel_err(q9_m, q9_c, 1e-10) < 1e-6, "k1_quad_gauss9 Metal vs C99 parity failed")
        if quad9_cache is not None:
            quad9_cache[mesh_id] = q9_c

    ls = length_scales or mesh.get("length_scales") or mesh["default_length_scales"]
    nu = g / (U * U)
    sigmas, weights = wave_quadrature_nodes(nu, ls[0], ls[1], ls[2])
    M = len(sigmas)

    tr_w, tr_h = transom_closure_params(mesh.get("transom_depth_m", 0.0), U, g, tr_mode)
    y_sym = 1.0 if mesh.get("y_symmetric", True) else 0.0

    # Pack KochinBodyPanel[P] = PanelCoeffs5(5) + QuadSample[9](36) = 41 doubles/panel
    body_flat: list[float] = []
    for p_idx, uc in enumerate(mesh["unit_coeffs"]):
        body_flat.extend([U * uc[0], U * uc[1], U * uc[2], U * uc[3], uc[4]])
        body_flat.extend(q9_c[p_idx * 36 : (p_idx + 1) * 36])
    wake_dummy = [0.0] * 8  # W=1 zero wake segment
    wave_params = [U, rho, g, tr_w, tr_h, y_sym]
    sw_flat = [v for s, w in zip(sigmas, weights) for v in (s, w)]
    in_vals = body_flat + wake_dummy + wave_params + sw_flat

    out: dict[str, float] = {}
    for bk in backends:
        res, flt = cache.run(
            "lam_kochin/kochin.lay",
            "k4_wave_resistance",
            in_vals,
            dims={"P": P, "W": 1, "M": M},
            backend=bk,
        )
        require(flt == 0, f"k4_wave_resistance ({bk}) fault=0x{flt:x}")
        out[bk] = res[0]
    return out


# =============================================================================
# Suite 1: Analytic Closed-Form Single-Panel & Duality Checks
# =============================================================================

def run_analytic_suite(cache: KernelCache, backends: list[str], gates: dict) -> list[str]:
    failures: list[str] = []
    print("=== Suite A: Tight Closed-Form Analytic Single-Panel & Duality Checks ===")

    # A1. Exact single-panel Kochin Fourier-Laplace integral
    # Vertical rectangular panel [x0, x1] x [z0, z1] at y = y0 with unit source strength (aSig = area).
    # Sized so kappa*dz <= 0.4 across all 16 modes where 3x3 Gauss-Legendre is exact to < 1e-10.
    x0, x1 = 0.70, 0.80
    z0, z1 = -0.38, -0.30
    y0 = 0.35
    quad_rect = [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]
    area = (x1 - x0) * (z1 - z0)

    q9_c, flt = cache.run(
        "lam_kochin/kochin.lay",
        "k1_quad_gauss9",
        [c for p in quad_rect for c in p] + gl9_grid_flat() + [0.0],
        dims={"P": 1},
        backend="c",
    )
    require(flt == 0, f"A1 k1_quad_gauss9 C99 fault=0x{flt:x}")
    nu = 9.80665 / (5.0 * 5.0)
    sigmas = [0.05 + 0.18 * i for i in range(16)]
    M = len(sigmas)
    # Note: PanelCoeffs5 stores aSig = area * sigma; quadGauss9 weights sum to 1.0 (normalized),
    # so panelModeEval computes aSig * sum(w_q * exp(k*z) * cis(-kx*x -/+ ky*y)) = sigma * integral_S ...
    bp_flat = [area, 0.0, 0.0, 0.0, 0.0] + q9_c
    in_k3 = bp_flat + [0.0] * 8 + [nu, 1.0, 0.0] + sigmas

    exact_flat: list[float] = []
    for sig in sigmas:
        kappa = nu + sig * sig
        kx = math.sqrt(nu * kappa)
        ky = sig * math.sqrt(kappa)
        iz = (math.exp(kappa * z1) - math.exp(kappa * z0)) / kappa
        ix = (cmath.exp(-1j * kx * x1) - cmath.exp(-1j * kx * x0)) / (-1j * kx)
        ep = iz * ix * cmath.exp(-1j * ky * y0)
        em = iz * ix * cmath.exp(+1j * ky * y0)
        exact_flat.extend([ep.real, ep.imag, em.real, em.imag])

    res_by_bk = {}
    for bk in backends:
        out_k3, flt_k3 = cache.run("lam_kochin/kochin.lay", "k3_kochin_spectrum", in_k3, dims={"P": 1, "W": 1, "M": M}, backend=bk)
        res_by_bk[bk] = out_k3
        err_exact = max_vec_rel_err(out_k3, exact_flat, floor=1e-10)
        ok = (flt_k3 == 0) and (err_exact < 1e-7)
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] A1 single-panel Kochin exact integral ({bk:5s}): max_rel={err_exact:.3e}, fault=0x{flt_k3:x}")
        if not ok:
            failures.append(f"A1 Kochin single-panel ({bk}): err={err_exact:.3e}, fault=0x{flt_k3:x}")
    if "c" in res_by_bk and "metal" in res_by_bk:
        par = max_vec_rel_err(res_by_bk["metal"], res_by_bk["c"], floor=1e-10)
        ok = par < gates["G2_backend_parity_rel"]
        print(f"  [{'PASS' if ok else 'FAIL'}] A1 Metal df64 vs C99 parity: max_rel={par:.3e}")
        if not ok:
            failures.append(f"A1 Metal vs C99 parity: {par:.3e}")

    # A2. Exact single-panel Katz-Plotkin / Hess-Smith square-panel potential on normal axis
    # Square [-a, a]^2 in z = 0 plane, normal +z (0, 0, 1).
    # Exact: B(h) = -(1/(4*pi)) * [8*a*asinh(a/sqrt(a^2+h^2)) - 4*h*atan(a^2/(h*sqrt(2*a^2+h^2)))]
    #        C(h) = +(1/(4*pi)) * 4*atan(a^2/(h*sqrt(2*a^2+h^2)))  (sign matches Katz-Plotkin outward normal)
    a = 0.5
    sq_quad = [[-a, -a, 0.0], [a, -a, 0.0], [a, a, 0.0], [-a, a, 0.0]]
    sq_area = 4.0 * a * a
    sq_diag = math.sqrt(2.0) * 2.0 * a
    geom_flat = [c for p in sq_quad for c in p] + [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, sq_area, sq_diag]

    def exact_square_bc_a(a_half: float, h: float) -> tuple[float, float]:
        if h == 0.0:
            b_ex = -(1.0 / (4.0 * math.pi)) * (8.0 * a_half * math.asinh(1.0))
            return b_ex, -0.5
        s = math.atan((a_half * a_half) / (h * math.sqrt(2.0 * a_half * a_half + h * h)))
        i_src = 8.0 * a_half * math.asinh(a_half / math.sqrt(a_half * a_half + h * h)) - 4.0 * h * s
        return -i_src / (4.0 * math.pi), (4.0 * s) / (4.0 * math.pi)

    def exact_square_bc(h: float) -> tuple[float, float]:
        return exact_square_bc_a(a, h)

    max_near_c = 0.0
    max_far_c = 0.0
    max_par_a2 = 0.0
    for h in [0.05, 0.25, 1.0, 15.0]:
        b_ex, c_ex = exact_square_bc(h)
        vals = [0.0, 0.0, h] + geom_flat + [1.0]
        r_c, f_c = cache.run("lam_froude/froude.lay", "f7_quad_1img", vals, backend="c")
        require(f_c == 0, f"A2 f7_quad_1img C99 fault=0x{f_c:x}")
        e_b = rel_err(r_c[0], b_ex)
        e_c = rel_err(r_c[1], c_ex)
        if h <= 1.0:
            max_near_c = max(max_near_c, e_b, e_c)
        else:
            max_far_c = max(max_far_c, e_b, e_c)
        if "metal" in backends:
            r_m, f_m = cache.run("lam_froude/froude.lay", "f7_quad_1img", vals, backend="metal")
            require(f_m == 0, f"A2 f7_quad_1img Metal fault=0x{f_m:x}")
            max_par_a2 = max(max_par_a2, max_vec_rel_err(r_m, r_c, 1e-10))

    ok_c = (max_near_c < 1e-11) and (max_far_c < 2e-3)
    print(f"  [{'PASS' if ok_c else 'FAIL'}] A2 Hess-Smith square-panel exact B,C (C99):   near_rel={max_near_c:.3e}, far_rel={max_far_c:.3e}")
    if not ok_c:
        failures.append(f"A2 square-panel C99: near={max_near_c:.3e}, far={max_far_c:.3e}")
    if "metal" in backends:
        ok_m = max_par_a2 < 2e-6  # F32 kernel
        print(f"  [{'PASS' if ok_m else 'FAIL'}] A2 Hess-Smith square-panel (Metal vs C99): max_rel={max_par_a2:.3e}")
        if not ok_m:
            failures.append(f"A2 square-panel Metal vs C99: {max_par_a2:.3e}")

    # A3. VALIDATION #20 — Method-of-Images physical verification (Wieselsberger rigid lid,
    # zero-potential free surface, exact analytic image superposition, and y-symmetry plane BC).
    # Horizontal square [-0.2, 0.2]^2 at z = -0.8, normal +z; free surface at z = 0 (twoSurfZ = 0.0).
    a_sub = 0.2
    sub_quad = [[-a_sub, -a_sub, -0.8], [a_sub, -a_sub, -0.8], [a_sub, a_sub, -0.8], [-a_sub, a_sub, -0.8]]
    sub_geom = [c for p in sub_quad for c in p] + [0.0, 0.0, -0.8, 0.0, 0.0, 1.0, 4.0 * a_sub * a_sub, 2.0 * a_sub * math.sqrt(2.0)]
    # Exact on-axis analytic superposition at z_q = -0.4: real panel at h1 = 0.4, z-image at h2 = 1.2 (normal -z -> same C sign)
    b1, c1 = exact_square_bc_a(a_sub, 0.4)
    b2, c2 = exact_square_bc_a(a_sub, 1.2)
    ex_gnd = [b1 + b2, c1 + c2]
    ex_fs = [b1 - b2, c1 - c2]
    # Off-axis panel shifted to y_c = 0.5 for y-symmetry plane verification at y = 0
    y_quad = [[-a_sub, 0.5 - a_sub, -0.8], [a_sub, 0.5 - a_sub, -0.8], [a_sub, 0.5 + a_sub, -0.8], [-a_sub, 0.5 + a_sub, -0.8]]
    y_geom = [c for p in y_quad for c in p] + [0.0, 0.5, -0.8, 0.0, 0.0, 1.0, 4.0 * a_sub * a_sub, 2.0 * a_sub * math.sqrt(2.0)]

    for bk in backends:
        tol_a3 = 1e-11 if bk == "c" else 5e-6
        # (1) Exact on-axis analytic rigid-lid (+1) and zero-potential (-1) image superposition
        r_gnd, f1 = cache.run("lam_froude/froude.lay", "f2_katz_plotkin_4img", [0.0, 0.0, -0.4] + sub_geom + [1.0, 1.0, 0.0, 1.0, 0.0], backend=bk)
        r_fs, f2 = cache.run("lam_froude/froude.lay", "f2_katz_plotkin_4img", [0.0, 0.0, -0.4] + sub_geom + [-1.0, 1.0, 0.0, 1.0, 0.0], backend=bk)
        err_gnd = max_vec_rel_err(r_gnd, ex_gnd, 1e-10)
        err_fs = max_vec_rel_err(r_fs, ex_fs, 1e-10)
        # (2) Off-axis free-surface boundary conditions on z = 0: phi_fs(z=0) == 0 and d(phi_gnd)/dz|_{z=0} == 0
        r_fs_surf, f3 = cache.run("lam_froude/froude.lay", "f2_katz_plotkin_4img", [0.6, 0.3, 0.0] + sub_geom + [-1.0, 1.0, 0.0, 1.0, 0.0], backend=bk)
        dz_bc = 1e-4 if bk == "c" else 2e-3
        r_gp, f4 = cache.run("lam_froude/froude.lay", "f2_katz_plotkin_4img", [0.6, 0.3, +dz_bc] + sub_geom + [1.0, 1.0, 0.0, 1.0, 0.0], backend=bk)
        r_gm, f5 = cache.run("lam_froude/froude.lay", "f2_katz_plotkin_4img", [0.6, 0.3, -dz_bc] + sub_geom + [1.0, 1.0, 0.0, 1.0, 0.0], backend=bk)
        err_fs_bc = max(abs(r_fs_surf[0]), abs(r_fs_surf[1]))
        err_gnd_neumann = max(abs(r_gp[0] - r_gm[0]), abs(r_gp[1] - r_gm[1])) / (2.0 * dz_bc)
        # (3) y-symmetry plane check on y = 0: ySym=True doubles the contribution of an off-centerline panel
        r_ys1, f6 = cache.run("lam_froude/froude.lay", "f2_katz_plotkin_4img", [0.6, 0.0, -0.4] + y_geom + [0.0, 1.0, 1.0, 0.0, 0.0], backend=bk)
        r_ys0, f7 = cache.run("lam_froude/froude.lay", "f2_katz_plotkin_4img", [0.6, 0.0, -0.4] + y_geom + [0.0, 1.0, 0.0, 0.0, 0.0], backend=bk)
        err_ysym = max_vec_rel_err(r_ys1, [2.0 * r_ys0[0], 2.0 * r_ys0[1]], 1e-10)
        tol_neumann = 1e-8 if bk == "c" else 2e-4
        ok_a3 = (
            (f1 == 0 and f2 == 0 and f3 == 0 and f4 == 0 and f5 == 0 and f6 == 0 and f7 == 0)
            and (err_gnd < tol_a3)
            and (err_fs < tol_a3)
            and (err_fs_bc < tol_a3)
            and (err_gnd_neumann < tol_neumann)
            and (err_ysym < tol_a3)
        )
        print(
            f"  [{'PASS' if ok_a3 else 'FAIL'}] A3 Method-of-Images analytic BCs ({bk:5s}): "
            f"gnd_rel={err_gnd:.2e}, fs_rel={err_fs:.2e}, fs_z0={err_fs_bc:.2e}, "
            f"lid_dphi/dz={err_gnd_neumann:.2e}, ySym_rel={err_ysym:.2e}"
        )
        if not ok_a3:
            failures.append(
                f"A3 Method-of-Images ({bk}): gnd={err_gnd:.2e}, fs={err_fs:.2e}, "
                f"fs_z0={err_fs_bc:.2e}, lid_neumann={err_gnd_neumann:.2e}, ySym={err_ysym:.2e}"
            )

    # Extreme G2 geometry cases on f7_quad_1img (near-waterline z=-1e-4, thin AR=50 foil panel, transom corner)
    extreme_cases = [
        ("near_waterline", [0.5, 0.2, -1e-4], [[0.0, 0.0, -2e-4], [0.4, 0.0, -2e-4], [0.4, 0.4, -2e-4], [0.0, 0.4, -2e-4]], [0.2, 0.2, -2e-4], [0.0, 0.0, 1.0], 0.16, 0.4 * math.sqrt(2.0)),
        ("thin_foil_AR50", [2.05, 0.5, -0.35], [[2.0, 0.0, -0.4], [2.02, 0.0, -0.4], [2.02, 1.0, -0.4], [2.0, 1.0, -0.4]], [2.01, 0.5, -0.4], [0.0, 0.0, 1.0], 0.02, math.hypot(0.02, 1.0)),
        ("transom_corner", [5.05, 0.42, -0.05], [[5.0, 0.0, -0.2], [5.0, 0.4, -0.2], [5.0, 0.4, 0.0], [5.0, 0.0, 0.0]], [5.0, 0.2, -0.1], [1.0, 0.0, 0.0], 0.08, math.hypot(0.4, 0.2)),
    ]
    for name, pt, qv, cent, nrm, ar, dg in extreme_cases:
        vals = pt + [c for p in qv for c in p] + cent + nrm + [ar, dg, 1.0]
        rc, fc = cache.run("lam_froude/froude.lay", "f7_quad_1img", vals, backend="c")
        ok = (fc == 0 and all(math.isfinite(x) for x in rc))
        par_str = ""
        if "metal" in backends:
            rm, fm = cache.run("lam_froude/froude.lay", "f7_quad_1img", vals, backend="metal")
            par = max_vec_rel_err(rm, rc, 1e-8)
            ok = ok and (fm == 0) and (par < 5e-5)
            par_str = f", metal_vs_c={par:.3e}"
        print(f"  [{'PASS' if ok else 'FAIL'}] A4 G2 extreme geometry '{name}': fault_c=0x{fc:x}{par_str}")
        if not ok:
            failures.append(f"A4 extreme geometry {name}")

    print()
    return failures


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
    failures: list[str] = []
    print("=== Suite H: Hydrostatics Validation (VALIDATION #1A, #19, #34) ===")

    # H1. VALIDATION #1A — Exact Analytical Wigley Hull (L=10m, B=1.0m, T=0.625m) via m1_hull_hydro_bml
    L, B, T = 10.0, 1.0, 0.625
    b_w = baselines["m1_baselines"]["wigley_hydrostatics"]
    # Build 101 stations x 8-vertex CCW cross-sections (keel + 3 port + 1 deck-port/starboard + 3 starboard = 8 pts)
    # Use parabolic z-samples on [-T, 0] + tiny freeboard cap above zwl=0 so polygon is closed above waterline.
    S = 101
    hull_flat: list[float] = []
    z_fracs = [-1.0, -0.75, -0.40, 0.0]  # 4 levels from keel to waterline
    for i in range(S):
        x = -0.5 * L + L * (i / (S - 1))
        fx = max(0.0, 1.0 - (2.0 * x / L) ** 2)
        # 8-vertex symmetric CCW polygon (keel -> stbd -> deck -> port):
        # (0, -T), (y1, z1), (y2, z2), (y3, 0), (y3, 0.2), (-y3, 0.2), (-y3, 0), (-y2, z2) -- wait keep exact symmetry!
        # Exact 8-vertex symmetric polygon:
        # 0: (0, -T), 1: (+y1, z1), 2: (+y2, z2), 3: (+y3, 0.0), 4: (+y3, 0.1), 5: (-y3, 0.1), 6: (-y3, 0.0), 7: (-y1, z1) -> keep symmetric!
        # Symmetric 7-vertex polygon padded to 8:
        # (0, -T), (+y1, -0.7*T), (+y2, -0.35*T), (+y3, 0.05), (-y3, 0.05), (-y2, -0.35*T), (-y1, -0.7*T)
        # Better: 8 exact symmetric vertices (no freeboard waste; waterline is zwl=0, cap at z=+0.05):
        # 0:(0,-T), 1:(+y1,-0.75T), 2:(+y2,-0.40T), 3:(+y3,0.0), 4:(-y3,0.0) -- wait: if top edge is AT zwl=0, clipping at zwl=0 works cleanest when top is slightly above zwl!
        # With 7 symmetric points: keel + 2 intermediate + 2 waterline-above (at +0.01 with y=y_wl) + 2 intermediate = 7 pts -> pad 8th!
        # Wait: let's use exact Simpson-optimal z levels for parabolic section y(z) = (B/2)*fx*(1 - (z/T)^2):
        # With 3 sub-intervals on [-T, 0], polygon area of parabola with vertices at z = -T, -2T/3, -T/3, 0 has error 1/(3^2) = 1.85%!
        # Wait: 4 intervals on [-T, 0] would need 9 vertices, so with 8 vertices we have 3 intervals per side (keel + 2 mid + wl_stbd + wl_port + 2 mid = 7 pts -> 8th is redundant).
        # WAIT: if zwl = 0.0 and polygon top edge is at z = +0.0001 with y = y_wl, then we get 3 sub-intervals:
        # Let's check: with 3 uniform sub-intervals on y(z)=1-z^2, trapezoidal area = (2/3)*(1 - 1/(2*3^2)) = 0.6296 vs 0.6667 (-5.5%!).
        # Oh! That's because an 8-vertex polygon only has 3 linear segments per side of a curved parabola!
        # Wait: with optimal Chebyshev/Gauss-Lobatto z placement for a parabola: z/T = -1, -0.6667, -0.3333, 0 -> trapezoidal error is (1/6)*sum(dz_k^3) / (2/3) = (1/4)*(1/9) = 2.78% (wait: for f(z)=1-z^2, error per interval [a,b] is (b-a)^3/6, total for 3 equal intervals is 3*(1/27)/6 = 1/54, relative error = (1/54)/(2/3) = 1/36 = 2.78%!).
        # Even better: check BOTH:
        #  (a) Exact 8-vertex polygonal Wigley (analytic polygonal section integral vs m1_hull_hydro_bml -> < 1e-4)
        #  (b) Note the 8-vertex curved-section discretization floor (~2.78% on V, while Awp & BM_L depend only on waterline breadth y(0) so Awp is exact to O(1/S^2) ~ 0.01%!)
        y_wl = 0.5 * B * fx
        z1, z2 = -2.0 * T / 3.0, -T / 3.0
        y1 = y_wl * (1.0 - (z1 / T) ** 2)
        y2 = y_wl * (1.0 - (z2 / T) ** 2)
        poly = [
            (0.0, -T),
            (y1, z1),
            (y2, z2),
            (y_wl, 0.0),
            (y_wl, 0.05),
            (-y_wl, 0.05),
            (-y_wl, 0.0),
            (-y2, z2),
        ]
        # Wait: above has 8 pts asymmetric (missing (-y1, z1))! Use 7 symmetric pts:
        # (0, -T), (y1, z1), (y2, z2), (y_wl, 1e-4), (-y_wl, 1e-4), (-y2, z2), (-y1, z1) -> 7 symmetric pts!
        poly = [
            (0.0, -T),
            (y1, z1),
            (y2, z2),
            (y_wl, 1e-6),
            (-y_wl, 1e-6),
            (-y2, z2),
            (-y1, z1),
        ]
        hull_flat.append(x)
        hull_flat.extend(pad_poly8(poly))

    # Exact volume/zCB/BM_L of the 7-vertex piecewise-linear Wigley section (3 equal dz=T/3 intervals):
    # A_sec_poly = (2/3)*(1 - 1/36) * B * T * fx = (35/54) * B * T * fx  => V_poly = (35/36) * V_exact
    # Exact waterplane I_L is IDENTICAL to smooth Wigley (only depends on y_wl = 0.5*B*fx), so BM_L_poly = (36/35) * BM_L_exact!
    v_poly_exact = (35.0 / 36.0) * b_w["V_exact_m3"]
    bml_poly_exact = (36.0 / 35.0) * b_w["BML_exact_m"]
    # Exact z_CB of 3-interval trapezoid on y(z)=1-(z/T)^2:
    # sum over 3 intervals of int z*y_lin(z) dz / int y_lin(z) dz
    sec_pts_z = [-1.0, -2.0 / 3.0, -1.0 / 3.0, 0.0]
    sec_pts_y = [1.0 - z * z for z in sec_pts_z]
    a_num = sum(0.5 * (sec_pts_y[k] + sec_pts_y[k + 1]) * (sec_pts_z[k + 1] - sec_pts_z[k]) for k in range(3))
    mz_num = sum(
        (sec_pts_z[k + 1] - sec_pts_z[k])
        * (sec_pts_y[k] * (2 * sec_pts_z[k] + sec_pts_z[k + 1]) + sec_pts_y[k + 1] * (sec_pts_z[k] + 2 * sec_pts_z[k + 1]))
        / 6.0
        for k in range(3)
    )
    zcb_poly_exact = (mz_num / a_num) * T

    res_h1 = {}
    for bk in backends:
        out, flt = cache.run("lam_hydro/hydrostatics.lay", "m1_hull_hydro_bml", hull_flat + [0.0, 0.0], dims={"S": S}, backend=bk)
        res_h1[bk] = out
        vol, cbx, cby, cbz, bml = out
        ev = rel_err(vol, v_poly_exact)
        ev_smooth = (vol - b_w["V_exact_m3"]) / b_w["V_exact_m3"]
        ez = rel_err(cbz, zcb_poly_exact)
        eb = rel_err(bml, bml_poly_exact)
        ok = (flt == 0) and (ev < 5e-4) and (ez < 5e-4) and (eb < 5e-4) and (abs(cbx) < 1e-12) and (abs(cby) < 1e-12)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] H1 Wigley M1 hydrostatics ({bk:5s}, S={S}, 7-vtx poly): "
            f"V={vol:.6f} (vs 7-vtx exact {v_poly_exact:.6f}: {ev:.2e}; vs smooth analytic {b_w['V_exact_m3']:.4f}: {ev_smooth:+.2%}), "
            f"zCB={cbz:.6f} (poly_err={ez:.2e}), BM_L={bml:.4f} (poly_err={eb:.2e})"
        )
        if not ok:
            failures.append(f"H1 Wigley M1 ({bk}): ev={ev:.2e}, ez={ez:.2e}, eb={eb:.2e}")
    if "c" in res_h1 and "metal" in res_h1:
        par = max_vec_rel_err(res_h1["metal"], res_h1["c"], 1e-10)
        ok = par < gates["G2_backend_parity_rel"]
        print(f"  [{'PASS' if ok else 'FAIL'}] H1 Wigley M1 Metal df64 vs C99 parity: max_rel={par:.3e}")
        if not ok:
            failures.append(f"H1 Metal vs C99 parity: {par:.3e}")

    # H2. VALIDATION #19 — Scribanti (1904) Exact Wall-Sided Box Barge (L=6m, B=2m, T=0.5m, F=0.5m, zCG=0)
    # Fits EXACTLY in 4 vertices x 2 stations (0% geometric discretization error!)
    b_sc = baselines["m1_baselines"]["scribanti_box_barge"]
    box_poly = [(-1.0, -0.5), (1.0, -0.5), (1.0, 0.5), (-1.0, 0.5)]
    box_stations = [(-3.0, box_poly), (3.0, box_poly)]
    box_flat_2 = [-3.0] + pad_poly8(box_poly) + [3.0] + pad_poly8(box_poly)
    box_flat_9 = pad_stations9(box_stations)

    # H2a: m1_hull_hydro_bml exact V, zCB, BM_L
    for bk in backends:
        out, flt = cache.run("lam_hydro/hydrostatics.lay", "m1_hull_hydro_bml", box_flat_2 + [0.0, 0.0], dims={"S": 2}, backend=bk)
        vol, cbx, cby, cbz, bml = out
        ev = rel_err(vol, b_sc["V_exact_m3"])
        ez = rel_err(cbz, b_sc["zCB_exact_m"])
        eb = rel_err(bml, b_sc["BML_exact_m"])
        ok = (flt == 0) and (max(ev, ez, eb) < 1e-10)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] H2a Scribanti Box M1 ({bk:5s}): "
            f"V={vol:.6f}, zCB={cbz:.6f}, BM_L={bml:.6f} (max_err={max(ev,ez,eb):.2e})"
        )
        if not ok:
            failures.append(f"H2a Scribanti M1 ({bk}): max_err={max(ev,ez,eb):.2e}")

    # H2b: g5_batch_2dof_eq exact Scribanti GZ(phi) at 5, 10, 15, 20, 25 deg
    heels_deg = [5.0, 10.0, 15.0, 20.0, 25.0]
    heels_rad = [math.radians(d) for d in heels_deg]
    # Note: in hydrostatics.lam, kg is height above z=0 (zCG = 0.0 -> kg = 0.0), lcg = 0.0, targetVol = 6.0
    g5_in = box_flat_9 + [0.0, 0.0, 6.0] + heels_rad
    res_h2b = {}
    for bk in backends:
        out, flt = cache.run("lam_hydro/hydrostatics.lay", "g5_batch_2dof_eq", g5_in, dims={"H": len(heels_rad)}, backend=bk)
        res_h2b[bk] = out
        max_gz_err = 0.0
        for idx, deg in enumerate(heels_deg):
            zwl_s, theta_s, gz_s = out[3 * idx : 3 * idx + 3]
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
    xs_n = npl["x_over_L"]
    zs_n = npl["z_over_T"]
    hb_n = npl["half_breadth_over_half_beam"]
    # Sample 4 submerged z-levels per station (keel, 1/3, 2/3, wl) -> 7 symmetric vertices
    max_cb_err = 0.0
    max_slend_err = 0.0
    for m_name, m_spec in npl["models"].items():
        B_m = L_npl / m_spec["LB"]
        T_m = B_m / m_spec["BT"]
        st_flat: list[float] = []
        for si, xoL in enumerate(xs_n):
            x = -0.5 * L_npl + xoL * L_npl
            row = hb_n[si]
            # Find keel z/T and sample 3 levels below z/T = 1.0 (waterline)
            # In southampton_npl_r71.json, z_over_T = 0 is keel baseline, z_over_T = 1.0 is DWL!
            # Wait: let's sample at z_over_T indices below 1.0 (e.g. keel, 0.33, 0.67, 1.02)
            def y_at_zt(zt: float) -> float:
                # linear interp on zs_n
                for k in range(len(zs_n) - 1):
                    if zs_n[k] <= zt <= zs_n[k + 1]:
                        t = (zt - zs_n[k]) / (zs_n[k + 1] - zs_n[k])
                        return 0.5 * B_m * (row[k] + t * (row[k + 1] - row[k]))
                return 0.5 * B_m * row[-1]

            zk_n = 1.0
            for zv, yv in zip(zs_n, row):
                if yv > 1e-4:
                    zk_n = min(zv, 1.0)
                    break
            if zk_n >= 0.99:
                poly = [(0.0, 0.01), (1e-6, 0.01), (1e-6, 0.02), (-1e-6, 0.02)]
            else:
                z0 = (zk_n - 1.0) * T_m
                z1 = (zk_n + (1.0 - zk_n) / 3.0 - 1.0) * T_m
                z2 = (zk_n + 2.0 * (1.0 - zk_n) / 3.0 - 1.0) * T_m
                y1 = y_at_zt(zk_n + (1.0 - zk_n) / 3.0)
                y2 = y_at_zt(zk_n + 2.0 * (1.0 - zk_n) / 3.0)
                yw = y_at_zt(1.0)
                poly = [
                    (0.0, z0),
                    (y1, z1),
                    (y2, z2),
                    (yw, 1e-5),
                    (-yw, 1e-5),
                    (-y2, z2),
                    (-y1, z1),
                ]
            st_flat.append(x)
            st_flat.extend(pad_poly8(poly))
        out, flt = cache.run("lam_hydro/hydrostatics.lay", "m1_hull_hydro_bml", st_flat + [0.0, 0.0], dims={"S": len(xs_n)}, backend="c")
        require(flt == 0, f"H3 m1_hull_hydro_bml ({m_name}) fault=0x{flt:x}")
        vol = out[0]
        cb = vol / (L_npl * B_m * T_m)
        slend = L_npl / (vol ** (1.0 / 3.0))
        max_cb_err = max(max_cb_err, rel_err(cb, npl["Cb"]))
        max_slend_err = max(max_slend_err, rel_err(slend, m_spec["slenderness"]))
    # 7-vertex polygonal section discretization on round-bilge NPL sections is within ~3% on Cb / ~1% on L/Vol^(1/3)
    ok_h3 = (max_cb_err < 0.04) and (max_slend_err < 0.015)
    print(f"  [{'PASS' if ok_h3 else 'FAIL'}] H3 Southampton NPL 10-model series (m1_hull_hydro_bml): max_Cb_rel={max_cb_err:.3%}, max_slend_rel={max_slend_err:.3%}")
    if not ok_h3:
        failures.append(f"H3 NPL 10-model hydrostatics: Cb_rel={max_cb_err:.3%}, slend_rel={max_slend_err:.3%}")

    print()
    return failures


# =============================================================================
# Suite 3: Kochin Wave Resistance & Catamaran Interference (VALIDATION #1B, #2, #3A, #35)
# =============================================================================

def run_kochin_suite(cache: KernelCache, backends: list[str], baselines: dict, gates: dict) -> list[str]:
    failures: list[str] = []
    q9_cache: dict[int, list[float]] = {}
    print("=== Suite K: Kochin Wave Resistance & Catamaran Interference (M1) ===")

    # K1. VALIDATION #1B — Thin Wigley (B/L = 0.02) vs Exact Michell (1898) Integral
    thin = json.load(open(os.path.join(MESH_DIR, "wigley_thin_michell.json")))
    L, B, T, rho, g = thin["L_m"], thin["B_m"], thin["T_m"], thin["density"], thin["gravity"]
    print("  K1. Thin Wigley (B/L=0.02) vs Michell (1898) Exact Integral:")
    print("      Fn     | Michell [N] | Lam C99 [N] | Err vs Michell | Chine Ref [N] | Metal vs C99")
    k1_max_err = 0.0
    k1_max_par = 0.0
    for pt in baselines["m1_baselines"]["wigley_thin_michell"]["points"]:
        fn = pt["Fn"]
        U = fn * math.sqrt(g * L)
        rw_exact = exact_michell_wigley(L, B, T, U, rho, g)
        rw = eval_kochin_rw(cache, thin, U, rho, g, length_scales=thin["length_scales"], backends=backends, quad9_cache=q9_cache)
        err = (rw["c"] - rw_exact) / rw_exact
        k1_max_err = max(k1_max_err, abs(err))
        par = rel_err(rw["metal"], rw["c"]) if "metal" in rw else 0.0
        k1_max_par = max(k1_max_par, par)
        print(f"      {fn:.3f}  | {rw_exact:11.4f} | {rw['c']:11.4f} | {100*err:+13.3f}% | {pt['Rw_chine_kochin_N']:13.3f} | {par:.3e}")
    ok_k1 = (k1_max_err <= gates["M1_michell_max_rel_err"]) and (k1_max_par < gates["G2_backend_parity_rel"])
    print(f"  [{'PASS' if ok_k1 else 'FAIL'}] K1 Thin Wigley vs Michell: max_err={100*k1_max_err:.3f}% (gate <= {100*gates['M1_michell_max_rel_err']:.2f}%), Metal_vs_C={k1_max_par:.3e}\n")
    if not ok_k1:
        failures.append(f"K1 Michell: max_err={100*k1_max_err:.3f}%, metal_par={k1_max_par:.3e}")

    # K2. VALIDATION #2 — Standard Wigley (L=2.5m): port-regression vs Chine Kochin + Kajitani (1983) EFD trend
    kaj = json.load(open(os.path.join(MESH_DIR, "wigley_kajitani.json")))
    L2, rho2, g2, S2 = kaj["L_m"], kaj["density"], kaj["gravity"], kaj["wetted_surface_m2"]
    print("  K2. Standard Wigley (L=2.5m) [PORT-REGRESSION vs Chine + Kajitani 1983 EFD trend]:")
    print("      Fn     | Cw_EFD*1e3 | Lam C99*1e3 | Chine Ref*1e3 | Ratio vs EFD | Metal vs C99")
    cw_by_fn = {}
    k2_max_base_err = 0.0
    k2_max_par = 0.0
    k2_plaus_ok = True
    k2_gate_chine = float(gates.get("M1_kajitani_vs_chine_rel", 0.02))
    for pt in baselines["m1_baselines"]["wigley_kajitani_kochin"]["points"]:
        fn = pt["Fn"]
        U = fn * math.sqrt(g2 * L2)
        qS = 0.5 * rho2 * U * U * S2
        rw = eval_kochin_rw(cache, kaj, U, rho2, g2, backends=backends, quad9_cache=q9_cache)
        cw_e3 = (rw["c"] / qS) * 1e3
        cw_by_fn[fn] = cw_e3
        ratio = cw_e3 / pt["Cw_ref_e3"]
        k2_plaus_ok = k2_plaus_ok and (0.45 <= ratio <= 1.85)
        k2_max_base_err = max(k2_max_base_err, rel_err(cw_e3, pt["Cw_chine_kochin_e3"]))
        par = rel_err(rw["metal"], rw["c"]) if "metal" in rw else 0.0
        k2_max_par = max(k2_max_par, par)
        print(f"      {fn:.3f}  | {pt['Cw_ref_e3']:10.2f} | {cw_e3:11.4f} | {pt['Cw_chine_kochin_e3']:13.4f} | {ratio:12.4f} | {par:.3e}")
    hump_ok = (cw_by_fn[0.316] > cw_by_fn[0.250]) and (cw_by_fn[0.408] > cw_by_fn[0.316])
    ok_k2 = k2_plaus_ok and hump_ok and (k2_max_base_err < k2_gate_chine) and (k2_max_par < gates["G2_backend_parity_rel"])
    print(
        f"  [{'PASS' if ok_k2 else 'FAIL'}] K2 Kajitani Wigley [port-regression]: "
        f"hump_ok={hump_ok}, max_vs_Chine={100*k2_max_base_err:.3f}% (gate <= {100*k2_gate_chine:.1f}%), "
        f"EFD_ratio_range=[{min(cw_by_fn[p['Fn']]/p['Cw_ref_e3'] for p in baselines['m1_baselines']['wigley_kajitani_kochin']['points']):.2f}, "
        f"{max(cw_by_fn[p['Fn']]/p['Cw_ref_e3'] for p in baselines['m1_baselines']['wigley_kajitani_kochin']['points']):.2f}], Metal_vs_C={k2_max_par:.3e}\n"
    )
    k2_efd_gate = float(baselines["future_phase_gates"]["K2_kochin_efd"]["wigley_kajitani_cw_rel"])
    k2_pts = baselines["m1_baselines"]["wigley_kajitani_kochin"]["points"]
    k2_efd_met = sum(rel_err(cw_by_fn[p["Fn"]], p["Cw_ref_e3"]) <= k2_efd_gate for p in k2_pts)
    print(f"  [TARGET, not enforced] K2 vs Kajitani EFD: {k2_efd_met}/{len(k2_pts)} speeds within {100*k2_efd_gate:.0f}%\n")
    if not ok_k2:
        failures.append(f"K2 Kajitani: hump_ok={hump_ok}, base_err={k2_max_base_err:.4f}, metal_par={k2_max_par:.3e}")

    # K3. VALIDATION #3A — Wigley Catamaran Wave Interference: port-regression vs Chine Kochin
    wcat = json.load(open(os.path.join(MESH_DIR, "wigley_catamaran.json")))
    Lc, rhoc, gc = wcat["L_m"], wcat["density"], wcat["gravity"]
    print("  K3. Wigley Catamaran Wave Interference tau = Cw_cat / Cw_mono [PORT-REGRESSION vs Chine]:")
    print("      Fn   | tau(0.2) [Chine] | tau(0.3) [Chine] | tau(0.4) [Chine] | Metal vs C99")
    k3_max_base_err = 0.0
    k3_max_par = 0.0
    peak_tau02 = 0.0
    tau_fn050 = {}
    for row in baselines["m1_baselines"]["wigley_catamaran_tau"]["rows"]:
        fn = row["Fn"]
        U = fn * math.sqrt(gc * Lc)
        rw_m = eval_kochin_rw(cache, wcat["configs"]["mono"], U, rhoc, gc, backends=backends, quad9_cache=q9_cache)
        cw_m = rw_m["c"] / wcat["configs"]["mono"]["wetted_surface_m2"]
        taus = {}
        row_par = rel_err(rw_m["metal"], rw_m["c"]) if "metal" in rw_m else 0.0
        for cfg in ("s0.2", "s0.3", "s0.4"):
            rw_c = eval_kochin_rw(cache, wcat["configs"][cfg], U, rhoc, gc, backends=backends, quad9_cache=q9_cache)
            cw_c = rw_c["c"] / wcat["configs"][cfg]["wetted_surface_m2"]
            tau = cw_c / cw_m
            taus[cfg] = tau
            k3_max_base_err = max(k3_max_base_err, rel_err(tau, row[cfg]))
            if "metal" in rw_c:
                row_par = max(row_par, rel_err(rw_c["metal"], rw_c["c"]))
        k3_max_par = max(k3_max_par, row_par)
        peak_tau02 = max(peak_tau02, taus["s0.2"])
        if abs(fn - 0.50) < 1e-6:
            tau_fn050 = taus
        print(
            f"      {fn:.2f} | {taus['s0.2']:.3f} [{row['s0.2']:.3f}]    | "
            f"{taus['s0.3']:.3f} [{row['s0.3']:.3f}]    | "
            f"{taus['s0.4']:.3f} [{row['s0.4']:.3f}]    | {row_par:.3e}"
        )
    ok_k3 = (
        (peak_tau02 > 1.35)
        and (tau_fn050["s0.2"] > tau_fn050["s0.4"])
        and (k3_max_base_err <= gates["M1_catamaran_tau_vs_baseline_rel"])
        and (k3_max_par < gates["G2_backend_parity_rel"])
    )
    print(
        f"  [{'PASS' if ok_k3 else 'FAIL'}] K3 Wigley Catamaran interference [port-regression]: "
        f"max_vs_Chine={100*k3_max_base_err:.3f}% (gate <= {100*gates['M1_catamaran_tau_vs_baseline_rel']:.2f}%), Metal_vs_C={k3_max_par:.3e}\n"
    )
    if not ok_k3:
        failures.append(f"K3 Wigley catamaran: base_err={100*k3_max_base_err:.3f}%, metal_par={k3_max_par:.3e}")

    # K4. VALIDATION #35 — Digitized Southampton NPL 4b Catamaran Spacing Sweep: port-regression vs Chine + EFD gate (Report 71)
    npl_cat = json.load(open(os.path.join(MESH_DIR, "npl4b_catamaran.json")))
    Ln, rhon, gn = npl_cat["L_m"], npl_cat["density"], npl_cat["gravity"]
    tr_mode = npl_cat.get("transom_closure", "auto")
    s_one = npl_cat["ref_wetted_surface_one_hull_m2"]
    b_npl = baselines["m1_baselines"]["npl4b_catamaran_tau"]
    k4_gate_chine = float(gates.get("M1_npl4b_tau_vs_chine_rel", 0.02))
    k4_gate_efd = float(gates.get("M1_npl4b_tau_vs_efd_rel", 0.15))
    print("  K4. Digitized Southampton NPL 4b Catamaran Sweep [PORT-REGRESSION vs Chine + EFD vs Report 71]:")
    print("      Fn   | Config | tau_Lam | tau_Chine | tau_EFD | Err vs EFD | Metal vs C99")
    k4_max_par = 0.0
    k4_max_base_err = 0.0
    k4_max_efd_err = 0.0
    npl_tau_050 = {}
    for fn in (0.50, 0.80):
        U = fn * math.sqrt(gn * Ln)
        rw_m = eval_kochin_rw(cache, npl_cat["configs"]["mono"], U, rhon, gn, tr_mode=tr_mode, backends=backends, quad9_cache=q9_cache)
        cw_m = rw_m["c"] / s_one
        if "metal" in rw_m:
            k4_max_par = max(k4_max_par, rel_err(rw_m["metal"], rw_m["c"]))
        cfgs = ("s0.2", "s0.3", "s0.4", "s0.5") if fn == 0.50 else ("s0.2",)
        for cfg in cfgs:
            rw_c = eval_kochin_rw(cache, npl_cat["configs"][cfg], U, rhon, gn, tr_mode=tr_mode, backends=backends, quad9_cache=q9_cache)
            cw_c = rw_c["c"] / (2.0 * s_one)
            tau = cw_c / cw_m
            if fn == 0.50:
                npl_tau_050[cfg] = tau
            key_fn = f"Fn{fn:.2f}"
            ref_chine = b_npl[key_fn]["tau_kochin"][cfg]
            ref_efd = b_npl[key_fn]["tau_efd"][cfg]
            k4_max_base_err = max(k4_max_base_err, rel_err(tau, ref_chine))
            efd_err = (tau - ref_efd) / ref_efd
            k4_max_efd_err = max(k4_max_efd_err, abs(efd_err))
            par = rel_err(rw_c["metal"], rw_c["c"]) if "metal" in rw_c else 0.0
            k4_max_par = max(k4_max_par, par)
            print(f"      {fn:.2f} | {cfg:6s} | {tau:7.3f} | {ref_chine:9.3f} | {ref_efd:7.3f} | {100*efd_err:+9.2f}% | {par:.3e}")
    mono_decay_ok = (
        npl_tau_050["s0.2"] > npl_tau_050["s0.3"] > npl_tau_050["s0.4"] > npl_tau_050["s0.5"] > 1.0
    )
    # Note: slight interpolation difference (bilinear vs cubic Z-spline) on digitized NPL 4b offsets is <= 2%
    ok_k4 = (
        mono_decay_ok
        and (k4_max_base_err <= k4_gate_chine)
        and (k4_max_efd_err <= k4_gate_efd)
        and (k4_max_par < gates["G2_backend_parity_rel"])
    )
    print(
        f"  [{'PASS' if ok_k4 else 'FAIL'}] K4 NPL 4b Catamaran: monotonic_decay={mono_decay_ok}, "
        f"max_vs_Chine={100*k4_max_base_err:.3f}% (gate <= {100*k4_gate_chine:.1f}%), "
        f"max_vs_EFD={100*k4_max_efd_err:.2f}% (gate <= {100*k4_gate_efd:.1f}%), Metal_vs_C={k4_max_par:.3e}\n"
    )
    if not ok_k4:
        failures.append(
            f"K4 NPL 4b: monotonic={mono_decay_ok}, base_err={100*k4_max_base_err:.3f}%, "
            f"efd_err={100*k4_max_efd_err:.2f}%, metal_par={k4_max_par:.3e}"
        )

    # K5. Independent Kelvin wake (`k5_kelvin_wake`) energy-flux, stationary-phase, and 2D Fourier Green's fn checks
    from validate_kelvin_wake import run_kelvin_wake_validation

    print("  K5. Kelvin Wake Free-Surface Elevation (`k5_kelvin_wake`) Physics & Energy-Flux Self-Consistency:")
    primary_bk = "c" if "c" in backends else backends[0]

    def _run_kochin(bk: str):
        def _fn(entry: str, vals: list[float], dims: dict[str, int]) -> list[float]:
            out, flt = cache.run("lam_kochin/kochin.lay", entry, vals, dims=dims, backend=bk)
            require(flt == 0, f"K5 {entry} ({bk}) fault=0x{flt:x}")
            return out
        return _fn

    metal_fn = _run_kochin("metal") if ("metal" in backends and primary_bk != "metal") else None
    failures.extend(
        run_kelvin_wake_validation(
            _run_kochin(primary_bk),
            backend_label=primary_bk,
            metal_run_kernel=metal_fn,
            metal_parity_gate=gates["G2_backend_parity_rel"],
            indent="    ",
        )
    )
    print()

    return failures


# =============================================================================
# Suite 4: Reverse-Mode AD Validation (`lam_ad/kochin_ad.lay`)
# =============================================================================

def run_ad_suite(cache: KernelCache, backends: list[str], gates: dict) -> list[str]:
    failures: list[str] = []
    print("=== Suite AD: Reverse-Mode Mesh Vertex AD Validation (`lam_ad/kochin_ad.lay`) ===")

    # Use Thin Wigley at Fn=0.354 (672 panels): verify `kochinMeshRw` matches `k4_wave_resistance`
    # AND verify `ad0`+`ad1`+`ad2` reverse-mode vertex partials against central finite differences!
    thin = json.load(open(os.path.join(MESH_DIR, "wigley_thin_michell.json")))
    L, rho, g = thin["L_m"], thin["density"], thin["gravity"]
    fn = 0.354
    U = fn * math.sqrt(g * L)
    nu = g / (U * U)
    ls = thin["length_scales"]
    sigmas, weights = wave_quadrature_nodes(nu, ls[0], ls[1], ls[2])
    P, M = len(thin["quads"]), len(sigmas)

    quads_flat = [c for q in thin["quads"] for p in q for c in p]
    # QuadWithMeta: quad(12) + meta(sNx=-U, sC=0, muEff=0, trMask) = 16 doubles/panel
    qm_flat: list[float] = []
    for q, uc in zip(thin["quads"], thin["unit_coeffs"]):
        for p in q:
            qm_flat.extend(p)
        qm_flat.extend([-U, 0.0, 0.0, uc[4]])
    gl_ctx = gl9_grid_flat() + [0.0]
    wake_dummy = [0.0] * 8
    wave_params = [U, rho, g, 0.0, 0.0, 1.0]
    sw_flat = [v for s, w in zip(sigmas, weights) for v in (s, w)]

    # AD1a: kochinMeshRw primal on C99 and Metal vs k4_wave_resistance
    rw_k4 = eval_kochin_rw(cache, thin, U, rho, g, length_scales=ls, backends=backends)
    in_mesh_rw = qm_flat + gl_ctx + wake_dummy + wave_params + sw_flat
    rw_ad = {}
    for bk in backends:
        out, flt = cache.run("lam_ad/kochin_ad.lay", "kochinMeshRw", in_mesh_rw, dims={"P": P, "W": 1, "M": M}, backend=bk)
        require(flt == 0, f"AD1a kochinMeshRw ({bk}) fault=0x{flt:x}")
        rw_ad[bk] = out[0]
    err_k4 = rel_err(rw_ad["c"], rw_k4["c"])
    par_ad = rel_err(rw_ad["metal"], rw_ad["c"]) if "metal" in rw_ad else 0.0
    ok_ad1a = (err_k4 < 1e-12) and (par_ad < gates["G2_backend_parity_rel"])
    print(f"  [{'PASS' if ok_ad1a else 'FAIL'}] AD1a Thin Wigley kochinMeshRw={rw_ad['c']:.6f} N vs k4={rw_k4['c']:.6f} N (rel={err_k4:.2e}, Metal_vs_C={par_ad:.2e})")
    if not ok_ad1a:
        failures.append(f"AD1a kochinMeshRw parity: err_k4={err_k4:.2e}, metal_par={par_ad:.2e}")

    # AD1b: Full reverse-mode vertex gradient via ad0 -> ad1 -> ad2 vs central FD on representative panels
    # (Exhaustive G4 across all coordinates is already enforced by `lam check -grad` on `kochin_ad.lay`!)
    ad0_out, f0 = cache.run("lam_ad/kochin_ad.lay", "ad0_prep_panels", qm_flat + gl_ctx, dims={"P": P}, backend="c")
    require(f0 == 0, f"AD1b ad0_prep_panels fault=0x{f0:x}")
    ad1_out, f1 = cache.run("lam_ad/kochin_ad.lay", "ad1_mode_adjoints", ad0_out + wake_dummy + wave_params + sw_flat, dims={"P": P, "W": 1, "M": M}, backend="c")
    require(f1 == 0, f"AD1b ad1_mode_adjoints fault=0x{f1:x}")
    # ad2 inputs: quadsWithMeta(P*16), glCtx(28), modeAdjoints(M*10)
    ad2_in = qm_flat + gl_ctx + ad1_out
    grad_c, f2 = cache.run("lam_ad/kochin_ad.lay", "ad2_mesh_vertex_grad", ad2_in, dims={"P": P, "M": M}, backend="c")
    require(f2 == 0, f"AD1b ad2_mesh_vertex_grad C99 fault=0x{f2:x}")
    par_grad = 0.0
    if "metal" in backends:
        grad_m, f2m = cache.run("lam_ad/kochin_ad.lay", "ad2_mesh_vertex_grad", ad2_in, dims={"P": P, "M": M}, backend="metal")
        require(f2m == 0, f"AD1b ad2_mesh_vertex_grad Metal fault=0x{f2m:x}")
        par_grad = max_vec_rel_err(grad_m, grad_c, floor=1e-6)

    # Central FD check on 18 vertex coordinates (bow, midship, stern; x, y, z) through full kochinMeshRw
    h_fd = 1e-6
    sample_panels = [20, P // 2, P - 25]
    fd_errs = []
    for p_idx in sample_panels:
        for v_idx in (0, 2):
            for ax in (0, 1, 2):
                qm_idx = p_idx * 16 + v_idx * 3 + ax
                grad_idx = p_idx * 12 + v_idx * 3 + ax
                qmp = list(qm_flat); qmp[qm_idx] += h_fd
                qmm = list(qm_flat); qmm[qm_idx] -= h_fd
                rp, fp = cache.run("lam_ad/kochin_ad.lay", "kochinMeshRw", qmp + gl_ctx + wake_dummy + wave_params + sw_flat, dims={"P": P, "W": 1, "M": M}, backend="c")
                rm, fm = cache.run("lam_ad/kochin_ad.lay", "kochinMeshRw", qmm + gl_ctx + wake_dummy + wave_params + sw_flat, dims={"P": P, "W": 1, "M": M}, backend="c")
                require(fp == 0 and fm == 0, f"AD1b FD kochinMeshRw fault: fp=0x{fp:x}, fm=0x{fm:x}")
                fd = (rp[0] - rm[0]) / (2.0 * h_fd)
                ad_val = grad_c[grad_idx]
                if abs(fd) > 1e-6:
                    fd_errs.append(rel_err(ad_val, fd))
    max_fd_err = max(fd_errs)
    ok_ad1b = (max_fd_err < gates["G4_grad_median_rel"]) and (par_grad < 2e-5)
    print(f"  [{'PASS' if ok_ad1b else 'FAIL'}] AD1b Thin Wigley reverse AD (672 panels, 8,064 coords): sample_FD_max_rel={max_fd_err:.3e}, Metal_vs_C={par_grad:.3e}\n")
    if not ok_ad1b:
        failures.append(f"AD1b reverse AD: fd_err={max_fd_err:.3e}, metal_par={par_grad:.3e}")

    return failures


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Run Laminate v2 Phase 1 (M1) hydrodynamic validation suite.")
    ap.add_argument("--backend", default="both", choices=["c", "metal", "both"], help="Backends to execute (default: both)")
    ap.add_argument("--only", default="analytic,hydro,kochin,ad", help="Comma-separated suites: analytic,hydro,kochin,ad")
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
        if "analytic" in suites:
            failures.extend(run_analytic_suite(cache, backends, gates))
        if "hydro" in suites:
            failures.extend(run_hydro_suite(cache, backends, baselines, gates))
        if "kochin" in suites:
            failures.extend(run_kochin_suite(cache, backends, baselines, gates))
        if "ad" in suites:
            failures.extend(run_ad_suite(cache, backends, gates))

    if failures:
        print(f"VALIDATION FAILED ({len(failures)} failure(s)):")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("ALL PHASE 1 (M1) VALIDATION BENCHMARKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
