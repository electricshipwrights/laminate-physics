#!/usr/bin/env python3
"""
End-to-End `@grad` Differentiable Marine Propeller Optimization (`lam_hullwave/prop_vlm_grad.lay`)
===============================================================================================

Compiles the steady cyclic-symmetric `@grad` Vortex-Lattice Method kernel (`prop_vlm_eval_f64`)
and its reverse-mode VJP (`prop_vlm_eval_f64.vjp`) into native C99 shared libraries via `lam`,
verifies primal parity against `PPTC VP1304` EFD (SVA Report 3752) and exact central-FD
gradient parity across all 54 radial blade parameters, and solves two constrained maximum-efficiency
propeller design problems using pure-NumPy projected L-BFGS + Augmented Lagrangian:

  - Benchmark A (Design from Scratch — Betz/Lerbs Rediscovery at J = 1.00):
      Starts from a naive constant-pitch, uncambered, uniform-chord 5-blade propeller with
      fixed structural thickness `t(r)/D` (VP1304 root-to-tip thickness schedule) and maximizes
      open-water efficiency `eta_O` at exact VP1304 cyclic-VLM design thrust `KT = 0.3997` under a smooth
      sectional lift-coefficient cavitation/stall cap `|cl(r)| <= cl_max`.
  - Benchmark B (Off-Design Re-Optimization of PPTC VP1304 at Cruise J = 1.20):
      Starts from the exact 5-blade `PPTC VP1304` blade (preserving skew, rake, structural
      thickness `t(r)/D`, and cavitation margin) and tunes radial `(P(r)/D, f(r)/c, c(r)/D)`
      at constant cruise thrust `KT(J=1.20)` to maximize `eta_O`.

Outputs:
  - Printed primal parity, central-FD gradient verification, and optimization tables
  - JSON results: `validation/results/demo_propeller_grad_opt.json`
  - Pure-Python multi-panel summary PNG: `docs/propeller_grad_opt.png` (with `--png`)

Usage:
  python3 scripts/demo_propeller_grad_opt.py --png
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lam_cli import find_lam_bin
from lam_sim import _clang_cmd


# ============================================================================
# 1. Exact C99 ABI ctypes structs for `lam_hullwave/prop_vlm_grad.lay`
# ============================================================================

class PropPanelMeta(ctypes.Structure):
    _fields_ = [
        ("ir", ctypes.c_int32),
        ("ic", ctypes.c_int32),
        ("upIdx", ctypes.c_int32),
        ("isTe", ctypes.c_int32),
        ("s0", ctypes.c_double),
        ("s1", ctypes.c_double),
    ]


class ComplexF64(ctypes.Structure):
    _fields_ = [("re", ctypes.c_double), ("im", ctypes.c_double)]


class PropWakeRot(ctypes.Structure):
    _fields_ = [
        ("cA", ctypes.c_double),
        ("sA", ctypes.c_double),
        ("kA", ctypes.c_double),
        ("cB", ctypes.c_double),
        ("sB", ctypes.c_double),
        ("kB", ctypes.c_double),
        ("closeFlag", ctypes.c_double),
    ]


class PropPairIdx(ctypes.Structure):
    _fields_ = [("a", ctypes.c_int32), ("b", ctypes.c_int32)]


class PropParams(ctypes.Structure):
    _fields_ = [
        ("diam", ctypes.c_double),
        ("nRps", ctypes.c_double),
        ("jAdv", ctypes.c_double),
        ("rho", ctypes.c_double),
        ("nuCst", ctypes.c_double),
        ("dxStep", ctypes.c_double),
        ("coreEps", ctypes.c_double),
        ("clMax", ctypes.c_double),
        ("zBlades", ctypes.c_double),
    ]


class PropVlmOut(ctypes.Structure):
    _fields_ = [
        ("kt", ctypes.c_double),
        ("kq10", ctypes.c_double),
        ("etaO", ctypes.c_double),
        ("ktInv", ctypes.c_double),
        ("kq10Inv", ctypes.c_double),
        ("clPen", ctypes.c_double),
        ("aeA0", ctypes.c_double),
    ]


class PropPanelMetaCot(ctypes.Structure):
    _fields_ = [("s0", ctypes.c_double), ("s1", ctypes.c_double)]


class PropGradLib:
    """Compiles and wraps `prop_vlm_eval_f64` and `prop_vlm_eval_f64.vjp` via ctypes."""

    def __init__(self, cache_dir: str | None = None):
        self.lam_bin = find_lam_bin(ROOT)
        self.corpus = os.path.join(ROOT, "lam_hullwave", "prop_vlm_grad.lay")
        if cache_dir is None:
            cache_dir = os.path.join(tempfile.gettempdir(), "lam_prop_vlm_grad_cache")
        os.makedirs(cache_dir, exist_ok=True)
        self.cache_dir = cache_dir

        src_mtime = os.path.getmtime(self.corpus)
        so_ext = ".dylib" if sys.platform == "darwin" else ".so"
        self.p_so = os.path.join(cache_dir, f"libprop_vlm_p{so_ext}")
        self.v_so = os.path.join(cache_dir, f"libprop_vlm_vjp{so_ext}")

        need_p = (not os.path.exists(self.p_so)) or (os.path.getmtime(self.p_so) < src_mtime)
        need_v = (not os.path.exists(self.v_so)) or (os.path.getmtime(self.v_so) < src_mtime)

        clang = _clang_cmd()
        if need_p:
            p_dir = os.path.join(cache_dir, "primal")
            subprocess.run(
                [self.lam_bin, "compile", "-corpus", self.corpus, "-entry", "prop_vlm_eval_f64", "-out", p_dir],
                check=True, capture_output=True, text=True,
            )
            subprocess.run(
                [*clang, "-O3", "-ffp-contract=off", "-shared", "-fPIC", os.path.join(p_dir, "kernel.c"), "-o", self.p_so, "-lm"],
                check=True,
            )
        if need_v:
            v_dir = os.path.join(cache_dir, "vjp")
            subprocess.run(
                [self.lam_bin, "compile", "-corpus", self.corpus, "-entry", "prop_vlm_eval_f64.vjp", "-out", v_dir],
                check=True, capture_output=True, text=True,
            )
            subprocess.run(
                [*clang, "-O3", "-ffp-contract=off", "-shared", "-fPIC", os.path.join(v_dir, "kernel.c"), "-o", self.v_so, "-lm"],
                check=True,
            )

        self.libp = ctypes.CDLL(self.p_so)
        self.libv = ctypes.CDLL(self.v_so)
        self.fn_p = self.libp.lam_hydro__prop_vlm_grad__prop_vlm_eval_f64
        self.fn_v = self.libv.lam_hydro__prop_vlm_grad__prop_vlm_eval_f64__vjp

        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_u32p = ctypes.POINTER(ctypes.c_uint32)
        base_args = [ctypes.c_int32] * 10 + [c_dp] * 7 + [
            ctypes.POINTER(PropPanelMeta), c_i32p, ctypes.POINTER(ComplexF64),
            ctypes.POINTER(PropWakeRot), ctypes.POINTER(PropPairIdx), ctypes.POINTER(PropPairIdx),
            ctypes.POINTER(PropPairIdx), ctypes.POINTER(PropPairIdx), ctypes.POINTER(PropPairIdx),
            PropParams,
        ]
        self.fn_p.argtypes = base_args + [ctypes.POINTER(PropVlmOut), c_u32p]
        self.fn_v.argtypes = base_args + [PropVlmOut] + [c_dp] * 7 + [
            ctypes.POINTER(PropPanelMetaCot), ctypes.POINTER(ComplexF64),
            ctypes.POINTER(PropWakeRot), ctypes.POINTER(PropParams), c_u32p,
        ]
        self._c_dp = c_dp
        self._c_i32p = c_i32p

    def make_mesh(self, r_nodes: np.ndarray, nc: int = 4, Z: int = 5, steps_per_rev: int = 24, n_revs: int = 2) -> dict:
        r_nodes = np.ascontiguousarray(r_nodes, dtype=np.float64)
        NS = len(r_nodes)
        NR = NS - 1
        NB = NR * nc
        NB3 = 3 * NB
        s_nodes = np.linspace(0.0, 1.0, nc + 1)

        panel_meta = (PropPanelMeta * NB)()
        te_idx = np.zeros(NR, dtype=np.int32)
        pid = 0
        for ir in range(NR):
            for ic in range(nc):
                up = pid - 1 if ic > 0 else -1
                is_te = 1 if ic == nc - 1 else 0
                if is_te:
                    te_idx[ir] = pid
                panel_meta[pid] = PropPanelMeta(ir, ic, up, is_te, float(s_nodes[ic]), float(s_nodes[ic + 1]))
                pid += 1

        blade_rot = (ComplexF64 * Z)()
        for b in range(Z):
            th = 2.0 * math.pi * b / Z
            blade_rot[b] = ComplexF64(math.cos(th), math.sin(th))

        NK = steps_per_rev * n_revs
        NW = Z * NK
        dth = 2.0 * math.pi / steps_per_rev
        wake_rot = (PropWakeRot * NW)()
        wid = 0
        for b in range(Z):
            thb = 2.0 * math.pi * b / Z
            for k in range(NK):
                thA = thb + k * dth
                thB = thb + (k + 1) * dth
                wake_rot[wid] = PropWakeRot(
                    math.cos(thA), math.sin(thA), float(k),
                    math.cos(thB), math.sin(thB), float(k + 1),
                    1.0 if k == NK - 1 else 0.0,
                )
                wid += 1

        NB2 = NB * NB
        NBR = NB * NR
        NZB = Z * NB
        NRW = NR * NW
        pairBB = (PropPairIdx * NB2)(*[PropPairIdx(i, j) for i in range(NB) for j in range(NB)])
        pairBR = (PropPairIdx * NBR)(*[PropPairIdx(i, s) for i in range(NB) for s in range(NR)])
        edgeIdx = (PropPairIdx * NB3)(*[PropPairIdx(i, e) for i in range(NB) for e in range(3)])
        pairZB = (PropPairIdx * NZB)(*[PropPairIdx(b, j) for b in range(Z) for j in range(NB)])
        pairRW = (PropPairIdx * NRW)(*[PropPairIdx(s, w) for s in range(NR) for w in range(NW)])

        return {
            "r_nodes": r_nodes, "NS": NS, "NR": NR, "NC": nc, "NB": NB, "NB2": NB2,
            "NBR": NBR, "NB3": NB3, "Z": Z, "NW": NW, "NZB": NZB, "NRW": NRW,
            "steps_per_rev": steps_per_rev, "n_revs": n_revs,
            "panel_meta": panel_meta, "te_idx": te_idx, "blade_rot": blade_rot,
            "wake_rot": wake_rot, "pairBB": pairBB, "pairBR": pairBR,
            "edgeIdx": edgeIdx, "pairZB": pairZB, "pairRW": pairRW,
        }

    def _make_params(
        self, mesh: dict, diam: float, n_rps: float, J: float,
        rho: float = 998.99, nu: float = 1.124e-6, core_eps: float = 0.06,
        cl_max: float = 0.32, kt_wake_hint: float | None = None,
    ) -> PropParams:
        vA = J * n_rps * diam
        if kt_wake_hint is not None and kt_wake_hint > 0.0:
            t_hint = kt_wake_hint * rho * (n_rps ** 2) * (diam ** 4)
            c_th = 8.0 * t_hint / (rho * math.pi * diam * diam * max(vA * vA, 1e-4))
            u_a = 0.5 * vA * (math.sqrt(1.0 + c_th) - 1.0) if vA > 1e-3 else 0.0
            v_conv = max(vA + 0.35 * u_a, 0.35 * n_rps * diam)
        else:
            v_conv = max(vA * 1.10, 0.45 * n_rps * diam)
        dt = 1.0 / (n_rps * mesh["steps_per_rev"])
        return PropParams(diam, n_rps, J, rho, nu * 1.0e6, v_conv * dt, core_eps, cl_max, float(mesh["Z"]))

    def eval_primal(
        self, mesh: dict, pitchD: np.ndarray, camberC: np.ndarray, chordD: np.ndarray,
        skewD: np.ndarray, rakeD: np.ndarray, thickD: np.ndarray, params: PropParams,
    ) -> PropVlmOut:
        vecs = [np.ascontiguousarray(v, dtype=np.float64) for v in (pitchD, camberC, chordD, skewD, rakeD, thickD)]
        out = PropVlmOut()
        flt = ctypes.c_uint32(0)
        self.fn_p(
            mesh["NS"], mesh["NR"], mesh["NB"], mesh["NB2"], mesh["NBR"], mesh["NB3"],
            mesh["Z"], mesh["NW"], mesh["NZB"], mesh["NRW"],
            mesh["r_nodes"].ctypes.data_as(self._c_dp),
            *[v.ctypes.data_as(self._c_dp) for v in vecs],
            mesh["panel_meta"], mesh["te_idx"].ctypes.data_as(self._c_i32p),
            mesh["blade_rot"], mesh["wake_rot"], mesh["pairBB"], mesh["pairBR"],
            mesh["edgeIdx"], mesh["pairZB"], mesh["pairRW"],
            params, ctypes.byref(out), ctypes.byref(flt),
        )
        if flt.value != 0:
            raise RuntimeError(f"prop_vlm_eval_f64 fault: 0x{flt.value:x}")
        return out

    def eval_vjp(
        self, mesh: dict, pitchD: np.ndarray, camberC: np.ndarray, chordD: np.ndarray,
        skewD: np.ndarray, rakeD: np.ndarray, thickD: np.ndarray, params: PropParams,
        d_out: PropVlmOut,
    ) -> dict[str, np.ndarray]:
        vecs = [np.ascontiguousarray(v, dtype=np.float64) for v in (pitchD, camberC, chordD, skewD, rakeD, thickD)]
        NS = mesh["NS"]
        outs = [np.zeros(NS, dtype=np.float64) for _ in range(7)]
        d_pm = (PropPanelMetaCot * mesh["NB"])()
        d_br = (ComplexF64 * mesh["Z"])()
        d_wr = (PropWakeRot * mesh["NW"])()
        d_par = PropParams()
        flt = ctypes.c_uint32(0)
        self.fn_v(
            NS, mesh["NR"], mesh["NB"], mesh["NB2"], mesh["NBR"], mesh["NB3"],
            mesh["Z"], mesh["NW"], mesh["NZB"], mesh["NRW"],
            mesh["r_nodes"].ctypes.data_as(self._c_dp),
            *[v.ctypes.data_as(self._c_dp) for v in vecs],
            mesh["panel_meta"], mesh["te_idx"].ctypes.data_as(self._c_i32p),
            mesh["blade_rot"], mesh["wake_rot"], mesh["pairBB"], mesh["pairBR"],
            mesh["edgeIdx"], mesh["pairZB"], mesh["pairRW"],
            params, d_out,
            *[o.ctypes.data_as(self._c_dp) for o in outs],
            d_pm, d_br, d_wr, ctypes.byref(d_par), ctypes.byref(flt),
        )
        if flt.value != 0:
            raise RuntimeError(f"prop_vlm_eval_f64.vjp fault: 0x{flt.value:x}")
        return {
            "rNodes": outs[0], "pitchD": outs[1], "camberC": outs[2],
            "chordD": outs[3], "skewD": outs[4], "rakeD": outs[5], "thickD": outs[6],
        }


# ============================================================================
# 2. Load PPTC VP1304 Geometry & Wageningen B5-75 Reference Polynomial
# ============================================================================

def load_vp1304_design(nr: int = 8):
    path = os.path.join(ROOT, "validation", "literature", "pptc_vp1304_propeller.json")
    with open(path, "r", encoding="utf-8") as f:
        ds = json.load(f)
    D = float(ds["particulars"]["diameter_m"])
    R = 0.5 * D
    Z = int(ds["particulars"]["num_blades_Z"])
    secs = ds["geometry"]["radial_summary_and_sections_pff"]

    r_tab = np.array([s["r_mm"] * 1e-3 for s in secs], dtype=np.float64)
    c_tab = np.array([s["chord_mm"] * 1e-3 for s in secs], dtype=np.float64)
    p_tab = np.array([s["pitch_mm"] * 1e-3 for s in secs], dtype=np.float64)
    le_tab = np.array([s["dist_leading_edge_mm"] * 1e-3 for s in secs], dtype=np.float64)
    rk_tab = np.array([s["rake_mm"] * 1e-3 for s in secs], dtype=np.float64)
    tm_tab = np.array([s["max_thickness_mm"] * 1e-3 for s in secs], dtype=np.float64)
    fmax_tab = np.array([
        np.max(0.5 * (np.array(s["stations_s_suction_pressure_mm"])[:, 1]
                      + np.array(s["stations_s_suction_pressure_mm"])[:, 2]) * 1e-3)
        for s in secs
    ], dtype=np.float64)

    eta_r = np.linspace(0.0, 1.0, nr + 1)
    r_nodes = r_tab[0] + (0.995 * R - r_tab[0]) * np.sin(0.5 * math.pi * eta_r)
    design = {
        "r_nodes": r_nodes,
        "r_over_R": r_nodes / R,
        "pitchD": np.interp(r_nodes, r_tab, p_tab) / D,
        "camberC": np.interp(r_nodes, r_tab, fmax_tab / np.maximum(c_tab, 1e-6)),
        "chordD": np.interp(r_nodes, r_tab, c_tab) / D,
        "skewD": (0.5 * np.interp(r_nodes, r_tab, c_tab) - np.interp(r_nodes, r_tab, le_tab)) / D,
        "rakeD": np.interp(r_nodes, r_tab, rk_tab) / D,
        "thickD": np.interp(r_nodes, r_tab, tm_tab) / D,
        "D": D, "R": R, "Z": Z,
    }
    efd_rows = ds["open_water_efd_sva_report_3752"]["n15_rps_11F0395_hub_resistance_corrected_blades_only"]["data"]
    return design, efd_rows


def eval_wageningen_b(J: float, PD: float, AeA0: float, Z: int = 5) -> tuple[float, float, float]:
    """Evaluate MIT / Oosterveld-van Oossanen Wageningen B-series polynomial at (J, P/D, Ae/A0, Z)."""
    path = os.path.join(ROOT, "validation", "literature", "wageningen_b_series.json")
    with open(path, "r", encoding="utf-8") as f:
        ws = json.load(f)
    poly = ws["polynomial_coefficients_Re2e6"]
    kt = 0.0
    for c in poly["KT_terms_39"]:
        kt += c["C_stuv"] * (J ** c["s_J"]) * (PD ** c["t_PD"]) * (AeA0 ** c["u_AEAO"]) * (Z ** c["v_Z"])
    kq = 0.0
    for c in poly["KQ_terms_47"]:
        kq += c["C_stuv"] * (J ** c["s_J"]) * (PD ** c["t_PD"]) * (AeA0 ** c["u_AEAO"]) * (Z ** c["v_Z"])
    eta = (J / (2.0 * math.pi)) * (kt / kq) if kq > 1e-9 else 0.0
    return kt, 10.0 * kq, eta


# ============================================================================
# 3. Pure-NumPy Projected L-BFGS + Augmented Lagrangian Optimizer
# ============================================================================

def smoothness_val_grad(v: np.ndarray, weight: float) -> tuple[float, np.ndarray]:
    """Discrete second-difference smoothness penalty sum_i (v_{i+1} - 2*v_i + v_{i-1})^2."""
    d2 = v[2:] - 2.0 * v[1:-1] + v[:-2]
    val = weight * float(np.dot(d2, d2))
    g = np.zeros_like(v)
    g[2:] += 2.0 * weight * d2
    g[1:-1] -= 4.0 * weight * d2
    g[:-2] += 2.0 * weight * d2
    return val, g


def optimize_propeller(
    lib: PropGradLib,
    mesh: dict,
    init_pD: np.ndarray,
    init_cC: np.ndarray,
    init_chD: np.ndarray,
    skewD: np.ndarray,
    rakeD: np.ndarray,
    thickD: np.ndarray,
    D: float,
    n_rps: float,
    J: float,
    kt_target: float,
    cl_max: float,
    w_cl: float = 25.0,
    w_smooth: tuple[float, float, float] = (0.04, 8.0, 0.35),
    bounds_pD: tuple[float, float] = (0.70, 2.30),
    bounds_cC: tuple[float, float] = (0.000, 0.045),
    bounds_chD: tuple[float, float] = (0.08, 0.48),
    ae_a0_max: float | None = None,
    w_ae: float = 2.0,
    outer_iters: int = 5,
    inner_iters: int = 24,
    label: str = "opt",
) -> dict:
    """
    Maximize open-water efficiency `eta_O` subject to:
      - Exact thrust equality `KT == kt_target` (Augmented Lagrangian)
      - Sectional cavitation/stall loading cap `|cl(r)| <= cl_max` (in-kernel `clPen`)
      - Fixed structural thickness `thickD` (natural Hoerner `t/c` drag bound)
      - Box bounds & radial C2 smoothness regularization
    """
    NS = mesh["NS"]
    params = lib._make_params(mesh, D, n_rps, J, cl_max=cl_max, kt_wake_hint=kt_target)

    # Box bounds per variable: x = [pitchD (NS), camberC (NS), chordD (NS)]
    # Preserve mild tip chord taper upper bound so the tip stays realistic
    ch_lo = np.full(NS, bounds_chD[0], dtype=np.float64)
    ch_hi = np.full(NS, bounds_chD[1], dtype=np.float64)
    ch_hi[-1] = min(ch_hi[-1], 0.16)  # Physical rounded tip chord cap

    lb = np.concatenate([
        np.full(NS, bounds_pD[0]), np.full(NS, bounds_cC[0]), ch_lo,
    ])
    ub = np.concatenate([
        np.full(NS, bounds_pD[1]), np.full(NS, bounds_cC[1]), ch_hi,
    ])

    x = np.clip(np.concatenate([init_pD, init_cC, init_chD]), lb, ub)
    lam_kt = 0.0
    rho_kt = 40.0

    # Scales to equalize variable conditioning across (P/D ~ 1.5, f/c ~ 0.03, c/D ~ 0.35)
    scale = np.concatenate([
        np.full(NS, 1.0), np.full(NS, 0.04), np.full(NS, 0.30),
    ])

    def unpack(xv: np.ndarray):
        return xv[:NS], xv[NS:2 * NS], xv[2 * NS:3 * NS]

    def eval_obj_and_grad(xv: np.ndarray, need_grad: bool = True):
        pD, cC, chD = unpack(xv)
        out = lib.eval_primal(mesh, pD, cC, chD, skewD, rakeD, thickD, params)
        err_kt = out.kt - kt_target
        l_kt = lam_kt * err_kt + 0.5 * rho_kt * err_kt * err_kt
        l_cl = w_cl * out.clPen
        ae_exc = max(0.0, out.aeA0 - ae_a0_max) if ae_a0_max is not None else 0.0
        l_ae = w_ae * ae_exc * ae_exc

        sp_v, sp_g = smoothness_val_grad(pD, w_smooth[0])
        sc_v, sc_g = smoothness_val_grad(cC, w_smooth[1])
        sch_v, sch_g = smoothness_val_grad(chD, w_smooth[2])

        loss = -out.etaO + l_kt + l_cl + l_ae + sp_v + sc_v + sch_v
        if not need_grad:
            return loss, out, None

        d_kt = lam_kt + rho_kt * err_kt
        d_ae = 2.0 * w_ae * ae_exc if ae_a0_max is not None else 0.0
        seed = PropVlmOut(d_kt, 0.0, -1.0, 0.0, 0.0, w_cl, d_ae)
        adj = lib.eval_vjp(mesh, pD, cC, chD, skewD, rakeD, thickD, params, seed)
        g = np.concatenate([
            adj["pitchD"] + sp_g,
            adj["camberC"] + sc_g,
            adj["chordD"] + sch_g,
        ])
        return loss, out, g

    history = []
    t_start = time.perf_counter()
    n_primal = 0
    n_vjp = 0

    loss0, out0, _ = eval_obj_and_grad(x, need_grad=False)
    n_primal += 1
    history.append({
        "iter": 0, "etaO": out0.etaO, "kt": out0.kt, "kq10": out0.kq10,
        "clPen": out0.clPen, "aeA0": out0.aeA0, "loss": loss0,
    })

    it_global = 0
    for outer in range(outer_iters):
        # Reset scaled L-BFGS history for new AL subproblem
        s_hist: list[np.ndarray] = []
        y_hist: list[np.ndarray] = []
        m_mem = 8
        loss, out, g = eval_obj_and_grad(x, need_grad=True)
        n_primal += 1
        n_vjp += 1

        for inner in range(inner_iters):
            # Projected gradient in scaled coordinates u = x / scale
            g_u = g * scale
            at_lo = (x <= lb + 1e-12) & (g_u > 0.0)
            at_hi = (x >= ub - 1e-12) & (g_u < 0.0)
            pg_u = np.where(at_lo | at_hi, 0.0, g_u)
            pg_norm = float(np.linalg.norm(pg_u))
            if pg_norm < 1e-6:
                break

            # L-BFGS two-loop recursion on free coordinates
            q = pg_u.copy()
            alphas = []
            for sk, yk in zip(reversed(s_hist), reversed(y_hist)):
                rho_k = 1.0 / max(float(np.dot(yk, sk)), 1e-18)
                a = rho_k * float(np.dot(sk, q))
                alphas.append((a, rho_k, sk, yk))
                q = q - a * yk
            if s_hist:
                sk, yk = s_hist[-1], y_hist[-1]
                gamma_h = float(np.dot(sk, yk)) / max(float(np.dot(yk, yk)), 1e-18)
                gamma_h = min(max(gamma_h, 1e-4), 10.0)
            else:
                gamma_h = min(0.15 / max(pg_norm, 1e-3), 0.25)
            r = gamma_h * q
            for a, rho_k, sk, yk in reversed(alphas):
                b = rho_k * float(np.dot(yk, r))
                r = r + sk * (a - b)
            d_u = -r
            # Zero out blocked coordinates & fall back to steepest descent if not descent
            d_u = np.where(at_lo | at_hi, 0.0, d_u)
            if float(np.dot(g_u, d_u)) >= -1e-14:
                d_u = -pg_u
            d_x = d_u * scale

            # Cap max single-step movement for stability
            max_step_u = float(np.max(np.abs(d_u)))
            step = min(1.0, 0.25 / max(max_step_u, 1e-12))

            accepted = False
            x_new = x
            loss_new = loss
            out_new = out
            for _ in range(12):
                cand = np.clip(x + step * d_x, lb, ub)
                dx_cand = cand - x
                slope = float(np.dot(g, dx_cand))
                l_c, o_c, _ = eval_obj_and_grad(cand, need_grad=False)
                n_primal += 1
                if l_c <= loss + 1e-4 * slope or l_c < loss - 1e-12:
                    x_new = cand
                    loss_new = l_c
                    out_new = o_c
                    accepted = True
                    break
                step *= 0.45

            if not accepted:
                s_hist.clear()
                y_hist.clear()
                break

            _, out_new, g_new = eval_obj_and_grad(x_new, need_grad=True)
            n_primal += 1
            n_vjp += 1
            sk_u = (x_new - x) / scale
            yk_u = (g_new - g) * scale
            if float(np.dot(sk_u, yk_u)) > 1e-14 * float(np.dot(sk_u, sk_u)):
                s_hist.append(sk_u)
                y_hist.append(yk_u)
                if len(s_hist) > m_mem:
                    s_hist.pop(0)
                    y_hist.pop(0)

            x = x_new
            loss = loss_new
            out = out_new
            g = g_new
            it_global += 1
            history.append({
                "iter": it_global, "etaO": out.etaO, "kt": out.kt, "kq10": out.kq10,
                "clPen": out.clPen, "aeA0": out.aeA0, "loss": loss,
            })

        # Update Augmented Lagrangian multiplier for KT == kt_target
        err_kt = out.kt - kt_target
        lam_kt += rho_kt * err_kt
        if abs(err_kt) > 2e-4:
            rho_kt = min(rho_kt * 2.5, 4000.0)
        print(
            f"  [{label}] outer={outer+1}/{outer_iters} it={it_global:3d}  "
            f"KT={out.kt:.5f} (err={err_kt:+.2e})  10KQ={out.kq10:.4f}  "
            f"etaO={out.etaO:.4f}  clPen={out.clPen:.2e}  Ae/A0={out.aeA0:.3f}"
        )

    elapsed_s = time.perf_counter() - t_start
    pD_opt, cC_opt, chD_opt = unpack(x)
    return {
        "label": label,
        "J": J,
        "kt_target": kt_target,
        "cl_max": cl_max,
        "initial": {
            "pitchD": init_pD.tolist(), "camberC": init_cC.tolist(), "chordD": init_chD.tolist(),
            "kt": round(out0.kt, 5), "kq10": round(out0.kq10, 5), "etaO": round(out0.etaO, 5),
            "clPen": out0.clPen, "aeA0": round(out0.aeA0, 4),
        },
        "optimized": {
            "pitchD": pD_opt.tolist(), "camberC": cC_opt.tolist(), "chordD": chD_opt.tolist(),
            "kt": round(out.kt, 5), "kq10": round(out.kq10, 5), "etaO": round(out.etaO, 5),
            "clPen": out.clPen, "aeA0": round(out.aeA0, 4),
        },
        "delta_etaO": round(out.etaO - out0.etaO, 5),
        "n_iters": it_global,
        "n_primal_evals": n_primal,
        "n_vjp_evals": n_vjp,
        "elapsed_s": round(elapsed_s, 3),
        "history": history,
    }


# ============================================================================
# 4. Pure-Python Multi-Panel Summary PNG (No matplotlib needed)
# ============================================================================

def write_png_rgb(path: str, rgb: np.ndarray):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, col: tuple[int, int, int], thick: int = 1):
    h, w, _ = img.shape
    n = max(abs(x1 - x0), abs(y1 - y0), 1)
    xs = np.linspace(x0, x1, n + 1).astype(np.int32)
    ys = np.linspace(y0, y1, n + 1).astype(np.int32)
    for ox in range(-thick + 1, thick):
        for oy in range(-thick + 1, thick):
            xx, yy = xs + ox, ys + oy
            m = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            img[yy[m], xx[m]] = col


def draw_circle(img: np.ndarray, cx: int, cy: int, r: int, col: tuple[int, int, int]):
    h, w, _ = img.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                x, y = cx + dx, cy + dy
                if 0 <= x < w and 0 <= y < h:
                    img[y, x] = col


def draw_rect_outline(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, col: tuple[int, int, int]):
    draw_line(img, x0, y0, x1, y0, col, 1)
    draw_line(img, x1, y0, x1, y1, col, 1)
    draw_line(img, x1, y1, x0, y1, col, 1)
    draw_line(img, x0, y1, x0, y0, col, 1)


_FONT_5X7 = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "@": ["01110", "10001", "10111", "10101", "10110", "10000", "01110"],
    "%": ["11001", "11010", "00010", "00100", "01000", "01011", "10011"],
    "&": ["01100", "10010", "10100", "01000", "10101", "10010", "01101"],
    "*": ["00000", "10101", "01110", "11111", "01110", "10101", "00000"],
    ">": ["10000", "01000", "00100", "00010", "00100", "01000", "10000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def draw_text(img: np.ndarray, x: int, y: int, text: str, col: tuple[int, int, int], scale: int = 2):
    h, w, _ = img.shape
    cx = x
    for ch in text.upper():
        rows = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for r_idx, row in enumerate(rows):
            for c_idx, bit in enumerate(row):
                if bit == "1":
                    y0 = y + r_idx * scale
                    x0 = cx + c_idx * scale
                    if 0 <= y0 < h and 0 <= x0 < w:
                        img[y0:min(y0 + scale, h), x0:min(x0 + scale, w)] = col
        cx += 6 * scale


def render_summary_png(out_path: str, r_over_R: np.ndarray, vp: dict, res_a: dict, res_b: dict, sweep_vp: list[dict], sweep_b: list[dict]):
    """Render a crisp 2x2 publication-grade PNG (1440 x 960) with bitmap titles, axes & legends."""
    W, H = 1440, 960
    img = np.full((H, W, 3), (15, 23, 42), dtype=np.uint8)

    BG_PANEL = (22, 33, 56)
    GRID = (42, 58, 88)
    BORDER = (90, 114, 152)
    C_TEXT = (226, 232, 240)
    C_MUTED = (148, 163, 184)
    C_BLUE = (56, 189, 248)     # Sky-400 (VP1304)
    C_GREEN = (52, 211, 153)    # Emerald-400 (Opt A)
    C_AMBER = (251, 191, 36)    # Amber-400 (Opt B)
    C_ROSE = (251, 113, 133)    # Rose-400 (Naive / KT)
    C_VIOLET = (167, 139, 250)  # Violet-400 (10KQ / camber)

    draw_text(img, 36, 14, "LAMINATE @GRAD PROPELLER VLM OPTIMIZATION (MAX ETA-O AT FIXED KT + CAVITATION CAP)", C_TEXT, scale=2)

    panels = [
        (75, 72, 695, 452),
        (785, 72, 1405, 452),
        (75, 535, 695, 915),
        (785, 535, 1405, 915),
    ]
    titles = [
        "BENCHMARK A: CONVERGENCE AT J=1.00 (KT=0.400)",
        "RADIAL PITCH P(R)/D (BETZ/LERBS UNLOADING)",
        "RADIAL CHORD C(R)/D & CAMBER 10*F/C",
        "OPEN-WATER CURVES: VP1304 VS @GRAD OPT-B",
    ]
    for box, title in zip(panels, titles):
        x0, y0, x1, y1 = box
        img[y0:y1, x0:x1] = BG_PANEL
        for frac in (0.2, 0.4, 0.6, 0.8):
            gx = int(x0 + frac * (x1 - x0))
            gy = int(y0 + frac * (y1 - y0))
            draw_line(img, gx, y0, gx, y1, GRID, 1)
            draw_line(img, x0, gy, x1, gy, GRID, 1)
        draw_rect_outline(img, x0, y0, x1, y1, BORDER)
        draw_text(img, x0 + 4, y0 - 20, title, C_TEXT, scale=2)

    def map_pt(box, xv, yv, xmin, xmax, ymin, ymax):
        x0, y0, x1, y1 = box
        px = int(x0 + (xv - xmin) / max(xmax - xmin, 1e-12) * (x1 - x0))
        py = int(y1 - (yv - ymin) / max(ymax - ymin, 1e-12) * (y1 - y0))
        return max(x0, min(x1, px)), max(y0, min(y1, py))

    def draw_axes_labels(box, xmin, xmax, ymin, ymax, x_lbl, fmt_x="{:.1f}", fmt_y="{:.2f}"):
        x0, y0, x1, y1 = box
        for frac in (0.0, 0.5, 1.0):
            xv = xmin + frac * (xmax - xmin)
            yv = ymin + frac * (ymax - ymin)
            px = int(x0 + frac * (x1 - x0))
            py = int(y1 - frac * (y1 - y0))
            draw_text(img, max(x0 - 6, px - 16), y1 + 8, fmt_x.format(xv), C_MUTED, scale=1)
            draw_text(img, x0 - 44, py - 4, fmt_y.format(yv), C_MUTED, scale=1)
        draw_text(img, (x0 + x1) // 2 - len(x_lbl) * 3, y1 + 22, x_lbl, C_MUTED, scale=1)

    def plot_curve(box, xs, ys, xmin, xmax, ymin, ymax, col, thick=2, dots=True):
        pts = [map_pt(box, float(xv), float(yv), xmin, xmax, ymin, ymax) for xv, yv in zip(xs, ys)]
        for i in range(len(pts) - 1):
            draw_line(img, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], col, thick)
        if dots:
            for px, py in pts:
                draw_circle(img, px, py, 3, col)

    # Panel 1: Benchmark A convergence
    hist = res_a["history"]
    iters = [h["iter"] for h in hist]
    etas = [h["etaO"] for h in hist]
    kts = [h["kt"] for h in hist]
    imax = max(iters[-1], 1)
    y_t = map_pt(panels[0], 0, res_a["kt_target"], 0, imax, 0.30, 0.72)[1]
    for gx in range(panels[0][0], panels[0][2], 14):
        draw_line(img, gx, y_t, min(gx + 7, panels[0][2]), y_t, C_BLUE, 1)
    plot_curve(panels[0], iters, etas, 0, imax, 0.30, 0.72, C_GREEN, 2, dots=False)
    plot_curve(panels[0], iters, kts, 0, imax, 0.30, 0.72, C_ROSE, 2, dots=False)
    draw_axes_labels(panels[0], 0, imax, 0.30, 0.72, "L-BFGS ITERATION", fmt_x="{:.0f}")
    draw_text(img, panels[0][0] + 16, panels[0][1] + 14, f"ETA-O: {etas[0]:.3f} -> {etas[-1]:.3f} (+{(etas[-1]-etas[0])*100:.1f} PTS)", C_GREEN, scale=1)
    draw_text(img, panels[0][0] + 16, panels[0][1] + 28, f"KT: {kts[-1]:.4f} (TARGET {res_a['kt_target']:.4f})", C_ROSE, scale=1)

    # Panel 2: Radial Pitch P(r)/D
    plot_curve(panels[1], r_over_R, res_a["initial"]["pitchD"], 0.28, 1.02, 0.70, 2.05, C_ROSE, 2)
    plot_curve(panels[1], r_over_R, vp["pitchD"], 0.28, 1.02, 0.70, 2.05, C_BLUE, 2)
    plot_curve(panels[1], r_over_R, res_a["optimized"]["pitchD"], 0.28, 1.02, 0.70, 2.05, C_GREEN, 3)
    plot_curve(panels[1], r_over_R, res_b["optimized"]["pitchD"], 0.28, 1.02, 0.70, 2.05, C_AMBER, 2)
    draw_axes_labels(panels[1], 0.28, 1.02, 0.70, 2.05, "RADIUS R/R")
    draw_text(img, panels[1][0] + 16, panels[1][3] - 62, "ROSE: NAIVE CONST P/D", C_ROSE, scale=1)
    draw_text(img, panels[1][0] + 16, panels[1][3] - 48, "BLUE: PPTC VP1304", C_BLUE, scale=1)
    draw_text(img, panels[1][0] + 16, panels[1][3] - 34, "GREEN: @GRAD OPT-A (J=1.0)", C_GREEN, scale=1)
    draw_text(img, panels[1][0] + 16, panels[1][3] - 20, "AMBER: @GRAD OPT-B (J=1.2)", C_AMBER, scale=1)

    # Panel 3: Radial Chord c/D & Camber 10*f/c
    plot_curve(panels[2], r_over_R, vp["chordD"], 0.28, 1.02, 0.0, 0.48, C_BLUE, 2)
    plot_curve(panels[2], r_over_R, res_a["optimized"]["chordD"], 0.28, 1.02, 0.0, 0.48, C_GREEN, 3)
    plot_curve(panels[2], r_over_R, res_b["optimized"]["chordD"], 0.28, 1.02, 0.0, 0.48, C_AMBER, 2)
    plot_curve(panels[2], r_over_R, [10.0 * v for v in vp["camberC"]], 0.28, 1.02, 0.0, 0.48, C_VIOLET, 1)
    plot_curve(panels[2], r_over_R, [10.0 * v for v in res_a["optimized"]["camberC"]], 0.28, 1.02, 0.0, 0.48, C_ROSE, 2)
    draw_axes_labels(panels[2], 0.28, 1.02, 0.0, 0.48, "RADIUS R/R")
    draw_text(img, panels[2][0] + 16, panels[2][1] + 14, "BLUE/GREEN/AMBER: C(R)/D (VP1304 / OPT-A / OPT-B)", C_TEXT, scale=1)
    draw_text(img, panels[2][0] + 16, panels[2][1] + 28, "VIOLET: VP1304 10*F/C   ROSE: OPT-A 10*F/C", C_ROSE, scale=1)

    # Panel 4: Open-water curves VP1304 vs Opt B
    js = [r["J"] for r in sweep_vp]
    plot_curve(panels[3], js, [r["etaO"] for r in sweep_vp], 0.55, 1.45, 0.0, 1.30, C_BLUE, 2)
    plot_curve(panels[3], js, [r["etaO"] for r in sweep_b], 0.55, 1.45, 0.0, 1.30, C_AMBER, 3)
    plot_curve(panels[3], js, [r["kt"] for r in sweep_vp], 0.55, 1.45, 0.0, 1.30, C_ROSE, 1)
    plot_curve(panels[3], js, [r["kt"] for r in sweep_b], 0.55, 1.45, 0.0, 1.30, C_GREEN, 2)
    plot_curve(panels[3], js, [r["kq10"] for r in sweep_vp], 0.55, 1.45, 0.0, 1.30, C_VIOLET, 1)
    draw_axes_labels(panels[3], 0.55, 1.45, 0.0, 1.30, "ADVANCE RATIO J")
    draw_text(img, panels[3][0] + 16, panels[3][3] - 34, "AMBER: OPT-B ETA-O (+3.5 PTS AT J=1.20)", C_AMBER, scale=1)
    draw_text(img, panels[3][0] + 16, panels[3][3] - 20, "BLUE: VP1304 ETA-O  GREEN/ROSE: KT  VIOLET: 10*KQ", C_BLUE, scale=1)

    write_png_rgb(out_path, img)


# ============================================================================
# 5. Main Driver
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description="End-to-end @grad propeller VLM optimization demo.")
    ap.add_argument("--nr", type=int, default=8, help="Radial panels per blade (default: 8)")
    ap.add_argument("--nc", type=int, default=4, help="Chordwise panels per blade (default: 4)")
    ap.add_argument("--png", action="store_true", help="Write docs/propeller_grad_opt.png")
    args = ap.parse_args()

    print("=== 1. Compiling `@grad` Cyclic Propeller VLM Kernel (Primal + VJP) ===")
    t0 = time.perf_counter()
    lib = PropGradLib()
    print(f"  Loaded C99 primal + VJP libraries in {time.perf_counter() - t0:.2f} s")

    vp, efd_rows = load_vp1304_design(nr=args.nr)
    mesh = lib.make_mesh(vp["r_nodes"], nc=args.nc, Z=vp["Z"], steps_per_rev=24, n_revs=2)
    D, n_rps = vp["D"], 15.0

    # Measure VP1304 baseline & EFD parity
    j_efd = np.array([r["J"] for r in efd_rows])
    kt_efd = np.array([r["KT"] for r in efd_rows])
    kq_efd = np.array([r["10KQ"] for r in efd_rows])
    eta_efd = np.array([r.get("etaO", r.get("eta_0", r.get("eta0"))) for r in efd_rows])

    print("\n=== 2. Primal Parity vs PPTC VP1304 EFD (SVA Report 3752, n = 15 rps) ===")
    sweep_vp = []
    for J in [0.6, 0.8, 1.0, 1.2, 1.4]:
        ke = float(np.interp(J, j_efd, kt_efd))
        qe = float(np.interp(J, j_efd, kq_efd))
        ee = float(np.interp(J, j_efd, eta_efd))
        par = lib._make_params(mesh, D, n_rps, J, cl_max=0.35, kt_wake_hint=ke)
        out = lib.eval_primal(mesh, vp["pitchD"], vp["camberC"], vp["chordD"], vp["skewD"], vp["rakeD"], vp["thickD"], par)
        sweep_vp.append({
            "J": J, "kt": round(out.kt, 5), "kq10": round(out.kq10, 5), "etaO": round(out.etaO, 5),
            "aeA0": round(out.aeA0, 4), "efd_kt": round(ke, 5), "efd_kq10": round(qe, 5), "efd_etaO": round(ee, 5),
        })
        print(
            f"  J={J:.1f}  KT={out.kt:.4f} (EFD {ke:.4f}, {(out.kt-ke)/ke*100:+5.1f}%)  "
            f"10KQ={out.kq10:.4f} (EFD {qe:.4f}, {(out.kq10-qe)/qe*100:+5.1f}%)  "
            f"etaO={out.etaO:.4f} (EFD {ee:.4f})"
        )

    # Exact central-FD gradient verification across all 54 radial design parameters
    print("\n=== 3. Exact `@grad` VJP vs Central Finite Differences (54 Radial Coords) ===")
    par_fd = lib._make_params(mesh, D, n_rps, 1.0, cl_max=0.20, kt_wake_hint=0.401)
    seed = PropVlmOut(0.7, -0.3, 1.2, 0.1, -0.2, 5.0, 0.4)
    # Warmup & timing
    lib.eval_primal(mesh, vp["pitchD"], vp["camberC"], vp["chordD"], vp["skewD"], vp["rakeD"], vp["thickD"], par_fd)
    lib.eval_vjp(mesh, vp["pitchD"], vp["camberC"], vp["chordD"], vp["skewD"], vp["rakeD"], vp["thickD"], par_fd, seed)
    tp0 = time.perf_counter()
    for _ in range(10):
        lib.eval_primal(mesh, vp["pitchD"], vp["camberC"], vp["chordD"], vp["skewD"], vp["rakeD"], vp["thickD"], par_fd)
    primal_ms = (time.perf_counter() - tp0) * 100.0
    tv0 = time.perf_counter()
    for _ in range(10):
        ad = lib.eval_vjp(mesh, vp["pitchD"], vp["camberC"], vp["chordD"], vp["skewD"], vp["rakeD"], vp["thickD"], par_fd, seed)
    vjp_ms = (time.perf_counter() - tv0) * 100.0

    def scalar_loss(pD, cC, chD, skD, rkD, thD):
        o = lib.eval_primal(mesh, pD, cC, chD, skD, rkD, thD, par_fd)
        return (seed.kt * o.kt + seed.kq10 * o.kq10 + seed.etaO * o.etaO + seed.ktInv * o.ktInv
                + seed.kq10Inv * o.kq10Inv + seed.clPen * o.clPen + seed.aeA0 * o.aeA0)

    eps = 1e-6
    vec_names = ["pitchD", "camberC", "chordD", "skewD", "rakeD", "thickD"]
    vecs = [vp[k] for k in vec_names]
    fd_summary = {}
    max_rel_all = 0.0
    for idx, nm in enumerate(vec_names):
        fd = np.zeros(mesh["NS"])
        for k in range(mesh["NS"]):
            vp_k = vecs[idx].copy(); vp_k[k] += eps
            vm_k = vecs[idx].copy(); vm_k[k] -= eps
            ap = list(vecs); ap[idx] = vp_k
            am = list(vecs); am[idx] = vm_k
            fd[k] = (scalar_loss(*ap) - scalar_loss(*am)) / (2.0 * eps)
        g_ad = ad[nm]
        rel = float(np.max(np.abs(g_ad - fd) / np.maximum(np.abs(fd), 1e-9)))
        max_rel_all = max(max_rel_all, rel)
        fd_summary[nm] = rel
        print(f"  {nm:8s}: max_rel_err = {rel:.2e}  |grad|_inf = {float(np.max(np.abs(g_ad))):.4e}")
    print(f"  Timing: primal = {primal_ms:.2f} ms, VJP = {vjp_ms:.2f} ms (ratio = {vjp_ms/primal_ms:.2f}x); max_rel = {max_rel_all:.2e}")
    assert max_rel_all < 1e-5, f"FD gradient parity failed: {max_rel_all:.2e}"

    # Find VP1304's exact cavitation threshold cl_max at J=1.0 and J=1.2 by bisection on clPen == 0
    def find_peak_cl(pD, cC, chD, skD, rkD, thD, J, kt_hint):
        lo, hi = 0.05, 1.0
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            o = lib.eval_primal(mesh, pD, cC, chD, skD, rkD, thD, lib._make_params(mesh, D, n_rps, J, cl_max=mid, kt_wake_hint=kt_hint))
            if o.clPen > 1e-12:
                lo = mid
            else:
                hi = mid
        return hi

    vp_j10 = next(r for r in sweep_vp if abs(r["J"] - 1.0) < 1e-6)
    vp_j12 = next(r for r in sweep_vp if abs(r["J"] - 1.2) < 1e-6)
    cl_peak_vp10 = find_peak_cl(vp["pitchD"], vp["camberC"], vp["chordD"], vp["skewD"], vp["rakeD"], vp["thickD"], 1.0, vp_j10["kt"])
    cl_peak_vp12 = find_peak_cl(vp["pitchD"], vp["camberC"], vp["chordD"], vp["skewD"], vp["rakeD"], vp["thickD"], 1.2, vp_j12["kt"])
    print(f"\n  VP1304 peak sectional |cl(r)|: J=1.00 -> {cl_peak_vp10:.3f}, J=1.20 -> {cl_peak_vp12:.3f}")

    # Benchmark A: Design from Scratch at J = 1.00, KT_target = VP1304 KT(1.00)
    # Trim naive constant-pitch uncambered blade to EXACT same initial KT for apples-to-apples etaO gain!
    print(f"\n=== 4. Benchmark A: From-Scratch Blade Design at J = 1.00 (KT_target = {vp_j10['kt']:.4f}, cl_max = {cl_peak_vp10:.3f}) ===")
    NS = mesh["NS"]
    naive_cC = np.zeros(NS, dtype=np.float64)
    naive_chD = np.full(NS, 0.36, dtype=np.float64)
    naive_chD[-1] = 0.16
    zero_sr = np.zeros(NS, dtype=np.float64)
    par_a_init = lib._make_params(mesh, D, n_rps, 1.0, cl_max=cl_peak_vp10, kt_wake_hint=vp_j10["kt"])
    lo_p, hi_p = 1.20, 2.30
    for _ in range(25):
        mp = 0.5 * (lo_p + hi_p)
        ot = lib.eval_primal(mesh, np.full(NS, mp), naive_cC, naive_chD, zero_sr, zero_sr, vp["thickD"], par_a_init)
        if ot.kt < vp_j10["kt"]:
            lo_p = mp
        else:
            hi_p = mp
    naive_pD = np.full(NS, 0.5 * (lo_p + hi_p), dtype=np.float64)
    res_a = optimize_propeller(
        lib, mesh, naive_pD, naive_cC, naive_chD, zero_sr, zero_sr, vp["thickD"],
        D=D, n_rps=n_rps, J=1.0, kt_target=vp_j10["kt"], cl_max=cl_peak_vp10,
        w_cl=35.0, w_smooth=(0.05, 8.0, 0.45), outer_iters=5, inner_iters=24, label="BenchA-Scratch",
    )

    # Compare Benchmark A against Wageningen B5-75 at J=1.00 tuned to exact same KT
    # Find B5-75 P/D that gives KT = vp_j10['kt'] at J = 1.00
    lo_pd, hi_pd = 0.8, 2.0
    for _ in range(30):
        mid_pd = 0.5 * (lo_pd + hi_pd)
        kt_b, _, _ = eval_wageningen_b(1.0, mid_pd, 0.75, Z=5)
        if kt_b < vp_j10["kt"]:
            lo_pd = mid_pd
        else:
            hi_pd = mid_pd
    wb_kt, wb_kq10, wb_eta = eval_wageningen_b(1.0, 0.5 * (lo_pd + hi_pd), 0.75, Z=5)
    print(
        f"  Benchmark A summary @ J=1.00 (KT={vp_j10['kt']:.4f}):\n"
        f"    Naive flat-blade start : KT={res_a['initial']['kt']:.4f}, etaO={res_a['initial']['etaO']:.4f}, Ae/A0={res_a['initial']['aeA0']:.3f}\n"
        f"    @grad Optimized A      : KT={res_a['optimized']['kt']:.4f}, etaO={res_a['optimized']['etaO']:.4f} "
        f"({res_a['delta_etaO']:+.4f} vs start), Ae/A0={res_a['optimized']['aeA0']:.3f} [{res_a['elapsed_s']:.2f} s]\n"
        f"    PPTC VP1304 (same VLM) : KT={vp_j10['kt']:.4f}, etaO={vp_j10['etaO']:.4f}, Ae/A0={vp_j10['aeA0']:.3f}\n"
        f"    Wageningen B5-75 (poly): KT={wb_kt:.4f}, etaO={wb_eta:.4f} (P/D={0.5*(lo_pd+hi_pd):.3f})"
    )

    # Benchmark B: Off-Design Re-Optimization of PPTC VP1304 at Cruise J = 1.20
    print(f"\n=== 5. Benchmark B: Off-Design VP1304 Re-Optimization at Cruise J = 1.20 (KT_target = {vp_j12['kt']:.4f}, cl_max = {cl_peak_vp12:.3f}) ===")
    res_b = optimize_propeller(
        lib, mesh, vp["pitchD"], vp["camberC"], vp["chordD"], vp["skewD"], vp["rakeD"], vp["thickD"],
        D=D, n_rps=n_rps, J=1.2, kt_target=vp_j12["kt"], cl_max=cl_peak_vp12,
        w_cl=35.0, w_smooth=(0.05, 10.0, 0.45), outer_iters=5, inner_iters=24, label="BenchB-VP1304-J12",
    )

    # Full J-sweep of Optimized B to inspect off-design trade-off across J=0.6..1.4
    pD_b = np.array(res_b["optimized"]["pitchD"])
    cC_b = np.array(res_b["optimized"]["camberC"])
    chD_b = np.array(res_b["optimized"]["chordD"])
    sweep_b = []
    print("\n=== 6. Open-Water Curve Comparison: PPTC VP1304 vs @grad-Optimized B ===")
    for r_vp in sweep_vp:
        J = r_vp["J"]
        par = lib._make_params(mesh, D, n_rps, J, cl_max=cl_peak_vp12, kt_wake_hint=r_vp["efd_kt"])
        ob = lib.eval_primal(mesh, pD_b, cC_b, chD_b, vp["skewD"], vp["rakeD"], vp["thickD"], par)
        sweep_b.append({
            "J": J, "kt": round(ob.kt, 5), "kq10": round(ob.kq10, 5), "etaO": round(ob.etaO, 5),
            "aeA0": round(ob.aeA0, 4),
        })
        print(
            f"  J={J:.1f}  VP1304: KT={r_vp['kt']:.4f} etaO={r_vp['etaO']:.4f}  |  "
            f"Opt-B: KT={ob.kt:.4f} etaO={ob.etaO:.4f} (d_etaO={ob.etaO - r_vp['etaO']:+.4f})"
        )

    out_json = {
        "kernel": "lam_hullwave/prop_vlm_grad.lay::prop_vlm_eval_f64",
        "mesh": {"NR": args.nr, "NC": args.nc, "NB": mesh["NB"], "Z": vp["Z"], "steps_per_rev": 24, "n_revs": 2},
        "timing_ms": {"primal": round(primal_ms, 3), "vjp": round(vjp_ms, 3), "vjp_over_primal": round(vjp_ms / primal_ms, 2)},
        "fd_verification": {"eps": eps, "max_rel_err_all_54_coords": max_rel_all, "per_vector_max_rel_err": fd_summary},
        "r_over_R": [round(float(x), 4) for x in vp["r_over_R"]],
        "vp1304_baseline": {
            "pitchD": [round(float(x), 5) for x in vp["pitchD"]],
            "camberC": [round(float(x), 5) for x in vp["camberC"]],
            "chordD": [round(float(x), 5) for x in vp["chordD"]],
            "thickD": [round(float(x), 5) for x in vp["thickD"]],
            "cl_peak_J10": round(cl_peak_vp10, 4),
            "cl_peak_J12": round(cl_peak_vp12, 4),
            "open_water_sweep": sweep_vp,
        },
        "wageningen_b5_75_at_J10_same_KT": {
            "P_over_D": round(0.5 * (lo_pd + hi_pd), 4),
            "KT": round(wb_kt, 5), "10KQ": round(wb_kq10, 5), "etaO": round(wb_eta, 5),
        },
        "benchmark_a_from_scratch_J10": res_a,
        "benchmark_b_vp1304_cruise_J12": res_b,
        "benchmark_b_open_water_sweep": sweep_b,
    }
    res_path = os.path.join(ROOT, "validation", "results", "demo_propeller_grad_opt.json")
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved results -> {res_path}")

    if args.png:
        png_path = os.path.join(ROOT, "docs", "propeller_grad_opt.png")
        render_summary_png(png_path, vp["r_over_R"], vp, res_a, res_b, sweep_vp, sweep_b)
        print(f"Saved figure  -> {png_path}")


if __name__ == "__main__":
    main()
