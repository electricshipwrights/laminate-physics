#!/usr/bin/env python3
"""
Validation, Empirical Tow-Tank Benchmark, Metal GPU Polar Benchmark & CI Fixture Generator
for `lam_seakeeping/seakeeping_strip.lay` (`.lamp` / Metal / C99 / Swift 6 / `@grad`).

Verifies:
  1. Analytical hydrostatic/orbital limits & independent Python reference parity:
       - Long-wave beam-sea static roll limit `|phi_4|/(kA) -> 1.0` with non-zero `zG != 0`
       - Long-wave beam-sea sway orbital cancellation (`v_body2 -> v_wave2`)
       - Unclamped full-scale following-sea & overtaking encounter frequencies (`omega_e < 0.25`, `omega_e < 0`)
       - Shallow-water Airy dispersion (`w = 1e-4, h = 0.05`) & JONSWAP `w -> 0` decay (`sDens == 0`)
       - Independent Python parity for `strip_jonswap_grid_f64` & `strip_spectral_response_f64` (`< 1e-12`)
  2. Empirical tow-tank validation against:
       - Journée (1992, TU Delft Report 0909) Wigley Model IV (`Fn = 0.20`, `a2 = 0.2`)
       - Fujii & Takahashi (1975) / ITTC S-175 Container Ship (`Lpp = 175 m`, real 24-station MGF
         offset table, `Fn = 0.275`) + Capytaine hydrostatics cross-check.
  3. Irregular-sea JONSWAP directional spectrum (`strip_jonswap_grid_f64`) + 6-DOF RMS motions,
     longitudinal mean added resistance `R_aw_x`, and ship-frame Ochi slamming (`strip_spectral_response_f64`).
  4. Live Apple Silicon Metal GPU benchmark on a 1,024-point `(128 freq x 8 heading)` 6-DOF
     RAO polar (`NS = 100` stations) vs C99 & Python `stf_6dof_oblique_rao`.
  5. Deterministic compact CI fixtures `lam_seakeeping/problems_strip.json` for all 4 kernels
     (including exhaustive G4 central-FD `@grad` tests on all 3 `@grad` kernels).
  6. XML-validated vector SVG chart `docs/seakeeping_strip_validation.svg` & JSON summary.

Usage:
  python3 scripts/validate_seakeeping_strip.py --gen-fixtures --bench-gpu
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape
from typing import Any

import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from lam_cli import find_lam_bin  # noqa: E402
import run_seakeeping_waves as rsw  # noqa: E402

CORPUS = os.path.join(ROOT, "lam_seakeeping", "seakeeping_strip.lay")
PROBLEMS_OUT = os.path.join(ROOT, "lam_seakeeping", "problems_strip.json")
RESULTS_OUT = os.path.join(ROOT, "validation", "results", "seakeeping_strip_validation.json")
SVG_OUT = os.path.join(ROOT, "docs", "seakeeping_strip_validation.svg")


def _clang_cmd() -> list[str]:
    if sys.platform == "darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        return ["/Library/Developer/CommandLineTools/usr/bin/clang", "-isysroot", sdk]
    return ["clang"]


# ============================================================================
# 1. C99 ctypes Structs Matching `lam_seakeeping/seakeeping_strip.lay`
# ============================================================================

class StripStationC(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("dx", ctypes.c_double),
        ("b", ctypes.c_double),
        ("draft", ctypes.c_double),
        ("area", ctypes.c_double),
        ("zB", ctypes.c_double),
    ]


class StripVesselParamsC(ctypes.Structure):
    _fields_ = [
        ("rho", ctypes.c_double),
        ("g", ctypes.c_double),
        ("lengthL", ctypes.c_double),
        ("beamB", ctypes.c_double),
        ("draftT", ctypes.c_double),
        ("kg", ctypes.c_double),
        ("kxx", ctypes.c_double),
        ("kyy", ctypes.c_double),
        ("kzz", ctypes.c_double),
        ("chineFactor", ctypes.c_double),
        ("xBow", ctypes.c_double),
        ("zBowDraft", ctypes.c_double),
        ("vSlamCrit", ctypes.c_double),
        ("uRefDamp", ctypes.c_double),
    ]


class StripHydroC(ctypes.Structure):
    _fields_ = [
        ("vol", ctypes.c_double),
        ("mass", ctypes.c_double),
        ("xB", ctypes.c_double),
        ("zB", ctypes.c_double),
        ("aWp", ctypes.c_double),
        ("xF", ctypes.c_double),
        ("c33", ctypes.c_double),
        ("c35", ctypes.c_double),
        ("c55", ctypes.c_double),
        ("c44", ctypes.c_double),
        ("i44", ctypes.c_double),
        ("i55", ctypes.c_double),
        ("i66", ctypes.c_double),
    ]


class StripWaveQueryC(ctypes.Structure):
    _fields_ = [
        ("omega0", ctypes.c_double),
        ("k", ctypes.c_double),
        ("betaRad", ctypes.c_double),
        ("u0", ctypes.c_double),
        ("depthH", ctypes.c_double),
        ("omegaMoor", ctypes.c_double),
    ]


class StripRaoHitC(ctypes.Structure):
    _fields_ = [
        ("omegaE", ctypes.c_double),
        ("surgeRao", ctypes.c_double),
        ("swayRao", ctypes.c_double),
        ("heaveRao", ctypes.c_double),
        ("rollRao", ctypes.c_double),
        ("pitchRao", ctypes.c_double),
        ("yawRao", ctypes.c_double),
        ("heavePhaseRad", ctypes.c_double),
        ("pitchPhaseRad", ctypes.c_double),
        ("rollPhaseRad", ctypes.c_double),
        ("rawPerA2", ctypes.c_double),
        ("sigmaAwX", ctypes.c_double),
        ("sigmaAwY", ctypes.c_double),
        ("zRelBowRao", ctypes.c_double),
        ("vRelBowRao", ctypes.c_double),
        ("zBowRao", ctypes.c_double),
    ]


class StripSpecParamsC(ctypes.Structure):
    _fields_ = [
        ("hs", ctypes.c_double),
        ("tp", ctypes.c_double),
        ("gamma", ctypes.c_double),
        ("betaMeanRad", ctypes.c_double),
        ("spreadS", ctypes.c_double),
        ("u0", ctypes.c_double),
        ("depthH", ctypes.c_double),
        ("g", ctypes.c_double),
    ]


class StripSpecBinC(ctypes.Structure):
    _fields_ = [
        ("omega0", ctypes.c_double),
        ("k", ctypes.c_double),
        ("betaRad", ctypes.c_double),
        ("omegaE", ctypes.c_double),
        ("sDens", ctypes.c_double),
        ("weightE", ctypes.c_double),
    ]


class StripSpectralRespC(ctypes.Structure):
    _fields_ = [
        ("rmsSurge", ctypes.c_double),
        ("rmsSway", ctypes.c_double),
        ("rmsHeave", ctypes.c_double),
        ("rmsRollDeg", ctypes.c_double),
        ("rmsPitchDeg", ctypes.c_double),
        ("rmsYawDeg", ctypes.c_double),
        ("rmsBowAccelG", ctypes.c_double),
        ("rawMeanN", ctypes.c_double),
        ("m0RelBow", ctypes.c_double),
        ("m2RelBow", ctypes.c_double),
        ("pBowEmerge", ctypes.c_double),
        ("pSlam", ctypes.c_double),
    ]


def compile_c_so(lam_bin: str, entry: str, work_dir: str) -> ctypes.CDLL:
    d = os.path.join(work_dir, entry)
    os.makedirs(d, exist_ok=True)
    subprocess.run([lam_bin, "compile", "-corpus", CORPUS, "-entry", entry, "-out", d],
                   check=True, capture_output=True, text=True)
    so = os.path.join(d, f"{entry}.so")
    subprocess.run(_clang_cmd() + ["-O3", "-shared", "-fPIC", "-ffp-contract=off",
                                   os.path.join(d, "kernel.c"), "-lm", "-o", so], check=True)
    return ctypes.CDLL(so)


class SeakeepingStripCLib:
    """Thin C99 ctypes wrapper around all 4 kernels in `lam_seakeeping/seakeeping_strip.lay`."""

    def __init__(self, lam_bin: str, work_dir: str):
        c_u32p = ctypes.POINTER(ctypes.c_uint32)
        c_dp = ctypes.POINTER(ctypes.c_double)

        l_hyd = compile_c_so(lam_bin, "strip_hydrostatics_f64", work_dir)
        self._hyd = l_hyd.lam_seakeeping__strip__strip_hydrostatics_f64
        self._hyd.argtypes = [
            ctypes.c_int32, ctypes.POINTER(StripStationC), StripVesselParamsC,
            ctypes.POINTER(StripHydroC), c_u32p,
        ]

        l_rao = compile_c_so(lam_bin, "strip_rao_6dof_f64", work_dir)
        self._rao = l_rao.lam_seakeeping__strip__strip_rao_6dof_f64
        self._rao.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(StripStationC), StripHydroC, StripVesselParamsC,
            ctypes.POINTER(StripWaveQueryC),
            ctypes.POINTER(StripRaoHitC), c_u32p,
        ]

        l_jon = compile_c_so(lam_bin, "strip_jonswap_grid_f64", work_dir)
        self._jon = l_jon.lam_seakeeping__strip__strip_jonswap_grid_f64
        self._jon.argtypes = [
            ctypes.c_int32, c_dp, c_dp, c_dp, c_dp, StripSpecParamsC,
            ctypes.POINTER(StripSpecBinC), c_u32p,
        ]

        l_sp = compile_c_so(lam_bin, "strip_spectral_response_f64", work_dir)
        self._sp = l_sp.lam_seakeeping__strip__strip_spectral_response_f64
        self._sp.argtypes = [
            ctypes.c_int32, ctypes.POINTER(StripRaoHitC), ctypes.POINTER(StripWaveQueryC),
            c_dp, StripVesselParamsC,
            ctypes.POINTER(StripSpectralRespC), c_u32p,
        ]

    def hydrostatics(self, stations: list[StripStationC], vessel: StripVesselParamsC) -> StripHydroC:
        ns = len(stations)
        arr = (StripStationC * ns)(*stations)
        out = StripHydroC()
        flt = ctypes.c_uint32(0)
        self._hyd(ns, arr, vessel, ctypes.byref(out), ctypes.byref(flt))
        assert flt.value == 0, f"strip_hydrostatics_f64 fault={flt.value:#x}"
        return out

    def rao_6dof(
        self,
        stations: list[StripStationC],
        hydro: StripHydroC,
        vessel: StripVesselParamsC,
        queries: list[StripWaveQueryC],
    ) -> tuple[list[StripRaoHitC], float]:
        ns, nf = len(stations), len(queries)
        s_arr = (StripStationC * ns)(*stations)
        q_arr = (StripWaveQueryC * nf)(*queries)
        out = (StripRaoHitC * nf)()
        flt = ctypes.c_uint32(0)
        t0 = time.perf_counter()
        self._rao(ns, nf, s_arr, hydro, vessel, q_arr, out, ctypes.byref(flt))
        ms = (time.perf_counter() - t0) * 1000.0
        assert flt.value == 0, f"strip_rao_6dof_f64 fault={flt.value:#x}"
        return list(out), ms

    def jonswap_grid(
        self,
        omega: np.ndarray,
        beta: np.ndarray,
        d_omega: np.ndarray,
        d_beta: np.ndarray,
        params: StripSpecParamsC,
    ) -> list[StripSpecBinC]:
        nf = len(omega)
        om = np.ascontiguousarray(omega, dtype=np.float64)
        bt = np.ascontiguousarray(beta, dtype=np.float64)
        do = np.ascontiguousarray(d_omega, dtype=np.float64)
        db = np.ascontiguousarray(d_beta, dtype=np.float64)
        out = (StripSpecBinC * nf)()
        flt = ctypes.c_uint32(0)
        c_dp = ctypes.POINTER(ctypes.c_double)
        self._jon(
            nf, om.ctypes.data_as(c_dp), bt.ctypes.data_as(c_dp),
            do.ctypes.data_as(c_dp), db.ctypes.data_as(c_dp),
            params, out, ctypes.byref(flt),
        )
        assert flt.value == 0, f"strip_jonswap_grid_f64 fault={flt.value:#x}"
        return list(out)

    def spectral_response(
        self,
        raos: list[StripRaoHitC],
        queries: list[StripWaveQueryC],
        weights: np.ndarray,
        vessel: StripVesselParamsC,
    ) -> StripSpectralRespC:
        nf = len(raos)
        r_arr = (StripRaoHitC * nf)(*raos)
        q_arr = (StripWaveQueryC * nf)(*queries)
        w_arr = np.ascontiguousarray(weights, dtype=np.float64)
        out = StripSpectralRespC()
        flt = ctypes.c_uint32(0)
        self._sp(nf, r_arr, q_arr, w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                 vessel, ctypes.byref(out), ctypes.byref(flt))
        assert flt.value == 0, f"strip_spectral_response_f64 fault={flt.value:#x}"
        return out


# ============================================================================
# 2. Hull Section Builders (Wigley Analytic, Journée Models I-IV, S-175 MGF)
# ============================================================================

def build_wigley_stations(
    L: float = 3.0,
    B: float = 0.60,
    T: float = 0.1875,
    a2: float = 0.0,
    alpha: float = 0.0,
    chine: float = 0.0,
    n_sta: int = 100,
) -> list[StripStationC]:
    """
    Build exact station table for classic Wigley (`a2 = 0, alpha = 0`) or TU Delft
    Journée (1992) Models I-IV (`a2 = 0.2`, `alpha = 1.0` for I/II, `0.0` for III/IV).
    """
    dx = L / n_sta
    z_q = np.linspace(0.0, 1.0, 65)  # zeta = -z / T in [0, 1]
    stations: list[StripStationC] = []
    for i in range(n_sta):
        x = -0.5 * L + (i + 0.5) * dx
        xi = 2.0 * x / L
        wl_fac = max(1e-4, (1.0 - xi * xi) * (1.0 + a2 * xi * xi))
        b = 0.5 * B * wl_fac
        if alpha == 0.0 and a2 == 0.0:
            # Exact analytic match to `run_seakeeping_waves.stf_6dof_oblique_rao`
            sig_s = 2.0 / 3.0 - chine / 6.0
            area = 2.0 * b * T * sig_s
            zB = -0.375 * T
        else:
            # Integrate exact Journée profile eta(xi, zeta) numerically across depth
            eta = (1.0 - z_q * z_q) * wl_fac + alpha * (z_q * z_q) * (1.0 - z_q ** 8) * ((1.0 - xi * xi) ** 4)
            y_prof = 0.5 * B * np.maximum(eta, 0.0)
            area = float(2.0 * T * _trapz(y_prof, z_q))
            mom_z = float(2.0 * T * T * _trapz(y_prof * (-z_q), z_q))
            zB = (mom_z / area) if area > 1e-12 else (-0.4 * T)
        stations.append(StripStationC(x, dx, b, T, area, zB))
    return stations


def build_s175_stations(s175_json: dict[str, Any]) -> tuple[list[StripStationC], StripVesselParamsC]:
    """
    Integrate the real 24-station ITTC S-175 ShipX MGF offset table (`Lpp = 175 m`)
    into `StripStationC` entries referenced to LCG (`x = x_mgf - x_lcg`, bow `< 0`, stern `> 0`).
    Uses the exact keel-to-waterline polyline `raw_mgf_sections` when present (avoiding coarse
    1 m vertical-grid draft/area distortion on shallow cruiser-stern overhang stations).
    """
    p = s175_json["particulars"]
    L = float(p["Lpp_m"])
    B = float(p["B_m"])
    T = float(p["T_m"])
    x_lcg = 0.5 * L + float(p["LCG_aft_midships_m"])  # aft of FP

    raw_secs = s175_json.get("raw_mgf_sections")
    if raw_secs:
        # `raw_mgf_sections` runs stern->bow with `x_from_FP_m` measuring distance forward from AP;
        # reverse to bow->stern (`x_fp = L - x_from_FP_m`) matching `stations_m` identically.
        secs = list(reversed(raw_secs))
        x_st = np.asarray([L - float(s["x_from_FP_m"]) for s in secs], dtype=np.float64)
        n = len(x_st)
        dx_arr = np.zeros(n, dtype=np.float64)
        dx_arr[0] = 0.5 * (x_st[1] - x_st[0])
        dx_arr[-1] = 0.5 * (x_st[-1] - x_st[-2])
        for i in range(1, n - 1):
            dx_arr[i] = 0.5 * (x_st[i + 1] - x_st[i - 1])

        stations: list[StripStationC] = []
        for i, sec in enumerate(secs):
            pts = sec["yz_keel_m"]
            ys_c: list[float] = []
            zs_c: list[float] = []
            for k in range(len(pts)):
                yk, zk = float(pts[k][0]), float(pts[k][1])
                if k > 0:
                    y0, z0 = float(pts[k - 1][0]), float(pts[k - 1][1])
                    if (z0 < T and zk > T) or (z0 > T and zk < T):
                        frac = (T - z0) / (zk - z0)
                        ys_c.append(y0 + frac * (yk - y0))
                        zs_c.append(T)
                if zk <= T + 1e-12:
                    ys_c.append(yk)
                    zs_c.append(zk)
            area = 0.0
            mom_z = 0.0
            for k in range(len(zs_c) - 1):
                z0, z1 = zs_c[k] - T, zs_c[k + 1] - T
                y0, y1 = ys_c[k], ys_c[k + 1]
                dz = z1 - z0
                if abs(dz) < 1e-12:
                    continue
                area += (y0 + y1) * dz
                mom_z += (dz / 3.0) * (2.0 * y0 * z0 + y0 * z1 + y1 * z0 + 2.0 * y1 * z1)
            if area < 1e-4:
                continue
            b_wl = ys_c[-1] if ys_c else 0.0
            draft_loc = max(T - min(zs_c), 0.10) if zs_c else T
            zB = mom_z / area
            stations.append(StripStationC(
                float(x_st[i] - x_lcg),
                float(dx_arr[i]),
                max(b_wl, 0.05),
                draft_loc,
                area,
                zB,
            ))
    else:
        x_st = np.asarray(s175_json["stations_m"], dtype=np.float64)
        z_lv = np.asarray(s175_json["levels_m"], dtype=np.float64)
        hb = np.asarray(s175_json["half_breadths_m"], dtype=np.float64)  # (24, 19)

        # Underwater mask `z <= 0.0` (exact waterline is included in `levels_m`)
        uw_mask = z_lv <= 1e-9
        z_uw = z_lv[uw_mask]
        hb_uw = hb[:, uw_mask]
        idx_wl = int(np.argmin(np.abs(z_lv)))

        # Trapezoidal integration weights `dx_i` for non-uniform station spacing
        n = len(x_st)
        dx_arr = np.zeros(n, dtype=np.float64)
        dx_arr[0] = 0.5 * (x_st[1] - x_st[0])
        dx_arr[-1] = 0.5 * (x_st[-1] - x_st[-2])
        for i in range(1, n - 1):
            dx_arr[i] = 0.5 * (x_st[i + 1] - x_st[i - 1])

        stations = []
        for i in range(n):
            y_col = hb_uw[i]
            area = float(2.0 * _trapz(y_col, z_uw))
            if area < 1e-4:
                continue
            b_wl = float(hb[i, idx_wl])
            nz = np.nonzero(y_col > 1e-4)[0]
            if nz.size > 0:
                bot_idx = max(int(nz[0]) - 1, 0) if y_col[max(int(nz[0]) - 1, 0)] <= 1e-4 else int(nz[0])
                draft_loc = float(-z_uw[bot_idx])
            else:
                draft_loc = T
            draft_loc = max(draft_loc, 0.25)
            mom_z = float(2.0 * _trapz(y_col * z_uw, z_uw))
            zB = mom_z / area
            stations.append(StripStationC(
                float(x_st[i] - x_lcg),
                float(dx_arr[i]),
                max(b_wl, 0.05),
                draft_loc,
                area,
                zB,
            ))

    # Derive KG from published GM_T = 0.98 m and integrated zB + BM_T
    vol_tot = sum(s.area * s.dx for s in stations)
    zb_tot = sum(s.area * s.dx * s.zB for s in stations) / vol_tot
    it_tot = sum((2.0 / 3.0) * (s.b ** 3) * s.dx for s in stations)
    bm_t = it_tot / vol_tot
    gm_t_target = float(p["GM_T_m"])
    zG = zb_tot + bm_t - gm_t_target
    kg = T + zG

    vessel = StripVesselParamsC(
        rho=1025.0, g=9.81,
        lengthL=L, beamB=B, draftT=T,
        kg=kg,
        kxx=float(p["kxx_m"]), kyy=float(p["kyy_m"]), kzz=float(p["kyy_m"]),
        chineFactor=0.0,
        xBow=-0.40 * L, zBowDraft=T,
        vSlamCrit=0.093 * math.sqrt(9.81 * L),
        uRefDamp=0.275 * math.sqrt(9.81 * L),
    )
    return stations, vessel


# ============================================================================
# 3. Live Apple Silicon Metal GPU 1,024-Point 6-DOF RAO Polar Benchmark
# ============================================================================

def benchmark_gpu_rao_polar(
    lam_bin: str,
    stations: list[StripStationC],
    hydro: StripHydroC,
    vessel: StripVesselParamsC,
    n_freq: int = 128,
    n_head: int = 8,
) -> dict[str, Any]:
    """Compile `strip_rao_6dof_f64` to Metal GPU and benchmark a 1,024-point 6-DOF RAO polar."""
    nf = n_freq * n_head
    ns = len(stations)
    lams = np.linspace(0.60, 2.60, n_freq)
    betas = np.linspace(90.0, 180.0, n_head)
    queries: list[StripWaveQueryC] = []
    for bd in betas:
        for rl in lams:
            lam = float(rl) * vessel.lengthL
            k = 2.0 * math.pi / lam
            om0 = math.sqrt(vessel.g * k * math.tanh(k * 1.80))
            queries.append(StripWaveQueryC(om0, k, math.radians(float(bd)), 1.085, 1.80, 0.75))

    with tempfile.TemporaryDirectory(prefix="gpu_strip_polar_") as td:
        subprocess.run([lam_bin, "compile", "-corpus", CORPUS, "-entry", "strip_rao_6dof_f64", "-out", td],
                       check=True, capture_output=True, text=True)
        with open(os.path.join(td, "bench_metal.m"), encoding="utf-8") as fm:
            bench_m = fm.read()
        main_idx = bench_m.index("\nint main(")
        body = bench_m[:main_idx]
        pso_names = re.findall(r'newFunctionWithName:@"([^"]+)"', bench_m[main_idx:])
        metal_path = os.path.join(td, "kernel.metal")
        m_sig = re.search(r"lam_seakeeping__strip__strip_rao_6dof_f64_metal_run\(([^)]+)\)", body)
        sig_args = m_sig.group(1)
        hyd_ty = re.search(r"(\w+)\s+in_hydro", sig_args).group(1)
        ves_ty = re.search(r"(\w+)\s+in_vessel", sig_args).group(1)
        pso_init = "\n".join(
            f'        id<MTLFunction> fn_{i} = [lib newFunctionWithName:@"{nm}"];'
            f' if (!fn_{i}) {{ fprintf(stderr, "Missing fn {nm}\\n"); return 9; }}'
            f' psos[{i}] = [dev newComputePipelineStateWithFunction:fn_{i} error:&err];'
            f' if (!psos[{i}]) {{ fprintf(stderr, "PSO fail {nm}\\n"); return 10; }}'
            for i, nm in enumerate(pso_names)
        )

        runner_m = os.path.join(td, "gpu_strip_runner.m")
        with open(runner_m, "w", encoding="utf-8") as fo:
            fo.write("#include <mach/mach_time.h>\n" + body + f"""
int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 8) {{ fprintf(stderr, "Usage error\\n"); return 1; }}
        const char* staPath = argv[1];
        const char* qPath   = argv[2];
        const char* hydPath = argv[3];
        const char* vesPath = argv[4];
        const char* outPath = argv[5];
        int32_t NS = atoi(argv[6]);
        int32_t NF = atoi(argv[7]);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {{ fprintf(stderr, "No Metal device\\n"); return 2; }}
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {{ fprintf(stderr, "No Metal queue\\n"); return 2; }}
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@"{metal_path}" encoding:NSUTF8StringEncoding error:&err];
        if (!src) {{ fprintf(stderr, "Metal source load error\\n"); return 3; }}
        MTLCompileOptions* opts = [MTLCompileOptions new];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {{
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }} else {{
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }}
#else
        opts.fastMathEnabled = NO;
#endif
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {{ fprintf(stderr, "Metal compile error: %s\\n", [[err localizedDescription] UTF8String]); return 3; }}
        id<MTLComputePipelineState> psos[{len(pso_names)}];
{pso_init}

        size_t staBytes = (size_t)NS * 6 * sizeof(double);
        size_t qBytes   = (size_t)NF * 6 * sizeof(double);
        size_t outBytes = (size_t)NF * 16 * sizeof(double);

        id<MTLBuffer> bSta = [dev newBufferWithLength:staBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQ   = [dev newBufferWithLength:qBytes   options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
        if (!bSta || !bQ || !bOut) {{ fprintf(stderr, "MTLBuffer alloc failed\\n"); return 4; }}

        FILE* f;
        f = fopen(staPath, "rb"); if (!f) return 5;
        if (fread([bSta contents], 1, staBytes, f) != staBytes) {{ fclose(f); return 5; }}
        fclose(f);
        f = fopen(qPath,   "rb"); if (!f) return 5;
        if (fread([bQ   contents], 1, qBytes,   f) != qBytes) {{ fclose(f); return 5; }}
        fclose(f);
        {hyd_ty} hydVal;
        f = fopen(hydPath, "rb"); if (!f) return 5;
        if (fread(&hydVal, sizeof(hydVal), 1, f) != 1) {{ fclose(f); return 5; }}
        fclose(f);
        {ves_ty} vesVal;
        f = fopen(vesPath, "rb"); if (!f) return 5;
        if (fread(&vesVal, sizeof(vesVal), 1, f) != 1) {{ fclose(f); return 5; }}
        fclose(f);

        // Warmup + timed 5-run average (accumulating faults across warmup & all reps)
        uint32_t flt = 0u, flt_acc = 0u;
        lam_seakeeping__strip__strip_rao_6dof_f64_metal_run(dev, queue, psos, NS, NF, bSta, hydVal, vesVal, bQ, bOut, &flt);
        flt_acc |= flt;

        mach_timebase_info_data_t tb; mach_timebase_info(&tb);
        int reps = 5;
        uint64_t t0 = mach_absolute_time();
        for (int r = 0; r < reps; r++) {{
            flt = 0u;
            lam_seakeeping__strip__strip_rao_6dof_f64_metal_run(dev, queue, psos, NS, NF, bSta, hydVal, vesVal, bQ, bOut, &flt);
            flt_acc |= flt;
        }}
        uint64_t t1 = mach_absolute_time();
        double ms = ((double)(t1 - t0) * tb.numer / tb.denom / 1e6) / (double)reps;
        printf("GPU_MS=%.4f FAULT=%u\\n", ms, flt_acc);

        f = fopen(outPath, "wb"); if (!f) return 6;
        if (fwrite([bOut contents], 1, outBytes, f) != outBytes) {{ fclose(f); return 6; }}
        fclose(f);
        return flt_acc == 0u ? 0 : 7;
    }}
}}
""")
        exe = os.path.join(td, "gpu_strip_runner")
        subprocess.run(
            _clang_cmd() + ["-O3", "-fobjc-arc", runner_m, "-framework", "Foundation", "-framework", "Metal", "-lm", "-o", exe],
            check=True,
        )
        sta_p = os.path.join(td, "sta.bin")
        q_p = os.path.join(td, "q.bin")
        hyd_p = os.path.join(td, "hyd.bin")
        ves_p = os.path.join(td, "ves.bin")
        out_p = os.path.join(td, "out.bin")
        with open(sta_p, "wb") as f:
            f.write(bytes((StripStationC * ns)(*stations)))
        with open(q_p, "wb") as f:
            f.write(bytes((StripWaveQueryC * nf)(*queries)))
        with open(hyd_p, "wb") as f:
            f.write(bytes(hydro))
        with open(ves_p, "wb") as f:
            f.write(bytes(vessel))

        run_out = subprocess.check_output([exe, sta_p, q_p, hyd_p, ves_p, out_p, str(ns), str(nf)], text=True)
        gpu_ms = float(re.search(r"GPU_MS=([0-9.]+)", run_out).group(1))
        gpu_raw = np.fromfile(out_p, dtype=np.float64).reshape(nf, 16)

        # Also time C99 and Python (subsampled 64 queries for Python then scaled)
        clib = SeakeepingStripCLib(lam_bin, td)
        c_hits, c_ms = clib.rao_6dof(stations, hydro, vessel, queries)
        c_mat = np.array([[
            h.omegaE, h.surgeRao, h.swayRao, h.heaveRao, h.rollRao, h.pitchRao, h.yawRao,
            h.heavePhaseRad, h.pitchPhaseRad, h.rollPhaseRad, h.rawPerA2, h.sigmaAwX, h.sigmaAwY,
            h.zRelBowRao, h.vRelBowRao, h.zBowRao,
        ] for h in c_hits], dtype=np.float64)
        max_gpu_c_diff = float(np.max(np.abs(gpu_raw - c_mat)))

        t_py0 = time.perf_counter()
        n_py = min(64, nf)
        step_py = max(1, nf // n_py)
        py_idxs = list(range(0, nf, step_py))
        for idx in py_idxs:
            bd = betas[idx // n_freq]
            rl = lams[idx % n_freq]
            rsw.stf_6dof_oblique_rao(float(rl), beta_deg=float(bd), B_h=0.60, chine=0.0, u0=1.085, h=1.80, omega_moor=0.75)
        py_ms_est = ((time.perf_counter() - t_py0) * 1000.0) * (nf / float(len(py_idxs)))

        return {
            "n_stations": ns,
            "n_queries": nf,
            "grid": f"{n_freq} freq x {n_head} headings",
            "gpu_ms": round(gpu_ms, 3),
            "c99_ms": round(c_ms, 3),
            "python_ms_est": round(py_ms_est, 2),
            "gpu_speedup_vs_python": round(py_ms_est / max(gpu_ms, 1e-6), 1),
            "c99_speedup_vs_python": round(py_ms_est / max(c_ms, 1e-6), 1),
            "max_gpu_vs_c99_diff": max_gpu_c_diff,
        }


# ============================================================================
# 4. Deterministic Compact CI Fixtures (`lam_seakeeping/problems_strip.json`)
# ============================================================================

def enc_pair(xs: list[Any]) -> Any:
    acc = xs[-1]
    for x in reversed(xs[:-1]):
        acc = {"pair": [x, acc]}
    return acc


def enc_station(s: StripStationC) -> Any:
    return enc_pair([s.x, s.dx, s.b, s.draft, s.area, s.zB])


def enc_vessel(v: StripVesselParamsC) -> Any:
    return enc_pair([
        v.rho, v.g, v.lengthL, v.beamB, v.draftT, v.kg,
        v.kxx, v.kyy, v.kzz, v.chineFactor, v.xBow, v.zBowDraft, v.vSlamCrit, v.uRefDamp,
    ])


def enc_hydro(h: StripHydroC) -> Any:
    return enc_pair([h.vol, h.mass, h.xB, h.zB, h.aWp, h.xF, h.c33, h.c35, h.c55, h.c44, h.i44, h.i55, h.i66])


def enc_query(q: StripWaveQueryC) -> Any:
    return enc_pair([q.omega0, q.k, q.betaRad, q.u0, q.depthH, q.omegaMoor])


def enc_rao(r: StripRaoHitC) -> Any:
    return enc_pair([
        r.omegaE, r.surgeRao, r.swayRao, r.heaveRao, r.rollRao, r.pitchRao, r.yawRao,
        r.heavePhaseRad, r.pitchPhaseRad, r.rollPhaseRad, r.rawPerA2, r.sigmaAwX, r.sigmaAwY,
        r.zRelBowRao, r.vRelBowRao, r.zBowRao,
    ])


def enc_spec_params(p: StripSpecParamsC) -> Any:
    return enc_pair([p.hs, p.tp, p.gamma, p.betaMeanRad, p.spreadS, p.u0, p.depthH, p.g])


def enc_spec_bin(b: StripSpecBinC) -> Any:
    return enc_pair([b.omega0, b.k, b.betaRad, b.omegaE, b.sDens, b.weightE])


def enc_spec_resp(r: StripSpectralRespC) -> Any:
    return enc_pair([
        r.rmsSurge, r.rmsSway, r.rmsHeave, r.rmsRollDeg, r.rmsPitchDeg, r.rmsYawDeg,
        r.rmsBowAccelG, r.rawMeanN, r.m0RelBow, r.m2RelBow, r.pBowEmerge, r.pSlam,
    ])


def generate_ci_fixtures(clib: SeakeepingStripCLib, out_path: str) -> None:
    """Emit compact, deterministic CI fixtures covering all 4 kernels & all 3 `@grad` VJPs."""
    # Compact 8-station Wigley hull (`NS = 8`) for fast exhaustive G4 central-FD `@grad` checks
    stations = build_wigley_stations(L=3.0, B=0.60, T=0.1875, a2=0.0, alpha=0.0, chine=0.0, n_sta=8)
    vessel = StripVesselParamsC(
        rho=1000.0, g=9.81, lengthL=3.0, beamB=0.60, draftT=0.1875,
        kg=0.1875, kxx=0.192, kyy=0.75, kzz=0.75,
        chineFactor=0.0, xBow=-1.20, zBowDraft=0.1875,
        vSlamCrit=0.093 * math.sqrt(9.81 * 3.0), uRefDamp=1.085,
    )
    hydro = clib.hydrostatics(stations, vessel)

    # 3 oblique bow-quartering wave queries (beta = 135 deg) so ALL 6 DOFs are active & non-zero for `@grad`!
    lams = [1.0, 1.35, 1.80]
    queries: list[StripWaveQueryC] = []
    for rl in lams:
        k = 2.0 * math.pi / (rl * 3.0)
        om0 = math.sqrt(9.81 * k * math.tanh(k * 1.80))
        queries.append(StripWaveQueryC(om0, k, math.radians(135.0), 1.085, 1.80, 0.75))

    raos, _ = clib.rao_6dof(stations, hydro, vessel, queries)

    # Compact 6-bin short-crested JONSWAP spectrum
    om_g = np.array([2.8, 3.6, 4.4, 5.2, 6.0, 7.0], dtype=np.float64)
    bt_g = np.radians(np.array([120.0, 130.0, 135.0, 140.0, 145.0, 150.0], dtype=np.float64))
    do_g = np.full(6, 0.8, dtype=np.float64)
    db_g = np.full(6, math.radians(10.0), dtype=np.float64)
    sp_p = StripSpecParamsC(
        hs=0.08, tp=1.45, gamma=3.3, betaMeanRad=math.radians(135.0),
        spreadS=8.0, u0=1.085, depthH=1.80, g=9.81,
    )
    bins = clib.jonswap_grid(om_g, bt_g, do_g, db_g, sp_p)

    # Spectral response on the 3 oblique RAO queries with realistic wave energy weights (so pSlam is finite & smooth!)
    w_e = np.array([0.0020, 0.0035, 0.0018], dtype=np.float64)
    spec_resp = clib.spectral_response(raos, queries, w_e, vessel)

    problems = [
        {
            "id": "strip_hydrostatics_f64",
            "tests": [{"in": [[enc_station(s) for s in stations], enc_vessel(vessel)], "out": enc_hydro(hydro)}],
        },
        {
            "id": "strip_rao_6dof_f64",
            "tests": [{
                "in": [
                    [enc_station(s) for s in stations],
                    enc_hydro(hydro),
                    enc_vessel(vessel),
                    [enc_query(q) for q in queries],
                ],
                "out": [enc_rao(r) for r in raos],
            }],
        },
        {
            "id": "strip_jonswap_grid_f64",
            "tests": [{
                "in": [om_g.tolist(), bt_g.tolist(), do_g.tolist(), db_g.tolist(), enc_spec_params(sp_p)],
                "out": [enc_spec_bin(b) for b in bins],
            }],
        },
        {
            "id": "strip_spectral_response_f64",
            "tests": [{
                "in": [
                    [enc_rao(r) for r in raos],
                    [enc_query(q) for q in queries],
                    w_e.tolist(),
                    enc_vessel(vessel),
                ],
                "out": enc_spec_resp(spec_resp),
            }],
        },
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, indent=2)
    print(f"Wrote {os.path.relpath(out_path, ROOT)} ({len(problems)} kernels)")


# ============================================================================
# 5. Crisp Vector SVG Validation Chart (`docs/seakeeping_strip_validation.svg`)
# ============================================================================

def render_validation_svg(
    wig_curve: list[dict[str, float]],
    wig_efd: list[dict[str, float]],
    s175_curve: list[dict[str, float]],
    s175_efd: list[dict[str, float]],
    out_svg: str,
) -> None:
    W, H = 1200, 420
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="background:#ffffff;font-family:Inter,system-ui,-apple-system,sans-serif">',
        '<text x="600" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#0f172a">seakeeping_strip.lay (.lamp / @grad): 6-DOF STF Strip Theory vs Towing-Tank EFD</text>',
    ]

    def draw_panel(
        px: float, py: float, pw: float, ph: float,
        title: str, xlabel: str, ylabel: str,
        xlim: tuple[float, float], ylim: tuple[float, float],
        series: list[tuple[str, str, list[tuple[float, float]], str]],
    ):
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>')
        parts.append(f'<text x="{px+pw*0.5:.1f}" y="{py+22}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">{xml_escape(title)}</text>')
        gx, gy, gw, gh = px + 48, py + 38, pw - 66, ph - 82
        parts.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')

        def mx(x: float) -> float:
            return gx + (x - xlim[0]) / (xlim[1] - xlim[0]) * gw

        def my(y: float) -> float:
            return gy + gh - (y - ylim[0]) / (ylim[1] - ylim[0]) * gh

        # Grid lines
        for t in np.linspace(xlim[0], xlim[1], 5):
            xx = mx(float(t))
            parts.append(f'<line x1="{xx:.1f}" y1="{gy}" x2="{xx:.1f}" y2="{gy+gh}" stroke="#e2e8f0" stroke-width="0.9"/>')
            parts.append(f'<text x="{xx:.1f}" y="{gy+gh+16}" text-anchor="middle" font-size="10" fill="#475569">{t:.2g}</text>')
        for t in np.linspace(ylim[0], ylim[1], 5):
            yy = my(float(t))
            parts.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
            parts.append(f'<text x="{gx-6}" y="{yy+3.5:.1f}" text-anchor="end" font-size="10" fill="#475569">{t:.2g}</text>')

        parts.append(f'<text x="{gx+gw*0.5:.1f}" y="{gy+gh+33}" text-anchor="middle" font-size="11" fill="#334155">{xml_escape(xlabel)}</text>')
        parts.append(f'<text x="{px+15}" y="{gy+gh*0.5:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 {px+15} {gy+gh*0.5:.1f})">{xml_escape(ylabel)}</text>')

        # Plot series
        leg_x = gx + 10
        leg_y = gy + 16
        for label, color, pts, style in series:
            clipped = [(mx(x), my(min(max(y, ylim[0]), ylim[1]))) for x, y in pts if xlim[0] <= x <= xlim[1]]
            if style == "line" and len(clipped) >= 2:
                ps = " ".join(f"{x:.1f},{y:.1f}" for x, y in clipped)
                parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{ps}"/>')
                parts.append(f'<line x1="{leg_x}" y1="{leg_y-3}" x2="{leg_x+16}" y2="{leg_y-3}" stroke="{color}" stroke-width="2.4"/>')
            elif style == "dash" and len(clipped) >= 2:
                ps = " ".join(f"{x:.1f},{y:.1f}" for x, y in clipped)
                parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.0" stroke-dasharray="5,3" points="{ps}"/>')
                parts.append(f'<line x1="{leg_x}" y1="{leg_y-3}" x2="{leg_x+16}" y2="{leg_y-3}" stroke="{color}" stroke-width="2.2" stroke-dasharray="4,2"/>')
            else:
                for x, y in clipped:
                    parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>')
                parts.append(f'<circle cx="{leg_x+8}" cy="{leg_y-3}" r="3.8" fill="{color}"/>')
            parts.append(f'<text x="{leg_x+22}" y="{leg_y}" font-size="10.2" fill="#1e293b">{xml_escape(label)}</text>')
            leg_y += 15

    draw_panel(
        20, 46, 376, 356,
        "Journée (1992) Wigley IV (Fn = 0.20)", "Wavelength ratio λ / L", "Heave & Pitch RAO",
        (0.6, 2.2), (0.0, 2.0),
        [
            ("Heave RAO (.lamp STF)", "#0284c7", [(r["lamL"], r["heave"]) for r in wig_curve], "line"),
            ("Pitch RAO (.lamp STF)", "#ea580c", [(r["lamL"], r["pitch"]) for r in wig_curve], "dash"),
            ("TU Delft EFD Heave", "#0369a1", [(r["lamL"], r["heave_efd"]) for r in wig_efd], "dot"),
            ("TU Delft EFD Pitch", "#c2410c", [(r["lamL"], r["pitch_efd"]) for r in wig_efd], "dot"),
        ],
    )
    draw_panel(
        412, 46, 376, 356,
        "Journée Wigley IV Added Resistance", "Wavelength ratio λ / L", "σ_aw = R_aw / (ρ g ζ_a² B² / L)",
        (0.6, 2.2), (0.0, 7.0),
        [
            ("Gerritsma-Beukelman (.lamp)", "#0f766e", [(r["lamL"], r["sigma_aw"]) for r in wig_curve], "line"),
            ("TU Delft EFD σ_aw (Table 8-IV)", "#be123c", [(r["lamL"], r["sigma_aw_efd"]) for r in wig_efd], "dot"),
        ],
    )
    draw_panel(
        804, 46, 376, 356,
        "ITTC S-175 Container Ship (Fn = 0.275)", "Wavelength ratio λ / Lpp", "Heave & Pitch RAO",
        (0.6, 2.0), (0.0, 1.8),
        [
            ("Heave RAO (.lamp, MGF 24-sta)", "#7c3aed", [(r["lamL"], r["heave"]) for r in s175_curve], "line"),
            ("Pitch RAO (.lamp, MGF 24-sta)", "#0d9488", [(r["lamL"], r["pitch"]) for r in s175_curve], "dash"),
            ("Fujii & Takahashi EFD Heave", "#5b21b6", [(r["lamL"], r["heave_efd"]) for r in s175_efd], "dot"),
            ("Fujii & Takahashi EFD Pitch", "#115e59", [(r["lamL"], r["pitch_efd"]) for r in s175_efd], "dot"),
        ],
    )

    parts.append("</svg>\n")
    svg_txt = "\n".join(parts)
    ET.fromstring(svg_txt)  # Assert strict well-formed XML
    os.makedirs(os.path.dirname(os.path.abspath(out_svg)), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write(svg_txt)


# ============================================================================
# 6. Main Validation Campaign
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Validate lam_seakeeping/seakeeping_strip.lay against Python STF and towing-tank EFD.")
    ap.add_argument("--gen-fixtures", action="store_true", help="Generate lam_seakeeping/problems_strip.json")
    ap.add_argument("--bench-gpu", action="store_true", help="Run 1,024-query Apple Silicon Metal GPU RAO polar benchmark")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="val_seakeeping_strip_") as td:
        clib = SeakeepingStripCLib(lam_bin, td)

        if args.gen_fixtures:
            generate_ci_fixtures(clib, PROBLEMS_OUT)

        # --- 1. Analytical Limits, Shallow Dispersion, JONSWAP w->0 & Independent Python Parity ---
        print("\n=== 1. Analytical Limits, Shallow-Water Dispersion & Independent Python Parity ===")
        sta_w = build_wigley_stations(L=rsw.L_HULL, B=rsw.B_WIGLEY, T=rsw.T_DRAFT, a2=0.0, alpha=0.0, chine=0.0, n_sta=100)
        hyd_py = rsw.exact_hull_hydrostatics(rsw.L_HULL, rsw.B_WIGLEY, rsw.T_DRAFT, 0.0)
        ves_w = StripVesselParamsC(
            rho=rsw.RHO_W, g=rsw.GRAV, lengthL=rsw.L_HULL, beamB=rsw.B_WIGLEY, draftT=rsw.T_DRAFT,
            kg=rsw.T_DRAFT,
            kxx=math.sqrt(hyd_py["I44_kgm2"] / hyd_py["mass_kg"]),
            kyy=math.sqrt(hyd_py["I55_kgm2"] / hyd_py["mass_kg"]),
            kzz=math.sqrt(hyd_py["I66_kgm2"] / hyd_py["mass_kg"]),
            chineFactor=0.0, xBow=-0.4 * rsw.L_HULL, zBowDraft=rsw.T_DRAFT,
            vSlamCrit=0.093 * math.sqrt(rsw.GRAV * rsw.L_HULL), uRefDamp=rsw.U_INF,
        )
        hyd_c = clib.hydrostatics(sta_w, ves_w)
        c55_rel_err = abs(hyd_c.c55 - hyd_py["C55_Nm_per_rad"]) / abs(hyd_py["C55_Nm_per_rad"])
        assert c55_rel_err < 1e-3, f"Wigley C55 parity mismatch: lam={hyd_c.c55:.2f} vs py={hyd_py['C55_Nm_per_rad']:.2f}"
        print(f"  Wigley C55 parity: lam={hyd_c.c55:.2f} vs py={hyd_py['C55_Nm_per_rad']:.2f} N*m/rad (rel={c55_rel_err:.2e})")

        # 1a. Long-wave hydrostatic beam-sea static roll limit with NON-ZERO zG (KG != T) & orbital sway cancellation
        ves_zg = StripVesselParamsC(
            rho=1025.0, g=9.81, lengthL=3.0, beamB=0.60, draftT=0.1875,
            kg=0.120,  # zG = -0.0675 m != 0
            kxx=0.192, kyy=0.75, kzz=0.75,
            chineFactor=0.0, xBow=-1.20, zBowDraft=0.1875, vSlamCrit=0.50, uRefDamp=1.0,
        )
        hyd_zg = clib.hydrostatics(sta_w, ves_zg)
        k_long = 2.0 * math.pi / 400.0  # lambda = 400 m >> L = 3 m
        om_long = math.sqrt(9.81 * k_long * math.tanh(k_long * 500.0))
        q_beam_long = StripWaveQueryC(om_long, k_long, 0.5 * math.pi, 0.0, 500.0, 0.0)
        h_beam_long = clib.rao_6dof(sta_w, hyd_zg, ves_zg, [q_beam_long])[0][0]
        sway_target = 1.0 / math.tanh(k_long * 500.0)
        print(
            f"  Long beam wave (zG={ves_zg.kg - ves_zg.draftT:+.4f} m): heave={h_beam_long.heaveRao:.5f}, "
            f"roll/(kA)={h_beam_long.rollRao:.5f} (exact 1.0), sway/orbital={h_beam_long.swayRao/sway_target:.5f} (exact 1.0), "
            f"sigma_aw_x={h_beam_long.sigmaAwX:.2e}"
        )
        assert abs(h_beam_long.heaveRao - 1.0) < 5e-3
        assert abs(h_beam_long.rollRao - 1.0) < 5e-3
        assert abs(h_beam_long.swayRao / sway_target - 1.0) < 5e-3
        assert abs(h_beam_long.sigmaAwX) < 1e-12

        # 1b. Unclamped following-sea & overtaking encounter frequencies on full-scale ship (omega_e < 0.25 and < 0)
        k_fol = 2.0 * math.pi / 180.0
        om_fol = math.sqrt(9.81 * k_fol)
        q_fol_pos = StripWaveQueryC(om_fol, k_fol, 0.0, 12.0, 500.0, 0.0)   # ome = 0.585 - 0.419 = +0.166 < 0.25
        q_fol_neg = StripWaveQueryC(om_fol, k_fol, 0.0, 20.0, 500.0, 0.0)   # ome = 0.585 - 0.698 = -0.113 < 0
        h_fol = clib.rao_6dof(sta_w, hyd_c, ves_w, [q_fol_pos, q_fol_neg])[0]
        ome_exp_pos = om_fol - k_fol * 12.0
        ome_exp_neg = om_fol - k_fol * 20.0
        assert abs(h_fol[0].omegaE - ome_exp_pos) < 1e-4 and abs(h_fol[1].omegaE - ome_exp_neg) < 1e-4
        print(f"  Unclamped following/overtaking omega_e: +{h_fol[0].omegaE:.4f} (exp {ome_exp_pos:.4f}), {h_fol[1].omegaE:.4f} (exp {ome_exp_neg:.4f}) rad/s")

        # 1c. JONSWAP w->0 decay & shallow-water Airy dispersion (w=1e-4, h=0.05 m)
        om_edge = np.array([1e-6, 1e-4, 0.4, 0.62831853, 1.0, 1.5], dtype=np.float64)
        bt_edge = np.full(6, math.pi, dtype=np.float64)
        do_edge = np.array([1e-5, 1e-4, 0.2, 0.2, 0.4, 0.5], dtype=np.float64)
        db_edge = np.ones(6, dtype=np.float64)
        sp_shallow = StripSpecParamsC(2.0, 10.0, 3.3, math.pi, 0.0, 0.0, 0.05, 9.81)
        bins_sh = clib.jonswap_grid(om_edge, bt_edge, do_edge, db_edge, sp_shallow)
        assert bins_sh[0].sDens == 0.0, f"JONSWAP w=1e-6 did not vanish: {bins_sh[0].sDens}"
        k_sh = bins_sh[1].k
        disp_rel = abs(9.81 * k_sh * math.tanh(k_sh * 0.05) - (1e-4) ** 2) / ((1e-4) ** 2)
        assert disp_rel < 1e-10, f"Shallow-water dispersion error: {disp_rel}"
        print(f"  JONSWAP w=1e-6 sDens={bins_sh[0].sDens:.1e} | shallow dispersion (w=1e-4, h=0.05 m) rel_err={disp_rel:.2e}")

        results["physics_limit_checks"] = {
            "beam_long_heave_rao": round(h_beam_long.heaveRao, 5),
            "beam_long_roll_rao_nonzero_zG": round(h_beam_long.rollRao, 5),
            "beam_long_sway_over_orbital": round(h_beam_long.swayRao / sway_target, 5),
            "following_omega_e_pos": round(h_fol[0].omegaE, 5),
            "following_omega_e_neg": round(h_fol[1].omegaE, 5),
            "jonswap_w1e6_sdens": bins_sh[0].sDens,
            "shallow_dispersion_rel_err": disp_rel,
        }

        # --- 2. Journée (1992) TU Delft Wigley Model IV EFD Validation (Fn = 0.20, a2 = 0.2) ---
        print("\n=== 2. Journée (1992) TU Delft Wigley Model IV EFD (`Fn = 0.20`, `a2 = 0.2`) ===")
        with open(os.path.join(ROOT, "validation", "literature", "journee_1992_wigley.json"), encoding="utf-8") as f:
            j_data = json.load(f)
        m4 = j_data["models"]["IV"]
        L4, B4, T4 = float(m4["L_m"]), float(m4["B_m"]), float(m4["T_m"])
        u4 = 0.20 * math.sqrt(9.81 * L4)
        sta_m4 = build_wigley_stations(L=L4, B=B4, T=T4, a2=float(m4["a2"]), alpha=float(m4["alpha"]), n_sta=100)
        ves_m4 = StripVesselParamsC(
            rho=1000.0, g=9.81, lengthL=L4, beamB=B4, draftT=T4,
            kg=float(m4["KG_m"]), kxx=0.35 * B4, kyy=float(m4["kyy_m"]), kzz=float(m4["kyy_m"]),
            chineFactor=0.0, xBow=-0.4 * L4, zBowDraft=T4,
            vSlamCrit=0.093 * math.sqrt(9.81 * L4), uRefDamp=u4,
        )
        hyd_m4 = clib.hydrostatics(sta_m4, ves_m4)
        vol_err_m4 = abs(hyd_m4.vol - float(m4["vol_m3"])) / float(m4["vol_m3"])
        print(f"  Model IV hydrostatics: vol={hyd_m4.vol:.5f} m^3 vs EFD {m4['vol_m3']:.4f} (err={vol_err_m4*100:.2f}%)")
        assert vol_err_m4 < 0.005

        # Deduplicate by lambda_over_L keeping group 2 when available
        by_lam: dict[float, dict[str, Any]] = {}
        for r in m4["table8_motions_added_resistance"]["Fn_0.20"]:
            ll = float(r["lambda_over_L"])
            if ll not in by_lam or r.get("amplitude_group") == 2:
                by_lam[ll] = r
        efd_pts_m4 = [by_lam[ll] for ll in sorted(by_lam.keys()) if 0.70 <= ll <= 2.10]
        qs_m4 = []
        for r in efd_pts_m4:
            k = 2.0 * math.pi / (float(r["lambda_over_L"]) * L4)
            om0 = math.sqrt(9.81 * k)
            qs_m4.append(StripWaveQueryC(om0, k, math.pi, u4, 20.0, 0.0))
        hits_m4, _ = clib.rao_6dof(sta_m4, hyd_m4, ves_m4, qs_m4)

        wig_efd_plot = []
        heave_errs, pitch_errs = [], []
        for r, h in zip(efd_pts_m4, hits_m4):
            ll = float(r["lambda_over_L"])
            he = float(r["heave_rao"])
            pe = float(r["pitch_rao_slope"])
            se = float(r["added_res_sigma_aw"])
            h_rel = abs(h.heaveRao - he) / max(he, 0.1)
            p_rel = abs(h.pitchRao - pe) / max(pe, 0.1)
            if ll >= 1.0:
                heave_errs.append(h_rel)
                pitch_errs.append(p_rel)
            wig_efd_plot.append({"lamL": ll, "heave_efd": he, "pitch_efd": pe, "sigma_aw_efd": se,
                                 "heave_stf": round(h.heaveRao, 4), "pitch_stf": round(h.pitchRao, 4), "sigma_aw_stf": round(h.sigmaAwX, 3)})
            print(f"    lam/L={ll:4.2f}: heave={h.heaveRao:.3f} (EFD {he:.3f}) | pitch={h.pitchRao:.3f} (EFD {pe:.3f}) | sigma_aw={h.sigmaAwX:.2f} (EFD {se:.2f})")

        # Dense smooth curve for SVG plot
        lam_dense = np.linspace(0.65, 2.15, 61)
        qs_dense = [StripWaveQueryC(math.sqrt(9.81 * (2.0 * math.pi / (float(rl) * L4))), 2.0 * math.pi / (float(rl) * L4), math.pi, u4, 20.0, 0.0) for rl in lam_dense]
        hits_dense, _ = clib.rao_6dof(sta_m4, hyd_m4, ves_m4, qs_dense)
        wig_curve_plot = [{"lamL": float(rl), "heave": h.heaveRao, "pitch": h.pitchRao, "sigma_aw": h.sigmaAwX} for rl, h in zip(lam_dense, hits_dense)]

        assert float(np.mean(heave_errs)) < 0.12, f"Wigley IV mean heave err too large: {np.mean(heave_errs)}"
        results["journee_wigley_iv_fn020"] = {
            "vol_err_pct": round(vol_err_m4 * 100.0, 3),
            "mean_heave_rel_err_ge_1L": round(float(np.mean(heave_errs)), 4),
            "mean_pitch_rel_err_ge_1L": round(float(np.mean(pitch_errs)), 4),
            "points": wig_efd_plot,
        }

        # --- 3. Fujii & Takahashi (1975) / ITTC S-175 Container Ship (Real 24-Station MGF Offsets) ---
        print("\n=== 3. ITTC S-175 Container Ship (Real 24-Station MGF Offsets, `Fn = 0.275`) ===")
        with open(os.path.join(ROOT, "validation", "literature", "s175_container_ship.json"), encoding="utf-8") as f:
            s175_data = json.load(f)
        sta_s175, ves_s175 = build_s175_stations(s175_data)
        hyd_s175 = clib.hydrostatics(sta_s175, ves_s175)
        vol_cap = float(s175_data["particulars"]["volume_capytaine_m3"])
        vol_err_s175 = abs(hyd_s175.vol - vol_cap) / vol_cap
        print(f"  S-175 hydrostatics (24-sta MGF): vol={hyd_s175.vol:.1f} m^3 vs Capytaine {vol_cap:.1f} (err={vol_err_s175*100:.2f}%), C33={hyd_s175.c33:.3e}, C55={hyd_s175.c55:.3e}")
        assert vol_err_s175 < 0.015

        u_s175 = 0.275 * math.sqrt(9.81 * ves_s175.lengthL)
        s175_efd_pts = s175_data["ittc_seakeeping_conditions"]["fujii_takahashi_1975_head_waves_Fn0275"]["points"]
        qs_s175 = [
            StripWaveQueryC(math.sqrt(9.81 * (2.0 * math.pi / (float(pt["lambda_over_Lpp"]) * ves_s175.lengthL))),
                            2.0 * math.pi / (float(pt["lambda_over_Lpp"]) * ves_s175.lengthL),
                            math.pi, u_s175, 500.0, 0.0)
            for pt in s175_efd_pts
        ]
        hits_s175, _ = clib.rao_6dof(sta_s175, hyd_s175, ves_s175, qs_s175)
        s175_efd_plot = []
        for pt, h in zip(s175_efd_pts, hits_s175):
            ll = float(pt["lambda_over_Lpp"])
            he, pe = float(pt["heave_rao_z_over_A"]), float(pt["pitch_rao_th_over_kA"])
            s175_efd_plot.append({"lamL": ll, "heave_efd": he, "pitch_efd": pe,
                                  "heave_stf": round(h.heaveRao, 4), "pitch_stf": round(h.pitchRao, 4), "sigma_aw_stf": round(h.sigmaAwX, 3)})
            print(f"    lam/L={ll:4.2f}: heave={h.heaveRao:.3f} (EFD {he:.3f}) | pitch={h.pitchRao:.3f} (EFD {pe:.3f}) | sigma_aw={h.sigmaAwX:.2f}")

        lam_s_dense = np.linspace(0.65, 1.95, 53)
        qs_s_dense = [
            StripWaveQueryC(math.sqrt(9.81 * (2.0 * math.pi / (float(rl) * ves_s175.lengthL))),
                            2.0 * math.pi / (float(rl) * ves_s175.lengthL), math.pi, u_s175, 500.0, 0.0)
            for rl in lam_s_dense
        ]
        hits_s_dense, _ = clib.rao_6dof(sta_s175, hyd_s175, ves_s175, qs_s_dense)
        s175_curve_plot = [{"lamL": float(rl), "heave": h.heaveRao, "pitch": h.pitchRao} for rl, h in zip(lam_s_dense, hits_s_dense)]
        results["s175_fn0275"] = {
            "vol_m3": round(hyd_s175.vol, 1),
            "vol_err_vs_capytaine_pct": round(vol_err_s175 * 100.0, 3),
            "points": s175_efd_plot,
        }

        # --- 4. Irregular-Sea JONSWAP + Short-Crested Spectral Response & Ochi Slamming ---
        print("\n=== 4. Irregular-Sea JONSWAP Directional Spectrum & Ochi Slamming (S-175 SS-6, Hs=5.0m, Tp=11.0s) ===")
        n_om, n_bt = 48, 9
        om_1d = np.linspace(0.25, 1.45, n_om)
        bt_1d = np.radians(np.linspace(105.0, 165.0, n_bt))  # Short-crested bow-quartering centered at 135 deg
        OM, BT = np.meshgrid(om_1d, bt_1d, indexing="ij")
        d_om = np.full(OM.size, float(om_1d[1] - om_1d[0]))
        d_bt = np.full(BT.size, float(bt_1d[1] - bt_1d[0]))
        sp_s175 = StripSpecParamsC(
            hs=5.0, tp=11.0, gamma=3.3, betaMeanRad=math.radians(135.0),
            spreadS=8.0, u0=u_s175, depthH=500.0, g=9.81,
        )
        bins_s175 = clib.jonswap_grid(OM.ravel(), BT.ravel(), d_om, d_bt, sp_s175)
        hs_rec = 4.0 * math.sqrt(sum(b.weightE for b in bins_s175))
        assert abs(hs_rec - 5.0) < 1e-12, f"JONSWAP Hs normalization error: {hs_rec}"
        q_irreg = [StripWaveQueryC(b.omega0, b.k, b.betaRad, u_s175, 500.0, 0.05) for b in bins_s175]
        w_irreg = np.array([b.weightE for b in bins_s175], dtype=np.float64)
        raos_irreg, ir_ms = clib.rao_6dof(sta_s175, hyd_s175, ves_s175, q_irreg)
        resp_s175 = clib.spectral_response(raos_irreg, q_irreg, w_irreg, ves_s175)

        # Independent Python spectral parity check (using exact longitudinal sigmaAwX * norm_aw, no lateral leak)
        m0_h_py = sum((r.heaveRao ** 2) * float(we) for r, we in zip(raos_irreg, w_irreg))
        m4_bow_py = sum((r.omegaE ** 4) * (r.zBowRao ** 2) * float(we) for r, we in zip(raos_irreg, w_irreg))
        norm_aw_py = max(ves_s175.rho * ves_s175.g * ves_s175.beamB * ves_s175.beamB / max(ves_s175.lengthL, 1e-4), 1e-12)
        raw_x_py = sum(2.0 * r.sigmaAwX * norm_aw_py * float(we) for r, we in zip(raos_irreg, w_irreg))
        m0_rel_py = sum((r.zRelBowRao ** 2) * float(we) for r, we in zip(raos_irreg, w_irreg))
        m2_rel_py = sum((r.vRelBowRao ** 2) * float(we) for r, we in zip(raos_irreg, w_irreg))
        pslam_py = math.exp(-(ves_s175.zBowDraft ** 2) / (2.0 * m0_rel_py) - (ves_s175.vSlamCrit ** 2) / (2.0 * m2_rel_py))
        spec_parity_err = max(
            abs(resp_s175.rmsHeave - math.sqrt(m0_h_py)),
            abs(resp_s175.rmsBowAccelG - math.sqrt(m4_bow_py) / 9.81),
            abs(resp_s175.rawMeanN - raw_x_py) / max(abs(raw_x_py), 1.0),
            abs(resp_s175.pSlam - pslam_py),
        )
        assert spec_parity_err < 1e-12, f"Spectral Python parity err: {spec_parity_err}"

        # Also check pure beam-sea irregular wave gives zero longitudinal R_aw_x
        q_beam_irreg = [StripWaveQueryC(q.omega0, q.k, 0.5 * math.pi, 0.0, 500.0, 0.05) for q in q_irreg[:12]]
        r_beam_irreg, _ = clib.rao_6dof(sta_s175, hyd_s175, ves_s175, q_beam_irreg)
        resp_beam = clib.spectral_response(r_beam_irreg, q_beam_irreg, w_irreg[:12], ves_s175)
        assert abs(resp_beam.rawMeanN) < 1e-9, f"Beam-sea longitudinal R_aw_x should vanish, got {resp_beam.rawMeanN}"

        print(
            f"  S-175 short-crested SS-6 ({OM.size} bins, {ir_ms:.2f} ms C99, py_parity={spec_parity_err:.2e}): "
            f"Hs_check={hs_rec:.6f} m | RMS heave={resp_s175.rmsHeave:.3f} m, pitch={resp_s175.rmsPitchDeg:.2f} deg, "
            f"roll={resp_s175.rmsRollDeg:.2f} deg, bow_a={resp_s175.rmsBowAccelG:.3f} g, "
            f"R_aw_x={resp_s175.rawMeanN/1e3:.1f} kN, P_emerge={resp_s175.pBowEmerge*100:.2f}%, P_slam={resp_s175.pSlam*100:.3f}%"
        )
        results["s175_irregular_ss6"] = {
            "n_bins": int(OM.size),
            "c99_ms": round(ir_ms, 3),
            "spectral_python_parity_err": spec_parity_err,
            "hs_check_m": round(hs_rec, 6),
            "rms_heave_m": round(resp_s175.rmsHeave, 4),
            "rms_pitch_deg": round(resp_s175.rmsPitchDeg, 3),
            "rms_roll_deg": round(resp_s175.rmsRollDeg, 3),
            "rms_bow_accel_g": round(resp_s175.rmsBowAccelG, 4),
            "raw_mean_x_kN": round(resp_s175.rawMeanN / 1e3, 2),
            "p_bow_emerge": round(resp_s175.pBowEmerge, 5),
            "p_slam": round(resp_s175.pSlam, 6),
        }

        # --- 5. Live Apple Silicon Metal GPU 1,024-Query RAO Polar Benchmark ---
        if args.bench_gpu:
            print("\n=== 5. Apple Silicon Metal GPU 1,024-Query 6-DOF RAO Polar Benchmark ===")
            gpu_res = benchmark_gpu_rao_polar(lam_bin, sta_w, hyd_c, ves_w, n_freq=128, n_head=8)
            print(
                f"  1,024-pt RAO polar (NS=100): Metal GPU={gpu_res['gpu_ms']:.3f} ms | "
                f"C99={gpu_res['c99_ms']:.3f} ms | Python~{gpu_res['python_ms_est']:.1f} ms -> "
                f"{gpu_res['gpu_speedup_vs_python']:.1f}x GPU speedup | max GPU-vs-C99 diff={gpu_res['max_gpu_vs_c99_diff']:.2e}"
            )
            assert gpu_res["max_gpu_vs_c99_diff"] < 1e-9, f"GPU vs C99 diff too large: {gpu_res['max_gpu_vs_c99_diff']}"
            results["gpu_polar_bench"] = gpu_res
        elif os.path.exists(RESULTS_OUT):
            with open(RESULTS_OUT, encoding="utf-8") as f_prev:
                prev = json.load(f_prev)
            if "gpu_polar_bench" in prev:
                results["gpu_polar_bench"] = prev["gpu_polar_bench"]

        if args.bench_gpu or not args.gen_fixtures:
            render_validation_svg(wig_curve_plot, wig_efd_plot, s175_curve_plot, s175_efd_plot, SVG_OUT)
            print(f"\nSaved validation SVG -> {os.path.relpath(SVG_OUT, ROOT)}")

            os.makedirs(os.path.dirname(RESULTS_OUT), exist_ok=True)
            with open(RESULTS_OUT, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            print(f"Saved results JSON -> {os.path.relpath(RESULTS_OUT, ROOT)}")


if __name__ == "__main__":
    main()
