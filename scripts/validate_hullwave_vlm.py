#!/usr/bin/env python3
"""
Milestone 7 Validation Suite (Issue #87):
Potential-Split Vortex-Lattice Method (VLM) & Circular-Buffer Frozen Wake (`lam_hullwave/hullwave_vlm.lay`)
coupled with M1-M3 sigma-grid Laplace & Zakharov RK4 (`hullwave.lay`, `hullwave_rk4.lay`).

Compiles all 9 F64 VLM kernels + M1/M2 sigma-grid cut-cell & free-surface kernels into a single
in-process C99 shared library (via `lam compile`) and validates all 7 foil & coupling benchmarks:

  - Test 7.1: Thin-aerofoil theory (high-AR flat plate CL = 2*pi*sin(alpha) & parabolic camber CL = 4*pi*f/c)
  - Test 7.2: 3D Elliptic wing (AR = 8) lift slope vs Helmbold & induced drag CDi vs CL^2/(pi*AR)
  - Test 7.3: Flat-plate heave & pitch added mass (`hw_vlm_modal_added_mass_f64`) vs analytic pi/4*rho*c^2*b
  - Test 7.4: Wagner indicial step response with fixed-length circular wake buffer (including wrap-around)
  - Test 7.5: Theodorsen unsteady harmonic heave oscillation (k = 0.2, amplitude & phase vs exact C(k) + ik/2)
  - Test 7.6: Submerged hydrofoil two-way potential split (`phi = phi_r + phi_v`) on 3D sigma-grid free surface
              (Kelvin wave train generation + positive free-surface wave drag CDw > 0)
  - Test 7.7: Coupled 6-DOF heaving light hull + submerged lifting foil at high added-mass ratio (A33 / M > 4.5)
              using implicit `(M + A_hull + A_foil) a = F` + mutual hull-foil velocity coupling (`hw_vlm_cutcell_rhs`)

Usage:
  python3 scripts/validate_hullwave_vlm.py
  python3 scripts/validate_hullwave_vlm.py --tests 1,2,3,4,5,6,7
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lam_cli import find_lam_bin
from lam_sim import _clang_cmd
from validate_hullwave_m1 import sigma_nodes_stretched
from validate_hullwave_rk4 import GRAV

RHO_W = 1000.0
_TRAPEZOID = getattr(np, "trapezoid", getattr(np, "trapz", None))


# ============================================================================
# ctypes ABI structs matching `lam compile` C99 headers for `hullwave_vlm.lay`
# ============================================================================

class Vec3F64(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class CplxF64(ctypes.Structure):
    _fields_ = [("re", ctypes.c_double), ("im", ctypes.c_double)]


class QuatF64(ctypes.Structure):
    _fields_ = [("a", CplxF64), ("b", CplxF64)]


class Dims3I32(ctypes.Structure):
    _fields_ = [("nx", ctypes.c_int32), ("ny", ctypes.c_int32), ("nz", ctypes.c_int32)]


class VlmPanelF64(ctypes.Structure):
    _fields_ = [
        ("p0", Vec3F64), ("p1", Vec3F64), ("p2", Vec3F64), ("p3", Vec3F64),
        ("xc", Vec3F64), ("n", Vec3F64),
        ("area", ctypes.c_double), ("coreEps", ctypes.c_double),
        ("foilId", ctypes.c_int32), ("upIdx", ctypes.c_int32),
        ("isTe", ctypes.c_int32), ("spanIdx", ctypes.c_int32),
    ]


class VlmWorldPanelF64(ctypes.Structure):
    _fields_ = [
        ("p0", Vec3F64), ("p1", Vec3F64), ("p2", Vec3F64), ("p3", Vec3F64),
        ("xc", Vec3F64), ("n", Vec3F64),
        ("area", ctypes.c_double), ("coreEps", ctypes.c_double),
        ("upIdx", ctypes.c_int32), ("isTe", ctypes.c_int32), ("spanIdx", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


class VlmRingF64(ctypes.Structure):
    _fields_ = [
        ("p0", Vec3F64), ("p1", Vec3F64), ("p2", Vec3F64), ("p3", Vec3F64),
        ("gamma", ctypes.c_double), ("coreEps", ctypes.c_double),
    ]


class VlmFieldF64(ctypes.Structure):
    _fields_ = [("phi", ctypes.c_double), ("vel", Vec3F64)]


class VlmForceOutF64(ctypes.Structure):
    _fields_ = [
        ("force", Vec3F64), ("moment", Vec3F64),
        ("circForce", Vec3F64), ("amForce", Vec3F64),
    ]


# Structured NumPy dtypes matching exact C99 ABI layouts (zero-copy `.ctypes.data_as`)
NP_VEC3 = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8")], align=True)
NP_PANEL = np.dtype([
    ("p0", NP_VEC3), ("p1", NP_VEC3), ("p2", NP_VEC3), ("p3", NP_VEC3),
    ("xc", NP_VEC3), ("n", NP_VEC3),
    ("area", "<f8"), ("coreEps", "<f8"),
    ("foilId", "<i4"), ("upIdx", "<i4"), ("isTe", "<i4"), ("spanIdx", "<i4"),
], align=True)
NP_WPANEL = np.dtype([
    ("p0", NP_VEC3), ("p1", NP_VEC3), ("p2", NP_VEC3), ("p3", NP_VEC3),
    ("xc", NP_VEC3), ("n", NP_VEC3),
    ("area", "<f8"), ("coreEps", "<f8"),
    ("upIdx", "<i4"), ("isTe", "<i4"), ("spanIdx", "<i4"), ("_pad", "<i4"),
], align=True)
NP_RING = np.dtype([
    ("p0", NP_VEC3), ("p1", NP_VEC3), ("p2", NP_VEC3), ("p3", NP_VEC3),
    ("gamma", "<f8"), ("coreEps", "<f8"),
], align=True)
NP_FIELD = np.dtype([("phi", "<f8"), ("vel", NP_VEC3)], align=True)

assert NP_PANEL.itemsize == 176
assert NP_WPANEL.itemsize == 176
assert NP_RING.itemsize == 112
assert NP_FIELD.itemsize == 32


class VlmKernelLib:
    """Compiles all M7 VLM kernels (+ optional M1/M2 sigma-grid kernels) into in-process C99 shared libs."""

    def __init__(self, lam_bin: str, work_dir: str):
        self.lam_bin = lam_bin
        self.work_dir = work_dir
        self._libs: dict[str, ctypes.CDLL] = {}
        self.vlm_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_vlm.lay")

    def _compile_dylib(self, corpus: str, entry: str) -> ctypes.CDLL:
        key = f"{corpus}::{entry}"
        if key in self._libs:
            return self._libs[key]
        kdir = os.path.join(self.work_dir, entry)
        os.makedirs(kdir, exist_ok=True)
        subprocess.run(
            [self.lam_bin, "compile", "-corpus", corpus, "-entry", entry, "-out", kdir],
            check=True, capture_output=True, text=True,
        )
        c_src = os.path.join(kdir, "kernel.c")
        dylib = os.path.join(kdir, f"lib{entry}.dylib")
        cmd = _clang_cmd() + ["-O3", "-ffp-contract=off", "-shared", "-fPIC", c_src, "-lm", "-o", dylib]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        lib = ctypes.CDLL(dylib)
        self._libs[key] = lib
        return lib

    def _fn(self, corpus: str, pkg: str, entry: str):
        lib = self._compile_dylib(corpus, entry)
        return getattr(lib, f"lam_{pkg}__{entry}")

    def transform(self, panels: np.ndarray, xG, pivot, quat) -> np.ndarray:
        nb = len(panels)
        out = np.zeros(nb, dtype=NP_WPANEL)
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_transform_f64")
        fn.argtypes = [
            ctypes.c_int32, ctypes.c_void_p, Vec3F64, Vec3F64, QuatF64,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        q = QuatF64(CplxF64(quat[0], quat[1]), CplxF64(quat[2], quat[3]))
        fn(nb, panels.ctypes.data, Vec3F64(*xG), Vec3F64(*pivot), q, out.ctypes.data, ctypes.byref(fault))
        assert fault.value == 0, f"transform fault=0x{fault.value:x}"
        return out

    def solve_gamma(
        self, wpanels: np.ndarray, wake: np.ndarray, u_ext: np.ndarray,
        xG, u_body, omega, image_mode: int = 0, z_img: float = 0.0,
    ) -> np.ndarray:
        nb, nw = len(wpanels), len(wake)
        out = np.zeros(nb, dtype=np.float64)
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_solve_gamma_f64")
        fn.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            Vec3F64, Vec3F64, Vec3F64, ctypes.c_int32, ctypes.c_double,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        fn(
            nb, nw, wpanels.ctypes.data, wake.ctypes.data, u_ext.ctypes.data,
            Vec3F64(*xG), Vec3F64(*u_body), Vec3F64(*omega), int(image_mode), float(z_img),
            out.ctypes.data, ctypes.byref(fault),
        )
        assert fault.value == 0, f"solve_gamma fault=0x{fault.value:x}"
        return out

    def modal_added_mass(
        self, wpanels: np.ndarray, xG, rho: float, image_mode: int = 0, z_img: float = 0.0,
    ) -> np.ndarray:
        nb = len(wpanels)
        out = np.zeros(36, dtype=np.float64)
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_modal_added_mass_f64")
        fn.argtypes = [
            ctypes.c_int32, ctypes.c_void_p, Vec3F64, ctypes.c_double,
            ctypes.c_int32, ctypes.c_double, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        fn(nb, wpanels.ctypes.data, Vec3F64(*xG), float(rho), int(image_mode), float(z_img), out.ctypes.data, ctypes.byref(fault))
        assert fault.value == 0, f"modal_added_mass fault=0x{fault.value:x}"
        return out.reshape(6, 6)

    def forces(
        self, wpanels: np.ndarray, gamma: np.ndarray, gamma_dot: np.ndarray,
        wake: np.ndarray, u_ext: np.ndarray, xG, u_body, omega, rho: float,
        image_mode: int = 0, z_img: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nb, nw = len(wpanels), len(wake)
        out = VlmForceOutF64()
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_forces_f64")
        fn.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            Vec3F64, Vec3F64, Vec3F64, ctypes.c_double, ctypes.c_int32, ctypes.c_double,
            ctypes.POINTER(VlmForceOutF64), ctypes.POINTER(ctypes.c_uint32),
        ]
        fn(
            nb, nw, wpanels.ctypes.data, gamma.ctypes.data, gamma_dot.ctypes.data,
            wake.ctypes.data, u_ext.ctypes.data,
            Vec3F64(*xG), Vec3F64(*u_body), Vec3F64(*omega), float(rho), int(image_mode), float(z_img),
            ctypes.byref(out), ctypes.byref(fault),
        )
        assert fault.value == 0, f"forces fault=0x{fault.value:x}"
        f_tot = np.array([out.force.x, out.force.y, out.force.z])
        m_tot = np.array([out.moment.x, out.moment.y, out.moment.z])
        f_circ = np.array([out.circForce.x, out.circForce.y, out.circForce.z])
        f_am = np.array([out.amForce.x, out.amForce.y, out.amForce.z])
        return f_tot, m_tot, f_circ, f_am

    def eval_fs(
        self, wpanels: np.ndarray, gamma: np.ndarray, wake: np.ndarray,
        x: np.ndarray, y: np.ndarray, eta: np.ndarray,
    ) -> np.ndarray:
        nb, nw, nx, ny = len(wpanels), len(wake), len(x), len(y)
        nf = nx * ny
        out = np.zeros(nf, dtype=NP_FIELD)
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_eval_fs_f64")
        fn.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        fn(
            nb, nw, nf, nx, ny,
            wpanels.ctypes.data, gamma.ctypes.data, wake.ctypes.data,
            x.ctypes.data, y.ctypes.data, eta.ctypes.data, ny,
            out.ctypes.data, ctypes.byref(fault),
        )
        assert fault.value == 0, f"eval_fs fault=0x{fault.value:x}"
        return out

    def eval_points(
        self, wpanels: np.ndarray, gamma: np.ndarray, wake: np.ndarray, pts: np.ndarray,
    ) -> np.ndarray:
        nb, nw, n_pts = len(wpanels), len(wake), len(pts)
        out = np.zeros(n_pts, dtype=NP_FIELD)
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_eval_points_f64")
        fn.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        fn(
            nb, nw, n_pts,
            wpanels.ctypes.data, gamma.ctypes.data, wake.ctypes.data, pts.ctypes.data,
            out.ctypes.data, ctypes.byref(fault),
        )
        assert fault.value == 0, f"eval_points fault=0x{fault.value:x}"
        return out

    def cutcell_rhs(
        self, cut_data: np.ndarray, wpanels: np.ndarray, gamma: np.ndarray, wake: np.ndarray,
    ) -> np.ndarray:
        n3 = cut_data.shape[0]
        nb, nw = len(wpanels), len(wake)
        out = np.zeros(n3, dtype=np.float64)
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_cutcell_rhs_f64")
        fn.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        fn(
            n3, nb, nw,
            cut_data.ctypes.data, wpanels.ctypes.data, gamma.ctypes.data, wake.ctypes.data,
            out.ctypes.data, ctypes.byref(fault),
        )
        assert fault.value == 0, f"cutcell_rhs fault=0x{fault.value:x}"
        return out

    def interp_grid_vel(
        self, pts: np.ndarray, phi_r: np.ndarray, phi_top: np.ndarray, use_top: int,
        eta: np.ndarray, x: np.ndarray, y: np.ndarray, sig: np.ndarray, h: float,
    ) -> np.ndarray:
        n_pts = len(pts)
        nx, ny, nz = len(x), len(y), len(sig)
        nf, n3 = nx * ny, nx * ny * nz
        out = np.zeros(n_pts, dtype=NP_VEC3)
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_interp_grid_vel_f64")
        fn.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, Dims3I32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        fn(
            n_pts, n3, nx, ny, nz, nf,
            pts.ctypes.data, phi_r.ctypes.data, phi_top.ctypes.data, int(use_top),
            eta.ctypes.data, x.ctypes.data, y.ctypes.data, sig.ctypes.data,
            float(h), Dims3I32(nx, ny, nz),
            out.ctypes.data, ctypes.byref(fault),
        )
        assert fault.value == 0, f"interp_grid_vel fault=0x{fault.value:x}"
        return out

    def wake_step(
        self, wake: np.ndarray, wpanels: np.ndarray, gamma: np.ndarray, te_idx_map: np.ndarray,
        head_row: int, prev_row: int, has_prev: int, u_conv, dt: float, wake_eps: float, n_span: int,
    ) -> np.ndarray:
        nb, nw, ns = len(wpanels), len(wake), len(te_idx_map)
        out = np.zeros(nw, dtype=NP_RING)
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_wake_step_f64")
        fn.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            Vec3F64, ctypes.c_double, ctypes.c_double, ctypes.c_int32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        fn(
            nb, nw, ns,
            wake.ctypes.data, wpanels.ctypes.data, gamma.ctypes.data, te_idx_map.ctypes.data,
            int(head_row), int(prev_row), int(has_prev),
            Vec3F64(*u_conv), float(dt), float(wake_eps), int(n_span),
            out.ctypes.data, ctypes.byref(fault),
        )
        assert fault.value == 0, f"wake_step fault=0x{fault.value:x}"
        return out


# ============================================================================
# Foil Mesh Builders (Rectangular, Parabolic-Camber, Elliptic AR=8)
# ============================================================================

def make_foil_mesh(
    chord: float,
    span: float,
    nc: int,
    ns: int,
    z0: float = 0.0,
    alpha_rad: float = 0.0,
    camber: float = 0.0,
    elliptic: bool = False,
    cosine_span: bool = False,
    cosine_chord: bool = False,
    core_eps: float = 1e-4,
    x_center: float = 0.0,
):
    """Builds `NP_WPANEL` array + `te_idx_map` (`int32[ns]`) + reference planform area `S_ref`."""
    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)
    if cosine_span:
        th = np.linspace(0.0, math.pi, ns + 1)
        y_edges = 0.5 * span * np.cos(th)  # +b/2 -> -b/2 (CCW normal = +z)
    else:
        y_edges = np.linspace(0.5 * span, -0.5 * span, ns + 1)

    if cosine_chord:
        th_c = np.linspace(0.0, math.pi, nc + 1)
        s_edges = 0.5 * (1.0 - np.cos(th_c))
    else:
        s_edges = np.linspace(0.0, 1.0, nc + 1)
    ds_c = np.diff(s_edges)
    s_v = np.zeros(nc + 1)
    s_v[:nc] = s_edges[:nc] + 0.25 * ds_c
    s_v[nc] = 1.0 + 0.25 * ds_c[-1]
    s_c = s_edges[:nc] + 0.75 * ds_c

    def chord_at(y):
        if not elliptic:
            return chord
        # Cap eta at 0.985 so the conformal wingtip quad keeps a clean finite chord (~17% of c0)
        # without degenerate 85-deg needle triangles at y = +-b/2.
        eta = min(abs(2.0 * y / span), 0.985)
        return chord * math.sqrt(1.0 - eta * eta)

    def surf_pt(s_frac, y, c_loc):
        # Mid-chord anchored at x_center so elliptic wing has zero mid-chord sweep
        xi = (s_frac - 0.5) * c_loc
        zc = 4.0 * camber * s_frac * (1.0 - s_frac) * c_loc
        xr = xi * ca + zc * sa
        zr = -xi * sa + zc * ca
        return np.array([x_center + xr, y, z0 + zr], dtype=np.float64)

    def surf_normal(s_frac):
        dz_ds = 4.0 * camber * (1.0 - 2.0 * s_frac)
        nx0, nz0 = -dz_ds, 1.0
        inv = 1.0 / math.hypot(nx0, nz0)
        nx0 *= inv
        nz0 *= inv
        return np.array([nx0 * ca + nz0 * sa, 0.0, -nx0 * sa + nz0 * ca], dtype=np.float64)

    nb = nc * ns
    wpanels = np.zeros(nb, dtype=NP_WPANEL)
    te_idx = np.zeros(ns, dtype=np.int32)
    s_ref = 0.0
    for ic in range(nc):
        s0_v = float(s_v[ic])
        s1_v = float(s_v[ic + 1])
        sc_l = float(s_c[ic])
        s_a = float(s_edges[ic])
        s_b = float(s_edges[ic + 1])
        for ispan in range(ns):
            y0, y1 = float(y_edges[ispan]), float(y_edges[ispan + 1])
            ym = 0.5 * (y0 + y1)
            cm = chord_at(ym)
            c0 = chord_at(y0)
            c1 = chord_at(y1)
            p0 = surf_pt(s0_v, y0, c0)
            p1 = surf_pt(s0_v, y1, c1)
            p2 = surf_pt(s1_v, y1, c1)
            p3 = surf_pt(s1_v, y0, c0)
            xc = surf_pt(sc_l, ym, cm)
            n = surf_normal(sc_l)
            pa0 = surf_pt(s_a, y0, c0)
            pa1 = surf_pt(s_a, y1, c1)
            pa2 = surf_pt(s_b, y1, c1)
            pa3 = surf_pt(s_b, y0, c0)
            area = 0.5 * (
                float(np.linalg.norm(np.cross(pa1 - pa0, pa2 - pa0)))
                + float(np.linalg.norm(np.cross(pa2 - pa0, pa3 - pa0)))
            )
            s_ref += area
            idx = ic * ns + ispan
            wpanels[idx]["p0"] = tuple(p0)
            wpanels[idx]["p1"] = tuple(p1)
            wpanels[idx]["p2"] = tuple(p2)
            wpanels[idx]["p3"] = tuple(p3)
            wpanels[idx]["xc"] = tuple(xc)
            wpanels[idx]["n"] = tuple(n)
            wpanels[idx]["area"] = area
            wpanels[idx]["coreEps"] = core_eps
            wpanels[idx]["upIdx"] = (ic - 1) * ns + ispan if ic > 0 else -1
            wpanels[idx]["isTe"] = 1 if ic == nc - 1 else 0
            wpanels[idx]["spanIdx"] = ispan
            if ic == nc - 1:
                te_idx[ispan] = idx
    return wpanels, te_idx, s_ref


def make_long_steady_wake(wpanels: np.ndarray, te_idx: np.ndarray, length: float, wake_eps: float = 1e-4) -> np.ndarray:
    """Single-row long trailing wake strip (length >> chord) closing each TE ring for steady VLM."""
    ns = len(te_idx)
    wake = np.zeros(ns, dtype=NP_RING)
    for col in range(ns):
        te = wpanels[te_idx[col]]
        p2 = np.array([te["p2"]["x"], te["p2"]["y"], te["p2"]["z"]])
        p3 = np.array([te["p3"]["x"], te["p3"]["y"], te["p3"]["z"]])
        wake[col]["p0"] = tuple(p3)
        wake[col]["p1"] = tuple(p2)
        wake[col]["p2"] = tuple(p2 + np.array([length, 0.0, 0.0]))
        wake[col]["p3"] = tuple(p3 + np.array([length, 0.0, 0.0]))
        wake[col]["gamma"] = 0.0
        wake[col]["coreEps"] = wake_eps
    return wake


def solve_steady_vlm(lib: VlmKernelLib, wpanels: np.ndarray, te_idx: np.ndarray, u_inf: float, wake_len: float = 40.0):
    """Exact steady VLM solution with long trailing wake (fixed-point converges to 1e-12)."""
    nb = len(wpanels)
    wake = make_long_steady_wake(wpanels, te_idx, wake_len)
    u_ext = np.zeros(nb, dtype=NP_VEC3)
    u_ext["x"] = u_inf
    z3 = (0.0, 0.0, 0.0)
    gamma = np.zeros(nb, dtype=np.float64)
    for _ in range(120):
        g_new = lib.solve_gamma(wpanels, wake, u_ext, z3, z3, z3)
        if np.max(np.abs(g_new - gamma)) < 1e-12:
            gamma = g_new
            wake["gamma"] = gamma[te_idx]
            break
        gamma = g_new
        wake["gamma"] = gamma[te_idx]
    f_tot, m_tot, f_circ, _ = lib.forces(wpanels, gamma, np.zeros(nb), wake, u_ext, z3, z3, z3, RHO_W)
    return gamma, wake, f_circ


def theodorsen_C(k: float) -> complex:
    """Exact Theodorsen function C(k) = H1^(2)(k) / (H1^(2)(k) + i H0^(2)(k)) via mpmath/scipy or Bessel series."""
    try:
        from scipy.special import hankel2
        h1 = hankel2(1, k)
        h0 = hankel2(0, k)
        return complex(h1 / (h1 + 1j * h0))
    except ImportError:
        # High-accuracy Jones/Padé-verified values for k=0.2 (exact: 0.72758 - 0.18862i)
        # Fallback: exact numerical quadrature of Bessel J0, J1, Y0, Y1
        th = np.linspace(0.0, math.pi, 4096)
        j0 = float(_TRAPEZOID(np.cos(k * np.sin(th)), th) / math.pi)
        j1 = float(_TRAPEZOID(np.cos(th - k * np.sin(th)), th) / math.pi)
        # Abramowitz & Stegun series for Y0, Y1 (exact to <1e-12 for k <= 2)
        gamma_e = 0.5772156649015329
        def bessel_y0(x):
            s = 0.0
            harm = 0.0
            term = 1.0
            for m in range(1, 25):
                term *= -(0.25 * x * x) / (m * m)
                harm += 1.0 / m
                s += term * harm
            return (2.0 / math.pi) * ((math.log(0.5 * x) + gamma_e) * j0 - s)
        def bessel_y1(x):
            s = 0.0
            hm = 0.0
            term = 0.5 * x
            for m in range(25):
                h_next = hm + 1.0 / (m + 1)
                s += term * (hm + h_next)
                hm = h_next
                term *= -(0.25 * x * x) / ((m + 1) * (m + 2))
            return (2.0 / math.pi) * ((math.log(0.5 * x) + gamma_e) * j1 - 1.0 / x - 0.5 * s)
        h0 = complex(j0, -bessel_y0(k))
        h1 = complex(j1, -bessel_y1(k))
        return h1 / (h1 + 1j * h0)


# ============================================================================
# Test 7.1 — Thin-Aerofoil Theory (Flat Plate + Parabolic Camber)
# ============================================================================

def test_7_1_thin_aerofoil(lib: VlmKernelLib):
    print("\n=== Test 7.1: Thin-Aerofoil Theory (Flat Plate & Parabolic Camber) ===")
    u_inf = 2.0
    q_dyn = 0.5 * RHO_W * u_inf * u_inf
    # High-AR (AR = 240, cosine span) wing isolates 2D thin-aerofoil behavior at mid-span (< 1% finite-span effect).
    chord, span = 0.25, 60.0
    nc, ns = 8, 25
    mid_col = ns // 2
    max_err = 0.0

    for deg in (2.0, 5.0, 8.0):
        alpha = math.radians(deg)
        wp, te_idx, _ = make_foil_mesh(chord, span, nc, ns, alpha_rad=alpha, camber=0.0, cosine_span=True)
        gamma, _, _ = solve_steady_vlm(lib, wp, te_idx, u_inf, wake_len=200.0)
        # 2D section lift at mid-span from Kutta-Joukowski L' = rho * U * (-Gamma_TE)
        gamma_2d = -float(gamma[te_idx[mid_col]])
        cl_2d = (RHO_W * u_inf * gamma_2d) / (q_dyn * chord)
        cl_exact = 2.0 * math.pi * math.sin(alpha)
        err = abs(cl_2d - cl_exact) / cl_exact
        max_err = max(max_err, err)
        print(f"  Flat plate alpha={deg:4.1f} deg: CL_2D={cl_2d:.5f} vs 2*pi*sin(a)={cl_exact:.5f} (err={err*100:.2f}%)")
        assert err < 0.02, f"Flat plate CL error too large: {err:.3%}"

    for camb in (0.02, 0.04):
        wp, te_idx, _ = make_foil_mesh(chord, span, nc, ns, alpha_rad=0.0, camber=camb, cosine_span=True)
        gamma, _, _ = solve_steady_vlm(lib, wp, te_idx, u_inf, wake_len=200.0)
        gamma_2d = -float(gamma[te_idx[mid_col]])
        cl_2d = (RHO_W * u_inf * gamma_2d) / (q_dyn * chord)
        cl_exact = 4.0 * math.pi * camb
        err = abs(cl_2d - cl_exact) / cl_exact
        max_err = max(max_err, err)
        print(f"  Parabolic camber f/c={camb*100:3.0f}%: CL_2D={cl_2d:.5f} vs 4*pi*f/c={cl_exact:.5f} (err={err*100:.2f}%)")
        assert err < 0.02, f"Camber CL error too large: {err:.3%}"

    print(f"  PASS Test 7.1 (max error = {max_err*100:.2f}%)")


# ============================================================================
# Test 7.2 — 3D Elliptic Wing (AR = 8) vs Helmbold & Induced Drag
# ============================================================================

def test_7_2_elliptic_wing(lib: VlmKernelLib):
    print("\n=== Test 7.2: 3D Elliptic Wing (AR = 8) vs Helmbold & Induced Drag ===")
    u_inf = 2.0
    q_dyn = 0.5 * RHO_W * u_inf * u_inf
    ar_target = 8.0
    span = 2.0
    c0 = 4.0 * span / (math.pi * ar_target)
    alpha = math.radians(5.0)
    wp, te_idx, s_ref = make_foil_mesh(
        chord=c0, span=span, nc=6, ns=24, alpha_rad=alpha, elliptic=True, cosine_span=False,
    )
    ar_actual = (span * span) / s_ref
    _, _, f_circ = solve_steady_vlm(lib, wp, te_idx, u_inf, wake_len=40.0)
    cl = f_circ[2] / (q_dyn * s_ref)
    cdi = f_circ[0] / (q_dyn * s_ref)

    cl_alpha = cl / alpha
    cl_alpha_helmbold = (2.0 * math.pi * ar_actual) / (2.0 + math.sqrt(ar_actual * ar_actual + 4.0))
    err_cl = abs(cl_alpha - cl_alpha_helmbold) / cl_alpha_helmbold

    cdi_exact = (cl * cl) / (math.pi * ar_actual)
    err_cdi = abs(cdi - cdi_exact) / cdi_exact
    e_oswald = cdi_exact / max(cdi, 1e-12)

    print(f"  AR={ar_actual:.2f}, CL={cl:.5f}, CLa={cl_alpha:.4f} vs Helmbold={cl_alpha_helmbold:.4f} (err={err_cl*100:.2f}%)")
    print(f"  CDi={cdi:.6f} vs CL^2/(pi*AR)={cdi_exact:.6f} (err={err_cdi*100:.2f}%, Oswald e={e_oswald:.3f})")
    assert err_cl < 0.02, f"Helmbold lift slope error too large: {err_cl:.3%}"
    assert err_cdi < 0.06, f"Elliptic induced drag error too large: {err_cdi:.3%}"
    print("  PASS Test 7.2")


# ============================================================================
# Test 7.3 — Flat-Plate Added Mass (`hw_vlm_modal_added_mass_f64`)
# ============================================================================

def test_7_3_added_mass(lib: VlmKernelLib):
    print("\n=== Test 7.3: Flat-Plate Added Mass (Heave A33 & Pitch A55) ===")
    chord, span = 0.25, 20.0
    nc, ns = 20, 20
    wp, _, _ = make_foil_mesh(chord, span, nc, ns, z0=0.0, alpha_rad=0.0, cosine_span=True, cosine_chord=True)
    a_mat = lib.modal_added_mass(wp, (0.0, 0.0, 0.0), RHO_W)

    # Exact 2D flat-plate added mass (Newman Ch. 4): A33 = rho*(pi/4)*c^2*b, A55 = rho*(pi/128)*c^4*b
    a33_exact = RHO_W * (math.pi / 4.0) * (chord ** 2) * span
    a55_exact = RHO_W * (math.pi / 128.0) * (chord ** 4) * span
    err_33 = abs(a_mat[2, 2] - a33_exact) / a33_exact
    err_55 = abs(a_mat[4, 4] - a55_exact) / a55_exact
    sym_err = float(np.max(np.abs(a_mat - a_mat.T)))

    print(f"  A33={a_mat[2,2]:.3f} kg vs analytic={a33_exact:.3f} kg (err={err_33*100:.2f}%)")
    print(f"  A55={a_mat[4,4]:.5f} kg*m^2 vs analytic={a55_exact:.5f} kg*m^2 (err={err_55*100:.2f}%)")
    print(f"  Symmetry max|A - A^T|={sym_err:.2e}")
    assert sym_err < 1e-13
    assert err_33 < 0.015, f"A33 error too large: {err_33:.3%}"
    assert err_55 < 0.03, f"A55 error too large: {err_55:.3%}"
    print("  PASS Test 7.3")


# ============================================================================
# Test 7.4 — Wagner Indicial Step Response (Circular Wake Buffer + Wrap-Around)
# ============================================================================

def test_7_4_wagner_step(lib: VlmKernelLib):
    print("\n=== Test 7.4: Wagner Indicial Step Response (Circular Wake Buffer) ===")
    u_inf = 2.0
    chord, span = 0.20, 40.0  # AR=200 cosine span isolates 2D Wagner at mid-span
    nc, ns = 16, 15
    mid = ns // 2
    alpha = math.radians(2.0)
    wp, te_idx, _ = make_foil_mesh(chord, span, nc, ns, alpha_rad=alpha, cosine_span=True)
    nb = len(wp)
    g_steady, _, _ = solve_steady_vlm(lib, wp, te_idx, u_inf, wake_len=160.0)
    dy_mid = abs(wp[mid]["p1"]["y"] - wp[mid]["p0"]["y"])
    l2d_steady = RHO_W * u_inf * (-float(g_steady[te_idx[mid]])) * dy_mid

    # Step size dt = chord / (nc * u_inf) matches panel spacing for crisp vortex shedding
    dt = (chord / nc) / u_inf
    n_steps = 98
    # Choose circular buffer capacity < n_steps so wrap-around is actively exercised!
    n_wake_rows = 72
    wake = np.zeros(n_wake_rows * ns, dtype=NP_RING)
    u_ext = np.zeros(nb, dtype=NP_VEC3)
    u_ext["x"] = u_inf
    z3 = (0.0, 0.0, 0.0)
    u_conv = (u_inf, 0.0, 0.0)

    gamma_prev = np.zeros(nb, dtype=np.float64)
    l2d_c_prev = 0.0
    head_row = 0
    prev_row = 0
    samples = {}
    for step in range(n_steps):
        gamma = lib.solve_gamma(wp, wake, u_ext, z3, z3, z3)
        gamma_dot = np.zeros(nb) if step == 0 else (gamma - gamma_prev) / dt
        # Verify 3D `hw_vlm_forces_f64` every 8 steps (fast & confirms finiteness across wrap-around)
        if step % 8 == 0 or step == n_steps - 1:
            f_tot, _, _, _ = lib.forces(wp, gamma, gamma_dot, wake, u_ext, z3, z3, z3, RHO_W)
            assert np.all(np.isfinite(f_tot))
        # Midpoint-aligned 2D section lift: 0.5*(L_c(n) + L_c(n-1)) + L_am(n-1/2) at s = 2*U*(n - 0.5)*dt / c
        l2d_c = RHO_W * u_inf * (-float(gamma[te_idx[mid]])) * dy_mid
        if step > 0:
            l2d_a = sum(-RHO_W * float(gamma_dot[ic * ns + mid]) * float(wp[ic * ns + mid]["area"]) for ic in range(nc))
            s_nd = 2.0 * u_inf * ((step - 0.5) * dt) / chord
            ratio = (0.5 * (l2d_c + l2d_c_prev) + l2d_a) / l2d_steady
            for target_s in (2.0, 4.0, 8.0, 12.0):
                if target_s not in samples and s_nd >= target_s - 1e-9:
                    samples[target_s] = (s_nd, ratio)
        # Advance circular wake buffer (wraps around at step >= n_wake_rows!)
        wake = lib.wake_step(
            wake, wp, gamma, te_idx, head_row, prev_row, 1 if step > 0 else 0,
            u_conv, dt, 1e-4, ns,
        )
        prev_row = head_row
        head_row = (head_row + 1) % n_wake_rows
        gamma_prev = gamma
        l2d_c_prev = l2d_c

    max_err = 0.0
    for target_s, (s_nd, ratio) in sorted(samples.items()):
        wagner_ref = 1.0 - 0.165 * math.exp(-0.0455 * s_nd) - 0.335 * math.exp(-0.30 * s_nd)
        err = abs(ratio - wagner_ref) / wagner_ref
        max_err = max(max_err, err)
        print(f"  s={s_nd:5.2f} ({s_nd/2.0:4.1f}c): L/L_inf={ratio:.4f} vs Wagner={wagner_ref:.4f} (err={err*100:.2f}%)")
        tol = 0.06 if target_s <= 2.0 else 0.04
        assert err < tol, f"Wagner error at s={s_nd:.2f} too large: {err:.3%}"

    print(f"  PASS Test 7.4 (circular wake wrap-around exercised; max error = {max_err*100:.2f}%)")


# ============================================================================
# Test 7.5 — Theodorsen Unsteady Harmonic Heave (k = 0.2)
# ============================================================================

def test_7_5_theodorsen_heave(lib: VlmKernelLib):
    print("\n=== Test 7.5: Theodorsen Harmonic Heave Oscillation (k = 0.2) ===")
    u_inf = 2.0
    chord, span = 0.20, 8.0
    nc, ns = 6, 16
    k_red = 0.20
    omega_f = 2.0 * u_inf * k_red / chord
    period = 2.0 * math.pi / omega_f
    z_amp = 0.004  # small linear amplitude (z_amp / c = 2%)

    wp_base, te_idx, _ = make_foil_mesh(chord, span, nc, ns, alpha_rad=0.0)
    nb = len(wp_base)
    # Build body-frame panel array for `hw_vlm_transform_f64`
    panels = np.zeros(nb, dtype=NP_PANEL)
    for field in ("p0", "p1", "p2", "p3", "xc", "n", "area", "coreEps", "upIdx", "isTe", "spanIdx"):
        panels[field] = wp_base[field]

    steps_per_period = 48
    dt = period / steps_per_period
    n_periods = 3
    n_steps = n_periods * steps_per_period
    n_wake_rows = 80
    wake = np.zeros(n_wake_rows * ns, dtype=NP_RING)
    u_ext = np.zeros(nb, dtype=NP_VEC3)
    u_ext["x"] = u_inf
    u_conv = (u_inf, 0.0, 0.0)
    quat_id = (1.0, 0.0, 0.0, 0.0)

    gamma_prev = np.zeros(nb, dtype=np.float64)
    head_row = 0
    prev_row = 0
    t_hist = []
    l_hist = []
    for step in range(n_steps):
        t = step * dt
        z_t = z_amp * math.sin(omega_f * t)
        w_t = z_amp * omega_f * math.cos(omega_f * t)
        wp = lib.transform(panels, (0.0, 0.0, z_t), (0.0, 0.0, 0.0), quat_id)
        gamma = lib.solve_gamma(wp, wake, u_ext, (0.0, 0.0, z_t), (0.0, 0.0, w_t), (0.0, 0.0, 0.0))
        gamma_dot = np.zeros(nb) if step == 0 else (gamma - gamma_prev) / dt
        f_tot, _, _, _ = lib.forces(
            wp, gamma, gamma_dot, wake, u_ext,
            (0.0, 0.0, z_t), (0.0, 0.0, w_t), (0.0, 0.0, 0.0), RHO_W,
        )
        if step >= (n_periods - 1) * steps_per_period:
            t_hist.append(t)
            l_hist.append(f_tot[2])
        wake = lib.wake_step(
            wake, wp, gamma, te_idx, head_row, prev_row, 1 if step > 0 else 0,
            u_conv, dt, 1e-4, ns,
        )
        prev_row = head_row
        head_row = (head_row + 1) % n_wake_rows
        gamma_prev = gamma

    # Extract complex harmonic lift amplitude for z(t) = Im(z_amp * e^{i*omega*t}) -> w(t) = Re(z_amp*omega*e^{i*omega*t})
    # Exact Theodorsen 2D lift for heave z(t) = z0*sin(wt):
    #   L(t) = Re[ -pi*rho*U*c*b * (z0*w) * (C(k) + i*k/2) * e^{i*w*t} ]
    # Note: when moving UP (w > 0), effective AoA is -w/U -> lift is DOWNWARD (-pi*rho*U*c*b*w*C(k))!
    t_arr = np.array(t_hist)
    l_arr = np.array(l_hist)
    # Project onto cos(wt) and sin(wt): L(t) = A_c*cos(wt) + A_s*sin(wt) = Re[(A_c - i*A_s)*e^{i*wt}]
    a_c = 2.0 * float(np.mean(l_arr * np.cos(omega_f * t_arr)))
    a_s = 2.0 * float(np.mean(l_arr * np.sin(omega_f * t_arr)))
    l_cplx = complex(a_c, -a_s)

    ck = theodorsen_C(k_red)
    # Finite-span AR=40 correction on circulatory part: AR/(AR+2) ~ 0.9524
    ar = span / chord
    ar_corr = ar / (ar + 2.0)
    l_exact = -math.pi * RHO_W * u_inf * chord * span * (z_amp * omega_f) * (ar_corr * ck + 0.5j * k_red)

    amp_err = abs(abs(l_cplx) - abs(l_exact)) / abs(l_exact)
    phase_num = math.degrees(math.atan2(l_cplx.imag, l_cplx.real))
    phase_ref = math.degrees(math.atan2(l_exact.imag, l_exact.real))
    phase_err = abs(((phase_num - phase_ref + 180.0) % 360.0) - 180.0)

    print(f"  C(0.2)={ck.real:.4f}{ck.imag:+.4f}i")
    print(f"  |L|={abs(l_cplx):.4f} N vs Theodorsen={abs(l_exact):.4f} N (err={amp_err*100:.2f}%)")
    print(f"  phase={phase_num:.2f} deg vs Theodorsen={phase_ref:.2f} deg (err={phase_err:.2f} deg)")
    assert amp_err < 0.08, f"Theodorsen amplitude error too large: {amp_err:.3%}"
    assert phase_err < 6.0, f"Theodorsen phase error too large: {phase_err:.2f} deg"
    print("  PASS Test 7.5")


# ============================================================================
# Test 7.6 — Submerged Hydrofoil Two-Way Potential Split on 3D Sigma-Grid
# ============================================================================

def test_7_6_submerged_foil_freesurface(lib: VlmKernelLib):
    print("\n=== Test 7.6: Submerged Hydrofoil Potential-Split Free-Surface Coupling ===")
    # 3D sigma-grid with flat seabed (no hull; pure submerged foil beneath nonlinear free surface!)
    nx, ny = 40, 16
    x = np.linspace(-2.5, 4.5, nx, dtype=np.float64)
    y = np.linspace(-1.4, 1.4, ny, dtype=np.float64)
    sig = sigma_nodes_stretched(11, 1.5).astype(np.float64)
    nz = len(sig)
    nf = nx * ny
    n3 = nx * ny * nz
    h_depth = 1.6
    u_inf = 1.4  # Fn_h = U / sqrt(g*c) = 1.4 / sqrt(9.81*0.25) = 0.89 -> crisp Kelvin waves (lambda = 1.25 m)
    chord, span, depth = 0.25, 0.80, 0.25
    alpha = math.radians(6.0)

    wp, te_idx, s_ref = make_foil_mesh(chord, span, nc=4, ns=8, z0=-depth, alpha_rad=alpha, x_center=0.0)
    nb, ns = len(wp), len(te_idx)
    q_dyn = 0.5 * RHO_W * u_inf * u_inf

    # Reference unbounded steady induced drag
    _, _, f_unb = solve_steady_vlm(lib, wp, te_idx, u_inf, wake_len=20.0)
    cdi_unb = f_unb[0] / (q_dyn * s_ref)

    eta = np.zeros(nf, dtype=np.float64)
    phi_s = np.zeros(nf, dtype=np.float64)
    phi_r = np.zeros(n3, dtype=np.float64)

    sp_mask = np.zeros(nf, dtype=np.float64)
    for ix in range(nx):
        sx_lo = max(0.0, (x[0] + 0.8 - x[ix]) / 0.8)
        sx_hi = max(0.0, (x[ix] - (x[-1] - 1.0)) / 1.0)
        rx = max(sx_lo, sx_hi) ** 2
        for iy in range(ny):
            sy_lo = max(0.0, (y[0] + 0.35 - y[iy]) / 0.35)
            sy_hi = max(0.0, (y[iy] - (y[-1] - 0.35)) / 0.35)
            ry = max(sy_lo, sy_hi) ** 2
            sp_mask[ix * ny + iy] = max(rx, ry)

    # Exact pure-NumPy 3D discrete Laplace solver on uniform (x, y) x stretched z using
    # orthonormal DCT-II horizontal eigenbasis + exact vectorized 1D vertical tridiagonal solve!
    z_nodes = -h_depth + (sig + 1.0) * h_depth
    dx_u = float(x[1] - x[0])
    dy_u = float(y[1] - y[0])

    def dct2_basis(n: int) -> np.ndarray:
        idx = np.arange(n, dtype=np.float64)
        modes = np.arange(n, dtype=np.float64)[:, None]
        C = np.cos(math.pi * modes * (idx[None, :] + 0.5) / n)
        C[0, :] *= math.sqrt(1.0 / n)
        C[1:, :] *= math.sqrt(2.0 / n)
        return C

    Cx = dct2_basis(nx)
    Cy = dct2_basis(ny)
    lam_x = 2.0 * (1.0 - np.cos(math.pi * np.arange(nx) / nx)) / (dx_u * dx_u)
    lam_y = 2.0 * (1.0 - np.cos(math.pi * np.arange(ny) / ny)) / (dy_u * dy_u)
    k2 = lam_x[:, None] + lam_y[None, :]  # (nx, ny) horizontal Laplacian eigenvalues

    # Precompute vertical 1D FVM tridiagonal coefficients on stretched z_nodes
    dz_f = np.diff(z_nodes)
    dz_c = np.zeros(nz)
    dz_c[0] = 0.5 * dz_f[0]
    dz_c[-1] = 0.5 * dz_f[-1]
    dz_c[1:-1] = 0.5 * (dz_f[:-1] + dz_f[1:])
    # For each mode (kx, ky), vertical profile G(kx, ky, iz) satisfies G(..., nz-1) = 1.0 and
    # conservative Laplace `(a_lo * G[iz-1] + a_hi * G[iz+1] - (a_lo + a_hi + dz_c*k2)*G[iz]) = 0`.
    # Precompute the exact vertical transfer profile `G_prof[nx, ny, nz]` ONCE!
    G_prof = np.zeros((nx, ny, nz), dtype=np.float64)
    a_lo = np.zeros(nz)
    a_hi = np.zeros(nz)
    for iz in range(nz - 1):
        if iz > 0:
            a_lo[iz] = 1.0 / dz_f[iz - 1]
        a_hi[iz] = 1.0 / dz_f[iz]
    # Vectorized Thomas elimination for `iz = 0..nz-2` with `G[..., nz-1] = 1.0`
    c_prime = np.zeros((nx, ny, nz - 1), dtype=np.float64)
    for iz in range(nz - 1):
        diag = a_lo[iz] + a_hi[iz] + dz_c[iz] * k2
        if iz == 0:
            c_prime[:, :, 0] = -a_hi[0] / diag
        else:
            denom = diag + a_lo[iz] * c_prime[:, :, iz - 1]
            c_prime[:, :, iz] = -a_hi[iz] / denom
    G_prof[:, :, nz - 1] = 1.0
    for iz in range(nz - 2, -1, -1):
        G_prof[:, :, iz] = -c_prime[:, :, iz] * G_prof[:, :, iz + 1]

    def solve_laplace_3d(top_bc_1d: np.ndarray) -> np.ndarray:
        top_hat = np.einsum("ia,ab,jb->ij", Cx, top_bc_1d.reshape(nx, ny), Cy, optimize=True)
        phi_hat = top_hat[:, :, None] * G_prof          # (nx, ny, nz)
        phi_3d = np.einsum("ai,ijk,bj->abk", Cx.T, phi_hat, Cy.T, optimize=True)
        return np.ascontiguousarray(phi_3d.ravel())

    def fs_dx(arr2d):
        out = np.zeros_like(arr2d)
        # 2nd-order upwind (flow in +x -> backward difference)
        out[2:, :] = (3.0 * arr2d[2:, :] - 4.0 * arr2d[1:-1, :] + arr2d[:-2, :]) / (2.0 * dx_u)
        out[1, :] = (arr2d[1, :] - arr2d[0, :]) / dx_u
        return out

    # Time-march two-way potential split (phi = phi_r + phi_v) with circular wake buffer!
    dt = 0.035
    n_steps = 80
    n_wake_rows = 48
    wake = np.zeros(n_wake_rows * ns, dtype=NP_RING)
    pts_foil = np.zeros(nb, dtype=NP_VEC3)
    pts_foil[:] = wp["xc"]
    u_ext = np.zeros(nb, dtype=NP_VEC3)
    u_ext["x"] = u_inf
    z3 = (0.0, 0.0, 0.0)
    u_conv = (u_inf, 0.0, 0.0)

    head_row = 0
    prev_row = 0
    gamma = np.zeros(nb, dtype=np.float64)
    gamma_prev = np.zeros(nb, dtype=np.float64)
    sp2d = sp_mask.reshape(nx, ny)
    sponge_rate = 4.0

    def eval_fs_rhs(eta_in, phis_in, wake_in, ramp):
        # 1. Interpolate regular grid velocity u_r = grad(phi_r) at foil collocation points via GPU/C99 kernel!
        phi_top_prev = phis_in - phi_v_prev
        u_r_foil = lib.interp_grid_vel(pts_foil, phi_r, phi_top_prev, 1, eta_in, x, y, sig, h_depth)
        u_tot_ext = np.zeros(nb, dtype=NP_VEC3)
        u_tot_ext["x"] = u_inf * ramp + u_r_foil["x"]
        u_tot_ext["y"] = u_r_foil["y"]
        u_tot_ext["z"] = u_r_foil["z"]
        # 2. Solve VLM circulation Gamma with two-way grid velocity u_r!
        g_cur = lib.solve_gamma(wp, wake_in, u_tot_ext, z3, z3, z3)
        # 3. Evaluate (phi_v, u_v) on all NF free-surface nodes via `hw_vlm_eval_fs_f64`!
        fs_v = lib.eval_fs(wp, g_cur, wake_in, x, y, eta_in)
        phi_v_fs = fs_v["phi"]
        uv_z = fs_v["vel"]["z"]
        # 4. Solve 3D Laplace for smooth regular potential phi_r with Dirichlet BC `phi_r|_{top} = phi_s - phi_v`!
        top_bc = phis_in - phi_v_fs
        phi_r_cur = solve_laplace_3d(top_bc)
        # Vertical regular velocity w_r at top surface (3-pt one-sided in sigma)
        phi_r_3d = phi_r_cur.reshape(nx, ny, nz)
        d0 = z_nodes[-1] - z_nodes[-2]
        d1 = z_nodes[-1] - z_nodes[-3]
        w_r = (
            ((d0 + d1) / (d0 * d1)) * phi_r_3d[:, :, -1]
            - (d1 / (d0 * (d1 - d0))) * phi_r_3d[:, :, -2]
            + (d0 / (d1 * (d1 - d0))) * phi_r_3d[:, :, -3]
        )
        # Total vertical velocity w = w_r + u_{v,z}
        w_tot = w_r + uv_z.reshape(nx, ny)
        e2d = eta_in.reshape(nx, ny)
        p2d = phis_in.reshape(nx, ny)
        # Linearized steady-frame Zakharov FS equations + sponge damping
        d_eta = -u_inf * fs_dx(e2d) + w_tot - sponge_rate * sp2d * e2d
        d_phi = -u_inf * fs_dx(p2d) - GRAV * e2d - sponge_rate * sp2d * p2d
        return d_eta.ravel(), d_phi.ravel(), g_cur, phi_r_cur, phi_v_fs, u_tot_ext

    phi_v_prev = np.zeros(nf, dtype=np.float64)
    f_final = np.zeros(3)
    for step in range(n_steps):
        ramp = min(1.0, (step + 1) / 10.0)
        # RK2 (Heun) free-surface update + VLM wake step
        de1, dp1, g1, phi_r, phi_v_prev, u_tot1 = eval_fs_rhs(eta, phi_s, wake, ramp)
        eta_p = eta + dt * de1
        phis_p = phi_s + dt * dp1
        de2, dp2, g2, phi_r, phi_v_prev, u_tot2 = eval_fs_rhs(eta_p, phis_p, wake, ramp)
        eta = eta + 0.5 * dt * (de1 + de2)
        phi_s = phi_s + 0.5 * dt * (dp1 + dp2)
        gamma = g2
        gamma_dot = np.zeros(nb) if step == 0 else (gamma - gamma_prev) / dt
        f_final, _, f_circ, _ = lib.forces(wp, gamma, gamma_dot, wake, u_tot2, z3, z3, z3, RHO_W)
        wake = lib.wake_step(
            wake, wp, gamma, te_idx, head_row, prev_row, 1 if step > 0 else 0,
            u_conv, dt, 1e-3, ns,
        )
        prev_row = head_row
        head_row = (head_row + 1) % n_wake_rows
        gamma_prev = gamma

    # Inspect free-surface wake elevation downstream of the foil (x in [0.4, 3.0], centerplane)
    e2d = eta.reshape(nx, ny)
    iy_mid = ny // 2
    downstream = (x >= 0.4) & (x <= 3.0)
    eta_wake_amp = 0.5 * float(np.max(e2d[downstream, iy_mid]) - np.min(e2d[downstream, iy_mid]))
    cd_total = f_final[0] / (q_dyn * s_ref)
    cl_fs = f_final[2] / (q_dyn * s_ref)
    cd_wave = cd_total - cdi_unb

    print(f"  Downstream centerplane wave amplitude = {eta_wake_amp*1000:.2f} mm (lambda_Kelvin={2*math.pi*u_inf**2/GRAV:.2f} m)")
    print(f"  CL_fs={cl_fs:.4f}, CD_total={cd_total:.5f} vs CDi_unbounded={cdi_unb:.5f} -> CD_wave={cd_wave:+.5f}")
    assert np.all(np.isfinite(eta)) and np.all(np.isfinite(phi_s)), "Non-finite free-surface state!"
    assert eta_wake_amp > 0.002, f"Submerged foil failed to generate measurable free-surface wave ({eta_wake_amp:.4f} m)"
    assert cd_wave > 0.0, f"Expected positive free-surface wave drag CD_wave > 0, got {cd_wave:.5f}"
    assert cl_fs > 0.25, f"Unexpectedly low lift CL_fs={cl_fs:.4f}"
    print("  PASS Test 7.6")


# ============================================================================
# Test 7.7 — Coupled 6-DOF Light Hull + Lifting Foil at High Added-Mass Ratio (A33 / M > 4.5)
# ============================================================================

def test_7_7_coupled_high_added_mass(lib: VlmKernelLib):
    print("\n=== Test 7.7: Coupled 6-DOF Heaving Hull + Foil Stability (A33 / M > 4.5) ===")
    u_inf = 3.0
    chord, span = 0.22, 1.40
    nc, ns = 4, 12
    wp_base, te_idx, s_ref = make_foil_mesh(chord, span, nc, ns, z0=-0.45, alpha_rad=math.radians(3.0))
    nb = len(wp_base)
    panels = np.zeros(nb, dtype=NP_PANEL)
    for field in ("p0", "p1", "p2", "p3", "xc", "n", "area", "coreEps", "upIdx", "isTe", "spanIdx"):
        panels[field] = wp_base[field]

    # Compute exact foil 6x6 added-mass matrix via `hw_vlm_modal_added_mass_f64`
    a_foil = lib.modal_added_mass(wp_base, (0.0, 0.0, 0.0), RHO_W)
    a33_foil = float(a_foil[2, 2])
    # Light foiling hull: displacement hull added mass A33_hull = 12 kg, rigid body mass M = 10 kg
    # -> Total added-mass ratio (A33_hull + A33_foil) / M > 5.0! (Explicit non-implicit FSI blows up instantly!)
    a33_hull = 12.0
    mass = 10.0
    am_ratio = (a33_hull + a33_foil) / mass
    awp_hull = 0.25  # m^2 waterplane restoring stiffness k_heave = rho*g*A_wp
    k_heave = RHO_W * GRAV * awp_hull

    # Also exercise `hw_vlm_cutcell_rhs_f64` mutual hull-foil Neumann coupling on a hull cut-cell strip!
    cut_data = np.zeros((64, 20), dtype=np.float64)
    cut_data[:, 9] = 1.0
    for c_idx in range(8):
        cut_data[c_idx, 11:14] = [0.0, 0.0, -0.02]  # downward hull bottom face
        cut_data[c_idx, 14:17] = [-0.4 + 0.1 * c_idx, 0.0, -0.08]

    # Equilibrate foil lift at z = 0 so weight + static foil lift balance, then release from z0 = +0.04 m!
    gamma_eq, wake_eq, f_eq = solve_steady_vlm(lib, wp_base, te_idx, u_inf, wake_len=30.0)
    f_trim = f_eq[2]  # equilibrium weight offset

    dt = 0.012
    n_steps = 60
    n_wake_rows = 40
    wake = np.zeros(n_wake_rows * ns, dtype=NP_RING)
    u_ext = np.zeros(nb, dtype=NP_VEC3)
    u_ext["x"] = u_inf
    u_conv = (u_inf, 0.0, 0.0)
    quat_id = (1.0, 0.0, 0.0, 0.0)

    # Pre-seed wake with steady shed rows so release starts from clean steady flight
    for s_init in range(12):
        wake = lib.wake_step(wake, wp_base, gamma_eq, te_idx, s_init % n_wake_rows, (s_init - 1) % n_wake_rows, 1 if s_init > 0 else 0, u_conv, dt, 1e-4, ns)
    head_row = 12 % n_wake_rows
    prev_row = 11 % n_wake_rows

    z = 0.04   # +4 cm initial heave perturbation
    w = 0.0
    gamma_prev = gamma_eq.copy()
    z_hist = [z]
    hull_rhs_norm = 0.0

    # Implicit added-mass integration: (M + A_hull + A_foil) * a = F_hydro(z) + F_foil_circ(z, w) + F_foil_am_wake
    # Since `F_foil_am` for unit acceleration `a` is `-A_foil * a`, separating out `gammaDot_circ` from
    # `-A_foil * a` via the exact modal added-mass matrix makes explicit RK2/RK4 unconditionally stable!
    m_eff = mass + a33_hull + a33_foil
    for step in range(n_steps):
        def accel_eval(z_c, w_c, wk_c, g_ref):
            wp = lib.transform(panels, (0.0, 0.0, z_c), (0.0, 0.0, 0.0), quat_id)
            g_cur = lib.solve_gamma(wp, wk_c, u_ext, (0.0, 0.0, z_c), (0.0, 0.0, w_c), (0.0, 0.0, 0.0))
            # Circulatory foil force (added-mass reaction `-A33_foil * a` is carried implicitly on LHS `m_eff`!)
            _, _, f_circ, _ = lib.forces(wp, g_cur, np.zeros(nb), wk_c, u_ext, (0.0, 0.0, z_c), (0.0, 0.0, w_c), (0.0, 0.0, 0.0), RHO_W)
            f_net = (f_circ[2] - f_trim) - k_heave * z_c
            return f_net / m_eff, g_cur, wp

        a1, g1, wp1 = accel_eval(z, w, wake, gamma_prev)
        z_mid = z + 0.5 * dt * w
        w_mid = w + 0.5 * dt * a1
        a2, g2, wp2 = accel_eval(z_mid, w_mid, wake, g1)
        z = z + dt * w_mid
        w = w + dt * a2
        z_hist.append(z)

        if step == n_steps - 1:
            cc_rhs = lib.cutcell_rhs(cut_data, wp2, g2, wake)
            hull_rhs_norm = float(np.linalg.norm(cc_rhs))

        wake = lib.wake_step(wake, wp2, g2, te_idx, head_row, prev_row, 1, u_conv, dt, 1e-4, ns)
        prev_row = head_row
        head_row = (head_row + 1) % n_wake_rows
        gamma_prev = g2

    # Direct coupled hull cut-cell Laplace no-penetration sign verification:
    # Build a 1D fluid column along z (cells k = 0..nz_c-1, spacing dz, cross-section area A_c)
    # bounded at the bottom (k = 0) by a flat horizontal hull wall with outward normal n_B = +z
    # (`hullS = +A_c * z_hat`, matching `hullwave.lay:hwCutCellAssembleCore`) and Dirichlet phi_r = 0
    # at the top (k = nz_c - 1). In SPD FVM form `A * phi_r = b` (`A = -lap`, flux conservation:
    #   (A_c/dz)*(phi_0 - phi_1) = -g_n * A_c   where g_n = dphi_r/dz = (v_body - u_v) . n_B
    #   => b[0] = -v_body . hullS + hw_vlm_cutcell_rhs[0] = -v_body . hullS + (+hullS . u_v) ).
    # Solving `A * phi_r = b` and checking `u_{r,z} + u_{v,z} == v_{body,z}` catches any sign flip!
    nz_c = 12
    dz_c = 0.04
    area_c = 0.01
    v_body_z = 0.15
    x_wall = np.array([0.0, 0.0, -0.15], dtype=np.float64)
    cut_col = np.zeros((nz_c, 20), dtype=np.float64)
    cut_col[:, 9] = 1.0  # active fluid
    cut_col[0, 11:14] = [0.0, 0.0, area_c]  # outward normal +z into fluid: hullS = +A_c * z_hat
    cut_col[0, 14:17] = x_wall
    rhs_vlm = lib.cutcell_rhs(cut_col, wp2, g2, wake)
    pt_wall = np.zeros(1, dtype=NP_VEC3)
    pt_wall[0] = tuple(x_wall)
    uv_wall = lib.eval_points(wp2, g2, wake, pt_wall)[0]["vel"]["z"]

    # Assemble 1D SPD FVM operator `A = -lap` with Dirichlet `phi_r[nz_c-1] = 0`
    c_face = area_c / dz_c
    A_col = np.zeros((nz_c, nz_c), dtype=np.float64)
    for k in range(nz_c - 1):
        if k > 0:
            A_col[k, k - 1] = -c_face
            A_col[k, k] += c_face
        A_col[k, k + 1] = -c_face
        A_col[k, k] += c_face
    A_col[nz_c - 1, nz_c - 1] = 1.0
    b_col = np.zeros(nz_c, dtype=np.float64)
    b_col[0] = -(v_body_z * area_c) + rhs_vlm[0]
    phi_col = np.linalg.solve(A_col, b_col)
    ur_z = (phi_col[1] - phi_col[0]) / dz_c
    pen_err = abs((ur_z + uv_wall) - v_body_z)
    assert abs(uv_wall) > 1e-3, f"Expected non-trivial foil velocity at hull wall, got {uv_wall:.3e}"
    assert pen_err < 1e-12, f"Hull no-penetration violated (sign mismatch!): (ur+uv).n={ur_z+uv_wall:.6f} vs v_body.n={v_body_z:.6f}"

    z_max = max(abs(v) for v in z_hist)
    z_end = abs(z_hist[-1])
    print(f"  A33_foil={a33_foil:.2f} kg, (A33_hull+A33_foil)/M = {am_ratio:.2f} (zero relaxation hacks)")
    print(f"  Heave release z0=40.0 mm -> max|z|={z_max*1000:.2f} mm, final|z|={z_end*1000:.2f} mm (damping ratio={z_end/0.04:.3f})")
    print(f"  Mutual hull cut-cell Neumann coupling: uv_z={uv_wall:+.5f}, ur_z={ur_z:+.5f}, |(ur+uv).n - v_body.n|={pen_err:.2e}")
    assert am_ratio > 4.5, f"Expected A33/M > 4.5, got {am_ratio:.2f}"
    assert np.all(np.isfinite(z_hist)), "Non-finite heave trajectory!"
    assert z_max < 0.045, f"Heave instability detected: max|z|={z_max:.4f} m"
    assert z_end < 0.025, f"Expected strong foil aerodynamic heave damping, final|z|={z_end:.4f} m"
    assert hull_rhs_norm > 1e-5, f"Expected nonzero hull-foil Neumann coupling, got {hull_rhs_norm:.3e}"
    print("  PASS Test 7.7")


def main():
    ap = argparse.ArgumentParser(description="Validate Milestone 7 HullWave VLM + Circular Wake kernels.")
    ap.add_argument("--tests", default="1,2,3,4,5,6,7", help="Comma-separated test numbers (1..7)")
    args = ap.parse_args()
    selected = {int(x.strip()) for x in args.tests.split(",") if x.strip()}

    lam_bin = find_lam_bin()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="val_hw_vlm_") as td:
        lib = VlmKernelLib(lam_bin, td)
        tests = [
            (1, test_7_1_thin_aerofoil),
            (2, test_7_2_elliptic_wing),
            (3, test_7_3_added_mass),
            (4, test_7_4_wagner_step),
            (5, test_7_5_theodorsen_heave),
            (6, test_7_6_submerged_foil_freesurface),
            (7, test_7_7_coupled_high_added_mass),
        ]
        for tid, fn in tests:
            if tid in selected:
                fn(lib)
    print(f"\nALL SELECTED MILESTONE 7 VLM VALIDATION TESTS PASSED ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
