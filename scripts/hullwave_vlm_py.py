"""Shared VLM ctypes bindings, foil mesh/wake builders, and T-foil @grad co-design helper."""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_lam_hullwave_vlm_grad import pack_multifoil_surfaces
from lam_sim import _clang_cmd
from validate_hullwave_m1 import KernelRunner

RHO_W = 1000.0
_TRAPEZOID = getattr(np, "trapezoid", getattr(np, "trapz", None))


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
NP_FIELD_GRAD = np.dtype([("phi", "<f8"), ("vel", NP_VEC3), ("hessDiag", NP_VEC3), ("hessOff", NP_VEC3)], align=True)

assert NP_PANEL.itemsize == 176
assert NP_WPANEL.itemsize == 176
assert NP_RING.itemsize == 112
assert NP_FIELD.itemsize == 32
assert NP_FIELD_GRAD.itemsize == 80


class VlmKernelLib:
    """Compiles M7 VLM kernels into in-process C99 shared libs."""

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
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_transform_f32")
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
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_solve_gamma_f32")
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
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_modal_added_mass_f32")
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
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_forces_f32")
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
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_eval_fs_f32")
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
        out_g = np.zeros(n_pts, dtype=NP_FIELD_GRAD)
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_eval_points_grad_f32")
        fn.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        fn(
            nb, nw, n_pts,
            wpanels.ctypes.data, gamma.ctypes.data, wake.ctypes.data, pts.ctypes.data,
            out_g.ctypes.data, ctypes.byref(fault),
        )
        assert fault.value == 0, f"eval_points fault=0x{fault.value:x}"
        out = np.zeros(n_pts, dtype=NP_FIELD)
        out["phi"] = out_g["phi"]
        out["vel"] = out_g["vel"]
        return out

    def cutcell_rhs(
        self, cut_data: np.ndarray, wpanels: np.ndarray, gamma: np.ndarray, wake: np.ndarray,
    ) -> np.ndarray:
        n3 = cut_data.shape[0]
        nb, nw = len(wpanels), len(wake)
        out = np.zeros(n3, dtype=np.float64)
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_cutcell_rhs_f32")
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
        cut_all = np.zeros((n3, 20), dtype=np.float64)
        cut_all[:, 9] = 1.0
        cut_all[:, 10] = 1.0
        out = np.zeros(n_pts, dtype=NP_VEC3)
        fault = ctypes.c_uint32(0)
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_interp_grid_vel_cut_f32")
        fn.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, Dims3I32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        fn(
            n_pts, n3, nx, ny, nz, nf,
            pts.ctypes.data, phi_r.ctypes.data, phi_top.ctypes.data, int(use_top), cut_all.ctypes.data,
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
        fn = self._fn(self.vlm_lay, "hydro__hullwave_vlm", "hw_vlm_wake_step_f32")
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
        y_edges = 0.5 * span * np.cos(th)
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
        eta = min(abs(2.0 * y / span), 0.985)
        return chord * math.sqrt(1.0 - eta * eta)

    def surf_pt(s_frac, y, c_loc):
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
    _, _, f_circ, _ = lib.forces(wpanels, gamma, np.zeros(nb), wake, u_ext, z3, z3, z3, RHO_W)
    return gamma, wake, f_circ


def theodorsen_C(k: float) -> complex:
    """Exact Theodorsen function C(k) = H1^(2)(k) / (H1^(2)(k) + i H0^(2)(k))."""
    try:
        from scipy.special import hankel2
        h1 = hankel2(1, k)
        h0 = hankel2(0, k)
        return complex(h1 / (h1 + 1j * h0))
    except ImportError:
        th = np.linspace(0.0, math.pi, 4096)
        j0 = float(_TRAPEZOID(np.cos(k * np.sin(th)), th) / math.pi)
        j1 = float(_TRAPEZOID(np.cos(th - k * np.sin(th)), th) / math.pi)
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


def make_multifoil_args(
    packed: dict,
    u_inf: float, alpha_inf: float, beta_inf: float,
    rho: float, nu_cst: float, g_acc: float, sigma_surf: float,
    core_eps: float, wake_len: float, image_mode: int, z_img: float,
    x_ref: float, z_ref: float,
):
    arrs = [
        packed["x_c4"],
        packed["y_c4"],
        packed["z_c4"],
        packed["chord"],
        packed["twist"],
        packed["camber"],
        packed["roll"],
        packed["thick"],
        packed["panel_st0"],
        packed["panel_strip"],
        packed["panel_surf"],
        packed["panel_up"],
        packed["panel_is_te"],
        packed["panel_e0"],
        packed["panel_e1"],
        packed["panel_e3"],
        packed["panel_s0"],
        packed["panel_s1"],
        packed["edge_panel"],
        packed["edge_kind"],
        packed["te_panel_idx"],
        packed["strip_st0"],
        np.array([u_inf], dtype=np.float64),
        np.array([alpha_inf], dtype=np.float64),
        np.array([beta_inf], dtype=np.float64),
        np.array([rho], dtype=np.float64),
        np.array([nu_cst], dtype=np.float64),
        np.array([g_acc], dtype=np.float64),
        np.array([sigma_surf], dtype=np.float64),
        np.array([core_eps], dtype=np.float64),
        np.array([wake_len], dtype=np.float64),
        np.array([image_mode], dtype=np.int32),
        np.array([z_img], dtype=np.float64),
        np.array([x_ref], dtype=np.float64),
        np.array([z_ref], dtype=np.float64),
    ]
    dims = {"NST": packed["NST"], "NB": packed["NB"], "NE": packed["NE"], "NSTR": packed["NSTR"]}
    return arrs, dims


def unpack_multifoil_vjp(v_out: np.ndarray, nst: int):
    n_geom = 8 * nst
    assert len(v_out) >= n_geom + 12, f"Unexpected multi-foil VJP output length {len(v_out)} for NST={nst}"
    grads = tuple(v_out[k * nst : (k + 1) * nst].copy() for k in range(8))
    g_scalars = v_out[-12:].copy()
    return grads, g_scalars


def eval_multifoil_and_vjp(
    runner: KernelRunner,
    packed: dict,
    u_inf: float, alpha_inf: float, beta_inf: float,
    rho: float, nu_cst: float, g_acc: float, sigma_surf: float,
    core_eps: float, wake_len: float, image_mode: int, z_img: float,
    x_ref: float, z_ref: float,
    cotangent=None,
    run_vjp_only: bool = False,
):
    arrs, dims = make_multifoil_args(
        packed, u_inf, alpha_inf, beta_inf, rho, nu_cst, g_acc, sigma_surf,
        core_eps, wake_len, image_mode, z_img, x_ref, z_ref,
    )
    metrics = None
    ms_p = 0.0
    if not run_vjp_only:
        out_p, ms_p, _, fp = runner.run("hw_vlm_grad_multifoil_f64", arrs, dims)
        assert fp == 0, f"Multi-foil primal kernel faulted: 0x{fp:x}"
        metrics = np.asarray(out_p, dtype=np.float64)
    if cotangent is None:
        return metrics, None, ms_p, 0.0
    cot = np.asarray(cotangent, dtype=np.float64)
    out_v, ms_v, _, fv = runner.run("hw_vlm_grad_multifoil_f64.vjp", arrs + [cot], dims)
    assert fv == 0, f"Multi-foil VJP kernel faulted: 0x{fv:x}"
    return metrics, unpack_multifoil_vjp(np.asarray(out_v, dtype=np.float64), packed["NST"]), ms_p, ms_v


def build_tfoil_craft_baseline():
    ns_m = 10
    y_m = np.linspace(-0.90, 0.90, ns_m + 1)
    eta_m = y_m / 0.90
    t_m = 0.020 * (1.0 - 0.55 * np.abs(eta_m))
    surf_main = {
        "surf_id": 0, "nc": 3,
        "x_c4": -0.05 * np.abs(y_m),
        "y_c4": y_m,
        "z_c4": np.full(ns_m + 1, -0.50),
        "chord": np.full(ns_m + 1, 0.16),
        "twist": np.radians(2.8 + 4.5 * (eta_m ** 2)),
        "camber": np.zeros(ns_m + 1),
        "roll": np.zeros(ns_m + 1),
        "thick": t_m,
    }

    ns_a = 6
    y_a = np.linspace(-0.40, 0.40, ns_a + 1)
    eta_a = y_a / 0.40
    t_a = 0.011 * (1.0 - 0.45 * np.abs(eta_a))
    surf_aft = {
        "surf_id": 1, "nc": 2,
        "x_c4": np.full(ns_a + 1, -2.20),
        "y_c4": y_a,
        "z_c4": np.full(ns_a + 1, -0.45),
        "chord": np.full(ns_a + 1, 0.12),
        "twist": np.full(ns_a + 1, math.radians(-1.5)),
        "camber": np.zeros(ns_a + 1),
        "roll": np.zeros(ns_a + 1),
        "thick": t_a,
    }

    ns_s = 4
    z_s = np.linspace(-0.495, -0.02, ns_s + 1)
    surf_strut = {
        "surf_id": 2, "nc": 2,
        "x_c4": np.zeros(ns_s + 1),
        "y_c4": np.zeros(ns_s + 1),
        "z_c4": z_s,
        "chord": np.full(ns_s + 1, 0.26),
        "twist": np.zeros(ns_s + 1),
        "camber": np.zeros(ns_s + 1),
        "roll": np.full(ns_s + 1, 0.5 * math.pi),
        "thick": np.full(ns_s + 1, 0.018),
    }
    return [surf_main, surf_aft, surf_strut]


def run_tfoil_codesign_opt(runner: KernelRunner, n_iters: int = 200):
    """Run constrained `@grad` co-design of the 3-surface T-foil craft and return full design dict."""
    u_inf = 18.0
    rho = 1025.0
    nu_cst = 1.19
    g_acc = 9.80665
    sigma_surf = (101325.0 - 2338.0) / (0.5 * rho * u_inf * u_inf)
    x_ref, z_ref = -0.28, -0.10

    surfaces = build_tfoil_craft_baseline()
    packed = pack_multifoil_surfaces(surfaces)
    sl_m = packed["surf_slices"][0]["st_slice"]
    sl_a = packed["surf_slices"][1]["st_slice"]
    sl_s = packed["surf_slices"][2]["st_slice"]

    m_init, _, _, _ = eval_multifoil_and_vjp(
        runner, packed, u_inf, 0.0, 0.0, rho, nu_cst, g_acc, sigma_surf,
        1e-3, 50.0, 1, 0.0, x_ref, z_ref,
    )
    l_target = float(m_init[0])
    dmy_min = 30000.0
    dtot_init = float(m_init[1] + m_init[2])
    mr_init = float(m_init[6])
    mr_cap = 0.85 * mr_init

    w_l = 1200.0 * dtot_init
    w_my = 400.0 * dtot_init
    w_st = 400.0 * dtot_init
    w_mr = 220.0 * dtot_init
    w_cv = 2.0e6

    chord = packed["chord"].copy()
    twist = packed["twist"].copy()
    camber = packed["camber"].copy()
    baseline_state = {
        "chord": chord.copy(), "twist": twist.copy(), "camber": camber.copy(),
        "metrics": m_init.copy(),
    }

    def eval_obj_and_grad(c_v, tw_v, cam_v):
        pk = dict(packed)
        pk["chord"] = c_v; pk["twist"] = tw_v; pk["camber"] = cam_v
        mv = eval_multifoil_and_vjp(
            runner, pk, u_inf, 0.0, 0.0, rho, nu_cst, g_acc, sigma_surf,
            1e-3, 50.0, 1, 0.0, x_ref, z_ref,
        )[0]
        lift, di, dv, _, my, dmy, mr, cav, _ = [float(x) for x in mv]
        el_l = (lift - l_target) / l_target
        el_my = my / (0.5 * l_target)
        el_st = max(0.0, (dmy_min - dmy) / dmy_min)
        el_mr = max(0.0, (mr - mr_cap) / mr_init)
        cot = np.array([
            2.0 * w_l * el_l / l_target,
            1.0,
            1.0,
            0.0,
            2.0 * w_my * el_my / (0.5 * l_target),
            -2.0 * w_st * el_st / dmy_min,
            2.0 * w_mr * el_mr / mr_init,
            w_cv,
            0.0,
        ], dtype=np.float64)
        _, (gg, _), _, _ = eval_multifoil_and_vjp(
            runner, pk, u_inf, 0.0, 0.0, rho, nu_cst, g_acc, sigma_surf,
            1e-3, 50.0, 1, 0.0, x_ref, z_ref, cotangent=cot, run_vjp_only=True,
        )
        gc, gtw, gcam = gg[3].copy(), gg[4].copy(), gg[5].copy()

        reg = 0.0
        for sl, w_c, w_t, w_m in ((sl_m, 20.0, 10.0, 300.0), (sl_a, 12.0, 8.0, 180.0)):
            for arr, g_arr, w_r in ((c_v, gc, w_c), (tw_v, gtw, w_t), (cam_v, gcam, w_m)):
                sub = arr[sl]
                d2 = sub[:-2] - 2.0 * sub[1:-1] + sub[2:]
                reg += w_r * float(np.sum(d2 * d2))
                g_sub = g_arr[sl]
                g_sub[:-2] += 2.0 * w_r * d2
                g_sub[1:-1] -= 4.0 * w_r * d2
                g_sub[2:] += 2.0 * w_r * d2
            gc[sl] = 0.5 * (gc[sl] + gc[sl][::-1])
            gtw[sl] = 0.5 * (gtw[sl] + gtw[sl][::-1])
            gcam[sl] = 0.5 * (gcam[sl] + gcam[sl][::-1])

        sub_s = c_v[sl_s]
        d2s = sub_s[:-2] - 2.0 * sub_s[1:-1] + sub_s[2:]
        reg += 12.0 * float(np.sum(d2s * d2s))
        g_s = gc[sl_s]
        g_s[:-2] += 24.0 * d2s
        g_s[1:-1] -= 48.0 * d2s
        g_s[2:] += 24.0 * d2s
        gtw[sl_s] = 0.0
        gcam[sl_s] = 0.0

        loss = (di + dv) + w_l * el_l**2 + w_my * el_my**2 + w_st * el_st**2 + w_mr * el_mr**2 + w_cv * cav + reg
        return loss, mv, gc, gtw, gcam

    nst = packed["NST"]
    m_c, v_c = np.zeros(nst), np.zeros(nst)
    m_t, v_t = np.zeros(nst), np.zeros(nst)
    m_m, v_m = np.zeros(nst), np.zeros(nst)
    beta1, beta2 = 0.85, 0.99
    best_loss = float("inf")
    best_state = (chord.copy(), twist.copy(), camber.copy(), m_init.copy())
    t0 = time.perf_counter()
    for it in range(1, n_iters + 1):
        loss_it, mv_it, gc, gtw, gcam = eval_obj_and_grad(chord, twist, camber)
        if loss_it < best_loss:
            best_loss = loss_it
            best_state = (chord.copy(), twist.copy(), camber.copy(), mv_it.copy())
        lr_scale = 1.0 if it <= 110 else 0.40
        for arr, g, ma, va, lr in (
            (chord, gc, m_c, v_c, 0.0030 * lr_scale),
            (twist, gtw, m_t, v_t, 0.0040 * lr_scale),
            (camber, gcam, m_m, v_m, 0.0018 * lr_scale),
        ):
            ma[:] = beta1 * ma + (1.0 - beta1) * g
            va[:] = beta2 * va + (1.0 - beta2) * (g * g)
            m_hat = ma / (1.0 - beta1 ** it)
            v_hat = va / (1.0 - beta2 ** it)
            arr[:] -= lr * m_hat / (np.sqrt(v_hat) + 1e-12)
        chord[sl_m] = np.clip(chord[sl_m], np.maximum(0.08, packed["thick"][sl_m] / 0.16), 0.26)
        chord[sl_a] = np.clip(chord[sl_a], np.maximum(0.06, packed["thick"][sl_a] / 0.16), 0.18)
        chord[sl_s] = np.clip(chord[sl_s], np.maximum(0.13, packed["thick"][sl_s] / 0.14), 0.28)
        twist[sl_m] = np.clip(twist[sl_m], math.radians(-3.0), math.radians(8.0))
        twist[sl_a] = np.clip(twist[sl_a], math.radians(-5.0), math.radians(6.0))
        camber[sl_m] = np.clip(camber[sl_m], 0.0, 0.05)
        camber[sl_a] = np.clip(camber[sl_a], -0.03, 0.04)

    loss_fin, mv_fin, _, _, _ = eval_obj_and_grad(chord, twist, camber)
    if loss_fin < best_loss:
        best_state = (chord.copy(), twist.copy(), camber.copy(), mv_fin.copy())
    elapsed = time.perf_counter() - t0
    opt_packed = dict(packed)
    opt_packed["chord"], opt_packed["twist"], opt_packed["camber"], m_opt = best_state
    return {
        "u_inf": u_inf, "rho": rho, "nu_cst": nu_cst, "g_acc": g_acc,
        "sigma_surf": sigma_surf, "x_ref": x_ref, "z_ref": z_ref,
        "l_target": l_target, "dmy_min": dmy_min, "mr_cap": mr_cap,
        "elapsed_s": elapsed, "n_iters": n_iters,
        "packed_init": packed, "packed_opt": opt_packed,
        "metrics_init": m_init, "metrics_opt": m_opt,
        "baseline_state": baseline_state,
    }
