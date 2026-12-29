#!/usr/bin/env python3
"""
Phase 2 (M2) Free-Surface Rankine BEM & Coupled Sinkage-Trim Equilibrium
Literature Validation Suite (`lam_rankine/rankine.lay` + `lam_hydro/hydrostatics.lay`).

Validates compiled Laminate v2 C99 (and optional live Apple Silicon Metal GPU `df64`)
kernels against public towing-tank & analytical benchmarks recorded in
`validation/baselines.json` (`future_phase_gates.M2_rankine_fs`) and
`validation/literature/*.json`:

  [kelvin]   M2-1. Lord Kelvin (1887) 3D ship-wave dispersion & bow/midship signature
                   (Wigley L=4m, Fn=0.289 & 0.354 -> lambda_sim vs 2*pi*U^2/g <= 3%)
  [wigley]   M2-2. Kajitani et al. (1983) / 17th ITTC Wigley wave resistance Cw(Fn)
                   (L=2.5m, L/B=10, B/T=1.6 across Fn=0.250..0.408)
  [duncan]   M2-3. Lamb (1932) / Duncan (1983) submerged hydrofoil trailing wave train
                   (NACA0012 at h/c=1.034, U=0.80 m/s -> dispersion & wave amplitude)
  [npl4b]    M2-4. Southampton NPL 4b Catamaran interference tau(S/L) at Fn=0.50
                   (Molland, Wellicome & Couser 1994, Report 71; tunnel + outer FS blocks)
  [athena]   M2-5. R/V Athena Model 5365 (Jenkins 1984) hydrostatics (`m2_hull_equilibrium`)
                   + Rankine resistance, wave profile, & bow-up trim transition
  [series64] M2-6. Series 64 Model 5s (Wellicome et al. 1999, Report 106) coupled 2-DOF
                   sinkage-trim equilibrium (`m2_hull_equilibrium` + `r5_rankine_equilibrium`)

Usage:
  python3 scripts/validate_rankine_m2.py                  # C99 64-bit oracle
  python3 scripts/validate_rankine_m2.py --backend metal  # C99 + Metal df64 parity check
  python3 scripts/validate_rankine_m2.py --only kelvin,wigley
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cli import find_lam_bin
from lam_sim import compile_kernel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL_DIR = os.path.join(ROOT, "validation")
LIT_DIR = os.path.join(VAL_DIR, "literature")


# =============================================================================
# Binary float64 I/O & Compiled Kernel Runner
# =============================================================================

def write_f64(path: str, vals: list[float]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(vals)}d", *vals))


def read_f64(path: str) -> list[float]:
    data = open(path, "rb").read()
    n = len(data) // 8
    return list(struct.unpack(f"<{n}d", data))


def require_no_fault(flt: int, ctx: str) -> None:
    if flt != 0:
        raise RuntimeError(f"{ctx} reported non-zero fault=0x{flt:x}")


def parse_fault(stdout: str, stderr: str, ctx: str) -> int:
    m = re.search(r"fault=0x([0-9a-fA-F]+)", stdout)
    if m is None:
        raise RuntimeError(
            f"Missing fault=0x... line in runner output for {ctx}.\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        )
    return int(m.group(1), 16)


class KernelCache:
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
        dims: dict[str, int],
        backend: str = "c",
    ) -> tuple[list[float], int, float]:
        kdir = self.get(corpus_rel, entry)
        in_bin = os.path.join(kdir, "in.bin")
        out_bin = os.path.join(kdir, "out.bin")
        write_f64(in_bin, vals)
        bin_name = "bench_metal" if backend == "metal" else "bench_c"
        cmd = [os.path.join(kdir, bin_name), in_bin, out_bin, "1"]
        for k, v in dims.items():
            cmd.append(f"{k}={v}")
        t0 = time.perf_counter()
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        flt = parse_fault(res.stdout, res.stderr, f"{corpus_rel}:{entry} ({backend})")
        return read_f64(out_bin), flt, dt_ms


# =============================================================================
# Hull Meshing, Free-Surface Grid & Packing Helpers (matching Chine)
# =============================================================================

def smooth1d(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    ker = [0.0625, 0.25, 0.375, 0.25, 0.0625]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        acc = 0.0
        for k in range(5):
            idx = min(max(i + k - 2, 0), n - 1)
            acc += ker[k] * arr[idx]
        out[i] = acc
    return out


def make_panel_geom(p0, p1, p2, p3):
    p0, p1, p2, p3 = [np.asarray(p, dtype=np.float64) for p in (p0, p1, p2, p3)]
    cent = 0.25 * (p0 + p1 + p2 + p3)
    d1 = p2 - p0
    d2 = p3 - p1
    n_raw = np.cross(d1, d2)
    n_len = float(np.linalg.norm(n_raw))
    area = 0.5 * n_len
    norm = n_raw / max(n_len, 1e-24)
    diag = max(float(np.linalg.norm(d1)), float(np.linalg.norm(d2)))
    return {
        "p0": p0, "p1": p1, "p2": p2, "p3": p3,
        "cent": cent, "norm": norm, "area": area, "diag": diag,
    }


def build_body_grad_stencils(panels, nu: int, nv: int):
    stencils = []
    for iu in range(nu):
        for iv in range(nv):
            idx = iu * nv + iv
            p = panels[idx]
            n = p["norm"]
            e_u = 0.5 * ((p["p2"] + p["p3"]) - (p["p0"] + p["p1"]))
            e_u = e_u - float(np.dot(e_u, n)) * n
            lu = float(np.linalg.norm(e_u))
            t_u = e_u / max(lu, 1e-18)
            e_v = 0.5 * ((p["p1"] + p["p2"]) - (p["p0"] + p["p3"]))
            e_v = e_v - float(np.dot(e_v, n)) * n
            e_v = e_v - float(np.dot(e_v, t_u)) * t_u
            lv = float(np.linalg.norm(e_v))
            t_v = e_v / max(lv, 1e-18)

            def fd_weights(k, n_k, stride, t_dir):
                if n_k <= 1:
                    return idx, 0.0, idx, 0.0, idx, 0.0
                if k == 0:
                    im, i0, ip = idx, idx, idx + stride
                    ds = float(np.dot(panels[ip]["cent"] - panels[i0]["cent"], t_dir))
                    if abs(ds) < 1e-12:
                        return idx, 0.0, idx, 0.0, idx, 0.0
                    return im, 0.0, i0, -1.0 / ds, ip, 1.0 / ds
                if k == n_k - 1:
                    im, i0, ip = idx - stride, idx, idx
                    ds = float(np.dot(panels[i0]["cent"] - panels[im]["cent"], t_dir))
                    if abs(ds) < 1e-12:
                        return idx, 0.0, idx, 0.0, idx, 0.0
                    return im, -1.0 / ds, i0, 1.0 / ds, ip, 0.0
                im, i0, ip = idx - stride, idx, idx + stride
                hm = float(np.dot(panels[i0]["cent"] - panels[im]["cent"], t_dir))
                hp = float(np.dot(panels[ip]["cent"] - panels[i0]["cent"], t_dir))
                if abs(hm) < 1e-12 or abs(hp) < 1e-12 or abs(hm + hp) < 1e-12:
                    return idx, 0.0, idx, 0.0, idx, 0.0
                wm = -hp / (hm * (hm + hp))
                w0 = (hp - hm) / (hm * hp)
                wp = hm / (hp * (hm + hp))
                return im, wm, i0, w0, ip, wp

            ium, wum, iu0, wu0, iup, wup = fd_weights(iu, nu, nv, t_u)
            ivm, wvm, iv0, wv0, ivp, wvp = fd_weights(iv, nv, 1, t_v)
            stencils.append({
                "tU": t_u, "iUm": ium, "wUm": wum, "iU0": iu0, "wU0": wu0, "iUp": iup, "wUp": wup,
                "tV": t_v, "iVm": ivm, "wVm": wvm, "iV0": iv0, "wV0": wv0, "iVp": ivp, "wVp": wvp,
                "activeWeight": 1.0,
            })
    return stencils


def build_wigley_panels(L: float, B: float, T: float, nu: int, nv: int, y_offset: float = 0.0, full_demihull: bool = False):
    """Build cosine-clustered Wigley hull panels with outward normals (x in [-L/2, +L/2], z in [-T, 0])."""
    theta_u = np.linspace(0.0, math.pi, nu + 1)
    u_nodes = 0.5 * (1.0 - np.cos(theta_u))
    x_nodes = -0.5 * L + L * u_nodes
    z_nodes = np.linspace(-T, 0.0, nv + 1)

    def y_of(x, z):
        xi = 2.0 * x / L
        zeta = z / T
        return 0.5 * B * max(0.0, 1.0 - xi * xi) * max(0.0, 1.0 - zeta * zeta)

    panels = []
    # Starboard side (y >= y_offset), outward normal points +y
    for iu in range(nu):
        for iv in range(nv):
            p0 = np.array([x_nodes[iu],     y_offset + y_of(x_nodes[iu],     z_nodes[iv]),     z_nodes[iv]])
            p1 = np.array([x_nodes[iu],     y_offset + y_of(x_nodes[iu],     z_nodes[iv + 1]), z_nodes[iv + 1]])
            p2 = np.array([x_nodes[iu + 1], y_offset + y_of(x_nodes[iu + 1], z_nodes[iv + 1]), z_nodes[iv + 1]])
            p3 = np.array([x_nodes[iu + 1], y_offset + y_of(x_nodes[iu + 1], z_nodes[iv]),     z_nodes[iv]])
            panels.append(make_panel_geom(p0, p1, p2, p3))
    stencils = build_body_grad_stencils(panels, nu, nv)

    if full_demihull:
        # Inboard side of catamaran demihull (y <= y_offset), outward normal points -y.
        # Keep p0..p3 oriented so u=(p2+p3)-(p0+p1) is along -x (parallel to iu) and v=(p1+p2)-(p0+p3) is along +z (parallel to iv)!
        in_panels = []
        for iu in range(nu):
            for iv in range(nv):
                p0 = np.array([x_nodes[iu + 1], y_offset - y_of(x_nodes[iu + 1], z_nodes[iv]),     z_nodes[iv]])
                p1 = np.array([x_nodes[iu + 1], y_offset - y_of(x_nodes[iu + 1], z_nodes[iv + 1]), z_nodes[iv + 1]])
                p2 = np.array([x_nodes[iu],     y_offset - y_of(x_nodes[iu],     z_nodes[iv + 1]), z_nodes[iv + 1]])
                p3 = np.array([x_nodes[iu],     y_offset - y_of(x_nodes[iu],     z_nodes[iv]),     z_nodes[iv]])
                in_panels.append(make_panel_geom(p0, p1, p2, p3))
        in_stencils = build_body_grad_stencils(in_panels, nu, nv)
        off = len(panels)
        for gs in in_stencils:
            for k in ("iUm", "iU0", "iUp", "iVm", "iV0", "iVp"):
                gs[k] += off
        panels.extend(in_panels)
        stencils.extend(in_stencils)

    wl_x = x_nodes
    wl_y_out = np.array([y_offset + y_of(x, 0.0) for x in x_nodes])
    wl_y_in = np.array([y_offset - y_of(x, 0.0) for x in x_nodes])
    return panels, stencils, wl_x, wl_y_out, wl_y_in


def build_offset_hull_panels(stations, levels, half_breadths, nu: int, nv: int, y_offset: float = 0.0, full_demihull: bool = False):
    """Build structured hull panels below z=0 from offset table (stations_m, levels_m, half_breadths_m)."""
    st = np.asarray(stations, dtype=np.float64)
    lv = np.asarray(levels, dtype=np.float64)
    hb = np.asarray(half_breadths, dtype=np.float64)
    x0, x1 = float(st[0]), float(st[-1])
    z_keel = float(lv[0])
    # Interpolate half-breadth y(x, z) bilinearly
    def y_of(x, z):
        ix = int(np.searchsorted(st, x)) - 1
        ix = min(max(ix, 0), len(st) - 2)
        tx = (x - st[ix]) / max(st[ix + 1] - st[ix], 1e-12)
        tx = min(max(tx, 0.0), 1.0)
        iz = int(np.searchsorted(lv, z)) - 1
        iz = min(max(iz, 0), len(lv) - 2)
        tz = (z - lv[iz]) / max(lv[iz + 1] - lv[iz], 1e-12)
        tz = min(max(tz, 0.0), 1.0)
        y00, y01 = hb[ix, iz], hb[ix, iz + 1]
        y10, y11 = hb[ix + 1, iz], hb[ix + 1, iz + 1]
        return float((1 - tx) * ((1 - tz) * y00 + tz * y01) + tx * ((1 - tz) * y10 + tz * y11))

    theta_u = np.linspace(0.0, math.pi, nu + 1)
    u_nodes = 0.5 * (1.0 - np.cos(theta_u))
    x_nodes = x0 + (x1 - x0) * u_nodes
    z_nodes = np.linspace(z_keel, 0.0, nv + 1)

    panels = []
    for iu in range(nu):
        for iv in range(nv):
            p0 = np.array([x_nodes[iu],     y_offset + y_of(x_nodes[iu],     z_nodes[iv]),     z_nodes[iv]])
            p1 = np.array([x_nodes[iu],     y_offset + y_of(x_nodes[iu],     z_nodes[iv + 1]), z_nodes[iv + 1]])
            p2 = np.array([x_nodes[iu + 1], y_offset + y_of(x_nodes[iu + 1], z_nodes[iv + 1]), z_nodes[iv + 1]])
            p3 = np.array([x_nodes[iu + 1], y_offset + y_of(x_nodes[iu + 1], z_nodes[iv]),     z_nodes[iv]])
            panels.append(make_panel_geom(p0, p1, p2, p3))
    stencils = build_body_grad_stencils(panels, nu, nv)

    if full_demihull:
        in_panels = []
        for iu in range(nu):
            for iv in range(nv):
                p0 = np.array([x_nodes[iu + 1], y_offset - y_of(x_nodes[iu + 1], z_nodes[iv]),     z_nodes[iv]])
                p1 = np.array([x_nodes[iu + 1], y_offset - y_of(x_nodes[iu + 1], z_nodes[iv + 1]), z_nodes[iv + 1]])
                p2 = np.array([x_nodes[iu],     y_offset - y_of(x_nodes[iu],     z_nodes[iv + 1]), z_nodes[iv + 1]])
                p3 = np.array([x_nodes[iu],     y_offset - y_of(x_nodes[iu],     z_nodes[iv]),     z_nodes[iv]])
                in_panels.append(make_panel_geom(p0, p1, p2, p3))
        in_stencils = build_body_grad_stencils(in_panels, nu, nv)
        off = len(panels)
        for gs in in_stencils:
            for k in ("iUm", "iU0", "iUp", "iVm", "iV0", "iVp"):
                gs[k] += off
        panels.extend(in_panels)
        stencils.extend(in_stencils)

    wl_x = x_nodes
    wl_y_out = np.array([y_offset + y_of(x, 0.0) for x in x_nodes])
    wl_y_in = np.array([y_offset - y_of(x, 0.0) for x in x_nodes])
    return panels, stencils, wl_x, wl_y_out, wl_y_in


def build_fs_block(x_nodes, y_nodes, surface_z: float, damp_1d):
    nx = len(x_nodes) - 1
    ny = len(y_nodes[0]) - 1
    fs_panels = []
    y_grid = []
    damp_w = []
    for i in range(nx):
        for j in range(ny):
            # Flip winding so normal is +z
            p0 = np.array([x_nodes[i],     y_nodes[i, j],     surface_z])
            p1 = np.array([x_nodes[i + 1], y_nodes[i + 1, j], surface_z])
            p2 = np.array([x_nodes[i + 1], y_nodes[i + 1, j + 1], surface_z])
            p3 = np.array([x_nodes[i],     y_nodes[i, j + 1], surface_z])
            pg = make_panel_geom(p0, p1, p2, p3)
            m_fore = 0.5 * (p0 + p3)
            m_aft = 0.5 * (p1 + p2)
            pg["colloc"] = 0.72 * m_fore + 0.28 * m_aft
            fs_panels.append(pg)
            y_grid.append(float(pg["cent"][1]))
            damp_w.append(float(damp_1d[j]))
    return fs_panels, y_grid, damp_w, float((x_nodes[-1] - x_nodes[0]) / nx)


def build_monohull_fs_grid(wl_x, wl_y_out, L: float, max_hb: float, nx: int, ny: int, surface_z: float = 0.0, aft_mult: float = 0.90):
    x_bow, x_stern = float(wl_x[0]), float(wl_x[-1])
    x_nodes = np.linspace(x_bow - 0.40 * L, x_stern + aft_mult * L, nx + 1)
    y_base = np.interp(x_nodes, wl_x, wl_y_out, left=0.0, right=0.0)
    sm_base = smooth1d(y_base)
    gap = max(0.02 * max_hb, 0.0014 * L)
    y_in = np.maximum(sm_base, y_base) + gap
    eta_nodes = np.linspace(0.0, 1.0, ny + 1)
    eta_c = 0.5 * (eta_nodes[:-1] + eta_nodes[1:])
    damp_1d = [2.0 * ((ec - 0.72) / 0.28) ** 2 if ec > 0.72 else 0.0 for ec in eta_c]
    y_nodes = np.zeros((nx + 1, ny + 1), dtype=np.float64)
    for i in range(nx + 1):
        for j in range(ny + 1):
            e = eta_nodes[j]
            y_nodes[i, j] = y_in[i] + (1.20 * L) * (0.15 * e + 0.85 * e * e)
    fs_panels, y_grid, damp_w, dx = build_fs_block(x_nodes, y_nodes, surface_z, damp_1d)
    return fs_panels, [(nx, ny, dx, y_grid, damp_w, False)]


def build_catamaran_fs_grid(wl_x, wl_y_in, wl_y_out, L: float, max_hb: float, spacing: float, nx: int, ny: int, surface_z: float = 0.0):
    x_bow, x_stern = float(wl_x[0]), float(wl_x[-1])
    y_center = 0.5 * spacing
    x_nodes = np.linspace(x_bow - 0.40 * L, x_stern + 0.90 * L, nx + 1)
    y_in_base = np.interp(x_nodes, wl_x, wl_y_in, left=y_center, right=y_center)
    y_out_base = np.interp(x_nodes, wl_x, wl_y_out, left=y_center, right=y_center)
    gap_cat = max(0.07 * max_hb, 0.006 * L)

    # Tunnel block (centerlineSym = True)
    sm_in = smooth1d(smooth1d(y_in_base))
    y_in_env = np.minimum(sm_in, y_in_base)
    gap_tun = np.minimum(gap_cat, 0.28 * np.maximum(y_in_env, 1e-3))
    y_tun_hi = np.maximum(y_in_env - gap_tun, 0.08 * y_center)
    ny_tun = max(4, ny // 2)
    eta_tun = np.linspace(0.0, 1.0, ny_tun + 1)
    y_nodes_tun = np.zeros((nx + 1, ny_tun + 1), dtype=np.float64)
    for i in range(nx + 1):
        for j in range(ny_tun + 1):
            y_nodes_tun[i, j] = y_tun_hi[i] * eta_tun[j]
    fs_tun, yg_tun, dw_tun, dx = build_fs_block(x_nodes, y_nodes_tun, surface_z, [0.0] * ny_tun)

    # Outer block (centerlineSym = False)
    sm_out = smooth1d(smooth1d(y_out_base))
    y_out_lo = np.maximum(sm_out, y_out_base) + gap_cat
    eta_nodes = np.linspace(0.0, 1.0, ny + 1)
    eta_c = 0.5 * (eta_nodes[:-1] + eta_nodes[1:])
    damp_1d = [2.0 * ((ec - 0.72) / 0.28) ** 2 if ec > 0.72 else 0.0 for ec in eta_c]
    y_nodes_out = np.zeros((nx + 1, ny + 1), dtype=np.float64)
    for i in range(nx + 1):
        for j in range(ny + 1):
            e = eta_nodes[j]
            y_nodes_out[i, j] = y_out_lo[i] + (1.20 * L) * (0.15 * e + 0.85 * e * e)
    fs_out, yg_out, dw_out, _ = build_fs_block(x_nodes, y_nodes_out, surface_z, damp_1d)

    return fs_tun + fs_out, [
        (nx, ny_tun, dx, yg_tun, dw_tun, True),
        (nx, ny, dx, yg_out, dw_out, False),
    ]


def build_dawson_rows_via_kernel(kcache: KernelCache, blocks, u_inf: float, grav: float, backend: str = "c"):
    """Build multi-block DawsonRow list by invoking compiled `r2_build_dawson_block` on each FS block."""
    rows = []
    offset = 0
    for nx, ny, dx, y_grid, damp_w, cl_sym in blocks:
        nf_b = nx * ny
        vals = list(y_grid) + list(damp_w) + [float(nx), float(ny), float(dx), float(u_inf), float(grav), 1.0 if cl_sym else 0.0]
        out, flt, _ = kcache.run("archive/lam_rankine/rankine.lay", "r2_build_dawson_block", vals, {"NF": nf_b}, backend=backend)
        require_no_fault(flt, "r2_build_dawson_block")
        for k in range(nf_b):
            b = out[12 * k : 12 * (k + 1)]
            rows.append((
                int(round(b[0])) + offset, b[1],
                int(round(b[2])) + offset, b[3],
                int(round(b[4])) + offset, b[5],
                int(round(b[6])) + offset, b[7],
                int(round(b[8])) + offset, b[9],
                int(round(b[10])) + offset, b[11],
            ))
        offset += nf_b
    return rows


def build_waterline_segs(body_panels, fs_panels, nu: int, nv: int, y_sym: bool, full_demihull: bool = False):
    fs_cents = np.array([f["cent"] for f in fs_panels], dtype=np.float64)
    sym_mult = 2.0 if y_sym else 1.0
    segs = []
    sides = [0, nu * nv] if full_demihull else [0]
    for base_off in sides:
        for iu in range(nu):
            p = body_panels[base_off + iu * nv + (nv - 1)]
            # Waterline top edge is p1 -> p2 on both starboard and inboard sides
            edge = p["p2"] - p["p1"]
            mid = 0.5 * (p["p1"] + p["p2"])
            ds = float(np.linalg.norm(edge[:2]))
            nx_ds = sym_mult * float(p["norm"][0]) * ds
            d2 = np.sum((fs_cents[:, :2] - mid[:2]) ** 2, axis=1)
            order = np.argsort(d2)
            i0, i1 = int(order[0]), int(order[1]) if len(order) > 1 else int(order[0])
            w0 = 1.0 / max(math.sqrt(float(d2[i0])), 1e-6)
            w1 = 1.0 / max(math.sqrt(float(d2[i1])), 1e-6)
            sw = w0 + w1
            segs.append((i0, w0 / sw, i1, w1 / sw, nx_ds))
    return segs


def pack_rankine_panel(p) -> list[float]:
    return (
        list(p["p0"]) + list(p["p1"]) + list(p["p2"]) + list(p["p3"])
        + list(p["cent"]) + list(p["norm"]) + [float(p["area"]), float(p["diag"])]
    )


def pack_fs_panel(f) -> list[float]:
    return (
        list(f["p0"]) + list(f["p1"]) + list(f["p2"]) + list(f["p3"])
        + list(f["colloc"]) + list(f["cent"]) + list(f["norm"]) + [float(f["area"]), float(f["diag"])]
    )


def pack_grad_st(gs) -> list[float]:
    return (
        list(gs["tU"])
        + [float(gs["iUm"]), float(gs["wUm"]), float(gs["iU0"]), float(gs["wU0"]), float(gs["iUp"]), float(gs["wUp"])]
        + list(gs["tV"])
        + [float(gs["iVm"]), float(gs["wVm"]), float(gs["iV0"]), float(gs["wV0"]), float(gs["iVp"]), float(gs["wVp"])]
        + [float(gs["activeWeight"])]
    )


def pack_dawson(d) -> list[float]:
    return [float(x) for x in d]


def pack_wl_seg(s) -> list[float]:
    return [float(x) for x in s]


def ittc57_cf(re_l: float) -> float:
    return 0.075 / ((math.log10(max(re_l, 1e4)) - 2.0) ** 2)


def pack_offset_hull_for_lam_hydro(stations, levels, half_breadths, n_stations: int = 31):
    """Build runtime-[S] 8-vertex closed half-section station tuples for `lam_hydro` (`m1_hull_hydro_bml` / `m2_hull_equilibrium`)."""
    st = np.asarray(stations, dtype=np.float64)
    lv = np.asarray(levels, dtype=np.float64)
    hb = np.asarray(half_breadths, dtype=np.float64)
    # Sample stations uniformly (strictly increasing)
    idxs = np.unique(np.linspace(0, len(st) - 1, n_stations).round().astype(int))
    # Pick 4 z-levels with 3 submerged levels below z=0 (keel, bilge, near-WL) + deck for accurate Cb (<1%)
    sub_idxs = [i for i, z in enumerate(lv) if z <= 1e-9]
    z_idxs = [sub_idxs[0], sub_idxs[len(sub_idxs) // 3], sub_idxs[(2 * len(sub_idxs)) // 3], len(lv) - 1]
    vals = []
    for ix in idxs:
        x = float(st[ix])
        vals.append(x)
        # 8-vertex CCW section: 4 port (-y) going down from deck to keel, 4 starboard (+y) going up from keel to deck
        pts = []
        for iz in reversed(z_idxs):
            pts.append((-float(hb[ix, iz]), float(lv[iz])))
        for iz in z_idxs:
            pts.append((float(hb[ix, iz]), float(lv[iz])))
        for y, z in pts:
            vals.extend([y, z])
    return vals, len(idxs)


# =============================================================================
# M2 Validation Benchmarks
# =============================================================================

def run_kelvin_benchmark(
    kcache: KernelCache, m2_gates: dict, reg_bounds: dict, g2_tol: float, backend: str
) -> tuple[bool, list[str], list[str], list[str]]:
    gate_lam = float(m2_gates["kelvin_wavelength_rel"])
    reg_lam = reg_bounds["kelvin_wavelength_rel_max"]
    print(f"\n=== M2-1: Lord Kelvin (1887) 3D Ship-Wave Dispersion & Wake Pattern (Wigley L=4m, gate <= {gate_lam:.1%}) ===")
    rho, g, L, B, T = 1000.0, 9.80665, 4.0, 0.40, 0.25
    nu, nv, nx, ny = 28, 8, 72, 12
    body, _, wl_x, wl_y_out, _ = build_wigley_panels(L, B, T, nu, nv)
    fs_panels, blocks = build_monohull_fs_grid(wl_x, wl_y_out, L, 0.5 * B, nx, ny, aft_mult=1.50)
    nb, nf = len(body), len(fs_panels)
    m_tot = nb + nf
    cidx = [float(i) for i in range(m_tot)]
    body_flat = [x for p in body for x in pack_rankine_panel(p)]
    fs_flat = [x for f in fs_panels for x in pack_fs_panel(f)]

    ok = True
    notes: list[str] = []
    failures: list[str] = []
    regressions: list[str] = []
    print("  Fn    | lambda_Ex [m] | lambda_Sim [m] | RelErr | z_bow [mm] | z_mid [mm] | Status | Time [ms]")
    for fn in (0.289, 0.354):
        u = fn * math.sqrt(g * L)
        lam_ex = 2.0 * math.pi * u * u / g
        daw = build_dawson_rows_via_kernel(kcache, blocks, u, g, backend="c")
        daw_flat = [x for d in daw for x in pack_dawson(d)]
        vals = body_flat + fs_flat + daw_flat + cidx + [u, g, 0.0, 1.0]
        out, flt, dt_ms = kcache.run("archive/lam_rankine/rankine.lay", "r3_rankine_fs_solve", vals, {"NB": nb, "NF": nf, "M": m_tot}, backend="c")
        require_no_fault(flt, f"M2-1 r3_rankine_fs_solve Fn={fn:.3f}")
        zeta = out[nb + nf : nb + 2 * nf]

        x_cl = [float(fs_panels[i * ny]["cent"][0]) for i in range(nx)]
        z_cl = [zeta[i * ny] for i in range(nx)]
        z_bow = max(z_cl[i] for i in range(nx) if -0.55 * L <= x_cl[i] <= -0.25 * L)
        z_mid = min(z_cl[i] for i in range(nx) if -0.20 * L <= x_cl[i] <= 0.20 * L)

        wake_x = [x_cl[i] for i in range(nx) if x_cl[i] > 0.50 * L]
        wake_z = [z_cl[i] for i in range(nx) if x_cl[i] > 0.50 * L]
        zc = []
        for k in range(1, len(wake_x)):
            z0, z1 = wake_z[k - 1], wake_z[k]
            if (z0 <= 0.0 < z1) or (z0 >= 0.0 > z1):
                frac = abs(z0) / max(abs(z0) + abs(z1), 1e-18)
                zc.append(wake_x[k - 1] + frac * (wake_x[k] - wake_x[k - 1]))
        if len(zc) >= 3:
            lam_sim = float(np.mean([zc[k] - zc[k - 2] for k in range(2, len(zc))]))
        elif len(zc) == 2:
            lam_sim = 2.0 * (zc[1] - zc[0])
        else:
            lam_sim = 0.0
        rel = abs(lam_sim - lam_ex) / lam_ex
        reg_max = float(reg_lam[f"{fn:.3f}"])
        reg_ok = (z_bow > 0.0) and (z_mid < 0.0) and (rel <= reg_max)
        pt_ok = (z_bow > 0.0) and (z_mid < 0.0) and (rel <= gate_lam)
        status = "PASS" if pt_ok else ("REGR" if not reg_ok else "GAP")
        print(f"  {fn:.3f} | {lam_ex:13.4f} | {lam_sim:14.4f} | {rel:6.2%} | {z_bow*1e3:+10.2f} | {z_mid*1e3:+10.2f} | {status:6s} | {dt_ms:8.1f}")
        notes.append(f"[{status}] Kelvin Fn={fn:.3f}: lambda={lam_sim:.4f}m vs {lam_ex:.4f}m ({rel:.2%}, gate <= {gate_lam:.1%}, reg <= {reg_max:.1%}), z_bow={z_bow*1e3:+.2f}mm")
        if not reg_ok:
            regressions.append(f"M2-1 Kelvin Fn={fn:.3f}: lambda rel_err={rel:.2%} > reg_bound {reg_max:.1%} (or bow/mid sign)")
        if not pt_ok:
            ok = False
            failures.append(f"M2-1 Kelvin Fn={fn:.3f}: lambda rel_err={rel:.2%} > {gate_lam:.1%} (or bow/mid sign)")

        if backend == "metal" and fn == 0.289:
            out_m, flt_m, dt_m = kcache.run("archive/lam_rankine/rankine.lay", "r3_rankine_fs_solve", vals, {"NB": nb, "NF": nf, "M": m_tot}, backend="metal")
            require_no_fault(flt_m, "M2-1 r3_rankine_fs_solve Metal Fn=0.289")
            max_diff = max(abs(a - b) for a, b in zip(out, out_m)) / max(max(abs(a) for a in out), 1e-12)
            par_ok = max_diff <= g2_tol
            print(f"    [{'PASS' if par_ok else 'REGR'}] Metal df64 parity (Fn=0.289, M={m_tot}): rel_diff={max_diff:.2e} (gate <= {g2_tol:.1e}, {dt_m:.1f} ms)")
            if not par_ok:
                ok = False
                failures.append(f"M2-1 Metal df64 parity Fn=0.289: rel_diff={max_diff:.2e} > {g2_tol:.1e}")
                regressions.append(f"M2-1 Metal df64 parity Fn=0.289: rel_diff={max_diff:.2e} > {g2_tol:.1e}")
    return ok, notes, failures, regressions


def run_wigley_kajitani_benchmark(
    kcache: KernelCache, baselines: dict, m2_gates: dict, reg_bounds: dict, g2_tol: float, backend: str
) -> tuple[bool, list[str], list[str], list[str]]:
    gate_cw = float(m2_gates["wigley_kajitani_cw_rel"])
    reg_cw = reg_bounds["wigley_cw_rel_max"]
    print(f"\n=== M2-2: Wigley Parabolic Hull (Kajitani 1983 / 17th ITTC, L=2.5m) Wave Resistance Cw (gate <= {gate_cw:.1%}/pt) ===")
    rho, g, L = 1000.0, 9.80665, 2.5
    B, T = L / 10.0, (L / 10.0) / 1.6
    nu, nv, nx, ny = 28, 8, 56, 10
    body, grad_st, wl_x, wl_y_out, _ = build_wigley_panels(L, B, T, nu, nv)
    s_wet = 2.0 * sum(p["area"] for p in body)
    fs_panels, blocks = build_monohull_fs_grid(wl_x, wl_y_out, L, 0.5 * B, nx, ny)
    wl_segs = build_waterline_segs(body, fs_panels, nu, nv, y_sym=True)
    nb, nf, nw = len(body), len(fs_panels), len(wl_segs)
    m_tot = nb + nf
    cidx = [float(i) for i in range(m_tot)]
    body_flat = [x for p in body for x in pack_rankine_panel(p)]
    gs_flat = [x for gs in grad_st for x in pack_grad_st(gs)]
    fs_flat = [x for f in fs_panels for x in pack_fs_panel(f)]
    wl_flat = [x for s in wl_segs for x in pack_wl_seg(s)]

    pts = baselines["m1_baselines"]["wigley_kajitani_kochin"]["points"]
    print(f"  Mesh: {nb} body x {nf} FS (M={m_tot}, S_wet={s_wet:.4f} m^2)")
    print("  Fn    | Cw_EFD [e-3] | Cw_Rankine [e-3] | Ratio  | RelErr | fZ_dyn [N] | Status | Time [ms]")
    ratios = []
    notes: list[str] = []
    failures: list[str] = []
    regressions: list[str] = []
    ok = True
    for pt in pts:
        fn = pt["Fn"]
        cw_ref = pt["Cw_ref_e3"]
        u = fn * math.sqrt(g * L)
        daw = build_dawson_rows_via_kernel(kcache, blocks, u, g, backend="c")
        daw_flat = [x for d in daw for x in pack_dawson(d)]
        vals = body_flat + gs_flat + fs_flat + daw_flat + wl_flat + cidx + [u, rho, g, 0.0, 0.0, 1.0]
        out, flt, dt_ms = kcache.run("archive/lam_rankine/rankine.lay", "r4_rankine_fs_loads", vals, {"NB": nb, "NF": nf, "M": m_tot, "NW": nw}, backend="c")
        require_no_fault(flt, f"M2-2 r4_rankine_fs_loads Fn={fn:.3f}")
        d_wave, fz_dyn = out[0], out[1]
        q_s = 0.5 * rho * u * u * s_wet
        cw_sim = (d_wave / q_s) * 1e3
        ratio = cw_sim / cw_ref
        rel = abs(cw_sim - cw_ref) / cw_ref
        ratios.append(ratio)
        reg_max = float(reg_cw[f"{fn:.3f}"])
        reg_ok = (cw_sim > 0.0) and (fz_dyn < 0.0) and (rel <= reg_max)
        pt_ok = (cw_sim > 0.0) and (fz_dyn < 0.0) and (rel <= gate_cw)
        status = "PASS" if pt_ok else ("REGR" if not reg_ok else "GAP")
        print(f"  {fn:.3f} | {cw_ref:12.3f} | {cw_sim:16.3f} | {ratio:6.3f} | {rel:6.2%} | {fz_dyn:+10.2f} | {status:6s} | {dt_ms:8.1f}")
        notes.append(f"[{status}] Wigley Fn={fn:.3f}: Cw={cw_sim:.3f}e-3 vs EFD {cw_ref:.3f}e-3 (ratio={ratio:.3f}, rel={rel:.2%}, gate <= {gate_cw:.1%}, reg <= {reg_max:.1%})")
        if not reg_ok:
            regressions.append(f"M2-2 Wigley Fn={fn:.3f}: Cw rel_err={rel:.2%} > reg_bound {reg_max:.1%} (ratio={ratio:.3f}, fZ={fz_dyn:+.2f}N)")
        if not pt_ok:
            ok = False
            failures.append(f"M2-2 Wigley Fn={fn:.3f}: Cw rel_err={rel:.2%} > {gate_cw:.1%} (ratio={ratio:.3f}, fZ={fz_dyn:+.2f}N)")

        if backend == "metal" and abs(fn - 0.316) < 1e-3:
            out_m, flt_m, dt_m = kcache.run("archive/lam_rankine/rankine.lay", "r4_rankine_fs_loads", vals, {"NB": nb, "NF": nf, "M": m_tot, "NW": nw}, backend="metal")
            require_no_fault(flt_m, "M2-2 r4_rankine_fs_loads Metal Fn=0.316")
            rel_m = abs(out[0] - out_m[0]) / max(abs(out[0]), 1e-12)
            par_ok = rel_m <= g2_tol
            print(f"    [{'PASS' if par_ok else 'REGR'}] Metal df64 parity (Fn=0.316): dWave rel_diff={rel_m:.2e} (gate <= {g2_tol:.1e}, {dt_m:.1f} ms)")
            if not par_ok:
                ok = False
                failures.append(f"M2-2 Metal df64 parity Fn=0.316: rel_diff={rel_m:.2e} > {g2_tol:.1e}")
                regressions.append(f"M2-2 Metal df64 parity Fn=0.316: rel_diff={rel_m:.2e} > {g2_tol:.1e}")

    mean_ratio = float(np.mean(ratios))
    max_rel = max(abs(r - 1.0) for r in ratios)
    print(f"  Summary: mean Cw_Rankine/Cw_EFD = {mean_ratio:.3f}, max point |rel| = {max_rel:.2%} (gate <= {gate_cw:.1%})")
    return ok, notes, failures, regressions


def run_duncan_submerged_benchmark(
    kcache: KernelCache, m2_gates: dict, reg_bounds: dict
) -> tuple[bool, list[str], list[str], list[str]]:
    gate_lam = float(m2_gates["kelvin_wavelength_rel"])
    gate_amp = float(m2_gates["duncan_wave_amp_rel"])
    reg_d = reg_bounds["duncan_max"]
    print(f"\n=== M2-3: Lamb (1932) / Duncan (1983) Submerged NACA0012 Foil Wave Train (gates: lambda <= {gate_lam:.1%}, amp_vs_2D_Lamb <= {gate_amp:.1%}) ===")
    # Symmetric submerged NACA0012 at alpha=0 (non-lifting thickness wave train: Lamb 1932 exact dispersion & amplitude scaling)
    rho, g, c, h_over_c, u = 1000.0, 9.80665, 0.203, 1.034, 0.80
    h = h_over_c * c
    span_half = 4.0 * c
    nc, ns = 12, 4
    # NACA0012 upper & lower thickness profile
    beta = np.linspace(0.0, math.pi, nc + 1)
    xc = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * 0.12 * (0.2969 * np.sqrt(np.maximum(xc, 0.0)) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1036 * xc**4)
    y_span = np.linspace(0.0, span_half, ns + 1)

    body = []
    # Upper surface (normal +z) and lower surface (normal -z)
    for ispan in range(ns):
        y0, y1 = y_span[ispan], y_span[ispan + 1]
        for ic in range(nc):
            # Upper
            p0 = np.array([xc[ic] * c, y0, -h + yt[ic] * c])
            p1 = np.array([xc[ic + 1] * c, y0, -h + yt[ic + 1] * c])
            p2 = np.array([xc[ic + 1] * c, y1, -h + yt[ic + 1] * c])
            p3 = np.array([xc[ic] * c, y1, -h + yt[ic] * c])
            body.append(make_panel_geom(p0, p1, p2, p3))
            # Lower
            q0 = np.array([xc[ic] * c, y0, -h - yt[ic] * c])
            q1 = np.array([xc[ic] * c, y1, -h - yt[ic] * c])
            q2 = np.array([xc[ic + 1] * c, y1, -h - yt[ic + 1] * c])
            q3 = np.array([xc[ic + 1] * c, y0, -h - yt[ic + 1] * c])
            body.append(make_panel_geom(q0, q1, q2, q3))

    nx, ny = 64, 6
    lam_ex = 2.0 * math.pi * u * u / g  # ~0.410 m
    x_nodes = np.linspace(-2.0 * c, 10.0 * c, nx + 1)
    eta_nodes = np.linspace(0.0, 1.0, ny + 1)
    eta_c = 0.5 * (eta_nodes[:-1] + eta_nodes[1:])
    damp_1d = [2.0 * ((ec - 0.72) / 0.28) ** 2 if ec > 0.72 else 0.0 for ec in eta_c]
    y_nodes = np.zeros((nx + 1, ny + 1), dtype=np.float64)
    for i in range(nx + 1):
        for j in range(ny + 1):
            e = eta_nodes[j]
            y_nodes[i, j] = (span_half * 1.8) * (0.25 * e + 0.75 * e * e)
    fs_panels, y_grid, damp_w, dx = build_fs_block(x_nodes, y_nodes, 0.0, damp_1d)
    blocks = [(nx, ny, dx, y_grid, damp_w, True)]

    nb, nf = len(body), len(fs_panels)
    m_tot = nb + nf
    daw = build_dawson_rows_via_kernel(kcache, blocks, u, g, backend="c")
    vals = (
        [x for p in body for x in pack_rankine_panel(p)]
        + [x for f in fs_panels for x in pack_fs_panel(f)]
        + [x for d in daw for x in pack_dawson(d)]
        + [float(i) for i in range(m_tot)]
        + [u, g, 0.0, 1.0]
    )
    out, flt, dt_ms = kcache.run("archive/lam_rankine/rankine.lay", "r3_rankine_fs_solve", vals, {"NB": nb, "NF": nf, "M": m_tot}, backend="c")
    require_no_fault(flt, "M2-3 Duncan r3_rankine_fs_solve")
    zeta = out[nb + nf : nb + 2 * nf]
    x_cl = [float(fs_panels[i * ny]["cent"][0]) for i in range(nx)]
    z_cl = [zeta[i * ny] for i in range(nx)]

    # Measure trailing wavelength and amplitude behind foil (x in [c, 8.5*c])
    wake_x = [x_cl[i] for i in range(nx) if c <= x_cl[i] <= 8.5 * c]
    wake_z = [z_cl[i] for i in range(nx) if c <= x_cl[i] <= 8.5 * c]
    zc = []
    for k in range(1, len(wake_x)):
        z0, z1 = wake_z[k - 1], wake_z[k]
        if (z0 <= 0.0 < z1) or (z0 >= 0.0 > z1):
            frac = abs(z0) / max(abs(z0) + abs(z1), 1e-18)
            zc.append(wake_x[k - 1] + frac * (wake_x[k] - wake_x[k - 1]))
    lam_sim = float(np.mean([zc[k] - zc[k - 2] for k in range(2, len(zc))])) if len(zc) >= 3 else 0.0
    amp_sim = 0.5 * (max(wake_z) - min(wake_z))
    # Lamb (1932) / Havelock (1927) exact 2D finite-chord submerged thin-foil trailing wave amplitude:
    # A_lamb = 2 * exp(-kappa * h) * |int_0^c 2 * (dy_t/dx) * exp(i * kappa * x) dx|
    kappa = g / (u * u)
    xs_f = np.linspace(1e-6, 1.0, 2000)
    yt_f = 5.0 * 0.12 * (0.2969 * np.sqrt(xs_f) - 0.1260 * xs_f - 0.3516 * xs_f**2 + 0.2843 * xs_f**3 - 0.1036 * xs_f**4) * c
    x_f = xs_f * c
    dydx_f = np.gradient(yt_f, x_f)
    amp_lamb = 2.0 * math.exp(-kappa * h) * abs(np.trapezoid(2.0 * dydx_f * np.exp(1j * kappa * x_f), x_f))
    rel_lam = abs(lam_sim - lam_ex) / lam_ex
    rel_amp = abs(amp_sim - amp_lamb) / amp_lamb
    reg_lam_max = float(reg_d["wavelength_rel"])
    reg_amp_max = float(reg_d["amp_rel_vs_2d_lamb"])
    lam_ok = rel_lam <= gate_lam
    amp_ok = (amp_sim > 0.0) and (rel_amp <= gate_amp)
    reg_ok = (rel_lam <= reg_lam_max) and (amp_sim > 0.0) and (rel_amp <= reg_amp_max)
    ok = lam_ok and amp_ok
    status = "PASS" if ok else ("REGR" if not reg_ok else "GAP")
    print(
        f"  [{status}] NACA0012 (c={c}m, h/c={h_over_c}, U={u} m/s, 3D span_half=4c): "
        f"lambda={lam_sim:.4f}m vs {lam_ex:.4f}m ({rel_lam:.2%}, gate <= {gate_lam:.1%}), "
        f"A_3D_cl={amp_sim*1e3:.3f}mm vs A_Lamb2D={amp_lamb*1e3:.3f}mm ({rel_amp:.2%}, gate <= {gate_amp:.1%}, reg <= {reg_amp_max:.1%}; 2D-ref geometric offset) ({dt_ms:.1f} ms)"
    )
    failures: list[str] = []
    regressions: list[str] = []
    if not lam_ok:
        failures.append(f"M2-3 Duncan/Lamb wavelength: rel_err={rel_lam:.2%} > {gate_lam:.1%}")
    if rel_lam > reg_lam_max:
        regressions.append(f"M2-3 Duncan/Lamb wavelength: rel_err={rel_lam:.2%} > reg_bound {reg_lam_max:.1%}")
    if not amp_ok:
        failures.append(f"M2-3 Duncan/Lamb 3D centerline vs 2D Lamb amplitude: A_3D={amp_sim*1e3:.3f}mm vs A_2D={amp_lamb*1e3:.3f}mm (rel_err={rel_amp:.2%} > {gate_amp:.1%}; known 3D-vs-2D offset)")
    if not (amp_sim > 0.0 and rel_amp <= reg_amp_max):
        regressions.append(f"M2-3 Duncan/Lamb 3D centerline vs 2D Lamb amplitude: rel_err={rel_amp:.2%} > reg_bound {reg_amp_max:.1%}")
    return ok, [f"[{status}] Duncan/Lamb NACA0012: lambda={lam_sim:.4f}m ({rel_lam:.2%}), A_3D={amp_sim*1e3:.3f}mm vs A_Lamb2D={amp_lamb*1e3:.3f}mm ({rel_amp:.2%}, gate <= {gate_amp:.1%}, reg <= {reg_amp_max:.1%}; 2D-ref offset)"], failures, regressions


def run_npl4b_catamaran_benchmark(
    kcache: KernelCache, baselines: dict, m2_gates: dict, reg_bounds: dict
) -> tuple[bool, list[str], list[str], list[str]]:
    gate_tau = float(m2_gates["npl4b_catamaran_tau_rel"])
    reg_tau = reg_bounds["npl4b_tau_rel_max"]
    print(f"\n=== M2-4: Southampton NPL 4b Catamaran Wave Interference tau(S/L) at Fn=0.50 (Report 71, gate <= {gate_tau:.1%}/pt) ===")
    data = json.load(open(os.path.join(LIT_DIR, "southampton_npl_r71.json")))
    L = float(data["L_m"])
    m4b = data["models"]["4b"]
    B = L / float(m4b["LB"])
    T = B / float(m4b["BT"])
    st = [x * L for x in data["x_over_L"]]
    lv = [(z - 1.0) * T for z in data["z_over_T"]]
    hb = [[y * (0.5 * B) for y in row] for row in data["half_breadth_over_half_beam"]]

    rho, g, fn = 999.1, 9.80665, 0.50
    u = fn * math.sqrt(g * L)
    nu, nv, nx, ny = 18, 6, 40, 8

    # Monohull reference
    body_m, gs_m, wlx, wlyo, _ = build_offset_hull_panels(st, lv, hb, nu, nv, y_offset=0.0, full_demihull=False)
    fs_m, blk_m = build_monohull_fs_grid(wlx, wlyo, L, 0.5 * B, nx, ny)
    wl_m = build_waterline_segs(body_m, fs_m, nu, nv, y_sym=True, full_demihull=False)
    daw_m = build_dawson_rows_via_kernel(kcache, blk_m, u, g)
    nb_m, nf_m, nw_m = len(body_m), len(fs_m), len(wl_m)
    vals_m = (
        [x for p in body_m for x in pack_rankine_panel(p)]
        + [x for g0 in gs_m for x in pack_grad_st(g0)]
        + [x for f in fs_m for x in pack_fs_panel(f)]
        + [x for d in daw_m for x in pack_dawson(d)]
        + [x for s in wl_m for x in pack_wl_seg(s)]
        + [float(i) for i in range(nb_m + nf_m)]
        + [u, rho, g, 0.0, 0.5 * L, 1.0]
    )
    out_m, flt_m, dt_m = kcache.run("archive/lam_rankine/rankine.lay", "r4_rankine_fs_loads", vals_m, {"NB": nb_m, "NF": nf_m, "M": nb_m + nf_m, "NW": nw_m})
    require_no_fault(flt_m, "M2-4 NPL4b monohull r4_rankine_fs_loads")
    d_mono = out_m[0]

    ref_efd = baselines["m1_baselines"]["npl4b_catamaran_tau"]["Fn0.50"]["tau_efd"]
    print(f"  Monohull dWave = {d_mono:.4f} N ({dt_m:.1f} ms)")
    print("  S/L  | dWave_cat/2 [N] | tau_Rankine | tau_EFD | RelErr | Status | Time [ms]")
    ok = d_mono > 0.0
    notes: list[str] = []
    failures: list[str] = []
    regressions: list[str] = []
    if d_mono <= 0.0:
        failures.append(f"M2-4 NPL4b monohull dWave={d_mono:.4f} <= 0")
        regressions.append(f"M2-4 NPL4b monohull dWave={d_mono:.4f} <= 0")
    for sl_key, sl_val in (("s0.2", 0.2), ("s0.3", 0.3), ("s0.4", 0.4), ("s0.5", 0.5)):
        spacing = sl_val * L
        body_c, gs_c, wlx_c, wlyo_c, wlyi_c = build_offset_hull_panels(st, lv, hb, nu, nv, y_offset=0.5 * spacing, full_demihull=True)
        fs_c, blk_c = build_catamaran_fs_grid(wlx_c, wlyi_c, wlyo_c, L, 0.5 * B, spacing, nx, ny)
        wl_c = build_waterline_segs(body_c, fs_c, nu, nv, y_sym=True, full_demihull=True)
        daw_c = build_dawson_rows_via_kernel(kcache, blk_c, u, g)
        nb_c, nf_c, nw_c = len(body_c), len(fs_c), len(wl_c)
        vals_c = (
            [x for p in body_c for x in pack_rankine_panel(p)]
            + [x for g0 in gs_c for x in pack_grad_st(g0)]
            + [x for f in fs_c for x in pack_fs_panel(f)]
            + [x for d in daw_c for x in pack_dawson(d)]
            + [x for s in wl_c for x in pack_wl_seg(s)]
            + [float(i) for i in range(nb_c + nf_c)]
            + [u, rho, g, 0.0, 0.5 * L, 1.0]
        )
        out_c, flt_c, dt_c = kcache.run("archive/lam_rankine/rankine.lay", "r4_rankine_fs_loads", vals_c, {"NB": nb_c, "NF": nf_c, "M": nb_c + nf_c, "NW": nw_c})
        require_no_fault(flt_c, f"M2-4 NPL4b {sl_key} r4_rankine_fs_loads")
        # body_c models ONE full demihull with ySym=True -> total catamaran dWave; divide by 2 for per-demihull
        d_cat_per_hull = 0.5 * out_c[0]
        tau = d_cat_per_hull / d_mono
        tau_ref = float(ref_efd[sl_key])
        rel = abs(tau - tau_ref) / tau_ref
        reg_max = float(reg_tau[sl_key])
        reg_ok = (tau > 1.0) and (rel <= reg_max)
        pt_ok = (tau > 1.0) and (rel <= gate_tau)
        status = "PASS" if pt_ok else ("REGR" if not reg_ok else "GAP")
        print(f"  {sl_val:.1f}  | {d_cat_per_hull:15.4f} | {tau:11.3f} | {tau_ref:7.3f} | {rel:6.2%} | {status:6s} | {dt_c:8.1f}")
        notes.append(f"[{status}] NPL4b {sl_key}: tau={tau:.3f} vs EFD {tau_ref:.3f} ({rel:.2%}, gate <= {gate_tau:.1%}, reg <= {reg_max:.1%})")
        if not reg_ok:
            regressions.append(f"M2-4 NPL4b {sl_key}: tau={tau:.3f} vs EFD {tau_ref:.3f} (rel_err={rel:.2%} > reg_bound {reg_max:.1%})")
        if not pt_ok:
            ok = False
            failures.append(f"M2-4 NPL4b {sl_key}: tau={tau:.3f} vs EFD {tau_ref:.3f} (rel_err={rel:.2%} > {gate_tau:.1%})")
    return ok, notes, failures, regressions


def run_athena_benchmark(
    kcache: KernelCache, m2_gates: dict, reg_bounds: dict
) -> tuple[bool, list[str], list[str], list[str]]:
    gate_ct = float(m2_gates["athena_ct_rel"])
    reg_ct = reg_bounds["athena_ct_rel_max"]
    print(f"\n=== M2-5: R/V Athena Model 5365 (Jenkins 1984) Hydrostatics & Rankine Resistance (CT gate <= {gate_ct:.1%}/pt) ===")
    rho, nu_visc, g = 999.1, 1.139e-6, 9.80665
    ok = True
    notes: list[str] = []
    failures: list[str] = []
    regressions: list[str] = []

    import gen_lam_hydro as h_ref

    ath = json.load(open(os.path.join(LIT_DIR, "athena_5365.json")))
    L_ath, H_ath, S_ath, cb_ref = float(ath["Lpp_m"]), float(ath["H_m"]), float(ath["S_m2"]), float(ath["Cb_mid"])
    ath_tris = h_ref.offset_table_to_closed_tris(ath["stations_m"], ath["levels_m"], ath["half_breadths_m"], z_cap=None)
    ath_tris_flat = h_ref.flatten_tris(ath_tris)
    id_pose = h_ref.flatten_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    # 1. Exact mesh hydrostatics via lam_hydro hydro_mesh_eval (identity SE(3) pose)
    out_h, flt_h, _ = kcache.run("lam_hydro/hydrostatics.lay", "hydro_mesh_eval", ath_tris_flat + id_pose, {"NT": len(ath_tris)})
    require_no_fault(flt_h, "M2-5 Athena hydro_mesh_eval")
    vol_ath, xcb_ath, _, zcb_ath, _, awp_ath, _, _, _, bml_ath = out_h[:10]
    cb_mid_sim = vol_ath / (L_ath * (0.1332 * L_ath) * H_ath)
    cb_err = abs(cb_mid_sim - cb_ref) / cb_ref
    # 2. Verify hydro_mesh_eq_2dof recovers exact (dz=0, theta=0, GZ=0) at targetVol=vol_ath, lcg=xcb_ath, kg=0.0
    pose_ath0 = h_ref.flatten_pose((xcb_ath, 0.0, 0.0), (xcb_ath, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    out_eqh, flt_eqh, dt_eqh = kcache.run(
        "lam_hydro/hydrostatics.lay",
        "hydro_mesh_eq_2dof",
        ath_tris_flat + pose_ath0 + [vol_ath, 0.0],
        {"NT": len(ath_tris)},
    )
    require_no_fault(flt_eqh, "M2-5 Athena hydro_mesh_eq_2dof")
    dz_eqh = float(out_eqh[2])
    qw0, qx0, qy0, qz0 = out_eqh[6:10]
    th_eqh = math.asin(max(-1.0, min(1.0, 2.0 * (qw0 * qy0 - qz0 * qx0))))
    gz_eqh = float(out_eqh[10])
    hydro_ok = (cb_err <= 0.035) and (abs(dz_eqh) <= 1e-6) and (abs(th_eqh) <= 1e-6) and (abs(gz_eqh) <= 1e-12)
    h_status = "PASS" if hydro_ok else "REGR"
    print(
        f"  [{h_status}] Athena 5365 mesh hydrostatics (`hydro_mesh_eval`+`eq_2dof`): V={vol_ath:.4f} m^3, "
        f"Cb_mid={cb_mid_sim:.4f} vs {cb_ref:.4f} ({cb_err:.2%}), Awp={awp_ath:.3f} m^2, BML={bml_ath:.2f}m, "
        f"eq_2dof state=(dz={dz_eqh:.2e}, theta={th_eqh:.2e}, GZ={gz_eqh:.2e}) ({dt_eqh:.2f} ms)"
    )
    if not hydro_ok:
        ok = False
        msg = f"M2-5 Athena hydrostatics: Cb_err={cb_err:.2%}, dz={dz_eqh:.2e}, theta={th_eqh:.2e}, GZ={gz_eqh:.2e}"
        failures.append(msg)
        regressions.append(msg)
    notes.append(f"[{h_status}] Athena hydrostatics: Cb_mid={cb_mid_sim:.4f} ({cb_err:.2%}), eq_2dof=(dz={dz_eqh:.1e}, theta={th_eqh:.1e}, GZ={gz_eqh:.1e})")

    # 3. Coupled Rankine BEM + 2-DOF sinkage-trim equilibrium (`r5_rankine_equilibrium` + `r4_rankine_fs_loads`)
    nu_a, nv_a, nx_a, ny_a = 20, 6, 40, 8
    body_a, gs_a, wlx_a, wlyo_a, _ = build_offset_hull_panels(ath["stations_m"], ath["levels_m"], ath["half_breadths_m"], nu_a, nv_a)
    fs_a, blk_a = build_monohull_fs_grid(wlx_a, wlyo_a, L_ath, max(wlyo_a), nx_a, ny_a)
    wl_a = build_waterline_segs(body_a, fs_a, nu_a, nv_a, y_sym=True)
    nb_a, nf_a, nw_a = len(body_a), len(fs_a), len(wl_a)
    k_heave_a = rho * g * awp_ath
    k_pitch_a = rho * g * vol_ath * bml_ath
    body_a_f = [x for p in body_a for x in pack_rankine_panel(p)]
    gs_a_f = [x for g0 in gs_a for x in pack_grad_st(g0)]
    fs_a_f = [x for f in fs_a for x in pack_fs_panel(f)]
    wl_a_f = [x for s in wl_a for x in pack_wl_seg(s)]
    cidx_a = [float(i) for i in range(nb_a + nf_a)]
    s_wet_a = 2.0 * sum(p["area"] for p in body_a)

    print("  Athena Fn | CT_EFD [e-3] | CT_Sim [e-3] | CT RelErr | Trim_EFD [deg] | Trim_m2 [deg] | Status | Time [ms]")
    for target_fn in (0.28, 0.48, 0.65):
        row = next(r for r in ath["resistance_and_attitude"] if abs(r["Fn"] - target_fn) < 1e-3)
        u = target_fn * math.sqrt(g * L_ath)
        daw_a = build_dawson_rows_via_kernel(kcache, blk_a, u, g)
        daw_a_f = [x for d in daw_a for x in pack_dawson(d)]
        vals_r4 = body_a_f + gs_a_f + fs_a_f + daw_a_f + wl_a_f + cidx_a + [u, rho, g, 0.0, xcb_ath, 1.0]
        ld_a, flt_l, dt_a = kcache.run("archive/lam_rankine/rankine.lay", "r4_rankine_fs_loads", vals_r4, {"NB": nb_a, "NF": nf_a, "M": nb_a + nf_a, "NW": nw_a})
        require_no_fault(flt_l, f"M2-5 Athena Fn={target_fn:.2f} r4_rankine_fs_loads")
        # Couple Rankine hydrodynamic (fZDyn, mYDyn) into lam_hydro hydro_mesh_eq_2dof (Solver.converge)
        target_vol_a = vol_ath - ld_a[1] / (rho * g)
        my_ext_a = ld_a[2] / (rho * g)
        eq_ha, flt_ha, _ = kcache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eq_2dof",
            ath_tris_flat + pose_ath0 + [target_vol_a, my_ext_a],
            {"NT": len(ath_tris)},
        )
        require_no_fault(flt_ha, f"M2-5 Athena Fn={target_fn:.2f} hydro_mesh_eq_2dof")
        # Also verify in-kernel r5_rankine_equilibrium (Solver.converge + Solver.luSolve) at displacement speed Fn=0.28
        if abs(target_fn - 0.28) < 1e-3:
            vals_r5 = body_a_f + gs_a_f + fs_a_f + daw_a_f + wl_a_f + cidx_a + [u, rho, g, 0.0, xcb_ath, 1.0, k_heave_a, k_pitch_a, 0.0, 0.0, 0.0]
            eq_a5, flt_a5, dt_a5 = kcache.run("archive/lam_rankine/rankine.lay", "r5_rankine_equilibrium", vals_r5, {"NB": nb_a, "NF": nf_a, "M": nb_a + nf_a, "NW": nw_a})
            require_no_fault(flt_a5, "M2-5 Athena Fn=0.28 r5_rankine_equilibrium")
            print(f"    Athena Fn=0.28 in-kernel r5_rankine_equilibrium: sink={eq_a5[0]*1e3:+.3f}mm, trim={math.degrees(eq_a5[1]):+.4f}deg ({dt_a5:.1f} ms)")
        cf = ittc57_cf(u * L_ath / nu_visc)
        cw = ld_a[0] / (0.5 * rho * u * u * s_wet_a)
        ct_e3 = (cw + cf) * 1e3
        ct_ref = float(row["CT_fixed_e3"])
        ct_rel = abs(ct_e3 - ct_ref) / ct_ref
        # hydro_mesh_eq_2dof uses right-handed quatPitchY (+theta = bow-up matching Rankine/Jenkins).
        qwa, qxa, qya, qza = eq_ha[6:10]
        trim_deg = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (qwa * qya - qza * qxa)))))
        trim_efd = math.degrees(math.asin(row["Ctau_e2"] * 1e-2))
        reg_max = float(reg_ct[f"{target_fn:.2f}"])
        reg_ok = ct_rel <= reg_max
        pt_ok = ct_rel <= gate_ct
        status = "PASS" if pt_ok else ("REGR" if not reg_ok else "GAP")
        print(f"    {target_fn:.2f}    | {ct_ref:12.3f} | {ct_e3:12.3f} | {ct_rel:9.2%} | {trim_efd:+14.3f} | {trim_deg:+13.3f} | {status:6s} | {dt_a:8.1f}")
        notes.append(f"[{status}] Athena Fn={target_fn:.2f}: CT={ct_e3:.3f}e-3 vs EFD {ct_ref:.3f}e-3 ({ct_rel:.2%}, gate <= {gate_ct:.1%}, reg <= {reg_max:.1%}), trim={trim_deg:+.3f}deg (EFD={trim_efd:+.3f}deg)")
        if not reg_ok:
            regressions.append(f"M2-5 Athena Fn={target_fn:.2f}: CT rel_err={ct_rel:.2%} > reg_bound {reg_max:.1%}")
        if not pt_ok:
            ok = False
            failures.append(f"M2-5 Athena Fn={target_fn:.2f}: CT rel_err={ct_rel:.2%} > {gate_ct:.1%}")
    return ok, notes, failures, regressions


def run_series64_benchmark(
    kcache: KernelCache, m2_gates: dict, reg_bounds: dict
) -> tuple[bool, list[str], list[str], list[str]]:
    gate_trim = float(m2_gates["series64_trim_deg"])
    reg_trim = reg_bounds["series64_trim_deg_max"]
    reg_sink = reg_bounds["series64_sink_pct_err_max"]
    print(f"\n=== M2-6: Series 64 Model 5s (Wellicome et al. 1999, Report 106) Coupled 2-DOF Equilibrium (trim gate <= {gate_trim:.2f} deg/pt) ===")
    rho, g = 999.1, 9.80665
    ok = True
    notes: list[str] = []
    failures: list[str] = []
    regressions: list[str] = []

    import gen_lam_hydro as h_ref

    s64 = json.load(open(os.path.join(LIT_DIR, "series64_5s.json")))
    L_64, B_64, T_64, cb_64_ref = float(s64["L_m"]), float(s64["B_m"]), float(s64["T_m"]), float(s64["Cb"])
    s64_tris = h_ref.offset_table_to_closed_tris(s64["stations_m"], s64["levels_m"], s64["half_breadths_m"], z_cap=None)
    s64_tris_flat = h_ref.flatten_tris(s64_tris)
    id_pose64 = h_ref.flatten_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    out64, flt64, _ = kcache.run("lam_hydro/hydrostatics.lay", "hydro_mesh_eval", s64_tris_flat + id_pose64, {"NT": len(s64_tris)})
    require_no_fault(flt64, "M2-6 Series64 hydro_mesh_eval")
    vol64, xcb64, _, _, _, awp64, _, _, _, bml64 = out64[:10]
    cb64_sim = vol64 / (L_64 * B_64 * T_64)
    print(f"  Series 64 5s mesh hydrostatics (`hydro_mesh_eval`): V={vol64:.5f} m^3, Cb={cb64_sim:.3f} vs {cb_64_ref:.3f}, BML={bml64:.2f}m")
    kg64 = -2.0 * T_64 / 3.0
    pose64_0 = h_ref.flatten_pose((xcb64, 0.0, kg64), (xcb64, 0.0, kg64), (1.0, 0.0, 0.0, 0.0))

    nu_6, nv_6, nx_6, ny_6 = 18, 6, 36, 8
    body_6, gs_6, wlx_6, wlyo_6, _ = build_offset_hull_panels(s64["stations_m"], s64["levels_m"], s64["half_breadths_m"], nu_6, nv_6)
    fs_6, blk_6 = build_monohull_fs_grid(wlx_6, wlyo_6, L_64, max(wlyo_6), nx_6, ny_6)
    wl_6 = build_waterline_segs(body_6, fs_6, nu_6, nv_6, y_sym=True)
    nb_6, nf_6, nw_6 = len(body_6), len(fs_6), len(wl_6)
    k_heave_6 = rho * g * awp64
    k_pitch_6 = rho * g * vol64 * bml64
    body_6_f = [x for p in body_6 for x in pack_rankine_panel(p)]
    gs_6_f = [x for g0 in gs_6 for x in pack_grad_st(g0)]
    fs_6_f = [x for f in fs_6 for x in pack_fs_panel(f)]
    wl_6_f = [x for s in wl_6 for x in pack_wl_seg(s)]
    cidx_6 = [float(i) for i in range(nb_6 + nf_6)]

    print("  Series64 Fn | Sink_EFD [%T] | Sink_m2 [%T] | Trim_EFD [deg] | Trim_m2 [deg] | |dTrim| [deg] | Status | Time [ms]")
    for target_fn in (0.30, 0.45, 0.60, 0.80):
        row = next(r for r in s64["attitude_r106"] if abs(r["Fn"] - target_fn) < 1e-3)
        u = target_fn * math.sqrt(g * L_64)
        daw_6 = build_dawson_rows_via_kernel(kcache, blk_6, u, g)
        daw_6_f = [x for d in daw_6 for x in pack_dawson(d)]
        vals_r4 = body_6_f + gs_6_f + fs_6_f + daw_6_f + wl_6_f + cidx_6 + [u, rho, g, 0.0, xcb64, 1.0]
        ld_6, flt_l6, dt_6 = kcache.run("archive/lam_rankine/rankine.lay", "r4_rankine_fs_loads", vals_r4, {"NB": nb_6, "NF": nf_6, "M": nb_6 + nf_6, "NW": nw_6})
        require_no_fault(flt_l6, f"M2-6 Series64 Fn={target_fn:.2f} r4_rankine_fs_loads")
        target_vol_dyn = vol64 - ld_6[1] / (rho * g)
        my_ext_vol = ld_6[2] / (rho * g)
        eq_h6, flt_h6, _ = kcache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eq_2dof",
            s64_tris_flat + pose64_0 + [target_vol_dyn, my_ext_vol],
            {"NT": len(s64_tris)},
        )
        require_no_fault(flt_h6, f"M2-6 Series64 Fn={target_fn:.2f} hydro_mesh_eq_2dof")
        if abs(target_fn - 0.30) < 1e-3:
            vals_r5 = body_6_f + gs_6_f + fs_6_f + daw_6_f + wl_6_f + cidx_6 + [u, rho, g, 0.0, xcb64, 1.0, k_heave_6, k_pitch_6, 0.0, 0.0, 0.0]
            eq_65, flt_65, dt_65 = kcache.run("archive/lam_rankine/rankine.lay", "r5_rankine_equilibrium", vals_r5, {"NB": nb_6, "NF": nf_6, "M": nb_6 + nf_6, "NW": nw_6})
            require_no_fault(flt_65, "M2-6 Series64 Fn=0.30 r5_rankine_equilibrium")
            print(f"    Series64 Fn=0.30 in-kernel r5_rankine_equilibrium: sink={eq_65[0]/T_64*100:+.2f}%T, trim={math.degrees(eq_65[1]):+.4f}deg ({dt_65:.1f} ms)")

        sink_pct = (-(float(eq_h6[2]) - kg64) / T_64) * 100.0
        sink_efd = float(row["mono_sinkage"])
        sink_err = abs(sink_pct - sink_efd)
        qw6, qx6, qy6, qz6 = eq_h6[6:10]
        trim_m2 = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (qw6 * qy6 - qz6 * qx6)))))
        trim_efd = float(row["mono_trim"])
        trim_err = abs(trim_m2 - trim_efd)
        fn_key = f"{target_fn:.2f}"
        reg_trim_max = float(reg_trim[fn_key])
        reg_sink_max = float(reg_sink[fn_key])
        reg_ok = (trim_err <= reg_trim_max) and (sink_err <= reg_sink_max)
        pt_ok = trim_err <= gate_trim
        status = "PASS" if pt_ok else ("REGR" if not reg_ok else "GAP")
        print(f"    {target_fn:.2f}      | {sink_efd:+13.2f} | {sink_pct:+12.2f} | {trim_efd:+14.3f} | {trim_m2:+13.3f} | {trim_err:13.3f} | {status:6s} | {dt_6:8.1f}")
        notes.append(f"[{status}] Series64 Fn={target_fn:.2f}: sink={sink_pct:+.2f}%T (EFD {sink_efd:+.2f}%T, |err|={sink_err:.2f}%T, reg <= {reg_sink_max:.1f}%T), trim={trim_m2:+.3f}deg vs EFD {trim_efd:+.3f}deg (|err|={trim_err:.3f}deg, gate <= {gate_trim:.2f}deg, reg <= {reg_trim_max:.2f}deg)")
        if trim_err > reg_trim_max:
            regressions.append(f"M2-6 Series64 Fn={target_fn:.2f}: |trim_err|={trim_err:.3f}deg > reg_bound {reg_trim_max:.2f}deg")
        if sink_err > reg_sink_max:
            regressions.append(f"M2-6 Series64 Fn={target_fn:.2f}: |sink_err|={sink_err:.2f}%T > reg_bound {reg_sink_max:.1f}%T")
        if not pt_ok:
            ok = False
            failures.append(f"M2-6 Series64 Fn={target_fn:.2f}: |trim_err|={trim_err:.3f}deg > {gate_trim:.2f}deg")

    return ok, notes, failures, regressions


def main() -> int:
    ap = argparse.ArgumentParser(description="M2 Free-Surface Rankine BEM & Hydrostatics Equilibrium Validation")
    ap.add_argument("--backend", default="c", choices=["c", "metal"], help="Execution backend (c or metal parity)")
    ap.add_argument("--only", default="all", help="Comma-separated subset: kelvin,wigley,duncan,npl4b,athena,series64")
    ap.add_argument(
        "--mode",
        default="gates",
        choices=["gates", "regression"],
        help="Exit-code mode: 'gates' (default: exit 2 on regression, 1 on roadmap gate gap, 0 on all pass) or 'regression' (exit 2 on regression, 0 otherwise)",
    )
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    baselines = json.load(open(os.path.join(VAL_DIR, "baselines.json")))
    m2_gates = baselines["future_phase_gates"]["M2_rankine_fs"]
    reg_bounds = baselines["m2_regression_bounds"]
    g2_tol = float(baselines["gates"]["G2_backend_parity_rel"])
    valid_suites = {"kelvin", "wigley", "duncan", "npl4b", "athena", "series64"}
    suites = valid_suites if args.only == "all" else {s.strip() for s in args.only.split(",") if s.strip()}
    unknown = suites - valid_suites
    if unknown:
        raise ValueError(f"Unknown --only suite(s): {sorted(unknown)}; valid: {sorted(valid_suites)}")

    m2_numeric = {k: v for k, v in m2_gates.items() if not k.startswith("_")}
    print(f"Using lam CLI: {lam_bin} (backend={args.backend}, mode={args.mode}, suites={sorted(suites)})")
    print(f"Enforced M2_rankine_fs roadmap gates from validation/baselines.json: {json.dumps(m2_numeric)}")
    all_ok = True
    all_notes: list[str] = []
    all_failures: list[str] = []
    all_regressions: list[str] = []
    with tempfile.TemporaryDirectory(prefix="lam_m2_val_") as work_dir:
        kcache = KernelCache(lam_bin, work_dir, build_metal=(args.backend == "metal"))
        if "kelvin" in suites:
            ok, notes, fails, regrs = run_kelvin_benchmark(kcache, m2_gates, reg_bounds, g2_tol, args.backend)
            all_ok &= ok
            all_notes.extend(notes)
            all_failures.extend(fails)
            all_regressions.extend(regrs)
        if "wigley" in suites:
            ok, notes, fails, regrs = run_wigley_kajitani_benchmark(kcache, baselines, m2_gates, reg_bounds, g2_tol, args.backend)
            all_ok &= ok
            all_notes.extend(notes)
            all_failures.extend(fails)
            all_regressions.extend(regrs)
        if "duncan" in suites:
            ok, notes, fails, regrs = run_duncan_submerged_benchmark(kcache, m2_gates, reg_bounds)
            all_ok &= ok
            all_notes.extend(notes)
            all_failures.extend(fails)
            all_regressions.extend(regrs)
        if "npl4b" in suites:
            ok, notes, fails, regrs = run_npl4b_catamaran_benchmark(kcache, baselines, m2_gates, reg_bounds)
            all_ok &= ok
            all_notes.extend(notes)
            all_failures.extend(fails)
            all_regressions.extend(regrs)
        if "athena" in suites:
            ok, notes, fails, regrs = run_athena_benchmark(kcache, m2_gates, reg_bounds)
            all_ok &= ok
            all_notes.extend(notes)
            all_failures.extend(fails)
            all_regressions.extend(regrs)
        if "series64" in suites:
            ok, notes, fails, regrs = run_series64_benchmark(kcache, m2_gates, reg_bounds)
            all_ok &= ok
            all_notes.extend(notes)
            all_failures.extend(fails)
            all_regressions.extend(regrs)

    print("\n=== M2 Validation Summary ===")
    for n in all_notes:
        print(f"  - {n}")
    if all_regressions:
        print(f"\nREGRESSIONS vs m2_regression_bounds ({len(all_regressions)}):")
        for r in all_regressions:
            print(f"  [REGR] {r}")
    else:
        print("\nRegression check vs m2_regression_bounds: PASS (0 regressions)")
    if all_failures:
        print(f"\nKnown gaps to roadmap M2_rankine_fs gates ({len(all_failures)}):")
        for f in all_failures:
            print(f"  [GAP]  {f}")

    if all_regressions:
        print(f"Overall M2 validation: REGRESSION ({len(all_regressions)} regression(s), {len(all_failures)} roadmap gate failure(s))")
        return 2
    if args.mode == "regression":
        print(f"Overall M2 validation (regression mode): PASS (0 regressions; {len(all_failures)} known roadmap gate gap(s))")
        return 0
    if not all_ok:
        print(f"Overall M2 validation: FAIL ({len(all_failures)} roadmap gate failure(s), 0 regressions)")
        return 1
    print("Overall M2 validation: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
