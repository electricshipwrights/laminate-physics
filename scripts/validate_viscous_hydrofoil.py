#!/usr/bin/env python3
"""
U1_urans_foil Viscous Hydrofoil EFD Validation Suite (Metal GPU, `lam_interfoam` SDF).

Validates the sharp fluid-side GCIBM (`phi > 0`) + Spalding wall-law `lam_interfoam` solver
(bounded QUICK/LUST + TVD-MC momentum advection, matched binary open-fluid apertures in
`if1..if5`, connectivity-masked trilinear image-point reconstruction from `stdlib/cutcell.lam`,
and 5-point segment-sealed smooth aperture integration in `if6`) against the five
`future_phase_gates.U1_urans_foil` benchmarks in `validation/baselines.json` and
`validation/literature/literature_validation.json`:

  [naca0012]    U1-1. 2D symmetric NACA 0012 (Re_c = 3e6, alpha = 0, 4, 8 deg; c = 48,
                      optional `--fine` c = 96) vs Abbott & von Doenhoff (1959) &
                      NASA TMR Ladson (1988) lift/drag/symmetry benchmarks.
  [naca2412]    U1-2. 2D cambered NACA 2412 (Re_c = 3e6, alpha = -2, 0, +2, +5 deg;
                      c = 48, optional `--fine` c = 96) vs Abbott & von Doenhoff (1959)
                      `polar_re3e6` EFD table (pressure + Spalding skin-friction split).
  [helmbold]    U1-3. 3D finite NACA 0012 rectangular half-wings (AR = 4.0 & AR = 6.0,
                      rectilinear stretched SST, c/dz = 80, c/dx = 56, alpha = 0 & 5 deg,
                      Re_c = 1.5e6) vs Helmbold (1942) finite-wing lift-curve slope &
                      induced drag scaling (`--uniform` runs legacy c/dx = 32 LES).
  [freesurface] U1-4. 2D two-phase VOF submerged NACA 0012 (h/c = 2.50 -> 0.375,
                      alpha = 5 deg, Fn_c = 3.0, stretched SST + MYC-PLIC + MG-PCG,
                      c/dx = 48) vs Parkin, Perry & Wu (1956) / Wadlin et al. (1955)
                      high-Fn free-surface lift-loss theory (`--uniform` runs c/dx = 40).
  [amc0009]     U1-5. 3D tapered NACA 0009 hydrofoil hung from the ceiling of the AMC water
                      tunnel (0.6 m x 0.6 m section, Re = 1e6 on the 0.09 m mean chord,
                      alpha = 2, 4, 6 deg, stretched SST `s90` at c_mean/dz = 90.0;
                      `--fine` adds alpha = 4 deg on `s128` at c_mean/dz = 128.6) vs
                      Zarruk et al. (2014) measured lift and pitching moment (gated) and
                      drag (reported) in `validation/literature/zarruk_2014_amc_naca0009.json`.

The two 3D cases (U1-3, U1-5) use the sync-free multigrid pressure stage and run every angle at three
mirror-paired vertical grid offsets (0, -1/3 and +1/3 of a fine cell). Their gates score the mean over the
offsets and bound the spread, because lift depends on where the foil sits within a cell.

Usage:
  python3 scripts/validate_viscous_hydrofoil.py                    # all suites on Metal GPU (helmbold ~4.5 min, amc0009 ~5 min on an M4 Max)
  python3 scripts/validate_viscous_hydrofoil.py --strict           # enforce regression bounds in baselines.json
  python3 scripts/validate_viscous_hydrofoil.py --fine --strict    # also run c = 96 2D and s128 (c_mean/dz = 128.6) AMC convergence
  python3 scripts/validate_viscous_hydrofoil.py --only amc0009 --amc-re 0.6e6 --amc-alphas 2,4,6,8,10,10.5,12 --amc-aligned
  python3 scripts/validate_viscous_hydrofoil.py --only naca2412,freesurface
  python3 scripts/validate_viscous_hydrofoil.py --json-out /tmp/u1_foil.json

Exit codes:
  0: all requested regression checks passed (or non-strict diagnostic mode)
  2: one or more `--strict` regression bounds in `validation/baselines.json` failed
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_lam_interfoam import sdf_face_openings
from lam_cache import compute_source_digest, user_work_dir, verify_work_digest, write_work_digest
from lam_cli import find_lam_bin
from lam_sim import compile_kernel, compile_pipeline
from sdf_foil_py import Foil3D
from stretched_grid import (
    _geom_series_sum,
    _solve_stretch_ratio,
    make_foil_chord_axis,
    make_stretched_axis,
    make_stretched_grid_3d,
)
from validate_interfoam_sdf import (
    CORPUS as IF_CORPUS,
    INACTIVE_FOIL,
    apply_solid_vel_init,
    far_away_hull,
    pack_foil3d_f32,
    pack_pose_f32,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
)

LIT_PATH = os.path.join(ROOT, "validation", "literature", "literature_validation.json")
LADSON_PATH = os.path.join(ROOT, "validation", "literature", "naca0012_ladson_tmr.json")
AMC_PATH = os.path.join(ROOT, "validation", "literature", "zarruk_2014_amc_naca0009.json")
BASELINES_PATH = os.path.join(ROOT, "validation", "baselines.json")

# Pressure stage of the 3D foil cases. On the Helmbold AR = 4 wing one sync-free multigrid cycle per step gives the same
# lift to four digits as 64 or 256 Jacobi sweeps and runs about 3x faster than 64.
PRGH_3D_STAGE = "if4_sdf_prgh_mg:1"
PRGH_3D_STRETCHED_STAGE = "if4_sdf_stretched_prgh_mg:1"

# Vertical grid offsets, in fine-band cells, at which every 3D foil case is run. Lift from an immersed-boundary solver
# depends on where the foil sits within a cell, most of all where its trailing edge is thinner than a cell, so one
# offset is a single sample from a scatter. The suite scores the mean over these offsets and bounds the spread.
# Using (0, -1/3, +1/3) samples the same {0, 1/3, 2/3} (mod 1) sub-cell phases inside the uniform fine core while
# mapping exactly onto itself under z -> -z across the entire symmetric stretched domain, so a symmetric foil at zero
# incidence cancels to zero lift in the mean on both uniform and stretched grids.
Z_OFFSETS_3D = (0.0, -1.0 / 3.0, 1.0 / 3.0)


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals)


def _spread(vals: list[float], ref: float) -> float:
    """Largest minus smallest value over the grid offsets, as a fraction of the reference value."""
    return (max(vals) - min(vals)) / abs(ref)


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def naca4_contour(m: float, p: float, t: float, n_side: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """Closed-TE NACA 4-digit contour (x, z) in chord units [0, 1], cosine-clustered at LE & TE."""
    beta = np.linspace(0.0, math.pi, n_side)
    xc = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * t * (
        0.2969 * np.sqrt(np.maximum(xc, 0.0))
        - 0.1260 * xc
        - 0.3516 * xc**2
        + 0.2843 * xc**3
        - 0.1036 * xc**4
    )
    # Clamp exact LE/TE half-thickness so float64 rounding (~-1.67e-17 at xc=1)
    # never flips the ray-caster sign along the exact z = z_qc centerline.
    yt[0] = 0.0
    yt[-1] = 0.0
    if m > 0.0 and p > 0.0:
        yc = np.where(xc < p, (m / p**2) * (2 * p * xc - xc**2), (m / (1 - p) ** 2) * ((1 - 2 * p) + 2 * p * xc - xc**2))
        dyc = np.where(xc < p, (2 * m / p**2) * (p - xc), (2 * m / (1 - p) ** 2) * (p - xc))
        yc[0] = 0.0
        yc[-1] = 0.0
    else:
        yc = np.zeros_like(xc)
        dyc = np.zeros_like(xc)
    th = np.arctan(dyc)
    xu, zu = xc - yt * np.sin(th), yc + yt * np.cos(th)
    xl, zl = xc + yt * np.sin(th), yc - yt * np.cos(th)
    return np.concatenate([xu[::-1], xl[1:], xu[-1:]]), np.concatenate([zu[::-1], zl[1:], zu[-1:]])


def naca4_sdf_2d(
    X: np.ndarray,
    Z: np.ndarray,
    m: float,
    p: float,
    t: float,
    chord: float,
    alpha_deg: float,
    x_qc: float,
    z_qc: float,
) -> np.ndarray:
    """Exact 2D signed distance to NACA 4-digit section pitched +alpha_deg (nose-up) about quarter-chord."""
    a = math.radians(alpha_deg)
    ca, sa = math.cos(a), math.sin(a)
    xw, zw = X - x_qc, Z - z_qc
    xb = (xw * ca - zw * sa) / chord + 0.25
    zb = (xw * sa + zw * ca) / chord
    px, pz = naca4_contour(m, p, t, n_side=160)
    ax, az = px[:-1], pz[:-1]
    bx, bz = px[1:], pz[1:]
    ex, ez = bx - ax, bz - az
    e2 = np.maximum(ex * ex + ez * ez, 1e-24)

    flat_x, flat_z = xb.reshape(-1), zb.reshape(-1)
    # Exact segment SDF inside narrow band around foil; safe lower bound outside where phi >> 0.65*dx
    near_mask = (flat_x >= -0.15) & (flat_x <= 1.15) & (np.abs(flat_z) <= 0.25)
    near_idx = np.flatnonzero(near_mask)
    dx_box = np.maximum(np.maximum(-flat_x, flat_x - 1.0), 0.0)
    dz_box = np.maximum(np.abs(flat_z) - 0.15, 0.0)
    dist_flat = np.hypot(dx_box, dz_box) * chord
    if near_idx.size > 0:
        d2_min = np.full(near_idx.size, 1e30, dtype=np.float64)
        inside = np.zeros(near_idx.size, dtype=bool)
        nx_f, nz_f = flat_x[near_idx], flat_z[near_idx]
        chunk = 4096
        for s in range(0, near_idx.size, chunk):
            fx = nx_f[s : s + chunk, None]
            fz = nz_f[s : s + chunk, None]
            wx = fx - ax[None, :]
            wz = fz - az[None, :]
            proj = np.clip((wx * ex[None, :] + wz * ez[None, :]) / e2[None, :], 0.0, 1.0)
            dx_s = wx - proj * ex[None, :]
            dz_s = wz - proj * ez[None, :]
            d2_min[s : s + chunk] = np.min(dx_s * dx_s + dz_s * dz_s, axis=1)
            cond = ((az[None, :] > fz) != (bz[None, :] > fz)) & (
                fx < (bx[None, :] - ax[None, :]) * (fz - az[None, :]) / np.where(np.abs(bz - az) > 1e-15, bz - az, 1e-15)[None, :] + ax[None, :]
            )
            inside[s : s + chunk] = (np.sum(cond, axis=1) % 2) == 1
        d_near = np.sqrt(d2_min) * chord
        dist_flat[near_idx] = np.where(inside, -d_near, d_near)
    return dist_flat.reshape(X.shape)


def _ensure_cache_root(lam_bin: str, work_root: str) -> str:
    digest = compute_source_digest(lam_bin, IF_CORPUS, "u1_viscous_hydrofoil_v7")
    fresh = False
    try:
        verify_work_digest(work_root, digest)
        fresh = True
    except RuntimeError:
        fresh = False
    if not fresh:
        os.makedirs(work_root, exist_ok=True)
        # Clear stale compiled binaries when Laminate sources changed
        for name in os.listdir(work_root):
            p = os.path.join(work_root, name)
            if os.path.isdir(p):
                import shutil
                shutil.rmtree(p)
        write_work_digest(work_root, digest)
    return work_root


def _ensure_if6(lam_bin: str, work_root: str) -> str:
    ddir = os.path.join(work_root, "if6")
    if not os.path.isfile(os.path.join(ddir, "bench_metal")):
        compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_two_phase_forces", ddir, dims="N=1", build_sim=False, allow_cli_dims=True)
    return ddir


def _ensure_if6_stretched(lam_bin: str, work_root: str) -> str:
    ddir = os.path.join(work_root, "if6_stretched")
    if not os.path.isfile(os.path.join(ddir, "bench_metal")):
        compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces", ddir, dims="N=1", build_sim=False, allow_cli_dims=True)
    return ddir


def _ensure_if6_wrench(lam_bin: str, work_root: str) -> str:
    wdir = os.path.join(work_root, "if6_wrench")
    if not os.path.isfile(os.path.join(wdir, "bench_metal")):
        compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_forces_moments", wdir, dims="N=1", build_sim=False, allow_cli_dims=True)
    return wdir


def _ensure_if6_stretched_wrench(lam_bin: str, work_root: str) -> str:
    wdir = os.path.join(work_root, "if6_stretched_wrench")
    if not os.path.isfile(os.path.join(wdir, "bench_metal")):
        compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_forces_moments", wdir, dims="N=1", build_sim=False, allow_cli_dims=True)
    return wdir


def _ensure_if6_stretched_trans(lam_bin: str, work_root: str) -> str:
    ddir = os.path.join(work_root, "if6_stretched_trans")
    if not os.path.isfile(os.path.join(ddir, "bench_metal")):
        compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_two_phase_forces_trans", ddir, dims="N=1", build_sim=False, allow_cli_dims=True)
    return ddir


def _ensure_if6_stretched_wrench_trans(lam_bin: str, work_root: str) -> str:
    wdir = os.path.join(work_root, "if6_stretched_wrench_trans")
    if not os.path.isfile(os.path.join(wdir, "bench_metal")):
        compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_stretched_forces_moments_trans", wdir, dims="N=1", build_sim=False, allow_cli_dims=True)
    return wdir


def _wall_bounded_stretched_axis(
    lo: float,
    hi: float,
    fine_lo: float,
    fine_hi: float,
    h_fine: float,
    n_lo: int,
    n_hi: int,
    max_ratio: float = 1.15,
    snap_face: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a 1D stretched axis `(centers, widths)` whose interior fluid cells `1..-2` span `[lo, hi]`
    exactly, flanked by 1 solid-wall ghost cell at index `0` and index `-1` (`faces_fluid = [lo, ..., hi]`).
    """
    if snap_face is not None:
        k_lo = math.floor((fine_lo - snap_face) / h_fine + 1e-9)
        k_hi = math.ceil((fine_hi - snap_face) / h_fine - 1e-9)
        fine_lo_adj = snap_face + k_lo * h_fine
        fine_hi_adj = snap_face + k_hi * h_fine
        n_fine = max(1, k_hi - k_lo)
    else:
        n_fine = max(1, int(round((fine_hi - fine_lo) / h_fine)))
        mid = 0.5 * (fine_lo + fine_hi)
        fine_lo_adj = mid - 0.5 * n_fine * h_fine
        fine_hi_adj = mid + 0.5 * n_fine * h_fine

    need_lo = max(0.0, fine_lo_adj - lo)
    need_hi = max(0.0, hi - fine_hi_adj)
    if n_lo == 0 and need_lo > 1e-9:
        raise ValueError(f"n_lo=0 requires fine_lo_adj ({fine_lo_adj}) == lo ({lo})")
    if n_hi == 0 and need_hi > 1e-9:
        raise ValueError(f"n_hi=0 requires fine_hi_adj ({fine_hi_adj}) == hi ({hi})")
    if n_lo > 0 and _geom_series_sum(h_fine, max_ratio, n_lo) < need_lo - 1e-9:
        raise ValueError(f"n_lo={n_lo} at max_ratio={max_ratio} cannot span {need_lo:.4f} m")
    if n_hi > 0 and _geom_series_sum(h_fine, max_ratio, n_hi) < need_hi - 1e-9:
        raise ValueError(f"n_hi={n_hi} at max_ratio={max_ratio} cannot span {need_hi:.4f} m")

    r_lo = _solve_stretch_ratio(h_fine, n_lo, need_lo, max_ratio) if n_lo > 0 else 1.0
    r_hi = _solve_stretch_ratio(h_fine, n_hi, need_hi, max_ratio) if n_hi > 0 else 1.0
    w_lo = [h_fine * (r_lo ** (n_lo - k)) for k in range(n_lo)]
    w_mid = [h_fine] * n_fine
    w_hi = [h_fine * (r_hi ** (k + 1)) for k in range(n_hi)]
    w_fl = np.array(w_lo + w_mid + w_hi, dtype=np.float64)
    w_all = np.concatenate([[w_fl[0]], w_fl, [w_fl[-1]]])
    faces = np.empty(len(w_all) + 1, dtype=np.float64)
    faces[0] = lo - w_all[0]
    faces[1:] = faces[0] + np.cumsum(w_all)
    assert abs(faces[1] - lo) < 1e-7 and abs(faces[-2] - hi) < 1e-7, (faces[1], lo, faces[-2], hi)
    centers = 0.5 * (faces[:-1] + faces[1:])
    ratios = np.maximum(w_all[1:] / w_all[:-1], w_all[:-1] / w_all[1:])
    assert float(np.max(ratios)) <= max_ratio + 1e-5, f"Stretch ratio {np.max(ratios):.4f} > {max_ratio}"
    return centers, w_all


def _sdf_stretched_geom_2d(
    xs: np.ndarray,
    wx: np.ndarray,
    zs: np.ndarray,
    wz: np.ndarray,
    ny: int,
    dy: float,
    bc: np.ndarray,
    m: float,
    p: float,
    t: float,
    chord: float,
    alpha_deg: float,
    x_qc: float,
    z_qc: float,
    eps_scale: float = 0.65,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact 2D stretched `(phi, chi, ops)` matching `if0_sdf_stretched_two_level_craft_geom`
    (anisotropic 5x5 east-face quadrature + 5-point segment thin-foil sealing).
    """
    nx, nz = len(xs), len(zs)
    dims = (nx, ny, nz)
    X2, Z2 = np.meshgrid(xs, zs, indexing="ij")
    phi2 = naca4_sdf_2d(X2, Z2, m, p, t, chord, alpha_deg, x_qc, z_qc)
    wx2 = wx[:, None]
    wz2 = wz[None, :]
    wx_p = np.roll(wx, -1)[:, None]
    wz_p = np.roll(wz, -1)[None, :]
    dmin2 = np.minimum(np.minimum(wx2, wz2), dy)
    eps_tie = 1.0e-4 * dmin2
    su_vals = (-0.4, -0.2, 0.0, 0.2, 0.4)

    # +x face: tangential axes (y, z); phi independent of y -> 5 z-samples * 5
    X_xfc = (xs + 0.5 * wx)[:, None]
    df_x = np.maximum(np.minimum(dy, wz2), 1.0e-6)
    area_x = np.zeros_like(phi2)
    for sv in su_vals:
        area_x += 5.0 * np.clip(0.5 + naca4_sdf_2d(np.broadcast_to(X_xfc, (nx, nz)), Z2 + sv * wz2, m, p, t, chord, alpha_deg, x_qc, z_qc) * (5.0 / df_x), 0.0, 1.0)
    fc_x = np.full_like(phi2, np.inf)
    for seg_dx in (-wx2 / 3.0, -wx2 / 6.0, 0.0 * wx2, wx_p / 6.0, wx_p / 3.0):
        fc_x = np.minimum(fc_x, naca4_sdf_2d(np.broadcast_to(X_xfc + seg_dx, (nx, nz)), Z2, m, p, t, chord, alpha_deg, x_qc, z_qc))

    # +y face: tangential axes (x, z)
    df_y = np.maximum(np.minimum(wx2, wz2), 1.0e-6)
    area_y = np.zeros_like(phi2)
    for su in su_vals:
        for sv in su_vals:
            area_y += np.clip(0.5 + naca4_sdf_2d(X2 + su * wx2, Z2 + sv * wz2, m, p, t, chord, alpha_deg, x_qc, z_qc) * (5.0 / df_y), 0.0, 1.0)
    fc_y = phi2  # periodic y-extruded section: constant along y

    # +z face: tangential axes (x, y); phi independent of y -> 5 x-samples * 5
    Z_zfc = (zs + 0.5 * wz)[None, :]
    df_z = np.maximum(np.minimum(wx2, dy), 1.0e-6)
    area_z = np.zeros_like(phi2)
    for su in su_vals:
        area_z += 5.0 * np.clip(0.5 + naca4_sdf_2d(X2 + su * wx2, np.broadcast_to(Z_zfc, (nx, nz)), m, p, t, chord, alpha_deg, x_qc, z_qc) * (5.0 / df_z), 0.0, 1.0)
    fc_z = np.full_like(phi2, np.inf)
    for seg_dz in (-wz2 / 3.0, -wz2 / 6.0, 0.0 * wz2, wz_p / 6.0, wz_p / 3.0):
        fc_z = np.minimum(fc_z, naca4_sdf_2d(X2, np.broadcast_to(Z_zfc + seg_dz, (nx, nz)), m, p, t, chord, alpha_deg, x_qc, z_qc))

    def seal_2d(area, fc_m, ax_2d):
        if ax_2d is None:
            p_ll = p_l = p_r = p_rr = phi2
        else:
            p_ll = np.roll(phi2, 1, axis=ax_2d)
            p_l = phi2
            p_r = np.roll(phi2, -1, axis=ax_2d)
            p_rr = np.roll(phi2, -2, axis=ax_2d)
        thin_b = (p_l > 0.0) & (p_r > 0.0) & (fc_m <= 0.0)
        thin_l = (p_l <= 0.0) & (p_ll > 0.0) & (p_r > 0.0) & (p_r <= p_ll + eps_tie)
        thin_r = (p_r <= 0.0) & (p_l > 0.0) & (p_rr > 0.0) & (p_l <= p_rr + eps_tie)
        return np.where(thin_b | thin_l | thin_r, 0.0, area / 25.0)

    ox2 = seal_2d(area_x, fc_x, 0)
    oy2 = seal_2d(area_y, fc_y, None)
    oz2 = seal_2d(area_z, fc_z, 1)
    phi3 = np.broadcast_to(phi2[:, None, :], dims).astype(np.float32)
    dmin3 = np.broadcast_to(dmin2[:, None, :], dims)
    fl = (bc > -0.5).astype(np.float64)
    sig = np.clip(0.5 - phi3.astype(np.float64) / (2.0 * eps_scale * dmin3), 0.0, 1.0)
    chi3 = (sig * sig * (3.0 - 2.0 * sig) * fl).astype(np.float32)
    ops3 = np.stack(
        [np.broadcast_to(ox2[:, None, :], dims), np.broadcast_to(oy2[:, None, :], dims), np.broadcast_to(oz2[:, None, :], dims)],
        axis=-1,
    ).astype(np.float32)
    return phi3, chi3, ops3


def _ensure_pipeline(lam_bin: str, work_root: str, tag: str, sched: str, n_cells: int) -> str:
    pdir = os.path.join(work_root, tag)
    if not os.path.isfile(os.path.join(pdir, "pipe_metal")):
        compile_pipeline(lam_bin, IF_CORPUS, sched, n_cells, pdir)
    return pdir


def _run_if6_diag(ddir: str, st: np.ndarray, tail: np.ndarray, n_cells: int) -> tuple[float, float, float]:
    in_d, out_d = os.path.join(ddir, "din.bin"), os.path.join(ddir, "dout.bin")
    with open(in_d, "wb") as f:
        st.astype(np.float32, copy=False).tofile(f)
        tail.tofile(f)
    subprocess.run([os.path.join(ddir, "bench_metal"), in_d, out_d, "1", f"N={n_cells}"], check=True, capture_output=True)
    with open(out_d, "rb") as f:
        wvol, _, _, _, fx, fz = struct.unpack("<6f", f.read(24))
    return float(wvol), float(fx), float(fz)


def _run_if6_wrench(
    wdir: str,
    ddir: str,
    st: np.ndarray,
    tail: np.ndarray,
    dims: tuple[int, int, int],
    origin: tuple[float, float, float],
    xref: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[float, float, float, float, float]:
    """
    Native 6-component `if6_sdf_forces_moments` wrench `(fx, fz, my, fx_v, fz_v)` about `xref`
    (nose-up positive `my = sum((z - z_ref)*fx - (x - x_ref)*fz)` including surface wall shear),
    paired with a `p_rgh = 0` pass for viscous skin-friction `(fx_v, fz_v)`.
    """
    n_cells = dims[0] * dims[1] * dims[2]
    in_w, out_w = os.path.join(wdir, "win.bin"), os.path.join(wdir, "wout.bin")
    with open(in_w, "wb") as f:
        st.astype(np.float32, copy=False).tofile(f)
        tail.tofile(f)
        np.array([*origin, *xref], dtype=np.float32).tofile(f)
    subprocess.run([os.path.join(wdir, "bench_metal"), in_w, out_w, "1", f"N={n_cells}"], check=True, capture_output=True)
    with open(out_w, "rb") as f:
        _, _, fx, _, fz, _, my, _ = struct.unpack("<8f", f.read(32))
    st_v = st.reshape(dims + (15,)).copy()
    st_v[..., 9] = 0.0
    _, fx_v, fz_v = _run_if6_diag(ddir, st_v, tail, n_cells)
    return float(fx), float(fz), float(my), float(fx_v), float(fz_v)


def _run_if6_stretched_wrench(
    wdir: str,
    ddir: str,
    st: np.ndarray,
    pos: np.ndarray,
    tail: np.ndarray,
    dims: tuple[int, int, int],
    xref: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[float, float, float, float, float]:
    """
    Native 6-component `if6_sdf_stretched_forces_moments` wrench `(fx, fz, my, fx_v, fz_v)` about `xref`
    on rectilinear stretched grids (`IfSdfSCell`, 18 floats/cell).
    """
    n_cells = dims[0] * dims[1] * dims[2]
    in_w, out_w = os.path.join(wdir, "win.bin"), os.path.join(wdir, "wout.bin")
    with open(in_w, "wb") as f:
        st.astype(np.float32, copy=False).tofile(f)
        pos.astype(np.float32, copy=False).tofile(f)
        tail.tofile(f)
        np.array(xref, dtype=np.float32).tofile(f)
    subprocess.run([os.path.join(wdir, "bench_metal"), in_w, out_w, "1", f"N={n_cells}"], check=True, capture_output=True)
    with open(out_w, "rb") as f:
        _, _, fx, _, fz, _, my, _ = struct.unpack("<8f", f.read(32))
    st_v = st.reshape(dims + (18,)).copy()
    st_v[..., 9] = 0.0
    _, fx_v, fz_v = _run_if6_diag(ddir, st_v, tail, n_cells)
    return float(fx), float(fz), float(my), float(fx_v), float(fz_v)


def _run_if6_diag_trans(
    ddir: str,
    st: np.ndarray,
    gt: np.ndarray,
    tail9: np.ndarray,
    tu_pct: float,
    n_cells: int,
    shear_only: bool = False,
) -> tuple[float, float, float]:
    in_d, out_d = os.path.join(ddir, "din.bin"), os.path.join(ddir, "dout.bin")
    with open(in_d, "wb") as f:
        st.astype(np.float32, copy=False).tofile(f)
        gt.astype(np.float32, copy=False).tofile(f)
        tail9.astype(np.float32, copy=False).tofile(f)
        np.array([tu_pct, 1.0 if shear_only else 0.0], dtype=np.float32).tofile(f)
    subprocess.run([os.path.join(ddir, "bench_metal"), in_d, out_d, "1", f"N={n_cells}"], check=True, capture_output=True)
    with open(out_d, "rb") as f:
        vol, _, _, _, fx, fz = struct.unpack("<6f", f.read(24))
    return float(vol), float(fx), float(fz)


def _run_if6_stretched_wrench_trans(
    wdir: str,
    ddir: str,
    st: np.ndarray,
    gt: np.ndarray,
    pos: np.ndarray,
    tail9: np.ndarray,
    tu_pct: float,
    dims: tuple[int, int, int],
    xref: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[float, float, float, float, float]:
    n_cells = dims[0] * dims[1] * dims[2]
    in_w, out_w = os.path.join(wdir, "win.bin"), os.path.join(wdir, "wout.bin")
    with open(in_w, "wb") as f:
        st.astype(np.float32, copy=False).tofile(f)
        gt.astype(np.float32, copy=False).tofile(f)
        pos.astype(np.float32, copy=False).tofile(f)
        tail9.astype(np.float32, copy=False).tofile(f)
        np.array(xref, dtype=np.float32).tofile(f)
        np.array([tu_pct, 0.0], dtype=np.float32).tofile(f)
    subprocess.run([os.path.join(wdir, "bench_metal"), in_w, out_w, "1", f"N={n_cells}"], check=True, capture_output=True)
    with open(out_w, "rb") as f:
        _, _, fx, _, fz, _, my, _ = struct.unpack("<8f", f.read(32))
    # Extract viscous wall shear without mutating `p_rgh`, preserving true `grad(p_rgh)` / `lambda_theta`.
    _, fx_v, fz_v = _run_if6_diag_trans(ddir, st, gt, tail9, tu_pct, n_cells, shear_only=True)
    return float(fx), float(fz), float(my), float(fx_v), float(fz_v)


def _run_2d_naca_polar(
    lam_bin: str,
    work_root: str,
    name: str,
    m: float,
    p: float,
    t: float,
    points: list[tuple[float, float, float]],
    c_cells: int,
    n_p: int = 64,
    modes: tuple[str, ...] = ("les", "sa"),
    n_transits: float = 8.0,
) -> dict:
    _ = n_p  # Retained for caller compatibility (e.g. validate_kw_sst.py); 2D polars use PRGH_3D_STAGE.
    chord = 0.50
    U = 6.0  # Re_c = 3.0e6 (nu = 1e-6 m^2/s)
    rho = 1000.0
    dx = chord / c_cells
    nx, ny, nz = int(round(6.0 * c_cells)), 4, int(round(5.0 * c_cells))
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    dt = 0.35 * dx / U
    n_steps = int(round(n_transits * chord / (U * dt)))
    qS = 0.5 * rho * U * U * chord * (ny * dx)
    x_qc, z_qc = 2.0 * chord, 0.5 * nz * dx
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    zs = (np.arange(nz, dtype=np.float64) + 0.5) * dx
    X2, Z2 = np.meshgrid(xs, zs, indexing="ij")

    sp_in, sp_out = max(8, c_cells // 3), max(16, (2 * c_cells) // 3)
    bc = np.zeros(dims, dtype=np.float32)
    for i in range(nx):
        if i < sp_in:
            bc[i, :, :] = ((sp_in - i) / float(sp_in)) ** 2 * 0.65
        elif i >= nx - sp_out:
            bc[i, :, :] = ((i - (nx - sp_out) + 1) / float(sp_out)) ** 2 * 0.65
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -1.0
    fl = (bc > -0.5).astype(np.float32)
    tail = np.array([nx, ny, nz, dt, dx, U, 0.0, 0.78, 0.58], dtype=np.float32)

    ddir = _ensure_if6(lam_bin, work_root)
    pipes = {
        mode: _ensure_pipeline(
            lam_bin,
            work_root,
            f"pipe_2d_c{c_cells}_{mode}_mg",
            f"if2_sdf_mom_{mode}_predict:1,if3_sdf_prgh_rhs_init:1,{PRGH_3D_STAGE},if5_sdf_vel_correct:1",
            n_cells,
        )
        for mode in modes
    }

    print(f"\n=== 2D {name} (Re=3e6, c/dx={c_cells}, {nx}x{ny}x{nz}, MG, {n_steps} steps) ===", flush=True)
    out_modes: dict[str, list[dict]] = {mode: [] for mode in modes}
    for alpha, cl_efd, cd_efd in points:
        def phi_at(off, a=alpha):
            d2 = naca4_sdf_2d(X2 + off[0] * dx, Z2 + off[2] * dx, m, p, t, chord, a, x_qc, z_qc)
            return np.broadcast_to(d2[:, None, :], dims)

        phi = phi_at((0.0, 0.0, 0.0))
        sig = np.clip(0.5 - phi / (2.0 * 0.65 * dx), 0.0, 1.0)
        chi = (sig * sig * (3.0 - 2.0 * sig) * fl).astype(np.float32)
        ops = sdf_face_openings(phi_at, dx, bc=bc).astype(np.float32)
        st0 = np.zeros(dims + (15,), dtype=np.float32)
        st0[..., 0] = fl
        st0[..., 1] = 1e-5 * fl
        st0[..., 2] = -1e-3
        st0[..., 3] = bc
        st0[..., 4] = phi.astype(np.float32)
        st0[..., 5] = chi
        st0[..., 6] = U * fl
        st0[..., 12:15] = ops
        st0 = apply_solid_vel_init(st0, dx)

        for mode in modes:
            pdir = pipes[mode]
            in_p = os.path.join(pdir, f"in_{name}_{alpha}.bin")
            out_p = os.path.join(pdir, f"out_{name}_{alpha}.bin")
            with open(in_p, "wb") as f:
                st0.tofile(f)
                tail.tofile(f)
            t0 = time.perf_counter()
            subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, str(n_steps)], check=True, capture_output=True)
            t_gpu = time.perf_counter() - t0
            st = np.fromfile(out_p, dtype=np.float32)
            _, fx, fz = _run_if6_diag(ddir, st, tail, n_cells)
            st_v = st.reshape(dims + (15,)).copy()
            st_v[..., 9] = 0.0
            _, fx_v, _ = _run_if6_diag(ddir, st_v, tail, n_cells)
            cl = fz / qS
            cd = fx / qS
            cd_v = fx_v / qS
            cd_p = cd - cd_v
            cl_rel = abs(cl - cl_efd) / abs(cl_efd) if abs(cl_efd) > 0.05 else abs(cl - cl_efd)
            cd_rel = abs(cd - cd_efd) / abs(cd_efd)
            row = {
                "alpha_deg": alpha,
                "CL": round(cl, 5),
                "CD": round(cd, 5),
                "CD_p": round(cd_p, 5),
                "CD_v": round(cd_v, 5),
                "L_over_D": round(cl / max(cd, 1e-9), 2),
                "CL_efd": cl_efd,
                "CD_efd": cd_efd,
                "CL_rel_err": round(cl_rel, 4),
                "CD_rel_err": round(cd_rel, 4),
                "gpu_s": round(t_gpu, 2),
            }
            out_modes[mode].append(row)
            cl_str = f"{(cl - cl_efd) / cl_efd:+.1%}" if abs(cl_efd) > 0.05 else f"{cl - cl_efd:+.4f}"
            print(
                f"  [{mode.upper()}] a={alpha:+4.1f} | CL={cl:+.4f} (EFD {cl_efd:+.2f}, {cl_str:>7s}) | "
                f"CD={cd:.4f} [Cp={cd_p:.4f}+Cf={cd_v:.4f}] (EFD {cd_efd:.4f}, {(cd - cd_efd) / cd_efd:+.1%}) | "
                f"L/D={cl / max(cd, 1e-9):5.1f} ({t_gpu:.1f}s)",
                flush=True,
            )
    return {"section": name, "c_cells": c_cells, "pressure_stage": PRGH_3D_STAGE, "n_steps": n_steps, "modes": out_modes}


def _stretched_sponge_bc(
    cx: np.ndarray,
    dims: tuple[int, int, int],
    x_in_end: float,
    x_out_start: float,
    strength: float = 0.65,
) -> np.ndarray:
    """Quadratic inlet/outlet momentum sponge defined by physical coordinates so stretched ramps never encroach on the foil."""
    bc = np.zeros(dims, dtype=np.float32)
    x0, x1 = float(cx[0]), float(cx[-1])
    span_in = max(x_in_end - x0, 1e-6)
    span_out = max(x1 - x_out_start, 1e-6)
    for i, x in enumerate(cx):
        xf = float(x)
        if xf < x_in_end:
            t = (x_in_end - xf) / span_in
            bc[i, :, :] = float(t * t * strength)
        elif xf > x_out_start:
            t = (xf - x_out_start) / span_out
            bc[i, :, :] = float(t * t * strength)
    return bc


def _run_2d_naca_polar_stretched(
    lam_bin: str,
    work_root: str,
    name: str,
    m: float,
    p: float,
    t: float,
    points: list[tuple[float, float, float]],
    c_dz: int,
    c_dx_le: int,
    c_dx_te: int,
    c_dx_mid: int,
    modes: tuple[str, ...] = ("les", "sa", "sst"),
    n_transits: float = 8.0,
    z_offsets: tuple[float, ...] = (0.0,),
) -> dict:
    """Rectilinear stretched-grid 2D section polar (`IfSdfSCell`, dual LE/TE focus + fine thickness core)."""
    chord = 0.50
    U = 6.0  # Re_c = 3.0e6 (nu = 1e-6 m^2/s)
    rho = 1000.0
    dz_fine = chord / c_dz
    dx_le = chord / c_dx_le
    dx_te = chord / c_dx_te
    dx_mid = chord / c_dx_mid
    ny = 4
    dy = chord / 48.0
    cx, wx, _ = make_foil_chord_axis(
        -0.27 * chord, -0.18 * chord, dx_le,
        0.65 * chord, 0.78 * chord, dx_te,
        lo_target=-2.2 * chord, hi_target=4.0 * chord,
        dx_mid_max=dx_mid, r_mid=1.14, max_ratio=1.15, align_mult=16,
    )
    nz_side = 32 if c_dz >= 120 else 30
    cz0, wz = _wall_bounded_stretched_axis(
        -5.0 * chord, 5.0 * chord, -0.10 * chord, 0.16 * chord,
        dz_fine, nz_side, nz_side, max_ratio=1.15, snap_face=0.0,
    )
    cy = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    wy = np.full(ny, dy, dtype=np.float64)
    dims = (len(cx), ny, len(cz0))
    nx, _, nz = dims
    n_cells = nx * ny * nz
    dx_min = float(min(np.min(wx), dz_fine))
    # Keep max 3D Courant number below 0.55 around high-AoA leading-edge suction peaks
    # so `denomAdv == 1.0` and `wQuick == 1.0` (no spurious Euler/advection damping).
    dt = 0.22 * dx_min / U
    n_steps = int(round(n_transits * chord / (U * dt)))
    qS = 0.5 * rho * U * U * chord * (ny * dy)

    bc = _stretched_sponge_bc(cx, dims, x_in_end=-1.25 * chord, x_out_start=2.25 * chord)
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -1.0
    fl = (bc > -0.5).astype(np.float32)
    _, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz0, wz)
    tail = np.array([nx, ny, nz, dt, dz_fine, U, 0.0, 0.78, 0.58], dtype=np.float32)

    ddir = _ensure_if6_stretched(lam_bin, work_root)
    pipes = {
        mode: _ensure_pipeline(
            lam_bin,
            work_root,
            f"pipe_s2d_c{c_dz}_{nx}x{nz}_{mode}_mg",
            f"if2_sdf_stretched_mom_{mode}_predict:1,if3_sdf_stretched_prgh_rhs_init:1,{PRGH_3D_STRETCHED_STAGE},if5_sdf_stretched_vel_correct:1",
            n_cells,
        )
        for mode in modes
    }

    print(
        f"\n=== 2D {name} (stretched, Re=3e6, c/dz={c_dz}, c/dx_LE={round(chord / float(np.min(wx)))}, "
        f"{nx}x{ny}x{nz}, MG, {n_steps} steps) ===",
        flush=True,
    )
    out_modes: dict[str, list[dict]] = {mode: [] for mode in modes}
    for alpha, cl_efd, cd_efd in points:
        offs = (0.0,) if (m == 0.0 and alpha == 0.0) else z_offsets
        for mode in modes:
            pdir = pipes[mode]
            cls, cds, cdvs = [], [], []
            t_gpu = 0.0
            for z_off in offs:
                cz = cz0 + z_off * dz_fine
                phi3, chi3, ops3 = _sdf_stretched_geom_2d(cx, wx, cz, wz, ny, dy, bc, m, p, t, chord, alpha, 0.0, 0.0, 0.65)
                st0 = np.zeros(dims + (18,), dtype=np.float32)
                st0[..., 0] = fl
                st0[..., 1] = 1e-5 * fl
                st0[..., 2] = -1e-3
                st0[..., 3] = bc
                st0[..., 4] = phi3
                st0[..., 5] = chi3
                st0[..., 6] = U * fl
                st0[..., 12:15] = ops3
                st0[..., 15:18] = dxyz
                solid = st0[..., 4] <= 0.0
                st0[..., 6][solid] = 0.0
                in_p = os.path.join(pdir, f"in_{name}_{alpha}.bin")
                out_p = os.path.join(pdir, f"out_{name}_{alpha}.bin")
                with open(in_p, "wb") as f:
                    st0.tofile(f)
                    tail.tofile(f)
                t0 = time.perf_counter()
                subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, str(n_steps)], check=True, capture_output=True)
                t_gpu += time.perf_counter() - t0
                st = np.fromfile(out_p, dtype=np.float32)
                _, fx, fz = _run_if6_diag(ddir, st, tail, n_cells)
                st_v = st.reshape(dims + (18,)).copy()
                st_v[..., 9] = 0.0
                _, fx_v, _ = _run_if6_diag(ddir, st_v, tail, n_cells)
                cls.append(fz / qS)
                cds.append(fx / qS)
                cdvs.append(fx_v / qS)
            cl = _mean(cls)
            cd = _mean(cds)
            cd_v = _mean(cdvs)
            cd_p = cd - cd_v
            cl_rel = abs(cl - cl_efd) / abs(cl_efd) if abs(cl_efd) > 0.05 else abs(cl - cl_efd)
            cd_rel = abs(cd - cd_efd) / abs(cd_efd)
            row = {
                "alpha_deg": alpha,
                "CL": round(cl, 5),
                "CD": round(cd, 5),
                "CD_p": round(cd_p, 5),
                "CD_v": round(cd_v, 5),
                "L_over_D": round(cl / max(cd, 1e-9), 2),
                "CL_efd": cl_efd,
                "CD_efd": cd_efd,
                "CL_rel_err": round(cl_rel, 4),
                "CD_rel_err": round(cd_rel, 4),
                "gpu_s": round(t_gpu, 2),
            }
            out_modes[mode].append(row)
            cl_str = f"{(cl - cl_efd) / cl_efd:+.1%}" if abs(cl_efd) > 0.05 else f"{cl - cl_efd:+.4f}"
            print(
                f"  [{mode.upper()}] a={alpha:+4.1f} | CL={cl:+.4f} (EFD {cl_efd:+.2f}, {cl_str:>7s}) | "
                f"CD={cd:.4f} [Cp={cd_p:.4f}+Cf={cd_v:.4f}] (EFD {cd_efd:.4f}, {(cd - cd_efd) / cd_efd:+.1%}) | "
                f"L/D={cl / max(cd, 1e-9):5.1f} ({t_gpu:.1f}s)",
                flush=True,
            )
    return {
        "section": name,
        "stretched": True,
        "c_cells": c_dz,
        "c_dx_le_cells": round(chord / float(np.min(wx)), 1),
        "grid": list(dims),
        "pressure_stage": PRGH_3D_STRETCHED_STAGE,
        "n_steps": n_steps,
        "modes": out_modes,
    }


def run_naca0012(lam_bin: str, work_root: str, lit: dict, ladson: dict, modes: tuple[str, ...], fine: bool, uniform: bool = False) -> dict:
    n0 = lit["abbott_von_doenhoff_1959"]["naca0012"]
    cd0_ref = 0.5 * (n0["cd0_smooth_re3e6_lo"] + n0["cd0_smooth_re3e6_hi"])  # 0.0070 mid smooth range
    slope_lad = float(ladson["mccroskey_1988_best_fit_slope"]["Re6e6_M015_cl_per_deg"])
    pts_48 = [
        (0.0, 0.0, 0.0062),
        (4.0, round(4.0 * slope_lad, 3), 0.0068),
        (8.0, round(8.0 * slope_lad, 3), 0.0085),
    ]
    if uniform:
        res = {"c48": _run_2d_naca_polar(lam_bin, work_root, "NACA0012", 0.0, 0.0, 0.12, pts_48, 48, 64, modes)}
        res["abbott_cd0_smooth_mid"] = cd0_ref
        if fine:
            pts_96 = pts_48[:2]
            res["c96"] = _run_2d_naca_polar(lam_bin, work_root, "NACA0012", 0.0, 0.0, 0.12, pts_96, 96, 96, (modes[0],))
        return res
    res = {"s96": _run_2d_naca_polar_stretched(lam_bin, work_root, "NACA0012", 0.0, 0.0, 0.12, pts_48, 96, 144, 80, 64, modes, z_offsets=(-0.25, 0.25))}
    res["abbott_cd0_smooth_mid"] = cd0_ref
    if fine:
        res["s128"] = _run_2d_naca_polar_stretched(lam_bin, work_root, "NACA0012", 0.0, 0.0, 0.12, pts_48[:2], 128, 192, 96, 64, (modes[0],), z_offsets=(-0.25, 0.25))
    return res


def run_naca2412(lam_bin: str, work_root: str, lit: dict, modes: tuple[str, ...], fine: bool, uniform: bool = False) -> dict:
    polar = lit["abbott_von_doenhoff_1959"]["naca2412"]["polar_re3e6"]
    pts_48 = [(float(r["alpha_deg"]), float(r["Cl"]), float(r["Cd"])) for r in polar]
    if uniform:
        res = {"c48": _run_2d_naca_polar(lam_bin, work_root, "NACA2412", 0.02, 0.4, 0.12, pts_48, 48, 64, modes)}
        if fine:
            pts_96 = [p for p in pts_48 if p[0] in (0.0, 5.0)]
            res["c96"] = _run_2d_naca_polar(lam_bin, work_root, "NACA2412", 0.02, 0.4, 0.12, pts_96, 96, 96, (modes[0],))
        return res
    res = {"s96": _run_2d_naca_polar_stretched(lam_bin, work_root, "NACA2412", 0.02, 0.4, 0.12, pts_48, 96, 144, 80, 64, modes, z_offsets=(-0.25, 0.25))}
    if fine:
        pts_fine = [p for p in pts_48 if p[0] in (0.0, 5.0)]
        res["s128"] = _run_2d_naca_polar_stretched(lam_bin, work_root, "NACA2412", 0.02, 0.4, 0.12, pts_fine, 128, 192, 96, 64, (modes[0],), z_offsets=(-0.25, 0.25))
    return res


def _bake_foil3d_state(
    gdir: str,
    base_st: np.ndarray,
    far_hull: dict,
    foil: Foil3D,
    dims: tuple[int, int, int],
    origin: tuple[float, float, float],
    dx: float,
    eps: float,
) -> np.ndarray:
    """Stamps one `Foil3D` into `base_st` with `if0_sdf_two_level_craft_geom` (identity craft pose, no hull)."""
    pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)
    foils = [foil, INACTIVE_FOIL, INACTIVE_FOIL, INACTIVE_FOIL]
    in_b, out_b = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")
    with open(in_b, "wb") as f:
        base_st.tofile(f)
        far_hull["pool_f32"].tofile(f)
        far_hull["slots"].astype(np.float32).tofile(f)
        far_hull["coarse_f32"].tofile(f)
        np.array(pack_two_level_dims_f32(far_hull), np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(far_hull), np.float32).tofile(f)
        np.array(pack_pose_f32(*pose), np.float32).tofile(f)
        np.array([x for fo in foils for x in pack_foil3d_f32(fo)], np.float32).tofile(f)
        np.array([*dims, *origin, dx, eps], np.float32).tofile(f)
    subprocess.run([os.path.join(gdir, "bench_metal"), in_b, out_b, "1"], check=True, capture_output=True)
    return apply_solid_vel_init(np.fromfile(out_b, dtype=np.float32).reshape(dims + (15,)), dx)


def _bake_foil3d_stretched_state(
    gdir: str,
    base_st: np.ndarray,
    pos: np.ndarray,
    far_hull: dict,
    foil: Foil3D,
    dims: tuple[int, int, int],
    eps_scale: float = 0.65,
) -> np.ndarray:
    """Stamps one `Foil3D` into 18-float `base_st` with `if0_sdf_stretched_two_level_craft_geom`."""
    pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)
    foils = [foil, INACTIVE_FOIL, INACTIVE_FOIL, INACTIVE_FOIL]
    in_b, out_b = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")
    with open(in_b, "wb") as f:
        base_st.astype(np.float32, copy=False).tofile(f)
        pos.astype(np.float32, copy=False).tofile(f)
        far_hull["pool_f32"].tofile(f)
        far_hull["slots"].astype(np.float32).tofile(f)
        far_hull["coarse_f32"].tofile(f)
        np.array(pack_two_level_dims_f32(far_hull), np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(far_hull), np.float32).tofile(f)
        np.array(pack_pose_f32(*pose), np.float32).tofile(f)
        np.array([x for fo in foils for x in pack_foil3d_f32(fo)], np.float32).tofile(f)
        np.array([*dims, eps_scale], np.float32).tofile(f)
    subprocess.run([os.path.join(gdir, "bench_metal"), in_b, out_b, "1"], check=True, capture_output=True)
    st = np.fromfile(out_b, dtype=np.float32).reshape(dims + (18,))
    solid = st[..., 4] <= 0.0
    st[..., 6][solid] = 0.0
    st[..., 7][solid] = 0.0
    st[..., 8][solid] = 0.0
    return st


def run_helmbold_3d(lam_bin: str, work_root: str, mode: str = "sst", uniform: bool = False) -> dict:
    if uniform:
        return _run_helmbold_3d_uniform(lam_bin, work_root, mode=mode)
    chord = 0.25
    c_dz = 80
    dz_fine = chord / c_dz  # 3.125 mm -> t/dz = 9.6 cells across 12%-thick NACA 0012
    dx_fine = chord / 56    # 4.464 mm -> c/dx = 56
    dy_fine = chord / 32    # 7.8125 mm along span
    U = 6.0  # Re_c = 1.5e6
    rho = 1000.0
    dt = 0.35 * dx_fine / U
    n_steps = int(round(7.0 * chord / (U * dt)))

    print(
        f"\n=== U1-3: 3D Finite NACA 0012 Wing vs Helmbold (1942) (stretched {mode.upper()}, "
        f"c/dz={c_dz}, c/dx=56, mean of {len(Z_OFFSETS_3D)} vertical grid offsets) ===",
        flush=True,
    )
    ddir = _ensure_if6_stretched(lam_bin, work_root)
    far_hull = far_away_hull()
    fp, fs, fc = len(far_hull["pool_f32"]), len(far_hull["slots"]), len(far_hull["coarse_f32"])

    cx, wx, _ = make_stretched_axis(128, -0.035, 0.295, dx_fine, lo_target=-1.8 * chord, hi_target=3.7 * chord, n_lo=24, max_ratio=1.15)
    cz0, wz = _wall_bounded_stretched_axis(-2.5 * chord, 2.5 * chord, -0.04375, 0.04375, dz_fine, 29, 29, max_ratio=1.15, snap_face=0.0)
    nx, nz = len(cx), len(cz0)

    wings = []
    for ar in (4.0, 6.0):
        half_span = 0.5 * ar * chord
        cy, wy = _wall_bounded_stretched_axis(0.0, half_span + 1.5 * chord, 0.0, half_span + 4.0 * dy_fine, dy_fine, 0, 18, max_ratio=1.15, snap_face=0.0)
        ny = len(cy)
        dims = (nx, ny, nz)
        n_cells = nx * ny * nz
        tail = np.array([nx, ny, nz, dt, dz_fine, U, 0.0, 0.78, 0.58], dtype=np.float32)

        gdir = os.path.join(work_root, f"if0s_helm_ar{int(ar)}")
        if not os.path.isfile(os.path.join(gdir, "bench_metal")):
            compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_craft_geom", gdir, dims=f"N={n_cells},P={fp},S={fs},C={fc}", build_sim=False)
        pdir = _ensure_pipeline(
            lam_bin,
            work_root,
            f"pipe_s_helm_ar{int(ar)}_{mode}_mg",
            f"if2_sdf_stretched_mom_{mode}_predict:1,if3_sdf_stretched_prgh_rhs_init:1,{PRGH_3D_STRETCHED_STAGE},if5_sdf_stretched_vel_correct:1",
            n_cells,
        )

        sp_in, sp_out = 12, 16
        bc = np.zeros(dims, dtype=np.float32)
        bc[:sp_in] = (((sp_in - np.arange(sp_in)) / float(sp_in)) ** 2 * 0.65)[:, None, None]
        bc[nx - sp_out :] = (((np.arange(sp_out) + 1) / float(sp_out)) ** 2 * 0.65)[:, None, None]
        bc[:, 0, :] = -1.0  # symmetry slip wall at exact y = 0
        bc[:, -1, :] = -1.0
        bc[:, :, 0] = -1.0
        bc[:, :, -1] = -1.0
        fl = (bc > -0.5).astype(np.float32)
        pos0, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz0, wz)
        base_st = np.zeros(dims + (18,), dtype=np.float32)
        base_st[..., 0] = fl
        base_st[..., 1] = 1e-5 * fl
        base_st[..., 2] = -1e-3
        base_st[..., 3] = bc
        base_st[..., 4] = 10.0
        base_st[..., 6] = U * fl
        base_st[..., 12:15] = 1.0
        base_st[..., 15:18] = dxyz
        qS_half = 0.5 * rho * U * U * (half_span * chord)

        cl: dict[float, list[float]] = {}
        cd: dict[float, list[float]] = {}
        t_gpu = 0.0
        for alpha_deg in (0.0, 5.0):
            foil = Foil3D(
                section_kwargs=dict(thickness=0.12, xThickness=0.30, camber=0.0, xCamber=0.40),
                span_min=-0.05, span_max=half_span,
                chord_root=chord, chord_tip=chord,
                sweep_tip=0.0, dihedral_tip=0.0,
                twist_root=math.radians(alpha_deg), twist_tip=math.radians(alpha_deg),
                d_thickness_tip=0.0, d_camber_tip=0.0,
                tip_radius=0.005, cap_min=False,
                mount_origin=(0.0, 0.0, 0.0),
                mount_quat=(1.0, 0.0, 0.0, 0.0),
                sym_axis=-1, sym_value=0.0, demi_off=0.0,
                csg_op=0, smooth_k=0.0, active=True,
            )
            cl[alpha_deg], cd[alpha_deg] = [], []
            for z_off in Z_OFFSETS_3D:
                pos = pos0.copy()
                pos[..., 2] = (cz0 + z_off * dz_fine)[None, None, :].astype(np.float32)
                st0 = _bake_foil3d_stretched_state(gdir, base_st, pos, far_hull, foil, dims, 0.65)
                in_p, out_p = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
                with open(in_p, "wb") as f:
                    st0.tofile(f)
                    tail.tofile(f)
                t0 = time.perf_counter()
                subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, str(n_steps)], check=True, capture_output=True)
                t_gpu += time.perf_counter() - t0
                st = np.fromfile(out_p, dtype=np.float32)
                _, fx, fz = _run_if6_diag(ddir, st, tail, n_cells)
                cl[alpha_deg].append(fz / qS_half)
                cd[alpha_deg].append(fx / qS_half)

        cl0, cd0, cl5, cd5 = _mean(cl[0.0]), _mean(cd[0.0]), _mean(cl[5.0]), _mean(cd[5.0])
        cla_helm = (2.0 * math.pi * ar) / (2.0 + math.sqrt(ar * ar + 4.0))
        cl5_helm = cla_helm * math.radians(5.0)
        rel_err = abs(cl5 - cl5_helm) / cl5_helm
        spread = _spread(cl[5.0], cl5_helm)
        cdi_meas = cd5 - cd0
        cdi_ellip = cl5 * cl5 / (math.pi * ar)
        wings.append({
            "AR": ar,
            "grid": list(dims),
            "c_dz_cells": c_dz,
            "CL_a0": round(cl0, 5),
            "CD_a0": round(cd0, 5),
            "CL_a5": round(cl5, 5),
            "CD_a5": round(cd5, 5),
            "CL_helmbold": round(cl5_helm, 5),
            "CL_rel_err": round(rel_err, 4),
            "CL_offset_spread": round(spread, 4),
            "CL_a0_offset_abs_max": round(max(abs(v) for v in cl[0.0]), 5),
            "CL_a0_by_offset": [round(v, 5) for v in cl[0.0]],
            "CL_a5_by_offset": [round(v, 5) for v in cl[5.0]],
            "CD_a0_by_offset": [round(v, 5) for v in cd[0.0]],
            "CD_a5_by_offset": [round(v, 5) for v in cd[5.0]],
            "dCDi": round(cdi_meas, 5),
            "CDi_elliptic": round(cdi_ellip, 5),
            "gpu_s": round(t_gpu, 2),
        })
        by_off = " ".join(f"{(v - cl5_helm) / cl5_helm:+.1%}" for v in cl[5.0])
        print(
            f"  AR={ar:.1f} ({nx}x{ny}x{nz}={n_cells / 1e6:.2f}M, {t_gpu:.0f}s) | a=0: CL={cl0:+.5f} (aligned grid {cl[0.0][0]:+.5f}, "
            f"largest |CL| over offsets {max(abs(v) for v in cl[0.0]):.4f}) CD={cd0:.4f} | "
            f"a=5: CL={cl5:+.4f} vs Helmbold {cl5_helm:+.4f} ({(cl5 - cl5_helm) / cl5_helm:+.1%}; by offset {by_off}; "
            f"spread {spread:.1%}) | CD={cd5:.4f} (dCDi={cdi_meas:.4f}, ellip={cdi_ellip:.4f})",
            flush=True,
        )
    return {
        "c_cells": c_dz,
        "stretched": True,
        "mode": mode,
        "pressure_stage": PRGH_3D_STRETCHED_STAGE,
        "z_offsets_cells": [round(z, 4) for z in Z_OFFSETS_3D],
        "wings": wings,
    }


def _run_helmbold_3d_uniform(lam_bin: str, work_root: str, mode: str = "les") -> dict:
    print(
        f"\n=== U1-3: 3D Finite NACA 0012 Wing vs Helmbold (1942) ({mode.upper()}, c/dx=32, "
        f"mean of {len(Z_OFFSETS_3D)} vertical grid offsets) ===",
        flush=True,
    )
    chord = 0.25
    c_cells = 32
    dx = chord / c_cells
    U = 6.0  # Re_c = 1.5e6
    rho = 1000.0
    dt = 0.35 * dx / U
    n_steps = int(round(7.0 * chord / (U * dt)))

    ddir = _ensure_if6(lam_bin, work_root)
    far_hull = far_away_hull()
    fp, fs, fc = len(far_hull["pool_f32"]), len(far_hull["slots"]), len(far_hull["coarse_f32"])

    wings = []
    for ar in (4.0, 6.0):
        half_span = 0.5 * ar * chord
        nx = ((int(round(5.5 * c_cells)) + 3) // 4) * 4
        ny = ((int(round((half_span + 1.5 * chord) / dx)) + 3) // 4) * 4
        nz = ((int(round(5.0 * c_cells)) + 3) // 4) * 4  # 5.0c vertical box clearance to minimize blockage
        dims = (nx, ny, nz)
        n_cells = nx * ny * nz
        eps = 0.65 * dx
        tail = np.array([nx, ny, nz, dt, dx, U, 0.0, 0.78, 0.58], dtype=np.float32)

        gdir = os.path.join(work_root, f"if0_helm_ar{int(ar)}")
        if not os.path.isfile(os.path.join(gdir, "bench_metal")):
            compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_two_level_craft_geom", gdir, dims=f"N={n_cells},P={fp},S={fs},C={fc}", build_sim=False)
        pdir = _ensure_pipeline(
            lam_bin,
            work_root,
            f"pipe_helm_ar{int(ar)}_{mode}_mg",
            f"if2_sdf_mom_{mode}_predict:1,if3_sdf_prgh_rhs_init:1,{PRGH_3D_STAGE},if5_sdf_vel_correct:1",
            n_cells,
        )

        sp_in, sp_out = 10, 16
        bc = np.zeros(dims, dtype=np.float32)
        for i in range(nx):
            if i < sp_in:
                bc[i, :, :] = ((sp_in - i) / float(sp_in)) ** 2 * 0.65
            elif i >= nx - sp_out:
                bc[i, :, :] = ((i - (nx - sp_out) + 1) / float(sp_out)) ** 2 * 0.65
        bc[:, 0, :] = -1.0  # symmetry wall y=0
        bc[:, -1, :] = -1.0
        bc[:, :, 0] = -1.0
        bc[:, :, -1] = -1.0
        fl = (bc > -0.5).astype(np.float32)
        zeros = np.zeros(dims, dtype=np.float32)
        ones = np.ones(dims, dtype=np.float32)
        base_st = np.stack(
            [fl, 1e-5 * fl, np.full(dims, -1e-3, np.float32), bc, np.full(dims, 10.0, np.float32), zeros, U * fl, zeros, zeros, zeros, zeros, zeros, ones, ones, ones],
            axis=-1,
        ).astype(np.float32)
        qS_half = 0.5 * rho * U * U * (half_span * chord)

        cl: dict[float, list[float]] = {}
        cd: dict[float, list[float]] = {}
        t_gpu = 0.0
        for alpha_deg in (0.0, 5.0):
            foil = Foil3D(
                section_kwargs=dict(thickness=0.12, xThickness=0.30, camber=0.0, xCamber=0.40),
                span_min=-0.05, span_max=half_span,
                chord_root=chord, chord_tip=chord,
                sweep_tip=0.0, dihedral_tip=0.0,
                twist_root=math.radians(alpha_deg), twist_tip=math.radians(alpha_deg),
                d_thickness_tip=0.0, d_camber_tip=0.0,
                tip_radius=0.005, cap_min=False,
                mount_origin=(0.0, 0.0, 0.0),
                mount_quat=(1.0, 0.0, 0.0, 0.0),
                # No SDF mirror: the y = 0 slip wall supplies the other half-wing. `sym_axis=0` would reflect the foil
                # about x = 0 and bake a second, backwards wing ahead of the leading edge.
                sym_axis=-1, sym_value=0.0, demi_off=0.0,
                csg_op=0, smooth_k=0.0, active=True,
            )
            cl[alpha_deg], cd[alpha_deg] = [], []
            for z_off in Z_OFFSETS_3D:
                # The whole grid, slip walls included, moves by `z_off` cells; the foil stays put. y = 0 symmetry plane.
                origin = (-1.8 * chord, -dx, (z_off - 0.5 * nz) * dx)
                st0 = _bake_foil3d_state(gdir, base_st, far_hull, foil, dims, origin, dx, eps)
                in_p, out_p = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
                with open(in_p, "wb") as f:
                    st0.tofile(f)
                    tail.tofile(f)
                t0 = time.perf_counter()
                subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, str(n_steps)], check=True, capture_output=True)
                t_gpu += time.perf_counter() - t0
                st = np.fromfile(out_p, dtype=np.float32)
                _, fx, fz = _run_if6_diag(ddir, st, tail, n_cells)
                cl[alpha_deg].append(fz / qS_half)
                cd[alpha_deg].append(fx / qS_half)

        cl0, cd0, cl5, cd5 = _mean(cl[0.0]), _mean(cd[0.0]), _mean(cl[5.0]), _mean(cd[5.0])
        cla_helm = (2.0 * math.pi * ar) / (2.0 + math.sqrt(ar * ar + 4.0))
        cl5_helm = cla_helm * math.radians(5.0)
        rel_err = abs(cl5 - cl5_helm) / cl5_helm
        spread = _spread(cl[5.0], cl5_helm)
        cdi_meas = cd5 - cd0
        cdi_ellip = cl5 * cl5 / (math.pi * ar)
        wings.append({
            "AR": ar,
            "grid": list(dims),
            "CL_a0": round(cl0, 5),
            "CD_a0": round(cd0, 5),
            "CL_a5": round(cl5, 5),
            "CD_a5": round(cd5, 5),
            "CL_helmbold": round(cl5_helm, 5),
            "CL_rel_err": round(rel_err, 4),
            "CL_offset_spread": round(spread, 4),
            "CL_a0_offset_abs_max": round(max(abs(v) for v in cl[0.0]), 5),
            "CL_a0_by_offset": [round(v, 5) for v in cl[0.0]],
            "CL_a5_by_offset": [round(v, 5) for v in cl[5.0]],
            "CD_a0_by_offset": [round(v, 5) for v in cd[0.0]],
            "CD_a5_by_offset": [round(v, 5) for v in cd[5.0]],
            "dCDi": round(cdi_meas, 5),
            "CDi_elliptic": round(cdi_ellip, 5),
            "gpu_s": round(t_gpu, 2),
        })
        by_off = " ".join(f"{(v - cl5_helm) / cl5_helm:+.1%}" for v in cl[5.0])
        print(
            f"  AR={ar:.1f} ({nx}x{ny}x{nz}, {t_gpu:.0f}s) | a=0: CL={cl0:+.5f} (aligned grid {cl[0.0][0]:+.5f}, "
            f"largest |CL| over offsets {max(abs(v) for v in cl[0.0]):.4f}) CD={cd0:.4f} | "
            f"a=5: CL={cl5:+.4f} vs Helmbold {cl5_helm:+.4f} ({(cl5 - cl5_helm) / cl5_helm:+.1%}; by offset {by_off}; "
            f"spread {spread:.1%}) | CD={cd5:.4f} (dCDi={cdi_meas:.4f}, ellip={cdi_ellip:.4f})",
            flush=True,
        )
    return {
        "c_cells": c_cells,
        "mode": mode,
        "pressure_stage": PRGH_3D_STAGE,
        "z_offsets_cells": [round(z, 4) for z in Z_OFFSETS_3D],
        "wings": wings,
    }


def _amc_foil(geo: dict, alpha_deg: float) -> Foil3D:
    """AMC tapered NACA 0009 hydrofoil, pitched nose-up as a rigid body about the y axis through mid root chord."""
    c_root, c_tip = geo["chord_root_m"], geo["chord_tip_m"]
    a = math.radians(alpha_deg)
    return Foil3D(
        # H105 family fitted to NACA 0009: the nose-radius and trailing-edge-wedge overrides bring max |dz| to 0.0011c
        section_kwargs=dict(thickness=0.09, xThickness=0.30, camber=0.0, xCamber=0.40, leRadius=0.00536, teWedgeAngleDeg=12.03),
        span_min=0.0, span_max=geo["span_m"],
        chord_root=c_root, chord_tip=c_tip,
        sweep_tip=0.5 * (c_root - c_tip),  # straight mid-chord line
        dihedral_tip=0.0,
        twist_root=0.0, twist_tip=0.0,
        d_thickness_tip=0.0, d_camber_tip=0.0,
        tip_radius=0.0, cap_min=False,  # flat-cut tip; the root section runs on through the ceiling
        # The foil frame has the root leading edge at its origin, so offset it to keep mid root chord at the world origin
        mount_origin=(-0.5 * c_root * math.cos(a), 0.0, 0.5 * c_root * math.sin(a)),
        mount_quat=(math.cos(0.5 * a), 0.0, math.sin(0.5 * a), 0.0),
        sym_axis=-1, sym_value=0.0, demi_off=0.0,
        csg_op=0, smooth_k=0.0, active=True,
    )


def _run_amc_naca0009_grid(
    lam_bin: str,
    work_root: str,
    amc: dict,
    mode: str,
    n_across: int,
    alphas: tuple[float, ...],
    n_transits: float = 7.0,
    n_chunks: int = 4,
) -> dict:
    geo, fac = amc["geometry"], amc["facility"]
    c_root, c_mean, area = geo["chord_root_m"], geo["chord_mean_m"], geo["planform_area_m2"]
    (y0, y1), (z0, z1) = fac["test_section_extent_in_model_axes_m"]["y"], fac["test_section_extent_in_model_axes_m"]["z"]
    rey = 1.0e6
    U = rey * 1.0e-6 / c_mean  # nu = 1e-6 m^2/s (`muOf(1) / rhoOf(1)` in `stdlib/vof.lam`)
    rho = 1000.0
    dx = (y1 - y0) / n_across
    dt = 0.35 * dx / U
    n_steps = int(round(n_transits * c_root / (U * dt)))
    chunk_steps = [n_steps // n_chunks + (1 if k < n_steps % n_chunks else 0) for k in range(n_chunks)]

    # Slip walls on the real 0.6 m x 0.6 m test-section cross-section; x is cut to 1.8 root chords ahead of the
    # leading edge and 2.7 behind the trailing edge (the real section runs from -0.7 m to +1.9 m), with sponges.
    nx = ((int(round(5.5 * c_root / dx)) + 3) // 4) * 4
    ny = n_across + 2
    nz = int(round((z1 - z0) / dx)) + 2
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    eps = 0.65 * dx
    tail = np.array([nx, ny, nz, dt, dx, U, 0.0, 0.78, 0.58], dtype=np.float32)
    qS = 0.5 * rho * U * U * area

    ddir = _ensure_if6(lam_bin, work_root)
    far_hull = far_away_hull()
    fp, fs, fc = len(far_hull["pool_f32"]), len(far_hull["slots"]), len(far_hull["coarse_f32"])
    gdir = os.path.join(work_root, f"if0_amc_n{n_across}")
    if not os.path.isfile(os.path.join(gdir, "bench_metal")):
        compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_two_level_craft_geom", gdir, dims=f"N={n_cells},P={fp},S={fs},C={fc}", build_sim=False)
    pdir = _ensure_pipeline(
        lam_bin,
        work_root,
        f"pipe_amc_n{n_across}_{mode}_mg",
        f"if2_sdf_mom_{mode}_predict:1,if3_sdf_prgh_rhs_init:1,{PRGH_3D_STAGE},if5_sdf_vel_correct:1",
        n_cells,
    )

    sp_in, sp_out = max(10, n_across // 19), max(16, n_across // 12)
    bc = np.zeros(dims, dtype=np.float32)
    bc[:sp_in] = (((sp_in - np.arange(sp_in)) / float(sp_in)) ** 2 * 0.65)[:, None, None]
    bc[nx - sp_out :] = (((np.arange(sp_out) + 1) / float(sp_out)) ** 2 * 0.65)[:, None, None]
    bc[:, 0, :] = -1.0  # ceiling carrying the foil root (y = 0)
    bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -1.0
    fl = (bc > -0.5).astype(np.float32)
    zeros = np.zeros(dims, dtype=np.float32)
    ones = np.ones(dims, dtype=np.float32)
    base_st = np.stack(
        [fl, 1e-5 * fl, np.full(dims, -1e-3, np.float32), bc, np.full(dims, 10.0, np.float32), zeros, U * fl, zeros, zeros, zeros, zeros, zeros, ones, ones, ones],
        axis=-1,
    ).astype(np.float32)

    efd = {float(r["alpha_deg"]): r for r in amc["force_coefficients_plot_read"]["Re1p0e6"]}
    d_cd_disk = float(amc["fairing_disk_friction_dCD_per_brador"]["Re1p0e6"])
    print(
        f"\n=== U1-5: 3D AMC NACA 0009 Hydrofoil vs Zarruk et al. (2014) ({mode.upper()}, Re=1e6, "
        f"c_mean/dx={c_mean / dx:.1f}, {nx}x{ny}x{nz}, {n_steps} steps, mean of {len(Z_OFFSETS_3D)} vertical grid offsets) ===",
        flush=True,
    )
    points = []
    for alpha in alphas:
        foil = _amc_foil(geo, alpha)
        in_p, out_p = os.path.join(pdir, f"in_a{alpha:g}.bin"), os.path.join(pdir, f"out_a{alpha:g}.bin")
        cls, cds, cdvs, cms, hists = [], [], [], [], []
        t_gpu = 0.0
        for z_off in Z_OFFSETS_3D:
            # The whole grid moves by `z_off` cells and the foil stays put, so the two side walls shift by under one
            # cell (0.5% of the 0.6 m width at c_mean/dx = 28.5).
            origin = (-(0.5 + 1.8) * c_root, y0 - dx, z0 - dx + z_off * dx)
            st: np.ndarray = _bake_foil3d_state(gdir, base_st, far_hull, foil, dims, origin, dx, eps)
            cl_hist = []
            aux_cur, aux_nxt = os.path.join(pdir, "aux_a.bin"), os.path.join(pdir, "aux_b.bin")
            for k, steps in enumerate(chunk_steps):
                with open(in_p, "wb") as f:
                    st.tofile(f)
                    tail.tofile(f)
                # Each call starts the SST (k, omega) buffer from zero unless the previous chunk's is handed back in.
                # LES and SA pipelines have no such buffer and read and write nothing here.
                cmd = [os.path.join(pdir, "pipe_metal"), in_p, out_p, str(steps)]
                if k > 0:
                    cmd += ["--aux-in", aux_cur]
                if k < len(chunk_steps) - 1:
                    cmd += ["--aux-out", aux_nxt]
                t0 = time.perf_counter()
                subprocess.run(cmd, check=True, capture_output=True)
                t_gpu += time.perf_counter() - t0
                aux_cur, aux_nxt = aux_nxt, aux_cur
                st = np.fromfile(out_p, dtype=np.float32)
                _, fx, fz = _run_if6_diag(ddir, st, tail, n_cells)
                cl_hist.append(fz / qS)
            fx, fz, my, fx_v, _ = _run_if6_wrench(wdir, ddir, st, tail, dims, origin)
            for tmp_p in (in_p, out_p, aux_cur, aux_nxt):
                if os.path.exists(tmp_p):
                    os.remove(tmp_p)
            cls.append(fz / qS)
            cds.append(fx / qS)
            cdvs.append(fx_v / qS)
            cms.append(my / (qS * c_mean))
            hists.append(cl_hist)

        cl, cd, cd_v, cm = _mean(cls), _mean(cds), _mean(cdvs), _mean(cms)
        m = efd[alpha]
        drift = max(abs(h[-1] - h[-2]) / max(abs(h[-1]), 1e-12) for h in hists)
        row = {
            "alpha_deg": alpha,
            "CL": round(cl, 5),
            "CD": round(cd, 5),
            "CD_p": round(cd - cd_v, 5),
            "CD_v": round(cd_v, 5),
            "CD_plus_disk": round(cd + d_cd_disk, 5),
            "CM": round(cm, 5),
            "CL_efd": m["CL"],
            "CD_efd": m["CD"],
            "CM_efd": m["CM"],
            "CL_rel_err": round(abs(cl - m["CL"]) / m["CL"], 4),
            "CD_rel_err": round(abs(cd + d_cd_disk - m["CD"]) / m["CD"], 4),
            "CM_rel_err": round(abs(cm - m["CM"]) / m["CM"], 4),
            "CL_offset_spread": round(_spread(cls, m["CL"]), 4),
            "CM_offset_spread": round(_spread(cms, m["CM"]), 4),
            "CL_by_offset": [round(v, 5) for v in cls],
            "CM_by_offset": [round(v, 5) for v in cms],
            "CD_by_offset": [round(v, 5) for v in cds],
            "CL_history_by_offset": [[round(v, 5) for v in h] for h in hists],
            "CL_last_chunk_drift": round(drift, 4),
            "gpu_s": round(t_gpu, 2),
        }
        points.append(row)
        cl_off = " ".join(f"{(v - m['CL']) / m['CL']:+.1%}" for v in cls)
        cm_off = " ".join(f"{(v - m['CM']) / m['CM']:+.1%}" for v in cms)
        print(
            f"  a={alpha:+4.1f} ({t_gpu:.0f}s) | CL={cl:+.4f} (EFD {m['CL']:+.4f}, {(cl - m['CL']) / m['CL']:+.1%}; by offset {cl_off}; "
            f"spread {row['CL_offset_spread']:.1%}) | CM={cm:+.4f} (EFD {m['CM']:+.4f}, {(cm - m['CM']) / m['CM']:+.1%}; by offset {cm_off}; "
            f"spread {row['CM_offset_spread']:.1%}) | CD+disk={cd + d_cd_disk:.4f} [Cp={cd - cd_v:.4f}+Cf={cd_v:.4f}+{d_cd_disk:.4f}] "
            f"(EFD {m['CD']:.4f}, {(cd + d_cd_disk - m['CD']) / m['CD']:+.1%}) | CL drift {drift:.1%}",
            flush=True,
        )
    return {
        "n_across": n_across,
        "c_mean_cells": round(c_mean / dx, 2),
        "grid": list(dims),
        "n_steps": n_steps,
        "mode": mode,
        "pressure_stage": PRGH_3D_STAGE,
        "z_offsets_cells": [round(z, 4) for z in Z_OFFSETS_3D],
        "points": points,
    }


_AMC_RE_KEYS: dict[int, str] = {
    200000: "Re0p2e6",
    400000: "Re0p4e6",
    600000: "Re0p6e6",
    800000: "Re0p8e6",
    1000000: "Re1p0e6",
}


def _run_amc_naca0009_stretched_grid(
    lam_bin: str,
    work_root: str,
    amc: dict,
    mode: str,
    tag: str,
    dz_fine: float,
    dx_le: float,
    dx_te: float,
    dx_mid_max: float,
    dy_fine: float,
    ny_hi: int,
    nz_side: int,
    alphas: tuple[float, ...],
    rey: float = 1.0e6,
    z_offsets: tuple[float, ...] = Z_OFFSETS_3D,
    n_transits: float = 7.0,
    n_chunks: int = 4,
    trans_tu: float = 0.0,
) -> dict:
    geo, fac = amc["geometry"], amc["facility"]
    c_root, c_mean, area = geo["chord_root_m"], geo["chord_mean_m"], geo["planform_area_m2"]
    (y0, y1), (z0, z1) = fac["test_section_extent_in_model_axes_m"]["y"], fac["test_section_extent_in_model_axes_m"]["z"]
    rey_key = _AMC_RE_KEYS.get(int(round(rey)))
    if not rey_key:
        raise ValueError(f"Unsupported AMC Reynolds number {rey:g}; valid: {sorted(_AMC_RE_KEYS)}")
    U = rey * 1.0e-6 / c_mean
    rho = 1000.0

    # Swept LE band [-0.063, -0.025] m & TE band [+0.026, +0.063] m cover all spanwise stations
    # of the tapered NACA 0009 wing (c_root=0.12 m, c_tip=0.06 m, straight mid-chord at x=0).
    cx, wx, _ = make_foil_chord_axis(
        -0.063, -0.025, dx_le,
        0.026, 0.063, dx_te,
        lo_target=-(0.5 + 2.3) * c_root, hi_target=(0.5 + 3.5) * c_root,
        dx_mid_max=dx_mid_max, r_mid=1.11, max_ratio=1.15, align_mult=16,
    )
    dx_min = float(np.min(wx))
    # Keep max 3D Courant number <= 0.55 around the swept leading-edge suction peak so
    # `denomAdv == 1.0` and `wQuick == 1.0` (eliminates spurious advection damping on drag).
    dt = 0.24 * min(dx_min, dz_fine) / U
    n_steps = int(round(n_transits * c_root / (U * dt)))
    chunk_steps = [n_steps // n_chunks + (1 if k < n_steps % n_chunks else 0) for k in range(n_chunks)]

    cy, wy = _wall_bounded_stretched_axis(
        y0, y1, y0, geo["span_m"] + 4.0 * dy_fine, dy_fine, 0, ny_hi, max_ratio=1.15, snap_face=0.0,
    )
    cz0, wz = _wall_bounded_stretched_axis(
        z0, z1, -0.020, 0.020, dz_fine, nz_side, nz_side, max_ratio=1.15, snap_face=0.0,
    )
    dims = (len(cx), len(cy), len(cz0))
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    tail9 = np.array([nx, ny, nz, dt, dz_fine, U, 0.0, 0.78, 0.58], dtype=np.float32)
    use_trans = trans_tu > 0.0 and mode == "sst"
    tail = np.concatenate([tail9, np.array([trans_tu], dtype=np.float32)]) if use_trans else tail9
    qS = 0.5 * rho * U * U * area

    ddir = _ensure_if6_stretched_trans(lam_bin, work_root) if use_trans else _ensure_if6_stretched(lam_bin, work_root)
    wdir = _ensure_if6_stretched_wrench_trans(lam_bin, work_root) if use_trans else _ensure_if6_stretched_wrench(lam_bin, work_root)
    far_hull = far_away_hull()
    fp, fs, fc = len(far_hull["pool_f32"]), len(far_hull["slots"]), len(far_hull["coarse_f32"])
    gdir = os.path.join(work_root, f"if0s_amc_{tag}")
    if not os.path.isfile(os.path.join(gdir, "bench_metal")):
        compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_stretched_two_level_craft_geom", gdir, dims=f"N={n_cells},P={fp},S={fs},C={fc}", build_sim=False)
    mom_stage = "if2_sdf_stretched_mom_sst_trans_predict:1" if use_trans else f"if2_sdf_stretched_mom_{mode}_predict:1"
    pipe_name = f"pipe_s_amc_{tag}_{mode}_trans_mg" if use_trans else f"pipe_s_amc_{tag}_{mode}_mg"
    pdir = _ensure_pipeline(
        lam_bin,
        work_root,
        pipe_name,
        f"{mom_stage},if3_sdf_stretched_prgh_rhs_init:1,{PRGH_3D_STRETCHED_STAGE},if5_sdf_stretched_vel_correct:1",
        n_cells,
    )

    bc = _stretched_sponge_bc(
        cx, dims, x_in_end=-(0.5 + 1.0) * c_root, x_out_start=(0.5 + 1.5) * c_root,
    )
    bc[:, 0, :] = -1.0  # ceiling carrying the foil root at exact y = 0
    bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -1.0
    fl = (bc > -0.5).astype(np.float32)
    pos0, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz0, wz)
    base_st = np.zeros(dims + (18,), dtype=np.float32)
    base_st[..., 0] = fl
    base_st[..., 1] = 1e-5 * fl
    base_st[..., 2] = -1e-3
    base_st[..., 3] = bc
    base_st[..., 4] = 10.0
    base_st[..., 6] = U * fl
    base_st[..., 12:15] = 1.0
    base_st[..., 15:18] = dxyz

    efd = {float(r["alpha_deg"]): r for r in amc["force_coefficients_plot_read"][rey_key]}
    d_cd_disk = float(amc["fairing_disk_friction_dCD_per_brador"].get(rey_key, 0.0))
    trans_tag = f", trans Tu={trans_tu:g}%" if use_trans else ""
    print(
        f"\n=== U1-5: 3D AMC NACA 0009 Hydrofoil vs Zarruk et al. (2014) (stretched {mode.upper()}{trans_tag}, Re={rey:.1e}, "
        f"c_mean/dz={c_mean / dz_fine:.1f}, c_mean/dx_LE={c_mean / dx_min:.1f}, {nx}x{ny}x{nz}={n_cells / 1e6:.2f}M, "
        f"{n_steps} steps, mean of {len(z_offsets)} vertical grid offset(s)) ===",
        flush=True,
    )
    points = []
    for alpha in alphas:
        foil = _amc_foil(geo, alpha)
        in_p, out_p = os.path.join(pdir, f"in_a{alpha:g}.bin"), os.path.join(pdir, f"out_a{alpha:g}.bin")
        cls, cds, cdvs, cms, hists = [], [], [], [], []
        t_gpu = 0.0
        for z_off in z_offsets:
            cz_s = cz0 + z_off * dz_fine
            pos = pos0.copy()
            pos[..., 2] = cz_s[None, None, :].astype(np.float32)
            st: np.ndarray = _bake_foil3d_stretched_state(gdir, base_st, pos, far_hull, foil, dims, 0.65)
            cl_hist = []
            aux_cur, aux_nxt = os.path.join(pdir, "aux_a.bin"), os.path.join(pdir, "aux_b.bin")
            for k, steps in enumerate(chunk_steps):
                with open(in_p, "wb") as f:
                    st.tofile(f)
                    tail.tofile(f)
                cmd = [os.path.join(pdir, "pipe_metal"), in_p, out_p, str(steps)]
                if k > 0:
                    cmd += ["--aux-in", aux_cur]
                if k < len(chunk_steps) - 1 or use_trans:
                    cmd += ["--aux-out", aux_nxt]
                t0 = time.perf_counter()
                subprocess.run(cmd, check=True, capture_output=True)
                t_gpu += time.perf_counter() - t0
                aux_cur, aux_nxt = aux_nxt, aux_cur
                st = np.fromfile(out_p, dtype=np.float32)
                if use_trans:
                    aux_raw = np.fromfile(aux_cur, dtype=np.float32)
                    gt_cur = aux_raw[2 * n_cells : 4 * n_cells]
                    _, fx, fz = _run_if6_diag_trans(ddir, st, gt_cur, tail9, trans_tu, n_cells)
                else:
                    _, fx, fz = _run_if6_diag(ddir, st, tail, n_cells)
                cl_hist.append(fz / qS)
            if use_trans:
                fx, fz, my, fx_v, _ = _run_if6_stretched_wrench_trans(wdir, ddir, st, gt_cur, pos, tail9, trans_tu, dims)
            else:
                fx, fz, my, fx_v, _ = _run_if6_stretched_wrench(wdir, ddir, st, pos, tail, dims)
            for tmp_p in (in_p, out_p, aux_cur, aux_nxt):
                if os.path.exists(tmp_p):
                    os.remove(tmp_p)
            cls.append(fz / qS)
            cds.append(fx / qS)
            cdvs.append(fx_v / qS)
            cms.append(my / (qS * c_mean))
            hists.append(cl_hist)

        cl, cd, cd_v, cm = _mean(cls), _mean(cds), _mean(cdvs), _mean(cms)
        m = efd[alpha]
        drift = max(abs(h[-1] - h[-2]) / max(abs(h[-1]), 1e-6) for h in hists)
        has_cl_ref = abs(m["CL"]) > 0.02
        has_cm_ref = abs(m["CM"]) > 0.01
        row = {
            "alpha_deg": alpha,
            "CL": round(cl, 5),
            "CD": round(cd, 5),
            "CD_p": round(cd - cd_v, 5),
            "CD_v": round(cd_v, 5),
            "CD_plus_disk": round(cd + d_cd_disk, 5),
            "CM": round(cm, 5),
            "CL_efd": m["CL"],
            "CD_efd": m["CD"],
            "CM_efd": m["CM"],
            "CL_rel_err": round(abs(cl - m["CL"]) / abs(m["CL"]), 4) if has_cl_ref else round(abs(cl - m["CL"]), 4),
            "CD_rel_err": round(abs(cd + d_cd_disk - m["CD"]) / m["CD"], 4) if m["CD"] else None,
            "CM_rel_err": round(abs(cm - m["CM"]) / abs(m["CM"]), 4) if has_cm_ref else round(abs(cm - m["CM"]), 4),
            "CL_offset_spread": round(_spread(cls, abs(m["CL"])), 4) if has_cl_ref else round(max(cls) - min(cls), 4),
            "CM_offset_spread": round(_spread(cms, abs(m["CM"])), 4) if has_cm_ref else round(max(cms) - min(cms), 4),
            "CL_by_offset": [round(v, 5) for v in cls],
            "CM_by_offset": [round(v, 5) for v in cms],
            "CD_by_offset": [round(v, 5) for v in cds],
            "CL_history_by_offset": [[round(v, 5) for v in h] for h in hists],
            "CL_last_chunk_drift": round(drift, 4),
            "gpu_s": round(t_gpu, 2),
        }
        points.append(row)
        cl_err_s = f"{(cl - m['CL']) / m['CL']:+.1%}" if has_cl_ref else f"{cl - m['CL']:+.4f}"
        cm_err_s = f"{(cm - m['CM']) / m['CM']:+.1%}" if has_cm_ref else f"{cm - m['CM']:+.4f}"
        cl_off = " ".join((f"{(v - m['CL']) / m['CL']:+.1%}" if has_cl_ref else f"{v:+.4f}") for v in cls)
        cm_off = " ".join((f"{(v - m['CM']) / m['CM']:+.1%}" if has_cm_ref else f"{v:+.4f}") for v in cms)
        cd_s = f"EFD {m['CD']:.4f}, {(cd + d_cd_disk - m['CD']) / m['CD']:+.1%}" if m["CD"] else "EFD n/a"
        print(
            f"  a={alpha:+4.1f} ({t_gpu:.0f}s) | CL={cl:+.4f} (EFD {m['CL']:+.4f}, {cl_err_s}; by offset {cl_off}; "
            f"spread {row['CL_offset_spread']:.1%}) | CM={cm:+.4f} (EFD {m['CM']:+.4f}, {cm_err_s}; by offset {cm_off}; "
            f"spread {row['CM_offset_spread']:.1%}) | CD+disk={cd + d_cd_disk:.4f} [Cp={cd - cd_v:.4f}+Cf={cd_v:.4f}+{d_cd_disk:.4f}] "
            f"({cd_s}) | CL drift {drift:.1%}",
            flush=True,
        )
    chord_mask = (cx >= -0.065) & (cx <= 0.065)
    return {
        "tag": tag,
        "Re": rey,
        "stretched": True,
        "c_mean_cells": round(c_mean / dz_fine, 2),
        "c_mean_dx_cells": round(c_mean / dx_min, 2),
        "dx_le_mm": round(dx_min * 1e3, 3),
        "dx_mid_max_mm": round(float(np.max(wx[chord_mask])) * 1e3, 3),
        "grid": list(dims),
        "n_steps": n_steps,
        "mode": mode,
        "pressure_stage": PRGH_3D_STRETCHED_STAGE,
        "z_offsets_cells": [round(z, 4) for z in z_offsets],
        "points": points,
    }


def run_amc_naca0009(
    lam_bin: str,
    work_root: str,
    amc: dict,
    mode: str = "sst",
    fine: bool = False,
    uniform: bool = False,
    rey: float = 1.0e6,
    alphas: tuple[float, ...] = (2.0, 4.0, 6.0),
    aligned_only: bool = False,
    fine_all_alphas: bool = False,
    trans_tu: float = 0.0,
) -> dict:
    """3D tapered NACA 0009 hydrofoil in the AMC water tunnel vs Zarruk et al. (2014) lift, moment and drag."""
    if uniform:
        res = {"n190": _run_amc_naca0009_grid(lam_bin, work_root, amc, mode, 190, alphas)}
        if fine:
            res["n254"] = _run_amc_naca0009_grid(lam_bin, work_root, amc, mode, 254, alphas if fine_all_alphas else (4.0,))
        return res
    z_offsets = (0.0,) if aligned_only else Z_OFFSETS_3D
    res = {
        "s90": _run_amc_naca0009_stretched_grid(
            lam_bin, work_root, amc, mode, "s90",
            dz_fine=0.00095, dx_le=0.00085, dx_te=0.00160, dx_mid_max=0.00160, dy_fine=0.0045,
            ny_hi=24, nz_side=28,
            alphas=alphas, rey=rey, z_offsets=z_offsets, trans_tu=trans_tu,
        )
    }
    if fine:
        res["s128"] = _run_amc_naca0009_stretched_grid(
            lam_bin, work_root, amc, mode, "s128",
            dz_fine=0.00070, dx_le=0.00068, dx_te=0.00120, dx_mid_max=0.00120, dy_fine=0.0038,
            ny_hi=26, nz_side=30,
            alphas=alphas if fine_all_alphas else (4.0,), rey=rey, z_offsets=z_offsets, trans_tu=trans_tu,
        )
    return res


def run_free_surface_submergence(lam_bin: str, work_root: str, mode: str = "sst", uniform: bool = False) -> dict:
    """2D Two-Phase VOF submerged NACA 0012 depth sweep vs Parkin, Perry & Wu (1956) / Wadlin (1955)."""
    if uniform:
        return _run_free_surface_submergence_uniform(lam_bin, work_root, mode=mode)
    chord = 0.25
    c_dz = 48
    dz_fine = chord / c_dz   # 5.208 mm isotropic fine core (divisible by 8 so all 6 depths land on exact cell faces)
    dx_fine = dz_fine
    U = 3.0 * math.sqrt(9.81 * chord)  # Fn_c = 3.0, U = 4.698 m/s, Re_c = 1.17e6
    rho = 1000.0
    ny = 4
    dy = dx_fine
    cx, wx, _ = make_stretched_axis(
        208, 1.25 * chord, 3.75 * chord, dx_fine,
        lo_target=0.0, hi_target=7.0 * chord, n_lo=30, max_ratio=1.15,
    )
    cz, wz, _ = make_stretched_axis(
        232, -3.25 * chord, 0.35 * chord, dz_fine,
        lo_target=-7.5 * chord, hi_target=1.5 * chord, n_lo=34, max_ratio=1.12, snap_face=0.0,
    )
    cy = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    wy = np.full(ny, dy, dtype=np.float64)
    dims = (len(cx), ny, len(cz))
    nx, _, nz = dims
    n_cells = nx * ny * nz
    dt = 0.30 * dx_fine / U
    n_steps = int(round(6.5 * chord / (U * dt)))
    qS = 0.5 * rho * U * U * chord * (ny * dy)
    x_qc = 2.0 * chord
    dx_ref = dz_fine

    print(
        f"\n=== U1-4: 2D Two-Phase Free-Surface Submerged NACA 0012 vs Parkin-Perry-Wu / Wadlin "
        f"(stretched {mode.upper()}+MYC-PLIC+PCG, c/dx={c_dz}, {nx}x{ny}x{nz}) ===",
        flush=True,
    )

    sp_in, sp_out = 16, 24
    bc = np.zeros(dims, dtype=np.float32)
    bc[:sp_in] = (((sp_in - np.arange(sp_in)) / float(sp_in)) ** 2 * 0.65)[:, None, None]
    bc[nx - sp_out :] = (((np.arange(sp_out) + 1) / float(sp_out)) ** 2 * 0.65)[:, None, None]
    bc[0, :, :] = 1.0
    bc[-1, :, :] = 1.0
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -2.0  # open atmosphere ceiling
    fl = (bc > -0.5).astype(np.float32)
    alpha_init = np.clip((0.0 - cz) / np.maximum(wz, 1e-6) + 0.5, 0.0, 1.0)[None, None, :] * fl
    gz = (9.81 * cz)[None, None, :] * np.ones(dims, dtype=np.float32)
    _, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)
    tail = np.array([nx, ny, nz, dt, dx_ref, U, 0.65, 0.78, 0.58], dtype=np.float32)

    ddir = _ensure_if6_stretched(lam_bin, work_root)
    pdir = _ensure_pipeline(
        lam_bin,
        work_root,
        f"pipe_s_fs2d_c{c_dz}_{nz}_{mode}_plic_pcg",
        f"if2_sdf_stretched_mom_{mode}_predict:1,if3_sdf_stretched_prgh_rhs_init:1,if4_sdf_stretched_prgh_poisson_pcg:1,if5_sdf_stretched_plic_vof_vel_step:1",
        n_cells,
    )

    depths = (2.50, 2.00, 1.50, 1.00, 0.50, 0.375)
    biplane_deep = (1.0 + 16.0 * depths[0] ** 2) / (2.0 + 16.0 * depths[0] ** 2)
    cl_deep = None
    rows = []
    for h_over_c in depths:
        z_qc = -h_over_c * chord
        phi3, chi3, ops3 = _sdf_stretched_geom_2d(cx, wx, cz, wz, ny, dy, bc, 0.0, 0.0, 0.12, chord, 5.0, x_qc, z_qc, 0.65)
        st0 = np.zeros(dims + (18,), dtype=np.float32)
        st0[..., 0] = alpha_init
        st0[..., 1] = 1e-5 * fl
        st0[..., 2] = gz
        st0[..., 3] = bc
        st0[..., 4] = phi3
        st0[..., 5] = chi3
        st0[..., 6] = np.where((bc > -0.5) | (bc < -1.75), U, 0.0)
        st0[..., 12:15] = ops3
        st0[..., 15:18] = dxyz
        solid = st0[..., 4] <= 0.0
        st0[..., 6][solid] = 0.0

        st_rest = st0.copy()
        st_rest[..., 6:9] = 0.0
        v0, _, fz_rest = _run_if6_diag(ddir, st_rest, tail, n_cells)

        in_p = os.path.join(pdir, f"in_h{int(round(h_over_c * 1000))}.bin")
        out_p = os.path.join(pdir, f"out_h{int(round(h_over_c * 1000))}.bin")
        with open(in_p, "wb") as f:
            st0.tofile(f)
            tail.tofile(f)
        t0 = time.perf_counter()
        subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, str(n_steps)], check=True, capture_output=True)
        t_gpu = time.perf_counter() - t0
        st = np.fromfile(out_p, dtype=np.float32)
        v1, fx, fz = _run_if6_diag(ddir, st, tail, n_cells)
        cl = (fz - fz_rest) / qS
        cd = fx / qS
        dvol_pct = 100.0 * abs(v1 - v0) / max(v0, 1e-12)
        if cl_deep is None:
            cl_deep = cl
        ratio = cl / cl_deep
        biplane = (1.0 + 16.0 * h_over_c**2) / (2.0 + 16.0 * h_over_c**2)
        biplane_rel = biplane / biplane_deep
        ratio_rel_err = abs(ratio - biplane_rel) / biplane_rel
        rows.append({
            "h_over_c": h_over_c,
            "CL": round(cl, 5),
            "CD": round(cd, 5),
            "CL_ratio": round(ratio, 4),
            "biplane_ratio": round(biplane_rel, 4),
            "ratio_rel_err": round(ratio_rel_err, 4),
            "dVol_pct": round(dvol_pct, 3),
            "gpu_s": round(t_gpu, 2),
        })
        print(
            f"  h/c={h_over_c:5.3f} ({t_gpu:.1f}s) | CL={cl:+.4f} (ratio={ratio:.3f} vs PPW/Wadlin {biplane_rel:.3f}, "
            f"{(ratio - biplane_rel) / biplane_rel:+.1%}) | CD={cd:.4f} | L/D={cl / max(cd, 1e-9):5.1f} | dVol={dvol_pct:.3f}%",
            flush=True,
        )
    h_tank = float(-cz[1] + 0.5 * wz[1])
    fnh = U / math.sqrt(9.81 * max(h_tank, 0.1))
    return {"c_cells": c_dz, "stretched": True, "Fn_c": 3.0, "Fn_h": round(fnh, 3), "mode": mode, "vof": "myc_plic", "depths": rows}


def _run_free_surface_submergence_uniform(lam_bin: str, work_root: str, mode: str = "les") -> dict:
    """2D Two-Phase VOF submerged NACA 0012 depth sweep vs Parkin, Perry & Wu (1956) / Wadlin (1955)."""
    print(f"\n=== U1-4: 2D Two-Phase Free-Surface Submerged NACA 0012 vs Parkin-Perry-Wu / Wadlin ({mode.upper()}, c/dx=40) ===", flush=True)
    chord = 0.25
    c_cells = 40
    dx = chord / c_cells  # 6.25 mm -> t/dx = 4.8 cells
    U = 3.0 * math.sqrt(9.81 * chord)  # Fn_c = 3.0 (high-Fn regime), U = 4.698 m/s, Re_c = 1.17e6
    rho = 1000.0
    nx, ny, nz = 280, 4, 240  # 7.0c x periodic x 6.0c (4.5c water + 1.5c air headroom)
    dims = (nx, ny, nz)
    n_cells = nx * ny * nz
    z_fs = 4.5 * chord
    origin = (0.0, 0.0, -z_fs)
    dt = 0.30 * dx / U
    n_steps = int(round(6.5 * chord / (U * dt)))
    qS = 0.5 * rho * U * U * chord * (ny * dx)
    x_qc = 2.0 * chord
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    zs = origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * dx
    X2, Z2 = np.meshgrid(xs, zs, indexing="ij")

    sp_in, sp_out = 16, 24
    bc = np.zeros(dims, dtype=np.float32)
    for i in range(nx):
        if i < sp_in:
            bc[i, :, :] = ((sp_in - i) / float(sp_in)) ** 2 * 0.65
        elif i >= nx - sp_out:
            bc[i, :, :] = ((i - (nx - sp_out) + 1) / float(sp_out)) ** 2 * 0.65
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -2.0  # open atmosphere ceiling
    fl = (bc > -0.5).astype(np.float32)
    alpha_init = np.clip((0.0 - zs) / dx + 0.5, 0.0, 1.0)[None, None, :] * fl
    # lam_interfoam convention: gz = +g * (z - z_ref) with z_ref = 0 at waterline
    gz = (9.81 * zs)[None, None, :] * np.ones(dims, dtype=np.float32)
    tail = np.array([nx, ny, nz, dt, dx, U, 0.65, 0.78, 0.58], dtype=np.float32)

    ddir = _ensure_if6(lam_bin, work_root)
    pdir = _ensure_pipeline(
        lam_bin,
        work_root,
        f"pipe_fs2d_c{c_cells}_{mode}",
        f"if2_sdf_mom_{mode}_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_poisson:40,if5_sdf_vof_vel_step:1",
        n_cells,
    )

    depths = (2.50, 2.00, 1.50, 1.00, 0.50, 0.375)
    biplane_deep = (1.0 + 16.0 * depths[0] ** 2) / (2.0 + 16.0 * depths[0] ** 2)
    cl_deep = None
    rows = []
    for h_over_c in depths:
        z_qc = -h_over_c * chord
        def phi_at(off, zq=z_qc):
            d2 = naca4_sdf_2d(X2 + off[0] * dx, Z2 + off[2] * dx, 0.0, 0.0, 0.12, chord, 5.0, x_qc, zq)
            return np.broadcast_to(d2[:, None, :], dims)

        phi = phi_at((0.0, 0.0, 0.0))
        sig = np.clip(0.5 - phi / (2.0 * 0.65 * dx), 0.0, 1.0)
        chi = (sig * sig * (3.0 - 2.0 * sig) * fl).astype(np.float32)
        ops = sdf_face_openings(phi_at, dx, bc=bc).astype(np.float32)
        st0 = np.zeros(dims + (15,), dtype=np.float32)
        st0[..., 0] = alpha_init
        st0[..., 1] = 1e-5 * fl
        st0[..., 2] = gz
        st0[..., 3] = bc
        st0[..., 4] = phi.astype(np.float32)
        st0[..., 5] = chi
        st0[..., 6] = U * fl
        st0[..., 12:15] = ops
        st0 = apply_solid_vel_init(st0, dx)

        st_rest = st0.copy()
        st_rest[..., 6:9] = 0.0
        v0, _, fz_rest = _run_if6_diag(ddir, st_rest, tail, n_cells)

        in_p = os.path.join(pdir, f"in_h{int(round(h_over_c * 1000))}.bin")
        out_p = os.path.join(pdir, f"out_h{int(round(h_over_c * 1000))}.bin")
        with open(in_p, "wb") as f:
            st0.tofile(f)
            tail.tofile(f)
        t0 = time.perf_counter()
        subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, str(n_steps)], check=True, capture_output=True)
        t_gpu = time.perf_counter() - t0
        st = np.fromfile(out_p, dtype=np.float32)
        v1, fx, fz = _run_if6_diag(ddir, st, tail, n_cells)
        cl = (fz - fz_rest) / qS
        cd = fx / qS
        dvol_pct = 100.0 * abs(v1 - v0) / max(v0, 1e-12)
        if cl_deep is None:
            cl_deep = cl
        ratio = cl / cl_deep
        biplane = (1.0 + 16.0 * h_over_c**2) / (2.0 + 16.0 * h_over_c**2)
        biplane_rel = biplane / biplane_deep
        ratio_rel_err = abs(ratio - biplane_rel) / biplane_rel
        rows.append({
            "h_over_c": h_over_c,
            "CL": round(cl, 5),
            "CD": round(cd, 5),
            "CL_ratio": round(ratio, 4),
            "biplane_ratio": round(biplane_rel, 4),
            "ratio_rel_err": round(ratio_rel_err, 4),
            "dVol_pct": round(dvol_pct, 3),
            "gpu_s": round(t_gpu, 2),
        })
        print(
            f"  h/c={h_over_c:5.3f} ({t_gpu:.1f}s) | CL={cl:+.4f} (ratio={ratio:.3f} vs PPW/Wadlin {biplane_rel:.3f}, "
            f"{(ratio - biplane_rel) / biplane_rel:+.1%}) | CD={cd:.4f} | L/D={cl / max(cd, 1e-9):5.1f} | dVol={dvol_pct:.3f}%",
            flush=True,
        )
    return {"c_cells": c_cells, "Fn_c": 3.0, "mode": mode, "depths": rows}


def evaluate_gates(results: dict, baselines: dict) -> tuple[list[str], list[str]]:
    """Return (regression_failures, roadmap_gate_notes)."""
    reg = baselines.get("u1_foil_regression_bounds", {})
    gate = baselines.get("future_phase_gates", {}).get("U1_urans_foil", {})
    reg_fail: list[str] = []
    notes: list[str] = []

    if "naca0012" in results:
        n0_res = results["naca0012"]
        coarse_k0 = next((k for k in ("s96", "s80", "c48") if k in n0_res), "c48")
        fine_k0 = "s128" if "s128" in n0_res else ("c96" if "c96" in n0_res else "")
        a0_cd_max = reg.get(f"naca0012_{coarse_k0}_a0_cd_max", reg.get("naca0012_c48_a0_cd_max", 0.018))
        a0_cd_min = reg.get(f"naca0012_{coarse_k0}_a0_cd_min", 0.0)
        a4_cd_max = reg.get(f"naca0012_{coarse_k0}_a4_cd_max", reg.get("naca0012_c48_a4_cd_max", 0.024))
        a4_cd_min = reg.get(f"naca0012_{coarse_k0}_a4_cd_min", 0.0)
        c48 = n0_res[coarse_k0]["modes"]
        for mode, rows in c48.items():
            by_a = {r["alpha_deg"]: r for r in rows}
            if 0.0 in by_a:
                r0 = by_a[0.0]
                if abs(r0["CL"]) > reg.get("naca0012_a0_cl_abs_max", 0.002):
                    reg_fail.append(f"NACA0012 {coarse_k0} {mode} a=0 |CL|={abs(r0['CL']):.4f} > {reg.get('naca0012_a0_cl_abs_max', 0.002)}")
                if r0["CD"] > a0_cd_max:
                    reg_fail.append(f"NACA0012 {coarse_k0} {mode} a=0 CD={r0['CD']:.4f} > {a0_cd_max}")
                if a0_cd_min > 0.0 and r0["CD"] < a0_cd_min:
                    reg_fail.append(f"NACA0012 {coarse_k0} {mode} a=0 CD={r0['CD']:.4f} < {a0_cd_min}")
            if 4.0 in by_a:
                r4 = by_a[4.0]
                if r4["CL"] < reg.get("naca0012_c48_a4_cl_min", 0.33):
                    reg_fail.append(f"NACA0012 {coarse_k0} {mode} a=4 CL={r4['CL']:.4f} < {reg.get('naca0012_c48_a4_cl_min', 0.33)}")
                if r4["CD"] > a4_cd_max:
                    reg_fail.append(f"NACA0012 {coarse_k0} {mode} a=4 CD={r4['CD']:.4f} > {a4_cd_max}")
                if a4_cd_min > 0.0 and r4["CD"] < a4_cd_min:
                    reg_fail.append(f"NACA0012 {coarse_k0} {mode} a=4 CD={r4['CD']:.4f} < {a4_cd_min}")
        if fine_k0:
            fine_a0_cd_max = reg.get(f"naca0012_{fine_k0}_a0_cd_max", reg.get("naca0012_c96_a0_cd_max", 0.0145))
            fine_a0_cd_min = reg.get(f"naca0012_{fine_k0}_a0_cd_min", 0.0)
            for mode, rows in n0_res[fine_k0]["modes"].items():
                by_a = {r["alpha_deg"]: r for r in rows}
                if 0.0 in by_a and by_a[0.0]["CD"] > fine_a0_cd_max:
                    reg_fail.append(f"NACA0012 {fine_k0} {mode} a=0 CD={by_a[0.0]['CD']:.4f} > {fine_a0_cd_max}")
                if 0.0 in by_a and fine_a0_cd_min > 0.0 and by_a[0.0]["CD"] < fine_a0_cd_min:
                    reg_fail.append(f"NACA0012 {fine_k0} {mode} a=0 CD={by_a[0.0]['CD']:.4f} < {fine_a0_cd_min}")
                if 4.0 in by_a:
                    notes.append(
                        f"U1-1 NACA0012 {fine_k0} a=4: CL_err={by_a[4.0]['CL_rel_err']:.1%} (roadmap <= {gate.get('naca_cl_rel', 0.03):.0%}), "
                        f"CD={by_a[4.0]['CD']:.4f} (EFD {by_a[4.0]['CD_efd']:.4f})"
                    )
        else:
            r4_m = {r["alpha_deg"]: r for r in c48[next(iter(c48))]}.get(4.0)
            if r4_m:
                notes.append(
                    f"U1-1 NACA0012 {coarse_k0} a=4: CL_err={r4_m['CL_rel_err']:.1%} (roadmap <= {gate.get('naca_cl_rel', 0.03):.0%}), "
                    f"CD={r4_m['CD']:.4f} (EFD {r4_m['CD_efd']:.4f}, {r4_m['CD_rel_err']:.1%})"
                )

    if "naca2412" in results:
        n2_res = results["naca2412"]
        coarse_k2 = next((k for k in ("s96", "s80", "c48") if k in n2_res), "c48")
        fine_k2 = "s128" if "s128" in n2_res else ("c96" if "c96" in n2_res else "")
        n2_a0_cd_max = reg.get(f"naca2412_{coarse_k2}_a0_cd_max", reg.get("naca2412_c48_a0_cd_max", 0.020))
        n2_a0_cd_min = reg.get(f"naca2412_{coarse_k2}_a0_cd_min", 0.0)
        n2_a5_cd_max = reg.get(f"naca2412_{coarse_k2}_a5_cd_max", reg.get("naca2412_c48_a5_cd_max", 0.030))
        n2_a5_cd_min = reg.get(f"naca2412_{coarse_k2}_a5_cd_min", 0.0)
        c48 = n2_res[coarse_k2]["modes"]
        for mode, rows in c48.items():
            by_a = {r["alpha_deg"]: r for r in rows}
            if 0.0 in by_a:
                r0 = by_a[0.0]
                if r0["CL_rel_err"] > reg.get("naca2412_c48_a0_cl_rel_max", 0.08):
                    reg_fail.append(f"NACA2412 {coarse_k2} {mode} a=0 CL_rel={r0['CL_rel_err']:.3f} > {reg.get('naca2412_c48_a0_cl_rel_max', 0.08)}")
                if r0["CD"] > n2_a0_cd_max:
                    reg_fail.append(f"NACA2412 {coarse_k2} {mode} a=0 CD={r0['CD']:.4f} > {n2_a0_cd_max}")
                if n2_a0_cd_min > 0.0 and r0["CD"] < n2_a0_cd_min:
                    reg_fail.append(f"NACA2412 {coarse_k2} {mode} a=0 CD={r0['CD']:.4f} < {n2_a0_cd_min}")
            if 5.0 in by_a:
                r5 = by_a[5.0]
                if r5["CL_rel_err"] > reg.get("naca2412_c48_a5_cl_rel_max", 0.095):
                    reg_fail.append(f"NACA2412 {coarse_k2} {mode} a=5 CL_rel={r5['CL_rel_err']:.3f} > {reg.get('naca2412_c48_a5_cl_rel_max', 0.095)}")
                if r5["CD"] > n2_a5_cd_max:
                    reg_fail.append(f"NACA2412 {coarse_k2} {mode} a=5 CD={r5['CD']:.4f} > {n2_a5_cd_max}")
                if n2_a5_cd_min > 0.0 and r5["CD"] < n2_a5_cd_min:
                    reg_fail.append(f"NACA2412 {coarse_k2} {mode} a=5 CD={r5['CD']:.4f} < {n2_a5_cd_min}")
        if fine_k2:
            for mode, rows in n2_res[fine_k2]["modes"].items():
                by_a = {r["alpha_deg"]: r for r in rows}
                if 0.0 in by_a:
                    notes.append(
                        f"U1-2 NACA2412 {fine_k2} a=0: CL_err={by_a[0.0]['CL_rel_err']:.1%} (roadmap <= {gate.get('naca_cl_rel', 0.03):.0%}, "
                        f"{'MET' if by_a[0.0]['CL_rel_err'] <= gate.get('naca_cl_rel', 0.03) else 'GAP'})"
                    )
                if 5.0 in by_a:
                    notes.append(
                        f"U1-2 NACA2412 {fine_k2} a=5: CL_err={by_a[5.0]['CL_rel_err']:.1%} (roadmap <= {gate.get('naca_cl_rel', 0.03):.0%}, "
                        f"{'MET' if by_a[5.0]['CL_rel_err'] <= gate.get('naca_cl_rel', 0.03) else 'GAP'}), L/D={by_a[5.0]['L_over_D']:.1f}"
                    )
        else:
            r0_les = {r["alpha_deg"]: r for r in c48[next(iter(c48))]}.get(0.0)
            r5_les = {r["alpha_deg"]: r for r in c48[next(iter(c48))]}.get(5.0)
            if r0_les and r5_les:
                notes.append(
                    f"U1-2 NACA2412 {coarse_k2}: a=0 CL_err={r0_les['CL_rel_err']:.1%}, a=5 CL_err={r5_les['CL_rel_err']:.1%} "
                    f"(roadmap <= {gate.get('naca_cl_rel', 0.03):.0%}; CD={r0_les['CD']:.4f} vs EFD {r0_les['CD_efd']:.4f})"
                )

    if "helmbold" in results:
        by_ar = {w["AR"]: w for w in results["helmbold"]["wings"]}
        n_off = len(results["helmbold"]["z_offsets_cells"])
        spread_max = reg.get("helmbold_cl_offset_spread_max", 0.09)
        a0_max = reg.get("helmbold_a0_cl_offset_abs_max", 0.065)
        for ar, w in by_ar.items():
            # Offset 0 puts the chord plane on a cell face, so that grid is mirror-symmetric and zero-incidence lift is exact
            if abs(w["CL_a0_by_offset"][0]) > 0.002:
                reg_fail.append(f"Helmbold AR={ar} a=0 aligned-grid |CL|={abs(w['CL_a0_by_offset'][0]):.5f} > 0.002")
            # The offsets map onto each other under a z mirror, so their zero-incidence lifts cancel in the mean
            if abs(w["CL_a0"]) > 0.002:
                reg_fail.append(f"Helmbold AR={ar} a=0 offset-mean |CL|={abs(w['CL_a0']):.5f} > 0.002")
            max_rel = reg.get(f"helmbold_ar{int(ar)}_cl_rel_max", 0.04)
            if w["CL_rel_err"] > max_rel:
                reg_fail.append(f"Helmbold AR={ar} offset-mean CL_rel={w['CL_rel_err']:.3f} > {max_rel}")
            if w["CL_offset_spread"] > spread_max:
                reg_fail.append(f"Helmbold AR={ar} CL spread over grid offsets={w['CL_offset_spread']:.3f} > {spread_max}")
            # The mean over the offsets cancels by symmetry at zero incidence, so bound the largest single-offset lift too
            if w["CL_a0_offset_abs_max"] > a0_max:
                reg_fail.append(f"Helmbold AR={ar} a=0 largest |CL| over grid offsets={w['CL_a0_offset_abs_max']:.4f} > {a0_max}")
            if w["dCDi"] <= 0.002:
                reg_fail.append(f"Helmbold AR={ar} dCDi={w['dCDi']:.5f} <= 0.002")
            notes.append(
                f"U1-3 Helmbold AR={ar:.0f}: CL_err={w['CL_rel_err']:.1%} on the mean of {n_off} grid offsets "
                f"(roadmap <= {gate.get('helmbold_wing_cl_rel', 0.03):.0%}, "
                f"{'MET' if w['CL_rel_err'] <= gate.get('helmbold_wing_cl_rel', 0.03) else 'GAP'}); "
                f"offset spread {w['CL_offset_spread']:.1%}; a=0 |CL| up to {w['CL_a0_offset_abs_max']:.3f} on the shifted grids"
            )
        if 4.0 in by_ar and 6.0 in by_ar and by_ar[6.0]["CL_a5"] <= by_ar[4.0]["CL_a5"]:
            reg_fail.append("Helmbold AR=6 CL_a5 did not exceed AR=4 CL_a5")

    if "amc0009" in results:
        amc_res = results["amc0009"]
        coarse_key = "s90" if "s90" in amc_res else "n190"
        fine_key = "s128" if "s128" in amc_res else ("n254" if "n254" in amc_res else "")
        rows = amc_res[coarse_key]["points"]
        n_off = len(amc_res[coarse_key]["z_offsets_cells"])
        amc_re = float(amc_res[coarse_key].get("Re", 1.0e6))
        is_std_amc = abs(amc_re - 1.0e6) < 1.0 and tuple(r["alpha_deg"] for r in rows) == (2.0, 4.0, 6.0)
        cl_gate, cm_gate = gate.get("amc_naca0009_cl_rel", 0.06), gate.get("amc_naca0009_cm_rel", 0.04)
        rel_rows = [r for r in rows if abs(r["CL_efd"]) > 0.02 and abs(r["CM_efd"]) > 0.01]
        cl_max = max((r["CL_rel_err"] for r in rel_rows), default=0.0)
        cm_max = max((r["CM_rel_err"] for r in rel_rows), default=0.0)
        cd_rows = [r for r in rel_rows if r.get("CD_rel_err") is not None]
        cd_max = max((r["CD_rel_err"] for r in cd_rows), default=0.0)
        cl_spread = max((r["CL_offset_spread"] for r in rel_rows), default=0.0)
        cm_spread = max((r["CM_offset_spread"] for r in rel_rows), default=0.0)
        if is_std_amc and n_off == len(Z_OFFSETS_3D):
            for label, got, key, default in (
                ("offset-mean CL max_rel", cl_max, "amc0009_cl_rel_max", 0.095),
                ("offset-mean CM max_rel", cm_max, "amc0009_cm_rel_max", 0.045),
                ("offset-mean CD+disk max_rel", cd_max, "amc0009_cd_rel_max", 0.15),
                ("CL max spread over grid offsets", cl_spread, "amc0009_cl_offset_spread_max", 0.025),
                ("CM max spread over grid offsets", cm_spread, "amc0009_cm_offset_spread_max", 0.015),
            ):
                if got > reg.get(key, default):
                    reg_fail.append(f"AMC NACA 0009 {label}={got:.3f} > {reg.get(key, default)}")
            for a, b in zip(rows, rows[1:]):
                if b["CL"] <= a["CL"] or b["CM"] <= a["CM"]:
                    reg_fail.append(f"AMC NACA 0009 CL/CM not increasing from a={a['alpha_deg']} to a={b['alpha_deg']}")
        cd_gate = gate.get("amc_naca0009_cd_rel", 0.15)
        cd_span = ", ".join(f"{(r['CD_plus_disk'] - r['CD_efd']) / r['CD_efd']:+.1%}" for r in rows if r["CD_efd"])
        a_desc = f"{rows[0]['alpha_deg']:g}..{rows[-1]['alpha_deg']:g}" if rows else "empty"
        notes.append(
            f"U1-5 AMC NACA 0009 (Re={amc_re:.1e}, a={a_desc}, mean of {n_off} grid offset(s)): CL max_rel={cl_max:.1%} (roadmap <= {cl_gate:.0%}, "
            f"{'MET' if cl_max <= cl_gate else 'GAP'}), CM max_rel={cm_max:.1%} (roadmap <= {cm_gate:.0%}, "
            f"{'MET' if cm_max <= cm_gate else 'GAP'}), CD+disk max_rel={cd_max:.1%} ({cd_span}; roadmap <= {cd_gate:.0%}, "
            f"{'MET' if cd_max <= cd_gate else 'GAP'}); offset spread up to CL {cl_spread:.1%}, CM {cm_spread:.1%}"
        )
        if fine_key:
            coarse, fine = amc_res[coarse_key], amc_res[fine_key]
            fine_by_a = {r["alpha_deg"]: r for r in fine["points"]}
            for r in rows:
                rf = fine_by_a.get(r["alpha_deg"])
                if rf:
                    notes.append(
                        f"U1-5 AMC NACA 0009 a={r['alpha_deg']:g} grid check (c_mean/dz {coarse['c_mean_cells']:.1f} -> {fine['c_mean_cells']:.1f}): "
                        f"CL {r['CL']:.4f} -> {rf['CL']:.4f} (offset spread {r['CL_offset_spread']:.1%} -> {rf['CL_offset_spread']:.1%}), "
                        f"CM {r['CM']:.4f} -> {rf['CM']:.4f}, "
                        f"CD+disk {r['CD_plus_disk']:.4f} -> {rf['CD_plus_disk']:.4f} (EFD {r['CL_efd']:.4f}, {r['CM_efd']:.4f}, {r['CD_efd']:.4f})"
                    )

    if "freesurface" in results:
        rows = results["freesurface"]["depths"]
        ppw_gate = gate.get("parkin_perry_wu_lift_ratio_rel", 0.10)
        ppw_rows = [r for r in rows if r["h_over_c"] >= 0.50]
        max_ppw_err = max(r["ratio_rel_err"] for r in ppw_rows)
        max_all_err = max(r["ratio_rel_err"] for r in rows)
        max_dvol = max(r["dVol_pct"] for r in rows)
        if max_ppw_err > reg.get("freesurface_ppw_ratio_rel_max", 0.12):
            reg_fail.append(f"Free-surface PPW (h/c>=0.5) lift ratio max_rel={max_ppw_err:.3f} > {reg.get('freesurface_ppw_ratio_rel_max', 0.12)}")
        if max_all_err > reg.get("freesurface_ratio_rel_max", 0.14):
            reg_fail.append(f"Free-surface all-depth lift ratio max_rel={max_all_err:.3f} > {reg.get('freesurface_ratio_rel_max', 0.14)}")
        if max_dvol > reg.get("freesurface_dvol_pct_max", 0.50):
            reg_fail.append(f"Free-surface dVol max={max_dvol:.3f}% > {reg.get('freesurface_dvol_pct_max', 0.50)}%")
        for a, b in zip(rows, rows[1:]):
            if b["CL_ratio"] >= a["CL_ratio"]:
                reg_fail.append(
                    f"Free-surface lift ratio not monotonic: h/c={b['h_over_c']} ({b['CL_ratio']:.4f}) >= h/c={a['h_over_c']} ({a['CL_ratio']:.4f})"
                )
        notes.append(
            f"U1-4 Free-surface PPW/Wadlin (h/c=2.50..0.50): max_rel={max_ppw_err:.1%} "
            f"(roadmap <= {ppw_gate:.0%}, {'MET' if max_ppw_err <= ppw_gate else 'GAP'}); h/c=0.375 diag={rows[-1]['ratio_rel_err']:.1%}"
        )

    return reg_fail, notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="naca0012,naca2412,helmbold,amc0009,freesurface", help="Comma-separated suites to run")
    ap.add_argument("--mode", choices=("les", "sa", "sst", "both", "all"), default="both", help="Turbulence model(s) for 2D polars, or explicit model for 3D/FS (default: both -> SST on 3D/FS)")
    ap.add_argument("--uniform", action="store_true", help="Run legacy uniform grids instead of rectilinear stretched grids")
    ap.add_argument("--fine", action="store_true", help="Also run the fine 2D and AMC convergence cases")
    ap.add_argument("--amc-re", type=float, default=1.0e6, help="Reynolds number for AMC NACA 0009 (2e5, 4e5, 6e5, 8e5, or 1e6; default: 1e6)")
    ap.add_argument("--amc-alphas", default="2,4,6", help="Comma-separated AMC NACA 0009 incidence angles in deg (default: 2,4,6)")
    ap.add_argument("--amc-fine-all", action="store_true", help="Run all --amc-alphas on s128 when --fine is set (default: 4 deg)")
    ap.add_argument("--amc-aligned", action="store_true", help="Run AMC NACA 0009 at aligned z_off=0 only instead of 3 vertical offsets")
    ap.add_argument("--trans-tu", type=float, default=0.0, help="Optional freestream turbulence intensity Tu [%%] enabling wall-modeled SST transition (default: 0 = fully turbulent)")
    ap.add_argument("--strict", action="store_true", help="Exit 2 on regression bound failure")
    ap.add_argument("--json-out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    suites = {s.strip() for s in args.only.split(",") if s.strip()}
    valid = {"naca0012", "naca2412", "helmbold", "amc0009", "freesurface"}
    bad = suites - valid
    if bad:
        raise SystemExit(f"Unknown suite(s): {sorted(bad)}; valid: {sorted(valid)}")

    lam_bin = find_lam_bin(ROOT)
    work_root = _ensure_cache_root(lam_bin, user_work_dir("u1_viscous_hydrofoil"))
    lit = load_json(LIT_PATH)
    ladson = load_json(LADSON_PATH)
    baselines = load_json(BASELINES_PATH)
    modes = ("les", "sa", "sst") if args.mode == "all" else (("les", "sa") if args.mode == "both" else (args.mode,))
    mode_3d = ("les" if args.uniform else "sst") if args.mode in ("both", "all") else args.mode

    if args.trans_tu > 0.0:
        if args.uniform or mode_3d != "sst" or suites != {"amc0009"}:
            raise SystemExit(
                "--trans-tu > 0 is currently supported only for stretched-grid SST on `--only amc0009` "
                f"(got suites={sorted(suites)}, mode_3d={mode_3d!r}, uniform={args.uniform})."
            )

    print(f"Using lam CLI: {lam_bin}")
    print(f"Cache dir:     {work_root}")

    results: dict = {
        "suites": sorted(suites),
        "modes": list(modes),
        "mode_3d": mode_3d,
        "uniform": bool(args.uniform),
        "fine": bool(args.fine),
        "trans_tu": float(args.trans_tu),
    }
    if "naca0012" in suites:
        results["naca0012"] = run_naca0012(lam_bin, work_root, lit, ladson, modes, args.fine, uniform=args.uniform)
    if "naca2412" in suites:
        results["naca2412"] = run_naca2412(lam_bin, work_root, lit, modes, args.fine, uniform=args.uniform)
    if "helmbold" in suites:
        results["helmbold"] = run_helmbold_3d(lam_bin, work_root, mode=mode_3d, uniform=args.uniform)
    if "amc0009" in suites:
        amc_alphas = tuple(float(x.strip()) for x in args.amc_alphas.split(",") if x.strip())
        results["amc0009"] = run_amc_naca0009(
            lam_bin, work_root, load_json(AMC_PATH),
            mode=mode_3d, fine=args.fine, uniform=args.uniform,
            rey=args.amc_re, alphas=amc_alphas, aligned_only=args.amc_aligned,
            fine_all_alphas=args.amc_fine_all, trans_tu=args.trans_tu,
        )
    if "freesurface" in suites:
        results["freesurface"] = run_free_surface_submergence(lam_bin, work_root, mode=mode_3d, uniform=args.uniform)

    reg_fail, notes = evaluate_gates(results, baselines)
    results["roadmap_notes"] = notes
    results["regression_failures"] = reg_fail

    print("\n=== U1_urans_foil Roadmap Gate Scorecard ===", flush=True)
    for n in notes:
        print(f"  {n}", flush=True)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Wrote JSON report: {args.json_out}")

    if reg_fail:
        print("\nU1_urans_foil regression gate FAILED:")
        for fmsg in reg_fail:
            print(f"  - {fmsg}")
        return 2 if args.strict else 0

    print("\nU1_urans_foil regression gate: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
