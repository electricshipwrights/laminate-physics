#!/usr/bin/env python3
"""
Shared helpers for stretched-grid sharp-GCIBM `lam_interfoam` and `lam_seakeeping` scripts.

Extracted from the retired uniform `validate_interfoam_sdf.py` runner so downstream
validation, multi-fidelity, and seakeeping scripts share a single lightweight helper module.
"""
from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_lam_interfoam import GRAV, pack_sdf_input_binary, sdf_face_openings
from lbm_sdf_py import euler_to_quat
from sdf_brick_py import build_two_level_brick_py
from sdf_foil_py import Foil3D
from validate_lbm_sdf import (
    ensure_wigley_brick,
    pack_foil3d_f32,
    pack_pose_f32,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
)

CORPUS = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")
IF_CORPUS = CORPUS

SCHED_SDF_LES = (
    "if2_sdf_stretched_mom_les_predict:1,"
    "if3_sdf_stretched_prgh_rhs_init:1,"
    "if4_sdf_stretched_prgh_mg:1,"
    "if5_sdf_stretched_plic_vof_vel_step:1"
)
SCHED_SDF_SST = (
    "if2_sdf_stretched_mom_sst_predict:1,"
    "if3_sdf_stretched_prgh_rhs_init:1,"
    "if4_sdf_stretched_prgh_mg:1,"
    "if5_sdf_stretched_plic_vof_vel_step:1"
)


def to_stretched_state(state: np.ndarray, dims: tuple[int, int, int], dx: float) -> np.ndarray:
    """Promotes a 15-float `IfSdfCell` array to an 18-float uniform `IfSdfSCell` array `(cell, dxyz)`."""
    arr = np.asarray(state, dtype=np.float32)
    if arr.ndim == 1:
        n = dims[0] * dims[1] * dims[2]
        if arr.size == n * 18:
            return arr.reshape(dims + (18,))
        arr = arr.reshape(dims + (15,))
    if arr.shape[-1] == 18:
        return arr
    dxyz = np.full(dims + (3,), float(dx), dtype=np.float32)
    return np.concatenate([arr, dxyz], axis=-1).astype(np.float32)


def pack_stretched_sdf_input_binary(path: str, state: np.ndarray, dims: tuple[int, int, int], cfg: tuple) -> None:
    """Writes binary float32 input buffer for 18-float `IfSdfSCell` stretched `interfoam` kernels."""
    dt, dx, u_inf, c_alpha, omega_j, beta_hb = cfg
    nx, ny, nz = dims
    s_arr = np.ascontiguousarray(to_stretched_state(state, dims, dx), dtype=np.float32).reshape(-1)
    tail = struct.pack(
        "<9f",
        float(nx), float(ny), float(nz),
        float(dt), float(dx), float(u_inf), float(c_alpha), float(omega_j), float(beta_hb),
    )
    with open(path, "wb") as f:
        f.write(s_arr.tobytes())
        f.write(tail)


def run_diag_metal(diag_dir: str, state_flat: np.ndarray, dims: tuple[int, int, int], cfg: tuple, is_sdf: bool = True):
    """Runs `if6_sdf_stretched_two_phase_forces` on Metal for an 18-float (or uniform-promoted 15-float) state."""
    _ = is_sdf
    n_cells = dims[0] * dims[1] * dims[2]
    in_bin = os.path.join(diag_dir, "diag_in.bin")
    out_bin = os.path.join(diag_dir, "diag_out.bin")
    pack_stretched_sdf_input_binary(in_bin, state_flat, dims, cfg)
    subprocess.run(
        [os.path.join(diag_dir, "bench_metal"), in_bin, out_bin, "1", f"N={n_cells}"],
        capture_output=True, text=True, check=True,
    )
    with open(out_bin, "rb") as f:
        wv, ke, px, pz, fx, fz = struct.unpack("<6f", f.read(24))
    return dict(water_vol=wv, ke=ke, px=px, pz=pz, fx=fx, fz=fz)


run_if_diag_metal = run_diag_metal


def append_tail(state_bin: str, out_in_bin: str, dims: tuple[int, int, int], cfg: tuple):
    dt, dx, u_inf, c_alpha, omega_j, beta_hb = cfg
    nx, ny, nz = dims
    tail = struct.pack(
        "<9f",
        float(nx), float(ny), float(nz),
        float(dt), float(dx), float(u_inf), float(c_alpha), float(omega_j), float(beta_hb),
    )
    with open(state_bin, "rb") as fi:
        raw = fi.read()
    with open(out_in_bin, "wb") as fo:
        fo.write(raw)
        fo.write(tail)


def build_base_tank_sdf(
    dims: tuple[int, int, int],
    grid_origin: tuple[float, float, float],
    dx: float,
    z_ref: float,
    u_inf: float,
    sponge_in: int = 6,
    sponge_out: int = 10,
    sponge_max: float = 0.65,
) -> np.ndarray:
    nx, ny, nz = dims
    _ox, _oy, oz = grid_origin
    _ix, _iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    z = oz + (iz + 0.5) * dx
    gz = (GRAV * (z - z_ref)).astype(np.float32)

    bc = np.zeros(dims, dtype=np.float32)
    for i in range(nx):
        sp = 0.0
        if i < sponge_in:
            sp = ((sponge_in - i) / float(sponge_in)) ** 2 * sponge_max
        elif i >= nx - sponge_out:
            sp = ((i - (nx - sponge_out) + 1) / float(sponge_out)) ** 2 * sponge_max
        if sp > 0.0:
            bc[i, :, :] = sp
    bc[:, 0, :] = -1.0
    bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    bc[:, 1:-1, -1] = -2.0

    fl = (bc > -0.5).astype(np.float32)
    atm = (bc < -1.75).astype(np.float32)
    alpha = (gz < 0.0).astype(np.float32) * fl
    nu_t = np.full(dims, 1.0e-4, dtype=np.float32) * fl
    u_vel = np.full(dims, u_inf, dtype=np.float32) * (fl + atm)
    zeros = np.zeros(dims, dtype=np.float32)
    ones = np.ones(dims, dtype=np.float32)
    phi_init = np.full(dims, 10.0, dtype=np.float32)
    return np.stack(
        [alpha, nu_t, gz, bc, phi_init, zeros, u_vel, zeros, zeros, zeros, zeros, zeros, ones, ones, ones],
        axis=-1,
    ).astype(np.float32)


def apply_solid_vel_init(sdf_state: np.ndarray, dx: float | None = None) -> np.ndarray:
    """Zeros initial velocity and nu_t inside inactive solid cells (`phi <= 0`)."""
    _ = dx
    st = sdf_state.copy()
    act = (st[..., 4] > 0.0).astype(np.float32)
    st[..., 1] *= act
    st[..., 6] *= act
    st[..., 7] *= act
    st[..., 8] *= act
    return st


FOIL_CELLS_PER_CHORD = 48


def report_foil_resolution(mean_chord: float, dx: float) -> bool:
    """Print cells per mean chord, warn when the foil is under-resolved, and return whether it is resolved."""
    cells = mean_chord / dx
    resolved = cells >= FOIL_CELLS_PER_CHORD - 1e-6
    print(f"Foil resolution: {cells:.1f} cells per chord", flush=True)
    if not resolved:
        print(
            f"  WARNING: under {FOIL_CELLS_PER_CHORD} cells per chord, so lift and L/D may not be grid-converged",
            flush=True,
        )
    return resolved


INACTIVE_FOIL = Foil3D(
    section_kwargs=dict(),
    span_min=0.0, span_max=0.1, chord_root=0.1, chord_tip=0.1,
    sweep_tip=0.0, dihedral_tip=0.0, twist_root=0.0, twist_tip=0.0,
    d_thickness_tip=0.0, d_camber_tip=0.0, tip_radius=0.01, cap_min=True,
    mount_origin=(0.0, 0.0, 0.0), mount_quat=(1.0, 0.0, 0.0, 0.0),
    sym_axis=-1, sym_value=0.0, demi_off=0.0, csg_op=0, smooth_k=0.0, active=False,
)


def far_away_hull() -> dict:
    """A tiny hull brick well outside the tank, for appendage-only craft."""
    return build_two_level_brick_py(
        exact_fn=lambda x, y, z: math.sqrt((x - 20.0) ** 2 + y ** 2 + z ** 2) - 0.1,
        fine_dims=(4, 4, 4), fine_origin=(19.8, 0.0, -0.2), fine_spacing=(0.15, 0.15, 0.15),
        coarse_dims=(4, 4, 4), coarse_origin=(19.5, 0.0, -0.5), coarse_spacing=(0.35, 0.35, 0.35),
        block_size=2, band=0.1, sym_axis=1, sym_value=0.0,
    )


def h105_strut_foils() -> list[Foil3D]:
    """H105 foil with a surface-piercing T-strut, padded to the four appendage slots."""
    h105_w = Foil3D(
        section_kwargs=dict(thickness=0.16, camber=0.04, xCamber=0.45),
        span_min=0.0, span_max=0.48, chord_root=0.64, chord_tip=0.64,
        sweep_tip=0.0, dihedral_tip=0.0, twist_root=math.radians(10.0), twist_tip=math.radians(10.0),
        d_thickness_tip=0.0, d_camber_tip=0.0, tip_radius=0.02, cap_min=False,
        mount_origin=(1.24, 0.0, 0.78), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0, csg_op=0, smooth_k=0.0, active=True,
    )
    t_strut = Foil3D(
        section_kwargs=dict(thickness=0.15, camber=0.0),
        span_min=0.0, span_max=0.76, chord_root=0.48, chord_tip=0.48,
        sweep_tip=0.0, dihedral_tip=0.0, twist_root=0.0, twist_tip=0.0,
        d_thickness_tip=0.0, d_camber_tip=0.0, tip_radius=0.015, cap_min=True,
        mount_origin=(1.24, 0.0, 0.78), mount_quat=euler_to_quat(0.5 * math.pi, 0.0, 0.0),
        sym_axis=-1, sym_value=0.0, demi_off=0.0, csg_op=1, smooth_k=0.04, active=True,
    )
    return [h105_w, t_strut, INACTIVE_FOIL, INACTIVE_FOIL]


def uniform_pos_grid(dims: tuple[int, int, int], origin: tuple[float, float, float], dx: float) -> np.ndarray:
    """Returns `(nx, ny, nz, 3)` float32 cell-center coordinates for a uniform grid."""
    nx, ny, nz = dims
    ox, oy, oz = origin
    xs = (ox + (np.arange(nx, dtype=np.float32) + 0.5) * dx)
    ys = (oy + (np.arange(ny, dtype=np.float32) + 0.5) * dx)
    zs = (oz + (np.arange(nz, dtype=np.float32) + 0.5) * dx)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.stack([X, Y, Z], axis=-1).astype(np.float32)


__all__ = [
    "CORPUS",
    "IF_CORPUS",
    "FOIL_CELLS_PER_CHORD",
    "GRAV",
    "INACTIVE_FOIL",
    "SCHED_SDF_LES",
    "SCHED_SDF_SST",
    "append_tail",
    "apply_solid_vel_init",
    "build_base_tank_sdf",
    "ensure_wigley_brick",
    "far_away_hull",
    "h105_strut_foils",
    "pack_foil3d_f32",
    "pack_pose_f32",
    "pack_sdf_input_binary",
    "pack_stretched_sdf_input_binary",
    "pack_two_level_dims_f32",
    "pack_two_level_geom_f32",
    "report_foil_resolution",
    "run_diag_metal",
    "run_if_diag_metal",
    "sdf_face_openings",
    "to_stretched_state",
    "uniform_pos_grid",
]
