#!/usr/bin/env python3
"""
3D Metal GPU Physics, Parity & Throughput Validation for SDF Cut-Cell + Shared Spalding (1961)
Wall-Modelled Two-Phase `interFoam` (`lam_interfoam/interfoam.lay`).

Runs three live Apple Silicon Metal GPU experiments comparing binary-voxel `interFoam`
(`if1a`..`if6`) against SDF cut-cell + Spalding `interFoam` (`if0_sdf`..`if6_sdf`) for BOTH
Spalart-Allmaras URANS and 2nd-order Favre TVD-LW Vreman LES:

  1. Hydrostatic Submerged Sphere (32x32x32, sub-cell R = 4.15, 4.50, 4.85 cells):
     Verifies exact Archimedes buoyancy F_z = rho_w * g * (4/3)*pi*R^3 and zero rest drag F_x = 0.
  2. 3D Two-Phase Free-Surface H105 Hydrofoil + Piercing T-Strut Towing Tank
     (96x48x48 = 221,184 cells, U = 1.95 m/s, alpha = 10 deg, Re = 1.25e6, 833:1 water/air):
     Rasterized on GPU via `if0_sdf_two_level_craft_geom`; compares 15-step (255 dispatches)
     C99 vs Metal parity, water conservation, dynamic lift/drag, L/D, wave height, and Metal MCUPS.
  3. Real Baked Format-v2 Two-Level Hull `SDFBrick` (`validation/bricks/wigley_kajitani`):
     112x36x36 = 145,152 cells, Fn = 0.25 (U = 1.238 m/s, Re = 3.1e6); rasterized on GPU via
     `if0_sdf_two_level_geom`, verifying hydrostatic buoyancy, rest zero-drag, free-surface wave
     resistance + Spalding turbulent skin friction vs Kajitani (1983) / ITTC-57, and Metal throughput.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_lam_interfoam import GRAV, pack_input_binary, pack_sdf_input_binary, sdf_face_openings
from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from lam_sim import check_tank_size, check_wall_clearance, compile_kernel, compile_pipeline
from lbm_sdf_py import euler_to_quat
from run_interfoam_dambreak import parse_pipe_metrics
from sdf_brick_py import build_two_level_brick_py, read_two_level_brick_laminate
from sdf_foil_py import Foil3D, lam_params
from validate_lbm_sdf import ensure_wigley_brick

CORPUS = os.path.join(ROOT, "lam_interfoam", "interfoam.lay")
BUILD_ROOT = user_work_dir("if_sdf_val")

SCHED_VOX_SA = "if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:12,if5_vof_vel_step:1"
SCHED_VOX_LES = "if2_mom_les_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:12,if5_vof_vel_step:1"
SCHED_SDF_SA = "if2_sdf_mom_sa_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_mg:1,if5_sdf_vof_vel_step:1"
SCHED_SDF_LES = "if2_sdf_mom_les_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_mg:1,if5_sdf_vof_vel_step:1"
SCHED_SDF_SST = "if2_sdf_mom_sst_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_mg:1,if5_sdf_vof_vel_step:1"
SCHED_SDF_SST_PLIC = "if2_sdf_mom_sst_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_mg:1,if5_sdf_plic_vof_vel_step:1"


def pack_two_level_dims_f32(bk: dict) -> list[float]:
    fnx, fny, fnz = bk["fine_dims"]
    bdx, bdy, bdz = bk["block_dims"]
    cnx, cny, cnz = bk["coarse_dims"]
    return [
        float(fnx), float(fny), float(fnz),
        float(bk["block_size"]),
        float(bdx), float(bdy), float(bdz),
        float(cnx), float(cny), float(cnz),
        float(bk["sym_axis"]),
    ]


def pack_two_level_geom_f32(bk: dict) -> list[float]:
    return [
        *[float(x) for x in bk["fine_origin"]],
        *[float(x) for x in bk["fine_spacing"]],
        *[float(x) for x in bk["coarse_origin"]],
        *[float(x) for x in bk["coarse_spacing"]],
        float(bk["sym_value"]),
    ]


def pack_pose_f32(cg, pivot, quat, demi_off) -> list[float]:
    return [
        *[float(x) for x in cg],
        *[float(x) for x in pivot],
        *[float(x) for x in quat],
        float(demi_off),
    ]


def pack_foil3d_f32(f: Foil3D) -> list[float]:
    sec = [float(x) for x in lam_params(f.section_kwargs)]
    pf = [
        float(f.span_min), float(f.span_max), float(f.chord_root), float(f.chord_tip),
        float(f.sweep_tip), float(f.dihedral_tip), float(f.twist_root), float(f.twist_tip),
        float(f.d_thickness_tip), float(f.d_camber_tip), float(f.tip_radius),
        1.0 if f.cap_min else 0.0,
    ]
    return (
        sec
        + pf
        + [float(x) for x in f.mount_origin]
        + [float(x) for x in f.mount_quat]
        + [float(f.sym_axis), float(f.sym_value), float(f.demi_off), float(f.csg_op), float(f.smooth_k)]
        + [1.0 if f.active else 0.0]
    )


def run_diag_metal(diag_dir: str, state_flat: np.ndarray, dims: tuple[int, int, int], cfg: tuple, is_sdf: bool):
    n_cells = dims[0] * dims[1] * dims[2]
    in_bin = os.path.join(diag_dir, "diag_in.bin")
    out_bin = os.path.join(diag_dir, "diag_out.bin")
    if is_sdf:
        pack_sdf_input_binary(in_bin, state_flat.reshape(-1).tolist(), dims, cfg)
    else:
        pack_input_binary(in_bin, state_flat.reshape(-1).tolist(), dims, cfg)
    subprocess.run(
        [os.path.join(diag_dir, "bench_metal"), in_bin, out_bin, "1", f"N={n_cells}"],
        capture_output=True, text=True, check=True,
    )
    with open(out_bin, "rb") as f:
        wv, ke, px, pz, fx, fz = struct.unpack("<6f", f.read(24))
    return dict(water_vol=wv, ke=ke, px=px, pz=pz, fx=fx, fz=fz)


def append_tail(state_bin: str, out_in_bin: str, dims: tuple[int, int, int], cfg: tuple):
    dt, dx, u_inf, c_alpha, omega_j, beta_hb = cfg
    nx, ny, nz = dims
    tail = struct.pack("<9f", float(nx), float(ny), float(nz), float(dt), float(dx), float(u_inf), float(c_alpha), float(omega_j), float(beta_hb))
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
    ox, oy, oz = grid_origin
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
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
    # 15 floats: alpha, nu_t, gz, bc, phi, chi, u, v, w, p_rgh, p_prev, rhs, open_x, open_y, open_z
    return np.stack([alpha, nu_t, gz, bc, phi_init, zeros, u_vel, zeros, zeros, zeros, zeros, zeros, ones, ones, ones], axis=-1).astype(np.float32)


def sdf_to_voxel_state(sdf_state: np.ndarray, u_inf: float) -> tuple[np.ndarray, np.ndarray]:
    """Converts a 15-float SDF state to a 10-float binary-voxel state using the exact `phi <= 0` craft mask."""
    bc_sdf = sdf_state[..., 3]
    phi = sdf_state[..., 4]
    craft_mask = (bc_sdf > -0.5) & (phi <= 0.0)
    bc_vox = np.where(craft_mask, -1.25, bc_sdf).astype(np.float32)
    fl = (bc_vox > -0.5).astype(np.float32)
    atm = (bc_vox < -1.75).astype(np.float32)
    alpha = (sdf_state[..., 2] < 0.0).astype(np.float32) * fl
    nu_t = np.full_like(alpha, 1.0e-4) * fl
    u_vel = np.full_like(alpha, u_inf) * (fl + atm)
    zeros = np.zeros_like(alpha)
    vox = np.stack([alpha, nu_t, sdf_state[..., 2], bc_vox, u_vel, zeros, zeros, zeros, zeros, zeros], axis=-1).astype(np.float32)
    return vox, craft_mask


def apply_solid_vel_init(sdf_state: np.ndarray, dx: float | None = None) -> np.ndarray:
    """Zeros initial velocity and nu_t inside inactive solid cells (`phi <= 0`)."""
    st = sdf_state.copy()
    act = (st[..., 4] > 0.0).astype(np.float32)
    st[..., 1] *= act
    st[..., 6] *= act
    st[..., 7] *= act
    st[..., 8] *= act
    return st


# The H105 + strut case settles at about 48 cells per chord; at 16 and 32 its L/D is roughly 50% and 20% low.
# Measured on that one foil only (`study_sdf_position.py h105`), so treat it as guidance for others.
FOIL_CELLS_PER_CHORD = 48


def report_foil_resolution(mean_chord: float, dx: float) -> bool:
    """Print cells per mean chord, warn when the foil is under-resolved, and return whether it is resolved."""
    cells = mean_chord / dx
    resolved = cells >= FOIL_CELLS_PER_CHORD - 1e-6
    print(f"Foil resolution: {cells:.1f} cells per chord", flush=True)
    if not resolved:
        print(f"  WARNING: under {FOIL_CELLS_PER_CHORD} cells per chord, so lift and L/D may not be grid-converged", flush=True)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="Also fail on tracked known target failures (e.g. Wigley excess drag / H105 L/D)")
    args = ap.parse_args()

    os.makedirs(BUILD_ROOT, exist_ok=True)
    wig_base = ensure_wigley_brick(ROOT)
    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}\n")

    # Compile runtime-N diagnostic kernels once
    diag_vox_dir = os.path.join(BUILD_ROOT, "if6_vox")
    diag_sdf_dir = os.path.join(BUILD_ROOT, "if6_sdf")
    compile_kernel(lam_bin, CORPUS, "if6_two_phase_forces", diag_vox_dir, dims="N=1", allow_cli_dims=True)
    compile_kernel(lam_bin, CORPUS, "if6_sdf_two_phase_forces", diag_sdf_dir, dims="N=1", allow_cli_dims=True)

    # =========================================================================
    # TEST 1: Hydrostatic Submerged Sphere Archimedes Buoyancy (32x32x32)
    # =========================================================================
    print("=" * 84)
    print("TEST 1: Hydrostatic Submerged Sphere Archimedes Buoyancy (32x32x32, sub-cell R)")
    print("=" * 84)
    dims_s = (32, 32, 32)
    dx_s = 0.04
    eps_s = 0.65 * dx_s
    cfg_s = (0.003, dx_s, 0.0, 1.0, 0.78, 0.58)
    cx, cy, cz = 15.73 * dx_s, 15.61 * dx_s, 12.37 * dx_s
    z_ref_s = 26.0 * dx_s  # sphere fully submerged

    ix, iy, iz = np.meshgrid(np.arange(32), np.arange(32), np.arange(32), indexing="ij")
    xs = (ix + 0.5) * dx_s
    ys = (iy + 0.5) * dx_s
    zs = (iz + 0.5) * dx_s

    print(f"{'R (cells)':>9} | {'Exact Fz (N)':>12} | {'Voxel Fz (err)':>18} | {'SDF Fz (err)':>18} | {'SDF Rest Fx':>11}")
    print("-" * 84)
    sphere_errs = []
    sphere_rest_fxs = []
    for r_cells in (4.15, 4.50, 4.85):
        r_m = r_cells * dx_s
        exact_fz = 1000.0 * GRAV * (4.0 / 3.0) * math.pi * (r_m ** 3)
        st_sdf = build_base_tank_sdf(dims_s, (0.0, 0.0, 0.0), dx_s, z_ref_s, 0.0, sponge_in=0, sponge_out=0)
        def phi_at(off):
            return np.sqrt((xs + off[0] * dx_s - cx) ** 2 + (ys + off[1] * dx_s - cy) ** 2 + (zs + off[2] * dx_s - cz) ** 2) - r_m

        phi = phi_at((0.0, 0.0, 0.0))
        sig = np.clip(0.5 - phi / (2.0 * eps_s), 0.0, 1.0)
        chi = (sig * sig * (3.0 - 2.0 * sig)) * (st_sdf[..., 3] > -0.5)
        st_sdf[..., 4] = phi.astype(np.float32)
        st_sdf[..., 5] = chi.astype(np.float32)
        st_sdf[..., 12:15] = sdf_face_openings(phi_at, dx_s)
        st_vox, _ = sdf_to_voxel_state(st_sdf, 0.0)

        dv = run_diag_metal(diag_vox_dir, st_vox, dims_s, cfg_s, is_sdf=False)
        ds = run_diag_metal(diag_sdf_dir, st_sdf, dims_s, cfg_s, is_sdf=True)
        ev = 100.0 * (dv["fz"] - exact_fz) / exact_fz
        es = 100.0 * (ds["fz"] - exact_fz) / exact_fz
        sphere_errs.append(abs(es))
        sphere_rest_fxs.append(abs(ds["fx"]))
        print(f"{r_cells:9.2f} | {exact_fz:12.4f} | {dv['fz']:8.4f} ({ev:+6.2f}%) | {ds['fz']:8.4f} ({es:+6.2f}%) | {ds['fx']:+11.2e}")

    # =========================================================================
    # TEST 2: 3D Two-Phase Free-Surface H105 Hydrofoil + Piercing T-Strut Towing Tank
    #         (96x48x48 = 221,184 cells, U = 1.95 m/s, alpha = 10 deg, Re = 1.25e6)
    # =========================================================================
    print("\n" + "=" * 84)
    print("TEST 2: 3D Two-Phase Free-Surface H105 Hydrofoil + T-Strut (96x48x48, Re = 1.25e6)")
    print("=" * 84)
    dims_f = (96, 48, 48)
    nx, ny, nz = dims_f
    n_f = nx * ny * nz
    dx_f = 0.040
    dt_f = 0.0030
    u_f = 1.95
    z_ref_f = 1.04  # 26 water cells deep, 22 air cells headroom
    origin_f = (0.0, -0.5 * ny * dx_f, 0.0)
    eps_f = 0.65 * dx_f
    cfg_f = (dt_f, dx_f, u_f, 1.0, 0.78, 0.58)

    # Far-away dummy hull brick so the H105 wing + vertical T-strut alone define the craft
    far_hull = far_away_hull()
    foils_f = h105_strut_foils()
    report_foil_resolution(0.5 * (foils_f[0].chord_root + foils_f[0].chord_tip), dx_f)
    pose_f = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)

    # Compile & run `if0_sdf_two_level_craft_geom` directly on Metal GPU!
    if0_craft_dir = os.path.join(BUILD_ROOT, "if0_craft")
    p_len, s_len, c_len = len(far_hull["pool_f32"]), len(far_hull["slots"]), len(far_hull["coarse_f32"])
    compile_kernel(
        lam_bin, CORPUS, "if0_sdf_two_level_craft_geom", if0_craft_dir,
        dims=f"N={n_f},P={p_len},S={s_len},C={c_len}", build_sim=False,
    )
    base_f = build_base_tank_sdf(dims_f, origin_f, dx_f, z_ref_f, u_f)
    craft_in = np.concatenate([
        base_f.reshape(-1),
        far_hull["pool_f32"],
        far_hull["slots"].astype(np.float32),
        far_hull["coarse_f32"],
        np.array(pack_two_level_dims_f32(far_hull), dtype=np.float32),
        np.array(pack_two_level_geom_f32(far_hull), dtype=np.float32),
        np.array(pack_pose_f32(*pose_f), dtype=np.float32),
        np.array([x for f in foils_f for x in pack_foil3d_f32(f)], dtype=np.float32),
        np.array([nx, ny, nz, *origin_f, dx_f, eps_f], dtype=np.float32),
    ])
    c_in_bin = os.path.join(if0_craft_dir, "in.bin")
    c_out_bin = os.path.join(if0_craft_dir, "out.bin")
    craft_in.tofile(c_in_bin)
    rc = subprocess.run([os.path.join(if0_craft_dir, "bench_metal"), c_in_bin, c_out_bin, "1"], capture_output=True, text=True, check=True)
    print(f"GPU H105+Strut rasterization: {rc.stdout.strip()}")
    st0_sdf_f = apply_solid_vel_init(np.fromfile(c_out_bin, dtype=np.float32).reshape(dims_f + (15,)), dx_f)
    check_wall_clearance(st0_sdf_f, dx_f, label="H105 foil")
    check_tank_size(
        st0_sdf_f, dx_f, u_inf=u_f, label="H105 foil",
        allow_confined="compact 1 s start-up foil regression tank (high projected-foil blockage and Fn_h=0.62)",
    )
    st0_vox_f, craft_mask_f = sdf_to_voxel_state(st0_sdf_f, u_f)
    n_sol_f = int(np.sum(craft_mask_f))
    n_cut_f = int(np.sum((st0_sdf_f[..., 5] > 0.01) & (st0_sdf_f[..., 5] < 0.99)))
    print(f"Grid: {n_f:,} cells | solid (phi<=0): {n_sol_f:,} | cut-cells (0.01<chi<0.99): {n_cut_f:,}")

    # Measure exact static buoyancy (at u=0) for both Voxel and SDF so we report dynamic lift cleanly
    st_rest_sdf_f = st0_sdf_f.copy(); st_rest_sdf_f[..., 6:9] = 0.0
    st_rest_vox_f = st0_vox_f.copy(); st_rest_vox_f[..., 4:7] = 0.0
    buoy_vox_f = run_diag_metal(diag_vox_dir, st_rest_vox_f, dims_f, cfg_f, is_sdf=False)["fz"]
    buoy_sdf_f = run_diag_metal(diag_sdf_dir, st_rest_sdf_f, dims_f, cfg_f, is_sdf=True)["fz"]
    rest_fx_sdf_f = run_diag_metal(diag_sdf_dir, st_rest_sdf_f, dims_f, cfg_f, is_sdf=True)["fx"]
    print(f"Hydrostatic buoyancy: Voxel Fz0={buoy_vox_f:.2f} N | SDF Fz0={buoy_sdf_f:.2f} N (SDF rest Fx={rest_fx_sdf_f:+.2e} N)")

    # Compile all 4 pipelines (Voxel SA/LES, SDF+Spalding SA/LES) for 221,184 cells
    pipe_specs_f = [
        ("Voxel SA", "p_f_vox_sa", SCHED_VOX_SA, False, st0_vox_f, buoy_vox_f),
        ("SDF+Spalding SA", "p_f_sdf_sa", SCHED_SDF_SA, True, st0_sdf_f, buoy_sdf_f),
        ("Voxel LES", "p_f_vox_les", SCHED_VOX_LES, False, st0_vox_f, buoy_vox_f),
        ("SDF+Spalding LES", "p_f_sdf_les", SCHED_SDF_LES, True, st0_sdf_f, buoy_sdf_f),
    ]
    for _, pkey, sched, _, _, _ in pipe_specs_f:
        compile_pipeline(lam_bin, CORPUS, sched, n_f, os.path.join(BUILD_ROOT, pkey))

    # 15-step (225 dispatches) C99 vs Metal parity on SDF+Spalding SA & LES
    parity_diffs = {}
    for label, pkey in [("SDF-SA", "p_f_sdf_sa"), ("SDF-LES", "p_f_sdf_les")]:
        pdir = os.path.join(BUILD_ROOT, pkey)
        in_p = os.path.join(pdir, "in15.bin")
        out_c = os.path.join(pdir, "out_c15.bin")
        out_m = os.path.join(pdir, "out_m15.bin")
        pack_sdf_input_binary(in_p, st0_sdf_f.reshape(-1).tolist(), dims_f, cfg_f)
        subprocess.run([os.path.join(pdir, "pipe_c"), in_p, out_c, "15"], capture_output=True, text=True, check=True)
        subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_m, "15"], capture_output=True, text=True, check=True)
        ac = np.fromfile(out_c, dtype=np.float32)
        am = np.fromfile(out_m, dtype=np.float32)
        pdiff = float(np.max(np.abs(ac - am)))
        parity_diffs[label] = pdiff
        print(f"15-step (225 dispatches) C99 vs Metal parity ({label}, 221k cells): max|diff|={pdiff:.3e}")

    print(f"\n{'Model (320 steps = 4,800 dispatches)':<22} | {'ms/step':>7} | {'MCUPS':>6} | {'Fx (N)':>8} | {'Fz_dyn':>8} | {'L/D':>5} | {'dVol%':>6}")
    print("-" * 84)
    h105_metrics = {}
    for label, pkey, _, is_sdf, st0, fz0 in pipe_specs_f:
        pdir = os.path.join(BUILD_ROOT, pkey)
        in_p = os.path.join(pdir, "in320.bin")
        out_p = os.path.join(pdir, "out320.bin")
        if is_sdf:
            pack_sdf_input_binary(in_p, st0.reshape(-1).tolist(), dims_f, cfg_f)
        else:
            pack_input_binary(in_p, st0.reshape(-1).tolist(), dims_f, cfg_f)
        d0 = run_diag_metal(diag_sdf_dir if is_sdf else diag_vox_dir, st0, dims_f, cfg_f, is_sdf)
        res = subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, "320"], capture_output=True, text=True, check=True)
        met = parse_pipe_metrics(res.stdout)
        # Average forces over steps 280..320 (4 samples x 10 steps) to smooth transient waves
        st_cur = np.fromfile(out_p, dtype=np.float32)
        fxs, fzs = [], []
        cur_in = os.path.join(pdir, "cur.bin")
        cur_out = os.path.join(pdir, "cur_out.bin")
        append_tail(out_p, cur_in, dims_f, cfg_f)
        for _ in range(4):
            subprocess.run([os.path.join(pdir, "pipe_metal"), cur_in, cur_out, "10"], capture_output=True, text=True, check=True)
            st_cur = np.fromfile(cur_out, dtype=np.float32)
            d = run_diag_metal(diag_sdf_dir if is_sdf else diag_vox_dir, st_cur, dims_f, cfg_f, is_sdf)
            fxs.append(d["fx"])
            fzs.append(d["fz"] - fz0)
            append_tail(cur_out, cur_in, dims_f, cfg_f)
        d_last = run_diag_metal(diag_sdf_dir if is_sdf else diag_vox_dir, st_cur, dims_f, cfg_f, is_sdf)
        fx_m, fz_m = float(np.mean(fxs)), float(np.mean(fzs))
        dvol = 100.0 * abs(d_last["water_vol"] - d0["water_vol"]) / max(d0["water_vol"], 1e-9)
        h105_metrics[label] = dict(fx=fx_m, fz_dyn=fz_m, ld=fz_m / max(abs(fx_m), 1e-6), dvol_pct=dvol)
        print(f"{label:<22} | {met['ms_per_step']:7.3f} | {met['mcups']:6.1f} | {fx_m:8.2f} | {fz_m:8.2f} | {fz_m / max(abs(fx_m), 1e-6):5.2f} | {dvol:5.2f}%")

    # =========================================================================
    # TEST 3: Real Baked Format-v2 Two-Level Hull `SDFBrick` (`wigley_kajitani`)
    #         L = 2.5 m, B = 0.25 m, T = 0.15625 m, Fn = 0.25 (U = 1.238 m/s, Re = 3.1e6)
    # =========================================================================
    print("\n" + "=" * 84)
    print("TEST 3: Real Baked Two-Level Wigley Hull SDFBrick (112x36x36, Fn = 0.25, Re = 3.1e6)")
    print("=" * 84)
    wig = read_two_level_brick_laminate(wig_base)
    dims_w = (112, 36, 36)
    wx, wy, wz = dims_w
    n_w = wx * wy * wz
    dx_w = 0.042
    dt_w = 0.0040
    u_w = 0.25 * math.sqrt(GRAV * 2.5)  # 1.2381 m/s -> Fn = 0.25!
    origin_w = (-1.80, -0.5 * wy * dx_w, -0.84)
    z_ref_w = 0.0  # waterline at z = 0.0 in Wigley brick coords!
    eps_w = 0.65 * dx_w
    cfg_w = (dt_w, dx_w, u_w, 1.0, 0.78, 0.58)
    pose_w = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)

    if0_wig_dir = os.path.join(BUILD_ROOT, "if0_wigley")
    wp, ws, wc = len(wig["pool_f32"]), len(wig["slots"]), len(wig["coarse_f32"])
    compile_kernel(
        lam_bin, CORPUS, "if0_sdf_two_level_geom", if0_wig_dir,
        dims=f"N={n_w},P={wp},S={ws},C={wc}", build_sim=False,
    )
    base_w = build_base_tank_sdf(dims_w, origin_w, dx_w, z_ref_w, u_w)
    wig_in = np.concatenate([
        base_w.reshape(-1),
        wig["pool_f32"],
        wig["slots"].astype(np.float32),
        wig["coarse_f32"],
        np.array(pack_two_level_dims_f32(wig), dtype=np.float32),
        np.array(pack_two_level_geom_f32(wig), dtype=np.float32),
        np.array(pack_pose_f32(*pose_w), dtype=np.float32),
        np.array([wx, wy, wz, *origin_w, dx_w, eps_w], dtype=np.float32),
    ])
    w_in_bin = os.path.join(if0_wig_dir, "in.bin")
    w_out_bin = os.path.join(if0_wig_dir, "out.bin")
    wig_in.tofile(w_in_bin)
    rw = subprocess.run([os.path.join(if0_wig_dir, "bench_metal"), w_in_bin, w_out_bin, "1"], capture_output=True, text=True, check=True)
    print(f"GPU Wigley brick rasterization: {rw.stdout.strip()}")
    st0_sdf_w = apply_solid_vel_init(np.fromfile(w_out_bin, dtype=np.float32).reshape(dims_w + (15,)), dx_w)
    check_wall_clearance(st0_sdf_w, dx_w, label="Wigley")
    check_tank_size(
        st0_sdf_w, dx_w, u_inf=u_w, label="Wigley",
        allow_confined="legacy 1.3 s small-tank regression check (known ~12% blockage bias; see Study F wigley_wide)",
    )
    st0_vox_w, craft_mask_w = sdf_to_voxel_state(st0_sdf_w, u_w)

    # Analytic Wigley displacement at z <= 0: V = (4/9)*L*B*T = (4/9)*2.5*0.25*0.15625 = 0.04340 m^3 -> Buoyancy = 425.8 N!
    exact_buoy_w = 1000.0 * GRAV * (4.0 / 9.0) * 2.5 * 0.25 * 0.15625
    s_wet_w = 0.931  # Kajitani (1983) 2.5m Wigley wetted area [m^2]
    q_s_w = 0.5 * 1000.0 * (u_w ** 2) * s_wet_w

    st_rest_sdf_w = st0_sdf_w.copy(); st_rest_sdf_w[..., 6:9] = 0.0
    st_rest_vox_w = st0_vox_w.copy(); st_rest_vox_w[..., 4:7] = 0.0
    d_rw_vox = run_diag_metal(diag_vox_dir, st_rest_vox_w, dims_w, cfg_w, is_sdf=False)
    d_rw_sdf = run_diag_metal(diag_sdf_dir, st_rest_sdf_w, dims_w, cfg_w, is_sdf=True)
    print(
        f"Wigley rest buoyancy (exact={exact_buoy_w:.1f} N): "
        f"Voxel={d_rw_vox['fz']:.1f} N (Fx={d_rw_vox['fx']:+.2e}) | "
        f"SDF={d_rw_sdf['fz']:.1f} N (Fx={d_rw_sdf['fx']:+.2e})"
    )

    pipe_specs_w = [
        ("Wigley Voxel SA", "p_w_vox_sa", SCHED_VOX_SA, False, st0_vox_w),
        ("Wigley SDF+Spalding SA", "p_w_sdf_sa", SCHED_SDF_SA, True, st0_sdf_w),
        ("Wigley Voxel LES", "p_w_vox_les", SCHED_VOX_LES, False, st0_vox_w),
        ("Wigley SDF+Spalding LES", "p_w_sdf_les", SCHED_SDF_LES, True, st0_sdf_w),
    ]
    for _, pkey, sched, _, _ in pipe_specs_w:
        compile_pipeline(lam_bin, CORPUS, sched, n_w, os.path.join(BUILD_ROOT, pkey))

    print(f"\n{'Model (320 steps, Fn=0.25, Ref Ct~0.0049)':<25} | {'ms/step':>7} | {'MCUPS':>6} | {'Rt (N)':>8} | {'Ct':>8} | {'dVol%':>6}")
    print("-" * 84)
    wig_metrics = {}
    for label, pkey, _, is_sdf, st0 in pipe_specs_w:
        pdir = os.path.join(BUILD_ROOT, pkey)
        in_p = os.path.join(pdir, "in320.bin")
        out_p = os.path.join(pdir, "out320.bin")
        if is_sdf:
            pack_sdf_input_binary(in_p, st0.reshape(-1).tolist(), dims_w, cfg_w)
        else:
            pack_input_binary(in_p, st0.reshape(-1).tolist(), dims_w, cfg_w)
        d0 = run_diag_metal(diag_sdf_dir if is_sdf else diag_vox_dir, st0, dims_w, cfg_w, is_sdf)
        res = subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, "320"], capture_output=True, text=True, check=True)
        met = parse_pipe_metrics(res.stdout)
        cur_in = os.path.join(pdir, "cur.bin")
        cur_out = os.path.join(pdir, "cur_out.bin")
        append_tail(out_p, cur_in, dims_w, cfg_w)
        fxs = []
        st_cur = np.fromfile(out_p, dtype=np.float32)
        for _ in range(4):
            subprocess.run([os.path.join(pdir, "pipe_metal"), cur_in, cur_out, "10"], capture_output=True, text=True, check=True)
            st_cur = np.fromfile(cur_out, dtype=np.float32)
            d = run_diag_metal(diag_sdf_dir if is_sdf else diag_vox_dir, st_cur, dims_w, cfg_w, is_sdf)
            fxs.append(d["fx"])
            append_tail(cur_out, cur_in, dims_w, cfg_w)
        d_last = run_diag_metal(diag_sdf_dir if is_sdf else diag_vox_dir, st_cur, dims_w, cfg_w, is_sdf)
        rt = float(np.mean(fxs))
        ct = rt / q_s_w
        dvol = 100.0 * abs(d_last["water_vol"] - d0["water_vol"]) / max(d0["water_vol"], 1e-9)
        wig_metrics[label] = dict(rt=rt, ct=ct, dvol_pct=dvol)
        print(f"{label:<25} | {met['ms_per_step']:7.3f} | {met['mcups']:6.1f} | {rt:8.2f} | {ct:8.5f} | {dvol:5.2f}%")

    # Enforce regression bounds from validation/baselines.json
    baselines = json.load(open(os.path.join(ROOT, "validation", "baselines.json"), encoding="utf-8"))
    bounds = baselines.get("sdf_validation_bounds", {}).get("interfoam_sdf")
    if bounds:
        violations = []
        known_failures = []
        if max(sphere_errs) > bounds["sphere_buoy_err_pct_max"]:
            violations.append(f"Sphere SDF buoyancy max err {max(sphere_errs):.2f}% > {bounds['sphere_buoy_err_pct_max']:.2f}%")
        if max(sphere_rest_fxs) > bounds["rest_fx_max"]:
            violations.append(f"Sphere SDF rest |Fx|={max(sphere_rest_fxs):.3e} > {bounds['rest_fx_max']:.3e}")
        if abs(rest_fx_sdf_f) > bounds["rest_fx_max"]:
            violations.append(f"H105 SDF rest |Fx|={abs(rest_fx_sdf_f):.3e} > {bounds['rest_fx_max']:.3e}")
        wig_buoy_err_pct = abs(100.0 * (d_rw_sdf["fz"] - exact_buoy_w) / exact_buoy_w)
        if wig_buoy_err_pct > bounds["wigley_buoy_err_pct_max"]:
            violations.append(f"Wigley SDF buoyancy err {wig_buoy_err_pct:.2f}% > {bounds['wigley_buoy_err_pct_max']:.2f}%")
        for plabel, pdiff in parity_diffs.items():
            if pdiff > bounds["parity_15step_max"]:
                violations.append(f"H105 {plabel} 15-step C99/Metal parity {pdiff:.3e} > {bounds['parity_15step_max']:.3e}")
        ld_reg_min = bounds.get("h105_ld_regression_min", bounds["h105_ld_min"])
        for mlabel in ("SDF+Spalding SA", "SDF+Spalding LES"):
            hm = h105_metrics[mlabel]
            if hm["dvol_pct"] > bounds["h105_dvol_pct_max"]:
                violations.append(f"H105 {mlabel} dVol={hm['dvol_pct']:.2f}% > {bounds['h105_dvol_pct_max']:.2f}%")
            if hm["ld"] < ld_reg_min or hm["ld"] > bounds["h105_ld_max"]:
                violations.append(f"H105 {mlabel} L/D={hm['ld']:.2f} outside regression [{ld_reg_min}, {bounds['h105_ld_max']}]")
            elif hm["ld"] < bounds["h105_ld_min"]:
                known_failures.append(f"H105 {mlabel} L/D={hm['ld']:.2f} < target {bounds['h105_ld_min']} (excess coarse-grid drag)")
        ct_reg_max = bounds.get("wigley_ct_regression_max", bounds["wigley_ct_max"])
        for mlabel in ("Wigley SDF+Spalding SA", "Wigley SDF+Spalding LES"):
            wm = wig_metrics[mlabel]
            if wm["dvol_pct"] > bounds["wigley_dvol_pct_max"]:
                violations.append(f"{mlabel} dVol={wm['dvol_pct']:.2f}% > {bounds['wigley_dvol_pct_max']:.2f}%")
            if wm["ct"] < bounds["wigley_ct_min"] or wm["ct"] > ct_reg_max:
                violations.append(f"{mlabel} Ct={wm['ct']:.5f} outside regression [{bounds['wigley_ct_min']}, {ct_reg_max}]")
            elif wm["ct"] > bounds["wigley_ct_max"]:
                known_failures.append(f"{mlabel} Ct={wm['ct']:.5f} > target {bounds['wigley_ct_max']} (excess coarse-grid drag vs ~0.0049 ref)")
        if known_failures:
            print("\nKNOWN FAILURES (tracked; use --strict to exit non-zero):\n  " + "\n  ".join(known_failures))
        if violations or (args.strict and known_failures):
            all_v = violations + (known_failures if args.strict else [])
            print("\ninterFoam SDF validation gate FAILED:\n  " + "\n  ".join(all_v), file=sys.stderr)
            raise SystemExit(2)
        if known_failures:
            print(f"\ninterFoam SDF validation gate: PASS (with {len(known_failures)} tracked known failure(s) above)")
        else:
            print("\ninterFoam SDF validation gate: PASS")


if __name__ == "__main__":
    main()
