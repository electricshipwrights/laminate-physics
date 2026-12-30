#!/usr/bin/env python3
"""
Standalone physics & numerics verification for exact symmetric 3x3x3 cell-volume
quadrature `chi` in `lam_seakeeping` two-level CAD-brick kernels:
  - `sk0_sdf_two_level_hull`
  - `sk0_sdf_two_level_craft`
  - `sk0_sdf_stretched_two_level_hull`

Verifies:
  T1. Uniform two-level Wigley IV brick (`sk0_sdf_two_level_hull` + `sk6_forces_moments`):
      - Eliminates convex-hull smoothstep volume bias (`|V_quad - V_exact| / V_exact < 0.6%`
        vs `~+0.8%..+2%` smoothstep bias at `eps_sdf = 0.60*dx`),
      - Calm hydrostatic Archimedes buoyancy matches `rho * g * V_exact` within `1.0%`,
      - Exact `0.000e+00` bit-for-bit F32 `y <-> -y` mirror symmetry at upright & pitched poses.
  T2. Hybrid craft with thin H105 hydrofoil + CSG strut (`sk0_sdf_two_level_craft`):
      - Eliminates smoothstep volume bias on thin (`t ~ 0.96*dx`) foil appendages,
      - Exact `0.000e+00` bit-for-bit F32 `y <-> -y` mirror symmetry across hull + foils,
      - Direct unpruned 27-point Python parity (`max|dchi| < 1e-5`) across multi-slot CSG
        (`union`, `smoothUnion`, `subtract`) at a general 3D SE(3) roll/pitch/yaw pose.
  T3. Rectilinear stretched two-level Wigley IV brick (`sk0_sdf_stretched_two_level_hull`):
      - Accurate displaced volume `sum(chi * dx * dy * dz)` on a 2.4:1 stretched grid (`< 0.6%`),
      - Exact `0.000e+00` bit-for-bit F32 `y <-> -y` mirror symmetry on stretched grids.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from gen_lam_seakeeping import euler_zyx_to_quat
from gen_two_level_vof_seakeeping_fixtures import analytic_wigley_phi_body
from lam_cli import find_lam_bin
from lam_sim import compile_kernel, parse_fault_bits
from sdf_brick_py import build_two_level_brick_py
from stretched_grid import make_stretched_axis, make_stretched_grid_3d
from validate_interfoam_sdf import (
    INACTIVE_FOIL,
    pack_foil3d_f32,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
)
from sdf_foil_py import Foil3D, eval_two_level_craft_py

SK_CORPUS = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")
RHO_W = 1000.0
GRAV = 9.81


def _make_cfg31(
    dx: float,
    hull_l: float,
    hull_b: float,
    hull_t: float,
    hull_f: float,
    eps_sdf: float,
    cg=(0.0, 0.0, 0.0),
    pitch_rad: float = 0.0,
) -> np.ndarray:
    qw, qx, qy, qz = euler_zyx_to_quat(0.0, pitch_rad, 0.0)
    return np.array(
        [
            0.002, dx, 0.0, 1.0, 0.78, 0.42,
            0.0, 2.0, 0.0, 4.4, 0.0, 0.6,
            hull_l, hull_b, hull_t, hull_f, 0.0, eps_sdf,
            cg[0], cg[1], cg[2], qw, qx, qy, qz,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
        dtype=np.float32,
    )


def _smoothstep_chi_np(phi: np.ndarray, eps) -> np.ndarray:
    t = np.clip(0.5 - phi / np.maximum(2.0 * eps, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _wigley_iv_exact_vol(L: float, B: float, T: float) -> float:
    # Standard Wigley IV (`y = +-B/2 * (1 - (2x/L)^2) * (1 - (z/T)^2)`): V = (4/9) * L * B * T
    return (4.0 / 9.0) * L * B * T


def _build_wigley_brick(L: float, B: float, T: float, F: float) -> dict:
    return build_two_level_brick_py(
        exact_fn=lambda x, y, z: analytic_wigley_phi_body(x, y, z, L, B, T, F, 0.0),
        fine_dims=(65, 25, 25),
        fine_origin=(-0.55 * L, 0.0, -1.25 * T),
        fine_spacing=(1.10 * L / 64.0, 0.65 * B / 24.0, (1.25 * T + 1.25 * F) / 24.0),
        coarse_dims=(17, 9, 9),
        coarse_origin=(-0.80 * L, 0.0, -2.0 * T),
        coarse_spacing=(1.60 * L / 16.0, 1.20 * B / 8.0, (2.0 * T + 2.0 * F) / 8.0),
        block_size=8,
        band=0.12,
        sym_axis=1,
        sym_value=0.0,
    )


def test_t1_uniform_two_level_hull_volume_buoyancy_symmetry(lam_bin: str, work_dir: str):
    print("=== T1: `sk0_sdf_two_level_hull` + `sk6_forces_moments` (Volume, Buoyancy, Mirror Symmetry) ===")
    L, B, T, F = 3.0, 0.60, 0.1875, 0.1875
    v_exact = _wigley_iv_exact_vol(L, B, T)  # 0.150000 m^3
    bk = _build_wigley_brick(L, B, T, F)
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])

    dx = 0.05
    nx, ny, nz = 72, 24, 16
    n_cells = nx * ny * nz
    cx = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * dx
    cy = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * dx  # strictly symmetric y_j == -y_{ny-1-j}
    cz = (np.arange(nz, dtype=np.float64) - 7.5) * dx  # z = 0 sits cleanly on cell face!
    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")

    k0_dir = os.path.join(work_dir, "t1_sk0_hull")
    k6_dir = os.path.join(work_dir, "t1_sk6")
    compile_kernel(
        lam_bin, SK_CORPUS, "sk0_sdf_two_level_hull", k0_dir,
        dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False, build_metal=False,
    )
    compile_kernel(
        lam_bin, SK_CORPUS, "sk6_forces_moments", k6_dir,
        dims=f"N={n_cells}", build_sim=False, build_metal=False,
    )

    st = np.zeros((nx, ny, nz, 17), dtype=np.float32)
    # Exact calm hydrostatic waterline z = 0
    alpha = np.clip((0.0 - (Z - 0.5 * dx)) / dx, 0.0, 1.0)
    st[..., 0] = alpha.astype(np.float32)
    st[..., 2] = 0.0
    st[0, :, :, 2] = -1.25
    st[-1, :, :, 2] = -1.25
    st[:, 0, :, 2] = -1.25
    st[:, -1, :, 2] = -1.25
    st[:, :, 0, 2] = -1.25
    st[:, :, -1, 2] = -2.0
    st[..., 5] = X.astype(np.float32)
    st[..., 6] = Y.astype(np.float32)
    st[..., 7] = Z.astype(np.float32)
    st[..., 14:17] = 1.0

    # Upright check: volume + calm Archimedes buoyancy + mirror symmetry
    cfg = _make_cfg31(dx, L, B, T, F, eps_sdf=0.60 * dx, cg=(0.0, 0.0, 0.0), pitch_rad=0.0)
    ip0, op0 = os.path.join(k0_dir, "in.bin"), os.path.join(k0_dir, "out.bin")
    with open(ip0, "wb") as f:
        st.ravel().tofile(f)
        bk["pool_f32"].astype(np.float32).tofile(f)
        bk["slots"].astype(np.float32).tofile(f)
        bk["coarse_f32"].astype(np.float32).tofile(f)
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
        np.array([0.0], dtype=np.float32).tofile(f)
        cfg.tofile(f)
    res0 = subprocess.run([os.path.join(k0_dir, "bench_c"), ip0, op0, "1"], check=True, capture_output=True, text=True)
    assert parse_fault_bits(res0.stdout) == 0, res0.stdout
    out0 = np.fromfile(op0, dtype=np.float32).reshape((nx, ny, nz, 17))

    fl_dom = (st[..., 2] > -1.125).astype(np.float64)
    phi = out0[..., 3].astype(np.float64)
    chi = out0[..., 4].astype(np.float64)
    chi_smooth = _smoothstep_chi_np(phi, 0.60 * dx) * fl_dom

    # Submerged volume (z < 0, exact because z = 0 is a cell face!)
    sub = (Z < 0.0).astype(np.float64)
    v_quad = float(np.sum(chi * sub) * (dx ** 3))
    v_smooth = float(np.sum(chi_smooth * sub) * (dx ** 3))
    err_quad = (v_quad - v_exact) / v_exact
    err_smooth = (v_smooth - v_exact) / v_exact
    sym_chi_0 = float(np.max(np.abs(out0[..., 4] - out0[:, ::-1, :, 4])))
    sym_phi_0 = float(np.max(np.abs(out0[..., 3] - out0[:, ::-1, :, 3])))

    # Evaluate calm hydrostatic buoyancy via compiled `sk6_forces_moments`
    ip6, op6 = os.path.join(k6_dir, "in.bin"), os.path.join(k6_dir, "out.bin")
    with open(ip6, "wb") as f:
        out0.ravel().tofile(f)
        np.array([nx, ny, nz], dtype=np.float32).tofile(f)
        cfg.tofile(f)
    res6 = subprocess.run([os.path.join(k6_dir, "bench_c"), ip6, op6, "1"], check=True, capture_output=True, text=True)
    assert parse_fault_bits(res6.stdout) == 0, res6.stdout
    sk6_out = np.fromfile(op6, dtype=np.float32)
    fz_buoy = float(sk6_out[4])
    fz_exact = RHO_W * GRAV * v_exact
    err_buoy = (fz_buoy - fz_exact) / fz_exact

    # Pitched pose mirror symmetry check (`pitch = +3.5 deg`)
    cfg_p = _make_cfg31(dx, L, B, T, F, eps_sdf=0.60 * dx, cg=(0.0, 0.0, 0.0), pitch_rad=math.radians(3.5))
    with open(ip0, "wb") as f:
        st.ravel().tofile(f)
        bk["pool_f32"].astype(np.float32).tofile(f)
        bk["slots"].astype(np.float32).tofile(f)
        bk["coarse_f32"].astype(np.float32).tofile(f)
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
        np.array([0.0], dtype=np.float32).tofile(f)
        cfg_p.tofile(f)
    res0p = subprocess.run([os.path.join(k0_dir, "bench_c"), ip0, op0, "1"], check=True, capture_output=True, text=True)
    assert parse_fault_bits(res0p.stdout) == 0, res0p.stdout
    out0p = np.fromfile(op0, dtype=np.float32).reshape((nx, ny, nz, 17))
    sym_chi_p = float(np.max(np.abs(out0p[..., 4] - out0p[:, ::-1, :, 4])))

    print(
        f"  Wigley IV brick (dx={dx}m): V_exact={v_exact:.6f} m^3 | "
        f"V_quad={v_quad:.6f} ({err_quad*100:+.2f}%) vs V_smooth={v_smooth:.6f} ({err_smooth*100:+.2f}%)"
    )
    print(
        f"  sk6 calm buoyancy: Fz={fz_buoy:.2f} N vs exact {fz_exact:.2f} N ({err_buoy*100:+.2f}%) | "
        f"y<->-y sym: upright={sym_chi_0:.2e}, pitch3.5d={sym_chi_p:.2e}"
    )
    assert abs(err_quad) < 0.006, f"3x3x3 volume error too large: {err_quad*100:+.2f}%"
    assert abs(err_quad) < 0.5 * abs(err_smooth), f"Expected >=2x volume bias reduction over smoothstep: {err_quad} vs {err_smooth}"
    assert abs(err_buoy) < 0.01, f"Calm buoyancy error {err_buoy*100:+.2f}% >= 1%"
    assert sym_phi_0 == 0.0 and sym_chi_0 == 0.0 and sym_chi_p == 0.0, f"Symmetry broken: {sym_phi_0}, {sym_chi_0}, {sym_chi_p}"
    print("  -> PASS T1\n")


def test_t2_hybrid_craft_thin_foil_volume_and_symmetry(lam_bin: str, work_dir: str):
    print("=== T2: `sk0_sdf_two_level_craft` (Thin H105 Hydrofoil + Strut Volume & Mirror Symmetry) ===")
    L, B, T, F = 1.6, 0.32, 0.10, 0.10
    bk = _build_wigley_brick(L, B, T, F)
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])

    dx = 0.03
    nx, ny, nz = 32, 24, 20
    n_cells = nx * ny * nz
    cx = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * dx
    cy = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * dx
    cz = (np.arange(nz, dtype=np.float64) - 12.5) * dx
    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")

    # Submerged symmetric H105 foil (`c = 0.24m, t = 0.12*c = 28.8mm ~ 0.96*dx, span = 0.50m`)
    # placed well below the hull so foil volume can be isolated cleanly from the hull!
    foil_c = 0.24
    foil_t = 0.12
    foil_half_span = 0.24
    z_foil = -0.24
    main_wing = Foil3D(
        section_kwargs=dict(thickness=foil_t, camber=0.0),
        span_min=0.0, span_max=foil_half_span,
        chord_root=foil_c, chord_tip=foil_c,
        sweep_tip=0.0, dihedral_tip=0.0,
        twist_root=0.0, twist_tip=0.0,
        tip_radius=0.002, cap_min=False,
        mount_origin=(-0.12, 0.0, z_foil), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0,
        csg_op=0, smooth_k=0.0, active=True,
    )
    # Exact analytical cross-sectional area of symmetric H105/NACA-like 12% section by 2D scan
    s2x = np.linspace(-0.16, 0.16, 160)
    s2z = np.linspace(z_foil - 0.03, z_foil + 0.03, 120)
    ds2 = float((s2x[1] - s2x[0]) * (s2z[1] - s2z[0]))
    a_sec = 0.0
    ident = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    for xv in s2x:
        for zv in s2z:
            if main_wing.eval_body(ident, (float(xv), 0.0, float(zv)))[0] <= 0.0:
                a_sec += ds2
    v_foil_ref = a_sec * (2.0 * foil_half_span)

    k0_dir = os.path.join(work_dir, "t2_sk0_craft")
    compile_kernel(
        lam_bin, SK_CORPUS, "sk0_sdf_two_level_craft", k0_dir,
        dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False, build_metal=False,
    )

    st = np.zeros((nx, ny, nz, 17), dtype=np.float32)
    st[..., 0] = (Z < 0.0).astype(np.float32)
    st[..., 2] = 0.0
    st[0, :, :, 2] = -1.25
    st[-1, :, :, 2] = -1.25
    st[:, 0, :, 2] = -1.25
    st[:, -1, :, 2] = -1.25
    st[:, :, 0, 2] = -1.25
    st[:, :, -1, 2] = -2.0
    st[..., 5] = X.astype(np.float32)
    st[..., 6] = Y.astype(np.float32)
    st[..., 7] = Z.astype(np.float32)
    st[..., 14:17] = 1.0

    cfg = _make_cfg31(dx, L, B, T, F, eps_sdf=0.60 * dx, cg=(0.0, 0.0, 0.0), pitch_rad=math.radians(2.0))
    foils_packed = np.concatenate([
        np.array(pack_foil3d_f32(main_wing), dtype=np.float32),
        np.array(pack_foil3d_f32(INACTIVE_FOIL), dtype=np.float32),
        np.array(pack_foil3d_f32(INACTIVE_FOIL), dtype=np.float32),
        np.array(pack_foil3d_f32(INACTIVE_FOIL), dtype=np.float32),
    ])
    ip0, op0 = os.path.join(k0_dir, "in.bin"), os.path.join(k0_dir, "out.bin")
    with open(ip0, "wb") as f:
        st.ravel().tofile(f)
        bk["pool_f32"].astype(np.float32).tofile(f)
        bk["slots"].astype(np.float32).tofile(f)
        bk["coarse_f32"].astype(np.float32).tofile(f)
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
        foils_packed.tofile(f)
        np.array([0.0], dtype=np.float32).tofile(f)
        cfg.tofile(f)
    res0 = subprocess.run([os.path.join(k0_dir, "bench_c"), ip0, op0, "1"], check=True, capture_output=True, text=True)
    assert parse_fault_bits(res0.stdout) == 0, res0.stdout
    out0 = np.fromfile(op0, dtype=np.float32).reshape((nx, ny, nz, 17))

    fl_dom = (st[..., 2] > -1.125).astype(np.float64)
    phi = out0[..., 3].astype(np.float64)
    chi = out0[..., 4].astype(np.float64)
    chi_smooth = _smoothstep_chi_np(phi, 0.60 * dx) * fl_dom

    # Isolate the submerged foil region (z < -0.15 m, well below hull keel at -0.10 m)
    foil_mask = (Z < -0.16).astype(np.float64) * fl_dom
    v_foil_quad = float(np.sum(chi * foil_mask) * (dx ** 3))
    v_foil_smooth = float(np.sum(chi_smooth * foil_mask) * (dx ** 3))
    err_q = (v_foil_quad - v_foil_ref) / v_foil_ref
    err_s = (v_foil_smooth - v_foil_ref) / v_foil_ref
    sym_chi = float(np.max(np.abs(out0[..., 4] - out0[:, ::-1, :, 4])))
    sym_phi = float(np.max(np.abs(out0[..., 3] - out0[:, ::-1, :, 3])))

    print(
        f"  Thin H105 foil (t={foil_t*foil_c*1e3:.1f}mm ~ {foil_t*foil_c/dx:.2f}*dx): "
        f"V_ref={v_foil_ref*1e6:.1f} cm^3 | V_quad={v_foil_quad*1e6:.1f} ({err_q*100:+.2f}%) "
        f"vs V_smooth={v_foil_smooth*1e6:.1f} ({err_s*100:+.2f}%) | y<->-y sym={sym_chi:.2e}"
    )
    assert abs(err_q) < 0.04, f"Thin foil 3x3x3 volume error {err_q*100:+.2f}% >= 4%"
    assert abs(err_q) < abs(err_s), f"Expected 3x3x3 to beat smoothstep on thin foil: {err_q} vs {err_s}"
    assert sym_phi == 0.0 and sym_chi == 0.0, f"Craft y<->-y symmetry broken: phi={sym_phi}, chi={sym_chi}"

    # T2b: Multi-slot CSG (smoothUnion strut + subtract notch) at general 3D SE(3) pose
    # compared directly against an unpruned brute-force 27-point Python evaluator!
    q_strut = (math.cos(-0.25 * math.pi), math.sin(-0.25 * math.pi), 0.0, 0.0)
    t_strut = Foil3D(
        section_kwargs=dict(thickness=0.12, camber=0.0, teThickness=0.004),
        span_min=0.0, span_max=0.18,
        chord_root=0.10, chord_tip=0.08,
        tip_radius=0.002, cap_min=True,
        mount_origin=(-0.02, 0.0, -0.06), mount_quat=q_strut,
        sym_axis=-1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.018, active=True,
    )
    cutout = Foil3D(
        section_kwargs=dict(thickness=0.18, camber=0.0),
        span_min=0.0, span_max=0.10,
        chord_root=0.10, chord_tip=0.10,
        tip_radius=0.002, cap_min=False,
        mount_origin=(0.02, 0.0, -0.24), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0,
        csg_op=2, smooth_k=0.0, active=True,
    )
    foils_csg = [main_wing, t_strut, cutout, INACTIVE_FOIL]
    qw3, qx3, qy3, qz3 = euler_zyx_to_quat(math.radians(7.0), math.radians(-5.0), math.radians(11.0))
    cfg_se3 = _make_cfg31(dx, L, B, T, F, eps_sdf=0.60 * dx, cg=(0.01, -0.005, 0.008), pitch_rad=0.0)
    cfg_se3[21:25] = np.array([qw3, qx3, qy3, qz3], dtype=np.float32)
    foils_csg_packed = np.concatenate([np.array(pack_foil3d_f32(f), dtype=np.float32) for f in foils_csg])
    with open(ip0, "wb") as f:
        st.ravel().tofile(f)
        bk["pool_f32"].astype(np.float32).tofile(f)
        bk["slots"].astype(np.float32).tofile(f)
        bk["coarse_f32"].astype(np.float32).tofile(f)
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
        foils_csg_packed.tofile(f)
        np.array([0.0], dtype=np.float32).tofile(f)
        cfg_se3.tofile(f)
    res_se3 = subprocess.run([os.path.join(k0_dir, "bench_c"), ip0, op0, "1"], check=True, capture_output=True, text=True)
    assert parse_fault_bits(res_se3.stdout) == 0, res_se3.stdout
    out_se3 = np.fromfile(op0, dtype=np.float32).reshape((nx, ny, nz, 17))

    b32 = dict(bk)
    b32["pool_f64"] = bk["pool_f32"].astype(np.float64)
    b32["coarse_f64"] = bk["coarse_f32"].astype(np.float64)
    b32["fine_origin"] = tuple(float(np.float32(x)) for x in bk["fine_origin"])
    b32["fine_spacing"] = tuple(float(np.float32(x)) for x in bk["fine_spacing"])
    b32["coarse_origin"] = tuple(float(np.float32(x)) for x in bk["coarse_origin"])
    b32["coarse_spacing"] = tuple(float(np.float32(x)) for x in bk["coarse_spacing"])
    b32["sym_value"] = float(np.float32(bk["sym_value"]))
    cg32 = tuple(float(x) for x in cfg_se3[18:21])
    q32 = tuple(float(x) for x in cfg_se3[21:25])

    # Check 64 strided near-interface cells against unpruned brute-force 27-pt evaluation
    phi_se3 = out_se3[..., 3]
    chi_se3 = out_se3[..., 4]
    cand = np.argwhere((st[..., 2] > -1.125) & (np.abs(phi_se3) < 1.2 * dx))
    step = max(1, len(cand) // 64)
    max_dchi = 0.0
    n_chk = 0
    for ix, iy, iz in cand[::step]:
        p0 = (float(out_se3[ix, iy, iz, 5]), float(out_se3[ix, iy, iz, 6]), float(out_se3[ix, iy, iz, 7]))
        c_sum = 0.0
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                for sz in (-1, 0, 1):
                    pt = (p0[0] + sx * (dx / 3.0), p0[1] + sy * (dx / 3.0), p0[2] + sz * (dx / 3.0))
                    ph, _ = eval_two_level_craft_py(b32, cg32, (0.0, 0.0, 0.0), q32, 0.0, foils_csg, pt, use_obb_skip=True)
                    c_sum += min(max(0.5 - ph * (3.0 / dx), 0.0), 1.0)
        chi_ref = c_sum / 27.0
        max_dchi = max(max_dchi, abs(float(chi_se3[ix, iy, iz]) - chi_ref))
        n_chk += 1
    print(f"  T2b multi-slot CSG (smoothUnion + subtract, 3D SE(3) pose, {n_chk} band cells): max|dchi| vs unpruned 27-pt = {max_dchi:.2e}")
    assert n_chk >= 30 and max_dchi < 1.0e-5, f"T2b CSG pruning parity failed: n_chk={n_chk}, max_dchi={max_dchi}"
    print("  -> PASS T2\n")


def test_t3_stretched_two_level_hull_volume_and_symmetry(lam_bin: str, work_dir: str):
    print("=== T3: `sk0_sdf_stretched_two_level_hull` (2.4:1 Stretched Volume & Mirror Symmetry) ===")
    L, B, T, F = 3.0, 0.60, 0.1875, 0.1875
    v_exact = _wigley_iv_exact_vol(L, B, T)
    bk = _build_wigley_brick(L, B, T, F)
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])

    cx, wx, _ = make_stretched_axis(64, -1.6, 1.6, 0.06, lo_target=-2.1, hi_target=2.1, max_ratio=1.18)
    # Build strictly symmetric y-axis (`cy[j] == -cy[ny-1-j]`, `wy[j] == wy[ny-1-j]`)
    ey_pos = np.array([0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.37, 0.43, 0.51, 0.61, 0.74, 0.90])
    wy_pos = np.diff(ey_pos)
    cy_pos = 0.5 * (ey_pos[:-1] + ey_pos[1:])
    cy = np.concatenate([-cy_pos[::-1], cy_pos])
    wy = np.concatenate([wy_pos[::-1], wy_pos])
    # Snap z = 0 on cell face cleanly (symmetric around z = 0, dz_fine = 0.025m -> 2.4:1 stretch vs dx)
    ez_pos = np.array([0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.23, 0.27, 0.32, 0.38, 0.46])
    wz_pos = np.diff(ez_pos)
    cz_pos = 0.5 * (ez_pos[:-1] + ez_pos[1:])
    cz = np.concatenate([-cz_pos[::-1], cz_pos])
    wz = np.concatenate([wz_pos[::-1], wz_pos])
    nx, ny, nz = len(cx), len(cy), len(cz)
    n_cells = nx * ny * nz
    pos, dxyz = make_stretched_grid_3d(cx, wx, cy, wy, cz, wz)
    dvol = dxyz[..., 0].astype(np.float64) * dxyz[..., 1].astype(np.float64) * dxyz[..., 2].astype(np.float64)
    dx_ref = float(np.min(wz))

    k0_dir = os.path.join(work_dir, "t3_sk0_stretched")
    compile_kernel(
        lam_bin, SK_CORPUS, "sk0_sdf_stretched_two_level_hull", k0_dir,
        dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False, build_metal=False,
    )

    st = np.zeros((nx, ny, nz, 20), dtype=np.float32)
    st[..., 0] = (pos[..., 2] < 0.0).astype(np.float32)
    st[..., 2] = 0.0
    st[0, :, :, 2] = -1.25
    st[-1, :, :, 2] = -1.25
    st[:, 0, :, 2] = -1.25
    st[:, -1, :, 2] = -1.25
    st[:, :, 0, 2] = -1.25
    st[:, :, -1, 2] = -2.0
    st[..., 3] = 1.0
    st[..., 5:8] = pos
    st[..., 14:17] = 1.0
    st[..., 17:20] = dxyz

    cfg = _make_cfg31(dx_ref, L, B, T, F, eps_sdf=0.60 * dx_ref, cg=(0.0, 0.0, 0.0), pitch_rad=0.0)
    ip0, op0 = os.path.join(k0_dir, "in.bin"), os.path.join(k0_dir, "out.bin")
    with open(ip0, "wb") as f:
        st.ravel().tofile(f)
        bk["pool_f32"].astype(np.float32).tofile(f)
        bk["slots"].astype(np.float32).tofile(f)
        bk["coarse_f32"].astype(np.float32).tofile(f)
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32).tofile(f)
        np.array([0.0], dtype=np.float32).tofile(f)
        cfg.tofile(f)
    res0 = subprocess.run([os.path.join(k0_dir, "bench_c"), ip0, op0, "1"], check=True, capture_output=True, text=True)
    assert parse_fault_bits(res0.stdout) == 0, res0.stdout
    out0 = np.fromfile(op0, dtype=np.float32).reshape((nx, ny, nz, 20))

    fl_dom = (st[..., 2] > -1.125).astype(np.float64)
    phi = out0[..., 3].astype(np.float64)
    chi = out0[..., 4].astype(np.float64)
    d_min = np.min(dxyz, axis=-1).astype(np.float64)
    chi_smooth = _smoothstep_chi_np(phi, 0.60 * d_min) * fl_dom

    sub = (pos[..., 2] < 0.0).astype(np.float64)
    v_quad = float(np.sum(chi * sub * dvol))
    v_smooth = float(np.sum(chi_smooth * sub * dvol))
    err_quad = (v_quad - v_exact) / v_exact
    err_smooth = (v_smooth - v_exact) / v_exact
    sym_chi = float(np.max(np.abs(out0[..., 4] - out0[:, ::-1, :, 4])))
    sym_phi = float(np.max(np.abs(out0[..., 3] - out0[:, ::-1, :, 3])))
    sym_open_x = float(np.max(np.abs(out0[..., 14] - out0[:, ::-1, :, 14])))
    # Face j+1/2 mirrors to face (ny-2-j)+1/2 under y -> -y (j = 0..ny-2)
    sym_open_y = float(np.max(np.abs(out0[:, :-1, :, 15] - out0[:, -2::-1, :, 15])))
    sym_open_z = float(np.max(np.abs(out0[..., 16] - out0[:, ::-1, :, 16])))

    print(
        f"  Stretched Wigley IV ({nx}x{ny}x{nz}, dx/dz={0.06/0.025:.1f}:1): V_exact={v_exact:.6f} m^3 | "
        f"V_quad={v_quad:.6f} ({err_quad*100:+.2f}%) vs V_smooth={v_smooth:.6f} ({err_smooth*100:+.2f}%) | "
        f"y<->-y sym chi={sym_chi:.2e} open=({sym_open_x:.2e},{sym_open_y:.2e},{sym_open_z:.2e})"
    )
    assert abs(err_quad) < 0.006, f"Stretched 3x3x3 volume error {err_quad*100:+.2f}% >= 0.6%"
    assert sym_phi == 0.0 and sym_chi == 0.0, f"Stretched y<->-y symmetry broken: phi={sym_phi}, chi={sym_chi}"
    # F32 5x5 sub-face accumulation gives ~3e-6 ULP rounding on symmetric stretched y-faces (vs 1.000 with thin-sheet seal)
    assert max(sym_open_x, sym_open_y, sym_open_z) < 1e-5, (
        f"Stretched y<->-y face-aperture symmetry broken: open=({sym_open_x},{sym_open_y},{sym_open_z})"
    )
    print("  -> PASS T3\n")


def main() -> int:
    lam_bin = find_lam_bin(ROOT)
    print(f"Using lam CLI: {lam_bin}\n")
    with tempfile.TemporaryDirectory(prefix="lam_test_cad_chi_") as work_dir:
        test_t1_uniform_two_level_hull_volume_buoyancy_symmetry(lam_bin, work_dir)
        test_t2_hybrid_craft_thin_foil_volume_and_symmetry(lam_bin, work_dir)
        test_t3_stretched_two_level_hull_volume_and_symmetry(lam_bin, work_dir)
    print("ALL CAD-BRICK 3x3x3 CHI QUADRATURE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
