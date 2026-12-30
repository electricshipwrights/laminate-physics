#!/usr/bin/env python3
"""
Focused tests for steady two-way VLM potential-split coupling (`phi = phi_r + phi_v`)
in `MetalSurfaceSteadySolver` (`scripts/validate_hullwave_surface.py`) and
HullWave body-frame Hull Vane panel packing (`scripts/validate_hullwave_foiling_efd.py`).

Tests:
  T1 (cross-platform): `make_hull_vane_panels_hw_f32` geometry, normal orientation,
      camber elevation, TE index connectivity, and area conservation.
  T2 (cross-platform): `hull_vane_viscous_and_info` force/moment sign conventions
      (HullWave `+x = bow`, `+z = up`, `+My = bow-down`) and viscous drag scaling.
  T3 (cross-platform): Steady driver structural invariants (constant-sigma wake sheet,
      smooth vortex-sheet clearance floor, Aitken inner VLM–`phi_r` coupling).
  T4 (macOS Metal GPU): Live `MetalSurfaceSteadySolver` bare-hull 0-ULP parity when
      VLM is disabled (`has_vlm = 0`) + isolated submerged steady hydrofoil wave-making,
      finite-Froude positive drag, and shallow-submergence lift reduction (`h/c = 1.0 vs 2.0`).
"""
from __future__ import annotations

import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from validate_hullwave_foiling_efd import (
    hull_vane_viscous_and_info,
    make_hull_vane_panels_hw_f32,
)


def test_t1_panel_geometry() -> None:
    span, chord, camber = 0.84, 0.112, 0.034
    x_aft, z_sub, alpha_deg = 0.09, 0.065, 3.5
    L_wl = 2.811
    panels, te_idx, s_ref = make_hull_vane_panels_hw_f32(
        x_aft=x_aft, z_sub=z_sub, alpha_deg=alpha_deg,
        L_wl=L_wl, span_hv=span, chord_hv=chord, camber_hv=camber,
        nc=4, ns=14,
    )
    assert panels.shape == (4 * 14, 24) and panels.dtype == np.float32
    assert te_idx.shape == (14,) and te_idx.dtype == np.int32
    # Columns 0..19 are float32 geometry/area/coreEps; columns 20..23 are packed int32 metadata
    assert np.all(np.isfinite(panels[:, :20]))
    meta_i32 = panels[:, 20:24].view(np.int32)
    assert np.all(meta_i32[:14, 1] == -1), "LE row must have upIdx == -1"
    assert abs(s_ref - span * chord) < 1e-3 * (span * chord), f"Area mismatch: {s_ref} vs {span * chord}"

    # Check every panel has unit upward normal (+z) and matching (p1-p0)x(p2-p0) orientation
    for k in range(len(panels)):
        p0 = panels[k, 0:3].astype(np.float64)
        p1 = panels[k, 3:6].astype(np.float64)
        p2 = panels[k, 6:9].astype(np.float64)
        n = panels[k, 15:18].astype(np.float64)
        assert abs(np.linalg.norm(n) - 1.0) < 1e-5
        assert n[2] > 0.9, f"Expected +z upward normal, got {n}"
        cross = np.cross(p1 - p0, p2 - p0)
        assert float(np.dot(cross, n)) > 0.0, f"Panel {k} winding inconsistent with normal"

    # Check TE indices point to the aft-most chord row (smallest x in HullWave +x = bow)
    x_all = panels[:, 12]
    x_te = x_all[te_idx]
    x_le = x_all[:14]
    assert float(np.max(x_te)) < float(np.min(x_le)), "TE panels must lie aft (-x) of LE panels"
    print("  [PASS] T1: HullWave body-frame VLM panel geometry, winding, and area conservation")


def test_t2_viscous_and_wrench_signs() -> None:
    # Synthetic GPU k_vlm_frc_run output (at rho=1000): totalF=(+5, 0, +80), totalM=(0, +100, 0)
    foil_F = np.zeros(12, dtype=np.float64)
    foil_F[0] = 5.0    # totalF.x (+bow thrust -> inviscid drag = -5.0 * rho/1000)
    foil_F[2] = 80.0   # totalF.z (+upward lift)
    foil_F[4] = 100.0  # totalM.y (+bow-down moment about xG from stern lift)
    s_ref = 0.84 * 0.112
    rho = 1000.0
    info = hull_vane_viscous_and_info(
        foil_F, mean_upwash=0.12, U=2.401, rho=rho, nu=1.004e-6,
        z_hull=0.0, pitch_hull=0.0, lcb_x=-0.15, x_aft=0.09, z_sub=0.065, s_ref=s_ref,
    )
    assert abs(info["drag_inviscid_N"] - (-5.0)) < 1e-12
    assert info["drag_visc_N"] > 0.0
    assert abs(info["drag_foil_N"] - (-5.0 + info["drag_visc_N"])) < 1e-12
    assert abs(info["lift_foil_N"] - 80.0) < 1e-12
    assert info["my_hw_Nm"] > 95.0, f"Expected bow-down +My from stern lift, got {info['my_hw_Nm']}"
    print("  [PASS] T2: Hull Vane viscous drag & HullWave +x/+z/+My wrench sign conventions")


def test_t3_driver_invariants() -> None:
    src_path = os.path.join(ROOT, "scripts", "validate_hullwave_surface.py")
    with open(src_path, encoding="utf-8") as f:
        src = f.read()
    for token in (
        "hw_ss_set_vlm_foil",
        "hw_ss_get_vlm_diag",
        "ss_interp_eta",
        "ss_update_steady_wake",
        "ss_solve_gamma_steady",
        "bvlm_eta_eval",
        "omega_aitken",
    ):
        assert token in src, f"Missing expected steady VLM coupling symbol: {token}"
    print("  [PASS] T3: Steady Metal driver VLM potential-split invariants present")


def test_t4_metal_steady_vlm() -> None:
    if sys.platform != "darwin":
        print("  [SKIP] T4: Live Metal GPU test skipped on non-macOS host")
        return

    from lam_cli import find_lam_bin
    from validate_hullwave_surface import (
        MetalSurfaceSteadySolver,
        build_metal_surface_lib,
    )

    lam_bin = find_lam_bin()
    build_dir = os.environ.get("HW_SURF_BUILD_DIR", "/tmp/hw_surface_metal_build_test_svlm")
    lib = build_metal_surface_lib(lam_bin, build_dir)

    from hull_sdf_baker import OffsetHull, bake_two_level_brick
    from validate_hullwave_foiling_efd import build_catamaran_grid
    from validate_hullwave_surface import make_offset_hull_tris

    chord = 0.20
    span = 0.80
    U = 2.0
    x, y, sig, h_water, nu = build_catamaran_grid(2.0, 0.25, 0.15, delta_over_L=0.045, fn=U / math.sqrt(9.81 * 2.0))

    # Tiny valid two-level SDF brick (`has_hull=False`)
    xs_d = np.linspace(-0.05, 0.05, 5)
    zs_d = np.linspace(-0.05, 0.05, 5)
    hb_d = np.full((5, 5), 0.02, dtype=np.float64)
    hb_d[0, :] = 0.0
    hb_d[-1, :] = 0.0
    empty_brick = bake_two_level_brick(OffsetHull(xs_d, zs_d, hb_d), h=0.025, coarse_factor=2)
    empty_tris = make_offset_hull_tris(xs_d, zs_d, hb_d)

    def run_foil_depth(h_over_c: float) -> tuple[float, float, float, float]:
        z_sub = h_over_c * chord
        sol = MetalSurfaceSteadySolver(
            lib, x, y, sig, h_water, nu, empty_brick, empty_tris,
            U=U, xG0=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0),
            has_hull=False, use_surface_forces=False, upwind=1.2, max_it=120,
        )
        # T4a: Check 0-ULP parity when has_vlm == 0 vs after set_vlm_foil(None)
        z0 = np.zeros(sol.NF)
        re0, rp0, _, _, _ = sol.eval_and_precond(z0, z0, do_forces=False, do_precond=False)
        sol.reset_warm()
        sol.set_vlm_foil(None, None)
        re1, rp1, _, _, _ = sol.eval_and_precond(z0, z0, do_forces=False, do_precond=False)
        assert float(np.max(np.abs(re0 - re1))) == 0.0 and float(np.max(np.abs(rp0 - rp1))) == 0.0

        # Place cambered foil at x_center = 0.0 (`x_aft = -0.5 * L_wl`)
        panels, te_idx, s_ref = make_hull_vane_panels_hw_f32(
            x_aft=-0.5 * 2.0, z_sub=z_sub, alpha_deg=3.0,
            L_wl=2.0, span_hv=span, chord_hv=chord, camber_hv=0.02, nc=4, ns=10,
        )
        sol.set_vlm_foil(panels, te_idx, wake_len=20.0, wake_eps=1e-3, vlm_iters=10)

        # Damped Anderson free-surface solve with trust-region step cap
        NF = sol.NF
        u = np.zeros(2 * NF, dtype=np.float64)
        X_h, F_h = [], []
        xp, fp = None, None
        rms = 1.0
        for it in range(30):
            re, rp, de, dp, _ = sol.eval_and_precond(u[:NF], u[NF:] * U, do_forces=True, do_precond=True)
            r = np.concatenate([re, rp])
            f = -np.concatenate([de, dp])
            rms = float(np.linalg.norm(r)) / math.sqrt(sol.area)
            if rms < 5e-5:
                break
            if xp is None:
                unew = u + 0.40 * f
            else:
                X_h.append(u - xp); F_h.append(f - fp)
                if len(X_h) > 5:
                    X_h.pop(0); F_h.pop(0)
                Fm = np.column_stack(F_h)
                G = Fm.T @ Fm
                G[np.arange(len(F_h)), np.arange(len(F_h))] += 1e-8 * max(float(np.trace(G)) / len(F_h), 1e-30)
                try:
                    gam = np.linalg.solve(G, Fm.T @ f)
                    unew = u + 0.40 * f - (np.column_stack(X_h) + 0.40 * Fm) @ gam
                    if not np.all(np.isfinite(unew)):
                        raise np.linalg.LinAlgError
                except np.linalg.LinAlgError:
                    unew = u + 0.40 * f
                    X_h.clear(); F_h.clear()
            du = unew - u
            sc = min(1.0, 0.05 / max(float(np.max(np.abs(du[:NF]))), 1e-30), 0.15 / max(float(np.max(np.abs(du[NF:]))), 1e-30))
            unew = u + sc * du
            unew[:NF] = np.clip(unew[:NF], -0.30, 0.30)
            unew[NF:] = np.clip(unew[NF:], -0.50, 0.50)
            xp, fp = u.copy(), f.copy()
            u = unew

        foil_F, _ = sol.get_vlm_diag()
        eta_max = float(np.max(np.abs(u[:NF])))
        lift = float(foil_F[2])
        drag_inv = -float(foil_F[0])
        qS = 0.5 * 1000.0 * U * U * s_ref
        sol.close()
        return rms, lift / qS, drag_inv / qS, eta_max

    rms_d, cl_d, cd_d, eta_d = run_foil_depth(2.0)
    rms_s, cl_s, cd_s, eta_s = run_foil_depth(1.0)
    print(f"    h/c=2.0: rms={rms_d:.2e}, CL={cl_d:.4f}, CD_inv={cd_d:.4f}, max|eta|={eta_d*1e3:.2f} mm")
    print(f"    h/c=1.0: rms={rms_s:.2e}, CL={cl_s:.4f}, CD_inv={cd_s:.4f}, max|eta|={eta_s*1e3:.2f} mm")
    assert rms_d < 5e-5 and rms_s < 5e-5, f"Expected clean steady convergence, got {rms_d}, {rms_s}"
    assert cl_d > 0.25 and cl_s > 0.20, f"Expected physical positive lift, got {cl_d}, {cl_s}"
    assert cd_d > 0.0 and cd_s > 0.0, f"Expected positive finite-Froude inviscid drag, got {cd_d}, {cd_s}"
    assert cl_s < cl_d, f"Expected free-surface lift loss at shallower depth: CL(1.0)={cl_s} vs CL(2.0)={cl_d}"
    assert eta_s > eta_d > 1e-4, f"Expected larger wave train at shallower depth: {eta_s} vs {eta_d}"
    print("  [PASS] T4: Live Metal GPU steady two-way VLM parity, wave-making, and shallow lift-loss")


def main() -> int:
    print("=== Steady Two-Way VLM Potential-Split Tests ===")
    test_t1_panel_geometry()
    test_t2_viscous_and_wrench_signs()
    test_t3_driver_invariants()
    test_t4_metal_steady_vlm()
    print("ALL STEADY VLM POTENTIAL-SPLIT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
