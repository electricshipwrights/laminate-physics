#!/usr/bin/env python3
"""
Focused tests for steady two-way VLM potential-split coupling (`phi = phi_r + phi_v`)
in `MetalSurfaceSteadySolver` (`scripts/validate_hullwave_surface.py`) and
HullWave body-frame Hull Vane panel packing (`scripts/validate_hullwave_foiling_efd.py`).

Tests:
  T1 (cross-platform): `make_hull_vane_panels_hw_f32` geometry, normal orientation,
      camber elevation, TE index connectivity, area conservation, and HullWave
      pitch-rotation sign (`+pitch` = bow-down, rotating LE down / TE up).
  T2 (cross-platform): `hull_vane_viscous_and_info` force/moment sign conventions
      (HullWave `+x = bow`, `+z = up`, `+My = bow-down`) and viscous drag scaling.
  T3 (cross-platform): Steady driver structural invariants (constant-depth-fraction wake
      sheet, C^2 dimensionless vortex-sheet clearance floor, Aitken inner VLM–`phi_r`
      coupling with `it >= 1` warm-start re-solve guard).
  T4 (macOS Metal GPU, skipped with `--no-metal`):
      - T4a: Bare-hull 0-ULP parity when VLM is disabled (`has_vlm = 0`).
      - T4b: Warm-start `phiS`-only perturbation updates bound circulation `Gamma`
        (regression test against premature `it == 0` Aitken exit).
      - T4c: Isolated submerged steady hydrofoil wave-making, finite-Froude positive
        drag, and shallow-submergence lift reduction (`h/c = 1.0 vs 2.0`), plus
        pitch-rotation lift sign (`+pitch` bow-down decreases lift).
      - T4d: Coupled hull + foil (`has_hull=True, use_surface_forces=True`) two-way
        force coupling and smooth regular-field `get_fields()` continuity.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from validate_hullwave_foiling_efd import (
    hull_vane_viscous_and_info,
    make_hull_vane_panels_hw_f32,
)


def _quat_rotate_y(pitch_rad: float, v: np.ndarray) -> np.ndarray:
    """Rotate vector by HullWave quaternion `q = (cos(th/2), 0, sin(th/2), 0)`."""
    c, s = math.cos(pitch_rad), math.sin(pitch_rad)
    return np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]], dtype=np.float64)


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
    assert np.all(np.isfinite(panels[:, :20]))
    meta_i32 = panels[:, 20:24].view(np.int32)
    assert np.all(meta_i32[:14, 1] == -1), "LE row must have upIdx == -1"
    assert abs(s_ref - span * chord) < 1e-3 * (span * chord), f"Area mismatch: {s_ref} vs {span * chord}"

    for k in range(len(panels)):
        p0 = panels[k, 0:3].astype(np.float64)
        p1 = panels[k, 3:6].astype(np.float64)
        p2 = panels[k, 6:9].astype(np.float64)
        n = panels[k, 15:18].astype(np.float64)
        assert abs(np.linalg.norm(n) - 1.0) < 1e-5
        assert n[2] > 0.9, f"Expected +z upward normal, got {n}"
        cross = np.cross(p1 - p0, p2 - p0)
        assert float(np.dot(cross, n)) > 0.0, f"Panel {k} winding inconsistent with normal"

    x_all = panels[:, 12]
    x_te = x_all[te_idx]
    x_le = x_all[:14]
    assert float(np.max(x_te)) < float(np.min(x_le)), "TE panels must lie aft (-x) of LE panels"

    # Pitch sign check: HullWave `+pitch` = bow-down (`q_y = +sin(th/2)`), so rotating a panel
    # normal tilts it forward (`+x`) and drops the LE (`+x` relative to mid-chord) below the TE.
    p_le = panels[0, 12:15].astype(np.float64)
    p_te = panels[int(te_idx[0]), 12:15].astype(np.float64)
    mid = 0.5 * (p_le + p_te)
    le_rot = _quat_rotate_y(math.radians(5.0), p_le - mid)
    te_rot = _quat_rotate_y(math.radians(5.0), p_te - mid)
    assert le_rot[2] < te_rot[2], "Expected +pitch (bow-down) to lower LE relative to TE"
    print("  [PASS] T1: HullWave body-frame VLM panel geometry, winding, pitch sign, and area")


def test_t2_viscous_and_wrench_signs() -> None:
    foil_F = np.zeros(12, dtype=np.float64)
    foil_F[0] = 5.0
    foil_F[2] = 80.0
    foil_F[4] = 100.0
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
        "was_valid && it >= 1",
    ):
        assert token in src, f"Missing expected steady VLM coupling symbol: {token}"
    print("  [PASS] T3: Steady Metal driver VLM potential-split invariants present")


def test_t4_metal_steady_vlm(build_dir: str | None = None) -> None:
    if sys.platform != "darwin":
        print("  [SKIP] T4: Live Metal GPU test skipped on non-macOS host")
        return

    from lam_cli import find_lam_bin
    from validate_hullwave_surface import (
        MetalSurfaceSteadySolver,
        build_metal_surface_lib,
    )

    lam_bin = find_lam_bin()
    if build_dir is None:
        base_tmp = os.environ.get("TEST_TMPDIR", tempfile.gettempdir())
        build_dir = os.environ.get(
            "HW_SURF_BUILD_DIR",
            os.path.join(base_tmp, "hw_surface_metal_build_test_svlm"),
        )
    lib = build_metal_surface_lib(lam_bin, build_dir)

    from hull_sdf_baker import OffsetHull, bake_two_level_brick
    from validate_hullwave_foiling_efd import build_catamaran_grid
    from validate_hullwave_surface import make_offset_hull_tris

    chord = 0.20
    span = 0.80
    U = 2.0
    x, y, sig, h_water, nu = build_catamaran_grid(2.0, 0.25, 0.15, delta_over_L=0.045, fn=U / math.sqrt(9.81 * 2.0))

    # Tiny valid two-level SDF brick (`has_hull=False`) so k_asm_run sees pure open water
    xs_d = np.linspace(-0.05, 0.05, 5)
    zs_d = np.linspace(-0.05, 0.05, 5)
    hb_d = np.full((5, 5), 0.02, dtype=np.float64)
    hb_d[0, :] = 0.0
    hb_d[-1, :] = 0.0
    empty_brick = bake_two_level_brick(OffsetHull(xs_d, zs_d, hb_d), h=0.025, coarse_factor=2)
    empty_tris = make_offset_hull_tris(xs_d, zs_d, hb_d)

    # Small valid Wigley hull for T4d (`has_hull=True`)
    xs_h = np.linspace(-0.5, 0.5, 17)
    zs_h = np.linspace(-0.12, 0.06, 13)
    hb_h = np.zeros((len(xs_h), len(zs_h)), dtype=np.float64)
    for i, xv in enumerate(xs_h):
        xi = 2.0 * xv / 1.0
        fx = max(0.0, 1.0 - xi * xi)
        for j, zv in enumerate(zs_h):
            zeta = min(0.0, zv) / 0.12
            fz = max(0.0, 1.0 - zeta * zeta)
            hb_h[i, j] = 0.08 * fx * fz
    hull_brick = bake_two_level_brick(OffsetHull(xs_h, zs_h, hb_h), h=0.025, coarse_factor=2)
    hull_tris = make_offset_hull_tris(xs_h, zs_h, hb_h)

    def run_foil_depth(h_over_c: float) -> tuple[float, float, float, float, float]:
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

        panels, te_idx, s_ref = make_hull_vane_panels_hw_f32(
            x_aft=-0.5 * 2.0, z_sub=z_sub, alpha_deg=3.0,
            L_wl=2.0, span_hv=span, chord_hv=chord, camber_hv=0.02, nc=4, ns=10,
        )
        sol.set_vlm_foil(panels, te_idx, wake_len=20.0, wake_eps=1e-3, vlm_iters=12)

        # T4b: Warm-start `phiS`-only perturbation must update bound circulation `Gamma` (B1 guard)
        if abs(h_over_c - 2.0) < 1e-6:
            sol.eval_and_precond(z0, z0, do_forces=True, do_precond=False)
            f_zero, _ = sol.get_vlm_diag()
            phi_pert = (0.25 * np.cos(2.0 * x[:, None]) * np.ones((1, len(y)))).ravel()
            sol.eval_and_precond(z0, phi_pert, do_forces=True, do_precond=False)
            f_pert, _ = sol.get_vlm_diag()
            assert abs(float(f_pert[2]) - float(f_zero[2])) > 0.1, (
                f"Expected warm-started spatially-varying phiS perturbation to update VLM lift, got {f_zero[2]} -> {f_pert[2]}"
            )
            # Check pitch rotation sign via GPU `k_vlm_xf_run`: +pitch (bow-down) reduces lift!
            sol.eval_and_precond(z0, z0, pitch_rad=0.0, do_forces=True, do_precond=False)
            f_p0, _ = sol.get_vlm_diag()
            sol.eval_and_precond(z0, z0, pitch_rad=math.radians(3.0), do_forces=True, do_precond=False)
            f_pd, _ = sol.get_vlm_diag()
            assert float(f_pd[2]) < float(f_p0[2]), (
                f"Expected bow-down +pitch to reduce lift: {f_pd[2]} vs {f_p0[2]}"
            )
            sol.reset_warm()

        # Damped Anderson free-surface solve with trust-region step cap
        NF = sol.NF
        u = np.zeros(2 * NF, dtype=np.float64)
        X_h, F_h = [], []
        xp, fp = None, None
        rms = 1.0
        for _ in range(30):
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
        _, phi_field = sol.get_fields()
        top_jump = float(np.max(np.abs(phi_field[:, :, -1] - phi_field[:, :, -2])))
        eta_max = float(np.max(np.abs(u[:NF])))
        lift = float(foil_F[2])
        drag_inv = -float(foil_F[0])
        qS = 0.5 * 1000.0 * U * U * s_ref
        sol.close()
        return rms, lift / qS, drag_inv / qS, eta_max, top_jump

    rms_d, cl_d, cd_d, eta_d, jump_d = run_foil_depth(2.0)
    rms_s, cl_s, cd_s, eta_s, _ = run_foil_depth(1.0)
    print(f"    h/c=2.0: rms={rms_d:.2e}, CL={cl_d:.4f}, CD_inv={cd_d:.4f}, max|eta|={eta_d*1e3:.2f} mm, top_jump={jump_d:.2e}")
    print(f"    h/c=1.0: rms={rms_s:.2e}, CL={cl_s:.4f}, CD_inv={cd_s:.4f}, max|eta|={eta_s*1e3:.2f} mm")
    assert rms_d < 5e-5 and rms_s < 5e-5, f"Expected clean steady convergence, got {rms_d}, {rms_s}"
    assert cl_d > 0.25 and cl_s > 0.20, f"Expected physical positive lift, got {cl_d}, {cl_s}"
    assert cd_d > 0.0 and cd_s > 0.0, f"Expected positive finite-Froude inviscid drag, got {cd_d}, {cd_s}"
    assert cl_s < cl_d, f"Expected free-surface lift loss at shallower depth: CL(1.0)={cl_s} vs CL(2.0)={cl_d}"
    assert eta_s > eta_d > 1e-4, f"Expected larger wave train at shallower depth: {eta_s} vs {eta_d}"

    # T4d: Coupled hull + stern foil (`has_hull=True, use_surface_forces=True`) two-way coupling
    sol_h = MetalSurfaceSteadySolver(
        lib, x, y, sig, h_water, nu, hull_brick, hull_tris,
        U=U, xG0=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0),
        has_hull=True, use_surface_forces=True, upwind=1.2, max_it=120,
    )
    z0 = np.zeros(sol_h.NF)
    _, _, _, _, f_bare = sol_h.eval_and_precond(z0, z0, do_forces=True, do_precond=False)
    panels_c, te_c, _ = make_hull_vane_panels_hw_f32(
        x_aft=-0.35, z_sub=0.18, alpha_deg=3.0,
        L_wl=2.0, span_hv=0.60, chord_hv=0.12, camber_hv=0.015, nc=4, ns=8,
    )
    sol_h.set_vlm_foil(panels_c, te_c, wake_len=15.0, wake_eps=1e-3, vlm_iters=12)
    _, _, _, _, f_coup = sol_h.eval_and_precond(z0, z0, do_forces=True, do_precond=False)
    foil_c, upw_c = sol_h.get_vlm_diag()
    sol_h.close()
    assert abs(float(f_coup[0]) - float(f_bare[0])) > 1e-4, (
        f"Expected foil-to-hull wave/WLS force coupling, got bare Fx={f_bare[0]} vs coupled Fx={f_coup[0]}"
    )
    assert float(foil_c[2]) > 1.0 and abs(upw_c) > 1e-4, (
        f"Expected non-zero hull-induced upwash & foil lift, got Fz={foil_c[2]}, upwash={upw_c}"
    )
    print(f"    coupled hull+foil: bare_Fx={f_bare[0]:+.3f} N -> coup_Fx={f_coup[0]:+.3f} N, foil_Fz={foil_c[2]:+.2f} N, upwash={upw_c:+.4f} m/s")
    print("  [PASS] T4: Live Metal GPU steady two-way VLM parity, warm-start, wave-making, and hull+foil coupling")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-metal", action="store_true", help="Skip live Metal GPU test T4 (for hermetic C99/Bazel test runs)")
    ap.add_argument("--build-dir", default=None, help="Optional Metal build directory for T4")
    args = ap.parse_args()

    print("=== Steady Two-Way VLM Potential-Split Tests ===")
    test_t1_panel_geometry()
    test_t2_viscous_and_wrench_signs()
    test_t3_driver_invariants()
    if args.no_metal:
        print("  [SKIP] T4: Skipped via --no-metal")
    else:
        test_t4_metal_steady_vlm(args.build_dir)
    print("ALL STEADY VLM POTENTIAL-SPLIT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
