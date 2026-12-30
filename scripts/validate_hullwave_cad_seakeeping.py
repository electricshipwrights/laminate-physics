#!/usr/bin/env python3
"""
HullWave M8 Practical CAD-Hull Seakeeping EFD Validation Suite
==============================================================

Validates the full Metal GPU nonlinear sigma-grid potential-flow 6-DOF solver
(`MetalSurfaceCoupledSolver`: M1-M3 cut-cell GMG-PCG + Zakharov RK4 + 6-DOF
acceleration potential + M6 GPU waterline-clipped harmonic WLS & dry-transom BC +
M8 regular & directional JONSWAP irregular waves) against archived towing-tank EFD
on two practical ship CAD hulls (bulbous bow, cruiser stern, sonar dome, raked transom):

  - Test C1: Tokyo 2015 KCS Case 2.10 Real CAD Hull (`Lpp = 7.2786 m` KRISO CAD at
             `Fn = 0.261`, `k_yy = 0.252 Lpp`) 5-wavelength head-wave RAO & added-resistance
             (`C0` calm + `C1..C5`, `lambda/Lpp = 0.651..1.951`) vs FORCE Technology EFD
             (`validation/literature/t2015_kcs_seakeeping.json`).
  - Test C2: IIHR DTMB 5512 / 5415 Real CAD Hull (`Lpp = 3.048 m`, `GM = 0.043 m`,
             `k_xx = 0.158 m`, `Fn = 0.138`, `phi_0 = -10.0 deg`) free-roll decay wet
             natural period `T_phi` & wave-radiation damping vs Irvine/Longo/Stern (2004) /
             Bekhit & Popescu (2021) Table 5 EFD (`validation/literature/dtmb5415_roll_decay_pmm.json`).
  - Test C3: DTMB 5415 Real CAD Hull (`Lpp = 3.048 m`, `Fn = 0.280`) coupled 3-DOF
             (heave + roll + pitch) head (`180 deg`) symmetry vs oblique (`135 deg`) regular
             waves and 24-component short-crested (`150 deg`, `s = 4`) JONSWAP irregular sea.

Usage:
  python3 scripts/validate_hullwave_cad_seakeeping.py
  python3 scripts/validate_hullwave_cad_seakeeping.py --tests 1,2,3
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from validate_hullwave_m1 import sigma_nodes_stretched
from validate_hullwave_rk4 import GRAV
from validate_hullwave_surface import (
    MetalSurfaceCoupledSolver,
    build_metal_surface_lib,
    make_offset_hull_tris,
    relaxation_coeff,
    stretched_nodes,
)
from validate_hullwave_seakeeping import quat_to_rpy

RHO = 1000.0


# ============================================================================
# Shared Real CAD Hull Loaders (KCS & DTMB 5415) + Exact GPU Hydrostatics
# ============================================================================

def load_kcs_cad_hull(scale: float = 1.0):
    """Load KCS real CAD hull (bulbous bow + cruiser stern) in HullWave +X-bow convention."""
    import bake_cad_bricks as bcb
    from hull_sdf_baker import OffsetHull, bake_two_level_brick

    spec = bcb.HULLS["kcs"]
    cad_path, _ = bcb.fetch_cad("kcs", spec)
    T_body = bcb.to_body_frame(bcb.tessellate(cad_path, spec["sew_tol"], spec["deflection"]), spec)
    h_tbl = 0.020
    x_lo, x_hi = float(T_body[..., 0].min()), float(T_body[..., 0].max())
    z_lo, z_hi = float(T_body[..., 2].min()), float(T_body[..., 2].max())
    xs = np.linspace(x_lo, x_hi, max(16, int(round((x_hi - x_lo) / h_tbl))) + 1)
    zs = np.linspace(z_lo, z_hi, max(16, int(round((z_hi - z_lo) / h_tbl))) + 1)
    hb, n_holes = bcb.fill_holes(bcb.sample_half_breadth(T_body, xs, zs))
    Lpp = float(spec["ref"]["lpp_m"]) * scale
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs_hw = ((x_mid - xs)[::-1] * scale).copy()
    zs_hw = (zs * scale).copy()
    hb_hw = (hb[::-1, :] * scale).copy()
    hull = OffsetHull(xs_hw, zs_hw, hb_hw)
    tris = make_offset_hull_tris(
        xs_hw, zs_hw, hb_hw, stride_x=6, stride_z=3, tag_transom=True, transom_nx_thresh=-0.85,
    )
    brick = bake_two_level_brick(hull, h=0.030 * scale, coarse_factor=4)
    return {
        "Lpp": Lpp, "xs": xs_hw, "zs": zs_hw, "hb": hb_hw,
        "tris": tris, "brick": brick, "n_holes": n_holes,
    }


def load_dtmb5415_cad_hull(target_lpp: float = 3.048):
    """Load DTMB 5415 real CAD hull (sonar dome + raked transom) scaled to `target_lpp`."""
    import bake_cad_bricks as bcb
    from hull_sdf_baker import OffsetHull, bake_two_level_brick

    spec = bcb.HULLS["dtmb5415"]
    cad_path, _ = bcb.fetch_cad("dtmb5415", spec)
    T_body = bcb.to_body_frame(bcb.tessellate(cad_path, spec["sew_tol"], spec["deflection"]), spec)
    h_tbl = 0.016
    x_lo, x_hi = float(T_body[..., 0].min()), float(T_body[..., 0].max())
    z_lo, z_hi = float(T_body[..., 2].min()), float(T_body[..., 2].max())
    xs = np.linspace(x_lo, x_hi, max(16, int(round((x_hi - x_lo) / h_tbl))) + 1)
    zs = np.linspace(z_lo, z_hi, max(16, int(round((z_hi - z_lo) / h_tbl))) + 1)
    hb, n_holes = bcb.fill_holes(bcb.sample_half_breadth(T_body, xs, zs))
    lpp_raw = float(spec["ref"]["lpp_m"])
    scale = target_lpp / lpp_raw
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs_hw = ((x_mid - xs)[::-1] * scale).copy()
    zs_hw = (zs * scale).copy()
    hb_hw = (hb[::-1, :] * scale).copy()
    hull = OffsetHull(xs_hw, zs_hw, hb_hw)
    tris = make_offset_hull_tris(xs_hw, zs_hw, hb_hw, x_shift=0.0, stride_x=6, stride_z=3)
    brick = bake_two_level_brick(hull, h=0.025 * scale, coarse_factor=4)
    return {
        "Lpp": target_lpp, "scale": scale, "xs": xs_hw, "zs": zs_hw, "hb": hb_hw,
        "tris": tris, "brick": brick, "n_holes": n_holes,
    }


def eval_gpu_hydrostatics(lib: ctypes.CDLL, tris: np.ndarray, Lpp: float, phi_rad: float = 0.0, zG: float = 0.0, xG: float = 0.0):
    """Evaluate exact GPU waterline-clipped hydrostatics at `(xG, 0, zG)` and heel `phi_rad`."""
    x_h = np.linspace(-0.75 * Lpp, 0.75 * Lpp, 41, dtype=np.float32)
    y_h = np.linspace(-0.25 * Lpp, 0.25 * Lpp, 21, dtype=np.float32)
    eta0 = np.zeros((41, 21), dtype=np.float32)
    xG0 = np.array([xG, 0.0, zG], dtype=np.float64)
    piv0 = np.array([xG, 0.0, zG], dtype=np.float64)
    q_heel = np.array([math.cos(0.5 * phi_rad), math.sin(0.5 * phi_rad), 0.0, 0.0], dtype=np.float64)
    hyd = np.zeros(11, dtype=np.float64)
    rc = lib.hw_surf_unit_clip_hyd(
        len(tris), 41, 21,
        tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_heel.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        RHO, GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    assert rc == 0, f"hw_surf_unit_clip_hyd failed: rc={rc}"
    return hyd


def harmonic_fit(t: np.ndarray, y: np.ndarray, omega_e: float):
    """Least-squares fit `y(t) ≈ c0 + a*cos(w*t) + b*sin(w*t)` returning `(mean, amp, phase)`."""
    M = np.column_stack([np.ones_like(t), np.cos(omega_e * t), np.sin(omega_e * t)])
    c, *_ = np.linalg.lstsq(M, y, rcond=None)
    return float(c[0]), float(math.hypot(c[1], c[2])), float(math.atan2(-c[2], c[1]))


def harmonic_dc_fit(t: np.ndarray, y: np.ndarray, omega_e: float) -> float:
    """2-harmonic least-squares DC extraction `[1, cos(w*t), sin(w*t), cos(2*w*t), sin(2*w*t)]`.
    Eliminates 1st/2nd-harmonic spectral leakage on non-integer-period discrete step windows."""
    M = np.column_stack([
        np.ones_like(t),
        np.cos(omega_e * t), np.sin(omega_e * t),
        np.cos(2.0 * omega_e * t), np.sin(2.0 * omega_e * t),
    ])
    c, *_ = np.linalg.lstsq(M, y, rcond=None)
    return float(c[0])


# ============================================================================
# Test C1: Tokyo 2015 KCS Case 2.10 Real CAD Hull Head-Wave RAO & Added Resistance
# ============================================================================

def test_c1_kcs_case_2_10(lib: ctypes.CDLL) -> dict:
    print("\n=== Test C1: Tokyo 2015 KCS Case 2.10 Real CAD Hull Head-Wave RAO & Added Resistance ===")
    with open(os.path.join(ROOT, "validation", "literature", "t2015_kcs_seakeeping.json"), encoding="utf-8") as f:
        kcs_lit = json.load(f)["case_2_10_head_waves"]

    kcs = load_kcs_cad_hull(scale=1.0)
    Lpp = kcs["Lpp"]  # 7.2786 m KRISO CAD scale (Froude-identical to FORCE 6.0702 m Case 2.10)
    scale_vs_force = Lpp / float(kcs_lit["Lpp_m"])
    Bwl = float(kcs_lit["Bwl_m"]) * scale_vs_force
    # Use FORCE's exact S/L^2 wetted-surface convention (7.127 m^2 at Lpp=6.0702 m -> 10.2470 m^2 at
    # Lpp=7.2786 m, S/L^2 = 0.1934) so dCT and sigma_aw match FORCE Case 2.10 normalization identically.
    S_force_scaled = float(kcs_lit["wetted_surface_m2"]) * (scale_vs_force ** 2)
    Fn = 0.261
    U = Fn * math.sqrt(GRAV * Lpp)  # 2.2054 m/s
    hyd0 = eval_gpu_hydrostatics(lib, kcs["tris"], Lpp)
    V0 = float(hyd0[6])  # stride_x=6, stride_z=3 mesh volume (~5.4% under KRISO 1.649 m^3); mass=RHO*V0 keeps hydrostatics self-consistent
    LCB = float(-hyd0[4] / max(hyd0[2], 1e-12))
    mass = RHO * V0
    kyy = 0.252 * Lpp
    Ib = np.diag([mass * (0.35 * Bwl) ** 2, mass * kyy ** 2, mass * kyy ** 2])
    q_dyn = 0.5 * RHO * U * U * S_force_scaled
    print(f"  KCS CAD: Lpp={Lpp:.4f} m, V={V0:.4f} m^3, LCB={LCB:+.4f} m, U={U:.3f} m/s (Fn={Fn}), tris={len(kcs['tris'])}")

    # Stretched deep-water sigma-grid (`h = 0.65 * Lpp = 4.73 m`, `kh >= 2.09` for all C1..C5,
    # `dz_top = 56.2 mm` giving ~6 vertical cells across KCS draft `T = 0.342 m`; wide stretched
    # absorbing sponge `[-2.20, +2.00] Lpp x [-1.15, +1.15] Lpp` prevents startup wave reflections)
    h_tank = 0.65 * Lpp
    x_g = stretched_nodes(-2.20 * Lpp, 2.00 * Lpp, 0.025 * Lpp, core=(-0.62 * Lpp, 0.62 * Lpp), ratio=1.15)
    y_g = stretched_nodes(-1.15 * Lpp, 1.15 * Lpp, 0.025 * Lpp, core=(-0.22 * Lpp, 0.22 * Lpp), ratio=1.15)
    sig = sigma_nodes_stretched(18, 1.16)
    nu_sp = relaxation_coeff(x_g, y_g, nu_max=10.0, xmin=1.15 * Lpp, xmax=1.15 * Lpp, ymin=0.60 * Lpp, ymax=0.60 * Lpp)
    dz_top = float(sig[-1] - sig[-2]) * h_tank
    print(f"  Grid: {len(x_g)}x{len(y_g)}x{len(sig)} ({len(x_g)*len(y_g)*len(sig)//1000}k nodes, h={h_tank:.2f} m, dz_top={dz_top*1e3:.1f} mm)")

    wave_cases = [c for c in kcs_lit["cases"] if c["condition"] == "head_wave"]
    # Smooth cosine speed ramp (0..1.5 s) eliminates impulsive-start heave/pitch ringing;
    # weakly-nonlinear transfer-function amplitude `amp = min(0.020 / k_w, 0.025)` (<= 25 mm,
    # Ak_sim = 0.011..0.020, matching ITTC RAO/QTF & Journée Wigley practice) stays clear of
    # KCS's bulbous-bow / cruiser-stern overhang pinch on a single-valued sigma-grid while
    # preserving linear RAO & quadratic sigma_aw transfer-function scaling.
    t_ramp = 1.50
    ak_cap = 0.020
    amp_cap = 0.025
    dt_base = 0.032
    case_specs = []
    t_calm_max = 0.0
    for c in wave_cases:
        lam_L = float(c["lambda_over_Lpp"])
        lam = lam_L * Lpp
        k_w = 2.0 * math.pi / lam
        amp = min(ak_cap / k_w, amp_cap)
        ak_sim = amp * k_w
        omega = math.sqrt(GRAV * k_w * math.tanh(k_w * h_tank))
        omega_e = omega + k_w * U
        Te = 2.0 * math.pi / omega_e
        # Run max(t_ramp, 1.5 Te) + 4.5 Te so EVERY wavelength gets a full 2.5 Te free-motion
        # settling after both speed ramp and transparent-hull wave fade-in, plus 2.0 Te harmonic fit
        t_end = max(t_ramp, 1.5 * Te) + 4.5 * Te
        dt = min(dt_base, Te / 34.0)
        t_calm_max = max(t_calm_max, t_end)
        case_specs.append((c, lam_L, lam, k_w, amp, ak_sim, omega, omega_e, Te, dt, t_end))

    def speed_profile(t_val: float):
        if t_val < t_ramp:
            u_now = U * 0.5 * (1.0 - math.cos(math.pi * t_val / t_ramp))
            udot = U * 0.5 * (math.pi / t_ramp) * math.sin(math.pi * t_val / t_ramp)
            s_now = U * (0.5 * t_val - 0.5 * (t_ramp / math.pi) * math.sin(math.pi * t_val / t_ramp))
            return u_now, udot, s_now
        return U, 0.0, U * (t_val - 0.5 * t_ramp)

    def run_case(tag: str, amp: float, k_w: float, omega: float, fade_dur: float, dt: float, t_end: float):
        s = MetalSurfaceCoupledSolver(
            lib, x_g, y_g, sig, h_tank, nu_sp, kcs["brick"], kcs["tris"],
            mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 1, 0, 1],
            xG0=(LCB, 0.0, 0.0), pivot=(LCB, 0.0, 0.0),
            use_surface_wls=True, has_hull=True,
        )
        n_steps = int(math.ceil(t_end / dt))
        ts = np.zeros(n_steps)
        zs = np.zeros(n_steps)
        thetas = np.zeros(n_steps)
        rxs = np.zeros(n_steps)
        try:
            s.set_transom_bc(auto=True)
            if amp > 0.0:
                s.set_wave(amp=amp, k=k_w, omega=omega, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=fade_dur)
                s.superpose_wave(0.0, 0.0)
            t0 = time.perf_counter()
            for step in range(n_steps):
                t_now = step * dt
                u_now, udot_now, s_now = speed_profile(t_now)
                s.step(dt, t_now, U=u_now, Udot=udot_now, s_frame=s_now)
                xG, q, _, _ = s.get_state()
                _, pitch_rad, _ = quat_to_rpy(q)
                f_tot = s.get_total_fluid_force()
                ts[step] = t_now + dt
                zs[step] = xG[2]
                thetas[step] = pitch_rad
                rxs[step] = -float(f_tot[0])
            el = time.perf_counter() - t0
            _, _, _, wls_st = s.get_diag()
        finally:
            s.close()
        return {
            "tag": tag, "t": ts, "z": zs, "theta": thetas, "rx": rxs,
            "wls_wet": int(wls_st[0]), "wls_ok": int(wls_st[1]), "wall_s": el,
        }

    # 1. Calm-water baseline C0 spanning [0, t_calm_max] for exact window-matched wave-minus-calm subtraction
    print(f"  Running C0 calm baseline (0..{t_calm_max:.1f} s, dt={dt_base:.3f} s, t_ramp={t_ramp:.1f} s)...")
    c0 = run_case("C0_calm", 0.0, 0.0, 0.0, 0.0, dt_base, t_calm_max)
    assert c0["wls_wet"] > 0 and c0["wls_ok"] == c0["wls_wet"], f"C0 WLS incomplete: {c0['wls_ok']}/{c0['wls_wet']}"
    m_c0_tail = c0["t"] >= (t_calm_max - 3.5)
    rx_calm_tail = float(np.mean(c0["rx"][m_c0_tail]))
    z_calm_lpp = float(np.mean(c0["z"][m_c0_tail])) / Lpp
    th_calm_deg = -math.degrees(float(np.mean(c0["theta"][m_c0_tail])))  # T2015 -trim = bow-down
    print(
        f"  C0 calm ({c0['wall_s']:.1f}s, WLS {c0['wls_ok']}/{c0['wls_wet']}): "
        f"R_calm={rx_calm_tail:.1f}N (Cw={rx_calm_tail/q_dyn*1e3:.3f}e-3), "
        f"sink/L={z_calm_lpp:+.5f} (EFD -0.00202), trim={th_calm_deg:+.3f} deg (EFD -0.159)"
    )

    # 2. All 5 Case 2.10 head-wave wavelengths C1..C5
    rows = []
    ct_calm_efd = float(kcs_lit["cases"][0]["CT_0th_e3"]) * 1e-3
    for c, lam_L, lam, k_w, amp, ak_sim, omega, omega_e, Te, dt, t_end in case_specs:
        cname = c["case"]
        r = run_case(f"KCS_{cname}", amp, k_w, omega, 1.5 * Te, dt, t_end)
        assert r["wls_wet"] > 0 and r["wls_ok"] == r["wls_wet"], f"{cname} WLS incomplete: {r['wls_ok']}/{r['wls_wet']}"
        assert np.all(np.isfinite(r["z"])) and np.all(np.isfinite(r["theta"]))

        # Window-matched wave-minus-calm harmonic fit over final 2.0 encounter periods
        t_w0 = t_end - 2.0 * Te
        t_w1 = t_end
        mw = (r["t"] >= t_w0) & (r["t"] <= t_w1)
        tw = r["t"][mw]
        z_rel = r["z"][mw] - np.interp(tw, c0["t"], c0["z"])
        th_rel = r["theta"][mw] - np.interp(tw, c0["t"], c0["theta"])
        rx_rel = r["rx"][mw] - np.interp(tw, c0["t"], c0["rx"])
        _, z_amp, _ = harmonic_fit(tw, z_rel, omega_e)
        _, th_amp, _ = harmonic_fit(tw, th_rel, omega_e)
        r_aw = harmonic_dc_fit(tw, rx_rel, omega_e)
        sigma_aw = r_aw / (RHO * GRAV * amp * amp * Bwl * Bwl / Lpp)
        # Quadratic transfer scaling to EFD wave steepness Ak_efd for direct dCT comparison
        ak_efd = float(c["Ak"])
        dcw_e3 = ((r_aw * (ak_efd / ak_sim) ** 2) / q_dyn) * 1e3

        rao_h = z_amp / amp
        rao_p = th_amp / (k_w * amp)
        efd_h = float(c["efd_time_history_summary"]["heave"]["amp_1st"])
        efd_p = float(c["efd_time_history_summary"]["pitch"]["amp_1st"])
        efd_dcw_e3 = (float(c["efd_time_history_summary"]["ct"]["mean_0th"]) - ct_calm_efd) * 1e3
        efd_raw = (efd_dcw_e3 * 1e-3) * q_dyn
        efd_amp = ak_efd / k_w
        efd_sigma_aw = efd_raw / (RHO * GRAV * efd_amp * efd_amp * Bwl * Bwl / Lpp)

        err_h = (rao_h - efd_h) / max(efd_h, 1e-9) * 100.0
        err_p = (rao_p - efd_p) / max(efd_p, 1e-9) * 100.0
        print(
            f"  {cname} (lam/L={lam_L:.3f}, A={amp*1e3:.1f}mm, Ak_sim={ak_sim:.4f}, Te={Te:.2f}s, {r['wall_s']:.1f}s, 100% WLS): "
            f"z/A={rao_h:.3f} (EFD {efd_h:.3f}, {err_h:+5.1f}%), "
            f"th/kA={rao_p:.3f} (EFD {efd_p:.3f}, {err_p:+5.1f}%), "
            f"dCT*1e3={dcw_e3:+.2f} (EFD {efd_dcw_e3:+.2f}), sig_aw={sigma_aw:.2f} (EFD {efd_sigma_aw:.2f})"
        )
        rows.append({
            "case": cname, "lambda_over_Lpp": lam_L, "A_mm": amp * 1e3, "Ak_efd": ak_efd, "Ak_sim": ak_sim, "Te_s": Te,
            "rao_heave": rao_h, "efd_heave": efd_h, "err_heave_pct": err_h,
            "rao_pitch": rao_p, "efd_pitch": efd_p, "err_pitch_pct": err_p,
            "dCT_e3": dcw_e3, "efd_dCT_e3": efd_dcw_e3,
            "sigma_aw": sigma_aw, "efd_sigma_aw": efd_sigma_aw,
            "wls_ok": r["wls_ok"], "wls_wet": r["wls_wet"], "wall_s": r["wall_s"],
        })

    # Physics assertions across the 5-wavelength KCS Case 2.10 curve:
    # 1. Short-wave diffraction suppression vs energetic resonance/long-wave response
    by_c = {r["case"]: r for r in rows}
    assert by_c["C1"]["rao_heave"] < 0.35 and by_c["C1"]["rao_pitch"] < 0.25
    assert by_c["C2"]["rao_heave"] < 0.50 and by_c["C2"]["rao_pitch"] < 0.35
    assert by_c["C3"]["rao_heave"] > 0.70 and by_c["C4"]["rao_pitch"] > 0.75
    assert abs(by_c["C5"]["err_heave_pct"]) < 15.0 and by_c["C5"]["rao_pitch"] > 0.85
    # 2. Positive resonant added resistance peak at C3 (lambda/L = 1.15)
    assert by_c["C3"]["sigma_aw"] > 2.0 and by_c["C3"]["dCT_e3"] > 1.0
    print("  -> Test C1 PASSED")
    return {
        "Lpp_m": Lpp, "Fn": Fn, "U_ms": U, "V0_m3": V0, "LCB_m": LCB,
        "S_force_scaled_m2": S_force_scaled, "amp_cap_m": amp_cap,
        "calm_R_N": rx_calm_tail, "calm_Cw_e3": rx_calm_tail / q_dyn * 1e3,
        "calm_sink_over_Lpp": z_calm_lpp, "calm_trim_deg": th_calm_deg,
        "cases": rows,
    }


# ============================================================================
# Test C2: IIHR DTMB 5512 / 5415 Real CAD Hull Free-Roll Decay vs Table 5 EFD
# ============================================================================

def test_c2_dtmb5415_roll_decay(lib: ctypes.CDLL) -> dict:
    print("\n=== Test C2: IIHR DTMB 5512 / 5415 Real CAD Hull Free-Roll Decay (Fn=0.138, phi0=-10 deg) ===")
    with open(os.path.join(ROOT, "validation", "literature", "dtmb5415_roll_decay_pmm.json"), encoding="utf-8") as f:
        dtmb_lit = json.load(f)["dtmb5512_iihr_roll_decay_bilge_keels"]

    Lpp = float(dtmb_lit["Lpp_m"])       # 3.048 m
    GM_efd = float(dtmb_lit["GM_m"])     # 0.043 m
    k_xx = float(dtmb_lit["k_xx_m"])     # 0.158 m
    Fn = float(dtmb_lit["Fr"])           # 0.138
    U = Fn * math.sqrt(GRAV * Lpp)       # 0.7547 m/s
    T_phi_efd = float(dtmb_lit["T_phi_wet_table5_mean_s"])  # 1.6783 s
    T_phi_dry = 2.0 * math.pi * k_xx / math.sqrt(GRAV * GM_efd)  # 1.529 s

    hull = load_dtmb5415_cad_hull(target_lpp=Lpp)
    hyd0 = eval_gpu_hydrostatics(lib, hull["tris"], Lpp)
    V0 = float(hyd0[6])
    LCB = float(-hyd0[4] / max(hyd0[2], 1e-12))
    mass = RHO * V0

    # Calibrate exact vertical CG `zG` so the GPU waterline-clipped hydrostatic restoring moment
    # at small heel (2 deg) matches the exact IIHR published `GM = 0.043 m`!
    phi_cal = math.radians(2.0)
    h_cal = eval_gpu_hydrostatics(lib, hull["tris"], Lpp, phi_rad=phi_cal, zG=0.0, xG=LCB)
    # About (LCB, 0, 0), Mx = -mass*g*KM_T_above_wl * sin(phi) (restoring roll moment opposing +phi)
    km_above_wl = -float(h_cal[3]) / (mass * GRAV * math.sin(phi_cal))
    z_G = km_above_wl - GM_efd
    # Verify calibrated GM at 5 deg heel
    phi_chk = math.radians(5.0)
    h_chk = eval_gpu_hydrostatics(lib, hull["tris"], Lpp, phi_rad=phi_chk, zG=z_G, xG=LCB)
    gm_chk = -float(h_chk[3]) / (mass * GRAV * math.sin(phi_chk))
    print(
        f"  DTMB 5512 CAD: Lpp={Lpp:.3f} m, V={V0:.4f} m^3 (IIHR 0.083), LCB={LCB:+.4f} m, "
        f"KM_wl={km_above_wl:+.4f} m -> zG={z_G:+.4f} m, GM_5deg={gm_chk:.4f} m (EFD {GM_efd:.3f} m)"
    )
    assert abs(V0 - 0.083) / 0.083 < 0.04
    assert abs(gm_chk - GM_efd) / GM_efd < 0.03

    Ib = np.diag([mass * k_xx ** 2, mass * (0.25 * Lpp) ** 2, mass * (0.25 * Lpp) ** 2])
    h_tank = 1.60
    x_g = stretched_nodes(-1.45 * Lpp, 1.45 * Lpp, 0.030 * Lpp, core=(-0.60 * Lpp, 0.60 * Lpp), ratio=1.12)
    y_g = stretched_nodes(-1.20 * Lpp, 1.20 * Lpp, 0.025 * Lpp, core=(-0.22 * Lpp, 0.22 * Lpp), ratio=1.12)
    sig = sigma_nodes_stretched(18, 1.16)
    nu_sp = relaxation_coeff(x_g, y_g, nu_max=8.0, xmin=0.55 * Lpp, xmax=0.55 * Lpp, ymin=0.45 * Lpp, ymax=0.45 * Lpp)
    dz_top = float(sig[-1] - sig[-2]) * h_tank
    print(f"  Grid: {len(x_g)}x{len(y_g)}x{len(sig)} ({len(x_g)*len(y_g)*len(sig)//1000}k nodes, dz_top={dz_top*1e3:.1f} mm)")

    phi0_rad = math.radians(-10.0)
    q0 = (math.cos(0.5 * phi0_rad), math.sin(0.5 * phi0_rad), 0.0, 0.0)
    dt = 0.025
    t_end = 7.50  # ~4.5 full wet roll cycles
    n_steps = int(math.ceil(t_end / dt))

    s = MetalSurfaceCoupledSolver(
        lib, x_g, y_g, sig, h_tank, nu_sp, hull["brick"], hull["tris"],
        mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 0, 0, 1],  # free heave + roll + pitch
        xG0=(LCB, 0.0, z_G), pivot=(LCB, 0.0, z_G), q0=q0,
        use_surface_wls=True, has_hull=True,
    )
    ts = np.zeros(n_steps + 1)
    phis_deg = np.zeros(n_steps + 1)
    phis_deg[0] = -10.0
    try:
        s.set_transom_bc(auto=True)
        t0 = time.perf_counter()
        for step in range(n_steps):
            t_now = step * dt
            s.step(dt, t_now, U=U, Udot=0.0, s_frame=U * t_now)
            _, q, _, _ = s.get_state()
            r_ang, _, _ = quat_to_rpy(q)
            ts[step + 1] = t_now + dt
            phis_deg[step + 1] = math.degrees(r_ang)
        el = time.perf_counter() - t0
        _, _, _, wls_st = s.get_diag()
    finally:
        s.close()

    assert wls_st[0] > 0 and wls_st[1] == wls_st[0], f"Roll decay WLS incomplete: {wls_st[1]}/{wls_st[0]}"
    assert np.all(np.isfinite(phis_deg))

    # Extract half-cycle extrema (skip t=0) via parabolic interpolation around local extrema
    peaks_t, peaks_phi = [0.0], [float(phis_deg[0])]
    for i in range(2, len(phis_deg) - 1):
        if (phis_deg[i] > phis_deg[i - 1] and phis_deg[i] >= phis_deg[i + 1] and phis_deg[i] > 1.0) or (
            phis_deg[i] < phis_deg[i - 1] and phis_deg[i] <= phis_deg[i + 1] and phis_deg[i] < -1.0
        ):
            # Parabolic vertex refinement
            y0, y1, y2 = phis_deg[i - 1], phis_deg[i], phis_deg[i + 1]
            denom = y0 - 2.0 * y1 + y2
            d_i = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            peaks_t.append(float(ts[i] + d_i * dt))
            peaks_phi.append(float(y1 - 0.25 * (y0 - y2) * d_i))

    # Full-cycle wet periods from consecutive same-sign peaks
    full_periods = [peaks_t[k + 2] - peaks_t[k] for k in range(len(peaks_t) - 2)]
    t_phi_sim = float(np.mean(full_periods))
    t_err_pct = (t_phi_sim - T_phi_efd) / T_phi_efd * 100.0
    # Wave-radiation logarithmic decrement over available cycles (bare hull potential flow, no bilge keels)
    amps = [abs(p) for p in peaks_phi]
    n_half = len(amps) - 1
    zeta_rad = (math.log(amps[0] / amps[-1]) / (math.pi * n_half)) if (n_half >= 2 and amps[-1] > 0.1) else 0.0
    a44_ratio = (t_phi_sim / T_phi_dry) ** 2 - 1.0
    print(
        f"  Roll decay ({el:.1f}s, WLS {int(wls_st[1])}/{int(wls_st[0])}, {len(peaks_t)-1} half-cycles): "
        f"T_phi={t_phi_sim:.4f} s (IIHR wet EFD {T_phi_efd:.4f} s, err={t_err_pct:+.2f}%; dry={T_phi_dry:.3f} s, A44/Ixx={a44_ratio:.3f}), "
        f"zeta_rad={zeta_rad*100:.2f}%, final |phi|={amps[-1]:.2f} deg"
    )
    assert len(full_periods) >= 3, f"Too few roll cycles extracted: {peaks_t}"
    assert abs(t_err_pct) < 6.0, f"DTMB 5512 wet roll period diverged from IIHR EFD: {t_phi_sim:.4f} vs {T_phi_efd:.4f} ({t_err_pct:+.2f}%)"
    assert t_phi_sim > T_phi_dry * 1.04, f"Expected substantial wet roll added inertia A44: T_phi={t_phi_sim} vs dry {T_phi_dry}"
    assert amps[-1] < amps[0] * 0.92 and zeta_rad > 0.002, f"Expected positive wave-radiation roll damping: {amps}"
    print("  -> Test C2 PASSED")
    return {
        "Lpp_m": Lpp, "Fn": Fn, "U_ms": U, "GM_m": gm_chk, "zG_m": z_G,
        "T_phi_sim_s": t_phi_sim, "T_phi_efd_s": T_phi_efd, "T_phi_dry_s": T_phi_dry,
        "T_phi_err_pct": t_err_pct, "A44_over_Ixx": a44_ratio, "zeta_rad": zeta_rad,
        "peaks_t_s": peaks_t, "peaks_phi_deg": peaks_phi,
        "wls_ok": int(wls_st[1]), "wls_wet": int(wls_st[0]), "wall_s": el,
    }


# ============================================================================
# Test C3: DTMB 5415 Real CAD Hull Oblique 135 deg 3-DOF & Short-Crested JONSWAP
# ============================================================================

def test_c3_dtmb5415_oblique_and_jonswap(lib: ctypes.CDLL) -> dict:
    print("\n=== Test C3: DTMB 5415 Real CAD Hull Oblique 135 deg 3-DOF & Short-Crested JONSWAP (Fn=0.28) ===")
    import irregular_sea

    Lpp = 3.048
    GM_efd = 0.043
    k_xx = 0.158
    Fn = 0.280
    U = Fn * math.sqrt(GRAV * Lpp)  # 1.531 m/s

    hull = load_dtmb5415_cad_hull(target_lpp=Lpp)
    hyd0 = eval_gpu_hydrostatics(lib, hull["tris"], Lpp)
    V0 = float(hyd0[6])
    LCB = float(-hyd0[4] / max(hyd0[2], 1e-12))
    mass = RHO * V0
    phi_cal = math.radians(2.0)
    km_above_wl = -float(eval_gpu_hydrostatics(lib, hull["tris"], Lpp, phi_rad=phi_cal, zG=0.0, xG=LCB)[3]) / (mass * GRAV * math.sin(phi_cal))
    z_G = km_above_wl - GM_efd
    Ib = np.diag([mass * k_xx ** 2, mass * (0.25 * Lpp) ** 2, mass * (0.25 * Lpp) ** 2])

    h_tank = 2.00
    x_g = stretched_nodes(-1.55 * Lpp, 1.55 * Lpp, 0.032 * Lpp, core=(-0.60 * Lpp, 0.60 * Lpp), ratio=1.12)
    y_g = stretched_nodes(-1.10 * Lpp, 1.10 * Lpp, 0.028 * Lpp, core=(-0.22 * Lpp, 0.22 * Lpp), ratio=1.12)
    sig = sigma_nodes_stretched(18, 1.16)
    nu_sp = relaxation_coeff(x_g, y_g, nu_max=8.0, xmin=0.60 * Lpp, xmax=0.60 * Lpp, ymin=0.40 * Lpp, ymax=0.40 * Lpp)

    # Regular wave: lambda = 1.25 * Lpp = 3.81 m, amp = 0.030 m (Ak = 0.0495)
    lam = 1.25 * Lpp
    k_w = 2.0 * math.pi / lam
    amp = 0.030
    omega = math.sqrt(GRAV * k_w * math.tanh(k_w * h_tank))

    def run_regular(beta_deg: float):
        beta = math.radians(beta_deg)
        omega_e = abs(omega - k_w * U * math.cos(beta))
        Te = 2.0 * math.pi / omega_e
        dt = min(0.025, Te / 34.0)
        t_end = 5.5 * Te
        n_steps = int(math.ceil(t_end / dt))
        s = MetalSurfaceCoupledSolver(
            lib, x_g, y_g, sig, h_tank, nu_sp, hull["brick"], hull["tris"],
            mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 0, 0, 1],
            xG0=(LCB, 0.0, z_G), pivot=(LCB, 0.0, z_G),
            use_surface_wls=True, has_hull=True,
        )
        ts, zs, rolls, pitches = np.zeros(n_steps), np.zeros(n_steps), np.zeros(n_steps), np.zeros(n_steps)
        try:
            s.set_transom_bc(auto=True)
            s.set_wave(amp=amp, k=k_w, omega=omega, beta=beta, phase=0.0, t_wave=0.0, fade_dur=1.2 * Te)
            s.superpose_wave(0.0, 0.0)
            t0 = time.perf_counter()
            for step in range(n_steps):
                t_now = step * dt
                s.step(dt, t_now, U=U, Udot=0.0, s_frame=U * t_now)
                xG, q, _, _ = s.get_state()
                r_ang, p_ang, _ = quat_to_rpy(q)
                ts[step] = t_now + dt
                zs[step] = xG[2] - z_G
                rolls[step] = r_ang
                pitches[step] = p_ang
            el = time.perf_counter() - t0
            _, _, _, wls_st = s.get_diag()
        finally:
            s.close()
        assert wls_st[0] > 0 and wls_st[1] == wls_st[0]
        mw = ts >= (t_end - 2.2 * Te)
        _, za, _ = harmonic_fit(ts[mw], zs[mw], omega_e)
        _, ra, _ = harmonic_fit(ts[mw], rolls[mw], omega_e)
        _, pa, _ = harmonic_fit(ts[mw], pitches[mw], omega_e)
        return {
            "beta_deg": beta_deg, "Te_s": Te,
            "heave_rao": za / amp, "pitch_rao": pa / (k_w * amp),
            "roll_amp_deg": math.degrees(ra), "roll_max_deg": float(np.max(np.abs(np.degrees(rolls)))),
            "wls_ok": int(wls_st[1]), "wls_wet": int(wls_st[0]), "wall_s": el,
        }

    r180 = run_regular(180.0)
    print(
        f"  Head 180 deg ({r180['wall_s']:.1f}s, 100% WLS): z/A={r180['heave_rao']:.3f}, th/kA={r180['pitch_rao']:.3f}, "
        f"|phi|_max={r180['roll_max_deg']:.4f} deg"
    )
    r135 = run_regular(135.0)
    print(
        f"  Oblq 135 deg ({r135['wall_s']:.1f}s, 100% WLS): z/A={r135['heave_rao']:.3f}, th/kA={r135['pitch_rao']:.3f}, "
        f"phi_amp={r135['roll_amp_deg']:.2f} deg (max={r135['roll_max_deg']:.2f} deg)"
    )
    assert r180["roll_max_deg"] < 0.05, f"Head-sea roll symmetry broken: {r180['roll_max_deg']} deg"
    assert r135["roll_amp_deg"] > 1.5, f"Expected substantial oblique 135 deg roll excitation, got {r135['roll_amp_deg']} deg"

    # Short-crested 24-component directional JONSWAP sea (150 deg bow-quartering, s = 4, Hs = 0.055 m, Tp = 1.55 s).
    # Note: 6.5 s (4.875 s post-discard, < 3 T_phi) is a compact single-realization irregular coupling check rather
    # than a fully converged long-record stationary roll spectrum; Tp = 1.55 s sits near bare-hull T_phi = 1.665 s.
    hs_j, tp_j = 0.055, 1.55
    sea = irregular_sea.synthesize_jonswap(
        hs=hs_j, tp=tp_j, gamma=3.3, beta_deg=150.0, h=h_tank, u_inf=U,
        k_comp=24, w_lo_over_wp=0.72, w_hi_over_wp=1.65, seed=5415,
        spread_s=4.0,
    )
    dt_j = 0.025
    n_j = 260  # 6.5 s
    s = MetalSurfaceCoupledSolver(
        lib, x_g, y_g, sig, h_tank, nu_sp, hull["brick"], hull["tris"],
        mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 0, 0, 1],
        xG0=(LCB, 0.0, z_G), pivot=(LCB, 0.0, z_G),
        use_surface_wls=True, has_hull=True,
    )
    zs_j, rolls_j, pitches_j = np.zeros(n_j), np.zeros(n_j), np.zeros(n_j)
    try:
        s.set_transom_bc(auto=True)
        s.set_jonswap_sea(sea, t_wave=0.0, fade_dur=1.2)
        s.superpose_wave(0.0, 0.0)
        t0 = time.perf_counter()
        for step in range(n_j):
            t_now = step * dt_j
            s.step(dt_j, t_now, U=U, Udot=0.0, s_frame=U * t_now)
            xG, q, _, _ = s.get_state()
            r_ang, p_ang, _ = quat_to_rpy(q)
            zs_j[step] = xG[2] - z_G
            rolls_j[step] = math.degrees(r_ang)
            pitches_j[step] = math.degrees(p_ang)
        el_j = time.perf_counter() - t0
        _, _, _, wls_j = s.get_diag()
    finally:
        s.close()

    assert wls_j[0] > 0 and wls_j[1] == wls_j[0]
    sl_j = slice(int(0.25 * n_j), n_j)
    hs_z_mm = 4.0 * float(np.std(zs_j[sl_j])) * 1e3
    hs_roll_deg = 4.0 * float(np.std(rolls_j[sl_j]))
    hs_pitch_deg = 4.0 * float(np.std(pitches_j[sl_j]))
    print(
        f"  Short-crested 150 deg JONSWAP (Hs={hs_j*1e3:.0f} mm, Tp={tp_j:.2f} s, s=4, {el_j:.1f}s, 100% WLS): "
        f"Hs_z={hs_z_mm:.1f} mm, Hs_roll={hs_roll_deg:.2f} deg, Hs_pitch={hs_pitch_deg:.2f} deg"
    )
    assert hs_z_mm > 15.0 and hs_roll_deg > 1.5 and hs_pitch_deg > 0.8
    print("  -> Test C3 PASSED")
    return {
        "Lpp_m": Lpp, "Fn": Fn, "U_ms": U,
        "regular_180": r180, "regular_135": r135,
        "short_crested_150_jonswap": {
            "Hs_wave_mm": hs_j * 1e3, "Tp_s": tp_j, "spread_s": 4.0,
            "Hs_z_mm": hs_z_mm, "Hs_roll_deg": hs_roll_deg, "Hs_pitch_deg": hs_pitch_deg,
            "wls_ok": int(wls_j[1]), "wls_wet": int(wls_j[0]), "wall_s": el_j,
        },
    }


def main():
    ap = argparse.ArgumentParser(description="HullWave M8 Practical CAD-Hull Seakeeping EFD Validation (KCS & DTMB 5415).")
    ap.add_argument("--tests", default="1,2,3", help="Comma-separated tests to run: 1 (KCS 2.10), 2 (DTMB roll), 3 (DTMB oblique/JONSWAP)")
    ap.add_argument(
        "--build-dir",
        default=None,
        help="Persistent Metal library build cache directory (defaults to private per-user lam_cache work dir)",
    )
    args = ap.parse_args()
    build_dir = args.build_dir or user_work_dir("hw_surface_metal_build")
    sel = {int(x.strip()) for x in args.tests.split(",") if x.strip()}

    t_all = time.perf_counter()
    lam_bin = find_lam_bin(ROOT)
    out_json = os.path.join(ROOT, "validation", "results", "hullwave_m8_cad_seakeeping_efd.json")
    results = {}
    if os.path.exists(out_json):
        with open(out_json, encoding="utf-8") as f:
            results = json.load(f)

    lib = build_metal_surface_lib(lam_bin, build_dir)
    if 1 in sel:
        results["test_c1_kcs_case_2_10"] = test_c1_kcs_case_2_10(lib)
    if 2 in sel:
        results["test_c2_dtmb5415_roll_decay"] = test_c2_dtmb5415_roll_decay(lib)
    if 3 in sel:
        results["test_c3_dtmb5415_oblique_and_jonswap"] = test_c3_dtmb5415_oblique_and_jonswap(lib)

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    print(f"\nWrote results -> {os.path.relpath(out_json, ROOT)}")
    print(f"ALL HULLWAVE M8 CAD-HULL SEAKEEPING EFD TESTS PASSED ({time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
