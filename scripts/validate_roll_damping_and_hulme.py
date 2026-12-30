#!/usr/bin/env python3
"""
Metal GPU validation benchmarks for:
  1. Hulme (1982) floating hemisphere finite-frequency radiation (`A33(w), B33(w), A11(w), B11(w)`)
     plus `k0*R -> inf` added-mass asymptotes (`validation/literature/hulme_1982_hemisphere.json`),
     validating `lam_hullwave`'s 3D free-surface wave-radiation owner (`B_W`).
  2. DTMB 5415 / 5512 real-hull 6-DOF roll decay with `MetalSurfaceCoupledSolver.set_roll_damping`
     (Kato friction + Ikeda sectional eddy + forward-speed hull lift `B_L` + bilge-keel `B_BK`,
     `B_W` excluded via `RollForceLedger`) against Strathclyde Begovic (2017) zero-speed bare-hull
     EFD and IIHR 5512 advancing `BH`/`BK` EFD (`validation/literature/dtmb5415_roll_decay_pmm.json`).

Usage:
  python3 scripts/validate_roll_damping_and_hulme.py --only hulme
  python3 scripts/validate_roll_damping_and_hulme.py --only dtmb5415
  python3 scripts/validate_roll_damping_and_hulme.py --only all
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import bake_cad_bricks as bcb  # noqa: E402
import irregular_sea as isea  # noqa: E402
import roll_damping as rd  # noqa: E402
import validate_hullwave_surface as vhs  # noqa: E402
from hull_sdf_baker import OffsetHull, bake_two_level_brick  # noqa: E402
from validate_hullwave_m1 import A_RAD, bake_sphere_brick, sigma_nodes_stretched, stretched_nodes  # noqa: E402


def find_lam_bin(override: str | None = None) -> str:
    if override:
        return override
    env_bin = os.environ.get("LAM_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    # Check Bazel external toolchain cache before PATH (system /usr/bin/lam is BSD text utility)
    import glob
    for pat in (
        "/private/var/tmp/_bazel_*/**/external/*lam_compiler*/lam",
        os.path.expanduser("~/.cache/laminate-physics-bazel/**/lam"),
    ):
        hits = glob.glob(pat, recursive=True)
        for h in hits:
            if os.path.isfile(h) and os.access(h, os.X_OK):
                return h
    cand = shutil.which("lam")
    if cand and cand != "/usr/bin/lam":
        return cand
    raise RuntimeError("Could not find Laminate compiler `lam`; pass --lam-bin or set LAM_BIN.")


def _radial_sponge(x: np.ndarray, y: np.ndarray, r_in: float, r_out: float, nu_max: float) -> np.ndarray:
    X, Y = np.meshgrid(x, y, indexing="ij")
    r = np.hypot(X, Y)
    s = np.clip((r - r_in) / max(r_out - r_in, 1e-6), 0.0, 1.0)
    return nu_max * (s ** 2) * (3.0 - 2.0 * s)


def _lookup_hulme(table: list[dict], k0r_target: float) -> tuple[float, float]:
    best = min(table, key=lambda r: abs(float(r["k0_R"]) - k0r_target))
    assert abs(float(best["k0_R"]) - k0r_target) < 1e-6, f"k0_R={k0r_target} not in Hulme table"
    if "a33_nd" in best:
        return float(best["a33_nd"]), float(best["b33_nd"])
    return float(best["a11_nd"]), float(best["b11_nd"])


def run_hulme_benchmark(lib) -> dict:
    print("\n=== GPU Benchmark 1: Hulme (1982) Floating Hemisphere Radiation (Heave & Surge) ===")
    with open(os.path.join(ROOT, "validation", "literature", "hulme_1982_hemisphere.json"), encoding="utf-8") as fh:
        hulme = json.load(fh)
    asym = hulme["normalizations"]["asymptotic_limits"]

    a = A_RAD  # 0.25 m
    M_hemi = vhs.RHO * (2.0 / 3.0) * math.pi * (a ** 3)
    A_wp = math.pi * a * a
    brick = bake_sphere_brick()
    sph_tris = vhs.make_sphere_tris(a, n_theta=28, n_phi=56)

    # 1. Infinite-frequency limit (k0*R -> inf)
    x_inf = stretched_nodes(-2.0, 2.0, 0.030, core=(-0.35, 0.35), ratio=1.12)
    y_inf = stretched_nodes(-2.0, 2.0, 0.030, core=(-0.35, 0.35), ratio=1.12)
    sig_inf = sigma_nodes_stretched(41, 1.04)
    nu_inf = np.zeros((len(x_inf), len(y_inf)), dtype=np.float64)
    Ib = np.eye(3) * (0.4 * M_hemi * a * a)
    sim0 = vhs.MetalSurfaceCoupledSolver(
        lib, x_inf, y_inf, sig_inf, 2.0, nu_inf, brick, sph_tris,
        mass=M_hemi, Ib=Ib, dof_mode=[0, 1, 0, 1, 1, 1],
        xG0=(0.0, 0.0, 0.0), use_surface_wls=True,
    )
    sim0.step(0.005, 0.0)
    A_inf, _, _, st0 = sim0.get_diag()
    sim0.close()
    a33_inf = A_inf[2, 2] / M_hemi
    a11_inf = A_inf[0, 0] / M_hemi
    print(f"  k0*R = inf : A33/M = {a33_inf:.4f} (ref {asym['heave_a33_k0R_inf']:.4f}, err={(a33_inf/asym['heave_a33_k0R_inf']-1)*100:+.2f}%) | "
          f"A11/M = {a11_inf:.4f} (ref {asym['surge_a11_k0R_inf']:.4f}, err={(a11_inf/asym['surge_a11_k0R_inf']-1)*100:+.2f}%)")

    # 2. Finite-frequency forced harmonic oscillation sweep
    k0r_list = [0.5, 1.0, 2.0]
    amp = 0.015 * a  # small linear amplitude (1.5% of radius)
    sph_tris_dyn = vhs.make_sphere_tris(a, n_theta=16, n_phi=32)
    results = {"inf": {"a33": a33_inf, "a11": a11_inf}, "heave": [], "surge": []}

    for mode_name, dof, tbl_key in (("heave", 2, "heave_table1"), ("surge", 0, "surge_table2")):
        print(f"\n  --- Forced {mode_name.upper()} oscillation (A/R = {amp/a:.3f}) ---", flush=True)
        print(f"  {'k0*R':>5s}  {'lam/R':>6s}  {'A_gpu':>7s} {'A_ref':>7s} {'err%':>7s}  {'B_gpu':>7s} {'B_ref':>7s} {'err%':>7s}  {'wall':>5s}", flush=True)
        for k0r in k0r_list:
            t_start = time.perf_counter()
            k0 = k0r / a
            lam = 2.0 * math.pi / k0
            omega = math.sqrt(vhs.GRAV * k0)
            T_osc = 2.0 * math.pi / omega
            # Size domain to >= max(2.0 m, 1.5 * lam) with smooth radial sponge over outer ~0.75 * lam
            r_dom = max(2.0, 1.5 * lam)
            r_sp = max(0.85, r_dom - max(0.85, 0.75 * lam))
            dx_core = min(0.045, lam / 18.0)
            x = stretched_nodes(-r_dom, r_dom, dx_core, core=(-0.35, 0.35), ratio=1.16)
            y = stretched_nodes(-r_dom, r_dom, dx_core, core=(-0.35, 0.35), ratio=1.16)
            sig = sigma_nodes_stretched(21, 1.08)
            h_d = max(1.6, 0.55 * lam)
            nu = _radial_sponge(x, y, r_sp, r_dom, nu_max=2.5 * omega)

            sim = vhs.MetalSurfaceCoupledSolver(
                lib, x, y, sig, h_d, nu, brick, sph_tris_dyn,
                mass=M_hemi, Ib=Ib, dof_mode=[1, 1, 1, 1, 1, 1],
                xG0=(0.0, 0.0, 0.0), use_surface_wls=True,
            )
            ramp_t = 1.0 * T_osc
            sim.set_forced_motion(dof, amp, omega, ramp_t=ramp_t)

            n_per_cyc = 20
            n_cyc = 4
            dt = T_osc / n_per_cyc
            ts = []
            f_rad = []
            for step in range(n_cyc * n_per_cyc):
                t0 = step * dt
                sim.step(dt, t0)
                t_end = (step + 1) * dt
                A_m, F0, _, _ = sim.get_diag()
                # Half-open 2-period steady window `(2*T_osc, 4*T_osc]` -> exact 40 samples (no endpoint duplication)
                if t_end > 2.0 * T_osc + 1e-9:
                    # Steady harmonic stage (r == 1): exact x, v, a at t_end
                    x_t = amp * math.sin(omega * t_end)
                    a_t = -amp * (omega ** 2) * math.sin(omega * t_end)
                    # Total hydrodynamic force = F0[dof] - A_inf[dof, dof] * a_t
                    # Remove calm-water buoyancy + linear hydrostatic restoring for heave
                    f_hyd = F0[dof] - A_m[dof, dof] * a_t
                    if dof == 2:
                        f_hyd -= M_hemi * vhs.GRAV - vhs.RHO * vhs.GRAV * A_wp * x_t
                    ts.append(t_end)
                    f_rad.append(f_hyd)
            sim.close()

            ts_a = np.asarray(ts)
            fr_a = np.asarray(f_rad)
            # Fit F_rad(t) = c0 + c_sin*sin(wt) + c_cos*cos(wt) via exact linear least squares
            # where c_sin = +A(w)*w^2*A_amp and c_cos = -B(w)*w*A_amp
            design = np.column_stack([np.ones_like(ts_a), np.sin(omega * ts_a), np.cos(omega * ts_a)])
            coef, _, _, _ = np.linalg.lstsq(design, fr_a, rcond=None)
            c_sin, c_cos = float(coef[1]), float(coef[2])
            a_nd = (c_sin / (omega * omega * amp)) / M_hemi
            b_nd = (-c_cos / (omega * amp)) / (omega * M_hemi)

            a_ref, b_ref = _lookup_hulme(hulme[tbl_key], k0r)
            ea = (a_nd - a_ref) / a_ref * 100.0
            eb = (b_nd - b_ref) / b_ref * 100.0
            wall = time.perf_counter() - t_start
            print(f"  {k0r:5.2f}  {lam/a:6.2f}  {a_nd:7.4f} {a_ref:7.4f} {ea:+6.2f}%  {b_nd:7.4f} {b_ref:7.4f} {eb:+6.2f}%  {wall:4.1f}s", flush=True)
            results[mode_name].append({
                "k0_R": k0r, "A_gpu": a_nd, "A_ref": a_ref, "A_err_pct": ea,
                "B_gpu": b_nd, "B_ref": b_ref, "B_err_pct": eb,
            })
    return results


def _build_dtmb5415_scaled(target_lpp: float, h_brick_rel: float = 0.0055):
    """Load DTMB 5415 CAD IGES from validation/sources, scale to `target_lpp`, and return
    `(hull, brick, tris, xs_hw, zs, hb_hw, LCB_hw, V_calm, S_calm)` in HullWave `+x = bow` frame."""
    spec = bcb.HULLS["dtmb5415"]
    cad_path, _ = bcb.fetch_cad("dtmb5415", spec)
    T_raw = bcb.tessellate(cad_path, spec["sew_tol"], spec["deflection"])
    T_body = bcb.to_body_frame(T_raw, spec)
    scale = target_lpp / spec["ref"]["lpp_m"]
    T_body = T_body * scale

    h_tbl = 0.014 * scale
    x_lo, x_hi = float(T_body[..., 0].min()), float(T_body[..., 0].max())
    z_lo, z_hi = float(T_body[..., 2].min()), float(T_body[..., 2].max())
    xs = np.linspace(x_lo, x_hi, max(24, int(round((x_hi - x_lo) / h_tbl))) + 1)
    zs = np.linspace(z_lo, z_hi, max(24, int(round((z_hi - z_lo) / h_tbl))) + 1)
    hb = bcb.sample_half_breadth(T_body, xs, zs)
    hb, _ = bcb.fill_holes(hb)

    # Flip X to HullWave convention (+x = bow, x=0 amidships)
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs_hw = (x_mid - xs)[::-1].copy()
    hb_hw = hb[::-1, :].copy()
    hull = OffsetHull(xs_hw, zs, hb_hw)
    tris = vhs.make_offset_hull_tris(xs_hw, zs, hb_hw, x_shift=0.0, stride_x=6, stride_z=2)
    brick = bake_two_level_brick(hull, h=h_brick_rel * target_lpp, coarse_factor=4)
    return hull, brick, tris, xs_hw, zs, hb_hw


def _extract_decay_metrics(ts: np.ndarray, phis_deg: np.ndarray, n_hc_max: int = 5):
    ext = [(float(ts[0]), abs(float(phis_deg[0])))]
    for i in range(1, len(phis_deg) - 1):
        if (phis_deg[i] > phis_deg[i - 1] and phis_deg[i] >= phis_deg[i + 1]) or (
            phis_deg[i] < phis_deg[i - 1] and phis_deg[i] <= phis_deg[i + 1]
        ):
            if abs(phis_deg[i]) > 0.25 and (ts[i] - ext[-1][0]) > 0.25:
                ext.append((float(ts[i]), abs(float(phis_deg[i]))))
    decs = [math.log(ext[j][1] / ext[j + 1][1]) for j in range(min(n_hc_max, len(ext) - 1))]
    if len(ext) >= 3:
        t_phi = 2.0 * (ext[min(len(ext) - 1, 4)][0] - ext[0][0]) / min(len(ext) - 1, 4)
    else:
        t_phi = float("nan")
    return t_phi, (float(np.mean(decs)) if decs else 0.0), ext[:6]


def run_dtmb5415_roll_decay_benchmark(lib) -> dict:
    print("\n=== GPU Benchmark 2: DTMB 5415 / 5512 6-DOF Roll Decay (Potential Flow + Kato/Ikeda vs EFD) ===")
    with open(os.path.join(ROOT, "validation", "literature", "dtmb5415_roll_decay_pmm.json"), encoding="utf-8") as fh:
        dtmb = json.load(fh)
    strath = dtmb["dtmb5415_strathclyde_roll_decay_bare_zero_speed"]
    iihr_arch = dtmb["dtmb5512_iihr_advancing_full_archive"]
    iihr_p = dtmb["dtmb5512_iihr_roll_decay_bilge_keels"]

    # Build DTMB 5512 (Lpp = 3.048 m, 1:46.6 scale) — covers BOTH zero-speed bare hull (Froude-equivalent
    # to Strathclyde 1:51) AND advancing BH/BK across speed (Fr = 0.069, 0.138)!
    Lpp = float(iihr_p["Lpp_m"])   # 3.048 m
    Bwl = float(iihr_p["B_m"])     # 0.409 m
    T_draft = float(iihr_p["T_m"]) # 0.132 m
    Cb = float(iihr_p["Cb"])       # 0.506
    GM = float(iihr_p["GM_m"])     # 0.043 m
    S_wet = float(iihr_p["S_m2"])  # 1.459 m^2
    V_ref = float(iihr_p["Vol_m3"])  # 0.083 m^3
    mass = vhs.RHO * V_ref
    Cm = 0.82

    t0_b = time.perf_counter()
    hull, brick, tris, xs_hw, zs, hb_hw = _build_dtmb5415_scaled(Lpp, h_brick_rel=0.0065)
    print(f"  Built DTMB 5512 (Lpp={Lpp:.3f} m) brick + {len(tris)} tris in {time.perf_counter() - t0_b:.1f}s")

    # Compute exact calm-water hydrostatics + LCB + KM from GPU clipping
    x_h = np.linspace(-2.2, 2.2, 41, dtype=np.float32)
    y_h = np.linspace(-0.6, 0.6, 21, dtype=np.float32)
    eta0 = np.zeros((41, 21), dtype=np.float32)
    xG0 = np.zeros(3, dtype=np.float64); piv0 = np.zeros(3, dtype=np.float64)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hyd = np.zeros(11, dtype=np.float64)
    lib.hw_surf_unit_clip_hyd(
        len(tris), 41, 21,
        tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vhs.RHO, vhs.GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    V_mesh = float(hyd[6])
    mass_mesh = vhs.RHO * V_mesh
    LCB = float(-hyd[4] / max(hyd[2], 1e-12))
    # Measure exact calm-water C44 about z=0 via tiny heel dphi=0.01 rad -> KM_above_WL = C44 / (rho*g*V)
    dphi = 0.01
    q_hp = np.array([math.cos(0.5 * dphi), math.sin(0.5 * dphi), 0.0, 0.0], dtype=np.float64)
    hyd_p = np.zeros(11, dtype=np.float64)
    lib.hw_surf_unit_clip_hyd(
        len(tris), 41, 21,
        tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_hp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vhs.RHO, vhs.GRAV, None, hyd_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    km_above_wl = float((-hyd_p[3] / dphi) / (vhs.RHO * vhs.GRAV * V_mesh))
    # Place CG so GM == 0.043 m exactly (zG = KM_above_WL - GM; OG = -zG downward positive)
    zG = km_above_wl - GM
    og = -zG
    k_xx_dry = float(iihr_p["k_xx_m"])  # 0.158 m
    Ib = np.diag([mass_mesh * (k_xx_dry ** 2), mass_mesh * (0.25 * Lpp) ** 2, mass_mesh * (0.25 * Lpp) ** 2])
    print(f"  Mesh hydrostatics: V={V_mesh:.4f} m^3 (ref {V_ref:.3f}), LCB={LCB:+.4f} m, KM_wl={km_above_wl:+.4f} m -> zG={zG:+.4f} m (OG={og:+.4f} m, GM={GM:.3f} m)")

    # Extract actual bare-hull sections directly from the 3D DTMB 5512 triangle mesh!
    secs = rd.extract_sections_from_tris(tris, n_stations=81, z_wl=0.0)
    print(f"  Extracted {len(secs)} immersed cross-sections directly from DTMB 5512 CAD mesh for Ikeda sectional eddy integral")

    # Domain grid & radiation sponge
    x = stretched_nodes(-4.0, 4.0, 0.080, core=(-1.75, 1.75), ratio=1.15)
    y = stretched_nodes(-2.6, 2.6, 0.055, core=(-0.45, 0.45), ratio=1.16)
    sig = sigma_nodes_stretched(21, 1.08)
    h_d = 1.6
    nu = _radial_sponge(x, y, r_in=1.9, r_out=3.8, nu_max=2.5)
    print(f"  Grid: {len(x)}x{len(y)}x{len(sig)} ({len(x)*len(y)*len(sig)//1000}k nodes)", flush=True)

    omega_nom = 2.0 * math.pi / 1.58
    phi0_deg = 10.0
    phi0 = math.radians(phi0_deg)
    q0 = (math.cos(0.5 * phi0), math.sin(0.5 * phi0), 0.0, 0.0)
    dt = 0.025
    n_steps = 160  # 4.0 s (~2.5 full roll periods, 5 half-cycles)
    ledger = rd.RollForceLedger("potential_flow", "ikeda_kato", include_ikeda_wave_term=False)

    # Bilge keel nominal dimensions for DTMB 5512 (length ~30% Lpp = 0.914 m, span ~2.5% B = 0.010 m)
    l_bk = 0.914
    b_bk = 0.010

    efd_by_fr = {row["Fr"]: row for row in iihr_arch["bk_minus_bh_10deg_by_Fr"]}
    cases = [
        ("Fr=0.000 BH pot_only",    0.000, False, False),
        ("Fr=0.000 BH +Kato/Ikeda", 0.000, True,  False),
        ("Fr=0.069 BH +Kato/Ikeda", 0.069, True,  False),
        ("Fr=0.069 BK +Kato/Ikeda", 0.069, True,  True),
        ("Fr=0.138 BH +Kato/Ikeda", 0.138, True,  False),
        ("Fr=0.138 BK +Kato/Ikeda", 0.138, True,  True),
    ]

    summary = []
    for label, fr, use_visc, use_bk in cases:
        t_c0 = time.perf_counter()
        U = fr * math.sqrt(vhs.GRAV * Lpp)
        if use_visc:
            b_lin, b_quad, brk = rd.compute_hull_roll_damping(
                rho=vhs.RHO, nu=1.004e-6, omega=omega_nom,
                lpp=Lpp, beam=Bwl, draft=T_draft, cb=Cb, cm=Cm, og=og,
                s_wet=S_wet, sections=secs, u_fwd=U,
                b_bk=(b_bk if use_bk else 0.0), l_bk=(l_bk if use_bk else 0.0),
                phi_ref=phi0, ledger=ledger,
            )
        else:
            b_lin, b_quad, brk = 0.0, 0.0, {}

        sim = vhs.MetalSurfaceCoupledSolver(
            lib, x, y, sig, h_d, nu, brick, tris,
            mass=mass_mesh, Ib=Ib, dof_mode=[1, 1, 0, 0, 1, 1],  # free heave + roll (matches IIHR roll-decay rig)
            xG0=(LCB, 0.0, zG), pivot=(LCB, 0.0, zG), q0=q0,
            use_surface_wls=True,
        )
        if use_visc:
            sim.set_roll_damping(b_lin, b_quad, ledger=ledger)

        phis = [phi0_deg]
        ts = [0.0]
        for k in range(n_steps):
            sim.step(dt, k * dt, U=U)
            _, q, _, _ = sim.get_state()
            phis.append(math.degrees(2.0 * math.atan2(q[1], q[0])))
            ts.append((k + 1) * dt)
        sim.close()

        t_phi, dec, ext = _extract_decay_metrics(np.asarray(ts), np.asarray(phis))
        wall = time.perf_counter() - t_c0
        efd_str = ""
        if fr in efd_by_fr:
            er = efd_by_fr[fr]
            efd_dec = er["BK_hc_log_dec"] if use_bk else er["BH_hc_log_dec"]
            efd_t = er["BK_T_phi_s"] if use_bk else er["BH_T_phi_s"]
            efd_str = f" | EFD dec={efd_dec:.4f}, T_phi={efd_t:.3f}s"
        else:
            # Froude-scale Strathclyde 1:51 T_phi = 1.3699 s -> 1:46.6 scale = 1.3699 * sqrt(51/46.6) = 1.433 s
            t_strath_sc = float(strath["T_phi_measured_table4_s"]) * math.sqrt(51.0 / 46.6)
            efd_str = f" | Strathclyde Froude-scaled T_phi~{t_strath_sc:.3f}s"
        ext_s = ", ".join(f"{a:.2f}@{t:.2f}s" for t, a in ext[:4])
        print(f"  [{label:24s}] T_phi={t_phi:.3f}s  dec={dec:.4f}  (b_lin={b_lin:.4f}, b_q={b_quad:.4f}){efd_str}  [{wall:.1f}s]", flush=True)
        print(f"      extrema: [{ext_s}]", flush=True)
        summary.append({
            "label": label, "Fr": fr, "U_m_s": U, "use_visc": use_visc, "use_bk": use_bk,
            "b_lin": b_lin, "b_quad": b_quad, "T_phi_s": t_phi, "mean_hc_log_dec": dec,
        })
    return {"cases": summary}


def _relaxation_coeff(x: np.ndarray, y: np.ndarray, nu_max: float = 10.0,
                      xmin: float = 2.4, xmax: float = 2.4, ymin: float = 1.4, ymax: float = 1.4) -> np.ndarray:
    """Smooth polynomial sponge matching `validate_hullwave_seakeeping.relaxation_coeff`."""
    X, Y = np.meshgrid(x, y, indexing="ij")
    s_xm = np.clip((x[0] + xmin - X) / max(xmin, 1e-6), 0.0, 1.0)
    s_xp = np.clip((X - (x[-1] - xmax)) / max(xmax, 1e-6), 0.0, 1.0)
    s_ym = np.clip((y[0] + ymin - Y) / max(ymin, 1e-6), 0.0, 1.0)
    s_yp = np.clip((Y - (y[-1] - ymax)) / max(ymax, 1e-6), 0.0, 1.0)
    s = np.maximum(np.maximum(s_xm, s_xp), np.maximum(s_ym, s_yp))
    return nu_max * (s ** 2) * (3.0 - 2.0 * s)


def _quat_to_pitch(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    return math.asin(sinp)


def run_dsyhs_raw_benchmark(lib) -> dict:
    """GPU Benchmark 3: DSYHS Sysser01 vs Sysser16 Head-Sea Added Resistance at Fn = 0.25
    compared against TU Delft RAW polynomial reference curves (`validation/literature/dsyhs_raw_added_resistance.json`)."""
    print("\n=== GPU Benchmark 3: DSYHS Sysser01 vs Sysser16 Added Resistance (Fn=0.25, Head Seas) ===", flush=True)
    with open(os.path.join(ROOT, "validation", "literature", "dsyhs_raw_added_resistance.json"), encoding="utf-8") as fh:
        dsyhs = json.load(fh)

    Lwl = 1.600
    Fn = 0.25
    U = Fn * math.sqrt(vhs.GRAV * Lwl)
    h_d = 2.00
    amp = 0.014  # 14 mm linear head wave (amp/L=0.0087, <11% Tc, clean SNR above Fn=0.25 calm drag)
    raw_scale = vhs.RHO * vhs.GRAV * Lwl * (amp ** 2)
    sweep_lams = (1.5,)

    x = stretched_nodes(-4.4, 4.2, 0.052, core=(-1.05, 1.05), ratio=1.15)
    y = stretched_nodes(-2.3, 2.3, 0.052, core=(-0.45, 0.45), ratio=1.15)
    sig = sigma_nodes_stretched(17, 1.15)
    nu = _relaxation_coeff(x, y, nu_max=10.0, xmin=2.1, xmax=2.1, ymin=1.15, ymax=1.15)
    print(f"  Grid: {len(x)}x{len(y)}x{len(sig)} ({len(x)*len(y)*len(sig)//1000}k nodes), U={U:.3f} m/s (Fn={Fn:.2f}), A={amp*1e3:.0f} mm", flush=True)

    out_all = {}
    for brick_key, json_key in (("dsyhs_sysser01", "Sysser01"), ("dsyhs_sysser16", "Sysser16")):
        ref_hull = dsyhs["baked_brick_reference_curves"][json_key]
        ref_pts = {round(float(p[0]), 2): float(p[1]) for p in ref_hull["curves_Raw_over_rho_g_Lwl_za2"]["Fn_0.25"]["beta_180deg"]}
        spec = bcb.HULLS[brick_key]
        t_b0 = time.perf_counter()
        cad_path, _ = bcb.fetch_cad(brick_key, spec)
        T_raw = bcb.tessellate(cad_path, spec["sew_tol"], spec["deflection"])
        T_body = bcb.to_body_frame(T_raw, spec)
        h_tbl = 0.010
        x_lo, x_hi = float(T_body[..., 0].min()), float(T_body[..., 0].max())
        z_lo, z_hi = float(T_body[..., 2].min()), float(T_body[..., 2].max())
        xs = np.linspace(x_lo, x_hi, max(24, int(round((x_hi - x_lo) / h_tbl))) + 1)
        zs = np.linspace(z_lo, z_hi, max(24, int(round((z_hi - z_lo) / h_tbl))) + 1)
        hb = bcb.sample_half_breadth(T_body, xs, zs)
        hb, _ = bcb.fill_holes(hb)
        x_mid = 0.5 * (xs[0] + xs[-1])
        xs_hw = (x_mid - xs)[::-1].copy()
        hb_hw = hb[::-1, :].copy()
        hull = OffsetHull(xs_hw, zs, hb_hw)
        tris = vhs.make_offset_hull_tris(xs_hw, zs, hb_hw, x_shift=0.0, stride_x=6, stride_z=2)
        brick = bake_two_level_brick(hull, h=0.012, coarse_factor=4)

        # GPU calm-water hydrostatics for exact mass & LCB
        x_h = np.linspace(-1.5, 1.5, 41, dtype=np.float32)
        y_h = np.linspace(-0.5, 0.5, 21, dtype=np.float32)
        eta0 = np.zeros((41, 21), dtype=np.float32)
        xG0 = np.zeros(3, dtype=np.float64); piv0 = np.zeros(3, dtype=np.float64)
        q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        hyd = np.zeros(11, dtype=np.float64)
        lib.hw_surf_unit_clip_hyd(
            len(tris), 41, 21,
            tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            eta0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xG0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            vhs.RHO, vhs.GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        V_mesh = float(hyd[6])
        mass = vhs.RHO * V_mesh
        LCB = float(-hyd[4] / max(hyd[2], 1e-12))
        zG = 0.0
        k_yy = 0.25 * Lwl
        Ib = np.diag([mass * (0.35 * ref_hull["Bwl_m"]) ** 2, mass * k_yy * k_yy, mass * k_yy * k_yy])
        print(f"\n  --- {json_key} (V={V_mesh:.5f} m^3 vs ref {ref_hull['Volc_m3']:.5f}, LCB={LCB:+.4f} m, {len(tris)} tris, {time.perf_counter()-t_b0:.1f}s) ---", flush=True)

        # 1. Matched-window calm-water baseline over [0, 4.0 s] (Fn=0.25 Kelvin wake settles quickly)
        dt_c = 0.022
        n_c = int(round(4.0 / dt_c))
        sim_c = vhs.MetalSurfaceCoupledSolver(
            lib, x, y, sig, h_d, nu, brick, tris,
            mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 1, 0, 1],
            xG0=(LCB, 0.0, zG), pivot=(LCB, 0.0, zG), use_surface_wls=True,
        )
        t_c0 = time.perf_counter()
        ts_c, rc_vals = [], []
        for step in range(n_c):
            t_now = step * dt_c
            sim_c.step(dt_c, t_now, U=U, Udot=0.0, s_frame=U * t_now)
            f_tot_c = sim_c.get_total_fluid_force()
            ts_c.append((step + 1) * dt_c)
            rc_vals.append(-float(f_tot_c[0]))
        _, _, _, st_c = sim_c.get_diag()
        sim_c.close()
        ts_c_a = np.asarray(ts_c)
        rc_a = np.asarray(rc_vals)
        print(f"  Calm baseline (0..4.0s, {time.perf_counter()-t_c0:.1f}s, WLS {st_c[1]}/{st_c[0]}): R_calm[2.4..4.0s]={float(np.mean(rc_a[ts_c_a>=2.4])):+.3f} N", flush=True)

        # 2. Head-sea wavelength sweep (matching Test 8.8 wave-ramp & matched-window subtraction)
        hull_res = []
        for lam_L in sweep_lams:
            lam = lam_L * Lwl
            k_w = 2.0 * math.pi / lam
            om0 = math.sqrt(vhs.GRAV * k_w * math.tanh(k_w * h_d))
            om_e = om0 + k_w * U
            T_e = 2.0 * math.pi / om_e
            dt = min(0.022, T_e / 30.0)
            t_target = min(3.96, 4.8 * T_e)
            n_steps = int(round(t_target / dt))
            sim = vhs.MetalSurfaceCoupledSolver(
                lib, x, y, sig, h_d, nu, brick, tris,
                mass=mass, Ib=Ib, dof_mode=[1, 1, 0, 1, 0, 1],
                xG0=(LCB, 0.0, zG), pivot=(LCB, 0.0, zG), use_surface_wls=True,
            )
            sim.set_wave(amp=amp, k=k_w, omega=om0, beta=math.pi, phase=0.0, t_wave=0.0, fade_dur=1.0 * T_e)
            sim.superpose_wave(0.0, 0.0)
            t_s0 = time.perf_counter()
            ts, zs_h, ths, rs = [], [], [], []
            for step in range(n_steps):
                t_now = step * dt
                sim.step(dt, t_now, U=U, Udot=0.0, s_frame=U * t_now)
                xG, q, _, _ = sim.get_state()
                f_tot = sim.get_total_fluid_force()
                ts.append((step + 1) * dt)
                zs_h.append(xG[2] - zG)
                ths.append(_quat_to_pitch(q))
                rs.append(-float(f_tot[0]))
            _, _, _, st = sim.get_diag()
            sim.close()
            ts_a = np.asarray(ts)
            t_w0 = float(ts_a[-1] - 2.0 * T_e)
            t_w1 = float(ts_a[-1])
            mask = ts_a >= t_w0
            M = np.column_stack([np.ones(np.sum(mask)), np.cos(om_e * ts_a[mask]), np.sin(om_e * ts_a[mask])])
            cz, *_ = np.linalg.lstsq(M, np.asarray(zs_h)[mask], rcond=None)
            ct, *_ = np.linalg.lstsq(M, np.asarray(ths)[mask], rcond=None)
            cr, *_ = np.linalg.lstsq(M, np.asarray(rs)[mask], rcond=None)
            rao_h = math.hypot(cz[1], cz[2]) / amp
            rao_p = math.hypot(ct[1], ct[2]) / (k_w * amp)
            c_mask = (ts_c_a >= t_w0) & (ts_c_a <= t_w1)
            r_calm_w = float(np.mean(rc_a[c_mask]))
            r_aw = float(cr[0]) - r_calm_w
            raw_nd = r_aw / raw_scale
            raw_ref = ref_pts[lam_L]
            err_pct = (raw_nd - raw_ref) / raw_ref * 100.0
            print(
                f"    lam/Lwl={lam_L:.1f}: z/A={rao_h:.3f}, th/kA={rao_p:.3f}, "
                f"R_aw={r_aw:+.3f} N (calm={r_calm_w:+.2f}) -> Raw_nd={raw_nd:.4f} (TU Delft {raw_ref:.4f}, {err_pct:+5.1f}%) "
                f"[{time.perf_counter()-t_s0:.1f}s, WLS {st[1]}/{st[0]}]",
                flush=True,
            )
            hull_res.append({
                "lam_over_Lwl": lam_L, "heave_rao": rao_h, "pitch_rao": rao_p,
                "R_aw_N": r_aw, "Raw_nd_gpu": raw_nd, "Raw_nd_dsyhs": raw_ref, "err_pct": err_pct,
            })
        out_all[json_key] = hull_res
    return out_all


def run_irreg_roll_benchmark(lib) -> dict:
    """GPU Benchmark 4: 6-DOF DTMB 5512 Resonant Roll in Equal-Energy CDF-Median JONSWAP
    ACE Southern Ocean Median Sea State (q=0.50 @ 1:46.6: Hs=41.8mm, Tp=1.471s, stern-quartering
    beta=65 deg at Fr=0.069 -> encounter peak right on roll resonance T_phi ~ 1.66 s).
    Compares potential-flow only vs BH+Kato/Ikeda vs BK+Kato/Ikeda."""
    print("\n=== GPU Benchmark 4: 6-DOF DTMB 5512 in ACE Southern Ocean Equal-Energy JONSWAP (Resonant Roll) ===", flush=True)
    with open(os.path.join(ROOT, "validation", "literature", "dtmb5415_roll_decay_pmm.json"), encoding="utf-8") as fh:
        dtmb = json.load(fh)
    iihr_p = dtmb["dtmb5512_iihr_roll_decay_bilge_keels"]

    Lpp = float(iihr_p["Lpp_m"])
    Bwl = float(iihr_p["B_m"])
    T_draft = float(iihr_p["T_m"])
    Cb = float(iihr_p["Cb"])
    GM = float(iihr_p["GM_m"])
    S_wet = float(iihr_p["S_m2"])
    Cm = 0.82
    Fr = 0.069
    U = Fr * math.sqrt(vhs.GRAV * Lpp)
    h_d = 1.6

    t0_b = time.perf_counter()
    _, brick, tris, _, _, _ = _build_dtmb5415_scaled(Lpp, h_brick_rel=0.0065)
    x_h = np.linspace(-2.2, 2.2, 41, dtype=np.float32)
    y_h = np.linspace(-0.6, 0.6, 21, dtype=np.float32)
    eta0 = np.zeros((41, 21), dtype=np.float32)
    xG0 = np.zeros(3, dtype=np.float64); piv0 = np.zeros(3, dtype=np.float64)
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hyd = np.zeros(11, dtype=np.float64)
    lib.hw_surf_unit_clip_hyd(
        len(tris), 41, 21,
        tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_id.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vhs.RHO, vhs.GRAV, None, hyd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    V_mesh = float(hyd[6])
    mass_mesh = vhs.RHO * V_mesh
    LCB = float(-hyd[4] / max(hyd[2], 1e-12))
    dphi = 0.01
    q_hp = np.array([math.cos(0.5 * dphi), math.sin(0.5 * dphi), 0.0, 0.0], dtype=np.float64)
    hyd_p = np.zeros(11, dtype=np.float64)
    lib.hw_surf_unit_clip_hyd(
        len(tris), 41, 21,
        tris.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        eta0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y_h.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xG0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        piv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q_hp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vhs.RHO, vhs.GRAV, None, hyd_p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    km_above_wl = float((-hyd_p[3] / dphi) / (vhs.RHO * vhs.GRAV * V_mesh))
    zG = km_above_wl - GM
    og = -zG
    k_xx_dry = float(iihr_p["k_xx_m"])
    Ib = np.diag([mass_mesh * (k_xx_dry ** 2), mass_mesh * (0.25 * Lpp) ** 2, mass_mesh * (0.25 * Lpp) ** 2])
    secs = rd.extract_sections_from_tris(tris, n_stations=81, z_wl=0.0)

    # ACE Southern Ocean median sea state (q=0.50 @ 1:46.6) in stern-quartering seas (beta=65 deg)
    sea = isea.synthesize_ace_preset(
        0.50, h=h_d, u_inf=U, beta_deg=65.0, froude_scale=46.6,
        k_comp=24, gamma=3.3, seed=7, discretization="equal_energy",
    )
    print(f"  ACE q=0.50 @ 1:46.6 (equal_energy, 24 comps): Hs={sea['hs']*1e3:.1f} mm (disc {sea['hs_discrete']*1e3:.1f} mm), "
          f"Tp={sea['tp']:.3f} s, beta=65 deg, U={U:.3f} m/s, peak_dw/fwhm={sea['peak_dw_over_fwhm']:.3f} [{time.perf_counter()-t0_b:.1f}s]", flush=True)

    x = stretched_nodes(-4.8, 4.8, 0.085, core=(-1.75, 1.75), ratio=1.15)
    y = stretched_nodes(-3.4, 3.4, 0.075, core=(-0.55, 0.55), ratio=1.16)
    sig = sigma_nodes_stretched(17, 1.12)
    nu = _relaxation_coeff(x, y, nu_max=8.0, xmin=2.2, xmax=2.2, ymin=1.8, ymax=1.8)
    print(f"  Grid: {len(x)}x{len(y)}x{len(sig)} ({len(x)*len(y)*len(sig)//1000}k nodes)", flush=True)

    omega_nom = 2.0 * math.pi / 1.66
    ledger = rd.RollForceLedger("potential_flow", "ikeda_kato", include_ikeda_wave_term=False)
    dt = 0.032
    n_steps = 200  # 6.4 s (~4 encounter wave periods; measure over last 4.4 s after 2.0 s ramp/transient)
    q0 = (1.0, 0.0, 0.0, 0.0)
    results = []
    for label, use_visc, use_bk in (
        ("pot_only (B_W only)",   False, False),
        ("BH + Kato/Ikeda",       True,  False),
        ("BK + Kato/Ikeda",       True,  True),
    ):
        t_c0 = time.perf_counter()
        if use_visc:
            b_lin, b_quad, _ = rd.compute_hull_roll_damping(
                rho=vhs.RHO, nu=1.004e-6, omega=omega_nom,
                lpp=Lpp, beam=Bwl, draft=T_draft, cb=Cb, cm=Cm, og=og,
                s_wet=S_wet, sections=secs, u_fwd=U,
                b_bk=(0.010 if use_bk else 0.0), l_bk=(0.914 if use_bk else 0.0),
                phi_ref=math.radians(8.0), ledger=ledger,
            )
        else:
            b_lin, b_quad = 0.0, 0.0

        sim = vhs.MetalSurfaceCoupledSolver(
            lib, x, y, sig, h_d, nu, brick, tris,
            mass=mass_mesh, Ib=Ib, dof_mode=[1, 1, 0, 0, 0, 1],  # free heave + roll + pitch
            xG0=(LCB, 0.0, zG), pivot=(LCB, 0.0, zG), q0=q0,
            use_surface_wls=True,
        )
        sim.set_jonswap_sea(sea, t_wave=0.0, fade_dur=1.5)
        sim.superpose_wave(0.0, 0.0)
        if use_visc:
            sim.set_roll_damping(b_lin, b_quad, ledger=ledger)

        ts, phis, zs_h, ths = [], [], [], []
        for k in range(n_steps):
            t_now = k * dt
            sim.step(dt, t_now, U=U, Udot=0.0, s_frame=U * t_now)
            xG, q, _, _ = sim.get_state()
            w, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            roll = math.atan2(2.0 * (w * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
            ts.append((k + 1) * dt)
            phis.append(math.degrees(roll))
            zs_h.append((xG[2] - zG) * 1e3)
            ths.append(math.degrees(_quat_to_pitch(q)))
        _, _, _, st = sim.get_diag()
        sim.close()

        ts_a = np.asarray(ts)
        ph_a = np.asarray(phis)
        m = ts_a >= 2.0
        phi_rms = float(np.sqrt(np.mean(ph_a[m] ** 2)))
        phi_max = float(np.max(np.abs(ph_a[m])))
        z_rms = float(np.sqrt(np.mean(np.asarray(zs_h)[m] ** 2)))
        th_rms = float(np.sqrt(np.mean(np.asarray(ths)[m] ** 2)))
        wall = time.perf_counter() - t_c0
        print(f"  [{label:20s}] roll_rms={phi_rms:5.2f} deg, roll_max={phi_max:5.2f} deg, "
              f"heave_rms={z_rms:4.1f} mm, pitch_rms={th_rms:4.2f} deg (b_lin={b_lin:.3f}, b_q={b_quad:.3f}) "
              f"[{wall:.1f}s, WLS {st[1]}/{st[0]}]", flush=True)
        results.append({
            "label": label, "roll_rms_deg": phi_rms, "roll_max_deg": phi_max,
            "heave_rms_mm": z_rms, "pitch_rms_deg": th_rms, "b_lin": b_lin, "b_quad": b_quad,
        })
    return {"cases": results}


def _check_gates(hulme_res=None, dtmb_res=None, dsyhs_res=None, irreg_res=None) -> list[str]:
    """Enforce recorded acceptance gates from `validation/baselines.json`."""
    with open(os.path.join(ROOT, "validation", "baselines.json"), encoding="utf-8") as fh:
        base = json.load(fh).get("hullwave_radiation_and_roll_damping_gpu", {})
    failures = []
    if hulme_res is not None:
        g = base.get("hulme_1982_hemisphere", {}).get("gates", {})
        inf_a33_max = float(g.get("inf_a33_rel_max", 0.02))
        inf_a11_max = float(g.get("inf_a11_rel_max", 0.05))
        ff_a_max = float(g.get("finite_freq_a_rel_max", 0.12))
        ff_b_max = float(g.get("finite_freq_b_rel_max", 0.10))
        a33_inf = float(hulme_res["inf"]["a33"])
        a11_inf = float(hulme_res["inf"]["a11"])
        if abs(a33_inf - 0.5000) / 0.5000 > inf_a33_max:
            failures.append(f"Hulme inf heave A33={a33_inf:.4f} exceeds {inf_a33_max*100:.1f}% gate")
        if abs(a11_inf - 0.2732) / 0.2732 > inf_a11_max:
            failures.append(f"Hulme inf surge A11={a11_inf:.4f} exceeds {inf_a11_max*100:.1f}% gate")
        for mode in ("heave", "surge"):
            for row in hulme_res[mode]:
                if abs(row["A_err_pct"]) / 100.0 > ff_a_max:
                    failures.append(f"Hulme {mode} k0R={row['k0_R']} A err={row['A_err_pct']:+.2f}% > {ff_a_max*100:.1f}%")
                if abs(row["B_err_pct"]) / 100.0 > ff_b_max:
                    failures.append(f"Hulme {mode} k0R={row['k0_R']} B err={row['B_err_pct']:+.2f}% > {ff_b_max*100:.1f}%")
    if dtmb_res is not None:
        by_lbl = {r["label"]: r for r in dtmb_res["cases"]}
        if by_lbl["Fr=0.000 BH +Kato/Ikeda"]["mean_hc_log_dec"] <= 2.5 * by_lbl["Fr=0.000 BH pot_only"]["mean_hc_log_dec"]:
            failures.append("DTMB 5512 Fr=0 +Kato/Ikeda did not raise decrement > 2.5x over pot_only")
        if by_lbl["Fr=0.069 BK +Kato/Ikeda"]["mean_hc_log_dec"] <= by_lbl["Fr=0.069 BH +Kato/Ikeda"]["mean_hc_log_dec"]:
            failures.append("DTMB 5512 Fr=0.069 BK decrement did not exceed BH")
        if by_lbl["Fr=0.138 BK +Kato/Ikeda"]["mean_hc_log_dec"] <= by_lbl["Fr=0.138 BH +Kato/Ikeda"]["mean_hc_log_dec"]:
            failures.append("DTMB 5512 Fr=0.138 BK decrement did not exceed BH")
    if dsyhs_res is not None:
        s01_raw = float(dsyhs_res["Sysser01"][0]["Raw_nd_gpu"])
        s16_raw = float(dsyhs_res["Sysser16"][0]["Raw_nd_gpu"])
        if s16_raw <= s01_raw:
            failures.append(f"DSYHS added resistance failed Sysser16 ({s16_raw:.4f}) > Sysser01 ({s01_raw:.4f}) ranking")
    if irreg_res is not None:
        cs = irreg_res["cases"]
        if not (cs[0]["roll_rms_deg"] > cs[1]["roll_rms_deg"] > cs[2]["roll_rms_deg"]):
            failures.append("ACE irregular roll RMS failed monotonic pot_only > BH > BK reduction")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=("hulme", "dtmb5415", "dsyhs", "irreg-roll", "all"), default="all")
    ap.add_argument("--lam-bin", default=None)
    ap.add_argument("--build-dir", default="/tmp/hw_surface_metal_cache")
    args = ap.parse_args()

    lam_bin = find_lam_bin(args.lam_bin)
    print(f"Using lam compiler: {lam_bin}", flush=True)
    os.makedirs(args.build_dir, exist_ok=True)
    lib = vhs.build_metal_surface_lib(lam_bin, args.build_dir)
    hulme_res = run_hulme_benchmark(lib) if args.only in ("hulme", "all") else None
    dtmb_res = run_dtmb5415_roll_decay_benchmark(lib) if args.only in ("dtmb5415", "all") else None
    dsyhs_res = run_dsyhs_raw_benchmark(lib) if args.only in ("dsyhs", "all") else None
    irreg_res = run_irreg_roll_benchmark(lib) if args.only in ("irreg-roll", "all") else None

    failures = _check_gates(hulme_res, dtmb_res, dsyhs_res, irreg_res)
    if failures:
        print("\nGATE FAILURES:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("\nALL BENCHMARK GATES PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
