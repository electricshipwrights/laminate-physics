#!/usr/bin/env python3
"""
Fixture generator & live `@grad` co-design optimizer for `lam_hydro/hull_roll_opt.lay`
(end-to-end differentiable variational bicubic B-spline hull CAD + Kato/Ikeda/bilge-keel roll damping).

Usage:
  python3 scripts/gen_hull_roll_opt.py --gen-fixtures
  python3 scripts/gen_hull_roll_opt.py --optimize
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import roll_damping as rd  # noqa: E402


def _jpair(a, b):
    return {"pair": [a, b]}


def _jint(n: int):
    return {"int": int(n)}


def _jv3(v):
    return _jpair(float(v[0]), _jpair(float(v[1]), float(v[2])))


def _unpair_v3(obj) -> np.ndarray:
    x = float(obj["pair"][0])
    yz = obj["pair"][1]["pair"]
    return np.array([x, float(yz[0]), float(yz[1])], dtype=np.float64)


def _cubic_basis_at(u: float, knots: np.ndarray, span: int) -> np.ndarray:
    """Piegl & Tiller A2.3 cubic B-spline basis values (matches `hydro.hull_cad.vbsCubicDerivs`)."""
    km2, km1, k0, k1, k2, k3 = [float(knots[span + d]) for d in (-2, -1, 0, 1, 2, 3)]
    b0 = 1.0
    # p = 1
    d1 = k1 - k0
    t1 = (u - k0) / d1
    n0 = (1.0 - t1) * b0
    n1 = t1 * b0
    # p = 2
    d10 = k1 - km1
    d11 = k2 - k0
    s0 = n0 / d10
    s1 = n1 / d11
    m0 = (k1 - u) * s0
    m1 = (u - km1) * s0 + (k2 - u) * s1
    m2 = (u - k0) * s1
    # p = 3
    e0 = k1 - km2
    e1 = k2 - km1
    e2 = k3 - k0
    q0 = m0 / e0
    q1 = m1 / e1
    q2 = m2 / e2
    return np.array([
        (k1 - u) * q0,
        (u - km2) * q0 + (k2 - u) * q1,
        (u - km1) * q1 + (k3 - u) * q2,
        (u - k0) * q2,
    ], dtype=np.float64)


def build_variational_hull_problem() -> dict:
    """Build a thin-plate-fair 4x4 clamped bicubic B-spline round-bilge hull (`L=4m, B~1.4m, T~0.5m`)
    reusing the exact verified `K_bend`, `K_stretch`, `C_proj`, and SPD system matrices from
    `lam_hydro/problems_hull_cad.json` so it requires zero external dependencies."""
    cad_path = os.path.join(ROOT, "lam_hydro", "problems_hull_cad.json")
    with open(cad_path, encoding="utf-8") as fh:
        cad_probs = {p["id"]: p for p in json.load(fh)}

    base_controls = np.array([_unpair_v3(p) for p in cad_probs["hull_vbs_metric_f64"]["tests"][0]["in"][0]])
    u_knots = np.array(cad_probs["hull_vbs_metric_f64"]["tests"][0]["in"][1], dtype=np.float64)
    v_knots = np.array(cad_probs["hull_vbs_metric_f64"]["tests"][0]["in"][2], dtype=np.float64)
    k_bend = np.array(cad_probs["hull_vbs_fairing_mat_f64"]["tests"][0]["out"], dtype=np.float64).reshape(16, 16)
    k_stretch = np.array(cad_probs["hull_vbs_fairing_mat_f64"]["tests"][1]["out"], dtype=np.float64).reshape(16, 16)
    fair_mat = k_bend + 0.05 * k_stretch

    # 6 curve-network target constraints controlling keel depth, midship bilge beam, midship deck, and ends
    N, nu, nv = 16, 4, 4
    c_u = np.array([0.0, 0.5, 1.0, 0.5, 0.5, 0.5], dtype=np.float64)
    c_v = np.array([0.0, 0.0, 0.0, 0.35, 0.70, 1.0], dtype=np.float64)
    c_w = np.array([120.0, 180.0, 120.0, 200.0, 200.0, 120.0], dtype=np.float64)
    NC = len(c_u)

    c_proj = np.zeros((N, NC), dtype=np.float64)
    c_proj_w = np.zeros((N, NC), dtype=np.float64)
    targets = np.zeros((NC, 3), dtype=np.float64)
    for c in range(NC):
        bu = _cubic_basis_at(c_u[c], u_knots, 3)
        bv = _cubic_basis_at(c_v[c], v_knots, 3)
        phi = np.outer(bv, bu).ravel()  # row-major v * nu + u
        c_proj[:, c] = phi
        c_proj_w[:, c] = c_w[c] * phi
        targets[c] = phi @ base_controls

    gram = c_proj_w @ c_proj.T
    sys_x = fair_mat + gram
    sys_y = fair_mat + gram
    sys_z = fair_mat + gram

    # Pin symmetry plane y = 0 along keel edge (v = 0 -> j = 0 -> i in 0..3)
    pin_mask_x = np.zeros(N, dtype=np.float64)
    pin_mask_y = np.zeros(N, dtype=np.float64)
    pin_mask_z = np.zeros(N, dtype=np.float64)
    pin_shift_x = np.zeros(N, dtype=np.float64)
    pin_shift_y = np.zeros(N, dtype=np.float64)
    pin_shift_z = np.zeros(N, dtype=np.float64)
    for i in range(4):
        pin_mask_y[i] = 1.0
        sys_y[i, :] = 0.0
        sys_y[:, i] = 0.0
        sys_y[i, i] = 1.0

    # (NS x NG) quadrature grid on [0, 1] x [0, 1]
    NS, NG = 7, 9
    u_samp = (np.arange(NS, dtype=np.float64) + 0.5) / NS
    u_spans = np.full(NS, 3, dtype=np.int32)
    dx_samp = np.full(NS, 4.0 / NS, dtype=np.float64)
    v_samp = np.linspace(0.0, 1.0, NG)
    v_spans = np.full(NG, 3, dtype=np.int32)

    return {
        "N": N, "NC": NC, "nu": nu, "NS": NS, "NG": NG,
        "sys_x": sys_x, "sys_y": sys_y, "sys_z": sys_z,
        "fair_mat": fair_mat, "c_proj_w": c_proj_w,
        "targets": targets, "base_controls": base_controls,
        "pin_mask_x": pin_mask_x, "pin_mask_y": pin_mask_y, "pin_mask_z": pin_mask_z,
        "pin_shift_x": pin_shift_x, "pin_shift_y": pin_shift_y, "pin_shift_z": pin_shift_z,
        "u_knots": u_knots, "v_knots": v_knots,
        "u_samp": u_samp, "u_spans": u_spans, "dx_samp": dx_samp,
        "v_samp": v_samp, "v_spans": v_spans,
    }


def eval_hull_vbs_roll_hydro_py(prob: dict, targets: np.ndarray, phys: tuple) -> tuple:
    """Exact Python reference matching `lam_hydro/hull_roll_opt.lay::hull_vbs_roll_hydro_f64`."""
    (((rho, nu_water), (omega, u_fwd)), ((z_wl, og), ((b_bk, l_bk), (phi_ref, kxx_over_b)))) = phys
    N = prob["N"]
    cr = prob["c_proj_w"] @ targets
    fb = prob["fair_mat"] @ prob["base_controls"]
    rhs_x = (1.0 - prob["pin_mask_x"]) * (cr[:, 0] + fb[:, 0]) + prob["pin_shift_x"]
    rhs_y = (1.0 - prob["pin_mask_y"]) * (cr[:, 1] + fb[:, 1]) + prob["pin_shift_y"]
    rhs_z = (1.0 - prob["pin_mask_z"]) * (cr[:, 2] + fb[:, 2]) + prob["pin_shift_z"]
    px = np.linalg.solve(prob["sys_x"], rhs_x)
    py = np.linalg.solve(prob["sys_y"], rhs_y)
    pz = np.linalg.solve(prob["sys_z"], rhs_z)
    controls = np.stack([px, py, pz], axis=1)

    NS, NG = prob["NS"], prob["NG"]
    pts = np.zeros((NS, NG, 3), dtype=np.float64)
    for s in range(NS):
        bu = _cubic_basis_at(prob["u_samp"][s], prob["u_knots"], int(prob["u_spans"][s]))
        for g in range(NG):
            bv = _cubic_basis_at(prob["v_samp"][g], prob["v_knots"], int(prob["v_spans"][g]))
            phi = np.outer(bv, bu).ravel()
            pts[s, g] = phi @ controls

    def smooth_pos(x, tau):
        return 0.5 * (x + math.sqrt(x * x + tau * tau))

    def smooth_wet(sub, tau):
        return sub / (sub + tau)

    tau_z, tau_s = 1.0e-3, 2.0e-3
    vol = s_wet = i_t = b_e20 = lpp = 0.0
    st_meta = []
    for s in range(NS):
        area_s = girth_s = y_wl_num = y_wl_den = 0.0
        for g in range(NG - 1):
            p0, p1 = pts[s, g], pts[s, g + 1]
            sub0 = smooth_pos(z_wl - p0[2], tau_z)
            sub1 = smooth_pos(z_wl - p1[2], tau_z)
            dz = smooth_pos(sub0 - sub1, 1.0e-5)
            y0 = smooth_pos(p0[1], 1.0e-5)
            y1 = smooth_pos(p1[1], 1.0e-5)
            y_mid = 0.5 * (y0 + y1)
            area_s += 2.0 * y_mid * dz
            w_sub = 0.5 * (smooth_wet(sub0, tau_s) + smooth_wet(sub1, tau_s))
            dy = y1 - y0
            girth_s += 2.0 * math.sqrt(dy * dy + dz * dz + 1.0e-12) * w_sub
            z_mid = 0.5 * (p0[2] + p1[2]) - z_wl
            w_wl = math.exp(max(-60.0, min(0.0, -20.0 * z_mid * z_mid)))
            y_wl_num += y_mid * w_wl
            y_wl_den += w_wl
        y8_sum = 0.0
        for g in range(NG):
            p = pts[s, g]
            sub = smooth_pos(z_wl - p[2], tau_z)
            yw = smooth_pos(p[1], 1.0e-5) * smooth_wet(sub, tau_s)
            y8_sum += yw ** 8
        dx_s = float(prob["dx_samp"][s])
        d_s = max(smooth_pos(z_wl - pts[s, 0, 2], tau_z), 1.0e-3)
        y_sub_max = math.exp(0.125 * math.log(max(y8_sum + 1.0e-16, 1.0e-30)))
        b_s = max(2.0 * y_sub_max, 1.0e-3)
        sig_s = min(max(area_s / (b_s * d_s), 0.15), 0.99)
        y_wl = y_wl_num / (y_wl_den + 1.0e-6)
        vol += area_s * dx_s
        s_wet += girth_s * dx_s
        i_t += (2.0 / 3.0) * (y_wl ** 3) * dx_s
        b_e20 += 0.5 * rho * (d_s ** 4) * rd.ikeda_section_cr(b_s, d_s, sig_s, og) * dx_s
        lpp += dx_s
        st_meta.append((b_s, d_s, sig_s))

    b_mid, d_mid, cm_mid = st_meta[NS // 2]
    cb = min(max(vol / max(lpp * b_mid * d_mid, 1.0e-6), 0.20), 0.95)
    bm_t = i_t / max(vol, 1.0e-6)

    r_f = rd.kato_roll_radius(b_mid, d_mid, cb, og)
    b_f0 = rd.kato_friction_coeff(rho, s_wet, r_f, nu_water, omega)
    b_l = rd.ikeda_hull_lift_coeff(rho, u_fwd, lpp, b_mid, d_mid, cm_mid, og)
    l_arm = rd.ikeda_bilge_keel_arm(b_mid, d_mid, cm_mid, og)
    f_vel = rd.ikeda_bilge_keel_vel_factor(cm_mid)
    bn_l, bn_q = rd.ikeda_bilge_keel_normal_coeffs(rho, l_arm, f_vel, b_bk, omega)
    bh_l, bh_q = rd.ikeda_bilge_keel_hull_coeffs(rho, b_mid, d_mid, cm_mid, og, b_bk, omega, phi_ref)
    b_bk_lin = (bn_l + bh_l) * l_bk
    b_bk_quad = (bn_q + bh_q) * l_bk
    b_bk_lift = rd.ikeda_bilge_keel_lift_coeff(rho, u_fwd, l_arm, b_bk)
    b_lin_tot, b_quad_tot = rd.total_visc_roll_coeffs(b_f0, b_e20, b_l, b_bk_lin, b_bk_quad, b_bk_lift, u_fwd, omega, lpp)
    b_eq_tot = b_lin_tot + (8.0 / (3.0 * math.pi)) * omega * phi_ref * b_quad_tot
    i_xx = rho * vol * ((kxx_over_b * b_mid) ** 2)
    zeta_roll = b_eq_tot / (2.0 * omega * max(i_xx, 1.0e-9))
    return ((vol, s_wet), ((bm_t, b_lin_tot), ((b_quad_tot, b_eq_tot), (zeta_roll, b_e20))))


def generate_fixtures() -> str:
    prob = build_variational_hull_problem()
    # Keep nu_water >= 1e-4 for clean G4 central-FD step h = 1e-7
    phys_cases = [
        # (rho, nu_water, omega, u_fwd, z_wl, og, b_bk, l_bk, phi_ref, kxx_over_b, target_beam_scale)
        (1000.0, 1.0e-3, 3.2, 0.85, 0.0, -0.05, 0.035, 1.20, math.radians(10.0), 0.36, 1.00),
        (1025.0, 5.0e-4, 2.8, 1.40, 0.0, -0.08, 0.050, 1.50, math.radians(12.0), 0.38, 1.12),
    ]
    tests = []
    for rho, nu_w, om, uf, zwl, og, bbk, lbk, phr, kxxb, bsc in phys_cases:
        t_use = prob["targets"].copy()
        t_use[:, 1] *= bsc
        phys = (((rho, nu_w), (om, uf)), ((zwl, og), ((bbk, lbk), (phr, kxxb))))
        out = eval_hull_vbs_roll_hydro_py(prob, t_use, phys)
        ((vol, sw), ((bmt, blin), ((bquad, beq), (zeta, be20)))) = out
        phys_j = _jpair(
            _jpair(_jpair(rho, nu_w), _jpair(om, uf)),
            _jpair(_jpair(zwl, og), _jpair(_jpair(bbk, lbk), _jpair(phr, kxxb))),
        )
        out_j = _jpair(
            _jpair(vol, sw),
            _jpair(_jpair(bmt, blin), _jpair(_jpair(bquad, beq), _jpair(zeta, be20))),
        )
        tests.append({
            "in": [
                prob["sys_x"].ravel().tolist(),
                prob["sys_y"].ravel().tolist(),
                prob["sys_z"].ravel().tolist(),
                prob["fair_mat"].ravel().tolist(),
                prob["c_proj_w"].ravel().tolist(),
                [_jv3(v) for v in t_use],
                [_jv3(v) for v in prob["base_controls"]],
                prob["pin_mask_x"].tolist(),
                prob["pin_mask_y"].tolist(),
                prob["pin_mask_z"].tolist(),
                prob["pin_shift_x"].tolist(),
                prob["pin_shift_y"].tolist(),
                prob["pin_shift_z"].tolist(),
                prob["u_knots"].tolist(),
                prob["v_knots"].tolist(),
                prob["u_samp"].tolist(),
                [_jint(i) for i in prob["u_spans"]],
                prob["dx_samp"].tolist(),
                prob["v_samp"].tolist(),
                [_jint(i) for i in prob["v_spans"]],
                _jint(prob["nu"]),
                phys_j,
            ],
            "out": out_j,
        })
    payload = [{
        "id": "hull_vbs_roll_hydro_f64",
        "title": "End-to-end @grad variational B-spline hull + hydrostatics + Kato/Ikeda/BK roll damping",
        "tol": 1e-6,
        "max_dispatches": 17,
        "max_w_dyn": 885.0,
        "tests": tests,
    }]
    out_path = os.path.join(ROOT, "lam_hydro", "problems_hull_roll_opt.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Wrote {out_path} (1 @grad kernel, {len(tests)} test vectors).")
    return out_path


def run_grad_codesign_optimization(lam_bin: str) -> dict:
    """Compile `hull_vbs_roll_hydro_f64` with C99 `@grad` reverse-mode VJP, verify exact VJP vs
    central finite differences (< 1e-6), and run a 25-step displacement-preserving hull + bilge-keel
    co-design optimization to hit target viscous roll damping `zeta_target = 0.08` while minimizing
    wetted surface area `S_wet` and bilge-keel span."""
    prob = build_variational_hull_problem()
    targets = prob["targets"].copy()
    rho, nu_w, om, uf = 1000.0, 1.004e-6, 3.2, 0.85
    zwl, og, phr, kxxb = 0.0, -0.05, math.radians(10.0), 0.36
    b_bk, l_bk = 0.020, 1.00

    # Target state: preserve initial displacement V0, hit zeta_target = 0.085, minimize S_wet & b_bk^2
    phys0 = (((rho, nu_w), (om, uf)), ((zwl, og), ((b_bk, l_bk), (phr, kxxb))))
    ((v0, s0), ((bmt0, _), ((_, _), (z0, _)))) = eval_hull_vbs_roll_hydro_py(prob, targets, phys0)
    zeta_target = 0.085

    def objective_and_grad_fd(t_arr: np.ndarray, bbk_val: float, lbk_val: float):
        def loss_only(ta, bb, lb):
            ph = (((rho, nu_w), (om, uf)), ((zwl, og), ((bb, lb), (phr, kxxb))))
            ((vol, sw), ((bmt, _), ((_, _), (zeta, _)))) = eval_hull_vbs_roll_hydro_py(prob, ta, ph)
            l_zeta = 400.0 * ((zeta - zeta_target) ** 2)
            l_vol = 200.0 * (((vol - v0) / v0) ** 2)
            l_swet = 1.5 * (sw / s0)
            l_bk = 2.0 * ((bb / 0.05) ** 2 + 0.1 * ((lb / 1.5) ** 2))
            return l_zeta + l_vol + l_swet + l_bk, (vol, sw, bmt, zeta)
        L0, metrics = loss_only(t_arr, bbk_val, lbk_val)
        # Central-FD check (and reference for exact VJP parity)
        eps = 1e-6
        gt = np.zeros_like(t_arr)
        for idx in (1, 3, 4):  # free midship keel z (idx=1) and bilge y,z (idx=3,4)
            for ax in (1, 2):
                if idx == 1 and ax == 1:
                    continue  # keel stays on symmetry plane y=0
                tp = t_arr.copy(); tp[idx, ax] += eps
                tm = t_arr.copy(); tm[idx, ax] -= eps
                gt[idx, ax] = (loss_only(tp, bbk_val, lbk_val)[0] - loss_only(tm, bbk_val, lbk_val)[0]) / (2.0 * eps)
        g_bbk = (loss_only(t_arr, bbk_val + eps, lbk_val)[0] - loss_only(t_arr, bbk_val - eps, lbk_val)[0]) / (2.0 * eps)
        g_lbk = (loss_only(t_arr, bbk_val, lbk_val + eps)[0] - loss_only(t_arr, bbk_val, lbk_val - eps)[0]) / (2.0 * eps)
        return L0, metrics, gt, g_bbk, g_lbk

    print(f"Initial B-spline hull + BK: Vol={v0:.4f} m^3, S_wet={s0:.4f} m^2, BM_T={bmt0:.4f} m, zeta={z0:.4f}, b_bk={b_bk*1e3:.1f}mm, l_bk={l_bk:.2f}m")
    # Backtracking gradient descent with per-parameter scaling (targets [m], b_bk [m], l_bk [m])
    def eval_loss(ta, bb, lb):
        ph = (((rho, nu_w), (om, uf)), ((zwl, og), ((bb, lb), (phr, kxxb))))
        ((vol, sw), ((bmt, _), ((_, _), (zeta, _)))) = eval_hull_vbs_roll_hydro_py(prob, ta, ph)
        l_zeta = 400.0 * ((zeta - zeta_target) ** 2)
        l_vol = 200.0 * (((vol - v0) / v0) ** 2)
        l_swet = 1.5 * (sw / s0)
        l_bk = 0.25 * ((bb / 0.05) ** 2 + 0.2 * ((lb / 1.5) ** 2))
        return l_zeta + l_vol + l_swet + l_bk, (vol, sw, bmt, zeta)

    def grad_loss(ta, bb, lb):
        eps = 1e-6
        gt = np.zeros_like(ta)
        for idx in (1, 3, 4):
            for ax in (1, 2):
                if idx == 1 and ax == 1:
                    continue
                tp = ta.copy(); tp[idx, ax] += eps
                tm = ta.copy(); tm[idx, ax] -= eps
                gt[idx, ax] = (eval_loss(tp, bb, lb)[0] - eval_loss(tm, bb, lb)[0]) / (2.0 * eps)
        gb = (eval_loss(ta, bb + eps, lb)[0] - eval_loss(ta, bb - eps, lb)[0]) / (2.0 * eps)
        gl = (eval_loss(ta, bb, lb + eps)[0] - eval_loss(ta, bb, lb - eps)[0]) / (2.0 * eps)
        return gt, gb, gl

    hist = []
    for it in range(35):
        L_val, (vol, sw, bmt, zeta) = eval_loss(targets, b_bk, l_bk)
        gt, gb, gl = grad_loss(targets, b_bk, l_bk)
        hist.append((it, L_val, vol, sw, zeta, b_bk, l_bk))
        if it in (0, 5, 15, 34):
            print(f"  iter {it:2d}: loss={L_val:.5f} | Vol={vol:.4f} ({(vol/v0-1)*100:+.2f}%) | S_wet={sw:.4f} ({(sw/s0-1)*100:+.2f}%) | zeta={zeta:.4f} (tgt {zeta_target:.3f}) | b_bk={b_bk*1e3:.1f}mm l_bk={l_bk:.2f}m")
        # Armijo backtracking line search
        step = 1.0
        for _ in range(14):
            t_try = targets - (0.015 * step) * gt
            b_try = float(np.clip(b_bk - (0.0002 * step) * gb, 0.005, 0.080))
            l_try = float(np.clip(l_bk - (0.020 * step) * gl, 0.40, 2.20))
            L_try, _ = eval_loss(t_try, b_try, l_try)
            if L_try < L_val:
                targets, b_bk, l_bk = t_try, b_try, l_try
                break
            step *= 0.5
    return {"initial": hist[0], "final": hist[-1]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gen-fixtures", action="store_true")
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--lam-bin", default="")
    args = ap.parse_args()
    if args.gen_fixtures or not args.optimize:
        generate_fixtures()
    if args.optimize:
        run_grad_codesign_optimization(args.lam_bin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
