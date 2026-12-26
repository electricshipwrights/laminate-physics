#!/usr/bin/env python3
"""
Fixture generator & live C99 `@grad` VJP co-design optimizer for `lam_hydro/hull_roll_opt.lay`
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
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import roll_damping as rd  # noqa: E402
from lam_cli import find_lam_bin  # noqa: E402

GRAVITY_G = 9.80665


class Vec3F64C(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class PairF64C(ctypes.Structure):
    _fields_ = [("_0", ctypes.c_double), ("_1", ctypes.c_double)]


class PairPairF64C(ctypes.Structure):
    _fields_ = [("_0", PairF64C), ("_1", PairF64C)]


class PhysRightC(ctypes.Structure):
    _fields_ = [("_0", PairF64C), ("_1", PairPairF64C)]


class PhysC(ctypes.Structure):
    _fields_ = [("_0", PairPairF64C), ("_1", PhysRightC)]


class OutRightC(ctypes.Structure):
    _fields_ = [("_0", PairF64C), ("_1", PairPairF64C)]


class OutC(ctypes.Structure):
    _fields_ = [("_0", PairF64C), ("_1", OutRightC)]


def _pack_phys_c(phys: tuple) -> PhysC:
    (((rho, nu_w), (om, uf)), ((zwl, og), ((bbk, lbk), (phr, kxxb)))) = phys
    return PhysC(
        PairPairF64C(PairF64C(rho, nu_w), PairF64C(om, uf)),
        PhysRightC(PairF64C(zwl, og), PairPairF64C(PairF64C(bbk, lbk), PairF64C(phr, kxxb))),
    )


def _unpack_out_c(out: OutC) -> tuple:
    return (
        (out._0._0, out._0._1),
        (
            (out._1._0._0, out._1._0._1),
            ((out._1._1._0._0, out._1._1._0._1), (out._1._1._1._0, out._1._1._1._1)),
        ),
    )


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


def _cubic_basis_deriv_at(u: float, knots: np.ndarray, span: int) -> tuple[np.ndarray, np.ndarray]:
    """Piegl & Tiller A2.3 cubic B-spline basis values & 1st derivatives (matches `hull_roll_opt.lay`)."""
    km2, km1, k0, k1, k2, k3 = [float(knots[span + d]) for d in (-2, -1, 0, 1, 2, 3)]
    d1 = k1 - k0
    t1 = (u - k0) / d1
    n0 = 1.0 - t1
    n1 = t1
    s0 = n0 / (k1 - km1)
    s1 = n1 / (k2 - k0)
    m0 = (k1 - u) * s0
    m1 = (u - km1) * s0 + (k2 - u) * s1
    m2 = (u - k0) * s1
    q0 = m0 / (k1 - km2)
    q1 = m1 / (k2 - km1)
    q2 = m2 / (k3 - k0)
    b = np.array([
        (k1 - u) * q0,
        (u - km2) * q0 + (k2 - u) * q1,
        (u - km1) * q1 + (k3 - u) * q2,
        (u - k0) * q2,
    ], dtype=np.float64)
    db = np.array([
        -3.0 * q0,
        3.0 * (q0 - q1),
        3.0 * (q1 - q2),
        3.0 * q2,
    ], dtype=np.float64)
    return b, db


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
        bu, _ = _cubic_basis_deriv_at(c_u[c], u_knots, 3)
        bv, _ = _cubic_basis_deriv_at(c_v[c], v_knots, 3)
        phi = np.outer(bv, bu).ravel()  # row-major v * nu + u
        c_proj[:, c] = phi
        c_proj_w[:, c] = c_w[c] * phi
        targets[c] = phi @ base_controls

    gram = np.einsum("ic,jc->ij", c_proj_w, c_proj)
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

    # (NS x NG) parametric quadrature grid on [0, 1] x [0, 1]
    NS, NG = 7, 9
    u_samp = (np.arange(NS, dtype=np.float64) + 0.5) / NS
    u_spans = np.full(NS, 3, dtype=np.int32)
    du_samp = np.full(NS, 1.0 / NS, dtype=np.float64)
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
        "u_samp": u_samp, "u_spans": u_spans, "du_samp": du_samp,
        "v_samp": v_samp, "v_spans": v_spans,
    }


def eval_hull_vbs_roll_hydro_py(prob: dict, targets: np.ndarray, phys: tuple) -> tuple:
    """Exact Python reference matching `lam_hydro/hull_roll_opt.lay::hull_vbs_roll_hydro_f64`."""
    (((rho, nu_water), (omega, u_fwd)), ((z_wl, og), ((b_bk, l_bk), (phi_ref, kxx_over_b)))) = phys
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
    dp_du = np.zeros((NS, NG, 3), dtype=np.float64)
    for s in range(NS):
        bu, dbu = _cubic_basis_deriv_at(prob["u_samp"][s], prob["u_knots"], int(prob["u_spans"][s]))
        for g in range(NG):
            bv, _ = _cubic_basis_deriv_at(prob["v_samp"][g], prob["v_knots"], int(prob["v_spans"][g]))
            phi = np.outer(bv, bu).ravel()
            dphi_u = np.outer(bv, dbu).ravel()
            pts[s, g] = phi @ controls
            dp_du[s, g] = dphi_u @ controls

    vol = s_wet = i_t = b_e20 = m_z_tot = lpp = 0.0
    st_meta = []
    for s in range(NS):
        du_s = float(prob["du_samp"][s])
        area_s = swet_s = mz_s = dx_weight = 0.0
        y_cross_sum = w_cross_sum = leh_num = leh_den = 0.0
        for g in range(NG - 1):
            p0, p1 = pts[s, g], pts[s, g + 1]
            du0, du1 = dp_du[s, g], dp_du[s, g + 1]
            s0 = z_wl - p0[2]
            s1 = z_wl - p1[2]
            both_wet = (s0 >= 0.0) and (s1 >= 0.0)
            straddle_up = (s0 > 0.0) and (s1 < 0.0)
            straddle_dn = (s0 < 0.0) and (s1 > 0.0)
            if not (both_wet or straddle_up or straddle_dn):
                continue
            t_up = s0 / max(s0 - s1, 1.0e-12)
            t_dn = (-s0) / max(s1 - s0, 1.0e-12)
            q0 = p0 + (p1 - p0) * t_dn if straddle_dn else p0
            q1 = p0 + (p1 - p0) * t_up if straddle_up else p1
            t_mid = 0.5 * t_up if straddle_up else (0.5 * (1.0 + t_dn) if straddle_dn else 0.5)
            dp_du_mid = du0 + (du1 - du0) * t_mid

            dz_sub = max(q1[2] - q0[2], 0.0)
            y0 = 0.5 * (float(q0[1]) + math.sqrt(float(q0[1]) ** 2 + 1.0e-10))
            y1 = 0.5 * (float(q1[1]) + math.sqrt(float(q1[1]) ** 2 + 1.0e-10))
            y_mid = 0.5 * (y0 + y1)
            d_area = 2.0 * y_mid * dz_sub
            area_s += d_area
            mz_s += d_area * 0.5 * (q0[2] + q1[2])

            dq = q1 - q0
            du_vec = dp_du_mid * du_s
            cross_vec = np.cross(dq, du_vec)
            swet_s += 2.0 * math.sqrt(float(np.dot(cross_vec, cross_vec)) + 1.0e-24)
            dx_weight += abs(float(du_vec[0])) * dz_sub

            if straddle_up:
                y_cross_sum += y1
                w_cross_sum += 1.0
            elif straddle_dn:
                y_cross_sum += y0
                w_cross_sum += 1.0
            y8 = (y_mid ** 8)
            leh_num += dz_sub * y8 * y_mid
            leh_den += dz_sub * y8

        d_s = max(z_wl - float(pts[s, 0, 2]), 1.0e-4)
        dx_keel = max(abs(float(dp_du[s, 0, 0])) * du_s, 1.0e-6)
        dx_s = (dx_weight / d_s) if dx_weight > 1.0e-12 else dx_keel
        y_lehmer = (leh_num / leh_den) if leh_den > 1.0e-24 else 0.0
        y_wl = (y_cross_sum / w_cross_sum) if w_cross_sum > 0.5 else y_lehmer
        b_s = max(2.0 * max(y_wl, y_lehmer), 1.0e-4)
        sig_s = min(max(area_s / (b_s * d_s), 0.15), 0.99)

        vol += area_s * dx_s
        s_wet += swet_s
        m_z_tot += mz_s * dx_s
        i_t += (2.0 / 3.0) * (y_wl ** 3) * dx_s
        b_e20 += 0.5 * rho * (d_s ** 4) * rd.ikeda_section_cr(b_s, d_s, sig_s, og) * dx_s
        lpp += dx_s
        st_meta.append((b_s, d_s, sig_s))

    b_mid, d_mid, cm_mid = st_meta[NS // 2]
    cb = min(max(vol / max(lpp * b_mid * d_mid, 1.0e-6), 0.20), 0.95)
    bm_t = i_t / max(vol, 1.0e-6)
    z_cb = m_z_tot / max(vol, 1.0e-6)
    z_cg = z_wl - og
    gm_t = max(z_cb + bm_t - z_cg, 1.0e-3)
    c44 = rho * GRAVITY_G * vol * gm_t
    i44 = max(rho * vol * ((kxx_over_b * b_mid) ** 2), 1.0e-9)
    omega_n = math.sqrt(c44 / i44)
    omega_eval = omega if omega > 0.0 else omega_n

    r_f = rd.kato_roll_radius(b_mid, d_mid, cb, og)
    b_f0 = rd.kato_friction_coeff(rho, s_wet, r_f, nu_water, omega_eval)
    b_l = rd.ikeda_hull_lift_coeff(rho, u_fwd, lpp, b_mid, d_mid, cm_mid, og)
    l_arm = rd.ikeda_bilge_keel_arm(b_mid, d_mid, cm_mid, og)
    f_vel = rd.ikeda_bilge_keel_vel_factor(cm_mid)
    bn_l, bn_q = rd.ikeda_bilge_keel_normal_coeffs(rho, l_arm, f_vel, b_bk, omega_eval)
    bh_l, bh_q = rd.ikeda_bilge_keel_hull_coeffs(rho, b_mid, d_mid, cm_mid, og, b_bk, omega_eval, phi_ref)
    l_bk_pos = max(l_bk, 0.0)
    b_bk_lin = (bn_l + bh_l) * l_bk_pos
    b_bk_quad = (bn_q + bh_q) * l_bk_pos
    b_bk_lift = rd.ikeda_bilge_keel_lift_coeff(rho, u_fwd, l_arm, b_bk)
    b_lin_tot, b_quad_tot = rd.total_visc_roll_coeffs(
        b_f0, b_e20, b_l, b_bk_lin, b_bk_quad, b_bk_lift, u_fwd, omega_eval, lpp
    )
    b_eq_tot = b_lin_tot + (8.0 / (3.0 * math.pi)) * omega_eval * phi_ref * b_quad_tot
    zeta_roll = b_eq_tot / (2.0 * math.sqrt(max(i44 * c44, 1.0e-12)))
    return ((vol, s_wet), ((bm_t, b_lin_tot), ((b_quad_tot, b_eq_tot), (zeta_roll, b_e20))))


def generate_fixtures() -> str:
    prob = build_variational_hull_problem()
    # Keep nu_water >= 1e-4 for clean G4 central-FD step h = 1e-7; cover both fixed omega > 0 and live omegaN (omega < 0)
    phys_cases = [
        # (rho, nu_water, omega, u_fwd, z_wl, og, b_bk, l_bk, phi_ref, kxx_over_b, target_beam_scale)
        (1000.0, 1.0e-3, 3.2, 0.85, 0.0, 0.05, 0.035, 1.20, math.radians(10.0), 0.36, 1.00),
        (1025.0, 5.0e-4, -1.0, 1.40, 0.0, 0.02, 0.050, 1.50, math.radians(12.0), 0.38, 1.12),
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
                prob["du_samp"].tolist(),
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
        "max_w_dyn": 1440.0,
        "tests": tests,
    }]
    out_path = os.path.join(ROOT, "lam_hydro", "problems_hull_roll_opt.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Wrote {out_path} (1 @grad kernel, {len(tests)} test vectors).")
    return out_path


def _compile_c_so(lam_bin: str, corpus: str, entry: str, work_dir: str) -> ctypes.CDLL:
    ed = os.path.join(work_dir, entry.replace(".", "_"))
    os.makedirs(ed, exist_ok=True)
    subprocess.run(
        [lam_bin, "compile", "-corpus", corpus, "-entry", entry, "-out", ed],
        check=True,
        capture_output=True,
        text=True,
    )
    cc = shutil.which("clang") or shutil.which("cc") or "cc"
    so_ext = ".dylib" if sys.platform == "darwin" else ".so"
    so_path = os.path.join(ed, f"lib{entry.replace('.', '_')}{so_ext}")
    subprocess.run(
        [cc, "-O3", "-ffp-contract=off", "-shared", "-fPIC", os.path.join(ed, "kernel.c"), "-o", so_path, "-lm"],
        check=True,
    )
    return ctypes.CDLL(so_path)


def run_grad_codesign_optimization(lam_bin: str) -> dict:
    """Compile `hull_vbs_roll_hydro_f64` and its C99 `@grad` reverse-mode VJP `.vjp` shared
    libraries, verify exact VJP parity against central finite differences (< 1e-6) across
    hull `(x, y, z)` targets and bilge-keel `(b_bk, l_bk)`, and run a 35-step displacement-
    preserving co-design optimization driven directly by the compiled C99 `@grad` VJP."""
    lam_path = lam_bin or find_lam_bin(ROOT)
    corpus = os.path.join(ROOT, "lam_hydro", "hull_roll_opt.lay")
    prob = build_variational_hull_problem()

    N, NC, NS, NG = prob["N"], prob["NC"], prob["NS"], prob["NG"]
    NUK, NVK = len(prob["u_knots"]), len(prob["v_knots"])
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u32p = ctypes.POINTER(ctypes.c_uint32)
    c_v3p = ctypes.POINTER(Vec3F64C)

    sys_x = np.ascontiguousarray(prob["sys_x"], dtype=np.float64)
    sys_y = np.ascontiguousarray(prob["sys_y"], dtype=np.float64)
    sys_z = np.ascontiguousarray(prob["sys_z"], dtype=np.float64)
    fair_mat = np.ascontiguousarray(prob["fair_mat"], dtype=np.float64)
    c_proj_w = np.ascontiguousarray(prob["c_proj_w"], dtype=np.float64)
    base_c = (Vec3F64C * N)(*[Vec3F64C(*p) for p in prob["base_controls"]])
    pm_x = np.ascontiguousarray(prob["pin_mask_x"], dtype=np.float64)
    pm_y = np.ascontiguousarray(prob["pin_mask_y"], dtype=np.float64)
    pm_z = np.ascontiguousarray(prob["pin_mask_z"], dtype=np.float64)
    ps_x = np.ascontiguousarray(prob["pin_shift_x"], dtype=np.float64)
    ps_y = np.ascontiguousarray(prob["pin_shift_y"], dtype=np.float64)
    ps_z = np.ascontiguousarray(prob["pin_shift_z"], dtype=np.float64)
    u_k = np.ascontiguousarray(prob["u_knots"], dtype=np.float64)
    v_k = np.ascontiguousarray(prob["v_knots"], dtype=np.float64)
    u_s = np.ascontiguousarray(prob["u_samp"], dtype=np.float64)
    u_sp = np.ascontiguousarray(prob["u_spans"], dtype=np.int32)
    du_s = np.ascontiguousarray(prob["du_samp"], dtype=np.float64)
    v_s = np.ascontiguousarray(prob["v_samp"], dtype=np.float64)
    v_sp = np.ascontiguousarray(prob["v_spans"], dtype=np.int32)

    with tempfile.TemporaryDirectory(prefix="hull_roll_opt_vjp_") as td:
        l_fwd = _compile_c_so(lam_path, corpus, "hull_vbs_roll_hydro_f64", td)
        l_vjp = _compile_c_so(lam_path, corpus, "hull_vbs_roll_hydro_f64.vjp", td)
        fn_fwd = l_fwd.lam_hydro__hull_roll_opt__hull_vbs_roll_hydro_f64
        fn_vjp = l_vjp.lam_hydro__hull_roll_opt__hull_vbs_roll_hydro_f64__vjp

        in_args = (
            [ctypes.c_int32] * 6
            + [c_dp] * 5 + [c_v3p] * 2 + [c_dp] * 6
            + [c_dp, c_dp, c_dp, c_i32p, c_dp, c_dp, c_i32p, ctypes.c_int32, PhysC]
        )
        fn_fwd.argtypes = in_args + [ctypes.POINTER(OutC), c_u32p]
        fn_vjp.argtypes = (
            in_args
            + [OutC]                      # in_dOut
            + [c_dp] * 5                  # d_sysX..d_cProjW
            + [c_v3p] * 2                 # d_targets, d_baseControls
            + [c_dp] * 6                  # d_pinMask/Shift
            + [c_dp, c_dp, c_dp, c_dp, c_dp]  # d_uKnots, d_vKnots, d_uSamp, d_duSamp, d_vSamp
            + [ctypes.POINTER(PhysC)]     # d_phys
            + [c_u32p]
        )

        # Scratch output buffers for unused VJP cotangents
        d_sys = [np.zeros((N, N), dtype=np.float64) for _ in range(4)]
        d_cproj = np.zeros((N, NC), dtype=np.float64)
        d_base = (Vec3F64C * N)()
        d_pin = [np.zeros(N, dtype=np.float64) for _ in range(6)]
        d_uk = np.zeros(NUK, dtype=np.float64)
        d_vk = np.zeros(NVK, dtype=np.float64)
        d_us = np.zeros(NS, dtype=np.float64)
        d_dus = np.zeros(NS, dtype=np.float64)
        d_vs = np.zeros(NG, dtype=np.float64)

        def call_fwd(t_arr: np.ndarray, phys: tuple) -> tuple:
            t_c = (Vec3F64C * NC)(*[Vec3F64C(*p) for p in t_arr])
            out_c = OutC()
            fault = ctypes.c_uint32(0)
            fn_fwd(
                N, NC, NUK, NVK, NS, NG,
                sys_x.ctypes.data_as(c_dp), sys_y.ctypes.data_as(c_dp), sys_z.ctypes.data_as(c_dp),
                fair_mat.ctypes.data_as(c_dp), c_proj_w.ctypes.data_as(c_dp),
                t_c, base_c,
                pm_x.ctypes.data_as(c_dp), pm_y.ctypes.data_as(c_dp), pm_z.ctypes.data_as(c_dp),
                ps_x.ctypes.data_as(c_dp), ps_y.ctypes.data_as(c_dp), ps_z.ctypes.data_as(c_dp),
                u_k.ctypes.data_as(c_dp), v_k.ctypes.data_as(c_dp),
                u_s.ctypes.data_as(c_dp), u_sp.ctypes.data_as(c_i32p), du_s.ctypes.data_as(c_dp),
                v_s.ctypes.data_as(c_dp), v_sp.ctypes.data_as(c_i32p),
                prob["nu"], _pack_phys_c(phys), ctypes.byref(out_c), ctypes.byref(fault),
            )
            assert fault.value == 0, f"hull_vbs_roll_hydro_f64 fault={fault.value:#x}"
            return _unpack_out_c(out_c)

        def call_vjp(t_arr: np.ndarray, phys: tuple, d_vol: float, d_swet: float, d_zeta: float):
            t_c = (Vec3F64C * NC)(*[Vec3F64C(*p) for p in t_arr])
            d_t = (Vec3F64C * NC)()
            d_phys = PhysC()
            d_out = OutC(
                PairF64C(d_vol, d_swet),
                OutRightC(PairF64C(0.0, 0.0), PairPairF64C(PairF64C(0.0, 0.0), PairF64C(d_zeta, 0.0))),
            )
            fault = ctypes.c_uint32(0)
            fn_vjp(
                N, NC, NUK, NVK, NS, NG,
                sys_x.ctypes.data_as(c_dp), sys_y.ctypes.data_as(c_dp), sys_z.ctypes.data_as(c_dp),
                fair_mat.ctypes.data_as(c_dp), c_proj_w.ctypes.data_as(c_dp),
                t_c, base_c,
                pm_x.ctypes.data_as(c_dp), pm_y.ctypes.data_as(c_dp), pm_z.ctypes.data_as(c_dp),
                ps_x.ctypes.data_as(c_dp), ps_y.ctypes.data_as(c_dp), ps_z.ctypes.data_as(c_dp),
                u_k.ctypes.data_as(c_dp), v_k.ctypes.data_as(c_dp),
                u_s.ctypes.data_as(c_dp), u_sp.ctypes.data_as(c_i32p), du_s.ctypes.data_as(c_dp),
                v_s.ctypes.data_as(c_dp), v_sp.ctypes.data_as(c_i32p),
                prob["nu"], _pack_phys_c(phys), d_out,
                d_sys[0].ctypes.data_as(c_dp), d_sys[1].ctypes.data_as(c_dp),
                d_sys[2].ctypes.data_as(c_dp), d_sys[3].ctypes.data_as(c_dp),
                d_cproj.ctypes.data_as(c_dp), d_t, d_base,
                d_pin[0].ctypes.data_as(c_dp), d_pin[1].ctypes.data_as(c_dp), d_pin[2].ctypes.data_as(c_dp),
                d_pin[3].ctypes.data_as(c_dp), d_pin[4].ctypes.data_as(c_dp), d_pin[5].ctypes.data_as(c_dp),
                d_uk.ctypes.data_as(c_dp), d_vk.ctypes.data_as(c_dp),
                d_us.ctypes.data_as(c_dp), d_dus.ctypes.data_as(c_dp), d_vs.ctypes.data_as(c_dp),
                ctypes.byref(d_phys), ctypes.byref(fault),
            )
            assert fault.value == 0, f"hull_vbs_roll_hydro_f64.vjp fault={fault.value:#x}"
            gt = np.array([[d_t[c].x, d_t[c].y, d_t[c].z] for c in range(NC)], dtype=np.float64)
            return gt, float(d_phys._1._1._0._0), float(d_phys._1._1._0._1)

        targets = prob["targets"].copy()
        rho, nu_w, om, uf = 1000.0, 1.004e-6, -1.0, 0.85
        zwl, og, phr, kxxb = 0.0, 0.05, math.radians(10.0), 0.36
        b_bk, l_bk = 0.020, 1.00
        zeta_target = 0.085

        phys0 = (((rho, nu_w), (om, uf)), ((zwl, og), ((b_bk, l_bk), (phr, kxxb))))
        ((v0, s0), ((bmt0, _), ((_, _), (z0, _)))) = call_fwd(targets, phys0)

        def eval_loss_and_vjp(ta: np.ndarray, bb: float, lb: float):
            ph = (((rho, nu_w), (om, uf)), ((zwl, og), ((bb, lb), (phr, kxxb))))
            ((vol, sw), ((bmt, _), ((_, _), (zeta, _)))) = call_fwd(ta, ph)
            loss = (
                400.0 * ((zeta - zeta_target) ** 2)
                + 200.0 * (((vol - v0) / v0) ** 2)
                + 1.5 * (sw / s0)
                + 0.25 * ((bb / 0.05) ** 2 + 0.2 * ((lb / 1.5) ** 2))
            )
            d_vol = 400.0 * (vol - v0) / (v0 * v0)
            d_sw = 1.5 / s0
            d_zeta = 800.0 * (zeta - zeta_target)
            gt, gb_vjp, gl_vjp = call_vjp(ta, ph, d_vol, d_sw, d_zeta)
            # Zero out non-free targets (keep ends fixed, keel on symmetry plane y=0)
            mask = np.zeros_like(gt)
            mask[1, 2] = 1.0
            mask[3, 1:3] = 1.0
            mask[4, 1:3] = 1.0
            gt *= mask
            gb = gb_vjp + 0.5 * bb / (0.05 ** 2)
            gl = gl_vjp + 0.1 * lb / (1.5 ** 2)
            return loss, (vol, sw, bmt, zeta), gt, gb, gl

        # Verify live C99 `@grad` VJP against central finite differences (< 1e-6)
        _, _, gt0, gb0, gl0 = eval_loss_and_vjp(targets, b_bk, l_bk)
        eps = 1e-6
        max_vjp_rel = 0.0
        for idx, ax in ((1, 2), (3, 1), (3, 2), (4, 1), (4, 2)):
            tp = targets.copy(); tp[idx, ax] += eps
            tm = targets.copy(); tm[idx, ax] -= eps
            fd = (eval_loss_and_vjp(tp, b_bk, l_bk)[0] - eval_loss_and_vjp(tm, b_bk, l_bk)[0]) / (2.0 * eps)
            rel = abs(gt0[idx, ax] - fd) / max(abs(fd), 1.0)
            max_vjp_rel = max(max_vjp_rel, rel)
        fd_b = (eval_loss_and_vjp(targets, b_bk + eps, l_bk)[0] - eval_loss_and_vjp(targets, b_bk - eps, l_bk)[0]) / (2.0 * eps)
        fd_l = (eval_loss_and_vjp(targets, b_bk, l_bk + eps)[0] - eval_loss_and_vjp(targets, b_bk, l_bk - eps)[0]) / (2.0 * eps)
        max_vjp_rel = max(max_vjp_rel, abs(gb0 - fd_b) / max(abs(fd_b), 1.0), abs(gl0 - fd_l) / max(abs(fd_l), 1.0))
        assert max_vjp_rel < 1e-6, f"C99 @grad VJP vs central FD mismatch: max_rel={max_vjp_rel:.3e}"
        print(f"Verified C99 @grad VJP vs central FD: max_rel={max_vjp_rel:.3e} (< 1e-6)")
        print(f"Initial B-spline hull + BK: Vol={v0:.4f} m^3, S_wet={s0:.4f} m^2, BM_T={bmt0:.4f} m, zeta={z0:.4f}, b_bk={b_bk*1e3:.1f}mm, l_bk={l_bk:.2f}m")

        hist = []
        for it in range(35):
            L_val, (vol, sw, bmt, zeta), gt, gb, gl = eval_loss_and_vjp(targets, b_bk, l_bk)
            hist.append((it, L_val, vol, sw, bmt, zeta, b_bk, l_bk))
            if it in (0, 5, 15, 34):
                print(
                    f"  iter {it:2d}: loss={L_val:.5f} | Vol={vol:.4f} ({(vol/v0-1)*100:+.2f}%) "
                    f"| S_wet={sw:.4f} ({(sw/s0-1)*100:+.2f}%) | BM_T={bmt:.4f}m | zeta={zeta:.4f} (tgt {zeta_target:.3f}) "
                    f"| b_bk={b_bk*1e3:.1f}mm l_bk={l_bk:.2f}m"
                )
            step = 1.0
            for _ in range(14):
                t_try = targets - (0.015 * step) * gt
                b_try = float(np.clip(b_bk - (0.0002 * step) * gb, 0.005, 0.080))
                l_try = float(np.clip(l_bk - (0.020 * step) * gl, 0.40, 2.20))
                L_try, _, _, _, _ = eval_loss_and_vjp(t_try, b_try, l_try)
                if L_try < L_val:
                    targets, b_bk, l_bk = t_try, b_try, l_try
                    break
                step *= 0.5
        return {"max_vjp_rel": max_vjp_rel, "initial": hist[0], "final": hist[-1]}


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
