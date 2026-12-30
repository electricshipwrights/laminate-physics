#!/usr/bin/env python3
"""
Deterministic fixture generator for `lam_hullwave/problems_coupled.json` (Issue #87 Milestone 3).

Generates compact, physically valid 3D wavy-free-surface surface-piercing-sphere golden fixtures
for all 8 entry kernels in `lam_hullwave/hullwave_coupled.lay` (both F32 and F64):
  - hw1_cutcell_modal_rhs_{f32,f64}
  - hw1_cutcell_wave_rhs_{f32,f64}
  - hw1_cutcell_psi0_rhs_{f32,f64}
  - hw1_cutcell_modal_wrench_{f32,f64}

Cross-validates positive pitch added inertia A_55 > 0, finite Hessian m-term psi_0 RHS,
and Airy wave transparency RHS before writing `lam_hullwave/problems_coupled.json`.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from gen_lam_hullwave import (
    encode_cutcell_data,
    encode_float_buf,
    encode_int_buf,
    jcplx,
    jflt,
    jint,
    jvec3,
    rtuple,
)
from gen_lam_hullwave_rk4 import bake_surface_piercing_sphere_brick
from lam_cli import find_lam_bin
from validate_hullwave_m1 import (
    KernelRunner,
    build_mg_hierarchy_gpu,
    pack_brick_meta,
    pack_mg_level0_cutcell,
)
from validate_hullwave_rk4 import (
    GRAV,
    RHO,
    build_hstencil,
    build_wsig,
    relaxation_coeff,
)


def encode_wrench(vec, as_f32: bool):
    return rtuple(jvec3(vec[0:3], as_f32), jvec3(vec[3:6], as_f32))


def encode_wave_comp(row, as_f32: bool):
    return rtuple(*[jflt(float(v), as_f32) for v in row[:6]])


def main():
    lam_bin = find_lam_bin(ROOT)
    m1_lay = os.path.join(ROOT, "lam_hullwave", "hullwave.lay")
    rk4_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay")
    m3_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_coupled.lay")

    radius = 0.42
    cg = (0.0, 0.0, -0.05)
    h_depth = 0.85
    brick = bake_surface_piercing_sphere_brick(radius=radius)
    print(
        f"Coupled sphere brick: pool={brick['pool_f64'].size}, "
        f"slots={brick['slots'].size}, coarse={brick['coarse_f64'].size}"
    )

    Nx, Ny, Nz = 9, 9, 6
    N = Nx * Ny * Nz
    NF = Nx * Ny
    x = np.linspace(-0.6, 0.6, Nx)
    y = np.linspace(-0.6, 0.6, Ny)
    sig = np.linspace(-1.0, 0.0, Nz)
    X2, Y2 = np.meshgrid(x, y, indexing="ij")

    eta_raw = 0.025 * np.cos(np.pi * X2 / 0.6) * np.cos(0.5 * np.pi * Y2 / 0.6)
    phiS_raw = 0.06 * np.sin(np.pi * X2 / 0.6) * np.cos(0.5 * np.pi * Y2 / 0.6)
    nu = relaxation_coeff(x, y, nu_max=2.0, xmin=0.25, xmax=0.25, ymin=0.25, ymax=0.25)
    etaT = np.zeros_like(eta_raw)
    phiT = np.zeros_like(phiS_raw)

    sx_idx, sx_d1, sx_d4 = build_hstencil(x)
    sy_idx, sy_d1, sy_d4 = build_hstencil(y)
    w_sig = build_wsig(sig)

    u_frame = 0.8
    u_dot = 0.35
    v_g = np.array([0.05, -0.02, 0.12], dtype=np.float64)
    u_body = np.array([u_frame + v_g[0], v_g[1], v_g[2]], dtype=np.float64)
    omega = np.array([0.03, -0.15, 0.02], dtype=np.float64)
    x_g = np.array(cg, dtype=np.float64)
    use_cross = 1
    mode_idx = 4  # pitch mode (exercises r x S cross product)

    # Airy incident wave parameters (exercises non-zero waveFade branch)
    wave_amp = 0.02
    wave_k = 2.0 * math.pi / 1.2
    wave_omega = math.sqrt(GRAV * wave_k * math.tanh(wave_k * h_depth))
    wave_beta = math.pi
    wave_phase = 0.25
    wave_fade = 0.65
    t_wave = 0.3
    s_frame = 0.24

    problems = []

    with tempfile.TemporaryDirectory(prefix="gen_lam_hullwave_coupled_") as work_dir:
        for dtype in ("f32", "f64"):
            as_f32 = dtype == "f32"
            m1_runner = KernelRunner(lam_bin, m1_lay, os.path.join(work_dir, f"m1_{dtype}"), dtype=dtype, backend="c")
            rk4_runner = KernelRunner(lam_bin, rk4_lay, os.path.join(work_dir, f"rk4_{dtype}"), dtype=dtype, backend="c")
            m3_runner = KernelRunner(lam_bin, m3_lay, os.path.join(work_dir, f"m3_{dtype}"), dtype=dtype, backend="c")

            b_pool = brick[f"pool_{dtype}"]
            b_slots = brick["slots"]
            b_coarse = brick[f"coarse_{dtype}"]
            b_meta = pack_brick_meta(brick, cg)
            grid_shape = np.zeros(N, dtype=np.int32)
            j_dims3 = rtuple(jint(Nx), jint(Ny), jint(Nz))

            # Waterplane fill + cut-cell assembly
            wp_out, _, _, _ = rk4_runner.run(
                f"hw_fs_waterplane_fill_{dtype}",
                [eta_raw.ravel(), phiS_raw.ravel(), x, y, np.array([Nx, Ny]), b_pool, b_slots, b_coarse, b_meta],
                dict(NX=Nx, NY=Ny, NF=NF, P=len(b_pool), S=len(b_slots), C=len(b_coarse)),
            )
            wp = wp_out.reshape(NF, 5)
            eta_f = wp[:, 0].reshape(Nx, Ny).astype(np.float64)
            phiS_f = wp[:, 1].reshape(Nx, Ny).astype(np.float64)

            cut_data, _, _, _ = m1_runner.run(
                f"hw1_cutcell_assemble_{dtype}",
                [x, y, sig, eta_f.ravel(), grid_shape, np.array([h_depth]), np.array([Nx, Ny, Nz]), b_pool, b_slots, b_coarse, b_meta],
                dict(N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF, P=len(b_pool), S=len(b_slots), C=len(b_coarse)),
            )
            cd = cut_data.reshape(N, 20)
            j_cd = [encode_cutcell_data(cd[i], as_f32) for i in range(N)]

            op_arr = cd[:, :10].copy()
            l0_c = pack_mg_level0_cutcell(op_arr)
            mgs_c, mg_dims, _ = build_mg_hierarchy_gpu(m1_runner, l0_c, (Nx, Ny, Nz), dtype)
            x0 = np.zeros(N, dtype=m1_runner.np_dtype)
            solve_tol = 1e-6 if as_f32 else 1e-11

            # 1. hw1_cutcell_modal_rhs (pitch mode_idx=4)
            mrhs_out, _, _, _ = m3_runner.run(
                f"hw1_cutcell_modal_rhs_{dtype}",
                [cd, x_g, np.array([mode_idx])],
                dict(N=N),
            )
            assert np.all(np.isfinite(mrhs_out)) and float(np.linalg.norm(mrhs_out)) > 0.0
            print(f"  [{dtype}] modal_rhs(mode=4) ||rhs|| = {float(np.linalg.norm(mrhs_out)):.4e}")

            prob_mrhs = {
                "id": f"hw1_cutcell_modal_rhs_{dtype}",
                "tol": 2e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": [j_cd, jvec3(x_g, as_f32), jint(mode_idx)],
                    "out": encode_float_buf(mrhs_out, as_f32),
                }],
            }
            if as_f32:
                prob_mrhs["g3_budget"] = "F32 cut-cell modal generalized normal flux -(r x S)_j (~1e-6 rel across VM/C99/Metal)"
            problems.append(prob_mrhs)

            # Solve pitch modal potential psi_4
            psi4_sol, _, _, _ = m1_runner.run(
                f"hw1_cutcell_solve_{dtype}",
                [op_arr, *mgs_c, mrhs_out, x0, np.array([Nx, Ny, Nz, use_cross]), np.array([solve_tol]), np.array([40])],
                dict(N=N, **mg_dims),
            )

            # 2. hw1_cutcell_wave_rhs (with Airy incident wave fade-in)
            wrhs_out, _, _, _ = m3_runner.run(
                f"hw1_cutcell_wave_rhs_{dtype}",
                [
                    cd, phiS_f.ravel(), u_body, omega, x_g,
                    np.array([wave_amp, wave_k, wave_omega, wave_beta, wave_phase, wave_fade, t_wave, s_frame, h_depth, GRAV]),
                    np.array([Nx, Ny, Nz, use_cross]),
                ],
                dict(N=N, NF=NF),
            )
            assert np.all(np.isfinite(wrhs_out)) and float(np.linalg.norm(wrhs_out)) > 0.0
            print(f"  [{dtype}] wave_rhs ||rhs|| = {float(np.linalg.norm(wrhs_out)):.4e}")

            prob_wrhs = {
                "id": f"hw1_cutcell_wave_rhs_{dtype}",
                "tol": 2e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": [
                        j_cd,
                        encode_float_buf(phiS_f, as_f32),
                        jvec3(u_body, as_f32),
                        jvec3(omega, as_f32),
                        jvec3(x_g, as_f32),
                        jflt(wave_amp, as_f32),
                        jflt(wave_k, as_f32),
                        jflt(wave_omega, as_f32),
                        jflt(wave_beta, as_f32),
                        jflt(wave_phase, as_f32),
                        jflt(wave_fade, as_f32),
                        jflt(t_wave, as_f32),
                        jflt(s_frame, as_f32),
                        jflt(h_depth, as_f32),
                        jflt(GRAV, as_f32),
                        j_dims3,
                        jint(use_cross),
                    ],
                    "out": encode_float_buf(wrhs_out, as_f32),
                }],
            }
            if as_f32:
                prob_wrhs["g3_budget"] = "F32 Dirichlet top lift + symmetric cross-term + Airy wave orbital velocity Neumann flux"
            problems.append(prob_wrhs)

            # Solve velocity potential phi + compute fsRates
            phi_sol, _, _, _ = m1_runner.run(
                f"hw1_cutcell_solve_{dtype}",
                [op_arr, *mgs_c, wrhs_out, x0, np.array([Nx, Ny, Nz, use_cross]), np.array([solve_tol]), np.array([40])],
                dict(N=N, **mg_dims),
            )
            phi_3d = phi_sol.reshape(Nx, Ny, Nz).copy()
            phi_3d[:, :, -1] = phiS_f.astype(m1_runner.np_dtype)
            phi_full = phi_3d.ravel()

            fs_out, _, _, _ = rk4_runner.run(
                f"hw_fs_rhs_{dtype}",
                [
                    phi_full, cd, wp, nu.ravel(), etaT.ravel(), phiT.ravel(),
                    x, y, sig,
                    sx_idx, sx_d1, sx_d4, sy_idx, sy_d1, sy_d4,
                    w_sig, np.array([h_depth, GRAV, u_frame, 1.0]), np.array([Nx, Ny, Nz]),
                ],
                dict(N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF, NX5=5 * Nx, NY5=5 * Ny),
            )
            fs_rates = fs_out.reshape(NF, 3)

            # 3. hw1_cutcell_psi0_rhs
            p0rhs_out, _, _, _ = m3_runner.run(
                f"hw1_cutcell_psi0_rhs_{dtype}",
                [
                    phi_full, cd, fs_rates, phiS_f.ravel(), eta_f.ravel(),
                    x, y, sig,
                    np.array([h_depth, u_frame, u_dot]),
                    v_g, omega, x_g,
                    np.array([Nx, Ny, Nz, use_cross]),
                ],
                dict(N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF),
            )
            assert np.all(np.isfinite(p0rhs_out)) and float(np.linalg.norm(p0rhs_out)) > 0.0
            print(f"  [{dtype}] psi0_rhs ||rhs|| = {float(np.linalg.norm(p0rhs_out)):.4e}")

            prob_p0 = {
                "id": f"hw1_cutcell_psi0_rhs_{dtype}",
                "tol": 5e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": [
                        encode_float_buf(phi_full, as_f32),
                        j_cd,
                        [jvec3(fs_rates[i], as_f32) for i in range(NF)],
                        encode_float_buf(phiS_f, as_f32),
                        encode_float_buf(eta_f, as_f32),
                        encode_float_buf(x, as_f32),
                        encode_float_buf(y, as_f32),
                        encode_float_buf(sig, as_f32),
                        jflt(h_depth, as_f32),
                        jflt(u_frame, as_f32),
                        jflt(u_dot, as_f32),
                        jvec3(v_g, as_f32),
                        jvec3(omega, as_f32),
                        jvec3(x_g, as_f32),
                        j_dims3,
                        jint(use_cross),
                    ],
                    "out": encode_float_buf(p0rhs_out, as_f32),
                }],
            }
            if as_f32:
                prob_p0["g3_budget"] = "F32 2-pass sigma-chain gradPhi + Hessian H_phi w m-term + psi0 top Dirichlet lift"
            problems.append(prob_p0)

            # 4. hw1_cutcell_modal_wrench (A_{:,4} for pitch mode)
            mw_out, _, _, _ = m3_runner.run(
                f"hw1_cutcell_modal_wrench_{dtype}",
                [psi4_sol, cd, np.array([RHO]), x_g, np.array([Nx, Ny, Nz])],
                dict(N=N),
            )
            assert len(mw_out) == 6 and np.all(np.isfinite(mw_out)) and float(mw_out[4]) > 0.0
            print(f"  [{dtype}] modal_wrench(mode=4) A_55={mw_out[4]:.4f} kg*m^2  A_15={mw_out[0]:+.4f}")

            prob_mw = {
                "id": f"hw1_cutcell_modal_wrench_{dtype}",
                "tol": 5e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": [
                        encode_float_buf(psi4_sol, as_f32),
                        j_cd,
                        jflt(RHO, as_f32),
                        jvec3(x_g, as_f32),
                        j_dims3,
                    ],
                    "out": encode_wrench(mw_out, as_f32),
                }],
            }
            if as_f32:
                prob_mw["g3_budget"] = "F32 parallel sum reduction of -rho * psi_j * (S, r x S) added-mass column"
            problems.append(prob_mw)

            # 5. Multi-component irregular wave kernels (`hw_irreg_wave_target` & `hw1_cutcell_irreg_wave_rhs`)
            # First verify 1-component exact parity against `hw1_cutcell_wave_rhs`!
            w1_arr = np.array([[
                wave_amp, wave_k, wave_omega, math.cos(wave_beta), math.sin(wave_beta), wave_phase,
            ]], dtype=np.float64)
            iwrhs1_out, _, _, _ = m3_runner.run(
                f"hw1_cutcell_irreg_wave_rhs_{dtype}",
                [
                    cd, phiS_f.ravel(), w1_arr, u_body, omega, x_g,
                    np.array([wave_fade, t_wave, s_frame, h_depth, GRAV]),
                    np.array([Nx, Ny, Nz, use_cross]),
                ],
                dict(N=N, NF=NF, NW=1),
            )
            diff_1w = float(np.max(np.abs(iwrhs1_out - wrhs_out)))
            tol_1w = 1e-5 if as_f32 else 1e-12
            assert diff_1w < tol_1w, f"[{dtype}] 1-comp irreg_wave_rhs mismatch vs wave_rhs: {diff_1w:.3e}"

            # 3-component multi-directional irregular sea fixture (head + bow-quartering + stern-quartering)
            irreg_specs = [
                (0.014, 2.0 * math.pi / 1.4, math.pi, 0.25),
                (0.011, 2.0 * math.pi / 1.0, 0.75 * math.pi, 1.85),
                (0.008, 2.0 * math.pi / 0.8, 0.55 * math.pi, 4.10),
            ]
            nw_ir = len(irreg_specs)
            w_ir_arr = np.array([
                [
                    a, k, math.sqrt(GRAV * k * math.tanh(k * h_depth)),
                    math.cos(b), math.sin(b), ph,
                ]
                for (a, k, b, ph) in irreg_specs
            ], dtype=np.float64)
            j_waves = [encode_wave_comp(w_ir_arr[m], as_f32) for m in range(nw_ir)]

            fs_shape = np.zeros(NF, dtype=np.int32)
            itgt_out, _, _, _ = m3_runner.run(
                f"hw_irreg_wave_target_{dtype}",
                [x, y, fs_shape, w_ir_arr, np.array([t_wave, s_frame, GRAV]), np.array([Nx, Ny])],
                dict(NX=Nx, NY=Ny, NF=NF, NW=nw_ir),
            )
            itgt_c = itgt_out.reshape(NF, 2)
            assert np.all(np.isfinite(itgt_c)) and float(np.linalg.norm(itgt_c)) > 0.0
            # Analytical spot-check on (eta_I, phi_I)
            eta_ref = np.zeros((Nx, Ny), dtype=np.float64)
            phi_ref = np.zeros((Nx, Ny), dtype=np.float64)
            for m in range(nw_ir):
                a, k, om, cb, sb, ph = w_ir_arr[m]
                th = k * (X2 + s_frame) * cb + k * Y2 * sb - om * t_wave + ph
                eta_ref += a * np.cos(th)
                phi_ref += (GRAV * a / om) * np.sin(th)
            err_tgt = max(
                float(np.max(np.abs(itgt_c[:, 0] - eta_ref.ravel()))),
                float(np.max(np.abs(itgt_c[:, 1] - phi_ref.ravel()))),
            )
            assert err_tgt < (1e-5 if as_f32 else 1e-12), f"[{dtype}] irreg_wave_target err={err_tgt:.3e}"
            print(f"  [{dtype}] irreg_wave_target(NW={nw_ir}) max_err={err_tgt:.2e}")

            prob_itgt = {
                "id": f"hw_irreg_wave_target_{dtype}",
                "tol": 2e-5 if as_f32 else 1e-10,
                "tests": [{
                    "in": [
                        encode_float_buf(x, as_f32),
                        encode_float_buf(y, as_f32),
                        encode_int_buf(fs_shape),
                        j_waves,
                        jflt(t_wave, as_f32),
                        jflt(s_frame, as_f32),
                        jflt(GRAV, as_f32),
                        rtuple(jint(Nx), jint(Ny)),
                    ],
                    "out": [jcplx(float(itgt_c[i, 0]), float(itgt_c[i, 1]), as_f32) for i in range(NF)],
                }],
            }
            if as_f32:
                prob_itgt["g3_budget"] = "F32 multi-component Airy irregular wave (eta_I, phi_I) target superposition"
            problems.append(prob_itgt)

            iwrhs_out, _, _, _ = m3_runner.run(
                f"hw1_cutcell_irreg_wave_rhs_{dtype}",
                [
                    cd, phiS_f.ravel(), w_ir_arr, u_body, omega, x_g,
                    np.array([wave_fade, t_wave, s_frame, h_depth, GRAV]),
                    np.array([Nx, Ny, Nz, use_cross]),
                ],
                dict(N=N, NF=NF, NW=nw_ir),
            )
            assert np.all(np.isfinite(iwrhs_out)) and float(np.linalg.norm(iwrhs_out)) > 0.0
            print(f"  [{dtype}] irreg_wave_rhs(NW={nw_ir}) ||rhs||={float(np.linalg.norm(iwrhs_out)):.4e}, 1-comp parity={diff_1w:.2e}")

            prob_iwrhs = {
                "id": f"hw1_cutcell_irreg_wave_rhs_{dtype}",
                "tol": 2e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": [
                        j_cd,
                        encode_float_buf(phiS_f, as_f32),
                        j_waves,
                        jvec3(u_body, as_f32),
                        jvec3(omega, as_f32),
                        jvec3(x_g, as_f32),
                        jflt(wave_fade, as_f32),
                        jflt(t_wave, as_f32),
                        jflt(s_frame, as_f32),
                        jflt(h_depth, as_f32),
                        jflt(GRAV, as_f32),
                        j_dims3,
                        jint(use_cross),
                    ],
                    "out": encode_float_buf(iwrhs_out, as_f32),
                }],
            }
            if as_f32:
                prob_iwrhs["g3_budget"] = "F32 multi-component Airy irregular wave orbital velocity Neumann flux + Dirichlet lift"
            problems.append(prob_iwrhs)

            # 7. hw_stokes2_wave_target_{f32,f64}: 2nd-order finite-depth Stokes (eta, phiS) target
            st2_tgt_out, _, _, _ = m3_runner.run(
                f"hw_stokes2_wave_target_{dtype}",
                [
                    x, y, fs_shape,
                    np.array([wave_amp, wave_k, wave_omega, wave_beta, wave_phase, t_wave, s_frame, h_depth, GRAV]),
                    np.array([Nx, Ny]),
                ],
                dict(NX=Nx, NY=Ny, NF=NF),
            )
            st2_c = st2_tgt_out.reshape(NF, 2)
            assert np.all(np.isfinite(st2_c)) and float(np.linalg.norm(st2_c)) > 0.0
            e_kh = math.exp(-2.0 * wave_k * h_depth)
            om_e = max(1.0 - e_kh, 0.35)
            c_eta2 = (1.0 + e_kh) * (1.0 + e_kh * (4.0 + e_kh)) / (2.0 * (om_e ** 3))
            c_phi2 = 3.0 * e_kh * (1.0 + e_kh * e_kh) / (om_e ** 4)
            th_st2 = wave_k * (X2 + s_frame) * math.cos(wave_beta) + wave_k * Y2 * math.sin(wave_beta) - wave_omega * t_wave + wave_phase
            eta_st2_ref = wave_amp * np.cos(th_st2) + c_eta2 * wave_k * (wave_amp ** 2) * np.cos(2.0 * th_st2)
            phi_st2_ref = (GRAV * wave_amp / wave_omega) * np.sin(th_st2) + wave_omega * (wave_amp ** 2) * (0.5 + c_phi2) * np.sin(2.0 * th_st2)
            err_st2 = max(
                float(np.max(np.abs(st2_c[:, 0] - eta_st2_ref.ravel()))),
                float(np.max(np.abs(st2_c[:, 1] - phi_st2_ref.ravel()))),
            )
            assert err_st2 < (1e-5 if as_f32 else 1e-12), f"[{dtype}] stokes2_wave_target err={err_st2:.3e}"
            print(f"  [{dtype}] stokes2_wave_target max_err={err_st2:.2e}")

            prob_st2_tgt = {
                "id": f"hw_stokes2_wave_target_{dtype}",
                "tol": 2e-5 if as_f32 else 1e-10,
                "tests": [{
                    "in": [
                        encode_float_buf(x, as_f32),
                        encode_float_buf(y, as_f32),
                        encode_int_buf(fs_shape),
                        jflt(wave_amp, as_f32),
                        jflt(wave_k, as_f32),
                        jflt(wave_omega, as_f32),
                        jflt(wave_beta, as_f32),
                        jflt(wave_phase, as_f32),
                        jflt(t_wave, as_f32),
                        jflt(s_frame, as_f32),
                        jflt(h_depth, as_f32),
                        jflt(GRAV, as_f32),
                        rtuple(jint(Nx), jint(Ny)),
                    ],
                    "out": [jcplx(float(st2_c[i, 0]), float(st2_c[i, 1]), as_f32) for i in range(NF)],
                }],
            }
            if as_f32:
                prob_st2_tgt["g3_budget"] = "F32 2nd-order finite-depth Stokes (eta, phiS) free-surface target"
            problems.append(prob_st2_tgt)

            # 8. hw1_cutcell_stokes2_wave_rhs_{f32,f64}: Wheeler-stretched 2nd-order Stokes cut-cell RHS
            st2_rhs_out, _, _, _ = m3_runner.run(
                f"hw1_cutcell_stokes2_wave_rhs_{dtype}",
                [
                    cd, phiS_f.ravel(), u_body, omega, x_g,
                    np.array([wave_amp, wave_k, wave_omega, wave_beta, wave_phase, wave_fade, t_wave, s_frame, h_depth, GRAV]),
                    np.array([Nx, Ny, Nz, use_cross]),
                ],
                dict(N=N, NF=NF),
            )
            assert np.all(np.isfinite(st2_rhs_out)) and float(np.linalg.norm(st2_rhs_out)) > 0.0
            print(f"  [{dtype}] stokes2_wave_rhs ||rhs||={float(np.linalg.norm(st2_rhs_out)):.4e}")

            prob_st2_rhs = {
                "id": f"hw1_cutcell_stokes2_wave_rhs_{dtype}",
                "tol": 2e-5 if as_f32 else 1e-9,
                "tests": [{
                    "in": [
                        j_cd,
                        encode_float_buf(phiS_f, as_f32),
                        jvec3(u_body, as_f32),
                        jvec3(omega, as_f32),
                        jvec3(x_g, as_f32),
                        jflt(wave_amp, as_f32),
                        jflt(wave_k, as_f32),
                        jflt(wave_omega, as_f32),
                        jflt(wave_beta, as_f32),
                        jflt(wave_phase, as_f32),
                        jflt(wave_fade, as_f32),
                        jflt(t_wave, as_f32),
                        jflt(s_frame, as_f32),
                        jflt(h_depth, as_f32),
                        jflt(GRAV, as_f32),
                        j_dims3,
                        jint(use_cross),
                    ],
                    "out": encode_float_buf(st2_rhs_out, as_f32),
                }],
            }
            if as_f32:
                prob_st2_rhs["g3_budget"] = "F32 Wheeler-stretched 2nd-order Stokes wave orbital Neumann flux + Dirichlet lift"
            problems.append(prob_st2_rhs)

    out_path = os.path.join(ROOT, "lam_hullwave", "problems_coupled.json")
    perf_budgets = {
        "hw1_cutcell_modal_rhs_f32": (2, 18.20),
        "hw1_cutcell_wave_rhs_f32": (2, 33.35),
        "hw1_cutcell_psi0_rhs_f32": (3, 224.69),
        "hw1_cutcell_modal_wrench_f32": (3, 20.67),
        "hw_irreg_wave_target_f32": (4, 86.81),
        "hw1_cutcell_irreg_wave_rhs_f32": (5, 76.19),
        "hw1_cutcell_modal_rhs_f64": (2, 56.65),
        "hw1_cutcell_wave_rhs_f64": (2, 114.10),
        "hw1_cutcell_psi0_rhs_f64": (3, 710.39),
        "hw1_cutcell_modal_wrench_f64": (3, 108.33),
        "hw_irreg_wave_target_f64": (4, 393.13),
        "hw1_cutcell_irreg_wave_rhs_f64": (5, 307.48),
        "hw_stokes2_wave_target_f32": (2, 120.0),
        "hw1_cutcell_stokes2_wave_rhs_f32": (2, 120.0),
        "hw_stokes2_wave_target_f64": (2, 350.0),
        "hw1_cutcell_stokes2_wave_rhs_f64": (2, 350.0),
    }
    for prob in problems:
        md, mw = perf_budgets[prob["id"]]
        prob["max_dispatches"] = md
        prob["max_w_dyn"] = mw
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, separators=(",", ":"))
    print(f"Wrote {len(problems)} fixtures to {out_path} ({os.path.getsize(out_path) / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
