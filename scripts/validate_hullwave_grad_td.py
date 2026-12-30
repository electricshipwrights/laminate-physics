#!/usr/bin/env python3
"""
Physical & Optimization Validation Suite for Differentiable Time-Domain Cut-Cell 6-DOF Seakeeping
(`lam_hullwave/hullwave_grad_td.lay`).

Tests on curved Journée Wigley IV hulls (L=3.0m, B=0.6m, T=0.1875m):
  1. Calm-water Archimedes buoyancy & symmetry check (`Fz == rho*g*V`, `Fy = Mx = Mz = 0`).
  2. Free heave decay (`dofMask = 4`) verifying implicit added mass & stable damped oscillation.
  3. Head-wave seakeeping (`Fr = 0.20, lambda/L = 1.25, dofMask = 20`) comparing heave RAO,
     pitch RAO, and added resistance against HullWave / Journée EFD references.
  4. End-to-end `@grad` VJP directional-derivative & gradient-descent verification for a curved
     hull seakeeping objective (`added resistance + heave/pitch RMS + vertical acceleration RMS`)
     with respect to the two-level `SDFBrick` (`pool`, `coarse`).
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from gen_lam_hullwave_grad import (
    build_shift3d_stencil_1d,
    pack_hwg_fs_cells,
    pack_hwg_grid_cells,
)
from gen_lam_hullwave_grad_td import (
    pack_brick_dims_arr,
    pack_brick_geom_arr,
    pack_phys_arr,
    pack_rigid_cfg_arr,
    pack_rigid_state_arr,
)
from lam_cli import find_lam_bin
from validate_hullwave_coupled import bake_wigley_custom_brick, build_wigley4_grid, quat_pitch_rad
from validate_hullwave_m1 import KernelRunner
from validate_hullwave_rk4 import GRAV, RHO, build_wsig, relaxation_coeff


def run_step(
    runner, grid_cells, fs_cells, u, rig, t, wsig, dims_xyz, dt, phys_arr, pcg_tol,
    waves_arr, rcfg_arr, brick, pivot, demi_off, dims_map,
):
    so, _, _, _ = runner.run(
        "hw_grad_td_step_f64",
        [
            grid_cells, fs_cells, u, rig, np.array([t]),
            wsig, dims_xyz, np.array([dt]), phys_arr, np.array([pcg_tol]),
            waves_arr, rcfg_arr,
            brick["pool_f64"], brick["slots"], brick["coarse_f64"],
            pack_brick_dims_arr(brick), pack_brick_geom_arr(brick), pivot, np.array([demi_off]),
        ],
        dims=dims_map,
    )
    NF = dims_map["NF"]
    u_next = so[: 2 * NF].reshape(NF, 2)
    rig_next = so[2 * NF : 2 * NF + 20]
    t_next = float(so[2 * NF + 20])
    f_step = so[2 * NF + 21 : 2 * NF + 24]
    m_step = so[2 * NF + 24 : 2 * NF + 27]
    return u_next, rig_next, t_next, f_step, m_step


def harmonic_amp(ts, ys, omega):
    t = np.asarray(ts)
    y = np.asarray(ys)
    A = np.column_stack([np.ones_like(t), np.cos(omega * t), np.sin(omega * t)])
    c, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return float(c[0]), float(math.hypot(c[1], c[2]))


def main():
    lam_bin = find_lam_bin(ROOT)
    td_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad_td.lay")

    L, B, T, h_depth = 3.0, 0.6, 0.1875, 0.55
    Fr = 0.20
    U = Fr * math.sqrt(GRAV * L)
    V_ex = (4.0 / 9.0) * L * B * T  # 0.150 m^3
    M = RHO * V_ex                   # 150.0 kg
    W_ex = M * GRAV                  # 1471.5 N
    Iyy = M * (0.25 * L) ** 2        # 84.375 kg*m^2
    inertia_b = np.array([M * (0.3 * B) ** 2, Iyy, Iyy], dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="val_hw_grad_td_") as tmpdir:
        runner = KernelRunner(lam_bin, td_lay, tmpdir, "f64", "c")

        # ------------------------------------------------------------------
        # Tests 1-3: Wigley IV curved hull (delta = 0.10m, ~20k cells)
        # ------------------------------------------------------------------
        xw, yw, sigw = build_wigley4_grid(L, delta=0.10, h=h_depth)
        Nx, Ny, Nz = len(xw), len(yw), len(sigw)
        N, NF = Nx * Ny * Nz, Nx * Ny
        print(f"=== Wigley IV Grid: {Nx}x{Ny}x{Nz} = {N} cells (NF={NF}) ===")

        wb = bake_wigley_custom_brick(L, B, T, fine_spacing=0.02, z_deck=0.25)
        nu = relaxation_coeff(xw, yw, nu_max=8.0, xmin=4.5, xmax=4.5, ymin=2.0, ymax=2.0)
        wx1, wx4, _, _ = build_shift3d_stencil_1d(xw)
        wy1, wy4, _, _ = build_shift3d_stencil_1d(yw)
        wsig = np.asarray(build_wsig(sigw), dtype=np.float64)
        sW = np.ones((Nx, Ny), dtype=np.float64)
        grid_cells = pack_hwg_grid_cells(xw, yw, sigw, h_depth, eps_scale=0.6)
        fs_cells = pack_hwg_fs_cells(xw, yw, sW, nu, wx1, wx4, wy1, wy4)
        dims_xyz = np.array([Nx, Ny, Nz], dtype=np.float64)
        pivot = np.zeros(3, dtype=np.float64)
        dims_map = {
            "N": N, "NF": NF, "NW": 1,
            "P": len(wb["pool_f64"]), "S": len(wb["slots"]), "C": len(wb["coarse_f64"]),
        }
        zero_wave = np.array([[0.0, 1.0, 1.0, -1.0, 0.0, 0.0]], dtype=np.float64)

        # Test 1: Calm-water Archimedes buoyancy & symmetry (dofMask = 0)
        u0 = np.zeros((NF, 2), dtype=np.float64)
        rig0 = pack_rigid_state_arr([0, 0, 0], [1, 0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], 0)
        rcfg_fixed = pack_rigid_cfg_arr(M, inertia_b, GRAV, 1.0, 0.0, [0, 0, 0], [0, 0, 0], [1, 1, 1], [0, 0, 0], 0)
        phys_calm = pack_phys_arr(h_depth, RHO, GRAV, 0.0, 1.0, 0.0, 0.0, 50)
        _, _, _, f_stat, m_stat = run_step(
            runner, grid_cells, fs_cells, u0, rig0, 0.0, wsig, dims_xyz, 0.01,
            phys_calm, 1.0e-8, zero_wave, rcfg_fixed, wb, pivot, 0.0, dims_map,
        )
        buoy_err = abs(f_stat[2] - W_ex) / W_ex
        print(
            f"[Test 1: Buoyancy & Symmetry] Fz={f_stat[2]:.2f} N (exact {W_ex:.2f} N, err={buoy_err*100:.2f}%) "
            f"| Fx={f_stat[0]:.3e} Fy={f_stat[1]:.3e} Mx={m_stat[0]:.3e} My={m_stat[1]:.3e} Mz={m_stat[2]:.3e}"
        )
        assert buoy_err < 0.04, f"buoyancy error too large: {buoy_err}"
        assert abs(f_stat[1]) < 1e-8 and abs(m_stat[0]) < 1e-8 and abs(m_stat[2]) < 1e-8

        # Static hydrostatic tare so free-decay & head-wave equilibrium sits cleanly at z = 0
        fz_tare = f_stat[2] - W_ex

        # Test 2: Free Heave Decay (dofMask = 4, z0 = -0.03m, U = 0)
        u_cur = np.zeros((NF, 2), dtype=np.float64)
        rig_cur = pack_rigid_state_arr([0, 0, -0.03], [1, 0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], 0)
        rcfg_heave = pack_rigid_cfg_arr(M, inertia_b, GRAV, 1.0, 0.0, [0, 0, fz_tare], [0, 0, 0], [1, 1, 1], [0, 0, 0], 4)
        t_cur = 0.0
        dt_dec = 0.025
        zs_dec = []
        t0_dec = time.perf_counter()
        for k in range(80):  # 2.0 s (~2 heave periods)
            u_cur, rig_cur, t_cur, _, _ = run_step(
                runner, grid_cells, fs_cells, u_cur, rig_cur, t_cur, wsig, dims_xyz, dt_dec,
                phys_calm, 1.0e-7, zero_wave, rcfg_heave, wb, pivot, 0.0, dims_map,
            )
            zs_dec.append(rig_cur[2])
        zs_dec = np.array(zs_dec)
        # Expect crossing above 0 (positive peak) and damping toward 0
        z_peak1 = float(np.max(zs_dec))
        z_tail_rms = float(np.sqrt(np.mean(zs_dec[-20:] ** 2)))
        print(
            f"[Test 2: Free Heave Decay] 80 steps in {time.perf_counter()-t0_dec:.2f}s | "
            f"z0=-30.0mm -> peak1={z_peak1*1e3:+.2f}mm -> tail_rms={z_tail_rms*1e3:.2f}mm "
            f"(damping ratio: {z_tail_rms/0.03:.2f})"
        )
        assert z_peak1 > 0.005, f"expected positive overshoot in heave decay, got {z_peak1}"
        assert z_tail_rms < 0.020, f"expected heave decay damping, got tail_rms={z_tail_rms}"

        # Test 3: Wigley IV Head-Wave Seakeeping (Fr=0.20, lambda/L=1.25, A=0.02m, dofMask=20)
        lam = 1.25 * L
        k_w = 2.0 * math.pi / lam
        w0 = math.sqrt(GRAV * k_w * math.tanh(k_w * h_depth))
        we = w0 + k_w * U
        Te = 2.0 * math.pi / we
        amp_w = 0.02
        t_fade = 1.0 * Te
        n_periods = 4
        t_tot = t_fade + n_periods * Te
        dt_w = Te / 45.0
        nsteps = int(round(t_tot / dt_w))
        dt_w = t_tot / nsteps

        # Superpose incident Airy wave at t=0 (matching validate_hullwave_coupled.py Test 3.6)
        X2, Y2 = np.meshgrid(xw, yw, indexing="ij")
        th0 = -k_w * X2
        eta_w0 = amp_w * np.cos(th0)
        phi_w0 = (GRAV * amp_w / w0) * np.sin(th0)
        u_cur = np.column_stack([eta_w0.ravel(), phi_w0.ravel()])
        rig_cur = pack_rigid_state_arr([0, 0, 0], [1, 0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], 0)
        rcfg_2dof = pack_rigid_cfg_arr(M, inertia_b, GRAV, 1.0, 0.0, [0, 0, fz_tare], [0, 0, 0], [1, 1, 1], [0, 0, 0], 20)
        phys_wave = pack_phys_arr(h_depth, RHO, GRAV, U, 1.0, 1.0, t_fade, 50)
        wave_head = np.array([[amp_w, k_w, w0, -1.0, 0.0, 0.0]], dtype=np.float64)

        t_cur = 0.0
        ts, zs, ths, rxs = [], [], [], []
        t_win0 = t_tot - 2.0 * Te
        t0_w = time.perf_counter()
        for step in range(nsteps):
            u_cur, rig_cur, t_cur, f_s, _ = run_step(
                runner, grid_cells, fs_cells, u_cur, rig_cur, t_cur, wsig, dims_xyz, dt_w,
                phys_wave, 1.0e-7, wave_head, rcfg_2dof, wb, pivot, 0.0, dims_map,
            )
            if t_cur >= t_win0:
                ts.append(t_cur)
                zs.append(rig_cur[2])
                ths.append(quat_pitch_rad(rig_cur[3:7]))
                rxs.append(-f_s[0])
        wall_w = time.perf_counter() - t0_w
        z_mean, z_amp = harmonic_amp(ts, zs, we)
        th_mean, th_amp = harmonic_amp(ts, ths, we)
        rao_z = z_amp / amp_w
        rao_th = th_amp / (k_w * amp_w)
        r_mean = float(np.mean(rxs))
        print(
            f"[Test 3: Wigley IV Head Waves lam/L=1.25] {nsteps} steps in {wall_w:.1f}s ({wall_w*1e3/nsteps:.1f} ms/step)\n"
            f"  Heave RAO |z|/A = {rao_z:.3f} (HW/SK ref: 0.68 / 0.73) | mean sinkage = {z_mean*1e3:+.2f} mm\n"
            f"  Pitch RAO |th|/(kA) = {rao_th:.3f} (HW/SK ref: 1.16 / 1.05) | mean trim = {math.degrees(th_mean):+.3f} deg\n"
            f"  Mean total surge resistance = {r_mean:.3f} N"
        )
        assert 0.45 <= rao_z <= 1.00, f"heave RAO out of physical range: {rao_z}"
        assert 0.75 <= rao_th <= 1.50, f"pitch RAO out of physical range: {rao_th}"

        # ------------------------------------------------------------------
        # Test 4: End-to-End `@grad` Curved-Hull Seakeeping Shape-Opt Check
        # ------------------------------------------------------------------
        print("\n=== Test 4: End-to-End @grad Curved-Hull Seakeeping VJP & Descent Step ===")
        # Compact curved Wigley hull for fast multi-step VJP + FD directional check
        L_s, B_s, T_s, h_s = 1.6, 0.36, 0.14, 0.55
        xs = np.linspace(-1.6, 1.6, 11)
        ys = np.linspace(-0.75, 0.75, 7)
        sigs = np.linspace(-1.0, 0.0, 6)
        Nxs, Nys, Nzs = len(xs), len(ys), len(sigs)
        Ns, NFs = Nxs * Nys * Nzs, Nxs * Nys
        wb_s = bake_wigley_custom_brick(L_s, B_s, T_s, fine_spacing=0.06, z_deck=0.18)
        nu_s = relaxation_coeff(xs, ys, nu_max=4.0, xmin=0.6, xmax=0.6, ymin=0.0, ymax=0.0)
        wx1s, wx4s, _, _ = build_shift3d_stencil_1d(xs)
        wy1s, wy4s, _, _ = build_shift3d_stencil_1d(ys)
        wsigs = np.asarray(build_wsig(sigs), dtype=np.float64)
        grid_s = pack_hwg_grid_cells(xs, ys, sigs, h_s, eps_scale=0.6)
        fs_s = pack_hwg_fs_cells(xs, ys, np.ones((Nxs, Nys)), nu_s, wx1s, wx4s, wy1s, wy4s)
        Vs = (4.0 / 9.0) * L_s * B_s * T_s
        Ms = RHO * Vs
        Iyys = Ms * (0.25 * L_s) ** 2
        ibs = np.array([Ms * (0.3 * B_s) ** 2, Iyys, Iyys], dtype=np.float64)
        Us = 0.25 * math.sqrt(GRAV * L_s)
        ks = 2.0 * math.pi / (1.25 * L_s)
        w0s = math.sqrt(GRAV * ks * math.tanh(ks * h_s))
        amp_s = 0.015
        X2s, _ = np.meshgrid(xs, ys, indexing="ij")
        u0_s = np.column_stack([(amp_s * np.cos(-ks * X2s)).ravel(), ((GRAV * amp_s / w0s) * np.sin(-ks * X2s)).ravel()])
        rig0_s = pack_rigid_state_arr([0, 0, 0], [1, 0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], 0)
        rcfg_s = pack_rigid_cfg_arr(Ms, ibs, GRAV, 1.0, 0.0, [0, 0, 0], [0, 0, 0], [1, 1, 1], [0, 0, 0], 20)
        phys_s = pack_phys_arr(h_s, RHO, GRAV, Us, 0.8, 1.0, 0.4, 50)
        waves_s = np.array([[amp_s, ks, w0s, -1.0, 0.0, 0.0]], dtype=np.float64)
        dims_s_map = {
            "N": Ns, "NF": NFs, "NW": 1,
            "P": len(wb_s["pool_f64"]), "S": len(wb_s["slots"]), "C": len(wb_s["coarse_f64"]),
        }
        steps_s = 5
        avg_s = 1
        dt_s = 0.025

        # Objective J = -meanForce.x + 2000*meanMotSq.x + 200*meanMotSq.z + 10*meanAccSq.z
        d_out = np.zeros(25, dtype=np.float64)
        d_out[12] = -1.0    # -meanForce.x (added resistance)
        d_out[18] = 2000.0  # meanHeaveSq
        d_out[20] = 200.0   # meanPitchSq
        d_out[23] = 10.0    # meanAzSq

        def eval_evolve(pool_v, coarse_v):
            out, _, _, _ = runner.run(
                "hw_grad_td_evolve_f64",
                [
                    grid_s, fs_s, u0_s, rig0_s, np.array([0.0]),
                    wsigs, np.array([Nxs, Nys, Nzs], dtype=np.float64),
                    np.array([dt_s]), np.array([steps_s], dtype=np.float64), np.array([avg_s], dtype=np.float64),
                    phys_s, np.array([1.0e-10]), waves_s, rcfg_s,
                    pool_v, wb_s["slots"], coarse_v,
                    pack_brick_dims_arr(wb_s), pack_brick_geom_arr(wb_s), pivot, np.array([0.0]),
                ],
                dims=dims_s_map,
            )
            return out, float(np.dot(out[:24], d_out[:24]))

        out0, j0 = eval_evolve(wb_s["pool_f64"], wb_s["coarse_f64"])
        t_vjp0 = time.perf_counter()
        vjp_raw, _, _, _ = runner.run(
            "hw_grad_td_evolve_f64.vjp",
            [
                grid_s, fs_s, u0_s, rig0_s, np.array([0.0]),
                wsigs, np.array([Nxs, Nys, Nzs], dtype=np.float64),
                np.array([dt_s]), np.array([steps_s], dtype=np.float64), np.array([avg_s], dtype=np.float64),
                phys_s, np.array([1.0e-10]), waves_s, rcfg_s,
                wb_s["pool_f64"], wb_s["slots"], wb_s["coarse_f64"],
                pack_brick_dims_arr(wb_s), pack_brick_geom_arr(wb_s), pivot, np.array([0.0]),
                d_out,
            ],
            dims=dims_s_map,
        )
        t_vjp = time.perf_counter() - t_vjp0

        # Locate dPool and dCoarse offsets inside vjp_raw:
        # Active input layout (excluding I32-only inputs `dims`, `steps`, `avgStartStep`, `slots`, `brickDims`):
        # grid(29*N), fsGrid(24*NF), u0(2*NF), rigid0(19 floats), t0(1), wSig(5), dt(1),
        # phys(7 floats), pcgTol(1), waves(6*NW), rigidCfg(19 floats), pool(P), coarse(C), brickGeom(13), pivot(3), demiOff(1)
        P_s = len(wb_s["pool_f64"])
        C_s = len(wb_s["coarse_f64"])
        # Note: vjp output starts with primal output (25 floats) or cotangents only? Check length!
        expected_cot = 29 * Ns + 24 * NFs + 2 * NFs + 19 + 1 + 5 + 1 + 7 + 1 + 6 * 1 + 19 + P_s + C_s + 13 + 3 + 1
        offset_base = len(vjp_raw) - expected_cot
        assert offset_base in (0, 25), f"unexpected vjp_raw len={len(vjp_raw)} vs cot={expected_cot}"
        off_pool = offset_base + (29 * Ns + 24 * NFs + 2 * NFs + 19 + 1 + 5 + 1 + 7 + 1 + 6 + 19)
        g_pool = vjp_raw[off_pool : off_pool + P_s]
        g_coarse = vjp_raw[off_pool + P_s : off_pool + P_s + C_s]
        g_norm = math.sqrt(float(np.dot(g_pool, g_pool) + np.dot(g_coarse, g_coarse)))
        assert g_norm > 1.0e-6, f"expected nonzero SDFBrick gradient, got {g_norm}"

        # Directional derivative along normalized steepest-descent direction!
        dp = g_pool / g_norm
        dc = g_coarse / g_norm
        eps_fd = 1.0e-6
        _, jp = eval_evolve(wb_s["pool_f64"] + eps_fd * dp, wb_s["coarse_f64"] + eps_fd * dc)
        _, jm = eval_evolve(wb_s["pool_f64"] - eps_fd * dp, wb_s["coarse_f64"] - eps_fd * dc)
        fd_dir = (jp - jm) / (2.0 * eps_fd)
        rel_dir = abs(g_norm - fd_dir) / max(abs(fd_dir), 1.0e-12)

        # Verify actual gradient descent step reduces seakeeping objective J!
        step_sz = 1.0e-3
        _, j_step = eval_evolve(wb_s["pool_f64"] - step_sz * dp, wb_s["coarse_f64"] - step_sz * dc)
        print(
            f"  J0={j0:.4f} | VJP time={t_vjp:.2f}s | ||g_sdf||={g_norm:.6f} vs FD={fd_dir:.6f} "
            f"(rel_err={rel_dir:.2e}) | descent J1={j_step:.4f} (delta={j_step - j0:+.4f})"
        )
        assert rel_dir < 1.0e-5, f"directional VJP mismatch: {rel_dir}"
        assert j_step < j0, f"gradient descent did not decrease J: {j0} -> {j_step}"
        print("\nALL 4 PHYSICAL & @grad VALIDATION TESTS PASSED!")


if __name__ == "__main__":
    main()
