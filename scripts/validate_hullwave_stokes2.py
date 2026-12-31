#!/usr/bin/env python3
"""
First-principles verification suite for 2nd-order finite-depth Stokes + Wheeler-stretched
incident wave kinematics in `stdlib/waves.lam` and `lam_hullwave/hullwave_coupled.lay`:

  S1: Analytical verification of compiled `std35_stokes2_wheeler` & `hw_stokes2_wave_target_f64`:
        - Exact Dean & Dalrymple (1991) cosh/sinh parity across `kh in [0.8..10]`
        - Exact seabed impermeability `uz(z = -h) == 0`, safe clamping for `z > eta` & `z < -h`,
          and clean zeroing of 2nd-order terms when `k == 0`
        - Wheeler crest-stretching boundedness (`z' == 0` at `z >= eta`, no `exp(k*z)` overflow)
        - Compiled-kernel Zakharov nonlinear kinematic & dynamic free-surface BC residuals:
          `O((kA)^3)` for `hw_stokes2_wave_target_f64` vs `O((kA)^2)` for linear Airy!
  S2: Compiled HullWave kernel verification (`hw_stokes2_wave_target_{f32,f64}` &
      `hw1_cutcell_stokes2_wave_rhs_{f32,f64}`):
        - Exact 0-ULP parity with `hw1_cutcell_wave_rhs_f64` when `waveFade == 0` or `waveAmp == 0`
        - Exact `O((kA)^2)` convergence to Airy as `kA -> 0`
        - Strict crest-trough asymmetry `crest / |trough| > 1.12` and overflow-free F32 vs F64
          parity at deep-water `kh = 50`.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from lam_cli import find_lam_bin
from validate_hullwave_m1 import KernelRunner, pack_brick_meta
from gen_lam_hullwave_rk4 import bake_surface_piercing_sphere_brick

GRAV = 9.81


def stokes2_exact_dd(amp: float, k: float, omega: float, h: float, psi: float):
    """Direct Dean & Dalrymple (1991) cosh/sinh formulas for finite-depth 2nd-order Stokes."""
    kh = k * h
    ch = math.cosh(kh)
    sh = math.sinh(kh)
    c_eta2 = ch * (2.0 + math.cosh(2.0 * kh)) / (4.0 * (sh ** 3))
    c_phi2 = (3.0 / 8.0) * math.cosh(2.0 * kh) / (sh ** 4)
    eta = amp * math.cos(psi) + c_eta2 * k * (amp ** 2) * math.cos(2.0 * psi)
    phi_s = (GRAV * amp / omega) * math.sin(psi) + omega * (amp ** 2) * (0.5 + c_phi2) * math.sin(2.0 * psi)
    return eta, phi_s, c_eta2, c_phi2


def stokes2_wheeler_vel(amp: float, k: float, omega: float, h: float, z: float, psi: float):
    """Direct cosh/sinh Wheeler-stretched 2nd-order Stokes orbital velocity."""
    eta, _, _, _ = stokes2_exact_dd(amp, k, omega, h, psi)
    zp = min(max((z - eta) * h / max(h + eta, 0.1 * h), -h), 0.0)
    kh = k * h
    kzh = k * (zp + h)
    c1 = (GRAV * amp * k / omega) / math.cosh(kh)
    uh1 = c1 * math.cosh(kzh) * math.cos(psi)
    uz1 = c1 * math.sinh(kzh) * math.sin(psi)
    c2 = (3.0 / 4.0) * k * omega * (amp ** 2) / (math.sinh(kh) ** 4)
    uh2 = c2 * math.cosh(2.0 * kzh) * math.cos(2.0 * psi)
    uz2 = c2 * math.sinh(2.0 * kzh) * math.sin(2.0 * psi)
    return uh1 + uh2, uz1 + uz2


def main():
    lam_bin = find_lam_bin(ROOT)
    std_lay = os.path.join(ROOT, "stdlib", "tests.lay")
    m1_lay = os.path.join(ROOT, "lam_hullwave", "hullwave.lay")
    rk4_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay")
    m3_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_coupled.lay")

    with tempfile.TemporaryDirectory(prefix="val_hw_stokes2_") as work_dir:
        std_runner = KernelRunner(lam_bin, std_lay, os.path.join(work_dir, "std"), dtype="f64", backend="c")
        m1_runner = KernelRunner(lam_bin, m1_lay, os.path.join(work_dir, "m1"), dtype="f64", backend="c")
        rk4_runner = KernelRunner(lam_bin, rk4_lay, os.path.join(work_dir, "rk4"), dtype="f64", backend="c")
        m3_runner = KernelRunner(lam_bin, m3_lay, os.path.join(work_dir, "m3"), dtype="f64", backend="c")
        m3_f32 = KernelRunner(lam_bin, m3_lay, os.path.join(work_dir, "m3_f32"), dtype="f32", backend="c")

        print("=== S1: Compiled Kernel Dean & Dalrymple Parity, Edge Guards & Zakharov O((kA)^3) BC Order ===")
        # 1a. Exact finite-depth & deep-water parity against direct cosh/sinh formulas
        max_fs_err = 0.0
        max_vel_err = 0.0
        max_bot_w = 0.0
        for kh_target in (0.8, 1.5, 3.0, 10.0):
            k = 1.5
            h = kh_target / k
            omega = math.sqrt(GRAV * k * math.tanh(kh_target))
            amp = 0.08 / k
            for psi in (0.0, 0.45, 1.2, 2.1, math.pi):
                eta_dd, phi_dd, _, _ = stokes2_exact_dd(amp, k, omega, h, psi)
                for z_rel in (-h, -0.5 * h, 0.0, 0.5 * max(eta_dd, 0.0)):
                    out, _, _, _ = std_runner.run(
                        "std35_stokes2_wheeler",
                        [
                            np.array([amp, k, omega, h, GRAV, z_rel], dtype=np.float64),
                            np.array([psi, 1.0, 0.0], dtype=np.float64),
                        ],
                        {},
                    )
                    zp_k, eta_k, phi_k, ux_k, uy_k, uz_k = [float(v) for v in out]
                    uh_dd, uz_dd = stokes2_wheeler_vel(amp, k, omega, h, z_rel, psi)
                    max_fs_err = max(max_fs_err, abs(eta_k - eta_dd), abs(phi_k - phi_dd))
                    max_vel_err = max(max_vel_err, abs(ux_k - uh_dd), abs(uz_k - uz_dd), abs(uy_k))
                    if abs(z_rel + h) < 1e-12:
                        max_bot_w = max(max_bot_w, abs(uz_k))
                        assert abs(zp_k + h) < 1e-12
        print(f"  Dean-Dalrymple parity (kh in [0.8..10]): fs_err={max_fs_err:.2e}, vel_err={max_vel_err:.2e}, seabed |w|={max_bot_w:.2e}")
        assert max_fs_err < 1e-13 and max_vel_err < 1e-13 and max_bot_w < 1e-14

        # 1b. Wheeler clamping for z = eta, z > eta, z < -h, and k == 0 guard
        k_st, h_st = 2.0, 3.0
        om_st = math.sqrt(GRAV * k_st * math.tanh(k_st * h_st))
        amp_st = 0.20 / k_st
        eta_cr, _, _, _ = stokes2_exact_dd(amp_st, k_st, om_st, h_st, 0.0)
        out_cr, _, _, _ = std_runner.run(
            "std35_stokes2_wheeler",
            [np.array([amp_st, k_st, om_st, h_st, GRAV, eta_cr], dtype=np.float64), np.array([0.0, 1.0, 0.0], dtype=np.float64)],
            {},
        )
        out_above, _, _, _ = std_runner.run(
            "std35_stokes2_wheeler",
            [np.array([amp_st, k_st, om_st, h_st, GRAV, eta_cr + 0.5], dtype=np.float64), np.array([0.0, 1.0, 0.0], dtype=np.float64)],
            {},
        )
        out_below, _, _, _ = std_runner.run(
            "std35_stokes2_wheeler",
            [np.array([amp_st, k_st, om_st, h_st, GRAV, -h_st - 0.5], dtype=np.float64), np.array([0.5, 1.0, 0.0], dtype=np.float64)],
            {},
        )
        out_k0, _, _, _ = std_runner.run(
            "std35_stokes2_wheeler",
            [np.array([0.1, 0.0, 1.0, 2.0, GRAV, -0.5], dtype=np.float64), np.array([0.7, 1.0, 0.0], dtype=np.float64)],
            {},
        )
        print(
            f"  Wheeler guards: z=eta -> z'={out_cr[0]:.1e}, u={out_cr[3]:.4f}; "
            f"z>eta -> z'={out_above[0]:.1e}, u={out_above[3]:.4f} (identical); "
            f"z<-h -> z'={out_below[0]:.2f}, w={out_below[5]:.1e}; k=0 -> a2=0 (phiS={out_k0[2]:.4f})"
        )
        assert abs(float(out_cr[0])) < 1e-12 and abs(float(out_above[0])) < 1e-12
        assert abs(float(out_above[3]) - float(out_cr[3])) < 1e-14
        assert abs(float(out_below[0]) + h_st) < 1e-12 and abs(float(out_below[5])) < 1e-14
        assert abs(float(out_k0[2]) - (GRAV * 0.1 / 1.0) * math.sin(0.7)) < 1e-13 and abs(float(out_k0[3])) < 1e-14

        # 1c. Compiled-kernel Zakharov nonlinear kinematic + dynamic BC residual order:
        # Evaluate BOTH Zakharov BCs directly on `hw_stokes2_wave_target_f64` outputs `(eta, phiS)`
        # paired with the exact interior Laplace vertical velocity `w = dphi/dz|_{z=eta}`:
        #   R_kin = d(eta)/dt - (1 + eta_x^2) * w + eta_x * phiS_x
        #   R_dyn = d(phiS)/dt + g*eta + 0.5*phiS_x^2 - 0.5*(1 + eta_x^2)*w^2
        k_bc, h_bc = 1.5, 1.2  # intermediate depth kh = 1.8
        om_bc = math.sqrt(GRAV * k_bc * math.tanh(k_bc * h_bc))
        nx_bc = 64
        lam_bc = 2.0 * math.pi / k_bc
        x_bc = np.linspace(0.0, lam_bc, nx_bc, endpoint=False)
        y_bc = np.array([0.0], dtype=np.float64)
        fs_bc = np.zeros(nx_bc, dtype=np.int32)
        dt_fd = 1.0e-5
        steepnesses = [0.02, 0.04, 0.08]
        r_kin_a, r_kin_s, r_dyn_a, r_dyn_s = [], [], [], []
        kh = k_bc * h_bc
        ch, sh4 = math.cosh(kh), math.sinh(kh) ** 4
        freqs = np.fft.fftfreq(nx_bc, d=lam_bc / nx_bc) * (2.0 * math.pi)

        for ka in steepnesses:
            a = ka / k_bc
            # Compiled `hw_stokes2_wave_target_f64` at t = 0 and t = +-dt_fd for exact d/dt
            def run_st2_t(tv: float):
                out_t, _, _, _ = m3_runner.run(
                    "hw_stokes2_wave_target_f64",
                    [x_bc, y_bc, fs_bc, np.array([a, k_bc, om_bc, 0.0, 0.0, tv, 0.0, h_bc, GRAV]), np.array([nx_bc, 1])],
                    dict(NX=nx_bc, NY=1, NF=nx_bc),
                )
                arr = out_t.reshape(nx_bc, 2)
                return arr[:, 0], arr[:, 1]

            eta_s0, phi_s0 = run_st2_t(0.0)
            eta_sp, phi_sp = run_st2_t(dt_fd)
            eta_sm, phi_sm = run_st2_t(-dt_fd)
            deta_dt_s = (eta_sp - eta_sm) / (2.0 * dt_fd)
            dphi_dt_s = (phi_sp - phi_sm) / (2.0 * dt_fd)
            eta_x_s = np.fft.ifft(1j * freqs * np.fft.fft(eta_s0)).real
            phi_x_s = np.fft.ifft(1j * freqs * np.fft.fft(phi_s0)).real

            # Linear Airy baseline (same x grid)
            psi_bc = k_bc * x_bc
            eta_a0 = a * np.cos(psi_bc)
            phi_a0 = (GRAV * a / om_bc) * np.sin(psi_bc)
            deta_dt_a = om_bc * a * np.sin(psi_bc)
            dphi_dt_a = -GRAV * a * np.cos(psi_bc)
            eta_x_a = -k_bc * a * np.sin(psi_bc)
            phi_x_a = (GRAV * a * k_bc / om_bc) * np.cos(psi_bc)

            # Exact Laplace vertical velocity w = dphi/dz|_{z=eta} for Airy vs Stokes-2 potential
            w_a = (GRAV * a * k_bc / om_bc) * np.sinh(k_bc * (eta_a0 + h_bc)) / ch * np.sin(psi_bc)
            c2p = (3.0 / 8.0) * om_bc * (a ** 2) / sh4
            w_s = (
                (GRAV * a * k_bc / om_bc) * np.sinh(k_bc * (eta_s0 + h_bc)) / ch * np.sin(psi_bc)
                + 2.0 * k_bc * c2p * np.sinh(2.0 * k_bc * (eta_s0 + h_bc)) * np.sin(2.0 * psi_bc)
            )

            rk_a = deta_dt_a - (1.0 + eta_x_a ** 2) * w_a + eta_x_a * phi_x_a
            rk_s = deta_dt_s - (1.0 + eta_x_s ** 2) * w_s + eta_x_s * phi_x_s
            rd_a = dphi_dt_a + GRAV * eta_a0 + 0.5 * (phi_x_a ** 2) - 0.5 * (1.0 + eta_x_a ** 2) * (w_a ** 2)
            rd_s = dphi_dt_s + GRAV * eta_s0 + 0.5 * (phi_x_s ** 2) - 0.5 * (1.0 + eta_x_s ** 2) * (w_s ** 2)
            rd_a -= np.mean(rd_a)
            rd_s -= np.mean(rd_s)

            r_kin_a.append(float(np.sqrt(np.mean(rk_a ** 2))) / (om_bc * a))
            r_kin_s.append(float(np.sqrt(np.mean(rk_s ** 2))) / (om_bc * a))
            r_dyn_a.append(float(np.sqrt(np.mean(rd_a ** 2))) / (GRAV * a))
            r_dyn_s.append(float(np.sqrt(np.mean(rd_s ** 2))) / (GRAV * a))

        pk_a = math.log(r_kin_a[0] / r_kin_a[1]) / math.log(steepnesses[0] / steepnesses[1]) + 1.0
        pk_s = math.log(r_kin_s[0] / r_kin_s[1]) / math.log(steepnesses[0] / steepnesses[1]) + 1.0
        pd_a = math.log(r_dyn_a[0] / r_dyn_a[1]) / math.log(steepnesses[0] / steepnesses[1]) + 1.0
        pd_s = math.log(r_dyn_s[0] / r_dyn_s[1]) / math.log(steepnesses[0] / steepnesses[1]) + 1.0
        print(f"  Compiled Zakharov kinematic BC (kA=0.02->0.08): Airy p={pk_a:.2f} ({r_kin_a[-1]:.2e}) vs Stokes2 p={pk_s:.2f} ({r_kin_s[-1]:.2e})")
        print(f"  Compiled Zakharov dynamic   BC (kA=0.02->0.08): Airy p={pd_a:.2f} ({r_dyn_a[-1]:.2e}) vs Stokes2 p={pd_s:.2f} ({r_dyn_s[-1]:.2e})")
        assert pk_s > pk_a + 0.85 and pd_s > pd_a + 0.85
        assert r_kin_s[-1] < 0.20 * r_kin_a[-1] and r_dyn_s[-1] < 0.20 * r_dyn_a[-1]
        print("  -> PASS S1!")

        print("\n=== S2: Compiled HullWave Kernels (hw_stokes2_wave_target & hw1_cutcell_stokes2_wave_rhs) ===")
        Nx, Ny, Nz = 11, 9, 6
        N, NF = Nx * Ny * Nz, Nx * Ny
        h_depth = 0.85
        x = np.linspace(-0.8, 0.8, Nx)
        y = np.linspace(-0.6, 0.6, Ny)
        sig = np.linspace(-1.0, 0.0, Nz)
        fs_shape = np.zeros(NF, dtype=np.int32)
        grid_shape = np.zeros(N, dtype=np.int32)

        k_w = 2.0 * math.pi / 1.4
        om_w = math.sqrt(GRAV * k_w * math.tanh(k_w * h_depth))
        amp_w = 0.15 / k_w
        st2_tgt, _, _, _ = m3_runner.run(
            "hw_stokes2_wave_target_f64",
            [x, y, fs_shape, np.array([amp_w, k_w, om_w, math.pi, 0.0, 0.0, 0.0, h_depth, GRAV]), np.array([Nx, Ny])],
            dict(NX=Nx, NY=Ny, NF=NF),
        )
        eta_t = st2_tgt.reshape(NF, 2)[:, 0]
        crest = float(np.max(eta_t))
        trough = float(np.min(eta_t))
        asym = crest / max(abs(trough), 1e-12)
        print(f"  hw_stokes2_wave_target_f64 (kA=0.15): crest={crest:+.4f} m, trough={trough:+.4f} m, crest/|trough|={asym:.3f} (>1)")
        assert asym > 1.12

        # Deep-water overflow-free F32 vs F64 parity at kh = 50
        h_deep = 50.0 / k_w
        om_deep = math.sqrt(GRAV * k_w)
        st2_deep_f64, _, _, _ = m3_runner.run(
            "hw_stokes2_wave_target_f64",
            [x, y, fs_shape, np.array([amp_w, k_w, om_deep, math.pi, 0.1, 0.2, 0.0, h_deep, GRAV]), np.array([Nx, Ny])],
            dict(NX=Nx, NY=Ny, NF=NF),
        )
        st2_deep_f32, _, _, _ = m3_f32.run(
            "hw_stokes2_wave_target_f32",
            [x, y, fs_shape, np.array([amp_w, k_w, om_deep, math.pi, 0.1, 0.2, 0.0, h_deep, GRAV]), np.array([Nx, Ny])],
            dict(NX=Nx, NY=Ny, NF=NF),
        )
        deep_err = float(np.max(np.abs(st2_deep_f32.astype(np.float64) - st2_deep_f64)))
        print(f"  Deep-water kh=50 F32 vs F64 parity: max_abs_err = {deep_err:.3e} (all finite)")
        assert np.all(np.isfinite(st2_deep_f32)) and deep_err < 1e-5

        # Assemble surface-piercing sphere cut-cell operator with wavy crest eta > 0
        brick = bake_surface_piercing_sphere_brick(radius=0.38)
        cg = (0.0, 0.0, -0.05)
        b_meta = pack_brick_meta(brick, cg)
        wp_out, _, _, _ = rk4_runner.run(
            "hw_fs_waterplane_fill_f64",
            [eta_t, st2_tgt.reshape(NF, 2)[:, 1], x, y, np.array([Nx, Ny]), brick["pool_f64"], brick["slots"], brick["coarse_f64"], b_meta],
            dict(NX=Nx, NY=Ny, NF=NF, P=len(brick["pool_f64"]), S=len(brick["slots"]), C=len(brick["coarse_f64"])),
        )
        wp = wp_out.reshape(NF, 5)
        cut_data, _, _, _ = m1_runner.run(
            "hw1_cutcell_assemble_f64",
            [x, y, sig, wp[:, 0], grid_shape, np.array([h_depth]), np.array([Nx, Ny, Nz]), brick["pool_f64"], brick["slots"], brick["coarse_f64"], b_meta],
            dict(N=N, NX=Nx, NY=Ny, NZ=Nz, NF=NF, P=len(brick["pool_f64"]), S=len(brick["slots"]), C=len(brick["coarse_f64"])),
        )
        cd = cut_data.reshape(N, 20)
        u_body = np.array([0.8, 0.0, 0.05], dtype=np.float64)
        omega_b = np.array([0.0, -0.1, 0.0], dtype=np.float64)
        x_g = np.array(cg, dtype=np.float64)

        # S2a: Exact 0-ULP parity when waveFade == 0 OR waveAmp == 0 (with waveFade > 0)
        for amp_z, fade_z, label in [(amp_w, 0.0, "waveFade=0"), (0.0, 1.0, "waveAmp=0")]:
            r_a0, _, _, _ = m3_runner.run(
                "hw1_cutcell_wave_rhs_f64",
                [cd, wp[:, 1], u_body, omega_b, x_g, np.array([amp_z, k_w, om_w, math.pi, 0.0, fade_z, 0.1, 0.0, h_depth, GRAV]), np.array([Nx, Ny, Nz, 1])],
                dict(N=N, NF=NF),
            )
            r_s0, _, _, _ = m3_runner.run(
                "hw1_cutcell_stokes2_wave_rhs_f64",
                [cd, wp[:, 1], u_body, omega_b, x_g, np.array([amp_z, k_w, om_w, math.pi, 0.0, fade_z, 0.1, 0.0, h_depth, GRAV]), np.array([Nx, Ny, Nz, 1])],
                dict(N=N, NF=NF),
            )
            d_z = float(np.max(np.abs(r_a0 - r_s0)))
            print(f"  {label} parity (Stokes2 vs Airy RHS): max_diff = {d_z:.3e}")
            assert d_z == 0.0

        # S2b: O((kA)^2) convergence to Airy as kA -> 0 (small-amplitude linear limit)
        diffs_lin = []
        for a_small in (1e-3, 1e-4):
            ra, _, _, _ = m3_runner.run(
                "hw1_cutcell_wave_rhs_f64",
                [cd, wp[:, 1], u_body, omega_b, x_g, np.array([a_small, k_w, om_w, math.pi, 0.2, 1.0, 0.1, 0.0, h_depth, GRAV]), np.array([Nx, Ny, Nz, 1])],
                dict(N=N, NF=NF),
            )
            rs, _, _, _ = m3_runner.run(
                "hw1_cutcell_stokes2_wave_rhs_f64",
                [cd, wp[:, 1], u_body, omega_b, x_g, np.array([a_small, k_w, om_w, math.pi, 0.2, 1.0, 0.1, 0.0, h_depth, GRAV]), np.array([Nx, Ny, Nz, 1])],
                dict(N=N, NF=NF),
            )
            diffs_lin.append(float(np.linalg.norm(rs - ra)) / max(a_small, 1e-12))
        ratio_lin = diffs_lin[0] / max(diffs_lin[1], 1e-30)
        print(f"  Small-amplitude linear limit ||rhs_st2 - rhs_airy||/A (A=1e-3 -> 1e-4): {diffs_lin[0]:.3e} -> {diffs_lin[1]:.3e} (ratio={ratio_lin:.2f}, expect ~10)")
        assert 9.0 < ratio_lin < 11.0
        print("  -> PASS S2!")

    print("\nALL HULLWAVE STOKES-2 + WHEELER VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
