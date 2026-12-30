#!/usr/bin/env python3
"""
Independent physics & energy-flux self-consistency validation for `lam_kochin` (`k5_kelvin_wake`).

Verifies the compiled Laminate `k1`/`k3`/`k4`/`k5` kernels against independent physical laws
(not a Python mirror of `k5`):
  1. Submerged point source (y_sym=False):
     - Exact Lagally / Havelock wave resistance vs `k4_wave_resistance`
     - Eggers/Sharma far-field transverse wave-cut energy flux from black-box `k5_kelvin_wake`
       elevation vs `k4_wave_resistance` (`E_flux / U == R_w`, catching any amplitude error)
     - Far-field centerline stationary-phase asymptotics `zeta(x, 0) ~ (Q/U) sqrt(2 nu / (pi x)) e^{nu z0} cos(nu x + pi/4)`
       from Wehausen & Laitone (1960) eq. 13.36 (catching any sign or phase error)
     - Upstream logistic envelope attenuation check (`x << x_src_mean`)
  2. Asymmetric 3D source + 3D doublet + lifting trailing wake (y_sym=False):
     - Eggers/Sharma transverse wave-cut energy flux vs `k4_wave_resistance`
     - Direct phase/sign & radiation-condition verification of asymmetric wake elevation against
       the independent 2D Fourier Kelvin Green's function (with Rayleigh damping extrapolated to 0+),
       evaluated at three far-field probes (2.4-3.4 wavelengths), one intermediate probe (1.1 wavelengths),
       and one diagnostic near-field probe (0.56 wavelengths)
  3. Thin Wigley hull (y_sym=True, L=10m, B/L=0.02, Fn=0.354):
     - `k4_wave_resistance` vs exact Michell (1898) integral
     - `k5_kelvin_wake` transverse wave-cut energy flux vs `k4_wave_resistance` (and vs
       filter-matched `k4` to < 0.1%)
     - Exact transverse symmetry `zeta(x, -y) == zeta(x, +y)`

Usage:
  python3 scripts/validate_kelvin_wake.py              # C99 F64 oracle (default)
  python3 scripts/validate_kelvin_wake.py --backend metal
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from typing import Callable

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cli import find_lam_bin
from lam_sim import compile_kernel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH_DIR = os.path.join(ROOT, "validation", "meshes")
KOCHIN_LAY = os.path.join(ROOT, "archive", "lam_kochin", "kochin.lay")


def write_f64(path: str, vals: list[float]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(vals)}d", *vals))


def read_f64(path: str) -> list[float]:
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 8
    return list(struct.unpack(f"<{n}d", data))


class CompiledKochin:
    def __init__(self, lam_bin: str, work_dir: str, backend: str):
        self.lam_bin = lam_bin
        self.work_dir = work_dir
        self.backend = backend
        self.build_metal = backend == "metal"
        self._dirs: dict[str, str] = {}

    def _dir(self, entry: str) -> str:
        if entry not in self._dirs:
            out_dir = os.path.join(self.work_dir, entry)
            compile_kernel(
                self.lam_bin,
                KOCHIN_LAY,
                entry,
                out_dir,
                dims="",
                io_dtype="f64",
                allow_cli_dims=True,
                build_metal=self.build_metal,
            )
            self._dirs[entry] = out_dir
        return self._dirs[entry]

    def run(self, entry: str, vals: list[float], dims: dict[str, int]) -> list[float]:
        kdir = self._dir(entry)
        in_bin = os.path.join(kdir, "in.bin")
        out_bin = os.path.join(kdir, "out.bin")
        write_f64(in_bin, vals)
        bin_name = "bench_metal" if self.backend == "metal" else "bench_c"
        cmd = [os.path.join(kdir, bin_name), in_bin, out_bin, "1"]
        for k, v in dims.items():
            cmd.append(f"{k}={v}")
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        m = re.search(r"fault=0x([0-9a-fA-F]+)", res.stdout)
        if not m:
            raise RuntimeError(f"{entry}: missing fault line in output:\n{res.stdout}")
        flt = int(m.group(1), 16)
        if flt != 0:
            raise RuntimeError(f"{entry}: non-zero fault=0x{flt:x}")
        return read_f64(out_bin)


def gl9_grid_flat() -> list[float]:
    s = math.sqrt(3.0 / 5.0)
    g1 = [-s, 0.0, s]
    w1 = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
    out: list[float] = []
    for i in range(3):
        for j in range(3):
            out.extend([g1[i], g1[j], w1[i] * w1[j]])
    return out


def exact_michell_wigley(
    L: float, B: float, T: float, U: float, rho: float, g: float, n_quad: int = 2000
) -> float:
    k0 = g / (U * U)
    u_max = max(4.2, math.acosh(max(1.0, math.sqrt(25.0 / max(k0 * T, 1e-4)))))

    def integrand(u: float) -> float:
        lam = math.cosh(u)
        lam2 = lam * lam
        kx = k0 * lam
        kappa = k0 * lam2
        a = 0.5 * kx * L
        if abs(a) < 1e-4:
            jx_f = (a / 3.0) * (1.0 - a * a / 10.0)
        else:
            jx_f = (math.sin(a) - a * math.cos(a)) / (a * a)
        jx = -2.0 * B * jx_f
        b = kappa * T
        if b < 1e-3:
            iz_f = (2.0 / 3.0) - 0.25 * b + (1.0 / 15.0) * b * b
        else:
            eb = 0.0 if b > 80.0 else math.exp(-b)
            iz_f = (1.0 / b) - (2.0 / (b ** 3)) + (2.0 / (b ** 3)) * (1.0 + b) * eb
        jt = jx * (T * iz_f)
        return lam2 * jt * jt

    m = n_quad if n_quad % 2 == 0 else n_quad + 1
    h = u_max / m
    total = integrand(0.0) + integrand(u_max)
    for i in range(1, m):
        total += (4.0 if i % 2 == 1 else 2.0) * integrand(i * h)
    return (4.0 * rho * g * g / (math.pi * U * U)) * total * (h / 3.0)


def exact_lagally_point_source_rw(
    Q: float, z0: float, U: float, rho: float, g: float, n_theta: int = 4000
) -> float:
    """Exact wave resistance R_w = (rho Q^2 nu^2 / pi) int_0^{pi/2} sec^3(th) exp(2 nu z0 sec^2(th)) dth."""
    nu = g / (U * U)
    cos_min = math.sqrt(max(2.0 * nu * abs(z0) / 60.0, 1e-12))
    th_max = math.acos(min(cos_min, 0.999999))
    ths = np.linspace(0.0, th_max, n_theta + 1)
    dth = ths[1] - ths[0]
    sec = 1.0 / np.cos(ths)
    vals = (sec ** 3) * np.exp(2.0 * nu * z0 * (sec ** 2))
    integral = float(np.trapezoid(vals, dx=dth)) if hasattr(np, "trapezoid") else float(np.trapz(vals, dx=dth))
    return (rho * Q * Q * nu * nu / math.pi) * integral


def wave_cut_energy_flux_rw(
    run_kernel: Callable[[str, list[float], dict[str, int]], list[float]],
    spec_flat: list[float],
    sw_flat: list[float],
    M: int,
    U: float,
    rho: float,
    g: float,
    k_cap: float,
    x_src_mean: float,
    y_sym: bool,
    x0: float,
    Y: float,
    Ny: int,
    dx: float = 1e-4,
) -> float:
    """
    Computes exact far-field wave energy/momentum flux R_w directly from black-box `k5_kelvin_wake`
    evaluations on a transverse cut x = x0 (Eggers 1962 / Sharma 1963):

      R_w = (rho g / (8 pi)) int_{-inf}^{inf} (1 + sin^2(theta(ky))) *
            ( |zeta_hat(x0, ky)|^2 + |zeta_x_hat(x0, ky)|^2 / kx(ky)^2 ) dky
    """
    ys = np.linspace(-Y, Y, Ny, endpoint=False)
    dy = float(ys[1] - ys[0])
    # Batch all 3 cuts (x0, x0+dx, x0-dx) into a single k5_kelvin_wake call.
    xy_flat: list[float] = []
    for xc in (x0, x0 + dx, x0 - dx):
        for y in ys:
            xy_flat.extend([xc, float(y)])

    wake_params = [U, g, k_cap, x_src_mean, 1.0 if y_sym else 0.0]
    out = run_kernel(
        "k5_kelvin_wake",
        spec_flat + sw_flat + wake_params + xy_flat,
        {"M": M, "Q": 3 * Ny},
    )
    z0 = np.array(out[0:Ny], dtype=np.float64)
    zp = np.array(out[Ny : 2 * Ny], dtype=np.float64)
    zm = np.array(out[2 * Ny : 3 * Ny], dtype=np.float64)
    zx = (zp - zm) / (2.0 * dx)

    kys = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy)
    dky = 2.0 * np.pi / (Ny * dy)
    phase_shift = np.exp(-1j * kys * ys[0])
    F = np.fft.fft(z0) * dy * phase_shift
    Fx = np.fft.fft(zx) * dy * phase_shift

    nu = g / (U * U)
    kx2 = 0.5 * (nu * nu + nu * np.sqrt(nu * nu + 4.0 * kys * kys))
    sin2_th = 1.0 - (nu * nu) / kx2
    integrand = (1.0 + sin2_th) * (np.abs(F) ** 2 + (np.abs(Fx) ** 2) / kx2)
    return float((rho * g / (8.0 * np.pi)) * np.sum(integrand) * dky)


def pack_point_panel(
    x: float, y: float, z: float, a_sig: float, a_mu_nx: float = 0.0, a_mu_ny: float = 0.0, a_mu_nz: float = 0.0
) -> list[float]:
    coeffs = [a_sig, a_mu_nx, a_mu_ny, a_mu_nz, 0.0]
    q9 = [x, y, z, 1.0] + [x, y, z, 0.0] * 8
    return coeffs + q9


def run_kelvin_wake_validation(
    run_kernel: Callable[[str, list[float], dict[str, int]], list[float]],
    backend_label: str = "c",
    metal_run_kernel: Callable[[str, list[float], dict[str, int]], list[float]] | None = None,
    metal_parity_gate: float = 1e-6,
    indent: str = "  ",
) -> list[str]:
    """Runs all Kelvin wake physics & energy-flux checks; returns list of failure strings."""
    failures: list[str] = []
    U = 4.0
    rho = 1025.0
    g = 9.80665
    nu = g / (U * U)
    lam0 = 2.0 * math.pi / nu

    # Uniform fine sigma quadrature (band-limited by exp(kap * z0) for z0 = -1.0)
    M = 4000
    sig_max = 5.0
    dsig = sig_max / M
    sigs = [(m + 0.5) * dsig for m in range(M)]
    sw_flat = [v for s in sigs for v in (s, dsig)]
    wake_dummy = [0.0] * 8

    # ------------------------------------------------------------------
    # 1. Submerged Point Source (Q=1, z0=-1.0, y_sym=False)
    # ------------------------------------------------------------------
    Q_src = 1.0
    z0 = -1.0
    body_src = pack_point_panel(0.0, 0.0, z0, Q_src)
    spec_src = run_kernel(
        "k3_kochin_spectrum",
        body_src + wake_dummy + [nu, 0.0, 0.0] + sigs,
        {"P": 1, "W": 1, "M": M},
    )
    rw_k4_src = run_kernel(
        "k4_wave_resistance",
        body_src + wake_dummy + [U, rho, g, 0.0, 0.0, 0.0] + sw_flat,
        {"P": 1, "W": 1, "M": M},
    )[0]
    rw_lagally = exact_lagally_point_source_rw(Q_src, z0, U, rho, g)
    rw_cut_src = wave_cut_energy_flux_rw(
        run_kernel, spec_src, sw_flat, M, U, rho, g,
        k_cap=1e6, x_src_mean=0.0, y_sym=False, x0=15.0, Y=40.0, Ny=1024,
    )
    err_lag = abs(rw_k4_src - rw_lagally) / rw_lagally
    err_cut = abs(rw_cut_src - rw_k4_src) / rw_k4_src
    ok1 = (err_lag < 1e-6) and (err_cut < 1e-4)
    print(
        f"{indent}[{'PASS' if ok1 else 'FAIL'}] K5-1a. Point source energy flux ({backend_label}): "
        f"R_w(Lagally)={rw_lagally:.6f} N, R_w(k4)={rw_k4_src:.6f} N (err={err_lag:.2e}), "
        f"R_w(k5 cut)={rw_cut_src:.6f} N (ratio={rw_cut_src/rw_k4_src:.6f}, err={err_cut:.2e})"
    )
    if not ok1:
        failures.append(f"K5-1a point source energy flux: err_lag={err_lag:.2e}, err_cut={err_cut:.2e}")

    # 1b. Centerline stationary-phase asymptotics & upstream logistic envelope attenuation.
    # Note: the upstream points check k5's smooth logistic envelope `1/(1 + exp(-4*(x - x_src_mean)))`,
    # NOT the radiation condition (which is independently verified in K5-2b against the 2D Fourier Green's fn).
    xs_far = [20.0, 30.0, 40.0, 60.0, 80.0, 100.0]
    xs_up = [-10.0, -5.0]
    pts_1b = [(x, 0.0) for x in xs_far + xs_up]
    xy_1b = [v for xy in pts_1b for v in xy]
    z_1b_in = spec_src + sw_flat + [U, g, 1e6, 0.0, 0.0] + xy_1b
    z_1b = run_kernel("k5_kelvin_wake", z_1b_in, {"M": M, "Q": len(pts_1b)})
    max_asymp_rel = 0.0
    for i, x in enumerate(xs_far):
        z_asymp = (Q_src / U) * math.sqrt(2.0 * nu / (math.pi * x)) * math.exp(nu * z0) * math.cos(nu * x + math.pi / 4.0)
        rel = abs(z_1b[i] - z_asymp) / abs(z_asymp)
        max_asymp_rel = max(max_asymp_rel, rel)
    max_up_env = max(abs(z_1b[len(xs_far) + j]) for j in range(len(xs_up)))
    metal_par_1b = 0.0
    if metal_run_kernel is not None:
        z_1b_m = metal_run_kernel("k5_kelvin_wake", z_1b_in, {"M": M, "Q": len(pts_1b)})
        metal_par_1b = max(abs(a - b) / max(abs(b), 1e-10) for a, b in zip(z_1b_m, z_1b))
    ok1b = (max_asymp_rel < 0.01) and (max_up_env < 1e-8) and (metal_par_1b < metal_parity_gate)
    par_str = f", Metal_vs_C={metal_par_1b:.2e}" if metal_run_kernel is not None else ""
    print(
        f"{indent}[{'PASS' if ok1b else 'FAIL'}] K5-1b. Point source phase/sign vs Wehausen & Laitone stationary phase: "
        f"max_rel={100*max_asymp_rel:.3f}% (gate < 1%), upstream_env_max={max_up_env:.2e}{par_str}"
    )
    if not ok1b:
        failures.append(
            f"K5-1b stationary phase/envelope: max_rel={max_asymp_rel:.4f}, up_env={max_up_env:.2e}, par={metal_par_1b:.2e}"
        )

    # ------------------------------------------------------------------
    # 2. Asymmetric 3D Source + 3D Doublet + Lifting Wake (y_sym=False)
    # ------------------------------------------------------------------
    x_p, y_p, z_p = 0.3, 0.5, -1.0
    a_sig, a_mx, a_my, a_mz = 0.7, 0.4, -0.3, 0.5
    body_asym = pack_point_panel(x_p, y_p, z_p, a_sig, a_mx, a_my, a_mz)
    wake_asym = [0.5, 0.1, -1.1, 0.5, 0.9, -1.2, 0.2, 0.35]
    spec_asym = run_kernel(
        "k3_kochin_spectrum",
        body_asym + wake_asym + [nu, 0.0, 0.0] + sigs,
        {"P": 1, "W": 1, "M": M},
    )
    rw_k4_asym = run_kernel(
        "k4_wave_resistance",
        body_asym + wake_asym + [U, rho, g, 0.0, 0.0, 0.0] + sw_flat,
        {"P": 1, "W": 1, "M": M},
    )[0]
    rw_cut_asym = wave_cut_energy_flux_rw(
        run_kernel, spec_asym, sw_flat, M, U, rho, g,
        k_cap=1e6, x_src_mean=0.3, y_sym=False, x0=15.0, Y=40.0, Ny=1024,
    )
    err_asym = abs(rw_cut_asym - rw_k4_asym) / rw_k4_asym
    ok2 = err_asym < 1e-4
    print(
        f"{indent}[{'PASS' if ok2 else 'FAIL'}] K5-2a. Asymmetric 3D source+doublet+wake energy flux: "
        f"R_w(k4)={rw_k4_asym:.6f} N, R_w(k5 cut)={rw_cut_asym:.6f} N "
        f"(ratio={rw_cut_asym/rw_k4_asym:.6f}, err={err_asym:.2e})"
    )
    if not ok2:
        failures.append(f"K5-2a asymmetric energy flux: err={err_asym:.2e}")

    # 2b. Verify asymmetric source+doublet phase, sign, and radiation condition directly against
    # the brute-force 2D Fourier integral of the 3D Kelvin Green's function (with Rayleigh damping eps -> 0+).
    # Physical singularity convention (matching Katz-Plotkin potential flow with free stream +U x_hat):
    #   - `a_sig` is the volume-flux source strength Q of phi_src(x) = -Q / (4 pi |x - x_p|),
    #     whose 2D horizontal Fourier transform is -(Q / 2k) * exp(-k|z - z_p| - i(kx*x_p + ky*y_p)).
    #   - `(a_mx, a_my, a_mz) = mu * A * n` is the doublet moment vector along panel normal n of
    #     phi_dbl(x) = +(mu*A / 4 pi) * n . grad_{x_p}(1/|x - x_p|) = -mu*A * n . grad_{x_p}[-1/(4 pi |x - x_p|)],
    #     so applying `-n . grad_{x_p}` to `exp(K*z_p - i(kx*x_p + ky*y_p))` multiplies the source
    #     spectrum by `(-a_mz*K + i*(a_mx*kx + a_my*ky))`.
    spec_sd = run_kernel(
        "k3_kochin_spectrum",
        body_asym + wake_dummy + [nu, 0.0, 0.0] + sigs,
        {"P": 1, "W": 1, "M": M},
    )
    far_probes = [(25.0, 4.0), (30.0, -3.5), (35.0, 5.0)]  # 2.4 - 3.4 wavelengths downstream
    mid_probe = (12.0, 0.0)                                 # 1.14 wavelengths downstream (weak local near-field)
    near_probe = (6.0, 1.0)                                 # 0.56 wavelengths downstream (diagnostic: local near-field strong)
    all_probes = far_probes + [mid_probe, near_probe]
    z_k5_sd = run_kernel(
        "k5_kelvin_wake",
        spec_sd + sw_flat + [U, g, 1e6, x_p, 0.0] + [v for pt in all_probes for v in pt],
        {"M": M, "Q": len(all_probes)},
    )

    # 3-point Richardson extrapolation in Rayleigh damping (eps, 2*eps, 4*eps) eliminates O(eps) & O(eps^2) decay:
    #   f(0+) = (8*f(h) - 6*f(2h) + f(4h)) / 3
    # Midpoint grid (even counts) ensures (kx, ky) = (0, 0) is never sampled.
    L_k = 14.0
    n_kx, n_ky = 16000, 320
    dkx = 2.0 * L_k / n_kx
    dky = 2.0 * L_k / n_ky
    kxs = np.linspace(-L_k + 0.5 * dkx, L_k - 0.5 * dkx, n_kx)
    kys = np.linspace(-L_k + 0.5 * dky, L_k - 0.5 * dky, n_ky)
    z_fourier_extrap = []
    for xp, yp in all_probes:
        vals_eps = []
        for eps in (0.008, 0.016, 0.032):
            acc = 0.0j
            for ky in kys:
                K = np.sqrt(kxs * kxs + ky * ky)
                H_k = (a_sig - a_mz * K + 1j * (a_mx * kxs + a_my * ky)) * np.exp(
                    K * z_p - 1j * (kxs * x_p + ky * y_p)
                )
                base = (1.0 / (U * 4.0 * np.pi * np.pi)) * (1j * kxs) * H_k / (nu * K - kxs * kxs + 1j * eps * kxs)
                acc += np.sum(base * np.exp(1j * (kxs * xp + ky * yp))) * dkx * dky
            vals_eps.append(acc.real)
        z_fourier_extrap.append((8.0 * vals_eps[0] - 6.0 * vals_eps[1] + vals_eps[2]) / 3.0)

    n_far = len(far_probes)
    max_far_err = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(z_k5_sd[:n_far], z_fourier_extrap[:n_far]))
    far_signs_ok = all((a * b) > 0.0 for a, b in zip(z_k5_sd[:n_far], z_fourier_extrap[:n_far]))
    mid_k5, mid_f = z_k5_sd[n_far], z_fourier_extrap[n_far]
    mid_err = abs(mid_k5 - mid_f) / max(abs(mid_f), 1e-12)
    mid_sign_ok = (mid_k5 * mid_f) > 0.0
    near_k5, near_f = z_k5_sd[n_far + 1], z_fourier_extrap[n_far + 1]
    ok2b = far_signs_ok and (max_far_err < 0.03) and mid_sign_ok and (mid_err < 0.10)
    print(
        f"{indent}[{'PASS' if ok2b else 'FAIL'}] K5-2b. Asymmetric 3D source+doublet phase/radiation vs 2D Fourier Green's fn: "
        f"far(2.4-3.4 lam0) max_rel={100*max_far_err:.2f}% (<3%), "
        f"mid(1.14 lam0) rel={100*mid_err:.2f}% (<10%)"
    )
    print(
        f"{indent}       [diag] near-field ({(near_probe[0]-x_p)/lam0:.2f} lam0): "
        f"far-field k5={near_k5:+.4e} vs full Green's fn={near_f:+.4e} (local non-oscillatory field omitted by k5)"
    )
    if not ok2b:
        failures.append(
            f"K5-2b Fourier Green's fn: far_signs={far_signs_ok}, far_err={max_far_err:.4f}, "
            f"mid_sign={mid_sign_ok}, mid_err={mid_err:.4f}"
        )

    # ------------------------------------------------------------------
    # 3. Thin Wigley Hull (y_sym=True, L=10m, B=0.2m, T=0.625m, Fn=0.354)
    # ------------------------------------------------------------------
    with open(os.path.join(MESH_DIR, "wigley_thin_michell.json")) as f:
        thin = json.load(f)
    L_w, B_w, T_w = thin["L_m"], thin["B_m"], thin["T_m"]
    rho_w, g_w = thin["density"], thin["gravity"]
    U_w = 0.354 * math.sqrt(g_w * L_w)
    nu_w = g_w / (U_w * U_w)
    P_w = len(thin["quads"])
    flat_quads = [c for q in thin["quads"] for p in q for c in p]
    q9_w = run_kernel("k1_quad_gauss9", flat_quads + gl9_grid_flat() + [0.0], {"P": P_w})
    body_w: list[float] = []
    for idx, uc in enumerate(thin["unit_coeffs"]):
        body_w.extend([U_w * uc[0], U_w * uc[1], U_w * uc[2], U_w * uc[3], uc[4]])
        body_w.extend(q9_w[idx * 36 : (idx + 1) * 36])

    M_w = 3000
    sig_max_w = 7.0
    dsig_w = sig_max_w / M_w
    sigs_w = [(m + 0.5) * dsig_w for m in range(M_w)]
    sw_w_flat = [v for s in sigs_w for v in (s, dsig_w)]
    k_cap_w = 25.0

    rw_michell = exact_michell_wigley(L_w, B_w, T_w, U_w, rho_w, g_w)
    spec_w = run_kernel(
        "k3_kochin_spectrum",
        body_w + wake_dummy + [nu_w, 0.0, 0.0] + sigs_w,
        {"P": P_w, "W": 1, "M": M_w},
    )
    rw_k4_w = run_kernel(
        "k4_wave_resistance",
        body_w + wake_dummy + [U_w, rho_w, g_w, 0.0, 0.0, 1.0] + sw_w_flat,
        {"P": P_w, "W": 1, "M": M_w},
    )[0]
    # Filter-matched k4 resistance (accounting for k5's exp(-2*(kap/k_cap)^4) energy filter)
    sw_w_filt = []
    for s in sigs_w:
        kap = nu_w + s * s
        r2 = (kap / k_cap_w) ** 2
        sw_w_filt.extend([s, dsig_w * math.exp(-2.0 * r2 * r2)])
    rw_k4_w_filt = run_kernel(
        "k4_wave_resistance",
        body_w + wake_dummy + [U_w, rho_w, g_w, 0.0, 0.0, 1.0] + sw_w_filt,
        {"P": P_w, "W": 1, "M": M_w},
    )[0]

    rw_cut_w = wave_cut_energy_flux_rw(
        run_kernel, spec_w, sw_w_flat, M_w, U_w, rho_w, g_w,
        k_cap=k_cap_w, x_src_mean=0.0, y_sym=True, x0=20.0, Y=50.0, Ny=2048,
    )
    err_w_michell = abs(rw_k4_w - rw_michell) / rw_michell
    err_w_raw = abs(rw_cut_w - rw_k4_w) / rw_k4_w
    err_w_filt = abs(rw_cut_w - rw_k4_w_filt) / rw_k4_w_filt
    ok3a = (err_w_michell < 0.006) and (err_w_raw < 0.015) and (err_w_filt < 1e-3)
    print(
        f"{indent}[{'PASS' if ok3a else 'FAIL'}] K5-3a. Thin Wigley (y_sym=True) wave-cut vs k4 & Michell: "
        f"Michell={rw_michell:.4f} N, k4={rw_k4_w:.4f} N ({100*err_w_michell:.2f}%), "
        f"k4_filt={rw_k4_w_filt:.4f} N, k5_cut={rw_cut_w:.4f} N "
        f"(vs k4_filt err={err_w_filt:.2e}, ratio_raw={rw_cut_w/rw_k4_w:.5f})"
    )
    if not ok3a:
        failures.append(
            f"K5-3a Wigley energy flux: michell={err_w_michell:.4f}, raw={err_w_raw:.4f}, filt={err_w_filt:.4f}"
        )

    # 3b. Transverse y-symmetry check zeta(x, -y) == zeta(x, +y)
    sym_pts = [(15.0, 2.5), (15.0, -2.5), (22.0, 5.0), (22.0, -5.0)]
    z_sym = run_kernel(
        "k5_kelvin_wake",
        spec_w + sw_w_flat + [U_w, g_w, k_cap_w, 0.0, 1.0] + [v for pt in sym_pts for v in pt],
        {"M": M_w, "Q": len(sym_pts)},
    )
    max_sym_diff = max(abs(z_sym[0] - z_sym[1]), abs(z_sym[2] - z_sym[3]))
    ok3b = max_sym_diff < 1e-12
    print(
        f"{indent}[{'PASS' if ok3b else 'FAIL'}] K5-3b. Thin Wigley transverse symmetry "
        f"|zeta(x,+y) - zeta(x,-y)| = {max_sym_diff:.2e}"
    )
    if not ok3b:
        failures.append(f"K5-3b Wigley symmetry: max_diff={max_sym_diff:.2e}")

    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate k5_kelvin_wake physics & energy-flux consistency.")
    ap.add_argument("--backend", default="c", choices=["c", "metal"], help="Compiled backend (default: c)")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    print(f"=== Kelvin Wake Physics & Energy-Flux Validation ({args.backend}) ===")
    with tempfile.TemporaryDirectory(prefix="lam_kelvin_val_") as tmp:
        runner = CompiledKochin(lam_bin, tmp, args.backend)
        failures = run_kelvin_wake_validation(runner.run, backend_label=args.backend)

    if failures:
        print(f"\nFAILED {len(failures)} check(s):")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("\nAll Kelvin wake physics & energy-flux self-consistency checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
