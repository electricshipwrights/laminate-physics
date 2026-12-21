#!/usr/bin/env python3
"""
Irregular sea synthesis for `lam_seakeeping` (JONSWAP spectrum -> K linear Airy components), long-crested at a
single heading or short-crested with cos-2s directional spreading (`spread_s`, single summation).

The seakeeping kernels take `sea = (enable, Arr[((amp, (kx, ky)), (omega0, phase)), SEA_K])` appended after `cfg`.
Each component's free-surface elevation in the ship-fixed (current = +u_inf along x) frame is

    eta_i(x, y, t) = a_i cos(kx_i x + ky_i y - omega_e_i t - eps_i),   omega_e_i = omega0_i + kx_i u_inf,

and the hosts advance `phase_i = omega_e_i t + eps_i` every step. Linear superposition only: second-order
bound (sum/difference) waves are not modelled, so keep steepness modest (Hs / lambda_p of a few percent).

Heading convention matches `stf_6dof_oblique_rao`: beta = 180 deg is head seas, and waves propagate at
alpha_w = 180 - beta relative to +x (so head seas travel toward +x, from the inlet onto the bow at -x).
"""
from __future__ import annotations

import math

import numpy as np

GRAV = 9.81
SEA_K = 32
SEA_TAIL_FLOATS = 1 + 5 * SEA_K


def wavenumber(omega: float, h: float) -> float:
    """Finite-depth linear dispersion omega^2 = g k tanh(k h), solved by Newton from the deep-water guess."""
    k = max(omega * omega / GRAV, 1e-9)
    for _ in range(60):
        th = math.tanh(k * h)
        f = GRAV * k * th - omega * omega
        df = GRAV * th + GRAV * k * h * (1.0 - th * th)
        dk = f / df
        k -= dk
        if abs(dk) < 1e-14 * k:
            break
    return k


def jonswap(omega, hs: float, tp: float, gamma: float = 3.3):
    """JONSWAP one-sided spectral density S(omega) [m^2 s / rad], normalised so that 4 sqrt(m0) = Hs exactly
    over omega in (0, inf) (the Goda alpha correction is replaced by numerical normalisation)."""
    wp = 2.0 * math.pi / tp

    def shape(w):
        w = np.asarray(w, dtype=np.float64)
        ws = np.maximum(w, 1e-9)
        sig = np.where(ws <= wp, 0.07, 0.09)
        r = np.exp(-((ws - wp) ** 2) / (2.0 * sig * sig * wp * wp))
        return ws ** -5 * np.exp(-1.25 * (wp / ws) ** 4) * gamma ** r * (w > 0)

    return shape(omega) * (hs * hs / 16.0) / _jonswap_m0_shape(tp, gamma, shape)


_M0_CACHE: dict = {}


def _jonswap_m0_shape(tp: float, gamma: float, shape) -> float:
    """Zeroth moment of the unnormalised JONSWAP shape (40,001-point quadrature), cached per (tp, gamma)."""
    key = (float(tp), float(gamma))
    if key not in _M0_CACHE:
        wp = 2.0 * math.pi / tp
        wq = np.linspace(0.2 * wp, 12.0 * wp, 40001)
        _M0_CACHE[key] = float(np.sum(shape(wq)) * (wq[1] - wq[0]))
    return _M0_CACHE[key]


def synthesize_jonswap(
    hs: float,
    tp: float,
    gamma: float,
    beta_deg: float,
    h: float,
    u_inf: float,
    k_comp: int = SEA_K,
    w_lo_over_wp: float = 0.65,
    w_hi_over_wp: float = 2.6,
    seed: int = 1,
    spread_s: float | None = None,
):
    """Random-phase, frequency-jittered equal-d(omega) discretisation (jitter breaks the 2 pi / d(omega)
    repeat period). Returns a dict with the component list `(amp, kx, ky, omega0, eps)` and bookkeeping.

    `spread_s = None` gives a long-crested sea at heading `beta_deg`. Otherwise the sea is short-crested with the
    Longuet-Higgins cos-2s spreading D(theta) ~ cos^(2s)(theta / 2) about `beta_deg`, discretised by single
    summation: each frequency component gets its own direction, stratified-sampled from D so the K directions
    cover the distribution evenly (single summation avoids the spatial non-ergodicity of double summation)."""
    assert k_comp == SEA_K, "Kernel array length is fixed at SEA_K"
    rng = np.random.default_rng(seed)
    wp = 2.0 * math.pi / tp
    w_lo, w_hi = w_lo_over_wp * wp, w_hi_over_wp * wp
    dw = (w_hi - w_lo) / k_comp
    if spread_s is not None and not spread_s > 0.0:
        raise ValueError(f"spread_s must be > 0 (got {spread_s})")
    # Frequencies, amplitudes and phases are drawn first, so for a given seed a short-crested sea has exactly the
    # same (omega_i, a_i, eps_i) realisation as the long-crested one (paired A/B comparison of spreading), and the
    # long-crested random stream is unchanged.
    freq = []
    for i in range(k_comp):
        w = w_lo + (i + rng.uniform(0.15, 0.85)) * dw
        amp = math.sqrt(2.0 * float(jonswap(w, hs, tp, gamma)) * dw)
        eps = float(rng.uniform(0.0, 2.0 * math.pi))
        freq.append((w, amp, wavenumber(w, h), eps))
    if spread_s is None:
        thetas = np.zeros(k_comp)
    else:
        th_grid = np.linspace(-math.pi, math.pi, 20001)
        cdf = np.cumsum(np.cos(0.5 * th_grid) ** (2.0 * spread_s))
        cdf /= cdf[-1]
        u = (rng.permutation(k_comp) + rng.uniform(0.0, 1.0, k_comp)) / k_comp
        thetas = np.interp(u, cdf, th_grid)
    comps = []
    betas = []
    for i, (w, amp, k, eps) in enumerate(freq):
        beta_i = beta_deg + math.degrees(float(thetas[i]))
        alpha_w = math.radians(180.0 - beta_i)
        comps.append((amp, k * math.cos(alpha_w), k * math.sin(alpha_w), w, eps))
        betas.append(beta_i)
    m0_disc = 0.5 * sum(c[0] ** 2 for c in comps)
    return {
        "hs": hs,
        "tp": tp,
        "gamma": gamma,
        "beta_deg": beta_deg,
        "spread_s": spread_s,
        "component_beta_deg": betas,
        "depth_h": h,
        "u_inf": u_inf,
        "seed": seed,
        "omega_range": (w_lo, w_hi),
        "d_omega": dw,
        "hs_discrete": 4.0 * math.sqrt(m0_disc),
        "comps": comps,
    }


def omega_e_of(comp, u_inf: float) -> float:
    return comp[3] + comp[1] * u_inf


def sea_tail_floats(sea) -> list[float]:
    """Flattened kernel tail (`enable`, then K x (amp, kx, ky, omega0, phase)) at t = 0 (phase = eps)."""
    if sea is None:
        return [0.0] * SEA_TAIL_FLOATS
    out = [1.0]
    for (a, kx, ky, w, eps) in sea["comps"]:
        out += [a, kx, ky, w, eps]
    assert len(out) == SEA_TAIL_FLOATS
    return out


def eta_linear(sea, x, y, t):
    """Undisturbed linear elevation at points (x, y) and times t (broadcast)."""
    x, y, t = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(t, np.float64)
    out = np.zeros(np.broadcast(x, y, t).shape)
    for c in sea["comps"]:
        a, kx, ky, _, eps = c
        out += a * np.cos(kx * x + ky * y - omega_e_of(c, sea["u_inf"]) * t - eps)
    return out


def sea_grid_fields(sea, x, y, z, eta, w_h):
    """Linear stretched kinematics summed over components on a grid (numpy mirror of `seaVelSum` / `seaPeSum`):
    returns (u, v, w, eta_cosh_sum) at t = 0 with the total free surface `eta` used for stretching."""
    u = np.zeros_like(z)
    v = np.zeros_like(z)
    w = np.zeros_like(z)
    pe = np.zeros_like(z)
    zw = np.minimum(z - eta, 0.0)
    sz = np.clip(zw + w_h, 0.0, w_h)
    for (a, kx, ky, om0, eps) in sea["comps"]:
        k = math.hypot(kx, ky)
        k_safe = max(k, 1e-6)
        psi = kx * x + ky * y - eps
        cp, sp = np.cos(psi), np.sin(psi)
        ep = np.exp(k * (sz - w_h))
        em = np.exp(-k * (sz + w_h))
        e0 = math.exp(-2.0 * max(k * w_h, 0.05))
        ds = max(1.0 - e0, 1e-6)
        dc = 1.0 + e0
        u_orb = a * om0 * ((ep + em) / ds) * cp
        u += u_orb * (kx / k_safe)
        v += u_orb * (ky / k_safe)
        w += a * om0 * ((ep - em) / ds) * sp
        pe += a * cp * ((ep + em) / dc)
    return u, v, w, pe


def welch_psd(sig, dt: float, seg_s: float = 16.0):
    """One-sided PSD in rad/s (Hann, 50 % overlap) -> (omega, S(omega)) with sum(S) d(omega) = var(sig)."""
    sig = np.asarray(sig, np.float64) - np.mean(sig)
    n = len(sig)
    nseg = min(n, max(16, int(round(seg_s / dt))))
    step = nseg // 2
    win = np.hanning(nseg)
    scale = 1.0 / (np.sum(win ** 2))
    acc = None
    cnt = 0
    for s0 in range(0, n - nseg + 1, step):
        seg = sig[s0:s0 + nseg] * win
        f = np.fft.rfft(seg)
        p = (np.abs(f) ** 2) * scale
        acc = p if acc is None else acc + p
        cnt += 1
    psd_hz = 2.0 * dt * acc / cnt
    psd_hz[0] *= 0.5
    if nseg % 2 == 0:
        psd_hz[-1] *= 0.5
    freq = np.fft.rfftfreq(nseg, dt)
    return 2.0 * math.pi * freq, psd_hz / (2.0 * math.pi)


def welch_csd(x, y, dt: float, seg_s: float = 16.0):
    """Cross-spectrum S_xy and auto-spectra (Hann, 50 % overlap) for H1 transfer-function estimates."""
    x = np.asarray(x, np.float64) - np.mean(x)
    y = np.asarray(y, np.float64) - np.mean(y)
    n = len(x)
    nseg = min(n, max(16, int(round(seg_s / dt))))
    step = nseg // 2
    win = np.hanning(nseg)
    sxx = syy = sxy = None
    for s0 in range(0, n - nseg + 1, step):
        fx = np.fft.rfft(x[s0:s0 + nseg] * win)
        fy = np.fft.rfft(y[s0:s0 + nseg] * win)
        a, b, c = np.abs(fx) ** 2, np.abs(fy) ** 2, np.conj(fx) * fy
        sxx = a if sxx is None else sxx + a
        syy = b if syy is None else syy + b
        sxy = c if sxy is None else sxy + c
    freq = np.fft.rfftfreq(nseg, dt)
    return 2.0 * math.pi * freq, sxx, syy, sxy


def spectral_stats(omega, s):
    dw = omega[1] - omega[0]
    m0 = float(np.sum(s) * dw)
    m1 = float(np.sum(omega * s) * dw)
    i_pk = int(np.argmax(s))
    return {
        "hs_m0": 4.0 * math.sqrt(max(m0, 0.0)),
        "omega_peak": float(omega[i_pk]),
        "omega_mean_m1": m1 / m0 if m0 > 0 else 0.0,
    }
