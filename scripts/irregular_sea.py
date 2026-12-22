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

import argparse
import csv
import json
import math
import os
import re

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
    if int(k_comp) < 1:
        raise ValueError(f"k_comp must be >= 1 (got {k_comp})")
    k_comp = int(k_comp)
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
    assert len(sea["comps"]) == SEA_K, f"Legacy packed SkSea tail requires {SEA_K} components, got {len(sea['comps'])}"
    out = [1.0]
    for (a, kx, ky, w, eps) in sea["comps"]:
        out += [a, kx, ky, w, eps]
    assert len(out) == SEA_TAIL_FLOATS
    return out


def sea_to_sk_cut_comps(sea) -> list[dict]:
    """Convert any synthesized irregular sea dict (`synthesize_jonswap` or `synthesize_from_buoy_spectrum`)
    into the runtime-sized `SkCutSeaComp` list of dicts consumed by `sk_step_two_level_6dof_f64`,
    `sk_evolve_two_level_6dof_f64`, and `sk_evolve_two_level_fsi_f64`."""
    if sea is None:
        return []
    u_inf = float(sea["u_inf"])
    out = []
    for c in sea["comps"]:
        amp, kx, ky, om0, eps = c
        out.append({
            "amp": float(amp),
            "kx": float(kx),
            "ky": float(ky),
            "omega0": float(om0),
            "omegaE": float(omega_e_of(c, u_inf)),
            "phase0": float(eps),
        })
    return out


# ---------------------------------------------------------------------------
# Buoy spectrum ingestion, JONSWAP parameter fitting & empirical synthesis
# ---------------------------------------------------------------------------

def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None)
    if fn is not None:
        return float(fn(y, x))
    return float(np.trapz(y, x))


def _circular_weighted_mean_deg(angles_deg: np.ndarray, weights: np.ndarray) -> float:
    ang = np.radians(np.asarray(angles_deg, dtype=np.float64))
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    c = float(np.sum(w * np.cos(ang)))
    s = float(np.sum(w * np.sin(ang)))
    if math.hypot(c, s) < 1e-12:
        return 0.0
    return float(math.degrees(math.atan2(s, c)) % 360.0)


def _spread_s_from_buoy(
    weights: np.ndarray,
    spread_deg: np.ndarray | None = None,
    r1: np.ndarray | None = None,
) -> float | None:
    """Recover Longuet-Higgins cos^(2s)(theta/2) spreading exponent `s` from energy-weighted
    directional spread `sigma_theta` (deg) or NDBC first Fourier directional moment `r1`."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return None
    if r1 is not None:
        r1_a = np.asarray(r1, dtype=np.float64)
        valid = np.isfinite(r1_a) & (r1_a > 0.0) & (r1_a < 1.0) & (w > 0.0)
        if np.any(valid):
            r1_eff = float(np.sum(w[valid] * r1_a[valid]) / np.sum(w[valid]))
            r1_eff = min(max(r1_eff, 0.05), 0.995)
            return float(r1_eff / (1.0 - r1_eff))
    if spread_deg is not None:
        sp_a = np.asarray(spread_deg, dtype=np.float64)
        valid = np.isfinite(sp_a) & (sp_a > 0.0) & (sp_a < 180.0) & (w > 0.0)
        if np.any(valid):
            sig_rad = math.radians(float(np.sum(w[valid] * sp_a[valid]) / np.sum(w[valid])))
            # For cos^(2s)(theta/2): r1 = s/(s+1), circular std sigma = sqrt(2*(1 - r1)) -> s = 2/sigma^2 - 1
            s_est = 2.0 / max(sig_rad * sig_rad, 1e-4) - 1.0
            return float(min(max(s_est, 0.5), 100.0))
    return None


def encounter_heading_from_buoy(mean_wave_dir_from_deg: float, vessel_heading_deg: float = 0.0) -> float:
    """Convert oceanographic wave direction (compass degrees waves come FROM) and vessel heading
    (compass degrees vessel moves TOWARD) into `lam_seakeeping` encounter heading `beta_deg`
    (180 deg = head seas, 135 deg = starboard bow-quartering, 90 deg = beam, 0 deg = following)."""
    # Relative bearing of wave source from vessel bow (0 deg = dead ahead -> beta = 180 deg)
    rel_from_bow = (float(mean_wave_dir_from_deg) - float(vessel_heading_deg)) % 360.0
    return float((180.0 - rel_from_bow) % 360.0)


def parse_ndbc_data_spec_text(text: str, row_index: int = 0) -> dict:
    """Parse NOAA NDBC `.data_spec` raw spectral wave density text:
    `#YY MM DD hh mm sep_freq  E1 (f1) E2 (f2) ...` (where E_i is m^2/Hz, f_i is Hz)."""
    rows = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pairs = re.findall(r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\(\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\)", line)
        if len(pairs) >= 3:
            toks = line.split()
            ts = " ".join(toks[:5]) if len(toks) >= 5 else ""
            s_f = np.array([float(p[0]) for p in pairs], dtype=np.float64)
            f_hz = np.array([float(p[1]) for p in pairs], dtype=np.float64)
            order = np.argsort(f_hz)
            rows.append({
                "timestamp": ts,
                "freq_hz": f_hz[order],
                "S_f": np.maximum(s_f[order], 0.0),
                "dir_deg": None,
                "spread_deg": None,
                "r1": None,
                "format": "ndbc_data_spec",
            })
    if not rows:
        raise ValueError("No valid NDBC .data_spec rows found (expected `E1 (f1) E2 (f2) ...`).")
    if row_index < -len(rows) or row_index >= len(rows):
        raise IndexError(f"row_index {row_index} out of range for {len(rows)} rows")
    return rows[row_index]


def parse_ndbc_swden_text(
    swden_text: str,
    row_index: int = 0,
    swdir_text: str | None = None,
    swr1_text: str | None = None,
) -> dict:
    """Parse NOAA NDBC tabular `.swden` spectral wave density (and optional paired `.swdir` / `.swr1`
    directional files). Header row starts with `#YY MM DD hh [mm] f1 f2 ...`."""
    def _parse_table(txt: str):
        freqs = None
        data_rows = []
        time_cols = 5
        for raw_line in txt.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#") or line.upper().startswith("YY"):
                hdr = line.lstrip("#").split()
                # Find where numeric frequency columns begin
                f_start = None
                for idx, tok in enumerate(hdr):
                    try:
                        float(tok)
                        f_start = idx
                        break
                    except ValueError:
                        continue
                if f_start is not None and len(hdr) - f_start >= 3:
                    time_cols = f_start
                    freqs = np.array([float(t) for t in hdr[f_start:]], dtype=np.float64)
                continue
            if freqs is None:
                continue
            toks = line.split()
            if len(toks) < time_cols + len(freqs):
                continue
            ts = " ".join(toks[:time_cols])
            vals = []
            for t in toks[time_cols : time_cols + len(freqs)]:
                v = float(t)
                vals.append(math.nan if v >= 999.0 else v)
            data_rows.append((ts, np.array(vals, dtype=np.float64)))
        if freqs is None or not data_rows:
            raise ValueError("Could not parse NDBC tabular spectral file.")
        return freqs, data_rows

    f_hz, rows = _parse_table(swden_text)
    if row_index < -len(rows) or row_index >= len(rows):
        raise IndexError(f"row_index {row_index} out of range for {len(rows)} rows")
    ts, s_f = rows[row_index]
    s_f = np.where(np.isfinite(s_f), np.maximum(s_f, 0.0), 0.0)

    dir_deg = None
    if swdir_text is not None:
        f_d, d_rows = _parse_table(swdir_text)
        if len(f_d) == len(f_hz) and row_index < len(d_rows):
            dir_deg = d_rows[row_index][1]
    r1 = None
    if swr1_text is not None:
        f_r, r_rows = _parse_table(swr1_text)
        if len(f_r) == len(f_hz) and row_index < len(r_rows):
            r1 = r_rows[row_index][1]

    order = np.argsort(f_hz)
    return {
        "timestamp": ts,
        "freq_hz": f_hz[order],
        "S_f": s_f[order],
        "dir_deg": None if dir_deg is None else dir_deg[order],
        "spread_deg": None,
        "r1": None if r1 is None else r1[order],
        "format": "ndbc_swden",
    }


def load_buoy_spectrum(
    path: str,
    row_index: int = 0,
    swdir_path: str | None = None,
    swr1_path: str | None = None,
) -> dict:
    """Load a measured 1D or directional ocean buoy wave spectrum from disk.

    Supported formats (auto-detected):
      1. JSON: flat `{"freq_hz": [...], "S_f": [...], ...}` (or `omega`/`S_omega`) or
         Sofar Spotter / CDIP-style `{"frequencyData": [{"frequency", "varianceDensity", ...}]}`.
      2. NOAA NDBC `.data_spec` / `.spec` raw spectral lines `E1 (f1) E2 (f2) ...`.
      3. NOAA NDBC `.swden` tabular spectral density (plus optional `swdir_path`, `swr1_path`).
      4. CSV / TSV with header columns (`freq_hz`/`f`/`frequency`/`omega`, `S_f`/`ef`/`psd`/`density`/`S_omega`,
         optional `dir_deg`/`direction`/`mwd`, optional `spread_deg`/`spread`/`directionalSpread`, optional `r1`).

    Returns a normalized dict with `freq_hz`, `S_f` [m^2/Hz], optional `dir_deg`, `spread_deg`, `r1`.
    """
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    ext = os.path.splitext(path)[1].lower()

    # 1. JSON (flat or Spotter/CDIP frequencyData)
    if ext == ".json" or text.lstrip().startswith("{") or text.lstrip().startswith("["):
        obj = json.loads(text)
        if isinstance(obj, dict) and "data" in obj and isinstance(obj["data"], dict):
            obj = obj["data"]
        if isinstance(obj, dict) and "frequencyData" in obj:
            fd = obj["frequencyData"]
            if isinstance(fd, list) and fd and isinstance(fd[0], dict):
                f_hz = np.array([float(r.get("frequency", r.get("freq_hz", r.get("f")))) for r in fd], dtype=np.float64)
                s_f = np.array([float(r.get("varianceDensity", r.get("S_f", r.get("energy", r.get("psd"))))) for r in fd], dtype=np.float64)
                dir_deg = (
                    np.array([float(r["direction"]) for r in fd], dtype=np.float64)
                    if all("direction" in r and r["direction"] is not None for r in fd)
                    else None
                )
                spread_deg = (
                    np.array([float(r["directionalSpread"]) for r in fd], dtype=np.float64)
                    if all("directionalSpread" in r and r["directionalSpread"] is not None for r in fd)
                    else None
                )
                order = np.argsort(f_hz)
                return {
                    "timestamp": str(obj.get("timestamp", "")),
                    "freq_hz": f_hz[order],
                    "S_f": np.maximum(s_f[order], 0.0),
                    "dir_deg": None if dir_deg is None else dir_deg[order],
                    "spread_deg": None if spread_deg is None else spread_deg[order],
                    "r1": None,
                    "format": "json_frequency_data",
                }
        if isinstance(obj, dict):
            if "freq_hz" in obj or "frequency" in obj or "f" in obj:
                f_hz = np.asarray(obj.get("freq_hz", obj.get("frequency", obj.get("f"))), dtype=np.float64)
                s_f = np.asarray(obj.get("S_f", obj.get("varianceDensity", obj.get("psd", obj.get("ef")))), dtype=np.float64)
            elif "omega" in obj or "omega_rad_s" in obj:
                om = np.asarray(obj.get("omega", obj.get("omega_rad_s")), dtype=np.float64)
                s_om = np.asarray(obj.get("S_omega", obj.get("S_w", obj.get("psd"))), dtype=np.float64)
                f_hz = om / (2.0 * math.pi)
                s_f = s_om * (2.0 * math.pi)
            else:
                raise ValueError(f"Unrecognized JSON buoy spectrum keys: {sorted(obj.keys())}")
            dir_raw = obj.get("dir_deg", obj.get("direction", obj.get("mwd")))
            sp_raw = obj.get("spread_deg", obj.get("directionalSpread", obj.get("spread")))
            r1_raw = obj.get("r1")
            order = np.argsort(f_hz)
            return {
                "timestamp": str(obj.get("timestamp", "")),
                "freq_hz": f_hz[order],
                "S_f": np.maximum(s_f[order], 0.0),
                "dir_deg": None if dir_raw is None else np.asarray(dir_raw, dtype=np.float64)[order],
                "spread_deg": None if sp_raw is None else np.asarray(sp_raw, dtype=np.float64)[order],
                "r1": None if r1_raw is None else np.asarray(r1_raw, dtype=np.float64)[order],
                "format": "json_flat",
            }

    # 2. NDBC `.data_spec` parenthesized `E (f)` pairs
    if re.search(r"\d\s*\(\s*0?\.\d+\s*\)", text):
        return parse_ndbc_data_spec_text(text, row_index=row_index)

    # 3. NDBC `.swden` tabular format
    first_non_empty = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if first_non_empty.startswith("#YY") or first_non_empty.upper().startswith("YY "):
        swdir_txt = open(swdir_path, encoding="utf-8").read() if swdir_path else None
        swr1_txt = open(swr1_path, encoding="utf-8").read() if swr1_path else None
        return parse_ndbc_swden_text(text, row_index=row_index, swdir_text=swdir_txt, swr1_text=swr1_txt)

    # 4. CSV / TSV
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    delim = "," if "," in lines[0] else ("\t" if "\t" in lines[0] else None)
    if delim is not None:
        reader = csv.DictReader(lines, delimiter=delim)
        rows_d = list(reader)
    else:
        hdr = lines[0].split()
        rows_d = [dict(zip(hdr, ln.split())) for ln in lines[1:]]
    if not rows_d:
        raise ValueError(f"Empty buoy spectrum table in {path}")
    cols = {k.strip().lower(): k for k in rows_d[0].keys() if k is not None}

    def _pick(cands):
        for c in cands:
            if c in cols:
                return cols[c]
        return None

    c_f = _pick(["freq_hz", "frequency_hz", "frequency", "freq", "f"])
    c_om = _pick(["omega_rad_s", "omega", "w"])
    c_sf = _pick(["s_f", "sf", "ef", "variancedensity", "variance_density", "psd", "density", "energy", "e"])
    c_som = _pick(["s_omega", "s_w", "somega"])
    c_dir = _pick(["dir_deg", "direction", "mwd", "dir", "mean_dir_deg"])
    c_sp = _pick(["spread_deg", "directionalspread", "directional_spread", "spread", "sigma_deg"])
    c_r1 = _pick(["r1"])

    if c_f is not None and c_sf is not None:
        f_hz = np.array([float(r[c_f]) for r in rows_d], dtype=np.float64)
        s_f = np.array([float(r[c_sf]) for r in rows_d], dtype=np.float64)
    elif c_om is not None and (c_som is not None or c_sf is not None):
        om = np.array([float(r[c_om]) for r in rows_d], dtype=np.float64)
        s_om = np.array([float(r[c_som or c_sf]) for r in rows_d], dtype=np.float64)
        f_hz = om / (2.0 * math.pi)
        s_f = s_om * (2.0 * math.pi)
    else:
        raise ValueError(f"Could not find frequency/PSD columns in {path}; columns={sorted(cols.keys())}")

    dir_deg = np.array([float(r[c_dir]) for r in rows_d], dtype=np.float64) if c_dir else None
    spread_deg = np.array([float(r[c_sp]) for r in rows_d], dtype=np.float64) if c_sp else None
    r1 = np.array([float(r[c_r1]) for r in rows_d], dtype=np.float64) if c_r1 else None
    order = np.argsort(f_hz)
    return {
        "timestamp": "",
        "freq_hz": f_hz[order],
        "S_f": np.maximum(s_f[order], 0.0),
        "dir_deg": None if dir_deg is None else dir_deg[order],
        "spread_deg": None if spread_deg is None else spread_deg[order],
        "r1": None if r1 is None else r1[order],
        "format": "csv",
    }


def fit_jonswap_from_buoy_spectrum(
    freq_hz,
    s_f,
    *,
    dir_deg=None,
    spread_deg=None,
    r1=None,
    vessel_heading_deg: float = 0.0,
    froude_scale: float = 1.0,
    preserve_hs: bool = True,
    gamma_bounds: tuple[float, float] = (1.0, 10.0),
) -> dict:
    """Fit JONSWAP parameters `(hs, tp, gamma)` (and optional directional `beta_deg`, `spread_s`)
    directly to a measured 1D/directional buoy spectrum `(freq_hz [Hz], s_f [m^2/Hz])`.

    If `froude_scale > 1.0` (ratio `L_full / L_model`), returns model-scale `(hs, tp)` alongside
    full-scale `(hs_full, tp_full)` using exact Froude similarity (`hs / scale`, `tp / sqrt(scale)`).
    """
    if froude_scale <= 0.0:
        raise ValueError(f"froude_scale must be > 0 (got {froude_scale})")
    f_arr = np.asarray(freq_hz, dtype=np.float64)
    sf_arr = np.maximum(np.asarray(s_f, dtype=np.float64), 0.0)
    mask = np.isfinite(f_arr) & np.isfinite(sf_arr) & (f_arr > 0.0)
    if np.count_nonzero(mask) < 3:
        raise ValueError("Need at least 3 positive finite frequency bins to fit a buoy spectrum.")
    f_arr = f_arr[mask]
    sf_arr = sf_arr[mask]
    order = np.argsort(f_arr)
    f_arr = f_arr[order]
    sf_arr = sf_arr[order]

    omega = 2.0 * math.pi * f_arr
    s_om = sf_arr / (2.0 * math.pi)
    m0 = _trapz(s_om, omega)
    if m0 <= 0.0:
        raise ValueError("Buoy spectrum has zero integrated energy (m0 <= 0).")
    m1 = _trapz(omega * s_om, omega)
    m2 = _trapz(omega * omega * s_om, omega)
    hs_full = 4.0 * math.sqrt(m0)
    tm_full = 2.0 * math.pi * m0 / max(m1, 1e-12)
    tz_full = 2.0 * math.pi * math.sqrt(m0 / max(m2, 1e-12))

    # Trapezoidal integration weights per bin for continuous L2 spectral error
    dw = np.zeros_like(omega)
    dw[0] = 0.5 * (omega[1] - omega[0])
    dw[-1] = 0.5 * (omega[-1] - omega[-2])
    dw[1:-1] = 0.5 * (omega[2:] - omega[:-2])
    bin_energy = s_om * dw

    i_pk = int(np.argmax(s_om))
    wp_init = float(omega[i_pk])
    tp_raw = 2.0 * math.pi / wp_init

    # Count distinct local peaks >= 25% of global max to flag bimodal (swell + wind-sea) spectra
    n_peaks = 0
    for idx in range(1, len(s_om) - 1):
        if s_om[idx] > s_om[idx - 1] and s_om[idx] >= s_om[idx + 1] and s_om[idx] >= 0.25 * s_om[i_pk]:
            n_peaks += 1

    s_norm_sq = float(np.sum(dw * (s_om - np.sum(bin_energy) / max(float(np.sum(dw)), 1e-12)) ** 2))
    g_lo, g_hi = float(gamma_bounds[0]), float(gamma_bounds[1])

    def _eval_loss(tp_val: float, gamma_val: float) -> tuple[float, float]:
        s_mod = jonswap(omega, hs_full, tp_val, gamma_val)
        if preserve_hs:
            scale_h = 1.0
        else:
            denom = float(np.sum(dw * s_mod * s_mod))
            scale_h = math.sqrt(max(float(np.sum(dw * s_om * s_mod)) / max(denom, 1e-18), 1e-6))
        diff = (scale_h * scale_h) * s_mod - s_om
        return float(np.sum(dw * diff * diff)), hs_full * scale_h

    # Coarse 2D grid around spectral peak, then multi-scale coordinate zoom
    tp_lo = max(2.0 * math.pi / float(omega[-1]), 0.65 * tp_raw)
    tp_hi = min(2.0 * math.pi / float(omega[0]), 1.45 * tp_raw)
    best_tp = tp_raw
    best_g = 3.3
    best_loss, best_hs = _eval_loss(best_tp, best_g)

    for tp_try in np.linspace(tp_lo, tp_hi, 33):
        for g_try in np.linspace(g_lo, g_hi, 25):
            loss, h_try = _eval_loss(float(tp_try), float(g_try))
            if loss < best_loss:
                best_loss, best_tp, best_g, best_hs = loss, float(tp_try), float(g_try), h_try

    step_tp = (tp_hi - tp_lo) / 16.0
    step_g = (g_hi - g_lo) / 12.0
    for _ in range(12):
        improved = False
        for dtp in (-step_tp, 0.0, step_tp):
            tp_try = min(max(best_tp + dtp, tp_lo), tp_hi)
            for dg in (-step_g, 0.0, step_g):
                g_try = min(max(best_g + dg, g_lo), g_hi)
                loss, h_try = _eval_loss(tp_try, g_try)
                if loss < best_loss - 1e-15:
                    best_loss, best_tp, best_g, best_hs = loss, tp_try, g_try, h_try
                    improved = True
        if not improved:
            step_tp *= 0.5
            step_g *= 0.5

    r2 = 1.0 - best_loss / max(s_norm_sq, 1e-18)
    rmse = math.sqrt(best_loss / max(float(np.sum(dw)), 1e-12))

    # Optional directional statistics
    mean_dir_deg = None
    beta_deg = None
    if dir_deg is not None:
        d_arr = np.asarray(dir_deg, dtype=np.float64)[mask][order]
        valid_d = np.isfinite(d_arr)
        if np.any(valid_d):
            mean_dir_deg = _circular_weighted_mean_deg(d_arr[valid_d], bin_energy[valid_d])
            beta_deg = encounter_heading_from_buoy(mean_dir_deg, vessel_heading_deg=vessel_heading_deg)

    sp_arr = None if spread_deg is None else np.asarray(spread_deg, dtype=np.float64)[mask][order]
    r1_arr = None if r1 is None else np.asarray(r1, dtype=np.float64)[mask][order]
    spread_s = _spread_s_from_buoy(bin_energy, spread_deg=sp_arr, r1=r1_arr)

    return {
        "hs": best_hs / float(froude_scale),
        "tp": best_tp / math.sqrt(float(froude_scale)),
        "gamma": best_g,
        "hs_full": best_hs,
        "tp_full": best_tp,
        "tp_raw_full": tp_raw,
        "tm_full": tm_full,
        "tz_full": tz_full,
        "froude_scale": float(froude_scale),
        "r2": float(r2),
        "rmse": float(rmse),
        "n_peaks": int(n_peaks),
        "bimodal_warning": bool(n_peaks >= 2 and r2 < 0.85),
        "mean_wave_dir_deg": mean_dir_deg,
        "vessel_heading_deg": float(vessel_heading_deg),
        "beta_deg": beta_deg,
        "spread_s": spread_s,
    }


def synthesize_from_buoy_spectrum(
    buoy: dict,
    h: float,
    u_inf: float,
    *,
    mode: str = "jonswap",
    k_comp: int = SEA_K,
    vessel_heading_deg: float = 0.0,
    beta_deg: float | None = None,
    spread_s: float | None = None,
    use_buoy_spread: bool = True,
    froude_scale: float = 1.0,
    w_lo_over_wp: float = 0.65,
    w_hi_over_wp: float = 2.6,
    seed: int = 1,
) -> dict:
    """Synthesize irregular Airy sea components directly from a loaded buoy spectrum dict.

    - `mode == "jonswap"` (default): fits `(Hs, Tp, gamma)` (+ directional `beta_deg`, `spread_s`) via
      `fit_jonswap_from_buoy_spectrum`, applies `froude_scale`, and calls `synthesize_jonswap`.
    - `mode == "empirical"`: discretizes the measured buoy spectral density `S(omega)` directly into
      `k_comp` jittered bands (preserving bimodal swell + wind-sea energy without parametric assumptions),
      applying Froude scaling `omega_m = omega * sqrt(scale)`, `S_m(omega_m) = S(omega) / scale^(5/2)`.
    """
    fit = fit_jonswap_from_buoy_spectrum(
        buoy["freq_hz"],
        buoy["S_f"],
        dir_deg=buoy.get("dir_deg"),
        spread_deg=buoy.get("spread_deg"),
        r1=buoy.get("r1"),
        vessel_heading_deg=vessel_heading_deg,
        froude_scale=froude_scale,
    )
    beta_use = float(beta_deg) if beta_deg is not None else (
        float(fit["beta_deg"]) if fit["beta_deg"] is not None else 180.0
    )
    if spread_s is not None:
        s_use = float(spread_s)
    elif use_buoy_spread and fit["spread_s"] is not None:
        s_use = float(fit["spread_s"])
    else:
        s_use = None

    if mode == "jonswap":
        sea = synthesize_jonswap(
            hs=fit["hs"],
            tp=fit["tp"],
            gamma=fit["gamma"],
            beta_deg=beta_use,
            h=h,
            u_inf=u_inf,
            k_comp=k_comp,
            w_lo_over_wp=w_lo_over_wp,
            w_hi_over_wp=w_hi_over_wp,
            seed=seed,
            spread_s=s_use,
        )
        sea["buoy_fit"] = fit
        sea["source_mode"] = "buoy_jonswap"
        return sea

    if mode != "empirical":
        raise ValueError(f"Unknown buoy synthesis mode {mode!r}; expected 'jonswap' or 'empirical'")

    # Direct empirical buoy spectrum discretization (exact energy preservation for bimodal seas)
    k_comp = int(k_comp)
    if k_comp < 1:
        raise ValueError(f"k_comp must be >= 1 (got {k_comp})")
    rng = np.random.default_rng(seed)
    f_arr = np.asarray(buoy["freq_hz"], dtype=np.float64)
    sf_arr = np.maximum(np.asarray(buoy["S_f"], dtype=np.float64), 0.0)
    # Froude scaling to model scale: omega_m = omega * sqrt(L_s), S_m(omega_m) = S(omega) / L_s^(5/2)
    om_m = 2.0 * math.pi * f_arr * math.sqrt(float(froude_scale))
    s_om_m = (sf_arr / (2.0 * math.pi)) / (float(froude_scale) ** 2.5)

    # Trim negligible tails (< 0.1% of peak) so the K bands concentrate where wave energy lives
    s_pk = float(np.max(s_om_m))
    active = np.nonzero(s_om_m >= 1e-3 * s_pk)[0]
    i0 = max(0, int(active[0]) - 1) if len(active) else 0
    i1 = min(len(om_m) - 1, int(active[-1]) + 1) if len(active) else len(om_m) - 1
    w_lo, w_hi = float(om_m[i0]), float(om_m[i1])
    dw = (w_hi - w_lo) / k_comp

    dir_arr = None if buoy.get("dir_deg") is None else np.asarray(buoy["dir_deg"], dtype=np.float64)
    freq = []
    for i in range(k_comp):
        w = w_lo + (i + rng.uniform(0.15, 0.85)) * dw
        s_w = float(np.interp(w, om_m, s_om_m, left=0.0, right=0.0))
        amp = math.sqrt(2.0 * max(s_w, 0.0) * dw)
        eps = float(rng.uniform(0.0, 2.0 * math.pi))
        freq.append((w, amp, wavenumber(w, h), eps))

    # Renormalize total discrete m0 to match exact integrated buoy Hs_model
    m0_raw = 0.5 * sum(c[1] ** 2 for c in freq)
    m0_tgt = (fit["hs"] ** 2) / 16.0
    amp_scale = math.sqrt(m0_tgt / max(m0_raw, 1e-18))

    if s_use is None:
        thetas = np.zeros(k_comp)
    else:
        th_grid = np.linspace(-math.pi, math.pi, 20001)
        cdf = np.cumsum(np.cos(0.5 * th_grid) ** (2.0 * s_use))
        cdf /= cdf[-1]
        u = (rng.permutation(k_comp) + rng.uniform(0.0, 1.0, k_comp)) / k_comp
        thetas = np.interp(u, cdf, th_grid)

    comps = []
    betas = []
    for i, (w, amp, k, eps) in enumerate(freq):
        if dir_arr is not None and beta_deg is None:
            # Interpolate per-frequency mean wave direction via unit vector (handles 0/360 wrap)
            rad_d = np.radians(dir_arr)
            cx = float(np.interp(w, om_m, np.cos(rad_d)))
            sy = float(np.interp(w, om_m, np.sin(rad_d)))
            d_i = math.degrees(math.atan2(sy, cx)) % 360.0
            base_beta = encounter_heading_from_buoy(d_i, vessel_heading_deg=vessel_heading_deg)
        else:
            base_beta = beta_use
        beta_i = base_beta + math.degrees(float(thetas[i]))
        alpha_w = math.radians(180.0 - beta_i)
        a_sc = amp * amp_scale
        comps.append((a_sc, k * math.cos(alpha_w), k * math.sin(alpha_w), w, eps))
        betas.append(beta_i)

    m0_disc = 0.5 * sum(c[0] ** 2 for c in comps)
    return {
        "hs": fit["hs"],
        "tp": fit["tp"],
        "gamma": fit["gamma"],
        "beta_deg": beta_use,
        "spread_s": s_use,
        "component_beta_deg": betas,
        "depth_h": h,
        "u_inf": u_inf,
        "seed": seed,
        "omega_range": (w_lo, w_hi),
        "d_omega": dw,
        "hs_discrete": 4.0 * math.sqrt(m0_disc),
        "comps": comps,
        "buoy_fit": fit,
        "source_mode": "buoy_empirical",
    }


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


def _self_test() -> int:
    import tempfile

    # 1. Exact recovery of JONSWAP (Hs, Tp, gamma) + directional (beta, spread_s) from NDBC-like frequency grid
    f_hz = np.array([
        0.0325, 0.0375, 0.0425, 0.0475, 0.0525, 0.0575, 0.0625, 0.0675, 0.0725, 0.0775,
        0.0825, 0.0875, 0.0925, 0.1000, 0.1100, 0.1200, 0.1300, 0.1400, 0.1500, 0.1600,
        0.1700, 0.1800, 0.1900, 0.2000, 0.2100, 0.2200, 0.2300, 0.2400, 0.2500, 0.2600,
        0.2700, 0.2800, 0.2900, 0.3000, 0.3100, 0.3200, 0.3300, 0.3400, 0.3500, 0.3650,
        0.3850, 0.4050, 0.4250, 0.4450, 0.4650, 0.4850,
    ], dtype=np.float64)
    hs_true, tp_true, gamma_true = 2.40, 8.20, 3.30
    s_f_true = jonswap(2.0 * math.pi * f_hz, hs_true, tp_true, gamma_true) * (2.0 * math.pi)
    dir_true = np.full_like(f_hz, 315.0)  # NW waves (from 315 deg)
    s_true = 8.0
    r1_true = np.full_like(f_hz, s_true / (s_true + 1.0))
    spread_deg_true = np.full_like(f_hz, math.degrees(math.sqrt(2.0 * (1.0 - s_true / (s_true + 1.0)))))

    fit = fit_jonswap_from_buoy_spectrum(
        f_hz, s_f_true, dir_deg=dir_true, r1=r1_true, vessel_heading_deg=270.0, froude_scale=40.0
    )
    assert abs(fit["hs_full"] - hs_true) / hs_true < 0.02, f"Hs recovery err: {fit}"
    assert abs(fit["tp_full"] - tp_true) / tp_true < 0.01, f"Tp recovery err: {fit}"
    assert abs(fit["gamma"] - gamma_true) / gamma_true < 0.05, f"gamma recovery err: {fit}"
    assert fit["r2"] > 0.995, f"Low R^2: {fit['r2']}"
    assert abs(fit["beta_deg"] - 135.0) < 1e-6, f"Expected starboard bow-quartering 135 deg, got {fit['beta_deg']}"
    assert abs(fit["spread_s"] - s_true) < 1e-6, f"Expected spread_s=8.0, got {fit['spread_s']}"
    assert abs(fit["hs"] - fit["hs_full"] / 40.0) < 1e-12
    assert abs(fit["tp"] - fit["tp_full"] / math.sqrt(40.0)) < 1e-12

    # 2. Round-trip all 4 file formats (NDBC .data_spec, NDBC .swden, CSV, Spotter/CDIP JSON)
    with tempfile.TemporaryDirectory() as td:
        # 2a. NDBC .data_spec
        p_dspec = os.path.join(td, "46026.data_spec")
        pairs = " ".join(f"{s:.5f} ({f:.4f})" for f, s in zip(f_hz, s_f_true))
        with open(p_dspec, "w", encoding="utf-8") as fh:
            fh.write("#YY  MM DD hh mm sep_freq  <spec_1> (freq_1) ...\n")
            fh.write(f"2026 12 21 18 00 0.145 {pairs}\n")
        b_dspec = load_buoy_spectrum(p_dspec)
        assert b_dspec["format"] == "ndbc_data_spec" and len(b_dspec["freq_hz"]) == len(f_hz)

        # 2b. NDBC .swden + .swdir + .swr1
        p_swden = os.path.join(td, "46026.swden")
        p_swdir = os.path.join(td, "46026.swdir")
        p_swr1 = os.path.join(td, "46026.swr1")
        hdr = "#YY  MM DD hh mm " + " ".join(f"{f:.4f}" for f in f_hz) + "\n"
        with open(p_swden, "w", encoding="utf-8") as fh:
            fh.write(hdr + "2026 12 21 18 00 " + " ".join(f"{s:.5f}" for s in s_f_true) + "\n")
        with open(p_swdir, "w", encoding="utf-8") as fh:
            fh.write(hdr + "2026 12 21 18 00 " + " ".join(f"{d:.1f}" for d in dir_true) + "\n")
        with open(p_swr1, "w", encoding="utf-8") as fh:
            fh.write(hdr + "2026 12 21 18 00 " + " ".join(f"{r:.4f}" for r in r1_true) + "\n")
        b_sw = load_buoy_spectrum(p_swden, swdir_path=p_swdir, swr1_path=p_swr1)
        assert b_sw["format"] == "ndbc_swden" and b_sw["dir_deg"] is not None and b_sw["r1"] is not None

        # 2c. CSV
        p_csv = os.path.join(td, "buoy.csv")
        with open(p_csv, "w", encoding="utf-8") as fh:
            fh.write("freq_hz,S_f,dir_deg,spread_deg\n")
            for f, s, d, sp in zip(f_hz, s_f_true, dir_true, spread_deg_true):
                fh.write(f"{f:.5f},{s:.6f},{d:.2f},{sp:.6f}\n")
        b_csv = load_buoy_spectrum(p_csv)
        fit_csv = fit_jonswap_from_buoy_spectrum(
            b_csv["freq_hz"], b_csv["S_f"], dir_deg=b_csv["dir_deg"], spread_deg=b_csv["spread_deg"], vessel_heading_deg=270.0
        )
        assert abs(fit_csv["spread_s"] - s_true) < 1e-4, f"CSV spread_s err: {fit_csv['spread_s']}"

        # 2d. Spotter/CDIP JSON
        p_json = os.path.join(td, "spotter.json")
        with open(p_json, "w", encoding="utf-8") as fh:
            json.dump({
                "timestamp": "2026-12-21T18:00:00Z",
                "frequencyData": [
                    {"frequency": float(f), "varianceDensity": float(s), "direction": float(d), "directionalSpread": float(sp)}
                    for f, s, d, sp in zip(f_hz, s_f_true, dir_true, spread_deg_true)
                ],
            }, fh)
        b_json = load_buoy_spectrum(p_json)
        sea_j = synthesize_from_buoy_spectrum(b_json, h=1.25, u_inf=1.0, mode="jonswap", k_comp=24, vessel_heading_deg=270.0, froude_scale=40.0)
        sea_e = synthesize_from_buoy_spectrum(b_json, h=1.25, u_inf=1.0, mode="empirical", k_comp=24, vessel_heading_deg=270.0, froude_scale=40.0)
        assert len(sea_to_sk_cut_comps(sea_j)) == 24
        assert abs(sea_e["hs_discrete"] - sea_j["hs"]) / sea_j["hs"] < 1e-6

    # 3. Bimodal swell + wind-sea detection & empirical energy conservation
    s_bimodal = (
        jonswap(2.0 * math.pi * f_hz, 1.5, 13.0, 4.0)
        + jonswap(2.0 * math.pi * f_hz, 1.6, 5.5, 2.5)
    ) * (2.0 * math.pi)
    fit_bi = fit_jonswap_from_buoy_spectrum(f_hz, s_bimodal, froude_scale=30.0)
    assert fit_bi["n_peaks"] >= 2, f"Expected bimodal peak detection, got {fit_bi}"
    sea_bi = synthesize_from_buoy_spectrum(
        {"freq_hz": f_hz, "S_f": s_bimodal, "dir_deg": None, "spread_deg": None, "r1": None},
        h=1.25, u_inf=1.0, mode="empirical", k_comp=32, froude_scale=30.0,
    )
    assert abs(sea_bi["hs_discrete"] - fit_bi["hs"]) / fit_bi["hs"] < 1e-6

    print(
        f"irregular_sea self-test PASS: JONSWAP recovery Hs={fit['hs_full']:.3f}m (true {hs_true}), "
        f"Tp={fit['tp_full']:.3f}s (true {tp_true}), gamma={fit['gamma']:.2f} (true {gamma_true}), "
        f"R2={fit['r2']:.5f}, beta={fit['beta_deg']:.1f}deg, s={fit['spread_s']:.2f}; "
        f"NDBC .data_spec/.swden + CSV + Spotter JSON + bimodal empirical all verified."
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="JONSWAP & ocean buoy spectrum synthesis utilities.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in buoy parsing & JONSWAP fitting tests")
    ap.add_argument("--buoy-spec", default=None, help="Path to buoy spectrum file to inspect & fit JONSWAP")
    ap.add_argument("--row-index", type=int, default=0, help="Row index for multi-row NDBC files (default: 0)")
    ap.add_argument("--vessel-heading", type=float, default=0.0, help="Vessel compass heading deg (default: 0)")
    ap.add_argument("--froude-scale", type=float, default=1.0, help="Froude length scale L_full/L_model (default: 1.0)")
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(_self_test())
    if args.buoy_spec:
        buoy = load_buoy_spectrum(args.buoy_spec, row_index=args.row_index)
        fit = fit_jonswap_from_buoy_spectrum(
            buoy["freq_hz"], buoy["S_f"],
            dir_deg=buoy.get("dir_deg"), spread_deg=buoy.get("spread_deg"), r1=buoy.get("r1"),
            vessel_heading_deg=args.vessel_heading, froude_scale=args.froude_scale,
        )
        print(json.dumps(fit, indent=2))
        raise SystemExit(0)
    ap.print_help()
