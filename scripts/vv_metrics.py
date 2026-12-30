#!/usr/bin/env python3
"""Continuous Validation Metrics (V in [0, 1]) & Frequency-Domain Seakeeping Metrics.

Pure Python standard-library implementation of Oberkampf & Trucano (2002, SAND2002-0529 /
*Prog. Aerosp. Sci.* 38(3):209-272, §§4.6-4.7 & §5 p. 91) continuous validation metrics:

  - Decouples quantitative **validation measurement** (how closely the model agrees with
    experiment, expressed continuously as V in [0, 1]) from binary **qualification gates**
    (whether that agreement is adequate for an intended engineering application).
  - Eq. (16): Discrete non-canceling continuous metric
        V = 1 - (1/n) * sum_i tanh(|y_i - Y_i| / s_i)
  - Eq. (18): Curve-integrated non-canceling continuous metric over non-uniform abscissa x
        V = 1 - (1 / (x_u - x_l)) * integral_{x_l}^{x_u} tanh(|y(x) - Y(x)| / s(x)) dx
  - Eq. (22): Finite-sample Student-t confidence-penalized metric incorporating experimental
    random standard deviation s_exp, replicate count N (df = N - 1), and optional correlated
    bias b_exp — strictly WITHOUT lumping deterministic numerical bias E4 into random noise.
  - Nondeterministic computational ensemble support (§4.5): evaluates V across input-UQ
    ensemble realizations (e.g., LHS samples from `scripts/vv_uq_ensemble.py`).
  - Frequency-domain spectral / modal validation metric (§5, p. 91): phase-invariant
    amplitude-spectrum, modal-energy (m0), and peak-frequency comparison for periodic and
    irregular wave / seakeeping time series, plus curve-integrated RAO transfer-function V.

Imports nothing outside the Python standard library so `scripts/scorecard.py` remains
zero-dependency and runnable on any machine without NumPy, SciPy, a compiler, or a GPU.
"""
from __future__ import annotations

import math
from typing import Any, Sequence


# ============================================================================
# 1. Pure-Stdlib Probability Quantiles (Normal & Student-t)
# ============================================================================

def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam rational approximation, relative error < 1.15e-9)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie in (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for the regularized incomplete beta function I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: int | float) -> float:
    """Cumulative distribution function of Student's t distribution with `df` degrees of freedom."""
    if isinstance(df, bool) or not isinstance(df, (int, float)) or math.isnan(df) or df <= 0:
        raise ValueError(f"df must be > 0 (or +inf), got {df!r}")
    if math.isinf(df) or df >= 1.0e7:
        return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))
    x = df / (df + t * t)
    ib = _betainc(0.5 * df, 0.5, x)
    return 1.0 - 0.5 * ib if t >= 0.0 else 0.5 * ib


def student_t_ppf(p: float, df: int | float | None) -> float:
    """Inverse Student-t CDF (quantile) for probability p in (0, 1) and degrees of freedom df.

    Passing `df=None` or `df=math.inf` returns the standard normal quantile z_p.
    Uses exact closed forms for df = 1 and df = 2, normal limit for df >= 1e7, and bracketed
    bisection for all other positive df (accuracy < 1e-10).
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie in (0, 1), got {p}")
    if df is None:
        return _norm_ppf(p)
    if isinstance(df, bool) or not isinstance(df, (int, float)) or math.isnan(df) or df <= 0:
        raise ValueError(f"df must be > 0 (or +inf / None), got {df!r}")
    if math.isinf(df) or df >= 1.0e7:
        return _norm_ppf(p)
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, df)
    if df == 1:
        return math.tan(math.pi * (p - 0.5))
    if df == 2:
        a = 2.0 * p - 1.0
        return math.sqrt(2.0) * a / math.sqrt(max(1.0 - a * a, 1e-300))

    # Bracket starting from normal quantile (Student-t tail is always heavier than normal)
    lo = max(0.0, _norm_ppf(p))
    hi = max(lo * 1.5, 2.0)
    while student_t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


# ============================================================================
# 2. Zero-Safe Scale Normalization
# ============================================================================

def safe_scale(reference: float, scale: float | None = None, floor: float = 1e-12) -> float:
    """Zero-safe normalization scale for scalar discrepancies.

    Uses explicit `scale` when provided (> 0 and finite); otherwise falls back to
    `max(abs(reference), floor)` so near-zero references cannot trigger division by zero.
    """
    if scale is not None:
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"scale must be finite and > 0, got {scale}")
        return float(scale)
    if not math.isfinite(reference):
        raise ValueError(f"reference must be finite, got {reference}")
    return max(abs(float(reference)), floor)


def curve_scales(
    y_ref: Sequence[float],
    mode: str = "pointwise_guarded",
    guard_frac: float = 0.1,
    floor: float = 1e-12,
) -> list[float]:
    """Compute per-point zero-safe normalization scales for a reference curve Y(x).

    Modes:
      - `pointwise_guarded` (default): max(|Y_i|, guard_frac * max_j |Y_j|, floor).
        Preserves exact pointwise relative normalization |Y_i| away from zero crossings
        while capping blow-up smoothly when Y(x) crosses zero (e.g. trim angle, side force
        at beta = 0, added resistance tail).
      - `rms`: constant RMS scale sqrt(mean(Y^2)) across the curve.
      - `max_abs`: constant peak scale max_j |Y_j| across the curve.
    """
    if not y_ref:
        raise ValueError("y_ref must be non-empty")
    vals = [float(v) for v in y_ref]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("y_ref contains non-finite values")
    peak = max(abs(v) for v in vals)
    if mode == "pointwise_guarded":
        guard = max(guard_frac * peak, floor)
        return [max(abs(v), guard) for v in vals]
    if mode == "rms":
        rms = math.sqrt(sum(v * v for v in vals) / len(vals))
        s = max(rms, floor)
        return [s] * len(vals)
    if mode == "max_abs":
        s = max(peak, floor)
        return [s] * len(vals)
    raise ValueError(f"Unknown scale_mode {mode!r}; expected 'pointwise_guarded', 'rms', or 'max_abs'")


def _resolve_scales(
    y_ref: Sequence[float],
    scales: Sequence[float] | float | None,
    scale_mode: str,
    floor: float = 1e-12,
) -> list[float]:
    n = len(y_ref)
    if scales is None:
        return curve_scales(y_ref, mode=scale_mode, floor=floor)
    if isinstance(scales, (int, float)) and not isinstance(scales, bool):
        s = safe_scale(0.0, scale=float(scales), floor=floor)
        return [s] * n
    s_list = [safe_scale(0.0, scale=float(s), floor=floor) for s in scales]
    if len(s_list) != n:
        raise ValueError(f"scales length ({len(s_list)}) must match y_ref length ({n})")
    return s_list


def _trapz(x: Sequence[float], f: Sequence[float]) -> float:
    """Trapezoidal integral over strictly increasing abscissa x (pure stdlib)."""
    if len(x) != len(f) or len(x) < 2:
        raise ValueError("Curve integration requires matching x and f sequences of length >= 2")
    area = 0.0
    for i in range(len(x) - 1):
        dx = float(x[i + 1]) - float(x[i])
        if dx <= 0.0 or not math.isfinite(dx):
            raise ValueError(f"x must be strictly increasing and finite at index {i}: {x[i]} -> {x[i + 1]}")
        area += 0.5 * (float(f[i]) + float(f[i + 1])) * dx
    return area


# ============================================================================
# 3. Oberkampf & Trucano (2002) Continuous Validation Metrics V in [0, 1]
# ============================================================================

def metric_discrete(
    y_sim: Sequence[float],
    y_ref: Sequence[float],
    scales: Sequence[float] | float | None = None,
    scale_mode: str = "pointwise_guarded",
) -> float:
    """Oberkampf & Trucano (2002, Eq. 16) discrete non-canceling validation metric V in [0, 1].

        V = 1 - (1/n) * sum_{i=1}^n tanh(|y_i - Y_i| / s_i)

    Properties:
      - V in [0, 1], with V = 1 iff y_i == Y_i for all i.
      - Strictly monotonically decreasing in every |y_i - Y_i|.
      - Non-canceling: positive and negative discrepancies never cancel.
    """
    if len(y_sim) != len(y_ref) or not y_sim:
        raise ValueError("y_sim and y_ref must be non-empty sequences of equal length")
    ys = [float(v) for v in y_sim]
    yr = [float(v) for v in y_ref]
    if not (all(math.isfinite(v) for v in ys) and all(math.isfinite(v) for v in yr)):
        raise ValueError("y_sim and y_ref must contain only finite values")
    sc = _resolve_scales(yr, scales, scale_mode)
    mean_tanh = sum(math.tanh(abs(a - b) / s) for a, b, s in zip(ys, yr, sc)) / len(ys)
    return max(0.0, min(1.0, 1.0 - mean_tanh))


def metric_curve(
    x: Sequence[float],
    y_sim: Sequence[float],
    y_ref: Sequence[float],
    scales: Sequence[float] | float | None = None,
    scale_mode: str = "pointwise_guarded",
) -> float:
    """Oberkampf & Trucano (2002, Eq. 18) curve-integrated validation metric V in [0, 1].

        V = 1 - (1 / (x_u - x_l)) * integral_{x_l}^{x_u} tanh(|y(x) - Y(x)| / s(x)) dx

    Evaluated via trapezoidal quadrature over strictly increasing abscissa `x`.
    """
    if not (len(x) == len(y_sim) == len(y_ref)) or len(x) < 2:
        raise ValueError("x, y_sim, and y_ref must have identical length >= 2")
    ys = [float(v) for v in y_sim]
    yr = [float(v) for v in y_ref]
    if not (all(math.isfinite(v) for v in ys) and all(math.isfinite(v) for v in yr)):
        raise ValueError("y_sim and y_ref must contain only finite values")
    sc = _resolve_scales(yr, scales, scale_mode)
    integrand = [math.tanh(abs(a - b) / s) for a, b, s in zip(ys, yr, sc)]
    span = float(x[-1]) - float(x[0])
    if span <= 0.0 or not math.isfinite(span):
        raise ValueError("x span must be positive and finite")
    avg_tanh = _trapz(x, integrand) / span
    return max(0.0, min(1.0, 1.0 - avg_tanh))


def metric_student_t(
    y_sim: Sequence[float],
    y_ref: Sequence[float],
    std_exp: Sequence[float] | float,
    n_replicates: Sequence[int | float | None] | int | float | None,
    confidence: float = 0.95,
    bias_exp: Sequence[float] | float | None = None,
    scales: Sequence[float] | float | None = None,
    scale_mode: str = "pointwise_guarded",
    x: Sequence[float] | None = None,
) -> float:
    """Oberkampf & Trucano (2002, Eq. 22, Fig. 12) finite-sample Student-t validation metric V in [0, 1].

    Incorporates experimental random sample standard deviation `std_exp`, replicate count `N`
    (df = N - 1, via Student-t confidence half-width t_{alpha/2, N-1} * std_exp / sqrt(N)),
    and optional correlated experimental bias `bias_exp` (combined in quadrature with the
    random CI half-width). Explicitly excludes deterministic numerical bias E4, which is
    reported separately per §4.7.1 Property 1.

    As N -> inf (with bias_exp = 0), converges monotonically from below to Eq. (16) / Eq. (18).
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}")
    if len(y_sim) != len(y_ref) or not y_sim:
        raise ValueError("y_sim and y_ref must be non-empty sequences of equal length")
    n = len(y_sim)
    ys = [float(v) for v in y_sim]
    yr = [float(v) for v in y_ref]
    if not (all(math.isfinite(v) for v in ys) and all(math.isfinite(v) for v in yr)):
        raise ValueError("y_sim and y_ref must contain only finite values")

    def _broadcast_num(val: Sequence[float] | float | None, default: float = 0.0) -> list[float]:
        if val is None:
            return [default] * n
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fv = float(val)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"Uncertainty value must be finite >= 0, got {val}")
            return [fv] * n
        out = [float(v) for v in val]
        if len(out) != n:
            raise ValueError(f"Sequence length ({len(out)}) must match y_ref length ({n})")
        if any(not math.isfinite(v) or v < 0.0 for v in out):
            raise ValueError("Uncertainty sequence must contain finite values >= 0")
        return out

    stds = _broadcast_num(std_exp)
    biases = _broadcast_num(bias_exp, default=0.0)
    if n_replicates is None or isinstance(n_replicates, (int, float)):
        n_reps: list[int | float | None] = [n_replicates] * n
    else:
        n_reps = list(n_replicates)
        if len(n_reps) != n:
            raise ValueError(f"n_replicates length ({len(n_reps)}) must match y_ref length ({n})")

    p_tail = 0.5 * (1.0 + confidence)
    sc = _resolve_scales(yr, scales, scale_mode)
    terms: list[float] = []
    for a, b, sig, bi, nr, s in zip(ys, yr, stds, biases, n_reps, sc):
        if nr is None:
            if sig > 0.0:
                raise ValueError("n_replicates is required when std_exp > 0 (pass math.inf for asymptotic N -> inf)")
            ci_rand = 0.0
        elif isinstance(nr, float) and math.isinf(nr):
            if nr < 0.0:
                raise ValueError(f"n_replicates must be >= 2 or +inf, got {nr!r}")
            ci_rand = 0.0
        else:
            if isinstance(nr, bool) or not isinstance(nr, int) or nr < 2:
                raise ValueError(f"n_replicates must be an integer >= 2 (or +inf), got {nr!r}")
            t_crit = student_t_ppf(p_tail, nr - 1)
            ci_rand = t_crit * sig / math.sqrt(float(nr))
        u_exp = math.hypot(ci_rand, bi)
        terms.append(math.tanh((abs(a - b) + u_exp) / s))

    if x is not None:
        if len(x) != n or n < 2:
            raise ValueError("x must match y_ref length (>= 2) when supplied")
        span = float(x[-1]) - float(x[0])
        if span <= 0.0 or not math.isfinite(span):
            raise ValueError("x span must be positive and finite")
        avg = _trapz(x, terms) / span
    else:
        avg = sum(terms) / n
    return max(0.0, min(1.0, 1.0 - avg))


def metric_nondeterministic(
    sim_samples: Sequence[float],
    y_ref: float,
    std_exp: float = 0.0,
    n_replicates: int | float | None = None,
    confidence: float = 0.95,
    bias_exp: float = 0.0,
    scale: float | None = None,
) -> dict[str, float | int]:
    """Evaluate continuous validation metric V across a nondeterministic ensemble (§4.5).

    Supports uncertain computational output distributions (e.g., LHS ensembles from
    `scripts/vv_uq_ensemble.py`) by computing V for each realization and summarizing its
    distribution (mean, std, empirical 95% interval).
    """
    if len(sim_samples) < 2:
        raise ValueError("sim_samples must contain at least 2 finite realizations")
    s_val = safe_scale(y_ref, scale=scale)
    vs: list[float] = []
    for y_k in sim_samples:
        if std_exp > 0.0 or bias_exp > 0.0:
            v_k = metric_student_t(
                [float(y_k)], [float(y_ref)], std_exp=std_exp, n_replicates=n_replicates,
                confidence=confidence, bias_exp=bias_exp, scales=s_val,
            )
        else:
            v_k = metric_discrete([float(y_k)], [float(y_ref)], scales=s_val)
        vs.append(v_k)
    vs_sorted = sorted(vs)
    m = len(vs_sorted)
    mean_v = sum(vs_sorted) / m
    var_v = sum((v - mean_v) ** 2 for v in vs_sorted) / (m - 1)

    def _quantile(q: float) -> float:
        pos = q * (m - 1)
        lo = int(math.floor(pos))
        hi = min(m - 1, lo + 1)
        frac = pos - lo
        return vs_sorted[lo] * (1.0 - frac) + vs_sorted[hi] * frac

    return {
        "n_samples": m,
        "v_mean": mean_v,
        "v_std": math.sqrt(max(var_v, 0.0)),
        "v_min": vs_sorted[0],
        "v_max": vs_sorted[-1],
        "v_q025": _quantile(0.025),
        "v_q975": _quantile(0.975),
    }


# ============================================================================
# 4. Frequency-Domain Spectral / Modal Seakeeping Metrics (§5, p. 91)
# ============================================================================

def dft_amplitude_spectrum(
    signal: Sequence[float],
    dt: float,
    window: str = "rect",
) -> tuple[list[float], list[float], list[float]]:
    """Single-sided DFT frequency grid (Hz), amplitude spectrum A(f), and PSD S(f) (pure stdlib).

    Removes the signal mean before transforming so static offsets do not corrupt AC modal energy.
    """
    n = len(signal)
    if n < 4:
        raise ValueError(f"signal must have at least 4 samples, got {n}")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    xs = [float(v) for v in signal]
    if not all(math.isfinite(v) for v in xs):
        raise ValueError("signal contains non-finite values")
    mean_x = sum(xs) / n
    centered = [v - mean_x for v in xs]

    if window == "hann":
        w = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / n)) for i in range(n)]
        coherent_gain = sum(w) / n
        power_norm = sum(wi * wi for wi in w) / n
    elif window == "rect":
        w = [1.0] * n
        coherent_gain = 1.0
        power_norm = 1.0
    else:
        raise ValueError(f"Unsupported window {window!r}; expected 'rect' or 'hann'")

    xw = [c * wi for c, wi in zip(centered, w)]
    df = 1.0 / (n * dt)
    n_bins = n // 2 + 1
    freqs: list[float] = []
    amps: list[float] = []
    psds: list[float] = []
    two_pi_over_n = 2.0 * math.pi / n

    for k in range(n_bins):
        re = 0.0
        im = 0.0
        ang_step = two_pi_over_n * k
        for i, v in enumerate(xw):
            ang = ang_step * i
            re += v * math.cos(ang)
            im -= v * math.sin(ang)
        mag = math.hypot(re, im)
        scale_1s = 1.0 if (k == 0 or (n % 2 == 0 and k == n // 2)) else 2.0
        amp_k = (scale_1s * mag) / (n * coherent_gain)
        psd_k = (scale_1s * (mag * mag)) / (n * n * power_norm * df)
        freqs.append(k * df)
        amps.append(amp_k)
        psds.append(psd_k)
    return freqs, amps, psds


def spectral_validation_metric(
    sim_series: Sequence[float],
    ref_series: Sequence[float],
    dt: float,
    f_min: float | None = None,
    f_max: float | None = None,
    window: str = "rect",
) -> dict[str, float]:
    """Frequency-domain spectral/modal validation metric for periodic & irregular wave/seakeeping flows.

    Implements Oberkampf & Trucano (2002, §5 p. 91): comparing amplitude spectra, modal energy
    (zeroth spectral moment m0), and dominant frequency in the frequency domain prevents small
    phase shifts from corrupting amplitude/modal fidelity.

    Returns a dictionary containing `v_spectral` (in [0, 1]), component metrics `v_amp`,
    `v_energy`, `v_freq`, plus `m0_sim`, `m0_ref`, `f_peak_sim`, and `f_peak_ref`.
    """
    if len(sim_series) != len(ref_series):
        raise ValueError("sim_series and ref_series must have identical length")
    freqs, amp_s, psd_s = dft_amplitude_spectrum(sim_series, dt, window=window)
    _, amp_r, psd_r = dft_amplitude_spectrum(ref_series, dt, window=window)

    # Exclude DC (k=0) by default; restrict to requested frequency band [f_min, f_max]
    lo = 0.0 if f_min is None else float(f_min)
    hi = freqs[-1] if f_max is None else float(f_max)
    idxs = [i for i, f in enumerate(freqs) if i > 0 and lo <= f <= hi]
    if len(idxs) < 2:
        raise ValueError(f"Frequency band [{lo}, {hi}] Hz contains fewer than 2 AC bins")

    f_band = [freqs[i] for i in idxs]
    as_band = [amp_s[i] for i in idxs]
    ar_band = [amp_r[i] for i in idxs]
    ps_band = [psd_s[i] for i in idxs]
    pr_band = [psd_r[i] for i in idxs]
    df = freqs[1] - freqs[0]

    # Phase-invariant, sampling-rate-invariant spectral L1 amplitude metric (unaffected by empty Nyquist bins)
    amp_l1_err = sum(abs(a - b) for a, b in zip(as_band, ar_band))
    amp_l1_ref = sum(abs(b) for b in ar_band)
    v_amp = max(0.0, min(1.0, 1.0 - math.tanh(amp_l1_err / safe_scale(amp_l1_ref))))

    # Spectral zeroth moment m0 = sum_k S(f_k) * df (exact discrete Parseval conservation at all bins incl. k=1)
    m0_sim = sum(ps_band) * df
    m0_ref = sum(pr_band) * df
    v_energy = max(0.0, min(1.0, 1.0 - math.tanh(abs(m0_sim - m0_ref) / safe_scale(m0_ref))))

    # Dominant frequency agreement (peak of amplitude spectrum)
    idx_ps = max(range(len(as_band)), key=lambda i: as_band[i])
    idx_pr = max(range(len(ar_band)), key=lambda i: ar_band[i])
    f_peak_sim = f_band[idx_ps]
    f_peak_ref = f_band[idx_pr]
    v_freq = max(0.0, min(1.0, 1.0 - math.tanh(abs(f_peak_sim - f_peak_ref) / safe_scale(f_peak_ref))))

    v_spectral = max(0.0, min(1.0, 0.5 * v_amp + 0.3 * v_energy + 0.2 * v_freq))
    return {
        "v_spectral": v_spectral,
        "v_amp": v_amp,
        "v_energy": v_energy,
        "v_freq": v_freq,
        "m0_sim": m0_sim,
        "m0_ref": m0_ref,
        "f_peak_sim": f_peak_sim,
        "f_peak_ref": f_peak_ref,
    }


def rao_curve_validation_metric(
    x_axis: Sequence[float],
    rao_sim: Sequence[float],
    rao_ref: Sequence[float],
    *,
    random_rel: float | None = None,
    bias_rel: float | None = None,
    n_replicates: int | float | None = None,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Frequency-domain RAO transfer-function curve validation metric (Eq. 18 & optional Eq. 22).

    Separates `random_rel` (1-sigma relative repeatability SD, shrunk by Student-t / sqrt(N))
    from `bias_rel` (relative systematic bias, never shrunk by N) to match the
    `experimental_uncertainty` schema.
    """
    v_eq18 = metric_curve(x_axis, rao_sim, rao_ref, scale_mode="pointwise_guarded")
    out: dict[str, float] = {"v_eq18": v_eq18}
    if random_rel is not None or bias_rel is not None:
        r_rel = 0.0 if random_rel is None else float(random_rel)
        b_rel = 0.0 if bias_rel is None else float(bias_rel)
        if not (math.isfinite(r_rel) and r_rel >= 0.0):
            raise ValueError(f"random_rel must be finite >= 0, got {random_rel!r}")
        if not (math.isfinite(b_rel) and b_rel >= 0.0):
            raise ValueError(f"bias_rel must be finite >= 0, got {bias_rel!r}")
        std_exp = [abs(float(r)) * r_rel for r in rao_ref]
        bias_exp = [abs(float(r)) * b_rel for r in rao_ref]
        out["v_eq22"] = metric_student_t(
            rao_sim,
            rao_ref,
            std_exp=std_exp,
            n_replicates=n_replicates,
            confidence=confidence,
            bias_exp=bias_exp,
            x=x_axis,
        )
    return out


# ============================================================================
# 5. Scorecard Check & Suite Continuous V Integration Helpers
# ============================================================================

def check_validation_metric(check: dict[str, Any]) -> float | None:
    """Compute scalar Oberkampf & Trucano Eq. (16) continuous metric V in [0, 1] for one scorecard check.

    Defined for:
      - `kind == "rel"` with a finite signed relative `error`: `1 - tanh(|error|)`.
      - `kind == "abs"` with a finite `error` AND an explicit physical characteristic scale
        (`target` or `e1_uncert` > 0): `1 - tanh(|error| / max(|reference|, scale))`.
        Unscaled `abs` `info` checks without a characteristic scale return `None` so an
        arbitrary unit-dependent floor cannot inflate small-magnitude checks toward 1.0.
      - Bound-only diagnostics (`kind == "bound"`) return `None`.
    """
    kind = check.get("kind")
    err = check.get("error")
    if err is None or not isinstance(err, (int, float)) or isinstance(err, bool) or not math.isfinite(err):
        return None
    if kind == "rel":
        return max(0.0, min(1.0, 1.0 - math.tanh(abs(float(err)))))
    if kind == "abs":
        ref = check.get("reference")
        ref_abs = abs(float(ref)) if isinstance(ref, (int, float)) and not isinstance(ref, bool) and math.isfinite(ref) else 0.0
        target = check.get("target")
        tgt_abs = abs(float(target)) if isinstance(target, (int, float)) and not isinstance(target, bool) and math.isfinite(target) and target > 0 else 0.0
        e1 = check.get("e1_uncert")
        e1_abs = abs(float(e1)) if isinstance(e1, (int, float)) and not isinstance(e1, bool) and math.isfinite(e1) and e1 > 0 else 0.0
        phys_scale = max(tgt_abs, e1_abs)
        if phys_scale <= 0.0:
            return None
        scale = max(ref_abs, phys_scale)
        return max(0.0, min(1.0, 1.0 - math.tanh(abs(float(err)) / scale)))
    return None


def _round6(x: float) -> float:
    if x == 0.0 or not math.isfinite(x):
        return x
    return round(x, 5 - int(math.floor(math.log10(abs(x)))))


def suite_validation_summary(checks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate continuous V and 3-part (E4, E1, V) error/uncertainty summary for a suite."""
    all_v: list[float] = []
    emp_v: list[float] = []
    verif_v: list[float] = []
    e1_rels: list[float] = []
    e4_rels: list[float] = []

    for c in checks:
        vm = c.get("v_metric")
        if vm is None:
            vm = check_validation_metric(c)
        if isinstance(vm, (int, float)) and not isinstance(vm, bool) and math.isfinite(vm):
            all_v.append(float(vm))
            if c.get("vv") == "empirical_validation":
                emp_v.append(float(vm))
            else:
                verif_v.append(float(vm))
        if c.get("kind") == "rel":
            e1 = c.get("e1_uncert")
            if isinstance(e1, (int, float)) and not isinstance(e1, bool) and math.isfinite(e1):
                e1_rels.append(abs(float(e1)))
            for k in ("e4_gci", "e4_shift_spread"):
                e4 = c.get(k)
                if isinstance(e4, (int, float)) and not isinstance(e4, bool) and math.isfinite(e4):
                    e4_rels.append(abs(float(e4)))

    out: dict[str, Any] = {"n_v": len(all_v)}
    if all_v:
        out["v_mean"] = _round6(sum(all_v) / len(all_v))
        out["v_min"] = _round6(min(all_v))
    if emp_v:
        out["n_emp_v"] = len(emp_v)
        out["v_emp_mean"] = _round6(sum(emp_v) / len(emp_v))
        out["v_emp_min"] = _round6(min(emp_v))
    if verif_v:
        out["n_verif_v"] = len(verif_v)
        out["v_verif_mean"] = _round6(sum(verif_v) / len(verif_v))
    if e1_rels:
        out["e1_max_rel"] = _round6(max(e1_rels))
    if e4_rels:
        out["e4_max_rel"] = _round6(max(e4_rels))
    return out
