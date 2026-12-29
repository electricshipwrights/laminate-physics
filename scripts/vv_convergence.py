#!/usr/bin/env python3
"""
Formal Solution Verification Utilities: 3-Grid Observed Order, Mixed 1st/2nd-Order
Richardson Extrapolation, Roache Grid Convergence Index (GCI), and Iterative/Temporal
Sensitivity Bounds.

Implements Oberkampf & Trucano (2002, SAND2002-0529 §3.3.1, §3.3.3, Eqs. 5–11, Fig. 5,
and §4.7.1 item 1) alongside Roache (1998) and Celik et al. (2008):

  - 3-grid observed order p~ (Eq. 11 for constant ratio r, generalized Celik fixed-point
    equation for non-constant refinement ratios r21 != r32).
  - Roy et al. mixed 1st + 2nd order extrapolation (Eq. 10, Fig. 5) for flows with
    discontinuities or sharp cut-cell / free-surface interfaces where leading error
    transitions from O(h^2) on coarse grids to O(h) on fine grids.
  - Roache's Grid Convergence Index (GCI) reported strictly as a deterministic numerical
    bias bound E4 (never folded into random experimental uncertainty).

Uses only the Python standard library so `scripts/scorecard.py` and headless CI can import it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ConvergenceResult:
    """3-grid solution-verification summary (sorted finest -> coarsest: h1 < h2 < h3)."""

    h: tuple[float, float, float]
    u: tuple[float, float, float]
    r21: float
    r32: float
    classification: str  # "exact" | "monotone_convergent" | "monotone_divergent" | "oscillatory"
    p_observed: float | None
    p_used: float
    fs_used: float
    u_ext_richardson: float
    u_ext_mixed: float
    g1_mixed: float
    g2_mixed: float
    mixed_first_order_frac: float | None
    gci_21_abs: float
    gci_21_rel: float | None
    gci_32_abs: float
    gci_32_rel: float | None
    asymptotic_ratio: float | None
    in_asymptotic_range: bool
    e4_bias_abs: float
    e4_bias_rel: float | None

    def to_json(self) -> dict:
        def _clean(x):
            if x is None or (isinstance(x, float) and not math.isfinite(x)):
                return None
            return x

        return {
            "h": list(self.h),
            "u": list(self.u),
            "r21": self.r21,
            "r32": self.r32,
            "classification": self.classification,
            "p_observed": _clean(self.p_observed),
            "p_used": self.p_used,
            "fs_used": self.fs_used,
            "u_ext_richardson": _clean(self.u_ext_richardson),
            "u_ext_mixed": _clean(self.u_ext_mixed),
            "g1_mixed": _clean(self.g1_mixed),
            "g2_mixed": _clean(self.g2_mixed),
            "mixed_first_order_frac": _clean(self.mixed_first_order_frac),
            "gci_21_abs": _clean(self.gci_21_abs),
            "gci_21_rel": _clean(self.gci_21_rel),
            "gci_32_abs": _clean(self.gci_32_abs),
            "gci_32_rel": _clean(self.gci_32_rel),
            "asymptotic_ratio": _clean(self.asymptotic_ratio),
            "in_asymptotic_range": self.in_asymptotic_range,
            "e4_bias_abs": _clean(self.e4_bias_abs),
            "e4_bias_rel": _clean(self.e4_bias_rel),
        }


def _solve_mixed_1st_2nd(
    h1: float, h2: float, h3: float, u1: float, u2: float, u3: float
) -> tuple[float, float, float]:
    """Exact 3x3 Vandermonde fit u(h) = u_ext + g1*h + g2*h^2 (Roy et al., SAND2002-0529 Eq. 10).

    Works for arbitrary distinct h1 < h2 < h3 and reduces identically to Eq. 10 when
    h3 / h2 == h2 / h1 == r.
    Returns (u_ext, g1, g2).
    """
    d12 = h1 - h2
    d23 = h2 - h3
    d13 = h1 - h3
    # Newton divided differences:
    #   u[h1, h2] = (u2 - u1) / (h2 - h1) = g1 + g2*(h1 + h2)
    #   u[h2, h3] = (u3 - u2) / (h3 - h2) = g1 + g2*(h2 + h3)
    #   g2 = (u[h2, h3] - u[h1, h2]) / (h3 - h1)
    s12 = (u2 - u1) / (-d12)
    s23 = (u3 - u2) / (-d23)
    g2 = (s23 - s12) / (-d13)
    g1 = s12 - g2 * (h1 + h2)
    u_ext = u1 - g1 * h1 - g2 * (h1 * h1)
    return u_ext, g1, g2


def _solve_observed_order(eps21: float, eps32: float, r21: float, r32: float) -> float | None:
    """Solve for observed order p~ from eps21 = u2 - u1 and eps32 = u3 - u2.

    For constant ratio r21 == r32 == r (and monotone convergence eps32/eps21 > 0):
      p~ = ln(|eps32 / eps21|) / ln(r)  (Oberkampf & Trucano Eq. 11).
    For general r21 != r32 (Celik et al. 2008):
      f(p) = (r21^p - s) * |eps32| - (r32^p - s) * |eps21| * r21^p? Wait:
      Exact identity for u_k = u_ext + alpha * h_k^p (s = +1):
        eps32 / eps21 = (h3^p - h2^p) / (h2^p - h1^p) = r21^p * (r32^p - 1) / (r21^p - 1).
    """
    a21 = abs(eps21)
    a32 = abs(eps32)
    if a21 <= 0.0 or a32 <= 0.0:
        return None
    ratio_e = a32 / a21
    s = 1.0 if (eps32 * eps21 > 0.0) else -1.0

    if math.isclose(r21, r32, rel_tol=1e-9):
        return math.log(ratio_e) / math.log(r21)

    # Solve g(p) = ln(r21^p * (r32^p - s) / (r21^p - s)) - ln(ratio_e) = 0 via bracketed bisection
    # Note: for s = +1, as p -> 0+, (r32^p - 1)/(r21^p - 1) -> ln(r32)/ln(r21), and g(p) is strictly increasing!
    def g(p: float) -> float:
        num = (r21 ** p) * (r32 ** p - s)
        den = (r21 ** p) - s
        if num <= 0.0 or den <= 0.0:
            return float("nan")
        return math.log(num / den) - math.log(ratio_e)

    # Bracket over p in [1e-4, 20.0]
    lo, hi = 1e-4, 20.0
    glo, ghi = g(lo), g(hi)
    if not (math.isfinite(glo) and math.isfinite(ghi)):
        return None
    if glo > 0.0:
        # Apparent order <= 0 (divergent or flat)
        return 0.0
    if ghi < 0.0:
        return hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        gm = g(mid)
        if gm < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def analyze_3grid(
    h_vals: tuple[float, float, float] | list[float],
    u_vals: tuple[float, float, float] | list[float],
    *,
    formal_order: float = 2.0,
    scale: float | None = None,
    mixed_order: bool = False,
    asymp_tol: float = 0.25,
) -> ConvergenceResult:
    """Perform formal 3-grid solution verification (Oberkampf & Trucano §3.3.3).

    Args:
        h_vals: Characteristic grid spacings (any order; sorted internally to h1 < h2 < h3).
        u_vals: Corresponding scalar solution functionals.
        formal_order: Formal design order of the scheme (used as fallback / upper cap).
        scale: Optional normalization denominator for relative GCI (defaults to |u1|).
        mixed_order: If True (e.g. cut-cell / VOF / shock-capturing flows), incorporate
            Roy et al. mixed 1st+2nd order extrapolation (Eq. 10) into the deterministic E4 bound.
        asymp_tol: Fractional tolerance around 1.0 for the asymptotic-range ratio check
            GCI_32 / (r21^p * GCI_21) in [1 - asymp_tol, 1 + asymp_tol].
    """
    if len(h_vals) != 3 or len(u_vals) != 3:
        raise ValueError("analyze_3grid requires exactly 3 grid levels")
    if not (math.isfinite(formal_order) and formal_order > 0.0):
        raise ValueError(f"formal_order must be finite and positive: {formal_order}")
    if any(not math.isfinite(x) for x in h_vals) or any(not math.isfinite(x) for x in u_vals):
        raise ValueError("grid spacings and solution values must be finite")
    pairs = sorted(zip(h_vals, u_vals), key=lambda x: x[0])
    (h1, u1), (h2, u2), (h3, u3) = pairs
    if not (h1 > 0.0 and h1 < h2 < h3):
        raise ValueError(f"grid spacings must be strictly positive and distinct: {(h1, h2, h3)}")

    r21 = h2 / h1
    r32 = h3 / h2
    eps21 = u2 - u1
    eps32 = u3 - u2
    denom_ref = scale if (scale is not None and scale > 0.0) else abs(u1)

    u_ext_mixed, g1_m, g2_m = _solve_mixed_1st_2nd(h1, h2, h3, u1, u2, u3)
    t1_mag = abs(g1_m * h1)
    t2_mag = abs(g2_m * h1 * h1)
    mixed_frac = (t1_mag / (t1_mag + t2_mag)) if (t1_mag + t2_mag) > 0.0 else None

    # Exact / zero-change case (both differences zero)
    tol_zero = 1e-14 * max(abs(u1), abs(u2), abs(u3), 1.0)
    if abs(eps21) <= tol_zero and abs(eps32) <= tol_zero:
        return ConvergenceResult(
            h=(h1, h2, h3),
            u=(u1, u2, u3),
            r21=r21,
            r32=r32,
            classification="exact",
            p_observed=None,
            p_used=formal_order,
            fs_used=1.25,
            u_ext_richardson=u1,
            u_ext_mixed=u1,
            g1_mixed=0.0,
            g2_mixed=0.0,
            mixed_first_order_frac=None,
            gci_21_abs=0.0,
            gci_21_rel=0.0 if denom_ref > 0.0 else None,
            gci_32_abs=0.0,
            gci_32_rel=0.0 if denom_ref > 0.0 else None,
            asymptotic_ratio=1.0,
            in_asymptotic_range=True,
            e4_bias_abs=0.0,
            e4_bias_rel=0.0 if denom_ref > 0.0 else None,
        )

    # Chance agreement (one difference vanishes while the other is nonzero): treat conservatively as oscillatory.
    if abs(eps21) <= tol_zero or abs(eps32) <= tol_zero:
        classification = "oscillatory"
        p_obs = None
    elif eps21 * eps32 < 0.0:
        classification = "oscillatory"
        p_obs = _solve_observed_order(eps21, eps32, r21, r32)
    else:
        # Exact p > 0 condition for arbitrary refinement ratios r21, r32 > 1:
        # as p -> 0+, (r32^p - 1)/(r21^p - 1) -> ln(r32)/ln(r21).
        min_conv_ratio = math.log(r32) / math.log(r21)
        if (abs(eps32) / abs(eps21)) > min_conv_ratio:
            classification = "monotone_convergent"
        else:
            classification = "monotone_divergent"
        p_obs = _solve_observed_order(eps21, eps32, r21, r32)

    # Non-tautological asymptotic-range ratio evaluated at the formal design order (Roache 1998 /
    # ASME V&V 20 §2-4.3): GCI_32(p_formal) / (r21^p_formal * GCI_21(p_formal)).
    # Equals 1.0 iff observed order matches formal_order (whereas evaluating at p_obs cancels to 1.0 identically).
    r21_pf = r21 ** formal_order
    r32_pf = r32 ** formal_order
    if abs(eps21) > tol_zero:
        gci_21_f = abs(eps21) / (r21_pf - 1.0)
        gci_32_f = abs(eps32) / (r32_pf - 1.0)
        asymp_ratio: float | None = gci_32_f / (r21_pf * gci_21_f)
    else:
        asymp_ratio = None

    in_asymp = (
        classification == "monotone_convergent"
        and p_obs is not None
        and abs(p_obs - formal_order) / formal_order <= asymp_tol
        and asymp_ratio is not None
        and abs(asymp_ratio - 1.0) <= asymp_tol
    )

    # Cap p_used <= formal_order so super-convergent higher-order cancellation cannot shrink GCI
    # below true discretization error; use F_s = 1.25 only inside the verified asymptotic range,
    # and F_s = 3.0 otherwise (Roache 1998 / ASME V&V 20).
    if in_asymp:
        p_used = min(p_obs, formal_order)
        fs = 1.25
    else:
        if classification == "monotone_convergent" and p_obs is not None and p_obs > 0.0:
            p_used = min(max(p_obs, 0.5), formal_order)
        else:
            p_used = min(1.0, formal_order)
        fs = 3.0

    r21_p = r21 ** p_used
    r32_p = r32 ** p_used
    u_ext_rich = u1 + (u1 - u2) / (r21_p - 1.0)
    gci_21_abs = fs * abs(eps21) / (r21_p - 1.0)
    gci_32_abs = fs * abs(eps32) / (r32_p - 1.0)

    # Deterministic numerical bias bound E4:
    # Start from Roache GCI_21; for oscillatory data guard against chance cancellation with
    # 1.5 * max(|u2 - u1|, |u3 - u2|); when mixed_order=True (cut-cell/VOF/shock flows), also
    # envelope the Roy et al. mixed 1st+2nd order extrapolation discrepancy fs * |u1 - u_ext_mixed|
    # (even for oscillatory sequences where opposite-sign g1, g2 cause non-monotone transitions).
    e4_abs = gci_21_abs
    if classification == "oscillatory":
        e4_abs = max(e4_abs, 1.5 * max(abs(eps21), abs(eps32)))
    if mixed_order:
        e4_abs = max(e4_abs, fs * abs(u1 - u_ext_mixed))

    gci_21_rel = (gci_21_abs / denom_ref) if denom_ref > 0.0 else None
    gci_32_rel = (gci_32_abs / denom_ref) if denom_ref > 0.0 else None
    e4_rel = (e4_abs / denom_ref) if denom_ref > 0.0 else None

    return ConvergenceResult(
        h=(h1, h2, h3),
        u=(u1, u2, u3),
        r21=r21,
        r32=r32,
        classification=classification,
        p_observed=p_obs,
        p_used=p_used,
        fs_used=fs,
        u_ext_richardson=u_ext_rich,
        u_ext_mixed=u_ext_mixed,
        g1_mixed=g1_m,
        g2_mixed=g2_m,
        mixed_first_order_frac=mixed_frac,
        gci_21_abs=gci_21_abs,
        gci_21_rel=gci_21_rel,
        gci_32_abs=gci_32_abs,
        gci_32_rel=gci_32_rel,
        asymptotic_ratio=asymp_ratio,
        in_asymptotic_range=in_asymp,
        e4_bias_abs=e4_abs,
        e4_bias_rel=e4_rel,
    )


def richardson_2grid(
    h1: float,
    h2: float,
    u1: float,
    u2: float,
    *,
    formal_order: float = 2.0,
    fs: float = 3.0,
    scale: float | None = None,
) -> dict:
    """2-grid Richardson extrapolation + conservative GCI (F_s = 3.0 by default per Roache 1998)."""
    if not all(math.isfinite(x) for x in (h1, h2, u1, u2, formal_order, fs)):
        raise ValueError("richardson_2grid inputs must be finite")
    if formal_order <= 0.0 or fs <= 0.0:
        raise ValueError("formal_order and fs must be positive")
    if h1 > h2:
        h1, h2 = h2, h1
        u1, u2 = u2, u1
    if not (h1 > 0.0 and h1 < h2):
        raise ValueError("grid spacings must be positive and distinct")
    r = h2 / h1
    rp = r ** formal_order
    u_ext = u1 + (u1 - u2) / (rp - 1.0)
    gci_abs = fs * abs(u2 - u1) / (rp - 1.0)
    denom = scale if (scale is not None and scale > 0.0) else abs(u1)
    return {
        "h": [h1, h2],
        "u": [u1, u2],
        "r": r,
        "formal_order": formal_order,
        "fs_used": fs,
        "u_ext": u_ext,
        "gci_abs": gci_abs,
        "gci_rel": (gci_abs / denom) if denom > 0.0 else None,
    }


def sensitivity_bound(u_base: float, u_tight: float, *, scale: float | None = None) -> dict:
    """Iterative-tolerance or temporal sensitivity metric |u_tight - u_base| (§3.3.1)."""
    if not (math.isfinite(u_base) and math.isfinite(u_tight)):
        raise ValueError("sensitivity_bound inputs must be finite")
    diff_abs = abs(u_tight - u_base)
    denom = scale if (scale is not None and scale > 0.0) else abs(u_tight)
    return {
        "u_base": u_base,
        "u_tight": u_tight,
        "diff_abs": diff_abs,
        "diff_rel": (diff_abs / denom) if denom > 0.0 else None,
    }
