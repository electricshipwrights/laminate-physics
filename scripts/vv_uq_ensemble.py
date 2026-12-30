#!/usr/bin/env python3
"""Input Uncertainty Quantification (LHS + `@grad` sensitivity) & Experimental Uncertainty ($E_1$).

Implements Pillar B Issue #242 (Oberkampf & Trucano 2002, SAND2002-0529 §§2.2.3, 4.4–4.7;
ASME V&V 20-2009):
  - Pure-Python/NumPy stratified Latin Hypercube Sampling (LHS) over normal, uniform, and
    lognormal input distributions (zero SciPy dependency).
  - Reverse-mode `@grad` sensitivity ranking (first-order variance shares `S_i`) cross-checked
    against central finite differences and paired with nonlinear LHS Spearman rank correlations.
  - Standardized `experimental_uncertainty` ($E_1$) loader/validator for `validation/literature/*.json`.
  - ASME V&V 20 / Oberkampf & Trucano §4.7 combined validation uncertainty:
        U_val = sqrt(U_input^2 + U_E1^2 + U_E4^2)
    comparing simulation ensemble intervals directly against experimental error bars.
  - Two live flagship Metal GPU / C99 + `@grad` validation UQ benchmarks:
      1. `jbc_self_prop`: Tokyo 2015 JBC Case 1.5a self-propulsion (`lam_hullwave/self_propulsion.lay`,
         `sp_operating_point_f64` + `sp_operating_point_f64.vjp`).
      2. `journee_strip`: Journée (1992) TU Delft Wigley Model IV head waves near pitch resonance
         (`lam_seakeeping/seakeeping_strip.lay`, `strip_hydrostatics_f64` + `strip_rao_6dof_f64`
         + chained `.vjp` reverse-mode gradients).

Usage:
  python3 scripts/vv_uq_ensemble.py --backend metal --samples 64 --json-out /tmp/uq.json
  python3 scripts/vv_uq_ensemble.py --backend c --samples 64
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


# ============================================================================
# 1. Core Statistical & UQ Primitives (Pure Stdlib + NumPy, Zero SciPy)
# ============================================================================

def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation, |err| < 1.15e-9)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"norm_ppf requires 0 < p < 1, got {p}")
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


def norm_ppf_array(u: np.ndarray) -> np.ndarray:
    """Elementwise inverse standard normal CDF for a 1D numpy array in (0, 1)."""
    return np.array([norm_ppf(float(x)) for x in np.asarray(u, dtype=np.float64)], dtype=np.float64)


@dataclass(frozen=True)
class InputParam:
    """Uncertain simulation input parameter for LHS & `@grad` sensitivity propagation.

    Supported distributions:
      - `normal`:    p1 = mean, p2 = 1-sigma std (> 0)
      - `uniform`:   p1 = low,  p2 = high (> low)
      - `lognormal`: p1 = mean (> 0), p2 = coefficient of variation cv = std/mean (> 0)
    """

    name: str
    dist: str
    p1: float
    p2: float
    units: str = ""
    source_note: str = ""

    def __post_init__(self) -> None:
        if self.dist not in ("normal", "uniform", "lognormal"):
            raise ValueError(f"Unsupported distribution {self.dist!r} for {self.name}")
        if self.dist == "normal" and self.p2 <= 0.0:
            raise ValueError(f"Normal std must be > 0 for {self.name}, got {self.p2}")
        if self.dist == "uniform" and self.p2 <= self.p1:
            raise ValueError(f"Uniform high must exceed low for {self.name}: [{self.p1}, {self.p2}]")
        if self.dist == "lognormal" and (self.p1 <= 0.0 or self.p2 <= 0.0):
            raise ValueError(f"Lognormal mean and cv must be > 0 for {self.name}")

    @property
    def nominal(self) -> float:
        if self.dist == "uniform":
            return 0.5 * (self.p1 + self.p2)
        return self.p1

    @property
    def std(self) -> float:
        if self.dist == "normal":
            return self.p2
        if self.dist == "uniform":
            return (self.p2 - self.p1) / math.sqrt(12.0)
        return self.p1 * self.p2

    def transform_u(self, u: np.ndarray) -> np.ndarray:
        """Map uniform quantile draws u in (0, 1) to physical parameter values."""
        u_arr = np.clip(np.asarray(u, dtype=np.float64), 1e-12, 1.0 - 1e-12)
        if self.dist == "uniform":
            return self.p1 + (self.p2 - self.p1) * u_arr
        z = norm_ppf_array(u_arr)
        if self.dist == "normal":
            return self.p1 + self.p2 * z
        # lognormal with mean = p1 and cv = p2
        sigma_ln = math.sqrt(math.log(1.0 + self.p2 * self.p2))
        mu_ln = math.log(self.p1) - 0.5 * sigma_ln * sigma_ln
        return np.exp(mu_ln + sigma_ln * z)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dist": self.dist,
            "nominal": self.nominal,
            "std": round(self.std, 6),
            "p1": self.p1,
            "p2": self.p2,
            "units": self.units,
            "source_note": self.source_note,
        }


def latin_hypercube_sample(params: Sequence[InputParam], n_samples: int, seed: int = 2026) -> np.ndarray:
    """Generate a stratified `(n_samples, len(params))` Latin Hypercube design matrix.

    Each column places exactly one sample in every equiprobable stratum `[k/N, (k+1)/N)`
    and independently permutes strata across columns.
    """
    if n_samples < 2:
        raise ValueError(f"LHS requires n_samples >= 2, got {n_samples}")
    d = len(params)
    if d == 0:
        raise ValueError("LHS requires at least one InputParam")
    rng = np.random.default_rng(seed)
    X = np.empty((n_samples, d), dtype=np.float64)
    strata = np.arange(n_samples, dtype=np.float64)
    for j, param in enumerate(params):
        u_local = rng.random(n_samples)
        u = (strata + u_local) / float(n_samples)
        perm = rng.permutation(n_samples)
        X[:, j] = param.transform_u(u[perm])
    return X


def _average_ranks(vals: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with tie handling (pure NumPy)."""
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation coefficient rho_S(x, y) in [-1, 1]."""
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = float(math.sqrt(float(np.dot(dx, dx)) * float(np.dot(dy, dy))))
    if denom <= 1e-30:
        return 0.0
    return float(np.dot(dx, dy) / denom)


def summarize_ensemble(values: Sequence[float] | np.ndarray) -> dict[str, float | int]:
    """Summary statistics and empirical 95% confidence interval for an ensemble output."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        raise ValueError("summarize_ensemble requires at least 2 finite values")
    if not np.all(np.isfinite(arr)):
        raise ValueError("summarize_ensemble encountered non-finite values")
    n = int(arr.size)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    median = float(np.median(arr))
    q025, q975 = np.quantile(arr, [0.025, 0.975])
    ci95_half = 0.5 * float(q975 - q025)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "median": median,
        "q025": float(q025),
        "q975": float(q975),
        "ci95_half": ci95_half,
        "ci95_norm_half": 1.96 * std,
        "mean_se": std / math.sqrt(float(n)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def rank_sensitivities_first_order(
    grads: dict[str, float],
    params: Sequence[InputParam],
    lhs_matrix: np.ndarray | None = None,
    y_samples: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Rank input parameters by first-order variance share S_i = (dy/dx_i * sigma_i)^2 / sum_j V_j.

    Optionally augments each entry with the nonlinear global Spearman rank correlation rho_S
    from the LHS ensemble when `lhs_matrix` and `y_samples` are provided.
    """
    raw: list[dict[str, Any]] = []
    total_var = 0.0
    for j, p in enumerate(params):
        g = float(grads.get(p.name, 0.0))
        sig_c = abs(g) * p.std
        v_i = sig_c * sig_c
        total_var += v_i
        item: dict[str, Any] = {
            "param": p.name,
            "units": p.units,
            "grad": g,
            "param_std": p.std,
            "sigma_contrib": sig_c,
            "var_contrib": v_i,
        }
        if lhs_matrix is not None and y_samples is not None:
            item["spearman_rho"] = round(spearman_rank_corr(lhs_matrix[:, j], y_samples), 4)
        raw.append(item)

    for item in raw:
        share = (item["var_contrib"] / total_var) if total_var > 1e-30 else 0.0
        item["var_share"] = round(share, 5)
        item["first_order_total_std"] = math.sqrt(total_var)
        del item["var_contrib"]

    raw.sort(key=lambda r: (-r["var_share"], r["param"]))
    return raw


def validation_metric(
    ens: dict[str, float | int],
    efd_value: float,
    e1_abs: float,
    e4_abs: float = 0.0,
    nominal: float | None = None,
) -> dict[str, Any]:
    """ASME V&V 20 / Oberkampf & Trucano (§4.7) validation uncertainty & discrepancy metric.

    Combines 95% expanded uncertainties in quadrature:
        U_val = sqrt(U_input^2 + U_E1^2 + U_E4^2)
    where U_input is the ensemble 95% half-width (`ci95_half`), U_E1 is the 95% experimental
    uncertainty (`combined_abs` or `combined_rel * |EFD|`), and U_E4 is any numerical bound.
    """
    sim_val = float(ens["mean"])
    err_abs = sim_val - efd_value
    u_input_95 = float(ens["ci95_half"])
    u_e1_95 = abs(float(e1_abs))
    u_e4_95 = abs(float(e4_abs))
    u_val_95 = math.hypot(u_input_95, math.hypot(u_e1_95, u_e4_95))
    ratio = abs(err_abs) / u_val_95 if u_val_95 > 1e-30 else float("inf")
    out: dict[str, Any] = {
        "nominal": float(nominal) if nominal is not None else sim_val,
        "ens_mean": sim_val,
        "ens_std": float(ens["std"]),
        "ens_q025": float(ens["q025"]),
        "ens_q975": float(ens["q975"]),
        "uq_input_ci95": u_input_95,
        "efd": float(efd_value),
        "e1_abs": u_e1_95,
        "e4_abs": u_e4_95,
        "u_val_95": u_val_95,
        "err_abs": err_abs,
        "abs_err_over_u_val": ratio,
        "within_u_val": abs(err_abs) <= u_val_95,
    }
    if abs(efd_value) > 1e-30:
        out["err_rel"] = err_abs / efd_value
        out["e1_rel"] = u_e1_95 / abs(efd_value)
        out["uq_input_rel"] = u_input_95 / abs(efd_value)
        out["u_val_rel"] = u_val_95 / abs(efd_value)
    return out


# ============================================================================
# 2. Standardized `experimental_uncertainty` ($E_1$) Schema Loader & Validator
# ============================================================================

def validate_e1_block(data: dict[str, Any], filename: str = "") -> list[str]:
    """Validate optional top-level `experimental_uncertainty` block in a literature JSON."""
    if "experimental_uncertainty" not in data:
        return []
    prefix = f"{filename}: " if filename else ""
    eu = data["experimental_uncertainty"]
    problems: list[str] = []
    if not isinstance(eu, dict):
        return [f"{prefix}experimental_uncertainty must be a JSON object"]
    if eu.get("schema") != 1:
        problems.append(f"{prefix}experimental_uncertainty.schema must be 1, got {eu.get('schema')!r}")
    conf = eu.get("confidence_level")
    if not isinstance(conf, (int, float)) or not (0.5 <= float(conf) < 1.0):
        problems.append(f"{prefix}experimental_uncertainty.confidence_level must be in [0.5, 1.0), got {conf!r}")
    if not isinstance(eu.get("source_note"), str) or not eu["source_note"].strip():
        problems.append(f"{prefix}experimental_uncertainty.source_note must be a non-empty string")
    qs = eu.get("quantities")
    if not isinstance(qs, dict) or not qs:
        problems.append(f"{prefix}experimental_uncertainty.quantities must be a non-empty object")
        return problems
    for qname, q in qs.items():
        if not isinstance(q, dict):
            problems.append(f"{prefix}experimental_uncertainty.quantities.{qname} must be an object")
            continue
        has_rel = all(k in q for k in ("random_rel", "bias_rel", "combined_rel"))
        has_abs = all(k in q for k in ("random_abs", "bias_abs", "combined_abs"))
        if not (has_rel or has_abs):
            problems.append(
                f"{prefix}experimental_uncertainty.quantities.{qname} must specify either "
                "(random_rel, bias_rel, combined_rel) or (random_abs, bias_abs, combined_abs)"
            )
            continue
        for kind_keys in (("random_rel", "bias_rel", "combined_rel"), ("random_abs", "bias_abs", "combined_abs")):
            if not all(k in q for k in kind_keys):
                continue
            r_v, b_v, c_v = (q[k] for k in kind_keys)
            if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0 for v in (r_v, b_v, c_v)):
                problems.append(f"{prefix}experimental_uncertainty.quantities.{qname} values must be finite >= 0")
                continue
            rss = math.hypot(float(r_v), float(b_v))
            if abs(float(c_v) - rss) > max(1e-3, 0.05 * max(rss, 1e-12)):
                problems.append(
                    f"{prefix}experimental_uncertainty.quantities.{qname} combined ({c_v}) "
                    f"inconsistent with hypot(random={r_v}, bias={b_v})={rss:.5g}"
                )
        n_rep = q.get("n_replicates")
        if n_rep is not None and (not isinstance(n_rep, int) or n_rep < 1):
            problems.append(f"{prefix}experimental_uncertainty.quantities.{qname}.n_replicates must be int >= 1 or null")
        if not isinstance(q.get("source_note"), str) or not q["source_note"].strip():
            problems.append(f"{prefix}experimental_uncertainty.quantities.{qname}.source_note must be a non-empty string")
    return problems


def load_e1_uncertainty(lit_path: str, quantity: str) -> dict[str, Any] | None:
    """Read one quantity entry from `experimental_uncertainty.quantities` in a literature JSON."""
    with open(lit_path, encoding="utf-8") as f:
        data = json.load(f)
    eu = data.get("experimental_uncertainty")
    if not isinstance(eu, dict):
        return None
    q = (eu.get("quantities") or {}).get(quantity)
    return q if isinstance(q, dict) else None


# ============================================================================
# 3. Compiler & Backend Helpers (Laminate C99 + Apple Metal GPU + @grad VJP)
# ============================================================================

def _clang_cmd() -> list[str]:
    if sys.platform == "darwin":
        clt = "/Library/Developer/CommandLineTools/usr/bin/clang"
        sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
        if os.path.isfile(clt) and os.path.isdir(sdk):
            return [clt, "-isysroot", sdk]
    return ["clang"]


def _resolve_lam_bin() -> str:
    env = os.environ.get("LAM_BIN", "").strip()
    if env and os.path.isfile(env):
        return env
    try:
        import scorecard as _sc

        lam, _ = _sc.resolve_lam_bin()
        if lam and os.path.isfile(lam):
            return lam
    except Exception:
        pass
    from lam_cli import find_lam_bin

    return find_lam_bin(ROOT)


def _compile_c_so(lam_bin: str, corpus: str, entry: str, work_dir: str) -> tuple[ctypes.CDLL, str]:
    safe = entry.replace(".", "_")
    d = os.path.join(work_dir, safe)
    os.makedirs(d, exist_ok=True)
    subprocess.run(
        [lam_bin, "compile", "-corpus", corpus, "-entry", entry, "-out", d],
        check=True,
        capture_output=True,
        text=True,
    )
    so = os.path.join(d, f"{safe}.so")
    subprocess.run(
        _clang_cmd() + ["-O3", "-shared", "-fPIC", "-ffp-contract=off", os.path.join(d, "kernel.c"), "-lm", "-o", so],
        check=True,
        capture_output=True,
        text=True,
    )
    return ctypes.CDLL(so), d


def _metal_compile_opts_objc() -> str:
    return """        MTLCompileOptions* opts = [MTLCompileOptions new];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
#else
        opts.fastMathEnabled = NO;
#endif"""


# ============================================================================
# 4. Benchmark 1: Tokyo 2015 JBC Case 1.5a Self-Propulsion UQ (`self_propulsion.lay`)
# ============================================================================

class SpHullSpeedC(ctypes.Structure):
    _fields_ = [
        ("uShip", ctypes.c_double),
        ("rBare", ctypes.c_double),
        ("wakeFrac", ctypes.c_double),
        ("thrustDed", ctypes.c_double),
        ("etaR", ctypes.c_double),
        ("sfc", ctypes.c_double),
    ]


class SpPropCurveC(ctypes.Structure):
    _fields_ = [
        ("dProp", ctypes.c_double),
        ("rho", ctypes.c_double),
        ("kt0", ctypes.c_double),
        ("kt1", ctypes.c_double),
        ("kt2", ctypes.c_double),
        ("kq0", ctypes.c_double),
        ("kq1", ctypes.c_double),
        ("kq2", ctypes.c_double),
        ("etaShaft", ctypes.c_double),
    ]


class SpOperatingPointC(ctypes.Structure):
    _fields_ = [
        ("uShip", ctypes.c_double),
        ("nRps", ctypes.c_double),
        ("va", ctypes.c_double),
        ("jAdv", ctypes.c_double),
        ("kt", ctypes.c_double),
        ("kq10", ctypes.c_double),
        ("thrustN", ctypes.c_double),
        ("torqueNm", ctypes.c_double),
        ("peW", ctypes.c_double),
        ("pdW", ctypes.c_double),
        ("pbW", ctypes.c_double),
        ("etaO", ctypes.c_double),
        ("etaH", ctypes.c_double),
        ("etaD", ctypes.c_double),
        ("ctLoading", ctypes.c_double),
        ("uIndAxial", ctypes.c_double),
    ]


def _run_sp_metal(build_dir: str, speeds: list[SpHullSpeedC], prop: SpPropCurveC) -> tuple[np.ndarray, float]:
    """Run all NV LHS operating points in one Apple Metal GPU dispatch via `sp_operating_point_f64`."""
    nv = len(speeds)
    with open(os.path.join(build_dir, "bench_metal.m"), encoding="utf-8") as fm:
        bench_m = fm.read()
    main_idx = bench_m.index("\nint main(")
    body = bench_m[:main_idx]
    pso_names = re.findall(r'newFunctionWithName:@"([^"]+)"', bench_m[main_idx:])
    metal_path = os.path.join(build_dir, "kernel.metal")
    m_sig = re.search(r"lam_hydro__self_propulsion__sp_operating_point_f64_metal_run\(([^)]+)\)", body)
    if not m_sig:
        raise RuntimeError("Could not parse Metal runner signature for sp_operating_point_f64")
    prop_ty = re.search(r"(\w+)\s+in_prop", m_sig.group(1)).group(1)
    pso_init = "\n".join(
        f'        id<MTLFunction> fn_{i} = [lib newFunctionWithName:@"{nm}"]; if (!fn_{i}) return 9;'
        f' psos[{i}] = [dev newComputePipelineStateWithFunction:fn_{i} error:&err]; if (!psos[{i}]) return 10;'
        for i, nm in enumerate(pso_names)
    )
    runner_m = os.path.join(build_dir, "uq_sp_metal.m")
    with open(runner_m, "w", encoding="utf-8") as fo:
        fo.write(
            "#include <mach/mach_time.h>\n"
            + body
            + f"""
int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 5) return 1;
        const char* spPath   = argv[1];
        const char* propPath = argv[2];
        const char* outPath  = argv[3];
        int32_t NV = atoi(argv[4]);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) return 2;
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@"{metal_path}" encoding:NSUTF8StringEncoding error:&err];
        if (!src) return 3;
{_metal_compile_opts_objc()}
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) return 3;
        id<MTLComputePipelineState> psos[{len(pso_names)}];
{pso_init}

        size_t spBytes  = (size_t)NV * 6 * sizeof(double);
        size_t outBytes = (size_t)NV * 16 * sizeof(double);
        id<MTLBuffer> bSp  = [dev newBufferWithLength:spBytes  options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
        if (!bSp || !bOut) return 4;

        FILE* f = fopen(spPath, "rb"); if (!f) return 5;
        if (fread([bSp contents], 1, spBytes, f) != spBytes) {{ fclose(f); return 5; }}
        fclose(f);
        {prop_ty} propVal;
        f = fopen(propPath, "rb"); if (!f) return 5;
        if (fread(&propVal, sizeof(propVal), 1, f) != 1) {{ fclose(f); return 5; }}
        fclose(f);

        uint32_t flt = 0u;
        mach_timebase_info_data_t tb; mach_timebase_info(&tb);
        uint64_t t0 = mach_absolute_time();
        lam_hydro__self_propulsion__sp_operating_point_f64_metal_run(dev, queue, psos, NV, bSp, propVal, bOut, &flt);
        uint64_t t1 = mach_absolute_time();
        double ms = (double)(t1 - t0) * tb.numer / tb.denom / 1e6;
        printf("GPU_MS=%.4f FAULT=%u\\n", ms, flt);
        if (flt != 0u) return 7;

        f = fopen(outPath, "wb"); if (!f) return 6;
        if (fwrite([bOut contents], 1, outBytes, f) != outBytes) {{ fclose(f); return 6; }}
        fclose(f);
        return 0;
    }}
}}
"""
        )
    exe = os.path.join(build_dir, "uq_sp_metal")
    subprocess.run(
        _clang_cmd() + ["-O3", "-fobjc-arc", runner_m, "-framework", "Foundation", "-framework", "Metal", "-lm", "-o", exe],
        check=True,
        capture_output=True,
        text=True,
    )
    sp_p = os.path.join(build_dir, "sp_in.bin")
    pr_p = os.path.join(build_dir, "prop_in.bin")
    out_p = os.path.join(build_dir, "sp_out.bin")
    with open(sp_p, "wb") as f:
        f.write(bytes((SpHullSpeedC * nv)(*speeds)))
    with open(pr_p, "wb") as f:
        f.write(bytes(prop))
    txt = subprocess.check_output([exe, sp_p, pr_p, out_p, str(nv)], text=True)
    gpu_ms = float(re.search(r"GPU_MS=([0-9.]+)", txt).group(1))
    arr = np.fromfile(out_p, dtype=np.float64).reshape(nv, 16)
    return arr, gpu_ms


def run_benchmark_jbc_self_prop(
    lam_bin: str,
    backend: str,
    n_samples: int,
    seed: int,
) -> dict[str, Any]:
    """LHS ensemble + exact `@grad` sensitivity UQ on Tokyo 2015 JBC Case 1.5a self-propulsion."""
    lit_path = os.path.join(ROOT, "validation", "literature", "t2015_jbc_wave_wake.json")
    with open(lit_path, encoding="utf-8") as f:
        jbc_ds = json.load(f)
    pts = jbc_ds["propeller_mp687_open_water"]["points"]
    js = np.array([p["J"] for p in pts], dtype=np.float64)
    c_kt = np.polyfit(js, [p["KT"] for p in pts], 2)[::-1]
    c_kq10 = np.polyfit(js, [p["10KQ"] for p in pts], 2)[::-1]
    prop = SpPropCurveC(
        0.203, 1000.0, float(c_kt[0]), float(c_kt[1]), float(c_kt[2]),
        float(c_kq10[0]), float(c_kq10[1]), float(c_kq10[2]), 0.98,
    )

    params = [
        InputParam("rBare", "normal", 36.44, 0.3644, "N", "±1.0% (1-sigma) bare-hull towing resistance uncertainty"),
        InputParam("wakeFrac", "normal", 1.0 - 0.552, 0.008, "-", "±0.008 Taylor effective wake fraction uncertainty"),
        InputParam("thrustDed", "normal", 1.0 - 0.803, 0.006, "-", "±0.006 thrust deduction factor uncertainty"),
        InputParam("etaR", "normal", 1.011, 0.008, "-", "±0.008 relative rotative efficiency uncertainty"),
        InputParam("uShip", "normal", 1.179, 0.0059, "m/s", "±0.5% carriage speed calibration uncertainty"),
    ]
    sfc_nom = 18.2
    X = latin_hypercube_sample(params, n_samples, seed=seed)

    def make_speed(row: Sequence[float]) -> SpHullSpeedC:
        return SpHullSpeedC(
            uShip=float(row[4]),
            rBare=float(row[0]),
            wakeFrac=float(row[1]),
            thrustDed=float(row[2]),
            etaR=float(row[3]),
            sfc=sfc_nom,
        )

    speeds_lhs = [make_speed(row) for row in X]
    nom_row = [p.nominal for p in params]
    sp_nom = make_speed(nom_row)

    corpus = os.path.join(ROOT, "lam_hullwave", "self_propulsion.lay")
    with tempfile.TemporaryDirectory(prefix="vv_uq_jbc_") as td:
        lib_fwd, dir_fwd = _compile_c_so(lam_bin, corpus, "sp_operating_point_f64", td)
        fn_fwd = lib_fwd.lam_hydro__self_propulsion__sp_operating_point_f64
        fn_fwd.argtypes = [
            ctypes.c_int32, ctypes.POINTER(SpHullSpeedC), SpPropCurveC,
            ctypes.POINTER(SpOperatingPointC), ctypes.POINTER(ctypes.c_uint32),
        ]

        lib_vjp, _ = _compile_c_so(lam_bin, corpus, "sp_operating_point_f64.vjp", td)
        fn_vjp = lib_vjp.lam_hydro__self_propulsion__sp_operating_point_f64__vjp
        fn_vjp.argtypes = [
            ctypes.c_int32, ctypes.POINTER(SpHullSpeedC), SpPropCurveC,
            ctypes.POINTER(SpOperatingPointC),
            ctypes.POINTER(SpHullSpeedC), ctypes.POINTER(SpPropCurveC),
            ctypes.POINTER(ctypes.c_uint32),
        ]

        def eval_c(sp_list: list[SpHullSpeedC]) -> tuple[np.ndarray, float]:
            nv = len(sp_list)
            in_arr = (SpHullSpeedC * nv)(*sp_list)
            out_arr = (SpOperatingPointC * nv)()
            flt = ctypes.c_uint32(0)
            t0 = time.perf_counter()
            fn_fwd(nv, in_arr, prop, out_arr, ctypes.byref(flt))
            ms = (time.perf_counter() - t0) * 1000.0
            if flt.value != 0:
                raise RuntimeError(f"sp_operating_point_f64 C99 fault={flt.value:#x}")
            mat = np.ctypeslib.as_array(out_arr).view(np.float64).reshape(nv, 16).copy()
            return mat, ms

        c_mat, c_ms = eval_c(speeds_lhs)
        nom_mat, _ = eval_c([sp_nom])

        used_backend = "c"
        gpu_ms = None
        gpu_c_max_diff = None
        if backend == "metal":
            gpu_mat, gpu_ms = _run_sp_metal(dir_fwd, speeds_lhs, prop)
            gpu_c_max_diff = float(np.max(np.abs(gpu_mat - c_mat)))
            ens_mat = gpu_mat
            used_backend = "metal"
        else:
            ens_mat = c_mat

        # Exact reverse-mode `@grad` sensitivities at nominal point + central-FD verification
        def vjp_for_field(field_name: str) -> dict[str, float]:
            in_arr = (SpHullSpeedC * 1)(sp_nom)
            d_out = (SpOperatingPointC * 1)()
            setattr(d_out[0], field_name, 1.0)
            g_sp = (SpHullSpeedC * 1)()
            g_pr = SpPropCurveC()
            flt = ctypes.c_uint32(0)
            fn_vjp(1, in_arr, prop, d_out, g_sp, ctypes.byref(g_pr), ctypes.byref(flt))
            if flt.value != 0:
                raise RuntimeError(f"sp_operating_point_f64.vjp fault={flt.value:#x}")
            return {
                "rBare": float(g_sp[0].rBare),
                "wakeFrac": float(g_sp[0].wakeFrac),
                "thrustDed": float(g_sp[0].thrustDed),
                "etaR": float(g_sp[0].etaR),
                "uShip": float(g_sp[0].uShip),
            }

        def fd_for_field(col_idx: int) -> dict[str, float]:
            out_fd: dict[str, float] = {}
            for j, p in enumerate(params):
                h = max(1e-6 * max(abs(p.nominal), 1.0), 1e-7)
                rp = list(nom_row)
                rm = list(nom_row)
                rp[j] += h
                rm[j] -= h
                vals, _ = eval_c([make_speed(rp), make_speed(rm)])
                out_fd[p.name] = float((vals[0, col_idx] - vals[1, col_idx]) / (2.0 * h))
            return out_fd

        # Column map in SpOperatingPoint: 1=nRps, 4=kt, 9=pdW, 13=etaD
        q_specs = [
            ("n_rps", "nRps", 1, 7.80, "self_prop_n_rps", "rps"),
            ("kt", "kt", 4, 0.217, "self_prop_KT", "-"),
            ("pd_w", "pdW", 9, None, None, "W"),
        ]

        outputs: dict[str, Any] = {}
        max_grad_fd_rel_err = 0.0
        for q_key, field_name, col_idx, efd_val, e1_key, units in q_specs:
            y_samples = ens_mat[:, col_idx]
            y_nom = float(nom_mat[0, col_idx])
            ens = summarize_ensemble(y_samples)
            grads_ad = vjp_for_field(field_name)
            grads_fd = fd_for_field(col_idx)
            for pname in grads_ad:
                denom = max(abs(grads_fd[pname]), 1e-6)
                rel_d = abs(grads_ad[pname] - grads_fd[pname]) / denom
                if abs(grads_fd[pname]) > 1e-9:
                    max_grad_fd_rel_err = max(max_grad_fd_rel_err, rel_d)
            ranking = rank_sensitivities_first_order(grads_ad, params, X, y_samples)
            first_order_std = ranking[0]["first_order_total_std"] if ranking else 0.0
            entry: dict[str, Any] = {
                "units": units,
                "nominal": y_nom,
                "ensemble": ens,
                "first_order_std": first_order_std,
                "lhs_vs_first_order_std_ratio": (ens["std"] / first_order_std) if first_order_std > 1e-12 else 1.0,
                "sensitivity_ranking": ranking,
            }
            if efd_val is not None and e1_key is not None:
                e1_info = load_e1_uncertainty(lit_path, e1_key)
                if e1_info is None:
                    raise RuntimeError(f"Missing experimental_uncertainty.{e1_key} in {lit_path}")
                e1_abs = (
                    float(e1_info["combined_abs"])
                    if "combined_abs" in e1_info
                    else float(e1_info["combined_rel"]) * abs(efd_val)
                )
                entry["validation"] = validation_metric(ens, efd_val, e1_abs, nominal=y_nom)
                entry["e1_source_note"] = e1_info.get("source_note", "")
            outputs[q_key] = entry

    return {
        "benchmark": "jbc_self_prop",
        "title": "Tokyo 2015 JBC Case 1.5a Self-Propulsion (MP687 FPP, Fn = 0.142)",
        "solver_corpus": "lam_hullwave/self_propulsion.lay",
        "kernels": ["sp_operating_point_f64", "sp_operating_point_f64.vjp"],
        "literature_dataset": "validation/literature/t2015_jbc_wave_wake.json",
        "backend": used_backend,
        "n_samples": n_samples,
        "seed": seed,
        "c99_ms": round(c_ms, 4),
        "gpu_ms": round(gpu_ms, 4) if gpu_ms is not None else None,
        "gpu_vs_c99_max_diff": gpu_c_max_diff,
        "grad_vs_fd_max_rel_err": max_grad_fd_rel_err,
        "inputs": [p.to_dict() for p in params],
        "outputs": outputs,
    }


# ============================================================================
# 5. Benchmark 2: Journée (1992) Wigley IV Head-Wave UQ (`seakeeping_strip.lay`)
# ============================================================================

class StripStationC(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("dx", ctypes.c_double),
        ("b", ctypes.c_double),
        ("draft", ctypes.c_double),
        ("area", ctypes.c_double),
        ("zB", ctypes.c_double),
    ]


class StripVesselParamsC(ctypes.Structure):
    _fields_ = [
        ("rho", ctypes.c_double),
        ("g", ctypes.c_double),
        ("lengthL", ctypes.c_double),
        ("beamB", ctypes.c_double),
        ("draftT", ctypes.c_double),
        ("kg", ctypes.c_double),
        ("kxx", ctypes.c_double),
        ("kyy", ctypes.c_double),
        ("kzz", ctypes.c_double),
        ("chineFactor", ctypes.c_double),
        ("xBow", ctypes.c_double),
        ("zBowDraft", ctypes.c_double),
        ("vSlamCrit", ctypes.c_double),
        ("uRefDamp", ctypes.c_double),
    ]


class StripHydroC(ctypes.Structure):
    _fields_ = [
        ("vol", ctypes.c_double),
        ("mass", ctypes.c_double),
        ("xB", ctypes.c_double),
        ("zB", ctypes.c_double),
        ("aWp", ctypes.c_double),
        ("xF", ctypes.c_double),
        ("c33", ctypes.c_double),
        ("c35", ctypes.c_double),
        ("c55", ctypes.c_double),
        ("c44", ctypes.c_double),
        ("i44", ctypes.c_double),
        ("i55", ctypes.c_double),
        ("i66", ctypes.c_double),
    ]


class StripWaveQueryC(ctypes.Structure):
    _fields_ = [
        ("omega0", ctypes.c_double),
        ("k", ctypes.c_double),
        ("betaRad", ctypes.c_double),
        ("u0", ctypes.c_double),
        ("depthH", ctypes.c_double),
        ("omegaMoor", ctypes.c_double),
    ]


class StripRaoHitC(ctypes.Structure):
    _fields_ = [
        ("omegaE", ctypes.c_double),
        ("surgeRao", ctypes.c_double),
        ("swayRao", ctypes.c_double),
        ("heaveRao", ctypes.c_double),
        ("rollRao", ctypes.c_double),
        ("pitchRao", ctypes.c_double),
        ("yawRao", ctypes.c_double),
        ("heavePhaseRad", ctypes.c_double),
        ("pitchPhaseRad", ctypes.c_double),
        ("rollPhaseRad", ctypes.c_double),
        ("rawPerA2", ctypes.c_double),
        ("sigmaAwX", ctypes.c_double),
        ("sigmaAwY", ctypes.c_double),
        ("zRelBowRao", ctypes.c_double),
        ("vRelBowRao", ctypes.c_double),
        ("zBowRao", ctypes.c_double),
    ]


def _build_journee_wigley_iv_stations(L: float, B: float, T: float, a2: float, alpha: float, n_sta: int = 100) -> list[StripStationC]:
    _trapz = getattr(np, "trapezoid", np.trapz)
    dx = L / n_sta
    z_q = np.linspace(0.0, 1.0, 65)
    stations: list[StripStationC] = []
    for i in range(n_sta):
        x = -0.5 * L + (i + 0.5) * dx
        xi = 2.0 * x / L
        wl_fac = max(1e-4, (1.0 - xi * xi) * (1.0 + a2 * xi * xi))
        b = 0.5 * B * wl_fac
        eta = (1.0 - z_q * z_q) * wl_fac + alpha * (z_q * z_q) * (1.0 - z_q ** 8) * ((1.0 - xi * xi) ** 4)
        y_prof = 0.5 * B * np.maximum(eta, 0.0)
        area = float(2.0 * T * _trapz(y_prof, z_q))
        mom_z = float(2.0 * T * T * _trapz(y_prof * (-z_q), z_q))
        zB = (mom_z / area) if area > 1e-12 else (-0.4 * T)
        stations.append(StripStationC(x, dx, b, T, area, zB))
    return stations


def _run_strip_metal_ensemble(
    build_dir: str,
    stations: list[StripStationC],
    hydros: list[StripHydroC],
    vessels: list[StripVesselParamsC],
    queries: list[StripWaveQueryC],
) -> tuple[np.ndarray, float]:
    """Run all N LHS strip-theory realizations on Apple Metal GPU (compile once, batch N dispatches)."""
    ns = len(stations)
    n_ens = len(queries)
    with open(os.path.join(build_dir, "bench_metal.m"), encoding="utf-8") as fm:
        bench_m = fm.read()
    main_idx = bench_m.index("\nint main(")
    body = bench_m[:main_idx]
    pso_names = re.findall(r'newFunctionWithName:@"([^"]+)"', bench_m[main_idx:])
    metal_path = os.path.join(build_dir, "kernel.metal")
    m_sig = re.search(r"lam_seakeeping__strip__strip_rao_6dof_f64_metal_run\(([^)]+)\)", body)
    if not m_sig:
        raise RuntimeError("Could not parse Metal runner signature for strip_rao_6dof_f64")
    sig_args = m_sig.group(1)
    hyd_ty = re.search(r"(\w+)\s+in_hydro", sig_args).group(1)
    ves_ty = re.search(r"(\w+)\s+in_vessel", sig_args).group(1)
    pso_init = "\n".join(
        f'        id<MTLFunction> fn_{i} = [lib newFunctionWithName:@"{nm}"]; if (!fn_{i}) return 9;'
        f' psos[{i}] = [dev newComputePipelineStateWithFunction:fn_{i} error:&err]; if (!psos[{i}]) return 10;'
        for i, nm in enumerate(pso_names)
    )
    runner_m = os.path.join(build_dir, "uq_strip_metal.m")
    with open(runner_m, "w", encoding="utf-8") as fo:
        fo.write(
            "#include <mach/mach_time.h>\n"
            + body
            + f"""
int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 8) return 1;
        const char* staPath = argv[1];
        const char* hydPath = argv[2];
        const char* vesPath = argv[3];
        const char* qPath   = argv[4];
        const char* outPath = argv[5];
        int32_t NS   = atoi(argv[6]);
        int32_t NENS = atoi(argv[7]);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) return 2;
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:@"{metal_path}" encoding:NSUTF8StringEncoding error:&err];
        if (!src) return 3;
{_metal_compile_opts_objc()}
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) return 3;
        id<MTLComputePipelineState> psos[{len(pso_names)}];
{pso_init}

        size_t staBytes = (size_t)NS * 6 * sizeof(double);
        size_t qOne     = 6 * sizeof(double);
        size_t outOne   = 16 * sizeof(double);

        id<MTLBuffer> bSta = [dev newBufferWithLength:staBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQ   = [dev newBufferWithLength:qOne     options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:outOne   options:MTLResourceStorageModeShared];
        if (!bSta || !bQ || !bOut) return 4;

        FILE* f = fopen(staPath, "rb"); if (!f) return 5;
        if (fread([bSta contents], 1, staBytes, f) != staBytes) {{ fclose(f); return 5; }}
        fclose(f);

        {hyd_ty}* hydArr = ({hyd_ty}*)malloc((size_t)NENS * sizeof({hyd_ty}));
        {ves_ty}* vesArr = ({ves_ty}*)malloc((size_t)NENS * sizeof({ves_ty}));
        double*   qArr   = (double*)malloc((size_t)NENS * qOne);
        double*   outArr = (double*)malloc((size_t)NENS * outOne);
        if (!hydArr || !vesArr || !qArr || !outArr) return 4;

        f = fopen(hydPath, "rb"); if (!f) return 5;
        if (fread(hydArr, sizeof({hyd_ty}), (size_t)NENS, f) != (size_t)NENS) {{ fclose(f); return 5; }}
        fclose(f);
        f = fopen(vesPath, "rb"); if (!f) return 5;
        if (fread(vesArr, sizeof({ves_ty}), (size_t)NENS, f) != (size_t)NENS) {{ fclose(f); return 5; }}
        fclose(f);
        f = fopen(qPath, "rb"); if (!f) return 5;
        if (fread(qArr, qOne, (size_t)NENS, f) != (size_t)NENS) {{ fclose(f); return 5; }}
        fclose(f);

        uint32_t flt_acc = 0u;
        mach_timebase_info_data_t tb; mach_timebase_info(&tb);
        uint64_t t0 = mach_absolute_time();
        for (int i = 0; i < NENS; i++) {{
            memcpy([bQ contents], qArr + (size_t)i * 6, qOne);
            uint32_t flt = 0u;
            lam_seakeeping__strip__strip_rao_6dof_f64_metal_run(
                dev, queue, psos, NS, 1, bSta, hydArr[i], vesArr[i], bQ, bOut, &flt
            );
            flt_acc |= flt;
            memcpy(outArr + (size_t)i * 16, [bOut contents], outOne);
        }}
        uint64_t t1 = mach_absolute_time();
        double ms = (double)(t1 - t0) * tb.numer / tb.denom / 1e6;
        printf("GPU_MS=%.4f FAULT=%u\\n", ms, flt_acc);

        f = fopen(outPath, "wb"); if (!f) return 6;
        if (fwrite(outArr, outOne, (size_t)NENS, f) != (size_t)NENS) {{ fclose(f); return 6; }}
        fclose(f);
        free(hydArr); free(vesArr); free(qArr); free(outArr);
        return flt_acc == 0u ? 0 : 7;
    }}
}}
"""
        )
    exe = os.path.join(build_dir, "uq_strip_metal")
    subprocess.run(
        _clang_cmd() + ["-O3", "-fobjc-arc", runner_m, "-framework", "Foundation", "-framework", "Metal", "-lm", "-o", exe],
        check=True,
        capture_output=True,
        text=True,
    )
    sta_p = os.path.join(build_dir, "sta.bin")
    hyd_p = os.path.join(build_dir, "hyd.bin")
    ves_p = os.path.join(build_dir, "ves.bin")
    q_p = os.path.join(build_dir, "q.bin")
    out_p = os.path.join(build_dir, "out.bin")
    with open(sta_p, "wb") as f:
        f.write(bytes((StripStationC * ns)(*stations)))
    with open(hyd_p, "wb") as f:
        f.write(bytes((StripHydroC * n_ens)(*hydros)))
    with open(ves_p, "wb") as f:
        f.write(bytes((StripVesselParamsC * n_ens)(*vessels)))
    with open(q_p, "wb") as f:
        f.write(bytes((StripWaveQueryC * n_ens)(*queries)))
    txt = subprocess.check_output([exe, sta_p, hyd_p, ves_p, q_p, out_p, str(ns), str(n_ens)], text=True)
    gpu_ms = float(re.search(r"GPU_MS=([0-9.]+)", txt).group(1))
    arr = np.fromfile(out_p, dtype=np.float64).reshape(n_ens, 16)
    return arr, gpu_ms


def run_benchmark_journee_strip(
    lam_bin: str,
    backend: str,
    n_samples: int,
    seed: int,
) -> dict[str, Any]:
    """LHS ensemble + chained `@grad` sensitivity UQ on Journée (1992) Wigley IV head waves."""
    lit_path = os.path.join(ROOT, "validation", "literature", "journee_1992_wigley.json")
    with open(lit_path, encoding="utf-8") as f:
        j_data = json.load(f)
    m4 = j_data["models"]["IV"]
    L4, B4, T4 = float(m4["L_m"]), float(m4["B_m"]), float(m4["T_m"])
    g = 9.81
    u_nom = 0.20 * math.sqrt(g * L4)
    lam_nom = 1.25

    # Extract EFD reference at Fn = 0.20, lambda/L = 1.25 (group 2 preferred as in validate_seakeeping_strip.py)
    efd_row = None
    for r in m4["table8_motions_added_resistance"]["Fn_0.20"]:
        if abs(float(r["lambda_over_L"]) - lam_nom) < 1e-6:
            if efd_row is None or r.get("amplitude_group") == 2:
                efd_row = r
    if efd_row is None:
        raise RuntimeError("Missing Model IV Fn=0.20 lambda/L=1.25 entry in journee_1992_wigley.json")

    stations = _build_journee_wigley_iv_stations(L=L4, B=B4, T=T4, a2=float(m4["a2"]), alpha=float(m4["alpha"]), n_sta=100)
    ns = len(stations)

    params = [
        InputParam("kyy_m", "normal", float(m4["kyy_m"]), 0.015, "m", "±2.0% (1-sigma) pitch radius of gyration swing-table uncertainty"),
        InputParam("kg_m", "normal", float(m4["KG_m"]), 0.005, "m", "±5 mm vertical CG / ballast uncertainty"),
        InputParam("u0_m_s", "normal", u_nom, 0.01 * u_nom, "m/s", "±1.0% towing-carriage speed calibration uncertainty"),
        InputParam("lam_over_L", "normal", lam_nom, 0.015, "-", "±1.2% wavemaker wavelength / period uncertainty"),
        InputParam("beta_deg", "normal", 180.0, 2.0, "deg", "±2.0 deg head-wave alignment uncertainty"),
    ]
    X = latin_hypercube_sample(params, n_samples, seed=seed)
    nom_row = [p.nominal for p in params]

    def make_ves_and_q(row: Sequence[float]) -> tuple[StripVesselParamsC, StripWaveQueryC]:
        kyy, kg, u0, lam_l, beta_deg = (float(v) for v in row)
        ves = StripVesselParamsC(
            rho=1000.0, g=g, lengthL=L4, beamB=B4, draftT=T4,
            kg=kg, kxx=0.35 * B4, kyy=kyy, kzz=kyy,
            chineFactor=0.0, xBow=-0.4 * L4, zBowDraft=T4,
            vSlamCrit=0.093 * math.sqrt(g * L4), uRefDamp=u_nom,
        )
        k = 2.0 * math.pi / (lam_l * L4)
        om0 = math.sqrt(g * k)
        q = StripWaveQueryC(om0, k, math.radians(beta_deg), u0, 20.0, 0.0)
        return ves, q

    corpus = os.path.join(ROOT, "lam_seakeeping", "seakeeping_strip.lay")
    with tempfile.TemporaryDirectory(prefix="vv_uq_journee_") as td:
        lib_hyd, _ = _compile_c_so(lam_bin, corpus, "strip_hydrostatics_f64", td)
        fn_hyd = lib_hyd.lam_seakeeping__strip__strip_hydrostatics_f64
        fn_hyd.argtypes = [
            ctypes.c_int32, ctypes.POINTER(StripStationC), StripVesselParamsC,
            ctypes.POINTER(StripHydroC), ctypes.POINTER(ctypes.c_uint32),
        ]

        lib_rao, dir_rao = _compile_c_so(lam_bin, corpus, "strip_rao_6dof_f64", td)
        fn_rao = lib_rao.lam_seakeeping__strip__strip_rao_6dof_f64
        fn_rao.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(StripStationC), StripHydroC, StripVesselParamsC,
            ctypes.POINTER(StripWaveQueryC),
            ctypes.POINTER(StripRaoHitC), ctypes.POINTER(ctypes.c_uint32),
        ]

        lib_hyd_vjp, _ = _compile_c_so(lam_bin, corpus, "strip_hydrostatics_f64.vjp", td)
        fn_hyd_vjp = lib_hyd_vjp.lam_seakeeping__strip__strip_hydrostatics_f64__vjp
        fn_hyd_vjp.argtypes = [
            ctypes.c_int32, ctypes.POINTER(StripStationC), StripVesselParamsC, StripHydroC,
            ctypes.POINTER(StripStationC), ctypes.POINTER(StripVesselParamsC),
            ctypes.POINTER(ctypes.c_uint32),
        ]

        lib_rao_vjp, _ = _compile_c_so(lam_bin, corpus, "strip_rao_6dof_f64.vjp", td)
        fn_rao_vjp = lib_rao_vjp.lam_seakeeping__strip__strip_rao_6dof_f64__vjp
        fn_rao_vjp.argtypes = [
            ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(StripStationC), StripHydroC, StripVesselParamsC,
            ctypes.POINTER(StripWaveQueryC), ctypes.POINTER(StripRaoHitC),
            ctypes.POINTER(StripStationC), ctypes.POINTER(StripHydroC),
            ctypes.POINTER(StripVesselParamsC), ctypes.POINTER(StripWaveQueryC),
            ctypes.POINTER(ctypes.c_uint32),
        ]

        sta_arr = (StripStationC * ns)(*stations)

        def eval_hydro(ves: StripVesselParamsC) -> StripHydroC:
            out = StripHydroC()
            flt = ctypes.c_uint32(0)
            fn_hyd(ns, sta_arr, ves, ctypes.byref(out), ctypes.byref(flt))
            if flt.value != 0:
                raise RuntimeError(f"strip_hydrostatics_f64 fault={flt.value:#x}")
            return out

        def eval_one_c(row: Sequence[float]) -> np.ndarray:
            ves, q = make_ves_and_q(row)
            hyd = eval_hydro(ves)
            q_arr = (StripWaveQueryC * 1)(q)
            out = (StripRaoHitC * 1)()
            flt = ctypes.c_uint32(0)
            fn_rao(ns, 1, sta_arr, hyd, ves, q_arr, out, ctypes.byref(flt))
            if flt.value != 0:
                raise RuntimeError(f"strip_rao_6dof_f64 fault={flt.value:#x}")
            return np.ctypeslib.as_array(out).view(np.float64).reshape(16).copy()

        # Precompute (hyd, ves, q) for all LHS draws
        vessels_lhs: list[StripVesselParamsC] = []
        hydros_lhs: list[StripHydroC] = []
        queries_lhs: list[StripWaveQueryC] = []
        for row in X:
            ves, q = make_ves_and_q(row)
            vessels_lhs.append(ves)
            hydros_lhs.append(eval_hydro(ves))
            queries_lhs.append(q)

        # C99 ensemble evaluation
        c_mat = np.empty((n_samples, 16), dtype=np.float64)
        t0 = time.perf_counter()
        for i in range(n_samples):
            q_arr = (StripWaveQueryC * 1)(queries_lhs[i])
            out = (StripRaoHitC * 1)()
            flt = ctypes.c_uint32(0)
            fn_rao(ns, 1, sta_arr, hydros_lhs[i], vessels_lhs[i], q_arr, out, ctypes.byref(flt))
            if flt.value != 0:
                raise RuntimeError(f"strip_rao_6dof_f64 C99 fault={flt.value:#x}")
            c_mat[i] = np.ctypeslib.as_array(out).view(np.float64).reshape(16)
        c_ms = (time.perf_counter() - t0) * 1000.0
        nom_vec = eval_one_c(nom_row)

        used_backend = "c"
        gpu_ms = None
        gpu_c_max_diff = None
        if backend == "metal":
            gpu_mat, gpu_ms = _run_strip_metal_ensemble(dir_rao, stations, hydros_lhs, vessels_lhs, queries_lhs)
            gpu_c_max_diff = float(np.max(np.abs(gpu_mat - c_mat)))
            ens_mat = gpu_mat
            used_backend = "metal"
        else:
            ens_mat = c_mat

        # Exact chained reverse-mode `@grad` at nominal point (`strip_rao_6dof_f64.vjp` -> `strip_hydrostatics_f64.vjp`)
        ves_nom, q_nom = make_ves_and_q(nom_row)
        hyd_nom = eval_hydro(ves_nom)

        def vjp_for_field(field_name: str) -> dict[str, float]:
            q_arr = (StripWaveQueryC * 1)(q_nom)
            d_out = (StripRaoHitC * 1)()
            setattr(d_out[0], field_name, 1.0)
            g_sta = (StripStationC * ns)()
            g_hyd = StripHydroC()
            g_ves = StripVesselParamsC()
            g_q = (StripWaveQueryC * 1)()
            flt = ctypes.c_uint32(0)
            fn_rao_vjp(
                ns, 1, sta_arr, hyd_nom, ves_nom, q_arr, d_out,
                g_sta, ctypes.byref(g_hyd), ctypes.byref(g_ves), g_q, ctypes.byref(flt),
            )
            if flt.value != 0:
                raise RuntimeError(f"strip_rao_6dof_f64.vjp fault={flt.value:#x}")

            g_sta2 = (StripStationC * ns)()
            g_ves_hyd = StripVesselParamsC()
            flt2 = ctypes.c_uint32(0)
            fn_hyd_vjp(ns, sta_arr, ves_nom, g_hyd, g_sta2, ctypes.byref(g_ves_hyd), ctypes.byref(flt2))
            if flt2.value != 0:
                raise RuntimeError(f"strip_hydrostatics_f64.vjp fault={flt2.value:#x}")

            # Chain rule for kyy = kzz, and for lam_over_L -> (k, omega0) and beta_deg -> betaRad
            dk_dlam = -2.0 * math.pi / (lam_nom * lam_nom * L4)
            dom_dlam = 0.5 * g / q_nom.omega0 * dk_dlam
            return {
                "kyy_m": float((g_ves.kyy + g_ves_hyd.kyy) + (g_ves.kzz + g_ves_hyd.kzz)),
                "kg_m": float(g_ves.kg + g_ves_hyd.kg),
                "u0_m_s": float(g_q[0].u0),
                "lam_over_L": float(g_q[0].k * dk_dlam + g_q[0].omega0 * dom_dlam),
                "beta_deg": float(g_q[0].betaRad * (math.pi / 180.0)),
            }

        def fd_for_col(col_idx: int) -> dict[str, float]:
            out_fd: dict[str, float] = {}
            for j, p in enumerate(params):
                h = max(1e-5 * max(abs(p.nominal), 1.0), 1e-6)
                rp = list(nom_row)
                rm = list(nom_row)
                rp[j] += h
                rm[j] -= h
                vp = float(eval_one_c(rp)[col_idx])
                vm = float(eval_one_c(rm)[col_idx])
                out_fd[p.name] = (vp - vm) / (2.0 * h)
            return out_fd

        # Column map in StripRaoHit: 3=heaveRao, 5=pitchRao, 11=sigmaAwX
        q_specs = [
            ("heave_rao", "heaveRao", 3, float(efd_row["heave_rao"]), "heave_rao", "-"),
            ("pitch_rao", "pitchRao", 5, float(efd_row["pitch_rao_slope"]), "pitch_rao", "-"),
            ("sigma_aw", "sigmaAwX", 11, float(efd_row["added_res_sigma_aw"]), "added_resistance_sigma_aw", "-"),
        ]

        outputs: dict[str, Any] = {}
        max_grad_fd_rel_err = 0.0
        for q_key, field_name, col_idx, efd_val, e1_key, units in q_specs:
            y_samples = ens_mat[:, col_idx]
            y_nom = float(nom_vec[col_idx])
            ens = summarize_ensemble(y_samples)
            grads_ad = vjp_for_field(field_name)
            grads_fd = fd_for_col(col_idx)
            for pname in grads_ad:
                if abs(grads_fd[pname]) > 1e-6:
                    rel_d = abs(grads_ad[pname] - grads_fd[pname]) / abs(grads_fd[pname])
                    max_grad_fd_rel_err = max(max_grad_fd_rel_err, rel_d)
            ranking = rank_sensitivities_first_order(grads_ad, params, X, y_samples)
            first_order_std = ranking[0]["first_order_total_std"] if ranking else 0.0

            e1_info = load_e1_uncertainty(lit_path, e1_key)
            if e1_info is None:
                raise RuntimeError(f"Missing experimental_uncertainty.{e1_key} in {lit_path}")
            e1_abs = (
                float(e1_info["combined_abs"])
                if "combined_abs" in e1_info
                else float(e1_info["combined_rel"]) * abs(efd_val)
            )
            outputs[q_key] = {
                "units": units,
                "nominal": y_nom,
                "ensemble": ens,
                "first_order_std": first_order_std,
                "lhs_vs_first_order_std_ratio": (ens["std"] / first_order_std) if first_order_std > 1e-12 else 1.0,
                "sensitivity_ranking": ranking,
                "validation": validation_metric(ens, efd_val, e1_abs, nominal=y_nom),
                "e1_source_note": e1_info.get("source_note", ""),
            }

    return {
        "benchmark": "journee_strip",
        "title": "Journée (1992) TU Delft Wigley Model IV Head Waves (Fn = 0.20, lambda/L = 1.25)",
        "solver_corpus": "lam_seakeeping/seakeeping_strip.lay",
        "kernels": [
            "strip_hydrostatics_f64",
            "strip_rao_6dof_f64",
            "strip_hydrostatics_f64.vjp",
            "strip_rao_6dof_f64.vjp",
        ],
        "literature_dataset": "validation/literature/journee_1992_wigley.json",
        "backend": used_backend,
        "n_samples": n_samples,
        "seed": seed,
        "c99_ms": round(c_ms, 4),
        "gpu_ms": round(gpu_ms, 4) if gpu_ms is not None else None,
        "gpu_vs_c99_max_diff": gpu_c_max_diff,
        "grad_vs_fd_max_rel_err": max_grad_fd_rel_err,
        "inputs": [p.to_dict() for p in params],
        "outputs": outputs,
    }


# ============================================================================
# 6. CLI Entry Point
# ============================================================================

BENCHMARKS: dict[str, Callable[[str, str, int, int], dict[str, Any]]] = {
    "jbc_self_prop": run_benchmark_jbc_self_prop,
    "journee_strip": run_benchmark_journee_strip,
}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run LHS input-UQ ensembles and @grad sensitivity rankings on flagship Laminate benchmarks."
    )
    ap.add_argument("--backend", choices=("auto", "metal", "c"), default="auto", help="Execution backend (default: auto)")
    ap.add_argument("--samples", type=int, default=64, help="Number of LHS ensemble samples per benchmark (default: 64)")
    ap.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed (default: 2026)")
    ap.add_argument("--only", default="", help="Comma-separated subset of benchmarks (jbc_self_prop,journee_strip)")
    ap.add_argument("--json-out", default="", help="Optional path to write structured UQ JSON report")
    args = ap.parse_args(argv)

    backend = ("metal" if sys.platform == "darwin" else "c") if args.backend == "auto" else args.backend
    if args.only:
        names = [n.strip() for n in args.only.split(",") if n.strip()]
        unknown = [n for n in names if n not in BENCHMARKS]
        if unknown:
            raise SystemExit(f"Unknown benchmark(s): {', '.join(unknown)}; choices: {', '.join(BENCHMARKS)}")
    else:
        names = list(BENCHMARKS)

    lam_bin = _resolve_lam_bin()
    print(f"V&V Input-UQ Ensemble & @grad Sensitivity Runner (backend={backend}, N={args.samples}, seed={args.seed})")
    print(f"  lam: {lam_bin}")

    results: dict[str, Any] = {
        "schema": 1,
        "backend": backend,
        "n_samples": args.samples,
        "seed": args.seed,
        "benchmarks": {},
    }

    all_ok = True
    for name in names:
        res = BENCHMARKS[name](lam_bin, backend, args.samples, args.seed)
        results["benchmarks"][name] = res
        print(f"\n=== {res['title']} ({res['backend'].upper()}, N={res['n_samples']}) ===")
        timing = f"C99={res['c99_ms']:.2f} ms"
        if res["gpu_ms"] is not None:
            timing += f", Metal GPU={res['gpu_ms']:.2f} ms (max |GPU-C99|={res['gpu_vs_c99_max_diff']:.2e})"
        print(f"  Timing: {timing} | max @grad-vs-FD rel err = {res['grad_vs_fd_max_rel_err']:.2e}")

        # Parity & @grad checks
        grad_ok = res["grad_vs_fd_max_rel_err"] < 1e-4
        print(f"  [{'PASS' if grad_ok else 'FAIL'}] {name} @grad VJP vs central-FD sensitivity parity ({res['grad_vs_fd_max_rel_err']:.2e} < 1e-4)")
        all_ok = all_ok and grad_ok
        if res["gpu_vs_c99_max_diff"] is not None:
            gpu_ok = res["gpu_vs_c99_max_diff"] < 1e-8
            print(f"  [{'PASS' if gpu_ok else 'FAIL'}] {name} Metal GPU vs C99 ensemble parity ({res['gpu_vs_c99_max_diff']:.2e} < 1e-8)")
            all_ok = all_ok and gpu_ok

        for qk, qo in res["outputs"].items():
            ens = qo["ensemble"]
            top = qo["sensitivity_ranking"][0]
            line = (
                f"  {qk:10s}: mean={ens['mean']:.4f} ± {ens['ci95_half']:.4f} (95% LHS) "
                f"| top driver: {top['param']} (S1={top['var_share']*100:.1f}%, rho_S={top.get('spearman_rho', 0.0):+.2f})"
            )
            if "validation" in qo:
                v = qo["validation"]
                line += (
                    f" | EFD={v['efd']:.4f} ± {v['e1_abs']:.4f} (E1) "
                    f"| U_val={v['u_val_95']:.4f}, |E|/U_val={v['abs_err_over_u_val']:.2f}"
                )
                print(line)
                fin_ok = math.isfinite(v["u_val_95"]) and v["u_val_95"] > 0.0
                print(f"  [{'PASS' if fin_ok else 'FAIL'}] {name}.{qk} U_val finite & positive (|E|/U_val={v['abs_err_over_u_val']:.2f})")
                all_ok = all_ok and fin_ok
            else:
                print(line)

    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
        print(f"\nWrote {args.json_out}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
