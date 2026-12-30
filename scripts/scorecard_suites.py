#!/usr/bin/env python3
"""Suite registry and result extractors for `scripts/scorecard.py`.

Every validation runner under `scripts/` is either registered in `SUITES` or listed in
`EXCLUDED` with the reason it is left out; `scorecard.py check` fails when a new
`validate_*.py` / `run_*.py` appears in neither, so the scorecard cannot silently fall behind.

A suite contributes three layers of evidence, each cheaper to add than the next:

  1. run status   exit code and wall time of the runner (every suite).
  2. status lines `[PASS]` / `[FAIL]` / `[MET ]` / `[MISS]` lines scraped from its log
                  (every suite that prints them; no change to the runner).
  3. checks       measured-vs-reference numbers read from the runner's result JSON by an
                  `extract` function here (suites that write structured results).

Only layer 3 is scored against accuracy targets. Targets come from `validation/baselines.json`
(`future_phase_gates`, plus the per-quantity defaults in `scorecard_targets`); a check with no
target is reported as `info` and never counted as met or missed.

This module imports nothing outside the standard library so that `score`, `render` and
`check` run on a machine with no compiler and no GPU.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Reference types, strongest evidence first. The renderer keeps them apart because "within 5% of
# a towing tank" and "within 5% of where it was last week" are different claims.
REF_EFD = "efd"  # towing tank, wind tunnel, water tunnel, drop test, full-scale trial
REF_ANALYTIC = "analytic"  # exact solution, DNS, or a published semi-analytic table
REF_CROSS = "cross-code"  # another code: OpenFOAM, Capytaine, strip theory, a sibling solver
REF_KINDS = (REF_EFD, REF_ANALYTIC, REF_CROSS)
REF_LABEL = {REF_EFD: "Lab data", REF_ANALYTIC: "Analytic / DNS", REF_CROSS: "Cross-code"}

# Verification vs. Validation categories (Oberkampf & Trucano 2002, SAND2002-0529 / AIAA G-077-1998):
#   - code_verification:     "Are we solving the equations right?" Exact analytical solutions, MMS,
#                            C99/Metal & @grad/FD parity, conservation/symmetry checks, and cross-code
#                            comparisons (OpenFOAM, Capytaine, strip theory — §3.4.3: code comparisons
#                            are verification, never validation). Bounds E3 and code-side E4.
#   - solution_verification: Quantifying acknowledged discretization/iterative error E4 on specific
#                            calculations (grid/timestep convergence, observed order p~, GCI,
#                            iterative residual and domain-size sensitivity).
#   - empirical_validation:  "Are we solving the right equations?" Comparisons against physical
#                            experiments only (towing tank, water/wind tunnel, drop test, sea trials)
#                            to assess physical model fidelity E2 against experimental uncertainty E1.
VV_CODE = "code_verification"
VV_SOLUTION = "solution_verification"
VV_VALIDATION = "empirical_validation"
VV_KINDS = (VV_CODE, VV_SOLUTION, VV_VALIDATION)
VV_LABEL = {
    VV_CODE: "Code verification",
    VV_SOLUTION: "Solution verification",
    VV_VALIDATION: "Empirical validation",
}
VV_SHORT = {
    VV_CODE: "Code verif.",
    VV_SOLUTION: "Solution verif.",
    VV_VALIDATION: "Empirical val.",
}

# Oberkampf & Trucano (2002, §2.4, §4.2, Figs. 4 & 8-9) 4-tier Validation Hierarchy:
#   1. unit:      Single element of physics, simple geometry, tight E1 (e.g., 2D airfoil polars,
#                 free dam-break column, wedge drop slamming).
#   2. benchmark: 2-3 coupled physics on specially fabricated non-operational hardware (e.g.,
#                 DARPA SUBOFF, towing-tank hull resistance, 3D AMC foil, MARIN dam break,
#                 Journée Wigley IV head waves, DTMB 5512 roll decay/drift, PPTC VP1304).
#   3. subsystem: Operational component/subsystem with >=3 coupled physics (e.g., JBC FPP
#                 self-propulsion, catamaran + stern Hull Vane/T-foil, ONRT 5613 free-running).
#   4. system:    Full-scale or operational craft under realistic sea conditions (explicitly
#                 tracked even at 0/0 to expose full-scale sea-trial coverage gaps).
VAL_TIER_UNIT = "unit"
VAL_TIER_BENCHMARK = "benchmark"
VAL_TIER_SUBSYSTEM = "subsystem"
VAL_TIER_SYSTEM = "system"
VAL_TIERS = (VAL_TIER_UNIT, VAL_TIER_BENCHMARK, VAL_TIER_SUBSYSTEM, VAL_TIER_SYSTEM)
VAL_TIER_LABEL = {
    VAL_TIER_UNIT: "1. Unit problems",
    VAL_TIER_BENCHMARK: "2. Benchmark cases",
    VAL_TIER_SUBSYSTEM: "3. Subsystem cases",
    VAL_TIER_SYSTEM: "4. Complete system",
}
VAL_TIER_SHORT = {
    VAL_TIER_UNIT: "Unit",
    VAL_TIER_BENCHMARK: "Benchmark",
    VAL_TIER_SUBSYSTEM: "Subsystem",
    VAL_TIER_SYSTEM: "System",
}

# Application-driven Validation Pyramids (see validation/VV_HIERARCHY.md).
APP_FOILING = "foiling_multihull"
APP_MONOHULL = "displacement_planing_monohull"
APP_PROPULSION = "self_propelled_vessel"
APP_PYRAMIDS = (APP_FOILING, APP_MONOHULL, APP_PROPULSION)
APP_LABEL = {
    APP_FOILING: "High-speed foiling / semi-foiling multihull",
    APP_MONOHULL: "Displacement / planing monohull in calm water and seaways",
    APP_PROPULSION: "Self-propelled marine vessel",
}

# Calibration vs. Validation independence split (Oberkampf & Trucano 2002 §4.1.2, §4.3 Guideline 4):
#   - blind_validation: Frozen-parameter held-out EFD benchmark (never tuned against).
#   - calibration_dev:  Used during model development, closure selection, or parameter tuning.
# See validation/CALIBRATION_MANIFEST.md & .json for the full 36-dataset split and parameter ledger.
SPLIT_BLIND = "blind_validation"
SPLIT_CALIBRATION = "calibration_dev"
VAL_SPLITS = (SPLIT_BLIND, SPLIT_CALIBRATION)
VAL_SPLIT_LABEL = {
    SPLIT_BLIND: "Blind validation (held-out)",
    SPLIT_CALIBRATION: "Calibration / dev",
}
VAL_SPLIT_SHORT = {
    SPLIT_BLIND: "Blind val.",
    SPLIT_CALIBRATION: "Calib/dev",
}

# Oberkampf & Trucano (2002, §4.3 Guideline 5, pp. 72-73) Measurement Specificity Ladder:
#   L1_global:          Global forces, moments, hydrostatics & integrated 6-DOF motions
#   L2_component:       Component / appendage forces & moments (foil, rudder, propeller,
#                       spanwise section loads, pressure-vs-friction drag decomposition)
#   L3_surface_or_wave: Local surface pressure Cp(x), hull wave profiles zeta(x),
#                       wave-probe time histories (H1-H4) & impact pressure gauges (P1-P8)
#   L4_wall_shear:      Local wall shear stress / skin-friction distributions Cf(x)
#   L5_flow_field:      Local 3D flow-field velocity & wake distributions (u, v, w)
MEAS_L1_GLOBAL = "L1_global"
MEAS_L2_COMPONENT = "L2_component"
MEAS_L3_SURFACE_WAVE = "L3_surface_or_wave"
MEAS_L4_WALL_SHEAR = "L4_wall_shear"
MEAS_L5_FLOW_FIELD = "L5_flow_field"
MEAS_LEVELS = (
    MEAS_L1_GLOBAL,
    MEAS_L2_COMPONENT,
    MEAS_L3_SURFACE_WAVE,
    MEAS_L4_WALL_SHEAR,
    MEAS_L5_FLOW_FIELD,
)
MEAS_LEVEL_LABEL = {
    MEAS_L1_GLOBAL: "L1. Global forces & motions",
    MEAS_L2_COMPONENT: "L2. Component / appendage & drag split",
    MEAS_L3_SURFACE_WAVE: "L3. Surface pressure & wave profiles",
    MEAS_L4_WALL_SHEAR: "L4. Wall shear / skin friction Cf(x)",
    MEAS_L5_FLOW_FIELD: "L5. Flow-field velocity & wake",
}
MEAS_LEVEL_SHORT = {
    MEAS_L1_GLOBAL: "L1 Global",
    MEAS_L2_COMPONENT: "L2 Comp.",
    MEAS_L3_SURFACE_WAVE: "L3 Surf/Wave",
    MEAS_L4_WALL_SHEAR: "L4 Shear",
    MEAS_L5_FLOW_FIELD: "L5 Field",
}

# Test-purpose roles separating fast regression-stability checks from algorithm-verification
# accuracy/order checks and empirical validation (Oberkampf & Trucano 2002 §3.4.1-3.4.3).
ROLE_REGRESSION = "regression_stability"
ROLE_ALGORITHM = "algorithm_verification"
ROLE_VALIDATION = "empirical_validation"
ROLE_KINDS = (ROLE_REGRESSION, ROLE_ALGORITHM, ROLE_VALIDATION)
ROLE_SHORT = {
    ROLE_REGRESSION: "Regression",
    ROLE_ALGORITHM: "Algorithm",
    ROLE_VALIDATION: "Empirical",
}


def vv_for_ref(ref: str) -> str:
    """Default V&V category implied by a check's reference type."""
    return VV_VALIDATION if ref == REF_EFD else VV_CODE

# Sources whose edits make a recorded run stale, per solver group (`scorecard.py stale`).
_SHARED = ("stdlib", "scripts/lam_sim.py", "laminate.toml")
SOLVER_SOURCES = {
    "hydro": ("lam_hydro",),
    "hullwave": ("lam_hullwave", "lam_sdf_brick"),
    "hw_ad": ("lam_hullwave", "lam_hydro"),
    "prop": ("lam_hullwave",),
    "strip": ("lam_seakeeping/seakeeping_strip.lay", "lam_seakeeping/seakeeping_strip.lam"),
    "vof": ("lam_vof",),
    "les": ("lam_les", "lam_sdf_brick", "lam_sdf_foil"),
    "interfoam": ("lam_interfoam", "lam_sdf_brick", "lam_sdf_foil"),
    "seakeeping": ("lam_seakeeping", "lam_sdf_brick", "lam_sdf_foil"),
    "geometry": ("lam_cad", "lam_sdf_brick"),
    "multi": ("lam_hydro", "lam_hullwave", "lam_interfoam", "lam_seakeeping", "lam_les", "lam_sdf_brick", "lam_sdf_foil"),
}
SOLVER_TITLE = {
    "hydro": "`lam_hydro` — hydrostatics",
    "hullwave": "`lam_hullwave` — nonlinear potential flow, 6-DOF, lifting foils",
    "hw_ad": "`lam_hullwave` `@grad` — differentiable steady drag, 6-DOF seakeeping and foil design",
    "prop": "`lam_hullwave` propeller and self-propulsion",
    "strip": "`lam_seakeeping` strip theory",
    "vof": "`lam_vof` — interface advection",
    "les": "`lam_les` — single-phase LBM",
    "interfoam": "`lam_interfoam` — two-phase viscous",
    "seakeeping": "`lam_seakeeping` — two-phase 6-DOF",
    "geometry": "CAD and SDF geometry",
    "multi": "Multi-solver campaigns",
}


@dataclass(frozen=True)
class Check:
    """One measured-vs-reference number. `error` is signed; `target` bounds its magnitude."""

    id: str
    label: str
    measured: float | None
    reference: float | None = None
    units: str = ""
    error: float | None = None  # signed relative error, or signed absolute error when kind == "abs"
    kind: str = "rel"  # "rel" | "abs" | "bound" (measured compared directly with target)
    op: str = "<="
    target: float | None = None
    ref: str = REF_EFD
    vv: str = ""  # optional explicit override: code_verification | solution_verification | empirical_validation
    val_tier: str = ""  # optional Oberkampf & Trucano 4-tier validation tag: unit | benchmark | subsystem | system
    val_split: str = ""  # calibration_dev | blind_validation (for VV_VALIDATION checks)
    measurement_level: str = ""  # L1_global | L2_component | L3_surface_or_wave | L4_wall_shear | L5_flow_field
    variant: str = ""  # which pipeline produced it, e.g. "SST", "LES", "PLIC"
    target_source: str = ""
    solver: str = ""  # overrides the suite's solver group for multi-solver campaigns
    e4_gci: float | None = None  # deterministic Roache GCI bias bound (Oberkampf & Trucano §3.3.3 E4)
    e4_shift_spread: float | None = None  # deterministic grid-shift / phase-offset spread (E4)
    e1_uncert: float | None = None  # 95% experimental uncertainty E1 (rel fraction when kind=="rel", abs otherwise)
    uq_input_ci: float | None = None  # 95% half-width input-UQ LHS interval (rel fraction when kind=="rel", abs otherwise)

    @property
    def vv_category(self) -> str:
        return self.vv or vv_for_ref(self.ref)

    @property
    def status(self) -> str:
        if self.target is None:
            return "info"
        got = self.measured if self.kind == "bound" else self.error
        if got is None or not math.isfinite(got):
            return "miss"
        mag = got if self.kind == "bound" else abs(got)
        tie = math.isclose(mag, self.target, rel_tol=1e-9)
        ok = tie or (mag <= self.target if self.op == "<=" else mag >= self.target)
        return "met" if ok else "miss"

    def to_json(self) -> dict:
        d = {
            "id": self.id,
            "label": self.label,
            "status": self.status,
            "ref": self.ref,
            "vv": self.vv_category,
            "kind": self.kind,
        }
        for key in ("measured", "reference", "error", "target", "e4_gci", "e4_shift_spread", "e1_uncert", "uq_input_ci"):
            val = getattr(self, key)
            if val is not None:
                d[key] = _round(val)
        for key in ("units", "variant", "target_source", "solver", "val_tier", "val_split", "measurement_level"):
            if getattr(self, key):
                d[key] = getattr(self, key)
        if self.target is not None:
            d["op"] = self.op
        return d


def _round(x: float) -> float:
    """Six significant figures: enough to track a solver, coarse enough to keep diffs readable."""
    if x == 0 or not math.isfinite(x):
        return x
    return round(x, 5 - int(math.floor(math.log10(abs(x)))))


def _rel(measured: float, reference: float | None) -> float | None:
    """Signed relative error. Dividing by the signed reference makes +x% mean "x% too large in
    magnitude" for negative quantities too (a side force of -37 N against -66 N reads -44%)."""
    return (measured - reference) / reference if reference else None


def rel(cid, label, measured, reference, target=None, **kw) -> Check:
    """Relative error of `measured` against a nonzero `reference`."""
    return Check(cid, label, measured, reference, error=_rel(measured, reference), kind="rel", target=target, **kw)


def absolute(cid, label, measured, reference, target=None, **kw) -> Check:
    """Absolute error, for quantities where a ratio is meaningless (trim in degrees, a near-zero force)."""
    return Check(cid, label, measured, reference, error=measured - reference, kind="abs", target=target, **kw)


def bound(cid, label, value, op, target, **kw) -> Check:
    """A value compared directly with its target (an RMSE, a drift, a convergence order)."""
    return Check(cid, label, value, kind="bound", op=op, target=target, **kw)


def info(cid, label, measured, reference=None, **kw) -> Check:
    """Reported but not scored: there is no agreed target for this quantity yet."""
    return Check(cid, label, measured, reference, error=_rel(measured, reference), **kw)


@dataclass(frozen=True)
class Ctx:
    """What an extractor may read besides its own raw result."""

    gates: dict  # baselines.json `future_phase_gates`
    targets: dict  # baselines.json `scorecard_targets`
    baselines: dict  # the whole of baselines.json
    root: str = REPO

    def load(self, rel_path: str):
        with open(os.path.join(self.root, rel_path), encoding="utf-8") as f:
            return json.load(f)


@dataclass(frozen=True)
class Suite:
    id: str
    title: str
    solver: str
    script: str
    args: tuple[str, ...] = ()
    no_metal_args: tuple[str, ...] | None = None  # args to use where Metal is unavailable; None = cannot run there
    json_flag: str = ""  # the runner's "write results here" flag; scorecard supplies the path
    result_path: str = ""  # or: the fixed repo-relative path the runner writes
    bricks: tuple[str, ...] = ()  # baked SDF bricks the runner needs under validation/bricks/
    tier: str = "full"  # "fast" suites finish in a few minutes and run without Metal
    timeout_s: int = 3 * 3600
    extract: Callable[[dict, Ctx], Iterable[Check]] | None = None
    vv: str = VV_CODE  # primary V&V category of the suite: code_verification | solution_verification | empirical_validation
    val_tier: str = ""  # primary validation hierarchy tier for VV_VALIDATION suites: unit | benchmark | subsystem | system
    val_split: str = ""  # calibration_dev | blind_validation (required for VV_VALIDATION suites)
    measurement_level: str = ""  # default Oberkampf & Trucano measurement-specificity level for VV_VALIDATION suites
    applications: tuple[str, ...] = field(default=())  # application pyramid(s) from APP_PYRAMIDS
    role: str = ""  # test purpose: regression_stability | algorithm_verification | empirical_validation (default from vv)
    notes: str = ""
    extra_sources: tuple[str, ...] = field(default=())
    rust_suite: str = ""  # optional native Rust suite id executed via `lamx validate run <rust_suite>`

    @property
    def test_role(self) -> str:
        if self.role:
            return self.role
        return ROLE_VALIDATION if self.vv == VV_VALIDATION else ROLE_ALGORITHM

    @property
    def raw_path(self) -> str:
        """Repo-relative path of the structured result this suite is scored from ("" if none)."""
        if self.json_flag:
            return f"validation/results/scorecard/raw/{self.id}.json"
        return self.result_path

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*SOLVER_SOURCES[self.solver], *_SHARED, f"scripts/{self.script}", *self.extra_sources)))


# ---------------------------------------------------------------------------------------------
# Extractors
# ---------------------------------------------------------------------------------------------


def _legacy(
    group: str,
    ref_for: Callable[[str], str],
    prefix: str,
    vv_for: Callable[[str], str] | None = None,
) -> Callable[[dict, Ctx], Iterator[Check]]:
    """Wrap a `check_validation_targets.py` group, which already knows its own result layout."""

    def extract(_raw: dict, ctx: Ctx) -> Iterator[Check]:
        import check_validation_targets as cvt

        for label, got, op, target in getattr(cvt, group)(ctx.root, ctx.gates):
            ref = ref_for(label)
            vv = vv_for(label) if vv_for is not None else vv_for_ref(ref)
            yield bound(f"{prefix}.{_slug(label)}", label, got, op, target, ref=ref, vv=vv, target_source="future_phase_gates")

    return extract


def _vof_vv(label: str) -> str:
    return VV_SOLUTION if "convergence order" in label else VV_CODE


def _slug(text: str) -> str:
    out = "".join(c.lower() if c.isalnum() else "_" for c in text)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def _interfoam_ref(label: str) -> str:
    return REF_EFD if "MARIN" in label else REF_ANALYTIC


def _seakeeping_ref(label: str) -> str:
    return REF_CROSS if "strip theory" in label else REF_ANALYTIC


def rel_err(cid, label, err, target=None, **kw) -> Check:
    """A relative error the runner already computed, where the two operands are not both recorded."""
    return Check(cid, label, None, error=err, kind="rel", target=target, **kw)


# Closures the viscous runners report side by side (result-key tag, display name).
_CLOSURES = (("SA", "SA"), ("LES", "LES"), ("SST", "SST"), ("SST_PLIC", "SST + PLIC"))


RUN_FAILED = " — run failed"


def _per_closure(prefix: str, label: str, row: dict, value_key: str, reference: float, target: float, **kw) -> Iterator[Check]:
    """One check per closure present in `row` (`value_key` has a `{tag}` slot); a closure that diverged is a miss."""
    for tag, name in _CLOSURES:
        cid = f"{prefix}.{tag.lower()}"
        key = value_key.format(tag=tag)
        if key in row:
            yield rel(cid, label, row[key], reference, target, variant=name, **kw)
        elif f"error_{tag}" in row:
            yield Check(cid, f"{label}{RUN_FAILED}: {row[f'error_{tag}']}", None, reference, target=target, variant=name, **kw)


def _p(value: float, fmt: str = "g") -> str:
    """A number as it appears inside a dotted check id: 2.5 -> 2p5."""
    return format(value, fmt).replace(".", "p")


def _fn_tag(fn: float) -> str:
    return f"fn{fn:.3f}".replace(".", "")


_E1_CACHE: dict[tuple[str, str], dict] = {}


def validate_e1_block(data: dict, filename: str = "") -> list[str]:
    """Validate optional top-level `experimental_uncertainty` block in a literature JSON (pure stdlib)."""
    if "experimental_uncertainty" not in data:
        return []
    prefix = f"{filename}: " if filename else ""
    eu = data["experimental_uncertainty"]
    problems: list[str] = []
    if not isinstance(eu, dict):
        return [f"{prefix}experimental_uncertainty must be a JSON object"]
    if eu.get("schema") != 1 or isinstance(eu.get("schema"), bool):
        problems.append(f"{prefix}experimental_uncertainty.schema must be 1, got {eu.get('schema')!r}")
    conf = eu.get("confidence_level")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not (0.5 <= float(conf) < 1.0):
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
            if not all(
                not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0
                for v in (r_v, b_v, c_v)
            ):
                problems.append(f"{prefix}experimental_uncertainty.quantities.{qname} values must be finite >= 0")
                continue
            rss = math.hypot(float(r_v), float(b_v))
            if abs(float(c_v) - rss) > max(1e-6, 0.05 * max(rss, 1e-12)):
                problems.append(
                    f"{prefix}experimental_uncertainty.quantities.{qname} combined ({c_v}) "
                    f"inconsistent with hypot(random={r_v}, bias={b_v})={rss:.5g}"
                )
        n_rep = q.get("n_replicates")
        if n_rep is not None and (isinstance(n_rep, bool) or not isinstance(n_rep, int) or n_rep < 1):
            problems.append(f"{prefix}experimental_uncertainty.quantities.{qname}.n_replicates must be int >= 1 or null")
        if not isinstance(q.get("source_note"), str) or not q["source_note"].strip():
            problems.append(f"{prefix}experimental_uncertainty.quantities.{qname}.source_note must be a non-empty string")
    return problems


def _e1_val(ctx: Ctx, lit_file: str, quantity: str, mode: str = "rel", ref: float | None = None) -> float | None:
    """Read 95% combined experimental uncertainty E1 from `validation/literature/<lit_file>`.

    When `mode` (`"rel"` or `"abs"`) differs from what the dataset stores, converts via `abs(ref)`
    when `ref` is supplied (`combined_abs / abs(ref)` or `combined_rel * abs(ref)`).
    """
    key = (ctx.root, lit_file)
    eu = _E1_CACHE.get(key)
    if eu is None:
        path = os.path.join(ctx.root, "validation", "literature", lit_file)
        if not os.path.isfile(path):
            _E1_CACHE[key] = {}
            return None
        with open(path, encoding="utf-8") as f:
            eu = json.load(f).get("experimental_uncertainty") or {}
        _E1_CACHE[key] = eu
    q = (eu.get("quantities") or {}).get(quantity)
    if not isinstance(q, dict):
        return None
    primary = "combined_rel" if mode == "rel" else "combined_abs"
    val = q.get(primary)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if ref is not None and math.isfinite(float(ref)):
        if mode == "rel" and abs(float(ref)) > 1e-30:
            alt = q.get("combined_abs")
            if isinstance(alt, (int, float)) and not isinstance(alt, bool):
                return float(alt) / abs(float(ref))
        elif mode == "abs":
            alt = q.get("combined_rel")
            if isinstance(alt, (int, float)) and not isinstance(alt, bool):
                return float(alt) * abs(float(ref))
    return None


def lit_potential(raw: dict, ctx: Ctx) -> Iterator[Check]:
    t = ctx.targets
    suites = raw["suites"]
    res_t = dict(target=t["resistance_rel"], target_source="scorecard_targets.resistance_rel")

    hy = suites.get("hydro")
    if hy:
        vol_t = dict(target=t["hydrostatics_rel"], units="m³", solver="hydro", val_split=SPLIT_BLIND, target_source="scorecard_targets.hydrostatics_rel")
        yield rel("hydro.series60.vol", "Series 60 C_B = 0.60 displaced volume", hy["series60_cb060"]["vol_m3"], hy["series60_cb060"]["ref_vol_m3"], **vol_t)
        yield rel("hydro.s175.vol", "ITTC S-175 displaced volume (reference: Capytaine mesh)", hy["s175"]["vol_m3"], hy["s175"]["ref_vol_m3"], ref=REF_CROSS, target=t["hydrostatics_rel"], units="m³", solver="hydro", target_source="scorecard_targets.hydrostatics_rel")
        yield rel("hydro.fridsma_a.vol", "Fridsma model A displaced volume at C_Δ = 0.608", hy["fridsma_a"]["vol_m3"], hy["fridsma_a"]["ref_vol_m3"], **vol_t)
        for bname, row in hy["dsyhs"].items():
            sid = bname.rsplit("sysser", 1)[-1].lstrip("_") or bname
            yield rel(f"hydro.dsyhs{sid}.vol", f"DSYHS Sysser {sid} canoe-body volume", row["vol0_m3"], row["ref_vol0_m3"], **vol_t)
            yield absolute(f"hydro.dsyhs{sid}.lcb", f"DSYHS Sysser {sid} upright LCB", row["lcb0_dsyhs_m"], row["ref_lcb0_m"], units="m", solver="hydro", val_split=SPLIT_BLIND)
            for h in row["heeled"]:
                if not h["heel_deg"]:
                    continue  # same as the upright row above
                yield absolute(f"hydro.dsyhs{sid}.lcb_heel{h['heel_deg']:g}", f"DSYHS Sysser {sid} LCB at {h['heel_deg']:g}° heel, free to trim and sink",
                               h["lcb_dsyhs_m"], h["lcb_ref_m"], units="m", solver="hydro", val_split=SPLIT_BLIND)

    hw = suites.get("hullwave")
    if hw:
        for row in hw["wigley_kajitani_profiles"]:
            fn = row["Fn"]
            yield bound(
                f"hullwave.wigley.profile_r.{_fn_tag(fn)}",
                f"Wigley hull-side wave profile correlation r vs Kajitani (1983) at Fn = {fn:g}",
                row["wave_profile_r"],
                ">=",
                t["wave_profile_corr_min"],
                solver="hullwave",
                val_split=SPLIT_CALIBRATION,
                measurement_level=MEAS_L3_SURFACE_WAVE,
                target_source="scorecard_targets.wave_profile_corr_min",
            )
        for row in hw["series60_cb060"]:
            fn = row["Fn"]
            tag = _fn_tag(fn)
            yield rel(f"hullwave.series60.ct.{tag}", f"Series 60 C_B = 0.60 C_T ×10³ at Fn = {fn:g} (surface-pressure C_W + ITTC-57 C_F, free sink and trim)",
                      row["Ct_surf_e3"], row["Ct_efd_e3"], solver="hullwave", val_split=SPLIT_BLIND, **res_t)
            yield absolute(f"hullwave.series60.sink.{tag}", f"Series 60 C_B = 0.60 sinkage h/L ×10³ at Fn = {fn:g}", row["sink_hL_e3"], row["sink_efd_e3"], solver="hullwave", val_split=SPLIT_BLIND)
            yield absolute(f"hullwave.series60.trim.{tag}", f"Series 60 C_B = 0.60 trim at Fn = {fn:g}", row["trim_deg"], row["trim_efd_deg"], units="deg", solver="hullwave", val_split=SPLIT_BLIND)
        for bname, rows in hw["dsyhs"].items():
            sid = bname.rsplit("sysser", 1)[-1].lstrip("_") or bname
            for row in rows:
                fn = row["Fn"]
                yield info(f"hullwave.dsyhs{sid}.rw.{_fn_tag(fn)}", f"DSYHS Sysser {sid} wave R_W/W ×10³ vs measured residuary R_R/W ×10³ at Fn = {fn:g}",
                           row["Rw_sw_W_e3"], row["Rr_W_efd_e3"], solver="hullwave", val_split=SPLIT_BLIND)
        jbc = hw["jbc_case_1_3a_wave_profile"]
        yield bound(
            "hullwave.jbc.profile_r",
            "JBC Case 1.3a hull-side wave profile correlation r, Fn = 0.142",
            jbc["r"],
            ">=",
            t["wave_profile_corr_min"],
            solver="hullwave",
            val_split=SPLIT_BLIND,
            measurement_level=MEAS_L3_SURFACE_WAVE,
            target_source="scorecard_targets.wave_profile_corr_min",
        )
        for row in hw["athena_5365_2007"]:
            fn = row["Fn"]
            tag = _fn_tag(fn)
            if row.get("Rt_rel_err") is not None:
                yield rel(f"hullwave.athena.rt.{tag}", f"R/V Athena 5365 total resistance at Fn = {fn:g} (wet-to-dry transom + ITTC-78 1+k, free sink and trim)", row["Rt_pred_N"], row["Rt_efd_N"],
                          units="N", solver="hullwave", e1_uncert=_e1_val(ctx, "athena_5365_compendium_2007.json", "RT"), **res_t)
            if row.get("trim_efd_deg") is not None:
                yield absolute(f"hullwave.athena.trim.{tag}", f"R/V Athena 5365 trim at Fn = {fn:g}", row["trim_pred_deg"], row["trim_efd_deg"], units="deg", solver="hullwave",
                               e1_uncert=_e1_val(ctx, "athena_5365_compendium_2007.json", "trim_deg", mode="abs"))
        for row in hw.get("dtmb5415", []):
            fn = row["Fn"]
            tag = _fn_tag(fn)
            yield rel(f"hullwave.dtmb5415.ct.{tag}", f"DTMB 5415 C_T ×10³ at Fn = {fn:g} (raked transom + ITTC-78 1+k, free sink and trim)",
                      row["Ct_pred_e3"], row["Ct_efd_e3"], solver="hullwave", **res_t)
        for row in hw.get("npl4b_catamaran", []):
            cfg = row["config"].replace(".", "p")
            s_lbl = f"s/L = {row['s_over_L']:g}"
            fn = row["Fn"]
            tag = _fn_tag(fn)
            regime = "wet" if row["dry_frac"] < 0.15 else ("dry" if row["dry_frac"] > 0.85 else "transitional")
            yield rel(f"hullwave.npl4b_cat.{cfg}.ct.{tag}",
                      f"Southampton NPL 4b catamaran ({s_lbl}) C_T ×10³ at Fn = {fn:g} ({regime} transom + Insel–Molland 1+βk, free sink and trim)",
                      row["Ct_pred_e3"], row["Ct_efd_e3"], solver="hullwave", e1_uncert=_e1_val(ctx, "southampton_npl_r71.json", "CT"), **res_t)
            yield absolute(f"hullwave.npl4b_cat.{cfg}.sink.{tag}",
                           f"Southampton NPL 4b catamaran ({s_lbl}) sinkage / T (%) at Fn = {fn:g}",
                           row["sink_pct_T_pred"], row["sink_pct_T_efd"], units="% T", solver="hullwave",
                           e1_uncert=_e1_val(ctx, "southampton_npl_r71.json", "sinkage_pct_T", mode="abs", ref=row["sink_pct_T_efd"]))
            yield absolute(f"hullwave.npl4b_cat.{cfg}.trim.{tag}",
                           f"Southampton NPL 4b catamaran ({s_lbl}) trim at Fn = {fn:g}",
                           row["trim_pred_deg"], row["trim_efd_deg"], units="deg", solver="hullwave",
                           e1_uncert=_e1_val(ctx, "southampton_npl_r71.json", "trim_deg", mode="abs"))


def hullwave_surface(raw: dict, ctx: Ctx) -> Iterator[Check]:
    t = ctx.targets
    res_t = dict(target=t["resistance_rel"], solver="hullwave", target_source="scorecard_targets.resistance_rel")
    hyd = raw.get("test_6_1_hydrostatics")
    if hyd:
        vol_t = dict(target=t["hydrostatics_rel"], units="m³", ref=REF_ANALYTIC, solver="hullwave", target_source="scorecard_targets.hydrostatics_rel")
        yield rel("hyd.sphere.vol", "Clipped-surface submerged sphere volume", hyd["sphere_vol_m3"], hyd["sphere_vol_exact_m3"], **vol_t)
        yield rel("hyd.half_sphere.vol", "Clipped-surface half-submerged sphere volume", hyd["half_sphere_vol_m3"], hyd["half_sphere_vol_exact_m3"], **vol_t)
        yield rel("hyd.wigley.vol", "Clipped-surface Wigley hull displaced volume", hyd["wigley_vol_m3"], hyd["wigley_vol_exact_m3"], **vol_t)
    sph = raw.get("test_6_3_sphere_added_mass")
    if sph:
        yield rel("sphere.a33", "Submerged sphere heave added mass A_33 vs infinite-fluid exact", sph["A33_surface_kg"], sph["A33_exact_kg"], 0.05,
                  units="kg", ref=REF_ANALYTIC, solver="hullwave", target_source="validate_hullwave_surface.py test_6_3")
    wig = raw.get("test_6_4_wigley_kajitani")
    if wig:
        e1_cw = _e1_val(ctx, "wigley_kajitani_extended.json", "Cw")
        for row in wig.get("captive", []):
            fn = row["Fn"]
            yield rel(f"wigley.captive.cw.{_fn_tag(fn)}", f"Kajitani (1983) Wigley captive wave drag C_W ×10³ at Fn = {fn:g}",
                      row["Cw_surf_e3"], row["Cw_efd_e3"], e1_uncert=e1_cw, **res_t)
    raos = raw.get("test_6_5_wigley_iv_raos")
    if raos:
        rao_t = dict(target=t["motion_rao_rel"], ref=REF_CROSS, solver="hullwave", target_source="scorecard_targets.motion_rao_rel")
        for row in raos.get("cases", []):
            lam = row["lam_over_L"]
            tag = f"l{_p(lam, '.2f')}"
            yield rel(f"wigley_iv.{tag}.heave", f"Wigley IV heave RAO vs reference HullWave, Fn = 0.20, λ/L = {lam:g}",
                      row["heave_rao_surface"], row["heave_rao_hw_ref"], **rao_t)
            yield rel(f"wigley_iv.{tag}.pitch", f"Wigley IV pitch RAO vs reference HullWave, Fn = 0.20, λ/L = {lam:g}",
                      row["pitch_rao_surface"], row["pitch_rao_hw_ref"], **rao_t)
    npl = raw.get("test_6_7_npl4b")
    if npl:
        e1_npl_ct = _e1_val(ctx, "southampton_npl_r71.json", "CT")
        e1_npl_trim = _e1_val(ctx, "southampton_npl_r71.json", "trim_deg", mode="abs")
        for row in npl.get("free_2dof", []):
            fn = row["Fn"]
            tag = _fn_tag(fn)
            regime = "wet" if row["dry_frac"] < 0.15 else ("dry" if row["dry_frac"] > 0.85 else "transitional")
            yield rel(f"npl4b.ct.{tag}", f"Southampton NPL 4b C_T ×10³ at Fn = {fn:g} ({regime} transom + ITTC-78 1+k, free sink and trim)",
                      row["Ct_pred_e3"], row["Ct_efd_e3"], e1_uncert=e1_npl_ct, **res_t)
            if row.get("trim_efd_deg") is not None:
                yield absolute(f"npl4b.trim.{tag}", f"Southampton NPL 4b trim at Fn = {fn:g}", row["trim_pred_deg"], row["trim_efd_deg"], units="deg", solver="hullwave",
                               e1_uncert=e1_npl_trim)


def strip(raw: dict, ctx: Ctx) -> Iterator[Check]:
    s1 = ctx.gates["S1_seakeeping"]
    rao_t = dict(target=s1["wigley_journee_rao_rel"], solver="strip", target_source="future_phase_gates.S1_seakeeping.wigley_journee_rao_rel")
    e1_jh = _e1_val(ctx, "journee_1992_wigley.json", "heave_rao")
    e1_jp = _e1_val(ctx, "journee_1992_wigley.json", "pitch_rao")
    e1_ja = _e1_val(ctx, "journee_1992_wigley.json", "added_resistance_sigma_aw")
    for row in raw["journee_wigley_iv_fn020"]["points"]:
        lam = row["lamL"]
        tag = f"l{lam:.2f}".replace(".", "p")
        yield rel(f"wigley.{tag}.heave", f"Wigley IV heave RAO, Fn = 0.20, λ/L = {lam:g}", row["heave_stf"], row["heave_efd"], e1_uncert=e1_jh, **rao_t)
        yield rel(f"wigley.{tag}.pitch", f"Wigley IV pitch RAO, Fn = 0.20, λ/L = {lam:g}", row["pitch_stf"], row["pitch_efd"], e1_uncert=e1_jp, **rao_t)
        if row.get("sigma_aw_efd"):
            yield rel(f"wigley.{tag}.sigma_aw", f"Wigley IV added resistance coefficient σ_aw, Fn = 0.20, λ/L = {lam:g}", row["sigma_aw_stf"], row["sigma_aw_efd"],
                      s1["wigley_journee_added_res_rel"], solver="strip", e1_uncert=e1_ja, target_source="future_phase_gates.S1_seakeeping.wigley_journee_added_res_rel")
    for row in raw["s175_fn0275"]["points"]:
        lam = row["lamL"]
        tag = f"l{lam:.2f}".replace(".", "p")
        yield rel(f"s175.{tag}.heave", f"ITTC S-175 heave RAO, Fn = 0.275, λ/L = {lam:g}", row["heave_stf"], row["heave_efd"], **rao_t)
        yield rel(f"s175.{tag}.pitch", f"ITTC S-175 pitch RAO, Fn = 0.275, λ/L = {lam:g}", row["pitch_stf"], row["pitch_efd"], **rao_t)
    lim = raw["physics_limit_checks"]
    lin = dict(target=s1["small_amplitude_linear_limit_rel"], ref=REF_ANALYTIC, solver="strip", target_source="future_phase_gates.S1_seakeeping.small_amplitude_linear_limit_rel")
    yield rel("limit.beam_heave", "Long beam-sea limit: heave RAO → 1", lim["beam_long_heave_rao"], 1.0, **lin)
    yield rel("limit.beam_sway", "Long beam-sea limit: sway / orbital amplitude → 1", lim["beam_long_sway_over_orbital"], 1.0, **lin)
    yield rel("limit.beam_roll", "Long beam-sea limit: roll / wave slope → 1", lim["beam_long_roll_rao_nonzero_zG"], 1.0, **lin)


def self_propulsion(raw: dict, ctx: Ctx) -> Iterator[Check]:
    jbc = raw["jbc_case_1_5a"]
    force_t = dict(target=ctx.targets["force_rel"], solver="prop", target_source="scorecard_targets.force_rel")
    yield rel("jbc15a.n", "JBC Case 1.5a self-propulsion point: shaft speed", jbc["n_rps"], jbc["efd_n_rps"], units="rps",
              e1_uncert=_e1_val(ctx, "t2015_jbc_wave_wake.json", "self_prop_n_rps"), **force_t)
    yield rel("jbc15a.kt", "JBC Case 1.5a self-propulsion point: K_T", jbc["KT"], jbc["efd_KT"],
              e1_uncert=_e1_val(ctx, "t2015_jbc_wave_wake.json", "self_prop_KT"), **force_t)
    disk = raw["actuator_disk_conservation"]
    yield bound("disk.thrust", "Actuator-disk body force integrates to the commanded thrust (relative error)", disk["thrust_rel_err"], "<=", 1e-6, ref=REF_ANALYTIC, solver="prop")
    yield bound("disk.torque", "Actuator-disk body force integrates to the commanded torque (relative error)", disk["torque_rel_err"], "<=", 1e-6, ref=REF_ANALYTIC, solver="prop")


def hullwave_cad_seakeeping(raw: dict, ctx: Ctx) -> Iterator[Check]:
    t = ctx.targets
    roll = raw.get("test_c2_dtmb5415_roll_decay")
    if roll:
        yield rel("dtmb5415.roll_period", "DTMB 5415 free roll period, Fn = 0.138", roll["T_phi_sim_s"], roll["T_phi_efd_s"], t["period_rel"], units="s", solver="hullwave",
                  val_split=SPLIT_CALIBRATION, e1_uncert=_e1_val(ctx, "dtmb5415_roll_decay_pmm.json", "roll_period_s", ref=roll["T_phi_efd_s"]), target_source="scorecard_targets.period_rel")
    kcs = raw.get("test_c1_kcs_case_2_10")
    if kcs:
        rao_t = dict(target=t["motion_rao_rel"], solver="hullwave", target_source="scorecard_targets.motion_rao_rel")
        e1_kh = _e1_val(ctx, "t2015_kcs_seakeeping.json", "heave_rao")
        e1_kp = _e1_val(ctx, "t2015_kcs_seakeeping.json", "pitch_rao")
        e1_kd = _e1_val(ctx, "t2015_kcs_seakeeping.json", "added_resistance_dCT")
        for row in kcs["cases"]:
            case, lam = row["case"], row["lambda_over_Lpp"]
            yield rel(f"kcs210.{case.lower()}.heave", f"KCS Case 2.10 {case} heave RAO, λ/L = {lam:g}", row["rao_heave"], row["efd_heave"], e1_uncert=e1_kh, **rao_t)
            yield rel(f"kcs210.{case.lower()}.pitch", f"KCS Case 2.10 {case} pitch RAO, λ/L = {lam:g}", row["rao_pitch"], row["efd_pitch"], e1_uncert=e1_kp, **rao_t)
            yield rel(f"kcs210.{case.lower()}.dct", f"KCS Case 2.10 {case} added resistance ΔC_T ×10³", row["dCT_e3"], row["efd_dCT_e3"], t["added_resistance_rel"],
                      solver="hullwave", e1_uncert=e1_kd, target_source="scorecard_targets.added_resistance_rel")


_MODE_NAME = {"sa": "SA", "les": "LES", "sst": "SST"}


def u1_foil(raw: dict, ctx: Ctx) -> Iterator[Check]:
    g = ctx.gates["U1_urans_foil"]
    src = "future_phase_gates.U1_urans_foil."
    for key, name in (("naca0012", "NACA 0012"), ("naca2412", "NACA 2412")):
        e1_cl = _e1_val(ctx, "naca0012_ladson_tmr.json", "CL") if key == "naca0012" else None
        e1_cd = _e1_val(ctx, "naca0012_ladson_tmr.json", "CD") if key == "naca0012" else None
        for grid, sec in sorted((raw.get(key) or {}).items()):
            if not isinstance(sec, dict) or "modes" not in sec:
                continue
            cells = f"{sec.get('c_cells', grid.lstrip('c'))} cells per chord"
            for mode, rows in sec["modes"].items():
                variant = _MODE_NAME.get(mode, mode)
                for row in rows:
                    a = row["alpha_deg"]
                    tag = f"{key}.{grid}.a{a:g}.{mode}"
                    if abs(row["CL_efd"]) > 0.05:
                        yield rel(f"{tag}.cl", f"{name} section C_L at α = {a:g}°, {cells}", row["CL"], row["CL_efd"], g["naca_cl_rel"], variant=variant,
                                  solver="interfoam", val_tier=VAL_TIER_UNIT, e1_uncert=e1_cl, target_source=src + "naca_cl_rel")
                    else:  # near-zero reference lift (e.g. symmetric section at 0° or cambered section near zero-lift angle): report absolute error
                        yield absolute(f"{tag}.cl", f"{name} section C_L at α = {a:g}°, {cells}", row["CL"], row["CL_efd"], variant=variant, solver="interfoam",
                                       val_tier=VAL_TIER_UNIT)
                    yield rel(f"{tag}.cd", f"{name} section C_D at α = {a:g}°, {cells}", row["CD"], row["CD_efd"], g["naca_cd_rel"], variant=variant,
                              solver="interfoam", val_tier=VAL_TIER_UNIT, e1_uncert=e1_cd, target_source=src + "naca_cd_rel")
                    if "CD_p" in row and "CD_v" in row:
                        yield info(f"{tag}.cd_p", f"{name} section pressure drag C_D,p at α = {a:g}°, {cells}", row["CD_p"],
                                   variant=variant, solver="interfoam", val_tier=VAL_TIER_UNIT, measurement_level=MEAS_L2_COMPONENT)
                        yield info(f"{tag}.cd_v", f"{name} section viscous friction drag C_D,v at α = {a:g}°, {cells}", row["CD_v"],
                                   variant=variant, solver="interfoam", val_tier=VAL_TIER_UNIT, measurement_level=MEAS_L2_COMPONENT)
    for w in (raw.get("helmbold") or {}).get("wings", []):
        ar = w["AR"]
        yield rel(f"helmbold.ar{ar:g}.cl", f"Rectangular NACA 0012 wing, AR = {ar:g}: C_L at α = 5° vs Helmbold", w["CL_a5"], w["CL_helmbold"], g["helmbold_wing_cl_rel"],
                  ref=REF_ANALYTIC, solver="interfoam", target_source=src + "helmbold_wing_cl_rel")
    for grid, sec in sorted((raw.get("amc0009") or {}).items()):
        for row in sec.get("points", []):
            a = row["alpha_deg"]
            tag = f"amc0009.{grid}.a{a:g}"
            head = f"AMC tapered NACA 0009 hydrofoil (Zarruk et al. 2014), α = {a:g}°, {sec['c_mean_cells']:g} cells per mean chord:"
            yield rel(f"{tag}.cl", f"{head} C_L", row["CL"], row["CL_efd"], g["amc_naca0009_cl_rel"], solver="interfoam", val_tier=VAL_TIER_BENCHMARK,
                      e1_uncert=_e1_val(ctx, "zarruk_2014_amc_naca0009.json", "CL", ref=row["CL_efd"]), target_source=src + "amc_naca0009_cl_rel")
            yield rel(f"{tag}.cm", f"{head} C_M", row["CM"], row["CM_efd"], g["amc_naca0009_cm_rel"], solver="interfoam", val_tier=VAL_TIER_BENCHMARK,
                      e1_uncert=_e1_val(ctx, "zarruk_2014_amc_naca0009.json", "CM", ref=row["CM_efd"]), target_source=src + "amc_naca0009_cm_rel")
            yield rel(f"{tag}.cd", f"{head} C_D with the mounting disk", row["CD_plus_disk"], row["CD_efd"], ctx.targets["resistance_rel"], solver="interfoam",
                      val_tier=VAL_TIER_BENCHMARK, e1_uncert=_e1_val(ctx, "zarruk_2014_amc_naca0009.json", "CD", ref=row["CD_efd"]), target_source="scorecard_targets.resistance_rel")
            if "CD_p" in row and "CD_v" in row:
                yield info(f"{tag}.cd_p", f"{head} pressure drag C_D,p (bare foil)", row["CD_p"],
                           solver="interfoam", val_tier=VAL_TIER_BENCHMARK, measurement_level=MEAS_L2_COMPONENT)
                yield info(f"{tag}.cd_v", f"{head} viscous friction drag C_D,v (bare foil)", row["CD_v"],
                           solver="interfoam", val_tier=VAL_TIER_BENCHMARK, measurement_level=MEAS_L2_COMPONENT)
    for row in ((raw.get("freesurface") or {}).get("depths") or [])[1:]:  # the first depth (h/c = 2.5) is the deep reference the ratio is formed against
        h = row["h_over_c"]
        yield rel(f"ppw.h{_p(h)}", f"Submerged foil lift ratio C_L/C_L,deep at h/c = {h:g} vs Parkin, Perry and Wu / Wadlin", row["CL_ratio"],
                  row["biplane_ratio"], g["parkin_perry_wu_lift_ratio_rel"], ref=REF_ANALYTIC, solver="interfoam",
                  target_source=src + "parkin_perry_wu_lift_ratio_rel")


def kw_sst(raw: dict, ctx: Ctx) -> Iterator[Check]:
    t = ctx.targets
    res = raw["results"]
    waves = res.get("waves60s")
    if waves:
        tol = ctx.gates["S1_seakeeping"]["irregular_hs_rel"]
        for mode in ("sa", "sst"):
            if mode in waves:
                yield rel(f"waves60s.hs_retention.{mode}", "Irregular head sea, 60 s: significant wave height kept at midship", waves[mode]["Hs_retention"], 1.0, tol,
                          ref=REF_ANALYTIC, variant=_MODE_NAME[mode], solver="seakeeping", target_source="future_phase_gates.S1_seakeeping.irregular_hs_rel")
    hb = res.get("hb5")
    if hb:
        for mode, m in hb["models"].items():
            yield rel(f"hb5.fx.{mode}", "Hummingbird catamaran drag at 6 m/s vs OpenFOAM v2512 (HB-5)", m["Fx_boat_1025_N"], hb["openfoam_w6_m2_N"], t["resistance_rel"],
                      units="N", ref=REF_CROSS, variant=_MODE_NAME.get(mode, mode), solver="interfoam", target_source="scorecard_targets.resistance_rel")
    dt = res.get("dtmb5415")
    if dt:
        efd = dt["efd_insean_Fn0280_beta10"]
        force_t = dict(target=t["force_rel"], solver="seakeeping", e1_uncert=_e1_val(ctx, "dtmb5415_roll_decay_pmm.json", "static_drift_force"), target_source="scorecard_targets.force_rel")
        for mode, m in dt["models"].items():
            variant = _MODE_NAME.get(mode, mode)
            head = "DTMB 5415 static drift β = 10°, Fn = 0.28 (INSEAN):"
            yield rel(f"dtmb5415.fx.{mode}", f"{head} surge force", m["FX_body_N"], efd["FX_N"], units="N", variant=variant, **force_t)
            yield rel(f"dtmb5415.fy.{mode}", f"{head} side force", m["FY_body_N"], efd["FY_N"], units="N", variant=variant, **force_t)
            yield rel(f"dtmb5415.mz.{mode}", f"{head} yaw moment", m["MZ_Nm"], efd["MZ_Nm"], units="N·m", variant=variant, **force_t)


def hummingbird(raw: dict, ctx: Ctx) -> Iterator[Check]:
    t = ctx.targets
    suites = raw["suites"]
    of = ctx.load("validation/literature/hummingbird_openfoam.json")
    cross = dict(ref=REF_CROSS)

    hy = suites.get("hydro")
    if hy:
        yield bound("hb1.vol", "HB-1 demihull displaced volume, relative error vs OpenFOAM mesh", hy["err_vol_rel"], "<=", t["hydrostatics_rel"], solver="hydro",
                    target_source="scorecard_targets.hydrostatics_rel", **cross)
        yield bound("hb1.lcb", "HB-1 LCB, relative error vs OpenFOAM mesh", hy["err_lcb_rel"], "<=", t["hydrostatics_rel"], solver="hydro",
                    target_source="scorecard_targets.hydrostatics_rel", **cross)
    hw = suites.get("hullwave")
    if hw:
        yield rel("hb3b.vol", "HB-3b clipped-surface catamaran displaced volume vs OpenFOAM mesh", hw["V_cat_m3"], hw["of_V_cat_m3"], t["hydrostatics_rel"],
                  units="m³", solver="hullwave", target_source="scorecard_targets.hydrostatics_rel", **cross)
        fx = hw["w6_m2_fixed"]
        yield info("hb3b.w6_m2.rt", "HB-3b catamaran drag at 6 m/s, fixed attitude (unsettled dynamic squat)", fx["Rt_N"], fx["of_Fx_total_N"], units="N", solver="hullwave", **cross)
        for cname, c in hw.get("free_2dof", {}).items():
            slug = cname.lower()
            yield rel(f"hb3b.{slug}.rt", f"HB-3b catamaran drag at 6 m/s, free 2-DOF `{cname}`", c["Rt_hull_N"], c["of_Fx_total_N"], t["resistance_rel"],
                      units="N", solver="hullwave", target_source="scorecard_targets.resistance_rel", **cross)
            yield absolute(f"hb3b.{slug}.pitch", f"HB-3b catamaran free-running trim at 6 m/s, `{cname}`", c["pitch_deg"], c["of_pitch_deg"],
                           units="deg", solver="hullwave", **cross)
    vi = suites.get("interfoam")
    if vi:
        yield rel("hb5.rest_buoyancy", "HB-5 demihull rest buoyancy on the 8 cm grid", vi["rest_buoy_demi_N"], vi["rest_buoy_exact_1000_N"], t["rest_buoyancy_rel"], units="N",
                  ref=REF_ANALYTIC, solver="interfoam", target_source="scorecard_targets.rest_buoyancy_rel")
        of_fx = of["calm_water_openfoam"]["bare_hull_fixed"][0]["Fx_total_N"]
        for name, m in vi["models"].items():
            variant = name.split()[-1]
            yield rel(f"hb5.fx.{variant.lower()}", "HB-5 catamaran drag at 6 m/s, fixed attitude", m["Fx_boat_1025_N"], of_fx, t["resistance_rel"], units="N",
                      variant=variant, solver="interfoam", target_source="scorecard_targets.resistance_rel", **cross)
    sk = suites.get("seakeeping")
    if sk:
        of_free = next(c for c in of["calm_water_openfoam"]["bare_hull_free_2dof"] if c["case"] == "w6_free")
        of_bare = of["head_waves_openfoam"]["bare_hull_2dof"]
        rao_t = dict(target=t["motion_rao_rel"], solver="seakeeping", target_source="scorecard_targets.motion_rao_rel", **cross)
        yield absolute("hb7.calm_pitch", "HB-7 calm free-running trim at 6 m/s", sk["calm_2dof"]["w6_free_pitch_deg"], of_free["pitch_deg"], units="deg", solver="seakeeping", **cross)
        bare = sk["bare_hull_waves"]
        yield rel("hb7.heave_rao", "HB-7 bare hull in head waves (H = 0.36 m, T = 2.4 s): heave RAO", bare["heave_rao"], of_bare["heave_rao"], **rao_t)
        yield rel("hb7.pitch_rao", "HB-7 bare hull in head waves (H = 0.36 m, T = 2.4 s): pitch RAO", bare["pitch_rao_slope"], of_bare["pitch_rao_slope"], **rao_t)
        yield rel("hb7.added_res", "HB-7 bare hull in head waves: added resistance", bare["added_res_N"], of_bare["added_resistance_hull_N"], t["added_resistance_rel"],
                  units="N", solver="seakeeping", target_source="scorecard_targets.added_resistance_rel", **cross)
    pa = suites.get("parametric")
    if pa:
        yield info("hb8.trim_slope", "HB-8 calm trim sensitivity to foil LCG, ×1.25 foil", pa["x125_trim_slope_deg_per_m"], pa["of_x125_trim_slope_deg_per_m"], units="deg/m",
                   solver="seakeeping", **cross)
        for key, row in pa["wave_parametric"].items():
            yield rel(f"hb8.{key}.pitch", f"HB-8 foil-stabilized head waves `{key}`: pitch peak to peak", row["pitch_p2p_deg"], row["of_pitch_p2p_deg"], t["motion_rao_rel"],
                      units="deg", solver="seakeeping", target_source="scorecard_targets.motion_rao_rel", **cross)
            yield rel(f"hb8.{key}.heave", f"HB-8 foil-stabilized head waves `{key}`: heave peak to peak", row["heave_p2p_mm"], row["of_heave_p2p_mm"], t["motion_rao_rel"],
                      units="mm", solver="seakeeping", target_source="scorecard_targets.motion_rao_rel", **cross)
    fp = suites.get("foil_polar")
    if fp:
        for key, variant in (("interfoam_sdf_les", "LES"), ("interfoam_sdf_sa", "SA")):
            if key in fp:
                yield rel(f"hb9.lift_slope.{variant.lower()}", f"HB-9 isolated T-foil lift slope, {fp['foil_res']} grid", fp[key]["lift_slope_N_per_deg"], fp["of_lift_slope_N_per_deg"],
                          t["lift_rel"], units="N/deg", variant=variant, solver="interfoam", target_source="scorecard_targets.lift_rel", **cross)


def cavitation(raw: dict, ctx: Ctx) -> Iterator[Check]:
    """No tank data is wired to this runner yet. The one quantitative law it can be held to is exact:
    inside a developed sheet cavity the pressure sits at vapour pressure, so -C_p equals sigma. The
    tolerance is the runner's own (3%, or 10% for a cavity shorter than 0.15 chord)."""
    for key, variant in (("naca0015_les_sweep", "LES"), ("naca0015_sst_check", "SST")):
        sec = raw.get(key)
        if not sec:
            continue
        base = sec["baseline_noncav"]
        yield info(f"naca0015.wet_cl.{variant.lower()}", f"NACA 0015 at α = {sec['alpha_deg']:g}°, non-cavitating C_L, {sec['c_cells']} cells per chord", base["CL"],
                   ref=REF_ANALYTIC, variant=variant, solver="interfoam")
        for row in sec["sweep"]:
            sigma = row["sigma"]
            tag = f"naca0015.s{_p(sigma, '.1f')}.{variant.lower()}"
            if row["Cp_cav_mean"] is None:
                continue  # fully wetted at this cavitation number
            yield rel(f"{tag}.cp", f"NACA 0015 sheet cavity at σ = {sigma:g}: cavity pressure −C_p vs σ", -row["Cp_cav_mean"], sigma,
                      0.03 if row["Lc_over_c_10_mean"] >= 0.15 else 0.10, variant=variant, ref=REF_ANALYTIC, solver="interfoam",
                      target_source="validate_cavitation.py sweep_pressure_pinning")
            yield info(f"{tag}.lc", f"NACA 0015 sheet cavity at σ = {sigma:g}: cavity length / chord", row["Lc_over_c_10_mean"], ref=REF_ANALYTIC, variant=variant, solver="interfoam")


def hullwave_foiling_efd(raw: dict, ctx: Ctx) -> Iterator[Check]:
    t = ctx.targets
    for row in (raw.get("wadlin_1955") or {}).get("depths", []):
        h = row["h_over_c"]
        # the sigma-split ratio is calibrated to the same table, so only the image-method ratio is a prediction;
        # the reference is the closed-form biplane formula (1 + 16*(h/c)^2)/(2 + 16*(h/c)^2), so tag REF_ANALYTIC
        yield rel(f"wadlin1955.h{_p(h, '.2f')}", f"Wadlin (1955) submerged foil lift ratio C_L/C_L,∞ at h/c = {h:g} (image method)", row["CL_over_CL_inf_image"],
                  row["wadlin_1955_ref_ratio"], t["lift_rel"], ref=REF_ANALYTIC, solver="hullwave", target_source="scorecard_targets.lift_rel")
    cat = raw.get("catamaran_hull_vane_2026") or {}
    for row in cat.get("speed_sweep", []):
        fn = row["Fn"]
        tag, at = f"hullvane.{_fn_tag(fn)}", f"Catamaran with Hull Vane, Fn = {fn:.3f}"
        yield rel(f"{tag}.hv0.rt", f"{at}: bare hull (HV0) total resistance", row["HV0_Rt_pred_N"], row["HV0_Rt_efd_N"], t["resistance_rel"], units="N", solver="hullwave",
                  val_tier=VAL_TIER_BENCHMARK, measurement_level=MEAS_L1_GLOBAL, target_source="scorecard_targets.resistance_rel")
        yield absolute(f"{tag}.hv0.trim", f"{at}: bare hull (HV0) trim", row["HV0_trim_pred_deg"], row["HV0_trim_efd_deg"], units="deg", solver="hullwave",
                       val_tier=VAL_TIER_BENCHMARK, measurement_level=MEAS_L1_GLOBAL)
        for cfg in ("HV3", "HV7"):
            yield absolute(f"{tag}.{cfg.lower()}.drt", f"{at}: {cfg} change in resistance vs bare hull", row[f"{cfg}_dRt_pred_pct"], row[f"{cfg}_dRt_efd_pct"], units="% pts",
                           solver="hullwave", val_tier=VAL_TIER_SUBSYSTEM)
            yield absolute(f"{tag}.{cfg.lower()}.trim", f"{at}: {cfg} trim", row[f"{cfg}_trim_pred_deg"], row[f"{cfg}_trim_efd_deg"], units="deg", solver="hullwave",
                           val_tier=VAL_TIER_SUBSYSTEM)
    for row in cat.get("hump_matrix", []):
        cfg = row["config"]
        yield absolute(f"hullvane.hump.{cfg.lower()}.drt", f"Catamaran with Hull Vane at the wave hump (Fn = 0.457): {cfg} change in resistance vs bare hull", row["dRt_pred_pct"],
                       row["dRt_efd_pct"], units="% pts", solver="hullwave", val_tier=VAL_TIER_SUBSYSTEM)


def lit_viscous(raw: dict, ctx: Ctx) -> Iterator[Check]:
    t = ctx.targets
    res_t = dict(target_source="scorecard_targets.resistance_rel", units="N")
    suites = raw["suites"]

    sub = suites.get("suboff")
    if sub:
        yield rel("suboff.rest_buoyancy", "DARPA SUBOFF AFF-1 rest buoyancy", sub["rest_buoy_N"], sub["rest_buoy_exact_N"], t["rest_buoyancy_rel"],
                  units="N", ref=REF_ANALYTIC, solver="interfoam", target_source="scorecard_targets.rest_buoyancy_rel")
        for row in sub["speeds"]:
            kn = row["speed_kn"]
            yield from _per_closure(f"suboff.drag.{_p(kn, '.2f')}kn", f"DARPA SUBOFF AFF-1 drag at {kn:.2f} kn (single phase)", row, "R_{tag}_N",
                                    row["R_efd_N"], t["resistance_rel"], solver="interfoam", val_split=SPLIT_CALIBRATION, **res_t)
            for tag_c, vname in _CLOSURES:
                if f"CT_p_{tag_c}_e3" in row and f"CT_v_{tag_c}_e3" in row:
                    yield info(f"suboff.drag.{_p(kn, '.2f')}kn.ct_p.{tag_c.lower()}", f"DARPA SUBOFF AFF-1 pressure drag C_T,p ×10³ at {kn:.2f} kn",
                               row[f"CT_p_{tag_c}_e3"], variant=vname, solver="interfoam", val_split=SPLIT_CALIBRATION, measurement_level=MEAS_L2_COMPONENT)
                    yield info(f"suboff.drag.{_p(kn, '.2f')}kn.ct_v.{tag_c.lower()}", f"DARPA SUBOFF AFF-1 viscous friction drag C_T,v ×10³ at {kn:.2f} kn",
                               row[f"CT_v_{tag_c}_e3"], variant=vname, solver="interfoam", val_split=SPLIT_CALIBRATION, measurement_level=MEAS_L2_COMPONENT)

    hull_names = {
        "series60_cb060": "Series 60 C_B = 0.60",
        "dsyhs_sysser01": "DSYHS Sysser 01",
        "kcs": "KCS",
        "dtc": "DTC",
        "kvlcc2": "KVLCC2",
    }
    seen_bricks: set[str] = set()
    for label, row in (suites.get("interfoam") or {}).items():
        name = label.replace("_", " ").replace("Fn0", "Fn 0.").replace("FridsmaA V4", "Fridsma A V/√L = 4, fixed +4° trim")
        slug = _slug(label)
        brick = row.get("brick", slug)
        if label != "FridsmaA_V4" and brick not in seen_bricks:  # rest state does not depend on speed; Fridsma A is pitched +4°
            seen_bricks.add(brick)
            yield rel_err(f"hulls.{_slug(brick)}.rest_buoyancy", f"{hull_names.get(brick, name)} rest buoyancy", row["rest_buoy_err"], t["rest_buoyancy_rel"],
                          ref=REF_ANALYTIC, solver="interfoam", target_source="scorecard_targets.rest_buoyancy_rel")
        yield from _per_closure(f"hulls.{slug}.rt", f"{name} total resistance", row, "R_{tag}_N", row["R_efd_N"], t["resistance_rel"], solver="interfoam", **res_t)
        for tag_c, vname in _CLOSURES:
            if f"CT_p_{tag_c}_e3" in row and f"CT_v_{tag_c}_e3" in row:
                yield info(f"hulls.{slug}.ct_p.{tag_c.lower()}", f"{name} pressure/wave drag C_T,p ×10³", row[f"CT_p_{tag_c}_e3"],
                           variant=vname, solver="interfoam", measurement_level=MEAS_L2_COMPONENT)
                yield info(f"hulls.{slug}.ct_v.{tag_c.lower()}", f"{name} viscous friction drag C_T,v ×10³", row[f"CT_v_{tag_c}_e3"],
                           variant=vname, solver="interfoam", measurement_level=MEAS_L2_COMPONENT)

    transom_names = {
        "athena_5365": "R/V Athena 5365",
        "npl4b": "Southampton NPL 4b",
        "dtmb5415": "DTMB 5415",
    }
    seen_transom_bricks: set[str] = set()
    e1_transom = {
        "athena_5365": _e1_val(ctx, "athena_5365_compendium_2007.json", "RT"),
        "npl4b": _e1_val(ctx, "southampton_npl_r71.json", "CT"),
    }
    for label, row in (suites.get("wet_transom") or {}).items():
        brick = row["brick"]
        hname = transom_names.get(brick, brick)
        if brick not in seen_transom_bricks:
            seen_transom_bricks.add(brick)
            yield rel_err(f"transom.{_slug(brick)}.rest_buoyancy", f"{hname} rest buoyancy", row["rest_buoy_err"], t["rest_buoyancy_rel"],
                          ref=REF_ANALYTIC, solver="interfoam", target_source="scorecard_targets.rest_buoyancy_rel")
        slug = _slug(label)
        regime = row.get("regime", "")
        reg_str = f" ({regime} transom)" if regime else ""
        yield from _per_closure(f"transom.{slug}.rt", f"{hname} Fn = {row['Fn']:.2f}{reg_str} total resistance", row, "R_{tag}_N",
                                row["R_efd_N"], t["resistance_rel"], solver="interfoam", val_split=SPLIT_CALIBRATION, e1_uncert=e1_transom.get(brick), **res_t)

    wad = suites.get("wadlin")
    if wad:
        for row in wad["depths"][1:]:  # the first depth is the deep reference the ratio is formed against
            h = row["h_over_c"]
            yield rel(f"wadlin.cl_ratio.h{_p(h, '.2f')}", f"Wadlin NACA 64₁A412 lift ratio C_L/C_L,deep at h/c = {h:g} (LES, dx = 20 mm)", row["CL_ratio"],
                      row["biplane_theory_ratio"], ctx.gates["U1_urans_foil"]["parkin_perry_wu_lift_ratio_rel"], ref=REF_ANALYTIC, solver="interfoam",
                      target_source="future_phase_gates.U1_urans_foil.parkin_perry_wu_lift_ratio_rel")

    sk = suites.get("seakeeping")
    if sk:
        rao_t = dict(target=t["motion_rao_rel"], solver="seakeeping", target_source="scorecard_targets.motion_rao_rel")
        e1_kcs_ct = _e1_val(ctx, "t2015_kcs_seakeeping.json", "CT")
        e1_kcs_h = _e1_val(ctx, "t2015_kcs_seakeeping.json", "heave_rao")
        e1_kcs_p = _e1_val(ctx, "t2015_kcs_seakeeping.json", "pitch_rao")
        e1_kcs_d = _e1_val(ctx, "t2015_kcs_seakeeping.json", "added_resistance_dCT")
        kcs = sk["kcs_case_2_10"]
        if "CT_e3" in kcs[0]:
            yield rel("kcs210.c0.ct", "KCS Case 2.10 C0 calm C_T ×10³", kcs[0]["CT_e3"], kcs[0]["efd_CT_e3"], t["resistance_rel"], solver="seakeeping",
                      e1_uncert=e1_kcs_ct, target_source="scorecard_targets.resistance_rel")
        for row in kcs[1:]:
            case = row["tag"].split("_")[-1]
            lam = row["lam_over_L"]
            yield rel(f"kcs210.{case.lower()}.heave", f"KCS Case 2.10 {case} heave RAO, λ/L = {lam:g}", row["rao_heave"], row["efd_heave_rao"], e1_uncert=e1_kcs_h, **rao_t)
            yield rel(f"kcs210.{case.lower()}.pitch", f"KCS Case 2.10 {case} pitch RAO, λ/L = {lam:g}", row["rao_pitch"], row["efd_pitch_rao"], e1_uncert=e1_kcs_p, **rao_t)
            yield rel(f"kcs210.{case.lower()}.dct", f"KCS Case 2.10 {case} added resistance ΔC_T ×10³", row["pred_dCT_e3"], row["efd_dCT_e3"], t["added_resistance_rel"],
                      solver="seakeeping", e1_uncert=e1_kcs_d, target_source="scorecard_targets.added_resistance_rel")
        for row in sk["s175_head_waves"]:
            lam = row["lam_over_L"]
            tag = f"l{lam:.1f}".replace(".", "p")
            yield rel(f"s175.{tag}.heave", f"ITTC S-175 heave RAO, λ/L = {lam:g}", row["rao_heave"], row["ittc_ref_heave"], **rao_t)
            yield rel(f"s175.{tag}.pitch", f"ITTC S-175 pitch RAO, λ/L = {lam:g}", row["rao_pitch"], row["ittc_ref_pitch"], **rao_t)
        fr = sk["fridsma_a_waves"]
        if "R_over_Delta" in fr[0]:
            yield rel("fridsma.calm.r_over_delta", "Fridsma A smooth-water R/Δ, V/√L = 4, free to trim", fr[0]["R_over_Delta"], fr[0]["efd_R_over_Delta"], t["resistance_rel"],
                      solver="seakeeping", target_source="scorecard_targets.resistance_rel")
            yield absolute("fridsma.calm.trim", "Fridsma A smooth-water trim", fr[0]["mean_pitch_deg"], fr[0]["efd_trim_deg"], units="deg", solver="seakeeping")
        for row in fr[1:]:
            lam = row["lam_over_L"]
            tag = f"l{lam:.0f}"
            yield rel(f"fridsma.{tag}.heave", f"Fridsma A heave RAO, λ/L = {lam:g}", row["rao_heave"], row["efd_heave_rao"], **rao_t)
            yield rel(f"fridsma.{tag}.pitch", f"Fridsma A pitch RAO, λ/L = {lam:g}", row["rao_pitch"], row["efd_pitch_rao"], **rao_t)
            yield rel(f"fridsma.{tag}.rw", f"Fridsma A resistance in waves R_w/Δ, λ/L = {lam:g}", row["Rw_over_Delta"], row["efd_Rw_over_Delta"], t["resistance_rel"],
                      solver="seakeeping", target_source="scorecard_targets.resistance_rel")


def lit_pass2(raw: dict, ctx: Ctx) -> Iterator[Check]:
    t = ctx.targets
    suites = raw["suites"]
    lift_t = dict(target=t["lift_rel"], solver="hullwave", target_source="scorecard_targets.lift_rel")

    vlm = suites.get("vlm")
    if vlm:
        wing = vlm["mcalister_naca0015_ar6p6"]
        for row in wing["polar"]:
            a = row["alpha_deg"]
            yield rel(f"mcalister.cl.a{a:g}", f"NASA TP-3151 NACA 0015 wing (AR 6.6) C_L at α = {a:g}°", row["CL_vlm"], row["CL_efd"], measurement_level=MEAS_L2_COMPONENT, **lift_t)
        for key, sp in wing["spanwise"].items():
            yield bound(
                f"mcalister.span_r.{key}",
                f"NASA TP-3151 spanwise c_l correlation r, inboard 10 stations, {key.replace('alpha', 'α = ')}°",
                sp["r_inboard10"],
                ">=",
                t["spanwise_cl_corr_min"],
                solver="hullwave",
                measurement_level=MEAS_L2_COMPONENT,
                target_source="scorecard_targets.spanwise_cl_corr_min",
            )
        rud = vlm["molland_naca0020_ar3"]
        for row in rud["polar"]:
            d = row["delta_deg"]
            yield rel(f"molland.cl.d{d:g}", f"Molland and Turnock NACA 0020 rudder C_L at δ = {d:g}°", row["CL_vlm"], row["CL_efd"], measurement_level=MEAS_L2_COMPONENT, **lift_t)
            yield rel(f"molland.cd.d{d:g}", f"Molland and Turnock NACA 0020 rudder C_D at δ = {d:g}°", row["CD_est"], row["CD_efd"], t["resistance_rel"], solver="hullwave",
                      measurement_level=MEAS_L2_COMPONENT, target_source="scorecard_targets.resistance_rel")
        lad = vlm["ladson_naca0012_slope"]
        yield rel("ladson.cl_slope", "Ladson NACA 0012 lift slope per degree (AR 40 lattice)", lad["vlm_ar40_per_deg"], lad["ladson_per_deg"], val_tier=VAL_TIER_UNIT, measurement_level=MEAS_L2_COMPONENT, **lift_t)

    seen_hulls: set[str] = set()
    for key, row in ((suites.get("swath") or {}).get("interfoam") or {}).items():
        hull, cond, fn = key.split("_")
        name = f"Glasgow {hull[:5]} {hull[5:]} ({cond}) Fn = {fn[2:]}"
        slug = _slug(key)
        if hull not in seen_hulls:  # the rest state does not depend on speed
            seen_hulls.add(hull)
            yield rel_err(f"swath.{_slug(hull)}.rest_buoyancy", f"Glasgow {hull[:5]} {hull[5:]} rest buoyancy", row["rest_buoy_err"], t["rest_buoyancy_rel"],
                          ref=REF_ANALYTIC, solver="interfoam", target_source="scorecard_targets.rest_buoyancy_rel")
        yield from _per_closure(f"swath.{slug}.rt", f"{name} total resistance", row, "RT_{tag}_N", row["RT_efd_N"], t["resistance_rel"], solver="interfoam",
                                units="N", target_source="scorecard_targets.resistance_rel")

    dr = suites.get("drift_roll")
    if dr:
        force_t = dict(target=t["force_rel"], solver="seakeeping", val_split=SPLIT_CALIBRATION, e1_uncert=_e1_val(ctx, "dtmb5415_roll_decay_pmm.json", "static_drift_force"), target_source="scorecard_targets.force_rel")
        for row in dr["dtmb5415_static_drift"]:
            fn = row["Fn"]
            tag = f"fn{fn:.3f}".replace(".", "")
            head = f"SIMMAN 2008 DTMB 5415 static drift β = 10°, Fn = {fn:g}:"
            yield rel(f"simman.{tag}.fx", f"{head} surge force", row["FX_body_N"], row["FX_efd_N"], units="N", **force_t)
            yield rel(f"simman.{tag}.fy", f"{head} side force", row["FY_body_N"], row["FY_efd_N"], units="N", **force_t)
            yield rel(f"simman.{tag}.mz", f"{head} yaw moment", row["MZ_body_Nm"], row["MZ_efd_Nm"], units="N·m", **force_t)
        roll = dr["dtmb5415_roll_decay"]
        yield rel("dtmb5415.roll.period", "DTMB 5415 free roll period, Fn = 0.138", roll["T_phi_pred_s"], roll["T_phi_efd_wet_scaled_s"], t["period_rel"], units="s",
                  solver="seakeeping", val_split=SPLIT_CALIBRATION, e1_uncert=_e1_val(ctx, "dtmb5415_roll_decay_pmm.json", "roll_period_s", ref=roll["T_phi_efd_wet_scaled_s"]), target_source="scorecard_targets.period_rel")
        yield info("dtmb5415.roll.zeta", "DTMB 5415 roll damping ratio, bare hull vs tank with bilge keels", roll["zeta_pred"], roll["zeta_efd_with_bk"], solver="seakeeping", val_split=SPLIT_CALIBRATION,
                   e1_uncert=_e1_val(ctx, "dtmb5415_roll_decay_pmm.json", "roll_damping_zeta"))
        onrt = dr["onrt_5613"]
        rao_t = dict(target=t["motion_rao_rel"], solver="seakeeping", val_tier=VAL_TIER_SUBSYSTEM, target_source="scorecard_targets.motion_rao_rel")
        yield rel("onrt.heave", "ONRT 5613 heave RAO, head waves λ/L = 1, Fn = 0.20", onrt["head_000"]["rao_heave"], onrt["efd_heave_rao_rms"],
                  e1_uncert=_e1_val(ctx, "t2015_onrt_5613.json", "heave_rao"), **rao_t)
        yield rel("onrt.pitch", "ONRT 5613 pitch RAO, head waves λ/L = 1, Fn = 0.20", onrt["head_000"]["rao_pitch"], onrt["efd_pitch_rao_rms"],
                  e1_uncert=_e1_val(ctx, "t2015_onrt_5613.json", "pitch_rao"), **rao_t)

    pl = suites.get("planing")
    if pl:
        for row in pl["dtmb_series62_4667"]:
            fnv = row["Fn_nabla"]
            tag = f"fnv{fnv:.2f}".replace(".", "p")
            head = f"DTMB Series 62 4667-1, Fn∇ = {fnv:.2f} (depth Froude {row['Fnh_sim']:.2f}):"
            yield rel(f"series62.{tag}.r_over_w", f"{head} R/Δ vs deep-water Clement and Blount", row["R_over_W"], row["CB1963_R_over_W"], t["resistance_rel"],
                      solver="seakeeping", target_source="scorecard_targets.resistance_rel")
            yield absolute(f"series62.{tag}.trim", f"{head} trim", row["trim_deg"], row["tank_trim_deg"], units="deg", solver="seakeeping")
        n15 = pl["usna_n15_fr4"]
        yield info("usna_n15.fx", "USNA N15 double-stepped hull drag at Fn∇ = 4 (no reference yet)", n15["mean_fx_N"], units="N", ref=REF_ANALYTIC, solver="seakeeping")


def stretched_grid(raw: dict, ctx: Ctx) -> Iterator[Check]:
    """Issue #176 stretched grids: the same SUBOFF and Series 62 cases as the uniform-grid suites, at the same cell count."""
    t = ctx.targets
    res_t = dict(target=t["resistance_rel"], target_source="scorecard_targets.resistance_rel")

    sub = raw.get("suboff")
    if sub:
        volume = ctx.load("validation/literature/darpa_suboff.json")["bare_hull_particulars"]["volume_m3"]
        yield rel("suboff.rest_buoyancy", "DARPA SUBOFF AFF-1 rest buoyancy, stretched grid", sub["rest_buoy_N"], 1000.0 * 9.81 * volume, t["rest_buoyancy_rel"],
                  units="N", ref=REF_ANALYTIC, solver="interfoam", target_source="scorecard_targets.rest_buoyancy_rel")
        for row in sub["speeds"]:
            kn = row["speed_kn"]
            yield from _per_closure(f"suboff.drag.{_p(kn, '.2f')}kn", f"DARPA SUBOFF AFF-1 drag at {kn:.2f} kn (single phase, stretched grid)", row, "R_{tag}_N",
                                    row["R_efd_N"], solver="interfoam", units="N", val_split=SPLIT_CALIBRATION, **res_t)

    s62 = raw.get("series62")
    if s62:
        for row in s62["speeds"]:
            fnv = row["Fn_nabla"]
            tag = f"fnv{_p(fnv, '.2f')}"
            head = f"DTMB Series 62 4667-1, Fn∇ = {fnv:.2f}, stretched grid (depth Froude {row['Fnh']:.2f}):"
            yield rel(f"series62.{tag}.r_over_w", f"{head} R/Δ vs deep-water Clement and Blount", row["R_over_W"], row["CB1963_R_over_W"], solver="seakeeping", **res_t)
            # The tank trim on file was measured in 1.05 m of water (depth Froude 0.5 to 1.14 at these speeds),
            # so it is not a reference for this deep-water run.
            yield info(f"series62.{tag}.trim", f"{head} trim (no deep-water reference on file)", row["trim_deg"], units="deg", ref=REF_ANALYTIC, solver="seakeeping")


def local_fields(raw: dict, ctx: Ctx) -> Iterator[Check]:
    """V&V [B3] local surface pressure (L3), wall shear (L4), stern wake velocity (L5) & drag splits (L2)."""
    t = ctx.targets
    suites = raw.get("suites") or {}

    sub = suites.get("suboff")
    if sub:
        yield bound(
            "suboff.cp.rmse",
            "DARPA SUBOFF AFF-1 axial surface C_p(x/L) RMSE vs Table 13 taps hu1–hu5 (k-ω SST)",
            sub["cp_rmse"],
            "<=",
            t["surface_cp_rmse_max"],
            solver="interfoam",
            val_split=SPLIT_CALIBRATION,
            measurement_level=MEAS_L3_SURFACE_WAVE,
            target_source="scorecard_targets.surface_cp_rmse_max",
        )
        yield bound(
            "suboff.cp.r",
            "DARPA SUBOFF AFF-1 axial surface C_p(x/L) correlation r vs Table 13 taps hu1–hu5 (k-ω SST)",
            sub["cp_r"],
            ">=",
            t["surface_cp_corr_min"],
            solver="interfoam",
            val_split=SPLIT_CALIBRATION,
            measurement_level=MEAS_L3_SURFACE_WAVE,
            target_source="scorecard_targets.surface_cp_corr_min",
        )
        yield rel(
            "suboff.cf.mean",
            "DARPA SUBOFF AFF-1 mean local skin friction C_f(x/L) across taps hp5–hp17 (Spalding wall-law)",
            sub["cf_mean_pred"],
            sub["cf_mean_efd"],
            t["wall_shear_cf_rel"],
            solver="interfoam",
            val_split=SPLIT_CALIBRATION,
            measurement_level=MEAS_L4_WALL_SHEAR,
            target_source="scorecard_targets.wall_shear_cf_rel",
        )
        yield bound(
            "suboff.cf.rmse",
            "DARPA SUBOFF AFF-1 local skin friction C_f(x/L) normalized RMSE / mean EFD across taps hp5–hp17",
            sub["cf_rmse"] / sub["cf_mean_efd"],
            "<=",
            t["wall_shear_cf_rmse_rel"],
            solver="interfoam",
            val_split=SPLIT_CALIBRATION,
            measurement_level=MEAS_L4_WALL_SHEAR,
            target_source="scorecard_targets.wall_shear_cf_rmse_rel",
        )
        dd = sub["drag_decomp"]
        yield info(
            "suboff.drag.ct_p",
            "DARPA SUBOFF AFF-1 pressure/form drag C_T,p ×10³ (total C_T = C_T,p + C_T,v)",
            dd["CT_pressure_e3"],
            solver="interfoam",
            val_split=SPLIT_CALIBRATION,
            measurement_level=MEAS_L2_COMPONENT,
        )
        yield info(
            "suboff.drag.ct_v",
            "DARPA SUBOFF AFF-1 viscous friction drag C_T,v ×10³ vs ITTC-57 C_F ×10³",
            dd["CT_viscous_e3"],
            dd["CF_ittc57_e3"],
            solver="interfoam",
            val_split=SPLIT_CALIBRATION,
            measurement_level=MEAS_L2_COMPONENT,
        )

    naca = suites.get("naca0012")
    if naca:
        for tag, row in sorted((naca.get("cases") or {}).items()):
            a = row["alpha_deg"]
            yield bound(
                f"naca0012.{tag}.cp.rmse",
                f"2D NACA 0012 surface C_p(x/c) RMSE vs NASA TMR Ladson (45 taps), α = {a:g}° (k-ω SST)",
                row["cp_rmse_all"],
                "<=",
                t["surface_cp_rmse_max"],
                solver="interfoam",
                val_tier=VAL_TIER_UNIT,
                val_split=SPLIT_CALIBRATION,
                measurement_level=MEAS_L3_SURFACE_WAVE,
                target_source="scorecard_targets.surface_cp_rmse_max",
            )
            yield bound(
                f"naca0012.{tag}.cp.r",
                f"2D NACA 0012 surface C_p(x/c) correlation r vs NASA TMR Ladson (45 taps), α = {a:g}° (k-ω SST)",
                row["cp_r_all"],
                ">=",
                t["surface_cp_corr_min"],
                solver="interfoam",
                val_tier=VAL_TIER_UNIT,
                val_split=SPLIT_CALIBRATION,
                measurement_level=MEAS_L3_SURFACE_WAVE,
                target_source="scorecard_targets.surface_cp_corr_min",
            )
            dd = row["drag_decomp"]
            yield info(
                f"naca0012.{tag}.cd_p",
                f"2D NACA 0012 pressure drag C_D,p at α = {a:g}° ({dd['pressure_share_pct']:.0f}% of total C_D)",
                dd["CD_pressure"],
                solver="interfoam",
                val_tier=VAL_TIER_UNIT,
                val_split=SPLIT_CALIBRATION,
                measurement_level=MEAS_L2_COMPONENT,
            )
            yield info(
                f"naca0012.{tag}.cd_v",
                f"2D NACA 0012 viscous friction drag C_D,v at α = {a:g}° ({dd['viscous_share_pct']:.0f}% of total C_D)",
                dd["CD_viscous"],
                solver="interfoam",
                val_tier=VAL_TIER_UNIT,
                val_split=SPLIT_CALIBRATION,
                measurement_level=MEAS_L2_COMPONENT,
            )

    kcs = suites.get("kcs")
    if kcs:
        wo = kcs["wake_outer_hull"]
        yield bound(
            "kcs.wake.outer_rmse",
            f"Tokyo 2015 KCS outer stern wake u/U_0 RMSE at x/L_pp = 0.9911 (n = {wo['n_points']}, r > 1.15 R_p)",
            wo["u_over_U_rmse"],
            "<=",
            t["wake_vel_rmse_max"],
            solver="interfoam",
            val_split=SPLIT_BLIND,
            measurement_level=MEAS_L5_FLOW_FIELD,
            target_source="scorecard_targets.wake_vel_rmse_max",
        )
        yield bound(
            "kcs.wake.outer_r",
            f"Tokyo 2015 KCS outer stern wake u/U_0 spatial correlation r at x/L_pp = 0.9911 (n = {wo['n_points']})",
            wo["u_over_U_r"],
            ">=",
            t["wake_vel_corr_min"],
            solver="interfoam",
            val_split=SPLIT_BLIND,
            measurement_level=MEAS_L5_FLOW_FIELD,
            target_source="scorecard_targets.wake_vel_corr_min",
        )
        yield rel(
            "kcs.wake.upper_mean",
            f"Tokyo 2015 KCS upper hull stern wake mean u/U_0 (z/L_pp > -0.012, n = {wo['upper_wake_n']})",
            wo["upper_wake_mean_pred"],
            wo["upper_wake_mean_efd"],
            t["force_rel"],
            solver="interfoam",
            val_split=SPLIT_BLIND,
            measurement_level=MEAS_L5_FLOW_FIELD,
            target_source="scorecard_targets.force_rel",
        )
        wd = kcs["wake_nominal_disk"]
        yield info(
            "kcs.wake.disk_1_minus_wn",
            "Tokyo 2015 KCS bare-hull nominal wake (1 - w_n) inside propeller disk at x/L_pp = 0.9825",
            wd["one_minus_wn_pred"],
            wd["one_minus_wn_ref"],
            solver="interfoam",
            val_split=SPLIT_BLIND,
            measurement_level=MEAS_L5_FLOW_FIELD,
        )
        dd = kcs["drag_decomp"]
        yield info(
            "kcs.drag.ct_p",
            f"Tokyo 2015 KCS pressure/wave drag C_T,p ×10³ ({dd['pressure_share_pct']:.0f}% of total C_T)",
            dd["CT_pressure_e3"],
            solver="interfoam",
            val_split=SPLIT_BLIND,
            measurement_level=MEAS_L2_COMPONENT,
        )
        yield info(
            "kcs.drag.ct_v",
            f"Tokyo 2015 KCS viscous friction drag C_T,v ×10³ vs ITTC-57 C_F ×10³ ({dd['viscous_share_pct']:.0f}% of total C_T)",
            dd["CT_viscous_e3"],
            dd["CF_ittc57_e3"],
            solver="interfoam",
            val_split=SPLIT_BLIND,
            measurement_level=MEAS_L2_COMPONENT,
        )


def irregular_head(raw: dict, ctx: Ctx) -> Iterator[Check]:
    tol = ctx.gates["S1_seakeeping"]["irregular_hs_rel"]
    hs_ratio = raw["wave_only"]["probes"]["mid"]["hs_ratio"]
    yield rel("head_sea_tank.midship_hs", "Head-sea tank: midship H_s / target H_s", hs_ratio, 1.0, tol, ref=REF_ANALYTIC,
              solver="seakeeping", target_source="future_phase_gates.S1_seakeeping.irregular_hs_rel")


def irregular_basin(raw: dict, ctx: Ctx) -> Iterator[Check]:
    tol = ctx.gates["S1_seakeeping"]["irregular_hs_rel"]
    for name, sea in raw["wave_only"].items():
        yield rel(f"{_slug(name)}.midship_hs", f"{name}: midship H_s / target H_s", sea["probes"]["mid"]["hs_ratio"], 1.0, tol, ref=REF_ANALYTIC,
                  solver="seakeeping", target_source="future_phase_gates.S1_seakeeping.irregular_hs_rel")


def vof_swirl_with_e4(raw: dict, ctx: Ctx) -> Iterator[Check]:
    """LeVeque 3D swirl checks plus 3-grid non-constant-ratio Roache GCI (E4) on 64-96-128."""
    import check_validation_targets as cvt
    import vv_convergence as vvc

    runs = raw.get("runs") or {}
    scheme = "plic_myc_wy" if "plic_myc_wy" in runs.get("128", {}) else "cicsam_3d_sub3"
    e4_shape: float | None = None
    if all(g in runs and scheme in runs[g] for g in ("64", "96", "128")):
        hs = [1.0 / 64.0, 1.0 / 96.0, 1.0 / 128.0]
        errs = [runs[g][scheme]["rel_l1_pct"] / 100.0 for g in ("64", "96", "128")]
        e4_shape = vvc.analyze_3grid(hs, errs, formal_order=2.0, scale=1.0, mixed_order=False).e4_bias_abs
    for label, got, op, target in cvt.vof(ctx.root, ctx.gates):
        e4 = e4_shape if "shape error" in label else None
        yield bound(
            f"vof.{_slug(label)}",
            label,
            got,
            op,
            target,
            ref=REF_ANALYTIC,
            vv=_vof_vv(label),
            target_source="future_phase_gates",
            e4_gci=e4,
        )


def les_tgv_with_e4(raw: dict, ctx: Ctx) -> Iterator[Check]:
    """Taylor-Green vortex checks plus conservative 2-grid Roache GCI (E4, F_s=3.0) from 64^3 -> 128^3."""
    import check_validation_targets as cvt
    import vv_convergence as vvc

    runs = raw.get("runs") or {}
    dns_peak_eps = max(
        p["eps_dns"] for p in ctx.load("lam_les/tgv_dns_re1600_ref.json")["series"]
    )
    e4_by_label: dict[str, float] = {}
    for name in ("vreman_les", "wale_les"):
        r64 = runs.get(f"64_{name}")
        r128 = runs.get(f"128_{name}")
        if r64 and r128:
            e0_64 = r64["series"][0]["ek"]
            e0_128 = r128["series"][0]["ek"]
            e4_by_label[f"{name}: energy RMSE / E0"] = vvc.richardson_2grid(
                1.0 / 128.0, 1.0 / 64.0, r128["rmse_ek_vs_dns"] / e0_128, r64["rmse_ek_vs_dns"] / e0_64, formal_order=2.0, fs=3.0
            )["gci_abs"]
            e4_by_label[f"{name}: peak dissipation error"] = vvc.richardson_2grid(
                1.0 / 128.0,
                1.0 / 64.0,
                r128["peak_dissipation_rate"],
                r64["peak_dissipation_rate"],
                formal_order=2.0,
                fs=3.0,
                scale=dns_peak_eps,
            )["gci_rel"]
    for label, got, op, target in cvt.les(ctx.root, ctx.gates):
        yield bound(
            f"les.{_slug(label)}",
            label,
            got,
            op,
            target,
            ref=REF_ANALYTIC,
            vv=VV_CODE,
            target_source="future_phase_gates",
            e4_gci=e4_by_label.get(label),
        )


def solution_verification(raw: dict, _ctx: Ctx) -> Iterator[Check]:
    """Formal 3-grid solution verification (observed order p~, Roache GCI E4, iterative & temporal sensitivity)."""
    solvers = raw.get("solvers") or {}

    hw = solvers.get("hullwave")
    if hw:
        fine = hw["grids"][-1]
        iz_c = hw["iz_convergence"]
        l2_c = hw["l2_convergence"]
        yield rel(
            "hullwave.iz.fine",
            "lam_hullwave sphere dipole integral I_z (h = 0.015 m)",
            fine["iz_surface_integral"],
            hw["iz_exact"],
            0.02,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver="hullwave",
            e4_gci=iz_c.get("e4_bias_rel"),
        )
        yield bound(
            "hullwave.iz.order",
            "lam_hullwave sphere dipole I_z 3-grid observed order p~",
            iz_c.get("p_observed"),
            ">=",
            1.5,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver="hullwave",
        )
        yield bound(
            "hullwave.l2.fine",
            "lam_hullwave cut-cell Laplace L2 error (h = 0.015 m)",
            fine["l2_rel_err"],
            "<=",
            0.01,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver="hullwave",
            e4_gci=l2_c.get("e4_bias_abs"),
        )
        yield bound(
            "hullwave.l2.order",
            "lam_hullwave cut-cell Laplace L2 3-grid observed order p~",
            l2_c.get("p_observed"),
            ">=",
            1.5,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver="hullwave",
        )
        yield bound(
            "hullwave.iter_sens",
            "lam_hullwave PCG iterative sensitivity (rtol 1e-6 vs 1e-8)",
            hw["iterative_sensitivity"].get("diff_rel"),
            "<=",
            1e-4,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver="hullwave",
        )

    les = solvers.get("les")
    if les:
        fine = les["grids"][-1]
        ek_c = les["ek_convergence"]
        enst_c = les["enst_convergence"]
        yield rel(
            "les.tgv.ek.fine",
            "lam_les Taylor-Green Re=1600 Ek (64^3, t*=2.01) vs spectral DNS",
            fine["ek"],
            les["ek_dns"],
            0.02,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver="les",
            e4_gci=ek_c.get("e4_bias_rel"),
        )
        yield bound(
            "les.tgv.ek.order",
            "lam_les Taylor-Green Ek 3-grid observed order p~ (16-32-64^3)",
            ek_c.get("p_observed"),
            ">=",
            1.5,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver="les",
        )
        yield rel(
            "les.tgv.enst.fine",
            "lam_les Taylor-Green resolved enstrophy (64^3, t*=2.01) vs DNS",
            fine["enst"],
            les["enst_dns"],
            0.05,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver="les",
            e4_gci=enst_c.get("e4_bias_rel"),
        )
        yield bound(
            "les.tgv.enst.order",
            "lam_les Taylor-Green enstrophy 3-grid observed order p~ (16-32-64^3)",
            enst_c.get("p_observed"),
            ">=",
            1.0,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver="les",
        )

    for key, solver_name, mg_label in (
        ("interfoam", "interfoam", "if4_sdf_prgh_mg vs MG-PCG tol=5e-7"),
        ("seakeeping", "seakeeping", "sk4_prgh_mg vs MG-PCG tol=5e-7"),
    ):
        blk = solvers.get(key)
        if not blk:
            continue
        fine = blk["grids"][-1]
        et_c = blk["etot_convergence"]
        ke_c = blk["ke_convergence"]
        yield rel(
            f"{key}.wave.etot.retention",
            f"lam_{key} standing wave energy retention E_tot/E_0 (dx=0.025 m)",
            fine["energy_retention"],
            1.0,
            0.05,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver=solver_name,
            e4_gci=et_c.get("e4_bias_rel"),
        )
        yield bound(
            f"{key}.wave.etot.e4",
            f"lam_{key} standing wave E_tot 3-grid GCI bound E4 (rel)",
            et_c.get("e4_bias_rel"),
            "<=",
            0.15,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver=solver_name,
        )
        yield bound(
            f"{key}.wave.ke.e4",
            f"lam_{key} standing wave KE 3-grid GCI bound E4 (rel)",
            ke_c.get("e4_bias_rel"),
            "<=",
            0.15,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver=solver_name,
        )
        yield bound(
            f"{key}.wave.iter_sens",
            f"lam_{key} iterative sensitivity ({mg_label})",
            blk["iterative_sensitivity_etot"].get("diff_rel"),
            "<=",
            0.02,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver=solver_name,
        )
        yield bound(
            f"{key}.wave.temp_sens",
            f"lam_{key} temporal sensitivity (dt vs dt/2, E_tot)",
            blk["temporal_sensitivity_etot"].get("diff_rel"),
            "<=",
            0.02,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver=solver_name,
        )
        yield bound(
            f"{key}.wave.vol_drift",
            f"lam_{key} max VOF volume drift across grids & sensitivity runs",
            blk.get("max_vol_drift_rel"),
            "<=",
            1e-4,
            ref=REF_ANALYTIC,
            vv=VV_SOLUTION,
            solver=solver_name,
        )


def mms_consistency(raw: dict, ctx: Ctx) -> Iterator[Check]:
    """V&V [A2] (Issue #238): MMS observed convergence orders and BC/symmetry/domain/shift checks."""
    suites = raw.get("suites") or {}
    src = "validate_mms_and_consistency.py"

    proj = suites.get("interfoam_proj") or {}
    for mode, label in (
        ("uniform_periodic", "interfoam uniform periodic projection MMS"),
        ("stretched_periodic", "interfoam stretched periodic projection MMS"),
        ("closed_wall_neumann", "interfoam closed-wall Neumann BC projection MMS"),
    ):
        row = proj.get(mode)
        if not row:
            continue
        yield bound(f"if_proj.{mode}.p_order", f"{label}: pressure observed order p~", row["p_order_23"], ">=", 1.80, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound(f"if_proj.{mode}.u_order", f"{label}: velocity observed order p~", row["u_order_23"], ">=", 1.80, ref=REF_ANALYTIC, solver="interfoam", target_source=src)

    mom = suites.get("interfoam_mom") or {}
    for mode in ("uniform", "stretched"):
        row = mom.get(mode)
        if not row:
            continue
        yield bound(f"if_mom.{mode}.les_order", f"interfoam {mode} momentum LES MMS observed order p~", row["mom_order_23"], ">=", 1.40, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound(f"if_mom.{mode}.visc_order", f"interfoam {mode} isolated rank-1 molecular viscous diffusion MMS order p~", row["visc_order_23"], ">=", 1.85, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound(f"if_mom.{mode}.sst_diff_order", f"interfoam {mode} k-omega SST diffusion/F1 MMS order p~", row["sst_diff_order_23"], ">=", 1.75, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound(f"if_mom.{mode}.sst_prod_order", f"interfoam {mode} k-omega SST production/LF/F2 MMS order p~", row["sst_prod_order_23"], ">=", 1.75, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound(f"if_mom.{mode}.sst_adv_order", f"interfoam {mode} k-omega SST upwind advection MMS order p~", row["sst_adv_order_23"], ">=", 0.85, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
    tgv = mom.get("tgv_temporal")
    if tgv:
        yield bound("if_mom.tgv.q_order", "interfoam 2D Taylor-Green vortex 3-grid self-convergence temporal order q~", tgv["q_order_self"], ">=", 0.80, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound("if_mom.tgv.analytic_l2", "interfoam 2D Taylor-Green vortex bounded L2 accuracy vs exact", tgv["analytic_l2_rel"], "<=", 0.02, ref=REF_ANALYTIC, solver="interfoam", target_source=src)

    hwl = suites.get("hullwave_laplace") or {}
    for mode, label in (
        ("uniform_wavy_sigma", "hullwave 3D wavy uniform sigma-grid Laplace MMS"),
        ("stretched_wavy_sigma", "hullwave 3D wavy stretched sigma-grid Laplace MMS"),
    ):
        row = hwl.get(mode)
        if not row:
            continue
        yield bound(f"hw_lap.{mode}.l2_order", f"{label}: L2 observed order p~", row["l2_order_23"], ">=", 1.85, ref=REF_ANALYTIC, solver="hullwave", target_source=src)
        yield bound(f"hw_lap.{mode}.linf_order", f"{label}: L_inf observed order p~", row["linf_order_23"], ">=", 1.80, ref=REF_ANALYTIC, solver="hullwave", target_source=src)

    hwf = suites.get("hullwave_fs_wls") or {}
    zak = hwf.get("zakharov_fs_rhs")
    if zak:
        yield bound("hw_fs.deta_order", "hullwave Zakharov kinematic BC (dEta/dt) MMS order p~", zak["deta_order_23"], ">=", 3.50, ref=REF_ANALYTIC, solver="hullwave", target_source=src)
        yield bound("hw_fs.dphi_order", "hullwave Zakharov dynamic BC (dPhi_S/dt) MMS order p~", zak["dphi_order_23"], ">=", 3.50, ref=REF_ANALYTIC, solver="hullwave", target_source=src)
        yield bound("hw_fs.w_order", "hullwave 5-pt vertical velocity w MMS order p~", zak["w_order_23"], ">=", 3.50, ref=REF_ANALYTIC, solver="hullwave", target_source=src)
    wls = hwf.get("harmonic_wls")
    if wls:
        yield bound("hw_wls.phi_order", "hullwave degree-3 harmonic WLS surface phi MMS order p~", wls["phi_order_23"], ">=", 3.00, ref=REF_ANALYTIC, solver="hullwave", target_source=src)
        yield bound("hw_wls.grad_order", "hullwave degree-3 harmonic WLS grad phi MMS order p~", wls["grad_order_23"], ">=", 2.00, ref=REF_ANALYTIC, solver="hullwave", target_source=src)

    con = suites.get("consistency") or {}
    hws = con.get("hullwave_symmetry_plane")
    if hws:
        yield bound("cons.hw_sym.wavy_half_vs_full", "hullwave wavy sigma-grid half-vs-full y=0 symmetry", hws["wavy_half_vs_full_rel"], "<=", 1e-11, ref=REF_ANALYTIC, solver="hullwave", target_source=src)
        yield bound("cons.hw_sym.sphere_mirror", "hullwave immersed sphere full-domain y=0 mirror symmetry", hws["sphere_mirror_rel"], "<=", 1e-11, ref=REF_ANALYTIC, solver="hullwave", target_source=src)
        yield bound("cons.hw_sym.sphere_half_vs_full", "hullwave immersed sphere half-vs-full y=0 consistency", hws["sphere_half_vs_full_rel"], "<=", 1e-3, ref=REF_ANALYTIC, solver="hullwave", target_source=src)
    hwd = con.get("hullwave_domain_size")
    if hwd:
        yield bound("cons.hw_dom.trunc_l2", "hullwave far-field domain-size truncation L2 (W=1.1 vs 1.5 m)", hwd["truncation_l2_rel"][-1], "<=", 1e-2, ref=REF_ANALYTIC, vv=VV_SOLUTION, solver="hullwave", target_source=src)
    ifs = con.get("interfoam_reflection_symmetry")
    if ifs:
        yield bound("cons.if_sym.ux_mirror", "interfoam immersed sphere y=0 mirror symmetry (u_x)", ifs["ux_mirror_rel"], "<=", 1e-4, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound("cons.if_sym.uy_antisym", "interfoam immersed sphere y=0 antisymmetry (u_y)", ifs["uy_antisym_rel"], "<=", 1e-4, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound("cons.if_sym.uz_mirror", "interfoam immersed sphere y=0 mirror symmetry (u_z)", ifs["uz_mirror_rel"], "<=", 1e-4, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound("cons.if_sym.p_mirror", "interfoam immersed sphere y=0 mirror symmetry (p_rgh)", ifs["p_mirror_rel"], "<=", 1e-4, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
    if3 = con.get("interfoam_gcibm_3offset")
    if if3:
        yield bound("cons.if_shift.buoy_err", "interfoam uniform 3-offset GCIBM sphere buoyancy mean rel error", if3["buoy_mean_rel_err"], "<=", 0.03, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound("cons.if_shift.buoy_spread", "interfoam uniform 3-offset GCIBM sphere buoyancy shift spread", if3["buoy_spread_rel"], "<=", 0.03, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound("cons.if_shift.rest_fx_max", "interfoam uniform 3-offset GCIBM sphere max rest drag |Fx|", if3["rest_fx_max_N"], "<=", 1e-2, units="N", ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound("cons.if_shift.str_buoy_err", "interfoam stretched 3-offset GCIBM sphere buoyancy mean rel error", if3["stretched_buoy_mean_rel_err"], "<=", 0.03, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield bound("cons.if_shift.str_buoy_spread", "interfoam stretched 3-offset GCIBM sphere buoyancy shift spread", if3["stretched_buoy_spread_rel"], "<=", 0.03, ref=REF_ANALYTIC, solver="interfoam", target_source=src)
        yield info("cons.if_shift.run_fx_spread", "interfoam 3-offset GCIBM sphere running drag shift spread", if3["run_fx_spread_rel"], ref=REF_ANALYTIC, solver="interfoam")


def uq_ensemble(raw: dict, ctx: Ctx) -> Iterator[Check]:
    """V&V [B4] (Issue #242): LHS input-UQ ensembles + `@grad` sensitivity ranking against E1."""
    bms = raw.get("benchmarks") or {}
    t = ctx.targets
    s1 = ctx.gates["S1_seakeeping"]

    jbc = bms.get("jbc_self_prop")
    if jbc:
        yield bound(
            "jbc.grad_fd",
            "JBC Case 1.5a self-propulsion @grad VJP vs central-FD sensitivity parity",
            jbc["grad_vs_fd_max_rel_err"],
            "<=",
            1e-4,
            ref=REF_ANALYTIC,
            vv=VV_CODE,
            solver="prop",
            target_source="vv_uq_ensemble.py",
        )
        if jbc.get("gpu_vs_c99_max_diff") is not None:
            yield bound(
                "jbc.gpu_parity",
                "JBC Case 1.5a LHS ensemble Metal GPU vs C99 parity",
                jbc["gpu_vs_c99_max_diff"],
                "<=",
                1e-8,
                ref=REF_ANALYTIC,
                vv=VV_CODE,
                solver="prop",
                target_source="vv_uq_ensemble.py",
            )
        outs = jbc.get("outputs") or {}
        for qk, label, units, mlevel in (
            ("n_rps", "JBC Case 1.5a LHS ensemble mean shaft speed n_SP", "rps", MEAS_L1_GLOBAL),
            ("kt", "JBC Case 1.5a LHS ensemble mean thrust coefficient K_T", "", MEAS_L2_COMPONENT),
        ):
            qo = outs.get(qk)
            if not qo or "validation" not in qo:
                continue
            v = qo["validation"]
            yield rel(
                f"jbc.{qk}",
                label,
                v["ens_mean"],
                v["efd"],
                t["force_rel"],
                units=units,
                solver="prop",
                val_tier=VAL_TIER_SUBSYSTEM,
                val_split=SPLIT_BLIND,
                measurement_level=mlevel,
                e1_uncert=v.get("e1_rel"),
                uq_input_ci=v.get("uq_input_rel"),
                target_source="scorecard_targets.force_rel",
            )
            yield bound(
                f"jbc.{qk}.uval_ratio",
                f"JBC Case 1.5a {qk} standardized discrepancy |E| / U_val (ASME V&V 20)",
                v["abs_err_over_u_val"],
                "<=",
                1.0,
                ref=REF_EFD,
                vv=VV_VALIDATION,
                solver="prop",
                val_tier=VAL_TIER_SUBSYSTEM,
                val_split=SPLIT_BLIND,
                measurement_level=mlevel,
                target_source="ASME V&V 20 |E| <= U_val",
            )

    jr = bms.get("journee_strip")
    if jr:
        yield bound(
            "journee.grad_fd",
            "Journée Wigley IV strip-theory chained @grad VJP vs central-FD parity",
            jr["grad_vs_fd_max_rel_err"],
            "<=",
            1e-4,
            ref=REF_ANALYTIC,
            vv=VV_CODE,
            solver="strip",
            target_source="vv_uq_ensemble.py",
        )
        if jr.get("gpu_vs_c99_max_diff") is not None:
            yield bound(
                "journee.gpu_parity",
                "Journée Wigley IV LHS ensemble Metal GPU vs C99 parity",
                jr["gpu_vs_c99_max_diff"],
                "<=",
                1e-8,
                ref=REF_ANALYTIC,
                vv=VV_CODE,
                solver="strip",
                target_source="vv_uq_ensemble.py",
            )
        outs = jr.get("outputs") or {}
        for qk, label, tol, tsrc in (
            ("heave_rao", "Journée Wigley IV (λ/L = 1.25) LHS ensemble mean heave RAO", s1["wigley_journee_rao_rel"], "future_phase_gates.S1_seakeeping.wigley_journee_rao_rel"),
            ("pitch_rao", "Journée Wigley IV (λ/L = 1.25) LHS ensemble mean pitch RAO", s1["wigley_journee_rao_rel"], "future_phase_gates.S1_seakeeping.wigley_journee_rao_rel"),
            ("sigma_aw", "Journée Wigley IV (λ/L = 1.25) LHS ensemble mean σ_aw", s1["wigley_journee_added_res_rel"], "future_phase_gates.S1_seakeeping.wigley_journee_added_res_rel"),
        ):
            qo = outs.get(qk)
            if not qo or "validation" not in qo:
                continue
            v = qo["validation"]
            yield rel(
                f"journee.{qk}",
                label,
                v["ens_mean"],
                v["efd"],
                tol,
                solver="strip",
                val_tier=VAL_TIER_BENCHMARK,
                val_split=SPLIT_BLIND,
                e1_uncert=v.get("e1_rel"),
                uq_input_ci=v.get("uq_input_rel"),
                target_source=tsrc,
            )
            yield info(
                f"journee.{qk}.uval_ratio",
                f"Journée Wigley IV {qk} standardized discrepancy |E| / U_val (model-form E2 diagnostic)",
                v["abs_err_over_u_val"],
                ref=REF_EFD,
                vv=VV_VALIDATION,
                solver="strip",
                val_tier=VAL_TIER_BENCHMARK,
                val_split=SPLIT_BLIND,
            )


# ---------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------

_HULL_BRICKS = ("series60_cb060", "dsyhs_sysser01", "kcs", "dtc", "kvlcc2", "fridsma_a")

SUITES: tuple[Suite, ...] = (
    # --- Rung 1: hydrostatics ---------------------------------------------------------------
    Suite(
        "m1",
        "M1 closed-mesh SE(3) hydrostatics gates",
        "hydro",
        "run_validation.py",
        no_metal_args=("--backend", "c"),
        tier="fast",
        vv=VV_CODE,
        rust_suite="m1",
    ),
    Suite(
        "lit_potential",
        "Literature pass 1: hydrostatics and nonlinear potential flow vs towing tanks",
        "multi",
        "validate_literature_suite.py",
        args=("--only", "hydro,hullwave", "--backend", "metal"),
        json_flag="--json-out",
        bricks=("series60_cb060", "dsyhs_sysser01", "jbc", "athena_5365", "dtmb5415", "wigley_kajitani", "npl4b"),
        extract=lit_potential,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_CALIBRATION,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_FOILING, APP_MONOHULL, APP_PROPULSION),
    ),
    Suite(
        "hummingbird",
        "Hummingbird (NACRA F18) vs OpenFOAM v2512 (cross-code verification)",
        "multi",
        "validate_hummingbird.py",
        args=("--all", "--backend", "metal"),
        json_flag="--json-out",
        bricks=("hummingbird",),
        extract=hummingbird,
        vv=VV_CODE,
    ),
    # --- Rung 2: nonlinear potential flow ---------------------------------------------------
    Suite("hullwave_m1", "M1 cut-cell Laplace solve", "hullwave", "validate_hullwave_m1.py", vv=VV_CODE),
    Suite("hullwave_rk4", "M2-M3 RK4 free surface and forces", "hullwave", "validate_hullwave_rk4.py", vv=VV_CODE),
    Suite("hullwave_coupled", "M3 coupled 6-DOF acceleration potential", "hullwave", "validate_hullwave_coupled.py", vv=VV_CODE),
    Suite("hullwave_steady", "M4 direct steady solve", "hullwave", "validate_hullwave_steady.py", vv=VV_CODE),
    Suite(
        "hullwave_surface",
        "M6 clipped-surface quadrature, WLS and wet-to-dry transom",
        "hullwave",
        "validate_hullwave_surface.py",
        json_flag="--json-out",
        extract=hullwave_surface,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_CALIBRATION,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_FOILING, APP_MONOHULL),
    ),
    Suite("hullwave_vlm", "M7 vortex-lattice foils", "hullwave", "validate_hullwave_vlm.py", tier="fast", no_metal_args=(), vv=VV_CODE, rust_suite="hullwave_vlm"),
    Suite(
        "hullwave_seakeeping",
        "M8 seakeeping: GZ, roll decay, oblique and irregular seas",
        "hullwave",
        "validate_hullwave_seakeeping.py",
        timeout_s=6 * 3600,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_SUBSYSTEM,
        val_split=SPLIT_CALIBRATION,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_FOILING, APP_MONOHULL),
    ),
    Suite(
        "hullwave_cad_seakeeping",
        "M8 CAD hulls: KCS Case 2.10, DTMB 5512 roll decay, DTMB 5415 oblique",
        "hullwave",
        "validate_hullwave_cad_seakeeping.py",
        result_path="validation/results/hullwave_m8_cad_seakeeping_efd.json",
        bricks=("kcs", "dtmb5415"),
        extract=hullwave_cad_seakeeping,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_BLIND,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_MONOHULL,),
    ),
    Suite(
        "hullwave_foiling_efd",
        "Wadlin 1955 submerged foil and 2026 catamaran Hull Vane",
        "hullwave",
        "validate_hullwave_foiling_efd.py",
        json_flag="--json-out",
        extract=hullwave_foiling_efd,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_SUBSYSTEM,
        val_split=SPLIT_BLIND,
        measurement_level=MEAS_L2_COMPONENT,
        applications=(APP_FOILING,),
    ),
    Suite(
        "roll_hulme",
        "Hulme hemisphere radiation, DTMB 5512 roll damping, DSYHS added resistance",
        "hullwave",
        "validate_roll_damping_and_hulme.py",
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_CALIBRATION,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_MONOHULL,),
    ),
    Suite("hullwave_grad", "`@grad` steady wave drag vs finite differences", "hw_ad", "validate_hullwave_grad.py", tier="fast", no_metal_args=(), vv=VV_CODE, rust_suite="hullwave_grad"),
    Suite("hullwave_grad_td", "`@grad` time-domain 6-DOF cut-cell seakeeping vs buoyancy, decay, RAOs, and finite differences", "hw_ad", "validate_hullwave_grad_td.py", tier="fast", no_metal_args=(), vv=VV_CODE),
    Suite("hullwave_vlm_grad", "`@grad` vortex-lattice foil optimization", "hw_ad", "validate_hullwave_vlm_grad.py", tier="fast", no_metal_args=(), vv=VV_CODE, rust_suite="hullwave_vlm_grad"),
    # --- Propulsion, strip theory, geometry -------------------------------------------------
    Suite(
        "self_propulsion",
        "JBC Case 1.5a self-propulsion point and actuator disk",
        "prop",
        "validate_self_propulsion.py",
        args=("--bench-gpu",),
        no_metal_args=(),
        result_path="validation/results/self_propulsion_lamp.json",
        tier="fast",
        extract=self_propulsion,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_SUBSYSTEM,
        val_split=SPLIT_BLIND,
        measurement_level=MEAS_L2_COMPONENT,
        applications=(APP_PROPULSION,),
        rust_suite="self_propulsion",
    ),
    Suite(
        "strip",
        "6-DOF strip theory vs Journée Wigley IV and ITTC S-175",
        "strip",
        "validate_seakeeping_strip.py",
        args=("--bench-gpu",),
        no_metal_args=(),
        result_path="validation/results/seakeeping_strip_validation.json",
        tier="fast",
        extract=strip,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_BLIND,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_MONOHULL,),
        rust_suite="strip",
    ),
    Suite("hull_cad", "Variational B-spline hull CAD and GPU SDF bake", "geometry", "validate_hull_cad.py", args=("--bench-gpu",), no_metal_args=(), tier="fast", vv=VV_CODE, rust_suite="hull_cad"),
    Suite("prop_cad", "Propeller CAD fit and GPU mesh-to-SDF bake", "geometry", "validate_prop_cad_and_sdf_bake.py", args=("--bench-gpu",), no_metal_args=(), tier="fast", vv=VV_CODE, rust_suite="prop_cad"),
    # --- Rung 3: single-phase and advection testbeds ----------------------------------------
    Suite(
        "vof_swirl",
        "LeVeque 3D swirl advection, 64-128 cubed",
        "vof",
        "run_vof_convergence.py",
        result_path="lam_vof/convergence_results.json",
        extract=vof_swirl_with_e4,
        vv=VV_CODE,
    ),
    Suite(
        "les_tgv",
        "Taylor-Green vortex Re=1600 vs spectral DNS",
        "les",
        "run_les_taylor_green.py",
        result_path="lam_les/tgv_validation_results.json",
        extract=les_tgv_with_e4,
        vv=VV_CODE,
    ),
    Suite("les_tandem", "Tandem foil tip-vortex wake", "les", "run_les_tandem_wake.py", result_path="lam_les/tandem_wake_results.json", vv=VV_CODE),
    Suite("lbm_sdf", "LBM on SDF cut cells: sphere drag, H105 foil", "les", "validate_lbm_sdf.py", vv=VV_CODE),
    # --- Rung 4: two-phase viscous ----------------------------------------------------------
    Suite(
        "interfoam_les",
        "Stokes wave retention and SPHERIC Test 2 / MARIN dam break",
        "interfoam",
        "run_interfoam_les_validation.py",
        args=("--suite", "all", "--include-plic"),
        result_path="lam_interfoam/les_validation_results.json",
        extract=_legacy("interfoam", _interfoam_ref, "interfoam"),
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_CALIBRATION,
        measurement_level=MEAS_L3_SURFACE_WAVE,
        applications=(APP_MONOHULL,),
    ),
    Suite(
        "interfoam_dambreak",
        "Dam break with column vs Martin and Moyce",
        "interfoam",
        "run_interfoam_dambreak.py",
        result_path="lam_interfoam/dambreak_results.json",
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_UNIT,
        val_split=SPLIT_BLIND,
        measurement_level=MEAS_L3_SURFACE_WAVE,
        applications=(APP_MONOHULL,),
    ),
    Suite("interfoam_sdf", "SDF cut-cell pipeline: buoyancy, Wigley drag, H105 foil", "interfoam", "validate_interfoam_sdf.py", args=("--strict",), vv=VV_CODE),
    Suite("sdf_grid", "SDF grid-convergence studies A-F", "interfoam", "validate_sdf_grid_convergence.py", args=("--strict",), vv=VV_SOLUTION, extra_sources=("lam_les",)),
    Suite(
        "u1_foil",
        "U1 viscous hydrofoils: NACA 0012/2412, Helmbold wings, submerged foil",
        "interfoam",
        "validate_viscous_hydrofoil.py",
        args=("--mode", "all", "--strict"),
        json_flag="--json-out",
        extract=u1_foil,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_UNIT,
        val_split=SPLIT_CALIBRATION,
        measurement_level=MEAS_L2_COMPONENT,
        applications=(APP_FOILING, APP_MONOHULL, APP_PROPULSION),
    ),
    Suite(
        "kw_sst",
        "k-omega SST: parity, 60 s irregular sea, foils, HB-5, DTMB 5415",
        "interfoam",
        "validate_kw_sst.py",
        json_flag="--json-out",
        bricks=("hummingbird", "dtmb5415"),
        extract=kw_sst,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_CALIBRATION,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_FOILING, APP_MONOHULL),
        extra_sources=("lam_seakeeping",),
    ),
    Suite("cavitation", "Schnerr-Sauer cavitation on NACA 0015", "interfoam", "validate_cavitation.py", json_flag="--json-out", extract=cavitation, vv=VV_CODE),
    Suite(
        "high_speed_cfl",
        "Adaptive-CFL stepping at 10-15 m/s",
        "interfoam",
        "validate_high_speed_cfl.py",
        bricks=("hummingbird", "usna_n15"),
        vv=VV_CODE,
        role=ROLE_REGRESSION,
        extra_sources=("lam_seakeeping",),
    ),
    Suite(
        "lit_viscous",
        "Literature pass 1: SUBOFF, six ship hulls, wet-to-dry transoms, Wadlin foil, KCS / S-175 / Fridsma in waves",
        "multi",
        "validate_literature_viscous.py",
        args=("--only", "suboff,interfoam,wet_transom,wadlin,seakeeping"),
        json_flag="--json-out",
        bricks=(*_HULL_BRICKS, "athena_5365", "npl4b", "dtmb5415", "s175"),
        extract=lit_viscous,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_BLIND,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_FOILING, APP_MONOHULL, APP_PROPULSION),
    ),
    Suite(
        "lit_pass2",
        "Literature pass 2: wings and rudders, SWATH, roll decay and drift, planing",
        "multi",
        "validate_literature_pass2.py",
        json_flag="--json-out",
        bricks=("glasgow_swath1", "glasgow_swath3", "dtmb5415", "onrt_5613", "dtmb_series62_4667", "usna_n15"),
        extract=lit_pass2,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_BLIND,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_FOILING, APP_MONOHULL, APP_PROPULSION),
    ),
    Suite(
        "stretched_grid",
        "Stretched grids: C99/Metal parity, hydrostatics, SUBOFF drag, Series 62 in deep water",
        "multi",
        "validate_stretched_grid.py",
        json_flag="--json-out",
        bricks=("dtmb_series62_4667",),
        extract=stretched_grid,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_BLIND,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_MONOHULL, APP_PROPULSION),
    ),
    Suite(
        "local_fields",
        "Local surface Cp(x), wall shear Cf(x), stern wake u/U0 & pressure/friction drag splits",
        "interfoam",
        "validate_local_fields.py",
        json_flag="--json-out",
        bricks=("kcs",),
        extract=local_fields,
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_BLIND,
        measurement_level=MEAS_L3_SURFACE_WAVE,
        applications=(APP_FOILING, APP_MONOHULL, APP_PROPULSION),
    ),
    # --- Rung 5: two-phase 6-DOF ------------------------------------------------------------
    Suite(
        "journee",
        "Journée 1992 Wigley IV head waves, deep water, dx = 3.75 cm",
        "seakeeping",
        "validate_seakeeping_journee.py",
        args=("--strict",),
        result_path="lam_seakeeping/journee_efd_results.json",
        extract=_legacy("journee_efd", lambda _l: REF_EFD, "journee"),
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_CALIBRATION,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_MONOHULL,),
    ),
    Suite(
        "seakeeping_waves",
        "Hydrostatics, roll decay and coarse Wigley IV sweep vs strip theory",
        "seakeeping",
        "run_seakeeping_waves.py",
        args=("--run-gpu",),
        result_path="lam_seakeeping/seakeeping_results.json",
        extract=_legacy("seakeeping", _seakeeping_ref, "seakeeping"),
        vv=VV_CODE,
    ),
    Suite(
        "irregular_head",
        "JONSWAP head sea, 60 s",
        "seakeeping",
        "run_seakeeping_irregular.py",
        args=("--tank", "head"),
        result_path="lam_seakeeping/irregular_results.json",
        extract=irregular_head,
        vv=VV_CODE,
    ),
    Suite(
        "irregular_basin",
        "JONSWAP oblique and short-crested seas, 4-wall basin",
        "seakeeping",
        "run_seakeeping_irregular.py",
        args=("--tank", "basin"),
        result_path="lam_seakeeping/irregular_basin_results.json",
        extract=irregular_basin,
        vv=VV_CODE,
    ),
    Suite(
        "mms_consistency",
        "Method of Manufactured Solutions (MMS) and BC/symmetry/domain/shift consistency for interfoam and hullwave",
        "multi",
        "validate_mms_and_consistency.py",
        args=("--backend", "c"),
        no_metal_args=("--backend", "c"),
        json_flag="--json-out",
        tier="fast",
        vv=VV_CODE,
        extract=mms_consistency,
        rust_suite="mms_consistency",
    ),
    # --- Formal Solution Verification (Oberkampf & Trucano 2002 §3.3.3) --------------------
    Suite(
        "solution_verification",
        "Formal 3-grid solution verification (p~, mixed extrapolation, Roache GCI E4, iterative & temporal sensitivity)",
        "multi",
        "validate_solution_verification.py",
        args=("--backend", "c"),
        no_metal_args=("--backend", "c"),
        json_flag="--json-out",
        tier="fast",
        vv=VV_SOLUTION,
        extract=solution_verification,
        rust_suite="solution_verification",
    ),
    # --- Experimental Uncertainty (E1) & Input UQ Ensembles (Oberkampf & Trucano §§4.4–4.7) -
    Suite(
        "uq_ensemble",
        "Input UQ LHS ensembles & @grad sensitivity ranking against E1 (JBC self-propulsion, Journée Wigley IV strip)",
        "multi",
        "vv_uq_ensemble.py",
        args=("--backend", "metal", "--samples", "64"),
        no_metal_args=("--backend", "c", "--samples", "64"),
        json_flag="--json-out",
        tier="fast",
        vv=VV_VALIDATION,
        val_tier=VAL_TIER_BENCHMARK,
        val_split=SPLIT_BLIND,
        measurement_level=MEAS_L1_GLOBAL,
        applications=(APP_MONOHULL, APP_PROPULSION),
        extract=uq_ensemble,
        extra_sources=("lam_hullwave/self_propulsion.lay", "lam_seakeeping/seakeeping_strip.lay"),
    ),
)

# Runners deliberately left out, with the reason. `scorecard.py check` reads this.
EXCLUDED: dict[str, str] = {
    "validate_kelvin_wake.py": "archived solver (archive/lam_kochin)",
    "validate_rankine_m2.py": "archived solver (archive/lam_rankine)",
    "validate_wave_ib.py": "archived solver (archive/lam_wave_ib)",
    "run_urans_hydrofoil.py": "archived solver (archive/lam_urans)",
    "run_interfoam_marin.py": "MARIN is scored from run_interfoam_les_validation.py; this is its high-resolution profiling driver",
    "run_interfoam_ventilation.py": "throughput showcase with no reference data",
    "validate_vlm_unsteady.py": "standalone Newman/Theodorsen/Sears verification for unsteady VLM hydrofoil coupling",
    "validate_hullwave_stokes2.py": "standalone analytical & steep-wave verification for Stokes-2 + Wheeler wave kinematics",
    "validate_apg_wall_law.py": "unit/verification suite for Townsend/Mellor/Stratford APG wall-law & stretched SST Newton's 3rd law (no EFD scorecard entry)",
    "validate_transition_flatplate.py": "standalone zero-ULP, Newton 3rd law & Blasius-to-turbulent verification for wall transition",
    "validate_stretched_cavitation.py": "standalone 0-ULP, uniform-limit & 4:1 stretched-grid verification for Schnerr-Sauer cavitation",
    "validate_surface_tension.py": "standalone analytical & multi-step verification for balanced-force CSF surface tension",
    "validate_stretched_surface_tension.py": "standalone C99 unit/physics verification suite for opt-in stretched-grid balanced-force CSF surface tension",
}


def by_id() -> dict[str, Suite]:
    return {s.id: s for s in SUITES}
