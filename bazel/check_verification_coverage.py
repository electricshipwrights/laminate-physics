#!/usr/bin/env python3
"""
V&V [A4] (Issue #237): Automated Code-Verification SQE Coverage Matrix & Spec Auditor.

Maps every active (non-archived, non-superseded) Laminate `.lay` kernel and active solver
pipeline/option combination to its verification evidence:
  1. Primal VM + C99 golden fixtures (`problems*.json`, tested on every PR in CI `check-primal`)
  2. `@grad` FD + VJP parity CI coverage (`ci.yml` grad matrix / `seakeeping-revolve-grad`)
  3. Hardware / precision parity (C99 vs Metal, `c-emu` F32, or `@grad` FD/VJP)
  4. Fast regression-stability tests (`problems*.json`, `scripts/test_*.py`, `crates/` tests)
  5. Algorithm-verification suites (`VV_CODE` / `VV_SOLUTION` in `scripts/scorecard_suites.py`
     and frozen strong-sense benchmark specs in `validation/verification/specs.json`)

Also audits:
  - Every `SUPERSEDED_KERNELS` entry still exists in an active `.lay` corpus (no stale names).
  - Every active kernel has automated test coverage OR is explicitly listed in the auditable,
    monotonically-shrinking `KNOWN_COVERAGE_GAPS` allowlist (CI fails if an unlisted gap appears
    OR if a listed gap is now covered).
  - Every `@grad` kernel has CI `@grad` test coverage.
  - Every active solver pipeline / option combination declared in `ACTIVE_PIPELINES` references
    real active kernels and existing test/verification scripts.
  - `validation/verification/specs.json` conforms to the Oberkampf & Trucano (2002, §3.4.3)
    strong-sense verification benchmark schema and binds only to real active kernels, scripts,
    and registered scorecard suites.

Pure Python standard library; runs in <1 s inside or outside Bazel runfiles with no GPU/compiler.

Usage:
  python3 bazel/check_verification_coverage.py                  # CI gate (exit 0/1)
  python3 bazel/check_verification_coverage.py --report         # Print full coverage matrix
  python3 bazel/check_verification_coverage.py --json-out PATH  # Write structured JSON report
"""
from __future__ import annotations

import argparse
import ast
import glob
import importlib.util
import json
import math
import os
import re
import sys
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_KERNEL_DEF_RE = re.compile(r"\bkernel\s+def\s+(\w+)")
_GRAD_KERNEL_DEF_RE = re.compile(r"@grad\b(?:\s*\([^)]*\))?(?:\s+@\w+(?:\s*\([^)]*\))?)*\s+kernel\s+def\s+(\w+)")

# Superseded legacy kernels retained in active `.lay` files solely for golden parity oracles
# and legacy regression baselines (must stay aligned with AGENTS.md "Superseded Internal Kernels").
SUPERSEDED_KERNELS: dict[str, str] = {
    "if4_prgh_poisson": "Heavy-Ball Jacobi Poisson parity oracle (superseded by if4_prgh_mg / if4_prgh_poisson_pcg)",
    "if4_sdf_prgh_poisson": "Heavy-Ball Jacobi Poisson parity oracle (superseded by if4_sdf_prgh_mg / if4_sdf_prgh_poisson_pcg)",
    "sk4_prgh_poisson": "Heavy-Ball Jacobi Poisson parity oracle (superseded by sk4_prgh_mg / sk4_prgh_poisson_pcg)",
    "if1a_cicsam_limiters": "Split-step CICSAM-MULES baseline (superseded by if1_plic_advect / if5_vof_vel_step)",
    "if1b_cicsam_advance": "Split-step CICSAM-MULES baseline (superseded by if1_plic_advect / if5_vof_vel_step)",
    "if1a_sdf_cicsam_limiters": "Split-step CICSAM-MULES baseline (superseded by if5_sdf_plic_vof_vel_step / if5_sdf_vof_vel_step)",
    "if1b_sdf_cicsam_advance": "Split-step CICSAM-MULES baseline (superseded by if5_sdf_plic_vof_vel_step / if5_sdf_vof_vel_step)",
    "sk1a_cicsam_limiters": "Split-step CICSAM-MULES baseline (superseded by sk1_plic_advect / sk5_vof_vel_step)",
    "sk1b_cicsam_advance": "Split-step CICSAM-MULES baseline (superseded by sk1_plic_advect / sk5_vof_vel_step)",
    "vof1_mules_limiters": "Legacy algebraic MULES testbed (superseded by vof4_plic_xyz + vof4_plic_zyx)",
    "vof2_mules_advance": "Legacy algebraic MULES testbed (superseded by vof4_plic_xyz + vof4_plic_zyx)",
    "sk0_sdf_brick_hull": "Format-v1 single-level dense SDF brick init (superseded by sk0_sdf_two_level_hull)",
    "sk0_sdf_brick_craft": "Format-v1 single-level dense SDF brick init (superseded by sk0_sdf_two_level_craft)",
}

# Explicit, auditable allowlist of active kernels that currently lack automated golden/unit test
# coverage. CI fails if any UNLISTED active kernel lacks coverage OR if a listed kernel gains
# coverage (forcing this allowlist to shrink monotonically as gaps are closed).
KNOWN_COVERAGE_GAPS: dict[str, str] = {
    "render_sdf_craft": "Visualization-only raymarch kernel in lam_sdf_brick/sdf_raymarch.lay; no problems.json or Rust unit test yet (covered by sdf_raymarch.guide.md)",
    "render_two_level_craft": "Visualization-only raymarch kernel in lam_sdf_brick/sdf_raymarch.lay; no problems.json or Rust unit test yet (covered by sdf_raymarch.guide.md)",
}

# Explicit, auditable allowlist of active `@grad` kernels not yet executed in Linux CI `@grad` jobs.
# CI fails if any UNLISTED `@grad` kernel lacks CI `@grad` coverage OR if a listed kernel gains it.
KNOWN_GRAD_CI_GAPS: dict[str, str] = {
    "sk_evolve_two_level_6dof_f64": "seakeeping_fsi_grad_grad_test is local_only in Bazel; CI seakeeping-revolve-grad (test_seakeeping_revolve_f32.py) only exercises sk_evolve_two_level_fsi_{f64,f32} so far",
    "sk_evolve_two_level_6dof_f32": "seakeeping_fsi_grad_grad_test is local_only in Bazel; CI seakeeping-revolve-grad (test_seakeeping_revolve_f32.py) only exercises sk_evolve_two_level_fsi_{f64,f32} so far",
}

# Active solver pipeline / feature-option combinations that must stay covered by active kernels
# and verification/regression scripts (Oberkampf & Trucano 2002 §3.4.2 option-interaction coverage).
@dataclass(frozen=True)
class PipelineCombo:
    id: str
    solver: str
    description: str
    required_kernels: tuple[str, ...]
    verification_scripts: tuple[str, ...]
    regression_tests: tuple[str, ...] = ()


ACTIVE_PIPELINES: tuple[PipelineCombo, ...] = (
    PipelineCombo(
        "interfoam_uniform_sst_plic_mg",
        "lam_interfoam",
        "Uniform SDF cut-cell + k-omega SST + MYC-PLIC + Exact-Galerkin MG / MG-PCG",
        ("if0_sdf_two_level_geom", "if2_sdf_mom_sst_predict", "if3_sdf_prgh_rhs_init", "if4_sdf_prgh_mg", "if4_sdf_prgh_poisson_pcg", "if5_sdf_plic_vof_vel_step", "if6_sdf_two_phase_forces"),
        ("scripts/validate_kw_sst.py", "scripts/validate_mms_and_consistency.py", "scripts/validate_solution_verification.py"),
        ("lam_interfoam/problems.json",),
    ),
    PipelineCombo(
        "interfoam_stretched_sst_plic_mg",
        "lam_interfoam",
        "Rectilinear stretched SDF + k-omega SST + MYC-PLIC + MG / MG-PCG",
        ("if0_sdf_stretched_two_level_geom", "if2_sdf_stretched_mom_sst_predict", "if1_sdf_stretched_plic_advect", "if3_sdf_stretched_prgh_rhs_init", "if4_sdf_stretched_prgh_mg", "if4_sdf_stretched_prgh_poisson_pcg", "if5_sdf_stretched_vel_correct", "if6_sdf_stretched_two_phase_forces"),
        ("scripts/validate_stretched_grid.py", "scripts/validate_mms_and_consistency.py"),
        ("lam_interfoam/problems.json",),
    ),
    PipelineCombo(
        "interfoam_cavitation_sst_mg",
        "lam_interfoam",
        "Two-phase Schnerr-Sauer cavitation with k-omega SST / LES and MG / MG-PCG",
        ("if2_sdf_mom_sst_cav_predict", "if2_sdf_mom_les_cav_predict", "if4_sdf_prgh_mg_cav", "if4_sdf_prgh_poisson_pcg_cav", "if5_sdf_cav_vof_vel_step"),
        ("scripts/validate_cavitation.py",),
        ("lam_interfoam/problems.json",),
    ),
    PipelineCombo(
        "interfoam_adaptive_cfl",
        "lam_interfoam",
        "High-speed adaptive-CFL stepping diagnostics (uniform & SDF)",
        ("if6_cfl_diag", "if6_sdf_cfl_diag"),
        ("scripts/validate_high_speed_cfl.py",),
        ("lam_interfoam/problems.json",),
    ),
    PipelineCombo(
        "seakeeping_uniform_sst_plic_6dof",
        "lam_seakeeping",
        "Uniform two-phase 6-DOF seakeeping with k-omega SST + MYC-PLIC + MG / MG-PCG",
        ("sk0_sdf_two_level_craft", "sk1_plic_advect", "sk2_mom_sst_predict", "sk3_prgh_rhs_init", "sk4_prgh_mg", "sk4_prgh_poisson_pcg", "sk5_vel_correct", "sk6_forces_moments"),
        ("scripts/validate_seakeeping_journee.py", "scripts/validate_seakeeping_6dof.py", "scripts/validate_solution_verification.py"),
        ("lam_seakeeping/problems.json",),
    ),
    PipelineCombo(
        "seakeeping_stretched_hybrid_sst_plic",
        "lam_seakeeping",
        "Rectilinear stretched two-phase 6-DOF seakeeping (SST + PLIC + hybrid GCIBM)",
        ("sk0_sdf_stretched_two_level_hull", "sk1_stretched_plic_advect", "sk2_stretched_mom_sst_predict", "sk2_stretched_mom_sst_hybrid_predict", "sk3_stretched_prgh_rhs_init", "sk4_stretched_prgh_mg", "sk4_stretched_prgh_poisson_pcg", "sk5_stretched_vel_correct", "sk6_stretched_forces_moments", "sk6_stretched_forces_moments_hybrid"),
        ("scripts/validate_stretched_grid.py",),
        ("lam_seakeeping/problems.json",),
    ),
    PipelineCombo(
        "seakeeping_fsi_grad_revolve",
        "lam_seakeeping",
        "Differentiable 2-phase 6-DOF FSI rollout with Revolve checkpointing (@grad)",
        ("sk_evolve_two_level_fsi_f64", "sk_evolve_two_level_fsi_f32", "sk_evolve_two_level_6dof_f64", "sk_evolve_two_level_6dof_f32"),
        ("scripts/validate_seakeeping_fsi.py",),
        ("lam_seakeeping/problems_fsi_grad.json", "scripts/test_seakeeping_revolve_f32.py"),
    ),
    PipelineCombo(
        "seakeeping_strip_grad",
        "lam_seakeeping",
        "6-DOF frequency-domain strip theory & JONSWAP spectral response (@grad)",
        ("strip_hydrostatics_f64", "strip_rao_6dof_f64", "strip_jonswap_grid_f64", "strip_spectral_response_f64"),
        ("scripts/validate_seakeeping_strip.py",),
        ("lam_seakeeping/problems_strip.json",),
    ),
    PipelineCombo(
        "hullwave_nonlinear_6dof_wls_dry_transom",
        "lam_hullwave",
        "3D nonlinear sigma-grid potential flow, RK4 free surface, clipped surface WLS, dry-transom BC, 6-DOF",
        ("hw1_cutcell_assemble_f64", "hw1_cutcell_solve_f64", "hw_fs_rhs_f64", "hw_surf_clip_f64", "hw_wls_eval_f64", "hw_surf_forces_f64", "hw1_cutcell_modal_rhs_f64"),
        ("scripts/validate_hullwave_m1.py", "scripts/validate_hullwave_rk4.py", "scripts/validate_hullwave_coupled.py", "scripts/validate_hullwave_surface.py", "scripts/validate_mms_and_consistency.py"),
        ("lam_hullwave/problems.json", "lam_hullwave/problems_rk4.json", "lam_hullwave/problems_coupled.json", "lam_hullwave/problems_surface.json"),
    ),
    PipelineCombo(
        "hullwave_vlm_and_grad",
        "lam_hullwave",
        "Lifting vortex-lattice hydrofoils (forward & @grad multi-foil optimization)",
        ("hw_vlm_solve_gamma_f64", "hw_vlm_forces_f64", "hw_vlm_grad_steady_forces_f64", "hw_vlm_grad_multifoil_f64"),
        ("scripts/validate_hullwave_vlm.py", "scripts/validate_hullwave_vlm_grad.py"),
        ("lam_hullwave/problems_vlm.json", "lam_hullwave/problems_vlm_grad.json"),
    ),
    PipelineCombo(
        "hullwave_steady_2dof_foiling_grad",
        "lam_hullwave",
        "Differentiable steady wave drag, 2-DOF trim/transom, and foiling craft (@grad)",
        ("hw_grad_steady_wave_drag_f64", "hw_grad_steady_2dof_wave_drag_f64", "hw_grad_steady_2dof_transom_drag_f64", "hw_grad_steady_2dof_foiling_drag_f64"),
        ("scripts/validate_hullwave_grad.py",),
        ("lam_hullwave/problems_grad.json", "lam_hullwave/problems_grad_2dof.json", "lam_hullwave/problems_grad_foiling.json"),
    ),
    PipelineCombo(
        "hullwave_prop_and_self_propulsion_grad",
        "lam_hullwave",
        "Propeller CAD/VLM (@grad) and coupled actuator-disk self-propulsion governor (@grad)",
        ("prop_cad_bspline_fit_f64", "prop_vlm_eval_f64", "sp_operating_point_f64", "sp_disk_sample_f64", "sp_disk_inject_f64", "sp_coupled_governor_step_f64"),
        ("scripts/validate_prop_cad_and_sdf_bake.py", "scripts/validate_self_propulsion.py"),
        ("lam_hullwave/problems_prop_cad.json", "lam_hullwave/problems_prop_grad.json", "lam_hullwave/problems_self_propulsion.json"),
    ),
    PipelineCombo(
        "les_periodic_and_sdf_cutcell",
        "lam_les",
        "Single-phase HRR-D3Q19 Vreman/WALE LES (periodic TGV & SDF cut-cell wakes)",
        ("les4_d3q19_les_step", "les5_flow_diagnostics", "les0_sdf_two_level_geom", "les4_sdf_d3q19_les_step", "les5_sdf_diagnostics"),
        ("scripts/run_les_taylor_green.py", "scripts/validate_lbm_sdf.py", "scripts/validate_solution_verification.py"),
        ("lam_les/problems.json",),
    ),
    PipelineCombo(
        "vof_myc_plic_and_grad",
        "lam_vof",
        "3D Geometric MYC-PLIC + Weymouth-Yue Strang advection & differentiable 2-level VOF (@grad)",
        ("vof4_plic_xyz", "vof4_plic_zyx", "vof3_evolve_two_level_f64"),
        ("scripts/run_vof_convergence.py", "scripts/validate_seakeeping_fsi.py"),
        ("lam_vof/problems.json",),
    ),
    PipelineCombo(
        "hydro_cad_and_roll_opt_grad",
        "lam_hydro",
        "Hydrostatics/GZ, variational B-spline hull CAD, and @grad roll-damping co-design",
        ("m1_hull_hydro_bml", "g5_batch_2dof_eq", "hull_vbs_solve_f64", "hull_vbs_eval_f64", "hull_vbs_roll_hydro_f64"),
        ("scripts/run_validation.py", "scripts/validate_hull_cad.py"),
        ("lam_hydro/problems.json", "lam_hydro/problems_hull_cad.json", "lam_hydro/problems_hull_roll_opt.json", "scripts/test_hydro_p1_9.py"),
    ),
    PipelineCombo(
        "kochin_froude_and_ad",
        "lam_kochin",
        "Thin-ship Kochin wave resistance, Kelvin wake, Katz-Plotkin/Froude BEM & reverse @grad",
        ("k1_quad_gauss9", "k3_kochin_spectrum", "k4_wave_resistance", "k5_kelvin_wake", "f2_katz_plotkin_4img", "f7_quad_1img", "kochinMeshRw"),
        ("scripts/run_validation.py", "scripts/validate_kelvin_wake.py"),
        ("lam_kochin/problems.json", "lam_froude/problems.json", "lam_ad/problems.json"),
    ),
)

_REQUIRED_SPEC_FIELDS = (
    "id",
    "title",
    "vv_category",
    "test_role",
    "kernels",
    "runner",
    "scorecard_suite",
    "reference_type",
    "reference_citation",
    "frozen_inputs",
    "norm_and_comparison_rule",
    "acceptance_criteria",
    "parity_gates",
)
_VALID_SPEC_VV = {"code_verification", "solution_verification"}
_VALID_SPEC_ROLES = {"algorithm_verification", "regression_stability"}
_VALID_REF_TYPES = {
    "exact_analytic",
    "semi_analytic_table",
    "spectral_dns",
    "manufactured_solution",
    "self_consistency",
    "grid_convergence",
}
_VALID_OPS = {"<=", ">=", "=="}


def strip_comments(src: str) -> str:
    return _LINE_COMMENT_RE.sub("", _BLOCK_COMMENT_RE.sub("", src))


def _read_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def parse_build_corpora(build_path: str) -> dict[str, dict]:
    """Parse `lam_corpus(...)` calls in a `BUILD.bazel` file keyed by `lay` filename."""
    tree = ast.parse(_read_text(build_path), filename=build_path)
    corpora: dict[str, dict] = {}
    for node in tree.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        fn = node.value.func
        if not isinstance(fn, ast.Name) or fn.id != "lam_corpus":
            continue
        kw = {}
        for k in node.value.keywords:
            if k.arg is None:
                continue
            try:
                kw[k.arg] = ast.literal_eval(k.value)
            except Exception:
                pass
        lay = kw.get("lay")
        if isinstance(lay, str):
            corpora[lay] = kw
    return corpora


def load_problems_ids(problems_path: str) -> set[str]:
    if not os.path.isfile(problems_path):
        return set()
    with open(problems_path, encoding="utf-8") as f:
        data = json.load(f)
    ids: set[str] = set()
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                ids.add(item["id"])
    return ids


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DTYPE_TEMPLATE_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)_\{")
_PREFIX_TEMPLATE_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)_\{[^}]+\}([A-Za-z0-9_]+)\b")


@dataclass(frozen=True)
class IndexedText:
    idents: frozenset[str]
    dtype_stems: frozenset[str]
    prefix_pairs: frozenset[tuple[str, str]]
    raw_lower: str


def _index_text(text: str) -> IndexedText:
    return IndexedText(
        idents=frozenset(_IDENT_RE.findall(text)),
        dtype_stems=frozenset(_DTYPE_TEMPLATE_RE.findall(text)),
        prefix_pairs=frozenset(_PREFIX_TEMPLATE_RE.findall(text)),
        raw_lower=text.lower(),
    )


def _kernel_referenced(kernel: str, idx: IndexedText) -> bool:
    """Match exact kernel identifier OR Python f-string dtype/prefix stems such as
    `f"hw_fs_waterplane_fill_{dtype}"` or `f"if4_sdf_{prefix}prgh_mg"`."""
    if kernel in idx.idents:
        return True
    for suffix in ("_f32", "_f64"):
        if kernel.endswith(suffix) and kernel[: -len(suffix)] in idx.dtype_stems:
            return True
    if "_stretched_" in kernel:
        pre, post = kernel.split("_stretched_", 1)
        if (pre, post) in idx.prefix_pairs:
            return True
    return False


def _load_ci_metadata(root: str) -> tuple[set[str], set[str], bool]:
    ci_path = os.path.join(root, ".github", "workflows", "ci.yml")
    if not os.path.isfile(ci_path):
        return set(), set(), False
    text = _read_text(ci_path)
    grad_targets = set(re.findall(r"^\s+target:\s*(//\S+)\s*$", text, re.M))
    c_emu_targets = set(re.findall(r"(//[A-Za-z0-9_]+:[A-Za-z0-9_]+_c_emu_test)", text))
    has_revolve_grad = "test_seakeeping_revolve_f32" in text
    return grad_targets, c_emu_targets, has_revolve_grad


def _load_script_texts(root: str) -> dict[str, IndexedText]:
    out: dict[str, IndexedText] = {}
    for path in sorted(glob.glob(os.path.join(root, "scripts", "*.py"))):
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        out[rel] = _index_text(_read_text(path))
    return out


def _load_rust_texts(root: str) -> dict[str, IndexedText]:
    """Scan the Bazel-staged `crates/lam-render` Rust sources so local and sandboxed CI runs match 1-to-1."""
    out: dict[str, IndexedText] = {}
    for pat in ("crates/lam-render/src/*.rs", "crates/lam-render/tests/*.rs"):
        for path in sorted(glob.glob(os.path.join(root, pat))):
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            out[rel] = _index_text(_read_text(path))
    return out


def _load_scorecard_registry(root: str):
    mod_name = "_vv_cov_scorecard_suites"
    mod_path = os.path.join(root, "scripts", "scorecard_suites.py")
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def _resolve_dotted_key(obj: dict, dotted: str):
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None, False
        cur = cur[part]
    return cur, True


def audit_verification_coverage(root: str = ROOT) -> tuple[dict, list[str]]:
    """Run the full SQE verification coverage and strong-sense spec audit.

    Returns `(report_dict, failures_list)`.
    """
    failures: list[str] = []
    grad_ci_targets, c_emu_ci_targets, has_revolve_grad = _load_ci_metadata(root)
    script_texts = _load_script_texts(root)
    rust_texts = _load_rust_texts(root)
    reg = _load_scorecard_registry(root)

    # Categorize scripts by V&V role from scorecard_suites.
    suite_by_script: dict[str, list] = {}
    for s in reg.SUITES:
        suite_by_script.setdefault(f"scripts/{s.script}", []).append(s)

    code_verif_scripts = {
        rel for rel, suites in suite_by_script.items()
        if rel in script_texts and any(s.vv in (reg.VV_CODE, reg.VV_SOLUTION) for s in suites)
    }
    emp_val_scripts = {
        rel for rel, suites in suite_by_script.items()
        if rel in script_texts and any(s.vv == reg.VV_VALIDATION for s in suites)
    }
    focused_test_scripts = {
        rel for rel in script_texts
        if os.path.basename(rel).startswith("test_") and os.path.basename(rel) != "test_verification_coverage.py"
    }
    test_or_val_scripts = {
        rel for rel in script_texts
        if os.path.basename(rel).startswith(("validate_", "run_", "test_"))
        and os.path.basename(rel) != "test_verification_coverage.py"
    }
    metal_parity_scripts = {
        rel for rel in test_or_val_scripts
        if (
            ("metal" in script_texts[rel].raw_lower and ("backend" in script_texts[rel].raw_lower or "parity" in script_texts[rel].raw_lower))
            or "mtlcreatesystemdefaultdevice" in script_texts[rel].raw_lower
        )
    }
    revolve_test_idx = script_texts.get("scripts/test_seakeeping_revolve_f32.py")

    # Discover all active `.lay` corpora and kernels under stdlib/ and lam_*/.
    pkg_dirs = [os.path.join(root, "stdlib")] + sorted(glob.glob(os.path.join(root, "lam_*")))
    pkg_dirs = [d for d in pkg_dirs if os.path.isdir(d)]

    all_kernels: dict[str, dict] = {}
    corpora_summary: list[dict] = []

    for pkg_dir in pkg_dirs:
        pkg = os.path.basename(pkg_dir)
        build_path = os.path.join(pkg_dir, "BUILD.bazel")
        corpora_meta = parse_build_corpora(build_path) if os.path.isfile(build_path) else {}

        for lay_path in sorted(glob.glob(os.path.join(pkg_dir, "*.lay"))):
            lay_name = os.path.basename(lay_path)
            clean = strip_comments(_read_text(lay_path))
            kernels = _KERNEL_DEF_RE.findall(clean)
            if not kernels:
                continue
            grad_kernels = set(_GRAD_KERNEL_DEF_RE.findall(clean))
            meta = corpora_meta.get(lay_name, {})
            corpus_name = meta.get("name", os.path.splitext(lay_name)[0])
            problems_file = meta.get("problems", "")
            problems_rel = f"{pkg}/{problems_file}" if problems_file else ""
            problems_ids = load_problems_ids(os.path.join(pkg_dir, problems_file)) if problems_file else set()

            grad_target = f"//{pkg}:{corpus_name}_grad_test"
            c_emu_target = f"//{pkg}:{corpus_name}_c_emu_test"
            corpus_in_grad_matrix = grad_target in grad_ci_targets
            corpus_has_revolve_ci = (
                pkg == "lam_seakeeping" and corpus_name == "seakeeping_fsi_grad" and has_revolve_grad and revolve_test_idx is not None
            )
            corpus_has_c_emu_ci = c_emu_target in c_emu_ci_targets

            corpora_summary.append({
                "corpus": f"{pkg}/{lay_name}",
                "target": f"//{pkg}:{corpus_name}",
                "problems": problems_rel or None,
                "n_kernels": len(kernels),
                "n_grad": len(grad_kernels),
                "grad_ci": (corpus_in_grad_matrix or corpus_has_revolve_ci) if grad_kernels else None,
                "c_emu_ci": corpus_has_c_emu_ci,
            })

            for k in kernels:
                if k in all_kernels:
                    failures.append(
                        f"duplicate kernel name `{k}` in `{pkg}/{lay_name}` (already defined in `{all_kernels[k]['corpus']}`)"
                    )
                    continue
                is_grad = k in grad_kernels
                is_superseded = k in SUPERSEDED_KERNELS
                has_primal = k in problems_ids
                # `lam check -grad` only checks kernels present in `problems*.json`; Revolve CI only tests kernels referenced by test_seakeeping_revolve_f32.py.
                has_grad_ci = (
                    (not is_grad)
                    or (corpus_in_grad_matrix and has_primal)
                    or (corpus_has_revolve_ci and _kernel_referenced(k, revolve_test_idx))
                )

                ref_focused = sorted(rel for rel in focused_test_scripts if _kernel_referenced(k, script_texts[rel]))
                ref_code_verif = sorted(rel for rel in code_verif_scripts if _kernel_referenced(k, script_texts[rel]))
                ref_emp_val = sorted(rel for rel in emp_val_scripts if _kernel_referenced(k, script_texts[rel]))
                ref_rust = sorted(rel for rel, idx in rust_texts.items() if _kernel_referenced(k, idx))
                ref_metal_parity = sorted(rel for rel in metal_parity_scripts if _kernel_referenced(k, script_texts[rel]))

                has_rust_test = any("/tests/" in r or "lam-render/src/raymarch.rs" in r for r in ref_rust)
                has_regression = has_primal or bool(ref_focused) or has_rust_test
                # Note: `lam_render_test` runs CPU-only in Linux CI, so Rust render refs do not count as Metal parity.
                has_parity = bool(ref_metal_parity) or (corpus_has_c_emu_ci and has_primal) or (is_grad and has_grad_ci)
                has_algorithm_verif = bool(ref_code_verif)

                all_kernels[k] = {
                    "kernel": k,
                    "corpus": f"{pkg}/{lay_name}",
                    "package": pkg,
                    "is_grad": is_grad,
                    "superseded": is_superseded,
                    "primal_c99": has_primal,
                    "grad_ci": has_grad_ci if is_grad else None,
                    "parity": has_parity,
                    "regression_tests": has_regression,
                    "algorithm_verif": has_algorithm_verif,
                    "empirical_val": bool(ref_emp_val),
                    "focused_scripts": ref_focused,
                    "code_verif_scripts": ref_code_verif,
                    "emp_val_scripts": ref_emp_val,
                    "rust_refs": ref_rust,
                    "known_gap_reason": KNOWN_COVERAGE_GAPS.get(k),
                    "known_grad_ci_gap_reason": KNOWN_GRAD_CI_GAPS.get(k),
                }

                if not is_superseded:
                    if is_grad and not has_grad_ci:
                        if k not in KNOWN_GRAD_CI_GAPS:
                            failures.append(
                                f"@grad kernel `{k}` in `{pkg}/{lay_name}` has no CI @grad test "
                                f"(add to `{problems_rel or pkg + '/problems.json'}` + `{grad_target}` in `.github/workflows/ci.yml`, or document in KNOWN_GRAD_CI_GAPS)"
                            )
                    elif is_grad and k in KNOWN_GRAD_CI_GAPS:
                        failures.append(
                            f"@grad kernel `{k}` is listed in KNOWN_GRAD_CI_GAPS but now has CI @grad coverage; "
                            f"remove it from KNOWN_GRAD_CI_GAPS"
                        )
                    if not has_regression:
                        if k not in KNOWN_COVERAGE_GAPS:
                            failures.append(
                                f"active kernel `{k}` in `{pkg}/{lay_name}` has no automated primal/regression test "
                                f"(add to `{problems_rel or pkg + '/problems.json'}`, `scripts/test_*.py`, or document in KNOWN_COVERAGE_GAPS)"
                            )
                    elif k in KNOWN_COVERAGE_GAPS:
                        failures.append(
                            f"kernel `{k}` is listed in KNOWN_COVERAGE_GAPS but now has automated test coverage; "
                            f"remove it from KNOWN_COVERAGE_GAPS"
                        )

    # 1. Verify SUPERSEDED_KERNELS, KNOWN_COVERAGE_GAPS, and KNOWN_GRAD_CI_GAPS contain no stale/unknown names.
    for k in sorted(SUPERSEDED_KERNELS):
        if k not in all_kernels:
            failures.append(f"SUPERSEDED_KERNELS lists `{k}`, which does not exist in any active `.lay` corpus")
    for k in sorted(KNOWN_COVERAGE_GAPS):
        if k not in all_kernels:
            failures.append(f"KNOWN_COVERAGE_GAPS lists `{k}`, which does not exist in any active `.lay` corpus")
        elif k in SUPERSEDED_KERNELS:
            failures.append(f"KNOWN_COVERAGE_GAPS lists superseded kernel `{k}` (remove it)")
    for k in sorted(KNOWN_GRAD_CI_GAPS):
        if k not in all_kernels:
            failures.append(f"KNOWN_GRAD_CI_GAPS lists `{k}`, which does not exist in any active `.lay` corpus")
        elif not all_kernels[k]["is_grad"]:
            failures.append(f"KNOWN_GRAD_CI_GAPS lists non-@grad kernel `{k}` (remove it)")

    # 2. Verify ACTIVE_PIPELINES (active option/feature combinations).
    pipeline_reports: list[dict] = []
    problems_cache: dict[str, set[str]] = {}
    for p in ACTIVE_PIPELINES:
        missing_kernels = [k for k in p.required_kernels if k not in all_kernels]
        superseded_used = [k for k in p.required_kernels if k in SUPERSEDED_KERNELS]
        missing_scripts = [
            s for s in (*p.verification_scripts, *p.regression_tests)
            if not os.path.isfile(os.path.join(root, s))
        ]
        uncovered_in_pipeline: list[str] = []
        if not missing_kernels and not missing_scripts:
            for k in p.required_kernels:
                covered = False
                for s in (*p.verification_scripts, *p.regression_tests):
                    if s.endswith(".py") and s in script_texts and _kernel_referenced(k, script_texts[s]):
                        covered = True
                        break
                    if s.endswith(".json"):
                        if s not in problems_cache:
                            problems_cache[s] = load_problems_ids(os.path.join(root, s))
                        if k in problems_cache[s]:
                            covered = True
                            break
                if not covered:
                    uncovered_in_pipeline.append(k)
        for k in missing_kernels:
            failures.append(f"pipeline `{p.id}` references unknown kernel `{k}`")
        for k in superseded_used:
            failures.append(f"active pipeline `{p.id}` references superseded kernel `{k}`")
        for s in missing_scripts:
            failures.append(f"pipeline `{p.id}` references missing file `{s}`")
        for k in uncovered_in_pipeline:
            failures.append(f"pipeline `{p.id}` kernel `{k}` is not exercised by any of its declared verification/regression files")
        pipeline_reports.append({
            "id": p.id,
            "solver": p.solver,
            "description": p.description,
            "n_kernels": len(p.required_kernels),
            "verification_scripts": list(p.verification_scripts),
            "regression_tests": list(p.regression_tests),
            "ok": not (missing_kernels or superseded_used or missing_scripts or uncovered_in_pipeline),
        })

    # 3. Audit frozen strong-sense verification benchmark specs (`validation/verification/specs.json`).
    specs_rel = "validation/verification/specs.json"
    specs_path = os.path.join(root, specs_rel)
    baselines_path = os.path.join(root, "validation", "baselines.json")
    baselines_obj: dict | None = None
    if os.path.isfile(baselines_path):
        try:
            with open(baselines_path, encoding="utf-8") as f:
                baselines_obj = json.load(f)
        except Exception as exc:
            failures.append(f"Failed to parse `validation/baselines.json`: {exc}")
    specs_summary: dict = {"path": specs_rel, "n_benchmarks": 0, "spec_version": None, "ids": []}
    if not os.path.isfile(specs_path):
        failures.append(f"Missing frozen strong-sense verification specs file `{specs_rel}`")
    else:
        try:
            with open(specs_path, encoding="utf-8") as f:
                specs = json.load(f)
        except Exception as exc:
            failures.append(f"Failed to parse `{specs_rel}`: {exc}")
            specs = None
        if isinstance(specs, dict):
            if specs.get("schema") != 1:
                failures.append(f"`{specs_rel}` must have `schema == 1`")
            if not isinstance(specs.get("spec_version"), str) or not specs["spec_version"].strip():
                failures.append(f"`{specs_rel}` must have a non-empty `spec_version`")
            specs_summary["spec_version"] = specs.get("spec_version")
            benchmarks = specs.get("benchmarks")
            if not isinstance(benchmarks, list) or not benchmarks:
                failures.append(f"`{specs_rel}` must contain a non-empty `benchmarks` list")
            else:
                suite_ids = set(reg.by_id().keys())
                seen_ids: set[str] = set()
                for idx, bm in enumerate(benchmarks):
                    if not isinstance(bm, dict):
                        failures.append(f"`{specs_rel}` benchmark[{idx}] is not a JSON object")
                        continue
                    bid = bm.get("id", f"index_{idx}")
                    if bid in seen_ids:
                        failures.append(f"`{specs_rel}` has duplicate benchmark id `{bid}`")
                    seen_ids.add(bid)
                    specs_summary["ids"].append(bid)
                    for req_f in _REQUIRED_SPEC_FIELDS:
                        val = bm.get(req_f)
                        if val is None or val == "" or val == [] or val == {}:
                            failures.append(f"`{specs_rel}` benchmark `{bid}` missing or empty required field `{req_f}`")
                    if bm.get("vv_category") not in _VALID_SPEC_VV:
                        failures.append(f"`{specs_rel}` benchmark `{bid}` has invalid vv_category `{bm.get('vv_category')}`")
                    if bm.get("test_role") not in _VALID_SPEC_ROLES:
                        failures.append(f"`{specs_rel}` benchmark `{bid}` has invalid test_role `{bm.get('test_role')}`")
                    if bm.get("reference_type") not in _VALID_REF_TYPES:
                        failures.append(f"`{specs_rel}` benchmark `{bid}` has invalid reference_type `{bm.get('reference_type')}`")
                    runner = bm.get("runner", "")
                    if runner and not os.path.isfile(os.path.join(root, runner)):
                        failures.append(f"`{specs_rel}` benchmark `{bid}` references missing runner `{runner}`")
                    suite_id = bm.get("scorecard_suite", "")
                    if suite_id and suite_id not in suite_ids:
                        failures.append(f"`{specs_rel}` benchmark `{bid}` references unregistered scorecard_suite `{suite_id}`")
                    for k in bm.get("kernels") or []:
                        if k not in all_kernels:
                            failures.append(f"`{specs_rel}` benchmark `{bid}` references unknown kernel `{k}`")
                        elif k in SUPERSEDED_KERNELS:
                            failures.append(f"`{specs_rel}` benchmark `{bid}` references superseded kernel `{k}`")
                    for section_name in ("acceptance_criteria", "parity_gates"):
                        for ac in bm.get(section_name) or []:
                            if not isinstance(ac, dict):
                                failures.append(f"`{specs_rel}` benchmark `{bid}` has malformed {section_name} item")
                                continue
                            label = ac.get("metric") or ac.get("kind")
                            if ac.get("op") not in _VALID_OPS:
                                failures.append(f"`{specs_rel}` benchmark `{bid}` {section_name} `{label}` has invalid op `{ac.get('op')}`")
                            if not isinstance(ac.get("target"), (int, float)):
                                failures.append(f"`{specs_rel}` benchmark `{bid}` {section_name} `{label}` has non-numeric target")
                            elif ac.get("baselines_key") and baselines_obj is not None:
                                bkey = ac["baselines_key"]
                                bval, found = _resolve_dotted_key(baselines_obj, bkey)
                                if not found or not isinstance(bval, (int, float)):
                                    failures.append(
                                        f"`{specs_rel}` benchmark `{bid}` `{label}` references missing/non-numeric baselines_key `{bkey}`"
                                    )
                                elif not math.isclose(float(ac["target"]), float(bval), rel_tol=1e-12, abs_tol=1e-15):
                                    failures.append(
                                        f"`{specs_rel}` benchmark `{bid}` `{label}` target {ac['target']} != baselines.json `{bkey}` ({bval})"
                                    )
                specs_summary["n_benchmarks"] = len(benchmarks)
        elif specs is not None:
            failures.append(f"`{specs_rel}` root must be a JSON object")

    active_list = [v for v in all_kernels.values() if not v["superseded"]]
    superseded_list = [v for v in all_kernels.values() if v["superseded"]]
    active_grad = [v for v in active_list if v["is_grad"]]

    summary = {
        "total_corpora": len(corpora_summary),
        "total_kernels": len(all_kernels),
        "active_kernels": len(active_list),
        "superseded_kernels": len(superseded_list),
        "active_primal_c99": sum(1 for v in active_list if v["primal_c99"]),
        "active_regression_covered": sum(1 for v in active_list if v["regression_tests"]),
        "active_grad_kernels": len(active_grad),
        "active_grad_ci_covered": sum(1 for v in active_grad if v["grad_ci"]),
        "active_parity_covered": sum(1 for v in active_list if v["parity"]),
        "active_algorithm_verif": sum(1 for v in active_list if v["algorithm_verif"]),
        "active_empirical_val": sum(1 for v in active_list if v["empirical_val"]),
        "known_coverage_gaps": len(KNOWN_COVERAGE_GAPS),
        "known_grad_ci_gaps": len(KNOWN_GRAD_CI_GAPS),
        "active_pipelines": len(pipeline_reports),
        "strong_sense_specs": specs_summary["n_benchmarks"],
    }

    report = {
        "summary": summary,
        "corpora": corpora_summary,
        "pipelines": pipeline_reports,
        "specs": specs_summary,
        "known_coverage_gaps": KNOWN_COVERAGE_GAPS,
        "known_grad_ci_gaps": KNOWN_GRAD_CI_GAPS,
        "kernels": [all_kernels[k] for k in sorted(all_kernels)],
    }
    return report, failures


def print_report(report: dict) -> None:
    s = report["summary"]
    print("=== Laminate Physics Verification Coverage Matrix (V&V [A4]) ===")
    print(f"Active corpora:             {s['total_corpora']}")
    print(f"Total kernels:              {s['total_kernels']} ({s['active_kernels']} active, {s['superseded_kernels']} superseded)")
    print(f"Active primal VM+C99:       {s['active_primal_c99']}/{s['active_kernels']}")
    print(f"Active regression-covered:  {s['active_regression_covered']}/{s['active_kernels']} (known gaps: {s['known_coverage_gaps']})")
    print(f"Active @grad CI-covered:    {s['active_grad_ci_covered']}/{s['active_grad_kernels']} (known gaps: {s['known_grad_ci_gaps']})")
    print(f"Active parity-covered:      {s['active_parity_covered']}/{s['active_kernels']} (Metal / c-emu / @grad / Rust)")
    print(f"Active algorithm-verif:     {s['active_algorithm_verif']}/{s['active_kernels']} (VV_CODE / VV_SOLUTION runners)")
    print(f"Active empirical-val:       {s['active_empirical_val']}/{s['active_kernels']} (VV_VALIDATION runners)")
    print(f"Active solver pipelines:    {s['active_pipelines']}/{s['active_pipelines']} verified")
    print(f"Strong-sense specs frozen:  {s['strong_sense_specs']} (v{report['specs']['spec_version']})")

    print("\n--- Per-Corpus Summary ---")
    print(f"{'Corpus':44s} {'Kernels':>7s} {'Active':>6s} {'Primal':>6s} {'@grad':>7s} {'AlgVer':>6s} {'Parity':>6s}")
    by_corpus: dict[str, list[dict]] = {}
    for row in report["kernels"]:
        by_corpus.setdefault(row["corpus"], []).append(row)
    for c in report["corpora"]:
        rows = by_corpus.get(c["corpus"], [])
        act = [r for r in rows if not r["superseded"]]
        prim = sum(1 for r in act if r["primal_c99"])
        grd = [r for r in act if r["is_grad"]]
        grd_ok = sum(1 for r in grd if r["grad_ci"])
        alg = sum(1 for r in act if r["algorithm_verif"])
        par = sum(1 for r in act if r["parity"])
        g_str = f"{grd_ok}/{len(grd)}" if grd else "-"
        print(f"{c['corpus']:44s} {len(rows):7d} {len(act):6d} {prim:6d} {g_str:>7s} {alg:6d} {par:6d}")

    if report["known_coverage_gaps"]:
        print("\n--- Explicit Known Coverage Gaps ---")
        for k, why in sorted(report["known_coverage_gaps"].items()):
            print(f"  - {k}: {why}")
    if report.get("known_grad_ci_gaps"):
        print("\n--- Explicit Known @grad CI Gaps ---")
        for k, why in sorted(report["known_grad_ci_gaps"].items()):
            print(f"  - {k}: {why}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", help="Print the full per-corpus coverage matrix")
    ap.add_argument("--json-out", default="", help="Write structured coverage JSON to PATH")
    args = ap.parse_args()

    report, failures = audit_verification_coverage(ROOT)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")

    if args.report:
        print_report(report)

    if failures:
        print("VERIFICATION COVERAGE AUDIT FAILED:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    s = report["summary"]
    print(
        f"verification_coverage OK: {s['active_regression_covered']}/{s['active_kernels']} active kernels covered "
        f"({s['known_coverage_gaps']} known gaps, {s['superseded_kernels']} superseded), "
        f"{s['active_grad_ci_covered']}/{s['active_grad_kernels']} @grad CI ({s['known_grad_ci_gaps']} known gaps), "
        f"{s['active_pipelines']} active pipelines, {s['strong_sense_specs']} strong-sense specs."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
