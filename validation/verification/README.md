# Strong-Sense Verification Benchmark Specifications

This directory holds the **frozen, versioned, strong-sense verification benchmark specifications** for `laminate-physics`, following **Oberkampf & Trucano (2002)** (*Verification and Validation in Computational Fluid Dynamics*, SAND2002-0529 / *Prog. Aerosp. Sci.* 38(3):209–272, §3.4.3 pp. 52–53).

## What Makes a Verification Benchmark "Strong-Sense"

Oberkampf & Trucano distinguish informal sanity checks from **strong-sense verification benchmarks** by requiring five frozen, unambiguous elements in machine-readable form ([`specs.json`](specs.json)):

1. **Mathematical problem & provenance:** exact governing problem, reference type (`exact_analytic`, `semi_analytic_table`, `spectral_dns`, `manufactured_solution`, `self_consistency`, or `grid_convergence`), and primary literature citation.
2. **Frozen inputs:** exact domain, geometry/mesh/SDF definition, initial and boundary conditions, physical constants, grids/timesteps, and solver/closure configuration.
3. **Norm & comparison rule:** exact formula for computing the discrepancy ($L_1$, $L_2$, $L_\infty$, harmonic fit, observed order $\tilde{p}$ / $\tilde{q}$, deterministic Roache GCI $E_4$, or central finite-difference gradient comparison).
4. **Unambiguous quantitative pass/fail acceptance criteria:** explicit metric, inequality operator, numeric threshold, units, and physical/numerical basis — plus hardware/precision parity gates (C99 vs. Metal, `@grad` vs. FD, VM vs. C99).
5. **Versioned freeze policy:** `specs.json` carries `schema` and `spec_version`. Never silently relax a threshold to mask a regression; any intentional specification change must bump `spec_version` and explain the numerical rationale in the commit/PR.

All entries in `specs.json` are statically audited on every PR by [`bazel/check_verification_coverage.py`](../../bazel/check_verification_coverage.py) (`//bazel:verification_coverage_test`), which verifies that every referenced kernel exists in an active `.lay` corpus, every runner exists under `scripts/`, every `scorecard_suite` is registered in `scripts/scorecard_suites.py`, and every strong-sense field is populated.

## Canonical Benchmark Index (`specs.json` v1.1.0)

| ID | Title | V&V Category | Test Role | Reference Type | Runner | Scorecard Suite |
|---|---|---|---|---|---|---|
| **A1** | Single-panel exact Kochin Fourier–Laplace integral | `code_verification` | `algorithm_verification` | `exact_analytic` | `scripts/run_validation.py --only analytic` | `m1` |
| **A2** | Single-panel exact Hess–Smith / Katz–Plotkin square $B, C$ | `code_verification` | `algorithm_verification` | `exact_analytic` | `scripts/run_validation.py --only analytic` | `m1` |
| **A3** | Method-of-Images analytic BCs (rigid lid, $\phi=0$ FS, $y$-sym) | `code_verification` | `algorithm_verification` | `exact_analytic` | `scripts/run_validation.py --only analytic` | `m1` |
| **A4** | Extreme G2 panel geometries numerical robustness | `code_verification` | `regression_stability` | `self_consistency` | `scripts/run_validation.py --only analytic` | `m1` |
| **H1** | Analytical Wigley exact hydrostatics ($V, z_{CB}, BM_L$) | `code_verification` | `algorithm_verification` | `exact_analytic` | `scripts/run_validation.py --only hydro` | `m1` |
| **H2** | Scribanti (1904) wall-sided box barge $GZ(5^\circ\text{–}25^\circ)$ | `code_verification` | `algorithm_verification` | `exact_analytic` | `scripts/run_validation.py --only hydro` | `m1` |
| **K1** | Thin Wigley ($B/L=0.02$) vs exact Michell (1898) integral | `code_verification` | `algorithm_verification` | `exact_analytic` | `scripts/run_validation.py --only kochin` | `m1` |
| **AD1** | Thin Wigley end-to-end mesh wave-drag reverse `@grad` vs FD | `code_verification` | `algorithm_verification` | `self_consistency` | `scripts/run_validation.py --only ad` | `m1` |
| **vof_swirl** | LeVeque (1996) 3D swirling sphere MYC-PLIC advection & order | `code_verification` | `algorithm_verification` | `exact_analytic` | `scripts/run_vof_convergence.py` | `vof_swirl` |
| **les_tgv** | 3D Taylor–Green vortex $Re=1600$ vs spectral DNS | `code_verification` | `algorithm_verification` | `spectral_dns` | `scripts/run_les_taylor_green.py` | `les_tgv` |
| **hulme_1982** | Hulme (1982) floating hemisphere finite-frequency radiation | `code_verification` | `algorithm_verification` | `semi_analytic_table` | `scripts/validate_roll_damping_and_hulme.py --only hulme` | `roll_hulme` |
| **mms_a2** | A2 MMS (`interfoam` & `hullwave`) & BC/symmetry/domain/shift consistency | `code_verification` | `algorithm_verification` | `manufactured_solution` | `scripts/validate_mms_and_consistency.py --backend c` | `mms_consistency` |
| **soln_verif_a3** | A3 formal 3-grid solution verification ($\tilde{p}$, GCI $E_4$, iter/dt sensitivity) | `solution_verification` | `algorithm_verification` | `grid_convergence` | `scripts/validate_solution_verification.py --backend c` | `solution_verification` |

## Template for New Strong-Sense Verification Benchmarks

When adding a new verification benchmark, append an object to `benchmarks` in [`specs.json`](specs.json) with all required fields:

```json
{
  "id": "SHORT_ID",
  "title": "Human-readable mathematical problem title",
  "vv_category": "code_verification | solution_verification",
  "test_role": "algorithm_verification | regression_stability",
  "kernels": ["exact_kernel_name_from_active_lay"],
  "runner": "scripts/validate_example.py",
  "runner_args": ["--backend", "c"],
  "scorecard_suite": "registered_suite_id",
  "reference_type": "exact_analytic | semi_analytic_table | spectral_dns | manufactured_solution | self_consistency | grid_convergence",
  "reference_citation": "Primary literature or exact analytical formula citation",
  "frozen_inputs": {
    "domain": "...",
    "initial_condition": "...",
    "boundary_conditions": "...",
    "grids": ["..."]
  },
  "norm_and_comparison_rule": "Explicit mathematical formula for the error norm and comparison rule.",
  "acceptance_criteria": [
    {"metric": "metric_name", "op": "<= | >= | ==", "target": 0.01, "units": "1", "basis": "Numerical/analytical rationale"}
  ],
  "parity_gates": [
    {"kind": "metal_vs_c99_df64 | metal_vs_c99_f32 | c99_vm_golden_problems | c99_deterministic_ci", "op": "<= | ==", "target": 1e-11}
  ]
}
```
