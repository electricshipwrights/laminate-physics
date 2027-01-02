# Laminate Physics — Contributor & Agent Guide

This repository contains Laminate v2 (`.lam` / `.lay`) marine hydrodynamics solvers compiled to Apple Metal, C99, and a 15-crate Rust runtime & unified `lamx` CLI (`crates/`), along with ASME V&V 20 verification plus empirical towing-tank / wind-tunnel validation suites.

## Preferred vs. Superseded Solvers & Internal Techniques

New features, benchmarks, demos, and optimization workflows MUST build on the **Preferred** pipelines and kernels below. **Superseded internal kernels** remain in active `.lay` files solely for golden parity oracles and legacy regression baselines—do not add new callers to them.

### Superseded Internal Kernels (Active `.lay` Files)

None — all legacy voxel, uniform-grid, SA, Coupled-MULES, Jacobi Poisson, CSF, and cavitation kernels have been retired in favor of the rectilinear stretched cut-cell pipelines below.

### Active Solver Selection Quick Map

- **Unified CLI, declarative workflows, headless rendering, remote live viewer & fast native validation:** `crates/lamx/` (`lamx`, 37 `workflow.toml` ops across 15 Rust crates, `lam-render` PNG/APNG/storyboard/`.vtr`, live remote HTML/SSE viewer via `lamx serve` & `--serve` over Tailscale/SSH, and 37 native Rust `lamx validate` suites: 15 fast + 22 full)
- **CAD file import, variational B-spline hull CAD & propeller blade CAD:** `crates/lam-cad` (`lamx cad import` native Rust STEP/IGES/3DM importer; `bazel test //crates/lam-cad:lam_cad_test`) and `lam_cad` (`hull_cad.lay`, `prop_cad.lay`)
- **Hydrostatics, GZ, roll-damping co-design:** `lam_hydro` (`hydrostatics.lay`, `hull_roll_opt.lay`)
- **Fast steady/unsteady wave drag, 6-DOF inviscid seakeeping, lifting hydrofoils:** `lam_hullwave` (forward GPU) and `lam_hullwave/hullwave_grad{,_2dof,_foiling,_td}.lay` / `hullwave_vlm_grad.lay` (`@grad`)
- **Fast 6-DOF frequency-domain RAO polars & `@grad` strip theory:** `lam_seakeeping/seakeeping_strip.lay`
- **Propeller VLM `@grad` optimization & self-propulsion / actuator disk:** `lam_hullwave/prop_vlm_grad.lay`, `lam_hullwave/self_propulsion.lay`
- **Single-phase 3D wakes & eddy decay:** `lam_les`
- **Two-phase viscous hulls, foils & slamming:** `lam_interfoam` (rectilinear stretched SDF + sharp GCIBM + `k-ω SST` / LES + MG / MG-PCG + MYC-PLIC)
- **Two-phase viscous 6-DOF seakeeping, Stage-2 hybrid stretched grids & HullWave→VOF warm-start:** `lam_seakeeping/seakeeping.lay` (forward GPU, incl. `sk2_stretched_mom_sst_hybrid_predict` & `sk6_stretched_forces_moments_hybrid` + dual-focus HullWave→VOF warm-start in `#229/#231/#252/#262` / `seakeeping.multifidelity`)

## Repo Conventions & Verification

- **Build graph sync:** Run `bazel test //bazel:build_graph_sync_test` (or `bazel run //crates/lam-devtools:check_build_sync`) after adding/moving/removing `.lam`, `.lay`, `BUILD.bazel`, or `scripts/test_*.py` files.
- **Verification coverage & SQE specs (PR #259):** Whenever you add, rename, or remove an active kernel or pipeline, update `validation/verification/specs.json` and run `bazel test //bazel:verification_coverage_test` (or `bazel run //crates/lam-devtools:check_verification_coverage -- --report`).
- **Automated V&V scorecard (PR #205):** Run `bazel run //crates/lam-scorecard:scorecard -- check` to verify scorecard schema/staleness, and regenerate `validation/SCORECARD.md` via `bazel run //crates/lam-scorecard:scorecard -- render` after recording new suite runs.
- **Rust CLI & crates (`crates/`):** Run `bazel test -c opt --config=rust //...` after Rust changes, and keep `crates/lamx/SKILL.md`, `lamx guide`, and `docs/lamx.html` synchronized whenever `lamx` CLI commands, flags, or `workflow.toml` ops change.
- **Docs wiki & parity:** Documentation is authored as interlinked Wikipedia-style Markdown articles in `wiki/*.md` and compiled into `docs/*.html` via `bazel run //crates/lam-docs:lam_docs_bin -- build --strict` (checked by `bazel run //crates/lam-docs:lam_docs_bin -- check` and `bazel test --config=rust //crates/lam-docs:all`). Keep documentation flat, plain, friendly, and matter-of-fact — no dark/gradient hero headers, no KPI/number stat-card strips, and no marketing prose. Keep `docs/SOLVERS.md` and `wiki/solvers.md` (rendered to `docs/solvers.html`) in exact 1-to-1 symbol parity, and keep `wiki/hydro-architecture.md` and `wiki/lamx.md` synchronized whenever shared `stdlib` layers, multi-fidelity HullWave→VOF / Stage-2 hybrid pipelines, or `lamx` CLI ops change. Standalone interactive/generated pages (`docs/results.html`, `docs/scorecard.html`, `docs/sdf-brick-explorer.html`, `docs/studio.html`) are preserved outside `wiki/`.
- **Calibration vs. Blind Validation independence:** Following Oberkampf & Trucano (2002, §4.1.2, §4.3 Guideline 4), every empirical dataset in `validation/literature/` and every empirical suite in `crates/lam-scorecard/src/suites.rs` is classified as `calibration_dev` or `blind_validation` in `validation/CALIBRATION_MANIFEST.json` / `.md` (audited by `bazel run //crates/lam-scorecard:scorecard -- check`). **Never tune solver constants, closure switches, wall-function caps, GCIBM smoothing widths, transom thresholds, or grid placements against `blind_validation` benchmarks.** If a `blind_validation` case is ever used for parameter tuning, it MUST be permanently reclassified to `calibration_dev` in `validation/CALIBRATION_MANIFEST.json`, `validation/CALIBRATION_MANIFEST.md`, and `crates/lam-scorecard/src/suites.rs` in the same PR.
