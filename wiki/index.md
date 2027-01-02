+++
title = "Laminate Physics"
slug = "index"
category = "Portal"
summary = "Open-source marine hydrodynamics solvers written in Laminate and packaged into a single CLI, lamx, running on Apple Metal GPUs and C99 CPUs."
aliases = ["Main Page", "Overview"]
nav_order = 1

[infobox]
title = "Laminate Physics"
subtitle = "Marine Hydrodynamics Suite"
[[infobox.rows]]
label = "CLI"
value = "[[CLI & Workflows (lamx)|`lamx`]] (macOS arm64 & Linux x86_64)"
[[infobox.rows]]
label = "Backends"
value = "Apple Metal GPU, C99 CPU"
[[infobox.rows]]
label = "Geometry"
value = "Watertight `.stl`, [[SDFBrick|SDFBrick v2]]"
[[infobox.rows]]
label = "Empirical Mean V"
value = "**{{scorecard.emp_mean_v}}** (n = {{scorecard.emp_n}}; [Scorecard](scorecard.html))"
[[infobox.rows]]
label = "Blind EFD Mean V"
value = "**{{scorecard.blind_mean_v}}** (n = {{scorecard.blind_n}})"
[[infobox.rows]]
label = "Empirical gates"
value = "{{scorecard.emp_gates}} met"
[[infobox.rows]]
label = "Recorded suites"
value = "{{scorecard.suite_count}} suites in `scorecard.json`"
+++

**Laminate Physics** is a collection of open-source marine hydrodynamics solvers written in [Laminate](https://electricshipwrights.github.io/laminate/) and unified behind a single command-line tool, [[CLI & Workflows (lamx)|`lamx`]]. Rather than maintaining separate mesh converters for each solver, every fidelity tier operates over the same watertight triangle meshes (`.stl`) and two-level signed-distance bricks ([[SDFBrick]]), chaining steps in memory through declarative [[workflow.toml]] pipelines.

Across its four fidelity tiers, Laminate Physics spans millisecond closed-mesh [[Hydrostatics & Hull CAD|hydrostatics]], fast nonlinear potential flow ([[HullWave]], [[Propellers & Self-Propulsion]], and [[Strip Theory & Roll Co-Design]]) with compile-time [[Reverse-mode @grad]] shape optimization, [[Single-Phase LES]], and full three-dimensional two-phase viscous CFD ([[InterFoam VOF]] and [[6-DOF Seakeeping]]).

## Quick start

```bash
# Install standalone lamx (macOS arm64 with Metal + C99, or Linux x86_64 with C99)
curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash

# Verify local GPU/CPU backend and bundled validation fixtures
lamx doctor

# Run an example workflow on the Wigley hull and stream live results to a browser
lamx run crates/lamx/examples/wigley_study.workflow.toml --serve
```

## Fidelity tiers

See the full [[Capability Matrix]] (1-to-1 with [`docs/SOLVERS.md`](SOLVERS.md)) for symbol-by-symbol regimes, force caveats, and Apple M4 Max runtimes.

| Tier | Mode | Primary CLI | Geometry | Differentiable | Empirical [[Mean V]] |
|---:|---|---|---|:---:|---:|
| 0 | [[Hydrostatics & Hull CAD\|Hydrostatics]] | `lamx hydro` | `.stl` mesh | Yes ([[Reverse-mode @grad\|@grad]]) | {{scorecard.solver:hydro.mean_v}} |
| 1 | [[HullWave]] & Foils | `lamx hullwave`, `lamx foil` | [[SDFBrick]], `.stl`, VLM quads | Yes ([[Reverse-mode @grad\|@grad]]) | {{scorecard.solver:hullwave.mean_v}} |
| 1 | [[Propellers & Self-Propulsion\|Propellers & Self-Prop]] | `lamx prop`, `lamx self-prop` | VLM helical quads | Yes ([[Reverse-mode @grad\|@grad]]) | {{scorecard.solver:prop.mean_v}} |
| 1 | [[Strip Theory & Roll Co-Design\|Strip Theory & Roll]] | `lamx seakeeping rao\|roll-opt` | 2D stations | Yes ([[Reverse-mode @grad\|@grad]]) | {{scorecard.solver:strip.mean_v}} |
| 2 | [[Single-Phase LES]] | `lamx les` | [[SDFBrick]], analytic foils | No | Verif. only |
| 3 | [[InterFoam VOF]] | `lamx interfoam` | [[SDFBrick]], analytic foils | No | {{scorecard.solver:interfoam.mean_v}} |
| 3 | [[6-DOF Seakeeping]] | `lamx seakeeping tank\|multifidelity` | [[SDFBrick]], analytic foils | No | {{scorecard.solver:seakeeping.mean_v}} |

## Encyclopedia directory

- **Solvers:** [[Hydrostatics & Hull CAD]] · [[HullWave]] · [[Propellers & Self-Propulsion]] · [[Strip Theory & Roll Co-Design]] · [[Single-Phase LES]] · [[InterFoam VOF]] · [[6-DOF Seakeeping]]
- **Methods & Formats:** [[SDFBrick]] · [[GCIBM]] · [[Reverse-mode @grad]] · [[Stretched Grids & Tank Limits]] · [[Unified Hydrodynamic Architecture]] · [[Capability Matrix]]
- **Benchmarks:** [[Wigley Hull]] · [[DTMB 5415]] · [[Hummingbird (NACRA F18)]] · [[JBC & PPTC VP1304]] · [[MARIN Dam Break & LeVeque Swirl]]
- **Verification & Validation:** [[Verification & Validation]] · [[Mean V]] · [[Blind vs. Calibration Split]]
- **CLI & Workflows:** [[CLI & Workflows (lamx)]] · [[workflow.toml]] · [[Visualization (render, serve, view)]] · [[Building with Bazel]]

## Interactive tools and dashboards

- **[3D Interactive Results](results.html)** — WebGL2 raymarched viewer for Nootka Princess, Larry catamaran/T-foil, and VP1304 propeller traces.
- **[Mean V Scorecard](scorecard.html)** — Full per-suite and per-level verification and validation table generated directly from `validation/scorecard.json`.
- **[Interactive SDF Brick Explorer](sdf-brick-explorer.html)** — Live 2D canvas demonstrating sparse-fine + coarse [[SDFBrick]] storage and trilinear lookup.
