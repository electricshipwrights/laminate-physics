# Laminate Physics

Open-source marine hydrodynamics solvers written in [Laminate](https://github.com/electricshipwrights/laminate) and packaged into a single CLI, **`lamx`** — covering pure-Rust CAD import, watertight hydrostatics, 3D nonlinear potential flow, `@grad` hull/foil/propeller optimization, single-phase LES, two-phase VOF CFD, 6-DOF seakeeping, and visualization.

Each solver is written as paired `.lam` / `.lay` modules compiled by `lam` to C99, Apple Metal compute shaders (including emulated `F64` via `df64`), reverse-mode gradients (`@grad`), and Rust bindings linked into `lamx`.

- **[Overview](https://electricshipwrights.github.io/laminate-physics/)** — how the geometry, solvers, and visualization fit together
- **[CLI & Workflows (`lamx`)](https://electricshipwrights.github.io/laminate-physics/lamx.html)** ([`crates/lamx/`](crates/lamx/)) — install, `workflow.toml` examples, all 37 ops (incl. generic `sweep`), `lamx render` / `serve` / `view`, and `lamx validate`
- **[Capabilities](docs/SOLVERS.md)** ([web](https://electricshipwrights.github.io/laminate-physics/solvers.html)) — geometry, DOFs, regimes, forces, runtimes, and known caveats per mode
- **[Mean V Scorecard](https://electricshipwrights.github.io/laminate-physics/scorecard.html)** ([`validation/SCORECARD.md`](validation/SCORECARD.md)) — standalone Mean V grid across solvers, blind/calibration splits, measurement specificity (`L1`–`L5`), and per-suite status
- **[Verification & Validation](https://electricshipwrights.github.io/laminate-physics/validation.html)** ([`validation/VV_HIERARCHY.md`](validation/VV_HIERARCHY.md)) — ASME V&V 20 code/solution verification, Hummingbird cross-code checks, 4-tier empirical pyramids, blind validation, and open PIRT gaps
- **[Architecture](https://electricshipwrights.github.io/laminate-physics/hydro-architecture.html)** & **[SDF Bricks](https://electricshipwrights.github.io/laminate-physics/sdf-brick.html)** — shared `stdlib` layer, HullWave→VOF warm-start bridge, and two-level `C¹` B-spline signed-distance bricks

---

## Quickstart with `lamx`

Install the prebuilt standalone binary + bundled validation fixtures (macOS Apple Silicon & Linux `x86_64`):

```bash
curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash
# Optional: also install the embedded agent SKILL.md (agents | claude | gemini | all)
curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash -s -- --install-skill agents
```

Or build and install from source with Bazel (`brew install bazelisk`):

```bash
bazel run -c opt //:install_lamx -- --install-skill agents
```

Verify your installation, inspect available operations, and run an end-to-end multi-fidelity study with a live browser viewer:

```bash
lamx doctor                                                        # Check CPU/Metal GPU backends & fixtures
lamx list                                                          # List all 37 workflow.toml ops & modes
lamx run crates/lamx/examples/wigley_study.workflow.toml --serve   # Hydrostatics + HullWave + live HTML dashboard
```

### Local agent harness (Qwen3.5 + Pi)

Once `lamx` is on your `$PATH`, you can set up a local multimodal Qwen3.5 model (`llama.cpp`) with the [Pi](https://pi.dev/) coding agent (`@earendil-works/pi-coding-agent`) to set up, dry-run, execute, and visually inspect `lamx` studies:

```bash
# Default preset: Qwen3.5-35B-A3B UD-IQ4_XS + mmproj (~18.4 GB, fits 36 GB Apple Silicon Macs)
curl -fsSL https://raw.githubusercontent.com/electricshipwrights/laminate-physics/main/scripts/setup_local_agent.sh | bash

# Smaller or larger presets: --model 9b (~6.1 GB, 16-24 GB RAM) or --model q4km (~22.9 GB, 48 GB+ RAM)
curl -fsSL https://raw.githubusercontent.com/electricshipwrights/laminate-physics/main/scripts/setup_local_agent.sh | bash -s -- --model 9b

# Or install only the Pi extension + skills (bring your own local or cloud model)
curl -fsSL https://raw.githubusercontent.com/electricshipwrights/laminate-physics/main/scripts/setup_local_agent.sh | bash -s -- --pi-only
```

Then run `pi` in any study directory (use `lamx-llama-server` to restart the local router after a reboot, `/llama` inside Pi to load/unload models, and `/thinking` to adjust reasoning). See [`integrations/pi-lamx/README.md`](integrations/pi-lamx/README.md) and [`lamx.html#local-agent`](https://electricshipwrights.github.io/laminate-physics/lamx.html#local-agent) for details.

### One workflow, shared geometry, four simulation tiers

Every stage exchanges typed artifacts (`MeshArtifact`, two-level `SdfBrickArtifact`, `VolumeFieldArtifact`, `WaveFieldArtifact`, `TableArtifact`) in memory inside a single `workflow.toml` or via standalone subcommands:

| Tier | Canonical Mode | `lamx` Command(s) | What It Solves | Underlying `.lay` |
|---|---|---|---|---|
| **Geometry** | **CAD Import & SDF Bricks** | `lamx cad import`, `lamx sdf bake`, `lamx hull` | Pure-Rust STEP/IGES/3DM import (zero C++/OCCT), GPU two-level `C¹` SDF bricks, variational B-spline hull & propeller CAD (`@grad`) | `crates/lam-cad`, `lam_cad`, `lam_sdf_brick`, `lam_sdf_foil` |
| **Tier 0 · Statics** | **Hydrostatics** | `lamx hydro` | Exact closed-mesh `SE(3)` equilibrium, free-trim `GZ` curves, displacement & `BM_T/BM_L` | `lam_hydro/hydrostatics.lay` |
| **Tier 1 · Potential & Strip** | **Potential Flow — Hull Wave & 6-DOF** | `lamx hullwave`, `lamx foil` | 3D nonlinear σ-grid wave drag, free 2-DOF sinkage+trim, dry transoms, catamarans, 6-DOF wave motions, VLM hydrofoils | `lam_hullwave/hullwave*.lay` |
| **Tier 1 · Potential & Strip** | **Potential Flow — Differentiable Hull & Foil** | `lamx hullwave opt\|seakeeping`, `lamx foil` | Reverse-mode `@grad` shape & trim optimization for hulls (`--grad` on `steady`/`seakeeping`, `opt`), lifting foils, and coupled foiling craft | `lam_hullwave/hullwave_grad*.lay`, `hullwave_vlm_grad.lay` |
| **Tier 1 · Potential & Strip** | **Potential Flow — Propeller & Self-Propulsion** | `lamx prop`, `lamx self-prop` | Rotating VLM open-water polars, `@grad` blade optimization (AP214 STEP), coupled hull+propeller powering & 3D actuator disk | `lam_hullwave/prop_vlm_grad.lay`, `self_propulsion.lay` |
| **Tier 1 · Potential & Strip** | **Strip Theory & Roll Co-Design** | `lamx seakeeping rao\|irregular\|strip-opt\|roll-opt` | Fast 6-DOF STF RAO polars, JONSWAP spectra, Ochi slamming, and `@grad` Kato/Ikeda bilge-keel roll co-design | `lam_seakeeping/seakeeping_strip.lay`, `lam_hydro/hull_roll_opt.lay` |
| **Tier 2 · 1-Phase Viscous** | **Single-Phase LES** | `lamx les` | Regularized `D3Q19` Lattice Boltzmann with Vreman / WALE subgrid-scale LES for 3D turbulent wakes and vortex decay | `lam_les/les.lay` |
| **Tier 3 · 2-Phase Viscous** | **Two-Phase VOF — Fixed-Body & Foils** | `lamx interfoam` | 3D air–water (`833:1`) Navier–Stokes VOF with sharp GCIBM, MYC-PLIC, MG/MG-PCG pressure, `k-ω SST` / LES | `lam_interfoam/interfoam.lay` |
| **Tier 3 · 2-Phase Viscous** | **Two-Phase VOF — 6-DOF Wave Basin** | `lamx seakeeping tank`, `lamx seakeeping multifidelity` | 3D 6-DOF vessel-in-waves VOF (regular Stokes & 60 s JONSWAP), Stage-2 hybrid stretched grids, and HullWave→VOF warm-start | `lam_seakeeping/seakeeping.lay` |

### Visualization: `render`, `serve`, and `view`

- **`lamx render`** — headless PNG / APNG / storyboard renders (waterline slices, iso-surfaces, SDF raymarching, force/motion plots) and `.vtr` / `.pvd` exports for ParaView.
- **`lamx serve` / `lamx run ... --serve`** — zero-dependency live HTML viewer bound to loopback `127.0.0.1:8765` by default (SSH port-forward friendly; pass `--tailscale` / `--serve-tailscale` for Tailscale IPv4 or `--bind 0.0.0.0:8765` for all interfaces), streaming convergence plots, live frames, and artifact tables as a workflow executes.
- **`lamx view`** — opens interactive 3D scenes and playback timelines in the native macOS [Lam Studio](https://electricshipwrights.github.io/laminate/studio.html) viewer.

---

## Verification & Validation (ASME V&V 20)

Every validation claim follows **ASME V&V 20** and **Oberkampf & Trucano (2002)**, separating **Verification** (*solving the equations right*, $E_3, E_4$) from **Empirical Validation** (*solving the right equations*, $E_1, E_2$). Full machine-audited results live in [`validation/SCORECARD.md`](validation/SCORECARD.md) and on the [V&V web hub](https://electricshipwrights.github.io/laminate-physics/validation.html).

### Pillar I — Verification ($E_3, E_4$)

- **Code Verification (Analytic, MMS, DNS & `@grad`):** `84 / 88` analytic/DNS checks met (`Mean V = 0.979`), `40 / 40` MMS & BC/symmetry/shift consistency gates (`lamx validate run mms_consistency`), exhaustive `@grad` CI FD/VJP checks, and **100%** of active kernels mapped in frozen SQE coverage specs (`validation/verification/specs.json` v1.3.0, 7 strong-sense benchmarks).
- **Solution Verification (3-Grid GCI):** `23 / 23` formal 3-grid convergence targets met (`lamx validate run solution_verification`: `21/21`, `Mean V = 0.990`), reporting observed order $\tilde{p}$ and deterministic Roache GCI $E_4$.
- **Cross-Code Verification (OpenFOAM v2512, Ventus, Capytaine):** `22 / 32` targets met (`Mean V = 0.896`), anchored by the **Hummingbird (NACRA F18)** campaign ([summary](https://electricshipwrights.github.io/laminate-physics/validation.html#cross-code), `lamx validate run hummingbird --bench-gpu`, `20/30` scored targets, `Mean V = 0.893`, `27/27` regression checks pass) — calm drag within `-5.7%` (`k-ω SST`) / `-6.5%` (LES) of fine OpenFOAM (`lamx interfoam`), 2-DOF running trim (`HB-3b` `4/4`), and an 8-case head-wave parametric sweep in `~46 s` on one Apple Metal GPU vs. `~26.4 h` on 96 OpenFOAM CPU ranks.

### Pillar II — Empirical Validation ($E_1, E_2$)

- **36 archived physical datasets** ([`validation/literature/CATALOG.md`](validation/literature/CATALOG.md) & 61 raw source archives in [`validation/sources/LICENSE_AUDIT.md`](validation/sources/LICENSE_AUDIT.md)) organized into **3 application-driven 4-tier pyramids** ([`validation/VV_HIERARCHY.md`](validation/VV_HIERARCHY.md)): Foiling Multihull, Displacement/Planing Monohull, and Self-Propelled Vessel.
- **Strict Blind vs. Calibration Split** ([`validation/CALIBRATION_MANIFEST.md`](validation/CALIBRATION_MANIFEST.md), audited by CI; see the standalone **[Mean V Scorecard](https://electricshipwrights.github.io/laminate-physics/scorecard.html)**): **`92 / 154`** held-out blind targets met across 22 datasets (`Mean V = 0.837`, frozen parameters, zero tuning allowed) and **`110 / 138`** calibration/dev targets met across 11 datasets (`Mean V = 0.835`); continuous Eq. (16) metric **`Mean V = 0.836`** across `n = 334` empirical checks (`202 / 292` met overall).
- **Highlights:** Exact Scribanti righting arms (`2.4e-16`), Kajitani Wigley (`6/6`), Southampton NPL 4b monohull (`9/9`) & catamaran tunnel series (`20/20`, `5.8%` MAPE), R/V Athena (`10/10`), DARPA SUBOFF (`6/6` within `-0.4..-7.7%`), Glasgow SWATH (`16/16`), 3D AMC NACA 0009 hydrofoil (`CD -3.6..+5.4%`, `CM` within `3.3%`), KCS Case 2.10 pitch (`+0.4..+1.5%`), ONRT 5613 (`+6.2%/-9.9%`), Journée Wigley IV seakeeping (`10/11`), 60 s JONSWAP retention (`99.6%`), and Tokyo 2015 JBC Case 1.5a self-propulsion (`1-t` within `2.1%`).
- **Known Gaps (Ranked PIRTs):** 2D NACA 0012 / high-AoA stall boundary-layer resolution, sharp-bilge high-speed planing spray & chine separation, uncalibrated coarse-grid `lamx les` foil drag, and full-scale complete-system sea-trial data (Tier 4).

```bash
# Run all fast native Rust V&V suites (15 suites, live Metal GPU parity)
lamx validate all --tier fast --bench-gpu

# Formal ASME V&V 20 code & solution verification suites
lamx validate run mms_consistency
lamx validate run solution_verification

# Audit scorecard schema, blind-validation rules & SQE kernel coverage
bazel run //crates/lam-scorecard:scorecard -- check
bazel test //bazel:verification_coverage_test
```

---

## Representative Runtimes (Apple M4 Max)

| Mode | Wall Time | Backend | Workload |
|---|---:|---|---|
| **Hydrostatics** (`lamx hydro`) | `< 5 ms` | Metal (`df64`) | Closed-mesh `SE(3)` hydrostatics & equilibrium |
| **Strip Theory** (`lamx seakeeping rao`) | `~2.9 ms` | Metal (`df64`) | 1,024-query 6-DOF RAO polar (`180×` GPU speedup) |
| **Potential Flow** (`lamx hullwave`) | `~0.25 s` | Metal (`f32`/`df64`) | Steady nonlinear Wigley solve (`180k` nodes) |
| **Differentiable Hull** (`lamx hullwave opt`) | `~2.8 s` | C99 (`F64`) | `20.8k`-cell Wigley `@grad` steady wave-drag VJP |
| **Single-Phase LES** (`lamx les`) | `~0.5 s` | Metal (`f32`) | 2,600-step tandem foil wake (`332k` cells) |
| **Two-Phase VOF** (`lamx interfoam`) | `~3.3 s` | Metal (`f32`) | `1.11M`-cell breaking hydrofoil (480 steps) |
| **6-DOF Wave Basin** (`lamx seakeeping tank`) | `~46 s` | Metal (`f32`) | 60 s irregular sea (`12k` steps, `164k` 4-wall basin) or 8× Hummingbird head-wave runs |

---

## Repository Structure & Contributor Quickstart

All active solver packages import shared `.lam` / `.lay` physics and math layers from [`stdlib/`](stdlib/) (`core`, `vec`, `stencil3d`, `rootfind`, `waves`, `turbulence`, `lbm`, `vof`, `cutcell`, `mesh`, `roll_damping`, `sdf_brick`, `sdf_foil`, `rigid6dof`) and compile into the 15-crate Rust workspace in [`crates/`](crates/) (`lam-artifacts`, `lam-cad`, `lam-cfd`, `lam-devtools`, `lam-docs`, `lam-hullwave`, `lam-hydro`, `lam-opt`, `lam-render`, `lam-scorecard`, `lam-sdf`, `lam-seakeeping`, `lam-validate`, `lam-vv`, `lamx`, built over `//bazel:lam_rt`).

Bazel automatically builds the pinned `lam` compiler from [`laminate.toml`](laminate.toml) (see [`docs/BAZEL.md`](docs/BAZEL.md)):

```bash
bazel test --config=fast //...        # Fast VM checks + build-graph sync + fast tests
bazel test --config=c99 //...         # VM + C99 parity + focused & validation suites
bazel test --config=metal //...       # Live Apple Silicon Metal GPU checks (macOS)
bazel test --config=grad //...        # Exhaustive @grad FD + VJP parity
bazel test -c opt --config=rust //... # Unified Rust CLI, solver crates & native validation suites
```

See [`AGENTS.md`](AGENTS.md) for contributor conventions, build-graph sync, Metal shader snapshot regeneration, and calibration/blind-validation independence rules.

## License

Laminate Physics source code, scripts, and documentation are MIT-licensed ([`LICENSE`](LICENSE)). Third-party CAD models and experimental datasets under [`validation/sources/`](validation/sources/LICENSE_AUDIT.md) remain under their original upstream licenses — see [`validation/sources/LICENSE_AUDIT.md`](validation/sources/LICENSE_AUDIT.md) for the full manifest.
