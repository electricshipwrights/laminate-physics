+++
title = "CLI & Workflows (lamx)"
slug = "lamx"
category = "CLI & Workflows"
summary = "Complete guide to the standalone lamx CLI: installation, all 37 workflow.toml operations organized by engineering domain (including generic parameter sweeps), shared lam-artifacts schemas, 37 native validation suites, Rust crate layout, and the local Qwen + Pi agent harness."
aliases = ["lamx", "CLI", "lamx validate", "lam-artifacts", "Local Agent Harness"]
nav_order = 1
wide = true

[infobox]
subtitle = "Unified Standalone CLI"
[[infobox.rows]]
label = "Platforms"
value = "macOS arm64 (Metal + C99), Linux x86_64 (C99)"
[[infobox.rows]]
label = "Workflow ops"
value = "37 typed ops (incl. generic `sweep`) across 15 Rust crates"
[[infobox.rows]]
label = "Validation"
value = "37 native Rust suites (`15` fast + `22` full)"
[[infobox.rows]]
label = "Discovery"
value = "`lamx doctor`, `lamx guide`, `lamx schema`, `lamx skill`"
[[infobox.rows]]
label = "Related"
value = "[[workflow.toml]], [[Visualization (render, serve, view)]], [[Building with Bazel]]"
+++

**`lamx`** is the standalone command-line interface for Laminate Physics—bundling CAD import, hydrostatics, hull wave resistance, seakeeping, lifting foils, propellers, submerged wakes, two-phase VOF CFD, headless/remote visualization, and native V&V suites into a single relocatable binary. Every command supports `--json` stdout, deterministic exit codes, built-in guides (`lamx guide`), and JSON Schemas (`lamx schema`).

## Install & discovery

```bash
# Prebuilt release install (macOS arm64 with Metal + C99, or Linux x86_64 with C99)
curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash

# Also install the embedded SKILL.md for Claude Code / Codex / Gemini
curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash -s -- --install-skill agents

# Verify GPU/CPU backend, validation baselines, ffmpeg & Lam Studio
lamx doctor
lamx list
lamx guide workflow
lamx schema workflow --list-ops
lamx schema workflow --op sweep
```

For declarative pipelines, `$step_id` in-memory artifact passing, generic `op = "sweep"` parameter grids, `--dry-run`, and `--backend auto`, see [[workflow.toml]]. For `lamx render`, `lamx serve`, and `lamx view`, see [[Visualization (render, serve, view)]].

## All 37 `workflow.toml` operations (by engineering domain)

### 1. Geometry & CAD (4)

| `workflow.toml` op | CLI Command | Mode / Corpus | What it computes |
|---|---|---|---|
| `cad.import` | `lamx cad import` | Pure Rust (`lam-cad`) | Parses STEP/IGES/Rhino 3DM NURBS B-Reps; sews shells, heals normals, mirrors half-hulls → watertight `.stl` |
| `hull.solve` | `lamx hull solve` | Metal/C99 `@grad` (`hull_cad.lay`) | Variational bicubic B-spline hull (`wigley`, `warped-planing`, `.vbs.json`) → mesh, stations, optional direct GPU [[SDFBrick]] |
| `sdf.bake` | `lamx sdf bake` | Metal/C99 (`sdf_mesh_bake.lay`) | Bakes closed `.stl` meshes into format-v2 two-level `8×8×8` + coarse [[SDFBrick]] (`--sym-y`) |
| `sdf.inspect` | `lamx sdf inspect` | Host (`lam-sdf`) | Audits [[SDFBrick]] metadata, block occupancy, footprint, and φ(*x*,*y*,*z*) probes |

### 2. Hydrostatics & Stability (5)

| `workflow.toml` op | CLI Command | Mode / Corpus | What it computes |
|---|---|---|---|
| `hydro.preset` | `lamx hydro preset` | CPU `f64` (`lam-hydro`) | Generates closed outward-oriented reference meshes (`barge`, `wigley`) |
| `hydro.eval` | `lamx hydro eval` | Metal/C99 `@grad` (`hydrostatics.lay`) | Exact `SE(3)` volume, `CB`, `S_wet`, `A_wp`, `BM_T`, `BM_L`, and `@grad` stiffness ([[Hydrostatics & Hull CAD]]) |
| `hydro.eq` | `lamx hydro eq` | Metal/C99 (`hydrostatics.lay`) | Coupled 2-DOF damped-Newton free-trim equilibrium `(dz, trim)` and `GZ` |
| `hydro.gz` | `lamx hydro gz` | Metal/C99 (`hydrostatics.lay`) | Sweeps free-trim `GZ(φ)` across heel angles (`GM_T`, peak GZ, AVS) |
| `hydro.opt` | `lamx hydro opt` | Metal/C99 `@grad` (`hydrostatics.lay`) | Optimizes longitudinal beam bands via `@grad` L-BFGS-B to maximize `BM_L` at constant volume |

### 3. Hull Resistance & Waves (3)

| `workflow.toml` op | CLI Command | Mode / Corpus | What it computes |
|---|---|---|---|
| `hullwave.steady` | `lamx hullwave steady` | Metal/C99 `@grad` (`hullwave*.lay`) | 3D nonlinear σ-grid wave drag, optional M6 WLS & dry-transom BC, 2-DOF squat/trim, `--grad` ([[HullWave]]; wrap in `sweep` for speed polars) |
| `hullwave.opt` | `lamx hullwave opt` | Metal/C99 `@grad` (`hullwave_grad*.lay`) | Volume-conserving [[SDFBrick]] hull morph optimization via [[Reverse-mode @grad]] L-BFGS-B |
| `interfoam.tank` | `lamx interfoam tank` | Metal/C99 (`interfoam.lay`) | Sharp-[[GCIBM]] rectilinear stretched towing tank with `k–ω SST` or Vreman LES & MYC-PLIC ([[InterFoam VOF]]) |

### 4. Seakeeping & Roll (7)

| `workflow.toml` op | CLI Command | Mode / Corpus | What it computes |
|---|---|---|---|
| `seakeeping.rao` | `lamx seakeeping rao` | Metal/C99 `@grad` (`seakeeping_strip.lay`) | 6-DOF STF strip-theory RAOs, Ikeda roll damping, added resistance ([[Strip Theory & Roll Co-Design]]) |
| `seakeeping.irregular` | `lamx seakeeping irregular` | Metal/C99 `@grad` (`seakeeping_strip.lay`) | Directional JONSWAP spectrum RMS motions, bow acceleration, MSI, Ochi slamming |
| `seakeeping.strip_opt` | `lamx seakeeping strip-opt` | Metal/C99 `@grad` (`seakeeping_strip.lay`) | Optimizes longitudinal station beams in irregular seas at fixed volume |
| `seakeeping.roll_opt` | `lamx seakeeping roll-opt` | Metal/C99 `@grad` (`hull_roll_opt.lay`) | Co-designs B-spline hull + bilge-keel roll damping while preserving `GM_T` |
| `hullwave.seakeeping` | `lamx hullwave seakeeping` | Metal/C99 `@grad` (`hullwave_grad_td.lay`) | Coupled 6-DOF RK4 + GMG potential seakeeping with implicit added mass & Revolve `--grad` |
| `seakeeping.tank` | `lamx seakeeping tank` | Metal/C99 (`seakeeping.lay`) | Stage-2 stretched hybrid `k–ω SST` + MYC-PLIC 6-DOF wave basin ([[6-DOF Seakeeping]]) |
| `seakeeping.multifidelity` | `lamx seakeeping multifidelity` | Metal/C99 (`hullwave` + `seakeeping`) | Projects steady [[HullWave]] fields directly into Stage-2 stretched VOF (~2.45× faster spin-up) |

### 5. Appendages, Propulsion & Submerged Wakes (8)

Hydrofoils, propellers, hull–propeller powering, and single-phase submerged wakes are grouped together so you can step cleanly from VLM to viscous CFD on the same appendage. Wrap `foil.eval`, `foil.viscous`, or `prop.eval` in `op = "sweep"` for angle-of-attack, depth, or open-water *J* curves.

| `workflow.toml` op | CLI Command | Mode / Corpus | What it computes |
|---|---|---|---|
| `foil.eval` | `lamx foil eval` | Metal/C99 `@grad` (`hullwave_vlm_grad.lay`) | 3D horseshoe VLM lift, induced + profile drag, pitching moment, Wadlin free-surface images |
| `foil.opt` | `lamx foil opt` | Metal/C99 `@grad` (`hullwave_vlm_grad.lay`) | Optimizes spanwise foil twist via VLM `@grad` at target lift & submergence |
| `foil.viscous` | `lamx foil viscous` | Metal/C99 (`interfoam.lay`) | Stretched-grid 3D viscous water-tunnel hydrofoil evaluation (`k–ω SST` / LES, `amc-naca0009`, `helmbold-ar4\|6`) |
| `prop.eval` | `lamx prop eval` | Metal/C99 (`prop_vlm_grad.lay`) | Single-point open-water propeller VLM (*K*<sub>T</sub>, 10*K*<sub>Q</sub>, η<sub>O</sub>, thrust, torque) — composable with `sweep` for `self_prop.solve` |
| `prop.opt` | `lamx prop opt` | Metal/C99 `@grad` (`prop_vlm_grad.lay`) | Radial propeller pitch/camber optimization for max η<sub>O</sub> at target *K*<sub>T</sub> ([[Propellers & Self-Propulsion]]) |
| `prop.mesh` | `lamx prop mesh` | Metal/C99 (`prop_cad.lay`) | Lofts NACA `a=0.8` blades along pitch/rake/skew helices into watertight `.stl` |
| `self_prop.solve` | `lamx self-prop solve` | CPU `f64` `@grad` (`self_propulsion.lay`) | ITTC-78 hull–propeller equilibrium: shaft RPM, thrust/torque, delivered power |
| `les.wake` | `lamx les wake` | Metal/C99 (`les.lay`) | Single-phase 3D D3Q19 LBM turbulent wakes behind submerged [[SDFBrick]] bodies or analytic foils ([[Single-Phase LES]]) |

### 6. Workflow Control (`sweep`) & Visualization (10)

| `workflow.toml` op | CLI Command | Mode / Corpus | What it computes |
|---|---|---|---|
| `sweep` | `lamx run` | Host orchestrator (`workflow.rs`) | Runs any scalar-producing op over a 1D or N-D parameter grid (`[v1, v2]` or `{ start, stop, n }`) and collects all numeric outputs into a `TableArtifact` ([[workflow.toml]]) |
| `render.sdf` | `lamx render sdf` | Metal/C99 (`sdf_raymarch.lay`) | Headless 3D SDF + wave raymarch PNG with HDR SSAA ([[Visualization (render, serve, view)]]) |
| `render.slice` | `lamx render slice` | Pure Rust (`lam-render`) | 2D orthogonal CFD slice PNG (`alpha`, velocity, vorticity, pressure, eddy viscosity, SDF) |
| `render.wave` | `lamx render wave` | Pure Rust (`lam-render`) | Top-down wave elevation η(*x*,*y*) heatmap PNG |
| `render.isosurface` | `lamx render isosurface` | Pure Rust (`lam-artifacts`) | Extracts oriented 3D Surface Nets `.stl` isosurfaces (e.g., α = 0.5 free surface) |
| `render.sequence` | `lamx render sequence` | Metal/C99 (`lam-render`) | Re-renders saved `snapshots_dir` into APNG, MP4, or storyboard PNG |
| `view.mesh` / `view.sdf` / `view.plot` / `view.snapshot` | `lamx view` | macOS IPC (`stage_client`) | Streams meshes, SDF raymarch windows, plots, and snapshots to Lam Studio |

## Shared artifact formats (`lam-artifacts`)

All artifacts use SI units (`m`, `kg`, `s`, `N`, explicit `rad`/`deg`) and body-frame convention `+x` forward/bow, `+y` port, `+z` up, φ < 0 inside solid. Inspect any file with `lamx artifact inspect <path>` or print its schema with `lamx schema <name>`:

| Artifact | On-Disk Format | Produced By → Consumed By |
|---|---|---|
| `MeshArtifact` | Binary `.stl` | `cad.import`, `hull.solve`, `prop.mesh`, `render.isosurface` → `sdf.bake`, `hydro.*`, `view.mesh` |
| `SdfBrickArtifact` (v2) | `<stem>.{json,blocks.bin,pool.bin,coarse.bin}` | `sdf.bake`, `hull.solve` → `hullwave.*`, `seakeeping.{tank,multifidelity}`, `les.wake`, `interfoam.tank`, `render.sdf`, `view.sdf` |
| `VbsHullSpec` / `StationsSpec` | `.vbs.json`, `.stations.json` | `hull.solve`, `roll_opt`, `strip_opt` → `seakeeping.{rao,irregular,strip_opt,roll_opt}` |
| `FoilWingSpec` / `PropSpec` | `.foil.json`, `.prop.json` | `foil.opt`, `prop.{eval,opt}` → `foil.eval`, `prop.{eval,mesh}` |
| `TableArtifact` | `.table.json` (+ `.csv`) | `sweep`, `hydro.gz`, `seakeeping.rao`, time histories → `self_prop.solve`, `view.plot`, `lamx serve` |
| `VolumeFieldArtifact` | `<stem>.field.{json,bin}` (+ `.vtr`) | `seakeeping.*`, `les.*`, `interfoam.*` → `render.{slice,isosurface,sequence}`, ParaView |
| `WaveFieldArtifact` | `<stem>.wave.{json,bin}` | `hullwave.steady`, `seakeeping.*`, `interfoam.*` → `render.{sdf,wave,sequence}`, `view.{sdf,play}` |
| `SequenceManifest` | `<dir>/sequence.json` + frames | `seakeeping.tank`, `interfoam.*` (`--snapshots-dir`) → `render.sequence`, `lamx serve`, `view.play` |

## Native validation runners (`lamx validate`)

`crates/lam-validate` runs **37 verification and empirical validation suites** (`15` fast + `22` full) natively in Rust on compiled C99 and Metal bindings:

- **15 fast suites:** `m1`, `hydro_m1`, `mms_consistency`, `solution_verification`, `hull_cad`, `prop_cad`, `hullwave_grad`, `hullwave_grad_td`, `hullwave_vlm`, `hullwave_vlm_grad`, `vlm_unsteady`, `stokes2`, `strip`, `self_propulsion`, `uq_ensemble`.
- **22 full suites:** `vof_swirl`, `dambreak`, `les_tgv`, `les_tandem`, `lbm_sdf`, `roll_hulme`, `hullwave_cad_seakeeping`, `lit_potential`, `sdf_grid`, `local_fields`, `u1_foil`, `lit_pass2`, `stretched_grid`, `lit_viscous`, `hullwave_coupled`, `hummingbird`, `hullwave_seakeeping`, `hullwave_foiling_efd`, `hullwave_m1`, `hullwave_rk4`, `hullwave_steady`, `hullwave_surface`.

## Rust crate layout

All crates build hermetically via [[Building with Bazel]] (`rules_rust`, edition 2024):

- **`//bazel:lam_rt`** — Unified C99 CPU & Apple Metal GPU `Runtime`, `Buffer<T>`, lazy PSO compile, `FaultBits`, split-tape `@grad` VJPs.
- **`lam-artifacts` & `lam-opt`** — Canonical serde + JSON-Schema artifacts, `.vtr`, Surface Nets, pure-Rust PNG/APNG, projected L-BFGS-B + FD verifier.
- **`lam-cad` & `lam-sdf`** — Zero-`unsafe` STEP/IGES/3DM NURBS B-Rep importer and GPU mesh-to-[[SDFBrick]] baker.
- **`lam-hydro`, `lam-hullwave`, `lam-seakeeping`, `lam-cfd`** — Domain solver drivers across all four fidelity tiers.
- **`lam-render`, `lam-validate`, `lam-scorecard`, `lam-devtools`, `lam-docs`, `lamx`** — Rendering, V&V suites, automated scorecard, build-graph/coverage auditors, this wiki generator, and the unified CLI binary.

## Local Agent Harness (Qwen + Pi)

With `lamx` on `$PATH`, you can drive it locally with a multimodal Qwen3.5 model served via `llama.cpp` and the [Pi](https://pi.dev/) coding agent (`integrations/pi-lamx/`). The `lamx.ts` extension exposes compact ~1 KB `lamx_op_schema` lookups, `lamx_guide`, and `lamx_workflow` (which runs `--dry-run` before kernels and surfaces generated PNG renders for visual inspection):

| Preset | Model + Vision Projector | Size | Target Hardware |
|---|---|---|---|
| `iq4xs` (default) | `Qwen3.5-35B-A3B-UD-IQ4_XS` + `mmproj-F16` | ~18.4 GB | 36 GB Macs (leaves Metal headroom) |
| `q4km` | `Qwen3.5-35B-A3B-Q4_K_M` + `mmproj-F16` | ~22.9 GB | 48 GB+ unified memory |
| `9b` | `Qwen3.5-9B-IQ4_XS` + `mmproj-F16` | ~6.1 GB | 16–24 GB unified memory |

```bash
# One-command setup (requires lamx on $PATH; pass --model 9b or --pi-only as needed)
curl -fsSL https://raw.githubusercontent.com/electricshipwrights/laminate-physics/main/scripts/setup_local_agent.sh | bash
pi
```
