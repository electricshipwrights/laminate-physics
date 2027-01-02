+++
title = "workflow.toml"
slug = "workflow-toml"
category = "CLI & Workflows"
summary = "Declarative multi-step workflow format for lamx that passes typed meshes, SDFBricks, wave fields, and optimization results in memory between solvers and renderers."
aliases = ["Workflows", "lamx run", "workflow"]
nav_order = 2

[infobox]
subtitle = "Declarative Solver Pipelines"
[[infobox.rows]]
label = "Runner"
value = "`lamx run <file.toml>`"
[[infobox.rows]]
label = "Dry-run check"
value = "`lamx run <file.toml> --dry-run` (`< 5 ms`)"
[[infobox.rows]]
label = "Live viewer"
value = "`--serve` (HTML + SSE over SSH/Tailscale)"
[[infobox.rows]]
label = "Schema inspection"
value = "`lamx schema workflow --list-ops`"
[[infobox.rows]]
label = "Full op guide"
value = "[[CLI & Workflows (lamx)]]"
+++

**`workflow.toml`** is the declarative pipeline format executed by `lamx run`. A workflow file contains an ordered sequence of `[[step]]` tables. Assigning `id = "hull"` to a step registers its typed outputs in memory; downstream steps reference them via `"$hull"` with zero intermediate disk conversion unless you explicitly request `.stl`, `.csv`, `.png`, `.mp4`, or `.vtr` exports.

## Multi-output typed artifacts

A single step can expose multiple compatible views under one `$id`. For example, `hull.solve` with `bake_direct_sdf = true` simultaneously registers:

- a watertight `MeshArtifact` (consumed by `lamx hydro` and clipped-surface [[HullWave]]),
- a `StationsSpec` (consumed by linear strip theory), and
- a format-v2 `SdfBrickArtifact` ([[SDFBrick]], consumed by [[HullWave]], [[InterFoam VOF]], [[6-DOF Seakeeping]], and GPU raymarch rendering).

## Example: geometry → HullWave → VOF warm-start → render

```toml
name = "multi_fidelity_demo"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
bake_direct_sdf = true

[[step]]
op = "hullwave.steady"
id = "hw"
brick = "$hull"
speed = 2.0
free_2dof = true

[[step]]
op = "seakeeping.multifidelity"
id = "tank"
brick = "$hull"
speed = 2.0
duration = 8.0

[[step]]
op = "render.sdf"
brick = "$hull"
out = "preview.png"
```

## Generic parameter sweeps (`op = "sweep"`)

Rather than requiring a separate `*.polar` op for every parameter, `op = "sweep"` runs **any** scalar-producing op over one or more parameter axes (`[v1, v2, ...]` or `{ start, stop, n }`), reuses warm GPU/CPU solvers and `$step_id` artifacts in memory, and collects every numeric output into a canonical `TableArtifact` bound to `$id` (ready for `self_prop.solve`, `view.plot`, or CSV export):

```toml
[[step]]
op = "sweep"
id = "foil_depth_twist"
csv = "foil_grid.csv"

[step.over]
depth_m = [0.25, 0.45]
twist_deg = { start = 0.0, stop = 6.0, n = 4 }

[step.run]
op = "foil.eval"
span = 1.4
chord = 0.18
u_inf = 8.0
```

You can sweep `hullwave.steady` over `speed` or `demihull_offset`, `foil.viscous` over `alpha_deg`, `prop.eval` over `j_adv`, `hydro.eval` over `heel_deg` and `cg_z`, or `interfoam.tank` / `seakeeping.tank` over speed or wave period. Multiple axes execute as a Cartesian product in key order and are validated at `--dry-run` time.

## Smart backend selection (`--backend auto`)

When running a workflow without explicit backend overrides, `lamx` picks the fastest accurate backend per op:

- **Apple Metal GPU (macOS):** 3D grids, forward [[HullWave]], [[SDFBrick]] baking, `lamx render`, `lamx les`, [[InterFoam VOF]], and [[6-DOF Seakeeping]]. Falls back to C99 CPU on Linux.
- **Native IEEE-754 C99 `f64` CPU:** Small station, spline, vortex-lattice, and [[Reverse-mode @grad]] solves default to sub-second `f64` CPU execution unless `--backend metal` is passed.

## Useful flags

- `--dry-run`: Validates TOML syntax, op schemas, and `$step_id` artifact types in `< 5 ms` without launching any kernels.
- `--json`: Emits structured JSON telemetry and per-step wall timings on stdout.
- `--serve`: Starts an in-process HTML + Server-Sent Events live viewer (`--serve-tailscale` binds over Tailscale; `--serve-hold` keeps the page alive after completion) — see [[Visualization (render, serve, view)]].
- `lamx run -`: Reads an ephemeral `workflow.toml` directly from `stdin`.

See [[CLI & Workflows (lamx)]] for all 37 ops, installation options, and validation runners.
