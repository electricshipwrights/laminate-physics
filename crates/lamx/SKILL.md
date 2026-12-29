---
name: laminate-physics-cli
description: Run Laminate Physics marine CAD, SDF brick baking, hydrostatics, GZ stability, nonlinear cut-cell hull wave drag, hydrofoil/propeller VLM @grad optimization, self-propulsion, and Lam Studio 3D/2D views via `lamx` and `workflow.toml`.
---

# `lamx` — Laminate Physics CLI & Workflow Runner

Prefer **`lamx --json run <workflow.toml>`** (or `lamx --json run - <<'TOML'`) for multi-step jobs: it keeps `Runtime`, compiled Metal PSOs, and typed `$step_id` artifacts in memory across steps with zero startup or disk-serialization overhead. Use standalone `lamx <domain> <verb>` commands for quick one-off inspections.

## 1. Discover Capabilities, Guides & Schemas

```bash
lamx list                     # Domains, commands, and active GPU/CPU backend
lamx guide workflow           # Annotated guide (workflow | cad | hydro | hull | sdf | hullwave | foil | prop | self-prop | view | all)
lamx schema workflow          # Exact JSON Schema for workflow.toml steps & configs
```

## 2. Preferred: Single-Process `workflow.toml` Co-Design Pipeline

```bash
lamx --json run - --out-dir /tmp/study <<'TOML'
name = "wigley_propulsion_study"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
length = 4.0
beam = 0.8
draft = 0.25
freeboard = 0.20
bake_direct_sdf = true
h_fine = 0.08

[[step]]
op = "hullwave.polar"
id = "drag"
brick = "$hull"
speeds = [1.2, 1.6, 2.0]
free_2dof = true
wetted_area_m2 = 3.1
waterline_length_m = 4.0
out = "drag_polar.table.json"

[[step]]
op = "prop.opt"
id = "opt_prop"
preset = "vp1304"
diam_m = 0.22
n_rps = 18.0
j_adv = 0.90
kt_target = 0.26
out = "opt.prop.json"

[[step]]
op = "prop.polar"
id = "prop_ow"
prop = "$opt_prop"
n_rps = 18.0
j_min = 0.4
j_max = 1.2
out = "prop_ow.table.json"

[[step]]
op = "self_prop.solve"
id = "sp"
polar = "$drag"
prop_curve = "$prop_ow"
wake_frac = 0.12
thrust_ded = 0.08
out = "self_prop.table.json"

[[step]]
op = "prop.mesh"
id = "prop_stl"
prop = "$opt_prop"
out = "prop_blades.stl"
TOML
```

## 3. Standalone One-Off Commands

```bash
lamx --json cad import hull.step -o /tmp/study/hull.stl --metres --mirror-y
lamx --json hullwave steady /tmp/study/wigley.sdf --speed 1.7 --free-2dof
lamx --json foil opt --span 1.6 --chord 0.2 --target-lift 350.0 --speed 3.0 --check-fd
lamx --json prop opt --preset guide-3b --j-adv 1.0 --kt-target 0.295 --check-fd
lamx --json self-prop solve --polar /tmp/study/drag_polar.table.json --diam 0.22
lamx view status
```
