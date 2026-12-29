---
name: laminate-physics-cli
description: Run Laminate Physics marine CAD, SDF brick baking, hydrostatics, GZ stability, @grad hull optimization, and Lam Studio 3D/2D views via `lamx` and `workflow.toml` (replaces low-level `.lamp` MCP buffer calls).
---

# `lamx` — Laminate Physics CLI & Workflow Runner

Prefer **`lamx --json run <workflow.toml>`** (or `lamx --json run - <<'TOML'`) for multi-step jobs: it keeps `Runtime`, compiled Metal PSOs, and typed `$step_id` artifacts in memory across steps with zero startup or disk-serialization overhead. Use standalone `lamx <domain> <verb>` commands for quick one-off inspections.

## 1. Discover Capabilities, Guides & Schemas

```bash
lamx list                     # Domains, commands, and active GPU/CPU backend
lamx guide workflow           # Annotated workflow.toml guide (workflow | cad | hydro | hull | sdf | view | all)
lamx schema workflow          # Exact JSON Schema for workflow.toml steps & configs
```

## 2. Preferred: Single-Process `workflow.toml` Pipeline

```bash
lamx --json run - --out-dir /tmp/study <<'TOML'
name = "wigley_study"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
length = 4.0
beam = 0.8
draft = 0.25
freeboard = 0.20
stl = "wigley.stl"

[[step]]
op = "sdf.bake"
id = "sdf"
mesh = "$hull"
resolution = 64
sym_y = true
out = "wigley.sdf"

[[step]]
op = "hydro.opt"
id = "opt"
stations = "$hull"
zwl = 0.0
check_fd = true
out = "wigley_opt.stations.json"

[[step]]
op = "hydro.gz"
id = "gz"
stations = "$opt"
disp = 0.22
lcg = 0.0
kg = -0.05
out = "wigley_gz.table.json"

[[step]]
op = "view.plot"
table = "$gz"
x = "heel_deg"
y = "gz_m"
window_id = "wigley_gz"
if_connected = true
TOML
```

## 3. Standalone One-Off Commands

```bash
lamx --json cad import hull.step -o /tmp/study/hull.stl --metres --mirror-y
lamx --json artifact inspect /tmp/study/wigley.stl
lamx --json sdf inspect /tmp/study/wigley.sdf --probe 0,0,-0.05
lamx --json hydro eq /tmp/study/wigley_opt.stations.json --disp 0.22 --lcg 0.0 --kg -0.05
lamx view status
lamx view snapshot --id wigley_gz -o /tmp/study/gz_plot.png --ssaa 4
```
