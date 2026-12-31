---
name: laminate-physics-cli
description: Run Laminate Physics marine CAD, SDF brick baking, SE(3) mesh hydrostatics & GZ stability, nonlinear cut-cell hull wave drag & @grad shape optimization, hydrofoil/propeller VLM @grad optimization, self-propulsion, 6-DOF seakeeping/roll/FSI co-design, multi-fidelity HullWave->VOF warm-start, single-phase LES wakes, two-phase InterFoam VOF/GCIBM CFD (including 3D viscous hydrofoil polars), headless PNG/APNG/MP4/storyboard & sequence rendering, ParaView .vtr export, live remote HTML/SSE viewer (`lamx serve` & in-process `--serve` over Tailscale/SSH), 21 native Rust validation suites (`lamx validate`), and Lam Studio 3D/2D live views (`lamx view`) via `lamx` and `workflow.toml`.
---

# `lamx` — Laminate Physics CLI & Workflow Runner

Prefer **`lamx --json run <workflow.toml>`** (or `lamx --json run - <<'TOML'`) for multi-step jobs: it keeps `Runtime`, compiled Metal PSOs, and typed `$step_id` artifacts in memory across steps with zero startup or disk-serialization overhead. Use standalone `lamx <domain> <verb>` commands for quick one-off inspections.

## 0. Install & Diagnostics

```bash
# Install prebuilt standalone `lamx` + validation data (macOS arm64 & Linux x86_64)
curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash
curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash -s -- --install-skill agents

# Or build & install standalone `lamx` from source via Bazel (~/.local/bin/lamx)
bazel run -c opt //:install_lamx -- --install-skill agents

# Check active GPU/CPU backend, validation data discovery, ffmpeg & Lam Studio
lamx doctor
lamx doctor --strict          # exits non-zero if validation data is missing
lamx --json doctor

# Print or install this embedded SKILL.md from any directory (no repo checkout needed)
lamx skill
lamx skill --install --target claude   # or `agents`, `gemini`, `all`, or `--dir <path>`
```

## 1. Discover Capabilities, Guides & Schemas

```bash
lamx list                                # Domains, commands, and active GPU/CPU backend
lamx guide workflow                      # Annotated guide (workflow | cad | hydro | hull | sdf | hullwave | foil | prop | self-prop | seakeeping | les | interfoam | validate | render | serve | view | all)
lamx schema workflow --list-ops          # Compact list of all 40 workflow.toml step ops
lamx schema workflow --op hullwave.steady  # Compact JSON Schema (~1 KB) for one op + referenced defs
lamx schema workflow                     # Full JSON Schema (~113 KB) for workflow.toml steps & configs
lamx run study.workflow.toml --dry-run   # Validate TOML syntax & $step_id types without running kernels
```

> **Physics tips for `hullwave.steady` / `hullwave.polar`:** Pass `mesh = "$hull"` alongside `brick = "$hull"` so surface WLS integration and ITTC-57 friction drag are active. With `free_2dof = true`, match `mass_kg` to `hydro.eval`'s displaced mass (`volume * rho`) or omit it for default displacement, and verify `sinkage_m` and `fz_n`.

## 2. Preferred: Single-Process `workflow.toml` Co-Design Pipeline

```bash
lamx --json run - --out-dir /tmp/study <<'TOML'
name = "wigley_seakeeping_propulsion_study"

[[step]]
op = "seakeeping.roll_opt"
id = "roll_hull"
preset = "wigley"
zeta_target = 0.085
u_fwd_mps = 1.2
out = "roll_opt.vbs.json"

[[step]]
op = "hull.solve"
id = "hull"
vbs = "$roll_hull"
bake_direct_sdf = true
h_fine = 0.08

[[step]]
op = "seakeeping.strip_opt"
id = "seakeep_hull"
stations = "$hull"
hs_m = 0.12
tp_s = 1.5
heading_deg = 135.0
speed_mps = 1.2
out = "seakeep_opt.stations.json"

[[step]]
op = "seakeeping.irregular"
id = "sea_eval"
stations = "$seakeep_hull"
hs_m = 0.12
tp_s = 1.5
heading_deg = 135.0
speed_mps = 1.2

[[step]]
op = "hullwave.polar"
id = "drag"
brick = "$hull"
mesh = "$hull"
speeds = [1.2, 1.6, 2.0]
free_2dof = true
wetted_area_m2 = 3.1
waterline_length_m = 4.0
out = "drag_polar.table.json"

[[step]]
op = "self_prop.solve"
id = "sp"
polar = "$drag"
diam_m = 0.22
out = "self_prop.table.json"
TOML
```

## 3. Standalone One-Off Commands

```bash
lamx --json cad import hull.step -o /tmp/study/hull.stl --metres --mirror-y
lamx --json hydro eval /tmp/study/hull.stl --cg-z 0.0 --heel-deg 10.0
lamx --json hydro gz /tmp/study/hull.stl --disp 0.22 --lcg 0.0 --kg -0.05 --csv /tmp/study/gz.csv
lamx --json hydro opt /tmp/study/hull.stl --cg-z 0.0 --check-fd -o /tmp/study/hull_opt.stl
lamx --json hullwave steady /tmp/study/wigley.sdf --mesh /tmp/study/wigley.stl --speed 1.7 --free-2dof --wave-out /tmp/study/hw_wake
lamx --json hullwave opt /tmp/study/wigley.sdf --speed 1.7 --free-2dof --check-fd -o /tmp/study/wigley_opt.sdf
lamx --json hullwave seakeeping /tmp/study/wigley.sdf --mesh /tmp/study/wigley.stl --speed 1.08 --wave-amp 0.02 --wave-len 3.75 --steps 20 -o /tmp/study/td_hist.table.json
lamx --json hullwave seakeeping /tmp/study/wigley.sdf --speed 1.08 --wave-amp 0.02 --wave-len 3.75 --steps 20 --grad
lamx --json seakeeping rao --preset journee-iv --speed 1.085 --headings 90,135,180
lamx --json seakeeping irregular --preset s175 --hs 4.0 --tp 10.0 --heading-deg 135 --speed 8.0
lamx --json seakeeping roll-opt --preset wigley --zeta-target 0.085 --check-fd
lamx --json seakeeping tank --brick /tmp/study/wigley.sdf --stretched --steps 15 --speed 1.0 --wave-amp 0.02 --vtr /tmp/study/tank.vtr --field-out /tmp/study/tank --wave-out /tmp/study/wake --iso-stl /tmp/study/free_surface.stl
lamx --json seakeeping multifidelity /tmp/study/wigley.sdf --speed 1.2 --steps 40 --free-2dof --compare-cold --vtr /tmp/study/mf.vtr -o /tmp/study/mf.table.json
lamx --json seakeeping tank --brick /tmp/study/wigley.sdf --steps 60 --speed 1.0 --hs 0.06 --tp 1.5 --spread-deg 15 --free-heave-pitch --frame-every 5 --layout split --apng /tmp/study/irreg_sea.apng --storyboard /tmp/study/irreg_storyboard.png
lamx --json les tgv --nx 32 --re 1600 --sgs vreman --steps 40 --vtr /tmp/study/tgv.vtr
lamx --json interfoam dambreak --preset marin --dx 0.05 --steps 20 --frame-every 2 --apng /tmp/study/marin.apng --storyboard /tmp/study/marin_sb.png --snapshots-dir /tmp/study/marin_snaps
lamx --json interfoam tank --brick /tmp/study/wigley.sdf --speed 1.25 --dx 0.08 --steps 20 --stretched --frame-every 2 --layout split --apng /tmp/study/tow.apng --storyboard /tmp/study/tow_sb.png --snapshots-dir /tmp/study/tow_snaps
lamx --json interfoam foil-polar --preset amc-naca0009 --re 1.0e6 --alphas 0,2,4,6 --stretched -o /tmp/study/amc_polar.table.json
lamx --json render sdf /tmp/study/wigley.sdf --wave /tmp/study/wake.wave.json --ssaa 2 --show-lines -o /tmp/study/hull_wake.png
lamx --json render slice /tmp/study/tank.field.json --field alpha --axis y --coord 0.0 -o /tmp/study/slice_alpha.png
lamx --json render wave /tmp/study/wake.wave.json -o /tmp/study/wave_eta.png
lamx --json render isosurface /tmp/study/tank.field.json --field alpha --iso 0.5 -o /tmp/study/free_surface.stl
lamx --json render sequence /tmp/study/tow_snaps --brick /tmp/study/wigley.sdf --layout split --slice-field u_mag --apng /tmp/study/tow_vel.apng --storyboard /tmp/study/tow_vel_sb.png
# 17 native Rust validation suites (14 scorecard + standalone hydro_m1, stokes2, vlm_unsteady): m1, strip, self_propulsion, hullwave_grad, hullwave_grad_td, hullwave_vlm, hullwave_vlm_grad, hull_cad, prop_cad, vof_swirl, les_tgv, solution_verification, mms_consistency, uq_ensemble, hydro_m1, stokes2, vlm_unsteady
lamx validate list
lamx validate run strip --bench-gpu --json-out /tmp/study/strip.json
lamx validate all --tier fast
lamx serve /tmp/study/tow_snaps --brick /tmp/study/wigley.sdf --tailscale --port 8765
lamx serve /tmp/study/baseline.sdf --compare /tmp/study/opt.sdf --tailscale
lamx seakeeping tank --brick /tmp/study/wigley.sdf --stretched --free-heave-pitch --steps 200 --frame-every 4 --serve --serve-tailscale --serve-hold
lamx interfoam tank --brick /tmp/study/wigley.sdf --speed 1.25 --dx 0.08 --steps 40 --stretched --frame-every 2 --serve --serve-tailscale --serve-hold
lamx hullwave opt /tmp/study/wigley.sdf --speed 1.7 --free-2dof --serve --serve-tailscale --serve-hold
lamx run /tmp/study/study.workflow.toml --serve --serve-tailscale --serve-hold
lamx view status
lamx view sdf /tmp/study/wigley.sdf --wave /tmp/study/wake.wave.json --mode shaded --show-lines
lamx view play /tmp/study/wigley.sdf --waves-dir /tmp/study/tow_snaps --fps 15 --loops 2 --show-lines
```
