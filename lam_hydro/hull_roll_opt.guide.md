---
title: Differentiable Variational B-Spline Hull & Roll-Damping Co-Design
category: Adjoint Optimization (@grad)
summary: End-to-end @grad thin-plate-fair bicubic B-spline hull solver coupled with Kato skin-friction, Ikeda sectional eddy, forward-speed lift, and bilge-keel viscous roll-damping co-design.
---

# Differentiable Variational B-Spline Hull & Roll-Damping Co-Design (`hull_roll_opt`)

Composes the thin-plate-fair variational bicubic B-spline hull solver of `hull_cad` (`Solver.luSolve`
plus Piegl & Tiller A2.3 cubic evaluation) directly with `stdlib/roll_damping.lam` in a single
`@grad`-differentiable `f64` kernel. Given a hull curve-network system, parametric `(u, v)`
quadrature schedule, and bilge-keel geometry `(bBk, lBk)`, `hull_vbs_roll_hydro_f64` returns
displaced volume, exact 3D wetted surface area, transverse metacentric radius `BM_T`, linear/quadratic/
equivalent viscous roll damping (`B_lin`, `B_quad`, `B_eq`), hydrostatic roll damping ratio
`zetaRoll`, and sectional Ikeda eddy coefficient `B_E20` — with exact reverse-mode `@grad`
sensitivities back to both the B-spline target points `(x, y, z)` and the bilge-keel dimensions.

Under the Force-Ownership Ledger, wave-making roll damping `B_W` is strictly excluded here so the
viscous roll-damping model can be coupled directly with 3D potential-flow radiation in `hullwave`
without double-counting. For general closed-mesh hydrostatics and `GZ` curves use `hydrostatics`;
for standalone B-spline tessellation and SDF baking use `hull_cad`.

## Conventions

- **Axes and units.** SI units (`m`, `s`, `kg`, `N·m·s/rad`, `rad`), all values `f64`. `x` runs
  along the hull with `u`, `y >= 0` is the starboard half-hull mirrored about `y = 0`, and `z` is up
  with calm waterline at `z = zWl`. `v = 0` is the keel row and `v = 1` is the sheer/deck row.
- **Variational B-spline inputs.** `sysX`, `sysY`, `sysZ` (`N * N` `f64`), `fairMat` (`N * N` `f64`),
  `cProjW` (`N * NC` `f64`), `targets` (`3 * NC` `f64`), `baseControls` (`3 * N` `f64`),
  `pinMask{X,Y,Z}` (`N` `f64`), `pinShift{X,Y,Z}` (`N` `f64`), `uKnots` (`nu + 4` `f64`),
  `vKnots` (`nv + 4` `f64`), and `nu` (`i32`) follow the exact layout of `hull_cad`
  (`hull_vbs_solve_f64`). Assemble `sysX/Y/Z` and `cProjW` via `hull_cad` (or pass identity
  matrices with `baseControls` / `targets` directly for a fixed control net).
- **Quadrature schedule (`NS x NG`).**
  - `uSamp` (`NS` `f64`), `uSpans` (`NS` `i32`), `duSamp` (`NS` `f64`): longitudinal station
    parameters in `[0, 1]`, their active cubic knot span indices (`3..nu-1`), and parametric step
    widths (`sum(duSamp) = 1.0`). Physical station width `dxS` and 3D wetted surface Jacobian are
    evaluated live from the solved control net so `x`-target gradients and geometric scale
    invariance are exact.
  - `vSamp` (`NG` `f64`), `vSpans` (`NG` `i32`): girthwise sample points increasing from keel
    (`vSamp[0] = 0.0`) to sheer (`vSamp[NG-1] = 1.0`) and their active knot span indices.
- **`phys` nested tuple.**
  `[[[rho, nuWater], [omega, uFwd]], [[zWl, og], [[bBk, lBk], [phiRef, kxxOverB]]]]`:
  - `rho`: water density (`kg/m^3`), `nuWater`: kinematic viscosity (`m^2/s`, e.g. `1.0e-6`).
  - `omega`: roll circular frequency (`rad/s`); pass `0.0` (or `<= 0.0`) to evaluate frequency-dependent
    damping automatically at the hull's live hydrostatic natural roll frequency `omegaN = sqrt(C_44 / I_44)`.
  - `uFwd`: forward speed `U` (`m/s`, drives Ikeda forward-speed hull lift `B_L` and bilge-keel lift `B_BKL`).
  - `zWl`: waterline elevation (`m`), `og`: distance `zWl - zCG` (`m`, positive when CG is below the waterline).
  - `bBk`, `lBk`: bilge-keel breadth and length (`m`; set `0.0` for bare hull).
  - `phiRef`: reference roll amplitude (`rad`, e.g. `0.1745329` for `10°`) used in stochastic/harmonic
    linearization `B_eq = B_lin + (8 / (3*pi)) * omega * phiRef * B_quad`.
  - `kxxOverB`: roll radius of gyration ratio `k_xx / B_mid` (typically `0.35–0.40`).
- **Output nested tuple.**
  `[[vol, sWet], [[bmT, bLinTot], [[bQuadTot, bEqTot], [zetaRoll, bE20]]]]`:
  - `vol` (`m^3`), `sWet` (`m^2`), `bmT` (`m`), `bLinTot` (`N·m·s/rad`), `bQuadTot` (`N·m·s^2/rad^2`),
    `bEqTot` (`N·m·s/rad`), `zetaRoll` (dimensionless critical damping ratio `B_eq / (2*sqrt(I_44*C_44))`),
    and `bE20` (zero-speed sectional Ikeda eddy quadratic coefficient, `N·m·s^2/rad^2`).

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hull_vbs_roll_hydro_f64` | hull + bilge-keel roll damping, `@grad` | Solves the fair variational B-spline control net, integrates exact waterline-clipped hydrostatics and 3D wetted area, and evaluates Kato friction + Ikeda sectional eddy + forward-speed lift + bilge-keel viscous roll damping (`vol, sWet, bmT, bLinTot, bQuadTot, bEqTot, zetaRoll, bE20`) in one `@grad` pass. |

## Pipeline

1. **Build the fairing system.** Use `hull_cad` (`hull_vbs_metric_f64`, `hull_vbs_fairing_mat_f64`,
   `hull_vbs_constraint_proj_f64`, `hull_vbs_system_axis_f64`) to assemble `sysX`, `sysY`, `sysZ`,
   and `cProjW` for your target hull curve network.
2. **Choose quadrature grids.** Populate `uSamp`, `uSpans`, `duSamp` (`NS` stations, e.g. `15–31`)
   and `vSamp`, `vSpans` (`NG` girth nodes from keel `0` to sheer `1`, e.g. `9–17`).
3. **Evaluate baseline hydrostatics & roll damping.** Call `hull_vbs_roll_hydro_f64` with `bBk = 0`,
   `lBk = 0` for the bare hull, then with candidate bilge-keel dimensions `(bBk, lBk)`.
4. **Co-design with `@grad`.** Call `run_grad` with a cotangent on `zetaRoll` (or a weighted
   combination of `zetaRoll`, `vol`, `sWet`, and `bmT`) to obtain simultaneous gradients with respect
   to `targets` (`out_targets`) and `phys` (`bBk`, `lBk`), and step both hull targets and bilge-keel
   sizing with `step_optimizer`.

## Worked example

The flat-sided 4 m × 1.2 m × 0.4 m V-wedge hull of the `hull_cad` guide (`nu = nv = 4`, one cubic
span each way, keel at `z = -0.4`, sheer half-beam `0.6` at `z = 0.0`), assembled through `hull_cad`
and evaluated with `NS = 5` stations and `NG = 5` girth nodes at `zWl = 0.0`, `og = 0.05 m`,
`phiRef = 10°` (`0.1745329 rad`), `kxxOverB = 0.36`, and `omega = 0` (auto natural frequency).

- Exact wedge volume is `4 * 0.5 * 1.2 * 0.4 = 0.96 m^3`, exact 3D wetted surface area is
  `2 * 4 * sqrt(0.6^2 + 0.4^2) = 5.768882 m^2`, and exact transverse metacentric radius is
  `BM_T = (4 * 1.2^3 / 12) / 0.96 = 0.60 m`.
- Bare-hull equivalent viscous damping is `bEqTot = 1.334 N·m·s/rad` (`zetaRoll = 0.000718`).
  Adding `bBk = 0.04 m`, `lBk = 1.6 m` bilge keels raises `bEqTot` to `53.685 N·m·s/rad` and
  `zetaRoll` to `0.028871`, with exact reverse-mode `@grad` sensitivity
  `d(zetaRoll)/d(bBk) = 0.98873 / m`.

```json lamp-example
[
  {"note": "Assemble the 4x4 flat-wedge fairing system using hull_cad (nu = nv = 4, one cubic span).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 8}, "save": {"knots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$knots", "values": [0, 0, 0, 0, 1, 1, 1, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"span1": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$span1", "values": [3]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 16}, "save": {"iota": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$iota", "values": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"cU": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$cU", "values": [0.0, 0.3333333333, 0.6666666667, 1.0, 0.0, 0.3333333333, 0.6666666667, 1.0, 0.0, 0.3333333333, 0.6666666667, 1.0, 0.0, 0.3333333333, 0.6666666667, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"cV": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$cV", "values": [0.0, 0.0, 0.0, 0.0, 0.3333333333, 0.3333333333, 0.3333333333, 0.3333333333, 0.6666666667, 0.6666666667, 0.6666666667, 0.6666666667, 1.0, 1.0, 1.0, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"cW": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$cW", "values": [1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0, 1000000.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 16}, "save": {"cSide": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$cSide", "values": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"targets": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$targets", "values": [
    0.0, 0.0, -0.4,  1.3333333333, 0.0, -0.4,  2.6666666667, 0.0, -0.4,  4.0, 0.0, -0.4,
    0.0, 0.2, -0.2666666667,  1.3333333333, 0.2, -0.2666666667,  2.6666666667, 0.2, -0.2666666667,  4.0, 0.2, -0.2666666667,
    0.0, 0.4, -0.1333333333,  1.3333333333, 0.4, -0.1333333333,  2.6666666667, 0.4, -0.1333333333,  4.0, 0.4, -0.1333333333,
    0.0, 0.6,  0.0,  1.3333333333, 0.6,  0.0,  2.6666666667, 0.6,  0.0,  4.0, 0.6,  0.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"metric": "id"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_metric_f64",
    "inputs": {"controls": "$targets", "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span1",
    "vSpans": "$span1", "qIdx": "$iota", "nu": 4}, "out": {"out": "$metric"}}},
  {"tool": "read_buffer", "arguments": {"id": "$metric", "count": 3}, "save": {"lRef": "values.2"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_fairing_mat_f64",
    "inputs": {"dofIdx": "$iota", "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span1",
    "vSpans": "$span1", "metric": "$metric", "nu": 4, "mode": 0}}, "save": {"bend": "outputs.out"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_fairing_mat_f64",
    "inputs": {"dofIdx": "$iota", "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span1",
    "vSpans": "$span1", "metric": "$metric", "nu": 4, "mode": 1}}, "save": {"stretch": "outputs.out"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_constraint_proj_f64",
    "inputs": {"dofIdx": "$iota", "uKnots": "$knots", "vKnots": "$knots", "cU": "$cU", "cV": "$cV",
    "cW": "$cW", "cSide": "$cSide", "nu": 4, "nv": 4, "weighted": 1}}, "save": {"cProjW": "outputs.out"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_constraint_proj_f64",
    "inputs": {"dofIdx": "$iota", "uKnots": "$knots", "vKnots": "$knots", "cU": "$cU", "cV": "$cV",
    "cW": "$cW", "cSide": "$cSide", "nu": 4, "nv": 4, "weighted": 0}}, "save": {"cRaw": "outputs.out"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1}, "save": {"one": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$one", "values": [1.0]}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_system_axis_f64",
    "inputs": {"bendMat": "$bend", "stretchMat": "$stretch", "cProjW": "$cProjW", "cRaw": "$cRaw",
    "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span1", "chineLu": "$one", "lRef": "$lRef",
    "params": {"nu": 4, "nv": 4, "stretchW": 0.05, "fadeV": 0.0, "fadeU0": 0.0, "fadeU1": 1.0,
    "fadeTanW": 0.0, "fadeCurvW": 0.0, "symEdge": 0, "symAxis": 1, "rbAxis": -1, "rbWeight": 0.0},
    "axis": 0}, "dims": {"N": 16, "NC": 16}}, "save": {"sysX": "outputs.out"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_system_axis_f64",
    "inputs": {"bendMat": "$bend", "stretchMat": "$stretch", "cProjW": "$cProjW", "cRaw": "$cRaw",
    "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span1", "chineLu": "$one", "lRef": "$lRef",
    "params": {"nu": 4, "nv": 4, "stretchW": 0.05, "fadeV": 0.0, "fadeU0": 0.0, "fadeU1": 1.0,
    "fadeTanW": 0.0, "fadeCurvW": 0.0, "symEdge": 0, "symAxis": 1, "rbAxis": -1, "rbWeight": 0.0},
    "axis": 1}, "dims": {"N": 16, "NC": 16}}, "save": {"sysY": "outputs.out"}},
  {"tool": "run_kernel", "arguments": {"bundle": "hull_cad", "kernel": "hull_vbs_system_axis_f64",
    "inputs": {"bendMat": "$bend", "stretchMat": "$stretch", "cProjW": "$cProjW", "cRaw": "$cRaw",
    "uKnots": "$knots", "vKnots": "$knots", "uSpans": "$span1", "chineLu": "$one", "lRef": "$lRef",
    "params": {"nu": 4, "nv": 4, "stretchW": 0.05, "fadeV": 0.0, "fadeU0": 0.0, "fadeU1": 1.0,
    "fadeTanW": 0.0, "fadeCurvW": 0.0, "symEdge": 0, "symAxis": 1, "rbAxis": -1, "rbWeight": 0.0},
    "axis": 2}, "dims": {"N": 16, "NC": 16}}, "save": {"sysZ": "outputs.out"}},

  {"note": "Auxiliary zero/pin buffers and NS = 5, NG = 5 quadrature grids.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 256}, "save": {"zeroNN": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"zero48": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"zero16": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"pinY": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pinY", "values": [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 5}, "save": {"uSamp": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$uSamp", "values": [0.1, 0.3, 0.5, 0.7, 0.9]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 5}, "save": {"duSamp": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$duSamp", "values": [0.2, 0.2, 0.2, 0.2, 0.2]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 5}, "save": {"spans5": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$spans5", "values": [3, 3, 3, 3, 3]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 5}, "save": {"vSamp": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$vSamp", "values": [0.0, 0.25, 0.5, 0.75, 1.0]}},

  {"note": "Bare wedge hull (bBk = 0, lBk = 0): vol = 0.96 m^3, sWet = 5.7689 m^2, bmT = 0.60 m.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hull_roll_opt", "kernel": "hull_vbs_roll_hydro_f64",
                 "inputs": {"sysX": "$sysX", "sysY": "$sysY", "sysZ": "$sysZ",
                            "fairMat": "$zeroNN", "cProjW": "$cProjW", "targets": "$targets",
                            "baseControls": "$zero48", "pinMaskX": "$zero16", "pinMaskY": "$pinY",
                            "pinMaskZ": "$zero16", "pinShiftX": "$zero16", "pinShiftY": "$zero16",
                            "pinShiftZ": "$zero16", "uKnots": "$knots", "vKnots": "$knots",
                            "uSamp": "$uSamp", "uSpans": "$spans5", "duSamp": "$duSamp",
                            "vSamp": "$vSamp", "vSpans": "$spans5", "nu": 4,
                            "phys": [[[1000.0, 1e-06], [0.0, 0.0]], [[0.0, 0.05], [[0.0, 0.0], [0.1745329252, 0.36]]]]}},
   "expect": {"faultBits": 0,
              "outputs.out._1._1": {"approx": 0.96, "rel": 1e-3},
              "outputs.out._1._2": {"approx": 5.768882, "rel": 1e-3},
              "outputs.out._2._1._1": {"approx": 0.60, "rel": 1e-3},
              "outputs.out._2._2._2._1": {"approx": 0.000718, "rel": 5e-2}}},

  {"note": "Add 4 cm x 1.6 m bilge keels: bEqTot jumps to 53.685 N*m*s/rad and zetaRoll to 0.02887.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hull_roll_opt", "kernel": "hull_vbs_roll_hydro_f64",
                 "inputs": {"sysX": "$sysX", "sysY": "$sysY", "sysZ": "$sysZ",
                            "fairMat": "$zeroNN", "cProjW": "$cProjW", "targets": "$targets",
                            "baseControls": "$zero48", "pinMaskX": "$zero16", "pinMaskY": "$pinY",
                            "pinMaskZ": "$zero16", "pinShiftX": "$zero16", "pinShiftY": "$zero16",
                            "pinShiftZ": "$zero16", "uKnots": "$knots", "vKnots": "$knots",
                            "uSamp": "$uSamp", "uSpans": "$spans5", "duSamp": "$duSamp",
                            "vSamp": "$vSamp", "vSpans": "$spans5", "nu": 4,
                            "phys": [[[1000.0, 1e-06], [0.0, 0.0]], [[0.0, 0.05], [[0.04, 1.6], [0.1745329252, 0.36]]]]}},
   "expect": {"faultBits": 0,
              "outputs.out._2._2._1._2": {"approx": 53.685458, "rel": 2e-2},
              "outputs.out._2._2._2._1": {"approx": 0.028871, "rel": 2e-2}}},

  {"note": "Reverse-mode @grad wrt bilge-keel breadth bBk: d(zetaRoll)/d(bBk) = 0.9887 / m.",
   "tool": "run_grad",
   "arguments": {"bundle": "hull_roll_opt", "kernel": "hull_vbs_roll_hydro_f64",
                 "inputs": {"sysX": "$sysX", "sysY": "$sysY", "sysZ": "$sysZ",
                            "fairMat": "$zeroNN", "cProjW": "$cProjW", "targets": "$targets",
                            "baseControls": "$zero48", "pinMaskX": "$zero16", "pinMaskY": "$pinY",
                            "pinMaskZ": "$zero16", "pinShiftX": "$zero16", "pinShiftY": "$zero16",
                            "pinShiftZ": "$zero16", "uKnots": "$knots", "vKnots": "$knots",
                            "uSamp": "$uSamp", "uSpans": "$spans5", "duSamp": "$duSamp",
                            "vSamp": "$vSamp", "vSpans": "$spans5", "nu": 4,
                            "phys": [[[1000.0, 1e-06], [0.0, 0.0]], [[0.0, 0.05], [[0.04, 1.6], [0.1745329252, 0.36]]]]},
                 "cotangents": {"dOut": [[0.0, 0.0], [[0.0, 0.0], [[0.0, 0.0], [1.0, 0.0]]]]}},
   "expect": {"gradOutputs.out_phys._2._2._1._1": {"approx": 0.988734, "rel": 2e-2}}}
]
```

## Viewing results

- Co-design history: plot `zetaRoll`, `sWet`, `vol`, and `bmT` across optimization iterations with
  `open_view_plot` and `append_plot_points`.
- Hull geometry: pass the updated `targets` through `hull_cad` (`hull_vbs_solve_f64` →
  `hull_vbs_watertight_tris_f32`) and view with `open_view_mesh` or export via `export_stl`.

## Pitfalls

- **Wave-making damping `B_W` is intentionally excluded.** `hull_vbs_roll_hydro_f64` outputs
  viscous roll damping only (Kato + Ikeda + hull lift + bilge keels). Do not compare `zetaRoll`
  directly to total free-roll decay EFD without adding wave-radiation damping `B_W` (e.g. from
  `hullwave` M8 or `seakeeping_strip`).
- **`vSamp[0]` must be `0.0` (the keel).** The kernel evaluates local draft `dS = zWl - pKeel.z`
  at `vSamp[0]`; passing a non-zero starting `v` under-estimates draft and distorts sectional area
  coefficients `sigS` and Ikeda eddy damping.
- **Matching `pinMaskY` and `sysY`.** Just as in `hull_cad`, if `pinMaskY` does not match the
  centreplane rows pinned in `sysY`, the keel moves off `y = 0` with `faultBits = 0`.
- **`omega <= 0` vs. fixed `omega`.** Passing `omega = 0.0` evaluates Kato/Ikeda/BK terms at the
  live natural frequency `omegaN = sqrt(C_44 / I_44)`, which changes as hull shape changes during
  optimization; pass a positive `omega` when matching a forced-oscillation or fixed-frequency test.
- **Midship index `NS / 2`.** Whole-hull Kato radius, `B_L`, and bilge-keel lever arm read midship
  `(bMid, dMid, cmMid)` from station index `NS / 2`; use an odd `NS` spanning bow to stern so
  `NS / 2` sits at midship.
