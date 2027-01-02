+++
title = "Wigley Hull"
slug = "wigley-hull"
category = "Benchmarks"
summary = "Classical parabolic mathematical hull used across Laminate Physics to validate steady wave resistance (Kajitani 1983) and 6-DOF head-seas seakeeping (Journee 1992 Wigley IV)."
aliases = ["Wigley", "Wigley IV", "Kajitani 1983", "Journee 1992"]
nav_order = 1

[infobox]
subtitle = "Classical Parabolic Towing-Tank Benchmark"
[[infobox.rows]]
label = "Geometry"
value = "Analytic parabolic hull (`preset = \"wigley\"`)"
[[infobox.rows]]
label = "Calm-water EFD"
value = "Kajitani et al. (1983) — 6 speeds"
[[infobox.rows]]
label = "Seakeeping EFD"
value = "Journée (1992) Wigley IV — head seas"
[[infobox.rows]]
label = "Split status"
value = "Calibration / Dev (Journée VOF) & Blind (Strip)"
[[infobox.rows]]
label = "Solvers tested"
value = "Hydrostatics, [[HullWave]], Strip Theory, [[6-DOF Seakeeping]]"
[[infobox.rows]]
label = "Example workflow"
value = "`crates/lamx/examples/wigley_study.workflow.toml`"
+++

The **Wigley hull** is a classical mathematical ship form whose half-breadth is defined analytically by parabolic waterlines and parabolic cross-sections. Because its exact geometry has zero CAD ambiguity and decades of published towing-tank measurements exist, it serves as Laminate Physics's foundational cross-tier benchmark from Tier-0 hydrostatics through Tier-3 [[6-DOF Seakeeping]].

## Analytical geometry

For length *L*, beam *B*, and draft *T*, the standard Wigley surface is given by:

```text
y(x, z) = (B / 2) * (1 - (2x / L)^2) * (1 - (z / T)^2)
```

In `lamx`, `hull.solve` with `preset = "wigley"` generates the exact B-spline surface, watertight `.stl` mesh, 2D station table, and format-v2 [[SDFBrick]] in one step inside a [[workflow.toml]] file.

## Cross-solver validation results

| Solver | Benchmark dataset | Key findings |
|---|---|---|
| **[[Hydrostatics & Hull CAD\|Hydrostatics]] (`lamx hydro`)** | Exact analytical displaced volume | Within `0.06%` of exact analytical volume |
| **[[HullWave]] (steady cut-cell & WLS)** | Kajitani et al. (1983), free to sink & trim | Meets `6/6` speeds within `15%` (`−11.4%` to `+7.3%`; `+0.5%` at *F*<sub>n</sub> = 0.408). Clipped-surface WLS also fixes cut-cell staircase trim sign at *F*<sub>n</sub> = 0.30 (`−0.028°` bow-up vs `+0.047°`). |
| **[[Strip Theory & Roll Co-Design\|Strip Theory]] (`lamx seakeeping rao`)** | Journée (1992) Wigley IV (Blind EFD) | Meets `5/6` heave RAO targets in milliseconds; linear theory omits nonlinear steepness. |
| **[[6-DOF Seakeeping]] (2-phase VOF)** | Journée (1992) Wigley IV (deep water) | Meets `10/11` EFD targets: heave RAO within `≤ 4.6%`, added resistance σ<sub>aw</sub> within `≤ 8.6%`, calm hydrostatics within `≤ 0.84%`. |

## Calibration vs. blind role

Because Journée's Wigley IV wave-basin cases were used while tuning Egorov free-surface turbulence damping and [[GCIBM]] cut-cell interface parameters, `journee_1992_wigley.json` is recorded in `validation/CALIBRATION_MANIFEST.json` as informing those closures (see [[Blind vs. Calibration Split]]). Independent blind seakeeping accuracy is checked separately on held-out hulls such as [[DTMB 5415]], KCS, and ONR Tumblehome.

## Running locally

The bundled quick-start workflow runs hydrostatics and steady wave drag on the Wigley hull out of the box:

```bash
lamx run crates/lamx/examples/wigley_study.workflow.toml --serve
```
