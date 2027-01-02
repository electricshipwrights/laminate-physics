+++
title = "Mean V"
slug = "mean-v"
category = "Verification & Validation"
summary = "Continuous Oberkampf & Trucano (2002) validation metric V in [0, 1] used across Laminate Physics's automated V&V scorecard so errors never cancel across signs."
aliases = ["V metric", "Scorecard", "Oberkampf & Trucano"]
nav_order = 2

[infobox]
subtitle = "Continuous V&V Accuracy Metric"
[[infobox.rows]]
label = "Definition"
value = "`V = 1 - (1/n) Σ tanh(|y_i - Y_i| / s_i)`"
[[infobox.rows]]
label = "Reference"
value = "Oberkampf & Trucano (2002), Eq. 16"
[[infobox.rows]]
label = "Empirical overall"
value = "**{{scorecard.emp_mean_v}}** (n = {{scorecard.emp_n}})"
[[infobox.rows]]
label = "Blind EFD overall"
value = "**{{scorecard.blind_mean_v}}** (n = {{scorecard.blind_n}})"
[[infobox.rows]]
label = "Verification overall"
value = "**{{scorecard.verif_mean_v}}** (n = {{scorecard.verif_n}})"
[[infobox.rows]]
label = "Full dashboard"
value = "[Mean V Scorecard](scorecard.html)"
+++

**Mean V** is the continuous validation accuracy metric used throughout Laminate Physics's automated scorecard (`crates/lam-scorecard`, rendered at [Scorecard](scorecard.html)). Following Oberkampf & Trucano (2002, Eq. 16)[^1], it maps the normalized absolute discrepancy between a solver prediction *y*<sub>i</sub> and a physical reference measurement *Y*<sub>i</sub> onto a bounded [0, 1] score:

```text
V = 1 - (1 / n) * sum_{i=1..n} tanh(|y_i - Y_i| / s_i)
```

where *s*<sub>i</sub> is the reference scale (typically |*Y*<sub>i</sub>| for relative checks or a characteristic scale for near-zero quantities). Because every term uses |*y*<sub>i</sub> − *Y*<sub>i</sub>|, over-predictions and under-predictions **never cancel out**.

## Reading the scale

| Mean V | Approximate relative error | Interpretation |
|---:|---:|---|
| `1.000` | `0%` | Exact match |
| `0.950` | `~5%` | Tight agreement (typical for hydrostatics & calibrated resistance) |
| `0.900` | `~10%` | Strong engineering agreement |
| `0.850` | `~15%` | Matches standard 15% towing-tank qualification band |
| `0.780` | `~22%` | Moderate trend agreement; warrants inspection |

## Live repository snapshot

All figures below are injected automatically at build time from `validation/scorecard.json` ({{scorecard.suite_count}} recorded suites):

| Solver | Empirical Mean V (n) | Blind EFD Mean V (n) | Empirical Gates Met |
|---|---:|---:|---:|
| **[[Hydrostatics & Hull CAD\|Hydrostatics]]** (`lamx hydro`) | {{scorecard.solver:hydro.mean_v}} ({{scorecard.solver:hydro.emp_n}}) | {{scorecard.solver:hydro.blind_mean_v}} ({{scorecard.solver:hydro.blind_n}}) | {{scorecard.solver:hydro.gates}} |
| **[[HullWave]]** (`lamx hullwave`, `foil`) | {{scorecard.solver:hullwave.mean_v}} ({{scorecard.solver:hullwave.emp_n}}) | {{scorecard.solver:hullwave.blind_mean_v}} ({{scorecard.solver:hullwave.blind_n}}) | {{scorecard.solver:hullwave.gates}} |
| **[[Propellers & Self-Propulsion\|Propeller / Self-Prop]]** (`lamx prop`) | {{scorecard.solver:prop.mean_v}} ({{scorecard.solver:prop.emp_n}}) | {{scorecard.solver:prop.blind_mean_v}} ({{scorecard.solver:prop.blind_n}}) | {{scorecard.solver:prop.gates}} |
| **[[Strip Theory & Roll Co-Design\|Strip Theory]]** (`lamx seakeeping rao`) | {{scorecard.solver:strip.mean_v}} ({{scorecard.solver:strip.emp_n}}) | {{scorecard.solver:strip.blind_mean_v}} ({{scorecard.solver:strip.blind_n}}) | {{scorecard.solver:strip.gates}} |
| **[[InterFoam VOF]]** (`lamx interfoam`) | {{scorecard.solver:interfoam.mean_v}} ({{scorecard.solver:interfoam.emp_n}}) | {{scorecard.solver:interfoam.blind_mean_v}} ({{scorecard.solver:interfoam.blind_n}}) | {{scorecard.solver:interfoam.gates}} |
| **[[6-DOF Seakeeping]]** (`lamx seakeeping tank`) | {{scorecard.solver:seakeeping.mean_v}} ({{scorecard.solver:seakeeping.emp_n}}) | {{scorecard.solver:seakeeping.blind_mean_v}} ({{scorecard.solver:seakeeping.blind_n}}) | {{scorecard.solver:seakeeping.gates}} |
| **All empirical combined** | **{{scorecard.emp_mean_v}} ({{scorecard.emp_n}})** | **{{scorecard.blind_mean_v}} ({{scorecard.blind_n}})** | **{{scorecard.emp_gates}}** |

## Verification vs. empirical separation

Following ASME V&V 20, total comparison error decomposes as Δ = *E*<sub>1</sub> + *E*<sub>2</sub> + *E*<sub>3</sub> + *E*<sub>4</sub>. Exact analytical solutions, MMS, DNS (such as 3D Taylor–Green Vortex in `lamx les`), 3-grid Roache GCI convergence, and cross-code comparisons (OpenFOAM v2512, Ventus, Capytaine) are scored strictly under **Verification** (current Mean V **{{scorecard.verif_mean_v}}**, n = {{scorecard.verif_n}}) and are never mixed into empirical validation totals. Empirical checks are further split into held-out **Blind EFD** vs. **Calibration / Dev**—see [[Blind vs. Calibration Split]].

[^1]: W. L. Oberkampf & T. G. Trucano (2002), *Verification and Validation in Computational Fluid Dynamics*, SAND2002-0529 / Progress in Aerospace Sciences 38(3):209–272.
