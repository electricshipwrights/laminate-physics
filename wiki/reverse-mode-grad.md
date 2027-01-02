+++
title = "Reverse-mode @grad"
slug = "reverse-mode-grad"
category = "Methods & Formats"
summary = "Compile-time reverse-mode automatic differentiation in Laminate, enabling gradient-based optimization of hull shapes, hydrofoils, propellers, and 6-DOF seakeeping."
aliases = ["@grad", "Reverse-mode AD", "Automatic Differentiation", "grad"]
nav_order = 3

[infobox]
subtitle = "Compile-Time Adjoint Differentiation"
[[infobox.rows]]
label = "Differentiable modes"
value = "Hydrostatics, [[HullWave]], Foils, Propellers, Strip Theory"
[[infobox.rows]]
label = "Backend"
value = "C99 `f64` (default), Metal GPU"
[[infobox.rows]]
label = "Time-domain AD"
value = "Revolve binomial checkpointing"
[[infobox.rows]]
label = "Verification"
value = "Exhaustive central FD (`794/794`, med. rel. `2.1e-11`)"
[[infobox.rows]]
label = "Sources"
value = "`lam_hullwave/*_grad*.lay`, `lam_hydro/hull_roll_opt.lay`"
+++

**Reverse-mode `@grad`** is the Laminate compiler's built-in adjoint automatic differentiation mechanism. Annotating a physics kernel with `@grad` generates exact vector–Jacobian products (VJPs) at compile time, allowing Laminate Physics to compute gradients of drag, lift, righting arm, propulsive efficiency, or seakeeping RMS motion with respect to dozens or hundreds of CAD shape parameters in a single reverse pass.

## Where `@grad` is active

| Domain | Optimization target | Active `.lay` corpora | Demonstrated result |
|---|---|---|---|
| [[Hydrostatics & Hull CAD\|Hydrostatics]] & Roll | `GZ` stability, roll-damping co-design | `lam_hydro/hydrostatics.lay`, `hull_roll_opt.lay` | Exact FD match (`3.35e-10`) |
| [[HullWave]] steady 0/2-DOF | Wave + transom resistance wrt B-spline hull | `hullwave_grad.lay`, `hullwave_grad_2dof.lay` | `−17.8% R_T` variational hull opt |
| 3D Hydrofoil VLM | Multi-surface T-foil induced + profile drag | `hullwave_vlm_grad.lay`, `hullwave_grad_foiling.lay` | `−22.7%` 3-surface T-foil drag |
| [[Propellers & Self-Propulsion\|Propeller VLM]] | Open-water efficiency η<sub>O</sub> & delivered power *P*<sub>D</sub> | `prop_vlm_grad.lay`, `self_propulsion.lay` | `+3.14..+3.51 pts η_O`, `−4.5% P_D` |
| 6-DOF Time-Domain | Unsteady heave/pitch response in waves | `hullwave_grad_td.lay` | Revolve binomial checkpointing |
| [[Strip Theory & Roll Co-Design\|Strip Theory]] | Frequency-domain RAO & hull station shaping | `seakeeping_strip.lay` | Millisecond station gradients |

## Time-domain checkpointing (Revolve)

Differentiating an unsteady 6-DOF time-domain simulation (`hullwave_grad_td.lay`) naively would require storing the full 3D velocity potential and free surface at every RK4 substep. Laminate Physics uses **Revolve binomial checkpointing** to trade a small factor of forward recomputation for logarithmic memory footprint, enabling end-to-end gradients through hundreds of wave-encounter steps.

## Verification discipline

Every `@grad` kernel is guarded in CI by two checks:

- **Finite-difference / VJP parity:** Exhaustive central finite-difference checks verify analytical adjoints across all active parameters—for example, `794 / 794` coordinates in [[HullWave]] with a median relative error of `2.1e-11`, and `≤ 3.0e-7` on propeller VLM blades.
- **Primal guard (`grad_primal_guard`):** Ensures `@grad` kernels stay free of non-differentiable branching artifacts or unguarded `NaN` gradients at zero-norm boundaries.

## Multi-fidelity design loop

Because Tier-3 two-phase CFD solvers ([[InterFoam VOF]] and [[6-DOF Seakeeping]]) are forward-only, a typical [[workflow.toml]] optimization study uses `@grad` at Tier 1 ([[HullWave]] or `lamx prop`) to converge the shape in seconds, then hands the resulting [[SDFBrick]] straight to Tier 3 to audit viscous separation, breaking waves, and real-sea seakeeping.
