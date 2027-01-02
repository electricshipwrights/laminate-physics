+++
title = "Propellers & Self-Propulsion"
slug = "propulsion"
category = "Solvers"
summary = "End-to-end differentiable cyclic-symmetric propeller vortex-lattice method (VLM), NURBS blade CAD lofting, ITTC-78 self-propulsion matching, and 3D GPU actuator-disk coupling."
aliases = ["Propulsion", "lamx prop", "lamx self-prop", "Propeller VLM", "Self-Propulsion"]
nav_order = 3

[infobox]
subtitle = "Tier 1 · Potential Propeller & Powering"
[[infobox.rows]]
label = "CLI commands"
value = "`lamx prop eval|opt|mesh`, `lamx self-prop solve`"
[[infobox.rows]]
label = "Backends"
value = "C99 `f64`, Apple Metal GPU"
[[infobox.rows]]
label = "Geometry"
value = "Cyclic helical VLM quads, NACA `a=0.8` NURBS/STL"
[[infobox.rows]]
label = "Differentiable"
value = "Yes — [[Reverse-mode @grad]] (`prop_vlm_grad.lay`, `self_propulsion.lay`)"
[[infobox.rows]]
label = "Empirical Mean V"
value = "**{{scorecard.solver:prop.mean_v}}** (n = {{scorecard.solver:prop.emp_n}})"
[[infobox.rows]]
label = "Blind EFD Mean V"
value = "**{{scorecard.solver:prop.blind_mean_v}}** (n = {{scorecard.solver:prop.blind_n}})"
[[infobox.rows]]
label = "Empirical gates"
value = "{{scorecard.solver:prop.gates}} met"
[[infobox.rows]]
label = "Sources"
value = "`lam_hullwave/prop_vlm_grad.lay`, `self_propulsion.lay`, `lam_cad/prop_cad.lay`"
+++

**Propellers & Self-Propulsion** (`lamx prop` and `lamx self-prop`) provides open-water propeller performance prediction, [[Reverse-mode @grad]] radial pitch/chord/camber blade optimization, watertight 3D NURBS/STEP/STL blade lofting, ITTC-78 hull–propeller powering equilibrium, and 3D actuator-disk body-force coupling inside [[6-DOF Seakeeping]].

## Cyclic-symmetric propeller VLM (`lamx prop`)

`lam_hullwave/prop_vlm_grad.lay` folds all *Z* blades and their attached zero-lag helical trailing vortex wakes into a single *N*<sub>B</sub> × *N*<sub>B</sub> linear system (`Solver.luSolve`), paired with Hoerner / ITTC-57 profile drag, fixed structural thickness *t*(*r*), an Abbott–von Doenhoff off-ideal drag bucket, and a smooth sectional cavitation/stall cap |*c*<sub>l</sub>(*r*)| ≤ *c*<sub>l,max</sub>:

- **`lamx prop eval` (and `op = "sweep"` over `prop.eval`):** Evaluates open-water thrust *K*<sub>T</sub>(*J*), torque 10*K*<sub>Q</sub>(*J*), and efficiency η<sub>O</sub>(*J*) at any advance ratio *J*; sweeping across *J* in [[workflow.toml]] automatically feeds `lamx self-prop` via least-squares quadratic fitting.
- **`lamx prop opt`:** Uses projected L-BFGS-B + Augmented Lagrangian with exact [[Reverse-mode @grad]] sensitivities (52 ms VJP; exhaustive 170-coord central FD error ≤ `3.0e-7`) to maximize η<sub>O</sub> at locked target *K*<sub>T</sub>.
- **`lamx prop mesh` (`lam_cad/prop_cad.lay`):** Lofts NACA `a=0.8` camber and thickness sections along pitch, rake, and skew helices into watertight *Z*-blade `.stl` meshes, SVA `.pff` tables, and χ = 2 ISO 10303-21 AP214 NURBS STEP solids (`7.1e-14 mm` seam error), baking 6-solid [[SDFBrick]]s in `993 ms` on Metal GPU.

<figure class="wiki-thumb">
  <video autoplay loop muted playsinline controls preload="metadata" poster="propeller_grad_opt_b_cad.png" width="640" height="360">
    <source src="video_propeller_grad_opt_b.mp4" type="video/mp4">
  </video>
  <figcaption>Live Metal GPU raymarch of the <code>@grad</code>-optimized 5-blade Opt-B propeller [[SDFBrick]] (123×229×232, <em>h</em> = 1.20 mm, 7,090 triangles), which raises cruise efficiency η<sub>O</sub> by +3.51 pts over [[JBC & PPTC VP1304|PPTC VP1304]].</figcaption>
</figure>

<figure class="wiki-thumb">
  <img src="propeller_grad_opt.png" alt="4-panel @grad propeller optimization summary showing L-BFGS convergence, radial pitch unloading, chord and camber schedules, and open-water curves">
  <figcaption>Constrained [[Reverse-mode @grad]] propeller design: rediscovered Betz/Lerbs hub and tip pitch unloading (Benchmark A, +3.14 pts η<sub>O</sub> from flat pitch) and cruise re-optimization of PPTC VP1304 (Benchmark B, +3.51 pts η<sub>O</sub> across <em>J</em> = 0.6–1.4).</figcaption>
</figure>

## Self-propulsion & 3D actuator disk (`lamx self-prop`)

`lam_hullwave/self_propulsion.lay` couples a hull resistance polar (from [[HullWave]] or [[InterFoam VOF]]) with a propeller open-water curve to solve ITTC-78 operating points: shaft RPM *n*<sub>SP</sub>, advance ratio *J*, thrust/torque, delivered power *P*<sub>D</sub>, and quasi-propulsive efficiency η<sub>D</sub> (`180`-coord FD error ≤ `7.2e-8`).

For free-running viscous waves in [[6-DOF Seakeeping]], the Metal GPU 3D actuator-disk kernel distributes axial thrust and tangential swirl onto the stretched VOF grid in **0.285 ms** with discrete thrust/torque conserved to ≤ `5.7e-16`.

<figure class="wiki-thumb">
  <img src="self_propulsion_lamp.svg" alt="Native self_propulsion.lay powering curve comparing PPTC VP1304 vs @grad Opt-B, quasi-propulsive efficiency eta_D, and JBC Case 1.5a EFD check">
  <figcaption>Coupled hull + propeller powering sweep showing <strong>−4.5%</strong> delivered power <em>P</em><sub>D</sub> (+2.8–2.9 pts η<sub>D</sub>) for <code>@grad</code> Opt-B vs baseline VP1304, alongside Tokyo 2015 JBC Case 1.5a EFD agreement.</figcaption>
</figure>

## Validation summary & caveats

Propulsion currently holds a held-out blind [[Mean V]] of **{{scorecard.solver:prop.mean_v}}** ({{scorecard.solver:prop.gates}} gates met); see the dedicated [[JBC & PPTC VP1304]] benchmark page for full curves and videos:

- **SVA Potsdam PPTC VP1304:** Matches SVA Report 3752 at *J* = 1.00 (`K_T −0.3%`, `10 K_Q +3.1%`) and stays within `−3.5%/+2.5%` (*K*<sub>T</sub>) across *J* = 0.80–1.00.
- **Tokyo 2015 JBC Case 1.5a:** `lamx self-prop` matches operating RPM *n*<sub>SP</sub> within `+0.47%` (`K_T +0.37%`); 3D GPU actuator-disk coupling captures stern suction thrust deduction `1 − t = 0.820` vs EFD `0.803` (`+2.1%`).
- **Known caveats:** Open-water VLM assumes steady uniform inflow with empirical profile drag (off-design slope steepens at heavy *J* = 0.40 and near zero-thrust *J* = 1.46). Cavitation breakdown buckets and behind-hull rotating-blade viscous slipstreams remain open PIRT gaps in [[Verification & Validation]].

## See also

- [[JBC & PPTC VP1304]] — benchmark datasets, open-water curves, and self-propelled JBC video
- [[Reverse-mode @grad]] — adjoint optimization architecture
- [[Capability Matrix]] — full symbol-by-symbol comparison
