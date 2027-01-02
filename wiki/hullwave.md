+++
title = "HullWave"
slug = "hullwave"
category = "Solvers"
summary = "Tier-1 nonlinear sigma-grid potential flow solver for steady wave resistance, lifting hydrofoils, 6-DOF seakeeping, and reverse-mode @grad shape optimization."
aliases = ["hullwave", "lamx hullwave", "Potential Flow"]
nav_order = 1

[infobox]
subtitle = "Tier 1 · Nonlinear Potential Flow"
[[infobox.rows]]
label = "CLI commands"
value = "`lamx hullwave`, `lamx foil`"
[[infobox.rows]]
label = "Backends"
value = "Apple Metal GPU (forward), C99 `f64` (CPU / `@grad`)"
[[infobox.rows]]
label = "Geometry"
value = "[[SDFBrick]], watertight `.stl`, VLM quad panels"
[[infobox.rows]]
label = "Differentiable"
value = "Yes — [[Reverse-mode @grad]] (0/2-DOF, VLM, 6-DOF TD)"
[[infobox.rows]]
label = "Empirical Mean V"
value = "**{{scorecard.solver:hullwave.mean_v}}** (n = {{scorecard.solver:hullwave.emp_n}})"
[[infobox.rows]]
label = "Blind EFD Mean V"
value = "**{{scorecard.solver:hullwave.blind_mean_v}}** (n = {{scorecard.solver:hullwave.blind_n}})"
[[infobox.rows]]
label = "Empirical gates"
value = "{{scorecard.solver:hullwave.gates}} met"
[[infobox.rows]]
label = "Sources"
value = "`lam_hullwave/hullwave*.lay`"
+++

**HullWave** is Laminate Physics's Tier-1 nonlinear potential flow solver (`lamx hullwave` and `lamx foil`). It solves Laplace's equation on a surface-following σ-grid around a hull represented by an [[SDFBrick]] or triangulated CAD surface, coupling nonlinear kinematic and dynamic free-surface boundary conditions with dynamic sinkage, running trim, lifting vortex-lattice hydrofoils, and 6-DOF rigid-body motion.

Because it neglects viscosity and wave overturning, a single steady speed solves in roughly 0.2–0.4 seconds on an Apple M4 Max GPU—fast enough for full speed-sweep polars, interactive hull design, [[Reverse-mode @grad]] shape optimization, and generating warm-start initial conditions for [[6-DOF Seakeeping|two-phase VOF seakeeping]].

## Formulation

HullWave combines several discretizations inside `lam_hullwave/`:

- **Free-surface σ-grid:** A single-valued heightfield ζ(*x*, *y*, *t*) maps the physical water column onto a structured vertical coordinate σ ∈ [−1, 0], keeping grid points clustered near the free surface.
- **Clipped-surface harmonic WLS:** In `hullwave_surface.lay`, hull forces and normal velocities are evaluated directly on waterline-clipped surface triangles using degree-3 harmonic weighted least squares (WLS), removing cut-cell staircase errors in running trim on real CAD hulls such as [[DTMB 5415]].
- **Wet-to-dry transom ventilation:** Transom sterns transition smoothly from wet hydrostatic recovery to dry atmospheric ventilation based on transom Froude number (*Fr*<sub>T</sub> = 1.5 → 2.5), with a calibrated separated base-suction coefficient (`C_p_base = -0.14`) tracked in the [[Blind vs. Calibration Split|model parameter ledger]][^1].
- **Viscous resistance coupling:** Total calm-water resistance combines inviscid wave and transom drag with ITTC-1978 friction lines and Insel–Molland form/interference factors for monohulls and catamarans.
- **Vortex-lattice lifting surfaces (`lamx foil`):** Couples 3D quad foil panels and trailing horseshoe or circular-buffer wakes to the free surface and hull motion for foiling craft and T-foil optimization.

## Example workflow

HullWave integrates into [[workflow.toml]] runs without intermediate file exports:

```toml
name = "wigley_hullwave"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
bake_direct_sdf = true

[[step]]
op = "hullwave.steady"
id = "wave"
brick = "$hull"
speed = 2.0
free_2dof = true
```

## Verification and validation

HullWave's code verification passes third-order Zakharov free-surface MMS (`p̃ = 3.73`), second-order 3D wavy σ-grid Laplace MMS (`p̃ = 2.00`), three-grid Roache GCI solution verification, and exhaustive central finite-difference checks across all [[Reverse-mode @grad]] kernels (`794 / 794` coordinates, median relative error `2.1e-11`).

Against towing-tank experiments, HullWave currently achieves an overall empirical [[Mean V]] of **{{scorecard.solver:hullwave.mean_v}}** across {{scorecard.solver:hullwave.emp_n}} checks (**{{scorecard.solver:hullwave.blind_mean_v}}** on {{scorecard.solver:hullwave.blind_n}} held-out blind checks; {{scorecard.solver:hullwave.gates}} gates met):

- Meets the 15% resistance target across NPL 4b monohull (`9/9`), NPL 4b catamaran (`20/20`, `5.8%` MAPE), Athena (`10/10`), Series 60 (`4/4`), [[Wigley Hull]] (`6/6` speeds in calm water), and [[DTMB 5415]] (`2/2`).
- Matches OpenFOAM v2512 on the [[Hummingbird (NACRA F18)]] cross-code benchmark (`4/4` targets in `HB-3b`).

<figure class="wiki-thumb">
  <video autoplay loop muted playsinline controls preload="metadata" width="640" height="360">
    <source src="video_hullwave_dtmb5415.mp4" type="video/mp4">
  </video>
  <figcaption>Steady nonlinear Kelvin wake on [[DTMB 5415]] at <em>F</em><sub>n</sub> = 0.41 from <code>lamx hullwave</code> (clipped-surface WLS + dry raked transom, −1.56 cm squat, −0.54° trim), raymarched from its [[SDFBrick]].</figcaption>
</figure>

<figure class="wiki-thumb">
  <video autoplay loop muted playsinline controls preload="metadata" poster="hull_vbs_grad_opt_preview.png" width="640" height="360">
    <source src="video_hull_vbs_grad_opt.mp4" type="video/mp4">
  </video>
  <figcaption>Closed-loop [[Reverse-mode @grad]] variational B-spline hull optimization cutting total resistance <em>R</em><sub>T</sub> by <strong>−17.8%</strong> at constant displacement.</figcaption>
</figure>

<figure class="wiki-thumb">
  <video autoplay loop muted playsinline controls preload="metadata" poster="hydrofoil_tfoil_grad_opt_cad.png" width="640" height="360">
    <source src="video_hydrofoil_tfoil_grad_opt.mp4" type="video/mp4">
  </video>
  <figcaption>3-surface lifting T-foil [[Reverse-mode @grad]] VLM optimization (<code>lamx foil opt</code>) cutting drag by <strong>−22.7%</strong> at target lift and submergence.</figcaption>
</figure>

## Known limitations

- **Single-valued free surface:** Overturning bow waves, breaking crests, green water on deck, and violent slamming require [[InterFoam VOF]] or [[6-DOF Seakeeping]].
- **Bluff low-*F*<sub>n</sub> hulls:** At low Froude numbers where viscous pressure separation dominates (such as KCS wave drag `C_w`), potential flow under-predicts viscous stern effects.
- **Inviscid resonance flanks:** Near heave/pitch resonance (e.g., Journée Wigley IV at λ/*L* = 1.00), absence of viscous eddy damping can over-predict peak RAOs compared to two-phase VOF.

## Multi-fidelity role

In [[6-DOF Seakeeping|HullWave→VOF warm-start]] (`lamx seakeeping multifidelity`), HullWave runs first for a fraction of a second to provide the steady nonlinear wave elevation, subsurface potential velocity, and equilibrium sinkage/trim. Injecting that state into the 3D VOF basin cuts viscous tank spin-up time by ~2.45×.

[^1]: {{manifest.model:hullwave_transom_ventilation.model}} (`{{manifest.model:hullwave_transom_ventilation.origin}}`): {{manifest.model:hullwave_transom_ventilation.tuning}}
