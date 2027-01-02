+++
title = "Strip Theory & Roll Co-Design"
slug = "strip-theory"
category = "Solvers"
summary = "Millisecond frequency-domain 6-DOF Salvesen-Tuck-Faltinsen strip theory with Lewis added mass, Kato-Ikeda roll damping, directional JONSWAP spectra, Ochi slamming, and @grad shape co-design."
aliases = ["Strip Theory", "lamx seakeeping rao", "Roll Co-Design", "STF"]
nav_order = 4

[infobox]
subtitle = "Tier 1 · Frequency-Domain Strip Theory"
[[infobox.rows]]
label = "CLI commands"
value = "`lamx seakeeping rao|irregular|strip-opt|roll-opt`"
[[infobox.rows]]
label = "Backends"
value = "C99 `f64`, Apple Metal GPU"
[[infobox.rows]]
label = "Geometry"
value = "2D `StationsSpec` (`.stations.json`), `.vbs.json`"
[[infobox.rows]]
label = "Differentiable"
value = "Yes — [[Reverse-mode @grad]] (station & bilge-keel opt)"
[[infobox.rows]]
label = "Empirical Mean V"
value = "**{{scorecard.solver:strip.mean_v}}** (n = {{scorecard.solver:strip.emp_n}})"
[[infobox.rows]]
label = "Blind EFD Mean V"
value = "**{{scorecard.solver:strip.blind_mean_v}}** (n = {{scorecard.solver:strip.blind_n}})"
[[infobox.rows]]
label = "Empirical gates"
value = "{{scorecard.solver:strip.gates}} met"
[[infobox.rows]]
label = "Sources"
value = "`lam_seakeeping/seakeeping_strip.lay`, `lam_hydro/hull_roll_opt.lay`"
+++

**Strip Theory & Roll Co-Design** (`lamx seakeeping rao`, `irregular`, `strip-opt`, and `roll-opt`) is Laminate Physics's Tier-1 frequency-domain seakeeping and roll-damping solver. Operating on 2D hull cross-section station tables (`StationsSpec`) or variational B-spline hulls (`VbsHullSpec`), it computes full 6-DOF response amplitude operators (RAOs), directional JONSWAP irregular sea statistics, and [[Reverse-mode @grad]] hull-shape sensitivities in milliseconds.

## Physical formulation

`lam_seakeeping/seakeeping_strip.lay` implements generalized 6-DOF Salvesen–Tuck–Faltinsen (STF) forward-speed strip theory:

- **2D sectional hydrodynamics:** Lewis conformal mapping computes sectional added mass and radiation damping along the hull length.
- **Viscous roll damping:** Kato–Ikeda friction, eddy, lift, and bilge-keel roll-damping components augment inviscid wave radiation damping—tracked in `validation/CALIBRATION_MANIFEST.json` as published literature correlations (`kato_ikeda_roll_damping`).
- **Added wave resistance:** Gerritsma–Beukelman radiated-energy integration predicts calm-to-head-seas speed loss.
- **Irregular seas & operability:** Integrates directional `cos^(2s)` JONSWAP wave spectra to produce 6-DOF RMS motions, bow vertical acceleration, Motion Sickness Incidence (MSI), and Ochi bow-slamming probability.
- **Chained `@grad` co-design:**
  - `lamx seakeeping strip-opt` chains 3 `@grad` kernels to optimize longitudinal station beams in irregular seas, cutting bow acceleration and added resistance at constant volume.
  - `lamx seakeeping roll-opt` (`lam_hydro/hull_roll_opt.lay`) co-designs B-spline hull sections and bilge-keel dimensions (`3.35e-10` VJP vs FD accuracy), raising roll damping ζ<sub>roll</sub> from `0.0224` to `0.0844` while preserving `GM_T` and displacement.

<figure class="wiki-thumb">
  <img src="seakeeping_strip_validation.svg" alt="Strip theory RAO validation against Journee Wigley IV and ITTC S-175">
  <figcaption>6-DOF STF strip-theory heave and pitch RAOs from <code>lamx seakeeping rao</code> compared against [[Wigley Hull|Journée Wigley IV]] and ITTC S-175 towing-tank data.</figcaption>
</figure>

## Validation & when to step up to VOF

Strip theory holds an entirely blind empirical [[Mean V]] of **{{scorecard.solver:strip.mean_v}}** across {{scorecard.solver:strip.emp_n}} checks ({{scorecard.solver:strip.gates}} gates met):

- Meets `5/6` heave RAO targets on [[Wigley Hull|Journée Wigley IV]] and matches ITTC S-175 displaced volume within `0.04%` of Capytaine, passing exact long-wave and deep-water dispersion verification limits.
- **Limitations:** Linear 2D strip theory omits 3D end effects, nonlinear wave steepness, bow flare green water, and viscous wave-breaking slamming. Use `lamx seakeeping rao` / `strip-opt` for fast screening and multi-heading operability maps, then step up to [[HullWave]] (`hullwave.seakeeping`) or [[6-DOF Seakeeping]] (`seakeeping.tank` / `seakeeping.multifidelity`) for nonlinear steep seas.

## See also

- [[6-DOF Seakeeping]] — Tier-3 two-phase VOF numerical wave basin
- [[Hydrostatics & Hull CAD]] — `StationsSpec` and variational B-spline hull generation
- [[Wigley Hull]] — Journée Wigley IV benchmark results across solvers
- [[Reverse-mode @grad]] — adjoint optimization in `lamx`
