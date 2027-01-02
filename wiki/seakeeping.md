+++
title = "6-DOF Seakeeping"
slug = "seakeeping"
category = "Solvers"
summary = "Two-phase viscous 6-DOF numerical wave basin with Stage-2 hybrid stretched grids, regular and JONSWAP irregular seas, and HullWave-to-VOF warm-start coupling."
aliases = ["seakeeping", "lamx seakeeping", "HullWave->VOF Warm-Start", "Wave Basin"]
nav_order = 7

[infobox]
subtitle = "Tier 3 · Two-Phase 6-DOF Wave Basin"
[[infobox.rows]]
label = "CLI commands"
value = "`lamx seakeeping tank`, `multifidelity`"
[[infobox.rows]]
label = "Fast Tier-1 sibling"
value = "`lamx seakeeping rao`, `irregular`, `roll-opt`"
[[infobox.rows]]
label = "Geometry"
value = "[[SDFBrick]] (rigid SE(3) motion), analytic foils"
[[infobox.rows]]
label = "Warm-start"
value = "[[HullWave]] → VOF dual-focus bridge"
[[infobox.rows]]
label = "Empirical Mean V"
value = "**{{scorecard.solver:seakeeping.mean_v}}** (n = {{scorecard.solver:seakeeping.emp_n}})"
[[infobox.rows]]
label = "Blind EFD Mean V"
value = "**{{scorecard.solver:seakeeping.blind_mean_v}}** (n = {{scorecard.solver:seakeeping.blind_n}})"
[[infobox.rows]]
label = "Empirical gates"
value = "{{scorecard.solver:seakeeping.gates}} met"
[[infobox.rows]]
label = "Sources"
value = "`lam_seakeeping/seakeeping.lay`"
+++

**6-DOF Seakeeping** (`lamx seakeeping tank` and `lamx seakeeping multifidelity`) is Laminate Physics's two-phase viscous numerical wave basin. It extends the MYC-PLIC VOF, [[GCIBM]], and Menter *k*–ω SST kernels of [[InterFoam VOF]] to a freely moving rigid hull with any subset of the six degrees of freedom enabled via `dof_mask`, optional soft mooring, and regular Stokes/Airy or directional JONSWAP irregular wave generation.

For rapid preliminary screening in milliseconds, [[Strip Theory & Roll Co-Design]] (`lamx seakeeping rao` and `lamx seakeeping irregular`) also provides a linear frequency-domain STF solver (`seakeeping_strip.lay`) with [[Reverse-mode @grad]] support wrt hull station geometry (empirical [[Mean V]] **{{scorecard.solver:strip.mean_v}}**).

## Stage-2 hybrid stretched grids

Instead of remeshing around a pitching and rolling hull at every time step, the 6-DOF tank transforms fluid cell coordinates into the hull's body frame to query the static [[SDFBrick]] in *O*(1) time. On rectilinear stretched grids, the Stage-2 hybrid kernels (`sk2_stretched_mom_sst_hybrid_predict` and `sk6_stretched_forces_moments_hybrid`) combine fine near-hull and free-surface clustering with smooth far-field damping zones, keeping wave energy retention at `95.7–99.6%` over 60-second JONSWAP realizations.

Tank dimensions are automatically checked against Laminate's [[Stretched Grids & Tank Limits|open-water tank-size guidelines]] (`W_eff / L >= 1.0`, `h / L >= 0.45`, blockage `<= 1.5%`, depth Froude number `Fn_h <= 0.55`) to prevent wall reflection contamination. See [[Unified Hydrodynamic Architecture]] for the Stage-2 Hybrid vs pure-binary GCIBM A/B benchmark.

## HullWave→VOF warm-start

Starting a moving-hull VOF simulation from flat, still water forces the solver to spend much of its wall-clock budget accelerating the hull and waiting for the Kelvin wake and running trim to settle. The **`seakeeping.multifidelity`** op solves this with a two-stage bridge:

1. Run [[HullWave]] to compute the steady nonlinear wave elevation, subsurface potential velocity field, and equilibrium sinkage/trim in `< 1 s`.
2. Project that nonlinear wave field and hull attitude directly onto the 3D stretched VOF grid as the `t = 0` initial state.

This dual-focus warm-start cuts viscous tank spin-up by roughly **2.45×**, making 8-case head-wave sweeps (such as the [[Hummingbird (NACRA F18)]] campaign) complete in ~46 seconds on an Apple M4 Max Metal GPU.

## Validation summary

Across towing-tank seakeeping benchmarks, the viscous 6-DOF tank currently scores an overall empirical [[Mean V]] of **{{scorecard.solver:seakeeping.mean_v}}** across {{scorecard.solver:seakeeping.emp_n}} checks (**{{scorecard.solver:seakeeping.blind_mean_v}}** on {{scorecard.solver:seakeeping.blind_n}} held-out [[Blind vs. Calibration Split|blind checks]]; {{scorecard.solver:seakeeping.gates}} gates met):

- **[[Wigley Hull]] (Journée 1992 Wigley IV):** Meets `10/11` deep-water EFD targets (`≤ 4.6%` heave RAO error, `≤ 8.6%` added resistance σ<sub>aw</sub>).
- **[[DTMB 5415]] free-roll decay:** Natural roll period matches PMM towing-tank data within `−0.1%` (see video on the [[DTMB 5415]] page).
- **KCS Case 2.10 & ONR Tumblehome:** Pitch RAO within `+0.4%..+1.5%` on KCS and `+6.2% / −9.9%` on ONRT.

<figure class="wiki-thumb">
  <video autoplay loop muted playsinline controls preload="metadata" width="640" height="360">
    <source src="video_seakeeping_kcs.mp4" type="video/mp4">
  </video>
  <figcaption>KCS container ship pitching and heaving in regular head waves (Case 2.10) inside the [[6-DOF Seakeeping]] two-phase VOF wave basin.</figcaption>
</figure>

<figure class="wiki-thumb">
  <video autoplay loop muted playsinline controls preload="metadata" width="640" height="360">
    <source src="video_seakeeping_fridsma.mp4" type="video/mp4">
  </video>
  <figcaption>Fridsma hard-chine planing hull running in waves (8/10 targets met) in the stretched-grid two-phase VOF wave basin.</figcaption>
</figure>

You can explore interactive 3D wave-basin traces for Nootka Princess and Larry (hullborne and foiling in storm seas) in the [3D Interactive Results Viewer](results.html).
