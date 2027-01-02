+++
title = "Blind vs. Calibration Split"
slug = "blind-validation"
category = "Verification & Validation"
summary = "Oberkampf & Trucano independence policy separating held-out blind empirical validation datasets from calibration/development datasets in CALIBRATION_MANIFEST.json."
aliases = ["Blind Validation", "Calibration Manifest", "blind_validation", "calibration_dev"]
nav_order = 3

[infobox]
subtitle = "V&V Independence Policy"
[[infobox.rows]]
label = "Manifest"
value = "`validation/CALIBRATION_MANIFEST.json`"
[[infobox.rows]]
label = "CI audit"
value = "`scorecard -- check`"
[[infobox.rows]]
label = "Blind EFD Mean V"
value = "**{{scorecard.blind_mean_v}}** (n = {{scorecard.blind_n}})"
[[infobox.rows]]
label = "Calibration Mean V"
value = "**{{scorecard.cal_mean_v}}** (n = {{scorecard.cal_n}})"
[[infobox.rows]]
label = "Standard"
value = "Oberkampf & Trucano (2002) §4.1.2, §4.3"
+++

The **Blind vs. Calibration Split** is Laminate Physics's governance rule for keeping predictive validation honest. Following Oberkampf & Trucano (2002, §4.1.2 and §4.3 Guideline 4), every empirical dataset in `validation/literature/` and every empirical suite in `crates/lam-scorecard` is classified in `validation/CALIBRATION_MANIFEST.json` as either **`calibration_dev`** or **`blind_validation`**.

> No solver constant, closure switch, wall-function cap, smoothing kernel width, or grid-placement parameter may be tuned against any dataset tagged `blind_validation`. If a `blind_validation` case is ever used for tuning, it must be permanently reclassified to `calibration_dev` in the same pull request.

## Why the split matters

When a turbulence damping coefficient or immersed-boundary smoothing width is adjusted to improve agreement on a towing-tank dataset (for instance, tuning [[GCIBM]] immersion width against DARPA SUBOFF or Journée's [[Wigley Hull|Wigley IV]]), good agreement on that dataset measures **calibration fit**, not out-of-sample predictive power. Holding a separate suite of towing-tank and wind-tunnel experiments strictly frozen controls model-user risk (Type 2 error) when applying [[HullWave]], [[InterFoam VOF]], or [[6-DOF Seakeeping]] to a brand-new vessel.

## Current split totals

Measured by [[Mean V]] from `validation/scorecard.json`:

- **Held-out Blind EFD (`blind_validation`):** Mean V = **{{scorecard.blind_mean_v}}** across {{scorecard.blind_n}} scalar checks ({{scorecard.blind_gates}} qualification gates met).
- **Calibration / Dev (`calibration_dev`):** Mean V = **{{scorecard.cal_mean_v}}** across {{scorecard.cal_n}} scalar checks ({{scorecard.cal_gates}} qualification gates met).

## Model parameter ledger

`validation/CALIBRATION_MANIFEST.json` maintains an explicit parameter ledger documenting the origin of every physical closure in the repository:

| Closure / Model | Origin | Notes |
|---|---|---|
| Menter (2003) `k-ω SST` | `{{manifest.model:menter_2003_sst.origin}}` | Exact published constants (`stdlib/turbulence.lam`); zero Laminate tuning. |
| Larsen–Fuhrman (2018) wave limiter | `{{manifest.model:larsen_fuhrman_2018_wave_limiter.origin}}` | Published default `λ₂ = 0.05`; prevents wave-induced eddy viscosity blow-up. |
| Vreman (2004) & WALE LES | `{{manifest.model:vreman_wale_sgs.origin}}` | Standard constants verified against 256<sup>3</sup> spectral DNS Taylor–Green Vortex. |
| Egorov (2004) free-surface damping | `{{manifest.model:egorov_2004_fs_damping.origin}}` | Published `B = 100` with Laminate-specific cap informed by Journée [[Wigley Hull]] & [[Hummingbird (NACRA F18)]]. |
| Sharp fluid-side [[GCIBM]] | `{{manifest.model:gcibm_sdf_interface.origin}}` | Calibrated against NACA 0012/0009, SUBOFF, [[MARIN Dam Break & LeVeque Swirl|MARIN dam break]], Journée Wigley IV, and Hummingbird. |
| [[HullWave]] transom ventilation | `{{manifest.model:hullwave_transom_ventilation.origin}}` | Smooth wet-to-dry ramp (`Fr_T = 1.5..2.5`) and `C_p_base = -0.14` tested on [[DTMB 5415]] and Athena. |

## Enforcement in CI

Every pull request runs `bazel run //crates/lam-scorecard:scorecard -- check`, which verifies that every empirical dataset and suite has a valid classification and that no unclassified benchmark enters the scorecard.
