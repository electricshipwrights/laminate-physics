---
title: 6-DOF Strip-Theory RAO & Irregular Seas
category: Hydrodynamics & Potential Flow
summary: Fast linear 6-DOF Salvesen-Tuck-Faltinsen forward-speed RAOs, added resistance, JONSWAP directional spectra, and Ochi slamming from hull station tables, with gradients for hull co-design.
---

# 6-DOF Strip-Theory RAO & Irregular Seas (`seakeeping_strip`)

Evaluates frequency-domain 6-DOF ship motions, added resistance and irregular-sea statistics from a
table of transverse hull cross-sections. Two-dimensional heave added mass and wave radiation come
from Lewis conformal mapping, roll damping combines wave radiation with Ikeda bilge/chine vortex and
forward-speed lift damping, and added resistance and lateral drift come from radiated-wave energy
(Gerritsma-Beukelman / Maruo). A 1,024-query `(frequency x heading)` polar on 100 stations runs in a
few milliseconds on Metal GPU, and three of the four kernels are `@grad`-differentiable back to the
station geometry and vessel parameters.

It is linear potential-flow strip theory with empirical roll damping. Use it for rapid RAO polars,
sea-state operability sweeps and gradient-based seakeeping shape screening; for steep nonlinear
waves, deck submergence, slamming pressures or full viscous 6-DOF time histories, use `hullwave` or
`seakeeping`.

## Conventions

- **Units and axes.** SI units (`m`, `s`, `kg`, `N`, `rad`), except `StripSpectralResp` which
  reports rotational RMS motions in degrees and bow vertical acceleration in `g`s. Everything is
  `f64`. `x` runs longitudinally relative to midship / CG with **`x < 0` forward toward the bow**
  and `x > 0` aft toward the stern; `y` is starboard, `z` is up from the calm waterline (`z = 0`,
  keel at `z = -draft`).
- **Wave heading (`betaRad`).** Encounter convention in radians: `pi` (`3.14159...`) is head seas
  (waves propagating toward `+x` against a ship moving toward `-x` at speed `u0`), `3*pi/4` is
  bow-quartering, `pi/2` is beam seas from port, and `0` is following seas. Encounter frequency is
  `omegaE = omega0 - k * u0 * cos(betaRad)` (`= omega0 + k * u0` in head seas).
- **Flat buffer layouts.** Allocate buffers as plain `f64` so `read_buffer` and `buffer_stats` can
  inspect them directly:
  - `stations` (`6 * NS` `f64`): per station `x, dx, b, draft, area, zB`. `dx` (m) is the longitudinal
    quadrature weight, `b` (m) is the **half-beam** at the waterline (`>= 0`, full beam is `2*b`),
    `draft` (m) is local sectional draft (`> 0`), `area` (m^2) is the **full** (port + starboard)
    submerged cross-sectional area, and `zB` (m, `<= 0`) is the sectional vertical centre of
    buoyancy relative to `z = 0`.
  - `queries` (`6 * NF` `f64`): per wave condition `omega0, k, betaRad, u0, depthH, omegaMoor`.
    `omega0` (rad/s) and `k` (rad/m) must satisfy finite-depth Airy dispersion
    `omega0^2 = g * k * tanh(k * depthH)` (`strip_jonswap_grid_f64` solves this automatically).
    `omegaMoor` (rad/s) adds soft horizontal surge/sway/yaw carriage springs (`0` = unrestrained).
  - `StripRaoHit` (`16 * NF` `f64`, output of `strip_rao_6dof_f64` and input `raos` of
    `strip_spectral_response_f64`):
    `omegaE, surgeRao, swayRao, heaveRao, rollRao, pitchRao, yawRao, heavePhaseRad, pitchPhaseRad,
    rollPhaseRad, rawPerA2, sigmaAwX, sigmaAwY, zRelBowRao, vRelBowRao, zBowRao`. Translational RAOs
    are `|xi| / A` (m/m); rotational RAOs are wave-slope normalised **`|xi| / (k * A)`** (rad/rad,
    approaching `1` for roll in long beam waves and pitch in long head waves). `sigmaAwX` and
    `sigmaAwY` normalise drift force by `rho * g * A^2 * B^2 / L`.
  - `StripSpecBin` (`6 * NF` `f64`, output of `strip_jonswap_grid_f64`):
    `omega0, k, betaRad, omegaE, sDens, weightE`. `weightE` (m^2) is the discrete wave-elevation
    variance of bin `i`; its sum over a full grid equals `hs^2 / 16`.
- **`vessel` (`StripVesselParams`).** JSON object with 14 `f64` fields:
  `rho, g, lengthL, beamB, draftT, kg, kxx, kyy, kzz, chineFactor, xBow, zBowDraft, vSlamCrit,
  uRefDamp`. **`kg` is measured upward from the keel** (`zG = kg - draftT` relative to the
  waterline). `kxx, kyy, kzz` (m) are radii of gyration (typical values `0.32 * beamB` for `kxx`
  and `0.25 * lengthL` for `kyy, kzz`). `chineFactor` (`0` round bilge to `1` sharp chine) scales
  viscous roll damping. `xBow` (`< 0`, m), `zBowDraft` (`> 0`, m) and `vSlamCrit` (m/s, Ochi
  threshold `~ 0.093 * sqrt(g * lengthL)`) locate the bow slamming check; `uRefDamp` (`> 0`, m/s)
  normalises forward-speed roll lift damping.
- **`hydro` (`StripHydro`).** 13-field JSON object returned by `strip_hydrostatics_f64` and passed
  into `strip_rao_6dof_f64`: `vol, mass, xB, zB, aWp, xF, c33, c35, c55, c44, i44, i55, i66`.
- **`params` (`StripSpecParams`).** 8-field JSON object for `strip_jonswap_grid_f64`:
  `hs, tp, gamma, betaMeanRad, spreadS, u0, depthH, g`. `gamma = 3.3` gives standard JONSWAP and
  `1.0` gives Pierson-Moskowitz. `spreadS <= 0` gives a long-crested sea (set `dBetaGrid = 1.0` and
  `betaGrid = betaMeanRad`); `spreadS > 0` applies Longuet-Higgins `cos^(2s)((beta - betaMean)/2)`
  spreading over `|beta - betaMean| < pi`.
- **Gradients.** Pass all output fields in `cotangents: {"dOut": {...}}` (or a flat `16 * NF` buffer
  for `strip_rao_6dof_f64`), and pre-allocate flat `f64` buffers in `grad_out` (for example
  `{"out_stations": id}` of length `6 * NS`) when you want to read buffer gradients with
  `read_buffer`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `strip_hydrostatics_f64` | 1, `@grad` | Integrates `stations` and `vessel` to return `StripHydro` (`vol`, `mass`, centres `xB/zB/xF`, stiffnesses `c33/c35/c55/c44`, inertias `i44/i55/i66`). |
| `strip_rao_6dof_f64` | 2, `@grad` | Evaluates 6-DOF STF RAOs, phases, added-resistance coefficients and relative bow kinematics across all `NF` wave `queries` in parallel. |
| `strip_jonswap_grid_f64` | 3, spectrum | Builds `NF` directional JONSWAP bins `(omega0, k, betaRad, omegaE, sDens, weightE)` normalized so `sum(weightE) = hs^2 / 16` across the supplied grid. |
| `strip_spectral_response_f64` | 4, `@grad` | Integrates `raos`, `queries` and `weightE` into `StripSpectralResp`: 6-DOF RMS motions, `rmsBowAccelG`, `rawMeanN`, and Ochi `pBowEmerge` and `pSlam`. |

## Pipeline

1. Write `stations` (`6 * NS` `f64`) from hull offsets or `hull_cad` section evaluations, and set
   `vessel`.
2. Call `strip_hydrostatics_f64` once and check `vol`, `c33` and `c44` (`c44` must be well above the
   `1e-6` floor, meaning positive `GM_T`).
3. For regular-wave RAO curves or speed/heading polars, fill `queries` (`6 * NF` `f64`), pre-allocate
   an `f64` output buffer of length `16 * NF`, and call `strip_rao_6dof_f64` with `"out": {"out": id}`.
4. For irregular seas, build flattened `(omegaGrid, betaGrid, dOmegaGrid, dBetaGrid)` buffers
   covering roughly `0.4 * wp` to `3.0 * wp` (`wp = 2 * pi / tp`), run `strip_jonswap_grid_f64` into
   a `6 * NF` `f64` buffer, copy each bin's `(omega0, k, betaRad)` with `(u0, depthH, omegaMoor)` into
   `queries` and `weightE` into a length-`NF` buffer, run `strip_rao_6dof_f64`, and pass the RAO
   buffer into `strip_spectral_response_f64`.
5. For `@grad` hull optimization, differentiate `strip_spectral_response_f64` ->
   `strip_rao_6dof_f64` -> `strip_hydrostatics_f64` (keeping `queries` and `weightE` fixed for a
   fixed sea state).

## Worked example

An 8-station discretisation of the 3.0 m Journée (1992) Wigley Model IV hull (`B = 0.60` m,
`T = 0.1875` m, `Fn = 0.20` => `u0 = 1.085` m/s, tank depth `1.80` m, `kg = 0.1875` m so `CG` sits
on the waterline). Midship stations have `b = 0.2953125` m and parabolic area `(4/3) * b * T`;
integrating the 8 strips of width `dx = 0.375` m gives `vol = 0.151172` m^3, waterplane area
`1.209375` m^2 (`c33 = 11863.97` N/m), and roll stiffness `c44 = 137.78` N m/rad. Differentiating
`vol` with respect to `stations` returns `d(vol)/d(area_i) = dx = 0.375` at every station (index 4
of each 6-value record).

Next, three bow-quartering regular waves (`betaRad = 3*pi/4 = 2.356194` rad, `omegaMoor = 0.75`
rad/s) excite all 6 DOFs simultaneously (`heaveRao = 0.9033`, `rollRao = 0.5669`, `pitchRao =
0.7615`, `sigmaAwX = 3.106` on query 0), a 6-bin directional JONSWAP grid with `hs = 0.08` m sums its
discrete `weightE` entries to exact `hs^2 / 16 = 0.0004` m^2, and `strip_spectral_response_f64`
combines the three RAO hits with spectral variance weights `[0.0020, 0.0035, 0.0018]` m^2 (`H_s =
4 * sqrt(0.0073) = 0.342` m) to report `rmsHeave = 0.0795` m, `rmsPitchDeg = 6.203` deg,
`rawMeanN = 21.81` N and `pSlam = 0.3029`.

```json lamp-example
[
  {"note": "8-station Wigley IV table (6 f64 per station: x, dx, b, draft, area, zB).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"stations": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$stations", "values": [
    -1.3125, 0.375, 0.0703125, 0.1875, 0.017578125, -0.0703125,
    -0.9375, 0.375, 0.1828125, 0.1875, 0.045703125, -0.0703125,
    -0.5625, 0.375, 0.2578125, 0.1875, 0.064453125, -0.0703125,
    -0.1875, 0.375, 0.2953125, 0.1875, 0.073828125, -0.0703125,
     0.1875, 0.375, 0.2953125, 0.1875, 0.073828125, -0.0703125,
     0.5625, 0.375, 0.2578125, 0.1875, 0.064453125, -0.0703125,
     0.9375, 0.375, 0.1828125, 0.1875, 0.045703125, -0.0703125,
     1.3125, 0.375, 0.0703125, 0.1875, 0.017578125, -0.0703125]}},

  {"note": "Stage 1: hydrostatics and rigid-body inertias.",
   "tool": "run_kernel",
   "arguments": {
     "bundle": "seakeeping_strip", "kernel": "strip_hydrostatics_f64",
     "inputs": {
       "stations": "$stations",
       "vessel": {
         "rho": 1000.0, "g": 9.81, "lengthL": 3.0, "beamB": 0.6, "draftT": 0.1875,
         "kg": 0.1875, "kxx": 0.192, "kyy": 0.75, "kzz": 0.75, "chineFactor": 0.0,
         "xBow": -1.2, "zBowDraft": 0.1875, "vSlamCrit": 0.504519642829, "uRefDamp": 1.085}}},
   "save": {"hydro": "outputs.out"},
   "expect": {
     "faultBits": 0,
     "outputs.out.vol": {"approx": 0.151171875, "rel": 1e-9},
     "outputs.out.c33": {"approx": 11863.96875, "rel": 1e-8},
     "outputs.out.c44": {"approx": 137.7759684, "rel": 1e-7}}},

  {"note": "@grad check on strip_hydrostatics_f64: d(vol)/d(area_0) = dx = 0.375.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"gStations": "id"}},
  {"tool": "run_grad",
   "arguments": {
     "bundle": "seakeeping_strip", "kernel": "strip_hydrostatics_f64",
     "inputs": {
       "stations": "$stations",
       "vessel": {
         "rho": 1000.0, "g": 9.81, "lengthL": 3.0, "beamB": 0.6, "draftT": 0.1875,
         "kg": 0.1875, "kxx": 0.192, "kyy": 0.75, "kzz": 0.75, "chineFactor": 0.0,
         "xBow": -1.2, "zBowDraft": 0.1875, "vSlamCrit": 0.504519642829, "uRefDamp": 1.085}},
     "cotangents": {"dOut": {
       "vol": 1.0, "mass": 0.0, "xB": 0.0, "zB": 0.0, "aWp": 0.0, "xF": 0.0,
       "c33": 0.0, "c35": 0.0, "c55": 0.0, "c44": 0.0, "i44": 0.0, "i55": 0.0, "i66": 0.0}},
     "grad_out": {"out_stations": "$gStations"}},
   "expect": {"faultBits": 0}},
  {"tool": "read_buffer", "arguments": {"id": "$gStations", "element_offset": 4, "count": 1},
   "expect": {"values.0": {"approx": 0.375, "rel": 1e-9}}},

  {"note": "Stage 2: 3 oblique 135 deg regular-wave queries (6 f64 per query; 16 f64 per RAO hit).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 18}, "save": {"queries": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$queries", "values": [
    4.530362840764, 2.094395102393, 2.356194490192, 1.085, 1.8, 0.75,
    3.886572497766, 1.551403779551, 2.356194490192, 1.085, 1.8, 0.75,
    3.327676826214, 1.163552834663, 2.356194490192, 1.085, 1.8, 0.75]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"raos": "id"}},
  {"tool": "run_kernel",
   "arguments": {
     "bundle": "seakeeping_strip", "kernel": "strip_rao_6dof_f64",
     "inputs": {
       "stations": "$stations", "hydro": "$hydro",
       "vessel": {
         "rho": 1000.0, "g": 9.81, "lengthL": 3.0, "beamB": 0.6, "draftT": 0.1875,
         "kg": 0.1875, "kxx": 0.192, "kyy": 0.75, "kzz": 0.75, "chineFactor": 0.0,
         "xBow": -1.2, "zBowDraft": 0.1875, "vSlamCrit": 0.504519642829, "uRefDamp": 1.085},
       "queries": "$queries"},
     "out": {"out": "$raos"}},
   "expect": {"faultBits": 0}},
  {"note": "First RAO hit: omegaE, surge, sway, heave, roll, pitch, yaw, ..., sigmaAwX (slot 11).",
   "tool": "read_buffer", "arguments": {"id": "$raos", "count": 12},
   "expect": {
     "values.0": {"approx": 6.1372056, "rel": 1e-6},
     "values.3": {"approx": 0.9032954, "rel": 1e-6},
     "values.4": {"approx": 0.5668649, "rel": 1e-6},
     "values.5": {"approx": 0.7615117, "rel": 1e-6},
     "values.11": {"approx": 3.1060802, "rel": 1e-6}}},

  {"note": "Stage 3: 6-bin directional JONSWAP spectrum with Hs = 0.08 m (total variance Hs^2/16 = 0.0004 m^2).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"omG": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$omG", "values": [2.8, 3.6, 4.4, 5.2, 6.0, 7.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"btG": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$btG", "values": [
    2.094395102393, 2.268928027593, 2.356194490192, 2.443460952792, 2.530727415392, 2.617993877991]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"doG": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$doG", "values": [0.8, 0.8, 0.8, 0.8, 0.8, 0.8]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"dbG": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$dbG", "values": [
    0.174532925199, 0.174532925199, 0.174532925199, 0.174532925199, 0.174532925199, 0.174532925199]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 36}, "save": {"bins": "id"}},
  {"tool": "run_kernel",
   "arguments": {
     "bundle": "seakeeping_strip", "kernel": "strip_jonswap_grid_f64",
     "inputs": {
       "omegaGrid": "$omG", "betaGrid": "$btG", "dOmegaGrid": "$doG", "dBetaGrid": "$dbG",
       "params": {
         "hs": 0.08, "tp": 1.45, "gamma": 3.3, "betaMeanRad": 2.356194490192,
         "spreadS": 8.0, "u0": 1.085, "depthH": 1.8, "g": 9.81}},
     "out": {"out": "$bins"}},
   "expect": {"faultBits": 0}},
  {"note": "Peak bin (bin 2 at omega = 4.4 rad/s, offset 12): k = 1.9767 rad/m, weightE = 2.3731e-4 m^2.",
   "tool": "read_buffer", "arguments": {"id": "$bins", "element_offset": 12, "count": 6},
   "expect": {
     "values.1": {"approx": 1.9767036, "rel": 1e-6},
     "values.5": {"approx": 0.0002373137, "rel": 1e-5}}},

  {"note": "Stage 4: spectral RMS motions, mean added resistance, and Ochi bow slamming.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"wE": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$wE", "values": [0.002, 0.0035, 0.0018]}},
  {"tool": "run_kernel",
   "arguments": {
     "bundle": "seakeeping_strip", "kernel": "strip_spectral_response_f64",
     "inputs": {
       "raos": "$raos", "queries": "$queries", "weightE": "$wE",
       "vessel": {
         "rho": 1000.0, "g": 9.81, "lengthL": 3.0, "beamB": 0.6, "draftT": 0.1875,
         "kg": 0.1875, "kxx": 0.192, "kyy": 0.75, "kzz": 0.75, "chineFactor": 0.0,
         "xBow": -1.2, "zBowDraft": 0.1875, "vSlamCrit": 0.504519642829, "uRefDamp": 1.085}}},
   "expect": {
     "faultBits": 0,
     "outputs.out.rmsHeave": {"approx": 0.0795371, "rel": 1e-6},
     "outputs.out.rmsRollDeg": {"approx": 6.2555802, "rel": 1e-6},
     "outputs.out.rmsPitchDeg": {"approx": 6.2026216, "rel": 1e-6},
     "outputs.out.rawMeanN": {"approx": 21.8099447, "rel": 1e-6},
     "outputs.out.pSlam": {"approx": 0.3029239, "rel": 1e-6}}}
]
```

## Viewing results

- **RAO curves vs wavelength or frequency:** read the `16 * NF` `f64` output of `strip_rao_6dof_f64`
  and pass sliced columns (`offset 3` heave, `offset 4` roll, `offset 5` pitch, `offset 11`
  `sigmaAwX`, stride `16`) to `open_view_plot(series=[{name, x, y}])`.
- **2D speed or heading polar (`N_freq x N_head`):** copy one RAO column into a flat `f64` buffer of
  length `N_freq * N_head` and display it with
  `open_view_field(buffer=..., dims=[N_freq, N_head], layout='xyz', mode='slice2d', colormap='viridis')`.
- **Directional wave spectrum:** extract slot 4 (`sDens`) or slot 5 (`weightE`) from
  `strip_jonswap_grid_f64` and plot or view it on `(omega, beta)`.

## Pitfalls

- **Sign of `x` and `xBow`.** The bow is at **`x < 0`** (`xBow` negative) and `betaRad = pi` is head
  seas. Reversing the station `x` signs while keeping `betaRad = pi` puts the bow in the stern wake
  and corrupts `c35`, pitch phase and bow slamming.
- **`b` is half-beam, `area` is full area.** Passing full beam in `b` doubles waterplane area `aWp`
  and multiplies transverse `BM_T` (and therefore `c44`) by 8.
- **`kg` is above the keel, while `zB` is relative to `z = 0`.** Internally `zG = kg - draftT`.
  Passing `zG` (`0`) in `kg` puts the CG at the keel and over-predicts roll stiffness `c44`.
- **Pre-allocate `f64` output buffers for `strip_rao_6dof_f64` and `strip_jonswap_grid_f64`.**
  Without `"out": {"out": id}` the returned buffer has a struct dtype that `read_buffer` rejects.
- **`strip_jonswap_grid_f64` normalizes over the supplied bins.** Regardless of how narrow or coarse
  `omegaGrid` and `betaGrid` are, `weightE` is scaled so its sum across the buffer equals `hs^2 / 16`.
  Cover at least `0.5 * wp .. 2.5 * wp` and `|beta - betaMean| <= pi / 2` (for `spreadS > 0`) so
  tail energy is not folded into a few interior bins.
- **Following-sea `omegaE -> 0` resonance.** When `omega0 - k * u0 * cos(betaRad)` crosses zero in
  following/stern-quartering seas, wave radiation damping drops while wave excitation remains finite;
  smooth floors keep the solve finite, but linear strip theory over-predicts amplitudes near `omegaE = 0`.
