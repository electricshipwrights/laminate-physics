---
title: Hull Self-Propulsion & 3D Actuator Disk
category: Hydrodynamics & Potential Flow
summary: ITTC-78 hull-propeller operating-point solver, closed-loop PI shaft-speed governor, and thrust/torque-conserving 3D Hough-Ordway actuator-disk sampling and injection, all differentiable with @grad.
---

# Hull Self-Propulsion & 3D Actuator Disk (`self_propulsion`)

Couples bare-hull resistance and wake/thrust-deduction factors with open-water propeller curves, both
as a fast 1D speed-powering table (`sp_operating_point_f64`) and as a live 3D body-force actuator
disk inside VOF / URANS CFD grids (`sp_disk_sample_f64`, `sp_coupled_governor_step_f64`,
`sp_disk_inject_f64`). All four kernels run in `f64` and carry `@grad` reverse-mode derivatives so
hull resistance, wake fraction and propeller curves (`prop_vlm_grad`) can be co-optimized directly
for delivered or brake power `P_D` / `P_B`.

`sp_operating_point_f64` uses quadratic fits `K_T(J)` and `10 K_Q(J)` over `J in [-0.2, 1.5]`. For
blade-level radial schedule design, fit those quadratics from `prop_vlm_grad` evaluations around the
target `J` (or differentiate through both). The 3D actuator disk models time-averaged axial and
tangential momentum sources without resolving individual rotating blades.

## Conventions

- **Units and axes.** SI units (`m`, `s`, `kg`, `N`, `N m`, `W`, `rev/s`). Everything is `f64`. In
  the 3D disk kernels, **`disk.axis` is a unit vector pointing aft (downstream)**: positive `thrustN`
  accelerates water in the `+axis` direction (pushing the ship toward `-axis`), matching standard CFD
  towing tanks where inflow moves toward `+x` (`axis = (1, 0, 0)`). Swirl velocity is injected along
  `axis x r_perp` (right-handed about `+axis`).
- **Propeller curve (`SpPropCurve`).** 9-field JSON object:
  `dProp, rho, kt0, kt1, kt2, kq0, kq1, kq2, etaShaft`, parameterizing
  `K_T(J) = kt0 + kt1 * J + kt2 * J^2` and **`10 * K_Q(J) = kq0 + kq1 * J + kq2 * J^2`** (note the
  standard ITTC factor of `10` on `kq0..kq2`). Open-water torque is `Q_O = (10 K_Q / 10) * rho * n^2 * D^5`.
- **Flat buffer layouts.** Allocate input and output buffers as plain `f64`:
  - `speeds` (`6 * NV` `f64` for `sp_operating_point_f64`): per speed point
    `uShip, rBare, wakeFrac, thrustDed, etaR, sfc`. Advance speed is `V_A = uShip * (1 - wakeFrac)`,
    required thrust is `T = (rBare - sfc) / (1 - thrustDed)`, behind-hull torque is
    `Q = Q_O / etaR`, effective power is `P_E = (rBare - sfc) * uShip`, delivered power is
    `P_D = 2 * pi * n * Q`, and brake power is `P_B = P_D / etaShaft`. Set `sfc = 0` at full scale.
  - `SpOperatingPoint` (`16 * NV` `f64`, output of `sp_operating_point_f64`):
    `uShip, nRps, va, jAdv, kt, kq10, thrustN, torqueNm, peW, pdW, pbW, etaO, etaH, etaD, ctLoading,
    uIndAxial`.
  - `cells` (`9 * N` `f64` for `sp_disk_sample_f64` and `sp_disk_inject_f64`): per fluid cell
    `pos.x, pos.y, pos.z, vel.x, vel.y, vel.z, alpha, bc, phi`. A cell participates in the disk only
    when `bc > -1.125` (fluid domain), `phi > -0.45 * dx` (outside solid hull interior) and
    `alpha > 0.25` (submerged water).
  - `sp_disk_inject_f64` output (`3 * N` `f64`): updated cell velocities `vel.x, vel.y, vel.z`.
- **`disk` (`SpDiskGeom`).** JSON object `{ctr: {x,y,z}, axis: {x,y,z}, rHub, rEff, halfThick, dx,
  dV, rhoWater}`. Cells within `|x_axial| <= 2.5 * halfThick` and `r <= rEff + 0.5 * dx` receive a
  smooth Gaussian-axial × Hough-Ordway radial weight `w_i * alpha_i`. Dividing by `(wSum * dV)` and
  `(wrSum * dV)` from `sp_disk_sample_f64` guarantees that the discrete sum of
  `rho_i * dV * (vel_new - vel_old) / dt` equals `thrustN` along `axis` and `torqueNm` about `ctr`
  to machine precision (`< 1e-12`), provided `uCap` is not exceeded.
- **`gov` (`SpGovernorParams`).** `{nRef, kp, ki, nMin, nMax, intClamp}` for the PI controller
  `nNext = clamp(nRef + kp * errF + ki * intErrNext, nMin, nMax)` where `errF = fxHull - sfc - T(nCur)`
  is the net longitudinal force deficit on the self-propelled hull. Notice `sp_coupled_governor_step_f64`
  subtracts momentum-theory axial self-induction `uInd` from `uDisk` (`uDisk = V_A + uInd`) so the
  sampled disk velocity inside the propeller slipstream is never mistaken for far-field `V_A`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `sp_operating_point_f64` | 1D powering, `@grad` | Solves `T(n) = (rBare - sfc) / (1 - thrustDed)` across `NV` ship speeds and returns shaft rate, `J`, `K_T`, `10 K_Q`, thrust, torque, `P_E/P_D/P_B`, `etaO/etaH/etaD`, `C_T` and `uIndAxial`. |
| `sp_disk_sample_f64` | 3D disk 1, `@grad` | Integrates Hough-Ordway weights over `cells` to return `{wSum, wrSum, uDiskAvg, activeW}`. |
| `sp_coupled_governor_step_f64` | 3D disk 2, `@grad` | Solves `uDisk = V_A + uInd(T(nCur, V_A))` for `V_A`, evaluates `(thrustN, torqueNm)` at `nCur`, and advances the PI shaft-rate controller `(nCur, intErrCur) -> (nNext, intErrNext)`. |
| `sp_disk_inject_f64` | 3D disk 3, `@grad` | Applies normalized axial + swirl momentum body forces `(thrustN, torqueNm)` over `dt` to `cells` (clamping component magnitudes to `uCap`) and returns the updated `3 * N` velocity buffer. |

## Pipeline

**Steady powering curve (`sp_operating_point_f64`):**
1. Assemble `speeds` (`6 * NV` `f64`) from towing-tank EFD or `hullwave_steady` / `interfoam` calm
   resistance runs, and fit quadratic `SpPropCurve` coefficients from open-water tests or
   `prop_vlm_grad`.
2. Pre-allocate an `f64` buffer of length `16 * NV` and call `sp_operating_point_f64` with
   `"out": {"out": id}`. Check that `jAdv` lies inside the open-water range `[0, 1.5]` and
   `etaD = peW / pdW`.
3. For `@grad` hull-propeller co-design, call `run_grad` seeding `pdW` or `pbW` (`1.0` at the design
   speed weight) to obtain exact sensitivities wrt `rBare`, `wakeFrac`, `thrustDed` and every
   `SpPropCurve` coefficient simultaneously.

**Coupled 3D CFD self-propulsion loop (`sp_disk_*` + `sp_coupled_governor_step_f64`):**
1. Initialize `nCur = nRef` (from `sp_operating_point_f64`) and `intErrCur = 0`.
2. Each CFD step: pack `(pos, vel, alpha, bc, phi)` into `cells`, call `sp_disk_sample_f64` to get
   `(wSum, wrSum, uDiskAvg, activeW)`, call `sp_coupled_governor_step_f64` with `uDisk = uDiskAvg`
   and the hull drag `fxHull`, then call `sp_disk_inject_f64` with `(wSum, wrSum, thrustN, torqueNm)`
   and write the updated velocities back into the CFD grid.

## Worked example

First, the Tokyo 2015 Workshop Japan Bulk Carrier (JBC) Case 1.5a model self-propulsion point
(`U = 1.179` m/s, `R_T = 36.44` N, `SFC = 18.20` N, `w = 0.448`, `t = 0.197`, `eta_R = 1.011`,
propeller MP687 `D = 0.203` m) plus a second speed at `1.35` m/s. Required thrust at `1.179` m/s is
`(36.44 - 18.20) / (1 - 0.197) = 22.7148` N; `sp_operating_point_f64` converges to
`nRps = 7.8373` rev/s (experiment: `7.80` rev/s, `+0.47%`), `K_T = 0.2178` (`0.217` EFD),
`P_D = 29.30` W and `eta_D = 0.7339`. Differentiating `thrustN` at speed 0 gives the exact thrust
deduction multiplier `d(T)/d(rBare) = 1 / (1 - 0.197) = 1.245330`.

Second, a 6-cell fluid patch inside the MP687 disk (`ctr = (6.905, 0, -0.2875)` m, `dx = 0.09` m,
`dV = 0.000729` m^3): `sp_disk_sample_f64` measures `wSum = 2.4522` and `uDiskAvg = 0.7407` m/s;
`sp_coupled_governor_step_f64` separates `vaEst = 0.4461` m/s from self-induction `uInd = 0.5039` m/s
at `uDisk = 0.95` m/s and steps `nCur: 8.20 -> 7.8941` rev/s; and `sp_disk_inject_f64` accelerates the
cells along `+x` (`0.72 -> 0.7421` m/s on cell 0) while adding right-handed swirl in `(y, z)`.

```json lamp-example
[
  {"note": "Two ship speeds (6 f64 each): Tokyo 2015 JBC Case 1.5a (1.179 m/s) and 1.35 m/s.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 12}, "save": {"speeds": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$speeds", "values": [
    1.179, 36.44, 0.448, 0.197, 1.011, 18.2,
    1.350, 48.50, 0.435, 0.192, 1.010, 22.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 32}, "save": {"opOut": "id"}},

  {"note": "Solve ITTC-78 self-propulsion operating points for NMRI MP687 (D = 0.203 m).",
   "tool": "run_kernel",
   "arguments": {
     "bundle": "self_propulsion", "kernel": "sp_operating_point_f64",
     "inputs": {
       "speeds": "$speeds",
       "prop": {
         "dProp": 0.203, "rho": 1000.0,
         "kt0": 0.355278076923, "kt1": -0.269357304460, "kt2": -0.163293471235,
         "kq0": 0.390792912088, "kq1": -0.144577666451, "kq2": -0.283985132515,
         "etaShaft": 0.98}},
     "out": {"out": "$opOut"}},
   "expect": {"faultBits": 0}},

  {"note": "JBC 1.179 m/s operating point: nRps = 7.8373 rps, KT = 0.2178, T = 22.7148 N, PD = 29.3036 W, etaD = 0.7339.",
   "tool": "read_buffer", "arguments": {"id": "$opOut", "count": 16},
   "expect": {
     "values.1": {"approx": 7.8372670, "rel": 1e-6},
     "values.4": {"approx": 0.2177689, "rel": 1e-6},
     "values.6": {"approx": 22.7148194, "rel": 1e-6},
     "values.9": {"approx": 29.3036186, "rel": 1e-6},
     "values.13": {"approx": 0.7338670, "rel": 1e-6}}},

  {"note": "@grad check: seed thrustN (slot 6 of speed 0) with 1.0 -> d(thrustN)/d(rBare_0) = 1 / (1 - 0.197) = 1.245330.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 32}, "save": {"dOp": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$dOp", "element_offset": 6, "values": [1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 12}, "save": {"gSpeeds": "id"}},
  {"tool": "run_grad",
   "arguments": {
     "bundle": "self_propulsion", "kernel": "sp_operating_point_f64",
     "inputs": {
       "speeds": "$speeds",
       "prop": {
         "dProp": 0.203, "rho": 1000.0,
         "kt0": 0.355278076923, "kt1": -0.269357304460, "kt2": -0.163293471235,
         "kq0": 0.390792912088, "kq1": -0.144577666451, "kq2": -0.283985132515,
         "etaShaft": 0.98}},
     "cotangents": {"dOut": "$dOp"},
     "grad_out": {"out_speeds": "$gSpeeds"}},
   "expect": {"faultBits": 0}},
  {"tool": "read_buffer", "arguments": {"id": "$gSpeeds", "element_offset": 1, "count": 1},
   "expect": {"values.0": {"approx": 1.2453300, "rel": 1e-6}}},

  {"note": "6 submerged CFD cells inside the stern actuator disk (9 f64 per cell: pos, vel, alpha, bc, phi).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 54}, "save": {"cells": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$cells", "values": [
    6.89,  0.05, -0.24, 0.72,  0.02, -0.01, 0.94, 0.0, 0.12,
    6.91, -0.06, -0.25, 0.68, -0.01,  0.02, 0.96, 0.0, 0.15,
    6.92,  0.04, -0.34, 0.75,  0.01,  0.01, 0.91, 0.0, 0.11,
    6.88, -0.05, -0.33, 0.70, -0.02, -0.01, 0.93, 0.0, 0.14,
    6.90,  0.08, -0.29, 0.81,  0.03,  0.00, 0.95, 0.0, 0.18,
    6.91, -0.07, -0.28, 0.78, -0.01,  0.01, 0.89, 0.0, 0.16]}},

  {"note": "Sample disk weights and mean axial inflow.",
   "tool": "run_kernel",
   "arguments": {
     "bundle": "self_propulsion", "kernel": "sp_disk_sample_f64",
     "inputs": {
       "cells": "$cells",
       "disk": {
         "ctr": {"x": 6.905, "y": 0.0, "z": -0.2875},
         "axis": {"x": 1.0, "y": 0.0, "z": 0.0},
         "rHub": 0.0183, "rEff": 0.1215, "halfThick": 0.0765,
         "dx": 0.09, "dV": 0.000729, "rhoWater": 1000.0}}},
   "save": {"wSum": "outputs.out.wSum", "wrSum": "outputs.out.wrSum"},
   "expect": {
     "faultBits": 0,
     "outputs.out.wSum": {"approx": 2.4521767, "rel": 1e-6},
     "outputs.out.uDiskAvg": {"approx": 0.7406562, "rel": 1e-6},
     "outputs.out.activeW": {"approx": 5.58, "rel": 1e-9}}},

  {"note": "Coupled PI governor + axial self-induction step.",
   "tool": "run_kernel",
   "arguments": {
     "bundle": "self_propulsion", "kernel": "sp_coupled_governor_step_f64",
     "inputs": {
       "uDisk": 0.95, "fxHull": 42.5, "sfc": 18.2, "nCur": 8.2, "intErrCur": 1.5, "dt": 0.004,
       "prop": {
         "dProp": 0.203, "rho": 1000.0,
         "kt0": 0.355278076923, "kt1": -0.269357304460, "kt2": -0.163293471235,
         "kq0": 0.390792912088, "kq1": -0.144577666451, "kq2": -0.283985132515,
         "etaShaft": 0.98},
       "gov": {"nRef": 7.8, "kp": 0.03, "ki": 0.2, "nMin": 2.0, "nMax": 25.0, "intClamp": 200.0}}},
   "expect": {
     "faultBits": 0,
     "outputs.out.nNext": {"approx": 7.8940934, "rel": 1e-6},
     "outputs.out.vaEst": {"approx": 0.4461284, "rel": 1e-6},
     "outputs.out.uInd": {"approx": 0.5038716, "rel": 1e-6},
     "outputs.out.thrustN": {"approx": 30.9852789, "rel": 1e-6}}},

  {"note": "Inject axial thrust (22.7 N) and swirl torque (0.62 N m) into the 6 fluid cells.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 18}, "save": {"velOut": "id"}},
  {"tool": "run_kernel",
   "arguments": {
     "bundle": "self_propulsion", "kernel": "sp_disk_inject_f64",
     "inputs": {
       "cells": "$cells",
       "disk": {
         "ctr": {"x": 6.905, "y": 0.0, "z": -0.2875},
         "axis": {"x": 1.0, "y": 0.0, "z": 0.0},
         "rHub": 0.0183, "rEff": 0.1215, "halfThick": 0.0765,
         "dx": 0.09, "dV": 0.000729, "rhoWater": 1000.0},
       "wSum": "$wSum", "wrSum": "$wrSum",
       "thrustN": 22.7, "torqueNm": 0.62, "dt": 0.004, "uCap": 7.4},
     "out": {"out": "$velOut"}},
   "expect": {"faultBits": 0}},
  {"tool": "read_buffer", "arguments": {"id": "$velOut", "count": 3},
   "expect": {
     "values.0": {"approx": 0.7421324, "rel": 1e-6},
     "values.1": {"approx": 0.0260370, "rel": 1e-5},
     "values.2": {"approx": -0.0163548, "rel": 1e-5}}}
]
```

## Viewing results

- **Speed-powering curves:** read `opOut` (`16 * NV` `f64`) and pass `uShip` (`offset 0, stride 16`)
  against `nRps` (`offset 1`), `pdW` (`offset 9`), `pbW` (`offset 10`) and `etaD` (`offset 13`) to
  `open_view_plot`.
- **3D slipstream & swirl:** copy the `3 * N` velocity output of `sp_disk_inject_f64` into an `f32`
  slice buffer and view axial jet speedup (`vel.x`) or transverse swirl (`vel.y`, `vel.z`) with
  `open_view_field(mode='slice2d', colormap='coolwarm')`.
- **Governor convergence:** stream `(t, nNext)` and `(t, thrustN)` into `append_plot_points`.

## Pitfalls

- **`kq0..kq2` fit `10 * K_Q(J)`, not `K_Q(J)`.** Passing unscaled `K_Q` coefficients under-predicts
  shaft torque and delivered power `P_D` by a factor of 10 and inflates `etaO` and `etaD` tenfold.
- **`disk.axis` must be unit length and point downstream.** A non-unit `axis` scales both axial
  distance `xa` and injected momentum, breaking thrust conservation; pointing `axis` forward reverses
  the slipstream jet.
- **Check `activeW` and `wSum` from `sp_disk_sample_f64`.** If the disk centre `ctr` is misplaced
  outside the water (`alpha <= 0.25`), inside the hull (`phi <= -0.45 * dx`), or on a grid finer/coarser
  than `rEff`, `wSum` falls to `0` (`1e-12` floor) and `sp_disk_inject_f64` leaves velocities
  unchanged (or hits `uCap` on a single cell). Keep `rEff >= 2 * dx` and `halfThick >= 0.8 * dx`.
- **`uCap` clips velocities silently.** Set `uCap` to match the host VOF solver's velocity cap
  (`2.5 * dx / dt` in `seakeeping` / `interfoam`); if cells hit `uCap`, discrete thrust conservation
  no longer holds and `dt` should be reduced.
- **Pre-allocate `f64` output buffers for `sp_operating_point_f64` and `sp_disk_inject_f64`.**
  Without `"out": {"out": id}` their outputs carry struct dtypes (`SpOperatingPoint`, `Vec3`) that
  `read_buffer` rejects.
