---
title: Self-Propelled Hull, FPP Powering & 3D Actuator-Disk Coupling
category: Hydrodynamics & Potential Flow
summary: ITTC-78 fixed-pitch propeller self-propulsion operating points, 3D Hough-Ordway/Goldstein actuator-disk wake sampling and thrust/swirl injection, and closed-loop PI RPM governing with @grad differentiation.
---

# Self-Propelled Hull, FPP Powering & 3D Actuator-Disk Coupling (`self_propulsion`)

Couples bare-hull resistance and 3D CFD velocity fields with a fixed-pitch propeller (FPP) in
four `@grad`-differentiable `f64` kernels. `sp_operating_point_f64` solves the exact nonlinear
ITTC-78 self-propulsion balance `T(n, J) * (1 - t) = R_T - SFC` across a speed table and returns
shaft rate, advance ratio, delivered/brake power, efficiencies (`eta_O`, `eta_H`, `eta_D`), and
momentum-theory axial self-induction. `sp_disk_sample_f64` and `sp_disk_inject_f64` sample live
CFD wake velocity inside a 3D Hough–Ordway / Goldstein actuator disk and inject exact thrust- and
torque-conserving axial plus tangential swirl momentum. `sp_coupled_governor_step_f64` closes the
loop in time-marching CFD runs with a momentum-consistent self-induction wake estimator and
anti-windup PI RPM governor.

For open-water propeller blade design and `@grad` pitch/chord optimization use `prop_vlm_grad`; for
3D blade CAD generation use `prop_cad`; for the surrounding two-phase flow solve use `interfoam`
or `seakeeping`.

## Conventions

- **Axes and units.** SI units (`m`, `s`, `kg`, `N`, `N·m`, `W`, `rev/s`), all values `f64`.
  `disk.axis` is a unit vector pointing **aft** (the direction thrust accelerates water); right-handed
  tangential swirl is generated along `(-disk.axis) x rHat`.
- **`speeds` buffer (`Buf[SpHullSpeed, NV]`).** Allocate `alloc_buffer(dtype='f64', length=6*NV)`.
  Six `f64` per speed row: `[uShip, rBare, wakeFrac, thrustDed, etaR, sfc]`:
  - `uShip`: ship speed `U` (m/s).
  - `rBare`: bare-hull towed resistance `R_T` (N).
  - `wakeFrac`: Taylor effective wake fraction `w = 1 - V_A / U`.
  - `thrustDed`: thrust deduction factor `t = (R_SP - R_T) / T`.
  - `etaR`: relative rotative efficiency `eta_R` (typically `1.00–1.03`).
  - `sfc`: optional model-scale skin-friction correction force `SFC` (N; `0.0` at full scale).
- **`prop` (`SpPropCurve`).** JSON object for quadratic open-water curves
  `KT(J) = kt0 + kt1*J + kt2*J^2` and `10*KQ(J) = kq0 + kq1*J + kq2*J^2` (clamped smoothly to
  `J in [-0.2, 1.5]`):
  `{"dProp", "rho", "kt0", "kt1", "kt2", "kq0", "kq1", "kq2", "etaShaft"}`.
- **Operating-point output (`Buf[SpOperatingPoint, NV]`).** Pre-allocate `16 * NV` `f64` and pass
  via `out` to read flat: `[uShip, nRps, va, jAdv, kt, kq10, thrustN, torqueNm, peW, pdW, pbW,
  etaO, etaH, etaD, ctLoading, uIndAxial]`.
- **`cells` buffer (`Buf[SpFluidCell, N]`).** Allocate `9 * N` `f64`: per cell
  `[pos.x, pos.y, pos.z, vel.x, vel.y, vel.z, alpha, bc, phi]`. A cell is active inside the disk
  only when `bc > -1.125`, `phi > -0.45 * disk.dx`, `alpha > 0.25`, `|xa| <= 2.5 * disk.halfThick`,
  and radial distance `r <= disk.rEff + 0.5 * disk.dx`.
- **`disk` (`SpDiskGeom`).** JSON object:
  `{"ctr": {"x", "y", "z"}, "axis": {"x", "y", "z"}, "rHub", "rEff", "halfThick", "dx", "dV", "rhoWater"}`.
- **Injected velocity output (`Buf[Vec3[F64], N]`).** Pre-allocate `3 * N` `f64` and pass via `out`
  to read updated `[u, v, w]` per cell. Air/water cell density is `1.2 + (rhoWater - 1.2) * alpha`,
  and every updated component is clamped to `[-uCap, uCap]`.
- **`gov` (`SpGovernorParams`).** JSON object:
  `{"nRef", "kp", "ki", "nMin", "nMax", "intClamp"}` with positional PI law
  `errF = (fxHull - sfc) - thrustN`, `intErrNext = clamp(intErrCur + errF * dt, -intClamp, intClamp)`,
  `nNext = clamp(nRef + kp * errF + ki * intErrNext, nMin, nMax)`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `sp_operating_point_f64` | powering table, `@grad` | Vectorized 16-step Newton solve of `T(n, J) * (1 - t) = R_T - SFC` across `NV` speeds, returning full ITTC-78 operating point (`nRps`, `J`, `KT`, `10KQ`, `T`, `Q`, `P_E`, `P_D`, `P_B`, `eta_O`, `eta_H`, `eta_D`, `C_T`, `u_ind`). |
| `sp_disk_sample_f64` | CFD wake sampler, `@grad` | Integrates 3D Hough–Ordway / Goldstein disk normalization sums (`wSum`, `wrSum`), weight-averaged axial disk velocity `uDiskAvg`, and active water cell weight `activeW` over `N` CFD cells. |
| `sp_disk_inject_f64` | CFD momentum injector, `@grad` | Injects exact thrust- and torque-conserving axial and right-handed swirl body forces over one step `dt` into `N` CFD cells (`sum rho*dv_ax/dt*dV == thrustN`, `sum rho*r*dv_t/dt*dV == torqueNm`). |
| `sp_coupled_governor_step_f64` | PI RPM governor, `@grad` | Removes momentum-theory self-induction `uInd` from `uDisk` via 12-step Newton to recover `vaEst`, evaluates FPP `(T, Q)`, and advances the anti-windup positional PI RPM governor by `dt`. |

## Pipeline

1. **Powering curve.** Fit quadratic open-water coefficients `(kt0..kt2, kq0..kq2)` from EFD or
   `prop_vlm_grad` and pack bare-hull speed rows `(U, R_T, w, t, eta_R, SFC)` into `speeds`. Call
   `sp_operating_point_f64` to get the self-propulsion RPM, delivered power `P_D`, and feed-forward
   `nRef`.
2. **Disk sampling (per CFD step).** Pack the 3D VOF/seakeeping cell state around the stern into
   `cells` (`SpFluidCell`) and call `sp_disk_sample_f64` to obtain `(wSum, wrSum, uDiskAvg, activeW)`.
3. **Closed-loop RPM & thrust update.** Pass `uDisk = uDiskAvg`, current hull drag `fxHull`, `sfc`,
   current `(nCur, intErrCur)`, and `dt` into `sp_coupled_governor_step_f64` to obtain `(nNext,
   intErrNext, thrustN, torqueNm)`.
4. **Momentum injection.** Pass `(wSum, wrSum, thrustN, torqueNm, dt, uCap)` into
   `sp_disk_inject_f64` to update cell velocities before the next pressure-projection step.
5. **Sensitivity analysis.** Call `run_grad` on any of the four kernels to differentiate delivered
   power, efficiency, or injected wake velocities with respect to hull resistance, wake fraction,
   or propeller curve parameters.

## Worked example

Tokyo 2015 JBC Case 1.5a self-propulsion benchmark (`U = 1.179 m/s`, `R_T = 36.44 N`, `w = 0.448`,
`t = 0.197`, `eta_R = 1.011`, `SFC = 18.2 N`, `D_p = 0.203 m`, fresh water `rho = 1000 kg/m^3`),
paired with a second speed (`1.35 m/s`), a 6-cell stern actuator-disk sample/inject check, and one
closed-loop PI governor step. At `1.179 m/s`, the exact ITTC-78 operating point is
`n_SP = 7.83727 rps` (matching JBC EFD `7.80 rps` within `+0.47%`), `J = 0.40906`, `KT = 0.21777`,
`T = 22.7148 N`, `P_D = 29.3036 W`, and `eta_D = 0.73387`.

```json lamp-example
[
  {"note": "Two JBC hull speed rows (6 f64 each): [uShip, rBare, wakeFrac, thrustDed, etaR, sfc].",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 12}, "save": {"speeds": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$speeds", "values": [
    1.179, 36.44, 0.448, 0.197, 1.011, 18.2,
    1.35,  48.5,  0.435, 0.192, 1.01,  22.0]}},
  {"note": "Pre-allocate flat output for 2 SpOperatingPoint structs (16 f64 each).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 32}, "save": {"opOut": "id"}},
  {"note": "Solve ITTC-78 self-propulsion operating points for both speeds.",
   "tool": "run_kernel",
   "arguments": {"bundle": "self_propulsion", "kernel": "sp_operating_point_f64",
                 "inputs": {"speeds": "$speeds",
                            "prop": {"dProp": 0.203, "rho": 1000.0,
                                     "kt0": 0.355278076923077, "kt1": -0.2693573044602462, "kt2": -0.16329347123464666,
                                     "kq0": 0.39079291208791234, "kq1": -0.1445776664511969, "kq2": -0.2839851325145428,
                                     "etaShaft": 0.98}},
                 "out": {"out": "$opOut"}},
   "expect": {"faultBits": 0}},
  {"note": "Check JBC Case 1.5a row 0: nRps=7.83727, J=0.40906, KT=0.21777, T=22.7148 N, PD=29.3036 W, etaD=0.73387.",
   "tool": "read_buffer", "arguments": {"id": "$opOut", "count": 16},
   "expect": {"values.1": {"approx": 7.837267, "rel": 1e-6},
              "values.3": {"approx": 0.409065, "rel": 1e-5},
              "values.4": {"approx": 0.217769, "rel": 1e-5},
              "values.6": {"approx": 22.714819, "rel": 1e-6},
              "values.9": {"approx": 29.303619, "rel": 1e-5},
              "values.13": {"approx": 0.733867, "rel": 1e-5}}},

  {"note": "Six fluid cells inside the stern actuator disk (9 f64 each: pos[3], vel[3], alpha, bc, phi).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 54}, "save": {"cells": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$cells", "values": [
    6.89,  0.05, -0.24,  0.72,  0.02, -0.01,  0.94, 0.0, 0.12,
    6.91, -0.06, -0.25,  0.68, -0.01,  0.02,  0.96, 0.0, 0.15,
    6.92,  0.04, -0.34,  0.75,  0.01,  0.01,  0.91, 0.0, 0.11,
    6.88, -0.05, -0.33,  0.70, -0.02, -0.01,  0.93, 0.0, 0.14,
    6.90,  0.08, -0.29,  0.81,  0.03,  0.00,  0.95, 0.0, 0.18,
    6.91, -0.07, -0.28,  0.78, -0.01,  0.01,  0.89, 0.0, 0.16]}},

  {"note": "Sample disk weights and weight-averaged axial velocity.",
   "tool": "run_kernel",
   "arguments": {"bundle": "self_propulsion", "kernel": "sp_disk_sample_f64",
                 "inputs": {"cells": "$cells",
                            "disk": {"ctr": {"x": 6.905, "y": 0.0, "z": -0.2875},
                                     "axis": {"x": 1.0, "y": 0.0, "z": 0.0},
                                     "rHub": 0.0183, "rEff": 0.1215, "halfThick": 0.0765,
                                     "dx": 0.09, "dV": 0.000729, "rhoWater": 1000.0}}},
   "save": {"wSum": "outputs.out.wSum", "wrSum": "outputs.out.wrSum"},
   "expect": {"faultBits": 0,
              "outputs.out.wSum": {"approx": 2.452177, "rel": 1e-5},
              "outputs.out.uDiskAvg": {"approx": 0.740656, "rel": 1e-5},
              "outputs.out.activeW": {"approx": 5.58, "rel": 1e-6}}},

  {"note": "Inject 22.7 N axial thrust and 0.62 N*m swirl torque over dt = 4 ms.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 18}, "save": {"velOut": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "self_propulsion", "kernel": "sp_disk_inject_f64",
                 "inputs": {"cells": "$cells",
                            "disk": {"ctr": {"x": 6.905, "y": 0.0, "z": -0.2875},
                                     "axis": {"x": 1.0, "y": 0.0, "z": 0.0},
                                     "rHub": 0.0183, "rEff": 0.1215, "halfThick": 0.0765,
                                     "dx": 0.09, "dV": 0.000729, "rhoWater": 1000.0},
                            "wSum": "$wSum", "wrSum": "$wrSum",
                            "thrustN": 22.7, "torqueNm": 0.62, "dt": 0.004, "uCap": 7.4},
                 "out": {"out": "$velOut"}},
   "expect": {"faultBits": 0}},
  {"note": "Cell 0 velocity accelerates axially (0.72 -> 0.74213 m/s) with swirl in (y, z).",
   "tool": "read_buffer", "arguments": {"id": "$velOut", "count": 3},
   "expect": {"values.0": {"approx": 0.742132, "rel": 1e-5},
              "values.1": {"approx": 0.026037, "rel": 1e-4},
              "values.2": {"approx": -0.016355, "rel": 1e-4}}},

  {"note": "Closed-loop PI RPM governor step removing self-induction from uDisk = 0.95 m/s.",
   "tool": "run_kernel",
   "arguments": {"bundle": "self_propulsion", "kernel": "sp_coupled_governor_step_f64",
                 "inputs": {"uDisk": 0.95, "fxHull": 42.5, "sfc": 18.2,
                            "nCur": 8.2, "intErrCur": 1.5, "dt": 0.004,
                            "prop": {"dProp": 0.203, "rho": 1000.0,
                                     "kt0": 0.355278076923077, "kt1": -0.2693573044602462, "kt2": -0.16329347123464666,
                                     "kq0": 0.39079291208791234, "kq1": -0.1445776664511969, "kq2": -0.2839851325145428,
                                     "etaShaft": 0.98},
                            "gov": {"nRef": 7.8, "kp": 0.03, "ki": 0.2,
                                    "nMin": 2.0, "nMax": 25.0, "intClamp": 200.0}}},
   "expect": {"faultBits": 0,
              "outputs.out.nNext": {"approx": 7.894093, "rel": 1e-5},
              "outputs.out.vaEst": {"approx": 0.446128, "rel": 1e-5},
              "outputs.out.uInd": {"approx": 0.503872, "rel": 1e-5},
              "outputs.out.thrustN": {"approx": 30.985279, "rel": 1e-5}}}
]
```

## Viewing results

- Powering curves: plot `pdW`, `pbW`, `nRps`, and `etaD` (stride-16 offsets `9, 10, 1, 13` from
  `sp_operating_point_f64`) against `uShip` with `open_view_plot`.
- Closed-loop governor convergence: record `nNext`, `thrustN`, and `fxHull - sfc` per time step
  with `append_plot_points` to verify steady self-propulsion convergence.
- Actuator-disk slipstream: scatter or slice the injected velocity field in the surrounding 3D
  `interfoam` / `seakeeping` grid with `open_view_field`.

## Pitfalls

- **`axis` sign convention.** `disk.axis` points **aft** (the direction thrust pushes water, e.g.
  `(+1, 0, 0)` when the ship moves toward `-x`, or `(-1, 0, 0)` when the ship moves toward `+x`).
  Reversing `axis` pushes water forward and flips the sign of `uDiskAvg`.
- **`10*KQ` scaling.** `SpPropCurve.kq0..kq2` and `SpOperatingPoint.kq10` / `SpGovernorOut.kq10`
  follow the marine towing-tank `10 * K_Q` convention, not raw `K_Q`. Passing raw `K_Q` coefficients
  under-predicts torque and delivered power by `10×`.
- **Struct outputs must be pre-allocated to read.** `sp_operating_point_f64` (`16 * NV` `f64`) and
  `sp_disk_inject_f64` (`3 * N` `f64`) return struct buffers; pass a flat `f64` buffer via `out`
  before calling `read_buffer`.
- **Empty or emerged disk (`wSum == 0`).** If the disk sits in air (`alpha <= 0.25`) or inside the
  solid hull (`phi <= -0.45 * dx`), `wSum` and `activeW` return `0`; check `wSum > 0` before calling
  `sp_disk_inject_f64` so thrust is not discarded.
- **Model-scale `SFC`.** At model scale, include the ITTC-78 skin-friction correction force `sfc`
  (N) so the propeller balances `R_T - SFC`; at full scale set `sfc = 0.0`.
