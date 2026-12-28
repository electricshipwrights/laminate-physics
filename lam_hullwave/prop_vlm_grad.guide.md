---
title: Differentiable Propeller Vortex Lattice
category: Adjoint Optimization (@grad)
summary: Open-water thrust, torque and efficiency of a propeller from radial pitch, camber, chord, skew, rake and thickness schedules, by a steady vortex-lattice model with exact gradients for blade optimization.
---

# Differentiable Propeller Vortex Lattice (`prop_vlm_grad`)

Computes the open-water performance of a propeller with `Z` identical blades at one advance ratio:
thrust coefficient, torque coefficient and efficiency, from six radial schedules that describe the
blade. The model is a steady vortex lattice on the blade's camber surface with a rigid helical
wake, plus empirical section drag. Its one kernel is differentiable, so `run_grad` returns the
gradient of any weighted sum of the outputs with respect to every schedule value in one call. On
32 panels a forward call takes tens of milliseconds and a gradient a few tenths of a second.

It models the propeller alone in uniform axial inflow: no hull wake, no hub, no cavitation, and
blade thickness enters only the drag. It is most accurate at moderate loading: against the
measured open-water curves of the five-bladed PPTC VP1304 propeller it gives `KT` within 0.5 % and
`10 KQ` about 3 % high at advance ratio 1.0, `KT` about 11 % low at 0.6 and about 15 % high at
1.4. For a wing or hydrofoil that does not rotate use `hullwave_vlm_grad`. To turn the schedules
into a solid blade use `prop_cad`, which takes the same buffers.

## Conventions

- **Axes.** The same frame as `prop_cad`. `x` is the shaft axis, positive downstream. The inflow
  moves toward `+x`; thrust is reported positive and pushes the propeller toward `-x`. The
  propeller is right-handed: it turns clockwise seen from astern. Blade 0 stands along `+z` with
  its leading edge toward `-x` and `+y`.
- **Units and precision.** Everything is `f64`. `rNodes`, `params.diam` and `params.dxStep` are in
  metres, `params.nRps` in rev/s, `params.rho` in kg/m^3, `params.nuCst` in centistokes (mm^2/s;
  water is 1.0 to 1.2). The six schedules are dimensionless.
- **Operating point.** The advance ratio is `J = V_A / (n D)`, with inflow speed `V_A` [m/s],
  shaft speed `n` [rev/s] and diameter `D` [m]. `R = D/2` is the tip radius.
- **Blade description.** `NS` radial nodes from the blade root to the tip make `NR = NS - 1`
  strips. `rNodes` is the radius of each node in **metres**, increasing; the first is the hub
  radius, not 0. The six schedules have one value per node and mean the same as in `prop_cad`:
  - `pitchD`: `P/D`. The pitch `P` is the axial advance of the section's helix in one turn; the
    section at radius `r` is inclined to the plane of rotation by `atan(P / (2 pi r))`.
  - `chordD`: chord length over diameter, `c/D`.
  - `camberC`: maximum camber over chord, `f/c`, of a parabolic camber line that bulges toward the
    suction side (upstream).
  - `skewD`: shift of the section along its helix, over `D`. Positive is toward the trailing edge.
  - `rakeD`: axial shift of the section, over `D`. Positive is aft.
  - `thickD`: maximum thickness over diameter, `t/D`. It is used only by the drag model.

  Between nodes the schedules are interpolated linearly. For scale, VP1304
  (`D = 0.25` m, nodes from `r/R = 0.3` to 0.995) has `pitchD` 1.37 to 1.63, `chordD` 0.14 to 0.43,
  `camberC` 0.015 to 0.030, and `thickD` 0.054 at the root falling to 0.007 at the tip.
- **Lattice.** Each strip is cut into `NC` chordwise panels, so blade 0 has `NB = NR * NC` panels.
  Panel `p = ir*NC + ic` is in strip `ir` at chordwise position `ic`, counted from the leading
  edge. The wake of each blade is a helix of `M` straight steps per turn, `NTURN` turns long:
  `NW = Z * M * NTURN` wake slots in all. The validation figures above use `NR = 8`, `NC = 4`,
  `M = 24`, `NTURN = 2`.
- **Topology buffers.** Nine buffers describe the lattice. They depend only on `NR`, `NC`, `Z`,
  `M` and `NTURN`. No kernel makes them: the caller writes them once and reuses them for every
  design and operating point. Every dimension is inferred from their lengths, so pass no `dims`.
  For the validation lattice with `Z = 5` they hold about 8,900 numbers in all; the largest,
  `pairRW`, has 3840.

  | Input | Allocate | Contents |
  |---|---|---|
  | `panelMeta` | `i32`, `8*NB` | 8 words per panel, described below |
  | `tePanelIdx` | `i32`, `NR` | the trailing-edge panel of each strip, `ir*NC + NC-1` |
  | `bladeRot` | `f64`, `2*Z` | `cos(2 pi b/Z), sin(2 pi b/Z)` for each blade `b` |
  | `wakeRot` | `f64`, `7*NW` | 7 values per wake slot, described below |
  | `pairBB` | `i32`, `2*NB*NB` | panel pairs `(i, j)`, with pair `(i, j)` at position `i*NB + j` |
  | `pairBR` | `i32`, `2*NB*NR` | panel and strip pairs `(i, s)`, at position `i*NR + s` |
  | `edgeIdx` | `i32`, `6*NB` | panel and edge pairs `(i, e)` with `e = 0, 1, 2`, at position `3*i + e` |
  | `pairZB` | `i32`, `2*Z*NB` | every blade and panel pair `(b, j)`, blade by blade |
  | `pairRW` | `i32`, `2*NR*NW` | every strip and wake-slot pair `(s, w)`, strip by strip |

- **`panelMeta`.** Each panel is a 32-byte record of four `i32` and two `f64`. `write_buffer`
  writes one type per buffer, so allocate it as `i32` and write 8 words per panel:
  `ir, ic, upIdx, isTe, s0 low, s0 high, s1 low, s1 high`. `upIdx` is the next panel upstream in
  the same strip, `p - 1`, or `-1` when `ic = 0`. `isTe` is 1 when `ic = NC-1`, otherwise 0.
  `s0 = ic/NC` and `s1 = (ic+1)/NC` are the chord fractions of the panel's front and back edges.
  Each is an `f64` written as its two 32-bit halves, low half first. For these fractions the low
  half is 0 and the high half is:

  | Fraction | 0 | 0.125 | 0.25 | 0.375 | 0.5 |
  |---|---|---|---|---|---|
  | High half | 0 | 1069547520 | 1070596096 | 1071120384 | 1071644672 |

  | Fraction | 0.625 | 0.75 | 0.875 | 1 |
  |---|---|---|---|---|
  | High half | 1071906816 | 1072168960 | 1072431104 | 1072693248 |

  Thirds need both halves: 1/3 is low 1431655765, high 1070945621; 2/3 is low 1431655765, high
  1071994197. For any other value write the two halves of its IEEE-754 double.
- **`wakeRot`.** Slot `w = b*M*NTURN + k` is step `k` of the wake of blade `b`. Its 7 values are
  `cos(a), sin(a), k, cos(a + d), sin(a + d), k + 1, last`, with `d = 2 pi / M`,
  `a = 2 pi b / Z + k d`, and `last = 1` on the final step `k = M*NTURN - 1`, otherwise 0. Each step
  turns the wake by `d` about the shaft and carries it `params.dxStep` metres downstream.
- **`params`.** An object with nine numbers:
  - `diam`, `nRps`, `jAdv`: `D`, `n` and `J`.
  - `rho`: water density. It scales thrust and torque and cancels out of every output.
  - `nuCst`: kinematic viscosity in centistokes, for the drag model.
  - `dxStep`: how far the wake moves downstream per wake step, in metres. It sets the pitch of the
    wake helix, `M * dxStep` per turn, and is not solved for. Without a thrust estimate use
    `dxStep = max(1.1 J, 0.45) * D / M`. With an estimate `KT0` of the thrust coefficient (a
    target, or a first run) use
    `dxStep = max(J (1 + 0.175 (sqrt(1 + 8 KT0 / (pi J^2)) - 1)), 0.35) * D / M`.
  - `coreEps`: smoothing of the velocity close to a vortex line. Use 0.06.
  - `clMax`: the section lift coefficient above which `clPen` starts to grow.
  - `zBlades`: `Z` as a number. It must equal the number of blades in `bladeRot`.
- **Output.** One object, inline in the result (`outputs.out` from `run_kernel`):
  - `kt`: thrust coefficient `KT = T / (rho n^2 D^4)`, drag included.
  - `kq10`: ten times the torque coefficient `KQ = Q / (rho n^2 D^5)`, drag included.
  - `etaO`: open-water efficiency, `J / (2 pi) * KT / KQ`.
  - `ktInv`, `kq10Inv`: `kt` and `kq10` without section drag.
  - `clPen`: sum over strips of `max(0, cl - clMax)^2 * (strip width / R)`, where `cl` is the lift
    coefficient of the strip's section. It is 0 when no strip is above `clMax`.
  - `aeA0`: blade area ratio, `Z` times the area of one blade's camber surface over `pi R^2`.

  Thrust is `T = kt * rho * n^2 * D^4` in newtons and torque is `Q = (kq10 / 10) * rho * n^2 * D^5`
  in newton metres.
- **Gradients.** `run_grad` takes `cotangents: {"dOut": {...}}` with all seven output fields: the
  weight of each output in the quantity being differentiated. It returns the outputs under
  `primalOutputs.out_0` and one gradient per input under `gradOutputs.out_<input>`: buffer ids of
  `NS` `f64` for `out_rNodes` and the six schedules, and an inline object for `out_params`
  (`out_params.jAdv` is the derivative with `dxStep` held fixed). `out_panelMeta`, `out_bladeRot`
  and `out_wakeRot` are also returned; they are gradients with respect to the topology data and
  can be ignored. Pass ten buffers allocated once through `grad_out`, or every call allocates ten
  new ones: `f64` of length `NS` for `out_rNodes` and each schedule, `2*NB` for `out_panelMeta`,
  `2*Z` for `out_bladeRot`, `7*NW` for `out_wakeRot`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `prop_vlm_eval_f64` | forward, `@grad` | Builds the lattice of blade 0 from `rNodes` and the six schedules, solves for the circulation with all `Z` blades and their wakes present, and returns `{kt, kq10, etaO, ktInv, kq10Inv, clPen, aeA0}` at the operating point in `params`. Through `run_grad` it also returns the gradient with respect to every schedule value. |

## Pipeline

1. Choose `NR`, `NC`, `Z`, `M` and `NTURN` and write the nine topology buffers.
2. Write the design: `rNodes` and the six schedules. Schedules that are all zero (often `skewD` and
   `rakeD`) can share one newly allocated buffer.
3. Set `params` for the operating point, with `dxStep` from the rule above.
4. Forward: `run_kernel`. For an open-water curve put one call per `J` in a single `run_batch`,
   changing `jAdv` and `dxStep` together.
5. Gradient: `run_grad` with a full `dOut` and the ten `grad_out` buffers.
6. Optimize with the loop below.
7. Build the blade: pass the six schedule buffers to `prop_cad` unchanged, with
   `rKnots[i] = rNodes[i] / (diam / 2)` and `diamMm = 1000 * diam`.

**Optimization loop.** The design variables are the schedule buffers themselves; `step_optimizer`
updates them in place. The reference optimization varies `pitchD`, `camberC` and `chordD` and
holds `skewD`, `rakeD` and `thickD` fixed; `pitchD` alone is a reasonable first run. Do not free
`thickD`: the gradient of `etaO` with respect to it is negative at every node, so an optimizer
only thins the blade. Maximizing `etaO` alone unloads the blade, so the loss carries a thrust
target `ktTarget` and the lift cap:

`loss = -etaO + lam (kt - ktTarget) + 0.5 rhoP (kt - ktTarget)^2 + wCl clPen`

with `lam = 0` at the start, `rhoP = 200` and `wCl = 35`. Keep `params` fixed, with `dxStep` from
`ktTarget`. Each iteration is:

1. `run_grad(mode='fwd', bundle, kernel, inputs)`: a forward pass that keeps a tape. Read `kt`,
   `etaO` and `clPen` from `outputs.out_0` and keep `tapeId`.
2. `run_grad(mode='bwd', tape_id, cotangents, grad_out)` with
   `dOut = {kt: lam + rhoP (kt - ktTarget), etaO: -1, clPen: wCl, kq10: 0, ktInv: 0, kq10Inv: 0,
   aeA0: 0}`: the derivative of the loss with respect to each output. This fills the gradient
   buffers.
3. `destroy_tape(tape_id)`.
4. One `step_optimizer` per design buffer, each with its own `id`:
   `step_optimizer(id='pitch', param_buffer=<pitchD>, grad_buffer=<out_pitchD buffer>, lr=0.005,
   min=0.70, max=2.30)`; for `camberC` `lr=0.0003, min=0, max=0.045`; for `chordD` `lr=0.002,
   min=0.08, max=0.48`. The default method is Adam, whose first step moves every element by `lr`.
   `min_buffer` and `max_buffer` take one bound per element; the reference run caps the tip chord
   at 0.16 that way. These bounds lie inside the ranges `prop_cad` clamps to.
5. Every 10 iterations, `lam += rhoP (kt - ktTarget)`.

A healthy run, on VP1304 at `J = 1.2` with `ktTarget = 0.3102`, `clMax = 0.279` and `pitchD`,
`camberC` and `chordD` all varied: `etaO` starts at 0.6880 and reads 0.6899, 0.6904, 0.6905, 0.6907, 0.6912 after the first
five iterations, 0.6943 after 10, 0.6983 after 20, 0.7080 after 40 and 0.7223 after 100. `kt` moves
between 0.3060 and 0.3105 over the first 10 iterations and is within 0.0001 of the target from
iteration 20. `clPen` stays below 0.00002 and `faultBits` is 0 throughout. With `pitchD` alone,
`etaO` reaches 0.6931 in 40 iterations. If `kt` drifts steadily away from the target or `etaO`
falls for several iterations, lower `lr`.

Left to run, the schedules turn jagged near the tip. To keep them smooth, add the gradient of
`w * sum_i (v[i-1] - 2 v[i] + v[i+1])^2` to each gradient buffer (`read_buffer`, add,
`write_buffer`) before `step_optimizer`, with `w = 0.05` for `pitchD`, 10 for `camberC` and 0.45
for `chordD`. The same run then reaches `etaO = 0.7143` after 100 iterations. Without a tape,
`run_kernel` to get `kt` followed by one plain `run_grad` with the same `dOut` gives the same
gradients.

## Worked example

A three-bladed propeller with `D = 0.25` m at 15 rev/s, described by 3 radial nodes, with 2
chordwise panels and a one-turn wake of 6 steps. This lattice is far too coarse for real numbers,
but every buffer is small enough to read. The reasons behind the checks:

- **Forward, `J = 1.0`.** `kt = 0.2952` and `kq10 = 0.6643` are positive: the propeller thrusts
  ahead and absorbs torque, `T = 0.2952 * 1000 * 15^2 * 0.25^4 = 259` N and
  `Q = 0.06643 * 1000 * 15^2 * 0.25^5 = 14.6` N m. `etaO = 0.7072` equals
  `1 / (2 pi) * 0.29517 / 0.066432`, and it is below the ideal efficiency of an actuator disk at
  this loading, `2 / (1 + sqrt(1 + 8 KT / (pi J^2))) = 0.861`. Section drag takes thrust away and
  adds torque, so `ktInv > kt` and `kq10Inv < kq10`. No strip is above `clMax`, so `clPen = 0`.
- **Forward, `J = 1.2`.** Faster inflow lowers the angle of attack of every section: thrust and
  torque fall (`kt = 0.2188`, `kq10 = 0.5446`) and efficiency rises to 0.767, still below the
  ideal 0.919.
- **Gradient.** With `dOut.kt = 1` the gradient buffers hold the derivative of `KT`. More pitch
  gives more thrust, so `out_pitchD` is positive at every node: 0.0776, 0.1852, 0.1000. A central
  finite difference at node 1 agrees: `(0.297023 - 0.293319) / 0.02 = 0.18516`. `out_params.jAdv`
  is negative, as the two forward runs suggest.
- **One optimizer step** for `loss = -etaO + 35 clPen`. The loss gradient with respect to `pitchD`
  is positive at all three nodes (norm 0.1119), so Adam's first step lowers each pitch by
  `lr = 0.005`, and `etaO` rises by about `lr` times the sum of the three gradients, 0.0009. `kt`
  falls from 0.2952 to 0.2934: the reason a real loss needs the thrust term.
- **Hand-off to `prop_cad`.** The schedule buffers go in unchanged, with `rKnots = rNodes / 0.125`
  and `diamMm = 250`. The leading-edge points come back at radius `sqrt(y^2 + z^2) = 37.5` mm at
  the root and 125 mm at the tip: `rNodes` in mm. The root point is half of the 50 mm root chord
  ahead of mid-chord along the helix, `x = -25 sin(beta) = -20.715` with
  `beta = atan(1.395 * 250 / (2 pi * 37.5))`, which uses the pitch the optimizer wrote.

```json lamp-example
[
  {"note": "Design: 3 radial nodes at r/R = 0.3, 0.7, 1.0 of a D = 0.25 m propeller. rNodes is in metres.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"rNodes": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$rNodes", "values": [0.0375, 0.0875, 0.125]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"pitch": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pitch", "values": [1.4, 1.6, 1.4]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"camber": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$camber", "values": [0.015, 0.03, 0.02]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"chord": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$chord", "values": [0.2, 0.4, 0.15]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"thick": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$thick", "values": [0.05, 0.015, 0.007]}},
  {"note": "A new buffer is all zeros. This one serves as skewD and rakeD.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"zero": "id"}},

  {"note": "Topology for NR = 2, NC = 2, Z = 3, M = 6 wake steps per turn, NTURN = 1. panelMeta: one row per panel.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 32}, "save": {"meta": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$meta", "values": [
    0, 0, -1, 0, 0, 0, 0, 1071644672,
    0, 1, 0, 1, 0, 1071644672, 0, 1072693248,
    1, 0, -1, 0, 0, 0, 0, 1071644672,
    1, 1, 2, 1, 0, 1071644672, 0, 1072693248]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 2}, "save": {"teIdx": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$teIdx", "values": [1, 3]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"bladeRot": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$bladeRot", "values": [
    1.0, 0.0, -0.5, 0.8660254037844386, -0.5, -0.8660254037844386]}},
  {"note": "wakeRot: one row per wake slot, blade 0 steps 0-5, then blade 1, then blade 2.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 126}, "save": {"wakeRot": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$wakeRot", "values": [
    1.0, 0.0, 0, 0.5, 0.8660254037844386, 1, 0,
    0.5, 0.8660254037844386, 1, -0.5, 0.8660254037844386, 2, 0,
    -0.5, 0.8660254037844386, 2, -1.0, 0.0, 3, 0,
    -1.0, 0.0, 3, -0.5, -0.8660254037844386, 4, 0,
    -0.5, -0.8660254037844386, 4, 0.5, -0.8660254037844386, 5, 0,
    0.5, -0.8660254037844386, 5, 1.0, 0.0, 6, 1,
    -0.5, 0.8660254037844386, 0, -1.0, 0.0, 1, 0,
    -1.0, 0.0, 1, -0.5, -0.8660254037844386, 2, 0,
    -0.5, -0.8660254037844386, 2, 0.5, -0.8660254037844386, 3, 0,
    0.5, -0.8660254037844386, 3, 1.0, 0.0, 4, 0,
    1.0, 0.0, 4, 0.5, 0.8660254037844386, 5, 0,
    0.5, 0.8660254037844386, 5, -0.5, 0.8660254037844386, 6, 1,
    -0.5, -0.8660254037844386, 0, 0.5, -0.8660254037844386, 1, 0,
    0.5, -0.8660254037844386, 1, 1.0, 0.0, 2, 0,
    1.0, 0.0, 2, 0.5, 0.8660254037844386, 3, 0,
    0.5, 0.8660254037844386, 3, -0.5, 0.8660254037844386, 4, 0,
    -0.5, 0.8660254037844386, 4, -1.0, 0.0, 5, 0,
    -1.0, 0.0, 5, -0.5, -0.8660254037844386, 6, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 32}, "save": {"pairBB": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pairBB", "values": [
    0, 0, 0, 1, 0, 2, 0, 3,
    1, 0, 1, 1, 1, 2, 1, 3,
    2, 0, 2, 1, 2, 2, 2, 3,
    3, 0, 3, 1, 3, 2, 3, 3]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 16}, "save": {"pairBR": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pairBR", "values": [
    0, 0, 0, 1,
    1, 0, 1, 1,
    2, 0, 2, 1,
    3, 0, 3, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 24}, "save": {"edgeIdx": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$edgeIdx", "values": [
    0, 0, 0, 1, 0, 2,
    1, 0, 1, 1, 1, 2,
    2, 0, 2, 1, 2, 2,
    3, 0, 3, 1, 3, 2]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 24}, "save": {"pairZB": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pairZB", "values": [
    0, 0, 0, 1, 0, 2, 0, 3,
    1, 0, 1, 1, 1, 2, 1, 3,
    2, 0, 2, 1, 2, 2, 2, 3]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 72}, "save": {"pairRW": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pairRW", "values": [
    0, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 9, 0, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 15, 0, 16, 0, 17,
    1, 0, 1, 1, 1, 2, 1, 3, 1, 4, 1, 5, 1, 6, 1, 7, 1, 8, 1, 9, 1, 10, 1, 11, 1, 12, 1, 13, 1, 14, 1, 15, 1, 16, 1, 17]}},

  {"note": "Forward at J = 1.0, with dxStep = 1.1 * J * D / M.",
   "tool": "run_kernel",
   "arguments": {"bundle": "prop_vlm_grad", "kernel": "prop_vlm_eval_f64",
                 "inputs": {"rNodes": "$rNodes", "pitchD": "$pitch", "camberC": "$camber",
                            "chordD": "$chord", "skewD": "$zero", "rakeD": "$zero", "thickD": "$thick",
                            "panelMeta": "$meta", "tePanelIdx": "$teIdx", "bladeRot": "$bladeRot",
                            "wakeRot": "$wakeRot", "pairBB": "$pairBB", "pairBR": "$pairBR",
                            "edgeIdx": "$edgeIdx", "pairZB": "$pairZB", "pairRW": "$pairRW",
                            "params": {"diam": 0.25, "nRps": 15.0, "jAdv": 1.0, "rho": 1000.0,
                                       "nuCst": 1.0, "dxStep": 0.045833333333, "coreEps": 0.06,
                                       "clMax": 0.6, "zBlades": 3.0}}},
   "expect": {"faultBits": 0, "outputs.out.kt": {"approx": 0.2951735, "rel": 1e-5},
              "outputs.out.kq10": {"approx": 0.664319, "rel": 1e-5},
              "outputs.out.etaO": {"approx": 0.7071651, "rel": 1e-5},
              "outputs.out.ktInv": {"approx": 0.2999002, "rel": 1e-5},
              "outputs.out.kq10Inv": {"approx": 0.6322792, "rel": 1e-5},
              "outputs.out.clPen": {"approx": 0.0, "abs": 1e-9},
              "outputs.out.aeA0": {"approx": 0.3799988, "rel": 1e-5}}},
  {"note": "Forward at J = 1.2: thrust and torque fall, efficiency rises.",
   "tool": "run_kernel",
   "arguments": {"bundle": "prop_vlm_grad", "kernel": "prop_vlm_eval_f64",
                 "inputs": {"rNodes": "$rNodes", "pitchD": "$pitch", "camberC": "$camber",
                            "chordD": "$chord", "skewD": "$zero", "rakeD": "$zero", "thickD": "$thick",
                            "panelMeta": "$meta", "tePanelIdx": "$teIdx", "bladeRot": "$bladeRot",
                            "wakeRot": "$wakeRot", "pairBB": "$pairBB", "pairBR": "$pairBR",
                            "edgeIdx": "$edgeIdx", "pairZB": "$pairZB", "pairRW": "$pairRW",
                            "params": {"diam": 0.25, "nRps": 15.0, "jAdv": 1.2, "rho": 1000.0,
                                       "nuCst": 1.0, "dxStep": 0.055, "coreEps": 0.06,
                                       "clMax": 0.6, "zBlades": 3.0}}},
   "expect": {"faultBits": 0, "outputs.out.kt": {"approx": 0.2187709, "rel": 1e-5},
              "outputs.out.kq10": {"approx": 0.5446192, "rel": 1e-5},
              "outputs.out.etaO": {"approx": 0.7671813, "rel": 1e-5}}},

  {"note": "Ten gradient buffers, allocated once and reused by every run_grad call.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"gR": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"gPitch": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"gCamber": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"gChord": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"gSkew": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"gRake": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"gThick": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 8}, "save": {"gMeta": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"gBlade": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 126}, "save": {"gWake": "id"}},
  {"note": "Gradient of KT at J = 1.0: seed kt with 1 and every other output with 0.",
   "tool": "run_grad",
   "arguments": {"bundle": "prop_vlm_grad", "kernel": "prop_vlm_eval_f64",
                 "inputs": {"rNodes": "$rNodes", "pitchD": "$pitch", "camberC": "$camber",
                            "chordD": "$chord", "skewD": "$zero", "rakeD": "$zero", "thickD": "$thick",
                            "panelMeta": "$meta", "tePanelIdx": "$teIdx", "bladeRot": "$bladeRot",
                            "wakeRot": "$wakeRot", "pairBB": "$pairBB", "pairBR": "$pairBR",
                            "edgeIdx": "$edgeIdx", "pairZB": "$pairZB", "pairRW": "$pairRW",
                            "params": {"diam": 0.25, "nRps": 15.0, "jAdv": 1.0, "rho": 1000.0,
                                       "nuCst": 1.0, "dxStep": 0.045833333333, "coreEps": 0.06,
                                       "clMax": 0.6, "zBlades": 3.0}},
                 "cotangents": {"dOut": {"kt": 1.0, "kq10": 0.0, "etaO": 0.0, "ktInv": 0.0,
                                         "kq10Inv": 0.0, "clPen": 0.0, "aeA0": 0.0}},
                 "grad_out": {"out_rNodes": "$gR", "out_pitchD": "$gPitch", "out_camberC": "$gCamber",
                              "out_chordD": "$gChord", "out_skewD": "$gSkew", "out_rakeD": "$gRake",
                              "out_thickD": "$gThick", "out_panelMeta": "$gMeta",
                              "out_bladeRot": "$gBlade", "out_wakeRot": "$gWake"}},
   "expect": {"faultBits": 0, "primalOutputs.out_0.kt": {"approx": 0.2951735, "rel": 1e-5},
              "gradOutputs.out_params.jAdv": {"approx": -0.398857, "rel": 1e-4}}},
  {"note": "d(KT)/d(pitchD) is positive at every node.",
   "tool": "read_buffer", "arguments": {"id": "$gPitch"},
   "expect": {"values.0": {"approx": 0.0776002, "rel": 1e-5},
              "values.1": {"approx": 0.1851631, "rel": 1e-5},
              "values.2": {"approx": 0.1000149, "rel": 1e-5}}},
  {"note": "Finite-difference check at node 1: pitchD = 1.61, then 1.59, then back to 1.6.",
   "tool": "write_buffer", "arguments": {"id": "$pitch", "values": [1.61], "element_offset": 1}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "prop_vlm_grad", "kernel": "prop_vlm_eval_f64",
                 "inputs": {"rNodes": "$rNodes", "pitchD": "$pitch", "camberC": "$camber",
                            "chordD": "$chord", "skewD": "$zero", "rakeD": "$zero", "thickD": "$thick",
                            "panelMeta": "$meta", "tePanelIdx": "$teIdx", "bladeRot": "$bladeRot",
                            "wakeRot": "$wakeRot", "pairBB": "$pairBB", "pairBR": "$pairBR",
                            "edgeIdx": "$edgeIdx", "pairZB": "$pairZB", "pairRW": "$pairRW",
                            "params": {"diam": 0.25, "nRps": 15.0, "jAdv": 1.0, "rho": 1000.0,
                                       "nuCst": 1.0, "dxStep": 0.045833333333, "coreEps": 0.06,
                                       "clMax": 0.6, "zBlades": 3.0}}},
   "expect": {"outputs.out.kt": {"approx": 0.297022682, "rel": 1e-6}}},
  {"tool": "write_buffer", "arguments": {"id": "$pitch", "values": [1.59], "element_offset": 1}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "prop_vlm_grad", "kernel": "prop_vlm_eval_f64",
                 "inputs": {"rNodes": "$rNodes", "pitchD": "$pitch", "camberC": "$camber",
                            "chordD": "$chord", "skewD": "$zero", "rakeD": "$zero", "thickD": "$thick",
                            "panelMeta": "$meta", "tePanelIdx": "$teIdx", "bladeRot": "$bladeRot",
                            "wakeRot": "$wakeRot", "pairBB": "$pairBB", "pairBR": "$pairBR",
                            "edgeIdx": "$edgeIdx", "pairZB": "$pairZB", "pairRW": "$pairRW",
                            "params": {"diam": 0.25, "nRps": 15.0, "jAdv": 1.0, "rho": 1000.0,
                                       "nuCst": 1.0, "dxStep": 0.045833333333, "coreEps": 0.06,
                                       "clMax": 0.6, "zBlades": 3.0}}},
   "expect": {"outputs.out.kt": {"approx": 0.293319409, "rel": 1e-6}}},
  {"tool": "write_buffer", "arguments": {"id": "$pitch", "values": [1.6], "element_offset": 1}},

  {"note": "One optimizer iteration on pitchD for the loss -etaO + 35 * clPen. Start from a clean optimizer state.",
   "tool": "reset_optimizer", "arguments": {"id": "pitch"}},
  {"note": "Forward pass that records a tape. In this mode the outputs are under outputs.out_0.",
   "tool": "run_grad",
   "arguments": {"mode": "fwd", "bundle": "prop_vlm_grad", "kernel": "prop_vlm_eval_f64",
                 "inputs": {"rNodes": "$rNodes", "pitchD": "$pitch", "camberC": "$camber",
                            "chordD": "$chord", "skewD": "$zero", "rakeD": "$zero", "thickD": "$thick",
                            "panelMeta": "$meta", "tePanelIdx": "$teIdx", "bladeRot": "$bladeRot",
                            "wakeRot": "$wakeRot", "pairBB": "$pairBB", "pairBR": "$pairBR",
                            "edgeIdx": "$edgeIdx", "pairZB": "$pairZB", "pairRW": "$pairRW",
                            "params": {"diam": 0.25, "nRps": 15.0, "jAdv": 1.0, "rho": 1000.0,
                                       "nuCst": 1.0, "dxStep": 0.045833333333, "coreEps": 0.06,
                                       "clMax": 0.6, "zBlades": 3.0}}},
   "save": {"tape": "tapeId"},
   "expect": {"faultBits": 0, "outputs.out_0.etaO": {"approx": 0.7071651, "rel": 1e-5},
              "outputs.out_0.clPen": {"approx": 0.0, "abs": 1e-9}}},
  {"note": "Backward pass: the seed is the derivative of the loss with respect to each output.",
   "tool": "run_grad",
   "arguments": {"mode": "bwd", "tape_id": "$tape",
                 "cotangents": {"dOut": {"kt": 0.0, "kq10": 0.0, "etaO": -1.0, "ktInv": 0.0,
                                         "kq10Inv": 0.0, "clPen": 35.0, "aeA0": 0.0}},
                 "grad_out": {"out_rNodes": "$gR", "out_pitchD": "$gPitch", "out_camberC": "$gCamber",
                              "out_chordD": "$gChord", "out_skewD": "$gSkew", "out_rakeD": "$gRake",
                              "out_thickD": "$gThick", "out_panelMeta": "$gMeta",
                              "out_bladeRot": "$gBlade", "out_wakeRot": "$gWake"}},
   "expect": {"faultBits": 0}},
  {"tool": "destroy_tape", "arguments": {"tape_id": "$tape"}, "expect": {"destroyed": true}},
  {"note": "Adam step with bounds. The first step moves each element by lr against the sign of its gradient.",
   "tool": "step_optimizer",
   "arguments": {"id": "pitch", "param_buffer": "$pitch", "grad_buffer": "$gPitch", "lr": 0.005,
                 "min": 0.7, "max": 2.3},
   "expect": {"step": 1, "clampedCount": 0, "gradNorm": {"approx": 0.1118556, "rel": 1e-5}}},
  {"tool": "read_buffer", "arguments": {"id": "$pitch"},
   "expect": {"values.0": {"approx": 1.395, "abs": 1e-6}, "values.1": {"approx": 1.595, "abs": 1e-6},
              "values.2": {"approx": 1.395, "abs": 1e-6}}},
  {"note": "Efficiency is up by 0.0009. Thrust is down, which the thrust term of a real loss corrects.",
   "tool": "run_kernel",
   "arguments": {"bundle": "prop_vlm_grad", "kernel": "prop_vlm_eval_f64",
                 "inputs": {"rNodes": "$rNodes", "pitchD": "$pitch", "camberC": "$camber",
                            "chordD": "$chord", "skewD": "$zero", "rakeD": "$zero", "thickD": "$thick",
                            "panelMeta": "$meta", "tePanelIdx": "$teIdx", "bladeRot": "$bladeRot",
                            "wakeRot": "$wakeRot", "pairBB": "$pairBB", "pairBR": "$pairBR",
                            "edgeIdx": "$edgeIdx", "pairZB": "$pairZB", "pairRW": "$pairRW",
                            "params": {"diam": 0.25, "nRps": 15.0, "jAdv": 1.0, "rho": 1000.0,
                                       "nuCst": 1.0, "dxStep": 0.045833333333, "coreEps": 0.06,
                                       "clMax": 0.6, "zBlades": 3.0}}},
   "expect": {"faultBits": 0, "outputs.out.etaO": {"approx": 0.708067, "rel": 1e-5},
              "outputs.out.kt": {"approx": 0.2933565, "rel": 1e-5}}},

  {"note": "Hand-off to prop_cad: the same schedule buffers, radii as r/R = rNodes / 0.125, diameter in mm.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"rKnots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$rKnots", "values": [0.3, 0.7, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"sArr": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sArr", "values": [0.0, 0.5, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"tau": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$tau", "values": [0.0, 1.0, 0.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 9}, "save": {"uvIdx": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$uvIdx", "values": [0, 1, 2, 3, 4, 5, 6, 7, 8]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 54}, "save": {"surf": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "prop_cad", "kernel": "prop_cad_blade_surfaces_f64",
                 "inputs": {"rKnots": "$rKnots", "pitchD": "$pitch", "camberC": "$camber",
                            "chordD": "$chord", "skewD": "$zero", "rakeD": "$zero", "thickD": "$thick",
                            "rFracs": "$rKnots", "sArr": "$sArr", "tauArr": "$tau", "uvIdx": "$uvIdx",
                            "params": {"diamMm": 250.0, "teHalfMinMm": 0.25, "thetaB": 0.0}},
                 "out": {"out": "$surf"}},
   "expect": {"faultBits": 0}},
  {"note": "Leading-edge points in mm: root in values 0-2 (radius 37.5), tip in values 12-14 (radius 125).",
   "tool": "read_buffer", "arguments": {"id": "$surf", "count": 18},
   "expect": {"values.0": {"approx": -20.715343, "rel": 1e-6},
              "values.1": {"approx": 13.672873, "rel": 1e-6},
              "values.2": {"approx": 34.918513, "rel": 1e-6},
              "values.12": {"approx": -7.609341, "rel": 1e-6},
              "values.13": {"approx": 17.082896, "rel": 1e-6},
              "values.14": {"approx": 123.827197, "rel": 1e-6}}}
]
```

## Viewing results

- Convergence: open a plot once with
  `open_view_plot(id='conv', series=[{name: 'etaO', x: [0], y: [<etaO>]}], x_label='iteration', y_label='etaO')`,
  then call `append_plot_points(id='conv', series='etaO', x=[k], y=[<etaO>])` each iteration.
- Schedules: `open_view_plot(x_buffer=<rNodes>, y_buffer=<pitchD>, x_label='r (m)', y_label='P/D')`,
  and the same for `camberC` and `chordD`.
- Open-water curves: run a sweep of `J` with `run_batch` and plot `kt`, `kq10` and `etaO` against
  `J`.
- The blade: this bundle has no geometry output. Build the blade with `prop_cad` and show its
  triangles with `open_view_mesh`.

## Pitfalls

- **`rNodes` in metres.** Radii given as `r/R` set no fault and return nonsense (`kt = 158` for the
  example design).
- **`panelMeta` written as plain numbers.** Filling it as an `f64` buffer, or leaving it zero,
  sets `faultBits` to 16. It must be the 8 `i32` words per panel described above.
- **Incomplete `dOut`.** `run_grad` on this kernel has no default seed. Without `cotangents` it
  fails with `Expected object for 'PropVlmOut'`, and with a field missing it fails with
  `Expected numeric value, got nil`. Give all seven fields.
- **Result keys differ by tool.** `run_kernel` returns the outputs under `outputs.out`; `run_grad`
  returns them under `primalOutputs.out_0`, or `outputs.out_0` with `mode='fwd'`.
- **One optimizer `id` per buffer.** `step_optimizer` keeps its Adam state under `id` and discards
  it whenever the same `id` is used with a different parameter buffer. Stepping `pitchD`,
  `camberC` and `chordD` under one `id` restarts Adam at every call: `step` stays at 1. Call
  `reset_optimizer` before a new optimization.
- **Efficiency alone unloads the blade.** With no thrust term, 20 iterations took `kt` from 0.310
  to 0.243 on VP1304. Constrain `kt`.
- **Seed from the current outputs.** The `kt` weight in `dOut` depends on the current `kt`. Taking
  it from the previous iteration makes `kt` oscillate around the target. Use the forward pass of
  the same iteration, as in the loop above.
- **Wrong inputs that set no fault.** `dxStep = 0` (`kt` 0.127 instead of 0.295 in the example),
  `coreEps = 0` (`kt = -0.58`), `zBlades` different from the number of blades in `bladeRot`,
  `nuCst` given in m^2/s (`1e-6` instead of `1.0`), and a `pairZB` that leaves out pairs. All
  return plausible-looking numbers. Check every buffer length against the table.
- **Wake pitch matters.** `KT` changes by about 1.6 % for a 10 % change in `dxStep` (VP1304,
  `J = 1.0`). The two `dxStep` rules agree within 1.5 % in `KT` from `J = 0.8` to 1.4. Use one rule
  for every run you compare.
- **Coarse lattices shift the numbers.** The example's design gives `kt = 0.2952`, `etaO = 0.7072`
  on its 2-panel, 6-step lattice and `kt = 0.3018`, `etaO = 0.6960` with `NC = 4`, `M = 24`,
  `NTURN = 2`. Compare designs on one lattice only.
- **Past zero thrust `etaO` is meaningless.** At high `J` thrust goes to zero and then negative
  (between `J = 1.6` and 1.8 for the example design). Beyond that `kq10` turns negative too and
  `etaO` is a large negative number. Check `kt > 0` and `kq10 > 0` before using `etaO`.
- **Faults.** `faultBits` is 1 (division by zero) with `rNodes[0] = 0`, and 16 with a zero chord
  or a malformed `panelMeta`. The outputs are then not usable. Forward and backward passes of a
  valid design both return `faultBits` 0.
- **Missing inputs are not named.** A missing buffer fails with `Missing dimension 'NRW'` (or
  another dimension), a missing `params` field with `Expected numeric value, got nil`.
- **First call.** The first call into the bundle can take up to about 25 s while the kernel
  compiles. Later calls take milliseconds.
