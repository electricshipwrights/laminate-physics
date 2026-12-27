---
title: Differentiable 3D Hydrofoil Vortex Lattice
category: Adjoint Optimization (@grad)
summary: Steady vortex-lattice lift, induced drag and moments of a hydrofoil wing or a coupled foil, stabilizer and strut system given as spanwise stations, with exact gradients for twist, chord and camber optimization.
---

# Differentiable 3D Hydrofoil Vortex Lattice (`hullwave_vlm_grad`)

Computes the steady forces on thin lifting surfaces (one hydrofoil wing, or a main foil with
stabilizer and struts) described by a few spanwise stations, and the exact gradient of any weighted
sum of those forces with respect to every station value. Use it to optimize twist, chord, camber and
planform with `run_grad` and `step_optimizer`. The model is an inviscid vortex lattice with a rigid,
straight wake: it has no stall and no wave-making, ignores thickness when computing lift, and sees
the water surface only as a flat mirror plane, so it applies to steady flight at small incidence.
Both kernels are `f64` and return in a few milliseconds.

Use `hullwave_vlm` instead for anything time-dependent: a foil that moves with a hull, a wake shed
step by step, or two-way coupling with the `hullwave` free-surface solver. `hullwave_vlm` has no
gradients and takes ready-made panel structs; this bundle builds its panels from the stations you
give it. Optimize a shape here, then check it in `hullwave_vlm` if unsteady effects matter.

## Conventions

- **Axes and units.** `+x` forward (direction of travel), `+y` to port, `+z` up. SI units: metres,
  m/s, kg/m^3, radians. Forces come back in newtons, moments in N*m, areas in m^2.
- **Stations and panels.** A surface is a row of spanwise stations. Each station gives the position
  of the section's quarter-chord point, its chord, twist and camber; the surface is ruled linearly
  between neighbouring stations. `ns` strips between `ns + 1` stations are each cut into `nc` panels
  along the chord, so a surface has `nc * ns` panels. List wing stations in order of increasing `y`
  (starboard tip to port tip) and strut stations from bottom to top.
- **Station values.** `chord` (m). `twist` (rad): rotation of the section about its quarter-chord
  point; positive raises the leading edge and gives positive lift. `camber`: height of a parabolic
  camber line as a fraction of chord (0.02 is 2%); positive arches upward and adds lift. `thick`
  (multi-surface kernel only, m): physical maximum thickness, used only for viscous drag and
  cavitation.
- **Positions, single-wing kernel.** `yStat` (m) is the spanwise coordinate. `sweep` (m) is the `x`
  and `dihedral` (m) is the `z` of each quarter-chord point. Both are **offsets in metres, not
  angles**. A flat foil 0.4 m under the surface has `dihedral = -0.4` at every station.
- **Lattice size, single-wing kernel.** `ns` is the station count minus 1. `panelShape` is an `i32`
  buffer of length `nc * ns`; its contents are never read, it only carries the panel count `NB`.
- **Positions, multi-surface kernel.** `xC4`, `yC4`, `zC4` (m) are the quarter-chord points. `roll`
  (rad) turns the section's "up" direction about `+x`: that direction is `(0, -sin roll, cos roll)`.
  `roll = 0` is a horizontal foil. `roll = +pi/2` is a vertical strut: positive twist then turns
  its leading edge toward `-y` and gives a force toward `-y`. On a V-shaped foil `roll` is the local
  slope angle: positive where the surface rises toward port, negative where it rises toward
  starboard.
- **Tables, multi-surface kernel.** Stations of all surfaces are concatenated into the eight station
  buffers (length `NST`), panels into the ten panel buffers (`NB`). The kernel also needs an edge
  table (`NE`) and a strip table (`NSTR`). Build all of them with this rule, which is what the
  repository's `pack_multifoil_surfaces` does:

  ```
  st = p = strip = 0
  for each surface (id sid; nc chordwise panels; ns strips; ns + 1 stations):
      append its stations to xC4, yC4, zC4, chord, twist, camber, roll, thick
      for ic in 0 .. nc-1:                  # leading-edge row first
          for isp in 0 .. ns-1:             # same order as the stations
              i = p + ic*ns + isp           # this panel's index
              panelSt0[i]   = st + isp      # its first station; the other is panelSt0[i] + 1
              panelStrip[i] = strip + isp   # its spanwise strip
              panelSurf[i]  = sid           # 0 = main foil (the only surface counted in mRoot)
              panelUp[i]    = i - ns if ic > 0 else -1    # panel just upstream, -1 on the first row
              panelIsTe[i]  = 1 if ic == nc-1 else 0      # trailing-edge row sheds the wake
              panelS0[i], panelS1[i] = ic/nc, (ic+1)/nc   # chord fractions, 0 = leading edge
              panelE0[i] = len(edgePanel); edgePanel += [i]; edgeKind += [0]   # front segment
              panelE1[i] = len(edgePanel); edgePanel += [i]; edgeKind += [1]   # side at station +1
              if isp == 0: panelE3[i] = len(edgePanel); edgePanel += [i]; edgeKind += [2]
              else:        panelE3[i] = panelE1[i-1]      # side shared with the previous panel
      for isp in 0 .. ns-1:
          stripSt0 += [st + isp]; tePanelIdx += [p + (nc-1)*ns + isp]
      st += ns + 1; strip += ns; p += nc*ns
  ```

  `panelS0` and `panelS1` are `f64`; every other table is `i32`. `NE` is the sum over surfaces of
  `nc * (2*ns + 1)`. All four dims are inferred from the buffer lengths.
- **Flow.** The foil moves at `uInf` (m/s) through still water of density `rho`. In the single-wing
  kernel it moves along `+x`. In the multi-surface kernel its velocity direction is
  `(cos a cos b, sin b, -sin a cos b)` with `a = alphaInf`, `b = betaInf` (rad): positive
  `alphaInf` is bow-up incidence and adds lift, positive `betaInf` is drift toward port. The wake
  always trails straight aft along `-x`, so keep both angles small.
- **`coreEps`** (m) is the vortex core radius that keeps velocities finite on the vortex lines.
  Use `1e-3` for chords of 0.1 to 0.3 m. **`wakeLen`** (m) is the length of the trailing wake legs;
  use at least 25 spans (40 to 60 m for spans of 1.2 to 1.8 m).
- **Water surface.** `imageMode = 0`: unbounded fluid. `+1`: flat free surface in the high-speed
  limit (the potential is held at zero on the plane `z = zImg`), which lowers lift. `-1`: rigid
  wall or ground effect (no flow through that plane), which raises lift. Any positive value acts as
  `+1` and any negative value as `-1`. The foil must lie below `zImg`.
- **Extra inputs, multi-surface kernel.** `nuCst`: kinematic viscosity in centistokes (mm^2/s); the
  repository uses 1.004 for fresh water and 1.19 for sea water. `gAcc` (m/s^2). `sigmaSurf`:
  cavitation number at the surface, `(p_atm - p_vapour) / (0.5 * rho * uInf^2)` (0.596 for sea water
  at 18 m/s); depth is added inside the kernel, measured from `z = 0`. Set `sigmaSurf = 10` to
  switch the cavitation penalty off.
- **Outputs, single-wing kernel** (`out`, a struct):
  `lift` (N, along `+z`); `dragI` (N), induced drag, positive when it opposes the motion; `mRoot`
  (N*m), bending moment about the centreline `y = 0` from the lift on the port half only (`y > 0`);
  `pitchM` (N*m), moment about the `y` axis through `(xRef, 0, zRef)`, **positive bow-down** (lift
  ahead of the reference point gives a negative value); `sRef` (m^2), area of the lattice surface.
- **Outputs, multi-surface kernel** (`out`, a struct): `lift`, `dragI` and `sideF` are the inviscid
  force resolved perpendicular to the velocity (upward), against it, and sideways (positive to
  port). `dragV` (N) is a viscous profile-drag estimate (ITTC-57 friction with a thickness factor,
  plus a term that grows with the square of the distance between the section lift coefficient and
  its design value `4*pi*camber`); total drag is `dragI + dragV`. `pitchM` is as above and includes
  the moment of `dragV`. `dMyDAlpha` (N*m/rad) is the exact derivative of `pitchM` with respect to
  `alphaInf`; **positive means statically stable in pitch**. `mRoot` counts only panels with
  `panelSurf = 0`. `cavPen` (m^2) is the sum over strips of
  `max(0, -Cp_min - sigma_local)^2 * strip area`; 0 means no cavitation is predicted. `sRef` is the
  area of all surfaces.
- **Gradients.** `run_grad` needs `cotangents: {"dOut": {...}}` with **every** field of the output
  struct; each value is the weight `dJ/d(field)` of your objective `J`. `gradOutputs` then holds
  `out_<input>` for every float input: buffers with the length and order of the input buffer, and
  inline numbers for scalars (`out_uInf`, `out_alphaInf`, ...). The forward result of `run_grad` is
  under `primalOutputs.out_0` (`outputs.out_0` with `mode='fwd'`), not `outputs.out`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hw_vlm_grad_steady_forces_f64` | single wing, `@grad` | One wing from six station buffers (`yStat`, `chord`, `twist`, `camber`, `sweep`, `dihedral`). Returns `{lift, dragI, mRoot, pitchM, sRef}`. Gradients for all six buffers and for `uInf`, `rho`, `coreEps`, `wakeLen`, `zImg`, `xRef`, `zRef`. |
| `hw_vlm_grad_multifoil_f64` | multi-surface, `@grad` | Any number of coupled surfaces (foil, stabilizer, struts, canted foils) with their mutual downwash, at incidence `alphaInf` and leeway `betaInf`. Returns `{lift, dragI, dragV, sideF, pitchM, dMyDAlpha, mRoot, cavPen, sRef}`. Gradients for the eight station buffers, `panelS0`, `panelS1` and every float scalar. With one horizontal surface, zero `alphaInf`, `betaInf` and `thick`, its `lift`, `dragI`, `mRoot` and `sRef` equal the single-wing kernel's. |

## Pipeline

1. **Pick the kernel.** One wing, inviscid forces only: `hw_vlm_grad_steady_forces_f64`. Several
   surfaces, or viscous drag, cavitation, pitch stability, incidence or leeway:
   `hw_vlm_grad_multifoil_f64`.
2. **Allocate the inputs.** Station buffers are `f64`. Use `ns >= 8` (`ns >= 16` if you need the
   induced drag itself) and `nc >= 2`, or `nc >= 6` when camber is non-zero (see Pitfalls). Typical
   values in the repository: spans 1.2 to 1.8 m, chords 0.10 to 0.26 m, twist -1.5 to 7 degrees,
   camber 0 to 0.03, depth 0.3 to 0.5 m, 2.5 to 3 m/s for model foils and 10 to 18 m/s for craft.
3. **Check the forward result** with `run_kernel`: `faultBits` is 0, `sRef` equals the area you
   meant to describe, and `lift / (0.5 * rho * uInf^2 * sRef)` is a sensible lift coefficient.
4. **Write the objective `J` as a function of the outputs.** Its cotangent is `dJ/d(output)`.
   - Fixed weights, such as `J = dragI - 0.02 * lift`: one `run_grad` per iteration returns the
     outputs and the gradient.
   - Weights that depend on the current outputs, such as a lift constraint
     `J = dragI + w * ((lift - L0) / L0)^2` with `w` about `500 * dragI`: call
     `run_grad(mode='fwd')`, compute the cotangent from `outputs.out_0` (here
     `lift: 2 * w * (lift - L0) / L0^2`, `dragI: 1`, the rest 0), call
     `run_grad(mode='bwd', tape_id=..., cotangents=..., grad_out=...)`, then `destroy_tape`.
   Always pass pre-allocated `f64` buffers for every buffer gradient in `grad_out`.
5. **Step each design buffer in place** with `step_optimizer(id=<one id per buffer>,
   param_buffer=<input buffer>, grad_buffer=<its gradient>, lr=..., min=..., max=...)`.
   Adam (the default) moves each element by up to about `lr` per step, in the element's own units,
   whatever the size of the gradient. Values used in the repository's optimizations of foils with
   0.16 to 0.2 m chord:

   | Design buffer | `lr` | Bounds |
   |---|---|---|
   | `twist` | 0.002 to 0.004 rad | -0.07 to 0.17 rad (-4 to 10 degrees) |
   | `chord` | 0.003 to 0.004 m | 0.08 to 0.34 m, and at least `thick / 0.16` |
   | `camber` | 0.0015 to 0.0018 | -0.01 to 0.06 |

   In the multi-surface kernel all surfaces share each station buffer: give per-station bounds with
   `min_buffer` and `max_buffer`, and freeze a station by making its two bounds equal.
6. **Repeat steps 4 and 5** for 100 to 300 iterations; each costs a few milliseconds of GPU time.
   What to expect:
   - Fixed weights: `J` falls on each of the first several iterations, may rise slightly for a few
     as Adam's momentum overshoots, then settles. Continuing the worked example's iteration, `J`
     went -3.111, -3.143, -3.166, -3.179, -3.185 and settled at -3.188 by iteration 60, while
     `gradNorm` (in the `step_optimizer` result) fell from 6.6 to below 0.01 by iteration 120.
   - Constraint penalties: **`J` usually jumps on iteration 2**, because the first Adam step moves
     every station by `lr` in the drag-reducing direction and the lift leaves its target. The lift
     error then swings with shrinking amplitude. Measured on a 3 x 14 rectangular wing starting
     from a tip-loaded twist, with `lr = 0.002`: lift error -3.4%, +2.3%, -1.9% at iterations 2, 5
     and 10 and within 0.2% from iteration 40; `J` below its starting value from about iteration
     20; induced drag 28% lower after 300. With `lr = 0.01` the first swing was -17% and the run
     still converged. A lift error that grows from swing to swing means `lr` is too large.
7. **Confirm the result** by re-running the final design on a finer lattice, and in `hullwave_vlm`
   if it will fly in waves or with a moving hull.

## Worked example

A flat rectangular wing of span 1.6 m and chord 0.2 m (aspect ratio 8, area 0.32 m^2), 2 x 8 panels,
at 3 m/s in fresh water (dynamic pressure `q = 4500` Pa), unbounded fluid.

*Forward.* With zero twist and camber the wing is edge-on to the flow: lift and drag are exactly
zero and `sRef` is the planform area. With 0.05 rad twist at every station, Helmbold's lift slope
`2*pi*AR / (2 + sqrt(AR^2 + 4)) = 4.906` per radian predicts `4.906 * 0.05 * 4500 * 0.32 = 353.2` N;
the lattice gives 351.4 N. (Helmbold's formula is itself an estimate: a 10 x 60 lattice gives
334.0 N.) Induced drag cannot be lower than the elliptic-loading value
`lift^2 / (pi * q * span^2) = 3.41` N; the lattice gives 3.11 N, which is the coarse-lattice bias
described under Pitfalls. `mRoot` must lie between its values for elliptic (59.7) and uniform (70.3)
loading. `pitchM` about a point 0.1 m aft of the quarter-chord line (`xRef = -0.1`) is close to
`-0.1 * lift = -35.1` N*m: lift ahead of the reference pitches the bow up, which is negative.

*Gradient of lift.* Lift is exactly proportional to `rho * uInf^2`, so `out_rho` must equal
`lift / rho = 0.35143` and `out_uInf` must equal `2 * lift / uInf = 234.289`. The twist gradient
must be equal on port and starboard and positive everywhere. Raising the centre station's twist by
0.001 rad changes lift from 351.43279 to 352.39804 N, a finite-difference slope of 965.26 N/rad
against 965.27 from `run_grad`.

*One optimizer iteration* on `J = dragI - 0.0177 * lift`. The weight is the wing's present
`2 * dragI / lift`, for which scaling every twist together leaves `J` unchanged to first order, so
the gradient that remains only redistributes load along the span. `mode='fwd'` returns the outputs
(`J = 3.1093 - 0.0177 * 351.43 = -3.1111`) and a tape; `mode='bwd'` returns the gradient: positive
at the two outer stations on each side and negative at the five inner ones, that is, less twist at
the tips and more at the root, which moves a rectangular wing's loading toward elliptic. Adam's
first step moves each element by `lr` against the sign of its gradient, so twist becomes 0.048 at
the four outer stations and 0.052 at the five inner ones. `J` must fall by a little less than
`lr * sum(|gradient|) = 0.002 * 18.35 = 0.037`: the re-run gives lift 356.19 N and `dragI` 3.1614 N,
so `J = -3.1431`, a drop of 0.032.

*Multi-surface kernel.* The same wing as a single surface (`sweep` becomes `xC4`, `dihedral` becomes
`zC4`, zero `roll` and `thick`) must reproduce the lift, `dragI` and `mRoot` of the previous step.
`dragV` must exceed flat-plate friction on both faces, `2 * C_f * q * S = 15.1` N with the ITTC-57
`C_f = 0.00526` at Reynolds number 5.98e5. `sigmaSurf = 10` rules cavitation out, so `cavPen = 0`.
`dMyDAlpha` is close to `-0.1 m * lift slope (351.43 / 0.05 N/rad) = -703` N*m/rad: negative
(unstable), because the lone wing sits ahead of the reference point.

```json lamp-example
[
  {"note": "Station buffers: 9 stations from starboard tip to port tip. alloc_buffer zero-fills, so twist, camber, sweep and dihedral start at 0.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"y": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$y", "values": [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"chord": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$chord", "values": [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"twist": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"camber": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"sweep": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"dihedral": "id"}},
  {"note": "panelShape: nc * ns = 2 * 8 = 16 elements, contents ignored.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 16}, "save": {"shape": "id"}},

  {"note": "Flat plate edge-on: zero lift and drag; sRef is the planform area.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_vlm_grad", "kernel": "hw_vlm_grad_steady_forces_f64",
                 "inputs": {"yStat": "$y", "chord": "$chord", "twist": "$twist", "camber": "$camber", "sweep": "$sweep",
                            "dihedral": "$dihedral", "panelShape": "$shape", "nc": 2, "ns": 8, "uInf": 3.0, "rho": 1000.0,
                            "coreEps": 0.001, "wakeLen": 40.0, "imageMode": 0, "zImg": 0.0, "xRef": -0.1, "zRef": 0.0}},
   "expect": {"faultBits": 0,
              "outputs.out.lift": {"approx": 0.0, "abs": 1e-9},
              "outputs.out.dragI": {"approx": 0.0, "abs": 1e-9},
              "outputs.out.sRef": {"approx": 0.32, "rel": 1e-9}}},

  {"tool": "write_buffer", "arguments": {"id": "$twist", "values": [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]}},
  {"note": "0.05 rad incidence: lift near Helmbold (353.2 N), dragI near the elliptic minimum (3.41 N), pitchM near -0.1 * lift.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_vlm_grad", "kernel": "hw_vlm_grad_steady_forces_f64",
                 "inputs": {"yStat": "$y", "chord": "$chord", "twist": "$twist", "camber": "$camber", "sweep": "$sweep",
                            "dihedral": "$dihedral", "panelShape": "$shape", "nc": 2, "ns": 8, "uInf": 3.0, "rho": 1000.0,
                            "coreEps": 0.001, "wakeLen": 40.0, "imageMode": 0, "zImg": 0.0, "xRef": -0.1, "zRef": 0.0}},
   "expect": {"faultBits": 0,
              "outputs.out.lift": {"approx": 353.2, "rel": 0.02},
              "outputs.out.dragI": {"approx": 3.41, "rel": 0.12},
              "outputs.out.mRoot": {"min": 59.7, "max": 70.3},
              "outputs.out.pitchM": {"approx": -35.14, "rel": 0.02}}},

  {"note": "One f64 buffer per buffer gradient, reused on every run_grad call.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"gY": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"gChord": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"gTwist": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"gCamber": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"gSweep": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"gDihedral": "id"}},

  {"note": "Gradient of lift (default mode 'vjp': forward and backward in one call). d(lift)/d(rho) = lift / rho, d(lift)/d(uInf) = 2 * lift / uInf.",
   "tool": "run_grad",
   "arguments": {"bundle": "hullwave_vlm_grad", "kernel": "hw_vlm_grad_steady_forces_f64",
                 "inputs": {"yStat": "$y", "chord": "$chord", "twist": "$twist", "camber": "$camber", "sweep": "$sweep",
                            "dihedral": "$dihedral", "panelShape": "$shape", "nc": 2, "ns": 8, "uInf": 3.0, "rho": 1000.0,
                            "coreEps": 0.001, "wakeLen": 40.0, "imageMode": 0, "zImg": 0.0, "xRef": -0.1, "zRef": 0.0},
                 "cotangents": {"dOut": {"lift": 1.0, "dragI": 0.0, "mRoot": 0.0, "pitchM": 0.0, "sRef": 0.0}},
                 "grad_out": {"out_yStat": "$gY", "out_chord": "$gChord", "out_twist": "$gTwist", "out_camber": "$gCamber",
                              "out_sweep": "$gSweep", "out_dihedral": "$gDihedral"}},
   "expect": {"faultBits": 0,
              "primalOutputs.out_0.lift": {"approx": 351.43278534, "rel": 1e-8},
              "gradOutputs.out_rho": {"approx": 0.35143279, "rel": 1e-7},
              "gradOutputs.out_uInf": {"approx": 234.28852, "rel": 1e-7}}},
  {"note": "d(lift)/d(twist) per station (N/rad): symmetric port/starboard, positive everywhere.",
   "tool": "read_buffer", "arguments": {"id": "$gTwist"},
   "expect": {"values.0": {"approx": 359.30948, "rel": 1e-6},
              "values.8": {"approx": 359.30948, "rel": 1e-6},
              "values.1": {"approx": 801.93142, "rel": 1e-6},
              "values.7": {"approx": 801.93142, "rel": 1e-6},
              "values.4": {"approx": 965.27376, "rel": 1e-6}}},

  {"note": "Finite-difference check: centre station twist + 0.001 rad. (352.39804 - 351.43279) / 0.001 = 965.26.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"twistFd": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$twistFd", "values": [0.05, 0.05, 0.05, 0.05, 0.051, 0.05, 0.05, 0.05, 0.05]}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_vlm_grad", "kernel": "hw_vlm_grad_steady_forces_f64",
                 "inputs": {"yStat": "$y", "chord": "$chord", "twist": "$twistFd", "camber": "$camber", "sweep": "$sweep",
                            "dihedral": "$dihedral", "panelShape": "$shape", "nc": 2, "ns": 8, "uInf": 3.0, "rho": 1000.0,
                            "coreEps": 0.001, "wakeLen": 40.0, "imageMode": 0, "zImg": 0.0, "xRef": -0.1, "zRef": 0.0}},
   "expect": {"outputs.out.lift": {"approx": 352.39804407, "rel": 1e-8}}},

  {"note": "Optimizer iteration, part 1: forward pass with a tape. J = dragI - 0.0177 * lift = -3.1111.",
   "tool": "run_grad",
   "arguments": {"mode": "fwd", "bundle": "hullwave_vlm_grad", "kernel": "hw_vlm_grad_steady_forces_f64",
                 "inputs": {"yStat": "$y", "chord": "$chord", "twist": "$twist", "camber": "$camber", "sweep": "$sweep",
                            "dihedral": "$dihedral", "panelShape": "$shape", "nc": 2, "ns": 8, "uInf": 3.0, "rho": 1000.0,
                            "coreEps": 0.001, "wakeLen": 40.0, "imageMode": 0, "zImg": 0.0, "xRef": -0.1, "zRef": 0.0}},
   "save": {"tape": "tapeId"},
   "expect": {"outputs.out_0.lift": {"approx": 351.43278534, "rel": 1e-8},
              "outputs.out_0.dragI": {"approx": 3.1092972, "rel": 1e-6}}},
  {"note": "Part 2: backward pass with the cotangent dJ/d(outputs).",
   "tool": "run_grad",
   "arguments": {"mode": "bwd", "tape_id": "$tape",
                 "cotangents": {"dOut": {"lift": -0.0177, "dragI": 1.0, "mRoot": 0.0, "pitchM": 0.0, "sRef": 0.0}},
                 "grad_out": {"out_yStat": "$gY", "out_chord": "$gChord", "out_twist": "$gTwist", "out_camber": "$gCamber",
                              "out_sweep": "$gSweep", "out_dihedral": "$gDihedral"}}},
  {"tool": "destroy_tape", "arguments": {"tape_id": "$tape"}, "expect": {"destroyed": true}},
  {"note": "dJ/d(twist): positive at the two outer stations on each side (wash out), negative inboard (wash in).",
   "tool": "read_buffer", "arguments": {"id": "$gTwist"},
   "expect": {"values.0": {"approx": 2.1248, "rel": 1e-3},
              "values.1": {"approx": 2.4649, "rel": 1e-3},
              "values.2": {"approx": -0.5847, "rel": 1e-3},
              "values.4": {"approx": -3.0678, "rel": 1e-3},
              "values.8": {"approx": 2.1248, "rel": 1e-3}}},
  {"note": "Part 3: Adam step on the twist buffer, in place. The first step moves each element by lr against its gradient's sign.",
   "tool": "step_optimizer",
   "arguments": {"id": "twist", "param_buffer": "$twist", "grad_buffer": "$gTwist", "lr": 0.002, "min": -0.07, "max": 0.17},
   "expect": {"step": 1, "clampedCount": 0,
              "paramMin": {"approx": 0.048, "abs": 1e-6},
              "paramMax": {"approx": 0.052, "abs": 1e-6}}},
  {"tool": "read_buffer", "arguments": {"id": "$twist"},
   "expect": {"values.0": {"approx": 0.048, "abs": 1e-6},
              "values.1": {"approx": 0.048, "abs": 1e-6},
              "values.2": {"approx": 0.052, "abs": 1e-6},
              "values.4": {"approx": 0.052, "abs": 1e-6}}},
  {"note": "J after the step: 3.1614 - 0.0177 * 356.19 = -3.1431, down from -3.1111.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_vlm_grad", "kernel": "hw_vlm_grad_steady_forces_f64",
                 "inputs": {"yStat": "$y", "chord": "$chord", "twist": "$twist", "camber": "$camber", "sweep": "$sweep",
                            "dihedral": "$dihedral", "panelShape": "$shape", "nc": 2, "ns": 8, "uInf": 3.0, "rho": 1000.0,
                            "coreEps": 0.001, "wakeLen": 40.0, "imageMode": 0, "zImg": 0.0, "xRef": -0.1, "zRef": 0.0}},
   "expect": {"outputs.out.lift": {"approx": 356.18851, "rel": 1e-7},
              "outputs.out.dragI": {"approx": 3.161439, "rel": 1e-6},
              "outputs.out.mRoot": {"approx": 66.418202, "rel": 1e-7}}},

  {"note": "Multi-surface tables for the same 2 x 8 wing as one surface (NST = 9, NB = 16, NE = 34, NSTR = 8). roll and thick share one zero buffer.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"zero9": "id"}},
  {"note": "panelSt0 and panelStrip are identical for a single surface, so one buffer serves both.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 16}, "save": {"pSt0": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pSt0", "values": [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 16}, "save": {"pUp": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pUp", "values": [-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 6, 7]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 16}, "save": {"pIsTe": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pIsTe", "values": [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 16}, "save": {"pE0": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pE0", "values": [0, 3, 5, 7, 9, 11, 13, 15, 17, 20, 22, 24, 26, 28, 30, 32]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 16}, "save": {"pE1": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pE1", "values": [1, 4, 6, 8, 10, 12, 14, 16, 18, 21, 23, 25, 27, 29, 31, 33]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 16}, "save": {"pE3": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pE3", "values": [2, 1, 4, 6, 8, 10, 12, 14, 19, 18, 21, 23, 25, 27, 29, 31]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"pS0": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pS0", "values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"pS1": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pS1", "values": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 34}, "save": {"ePanel": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$ePanel", "values": [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 34}, "save": {"eKind": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$eKind", "values": [0, 1, 2, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 8}, "save": {"teIdx": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$teIdx", "values": [8, 9, 10, 11, 12, 13, 14, 15]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 8}, "save": {"sSt0": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sSt0", "values": [0, 1, 2, 3, 4, 5, 6, 7]}},

  {"note": "Same wing through the multi-surface kernel: lift, dragI and mRoot match the previous run_kernel; panelSurf reuses the all-zero panelShape buffer.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_vlm_grad", "kernel": "hw_vlm_grad_multifoil_f64",
                 "inputs": {"xC4": "$sweep", "yC4": "$y", "zC4": "$dihedral", "chord": "$chord", "twist": "$twist", "camber": "$camber",
                            "roll": "$zero9", "thick": "$zero9",
                            "panelSt0": "$pSt0", "panelStrip": "$pSt0", "panelSurf": "$shape", "panelUp": "$pUp", "panelIsTe": "$pIsTe",
                            "panelE0": "$pE0", "panelE1": "$pE1", "panelE3": "$pE3", "panelS0": "$pS0", "panelS1": "$pS1",
                            "edgePanel": "$ePanel", "edgeKind": "$eKind", "tePanelIdx": "$teIdx", "stripSt0": "$sSt0",
                            "uInf": 3.0, "alphaInf": 0.0, "betaInf": 0.0, "rho": 1000.0, "nuCst": 1.004, "gAcc": 9.80665,
                            "sigmaSurf": 10.0, "coreEps": 0.001, "wakeLen": 40.0, "imageMode": 0, "zImg": 0.0, "xRef": -0.1, "zRef": 0.0}},
   "expect": {"faultBits": 0,
              "outputs.out.lift": {"approx": 356.18851, "rel": 1e-7},
              "outputs.out.dragI": {"approx": 3.161439, "rel": 1e-6},
              "outputs.out.mRoot": {"approx": 66.418202, "rel": 1e-7},
              "outputs.out.sRef": {"approx": 0.32, "rel": 1e-6},
              "outputs.out.sideF": {"approx": 0.0, "abs": 1e-9},
              "outputs.out.dragV": {"min": 15.1, "max": 18.2},
              "outputs.out.cavPen": 0,
              "outputs.out.dMyDAlpha": {"approx": -703.0, "rel": 0.03}}}
]
```

## Viewing results

- This bundle produces numbers, not fields or meshes. Plot a spanwise distribution straight from
  the design buffers:
  `open_view_plot(id='twist', x_buffer=<yStat id>, y_buffer=<twist id>, x_label='y (m)', y_label='twist (rad)')`.
  Call it again with the same `id` after optimizer steps to refresh it.
- Convergence history:
  `open_view_plot(id='conv', series=[{name: 'J', x: [0], y: [J0]}], x_label='iteration')`, then
  `append_plot_points(id='conv', series='J', x=[it], y=[J])` every iteration (it needs both `x`
  and `y`). Add lift error and `dragI` as further series.
- Lift-drag polar: put several `hw_vlm_grad_multifoil_f64` calls that differ only in `alphaInf`
  into one `run_batch`, then plot `lift` against `dragI + dragV` with `open_view_plot`.
- There is no kernel here that turns stations into a mesh. Outside Lam Studio, the repository
  script `scripts/export_hydrofoil_cad_and_verify.py` writes STEP and STL solids from the
  multi-surface station tables.

## Pitfalls

- **`sweep` and `dihedral` are metres.** A value of 0.1 means 0.1 m, not 0.1 rad.
- **`nc`, `ns` and the buffers must agree** (`ns` = stations - 1, `nc * ns` = `panelShape` length).
  A mismatch either sets `faultBits` (8 for `nc=1, ns=8` with 16 panels) or returns plausible wrong
  numbers with `faultBits = 0` (`nc=4, ns=4` on the 9-station example gives `sRef = 0.16`, lift
  149 N). Compare `sRef` with the area you intended after every change of lattice.
- **Wrong multi-surface tables are mostly silent.** An index past the end of a buffer sets
  `faultBits = 8` but still returns numbers; a wrong index that is in range changes the result with
  no fault. Test your table builder the way the example does: one horizontal surface must reproduce
  the single-wing kernel.
- **`faultBits = 16` with all-zero forces** means the lattice is singular: two stations at the same
  position, or zero chord everywhere.
- **Camber needs chordwise panels.** Thin-aerofoil theory says camber `m` adds as much lift as
  `2 * m` radians of twist. Measured fraction of that on an aspect-ratio-8 wing: 0% at `nc = 1`, 52%
  at 2, 69% at 3, 77% at 4, 86% at 6, 90% at 8, 94% at 12. The multi-surface kernel's `dragV` and
  `cavPen` assume the full design lift `4*pi*camber`, so use `nc >= 6` whenever camber is non-zero.
- **Induced drag is too low on coarse spanwise lattices.** For the example wing the span efficiency
  `lift^2 / (pi * q * span^2 * dragI)` is 1.23 at `ns = 4`, 1.10 at 8, 1.03 at 16, 1.00 at 32 and
  0.99 at 60; a planar wing cannot exceed 1. Lift is 5% high at `ns = 8` and 2% high at 16 relative
  to `ns = 60`. Compare candidate designs on the same lattice and quote absolute drag only from a
  fine one.
- **`coreEps` must be positive and small.** `coreEps = 0` returned lift of -21156 N instead of
  351 N with `faultBits = 0`. Between `1e-6` and `1e-3` the example's lift changes by 0.02%; at
  `1e-2` (a tenth of the panel chord) it is 2% high, at `0.05` 38% high. It is a length: rescale it
  with the geometry.
- **`wakeLen` must be positive and long.** 5 spans gives a 0.05% lift error, 1.25 spans 0.7%;
  `wakeLen = 0` halves the lift and a negative value gives negative drag, all with `faultBits = 0`.
- **The foil must be below the image plane.** A foil lying in the plane `z = zImg` returned lift of
  -1.5e9 N with `imageMode = -1` and no fault. `imageMode = +1` is not a wave model: there is no
  wave drag and no ventilation. Cavitation depth is measured from `z = 0` whatever `zImg` is.
- **No stall.** Lift keeps growing with incidence (twist of `pi/2` still returns numbers). Bound
  `twist` in `step_optimizer`; the repository's runs keep it between -5 and 10 degrees.
- **`mRoot` sees only the port half** (`y > 0`), so any objective that includes it has a one-sided
  gradient and the optimizer makes a symmetric foil lopsided. To keep it symmetric, `read_buffer`
  each gradient, average it with its mirror image, `write_buffer` it back, then call
  `step_optimizer`. Do the same to add terms the kernel does not compute, such as a smoothness
  penalty: without one, chord and camber optimized over many iterations come out jagged.
- **One optimizer `id` per design buffer.** Reusing an `id` with a different `param_buffer` resets
  Adam's moments on every call (the result's `step` stays at 1), which turns Adam into fixed-size
  sign steps. Call `reset_optimizer(id=...)` before starting a new run on the same buffer.
- **`run_grad` allocates a new buffer for every buffer gradient you do not pass in `grad_out`**: 6
  per call for the single-wing kernel, 10 for the multi-surface kernel. Pass them all, as the
  example does. With `mode='fwd'`, call `destroy_tape` after the backward pass; the tape is not
  freed automatically and can be reused for several cotangents until then.
- **Every cotangent field is required.** A missing field fails with `Expected numeric value, got
  nil`; a positional array fails with `Expected object`. There is no default cotangent, because the
  output is a struct.
- **`clampedCount` counts frozen stations too.** Stations frozen with equal `min_buffer` and
  `max_buffer` values are reported as clamped on every step; that is not a sign of trouble.
- **The first call into the bundle compiles its Metal shaders** and took 30 to 100 s here. Later
  calls, including `run_grad`, take milliseconds.
