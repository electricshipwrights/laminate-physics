---
title: Vortex-Lattice Lifting Foils for Hull Wave
category: Hydrodynamics & Potential Flow
summary: Vortex-lattice lift, induced drag, added mass and wake shedding for thin lifting foils, run on their own or coupled to the hullwave free-surface potential solver.
---

# Vortex-Lattice Lifting Foils for Hull Wave (`hullwave_vlm`)

Models a thin lifting foil (hydrofoil, rudder, stabilizer) as a lattice of vortex rings. One dense
solve gives the circulation of every ring so that no flow crosses the foil; from the circulation the
bundle computes lift and induced drag, the foil's 6 by 6 added-mass matrix, and the velocity and
potential the foil induces anywhere in the fluid. A fixed-size wake buffer carries the shed
vorticity. The flow is inviscid: there is no stall and no profile drag.

The kernels need no grid and no hull, so a foil can be analysed alone. Three kernels
(`hw_vlm_eval_fs_*`, `hw_vlm_cutcell_rhs_*`, `hw_vlm_interp_grid_vel_*`) couple the foil to the
`hullwave` sigma-grid potential solver, where the total potential is split as
`phi = phi_r + phi_v`: `phi_v` is the foil's vortex potential from this bundle and `phi_r` is the
regular remainder solved on the grid. For gradients of steady foil forces use `hullwave_vlm_grad`.

## Conventions

- **Units and axes.** SI: metres, seconds, `rho` in kg/m^3, forces in N, moments in N·m. `z` is up.
  Angles are radians. Circulation `gamma` is in m^2/s.
- **Precision.** Every kernel has an `_f32` and an `_f64` twin with the same inputs. The Metal GPU
  time stepper uses `_f32`; standalone foil analysis and the analytic validation tests use `_f64`.
  The `_f32` twins of `solve_gamma`, `modal_added_mass` and `forces` do their arithmetic in double
  precision internally. The buffer layouts below are for `_f64`; for `_f32` use `f32` buffers with
  the slot counts given.
- **Lattice.** Panels are indexed `ic * ns + ispan` for chordwise row `ic` (0 at the leading edge)
  and spanwise column `ispan`. Each panel carries one vortex ring with corners `p0, p1, p2, p3`
  ordered counter-clockwise seen from the side the normal `n` points to, so
  `(p1 - p0) x (p2 - p0)` is parallel to `n`. `p0 -> p1` is the ring's leading edge and lies on the
  panel's quarter-chord line; `p2`, `p3` lie a quarter panel chord behind the panel's trailing
  edge. The collocation point `xc` (where the no-flow condition is imposed) is at three-quarter
  panel chord, mid-span. `area` is the geometric panel area in m^2.
- **Body panels (`panels`, `HwVlmPanel`).** 22 `f64` slots per panel: `p0` (3), `p1` (3), `p2` (3),
  `p3` (3), `xc` (3), `n` (3), `area`, `coreEps`, then two slots that hold four 32-bit integers:
  slot 20 = (`foilId`, `upIdx`), slot 21 = (`isTe`, `spanIdx`). For `_f32`: 24 `f32` slots, the
  last four being the integers. `upIdx` is the index of the panel directly upstream in the same
  column, negative on the leading-edge row. `isTe` is 1 on the trailing-edge row. `coreEps` is a
  dimensionless vortex-core factor: each ring edge is smoothed over a radius of `coreEps` times the
  edge length. `1e-4` is the usual value.
- **Integer slots in a float buffer.** `write_buffer` writes whole `f64` values, so each integer
  pair is written as the `f64` with that bit pattern (first integer in the low 32 bits). The values
  needed are: `(0, negative)` = `-1.0`; `(0, k)` for `k >= 0` = `k * 2.1219957909652723e-314`;
  `(1, k)` = that plus `5e-324`. For `_f32` buffers an integer `k >= 0` is `k * 1.401298464324817e-45`
  and a negative `upIdx` is `-1.0`. For a large lattice, build the array outside Lam Studio and load
  it with `load_file`. Only `upIdx` is read by the kernels in this bundle (in `hw_vlm_forces_*`).
- **World panels (`wPanels`, `HwVlmWorldPanel`).** Output of `hw_vlm_transform_*`: 22 `f64` slots
  (23 `f32`), the same 20 floats followed by `upIdx`, `isTe`, `spanIdx`. Pre-allocate the output as
  a flat `f64` buffer of length `22 * NB` so it can be read back and reused.
- **Pose.** `hw_vlm_transform_*` maps a body point `p` to `xG + R (p - pivot)`. `quat` is a unit
  quaternion `(w, x, y, z)` written `{"wx": {"re": w, "im": x}, "yz": {"re": y, "im": z}}`.
  `(cos(a/2), 0, sin(a/2), 0)` rotates by `a` about `+y`, taking `(1, 0, 0)` to
  `(cos a, 0, -sin a)`: the `+x` end goes down.
- **Flow and motion.** The solve imposes `(v_foil - uExt) . n = (induced velocity) . n` at each
  `xc`, with `v_foil = uBody + omega x (xc - xG)`. `uExt` (3 `f64` per panel) is the fluid velocity
  at `xc` from everything except the foil itself. A fixed foil in a stream `U` along `+x` has
  `uExt = (U, 0, 0)`, `uBody = 0`; a foil moving at `U` along `+x` through still water has
  `uExt = 0`, `uBody = (U, 0, 0)`. Only the difference matters.
- **Sign of `gamma`.** With `n` up and the relative flow running from `p0 -> p1` toward `p3`,
  upward lift gives negative `gamma`. Lift per unit span is `rho * U * (-gamma)` of the
  trailing-edge panel. The potential jumps by `-gamma` going through a ring from the `-n` to the
  `+n` side.
- **Wake (`wake`, `HwVlmRing`).** 14 `f64` per ring: `p0`, `p1`, `p2`, `p3`, `gamma`, `coreEps`.
  The buffer holds `nWakeRows * nSpan` rings, ring index `row * nSpan + col`. A ring with
  `gamma == 0` is inactive and is skipped. `teIdxMap` (`i32`, one per spanwise column) gives the
  trailing-edge panel that sheds into each column.
- **Images.** `imageMode = 0`: unbounded fluid. `+1`: the plane `z = zImg` is a free surface in the
  high-speed limit (`phi = 0` on it), which reduces lift. `-1`: the plane is a rigid wall, which
  increases lift. Images act in `solve_gamma`, `modal_added_mass` and `forces` only. In a coupled
  `hullwave` run use 0; the grid solve supplies the free surface.
- **Results.** `hw_vlm_forces_*` returns `force`, `moment` (about `xG`), `circForce` and `amForce`,
  each `{x, y, z}`; `force = circForce + amForce`. Field kernels return 4 values per point:
  `phi` (m^2/s), then velocity `x, y, z` (m/s). `faultBits` is 0 on success.
- **Grid inputs (coupling kernels).** Node index is `(ix * ny + iy) * nz + iz` with `iz = nz - 1`
  the free-surface plane; free-surface index is `ix * ny + iy`. `sig` runs from -1 (bottom) to 0
  (surface) and `z = -h + (sig + 1) * (eta + h)`, `h` being water depth. `dims` is
  `[nx, [ny, nz]]`. `cutData` is the 20-scalar-per-node `HwCutCellData` buffer made by
  `hullwave`'s `hw1_cutcell_assemble_*`.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hw_vlm_transform_f64` | step 2 | Moves body panels to world coordinates for pose `xG`, `pivot`, `quat`. Run again whenever the pose changes. |
| `hw_vlm_transform_f32` | step 2 | `f32` twin. |
| `hw_vlm_solve_gamma_f64` | step 4 | Solves the `NB` by `NB` influence system for `gamma` (one per panel) given the current wake, `uExt` and rigid motion. The wake's circulation is treated as known. |
| `hw_vlm_solve_gamma_f32` | step 4 | `f32` twin; solves in double precision. |
| `hw_vlm_wake_step_f64` | step 5 | Returns the wake after one time step: active rings move by `uConv * dt`, and row `headRow` is overwritten with new rings joining the trailing edge to the previous head row, carrying the trailing-edge `gamma` and core factor `wakeEps`. |
| `hw_vlm_wake_step_f32` | step 5 | `f32` twin. |
| `hw_vlm_forces_f64` | step 6 | Force and moment about `xG`: Kutta-Joukowski force `rho * gamma * (v x l)` on every bound edge (lift and induced drag), plus the unsteady term `-rho * gammaDot * area * n`. |
| `hw_vlm_forces_f32` | step 6 | `f32` twin; computes in double precision. |
| `hw_vlm_modal_added_mass_f64` | optional | 6 by 6 added-mass matrix of the foil as 36 values, entry `k * 6 + m`; modes 0-2 are translations along `x, y, z`, 3-5 rotations about `xG`. Symmetric. Add it to the rigid-body mass matrix in a 6-DOF run. |
| `hw_vlm_modal_added_mass_f32` | optional | `f32` twin; computes in double precision. |
| `hw_vlm_eval_points_f64` | diagnostic | `phi_v` and velocity induced by bound and wake rings at arbitrary points `pts` (3 `f64` each). |
| `hw_vlm_eval_points_f32` | diagnostic | `f32` twin. |
| `hw_vlm_eval_fs_f64` | step 7 | The same field at every free-surface node `(x[ix], y[iy], eta[ix * ny + iy])`. `ny` is passed as a value. Subtract its `phi` from the free-surface potential to get the surface value of `phi_r`. |
| `hw_vlm_eval_fs_f32` | step 7 | `f32` twin. |
| `hw_vlm_cutcell_rhs_f64` | step 7 | Per grid node, `hullS . u_v(hullXB)`: the foil-induced flux through each hull cut cell. Add it to the hull right-hand side of the `phi_r` solve so the hull stays impermeable to the foil's flow. Zero away from the hull. |
| `hw_vlm_cutcell_rhs_f32` | step 7 | `f32` twin. |
| `hw_vlm_interp_grid_vel_f64` | step 3 | Gradient of the grid potential `phiR` at points `pts`, by trilinear interpolation on the sigma grid. With `useTop != 0` the top plane is read from `phiTop` instead of `phiR`. Used to fill `uExt`. |
| `hw_vlm_interp_grid_vel_f32` | step 3 | `f32` twin. |

## Pipeline

1. Build the body-frame `panels` buffer and `teIdxMap` once. Allocate `wPanels`, `uExt`, `gamma`,
   `gammaDot` (zeros unless you supply `d(gamma)/dt`), and two wake buffers of
   `14 * nWakeRows * nSpan` zeros.
2. `hw_vlm_transform_*` for the current pose.
3. Fill `uExt`. Foil alone: the free stream, or zero with the motion in `uBody`. Coupled: copy each
   panel's `xc` (slots 12-14 of `wPanels`) to a points buffer and run `hw_vlm_interp_grid_vel_*` on
   the latest `phi_r`.
4. `hw_vlm_solve_gamma_*`.
5. Unsteady run: `hw_vlm_wake_step_*` from one wake buffer into the other once per time step, with
   `uConv` the velocity of the fluid relative to the frame the panels are stored in, then swap the
   buffers, set `prevRow = headRow`, `headRow = (headRow + 1) % nWakeRows`, `hasPrev = 1`. The
   oldest row is overwritten when the buffer wraps.
   Steady run: use a single wake row with `hasPrev = 0` and `uConv * dt` many chords long, and
   repeat steps 4 and 5 until `gamma` stops changing. The error falls by about a factor of 4 per
   pass for the foil in the example.
6. `hw_vlm_forces_*` with the same `uExt`, `uBody`, `omega` and wake as the solve.
7. Coupled to `hullwave` (each solve of `phi_r`): `hw_vlm_eval_fs_*`, subtract `phi_v` from the
   free-surface potential, build the `phi_r` right-hand side (`hullwave_coupled`), add
   `hw_vlm_cutcell_rhs_*`, solve, refresh `uExt` with `hw_vlm_interp_grid_vel_*`, and repeat steps
   4 and 7 once more (the validation driver runs this loop twice per stage). In that frame the hull
   moves at `U` along `+x`, so `uBody = (U + vG.x, vG.y, vG.z)` with `vG` the velocity of the centre
   of gravity, and `uConv = (-U, 0, 0)`.

## Worked example

A flat rectangular foil, chord 1 m and span 2 m (aspect ratio 2), as one chordwise row of two
panels, pitched nose-up by 0.1 rad in a 2 m/s stream along `+x` in water (`rho = 1000`). The rings
span `x = 0.25..1.25` before pitching, with collocation points at `x = 0.75`, `y = +-0.5`.

- After the transform, `p0` of panel 0 is `(0.25 cos 0.1, 1, -0.25 sin 0.1)` and the normal is
  `(sin 0.1, 0, cos 0.1)`.
- With an empty wake the two equal rings act as one closed 1 m by 2 m rectangular vortex. Its
  velocity at a collocation point is `gamma * 9.8732 / (4 pi)` (the sum of
  `sqrt(a^2 + b^2) / (a b)` over the four corner distances `a = 0.5`, `b = 0.5 or 1.5`), which must
  cancel the normal onset flow `2 sin 0.1 = 0.19967`: `gamma = -0.25413`.
- With a 100 m wake row the lattice is a horseshoe vortex with its bound leg on the quarter-chord
  line and the control points half a chord behind it. The horseshoe formula gives
  `gamma = -0.33000`; the lattice gives `-0.33016` because the wake leaves along `+x` instead of in
  the plane of the pitched foil. Seven solve and wake passes converge to 1e-5.
- Lift is `rho * U * |gamma| * span = 1320.6 N`. Induced drag is `rho * |gamma| * w * span` with
  `w = |gamma| (1/0.5 + 1/1.5) / (4 pi)` the downwash of the two trailing legs at the bound vortex:
  46.3 N. The lift acts on the quarter-chord line 0.249 m behind `xG`, so the pitch moment is about
  `-0.249 * 1318 = -328 N·m`. The side force is zero by symmetry.
- Far downstream, a point 1 mm above the wake sheet sees potential `-gamma / 2 = 0.1651` and a point
  1 mm below sees `-0.1651` (a jump of `-gamma` across the sheet), and the downwash there is twice
  the value at the bound vortex: `-0.1401 m/s`.

```json lamp-example
[
  {"note": "Body panels: 2 panels x 22 f64. Slot 20 = -1.0 (foilId 0, no upstream panel); slot 21 = (isTe 1, spanIdx 0 or 1).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 44}, "save": {"panels": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$panels", "values": [
    0.25, 1, 0,   0.25, 0, 0,   1.25, 0, 0,   1.25, 1, 0,   0.75, 0.5, 0,   0, 0, 1,   1.0, 1e-4,  -1.0, 5e-324,
    0.25, 0, 0,   0.25, -1, 0,  1.25, -1, 0,  1.25, 0, 0,   0.75, -0.5, 0,  0, 0, 1,   1.0, 1e-4,  -1.0, 2.1219957915e-314]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 44}, "save": {"wPanels": "id"}},

  {"note": "Pitch 0.1 rad about +y: quat = (cos 0.05, 0, sin 0.05, 0).",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_vlm", "kernel": "hw_vlm_transform_f64",
                 "inputs": {"panels": "$panels", "xG": {"x": 0, "y": 0, "z": 0}, "pivot": {"x": 0, "y": 0, "z": 0},
                            "quat": {"wx": {"re": 0.9987502603949663, "im": 0}, "yz": {"re": 0.04997916927067833, "im": 0}}},
                 "out": {"out": "$wPanels"}},
   "expect": {"faultBits": 0}},
  {"note": "Panel 0: p0 in slots 0-2, normal in slots 15-17.",
   "tool": "read_buffer", "arguments": {"id": "$wPanels", "count": 22},
   "expect": {"values.0": {"approx": 0.2487510, "rel": 1e-6},
              "values.2": {"approx": -0.0249583, "rel": 1e-5},
              "values.15": {"approx": 0.0998334, "rel": 1e-6},
              "values.17": {"approx": 0.9950042, "rel": 1e-6}}},

  {"note": "Onset flow 2 m/s along +x at both collocation points.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"uExt": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$uExt", "values": [2, 0, 0, 2, 0, 0]}},
  {"note": "One wake row of 2 rings. wake0 stays all zero (no wake); wake receives the shed row.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 28}, "save": {"wake0": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 28}, "save": {"wake": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 2}, "save": {"gamma": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 2}, "save": {"gammaDot": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 2}, "save": {"te": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$te", "values": [0, 1]}},

  {"note": "Solve with no wake: a closed rectangular vortex.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_vlm", "kernel": "hw_vlm_solve_gamma_f64",
                 "inputs": {"wPanels": "$wPanels", "wake": "$wake0", "uExt": "$uExt", "xG": {"x": 0, "y": 0, "z": 0},
                            "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "imageMode": 0, "zImg": 0.0},
                 "out": {"out": "$gamma"}},
   "expect": {"faultBits": 0}},
  {"tool": "read_buffer", "arguments": {"id": "$gamma"},
   "expect": {"values.0": {"approx": -0.25413, "rel": 1e-4}, "values.1": {"approx": -0.25413, "rel": 1e-4}}},

  {"note": "Seven passes of (shed one 100 m wake row carrying the current gamma, solve again).",
   "tool": "run_batch",
   "arguments": {"calls": [
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_wake_step_f64", "inputs": {"wake": "$wake0", "wPanels": "$wPanels", "gamma": "$gamma", "teIdxMap": "$te", "headRow": 0, "prevRow": 0, "hasPrev": 0, "uConv": {"x": 2, "y": 0, "z": 0}, "dt": 50.0, "wakeEps": 1e-4, "nSpan": 2}, "out": {"out": "$wake"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_solve_gamma_f64", "inputs": {"wPanels": "$wPanels", "wake": "$wake", "uExt": "$uExt", "xG": {"x": 0, "y": 0, "z": 0}, "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "imageMode": 0, "zImg": 0.0}, "out": {"out": "$gamma"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_wake_step_f64", "inputs": {"wake": "$wake0", "wPanels": "$wPanels", "gamma": "$gamma", "teIdxMap": "$te", "headRow": 0, "prevRow": 0, "hasPrev": 0, "uConv": {"x": 2, "y": 0, "z": 0}, "dt": 50.0, "wakeEps": 1e-4, "nSpan": 2}, "out": {"out": "$wake"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_solve_gamma_f64", "inputs": {"wPanels": "$wPanels", "wake": "$wake", "uExt": "$uExt", "xG": {"x": 0, "y": 0, "z": 0}, "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "imageMode": 0, "zImg": 0.0}, "out": {"out": "$gamma"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_wake_step_f64", "inputs": {"wake": "$wake0", "wPanels": "$wPanels", "gamma": "$gamma", "teIdxMap": "$te", "headRow": 0, "prevRow": 0, "hasPrev": 0, "uConv": {"x": 2, "y": 0, "z": 0}, "dt": 50.0, "wakeEps": 1e-4, "nSpan": 2}, "out": {"out": "$wake"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_solve_gamma_f64", "inputs": {"wPanels": "$wPanels", "wake": "$wake", "uExt": "$uExt", "xG": {"x": 0, "y": 0, "z": 0}, "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "imageMode": 0, "zImg": 0.0}, "out": {"out": "$gamma"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_wake_step_f64", "inputs": {"wake": "$wake0", "wPanels": "$wPanels", "gamma": "$gamma", "teIdxMap": "$te", "headRow": 0, "prevRow": 0, "hasPrev": 0, "uConv": {"x": 2, "y": 0, "z": 0}, "dt": 50.0, "wakeEps": 1e-4, "nSpan": 2}, "out": {"out": "$wake"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_solve_gamma_f64", "inputs": {"wPanels": "$wPanels", "wake": "$wake", "uExt": "$uExt", "xG": {"x": 0, "y": 0, "z": 0}, "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "imageMode": 0, "zImg": 0.0}, "out": {"out": "$gamma"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_wake_step_f64", "inputs": {"wake": "$wake0", "wPanels": "$wPanels", "gamma": "$gamma", "teIdxMap": "$te", "headRow": 0, "prevRow": 0, "hasPrev": 0, "uConv": {"x": 2, "y": 0, "z": 0}, "dt": 50.0, "wakeEps": 1e-4, "nSpan": 2}, "out": {"out": "$wake"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_solve_gamma_f64", "inputs": {"wPanels": "$wPanels", "wake": "$wake", "uExt": "$uExt", "xG": {"x": 0, "y": 0, "z": 0}, "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "imageMode": 0, "zImg": 0.0}, "out": {"out": "$gamma"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_wake_step_f64", "inputs": {"wake": "$wake0", "wPanels": "$wPanels", "gamma": "$gamma", "teIdxMap": "$te", "headRow": 0, "prevRow": 0, "hasPrev": 0, "uConv": {"x": 2, "y": 0, "z": 0}, "dt": 50.0, "wakeEps": 1e-4, "nSpan": 2}, "out": {"out": "$wake"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_solve_gamma_f64", "inputs": {"wPanels": "$wPanels", "wake": "$wake", "uExt": "$uExt", "xG": {"x": 0, "y": 0, "z": 0}, "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "imageMode": 0, "zImg": 0.0}, "out": {"out": "$gamma"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_wake_step_f64", "inputs": {"wake": "$wake0", "wPanels": "$wPanels", "gamma": "$gamma", "teIdxMap": "$te", "headRow": 0, "prevRow": 0, "hasPrev": 0, "uConv": {"x": 2, "y": 0, "z": 0}, "dt": 50.0, "wakeEps": 1e-4, "nSpan": 2}, "out": {"out": "$wake"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_solve_gamma_f64", "inputs": {"wPanels": "$wPanels", "wake": "$wake", "uExt": "$uExt", "xG": {"x": 0, "y": 0, "z": 0}, "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0}, "imageMode": 0, "zImg": 0.0}, "out": {"out": "$gamma"}},
     {"bundle": "hullwave_vlm", "kernel": "hw_vlm_wake_step_f64", "inputs": {"wake": "$wake0", "wPanels": "$wPanels", "gamma": "$gamma", "teIdxMap": "$te", "headRow": 0, "prevRow": 0, "hasPrev": 0, "uConv": {"x": 2, "y": 0, "z": 0}, "dt": 50.0, "wakeEps": 1e-4, "nSpan": 2}, "out": {"out": "$wake"}}]},
   "expect": {"faultBits": 0, "count": 15}},
  {"note": "Steady circulation: the horseshoe-vortex value.",
   "tool": "read_buffer", "arguments": {"id": "$gamma"},
   "expect": {"values.0": {"approx": -0.33000, "rel": 2e-3}, "values.1": {"approx": -0.33000, "rel": 2e-3}}},
  {"note": "The wake ring carries the same circulation (slot 12 of each 14-value ring).",
   "tool": "read_buffer", "arguments": {"id": "$wake", "count": 14},
   "expect": {"values.12": {"approx": -0.33016, "rel": 1e-3},
              "values.6": {"approx": 101.2438, "rel": 1e-5}}},

  {"note": "Lift (z), induced drag (x), zero side force, pitch moment about xG.",
   "tool": "run_kernel",
   "arguments": {"bundle": "hullwave_vlm", "kernel": "hw_vlm_forces_f64",
                 "inputs": {"wPanels": "$wPanels", "gamma": "$gamma", "gammaDot": "$gammaDot", "wake": "$wake", "uExt": "$uExt",
                            "xG": {"x": 0, "y": 0, "z": 0}, "uBody": {"x": 0, "y": 0, "z": 0}, "omega": {"x": 0, "y": 0, "z": 0},
                            "rho": 1000.0, "imageMode": 0, "zImg": 0.0}},
   "expect": {"faultBits": 0,
              "outputs.out.force.z": {"approx": 1320.6, "rel": 5e-3},
              "outputs.out.force.x": {"approx": 46.3, "rel": 0.01},
              "outputs.out.force.y": {"approx": 0.0, "abs": 1e-6},
              "outputs.out.moment.y": {"approx": -328.0, "rel": 0.01},
              "outputs.out.amForce.z": {"approx": 0.0, "abs": 1e-9}}},

  {"note": "Field 30 m downstream, 1 mm above and below the wake sheet (z = -1.25 sin 0.1), at y = 0.5.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"pts": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pts", "values": [30, 0.5, -0.1237918, 30, 0.5, -0.1257918]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 8}, "save": {"field": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_vlm", "kernel": "hw_vlm_eval_points_f64",
                 "inputs": {"wPanels": "$wPanels", "gamma": "$gamma", "wake": "$wake", "pts": "$pts"},
                 "out": {"out": "$field"}},
   "expect": {"faultBits": 0}},
  {"note": "Per point: phi, vx, vy, vz.",
   "tool": "read_buffer", "arguments": {"id": "$field"},
   "expect": {"values.0": {"approx": 0.1651, "rel": 2e-3},
              "values.4": {"approx": -0.1651, "rel": 2e-3},
              "values.3": {"approx": -0.1401, "rel": 2e-3},
              "values.7": {"approx": -0.1401, "rel": 2e-3}}}
]
```

The example does not run the `_f32` twins, `hw_vlm_modal_added_mass_*`, or the three grid-coupling
kernels; those need a `hullwave` grid and are described above.

## Viewing results

- Spanwise loading: `open_view_plot(y_buffer=<gamma buffer>)`, or read `gamma` and plot the
  trailing-edge row against span.
- Lift and drag against angle or speed: run steps 2-6 for each condition and plot the force
  components with `open_view_plot(series=[...])`.
- Free-surface disturbance of a foil: `hw_vlm_eval_fs_*` returns 4 values per node. Copy values
  `4k` (`phi`) or `4k + 3` (`vz`) into an `f64` buffer of `nx * ny` values and show it with
  `open_view_field(buffer=..., dims=[nx, ny], layout='xyz')`. Without `layout='xyz'` the picture
  is transposed.

## Pitfalls

- **Integer fields.** A body-panel buffer written with plain zeros in slots 20-21 has `upIdx = 0`
  on every panel, so `hw_vlm_forces_*` subtracts panel 0's circulation from every panel's
  leading-edge strength and the forces are wrong with no error. Write `-1.0` in slot 20 for the
  leading-edge row.
- **Unreadable struct outputs.** If you let `run_kernel` allocate `wPanels`, the wake or a field
  output, `read_buffer` refuses it. Pre-allocate flat `f64` buffers and pass them through `out`.
- **Wake core grows with ring length.** The core radius is `wakeEps` times the edge length, so a
  1000 m steady wake ring with `wakeEps = 1e-4` has a 0.1 m core and under-predicts the downwash
  of its long edges by about 1% at 1 m distance. Keep steady wake rows to about 100 chords or lower
  `wakeEps` in proportion.
- **Steady state needs iteration.** One solve with an empty wake gives the starting vortex, not
  steady lift (0.254 instead of 0.330 in the example). Repeat solve and wake step.
- **Coarse lattices.** One chordwise row gives a usable lift but a poor added mass: the example
  foil's heave added mass comes out 1.6 times the strip-theory value `rho (pi / 4) c^2 b`. The
  added-mass validation test uses 20 chordwise rows with cosine spacing.
- **Degenerate panels.** Zero-size panels make the influence matrix singular: `gamma` comes back as
  zeros and `faultBits` is non-zero. Check `faultBits` after every solve.
- **Points on the lattice.** Velocity is smoothed inside the core and the potential jumps across
  each ring, so do not evaluate `hw_vlm_eval_points_*` exactly on a panel or wake sheet.
- **`hw_vlm_interp_grid_vel_*` near the hull.** It interpolates raw grid values and does not know
  about cut cells. Keep the foil at least one cell clear of inactive (inside-hull) nodes.
- **`wake_step` reads and writes different buffers.** Pass a second buffer as `out` and swap; the
  head-row rings are built from the previous row of the input buffer.
