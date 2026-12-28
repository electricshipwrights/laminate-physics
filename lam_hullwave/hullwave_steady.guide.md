---
title: HullWave Direct Steady Wave Solver
category: Hydrodynamics & Potential Flow
summary: Residual, Kelvin preconditioner and waterplane fill for solving the steady nonlinear wave pattern and wave drag of a hull at constant speed directly, without time stepping.
---

# HullWave Direct Steady Wave Solver (`hullwave_steady`)

Finds the steady free surface around a hull moving at constant speed `U` by driving the
free-surface time derivatives to zero, instead of time stepping until the waves settle. One
iteration evaluates the same stage as `hullwave_rk4` (fill, assemble, solve, rates) and then calls
the three kernels here: the residual scales the rates into metres, the Kelvin preconditioner turns
the residual into a correction of the surface using the exact linear wave model of an empty tank,
and the fill carries that correction across the hull's waterline. The physical model and its
limits are those of `hullwave_rk4`: nonlinear potential flow, single-valued surface, no viscosity.

The iteration loop, its acceleration and the preconditioner's matrices are host code; the kernels
do not build them. If you want steady wave drag from MCP calls alone, use `hullwave_grad`
(`hw_grad_steady_wave_drag_f64`), which iterates inside one kernel. For time-accurate motion use
`hullwave_rk4`.

## Conventions

- **Grid and frame.** As in the `hullwave` and `hullwave_rk4` guides. All buffers here are surface
  fields with `NF = nx*ny` nodes at index `ix*ny + iy`; `dims2 = [nx, ny]`. `uFrame` is the speed
  `U` (m/s) of the hull and grid along `+x` and must be positive: the kernels divide by it.
- **State.** The unknown is `(eta, phiS / U)` per surface node, both in metres. `etaRaw` and
  `phiSRaw` are the state as the iteration holds it, including whatever values sit inside the hull's
  waterline.
- **`wp`** is the `HwWaterplaneNode` buffer from `hw_fs_waterplane_fill_*` for this iteration
  (layout in the `hullwave_rk4` guide). `layer = 0` marks open water; other nodes are inside the
  waterline.
- **`fsRates`** is the output of `hw_fs_rhs_*`: `(d eta/dt, d phiS/dt, w)` per node.
- **`sW`** is the square root of each surface node's cell area: `sqrt(Wx[ix] * Wy[iy])`, where `W`
  is half the distance between a node's two neighbours (half a spacing at a wall). The sum of
  `sW^2` is the tank area.
- **Scaled residual** (`resScaled`, 2 values per node, metres). On open water it is
  `(sW * (d eta/dt) * U / grav, sW * (d phiS/dt) / grav)`. Inside the waterline it is the mismatch
  between the raw state and the filled one: `(sW * (etaRaw - wp.eta), sW * (phiSRaw - wp.phiS) / U)`.
  The convergence measure is `sqrt(sum of squares / tank area)`, in metres.
- **Corrections.** `hw_kelvin_precond_apply_*` returns `(dEta, dPhi)` per node in physical units
  (m, m^2/s). `hw_wp_fill_from_mask_*` returns the correction of the scaled state,
  `(dEta, dPhi / U)`. The new state is the old one minus the correction (times a step factor).
- **Kelvin matrices.** Built once on the host for a given grid, speed and sponge:
  - `aMat` (`nx*nx`, entry `ix*nx + jx`): `A = U * D1 - upwind * |U| * D4 - diag(nu_x)`, where `D1`
    and `D4` are the `x` stencils of `hullwave_rk4` (`sxIdx`, `sxD1`, `sxD4`) written as matrices,
    and `nu_x[ix]` is the smallest sponge rate `nu` in row `ix`.
  - `vy` (`ny*ny`, entry `iy*ny + m`) holds the eigenvectors of the second difference in `y` with
    reflecting walls, scaled so that `sum_iy Wy[iy] * vy[iy, m]^2 = 1`. `vyInv` (entry `m*ny + iy`)
    is its inverse, `vy[iy, m] * Wy[iy]`.
  - `nuM` (`ny`): the sponge rate seen by each `y` mode, `sum_iy Wy[iy] * nu_y[iy] * vy[iy, m]^2`,
    with `nu_y[iy]` the smallest `nu` in column `iy`.
  - `kInv` (`ny*nx*nx`, entry `(m*nx + ix)*nx + jx`): for each `y` mode `m`, the inverse of
    `(A - nuM[m])^2 / grav + DtN_m`, where `DtN_m` maps a surface potential to the vertical
    velocity it causes in still water of depth `h` on the same vertical grid.
  - `xShape` is any buffer of length `nx`; the reference passes `x`.
  The reference builder is `build_kelvin_precond_data` in `scripts/validate_hullwave_steady.py`.
- **Precision.** The reference pipeline runs the `_f32` kernels (matrices built in `f64` on the
  host and stored as `f32`); the `_f64` twins are for checks against exact values.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hw_steady_residual_f32` | iteration step 2 | Scales the free-surface rates into a residual in metres on open water, and measures the mismatch between the raw and filled state inside the waterline. Returns `resScaled` (2 per node). Zero everywhere means the surface is steady. |
| `hw_steady_residual_f64` | iteration step 2 | `f64` twin of `hw_steady_residual_f32`. |
| `hw_kelvin_precond_apply_f32` | iteration step 4 | Applies the inverse of the linearised steady free-surface equations of an empty flat tank (`A eta + DtN phi = r_eta`, `-grav eta + A phi = r_phi`) to the open-water part of `resScaled`. Returns the surface change `(dEta, dPhi)` that would produce those rates. Values inside the waterline are ignored on input. |
| `hw_kelvin_precond_apply_f64` | iteration step 4 | `f64` twin of `hw_kelvin_precond_apply_f32`. |
| `hw_wp_fill_from_mask_f32` | iteration step 5 | Extends the correction `dRaw` from open water across the hull's waterline using the layers already stored in `wp` (three rings, then 16 smoothing sweeps), divides `dPhi` by `U`, and inside the waterline adds `resScaled / sW`. Returns the correction of the scaled state `(eta, phiS / U)`. |
| `hw_wp_fill_from_mask_f64` | iteration step 5 | `f64` twin of `hw_wp_fill_from_mask_f32`. |

## Pipeline

Before iterating, build `sW` and the Kelvin matrices on the host. Then repeat, starting from
`etaRaw = phiSRaw = 0`:

1. Stage evaluation, exactly steps 1-5 of the `hullwave_rk4` pipeline with `uFrame = U` and
   `uBody = (U, 0, 0)`: waterplane fill (the reference runs it twice, feeding the first result back
   in), assemble, repack, coarsen, right-hand side, solve, `hw_fs_rhs_*`. This gives `wp` and
   `fsRates`. Reference solve settings: `tol = 1e-7`, `maxIt = 35`, `useCross = 1`.
2. `hw_steady_residual_*` gives `resScaled`. Stop when its root-mean-square is small; the
   reference stops at `2e-5` m or at `3e-3` of the first iteration's value.
3. `hw1_cutcell_forces_*` (in `hullwave_rk4`) with `dPhiDt = 0`. Wave resistance is `-force.x`.
4. `hw_kelvin_precond_apply_*` gives `dRaw`.
5. `hw_wp_fill_from_mask_*` gives the correction `d`. With no hull at the surface, skip it and use
   `d = (dRaw.re, dRaw.im / U)`.
6. Update on the host: `eta -= beta * d.re`, `phiS -= beta * U * d.im`. The reference uses
   `beta = 0.85` with Anderson acceleration over the last 8 iterations and allows at most 35
   iterations, one Laplace solve each. The kernel source gives 15-30 as the usual count.

For a hull free to sink and trim, the reference driver adds two unknowns on the host (heave and
pitch of `pose`), driven by `force.z` minus the weight and by `moment.y`.

## Worked example

A 3 x 3 surface grid over a tank 2 m by 2 m (`x`, `y` = 0, 1, 2 m), speed `U = 1.5` m/s. A sponge
of rate `nu = 2` 1/s covers the two end columns (`ix = 0` and `2`), and a floating sphere of radius
0.5 m sits on the centre node, so that node is inside the hull's waterline.

The state is a flat surface with the surface potential offset by a constant, `phiS = 0.3`. A
constant potential moves no water, so the only thing that reacts is the sponge, which pulls
`phiS` back toward zero: `d phiS/dt = -nu * 0.3 = -0.6` in the end columns and 0 in the middle,
and `d eta/dt = 0` everywhere. These rates are written by hand, in place of the `hullwave_rk4`
stage. Inside the hull the raw state holds leftovers: `eta = 0.25`, `phiS = 0.9`.

- Fill: the centre node gets the values of the water around it, `eta = 0`, `phiS = 0.3`.
- Residual: at a corner node (`sW = 0.5`) the potential part is
  `0.5 * (-0.6) / 9.81 = -0.030581`. At the centre node (`sW = 1`) it is the mismatch with the
  fill: `(0.25 - 0, (0.9 - 0.3) / 1.5) = (0.25, 0.4)`.
- Preconditioner: in the linear model a constant shift `p` of `phiS` changes the rates by `-nu * p`
  and nothing else, because the derivative and Dirichlet-to-Neumann operators give zero on a
  constant. So the correction that explains this residual is exactly `(dEta, dPhi) = (0, 0.3)` at
  every node.
- Fill from mask: on open water the scaled correction is `(0, 0.3 / 1.5) = (0, 0.2)`. At the centre
  it is the mismatch plus the extended correction, `(0.25, 0.4 + 0.2) = (0.25, 0.6)`. Subtracting
  these from the scaled raw state, `(0, 0.2)` on water and `(0.25, 0.9 / 1.5)` at the centre, gives
  zero everywhere: one step removes the offset, inside the hull as well.

`aMat` follows from the stencil weights for 3 nodes at spacing 1 (`hullwave_rk4` guide) with
`U = 1.5`, `upwind = 1` and `nu_x = (2, 0, 2)`. `vy` and `vyInv` are the three `y` modes of a 3-node
grid (alternating, half-cosine, uniform). `nuM` is zero because the sponge does not vary with `y`
and is zero in the middle. `kInv` was computed with the reference builder for `grav = 9.81`,
`h = 1` and a uniform 5-node sigma column; it cannot be written down by hand.

The example runs all three kernels of this bundle and `hw_fs_waterplane_fill_f64`. It does not run
the Laplace stage (the rates are written by hand) or the outer iteration.

```json lamp-example
[
  {"note": "Surface grid 3 x 3, x and y = 0, 1, 2 m.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"x": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$x", "values": [0.0, 1.0, 2.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"y": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$y", "values": [0.0, 1.0, 2.0]}},

  {"note": "Raw state: eta = 0 and phiS = 0.3 on water; the centre node (index 4) is inside the hull and holds leftovers.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"etaRaw": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$etaRaw", "values": [0, 0, 0, 0, 0.25, 0, 0, 0, 0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"phiSRaw": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$phiSRaw", "values": [0.3, 0.3, 0.3, 0.3, 0.9, 0.3, 0.3, 0.3, 0.3]}},

  {"note": "Hull: one coarse node of value -0.5 (27 padded values), no fine blocks: a sphere of radius 0.5 m.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 1}, "save": {"pool": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 1}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [-1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 27}, "save": {"coarse": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$coarse", "values": [
    -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5,
    -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5,
    -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5]}},

  {"note": "Waterplane fill (hullwave_rk4), sphere centred on (1, 1, 0). Output pre-allocated flat, 5 per node.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 45}, "save": {"wp": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_rk4", "kernel": "hw_fs_waterplane_fill_f64",
                 "inputs": {"etaIn": "$etaRaw", "phiSIn": "$phiSRaw", "x": "$x", "y": "$y", "dims2": [3, 3],
                            "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
                            "brickDims": {"nx": 1, "ny": 1, "nz": 1, "blockSize": 8, "bdx": 1, "bdy": 1, "bdz": 1,
                                          "cnx": 1, "cny": 1, "cnz": 1, "symAxis": -1},
                            "brickGeom": {"fineOrigin": {"x": 1.0, "y": 1.0, "z": 0.0},
                                          "fineSpacing": {"x": 1.0, "y": 1.0, "z": 1.0},
                                          "coarseOrigin": {"x": 1.0, "y": 1.0, "z": 0.0},
                                          "coarseSpacing": {"x": 1.0, "y": 1.0, "z": 1.0},
                                          "symValue": 0.0},
                            "pose": {"cg": {"x": 0.0, "y": 0.0, "z": 0.0}, "pivot": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}},
                                     "demihullOffset": 0.0}},
                 "out": {"out": "$wp"}},
   "expect": {"faultBits": 0}},
  {"note": "Centre node after the fill: eta and phiS taken from the surrounding water.",
   "tool": "read_buffer", "arguments": {"id": "$wp", "element_offset": 20, "count": 2},
   "expect": {"values.0": {"approx": 0.0, "abs": 1e-12},
              "values.1": {"approx": 0.3, "rel": 1e-9}}},

  {"note": "Rates (d eta/dt, d phiS/dt, w) per node: the sponge acts on phiS in the end columns only.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 27}, "save": {"fsRates": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$fsRates", "values": [
    0, -0.6, 0,   0, -0.6, 0,   0, -0.6, 0,
    0, 0, 0,      0, 0, 0,      0, 0, 0,
    0, -0.6, 0,   0, -0.6, 0,   0, -0.6, 0]}},
  {"note": "sW = sqrt(cell area): corners 0.5, edges sqrt(0.5), centre 1.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"sW": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sW", "values": [
    0.5, 0.7071067811865476, 0.5,
    0.7071067811865476, 1.0, 0.7071067811865476,
    0.5, 0.7071067811865476, 0.5]}},

  {"note": "Residual. Output pre-allocated flat, 2 per node.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 18}, "save": {"res": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_steady", "kernel": "hw_steady_residual_f64",
                 "inputs": {"etaRaw": "$etaRaw", "phiSRaw": "$phiSRaw", "wp": "$wp", "fsRates": "$fsRates",
                            "sW": "$sW", "uFrame": 1.5, "grav": 9.81},
                 "out": {"out": "$res"}},
   "expect": {"faultBits": 0}},
  {"note": "Node 0 (corner, sponge): (0, 0.5 * -0.6 / 9.81). Node 3 (middle column): 0. Node 4 (inside the hull): (0.25, 0.4).",
   "tool": "read_buffer", "arguments": {"id": "$res"},
   "expect": {"values.0": {"approx": 0.0, "abs": 1e-12},
              "values.1": {"approx": -0.0305810398, "rel": 1e-8},
              "values.7": {"approx": 0.0, "abs": 1e-12},
              "values.8": {"approx": 0.25, "rel": 1e-9},
              "values.9": {"approx": 0.4, "rel": 1e-9}}},

  {"note": "Kelvin matrices for this grid, U = 1.5, sponge (2, 0, 2) along x.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"aMat": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$aMat", "values": [
    -2.75, 1.0, -0.25,
    -0.5, -1.0, 1.5,
    -0.25, 1.0, -2.75]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 27}, "save": {"kInv": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$kInv", "values": [
    0.3293155817459786, 0.10626846269292634, -0.0022517008115336317,
    0.0050079857196530415, 0.4334687664415882, 0.10126047697327328,
    -0.005313212382749042, 0.10626846269292632, 0.33237709331719395,

    0.3979027889879901, 0.20346767897733917, 0.026312849743112484,
    0.025841747894744815, 0.5969760819824321, 0.1776259310825943,
    0.003140484546802761, 0.20346767897733903, 0.4210751541842997,

    1.1564643733024034, 3.1668066211133947, 1.534137833735394,
    0.8841257048678569, 4.59541986334019, 2.2826809162455377,
    0.625394713144989, 3.166806621113393, 2.0652074938928067]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"vy": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$vy", "values": [
    0.7071067811865476, 1.0, 0.7071067811865476,
    -0.7071067811865476, 0.0, 0.7071067811865476,
    0.7071067811865476, -1.0, 0.7071067811865476]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 9}, "save": {"vyInv": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$vyInv", "values": [
    0.35355339059327373, -0.7071067811865476, 0.35355339059327373,
    0.5, 0.0, -0.5,
    0.35355339059327373, 0.7071067811865476, 0.35355339059327373]}},
  {"note": "nuM is zero for this sponge, so the zero-initialized buffer is used as is.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"nuM": "id"}},

  {"note": "Kelvin preconditioner: the correction is (0, 0.3) at every node.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 18}, "save": {"dRaw": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_steady", "kernel": "hw_kelvin_precond_apply_f64",
                 "inputs": {"resScaled": "$res", "wp": "$wp", "sW": "$sW", "xShape": "$x",
                            "aMat": "$aMat", "kInv": "$kInv", "vy": "$vy", "vyInv": "$vyInv", "nuM": "$nuM",
                            "uFrame": 1.5, "grav": 9.81, "dims2": [3, 3]},
                 "out": {"out": "$dRaw"}},
   "expect": {"faultBits": 0}},
  {"tool": "read_buffer", "arguments": {"id": "$dRaw"},
   "expect": {"values.0": {"approx": 0.0, "abs": 1e-9},
              "values.1": {"approx": 0.3, "rel": 1e-9},
              "values.6": {"approx": 0.0, "abs": 1e-9},
              "values.7": {"approx": 0.3, "rel": 1e-9},
              "values.17": {"approx": 0.3, "rel": 1e-9}}},

  {"note": "Carry the correction across the waterline and scale dPhi by 1/U.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 18}, "save": {"d": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "hullwave_steady", "kernel": "hw_wp_fill_from_mask_f64",
                 "inputs": {"dRaw": "$dRaw", "resScaled": "$res", "wp": "$wp", "sW": "$sW",
                            "x": "$x", "y": "$y", "uFrame": 1.5, "dims2": [3, 3]},
                 "out": {"out": "$d"}},
   "expect": {"faultBits": 0}},
  {"note": "Open water: (0, 0.3 / 1.5). Centre node: (0.25, 0.4 + 0.2), which cancels the raw state there.",
   "tool": "read_buffer", "arguments": {"id": "$d"},
   "expect": {"values.0": {"approx": 0.0, "abs": 1e-9},
              "values.1": {"approx": 0.2, "rel": 1e-9},
              "values.8": {"approx": 0.25, "rel": 1e-9},
              "values.9": {"approx": 0.6, "rel": 1e-9}}}
]
```

## Viewing results

- Convergence: collect the residual root-mean-square of each iteration and call
  `open_view_plot(series=[{name: 'rms', y: <values>}], log_y=true, x_label='iteration',
  y_label='residual (m)')`.
- Wave pattern: `open_view_field(buffer=<eta>, dims=[nx, ny], layout='xyz', colormap='ocean')`
  on a plain `eta` buffer. `layout='xyz'` is required because surface buffers store `y` fastest.
- `resScaled` and the corrections hold 2 values per node. To view one component, pre-allocate the
  output flat and split it with the `hw_take_field` helper from the `hullwave_rk4` guide
  (`stride = 2`).

## Pitfalls

- **The matrices are not optional and no kernel builds them.** `kInv` needs eigenvectors and dense
  inverses computed on the host for each grid, speed and sponge. Rebuild them whenever any of the
  three changes; the kernels cannot tell that the matrices are stale.
- **A sponge is required.** With `nu = 0` everywhere the uniform mode makes the matrix behind
  `kInv` singular (the reference builder returns entries near `1e16`). Use a sponge that is
  non-zero near the walls and zero around the hull.
- **`uFrame` must be positive.** The residual scaling and the fill divide by it. At zero the
  kernels clamp it to `1e-12` instead of failing, and the results are meaningless.
- **`wp` must belong to the same iteration** as `fsRates` and `resScaled`.
  `hw_wp_fill_from_mask_*` reuses the layers stored in `wp` and does not look at the hull again.
- **Sign of the update.** The kernels return the correction to subtract from the state. Adding it
  steps in the wrong direction.
- **`d.im` is `dPhi / U`,** not `dPhi`. Multiply by `U` when updating `phiS`. The output of
  `hw_kelvin_precond_apply_*` is not scaled this way.
- **Outputs are pairs.** `resScaled`, `dRaw` and `d` have 2 values per node. Pre-allocate
  `2 * nx * ny` flat floats and pass them through `out` to read them.
- **`faultBits`.** These kernels do not iterate and returned 0 in every run made for this guide.
  Non-convergence shows up as `faultBits = 16` from `hw1_cutcell_solve_*` in the stage, and as a
  residual that stops falling.
