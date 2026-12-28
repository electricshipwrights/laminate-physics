---
title: Differentiable B-Spline Hull & Roll Damping
category: Adjoint Optimization (@grad)
summary: End-to-end differentiable variational bicubic B-spline hull solver coupled with waterline-clipped hydrostatics and Kato, Ikeda and bilge-keel viscous roll damping for roll-quiet hull co-design.
---

# Differentiable B-Spline Hull & Roll Damping (`hull_roll_opt`)

Solves a thin-plate-faired bicubic B-spline half-hull from curve-network target points (using the
same linear fairing matrices as `hull_cad`), clips `NS` transverse spline sections at the waterline,
integrates displaced volume, wetted surface and transverse metacentric radius `BM_T`, and evaluates
bare-hull plus bilge-keel viscous roll damping (`B_44` and critical damping ratio `zeta_roll`) by the
Kato (1958) skin-friction, Ikeda (1977) / Kawahara (2009) bilge-eddy & forward-speed lift, and Ikeda
bilge-keel normal-force + hull-pressure interaction formulas.

The single kernel `hull_vbs_roll_hydro_f64` is `@grad`-differentiable end-to-end: one `run_grad`
call gives exact gradients of `zeta_roll`, `vol`, `BM_T` and `sWet` with respect to every 3D target
point in `targets` and the bilge-keel dimensions `(bBk, lBk)`. Because wave radiation damping `B_W`
is intentionally excluded here (matching the repository's `RollForceLedger` so potential-flow solvers
such as `hullwave` never double-count radiated wave energy), pair its viscous `bLinTot` and
`bQuadTot` directly with `hullwave` or `seakeeping_strip` when running 6-DOF waves.

## Conventions

- **Axes, symmetry and units.** Identical to `hull_cad`, in SI units (`m`, `s`, `kg`, `N m s`,
  `rad`) and `f64`. The spline net represents the **starboard half-hull** (`y >= 0`) with `x`
  increasing from `u = 0` to `u = 1` and `v` running **upward from the centreline keel (`v = 0`,
  `y = 0`) to the deck/sheer (`v = 1`)**. Returned `vol`, `sWet`, `BM_T` and roll damping are for the
  **full** (port + starboard) hull. Gravity is `9.80665` m/s^2.
- **Variational B-spline inputs.** `sysX, sysY, sysZ` (`N x N`), `fairMat` (`N x N`), `cProjW`
  (`N x NC`), `targets` (`3 * NC`), `baseControls` (`3 * N`), `pinMaskX/Y/Z` (`N`), `pinShiftX/Y/Z`
  (`N`), `uKnots` (`nu + 4`), `vKnots` (`nv + 4`) and `nu` have the **exact same layout and meaning
  as `hull_vbs_solve_f64` in `hull_cad`** (control point `(m, j)` at `j * nu + m`, row-major `f64`
  matrices). Assemble `sysX/Y/Z` and `cProjW` once with `hull_cad` so every gradient step on
  `targets` automatically stays thin-plate fair.
- **Quadrature grid (`NS` stations × `NG` girth samples).**
  - `uSamp` (`NS` `f64`), `duSamp` (`NS` `f64`): midpoint `u` coordinates in `(0, 1)` (for example
    `(s + 0.5) / NS`) and parametric weights summing to `1` (`1 / NS`). Physical station spacing
    `dx_s` and 3D wetted-surface area elements `|dq x (dP/du * du_s)|` are computed inside the kernel
    from the spline derivatives, so longitudinal stretching is differentiated accurately.
  - `vSamp` (`NG` `f64`): monotonic girth coordinates from `0` (keel) to `1` (sheer), e.g.
    `g / (NG - 1)` with `NG >= 5`.
  - `uSpans` (`NS` `i32`), `vSpans` (`NG` `i32`): knot span index `k` (`3 <= k <= n - 1`) for each
    sample such that `knots[k] <= s < knots[k + 1]` (use the last non-empty span at `s = 1`).
- **`phys` nested pair.** Twelve `f64` scalars packed as
  `[[[rho, nuWater], [omega, uFwd]], [[zWl, og], [[bBk, lBk], [phiRef, kxxOverB]]]]`
  (in JSON, each 2-tuple `[a, b]` may also be passed as `{"_1": a, "_2": b}`):
  - `rho` (kg/m^3), `nuWater` (m^2/s): fluid density (`1025` seawater, `1000` fresh) and kinematic
    viscosity (`~1.19e-6` m^2/s).
  - `omega` (rad/s): roll circular frequency. **Pass `0.0` (or `<= 0`) to evaluate at the hull's own
    live natural roll frequency** `omega_n = sqrt(C_44 / I_44)` (`I_44 = rho * vol * (kxxOverB * B_mid)^2`).
  - `uFwd` (m/s): ship forward speed (`>= 0`).
  - `zWl` (m): calm waterline height in hull coordinates (`0.0` when draft is below `z = 0`).
  - `og` (m): vertical distance from the waterline **downward** to the roll axis / CG, defined so
    **`z_CG = zWl - og`** (`og > 0` places CG below the waterline; `og < 0` places CG above the
    waterline).
  - `bBk` (m), `lBk` (m): bilge-keel span (width normal to hull) and longitudinal length (`0` = bare
    hull).
  - `phiRef` (rad): reference roll amplitude (`> 0`, e.g. `0.175` rad `~ 10 deg`) used to convert
    quadratic damping `bQuadTot` into Lorenz `(8 / (3 * pi)) * omega * phiRef * bQuadTot` inside
    `bEqTot` and `zetaRoll`.
  - `kxxOverB`: roll radius of gyration divided by midship beam `B_mid` (typically `0.33 .. 0.40`).
- **Output nested pair.** Eight `f64` numbers returned at `outputs.out`:
  `((vol, sWet), ((bmT, bLinTot), ((bQuadTot, bEqTot), (zetaRoll, bE20))))`:
  - `_1._1` = `vol` (m^3), `_1._2` = `sWet` (m^2).
  - `_2._1._1` = `bmT` (m, `I_T / vol`), `_2._1._2` = `bLinTot` (N m s/rad, linear roll damping).
  - `_2._2._1._1` = `bQuadTot` (N m s^2/rad^2, quadratic eddy + bilge-keel damping),
    `_2._2._1._2` = `bEqTot` (N m s/rad, equivalent linear damping at `phiRef`).
  - `_2._2._2._1` = `zetaRoll` (`bEqTot / (2 * sqrt(C_44 * I_44))`, critical roll damping fraction,
    excluding added-inertia `A_44` and wave radiation `B_W`),
    `_2._2._2._2` = `bE20` (N m s^2/rad^2, zero-speed bare-hull Ikeda eddy coefficient).

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `hull_vbs_roll_hydro_f64` | forward, `@grad` | Solves the variational B-spline net from `targets`, integrates clipped-section `vol`, `sWet` and `bmT`, and evaluates Kato/Ikeda/bilge-keel roll damping `(bLinTot, bQuadTot, bEqTot, zetaRoll, bE20)` with exact gradients back to `targets` and `phys`. |

## Pipeline

1. Build the B-spline fairing system `(sysX, sysY, sysZ, cProjW)` once using `hull_cad` (with keel
   row `v = 0` pinned to `y = 0`), and choose quadrature grids `NS >= 7`, `NG >= 9` (the repository's
   co-design workflow uses `NS = 7..21`, `NG = 9..17`).
2. Run `hull_vbs_roll_hydro_f64` forward at `bBk = 0` and at candidate `(bBk, lBk)` to inspect
   baseline `vol`, `bmT` and `zetaRoll`.
3. Optimize `targets` (for example bilge fullness and beam/draft distribution) and/or `(bBk, lBk)`
   with `run_grad` (`mode: 'fwd'` then `'bwd'`) using an augmented-Lagrangian penalty holding
   `(vol - vol_target)^2` and `max(0, gm_min - gmT)^2` while maximizing `zetaRoll` (or combining
   with wave-drag gradients from `hullwave_grad_2dof` via `hull_cad`).
4. Pass the optimized `targets` to `hull_vbs_solve_f64` and `hull_vbs_watertight_tris_f32` in
   `hull_cad` to view or export the closed hull mesh.

## Worked example

A 4 m × 1.2 m U-bilge barge (`T = 0.40` m, keel at `z = -0.40` m, sheer at `z = +0.20` m) on a
single cubic patch (`nu = nv = 4`, `N = NC = 16`). Using `sysX = sysY = sysZ = cProjW = I_16` and
`fairMat = 0` makes `controls = targets` directly without needing pre-assembled `hull_cad` matrices,
while still running the full linear solve, spline quadrature (`NS = 4`, `NG = 5`), waterline clipping
and Kato/Ikeda/bilge-keel roll model at `uFwd = 1.5` m/s and `phiRef = 0.175` rad (`10 deg`).

On the bare hull (`bBk = 0`, `lBk = 0`), displaced volume is `1.4295` m^3, wetted area is `6.228` m^2,
`BM_T = 0.3740` m, and bare viscous roll damping is `zetaRoll = 0.008826` (`0.88 %` of critical).
Adding a `4 cm` wide × `2.0 m` long bilge keel (`bBk = 0.04`, `lBk = 2.0`) leaves `vol`, `sWet` and
`BM_T` unchanged while raising `zetaRoll` nearly fourfold to `0.034148` (`3.41 %`), and `run_grad`
reports `d(zetaRoll)/d(bBk) = +0.918492` m^-1 (an extra `1 cm` of bilge-keel width adds `~0.92 %`
critical damping to first order).

```json lamp-example
[
  {"note": "16 x 16 identity matrix (row-major f64) used for sysX, sysY, sysZ and cProjW.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 256}, "save": {"eye16": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$eye16", "values": [
    1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 256}, "save": {"zero256": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"zero48": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"zero16": "id"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 16}, "save": {"pinY": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pinY", "values": [1,1,1,1, 0,0,0,0, 0,0,0,0, 0,0,0,0]}},

  {"note": "4x4 U-bilge starboard control/target net: rows j=0..3 from keel (y=0, z=-0.4) to sheer (y=0.6, z=+0.2).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"targets": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$targets", "values": [
    0.0, 0.00, -0.40,  1.25, 0.00, -0.40,  2.75, 0.00, -0.40,  4.0, 0.00, -0.40,
    0.0, 0.55, -0.38,  1.25, 0.55, -0.38,  2.75, 0.55, -0.38,  4.0, 0.55, -0.38,
    0.0, 0.60, -0.10,  1.25, 0.60, -0.10,  2.75, 0.60, -0.10,  4.0, 0.60, -0.10,
    0.0, 0.60,  0.20,  1.25, 0.60,  0.20,  2.75, 0.60,  0.20,  4.0, 0.60,  0.20]}},

  {"note": "Clamped cubic knots and NS = 4 x NG = 5 parametric quadrature grid.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 8}, "save": {"knots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$knots", "values": [0,0,0,0, 1,1,1,1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 4}, "save": {"uSamp": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$uSamp", "values": [0.125, 0.375, 0.625, 0.875]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 4}, "save": {"uSpans": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$uSpans", "values": [3, 3, 3, 3]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 4}, "save": {"duSamp": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$duSamp", "values": [0.25, 0.25, 0.25, 0.25]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 5}, "save": {"vSamp": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$vSamp", "values": [0.0, 0.25, 0.5, 0.75, 1.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 5}, "save": {"vSpans": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$vSpans", "values": [3, 3, 3, 3, 3]}},

  {"note": "Bare hull (bBk = 0, lBk = 0) at U = 1.5 m/s: zetaRoll = 0.008826.",
   "tool": "run_kernel",
   "arguments": {
     "bundle": "hull_roll_opt", "kernel": "hull_vbs_roll_hydro_f64",
     "inputs": {
       "sysX": "$eye16", "sysY": "$eye16", "sysZ": "$eye16",
       "fairMat": "$zero256", "cProjW": "$eye16",
       "targets": "$targets", "baseControls": "$zero48",
       "pinMaskX": "$zero16", "pinMaskY": "$pinY", "pinMaskZ": "$zero16",
       "pinShiftX": "$zero16", "pinShiftY": "$zero16", "pinShiftZ": "$zero16",
       "uKnots": "$knots", "vKnots": "$knots",
       "uSamp": "$uSamp", "uSpans": "$uSpans", "duSamp": "$duSamp",
       "vSamp": "$vSamp", "vSpans": "$vSpans", "nu": 4,
       "phys": [[[1025.0, 1.19e-6], [0.0, 1.5]], [[0.0, 0.05], [[0.0, 0.0], [0.175, 0.35]]]]}},
   "expect": {
     "faultBits": 0,
     "outputs.out._1._1": {"approx": 1.4294504, "rel": 1e-6},
     "outputs.out._1._2": {"approx": 6.2282292, "rel": 1e-6},
     "outputs.out._2._1._1": {"approx": 0.3740440, "rel": 1e-6},
     "outputs.out._2._2._2._1": {"approx": 0.00882585, "rel": 1e-5}}},

  {"note": "With 4 cm x 2.0 m bilge keels (bBk = 0.04, lBk = 2.0): zetaRoll jumps 3.87x to 0.034148.",
   "tool": "run_kernel",
   "arguments": {
     "bundle": "hull_roll_opt", "kernel": "hull_vbs_roll_hydro_f64",
     "inputs": {
       "sysX": "$eye16", "sysY": "$eye16", "sysZ": "$eye16",
       "fairMat": "$zero256", "cProjW": "$eye16",
       "targets": "$targets", "baseControls": "$zero48",
       "pinMaskX": "$zero16", "pinMaskY": "$pinY", "pinMaskZ": "$zero16",
       "pinShiftX": "$zero16", "pinShiftY": "$zero16", "pinShiftZ": "$zero16",
       "uKnots": "$knots", "vKnots": "$knots",
       "uSamp": "$uSamp", "uSpans": "$uSpans", "duSamp": "$duSamp",
       "vSamp": "$vSamp", "vSpans": "$vSpans", "nu": 4,
       "phys": [[[1025.0, 1.19e-6], [0.0, 1.5]], [[0.0, 0.05], [[0.04, 2.0], [0.175, 0.35]]]]}},
   "expect": {
     "faultBits": 0,
     "outputs.out._1._1": {"approx": 1.4294504, "rel": 1e-6},
     "outputs.out._2._2._2._1": {"approx": 0.0341482, "rel": 1e-5}}},

  {"note": "@grad sensitivity of zetaRoll wrt bilge-keel width bBk and hull targets.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"gTargets": "id"}},
  {"tool": "run_grad",
   "arguments": {
     "bundle": "hull_roll_opt", "kernel": "hull_vbs_roll_hydro_f64",
     "inputs": {
       "sysX": "$eye16", "sysY": "$eye16", "sysZ": "$eye16",
       "fairMat": "$zero256", "cProjW": "$eye16",
       "targets": "$targets", "baseControls": "$zero48",
       "pinMaskX": "$zero16", "pinMaskY": "$pinY", "pinMaskZ": "$zero16",
       "pinShiftX": "$zero16", "pinShiftY": "$zero16", "pinShiftZ": "$zero16",
       "uKnots": "$knots", "vKnots": "$knots",
       "uSamp": "$uSamp", "uSpans": "$uSpans", "duSamp": "$duSamp",
       "vSamp": "$vSamp", "vSpans": "$vSpans", "nu": 4,
       "phys": [[[1025.0, 1.19e-6], [0.0, 1.5]], [[0.0, 0.05], [[0.04, 2.0], [0.175, 0.35]]]]},
     "cotangents": {"dOut": [[0.0, 0.0], [[0.0, 0.0], [[0.0, 0.0], [1.0, 0.0]]]]},
     "grad_out": {"out_targets": "$gTargets"}},
   "expect": {
     "faultBits": 0,
     "gradOutputs.out_phys._2._2._1._1": {"approx": 0.9184920, "rel": 1e-5}}}
]
```

## Viewing results

- **Hull surface:** solve for `controls` with `hull_vbs_solve_f64` and tessellate with
  `hull_vbs_watertight_tris_f32` in `hull_cad`, then call `open_view_mesh` before and after roll
  optimization.
- **Optimization & trade-off curves:** stream `zetaRoll`, `vol` and `bmT` across iterations with
  `append_plot_points`, or sweep `uFwd` / `phiRef` / `bBk` in `run_batch` and plot with
  `open_view_plot`.

## Pitfalls

- **Wave radiation damping `B_W` is excluded on purpose.** `bLinTot` and `zetaRoll` measure viscous
  skin-friction, eddy, lift and bilge-keel damping only. Add potential-flow wave radiation from
  `hullwave` or `seakeeping_strip` when predicting resonant beam-sea roll amplitudes, and never add
  `bLinTot` / `bQuadTot` on top of a viscous VOF solver (`seakeeping`, `interfoam`) that already
  resolves bilge vortices.
- **Sign of `og`.** `z_CG = zWl - og`, so positive `og` puts CG **below** the waterline. Passing a
  positive `z_CG` above the waterline without negating `og` inflates `GM_T` (`z_CB + BM_T - z_CG`)
  and misplaces the bilge-keel lever arm.
- **`v` must run keel-to-sheer (`v = 0` at keel, `v = 1` at deck).** Local sectional draft is read
  from `zWl - z(u, v = 0)`; reversing `v` reports zero draft (`1e-4` floor) and meaningless damping.
- **Unconstrained optimization thins displacement or flares the bilge.** Maximizing `zetaRoll` alone
  shrinks `C_44 * I_44` in the denominator unless `vol` is held to `vol_target` and `GM_T` (`z_CB +
  bmT - z_CG`) is kept above a stability floor.
- **Pre-allocate `out_targets` (`3 * NC` `f64`) in `grad_out`.** Without it, `run_grad` returns a
  `Vec3` struct buffer that `read_buffer` and `step_optimizer` reject.
