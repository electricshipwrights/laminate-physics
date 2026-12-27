---
title: Kochin Wave Resistance and Kelvin Wake
category: Hydrodynamics & Potential Flow
summary: Far-field wave resistance of a body described by source and doublet panels of known strength (Michell thin-ship theory when the sources are -U n_x), its wave spectrum, and the Kelvin wave pattern behind it.
---

# Kochin Wave Resistance and Kelvin Wake (`kochin`)

Takes a set of panels whose source and doublet strengths are already known, sums them into the
Kochin function (the amplitude of the wave the body sends in each direction), and integrates that
over all directions to get the steady wave resistance (Havelock's formula). The same spectrum gives
the wave elevation anywhere behind the body. One resistance evaluation of a few hundred panels takes
milliseconds, so it suits speed sweeps and quick comparisons of slender hulls.

It does not solve for the flow. The strengths are inputs: for a slender hull use the thin-ship
(Michell) value `-U * area * n_x` per panel. For hulls that are not slender, or when sinkage, trim
or nonlinear waves matter, use `hullwave`.

`kochin` or `kochin_ad`: both compute the same resistance (they share the code). Use `kochin` when
you want the spectrum or the wave pattern, or already have packed panels. Use `kochin_ad` when you
have a quad mesh and want resistance from it in one call, or want the gradient of resistance with
respect to the mesh vertices for shape optimisation.

## Conventions

- **Axes and units.** The water flows past the body toward `+x`: the bow is the low-`x` end and the
  waves trail toward `+x`. `y` is transverse, `z` is up, and the undisturbed free surface is `z = 0`.
  Use SI units (m, m/s, kg/m^3): resistance comes back in N and wave elevation in m. All `f64`.
- **Speed.** `nu = g / U^2` (1/m). The transverse waves have wavelength `2*pi/nu`.
- **Wave modes.** A mode is labelled by `sigma >= 0` (unit m^-1/2), with `kappa = nu + sigma^2`,
  `kx = sqrt(nu * kappa)` and `ky = sigma * sqrt(kappa)`. In terms of the wave direction `theta`
  measured from the `x` axis, `sigma = sqrt(nu) * tan(theta)`: `sigma = 0` is the transverse wave,
  large `sigma` the short diverging waves. Each mode carries two amplitudes, `B+` for `+ky` and
  `B-` for `-ky`.
- **Mode nodes.** `sigmaNodes` (`k3`) is `M` values of `sigma`. `sigmaWeights` (`k4`, `k5`) is `M`
  pairs `(sigma, weight)`, 2 `f64` each, where the weights are those of the rule that integrates over
  `sigma` (for a midpoint rule, every weight is the node spacing). See Pitfalls for how many.
- **Quads (`quads` in `k1`).** 12 `f64` per panel: corners `p0, p1, p2, p3`, each `x, y, z`, in
  order around the panel, counter-clockwise when seen from the water. Then
  `c = (p2 - p0) x (p3 - p1)` has length `2 * area` and points out of the hull, so
  `area * n = c / 2`.
- **Gauss grid (`glGrid` in `k1`).** 9 objects `{"xi", "eta", "w"}`: the 3x3 Gauss-Legendre rule on
  the square `[-1, 1]^2`. Use `xi` as the outer loop and `eta` as the inner loop over
  `(-s, 0, s)` with `s = sqrt(3/5) = 0.7745966692`, and `w` the product of two of
  `(5/9, 8/9, 5/9)`. `xi` runs from edge `p0-p3` to edge `p1-p2`, `eta` from edge `p0-p1` to edge
  `p3-p2`.
- **Samples (`k1` output).** 36 `f64` per panel: 9 times `(x, y, z, w)` in grid order. `z` is
  `min(z - surfaceZ, 0)`: height relative to the free surface, with anything above the surface
  moved onto it. The weights of one panel sum to 1; the panel area goes into the coefficients.
- **Body panels (`bodyPanels`).** 41 `f64` per panel: `aSig, aMuNx, aMuNy, aMuNz, trMask`, then
  the panel's 36 sample values.
  - `aSig` is the source strength integrated over the panel, a volume flux in m^3/s. Thin-ship
    value: `aSig = -U * area * n_x`, positive on bow panels that face upstream.
  - `aMuNx, aMuNy, aMuNz` are doublet strength times `area * n` (m^4/s). Zero for a bare hull.
  - `trMask` is 1 for a transom panel, 0 otherwise.
- **Transom closure.** For panels with `trMask > 0.5` the source term is multiplied by
  `trWeight * 3 * (sin(b) - b * cos(b)) / b^3` and delayed in phase by `b`, where
  `b = kx * hollowLen / 2`. That is the panel's source spread with a parabolic profile over a length
  `hollowLen` downstream of it. `trWeight = 0` removes the transom sources; `trWeight = 1` with
  `hollowLen = 0` treats them as ordinary panels. Without transom panels both values are ignored.
  The repo's validation driver uses `hollowLen = 0.3 * 2*pi/nu` and raises `trWeight` smoothly
  from 0 to 1 as `U / sqrt(g * transom depth)` goes from 2 to 3.5.
- **Wake segments (`wakeSegs`).** 8 `f64` per segment: `pa` (`x, y, z`), `pb` (`x, y, z`), then
  `gNy, gNz`. A segment is a straight piece of the trailing edge of a lifting surface, and
  `(gNy, gNz)` is circulation times segment length times the unit normal to the segment in the
  `y-z` plane (m^3/s). With no lifting surfaces pass one all-zero segment.
- **Value inputs.** `params` in `k3` is `{"x": nu, "y": trWeight, "z": hollowLen}`. `waveParams` in
  `k4` is `{"_1": {"x": U, "y": rho, "z": g}, "_2": {"trWeight", "hollowLen", "ySym"}}`.
  `wakeParams` in `k5` is `{"_1": {"re": U, "im": g}, "_2": {"kCap", "xSrcMean", "ySym"}}`.
  `waveK` in `k2` is `{"x": kx, "y": ky, "z": kappa}`.
- **Symmetry (`ySym`).** With `ySym = true`, give only the `y >= 0` half of a body that is symmetric
  about `y = 0`; the kernel adds the mirror image. With `ySym = false`, give every panel. `k3` has
  no flag: it returns the spectrum of exactly the panels it was given, and `k5` adds the mirror
  image when its own `ySym` is true.
- **Spectrum (`k3` output, `k5` input).** 4 `f64` per mode: `B+ re, B+ im, B- re, B- im`. A single
  source of strength `a` at `(x, y, z)` gives `B+- = a * exp(kappa * z - i * (kx * x +- ky * y))`.
- **Wake points (`xyPoints` in `k5`).** 2 `f64` per point, `x, y`. The result is one elevation per
  point.
- **Wake filter and envelope (`k5`).** Each mode is multiplied by `exp(-(kappa / kCap)^4)`, which
  removes waves much shorter than `2*pi/kCap`; `kCap = 1e6` turns the filter off. The field is
  multiplied by `1 / (1 + exp(-4 * (x - xSrcMean)))`, which removes the waves upstream of
  `xSrcMean`; set it to the `x` of the middle of the body.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `k1_quad_gauss9` | prepare, `@grad` | Nine quadrature samples `(x, y, z, w)` on each quad panel, clamped to the free surface at `surfaceZ`. These are the last 36 values of each body panel. |
| `k4_wave_resistance` | resistance, `@grad` | Wave resistance in N of the body panels and wake segments at speed `U`, water density `rho`, gravity `g`, integrated over the modes in `sigmaWeights`. |
| `k3_kochin_spectrum` | spectrum, `@grad` | The amplitudes `(B+, B-)` of every mode in `sigmaNodes`. Needed for `k5`, and useful for seeing which wave directions carry the resistance. |
| `k5_kelvin_wake` | wave pattern, `@grad` | Far-field wave elevation in m at each point of `xyPoints`, from a spectrum and the `sigmaWeights` it was computed at. |
| `k2_hollow_and_segment` | diagnostic, `@grad` | The two per-mode building blocks for one mode `waveK`. `_1` is the transom transfer for `hollowLen` as `{re: amplitude factor, im: phase}`; `_2` is the mean over the segment `pa`-`pb` of `exp(kappa * z - i * (kx * x +- ky * y))` as `{p, m}`. Not needed for a resistance calculation. |

## Pipeline

1. Panel the wetted surface with quads whose normals point into the water. For a symmetric hull
   panel the `y >= 0` half only and set `ySym = true` later. Write the corners into `quads`.
2. Run `k1_quad_gauss9` with a pre-allocated `f64` output of length `36 * P`, and read it back.
3. For each panel compute `aSig` (and doublet terms if any) and write `bodyPanels`: 5 coefficients
   then that panel's 36 samples.
   Shortcut: if the `kochin_ad` bundle is loaded, its `ad0_prep_panels` does steps 2 and 3 on the
   GPU from the quads plus four numbers per panel, and its output buffer can be passed directly as
   `bodyPanels` here.
4. Choose the modes and write `sigmaWeights` (and `sigmaNodes` for `k3`).
5. `k4_wave_resistance` gives the resistance. For a speed sweep, put one call per speed in a single
   `run_batch`. Thin-ship strengths scale with `U` and resistance with strength squared, so you can
   pack the panels once for `U = 1` and multiply each result by `U^2`.
6. For the wave pattern run `k3_kochin_spectrum` with `nu = g / U^2`, then `k5_kelvin_wake` with the
   same nodes on a grid of points.
7. Every kernel is `@grad`. `run_grad` on `k4_wave_resistance` returns the gradient of resistance
   with respect to `bodyPanels` in the same 41-per-panel layout (pass a flat `f64` buffer as
   `grad_out: {"out_bodyPanels": id}` to read it). For gradients with respect to mesh vertices use
   `kochin_ad`.

## Worked example

A single small panel deep under the surface behaves like a point source, for which the wave
resistance has a closed form. The panel is a 0.1 m square facing upstream, 1 m down, in a stream of
`U = 4` m/s (`nu = 9.81 / 16 = 0.613125`), so its thin-ship strength is
`Q = 4 * 0.01 = 0.04` m^3/s. A point source `Q` at depth `h` has
`R = rho * Q^2 * nu^2 / (4*pi) * exp(-nu*h) * (K0(nu*h) + K1(nu*h))` (`K0`, `K1` are modified
Bessel functions), which is 0.052516 N here; the finite panel adds 0.05%. The spectrum of a source
at `x = y = 0` is `Q * exp(kappa * z)` for both signs: `0.04 * exp(-0.621914) = 0.021477` at the
first node. On the track behind a point source the far-field wave is
`(Q / U) * sqrt(2 * nu / (pi * x)) * exp(-nu * h) * cos(nu * x + pi/4)`, which has a crest of
`7.72e-4` m at `x = 19.2146` and a trough of `-6.86e-4` m half a wavelength later; the kernel is
within 1% of both. Resistance is quadratic in strength, so `d(R)/d(aSig) = 2 * R / Q = 2.626`.

Sixteen midpoint nodes on `sigma` from 0 to 3 are enough here because the source is deep: its
spectrum falls off as `exp(-sigma^2)`. A hull that pierces the surface needs far more (see
Pitfalls).

The steps follow the pipeline: samples from `k1`, read back and packed by hand into the body panel,
then resistance, spectrum and wave elevation. The last steps take the gradient of resistance with
`run_grad` and call `k2` once.

```json lamp-example
[
  {"note": "One 0.1 m square panel in the plane x = 0, 1 m down, normal facing -x (upstream).",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 12}, "save": {"quads": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$quads", "values": [0, -0.05, -1.05, 0, -0.05, -0.95,
    0, 0.05, -0.95, 0, 0.05, -1.05]}},
  {"note": "k1 returns structs. A flat f64 buffer of 36 per panel passed through out is readable.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 36}, "save": {"q9": "id"}},
  {"tool": "run_kernel", "arguments": {"bundle": "kochin", "kernel": "k1_quad_gauss9",
    "inputs": {"quads": "$quads", "glGrid": [{"xi": -0.7745966692, "eta": -0.7745966692,
    "w": 0.3086419753}, {"xi": -0.7745966692, "eta": 0.0, "w": 0.4938271605}, {"xi": -0.7745966692,
    "eta": 0.7745966692, "w": 0.3086419753}, {"xi": 0.0, "eta": -0.7745966692, "w": 0.4938271605},
    {"xi": 0.0, "eta": 0.0, "w": 0.7901234568}, {"xi": 0.0, "eta": 0.7745966692, "w": 0.4938271605},
    {"xi": 0.7745966692, "eta": -0.7745966692, "w": 0.3086419753}, {"xi": 0.7745966692, "eta": 0.0,
    "w": 0.4938271605}, {"xi": 0.7745966692, "eta": 0.7745966692, "w": 0.3086419753}],
    "surfaceZ": 0.0}, "out": {"out": "$q9"}}},
  {"note": "Sample 0 is (0, -0.0387, -1.0387, 25/324); sample 4 is the centre, weight 64/324.",
    "tool": "read_buffer", "arguments": {"id": "$q9"}, "expect": {"values.2": {"approx": -1.0387298,
    "rel": 1e-06}, "values.3": {"approx": 0.0771605, "rel": 1e-05}, "values.17": {"approx": 0.0,
    "abs": 1e-12}, "values.18": {"approx": -1.0, "rel": 1e-09}, "values.19": {"approx": 0.1975309,
    "rel": 1e-05}}},
  {"note": "Body panel: aSig = 0.04, no doublet, trMask = 0, then the 36 values read from q9.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 41}, "save": {"body": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$body", "values": [0.04, 0, 0, 0, 0, 0.0,
    -0.0387298335, -1.0387298335, 0.0771604938, 0.0, 0.0, -1.0387298335, 0.1234567901, 0.0,
    0.0387298335, -1.0387298335, 0.0771604938, 0.0, -0.0387298335, -1.0, 0.1234567901, 0.0, 0.0, -1.0,
    0.1975308642, 0.0, 0.0387298335, -1.0, 0.1234567901, 0.0, -0.0387298335, -0.9612701665,
    0.0771604938, 0.0, 0.0, -0.9612701665, 0.1234567901, 0.0, 0.0387298335, -0.9612701665,
    0.0771604938]}},
  {"note": "One all-zero wake segment (8 f64, already zero): no lifting wake.", "tool": "alloc_buffer",
    "arguments": {"dtype": "f64", "length": 8}, "save": {"wake": "id"}},
  {"note": "16 midpoint nodes on sigma in [0, 3]: pairs (sigma, weight) with weight = 0.1875.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 32}, "save": {"sw": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sw", "values": [0.09375, 0.1875, 0.28125, 0.1875,
    0.46875, 0.1875, 0.65625, 0.1875, 0.84375, 0.1875, 1.03125, 0.1875, 1.21875, 0.1875, 1.40625,
    0.1875, 1.59375, 0.1875, 1.78125, 0.1875, 1.96875, 0.1875, 2.15625, 0.1875, 2.34375, 0.1875,
    2.53125, 0.1875, 2.71875, 0.1875, 2.90625, 0.1875]}},
  {"note": "Wave resistance in N at U = 4 m/s in fresh water. Matches the point-source closed form.",
    "tool": "run_kernel", "arguments": {"bundle": "kochin", "kernel": "k4_wave_resistance",
    "inputs": {"bodyPanels": "$body", "wakeSegs": "$wake", "waveParams": {"_1": {"x": 4.0, "y": 1000.0,
    "z": 9.81}, "_2": {"trWeight": 0.0, "hollowLen": 0.0, "ySym": false}}, "sigmaWeights": "$sw"}},
    "expect": {"outputs.out": {"approx": 0.052516, "rel": 0.002}, "faultBits": 0}},
  {"note": "k3 takes the sigma nodes alone.", "tool": "alloc_buffer", "arguments": {"dtype": "f64",
    "length": 16}, "save": {"sn": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$sn", "values": [0.09375, 0.28125, 0.46875, 0.65625,
    0.84375, 1.03125, 1.21875, 1.40625, 1.59375, 1.78125, 1.96875, 2.15625, 2.34375, 2.53125, 2.71875,
    2.90625]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 64}, "save": {"spec": "id"}},
  {"note": "Spectrum at the same nodes. params = (nu, trWeight, hollowLen) with nu = g / U^2.",
    "tool": "run_kernel", "arguments": {"bundle": "kochin", "kernel": "k3_kochin_spectrum",
    "inputs": {"bodyPanels": "$body", "wakeSegs": "$wake", "params": {"x": 0.613125, "y": 0.0,
    "z": 0.0}, "sigmaNodes": "$sn"}, "out": {"out": "$spec"}}},
  {"note": "Mode 0 as (B+ re, B+ im, B- re, B- im): both real and equal to aSig * exp(kappa * z).",
    "tool": "read_buffer", "arguments": {"id": "$spec", "count": 4},
    "expect": {"values.0": {"approx": 0.021477, "rel": 0.001}, "values.1": {"approx": 0.0,
    "abs": 1e-12}, "values.2": {"approx": 0.021477, "rel": 0.001}}},
  {"note": "Points (x, y): a crest and the next trough behind the source, and one point upstream.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"xy": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$xy", "values": [19.214634, 0.0, 24.3385364, 0.0,
    -10.0, 0.0]}},
  {"note": "Wave elevation in m. The output is plain f64, so the auto-allocated buffer is readable.",
    "tool": "run_kernel", "arguments": {"bundle": "kochin", "kernel": "k5_kelvin_wake",
    "inputs": {"spectrum": "$spec", "sigmaWeights": "$sw", "wakeParams": {"_1": {"re": 4.0,
    "im": 9.81}, "_2": {"kCap": 1000000.0, "xSrcMean": 0.0, "ySym": false}}, "xyPoints": "$xy"}},
    "save": {"zeta": "outputs.out"}},
  {"note": "Crest and trough match the far-field transverse wave to 1%; upstream is flat.",
    "tool": "read_buffer", "arguments": {"id": "$zeta"}, "expect": {"values.0": {"approx": 0.000772,
    "rel": 0.02}, "values.1": {"approx": -0.000686, "rel": 0.02}, "values.2": {"approx": 0.0,
    "abs": 1e-12}}},
  {"note": "Gradient of resistance with respect to the body panel buffer, same 41-per-panel layout.",
    "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 41}, "save": {"gBody": "id"}},
  {"tool": "run_grad", "arguments": {"bundle": "kochin", "kernel": "k4_wave_resistance",
    "inputs": {"bodyPanels": "$body", "wakeSegs": "$wake", "waveParams": {"_1": {"x": 4.0, "y": 1000.0,
    "z": 9.81}, "_2": {"trWeight": 0.0, "hollowLen": 0.0, "ySym": false}}, "sigmaWeights": "$sw"},
    "grad_out": {"out_bodyPanels": "$gBody"}}},
  {"note": "d(R)/d(aSig) = 2 R / aSig, because resistance is quadratic in source strength.",
    "tool": "read_buffer", "arguments": {"id": "$gBody", "count": 5},
    "expect": {"values.0": {"approx": 2.6258, "rel": 0.002}}},
  {"note": "Transom transfer for b = kx * hollowLen / 2 = 1, and the mean of exp(kappa * z) from z = -1 to 0.",
    "tool": "run_kernel", "arguments": {"bundle": "kochin", "kernel": "k2_hollow_and_segment",
    "inputs": {"pa": {"x": 0.0, "y": 0.0, "z": -1.0}, "pb": {"x": 0.0, "y": 0.0, "z": 0.0},
    "waveK": {"x": 1.0, "y": 0.5, "z": 1.0}, "hollowLen": 2.0}},
    "expect": {"outputs.out._1.re": {"approx": 0.903506, "rel": 1e-06},
    "outputs.out._1.im": {"approx": -1.0, "rel": 1e-09}, "outputs.out._2.p.re": {"approx": 0.6321206,
    "rel": 1e-06}, "outputs.out._2.p.im": {"approx": 0.0, "abs": 1e-12}}}
]
```

## Viewing results

- Wave pattern: lay `xyPoints` out as an `nx` by `ny` grid with `x` varying fastest (point index
  `iy * nx + ix`), run `k5_kelvin_wake`, then
  `open_view_field(buffer=<elevation>, dims=[nx, ny], mode='slice2d', colormap='coolwarm')`.
  `mode='heightfield3d'` shows the same field as a raised surface. The waves stay inside a wedge
  of half-angle 19.5 degrees behind the body, so a grid that reaches a distance `d` downstream
  needs a half-width of about `0.35 * d`.
- Resistance curve: run `k4_wave_resistance` at several speeds in one `run_batch` and call
  `open_view_plot(series=[{name: 'R_W', x: <speeds>, y: <results>}], x_label='U (m/s)', y_label='R_W (N)')`.
- This bundle has no geometry to view.

## Pitfalls

- **Strengths are inputs.** The kernels return the waves of whatever strengths you give them. The
  thin-ship value `-U * area * n_x` is good for slender hulls: a Wigley hull 10 m long, 0.2 m beam,
  0.625 m draft at 3.5 m/s, with 672 panels on the half hull, gives 4.804 N against 4.815 N from
  Michell's integral.
- **`ySym = true` with a full hull** counts every panel twice and returns four times the
  resistance. Give half the hull, or set `ySym = false`.
- **Too few modes, or too short a range.** The result is silently low. A surface-piercing hull has
  panels near `z = 0` whose spectrum decays slowly with `sigma`: for the Wigley hull above, nodes up
  to `sigma = 4` lose 1.1% of the resistance, up to 7 lose 0.1%. The node spacing must also resolve
  the phase `kx * x + ky * y` across the body: about 100 midpoint nodes are enough for that 10 m
  hull. Increase the range and the count until the result stops changing.
- **Wave pattern needs finer nodes than resistance.** In `k5` the phase is taken at the field point.
  Between neighbouring nodes it changes by up to `(|x| * sqrt(nu) + 2 * |y| * sigma) * d_sigma`;
  keep that below about 2 rad at the farthest point, for every `sigma` where the spectrum is not
  negligible. Coarser spacing gives wrong elevations far downstream and stripes outside the wedge,
  with no warning. The 16 nodes of the example are right at `x = 20` but give half the true
  elevation at `x = 60`.
- **`k5` is the far field only.** It leaves out the local disturbance near the body, so elevations
  within about one wavelength `2*pi/nu` of the sources are not the full answer.
- **Mismatched inputs to `k5`.** The spectrum must come from `k3` at the same nodes, in the same
  order, and with `nu = g / U^2` for the same `U` and `g` given to `k5`. Nothing checks this.
- **Samples above the surface.** A sample with `z > 0` grows as `exp(kappa * z)` and gives a huge
  resistance with `faultBits` 0. Always take samples from `k1_quad_gauss9` (or `ad0_prep_panels`),
  which clamp them, and set `surfaceZ` to the waterline height of your mesh.
- **Panels above the waterline are not ignored.** `k1_quad_gauss9` moves them onto the surface,
  where they radiate strongly (a 0.1 m panel just above the surface gave 4.7 times the resistance of
  the same panel just below it). Panel only the wetted surface.
- **Struct outputs cannot be read.** `k1_quad_gauss9` and `k3_kochin_spectrum` return struct
  buffers that `read_buffer` and `buffer_stats` reject. Pass your own flat `f64` buffers (`36 * P`
  and `4 * M`) through `out`. The auto-allocated buffers can still be passed on to other kernels.
- **`U = 0`** returns a meaningless number with `faultBits` 1.
