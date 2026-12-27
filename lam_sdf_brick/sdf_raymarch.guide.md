---
title: SDF Brick Raymarch Renderer
category: SDF & Rendering
summary: Renders a two-level SDF brick (hull, optional foils, water surface) to an RGB image, with shaded, cut-cell, cutaway, zebra, brick-diagnostic and adjoint-sensitivity modes; drives Lam Studio 3D views.
---

# SDF Brick Raymarch Renderer (`sdf_raymarch`)

Draws the body stored in a two-level SDF brick by marching one camera ray per pixel until the
signed distance reaches zero, and returns an RGB image. It is the way to look at a brick: a shaded
hull, the cut cells a CFD grid of a given spacing would see, a cutaway slice of the distance field,
the brick's own fine and coarse levels, or a gradient from an `@grad` solver painted on the surface.
It computes no physics. In Lam Studio the kernels are normally bound to a window with
`open_view_kernel`, which calls them every frame with the window's size and camera; they can also be
called once through `run_kernel` to get pixels in a buffer.

Bricks come from `sdf_mesh_bake`, `provide_from_file(..., provides='sdf_brick')` or
`load_sdf_brick`. To view a triangle mesh without baking it, use `open_view_mesh`.

## Conventions

- **Axes and units.** World `z` is up. Lengths are in the brick's unit (metres for the hull
  solvers). Everything is `f32`.
- **Brick inputs.** `pool`, `slots`, `coarse`, `dims` and `geom` are the buffers and the
  `brickDims` / `brickGeom` values described in the `sdf_mesh_bake` guide. `pool` and `coarse` must
  be `f32`; copy an `f64` brick to `f32` buffers first.
- **`pose`** places the brick in the world:
  `{"cg": {x, y, z}, "pivot": {x, y, z}, "quat": {"wx": {"re": w, "im": x}, "yz": {"re": y,
  "im": z}}, "demihullOffset": d}`. The brick point `pivot` is drawn at world point `cg`, and
  `(w, x, y, z)` is the unit quaternion that rotates brick axes into world axes. Identity is all
  zeros with `w = 1`. With a `symAxis = 1` half brick, `demihullOffset > 0` draws two hulls centred
  on `y = +d` and `y = -d`; with `symAxis = -1` it is ignored.
- **Image.** The output holds `N` pixels of 3 `f32` (red, green, blue). `N` must equal
  `rcfg.width * rcfg.height` and is never inferred: pass it in the `dims` argument of `run_kernel`
  (not to be confused with the brick `dims` input). Pixel `(px, py)` is element `py * width + px`;
  `py = 0` is the top row and `px = 0` the left column.
- **`rcfg` (render settings)**, by field:
  - `width`, `height`: image size in pixels.
  - `mode`: what to draw, see the list below.
  - `eye`, `lookAt`: camera position and the point it looks at, in world coordinates. `upHint`:
    the world direction that should appear up; use `(0, 0, 1)`.
  - `tanHalfFov`: tangent of half the vertical field of view. 0.42 gives 46 degrees.
  - `boxMin`, `boxMax`: the world-space box that rays are marched through. Geometry outside it is
    not drawn. Use the brick's fine-grid bounds, moved with the pose.
  - `dx`, `epsSdf`: cell size and smoothing half-width of the CFD grid to preview in modes 1 and 2.
    Cells are cubes of side `dx` counted from `boxMin`.
  - `sliceNormal`, `sliceOffset`: the world plane `dot(p, sliceNormal) = sliceOffset` used by modes
    1 and 2.
  - `sceneScale`: the largest dimension of the scene. Line widths, hit tolerances and shadows scale
    with it.
  - `fineBand`: farther than this from the surface the marcher reads only `coarse`, which is
    faster. Use the band the brick was baked with (`3.5 *` fine spacing in the `sdf_mesh_bake`
    recipe, or the `fineBand` returned with a loaded brick), or 0 to always read the fine level
    where it exists.
  - `jitterX`, `jitterY`: position of the ray inside its pixel, 0 to 1. 0.5 is the pixel centre.
  - `showWater`: draw a water surface at world `z = 0` (or the wave field, below) under an outdoor
    sky. `showFloor`, `floorZ`: when `showWater` is false, draw a floor at world `z = floorZ`.
  - `showLines`, `lineSpacing`: draw drafting lines on the hull: stations every `lineSpacing` along
    `x`, buttock lines and waterlines every `lineSpacing / 4` along `y` and `z`.
  - `adjScale`: mode 5 colour range; the colour saturates where `|gradient| = adjScale`.
  - `outputLinear`: `true` returns linear light, which is what a Lam Studio view expects because it
    tone-maps the image itself. `false` returns display-ready sRGB values in 0 to 1.
- **Modes.**
  - 0: shaded hull. Paint is ivory above `z = 0` of the brick, navy below it, with a red stripe at
    that waterline.
  - 1: as mode 0, but on the side of the slice plane where `dot(p, sliceNormal) >= sliceOffset`
    the hull is replaced by its cut cells: the `dx` cubes whose solid fraction lies between 0.06
    and 0.94, coloured by that fraction.
  - 2: cutaway. The part with `dot(p, sliceNormal) < sliceOffset` is removed and the slice plane is
    drawn with contours of the distance field and the `epsSdf` band around the surface.
  - 3: zebra stripes reflected in the surface, for judging fairness.
  - 4: brick diagnostics. Green where the fine level is read and indigo where `coarse` is, dark
    lines on block boundaries, yellow to red where the gradient length of the field departs from 1.
  - 5: adjoint heat-map of `dPool` and `dCoarse` on the surface: red where the gradient is
    positive, blue where it is negative.
- **`dPool`, `dCoarse`** (`render_two_level_sdf` only): gradients of an objective with respect to
  `pool` and `coarse`, in the same layouts, as `f32`. They are used only in mode 5 and only when at
  least as long as `pool` and `coarse`. Otherwise pass any 1-element `f32` buffer.
- **`waveEta`, `wcfg`** (wave field): `waveEta` holds `nx * ny` free-surface heights in metres,
  point `(ix, iy)` at index `ix * ny + iy` and at world `(originX + ix * dx, originY + iy * dy)`.
  `maxAmp` must be at least the largest `|height|`; `ampScale` exaggerates heights for display;
  `symY = true` mirrors the field about `y = originY`. It is drawn only when `wcfg.active` and
  `rcfg.showWater` are both true; outside the field the water is flat at `z = 0`. When unused,
  pass a 1-element buffer and `active: false`.
- **`foils`** (`render_two_level_craft`): exactly 4 entries. An entry with `active: false` is
  ignored and may be all zeros. An active entry is a wing or strut with an H105 section, fixed to
  the body and moving with `pose`:
  - `section`: shape at unit chord. `thickness` (0.126 for the standard section), `xThickness`
    (chordwise position of maximum thickness, 0.379), `camber` (0.0168, positive bulges toward
    foil `+z`), `xCamber` (0.646). The other fields are optional overrides, each used only when its
    `has*` flag is 1; leave them and the flags at 0.
  - `planform`: `spanMin`, `spanMax` (span positions of root and tip, m), `chordRoot`, `chordTip`
    (m), `sweepTip` (how far aft the tip leading edge sits, m), `dihedralTip` (how far the tip
    rises, m), `twistRoot`, `twistTip` (rad, positive raises the leading edge, about the quarter
    chord), `dThicknessTip`, `dCamberTip` (change of section thickness and camber at the tip),
    `tipRadius` (m), `capMin` (close the root end; set `false` for a wing mirrored at its root).
  - `mountOrigin`: position of the root leading edge in brick coordinates. `mountQuat`: rotates
    foil axes (`x` from leading to trailing edge, `y` along the span, `z` toward the upper surface)
    into brick axes, same field layout as `pose.quat`. Identity is a wing extending toward `+y`;
    `(0.7071, -0.7071, 0, 0)` is a strut hanging down toward `-z`.
  - `symAxis = 1`, `symValue = 0` adds the mirror image across `y = 0`; `-1` for none. `demiOff`
    then centres the pair on `y = +demiOff` and again on `y = -demiOff`.
  - `csgOp`: 0 joins the foil to the hull (union), 1 joins it with a blend of radius `smoothK`.
    2 and 3 subtract it from the hull and 4 and 5 keep only the overlap, sharp and blended.
- **`atlas`, `comps`** (`render_sdf_craft`): `atlas` is up to 4 dense padded grids stored one after
  another (each the output of `sdf_brick_pad_linear_f32`). `comps` has exactly 4 entries:
  `atlasOffset` (index of the grid's first value), `nx`, `ny`, `nz` (unpadded node counts),
  `symAxis`, `geom` `{origin, spacing, symValue}`, `localOffset` (shift of the part in craft
  coordinates), `demiOff`, `csgOp` and `smoothK` as for foils, and `active`. Entry 0 is the base
  part. `cg` and `quat` place the craft as `pose` does, with no pivot.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `render_two_level_sdf` | render | Image of one two-level brick. All six modes. The only kernel that takes the adjoint buffers `dPool`, `dCoarse`. |
| `render_two_level_craft` | optional | Same brick with up to 4 analytic foils or struts attached (`foils`). Modes 0, 2, 3 and 4; mode 1 draws as mode 0. With all foils inactive the picture matches `render_two_level_sdf`. |
| `render_sdf_craft` | optional | Image of a craft given as up to 4 dense single-level grids combined by CSG (`atlas`, `comps`). Modes 0 to 4. Bricks from `sdf_mesh_bake` are two-level; use the other two kernels for them. |

## Pipeline

1. Get a brick: `pool`, `slots`, `coarse`, `dims`, `geom`. `load_sdf_brick` and
   `provide_from_file` also return `bodyMin`, `bodyMax`, `center`, `sceneScale`, `fineBand` and
   three 1-element placeholder buffers `dPool`, `dCoarse`, `waveEta`.
2. Fill `rcfg`: `boxMin`/`boxMax` from the brick bounds, `sceneScale` from its largest span, `dx`
   and `epsSdf` from the CFD grid you plan to use (or the fine spacing and 1.7 times it), `mode`.
3. To look at it, call `open_view_kernel` as shown under Viewing results, then `snapshot`.
4. To get pixels in a buffer, allocate `f32` of length `3 * width * height`, call `run_kernel`
   with `dims: {"N": width * height}` and `out: {"out": <buffer>}`, and read it back.
5. To show a solver's result, update what the view is bound to: a new `pose` for a moving body,
   `waveEta` and `wcfg` for a free surface, `dPool`/`dCoarse` and `mode: 5` for a gradient.

## Worked example

The box from the `sdf_mesh_bake` guide (1 x 0.5 x 0.5, centred on the origin) is baked and rendered
at 8 x 6 pixels from `(0, -3, 0)` looking at the origin. Each expected value follows from the
camera geometry:

- A ray through pixel `(px, py)` has direction
  `(sx, 1, sz) / |(sx, 1, sz)|` with `sx = (2 (px + 0.5) / 8 - 1) * (8 / 6) * 0.42` and
  `sz = (1 - 2 (py + 0.5) / 6) * 0.42`. The box face at `y = -0.25` is 2.75 away, so the ray
  reaches it at `x = 2.75 sx`, `z = 2.75 sz`. Columns 3 and 4 give `x = -0.19, +0.19` (inside
  `+-0.5`) and columns 2 and 5 give `+-0.58` (outside); rows 2 and 3 give `z = +0.19, -0.19`
  (inside `+-0.25`). Exactly four pixels hit the box.
- A ray that misses returns the studio sky, `(0.56, 0.67, 0.78) + t * (-0.36, -0.32, -0.22)` with
  `t = clamp(0.55 * dir.z + 0.36, 0, 1)`. For the top-left pixel `dir.z = 0.2998`, `t = 0.5249`,
  colour `(0.37103, 0.50203, 0.66452)`. The bottom-left pixel has `dir.z = -0.2998` and red
  0.48977; pixel `(2, 2)` beside the box has red 0.41687.
- Sky red is always between 0.20 and 0.56. Pixel `(3, 2)` hits the box above `z = 0`, where the
  paint is ivory lit from the front, so its red is above 0.6. Pixel `(3, 3)` hits below `z = 0`,
  where the paint is navy (red albedo 0.10), so its red is below 0.15.

A second render moves the body 0.77 along `+x` through `pose.cg`, which is two pixel columns at
that distance: `(3, 2)` becomes sky (red 0.41661) and the hull appears at `(5, 2)` and `(5, 3)`.

The example covers `render_two_level_sdf` in mode 0 only. The other modes, the wave field and the
two craft kernels were checked separately but are not exercised here, and a window cannot be opened
from a worked example.

```json lamp-example
[
  {"note": "Bake the brick exactly as in the sdf_mesh_bake guide: mesh, index buffer, fine and coarse grids.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 108}, "save": {"tris": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$tris", "values": [
    -0.5,-0.25,-0.25,  0.5,0.25,-0.25,  0.5,-0.25,-0.25,
    -0.5,-0.25,-0.25,  -0.5,0.25,-0.25,  0.5,0.25,-0.25,
    -0.5,-0.25,0.25,  0.5,-0.25,0.25,  0.5,0.25,0.25,
    -0.5,-0.25,0.25,  0.5,0.25,0.25,  -0.5,0.25,0.25,
    -0.5,-0.25,-0.25,  0.5,-0.25,-0.25,  0.5,-0.25,0.25,
    -0.5,-0.25,-0.25,  0.5,-0.25,0.25,  -0.5,-0.25,0.25,
    -0.5,0.25,-0.25,  -0.5,0.25,0.25,  0.5,0.25,0.25,
    -0.5,0.25,-0.25,  0.5,0.25,0.25,  0.5,0.25,-0.25,
    -0.5,-0.25,-0.25,  -0.5,-0.25,0.25,  -0.5,0.25,0.25,
    -0.5,-0.25,-0.25,  -0.5,0.25,0.25,  -0.5,0.25,-0.25,
    0.5,-0.25,-0.25,  0.5,0.25,-0.25,  0.5,0.25,0.25,
    0.5,-0.25,-0.25,  0.5,0.25,0.25,  0.5,-0.25,0.25]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 432}, "save": {"iota": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$iota", "values": [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
    72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107,
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143,
    144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179,
    180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215,
    216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251,
    252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287,
    288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323,
    324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359,
    360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395,
    396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 384}, "save": {"finePts": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$finePts", "values": [
    -0.875,-0.375,-0.375,  -0.875,-0.375,-0.125,  -0.875,-0.375,0.125,  -0.875,-0.375,0.375,  -0.875,-0.125,-0.375,  -0.875,-0.125,-0.125,  -0.875,-0.125,0.125,  -0.875,-0.125,0.375,
    -0.875,0.125,-0.375,  -0.875,0.125,-0.125,  -0.875,0.125,0.125,  -0.875,0.125,0.375,  -0.875,0.375,-0.375,  -0.875,0.375,-0.125,  -0.875,0.375,0.125,  -0.875,0.375,0.375,
    -0.625,-0.375,-0.375,  -0.625,-0.375,-0.125,  -0.625,-0.375,0.125,  -0.625,-0.375,0.375,  -0.625,-0.125,-0.375,  -0.625,-0.125,-0.125,  -0.625,-0.125,0.125,  -0.625,-0.125,0.375,
    -0.625,0.125,-0.375,  -0.625,0.125,-0.125,  -0.625,0.125,0.125,  -0.625,0.125,0.375,  -0.625,0.375,-0.375,  -0.625,0.375,-0.125,  -0.625,0.375,0.125,  -0.625,0.375,0.375,
    -0.375,-0.375,-0.375,  -0.375,-0.375,-0.125,  -0.375,-0.375,0.125,  -0.375,-0.375,0.375,  -0.375,-0.125,-0.375,  -0.375,-0.125,-0.125,  -0.375,-0.125,0.125,  -0.375,-0.125,0.375,
    -0.375,0.125,-0.375,  -0.375,0.125,-0.125,  -0.375,0.125,0.125,  -0.375,0.125,0.375,  -0.375,0.375,-0.375,  -0.375,0.375,-0.125,  -0.375,0.375,0.125,  -0.375,0.375,0.375,
    -0.125,-0.375,-0.375,  -0.125,-0.375,-0.125,  -0.125,-0.375,0.125,  -0.125,-0.375,0.375,  -0.125,-0.125,-0.375,  -0.125,-0.125,-0.125,  -0.125,-0.125,0.125,  -0.125,-0.125,0.375,
    -0.125,0.125,-0.375,  -0.125,0.125,-0.125,  -0.125,0.125,0.125,  -0.125,0.125,0.375,  -0.125,0.375,-0.375,  -0.125,0.375,-0.125,  -0.125,0.375,0.125,  -0.125,0.375,0.375,
    0.125,-0.375,-0.375,  0.125,-0.375,-0.125,  0.125,-0.375,0.125,  0.125,-0.375,0.375,  0.125,-0.125,-0.375,  0.125,-0.125,-0.125,  0.125,-0.125,0.125,  0.125,-0.125,0.375,
    0.125,0.125,-0.375,  0.125,0.125,-0.125,  0.125,0.125,0.125,  0.125,0.125,0.375,  0.125,0.375,-0.375,  0.125,0.375,-0.125,  0.125,0.375,0.125,  0.125,0.375,0.375,
    0.375,-0.375,-0.375,  0.375,-0.375,-0.125,  0.375,-0.375,0.125,  0.375,-0.375,0.375,  0.375,-0.125,-0.375,  0.375,-0.125,-0.125,  0.375,-0.125,0.125,  0.375,-0.125,0.375,
    0.375,0.125,-0.375,  0.375,0.125,-0.125,  0.375,0.125,0.125,  0.375,0.125,0.375,  0.375,0.375,-0.375,  0.375,0.375,-0.125,  0.375,0.375,0.125,  0.375,0.375,0.375,
    0.625,-0.375,-0.375,  0.625,-0.375,-0.125,  0.625,-0.375,0.125,  0.625,-0.375,0.375,  0.625,-0.125,-0.375,  0.625,-0.125,-0.125,  0.625,-0.125,0.125,  0.625,-0.125,0.375,
    0.625,0.125,-0.375,  0.625,0.125,-0.125,  0.625,0.125,0.125,  0.625,0.125,0.375,  0.625,0.375,-0.375,  0.625,0.375,-0.125,  0.625,0.375,0.125,  0.625,0.375,0.375,
    0.875,-0.375,-0.375,  0.875,-0.375,-0.125,  0.875,-0.375,0.125,  0.875,-0.375,0.375,  0.875,-0.125,-0.375,  0.875,-0.125,-0.125,  0.875,-0.125,0.125,  0.875,-0.125,0.375,
    0.875,0.125,-0.375,  0.875,0.125,-0.125,  0.875,0.125,0.125,  0.875,0.125,0.375,  0.875,0.375,-0.375,  0.875,0.375,-0.125,  0.875,0.375,0.125,  0.875,0.375,0.375]}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_mesh_eval_f32",
                 "inputs": {"pts": "$finePts", "tris": "$tris", "chunkIdx": "$iota"}, "dims": {"NC": 1}},
   "save": {"finePhi": "outputs.out"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_brick_pad_linear_f32",
                 "inputs": {"vals": "$finePhi", "padIdx": "$iota", "dims": {"x": 8, "y": 4, "z": 4}, "symAxis": -1},
                 "dims": {"NPAD": 360}},
   "save": {"finePadded": "outputs.out"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 135}, "save": {"coarsePts": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$coarsePts", "values": [
    -0.875,-0.375,-0.375,  -0.875,-0.375,0.125,  -0.875,-0.375,0.625,  -0.875,0.125,-0.375,  -0.875,0.125,0.125,  -0.875,0.125,0.625,  -0.875,0.625,-0.375,  -0.875,0.625,0.125,  -0.875,0.625,0.625,
    -0.375,-0.375,-0.375,  -0.375,-0.375,0.125,  -0.375,-0.375,0.625,  -0.375,0.125,-0.375,  -0.375,0.125,0.125,  -0.375,0.125,0.625,  -0.375,0.625,-0.375,  -0.375,0.625,0.125,  -0.375,0.625,0.625,
    0.125,-0.375,-0.375,  0.125,-0.375,0.125,  0.125,-0.375,0.625,  0.125,0.125,-0.375,  0.125,0.125,0.125,  0.125,0.125,0.625,  0.125,0.625,-0.375,  0.125,0.625,0.125,  0.125,0.625,0.625,
    0.625,-0.375,-0.375,  0.625,-0.375,0.125,  0.625,-0.375,0.625,  0.625,0.125,-0.375,  0.625,0.125,0.125,  0.625,0.125,0.625,  0.625,0.625,-0.375,  0.625,0.625,0.125,  0.625,0.625,0.625,
    1.125,-0.375,-0.375,  1.125,-0.375,0.125,  1.125,-0.375,0.625,  1.125,0.125,-0.375,  1.125,0.125,0.125,  1.125,0.125,0.625,  1.125,0.625,-0.375,  1.125,0.625,0.125,  1.125,0.625,0.625]}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_mesh_eval_f32",
                 "inputs": {"pts": "$coarsePts", "tris": "$tris", "chunkIdx": "$iota"}, "dims": {"NC": 1}},
   "save": {"coarsePhi": "outputs.out"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_brick_pad_linear_f32",
                 "inputs": {"vals": "$coarsePhi", "padIdx": "$iota", "dims": {"x": 5, "y": 3, "z": 3}, "symAxis": -1},
                 "dims": {"NPAD": 175}},
   "save": {"coarse": "outputs.out"}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 2}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [0, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 6}, "save": {"active": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$active", "values": [0, 0, 0,  1, 0, 0]}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_brick_pack_pool_f32",
                 "inputs": {"fPadded": "$finePadded", "activeBlocks": "$active", "poolIdx": "$iota",
                            "dims": {"x": 8, "y": 4, "z": 4}, "blockSize": 4}},
   "save": {"pool": "outputs.out"}},

  {"note": "One 1-element buffer stands in for the unused dPool, dCoarse and waveEta inputs.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 1}, "save": {"dummy": "id"}},
  {"note": "The image: 8 x 6 pixels, 3 f32 (R, G, B) each.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 144}, "save": {"image": "id"}},

  {"note": "Render from 3 m off the -y side. N = width * height must be passed.",
   "tool": "run_kernel",
   "arguments": {"bundle": "sdf_raymarch", "kernel": "render_two_level_sdf", "dims": {"N": 48},
                 "inputs": {"pool": "$pool", "slots": "$slots", "coarse": "$coarse",
                            "dPool": "$dummy", "dCoarse": "$dummy", "waveEta": "$dummy",
                            "dims": {"nx": 8, "ny": 4, "nz": 4, "blockSize": 4, "bdx": 2, "bdy": 1, "bdz": 1,
                                     "cnx": 5, "cny": 3, "cnz": 3, "symAxis": -1},
                            "geom": {"fineOrigin": {"x": -0.875, "y": -0.375, "z": -0.375},
                                     "fineSpacing": {"x": 0.25, "y": 0.25, "z": 0.25},
                                     "coarseOrigin": {"x": -0.875, "y": -0.375, "z": -0.375},
                                     "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0.0},
                            "pose": {"cg": {"x": 0.0, "y": 0.0, "z": 0.0}, "pivot": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}},
                                     "demihullOffset": 0.0},
                            "wcfg": {"nx": 1, "ny": 1, "originX": 0.0, "originY": 0.0, "dx": 1.0, "dy": 1.0,
                                     "maxAmp": 0.0, "ampScale": 1.0, "symY": false, "active": false},
                            "rcfg": {"width": 8, "height": 6, "mode": 0,
                                     "eye": {"x": 0.0, "y": -3.0, "z": 0.0}, "lookAt": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "upHint": {"x": 0.0, "y": 0.0, "z": 1.0}, "tanHalfFov": 0.42,
                                     "boxMin": {"x": -0.875, "y": -0.375, "z": -0.375},
                                     "boxMax": {"x": 0.875, "y": 0.375, "z": 0.375},
                                     "dx": 0.25, "epsSdf": 0.425,
                                     "sliceNormal": {"x": 0.0, "y": 1.0, "z": 0.0}, "sliceOffset": 0.0,
                                     "sceneScale": 1.75, "fineBand": 0.875, "jitterX": 0.5, "jitterY": 0.5,
                                     "showWater": false, "showLines": false, "lineSpacing": 0.2,
                                     "showFloor": false, "floorZ": -1.0, "adjScale": 1.0, "outputLinear": true}},
                 "out": {"out": "$image"}},
   "expect": {"faultBits": 0}},
  {"note": "Pixel (px, py) starts at value 3 * (py * 8 + px). Corners and (2,2) are sky; (3,2) is hull above z = 0, (3,3) below.",
   "tool": "read_buffer", "arguments": {"id": "$image"},
   "expect": {"values.0": {"approx": 0.37103, "abs": 2e-4},
              "values.1": {"approx": 0.50203, "abs": 2e-4},
              "values.2": {"approx": 0.66452, "abs": 2e-4},
              "values.120": {"approx": 0.48977, "abs": 2e-4},
              "values.54": {"approx": 0.41687, "abs": 2e-4},
              "values.57": {"min": 0.6, "max": 1.0},
              "values.81": {"min": 0.0, "max": 0.15}}},

  {"note": "Same view with the body moved 0.77 m along +x (pose.cg.x), two pixels to the right. The ray-march box moves with it.",
   "tool": "run_kernel",
   "arguments": {"bundle": "sdf_raymarch", "kernel": "render_two_level_sdf", "dims": {"N": 48},
                 "inputs": {"pool": "$pool", "slots": "$slots", "coarse": "$coarse",
                            "dPool": "$dummy", "dCoarse": "$dummy", "waveEta": "$dummy",
                            "dims": {"nx": 8, "ny": 4, "nz": 4, "blockSize": 4, "bdx": 2, "bdy": 1, "bdz": 1,
                                     "cnx": 5, "cny": 3, "cnz": 3, "symAxis": -1},
                            "geom": {"fineOrigin": {"x": -0.875, "y": -0.375, "z": -0.375},
                                     "fineSpacing": {"x": 0.25, "y": 0.25, "z": 0.25},
                                     "coarseOrigin": {"x": -0.875, "y": -0.375, "z": -0.375},
                                     "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5}, "symValue": 0.0},
                            "pose": {"cg": {"x": 0.77, "y": 0.0, "z": 0.0}, "pivot": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}},
                                     "demihullOffset": 0.0},
                            "wcfg": {"nx": 1, "ny": 1, "originX": 0.0, "originY": 0.0, "dx": 1.0, "dy": 1.0,
                                     "maxAmp": 0.0, "ampScale": 1.0, "symY": false, "active": false},
                            "rcfg": {"width": 8, "height": 6, "mode": 0,
                                     "eye": {"x": 0.0, "y": -3.0, "z": 0.0}, "lookAt": {"x": 0.0, "y": 0.0, "z": 0.0},
                                     "upHint": {"x": 0.0, "y": 0.0, "z": 1.0}, "tanHalfFov": 0.42,
                                     "boxMin": {"x": -0.105, "y": -0.375, "z": -0.375},
                                     "boxMax": {"x": 1.645, "y": 0.375, "z": 0.375},
                                     "dx": 0.25, "epsSdf": 0.425,
                                     "sliceNormal": {"x": 0.0, "y": 1.0, "z": 0.0}, "sliceOffset": 0.0,
                                     "sceneScale": 1.75, "fineBand": 0.875, "jitterX": 0.5, "jitterY": 0.5,
                                     "showWater": false, "showLines": false, "lineSpacing": 0.2,
                                     "showFloor": false, "floorZ": -1.0, "adjScale": 1.0, "outputLinear": true}},
                 "out": {"out": "$image"}}},
  {"note": "Pixel (3,2) now shows sky; the hull is at (5,2) and (5,3).",
   "tool": "read_buffer", "arguments": {"id": "$image"},
   "expect": {"values.57": {"approx": 0.41661, "abs": 2e-4},
              "values.63": {"min": 0.6, "max": 1.0},
              "values.87": {"min": 0.0, "max": 0.15}}}
]
```

## Viewing results

Open a live 3D window on a brick:

```
open_view_kernel(
  bundle='sdf_raymarch', kernel='render_two_level_sdf', id='hull',
  buffers={pool, slots, coarse, dPool, dCoarse, waveEta},
  params={dims, geom, pose, wcfg, rcfg},
  render={widthPath: 'rcfg.width', heightPath: 'rcfg.height', pixelDim: 'N',
          jitterXPath: 'rcfg.jitterX', jitterYPath: 'rcfg.jitterY',
          outputLinearPath: 'rcfg.outputLinear'},
  camera={target: [cx, cy, cz], azimuth: -2.2, elevation: 0.4, distance: d, tanHalfFov: 0.42},
  camera_paths={eyeX: 'rcfg.eye.x', eyeY: 'rcfg.eye.y', eyeZ: 'rcfg.eye.z',
                targetX: 'rcfg.lookAt.x', targetY: 'rcfg.lookAt.y', targetZ: 'rcfg.lookAt.z',
                tanHalfFov: 'rcfg.tanHalfFov'})
```

- `buffers` maps each buffer input to a buffer id and `params` holds every value input, written
  exactly as for `run_kernel`. For the other kernels use their own input names.
- `render` tells the window which parameters it owns: it writes the window size into
  `rcfg.width`/`rcfg.height`, sets `N`, varies the jitter to anti-alias, and forces
  `outputLinear`. The values you put in those fields are placeholders. `render` is required: these
  kernels carry no render metadata of their own.
- `camera` is an orbit camera with `z` up: the eye is at
  `target + distance * (cos(elevation) cos(azimuth), cos(elevation) sin(azimuth), sin(elevation))`,
  angles in radians. Set `target` to the body centre and `distance` to about twice its length. The
  default camera looks at the origin from 4 units away. `camera_paths` says where the eye, target
  and field of view go inside `params`; the user can then orbit with the mouse.
- Calling `open_view_kernel` again with the same `id` updates the window in place. Use this to
  change `mode`, the slice plane, the pose or the bound buffers.
- `set_view_camera(id, target, azimuth, elevation, distance)` moves the camera.
  `snapshot(id, width, height)` returns the picture so you can check it.
- Useful settings: `mode: 2` with `sliceNormal: (0, 1, 0)` and `sliceOffset` at the body centre
  for a centreline section; `mode: 4` after baking to confirm the fine level covers the surface;
  `showWater: true` to see the waterline at world `z = 0`.

## Pitfalls

- **`open_view_kernel` without `render`** fails with "has no @render metadata; pass 'render'
  override". For the same reason `provide_from_file(..., provides='view_3d')` and its
  `open_view=true` option fail on meshes at present; bake with `provides='sdf_brick'` and open the
  view yourself.
- **`camera_paths: {"prefix": "rcfg"}` freezes the camera.** The prefix form writes `rcfg.camX`,
  `rcfg.targetX` and so on, which this `rcfg` does not have. The window opens but ignores orbiting
  and `set_view_camera`. Use the explicit paths above.
- **`N` is not inferred** in `run_kernel`: "Missing dimension 'N'". A smaller `N` renders only the
  first `N` pixels.
- **All inputs are required.** `dPool`, `dCoarse` and `waveEta` need a buffer even when unused; one
  1-element `f32` buffer can serve all three.
- **Nothing but sky.** Check, in order: `boxMin`/`boxMax` enclose the body where `pose` puts it
  (they are world coordinates and clip silently); the camera looks at it; the brick has negative
  values (`buffer_stats` on `coarse`).
- **Old pose layout.** `pose` given as `{"pos": ..., "quat": {"w", "x", "y", "z"}}` is rejected
  with "Expected object for 'Vec3'". Use the layout under Conventions.
- **Wrong precision.** Buffer types are not checked. An `f64` `pool`, `coarse` or gradient buffer
  is read as garbage; convert to `f32` first.
- **Reading pixels.** The automatically allocated output is a struct buffer that `read_buffer`
  cannot read. Pass your own `f32` buffer of length `3 * N` through `out`. Set
  `outputLinear: false` if the values are to be shown as an image as they are.
- **First call is slow.** The first render after loading compiles the shaders and takes about 20
  seconds; later frames take milliseconds.
