---
title: Triangle Mesh to Two-Level SDF Brick
category: SDF & Rendering
summary: Signed distance from a closed triangle mesh, packed into the two-level SDF brick (pool, slots, coarse) that the SDF-based solvers and the raymarch viewer take as body geometry.
---

# Triangle Mesh to Two-Level SDF Brick (`sdf_mesh_bake`)

Computes the exact signed distance from a closed triangle mesh at any set of points, and packs
those distances into the two-level SDF brick that `hullwave`, `interfoam`, `les`, `seakeeping`,
`vof3d`, their `@grad` variants and the `sdf_raymarch` viewer take as body geometry. A brick is
three buffers (`pool`, `slots`, `coarse`) plus two small JSON values that say where its grids sit.
The kernels only evaluate, pad and pack. The caller chooses the grids, writes their node positions,
and decides which blocks to keep. Everything is `f32`.

When the mesh is an `.stl` or `.obj` file, `provide_from_file(path, provides='sdf_brick')` runs
this whole pipeline and returns the finished buffers with `dims` and `geom`; `path` can be the name
or id of a file listed in `stage_info.openedFiles`. A brick saved earlier as `<base>.json`,
`.pool.bin`, `.blocks.bin` and `.coarse.bin` loads with `load_sdf_brick`. Call the kernels yourself
when the mesh exists only as a buffer, or when you need to choose the grids.

## Conventions

- **Sign and units.** `phi` is the distance to the mesh surface in the mesh's own length unit
  (metres for the hull solvers). It is negative inside the solid, positive outside.
- **Mesh buffer (`tris`).** `NT` triangles of 9 `f32` each: `ax, ay, az, bx, by, bz, cx, cy, cz`.
  Allocate `alloc_buffer('f32', 9*NT)`. The mesh must be closed, and every triangle must be wound
  so that `(b - a) x (c - a)` points out of the solid (counter-clockwise seen from outside).
- **Point buffer (`pts`).** `NP` points of 3 `f32` each: `alloc_buffer('f32', 3*NP)`.
  `write_buffer` cannot fill a `vec3f32` buffer, so use flat `f32`. Results come back in the same
  order, one `f32` per point.
- **Grid order.** A grid of `(nx, ny, nz)` nodes puts node `(ix, iy, iz)` at
  `origin + (ix, iy, iz) * spacing` and at index `(ix*ny + iy)*nz + iz` (`z` fastest). Points,
  distances and every brick buffer use this order.
- **Padded grid.** `sdf_brick_pad_linear_f32` adds one ghost node on every side, giving
  `(nx+2)(ny+2)(nz+2)` values. Node `(ix, iy, iz)` moves to padded position `(ix+1, iy+1, iz+1)`,
  index `((ix+1)*(ny+2) + iy+1)*(nz+2) + iz+1`. Ghost values are extrapolated in a straight line
  from the two nearest nodes (`2*v0 - v1`).
- **Index buffers (`chunkIdx`, `padIdx`, `poolIdx`).** `i32` buffers that hold `0, 1, 2, ...`.
  They set the amount of work and the output length, and must be written by the caller. Lengths:
  `NC = ceil(NT / 32)` for `chunkIdx` (triangles are processed in tiles of 32),
  `NPAD = (nx+2)(ny+2)(nz+2)` for `padIdx`, `NPOOL = NA * (B+2)^3` for `poolIdx`. A length is
  inferred when the buffer has exactly that many elements. One longer buffer can serve all three if
  you pass `NC`, `NPAD` or `NPOOL` in `dims`, as the example does.
- **`dims` input of the pad and pack kernels** is the unpadded node count as an object,
  `{"x": nx, "y": ny, "z": nz}`. An array is rejected.

The brick that consumers take:

- **Fine grid.** `(nx, ny, nz)` nodes at `fineOrigin + i * fineSpacing`, cut into cubic blocks of
  `B = blockSize` nodes: `bdx = ceil(nx / B)`, likewise `bdy`, `bdz`. Node counts need not be
  multiples of `B`.
- **`slots`** (some kernels name it `blocks`). `i32`, length `bdx*bdy*bdz`, block `(bx, by, bz)` at
  index `(bx*bdy + by)*bdz + bz`. The value is the pool slot that stores the block, or `-1` for a
  block that is not stored; there the consumer falls back to `coarse`.
- **`pool`.** `f32`, length `NA * (B+2)^3`, where `NA` is the number of stored blocks. Slot `s`
  holds its block's `B` nodes per axis plus one neighbouring node on each side. Local position
  `(lx, ly, lz)`, each `0..B+1`, is at `s*(B+2)^3 + (lx*(B+2) + ly)*(B+2) + lz` and equals the
  padded fine value at padded position `(bx*B + lx, by*B + ly, bz*B + lz)`.
- **`activeBlocks`** (input of the pack kernel only). The `(bx, by, bz)` of the block in each slot,
  3 `i32` per slot: `alloc_buffer('i32', 3*NA)`. It must agree with `slots`: if `activeBlocks[s]`
  is block `k`, then `slots[k] = s`.
- **`coarse`.** The padded coarse grid, `f32`, length `(cnx+2)(cny+2)(cnz+2)`: the output of the
  pad kernel on a grid of `(cnx, cny, cnz)` nodes at `coarseOrigin + i * coarseSpacing`. It supplies
  the field wherever no fine block is stored and everywhere outside the fine grid, so make it cover
  at least the fine grid.
- **`brickDims`** (named `dims` by `sdf_raymarch`):
  `{"nx", "ny", "nz", "blockSize", "bdx", "bdy", "bdz", "cnx", "cny", "cnz", "symAxis"}`, all
  integers, unpadded counts.
- **`brickGeom`** (named `geom` by `sdf_raymarch`):
  `{"fineOrigin": {x, y, z}, "fineSpacing": {x, y, z}, "coarseOrigin": {x, y, z},
  "coarseSpacing": {x, y, z}, "symValue": s}`.
- **`pose`** (taken by most consumers) places the brick in the world:
  `{"cg": {x, y, z}, "pivot": {x, y, z}, "quat": {"wx": {"re": w, "im": x}, "yz": {"re": y,
  "im": z}}, "demihullOffset": d}`. The brick point `pivot` sits at world point `cg`, and
  `(w, x, y, z)` is the unit quaternion that rotates brick axes into world axes. For a brick
  already in world coordinates use all zeros with `w = 1`.
- **Symmetry.** `symAxis` is `-1` for a full body, or `0`, `1`, `2` when the brick stores only the
  half with coordinate `>= symValue` on that axis. For a half brick, put node 0 of both grids on the
  plane (origin on that axis equal to `symValue`), pass the same `symAxis` to both pad calls and
  set it in `brickDims`. Consumers mirror query points across the plane.
- **Catamaran.** `demihullOffset` (`demiOff` in `seakeeping`) is 0 for a monohull. With a
  `symAxis = 1` half brick and a positive offset, consumers place one full hull centred on
  `y = +offset` and its mirror image centred on `y = -offset`.
- **How consumers read a brick.** They interpolate with a quadratic B-spline over 3 nodes per axis,
  using the stored values directly as coefficients. This reproduces any straight-line variation
  exactly and rounds off sharp edges and anything thinner than about 3 node spacings. Outside the
  coarse grid they return the value at the nearest point of the grid plus the distance to the
  grid, so `phi` must be positive on every outer face of the coarse grid (except a symmetry plane).

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `sdf_mesh_eval_f32` | evaluate | Signed distance from the mesh `tris` to each point in `pts`. The distance is exact to the nearest triangle; the sign comes from the solid angle the mesh subtends at the point, so it needs a closed, outward-wound mesh. Returns `NP` `f32`. Work grows with `NP * NT`. |
| `sdf_mesh_union_f32` | optional | Element-wise minimum of two distance buffers of equal length: the union of two solids evaluated at the same points. Use it when a body is made of closed parts that overlap. |
| `sdf_brick_pad_linear_f32` | pad | Adds the ghost layer to a grid of `vals` with node counts `dims`. With `symAxis` 0, 1 or 2, the ghost below node 0 on that axis copies node 1 (a mirror about node 0) instead of extrapolating. Returns `NPAD` `f32`. Run it on the fine grid (input to the pack kernel) and on the coarse grid (the result is `coarse`). |
| `sdf_brick_pack_pool_f32` | pack | Copies the blocks listed in `activeBlocks` out of the padded fine grid `fPadded` into `pool`. `dims` is the unpadded fine node count. Entries of a block that reach past the grid are written as 0. Returns `NPOOL` `f32`. |

## Pipeline

1. Write the mesh into `tris`. Find its bounding box.
2. Choose the fine grid. Lam Studio's own file baker uses these rules, which are a sound default:
   grow the bounding box by 0.15 of its longest side on every side; spacing `h` = longest grown
   side / 47 (48 nodes; it accepts 16 to 192); node counts rounded up to a multiple of `B = 8`. Aim
   for at least 8 nodes across the thinnest part of the body that matters.
3. Write the fine node positions into `pts` and run `sdf_mesh_eval_f32`. If the body is several
   overlapping closed meshes, evaluate each one at the same points and combine the results with
   `sdf_mesh_union_f32`.
4. Run `sdf_brick_pad_linear_f32` on the fine distances.
5. Choose the blocks to store. Keep every block that has a node within about `3.5 h` of the surface
   (`|phi| <= 3.5 h`); keeping all blocks is also valid and costs only memory. Write `slots` and
   `activeBlocks`, then run `sdf_brick_pack_pool_f32` to get `pool`.
6. Build the coarse grid: same origin, about twice the spacing (the file baker takes every second
   fine node: `cn = max(4, (n+1)/2)` nodes at spacing `(n-1) h / (cn-1)`). Evaluate the mesh at its
   nodes and pad the result. That padded buffer is `coarse`.
7. Pass `pool`, `slots`, `coarse`, `brickDims` and `brickGeom` to the consumer. Each consumer's
   guide says what else it needs, such as a pose or a smoothing width `epsSdf`.
8. If the consumer kernel takes `f64` `pool` and `coarse` (for example the `_f64` kernels of
   `hullwave`, `hullwave_grad`, `seakeeping_fsi_grad` and `vof3d`), copy them with `read_buffer`
   and `write_buffer` into `f64` buffers of the same length. `slots` stays `i32`.

## Worked example

A box with corners `(-0.5, -0.25, -0.25)` and `(0.5, 0.25, 0.25)`, given as 12 triangles, is baked
on a fine grid of 8 x 4 x 4 nodes (spacing 0.25, origin `(-0.875, -0.375, -0.375)`) in two blocks
of 4, with a coarse grid of 5 x 3 x 3 nodes at spacing 0.5. The distance to a box is known exactly,
so every check is analytic:

- Node 0, the grid corner `(-0.875, -0.375, -0.375)`, is `(0.375, 0.125, 0.125)` beyond the box
  corner: `phi = sqrt(0.375^2 + 0.125^2 + 0.125^2) = 0.41458`.
- Node 53 = `(3, 1, 1)` at `(-0.125, -0.125, -0.125)` is inside, 0.125 from the nearest faces:
  `phi = -0.125`. Node 49 = `(3, 0, 1)` is 0.125 outside the `-y` face, and node 117 = `(7, 1, 1)`
  is 0.375 outside the `+x` face.
- After padding, node 53 is at padded position `(4, 2, 2)`, index `(4*6 + 2)*6 + 2 = 158`. The
  ghost at padded `(0, 2, 2)`, index 14, extrapolates nodes `(0, 1, 1)` and `(1, 1, 1)`:
  `2 * 0.375 - 0.125 = 0.625`, the true distance at `x = -1.125`.
- In the pool, node 53 appears twice because neighbouring blocks overlap by two nodes: as local
  `(4, 2, 2)` of slot 0 (index 158) and local `(0, 2, 2)` of slot 1 (index `216 + 14 = 230`).

The last steps hand the brick to a consumer, `seakeeping.sk0_sdf_two_level_hull`, which samples it
at the positions of two cells. Both positions lie midway between nodes on every axis, where the
B-spline is the average of the 8 surrounding nodes. At `(0.75, 0, 0)` those nodes read 0.125 and
0.375, so the sample is 0.25, the exact distance to the `+x` face. At the box centre all 8 nodes
read -0.125, so the sample is -0.125 although the true distance is -0.25: with only two nodes
across the box, this brick cannot represent its interior. It is sized to keep the example short and
is too coarse for real use (see Pitfalls).

```json lamp-example
[
  {"note": "The mesh: 12 outward-facing triangles of the box, 9 f32 each (ax,ay,az, bx,by,bz, cx,cy,cz).",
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

  {"note": "One index buffer 0..431 serves as chunkIdx, padIdx and poolIdx; NC and NPAD are passed explicitly.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 432}, "save": {"iota": "id"}},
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

  {"note": "Fine grid nodes: 8 x 4 x 4 points, x-major (z fastest), 3 f32 each.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 384}, "save": {"finePts": "id"}},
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

  {"note": "Signed distance at the fine nodes. NC = ceil(12 / 32) = 1.",
   "tool": "run_kernel",
   "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_mesh_eval_f32",
                 "inputs": {"pts": "$finePts", "tris": "$tris", "chunkIdx": "$iota"}, "dims": {"NC": 1}},
   "save": {"finePhi": "outputs.out"},
   "expect": {"outputBufs.out.length": 128, "faultBits": 0}},
  {"note": "Node 0 is the grid corner, 53 is inside, 49 is 0.125 outside the -y face, 117 is 0.375 outside the +x face.",
   "tool": "read_buffer", "arguments": {"id": "$finePhi"},
   "expect": {"values.0": {"approx": 0.4145781, "rel": 1e-5},
              "values.53": {"approx": -0.125, "abs": 1e-6},
              "values.49": {"approx": 0.125, "abs": 1e-6},
              "values.117": {"approx": 0.375, "abs": 1e-6}}},

  {"note": "Add the ghost layer: 8 x 4 x 4 nodes become 10 x 6 x 6 = 360 values.",
   "tool": "run_kernel",
   "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_brick_pad_linear_f32",
                 "inputs": {"vals": "$finePhi", "padIdx": "$iota", "dims": {"x": 8, "y": 4, "z": 4}, "symAxis": -1},
                 "dims": {"NPAD": 360}},
   "save": {"finePadded": "outputs.out"},
   "expect": {"outputBufs.out.length": 360}},
  {"note": "Padded index 158 is node 53. Index 14 is the ghost at x = -1.125, extrapolated to 2*0.375 - 0.125.",
   "tool": "read_buffer", "arguments": {"id": "$finePadded"},
   "expect": {"values.158": {"approx": -0.125, "abs": 1e-6},
              "values.14": {"approx": 0.625, "abs": 1e-6}}},

  {"note": "Coarse grid nodes: 5 x 3 x 3 points at spacing 0.5, same origin.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 135}, "save": {"coarsePts": "id"}},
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
  {"note": "The padded coarse grid (7 x 5 x 5 = 175 values) is the finished `coarse` buffer.",
   "tool": "run_kernel",
   "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_brick_pad_linear_f32",
                 "inputs": {"vals": "$coarsePhi", "padIdx": "$iota", "dims": {"x": 5, "y": 3, "z": 3}, "symAxis": -1},
                 "dims": {"NPAD": 175}},
   "save": {"coarse": "outputs.out"},
   "expect": {"outputBufs.out.length": 175}},
  {"note": "Padded coarse index 87 is coarse node (2,1,1) at (0.125, 0.125, 0.125), inside the box.",
   "tool": "read_buffer", "arguments": {"id": "$coarse"},
   "expect": {"values.87": {"approx": -0.125, "abs": 1e-6}}},

  {"note": "Block table: 2 x 1 x 1 blocks of 4 nodes, both active. slots[block] = pool slot.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 2}, "save": {"slots": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$slots", "values": [0, 1]}},
  {"note": "activeBlocks: (bx, by, bz) of the block stored in each pool slot, 3 i32 per slot.",
   "tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 6}, "save": {"active": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$active", "values": [0, 0, 0,  1, 0, 0]}},
  {"note": "Pack the pool: 2 slots x 6^3 = 432 values, so NPOOL is inferred from the index buffer.",
   "tool": "run_kernel",
   "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_brick_pack_pool_f32",
                 "inputs": {"fPadded": "$finePadded", "activeBlocks": "$active", "poolIdx": "$iota",
                            "dims": {"x": 8, "y": 4, "z": 4}, "blockSize": 4}},
   "save": {"pool": "outputs.out"},
   "expect": {"outputBufs.out.length": 432}},
  {"note": "Node 53 lies in the overlap: local (4,2,2) of slot 0 (index 158) and local (0,2,2) of slot 1 (216 + 14).",
   "tool": "read_buffer", "arguments": {"id": "$pool"},
   "expect": {"values.158": {"approx": -0.125, "abs": 1e-6},
              "values.230": {"approx": -0.125, "abs": 1e-6}}},

  {"note": "Hand the brick to a consumer: two seakeeping cells (17 f32 each) at (0,0,0) and (0.75,0,0).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 34}, "save": {"cells": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$cells", "values": [
    0, 0, 0, 0, 0,  0, 0, 0,     0, 0, 0, 0, 0, 0, 1, 1, 1,
    0, 0, 0, 0, 0,  0.75, 0, 0,  0, 0, 0, 0, 0, 0, 1, 1, 1]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 34}, "save": {"cellsOut": "id"}},
  {"note": "cfg is the seakeeping config (see that guide); here only dx = 0.0625, epsSdf = 0.053 and the identity pose matter.",
   "tool": "run_kernel",
   "arguments": {"bundle": "seakeeping", "kernel": "sk0_sdf_two_level_hull",
                 "inputs": {"grid": "$cells", "pool": "$pool", "slots": "$slots", "coarse": "$coarse",
                            "brickDims": {"nx": 8, "ny": 4, "nz": 4, "blockSize": 4, "bdx": 2, "bdy": 1, "bdz": 1,
                                          "cnx": 5, "cny": 3, "cnz": 3, "symAxis": -1},
                            "brickGeom": {"fineOrigin": {"x": -0.875, "y": -0.375, "z": -0.375},
                                          "fineSpacing": {"x": 0.25, "y": 0.25, "z": 0.25},
                                          "coarseOrigin": {"x": -0.875, "y": -0.375, "z": -0.375},
                                          "coarseSpacing": {"x": 0.5, "y": 0.5, "z": 0.5},
                                          "symValue": 0.0},
                            "demiOff": 0.0,
                            "cfg": [[[{"re": 0.005, "im": 0.0625}, [{"re": 0.0, "im": 1.0}, {"re": 0.78, "im": 0.42}]],
                                     [[[0.0, {"re": 0.0, "im": 0.0}], {"re": 0.0, "im": 0.0}], 0.55]],
                                    [[[{"re": 3.0, "im": 0.6}, {"re": 0.1875, "im": 0.16}], {"re": 0.0, "im": 0.053125}],
                                     [[{"x": 0.0, "y": 0.0, "z": 0.0}, [{"re": 1.0, "im": 0.0}, {"re": 0.0, "im": 0.0}]],
                                      [{"x": 0.0, "y": 0.0, "z": 0.0}, {"x": 0.0, "y": 0.0, "z": 0.0}]]]]},
                 "out": {"out": "$cellsOut"}},
   "expect": {"faultBits": 0}},
  {"note": "Per cell, value 3 is the sampled distance and value 4 the solid fraction (1 inside, 0 outside).",
   "tool": "read_buffer", "arguments": {"id": "$cellsOut"},
   "expect": {"values.3": {"approx": -0.125, "abs": 1e-5},
              "values.4": {"approx": 1.0, "abs": 1e-6},
              "values.20": {"approx": 0.25, "abs": 1e-5},
              "values.21": {"approx": 0.0, "abs": 1e-6}}}
]
```

## Viewing results

- Input mesh: `open_view_mesh(buffer=<tris>)`. The result reports `triangleCount`, `boundsMin` and
  `boundsMax`, a quick check that the buffer holds what you meant.
- Distance field: `open_view_field(buffer=<fine distances>, dims=[nx, ny, nz], layout='xyz',
  mode='slice2d', colormap='coolwarm', min=-m, max=m)` with the unpadded output of
  `sdf_mesh_eval_f32`. With a symmetric range the body outline is the white band between blue
  (inside) and red. `mode='orthoslice3d'` shows three cutting planes.
- Finished brick in 3D: `open_view_kernel(bundle='sdf_raymarch', kernel='render_two_level_sdf', ...)`.
  The `sdf_raymarch` guide gives the full call.
- Numbers: `buffer_stats` on the fine distances. `min` must be negative, close to minus the radius
  of the largest sphere that fits inside the body. `max` is the distance from the body to the
  farthest grid corner.

## Pitfalls

- **Inward-facing triangles give no error.** If every triangle is wound the wrong way, the result
  is the unsigned distance: positive everywhere, so the brick contains no solid. Check that
  `buffer_stats` reports a negative `min`. Swap `b` and `c` in every triangle to fix it.
- **An open mesh gives wrong distances near the gap, with no error.** With one face of the example
  box removed, a point 0.1 inside the missing face reads -0.25 and a point 0.2 outside it reads
  +0.32.
- **Overlapping parts in one mesh.** If one `tris` buffer holds two closed solids that overlap, the
  sign is right but the distance next to the faces buried inside the body is near zero, which
  consumers see as a thin sheet of partly open cells. Evaluate the parts separately and use
  `sdf_mesh_union_f32`. The union is exact outside the body; inside the overlap it reports the
  larger of the two depths, which can still be less than the true depth.
- **Short index buffers truncate silently.** A `chunkIdx` shorter than `ceil(NT / 32)` ignores the
  triangles past `32 * NC` when computing distance. A short `padIdx` or `poolIdx` returns a short
  output. Compare `outputBufs.out.length` with the count you expect.
- **Too coarse a brick loses the body.** Checked on the example box (0.5 thick) through
  `seakeeping`: at spacing 0.25 (2 nodes across) the solid volume it sees is 0.181 instead of 0.25;
  at spacing 0.0625 (8 nodes across) it is 0.2482, and the distance within 0.1 of the surface is
  off by at most 0.023, all at the rounded edges.
- **Not enough margin.** The body must lie strictly inside both grids, so that `phi > 0` on every
  outer face other than a symmetry plane. Consumers extend the field outward from the coarse grid's
  faces and get it wrong if the body touches them.
- **`f32` brick into an `f64` kernel.** Buffer element types are not checked. An `f32` buffer
  passed where a kernel declares `f64` is read as garbage with no error. Check the consumer's
  signature in `describe_solver` and convert as in pipeline step 8.
- **Large grids through MCP.** No kernel generates node positions or index buffers. Each must be
  written with `write_buffer`, at most 64 KB per call (5461 points or 16384 indices), using
  `element_offset` for the rest. For a mesh that is a file, `provide_from_file` avoids this.
- **`provide_from_file` cannot open its own 3D view of the brick at present.**
  `provides='view_3d'` and `open_view=true` fail with "no @render metadata". Use
  `provides='sdf_brick'` and open the view yourself as described in the `sdf_raymarch` guide.
