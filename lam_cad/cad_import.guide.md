---
title: CAD File Import (STEP, IGES, Rhino 3DM)
category: CAD & Geometry
summary: Reads a STEP, IGES or Rhino 3DM file from a byte buffer and returns an outward-oriented triangle mesh within a chosen tolerance, ready for viewing, STL export and SDF baking.
---

# CAD File Import (`cad_import`)

Turns a CAD file into triangles. The file's bytes go in as a `u8` buffer; the kernels parse it
(STEP AP203 / AP214 / AP242 B-rep, IGES 5.x, Rhino 3DM versions 2 to 8), tessellate every surface
to within a tolerance you choose, and return the mesh in the layout that `open_view_mesh`,
`export_stl` and `sdf_mesh_bake` take. Use it whenever geometry arrives as `.step`, `.stp`,
`.igs`, `.iges` or `.3dm`.

This plugin has no GPU stage and no gradients. Its kernels run on the CPU and give the same result
with or without `backend: 'c'`.

## Conventions

- **File buffer (`file`).** The raw bytes of the file as `u8`. `load_file(path, dtype='u8')`
  returns such a buffer. `NB` is inferred from its length. The format is detected from the
  content, not from the file name.
- **Options, the same four on every kernel.** All four must be given.
  - `tol` (`f64`): largest distance between mesh and surface, in output units. `0` uses `relTol`.
  - `relTol` (`f64`): that tolerance as a fraction of the model's bounding-box diagonal. `0`
    means `5e-4`.
  - `maxEdge` (`f64`): longest triangle edge, in output units. `0` means no limit.
  - `flags` (`i32`): sum of `1` convert to metres, `2` add the mirror image across `y = 0` (for
    files that hold half a hull), `4` reverse every triangle, `8` leave face orientation as read.
- **Units and axes.** Coordinates come back in the file's own unit (often millimetres), or in
  metres with flag `1`. `info.unitScale` is metres per returned unit. Axes are the file's axes;
  nothing is rotated or moved.
- **Triangles (`tris`).** `NT` triangles of 9 `f32` each: `ax, ay, az, bx, by, bz, cx, cy, cz`,
  with `(b - a) x (c - a)` pointing out of the solid. This is the `tris` buffer of `sdf_mesh_bake`
  and the vertex buffer of `open_view_mesh` and `export_stl`.
- **Faces.** Triangles are grouped by the CAD face they came from. `face` (`i32`, length `NT`)
  gives that face for each triangle. `faces` has 4 `i32` per face: layer index (`-1` when the file
  has no layers), body index, first triangle, triangle count. A mesh stored in the file counts as
  one face. With flag `2` a face's mirror image follows it in the same row, so the rows always
  cover triangles `0 .. info.triangles - 1` in order.
- **Capacity.** `cad_tris` needs `NT >= info.triangles` and `cad_faces` needs `NF >= info.faces`;
  pass them in `dims`. Spare triangles are filled with zeros and face `-1`, spare face rows with
  `-1`. `count` is the number actually written.
- **`info` (from `cad_scan`).** `minX .. maxZ` bounds, `area`, `volume` (signed; positive for a
  closed, outward-oriented body), `unitScale`, `tolerance` (the one used, in output units),
  `triangles`, `faces`, `layers`, `bodies`, `format` (`1` STEP, `2` IGES, `3` 3DM), `warnings`,
  `reversedFaces`, `status`.
- **`status`.** `0` ok, `1` not a format this plugin reads, `2` damaged file, `3` the file holds
  no surfaces or meshes. A file that cannot be read is reported here, not as a kernel error.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `cad_scan` | first call | Reads and tessellates the file. Returns `info`. Use it to check `status` and `warnings`, and to size the other two calls. |
| `cad_tris` | the mesh | Returns `tris` (`f32`, `9*NT`), `face` (`i32`, `NT`) and `count`. |
| `cad_faces` | per-face ranges | Returns `faces` (`i32`, `4*NF`) and `count`. Needed only to pick out single faces, layers or bodies. |

The parsed, tessellated model is kept for the last two combinations of file bytes and options, so
`cad_tris` and `cad_faces` after a `cad_scan` with the same inputs do not read the file again.

## Pipeline

1. `load_file(path, dtype='u8')` to get the `file` buffer.
2. `cad_scan`. Stop if `status` is not `0`. Look at the bounds and `unitScale`: they tell you the
   size, the unit and which way the model points.
3. `cad_tris` with `dims: {"NT": info.triangles}` and the same options.
4. Optionally `cad_faces` with `dims: {"NF": info.faces}`.
5. Use the mesh: view it, export it, or bake it. For `sdf_mesh_bake`, pass `tris` as it is and a
   `chunkIdx` buffer holding `0 .. NC-1` with `NC = ceil(NT / 32)`.

To change the resolution, change `tol`, `relTol` or `maxEdge` and call `cad_scan` again; the
triangle count changes with them.

## Worked example

A sphere of radius 5 mm stored as a rational B-spline surface in a 4,777-byte STEP file. Its exact
volume is `4/3 * pi * 125 = 523.6` and its area `4 * pi * 25 = 314.16`. At `relTol = 1e-3` the mesh
has 2,208 triangles and lies within 0.025 of the sphere, so the signed distance baked from it is
`-5` at the centre, `+5` at `(10, 0, 0)` and `-2` at `(0, 0, 3)`, each to within that tolerance.

The bytes are written with `write_buffer` here so that the example needs no file; `@data:step` is
the file as an array of 4,777 byte values. With a file on disk, the first two steps are one
`load_file(path, dtype='u8')`.

```json lamp-example
[
  {"note": "The STEP file's bytes.",
   "tool": "alloc_buffer", "arguments": {"dtype": "u8", "length": 4777}, "save": {"file": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$file", "values": "@data:step"}},

  {"note": "Read and tessellate. The file is in millimetres (unitScale 0.001) and holds one solid.",
   "tool": "run_kernel",
   "arguments": {"bundle": "cad_import", "kernel": "cad_scan",
                 "inputs": {"file": "$file", "tol": 0.0, "relTol": 0.001, "maxEdge": 0.0, "flags": 0}},
   "save": {"nt": "outputs.info.triangles", "nf": "outputs.info.faces"},
   "expect": {"outputs.info.status": 0, "outputs.info.format": 1, "outputs.info.warnings": 0,
              "outputs.info.faces": 1, "outputs.info.bodies": 1, "outputs.info.triangles": 2208,
              "outputs.info.unitScale": {"approx": 0.001, "rel": 1e-9},
              "outputs.info.tolerance": {"approx": 0.025, "rel": 1e-6},
              "outputs.info.volume": {"approx": 523.6, "rel": 0.01},
              "outputs.info.area": {"approx": 314.16, "rel": 0.005},
              "outputs.info.maxX": {"approx": 5.0, "abs": 0.025}}},

  {"note": "The mesh: 9 f32 per triangle.",
   "tool": "run_kernel",
   "arguments": {"bundle": "cad_import", "kernel": "cad_tris", "dims": {"NT": "$nt"},
                 "inputs": {"file": "$file", "tol": 0.0, "relTol": 0.001, "maxEdge": 0.0, "flags": 0}},
   "save": {"tris": "outputs.tris"},
   "expect": {"outputs.count": 2208, "outputBufs.tris.length": 19872, "outputBufs.face.length": 2208}},

  {"note": "One row per CAD face: layer (-1, the file has none), body, first triangle, triangle count.",
   "tool": "run_kernel",
   "arguments": {"bundle": "cad_import", "kernel": "cad_faces", "dims": {"NF": "$nf"},
                 "inputs": {"file": "$file", "tol": 0.0, "relTol": 0.001, "maxEdge": 0.0, "flags": 0}},
   "save": {"faces": "outputs.faces"},
   "expect": {"outputs.count": 1}},
  {"tool": "read_buffer", "arguments": {"id": "$faces"},
   "expect": {"values.0": -1, "values.1": 0, "values.2": 0, "values.3": 2208}},

  {"note": "Bake a signed distance from the mesh at three points. NC = ceil(2208 / 32) = 69.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f32", "length": 9}, "save": {"pts": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$pts", "values": [0, 0, 0,  10, 0, 0,  0, 0, 3]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "i32", "length": 69}, "save": {"chunks": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$chunks", "values": [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
    47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68]}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "sdf_mesh_bake", "kernel": "sdf_mesh_eval_f32",
                 "inputs": {"pts": "$pts", "tris": "$tris", "chunkIdx": "$chunks"}},
   "save": {"phi": "outputs.out"},
   "expect": {"outputBufs.out.length": 3, "faultBits": 0}},
  {"note": "Negative inside, positive outside, in millimetres.",
   "tool": "read_buffer", "arguments": {"id": "$phi"},
   "expect": {"values.0": {"approx": -5.0, "abs": 0.03},
              "values.1": {"approx": 5.0, "abs": 0.03},
              "values.2": {"approx": -2.0, "abs": 0.03}}}
]
```

## Viewing results

- Mesh in 3D: `open_view_mesh(buffer=<tris>, id='cad', title='Imported CAD')`. Reuse the same `id`
  after changing the options to update the window in place.
- STL: `export_stl(buffer=<tris>, path='model.stl')`.
- Numbers: the `info` from `cad_scan` already has bounds, area and volume. `buffer_stats` on `tris`
  gives the overall coordinate range only.

## Pitfalls

- **Check `status` and `warnings`.** A file the plugin cannot read still returns normally, with
  `status` not `0` and zero triangles. `warnings > 0` means something was left out or assumed:
  an unsupported entity (AP242 tessellated geometry, IGES subfigure instances, Rhino SubD), a
  hidden Rhino object or blanked IGES entity, geometry with coordinates that are not finite, a
  file past the size limits (250,000 faces, 16,000,000 stored mesh triangles), or a missing unit.
  The kernels return only the count. Compare `area`, `faces` and the bounds with what you expect
  from the model.
- **Units.** Most CAD files are in millimetres and the hull solvers work in metres. Set flag `1`,
  or scale by `unitScale` yourself. With flag `1`, `tol` and `maxEdge` are in metres too.
- **`Kernel error (5)`** from `cad_tris` or `cad_faces` means `NT` or `NF` is smaller than the
  mesh. That happens when the options differ from the ones given to `cad_scan`.
- **Open models.** IGES hull files usually hold surfaces of one side with no deck. Flag `2` adds
  the other side, but the result is still open, `volume` means nothing for it, and
  `sdf_mesh_bake` needs a closed mesh. Faces of an open model are oriented consistently with each
  other, not necessarily outward: if the model looks inside out, or a closed body reports a
  negative `volume`, add flag `4`.
- **Tolerance drives the triangle count.** Halving `relTol` roughly doubles it. Above 4,000,000
  triangles the tolerance and `maxEdge` are loosened and a warning is counted; `info.tolerance`
  reports the value actually used. A `tol`, `relTol` or `maxEdge` that is negative or not a number
  counts as `0`.
- **Small features.** `relTol` is relative to the whole model. To resolve a detail that is small
  next to the model, give an absolute `tol` or a `maxEdge`.
