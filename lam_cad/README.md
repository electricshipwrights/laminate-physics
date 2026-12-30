# `lam_cad` — CAD Import (`cad_import.lamp`) & Parametric Geometry (`hull_cad.lamp`, `prop_cad.lamp`)

`lam_cad` groups the repository's three CAD geometry plugins:

- **`hull_cad.lamp`** ([`hull_cad.lay`](hull_cad.lay), [`hull_cad.guide.md`](hull_cad.guide.md)): Laminate `.lay` variational bicubic B-spline hull CAD engine, direct GPU Newton SDF baker, and watertight `MeshTri` generator (`package hydro.hull_cad`).
- **`prop_cad.lamp`** ([`prop_cad.lay`](prop_cad.lay), [`prop_cad.guide.md`](prop_cad.guide.md)): Laminate `.lay` marine propeller B-spline lofting and watertight blade mesh generator (`package hydro.prop_cad`).
- **`cad_import.lamp`** (native SwiftPM plugin, detailed below): reads **STEP** (AP203 / AP214 / AP242 B-rep), **IGES** 5.x, and **Rhino 3DM** (archive versions 2–8) files and returns an outward-oriented triangle mesh.

> **Cross-platform Rust alternative (Linux + macOS):** For CLI and declarative workflow pipelines outside Lam Studio, [`crates/lam-cad`](../crates/lam-cad) provides a pure-Rust, zero-external-CAD port of the same STEP / IGES / Rhino 3DM readers, NURBS tessellator, and orientation healer (PR #220). Invoke it directly with `lamx cad import hull.step -o hull.stl --metres --mirror-y` or as a `cad.import` step in `workflow.toml` (see [`docs/lamx.html`](../docs/lamx.html)).

## `cad_import.lamp`

Unlike `hull_cad.lamp`, `prop_cad.lamp`, and the other compiled `.lay` plugins in this repository, `cad_import.lamp` is a
SwiftPM package with no dependencies beyond Foundation (no Open CASCADE, no openNURBS): the three
file formats, NURBS evaluation, trimming, tessellation and zlib inflate are all implemented here.
It exports the same `lam_bundle_descriptor()` bundle ABI as compiled plugins, so Lam Studio loads
it unchanged. There is no Metal stage: the kernels are CPU code, and a call gives the same result
on a host's default (Metal) path and with `backend: 'c'`.

[`cad_import.guide.md`](cad_import.guide.md) is the guide for agents working in Lam Studio. It
ships inside the bundle as `guide.md`, and its worked example (a STEP sphere through `cad_scan`,
`cad_tris`, `cad_faces` and on into `sdf_mesh_eval_f32`) runs as written.

## Build and test

```sh
bazel build //lam_cad:cad_import_lamp        # -> bazel-bin/lam_cad/cad_import.lamp (also in //:studio_lamps)
bazel build //lam_cad:hull_cad_lamp //lam_cad:prop_cad_lamp  # compiled .lay CAD plugins
bazel test //lam_cad:hull_cad_c_test //lam_cad:prop_cad_c_test  # C99 corpus tests for hull_cad & prop_cad
lam_cad/package_lamp.sh [OUT_DIR]            # same cad_import bundle without Bazel (default lam_cad/.build/cad_import.lamp)
swift test --package-path lam_cad            # readers, tessellator, plugin ABI (macOS and Linux)
bazel test //scripts:test_cad_import_lamp    # end to end through the .lamp ABI and into sdf_mesh_bake (macOS)
```

`RobustnessTests` feeds the readers hostile files, and `testDamagedFixturesNeverCrash` damages
every fixture at random. It runs a few rounds by default; for a longer run:

```sh
CAD_FUZZ_ROUNDS=25000 CAD_FUZZ_LOG=/tmp/cad-fuzz-case.txt \
  swift test -c release -Xswiftc -enable-testing --package-path lam_cad --filter testDamagedFixturesNeverCrash
```

`CAD_FUZZ_LOG` names a file that always holds the fixture and round being run, which identifies
the input after a crash or a hang (`CAD_FUZZ_ONLY=<fixture>` then repeats that fixture alone).

The bundle is macOS-only, like every `.lamp`. The package itself also builds and passes its tests
on Linux with Swift 6.1 or newer (the Swift 6.0 compiler fails on the test target with a spurious
"circular reference"; CI pins 6.2).

## Kernels

All three kernels take the file as raw bytes plus the same four options:

| Input | Type | Meaning |
|---|---|---|
| `file` | `Buf[U8, NB]` | The file's bytes. The format is detected from the content, not the name. |
| `tol` | `F64` | Largest distance between mesh and surface, in output units. `0`: use `relTol`. |
| `relTol` | `F64` | Tolerance as a fraction of the bounding-box diagonal. `0`: `5e-4`. |
| `maxEdge` | `F64` | Longest triangle edge, in output units. `0`: no limit. |
| `flags` | `I32` | `1` convert to metres · `2` add the mirror image across `y = 0` · `4` reverse every triangle · `8` skip orientation healing |

Output units are the file's units, or metres with flag `1`.

| Kernel | Dims | Outputs |
|---|---|---|
| `cad.cad_scan` | `NB` | `info: CadInfo` |
| `cad.cad_tris` | `NB`, `NT` | `tris: Buf[F32, 9*NT]`, `face: Buf[I32, NT]`, `count: I32` |
| `cad.cad_faces` | `NB`, `NF` | `faces: Buf[I32, 4*NF]`, `count: I32` |

Call `cad_scan` first and size the other two from it (`NT ≥ info.triangles`, `NF ≥ info.faces`).
The parsed and tessellated model is cached by content and options, so the follow-up calls do not
read the file again. The cache holds the two most recent loads, each with a copy of its file
bytes (entries are matched by comparing the bytes, not a hash).

- `tris` holds nine floats per triangle (`ax ay az bx by bz cx cy cz`) with `(b − a) × (c − a)`
  pointing out of the solid. That is the Metal layout of `geom.sdf_mesh_bake.MeshTri[F32]`, so the
  buffer feeds `sdf_mesh_eval_f32` in [`lam_sdf_brick/sdf_mesh_bake.lay`](../lam_sdf_brick/sdf_mesh_bake.lay)
  without conversion.
- `face[i]` is the CAD face that triangle `i` came from. Triangles are grouped by face.
- `faces` has one row per face: layer index (`-1` if none), body index, first triangle, triangle count.
  A mesh stored in the file is one face, after the surfaces. With flag `2` the mirror image of a
  face follows it inside the same row, so the rows partition the triangles in order.
- Spare capacity is filled with zero-area triangles and face `-1`. A buffer smaller than the mesh
  is refused with `LAM_WEB_ERR_INVALID_ARG`.

`CadInfo` (112 bytes): `F64` `minX minY minZ maxX maxY maxZ area volume unitScale tolerance`, then
`I32` `triangles faces layers bodies format warnings reversedFaces status`.

| Field | Meaning |
|---|---|
| `unitScale` | Metres per unit of the returned coordinates (`1` with flag `1`). |
| `tolerance` | Chordal tolerance actually used, in output units. |
| `volume` | Signed enclosed volume; only meaningful for closed models. |
| `format` | `1` STEP · `2` IGES · `3` Rhino 3DM |
| `warnings` | Number of warnings (skipped entities, hidden objects, assumed units, …). The bundle ABI carries no strings; run the `cad-import` tool on the file to read them. |
| `reversedFaces` | Faces flipped by healing to make the orientation consistent. |
| `status` | `0` ok · `1` unrecognized or unsupported format · `2` malformed file · `3` nothing to tessellate |

A file that cannot be read is reported through `status`, not as a kernel error.

## What is read

| Format | Read | Left out (counted in `warnings`) |
|---|---|---|
| **STEP** | `MANIFOLD_SOLID_BREP`, `BREP_WITH_VOIDS`, `SHELL_BASED_SURFACE_MODEL`, `FACETED_BREP`, geometric sets; planes, cylinders, cones, spheres, tori, B-spline / Bézier surfaces (rational or not), surfaces of revolution and linear extrusion, rectangular trimmed surfaces; lines, circles, ellipses, parabolas, hyperbolas, B-spline, polyline, trimmed and composite edge curves; assemblies (`NEXT_ASSEMBLY_USAGE_OCCURRENCE`, `MAPPED_ITEM`); length units; layers | AP242 tessellated geometry, offset surfaces, swept surfaces with composite or unbounded profiles, edges that have only a parameter-space curve |
| **IGES** | Trimmed surfaces `144` / `143`, free surfaces `128` `120` `122` `118` `108`, manifold solids `186` / `514` / `510` with analytic surfaces `190`–`198`; curves `100` `102` `104` `106` `110` `112` `126`; transformation matrices `124`; units | Parametric spline surfaces `114`, offset surfaces `140`, conics other than standard-position ellipses, subfigure instances `408` / `412` / `414` (their geometry is not placed, and members of a subfigure definition `308` are not emitted on their own). Blanked (hidden) entities are skipped. |
| **3DM** | Breps (including Rhino's own class ids), NURBS / plane / revolution / sum surfaces, extrusions with holes and mitred ends, meshes (compressed and double-precision vertices), block instances with nested transforms, layers, units | SubD objects, version 1 archives, linked (external) blocks. Hidden objects and objects on hidden layers are skipped. |

Meshes stored in a file pass through unchanged. Faces of open models (IGES hull surfaces, for
example) carry no reliable orientation; healing orients them consistently across shared edges.

Reference files so far come from Open CASCADE (STEP, IGES), published hull IGES files, rhino3dm
and one Rhino 8 model. These STEP paths are implemented but have not met a reference file yet:
`FACETED_BREP` / `POLY_LOOP`, `VERTEX_LOOP`-only faces, `MAPPED_ITEM` placements, `TRIMMED_CURVE`
and `COMPOSITE_CURVE` edges, plane angles in degrees, and files from other CAD systems' writers.

## Limits and damaged files

The readers run inside the host process on files of unknown origin, so a file can end in a
`status` other than `0` or in skipped geometry (counted in `warnings`), but not in a trap, a stack
overflow or an allocation sized by a number the file merely states:

| Limit | Value | Past it |
|---|---|---|
| Faces in a model | 250,000 | further faces are skipped |
| Triangles in stored meshes | 16,000,000 | further meshes are skipped |
| Rhino block instances, STEP placements | 200,000 each | further ones are skipped |
| Pieces of one STEP edge or profile curve | 20,000 | the edge or profile is skipped |
| Nesting of Rhino chunks | 64 levels | the object is skipped |
| Compressed Rhino buffer | 1 GiB, and at most 1032 times its compressed size | the object is skipped |
| Coordinate or knot magnitude | `1e100` | the face or triangle is skipped |
| Spline weight | `1e-100` to `1e100` | the curve or surface is skipped |
| Spline degree | 255 | the curve or surface is skipped |
| Output triangles | 4,000,000 | `tol` and `maxEdge` are loosened |

References that loop back on themselves (a STEP `ORIENTED_FACE` wrapping itself, an IGES composite
curve that lists itself, a Rhino block inside its own definition) are cut where they repeat.
zlib streams are checked against their Adler-32 checksum. A `tol` below `1e-7` of the model's
size, or a `maxEdge` below 1/8192 of it, is raised to that value. One trim edge is sampled at no
more than 8,192 points beyond its curve's own knots, and the edges of one face at 32,768 together.

## Accuracy

Measured against analytic values and Open CASCADE mass properties, at `relTol = 1e-4`:

- The fixtures in [`Tests/CadImportTests/Fixtures`](Tests/CadImportTests/Fixtures) (closed-form
  solids in all three formats) are within `0.2%` in volume and area; `swift test` enforces that.
- Mesh-to-surface distance stays within the requested tolerance: a Rhino sphere pushed through
  `cad_tris` and `sdf_mesh_eval_f32` differs from the exact signed distance by at most the
  reported `tolerance`, on both the C and Metal backends.
- Published hull IGES files (not in this repository) against their documented displacement:
  KCS `+0.03%`, KVLCC2 `312,622.1` vs `312,622 m³`, JBC `2.7865` vs `2.7870 m³`, DTMB 5415
  `+1.8%` (that file's surfaces overlap).

## Command-line tool

The package also builds `cad-import`, which prints the same summary together with the warning
texts and can write a binary STL:

```sh
swift run -c release --package-path lam_cad cad-import hull.igs --rel-tol 1e-4 --metres --mirror-y --stl hull.stl --json
```

## Layout

| Path | Contents |
|---|---|
| `hull_cad.lay`, `hull_cad.guide.md`, `problems_hull_cad.json` | Variational bicubic B-spline hull CAD corpus, agent guide, and compact CI fixtures (`hull_cad.lamp`) |
| `prop_cad.lay`, `prop_cad.guide.md`, `problems_prop_cad.json` | Parametric propeller B-spline CAD corpus, agent guide, and compact CI fixtures (`prop_cad.lamp`) |
| `Sources/CadImport` | Readers (`StepReader`, `IgesReader`, `Rhino3dmReader`), NURBS and analytic surfaces, trimming, tessellation, healing |
| `Sources/CadImportPlugin` | The bundle descriptor, manifest, and the `call_c` and `encode_metal` entry points |
| `Sources/CLamBundleABI` | C declaration of the `.lamp` bundle ABI |
| `Sources/cad-import` | Command-line tool; also writes `manifest.json` / `kernels.metal` for packaging |
| `cad_import.guide.md`, `cad_import.guide.data.json` | Agent-facing guide shipped in the bundle, and the bytes of the STEP file its worked example reads (`Fixtures/nsph.step`) |
| `tools/gen_fixtures.sh` | Regenerates the test fixtures (Open CASCADE `DRAWEXE` and `rhino3dm`) |
