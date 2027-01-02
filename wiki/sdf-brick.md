+++
title = "SDFBrick"
slug = "sdf-brick"
category = "Methods & Formats"
summary = "Format-v2 two-level sparse-fine plus coarse signed-distance field brick shared across HullWave, InterFoam VOF, 6-DOF Seakeeping, LES, and GPU raymarch rendering."
aliases = ["SDF Brick", "SDFBrick v2", "sdf-brick", "signed-distance brick"]
nav_order = 1

[infobox]
subtitle = "Shared Geometry Representation"
[[infobox.rows]]
label = "Format"
value = "v2 two-level (sparse fine blocks + dense coarse)"
[[infobox.rows]]
label = "CLI creation"
value = "`lamx sdf bake`, `lamx hull solve`"
[[infobox.rows]]
label = "Interactive demo"
value = "[SDF Brick Explorer](sdf-brick-explorer.html)"
[[infobox.rows]]
label = "Used by"
value = "[[HullWave]], [[InterFoam VOF]], [[6-DOF Seakeeping]], `lamx les`, `lamx render`"
[[infobox.rows]]
label = "Sources"
value = "`lam_sdf_brick/`, `crates/lam-sdf/`"
+++

An **SDFBrick** is Laminate Physics's shared volumetric geometry format: a two-level signed-distance field (SDF) storing exact signed distance φ(**x**) to a hull or appendage surface (negative inside the solid, positive in the fluid, zero on the hull skin).

Rather than generating body-fitted unstructured meshes for each solver, every volumetric solver in `lamx`—including [[HullWave]], [[InterFoam VOF]], [[6-DOF Seakeeping]], [[Single-Phase LES]], and the headless/WebGL GPU raymarchers—queries the same format-v2 `SDFBrick` directly. For a hands-on visual walkthrough of how lookups and sparse block allocation work, see the [Interactive SDF Brick Explorer](sdf-brick-explorer.html).

## Two-level storage layout (format v2)

A dense uniform 3D grid fine enough to resolve a ship's bow stem, chine, or foil trailing edge would waste most of its memory on empty air and far-field water. Format-v2 `SDFBrick` splits the bounding box into two levels:

1. **Dense coarse grid:** Covers the full padded bounding box of the hull at low resolution, answering far-field distance queries cheaply without allocation.
2. **Sparse fine block pool:** Only 8<sup>3</sup> (or block-tiled) fine bricks straddling the zero-isosurface narrow band are allocated in a compact pool indexed by an indirection table.

On a typical 13 m hull at 50 mm fine spacing (`nootka_20t`), fewer than 900 fine blocks are active—keeping the gzipped brick around ~4 MB while giving smooth sub-cell gradients ∇φ via trilinear interpolation everywhere near the hull.

## How bricks are produced

Inside a [[workflow.toml]] pipeline, an `SDFBrick` can be produced in two ways:

- **Direct analytical bake from parametric CAD (`lamx hull solve`):** Setting `bake_direct_sdf = true` evaluates distance directly from the B-spline hull surface on GPU, simultaneously registering a watertight `.stl` mesh, station table, and format-v2 `SDFBrick` under a single `$id`.
- **Mesh baking from imported CAD (`lamx cad import` → `lamx sdf bake`):** Native Rust STEP, IGES, and Rhino 3DM import produces a watertight triangle mesh that `lamx sdf bake` bakes into a format-v2 brick on Metal GPU or C99 CPU.

## Why every solver shares one brick

- **Zero remeshing for 6-DOF motion:** In [[6-DOF Seakeeping]], rigid-body translations and rotations simply invert the `SE(3)` pose before sampling the static brick.
- **Smooth immersed normals:** [[GCIBM]] uses φ and ∇φ from the brick to locate exact sub-cell wall intersections, normal vectors, and curvature for pressure and wall-function boundary conditions.
- **Direct raymarching:** Both native Metal [[Visualization (render, serve, view)|`lamx render`]] and the browser WebGL2 [3D Interactive Results Viewer](results.html) raymarch the exact same `SDFBrick` that the physics solver saw, eliminating visual-vs-solver geometry mismatch.
