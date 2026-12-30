# `lam_cad` — Parametric Geometry (`hull_cad.lay`, `prop_cad.lay`) & CAD Test Fixtures

`lam_cad` houses the repository's Laminate `.lay` parametric CAD kernels and the shared STEP / IGES / Rhino 3DM golden test fixtures consumed by the pure-Rust CAD importer in [`crates/lam-cad/`](../crates/lam-cad/):

- **`hull_cad.lay`** (`package hydro.hull_cad`): Variational bicubic B-spline hull CAD engine, direct GPU Newton SDF baker (`f32`/`f64`), Envelope-Theorem `@grad` target pullback, and watertight `MeshTri` generator.
- **`prop_cad.lay`** (`package hydro.prop_cad`): Parametric marine propeller B-spline lofting and watertight blade mesh generator.
- **`fixtures/`** (`//lam_cad:fixtures`): Closed-form STEP (AP203/AP214/AP242), IGES 5.x, and Rhino 3DM (v2–v8) test geometry with exact volumes and areas for `//crates/lam-cad:lam_cad_test`. Regenerate with `lam_cad/tools/gen_fixtures.sh`.

## Build and test

```sh
# Parametric .lay corpora (VM, C99, Metal, @grad)
bazel test //lam_cad:hull_cad_c_test //lam_cad:hull_cad_grad_test //lam_cad:prop_cad_c_test

# Pure-Rust STEP / IGES / 3DM importer & tessellator (macOS and Linux)
bazel test //crates/lam-cad:lam_cad_test
```
