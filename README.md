# Laminate Physics

A collection of 3D marine hydrodynamics and CFD solvers written in [Laminate](https://github.com/electricshipwrights/laminate), ranging from fast hydrostatics and potential-flow panel methods to lattice Boltzmann turbulence, two-phase Volume-of-Fluid free-surface flow, and 6-DOF seakeeping.

Each solver is written as paired `.lam` / `.lay` modules that compile via `lam` to C99, Apple Metal compute shaders (including emulated `F64` via `df64`), reverse-mode gradients (`@grad`), and Swift 6 bindings.

- **[Rust CLI (`lamx`) &amp; TOML workflows](https://electricshipwrights.github.io/laminate-physics/lamx.html)** ([CLI crate](crates/lamx/)) — unified cross-platform Rust CLI, 33 single-process `workflow.toml` ops, canonical artifacts, and native Rust validation runners (`lamx validate`)
- **[Solver feature matrix](docs/SOLVERS.md)** ([web](https://electricshipwrights.github.io/laminate-physics/solvers.html)) — geometry inputs, degrees of freedom, differentiability, validation status, and run times
- **[Validation suite](validation/README.md)** ([web](https://electricshipwrights.github.io/laminate-physics/validation.html)) — analytic, DNS, and towing-tank reference benchmarks
- **[Hummingbird OpenFOAM benchmark](https://electricshipwrights.github.io/laminate-physics/hummingbird.html)** ([data](validation/literature/hummingbird_openfoam.json), [runner](scripts/validate_hummingbird.py)) — open NACRA F18 catamaran calm-water, 2-DOF trim, head-wave seakeeping, and T-foil RANS cross-code dataset
- **[SDF brick explainer](https://electricshipwrights.github.io/laminate-physics/sdf-brick.html)** — interactive overview of the signed-distance hull format used by the 3D grid solvers

## Solvers

The solvers progress from fast inviscid approximations to full 3D viscous and two-phase simulations.

### Hydrostatics and potential flow

| Package | Modules | Description |
|---|---|---|
| [`lam_hydro/`](lam_hydro/) | `hydrostatics.{lam,lay}` | Station-polygon hydrostatics (volume, $CB$, $BM_L$), implicit 1-DOF sinkage (`x.solves`), coupled 2-DOF sinkage–trim equilibrium (`Solver.converge`), and free-trim $GZ$ stability curves. Supports `@grad`. |
| [`lam_kochin/`](lam_kochin/) | `kochin_core`, `kochin` | `F64` 9-point Gauss–Legendre panel quadrature, Kochin/Havelock wave-resistance spectrum (`reduce2d`), and 2D Kelvin ship wake. Supports `@grad`. |
| [`lam_ad/`](lam_ad/) | `kochin_ad` | Reverse-mode shape gradients (`@grad`) from Havelock wave drag back to all 3D quad panel vertices via transposed 2D reductions. |
| [`lam_froude/`](lam_froude/) | `froude`, `froude_stage1` | 1-image and 4-image Katz–Plotkin quad source/doublet panel and trailing-wake influence kernels, `@grad` Jacobians, and split far-field/near-field BEM assembly. |
| [`lam_hullwave/`](lam_hullwave/) | `hullwave*`, `hullwave_grad*`, `prop_vlm_grad`, `self_propulsion` | 3D nonlinear σ-grid potential flow, 6-DOF seakeeping, dry-transom BC, WLS, VLM hydrofoils & propellers, self-propulsion, and `@grad` shape co-design directly on two-level SDF bricks. |

### Signed-distance geometry

| Package | Modules | Description |
|---|---|---|
| [`lam_sdf_brick/`](lam_sdf_brick/) | `sdf_brick_test.lay`, `sdf_raymarch.{lam,lay}` | Verification and `@grad` tests for $C^1$ quadratic B-spline SDF bricks and two-level sparse-fine/coarse hull atlases, plus 3 GPU sphere-tracing / cut-cell / adjoint renderers. |
| [`lam_sdf_foil/`](lam_sdf_foil/) | `sdf_foil_test.lay` | Analytic 2D/3D H105 hydrofoil section and finite-span planform SDFs, hybrid hull-brick + foil CSG composition, and `@grad` verification kernels. |

### CAD import

| Package | Modules | Description |
|---|---|---|
| [`lam_cad/`](lam_cad/) | `cad_import.lamp` (Swift) | Native plugin that reads STEP, IGES, and Rhino 3DM files and returns outward-oriented `MeshTri[F32]` triangles within a requested chordal tolerance, ready for `lam_sdf_brick/sdf_mesh_bake.lay`. Pure Swift (no Open CASCADE / openNURBS); kernels `cad_scan`, `cad_tris`, `cad_faces` run on the CPU. |

### Single-phase viscous flow (Lattice Boltzmann)

| Package | Modules | Description |
|---|---|---|
| [`lam_les/`](lam_les/) | `les` | 3D hybrid regularized `D3Q19` LBM with scale-normalized Vreman (2004) and WALE (1999) algebraic subgrid-scale LES closures. |

*(Superseded solvers [`archive/lam_urans/`](archive/lam_urans/), [`archive/lam_wave_ib/`](archive/lam_wave_ib/), and [`archive/lam_rankine/`](archive/lam_rankine/) are preserved under [`archive/`](archive/README.md) and excluded from Bazel / `//:studio_lamps`; see [`AGENTS.md`](AGENTS.md) for preferred vs. superseded pipelines and kernels.)*

### Two-phase free-surface flow and seakeeping

| Package | Modules | Description |
|---|---|---|
| [`lam_vof/`](lam_vof/) | `vof3d` | 3D Geometric VOF (27-point MYC-PLIC + Strang-symmetric Weymouth–Yue split, `0.41%` $128^3$ LeVeque $L_1$ error at `p = 2.03`, `1,074 MCUPS` on M4 Max), 2-pass Zalesak–MULES + Iso-Weller/CICSAM, and `@grad` differentiable two-level evolution. |
| [`lam_interfoam/`](lam_interfoam/) | `interfoam` | 3D air–water (`833:1` density ratio) `interFoam`-style solver with 5-level sync-free MG & 8-level FV MG-PCG pressure projection, 3D Geometric MYC-PLIC or CICSAM–MULES VOF, optional Schnerr–Sauer (2001) + Reboud (1998) cavitation for submerged 2-phase liquid/vapor flows (`if2_sdf_mom_{les,sst}_cav_predict`, `if4_sdf_prgh_{mg,poisson_pcg}_cav`, `if5_sdf_cav_vof_vel_step`; do not enable on air–water free-surface meshes), switchable Menter `k-ω SST`, Vreman LES, or SA-URANS, and Spalding wall-law shear (voxel masks or SDF cut-cells). |
| [`lam_seakeeping/`](lam_seakeeping/) | `seakeeping` | 3D two-phase 6-DOF vessel-in-waves seakeeping with smooth cut-cell apertures (analytic `SE(3)`, two-level SDF bricks, and H105 foils), multigrid-PCG pressure projection, regular Stokes and JONSWAP irregular seas, and differentiable in-kernel 6-DOF FSI rollouts (`@grad`). |

## Shared standard library (`stdlib/`)

All packages import shared `.lam` and `.lay` modules via `import stdlib.<module>.*` (resolved through [`laminate.toml`](laminate.toml)):

| Module | Contents |
|---|---|
| [`stdlib/core.lam`](stdlib/core.lam) | Precision-polymorphic scalar math (`clamp`, `lerp`, `smooth5`, `harmMean`, `lnPos`, `softplusMin`, `atan2Of`) |
| [`stdlib/vec.lam`](stdlib/vec.lam) | 2D complex phasors (`Complex`), `Vec3`, `3×3` tensors (`Mat3`), and `SE(3)` unit quaternions |
| [`stdlib/stencil3d.lay`](stdlib/stencil3d.lay) | Zero-copy `shift3d` periodic and zero-halo 3D neighbor views |
| [`stdlib/rootfind.lam`](stdlib/rootfind.lam) | 12-step Pegasus bracketed root-finder paired with `x.solves` IFT differentiation |
| [`stdlib/waves.lam`](stdlib/waves.lam) | Linear/Havelock dispersion, 2nd-order directional Stokes wave kinematics, and smooth `@grad`-differentiable wave-maker helpers |
| [`stdlib/panels.lam`](stdlib/panels.lam), [`panels.lay`](stdlib/panels.lay) | 9-point curved-quad Gauss–Legendre quadrature, Froude free-surface reflections, and exact Katz–Plotkin triangle/quad potentials |
| [`stdlib/turbulence.lam`](stdlib/turbulence.lam) | Spalart–Allmaras damping/strain invariants and Vreman / WALE algebraic SGS closures |
| [`stdlib/lbm.lam`](stdlib/lbm.lam), [`lbm.lay`](stdlib/lbm.lay) | `D3Q19` Hermite moments, equilibrium, regularized stress reconstruction, view-based streaming, bounce-back, and sponge relaxation |
| [`stdlib/vof.lam`](stdlib/vof.lam), [`vof.lay`](stdlib/vof.lay) | `833:1` air–water mixture properties, 3D Geometric MYC-PLIC + Weymouth–Yue, projected CICSAM + Zalesak–MULES (solenoidal & non-solenoidal), and Schnerr–Sauer (2001) cavitation + Reboud (1998) damping |
| [`stdlib/cutcell.lay`](stdlib/cutcell.lay) | Precision-polymorphic `[T: Float]` 3D cut-cell FVM/Poisson operators, boundary and sponge tags, and matrix-free Exact-Galerkin multigrid V-cycle preconditioners |
| [`stdlib/sdf_brick.lam`](stdlib/sdf_brick.lam), [`sdf_brick.lay`](stdlib/sdf_brick.lay) | $C^1$ quadratic B-spline SDF bricks, two-level sparse-fine/coarse sampling, `SE(3)` poses, smoothstep cut-cell weights, and analytical pullbacks |
| [`stdlib/sdf_foil.lam`](stdlib/sdf_foil.lam), [`sdf_foil.lay`](stdlib/sdf_foil.lay) | Analytic 2D/3D H105 hydrofoil SDFs and hybrid hull-brick + foil CSG composition |
| [`stdlib/rigid6dof.lam`](stdlib/rigid6dof.lam), [`rigid6dof.lay`](stdlib/rigid6dof.lay) | `[T: Float]` 6-DOF symplectic Newton–Euler quaternion integrator with mooring springs and per-DOF masking (`@grad`) |
| [`stdlib/tests.lam`](stdlib/tests.lam), [`tests.lay`](stdlib/tests.lay) | Unit and finite-difference gradient tests for the shared library |

## Quickstart

### 1. Install `lam`

Install the compiler from [`electricshipwrights/laminate`](https://github.com/electricshipwrights/laminate) (requires Go 1.23+):

```bash
go install github.com/electricshipwrights/laminate/cmd/lam@latest
```

[`laminate.toml`](laminate.toml) records the tested compiler commit. You can also point scripts at a local binary via `LAM_BIN=/path/to/lam` or by placing `lam` in the repository root.

### 2. Run kernel checks

You can run checks either through Bazel (recommended for parallel execution and cross-worktree artifact/test caching; see [`docs/BAZEL.md`](docs/BAZEL.md)) or directly via `scripts/check_all.py`:

```bash
# Bazel (install Bazelisk via `brew install bazelisk`; auto-builds pinned `lam`)
bazel test --config=fast //...        # Fast VM checks + build-graph sync + fast tests
bazel test --config=c99 //...         # VM + C99 parity + C99 focused & validation suites
bazel test --config=metal //...       # Live Apple Silicon Metal GPU checks (macOS)
bazel test --config=grad //...        # Exhaustive @grad FD + VJP parity
bazel test --config=swift //...       # Swift 6 Metal bindings codegen (all 16 corpora)
```

Or run `scripts/check_all.py` directly (checks `stdlib/tests.lay`, all 14 `lam_*` fixture suites, and compile-only verification for `lam_sdf_brick/sdf_raymarch.lay`):

```bash
# Fast VM verification across all 16 suites
python3 scripts/check_all.py

# Compare VM against compiled C99 (-O3 -ffp-contract=off)
python3 scripts/check_all.py --backend both

# Compare VM, C99, and Apple Metal GPU (macOS)
python3 scripts/check_all.py --backend all

# Finite-difference gradient checks (@grad) and Swift 6 Metal bindings compilation
python3 scripts/check_all.py --backend c --grad --target-swift
```

### 3. Run the unified Rust CLI (`lamx`) &amp; workflows

All preferred solvers, CAD import (STEP/IGES/3DM), SDF baking, `@grad` optimization loops, and fast validation suites are packaged in one Bazel-built Rust binary (`//crates/lamx:lamx`; see the [Rust CLI &amp; Workflows guide](https://electricshipwrights.github.io/laminate-physics/lamx.html)):

```bash
# Build the unified CLI (opt Rust + -O3 C99 + Apple Metal on macOS)
bazel build --compilation_mode=opt //crates/lamx:lamx

# Inspect domains, embedded guides, and JSON schemas
bazel run --compilation_mode=opt //crates/lamx:lamx -- list
bazel run --compilation_mode=opt //crates/lamx:lamx -- guide workflow

# Run native Rust validation suites (~1.5 s total with live Metal GPU parity)
bazel run --compilation_mode=opt //crates/lamx:lamx -- validate all --tier fast --bench-gpu
```

### 4. Run physical validation

```bash
# Analytic, hydrostatics, Kochin, and AD validation suite (M1)
python3 scripts/run_validation.py

# Multi-solver towing-tank & wind-tunnel literature validation suite
python3 scripts/validate_literature_suite.py
```

### 5. Profile or compile individual solvers

```bash
# Static/dynamic op counts, GPU dispatches, and memory usage
lam stats -corpus lam_kochin/kochin.lay -problems lam_kochin/problems.json

# Generate Swift 6 Metal bindings
lam compile -target swift lam_kochin/kochin.lay -out /tmp/kochin_swift
```

## Validation and performance

Full scorecards, reference citations, and caveats live in [`docs/SOLVERS.md`](docs/SOLVERS.md) and [`validation/README.md`](validation/README.md). The current measured state of every suite, regenerated by `python3 scripts/scorecard.py all`, is [`validation/SCORECARD.md`](validation/SCORECARD.md).

**Validated against exact solutions, DNS, or lab data:**
- **Hydrostatics (`lam_hydro`):** Matches exact Scribanti wall-sided formulas (`2.7e-16`) and Southampton NPL 10-model hull tables (`< 2.1%` error in $C_B$).
- **Wave resistance and AD (`lam_kochin`, `lam_ad`):** Matches the thin-ship Michell integral within `0.38%`, NPL 4b catamaran interference within `10.3%` of towing-tank data, and 64-bit central finite differences within `5.1e-7` across 8,064 vertex coordinates.
- **Panel influences (`lam_froude`):** Matches exact Katz–Plotkin near-field potentials to `7.5e-14`.
- **Turbulence (`lam_les`):** Tracks `256³` spectral DNS kinetic-energy decay on the $Re = 1600$ 3D Taylor–Green Vortex (`0.0011–0.0017` RMSE).
- **Two-phase free surface (`lam_interfoam`):** Matches the SPHERIC Test 2 / MARIN dam-break wave gauges (`H4`/`H2` `5.57`/`14.48 mm` RMSE & `0.393 kPa` plateau w/ consistent Geometric PLIC, `5.5–5.9`/`13.9–15.0 mm` w/ CICSAM; 25 ms-averaged `P1` peak `8.93` CICSAM-LES / `8.44` SA / `10.86` PLIC-LES vs. `9.76 kPa` lab average, raw PLIC `P1` `10.68 kPa` `+9.4%`), retains **`96.9%` (`3.15%` loss)** 3-period progressive Stokes wave amplitude with start-of-step consistent mass-momentum PLIC (`96.6%` / `3.38%` loss SA, `4.2×` less damping than CICSAM LES under matched Jacobi-16), conserves volume within `4.3e-4` on MARIN 573k, and validates optional Schnerr–Sauer + Reboud cavitation on a submerged 2D NACA 0015 hydrofoil (`α = 6°`, `Re = 1.6e6`, `c/Δx = 48`, `17/17` checks on Metal GPU + C99 with zero faults and unclipped `max_Co_axis = 0.133–0.183 << 0.33`; live MG `4.57e-5` & MG-PCG `2.73e-5` pressure parity): monotonic cavity growth `Lc/c = 0.000 → 0.066 → 0.165 → 0.842 → 1.348 → 2.053 → 2.741` across `σ = 3.5 → 0.6`, cavity-core pressure pinned within `0.13%–1.35%` of `-σ` across developed cavities (`Cp_cav = -1.520..-0.601` LES, `-1.002` persisted-aux SST at `σ = 1.0`), and physical lift camber bump (`CL = 0.691 → 0.796` at `σ = 1.2`) followed by supercavitation lift breakdown (`0.471 → 0.231 → 0.013`).

**Partial or still uncalibrated:**
- `lam_les` severely under-predicts absolute hydrofoil lift on coarse staircase grids; the newer SDF cut-cell + Spalding wall-model kernels are not yet drag-calibrated against lab data.
- `lam_seakeeping` matches Journée (1992) Table 8-IV Wigley IV EFD on 10/11 `--strict` targets at `dx = 3.75 cm`, analytic hydrostatics, and 4/4 irregular JONSWAP `H_s` targets, while broader hull/heading EFD remains in progress.

**Representative run times** (measured on `origin/main`, Apple M4 Max; see [`docs/SOLVERS.md`](docs/SOLVERS.md) §6 for details):

| Solver | Wall time | Backend | Workload |
|---|---:|---|---|
| `lam_hydro` | `~6 ms` | Metal (`df64`) | 4,096-angle 2-DOF $GZ$ curve |
| `lam_kochin` | `~5 ms` | Metal (`df64`) | 256 panels × 1,024 modes + 4,096-pt Kelvin wake |
| `lam_ad` | `~14 ms` | Metal (`df64`) | 3,072-vertex `@grad` wave-drag pullback |
| `lam_froude` | `~1.3 ms` | Metal (`f32`) | `806×806` far-field + `19.5k` near-field + wake assembly |
| `lam_hullwave` | `~0.25 s` | Metal (`f32`/`df64`) | Direct steady nonlinear Wigley solve (`180k` nodes `40 mm`) |
| `lam_les` | `~0.5 s` | Metal (`f32`) | 2,600-step tandem foil wake (`332k` cells, `1,906 MLUPS`) |
| `lam_interfoam` | `~3.3 s` | Metal (`f32`) | `1.11M`-cell breaking hydrofoil (480 steps) |
| `lam_seakeeping` (`seakeeping_strip`) | `~2.9 ms` | Metal (`df64`) | 1,024-query 6-DOF RAO polar (`179.9×` GPU speedup) |
| `lam_seakeeping` | `~46 s` | Metal (`f32`) | 60 s irregular sea (`12k` steps, `164k` 4-wall basin) |
| `lam_seakeeping` (`@grad`) | `~15 s` | C99 (`F64`) | 8-iteration differentiable 3D shape optimization (`24×12×12`) |

## License

Laminate Physics source code, scripts, and documentation are available under the [MIT License](LICENSE). Third-party raw CAD models and experimental data archives preserved under [`validation/sources/`](validation/sources/LICENSE_AUDIT.md) are explicitly excluded from the MIT grant and remain governed by their respective upstream licenses (including `CC0-1.0`, `CC-BY-4.0`, `MIT`, US Government Public Domain, `CC-BY-NC-4.0` for `validation/sources/dsyhs/walker2024_dsyhs.zip`, and `GPL-3.0-or-later` for `validation/sources/dtc/DTC-scaled.stl.gz`); see [`validation/sources/LICENSE_AUDIT.md`](validation/sources/LICENSE_AUDIT.md) for the complete manifest.
