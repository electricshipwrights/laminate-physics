# Laminate Physics

A collection of 3D marine hydrodynamics and CFD solvers written in [Laminate](https://github.com/electricshipwrights/laminate), ranging from fast hydrostatics and potential-flow panel methods to lattice Boltzmann turbulence, two-phase Volume-of-Fluid free-surface flow, and 6-DOF seakeeping.

Each solver is written as paired `.lam` / `.lay` modules that compile via `lam` to C99, Apple Metal compute shaders (including emulated `F64` via `df64`), reverse-mode gradients (`@grad`), and Swift 6 bindings.

- **[Rust CLI (`lamx`) & TOML workflows](https://electricshipwrights.github.io/laminate-physics/lamx.html)** ([CLI crate](crates/lamx/)) — unified cross-platform Rust CLI (11 crates), 41 single-process `workflow.toml` ops, canonical artifacts, headless `lam-render` visualization (PNG, APNG, storyboards, `.vtr`, Surface Nets), and 11 native Rust validation runners (`lamx validate`)
- **[Unified hydrodynamic solver architecture](https://electricshipwrights.github.io/laminate-physics/hydro-architecture.html)** ([`docs/hydro-architecture.html`](docs/hydro-architecture.html)) — shared `stdlib` core across `lam_hullwave`, `lam_interfoam`, and `lam_seakeeping`, Stage-2 hybrid stretched VOF kernels, and zero-translation HullWave→VOF warm-start
- **[Solver feature matrix](docs/SOLVERS.md)** ([web](https://electricshipwrights.github.io/laminate-physics/solvers.html)) — geometry inputs, degrees of freedom, differentiability, validation status, and run times
- **[Validation suite](validation/README.md)** ([web](https://electricshipwrights.github.io/laminate-physics/validation.html)) — ASME V&V 20 code/solution verification, 4-tier Validation Hierarchies & PIRT tables ([`validation/VV_HIERARCHY.md`](validation/VV_HIERARCHY.md)), and towing-tank / wind-tunnel benchmarks
- **[Hummingbird OpenFOAM benchmark](https://electricshipwrights.github.io/laminate-physics/hummingbird.html)** ([data](validation/literature/hummingbird_openfoam.json), [runner](scripts/validate_hummingbird.py)) — open NACRA F18 catamaran calm-water, 2-DOF trim, head-wave seakeeping, and T-foil RANS cross-code dataset
- **[SDF brick explainer](https://electricshipwrights.github.io/laminate-physics/sdf-brick.html)** — interactive overview of the signed-distance hull format used by the 3D grid solvers

## Solvers

The solvers progress from fast inviscid approximations to full 3D viscous and two-phase simulations.

### Hydrostatics and potential flow

| Package | Modules | Description |
|---|---|---|
| [`lam_hydro/`](lam_hydro/) | `hydrostatics.{lam,lay}`, `hull_roll_opt.lay` | Watertight triangle-mesh (`MeshTri[F64]`) + `SE(3)` hydrostatics (volume, $CB$, $S_{\text{wet}}$, $A_{\text{wp}}$, $BM_T$, $BM_L$), 1-DOF/2-DOF equilibrium (`Solver.converge`), free-trim $GZ$ stability curves, and `@grad` roll-damping co-design. |
| [`lam_cad/`](lam_cad/) | `cad_import.lamp` (Swift), `hull_cad.lay`, `prop_cad.lay` | Pure-Swift STEP/IGES/3DM importer (`cad_scan`, `cad_tris`, `cad_faces` → outward `MeshTri[F32]` for `sdf_mesh_bake.lay`, no Open CASCADE / openNURBS), variational bicubic B-spline hull CAD + direct GPU Newton SDF baker (`f32`/`f64`), and watertight 3D propeller blade CAD. |
| [`lam_froude/`](lam_froude/) | `froude`, `froude_stage1` | 1-image and 4-image Katz–Plotkin quad source/doublet panel and trailing-wake influence kernels, `@grad` Jacobians, and split far-field/near-field BEM assembly. |
| [`lam_hullwave/`](lam_hullwave/) | `hullwave*`, `hullwave_grad*`, `prop_vlm_grad`, `self_propulsion` | 3D nonlinear σ-grid potential flow, 6-DOF seakeeping, wet-to-dry transom BC, catamaran tunnel WLS, VLM hydrofoils & propellers, self-propulsion, and `@grad` shape co-design directly on two-level SDF bricks. |

### Signed-distance geometry

| Package | Modules | Description |
|---|---|---|
| [`lam_sdf_brick/`](lam_sdf_brick/) | `sdf_mesh_bake.lay`, `sdf_brick_test.lay`, `sdf_raymarch.{lam,lay}` | GPU watertight triangle-mesh SDF baker (`sdf_mesh_bake.lay`), verification and `@grad` tests for $C^1$ quadratic B-spline SDF bricks and two-level sparse-fine/coarse hull atlases, plus 3 GPU sphere-tracing / cut-cell / adjoint renderers. |
| [`lam_sdf_foil/`](lam_sdf_foil/) | `sdf_foil_test.lay` | Analytic 2D/3D H105 hydrofoil section and finite-span planform SDFs, hybrid hull-brick + foil CSG composition, and `@grad` verification kernels. |

### Single-phase viscous flow (Lattice Boltzmann)

| Package | Modules | Description |
|---|---|---|
| [`lam_les/`](lam_les/) | `les` | 3D hybrid regularized `D3Q19` LBM with scale-normalized Vreman (2004) and WALE (1999) algebraic subgrid-scale LES closures. |

*(Superseded solvers [`archive/lam_urans/`](archive/lam_urans/), [`archive/lam_wave_ib/`](archive/lam_wave_ib/), [`archive/lam_rankine/`](archive/lam_rankine/), [`archive/lam_kochin/`](archive/lam_kochin/), and [`archive/lam_ad/`](archive/lam_ad/) are preserved under [`archive/`](archive/README.md) and excluded from Bazel / `//:studio_lamps`; see [`AGENTS.md`](AGENTS.md) for preferred vs. superseded pipelines and kernels.)*

### Two-phase free-surface flow and seakeeping

| Package | Modules | Description |
|---|---|---|
| [`lam_vof/`](lam_vof/) | `vof3d` | 3D Geometric VOF (27-point MYC-PLIC + Strang-symmetric Weymouth–Yue split, `0.41%` $128^3$ LeVeque $L_1$ error at `p = 2.03`, `1,074 MCUPS` on M4 Max), 2-pass Zalesak–MULES + Iso-Weller/CICSAM, and `@grad` differentiable two-level evolution. |
| [`lam_interfoam/`](lam_interfoam/) | `interfoam` | 3D air–water (`833:1` density ratio) `interFoam`-style solver with 5-level sync-free MG & 8-level FV MG-PCG pressure projection, 3D Geometric MYC-PLIC or CICSAM–MULES VOF, optional Schnerr–Sauer (2001) + Reboud (1998) cavitation for submerged 2-phase liquid/vapor flows (`if2_sdf_mom_{les,sst}_cav_predict`, `if4_sdf_prgh_{mg,poisson_pcg}_cav`, `if5_sdf_cav_vof_vel_step`; do not enable on air–water free-surface meshes), switchable Menter `k-ω SST`, Vreman LES, or SA-URANS, and Spalding wall-law shear (voxel masks or SDF cut-cells). |
| [`lam_seakeeping/`](lam_seakeeping/) | `seakeeping`, `seakeeping_fsi_grad`, `seakeeping_strip` | 3D two-phase 6-DOF vessel-in-waves seakeeping with smooth cut-cell apertures (analytic `SE(3)`, two-level SDF bricks, and H105 foils), stretched grids & Stage-2 hybrid `k-ω SST` + MYC-PLIC + MG-PCG, regular Stokes and JONSWAP irregular seas, differentiable in-kernel 6-DOF FSI rollouts (`seakeeping_fsi_grad.lay`, `@grad`), and fast 6-DOF frequency-domain STF strip theory (`seakeeping_strip.lay`, `@grad`). |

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
| [`stdlib/vof.lam`](stdlib/vof.lam), [`vof.lay`](stdlib/vof.lay) | `833:1` air–water mixture properties, 3D Geometric MYC-PLIC + Weymouth–Yue (uniform & stretched), projected CICSAM + Zalesak–MULES (solenoidal & non-solenoidal), and Schnerr–Sauer (2001) cavitation + Reboud (1998) damping |
| [`stdlib/cutcell.lam`](stdlib/cutcell.lam), [`cutcell.lay`](stdlib/cutcell.lay) | Precision-polymorphic `[T: Float]` sharp fluid-side GCIBM & 3D cut-cell FVM/Poisson operators, unified stretched VOF + `k-ω SST` + GCIBM helpers (#227/#229), boundary and sponge tags, and matrix-free Exact-Galerkin multigrid V-cycle preconditioners |
| [`stdlib/mesh.lay`](stdlib/mesh.lay) | Canonical watertight triangle-mesh (`MeshTri[F32]`/`MeshTri[F64]`) + `SE(3)` Divergence/Green's Theorem hydrostatics and GPU widening helpers (PR #256) |
| [`stdlib/roll_damping.lam`](stdlib/roll_damping.lam) | `@grad`-differentiable Kato skin-friction, Ikeda (1977) sectional eddy, forward-speed hull lift, and bilge-keel roll-damping closures (PR #194) |
| [`stdlib/sdf_brick.lam`](stdlib/sdf_brick.lam), [`sdf_brick.lay`](stdlib/sdf_brick.lay) | $C^1$ quadratic B-spline SDF bricks, two-level sparse-fine/coarse sampling, unified curved-hull SDF & `SE(3)` pose helpers (#227), smoothstep cut-cell weights, and analytical pullbacks |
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
bazel test --config=swift //...       # Swift 6 Metal bindings codegen (all 29 active Bazel corpora)
```

Or run `scripts/check_all.py` directly (checks **28 suites**: `stdlib/tests.lay`, 26 `lam_*` fixture suites, and compile-only verification for `lam_sdf_brick/sdf_raymarch.lay`; the 29th active Bazel `lam_corpus` is `lam_froude/froude_stage1.lay`):

```bash
# Fast VM verification across all 28 check_all.py suites
python3 scripts/check_all.py

# Compare VM against compiled C99 (-O3 -ffp-contract=off)
python3 scripts/check_all.py --backend both

# Compare VM, C99, and Apple Metal GPU (macOS)
python3 scripts/check_all.py --backend all

# Finite-difference gradient checks (@grad) and Swift 6 Metal bindings compilation
python3 scripts/check_all.py --backend c --grad --target-swift
```

### 3. Run the unified Rust CLI (`lamx`) & workflows

All preferred solvers, CAD import (STEP/IGES/3DM), SDF baking, `@grad` optimization loops (`hullwave.opt`, `seakeeping.fsi_opt`), multi-fidelity HullWave→VOF warm-start (`seakeeping.multifidelity`), headless CFD/wave rendering (`lam-render`: PNG, APNG, storyboards, `.vtr`, `render.sequence`, `view play`), and 11 native Rust validation suites are packaged in one Bazel-built Rust binary (`//crates/lamx:lamx`, 11 workspace crates, 41 `workflow.toml` ops; see the [Rust CLI & Workflows guide](https://electricshipwrights.github.io/laminate-physics/lamx.html)):

```bash
# Install prebuilt standalone `lamx` + validation data (macOS arm64 & Linux x86_64)
curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash
# Optional: also install the embedded agent SKILL.md (agents | claude | gemini | all)
curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash -s -- --install-skill agents

# Or build & install from source via Bazel
bazel run -c opt //:install_lamx -- --install-skill agents

# Check environment, list ops/guides, and view embedded skill instructions
lamx doctor
lamx list
lamx guide workflow
lamx skill

# Run native Rust validation suites (11 suites, live Metal GPU parity)
lamx validate all --tier fast --bench-gpu

# Render CFD / free-surface visualizations and preview snapshot sequences
lamx render --help
lamx view play --help

# Run the full Rust crate test suite
bazel test -c opt --config=rust //...
```

### 4. Run physical validation & V&V verification

```bash
# Analytic panel and hydrostatics verification suite (M1)
python3 scripts/run_validation.py

# Multi-solver towing-tank & wind-tunnel empirical validation suite
python3 scripts/validate_literature_suite.py

# ASME V&V 20 code verification (MMS + BC/symmetry/shift consistency) & 3-grid Roache GCI solution verification
python3 scripts/validate_mms_and_consistency.py --backend c
python3 scripts/validate_solution_verification.py --backend c

# Active kernel SQE verification coverage gate (283/285 active kernels, 59/61 @grad CI)
python3 bazel/check_verification_coverage.py

# Fast native Rust validation runners & automated V&V scorecard
lamx validate all --tier fast
python3 scripts/scorecard.py check
```

See [`validation/verification/README.md`](validation/verification/README.md) for the code/solution verification methodology and [`validation/VV_HIERARCHY.md`](validation/VV_HIERARCHY.md) for the 4-tier Validation Hierarchies and PIRT tables.

### 5. Profile or compile individual solvers

```bash
# Static/dynamic op counts, GPU dispatches, and memory usage
lam stats -corpus lam_hydro/hydrostatics.lay -problems lam_hydro/problems.json

# Generate Swift 6 Metal bindings
lam compile -target swift lam_hydro/hydrostatics.lay -out /tmp/hydro_swift
```

## Validation and performance

Full scorecards, reference citations, and caveats live in [`docs/SOLVERS.md`](docs/SOLVERS.md), [`validation/README.md`](validation/README.md), [`validation/verification/README.md`](validation/verification/README.md), and [`validation/VV_HIERARCHY.md`](validation/VV_HIERARCHY.md). The current measured state of every suite — separating **ASME V&V 20 code/solution verification** ($E_3, E_4$: Method of Manufactured Solutions, 3-grid Roache GCI uncertainty bounds, SQE kernel coverage across 283/285 active kernels & 10 strong-sense specs) from **empirical physical validation** ($E_1, E_2$, organized into 4-tier Validation Hierarchies & PIRT tables across 36 structured JSON datasets / 61 source archives) — is regenerated by `python3 scripts/scorecard.py all` in [`validation/SCORECARD.md`](validation/SCORECARD.md).

**Validated against exact solutions, DNS, or lab data:**
- **Hydrostatics (`lam_hydro`):** Matches exact Scribanti wall-sided formulas (`2.4e-16`), smooth Wigley analytical hydrostatics (`0.06%` $V$, `0.033%` $BM_L$), Southampton NPL 10-model hull tables (`0.045%` error in $C_B$, `0.30%` slenderness), and Hummingbird NACRA F18 (`0.00%` $V$/LCB) on closed `MeshTri[F64]` + `SE(3)` poses, plus `@grad` roll-damping co-design (`hull_roll_opt.lay`, VJP vs. FD `3.35e-10`).
- **Panel influences (`lam_froude`):** Matches exact Katz–Plotkin near-field potentials to `7.5e-14`.
- **Nonlinear potential flow, wet-to-dry transom & catamaran tunnels (`lam_hullwave`):** Matches Kajitani Wigley (`6/6`), **wet-to-dry transom** hulls (#224: Southampton NPL 4b `9/9`, R/V Athena 5365 `10/10`, DTMB 5415 `2/2`, Series 60 `4/4`), **Southampton NPL 4b catamaran tunnel series** (`20/20` at `5.8%` MAPE across `s/L = 0.2–0.5`, extended to 6-DOF waves and dual-focus VOF warm-start in #226/#231/#252/#262: `1.23×` settling speedup, `-73%` heave overshoot), Hummingbird `HB-3b` (`3/3` vs. OpenFOAM), and Journée Wigley IV EFD (`5/6` wavelengths).
- **Turbulence (`lam_les`):** Tracks `256³` spectral DNS kinetic-energy decay on the $Re = 1600$ 3D Taylor–Green Vortex (`0.0011–0.0017` RMSE; 3-grid solution verification $E_k$ observed order $\tilde{p} = 2.141$).
- **Two-phase free surface, stretched hydrofoils & cavitation (`lam_interfoam`):** Matches the SPHERIC Test 2 / MARIN dam-break wave gauges (`H4`/`H2` `5.57`/`14.48 mm` RMSE & `0.393 kPa` plateau w/ consistent Geometric PLIC, `5.5–5.9`/`13.9–15.0 mm` w/ CICSAM; 25 ms-averaged `P1` peak `8.93` CICSAM-LES / `8.44` SA / `10.86` PLIC-LES vs. `9.76 kPa` lab average, raw PLIC `P1` `10.68 kPa` `+9.4%`), retains **`96.9%` (`3.15%` loss)** 3-period progressive Stokes wave amplitude with start-of-step consistent mass-momentum PLIC (`96.6%` / `3.38%` loss SA, `4.2×` less damping than CICSAM LES under matched Jacobi-16), and conserves volume within `4.3e-4` on MARIN 573k. On rectilinear stretched grids with sharp fluid-side GCIBM + `k-ω SST`, **flow-parallel curvature reconstruction & LE stretching (#230)** closes the hydrofoil cut-cell drag gap (**3D AMC NACA 0009** `8/9` `(C_L, C_M, C_D+disk)` targets met on `s128` `2.56M`, `C_D+disk` within `+0.7%..+12.7%`; 3D NACA 0012 Helmbold `AR=4/6` `+2.9%/+2.8%`; DARPA SUBOFF AFF-1 `+0.9%..+7.6%`; Glasgow SWATH 3 & 1 `16/16`; 12-case wet-to-dry transom ships `42/48`). Optional Schnerr–Sauer + Reboud cavitation validates on a submerged 2D NACA 0015 hydrofoil (`17/17` checks on Metal GPU + C99, cavity-core pressure pinned within `0.13%–1.35%` of `-σ`).

**Partial or still uncalibrated:**
- `lam_les` severely under-predicts absolute hydrofoil lift on coarse staircase grids; the newer SDF cut-cell + Spalding wall-model kernels are not yet drag-calibrated against lab data.
- `lam_seakeeping` matches Journée (1992) Table 8-IV Wigley IV EFD on 10/11 `--strict` targets at `dx = 3.75 cm`, analytic hydrostatics, 4/4 irregular JONSWAP `H_s` targets (`99.6%` retention with `k-ω SST`), and Stage-2 hybrid stretched HullWave→VOF warm-start (#229/#231/#252/#262), while broader hull/heading EFD remains in progress.

**Representative run times** (measured on `origin/main`, Apple M4 Max; see [`docs/SOLVERS.md`](docs/SOLVERS.md) §6 for details):

| Solver | Wall time | Backend | Workload |
|---|---:|---|---|
| `lam_hydro` | `~6 ms` *(pre-#256)* | Metal (`df64`) | 4,096-angle 2-DOF $GZ$ curve *(measured on legacy station-polygon `g5_batch_2dof_eq`; replaced in PR #256 by closed-mesh `hydro_mesh_gz_curve` on `MeshTri[F64]`)* |
| `lam_froude` | `~1.3 ms` | Metal (`f32`) | `806×806` far-field + `19.5k` near-field + wake assembly |
| `lam_hullwave` | `~0.25 s` | Metal (`f32`/`df64`) | Direct steady nonlinear Wigley solve (`180k` nodes `40 mm`) |
| `lam_les` | `~0.5 s` | Metal (`f32`) | 2,600-step tandem foil wake (`332k` cells, `1,906 MLUPS`) |
| `lam_interfoam` | `~3.3 s` | Metal (`f32`) | `1.11M`-cell breaking hydrofoil (480 steps) |
| `lam_seakeeping` (`seakeeping_strip`) | `~2.9 ms` | Metal (`df64`) | 1,024-query 6-DOF RAO polar (`179.9×` GPU speedup) |
| `lam_seakeeping` | `~46 s` | Metal (`f32`) | 60 s irregular sea (`12k` steps, `164k` 4-wall basin) |
| `lam_seakeeping` (`@grad`) | `~15 s` | C99 (`F64`) | 8-iteration differentiable 3D shape optimization (`24×12×12`) |

## License

Laminate Physics source code, scripts, and documentation are available under the [MIT License](LICENSE). Third-party raw CAD models and experimental data archives preserved under [`validation/sources/`](validation/sources/LICENSE_AUDIT.md) are explicitly excluded from the MIT grant and remain governed by their respective upstream licenses (including `CC0-1.0`, `CC-BY-4.0`, `MIT`, US Government Public Domain, `CC-BY-NC-4.0` for `validation/sources/dsyhs/walker2024_dsyhs.zip`, and `GPL-3.0-or-later` for `validation/sources/dtc/DTC-scaled.stl.gz`); see [`validation/sources/LICENSE_AUDIT.md`](validation/sources/LICENSE_AUDIT.md) for the complete manifest.
