# Laminate Physics

A collection of 3D marine hydrodynamics and CFD solvers written in [Laminate](https://github.com/electricshipwrights/laminate), ranging from fast hydrostatics and potential-flow panel methods to lattice Boltzmann turbulence, two-phase Volume-of-Fluid free-surface flow, and 6-DOF seakeeping.

Each solver is written as paired `.lam` / `.lay` modules that compile via `lam` to C99, Apple Metal compute shaders (including emulated `F64` via `df64`), reverse-mode gradients (`@grad`), and Rust bindings powering `lamx`.

- **[Rust CLI (`lamx`) & TOML workflows](https://electricshipwrights.github.io/laminate-physics/lamx.html)** ([CLI crate](crates/lamx/)) — standalone cross-platform binary with 41 `workflow.toml` ops, headless rendering, a live remote HTML viewer (`lamx serve`), and native Rust validation runners
- **[Unified hydrodynamic solver architecture](https://electricshipwrights.github.io/laminate-physics/hydro-architecture.html)** ([`docs/hydro-architecture.html`](docs/hydro-architecture.html)) — shared `stdlib` layer across `lam_hullwave`, `lam_interfoam`, and `lam_seakeeping`, plus the HullWave→VOF warm-start bridge
- **[Solver feature matrix](docs/SOLVERS.md)** ([web](https://electricshipwrights.github.io/laminate-physics/solvers.html)) — geometry inputs, degrees of freedom, differentiability, validation status, and run times
- **[Validation suite](validation/README.md)** ([web](https://electricshipwrights.github.io/laminate-physics/validation.html)) — verification checks, towing-tank and wind-tunnel benchmarks, and the automated V&V scorecard
- **[Hummingbird OpenFOAM benchmark](https://electricshipwrights.github.io/laminate-physics/hummingbird.html)** ([data](validation/literature/hummingbird_openfoam.json), [runner](scripts/validate_hummingbird.py)) — NACRA F18 catamaran cross-code comparison against OpenFOAM v2512 and Ventus
- **[SDF brick explainer](https://electricshipwrights.github.io/laminate-physics/sdf-brick.html)** — interactive overview of the signed-distance hull format used by the 3D grid solvers

## Solvers

The solvers progress from fast inviscid approximations to full 3D viscous and two-phase simulations.

### Hydrostatics and potential flow

| Package | Modules | Description |
|---|---|---|
| [`lam_hydro/`](lam_hydro/) | `hydrostatics.{lam,lay}`, `hull_roll_opt.lay` | Watertight triangle-mesh hydrostatics, 1-DOF/2-DOF equilibrium, free-trim $GZ$ stability curves, and `@grad` roll-damping co-design. |
| [`lam_cad/`](lam_cad/) | `hull_cad.lay`, `prop_cad.lay` | Variational B-spline hull CAD with direct GPU SDF baking, 3D propeller blade CAD, and STEP/IGES/3DM golden fixtures for `crates/lam-cad`. |
| [`lam_hullwave/`](lam_hullwave/) | `hullwave*`, `hullwave_grad*`, `prop_vlm_grad`, `self_propulsion` | 3D nonlinear potential flow, 6-DOF seakeeping, wet-to-dry transoms, catamaran tunnels, VLM foils and propellers, self-propulsion, and `@grad` shape optimization on SDF bricks. |

### Signed-distance geometry

| Package | Modules | Description |
|---|---|---|
| [`lam_sdf_brick/`](lam_sdf_brick/) | `sdf_mesh_bake.lay`, `sdf_brick_test.lay`, `sdf_raymarch.{lam,lay}` | GPU mesh-to-SDF baker, two-level $C^1$ B-spline SDF brick library and `@grad` tests, and GPU raymarch renderers. |
| [`lam_sdf_foil/`](lam_sdf_foil/) | `sdf_foil_test.lay` | Analytic 2D/3D H105 hydrofoil and strut SDFs, hybrid hull-plus-foil CSG, and `@grad` checks. |

### CAD import

| Package | Modules | Description |
|---|---|---|
| [`crates/lam-cad/`](crates/lam-cad/) | `lamx cad import` (Rust) | Pure-Rust reader that parses STEP (AP203/AP214/AP242), IGES 5.x, and Rhino 3DM (v2–v8) files with zero C++/Open CASCADE/openNURBS dependencies and outputs outward-oriented watertight `MeshTri[F32]` triangles ready for `lamx sdf bake` or `lamx hydro`. |
### Single-phase viscous flow (Lattice Boltzmann)

| Package | Modules | Description |
|---|---|---|
| [`lam_les/`](lam_les/) | `les` | 3D regularized `D3Q19` lattice Boltzmann solver with Vreman and WALE subgrid-scale LES closures. |

*(Archived solvers — including `lam_urans`, `lam_wave_ib`, `lam_rankine`, `lam_kochin`, `lam_ad`, `lam_froude`, and `stdlib/panels.{lam,lay}` — live under [`archive/`](archive/README.md) and are excluded from Bazel and `//:studio_lamps`. See [`AGENTS.md`](AGENTS.md) for preferred vs. legacy solver routing.)*

### Two-phase free-surface flow and seakeeping

| Package | Modules | Description |
|---|---|---|
| [`lam_vof/`](lam_vof/) | `vof3d` | Standalone 3D VOF advection benchmarks: 27-point Geometric MYC-PLIC (`0.41%` $128^3$ LeVeque error, `p = 2.03`), CICSAM–MULES, and `@grad` two-level evolution. |
| [`lam_interfoam/`](lam_interfoam/) | `interfoam` | 3D air–water (`833:1`) Navier–Stokes VOF solver with multigrid / MG-PCG pressure projection, MYC-PLIC, sharp GCIBM cut cells, `k-ω SST` / LES / SA turbulence, and optional Schnerr–Sauer cavitation for submerged flows. |
| [`lam_seakeeping/`](lam_seakeeping/) | `seakeeping`, `seakeeping_strip` | 3D two-phase 6-DOF vessel-in-waves seakeeping on uniform or stretched grids (regular Stokes and JONSWAP irregular seas, Stage-2 hybrid `k-ω SST` + MYC-PLIC), plus fast `@grad` 6-DOF strip theory (`seakeeping_strip.lay`). |

## Shared standard library (`stdlib/`)

All packages import shared `.lam` and `.lay` modules via `import stdlib.<module>.*` (resolved through [`laminate.toml`](laminate.toml)):

| Module | Contents |
|---|---|
| [`stdlib/core.lam`](stdlib/core.lam) | Precision-polymorphic scalar math (`clamp`, `lerp`, `smooth5`, `harmMean`, `lnPos`, `softplusMin`, `atan2Of`) |
| [`stdlib/vec.lam`](stdlib/vec.lam) | 2D complex phasors (`Complex`), `Vec3`, `3×3` tensors (`Mat3`), and `SE(3)` unit quaternions |
| [`stdlib/stencil3d.lay`](stdlib/stencil3d.lay) | Zero-copy `shift3d` periodic and zero-halo 3D neighbor views |
| [`stdlib/rootfind.lam`](stdlib/rootfind.lam) | 12-step Pegasus bracketed root-finder paired with `x.solves` IFT differentiation |
| [`stdlib/waves.lam`](stdlib/waves.lam) | Linear/Havelock dispersion, 2nd-order directional Stokes wave kinematics, and smooth `@grad`-differentiable wave-maker helpers |
| [`stdlib/turbulence.lam`](stdlib/turbulence.lam) | Spalart–Allmaras damping/strain invariants and Vreman / WALE algebraic SGS closures |
| [`stdlib/lbm.lam`](stdlib/lbm.lam), [`lbm.lay`](stdlib/lbm.lay) | `D3Q19` Hermite moments, equilibrium, regularized stress reconstruction, view-based streaming, bounce-back, and sponge relaxation |
| [`stdlib/vof.lam`](stdlib/vof.lam), [`vof.lay`](stdlib/vof.lay) | `833:1` air–water mixture properties, 3D Geometric MYC-PLIC + Weymouth–Yue (uniform & stretched), projected CICSAM + Zalesak–MULES (solenoidal & non-solenoidal), and Schnerr–Sauer (2001) cavitation + Reboud (1998) damping |
| [`stdlib/cutcell.lam`](stdlib/cutcell.lam), [`cutcell.lay`](stdlib/cutcell.lay) | Precision-polymorphic `[T: Float]` sharp fluid-side GCIBM & 3D cut-cell FVM/Poisson operators, unified stretched VOF + `k-ω SST` + GCIBM helpers, boundary and sponge tags, and matrix-free Exact-Galerkin multigrid V-cycle preconditioners |
| [`stdlib/mesh.lay`](stdlib/mesh.lay) | Canonical watertight triangle-mesh (`MeshTri[F32]`/`MeshTri[F64]`) + `SE(3)` Divergence/Green's Theorem hydrostatics and GPU widening helpers |
| [`stdlib/roll_damping.lam`](stdlib/roll_damping.lam) | `@grad`-differentiable Kato skin-friction, Ikeda (1977) sectional eddy, forward-speed hull lift, and bilge-keel roll-damping closures |
| [`stdlib/sdf_brick.lam`](stdlib/sdf_brick.lam), [`sdf_brick.lay`](stdlib/sdf_brick.lay) | $C^1$ quadratic B-spline SDF bricks, two-level sparse-fine/coarse sampling, unified curved-hull SDF & `SE(3)` pose helpers, smoothstep cut-cell weights, and analytical pullbacks |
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
bazel test --config=rust //...        # Unified Rust CLI, solver crates & native validation suites
```

Or run `scripts/check_all.py` directly (checks **26 suites**: `stdlib/tests.lay`, 24 `lam_*` fixture suites, and compile-only verification for `lam_sdf_brick/sdf_raymarch.lay`; the 27th active Bazel `lam_corpus` is `lam_hydro/hull_roll_opt.lay`):

```bash
# Fast VM verification across all 26 check_all.py suites
python3 scripts/check_all.py

# Compare VM against compiled C99 (-O3 -ffp-contract=off)
python3 scripts/check_all.py --backend both

# Compare VM, C99, and Apple Metal GPU (macOS)
python3 scripts/check_all.py --backend all

# Finite-difference gradient checks (@grad)
python3 scripts/check_all.py --backend c --grad
```

### 3. Run the unified Rust CLI (`lamx`) & workflows

The `lamx` binary (`//crates/lamx:lamx`) packages all active solvers, CAD import, SDF baking, `@grad` optimization, headless rendering, the live remote HTML viewer (`lamx serve` / `--serve`), and 11 native validation runners into a single executable. See the [Rust CLI & Workflows guide](https://electricshipwrights.github.io/laminate-physics/lamx.html) for full recipes and all 41 `workflow.toml` ops:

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

# Render CFD / free-surface visualizations, serve live runs over Tailscale/SSH, or preview in Lam Studio
lamx render --help
lamx serve --help
lamx view play --help

# Run the full Rust crate test suite
bazel test -c opt --config=rust //...
```

### 4. Run physical validation & V&V verification

```bash
# Analytic hydrostatics verification suite (M1)
python3 scripts/run_validation.py

# Multi-solver towing-tank & wind-tunnel empirical validation suite
python3 scripts/validate_literature_suite.py

# ASME V&V 20 code verification (MMS + BC/symmetry/shift consistency) & 3-grid Roache GCI solution verification
python3 scripts/validate_mms_and_consistency.py --backend c
python3 scripts/validate_solution_verification.py --backend c

# Active kernel SQE verification coverage gate (263/265 active kernels, 54/56 @grad CI)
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
```

## Validation and performance

Full scorecards, reference citations, and known limits live in [`docs/SOLVERS.md`](docs/SOLVERS.md), [`validation/README.md`](validation/README.md), and [`validation/SCORECARD.md`](validation/SCORECARD.md). Following ASME V&V 20, the scorecard separates code and solution verification (exact solutions, MMS, 3-grid Roache GCI bounds, and SQE kernel coverage) from physical towing-tank and wind-tunnel experiments across 36 archived datasets.

**Validated highlights:**
- **Hydrostatics (`lam_hydro`):** Exact Scribanti righting arms (`2.4e-16`), analytical Wigley within `0.06%`, Southampton NPL $C_B$ within `0.05%` (slenderness `0.30%`), and Hummingbird within `0.00%` on closed triangle meshes.
- **Nonlinear potential flow (`lam_hullwave`):** Meets the 15% drag target across Kajitani Wigley (`6/6`), Southampton NPL 4b monohull (`9/9`) and catamaran tunnel series (`20/20`, `5.8%` MAPE), R/V Athena (`10/10`), Series 60 (`4/4`), DTMB 5415 (`2/2`), and Hummingbird `HB-3b` (`3/3` vs. OpenFOAM), plus `5/6` Journée Wigley IV wave-motion wavelengths.
- **Turbulence (`lam_les`):** Tracks `256³` spectral DNS kinetic-energy decay on the $Re = 1600$ 3D Taylor–Green vortex (`0.0011–0.0017` RMSE, observed order $\tilde{p} = 2.14$).
- **Two-phase free surface & viscous foils (`lam_interfoam`):** Matches MARIN dam-break wave gauges and slamming pressures, retains `96.9%` wave amplitude over 3 periods with Geometric MYC-PLIC, and hits target accuracy on stretched GCIBM grids across 3D AMC NACA 0009 (`8/9` lift/moment/drag with `k-ω SST`), DARPA SUBOFF (`9/9`, `+0.9%..+7.6%`), Glasgow SWATH (`16/16`), and wet-to-dry transom ships (`42/48` across SA/LES/SST/SST+PLIC). Optional Schnerr–Sauer cavitation passes `17/17` checks on a submerged 2D NACA 0015 hydrofoil.

**Partial or still uncalibrated:**
- `lam_les` under-predicts absolute hydrofoil lift on coarse staircase grids; its SDF cut-cell kernels are not yet drag-calibrated against lab data.
- `lam_seakeeping` meets `10/11` Journée Wigley IV targets at `dx = 3.75 cm`, preserves `99.6%` of 60 s irregular JONSWAP wave height with `k-ω SST`, and warm-starts cleanly from `lam_hullwave`, while broader hull and heading EFD coverage is ongoing.

**Representative run times** (Apple M4 Max; see [`docs/SOLVERS.md`](docs/SOLVERS.md) §6 for full workloads):

| Solver | Wall time | Backend | Workload |
|---|---:|---|---|
| `lam_hydro` | `~6 ms` | Metal (`df64`) | 4,096-angle 2-DOF $GZ$ curve *(pre-#256 benchmark; current kernels use closed `MeshTri[F64]`)* |
| `lam_hullwave` | `~0.25 s` | Metal (`f32`/`df64`) | Direct steady nonlinear Wigley solve (`180k` nodes) |
| `lam_les` | `~0.5 s` | Metal (`f32`) | 2,600-step tandem foil wake (`332k` cells) |
| `lam_interfoam` | `~3.3 s` | Metal (`f32`) | `1.11M`-cell breaking hydrofoil (480 steps) |
| `lam_seakeeping` (`seakeeping_strip`) | `~2.9 ms` | Metal (`df64`) | 1,024-query 6-DOF RAO polar (`179.9×` GPU speedup) |
| `lam_seakeeping` | `~46 s` | Metal (`f32`) | 60 s irregular sea (`12k` steps, `164k` 4-wall basin) |
| `lam_hullwave` (`hullwave_grad*`) | `~2.8 s` | C99 (`F64`) | `20.8k`-cell Wigley `@grad` steady wave-drag VJP |

## License

Laminate Physics source code, scripts, and documentation are MIT-licensed ([`LICENSE`](LICENSE)). Third-party CAD models and experimental datasets under [`validation/sources/`](validation/sources/LICENSE_AUDIT.md) remain under their original upstream licenses — see [`validation/sources/LICENSE_AUDIT.md`](validation/sources/LICENSE_AUDIT.md) for the full manifest.
