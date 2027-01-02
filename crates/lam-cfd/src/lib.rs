//! Single-phase lattice-Boltzmann LES (`lam_les`) and two-phase free-surface / viscous GCIBM
//! Navier-Stokes (`lam_interfoam`) solvers, including 3D water-tunnel hydrofoil polars.
//!
//! Built strictly on active preferred `AGENTS.md` stages:
//! - `lam_les`: HRR D3Q19 + Vreman/WALE SGS + curved-wall Bouzidi/Spalding SDF (`les0_sdf_*`,
//!   `les4_sdf_d3q19_les_step`, `les5_sdf_diagnostics`, `les4_d3q19_les_step`, `les5_flow_diagnostics`).
//! - `lam_interfoam`: Sharp fluid-side GCIBM SDF (`if0_sdf_stretched_two_level_*`), Menter (2003)
//!   `k-omega SST` (`if2_sdf_stretched_mom_sst_predict`) & Vreman LES, sync-free 5-level Exact-Galerkin
//!   MG (`if4_sdf_stretched_prgh_mg`) & 8-level MG-PCG (`if4_sdf_stretched_prgh_poisson_pcg`), Geometric MYC-PLIC
//!   (`if5_sdf_stretched_plic_vof_vel_step`).

pub use lam_gen_interfoam as interfoam_gen;
pub use lam_gen_les as les_gen;

pub mod foil_sdf;
pub mod interfoam;
pub mod les;

pub use foil_sdf::{
    AmcEfdPoint, H105SectionSpec, SdfFoil3DSpec, SdfPoseSpec, amc_fairing_disk_dcd,
    amc_zarruk_efd_polar, far_away_hull_brick,
};
pub use interfoam::{
    DambreakConfig, DambreakPreset, HydrofoilPolarConfig, HydrofoilPolarPoint,
    HydrofoilPolarSummary, IfCfg, IfDims, IfSdfCell, IfSdfSCell, InterfoamBodyKind,
    InterfoamCflDiag, InterfoamForceDiag, InterfoamFrameSnapshot, InterfoamPressureSolver,
    InterfoamRolloutSummary, InterfoamSolver, InterfoamTurbulence, InterfoamVofScheme,
    InterfoamWrenchDiag, MgScratch,
    Naca4Sdf2D, SdfTowingTankConfig, StretchedGrid3D, bake_suboff_brick,
    build_naca4_stretched_geom_2d, build_stretched_cells, make_foil_chord_axis, make_sdf_cell,
    make_stretched_axis, make_stretched_axis_free, make_wall_bounded_stretched_axis, naca4_contour,
    pack_dims, pack_if_cfg, suboff_radius_m, zero_all_vel, zero_solid_vel,
};
pub use les::{
    D3Q19Populations, LesBodyKind, LesFlowDiag, LesRolloutSummary, LesSdfDiag, LesSdfWakeConfig,
    LesSgsModel, LesSolver, TaylorGreenConfig,
};

pub const LES_GUIDE_MD: &str = r#"# Single-Phase Lattice-Boltzmann LES (`lamx les`)

Runs 3D single-phase D3Q19 Hybrid Recursive Regularized (HRR) lattice-Boltzmann simulations with
Vreman or WALE subgrid-scale turbulence and curved-wall Bouzidi + Spalding wall-modelled SDF bodies
for submerged appendages, hydrofoils, and wakes.

## Commands

```bash
# 3D submerged wake behind a baked SDFBrick hull or analytic H105/NACA0009 hydrofoil
lamx les wake --preset amc-naca0009 --alpha-deg 4.0 --u-lat 0.075 --re 50000 --steps 30 -o wake.table.json
lamx les wake --brick hull.sdf --dx 0.05 --u-lat 0.075 --re 100000 --steps 40 -o hull_wake.table.json
```

For the periodic 3D Taylor-Green vortex DNS/LES validation benchmark, run `lamx validate run les_tgv`.

## Conventions
- Lattice units: `dx = dt = 1`, `rho0 = 1`, `c_s = 1/sqrt(3)`. Keep `u_lat <= 0.10` (`Ma < 0.17`).
- Kinematic viscosity `nu0 = u_lat * L_cells / Re`, relaxation rate `omega = 1 / (3 * nu0 + 0.5)`.
- SDF curved-wall forces (`les5_sdf_diagnostics`) report exact lattice momentum transfer per step;
  `C_D = F_x / (0.5 * u_lat^2 * A_cells)`.
"#;

pub const INTERFOAM_GUIDE_MD: &str = r#"# Two-Phase VOF & Viscous GCIBM Navier-Stokes (`lamx interfoam`)

Solves 3D incompressible air-water (`833:1` density ratio) or submerged water-tunnel Navier-Stokes
using Geometric MYC-PLIC VOF, sharp fluid-side GCIBM (`phi > 0`) + Spalding wall law, Menter `k-omega SST`
(with Larsen-Fuhrman wave limiter & Egorov free-surface damping) or Vreman LES, and sync-free 5-level
Exact-Galerkin Multigrid (`if4_*_prgh_mg`) or 8-level MG-PCG (`if4_*_prgh_poisson_pcg`).

## Commands

```bash
# Two-phase viscous towing tank on an SDFBrick hull or H105+strut craft (uniform or stretched grid)
lamx interfoam tank --brick hull.sdf --speed 1.25 --dx 0.04 --steps 30 --stretched \
  --frame-every 3 --layout split --apng tow.apng --storyboard tow_sb.png -o tow.table.json
```

- For 3D water-tunnel viscous hydrofoil evaluations (AMC NACA 0009, Helmbold foils), use `lamx foil viscous`
  (or `op = "sweep"` over `foil.viscous` in `workflow.toml`).
- For the MARIN SPHERIC Test 2 3D dam-break slamming benchmark, run `lamx validate run dambreak`.

## Conventions
- SI units (`m`, `s`, `kg`, `Pa`, `N`). Water (`alpha = 1`): `rho = 1000 kg/m^3`, `nu = 1.0e-6 m^2/s`;
  air (`alpha = 0`): `rho = 1.2 kg/m^3`, `mu = 1.8e-5 Pa*s`.
- Calm waterline at `z = z_ref`: `gz = 9.81 * (z - z_ref)` (`gz < 0` in water).
"#;
