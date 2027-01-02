//! Forward Metal/CPU 5-level GMG + M6 WLS & dry-transom steady wave drag and 6-DOF coupled RK4
//! seakeeping with M7 2-way VLM hydrofoils (`hullwave{,_rk4,_steady,_coupled,_surface,_vlm}`),
//! differentiable `@grad` hull wave drag & 6-DOF seakeeping (`hullwave_grad{,_2dof,_td}`),
//! lifting-surface hydrofoil VLM (`hullwave_vlm_grad`), propeller VLM & watertight blade CAD
//! (`prop_vlm_grad`, `prop_cad`), and ITTC-78 self-propulsion & actuator-disk coupling (`self_propulsion`).

pub mod coupled_forward;
pub mod foil_vlm;
mod forward_common;
pub mod grid;
pub mod propeller;
pub mod roll_damping;
pub mod seakeeping_td;
pub mod self_propulsion;
pub mod steady_forward;
pub mod wave_drag;

pub use lam_gen_hullwave as hullwave_gen;
pub use lam_gen_hullwave_coupled as hullwave_coupled_gen;
pub use lam_gen_hullwave_grad as hullwave_grad_gen;
pub use lam_gen_hullwave_grad_2dof as hullwave_grad_2dof_gen;
pub use lam_gen_hullwave_grad_foiling as hullwave_grad_foiling_gen;
pub use lam_gen_hullwave_grad_td as hullwave_grad_td_gen;
pub use lam_gen_hullwave_rk4 as hullwave_rk4_gen;
pub use lam_gen_hullwave_steady as hullwave_steady_gen;
pub use lam_gen_hullwave_surface as hullwave_surface_gen;
pub use lam_gen_hullwave_vlm as hullwave_vlm_gen;
pub use lam_gen_hullwave_vlm_grad as hullwave_vlm_grad_gen;
pub use lam_gen_prop_cad as prop_cad_gen;
pub use lam_gen_prop_vlm_grad as prop_vlm_grad_gen;
pub use lam_gen_self_propulsion as self_propulsion_gen;

pub use coupled_forward::{
    CalmMeshHydrostatics, CoupledForcedMotion, CoupledSeakeepingConfig,
    CoupledSeakeepingDiagnostics, CoupledSeakeepingReport, CoupledStepFrame, CoupledStepSnapshot,
    CoupledVlmFoilSpec, HullwaveCoupledSolver,
};
pub use foil_vlm::{
    FoilFlowConfig, FoilMultiGrads, FoilMultiMetrics, FoilOptConfig, FoilOptReport,
    FoilSurfaceSpec, FoilSystemSpec, FoilVlmSolver, FoilWingGrads, FoilWingMetrics, FoilWingSpec,
};
pub use grid::{
    BrickBuffersF64, HullBrickMetrics, KelvinTables, TankGridSpec, build_catamaran_grid,
    build_scaled_isotropic_grid, build_wigley_grid_face_aligned, radial_sponge,
};
pub use roll_damping::{
    HullSection, JonswapDiscretization, JonswapSeaResult, JonswapSeaSpec, RollDampingBreakdown,
    RollDampingParams, RollForceLedger, StationSection, VerticalDampingBreakdown,
    VerticalForceLedger, bake_analytic_sphere_brick, bake_offset_hull_brick,
    bare_hull_visc_roll_torque, compute_hull_roll_damping, dispersion_wavenumber,
    extract_offset_mesh_from_brick, extract_offset_table_from_brick, extract_sections_from_mesh,
    extract_sections_from_wigley, extract_station_sections_from_tris,
    heave_pitch_section_force_moment, heave_section_eddy_cd, heave_section_visc_coeffs,
    hull_vertical_damping_stations, ikeda_bilge_keel_arm, ikeda_bilge_keel_hull_coeffs,
    ikeda_bilge_keel_lift_coeff, ikeda_bilge_keel_normal_coeffs, ikeda_bilge_keel_vel_factor,
    ikeda_eddy_speed_factor, ikeda_f1, ikeda_hull_eddy_quad_coeff, ikeda_hull_lift_coeff,
    ikeda_section_cr, jonswap_spectrum, kato_friction_coeff, kato_friction_speed_factor,
    kato_roll_radius, kato_wetted_area_approx, kawahara_eddy_quad_coeff,
    kawahara_methodical_hull_sections, make_sphere_mesh, offset_table_to_mesh,
    resample_two_level_brick, scale_recenter_flip_x_brick, synthesize_ace_preset_td_waves,
    synthesize_empirical_equal_energy_td_waves, synthesize_jonswap_td_waves,
    synthesize_s175_preset_td_waves,
};
pub use propeller::{
    PropCurveFit, PropEvalConfig, PropMetrics, PropOptConfig, PropOptReport, PropPolarConfig,
    PropPolarSummary, PropSpec, PropVlmSolver,
};
pub use seakeeping_td::{
    HullwaveTdSolver, TdObjectiveWeights, TdRigidSpec, TdSeakeepingConfig, TdSeakeepingGradResult,
    TdSeakeepingResult, TdWaveSpec,
};
pub use self_propulsion::{
    PropQuadraticCurve, SelfPropPointResult, SelfPropSpeedInput, SelfPropSummary,
    SelfPropulsionSolver,
};
pub use steady_forward::{
    ForwardPolarConfig, ForwardSteadyConfig, ForwardSteadyDiagnostics, ForwardSteadyEval,
    ForwardSteadyReport, ForwardSteadySession, HullwaveForwardSolver, TransomMode, anderson_step,
    ittc78_form_factor_1pk, make_catamaran_surf_tris, pack_surf_tris_from_mesh,
    pack_surf_tris_from_mesh_with_thresh, transom_dry_frac_doctors,
};
pub use wave_drag::{
    HullPoseSpec, HullWaveOptConfig, HullWaveOptProgress, HullWaveOptReport, HullwaveGradSolver,
    LaplaceForceResult, Steady2DofTransomGradResult, SteadyWaveConfig, SteadyWaveField,
    SteadyWaveGradResult, SteadyWaveResult, WavePolarConfig, WavePolarSummary,
    ittc57_friction_drag,
};

pub const HULLWAVE_GUIDE_MD: &str = r#"# Nonlinear 3D Hull Wave Drag, M6 WLS & `@grad` Adjoint (`lamx hullwave`)

Solves 3D nonlinear potential-flow free-surface wave resistance directly on a format-v2 two-level
`SDFBrick` cut into a stretched sigma grid.

- **Forward steady (`lamx hullwave steady`):** Defaults to the fast Metal GPU / C99 5-level Geometric
  Multigrid (`hullwave.lay`, `hullwave_rk4.lay`, `hullwave_steady.lay`) solver with outer/inner
  active-set preconditioned Anderson acceleration. Passing `--mesh <hull.stl|step|iges|3dm>` enables
  M6 waterline-clipped degree-3 harmonic WLS surface quadrature (`hullwave_surface.lay`) and Doctors
  (2003) wet-to-dry stern-transom ventilation (`--transom-mode auto|wet|dry`), plus optional ITTC-78
  form factor (`--form-factor`, multiplier `1 + k`, default `1.0`) and catamaran spacing
  (`--demihull-offset`). For speed polars, use `op = "sweep"` over `hullwave.steady` in `workflow.toml`.
- **Forward 6-DOF RK4 seakeeping (`lamx hullwave seakeeping`):** Defaults to the fast Metal GPU / C99
  4-stage RK4 + 5-level GMG coupled solver (`hullwave_coupled.lay`) with exact implicit 6x6 added mass,
  optional M6 surface WLS & live dry-transom BC (`--mesh`, `--transom-mode`), viscous bare-hull roll damping
  (`--roll-damp-lin`, `--roll-damp-quad`), and M7 2-way potential-split VLM hydrofoils (`hullwave_vlm.lay`, via Rust API).
- **Differentiable `@grad` (`--grad`, `lamx hullwave opt`):** Routes to `hullwave_grad{,_2dof,_td}.lay`
  for reverse-mode sensitivities and L-BFGS-B SDF shape optimization.

## Commands

```bash
# Forward Metal GPU 5-level GMG + M6 WLS steady wave drag & free 2-DOF sinkage/trim
lamx hullwave steady hull.sdf --mesh hull.stl --speed 1.7 --free-2dof --json

# Reverse-mode @grad steady sensitivities wrt CG, mass & SDFBrick nodes (`hullwave_grad{,_2dof}`)
lamx hullwave steady hull.sdf --speed 1.7 --free-2dof --grad --json

# @grad L-BFGS-B hull SDF shape optimization (3 smooth C1 modes at fixed length & optional free 2-DOF)
lamx hullwave opt hull.sdf --speed 1.7 --free-2dof --check-fd -o opt_hull.sdf

# Forward Metal GPU 6-DOF coupled RK4 seakeeping with M6 WLS surface quadrature
lamx hullwave seakeeping hull.sdf --mesh hull.stl --speed 1.08 --wave-amp 0.02 --wave-len 3.75 --dof-mask 20 --steps 40 --dt 0.02 -o td_hist.table.json --json

# Revolve @grad 6-DOF time-domain seakeeping sensitivities wrt SDFBrick (`hullwave_grad_td`)
lamx hullwave seakeeping hull.sdf --speed 1.08 --wave-amp 0.02 --wave-len 3.75 --dof-mask 20 --steps 40 --dt 0.02 --grad --json
```
"#;

pub const FOIL_GUIDE_MD: &str = r#"# 3D Hydrofoil Vortex Lattice, `@grad` Optimization & Viscous Water Tunnel (`lamx foil`)

Evaluates steady 3D vortex-lattice lift, induced drag, profile viscous drag, cavitation margin,
root bending moment, and pitch stability `dMy/dalpha` (`lam_hullwave/hullwave_vlm_grad.lay`),
optimizes spanwise twist/camber schedules via exact `@grad` reverse-mode VJP, and runs 3D viscous
water-tunnel RANS/LES (`lam_interfoam`) for hydrofoils (`lamx foil viscous`). For angle-of-attack
or speed/depth polars, wrap `foil.eval` or `foil.viscous` in `op = "sweep"` inside `workflow.toml`.

## Commands

```bash
# Evaluate a single hydrofoil wing or coupled main-foil + stabilizer + strut T-foil system (VLM)
lamx foil eval --preset rectangular --span 1.6 --chord 0.2 --twist-deg 2.86 --speed 3.0 --json

# Optimize spanwise twist via @grad L-BFGS-B to minimize induced drag at target lift
lamx foil opt --span 1.6 --chord 0.2 --target-lift 350.0 --speed 3.0 --check-fd -o opt_wing.foil.json

# 3D stretched-grid viscous k-omega SST / LES water-tunnel evaluation (e.g. AMC NACA 0009)
lamx foil viscous --preset amc-naca0009 --re 1.0e6 --alpha-deg 4.0 --turbulence sst --json
```
"#;

pub const PROP_GUIDE_MD: &str = r#"# Differentiable Propeller VLM & Watertight Blade CAD (`lamx prop`)

Computes open-water thrust `KT`, torque `10KQ`, and efficiency `eta_O` of a `Z`-bladed marine
propeller (`lam_hullwave/prop_vlm_grad.lay`), optimizes radial blade pitch & camber via `@grad`
L-BFGS-B at target thrust, and wraps watertight 5-face `.stl` solid blades (`lam_cad/prop_cad.lay`).
For open-water `J` curves feeding `self_prop.solve`, use `op = "sweep"` over `prop.eval` in `workflow.toml`.

## Commands

```bash
# Single advance-ratio open-water evaluation
lamx prop eval --preset vp1304 --diam 0.25 --rps 15.0 --j-adv 0.90 --json

# @grad L-BFGS-B blade optimization maximizing eta_O at target KT = 0.295
lamx prop opt --preset guide-3b --j-adv 1.0 --kt-target 0.295 --check-fd -o opt.prop.json

# Generate closed outward-CCW 3D propeller blade STL mesh (all Z blades by default; pass --single-blade for blade 0)
lamx prop mesh opt.prop.json -o prop_blades.stl
```
"#;

pub const SELF_PROP_GUIDE_MD: &str = r#"# ITTC-78 Hull Self-Propulsion & Actuator-Disk Coupling (`lamx self-prop`)

Solves exact nonlinear fixed-pitch propeller self-propulsion equilibrium
`T(n, J) * (1 - t) == R_T - SFC` across vessel speeds (`lam_hullwave/self_propulsion.lay`),
reporting shaft rate `n [rps]`, advance ratio `J`, `KT`, `10KQ`, `P_E`, `P_D`, `P_B`,
`eta_O`, `eta_H`, `eta_D`, and momentum-theory axial self-induction `u_ind`.

## Commands

```bash
# Solve self-propulsion curve from a resistance polar table + quadratic propeller curve
lamx self-prop solve --polar drag_polar.table.json --diam 0.25 --wake-frac 0.12 --thrust-ded 0.08 -o sp.table.json
```
"#;
