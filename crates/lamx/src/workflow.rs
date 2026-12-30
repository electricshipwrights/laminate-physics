//! Declarative single-process TOML workflow runner (`lamx run <workflow.toml>`).
//!
//! Keeps `Runtime`, compiled Metal PSOs, and typed in-memory artifacts (`$step_id`) resident
//! across multi-stage design, SDF baking, hydrostatics, `@grad` optimization, and `Lam Studio`
//! visualization pipelines with zero subprocess or disk-serialization overhead between steps.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use lam_artifacts::{
    MeshArtifact, SdfBrickArtifact, StationsSpec, TableArtifact, VbsHullSpec, VolumeFieldArtifact,
    WaveFieldArtifact,
};
use lam_cad::{CadImporter, TessellationOptions};
use lam_cfd::{
    CavitationConfig, DambreakConfig, DambreakPreset, HydrofoilPolarConfig, InterfoamBodyKind,
    InterfoamPressureSolver, InterfoamSolver, InterfoamTurbulence, InterfoamVofScheme,
    LesBodyKind, LesSdfWakeConfig, LesSgsModel, LesSolver, SdfFoil3DSpec, SdfPoseSpec,
    SdfTowingTankConfig, TaylorGreenConfig,
};
use lam_hullwave::{
    CoupledSeakeepingConfig, FoilFlowConfig, FoilOptConfig, FoilSystemSpec, FoilVlmSolver,
    FoilWingSpec, ForwardPolarConfig, ForwardSteadyConfig, HullPoseSpec, HullWaveOptConfig,
    HullwaveCoupledSolver, HullwaveForwardSolver, HullwaveGradSolver, HullwaveTdSolver,
    PropEvalConfig, PropOptConfig, PropPolarConfig, PropQuadraticCurve, PropSpec, PropVlmSolver,
    SelfPropulsionSolver, SteadyWaveConfig, SteadyWaveField, TankGridSpec, TdObjectiveWeights,
    TdRigidSpec, TdSeakeepingConfig, TdWaveSpec, TransomMode,
};
use lam_hydro::{
    EquilibriumConfig, GzSweepConfig, HydroOptConfig, HydrostaticsSolver, RigidPose, VbsHullSolver,
};
use lam_opt::LbfgsConfig;
use lam_render::{
    ColorMap, FrameLayout, SdfRaymarchRenderer, SdfRenderMode, SdfRenderOptions, SliceAxis,
    SliceRenderOptions, VideoOutputConfig, VideoSequenceWriter, WaveRenderOptions,
    render_volume_slice_png, render_wave_field_png,
};
use lam_rt::Runtime;
use lam_sdf::{MeshSdfBaker, SdfBakeConfig};
use lam_seakeeping::{
    HullRollOptSolver, IrregularSeaConfig, RollOptConfig, RollPhysConfig, SeakeepingWaveTankSolver,
    StretchedTankGrid, StretchedWaveTankConfig, StripOptConfig, StripPolarConfig,
    StripSeakeepingSolver, WaveTankConfig, WaveTankHullKind, WaveTankIrregularSeaSpec,
    WaveTankWaveSpec, project_hullwave_to_vof_ic, seakeeping_strip_gen as strip_gen,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::BackendArg;
use crate::sequence::{SnapshotRecorder, render_frame_rgb, render_snapshot_sequence};
use crate::serve::LiveServeSession;
use crate::stage_client::{SdfViewOptions, StageClient};

pub const WORKFLOW_GUIDE_MD: &str = r#"# Single-Process TOML Workflows (`lamx run`)

Runs multi-step CAD, SDF baking, hydrostatics, `@grad` shape optimization, and `Lam Studio`
visualization in **one process** from a declarative `.toml` file (or `-` for `stdin`).

Intermediate meshes, stations, `SDFBrick`s, and tables pass directly in memory via `$<step_id>`
references without disk round-trips unless an output path (`stl = ...`, `out = ...`, `csv = ...`)
is explicitly requested.

## Commands

```bash
# Validate a workflow TOML without executing kernels
lamx run study.workflow.toml --dry-run

# Execute a workflow and emit structured per-step JSON results + timings
lamx --json run study.workflow.toml

# Pipe an inline workflow from stdin (convenient for agent one-liners)
lamx --json run - <<'TOML'
name = "wigley_study"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
length = 4.0
beam = 0.8
draft = 0.25
freeboard = 0.20

[[step]]
op = "sdf.bake"
id = "sdf"
mesh = "$hull"
resolution = 64
sym_y = true

[[step]]
op = "hydro.opt"
id = "opt"
mesh = "$hull"
cg_z = 0.0
check_fd = true

[[step]]
op = "hydro.gz"
id = "gz_opt"
mesh = "$opt"
disp = 0.22
lcg = 0.0
kg = -0.05
TOML

# Emit the full JSON Schema for `workflow.toml`
lamx schema workflow
```

## Available Step Operations

- **CAD & SDF:** `cad.import`, `hull.solve`, `sdf.bake`, `sdf.inspect`
- **Hydrostatics:** `hydro.preset`, `hydro.eval`, `hydro.eq`, `hydro.gz`, `hydro.opt`
- **HullWave, Foils, Propellers & Self-Propulsion:** `hullwave.steady`, `hullwave.polar`, `hullwave.opt`, `hullwave.seakeeping`, `foil.eval`, `foil.opt`, `foil.polar`, `prop.opt`, `prop.polar`, `prop.mesh`, `self_prop.solve`
- **Seakeeping, LES & InterFoam CFD:** `seakeeping.rao`, `seakeeping.irregular`, `seakeeping.strip_opt`, `seakeeping.roll_opt`, `seakeeping.tank`, `seakeeping.multifidelity`, `les.tgv`, `les.wake`, `interfoam.dambreak`, `interfoam.tank`, `interfoam.foil_polar`
- **Headless Rendering & Post-Processing:** `render.sdf`, `render.slice`, `render.wave`, `render.isosurface`, `render.sequence`
- **Lam Studio Views:** `view.mesh`, `view.sdf`, `view.plot`, `view.snapshot`
"#;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum WorkflowBackend {
    #[default]
    Auto,
    Metal,
    Cpu,
}

impl From<WorkflowBackend> for BackendArg {
    fn from(v: WorkflowBackend) -> Self {
        match v {
            WorkflowBackend::Auto => BackendArg::Auto,
            WorkflowBackend::Metal => BackendArg::Metal,
            WorkflowBackend::Cpu => BackendArg::Cpu,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorkflowSpec {
    /// Human-readable name for this workflow run.
    #[serde(default = "default_workflow_name")]
    pub name: String,
    /// Optional default backend override (`auto`, `metal`, `cpu`); CLI `--backend` overrides if not `auto`.
    #[serde(default)]
    pub backend: Option<WorkflowBackend>,
    /// Optional base output directory for relative output paths (defaults to the `.toml` parent directory).
    #[serde(default)]
    pub out_dir: Option<PathBuf>,
    /// Optional 6-character `Lam Studio` pairing code for `view.*` steps.
    #[serde(default)]
    pub studio_code: Option<String>,
    /// Ordered workflow steps (`[[step]]` in TOML).
    #[serde(rename = "step")]
    pub steps: Vec<WorkflowStep>,
}

fn default_workflow_name() -> String {
    "workflow".to_string()
}

fn default_hull_length() -> f64 {
    4.0
}
fn default_hull_beam() -> f64 {
    0.8
}
fn default_hull_draft() -> f64 {
    0.25
}
fn default_hull_freeboard() -> f64 {
    0.20
}
fn default_u_samples() -> usize {
    33
}
fn default_v_samples() -> usize {
    21
}
fn default_n_stations() -> usize {
    11
}
fn default_mesh_nx() -> usize {
    24
}
fn default_mesh_nz() -> usize {
    12
}
fn default_opt_bands() -> usize {
    9
}
fn default_h_fine() -> f64 {
    0.05
}
fn default_padding() -> f64 {
    0.15
}
fn default_sdf_res() -> usize {
    48
}
fn default_band_cells() -> f64 {
    3.5
}
fn default_heel_max() -> f64 {
    60.0
}
fn default_n_heels() -> usize {
    25
}
fn default_min_scale() -> f64 {
    0.75
}
fn default_max_scale() -> f64 {
    1.25
}
fn default_smoothness() -> f64 {
    0.05
}
fn default_max_iters() -> usize {
    20
}
fn default_plot_x() -> String {
    "0".to_string()
}
fn default_plot_y() -> String {
    "3".to_string()
}
fn default_ssaa() -> u32 {
    4
}
fn default_true() -> bool {
    true
}
fn default_cad_rel_tol() -> f64 {
    5e-4
}
fn default_cad_max_tris() -> usize {
    4_000_000
}
fn default_hw_speed() -> f64 {
    1.5
}
fn default_hw_cpl() -> usize {
    10
}
fn default_hw_nz() -> usize {
    6
}
fn default_foil_span() -> f64 {
    1.6
}
fn default_foil_chord() -> f64 {
    0.2
}
fn default_foil_twist_deg() -> f64 {
    2.864788975654116
}
fn default_foil_depth() -> f64 {
    0.4
}
fn default_foil_u() -> f64 {
    3.0
}
fn default_foil_ns() -> usize {
    12
}
fn default_foil_nc() -> usize {
    4
}
fn default_foil_target_lift() -> f64 {
    350.0
}
fn default_alpha_min() -> f64 {
    -2.0
}
fn default_alpha_max() -> f64 {
    8.0
}
fn default_n_alphas() -> usize {
    11
}
fn default_prop_diam() -> f64 {
    0.25
}
fn default_prop_blades() -> usize {
    5
}
fn default_prop_rps() -> f64 {
    15.0
}
fn default_prop_j() -> f64 {
    0.90
}
fn default_prop_j_min() -> f64 {
    0.40
}
fn default_prop_j_max() -> f64 {
    1.20
}
fn default_prop_n_pts() -> usize {
    9
}
fn default_prop_kt_target() -> f64 {
    0.28
}
fn default_prop_nu() -> usize {
    21
}
fn default_prop_nv() -> usize {
    15
}
fn default_te_min_mm() -> f64 {
    0.25
}
fn default_wake_frac() -> f64 {
    0.12
}
fn default_thrust_ded() -> f64 {
    0.08
}
fn default_eta_r() -> f64 {
    1.01
}
fn default_rho_water() -> f64 {
    1000.0
}
fn default_rho_seawater() -> f64 {
    1025.0
}
fn default_sk_speed() -> f64 {
    1.085
}
fn default_sk_headings() -> Vec<f64> {
    vec![90.0, 135.0, 180.0]
}
fn default_lam_min() -> f64 {
    0.50
}
fn default_lam_max() -> f64 {
    2.50
}
fn default_n_freqs() -> usize {
    25
}
fn default_sk_depth() -> f64 {
    100.0
}
fn default_hs_m() -> f64 {
    2.5
}
fn default_les_tgv_n() -> usize {
    32
}
fn default_les_tgv_u0() -> f64 {
    0.08
}
fn default_les_tgv_re() -> f64 {
    1600.0
}
fn default_les_steps() -> usize {
    20
}
fn default_cfd_foil_preset() -> String {
    "amc-naca0009".to_string()
}
fn default_if_craft_preset() -> String {
    "h105-tstrut".to_string()
}
fn default_cfd_alpha() -> f64 {
    4.0
}
fn default_les_cpc() -> usize {
    12
}
fn default_cfd_dx() -> f64 {
    0.05
}
fn default_les_u_lat() -> f64 {
    0.075
}
fn default_les_wake_re() -> f64 {
    50_000.0
}
fn default_amc_re_wf() -> f64 {
    1.0e6
}
fn default_amc_alphas_wf() -> Vec<f64> {
    vec![0.0, 2.0, 4.0, 6.0]
}
fn default_amc_cpc_wf() -> f64 {
    24.0
}
fn default_amc_transits_wf() -> f64 {
    5.0
}
fn default_tp_s() -> f64 {
    8.0
}
fn default_gamma() -> f64 {
    3.3
}
fn default_heading_deg() -> f64 {
    135.0
}
fn default_spread_s() -> f64 {
    8.0
}
fn default_exposure_hr() -> f64 {
    2.0
}
fn default_zeta_target() -> f64 {
    0.085
}
fn default_og_m() -> f64 {
    0.04
}
fn default_b_bk_m() -> f64 {
    0.02
}
fn default_l_bk_m() -> f64 {
    0.80
}
fn default_td_steps() -> usize {
    20
}
fn default_td_dt() -> f64 {
    0.02
}
fn default_td_dof_mask() -> i32 {
    20
}
fn default_td_wave_len() -> f64 {
    3.75
}
fn default_td_heading_deg() -> f64 {
    180.0
}
fn default_wave_len() -> f64 {
    2.0
}
fn default_tank_dx() -> f64 {
    0.15
}
fn default_tank_steps() -> usize {
    8
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum WorkflowStep {
    /// Import a STEP (`.step`/`.stp`), IGES (`.iges`/`.igs`), or Rhino 3DM (`.3dm`) CAD file; binds `MeshArtifact` under `id`.
    #[serde(rename = "cad.import")]
    CadImport {
        #[serde(default)]
        id: Option<String>,
        path: PathBuf,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        tol: f64,
        #[serde(default = "default_cad_rel_tol")]
        rel_tol: f64,
        #[serde(default)]
        max_edge: f64,
        #[serde(default = "default_cad_max_tris")]
        max_triangles: usize,
        #[serde(default)]
        to_metres: bool,
        #[serde(default)]
        mirror_y: bool,
        #[serde(default)]
        flip_all: bool,
        #[serde(default = "default_true")]
        heal: bool,
    },

    /// Generate a reference watertight hull mesh (`barge` or `wigley`) in memory and/or as `.stl`.
    #[serde(rename = "hydro.preset")]
    HydroPreset {
        #[serde(default)]
        id: Option<String>,
        kind: String,
        #[serde(default = "default_hull_length")]
        length: f64,
        #[serde(default = "default_hull_beam")]
        beam: f64,
        #[serde(default = "default_hull_draft")]
        draft: f64,
        #[serde(default = "default_hull_freeboard")]
        freeboard: f64,
        #[serde(default = "default_mesh_nx")]
        n_x: usize,
        #[serde(default = "default_mesh_nz")]
        n_z: usize,
        #[serde(default)]
        out: Option<PathBuf>,
    },

    /// Fit a variational bicubic B-spline hull (`lam_cad/hull_cad.lay`); binds mesh, stations, and optional direct SDF under `id`.
    #[serde(rename = "hull.solve")]
    HullSolve {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        preset: Option<String>,
        /// Optional in-memory `$<step_id>` or disk path to a `.vbs.json` specification.
        #[serde(default)]
        vbs: Option<String>,
        #[serde(default)]
        spec: Option<PathBuf>,
        #[serde(default = "default_hull_length")]
        length: f64,
        #[serde(default = "default_hull_beam")]
        beam: f64,
        #[serde(default = "default_hull_draft")]
        draft: f64,
        #[serde(default = "default_hull_freeboard")]
        freeboard: f64,
        #[serde(default = "default_u_samples")]
        u_samples: usize,
        #[serde(default = "default_v_samples")]
        v_samples: usize,
        #[serde(default = "default_n_stations")]
        n_stations: usize,
        /// Bake direct Newton B-spline SDF in memory even when `sdf` output path is omitted.
        #[serde(default)]
        bake_direct_sdf: bool,
        #[serde(default = "default_h_fine")]
        h_fine: f64,
        #[serde(default = "default_padding")]
        padding: f64,
        #[serde(default)]
        out_spec: Option<PathBuf>,
        #[serde(default)]
        stl: Option<PathBuf>,
        #[serde(default)]
        stations: Option<PathBuf>,
        #[serde(default)]
        sdf: Option<PathBuf>,
    },

    /// Bake a closed mesh (`$<step_id>` or `.stl` path) into a format-v2 two-level `SDFBrick`.
    #[serde(rename = "sdf.bake")]
    SdfBake {
        #[serde(default)]
        id: Option<String>,
        mesh: String,
        #[serde(default = "default_sdf_res")]
        resolution: usize,
        #[serde(default)]
        h_fine: Option<f64>,
        #[serde(default)]
        sym_y: bool,
        #[serde(default = "default_band_cells")]
        band_cells: f64,
        #[serde(default)]
        out: Option<PathBuf>,
    },

    /// Sample and inspect a format-v2 `SDFBrick` (`$<step_id>` or disk path).
    #[serde(rename = "sdf.inspect")]
    SdfInspect {
        #[serde(default)]
        id: Option<String>,
        brick: String,
        #[serde(default)]
        probes: Vec<[f64; 3]>,
    },

    /// Evaluate fixed-pose displaced volume, CB, `S_wet`, `A_wp`, `BM_T`, `BM_L`, and `@grad` `-dVol/d(cg.z)`.
    #[serde(rename = "hydro.eval", alias = "hydro.bml")]
    HydroEval {
        #[serde(default)]
        id: Option<String>,
        mesh: String,
        #[serde(default)]
        cg_z: f64,
        #[serde(default)]
        heel_deg: f64,
        #[serde(default)]
        pitch_deg: f64,
    },

    /// Solve coupled 2-DOF `(dz, trim)` SE(3) hydrostatic equilibrium and righting arm `GZ`.
    #[serde(rename = "hydro.eq")]
    HydroEq {
        #[serde(default)]
        id: Option<String>,
        mesh: String,
        disp: f64,
        lcg: f64,
        #[serde(default)]
        tcg: f64,
        kg: f64,
        #[serde(default)]
        heel_deg: f64,
        #[serde(default)]
        moment_vol: f64,
    },

    /// Sweep free-trim `GZ` righting-arm curve across heel angles; binds `TableArtifact` under `id`.
    #[serde(rename = "hydro.gz")]
    HydroGz {
        #[serde(default)]
        id: Option<String>,
        mesh: String,
        disp: f64,
        lcg: f64,
        #[serde(default)]
        tcg: f64,
        kg: f64,
        #[serde(default)]
        heel_min: f64,
        #[serde(default = "default_heel_max")]
        heel_max: f64,
        #[serde(default = "default_n_heels")]
        n_heels: usize,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
    },

    /// Optimize longitudinal mesh beam distribution via `@grad` L-BFGS-B at conserved displacement; binds optimized `MeshArtifact` under `id`.
    #[serde(rename = "hydro.opt")]
    HydroOpt {
        #[serde(default)]
        id: Option<String>,
        mesh: String,
        #[serde(default)]
        cg_z: f64,
        #[serde(default = "default_opt_bands")]
        n_bands: usize,
        #[serde(default = "default_min_scale")]
        min_scale: f64,
        #[serde(default = "default_max_scale")]
        max_scale: f64,
        #[serde(default = "default_smoothness")]
        smoothness: f64,
        #[serde(default = "default_max_iters")]
        max_iters: usize,
        #[serde(default)]
        check_fd: bool,
        #[serde(default)]
        out: Option<PathBuf>,
    },

    /// Solve nonlinear 3D steady wave resistance (forward Metal/CPU 5-level GMG + optional M6 WLS & dry-transom BC; `with_grad = true` routes to `@grad` adjoint) on `$brick`.
    #[serde(rename = "hullwave.steady")]
    HullwaveSteady {
        #[serde(default)]
        id: Option<String>,
        brick: String,
        #[serde(default)]
        mesh: Option<String>,
        #[serde(default = "default_hw_speed")]
        speed: f64,
        #[serde(default)]
        free_2dof: bool,
        #[serde(default)]
        mass_kg: Option<f64>,
        #[serde(default = "default_hw_cpl")]
        cells_per_len: usize,
        #[serde(default = "default_hw_nz")]
        nz: usize,
        #[serde(default)]
        h_depth: Option<f64>,
        #[serde(default)]
        wetted_area_m2: Option<f64>,
        #[serde(default = "default_hw_form_factor", alias = "form_factor")]
        form_factor_1pk: f64,
        #[serde(default)]
        waterline_length_m: Option<f64>,
        #[serde(default)]
        demihull_offset: f64,
        #[serde(default)]
        transom_mode: TransomMode,
        #[serde(default)]
        yaw180: bool,
        #[serde(default)]
        wave_out: Option<PathBuf>,
        #[serde(default)]
        with_grad: bool,
    },

    /// Sweep steady nonlinear hull wave resistance (forward Metal/CPU 5-level GMG + optional M6 WLS, ITTC-57 friction & 2-DOF squat/trim) across `speeds`; binds `TableArtifact`.
    #[serde(rename = "hullwave.polar")]
    HullwavePolar {
        #[serde(default)]
        id: Option<String>,
        brick: String,
        #[serde(default)]
        mesh: Option<String>,
        speeds: Vec<f64>,
        #[serde(default)]
        free_2dof: bool,
        #[serde(default)]
        mass_kg: Option<f64>,
        #[serde(default = "default_hw_cpl")]
        cells_per_len: usize,
        #[serde(default = "default_hw_nz")]
        nz: usize,
        #[serde(default)]
        h_depth: Option<f64>,
        #[serde(default)]
        wetted_area_m2: Option<f64>,
        #[serde(default = "default_hw_form_factor", alias = "form_factor")]
        form_factor_1pk: f64,
        #[serde(default)]
        waterline_length_m: Option<f64>,
        #[serde(default)]
        demihull_offset: f64,
        #[serde(default)]
        transom_mode: TransomMode,
        #[serde(default)]
        yaw180: bool,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
    },

    /// Optimize 3 smooth longitudinal hull SDF morph modes via `@grad` L-BFGS-B; binds optimized `SdfBrickArtifact` under `id`.
    #[serde(rename = "hullwave.opt")]
    HullwaveOpt {
        #[serde(default)]
        id: Option<String>,
        brick: String,
        #[serde(default = "default_hw_speed")]
        speed: f64,
        #[serde(default)]
        free_2dof: bool,
        #[serde(default)]
        mass_kg: Option<f64>,
        #[serde(default = "default_hw_cpl")]
        cells_per_len: usize,
        #[serde(default = "default_hw_nz")]
        nz: usize,
        #[serde(default)]
        h_depth: Option<f64>,
        #[serde(default)]
        wetted_area_m2: Option<f64>,
        #[serde(default)]
        waterline_length_m: Option<f64>,
        #[serde(default = "default_hw_max_morph")]
        max_morph_m: f64,
        #[serde(default = "default_hw_reg")]
        reg_weight: f64,
        #[serde(default = "default_hw_opt_iters")]
        max_iters: usize,
        #[serde(default)]
        check_fd: bool,
        #[serde(default)]
        out: Option<PathBuf>,
    },

    /// Evaluate single-wing or multi-surface T-foil 3D vortex-lattice forces.
    #[serde(rename = "foil.eval")]
    FoilEval {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        preset: Option<String>,
        #[serde(default)]
        wing: Option<String>,
        #[serde(default = "default_foil_span")]
        span: f64,
        #[serde(default = "default_foil_chord")]
        chord: f64,
        #[serde(default = "default_foil_twist_deg")]
        twist_deg: f64,
        #[serde(default)]
        camber: f64,
        #[serde(default = "default_foil_depth")]
        depth_m: f64,
        #[serde(default = "default_foil_u")]
        u_inf: f64,
        #[serde(default)]
        alpha_deg: f64,
        #[serde(default = "default_foil_ns")]
        ns: usize,
        #[serde(default = "default_foil_nc")]
        nc: usize,
        #[serde(default)]
        image_mode: i32,
        #[serde(default)]
        x_ref: f64,
    },

    /// Optimize spanwise wing twist via `@grad` L-BFGS-B at `target_lift_n`; binds `FoilWingSpec` under `id`.
    #[serde(rename = "foil.opt")]
    FoilOpt {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        wing: Option<String>,
        #[serde(default = "default_foil_span")]
        span: f64,
        #[serde(default = "default_foil_chord")]
        chord: f64,
        #[serde(default = "default_foil_depth")]
        depth_m: f64,
        #[serde(default = "default_foil_u")]
        u_inf: f64,
        #[serde(default = "default_foil_target_lift")]
        target_lift_n: f64,
        #[serde(default = "default_foil_ns")]
        ns: usize,
        #[serde(default = "default_foil_nc")]
        nc: usize,
        #[serde(default = "default_max_iters")]
        max_iters: usize,
        #[serde(default)]
        check_fd: bool,
        #[serde(default)]
        out: Option<PathBuf>,
    },

    /// Sweep multi-surface hydrofoil angle of attack polar; binds `TableArtifact` under `id`.
    #[serde(rename = "foil.polar")]
    FoilPolar {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        preset: Option<String>,
        #[serde(default)]
        wing: Option<String>,
        #[serde(default = "default_foil_u")]
        u_inf: f64,
        #[serde(default = "default_alpha_min")]
        alpha_min: f64,
        #[serde(default = "default_alpha_max")]
        alpha_max: f64,
        #[serde(default = "default_n_alphas")]
        n_alphas: usize,
        #[serde(default)]
        x_ref: f64,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
    },

    /// Optimize propeller blade `pitch_d` (and optional `camber_c`) via `@grad` L-BFGS-B at `kt_target`; binds `PropSpec`.
    #[serde(rename = "prop.opt")]
    PropOpt {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        preset: Option<String>,
        #[serde(default)]
        prop: Option<String>,
        #[serde(default = "default_prop_diam")]
        diam_m: f64,
        #[serde(default = "default_prop_blades")]
        z_blades: usize,
        #[serde(default = "default_prop_rps")]
        n_rps: f64,
        #[serde(default = "default_prop_j")]
        j_adv: f64,
        #[serde(default = "default_prop_kt_target")]
        kt_target: f64,
        #[serde(default)]
        vary_camber: bool,
        #[serde(default = "default_max_iters")]
        max_iters: usize,
        #[serde(default)]
        check_fd: bool,
        #[serde(default)]
        out: Option<PathBuf>,
    },

    /// Sweep open-water propeller curve across `J` and fit quadratic `SpPropCurve`; binds `TableArtifact`, `PropSpec` & `PropQuadraticCurve`.
    #[serde(rename = "prop.polar")]
    PropPolar {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        preset: Option<String>,
        #[serde(default)]
        prop: Option<String>,
        #[serde(default = "default_prop_diam")]
        diam_m: f64,
        #[serde(default = "default_prop_blades")]
        z_blades: usize,
        #[serde(default = "default_prop_rps")]
        n_rps: f64,
        #[serde(default = "default_prop_j_min")]
        j_min: f64,
        #[serde(default = "default_prop_j_max")]
        j_max: f64,
        #[serde(default = "default_prop_n_pts")]
        n_points: usize,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
    },

    /// Generate closed outward-CCW 3D propeller blade `MeshArtifact` (`prop_cad`); binds `MeshArtifact` under `id`.
    #[serde(rename = "prop.mesh")]
    PropMesh {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        preset: Option<String>,
        #[serde(default)]
        prop: Option<String>,
        #[serde(default = "default_prop_diam")]
        diam_m: f64,
        #[serde(default = "default_prop_blades")]
        z_blades: usize,
        #[serde(default = "default_prop_nu")]
        nu: usize,
        #[serde(default = "default_prop_nv")]
        nv: usize,
        #[serde(default = "default_te_min_mm")]
        te_min_mm: f64,
        #[serde(default = "default_true")]
        all_blades: bool,
        #[serde(default)]
        out: Option<PathBuf>,
    },

    /// Solve ITTC-78 FPP self-propulsion curve from `$polar` + optional `$prop_curve`; binds `TableArtifact` under `id`.
    #[serde(rename = "self_prop.solve")]
    SelfPropSolve {
        #[serde(default)]
        id: Option<String>,
        polar: String,
        #[serde(default)]
        prop_curve: Option<String>,
        #[serde(default = "default_prop_diam")]
        diam_m: f64,
        #[serde(default = "default_rho_water")]
        rho: f64,
        #[serde(default = "default_wake_frac")]
        wake_frac: f64,
        #[serde(default = "default_thrust_ded")]
        thrust_ded: f64,
        #[serde(default = "default_eta_r")]
        eta_r: f64,
        #[serde(default)]
        sfc: f64,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
    },

    /// Evaluate 6-DOF STF strip-theory RAO polar & added resistance; binds `TableArtifact` under `id`.
    #[serde(rename = "seakeeping.rao")]
    SeakeepingRao {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        preset: Option<String>,
        #[serde(default)]
        stations: Option<String>,
        #[serde(default)]
        zwl: f64,
        #[serde(default)]
        rho: Option<f64>,
        #[serde(default)]
        kg: Option<f64>,
        #[serde(default)]
        chine: f64,
        #[serde(default = "default_sk_speed")]
        speed_mps: f64,
        #[serde(default = "default_sk_headings")]
        headings_deg: Vec<f64>,
        #[serde(default = "default_lam_min")]
        lambda_over_l_min: f64,
        #[serde(default = "default_lam_max")]
        lambda_over_l_max: f64,
        #[serde(default = "default_n_freqs")]
        n_freqs: usize,
        #[serde(default = "default_sk_depth")]
        depth_m: f64,
        #[serde(default)]
        omega_moor: f64,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
    },

    /// Evaluate directional JONSWAP irregular-sea 6-DOF RMS motions, bow accel (g), MSI (%) & Ochi slamming.
    #[serde(rename = "seakeeping.irregular")]
    SeakeepingIrregular {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        preset: Option<String>,
        #[serde(default)]
        stations: Option<String>,
        #[serde(default)]
        zwl: f64,
        #[serde(default)]
        rho: Option<f64>,
        #[serde(default)]
        kg: Option<f64>,
        #[serde(default)]
        chine: f64,
        #[serde(default = "default_hs_m")]
        hs_m: f64,
        #[serde(default = "default_tp_s")]
        tp_s: f64,
        #[serde(default = "default_gamma")]
        gamma: f64,
        #[serde(default = "default_heading_deg")]
        heading_deg: f64,
        #[serde(default = "default_spread_s")]
        spread_s: f64,
        #[serde(default)]
        speed_mps: f64,
        #[serde(default = "default_sk_depth")]
        depth_m: f64,
        #[serde(default = "default_exposure_hr")]
        exposure_hours: f64,
        #[serde(default)]
        with_grad: bool,
    },

    /// Optimize longitudinal station beams via `@grad` L-BFGS-B for irregular-sea seakeeping; binds `StationsSpec` under `id`.
    #[serde(rename = "seakeeping.strip_opt")]
    SeakeepingStripOpt {
        #[serde(default)]
        id: Option<String>,
        stations: String,
        #[serde(default)]
        zwl: f64,
        #[serde(default = "default_rho_seawater")]
        rho: f64,
        #[serde(default = "default_hs_m")]
        hs_m: f64,
        #[serde(default = "default_tp_s")]
        tp_s: f64,
        #[serde(default = "default_gamma")]
        gamma: f64,
        #[serde(default = "default_heading_deg")]
        heading_deg: f64,
        #[serde(default = "default_spread_s")]
        spread_s: f64,
        #[serde(default)]
        speed_mps: f64,
        #[serde(default = "default_sk_depth")]
        depth_m: f64,
        #[serde(default = "default_max_iters")]
        max_iters: usize,
        #[serde(default)]
        check_fd: bool,
        #[serde(default)]
        out: Option<PathBuf>,
    },

    /// Jointly optimize B-spline hull targets & bilge keels via `@grad` L-BFGS-B (`hull_roll_opt`); binds `VbsHullSpec` under `id`.
    #[serde(rename = "seakeeping.roll_opt")]
    SeakeepingRollOpt {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        preset: Option<String>,
        #[serde(default)]
        vbs: Option<String>,
        #[serde(default = "default_hull_length")]
        length: f64,
        #[serde(default = "default_hull_beam")]
        beam: f64,
        #[serde(default = "default_hull_draft")]
        draft: f64,
        #[serde(default = "default_hull_freeboard")]
        freeboard: f64,
        #[serde(default = "default_zeta_target")]
        zeta_target: f64,
        #[serde(default = "default_sk_speed")]
        u_fwd_mps: f64,
        #[serde(default = "default_og_m")]
        og_m: f64,
        #[serde(default = "default_b_bk_m")]
        b_bk_m: f64,
        #[serde(default = "default_l_bk_m")]
        l_bk_m: f64,
        #[serde(default = "default_max_iters")]
        max_iters: usize,
        #[serde(default)]
        check_fd: bool,
        #[serde(default)]
        out: Option<PathBuf>,
    },

    /// Run 3D time-domain 6-DOF potential-flow seakeeping (forward Metal/CPU 5-level GMG + RK4 + optional M6 WLS & dry-transom BC; `with_grad = true` routes to Revolve `@grad` in `hullwave_grad_td`).
    #[serde(rename = "hullwave.seakeeping")]
    HullwaveSeakeeping {
        #[serde(default)]
        id: Option<String>,
        brick: String,
        #[serde(default)]
        mesh: Option<String>,
        #[serde(default)]
        speed: f64,
        #[serde(default)]
        wave_amp_m: f64,
        #[serde(default = "default_td_wave_len")]
        wavelength_m: f64,
        #[serde(default = "default_td_heading_deg")]
        heading_deg: f64,
        #[serde(default = "default_td_dof_mask")]
        dof_mask: i32,
        #[serde(default)]
        mass_kg: Option<f64>,
        #[serde(default = "default_hw_cpl")]
        cells_per_len: usize,
        #[serde(default = "default_hw_nz")]
        nz: usize,
        #[serde(default)]
        h_depth: Option<f64>,
        #[serde(default = "default_td_steps")]
        steps: usize,
        #[serde(default)]
        avg_start_step: usize,
        #[serde(default = "default_td_dt")]
        dt: f64,
        #[serde(default)]
        t_fade: f64,
        #[serde(default)]
        omega_moor: f64,
        #[serde(default)]
        demihull_offset: f64,
        #[serde(default)]
        transom_mode: TransomMode,
        #[serde(default)]
        roll_damp_lin: f64,
        #[serde(default)]
        roll_damp_quad: f64,
        #[serde(default)]
        yaw180: bool,
        #[serde(default)]
        use_f32: bool,
        #[serde(default)]
        with_grad: bool,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
    },

    /// Run forward two-phase `k-omega SST` + 5-level MG wave-basin simulation (`seakeeping`); binds `TableArtifact`.
    #[serde(rename = "seakeeping.tank")]
    SeakeepingTank {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        brick: Option<String>,
        #[serde(default = "default_hull_length")]
        length: f64,
        #[serde(default = "default_hull_beam")]
        beam: f64,
        #[serde(default = "default_hull_draft")]
        draft: f64,
        #[serde(default = "default_tank_dx")]
        dx: f64,
        #[serde(default = "default_tank_steps")]
        steps: usize,
        #[serde(default)]
        u_inf: f64,
        #[serde(default)]
        wave_amp_m: f64,
        #[serde(default = "default_wave_len")]
        wavelength_m: f64,
        #[serde(default)]
        irregular_sea: Option<WaveTankIrregularSeaSpec>,
        #[serde(default)]
        free_heave_pitch: bool,
        #[serde(default)]
        mass_kg: Option<f64>,
        #[serde(default)]
        iyy_kg_m2: Option<f64>,
        #[serde(default)]
        use_pcg: bool,
        /// Use Stage-2 rectilinear stretched grid (`sk*_stretched_*` kernels; requires `brick`).
        #[serde(default)]
        stretched: bool,
        /// Use Stage-2 Hybrid Spalding wall-law SST when `stretched = true` (default `true`).
        #[serde(default = "default_true")]
        hybrid: bool,
        /// Compute 2-step calm-water hydrostatic tare when `stretched = true` & free 2-DOF (default `true`).
        #[serde(default = "default_true")]
        tare_static: bool,
        /// Optional stretched grid cell counts `[nx, ny, nz]` (defaults to `[48, 24, 20]` when `stretched = true`).
        #[serde(default)]
        dims: Option<[usize; 3]>,
        /// Optional core longitudinal spacing `dx_core` [m] when `stretched = true` (auto-sized from brick if omitted).
        #[serde(default)]
        dx_core: Option<f64>,
        /// Optional in-memory `$hullwave_step` reference to warm-start stretched VOF via `project_hullwave_to_vof_ic`.
        #[serde(default)]
        warm_start: Option<String>,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
        #[serde(default)]
        vtr: Option<PathBuf>,
        #[serde(default)]
        field_out: Option<PathBuf>,
        #[serde(default)]
        wave_out: Option<PathBuf>,
        #[serde(default)]
        iso_stl: Option<PathBuf>,
        #[serde(default)]
        capture_field: bool,
        #[serde(default = "default_frame_every")]
        frame_every: usize,
        #[serde(default = "default_video_fps")]
        fps: u32,
        #[serde(default)]
        layout: FrameLayout,
        #[serde(default = "default_video_width")]
        video_width: u32,
        #[serde(default = "default_video_height")]
        video_height: u32,
        #[serde(default = "default_one_u32")]
        ssaa: u32,
        #[serde(default = "default_one_f64")]
        wave_amp_scale: f64,
        #[serde(default = "default_slice_field")]
        slice_field: String,
        #[serde(default)]
        apng: Option<PathBuf>,
        #[serde(default)]
        mp4: Option<PathBuf>,
        #[serde(default)]
        storyboard: Option<PathBuf>,
        #[serde(default)]
        frames_dir: Option<PathBuf>,
        #[serde(default)]
        snapshots_dir: Option<PathBuf>,
    },

    /// Multi-fidelity HullWave -> Stage-2 Stretched Hybrid VOF warm-start workflow; binds `TableArtifact`, `VolumeFieldArtifact` & `WaveFieldArtifact`.
    #[serde(rename = "seakeeping.multifidelity")]
    SeakeepingMultifidelity {
        #[serde(default)]
        id: Option<String>,
        brick: String,
        #[serde(default)]
        mesh: Option<String>,
        #[serde(default = "default_hw_speed")]
        speed: f64,
        #[serde(default = "default_tank_steps")]
        steps: usize,
        #[serde(default = "default_mf_dims")]
        dims: [usize; 3],
        #[serde(default)]
        dx_core: Option<f64>,
        #[serde(default)]
        dt: Option<f64>,
        #[serde(default = "default_hw_cpl")]
        hw_cells_per_len: usize,
        #[serde(default = "default_hw_nz")]
        hw_nz: usize,
        #[serde(default)]
        transom_mode: TransomMode,
        /// Rotate canonical bow-at-`-x` bricks 180 deg into HullWave so HullWave and VOF freestreams align (default `true`).
        #[serde(default = "default_true")]
        yaw180: bool,
        #[serde(default)]
        free_2dof: bool,
        #[serde(default)]
        mass_kg: Option<f64>,
        #[serde(default)]
        iyy_kg_m2: Option<f64>,
        #[serde(default)]
        wetted_area_m2: Option<f64>,
        #[serde(default)]
        compare_cold: bool,
        #[serde(default = "default_true")]
        hybrid: bool,
        #[serde(default)]
        use_pcg: bool,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
        #[serde(default)]
        vtr: Option<PathBuf>,
        #[serde(default)]
        field_out: Option<PathBuf>,
        #[serde(default)]
        wave_out: Option<PathBuf>,
        #[serde(default)]
        iso_stl: Option<PathBuf>,
        #[serde(default)]
        capture_field: bool,
    },

    /// Run 3D periodic Taylor-Green vortex decay (`lam_les`); binds `TableArtifact` & `VolumeFieldArtifact` under `id`.
    #[serde(rename = "les.tgv")]
    LesTgv {
        #[serde(default)]
        id: Option<String>,
        #[serde(default = "default_les_tgv_n")]
        nx: usize,
        #[serde(default = "default_les_tgv_u0")]
        u0: f64,
        #[serde(default = "default_les_tgv_re")]
        reynolds: f64,
        #[serde(default)]
        sgs: LesSgsModel,
        #[serde(default = "default_les_steps")]
        steps: usize,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
        #[serde(default)]
        vtr: Option<PathBuf>,
        #[serde(default)]
        field_out: Option<PathBuf>,
        #[serde(default)]
        capture_field: bool,
    },

    /// Run 3D curved-wall SDF submerged wake (`lam_les`); binds `TableArtifact` & `VolumeFieldArtifact` under `id`.
    #[serde(rename = "les.wake")]
    LesWake {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        brick: Option<String>,
        #[serde(default = "default_cfd_foil_preset")]
        preset: String,
        #[serde(default = "default_cfd_alpha")]
        alpha_deg: f64,
        #[serde(default = "default_les_cpc")]
        cells_per_chord: usize,
        #[serde(default = "default_cfd_dx")]
        dx: f64,
        #[serde(default = "default_les_u_lat")]
        u_lat: f64,
        #[serde(default = "default_les_wake_re")]
        reynolds: f64,
        #[serde(default)]
        sgs: LesSgsModel,
        #[serde(default = "default_les_steps")]
        steps: usize,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
        #[serde(default)]
        vtr: Option<PathBuf>,
        #[serde(default)]
        field_out: Option<PathBuf>,
        #[serde(default)]
        capture_field: bool,
    },

    /// Run axis-aligned block-mask two-phase VOF dam-break / falling-block (`lam_interfoam`); binds `TableArtifact` & `VolumeFieldArtifact`.
    #[serde(rename = "interfoam.dambreak")]
    InterfoamDambreak {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        preset: DambreakPreset,
        #[serde(default = "default_cfd_dx")]
        dx: f64,
        #[serde(default)]
        dt: Option<f64>,
        #[serde(default = "default_les_steps")]
        steps: usize,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
        #[serde(default)]
        vtr: Option<PathBuf>,
        #[serde(default)]
        field_out: Option<PathBuf>,
        #[serde(default)]
        wave_out: Option<PathBuf>,
        #[serde(default)]
        iso_stl: Option<PathBuf>,
        #[serde(default)]
        capture_field: bool,
        #[serde(default = "default_frame_every")]
        frame_every: usize,
        #[serde(default = "default_video_fps")]
        fps: u32,
        #[serde(default = "default_video_width")]
        video_width: u32,
        #[serde(default = "default_slice_field")]
        slice_field: String,
        #[serde(default)]
        slice_axis: SliceAxis,
        #[serde(default)]
        slice_coord: Option<f64>,
        #[serde(default)]
        apng: Option<PathBuf>,
        #[serde(default)]
        mp4: Option<PathBuf>,
        #[serde(default)]
        storyboard: Option<PathBuf>,
        #[serde(default)]
        frames_dir: Option<PathBuf>,
        #[serde(default)]
        snapshots_dir: Option<PathBuf>,
    },

    /// Run sharp-GCIBM SDF two-phase viscous towing tank (`lam_interfoam`); binds `TableArtifact` & `VolumeFieldArtifact`.
    #[serde(rename = "interfoam.tank")]
    InterfoamTank {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        brick: Option<String>,
        #[serde(default = "default_if_craft_preset")]
        preset: String,
        #[serde(default = "default_cfd_alpha")]
        alpha_deg: f64,
        #[serde(default = "default_cfd_dx")]
        dx: f64,
        #[serde(default)]
        dt: Option<f64>,
        #[serde(default = "default_hw_speed")]
        u_inf: f64,
        #[serde(default)]
        z_ref: f64,
        #[serde(default)]
        stretched: bool,
        #[serde(default)]
        turbulence: InterfoamTurbulence,
        #[serde(default)]
        use_pcg: bool,
        #[serde(default)]
        vof_scheme: InterfoamVofScheme,
        #[serde(default)]
        cav_sigma: Option<f64>,
        #[serde(default = "default_les_steps")]
        steps: usize,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
        #[serde(default)]
        vtr: Option<PathBuf>,
        #[serde(default)]
        field_out: Option<PathBuf>,
        #[serde(default)]
        wave_out: Option<PathBuf>,
        #[serde(default)]
        iso_stl: Option<PathBuf>,
        #[serde(default)]
        capture_field: bool,
        #[serde(default = "default_frame_every")]
        frame_every: usize,
        #[serde(default = "default_video_fps")]
        fps: u32,
        #[serde(default)]
        layout: Option<FrameLayout>,
        #[serde(default = "default_video_width")]
        video_width: u32,
        #[serde(default = "default_video_height")]
        video_height: u32,
        #[serde(default = "default_one_u32")]
        ssaa: u32,
        #[serde(default = "default_one_f64")]
        wave_amp_scale: f64,
        #[serde(default = "default_slice_field")]
        slice_field: String,
        #[serde(default)]
        slice_axis: SliceAxis,
        #[serde(default)]
        slice_coord: Option<f64>,
        #[serde(default)]
        apng: Option<PathBuf>,
        #[serde(default)]
        mp4: Option<PathBuf>,
        #[serde(default)]
        storyboard: Option<PathBuf>,
        #[serde(default)]
        frames_dir: Option<PathBuf>,
        #[serde(default)]
        snapshots_dir: Option<PathBuf>,
    },

    /// Sweep 3D water-tunnel viscous hydrofoil polar (`CL`, `CD_p`, `CD_v`, `CD+disk`, `CM` vs Zarruk et al. 2014); binds `TableArtifact`.
    #[serde(rename = "interfoam.foil_polar")]
    InterfoamFoilPolar {
        #[serde(default)]
        id: Option<String>,
        #[serde(default = "default_cfd_foil_preset")]
        preset: String,
        #[serde(default = "default_amc_re_wf")]
        reynolds: f64,
        #[serde(default = "default_amc_alphas_wf")]
        alphas_deg: Vec<f64>,
        #[serde(default = "default_amc_cpc_wf")]
        cells_per_chord: f64,
        #[serde(default = "default_amc_transits_wf")]
        transits: f64,
        #[serde(default)]
        steps_override: Option<usize>,
        #[serde(default = "default_true")]
        stretched: bool,
        #[serde(default)]
        turbulence: InterfoamTurbulence,
        #[serde(default)]
        three_z_offsets: bool,
        #[serde(default)]
        out: Option<PathBuf>,
        #[serde(default)]
        csv: Option<PathBuf>,
    },

    /// Headless 3D raymarched PNG of a format-v2 `SDFBrick` + optional `WaveFieldArtifact` (`lam-render`).
    #[serde(rename = "render.sdf")]
    RenderSdf {
        #[serde(default)]
        id: Option<String>,
        brick: String,
        #[serde(default)]
        wave: Option<String>,
        out: PathBuf,
        #[serde(default)]
        mode: SdfRenderMode,
        #[serde(default = "default_render_width")]
        width: u32,
        #[serde(default = "default_render_height")]
        height: u32,
        #[serde(default = "default_render_azimuth")]
        azimuth_deg: f64,
        #[serde(default = "default_render_elevation")]
        elevation_deg: f64,
        #[serde(default = "default_render_distance")]
        distance_scale: f64,
        #[serde(default = "default_one_u32")]
        ssaa: u32,
        #[serde(default = "default_true")]
        show_water: bool,
        #[serde(default)]
        show_lines: bool,
        #[serde(default = "default_one_f64")]
        wave_amp_scale: f64,
    },

    /// Render a 2D orthogonal CFD slice PNG from an in-memory `$<step_id>` or `.field.json` volume artifact.
    #[serde(rename = "render.slice")]
    RenderSlice {
        #[serde(default)]
        id: Option<String>,
        field: String,
        #[serde(default = "default_slice_field")]
        scalar: String,
        #[serde(default)]
        axis: SliceAxis,
        #[serde(default)]
        coord: Option<f64>,
        #[serde(default = "default_slice_width_wf")]
        width: u32,
        #[serde(default)]
        height: Option<u32>,
        #[serde(default)]
        cmap: ColorMap,
        #[serde(default)]
        vmin: Option<f32>,
        #[serde(default)]
        vmax: Option<f32>,
        #[serde(default = "default_true")]
        show_free_surface: bool,
        #[serde(default = "default_true")]
        show_solid: bool,
        #[serde(default = "default_true")]
        colorbar: bool,
        out: PathBuf,
    },

    /// Render a top-down 2D wave elevation `eta(x, y)` heatmap PNG from `$<step_id>` or `.wave.json`.
    #[serde(rename = "render.wave")]
    RenderWave {
        #[serde(default)]
        id: Option<String>,
        wave: String,
        #[serde(default = "default_slice_width_wf")]
        width: u32,
        #[serde(default)]
        height: Option<u32>,
        #[serde(default = "default_rdbu_cmap")]
        cmap: ColorMap,
        #[serde(default)]
        vmax: Option<f32>,
        #[serde(default = "default_true")]
        colorbar: bool,
        #[serde(default = "default_true")]
        mirror_y: bool,
        out: PathBuf,
    },

    /// Extract a 3D Surface Nets isosurface mesh (`.stl`) from a `VolumeFieldArtifact`; binds `MeshArtifact` under `id`.
    #[serde(rename = "render.isosurface")]
    RenderIsosurface {
        #[serde(default)]
        id: Option<String>,
        field: String,
        #[serde(default = "default_slice_field")]
        scalar: String,
        #[serde(default = "default_iso_val")]
        iso: f32,
        #[serde(default = "default_iso_name")]
        name: String,
        #[serde(default)]
        stl: Option<PathBuf>,
    },

    /// Re-render a saved directory of `.field.json` / `.wave.json` CFD snapshots into APNG, MP4, storyboard PNG, or PNG frames.
    #[serde(rename = "render.sequence")]
    RenderSequence {
        #[serde(default)]
        id: Option<String>,
        snapshots_dir: PathBuf,
        #[serde(default)]
        brick: Option<String>,
        #[serde(default)]
        layout: Option<FrameLayout>,
        #[serde(default)]
        mode: SdfRenderMode,
        #[serde(default = "default_slice_field")]
        slice_field: String,
        #[serde(default)]
        axis: SliceAxis,
        #[serde(default)]
        coord: Option<f64>,
        #[serde(default)]
        cmap: ColorMap,
        #[serde(default)]
        vmin: Option<f32>,
        #[serde(default)]
        vmax: Option<f32>,
        #[serde(default = "default_video_width")]
        width: u32,
        #[serde(default = "default_video_height")]
        height: u32,
        #[serde(default = "default_render_azimuth")]
        azimuth_deg: f64,
        #[serde(default = "default_render_elevation")]
        elevation_deg: f64,
        #[serde(default = "default_render_distance")]
        distance_scale: f64,
        #[serde(default = "default_one_u32")]
        ssaa: u32,
        #[serde(default = "default_true")]
        show_water: bool,
        #[serde(default)]
        show_lines: bool,
        #[serde(default = "default_one_f64")]
        wave_amp_scale: f64,
        #[serde(default)]
        z_ref: Option<f64>,
        #[serde(default = "default_video_fps")]
        fps: u32,
        #[serde(default)]
        apng: Option<PathBuf>,
        #[serde(default)]
        mp4: Option<PathBuf>,
        #[serde(default)]
        storyboard: Option<PathBuf>,
        #[serde(default)]
        frames_dir: Option<PathBuf>,
    },

    /// Open or update a 3D mesh window in `Lam Studio` (`if_connected = true` skips cleanly when headless).
    #[serde(rename = "view.mesh")]
    ViewMesh {
        #[serde(default)]
        id: Option<String>,
        mesh: String,
        #[serde(default)]
        window_id: Option<String>,
        #[serde(default)]
        title: Option<String>,
        #[serde(default)]
        focus: bool,
        #[serde(default = "default_true")]
        if_connected: bool,
    },

    /// Open or update a 3D raymarched `SDFBrick` window in `Lam Studio` (with optional dynamic wave field).
    #[serde(rename = "view.sdf")]
    ViewSdf {
        #[serde(default)]
        id: Option<String>,
        brick: String,
        #[serde(default)]
        wave: Option<String>,
        #[serde(default)]
        mode: SdfRenderMode,
        #[serde(default = "default_true")]
        show_water: bool,
        #[serde(default)]
        show_lines: bool,
        #[serde(default = "default_render_azimuth")]
        azimuth_deg: f64,
        #[serde(default = "default_render_elevation")]
        elevation_deg: f64,
        #[serde(default = "default_one_f64")]
        wave_amp_scale: f64,
        #[serde(default)]
        window_id: Option<String>,
        #[serde(default)]
        title: Option<String>,
        #[serde(default)]
        focus: bool,
        #[serde(default = "default_true")]
        if_connected: bool,
    },

    /// Open or update a 2D plot window in `Lam Studio` from a `TableArtifact` (`$<step_id>` or `.table.json`).
    #[serde(rename = "view.plot")]
    ViewPlot {
        #[serde(default)]
        id: Option<String>,
        table: String,
        #[serde(default = "default_plot_x")]
        x: String,
        #[serde(default = "default_plot_y")]
        y: String,
        #[serde(default)]
        window_id: Option<String>,
        #[serde(default)]
        title: Option<String>,
        #[serde(default = "default_true")]
        if_connected: bool,
    },

    /// Capture an offscreen PNG snapshot from an open `Lam Studio` window.
    #[serde(rename = "view.snapshot")]
    ViewSnapshot {
        #[serde(default)]
        id: Option<String>,
        out: PathBuf,
        #[serde(default)]
        window_id: Option<String>,
        #[serde(default)]
        width: Option<u32>,
        #[serde(default)]
        height: Option<u32>,
        #[serde(default = "default_ssaa")]
        ssaa: u32,
        #[serde(default = "default_true")]
        if_connected: bool,
    },
}

impl WorkflowStep {
    pub fn op_name(&self) -> &'static str {
        match self {
            Self::CadImport { .. } => "cad.import",
            Self::HydroPreset { .. } => "hydro.preset",
            Self::HullSolve { .. } => "hull.solve",
            Self::SdfBake { .. } => "sdf.bake",
            Self::SdfInspect { .. } => "sdf.inspect",
            Self::HydroEval { .. } => "hydro.eval",
            Self::HydroEq { .. } => "hydro.eq",
            Self::HydroGz { .. } => "hydro.gz",
            Self::HydroOpt { .. } => "hydro.opt",
            Self::HullwaveSteady { .. } => "hullwave.steady",
            Self::HullwavePolar { .. } => "hullwave.polar",
            Self::HullwaveOpt { .. } => "hullwave.opt",
            Self::HullwaveSeakeeping { .. } => "hullwave.seakeeping",
            Self::FoilEval { .. } => "foil.eval",
            Self::FoilOpt { .. } => "foil.opt",
            Self::FoilPolar { .. } => "foil.polar",
            Self::PropOpt { .. } => "prop.opt",
            Self::PropPolar { .. } => "prop.polar",
            Self::PropMesh { .. } => "prop.mesh",
            Self::SelfPropSolve { .. } => "self_prop.solve",
            Self::SeakeepingRao { .. } => "seakeeping.rao",
            Self::SeakeepingIrregular { .. } => "seakeeping.irregular",
            Self::SeakeepingStripOpt { .. } => "seakeeping.strip_opt",
            Self::SeakeepingRollOpt { .. } => "seakeeping.roll_opt",
            Self::SeakeepingTank { .. } => "seakeeping.tank",
            Self::SeakeepingMultifidelity { .. } => "seakeeping.multifidelity",
            Self::LesTgv { .. } => "les.tgv",
            Self::LesWake { .. } => "les.wake",
            Self::InterfoamDambreak { .. } => "interfoam.dambreak",
            Self::InterfoamTank { .. } => "interfoam.tank",
            Self::InterfoamFoilPolar { .. } => "interfoam.foil_polar",
            Self::RenderSdf { .. } => "render.sdf",
            Self::RenderSlice { .. } => "render.slice",
            Self::RenderWave { .. } => "render.wave",
            Self::RenderIsosurface { .. } => "render.isosurface",
            Self::RenderSequence { .. } => "render.sequence",
            Self::ViewMesh { .. } => "view.mesh",
            Self::ViewSdf { .. } => "view.sdf",
            Self::ViewPlot { .. } => "view.plot",
            Self::ViewSnapshot { .. } => "view.snapshot",
        }
    }

    pub fn step_id(&self) -> Option<&str> {
        match self {
            Self::CadImport { id, .. }
            | Self::HydroPreset { id, .. }
            | Self::HullSolve { id, .. }
            | Self::SdfBake { id, .. }
            | Self::SdfInspect { id, .. }
            | Self::HydroEval { id, .. }
            | Self::HydroEq { id, .. }
            | Self::HydroGz { id, .. }
            | Self::HydroOpt { id, .. }
            | Self::HullwaveSteady { id, .. }
            | Self::HullwavePolar { id, .. }
            | Self::HullwaveOpt { id, .. }
            | Self::HullwaveSeakeeping { id, .. }
            | Self::FoilEval { id, .. }
            | Self::FoilOpt { id, .. }
            | Self::FoilPolar { id, .. }
            | Self::PropOpt { id, .. }
            | Self::PropPolar { id, .. }
            | Self::PropMesh { id, .. }
            | Self::SelfPropSolve { id, .. }
            | Self::SeakeepingRao { id, .. }
            | Self::SeakeepingIrregular { id, .. }
            | Self::SeakeepingStripOpt { id, .. }
            | Self::SeakeepingRollOpt { id, .. }
            | Self::SeakeepingTank { id, .. }
            | Self::SeakeepingMultifidelity { id, .. }
            | Self::LesTgv { id, .. }
            | Self::LesWake { id, .. }
            | Self::InterfoamDambreak { id, .. }
            | Self::InterfoamTank { id, .. }
            | Self::InterfoamFoilPolar { id, .. }
            | Self::RenderSdf { id, .. }
            | Self::RenderSlice { id, .. }
            | Self::RenderWave { id, .. }
            | Self::RenderIsosurface { id, .. }
            | Self::RenderSequence { id, .. }
            | Self::ViewMesh { id, .. }
            | Self::ViewSdf { id, .. }
            | Self::ViewPlot { id, .. }
            | Self::ViewSnapshot { id, .. } => id.as_deref(),
        }
    }
}

#[derive(Default)]
struct ArtifactSlot {
    mesh: Option<MeshArtifact>,
    mesh_path: Option<PathBuf>,
    vbs: Option<VbsHullSpec>,
    stations: Option<StationsSpec>,
    brick: Option<SdfBrickArtifact>,
    brick_json_path: Option<PathBuf>,
    table: Option<TableArtifact>,
    foil: Option<FoilWingSpec>,
    prop: Option<PropSpec>,
    prop_curve: Option<PropQuadraticCurve>,
    volume_field: Option<VolumeFieldArtifact>,
    wave_field: Option<WaveFieldArtifact>,
    steady_wave_field: Option<SteadyWaveField>,
}

fn default_mf_dims() -> [usize; 3] {
    [48, 24, 20]
}

fn default_render_width() -> u32 {
    800
}
fn default_render_height() -> u32 {
    480
}
fn default_render_azimuth() -> f64 {
    -130.0
}
fn default_render_elevation() -> f64 {
    22.0
}
fn default_render_distance() -> f64 {
    1.85
}
fn default_one_u32() -> u32 {
    1
}
fn default_one_f64() -> f64 {
    1.0
}
fn default_slice_field() -> String {
    "alpha".to_string()
}
fn default_slice_width_wf() -> u32 {
    960
}
fn default_rdbu_cmap() -> ColorMap {
    ColorMap::RdBu
}
fn default_iso_val() -> f32 {
    0.5
}
fn default_iso_name() -> String {
    "isosurface".to_string()
}
fn default_frame_every() -> usize {
    2
}
fn default_video_fps() -> u32 {
    15
}
fn default_video_width() -> u32 {
    640
}
fn default_video_height() -> u32 {
    380
}
fn default_hw_max_morph() -> f64 {
    0.04
}
fn default_hw_reg() -> f64 {
    10.0
}
fn default_hw_opt_iters() -> usize {
    12
}

fn default_hw_form_factor() -> f64 {
    1.0
}

/// Lazily initializes and reuses CPU and GPU runtimes & compiled solver bundles across all workflow steps.
struct SolverSession {
    backend_pref: BackendArg,
    rt_fast_f64: Option<Runtime>,
    rt_gpu_field: Option<Runtime>,
    hydro_solver: Option<HydrostaticsSolver>,
    vbs_solver: Option<VbsHullSolver>,
    sdf_baker: Option<MeshSdfBaker>,
    hullwave_forward_solver: Option<HullwaveForwardSolver>,
    hullwave_coupled_solver: Option<HullwaveCoupledSolver>,
    hullwave_solver: Option<HullwaveGradSolver>,
    hullwave_td_solver: Option<HullwaveTdSolver>,
    hullwave_td_f32_solver: Option<HullwaveTdSolver>,
    foil_solver: Option<FoilVlmSolver>,
    prop_solver: Option<PropVlmSolver>,
    self_prop_solver: Option<SelfPropulsionSolver>,
    strip_solver: Option<StripSeakeepingSolver>,
    roll_opt_solver: Option<HullRollOptSolver>,
    wave_tank_solver: Option<SeakeepingWaveTankSolver>,
    les_solver: Option<LesSolver>,
    interfoam_solver: Option<InterfoamSolver>,
    renderer: Option<SdfRaymarchRenderer>,
}

impl SolverSession {
    fn new(backend_pref: BackendArg) -> Self {
        Self {
            backend_pref,
            rt_fast_f64: None,
            rt_gpu_field: None,
            hydro_solver: None,
            vbs_solver: None,
            sdf_baker: None,
            hullwave_forward_solver: None,
            hullwave_coupled_solver: None,
            hullwave_solver: None,
            hullwave_td_solver: None,
            hullwave_td_f32_solver: None,
            foil_solver: None,
            prop_solver: None,
            self_prop_solver: None,
            strip_solver: None,
            roll_opt_solver: None,
            wave_tank_solver: None,
            les_solver: None,
            interfoam_solver: None,
            renderer: None,
        }
    }

    fn ensure_fast_f64_rt(&mut self) -> Result<&Runtime, String> {
        if self.rt_fast_f64.is_none() {
            let rt = Runtime::new(self.backend_pref.resolve(false)).map_err(|e| e.to_string())?;
            self.rt_fast_f64 = Some(rt);
        }
        Ok(self.rt_fast_f64.as_ref().unwrap())
    }

    fn ensure_gpu_field_rt(&mut self) -> Result<&Runtime, String> {
        if self.rt_gpu_field.is_none() {
            let rt = Runtime::new(self.backend_pref.resolve(true)).map_err(|e| e.to_string())?;
            self.rt_gpu_field = Some(rt);
        }
        Ok(self.rt_gpu_field.as_ref().unwrap())
    }

    fn hydro(&mut self) -> Result<&HydrostaticsSolver, String> {
        if self.hydro_solver.is_none() {
            let rt = self.ensure_fast_f64_rt()?.clone();
            self.hydro_solver = Some(HydrostaticsSolver::new(&rt)?);
        }
        Ok(self.hydro_solver.as_ref().unwrap())
    }

    fn vbs(&mut self) -> Result<&VbsHullSolver, String> {
        if self.vbs_solver.is_none() {
            let rt = self.ensure_fast_f64_rt()?.clone();
            self.vbs_solver = Some(VbsHullSolver::new(&rt)?);
        }
        Ok(self.vbs_solver.as_ref().unwrap())
    }

    fn sdf(&mut self) -> Result<&MeshSdfBaker, String> {
        if self.sdf_baker.is_none() {
            let rt = self.ensure_gpu_field_rt()?.clone();
            self.sdf_baker = Some(MeshSdfBaker::new(&rt)?);
        }
        Ok(self.sdf_baker.as_ref().unwrap())
    }

    fn hullwave_forward(&mut self) -> Result<&HullwaveForwardSolver, String> {
        if self.hullwave_forward_solver.is_none() {
            let rt = self.ensure_gpu_field_rt()?.clone();
            self.hullwave_forward_solver = Some(HullwaveForwardSolver::new(&rt)?);
        }
        Ok(self.hullwave_forward_solver.as_ref().unwrap())
    }

    fn hullwave_coupled(&mut self) -> Result<&HullwaveCoupledSolver, String> {
        if self.hullwave_coupled_solver.is_none() {
            let rt = self.ensure_gpu_field_rt()?.clone();
            self.hullwave_coupled_solver = Some(HullwaveCoupledSolver::new(&rt)?);
        }
        Ok(self.hullwave_coupled_solver.as_ref().unwrap())
    }

    fn hullwave(&mut self) -> Result<&HullwaveGradSolver, String> {
        if self.hullwave_solver.is_none() {
            let rt = self.ensure_fast_f64_rt()?.clone();
            self.hullwave_solver = Some(HullwaveGradSolver::new(&rt)?);
        }
        Ok(self.hullwave_solver.as_ref().unwrap())
    }

    fn hullwave_td(&mut self, use_f32: bool) -> Result<&HullwaveTdSolver, String> {
        if use_f32 {
            if self.hullwave_td_f32_solver.is_none() {
                let rt = self.ensure_gpu_field_rt()?.clone();
                self.hullwave_td_f32_solver = Some(HullwaveTdSolver::new(&rt)?);
            }
            Ok(self.hullwave_td_f32_solver.as_ref().unwrap())
        } else {
            if self.hullwave_td_solver.is_none() {
                let rt = self.ensure_fast_f64_rt()?.clone();
                self.hullwave_td_solver = Some(HullwaveTdSolver::new(&rt)?);
            }
            Ok(self.hullwave_td_solver.as_ref().unwrap())
        }
    }

    fn foil(&mut self) -> Result<&FoilVlmSolver, String> {
        if self.foil_solver.is_none() {
            let rt = self.ensure_fast_f64_rt()?.clone();
            self.foil_solver = Some(FoilVlmSolver::new(&rt)?);
        }
        Ok(self.foil_solver.as_ref().unwrap())
    }

    fn prop(&mut self) -> Result<&PropVlmSolver, String> {
        if self.prop_solver.is_none() {
            let rt = self.ensure_fast_f64_rt()?.clone();
            self.prop_solver = Some(PropVlmSolver::new(&rt)?);
        }
        Ok(self.prop_solver.as_ref().unwrap())
    }

    fn self_prop(&mut self) -> Result<&SelfPropulsionSolver, String> {
        if self.self_prop_solver.is_none() {
            let rt = self.ensure_fast_f64_rt()?.clone();
            self.self_prop_solver = Some(SelfPropulsionSolver::new(&rt)?);
        }
        Ok(self.self_prop_solver.as_ref().unwrap())
    }

    fn strip(&mut self) -> Result<&StripSeakeepingSolver, String> {
        if self.strip_solver.is_none() {
            let rt = self.ensure_fast_f64_rt()?.clone();
            self.strip_solver = Some(StripSeakeepingSolver::new(&rt)?);
        }
        Ok(self.strip_solver.as_ref().unwrap())
    }

    fn roll_opt(&mut self) -> Result<&HullRollOptSolver, String> {
        if self.roll_opt_solver.is_none() {
            let rt = self.ensure_fast_f64_rt()?.clone();
            self.roll_opt_solver = Some(HullRollOptSolver::new(&rt)?);
        }
        Ok(self.roll_opt_solver.as_ref().unwrap())
    }

    fn wave_tank(&mut self) -> Result<&SeakeepingWaveTankSolver, String> {
        if self.wave_tank_solver.is_none() {
            let rt = self.ensure_gpu_field_rt()?.clone();
            self.wave_tank_solver = Some(SeakeepingWaveTankSolver::new(&rt)?);
        }
        Ok(self.wave_tank_solver.as_ref().unwrap())
    }

    fn les(&mut self) -> Result<&LesSolver, String> {
        if self.les_solver.is_none() {
            let rt = self.ensure_gpu_field_rt()?.clone();
            self.les_solver = Some(LesSolver::new(&rt)?);
        }
        Ok(self.les_solver.as_ref().unwrap())
    }

    fn interfoam(&mut self) -> Result<&InterfoamSolver, String> {
        if self.interfoam_solver.is_none() {
            let rt = self.ensure_gpu_field_rt()?.clone();
            self.interfoam_solver = Some(InterfoamSolver::new(&rt)?);
        }
        Ok(self.interfoam_solver.as_ref().unwrap())
    }

    fn renderer(&mut self) -> Result<&SdfRaymarchRenderer, String> {
        if self.renderer.is_none() {
            let rt = self.ensure_gpu_field_rt()?.clone();
            self.renderer = Some(SdfRaymarchRenderer::new(&rt)?);
        }
        Ok(self.renderer.as_ref().unwrap())
    }
}

pub fn load_workflow_toml(path: &Path) -> Result<(WorkflowSpec, PathBuf), String> {
    let (raw, base_dir) = if path == Path::new("-") {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed reading workflow TOML from stdin: {e}"))?;
        let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
        (buf, cwd)
    } else {
        let txt = fs::read_to_string(path)
            .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        (txt, dir)
    };
    let spec: WorkflowSpec =
        toml::from_str(&raw).map_err(|e| format!("invalid workflow TOML: {e}"))?;
    if spec.steps.is_empty() {
        return Err("workflow TOML defines zero `[[step]]` entries".to_string());
    }
    validate_step_refs(&spec)?;
    Ok((spec, base_dir))
}

#[derive(Clone, Copy, Debug, Default)]
struct ProducedKinds {
    mesh: bool,
    brick: bool,
    stations: bool,
    vbs: bool,
    table: bool,
    foil: bool,
    prop: bool,
    prop_curve: bool,
    volume_field: bool,
    wave_field: bool,
    steady_wave_field: bool,
}

fn step_produced_kinds(step: &WorkflowStep) -> ProducedKinds {
    match step {
        WorkflowStep::CadImport { .. }
        | WorkflowStep::HydroPreset { .. }
        | WorkflowStep::HydroOpt { .. } => ProducedKinds {
            mesh: true,
            ..Default::default()
        },
        WorkflowStep::PropMesh { .. } => ProducedKinds {
            mesh: true,
            prop: true,
            ..Default::default()
        },
        WorkflowStep::SeakeepingStripOpt { .. } => ProducedKinds {
            stations: true,
            ..Default::default()
        },
        WorkflowStep::HullSolve {
            bake_direct_sdf,
            sdf,
            ..
        } => ProducedKinds {
            mesh: true,
            stations: true,
            vbs: true,
            brick: *bake_direct_sdf || sdf.is_some(),
            ..Default::default()
        },
        WorkflowStep::SeakeepingRollOpt { .. } => ProducedKinds {
            vbs: true,
            ..Default::default()
        },
        WorkflowStep::SdfBake { .. } => ProducedKinds {
            brick: true,
            ..Default::default()
        },
        WorkflowStep::HullwaveSteady { .. } | WorkflowStep::HullwaveOpt { .. } => ProducedKinds {
            brick: true,
            wave_field: true,
            steady_wave_field: true,
            ..Default::default()
        },
        WorkflowStep::HullwavePolar { .. } => ProducedKinds {
            brick: true,
            table: true,
            ..Default::default()
        },
        WorkflowStep::HullwaveSeakeeping { with_grad, .. } => ProducedKinds {
            brick: true,
            table: !*with_grad,
            ..Default::default()
        },
        WorkflowStep::SeakeepingTank { brick, .. }
        | WorkflowStep::InterfoamTank { brick, .. } => ProducedKinds {
            brick: brick.is_some(),
            table: true,
            volume_field: true,
            wave_field: true,
            ..Default::default()
        },
        WorkflowStep::SeakeepingMultifidelity { .. } => ProducedKinds {
            brick: true,
            table: true,
            volume_field: true,
            wave_field: true,
            ..Default::default()
        },
        WorkflowStep::LesWake { brick, .. } => ProducedKinds {
            brick: brick.is_some(),
            table: true,
            volume_field: true,
            ..Default::default()
        },
        WorkflowStep::InterfoamDambreak { .. } => ProducedKinds {
            table: true,
            volume_field: true,
            wave_field: true,
            ..Default::default()
        },
        WorkflowStep::LesTgv { .. } => ProducedKinds {
            table: true,
            volume_field: true,
            ..Default::default()
        },
        WorkflowStep::RenderIsosurface { .. } => ProducedKinds {
            mesh: true,
            ..Default::default()
        },
        WorkflowStep::HydroGz { .. }
        | WorkflowStep::FoilPolar { .. }
        | WorkflowStep::SelfPropSolve { .. }
        | WorkflowStep::SeakeepingRao { .. }
        | WorkflowStep::InterfoamFoilPolar { .. } => ProducedKinds {
            table: true,
            ..Default::default()
        },
        WorkflowStep::FoilEval { preset, wing, .. } => ProducedKinds {
            foil: wing.is_some() || preset.as_deref() != Some("t-foil"),
            ..Default::default()
        },
        WorkflowStep::FoilOpt { .. } => ProducedKinds {
            foil: true,
            ..Default::default()
        },
        WorkflowStep::PropOpt { .. } => ProducedKinds {
            prop: true,
            ..Default::default()
        },
        WorkflowStep::PropPolar { .. } => ProducedKinds {
            table: true,
            prop: true,
            prop_curve: true,
            ..Default::default()
        },
        WorkflowStep::SdfInspect { .. }
        | WorkflowStep::HydroEval { .. }
        | WorkflowStep::HydroEq { .. }
        | WorkflowStep::SeakeepingIrregular { .. }
        | WorkflowStep::RenderSdf { .. }
        | WorkflowStep::RenderSlice { .. }
        | WorkflowStep::RenderWave { .. }
        | WorkflowStep::RenderSequence { .. }
        | WorkflowStep::ViewMesh { .. }
        | WorkflowStep::ViewSdf { .. }
        | WorkflowStep::ViewPlot { .. }
        | WorkflowStep::ViewSnapshot { .. } => ProducedKinds::default(),
    }
}

fn validate_step_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn validate_step_refs(spec: &WorkflowSpec) -> Result<(), String> {
    let mut defined: HashMap<&str, (&'static str, ProducedKinds)> = HashMap::new();
    for (idx, step) in spec.steps.iter().enumerate() {
        let check_ref = |arg: &str, kind: &str| -> Result<(), String> {
            if let Some(ref_id) = arg.strip_prefix('$') {
                let Some(&(prod_op, kinds)) = defined.get(ref_id) else {
                    return Err(format!(
                        "step #{idx} (`{}`): unknown in-memory reference `${ref_id}` for `{kind}` (must match an earlier step `id`)",
                        step.op_name()
                    ));
                };
                let ok = match kind {
                    "mesh" => kinds.mesh,
                    "brick" => kinds.brick,
                    "stations" => kinds.stations,
                    "vbs" => kinds.vbs,
                    "table" | "polar" => kinds.table,
                    "wing" => kinds.foil,
                    "prop" => kinds.prop,
                    "prop_curve" => kinds.prop_curve || kinds.table,
                    "field" => kinds.volume_field,
                    "wave" => kinds.wave_field,
                    "steady_wave" => kinds.steady_wave_field,
                    _ => true,
                };
                if !ok {
                    return Err(format!(
                        "step #{idx} (`{}`): reference `${ref_id}` (from `{prod_op}`) does not produce a `{kind}` artifact",
                        step.op_name()
                    ));
                }
            }
            Ok(())
        };

        match step {
            WorkflowStep::SdfBake { mesh, .. }
            | WorkflowStep::ViewMesh { mesh, .. }
            | WorkflowStep::HydroEval { mesh, .. }
            | WorkflowStep::HydroEq { mesh, .. }
            | WorkflowStep::HydroGz { mesh, .. }
            | WorkflowStep::HydroOpt { mesh, .. } => {
                check_ref(mesh, "mesh")?;
            }
            WorkflowStep::HullSolve { vbs, .. } | WorkflowStep::SeakeepingRollOpt { vbs, .. } => {
                if let Some(v) = vbs {
                    check_ref(v, "vbs")?;
                }
            }
            WorkflowStep::SdfInspect { brick, .. }
            | WorkflowStep::HullwaveOpt { brick, .. } => {
                check_ref(brick, "brick")?;
            }
            WorkflowStep::HullwaveSteady {
                brick,
                mesh,
                transom_mode,
                form_factor_1pk,
                with_grad,
                ..
            } => {
                check_ref(brick, "brick")?;
                if *with_grad {
                    if mesh.is_some() {
                        return Err(format!(
                            "step #{idx} (`hullwave.steady`): `with_grad = true` does not support `mesh` M6 surface WLS"
                        ));
                    }
                    if *transom_mode != TransomMode::Auto {
                        return Err(format!(
                            "step #{idx} (`hullwave.steady`): `with_grad = true` does not support `transom_mode`"
                        ));
                    }
                    if !form_factor_1pk.is_finite() || (*form_factor_1pk - 1.0).abs() > 1.0e-12 {
                        return Err(format!(
                            "step #{idx} (`hullwave.steady`): `with_grad = true` does not support `form_factor_1pk`"
                        ));
                    }
                } else if let Some(m) = mesh {
                    check_ref(m, "mesh")?;
                }
            }
            WorkflowStep::HullwaveSeakeeping {
                brick,
                mesh,
                transom_mode,
                roll_damp_lin,
                roll_damp_quad,
                yaw180,
                with_grad,
                out,
                csv,
                ..
            } => {
                check_ref(brick, "brick")?;
                if *with_grad {
                    if out.is_some() || csv.is_some() {
                        return Err(format!(
                            "step #{idx} (`hullwave.seakeeping`): `out`/`csv` timeseries export is incompatible with `with_grad = true`"
                        ));
                    }
                    if mesh.is_some() {
                        return Err(format!(
                            "step #{idx} (`hullwave.seakeeping`): `with_grad = true` does not support `mesh` M6 surface WLS"
                        ));
                    }
                    if *transom_mode != TransomMode::Auto {
                        return Err(format!(
                            "step #{idx} (`hullwave.seakeeping`): `with_grad = true` does not support `transom_mode`"
                        ));
                    }
                    if !roll_damp_lin.is_finite()
                        || !roll_damp_quad.is_finite()
                        || *roll_damp_lin != 0.0
                        || *roll_damp_quad != 0.0
                    {
                        return Err(format!(
                            "step #{idx} (`hullwave.seakeeping`): `with_grad = true` does not support `roll_damp_lin`/`roll_damp_quad`"
                        ));
                    }
                    if *yaw180 {
                        return Err(format!(
                            "step #{idx} (`hullwave.seakeeping`): `with_grad = true` does not support `yaw180`"
                        ));
                    }
                } else if let Some(m) = mesh {
                    check_ref(m, "mesh")?;
                }
            }
            WorkflowStep::HullwavePolar { brick, mesh, .. }
            | WorkflowStep::SeakeepingMultifidelity { brick, mesh, .. } => {
                check_ref(brick, "brick")?;
                if let Some(m) = mesh {
                    check_ref(m, "mesh")?;
                }
            }
            WorkflowStep::RenderSdf { brick, wave, .. }
            | WorkflowStep::ViewSdf { brick, wave, .. } => {
                check_ref(brick, "brick")?;
                if let Some(w) = wave {
                    check_ref(w, "wave")?;
                }
            }
            WorkflowStep::RenderSlice { field, .. }
            | WorkflowStep::RenderIsosurface { field, .. } => {
                check_ref(field, "field")?;
            }
            WorkflowStep::RenderWave { wave, .. } => {
                check_ref(wave, "wave")?;
            }
            WorkflowStep::SeakeepingTank {
                brick,
                stretched,
                warm_start,
                ..
            } => {
                if (*stretched || warm_start.is_some()) && brick.is_none() {
                    return Err(format!(
                        "step #{idx} (`seakeeping.tank`): `stretched = true` or `warm_start` requires `brick`"
                    ));
                }
                if let Some(b) = brick {
                    check_ref(b, "brick")?;
                }
                if let Some(ws) = warm_start {
                    if !ws.starts_with('$') {
                        return Err(format!(
                            "step #{idx} (`seakeeping.tank`): `warm_start` must reference an earlier `hullwave.steady` step as `$step_id` (got `{ws}`)"
                        ));
                    }
                    check_ref(ws, "steady_wave")?;
                }
            }
            WorkflowStep::LesWake { brick, .. }
            | WorkflowStep::InterfoamTank { brick, .. }
            | WorkflowStep::RenderSequence { brick, .. } => {
                if let Some(b) = brick {
                    check_ref(b, "brick")?;
                }
            }
            WorkflowStep::SeakeepingRao { stations, .. }
            | WorkflowStep::SeakeepingIrregular { stations, .. } => {
                if let Some(st) = stations {
                    check_ref(st, "stations")?;
                }
            }
            WorkflowStep::FoilEval { wing, .. }
            | WorkflowStep::FoilOpt { wing, .. }
            | WorkflowStep::FoilPolar { wing, .. } => {
                if let Some(w) = wing {
                    check_ref(w, "wing")?;
                }
            }
            WorkflowStep::PropOpt { prop, .. }
            | WorkflowStep::PropPolar { prop, .. }
            | WorkflowStep::PropMesh { prop, .. } => {
                if let Some(p) = prop {
                    check_ref(p, "prop")?;
                }
            }
            WorkflowStep::SelfPropSolve {
                polar, prop_curve, ..
            } => {
                check_ref(polar, "polar")?;
                if let Some(pc) = prop_curve {
                    check_ref(pc, "prop_curve")?;
                }
            }
            WorkflowStep::SeakeepingStripOpt { stations, .. } => {
                check_ref(stations, "stations")?;
            }
            WorkflowStep::ViewPlot { table, .. } => {
                check_ref(table, "table")?;
            }
            WorkflowStep::CadImport { .. }
            | WorkflowStep::HydroPreset { .. }
            | WorkflowStep::LesTgv { .. }
            | WorkflowStep::InterfoamDambreak { .. }
            | WorkflowStep::InterfoamFoilPolar { .. }
            | WorkflowStep::ViewSnapshot { .. } => {}
        }

        if let Some(id) = step.step_id() {
            if !validate_step_id(id) {
                return Err(format!(
                    "step #{idx} (`{}`): invalid step id `{id}` (must match `[A-Za-z0-9_-]+`)",
                    step.op_name()
                ));
            }
            if defined
                .insert(id, (step.op_name(), step_produced_kinds(step)))
                .is_some()
            {
                return Err(format!("duplicate step id `{id}` at step #{idx}"));
            }
        }
    }
    Ok(())
}

pub fn run_workflow(
    path: &Path,
    cli_backend: BackendArg,
    out_dir_override: Option<&Path>,
    dry_run: bool,
    json_mode: bool,
    live: Option<LiveServeSession>,
) -> Result<(), String> {
    let (spec, toml_dir) = load_workflow_toml(path)?;
    let out_root = if let Some(ov) = out_dir_override {
        ov.to_path_buf()
    } else if let Some(rel) = &spec.out_dir {
        if rel.is_absolute() {
            rel.clone()
        } else {
            toml_dir.join(rel)
        }
    } else {
        toml_dir.clone()
    };

    if dry_run {
        let ops: Vec<Value> = spec
            .steps
            .iter()
            .enumerate()
            .map(|(i, s)| json!({"index": i, "id": s.step_id(), "op": s.op_name()}))
            .collect();
        let summary = json!({
            "workflow": spec.name,
            "valid": true,
            "dry_run": true,
            "n_steps": spec.steps.len(),
            "out_dir": out_root,
            "steps": ops,
        });
        if json_mode {
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "Validated workflow `{}` ({} steps, out_dir={})",
                spec.name,
                spec.steps.len(),
                out_root.display()
            );
        }
        return Ok(());
    }

    let eff_backend = match cli_backend {
        BackendArg::Auto => spec.backend.map(Into::into).unwrap_or(BackendArg::Auto),
        explicit => explicit,
    };

    let t_workflow = Instant::now();
    let mut session = SolverSession::new(eff_backend);
    let mut slots: HashMap<String, ArtifactSlot> = HashMap::new();
    let mut step_records: Vec<Value> = Vec::with_capacity(spec.steps.len());

    let resolve_in = |p: &Path| -> PathBuf {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            toml_dir.join(p)
        }
    };
    let resolve_out = |p: &Path| -> PathBuf {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            out_root.join(p)
        }
    };

    let get_mesh = |src: &str, slots: &HashMap<String, ArtifactSlot>| -> Result<MeshArtifact, String> {
        if let Some(id) = src.strip_prefix('$') {
            slots
                .get(id)
                .and_then(|s| s.mesh.clone())
                .ok_or_else(|| format!("step `${id}` did not produce a MeshArtifact"))
        } else {
            let p = resolve_in(Path::new(src));
            if crate::is_cad_extension(&p) {
                let opts = TessellationOptions::default();
                CadImporter::import_mesh_artifact(&p, &opts)
                    .map_err(|e| e.to_string())
                    .map(|(m, _)| m)
            } else {
                MeshArtifact::read_stl(&p)
            }
        }
    };

    let get_stations =
        |src: &str, slots: &HashMap<String, ArtifactSlot>| -> Result<StationsSpec, String> {
            if let Some(id) = src.strip_prefix('$') {
                slots
                    .get(id)
                    .and_then(|s| s.stations.clone())
                    .ok_or_else(|| format!("step `${id}` did not produce a StationsSpec"))
            } else {
                StationsSpec::load_json(&resolve_in(Path::new(src)))
            }
        };

    let get_brick =
        |src: &str, slots: &HashMap<String, ArtifactSlot>| -> Result<SdfBrickArtifact, String> {
            if let Some(id) = src.strip_prefix('$') {
                slots
                    .get(id)
                    .and_then(|s| s.brick.clone())
                    .ok_or_else(|| format!("step `${id}` did not produce an SdfBrickArtifact"))
            } else {
                SdfBrickArtifact::read_laminate(&resolve_in(Path::new(src)))
            }
        };

    let get_table =
        |src: &str, slots: &HashMap<String, ArtifactSlot>| -> Result<TableArtifact, String> {
            if let Some(id) = src.strip_prefix('$') {
                slots
                    .get(id)
                    .and_then(|s| s.table.clone())
                    .ok_or_else(|| format!("step `${id}` did not produce a TableArtifact"))
            } else {
                TableArtifact::load_json(&resolve_in(Path::new(src)))
            }
        };

    let get_foil =
        |src: &str, slots: &HashMap<String, ArtifactSlot>| -> Result<FoilWingSpec, String> {
            if let Some(id) = src.strip_prefix('$') {
                slots
                    .get(id)
                    .and_then(|s| s.foil.clone())
                    .ok_or_else(|| format!("step `${id}` did not produce a FoilWingSpec"))
            } else {
                FoilWingSpec::load_json(&resolve_in(Path::new(src)))
            }
        };

    let get_prop =
        |src: &str, slots: &HashMap<String, ArtifactSlot>| -> Result<PropSpec, String> {
            if let Some(id) = src.strip_prefix('$') {
                slots
                    .get(id)
                    .and_then(|s| s.prop.clone())
                    .ok_or_else(|| format!("step `${id}` did not produce a PropSpec"))
            } else {
                PropSpec::load_json(&resolve_in(Path::new(src)))
            }
        };

    let get_vbs =
        |src: &str, slots: &HashMap<String, ArtifactSlot>| -> Result<VbsHullSpec, String> {
            if let Some(id) = src.strip_prefix('$') {
                slots
                    .get(id)
                    .and_then(|s| s.vbs.clone())
                    .ok_or_else(|| format!("step `${id}` did not produce a VbsHullSpec"))
            } else {
                VbsHullSpec::load_json(&resolve_in(Path::new(src)))
            }
        };

    let get_field = |src: &str,
                     slots: &HashMap<String, ArtifactSlot>|
     -> Result<VolumeFieldArtifact, String> {
        if let Some(id) = src.strip_prefix('$') {
            slots
                .get(id)
                .and_then(|s| s.volume_field.clone())
                .ok_or_else(|| format!("step `${id}` did not produce a VolumeFieldArtifact"))
        } else {
            VolumeFieldArtifact::read_laminate(&resolve_in(Path::new(src)))
        }
    };

    let get_wave = |src: &str,
                    slots: &HashMap<String, ArtifactSlot>|
     -> Result<WaveFieldArtifact, String> {
        if let Some(id) = src.strip_prefix('$') {
            if let Some(wf) = slots.get(id).and_then(|s| s.wave_field.clone()) {
                return Ok(wf);
            }
            if let Some(vf) = slots.get(id).and_then(|s| s.volume_field.as_ref()) {
                return vf.extract_wave_field(0.0, false);
            }
            Err(format!("step `${id}` did not produce a WaveFieldArtifact"))
        } else {
            WaveFieldArtifact::read_laminate(&resolve_in(Path::new(src)))
        }
    };

    let mut needed_field_ids: HashSet<String> = HashSet::new();
    for s in &spec.steps {
        match s {
            WorkflowStep::RenderSlice { field, .. }
            | WorkflowStep::RenderIsosurface { field, .. } => {
                if let Some(id) = field.strip_prefix('$') {
                    needed_field_ids.insert(id.to_string());
                }
            }
            WorkflowStep::RenderWave { wave, .. } => {
                if let Some(id) = wave.strip_prefix('$') {
                    needed_field_ids.insert(id.to_string());
                }
            }
            WorkflowStep::RenderSdf { wave, .. } | WorkflowStep::ViewSdf { wave, .. } => {
                if let Some(w) = wave
                    && let Some(id) = w.strip_prefix('$')
                {
                    needed_field_ids.insert(id.to_string());
                }
            }
            WorkflowStep::SeakeepingTank { warm_start, .. } => {
                if let Some(ws) = warm_start
                    && let Some(id) = ws.strip_prefix('$')
                {
                    needed_field_ids.insert(id.to_string());
                }
            }
            _ => {}
        }
    }

    let n_steps = spec.steps.len();
    for (idx, step) in spec.steps.iter().enumerate() {
        let t_step = Instant::now();
        let op = step.op_name();
        let step_id = step.step_id().map(str::to_string);
        if let Some(ref ls) = live {
            ls.set_status(
                "running",
                format!("{op} ({}/{n_steps})", idx + 1),
                idx + 1,
                Some(n_steps),
            );
        }
        let mut slot = ArtifactSlot::default();

        let result_json = match (|| -> Result<Value, String> {
            Ok(match step {
            WorkflowStep::CadImport {
                path,
                out,
                tol,
                rel_tol,
                max_edge,
                max_triangles,
                to_metres,
                mirror_y,
                flip_all,
                heal,
                ..
            } => {
                let mut opts = TessellationOptions::default();
                opts.tolerance = *tol;
                opts.relative_tolerance = *rel_tol;
                opts.max_edge = *max_edge;
                opts.max_triangles = *max_triangles;
                opts.to_metres = *to_metres;
                opts.mirror_y = *mirror_y;
                opts.flip_all = *flip_all;
                opts.heal = *heal;

                let src_path = resolve_in(path);
                let (mesh, summary) = CadImporter::import_mesh_artifact(&src_path, &opts)
                    .map_err(|e| e.to_string())?;
                let audit = mesh.audit();
                let stl_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    mesh.write_binary_stl(&dst)?;
                    slot.mesh_path = Some(dst.clone());
                    Some(dst)
                } else {
                    None
                };
                slot.mesh = Some(mesh);
                json!({
                    "input": src_path,
                    "stl": stl_out,
                    "summary": summary,
                    "mesh_audit": audit,
                })
            }

            WorkflowStep::HydroPreset {
                kind,
                length,
                beam,
                draft,
                freeboard,
                n_x,
                n_z,
                out,
                ..
            } => {
                let mesh = match kind.as_str() {
                    "barge" | "box" => MeshArtifact::box_barge(*length, *beam, *draft + *freeboard),
                    "wigley" => MeshArtifact::wigley(*length, *beam, *draft, *freeboard, *n_x, *n_z),
                    other => {
                        return Err(format!("unknown mesh preset `{other}`"));
                    }
                };
                let audit = mesh.audit();
                let saved = if let Some(p) = out {
                    let dst = resolve_out(p);
                    mesh.write_binary_stl(&dst)?;
                    slot.mesh_path = Some(dst.clone());
                    Some(dst)
                } else {
                    None
                };
                let n_tris = mesh.tris.len();
                let name = mesh.name.clone();
                slot.mesh = Some(mesh);
                json!({
                    "name": name,
                    "n_triangles": n_tris,
                    "mesh_audit": audit,
                    "out": saved,
                })
            }

            WorkflowStep::HullSolve {
                preset,
                vbs,
                spec: spec_path,
                length,
                beam,
                draft,
                freeboard,
                u_samples,
                v_samples,
                n_stations,
                bake_direct_sdf,
                h_fine,
                padding,
                out_spec,
                stl,
                stations,
                sdf,
                ..
            } => {
                if vbs.is_some() && (preset.is_some() || spec_path.is_some()) {
                    return Err("specify `vbs`, `preset`, or `spec` — not multiple".to_string());
                }
                let vbs_spec = if let Some(v_src) = vbs {
                    get_vbs(v_src, &slots)?
                } else {
                    match (preset.as_deref(), spec_path.as_deref()) {
                        (Some(p), None) => match p {
                            "wedge" => VbsHullSpec::wedge(*length, 0.5 * *beam, *draft),
                            "wigley" => VbsHullSpec::wigley(*length, *beam, *draft, *freeboard),
                            "warped-planing" | "planing" => {
                                VbsHullSpec::warped_planing(*length, *beam, *draft, *freeboard, 18.0)
                            }
                            other => {
                                return Err(format!("unknown preset `{other}`"));
                            }
                        },
                        (None, Some(path)) => VbsHullSpec::load_json(&resolve_in(path))?,
                        (Some(_), Some(_)) => {
                            return Err("specify `preset` or `spec`, not both".to_string());
                        }
                        (None, None) => VbsHullSpec::wigley(*length, *beam, *draft, *freeboard),
                    }
                };

                if let Some(p) = out_spec {
                    vbs_spec.save_json(&resolve_out(p))?;
                }
                slot.vbs = Some(vbs_spec.clone());

                let solver = session.vbs()?;
                let solved = solver.solve(&vbs_spec)?;
                let mesh = solver.tessellate(&solved, *u_samples, *v_samples)?;
                let audit = mesh.audit();
                let stl_out = if let Some(p) = stl {
                    let dst = resolve_out(p);
                    mesh.write_binary_stl(&dst)?;
                    slot.mesh_path = Some(dst.clone());
                    Some(dst)
                } else {
                    None
                };
                slot.mesh = Some(mesh);

                let st_spec = solver.extract_stations(&solved, *n_stations)?;
                let st_out = if let Some(p) = stations {
                    let dst = resolve_out(p);
                    st_spec.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.stations = Some(st_spec);

                let mut sdf_meta = None;
                let mut sdf_out = None;
                if *bake_direct_sdf || sdf.is_some() {
                    let brick = solver.bake_direct_sdf(&solved, *h_fine, *padding)?;
                    sdf_meta = Some(brick.meta.clone());
                    if let Some(p) = sdf {
                        let dst = resolve_out(p);
                        let jp = brick.write_laminate(&dst)?;
                        slot.brick_json_path = Some(jp.clone());
                        sdf_out = Some(jp);
                    }
                    slot.brick = Some(brick);
                }

                json!({
                    "hull_id": solved.spec.id,
                    "l_ref": solved.l_ref,
                    "mesh_audit": audit,
                    "stl": stl_out,
                    "stations": st_out,
                    "sdf_json": sdf_out,
                    "sdf_meta": sdf_meta,
                })
            }

            WorkflowStep::SdfBake {
                mesh,
                resolution,
                h_fine,
                sym_y,
                band_cells,
                out,
                ..
            } => {
                let mesh_art = get_mesh(mesh, &slots)?;
                let baker = session.sdf()?;
                let cfg = SdfBakeConfig {
                    resolution: *resolution,
                    h_fine: *h_fine,
                    sym_axis: if *sym_y { 1 } else { -1 },
                    sym_value: 0.0,
                    band_cells: *band_cells,
                    ..SdfBakeConfig::default()
                };
                let (brick, summary) = baker.bake_mesh(&mesh_art, &cfg)?;
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    let jp = brick.write_laminate(&dst)?;
                    slot.brick_json_path = Some(jp.clone());
                    Some(jp)
                } else {
                    None
                };
                let meta = brick.meta.clone();
                slot.brick = Some(brick);
                json!({
                    "summary": summary,
                    "meta": meta,
                    "brick_json": json_out,
                })
            }

            WorkflowStep::SdfInspect { brick, probes, .. } => {
                let art = get_brick(brick, &slots)?;
                let sampled: Vec<Value> = probes
                    .iter()
                    .map(|&pt| json!({"point": pt, "phi": art.sample_phi(pt)}))
                    .collect();
                slot.brick = Some(art.clone());
                json!({
                    "meta": art.meta,
                    "probes": sampled,
                })
            }

            WorkflowStep::HydroEval {
                mesh,
                cg_z,
                heel_deg,
                pitch_deg,
                ..
            } => {
                let mesh_art = get_mesh(mesh, &slots)?;
                let solver = session.hydro()?;
                let pose = RigidPose::from_heel_pitch([0.0, 0.0, *cg_z], [0.0, 0.0, 0.0], *heel_deg, *pitch_deg);
                let res = solver.eval(&mesh_art, &pose, true)?;
                serde_json::to_value(&res).map_err(|e| e.to_string())?
            }

            WorkflowStep::HydroEq {
                mesh,
                disp,
                lcg,
                tcg,
                kg,
                heel_deg,
                moment_vol,
                ..
            } => {
                let mesh_art = get_mesh(mesh, &slots)?;
                let solver = session.hydro()?;
                let res = solver.solve_equilibrium_2dof(
                    &mesh_art,
                    &EquilibriumConfig {
                        heel_deg: *heel_deg,
                        lcg: *lcg,
                        tcg: *tcg,
                        kg: *kg,
                        target_vol: *disp,
                        ext_pitch_moment_vol: *moment_vol,
                        cg_z0: None,
                        pitch_deg0: 0.0,
                    },
                )?;
                serde_json::to_value(&res).map_err(|e| e.to_string())?
            }

            WorkflowStep::HydroGz {
                mesh,
                disp,
                lcg,
                tcg,
                kg,
                heel_min,
                heel_max,
                n_heels,
                out,
                csv,
                ..
            } => {
                let mesh_art = get_mesh(mesh, &slots)?;
                let solver = session.hydro()?;
                let (summary, table) = solver.sweep_gz_curve(
                    &mesh_art,
                    &GzSweepConfig {
                        lcg: *lcg,
                        tcg: *tcg,
                        kg: *kg,
                        target_vol: *disp,
                        heel_min_deg: *heel_min,
                        heel_max_deg: *heel_max,
                        n_heels: *n_heels,
                    },
                )?;
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    table.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    table.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.table = Some(table);
                json!({
                    "summary": summary,
                    "table_json": json_out,
                    "csv": csv_out,
                })
            }

            WorkflowStep::HydroOpt {
                mesh,
                cg_z,
                n_bands,
                min_scale,
                max_scale,
                smoothness,
                max_iters,
                check_fd,
                out,
                ..
            } => {
                let mesh_art = get_mesh(mesh, &slots)?;
                let solver = session.hydro()?;
                let (opt_mesh, report) = solver.optimize_mesh_beam_bml(
                    &mesh_art,
                    &HydroOptConfig {
                        cg_z: *cg_z,
                        n_bands: *n_bands,
                        min_beam_scale: *min_scale,
                        max_beam_scale: *max_scale,
                        smoothness_weight: *smoothness,
                        check_fd: *check_fd,
                        lbfgs: LbfgsConfig {
                            max_iters: *max_iters,
                            ..LbfgsConfig::default()
                        },
                    },
                )?;
                let out_path = if let Some(p) = out {
                    let dst = resolve_out(p);
                    opt_mesh.write_binary_stl(&dst)?;
                    slot.mesh_path = Some(dst.clone());
                    Some(dst)
                } else {
                    None
                };
                slot.mesh = Some(opt_mesh);
                json!({
                    "report": report,
                    "optimized_mesh": out_path,
                })
            }

            WorkflowStep::HullwaveSteady {
                brick,
                mesh,
                speed,
                free_2dof,
                mass_kg,
                cells_per_len,
                nz,
                h_depth,
                wetted_area_m2,
                form_factor_1pk,
                waterline_length_m,
                demihull_offset,
                transom_mode,
                yaw180,
                wave_out,
                with_grad,
                ..
            } => {
                let art = get_brick(brick, &slots)?;
                let tank = TankGridSpec::auto_for_brick_with_offset(
                    &art,
                    *cells_per_len,
                    *nz,
                    *h_depth,
                    *demihull_offset,
                );
                let steady_cfg = SteadyWaveConfig {
                    speed: *speed,
                    free_2dof: *free_2dof,
                    mass_kg: *mass_kg,
                    wetted_area_m2: *wetted_area_m2,
                    waterline_length_m: *waterline_length_m,
                    pose: HullPoseSpec {
                        demihull_offset: *demihull_offset,
                        yaw180: *yaw180,
                        ..HullPoseSpec::default()
                    },
                    ..SteadyWaveConfig::default()
                };
                slot.brick = Some(art.clone());
                if *with_grad {
                    if mesh.is_some() {
                        return Err("`hullwave.steady` with `with_grad = true` does not support `mesh` M6 surface WLS (omit `with_grad` for the forward solver)".to_string());
                    }
                    if *transom_mode != TransomMode::Auto {
                        return Err("`hullwave.steady` with `with_grad = true` does not support `transom_mode` (omit `with_grad` for the forward solver)".to_string());
                    }
                    if !form_factor_1pk.is_finite() || (*form_factor_1pk - 1.0).abs() > 1.0e-12 {
                        return Err("`hullwave.steady` with `with_grad = true` does not support `form_factor_1pk` (omit `with_grad` for the forward solver)".to_string());
                    }
                    let solver = session.hullwave()?;
                    let g = solver.eval_steady_vjp(&tank, &art, &steady_cfg)?;
                    let need_wave = wave_out.is_some()
                        || step_id
                            .as_deref()
                            .is_some_and(|sid| needed_field_ids.contains(sid));
                    let wave_json = if need_wave {
                        let (_, field) = solver.eval_steady_with_fields(&tank, &art, &steady_cfg)?;
                        let wf = field.to_wave_field_artifact()?;
                        let wj = if let Some(wp) = wave_out {
                            Some(wf.write_laminate(&resolve_out(wp))?)
                        } else {
                            None
                        };
                        slot.wave_field = Some(wf);
                        slot.steady_wave_field = Some(field);
                        wj
                    } else {
                        None
                    };
                    let coarse_l2: f64 = g.d_coarse.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let pool_l2: f64 = g.d_pool.iter().map(|v| v * v).sum::<f64>().sqrt();
                    json!({
                        "result": g.primal,
                        "d_cg": g.d_cg,
                        "d_mass": g.d_mass,
                        "d_coarse_l2": coarse_l2,
                        "d_pool_l2": pool_l2,
                        "wave_json": wave_json,
                    })
                } else {
                    let mesh_art = match mesh {
                        Some(m) => Some(get_mesh(m, &slots)?),
                        None => None,
                    };
                    let solver = session.hullwave_forward()?;
                    let fwd_cfg = ForwardSteadyConfig {
                        steady: steady_cfg,
                        transom_mode: *transom_mode,
                        form_factor_1pk: *form_factor_1pk,
                        ..ForwardSteadyConfig::default()
                    };
                    let (rep, field) =
                        solver.eval_steady_with_fields(&tank, &art, mesh_art.as_ref(), &fwd_cfg)?;
                    let wf = field.to_wave_field_artifact()?;
                    let wave_json = if let Some(wp) = wave_out {
                        Some(wf.write_laminate(&resolve_out(wp))?)
                    } else {
                        None
                    };
                    slot.wave_field = Some(wf);
                    slot.steady_wave_field = Some(field);
                    let mut v = serde_json::to_value(&rep).map_err(|e| e.to_string())?;
                    if let Some(wj) = wave_json
                        && let Some(obj) = v.as_object_mut()
                    {
                        obj.insert("wave_json".to_string(), json!(wj));
                    }
                    v
                }
            }

            WorkflowStep::HullwavePolar {
                brick,
                mesh,
                speeds,
                free_2dof,
                mass_kg,
                cells_per_len,
                nz,
                h_depth,
                wetted_area_m2,
                form_factor_1pk,
                waterline_length_m,
                demihull_offset,
                transom_mode,
                yaw180,
                out,
                csv,
                ..
            } => {
                let art = get_brick(brick, &slots)?;
                let mesh_art = match mesh {
                    Some(m) => Some(get_mesh(m, &slots)?),
                    None => None,
                };
                let tank = TankGridSpec::auto_for_brick_with_offset(
                    &art,
                    *cells_per_len,
                    *nz,
                    *h_depth,
                    *demihull_offset,
                );
                let solver = session.hullwave_forward()?;
                let (summary, table) = solver.sweep_speed_polar(
                    &tank,
                    &art,
                    mesh_art.as_ref(),
                    &ForwardPolarConfig {
                        speeds: speeds.clone(),
                        base: ForwardSteadyConfig {
                            steady: SteadyWaveConfig {
                                free_2dof: *free_2dof,
                                mass_kg: *mass_kg,
                                wetted_area_m2: *wetted_area_m2,
                                waterline_length_m: *waterline_length_m,
                                pose: HullPoseSpec {
                                    demihull_offset: *demihull_offset,
                                    yaw180: *yaw180,
                                    ..HullPoseSpec::default()
                                },
                                ..SteadyWaveConfig::default()
                            },
                            transom_mode: *transom_mode,
                            form_factor_1pk: *form_factor_1pk,
                            ..ForwardSteadyConfig::default()
                        },
                    },
                )?;
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    table.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    table.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.brick = Some(art);
                slot.table = Some(table);
                json!({
                    "summary": summary,
                    "table_json": json_out,
                    "csv": csv_out,
                })
            }

            WorkflowStep::HullwaveOpt {
                brick,
                speed,
                free_2dof,
                mass_kg,
                cells_per_len,
                nz,
                h_depth,
                wetted_area_m2,
                waterline_length_m,
                max_morph_m,
                reg_weight,
                max_iters,
                check_fd,
                out,
                ..
            } => {
                let art = get_brick(brick, &slots)?;
                let tank = TankGridSpec::auto_for_brick(&art, *cells_per_len, *nz, *h_depth);
                let opt_cfg = HullWaveOptConfig {
                    steady: SteadyWaveConfig {
                        speed: *speed,
                        free_2dof: *free_2dof,
                        mass_kg: *mass_kg,
                        wetted_area_m2: *wetted_area_m2,
                        waterline_length_m: *waterline_length_m,
                        ..SteadyWaveConfig::default()
                    },
                    max_morph_m: *max_morph_m,
                    reg_weight: *reg_weight,
                    check_fd: *check_fd,
                    lbfgs: LbfgsConfig {
                        max_iters: *max_iters,
                        ..LbfgsConfig::default()
                    },
                };
                let solver = session.hullwave()?;
                let (opt_brick, report) = solver.optimize_hull_shape(&tank, &art, &opt_cfg)?;
                let brick_json = if let Some(p) = out {
                    let dst = resolve_out(p);
                    let jp = opt_brick.write_laminate(&dst)?;
                    slot.brick_json_path = Some(jp.clone());
                    Some(jp)
                } else {
                    None
                };
                slot.brick = Some(opt_brick);
                json!({
                    "report": report,
                    "optimized_brick": brick_json,
                })
            }

            WorkflowStep::FoilEval {
                preset,
                wing,
                span,
                chord,
                twist_deg,
                camber,
                depth_m,
                u_inf,
                alpha_deg,
                ns,
                nc,
                image_mode,
                x_ref,
                ..
            } => {
                let flow = FoilFlowConfig {
                    u_inf: *u_inf,
                    alpha_deg: *alpha_deg,
                    image_mode: *image_mode,
                    x_ref: *x_ref,
                    ..FoilFlowConfig::default()
                };
                if wing.is_some() && preset.is_some() {
                    return Err("specify either `wing` or `preset` in `foil.eval`, not both".to_string());
                }
                let solver = session.foil()?;
                if preset.as_deref() == Some("t-foil") {
                    let sys = FoilSystemSpec::t_foil(
                        *span,
                        *chord,
                        0.45 * *span,
                        0.6 * *chord,
                        0.85 * *span,
                        *depth_m,
                    );
                    let m = solver.eval_multifoil(&sys, &flow)?;
                    serde_json::to_value(&m).map_err(|e| e.to_string())?
                } else {
                    let w = if let Some(w_src) = wing {
                        get_foil(w_src, &slots)?
                    } else {
                        match preset.as_deref() {
                            None | Some("rectangular") => FoilWingSpec::rectangular(
                                *span,
                                *chord,
                                twist_deg.to_radians(),
                                *camber,
                                *depth_m,
                                *ns,
                                *nc,
                            ),
                            Some("tapered") => FoilWingSpec::tapered(
                                *span,
                                1.25 * *chord,
                                0.75 * *chord,
                                twist_deg.to_radians(),
                                *camber,
                                0.05 * *span,
                                *depth_m,
                                *ns,
                                *nc,
                            ),
                            Some(other) => {
                                return Err(format!(
                                    "unknown foil preset `{other}` (expected `rectangular`, `tapered`, or `t-foil`)"
                                ));
                            }
                        }
                    };
                    let val = if flow.alpha_deg.abs() > 1e-12 || flow.beta_deg.abs() > 1e-12 {
                        let sys = FoilSystemSpec::from_wing(&w, 0.12)?;
                        let m = solver.eval_multifoil(&sys, &flow)?;
                        serde_json::to_value(&m).map_err(|e| e.to_string())?
                    } else {
                        let m = solver.eval_wing(&w, &flow)?;
                        serde_json::to_value(&m).map_err(|e| e.to_string())?
                    };
                    slot.foil = Some(w);
                    val
                }
            }

            WorkflowStep::FoilOpt {
                wing,
                span,
                chord,
                depth_m,
                u_inf,
                target_lift_n,
                ns,
                nc,
                max_iters,
                check_fd,
                out,
                ..
            } => {
                let base_w = if let Some(w_src) = wing {
                    get_foil(w_src, &slots)?
                } else {
                    FoilWingSpec::rectangular(*span, *chord, 0.05, 0.0, *depth_m, *ns, *nc)
                };
                let flow = FoilFlowConfig {
                    u_inf: *u_inf,
                    ..FoilFlowConfig::default()
                };
                let solver = session.foil()?;
                let (opt_w, report) = solver.optimize_wing_twist(
                    &base_w,
                    &flow,
                    &FoilOptConfig {
                        target_lift_n: *target_lift_n,
                        min_twist_deg: -4.0,
                        max_twist_deg: 10.0,
                        lift_penalty_weight: 2000.0,
                        smoothness_weight: 0.5,
                        check_fd: *check_fd,
                        lbfgs: LbfgsConfig {
                            max_iters: *max_iters,
                            ..LbfgsConfig::default()
                        },
                    },
                )?;
                let saved = if let Some(p) = out {
                    let dst = resolve_out(p);
                    opt_w.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.foil = Some(opt_w);
                json!({
                    "report": report,
                    "optimized_wing": saved,
                })
            }

            WorkflowStep::FoilPolar {
                preset,
                wing,
                u_inf,
                alpha_min,
                alpha_max,
                n_alphas,
                x_ref,
                out,
                csv,
                ..
            } => {
                if wing.is_some() && preset.is_some() {
                    return Err("specify either `wing` or `preset`, not both".to_string());
                }
                let sys = if let Some(w_src) = wing {
                    let w = get_foil(w_src, &slots)?;
                    FoilSystemSpec::from_wing(&w, 0.12)?
                } else {
                    match preset.as_deref().unwrap_or("t-foil") {
                        "rectangular" => {
                            let w = FoilWingSpec::rectangular(1.6, 0.2, 0.03, 0.015, 0.4, 12, 6);
                            FoilSystemSpec::from_wing(&w, 0.12)?
                        }
                        "t-foil" | "t_foil" => {
                            FoilSystemSpec::t_foil(1.4, 0.18, 0.65, 0.11, 1.35, 0.55)
                        }
                        other => {
                            return Err(format!(
                                "unknown foil preset `{other}` (expected `t-foil` or `rectangular`)"
                            ));
                        }
                    }
                };
                let flow = FoilFlowConfig {
                    u_inf: *u_inf,
                    x_ref: *x_ref,
                    ..FoilFlowConfig::default()
                };
                let solver = session.foil()?;
                let table =
                    solver.sweep_multifoil_polar(&sys, &flow, *alpha_min, *alpha_max, *n_alphas)?;
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    table.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    table.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let summary = table.summary.clone();
                slot.table = Some(table);
                json!({
                    "summary": summary,
                    "table_json": json_out,
                    "csv": csv_out,
                })
            }

            WorkflowStep::PropOpt {
                preset,
                prop,
                diam_m,
                z_blades,
                n_rps,
                j_adv,
                kt_target,
                vary_camber,
                max_iters,
                check_fd,
                out,
                ..
            } => {
                if prop.is_some() && preset.is_some() {
                    return Err("specify either `prop` or `preset`, not both".to_string());
                }
                let base_p = if let Some(p_src) = prop {
                    get_prop(p_src, &slots)?
                } else {
                    crate::resolve_prop_spec(preset.as_deref(), None, *diam_m, *z_blades)?
                };
                let solver = session.prop()?;
                let (opt_p, report) = solver.optimize_blade_schedules(
                    &base_p,
                    &PropOptConfig {
                        kt_target: *kt_target,
                        eval: PropEvalConfig {
                            n_rps: *n_rps,
                            j_adv: *j_adv,
                            ..PropEvalConfig::default()
                        },
                        kt_penalty: 300.0,
                        cl_weight: 35.0,
                        smoothness_weight: 0.05,
                        vary_camber: *vary_camber,
                        check_fd: *check_fd,
                        lbfgs: LbfgsConfig {
                            max_iters: *max_iters,
                            ..LbfgsConfig::default()
                        },
                    },
                )?;
                let saved = if let Some(p) = out {
                    let dst = resolve_out(p);
                    opt_p.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.prop = Some(opt_p);
                json!({
                    "report": report,
                    "optimized_prop": saved,
                })
            }

            WorkflowStep::PropPolar {
                preset,
                prop,
                diam_m,
                z_blades,
                n_rps,
                j_min,
                j_max,
                n_points,
                out,
                csv,
                ..
            } => {
                if prop.is_some() && preset.is_some() {
                    return Err("specify either `prop` or `preset`, not both".to_string());
                }
                let p_spec = if let Some(p_src) = prop {
                    get_prop(p_src, &slots)?
                } else {
                    crate::resolve_prop_spec(preset.as_deref(), None, *diam_m, *z_blades)?
                };
                let solver = session.prop()?;
                let (summary, table) = solver.sweep_open_water_curve(
                    &p_spec,
                    &PropPolarConfig {
                        j_min: *j_min,
                        j_max: *j_max,
                        n_points: *n_points,
                        eta_shaft: 0.98,
                        eval: PropEvalConfig {
                            n_rps: *n_rps,
                            ..PropEvalConfig::default()
                        },
                    },
                )?;
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    table.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    table.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.prop = Some(p_spec);
                slot.prop_curve = Some(PropQuadraticCurve::from(summary.curve_fit));
                slot.table = Some(table);
                json!({
                    "summary": summary,
                    "table_json": json_out,
                    "csv": csv_out,
                })
            }

            WorkflowStep::PropMesh {
                preset,
                prop,
                diam_m,
                z_blades,
                nu,
                nv,
                te_min_mm,
                all_blades,
                out,
                ..
            } => {
                if prop.is_some() && preset.is_some() {
                    return Err("specify either `prop` or `preset`, not both".to_string());
                }
                let p_spec = if let Some(p_src) = prop {
                    get_prop(p_src, &slots)?
                } else {
                    crate::resolve_prop_spec(preset.as_deref(), None, *diam_m, *z_blades)?
                };
                let solver = session.prop()?;
                let mesh = solver.build_blade_mesh(&p_spec, *nu, *nv, *te_min_mm, *all_blades)?;
                let audit = mesh.audit();
                let stl_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    mesh.write_binary_stl(&dst)?;
                    slot.mesh_path = Some(dst.clone());
                    Some(dst)
                } else {
                    None
                };
                slot.prop = Some(p_spec);
                slot.mesh = Some(mesh);
                json!({
                    "stl": stl_out,
                    "mesh_audit": audit,
                })
            }

            WorkflowStep::SelfPropSolve {
                polar,
                prop_curve,
                diam_m,
                rho,
                wake_frac,
                thrust_ded,
                eta_r,
                sfc,
                out,
                csv,
                ..
            } => {
                let res_tbl = get_table(polar, &slots)?;
                let speeds = SelfPropulsionSolver::speeds_from_resistance_table(
                    &res_tbl,
                    *wake_frac,
                    *thrust_ded,
                    *eta_r,
                    *sfc,
                )?;
                let curve = if let Some(pc_src) = prop_curve {
                    if let Some(id) = pc_src.strip_prefix('$') {
                        if let Some(c) = slots.get(id).and_then(|s| s.prop_curve) {
                            c
                        } else {
                            let tbl = get_table(pc_src, &slots)?;
                            PropQuadraticCurve::from_prop_table(&tbl)?
                        }
                    } else {
                        let tbl = TableArtifact::load_json(&resolve_in(Path::new(pc_src)))?;
                        PropQuadraticCurve::from_prop_table(&tbl)?
                    }
                } else {
                    PropQuadraticCurve::wageningen_b4_70(*diam_m, *rho)
                };
                let solver = session.self_prop()?;
                let (summary, points, table) = solver.solve_operating_points(&speeds, curve)?;
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    table.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    table.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.table = Some(table);
                json!({
                    "summary": summary,
                    "operating_points": points,
                    "table_json": json_out,
                    "csv": csv_out,
                })
            }

            WorkflowStep::SeakeepingRao {
                preset,
                stations,
                zwl,
                rho,
                kg,
                chine,
                speed_mps,
                headings_deg,
                lambda_over_l_min,
                lambda_over_l_max,
                n_freqs,
                depth_m,
                omega_moor,
                out,
                csv,
                ..
            } => {
                if stations.is_some() && preset.is_some() {
                    return Err("specify either `stations` or `preset`, not both".to_string());
                }
                let vessel = if let Some(st_src) = stations {
                    let st = get_stations(st_src, &slots)?;
                    lam_seakeeping::StripVesselSpec::from_stations_spec(
                        &st,
                        *zwl,
                        rho.unwrap_or(1025.0),
                        *kg,
                        *chine,
                        false,
                    )?
                } else {
                    crate::resolve_strip_vessel(preset.as_deref(), None, *zwl, *rho, *kg, *chine)?
                };
                let solver = session.strip()?;
                let (summary, table) = solver.eval_rao_polar(
                    &vessel,
                    &StripPolarConfig {
                        speed_mps: *speed_mps,
                        headings_deg: headings_deg.clone(),
                        lambda_over_l_min: *lambda_over_l_min,
                        lambda_over_l_max: *lambda_over_l_max,
                        n_freqs: *n_freqs,
                        depth_m: *depth_m,
                        omega_moor: *omega_moor,
                    },
                )?;
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    table.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    table.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.table = Some(table);
                json!({
                    "summary": summary,
                    "table_json": json_out,
                    "csv": csv_out,
                })
            }

            WorkflowStep::SeakeepingIrregular {
                preset,
                stations,
                zwl,
                rho,
                kg,
                chine,
                hs_m,
                tp_s,
                gamma,
                heading_deg,
                spread_s,
                speed_mps,
                depth_m,
                exposure_hours,
                with_grad,
                ..
            } => {
                if stations.is_some() && preset.is_some() {
                    return Err("specify either `stations` or `preset`, not both".to_string());
                }
                let vessel = if let Some(st_src) = stations {
                    let st = get_stations(st_src, &slots)?;
                    lam_seakeeping::StripVesselSpec::from_stations_spec(
                        &st,
                        *zwl,
                        rho.unwrap_or(1025.0),
                        *kg,
                        *chine,
                        false,
                    )?
                } else {
                    crate::resolve_strip_vessel(preset.as_deref(), None, *zwl, *rho, *kg, *chine)?
                };
                let sea = IrregularSeaConfig {
                    hs_m: *hs_m,
                    tp_s: *tp_s,
                    gamma: *gamma,
                    heading_deg: *heading_deg,
                    spread_s: *spread_s,
                    speed_mps: *speed_mps,
                    depth_m: *depth_m,
                    omega_moor: 0.0,
                    n_omega: 32,
                    n_beta: 7,
                    exposure_hours: *exposure_hours,
                };
                let solver = session.strip()?;
                if *with_grad {
                    let mut seed = strip_gen::StripSpectralResp::default();
                    seed.rmsBowAccelG = 1.0;
                    let g = solver.eval_irregular_sea_vjp(&vessel, &sea, seed)?;
                    serde_json::to_value(&g).map_err(|e| e.to_string())?
                } else {
                    let res = solver.eval_irregular_sea(&vessel, &sea)?;
                    serde_json::to_value(&res).map_err(|e| e.to_string())?
                }
            }

            WorkflowStep::SeakeepingStripOpt {
                stations,
                zwl,
                rho,
                hs_m,
                tp_s,
                gamma,
                heading_deg,
                spread_s,
                speed_mps,
                depth_m,
                max_iters,
                check_fd,
                out,
                ..
            } => {
                let base_st = get_stations(stations, &slots)?;
                let solver = session.strip()?;
                let (opt_st, report) = solver.optimize_stations_irregular_sea(
                    &base_st,
                    *zwl,
                    *rho,
                    &StripOptConfig {
                        sea: IrregularSeaConfig {
                            hs_m: *hs_m,
                            tp_s: *tp_s,
                            gamma: *gamma,
                            heading_deg: *heading_deg,
                            spread_s: *spread_s,
                            speed_mps: *speed_mps,
                            depth_m: *depth_m,
                            ..IrregularSeaConfig::default()
                        },
                        accel_weight: 10.0,
                        added_drag_weight: 1.0,
                        pitch_weight: 0.25,
                        min_beam_scale: 0.75,
                        max_beam_scale: 1.25,
                        smoothness_weight: 0.05,
                        check_fd: *check_fd,
                        lbfgs: LbfgsConfig {
                            max_iters: *max_iters,
                            ..LbfgsConfig::default()
                        },
                    },
                )?;
                let saved = if let Some(p) = out {
                    let dst = resolve_out(p);
                    opt_st.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.stations = Some(opt_st);
                json!({
                    "report": report,
                    "optimized_stations": saved,
                })
            }

            WorkflowStep::SeakeepingRollOpt {
                preset,
                vbs,
                length,
                beam,
                draft,
                freeboard,
                zeta_target,
                u_fwd_mps,
                og_m,
                b_bk_m,
                l_bk_m,
                max_iters,
                check_fd,
                out,
                ..
            } => {
                if vbs.is_some() && preset.is_some() {
                    return Err("specify either `vbs` or `preset`, not both".to_string());
                }
                let base_vbs = if let Some(v_src) = vbs {
                    get_vbs(v_src, &slots)?
                } else {
                    match preset.as_deref().unwrap_or("wigley") {
                        "wedge" => VbsHullSpec::wedge(*length, 0.5 * *beam, *draft),
                        "wigley" => VbsHullSpec::wigley(*length, *beam, *draft, *freeboard),
                        "warped-planing" | "planing" => {
                            VbsHullSpec::warped_planing(*length, *beam, *draft, *freeboard, 18.0)
                        }
                        other => {
                            return Err(format!(
                                "unknown hull preset `{other}`"
                            ));
                        }
                    }
                };
                let hull_len = crate::vbs_hull_length(&base_vbs);
                let hull_beam = crate::vbs_hull_beam(&base_vbs);
                let l_bk_max = (0.60 * hull_len).max(0.5);
                let l_bk_min = (0.075 * hull_len).min(0.5 * l_bk_max);
                let b_bk_max = (0.12 * hull_beam).max(0.02);
                let b_bk_min = (0.008 * hull_beam).min(0.5 * b_bk_max);
                let solver = session.roll_opt()?;
                let (opt_vbs, opt_phys, report) = solver.optimize_codesign(
                    &base_vbs,
                    &RollOptConfig {
                        phys: RollPhysConfig {
                            u_fwd_mps: *u_fwd_mps,
                            og_m: *og_m,
                            b_bk_m: *b_bk_m,
                            l_bk_m: *l_bk_m,
                            ..RollPhysConfig::default()
                        },
                        zeta_target: *zeta_target,
                        b_bk_min_m: b_bk_min,
                        b_bk_max_m: b_bk_max,
                        l_bk_min_m: l_bk_min,
                        l_bk_max_m: l_bk_max,
                        max_hull_beam_frac: 0.12,
                        ns_quad: 13,
                        ng_quad: 15,
                        check_fd: *check_fd,
                        lbfgs: LbfgsConfig {
                            max_iters: *max_iters,
                            ..LbfgsConfig::default()
                        },
                    },
                )?;
                let saved = if let Some(p) = out {
                    let dst = resolve_out(p);
                    opt_vbs.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.vbs = Some(opt_vbs);
                json!({
                    "report": report,
                    "optimized_bilge_keel": {
                        "b_bk_m": opt_phys.b_bk_m,
                        "l_bk_m": opt_phys.l_bk_m,
                    },
                    "optimized_vbs": saved,
                })
            }

            WorkflowStep::HullwaveSeakeeping {
                brick,
                mesh,
                speed,
                wave_amp_m,
                wavelength_m,
                heading_deg,
                dof_mask,
                mass_kg,
                cells_per_len,
                nz,
                h_depth,
                steps,
                avg_start_step,
                dt,
                t_fade,
                omega_moor,
                demihull_offset,
                transom_mode,
                roll_damp_lin,
                roll_damp_quad,
                yaw180,
                use_f32,
                with_grad,
                out,
                csv,
                ..
            } => {
                if !wave_amp_m.is_finite() || *wave_amp_m < 0.0 {
                    return Err(format!(
                        "`hullwave.seakeeping`: `wave_amp_m` must be non-negative and finite, got {wave_amp_m}"
                    ));
                }
                if *with_grad {
                    if out.is_some() || csv.is_some() {
                        return Err(
                            "`out`/`csv` timeseries export uses step-by-step rollout and is incompatible with `with_grad = true`"
                                .to_string(),
                        );
                    }
                    if mesh.is_some() {
                        return Err(
                            "`hullwave.seakeeping` with `with_grad = true` does not support `mesh` M6 surface WLS (omit `with_grad` for the forward coupled solver)"
                                .to_string(),
                        );
                    }
                    if *transom_mode != TransomMode::Auto {
                        return Err(
                            "`hullwave.seakeeping` with `with_grad = true` does not support `transom_mode` (omit `with_grad` for the forward coupled solver)"
                                .to_string(),
                        );
                    }
                    if !roll_damp_lin.is_finite()
                        || !roll_damp_quad.is_finite()
                        || *roll_damp_lin != 0.0
                        || *roll_damp_quad != 0.0
                    {
                        return Err(
                            "`hullwave.seakeeping` with `with_grad = true` does not support `roll_damp_lin`/`roll_damp_quad` (omit `with_grad` for the forward coupled solver)"
                                .to_string(),
                        );
                    }
                    if *yaw180 {
                        return Err(
                            "`hullwave.seakeeping` with `with_grad = true` does not support `yaw180` (omit `with_grad` for the forward coupled solver)"
                                .to_string(),
                        );
                    }
                }
                let art = get_brick(brick, &slots)?;
                let tank = TankGridSpec::auto_for_brick_with_offset(
                    &art,
                    *cells_per_len,
                    *nz,
                    *h_depth,
                    *demihull_offset,
                );
                let rigid = TdRigidSpec {
                    mass_kg: mass_kg.unwrap_or(0.0),
                    omega_moor: *omega_moor,
                    dof_mask: *dof_mask,
                    demihull_offset: *demihull_offset,
                    ..TdRigidSpec::default()
                };
                let waves = if *wave_amp_m > 0.0 {
                    vec![TdWaveSpec {
                        amp_m: *wave_amp_m,
                        wavelength_m: *wavelength_m,
                        heading_deg: *heading_deg,
                        phase_rad: 0.0,
                    }]
                } else {
                    Vec::new()
                };
                slot.brick = Some(art.clone());
                if *with_grad {
                    let td_cfg = TdSeakeepingConfig {
                        speed: *speed,
                        t_fade: *t_fade,
                        dt: *dt,
                        steps: *steps,
                        avg_start_step: *avg_start_step,
                        use_f32: *use_f32,
                        ..TdSeakeepingConfig::default()
                    };
                    let solver = session.hullwave_td(*use_f32)?;
                    let g = solver.eval_evolve_grad(
                        &tank,
                        &art,
                        &rigid,
                        &waves,
                        &td_cfg,
                        &TdObjectiveWeights::default(),
                    )?;
                    serde_json::to_value(&g).map_err(|e| e.to_string())?
                } else {
                    let mesh_art = match mesh {
                        Some(m) => Some(get_mesh(m, &slots)?),
                        None => None,
                    };
                    let solver = session.hullwave_coupled()?;
                    let cpl_cfg = CoupledSeakeepingConfig {
                        speed: *speed,
                        t_fade: *t_fade,
                        dt: *dt,
                        steps: *steps,
                        avg_start_step: *avg_start_step,
                        transom_mode: *transom_mode,
                        roll_damp_lin: *roll_damp_lin,
                        roll_damp_quad: *roll_damp_quad,
                        yaw180: *yaw180,
                        ..CoupledSeakeepingConfig::default()
                    };
                    let (rep, table) = solver.rollout(
                        &tank,
                        &art,
                        mesh_art.as_ref(),
                        None,
                        &rigid,
                        &waves,
                        &cpl_cfg,
                    )?;
                    let json_out = if let Some(p) = out {
                        let dst = resolve_out(p);
                        table.save_json(&dst)?;
                        Some(dst)
                    } else {
                        None
                    };
                    let csv_out = if let Some(p) = csv {
                        let dst = resolve_out(p);
                        table.save_csv(&dst)?;
                        Some(dst)
                    } else {
                        None
                    };
                    slot.table = Some(table);
                    if out.is_some() || csv.is_some() {
                        json!({
                            "result": rep,
                            "timeseries_json": json_out,
                            "csv": csv_out,
                        })
                    } else {
                        serde_json::to_value(&rep).map_err(|e| e.to_string())?
                    }
                }
            }

            WorkflowStep::SeakeepingTank {
                id,
                brick,
                length,
                beam,
                draft,
                dx,
                steps,
                u_inf,
                wave_amp_m,
                wavelength_m,
                irregular_sea,
                free_heave_pitch,
                mass_kg,
                iyy_kg_m2,
                use_pcg,
                stretched,
                hybrid,
                tare_static,
                dims,
                dx_core,
                warm_start,
                out,
                csv,
                vtr,
                field_out,
                wave_out,
                iso_stl,
                capture_field,
                frame_every,
                fps,
                layout,
                video_width,
                video_height,
                ssaa,
                wave_amp_scale,
                slice_field,
                apng,
                mp4,
                storyboard,
                frames_dir,
                snapshots_dir,
            } => {
                let (hull_kind, brick_for_render, l_ref) = if let Some(b_src) = brick {
                    let art = get_brick(b_src, &slots)?;
                    let lx =
                        ((art.meta.dims[0].saturating_sub(1)) as f64) * art.meta.spacing[0];
                    slot.brick = Some(art.clone());
                    (WaveTankHullKind::Brick(art.clone()), Some(art), lx.max(1.0))
                } else {
                    (
                        WaveTankHullKind::Analytic {
                            length_m: *length,
                            beam_m: *beam,
                            draft_m: *draft,
                            freeboard_m: 0.85 * *draft,
                            chine: 0.0,
                        },
                        None,
                        *length,
                    )
                };
                let mut cfg = WaveTankConfig::auto_head_sea_channel(
                    l_ref,
                    *dx,
                    *u_inf,
                    WaveTankWaveSpec {
                        amp_m: *wave_amp_m,
                        wavelength_m: *wavelength_m,
                        direction_deg: 0.0,
                        ramp_s: 0.25,
                    },
                );
                cfg.irregular_sea = *irregular_sea;
                let (free_hp, free_hp_auto) = crate::resolve_free_heave_pitch(
                    *free_heave_pitch,
                    *mass_kg,
                    *iyy_kg_m2,
                    l_ref,
                )?;
                cfg.free_heave_pitch = free_hp;
                cfg.free_heave_pitch_auto = free_hp_auto;
                cfg.use_pcg = *use_pcg;
                let vid_cfg = VideoOutputConfig {
                    fps: *fps,
                    apng: apng.as_ref().map(|p| resolve_out(p)),
                    mp4: mp4.as_ref().map(|p| resolve_out(p)),
                    storyboard: storyboard.as_ref().map(|p| resolve_out(p)),
                    frames_dir: frames_dir.as_ref().map(|p| resolve_out(p)),
                    ..VideoOutputConfig::default()
                };
                let want_video = vid_cfg.any_enabled();
                let want_frames = want_video || snapshots_dir.is_some();
                if want_video && brick_for_render.is_none() && *layout == FrameLayout::Split {
                    return Err(
                        "`seakeeping.tank` with `layout = \"split\"` requires `brick` for the 3D raymarch panel (use `layout = \"slice\"` for analytic hulls)"
                            .to_string(),
                    );
                }
                let eff_layout = if brick_for_render.is_none() {
                    FrameLayout::Slice2d
                } else {
                    *layout
                };
                let want_field = *capture_field
                    || vtr.is_some()
                    || field_out.is_some()
                    || wave_out.is_some()
                    || iso_stl.is_some()
                    || id.as_deref().is_some_and(|sid| needed_field_ids.contains(sid));
                let use_stretched = *stretched || warm_start.is_some();
                let (res, tbl, exports, video_summary, snap_summary) = if use_stretched {
                    let brick_art = brick_for_render.as_ref().ok_or_else(|| {
                        "`seakeeping.tank` with `stretched = true` or `warm_start` requires `brick`"
                            .to_string()
                    })?;
                    let sdims = dims.unwrap_or([48, 24, 20]);
                    let tank_grid =
                        StretchedTankGrid::auto_for_brick(brick_art, sdims, *dx_core)?;
                    let ws_opt = if let Some(ws_ref) = warm_start {
                        let ref_id = ws_ref.strip_prefix('$').ok_or_else(|| {
                            format!("`warm_start` must be `$step_id`, got `{ws_ref}`")
                        })?;
                        let hw = slots
                            .get(ref_id)
                            .and_then(|s| s.steady_wave_field.as_ref())
                            .ok_or_else(|| {
                                format!(
                                    "step `${ref_id}` did not produce a HullWave SteadyWaveField"
                                )
                            })?;
                        Some(project_hullwave_to_vof_ic(
                            &hw.x,
                            &hw.y,
                            &hw.sig,
                            hw.h_depth,
                            &hw.eta,
                            &hw.phi_3d,
                            *u_inf,
                            &tank_grid,
                            hw.sinkage_m,
                            hw.trim_rad,
                            hw.yaw180,
                            1.25,
                            0.08,
                        )?)
                    } else {
                        None
                    };
                    let mut scfg = StretchedWaveTankConfig::auto_for_brick(
                        brick_art,
                        sdims,
                        *u_inf,
                        *dx_core,
                    );
                    scfg.use_hybrid = *hybrid;
                    scfg.use_pcg = *use_pcg;
                    scfg.tare_static = *tare_static;
                    scfg.wave = cfg.wave;
                    scfg.irregular_sea = cfg.irregular_sea;
                    scfg.free_heave_pitch = cfg.free_heave_pitch;
                    scfg.free_heave_pitch_auto = cfg.free_heave_pitch_auto;

                    if want_frames {
                        let need_3d = want_video
                            && matches!(eff_layout, FrameLayout::Raymarch3d | FrameLayout::Split);
                        if need_3d {
                            let _ = session.renderer()?;
                        }
                        let _ = session.wave_tank()?;
                        let renderer_ref = if need_3d {
                            session.renderer.as_ref()
                        } else {
                            None
                        };
                        let solver = session.wave_tank_solver.as_ref().unwrap();
                        let wave_ref = irregular_sea
                            .map(|s| 0.5 * s.hs_m)
                            .or_else(|| (*wave_amp_m > 1.0e-6).then_some(*wave_amp_m));
                        let sdf_opts = SdfRenderOptions {
                            width: *video_width,
                            height: *video_height,
                            ssaa: *ssaa,
                            show_water: true,
                            show_lines: true,
                            wave_amp_scale: *wave_amp_scale,
                            wave_max_amp_ref: wave_ref,
                            lock_camera_to_rest_pose: true,
                            ..SdfRenderOptions::default()
                        };
                        let slice_opts = SliceRenderOptions {
                            field: slice_field.clone(),
                            axis: SliceAxis::Y,
                            coord: Some(0.0),
                            width: *video_width,
                            ..SliceRenderOptions::default()
                        };
                        let mut writer = if want_video {
                            Some(VideoSequenceWriter::new(vid_cfg)?)
                        } else {
                            None
                        };
                        let mut recorder = match snapshots_dir {
                            Some(p) => Some(SnapshotRecorder::new(resolve_out(p))?),
                            None => None,
                        };
                        let (r, t, vf, wf) = solver.run_stretched_simulation_with_frames(
                            brick_art,
                            &tank_grid,
                            &scfg,
                            ws_opt.as_ref(),
                            *steps,
                            *frame_every,
                            |snap| {
                                if let Some(rec) = recorder.as_mut() {
                                    rec.record(
                                        snap.step,
                                        snap.t_s,
                                        0.0,
                                        snap.cg,
                                        snap.pitch_rad,
                                        &snap.field,
                                        Some(&snap.wave),
                                    )?;
                                }
                                if let Some(wr) = writer.as_mut() {
                                    let (w, h, rgb) = crate::render_tank_frame(
                                        eff_layout,
                                        renderer_ref,
                                        Some(brick_art),
                                        &sdf_opts,
                                        &slice_opts,
                                        &snap,
                                    )?;
                                    wr.push_frame(w, h, rgb)?;
                                }
                                Ok(())
                            },
                        )?;
                        let vid_sum = match writer {
                            Some(wr) => Some(wr.finish()?),
                            None => None,
                        };
                        let snap_sum = match recorder {
                            Some(rec) => Some(rec.finish()?),
                            None => None,
                        };
                        let ex = if want_field {
                            let vtr_p = vtr.as_ref().map(|p| resolve_out(p));
                            let f_p = field_out.as_ref().map(|p| resolve_out(p));
                            let w_p = wave_out.as_ref().map(|p| resolve_out(p));
                            let iso_p = iso_stl.as_ref().map(|p| resolve_out(p));
                            Some(crate::export_volume_field(
                                &vf,
                                Some(&wf),
                                0.0,
                                vtr_p.as_deref(),
                                f_p.as_deref(),
                                w_p.as_deref(),
                                iso_p.as_deref(),
                            )?)
                        } else {
                            None
                        };
                        slot.volume_field = Some(vf);
                        slot.wave_field = Some(wf);
                        (r, t, ex, vid_sum, snap_sum)
                    } else if want_field {
                        let solver = session.wave_tank()?;
                        let (r, t, vf, wf) = solver.run_stretched_simulation_with_field(
                            brick_art,
                            &tank_grid,
                            &scfg,
                            ws_opt.as_ref(),
                            *steps,
                        )?;
                        let vtr_p = vtr.as_ref().map(|p| resolve_out(p));
                        let f_p = field_out.as_ref().map(|p| resolve_out(p));
                        let w_p = wave_out.as_ref().map(|p| resolve_out(p));
                        let iso_p = iso_stl.as_ref().map(|p| resolve_out(p));
                        let ex = crate::export_volume_field(
                            &vf,
                            Some(&wf),
                            0.0,
                            vtr_p.as_deref(),
                            f_p.as_deref(),
                            w_p.as_deref(),
                            iso_p.as_deref(),
                        )?;
                        slot.volume_field = Some(vf);
                        slot.wave_field = Some(wf);
                        (r, t, Some(ex), None, None)
                    } else {
                        let solver = session.wave_tank()?;
                        let (r, t) = solver.run_stretched_simulation(
                            brick_art,
                            &tank_grid,
                            &scfg,
                            ws_opt.as_ref(),
                            *steps,
                        )?;
                        (r, t, None, None, None)
                    }
                } else if want_frames {
                    // Ensure renderer & wave tank share the same GPU runtime before borrowing
                    let need_3d = want_video
                        && matches!(eff_layout, FrameLayout::Raymarch3d | FrameLayout::Split)
                        && brick_for_render.is_some();
                    if need_3d {
                        let _ = session.renderer()?;
                    }
                    let _ = session.wave_tank()?;
                    let renderer_ref = if need_3d {
                        session.renderer.as_ref()
                    } else {
                        None
                    };
                    let solver = session.wave_tank_solver.as_ref().unwrap();
                    let wave_ref = irregular_sea
                        .map(|s| 0.5 * s.hs_m)
                        .or_else(|| (*wave_amp_m > 1.0e-6).then_some(*wave_amp_m));
                    let sdf_opts = SdfRenderOptions {
                        width: *video_width,
                        height: *video_height,
                        ssaa: *ssaa,
                        show_water: true,
                        show_lines: true,
                        wave_amp_scale: *wave_amp_scale,
                        wave_max_amp_ref: wave_ref,
                        lock_camera_to_rest_pose: true,
                        ..SdfRenderOptions::default()
                    };
                    let slice_opts = SliceRenderOptions {
                        field: slice_field.clone(),
                        axis: SliceAxis::Y,
                        coord: Some(0.0),
                        width: *video_width,
                        ..SliceRenderOptions::default()
                    };
                    let mut writer = if want_video {
                        Some(VideoSequenceWriter::new(vid_cfg)?)
                    } else {
                        None
                    };
                    let mut recorder = match snapshots_dir {
                        Some(p) => Some(SnapshotRecorder::new(resolve_out(p))?),
                        None => None,
                    };
                    let (r, t, vf, wf) = solver.run_simulation_with_frames(
                        &hull_kind,
                        &cfg,
                        *steps,
                        *frame_every,
                        |snap| {
                            if let Some(rec) = recorder.as_mut() {
                                rec.record(
                                    snap.step,
                                    snap.t_s,
                                    0.0,
                                    snap.cg,
                                    snap.pitch_rad,
                                    &snap.field,
                                    Some(&snap.wave),
                                )?;
                            }
                            if let Some(wr) = writer.as_mut() {
                                let (w, h, rgb) = crate::render_tank_frame(
                                    eff_layout,
                                    renderer_ref,
                                    brick_for_render.as_ref(),
                                    &sdf_opts,
                                    &slice_opts,
                                    &snap,
                                )?;
                                wr.push_frame(w, h, rgb)?;
                            }
                            Ok(())
                        },
                    )?;
                    let vid_sum = match writer {
                        Some(wr) => Some(wr.finish()?),
                        None => None,
                    };
                    let snap_sum = match recorder {
                        Some(rec) => Some(rec.finish()?),
                        None => None,
                    };
                    let ex = if want_field {
                        let vtr_p = vtr.as_ref().map(|p| resolve_out(p));
                        let f_p = field_out.as_ref().map(|p| resolve_out(p));
                        let w_p = wave_out.as_ref().map(|p| resolve_out(p));
                        let iso_p = iso_stl.as_ref().map(|p| resolve_out(p));
                        Some(crate::export_volume_field(
                            &vf,
                            Some(&wf),
                            0.0,
                            vtr_p.as_deref(),
                            f_p.as_deref(),
                            w_p.as_deref(),
                            iso_p.as_deref(),
                        )?)
                    } else {
                        None
                    };
                    slot.volume_field = Some(vf);
                    slot.wave_field = Some(wf);
                    (r, t, ex, vid_sum, snap_sum)
                } else if want_field {
                    let solver = session.wave_tank()?;
                    let (r, t, vf, wf) = solver.run_simulation_with_field(&hull_kind, &cfg, *steps)?;
                    let vtr_p = vtr.as_ref().map(|p| resolve_out(p));
                    let f_p = field_out.as_ref().map(|p| resolve_out(p));
                    let w_p = wave_out.as_ref().map(|p| resolve_out(p));
                    let iso_p = iso_stl.as_ref().map(|p| resolve_out(p));
                    let ex = crate::export_volume_field(
                        &vf,
                        Some(&wf),
                        0.0,
                        vtr_p.as_deref(),
                        f_p.as_deref(),
                        w_p.as_deref(),
                        iso_p.as_deref(),
                    )?;
                    slot.volume_field = Some(vf);
                    slot.wave_field = Some(wf);
                    (r, t, Some(ex), None, None)
                } else {
                    let solver = session.wave_tank()?;
                    let (r, t) = solver.run_simulation(&hull_kind, &cfg, *steps)?;
                    (r, t, None, None, None)
                };
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    tbl.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    tbl.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.table = Some(tbl);
                json!({
                    "result": res,
                    "table_json": json_out,
                    "csv": csv_out,
                    "exports": exports,
                    "video": video_summary,
                    "snapshots": snap_summary,
                })
            }

            WorkflowStep::SeakeepingMultifidelity {
                id,
                brick,
                mesh,
                speed,
                steps,
                dims,
                dx_core,
                dt,
                hw_cells_per_len,
                hw_nz,
                transom_mode,
                yaw180,
                free_2dof,
                mass_kg,
                iyy_kg_m2,
                wetted_area_m2,
                compare_cold,
                hybrid,
                use_pcg,
                out,
                csv,
                vtr,
                field_out,
                wave_out,
                iso_stl,
                capture_field,
            } => {
                let art = get_brick(brick, &slots)?;
                let mesh_art = match mesh {
                    Some(m) => Some(get_mesh(m, &slots)?),
                    None => None,
                };
                slot.brick = Some(art.clone());
                let want_field = *capture_field
                    || vtr.is_some()
                    || field_out.is_some()
                    || wave_out.is_some()
                    || iso_stl.is_some()
                    || id.as_deref().is_some_and(|sid| needed_field_ids.contains(sid));
                let _ = session.hullwave_forward()?;
                let _ = session.wave_tank()?;
                let hw_solver = session.hullwave_forward_solver.as_ref().unwrap();
                let vof_solver = session.wave_tank_solver.as_ref().unwrap();
                let (mut summary_val, tbl, fields) = crate::run_multifidelity_pipeline(
                    hw_solver,
                    vof_solver,
                    &art,
                    mesh_art.as_ref(),
                    crate::MultifidelityParams {
                        speed: *speed,
                        steps: *steps,
                        dims: *dims,
                        dx_core: *dx_core,
                        dt: *dt,
                        hw_cells_per_len: *hw_cells_per_len,
                        hw_nz: *hw_nz,
                        transom_mode: *transom_mode,
                        yaw180: *yaw180,
                        free_2dof: *free_2dof,
                        mass_kg: *mass_kg,
                        iyy_kg_m2: *iyy_kg_m2,
                        wetted_area_m2: *wetted_area_m2,
                        compare_cold: *compare_cold,
                        use_hybrid: *hybrid,
                        use_pcg: *use_pcg,
                        capture_field: want_field,
                    },
                )?;
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    tbl.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    tbl.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let exports = if let Some((vf, wf)) = fields {
                    let vtr_p = vtr.as_ref().map(|p| resolve_out(p));
                    let f_p = field_out.as_ref().map(|p| resolve_out(p));
                    let w_p = wave_out.as_ref().map(|p| resolve_out(p));
                    let iso_p = iso_stl.as_ref().map(|p| resolve_out(p));
                    let ex = crate::export_volume_field(
                        &vf,
                        Some(&wf),
                        0.0,
                        vtr_p.as_deref(),
                        f_p.as_deref(),
                        w_p.as_deref(),
                        iso_p.as_deref(),
                    )?;
                    slot.volume_field = Some(vf);
                    slot.wave_field = Some(wf);
                    Some(ex)
                } else {
                    None
                };
                slot.table = Some(tbl);
                if let Some(m) = summary_val.as_object_mut() {
                    m.insert("table_json".into(), json!(json_out));
                    m.insert("csv".into(), json!(csv_out));
                    m.insert("exports".into(), json!(exports));
                }
                summary_val
            }

            WorkflowStep::LesTgv {
                id,
                nx,
                u0,
                reynolds,
                sgs,
                steps,
                out,
                csv,
                vtr,
                field_out,
                capture_field,
            } => {
                let want_field = *capture_field
                    || vtr.is_some()
                    || field_out.is_some()
                    || id.as_deref().is_some_and(|sid| needed_field_ids.contains(sid));
                let cfg = TaylorGreenConfig {
                    nx: *nx,
                    u0: *u0,
                    reynolds: *reynolds,
                    sgs: *sgs,
                    sigma_hrr: 0.98,
                    steps: *steps,
                    diag_every: (*steps / 4).max(1),
                };
                let solver = session.les()?;
                let (summary, tbl, exports) = if want_field {
                    let (s, t, vf) = solver.run_taylor_green_vortex_with_field(&cfg)?;
                    let vtr_p = vtr.as_ref().map(|p| resolve_out(p));
                    let f_p = field_out.as_ref().map(|p| resolve_out(p));
                    let ex = crate::export_volume_field(
                        &vf,
                        None,
                        0.0,
                        vtr_p.as_deref(),
                        f_p.as_deref(),
                        None,
                        None,
                    )?;
                    slot.volume_field = Some(vf);
                    (s, t, Some(ex))
                } else {
                    let (s, t) = solver.run_taylor_green_vortex(&cfg)?;
                    (s, t, None)
                };
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    tbl.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    tbl.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.table = Some(tbl);
                json!({ "summary": summary, "table_json": json_out, "csv": csv_out, "exports": exports })
            }

            WorkflowStep::LesWake {
                id,
                brick,
                preset,
                alpha_deg,
                cells_per_chord,
                dx,
                u_lat,
                reynolds,
                sgs,
                steps,
                out,
                csv,
                vtr,
                field_out,
                capture_field,
            } => {
                if !dx.is_finite() || *dx <= 0.0 {
                    return Err(format!("`les.wake` requires finite positive `dx` (got {dx})"));
                }
                if !u_lat.is_finite() || *u_lat <= 0.0 {
                    return Err(format!(
                        "`les.wake` requires finite positive `u_lat` (got {u_lat})"
                    ));
                }
                if !reynolds.is_finite() || *reynolds <= 0.0 {
                    return Err(format!(
                        "`les.wake` requires finite positive `reynolds` (got {reynolds})"
                    ));
                }
                let (body, mut cfg) = if let Some(b_src) = brick {
                    let art = get_brick(b_src, &slots)?;
                    let c = LesSdfWakeConfig::auto_for_brick(&art, *dx, *reynolds, *steps);
                    slot.brick = Some(art.clone());
                    (LesBodyKind::Brick(art), c)
                } else {
                    let foil = match preset.to_ascii_lowercase().as_str() {
                        "amc-naca0009" | "amc0009" => SdfFoil3DSpec::amc_naca0009(*alpha_deg),
                        "helmbold-ar4" => SdfFoil3DSpec::helmbold_naca0012(4.0, 0.12, *alpha_deg),
                        "helmbold-ar6" => SdfFoil3DSpec::helmbold_naca0012(6.0, 0.12, *alpha_deg),
                        other => return Err(format!("unknown foil preset `{other}`")),
                    };
                    let c = LesSdfWakeConfig::auto_for_foil(&foil, *cells_per_chord, *reynolds, *steps);
                    (
                        LesBodyKind::Craft {
                            brick: None,
                            foils: vec![foil],
                        },
                        c,
                    )
                };
                cfg.u_lat = *u_lat;
                cfg.sgs = *sgs;
                let want_field = *capture_field
                    || vtr.is_some()
                    || field_out.is_some()
                    || id.as_deref().is_some_and(|sid| needed_field_ids.contains(sid));
                let solver = session.les()?;
                let (summary, tbl, exports) = if want_field {
                    let (s, t, vf) = solver.run_sdf_wake_with_field(&body, &cfg)?;
                    let vtr_p = vtr.as_ref().map(|p| resolve_out(p));
                    let f_p = field_out.as_ref().map(|p| resolve_out(p));
                    let ex = crate::export_volume_field(
                        &vf,
                        None,
                        0.0,
                        vtr_p.as_deref(),
                        f_p.as_deref(),
                        None,
                        None,
                    )?;
                    slot.volume_field = Some(vf);
                    (s, t, Some(ex))
                } else {
                    let (s, t) = solver.run_sdf_wake(&body, &cfg)?;
                    (s, t, None)
                };
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    tbl.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    tbl.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.table = Some(tbl);
                json!({ "summary": summary, "table_json": json_out, "csv": csv_out, "exports": exports })
            }

            WorkflowStep::InterfoamDambreak {
                id,
                preset,
                dx,
                dt,
                steps,
                out,
                csv,
                vtr,
                field_out,
                wave_out,
                iso_stl,
                capture_field,
                frame_every,
                fps,
                video_width,
                slice_field,
                slice_axis,
                slice_coord,
                apng,
                mp4,
                storyboard,
                frames_dir,
                snapshots_dir,
            } => {
                let vid_cfg = VideoOutputConfig {
                    fps: *fps,
                    apng: apng.as_ref().map(|p| resolve_out(p)),
                    mp4: mp4.as_ref().map(|p| resolve_out(p)),
                    storyboard: storyboard.as_ref().map(|p| resolve_out(p)),
                    frames_dir: frames_dir.as_ref().map(|p| resolve_out(p)),
                    ..VideoOutputConfig::default()
                };
                let want_video = vid_cfg.any_enabled();
                let want_frames = want_video || snapshots_dir.is_some();
                let want_field = *capture_field
                    || vtr.is_some()
                    || field_out.is_some()
                    || wave_out.is_some()
                    || iso_stl.is_some()
                    || id.as_deref().is_some_and(|sid| needed_field_ids.contains(sid));
                let cfg = DambreakConfig {
                    preset: *preset,
                    dx: *dx,
                    dt: *dt,
                    steps: *steps,
                    diag_every: (*steps / 4).max(1),
                };
                let solver = session.interfoam()?;
                let (summary, tbl, exports, video_summary, snap_summary) = if want_frames {
                    let slice_opts = SliceRenderOptions {
                        field: slice_field.clone(),
                        axis: *slice_axis,
                        coord: *slice_coord,
                        width: *video_width,
                        ..SliceRenderOptions::default()
                    };
                    let dummy_sdf = SdfRenderOptions::default();
                    let mut writer = if want_video {
                        Some(VideoSequenceWriter::new(vid_cfg)?)
                    } else {
                        None
                    };
                    let mut recorder = match snapshots_dir {
                        Some(p) => Some(SnapshotRecorder::new(resolve_out(p))?),
                        None => None,
                    };
                    let (s, t, vf) = solver.run_dambreak_with_frames(&cfg, *frame_every, |snap| {
                        if let Some(rec) = recorder.as_mut() {
                            rec.record(
                                snap.step,
                                snap.t_s,
                                snap.z_ref,
                                [0.0; 3],
                                0.0,
                                &snap.field,
                                snap.wave.as_ref(),
                            )?;
                        }
                        if let Some(wr) = writer.as_mut() {
                            let (w, h, rgb) = render_frame_rgb(
                                FrameLayout::Slice2d,
                                None,
                                None,
                                &dummy_sdf,
                                &slice_opts,
                                Some(&snap.field),
                                snap.wave.as_ref(),
                                [0.0; 3],
                                0.0,
                            )?;
                            wr.push_frame(w, h, rgb)?;
                        }
                        Ok(())
                    })?;
                    let vid_sum = match writer {
                        Some(wr) => Some(wr.finish()?),
                        None => None,
                    };
                    let snap_sum = match recorder {
                        Some(rec) => Some(rec.finish()?),
                        None => None,
                    };
                    let wf_opt = vf.extract_wave_field(0.0, false).ok();
                    let ex = if want_field {
                        let vtr_p = vtr.as_ref().map(|p| resolve_out(p));
                        let f_p = field_out.as_ref().map(|p| resolve_out(p));
                        let w_p = wave_out.as_ref().map(|p| resolve_out(p));
                        let iso_p = iso_stl.as_ref().map(|p| resolve_out(p));
                        Some(crate::export_volume_field(
                            &vf,
                            wf_opt.as_ref(),
                            0.0,
                            vtr_p.as_deref(),
                            f_p.as_deref(),
                            w_p.as_deref(),
                            iso_p.as_deref(),
                        )?)
                    } else {
                        None
                    };
                    slot.wave_field = wf_opt;
                    slot.volume_field = Some(vf);
                    (s, t, ex, vid_sum, snap_sum)
                } else if want_field {
                    let (s, t, vf) = solver.run_dambreak_with_field(&cfg)?;
                    let vtr_p = vtr.as_ref().map(|p| resolve_out(p));
                    let f_p = field_out.as_ref().map(|p| resolve_out(p));
                    let w_p = wave_out.as_ref().map(|p| resolve_out(p));
                    let iso_p = iso_stl.as_ref().map(|p| resolve_out(p));
                    let wf_opt = vf.extract_wave_field(0.0, false).ok();
                    let ex = crate::export_volume_field(
                        &vf,
                        wf_opt.as_ref(),
                        0.0,
                        vtr_p.as_deref(),
                        f_p.as_deref(),
                        w_p.as_deref(),
                        iso_p.as_deref(),
                    )?;
                    slot.wave_field = wf_opt;
                    slot.volume_field = Some(vf);
                    (s, t, Some(ex), None, None)
                } else {
                    let (s, t) = solver.run_dambreak(&cfg)?;
                    (s, t, None, None, None)
                };
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    tbl.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    tbl.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.table = Some(tbl);
                json!({
                    "summary": summary,
                    "table_json": json_out,
                    "csv": csv_out,
                    "exports": exports,
                    "video": video_summary,
                    "snapshots": snap_summary,
                })
            }

            WorkflowStep::InterfoamTank {
                id,
                brick,
                preset,
                alpha_deg,
                dx,
                dt,
                u_inf,
                z_ref,
                stretched,
                turbulence,
                use_pcg,
                vof_scheme,
                cav_sigma,
                steps,
                out,
                csv,
                vtr,
                field_out,
                wave_out,
                iso_stl,
                capture_field,
                frame_every,
                fps,
                layout,
                video_width,
                video_height,
                ssaa,
                wave_amp_scale,
                slice_field,
                slice_axis,
                slice_coord,
                apng,
                mp4,
                storyboard,
                frames_dir,
                snapshots_dir,
            } => {
                if !dx.is_finite() || *dx <= 0.0 {
                    return Err(format!(
                        "`interfoam.tank` requires finite positive `dx` (got {dx})"
                    ));
                }
                if let Some(d) = dt
                    && (!d.is_finite() || *d <= 0.0)
                {
                    return Err(format!(
                        "`interfoam.tank` requires finite positive `dt` (got {d})"
                    ));
                }
                if !u_inf.is_finite() || !z_ref.is_finite() {
                    return Err(
                        "`interfoam.tank` requires finite `u_inf` and `z_ref`".to_string()
                    );
                }
                let (body, brick_for_render, mut cfg) = if let Some(b_src) = brick {
                    let art = get_brick(b_src, &slots)?;
                    let c = SdfTowingTankConfig::auto_for_brick(&art, *dx, *u_inf, *stretched, *steps);
                    slot.brick = Some(art.clone());
                    (InterfoamBodyKind::Brick(art.clone()), Some(art), c)
                } else {
                    let (foils, dims, grid_origin, pose) = match preset.to_ascii_lowercase().as_str() {
                        "h105-tstrut" | "h105" => {
                            let nx = ((2.4 / *dx).ceil() as usize).clamp(24, 128);
                            let ny = ((1.2 / *dx).ceil() as usize).clamp(12, 64);
                            let nz = ((1.4 / *dx).ceil() as usize).clamp(16, 64);
                            let n_below = ((0.65 * (nz as f64)).round() as usize)
                                .clamp(3, nz.saturating_sub(2).max(3));
                            let z0 = *z_ref - (n_below as f64) * *dx;
                            (
                                SdfFoil3DSpec::h105_with_tstrut(*alpha_deg),
                                [nx, ny, nz],
                                [-0.2, -0.5 * (ny as f64) * *dx, z0],
                                SdfPoseSpec::default(),
                            )
                        }
                        "amc-naca0009" | "amc0009" => {
                            let nx = ((0.96 / *dx).ceil() as usize).clamp(24, 128);
                            let ny = ((0.60 / *dx).ceil() as usize).clamp(12, 64);
                            let nz = ((0.60 / *dx).ceil() as usize).clamp(16, 64);
                            let x0 = -0.35 * (nx as f64) * *dx;
                            let y0 = -*dx;
                            let closed_submerged =
                                matches!(vof_scheme, InterfoamVofScheme::SinglePhaseFrozen)
                                    || cav_sigma.is_some();
                            let n_below = if closed_submerged {
                                nz / 2
                            } else {
                                ((0.65 * (nz as f64)).round() as usize)
                                    .clamp(3, nz.saturating_sub(2).max(3))
                            };
                            let z0 = *z_ref - (n_below as f64) * *dx;
                            let mut pose = SdfPoseSpec::default();
                            if !closed_submerged && *z_ref < 0.12 {
                                let submerge = (0.24_f64).min(0.45 * (n_below as f64) * *dx);
                                pose.cg[2] = *z_ref - submerge;
                            }
                            (
                                vec![SdfFoil3DSpec::amc_naca0009(*alpha_deg)],
                                [nx, ny, nz],
                                [x0, y0, z0],
                                pose,
                            )
                        }
                        other => return Err(format!("unknown craft preset `{other}`")),
                    };
                    let c = SdfTowingTankConfig {
                        dims,
                        grid_origin,
                        dx: *dx,
                        dt: dt.unwrap_or_else(|| (0.25 * *dx / u_inf.abs().max(1.0)).min(0.01)),
                        z_ref: *z_ref,
                        u_inf: *u_inf,
                        pose,
                        stretched: *stretched,
                        turbulence: *turbulence,
                        pressure_solver: if *use_pcg {
                            InterfoamPressureSolver::MgPcg8
                        } else {
                            InterfoamPressureSolver::Mg5
                        },
                        vof_scheme: *vof_scheme,
                        cavitation: cav_sigma.map(|s| CavitationConfig {
                            sigma: s,
                            c_v: 1.0,
                            c_c: 1.0,
                            n0: 1.0e11,
                            alpha_nuc: 5.0e-4,
                        }),
                        steps: *steps,
                        diag_every: (*steps / 4).max(1),
                    };
                    (
                        InterfoamBodyKind::Craft {
                            brick: None,
                            foils,
                        },
                        None,
                        c,
                    )
                };
                if let Some(d) = dt {
                    cfg.dt = *d;
                }
                cfg.z_ref = *z_ref;
                cfg.turbulence = *turbulence;
                cfg.vof_scheme = *vof_scheme;
                cfg.pressure_solver = if *use_pcg {
                    InterfoamPressureSolver::MgPcg8
                } else {
                    InterfoamPressureSolver::Mg5
                };
                cfg.cavitation = cav_sigma.map(|s| CavitationConfig {
                    sigma: s,
                    c_v: 1.0,
                    c_c: 1.0,
                    n0: 1.0e11,
                    alpha_nuc: 5.0e-4,
                });
                let vid_cfg = VideoOutputConfig {
                    fps: *fps,
                    apng: apng.as_ref().map(|p| resolve_out(p)),
                    mp4: mp4.as_ref().map(|p| resolve_out(p)),
                    storyboard: storyboard.as_ref().map(|p| resolve_out(p)),
                    frames_dir: frames_dir.as_ref().map(|p| resolve_out(p)),
                    ..VideoOutputConfig::default()
                };
                let want_video = vid_cfg.any_enabled();
                let want_frames = want_video || snapshots_dir.is_some();
                let eff_layout = layout.unwrap_or_else(|| {
                    if brick_for_render.is_some() {
                        FrameLayout::Raymarch3d
                    } else {
                        FrameLayout::Slice2d
                    }
                });
                if want_video
                    && brick_for_render.is_none()
                    && matches!(eff_layout, FrameLayout::Raymarch3d | FrameLayout::Split)
                {
                    return Err(format!(
                        "`interfoam.tank` with `layout = \"{eff_layout}\"` requires `brick` for 3D raymarching (use `layout = \"slice\"` for analytic presets)"
                    ));
                }
                let want_field = *capture_field
                    || vtr.is_some()
                    || field_out.is_some()
                    || wave_out.is_some()
                    || iso_stl.is_some()
                    || id.as_deref().is_some_and(|sid| needed_field_ids.contains(sid));
                let (summary, tbl, exports, video_summary, snap_summary) = if want_frames {
                    let need_3d = want_video
                        && matches!(eff_layout, FrameLayout::Raymarch3d | FrameLayout::Split)
                        && brick_for_render.is_some();
                    if need_3d {
                        let _ = session.renderer()?;
                    }
                    let _ = session.interfoam()?;
                    let renderer_ref = if need_3d {
                        session.renderer.as_ref()
                    } else {
                        None
                    };
                    let solver = session.interfoam_solver.as_ref().unwrap();
                    let closed_submerged =
                        matches!(vof_scheme, InterfoamVofScheme::SinglePhaseFrozen) || cav_sigma.is_some();
                    let sdf_opts = SdfRenderOptions {
                        width: *video_width,
                        height: *video_height,
                        ssaa: *ssaa,
                        show_water: !closed_submerged,
                        show_lines: true,
                        wave_amp_scale: *wave_amp_scale,
                        lock_camera_to_rest_pose: true,
                        ..SdfRenderOptions::default()
                    };
                    let slice_opts = SliceRenderOptions {
                        field: slice_field.clone(),
                        axis: *slice_axis,
                        coord: *slice_coord,
                        width: *video_width,
                        ..SliceRenderOptions::default()
                    };
                    let mut writer = if want_video {
                        Some(VideoSequenceWriter::new(vid_cfg)?)
                    } else {
                        None
                    };
                    let mut recorder = match snapshots_dir {
                        Some(p) => Some(SnapshotRecorder::new(resolve_out(p))?),
                        None => None,
                    };
                    let (s, t, vf) =
                        solver.run_sdf_towing_tank_with_frames(&body, &cfg, *frame_every, |snap| {
                            if let Some(rec) = recorder.as_mut() {
                                rec.record(
                                    snap.step,
                                    snap.t_s,
                                    snap.z_ref,
                                    cfg.pose.cg,
                                    0.0,
                                    &snap.field,
                                    snap.wave.as_ref(),
                                )?;
                            }
                            if let Some(wr) = writer.as_mut() {
                                let (w, h, rgb) = render_frame_rgb(
                                    eff_layout,
                                    renderer_ref,
                                    brick_for_render.as_ref(),
                                    &sdf_opts,
                                    &slice_opts,
                                    Some(&snap.field),
                                    snap.wave.as_ref(),
                                    cfg.pose.cg,
                                    0.0,
                                )?;
                                wr.push_frame(w, h, rgb)?;
                            }
                            Ok(())
                        })?;
                    let vid_sum = match writer {
                        Some(wr) => Some(wr.finish()?),
                        None => None,
                    };
                    let snap_sum = match recorder {
                        Some(rec) => Some(rec.finish()?),
                        None => None,
                    };
                    let wf_opt = if closed_submerged {
                        None
                    } else {
                        vf.extract_wave_field(cfg.z_ref, false).ok()
                    };
                    let ex = if want_field {
                        let vtr_p = vtr.as_ref().map(|p| resolve_out(p));
                        let f_p = field_out.as_ref().map(|p| resolve_out(p));
                        let w_p = wave_out.as_ref().map(|p| resolve_out(p));
                        let iso_p = iso_stl.as_ref().map(|p| resolve_out(p));
                        Some(crate::export_volume_field(
                            &vf,
                            wf_opt.as_ref(),
                            cfg.z_ref,
                            vtr_p.as_deref(),
                            f_p.as_deref(),
                            w_p.as_deref(),
                            iso_p.as_deref(),
                        )?)
                    } else {
                        None
                    };
                    slot.wave_field = wf_opt;
                    slot.volume_field = Some(vf);
                    (s, t, ex, vid_sum, snap_sum)
                } else if want_field {
                    let solver = session.interfoam()?;
                    let (s, t, vf) = solver.run_sdf_towing_tank_with_field(&body, &cfg)?;
                    let vtr_p = vtr.as_ref().map(|p| resolve_out(p));
                    let f_p = field_out.as_ref().map(|p| resolve_out(p));
                    let w_p = wave_out.as_ref().map(|p| resolve_out(p));
                    let iso_p = iso_stl.as_ref().map(|p| resolve_out(p));
                    let closed_submerged =
                        matches!(vof_scheme, InterfoamVofScheme::SinglePhaseFrozen) || cav_sigma.is_some();
                    let wf_opt = if closed_submerged {
                        None
                    } else {
                        vf.extract_wave_field(cfg.z_ref, false).ok()
                    };
                    let ex = crate::export_volume_field(
                        &vf,
                        wf_opt.as_ref(),
                        cfg.z_ref,
                        vtr_p.as_deref(),
                        f_p.as_deref(),
                        w_p.as_deref(),
                        iso_p.as_deref(),
                    )?;
                    slot.wave_field = wf_opt;
                    slot.volume_field = Some(vf);
                    (s, t, Some(ex), None, None)
                } else {
                    let solver = session.interfoam()?;
                    let (s, t) = solver.run_sdf_towing_tank(&body, &cfg)?;
                    (s, t, None, None, None)
                };
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    tbl.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    tbl.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.table = Some(tbl);
                json!({
                    "summary": summary,
                    "table_json": json_out,
                    "csv": csv_out,
                    "exports": exports,
                    "video": video_summary,
                    "snapshots": snap_summary,
                })
            }

            WorkflowStep::InterfoamFoilPolar {
                preset,
                reynolds,
                alphas_deg,
                cells_per_chord,
                transits,
                steps_override,
                stretched,
                turbulence,
                three_z_offsets,
                out,
                csv,
                ..
            } => {
                let solver = session.interfoam()?;
                let (summary, tbl) = solver.run_hydrofoil_polar(&HydrofoilPolarConfig {
                    preset: preset.clone(),
                    custom_foil: None,
                    reynolds: *reynolds,
                    alphas_deg: alphas_deg.clone(),
                    stretched: *stretched,
                    turbulence: *turbulence,
                    cells_per_chord: *cells_per_chord,
                    transits: *transits,
                    steps_override: *steps_override,
                    three_z_offsets: *three_z_offsets,
                })?;
                let json_out = if let Some(p) = out {
                    let dst = resolve_out(p);
                    tbl.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let csv_out = if let Some(p) = csv {
                    let dst = resolve_out(p);
                    tbl.save_csv(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.table = Some(tbl);
                json!({ "summary": summary, "table_json": json_out, "csv": csv_out })
            }

            WorkflowStep::RenderSdf {
                brick,
                wave,
                out,
                mode,
                width,
                height,
                azimuth_deg,
                elevation_deg,
                distance_scale,
                ssaa,
                show_water,
                show_lines,
                wave_amp_scale,
                ..
            } => {
                let b = get_brick(brick, &slots)?;
                let wf = match wave {
                    Some(w) => Some(get_wave(w, &slots)?),
                    None => None,
                };
                let dst = resolve_out(out);
                let renderer = session.renderer()?;
                let opts = SdfRenderOptions {
                    width: *width,
                    height: *height,
                    mode: *mode,
                    azimuth_deg: *azimuth_deg,
                    elevation_deg: *elevation_deg,
                    distance_scale: *distance_scale,
                    show_water: *show_water,
                    show_lines: *show_lines,
                    show_floor: !*show_water,
                    wave_amp_scale: *wave_amp_scale,
                    ssaa: *ssaa,
                    ..SdfRenderOptions::default()
                };
                let summary = renderer.render_to_png(&b, wf.as_ref(), None, &opts, &dst)?;
                json!(summary)
            }

            WorkflowStep::RenderSlice {
                field,
                scalar,
                axis,
                coord,
                width,
                height,
                cmap,
                vmin,
                vmax,
                show_free_surface,
                show_solid,
                colorbar,
                out,
                ..
            } => {
                let vf = get_field(field, &slots)?;
                let dst = resolve_out(out);
                let opts = SliceRenderOptions {
                    field: scalar.clone(),
                    axis: *axis,
                    coord: *coord,
                    width: *width,
                    height: *height,
                    cmap: *cmap,
                    vmin: *vmin,
                    vmax: *vmax,
                    show_free_surface: *show_free_surface,
                    show_solid: *show_solid,
                    colorbar: *colorbar,
                };
                let summary = render_volume_slice_png(&vf, &opts, &dst)?;
                json!(summary)
            }

            WorkflowStep::RenderWave {
                wave,
                width,
                height,
                cmap,
                vmax,
                colorbar,
                mirror_y,
                out,
                ..
            } => {
                let wf = get_wave(wave, &slots)?;
                let dst = resolve_out(out);
                let opts = WaveRenderOptions {
                    width: *width,
                    height: *height,
                    cmap: *cmap,
                    vmax: *vmax,
                    colorbar: *colorbar,
                    mirror_y: *mirror_y,
                };
                let summary = render_wave_field_png(&wf, &opts, &dst)?;
                json!(summary)
            }

            WorkflowStep::RenderIsosurface {
                field,
                scalar,
                iso,
                name,
                stl,
                ..
            } => {
                let vf = get_field(field, &slots)?;
                let mesh = vf.extract_isosurface_mesh(scalar, *iso, name.clone())?;
                let stl_out = if let Some(p) = stl {
                    let dst = resolve_out(p);
                    mesh.write_binary_stl(&dst)?;
                    slot.mesh_path = Some(dst.clone());
                    Some(dst)
                } else {
                    None
                };
                let audit = mesh.audit();
                let n_tris = mesh.tris.len();
                slot.mesh = Some(mesh);
                json!({
                    "field": scalar,
                    "iso": iso,
                    "triangles": n_tris,
                    "audit": audit,
                    "stl": stl_out,
                })
            }

            WorkflowStep::RenderSequence {
                snapshots_dir,
                brick,
                layout,
                mode,
                slice_field,
                axis,
                coord,
                cmap,
                vmin,
                vmax,
                width,
                height,
                azimuth_deg,
                elevation_deg,
                distance_scale,
                ssaa,
                show_water,
                show_lines,
                wave_amp_scale,
                z_ref,
                fps,
                apng,
                mp4,
                storyboard,
                frames_dir,
                ..
            } => {
                let resolved_dir = {
                    let out_cand = resolve_out(snapshots_dir);
                    if out_cand.is_dir() {
                        out_cand
                    } else {
                        resolve_in(snapshots_dir)
                    }
                };
                let brick_art = match brick {
                    Some(b) => Some(get_brick(b, &slots)?),
                    None => None,
                };
                let eff_layout = layout.unwrap_or_else(|| {
                    if brick_art.is_some() {
                        FrameLayout::Raymarch3d
                    } else {
                        FrameLayout::Slice2d
                    }
                });
                let need_3d = matches!(eff_layout, FrameLayout::Raymarch3d | FrameLayout::Split);
                if need_3d && brick_art.is_none() {
                    return Err(format!(
                        "`render.sequence` with `layout = \"{eff_layout}\"` requires `brick` (or use `layout = \"slice\"`)"
                    ));
                }
                let renderer_ref = if need_3d {
                    Some(session.renderer()?)
                } else {
                    None
                };
                let sdf_opts = SdfRenderOptions {
                    width: *width,
                    height: *height,
                    mode: *mode,
                    azimuth_deg: *azimuth_deg,
                    elevation_deg: *elevation_deg,
                    distance_scale: *distance_scale,
                    show_water: *show_water,
                    show_lines: *show_lines,
                    show_floor: !*show_water,
                    wave_amp_scale: *wave_amp_scale,
                    ssaa: *ssaa,
                    lock_camera_to_rest_pose: true,
                    ..SdfRenderOptions::default()
                };
                let slice_opts = SliceRenderOptions {
                    field: slice_field.clone(),
                    axis: *axis,
                    coord: *coord,
                    width: *width,
                    cmap: *cmap,
                    vmin: *vmin,
                    vmax: *vmax,
                    ..SliceRenderOptions::default()
                };
                let vid_cfg = VideoOutputConfig {
                    fps: *fps,
                    apng: apng.as_ref().map(|p| resolve_out(p)),
                    mp4: mp4.as_ref().map(|p| resolve_out(p)),
                    storyboard: storyboard.as_ref().map(|p| resolve_out(p)),
                    frames_dir: frames_dir.as_ref().map(|p| resolve_out(p)),
                    ..VideoOutputConfig::default()
                };
                let summary = render_snapshot_sequence(
                    &resolved_dir,
                    brick_art.as_ref(),
                    renderer_ref,
                    eff_layout,
                    &sdf_opts,
                    &slice_opts,
                    vid_cfg,
                    *z_ref,
                )?;
                json!(summary)
            }

            WorkflowStep::ViewMesh {
                mesh,
                window_id,
                title,
                focus,
                if_connected,
                ..
            } => {
                let client = StageClient::resolve(spec.studio_code.as_deref())?;
                if !client.is_reachable() && *if_connected {
                    json!({ "skipped": true, "reason": "Lam Studio offline" })
                } else {
                    let stl_file = if let Some(id) = mesh.strip_prefix('$') {
                        if let Some(existing) = slots.get(id).and_then(|s| s.mesh_path.clone()) {
                            existing
                        } else {
                            let m = get_mesh(mesh, &slots)?;
                            let tmp = out_root.join(format!("_stage_{id}.stl"));
                            m.write_binary_stl(&tmp)?;
                            tmp
                        }
                    } else {
                        let p = resolve_in(Path::new(mesh));
                        if crate::is_cad_extension(&p) {
                            let m = get_mesh(mesh, &slots)?;
                            let tmp = out_root.join(format!("_stage_view_{idx}.stl"));
                            m.write_binary_stl(&tmp)?;
                            tmp
                        } else {
                            p
                        }
                    };
                    let abs = fs::canonicalize(&stl_file)
                        .map_err(|e| format!("resolve {}: {e}", stl_file.display()))?;
                    let mut args = json!({ "path": abs, "focus": focus });
                    if let Some(w) = window_id {
                        args["id"] = json!(w);
                    }
                    if let Some(t) = title {
                        args["title"] = json!(t);
                    }
                    let (res, _) = client.call_tool("open_view_mesh", args)?;
                    res
                }
            }

            WorkflowStep::ViewSdf {
                brick,
                wave,
                mode,
                show_water,
                show_lines,
                azimuth_deg,
                elevation_deg,
                wave_amp_scale,
                window_id,
                title,
                focus,
                if_connected,
                ..
            } => {
                let client = StageClient::resolve(spec.studio_code.as_deref())?;
                if !client.is_reachable() && *if_connected {
                    json!({ "skipped": true, "reason": "Lam Studio offline" })
                } else {
                    let (json_file, brick_meta) = if let Some(id) = brick.strip_prefix('$') {
                        let b = get_brick(brick, &slots)?;
                        let p = if let Some(existing) =
                            slots.get(id).and_then(|s| s.brick_json_path.clone())
                        {
                            existing
                        } else {
                            let tmp_base = out_root.join(format!("_stage_{id}.sdf"));
                            b.write_laminate(&tmp_base)?
                        };
                        (p, b.meta)
                    } else {
                        let in_path = resolve_in(Path::new(brick));
                        let b = SdfBrickArtifact::read_laminate(&in_path)?;
                        let base = SdfBrickArtifact::resolve_base_path(&in_path);
                        (PathBuf::from(format!("{}.json", base.to_string_lossy())), b.meta)
                    };
                    let wf = match wave {
                        Some(w) => Some(get_wave(w, &slots)?),
                        None => None,
                    };
                    let opts = SdfViewOptions {
                        mode: mode.as_i32(),
                        show_water: *show_water,
                        show_lines: *show_lines,
                        azimuth_deg: *azimuth_deg,
                        elevation_deg: *elevation_deg,
                        wave_amp_scale: *wave_amp_scale,
                        ..SdfViewOptions::default()
                    };
                    let abs = fs::canonicalize(&json_file)
                        .map_err(|e| format!("resolve {}: {e}", json_file.display()))?;
                    client.open_sdf_brick_view(
                        &abs,
                        &brick_meta,
                        wf.as_ref(),
                        &opts,
                        window_id.as_deref(),
                        title.as_deref(),
                        *focus,
                    )?
                }
            }

            WorkflowStep::ViewPlot {
                table,
                x,
                y,
                window_id,
                title,
                if_connected,
                ..
            } => {
                let client = StageClient::resolve(spec.studio_code.as_deref())?;
                if !client.is_reachable() && *if_connected {
                    json!({ "skipped": true, "reason": "Lam Studio offline" })
                } else {
                    let tbl = get_table(table, &slots)?;
                    let (x_name, x_vals) = tbl
                        .column_values(x)
                        .ok_or_else(|| format!("column `{x}` not in {:?}", tbl.columns))?;
                    let (y_name, y_vals) = tbl
                        .column_values(y)
                        .ok_or_else(|| format!("column `{y}` not in {:?}", tbl.columns))?;
                    let mut args = json!({
                        "title": title.clone().unwrap_or_else(|| tbl.title.clone()),
                        "x_label": x_name,
                        "y_label": y_name,
                        "series": [{ "name": y_name, "x": x_vals, "y": y_vals }],
                    });
                    if let Some(w) = window_id {
                        args["id"] = json!(w);
                    }
                    let (res, _) = client.call_tool("open_view_plot", args)?;
                    res
                }
            }

            WorkflowStep::ViewSnapshot {
                out,
                window_id,
                width,
                height,
                ssaa,
                if_connected,
                ..
            } => {
                let client = StageClient::resolve(spec.studio_code.as_deref())?;
                if !client.is_reachable() && *if_connected {
                    json!({ "skipped": true, "reason": "Lam Studio offline" })
                } else {
                    let mut args = json!({ "ssaa": ssaa });
                    if let Some(w) = window_id {
                        args["id"] = json!(w);
                    }
                    if let Some(w) = width {
                        args["width"] = json!(w);
                    }
                    if let Some(h) = height {
                        args["height"] = json!(h);
                    }
                    let (res, png_bytes) = client.call_tool("snapshot", args)?;
                    let bytes = png_bytes.ok_or_else(|| "snapshot returned no PNG data".to_string())?;
                    let dst = resolve_out(out);
                    if let Some(p) = dst.parent()
                        && !p.as_os_str().is_empty()
                    {
                        fs::create_dir_all(p).map_err(|e| e.to_string())?;
                    }
                    fs::write(&dst, &bytes).map_err(|e| e.to_string())?;
                    json!({ "out_path": dst, "bytes": bytes.len(), "stage_meta": res })
                }
            }
        })
        })()
        .map_err(|e| format!("step #{idx} (`{op}`): {e}")) {
            Ok(v) => v,
            Err(e) => {
                if let Some(ls) = live {
                    ls.finish_err(&e);
                }
                return Err(e);
            }
        };

        let elapsed_ms = t_step.elapsed().as_secs_f64() * 1000.0;
        if let Some(ref ls) = live {
            let label = step_id
                .clone()
                .unwrap_or_else(|| format!("step_{idx:02}_{op}"));
            if let Some(ref b) = slot.brick {
                ls.set_brick(label.clone(), b.clone(), None);
            }
            if let Some(ref vf) = slot.volume_field {
                ls.set_field(format!("{label}.field"), vf.clone());
            }
            if let Some(ref wf) = slot.wave_field {
                ls.set_wave(format!("{label}.wave"), wf.clone());
            }
            if let Some(ref t) = slot.table {
                ls.set_table(format!("{label}.table"), t.clone());
            }
        }
        if let Some(id) = &step_id {
            slots.insert(id.clone(), slot);
        }
        if !json_mode {
            let tag = step_id
                .as_deref()
                .map(|s| format!(" (${s})"))
                .unwrap_or_default();
            println!("  [{idx}] {op}{tag} — {elapsed_ms:.1} ms");
        }
        step_records.push(json!({
            "index": idx,
            "id": step_id,
            "op": op,
            "elapsed_ms": elapsed_ms,
            "result": result_json,
        }));
    }

    let total_ms = t_workflow.elapsed().as_secs_f64() * 1000.0;
    if json_mode {
        let out = json!({
            "workflow": spec.name,
            "total_ms": total_ms,
            "steps": step_records,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Completed workflow `{}` ({} steps) in {total_ms:.1} ms",
            spec.name,
            step_records.len()
        );
    }
    if let Some(ls) = live {
        ls.finish(format!("Workflow `{}` complete", spec.name));
    }
    Ok(())
}
