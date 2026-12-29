//! Declarative single-process TOML workflow runner (`lamx run <workflow.toml>`).
//!
//! Keeps `Runtime`, compiled Metal PSOs, and typed in-memory artifacts (`$step_id`) resident
//! across multi-stage design, SDF baking, hydrostatics, `@grad` optimization, and `Lam Studio`
//! visualization pipelines with zero subprocess or disk-serialization overhead between steps.

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact, StationsSpec, TableArtifact, VbsHullSpec};
use lam_cad::{CadImporter, TessellationOptions};
use lam_hydro::{EquilibriumConfig, GzSweepConfig, HydroOptConfig, HydrostaticsSolver, VbsHullSolver};
use lam_opt::LbfgsConfig;
use lam_rt::Runtime;
use lam_sdf::{MeshSdfBaker, SdfBakeConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::BackendArg;
use crate::stage_client::StageClient;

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
stations = "$hull"
zwl = 0.0
check_fd = true

[[step]]
op = "hydro.gz"
id = "gz_opt"
stations = "$opt"
disp = 0.22
lcg = 0.0
kg = -0.05
TOML

# Emit the full JSON Schema for `workflow.toml`
lamx schema workflow
```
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

    /// Generate a reference `.stations.json` hull (`barge` or `wigley`) in memory and/or on disk.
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
        #[serde(default = "default_n_stations")]
        n_stations: usize,
        #[serde(default)]
        out: Option<PathBuf>,
    },

    /// Fit a variational bicubic B-spline hull (`lam_hydro/hull_cad.lay`); binds mesh, stations, and optional direct SDF under `id`.
    #[serde(rename = "hull.solve")]
    HullSolve {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        preset: Option<String>,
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

    /// Evaluate fixed-waterline displaced volume, centre of buoyancy, `BM_L`, and `@grad` `dVol/dzwl`.
    #[serde(rename = "hydro.bml")]
    HydroBml {
        #[serde(default)]
        id: Option<String>,
        stations: String,
        #[serde(default)]
        zwl: f64,
        #[serde(default)]
        heel_deg: f64,
    },

    /// Solve coupled 2-DOF `(zwl, trim)` hydrostatic equilibrium and righting arm `GZ`.
    #[serde(rename = "hydro.eq")]
    HydroEq {
        #[serde(default)]
        id: Option<String>,
        stations: String,
        disp: f64,
        lcg: f64,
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
        stations: String,
        disp: f64,
        lcg: f64,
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

    /// Optimize station beam distribution via `@grad` L-BFGS-B at conserved displacement; binds optimized `StationsSpec` under `id`.
    #[serde(rename = "hydro.opt")]
    HydroOpt {
        #[serde(default)]
        id: Option<String>,
        stations: String,
        #[serde(default)]
        zwl: f64,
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

    /// Open or update a 3D raymarched `SDFBrick` window in `Lam Studio`.
    #[serde(rename = "view.sdf")]
    ViewSdf {
        #[serde(default)]
        id: Option<String>,
        brick: String,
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
            Self::HydroBml { .. } => "hydro.bml",
            Self::HydroEq { .. } => "hydro.eq",
            Self::HydroGz { .. } => "hydro.gz",
            Self::HydroOpt { .. } => "hydro.opt",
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
            | Self::HydroBml { id, .. }
            | Self::HydroEq { id, .. }
            | Self::HydroGz { id, .. }
            | Self::HydroOpt { id, .. }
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
    stations: Option<StationsSpec>,
    brick: Option<SdfBrickArtifact>,
    brick_json_path: Option<PathBuf>,
    table: Option<TableArtifact>,
}

/// Lazily initializes and reuses CPU and GPU runtimes & compiled solver bundles across all workflow steps.
struct SolverSession {
    backend_pref: BackendArg,
    rt_fast_f64: Option<Runtime>,
    rt_gpu_field: Option<Runtime>,
    hydro_solver: Option<HydrostaticsSolver>,
    vbs_solver: Option<VbsHullSolver>,
    sdf_baker: Option<MeshSdfBaker>,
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
    table: bool,
}

fn step_produced_kinds(step: &WorkflowStep) -> ProducedKinds {
    match step {
        WorkflowStep::CadImport { .. } => ProducedKinds {
            mesh: true,
            ..Default::default()
        },
        WorkflowStep::HydroPreset { .. } | WorkflowStep::HydroOpt { .. } => ProducedKinds {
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
            brick: *bake_direct_sdf || sdf.is_some(),
            ..Default::default()
        },
        WorkflowStep::SdfBake { .. } => ProducedKinds {
            brick: true,
            ..Default::default()
        },
        WorkflowStep::HydroGz { .. } => ProducedKinds {
            table: true,
            ..Default::default()
        },
        WorkflowStep::SdfInspect { .. }
        | WorkflowStep::HydroBml { .. }
        | WorkflowStep::HydroEq { .. }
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
                    "table" => kinds.table,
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
            WorkflowStep::SdfBake { mesh, .. } | WorkflowStep::ViewMesh { mesh, .. } => {
                check_ref(mesh, "mesh")?;
            }
            WorkflowStep::SdfInspect { brick, .. } | WorkflowStep::ViewSdf { brick, .. } => {
                check_ref(brick, "brick")?;
            }
            WorkflowStep::HydroBml { stations, .. }
            | WorkflowStep::HydroEq { stations, .. }
            | WorkflowStep::HydroGz { stations, .. }
            | WorkflowStep::HydroOpt { stations, .. } => {
                check_ref(stations, "stations")?;
            }
            WorkflowStep::ViewPlot { table, .. } => {
                check_ref(table, "table")?;
            }
            WorkflowStep::CadImport { .. }
            | WorkflowStep::HydroPreset { .. }
            | WorkflowStep::HullSolve { .. }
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

    for (idx, step) in spec.steps.iter().enumerate() {
        let t_step = Instant::now();
        let op = step.op_name();
        let step_id = step.step_id().map(str::to_string);
        let mut slot = ArtifactSlot::default();

        let result_json: Value = (|| -> Result<Value, String> {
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
                n_stations,
                out,
                ..
            } => {
                let st_spec = match kind.as_str() {
                    "barge" | "box" => {
                        StationsSpec::box_barge(*length, *beam, *draft + *freeboard, *n_stations)
                    }
                    "wigley" => {
                        StationsSpec::wigley(*length, *beam, *draft, *freeboard, *n_stations)
                    }
                    other => {
                        return Err(format!(
                            "step #{idx} (`{op}`): unknown station preset `{other}`"
                        ));
                    }
                };
                let saved = if let Some(p) = out {
                    let dst = resolve_out(p);
                    st_spec.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                let n = st_spec.stations.len();
                let name = st_spec.name.clone();
                slot.stations = Some(st_spec);
                json!({ "name": name, "n_stations": n, "out": saved })
            }

            WorkflowStep::HullSolve {
                preset,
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
                let vbs_spec = match (preset.as_deref(), spec_path.as_deref()) {
                    (Some(p), None) => match p {
                        "wedge" => VbsHullSpec::wedge(*length, 0.5 * *beam, *draft),
                        "wigley" => VbsHullSpec::wigley(*length, *beam, *draft, *freeboard),
                        "warped-planing" | "planing" => {
                            VbsHullSpec::warped_planing(*length, *beam, *draft, *freeboard, 18.0)
                        }
                        other => {
                            return Err(format!("step #{idx} (`{op}`): unknown preset `{other}`"));
                        }
                    },
                    (None, Some(path)) => VbsHullSpec::load_json(&resolve_in(path))?,
                    (Some(_), Some(_)) => {
                        return Err(format!(
                            "step #{idx} (`{op}`): specify `preset` or `spec`, not both"
                        ));
                    }
                    (None, None) => VbsHullSpec::wigley(*length, *beam, *draft, *freeboard),
                };

                if let Some(p) = out_spec {
                    vbs_spec.save_json(&resolve_out(p))?;
                }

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

            WorkflowStep::HydroBml {
                stations,
                zwl,
                heel_deg,
                ..
            } => {
                let st_spec = get_stations(stations, &slots)?;
                let solver = session.hydro()?;
                let res = solver.eval_bml(&st_spec, heel_deg.to_radians(), *zwl, true)?;
                serde_json::to_value(&res).map_err(|e| e.to_string())?
            }

            WorkflowStep::HydroEq {
                stations,
                disp,
                lcg,
                kg,
                heel_deg,
                moment_vol,
                ..
            } => {
                let st_spec = get_stations(stations, &slots)?;
                let (z_min, z_max) = st_spec.z_bounds();
                let solver = session.hydro()?;
                let res = solver.solve_equilibrium_2dof(
                    &st_spec,
                    &EquilibriumConfig {
                        heel_deg: *heel_deg,
                        lcg: *lcg,
                        kg: *kg,
                        target_vol: *disp,
                        ext_pitch_moment_vol: *moment_vol,
                        zwl0: 0.5 * (z_min + z_max),
                        theta0: 0.0,
                    },
                )?;
                serde_json::to_value(&res).map_err(|e| e.to_string())?
            }

            WorkflowStep::HydroGz {
                stations,
                disp,
                lcg,
                kg,
                heel_min,
                heel_max,
                n_heels,
                out,
                csv,
                ..
            } => {
                let st_spec = get_stations(stations, &slots)?;
                let solver = session.hydro()?;
                let (summary, table) = solver.sweep_gz_curve(
                    &st_spec,
                    &GzSweepConfig {
                        lcg: *lcg,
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
                stations,
                zwl,
                min_scale,
                max_scale,
                smoothness,
                max_iters,
                check_fd,
                out,
                ..
            } => {
                let st_spec = get_stations(stations, &slots)?;
                let solver = session.hydro()?;
                let (opt_spec, report) = solver.optimize_station_beams_bml(
                    &st_spec,
                    &HydroOptConfig {
                        zwl: *zwl,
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
                    opt_spec.save_json(&dst)?;
                    Some(dst)
                } else {
                    None
                };
                slot.stations = Some(opt_spec);
                json!({
                    "report": report,
                    "optimized_stations": out_path,
                })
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
                    let abs = fs::canonicalize(&json_file)
                        .map_err(|e| format!("resolve {}: {e}", json_file.display()))?;
                    client.open_sdf_brick_view(
                        &abs,
                        &brick_meta,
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
        .map_err(|e| format!("step #{idx} (`{op}`): {e}"))?;

        let elapsed_ms = t_step.elapsed().as_secs_f64() * 1000.0;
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
    Ok(())
}
