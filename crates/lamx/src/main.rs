mod stage_client;
mod workflow;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use lam_artifacts::{
    MeshArtifact, SdfBrickArtifact, SdfBrickMeta, StationsSpec, TableArtifact, VbsHullSpec,
};
use lam_cad::{CAD_GUIDE_MD, CadImportSummary, CadImporter, TessellationOptions};
use lam_hydro::{
    EquilibriumConfig, GzSweepConfig, HULL_GUIDE_MD, HYDRO_GUIDE_MD, HydroOptConfig,
    HydrostaticsSolver, VbsHullSolver,
};
use lam_opt::LbfgsConfig;
use lam_rt::{Backend, Runtime};
use lam_sdf::{MeshSdfBaker, SDF_GUIDE_MD, SdfBakeConfig};
use schemars::schema_for;
use serde_json::{Value, json};

use stage_client::{StageClient, VIEW_GUIDE_MD};
use workflow::{WORKFLOW_GUIDE_MD, WorkflowSpec, run_workflow};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum BackendArg {
    Auto,
    Metal,
    Cpu,
}

impl BackendArg {
    /// Resolves `auto` per solver workload: 3D voxel/field kernels (`prefer_gpu = true`) default
    /// to Apple Metal GPU when available, while small `f64` station/spline kernels (`prefer_gpu = false`)
    /// default to sub-5ms native IEEE-754 C99 CPU unless `--backend metal` is requested explicitly.
    fn resolve(self, prefer_gpu: bool) -> Backend {
        match self {
            BackendArg::Auto => {
                if prefer_gpu {
                    Backend::Auto
                } else {
                    Backend::Cpu
                }
            }
            BackendArg::Metal => Backend::Metal,
            BackendArg::Cpu => Backend::Cpu,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "lamx",
    version,
    about = "Unified Rust CLI for Laminate Physics solvers, canonical artifacts, and Lam Studio views"
)]
struct Cli {
    /// Execution backend (`auto` prefers Apple Metal GPU on macOS, falling back to C99 CPU).
    #[arg(long, value_enum, default_value_t = BackendArg::Auto, global = true)]
    backend: BackendArg,

    /// Emit structured JSON output to stdout (recommended for agents and scripts).
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    cmd: TopCmd,
}

#[derive(Subcommand)]
enum TopCmd {
    /// List available solver domains, commands, and active hardware backend.
    List,
    /// Print the embedded CLI & physics guide for a solver domain (`workflow`, `cad`, `hydro`, `hull`, `sdf`, `view`, or `all`).
    Guide {
        #[arg(default_value = "all")]
        domain: String,
    },
    /// Emit JSON Schema for canonical artifact, workflow, and solver configuration types.
    Schema {
        /// Schema name (`workflow`, `cad-summary`, `stations`, `vbs-hull`, `sdf-meta`, `sdf-bake`, `table`, `hydro-eq`, `hydro-gz`, `hydro-opt`), or omit to list.
        target: Option<String>,
    },
    /// Execute a multi-step declarative `.toml` workflow (or `-` for stdin) in a single process with in-memory `$step_id` chaining.
    Run {
        /// Path to `workflow.toml` (or `-` to read from stdin).
        workflow: PathBuf,
        /// Optional output directory override for relative output paths.
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Validate TOML syntax and `$step_id` references without running kernels.
        #[arg(long)]
        dry_run: bool,
    },
    /// Pure-Rust STEP (`.step`/`.stp`), IGES (`.iges`/`.igs`), and Rhino 3DM (`.3dm`) CAD importer & tessellator.
    Cad {
        #[command(subcommand)]
        cmd: CadCmd,
    },
    /// Variational bicubic B-spline hull CAD (`lam_hydro/hull_cad.lay`).
    Hull {
        #[command(subcommand)]
        cmd: HullCmd,
    },
    /// Triangle-mesh to format-v2 two-level `SDFBrick` baking & inspection (`lam_sdf_brick/sdf_mesh_bake.lay`).
    Sdf {
        #[command(subcommand)]
        cmd: SdfCmd,
    },
    /// Hull hydrostatics, 2-DOF equilibrium, free-trim GZ curves, and `@grad` optimization (`lam_hydro/hydrostatics.lay`).
    Hydro {
        #[command(subcommand)]
        cmd: HydroCmd,
    },
    /// Inspect and audit canonical on-disk artifacts (`.stl`, `.sdf`, `.stations.json`, `.vbs.json`, `.table.json`).
    Artifact {
        #[command(subcommand)]
        cmd: ArtifactCmd,
    },
    /// Open or capture 3D/2D views in a running `Lam Studio` (`lam-stage`) instance via Unix socket.
    View {
        /// Optional 6-character Lam Studio pairing code (e.g. `K7M-429`).
        #[arg(long, global = true)]
        code: Option<String>,
        #[command(subcommand)]
        cmd: ViewCmd,
    },
}

#[derive(Subcommand)]
enum CadCmd {
    /// Import a STEP (`.step`/`.stp`), IGES (`.iges`/`.igs`), or Rhino 3DM (`.3dm`) CAD file to watertight STL and/or JSON summary.
    Import {
        /// Input `.step`, `.stp`, `.iges`, `.igs`, or `.3dm` file path.
        input: PathBuf,
        /// Optional output binary `.stl` path.
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Absolute chord tolerance in output units (`0` uses `--rel-tol * bbox_diag`).
        #[arg(long, default_value_t = 0.0)]
        tol: f64,
        /// Relative chord tolerance as fraction of bounding-box diagonal.
        #[arg(long, default_value_t = 5e-4)]
        rel_tol: f64,
        /// Maximum triangle edge length in output units (`0` = unlimited).
        #[arg(long, default_value_t = 0.0)]
        max_edge: f64,
        /// Soft cap on triangle count before loosening tolerance.
        #[arg(long, default_value_t = 4_000_000)]
        max_triangles: usize,
        /// Scale output coordinates from the CAD file's length unit (`mm`, `in`, `ft`, ...) to metres.
        #[arg(long)]
        metres: bool,
        /// Mirror across `y = 0` to close a half-hull CAD model.
        #[arg(long)]
        mirror_y: bool,
        /// Reverse all triangle windings after orientation healing.
        #[arg(long)]
        flip: bool,
        /// Disable automatic shell sewing and outward volume-sign orientation healing.
        #[arg(long)]
        no_heal: bool,
    },
}

#[derive(Subcommand)]
enum HullCmd {
    /// List built-in parametric variational B-spline hull presets.
    Presets,
    /// Fit a variational B-spline hull and export watertight STL, hydrostatic stations, and/or direct SDFBrick.
    Solve {
        /// Built-in preset (`wedge`, `wigley`, `warped-planing`). Mutually exclusive with `--spec`.
        #[arg(long)]
        preset: Option<String>,
        /// Path to an input `.vbs.json` specification.
        #[arg(long)]
        spec: Option<PathBuf>,
        /// Hull length [m] when using `--preset`.
        #[arg(long, default_value_t = 4.0)]
        length: f64,
        /// Full hull beam [m] when using `--preset`.
        #[arg(long, default_value_t = 0.8)]
        beam: f64,
        /// Design draft [m] when using `--preset`.
        #[arg(long, default_value_t = 0.25)]
        draft: f64,
        /// Freeboard above `z = 0` [m] when using `--preset`.
        #[arg(long, default_value_t = 0.20)]
        freeboard: f64,
        /// Optional path to save the `.vbs.json` specification.
        #[arg(long)]
        out_spec: Option<PathBuf>,
        /// Optional path to write watertight binary `.stl` mesh.
        #[arg(long)]
        stl: Option<PathBuf>,
        #[arg(long, default_value_t = 33)]
        u_samples: usize,
        #[arg(long, default_value_t = 21)]
        v_samples: usize,
        /// Optional path to extract a `.stations.json` file for `lamx hydro`.
        #[arg(long)]
        stations: Option<PathBuf>,
        #[arg(long, default_value_t = 11)]
        n_stations: usize,
        /// Optional base path to bake a direct zero-facetization B-spline format-v2 `SDFBrick`.
        #[arg(long)]
        sdf: Option<PathBuf>,
        #[arg(long, default_value_t = 0.05)]
        h_fine: f64,
        #[arg(long, default_value_t = 0.15)]
        padding: f64,
    },
}

#[derive(Subcommand)]
enum SdfCmd {
    /// Bake a closed `.stl` triangle mesh into a format-v2 two-level `SDFBrick`.
    Bake {
        /// Input `.stl` mesh path.
        mesh: PathBuf,
        /// Output brick base path (writes `<out>.{json,blocks.bin,pool.bin,coarse.bin}`).
        #[arg(short, long)]
        out: PathBuf,
        /// Target fine-grid nodes along longest padded axis (ignored if `--h-fine` is set).
        #[arg(long, default_value_t = 48)]
        resolution: usize,
        /// Explicit isotropic fine node spacing [m].
        #[arg(long)]
        h_fine: Option<f64>,
        /// Store starboard half-brick (`y >= 0`) with exact mirror symmetry on `y = 0`.
        #[arg(long)]
        sym_y: bool,
        /// Narrow-band width in fine cells (`|phi| <= band_cells * h_fine`).
        #[arg(long, default_value_t = 3.5)]
        band_cells: f64,
    },
    /// Inspect a format-v2 `SDFBrick` and optionally sample `phi(x, y, z)` at probe points.
    Inspect {
        /// Brick base path or `.json` metadata path.
        brick: PathBuf,
        /// Optional probe coordinates `x,y,z` (repeatable).
        #[arg(long, allow_hyphen_values = true)]
        probe: Vec<String>,
    },
}

#[derive(Subcommand)]
enum HydroCmd {
    /// Generate a reference `.stations.json` hull (`barge` or `wigley`).
    Preset {
        /// Preset name (`barge` or `wigley`).
        kind: String,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value_t = 4.0)]
        length: f64,
        #[arg(long, default_value_t = 1.0)]
        beam: f64,
        #[arg(long, default_value_t = 0.5)]
        draft: f64,
        #[arg(long, default_value_t = 0.5)]
        freeboard: f64,
        #[arg(long, default_value_t = 9)]
        n_stations: usize,
    },
    /// Compute displaced volume, centre of buoyancy, `BM_L`, and `@grad` waterplane area `dVol/dzwl`.
    Bml {
        stations: PathBuf,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        zwl: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        heel_deg: f64,
    },
    /// Solve coupled 2-DOF `(zwl, trim)` hydrostatic equilibrium and righting arm `GZ`.
    Eq {
        stations: PathBuf,
        /// Target displaced volume `m^3` (`mass / rho`).
        #[arg(long)]
        disp: f64,
        #[arg(long, allow_hyphen_values = true)]
        lcg: f64,
        #[arg(long, allow_hyphen_values = true)]
        kg: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        heel_deg: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        moment_vol: f64,
    },
    /// Sweep free-trim `GZ` righting-arm curve across heel angles and compute stability summary.
    Gz {
        stations: PathBuf,
        #[arg(long)]
        disp: f64,
        #[arg(long, allow_hyphen_values = true)]
        lcg: f64,
        #[arg(long, allow_hyphen_values = true)]
        kg: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        heel_min: f64,
        #[arg(long, default_value_t = 60.0, allow_hyphen_values = true)]
        heel_max: f64,
        #[arg(long, default_value_t = 25)]
        n_heels: usize,
        /// Optional output `.table.json` path.
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Optional output `.csv` path.
        #[arg(long)]
        csv: Option<PathBuf>,
    },
    /// Optimize station beam distribution via `@grad` L-BFGS-B to maximize `BM_L` at exact conserved volume.
    Opt {
        stations: PathBuf,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        zwl: f64,
        #[arg(long, default_value_t = 0.75)]
        min_scale: f64,
        #[arg(long, default_value_t = 1.25)]
        max_scale: f64,
        #[arg(long, default_value_t = 0.05)]
        smoothness: f64,
        #[arg(long, default_value_t = 20)]
        max_iters: usize,
        /// Verify analytical `@grad` VJP against central finite differences before optimizing.
        #[arg(long)]
        check_fd: bool,
        /// Optional path to write the optimized `.stations.json`.
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum ArtifactCmd {
    /// Inspect any canonical artifact file (`.stl`, `.sdf`/`.json`, `.stations.json`, `.vbs.json`, `.table.json`).
    Inspect { path: PathBuf },
}

#[derive(Subcommand)]
enum ViewCmd {
    /// Check connection to a running `Lam Studio` (`lam-stage`) window server.
    Status,
    /// Open or update an interactive 3D Metal mesh window from an `.stl` file.
    Mesh {
        path: PathBuf,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        title: Option<String>,
        #[arg(long)]
        focus: bool,
    },
    /// Open or update an interactive 3D raymarched `SDFBrick` window.
    Sdf {
        brick: PathBuf,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        title: Option<String>,
        #[arg(long)]
        focus: bool,
    },
    /// Open or update a Retina 2D plot window from a `.table.json` artifact.
    Plot {
        table: PathBuf,
        #[arg(long, default_value = "0")]
        x: String,
        #[arg(long, default_value = "3")]
        y: String,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        title: Option<String>,
    },
    /// Render an offscreen PNG snapshot of an open `Lam Studio` window.
    Snapshot {
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        width: Option<u32>,
        #[arg(long)]
        height: Option<u32>,
        #[arg(long, default_value_t = 4)]
        ssaa: u32,
    },
    /// Close one or all open `Lam Studio` view windows.
    Close {
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        all: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    let json_mode = cli.json;
    match cli.cmd {
        TopCmd::List => {
            let rt = Runtime::new(cli.backend.resolve(true)).map_err(|e| e.to_string())?;
            let domains = vec![
                json!({"domain": "run", "commands": ["<workflow.toml>", "--dry-run"], "summary": "Single-process TOML workflow runner with in-memory $step_id chaining"}),
                json!({"domain": "cad", "commands": ["import"], "summary": "Pure-Rust STEP, IGES & Rhino 3DM B-Rep/NURBS importer, tessellator & shell healer"}),
                json!({"domain": "hull", "commands": ["presets", "solve"], "summary": "Variational bicubic B-spline hull CAD -> watertight STL, stations & direct SDFBrick"}),
                json!({"domain": "sdf", "commands": ["bake", "inspect"], "summary": "GPU/CPU closed triangle-mesh to format-v2 two-level SDFBrick baker & sampler"}),
                json!({"domain": "hydro", "commands": ["preset", "bml", "eq", "gz", "opt"], "summary": "Station hydrostatics, 2-DOF equilibrium, GZ curves & @grad shape optimization"}),
                json!({"domain": "artifact", "commands": ["inspect"], "summary": "Zero-Python inspection and topological audit of canonical on-disk artifacts"}),
                json!({"domain": "view", "commands": ["status", "mesh", "sdf", "plot", "snapshot", "close"], "summary": "Unix-socket bridge to Lam Studio interactive Metal 3D/2D windows"}),
            ];
            if json_mode {
                emit_json(&json!({
                    "active_backend": rt.backend().to_string(),
                    "device_name": rt.device_name(),
                    "domains": domains,
                }))?;
            } else {
                println!(
                    "lamx — active backend: {} ({})\n",
                    rt.backend(),
                    rt.device_name()
                );
                for d in &domains {
                    let dom = d["domain"].as_str().unwrap_or("");
                    let sum = d["summary"].as_str().unwrap_or("");
                    let cmds: Vec<&str> = d["commands"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter_map(Value::as_str)
                        .collect();
                    println!("  {dom:<10} [{}]\n    {sum}", cmds.join(", "));
                }
            }
            Ok(())
        }

        TopCmd::Guide { domain } => {
            let text = match domain.to_ascii_lowercase().as_str() {
                "workflow" | "run" | "toml" => WORKFLOW_GUIDE_MD.to_string(),
                "cad" | "cad_import" | "step" | "iges" | "3dm" => CAD_GUIDE_MD.to_string(),
                "hydro" | "hydrostatics" => HYDRO_GUIDE_MD.to_string(),
                "hull" | "hull_cad" => HULL_GUIDE_MD.to_string(),
                "sdf" | "sdf_mesh_bake" => SDF_GUIDE_MD.to_string(),
                "view" | "studio" => VIEW_GUIDE_MD.to_string(),
                "all" => format!(
                    "{WORKFLOW_GUIDE_MD}\n---\n\n{CAD_GUIDE_MD}\n---\n\n{HYDRO_GUIDE_MD}\n---\n\n{HULL_GUIDE_MD}\n---\n\n{SDF_GUIDE_MD}\n---\n\n{VIEW_GUIDE_MD}"
                ),
                other => {
                    return Err(format!(
                        "unknown guide domain `{other}` (expected `workflow`, `cad`, `hydro`, `hull`, `sdf`, `view`, or `all`)"
                    ));
                }
            };
            if json_mode {
                emit_json(&json!({ "domain": domain, "guide_markdown": text }))
            } else {
                print!("{text}");
                Ok(())
            }
        }

        TopCmd::Schema { target } => {
            let names = [
                "workflow",
                "cad-summary",
                "stations",
                "vbs-hull",
                "sdf-meta",
                "sdf-bake",
                "table",
                "hydro-eq",
                "hydro-gz",
                "hydro-opt",
            ];
            let Some(t) = target else {
                if json_mode {
                    return emit_json(&json!({ "schemas": names }));
                }
                println!("Available schemas: {}", names.join(", "));
                return Ok(());
            };
            let schema_val = match t.as_str() {
                "workflow" => serde_json::to_value(schema_for!(WorkflowSpec)),
                "cad-summary" => serde_json::to_value(schema_for!(CadImportSummary)),
                "stations" => serde_json::to_value(schema_for!(StationsSpec)),
                "vbs-hull" => serde_json::to_value(schema_for!(VbsHullSpec)),
                "sdf-meta" => serde_json::to_value(schema_for!(SdfBrickMeta)),
                "sdf-bake" => serde_json::to_value(schema_for!(SdfBakeConfig)),
                "table" => serde_json::to_value(schema_for!(TableArtifact)),
                "hydro-eq" => serde_json::to_value(schema_for!(EquilibriumConfig)),
                "hydro-gz" => serde_json::to_value(schema_for!(GzSweepConfig)),
                "hydro-opt" => serde_json::to_value(schema_for!(HydroOptConfig)),
                other => {
                    return Err(format!(
                        "unknown schema `{other}` (available: {})",
                        names.join(", ")
                    ));
                }
            }
            .map_err(|e| e.to_string())?;
            emit_json(&schema_val)
        }

        TopCmd::Run {
            workflow,
            out_dir,
            dry_run,
        } => run_workflow(&workflow, cli.backend, out_dir.as_deref(), dry_run, json_mode),
        TopCmd::Cad { cmd } => run_cad(json_mode, cmd),
        TopCmd::Hull { cmd } => run_hull(cli.backend, json_mode, cmd),
        TopCmd::Sdf { cmd } => run_sdf(cli.backend, json_mode, cmd),
        TopCmd::Hydro { cmd } => run_hydro(cli.backend, json_mode, cmd),
        TopCmd::Artifact { cmd } => run_artifact(json_mode, cmd),
        TopCmd::View { code, cmd } => run_view(json_mode, code.as_deref(), cmd),
    }
}

fn run_cad(json_mode: bool, cmd: CadCmd) -> Result<(), String> {
    match cmd {
        CadCmd::Import {
            input,
            out,
            tol,
            rel_tol,
            max_edge,
            max_triangles,
            metres,
            mirror_y,
            flip,
            no_heal,
        } => {
            let mut opts = TessellationOptions::default();
            opts.tolerance = tol;
            opts.relative_tolerance = rel_tol;
            opts.max_edge = max_edge;
            opts.max_triangles = max_triangles;
            opts.to_metres = metres;
            opts.mirror_y = mirror_y;
            opts.flip_all = flip;
            opts.heal = !no_heal;

            let (mesh, summary) =
                CadImporter::import_mesh_artifact(&input, &opts).map_err(|e| e.to_string())?;
            let audit = mesh.audit();
            if let Some(stl_path) = &out {
                mesh.write_binary_stl(stl_path)?;
            }
            if json_mode {
                emit_json(&json!({
                    "input": input,
                    "stl": out,
                    "summary": summary,
                    "mesh_audit": audit,
                }))
            } else {
                println!(
                    "Imported {} ({}, file unit={} [{} m]): {} faces, {} tris, area={:.5}, vol={:.5}, sewn={:.4}",
                    input.display(),
                    summary.format,
                    summary.unit,
                    summary.unit_scale_m,
                    summary.faces,
                    summary.triangles,
                    summary.area,
                    summary.signed_volume,
                    summary.sewn_fraction
                );
                for w in &summary.warnings {
                    println!("  warning: {w}");
                }
                if let Some(p) = &out {
                    println!(
                        "  STL mesh: {} (watertight={}, open_edges={})",
                        p.display(),
                        audit.is_watertight,
                        audit.open_edges
                    );
                }
                Ok(())
            }
        }
    }
}

fn run_hull(backend: BackendArg, json_mode: bool, cmd: HullCmd) -> Result<(), String> {
    match cmd {
        HullCmd::Presets => {
            let presets = json!([
                {"id": "wedge", "summary": "Analytic 4x4 flat-sided V-wedge benchmark hull"},
                {"id": "wigley", "summary": "9x6 fair round-bilge parabolic Wigley monohull (dz/dv = 0 keel)"},
                {"id": "warped-planing", "summary": "8x7 triple-knot C^0 hard-chine planing monohull with transom"},
            ]);
            if json_mode {
                emit_json(&json!({ "presets": presets }))
            } else {
                for p in presets.as_array().unwrap() {
                    println!(
                        "  {:<16} {}",
                        p["id"].as_str().unwrap(),
                        p["summary"].as_str().unwrap()
                    );
                }
                Ok(())
            }
        }

        HullCmd::Solve {
            preset,
            spec,
            length,
            beam,
            draft,
            freeboard,
            out_spec,
            stl,
            u_samples,
            v_samples,
            stations,
            n_stations,
            sdf,
            h_fine,
            padding,
        } => {
            let vbs_spec = match (preset.as_deref(), spec.as_deref()) {
                (Some(p), None) => match p {
                    "wedge" => VbsHullSpec::wedge(length, 0.5 * beam, draft),
                    "wigley" => VbsHullSpec::wigley(length, beam, draft, freeboard),
                    "warped-planing" | "planing" => {
                        VbsHullSpec::warped_planing(length, beam, draft, freeboard, 18.0)
                    }
                    other => {
                        return Err(format!(
                            "unknown hull preset `{other}` (run `lamx hull presets`)"
                        ));
                    }
                },
                (None, Some(path)) => VbsHullSpec::load_json(path)?,
                (Some(_), Some(_)) => {
                    return Err("specify either `--preset` or `--spec`, not both".to_string());
                }
                (None, None) => VbsHullSpec::wigley(length, beam, draft, freeboard),
            };

            if let Some(p) = &out_spec {
                vbs_spec.save_json(p)?;
            }

            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = VbsHullSolver::new(&rt)?;
            let solved = solver.solve(&vbs_spec)?;

            let mut mesh_audit = None;
            if let Some(stl_path) = &stl {
                let mesh = solver.tessellate(&solved, u_samples, v_samples)?;
                let audit = mesh.audit();
                mesh.write_binary_stl(stl_path)?;
                mesh_audit = Some(audit);
            }

            if let Some(st_path) = &stations {
                let st_spec = solver.extract_stations(&solved, n_stations)?;
                st_spec.save_json(st_path)?;
            }

            let mut sdf_meta = None;
            let mut sdf_json_path = None;
            if let Some(sdf_base) = &sdf {
                let brick = solver.bake_direct_sdf(&solved, h_fine, padding)?;
                let jp = brick.write_laminate(sdf_base)?;
                sdf_meta = Some(brick.meta);
                sdf_json_path = Some(jp);
            }

            let payload = json!({
                "id": solved.spec.id,
                "backend": rt.backend().to_string(),
                "device_name": rt.device_name(),
                "nu": solved.spec.nu,
                "nv": solved.spec.nv,
                "l_ref": solved.l_ref,
                "stl": stl,
                "mesh_audit": mesh_audit,
                "stations": stations,
                "sdf_json": sdf_json_path,
                "sdf_meta": sdf_meta,
            });
            if json_mode {
                emit_json(&payload)
            } else {
                println!(
                    "Solved VBS hull `{}` ({}x{} controls, l_ref={:.4} m) on {} ({})",
                    solved.spec.id,
                    solved.spec.nu,
                    solved.spec.nv,
                    solved.l_ref,
                    rt.backend(),
                    rt.device_name()
                );
                if let (Some(p), Some(a)) = (&stl, &mesh_audit) {
                    println!(
                        "  STL mesh : {} ({} tris, vol={:.5} m^3, area={:.4} m^2, watertight={})",
                        p.display(),
                        a.triangle_count,
                        a.enclosed_volume,
                        a.surface_area,
                        a.is_watertight
                    );
                }
                if let Some(p) = &stations {
                    println!("  Stations : {} ({n_stations} CCW sections)", p.display());
                }
                if let (Some(p), Some(m)) = (&sdf_json_path, &sdf_meta) {
                    println!(
                        "  SDFBrick : {} (fine={:?}, active_blocks={})",
                        p.display(),
                        m.dims,
                        m.active_blocks
                    );
                }
                Ok(())
            }
        }
    }
}

fn run_sdf(backend: BackendArg, json_mode: bool, cmd: SdfCmd) -> Result<(), String> {
    match cmd {
        SdfCmd::Bake {
            mesh,
            out,
            resolution,
            h_fine,
            sym_y,
            band_cells,
        } => {
            let mesh_art = if is_cad_extension(&mesh) {
                let mut opts = TessellationOptions::default();
                opts.to_metres = true;
                CadImporter::import_mesh_artifact(&mesh, &opts)
                    .map_err(|e| e.to_string())?
                    .0
            } else {
                MeshArtifact::read_stl(&mesh)?
            };
            let rt = Runtime::new(backend.resolve(true)).map_err(|e| e.to_string())?;
            let baker = MeshSdfBaker::new(&rt)?;
            let cfg = SdfBakeConfig {
                resolution,
                h_fine,
                sym_axis: if sym_y { 1 } else { -1 },
                sym_value: 0.0,
                band_cells,
                ..SdfBakeConfig::default()
            };
            let (brick, summary) = baker.bake_mesh(&mesh_art, &cfg)?;
            let json_path = brick.write_laminate(&out)?;
            if json_mode {
                emit_json(&json!({
                    "brick_json": json_path,
                    "summary": summary,
                    "meta": brick.meta,
                }))
            } else {
                println!(
                    "Baked SDFBrick {} on {} ({}): fine={:?} (h={:.4} m), active={}/{} blocks, phi=[{:.4}, {:.4}]",
                    json_path.display(),
                    summary.backend,
                    summary.device_name,
                    summary.fine_dims,
                    summary.fine_spacing[0],
                    summary.active_blocks,
                    summary.total_blocks,
                    summary.min_phi,
                    summary.max_phi
                );
                Ok(())
            }
        }

        SdfCmd::Inspect { brick, probe } => {
            let art = SdfBrickArtifact::read_laminate(&brick)?;
            let mut probes = Vec::new();
            for raw in &probe {
                let coords = parse_vec3(raw)?;
                let phi = art.sample_phi(coords);
                probes.push(json!({"point": coords, "phi": phi}));
            }
            let min_pool = art.pool.iter().copied().fold(f32::INFINITY, f32::min);
            let max_pool = art.pool.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let payload = json!({
                "meta": art.meta,
                "pool_len": art.pool.len(),
                "coarse_len": art.coarse.len(),
                "pool_phi_range": [min_pool, max_pool],
                "probes": probes,
            });
            if json_mode {
                emit_json(&payload)
            } else {
                println!(
                    "SDFBrick v{}: fine={:?} spacing={:?}, coarse={:?}, active={}/{} blocks, pool_phi=[{:.4}, {:.4}]",
                    art.meta.format_version,
                    art.meta.dims,
                    art.meta.spacing,
                    art.meta.coarse.dims,
                    art.meta.active_blocks,
                    art.slots.len(),
                    min_pool,
                    max_pool
                );
                for p in &probes {
                    println!("  probe {} -> phi = {:.6}", p["point"], p["phi"].as_f64().unwrap());
                }
                Ok(())
            }
        }
    }
}

fn run_hydro(backend: BackendArg, json_mode: bool, cmd: HydroCmd) -> Result<(), String> {
    match cmd {
        HydroCmd::Preset {
            kind,
            out,
            length,
            beam,
            draft,
            freeboard,
            n_stations,
        } => {
            let spec = match kind.as_str() {
                "barge" | "box" => StationsSpec::box_barge(length, beam, draft + freeboard, n_stations),
                "wigley" => StationsSpec::wigley(length, beam, draft, freeboard, n_stations),
                other => {
                    return Err(format!(
                        "unknown station preset `{other}` (expected `barge` or `wigley`)"
                    ));
                }
            };
            spec.save_json(&out)?;
            if json_mode {
                emit_json(&json!({ "stations_path": out, "name": spec.name, "n_stations": spec.stations.len() }))
            } else {
                println!(
                    "Wrote {} ({} stations) to {}",
                    spec.name,
                    spec.stations.len(),
                    out.display()
                );
                Ok(())
            }
        }

        HydroCmd::Bml {
            stations,
            zwl,
            heel_deg,
        } => {
            let spec = StationsSpec::load_json(&stations)?;
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HydrostaticsSolver::new(&rt)?;
            let res = solver.eval_bml(&spec, heel_deg.to_radians(), zwl, true)?;
            if json_mode {
                emit_json(&res)
            } else {
                println!(
                    "Hydrostatics ({}) @ zwl={:.4} m, heel={:.2} deg:\n  Volume = {:.6} m^3\n  CB     = [{:.5}, {:.5}, {:.5}] m\n  BM_L   = {:.6} m\n  A_wp   = {:.6} m^2 (@grad dVol/dzwl)",
                    res.backend,
                    zwl,
                    heel_deg,
                    res.volume,
                    res.cb[0],
                    res.cb[1],
                    res.cb[2],
                    res.bm_l,
                    res.waterplane_area_grad_zwl.unwrap_or(0.0)
                );
                Ok(())
            }
        }

        HydroCmd::Eq {
            stations,
            disp,
            lcg,
            kg,
            heel_deg,
            moment_vol,
        } => {
            let spec = StationsSpec::load_json(&stations)?;
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HydrostaticsSolver::new(&rt)?;
            let (z_min, z_max) = spec.z_bounds();
            let res = solver.solve_equilibrium_2dof(
                &spec,
                &EquilibriumConfig {
                    heel_deg,
                    lcg,
                    kg,
                    target_vol: disp,
                    ext_pitch_moment_vol: moment_vol,
                    zwl0: 0.5 * (z_min + z_max),
                    theta0: 0.0,
                },
            )?;
            if json_mode {
                emit_json(&res)
            } else {
                println!(
                    "2-DOF Equilibrium ({}) @ disp={:.6} m^3 (cap={:.4} m^3):\n  zwl  = {:.6} m\n  trim = {:.4} deg ({:.6} rad)\n  GZ   = {:.6} m",
                    res.backend, res.enclosed_volume_capacity, disp, res.zwl, res.trim_deg, res.trim_rad, res.gz
                );
                Ok(())
            }
        }

        HydroCmd::Gz {
            stations,
            disp,
            lcg,
            kg,
            heel_min,
            heel_max,
            n_heels,
            out,
            csv,
        } => {
            let spec = StationsSpec::load_json(&stations)?;
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HydrostaticsSolver::new(&rt)?;
            let (summary, table) = solver.sweep_gz_curve(
                &spec,
                &GzSweepConfig {
                    lcg,
                    kg,
                    target_vol: disp,
                    heel_min_deg: heel_min,
                    heel_max_deg: heel_max,
                    n_heels,
                },
            )?;
            if let Some(p) = &out {
                table.save_json(p)?;
            }
            if let Some(p) = &csv {
                table.save_csv(p)?;
            }
            if json_mode {
                emit_json(&json!({
                    "summary": summary,
                    "table_json": out,
                    "csv": csv,
                    "rows": table.rows,
                }))
            } else {
                println!(
                    "Free-Trim GZ Stability ({}) — {} heels [{:.1}..{:.1} deg]:\n  trim0 = {:.3} deg | max GZ = {:.5} m | AVS = {:.2} deg | area = {:.5} m*rad",
                    summary.backend,
                    summary.n_heels,
                    heel_min,
                    heel_max,
                    summary.trim0_deg,
                    summary.max_gz_m,
                    summary.avs_deg,
                    summary.dynamic_area_m_rad
                );
                if let Some(p) = &out {
                    println!("  Saved table: {}", p.display());
                }
                Ok(())
            }
        }

        HydroCmd::Opt {
            stations,
            zwl,
            min_scale,
            max_scale,
            smoothness,
            max_iters,
            check_fd,
            out,
        } => {
            let spec = StationsSpec::load_json(&stations)?;
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HydrostaticsSolver::new(&rt)?;
            let cfg = HydroOptConfig {
                zwl,
                min_beam_scale: min_scale,
                max_beam_scale: max_scale,
                smoothness_weight: smoothness,
                check_fd,
                lbfgs: LbfgsConfig {
                    max_iters,
                    ..LbfgsConfig::default()
                },
            };
            let (opt_spec, report) = solver.optimize_station_beams_bml(&spec, &cfg)?;
            if let Some(p) = &out {
                opt_spec.save_json(p)?;
            }
            if json_mode {
                emit_json(&json!({
                    "report": report,
                    "optimized_stations": out,
                }))
            } else {
                println!(
                    "@grad L-BFGS-B Hull Station Optimization ({}, {} iters):",
                    report.backend, report.lbfgs.iterations
                );
                println!(
                    "  Volume : {:.6} -> {:.6} m^3 (exact displacement conserved)",
                    report.conserved_volume, report.final_volume
                );
                println!(
                    "  BM_L   : {:.6} -> {:.6} m ({:+.2}%)",
                    report.initial_bm_l, report.optimized_bm_l, report.bm_l_gain_pct
                );
                if let Some(fd) = &report.fd_check {
                    println!(
                        "  FD VJP : max_rel_err = {:.3e}, max_abs_err = {:.3e} (eps={:.0e})",
                        fd.max_rel_err, fd.max_abs_err, fd.step_eps
                    );
                }
                if let Some(p) = &out {
                    println!("  Wrote  : {}", p.display());
                }
                Ok(())
            }
        }
    }
}

fn run_artifact(json_mode: bool, cmd: ArtifactCmd) -> Result<(), String> {
    match cmd {
        ArtifactCmd::Inspect { path } => {
            let s = path.to_string_lossy();
            let info = if s.ends_with(".stl") || s.ends_with(".STL") {
                let mesh = MeshArtifact::read_stl(&path)?;
                json!({"kind": "mesh_stl", "name": mesh.name, "audit": mesh.audit()})
            } else if is_cad_extension(&path) {
                let opts = TessellationOptions::default();
                let (mesh, summary) =
                    CadImporter::import_mesh_artifact(&path, &opts).map_err(|e| e.to_string())?;
                json!({
                    "kind": "cad_model",
                    "name": mesh.name,
                    "summary": summary,
                    "mesh_audit": mesh.audit(),
                })
            } else if s.ends_with(".stations.json") {
                let spec = StationsSpec::load_json(&path)?;
                let (z_min, z_max) = spec.z_bounds();
                json!({
                    "kind": "stations",
                    "name": spec.name,
                    "units": spec.units,
                    "n_stations": spec.stations.len(),
                    "x_range": [spec.stations.first().map(|s| s.x), spec.stations.last().map(|s| s.x)],
                    "z_bounds": [z_min, z_max],
                })
            } else if s.ends_with(".vbs.json") {
                let spec = VbsHullSpec::load_json(&path)?;
                json!({
                    "kind": "vbs_hull",
                    "id": spec.id,
                    "nu": spec.nu,
                    "nv": spec.nv,
                    "n_constraints": spec.constraints.len(),
                    "has_chine": spec.chine.is_some(),
                })
            } else if s.ends_with(".table.json") {
                let tbl = TableArtifact::load_json(&path)?;
                json!({
                    "kind": "table",
                    "title": tbl.title,
                    "columns": tbl.columns,
                    "n_rows": tbl.rows.len(),
                    "summary": tbl.summary,
                })
            } else {
                // Try format-v2 SDFBrick (`foo.sdf` or `foo.sdf.json` or `foo.json`)
                let brick = SdfBrickArtifact::read_laminate(&path)?;
                json!({
                    "kind": "sdf_brick",
                    "meta": brick.meta,
                    "pool_floats": brick.pool.len(),
                    "coarse_floats": brick.coarse.len(),
                })
            };
            emit_json(&info)?;
            let _ = json_mode;
            Ok(())
        }
    }
}

fn run_view(json_mode: bool, code: Option<&str>, cmd: ViewCmd) -> Result<(), String> {
    let client = StageClient::resolve(code)?;
    match cmd {
        ViewCmd::Status => {
            if !client.is_reachable() {
                let out = json!({
                    "connected": false,
                    "socket_path": client.socket_path,
                    "hint": "Launch `Lam Studio.app` or `lam-stage gui` on macOS to enable live windows."
                });
                if json_mode {
                    return emit_json(&out);
                }
                println!(
                    "Lam Studio: offline (socket {} not listening)",
                    client.socket_path.display()
                );
                return Ok(());
            }
            let hello = client.call_raw("__hello__", json!({"client": "lamx"}))?;
            let (info, _) = client.call_tool("stage_info", json!({}))?;
            let out = json!({
                "connected": true,
                "socket_path": client.socket_path,
                "hello": hello,
                "views": info.get("views").cloned().unwrap_or(json!([])),
                "opened_files": info.get("openedFiles").cloned().unwrap_or(json!([])),
            });
            if json_mode {
                emit_json(&out)
            } else {
                println!(
                    "Lam Studio: connected ({}) | GPU: {}",
                    client.socket_path.display(),
                    hello["gpuName"].as_str().unwrap_or("unknown")
                );
                if let Some(c) = hello["code"].as_str() {
                    println!("  Pairing code : {c}");
                }
                if let Some(vs) = out["views"].as_array() {
                    println!("  Open windows : {}", vs.len());
                }
                Ok(())
            }
        }

        ViewCmd::Mesh {
            path,
            id,
            title,
            focus,
        } => {
            let abs = abs_path(&path)?;
            let mut args = json!({
                "path": abs,
                "focus": focus,
            });
            if let Some(v) = id {
                args["id"] = json!(v);
            }
            if let Some(t) = title {
                args["title"] = json!(t);
            }
            let (res, _) = client.call_tool("open_view_mesh", args)?;
            if json_mode {
                emit_json(&res)
            } else {
                println!("Opened 3D mesh view in Lam Studio: {res}");
                Ok(())
            }
        }

        ViewCmd::Sdf {
            brick,
            id,
            title,
            focus,
        } => {
            let base = SdfBrickArtifact::resolve_base_path(&brick);
            let json_file = PathBuf::from(format!("{}.json", base.to_string_lossy()));
            let abs_json = abs_path(&json_file)?;
            let mut args = json!({
                "path": abs_json,
                "provides": "sdf_brick",
                "open_view": true,
                "focus": focus,
            });
            if let Some(v) = id {
                args["id"] = json!(v);
            }
            if let Some(t) = title {
                args["title"] = json!(t);
            }
            let (res, _) = client.call_tool("provide_from_file", args)?;
            if json_mode {
                emit_json(&res)
            } else {
                println!("Opened 3D SDFBrick view in Lam Studio: {res}");
                Ok(())
            }
        }

        ViewCmd::Plot {
            table,
            x,
            y,
            id,
            title,
        } => {
            let tbl = TableArtifact::load_json(&table)?;
            let (x_name, x_vals) = tbl
                .column_values(&x)
                .ok_or_else(|| format!("column `{x}` not found in {:?}", tbl.columns))?;
            let (y_name, y_vals) = tbl
                .column_values(&y)
                .ok_or_else(|| format!("column `{y}` not found in {:?}", tbl.columns))?;
            let mut args = json!({
                "title": title.unwrap_or_else(|| tbl.title.clone()),
                "x_label": x_name,
                "y_label": y_name,
                "series": [{
                    "name": y_name,
                    "x": x_vals,
                    "y": y_vals,
                }],
            });
            if let Some(v) = id {
                args["id"] = json!(v);
            }
            let (res, _) = client.call_tool("open_view_plot", args)?;
            if json_mode {
                emit_json(&res)
            } else {
                println!("Opened 2D plot view in Lam Studio: {res}");
                Ok(())
            }
        }

        ViewCmd::Snapshot {
            out,
            id,
            width,
            height,
            ssaa,
        } => {
            let mut args = json!({ "ssaa": ssaa });
            if let Some(v) = id {
                args["id"] = json!(v);
            }
            if let Some(w) = width {
                args["width"] = json!(w);
            }
            if let Some(h) = height {
                args["height"] = json!(h);
            }
            let (res, png_bytes) = client.call_tool("snapshot", args)?;
            let bytes = png_bytes.ok_or_else(|| {
                format!("Lam Studio `snapshot` returned no inline PNG image ({res})")
            })?;
            if let Some(p) = out.parent()
                && !p.as_os_str().is_empty()
            {
                fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            fs::write(&out, &bytes)
                .map_err(|e| format!("failed writing PNG {}: {e}", out.display()))?;
            if json_mode {
                emit_json(&json!({
                    "out_path": out,
                    "bytes": bytes.len(),
                    "stage_meta": res,
                }))
            } else {
                println!("Saved snapshot ({} bytes) to {}", bytes.len(), out.display());
                Ok(())
            }
        }

        ViewCmd::Close { id, all } => {
            let (res, _) = if all {
                client.call_tool("close_all_views", json!({}))?
            } else if let Some(v) = id {
                client.call_tool("close_view", json!({ "id": v }))?
            } else {
                return Err("specify `--id <view_id>` or `--all`".to_string());
            };
            if json_mode {
                emit_json(&res)
            } else {
                println!("Closed view(s): {res}");
                Ok(())
            }
        }
    }
}

fn parse_vec3(s: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("expected `x,y,z` triple, got `{s}`"));
    }
    Ok([
        parts[0]
            .trim()
            .parse()
            .map_err(|e| format!("bad x in `{s}`: {e}"))?,
        parts[1]
            .trim()
            .parse()
            .map_err(|e| format!("bad y in `{s}`: {e}"))?,
        parts[2]
            .trim()
            .parse()
            .map_err(|e| format!("bad z in `{s}`: {e}"))?,
    ])
}

fn abs_path(p: &Path) -> Result<String, String> {
    let full = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| e.to_string())?
            .join(p)
    };
    fs::canonicalize(&full)
        .map(|c| c.to_string_lossy().into_owned())
        .map_err(|e| format!("cannot resolve {}: {e}", full.display()))
}

fn is_cad_extension(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| {
            matches!(
                e.to_ascii_lowercase().as_str(),
                "step" | "stp" | "p21" | "iges" | "igs" | "3dm"
            )
        })
}

fn emit_json<T: serde::Serialize>(val: &T) -> Result<(), String> {
    let txt = serde_json::to_string_pretty(val).map_err(|e| e.to_string())?;
    println!("{txt}");
    Ok(())
}
