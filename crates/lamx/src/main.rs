mod sequence;
mod serve;
mod stage_client;
mod workflow;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand, ValueEnum};
use lam_artifacts::{
    MeshArtifact, SdfBrickArtifact, SdfBrickMeta, StationsSpec, TableArtifact, VbsHullSpec,
    VolumeFieldArtifact, VolumeFieldMeta, WaveFieldArtifact, WaveFieldMeta,
};
use lam_cad::{CAD_GUIDE_MD, CadImportSummary, CadImporter, TessellationOptions};
use lam_cfd::{
    DambreakConfig, DambreakPreset, HydrofoilPolarConfig, INTERFOAM_GUIDE_MD, InterfoamSolver,
    InterfoamTurbulence, InterfoamVofScheme, LES_GUIDE_MD, LesBodyKind, LesSdfWakeConfig,
    LesSgsModel, LesSolver, SdfFoil3DSpec, SdfTowingTankConfig, TaylorGreenConfig,
};
use lam_hullwave::{
    CoupledSeakeepingConfig, CoupledStepFrame, CoupledVlmFoilSpec, FOIL_GUIDE_MD, FoilFlowConfig, FoilOptConfig,
    FoilSystemSpec, FoilVlmSolver, FoilWingSpec, ForwardPolarConfig, ForwardSteadyConfig,
    HULLWAVE_GUIDE_MD, HullPoseSpec, HullWaveOptConfig, HullwaveCoupledSolver,
    HullwaveForwardSolver, HullwaveGradSolver, HullwaveTdSolver, JonswapSeaSpec, PROP_GUIDE_MD,
    PropEvalConfig, PropOptConfig, PropPolarConfig, PropQuadraticCurve, PropSpec, PropVlmSolver,
    SELF_PROP_GUIDE_MD, SelfPropSpeedInput, SelfPropulsionSolver, SteadyWaveConfig, TankGridSpec,
    TdObjectiveWeights, TdRigidSpec, TdSeakeepingConfig, TdWaveSpec, TransomMode,
    synthesize_jonswap_td_waves,
};
use lam_hydro::{
    EquilibriumConfig, GzSweepConfig, HULL_GUIDE_MD, HYDRO_GUIDE_MD, HydroOptConfig,
    HydrostaticsSolver, RigidPose, VbsHullSolver,
};
use lam_opt::LbfgsConfig;
use lam_render::{
    ColorMap, FrameLayout, RENDER_GUIDE_MD, SdfRaymarchRenderer, SdfRenderMode, SdfRenderOptions,
    SliceAxis, SliceRenderOptions, VideoOutputConfig, WaveRenderOptions,
    render_volume_slice_png, render_wave_field_png,
};
use lam_rt::{Backend, Runtime};
use lam_sdf::{MeshSdfBaker, SDF_GUIDE_MD, SdfBakeConfig};
use lam_seakeeping::{
    HullRollOptSolver, IrregularSeaConfig, RollOptConfig, RollPhysConfig, SEAKEEPING_GUIDE_MD,
    SeakeepingWaveTankSolver, StretchedTankGrid, StretchedWaveTankConfig, StripOptConfig,
    StripPolarConfig, StripSeakeepingSolver, StripVesselSpec, SubgridFoilSpec, VofWarmStart,
    WaveTankConfig,
    WaveTankHullKind, WaveTankIrregularSeaSpec, WaveTankWaveSpec, estimate_brick_dimensions, measure_settling_step, project_hullwave_to_vof_ic,
    seakeeping_strip_gen as strip_gen,
};
use lam_validate::{
    SuiteOutcome, VALIDATE_GUIDE_MD, ValidateOptions, find_suite, list_suites, resolve_repo_root,
    run_suite,
};
use schemars::schema_for;
use serde_json::{Value, json};

use sequence::{
    FrameCaptureSink, SequenceManifest, build_interfoam_tank_spec, discover_sequence_frames,
    export_volume_field_if_requested, has_air_water_interface, make_seakeeping_tank_render_opts,
    render_snapshot_sequence,
};
use serve::{LiveServeConfig, LiveServeSession, SERVE_GUIDE_MD, ServeOptions, run_serve};
use stage_client::{SdfViewOptions, StageClient, VIEW_GUIDE_MD};
use workflow::{WORKFLOW_GUIDE_MD, WorkflowSpec, run_workflow};

const SKILL_MD: &str = include_str!("../SKILL.md");

#[derive(Clone, Copy, Debug, ValueEnum)]
enum SkillTarget {
    /// Open Agent Skills directory (`~/.agents/skills/laminate-physics-cli/SKILL.md`).
    Agents,
    /// Claude Code skills directory (`~/.claude/skills/laminate-physics-cli/SKILL.md`).
    Claude,
    /// Gemini / Antigravity skills directory (`~/.gemini/config/skills/laminate-physics-cli/SKILL.md`).
    Gemini,
    /// Install into all three skill directories (`agents`, `claude`, `gemini`).
    All,
}

#[derive(Args, Clone, Debug, Default)]
struct LiveServeArgs {
    /// Start an in-process HTTP + SSE HTML visual viewer streaming live frames & telemetry from memory.
    #[arg(long)]
    serve: bool,
    /// Bind address for `--serve` (`IP:PORT` or `IP`; implies `--serve`).
    #[arg(long)]
    serve_bind: Option<String>,
    /// Port for `--serve` (default `8765`; implies `--serve`).
    #[arg(long)]
    serve_port: Option<u16>,
    /// Bind `--serve` directly to this host's Tailscale IPv4 address (implies `--serve`).
    #[arg(long)]
    serve_tailscale: bool,
    /// Keep the `--serve` HTTP viewer alive after the run finishes until Ctrl-C (implies `--serve`).
    #[arg(long)]
    serve_hold: bool,
    /// JPEG quality for streamed `--serve` frames (`20..=98`).
    #[arg(long, default_value_t = 82)]
    serve_quality: u8,
}

impl LiveServeArgs {
    fn enabled(&self) -> bool {
        self.serve
            || self.serve_bind.is_some()
            || self.serve_port.is_some()
            || self.serve_tailscale
            || self.serve_hold
    }

    fn maybe_start(
        &self,
        title: impl Into<String>,
        backend: BackendArg,
        json_mode: bool,
    ) -> Result<Option<LiveServeSession>, String> {
        if !self.enabled() {
            return Ok(None);
        }
        LiveServeSession::start(LiveServeConfig {
            bind: self.serve_bind.clone(),
            port: self.serve_port,
            tailscale: self.serve_tailscale,
            quality: self.serve_quality,
            title: title.into(),
            backend: backend.resolve(true),
            hold: self.serve_hold,
            json_mode,
        })
        .map(Some)
    }
}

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
    /// Diagnose active GPU/CPU backend, `$PATH` install, validation data, `ffmpeg`, and `Lam Studio` connectivity.
    Doctor {
        /// Exit non-zero if validation data discovery fails.
        #[arg(long)]
        strict: bool,
    },
    /// Print or install the embedded `laminate-physics-cli` agent skill (`SKILL.md`).
    Skill {
        /// Write `SKILL.md` into an agent skills directory instead of printing it to stdout.
        #[arg(long)]
        install: bool,
        /// Target skill directory (`agents`, `claude`, `gemini`, or `all`; implies `--install`).
        #[arg(long, value_enum, conflicts_with = "dir")]
        target: Option<SkillTarget>,
        /// Explicit directory to write `<dir>/SKILL.md` directly into (supports `~/...`; implies `--install`).
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Print the embedded CLI & physics guide for a solver domain (`workflow`, `cad`, `hydro`, `hull`, `sdf`, `hullwave`, `foil`, `prop`, `self-prop`, `seakeeping`, `les`, `interfoam`, `validate`, `render`, `serve`, `view`, or `all`).
    Guide {
        #[arg(default_value = "all")]
        domain: String,
    },
    /// Emit JSON Schema for canonical artifact, workflow, and solver configuration types.
    Schema {
        /// Schema name (`workflow`, `cad-summary`, `stations`, `vbs-hull`, `sdf-meta`, `sdf-bake`, `table`, `hydro-eq`, `hydro-gz`, `hydro-opt`, `tank-grid`, `hullwave-steady`, `hullwave-seakeeping`, `foil-wing`, `foil-opt`, `prop-spec`, `prop-opt`, `prop-curve`, `self-prop-speed`, `strip-vessel`, `irregular-sea`, `roll-opt`, `sequence-manifest`), or omit to list.
        target: Option<String>,
        /// With `workflow`, emit only the JSON Schema for a single `[[step]]` op (e.g. `hullwave.steady`) plus its referenced definitions.
        #[arg(long)]
        op: Option<String>,
        /// With `workflow`, list all `[[step]]` op names and one-line descriptions instead of emitting the full schema.
        #[arg(long, conflicts_with = "op")]
        list_ops: bool,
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
        #[command(flatten)]
        live_serve: LiveServeArgs,
    },
    /// Pure-Rust STEP (`.step`/`.stp`), IGES (`.iges`/`.igs`), and Rhino 3DM (`.3dm`) CAD importer & tessellator.
    Cad {
        #[command(subcommand)]
        cmd: CadCmd,
    },
    /// Variational bicubic B-spline hull CAD (`lam_cad/hull_cad.lay`).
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
    /// Nonlinear 3D hull wave resistance & seakeeping (forward Metal GMG/WLS + `@grad` steady/2-DOF/6-DOF optimization).
    Hullwave {
        #[command(subcommand)]
        cmd: HullwaveCmd,
    },
    /// Differentiable 3D hydrofoil & multi-surface T-foil vortex-lattice (`lam_hullwave/hullwave_vlm_grad.lay`).
    Foil {
        #[command(subcommand)]
        cmd: FoilCmd,
    },
    /// Differentiable marine propeller VLM & watertight 3D blade CAD (`lam_hullwave/prop_vlm_grad.lay`, `lam_cad/prop_cad.lay`).
    Prop {
        #[command(subcommand)]
        cmd: PropCmd,
    },
    /// ITTC-78 hull self-propulsion operating curve & actuator-disk coupling (`lam_hullwave/self_propulsion.lay`).
    #[command(name = "self-prop")]
    SelfProp {
        #[command(subcommand)]
        cmd: SelfPropCmd,
    },
    /// 6-DOF STF strip-theory RAOs, JONSWAP irregular seas, `@grad` roll co-design & two-phase wave-basin (`lam_seakeeping`).
    Seakeeping {
        #[command(subcommand)]
        cmd: SeakeepingCmd,
    },
    /// Single-phase 3D D3Q19 Lattice-Boltzmann LES for wakes & Taylor-Green vortex decay (`lam_les`).
    Les {
        #[command(subcommand)]
        cmd: LesCmd,
    },
    /// Two-phase VOF free-surface & viscous GCIBM Navier-Stokes + 3D hydrofoil polars (`lam_interfoam`).
    Interfoam {
        #[command(subcommand)]
        cmd: InterfoamCmd,
    },
    /// Native Rust validation & scorecard suite runners (zero Python/clang subprocesses).
    Validate {
        #[command(subcommand)]
        cmd: ValidateCmd,
    },
    /// Headless GPU/CPU 3D SDF + wave-field raymarching, 2D CFD slice/wave PNGs & Surface Nets isosurfaces.
    Render {
        #[command(subcommand)]
        cmd: RenderCmd,
    },
    /// Inspect and audit canonical on-disk artifacts (`.stl`, `.sdf`, `.stations.json`, `.vbs.json`, `.foil.json`, `.prop.json`, `.table.json`).
    Artifact {
        #[command(subcommand)]
        cmd: ArtifactCmd,
    },
    /// Start a live remote HTTP + SSE HTML visual viewer (Tailscale & SSH friendly) for a directory or artifact.
    Serve {
        /// Directory (e.g. `--snapshots-dir` or study output dir) or single artifact (`.sdf`, `.field.json`, `.wave.json`, `.table.json`, `.png`).
        #[arg(default_value = ".")]
        path: PathBuf,
        /// Explicit bind address (`IP:PORT` or `IP`, default `127.0.0.1:8765`).
        #[arg(long)]
        bind: Option<String>,
        /// Port to listen on (default `8765`; useful with `--tailscale` or loopback).
        #[arg(long)]
        port: Option<u16>,
        /// Bind directly to the host's Tailscale IPv4 address (`tailscale ip -4`) and print MagicDNS URL.
        #[arg(long)]
        tailscale: bool,
        /// Explicit `.sdf` brick for 3D hull + wave raymarching (auto-discovered if omitted).
        #[arg(long)]
        brick: Option<PathBuf>,
        /// Second `.sdf` brick for synchronized side-by-side 3D hull comparison (`Compare` tab).
        #[arg(long)]
        compare: Option<PathBuf>,
        /// Optional `@grad` adjoint JSON file (`{"d_pool": [...], "d_coarse": [...]}`) enabling `mode=adjoint`.
        #[arg(long)]
        adjoint: Option<PathBuf>,
        /// Directory polling interval in milliseconds for live-run updates (`100..=10000`).
        #[arg(long, default_value_t = 500)]
        poll_ms: u64,
        /// Default JPEG quality for streamed frames (`20..=98`).
        #[arg(long, default_value_t = 82)]
        quality: u8,
        /// Optional custom title shown in the browser UI.
        #[arg(long)]
        title: Option<String>,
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
    /// Generate a reference watertight hull `.stl` mesh (`barge` or `wigley`).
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
        #[arg(long, default_value_t = 24)]
        n_x: usize,
        #[arg(long, default_value_t = 12)]
        n_z: usize,
    },
    /// Compute displaced volume, CB, `S_wet`, `A_wp`, `BM_T`, `BM_L`, and `@grad` `-dVol/d(cg.z)` on a mesh.
    #[command(visible_alias = "bml")]
    Eval {
        /// Closed outward mesh (`.stl`, `.step`, `.iges`, or `.3dm`).
        mesh: PathBuf,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        cg_z: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        heel_deg: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        pitch_deg: f64,
    },
    /// Solve coupled 2-DOF `(dz, trim)` SE(3) hydrostatic equilibrium and righting arm `GZ`.
    Eq {
        /// Closed outward mesh (`.stl`, `.step`, `.iges`, or `.3dm`).
        mesh: PathBuf,
        /// Target displaced volume `m^3` (`mass / rho`).
        #[arg(long)]
        disp: f64,
        #[arg(long, allow_hyphen_values = true)]
        lcg: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        tcg: f64,
        #[arg(long, allow_hyphen_values = true)]
        kg: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        heel_deg: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        moment_vol: f64,
    },
    /// Sweep free-trim `GZ` righting-arm curve across heel angles and compute stability summary.
    Gz {
        /// Closed outward mesh (`.stl`, `.step`, `.iges`, or `.3dm`).
        mesh: PathBuf,
        #[arg(long)]
        disp: f64,
        #[arg(long, allow_hyphen_values = true)]
        lcg: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        tcg: f64,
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
    /// Optimize longitudinal beam-scale distribution via `@grad` L-BFGS-B to maximize `BM_L` at conserved volume.
    Opt {
        /// Closed outward mesh (`.stl`, `.step`, `.iges`, or `.3dm`).
        mesh: PathBuf,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        cg_z: f64,
        #[arg(long, default_value_t = 9)]
        n_bands: usize,
        #[arg(long, default_value_t = 0.70)]
        min_scale: f64,
        #[arg(long, default_value_t = 1.30)]
        max_scale: f64,
        #[arg(long, default_value_t = 0.05)]
        smoothness: f64,
        #[arg(long, default_value_t = 20)]
        max_iters: usize,
        /// Verify analytical `@grad` VJP against central finite differences before optimizing.
        #[arg(long)]
        check_fd: bool,
        /// Optional path to write the optimized `.stl` mesh.
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum HullwaveCmd {
    /// Solve steady nonlinear wave resistance (5-level GMG + optional M6 WLS & dry-transom BC on Metal/CPU; `--grad` routes to `@grad` adjoint).
    Steady {
        /// Input format-v2 `SDFBrick` base or `.json` path.
        brick: PathBuf,
        /// Optional closed outward hull surface mesh (`.stl`, `.step`, `.iges`, or `.3dm`) for M6 waterline-clipped harmonic WLS & dry-transom BC.
        #[arg(long)]
        mesh: Option<PathBuf>,
        /// Forward speed [m/s].
        #[arg(long, default_value_t = 1.5)]
        speed: f64,
        /// Solve coupled 2-DOF free sinkage + trim equilibrium.
        #[arg(long)]
        free_2dof: bool,
        /// Vessel mass [kg] for `--free-2dof` (omit to auto-resolve from calm-water buoyancy on the grid).
        #[arg(long)]
        mass: Option<f64>,
        /// Longitudinal core cells across the brick length.
        #[arg(long, default_value_t = 10)]
        cells_per_len: usize,
        /// Number of vertical sigma levels (`>= 5`).
        #[arg(long, default_value_t = 6)]
        nz: usize,
        /// Optional tank depth [m].
        #[arg(long)]
        depth: Option<f64>,
        /// Optional wetted area [m^2] for ITTC-57 friction drag estimate.
        #[arg(long)]
        wetted_area: Option<f64>,
        /// Optional ITTC-78 viscous form factor `1 + k` applied to friction drag (default `1.0`).
        #[arg(long, default_value_t = 1.0)]
        form_factor: f64,
        /// Optional waterline length [m] for Froude & Reynolds numbers.
        #[arg(long)]
        length: Option<f64>,
        /// Catamaran demihull half-spacing `s/2` [m] (`0.0` for monohull).
        #[arg(long, default_value_t = 0.0)]
        demihull_offset: f64,
        /// Stern-transom ventilation BC (`auto`, `wet`, or `dry`; active when `--mesh` includes a transom).
        #[arg(long, default_value = "auto")]
        transom_mode: String,
        /// Rotate brick 180 deg about `+z` so canonical `forward = -x` bricks advance along `+x`.
        #[arg(long)]
        yaw180: bool,
        /// Export converged free-surface wave elevation (`<stem>.wave.json` + `.wave.bin`).
        #[arg(long)]
        wave_out: Option<PathBuf>,
        /// Evaluate reverse-mode `@grad` steady adjoint gradients (`d_cg`, `d_mass`, SDF gradient norm) via `hullwave_grad{,_2dof}`.
        #[arg(long)]
        grad: bool,
    },
    /// Sweep steady wave resistance (5-level GMG + optional M6 WLS, ITTC-57 friction & 2-DOF squat/trim) across speeds.
    Polar {
        /// Input format-v2 `SDFBrick` base or `.json` path.
        brick: PathBuf,
        /// Optional hull surface mesh (`.stl`, `.step`, `.iges`, or `.3dm`) for M6 waterline-clipped harmonic WLS & dry-transom BC.
        #[arg(long)]
        mesh: Option<PathBuf>,
        /// Comma-separated forward speeds [m/s] (e.g. `1.0,1.4,1.8,2.2`).
        #[arg(long, default_value = "1.0,1.4,1.8,2.2")]
        speeds: String,
        /// Solve free 2-DOF dynamic sinkage and trim equilibrium at each speed.
        #[arg(long)]
        free_2dof: bool,
        /// Optional vessel mass [kg] for free 2-DOF equilibrium (defaults to calm-water hydrostatic displacement).
        #[arg(long)]
        mass: Option<f64>,
        /// Horizontal grid resolution in cells per hull length (default `10`).
        #[arg(long, default_value_t = 10)]
        cells_per_len: usize,
        /// Vertical grid cells in the water column (default `6`).
        #[arg(long, default_value_t = 6)]
        nz: usize,
        /// Optional tank depth [m].
        #[arg(long)]
        depth: Option<f64>,
        /// Optional wetted area [m^2] for ITTC-57 friction drag estimate.
        #[arg(long)]
        wetted_area: Option<f64>,
        /// Optional ITTC-78 viscous form factor `1 + k` applied to friction drag (default `1.0`).
        #[arg(long, default_value_t = 1.0)]
        form_factor: f64,
        /// Optional waterline length [m] for Froude & Reynolds numbers.
        #[arg(long)]
        length: Option<f64>,
        /// Catamaran demihull half-spacing `s/2` [m] (`0.0` for monohull).
        #[arg(long, default_value_t = 0.0)]
        demihull_offset: f64,
        /// Stern-transom ventilation BC (`auto`, `wet`, or `dry`; active when `--mesh` includes a transom).
        #[arg(long, default_value = "auto")]
        transom_mode: String,
        /// Rotate brick 180 deg about `+z` so canonical `forward = -x` bricks advance along `+x`.
        #[arg(long)]
        yaw180: bool,
        /// Optional output path for canonical `TableArtifact` JSON.
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Optional output path for CSV table.
        #[arg(long)]
        csv: Option<PathBuf>,
    },
    /// Optimize 3 smooth longitudinal hull SDF morph modes via `@grad` L-BFGS-B to minimize wave resistance.
    Opt {
        brick: PathBuf,
        #[arg(long, default_value_t = 1.5)]
        speed: f64,
        #[arg(long)]
        free_2dof: bool,
        #[arg(long)]
        mass: Option<f64>,
        #[arg(long, default_value_t = 10)]
        cells_per_len: usize,
        #[arg(long, default_value_t = 6)]
        nz: usize,
        #[arg(long)]
        depth: Option<f64>,
        #[arg(long)]
        wetted_area: Option<f64>,
        #[arg(long)]
        length: Option<f64>,
        #[arg(long, default_value_t = 0.04)]
        max_morph: f64,
        #[arg(long, default_value_t = 10.0)]
        reg_weight: f64,
        #[arg(long, default_value_t = 12)]
        max_iters: usize,
        #[arg(long)]
        check_fd: bool,
        /// Rotate canonical `-x`-forward brick 180 deg so bow advances along HullWave `+x`.
        #[arg(long)]
        yaw180: bool,
        /// Enable 3 differentiable Kracht bulbous-bow SDF parameters (`r_bulb`, `x_protrude`, `z_bulb`).
        #[arg(long)]
        bulb: bool,
        /// Optional stern transom ventilation x-threshold [m] in `+x`-forward brick coordinates (`transom_cfg = [x_tr, 0.35, 0.12]`, activates dry-transom + live ITTC-78 viscous `@grad` kernel).
        #[arg(long, allow_hyphen_values = true)]
        transom_x: Option<f64>,
        /// Optional comma-separated multi-speed operating points [m/s] (e.g. `5.0,7.0`) for weighted `@grad` optimization.
        #[arg(long, value_delimiter = ',')]
        speeds: Vec<f64>,
        /// Optional comma-separated weights matching `--speeds` (normalized to sum to 1; uniform if omitted).
        #[arg(long, value_delimiter = ',')]
        speed_weights: Vec<f64>,
        /// Optional base path to write the optimized format-v2 `SDFBrick`.
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[command(flatten)]
        live_serve: LiveServeArgs,
    },
    /// Run 3D time-domain 6-DOF potential-flow seakeeping (forward Metal/CPU 5-level GMG + RK4 + optional M6 WLS & dry-transom BC; `--grad` routes to Revolve `@grad` in `hullwave_grad_td`).
    Seakeeping {
        /// Input format-v2 `SDFBrick` base or `.json` path.
        brick: PathBuf,
        /// Optional closed outward hull surface mesh (`.stl`, `.step`, `.iges`, or `.3dm`) for M6 WLS surface forces & dry-transom BC.
        #[arg(long)]
        mesh: Option<PathBuf>,
        /// Forward speed [m/s].
        #[arg(long, default_value_t = 0.0)]
        speed: f64,
        /// Incident Airy wave amplitude [m] (`0` = calm water).
        #[arg(long, default_value_t = 0.0)]
        wave_amp: f64,
        /// Incident wavelength [m].
        #[arg(long, default_value_t = 3.75)]
        wave_len: f64,
        /// Incident wave propagation heading [deg] (`180` = head seas, `90` = beam seas).
        #[arg(long, default_value_t = 180.0, allow_hyphen_values = true)]
        heading_deg: f64,
        /// Active DOF bitmask (`1=surge, 2=sway, 4=heave, 8=roll, 16=pitch, 32=yaw`; `20` = heave+pitch, `63` = 6-DOF).
        #[arg(long, default_value_t = 20)]
        dof_mask: i32,
        /// Vessel mass [kg] (omit to auto-resolve from calm-water buoyancy `Fz(U=0) / g`).
        #[arg(long)]
        mass: Option<f64>,
        /// Longitudinal core cells across the brick length.
        #[arg(long, default_value_t = 10)]
        cells_per_len: usize,
        /// Number of vertical sigma levels (`>= 5`).
        #[arg(long, default_value_t = 6)]
        nz: usize,
        /// Optional tank depth [m].
        #[arg(long)]
        depth: Option<f64>,
        /// Number of RK4 (forward) or RK2 (`--grad`) time steps.
        #[arg(long, default_value_t = 20)]
        steps: usize,
        /// First step included in force/motion averaging window.
        #[arg(long, default_value_t = 0)]
        avg_start_step: usize,
        /// Time step [s].
        #[arg(long, default_value_t = 0.02)]
        dt: f64,
        /// Optional hull wave-transparency fade-in duration [s].
        #[arg(long, default_value_t = 0.0)]
        t_fade: f64,
        /// Optional cosine forward-speed startup ramp duration [s] (accelerates smoothly from `0` to `--speed`, ideal for hydrofoil takeoff).
        #[arg(long, default_value_t = 0.0)]
        speed_ramp_t: f64,
        /// Soft towing-carriage mooring natural frequency [rad/s] (`0` = unmoored).
        #[arg(long, default_value_t = 0.0)]
        omega_moor: f64,
        /// Catamaran demihull half-spacing `s/2` [m] (`0.0` for monohull).
        #[arg(long, default_value_t = 0.0)]
        demihull_offset: f64,
        /// Stern-transom ventilation BC (`auto`, `wet`, or `dry`; active when `--mesh` includes a transom).
        #[arg(long, default_value = "auto")]
        transom_mode: String,
        /// Optional linear viscous bare-hull roll damping [N*m*s/rad] (forward coupled solver).
        #[arg(long, default_value_t = 0.0)]
        roll_damp_lin: f64,
        /// Optional quadratic viscous bare-hull roll damping [N*m*s^2/rad^2] (forward coupled solver).
        #[arg(long, default_value_t = 0.0)]
        roll_damp_quad: f64,
        /// Optional JONSWAP significant wave height `H_s` [m] (activates multi-component irregular sea around `--heading-deg`).
        #[arg(long)]
        hs: Option<f64>,
        /// JONSWAP peak period `T_p` [s] (used with `--hs`).
        #[arg(long, default_value_t = 1.4)]
        tp: f64,
        /// JONSWAP peak enhancement factor `gamma` (used with `--hs`).
        #[arg(long, default_value_t = 3.3)]
        gamma: f64,
        /// Optional Longuet-Higgins `cos^(2s)(theta/2)` directional spreading exponent (e.g. `4.0` for short-crested 3D seas).
        #[arg(long)]
        spread_s: Option<f64>,
        /// Number of JONSWAP wave components (used with `--hs`).
        #[arg(long, default_value_t = 24)]
        sea_components: usize,
        /// Deterministic PRNG seed for JONSWAP synthesis (used with `--hs`).
        #[arg(long, default_value_t = 42)]
        sea_seed: u64,
        /// Optional vertical CG offset `z_cg` [m] (negative = ballasted below waterline for positive GM_T).
        #[arg(long, allow_hyphen_values = true)]
        z_cg: Option<f64>,
        /// Optional minimum transverse tank width [m] (widens the stretched basin and adds lateral sponges).
        #[arg(long)]
        tank_width: Option<f64>,
        /// Free-surface 4th-difference upwind damping factor.
        #[arg(long, default_value_t = 1.0)]
        upwind: f64,
        /// Optional base stem to write a WebGL2 `laminate_6dof_trace_v1` bundle (`<stem>.6dof.json` + `<stem>.waves.bin`).
        #[arg(long)]
        trace_out: Option<PathBuf>,
        /// Capture one trace frame every `N` RK4 steps when `--trace-out` is set.
        #[arg(long, default_value_t = 2)]
        frame_every: usize,
        /// Optional JSON file describing body-frame M7 VLM hydrofoils (`[{span, chord, x_center, z_sub, alpha_deg, nc, ns, n_wake_rows}]`, `+x = bow`).
        #[arg(long)]
        tfoil_spec: Option<PathBuf>,
        /// Rotate brick/mesh 180 deg about `+z` so canonical `forward = -x` hulls advance along `+x`.
        #[arg(long)]
        yaw180: bool,
        /// Evaluate Revolve `@grad` reverse-mode gradients wrt two-level `SDFBrick` (`hullwave_grad_td`).
        #[arg(long)]
        grad: bool,
        /// Optional timeseries `.table.json` output path (incompatible with `--grad`).
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Optional timeseries `.csv` output path (incompatible with `--grad`).
        #[arg(long)]
        csv: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum FoilCmd {
    /// Evaluate 3D vortex-lattice lift, drag, moments, and pitch stability for a wing or T-foil system.
    Eval {
        /// Built-in preset (`rectangular`, `tapered`, `t-foil`).
        #[arg(long)]
        preset: Option<String>,
        /// Optional input `.foil.json` wing specification.
        #[arg(long)]
        spec: Option<PathBuf>,
        #[arg(long, default_value_t = 1.6)]
        span: f64,
        #[arg(long, default_value_t = 0.2)]
        chord: f64,
        #[arg(long, default_value_t = 2.864788975654116, allow_hyphen_values = true)]
        twist_deg: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        camber: f64,
        #[arg(long, default_value_t = 0.4)]
        depth: f64,
        #[arg(long, default_value_t = 3.0)]
        speed: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        alpha_deg: f64,
        #[arg(long, default_value_t = 12)]
        ns: usize,
        #[arg(long, default_value_t = 4)]
        nc: usize,
        #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
        image_mode: i32,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        x_ref: f64,
    },
    /// Optimize spanwise wing twist via `@grad` L-BFGS-B to minimize induced drag at target lift.
    Opt {
        #[arg(long)]
        spec: Option<PathBuf>,
        #[arg(long, default_value_t = 1.6)]
        span: f64,
        #[arg(long, default_value_t = 0.2)]
        chord: f64,
        #[arg(long, default_value_t = 0.4)]
        depth: f64,
        #[arg(long, default_value_t = 3.0)]
        speed: f64,
        #[arg(long, default_value_t = 350.0)]
        target_lift: f64,
        #[arg(long, default_value_t = 12)]
        ns: usize,
        #[arg(long, default_value_t = 2)]
        nc: usize,
        #[arg(long, default_value_t = 25)]
        max_iters: usize,
        #[arg(long)]
        check_fd: bool,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Sweep multi-surface hydrofoil angle of attack polar (`lift`, `drag_i`, `drag_v`, `L/D`, `dMy/dalpha`, `cav_pen`).
    Polar {
        #[arg(long, default_value = "t-foil")]
        preset: String,
        #[arg(long)]
        spec: Option<PathBuf>,
        #[arg(long, default_value_t = 10.0)]
        speed: f64,
        #[arg(long, default_value_t = -2.0, allow_hyphen_values = true)]
        alpha_min: f64,
        #[arg(long, default_value_t = 8.0, allow_hyphen_values = true)]
        alpha_max: f64,
        #[arg(long, default_value_t = 11)]
        n_alphas: usize,
        #[arg(long, default_value_t = 0.15, allow_hyphen_values = true)]
        x_ref: f64,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum PropCmd {
    /// Evaluate open-water thrust `KT`, torque `10KQ`, and efficiency `eta_O` at one advance ratio `J`.
    Eval {
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        spec: Option<PathBuf>,
        #[arg(long, default_value_t = 0.25)]
        diam: f64,
        #[arg(long, default_value_t = 5)]
        blades: usize,
        #[arg(long, default_value_t = 15.0)]
        rps: f64,
        #[arg(long, default_value_t = 0.90)]
        j_adv: f64,
        #[arg(long)]
        out_spec: Option<PathBuf>,
    },
    /// Sweep open-water curve across `J` and fit quadratic `KT(J)`, `10KQ(J)` polynomials for `self-prop`.
    Polar {
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        spec: Option<PathBuf>,
        #[arg(long, default_value_t = 0.25)]
        diam: f64,
        #[arg(long, default_value_t = 5)]
        blades: usize,
        #[arg(long, default_value_t = 15.0)]
        rps: f64,
        #[arg(long, default_value_t = 0.40)]
        j_min: f64,
        #[arg(long, default_value_t = 1.20)]
        j_max: f64,
        #[arg(long, default_value_t = 9)]
        n_points: usize,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
    },
    /// Optimize radial blade `pitch_d` (and optional `camber_c`) via `@grad` L-BFGS-B at target `KT`.
    Opt {
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        spec: Option<PathBuf>,
        #[arg(long, default_value_t = 0.25)]
        diam: f64,
        #[arg(long, default_value_t = 5)]
        blades: usize,
        #[arg(long, default_value_t = 15.0)]
        rps: f64,
        #[arg(long, default_value_t = 1.0)]
        j_adv: f64,
        #[arg(long, default_value_t = 0.28)]
        kt_target: f64,
        #[arg(long)]
        vary_camber: bool,
        #[arg(long, default_value_t = 20)]
        max_iters: usize,
        #[arg(long)]
        check_fd: bool,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Wrap radial schedules into a closed outward-CCW 3D propeller blade `.stl` mesh (`prop_cad`).
    Mesh {
        /// `.prop.json` file path or preset name (`vp1304`, `guide-3b`, `wageningen`).
        input: String,
        #[arg(short, long)]
        out: PathBuf,
        #[arg(long, default_value_t = 0.25)]
        diam: f64,
        #[arg(long, default_value_t = 21)]
        nu: usize,
        #[arg(long, default_value_t = 15)]
        nv: usize,
        #[arg(long, default_value_t = 0.25)]
        te_min_mm: f64,
        /// Emit only blade 0 instead of all `Z` blades.
        #[arg(long)]
        single_blade: bool,
    },
}

#[derive(Subcommand)]
enum SelfPropCmd {
    /// Solve ITTC-78 FPP self-propulsion operating points (`n_rps`, `J`, `KT`, `10KQ`, `P_E`, `P_D`, `P_B`, `eta_D`).
    Solve {
        /// Input bare-hull resistance polar `.table.json` (`u_mps` + `r_total_n` or `r_wave_n`).
        #[arg(long)]
        polar: PathBuf,
        /// Optional open-water propeller `.table.json` from `lamx prop polar` (defaults to Wageningen B4-70).
        #[arg(long)]
        prop_table: Option<PathBuf>,
        #[arg(long, default_value_t = 0.25)]
        diam: f64,
        #[arg(long, default_value_t = 1000.0)]
        rho: f64,
        #[arg(long, default_value_t = 0.12)]
        wake_frac: f64,
        #[arg(long, default_value_t = 0.08)]
        thrust_ded: f64,
        #[arg(long, default_value_t = 1.01)]
        eta_r: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        sfc: f64,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum SeakeepingCmd {
    /// Evaluate 6-DOF STF strip-theory RAO polar & Gerritsma-Beukelman added resistance (`seakeeping_strip`).
    Rao {
        /// Built-in vessel preset (`wigley`, `journee-iv`, `s175`).
        #[arg(long)]
        preset: Option<String>,
        /// Optional input `.stations.json` polygon hull.
        #[arg(long)]
        stations: Option<PathBuf>,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        zwl: f64,
        /// Optional water density override [kg/m^3] (presets keep their intrinsic density when omitted; stations default to 1025.0).
        #[arg(long)]
        rho: Option<f64>,
        #[arg(long)]
        kg: Option<f64>,
        #[arg(long, default_value_t = 0.0)]
        chine: f64,
        #[arg(long, default_value_t = 1.085)]
        speed: f64,
        #[arg(long, default_value = "90,135,180")]
        headings: String,
        #[arg(long, default_value_t = 0.50)]
        lam_min: f64,
        #[arg(long, default_value_t = 2.50)]
        lam_max: f64,
        #[arg(long, default_value_t = 25)]
        n_freqs: usize,
        #[arg(long, default_value_t = 100.0)]
        depth: f64,
        #[arg(long, default_value_t = 0.0)]
        omega_moor: f64,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
    },
    /// Evaluate directional JONSWAP irregular-sea 6-DOF RMS motions, bow accel (g), MSI (%) & Ochi slamming.
    Irregular {
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        stations: Option<PathBuf>,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        zwl: f64,
        /// Optional water density override [kg/m^3] (presets keep their intrinsic density when omitted; stations default to 1025.0).
        #[arg(long)]
        rho: Option<f64>,
        #[arg(long)]
        kg: Option<f64>,
        #[arg(long, default_value_t = 0.0)]
        chine: f64,
        #[arg(long, default_value_t = 2.5)]
        hs: f64,
        #[arg(long, default_value_t = 8.0)]
        tp: f64,
        #[arg(long, default_value_t = 3.3)]
        gamma: f64,
        #[arg(long, default_value_t = 135.0, allow_hyphen_values = true)]
        heading_deg: f64,
        #[arg(long, default_value_t = 8.0)]
        spread_s: f64,
        #[arg(long, default_value_t = 5.0)]
        speed: f64,
        #[arg(long, default_value_t = 100.0)]
        depth: f64,
        #[arg(long, default_value_t = 2.0)]
        exposure_hr: f64,
        /// Also evaluate chained 3-kernel `@grad` sensitivities wrt `kg`, `chine`, and section beams.
        #[arg(long)]
        grad: bool,
    },
    /// Optimize longitudinal station beams via `@grad` L-BFGS-B to reduce irregular-sea bow accel & added resistance at conserved volume.
    #[command(name = "strip-opt")]
    StripOpt {
        stations: PathBuf,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        zwl: f64,
        #[arg(long, default_value_t = 1025.0)]
        rho: f64,
        #[arg(long, default_value_t = 0.12)]
        hs: f64,
        #[arg(long, default_value_t = 1.5)]
        tp: f64,
        #[arg(long, default_value_t = 3.3)]
        gamma: f64,
        #[arg(long, default_value_t = 135.0, allow_hyphen_values = true)]
        heading_deg: f64,
        #[arg(long, default_value_t = 8.0)]
        spread_s: f64,
        #[arg(long, default_value_t = 1.2)]
        speed: f64,
        #[arg(long, default_value_t = 2.0)]
        depth: f64,
        #[arg(long, default_value_t = 20)]
        max_iters: usize,
        #[arg(long)]
        check_fd: bool,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Jointly optimize B-spline hull targets & bilge keels via `@grad` L-BFGS-B for roll damping (`hull_roll_opt`).
    #[command(name = "roll-opt")]
    RollOpt {
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        spec: Option<PathBuf>,
        #[arg(long, default_value_t = 4.0)]
        length: f64,
        #[arg(long, default_value_t = 0.8)]
        beam: f64,
        #[arg(long, default_value_t = 0.25)]
        draft: f64,
        #[arg(long, default_value_t = 0.20)]
        freeboard: f64,
        #[arg(long, default_value_t = 0.085)]
        zeta_target: f64,
        #[arg(long, default_value_t = 1.0)]
        speed: f64,
        #[arg(long, default_value_t = 0.04, allow_hyphen_values = true)]
        og: f64,
        #[arg(long, default_value_t = 0.02)]
        b_bk: f64,
        #[arg(long, default_value_t = 0.80)]
        l_bk: f64,
        #[arg(long, default_value_t = 20)]
        max_iters: usize,
        #[arg(long)]
        check_fd: bool,
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Run forward two-phase `k-omega SST` + 5-level MG wave-basin simulation (`seakeeping`).
    Tank {
        #[arg(long)]
        brick: Option<PathBuf>,
        #[arg(long, default_value_t = 3.0)]
        length: f64,
        #[arg(long, default_value_t = 0.6)]
        beam: f64,
        #[arg(long, default_value_t = 0.1875)]
        draft: f64,
        #[arg(long, default_value_t = 0.15)]
        dx: f64,
        #[arg(long, default_value_t = 8)]
        steps: usize,
        #[arg(long, default_value_t = 0.8)]
        speed: f64,
        /// Regular monochromatic Stokes wave amplitude [m] (defaults to `0.02`, or `0.0` when `--hs` is set).
        #[arg(long)]
        wave_amp: Option<f64>,
        #[arg(long, default_value_t = 2.0)]
        wave_len: f64,
        /// Optional JONSWAP irregular sea significant wave height `H_s` [m] (activates 32-component `SkSea`).
        #[arg(long)]
        hs: Option<f64>,
        /// JONSWAP peak period `T_p` [s] (used when `--hs` is set).
        #[arg(long, default_value_t = 1.6)]
        tp: f64,
        /// JONSWAP peak enhancement factor `gamma`.
        #[arg(long, default_value_t = 3.3)]
        gamma: f64,
        /// JONSWAP directional spreading half-angle [deg] (`0` = long-crested, `15..30` = short-crested 3D sea).
        #[arg(long, default_value_t = 0.0)]
        spread_deg: f64,
        /// Number of JONSWAP discrete components (`1..=32`).
        #[arg(long, default_value_t = 24)]
        sea_components: usize,
        /// Deterministic PRNG seed for JONSWAP phases & directions.
        #[arg(long, default_value_t = 42)]
        sea_seed: u64,
        /// Enable free 2-DOF heave + pitch host motion coupling (auto-estimates mass/I_yy if omitted).
        #[arg(long)]
        free_heave_pitch: bool,
        #[arg(long)]
        mass_kg: Option<f64>,
        #[arg(long)]
        iyy_kg_m2: Option<f64>,
        #[arg(long)]
        pcg: bool,
        /// Use Stage-2 rectilinear stretched grid (`sk*_stretched_*` kernels; requires `--brick`).
        #[arg(long)]
        stretched: bool,
        /// Skip 2-step calm-water hydrostatic tare when `--stretched` + `--free-heave-pitch` is enabled.
        #[arg(long)]
        no_tare: bool,
        /// Optional stretched grid cell counts `(nx, ny, nz)` (defaults to `48 x 24 x 20` when `--stretched`).
        #[arg(long)]
        nx: Option<usize>,
        #[arg(long)]
        ny: Option<usize>,
        #[arg(long)]
        nz: Option<usize>,
        /// Optional core longitudinal spacing `dx_core` [m] when `--stretched` is set (auto-sized from brick if omitted).
        #[arg(long)]
        dx_core: Option<f64>,
        /// Optional cosine forward-speed startup ramp duration [s] when `--stretched` is set (0 -> `--speed`).
        #[arg(long, default_value_t = 0.0)]
        speed_ramp_t: f64,
        /// Optional JSON file of sub-grid 3D lifting-line hydrofoils (`[{span, chord, x_center, z_sub, alpha_deg}]`, `+x = bow`) coupled into stretched VOF FSI.
        #[arg(long)]
        tfoil_spec: Option<PathBuf>,
        /// Optional smooth starboard course turn angle [deg] when `--stretched` is set (e.g. `90` = head -> beam seas).
        #[arg(long, default_value_t = 0.0)]
        turn_deg: f64,
        /// Start time [s] of the course turn maneuver [default: 4.0].
        #[arg(long, default_value_t = 4.0)]
        turn_start_s: f64,
        /// Duration [s] of the smooth cosine-bell course turn maneuver [default: 9.0].
        #[arg(long, default_value_t = 9.0)]
        turn_dur_s: f64,
        /// Optional explicit roll inertia `I_xx` [kg*m^2] enabling 4-DOF free roll + leeway-yaw when `--stretched` is set.
        #[arg(long)]
        ixx_kg_m2: Option<f64>,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
        /// Export final 3D volume field to a ParaView VTK RectilinearGrid (`.vtr`) file.
        #[arg(long)]
        vtr: Option<PathBuf>,
        /// Save final 3D volume field (`<stem>.field.json` + `.field.bin`) for `lamx render slice/isosurface`.
        #[arg(long)]
        field_out: Option<PathBuf>,
        /// Save extracted free-surface wave elevation (`<stem>.wave.json` + `.wave.bin`).
        #[arg(long)]
        wave_out: Option<PathBuf>,
        /// Extract `alpha = 0.5` 3D free-surface isosurface mesh to binary `.stl`.
        #[arg(long)]
        iso_stl: Option<PathBuf>,
        /// Capture & render a video/animation frame every `N` CFD steps.
        #[arg(long, default_value_t = 2)]
        frame_every: usize,
        /// Playback frame rate for `--apng` / `--mp4`.
        #[arg(long, default_value_t = 15)]
        fps: u32,
        /// Video frame layout (`3d`, `slice`, `split`).
        #[arg(long, default_value = "3d")]
        layout: String,
        #[arg(long, default_value_t = 640)]
        video_width: u32,
        #[arg(long, default_value_t = 380)]
        video_height: u32,
        #[arg(long, default_value_t = 1)]
        ssaa: u32,
        #[arg(long, default_value_t = 1.0)]
        wave_amp_scale: f64,
        #[arg(long, default_value = "alpha")]
        slice_field: String,
        /// Write pure-Rust Animated PNG (zero external dependencies; plays in browsers & QuickLook).
        #[arg(long)]
        apng: Option<PathBuf>,
        /// Write H.264 `.mp4` video (pipes RGB24 frames to `ffmpeg` on `PATH`).
        #[arg(long)]
        mp4: Option<PathBuf>,
        /// Write multi-frame keyframe contact-sheet PNG (ideal for side-by-side Rex pane preview).
        #[arg(long)]
        storyboard: Option<PathBuf>,
        /// Write numbered `frame_0000.png` sequence into this directory.
        #[arg(long)]
        frames_dir: Option<PathBuf>,
        /// Save per-frame `.field.json` / `.wave.json` + `sequence.json` snapshots for offline `lamx render sequence` or `lamx view play`.
        #[arg(long)]
        snapshots_dir: Option<PathBuf>,
        #[command(flatten)]
        live_serve: LiveServeArgs,
    },
    /// Multi-fidelity HullWave -> Stage-2 Stretched Hybrid VOF warm-start workflow.
    Multifidelity {
        brick: PathBuf,
        /// Optional closed outward hull surface mesh (`.stl`, `.step`, `.iges`, or `.3dm`) for M6 WLS & dry-transom BC in Fidelity-1 HullWave.
        #[arg(long)]
        mesh: Option<PathBuf>,
        #[arg(long, default_value_t = 1.2)]
        speed: f64,
        #[arg(long, default_value_t = 20)]
        steps: usize,
        #[arg(long, default_value_t = 48)]
        nx: usize,
        #[arg(long, default_value_t = 24)]
        ny: usize,
        #[arg(long, default_value_t = 20)]
        nz: usize,
        #[arg(long)]
        dx_core: Option<f64>,
        #[arg(long)]
        dt: Option<f64>,
        /// Half-spacing `s/2` [m] between twin catamaran demihull centerplanes (`0` = monohull; `> 0` builds a dual-focus transverse grid).
        #[arg(long, default_value_t = 0.0)]
        demihull_offset: f64,
        #[arg(long, default_value_t = 10)]
        hw_cells_per_len: usize,
        #[arg(long, default_value_t = 6)]
        hw_nz: usize,
        /// Stern-transom ventilation BC (`auto`, `wet`, or `dry`) in Fidelity-1 HullWave when `--mesh` is provided.
        #[arg(long, default_value = "auto")]
        transom_mode: String,
        /// Disable 180 deg yaw rotation into HullWave (default rotates canonical bow-at-`-x` bricks so HullWave and VOF freestreams align).
        #[arg(long)]
        no_yaw180: bool,
        /// Enable free 2-DOF sinkage + trim in HullWave and free heave + pitch in VOF.
        #[arg(long)]
        free_2dof: bool,
        #[arg(long)]
        mass_kg: Option<f64>,
        #[arg(long)]
        iyy_kg_m2: Option<f64>,
        #[arg(long)]
        wetted_area: Option<f64>,
        /// Also run a cold-start VOF baseline on the identical grid to measure spin-up speedup.
        #[arg(long)]
        compare_cold: bool,
        #[arg(long)]
        pcg: bool,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        vtr: Option<PathBuf>,
        #[arg(long)]
        field_out: Option<PathBuf>,
        #[arg(long)]
        wave_out: Option<PathBuf>,
        #[arg(long)]
        iso_stl: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum LesCmd {
    /// Run 3D periodic Taylor-Green vortex decay (`les4_d3q19_les_step` + `les5_flow_diagnostics`).
    Tgv {
        #[arg(long, default_value_t = 32)]
        nx: usize,
        #[arg(long, default_value_t = 0.08)]
        u0: f64,
        #[arg(long, default_value_t = 1600.0)]
        re: f64,
        /// Subgrid-scale model (`vreman`, `wale`, `none`).
        #[arg(long, default_value = "vreman")]
        sgs: String,
        #[arg(long, default_value_t = 40)]
        steps: usize,
        #[arg(long, default_value_t = 5)]
        diag_every: usize,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        vtr: Option<PathBuf>,
        #[arg(long)]
        field_out: Option<PathBuf>,
    },
    /// Run 3D curved-wall SDF submerged wake (`les0_sdf_two_level_{geom,craft_geom}` + `les4_sdf_d3q19_les_step`).
    Wake {
        /// Optional input format-v2 `SDFBrick` path.
        #[arg(long)]
        brick: Option<PathBuf>,
        /// Analytic foil preset (`amc-naca0009`, `helmbold-ar4`, `helmbold-ar6`) when `--brick` is omitted.
        #[arg(long, default_value = "amc-naca0009")]
        preset: String,
        #[arg(long, default_value_t = 4.0, allow_hyphen_values = true)]
        alpha_deg: f64,
        #[arg(long, default_value_t = 12)]
        cells_per_chord: usize,
        #[arg(long, default_value_t = 0.05)]
        dx: f64,
        #[arg(long, default_value_t = 0.075)]
        u_lat: f64,
        #[arg(long, default_value_t = 50000.0)]
        re: f64,
        #[arg(long, default_value = "vreman")]
        sgs: String,
        #[arg(long, default_value_t = 30)]
        steps: usize,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        vtr: Option<PathBuf>,
        #[arg(long)]
        field_out: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum InterfoamCmd {
    /// Run axis-aligned two-phase VOF dam-break / falling-block (`if5_sdf_stretched_plic_vof_vel_step` + `if4_sdf_stretched_prgh_mg`).
    Dambreak {
        /// Preset (`marin`, `falling-block`).
        #[arg(long, default_value = "marin")]
        preset: String,
        #[arg(long, default_value_t = 0.05)]
        dx: f64,
        #[arg(long)]
        dt: Option<f64>,
        #[arg(long, default_value_t = 20)]
        steps: usize,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        vtr: Option<PathBuf>,
        #[arg(long)]
        field_out: Option<PathBuf>,
        #[arg(long)]
        wave_out: Option<PathBuf>,
        #[arg(long)]
        iso_stl: Option<PathBuf>,
        /// Capture & render a frame every `N` CFD steps.
        #[arg(long, default_value_t = 2)]
        frame_every: usize,
        /// Playback frame rate for `--apng` / `--mp4`.
        #[arg(long, default_value_t = 15)]
        fps: u32,
        #[arg(long, default_value_t = 640)]
        video_width: u32,
        #[arg(long, default_value = "alpha")]
        slice_field: String,
        #[arg(long, default_value = "y")]
        slice_axis: String,
        #[arg(long, allow_hyphen_values = true)]
        slice_coord: Option<f64>,
        /// Write pure-Rust Animated PNG (zero external dependencies).
        #[arg(long)]
        apng: Option<PathBuf>,
        /// Write H.264 `.mp4` video (pipes RGB24 frames to `ffmpeg` on `PATH`).
        #[arg(long)]
        mp4: Option<PathBuf>,
        /// Write multi-frame keyframe contact-sheet PNG (ideal for side-by-side Rex pane preview).
        #[arg(long)]
        storyboard: Option<PathBuf>,
        /// Write numbered `frame_0000.png` sequence into this directory.
        #[arg(long)]
        frames_dir: Option<PathBuf>,
        /// Save per-frame `.field.json` / `.wave.json` + `sequence.json` snapshots for offline re-rendering.
        #[arg(long)]
        snapshots_dir: Option<PathBuf>,
        #[command(flatten)]
        live_serve: LiveServeArgs,
    },
    /// Run sharp-GCIBM SDF two-phase viscous towing tank (`if0_sdf_*` + `k-omega SST` + 5-level MG + MYC-PLIC).
    Tank {
        #[arg(long)]
        brick: Option<PathBuf>,
        /// Analytic craft preset (`h105-tstrut`, `amc-naca0009`) when `--brick` is omitted.
        #[arg(long, default_value = "h105-tstrut")]
        preset: String,
        #[arg(long, default_value_t = 6.0, allow_hyphen_values = true)]
        alpha_deg: f64,
        #[arg(long, default_value_t = 0.05)]
        dx: f64,
        #[arg(long)]
        dt: Option<f64>,
        #[arg(long, default_value_t = 1.5)]
        speed: f64,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        z_ref: f64,
        #[arg(long)]
        stretched: bool,
        /// Turbulence model (`sst`, `les`).
        #[arg(long, default_value = "sst")]
        turbulence: String,
        #[arg(long)]
        pcg: bool,
        /// VOF / free-surface mode (`plic`, `frozen`).
        #[arg(long, default_value = "plic")]
        vof: String,
        #[arg(long, default_value_t = 20)]
        steps: usize,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        vtr: Option<PathBuf>,
        #[arg(long)]
        field_out: Option<PathBuf>,
        #[arg(long)]
        wave_out: Option<PathBuf>,
        #[arg(long)]
        iso_stl: Option<PathBuf>,
        /// Capture & render a frame every `N` CFD steps.
        #[arg(long, default_value_t = 2)]
        frame_every: usize,
        /// Playback frame rate for `--apng` / `--mp4`.
        #[arg(long, default_value_t = 15)]
        fps: u32,
        /// Frame layout (`3d`, `slice`, `split`; defaults to `3d` with `--brick`, else `slice`).
        #[arg(long)]
        layout: Option<String>,
        #[arg(long, default_value_t = 640)]
        video_width: u32,
        #[arg(long, default_value_t = 380)]
        video_height: u32,
        #[arg(long, default_value_t = 1)]
        ssaa: u32,
        #[arg(long, default_value_t = 1.0)]
        wave_amp_scale: f64,
        #[arg(long, default_value = "alpha")]
        slice_field: String,
        #[arg(long, default_value = "y")]
        slice_axis: String,
        #[arg(long, allow_hyphen_values = true)]
        slice_coord: Option<f64>,
        /// Write pure-Rust Animated PNG (zero external dependencies).
        #[arg(long)]
        apng: Option<PathBuf>,
        /// Write H.264 `.mp4` video (pipes RGB24 frames to `ffmpeg` on `PATH`).
        #[arg(long)]
        mp4: Option<PathBuf>,
        /// Write multi-frame keyframe contact-sheet PNG (ideal for side-by-side Rex pane preview).
        #[arg(long)]
        storyboard: Option<PathBuf>,
        /// Write numbered `frame_0000.png` sequence into this directory.
        #[arg(long)]
        frames_dir: Option<PathBuf>,
        /// Save per-frame `.field.json` / `.wave.json` + `sequence.json` snapshots for offline re-rendering.
        #[arg(long)]
        snapshots_dir: Option<PathBuf>,
        #[command(flatten)]
        live_serve: LiveServeArgs,
    },
    /// Sweep 3D water-tunnel viscous hydrofoil angle-of-attack polar (`CL`, `CD_p`, `CD_v`, `CD+disk`, `CM` vs Zarruk et al. 2014).
    #[command(name = "foil-polar")]
    FoilPolar {
        /// Built-in foil preset (`amc-naca0009`, `helmbold-ar4`, `helmbold-ar6`).
        #[arg(long, default_value = "amc-naca0009")]
        preset: String,
        #[arg(long, default_value_t = 1.0e6)]
        re: f64,
        #[arg(long, default_value = "0,2,4,6", allow_hyphen_values = true)]
        alphas: String,
        #[arg(long, default_value_t = 24.0)]
        cells_per_chord: f64,
        #[arg(long, default_value_t = 5.0)]
        transits: f64,
        #[arg(long)]
        steps: Option<usize>,
        /// Use wall-bounded rectilinear stretched tunnel grid (default: true; pass `--uniform` to disable).
        #[arg(long, conflicts_with = "uniform")]
        stretched: bool,
        /// Disable stretched grid and use a uniform Cartesian tunnel grid.
        #[arg(long, conflicts_with = "stretched")]
        uniform: bool,
        /// Turbulence model (`sst`, `les`).
        #[arg(long, default_value = "sst")]
        turbulence: String,
        /// Average over 3 mirror-paired sub-cell vertical offsets `(0, -1/3, +1/3) * dz`.
        #[arg(long)]
        three_z_offsets: bool,
        #[arg(short, long)]
        out: Option<PathBuf>,
        #[arg(long)]
        csv: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ValidateTierArg {
    Fast,
    Full,
}

#[derive(Subcommand)]
enum ValidateCmd {
    /// List registered native Rust validation suites.
    List,
    /// Run a single validation suite and optionally write its scorecard JSON result.
    Run {
        /// Suite id (see `lamx validate list`).
        suite: String,
        /// Write the suite's structured JSON result to this path.
        #[arg(long)]
        json_out: Option<PathBuf>,
        /// Also benchmark Apple Metal GPU vs C99 CPU parity (for suites supporting GPU benches).
        #[arg(long)]
        bench_gpu: bool,
        /// Repository root containing `validation/baselines.json` (auto-detected if omitted).
        #[arg(long)]
        repo_root: Option<PathBuf>,
    },
    /// Run multiple validation suites sequentially in a single process.
    All {
        /// Filter by tier (`fast` or `full`).
        #[arg(long, value_enum, default_value_t = ValidateTierArg::Full)]
        tier: ValidateTierArg,
        /// Optional comma-separated list of suite ids to run.
        #[arg(long)]
        only: Option<String>,
        /// Benchmark Apple Metal GPU vs C99 CPU parity where supported.
        #[arg(long)]
        bench_gpu: bool,
        /// Stop on the first failing suite.
        #[arg(long)]
        fail_fast: bool,
        /// Repository root containing `validation/baselines.json` (auto-detected if omitted).
        #[arg(long)]
        repo_root: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum RenderCmd {
    /// Headless 3D raymarched PNG of a format-v2 `SDFBrick` (and optional dynamic `WaveFieldArtifact`) on GPU or CPU.
    Sdf {
        brick: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        /// Optional wave elevation heightfield (`<stem>.wave.json`).
        #[arg(long)]
        wave: Option<PathBuf>,
        /// Render mode (`shaded`, `cutcell`, `cutaway`, `zebra`, `diag`, `adjoint`).
        #[arg(long, default_value = "shaded")]
        mode: String,
        #[arg(long, default_value_t = 800)]
        width: u32,
        #[arg(long, default_value_t = 480)]
        height: u32,
        #[arg(long, default_value_t = -130.0, allow_hyphen_values = true)]
        azimuth: f64,
        #[arg(long, default_value_t = 22.0, allow_hyphen_values = true)]
        elevation: f64,
        #[arg(long, default_value_t = 1.85)]
        distance: f64,
        /// Supersampling factor (`1` or `2`).
        #[arg(long, default_value_t = 1)]
        ssaa: u32,
        /// Disable water surface and draw studio floor instead.
        #[arg(long)]
        no_water: bool,
        /// Draw station, buttock, and waterline drafting lines on the hull.
        #[arg(long)]
        show_lines: bool,
        #[arg(long, default_value_t = 1.0)]
        wave_amp_scale: f64,
    },
    /// Render a 2D orthogonal CFD slice PNG from a `.field.json` volume artifact.
    Slice {
        field: PathBuf,
        /// Scalar field name (`alpha`, `u_mag`, `vorticity_mag`, `p_rgh`, `nu_t`, `phi`).
        #[arg(long = "field", default_value = "alpha")]
        field_name: String,
        /// Slice normal axis (`x`, `y`, `z`).
        #[arg(long, default_value = "y")]
        axis: String,
        /// Physical slice coordinate [m] along `--axis` (defaults to domain midpoint).
        #[arg(long, allow_hyphen_values = true)]
        coord: Option<f64>,
        #[arg(long, default_value_t = 960)]
        width: u32,
        #[arg(long)]
        height: Option<u32>,
        /// Colormap (`auto`, `viridis`, `rdbu`, `water`, `turbo`).
        #[arg(long, default_value = "auto")]
        cmap: String,
        #[arg(long, allow_hyphen_values = true)]
        vmin: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        vmax: Option<f32>,
        #[arg(long)]
        no_free_surface: bool,
        #[arg(long)]
        no_solid: bool,
        #[arg(long)]
        no_colorbar: bool,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Render a top-down 2D wave elevation `eta(x, y)` heatmap PNG from a `.wave.json` artifact.
    Wave {
        wave: PathBuf,
        #[arg(long, default_value_t = 960)]
        width: u32,
        #[arg(long)]
        height: Option<u32>,
        #[arg(long, default_value = "rdbu")]
        cmap: String,
        #[arg(long)]
        vmax: Option<f32>,
        #[arg(long)]
        no_colorbar: bool,
        #[arg(long)]
        no_mirror_y: bool,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Extract a 3D Surface Nets isosurface mesh (`.stl`) from any scalar field (e.g. `alpha = 0.5`).
    Isosurface {
        field: PathBuf,
        #[arg(long = "field", default_value = "alpha")]
        field_name: String,
        #[arg(long, default_value_t = 0.5, allow_hyphen_values = true)]
        iso: f32,
        #[arg(long, default_value = "isosurface")]
        name: String,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Re-render a saved directory of `.field.json` / `.wave.json` CFD snapshots to APNG, MP4, storyboard PNG, or PNG frames.
    Sequence {
        /// Directory containing `sequence.json` and/or numbered `*.field.json` / `*.wave.json` snapshots.
        snapshots_dir: PathBuf,
        /// Optional format-v2 `SDFBrick` for `3d` or `split` raymarched rendering.
        #[arg(long)]
        brick: Option<PathBuf>,
        /// Frame layout (`3d`, `slice`, `split`; defaults to `3d` when `--brick` is given, else `slice`).
        #[arg(long)]
        layout: Option<String>,
        /// 3D render mode (`shaded`, `cutcell`, `cutaway`, `zebra`, `diag`, `adjoint`).
        #[arg(long, default_value = "shaded")]
        mode: String,
        #[arg(long, default_value = "alpha")]
        slice_field: String,
        #[arg(long, default_value = "y")]
        axis: String,
        #[arg(long, allow_hyphen_values = true)]
        coord: Option<f64>,
        #[arg(long, default_value = "auto")]
        cmap: String,
        #[arg(long, allow_hyphen_values = true)]
        vmin: Option<f32>,
        #[arg(long, allow_hyphen_values = true)]
        vmax: Option<f32>,
        #[arg(long, default_value_t = 640)]
        width: u32,
        #[arg(long, default_value_t = 380)]
        height: u32,
        #[arg(long, default_value_t = -130.0, allow_hyphen_values = true)]
        azimuth: f64,
        #[arg(long, default_value_t = 22.0, allow_hyphen_values = true)]
        elevation: f64,
        #[arg(long, default_value_t = 1.85)]
        distance: f64,
        #[arg(long, default_value_t = 1)]
        ssaa: u32,
        #[arg(long)]
        no_water: bool,
        #[arg(long)]
        show_lines: bool,
        #[arg(long, default_value_t = 1.0)]
        wave_amp_scale: f64,
        /// Reference calm waterline `z_ref` [m] when extracting waves from `.field.json` without sibling `.wave.json`.
        #[arg(long, allow_hyphen_values = true)]
        z_ref: Option<f64>,
        #[arg(long, default_value_t = 15)]
        fps: u32,
        #[arg(long)]
        apng: Option<PathBuf>,
        #[arg(long)]
        mp4: Option<PathBuf>,
        #[arg(long)]
        storyboard: Option<PathBuf>,
        #[arg(long)]
        frames_dir: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum ArtifactCmd {
    /// Inspect any canonical artifact file (`.stl`, `.sdf`/`.json`, `.field.json`, `.wave.json`, `.stations.json`, `.vbs.json`, `.table.json`).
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
    /// Open or update an interactive 3D raymarched `SDFBrick` window (with optional dynamic wave field).
    Sdf {
        brick: PathBuf,
        /// Optional wave elevation heightfield (`<stem>.wave.json`).
        #[arg(long)]
        wave: Option<PathBuf>,
        /// Render mode (`shaded`, `cutcell`, `cutaway`, `zebra`, `diag`, `adjoint`).
        #[arg(long, default_value = "shaded")]
        mode: String,
        #[arg(long)]
        show_lines: bool,
        #[arg(long)]
        no_water: bool,
        #[arg(long, default_value_t = -126.0, allow_hyphen_values = true)]
        azimuth: f64,
        #[arg(long, default_value_t = 23.0, allow_hyphen_values = true)]
        elevation: f64,
        #[arg(long, default_value_t = 1.0)]
        wave_amp_scale: f64,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        title: Option<String>,
        #[arg(long)]
        focus: bool,
    },
    /// Stream a directory of `.wave.json` / `sequence.json` snapshots live into an interactive Lam Studio 3D window.
    Play {
        brick: PathBuf,
        /// Directory containing `sequence.json` and/or numbered `*.wave.json` (or `*.field.json`) snapshots.
        #[arg(long = "waves-dir", alias = "snapshots-dir")]
        waves_dir: PathBuf,
        /// Playback frame rate [fps].
        #[arg(long, default_value_t = 15)]
        fps: u32,
        /// Number of loops through the sequence (`0` loops continuously until interrupted).
        #[arg(long, default_value_t = 1)]
        loops: usize,
        /// Render mode (`shaded`, `cutcell`, `cutaway`, `zebra`, `diag`, `adjoint`).
        #[arg(long, default_value = "shaded")]
        mode: String,
        #[arg(long)]
        show_lines: bool,
        #[arg(long, default_value_t = -126.0, allow_hyphen_values = true)]
        azimuth: f64,
        #[arg(long, default_value_t = 23.0, allow_hyphen_values = true)]
        elevation: f64,
        #[arg(long, default_value_t = 1.0)]
        wave_amp_scale: f64,
        /// Reference calm waterline `z_ref` [m] when extracting waves from `.field.json`.
        #[arg(long, allow_hyphen_values = true)]
        z_ref: Option<f64>,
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
                json!({"domain": "hydro", "commands": ["preset", "eval", "eq", "gz", "opt"], "summary": "Watertight mesh SE(3) hydrostatics, 2-DOF equilibrium, GZ curves & @grad shape optimization"}),
                json!({"domain": "hullwave", "commands": ["steady", "polar", "opt", "seakeeping"], "summary": "Forward Metal/CPU 5-level GMG + M6 WLS & dry-transom steady wave drag, polars & 6-DOF RK4 seakeeping (with M7 VLM foils), plus @grad shape opt & Revolve seakeeping adjoint"}),
                json!({"domain": "foil", "commands": ["eval", "opt", "polar"], "summary": "Differentiable 3D hydrofoil & multi-surface T-foil vortex-lattice + @grad twist optimization"}),
                json!({"domain": "prop", "commands": ["eval", "polar", "opt", "mesh"], "summary": "Differentiable propeller VLM, @grad blade optimization & watertight 5-face blade STL CAD"}),
                json!({"domain": "self-prop", "commands": ["solve"], "summary": "ITTC-78 nonlinear hull self-propulsion operating curve & Hough-Ordway actuator disk"}),
                json!({"domain": "seakeeping", "commands": ["rao", "irregular", "strip-opt", "roll-opt", "tank", "multifidelity"], "summary": "6-DOF STF strip RAOs, JONSWAP irregular seas, @grad roll co-design, Stage-2 hybrid tank & HullWave->VOF multifidelity"}),
                json!({"domain": "les", "commands": ["tgv", "wake"], "summary": "Single-phase 3D D3Q19 Lattice-Boltzmann LES for wakes & Taylor-Green vortex decay"}),
                json!({"domain": "interfoam", "commands": ["dambreak", "tank", "foil-polar"], "summary": "Two-phase VOF free-surface & viscous GCIBM Navier-Stokes (k-omega SST / LES / MYC-PLIC / AMC foil polars)"}),
                json!({"domain": "validate", "commands": ["list", "run", "all"], "summary": "Native Rust empirical & analytical validation runners (scorecard JSON + Metal parity)"}),
                json!({"domain": "render", "commands": ["sdf", "slice", "wave", "isosurface", "sequence"], "summary": "Headless cross-platform GPU/CPU 3D SDF+wave raymarching, 2D CFD slices, wave heatmaps, Surface Nets STL & snapshot-sequence animations"}),
                json!({"domain": "serve", "commands": ["<dir|artifact>", "--compare", "--tailscale", "--port", "--brick", "--serve"], "summary": "Live remote HTML + SSE visual server (standalone or in-process --serve) for 3D SDF orbit, side-by-side compare, @grad adjoint, 2D CFD slices, wave maps & linked plots over Tailscale or SSH"}),
                json!({"domain": "artifact", "commands": ["inspect"], "summary": "Zero-Python inspection and topological audit of canonical on-disk artifacts"}),
                json!({"domain": "view", "commands": ["status", "mesh", "sdf", "play", "plot", "snapshot", "close"], "summary": "Unix-socket bridge to Lam Studio interactive Metal 3D/2D windows & live wave playback"}),
                json!({"domain": "skill", "commands": ["--install", "--target", "--dir"], "summary": "Print or install the embedded laminate-physics-cli agent SKILL.md"}),
                json!({"domain": "doctor", "commands": [], "summary": "Diagnose GPU/CPU backend, $PATH installation, validation data, ffmpeg & Lam Studio"}),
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

        TopCmd::Doctor { strict } => run_doctor(cli.backend, strict, json_mode),
        TopCmd::Skill {
            install,
            target,
            dir,
        } => run_skill(install, target, dir.as_deref(), json_mode),
        TopCmd::Guide { domain } => {
            let text = match domain.to_ascii_lowercase().as_str() {
                "workflow" | "run" | "toml" => WORKFLOW_GUIDE_MD.to_string(),
                "cad" | "cad_import" | "step" | "iges" | "3dm" => CAD_GUIDE_MD.to_string(),
                "hydro" | "hydrostatics" => HYDRO_GUIDE_MD.to_string(),
                "hull" | "hull_cad" => HULL_GUIDE_MD.to_string(),
                "sdf" | "sdf_mesh_bake" => SDF_GUIDE_MD.to_string(),
                "hullwave" | "hullwave_grad" | "hullwave_grad_2dof" | "hullwave_grad_td" => {
                    HULLWAVE_GUIDE_MD.to_string()
                }
                "foil" | "vlm" | "hullwave_vlm_grad" => FOIL_GUIDE_MD.to_string(),
                "prop" | "prop_vlm_grad" | "prop_cad" => PROP_GUIDE_MD.to_string(),
                "self-prop" | "self_prop" | "self_propulsion" => SELF_PROP_GUIDE_MD.to_string(),
                "seakeeping" | "strip" | "roll_opt" | "roll-opt" => {
                    SEAKEEPING_GUIDE_MD.to_string()
                }
                "les" | "lbm" => LES_GUIDE_MD.to_string(),
                "interfoam" | "vof" | "cfd" => INTERFOAM_GUIDE_MD.to_string(),
                "validate" | "scorecard" => VALIDATE_GUIDE_MD.to_string(),
                "render" | "viz" | "slice" | "wave" => RENDER_GUIDE_MD.to_string(),
                "serve" | "web" | "remote" | "tailscale" => SERVE_GUIDE_MD.to_string(),
                "view" | "studio" => VIEW_GUIDE_MD.to_string(),
                "all" => format!(
                    "{WORKFLOW_GUIDE_MD}\n---\n\n{CAD_GUIDE_MD}\n---\n\n{HYDRO_GUIDE_MD}\n---\n\n{HULL_GUIDE_MD}\n---\n\n{SDF_GUIDE_MD}\n---\n\n{HULLWAVE_GUIDE_MD}\n---\n\n{FOIL_GUIDE_MD}\n---\n\n{PROP_GUIDE_MD}\n---\n\n{SELF_PROP_GUIDE_MD}\n---\n\n{SEAKEEPING_GUIDE_MD}\n---\n\n{LES_GUIDE_MD}\n---\n\n{INTERFOAM_GUIDE_MD}\n---\n\n{VALIDATE_GUIDE_MD}\n---\n\n{RENDER_GUIDE_MD}\n---\n\n{SERVE_GUIDE_MD}\n---\n\n{VIEW_GUIDE_MD}"
                ),
                other => {
                    return Err(format!(
                        "unknown guide domain `{other}` (expected `workflow`, `cad`, `hydro`, `hull`, `sdf`, `hullwave`, `foil`, `prop`, `self-prop`, `seakeeping`, `les`, `interfoam`, `validate`, `render`, `serve`, `view`, or `all`)"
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

        TopCmd::Schema {
            target,
            op,
            list_ops,
        } => {
            let names: &[&str] = &[
                "workflow",
                "cad-summary",
                "stations",
                "vbs-hull",
                "sdf-meta",
                "sdf-bake",
                "table",
                "rigid-pose",
                "hydro-eq",
                "hydro-gz",
                "hydro-opt",
                "tank-grid",
                "hullwave-steady",
                "hullwave-opt",
                "hullwave-seakeeping",
                "foil-wing",
                "foil-opt",
                "prop-spec",
                "prop-opt",
                "prop-curve",
                "self-prop-speed",
                "strip-vessel",
                "irregular-sea",
                "roll-opt",
                "les-tgv",
                "les-wake",
                "dambreak",
                "interfoam-tank",
                "hydrofoil-polar",
                "sdf-foil3d",
                "validate-outcome",
                "sdf-render",
                "slice-render",
                "wave-render",
                "volume-field-meta",
                "wave-field-meta",
                "sequence-manifest",
            ];
            let Some(t) = target else {
                if op.is_some() || list_ops {
                    return Err(
                        "`--op` and `--list-ops` require target `workflow` (e.g. `lamx schema workflow --list-ops`)"
                            .to_string(),
                    );
                }
                if json_mode {
                    return emit_json(&json!({ "schemas": names }));
                }
                println!("Available schemas: {}", names.join(", "));
                return Ok(());
            };
            if (op.is_some() || list_ops) && t != "workflow" {
                return Err(format!(
                    "`--op` and `--list-ops` are only supported for `lamx schema workflow`, not `{t}`"
                ));
            }
            let schema_val = match t.as_str() {
                "workflow" => serde_json::to_value(schema_for!(WorkflowSpec)),
                "cad-summary" => serde_json::to_value(schema_for!(CadImportSummary)),
                "stations" => serde_json::to_value(schema_for!(StationsSpec)),
                "vbs-hull" => serde_json::to_value(schema_for!(VbsHullSpec)),
                "sdf-meta" => serde_json::to_value(schema_for!(SdfBrickMeta)),
                "sdf-bake" => serde_json::to_value(schema_for!(SdfBakeConfig)),
                "table" => serde_json::to_value(schema_for!(TableArtifact)),
                "rigid-pose" => serde_json::to_value(schema_for!(RigidPose)),
                "hydro-eq" => serde_json::to_value(schema_for!(EquilibriumConfig)),
                "hydro-gz" => serde_json::to_value(schema_for!(GzSweepConfig)),
                "hydro-opt" => serde_json::to_value(schema_for!(HydroOptConfig)),
                "tank-grid" => serde_json::to_value(schema_for!(TankGridSpec)),
                "hullwave-steady" => serde_json::to_value(schema_for!(ForwardSteadyConfig)),
                "hullwave-opt" => serde_json::to_value(schema_for!(HullWaveOptConfig)),
                "hullwave-seakeeping" => serde_json::to_value(schema_for!(CoupledSeakeepingConfig)),
                "foil-wing" => serde_json::to_value(schema_for!(FoilWingSpec)),
                "foil-opt" => serde_json::to_value(schema_for!(FoilOptConfig)),
                "prop-spec" => serde_json::to_value(schema_for!(PropSpec)),
                "prop-opt" => serde_json::to_value(schema_for!(PropOptConfig)),
                "prop-curve" => serde_json::to_value(schema_for!(PropQuadraticCurve)),
                "self-prop-speed" => serde_json::to_value(schema_for!(SelfPropSpeedInput)),
                "strip-vessel" => serde_json::to_value(schema_for!(StripVesselSpec)),
                "irregular-sea" => serde_json::to_value(schema_for!(IrregularSeaConfig)),
                "roll-opt" => serde_json::to_value(schema_for!(RollOptConfig)),
                "les-tgv" => serde_json::to_value(schema_for!(TaylorGreenConfig)),
                "les-wake" => serde_json::to_value(schema_for!(LesSdfWakeConfig)),
                "dambreak" => serde_json::to_value(schema_for!(DambreakConfig)),
                "interfoam-tank" => serde_json::to_value(schema_for!(SdfTowingTankConfig)),
                "hydrofoil-polar" => serde_json::to_value(schema_for!(HydrofoilPolarConfig)),
                "sdf-foil3d" => serde_json::to_value(schema_for!(SdfFoil3DSpec)),
                "validate-outcome" => serde_json::to_value(schema_for!(SuiteOutcome)),
                "sdf-render" => serde_json::to_value(schema_for!(SdfRenderOptions)),
                "slice-render" => serde_json::to_value(schema_for!(SliceRenderOptions)),
                "wave-render" => serde_json::to_value(schema_for!(WaveRenderOptions)),
                "volume-field-meta" => serde_json::to_value(schema_for!(VolumeFieldMeta)),
                "wave-field-meta" => serde_json::to_value(schema_for!(WaveFieldMeta)),
                "sequence-manifest" => serde_json::to_value(schema_for!(SequenceManifest)),
                other => {
                    return Err(format!(
                        "unknown schema `{other}` (available: {})",
                        names.join(", ")
                    ));
                }
            }
            .map_err(|e| e.to_string())?;
            if list_ops {
                return emit_workflow_op_list(&schema_val, json_mode);
            }
            if let Some(op_name) = op {
                return emit_workflow_op_schema(&schema_val, &op_name);
            }
            emit_json(&schema_val)
        }

        TopCmd::Run {
            workflow,
            out_dir,
            dry_run,
            live_serve,
        } => {
            let live = if dry_run {
                None
            } else {
                live_serve.maybe_start(
                    format!("workflow · {}", workflow.display()),
                    cli.backend,
                    json_mode,
                )?
            };
            run_workflow(
                &workflow,
                cli.backend,
                out_dir.as_deref(),
                dry_run,
                json_mode,
                live,
            )
        }
        TopCmd::Cad { cmd } => run_cad(json_mode, cmd),
        TopCmd::Hull { cmd } => run_hull(cli.backend, json_mode, cmd),
        TopCmd::Sdf { cmd } => run_sdf(cli.backend, json_mode, cmd),
        TopCmd::Hydro { cmd } => run_hydro(cli.backend, json_mode, cmd),
        TopCmd::Hullwave { cmd } => run_hullwave(cli.backend, json_mode, cmd),
        TopCmd::Foil { cmd } => run_foil(cli.backend, json_mode, cmd),
        TopCmd::Prop { cmd } => run_prop(cli.backend, json_mode, cmd),
        TopCmd::SelfProp { cmd } => run_self_prop(cli.backend, json_mode, cmd),
        TopCmd::Seakeeping { cmd } => run_seakeeping(cli.backend, json_mode, cmd),
        TopCmd::Les { cmd } => run_les(cli.backend, json_mode, cmd),
        TopCmd::Interfoam { cmd } => run_interfoam(cli.backend, json_mode, cmd),
        TopCmd::Validate { cmd } => run_validate(cli.backend, json_mode, cmd),
        TopCmd::Render { cmd } => run_render(cli.backend, json_mode, cmd),
        TopCmd::Artifact { cmd } => run_artifact(json_mode, cmd),
        TopCmd::Serve {
            path,
            bind,
            port,
            tailscale,
            brick,
            compare,
            adjoint,
            poll_ms,
            quality,
            title,
        } => run_serve(
            ServeOptions {
                path,
                bind,
                port,
                tailscale,
                brick,
                compare,
                adjoint,
                poll_ms,
                quality,
                title,
                backend: cli.backend.resolve(true),
            },
            json_mode,
        ),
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
                let opts = TessellationOptions::default();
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

fn load_mesh_or_cad(path: &Path) -> Result<MeshArtifact, String> {
    if is_cad_extension(path) {
        let opts = TessellationOptions::default();
        Ok(CadImporter::import_mesh_artifact(path, &opts)
            .map_err(|e| e.to_string())?
            .0)
    } else {
        MeshArtifact::read_stl(path)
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
            n_x,
            n_z,
        } => {
            let mesh = match kind.as_str() {
                "barge" | "box" => MeshArtifact::box_barge(length, beam, draft + freeboard),
                "wigley" => MeshArtifact::wigley(length, beam, draft, freeboard, n_x, n_z),
                other => {
                    return Err(format!(
                        "unknown mesh preset `{other}` (expected `barge` or `wigley`)"
                    ));
                }
            };
            let audit = mesh.audit();
            mesh.write_binary_stl(&out)?;
            if json_mode {
                emit_json(&json!({
                    "mesh_path": out,
                    "name": mesh.name,
                    "n_triangles": mesh.tris.len(),
                    "mesh_audit": audit,
                }))
            } else {
                println!(
                    "Wrote {} ({} tris, V={:.6} m^3, watertight={}) to {}",
                    mesh.name,
                    mesh.tris.len(),
                    audit.enclosed_volume,
                    audit.is_watertight,
                    out.display()
                );
                Ok(())
            }
        }

        HydroCmd::Eval {
            mesh,
            cg_z,
            heel_deg,
            pitch_deg,
        } => {
            let mesh_art = load_mesh_or_cad(&mesh)?;
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HydrostaticsSolver::new(&rt)?;
            let pose = RigidPose::from_heel_pitch([0.0, 0.0, cg_z], [0.0, 0.0, 0.0], heel_deg, pitch_deg);
            let res = solver.eval(&mesh_art, &pose, true)?;
            if json_mode {
                emit_json(&res)
            } else {
                println!(
                    "Mesh Hydrostatics ({}) @ cg_z={:.4} m, heel={:.2} deg, pitch={:.2} deg:\n  Volume = {:.6} m^3 (enclosed={:.6} m^3)\n  CB     = [{:.5}, {:.5}, {:.5}] m\n  S_wet  = {:.6} m^2 | A_wp = {:.6} m^2 (@grad -dVol/dz = {:.6})\n  BM_T   = {:.6} m | BM_L = {:.6} m",
                    res.backend,
                    cg_z,
                    heel_deg,
                    pitch_deg,
                    res.volume,
                    res.enclosed_volume,
                    res.cb[0],
                    res.cb[1],
                    res.cb[2],
                    res.wetted_area,
                    res.waterplane_area,
                    res.waterplane_area_grad_z.unwrap_or(0.0),
                    res.bm_t,
                    res.bm_l,
                );
                Ok(())
            }
        }

        HydroCmd::Eq {
            mesh,
            disp,
            lcg,
            tcg,
            kg,
            heel_deg,
            moment_vol,
        } => {
            let mesh_art = load_mesh_or_cad(&mesh)?;
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HydrostaticsSolver::new(&rt)?;
            let res = solver.solve_equilibrium_2dof(
                &mesh_art,
                &EquilibriumConfig {
                    heel_deg,
                    lcg,
                    tcg,
                    kg,
                    target_vol: disp,
                    ext_pitch_moment_vol: moment_vol,
                    cg_z0: None,
                    pitch_deg0: 0.0,
                },
            )?;
            if json_mode {
                emit_json(&res)
            } else {
                println!(
                    "2-DOF SE(3) Equilibrium ({}) @ disp={:.6} m^3 (cap={:.4} m^3):\n  cg_z = {:.6} m (dz={:+.6} m)\n  trim = {:.4} deg ({:.6} rad)\n  GZ   = {:.6} m | S_wet = {:.5} m^2 | BM_T = {:.5} m | BM_L = {:.5} m",
                    res.backend,
                    disp,
                    res.enclosed_volume_capacity,
                    res.pose.cg[2],
                    res.dz,
                    res.trim_deg,
                    res.trim_rad,
                    res.gz,
                    res.wetted_area,
                    res.bm_t,
                    res.bm_l,
                );
                Ok(())
            }
        }

        HydroCmd::Gz {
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
        } => {
            let mesh_art = load_mesh_or_cad(&mesh)?;
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HydrostaticsSolver::new(&rt)?;
            let (summary, table) = solver.sweep_gz_curve(
                &mesh_art,
                &GzSweepConfig {
                    lcg,
                    tcg,
                    kg,
                    target_vol: disp,
                    heel_min_deg: heel_min,
                    heel_max_deg: heel_max,
                    n_heels,
                },
            )?;
            save_table_files(&table, out.as_deref(), csv.as_deref())?;
            if json_mode {
                emit_json(&json!({
                    "summary": summary,
                    "table_json": out,
                    "csv": csv,
                    "rows": table.rows,
                }))
            } else {
                println!(
                    "Free-Trim GZ Stability ({}) — {} heels [{:.1}..{:.1} deg]:\n  trim0 = {:.3} deg | GM_T0 = {:.5} m | max GZ = {:.5} m @ {:.1} deg | AVS = {:.2} deg | area = {:.5} m*rad",
                    summary.backend,
                    summary.n_heels,
                    heel_min,
                    heel_max,
                    summary.trim0_deg,
                    summary.gm_t0_m,
                    summary.max_gz_m,
                    summary.phi_max_gz_deg,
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
            mesh,
            cg_z,
            n_bands,
            min_scale,
            max_scale,
            smoothness,
            max_iters,
            check_fd,
            out,
        } => {
            let mesh_art = load_mesh_or_cad(&mesh)?;
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HydrostaticsSolver::new(&rt)?;
            let cfg = HydroOptConfig {
                cg_z,
                n_bands,
                min_beam_scale: min_scale,
                max_beam_scale: max_scale,
                smoothness_weight: smoothness,
                check_fd,
                lbfgs: LbfgsConfig {
                    max_iters,
                    ..LbfgsConfig::default()
                },
            };
            let (opt_mesh, report) = solver.optimize_mesh_beam_bml(&mesh_art, &cfg)?;
            if let Some(p) = &out {
                opt_mesh.write_binary_stl(p)?;
            }
            if json_mode {
                emit_json(&json!({
                    "report": report,
                    "optimized_mesh": out,
                }))
            } else {
                println!(
                    "@grad L-BFGS-B Mesh Beam Optimization ({}, {} iters):",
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
            } else if s.ends_with(".foil.json") {
                let spec = FoilWingSpec::load_json(&path)?;
                json!({
                    "kind": "foil_wing",
                    "name": spec.name,
                    "nc": spec.nc,
                    "n_stations": spec.y_stat.len(),
                    "span_m": spec.y_stat.last().unwrap_or(&0.0) - spec.y_stat.first().unwrap_or(&0.0),
                })
            } else if s.ends_with(".prop.json") {
                let spec = PropSpec::load_json(&path)?;
                json!({
                    "kind": "prop_spec",
                    "name": spec.name,
                    "diam_m": spec.diam_m,
                    "z_blades": spec.z_blades,
                    "n_stations": spec.r_nodes.len(),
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
            } else if s.ends_with(".field.json") {
                let vf = VolumeFieldArtifact::read_laminate(&path)?;
                let dims = vf.dims();
                json!({
                    "kind": "volume_field",
                    "name": vf.name,
                    "dims": dims,
                    "x_range": [vf.xs.first(), vf.xs.last()],
                    "y_range": [vf.ys.first(), vf.ys.last()],
                    "z_range": [vf.zs.first(), vf.zs.last()],
                    "scalars": vf.scalars.keys().collect::<Vec<_>>(),
                    "vectors": vf.vectors.keys().collect::<Vec<_>>(),
                })
            } else if s.ends_with(".wave.json") {
                let wf = WaveFieldArtifact::read_laminate(&path)?;
                let (min_eta, max_eta, max_abs_eta) = wf.min_max();
                json!({
                    "kind": "wave_field",
                    "name": wf.name,
                    "nx": wf.nx,
                    "ny": wf.ny,
                    "origin": wf.origin,
                    "spacing": wf.spacing,
                    "sym_y": wf.sym_y,
                    "min_eta_m": min_eta,
                    "max_eta_m": max_eta,
                    "max_abs_eta_m": max_abs_eta,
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
            wave,
            mode,
            show_lines,
            no_water,
            azimuth,
            elevation,
            wave_amp_scale,
            id,
            title,
            focus,
        } => {
            let loaded = SdfBrickArtifact::read_laminate(&brick)?;
            let wf = match &wave {
                Some(wp) => Some(WaveFieldArtifact::read_laminate(wp)?),
                None => None,
            };
            let parsed_mode: SdfRenderMode = mode.parse()?;
            let opts = SdfViewOptions {
                mode: parsed_mode.as_i32(),
                show_water: !no_water,
                show_lines,
                azimuth_deg: azimuth,
                elevation_deg: elevation,
                wave_amp_scale,
                ..SdfViewOptions::default()
            };
            let base = SdfBrickArtifact::resolve_base_path(&brick);
            let json_file = PathBuf::from(format!("{}.json", base.to_string_lossy()));
            let abs_json = abs_path(&json_file)?;
            let res = client.open_sdf_brick_view(
                Path::new(&abs_json),
                &loaded.meta,
                wf.as_ref(),
                &opts,
                id.as_deref(),
                title.as_deref(),
                focus,
            )?;
            if json_mode {
                emit_json(&res)
            } else {
                println!("Opened 3D SDFBrick view in Lam Studio: {res}");
                Ok(())
            }
        }

        ViewCmd::Play {
            brick,
            waves_dir,
            fps,
            loops,
            mode,
            show_lines,
            azimuth,
            elevation,
            wave_amp_scale,
            z_ref,
            id,
            title,
            focus,
        } => {
            let loaded = SdfBrickArtifact::read_laminate(&brick)?;
            let parsed_mode: SdfRenderMode = mode.parse()?;
            let discovered = discover_sequence_frames(&waves_dir)?;
            let mut frames: Vec<(usize, f64, [f64; 3], f64, Option<WaveFieldArtifact>)> =
                Vec::with_capacity(discovered.len());
            let mut global_max_amp = 0.0f64;
            for f in &discovered {
                let wf = if let Some(wp) = &f.wave_json {
                    let w = WaveFieldArtifact::read_laminate(wp)?;
                    global_max_amp = global_max_amp.max(w.max_abs_eta() as f64);
                    Some(w)
                } else if (!f.from_manifest || z_ref.is_some())
                    && let Some(fp) = &f.field_json
                {
                    let vf = VolumeFieldArtifact::read_laminate(fp)?;
                    if has_air_water_interface(&vf) {
                        let w = vf.extract_wave_field(z_ref.unwrap_or(f.z_ref), false)?;
                        global_max_amp = global_max_amp.max(w.max_abs_eta() as f64);
                        Some(w)
                    } else {
                        None
                    }
                } else {
                    None
                };
                frames.push((f.step, f.t_s, f.cg, f.pitch_rad, wf));
            }
            if frames.is_empty() {
                return Err(format!(
                    "no playable frames found in {}",
                    waves_dir.display()
                ));
            }
            let wave_max_amp_ref = (global_max_amp > 1.0e-6).then_some(global_max_amp);
            let base = SdfBrickArtifact::resolve_base_path(&brick);
            let json_file = PathBuf::from(format!("{}.json", base.to_string_lossy()));
            let abs_json = abs_path(&json_file)?;
            let first = &frames[0];
            let opts = SdfViewOptions {
                mode: parsed_mode.as_i32(),
                show_water: first.4.is_some(),
                show_lines,
                azimuth_deg: azimuth,
                elevation_deg: elevation,
                wave_amp_scale,
                wave_max_amp_ref,
                cg: first.2,
                pitch_rad: first.3,
            };
            let win_id_default = id.as_deref().unwrap_or("lamx_play");
            let eff_fps = fps.clamp(1, 120);
            let frame_dur = Duration::from_secs_f64(1.0 / (eff_fps as f64));
            let open_tick = Instant::now();
            let mut handle = client.open_sdf_brick_view_handle(
                Path::new(&abs_json),
                &loaded.meta,
                first.4.as_ref(),
                &opts,
                Some(win_id_default),
                title.as_deref(),
                focus,
            )?;
            if frames.len() > 1 || loops != 1 {
                let elapsed = open_tick.elapsed();
                if elapsed < frame_dur {
                    std::thread::sleep(frame_dur - elapsed);
                }
            }

            let mut total_updates = 1usize;
            let mut loop_idx = 0usize;
            loop {
                let start_i = if loop_idx == 0 { 1 } else { 0 };
                for f in &frames[start_i..] {
                    let tick = Instant::now();
                    client.update_sdf_view_frame(
                        &mut handle,
                        f.4.as_ref(),
                        f.2,
                        f.3,
                        wave_max_amp_ref,
                        wave_amp_scale,
                    )?;
                    total_updates += 1;
                    let elapsed = tick.elapsed();
                    if elapsed < frame_dur {
                        std::thread::sleep(frame_dur - elapsed);
                    }
                }
                loop_idx += 1;
                if loops > 0 && loop_idx >= loops {
                    break;
                }
            }
            let payload = json!({
                "window_id": handle.window_id,
                "frames_in_sequence": frames.len(),
                "loops_completed": loop_idx,
                "total_frames_streamed": total_updates,
                "fps": eff_fps,
            });
            if json_mode {
                emit_json(&payload)
            } else {
                println!(
                    "Streamed {} frames ({} loop(s) @ {} fps) to Lam Studio window `{}`",
                    total_updates, loop_idx, eff_fps, handle.window_id
                );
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

pub(crate) fn resolve_prop_spec(
    preset: Option<&str>,
    spec_path: Option<&Path>,
    diam_m: f64,
    z_blades: usize,
) -> Result<PropSpec, String> {
    match (preset, spec_path) {
        (Some(_), Some(_)) => Err("specify either `preset` or `spec`, not both".to_string()),
        (None, Some(p)) => PropSpec::load_json(p),
        (Some(name), None) => match name {
            "vp1304" => Ok(PropSpec::vp1304_like(diam_m)),
            "guide-3b" | "guide" => Ok(PropSpec::guide_3blade_coarse()),
            "wageningen" | "b-series" => Ok(PropSpec::wageningen_b_like(diam_m, z_blades, 1.05)),
            other => Err(format!(
                "unknown propeller preset `{other}` (expected `vp1304`, `guide-3b`, or `wageningen`)"
            )),
        },
        (None, None) => Ok(PropSpec::vp1304_like(diam_m)),
    }
}

fn parse_csv_f64(s: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for tok in s.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v: f64 = t
            .parse()
            .map_err(|e| format!("invalid float `{t}` in `{s}`: {e}"))?;
        out.push(v);
    }
    if out.is_empty() {
        return Err("expected at least one numeric value".to_string());
    }
    Ok(out)
}

fn run_hullwave(backend: BackendArg, json_mode: bool, cmd: HullwaveCmd) -> Result<(), String> {
    match cmd {
        HullwaveCmd::Seakeeping {
            brick,
            mesh,
            speed,
            wave_amp,
            wave_len,
            heading_deg,
            dof_mask,
            mass,
            cells_per_len,
            nz,
            depth,
            steps,
            avg_start_step,
            dt,
            t_fade,
            speed_ramp_t,
            omega_moor,
            demihull_offset,
            transom_mode,
            roll_damp_lin,
            roll_damp_quad,
            hs,
            tp,
            gamma,
            spread_s,
            sea_components,
            sea_seed,
            z_cg,
            tank_width,
            upwind,
            trace_out,
            frame_every,
            tfoil_spec,
            yaw180,
            grad,
            out,
            csv,
        } => {
            if !wave_amp.is_finite() || wave_amp < 0.0 {
                return Err(format!("`--wave-amp` must be non-negative and finite, got {wave_amp}"));
            }
            let tmode: TransomMode = transom_mode.parse()?;
            if !speed_ramp_t.is_finite() || speed_ramp_t < 0.0 {
                return Err(format!(
                    "`--speed-ramp-t` must be finite and >= 0 (got {speed_ramp_t})"
                ));
            }
            if grad {
                if speed_ramp_t > 0.0 {
                    return Err(
                        "`--speed-ramp-t` is only supported in the forward coupled solver (not with `--grad`)"
                            .to_string(),
                    );
                }
                if out.is_some() || csv.is_some() {
                    return Err(
                        "`--out`/`--csv` timeseries export uses step-by-step rollout and is incompatible with `--grad`"
                            .to_string(),
                    );
                }
                if mesh.is_some() {
                    return Err(
                        "`--mesh` M6 surface WLS is only supported on the forward coupled solver (omit `--grad`)"
                            .to_string(),
                    );
                }
                if tmode != TransomMode::Auto {
                    return Err(
                        "`--transom-mode` is only supported on the forward coupled solver (omit `--grad`)"
                            .to_string(),
                    );
                }
                if !roll_damp_lin.is_finite()
                    || !roll_damp_quad.is_finite()
                    || roll_damp_lin != 0.0
                    || roll_damp_quad != 0.0
                {
                    return Err(
                        "`--roll-damp-lin` / `--roll-damp-quad` are only supported on the forward coupled solver (omit `--grad`)"
                            .to_string(),
                    );
                }
                if yaw180 {
                    return Err(
                        "`--yaw180` is only supported on the forward coupled solver (omit `--grad`)"
                            .to_string(),
                    );
                }
            }
            let art = SdfBrickArtifact::read_laminate(&brick)?;
            let mut tank = TankGridSpec::auto_for_brick_with_offset(
                &art,
                cells_per_len,
                nz,
                depth,
                demihull_offset,
            );
            if !grad && (dof_mask & (1 | 2 | 32)) != 0 {
                tank.expand_for_horizontal_6dof(&art, tank_width);
            } else if let Some(min_w) = tank_width {
                let sponge_y = (0.18 * min_w).clamp(0.8, 1.8);
                tank.widen_y(min_w, sponge_y);
            } else if (heading_deg.abs() - 180.0).abs() > 1.0 || spread_s.is_some() {
                let cur_w = tank.y[tank.y.len() - 1] - tank.y[0];
                tank.widen_y(cur_w, (0.18 * cur_w).clamp(0.6, 1.4));
            }
            let l_brick = ((art.meta.dims[0].saturating_sub(1)) as f64) * art.meta.spacing[0];
            let mut rigid = TdRigidSpec {
                mass_kg: mass.unwrap_or(0.0),
                omega_moor,
                dof_mask,
                demihull_offset,
                pos_lim: [
                    (0.28 * l_brick).max(2.0),
                    (0.28 * l_brick).max(2.0),
                    (0.20 * l_brick).max(1.0),
                ],
                ..TdRigidSpec::default()
            };
            if let Some(zg) = z_cg {
                rigid.cg0[2] = zg;
                rigid.pivot[2] = zg;
            }
            let waves = if let Some(hs_val) = hs {
                if !hs_val.is_finite() || hs_val <= 0.0 {
                    return Err(format!("`--hs` must be positive and finite, got {hs_val}"));
                }
                let sea = synthesize_jonswap_td_waves(&JonswapSeaSpec {
                    hs: hs_val,
                    tp,
                    gamma,
                    beta_deg: heading_deg,
                    h_depth: tank.h_depth,
                    k_comp: sea_components.clamp(4, 64),
                    w_lo_over_wp: 0.72,
                    w_hi_over_wp: 1.65,
                    seed: sea_seed,
                    spread_s,
                    ..JonswapSeaSpec::default()
                })?;
                sea.waves
            } else if wave_amp > 0.0 {
                vec![TdWaveSpec {
                    amp_m: wave_amp,
                    wavelength_m: wave_len,
                    heading_deg,
                    phase_rad: 0.0,
                }]
            } else {
                Vec::new()
            };

            if grad {
                let td_cfg = TdSeakeepingConfig {
                    speed,
                    t_fade,
                    dt,
                    steps,
                    avg_start_step,
                    ..TdSeakeepingConfig::default()
                };
                let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
                let solver = HullwaveTdSolver::new(&rt)?;
                let g = solver.eval_evolve_grad(
                    &tank,
                    &art,
                    &rigid,
                    &waves,
                    &td_cfg,
                    &TdObjectiveWeights::default(),
                )?;
                if json_mode {
                    return emit_json(&g);
                }
                println!(
                    "Hullwave TD Seakeeping + @grad ({}, {}, {} steps): J={:.4}, mean_Rx={:.3} N, rms_heave={:.2} mm, |dJ/dPool|={:.3e}, |dJ/dCoarse|={:.3e}",
                    g.eval.backend,
                    g.eval.precision,
                    g.eval.steps,
                    g.objective,
                    g.eval.mean_surge_resistance_n,
                    g.eval.rms_heave_m * 1000.0,
                    g.d_pool_l2,
                    g.d_coarse_l2
                );
                return Ok(());
            }

            let mesh_art = match &mesh {
                Some(mp) => Some(load_mesh_or_cad(mp)?),
                None => None,
            };
            let vlm_spec: Option<CoupledVlmFoilSpec> = match &tfoil_spec {
                Some(fp) => {
                    let raw = fs::read_to_string(fp)
                        .map_err(|e| format!("failed to read --tfoil-spec {}: {e}", fp.display()))?;
                    let arr: Vec<serde_json::Value> = serde_json::from_str(&raw)
                        .map_err(|e| format!("invalid --tfoil-spec JSON: {e}"))?;
                    let mut specs = Vec::with_capacity(arr.len());
                    for item in &arr {
                        let span = item["span"].as_f64().ok_or("tfoil item missing `span`")?;
                        let chord = item["chord"].as_f64().ok_or("tfoil item missing `chord`")?;
                        let x_center = item["x_center"].as_f64().unwrap_or(0.0);
                        let z_sub = item["z_sub"].as_f64().unwrap_or(-0.5);
                        let alpha_deg = item["alpha_deg"].as_f64().unwrap_or(2.0);
                        let nc = item["nc"].as_u64().unwrap_or(3) as usize;
                        let ns = item["ns"].as_u64().unwrap_or(10) as usize;
                        let nw = item["n_wake_rows"].as_u64().unwrap_or(14) as usize;
                        let mut f = CoupledVlmFoilSpec::rectangular_wing(
                            span, chord, x_center, z_sub, alpha_deg, nc, ns, nw,
                        );
                        if let Some(vi) = item["vlm_iters"].as_u64() {
                            f.vlm_iters = vi as usize;
                        }
                        specs.push(f);
                    }
                    Some(if specs.len() == 1 {
                        specs.into_iter().next().unwrap()
                    } else {
                        CoupledVlmFoilSpec::concat(&specs)?
                    })
                }
                None => None,
            };
            // HullWave's 5-level GMG-PCG grids (10k-45k cells) fit in CPU L2 cache and run
            // 4-12x faster on multi-threaded C99 CPU than Metal per-iteration sync latency
            // under `--backend auto` (explicit `--backend metal` still runs on Metal).
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HullwaveCoupledSolver::new(&rt)?;
            let cpl_cfg = CoupledSeakeepingConfig {
                speed,
                upwind,
                t_fade,
                speed_ramp_t,
                dt,
                steps,
                avg_start_step,
                transom_mode: tmode,
                roll_damp_lin,
                roll_damp_quad,
                yaw180,
                ..CoupledSeakeepingConfig::default()
            };
            let fe = frame_every.max(1);
            let mut trace_frames: Vec<serde_json::Value> = Vec::new();
            let mut trace_eta_raw: Vec<f32> = Vec::new();
            let mut trace_grid_meta: Option<(usize, usize, [f64; 2], [f64; 2])> = None;
            let mut trace_max_abs_eta = 0.0f64;
            let (rep, table) = solver.rollout_with_frame_observer(
                &tank,
                &art,
                mesh_art.as_ref(),
                vlm_spec.as_ref(),
                &rigid,
                &waves,
                &cpl_cfg,
                |_| {},
                |fr: CoupledStepFrame<'_>| {
                    if trace_out.is_none() || (fr.step % fe != 0 && fr.step + 1 != steps) {
                        return;
                    }
                    let (nx_u, ny_u) = (88usize, 72usize);
                    let nx_s = fr.x_nodes.len();
                    let ny_s = fr.y_nodes.len();
                    let (x_lo, x_hi, y_lo, y_hi) = if yaw180 {
                        (
                            -fr.x_nodes[nx_s - 1],
                            -fr.x_nodes[0],
                            -fr.y_nodes[ny_s - 1],
                            -fr.y_nodes[0],
                        )
                    } else {
                        (fr.x_nodes[0], fr.x_nodes[nx_s - 1], fr.y_nodes[0], fr.y_nodes[ny_s - 1])
                    };
                    let dx_u = (x_hi - x_lo) / ((nx_u - 1) as f64);
                    let dy_u = (y_hi - y_lo) / ((ny_u - 1) as f64);
                    trace_grid_meta = Some((nx_u, ny_u, [x_lo, y_lo], [dx_u, dy_u]));
                    let sample_src = |xc: f64, yc: f64| -> f32 {
                        let x_hw = if yaw180 { -xc } else { xc };
                        let y_hw = if yaw180 { -yc } else { yc };
                        let ix = fr
                            .x_nodes
                            .partition_point(|&v| v <= x_hw)
                            .saturating_sub(1)
                            .min(nx_s - 2);
                        let iy = fr
                            .y_nodes
                            .partition_point(|&v| v <= y_hw)
                            .saturating_sub(1)
                            .min(ny_s - 2);
                        let tx = ((x_hw - fr.x_nodes[ix]) / (fr.x_nodes[ix + 1] - fr.x_nodes[ix]).max(1e-12)).clamp(0.0, 1.0);
                        let ty = ((y_hw - fr.y_nodes[iy]) / (fr.y_nodes[iy + 1] - fr.y_nodes[iy]).max(1e-12)).clamp(0.0, 1.0);
                        let e00 = fr.eta[ix * ny_s + iy] as f64;
                        let e10 = fr.eta[(ix + 1) * ny_s + iy] as f64;
                        let e01 = fr.eta[ix * ny_s + iy + 1] as f64;
                        let e11 = fr.eta[(ix + 1) * ny_s + iy + 1] as f64;
                        let v = (e00 * (1.0 - tx) + e10 * tx) * (1.0 - ty)
                            + (e01 * (1.0 - tx) + e11 * tx) * ty;
                        v as f32
                    };
                    for ix in 0..nx_u {
                        let xc = x_lo + (ix as f64) * dx_u;
                        for iy in 0..ny_u {
                            let yc = y_lo + (iy as f64) * dy_u;
                            let val = sample_src(xc, yc);
                            trace_max_abs_eta = trace_max_abs_eta.max((val as f64).abs());
                            trace_eta_raw.push(val);
                        }
                    }
                    // Map rigid displacement and quaternion from HullWave world (+x bow) to canonical (-x bow) when yaw180=true
                    let dcg = [fr.x_g[0] - fr.cg0[0], fr.x_g[1] - fr.cg0[1], fr.x_g[2] - fr.cg0[2]];
                    let (cg_c, q_c, fx_c, fy_c, my_c) = if yaw180 {
                        // Left-multiply by q_z(180) = (0,0,0,1): (-z, -y, x, w), negate to keep w >= 0
                        let q = fr.quat;
                        let qc = [q[3], q[2], -q[1], -q[0]];
                        let qc = if qc[0] < 0.0 { [-qc[0], -qc[1], -qc[2], -qc[3]] } else { qc };
                        ([-dcg[0], -dcg[1], dcg[2]], qc, -fr.f_hydro[0], -fr.f_hydro[1], -fr.f_hydro[4])
                    } else {
                        (dcg, fr.quat, fr.f_hydro[0], fr.f_hydro[1], fr.f_hydro[4])
                    };
                    trace_frames.push(json!({
                        "step": fr.step,
                        "t_s": (fr.t_end * 10000.0).round() / 10000.0,
                        "z_ref": 0.0,
                        "cg": cg_c,
                        "pivot": [0.0, 0.0, 0.0],
                        "quat": q_c,
                        "demihullOffset": demihull_offset,
                        "fx_n": fx_c,
                        "fy_n": fy_c,
                        "fz_n": fr.f_hydro[2],
                        "my_nm": my_c,
                    }));
                },
            )?;
            if let Some(stem) = &trace_out {
                let bin_path = PathBuf::from(format!("{}.waves.bin", stem.display()));
                let json_path = PathBuf::from(format!("{}.6dof.json", stem.display()));
                if let Some(parent) = bin_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                let bytes: Vec<u8> = trace_eta_raw.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(&bin_path, bytes).map_err(|e| e.to_string())?;
                let (nx_u, ny_u, orig_u, sp_u) = trace_grid_meta.unwrap_or((1, 1, [0.0, 0.0], [1.0, 1.0]));
                let bin_name = bin_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("trace.waves.bin");
                let trace_doc = json!({
                    "format": "laminate_6dof_trace_v1",
                    "name": format!("HullWave 6-DOF Seakeeping ({})", brick.display()),
                    "brick": brick.display().to_string(),
                    "pivot": [0.0, 0.0, 0.0],
                    "demihullOffset": demihull_offset,
                    "waveGrid": {
                        "nx": nx_u,
                        "ny": ny_u,
                        "origin": orig_u,
                        "spacing": sp_u,
                        "symY": false,
                        "maxAbsEta": trace_max_abs_eta,
                        "wavesBin": bin_name,
                    },
                    "frames": trace_frames,
                });
                std::fs::write(
                    &json_path,
                    serde_json::to_string_pretty(&trace_doc).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
            }
            save_table_files(&table, out.as_deref(), csv.as_deref())?;
            if json_mode {
                if out.is_some() || csv.is_some() {
                    return emit_json(&json!({
                        "result": rep,
                        "timeseries_json": out,
                        "csv": csv,
                    }));
                }
                return emit_json(&rep);
            }
            let res = &rep.result;
            let d = &rep.diagnostics;
            println!(
                "Hullwave 6-DOF Seakeeping ({}, {}, {} steps): mean_Rx={:.3} N, rms_heave={:.2} mm, rms_pitch={:.3} deg, rms_az={:.3} m/s^2 [solves={}]",
                res.backend,
                d.solver,
                res.steps,
                res.mean_surge_resistance_n,
                res.rms_heave_m * 1000.0,
                res.rms_pitch_deg,
                res.rms_az_mps2,
                d.n_solves
            );
            Ok(())
        }

        HullwaveCmd::Steady {
            brick,
            mesh,
            speed,
            free_2dof,
            mass,
            cells_per_len,
            nz,
            depth,
            wetted_area,
            form_factor,
            length,
            demihull_offset,
            transom_mode,
            yaw180,
            wave_out,
            grad,
        } => {
            let tmode: TransomMode = transom_mode.parse()?;
            if grad {
                if mesh.is_some() {
                    return Err("`--mesh` M6 surface WLS is only supported on the forward solver (omit `--grad`)".to_string());
                }
                if tmode != TransomMode::Auto {
                    return Err("`--transom-mode` is only supported on the forward solver (omit `--grad`)".to_string());
                }
                if !form_factor.is_finite() || (form_factor - 1.0).abs() > 1.0e-12 {
                    return Err("`--form-factor` is only supported on the forward solver (omit `--grad`)".to_string());
                }
            }
            let art = SdfBrickArtifact::read_laminate(&brick)?;
            let tank = TankGridSpec::auto_for_brick_with_offset(
                &art,
                cells_per_len,
                nz,
                depth,
                demihull_offset,
            );
            let steady_cfg = SteadyWaveConfig {
                speed,
                free_2dof,
                mass_kg: mass,
                wetted_area_m2: wetted_area,
                waterline_length_m: length,
                pose: HullPoseSpec {
                    demihull_offset,
                    yaw180,
                    ..HullPoseSpec::default()
                },
                ..SteadyWaveConfig::default()
            };
            if grad {
                let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
                let solver = HullwaveGradSolver::new(&rt)?;
                let g = solver.eval_steady_vjp(&tank, &art, &steady_cfg)?;
                let wave_json = if let Some(wp) = &wave_out {
                    let (_, field) = solver.eval_steady_with_fields(&tank, &art, &steady_cfg)?;
                    let wf = field.to_wave_field_artifact()?;
                    Some(wf.write_laminate(wp)?)
                } else {
                    None
                };
                let coarse_l2: f64 = g.d_coarse.iter().map(|v| v * v).sum::<f64>().sqrt();
                let pool_l2: f64 = g.d_pool.iter().map(|v| v * v).sum::<f64>().sqrt();
                let payload = json!({
                    "result": g.primal,
                    "d_cg": g.d_cg,
                    "d_mass": g.d_mass,
                    "d_coarse_l2": coarse_l2,
                    "d_pool_l2": pool_l2,
                    "wave_json": wave_json,
                });
                if json_mode {
                    emit_json(&payload)
                } else {
                    println!(
                        "Hullwave Steady + @grad ({}) @ U={:.2} m/s (Fn={:.3}): Rw={:.3} N, Rt={:.3} N, sinkage={:.2} mm, trim={:.3} deg, |dJ/dCoarse|={:.3e}",
                        g.primal.backend,
                        g.primal.speed_mps,
                        g.primal.froude_number,
                        g.primal.wave_drag_n,
                        g.primal.total_drag_n,
                        g.primal.sinkage_m * 1000.0,
                        g.primal.trim_deg,
                        coarse_l2
                    );
                    Ok(())
                }
            } else {
                let mesh_art = match &mesh {
                    Some(mp) => Some(load_mesh_or_cad(mp)?),
                    None => None,
                };
                let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
                let solver = HullwaveForwardSolver::new(&rt)?;
                let fwd_cfg = ForwardSteadyConfig {
                    steady: steady_cfg,
                    transom_mode: tmode,
                    form_factor_1pk: form_factor,
                    ..ForwardSteadyConfig::default()
                };
                let (rep, field) =
                    solver.eval_steady_with_fields(&tank, &art, mesh_art.as_ref(), &fwd_cfg)?;
                let wave_json = if let Some(wp) = &wave_out {
                    let wf = field.to_wave_field_artifact()?;
                    Some(wf.write_laminate(wp)?)
                } else {
                    None
                };
                if json_mode {
                    let mut v = serde_json::to_value(&rep).map_err(|e| e.to_string())?;
                    if let Some(wj) = wave_json
                        && let Some(obj) = v.as_object_mut()
                    {
                        obj.insert("wave_json".to_string(), json!(wj));
                    }
                    emit_json(&v)
                } else {
                    let res = &rep.result;
                    let d = &rep.diagnostics;
                    println!(
                        "Hullwave Steady ({}, {}) @ U={:.2} m/s (Fn={:.3}): Rw={:.3} N, Rf={:.3} N, Rt={:.3} N, sinkage={:.2} mm, trim={:.3} deg [iters={}, rms={:.2e} m]",
                        res.backend,
                        d.solver,
                        res.speed_mps,
                        res.froude_number,
                        res.wave_drag_n,
                        res.friction_drag_n,
                        res.total_drag_n,
                        res.sinkage_m * 1000.0,
                        res.trim_deg,
                        d.total_iters,
                        d.rms_m
                    );
                    if d.used_surface_wls {
                        println!(
                            "  M6 WLS surface: wet_tris={} (wls_ok={}), transom_dry_frac={:.2}",
                            d.n_wet_tris, d.n_wls_ok, d.transom_dry_frac
                        );
                    }
                    if let Some(wj) = wave_json {
                        println!("  Wave field: {}", wj.display());
                    }
                    Ok(())
                }
            }
        }

        HullwaveCmd::Polar {
            brick,
            mesh,
            speeds,
            free_2dof,
            mass,
            cells_per_len,
            nz,
            depth,
            wetted_area,
            form_factor,
            length,
            demihull_offset,
            transom_mode,
            yaw180,
            out,
            csv,
        } => {
            let tmode: TransomMode = transom_mode.parse()?;
            let mesh_art = match &mesh {
                Some(mp) => Some(load_mesh_or_cad(mp)?),
                None => None,
            };
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HullwaveForwardSolver::new(&rt)?;
            let art = SdfBrickArtifact::read_laminate(&brick)?;
            let tank = TankGridSpec::auto_for_brick_with_offset(
                &art,
                cells_per_len,
                nz,
                depth,
                demihull_offset,
            );
            let spd_vec = parse_csv_f64(&speeds)?;
            let (summary, table) = solver.sweep_speed_polar(
                &tank,
                &art,
                mesh_art.as_ref(),
                &ForwardPolarConfig {
                    speeds: spd_vec,
                    base: ForwardSteadyConfig {
                        steady: SteadyWaveConfig {
                            free_2dof,
                            mass_kg: mass,
                            wetted_area_m2: wetted_area,
                            waterline_length_m: length,
                            pose: HullPoseSpec {
                                demihull_offset,
                                yaw180,
                                ..HullPoseSpec::default()
                            },
                            ..SteadyWaveConfig::default()
                        },
                        transom_mode: tmode,
                        form_factor_1pk: form_factor,
                        ..ForwardSteadyConfig::default()
                    },
                },
            )?;
            save_table_files(&table, out.as_deref(), csv.as_deref())?;
            if json_mode {
                emit_json(&json!({
                    "summary": summary,
                    "table_json": out,
                    "csv": csv,
                    "rows": table.rows,
                }))
            } else {
                println!(
                    "Hullwave Resistance Polar ({}) — {} speeds, peak Rw={:.3} N, max Rt={:.3} N, max P_E={:.1} W",
                    summary.backend,
                    summary.n_speeds,
                    summary.peak_wave_drag_n,
                    summary.max_total_drag_n,
                    summary.max_eff_power_w
                );
                Ok(())
            }
        }

        HullwaveCmd::Opt {
            brick,
            speed,
            free_2dof,
            mass,
            cells_per_len,
            nz,
            depth,
            wetted_area,
            length,
            max_morph,
            reg_weight,
            max_iters,
            check_fd,
            yaw180,
            bulb,
            transom_x,
            speeds,
            speed_weights,
            out,
            live_serve,
        } => {
            let art = SdfBrickArtifact::read_laminate(&brick)?;
            let tank = TankGridSpec::auto_for_brick(&art, cells_per_len, nz, depth);
            let mut pose = HullPoseSpec::default();
            pose.yaw180 = yaw180;
            let opt_cfg = HullWaveOptConfig {
                steady: SteadyWaveConfig {
                    speed,
                    free_2dof,
                    mass_kg: mass,
                    wetted_area_m2: wetted_area,
                    waterline_length_m: length,
                    pose,
                    ..SteadyWaveConfig::default()
                },
                max_morph_m: max_morph,
                reg_weight,
                check_fd,
                bulb,
                transom_cfg: transom_x.map(|xt| [xt, 0.35, 0.12]),
                visc_cfg: None,
                speeds,
                speed_weights,
                lbfgs: LbfgsConfig {
                    max_iters,
                    ..LbfgsConfig::default()
                },
            };
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HullwaveGradSolver::new(&rt)?;
            let speed_label = if opt_cfg.speeds.is_empty() {
                format!("U={speed:.2} m/s")
            } else {
                let s: Vec<String> = opt_cfg.speeds.iter().map(|u| format!("{u:.1}")).collect();
                format!("U=[{}] m/s", s.join(","))
            };
            let live = live_serve.maybe_start(
                format!("hullwave opt @ {speed_label}"),
                backend,
                json_mode,
            )?;
            let opt_res = if let Some(ref ls) = live {
                ls.set_status("running", "HullWave @grad optimization", 0, None);
                ls.set_brick("baseline", art.clone(), None);
                let mut hist_rows: Vec<Vec<f64>> = Vec::new();
                solver.optimize_hull_shape_with_progress(&tank, &art, &opt_cfg, |prog| {
                    if prog.eval_idx == 0 {
                        ls.set_brick(
                            "baseline",
                            prog.brick.clone(),
                            Some((prog.d_pool.clone(), prog.d_coarse.clone())),
                        );
                    }
                    ls.set_brick(
                        "optimized",
                        prog.brick,
                        Some((prog.d_pool, prog.d_coarse)),
                    );
                    hist_rows.push(vec![
                        prog.eval_idx as f64,
                        prog.objective,
                        prog.wave_drag_n,
                        prog.total_drag_n,
                        prog.sinkage_m,
                        prog.trim_deg,
                    ]);
                    ls.set_table(
                        "hullwave_opt.table.json",
                        TableArtifact {
                            title: format!("@grad HullWave Optimization (U={speed:.2} m/s)"),
                            columns: vec![
                                "eval".to_string(),
                                "objective".to_string(),
                                "wave_drag_n".to_string(),
                                "total_drag_n".to_string(),
                                "sinkage_m".to_string(),
                                "trim_deg".to_string(),
                            ],
                            units: vec![
                                "-".to_string(),
                                "N".to_string(),
                                "N".to_string(),
                                "N".to_string(),
                                "m".to_string(),
                                "deg".to_string(),
                            ],
                            rows: hist_rows.clone(),
                            summary: std::collections::BTreeMap::new(),
                        },
                    );
                    ls.set_status(
                        "running",
                        format!("Eval {} · Rw={:.3} N", prog.eval_idx, prog.wave_drag_n),
                        prog.eval_idx,
                        None,
                    );
                    Ok(())
                })
            } else {
                solver.optimize_hull_shape(&tank, &art, &opt_cfg)
            };
            let (opt_brick, report) = match opt_res {
                Ok(v) => v,
                Err(e) => {
                    if let Some(ls) = live {
                        ls.finish_err(&e);
                    }
                    return Err(e);
                }
            };
            let brick_json = match &out {
                Some(p) => Some(opt_brick.write_laminate(p)?),
                None => None,
            };
            let out_res = if json_mode {
                emit_json(&json!({
                    "report": report,
                    "optimized_brick": brick_json,
                }))
            } else {
                println!(
                    "@grad HullWave SDF Shape Opt ({}, 2-DOF={}) @ U={:.2} m/s: Rw {:.3} -> {:.3} N ({:+.2}%), modes=[{:+.4}, {:+.4}, {:+.4}] m",
                    report.backend,
                    report.free_2dof,
                    report.speed_mps,
                    report.initial_wave_drag_n,
                    report.optimized_wave_drag_n,
                    report.wave_drag_reduction_pct,
                    report.mode_coeffs_m[0],
                    report.mode_coeffs_m[1],
                    report.mode_coeffs_m[2]
                );
                Ok(())
            };
            if let Some(ls) = live {
                ls.finish(format!(
                    "HullWave opt complete ({:+.2}% Rw)",
                    report.wave_drag_reduction_pct
                ));
            }
            out_res
        }
    }
}

fn run_foil(backend: BackendArg, json_mode: bool, cmd: FoilCmd) -> Result<(), String> {
    let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
    let solver = FoilVlmSolver::new(&rt)?;
    match cmd {
        FoilCmd::Eval {
            preset,
            spec,
            span,
            chord,
            twist_deg,
            camber,
            depth,
            speed,
            alpha_deg,
            ns,
            nc,
            image_mode,
            x_ref,
        } => {
            let flow = FoilFlowConfig {
                u_inf: speed,
                alpha_deg,
                image_mode,
                x_ref,
                ..FoilFlowConfig::default()
            };
            if spec.is_some() && preset.is_some() {
                return Err("pass either `--spec` or `--preset`, not both".to_string());
            }
            if preset.as_deref() == Some("t-foil") {
                let sys = FoilSystemSpec::t_foil(
                    span,
                    chord,
                    0.45 * span,
                    0.6 * chord,
                    0.85 * span,
                    depth,
                );
                let m = solver.eval_multifoil(&sys, &flow)?;
                if json_mode {
                    return emit_json(&m);
                }
                println!(
                    "Multi-Surface T-Foil ({}) @ U={:.2} m/s, alpha={:.2} deg: L={:.2} N, Di={:.2} N, Dv={:.2} N, L/D={:.2}, dMy/da={:.1} N*m/rad",
                    m.backend, flow.u_inf, m.alpha_deg, m.lift_n, m.drag_i_n, m.drag_v_n, m.l_over_d, m.d_my_d_alpha_nm_rad
                );
                return Ok(());
            }
            let wing = if let Some(p) = spec {
                FoilWingSpec::load_json(&p)?
            } else {
                match preset.as_deref() {
                    None | Some("rectangular") => FoilWingSpec::rectangular(
                        span,
                        chord,
                        twist_deg.to_radians(),
                        camber,
                        depth,
                        ns,
                        nc,
                    ),
                    Some("tapered") => FoilWingSpec::tapered(
                        span,
                        1.25 * chord,
                        0.75 * chord,
                        twist_deg.to_radians(),
                        camber,
                        0.05 * span,
                        depth,
                        ns,
                        nc,
                    ),
                    Some(other) => {
                        return Err(format!(
                            "unknown foil preset `{other}` (expected `rectangular`, `tapered`, or `t-foil`)"
                        ));
                    }
                }
            };
            if flow.alpha_deg.abs() > 1e-12 || flow.beta_deg.abs() > 1e-12 {
                let sys = FoilSystemSpec::from_wing(&wing, 0.12)?;
                let m = solver.eval_multifoil(&sys, &flow)?;
                if json_mode {
                    emit_json(&m)
                } else {
                    println!(
                        "Hydrofoil Wing `{}` ({}) @ U={:.2} m/s, alpha={:.2} deg: L={:.3} N, Di={:.3} N, Dv={:.3} N, L/D={:.2}, M_root={:.2} N*m",
                        wing.name, m.backend, flow.u_inf, m.alpha_deg, m.lift_n, m.drag_i_n, m.drag_v_n, m.l_over_d, m.m_root_nm
                    );
                    Ok(())
                }
            } else {
                let m = solver.eval_wing(&wing, &flow)?;
                if json_mode {
                    emit_json(&m)
                } else {
                    println!(
                        "Hydrofoil Wing `{}` ({}) @ U={:.2} m/s: L={:.3} N (CL={:.3}), Di={:.3} N, L/Di={:.1}, M_root={:.2} N*m",
                        wing.name, m.backend, flow.u_inf, m.lift_n, m.cl, m.drag_i_n, m.l_over_d_i, m.m_root_nm
                    );
                    Ok(())
                }
            }
        }

        FoilCmd::Opt {
            spec,
            span,
            chord,
            depth,
            speed,
            target_lift,
            ns,
            nc,
            max_iters,
            check_fd,
            out,
        } => {
            let wing = if let Some(p) = spec {
                FoilWingSpec::load_json(&p)?
            } else {
                FoilWingSpec::rectangular(span, chord, 0.05, 0.0, depth, ns, nc)
            };
            let flow = FoilFlowConfig {
                u_inf: speed,
                ..FoilFlowConfig::default()
            };
            let (opt_wing, report) = solver.optimize_wing_twist(
                &wing,
                &flow,
                &FoilOptConfig {
                    target_lift_n: target_lift,
                    min_twist_deg: -4.0,
                    max_twist_deg: 10.0,
                    lift_penalty_weight: 2000.0,
                    smoothness_weight: 0.5,
                    check_fd,
                    lbfgs: LbfgsConfig {
                        max_iters,
                        ..LbfgsConfig::default()
                    },
                },
            )?;
            if let Some(p) = &out {
                opt_wing.save_json(p)?;
            }
            if json_mode {
                emit_json(&json!({ "report": report, "optimized_wing": out }))
            } else {
                println!(
                    "@grad Hydrofoil Twist Optimization ({}) — L={:.2} N (target {:.2} N), Di: {:.3} -> {:.3} N (e={:.3})",
                    report.backend,
                    report.final_lift_n,
                    report.target_lift_n,
                    report.initial_drag_i_n,
                    report.final_drag_i_n,
                    report.span_efficiency_e
                );
                Ok(())
            }
        }

        FoilCmd::Polar {
            preset,
            spec,
            speed,
            alpha_min,
            alpha_max,
            n_alphas,
            x_ref,
            out,
            csv,
        } => {
            let sys = if let Some(p) = spec {
                let w = FoilWingSpec::load_json(&p)?;
                FoilSystemSpec::from_wing(&w, 0.12)?
            } else {
                match preset.as_str() {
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
                u_inf: speed,
                x_ref,
                ..FoilFlowConfig::default()
            };
            let table = solver.sweep_multifoil_polar(&sys, &flow, alpha_min, alpha_max, n_alphas)?;
            save_table_files(&table, out.as_deref(), csv.as_deref())?;
            if json_mode {
                emit_json(&json!({
                    "summary": table.summary,
                    "table_json": out,
                    "csv": csv,
                    "rows": table.rows,
                }))
            } else {
                println!(
                    "Hydrofoil Polar `{}` — {} alphas, max L/D = {:.2} @ {:.2} deg",
                    sys.name,
                    table.rows.len(),
                    table.summary.get("max_l_over_d").copied().unwrap_or(0.0),
                    table.summary.get("best_alpha_deg").copied().unwrap_or(0.0)
                );
                Ok(())
            }
        }
    }
}

fn run_prop(backend: BackendArg, json_mode: bool, cmd: PropCmd) -> Result<(), String> {
    let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
    let solver = PropVlmSolver::new(&rt)?;
    match cmd {
        PropCmd::Eval {
            preset,
            spec,
            diam,
            blades,
            rps,
            j_adv,
            out_spec,
        } => {
            let prop_spec = resolve_prop_spec(preset.as_deref(), spec.as_deref(), diam, blades)?;
            if let Some(p) = &out_spec {
                prop_spec.save_json(p)?;
            }
            let m = solver.eval_open_water(
                &prop_spec,
                &PropEvalConfig {
                    n_rps: rps,
                    j_adv,
                    ..PropEvalConfig::default()
                },
            )?;
            if json_mode {
                emit_json(&m)
            } else {
                println!(
                    "Propeller `{}` ({}) @ J={:.3}, n={:.1} rps: KT={:.4}, 10KQ={:.4}, eta_O={:.4}, T={:.2} N, Q={:.2} N*m",
                    prop_spec.name, m.backend, m.j_adv, rps, m.kt, m.kq10, m.eta_o, m.thrust_n, m.torque_nm
                );
                Ok(())
            }
        }

        PropCmd::Polar {
            preset,
            spec,
            diam,
            blades,
            rps,
            j_min,
            j_max,
            n_points,
            out,
            csv,
        } => {
            let prop_spec = resolve_prop_spec(preset.as_deref(), spec.as_deref(), diam, blades)?;
            let (summary, table) = solver.sweep_open_water_curve(
                &prop_spec,
                &PropPolarConfig {
                    j_min,
                    j_max,
                    n_points,
                    eta_shaft: 0.98,
                    eval: PropEvalConfig {
                        n_rps: rps,
                        ..PropEvalConfig::default()
                    },
                },
            )?;
            save_table_files(&table, out.as_deref(), csv.as_deref())?;
            if json_mode {
                emit_json(&json!({
                    "summary": summary,
                    "table_json": out,
                    "csv": csv,
                    "rows": table.rows,
                }))
            } else {
                println!(
                    "Propeller Open-Water Polar `{}` ({}) — peak eta_O={:.4} @ J={:.3} (AE/A0={:.3})",
                    prop_spec.name, summary.backend, summary.peak_eta_o, summary.best_j, summary.ae_a0
                );
                Ok(())
            }
        }

        PropCmd::Opt {
            preset,
            spec,
            diam,
            blades,
            rps,
            j_adv,
            kt_target,
            vary_camber,
            max_iters,
            check_fd,
            out,
        } => {
            let prop_spec = resolve_prop_spec(preset.as_deref(), spec.as_deref(), diam, blades)?;
            let (opt_spec, report) = solver.optimize_blade_schedules(
                &prop_spec,
                &PropOptConfig {
                    kt_target,
                    eval: PropEvalConfig {
                        n_rps: rps,
                        j_adv,
                        ..PropEvalConfig::default()
                    },
                    kt_penalty: 300.0,
                    cl_weight: 35.0,
                    smoothness_weight: 0.05,
                    vary_camber,
                    check_fd,
                    lbfgs: LbfgsConfig {
                        max_iters,
                        ..LbfgsConfig::default()
                    },
                },
            )?;
            if let Some(p) = &out {
                opt_spec.save_json(p)?;
            }
            if json_mode {
                emit_json(&json!({ "report": report, "optimized_prop": out }))
            } else {
                println!(
                    "@grad Propeller Optimization ({}) — KT: {:.4} -> {:.4} (target {:.4}), eta_O: {:.4} -> {:.4}",
                    report.backend,
                    report.initial_kt,
                    report.final_kt,
                    report.kt_target,
                    report.initial_eta_o,
                    report.final_eta_o
                );
                Ok(())
            }
        }

        PropCmd::Mesh {
            input,
            out,
            diam,
            nu,
            nv,
            te_min_mm,
            single_blade,
        } => {
            let p_in = Path::new(&input);
            let prop_spec = if p_in.is_file() || input.ends_with(".json") {
                PropSpec::load_json(p_in)?
            } else {
                resolve_prop_spec(Some(input.as_str()), None, diam, 5)?
            };
            let mesh = solver.build_blade_mesh(&prop_spec, nu, nv, te_min_mm, !single_blade)?;
            let audit = mesh.audit();
            mesh.write_binary_stl(&out)?;
            if json_mode {
                emit_json(&json!({
                    "stl": out,
                    "prop_name": prop_spec.name,
                    "mesh_audit": audit,
                }))
            } else {
                println!(
                    "Wrote propeller blade mesh {} ({} tris, vol={:.6} m^3, watertight={})",
                    out.display(),
                    audit.triangle_count,
                    audit.enclosed_volume,
                    audit.is_watertight
                );
                Ok(())
            }
        }
    }
}

fn run_self_prop(backend: BackendArg, json_mode: bool, cmd: SelfPropCmd) -> Result<(), String> {
    let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
    let solver = SelfPropulsionSolver::new(&rt)?;
    match cmd {
        SelfPropCmd::Solve {
            polar,
            prop_table,
            diam,
            rho,
            wake_frac,
            thrust_ded,
            eta_r,
            sfc,
            out,
            csv,
        } => {
            let res_tbl = TableArtifact::load_json(&polar)?;
            let speeds = SelfPropulsionSolver::speeds_from_resistance_table(
                &res_tbl,
                wake_frac,
                thrust_ded,
                eta_r,
                sfc,
            )?;
            let curve = if let Some(pt) = &prop_table {
                let pt_art = TableArtifact::load_json(pt)?;
                PropQuadraticCurve::from_prop_table(&pt_art)?
            } else {
                PropQuadraticCurve::wageningen_b4_70(diam, rho)
            };
            let (summary, points, table) = solver.solve_operating_points(&speeds, curve)?;
            save_table_files(&table, out.as_deref(), csv.as_deref())?;
            if json_mode {
                emit_json(&json!({
                    "summary": summary,
                    "operating_points": points,
                    "table_json": out,
                    "csv": csv,
                }))
            } else {
                println!(
                    "ITTC-78 Self-Propulsion ({}) — {} speeds, max={:.1} RPM, max P_B={:.1} W, peak eta_D={:.4}",
                    summary.backend, summary.n_speeds, summary.max_rpm, summary.max_pb_w, summary.peak_eta_d
                );
                Ok(())
            }
        }
    }
}

fn save_table_files(
    table: &TableArtifact,
    out: Option<&Path>,
    csv: Option<&Path>,
) -> Result<(), String> {
    if let Some(p) = out {
        table.save_json(p)?;
    }
    if let Some(p) = csv {
        table.save_csv(p)?;
    }
    Ok(())
}

fn make_video_cfg(
    fps: u32,
    apng: Option<PathBuf>,
    mp4: Option<PathBuf>,
    storyboard: Option<PathBuf>,
    frames_dir: Option<PathBuf>,
) -> VideoOutputConfig {
    VideoOutputConfig {
        fps,
        apng,
        mp4,
        storyboard,
        frames_dir,
        ..VideoOutputConfig::default()
    }
}

fn print_video_and_snapshots(
    video_summary: Option<&lam_render::VideoSequenceSummary>,
    snap_summary: Option<&sequence::SnapshotDirSummary>,
) {
    if let Some(vs) = video_summary {
        println!(
            "  Video: {} frames ({}x{} @ {} fps) apng={:?} mp4={:?} storyboard={:?}",
            vs.frame_count, vs.width, vs.height, vs.fps, vs.apng, vs.mp4, vs.storyboard
        );
    }
    if let Some(ss) = snap_summary {
        println!("  Snapshots: {} frames -> {}", ss.frame_count, ss.manifest);
    }
}

fn emit_json<T: serde::Serialize>(val: &T) -> Result<(), String> {
    let txt = serde_json::to_string_pretty(val).map_err(|e| e.to_string())?;
    println!("{txt}");
    Ok(())
}

pub(crate) fn vbs_hull_length(vbs: &VbsHullSpec) -> f64 {
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    for c in &vbs.constraints {
        if c.target[0].is_finite() {
            xmin = xmin.min(c.target[0]);
            xmax = xmax.max(c.target[0]);
        }
    }
    if xmax > xmin {
        xmax - xmin
    } else {
        4.0
    }
}

pub(crate) fn vbs_hull_beam(vbs: &VbsHullSpec) -> f64 {
    let mut y_max = 0.0f64;
    for c in &vbs.constraints {
        if c.target[1].is_finite() {
            y_max = y_max.max(c.target[1].abs());
        }
    }
    if y_max > 1.0e-3 {
        2.0 * y_max
    } else {
        0.8
    }
}

pub(crate) fn resolve_strip_vessel(
    preset: Option<&str>,
    stations_path: Option<&Path>,
    zwl: f64,
    rho: Option<f64>,
    kg: Option<f64>,
    chine: f64,
) -> Result<StripVesselSpec, String> {
    match (preset, stations_path) {
        (Some(_), Some(_)) => Err("specify either `preset` or `stations`, not both".to_string()),
        (None, Some(p)) => {
            let st = StationsSpec::load_json(p)?;
            StripVesselSpec::from_stations_spec(&st, zwl, rho.unwrap_or(1025.0), kg, chine, false)
        }
        (opt_name, None) => {
            let mut v = match opt_name.unwrap_or("journee-iv") {
                "wigley" => StripVesselSpec::wigley(3.0, 0.60, 0.1875, 32),
                "journee-iv" | "journee_iv" | "journee" => StripVesselSpec::journee_iv(32),
                "s175" | "s175-container" => StripVesselSpec::s175_container(24),
                other => {
                    return Err(format!(
                        "unknown strip vessel preset `{other}` (expected `wigley`, `journee-iv`, or `s175`)"
                    ));
                }
            };
            if let Some(rho_override) = rho {
                v.rho = rho_override;
            }
            if chine != 0.0 {
                v.chine_factor = chine;
            }
            if let Some(kg_override) = kg {
                v.kg_m = kg_override;
            }
            Ok(v)
        }
    }
}

fn run_seakeeping(backend: BackendArg, json_mode: bool, cmd: SeakeepingCmd) -> Result<(), String> {
    match cmd {
        SeakeepingCmd::Rao {
            preset,
            stations,
            zwl,
            rho,
            kg,
            chine,
            speed,
            headings,
            lam_min,
            lam_max,
            n_freqs,
            depth,
            omega_moor,
            out,
            csv,
        } => {
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = StripSeakeepingSolver::new(&rt)?;
            let vessel = resolve_strip_vessel(
                preset.as_deref(),
                stations.as_deref(),
                zwl,
                rho,
                kg,
                chine,
            )?;
            let hd_vec = parse_csv_f64(&headings)?;
            let (summary, table) = solver.eval_rao_polar(
                &vessel,
                &StripPolarConfig {
                    speed_mps: speed,
                    headings_deg: hd_vec,
                    lambda_over_l_min: lam_min,
                    lambda_over_l_max: lam_max,
                    n_freqs,
                    depth_m: depth,
                    omega_moor,
                },
            )?;
            save_table_files(&table, out.as_deref(), csv.as_deref())?;
            if json_mode {
                emit_json(&json!({
                    "summary": summary,
                    "table_json": out,
                    "csv": csv,
                    "rows": table.rows,
                }))
            } else {
                println!(
                    "6-DOF Strip RAO Polar `{}` ({}) — {} queries @ U={:.2} m/s (Fn={:.3}): peak heave={:.3}, roll={:.3}, pitch={:.3}, sigma_aw={:.3}",
                    vessel.name,
                    summary.backend,
                    summary.n_queries,
                    summary.speed_mps,
                    summary.froude_number,
                    summary.peak_heave_rao,
                    summary.peak_roll_rao,
                    summary.peak_pitch_rao,
                    summary.peak_sigma_aw_x
                );
                Ok(())
            }
        }

        SeakeepingCmd::Irregular {
            preset,
            stations,
            zwl,
            rho,
            kg,
            chine,
            hs,
            tp,
            gamma,
            heading_deg,
            spread_s,
            speed,
            depth,
            exposure_hr,
            grad,
        } => {
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = StripSeakeepingSolver::new(&rt)?;
            let vessel = resolve_strip_vessel(
                preset.as_deref(),
                stations.as_deref(),
                zwl,
                rho,
                kg,
                chine,
            )?;
            let sea = IrregularSeaConfig {
                hs_m: hs,
                tp_s: tp,
                gamma,
                heading_deg,
                spread_s,
                speed_mps: speed,
                depth_m: depth,
                omega_moor: 0.0,
                n_omega: 32,
                n_beta: 7,
                exposure_hours: exposure_hr,
            };
            if grad {
                let mut seed = strip_gen::StripSpectralResp::default();
                seed.rmsBowAccelG = 1.0;
                let g = solver.eval_irregular_sea_vjp(&vessel, &sea, seed)?;
                if json_mode {
                    emit_json(&g)
                } else {
                    println!(
                        "JONSWAP Irregular Sea + @grad `{}` ({}) — Hs={:.2} m, Tp={:.2} s: heave_rms={:.3} m, roll_rms={:.2} deg, pitch_rms={:.2} deg, bow_accel={:.3} g, MSI={:.1}%, Raw={:.1} N, d(a_bow)/dKG={:+.4}",
                        vessel.name,
                        g.primal.backend,
                        hs,
                        tp,
                        g.primal.rms_heave_m,
                        g.primal.rms_roll_deg,
                        g.primal.rms_pitch_deg,
                        g.primal.rms_bow_accel_g,
                        g.primal.msi_pct,
                        g.primal.mean_added_resistance_n,
                        g.d_kg
                    );
                    Ok(())
                }
            } else {
                let res = solver.eval_irregular_sea(&vessel, &sea)?;
                if json_mode {
                    emit_json(&res)
                } else {
                    println!(
                        "JONSWAP Irregular Sea `{}` ({}) — Hs={:.2} m, Tp={:.2} s: heave_rms={:.3} m, roll_rms={:.2} deg, pitch_rms={:.2} deg, bow_accel={:.3} g, MSI={:.1}%, Raw={:.1} N, p_slam={:.4}",
                        vessel.name,
                        res.backend,
                        hs,
                        tp,
                        res.rms_heave_m,
                        res.rms_roll_deg,
                        res.rms_pitch_deg,
                        res.rms_bow_accel_g,
                        res.msi_pct,
                        res.mean_added_resistance_n,
                        res.p_slam
                    );
                    Ok(())
                }
            }
        }

        SeakeepingCmd::StripOpt {
            stations,
            zwl,
            rho,
            hs,
            tp,
            gamma,
            heading_deg,
            spread_s,
            speed,
            depth,
            max_iters,
            check_fd,
            out,
        } => {
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = StripSeakeepingSolver::new(&rt)?;
            let base = StationsSpec::load_json(&stations)?;
            let (opt_spec, report) = solver.optimize_stations_irregular_sea(
                &base,
                zwl,
                rho,
                &StripOptConfig {
                    sea: IrregularSeaConfig {
                        hs_m: hs,
                        tp_s: tp,
                        gamma,
                        heading_deg,
                        spread_s,
                        speed_mps: speed,
                        depth_m: depth,
                        ..IrregularSeaConfig::default()
                    },
                    accel_weight: 10.0,
                    added_drag_weight: 1.0,
                    pitch_weight: 0.25,
                    min_beam_scale: 0.75,
                    max_beam_scale: 1.25,
                    smoothness_weight: 0.05,
                    check_fd,
                    lbfgs: LbfgsConfig {
                        max_iters,
                        ..LbfgsConfig::default()
                    },
                },
            )?;
            if let Some(p) = &out {
                opt_spec.save_json(p)?;
            }
            if json_mode {
                emit_json(&json!({ "report": report, "optimized_stations": out }))
            } else {
                println!(
                    "@grad Strip Seakeeping Optimization ({}) — Vol={:.5} m^3 conserved, bow_accel: {:.4} -> {:.4} g, Raw: {:.2} -> {:.2} N",
                    report.backend,
                    report.final_volume_m3,
                    report.initial_bow_accel_g,
                    report.final_bow_accel_g,
                    report.initial_added_resistance_n,
                    report.final_added_resistance_n
                );
                Ok(())
            }
        }

        SeakeepingCmd::RollOpt {
            preset,
            spec,
            length,
            beam,
            draft,
            freeboard,
            zeta_target,
            speed,
            og,
            b_bk,
            l_bk,
            max_iters,
            check_fd,
            out,
        } => {
            let vbs = match (preset.as_deref(), spec.as_deref()) {
                (Some(p), None) => match p {
                    "wedge" => VbsHullSpec::wedge(length, 0.5 * beam, draft),
                    "wigley" => VbsHullSpec::wigley(length, beam, draft, freeboard),
                    "warped-planing" | "planing" => {
                        VbsHullSpec::warped_planing(length, beam, draft, freeboard, 18.0)
                    }
                    other => return Err(format!("unknown hull preset `{other}`")),
                },
                (None, Some(p)) => VbsHullSpec::load_json(p)?,
                (Some(_), Some(_)) => {
                    return Err("specify either `--preset` or `--spec`, not both".to_string());
                }
                (None, None) => VbsHullSpec::wigley(length, beam, draft, freeboard),
            };
            let hull_len = vbs_hull_length(&vbs);
            let hull_beam = vbs_hull_beam(&vbs);
            let l_bk_max = (0.60 * hull_len).max(0.5);
            let l_bk_min = (0.075 * hull_len).min(0.5 * l_bk_max);
            let b_bk_max = (0.12 * hull_beam).max(0.02);
            let b_bk_min = (0.008 * hull_beam).min(0.5 * b_bk_max);
            let rt = Runtime::new(backend.resolve(false)).map_err(|e| e.to_string())?;
            let solver = HullRollOptSolver::new(&rt)?;
            let (opt_vbs, opt_phys, report) = solver.optimize_codesign(
                &vbs,
                &RollOptConfig {
                    phys: RollPhysConfig {
                        u_fwd_mps: speed,
                        og_m: og,
                        b_bk_m: b_bk,
                        l_bk_m: l_bk,
                        ..RollPhysConfig::default()
                    },
                    zeta_target,
                    b_bk_min_m: b_bk_min,
                    b_bk_max_m: b_bk_max,
                    l_bk_min_m: l_bk_min,
                    l_bk_max_m: l_bk_max,
                    max_hull_beam_frac: 0.12,
                    ns_quad: 13,
                    ng_quad: 15,
                    check_fd,
                    lbfgs: LbfgsConfig {
                        max_iters,
                        ..LbfgsConfig::default()
                    },
                },
            )?;
            if let Some(p) = &out {
                opt_vbs.save_json(p)?;
            }
            if json_mode {
                emit_json(&json!({
                    "report": report,
                    "optimized_bilge_keel": {
                        "b_bk_m": opt_phys.b_bk_m,
                        "l_bk_m": opt_phys.l_bk_m,
                    },
                    "optimized_vbs": out,
                }))
            } else {
                println!(
                    "@grad Roll-Damping Co-Design ({}) — zeta_roll: {:.4} -> {:.4} (target {:.4}), b_bk={:.1} mm, l_bk={:.2} m",
                    report.backend,
                    report.initial.zeta_roll,
                    report.optimized.zeta_roll,
                    report.zeta_target,
                    report.final_b_bk_m * 1000.0,
                    report.final_l_bk_m
                );
                Ok(())
            }
        }

        SeakeepingCmd::Tank {
            brick,
            length,
            beam,
            draft,
            dx,
            steps,
            speed,
            wave_amp,
            wave_len,
            hs,
            tp,
            gamma,
            spread_deg,
            sea_components,
            sea_seed,
            free_heave_pitch,
            mass_kg,
            iyy_kg_m2,
            pcg,
            stretched,
            no_tare,
            nx,
            ny,
            nz,
            dx_core,
            speed_ramp_t,
            tfoil_spec,
            turn_deg,
            turn_start_s,
            turn_dur_s,
            ixx_kg_m2,
            out,
            csv,
            vtr,
            field_out,
            wave_out,
            iso_stl,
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
            live_serve,
        } => {
            let (hull_kind, brick_for_render, l_ref) = if let Some(bp) = &brick {
                let art = SdfBrickArtifact::read_laminate(bp)?;
                let lx =
                    ((art.meta.dims[0].saturating_sub(1)) as f64) * art.meta.spacing[0];
                (WaveTankHullKind::Brick(art.clone()), Some(art), lx.max(1.0))
            } else {
                (
                    WaveTankHullKind::Analytic {
                        length_m: length,
                        beam_m: beam,
                        draft_m: draft,
                        freeboard_m: 0.85 * draft,
                        chine: 0.0,
                    },
                    None,
                    length,
                )
            };
            let eff_wave_amp = wave_amp.unwrap_or(if hs.is_some() { 0.0 } else { 0.02 });
            let mut cfg = WaveTankConfig::auto_head_sea_channel(
                l_ref,
                dx,
                speed,
                WaveTankWaveSpec {
                    amp_m: eff_wave_amp,
                    wavelength_m: wave_len,
                    direction_deg: 0.0,
                    ramp_s: 0.25,
                },
            );
            cfg.irregular_sea = hs.map(|hs_m| WaveTankIrregularSeaSpec {
                hs_m,
                tp_s: tp,
                gamma,
                direction_deg: 0.0,
                spread_deg,
                n_components: sea_components,
                seed: sea_seed,
                ramp_s: 0.35,
            });
            let (free_hp, free_hp_auto) =
                resolve_free_heave_pitch(free_heave_pitch, mass_kg, iyy_kg_m2, l_ref)?;
            cfg.free_heave_pitch = free_hp;
            cfg.free_heave_pitch_auto = free_hp_auto;
            cfg.use_pcg = pcg;

            let vid_cfg = make_video_cfg(fps, apng, mp4, storyboard, frames_dir);
            let live = live_serve.maybe_start(
                format!("seakeeping tank ({steps} steps, U={speed:.2} m/s)"),
                backend,
                json_mode,
            )?;
            if let Some(ref ls) = live {
                ls.set_status("running", "Seakeeping Wave Tank", 0, Some(steps));
                if let Some(ref b) = brick_for_render {
                    let bname = brick
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .and_then(|n| n.to_str())
                        .unwrap_or("hull.sdf")
                        .to_string();
                    ls.set_brick(bname, b.clone(), None);
                }
            }
            let want_video = vid_cfg.any_enabled();
            let want_frames = want_video || snapshots_dir.is_some() || live.is_some();
            let parsed_layout: FrameLayout = layout.parse()?;
            if want_video
                && brick_for_render.is_none()
                && parsed_layout == FrameLayout::Split
            {
                return Err(
                    "`--layout split` requires `--brick <hull.sdf>` for the 3D raymarch panel (use `--layout slice` for analytic hulls)"
                        .to_string(),
                );
            }
            let eff_layout = if brick_for_render.is_none() {
                FrameLayout::Slice2d
            } else {
                parsed_layout
            };
            let rt = Runtime::new(backend.resolve(true)).map_err(|e| e.to_string())?;
            let solver = SeakeepingWaveTankSolver::new(&rt)?;
            let want_field =
                vtr.is_some() || field_out.is_some() || wave_out.is_some() || iso_stl.is_some();

            let tank_run_res = (|| -> Result<_, String> {
                if !stretched
                    && (speed_ramp_t != 0.0
                        || tfoil_spec.is_some()
                        || turn_deg != 0.0
                        || ixx_kg_m2.is_some())
                {
                    return Err(
                        "`--speed-ramp-t`, `--tfoil-spec`, `--turn-deg`, and `--ixx-kg-m2` require `--stretched`"
                            .to_string(),
                    );
                }
            let stretched_setup = if stretched {
                    let brick_art = brick_for_render.as_ref().ok_or_else(|| {
                        "`--stretched` Stage-2 hybrid wave tank requires `--brick <hull.sdf>`"
                            .to_string()
                    })?;
                    let dims = [nx.unwrap_or(48), ny.unwrap_or(24), nz.unwrap_or(20)];
                    let tank_grid = StretchedTankGrid::auto_for_brick(brick_art, dims, dx_core)?;
                    let mut scfg = StretchedWaveTankConfig::auto_for_brick(
                        brick_art, dims, speed, dx_core,
                    );
                    scfg.use_pcg = pcg;
                    scfg.tare_static = !no_tare;
                    if !speed_ramp_t.is_finite() || speed_ramp_t < 0.0 {
                        return Err(format!(
                            "`--speed-ramp-t` must be finite and >= 0 (got {speed_ramp_t})"
                        ));
                    }
                    scfg.speed_ramp_t = speed_ramp_t;
                    scfg.turn_deg = turn_deg;
                    scfg.turn_start_s = turn_start_s;
                    scfg.turn_dur_s = turn_dur_s;
                    scfg.free_roll_ixx = ixx_kg_m2;
                    if let Some(ref tf_path) = tfoil_spec {
                        let raw = std::fs::read_to_string(tf_path)
                            .map_err(|e| format!("read {}: {e}", tf_path.display()))?;
                        scfg.tfoils = serde_json::from_str::<Vec<SubgridFoilSpec>>(&raw)
                            .map_err(|e| format!("parse {}: {e}", tf_path.display()))?;
                        for foil in &scfg.tfoils {
                            foil.validate()?;
                        }
                    }
                    scfg.wave = WaveTankWaveSpec {
                        amp_m: eff_wave_amp,
                        wavelength_m: wave_len,
                        direction_deg: 0.0,
                        ramp_s: 0.25,
                    };
                    scfg.irregular_sea = cfg.irregular_sea;
                    scfg.free_heave_pitch = cfg.free_heave_pitch;
                    scfg.free_heave_pitch_auto = cfg.free_heave_pitch_auto;
                    Some((brick_art, tank_grid, scfg))
                } else {
                    None
                };

                let (res, tbl, exports, video_summary, snap_summary) = if want_frames {
                    let renderer = (want_video
                        && matches!(eff_layout, FrameLayout::Raymarch3d | FrameLayout::Split)
                        && brick_for_render.is_some())
                        .then(|| SdfRaymarchRenderer::new(&rt))
                        .transpose()?;
                    let wave_ref = hs
                        .map(|h| 0.5 * h)
                        .or_else(|| (eff_wave_amp > 1.0e-6).then_some(eff_wave_amp));
                    let (sdf_opts, slice_opts) = make_seakeeping_tank_render_opts(
                        video_width,
                        video_height,
                        ssaa,
                        wave_amp_scale,
                        wave_ref,
                        slice_field,
                    );
                    let mut sink = FrameCaptureSink::new(
                        eff_layout,
                        renderer.as_ref(),
                        brick_for_render.as_ref(),
                        sdf_opts,
                        slice_opts,
                        Some(vid_cfg),
                        snapshots_dir,
                        live.as_ref(),
                    )?;
                    let (res, tbl, vf, wf) =
                        if let Some((brick_art, ref tank_grid, ref scfg)) = stretched_setup {
                            solver.run_stretched_simulation_with_frames(
                                brick_art,
                                tank_grid,
                                scfg,
                                None,
                                steps,
                                frame_every,
                                |snap| sink.push_tank_frame(&snap),
                            )?
                        } else {
                            solver.run_simulation_with_frames(
                                &hull_kind,
                                &cfg,
                                steps,
                                frame_every,
                                |snap| sink.push_tank_frame(&snap),
                            )?
                        };
                    let (vid_sum, snap_sum) = sink.finish()?;
                    let ex = export_volume_field_if_requested(
                        want_field,
                        &vf,
                        Some(&wf),
                        0.0,
                        vtr.as_deref(),
                        field_out.as_deref(),
                        wave_out.as_deref(),
                        iso_stl.as_deref(),
                    )?;
                    (res, tbl, ex, vid_sum, snap_sum)
                } else if want_field {
                    let (res, tbl, vf, wf) =
                        if let Some((brick_art, ref tank_grid, ref scfg)) = stretched_setup {
                            solver.run_stretched_simulation_with_field(
                                brick_art, tank_grid, scfg, None, steps,
                            )?
                        } else {
                            solver.run_simulation_with_field(&hull_kind, &cfg, steps)?
                        };
                    let ex = export_volume_field(
                        &vf,
                        Some(&wf),
                        0.0,
                        vtr.as_deref(),
                        field_out.as_deref(),
                        wave_out.as_deref(),
                        iso_stl.as_deref(),
                    )?;
                    (res, tbl, Some(ex), None, None)
                } else {
                    let (res, tbl) =
                        if let Some((brick_art, ref tank_grid, ref scfg)) = stretched_setup {
                            solver.run_stretched_simulation(
                                brick_art, tank_grid, scfg, None, steps,
                            )?
                        } else {
                            solver.run_simulation(&hull_kind, &cfg, steps)?
                        };
                    (res, tbl, None, None, None)
                };
                Ok((res, tbl, exports, video_summary, snap_summary))
            })();
            let (res, tbl, exports, video_summary, snap_summary) = match tank_run_res {
                Ok(v) => v,
                Err(e) => {
                    if let Some(ls) = live {
                        ls.finish_err(&e);
                    }
                    return Err(e);
                }
            };
            save_table_files(&tbl, out.as_deref(), csv.as_deref())?;
            if let Some(ref ls) = live {
                ls.set_table("seakeeping_tank.table.json", tbl.clone());
            }
            let out_res = if json_mode {
                emit_json(&json!({
                    "result": res,
                    "table_json": out,
                    "csv": csv,
                    "exports": exports,
                    "video": video_summary,
                    "snapshots": snap_summary,
                }))
            } else {
                println!(
                    "Two-Phase k-omega SST Wave Tank ({}, {} cells, {} steps): mean_Fx={:.2} N, mean_Fz={:.2} N, max_Co={:.4}, dVol/Vol={:.3e}",
                    res.backend,
                    res.n_cells,
                    res.steps,
                    res.mean_fx_n,
                    res.mean_fz_n,
                    res.max_co,
                    res.mass_conservation_rel_err
                );
                print_video_and_snapshots(video_summary.as_ref(), snap_summary.as_ref());
                Ok(())
            };
            if let Some(ls) = live {
                ls.finish(format!("Seakeeping tank complete ({} steps)", res.steps));
            }
            out_res
        }

        SeakeepingCmd::Multifidelity {
            brick,
            mesh,
            speed,
            steps,
            nx,
            ny,
            nz,
            dx_core,
            dt,
            demihull_offset,
            hw_cells_per_len,
            hw_nz,
            transom_mode,
            no_yaw180,
            free_2dof,
            mass_kg,
            iyy_kg_m2,
            wetted_area,
            compare_cold,
            pcg,
            out,
            csv,
            vtr,
            field_out,
            wave_out,
            iso_stl,
        } => {
            let art = SdfBrickArtifact::read_laminate(&brick)?;
            let mesh_art = match &mesh {
                Some(mp) => Some(load_mesh_or_cad(mp)?),
                None => None,
            };
            let tmode: TransomMode = transom_mode.parse()?;
            let rt_gpu = Runtime::new(backend.resolve(true)).map_err(|e| e.to_string())?;
            let hw_solver = HullwaveForwardSolver::new(&rt_gpu)?;
            let vof_solver = SeakeepingWaveTankSolver::new(&rt_gpu)?;
            let want_field =
                vtr.is_some() || field_out.is_some() || wave_out.is_some() || iso_stl.is_some();
            let (summary_val, tbl, fields) = run_multifidelity_pipeline(
                &hw_solver,
                &vof_solver,
                &art,
                mesh_art.as_ref(),
                MultifidelityParams {
                    speed,
                    steps,
                    dims: [nx, ny, nz],
                    dx_core,
                    dt,
                    demihull_offset,
                    hw_cells_per_len,
                    hw_nz,
                    transom_mode: tmode,
                    yaw180: !no_yaw180,
                    free_2dof,
                    mass_kg,
                    iyy_kg_m2,
                    wetted_area_m2: wetted_area,
                    compare_cold,
                    use_pcg: pcg,
                    capture_field: want_field,
                },
            )?;
            save_table_files(&tbl, out.as_deref(), csv.as_deref())?;
            let exports = if let Some((vf, wf)) = &fields {
                Some(export_volume_field(
                    vf,
                    Some(wf),
                    0.0,
                    vtr.as_deref(),
                    field_out.as_deref(),
                    wave_out.as_deref(),
                    iso_stl.as_deref(),
                )?)
            } else {
                None
            };
            if json_mode {
                let mut obj = summary_val;
                if let Some(m) = obj.as_object_mut() {
                    m.insert("table_json".into(), json!(out));
                    m.insert("csv".into(), json!(csv));
                    m.insert("exports".into(), json!(exports));
                }
                emit_json(&obj)
            } else {
                let hw_r = summary_val["hullwave"]["total_drag_n"].as_f64().unwrap_or(0.0);
                let vof_r = summary_val["vof_warm"]["mean_fx_n"].as_f64().unwrap_or(0.0);
                println!(
                    "Multi-Fidelity HullWave -> Stage-2 Stretched Hybrid VOF ({}x{}x{}, {} steps @ U={:.2} m/s): HW_Rtot={:.2} N, VOF_meanFx={:.2} N",
                    nx, ny, nz, steps, speed, hw_r, vof_r
                );
                if let Some(cmp) = summary_val.get("cold_comparison").filter(|v| !v.is_null()) {
                    println!(
                        "  Cold vs Warm settling: cold_step={}, warm_step={}, early_fx_rms_ratio={:.3}",
                        cmp["cold_settle_step"],
                        cmp["warm_settle_step"],
                        cmp["early_fx_rms_ratio"].as_f64().unwrap_or(1.0)
                    );
                }
                Ok(())
            }
        }
    }
}

pub(crate) struct MultifidelityParams {
    pub speed: f64,
    pub steps: usize,
    pub dims: [usize; 3],
    pub dx_core: Option<f64>,
    pub dt: Option<f64>,
    pub demihull_offset: f64,
    pub hw_cells_per_len: usize,
    pub hw_nz: usize,
    pub transom_mode: TransomMode,
    pub yaw180: bool,
    pub free_2dof: bool,
    pub mass_kg: Option<f64>,
    pub iyy_kg_m2: Option<f64>,
    pub wetted_area_m2: Option<f64>,
    pub compare_cold: bool,
    pub use_pcg: bool,
    pub capture_field: bool,
}

pub(crate) fn run_multifidelity_pipeline(
    hw_solver: &HullwaveForwardSolver,
    vof_solver: &SeakeepingWaveTankSolver,
    brick: &SdfBrickArtifact,
    mesh: Option<&MeshArtifact>,
    p: MultifidelityParams,
) -> Result<
    (
        Value,
        TableArtifact,
        Option<(VolumeFieldArtifact, WaveFieldArtifact)>,
    ),
    String,
> {
    let (l_est, _, _, _) = estimate_brick_dimensions(brick);
    let tank_vof = StretchedTankGrid::auto_for_brick_with_offset(
        brick,
        p.dims,
        p.dx_core,
        p.demihull_offset,
    )?;

    // Fidelity 1: Forward Metal/CPU 5-level GMG (+ optional M6 WLS) HullWave steady nonlinear potential flow
    let hw_tank = TankGridSpec::auto_for_brick_with_offset(
        brick,
        p.hw_cells_per_len,
        p.hw_nz,
        Some(tank_vof.water_depth),
        p.demihull_offset,
    );
    let hw_cfg = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: p.speed,
            free_2dof: p.free_2dof,
            mass_kg: p.mass_kg,
            wetted_area_m2: p.wetted_area_m2,
            waterline_length_m: Some(l_est),
            pose: HullPoseSpec {
                demihull_offset: p.demihull_offset,
                yaw180: p.yaw180,
                ..HullPoseSpec::default()
            },
            ..SteadyWaveConfig::default()
        },
        transom_mode: p.transom_mode,
        ..ForwardSteadyConfig::default()
    };
    let (hw_res, hw_field) = hw_solver.eval_steady_with_fields(&hw_tank, brick, mesh, &hw_cfg)?;

    // Zero-translation sigma-grid grad(phi) -> stretched VOF initial condition projection
    let warm: VofWarmStart = project_hullwave_to_vof_ic(
        &hw_field.x,
        &hw_field.y,
        &hw_field.sig,
        hw_field.h_depth,
        &hw_field.eta,
        &hw_field.phi_3d,
        p.speed,
        &tank_vof,
        hw_field.sinkage_m,
        hw_field.trim_rad,
        p.yaw180,
        1.25,
        0.08,
    )?;

    let (free_hp, free_hp_auto) =
        resolve_free_heave_pitch(p.free_2dof, p.mass_kg, p.iyy_kg_m2, l_est)?;
    let mut vof_cfg = StretchedWaveTankConfig::auto_for_brick(brick, p.dims, p.speed, p.dx_core);
    vof_cfg.demihull_offset = p.demihull_offset;
    vof_cfg.dt = p.dt;
    vof_cfg.use_pcg = p.use_pcg;
    vof_cfg.free_heave_pitch = free_hp;
    vof_cfg.free_heave_pitch_auto = free_hp_auto;
    vof_cfg.tare_static = true;
    vof_cfg.fsi_ramp_steps = 10;

    // Fidelity 2 (Warm-started Stage-2 Stretched Hybrid VOF)
    let (warm_res, warm_tbl, fields) = if p.capture_field {
        let (r, t, vf, wf) = vof_solver.run_stretched_simulation_with_field(
            brick,
            &tank_vof,
            &vof_cfg,
            Some(&warm),
            p.steps,
        )?;
        (r, t, Some((vf, wf)))
    } else {
        let (r, t) =
            vof_solver.run_stretched_simulation(brick, &tank_vof, &vof_cfg, Some(&warm), p.steps)?;
        (r, t, None)
    };

    let fx_series = |tbl: &TableArtifact| -> Vec<f64> {
        tbl.rows.iter().filter_map(|r| r.get(4).copied()).collect()
    };
    let heave_series = |tbl: &TableArtifact| -> Vec<f64> {
        tbl.rows.iter().filter_map(|r| r.get(12).copied()).collect()
    };
    let warm_fx = fx_series(&warm_tbl);
    let warm_heave = heave_series(&warm_tbl);
    let win = (p.steps / 4).clamp(4, 30);
    let warm_settle = measure_settling_step(&warm_fx, 0.05, 0.25, win);

    // Optional Cold-start baseline for quantitative spin-up comparison
    let cold_cmp = if p.compare_cold {
        let mut cold_cfg = vof_cfg.clone();
        cold_cfg.fsi_ramp_steps = 25;
        let (cold_res, cold_tbl) =
            vof_solver.run_stretched_simulation(brick, &tank_vof, &cold_cfg, None, p.steps)?;
        let cold_fx = fx_series(&cold_tbl);
        let cold_heave = heave_series(&cold_tbl);
        let cold_settle = measure_settling_step(&cold_fx, 0.05, 0.25, win);
        let tail = (p.steps / 4).max(1);
        let tail_mean = |v: &[f64]| -> f64 {
            let n = v.len();
            if n == 0 {
                return 0.0;
            }
            let k = tail.min(n).max(1);
            v[n - k..].iter().sum::<f64>() / (k as f64)
        };
        let early_rms = |v: &[f64], target: f64| -> f64 {
            let end = (v.len() / 2).max(1).min(v.len());
            if end == 0 {
                return 0.0;
            }
            let s: f64 = v[..end].iter().map(|x| (x - target).powi(2)).sum();
            (s / (end as f64)).sqrt()
        };
        let early_overshoot_mm = |v: &[f64]| -> f64 {
            let end = (v.len() / 2).max(1).min(v.len());
            if end == 0 {
                return 0.0;
            }
            let tgt = tail_mean(v);
            v[..end]
                .iter()
                .map(|x| (x - tgt).abs() * 1000.0)
                .fold(0.0_f64, f64::max)
        };
        let w_rms = early_rms(&warm_fx, tail_mean(&warm_fx));
        let c_rms = early_rms(&cold_fx, tail_mean(&cold_fx));
        let w_heave_os = early_overshoot_mm(&warm_heave);
        let c_heave_os = early_overshoot_mm(&cold_heave);
        let settle_speedup = (cold_settle as f64) / (warm_settle.max(1) as f64);
        Some(json!({
            "vof_cold": cold_res,
            "cold_settle_step": cold_settle,
            "warm_settle_step": warm_settle,
            "settle_speedup": settle_speedup,
            "cold_early_fx_rms_n": c_rms,
            "warm_early_fx_rms_n": w_rms,
            "early_fx_rms_ratio": w_rms / c_rms.max(1.0e-9),
            "cold_early_heave_overshoot_mm": c_heave_os,
            "warm_early_heave_overshoot_mm": w_heave_os,
        }))
    } else {
        None
    };

    let summary = json!({
        "water_depth_m": tank_vof.water_depth,
        "dx_ref_m": tank_vof.dx_ref,
        "hullwave": hw_res,
        "warm_start": warm.stats(),
        "vof_warm": warm_res,
        "warm_settle_step": warm_settle,
        "cold_comparison": cold_cmp,
    });
    Ok((summary, warm_tbl, fields))
}

fn parse_les_sgs(s: &str) -> Result<LesSgsModel, String> {
    match s.to_ascii_lowercase().as_str() {
        "vreman" => Ok(LesSgsModel::Vreman),
        "wale" => Ok(LesSgsModel::Wale),
        "none" | "off" => Ok(LesSgsModel::None),
        other => Err(format!(
            "unknown LES subgrid model `{other}` (expected `vreman`, `wale`, or `none`)"
        )),
    }
}

fn parse_if_turb(s: &str) -> Result<InterfoamTurbulence, String> {
    match s.to_ascii_lowercase().as_str() {
        "sst" | "k-omega-sst" => Ok(InterfoamTurbulence::Sst),
        "les" | "vreman" => Ok(InterfoamTurbulence::Les),
        other => Err(format!(
            "unknown interfoam turbulence model `{other}` (expected `sst` or `les`)"
        )),
    }
}

fn run_les(backend: BackendArg, json_mode: bool, cmd: LesCmd) -> Result<(), String> {
    let rt = Runtime::new(backend.resolve(true)).map_err(|e| e.to_string())?;
    let solver = LesSolver::new(&rt)?;
    match cmd {
        LesCmd::Tgv {
            nx,
            u0,
            re,
            sgs,
            steps,
            diag_every,
            out,
            csv,
            vtr,
            field_out,
        } => {
            let sgs_model = parse_les_sgs(&sgs)?;
            let cfg = TaylorGreenConfig {
                nx,
                u0,
                reynolds: re,
                sgs: sgs_model,
                sigma_hrr: 0.98,
                steps,
                diag_every,
            };
            let (summary, tbl, exports) = if vtr.is_some() || field_out.is_some() {
                let (s, t, vf) = solver.run_taylor_green_vortex_with_field(&cfg)?;
                let ex = export_volume_field(
                    &vf,
                    None,
                    0.0,
                    vtr.as_deref(),
                    field_out.as_deref(),
                    None,
                    None,
                )?;
                (s, t, Some(ex))
            } else {
                let (s, t) = solver.run_taylor_green_vortex(&cfg)?;
                (s, t, None)
            };
            save_table_files(&tbl, out.as_deref(), csv.as_deref())?;
            if json_mode {
                emit_json(&json!({ "summary": summary, "table_json": out, "csv": csv, "exports": exports }))
            } else {
                println!(
                    "D3Q19 LES Taylor-Green Vortex ({}, {}^3, {} steps): KE {:.5} -> {:.5}, dM/M={:.2e}",
                    summary.backend,
                    summary.dims[0],
                    summary.steps,
                    summary.initial_ke,
                    summary.final_ke,
                    summary.mass_drift_rel
                );
                Ok(())
            }
        }
        LesCmd::Wake {
            brick,
            preset,
            alpha_deg,
            cells_per_chord,
            dx,
            u_lat,
            re,
            sgs,
            steps,
            out,
            csv,
            vtr,
            field_out,
        } => {
            let sgs_model = parse_les_sgs(&sgs)?;
            if !dx.is_finite() || dx <= 0.0 {
                return Err(format!("`--dx` must be finite and positive (got {dx})"));
            }
            if !u_lat.is_finite() || u_lat <= 0.0 {
                return Err(format!("`--u-lat` must be finite and positive (got {u_lat})"));
            }
            if !re.is_finite() || re <= 0.0 {
                return Err(format!("`--re` must be finite and positive (got {re})"));
            }
            let (body, mut cfg) = if let Some(bp) = &brick {
                let art = SdfBrickArtifact::read_laminate(bp)?;
                let c = LesSdfWakeConfig::auto_for_brick(&art, dx, re, steps);
                (LesBodyKind::Brick(art), c)
            } else {
                let foil = match preset.to_ascii_lowercase().as_str() {
                    "amc-naca0009" | "amc0009" => SdfFoil3DSpec::amc_naca0009(alpha_deg),
                    "helmbold-ar4" => SdfFoil3DSpec::helmbold_naca0012(4.0, 0.12, alpha_deg),
                    "helmbold-ar6" => SdfFoil3DSpec::helmbold_naca0012(6.0, 0.12, alpha_deg),
                    other => return Err(format!("unknown foil preset `{other}`")),
                };
                let c = LesSdfWakeConfig::auto_for_foil(&foil, cells_per_chord, re, steps);
                (
                    LesBodyKind::Craft {
                        brick: None,
                        foils: vec![foil],
                    },
                    c,
                )
            };
            cfg.u_lat = u_lat;
            cfg.sgs = sgs_model;
            let (summary, tbl, exports) = if vtr.is_some() || field_out.is_some() {
                let (s, t, vf) = solver.run_sdf_wake_with_field(&body, &cfg)?;
                let ex = export_volume_field(
                    &vf,
                    None,
                    0.0,
                    vtr.as_deref(),
                    field_out.as_deref(),
                    None,
                    None,
                )?;
                (s, t, Some(ex))
            } else {
                let (s, t) = solver.run_sdf_wake(&body, &cfg)?;
                (s, t, None)
            };
            save_table_files(&tbl, out.as_deref(), csv.as_deref())?;
            if json_mode {
                emit_json(&json!({ "summary": summary, "table_json": out, "csv": csv, "exports": exports }))
            } else {
                println!(
                    "D3Q19 SDF Wake ({}, {:?}, {} steps): CD={:.4}, CL={:.4}, dM/M={:.2e}",
                    summary.backend,
                    summary.dims,
                    summary.steps,
                    summary.cd_final.unwrap_or(0.0),
                    summary.cl_final.unwrap_or(0.0),
                    summary.mass_drift_rel
                );
                Ok(())
            }
        }
    }
}

fn run_interfoam(backend: BackendArg, json_mode: bool, cmd: InterfoamCmd) -> Result<(), String> {
    let rt = Runtime::new(backend.resolve(true)).map_err(|e| e.to_string())?;
    let solver = InterfoamSolver::new(&rt)?;
    match cmd {
        InterfoamCmd::Dambreak {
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
            live_serve,
        } => {
            let p = match preset.to_ascii_lowercase().as_str() {
                "marin" => DambreakPreset::Marin,
                "falling-block" | "falling_block" => DambreakPreset::FallingBlock,
                other => {
                    return Err(format!(
                        "unknown dambreak preset `{other}` (expected `marin` or `falling-block`)"
                    ));
                }
            };
            let cfg = DambreakConfig {
                preset: p,
                dx,
                dt,
                steps,
                diag_every: (steps / 4).max(1),
            };
            let vid_cfg = make_video_cfg(fps, apng, mp4, storyboard, frames_dir);
            let live = live_serve.maybe_start(
                format!("interfoam dambreak ({preset}, {steps} steps)"),
                backend,
                json_mode,
            )?;
            if let Some(ref ls) = live {
                ls.set_status("running", format!("InterFoam dambreak ({preset})"), 0, Some(steps));
            }
            let want_video = vid_cfg.any_enabled();
            let want_frames = want_video || snapshots_dir.is_some() || live.is_some();
            let want_field =
                vtr.is_some() || field_out.is_some() || wave_out.is_some() || iso_stl.is_some();
            let dambreak_res = (|| -> Result<_, String> {
                let (summary, tbl, exports, video_summary, snap_summary) = if want_frames {
                let slice_opts = SliceRenderOptions {
                    field: slice_field,
                    axis: slice_axis.parse::<SliceAxis>()?,
                    coord: slice_coord,
                    width: video_width,
                    ..SliceRenderOptions::default()
                };
                let mut sink = FrameCaptureSink::new(
                    FrameLayout::Slice2d,
                    None,
                    None,
                    SdfRenderOptions::default(),
                    slice_opts,
                    Some(vid_cfg),
                    snapshots_dir,
                    live.as_ref(),
                )?;
                let (s, t, vf) = solver.run_dambreak_with_frames(&cfg, frame_every, |snap| {
                    sink.push_field_frame(
                        snap.step,
                        snap.t_s,
                        snap.z_ref,
                        [0.0; 3],
                        0.0,
                        &snap.field,
                        snap.wave.as_ref(),
                    )
                })?;
                let (vid_sum, snap_sum) = sink.finish()?;
                let ex = export_volume_field_if_requested(
                    want_field,
                    &vf,
                    None,
                    0.0,
                    vtr.as_deref(),
                    field_out.as_deref(),
                    wave_out.as_deref(),
                    iso_stl.as_deref(),
                )?;
                (s, t, ex, vid_sum, snap_sum)
            } else if want_field {
                let (s, t, vf) = solver.run_dambreak_with_field(&cfg)?;
                let ex = export_volume_field(
                    &vf,
                    None,
                    0.0,
                    vtr.as_deref(),
                    field_out.as_deref(),
                    wave_out.as_deref(),
                    iso_stl.as_deref(),
                )?;
                (s, t, Some(ex), None, None)
            } else {
                let (s, t) = solver.run_dambreak(&cfg)?;
                (s, t, None, None, None)
            };
                Ok((summary, tbl, exports, video_summary, snap_summary))
            })();
            let (summary, tbl, exports, video_summary, snap_summary) = match dambreak_res {
                Ok(v) => v,
                Err(e) => {
                    if let Some(ls) = live {
                        ls.finish_err(&e);
                    }
                    return Err(e);
                }
            };
            save_table_files(&tbl, out.as_deref(), csv.as_deref())?;
            if let Some(ref ls) = live {
                ls.set_table("dambreak.table.json", tbl.clone());
            }
            let out_res = if json_mode {
                emit_json(&json!({
                    "summary": summary,
                    "table_json": out,
                    "csv": csv,
                    "exports": exports,
                    "video": video_summary,
                    "snapshots": snap_summary,
                }))
            } else {
                println!(
                    "InterFoam MYC-PLIC Dam-Break ({}, {:?}, {} steps): Vol={:.5} m^3 (drift {:.3}%), Fx={:.2} N, pz={:.4} kg*m/s",
                    summary.backend,
                    summary.dims,
                    summary.steps,
                    summary.final_water_vol_m3,
                    summary.vol_drift_pct,
                    summary.final_fx_n,
                    summary.final_pz_kg_mps
                );
                print_video_and_snapshots(video_summary.as_ref(), snap_summary.as_ref());
                Ok(())
            };
            if let Some(ls) = live {
                ls.finish(format!("InterFoam dambreak complete ({} steps)", summary.steps));
            }
            out_res
        }
        InterfoamCmd::Tank {
            brick,
            preset,
            alpha_deg,
            dx,
            dt,
            speed,
            z_ref,
            stretched,
            turbulence,
            pcg,
            vof,
            steps,
            out,
            csv,
            vtr,
            field_out,
            wave_out,
            iso_stl,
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
            live_serve,
        } => {
            let turb = parse_if_turb(&turbulence)?;
            if !dx.is_finite() || dx <= 0.0 {
                return Err(format!("`--dx` must be finite and positive (got {dx})"));
            }
            if let Some(d) = dt
                && (!d.is_finite() || d <= 0.0)
            {
                return Err(format!("`--dt` must be finite and positive (got {d})"));
            }
            if !speed.is_finite() || !z_ref.is_finite() {
                return Err("`--speed` and `--z-ref` must be finite".to_string());
            }
            let vof_scheme = match vof.to_ascii_lowercase().as_str() {
                "plic" | "myc-plic" => InterfoamVofScheme::MycPlic,
                "frozen" | "single-phase" => InterfoamVofScheme::SinglePhaseFrozen,
                other => return Err(format!("unknown VOF scheme `{other}` (expected `plic` or `frozen`)")),
            };
            let brick_art = match &brick {
                Some(bp) => Some(SdfBrickArtifact::read_laminate(bp)?),
                None => None,
            };
            let (body, brick_for_render, cfg) = build_interfoam_tank_spec(
                brick_art,
                &preset,
                alpha_deg,
                dx,
                dt,
                speed,
                z_ref,
                stretched,
                turb,
                pcg,
                vof_scheme,
                steps,
            )?;
            let vid_cfg = make_video_cfg(fps, apng, mp4, storyboard, frames_dir);
            let live = live_serve.maybe_start(
                format!("interfoam tank ({steps} steps, U={speed:.2} m/s)"),
                backend,
                json_mode,
            )?;
            if let Some(ref ls) = live {
                ls.set_status("running", "InterFoam SDF Towing Tank", 0, Some(steps));
                if let Some(ref b) = brick_for_render {
                    let bname = brick
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .and_then(|n| n.to_str())
                        .unwrap_or("hull.sdf")
                        .to_string();
                    ls.set_brick(bname, b.clone(), None);
                }
            }
            let want_video = vid_cfg.any_enabled();
            let want_frames = want_video || snapshots_dir.is_some() || live.is_some();
            let eff_layout = match layout.as_deref() {
                Some(s) => s.parse::<FrameLayout>()?,
                None => {
                    if brick_for_render.is_some() {
                        FrameLayout::Raymarch3d
                    } else {
                        FrameLayout::Slice2d
                    }
                }
            };
            if want_video
                && brick_for_render.is_none()
                && matches!(eff_layout, FrameLayout::Raymarch3d | FrameLayout::Split)
            {
                return Err(format!(
                    "`--layout {eff_layout}` requires `--brick <hull.sdf>` for 3D raymarching (use `--layout slice` for analytic craft presets)"
                ));
            }
            let want_field =
                vtr.is_some() || field_out.is_some() || wave_out.is_some() || iso_stl.is_some();
            let if_tank_res = (|| -> Result<_, String> {
                let (summary, tbl, exports, video_summary, snap_summary) = if want_frames {
                let need_3d = want_video
                    && matches!(eff_layout, FrameLayout::Raymarch3d | FrameLayout::Split)
                    && brick_for_render.is_some();
                let renderer = if need_3d {
                    Some(SdfRaymarchRenderer::new(&rt)?)
                } else {
                    None
                };
                let closed_submerged = matches!(vof_scheme, InterfoamVofScheme::SinglePhaseFrozen);
                let sdf_opts = SdfRenderOptions {
                    width: video_width,
                    height: video_height,
                    ssaa,
                    show_water: !closed_submerged,
                    show_lines: true,
                    wave_amp_scale,
                    lock_camera_to_rest_pose: true,
                    ..SdfRenderOptions::default()
                };
                let slice_opts = SliceRenderOptions {
                    field: slice_field,
                    axis: slice_axis.parse::<SliceAxis>()?,
                    coord: slice_coord,
                    width: video_width,
                    ..SliceRenderOptions::default()
                };
                let mut sink = FrameCaptureSink::new(
                    eff_layout,
                    renderer.as_ref(),
                    brick_for_render.as_ref(),
                    sdf_opts,
                    slice_opts,
                    Some(vid_cfg),
                    snapshots_dir,
                    live.as_ref(),
                )?;
                let (s, t, vf) =
                    solver.run_sdf_towing_tank_with_frames(&body, &cfg, frame_every, |snap| {
                        sink.push_field_frame(
                            snap.step,
                            snap.t_s,
                            snap.z_ref,
                            cfg.pose.cg,
                            0.0,
                            &snap.field,
                            snap.wave.as_ref(),
                        )
                    })?;
                let (vid_sum, snap_sum) = sink.finish()?;
                let ex = export_volume_field_if_requested(
                    want_field,
                    &vf,
                    None,
                    cfg.z_ref,
                    vtr.as_deref(),
                    field_out.as_deref(),
                    wave_out.as_deref(),
                    iso_stl.as_deref(),
                )?;
                (s, t, ex, vid_sum, snap_sum)
            } else if want_field {
                let (s, t, vf) = solver.run_sdf_towing_tank_with_field(&body, &cfg)?;
                let ex = export_volume_field(
                    &vf,
                    None,
                    cfg.z_ref,
                    vtr.as_deref(),
                    field_out.as_deref(),
                    wave_out.as_deref(),
                    iso_stl.as_deref(),
                )?;
                (s, t, Some(ex), None, None)
            } else {
                let (s, t) = solver.run_sdf_towing_tank(&body, &cfg)?;
                (s, t, None, None, None)
            };
                Ok((summary, tbl, exports, video_summary, snap_summary))
            })();
            let (summary, tbl, exports, video_summary, snap_summary) = match if_tank_res {
                Ok(v) => v,
                Err(e) => {
                    if let Some(ls) = live {
                        ls.finish_err(&e);
                    }
                    return Err(e);
                }
            };
            save_table_files(&tbl, out.as_deref(), csv.as_deref())?;
            if let Some(ref ls) = live {
                ls.set_table("interfoam_tank.table.json", tbl.clone());
            }
            let out_res = if json_mode {
                emit_json(&json!({
                    "summary": summary,
                    "table_json": out,
                    "csv": csv,
                    "exports": exports,
                    "video": video_summary,
                    "snapshots": snap_summary,
                }))
            } else {
                println!(
                    "InterFoam SDF Towing Tank ({}, {:?}, stretched={}, {} steps): Fx={:.2} N, Fz_dyn={:.2} N, Vol drift={:.3}%",
                    summary.backend,
                    summary.dims,
                    summary.stretched,
                    summary.steps,
                    summary.final_fx_n,
                    summary.dynamic_lift_n,
                    summary.vol_drift_pct
                );
                print_video_and_snapshots(video_summary.as_ref(), snap_summary.as_ref());
                Ok(())
            };
            if let Some(ls) = live {
                ls.finish(format!("InterFoam tank complete ({} steps)", summary.steps));
            }
            out_res
        }
        InterfoamCmd::FoilPolar {
            preset,
            re,
            alphas,
            cells_per_chord,
            transits,
            steps,
            stretched,
            uniform,
            turbulence,
            three_z_offsets,
            out,
            csv,
        } => {
            let _ = stretched;
            let use_stretched = !uniform;
            let turb = parse_if_turb(&turbulence)?;
            let alphas_deg: Vec<f64> = alphas
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| {
                    s.trim()
                        .parse::<f64>()
                        .map_err(|e| format!("invalid alpha `{s}`: {e}"))
                })
                .collect::<Result<_, _>>()?;
            let (summary, tbl) = solver.run_hydrofoil_polar(&HydrofoilPolarConfig {
                preset,
                custom_foil: None,
                reynolds: re,
                alphas_deg,
                stretched: use_stretched,
                turbulence: turb,
                cells_per_chord,
                transits,
                steps_override: steps,
                three_z_offsets,
            })?;
            save_table_files(&tbl, out.as_deref(), csv.as_deref())?;
            if json_mode {
                emit_json(&json!({ "summary": summary, "table_json": out, "csv": csv }))
            } else {
                println!(
                    "InterFoam 3D Hydrofoil Polar `{}` ({}, Re={:.2e}, {:?}, {} steps/alpha):",
                    summary.preset,
                    summary.backend,
                    summary.reynolds,
                    summary.dims,
                    summary.steps_per_alpha
                );
                for p in &summary.points {
                    println!(
                        "  alpha={:+5.1} deg: CL={:+.4}, CD+disk={:.4} (Cp={:.4}+Cv={:.4}), CM={:+.4}",
                        p.alpha_deg, p.cl, p.cd_plus_disk, p.cd_pressure, p.cd_viscous, p.cm
                    );
                }
                Ok(())
            }
        }
    }
}

pub(crate) fn resolve_free_heave_pitch(
    free_heave_pitch: bool,
    mass_kg: Option<f64>,
    iyy_kg_m2: Option<f64>,
    l_ref: f64,
) -> Result<(Option<(f64, f64)>, bool), String> {
    match (mass_kg, iyy_kg_m2) {
        (Some(m), Some(iyy)) => {
            if !m.is_finite() || m <= 0.0 || !iyy.is_finite() || iyy <= 0.0 {
                return Err(format!(
                    "`mass_kg` ({m}) and `iyy_kg_m2` ({iyy}) must be finite and > 0"
                ));
            }
            Ok((Some((m, iyy)), false))
        }
        (Some(m), None) => {
            if !m.is_finite() || m <= 0.0 {
                return Err(format!("`mass_kg` ({m}) must be finite and > 0"));
            }
            let iyy = m * (0.25 * l_ref.max(0.5)).powi(2);
            Ok((Some((m, iyy)), false))
        }
        (None, Some(_)) => Err(
            "`iyy_kg_m2` requires `mass_kg` (or omit both and pass `free_heave_pitch` for automatic rest-buoyancy mass and pitch inertia)"
                .to_string(),
        ),
        (None, None) => Ok((None, free_heave_pitch)),
    }
}

pub(crate) fn export_volume_field(
    vf: &VolumeFieldArtifact,
    precomputed_wave: Option<&WaveFieldArtifact>,
    z_ref: f64,
    vtr: Option<&Path>,
    field_out: Option<&Path>,
    wave_out: Option<&Path>,
    iso_stl: Option<&Path>,
) -> Result<Value, String> {
    let mut out = serde_json::Map::new();
    if let Some(p) = vtr {
        vf.write_vtr(p)?;
        out.insert("vtr".into(), json!(p));
    }
    if let Some(p) = field_out {
        let json_path = vf.write_laminate(p)?;
        out.insert("field_json".into(), json!(json_path));
    }
    if let Some(p) = wave_out {
        let owned;
        let wf = match precomputed_wave {
            Some(w) => w,
            None => {
                owned = vf.extract_wave_field(z_ref, false)?;
                &owned
            }
        };
        let json_path = wf.write_laminate(p)?;
        out.insert("wave_json".into(), json!(json_path));
    }
    if let Some(p) = iso_stl {
        let mesh = vf.extract_isosurface_mesh("alpha", 0.5, "free_surface")?;
        mesh.write_binary_stl(p)?;
        out.insert("iso_stl".into(), json!(p));
        out.insert("iso_triangles".into(), json!(mesh.tris.len()));
    }
    Ok(Value::Object(out))
}

fn run_render(backend: BackendArg, json_mode: bool, cmd: RenderCmd) -> Result<(), String> {
    match cmd {
        RenderCmd::Sdf {
            brick,
            out,
            wave,
            mode,
            width,
            height,
            azimuth,
            elevation,
            distance,
            ssaa,
            no_water,
            show_lines,
            wave_amp_scale,
        } => {
            let brick_art = SdfBrickArtifact::read_laminate(&brick)?;
            let wf = match &wave {
                Some(wp) => Some(WaveFieldArtifact::read_laminate(wp)?),
                None => None,
            };
            let parsed_mode: SdfRenderMode = mode.parse()?;
            let rt = Runtime::new(backend.resolve(true)).map_err(|e| e.to_string())?;
            let renderer = SdfRaymarchRenderer::new(&rt)?;
            let opts = SdfRenderOptions {
                width,
                height,
                mode: parsed_mode,
                azimuth_deg: azimuth,
                elevation_deg: elevation,
                distance_scale: distance,
                show_water: !no_water,
                show_lines,
                show_floor: no_water,
                wave_amp_scale,
                ssaa,
                ..SdfRenderOptions::default()
            };
            let summary = renderer.render_to_png(&brick_art, wf.as_ref(), None, &opts, &out)?;
            if json_mode {
                emit_json(&summary)
            } else {
                println!(
                    "Rendered SDF ({}, mode={}, {}x{}, ssaa={}, wave={}) -> {}",
                    summary.backend,
                    summary.mode,
                    summary.width,
                    summary.height,
                    summary.ssaa,
                    summary.has_wave,
                    summary.output_path
                );
                Ok(())
            }
        }
        RenderCmd::Slice {
            field,
            field_name,
            axis,
            coord,
            width,
            height,
            cmap,
            vmin,
            vmax,
            no_free_surface,
            no_solid,
            no_colorbar,
            out,
        } => {
            let vf = VolumeFieldArtifact::read_laminate(&field)?;
            let opts = SliceRenderOptions {
                field: field_name,
                axis: axis.parse::<SliceAxis>()?,
                coord,
                width,
                height,
                cmap: cmap.parse::<ColorMap>()?,
                vmin,
                vmax,
                show_free_surface: !no_free_surface,
                show_solid: !no_solid,
                colorbar: !no_colorbar,
            };
            let summary = render_volume_slice_png(&vf, &opts, &out)?;
            if json_mode {
                emit_json(&summary)
            } else {
                println!(
                    "Rendered slice `{}` ({}={:.3} m, {}x{}, cmap={}, range=[{:.4}, {:.4}]) -> {}",
                    summary.field,
                    summary.axis,
                    summary.coord,
                    summary.width,
                    summary.height,
                    summary.cmap,
                    summary.min_val,
                    summary.max_val,
                    summary.output_path
                );
                Ok(())
            }
        }
        RenderCmd::Wave {
            wave,
            width,
            height,
            cmap,
            vmax,
            no_colorbar,
            no_mirror_y,
            out,
        } => {
            let wf = WaveFieldArtifact::read_laminate(&wave)?;
            let opts = WaveRenderOptions {
                width,
                height,
                cmap: cmap.parse::<ColorMap>()?,
                vmax,
                colorbar: !no_colorbar,
                mirror_y: !no_mirror_y,
            };
            let summary = render_wave_field_png(&wf, &opts, &out)?;
            if json_mode {
                emit_json(&summary)
            } else {
                println!(
                    "Rendered wave field ({}x{} grid -> {}x{} px, eta=[{:+.4}, {:+.4}] m) -> {}",
                    summary.nx,
                    summary.ny,
                    summary.width,
                    summary.height,
                    summary.min_eta_m,
                    summary.max_eta_m,
                    summary.output_path
                );
                Ok(())
            }
        }
        RenderCmd::Isosurface {
            field,
            field_name,
            iso,
            name,
            out,
        } => {
            let vf = VolumeFieldArtifact::read_laminate(&field)?;
            let mesh = vf.extract_isosurface_mesh(&field_name, iso, name)?;
            mesh.write_binary_stl(&out)?;
            let audit = mesh.audit();
            if json_mode {
                emit_json(&json!({
                    "field": field_name,
                    "iso": iso,
                    "triangles": mesh.tris.len(),
                    "audit": audit,
                    "stl": out,
                }))
            } else {
                println!(
                    "Extracted isosurface `{}`={} ({} triangles) -> {}",
                    field_name,
                    iso,
                    mesh.tris.len(),
                    out.display()
                );
                Ok(())
            }
        }
        RenderCmd::Sequence {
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
            azimuth,
            elevation,
            distance,
            ssaa,
            no_water,
            show_lines,
            wave_amp_scale,
            z_ref,
            fps,
            apng,
            mp4,
            storyboard,
            frames_dir,
        } => {
            let brick_art = match &brick {
                Some(bp) => Some(SdfBrickArtifact::read_laminate(bp)?),
                None => None,
            };
            let eff_layout = match layout.as_deref() {
                Some(s) => s.parse::<FrameLayout>()?,
                None => {
                    if brick_art.is_some() {
                        FrameLayout::Raymarch3d
                    } else {
                        FrameLayout::Slice2d
                    }
                }
            };
            let need_3d = matches!(eff_layout, FrameLayout::Raymarch3d | FrameLayout::Split);
            let renderer = if need_3d {
                if brick_art.is_none() {
                    return Err(format!(
                        "`--layout {eff_layout}` requires `--brick <hull.sdf>` (or use `--layout slice`)"
                    ));
                }
                let rt = Runtime::new(backend.resolve(true)).map_err(|e| e.to_string())?;
                Some(SdfRaymarchRenderer::new(&rt)?)
            } else {
                None
            };
            let parsed_mode: SdfRenderMode = mode.parse()?;
            let sdf_opts = SdfRenderOptions {
                width,
                height,
                mode: parsed_mode,
                azimuth_deg: azimuth,
                elevation_deg: elevation,
                distance_scale: distance,
                show_water: !no_water,
                show_lines,
                show_floor: no_water,
                wave_amp_scale,
                ssaa,
                lock_camera_to_rest_pose: true,
                ..SdfRenderOptions::default()
            };
            let slice_opts = SliceRenderOptions {
                field: slice_field,
                axis: axis.parse::<SliceAxis>()?,
                coord,
                width,
                cmap: cmap.parse::<ColorMap>()?,
                vmin,
                vmax,
                ..SliceRenderOptions::default()
            };
            let vid_cfg = make_video_cfg(fps, apng, mp4, storyboard, frames_dir);
            let summary = render_snapshot_sequence(
                &snapshots_dir,
                brick_art.as_ref(),
                renderer.as_ref(),
                eff_layout,
                &sdf_opts,
                &slice_opts,
                vid_cfg,
                z_ref,
            )?;
            if json_mode {
                emit_json(&summary)
            } else {
                println!(
                    "Rendered sequence from {} ({} frames, {}x{} @ {} fps): apng={:?} mp4={:?} storyboard={:?}",
                    snapshots_dir.display(),
                    summary.frame_count,
                    summary.width,
                    summary.height,
                    summary.fps,
                    summary.apng,
                    summary.mp4,
                    summary.storyboard
                );
                Ok(())
            }
        }
    }
}

fn print_validate_outcome(out: &SuiteOutcome) {
    println!(
        "=== {} — {} ({}, {:.2}s) ===",
        out.suite, out.title, out.backend, out.wall_s
    );
    for c in &out.checks {
        let tag = if c.status == "pass" { "PASS" } else { "FAIL" };
        println!("  [{tag}] {}", c.text);
    }
    let n_pass = out.checks.iter().filter(|c| c.status == "pass").count();
    let status = if out.passed { "OK" } else { "FAILED" };
    println!(
        "Summary: {} {} ({}/{} checks, {:.2}s)",
        out.suite,
        status,
        n_pass,
        out.checks.len(),
        out.wall_s
    );
}

fn run_validate(backend_arg: BackendArg, json_mode: bool, cmd: ValidateCmd) -> Result<(), String> {
    let backend = backend_arg.resolve(false);
    match cmd {
        ValidateCmd::List => {
            let suites = list_suites();
            if json_mode {
                emit_json(&json!({ "suites": suites }))
            } else {
                for s in suites {
                    let gpu = if s.supports_gpu_bench { " [gpu-bench]" } else { "" };
                    println!("{:<20} {:<5} {:<8} {}{}", s.id, s.tier, s.solver, s.title, gpu);
                }
                Ok(())
            }
        }
        ValidateCmd::Run {
            suite,
            json_out,
            bench_gpu,
            repo_root,
        } => {
            let root = resolve_repo_root(repo_root.as_deref())?;
            let out = run_suite(
                &suite,
                &ValidateOptions {
                    repo_root: root,
                    backend,
                    bench_gpu,
                    json_out,
                },
            )?;
            if json_mode {
                emit_json(&out)?;
            } else {
                print_validate_outcome(&out);
            }
            if out.passed {
                Ok(())
            } else {
                Err(format!("validation suite `{}` failed", out.suite))
            }
        }
        ValidateCmd::All {
            tier,
            only,
            bench_gpu,
            fail_fast,
            repo_root,
        } => {
            let root = resolve_repo_root(repo_root.as_deref())?;
            let selected: Vec<&str> = if let Some(only_str) = &only {
                let ids: Vec<&str> = only_str
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                for id in &ids {
                    if find_suite(id).is_none() {
                        return Err(format!("unknown validation suite `{id}`"));
                    }
                }
                ids
            } else {
                list_suites()
                    .iter()
                    .filter(|s| tier != ValidateTierArg::Fast || s.tier == "fast")
                    .map(|s| s.id)
                    .collect()
            };

            let mut outcomes = Vec::with_capacity(selected.len());
            let mut failed = Vec::new();
            for id in selected {
                let info = find_suite(id).unwrap();
                let out = run_suite(
                    id,
                    &ValidateOptions {
                        repo_root: root.clone(),
                        backend,
                        bench_gpu: bench_gpu && info.supports_gpu_bench,
                        json_out: None,
                    },
                )?;
                if !json_mode {
                    print_validate_outcome(&out);
                }
                if !out.passed {
                    failed.push(id.to_string());
                    outcomes.push(out);
                    if fail_fast {
                        break;
                    }
                } else {
                    outcomes.push(out);
                }
            }
            if json_mode {
                emit_json(&json!({
                    "passed": failed.is_empty(),
                    "failed": failed,
                    "suites": outcomes,
                }))?;
            }
            if failed.is_empty() {
                Ok(())
            } else {
                Err(format!(
                    "{} validation suite(s) failed: {}",
                    failed.len(),
                    failed.join(", ")
                ))
            }
        }
    }
}

fn user_home_dir() -> Result<PathBuf, String> {
    if let Some(h) = std::env::var_os("HOME")
        && !h.is_empty()
    {
        return Ok(PathBuf::from(h));
    }
    if let Some(h) = std::env::var_os("USERPROFILE")
        && !h.is_empty()
    {
        return Ok(PathBuf::from(h));
    }
    Err("could not determine home directory ($HOME is unset); pass --dir <path>".to_string())
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn find_on_path(bin_name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let cand = dir.join(bin_name);
        if is_executable_file(&cand) {
            return Some(cand);
        }
    }
    None
}

fn expand_tilde(path: &Path) -> Result<PathBuf, String> {
    let Some(s) = path.to_str() else {
        return Ok(path.to_path_buf());
    };
    if s == "~" {
        return user_home_dir();
    }
    if let Some(rest) = s.strip_prefix("~/") {
        return Ok(user_home_dir()?.join(rest));
    }
    Ok(path.to_path_buf())
}

fn atomic_write_text(dest: &Path, content: &str) -> Result<(), String> {
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let stem = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("SKILL.md");
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    let mut created: Option<(PathBuf, fs::File)> = None;
    for attempt in 0u32..32 {
        let tmp_name = format!(".{stem}.tmp.{pid}.{nanos}.{attempt}");
        let cand = dest
            .parent()
            .map(|p| p.join(&tmp_name))
            .unwrap_or_else(|| PathBuf::from(&tmp_name));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&cand)
        {
            Ok(f) => {
                created = Some((cand, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create temp file {}: {e}", cand.display())),
        }
    }
    let (tmp_path, mut file) = created.ok_or_else(|| {
        format!(
            "failed to allocate unique temporary file for {}",
            dest.display()
        )
    })?;
    if let Err(e) = file.write_all(content.as_bytes()).and_then(|()| file.flush()) {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("write {}: {e}", tmp_path.display()));
    }
    drop(file);
    if let Err(e) = fs::rename(&tmp_path, dest) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("install {}: {e}", dest.display()));
    }
    Ok(())
}

fn workflow_step_variants(schema: &serde_json::Value) -> Vec<(String, &serde_json::Value)> {
    let defs = schema
        .get("definitions")
        .or_else(|| schema.get("$defs"))
        .and_then(|v| v.as_object());
    let Some(ws) = defs.and_then(|d| d.get("WorkflowStep")) else {
        return Vec::new();
    };
    let Some(variants) = ws
        .get("oneOf")
        .or_else(|| ws.get("anyOf"))
        .and_then(|v| v.as_array())
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(variants.len());
    for variant in variants {
        let op_prop = variant.get("properties").and_then(|p| p.get("op"));
        let op_name = op_prop
            .and_then(|p| p.get("const").and_then(|v| v.as_str()))
            .or_else(|| {
                op_prop
                    .and_then(|p| p.get("enum"))
                    .and_then(|e| e.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|v| v.as_str())
            });
        if let Some(op) = op_name {
            out.push((op.to_string(), variant));
        }
    }
    out
}

fn collect_referenced_defs(
    node: &serde_json::Value,
    all_defs: &serde_json::Map<String, serde_json::Value>,
    collected: &mut serde_json::Map<String, serde_json::Value>,
) {
    match node {
        serde_json::Value::Array(items) => {
            for item in items {
                collect_referenced_defs(item, all_defs, collected);
            }
        }
        serde_json::Value::Object(map) => {
            if let Some(ref_str) = map.get("$ref").and_then(|v| v.as_str()) {
                let def_name = ref_str
                    .strip_prefix("#/definitions/")
                    .or_else(|| ref_str.strip_prefix("#/$defs/"));
                if let Some(name) = def_name
                    && !collected.contains_key(name)
                    && let Some(def_val) = all_defs.get(name)
                {
                    collected.insert(name.to_string(), def_val.clone());
                    collect_referenced_defs(def_val, all_defs, collected);
                }
            }
            for val in map.values() {
                collect_referenced_defs(val, all_defs, collected);
            }
        }
        _ => {}
    }
}

fn emit_workflow_op_list(schema: &serde_json::Value, json_mode: bool) -> Result<(), String> {
    let variants = workflow_step_variants(schema);
    if json_mode {
        let items: Vec<serde_json::Value> = variants
            .iter()
            .map(|(op, variant)| {
                let desc = variant
                    .get("description")
                    .and_then(|v| v.as_str())
                    .and_then(|s| s.lines().next())
                    .map(str::trim)
                    .unwrap_or("");
                json!({ "op": op, "description": desc })
            })
            .collect();
        return emit_json(&json!({ "count": items.len(), "ops": items }));
    }
    for (op, variant) in &variants {
        let desc = variant
            .get("description")
            .and_then(|v| v.as_str())
            .and_then(|s| s.lines().next())
            .map(str::trim)
            .unwrap_or("");
        if desc.is_empty() {
            println!("{op}");
        } else {
            println!("{op:<28} {desc}");
        }
    }
    Ok(())
}

fn emit_workflow_op_schema(schema: &serde_json::Value, op_query: &str) -> Result<(), String> {
    let target = op_query.trim();
    let variants = workflow_step_variants(schema);
    let Some((_, variant)) = variants.iter().find(|(op, _)| op == target) else {
        let suggestions: Vec<&str> = if target.is_empty() {
            Vec::new()
        } else {
            let target_lc = target.to_ascii_lowercase();
            variants
                .iter()
                .filter(|(op, _)| {
                    let op_lc = op.to_ascii_lowercase();
                    op_lc.contains(&target_lc)
                        || target_lc
                            .split('.')
                            .any(|part| !part.is_empty() && op_lc.contains(part))
                })
                .map(|(op, _)| op.as_str())
                .collect()
        };
        if !suggestions.is_empty() {
            return Err(format!(
                "unknown workflow op `{target}` (closest matches: {})",
                suggestions.join(", ")
            ));
        }
        let all_ops: Vec<&str> = variants.iter().map(|(op, _)| op.as_str()).collect();
        return Err(format!(
            "unknown workflow op `{target}` (available: {})",
            all_ops.join(", ")
        ));
    };

    let (defs_key, all_defs_opt) = if let Some(defs) = schema.get("definitions").and_then(|v| v.as_object()) {
        ("definitions", Some(defs))
    } else if let Some(defs) = schema.get("$defs").and_then(|v| v.as_object()) {
        ("$defs", Some(defs))
    } else {
        ("definitions", None)
    };

    let mut referenced_defs = serde_json::Map::new();
    if let Some(all_defs) = all_defs_opt {
        collect_referenced_defs(variant, all_defs, &mut referenced_defs);
    }

    let mut payload = serde_json::Map::new();
    payload.insert("op".to_string(), json!(target));
    payload.insert("schema".to_string(), (*variant).clone());
    if !referenced_defs.is_empty() {
        payload.insert(
            defs_key.to_string(),
            serde_json::Value::Object(referenced_defs),
        );
    }
    emit_json(&serde_json::Value::Object(payload))
}

fn run_skill(
    install: bool,
    target: Option<SkillTarget>,
    explicit_dir: Option<&Path>,
    json_mode: bool,
) -> Result<(), String> {
    if !install && target.is_none() && explicit_dir.is_none() {
        if json_mode {
            return emit_json(&json!({
                "name": "laminate-physics-cli",
                "bytes": SKILL_MD.len(),
                "skill_markdown": SKILL_MD,
            }));
        }
        print!("{SKILL_MD}");
        return Ok(());
    }

    let destinations: Vec<PathBuf> = if let Some(dir) = explicit_dir {
        vec![expand_tilde(dir)?.join("SKILL.md")]
    } else {
        let home = user_home_dir()?;
        match target.unwrap_or(SkillTarget::Agents) {
            SkillTarget::Agents => {
                vec![home.join(".agents/skills/laminate-physics-cli/SKILL.md")]
            }
            SkillTarget::Claude => {
                vec![home.join(".claude/skills/laminate-physics-cli/SKILL.md")]
            }
            SkillTarget::Gemini => {
                vec![home.join(".gemini/config/skills/laminate-physics-cli/SKILL.md")]
            }
            SkillTarget::All => vec![
                home.join(".agents/skills/laminate-physics-cli/SKILL.md"),
                home.join(".claude/skills/laminate-physics-cli/SKILL.md"),
                home.join(".gemini/config/skills/laminate-physics-cli/SKILL.md"),
            ],
        }
    };

    for dest in &destinations {
        atomic_write_text(dest, SKILL_MD)?;
    }

    if json_mode {
        emit_json(&json!({
            "name": "laminate-physics-cli",
            "bytes": SKILL_MD.len(),
            "installed": destinations,
        }))
    } else {
        for dest in &destinations {
            println!("Installed laminate-physics-cli skill to {}", dest.display());
        }
        Ok(())
    }
}

fn run_doctor(backend_arg: BackendArg, strict: bool, json_mode: bool) -> Result<(), String> {
    let version = option_env!("CARGO_PKG_VERSION").unwrap_or("0.1.0");
    let exe_path = std::env::current_exe().ok();
    let path_lamx = find_on_path("lamx");
    let path_matches_exe = match (&exe_path, &path_lamx) {
        (Some(a), Some(b)) => {
            matches!((fs::canonicalize(a), fs::canonicalize(b)), (Ok(ca), Ok(cb)) if ca == cb)
        }
        _ => false,
    };

    let rt = Runtime::new(backend_arg.resolve(true)).map_err(|e| e.to_string())?;
    let active_backend = rt.backend().to_string();
    let device_name = rt.device_name().to_string();
    let gpu_available = rt.backend() == lam_rt::ActiveBackend::Metal;

    let validation_root = resolve_repo_root(None);
    let ffmpeg_path = find_on_path("ffmpeg");
    let stage_info = StageClient::resolve(None).ok().map(|c| {
        let reachable = c.is_reachable();
        (c.socket_path, reachable)
    });

    if json_mode {
        emit_json(&json!({
            "version": version,
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "exe_path": exe_path,
            "path_lamx": path_lamx,
            "path_matches_exe": path_matches_exe,
            "active_backend": active_backend,
            "device_name": device_name,
            "gpu_available": gpu_available,
            "validation_data_root": validation_root.as_ref().ok(),
            "validation_data_error": validation_root.as_ref().err(),
            "ffmpeg_available": ffmpeg_path.is_some(),
            "ffmpeg_path": ffmpeg_path,
            "lam_stage_socket": stage_info.as_ref().map(|(p, _)| p),
            "lam_stage_reachable": stage_info.as_ref().map(|(_, r)| *r).unwrap_or(false),
            "skill_embedded_bytes": SKILL_MD.len(),
        }))?;
    } else {
        println!(
            "lamx {version} ({}/{})",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        if let Some(exe) = &exe_path {
            println!("  [ok]   executable: {}", exe.display());
        }
        match (&path_lamx, path_matches_exe) {
            (Some(p), true) => println!("  [ok]   $PATH:      {} (matches current exe)", p.display()),
            (Some(p), false) => println!(
                "  [info] $PATH:      {} (differs from current exe)",
                p.display()
            ),
            (None, _) => println!(
                "  [info] $PATH:      `lamx` not found on $PATH (install via `bazel run -c opt //:install_lamx`)"
            ),
        }
        println!(
            "  [ok]   backend:    {} ({})",
            active_backend, device_name
        );
        match &validation_root {
            Ok(root) => println!("  [ok]   validation: {}", root.display()),
            Err(err) => println!("  [warn] validation: {err}"),
        }
        match &ffmpeg_path {
            Some(p) => println!("  [ok]   ffmpeg:     {} (--mp4 & --apng enabled)", p.display()),
            None => println!(
                "  [info] ffmpeg:     not found on $PATH (built-in pure-Rust --apng & --storyboard work without ffmpeg)"
            ),
        }
        match &stage_info {
            Some((sock, true)) => println!("  [ok]   Lam Studio: reachable at {}", sock.display()),
            Some((sock, false)) => println!(
                "  [info] Lam Studio: not running ({}); headless `lamx render` still works everywhere",
                sock.display()
            ),
            None => println!("  [info] Lam Studio: unavailable"),
        }
        println!(
            "  [ok]   skill:      embedded ({} bytes; run `lamx skill --install`)",
            SKILL_MD.len()
        );
    }

    if strict {
        if let Err(err) = validation_root {
            return Err(format!("doctor --strict failed: {err}"));
        }
    }
    Ok(())
}
