//! Native Rust validation & scorecard suite runners (`lamx validate`).
//!
//! Replaces ad-hoc Python `ctypes` / `lam compile` / `clang` subprocess harnesses with
//! compiled C99 + Apple Metal Rust bindings while emitting the exact structured JSON
//! schemas and `[PASS]` / `[FAIL]` status lines expected by `crates/lam-scorecard`.

pub mod cad_seakeeping;
pub mod dambreak;
pub mod hull_cad;
pub mod hullwave_coupled;
pub mod hullwave_foiling_efd;
pub mod hullwave_grad;
pub mod hullwave_grad_td;
pub mod hullwave_m1;
pub mod hullwave_rk4;
pub mod hullwave_seakeeping;
pub mod hullwave_steady;
pub mod hullwave_surface;
pub mod hullwave_vlm;
pub mod hullwave_vlm_grad;
pub mod hummingbird;
pub mod hydro_m1;
pub mod lbm_sdf;
pub mod les_tandem;
pub mod les_tgv;
pub mod lit_pass2;
pub mod lit_potential;
pub mod lit_viscous;
pub mod local_fields;
pub mod m1;
pub mod mms_consistency;
pub mod prop_cad;
pub mod roll_hulme;
pub mod sdf_grid;
pub mod self_propulsion;
pub mod solution_verification;
pub mod stokes2;
pub mod stretched_grid;
pub mod strip;
pub mod u1_foil;
pub mod vlm_unsteady;
pub mod vof_swirl;
pub mod vv_uq_ensemble;

pub use lam_vv::e1;
pub use lam_vv::vv_convergence;
pub use lam_vv::vv_metrics;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use lam_rt::Backend;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const VALIDATE_GUIDE_MD: &str = r#"# Native Rust Validation & Scorecard Runners (`lamx validate`)

Runs Laminate Physics empirical & analytical validation suites directly on compiled C99 and
Apple Metal bindings in a single process — zero Python `ctypes`, zero `lam compile` subprocesses,
and zero `clang` invocations — emitting the exact JSON schemas and `[PASS]` / `[FAIL]` status
lines consumed by `crates/lam-scorecard` (`bazel run //crates/lam-scorecard:scorecard`).

## Commands

```bash
# List all registered Rust validation suites
lamx validate list

# Run a single suite (optionally benchmarking Apple Metal GPU vs C99 CPU parity)
lamx validate run strip --bench-gpu --json-out /tmp/strip.json
lamx validate run self_propulsion --bench-gpu --json-out /tmp/self_prop.json
lamx validate run hullwave_grad
lamx validate run hullwave_grad_td
lamx validate run hullwave_m1 --bench-gpu
lamx validate run hullwave_rk4 --bench-gpu
lamx validate run hullwave_coupled --bench-gpu
lamx validate run hullwave_steady --bench-gpu
lamx validate run hullwave_surface --bench-gpu
lamx validate run hullwave_foiling_efd --bench-gpu
lamx validate run hullwave_seakeeping --bench-gpu
lamx validate run hullwave_vlm
lamx validate run hullwave_vlm_grad
lamx validate run hull_cad --bench-gpu
lamx validate run prop_cad --bench-gpu
lamx validate run m1 --bench-gpu
lamx validate run dambreak --bench-gpu
lamx validate run vof_swirl --bench-gpu --json-out lam_vof/convergence_results.json
lamx validate run les_tgv --bench-gpu --json-out lam_les/tgv_validation_results.json
lamx validate run les_tandem --bench-gpu --json-out lam_les/tandem_wake_results.json
lamx validate run lbm_sdf --bench-gpu
lamx validate run sdf_grid --bench-gpu
lamx validate run local_fields --bench-gpu
lamx validate run u1_foil --bench-gpu
lamx validate run stokes2
lamx validate run vlm_unsteady
lamx validate run roll_hulme --bench-gpu
lamx validate run hullwave_cad_seakeeping --bench-gpu
lamx validate run lit_potential --bench-gpu
lamx validate run lit_viscous --bench-gpu
lamx validate run lit_pass2 --bench-gpu
lamx validate run stretched_grid --bench-gpu
lamx validate run hummingbird --bench-gpu
lamx validate run solution_verification --json-out /tmp/soln_verif.json
lamx validate run mms_consistency --json-out /tmp/mms.json
lamx validate run hydro_m1
lamx validate run uq_ensemble --bench-gpu --json-out /tmp/uq.json

# Run all fast Rust validation suites in a single process
lamx validate all --tier fast
```

## Scorecard Integration

`//crates/lam-scorecard:scorecard` executes any Rust-backed suite directly via `--runner rust` (or
`--runner auto` when `LAMX_BIN` / `bazel-bin/crates/lamx/lamx` is present):

```bash
bazel run //crates/lam-scorecard:scorecard -- run --runner rust --only strip,self_propulsion,hullwave_vlm_grad
```
"#;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SuiteInfo {
    pub id: &'static str,
    pub title: &'static str,
    pub solver: &'static str,
    pub tier: &'static str,
    pub supports_gpu_bench: bool,
    pub default_result_path: Option<&'static str>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CheckLine {
    pub status: String,
    pub text: String,
}

impl CheckLine {
    pub fn pass(text: impl Into<String>) -> Self {
        Self {
            status: "pass".to_string(),
            text: text.into(),
        }
    }

    pub fn fail(text: impl Into<String>) -> Self {
        Self {
            status: "fail".to_string(),
            text: text.into(),
        }
    }

    pub fn check(ok: bool, text: impl Into<String>) -> Self {
        if ok {
            Self::pass(text)
        } else {
            Self::fail(text)
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SuiteOutcome {
    pub suite: String,
    pub title: String,
    pub backend: String,
    pub passed: bool,
    pub wall_s: f64,
    pub checks: Vec<CheckLine>,
    pub json_result: Value,
}

#[derive(Clone, Debug)]
pub struct ValidateOptions {
    pub repo_root: PathBuf,
    pub backend: Backend,
    pub bench_gpu: bool,
    pub json_out: Option<PathBuf>,
}

pub const SUITES: &[SuiteInfo] = &[
    SuiteInfo {
        id: "strip",
        title: "6-DOF strip theory vs Journée Wigley IV and ITTC S-175",
        solver: "strip",
        tier: "fast",
        supports_gpu_bench: true,
        default_result_path: Some("validation/results/seakeeping_strip_validation.json"),
    },
    SuiteInfo {
        id: "self_propulsion",
        title: "JBC Case 1.5a self-propulsion point and actuator disk",
        solver: "prop",
        tier: "fast",
        supports_gpu_bench: true,
        default_result_path: Some("validation/results/self_propulsion_lamp.json"),
    },
    SuiteInfo {
        id: "hullwave_grad",
        title: "@grad steady wave drag, 2-DOF equilibrium & SDF shape optimization vs FD",
        solver: "hw_ad",
        tier: "fast",
        supports_gpu_bench: false,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hullwave_vlm_grad",
        title: "@grad vortex-lattice hydrofoil validation and co-design (Tests 1-7)",
        solver: "hw_ad",
        tier: "fast",
        supports_gpu_bench: false,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hull_cad",
        title: "Variational B-spline hull CAD, watertight STL & direct Newton SDF bake",
        solver: "geometry",
        tier: "fast",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "prop_cad",
        title: "Watertight 5-face propeller CAD & GPU/CPU mesh-to-SDFBrick bake",
        solver: "geometry",
        tier: "fast",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "m1",
        title: "M1 mesh SE(3) hydrostatics (Wigley, Scribanti, Southampton NPL R71)",
        solver: "hydro",
        tier: "fast",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hullwave_vlm",
        title: "M7 vortex-lattice foils: thin-aerofoil, elliptic wing, added mass, Wagner, Theodorsen, free surface, 6-DOF",
        solver: "hullwave",
        tier: "fast",
        supports_gpu_bench: false,
        default_result_path: None,
    },
    SuiteInfo {
        id: "solution_verification",
        title: "Formal 3-grid solution verification (p~, mixed extrapolation, Roache GCI E4, iterative & temporal sensitivity)",
        solver: "multi",
        tier: "fast",
        supports_gpu_bench: false,
        default_result_path: None,
    },
    SuiteInfo {
        id: "mms_consistency",
        title: "Method of Manufactured Solutions (MMS) and BC/symmetry/domain/shift consistency for interfoam and hullwave",
        solver: "multi",
        tier: "fast",
        supports_gpu_bench: false,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hydro_m1",
        title: "M1 analytic hydrostatics & Scribanti box-barge GZ gates",
        solver: "hydro",
        tier: "fast",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "uq_ensemble",
        title: "Input UQ LHS ensembles & @grad sensitivity ranking against E1 (JBC self-propulsion, Journée Wigley IV strip)",
        solver: "multi",
        tier: "fast",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "stokes2",
        title: "2nd-order finite-depth Stokes + Wheeler wave kinematics, Zakharov O((kA)^3) BC & cut-cell RHS parity",
        solver: "hullwave",
        tier: "fast",
        supports_gpu_bench: false,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hullwave_grad_td",
        title: "@grad time-domain 6-DOF cut-cell seakeeping vs buoyancy, decay, RAOs, and Revolve VJP finite differences",
        solver: "hw_ad",
        tier: "fast",
        supports_gpu_bench: false,
        default_result_path: None,
    },
    SuiteInfo {
        id: "dambreak",
        title: "3D two-phase MYC-PLIC dam-break bore collapse, VOF mass & falling-block momentum check",
        solver: "interfoam",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "vof_swirl",
        title: "LeVeque (1996) 3D swirling sphere MYC-PLIC VOF advection & grid convergence (64-128 cubed)",
        solver: "vof",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: Some("lam_vof/convergence_results.json"),
    },
    SuiteInfo {
        id: "les_tgv",
        title: "3D Taylor-Green vortex Re=1600 HRR-D3Q19 Vreman/WALE LES vs spectral DNS (64-128 cubed)",
        solver: "les",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: Some("lam_les/tgv_validation_results.json"),
    },
    SuiteInfo {
        id: "les_tandem",
        title: "Phase 2 hydrofoil tip-vortex wake & tandem aft-stabilizer downwash benchmark (221k-332k cells)",
        solver: "les",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: Some("lam_les/tandem_wake_results.json"),
    },
    SuiteInfo {
        id: "lbm_sdf",
        title: "3D SDF-brick & Bouzidi curved-wall LBM validation: sub-cell sphere, H105 hydrofoil, Wigley brick",
        solver: "les",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "vlm_unsteady",
        title: "Unsteady hydrofoil VLM: Newman free-surface A33, Theodorsen plunge/pitch, Sears gust & RK4 coupling",
        solver: "hullwave",
        tier: "fast",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "roll_hulme",
        title: "Hulme hemisphere radiation, DTMB 5512 roll damping, DSYHS added resistance & ACE JONSWAP roll",
        solver: "hullwave",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hullwave_cad_seakeeping",
        title: "M8 CAD hulls: KCS Case 2.10, DTMB 5512 roll decay, DTMB 5415 oblique & short-crested JONSWAP",
        solver: "hullwave",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: Some("validation/results/hullwave_m8_cad_seakeeping_efd.json"),
    },
    SuiteInfo {
        id: "lit_potential",
        title: "Literature pass 1: hydrostatics (Series 60, S-175, Fridsma A, DSYHS) and nonlinear potential flow vs towing tanks",
        solver: "multi",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "sdf_grid",
        title: "3D SDF grid-convergence studies A-F (LBM Wigley/H105 & InterFoam two-phase Wigley/H105+T-strut/stretched)",
        solver: "interfoam",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "local_fields",
        title: "Local surface Cp(x), wall shear Cf(x), stern wake u/U0 & pressure/friction drag splits",
        solver: "interfoam",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "u1_foil",
        title: "U1 viscous hydrofoils: NACA 0012/2412, Helmbold wings, AMC NACA 0009, submerged foil",
        solver: "interfoam",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "lit_pass2",
        title: "Literature pass 2: wings and rudders, SWATH, roll decay and drift, planing",
        solver: "multi",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "stretched_grid",
        title: "Stretched grids: C99/Metal parity, hydrostatics, SUBOFF drag, Series 62 in deep water",
        solver: "multi",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "lit_viscous",
        title: "Literature pass 1: SUBOFF, six ship hulls, wet-to-dry transoms, Wadlin foil, KCS / S-175 / Fridsma in waves",
        solver: "multi",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hullwave_coupled",
        title: "M3 coupled 6-DOF acceleration potential, implicit added mass, Airy fade-in & prescribed heave",
        solver: "hullwave",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hummingbird",
        title: "Hummingbird (NACRA F18) vs OpenFOAM v2512 (HB-1 hydro, HB-3b hullwave, HB-5 interfoam, HB-7/8 seakeeping, HB-9 foil polar)",
        solver: "multi",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hullwave_seakeeping",
        title: "M8 seakeeping: GZ, roll decay, oblique/irregular JONSWAP seas, VLM foiling & catamaran 6-DOF",
        solver: "hullwave",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hullwave_foiling_efd",
        title: "Wadlin 1955 submerged foil and 2026 catamaran Hull Vane",
        solver: "hullwave",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hullwave_m1",
        title: "M1 cut-cell Laplace solve: sphere dipole convergence, operator symmetry & 575k GMG benchmark",
        solver: "hullwave",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hullwave_rk4",
        title: "M2-M3 cut-cell Zakharov RK4 free-surface waves, Wigley hydrostatics & sphere d'Alembert",
        solver: "hullwave",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hullwave_steady",
        title: "M4 direct steady solver: exact flat-tank FV Kelvin preconditioner identity & optional Wigley sweep",
        solver: "hullwave",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
    SuiteInfo {
        id: "hullwave_surface",
        title: "M6 clipped-surface hydrostatics, degree-3 harmonic WLS, sphere added mass, Kajitani Wigley, Wigley IV RAOs & NPL 4b transom",
        solver: "hullwave",
        tier: "full",
        supports_gpu_bench: true,
        default_result_path: None,
    },
];

pub fn list_suites() -> &'static [SuiteInfo] {
    SUITES
}

pub fn find_suite(id: &str) -> Option<&'static SuiteInfo> {
    SUITES.iter().find(|s| s.id == id)
}

/// Resolves the root directory containing `validation/baselines.json`.
/// Checks, in priority order:
/// 1. Explicit `--repo-root <path>` override
/// 2. `LAMX_DATA_DIR` environment variable
/// 3. Bazel's `BUILD_WORKSPACE_DIRECTORY` (`bazel run`)
/// 4. Walking up from the current working directory (inside a repo checkout)
/// 5. Installed prefix layouts relative to the running `lamx` executable
///    (`<exe_dir>/../share/lamx`, `<exe_dir>/share/lamx`, `<exe_dir>`)
/// 6. Bazel's `TEST_SRCDIR` (`bazel test`)
pub fn resolve_repo_root(explicit: Option<&Path>) -> Result<PathBuf, String> {
    let exe = std::env::current_exe().ok();
    resolve_repo_root_with_exe(explicit, exe.as_deref())
}

fn has_validation_data(dir: &Path) -> bool {
    dir.join("validation/baselines.json").is_file()
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    let val = std::env::var_os(key)?;
    if val.is_empty() || val.to_string_lossy().trim().is_empty() {
        return None;
    }
    Some(PathBuf::from(val))
}

pub fn resolve_repo_root_with_exe(
    explicit: Option<&Path>,
    exe: Option<&Path>,
) -> Result<PathBuf, String> {
    let data_dir = non_empty_env_path("LAMX_DATA_DIR");
    let workspace_dir = non_empty_env_path("BUILD_WORKSPACE_DIRECTORY");
    let cwd = std::env::current_dir().ok();
    let test_srcdir = non_empty_env_path("TEST_SRCDIR");
    resolve_repo_root_from(
        explicit,
        data_dir.as_deref(),
        workspace_dir.as_deref(),
        cwd.as_deref(),
        exe,
        test_srcdir.as_deref(),
    )
}

/// Pure, side-effect-free resolution helper used by [`resolve_repo_root`] and unit tests.
pub fn resolve_repo_root_from(
    explicit: Option<&Path>,
    data_dir: Option<&Path>,
    workspace_dir: Option<&Path>,
    cwd: Option<&Path>,
    exe: Option<&Path>,
    test_srcdir: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if has_validation_data(p) {
            return Ok(p.to_path_buf());
        }
        return Err(format!(
            "repo root `{}` does not contain validation/baselines.json",
            p.display()
        ));
    }

    if let Some(p) = data_dir {
        if has_validation_data(p) {
            return Ok(p.to_path_buf());
        }
        return Err(format!(
            "LAMX_DATA_DIR `{}` does not contain validation/baselines.json (point it at the parent directory containing `validation/`)",
            p.display()
        ));
    }

    if let Some(p) = workspace_dir
        && has_validation_data(p)
    {
        return Ok(p.to_path_buf());
    }

    if let Some(cwd_path) = cwd {
        let mut cur = Some(cwd_path);
        while let Some(dir) = cur {
            if has_validation_data(dir) {
                return Ok(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }

    if let Some(exe_path) = exe {
        let mut exe_candidates = vec![exe_path.to_path_buf()];
        if let Ok(canon) = fs::canonicalize(exe_path)
            && canon != exe_path
        {
            exe_candidates.push(canon);
        }
        for path in exe_candidates {
            if let Some(exe_dir) = path.parent() {
                if let Some(prefix) = exe_dir.parent() {
                    let share = prefix.join("share").join("lamx");
                    if has_validation_data(&share) {
                        return Ok(share);
                    }
                }
                let local_share = exe_dir.join("share").join("lamx");
                if has_validation_data(&local_share) {
                    return Ok(local_share);
                }
                if has_validation_data(exe_dir) {
                    return Ok(exe_dir.to_path_buf());
                }
            }
        }
    }

    if let Some(base) = test_srcdir {
        for candidate in [
            base.join("_main"),
            base.join("laminate_physics"),
            base.to_path_buf(),
        ] {
            if has_validation_data(&candidate) {
                return Ok(candidate);
            }
        }
    }

    Err(
        "could not locate validation data containing validation/baselines.json; pass --repo-root <path>, set LAMX_DATA_DIR, or install via `bazel run -c opt //:install_lamx`"
            .to_string(),
    )
}

pub fn run_suite(id: &str, opts: &ValidateOptions) -> Result<SuiteOutcome, String> {
    let info = find_suite(id).ok_or_else(|| {
        let known: Vec<&str> = SUITES.iter().map(|s| s.id).collect();
        format!(
            "unknown validation suite `{id}` (available: {})",
            known.join(", ")
        )
    })?;

    let t0 = Instant::now();
    let (backend, checks, json_result) = match id {
        "strip" => strip::run(opts)?,
        "self_propulsion" => self_propulsion::run(opts)?,
        "hullwave_grad" => hullwave_grad::run(opts)?,
        "hullwave_vlm" => hullwave_vlm::run(opts)?,
        "hullwave_vlm_grad" => hullwave_vlm_grad::run(opts)?,
        "hull_cad" => hull_cad::run(opts)?,
        "prop_cad" => prop_cad::run(opts)?,
        "m1" => m1::run(opts)?,
        "solution_verification" => solution_verification::run(opts)?,
        "mms_consistency" => mms_consistency::run(opts)?,
        "hydro_m1" => hydro_m1::run(opts)?,
        "uq_ensemble" => vv_uq_ensemble::run(opts)?,
        "stokes2" => stokes2::run(opts)?,
        "hullwave_grad_td" => hullwave_grad_td::run(opts)?,
        "vof_swirl" => vof_swirl::run(opts)?,
        "dambreak" => dambreak::run(opts)?,
        "les_tgv" => les_tgv::run(opts)?,
        "les_tandem" => les_tandem::run(opts)?,
        "lbm_sdf" => lbm_sdf::run(opts)?,
        "vlm_unsteady" => vlm_unsteady::run(opts)?,
        "roll_hulme" => roll_hulme::run(opts)?,
        "hullwave_cad_seakeeping" => cad_seakeeping::run(opts)?,
        "lit_potential" => lit_potential::run(opts)?,
        "sdf_grid" => sdf_grid::run(opts)?,
        "local_fields" => local_fields::run(opts)?,
        "u1_foil" => u1_foil::run(opts)?,
        "lit_pass2" => lit_pass2::run(opts)?,
        "stretched_grid" => stretched_grid::run(opts)?,
        "lit_viscous" => lit_viscous::run(opts)?,
        "hullwave_coupled" => hullwave_coupled::run(opts)?,
        "hummingbird" => hummingbird::run(opts)?,
        "hullwave_seakeeping" => hullwave_seakeeping::run(opts)?,
        "hullwave_foiling_efd" => hullwave_foiling_efd::run(opts)?,
        "hullwave_m1" => hullwave_m1::run(opts)?,
        "hullwave_rk4" => hullwave_rk4::run(opts)?,
        "hullwave_steady" => hullwave_steady::run(opts)?,
        "hullwave_surface" => hullwave_surface::run(opts)?,
        _ => unreachable!(),
    };
    let wall_s = t0.elapsed().as_secs_f64();
    let passed = checks.iter().all(|c| c.status == "pass");

    if let Some(out_path) = &opts.json_out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
        let body = if id == "vof_swirl" {
            // Keep large 128x128 slice matrices compact (matching lam_vof/convergence_results.json).
            serde_json::to_string(&json_result).map_err(|e| e.to_string())?
        } else {
            serde_json::to_string_pretty(&json_result).map_err(|e| e.to_string())?
        };
        fs::write(out_path, format!("{body}\n"))
            .map_err(|e| format!("write {}: {e}", out_path.display()))?;
    }

    Ok(SuiteOutcome {
        suite: info.id.to_string(),
        title: info.title.to_string(),
        backend,
        passed,
        wall_s,
        checks,
        json_result,
    })
}

/// Propagating max that preserves `NaN` instead of IEEE 754 `maxNum` swallowing it.
#[inline]
pub fn max_or_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// Computes `(coarse_max_abs_diff, fine_pool_max_abs_diff)` between two format-v2 `SdfBrickArtifact`s,
/// preserving `NaN` via [`max_or_nan`] and comparing every active fine narrow-band block by `(bx, by, bz)`
/// slot mapping (so slot permutation on GPU cannot mask or falsely flag voxel differences).
pub(crate) fn sdf_brick_parity_diff(
    a: &lam_artifacts::SdfBrickArtifact,
    b: &lam_artifacts::SdfBrickArtifact,
) -> Result<(f64, f64), String> {
    if a.coarse.len() != b.coarse.len() {
        return Err(format!(
            "SDFBrick coarse length mismatch: {} vs {}",
            a.coarse.len(),
            b.coarse.len()
        ));
    }
    if a.slots.len() != b.slots.len() {
        return Err(format!(
            "SDFBrick slots length mismatch: {} vs {}",
            a.slots.len(),
            b.slots.len()
        ));
    }
    if a.meta.block_size != b.meta.block_size {
        return Err(format!(
            "SDFBrick block_size mismatch: {} vs {}",
            a.meta.block_size, b.meta.block_size
        ));
    }
    let mut coarse_max = 0.0_f64;
    for (&va, &vb) in a.coarse.iter().zip(b.coarse.iter()) {
        coarse_max = max_or_nan(coarse_max, (va as f64 - vb as f64).abs());
    }
    let bs = a.meta.block_size;
    let eb = bs + 2;
    let blk_len = eb * eb * eb;
    let mut pool_max = 0.0_f64;
    for (idx, (&sa, &sb)) in a.slots.iter().zip(b.slots.iter()).enumerate() {
        if (sa >= 0) != (sb >= 0) {
            return Err(format!(
                "SDFBrick active block mismatch at slot {idx}: {sa} vs {sb}"
            ));
        }
        if sa >= 0 {
            let off_a = (sa as usize) * blk_len;
            let off_b = (sb as usize) * blk_len;
            if off_a + blk_len > a.pool.len() || off_b + blk_len > b.pool.len() {
                return Err(format!(
                    "SDFBrick pool out of bounds at slot {idx} (sa={sa}, sb={sb}, blk_len={blk_len})"
                ));
            }
            for k in 0..blk_len {
                let da = a.pool[off_a + k] as f64;
                let db = b.pool[off_b + k] as f64;
                pool_max = max_or_nan(pool_max, (da - db).abs());
            }
        }
    }
    Ok((coarse_max, pool_max))
}

pub(crate) fn load_json(root: &Path, rel: &str) -> Result<Value, String> {
    let path = root.join(rel);
    let txt = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", path.display()))
}

pub(crate) fn round_dp(x: f64, dp: i32) -> f64 {
    let scale = 10.0_f64.powi(dp);
    (x * scale).round() / scale
}

/// Exact ordinary-least-squares quadratic fit `y(x) = c0 + c1*x + c2*x^2` matching `np.polyfit(x, y, 2)[::-1]`.
pub(crate) fn polyfit_quad(xs: &[f64], ys: &[f64]) -> Result<[f64; 3], String> {
    if xs.len() != ys.len() || xs.len() < 3 {
        return Err(format!(
            "polyfit_quad requires matching slices of length >= 3 (got {}, {})",
            xs.len(),
            ys.len()
        ));
    }
    let mut s = [0.0_f64; 5];
    let mut b = [0.0_f64; 3];
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let x2 = x * x;
        s[0] += 1.0;
        s[1] += x;
        s[2] += x2;
        s[3] += x2 * x;
        s[4] += x2 * x2;
        b[0] += y;
        b[1] += x * y;
        b[2] += x2 * y;
    }
    let mut a = [
        [s[0], s[1], s[2], b[0]],
        [s[1], s[2], s[3], b[1]],
        [s[2], s[3], s[4], b[2]],
    ];
    // Gaussian elimination with partial pivoting
    for col in 0..3 {
        let mut piv = col;
        for row in (col + 1)..3 {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        a.swap(col, piv);
        let diag = a[col][col];
        if diag.abs() < 1e-18 {
            return Err("singular normal matrix in polyfit_quad".to_string());
        }
        for row in (col + 1)..3 {
            let f = a[row][col] / diag;
            for k in col..4 {
                a[row][k] -= f * a[col][k];
            }
        }
    }
    let mut c = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut rhs = a[i][3];
        for j in (i + 1)..3 {
            rhs -= a[i][j] * c[j];
        }
        c[i] = rhs / a[i][i];
    }
    Ok(c)
}

pub(crate) fn trapz(ys: &[f64], xs: &[f64]) -> f64 {
    let mut acc = 0.0;
    for i in 1..xs.len().min(ys.len()) {
        acc += 0.5 * (ys[i - 1] + ys[i]) * (xs[i] - xs[i - 1]);
    }
    acc
}

/// Scoped Objective-C `@autoreleasepool` guard on macOS (no-op on other targets) so multi-step
/// Metal loops drain autoreleased `MTLBuffer` references every stage instead of accumulating until exit.
pub(crate) struct AutoreleasePool {
    #[cfg(target_os = "macos")]
    token: *mut std::ffi::c_void,
}

impl AutoreleasePool {
    #[inline]
    pub(crate) fn new() -> Self {
        #[cfg(target_os = "macos")]
        {
            #[link(name = "objc")]
            unsafe extern "C" {
                fn objc_autoreleasePoolPush() -> *mut std::ffi::c_void;
            }
            Self {
                token: unsafe { objc_autoreleasePoolPush() },
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self {}
        }
    }
}

impl Drop for AutoreleasePool {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        {
            #[link(name = "objc")]
            unsafe extern "C" {
                fn objc_autoreleasePoolPop(pool: *mut std::ffi::c_void);
            }
            unsafe { objc_autoreleasePoolPop(self.token) };
        }
    }
}
