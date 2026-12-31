//! Suite registry, V&V taxonomy constants, `Check`, `Ctx`, and `Suite` declarations
//! (1-to-1 Rust port of `scripts/scorecard_suites.py`).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::extractors::Extractor;
use crate::fmt_py::round6;

// Reference types
pub const REF_EFD: &str = "efd";
pub const REF_ANALYTIC: &str = "analytic";
pub const REF_CROSS: &str = "cross-code";
pub const REF_KINDS: &[&str] = &[REF_EFD, REF_ANALYTIC, REF_CROSS];

// V&V categories
pub const VV_CODE: &str = "code_verification";
pub const VV_SOLUTION: &str = "solution_verification";
pub const VV_VALIDATION: &str = "empirical_validation";
pub const VV_KINDS: &[&str] = &[VV_CODE, VV_SOLUTION, VV_VALIDATION];

pub fn vv_label(vv: &str) -> &'static str {
    match vv {
        VV_CODE => "Code verification",
        VV_SOLUTION => "Solution verification",
        VV_VALIDATION => "Empirical validation",
        _ => "",
    }
}

pub fn vv_short(vv: &str) -> &'static str {
    match vv {
        VV_CODE => "Code verif.",
        VV_SOLUTION => "Solution verif.",
        VV_VALIDATION => "Empirical val.",
        _ => "",
    }
}

pub fn vv_for_ref(ref_kind: &str) -> &'static str {
    if ref_kind == REF_EFD {
        VV_VALIDATION
    } else {
        VV_CODE
    }
}

// 4-tier Validation Hierarchy
pub const VAL_TIER_UNIT: &str = "unit";
pub const VAL_TIER_BENCHMARK: &str = "benchmark";
pub const VAL_TIER_SUBSYSTEM: &str = "subsystem";
pub const VAL_TIER_SYSTEM: &str = "system";
pub const VAL_TIERS: &[&str] = &[
    VAL_TIER_UNIT,
    VAL_TIER_BENCHMARK,
    VAL_TIER_SUBSYSTEM,
    VAL_TIER_SYSTEM,
];

pub fn val_tier_label(tier: &str) -> &'static str {
    match tier {
        VAL_TIER_UNIT => "1. Unit problems",
        VAL_TIER_BENCHMARK => "2. Benchmark cases",
        VAL_TIER_SUBSYSTEM => "3. Subsystem cases",
        VAL_TIER_SYSTEM => "4. Complete system",
        _ => "",
    }
}

pub fn val_tier_short(tier: &str) -> &'static str {
    match tier {
        VAL_TIER_UNIT => "Unit",
        VAL_TIER_BENCHMARK => "Benchmark",
        VAL_TIER_SUBSYSTEM => "Subsystem",
        VAL_TIER_SYSTEM => "System",
        _ => "-",
    }
}

// Application pyramids
pub const APP_FOILING: &str = "foiling_multihull";
pub const APP_MONOHULL: &str = "displacement_planing_monohull";
pub const APP_PROPULSION: &str = "self_propelled_vessel";
pub const APP_PYRAMIDS: &[&str] = &[APP_FOILING, APP_MONOHULL, APP_PROPULSION];

// Calibration vs. Validation split
pub const SPLIT_BLIND: &str = "blind_validation";
pub const SPLIT_CALIBRATION: &str = "calibration_dev";
pub const VAL_SPLITS: &[&str] = &[SPLIT_BLIND, SPLIT_CALIBRATION];

pub fn val_split_short(split: &str) -> &'static str {
    match split {
        SPLIT_BLIND => "Blind val.",
        SPLIT_CALIBRATION => "Calib/dev",
        _ => "-",
    }
}

// Measurement specificity ladder
pub const MEAS_L1_GLOBAL: &str = "L1_global";
pub const MEAS_L2_COMPONENT: &str = "L2_component";
pub const MEAS_L3_SURFACE_WAVE: &str = "L3_surface_or_wave";
pub const MEAS_L4_WALL_SHEAR: &str = "L4_wall_shear";
pub const MEAS_L5_FLOW_FIELD: &str = "L5_flow_field";
pub const MEAS_LEVELS: &[&str] = &[
    MEAS_L1_GLOBAL,
    MEAS_L2_COMPONENT,
    MEAS_L3_SURFACE_WAVE,
    MEAS_L4_WALL_SHEAR,
    MEAS_L5_FLOW_FIELD,
];

pub fn meas_level_short(m: &str) -> &'static str {
    match m {
        MEAS_L1_GLOBAL => "L1 Global",
        MEAS_L2_COMPONENT => "L2 Comp.",
        MEAS_L3_SURFACE_WAVE => "L3 Surf/Wave",
        MEAS_L4_WALL_SHEAR => "L4 Shear",
        MEAS_L5_FLOW_FIELD => "L5 Field",
        _ => "",
    }
}

// Test-purpose roles
pub const ROLE_REGRESSION: &str = "regression_stability";
pub const ROLE_ALGORITHM: &str = "algorithm_verification";
pub const ROLE_VALIDATION: &str = "empirical_validation";
pub const ROLE_KINDS: &[&str] = &[ROLE_REGRESSION, ROLE_ALGORITHM, ROLE_VALIDATION];

pub fn role_short(role: &str) -> &'static str {
    match role {
        ROLE_REGRESSION => "Regression",
        ROLE_ALGORITHM => "Algorithm",
        ROLE_VALIDATION => "Empirical",
        _ => "",
    }
}

pub const RUN_FAILED: &str = " — run failed";

pub const SHARED_SOURCES: &[&str] = &["stdlib", "scripts/lam_sim.py", "laminate.toml"];

pub const SOLVER_ORDER: &[(&str, &str)] = &[
    ("hydro", "`lam_hydro` — hydrostatics"),
    ("hullwave", "`lam_hullwave` — nonlinear potential flow, 6-DOF, lifting foils"),
    ("hw_ad", "`lam_hullwave` `@grad` — differentiable steady drag, 6-DOF seakeeping and foil design"),
    ("prop", "`lam_hullwave` propeller and self-propulsion"),
    ("strip", "`lam_seakeeping` strip theory"),
    ("vof", "`lam_vof` — interface advection"),
    ("les", "`lam_les` — single-phase LBM"),
    ("interfoam", "`lam_interfoam` — two-phase viscous"),
    ("seakeeping", "`lam_seakeeping` — two-phase 6-DOF"),
    ("geometry", "CAD and SDF geometry"),
    ("multi", "Multi-solver campaigns"),
];

pub fn solver_sources(solver: &str) -> Option<&'static [&'static str]> {
    match solver {
        "hydro" => Some(&["lam_hydro"]),
        "hullwave" => Some(&["lam_hullwave", "lam_sdf_brick"]),
        "hw_ad" => Some(&["lam_hullwave", "lam_hydro"]),
        "prop" => Some(&["lam_hullwave"]),
        "strip" => Some(&["lam_seakeeping/seakeeping_strip.lay"]),
        "vof" => Some(&["lam_vof"]),
        "les" => Some(&["lam_les", "lam_sdf_brick", "lam_sdf_foil"]),
        "interfoam" => Some(&["lam_interfoam", "lam_sdf_brick", "lam_sdf_foil"]),
        "seakeeping" => Some(&["lam_seakeeping", "lam_sdf_brick", "lam_sdf_foil"]),
        "geometry" => Some(&["lam_cad", "lam_sdf_brick"]),
        "multi" => Some(&[
            "lam_hydro",
            "lam_hullwave",
            "lam_interfoam",
            "lam_seakeeping",
            "lam_les",
            "lam_sdf_brick",
            "lam_sdf_foil",
        ]),
        _ => None,
    }
}

pub fn solver_title(solver: &str) -> Option<&'static str> {
    SOLVER_ORDER
        .iter()
        .find(|(k, _)| *k == solver)
        .map(|(_, t)| *t)
}

#[derive(Clone, Debug)]
pub struct Check {
    pub id: String,
    pub label: String,
    pub measured: Option<f64>,
    pub reference: Option<f64>,
    pub units: String,
    pub error: Option<f64>,
    pub kind: &'static str,
    pub op: &'static str,
    pub target: Option<f64>,
    pub ref_kind: &'static str,
    pub vv: &'static str,
    pub val_tier: &'static str,
    pub val_split: &'static str,
    pub measurement_level: &'static str,
    pub variant: String,
    pub target_source: String,
    pub solver: &'static str,
    pub e4_gci: Option<f64>,
    pub e4_shift_spread: Option<f64>,
    pub e1_uncert: Option<f64>,
    pub uq_input_ci: Option<f64>,
}

impl Check {
    pub fn vv_category(&self) -> &'static str {
        if self.vv.is_empty() {
            vv_for_ref(self.ref_kind)
        } else {
            self.vv
        }
    }

    pub fn status(&self) -> &'static str {
        let Some(target) = self.target else {
            return "info";
        };
        let got = if self.kind == "bound" {
            self.measured
        } else {
            self.error
        };
        let Some(g) = got else {
            return "miss";
        };
        if !g.is_finite() {
            return "miss";
        }
        let mag = if self.kind == "bound" { g } else { g.abs() };
        let tie = (mag - target).abs() <= 1e-9 * mag.abs().max(target.abs());
        let ok = tie || if self.op == "<=" { mag <= target } else { mag >= target };
        if ok { "met" } else { "miss" }
    }

    pub fn to_json(&self) -> Value {
        let mut d = Map::new();
        d.insert("id".to_string(), json!(self.id));
        d.insert("label".to_string(), json!(self.label));
        d.insert("status".to_string(), json!(self.status()));
        d.insert("ref".to_string(), json!(self.ref_kind));
        d.insert("vv".to_string(), json!(self.vv_category()));
        d.insert("kind".to_string(), json!(self.kind));
        for (k, opt) in [
            ("measured", self.measured),
            ("reference", self.reference),
            ("error", self.error),
            ("target", self.target),
            ("e4_gci", self.e4_gci),
            ("e4_shift_spread", self.e4_shift_spread),
            ("e1_uncert", self.e1_uncert),
            ("uq_input_ci", self.uq_input_ci),
        ] {
            if let Some(v) = opt {
                let rv = round6(v);
                if rv.is_finite() {
                    d.insert(k.to_string(), json!(rv));
                }
            }
        }
        for (k, s) in [
            ("units", self.units.as_str()),
            ("variant", self.variant.as_str()),
            ("target_source", self.target_source.as_str()),
            ("solver", self.solver),
            ("val_tier", self.val_tier),
            ("val_split", self.val_split),
            ("measurement_level", self.measurement_level),
        ] {
            if !s.is_empty() {
                d.insert(k.to_string(), json!(s));
            }
        }
        if self.target.is_some() {
            d.insert("op".to_string(), json!(self.op));
        }
        Value::Object(d)
    }

    pub fn with_units(mut self, u: impl Into<String>) -> Self {
        self.units = u.into();
        self
    }
    pub fn with_ref(mut self, r: &'static str) -> Self {
        self.ref_kind = r;
        self
    }
    pub fn with_vv(mut self, v: &'static str) -> Self {
        self.vv = v;
        self
    }
    pub fn with_val_tier(mut self, t: &'static str) -> Self {
        self.val_tier = t;
        self
    }
    pub fn with_val_split(mut self, s: &'static str) -> Self {
        self.val_split = s;
        self
    }
    pub fn with_meas(mut self, m: &'static str) -> Self {
        self.measurement_level = m;
        self
    }
    pub fn with_variant(mut self, v: impl Into<String>) -> Self {
        self.variant = v.into();
        self
    }
    pub fn with_target_source(mut self, s: impl Into<String>) -> Self {
        self.target_source = s.into();
        self
    }
    pub fn with_solver(mut self, s: &'static str) -> Self {
        self.solver = s;
        self
    }
    pub fn with_e4_gci(mut self, v: Option<f64>) -> Self {
        self.e4_gci = v;
        self
    }
    pub fn with_e4_shift(mut self, v: Option<f64>) -> Self {
        self.e4_shift_spread = v;
        self
    }
    pub fn with_e1(mut self, v: Option<f64>) -> Self {
        self.e1_uncert = v;
        self
    }
    pub fn with_uq(mut self, v: Option<f64>) -> Self {
        self.uq_input_ci = v;
        self
    }
}

pub fn rel_err_val(measured: f64, reference: Option<f64>) -> Option<f64> {
    match reference {
        Some(r) if r != 0.0 => Some((measured - r) / r),
        _ => None,
    }
}

pub fn check_rel(
    cid: impl Into<String>,
    label: impl Into<String>,
    measured: f64,
    reference: f64,
    target: Option<f64>,
) -> Check {
    Check {
        id: cid.into(),
        label: label.into(),
        measured: Some(measured),
        reference: Some(reference),
        units: String::new(),
        error: rel_err_val(measured, Some(reference)),
        kind: "rel",
        op: "<=",
        target,
        ref_kind: REF_EFD,
        vv: "",
        val_tier: "",
        val_split: "",
        measurement_level: "",
        variant: String::new(),
        target_source: String::new(),
        solver: "",
        e4_gci: None,
        e4_shift_spread: None,
        e1_uncert: None,
        uq_input_ci: None,
    }
}

pub fn check_missing(
    cid: impl Into<String>,
    label: impl Into<String>,
    reference: Option<f64>,
    target: Option<f64>,
) -> Check {
    Check {
        id: cid.into(),
        label: label.into(),
        measured: None,
        reference,
        units: String::new(),
        error: None,
        kind: "rel",
        op: "<=",
        target,
        ref_kind: REF_EFD,
        vv: "",
        val_tier: "",
        val_split: "",
        measurement_level: "",
        variant: String::new(),
        target_source: String::new(),
        solver: "",
        e4_gci: None,
        e4_shift_spread: None,
        e1_uncert: None,
        uq_input_ci: None,
    }
}

pub fn check_rel_err(
    cid: impl Into<String>,
    label: impl Into<String>,
    err: f64,
    target: Option<f64>,
) -> Check {
    Check {
        id: cid.into(),
        label: label.into(),
        measured: None,
        reference: None,
        units: String::new(),
        error: Some(err),
        kind: "rel",
        op: "<=",
        target,
        ref_kind: REF_EFD,
        vv: "",
        val_tier: "",
        val_split: "",
        measurement_level: "",
        variant: String::new(),
        target_source: String::new(),
        solver: "",
        e4_gci: None,
        e4_shift_spread: None,
        e1_uncert: None,
        uq_input_ci: None,
    }
}

pub fn check_abs(
    cid: impl Into<String>,
    label: impl Into<String>,
    measured: f64,
    reference: f64,
    target: Option<f64>,
) -> Check {
    Check {
        id: cid.into(),
        label: label.into(),
        measured: Some(measured),
        reference: Some(reference),
        units: String::new(),
        error: Some(measured - reference),
        kind: "abs",
        op: "<=",
        target,
        ref_kind: REF_EFD,
        vv: "",
        val_tier: "",
        val_split: "",
        measurement_level: "",
        variant: String::new(),
        target_source: String::new(),
        solver: "",
        e4_gci: None,
        e4_shift_spread: None,
        e1_uncert: None,
        uq_input_ci: None,
    }
}

pub fn check_bound(
    cid: impl Into<String>,
    label: impl Into<String>,
    value: Option<f64>,
    op: &'static str,
    target: f64,
) -> Check {
    Check {
        id: cid.into(),
        label: label.into(),
        measured: value,
        reference: None,
        units: String::new(),
        error: None,
        kind: "bound",
        op,
        target: Some(target),
        ref_kind: REF_EFD,
        vv: "",
        val_tier: "",
        val_split: "",
        measurement_level: "",
        variant: String::new(),
        target_source: String::new(),
        solver: "",
        e4_gci: None,
        e4_shift_spread: None,
        e1_uncert: None,
        uq_input_ci: None,
    }
}

pub fn check_info(
    cid: impl Into<String>,
    label: impl Into<String>,
    measured: f64,
    reference: Option<f64>,
) -> Check {
    Check {
        id: cid.into(),
        label: label.into(),
        measured: Some(measured),
        reference,
        units: String::new(),
        error: rel_err_val(measured, reference),
        kind: "rel",
        op: "<=",
        target: None,
        ref_kind: REF_EFD,
        vv: "",
        val_tier: "",
        val_split: "",
        measurement_level: "",
        variant: String::new(),
        target_source: String::new(),
        solver: "",
        e4_gci: None,
        e4_shift_spread: None,
        e1_uncert: None,
        uq_input_ci: None,
    }
}

pub struct Ctx {
    pub gates: Value,
    pub targets: Value,
    pub baselines: Value,
    pub root: PathBuf,
    e1_cache: RefCell<BTreeMap<String, Value>>,
}

impl Ctx {
    pub fn new(gates: Value, targets: Value, baselines: Value, root: PathBuf) -> Self {
        Self {
            gates,
            targets,
            baselines,
            root,
            e1_cache: RefCell::new(BTreeMap::new()),
        }
    }

    pub fn load(&self, rel_path: &str) -> Result<Value, String> {
        let p = self.root.join(rel_path);
        let txt = fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", p.display()))
    }

    pub fn target(&self, key: &str) -> Result<f64, String> {
        self.targets
            .get(key)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("missing scorecard_targets.{key}"))
    }

    /// Read 95% combined experimental uncertainty E1 from `validation/literature/<lit_file>`.
    pub fn e1_val(&self, lit_file: &str, quantity: &str, mode: &str, ref_val: Option<f64>) -> Option<f64> {
        let mut cache = self.e1_cache.borrow_mut();
        let eu = cache.entry(lit_file.to_string()).or_insert_with(|| {
            let p = self.root.join("validation/literature").join(lit_file);
            if !p.is_file() {
                return json!({});
            }
            fs::read_to_string(&p)
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .and_then(|v| v.get("experimental_uncertainty").cloned())
                .unwrap_or_else(|| json!({}))
        });
        let q = eu.get("quantities")?.get(quantity)?;
        let primary = if mode == "rel" { "combined_rel" } else { "combined_abs" };
        if let Some(v) = q.get(primary).and_then(|x| x.as_f64()) {
            return Some(v);
        }
        if let Some(r) = ref_val
            && r.is_finite()
        {
            if mode == "rel" && r.abs() > 1e-30 {
                if let Some(alt) = q.get("combined_abs").and_then(|x| x.as_f64()) {
                    return Some(alt / r.abs());
                }
            } else if mode == "abs"
                && let Some(alt) = q.get("combined_rel").and_then(|x| x.as_f64())
            {
                return Some(alt * r.abs());
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Suite {
    pub id: &'static str,
    pub title: &'static str,
    pub solver: &'static str,
    /// Optional legacy Python script basename under `scripts/` (None when suite is Rust-only).
    pub script: Option<&'static str>,
    pub args: &'static [&'static str],
    /// `None` means the Python runner cannot run without Apple Metal.
    pub no_metal_args: Option<&'static [&'static str]>,
    pub json_flag: &'static str,
    pub result_path: &'static str,
    pub bricks: &'static [&'static str],
    pub tier: &'static str,
    pub timeout_s: u64,
    pub extract: Option<Extractor>,
    pub vv: &'static str,
    pub val_tier: &'static str,
    pub val_split: &'static str,
    pub measurement_level: &'static str,
    pub applications: &'static [&'static str],
    pub role: &'static str,
    pub extra_sources: &'static [&'static str],
    pub rust_suite: Option<&'static str>,
}

impl Suite {
    pub fn test_role(&self) -> &'static str {
        if !self.role.is_empty() {
            self.role
        } else if self.vv == VV_VALIDATION {
            ROLE_VALIDATION
        } else {
            ROLE_ALGORITHM
        }
    }

    pub fn raw_path(&self) -> String {
        if !self.json_flag.is_empty() {
            format!("validation/results/scorecard/raw/{}.json", self.id)
        } else {
            self.result_path.to_string()
        }
    }

    /// Runner display label used in `validation/scorecard.json` and `validation/SCORECARD.md`.
    pub fn runner_label(&self) -> String {
        if let Some(script) = self.script {
            format!("scripts/{script}")
        } else if let Some(rs) = self.rust_suite {
            format!("lamx validate run {rs}")
        } else {
            String::new()
        }
    }

    pub fn sources(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut push_unique = |s: String| {
            if !out.contains(&s) {
                out.push(s);
            }
        };
        if let Some(srcs) = solver_sources(self.solver) {
            for s in srcs {
                push_unique((*s).to_string());
            }
        }
        for s in SHARED_SOURCES {
            push_unique((*s).to_string());
        }
        if let Some(script) = self.script {
            push_unique(format!("scripts/{script}"));
        }
        for s in self.extra_sources {
            push_unique((*s).to_string());
        }
        out
    }
}

const HULL_BRICKS_WITH_TRANSOM: &[&str] = &[
    "series60_cb060",
    "dsyhs_sysser01",
    "kcs",
    "dtc",
    "kvlcc2",
    "fridsma_a",
    "athena_5365",
    "npl4b",
    "dtmb5415",
    "s175",
];

pub const SUITES: &[Suite] = &[
    // --- Rung 1: hydrostatics ---
    Suite {
        id: "m1",
        title: "M1 closed-mesh SE(3) hydrostatics gates",
        solver: "hydro",
        script: Some("run_validation.py"),
        args: &[],
        no_metal_args: Some(&["--backend", "c"]),
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: Some("m1"),
    },
    Suite {
        id: "lit_potential",
        title: "Literature pass 1: hydrostatics and nonlinear potential flow vs towing tanks",
        solver: "multi",
        script: Some("validate_literature_suite.py"),
        args: &["--only", "hydro,hullwave", "--backend", "metal"],
        no_metal_args: None,
        json_flag: "--json-out",
        result_path: "",
        bricks: &[
            "series60_cb060",
            "dsyhs_sysser01",
            "jbc",
            "athena_5365",
            "dtmb5415",
            "wigley_kajitani",
            "npl4b",
        ],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::LitPotential),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_CALIBRATION,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_FOILING, APP_MONOHULL, APP_PROPULSION],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "hummingbird",
        title: "Hummingbird (NACRA F18) vs OpenFOAM v2512 (cross-code verification)",
        solver: "multi",
        script: Some("validate_hummingbird.py"),
        args: &["--all", "--backend", "metal"],
        no_metal_args: None,
        json_flag: "--json-out",
        result_path: "",
        bricks: &["hummingbird"],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::Hummingbird),
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    // --- Rung 2: nonlinear potential flow ---
    Suite {
        id: "hullwave_m1",
        title: "M1 cut-cell Laplace solve",
        solver: "hullwave",
        script: Some("validate_hullwave_m1.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "hullwave_rk4",
        title: "M2-M3 RK4 free surface and forces",
        solver: "hullwave",
        script: Some("validate_hullwave_rk4.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "hullwave_coupled",
        title: "M3 coupled 6-DOF acceleration potential",
        solver: "hullwave",
        script: Some("validate_hullwave_coupled.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "hullwave_steady",
        title: "M4 direct steady solve",
        solver: "hullwave",
        script: Some("validate_hullwave_steady.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "hullwave_surface",
        title: "M6 clipped-surface quadrature, WLS and wet-to-dry transom",
        solver: "hullwave",
        script: Some("validate_hullwave_surface.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "--json-out",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::HullwaveSurface),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_CALIBRATION,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_FOILING, APP_MONOHULL],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "hullwave_vlm",
        title: "M7 vortex-lattice foils",
        solver: "hullwave",
        script: Some("validate_hullwave_vlm.py"),
        args: &[],
        no_metal_args: Some(&[]),
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: Some("hullwave_vlm"),
    },
    Suite {
        id: "hullwave_seakeeping",
        title: "M8 seakeeping: GZ, roll decay, oblique and irregular seas",
        solver: "hullwave",
        script: Some("validate_hullwave_seakeeping.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 6 * 3600,
        extract: None,
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_SUBSYSTEM,
        val_split: SPLIT_CALIBRATION,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_FOILING, APP_MONOHULL],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "hullwave_cad_seakeeping",
        title: "M8 CAD hulls: KCS Case 2.10, DTMB 5512 roll decay, DTMB 5415 oblique",
        solver: "hullwave",
        script: Some("validate_hullwave_cad_seakeeping.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "validation/results/hullwave_m8_cad_seakeeping_efd.json",
        bricks: &["kcs", "dtmb5415"],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::HullwaveCadSeakeeping),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_BLIND,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_MONOHULL],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "hullwave_foiling_efd",
        title: "Wadlin 1955 submerged foil and 2026 catamaran Hull Vane",
        solver: "hullwave",
        script: Some("validate_hullwave_foiling_efd.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "--json-out",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::HullwaveFoilingEfd),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_SUBSYSTEM,
        val_split: SPLIT_BLIND,
        measurement_level: MEAS_L2_COMPONENT,
        applications: &[APP_FOILING],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "roll_hulme",
        title: "Hulme hemisphere radiation, DTMB 5512 roll damping, DSYHS added resistance",
        solver: "hullwave",
        script: Some("validate_roll_damping_and_hulme.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_CALIBRATION,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_MONOHULL],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "hullwave_grad",
        title: "`@grad` steady wave drag vs finite differences",
        solver: "hw_ad",
        script: Some("validate_hullwave_grad.py"),
        args: &[],
        no_metal_args: Some(&[]),
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: Some("hullwave_grad"),
    },
    Suite {
        id: "hullwave_grad_td",
        title: "`@grad` time-domain 6-DOF cut-cell seakeeping vs buoyancy, decay, RAOs, and finite differences",
        solver: "hw_ad",
        script: Some("validate_hullwave_grad_td.py"),
        args: &[],
        no_metal_args: Some(&[]),
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "hullwave_vlm_grad",
        title: "`@grad` vortex-lattice foil optimization",
        solver: "hw_ad",
        script: Some("validate_hullwave_vlm_grad.py"),
        args: &[],
        no_metal_args: Some(&[]),
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: Some("hullwave_vlm_grad"),
    },
    // --- Propulsion, strip theory, geometry ---
    Suite {
        id: "self_propulsion",
        title: "JBC Case 1.5a self-propulsion point and actuator disk",
        solver: "prop",
        script: Some("validate_self_propulsion.py"),
        args: &["--bench-gpu"],
        no_metal_args: Some(&[]),
        json_flag: "",
        result_path: "validation/results/self_propulsion_lamp.json",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::SelfPropulsion),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_SUBSYSTEM,
        val_split: SPLIT_BLIND,
        measurement_level: MEAS_L2_COMPONENT,
        applications: &[APP_PROPULSION],
        role: "",
        extra_sources: &[],
        rust_suite: Some("self_propulsion"),
    },
    Suite {
        id: "strip",
        title: "6-DOF strip theory vs Journée Wigley IV and ITTC S-175",
        solver: "strip",
        script: Some("validate_seakeeping_strip.py"),
        args: &["--bench-gpu"],
        no_metal_args: Some(&[]),
        json_flag: "",
        result_path: "validation/results/seakeeping_strip_validation.json",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::Strip),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_BLIND,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_MONOHULL],
        role: "",
        extra_sources: &[],
        rust_suite: Some("strip"),
    },
    Suite {
        id: "hull_cad",
        title: "Variational B-spline hull CAD and GPU SDF bake",
        solver: "geometry",
        script: Some("validate_hull_cad.py"),
        args: &["--bench-gpu"],
        no_metal_args: Some(&[]),
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: Some("hull_cad"),
    },
    Suite {
        id: "prop_cad",
        title: "Propeller CAD fit and GPU mesh-to-SDF bake",
        solver: "geometry",
        script: Some("validate_prop_cad_and_sdf_bake.py"),
        args: &["--bench-gpu"],
        no_metal_args: Some(&[]),
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: Some("prop_cad"),
    },
    // --- Rung 3: single-phase and advection testbeds ---
    Suite {
        id: "vof_swirl",
        title: "LeVeque 3D swirl advection, 64-128 cubed",
        solver: "vof",
        script: Some("run_vof_convergence.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "lam_vof/convergence_results.json",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::VofSwirl),
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "les_tgv",
        title: "Taylor-Green vortex Re=1600 vs spectral DNS",
        solver: "les",
        script: Some("run_les_taylor_green.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "lam_les/tgv_validation_results.json",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::LesTgv),
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "les_tandem",
        title: "Tandem foil tip-vortex wake",
        solver: "les",
        script: Some("run_les_tandem_wake.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "lam_les/tandem_wake_results.json",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "lbm_sdf",
        title: "LBM on SDF cut cells: sphere drag, H105 foil",
        solver: "les",
        script: Some("validate_lbm_sdf.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    // --- Rung 4: two-phase viscous ---
    Suite {
        id: "interfoam_sdf",
        title: "SDF cut-cell pipeline: buoyancy, Wigley drag, H105 foil",
        solver: "interfoam",
        script: Some("validate_interfoam_sdf.py"),
        args: &["--strict"],
        no_metal_args: None,
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "sdf_grid",
        title: "SDF grid-convergence studies A-F",
        solver: "interfoam",
        script: Some("validate_sdf_grid_convergence.py"),
        args: &["--strict"],
        no_metal_args: None,
        json_flag: "",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_SOLUTION,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &["lam_les"],
        rust_suite: None,
    },
    Suite {
        id: "u1_foil",
        title: "U1 viscous hydrofoils: NACA 0012/2412, Helmbold wings, submerged foil",
        solver: "interfoam",
        script: Some("validate_viscous_hydrofoil.py"),
        args: &["--mode", "all", "--strict"],
        no_metal_args: None,
        json_flag: "--json-out",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::U1Foil),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_UNIT,
        val_split: SPLIT_CALIBRATION,
        measurement_level: MEAS_L2_COMPONENT,
        applications: &[APP_FOILING, APP_MONOHULL, APP_PROPULSION],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "kw_sst",
        title: "k-omega SST: parity, 60 s irregular sea, foils, HB-5, DTMB 5415",
        solver: "interfoam",
        script: Some("validate_kw_sst.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "--json-out",
        result_path: "",
        bricks: &["hummingbird", "dtmb5415"],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::KwSst),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_CALIBRATION,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_FOILING, APP_MONOHULL],
        role: "",
        extra_sources: &["lam_seakeeping"],
        rust_suite: None,
    },
    Suite {
        id: "cavitation",
        title: "Schnerr-Sauer cavitation on NACA 0015",
        solver: "interfoam",
        script: Some("validate_cavitation.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "--json-out",
        result_path: "",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::Cavitation),
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "high_speed_cfl",
        title: "Adaptive-CFL stepping at 10-15 m/s",
        solver: "interfoam",
        script: Some("validate_high_speed_cfl.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "",
        result_path: "",
        bricks: &["hummingbird", "usna_n15"],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: None,
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: ROLE_REGRESSION,
        extra_sources: &["lam_seakeeping"],
        rust_suite: None,
    },
    Suite {
        id: "lit_viscous",
        title: "Literature pass 1: SUBOFF, six ship hulls, wet-to-dry transoms, Wadlin foil, KCS / S-175 / Fridsma in waves",
        solver: "multi",
        script: Some("validate_literature_viscous.py"),
        args: &["--only", "suboff,interfoam,wet_transom,wadlin,seakeeping"],
        no_metal_args: None,
        json_flag: "--json-out",
        result_path: "",
        bricks: HULL_BRICKS_WITH_TRANSOM,
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::LitViscous),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_BLIND,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_FOILING, APP_MONOHULL, APP_PROPULSION],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "lit_pass2",
        title: "Literature pass 2: wings and rudders, SWATH, roll decay and drift, planing",
        solver: "multi",
        script: Some("validate_literature_pass2.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "--json-out",
        result_path: "",
        bricks: &[
            "glasgow_swath1",
            "glasgow_swath3",
            "dtmb5415",
            "onrt_5613",
            "dtmb_series62_4667",
            "usna_n15",
        ],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::LitPass2),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_BLIND,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_FOILING, APP_MONOHULL, APP_PROPULSION],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "stretched_grid",
        title: "Stretched grids: C99/Metal parity, hydrostatics, SUBOFF drag, Series 62 in deep water",
        solver: "multi",
        script: Some("validate_stretched_grid.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "--json-out",
        result_path: "",
        bricks: &["dtmb_series62_4667"],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::StretchedGrid),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_BLIND,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_MONOHULL, APP_PROPULSION],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "local_fields",
        title: "Local surface Cp(x), wall shear Cf(x), stern wake u/U0 & pressure/friction drag splits",
        solver: "interfoam",
        script: Some("validate_local_fields.py"),
        args: &[],
        no_metal_args: None,
        json_flag: "--json-out",
        result_path: "",
        bricks: &["kcs"],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::LocalFields),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_BLIND,
        measurement_level: MEAS_L3_SURFACE_WAVE,
        applications: &[APP_FOILING, APP_MONOHULL, APP_PROPULSION],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    // --- Rung 5: two-phase 6-DOF ---
    Suite {
        id: "journee",
        title: "Journée 1992 Wigley IV head waves, deep water, dx = 3.75 cm",
        solver: "seakeeping",
        script: Some("validate_seakeeping_journee.py"),
        args: &["--strict"],
        no_metal_args: None,
        json_flag: "",
        result_path: "lam_seakeeping/journee_efd_results.json",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::LegacyJournee),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_CALIBRATION,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_MONOHULL],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "seakeeping_waves",
        title: "Hydrostatics, roll decay and coarse Wigley IV sweep vs strip theory",
        solver: "seakeeping",
        script: Some("run_seakeeping_waves.py"),
        args: &["--run-gpu"],
        no_metal_args: None,
        json_flag: "",
        result_path: "lam_seakeeping/seakeeping_results.json",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::LegacySeakeeping),
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "irregular_head",
        title: "JONSWAP head sea, 60 s",
        solver: "seakeeping",
        script: Some("run_seakeeping_irregular.py"),
        args: &["--tank", "head"],
        no_metal_args: None,
        json_flag: "",
        result_path: "lam_seakeeping/irregular_results.json",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::IrregularHead),
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "irregular_basin",
        title: "JONSWAP oblique and short-crested seas, 4-wall basin",
        solver: "seakeeping",
        script: Some("run_seakeeping_irregular.py"),
        args: &["--tank", "basin"],
        no_metal_args: None,
        json_flag: "",
        result_path: "lam_seakeeping/irregular_basin_results.json",
        bricks: &[],
        tier: "full",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::IrregularBasin),
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: None,
    },
    Suite {
        id: "mms_consistency",
        title: "Method of Manufactured Solutions (MMS) and BC/symmetry/domain/shift consistency for interfoam and hullwave",
        solver: "multi",
        script: Some("validate_mms_and_consistency.py"),
        args: &["--backend", "c"],
        no_metal_args: Some(&["--backend", "c"]),
        json_flag: "--json-out",
        result_path: "",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::MmsConsistency),
        vv: VV_CODE,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: Some("mms_consistency"),
    },
    Suite {
        id: "solution_verification",
        title: "Formal 3-grid solution verification (p~, mixed extrapolation, Roache GCI E4, iterative & temporal sensitivity)",
        solver: "multi",
        script: Some("validate_solution_verification.py"),
        args: &["--backend", "c"],
        no_metal_args: Some(&["--backend", "c"]),
        json_flag: "--json-out",
        result_path: "",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::SolutionVerification),
        vv: VV_SOLUTION,
        val_tier: "",
        val_split: "",
        measurement_level: "",
        applications: &[],
        role: "",
        extra_sources: &[],
        rust_suite: Some("solution_verification"),
    },
    Suite {
        id: "uq_ensemble",
        title: "Input UQ LHS ensembles & @grad sensitivity ranking against E1 (JBC self-propulsion, Journée Wigley IV strip)",
        solver: "multi",
        script: Some("vv_uq_ensemble.py"),
        args: &["--backend", "metal", "--samples", "64"],
        no_metal_args: Some(&["--backend", "c", "--samples", "64"]),
        json_flag: "--json-out",
        result_path: "",
        bricks: &[],
        tier: "fast",
        timeout_s: 3 * 3600,
        extract: Some(Extractor::UqEnsemble),
        vv: VV_VALIDATION,
        val_tier: VAL_TIER_BENCHMARK,
        val_split: SPLIT_BLIND,
        measurement_level: MEAS_L1_GLOBAL,
        applications: &[APP_MONOHULL, APP_PROPULSION],
        role: "",
        extra_sources: &[
            "lam_hullwave/self_propulsion.lay",
            "lam_seakeeping/seakeeping_strip.lay",
        ],
        rust_suite: Some("uq_ensemble"),
    },
];

pub const EXCLUDED: &[(&str, &str)] = &[
    (
        "validate_vlm_unsteady.py",
        "standalone Newman/Theodorsen/Sears verification for unsteady VLM hydrofoil coupling",
    ),
    (
        "validate_hullwave_stokes2.py",
        "standalone analytical & steep-wave verification for Stokes-2 + Wheeler wave kinematics",
    ),
];

pub fn find_suite(id: &str) -> Option<&'static Suite> {
    SUITES.iter().find(|s| s.id == id)
}

pub fn check_root_has_baselines(root: &Path) -> bool {
    root.join("validation/baselines.json").is_file()
}
