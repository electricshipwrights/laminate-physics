//! All 24 scorecard result extractors (1-to-1 Rust port of `scripts/scorecard_suites.py`).

use std::collections::{BTreeMap, HashSet};

use lam_vv::vv_convergence::{analyze_3grid, richardson_2grid};

use crate::fmt_py::fmt_g;
use crate::jval::JVal;
use crate::suites::{
    Check, Ctx, MEAS_L1_GLOBAL, MEAS_L2_COMPONENT, MEAS_L3_SURFACE_WAVE, MEAS_L4_WALL_SHEAR,
    MEAS_L5_FLOW_FIELD, REF_ANALYTIC, REF_CROSS, REF_EFD, RUN_FAILED, SPLIT_BLIND,
    SPLIT_CALIBRATION, VAL_TIER_BENCHMARK, VAL_TIER_SUBSYSTEM, VAL_TIER_UNIT, VV_CODE, VV_SOLUTION,
    VV_VALIDATION, check_abs, check_bound, check_info, check_missing, check_rel, check_rel_err,
    vv_for_ref,
};
use crate::targets;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extractor {
    LitPotential,
    Hummingbird,
    HullwaveSurface,
    HullwaveCadSeakeeping,
    HullwaveFoilingEfd,
    SelfPropulsion,
    Strip,
    VofSwirl,
    LesTgv,
    LegacyInterfoam,
    U1Foil,
    KwSst,
    Cavitation,
    LitViscous,
    LitPass2,
    StretchedGrid,
    LocalFields,
    LegacyJournee,
    LegacySeakeeping,
    IrregularHead,
    IrregularBasin,
    MmsConsistency,
    SolutionVerification,
    UqEnsemble,
}

impl Extractor {
    pub fn run(self, raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
        match self {
            Extractor::LitPotential => lit_potential(raw, ctx),
            Extractor::Hummingbird => hummingbird(raw, ctx),
            Extractor::HullwaveSurface => hullwave_surface(raw, ctx),
            Extractor::HullwaveCadSeakeeping => hullwave_cad_seakeeping(raw, ctx),
            Extractor::HullwaveFoilingEfd => hullwave_foiling_efd(raw, ctx),
            Extractor::SelfPropulsion => self_propulsion(raw, ctx),
            Extractor::Strip => strip(raw, ctx),
            Extractor::VofSwirl => vof_swirl_with_e4(raw, ctx),
            Extractor::LesTgv => les_tgv_with_e4(raw, ctx),
            Extractor::LegacyInterfoam => legacy_interfoam(ctx),
            Extractor::U1Foil => u1_foil(raw, ctx),
            Extractor::KwSst => kw_sst(raw, ctx),
            Extractor::Cavitation => cavitation(raw, ctx),
            Extractor::LitViscous => lit_viscous(raw, ctx),
            Extractor::LitPass2 => lit_pass2(raw, ctx),
            Extractor::StretchedGrid => stretched_grid(raw, ctx),
            Extractor::LocalFields => local_fields(raw, ctx),
            Extractor::LegacyJournee => legacy_journee(ctx),
            Extractor::LegacySeakeeping => legacy_seakeeping(ctx),
            Extractor::IrregularHead => irregular_head(raw, ctx),
            Extractor::IrregularBasin => irregular_basin(raw, ctx),
            Extractor::MmsConsistency => mms_consistency(raw, ctx),
            Extractor::SolutionVerification => solution_verification(raw, ctx),
            Extractor::UqEnsemble => uq_ensemble(raw, ctx),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

pub const CLOSURES: &[(&str, &str)] = &[
    ("SA", "SA"),
    ("LES", "LES"),
    ("SST", "SST"),
    ("SST_PLIC", "SST + PLIC"),
];

pub fn slug(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_alphanumeric() {
            for lc in c.to_lowercase() {
                out.push(lc);
            }
        } else {
            out.push('_');
        }
    }
    while out.contains("__") {
        out = out.replace("__", "_");
    }
    out.trim_matches('_').to_string()
}

fn p_g(value: f64) -> String {
    fmt_g(value, 6).replace('.', "p")
}

fn p_f1(value: f64) -> String {
    format!("{value:.1}").replace('.', "p")
}

fn p_f2(value: f64) -> String {
    format!("{value:.2}").replace('.', "p")
}

fn fn_tag(f: f64) -> String {
    format!("fn{f:.3}").replace('.', "")
}

fn lam_tag_f2(lam: f64) -> String {
    format!("l{}", p_f2(lam))
}

fn lam_tag_f1(lam: f64) -> String {
    format!("l{}", p_f1(lam))
}

fn mode_name(mode: &str) -> &str {
    match mode {
        "sa" => "SA",
        "les" => "LES",
        "sst" => "SST",
        other => other,
    }
}

fn transom_regime(row: &JVal) -> Result<&'static str, String> {
    let df = row.req_f64("dry_frac")?;
    Ok(if df < 0.15 {
        "wet"
    } else if df > 0.85 {
        "dry"
    } else {
        "transitional"
    })
}

fn gate_f64(ctx: &Ctx, group: &str, key: &str) -> Result<f64, String> {
    ctx.gates
        .get(group)
        .and_then(|g| g.get(key))
        .and_then(|v| v.as_f64())
        .ok_or_else(|| format!("KeyError: future_phase_gates.{group}.{key}"))
}

#[derive(Clone, Default)]
pub struct ClosureOpts {
    pub solver: &'static str,
    pub units: &'static str,
    pub ref_kind: Option<&'static str>,
    pub val_split: &'static str,
    pub e1_uncert: Option<f64>,
    pub target_source: &'static str,
}

pub fn per_closure(
    out: &mut Vec<Check>,
    prefix: &str,
    label: &str,
    row: &JVal,
    value_key_tpl: &str,
    reference: f64,
    target: f64,
    opts: &ClosureOpts,
) -> Result<(), String> {
    for &(tag, name) in CLOSURES {
        let cid = format!("{prefix}.{}", tag.to_lowercase());
        let key = value_key_tpl.replace("{tag}", tag);
        let err_key = format!("error_{tag}");
        if let Some(val) = row.get(&key) {
            let meas = val
                .as_f64()
                .ok_or_else(|| format!("TypeError: '{key}' is not numeric"))?;
            let mut c = check_rel(cid, label, meas, reference, Some(target))
                .with_variant(name)
                .with_solver(opts.solver)
                .with_units(opts.units)
                .with_val_split(opts.val_split)
                .with_e1(opts.e1_uncert)
                .with_target_source(opts.target_source);
            if let Some(rk) = opts.ref_kind {
                c = c.with_ref(rk);
            }
            out.push(c);
        } else if let Some(err_val) = row.get(&err_key) {
            let mut c = check_missing(
                cid,
                format!("{label}{RUN_FAILED}: {}", err_val.to_display_str()),
                Some(reference),
                Some(target),
            )
            .with_variant(name)
            .with_solver(opts.solver)
            .with_units(opts.units)
            .with_val_split(opts.val_split)
            .with_e1(opts.e1_uncert)
            .with_target_source(opts.target_source);
            if let Some(rk) = opts.ref_kind {
                c = c.with_ref(rk);
            }
            out.push(c);
        }
    }
    Ok(())
}

fn emit_rest_buoy_once(
    out: &mut Vec<Check>,
    seen: &mut HashSet<String>,
    key: &str,
    cid: String,
    name: &str,
    err: f64,
    ctx: &Ctx,
) -> Result<(), String> {
    if seen.insert(key.to_string()) {
        out.push(
            check_rel_err(
                cid,
                format!("{name} rest buoyancy"),
                err,
                Some(ctx.target("rest_buoyancy_rel")?),
            )
            .with_ref(REF_ANALYTIC)
            .with_solver("interfoam")
            .with_target_source("scorecard_targets.rest_buoyancy_rel"),
        );
    }
    Ok(())
}

fn emit_kcs_210_rows<F>(
    out: &mut Vec<Check>,
    rows: &[JVal],
    ctx: &Ctx,
    solver: &'static str,
    case_fn: F,
    lam_key: &str,
    efd_heave_key: &str,
    efd_pitch_key: &str,
    dct_key: &str,
) -> Result<(), String>
where
    F: Fn(&JVal) -> Result<String, String>,
{
    let rao_tol = ctx.target("motion_rao_rel")?;
    let ar_tol = ctx.target("added_resistance_rel")?;
    let e1_h = ctx.e1_val("t2015_kcs_seakeeping.json", "heave_rao", "rel", None);
    let e1_p = ctx.e1_val("t2015_kcs_seakeeping.json", "pitch_rao", "rel", None);
    let e1_d = ctx.e1_val("t2015_kcs_seakeeping.json", "added_resistance_dCT", "rel", None);
    for row in rows {
        let case = case_fn(row)?;
        let case_l = case.to_lowercase();
        let lam = row.req_f64(lam_key)?;
        let lam_s = fmt_g(lam, 6);
        out.push(
            check_rel(
                format!("kcs210.{case_l}.heave"),
                format!("KCS Case 2.10 {case} heave RAO, λ/L = {lam_s}"),
                row.req_f64("rao_heave")?,
                row.req_f64(efd_heave_key)?,
                Some(rao_tol),
            )
            .with_solver(solver)
            .with_e1(e1_h)
            .with_target_source("scorecard_targets.motion_rao_rel"),
        );
        out.push(
            check_rel(
                format!("kcs210.{case_l}.pitch"),
                format!("KCS Case 2.10 {case} pitch RAO, λ/L = {lam_s}"),
                row.req_f64("rao_pitch")?,
                row.req_f64(efd_pitch_key)?,
                Some(rao_tol),
            )
            .with_solver(solver)
            .with_e1(e1_p)
            .with_target_source("scorecard_targets.motion_rao_rel"),
        );
        out.push(
            check_rel(
                format!("kcs210.{case_l}.dct"),
                format!("KCS Case 2.10 {case} added resistance ΔC_T ×10³"),
                row.req_f64(dct_key)?,
                row.req_f64("efd_dCT_e3")?,
                Some(ar_tol),
            )
            .with_solver(solver)
            .with_e1(e1_d)
            .with_target_source("scorecard_targets.added_resistance_rel"),
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_drift_3dof(
    out: &mut Vec<Check>,
    prefix: &str,
    head: &str,
    row: &JVal,
    efd: &JVal,
    fx_keys: (&str, &str),
    fy_keys: (&str, &str),
    mz_keys: (&str, &str),
    suffix: &str,
    target: f64,
    solver: &'static str,
    val_split: &'static str,
    variant: &str,
    e1: Option<f64>,
    target_source: &str,
) -> Result<(), String> {
    for (comp, label, units, (mk, rk)) in [
        ("fx", "surge force", "N", fx_keys),
        ("fy", "side force", "N", fy_keys),
        ("mz", "yaw moment", "N·m", mz_keys),
    ] {
        out.push(
            check_rel(
                format!("{prefix}.{comp}{suffix}"),
                format!("{head} {label}"),
                row.req_f64(mk)?,
                efd.req_f64(rk)?,
                Some(target),
            )
            .with_units(units)
            .with_solver(solver)
            .with_val_split(val_split)
            .with_variant(variant)
            .with_e1(e1)
            .with_target_source(target_source),
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_drag_decomp(
    out: &mut Vec<Check>,
    cid_p: String,
    label_p: String,
    val_p: f64,
    cid_v: String,
    label_v: String,
    val_v: f64,
    ref_v: Option<f64>,
    variant: &str,
    val_tier: &'static str,
    val_split: &'static str,
) {
    out.push(
        check_info(cid_p, label_p, val_p, None)
            .with_solver("interfoam")
            .with_meas(MEAS_L2_COMPONENT)
            .with_variant(variant)
            .with_val_tier(val_tier)
            .with_val_split(val_split),
    );
    out.push(
        check_info(cid_v, label_v, val_v, ref_v)
            .with_solver("interfoam")
            .with_meas(MEAS_L2_COMPONENT)
            .with_variant(variant)
            .with_val_tier(val_tier)
            .with_val_split(val_split),
    );
}

fn emit_per_closure_ct_decomp(
    out: &mut Vec<Check>,
    prefix: &str,
    label_p: &str,
    label_v: &str,
    row: &JVal,
    val_split: &'static str,
) -> Result<(), String> {
    for &(tag_c, vname) in CLOSURES {
        let kp = format!("CT_p_{tag_c}_e3");
        let kv = format!("CT_v_{tag_c}_e3");
        if row.contains_key(&kp) && row.contains_key(&kv) {
            emit_drag_decomp(
                out,
                format!("{prefix}.ct_p.{}", tag_c.to_lowercase()),
                label_p.to_string(),
                row.req_f64(&kp)?,
                format!("{prefix}.ct_v.{}", tag_c.to_lowercase()),
                label_v.to_string(),
                row.req_f64(&kv)?,
                None,
                vname,
                "",
                val_split,
            );
        }
    }
    Ok(())
}

fn emit_surface_cp(
    out: &mut Vec<Check>,
    prefix: &str,
    label_tpl: &str,
    cp_rmse: f64,
    cp_r: f64,
    ctx: &Ctx,
    val_tier: &'static str,
    val_split: &'static str,
) -> Result<(), String> {
    out.push(
        check_bound(
            format!("{prefix}.cp.rmse"),
            label_tpl.replace("{metric}", "RMSE"),
            Some(cp_rmse),
            "<=",
            ctx.target("surface_cp_rmse_max")?,
        )
        .with_solver("interfoam")
        .with_meas(MEAS_L3_SURFACE_WAVE)
        .with_val_tier(val_tier)
        .with_val_split(val_split)
        .with_target_source("scorecard_targets.surface_cp_rmse_max"),
    );
    out.push(
        check_bound(
            format!("{prefix}.cp.r"),
            label_tpl.replace("{metric}", "correlation r"),
            Some(cp_r),
            ">=",
            ctx.target("surface_cp_corr_min")?,
        )
        .with_solver("interfoam")
        .with_meas(MEAS_L3_SURFACE_WAVE)
        .with_val_tier(val_tier)
        .with_val_split(val_split)
        .with_target_source("scorecard_targets.surface_cp_corr_min"),
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Legacy wrappers (`check_validation_targets`)
// ---------------------------------------------------------------------------------------------

fn legacy_interfoam(ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    for row in targets::interfoam(&ctx.root, &ctx.root, &ctx.gates)? {
        let rk = if row.label.contains("MARIN") {
            REF_EFD
        } else {
            REF_ANALYTIC
        };
        let vv = vv_for_ref(rk);
        out.push(
            check_bound(
                format!("interfoam.{}", slug(&row.label)),
                row.label,
                Some(row.got),
                row.op,
                row.target,
            )
            .with_ref(rk)
            .with_vv(vv)
            .with_target_source("future_phase_gates"),
        );
    }
    Ok(out)
}

fn legacy_journee(ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    for row in targets::journee_efd(&ctx.root, &ctx.root, &ctx.gates, true)? {
        out.push(
            check_bound(
                format!("journee.{}", slug(&row.label)),
                row.label,
                Some(row.got),
                row.op,
                row.target,
            )
            .with_ref(REF_EFD)
            .with_vv(VV_VALIDATION)
            .with_target_source("future_phase_gates"),
        );
    }
    Ok(out)
}

fn legacy_seakeeping(ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    for row in targets::seakeeping(&ctx.root, &ctx.gates)? {
        let rk = if row.label.contains("strip theory") {
            REF_CROSS
        } else {
            REF_ANALYTIC
        };
        let vv = vv_for_ref(rk);
        out.push(
            check_bound(
                format!("seakeeping.{}", slug(&row.label)),
                row.label,
                Some(row.got),
                row.op,
                row.target,
            )
            .with_ref(rk)
            .with_vv(vv)
            .with_target_source("future_phase_gates"),
        );
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Individual extractors
// ---------------------------------------------------------------------------------------------

fn lit_potential(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let res_tol = ctx.target("resistance_rel")?;
    let hyd_tol = ctx.target("hydrostatics_rel")?;
    let wp_min = ctx.target("wave_profile_corr_min")?;
    let suites = raw.req("suites")?;

    if let Some(hy) = suites.get("hydro").filter(|v| !v.is_null()) {
        out.push(
            check_rel(
                "hydro.series60.vol",
                "Series 60 C_B = 0.60 displaced volume",
                hy.req("series60_cb060")?.req_f64("vol_m3")?,
                hy.req("series60_cb060")?.req_f64("ref_vol_m3")?,
                Some(hyd_tol),
            )
            .with_units("m³")
            .with_solver("hydro")
            .with_val_split(SPLIT_BLIND)
            .with_target_source("scorecard_targets.hydrostatics_rel"),
        );
        out.push(
            check_rel(
                "hydro.s175.vol",
                "ITTC S-175 displaced volume (reference: Capytaine mesh)",
                hy.req("s175")?.req_f64("vol_m3")?,
                hy.req("s175")?.req_f64("ref_vol_m3")?,
                Some(hyd_tol),
            )
            .with_ref(REF_CROSS)
            .with_units("m³")
            .with_solver("hydro")
            .with_target_source("scorecard_targets.hydrostatics_rel"),
        );
        out.push(
            check_rel(
                "hydro.fridsma_a.vol",
                "Fridsma model A displaced volume at C_Δ = 0.608",
                hy.req("fridsma_a")?.req_f64("vol_m3")?,
                hy.req("fridsma_a")?.req_f64("ref_vol_m3")?,
                Some(hyd_tol),
            )
            .with_units("m³")
            .with_solver("hydro")
            .with_val_split(SPLIT_BLIND)
            .with_target_source("scorecard_targets.hydrostatics_rel"),
        );
        for (bname, row) in hy.req_obj("dsyhs")? {
            let sid = bname
                .rsplit_once("sysser")
                .map(|(_, s)| s.trim_start_matches('_'))
                .filter(|s| !s.is_empty())
                .unwrap_or(bname.as_str());
            out.push(
                check_rel(
                    format!("hydro.dsyhs{sid}.vol"),
                    format!("DSYHS Sysser {sid} canoe-body volume"),
                    row.req_f64("vol0_m3")?,
                    row.req_f64("ref_vol0_m3")?,
                    Some(hyd_tol),
                )
                .with_units("m³")
                .with_solver("hydro")
                .with_val_split(SPLIT_BLIND)
                .with_target_source("scorecard_targets.hydrostatics_rel"),
            );
            out.push(
                check_abs(
                    format!("hydro.dsyhs{sid}.lcb"),
                    format!("DSYHS Sysser {sid} upright LCB"),
                    row.req_f64("lcb0_dsyhs_m")?,
                    row.req_f64("ref_lcb0_m")?,
                    None,
                )
                .with_units("m")
                .with_solver("hydro")
                .with_val_split(SPLIT_BLIND),
            );
            for h in row.req_arr("heeled")? {
                let heel = h.req_f64("heel_deg")?;
                if heel == 0.0 {
                    continue;
                }
                let heel_s = fmt_g(heel, 6);
                out.push(
                    check_abs(
                        format!("hydro.dsyhs{sid}.lcb_heel{heel_s}"),
                        format!("DSYHS Sysser {sid} LCB at {heel_s}° heel, free to trim and sink"),
                        h.req_f64("lcb_dsyhs_m")?,
                        h.req_f64("lcb_ref_m")?,
                        None,
                    )
                    .with_units("m")
                    .with_solver("hydro")
                    .with_val_split(SPLIT_BLIND),
                );
            }
        }
    }

    if let Some(hw) = suites.get("hullwave").filter(|v| !v.is_null()) {
        for row in hw.req_arr("wigley_kajitani_profiles")? {
            let f = row.req_f64("Fn")?;
            out.push(
                check_bound(
                    format!("hullwave.wigley.profile_r.{}", fn_tag(f)),
                    format!(
                        "Wigley hull-side wave profile correlation r vs Kajitani (1983) at Fn = {}",
                        fmt_g(f, 6)
                    ),
                    Some(row.req_f64("wave_profile_r")?),
                    ">=",
                    wp_min,
                )
                .with_solver("hullwave")
                .with_val_split(SPLIT_CALIBRATION)
                .with_meas(MEAS_L3_SURFACE_WAVE)
                .with_target_source("scorecard_targets.wave_profile_corr_min"),
            );
        }
        for row in hw.req_arr("series60_cb060")? {
            let f = row.req_f64("Fn")?;
            let tag = fn_tag(f);
            let fs = fmt_g(f, 6);
            out.push(
                check_rel(
                    format!("hullwave.series60.ct.{tag}"),
                    format!("Series 60 C_B = 0.60 C_T ×10³ at Fn = {fs} (surface-pressure C_W + ITTC-57 C_F, free sink and trim)"),
                    row.req_f64("Ct_surf_e3")?,
                    row.req_f64("Ct_efd_e3")?,
                    Some(res_tol),
                )
                .with_solver("hullwave")
                .with_val_split(SPLIT_BLIND)
                .with_target_source("scorecard_targets.resistance_rel"),
            );
            out.push(
                check_abs(
                    format!("hullwave.series60.sink.{tag}"),
                    format!("Series 60 C_B = 0.60 sinkage h/L ×10³ at Fn = {fs}"),
                    row.req_f64("sink_hL_e3")?,
                    row.req_f64("sink_efd_e3")?,
                    None,
                )
                .with_solver("hullwave")
                .with_val_split(SPLIT_BLIND),
            );
            out.push(
                check_abs(
                    format!("hullwave.series60.trim.{tag}"),
                    format!("Series 60 C_B = 0.60 trim at Fn = {fs}"),
                    row.req_f64("trim_deg")?,
                    row.req_f64("trim_efd_deg")?,
                    None,
                )
                .with_units("deg")
                .with_solver("hullwave")
                .with_val_split(SPLIT_BLIND),
            );
        }
        for (bname, rows_v) in hw.req_obj("dsyhs")? {
            let sid = bname
                .rsplit_once("sysser")
                .map(|(_, s)| s.trim_start_matches('_'))
                .filter(|s| !s.is_empty())
                .unwrap_or(bname.as_str());
            for row in rows_v.as_array().ok_or("dsyhs value not array")? {
                let f = row.req_f64("Fn")?;
                out.push(
                    check_info(
                        format!("hullwave.dsyhs{sid}.rw.{}", fn_tag(f)),
                        format!(
                            "DSYHS Sysser {sid} wave R_W/W ×10³ vs measured residuary R_R/W ×10³ at Fn = {}",
                            fmt_g(f, 6)
                        ),
                        row.req_f64("Rw_sw_W_e3")?,
                        Some(row.req_f64("Rr_W_efd_e3")?),
                    )
                    .with_solver("hullwave")
                    .with_val_split(SPLIT_BLIND),
                );
            }
        }
        let jbc = hw.req("jbc_case_1_3a_wave_profile")?;
        out.push(
            check_bound(
                "hullwave.jbc.profile_r",
                "JBC Case 1.3a hull-side wave profile correlation r, Fn = 0.142",
                Some(jbc.req_f64("r")?),
                ">=",
                wp_min,
            )
            .with_solver("hullwave")
            .with_val_split(SPLIT_BLIND)
            .with_meas(MEAS_L3_SURFACE_WAVE)
            .with_target_source("scorecard_targets.wave_profile_corr_min"),
        );
        let e1_ath_rt = ctx.e1_val("athena_5365_compendium_2007.json", "RT", "rel", None);
        let e1_ath_trim = ctx.e1_val("athena_5365_compendium_2007.json", "trim_deg", "abs", None);
        for row in hw.req_arr("athena_5365_2007")? {
            let f = row.req_f64("Fn")?;
            let tag = fn_tag(f);
            let fs = fmt_g(f, 6);
            if row.get("Rt_rel_err").is_some_and(|v| !v.is_null()) {
                out.push(
                    check_rel(
                        format!("hullwave.athena.rt.{tag}"),
                        format!("R/V Athena 5365 total resistance at Fn = {fs} (wet-to-dry transom + ITTC-78 1+k, free sink and trim)"),
                        row.req_f64("Rt_pred_N")?,
                        row.req_f64("Rt_efd_N")?,
                        Some(res_tol),
                    )
                    .with_units("N")
                    .with_solver("hullwave")
                    .with_e1(e1_ath_rt)
                    .with_target_source("scorecard_targets.resistance_rel"),
                );
            }
            if row.get("trim_efd_deg").is_some_and(|v| !v.is_null()) {
                out.push(
                    check_abs(
                        format!("hullwave.athena.trim.{tag}"),
                        format!("R/V Athena 5365 trim at Fn = {fs}"),
                        row.req_f64("trim_pred_deg")?,
                        row.req_f64("trim_efd_deg")?,
                        None,
                    )
                    .with_units("deg")
                    .with_solver("hullwave")
                    .with_e1(e1_ath_trim),
                );
            }
        }
        if let Some(dtmb) = hw.get("dtmb5415").and_then(|v| v.as_array()) {
            for row in dtmb {
                let f = row.req_f64("Fn")?;
                out.push(
                    check_rel(
                        format!("hullwave.dtmb5415.ct.{}", fn_tag(f)),
                        format!("DTMB 5415 C_T ×10³ at Fn = {} (raked transom + ITTC-78 1+k, free sink and trim)", fmt_g(f, 6)),
                        row.req_f64("Ct_pred_e3")?,
                        row.req_f64("Ct_efd_e3")?,
                        Some(res_tol),
                    )
                    .with_solver("hullwave")
                    .with_target_source("scorecard_targets.resistance_rel"),
                );
            }
        }
        if let Some(npl_rows) = hw.get("npl4b_catamaran").and_then(|v| v.as_array()) {
            let e1_ct = ctx.e1_val("southampton_npl_r71.json", "CT", "rel", None);
            let e1_trim = ctx.e1_val("southampton_npl_r71.json", "trim_deg", "abs", None);
            for row in npl_rows {
                let cfg = row.req_str("config")?.replace('.', "p");
                let s_lbl = format!("s/L = {}", fmt_g(row.req_f64("s_over_L")?, 6));
                let f = row.req_f64("Fn")?;
                let tag = fn_tag(f);
                let fs = fmt_g(f, 6);
                let regime = transom_regime(row)?;
                let sink_efd = row.req_f64("sink_pct_T_efd")?;
                out.push(
                    check_rel(
                        format!("hullwave.npl4b_cat.{cfg}.ct.{tag}"),
                        format!("Southampton NPL 4b catamaran ({s_lbl}) C_T ×10³ at Fn = {fs} ({regime} transom + Insel–Molland 1+βk, free sink and trim)"),
                        row.req_f64("Ct_pred_e3")?,
                        row.req_f64("Ct_efd_e3")?,
                        Some(res_tol),
                    )
                    .with_solver("hullwave")
                    .with_e1(e1_ct)
                    .with_target_source("scorecard_targets.resistance_rel"),
                );
                out.push(
                    check_abs(
                        format!("hullwave.npl4b_cat.{cfg}.sink.{tag}"),
                        format!("Southampton NPL 4b catamaran ({s_lbl}) sinkage / T (%) at Fn = {fs}"),
                        row.req_f64("sink_pct_T_pred")?,
                        sink_efd,
                        None,
                    )
                    .with_units("% T")
                    .with_solver("hullwave")
                    .with_e1(ctx.e1_val(
                        "southampton_npl_r71.json",
                        "sinkage_pct_T",
                        "abs",
                        Some(sink_efd),
                    )),
                );
                out.push(
                    check_abs(
                        format!("hullwave.npl4b_cat.{cfg}.trim.{tag}"),
                        format!("Southampton NPL 4b catamaran ({s_lbl}) trim at Fn = {fs}"),
                        row.req_f64("trim_pred_deg")?,
                        row.req_f64("trim_efd_deg")?,
                        None,
                    )
                    .with_units("deg")
                    .with_solver("hullwave")
                    .with_e1(e1_trim),
                );
            }
        }
    }
    Ok(out)
}

fn hullwave_surface(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let res_tol = ctx.target("resistance_rel")?;
    let hyd_tol = ctx.target("hydrostatics_rel")?;
    let rao_tol = ctx.target("motion_rao_rel")?;

    if let Some(hyd) = raw.get("test_6_1_hydrostatics").filter(|v| !v.is_null()) {
        for (cid, label, mk, rk) in [
            ("hyd.sphere.vol", "Clipped-surface submerged sphere volume", "sphere_vol_m3", "sphere_vol_exact_m3"),
            ("hyd.half_sphere.vol", "Clipped-surface half-submerged sphere volume", "half_sphere_vol_m3", "half_sphere_vol_exact_m3"),
            ("hyd.wigley.vol", "Clipped-surface Wigley hull displaced volume", "wigley_vol_m3", "wigley_vol_exact_m3"),
        ] {
            out.push(
                check_rel(cid, label, hyd.req_f64(mk)?, hyd.req_f64(rk)?, Some(hyd_tol))
                    .with_units("m³")
                    .with_ref(REF_ANALYTIC)
                    .with_solver("hullwave")
                    .with_target_source("scorecard_targets.hydrostatics_rel"),
            );
        }
    }
    if let Some(sph) = raw.get("test_6_3_sphere_added_mass").filter(|v| !v.is_null()) {
        out.push(
            check_rel(
                "sphere.a33",
                "Submerged sphere heave added mass A_33 vs infinite-fluid exact",
                sph.req_f64("A33_surface_kg")?,
                sph.req_f64("A33_exact_kg")?,
                Some(0.05),
            )
            .with_units("kg")
            .with_ref(REF_ANALYTIC)
            .with_solver("hullwave")
            .with_target_source("validate_hullwave_surface.py test_6_3"),
        );
    }
    if let Some(wig) = raw.get("test_6_4_wigley_kajitani").filter(|v| !v.is_null()) {
        let e1_cw = ctx.e1_val("wigley_kajitani_extended.json", "Cw", "rel", None);
        if let Some(rows) = wig.get("captive").and_then(|v| v.as_array()) {
            for row in rows {
                let f = row.req_f64("Fn")?;
                out.push(
                    check_rel(
                        format!("wigley.captive.cw.{}", fn_tag(f)),
                        format!("Kajitani (1983) Wigley captive wave drag C_W ×10³ at Fn = {}", fmt_g(f, 6)),
                        row.req_f64("Cw_surf_e3")?,
                        row.req_f64("Cw_efd_e3")?,
                        Some(res_tol),
                    )
                    .with_solver("hullwave")
                    .with_e1(e1_cw)
                    .with_target_source("scorecard_targets.resistance_rel"),
                );
            }
        }
    }
    if let Some(raos) = raw.get("test_6_5_wigley_iv_raos").filter(|v| !v.is_null())
        && let Some(cases) = raos.get("cases").and_then(|v| v.as_array())
    {
        for row in cases {
            let lam = row.req_f64("lam_over_L")?;
            let tag = lam_tag_f2(lam);
            let ls = fmt_g(lam, 6);
            out.push(
                check_rel(
                    format!("wigley_iv.{tag}.heave"),
                    format!("Wigley IV heave RAO vs reference HullWave, Fn = 0.20, λ/L = {ls}"),
                    row.req_f64("heave_rao_surface")?,
                    row.req_f64("heave_rao_hw_ref")?,
                    Some(rao_tol),
                )
                .with_ref(REF_CROSS)
                .with_solver("hullwave")
                .with_target_source("scorecard_targets.motion_rao_rel"),
            );
            out.push(
                check_rel(
                    format!("wigley_iv.{tag}.pitch"),
                    format!("Wigley IV pitch RAO vs reference HullWave, Fn = 0.20, λ/L = {ls}"),
                    row.req_f64("pitch_rao_surface")?,
                    row.req_f64("pitch_rao_hw_ref")?,
                    Some(rao_tol),
                )
                .with_ref(REF_CROSS)
                .with_solver("hullwave")
                .with_target_source("scorecard_targets.motion_rao_rel"),
            );
        }
    }
    if let Some(npl) = raw.get("test_6_7_npl4b").filter(|v| !v.is_null()) {
        let e1_ct = ctx.e1_val("southampton_npl_r71.json", "CT", "rel", None);
        let e1_trim = ctx.e1_val("southampton_npl_r71.json", "trim_deg", "abs", None);
        if let Some(rows) = npl.get("free_2dof").and_then(|v| v.as_array()) {
            for row in rows {
                let f = row.req_f64("Fn")?;
                let tag = fn_tag(f);
                let fs = fmt_g(f, 6);
                let regime = transom_regime(row)?;
                out.push(
                    check_rel(
                        format!("npl4b.ct.{tag}"),
                        format!("Southampton NPL 4b C_T ×10³ at Fn = {fs} ({regime} transom + ITTC-78 1+k, free sink and trim)"),
                        row.req_f64("Ct_pred_e3")?,
                        row.req_f64("Ct_efd_e3")?,
                        Some(res_tol),
                    )
                    .with_solver("hullwave")
                    .with_e1(e1_ct)
                    .with_target_source("scorecard_targets.resistance_rel"),
                );
                if row.get("trim_efd_deg").is_some_and(|v| !v.is_null()) {
                    out.push(
                        check_abs(
                            format!("npl4b.trim.{tag}"),
                            format!("Southampton NPL 4b trim at Fn = {fs}"),
                            row.req_f64("trim_pred_deg")?,
                            row.req_f64("trim_efd_deg")?,
                            None,
                        )
                        .with_units("deg")
                        .with_solver("hullwave")
                        .with_e1(e1_trim),
                    );
                }
            }
        }
    }
    Ok(out)
}

fn strip(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let rao_tol = gate_f64(ctx, "S1_seakeeping", "wigley_journee_rao_rel")?;
    let ar_tol = gate_f64(ctx, "S1_seakeeping", "wigley_journee_added_res_rel")?;
    let lin_tol = gate_f64(ctx, "S1_seakeeping", "small_amplitude_linear_limit_rel")?;
    let e1_jh = ctx.e1_val("journee_1992_wigley.json", "heave_rao", "rel", None);
    let e1_jp = ctx.e1_val("journee_1992_wigley.json", "pitch_rao", "rel", None);
    let e1_ja = ctx.e1_val("journee_1992_wigley.json", "added_resistance_sigma_aw", "rel", None);

    for row in raw.req("journee_wigley_iv_fn020")?.req_arr("points")? {
        let lam = row.req_f64("lamL")?;
        let tag = lam_tag_f2(lam);
        let ls = fmt_g(lam, 6);
        out.push(
            check_rel(
                format!("wigley.{tag}.heave"),
                format!("Wigley IV heave RAO, Fn = 0.20, λ/L = {ls}"),
                row.req_f64("heave_stf")?,
                row.req_f64("heave_efd")?,
                Some(rao_tol),
            )
            .with_solver("strip")
            .with_e1(e1_jh)
            .with_target_source("future_phase_gates.S1_seakeeping.wigley_journee_rao_rel"),
        );
        out.push(
            check_rel(
                format!("wigley.{tag}.pitch"),
                format!("Wigley IV pitch RAO, Fn = 0.20, λ/L = {ls}"),
                row.req_f64("pitch_stf")?,
                row.req_f64("pitch_efd")?,
                Some(rao_tol),
            )
            .with_solver("strip")
            .with_e1(e1_jp)
            .with_target_source("future_phase_gates.S1_seakeeping.wigley_journee_rao_rel"),
        );
        if let Some(sig_efd) = row.opt_f64("sigma_aw_efd")
            && sig_efd != 0.0
        {
            out.push(
                check_rel(
                    format!("wigley.{tag}.sigma_aw"),
                    format!("Wigley IV added resistance coefficient σ_aw, Fn = 0.20, λ/L = {ls}"),
                    row.req_f64("sigma_aw_stf")?,
                    sig_efd,
                    Some(ar_tol),
                )
                .with_solver("strip")
                .with_e1(e1_ja)
                .with_target_source("future_phase_gates.S1_seakeeping.wigley_journee_added_res_rel"),
            );
        }
    }
    for row in raw.req("s175_fn0275")?.req_arr("points")? {
        let lam = row.req_f64("lamL")?;
        let tag = lam_tag_f2(lam);
        let ls = fmt_g(lam, 6);
        out.push(
            check_rel(
                format!("s175.{tag}.heave"),
                format!("ITTC S-175 heave RAO, Fn = 0.275, λ/L = {ls}"),
                row.req_f64("heave_stf")?,
                row.req_f64("heave_efd")?,
                Some(rao_tol),
            )
            .with_solver("strip")
            .with_target_source("future_phase_gates.S1_seakeeping.wigley_journee_rao_rel"),
        );
        out.push(
            check_rel(
                format!("s175.{tag}.pitch"),
                format!("ITTC S-175 pitch RAO, Fn = 0.275, λ/L = {ls}"),
                row.req_f64("pitch_stf")?,
                row.req_f64("pitch_efd")?,
                Some(rao_tol),
            )
            .with_solver("strip")
            .with_target_source("future_phase_gates.S1_seakeeping.wigley_journee_rao_rel"),
        );
    }
    let lim = raw.req("physics_limit_checks")?;
    for (cid, label, key) in [
        ("limit.beam_heave", "Long beam-sea limit: heave RAO → 1", "beam_long_heave_rao"),
        ("limit.beam_sway", "Long beam-sea limit: sway / orbital amplitude → 1", "beam_long_sway_over_orbital"),
        ("limit.beam_roll", "Long beam-sea limit: roll / wave slope → 1", "beam_long_roll_rao_nonzero_zG"),
    ] {
        out.push(
            check_rel(cid, label, lim.req_f64(key)?, 1.0, Some(lin_tol))
                .with_ref(REF_ANALYTIC)
                .with_solver("strip")
                .with_target_source("future_phase_gates.S1_seakeeping.small_amplitude_linear_limit_rel"),
        );
    }
    Ok(out)
}

fn self_propulsion(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let force_tol = ctx.target("force_rel")?;
    let jbc = raw.req("jbc_case_1_5a")?;
    out.push(
        check_rel(
            "jbc15a.n",
            "JBC Case 1.5a self-propulsion point: shaft speed",
            jbc.req_f64("n_rps")?,
            jbc.req_f64("efd_n_rps")?,
            Some(force_tol),
        )
        .with_units("rps")
        .with_solver("prop")
        .with_e1(ctx.e1_val("t2015_jbc_wave_wake.json", "self_prop_n_rps", "rel", None))
        .with_target_source("scorecard_targets.force_rel"),
    );
    out.push(
        check_rel(
            "jbc15a.kt",
            "JBC Case 1.5a self-propulsion point: K_T",
            jbc.req_f64("KT")?,
            jbc.req_f64("efd_KT")?,
            Some(force_tol),
        )
        .with_solver("prop")
        .with_e1(ctx.e1_val("t2015_jbc_wave_wake.json", "self_prop_KT", "rel", None))
        .with_target_source("scorecard_targets.force_rel"),
    );
    let disk = raw.req("actuator_disk_conservation")?;
    out.push(
        check_bound(
            "disk.thrust",
            "Actuator-disk body force integrates to the commanded thrust (relative error)",
            Some(disk.req_f64("thrust_rel_err")?),
            "<=",
            1e-6,
        )
        .with_ref(REF_ANALYTIC)
        .with_solver("prop"),
    );
    out.push(
        check_bound(
            "disk.torque",
            "Actuator-disk body force integrates to the commanded torque (relative error)",
            Some(disk.req_f64("torque_rel_err")?),
            "<=",
            1e-6,
        )
        .with_ref(REF_ANALYTIC)
        .with_solver("prop"),
    );
    Ok(out)
}

fn hullwave_cad_seakeeping(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    if let Some(roll) = raw.get("test_c2_dtmb5415_roll_decay").filter(|v| !v.is_null()) {
        let efd_t = roll.req_f64("T_phi_efd_s")?;
        out.push(
            check_rel(
                "dtmb5415.roll_period",
                "DTMB 5415 free roll period, Fn = 0.138",
                roll.req_f64("T_phi_sim_s")?,
                efd_t,
                Some(ctx.target("period_rel")?),
            )
            .with_units("s")
            .with_solver("hullwave")
            .with_val_split(SPLIT_CALIBRATION)
            .with_e1(ctx.e1_val(
                "dtmb5415_roll_decay_pmm.json",
                "roll_period_s",
                "rel",
                Some(efd_t),
            ))
            .with_target_source("scorecard_targets.period_rel"),
        );
    }
    if let Some(kcs) = raw.get("test_c1_kcs_case_2_10").filter(|v| !v.is_null()) {
        emit_kcs_210_rows(
            &mut out,
            kcs.req_arr("cases")?,
            ctx,
            "hullwave",
            |r| Ok(r.req_str("case")?.to_string()),
            "lambda_over_Lpp",
            "efd_heave",
            "efd_pitch",
            "dCT_e3",
        )?;
    }
    Ok(out)
}

fn u1_foil(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let cl_tol = gate_f64(ctx, "U1_urans_foil", "naca_cl_rel")?;
    let cd_tol = gate_f64(ctx, "U1_urans_foil", "naca_cd_rel")?;
    let helm_tol = gate_f64(ctx, "U1_urans_foil", "helmbold_wing_cl_rel")?;
    let amc_cl_tol = gate_f64(ctx, "U1_urans_foil", "amc_naca0009_cl_rel")?;
    let amc_cm_tol = gate_f64(ctx, "U1_urans_foil", "amc_naca0009_cm_rel")?;
    let ppw_tol = gate_f64(ctx, "U1_urans_foil", "parkin_perry_wu_lift_ratio_rel")?;
    let res_tol = ctx.target("resistance_rel")?;
    let src = "future_phase_gates.U1_urans_foil.";

    for (key, name) in [("naca0012", "NACA 0012"), ("naca2412", "NACA 2412")] {
        let e1_cl = if key == "naca0012" {
            ctx.e1_val("naca0012_ladson_tmr.json", "CL", "rel", None)
        } else {
            None
        };
        let e1_cd = if key == "naca0012" {
            ctx.e1_val("naca0012_ladson_tmr.json", "CD", "rel", None)
        } else {
            None
        };
        if let Some(entries) = raw.get(key).and_then(|v| v.as_object()) {
            let mut sorted: Vec<(&String, &JVal)> = entries.iter().map(|(k, v)| (k, v)).collect();
            sorted.sort_by(|a, b| a.0.cmp(b.0));
            for (grid, sec) in sorted {
                let Some(modes) = sec.get("modes").and_then(|v| v.as_object()) else {
                    continue;
                };
                let c_cells_str = sec
                    .get("c_cells")
                    .map(|v| v.to_display_str())
                    .unwrap_or_else(|| grid.trim_start_matches('c').to_string());
                let cells = format!("{c_cells_str} cells per chord");
                for (mode, rows_v) in modes {
                    let variant = mode_name(mode);
                    for row in rows_v.as_array().ok_or("modes value not array")? {
                        let a = row.req_f64("alpha_deg")?;
                        let a_s = fmt_g(a, 6);
                        let tag = format!("{key}.{grid}.a{a_s}.{mode}");
                        let cl_efd = row.req_f64("CL_efd")?;
                        if cl_efd.abs() > 0.05 {
                            out.push(
                                check_rel(
                                    format!("{tag}.cl"),
                                    format!("{name} section C_L at α = {a_s}°, {cells}"),
                                    row.req_f64("CL")?,
                                    cl_efd,
                                    Some(cl_tol),
                                )
                                .with_variant(variant)
                                .with_solver("interfoam")
                                .with_val_tier(VAL_TIER_UNIT)
                                .with_e1(e1_cl)
                                .with_target_source(format!("{src}naca_cl_rel")),
                            );
                        } else {
                            out.push(
                                check_abs(
                                    format!("{tag}.cl"),
                                    format!("{name} section C_L at α = {a_s}°, {cells}"),
                                    row.req_f64("CL")?,
                                    cl_efd,
                                    None,
                                )
                                .with_variant(variant)
                                .with_solver("interfoam")
                                .with_val_tier(VAL_TIER_UNIT),
                            );
                        }
                        out.push(
                            check_rel(
                                format!("{tag}.cd"),
                                format!("{name} section C_D at α = {a_s}°, {cells}"),
                                row.req_f64("CD")?,
                                row.req_f64("CD_efd")?,
                                Some(cd_tol),
                            )
                            .with_variant(variant)
                            .with_solver("interfoam")
                            .with_val_tier(VAL_TIER_UNIT)
                            .with_e1(e1_cd)
                            .with_target_source(format!("{src}naca_cd_rel")),
                        );
                        if row.contains_key("CD_p") && row.contains_key("CD_v") {
                            emit_drag_decomp(
                                &mut out,
                                format!("{tag}.cd_p"),
                                format!("{name} section pressure drag C_D,p at α = {a_s}°, {cells}"),
                                row.req_f64("CD_p")?,
                                format!("{tag}.cd_v"),
                                format!("{name} section viscous friction drag C_D,v at α = {a_s}°, {cells}"),
                                row.req_f64("CD_v")?,
                                None,
                                variant,
                                VAL_TIER_UNIT,
                                "",
                            );
                        }
                    }
                }
            }
        }
    }
    if let Some(wings) = raw
        .get("helmbold")
        .and_then(|v| v.get("wings"))
        .and_then(|v| v.as_array())
    {
        for w in wings {
            let ar = w.req_f64("AR")?;
            let ar_s = fmt_g(ar, 6);
            out.push(
                check_rel(
                    format!("helmbold.ar{ar_s}.cl"),
                    format!("Rectangular NACA 0012 wing, AR = {ar_s}: C_L at α = 5° vs Helmbold"),
                    w.req_f64("CL_a5")?,
                    w.req_f64("CL_helmbold")?,
                    Some(helm_tol),
                )
                .with_ref(REF_ANALYTIC)
                .with_solver("interfoam")
                .with_target_source(format!("{src}helmbold_wing_cl_rel")),
            );
        }
    }
    if let Some(entries) = raw.get("amc0009").and_then(|v| v.as_object()) {
        let mut sorted: Vec<(&String, &JVal)> = entries.iter().map(|(k, v)| (k, v)).collect();
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        for (grid, sec) in sorted {
            if let Some(points) = sec.get("points").and_then(|v| v.as_array()) {
                let cmc = fmt_g(sec.req_f64("c_mean_cells")?, 6);
                for row in points {
                    let a = row.req_f64("alpha_deg")?;
                    let a_s = fmt_g(a, 6);
                    let tag = format!("amc0009.{grid}.a{a_s}");
                    let head = format!(
                        "AMC tapered NACA 0009 hydrofoil (Zarruk et al. 2014), α = {a_s}°, {cmc} cells per mean chord:"
                    );
                    let cl_efd = row.req_f64("CL_efd")?;
                    let cm_efd = row.req_f64("CM_efd")?;
                    let cd_efd = row.req_f64("CD_efd")?;
                    out.push(
                        check_rel(format!("{tag}.cl"), format!("{head} C_L"), row.req_f64("CL")?, cl_efd, Some(amc_cl_tol))
                            .with_solver("interfoam")
                            .with_val_tier(VAL_TIER_BENCHMARK)
                            .with_e1(ctx.e1_val("zarruk_2014_amc_naca0009.json", "CL", "rel", Some(cl_efd)))
                            .with_target_source(format!("{src}amc_naca0009_cl_rel")),
                    );
                    out.push(
                        check_rel(format!("{tag}.cm"), format!("{head} C_M"), row.req_f64("CM")?, cm_efd, Some(amc_cm_tol))
                            .with_solver("interfoam")
                            .with_val_tier(VAL_TIER_BENCHMARK)
                            .with_e1(ctx.e1_val("zarruk_2014_amc_naca0009.json", "CM", "rel", Some(cm_efd)))
                            .with_target_source(format!("{src}amc_naca0009_cm_rel")),
                    );
                    out.push(
                        check_rel(
                            format!("{tag}.cd"),
                            format!("{head} C_D with the mounting disk"),
                            row.req_f64("CD_plus_disk")?,
                            cd_efd,
                            Some(res_tol),
                        )
                        .with_solver("interfoam")
                        .with_val_tier(VAL_TIER_BENCHMARK)
                        .with_e1(ctx.e1_val("zarruk_2014_amc_naca0009.json", "CD", "rel", Some(cd_efd)))
                        .with_target_source("scorecard_targets.resistance_rel"),
                    );
                    if row.contains_key("CD_p") && row.contains_key("CD_v") {
                        emit_drag_decomp(
                            &mut out,
                            format!("{tag}.cd_p"),
                            format!("{head} pressure drag C_D,p (bare foil)"),
                            row.req_f64("CD_p")?,
                            format!("{tag}.cd_v"),
                            format!("{head} viscous friction drag C_D,v (bare foil)"),
                            row.req_f64("CD_v")?,
                            None,
                            "",
                            VAL_TIER_BENCHMARK,
                            "",
                        );
                    }
                }
            }
        }
    }
    if let Some(depths) = raw
        .get("freesurface")
        .and_then(|v| v.get("depths"))
        .and_then(|v| v.as_array())
    {
        for row in depths.iter().skip(1) {
            let h = row.req_f64("h_over_c")?;
            out.push(
                check_rel(
                    format!("ppw.h{}", p_g(h)),
                    format!("Submerged foil lift ratio C_L/C_L,deep at h/c = {} vs Parkin, Perry and Wu / Wadlin", fmt_g(h, 6)),
                    row.req_f64("CL_ratio")?,
                    row.req_f64("biplane_ratio")?,
                    Some(ppw_tol),
                )
                .with_ref(REF_ANALYTIC)
                .with_solver("interfoam")
                .with_target_source(format!("{src}parkin_perry_wu_lift_ratio_rel")),
            );
        }
    }
    Ok(out)
}

fn kw_sst(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let res = raw.req("results")?;
    if let Some(waves) = res.get("waves60s").filter(|v| !v.is_null()) {
        let tol = gate_f64(ctx, "S1_seakeeping", "irregular_hs_rel")?;
        for mode in ["sa", "sst"] {
            if let Some(m) = waves.get(mode) {
                out.push(
                    check_rel(
                        format!("waves60s.hs_retention.{mode}"),
                        "Irregular head sea, 60 s: significant wave height kept at midship",
                        m.req_f64("Hs_retention")?,
                        1.0,
                        Some(tol),
                    )
                    .with_ref(REF_ANALYTIC)
                    .with_variant(mode_name(mode))
                    .with_solver("seakeeping")
                    .with_target_source("future_phase_gates.S1_seakeeping.irregular_hs_rel"),
                );
            }
        }
    }
    if let Some(hb) = res.get("hb5").filter(|v| !v.is_null()) {
        let res_tol = ctx.target("resistance_rel")?;
        let of_ref = hb.req_f64("openfoam_w6_m2_N")?;
        for (mode, m) in hb.req_obj("models")? {
            out.push(
                check_rel(
                    format!("hb5.fx.{mode}"),
                    "Hummingbird catamaran drag at 6 m/s vs OpenFOAM v2512 (HB-5)",
                    m.req_f64("Fx_boat_1025_N")?,
                    of_ref,
                    Some(res_tol),
                )
                .with_units("N")
                .with_ref(REF_CROSS)
                .with_variant(mode_name(mode))
                .with_solver("interfoam")
                .with_target_source("scorecard_targets.resistance_rel"),
            );
        }
    }
    if let Some(dt) = res.get("dtmb5415").filter(|v| !v.is_null()) {
        let efd = dt.req("efd_insean_Fn0280_beta10")?;
        let force_tol = ctx.target("force_rel")?;
        let e1 = ctx.e1_val("dtmb5415_roll_decay_pmm.json", "static_drift_force", "rel", None);
        for (mode, m) in dt.req_obj("models")? {
            emit_drift_3dof(
                &mut out,
                "dtmb5415",
                "DTMB 5415 static drift β = 10°, Fn = 0.28 (INSEAN):",
                m,
                efd,
                ("FX_body_N", "FX_N"),
                ("FY_body_N", "FY_N"),
                ("MZ_Nm", "MZ_Nm"),
                &format!(".{mode}"),
                force_tol,
                "seakeeping",
                "",
                mode_name(mode),
                e1,
                "scorecard_targets.force_rel",
            )?;
        }
    }
    Ok(out)
}

fn hummingbird(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let hyd_tol = ctx.target("hydrostatics_rel")?;
    let res_tol = ctx.target("resistance_rel")?;
    let rao_tol = ctx.target("motion_rao_rel")?;
    let ar_tol = ctx.target("added_resistance_rel")?;
    let lift_tol = ctx.target("lift_rel")?;
    let rb_tol = ctx.target("rest_buoyancy_rel")?;
    let suites = raw.req("suites")?;
    let of = ctx.load("validation/literature/hummingbird_openfoam.json")?;

    if let Some(hy) = suites.get("hydro").filter(|v| !v.is_null()) {
        out.push(
            check_bound(
                "hb1.vol",
                "HB-1 demihull displaced volume, relative error vs OpenFOAM mesh",
                Some(hy.req_f64("err_vol_rel")?),
                "<=",
                hyd_tol,
            )
            .with_ref(REF_CROSS)
            .with_solver("hydro")
            .with_target_source("scorecard_targets.hydrostatics_rel"),
        );
        out.push(
            check_bound(
                "hb1.lcb",
                "HB-1 LCB, relative error vs OpenFOAM mesh",
                Some(hy.req_f64("err_lcb_rel")?),
                "<=",
                hyd_tol,
            )
            .with_ref(REF_CROSS)
            .with_solver("hydro")
            .with_target_source("scorecard_targets.hydrostatics_rel"),
        );
    }
    if let Some(hw) = suites.get("hullwave").filter(|v| !v.is_null()) {
        out.push(
            check_rel(
                "hb3b.vol",
                "HB-3b clipped-surface catamaran displaced volume vs OpenFOAM mesh",
                hw.req_f64("V_cat_m3")?,
                hw.req_f64("of_V_cat_m3")?,
                Some(hyd_tol),
            )
            .with_units("m³")
            .with_ref(REF_CROSS)
            .with_solver("hullwave")
            .with_target_source("scorecard_targets.hydrostatics_rel"),
        );
        let fx = hw.req("w6_m2_fixed")?;
        out.push(
            check_info(
                "hb3b.w6_m2.rt",
                "HB-3b catamaran drag at 6 m/s, fixed attitude (unsettled dynamic squat)",
                fx.req_f64("Rt_N")?,
                Some(fx.req_f64("of_Fx_total_N")?),
            )
            .with_units("N")
            .with_ref(REF_CROSS)
            .with_solver("hullwave"),
        );
        if let Some(free) = hw.get("free_2dof").and_then(|v| v.as_object()) {
            for (cname, c) in free {
                let s = cname.to_lowercase();
                out.push(
                    check_rel(
                        format!("hb3b.{s}.rt"),
                        format!("HB-3b catamaran drag at 6 m/s, free 2-DOF `{cname}`"),
                        c.req_f64("Rt_hull_N")?,
                        c.req_f64("of_Fx_total_N")?,
                        Some(res_tol),
                    )
                    .with_units("N")
                    .with_ref(REF_CROSS)
                    .with_solver("hullwave")
                    .with_target_source("scorecard_targets.resistance_rel"),
                );
                out.push(
                    check_abs(
                        format!("hb3b.{s}.pitch"),
                        format!("HB-3b catamaran free-running trim at 6 m/s, `{cname}`"),
                        c.req_f64("pitch_deg")?,
                        c.req_f64("of_pitch_deg")?,
                        None,
                    )
                    .with_units("deg")
                    .with_ref(REF_CROSS)
                    .with_solver("hullwave"),
                );
            }
        }
    }
    if let Some(vi) = suites.get("interfoam").filter(|v| !v.is_null()) {
        out.push(
            check_rel(
                "hb5.rest_buoyancy",
                "HB-5 demihull rest buoyancy on the 8 cm grid",
                vi.req_f64("rest_buoy_demi_N")?,
                vi.req_f64("rest_buoy_exact_1000_N")?,
                Some(rb_tol),
            )
            .with_units("N")
            .with_ref(REF_ANALYTIC)
            .with_solver("interfoam")
            .with_target_source("scorecard_targets.rest_buoyancy_rel"),
        );
        let of_fx = of["calm_water_openfoam"]["bare_hull_fixed"][0]["Fx_total_N"]
            .as_f64()
            .ok_or("missing hummingbird_openfoam Fx_total_N")?;
        for (name, m) in vi.req_obj("models")? {
            let variant = name.split_whitespace().last().unwrap_or(name.as_str());
            out.push(
                check_rel(
                    format!("hb5.fx.{}", variant.to_lowercase()),
                    "HB-5 catamaran drag at 6 m/s, fixed attitude",
                    m.req_f64("Fx_boat_1025_N")?,
                    of_fx,
                    Some(res_tol),
                )
                .with_units("N")
                .with_variant(variant)
                .with_ref(REF_CROSS)
                .with_solver("interfoam")
                .with_target_source("scorecard_targets.resistance_rel"),
            );
        }
    }
    if let Some(sk) = suites.get("seakeeping").filter(|v| !v.is_null()) {
        let of_free = of["calm_water_openfoam"]["bare_hull_free_2dof"]
            .as_array()
            .and_then(|arr| arr.iter().find(|c| c["case"].as_str() == Some("w6_free")))
            .ok_or("missing w6_free in hummingbird_openfoam")?;
        let of_bare = &of["head_waves_openfoam"]["bare_hull_2dof"];
        out.push(
            check_abs(
                "hb7.calm_pitch",
                "HB-7 calm free-running trim at 6 m/s",
                sk.req("calm_2dof")?.req_f64("w6_free_pitch_deg")?,
                of_free["pitch_deg"].as_f64().ok_or("missing pitch_deg")?,
                None,
            )
            .with_units("deg")
            .with_ref(REF_CROSS)
            .with_solver("seakeeping"),
        );
        let bare = sk.req("bare_hull_waves")?;
        out.push(
            check_rel(
                "hb7.heave_rao",
                "HB-7 bare hull in head waves (H = 0.36 m, T = 2.4 s): heave RAO",
                bare.req_f64("heave_rao")?,
                of_bare["heave_rao"].as_f64().ok_or("missing heave_rao")?,
                Some(rao_tol),
            )
            .with_ref(REF_CROSS)
            .with_solver("seakeeping")
            .with_target_source("scorecard_targets.motion_rao_rel"),
        );
        out.push(
            check_rel(
                "hb7.pitch_rao",
                "HB-7 bare hull in head waves (H = 0.36 m, T = 2.4 s): pitch RAO",
                bare.req_f64("pitch_rao_slope")?,
                of_bare["pitch_rao_slope"].as_f64().ok_or("missing pitch_rao_slope")?,
                Some(rao_tol),
            )
            .with_ref(REF_CROSS)
            .with_solver("seakeeping")
            .with_target_source("scorecard_targets.motion_rao_rel"),
        );
        out.push(
            check_rel(
                "hb7.added_res",
                "HB-7 bare hull in head waves: added resistance",
                bare.req_f64("added_res_N")?,
                of_bare["added_resistance_hull_N"]
                    .as_f64()
                    .ok_or("missing added_resistance_hull_N")?,
                Some(ar_tol),
            )
            .with_units("N")
            .with_ref(REF_CROSS)
            .with_solver("seakeeping")
            .with_target_source("scorecard_targets.added_resistance_rel"),
        );
    }
    if let Some(pa) = suites.get("parametric").filter(|v| !v.is_null()) {
        out.push(
            check_info(
                "hb8.trim_slope",
                "HB-8 calm trim sensitivity to foil LCG, ×1.25 foil",
                pa.req_f64("x125_trim_slope_deg_per_m")?,
                Some(pa.req_f64("of_x125_trim_slope_deg_per_m")?),
            )
            .with_units("deg/m")
            .with_ref(REF_CROSS)
            .with_solver("seakeeping"),
        );
        for (key, row) in pa.req_obj("wave_parametric")? {
            out.push(
                check_rel(
                    format!("hb8.{key}.pitch"),
                    format!("HB-8 foil-stabilized head waves `{key}`: pitch peak to peak"),
                    row.req_f64("pitch_p2p_deg")?,
                    row.req_f64("of_pitch_p2p_deg")?,
                    Some(rao_tol),
                )
                .with_units("deg")
                .with_ref(REF_CROSS)
                .with_solver("seakeeping")
                .with_target_source("scorecard_targets.motion_rao_rel"),
            );
            out.push(
                check_rel(
                    format!("hb8.{key}.heave"),
                    format!("HB-8 foil-stabilized head waves `{key}`: heave peak to peak"),
                    row.req_f64("heave_p2p_mm")?,
                    row.req_f64("of_heave_p2p_mm")?,
                    Some(rao_tol),
                )
                .with_units("mm")
                .with_ref(REF_CROSS)
                .with_solver("seakeeping")
                .with_target_source("scorecard_targets.motion_rao_rel"),
            );
        }
    }
    if let Some(fp) = suites.get("foil_polar").filter(|v| !v.is_null()) {
        let foil_res = fp.req("foil_res")?.to_display_str();
        let of_slope = fp.req_f64("of_lift_slope_N_per_deg")?;
        for (key, variant) in [("interfoam_sdf_les", "LES"), ("interfoam_sdf_sa", "SA")] {
            if let Some(m) = fp.get(key) {
                out.push(
                    check_rel(
                        format!("hb9.lift_slope.{}", variant.to_lowercase()),
                        format!("HB-9 isolated T-foil lift slope, {foil_res} grid"),
                        m.req_f64("lift_slope_N_per_deg")?,
                        of_slope,
                        Some(lift_tol),
                    )
                    .with_units("N/deg")
                    .with_variant(variant)
                    .with_ref(REF_CROSS)
                    .with_solver("interfoam")
                    .with_target_source("scorecard_targets.lift_rel"),
                );
            }
        }
    }
    Ok(out)
}

fn cavitation(raw: &JVal, _ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    for (key, variant) in [("naca0015_les_sweep", "LES"), ("naca0015_sst_check", "SST")] {
        let Some(sec) = raw.get(key).filter(|v| !v.is_null()) else {
            continue;
        };
        let base = sec.req("baseline_noncav")?;
        let alpha = fmt_g(sec.req_f64("alpha_deg")?, 6);
        let c_cells = sec.req("c_cells")?.to_display_str();
        out.push(
            check_info(
                format!("naca0015.wet_cl.{}", variant.to_lowercase()),
                format!("NACA 0015 at α = {alpha}°, non-cavitating C_L, {c_cells} cells per chord"),
                base.req_f64("CL")?,
                None,
            )
            .with_ref(REF_ANALYTIC)
            .with_variant(variant)
            .with_solver("interfoam"),
        );
        for row in sec.req_arr("sweep")? {
            let sigma = row.req_f64("sigma")?;
            let Some(cp_mean) = row.opt_f64("Cp_cav_mean") else {
                continue;
            };
            let lc = row.req_f64("Lc_over_c_10_mean")?;
            let tag = format!("naca0015.s{}.{}", p_f1(sigma), variant.to_lowercase());
            let ss = fmt_g(sigma, 6);
            out.push(
                check_rel(
                    format!("{tag}.cp"),
                    format!("NACA 0015 sheet cavity at σ = {ss}: cavity pressure −C_p vs σ"),
                    -cp_mean,
                    sigma,
                    Some(if lc >= 0.15 { 0.03 } else { 0.10 }),
                )
                .with_variant(variant)
                .with_ref(REF_ANALYTIC)
                .with_solver("interfoam")
                .with_target_source("validate_cavitation.py sweep_pressure_pinning"),
            );
            out.push(
                check_info(
                    format!("{tag}.lc"),
                    format!("NACA 0015 sheet cavity at σ = {ss}: cavity length / chord"),
                    lc,
                    None,
                )
                .with_ref(REF_ANALYTIC)
                .with_variant(variant)
                .with_solver("interfoam"),
            );
        }
    }
    Ok(out)
}

fn hullwave_foiling_efd(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let lift_tol = ctx.target("lift_rel")?;
    let res_tol = ctx.target("resistance_rel")?;

    if let Some(depths) = raw
        .get("wadlin_1955")
        .and_then(|v| v.get("depths"))
        .and_then(|v| v.as_array())
    {
        for row in depths {
            let h = row.req_f64("h_over_c")?;
            out.push(
                check_rel(
                    format!("wadlin1955.h{}", p_f2(h)),
                    format!("Wadlin (1955) submerged foil lift ratio C_L/C_L,∞ at h/c = {} (image method)", fmt_g(h, 6)),
                    row.req_f64("CL_over_CL_inf_image")?,
                    row.req_f64("wadlin_1955_ref_ratio")?,
                    Some(lift_tol),
                )
                .with_ref(REF_ANALYTIC)
                .with_solver("hullwave")
                .with_target_source("scorecard_targets.lift_rel"),
            );
        }
    }
    if let Some(cat) = raw.get("catamaran_hull_vane_2026").filter(|v| !v.is_null()) {
        if let Some(sweep) = cat.get("speed_sweep").and_then(|v| v.as_array()) {
            for row in sweep {
                let f = row.req_f64("Fn")?;
                let tag = format!("hullvane.{}", fn_tag(f));
                let at = format!("Catamaran with Hull Vane, Fn = {f:.3}");
                out.push(
                    check_rel(
                        format!("{tag}.hv0.rt"),
                        format!("{at}: bare hull (HV0) total resistance"),
                        row.req_f64("HV0_Rt_pred_N")?,
                        row.req_f64("HV0_Rt_efd_N")?,
                        Some(res_tol),
                    )
                    .with_units("N")
                    .with_solver("hullwave")
                    .with_val_tier(VAL_TIER_BENCHMARK)
                    .with_meas(MEAS_L1_GLOBAL)
                    .with_target_source("scorecard_targets.resistance_rel"),
                );
                out.push(
                    check_abs(
                        format!("{tag}.hv0.trim"),
                        format!("{at}: bare hull (HV0) trim"),
                        row.req_f64("HV0_trim_pred_deg")?,
                        row.req_f64("HV0_trim_efd_deg")?,
                        None,
                    )
                    .with_units("deg")
                    .with_solver("hullwave")
                    .with_val_tier(VAL_TIER_BENCHMARK)
                    .with_meas(MEAS_L1_GLOBAL),
                );
                for cfg in ["HV3", "HV7"] {
                    let cl = cfg.to_lowercase();
                    out.push(
                        check_abs(
                            format!("{tag}.{cl}.drt"),
                            format!("{at}: {cfg} change in resistance vs bare hull"),
                            row.req_f64(&format!("{cfg}_dRt_pred_pct"))?,
                            row.req_f64(&format!("{cfg}_dRt_efd_pct"))?,
                            None,
                        )
                        .with_units("% pts")
                        .with_solver("hullwave")
                        .with_val_tier(VAL_TIER_SUBSYSTEM),
                    );
                    out.push(
                        check_abs(
                            format!("{tag}.{cl}.trim"),
                            format!("{at}: {cfg} trim"),
                            row.req_f64(&format!("{cfg}_trim_pred_deg"))?,
                            row.req_f64(&format!("{cfg}_trim_efd_deg"))?,
                            None,
                        )
                        .with_units("deg")
                        .with_solver("hullwave")
                        .with_val_tier(VAL_TIER_SUBSYSTEM),
                    );
                }
            }
        }
        if let Some(hump) = cat.get("hump_matrix").and_then(|v| v.as_array()) {
            for row in hump {
                let cfg = row.req_str("config")?;
                out.push(
                    check_abs(
                        format!("hullvane.hump.{}.drt", cfg.to_lowercase()),
                        format!("Catamaran with Hull Vane at the wave hump (Fn = 0.457): {cfg} change in resistance vs bare hull"),
                        row.req_f64("dRt_pred_pct")?,
                        row.req_f64("dRt_efd_pct")?,
                        None,
                    )
                    .with_units("% pts")
                    .with_solver("hullwave")
                    .with_val_tier(VAL_TIER_SUBSYSTEM),
                );
            }
        }
    }
    Ok(out)
}

fn lit_viscous(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let res_tol = ctx.target("resistance_rel")?;
    let rb_tol = ctx.target("rest_buoyancy_rel")?;
    let rao_tol = ctx.target("motion_rao_rel")?;
    let suites = raw.req("suites")?;

    if let Some(sub) = suites.get("suboff").filter(|v| !v.is_null()) {
        out.push(
            check_rel(
                "suboff.rest_buoyancy",
                "DARPA SUBOFF AFF-1 rest buoyancy",
                sub.req_f64("rest_buoy_N")?,
                sub.req_f64("rest_buoy_exact_N")?,
                Some(rb_tol),
            )
            .with_units("N")
            .with_ref(REF_ANALYTIC)
            .with_solver("interfoam")
            .with_target_source("scorecard_targets.rest_buoyancy_rel"),
        );
        for row in sub.req_arr("speeds")? {
            let kn = row.req_f64("speed_kn")?;
            let prefix = format!("suboff.drag.{}kn", p_f2(kn));
            per_closure(
                &mut out,
                &prefix,
                &format!("DARPA SUBOFF AFF-1 drag at {kn:.2} kn (single phase)"),
                row,
                "R_{tag}_N",
                row.req_f64("R_efd_N")?,
                res_tol,
                &ClosureOpts {
                    solver: "interfoam",
                    units: "N",
                    val_split: SPLIT_CALIBRATION,
                    target_source: "scorecard_targets.resistance_rel",
                    ..Default::default()
                },
            )?;
            emit_per_closure_ct_decomp(
                &mut out,
                &prefix,
                &format!("DARPA SUBOFF AFF-1 pressure drag C_T,p ×10³ at {kn:.2} kn"),
                &format!("DARPA SUBOFF AFF-1 viscous friction drag C_T,v ×10³ at {kn:.2} kn"),
                row,
                SPLIT_CALIBRATION,
            )?;
        }
    }

    let hull_name = |brick: &str| -> Option<&'static str> {
        match brick {
            "series60_cb060" => Some("Series 60 C_B = 0.60"),
            "dsyhs_sysser01" => Some("DSYHS Sysser 01"),
            "kcs" => Some("KCS"),
            "dtc" => Some("DTC"),
            "kvlcc2" => Some("KVLCC2"),
            _ => None,
        }
    };
    let mut seen_bricks: HashSet<String> = HashSet::new();
    if let Some(entries) = suites.get("interfoam").and_then(|v| v.as_object()) {
        for (label, row) in entries {
            let name = label
                .replace('_', " ")
                .replace("Fn0", "Fn 0.")
                .replace("FridsmaA V4", "Fridsma A V/√L = 4, fixed +4° trim");
            let s = slug(label);
            let brick = row
                .get("brick")
                .and_then(|v| v.as_str())
                .unwrap_or(s.as_str());
            if label != "FridsmaA_V4" {
                let hname = hull_name(brick).unwrap_or(name.as_str());
                emit_rest_buoy_once(
                    &mut out,
                    &mut seen_bricks,
                    brick,
                    format!("hulls.{}.rest_buoyancy", slug(brick)),
                    hname,
                    row.req_f64("rest_buoy_err")?,
                    ctx,
                )?;
            }
            per_closure(
                &mut out,
                &format!("hulls.{s}.rt"),
                &format!("{name} total resistance"),
                row,
                "R_{tag}_N",
                row.req_f64("R_efd_N")?,
                res_tol,
                &ClosureOpts {
                    solver: "interfoam",
                    units: "N",
                    target_source: "scorecard_targets.resistance_rel",
                    ..Default::default()
                },
            )?;
            emit_per_closure_ct_decomp(
                &mut out,
                &format!("hulls.{s}"),
                &format!("{name} pressure/wave drag C_T,p ×10³"),
                &format!("{name} viscous friction drag C_T,v ×10³"),
                row,
                "",
            )?;
        }
    }

    let transom_name = |brick: &str| -> Option<&'static str> {
        match brick {
            "athena_5365" => Some("R/V Athena 5365"),
            "npl4b" => Some("Southampton NPL 4b"),
            "dtmb5415" => Some("DTMB 5415"),
            _ => None,
        }
    };
    let e1_ath = ctx.e1_val("athena_5365_compendium_2007.json", "RT", "rel", None);
    let e1_npl = ctx.e1_val("southampton_npl_r71.json", "CT", "rel", None);
    let mut seen_transom: HashSet<String> = HashSet::new();
    if let Some(entries) = suites.get("wet_transom").and_then(|v| v.as_object()) {
        for (label, row) in entries {
            let brick = row.req_str("brick")?;
            let hname = transom_name(brick).unwrap_or(brick);
            emit_rest_buoy_once(
                &mut out,
                &mut seen_transom,
                brick,
                format!("transom.{}.rest_buoyancy", slug(brick)),
                hname,
                row.req_f64("rest_buoy_err")?,
                ctx,
            )?;
            let s = slug(label);
            let regime = row.get("regime").and_then(|v| v.as_str()).unwrap_or("");
            let reg_str = if regime.is_empty() {
                String::new()
            } else {
                format!(" ({regime} transom)")
            };
            let e1 = match brick {
                "athena_5365" => e1_ath,
                "npl4b" => e1_npl,
                _ => None,
            };
            per_closure(
                &mut out,
                &format!("transom.{s}.rt"),
                &format!("{hname} Fn = {:.2}{reg_str} total resistance", row.req_f64("Fn")?),
                row,
                "R_{tag}_N",
                row.req_f64("R_efd_N")?,
                res_tol,
                &ClosureOpts {
                    solver: "interfoam",
                    units: "N",
                    val_split: SPLIT_CALIBRATION,
                    e1_uncert: e1,
                    target_source: "scorecard_targets.resistance_rel",
                    ..Default::default()
                },
            )?;
        }
    }

    if let Some(wad) = suites.get("wadlin").filter(|v| !v.is_null()) {
        let ppw_tol = gate_f64(ctx, "U1_urans_foil", "parkin_perry_wu_lift_ratio_rel")?;
        for row in wad.req_arr("depths")?.iter().skip(1) {
            let h = row.req_f64("h_over_c")?;
            out.push(
                check_rel(
                    format!("wadlin.cl_ratio.h{}", p_f2(h)),
                    format!("Wadlin NACA 64₁A412 lift ratio C_L/C_L,deep at h/c = {} (LES, dx = 20 mm)", fmt_g(h, 6)),
                    row.req_f64("CL_ratio")?,
                    row.req_f64("biplane_theory_ratio")?,
                    Some(ppw_tol),
                )
                .with_ref(REF_ANALYTIC)
                .with_solver("interfoam")
                .with_target_source("future_phase_gates.U1_urans_foil.parkin_perry_wu_lift_ratio_rel"),
            );
        }
    }

    if let Some(sk) = suites.get("seakeeping").filter(|v| !v.is_null()) {
        let kcs = sk.req_arr("kcs_case_2_10")?;
        if let Some(first) = kcs.first()
            && first.contains_key("CT_e3")
        {
            out.push(
                check_rel(
                    "kcs210.c0.ct",
                    "KCS Case 2.10 C0 calm C_T ×10³",
                    first.req_f64("CT_e3")?,
                    first.req_f64("efd_CT_e3")?,
                    Some(res_tol),
                )
                .with_solver("seakeeping")
                .with_e1(ctx.e1_val("t2015_kcs_seakeeping.json", "CT", "rel", None))
                .with_target_source("scorecard_targets.resistance_rel"),
            );
        }
        if kcs.len() > 1 {
            emit_kcs_210_rows(
                &mut out,
                &kcs[1..],
                ctx,
                "seakeeping",
                |r| {
                    let t = r.req_str("tag")?;
                    Ok(t.rsplit('_').next().unwrap_or(t).to_string())
                },
                "lam_over_L",
                "efd_heave_rao",
                "efd_pitch_rao",
                "pred_dCT_e3",
            )?;
        }
        for row in sk.req_arr("s175_head_waves")? {
            let lam = row.req_f64("lam_over_L")?;
            let tag = lam_tag_f1(lam);
            let ls = fmt_g(lam, 6);
            out.push(
                check_rel(
                    format!("s175.{tag}.heave"),
                    format!("ITTC S-175 heave RAO, λ/L = {ls}"),
                    row.req_f64("rao_heave")?,
                    row.req_f64("ittc_ref_heave")?,
                    Some(rao_tol),
                )
                .with_solver("seakeeping")
                .with_target_source("scorecard_targets.motion_rao_rel"),
            );
            out.push(
                check_rel(
                    format!("s175.{tag}.pitch"),
                    format!("ITTC S-175 pitch RAO, λ/L = {ls}"),
                    row.req_f64("rao_pitch")?,
                    row.req_f64("ittc_ref_pitch")?,
                    Some(rao_tol),
                )
                .with_solver("seakeeping")
                .with_target_source("scorecard_targets.motion_rao_rel"),
            );
        }
        let fr = sk.req_arr("fridsma_a_waves")?;
        if let Some(first) = fr.first()
            && first.contains_key("R_over_Delta")
        {
            out.push(
                check_rel(
                    "fridsma.calm.r_over_delta",
                    "Fridsma A smooth-water R/Δ, V/√L = 4, free to trim",
                    first.req_f64("R_over_Delta")?,
                    first.req_f64("efd_R_over_Delta")?,
                    Some(res_tol),
                )
                .with_solver("seakeeping")
                .with_target_source("scorecard_targets.resistance_rel"),
            );
            out.push(
                check_abs(
                    "fridsma.calm.trim",
                    "Fridsma A smooth-water trim",
                    first.req_f64("mean_pitch_deg")?,
                    first.req_f64("efd_trim_deg")?,
                    None,
                )
                .with_units("deg")
                .with_solver("seakeeping"),
            );
        }
        for row in fr.iter().skip(1) {
            let lam = row.req_f64("lam_over_L")?;
            let tag = format!("l{lam:.0}");
            let ls = fmt_g(lam, 6);
            out.push(
                check_rel(
                    format!("fridsma.{tag}.heave"),
                    format!("Fridsma A heave RAO, λ/L = {ls}"),
                    row.req_f64("rao_heave")?,
                    row.req_f64("efd_heave_rao")?,
                    Some(rao_tol),
                )
                .with_solver("seakeeping")
                .with_target_source("scorecard_targets.motion_rao_rel"),
            );
            out.push(
                check_rel(
                    format!("fridsma.{tag}.pitch"),
                    format!("Fridsma A pitch RAO, λ/L = {ls}"),
                    row.req_f64("rao_pitch")?,
                    row.req_f64("efd_pitch_rao")?,
                    Some(rao_tol),
                )
                .with_solver("seakeeping")
                .with_target_source("scorecard_targets.motion_rao_rel"),
            );
            out.push(
                check_rel(
                    format!("fridsma.{tag}.rw"),
                    format!("Fridsma A resistance in waves R_w/Δ, λ/L = {ls}"),
                    row.req_f64("Rw_over_Delta")?,
                    row.req_f64("efd_Rw_over_Delta")?,
                    Some(res_tol),
                )
                .with_solver("seakeeping")
                .with_target_source("scorecard_targets.resistance_rel"),
            );
        }
    }
    Ok(out)
}

fn lit_pass2(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let lift_tol = ctx.target("lift_rel")?;
    let res_tol = ctx.target("resistance_rel")?;
    let span_min = ctx.target("spanwise_cl_corr_min")?;
    let force_tol = ctx.target("force_rel")?;
    let period_tol = ctx.target("period_rel")?;
    let rao_tol = ctx.target("motion_rao_rel")?;
    let suites = raw.req("suites")?;

    if let Some(vlm) = suites.get("vlm").filter(|v| !v.is_null()) {
        let wing = vlm.req("mcalister_naca0015_ar6p6")?;
        for row in wing.req_arr("polar")? {
            let a = row.req_f64("alpha_deg")?;
            let a_s = fmt_g(a, 6);
            out.push(
                check_rel(
                    format!("mcalister.cl.a{a_s}"),
                    format!("NASA TP-3151 NACA 0015 wing (AR 6.6) C_L at α = {a_s}°"),
                    row.req_f64("CL_vlm")?,
                    row.req_f64("CL_efd")?,
                    Some(lift_tol),
                )
                .with_solver("hullwave")
                .with_meas(MEAS_L2_COMPONENT)
                .with_target_source("scorecard_targets.lift_rel"),
            );
        }
        for (key, sp) in wing.req_obj("spanwise")? {
            out.push(
                check_bound(
                    format!("mcalister.span_r.{key}"),
                    format!(
                        "NASA TP-3151 spanwise c_l correlation r, inboard 10 stations, {}°",
                        key.replace("alpha", "α = ")
                    ),
                    Some(sp.req_f64("r_inboard10")?),
                    ">=",
                    span_min,
                )
                .with_solver("hullwave")
                .with_meas(MEAS_L2_COMPONENT)
                .with_target_source("scorecard_targets.spanwise_cl_corr_min"),
            );
        }
        let rud = vlm.req("molland_naca0020_ar3")?;
        for row in rud.req_arr("polar")? {
            let d = row.req_f64("delta_deg")?;
            let d_s = fmt_g(d, 6);
            out.push(
                check_rel(
                    format!("molland.cl.d{d_s}"),
                    format!("Molland and Turnock NACA 0020 rudder C_L at δ = {d_s}°"),
                    row.req_f64("CL_vlm")?,
                    row.req_f64("CL_efd")?,
                    Some(lift_tol),
                )
                .with_solver("hullwave")
                .with_meas(MEAS_L2_COMPONENT)
                .with_target_source("scorecard_targets.lift_rel"),
            );
            out.push(
                check_rel(
                    format!("molland.cd.d{d_s}"),
                    format!("Molland and Turnock NACA 0020 rudder C_D at δ = {d_s}°"),
                    row.req_f64("CD_est")?,
                    row.req_f64("CD_efd")?,
                    Some(res_tol),
                )
                .with_solver("hullwave")
                .with_meas(MEAS_L2_COMPONENT)
                .with_target_source("scorecard_targets.resistance_rel"),
            );
        }
        let lad = vlm.req("ladson_naca0012_slope")?;
        out.push(
            check_rel(
                "ladson.cl_slope",
                "Ladson NACA 0012 lift slope per degree (AR 40 lattice)",
                lad.req_f64("vlm_ar40_per_deg")?,
                lad.req_f64("ladson_per_deg")?,
                Some(lift_tol),
            )
            .with_solver("hullwave")
            .with_val_tier(VAL_TIER_UNIT)
            .with_meas(MEAS_L2_COMPONENT)
            .with_target_source("scorecard_targets.lift_rel"),
        );
    }

    let mut seen_hulls: HashSet<String> = HashSet::new();
    if let Some(entries) = suites
        .get("swath")
        .and_then(|v| v.get("interfoam"))
        .and_then(|v| v.as_object())
    {
        for (key, row) in entries {
            let parts: Vec<&str> = key.split('_').collect();
            if parts.len() != 3 {
                return Err(format!("unexpected swath key `{key}`"));
            }
            let (hull, cond, f) = (parts[0], parts[1], parts[2]);
            let h_prefix = hull.get(..5).unwrap_or(hull);
            let h_suffix = hull.get(5..).unwrap_or("");
            let f_num = f.get(2..).unwrap_or(f);
            let name = format!("Glasgow {h_prefix} {h_suffix} ({cond}) Fn = {f_num}");
            let s = slug(key);
            emit_rest_buoy_once(
                &mut out,
                &mut seen_hulls,
                hull,
                format!("swath.{}.rest_buoyancy", slug(hull)),
                &format!("Glasgow {h_prefix} {h_suffix}"),
                row.req_f64("rest_buoy_err")?,
                ctx,
            )?;
            per_closure(
                &mut out,
                &format!("swath.{s}.rt"),
                &format!("{name} total resistance"),
                row,
                "RT_{tag}_N",
                row.req_f64("RT_efd_N")?,
                res_tol,
                &ClosureOpts {
                    solver: "interfoam",
                    units: "N",
                    target_source: "scorecard_targets.resistance_rel",
                    ..Default::default()
                },
            )?;
        }
    }

    if let Some(dr) = suites.get("drift_roll").filter(|v| !v.is_null()) {
        let e1_drift = ctx.e1_val("dtmb5415_roll_decay_pmm.json", "static_drift_force", "rel", None);
        for row in dr.req_arr("dtmb5415_static_drift")? {
            let f = row.req_f64("Fn")?;
            emit_drift_3dof(
                &mut out,
                &format!("simman.{}", fn_tag(f)),
                &format!("SIMMAN 2008 DTMB 5415 static drift β = 10°, Fn = {}:", fmt_g(f, 6)),
                row,
                row,
                ("FX_body_N", "FX_efd_N"),
                ("FY_body_N", "FY_efd_N"),
                ("MZ_body_Nm", "MZ_efd_Nm"),
                "",
                force_tol,
                "seakeeping",
                SPLIT_CALIBRATION,
                "",
                e1_drift,
                "scorecard_targets.force_rel",
            )?;
        }
        let roll = dr.req("dtmb5415_roll_decay")?;
        let t_ref = roll.req_f64("T_phi_efd_wet_scaled_s")?;
        out.push(
            check_rel(
                "dtmb5415.roll.period",
                "DTMB 5415 free roll period, Fn = 0.138",
                roll.req_f64("T_phi_pred_s")?,
                t_ref,
                Some(period_tol),
            )
            .with_units("s")
            .with_solver("seakeeping")
            .with_val_split(SPLIT_CALIBRATION)
            .with_e1(ctx.e1_val("dtmb5415_roll_decay_pmm.json", "roll_period_s", "rel", Some(t_ref)))
            .with_target_source("scorecard_targets.period_rel"),
        );
        out.push(
            check_info(
                "dtmb5415.roll.zeta",
                "DTMB 5415 roll damping ratio, bare hull vs tank with bilge keels",
                roll.req_f64("zeta_pred")?,
                Some(roll.req_f64("zeta_efd_with_bk")?),
            )
            .with_solver("seakeeping")
            .with_val_split(SPLIT_CALIBRATION)
            .with_e1(ctx.e1_val("dtmb5415_roll_decay_pmm.json", "roll_damping_zeta", "rel", None)),
        );
        let onrt = dr.req("onrt_5613")?;
        let head = onrt.req("head_000")?;
        out.push(
            check_rel(
                "onrt.heave",
                "ONRT 5613 heave RAO, head waves λ/L = 1, Fn = 0.20",
                head.req_f64("rao_heave")?,
                onrt.req_f64("efd_heave_rao_rms")?,
                Some(rao_tol),
            )
            .with_solver("seakeeping")
            .with_val_tier(VAL_TIER_SUBSYSTEM)
            .with_e1(ctx.e1_val("t2015_onrt_5613.json", "heave_rao", "rel", None))
            .with_target_source("scorecard_targets.motion_rao_rel"),
        );
        out.push(
            check_rel(
                "onrt.pitch",
                "ONRT 5613 pitch RAO, head waves λ/L = 1, Fn = 0.20",
                head.req_f64("rao_pitch")?,
                onrt.req_f64("efd_pitch_rao_rms")?,
                Some(rao_tol),
            )
            .with_solver("seakeeping")
            .with_val_tier(VAL_TIER_SUBSYSTEM)
            .with_e1(ctx.e1_val("t2015_onrt_5613.json", "pitch_rao", "rel", None))
            .with_target_source("scorecard_targets.motion_rao_rel"),
        );
    }

    if let Some(pl) = suites.get("planing").filter(|v| !v.is_null()) {
        for row in pl.req_arr("dtmb_series62_4667")? {
            let fnv = row.req_f64("Fn_nabla")?;
            let tag = format!("fnv{}", p_f2(fnv));
            let head = format!(
                "DTMB Series 62 4667-1, Fn∇ = {fnv:.2} (depth Froude {:.2}):",
                row.req_f64("Fnh_sim")?
            );
            out.push(
                check_rel(
                    format!("series62.{tag}.r_over_w"),
                    format!("{head} R/Δ vs deep-water Clement and Blount"),
                    row.req_f64("R_over_W")?,
                    row.req_f64("CB1963_R_over_W")?,
                    Some(res_tol),
                )
                .with_solver("seakeeping")
                .with_target_source("scorecard_targets.resistance_rel"),
            );
            out.push(
                check_abs(
                    format!("series62.{tag}.trim"),
                    format!("{head} trim"),
                    row.req_f64("trim_deg")?,
                    row.req_f64("tank_trim_deg")?,
                    None,
                )
                .with_units("deg")
                .with_solver("seakeeping"),
            );
        }
        let n15 = pl.req("usna_n15_fr4")?;
        out.push(
            check_info(
                "usna_n15.fx",
                "USNA N15 double-stepped hull drag at Fn∇ = 4 (no reference yet)",
                n15.req_f64("mean_fx_N")?,
                None,
            )
            .with_units("N")
            .with_ref(REF_ANALYTIC)
            .with_solver("seakeeping"),
        );
    }
    Ok(out)
}

fn stretched_grid(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let res_tol = ctx.target("resistance_rel")?;
    let rb_tol = ctx.target("rest_buoyancy_rel")?;

    if let Some(sub) = raw.get("suboff").filter(|v| !v.is_null()) {
        let vol = ctx.load("validation/literature/darpa_suboff.json")?["bare_hull_particulars"]
            ["volume_m3"]
            .as_f64()
            .ok_or("missing darpa_suboff volume_m3")?;
        out.push(
            check_rel(
                "suboff.rest_buoyancy",
                "DARPA SUBOFF AFF-1 rest buoyancy, stretched grid",
                sub.req_f64("rest_buoy_N")?,
                1000.0 * 9.81 * vol,
                Some(rb_tol),
            )
            .with_units("N")
            .with_ref(REF_ANALYTIC)
            .with_solver("interfoam")
            .with_target_source("scorecard_targets.rest_buoyancy_rel"),
        );
        for row in sub.req_arr("speeds")? {
            let kn = row.req_f64("speed_kn")?;
            per_closure(
                &mut out,
                &format!("suboff.drag.{}kn", p_f2(kn)),
                &format!("DARPA SUBOFF AFF-1 drag at {kn:.2} kn (single phase, stretched grid)"),
                row,
                "R_{tag}_N",
                row.req_f64("R_efd_N")?,
                res_tol,
                &ClosureOpts {
                    solver: "interfoam",
                    units: "N",
                    val_split: SPLIT_CALIBRATION,
                    target_source: "scorecard_targets.resistance_rel",
                    ..Default::default()
                },
            )?;
        }
    }
    if let Some(s62) = raw.get("series62").filter(|v| !v.is_null()) {
        for row in s62.req_arr("speeds")? {
            let fnv = row.req_f64("Fn_nabla")?;
            let tag = format!("fnv{}", p_f2(fnv));
            let head = format!(
                "DTMB Series 62 4667-1, Fn∇ = {fnv:.2}, stretched grid (depth Froude {:.2}):",
                row.req_f64("Fnh")?
            );
            out.push(
                check_rel(
                    format!("series62.{tag}.r_over_w"),
                    format!("{head} R/Δ vs deep-water Clement and Blount"),
                    row.req_f64("R_over_W")?,
                    row.req_f64("CB1963_R_over_W")?,
                    Some(res_tol),
                )
                .with_solver("seakeeping")
                .with_target_source("scorecard_targets.resistance_rel"),
            );
            out.push(
                check_info(
                    format!("series62.{tag}.trim"),
                    format!("{head} trim (no deep-water reference on file)"),
                    row.req_f64("trim_deg")?,
                    None,
                )
                .with_units("deg")
                .with_ref(REF_ANALYTIC)
                .with_solver("seakeeping"),
            );
        }
    }
    Ok(out)
}

fn local_fields(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let Some(suites) = raw.get("suites").filter(|v| !v.is_null()) else {
        return Ok(out);
    };
    if let Some(sub) = suites.get("suboff").filter(|v| !v.is_null()) {
        emit_surface_cp(
            &mut out,
            "suboff",
            "DARPA SUBOFF AFF-1 axial surface C_p(x/L) {metric} vs Table 13 taps hu1–hu5 (k-ω SST)",
            sub.req_f64("cp_rmse")?,
            sub.req_f64("cp_r")?,
            ctx,
            "",
            SPLIT_CALIBRATION,
        )?;
        let cf_efd = sub.req_f64("cf_mean_efd")?;
        out.push(
            check_rel(
                "suboff.cf.mean",
                "DARPA SUBOFF AFF-1 mean local skin friction C_f(x/L) across taps hp5–hp17 (Spalding wall-law)",
                sub.req_f64("cf_mean_pred")?,
                cf_efd,
                Some(ctx.target("wall_shear_cf_rel")?),
            )
            .with_solver("interfoam")
            .with_val_split(SPLIT_CALIBRATION)
            .with_meas(MEAS_L4_WALL_SHEAR)
            .with_target_source("scorecard_targets.wall_shear_cf_rel"),
        );
        out.push(
            check_bound(
                "suboff.cf.rmse",
                "DARPA SUBOFF AFF-1 local skin friction C_f(x/L) normalized RMSE / mean EFD across taps hp5–hp17",
                Some(sub.req_f64("cf_rmse")? / cf_efd),
                "<=",
                ctx.target("wall_shear_cf_rmse_rel")?,
            )
            .with_solver("interfoam")
            .with_val_split(SPLIT_CALIBRATION)
            .with_meas(MEAS_L4_WALL_SHEAR)
            .with_target_source("scorecard_targets.wall_shear_cf_rmse_rel"),
        );
        let dd = sub.req("drag_decomp")?;
        emit_drag_decomp(
            &mut out,
            "suboff.drag.ct_p".to_string(),
            "DARPA SUBOFF AFF-1 pressure/form drag C_T,p ×10³ (total C_T = C_T,p + C_T,v)".to_string(),
            dd.req_f64("CT_pressure_e3")?,
            "suboff.drag.ct_v".to_string(),
            "DARPA SUBOFF AFF-1 viscous friction drag C_T,v ×10³ vs ITTC-57 C_F ×10³".to_string(),
            dd.req_f64("CT_viscous_e3")?,
            Some(dd.req_f64("CF_ittc57_e3")?),
            "",
            "",
            SPLIT_CALIBRATION,
        );
    }
    if let Some(naca) = suites.get("naca0012").filter(|v| !v.is_null())
        && let Some(cases) = naca.get("cases").and_then(|v| v.as_object())
    {
        let mut sorted: Vec<(&String, &JVal)> = cases.iter().map(|(k, v)| (k, v)).collect();
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        for (tag, row) in sorted {
            let a_s = fmt_g(row.req_f64("alpha_deg")?, 6);
            emit_surface_cp(
                &mut out,
                &format!("naca0012.{tag}"),
                &format!("2D NACA 0012 surface C_p(x/c) {{metric}} vs NASA TMR Ladson (45 taps), α = {a_s}° (k-ω SST)"),
                row.req_f64("cp_rmse_all")?,
                row.req_f64("cp_r_all")?,
                ctx,
                VAL_TIER_UNIT,
                SPLIT_CALIBRATION,
            )?;
            let dd = row.req("drag_decomp")?;
            emit_drag_decomp(
                &mut out,
                format!("naca0012.{tag}.cd_p"),
                format!("2D NACA 0012 pressure drag C_D,p at α = {a_s}° ({:.0}% of total C_D)", dd.req_f64("pressure_share_pct")?),
                dd.req_f64("CD_pressure")?,
                format!("naca0012.{tag}.cd_v"),
                format!("2D NACA 0012 viscous friction drag C_D,v at α = {a_s}° ({:.0}% of total C_D)", dd.req_f64("viscous_share_pct")?),
                dd.req_f64("CD_viscous")?,
                None,
                "",
                VAL_TIER_UNIT,
                SPLIT_CALIBRATION,
            );
        }
    }
    if let Some(kcs) = suites.get("kcs").filter(|v| !v.is_null()) {
        let wo = kcs.req("wake_outer_hull")?;
        let n_pts = wo.req("n_points")?.to_display_str();
        let upper_n = wo.req("upper_wake_n")?.to_display_str();
        out.push(
            check_bound(
                "kcs.wake.outer_rmse",
                format!("Tokyo 2015 KCS outer stern wake u/U_0 RMSE at x/L_pp = 0.9911 (n = {n_pts}, r > 1.15 R_p)"),
                Some(wo.req_f64("u_over_U_rmse")?),
                "<=",
                ctx.target("wake_vel_rmse_max")?,
            )
            .with_solver("interfoam")
            .with_val_split(SPLIT_BLIND)
            .with_meas(MEAS_L5_FLOW_FIELD)
            .with_target_source("scorecard_targets.wake_vel_rmse_max"),
        );
        out.push(
            check_bound(
                "kcs.wake.outer_r",
                format!("Tokyo 2015 KCS outer stern wake u/U_0 spatial correlation r at x/L_pp = 0.9911 (n = {n_pts})"),
                Some(wo.req_f64("u_over_U_r")?),
                ">=",
                ctx.target("wake_vel_corr_min")?,
            )
            .with_solver("interfoam")
            .with_val_split(SPLIT_BLIND)
            .with_meas(MEAS_L5_FLOW_FIELD)
            .with_target_source("scorecard_targets.wake_vel_corr_min"),
        );
        out.push(
            check_rel(
                "kcs.wake.upper_mean",
                format!("Tokyo 2015 KCS upper hull stern wake mean u/U_0 (z/L_pp > -0.012, n = {upper_n})"),
                wo.req_f64("upper_wake_mean_pred")?,
                wo.req_f64("upper_wake_mean_efd")?,
                Some(ctx.target("force_rel")?),
            )
            .with_solver("interfoam")
            .with_val_split(SPLIT_BLIND)
            .with_meas(MEAS_L5_FLOW_FIELD)
            .with_target_source("scorecard_targets.force_rel"),
        );
        let wd = kcs.req("wake_nominal_disk")?;
        out.push(
            check_info(
                "kcs.wake.disk_1_minus_wn",
                "Tokyo 2015 KCS bare-hull nominal wake (1 - w_n) inside propeller disk at x/L_pp = 0.9825",
                wd.req_f64("one_minus_wn_pred")?,
                Some(wd.req_f64("one_minus_wn_ref")?),
            )
            .with_solver("interfoam")
            .with_val_split(SPLIT_BLIND)
            .with_meas(MEAS_L5_FLOW_FIELD),
        );
        let dd = kcs.req("drag_decomp")?;
        emit_drag_decomp(
            &mut out,
            "kcs.drag.ct_p".to_string(),
            format!("Tokyo 2015 KCS pressure/wave drag C_T,p ×10³ ({:.0}% of total C_T)", dd.req_f64("pressure_share_pct")?),
            dd.req_f64("CT_pressure_e3")?,
            "kcs.drag.ct_v".to_string(),
            format!("Tokyo 2015 KCS viscous friction drag C_T,v ×10³ vs ITTC-57 C_F ×10³ ({:.0}% of total C_T)", dd.req_f64("viscous_share_pct")?),
            dd.req_f64("CT_viscous_e3")?,
            Some(dd.req_f64("CF_ittc57_e3")?),
            "",
            "",
            SPLIT_BLIND,
        );
    }
    Ok(out)
}

fn irregular_head(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let tol = gate_f64(ctx, "S1_seakeeping", "irregular_hs_rel")?;
    let hs_ratio = raw
        .req("wave_only")?
        .req("probes")?
        .req("mid")?
        .req_f64("hs_ratio")?;
    Ok(vec![
        check_rel(
            "head_sea_tank.midship_hs",
            "Head-sea tank: midship H_s / target H_s",
            hs_ratio,
            1.0,
            Some(tol),
        )
        .with_ref(REF_ANALYTIC)
        .with_solver("seakeeping")
        .with_target_source("future_phase_gates.S1_seakeeping.irregular_hs_rel"),
    ])
}

fn irregular_basin(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let tol = gate_f64(ctx, "S1_seakeeping", "irregular_hs_rel")?;
    let mut out = Vec::new();
    for (name, sea) in raw.req_obj("wave_only")? {
        let hs_ratio = sea.req("probes")?.req("mid")?.req_f64("hs_ratio")?;
        out.push(
            check_rel(
                format!("{}.midship_hs", slug(name)),
                format!("{name}: midship H_s / target H_s"),
                hs_ratio,
                1.0,
                Some(tol),
            )
            .with_ref(REF_ANALYTIC)
            .with_solver("seakeeping")
            .with_target_source("future_phase_gates.S1_seakeeping.irregular_hs_rel"),
        );
    }
    Ok(out)
}

fn vof_swirl_with_e4(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let runs = raw.get("runs");
    let scheme = if runs
        .and_then(|r| r.get("128"))
        .and_then(|r| r.get("plic_myc_wy"))
        .is_some()
    {
        "plic_myc_wy"
    } else {
        "cicsam_3d_sub3"
    };
    let mut e4_shape = None;
    if let Some(runs) = runs
        && let (Some(r64), Some(r96), Some(r128)) = (
            runs.get("64").and_then(|r| r.get(scheme)),
            runs.get("96").and_then(|r| r.get(scheme)),
            runs.get("128").and_then(|r| r.get(scheme)),
        )
    {
        let hs = [1.0 / 64.0, 1.0 / 96.0, 1.0 / 128.0];
        let errs = [
            r64.req_f64("rel_l1_pct")? / 100.0,
            r96.req_f64("rel_l1_pct")? / 100.0,
            r128.req_f64("rel_l1_pct")? / 100.0,
        ];
        e4_shape = Some(analyze_3grid(hs, errs, 2.0, Some(1.0), false, 0.25)?.e4_bias_abs);
    }
    let mut out = Vec::new();
    for row in targets::vof(&ctx.root, &ctx.gates)? {
        let e4 = if row.label.contains("shape error") {
            e4_shape
        } else {
            None
        };
        let vv = if row.label.contains("convergence order") {
            VV_SOLUTION
        } else {
            VV_CODE
        };
        out.push(
            check_bound(
                format!("vof.{}", slug(&row.label)),
                row.label,
                Some(row.got),
                row.op,
                row.target,
            )
            .with_ref(REF_ANALYTIC)
            .with_vv(vv)
            .with_target_source("future_phase_gates")
            .with_e4_gci(e4),
        );
    }
    Ok(out)
}

fn les_tgv_with_e4(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let runs = raw.get("runs");
    let dns_doc = ctx.load("lam_les/tgv_dns_re1600_ref.json")?;
    let dns_peak_eps = dns_doc["series"]
        .as_array()
        .ok_or("missing tgv_dns_re1600_ref series")?
        .iter()
        .filter_map(|p| p["eps_dns"].as_f64())
        .fold(f64::NEG_INFINITY, f64::max);
    let mut e4_by_label: BTreeMap<String, f64> = BTreeMap::new();
    if let Some(runs) = runs {
        for name in ["vreman_les", "wale_les"] {
            if let (Some(r64), Some(r128)) = (
                runs.get(&format!("64_{name}")),
                runs.get(&format!("128_{name}")),
            ) {
                let e0_64 = r64.req_arr("series")?[0].req_f64("ek")?;
                let e0_128 = r128.req_arr("series")?[0].req_f64("ek")?;
                let g1 = richardson_2grid(
                    1.0 / 128.0,
                    1.0 / 64.0,
                    r128.req_f64("rmse_ek_vs_dns")? / e0_128,
                    r64.req_f64("rmse_ek_vs_dns")? / e0_64,
                    2.0,
                    3.0,
                    None,
                )?;
                e4_by_label.insert(format!("{name}: energy RMSE / E0"), g1.gci_abs);
                let g2 = richardson_2grid(
                    1.0 / 128.0,
                    1.0 / 64.0,
                    r128.req_f64("peak_dissipation_rate")?,
                    r64.req_f64("peak_dissipation_rate")?,
                    2.0,
                    3.0,
                    Some(dns_peak_eps),
                )?;
                if let Some(gr) = g2.gci_rel {
                    e4_by_label.insert(format!("{name}: peak dissipation error"), gr);
                }
            }
        }
    }
    let mut out = Vec::new();
    for row in targets::les(&ctx.root, &ctx.root, &ctx.gates)? {
        let e4 = e4_by_label.get(&row.label).copied();
        out.push(
            check_bound(
                format!("les.{}", slug(&row.label)),
                row.label,
                Some(row.got),
                row.op,
                row.target,
            )
            .with_ref(REF_ANALYTIC)
            .with_vv(VV_CODE)
            .with_target_source("future_phase_gates")
            .with_e4_gci(e4),
        );
    }
    Ok(out)
}

fn solution_verification(raw: &JVal, _ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let Some(solvers) = raw.get("solvers").filter(|v| !v.is_null()) else {
        return Ok(out);
    };
    let sv_rel = |solver: &'static str, cid: &str, label: &str, meas: f64, ref_v: f64, target: f64, e4: Option<f64>| {
        check_rel(cid, label, meas, ref_v, Some(target))
            .with_ref(REF_ANALYTIC)
            .with_vv(VV_SOLUTION)
            .with_solver(solver)
            .with_e4_gci(e4)
    };
    let sv_bound = |solver: &'static str, cid: &str, label: &str, val: Option<f64>, op: &'static str, target: f64, e4: Option<f64>| {
        check_bound(cid, label, val, op, target)
            .with_ref(REF_ANALYTIC)
            .with_vv(VV_SOLUTION)
            .with_solver(solver)
            .with_e4_gci(e4)
    };

    if let Some(hw) = solvers.get("hullwave").filter(|v| !v.is_null()) {
        let grids = hw.req_arr("grids")?;
        let fine = grids.last().ok_or("empty hullwave grids")?;
        let iz_c = hw.req("iz_convergence")?;
        let l2_c = hw.req("l2_convergence")?;
        out.push(sv_rel("hullwave", "hullwave.iz.fine", "lam_hullwave sphere dipole integral I_z (h = 0.015 m)", fine.req_f64("iz_surface_integral")?, hw.req_f64("iz_exact")?, 0.02, iz_c.opt_f64("e4_bias_rel")));
        out.push(sv_bound("hullwave", "hullwave.iz.order", "lam_hullwave sphere dipole I_z 3-grid observed order p~", iz_c.opt_f64("p_observed"), ">=", 1.5, None));
        out.push(sv_bound("hullwave", "hullwave.l2.fine", "lam_hullwave cut-cell Laplace L2 error (h = 0.015 m)", Some(fine.req_f64("l2_rel_err")?), "<=", 0.01, l2_c.opt_f64("e4_bias_abs")));
        out.push(sv_bound("hullwave", "hullwave.l2.order", "lam_hullwave cut-cell Laplace L2 3-grid observed order p~", l2_c.opt_f64("p_observed"), ">=", 1.5, None));
        out.push(sv_bound("hullwave", "hullwave.iter_sens", "lam_hullwave PCG iterative sensitivity (rtol 1e-6 vs 1e-8)", hw.req("iterative_sensitivity")?.opt_f64("diff_rel"), "<=", 1e-4, None));
    }

    if let Some(les) = solvers.get("les").filter(|v| !v.is_null()) {
        let grids = les.req_arr("grids")?;
        let fine = grids.last().ok_or("empty les grids")?;
        let ek_c = les.req("ek_convergence")?;
        let enst_c = les.req("enst_convergence")?;
        out.push(sv_rel("les", "les.tgv.ek.fine", "lam_les Taylor-Green Re=1600 Ek (64^3, t*=2.01) vs spectral DNS", fine.req_f64("ek")?, les.req_f64("ek_dns")?, 0.02, ek_c.opt_f64("e4_bias_rel")));
        out.push(sv_bound("les", "les.tgv.ek.order", "lam_les Taylor-Green Ek 3-grid observed order p~ (16-32-64^3)", ek_c.opt_f64("p_observed"), ">=", 1.5, None));
        out.push(sv_rel("les", "les.tgv.enst.fine", "lam_les Taylor-Green resolved enstrophy (64^3, t*=2.01) vs DNS", fine.req_f64("enst")?, les.req_f64("enst_dns")?, 0.05, enst_c.opt_f64("e4_bias_rel")));
        out.push(sv_bound("les", "les.tgv.enst.order", "lam_les Taylor-Green enstrophy 3-grid observed order p~ (16-32-64^3)", enst_c.opt_f64("p_observed"), ">=", 1.0, None));
    }

    for (key, mg_label) in [
        ("interfoam", "if4_sdf_prgh_mg vs MG-PCG tol=5e-7"),
        ("seakeeping", "sk4_prgh_mg vs MG-PCG tol=5e-7"),
    ] {
        let Some(blk) = solvers.get(key).filter(|v| !v.is_null()) else {
            continue;
        };
        let grids = blk.req_arr("grids")?;
        let fine = grids.last().ok_or("empty wave grids")?;
        let et_c = blk.req("etot_convergence")?;
        let ke_c = blk.req("ke_convergence")?;
        out.push(sv_rel(key, &format!("{key}.wave.etot.retention"), &format!("lam_{key} standing wave energy retention E_tot/E_0 (dx=0.025 m)"), fine.req_f64("energy_retention")?, 1.0, 0.05, et_c.opt_f64("e4_bias_rel")));
        out.push(sv_bound(key, &format!("{key}.wave.etot.e4"), &format!("lam_{key} standing wave E_tot 3-grid GCI bound E4 (rel)"), et_c.opt_f64("e4_bias_rel"), "<=", 0.15, None));
        out.push(sv_bound(key, &format!("{key}.wave.ke.e4"), &format!("lam_{key} standing wave KE 3-grid GCI bound E4 (rel)"), ke_c.opt_f64("e4_bias_rel"), "<=", 0.15, None));
        out.push(sv_bound(key, &format!("{key}.wave.iter_sens"), &format!("lam_{key} iterative sensitivity ({mg_label})"), blk.req("iterative_sensitivity_etot")?.opt_f64("diff_rel"), "<=", 0.02, None));
        out.push(sv_bound(key, &format!("{key}.wave.temp_sens"), &format!("lam_{key} temporal sensitivity (dt vs dt/2, E_tot)"), blk.req("temporal_sensitivity_etot")?.opt_f64("diff_rel"), "<=", 0.02, None));
        out.push(sv_bound(key, &format!("{key}.wave.vol_drift"), &format!("lam_{key} max VOF volume drift across grids & sensitivity runs"), blk.opt_f64("max_vol_drift_rel"), "<=", 1e-4, None));
    }
    Ok(out)
}

fn mms_consistency(raw: &JVal, _ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let Some(suites) = raw.get("suites").filter(|v| !v.is_null()) else {
        return Ok(out);
    };
    let src = "validate_mms_and_consistency.py";
    let mms = |cid: String, label: String, val: Option<f64>, op: &'static str, target: f64, solver: &'static str| {
        check_bound(cid, label, val, op, target)
            .with_ref(REF_ANALYTIC)
            .with_solver(solver)
            .with_target_source(src)
    };

    if let Some(proj) = suites.get("interfoam_proj").filter(|v| !v.is_null()) {
        for (mode, label) in [
            ("uniform_periodic", "interfoam uniform periodic projection MMS"),
            ("stretched_periodic", "interfoam stretched periodic projection MMS"),
            ("closed_wall_neumann", "interfoam closed-wall Neumann BC projection MMS"),
        ] {
            if let Some(row) = proj.get(mode).filter(|v| !v.is_null()) {
                out.push(mms(format!("if_proj.{mode}.p_order"), format!("{label}: pressure observed order p~"), Some(row.req_f64("p_order_23")?), ">=", 1.80, "interfoam"));
                out.push(mms(format!("if_proj.{mode}.u_order"), format!("{label}: velocity observed order p~"), Some(row.req_f64("u_order_23")?), ">=", 1.80, "interfoam"));
            }
        }
    }
    if let Some(mom) = suites.get("interfoam_mom").filter(|v| !v.is_null()) {
        for mode in ["uniform", "stretched"] {
            if let Some(row) = mom.get(mode).filter(|v| !v.is_null()) {
                for (suffix, key, desc, lim) in [
                    ("les_order", "mom_order_23", "momentum LES MMS observed order p~", 1.40),
                    ("visc_order", "visc_order_23", "isolated rank-1 molecular viscous diffusion MMS order p~", 1.85),
                    ("sst_diff_order", "sst_diff_order_23", "k-omega SST diffusion/F1 MMS order p~", 1.75),
                    ("sst_prod_order", "sst_prod_order_23", "k-omega SST production/LF/F2 MMS order p~", 1.75),
                    ("sst_adv_order", "sst_adv_order_23", "k-omega SST upwind advection MMS order p~", 0.85),
                ] {
                    out.push(mms(format!("if_mom.{mode}.{suffix}"), format!("interfoam {mode} {desc}"), Some(row.req_f64(key)?), ">=", lim, "interfoam"));
                }
            }
        }
        if let Some(tgv) = mom.get("tgv_temporal").filter(|v| !v.is_null()) {
            out.push(mms("if_mom.tgv.q_order".to_string(), "interfoam 2D Taylor-Green vortex 3-grid self-convergence temporal order q~".to_string(), Some(tgv.req_f64("q_order_self")?), ">=", 0.80, "interfoam"));
            out.push(mms("if_mom.tgv.analytic_l2".to_string(), "interfoam 2D Taylor-Green vortex bounded L2 accuracy vs exact".to_string(), Some(tgv.req_f64("analytic_l2_rel")?), "<=", 0.02, "interfoam"));
        }
    }
    if let Some(hwl) = suites.get("hullwave_laplace").filter(|v| !v.is_null()) {
        for (mode, label) in [
            ("uniform_wavy_sigma", "hullwave 3D wavy uniform sigma-grid Laplace MMS"),
            ("stretched_wavy_sigma", "hullwave 3D wavy stretched sigma-grid Laplace MMS"),
        ] {
            if let Some(row) = hwl.get(mode).filter(|v| !v.is_null()) {
                out.push(mms(format!("hw_lap.{mode}.l2_order"), format!("{label}: L2 observed order p~"), Some(row.req_f64("l2_order_23")?), ">=", 1.85, "hullwave"));
                out.push(mms(format!("hw_lap.{mode}.linf_order"), format!("{label}: L_inf observed order p~"), Some(row.req_f64("linf_order_23")?), ">=", 1.80, "hullwave"));
            }
        }
    }
    if let Some(hwf) = suites.get("hullwave_fs_wls").filter(|v| !v.is_null()) {
        if let Some(zak) = hwf.get("zakharov_fs_rhs").filter(|v| !v.is_null()) {
            for (cid, desc, key) in [
                ("hw_fs.deta_order", "hullwave Zakharov kinematic BC (dEta/dt) MMS order p~", "deta_order_23"),
                ("hw_fs.dphi_order", "hullwave Zakharov dynamic BC (dPhi_S/dt) MMS order p~", "dphi_order_23"),
                ("hw_fs.w_order", "hullwave 5-pt vertical velocity w MMS order p~", "w_order_23"),
            ] {
                out.push(mms(cid.to_string(), desc.to_string(), Some(zak.req_f64(key)?), ">=", 3.50, "hullwave"));
            }
        }
        if let Some(wls) = hwf.get("harmonic_wls").filter(|v| !v.is_null()) {
            out.push(mms("hw_wls.phi_order".to_string(), "hullwave degree-3 harmonic WLS surface phi MMS order p~".to_string(), Some(wls.req_f64("phi_order_23")?), ">=", 3.00, "hullwave"));
            out.push(mms("hw_wls.grad_order".to_string(), "hullwave degree-3 harmonic WLS grad phi MMS order p~".to_string(), Some(wls.req_f64("grad_order_23")?), ">=", 2.00, "hullwave"));
        }
    }
    if let Some(con) = suites.get("consistency").filter(|v| !v.is_null()) {
        if let Some(hws) = con.get("hullwave_symmetry_plane").filter(|v| !v.is_null()) {
            for (cid, desc, key, lim) in [
                ("cons.hw_sym.wavy_half_vs_full", "hullwave wavy sigma-grid half-vs-full y=0 symmetry", "wavy_half_vs_full_rel", 1e-11),
                ("cons.hw_sym.sphere_mirror", "hullwave immersed sphere full-domain y=0 mirror symmetry", "sphere_mirror_rel", 1e-11),
                ("cons.hw_sym.sphere_half_vs_full", "hullwave immersed sphere half-vs-full y=0 consistency", "sphere_half_vs_full_rel", 1e-3),
            ] {
                out.push(mms(cid.to_string(), desc.to_string(), Some(hws.req_f64(key)?), "<=", lim, "hullwave"));
            }
        }
        if let Some(hwd) = con.get("hullwave_domain_size").filter(|v| !v.is_null()) {
            let arr = hwd.req_arr("truncation_l2_rel")?;
            let last = arr.last().and_then(|v| v.as_f64()).ok_or("empty truncation_l2_rel")?;
            out.push(
                mms("cons.hw_dom.trunc_l2".to_string(), "hullwave far-field domain-size truncation L2 (W=1.1 vs 1.5 m)".to_string(), Some(last), "<=", 1e-2, "hullwave")
                    .with_vv(VV_SOLUTION),
            );
        }
        if let Some(ifs) = con.get("interfoam_reflection_symmetry").filter(|v| !v.is_null()) {
            for (cid, desc, key) in [
                ("cons.if_sym.ux_mirror", "interfoam immersed sphere y=0 mirror symmetry (u_x)", "ux_mirror_rel"),
                ("cons.if_sym.uy_antisym", "interfoam immersed sphere y=0 antisymmetry (u_y)", "uy_antisym_rel"),
                ("cons.if_sym.uz_mirror", "interfoam immersed sphere y=0 mirror symmetry (u_z)", "uz_mirror_rel"),
                ("cons.if_sym.p_mirror", "interfoam immersed sphere y=0 mirror symmetry (p_rgh)", "p_mirror_rel"),
            ] {
                out.push(mms(cid.to_string(), desc.to_string(), Some(ifs.req_f64(key)?), "<=", 1e-4, "interfoam"));
            }
        }
        if let Some(if3) = con.get("interfoam_gcibm_3offset").filter(|v| !v.is_null()) {
            for (cid, desc, key, lim, units) in [
                ("cons.if_shift.buoy_err", "interfoam uniform 3-offset GCIBM sphere buoyancy mean rel error", "buoy_mean_rel_err", 0.03, ""),
                ("cons.if_shift.buoy_spread", "interfoam uniform 3-offset GCIBM sphere buoyancy shift spread", "buoy_spread_rel", 0.03, ""),
                ("cons.if_shift.rest_fx_max", "interfoam uniform 3-offset GCIBM sphere max rest drag |Fx|", "rest_fx_max_N", 1e-2, "N"),
                ("cons.if_shift.str_buoy_err", "interfoam stretched 3-offset GCIBM sphere buoyancy mean rel error", "stretched_buoy_mean_rel_err", 0.03, ""),
                ("cons.if_shift.str_buoy_spread", "interfoam stretched 3-offset GCIBM sphere buoyancy shift spread", "stretched_buoy_spread_rel", 0.03, ""),
            ] {
                out.push(mms(cid.to_string(), desc.to_string(), Some(if3.req_f64(key)?), "<=", lim, "interfoam").with_units(units));
            }
            out.push(
                check_info(
                    "cons.if_shift.run_fx_spread",
                    "interfoam 3-offset GCIBM sphere running drag shift spread",
                    if3.req_f64("run_fx_spread_rel")?,
                    None,
                )
                .with_ref(REF_ANALYTIC)
                .with_solver("interfoam"),
            );
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn emit_uq_benchmark(
    out: &mut Vec<Check>,
    blk: &JVal,
    prefix: &str,
    grad_label: &str,
    gpu_label: &str,
    solver: &'static str,
    val_tier: &'static str,
    outputs_spec: &[(&str, &str, f64, &str, &str, &'static str)],
    uval_scored: bool,
    uval_fmt: &str,
) -> Result<(), String> {
    out.push(
        check_bound(
            format!("{prefix}.grad_fd"),
            grad_label,
            Some(blk.req_f64("grad_vs_fd_max_rel_err")?),
            "<=",
            1e-4,
        )
        .with_ref(REF_ANALYTIC)
        .with_vv(VV_CODE)
        .with_solver(solver)
        .with_target_source("vv_uq_ensemble.py"),
    );
    if let Some(gpu_diff) = blk.opt_f64("gpu_vs_c99_max_diff") {
        out.push(
            check_bound(
                format!("{prefix}.gpu_parity"),
                gpu_label,
                Some(gpu_diff),
                "<=",
                1e-8,
            )
            .with_ref(REF_ANALYTIC)
            .with_vv(VV_CODE)
            .with_solver(solver)
            .with_target_source("vv_uq_ensemble.py"),
        );
    }
    if let Some(outs) = blk.get("outputs").filter(|v| !v.is_null()) {
        for &(qk, label, tol, tsrc, units, mlevel) in outputs_spec {
            let Some(v) = outs.get(qk).and_then(|qo| qo.get("validation")) else {
                continue;
            };
            out.push(
                check_rel(
                    format!("{prefix}.{qk}"),
                    label,
                    v.req_f64("ens_mean")?,
                    v.req_f64("efd")?,
                    Some(tol),
                )
                .with_units(units)
                .with_solver(solver)
                .with_val_tier(val_tier)
                .with_val_split(SPLIT_BLIND)
                .with_meas(mlevel)
                .with_e1(v.opt_f64("e1_rel"))
                .with_uq(v.opt_f64("uq_input_rel"))
                .with_target_source(tsrc),
            );
            let uval_label = uval_fmt.replace("{qk}", qk);
            let ratio = v.req_f64("abs_err_over_u_val")?;
            if uval_scored {
                out.push(
                    check_bound(
                        format!("{prefix}.{qk}.uval_ratio"),
                        uval_label,
                        Some(ratio),
                        "<=",
                        1.0,
                    )
                    .with_ref(REF_EFD)
                    .with_vv(VV_VALIDATION)
                    .with_solver(solver)
                    .with_val_tier(val_tier)
                    .with_val_split(SPLIT_BLIND)
                    .with_meas(mlevel)
                    .with_target_source("ASME V&V 20 |E| <= U_val"),
                );
            } else {
                out.push(
                    check_info(format!("{prefix}.{qk}.uval_ratio"), uval_label, ratio, None)
                        .with_ref(REF_EFD)
                        .with_vv(VV_VALIDATION)
                        .with_solver(solver)
                        .with_val_tier(val_tier)
                        .with_val_split(SPLIT_BLIND)
                        .with_meas(mlevel),
                );
            }
        }
    }
    Ok(())
}

fn uq_ensemble(raw: &JVal, ctx: &Ctx) -> Result<Vec<Check>, String> {
    let mut out = Vec::new();
    let Some(bms) = raw.get("benchmarks").filter(|v| !v.is_null()) else {
        return Ok(out);
    };
    let force_tol = ctx.target("force_rel")?;
    let rao_tol = gate_f64(ctx, "S1_seakeeping", "wigley_journee_rao_rel")?;
    let ar_tol = gate_f64(ctx, "S1_seakeeping", "wigley_journee_added_res_rel")?;

    if let Some(jbc) = bms.get("jbc_self_prop").filter(|v| !v.is_null()) {
        emit_uq_benchmark(
            &mut out,
            jbc,
            "jbc",
            "JBC Case 1.5a self-propulsion @grad VJP vs central-FD sensitivity parity",
            "JBC Case 1.5a LHS ensemble Metal GPU vs C99 parity",
            "prop",
            VAL_TIER_SUBSYSTEM,
            &[
                ("n_rps", "JBC Case 1.5a LHS ensemble mean shaft speed n_SP", force_tol, "scorecard_targets.force_rel", "rps", MEAS_L1_GLOBAL),
                ("kt", "JBC Case 1.5a LHS ensemble mean thrust coefficient K_T", force_tol, "scorecard_targets.force_rel", "", MEAS_L2_COMPONENT),
            ],
            true,
            "JBC Case 1.5a {qk} standardized discrepancy |E| / U_val (ASME V&V 20)",
        )?;
    }
    if let Some(jn) = bms.get("journee_strip").filter(|v| !v.is_null()) {
        emit_uq_benchmark(
            &mut out,
            jn,
            "journee",
            "Journée Wigley IV strip-theory chained @grad VJP vs central-FD parity",
            "Journée Wigley IV LHS ensemble Metal GPU vs C99 parity",
            "strip",
            VAL_TIER_BENCHMARK,
            &[
                ("heave_rao", "Journée Wigley IV (λ/L = 1.25) LHS ensemble mean heave RAO", rao_tol, "future_phase_gates.S1_seakeeping.wigley_journee_rao_rel", "", ""),
                ("pitch_rao", "Journée Wigley IV (λ/L = 1.25) LHS ensemble mean pitch RAO", rao_tol, "future_phase_gates.S1_seakeeping.wigley_journee_rao_rel", "", ""),
                ("sigma_aw", "Journée Wigley IV (λ/L = 1.25) LHS ensemble mean σ_aw", ar_tol, "future_phase_gates.S1_seakeeping.wigley_journee_added_res_rel", "", ""),
            ],
            false,
            "Journée Wigley IV {qk} standardized discrepancy |E| / U_val (model-form E2 diagnostic)",
        )?;
    }
    Ok(out)
}
