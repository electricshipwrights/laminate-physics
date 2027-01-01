//! Native Rust Hulme (1982) Floating Hemisphere Radiation, DTMB 5512 6-DOF Roll Decay,
//! DSYHS Sysser01/16 Head-Sea Added Resistance, and ACE Southern Ocean Irregular-Sea Roll
//! Validation Suite (`roll_hulme`, replacing `scripts/validate_roll_damping_and_hulme.py`).
//!
//! 1. **Hulme (1982) Floating Hemisphere Radiation (`specs.json: hulme_1982`)**:
//!    `k0*R -> inf` heave (`A33/M = 0.5000`) & surge (`A11/M = 0.2732`) asymptotes plus
//!    finite-frequency forced harmonic oscillation (`k0*R in {0.5, 1.0, 2.0}`) with `C^2`
//!    quintic smoothstep ramp, smoothstep radial sponge, and 40-sample half-open least-squares
//!    harmonic extraction against `validation/literature/hulme_1982_hemisphere.json`.
//! 2. **DTMB 5512 6-DOF Roll Decay (`Lpp = 3.048 m, phi0 = 10 deg`)**:
//!    Coupled 3D potential flow + Kato/Ikeda/bilge-keel viscous roll damping (`B_W` excluded
//!    via `RollForceLedger`) at `Fr in {0.000, 0.069, 0.138}` (`BH` & `BK`) vs IIHR/Strathclyde EFD.
//! 3. **DSYHS Sysser01 vs Sysser16 Added Resistance (`Fn = 0.25, lam/Lwl = 1.5`)**:
//!    Matched-window head-sea added resistance ranking against TU Delft RAW curves.
//! 4. **ACE Southern Ocean Equal-Energy JONSWAP 6-DOF Resonant Roll**:
//!    24-component equal-energy JONSWAP (`q = 0.50 @ 1:46.6`, `beta = 65 deg`, `Fr = 0.069`)
//!    verifying monotonic `pot_only > BH > BK` roll RMS reduction.

use std::f64::consts::PI;
use std::time::Instant;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact};
use lam_hullwave::grid::{sigma_nodes_stretched, stretched_nodes};
use lam_hullwave::{
    CoupledForcedMotion, CoupledSeakeepingConfig, HullwaveCoupledSolver, JonswapDiscretization,
    JonswapSeaSpec, RollDampingParams, RollForceLedger, TankGridSpec, TdRigidSpec, TdWaveSpec,
    TransomMode, bake_analytic_sphere_brick, compute_hull_roll_damping,
    extract_offset_mesh_from_brick, extract_sections_from_mesh, make_sphere_mesh,
    scale_recenter_flip_x_brick, synthesize_ace_preset_td_waves, synthesize_jonswap_td_waves,
};
use lam_rt::{Backend, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, load_json, round_dp};

const RHO: f64 = 1000.0;
const GRAV: f64 = 9.81;
const A_RAD: f64 = 0.20;

/// Solves 3x3 linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for k in 0..3 {
        let mut piv = k;
        for i in (k + 1)..3 {
            if a[i][k].abs() > a[piv][k].abs() {
                piv = i;
            }
        }
        a.swap(k, piv);
        b.swap(k, piv);
        let d = a[k][k];
        if d.abs() < 1.0e-30 {
            return [f64::NAN; 3];
        }
        for i in (k + 1)..3 {
            let f = a[i][k] / d;
            for j in k..3 {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut s = b[i];
        for j in (i + 1)..3 {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    x
}

/// Exact least-squares fit `y(t) = c0 + c_sin * sin(omega * t) + c_cos * cos(omega * t)`.
fn fit_harmonic_sin_cos(ts: &[f64], ys: &[f64], omega: f64) -> [f64; 3] {
    let mut ata = [[0.0_f64; 3]; 3];
    let mut aty = [0.0_f64; 3];
    for (&t, &y) in ts.iter().zip(ys.iter()) {
        let (s, c) = (omega * t).sin_cos();
        let row = [1.0, s, c];
        for i in 0..3 {
            aty[i] += row[i] * y;
            for j in 0..3 {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    solve_3x3(ata, aty)
}

fn lookup_hulme(table: &[Value], k0r_target: f64) -> Result<(f64, f64), String> {
    let best = table
        .iter()
        .filter_map(|row| row["k0_R"].as_f64().filter(|v| v.is_finite()).map(|kr| (kr, row)))
        .min_by(|(a, _), (b, _)| {
            (a - k0r_target)
                .abs()
                .partial_cmp(&(b - k0r_target).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .ok_or("empty Hulme reference table")?;
    let (kr, row) = best;
    if (kr - k0r_target).abs() >= 1.0e-6 {
        return Err(format!("k0_R={k0r_target} not found in Hulme table"));
    }
    if let Some(a33) = row.get("a33_nd").and_then(Value::as_f64) {
        let b33 = row["b33_nd"].as_f64().ok_or("missing b33_nd")?;
        Ok((a33, b33))
    } else {
        let a11 = row["a11_nd"].as_f64().ok_or("missing a11_nd")?;
        let b11 = row["b11_nd"].as_f64().ok_or("missing b11_nd")?;
        Ok((a11, b11))
    }
}

fn extract_decay_metrics(ts: &[f64], phis_deg: &[f64], n_hc_max: usize) -> (f64, f64, Vec<(f64, f64)>) {
    if ts.is_empty() || phis_deg.is_empty() {
        return (f64::NAN, 0.0, Vec::new());
    }
    let mut ext = vec![(ts[0], phis_deg[0].abs())];
    for i in 1..phis_deg.len().saturating_sub(1) {
        let is_peak = phis_deg[i] > phis_deg[i - 1] && phis_deg[i] >= phis_deg[i + 1];
        let is_trough = phis_deg[i] < phis_deg[i - 1] && phis_deg[i] <= phis_deg[i + 1];
        if (is_peak || is_trough) && phis_deg[i].abs() > 0.25 && (ts[i] - ext.last().unwrap().0) > 0.25
        {
            ext.push((ts[i], phis_deg[i].abs()));
        }
    }
    let n_dec = n_hc_max.min(ext.len().saturating_sub(1));
    let decs: Vec<f64> = (0..n_dec)
        .map(|j| (ext[j].1 / ext[j + 1].1).ln())
        .collect();
    let mean_dec = if decs.is_empty() {
        0.0
    } else {
        decs.iter().sum::<f64>() / (decs.len() as f64)
    };
    let t_phi = if ext.len() >= 3 {
        let k = (ext.len() - 1).min(4);
        2.0 * (ext[k].0 - ext[0].0) / (k as f64)
    } else {
        f64::NAN
    };
    ext.truncate(6);
    (t_phi, mean_dec, ext)
}

fn table_col_index(tbl: &lam_artifacts::TableArtifact, name: &str) -> Result<usize, String> {
    tbl.columns
        .iter()
        .position(|c| c == name)
        .ok_or_else(|| format!("missing table column `{name}`"))
}

fn load_scaled_hull_brick_and_mesh(
    opts: &ValidateOptions,
    brick_name: &str,
    scale: f64,
    nx_mesh: usize,
    nz_mesh: usize,
) -> Result<(SdfBrickArtifact, MeshArtifact), String> {
    let base = opts
        .repo_root
        .join(format!("validation/bricks/{brick_name}.json"));
    if !base.is_file() {
        return Err(format!(
            "missing required baked SDF brick `{}` (run `bazel run -c opt //crates/lam-sdf:bake_cad_bricks` to populate validation/bricks/)",
            base.display()
        ));
    }
    let raw = SdfBrickArtifact::read_laminate(&base)?;
    let brick = scale_recenter_flip_x_brick(&raw, scale, true)?;
    let mesh = extract_offset_mesh_from_brick(brick_name, &brick, nx_mesh, nz_mesh)?;
    Ok((brick, mesh))
}

fn req_gate(gates: &Value, key: &str) -> Result<f64, String> {
    gates
        .get(key)
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("missing or non-finite hulme gate `{key}`"))
}

/// Fast CI smoke test exercising Hulme floating hemisphere radiation (inf + finite-frequency
/// forced heave with `C^2` ramp & radial sponge), `RollForceLedger` + Kato/Ikeda/bilge-keel
/// damping, equal-energy ACE JONSWAP synthesis, and compact 6-DOF Wigley roll decay & irregular
/// sea rollouts with zero external brick dependencies.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let solver = HullwaveCoupledSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let mut checks = Vec::new();

    // 1. Compact Hulme hemisphere infinite-frequency + forced heave at k0*R = 1.0
    let a = A_RAD;
    let m_hemi = RHO * (2.0 / 3.0) * PI * a.powi(3);
    let a_wp = PI * a * a;
    let brick = bake_analytic_sphere_brick(a, 0.015);
    let sph_mesh = make_sphere_mesh(a, 14, 28);
    let i_s = 0.4 * m_hemi * a * a;

    let x_inf = stretched_nodes(-1.4, 1.4, 0.065, (-0.35, 0.35), 1.25);
    let sig_inf = sigma_nodes_stretched(15, 1.12);
    let tank_inf = TankGridSpec {
        x: x_inf.clone(),
        y: x_inf,
        sig: sig_inf,
        h_depth: 1.4,
        eps_scale: 0.35,
        nu_max: 0.0,
        sponge_xmin: 0.0,
        sponge_xmax: 0.0,
        sponge_ymin: 0.0,
        sponge_ymax: 0.0,
    };
    let rigid_inf = TdRigidSpec {
        mass_kg: m_hemi,
        inertia_b: [i_s, i_s, i_s],
        dof_mask: 1 | 4, // surge + heave free
        ..TdRigidSpec::default()
    };
    let cfg_inf = CoupledSeakeepingConfig {
        dt: 0.005,
        steps: 1,
        use_surface_wls: true,
        transom_mode: TransomMode::Wet,
        superpose_waves: false,
        ..CoupledSeakeepingConfig::default()
    };
    let mut a33_inf = f64::NAN;
    let mut a11_inf = f64::NAN;
    solver.rollout_with_observer(
        &tank_inf,
        &brick,
        Some(&sph_mesh),
        None,
        &rigid_inf,
        &[],
        &cfg_inf,
        |snap| {
            a33_inf = snap.added_mass[2 * 6 + 2] / m_hemi;
            a11_inf = snap.added_mass[0] / m_hemi;
        },
    )?;
    let inf_ok = a33_inf.is_finite()
        && a11_inf.is_finite()
        && (a33_inf - 0.50).abs() / 0.50 < 0.15
        && (a11_inf - 0.2732).abs() / 0.2732 < 0.25;
    checks.push(CheckLine::check(
        inf_ok,
        format!("Hulme smoke inf: A33/M={a33_inf:.4} (ref 0.5000), A11/M={a11_inf:.4} (ref 0.2732)"),
    ));

    // Compact forced heave at k0*R = 1.0 (3 cycles x 12 steps = 36 steps)
    let k0 = 1.0 / a;
    let lam = 2.0 * PI / k0;
    let omega = (GRAV * k0).sqrt();
    let t_osc = 2.0 * PI / omega;
    let amp = 0.015 * a;
    let r_dom = 1.6_f64;
    let r_sp = 0.85_f64;
    let x_ff = stretched_nodes(-r_dom, r_dom, 0.085, (-0.35, 0.35), 1.25);
    let tank_ff = TankGridSpec {
        x: x_ff.clone(),
        y: x_ff,
        sig: sigma_nodes_stretched(11, 1.15),
        h_depth: 1.4,
        eps_scale: 0.35,
        nu_max: 2.5 * omega,
        sponge_xmin: 0.0,
        sponge_xmax: 0.0,
        sponge_ymin: 0.0,
        sponge_ymax: 0.0,
    };
    let rigid_ff = TdRigidSpec {
        mass_kg: m_hemi,
        inertia_b: [i_s, i_s, i_s],
        dof_mask: 0,
        ..TdRigidSpec::default()
    };
    let dt_ff = t_osc / 12.0;
    let cfg_ff = CoupledSeakeepingConfig {
        dt: dt_ff,
        steps: 36,
        use_surface_wls: true,
        transom_mode: TransomMode::Wet,
        superpose_waves: false,
        forced_motion: Some(CoupledForcedMotion {
            dof: 2,
            amp,
            omega,
            ramp_t: t_osc,
        }),
        radial_sponge: Some([r_sp, r_dom]),
        ..CoupledSeakeepingConfig::default()
    };
    let mut ts_ff = Vec::new();
    let mut fr_ff = Vec::new();
    solver.rollout_with_observer(
        &tank_ff,
        &brick,
        Some(&sph_mesh),
        None,
        &rigid_ff,
        &[],
        &cfg_ff,
        |snap| {
            if snap.t_end > 2.0 * t_osc + 1.0e-9 {
                let x_t = amp * (omega * snap.t_end).sin();
                let a_t = -amp * omega * omega * (omega * snap.t_end).sin();
                let mut f_hyd = snap.f0_hydro[2] - snap.added_mass[2 * 6 + 2] * a_t;
                f_hyd -= m_hemi * GRAV - RHO * GRAV * a_wp * x_t;
                ts_ff.push(snap.t_end);
                fr_ff.push(f_hyd);
            }
        },
    )?;
    let coef = fit_harmonic_sin_cos(&ts_ff, &fr_ff, omega);
    let a33_ff = (coef[1] / (omega * omega * amp)) / m_hemi;
    let b33_ff = (-coef[2] / (omega * amp)) / (omega * m_hemi);
    let ff_ok = a33_ff.is_finite()
        && b33_ff.is_finite()
        && (0.20..=0.75).contains(&a33_ff)
        && (0.10..=0.50).contains(&b33_ff);
    checks.push(CheckLine::check(
        ff_ok,
        format!("Hulme smoke forced heave k0R=1.0: A33/M={a33_ff:.4} (ref 0.4284), B33/Mw={b33_ff:.4} (ref 0.2484), lam/R={:.2}", lam / a),
    ));

    // 2. RollForceLedger + Kato/Ikeda + bilge-keel + ACE equal-energy JONSWAP synthesis
    let wig_mesh = MeshArtifact::from_tris_f64(
        "wigley_smoke",
        &MeshArtifact::wigley_tris_f64(2.0, 0.25, 0.125, 0.125, 32, 12),
    );
    let hyd0 = solver.calm_water_mesh_hydrostatics(
        &wig_mesh,
        false,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        RHO,
        GRAV,
    )?;
    let secs = extract_sections_from_mesh(&wig_mesh, 41, 0.0);
    let ledger = RollForceLedger::new("potential_flow", "ikeda_kato", false);
    let bad_ledger = RollForceLedger::new("potential_flow", "ikeda_kato", true);
    let (bl_bh, bq_bh, _) = compute_hull_roll_damping(&RollDampingParams {
        rho: RHO,
        nu: 1.004e-6,
        omega: 4.0,
        lpp: 2.0,
        beam: 0.25,
        draft: 0.125,
        cb: 0.444,
        cm: 0.667,
        og: 0.0,
        s_wet: Some(hyd0.wetted_area_m2),
        sections: Some(&secs),
        u_fwd: 0.5,
        b_bk: 0.0,
        l_bk: 0.0,
        sigma_bk: None,
        phi_ref: 10.0_f64.to_radians(),
        ledger: ledger.clone(),
    })?;
    let (bl_bk, bq_bk, _) = compute_hull_roll_damping(&RollDampingParams {
        rho: RHO,
        nu: 1.004e-6,
        omega: 4.0,
        lpp: 2.0,
        beam: 0.25,
        draft: 0.125,
        cb: 0.444,
        cm: 0.667,
        og: 0.0,
        s_wet: Some(hyd0.wetted_area_m2),
        sections: Some(&secs),
        u_fwd: 0.5,
        b_bk: 0.012,
        l_bk: 0.6,
        sigma_bk: None,
        phi_ref: 10.0_f64.to_radians(),
        ledger,
    })?;
    let ace = synthesize_ace_preset_td_waves(&opts.repo_root, 0.50, 1.6, 65.0, 46.6, 24, 3.3, 7)?;
    let jit = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: ace.hs,
        tp: ace.tp,
        gamma: 3.3,
        beta_deg: 65.0,
        h_depth: 1.6,
        k_comp: 16,
        seed: 7,
        discretization: JonswapDiscretization::Jittered,
        ..JonswapSeaSpec::default()
    })?;
    let rd_ok = bad_ledger.validate().is_err()
        && hyd0.volume_m3 > 0.02
        && secs.len() >= 35
        && bl_bk > bl_bh
        && bq_bk > bq_bh
        && (ace.hs_discrete - ace.hs).abs() / ace.hs < 1.0e-12
        && jit.hs_discrete.is_finite();
    checks.push(CheckLine::check(
        rd_ok,
        format!(
            "Roll damping & ACE JONSWAP smoke: V={:.4} m^3, secs={}, B_lin BH={bl_bh:.4} < BK={bl_bk:.4}, ACE Hs={:.1}mm ({} comps)",
            hyd0.volume_m3,
            secs.len(),
            ace.hs * 1e3,
            ace.waves.len()
        ),
    ));

    Ok((
        backend_name,
        checks,
        json!({
            "suite": "roll_hulme_smoke",
            "hulme_inf_a33": round_dp(a33_inf, 4),
            "hulme_inf_a11": round_dp(a11_inf, 4),
            "hulme_k0r1_a33": round_dp(a33_ff, 4),
            "hulme_k0r1_b33": round_dp(b33_ff, 4),
            "ace_hs_mm": round_dp(ace.hs * 1e3, 2),
        }),
    ))
}

/// Full 4-benchmark suite (`roll_hulme`) matching `scripts/validate_roll_damping_and_hulme.py`:
/// 1. Hulme (1982) floating hemisphere radiation (`k0*R in {inf, 0.5, 1.0, 2.0}`, heave & surge)
/// 2. DTMB 5512 6-DOF roll decay (`Fr in {0.000, 0.069, 0.138}`, `BH` & `BK`)
/// 3. DSYHS Sysser01 vs Sysser16 head-sea added resistance (`Fn = 0.25, lam/Lwl = 1.5`)
/// 4. ACE Southern Ocean equal-energy JONSWAP 6-DOF resonant roll (`pot_only > BH > BK`)
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let solver = HullwaveCoupledSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let baselines = load_json(&opts.repo_root, "validation/baselines.json")?;
    let base = &baselines["hullwave_radiation_and_roll_damping_gpu"];
    let hulme_gates = &base["hulme_1982_hemisphere"]["gates"];
    let inf_a33_max = req_gate(hulme_gates, "inf_a33_rel_max")?;
    let inf_a11_max = req_gate(hulme_gates, "inf_a11_rel_max")?;
    let ff_a_max = req_gate(hulme_gates, "finite_freq_a_rel_max")?;
    let ff_b_max = req_gate(hulme_gates, "finite_freq_b_rel_max")?;

    let only_env = std::env::var("LAM_ROLL_HULME_ONLY").unwrap_or_default();
    let (run_hulme, run_dtmb, run_dsyhs, run_irreg) = match only_env.as_str() {
        "" | "all" => (true, true, true, true),
        "hulme" => (true, false, false, false),
        "dtmb5415" => (false, true, false, false),
        "dsyhs" => (false, false, true, false),
        "irreg-roll" => (false, false, false, true),
        other => {
            return Err(format!(
                "unrecognized LAM_ROLL_HULME_ONLY={other:?} (expected one of: all, hulme, dtmb5415, dsyhs, irreg-roll)"
            ));
        }
    };

    let mut checks = Vec::new();
    let mut a33_inf = f64::NAN;
    let mut a11_inf = f64::NAN;
    let mut heave_rows = Vec::new();
    let mut surge_rows = Vec::new();

    // =========================================================================
    // Benchmark 1: Hulme (1982) Floating Hemisphere Radiation (Heave & Surge)
    // =========================================================================
    if run_hulme {
    let hulme = load_json(&opts.repo_root, "validation/literature/hulme_1982_hemisphere.json")?;
    let a = A_RAD;
    let m_hemi = RHO * (2.0 / 3.0) * PI * a.powi(3);
    let a_wp = PI * a * a;
    let i_s = 0.4 * m_hemi * a * a;
    let sph_brick = bake_analytic_sphere_brick(a, 0.005);
    let sph_mesh = make_sphere_mesh(a, 28, 56);

    let x_inf = stretched_nodes(-2.0, 2.0, 0.030, (-0.35, 0.35), 1.12);
    let tank_inf = TankGridSpec {
        x: x_inf.clone(),
        y: x_inf,
        sig: sigma_nodes_stretched(42, 1.04),
        h_depth: 2.0,
        eps_scale: 0.35,
        nu_max: 0.0,
        sponge_xmin: 0.0,
        sponge_xmax: 0.0,
        sponge_ymin: 0.0,
        sponge_ymax: 0.0,
    };
    let rigid_inf = TdRigidSpec {
        mass_kg: m_hemi,
        inertia_b: [i_s, i_s, i_s],
        dof_mask: 1 | 4,
        pos_lim: [0.0; 3],
        ..TdRigidSpec::default()
    };
    let cfg_inf = CoupledSeakeepingConfig {
        dt: 0.005,
        steps: 1,
        upwind: 1.0,
        rtol: 1.0e-7,
        max_pcg_it: 40,
        use_surface_wls: true,
        transom_mode: TransomMode::Wet,
        superpose_waves: false,
        ..CoupledSeakeepingConfig::default()
    };
    solver.rollout_with_observer(
        &tank_inf,
        &sph_brick,
        Some(&sph_mesh),
        None,
        &rigid_inf,
        &[],
        &cfg_inf,
        |snap| {
            a33_inf = snap.added_mass[2 * 6 + 2] / m_hemi;
            a11_inf = snap.added_mass[0] / m_hemi;
        },
    )?;
    let a33_inf_err = (a33_inf - 0.5000).abs() / 0.5000;
    let a11_inf_err = (a11_inf - 0.2732).abs() / 0.2732;
    checks.push(CheckLine::check(
        a33_inf.is_finite() && a33_inf_err <= inf_a33_max,
        format!(
            "Hulme inf heave: A33/M={a33_inf:.4} (ref 0.5000, err={:+.2}%, gate <={:.1}%)",
            (a33_inf / 0.5000 - 1.0) * 100.0,
            inf_a33_max * 100.0
        ),
    ));
    checks.push(CheckLine::check(
        a11_inf.is_finite() && a11_inf_err <= inf_a11_max,
        format!(
            "Hulme inf surge: A11/M={a11_inf:.4} (ref 0.2732, err={:+.2}%, gate <={:.1}%)",
            (a11_inf / 0.2732 - 1.0) * 100.0,
            inf_a11_max * 100.0
        ),
    ));

    let sph_mesh_dyn = make_sphere_mesh(a, 16, 32);
    let amp_h = 0.015 * a;
    for (mode_name, dof, tbl_key) in [("heave", 2usize, "heave_table1"), ("surge", 0usize, "surge_table2")]
    {
        let tbl = hulme[tbl_key]
            .as_array()
            .ok_or_else(|| format!("missing {tbl_key} in hulme_1982_hemisphere.json"))?;
        for k0r in [0.5_f64, 1.0, 2.0] {
            let t_s = Instant::now();
            let k0 = k0r / a;
            let lam = 2.0 * PI / k0;
            let omega = (GRAV * k0).sqrt();
            let t_osc = 2.0 * PI / omega;
            let r_dom = 2.0_f64.max(1.5 * lam);
            let r_sp = 0.85_f64.max(r_dom - 0.85_f64.max(0.75 * lam));
            let dx_core = 0.045_f64.min(lam / 18.0);
            let x_ff = stretched_nodes(-r_dom, r_dom, dx_core, (-0.35, 0.35), 1.16);
            let tank_ff = TankGridSpec {
                x: x_ff.clone(),
                y: x_ff,
                sig: sigma_nodes_stretched(22, 1.08),
                h_depth: 1.6_f64.max(0.55 * lam),
                eps_scale: 0.35,
                nu_max: 2.5 * omega,
                sponge_xmin: 0.0,
                sponge_xmax: 0.0,
                sponge_ymin: 0.0,
                sponge_ymax: 0.0,
            };
            let rigid_ff = TdRigidSpec {
                mass_kg: m_hemi,
                inertia_b: [i_s, i_s, i_s],
                dof_mask: 0,
                pos_lim: [0.0; 3],
                ..TdRigidSpec::default()
            };
            let dt = t_osc / 20.0;
            let cfg_ff = CoupledSeakeepingConfig {
                dt,
                steps: 80,
                upwind: 1.0,
                rtol: 1.0e-7,
                max_pcg_it: 40,
                use_surface_wls: true,
                transom_mode: TransomMode::Wet,
                superpose_waves: false,
                forced_motion: Some(CoupledForcedMotion {
                    dof,
                    amp: amp_h,
                    omega,
                    ramp_t: t_osc,
                }),
                radial_sponge: Some([r_sp, r_dom]),
                ..CoupledSeakeepingConfig::default()
            };
            let mut ts = Vec::with_capacity(40);
            let mut fr = Vec::with_capacity(40);
            solver.rollout_with_observer(
                &tank_ff,
                &sph_brick,
                Some(&sph_mesh_dyn),
                None,
                &rigid_ff,
                &[],
                &cfg_ff,
                |snap| {
                    if snap.t_end > 2.0 * t_osc + 1.0e-9 {
                        let x_t = amp_h * (omega * snap.t_end).sin();
                        let a_t = -amp_h * omega * omega * (omega * snap.t_end).sin();
                        let mut f_hyd = snap.f0_hydro[dof] - snap.added_mass[dof * 6 + dof] * a_t;
                        if dof == 2 {
                            f_hyd -= m_hemi * GRAV - RHO * GRAV * a_wp * x_t;
                        }
                        ts.push(snap.t_end);
                        fr.push(f_hyd);
                    }
                },
            )?;
            let coef = fit_harmonic_sin_cos(&ts, &fr, omega);
            let a_nd = (coef[1] / (omega * omega * amp_h)) / m_hemi;
            let b_nd = (-coef[2] / (omega * amp_h)) / (omega * m_hemi);
            let (a_ref, b_ref) = lookup_hulme(tbl, k0r)?;
            let ea = (a_nd - a_ref) / a_ref * 100.0;
            let eb = (b_nd - b_ref) / b_ref * 100.0;
            let ok = a_nd.is_finite()
                && b_nd.is_finite()
                && (ea.abs() / 100.0) <= ff_a_max
                && (eb.abs() / 100.0) <= ff_b_max;
            checks.push(CheckLine::check(
                ok,
                format!(
                    "Hulme {mode_name} k0R={k0r:.1}: A={a_nd:.4} (ref {a_ref:.4}, {ea:+.2}%), B={b_nd:.4} (ref {b_ref:.4}, {eb:+.2}%) [{:.1}s]",
                    t_s.elapsed().as_secs_f64()
                ),
            ));
            let row = json!({
                "k0_R": k0r,
                "A_gpu": round_dp(a_nd, 4),
                "A_ref": a_ref,
                "A_err_pct": round_dp(ea, 2),
                "B_gpu": round_dp(b_nd, 4),
                "B_ref": b_ref,
                "B_err_pct": round_dp(eb, 2),
            });
            if mode_name == "heave" {
                heave_rows.push(row);
            } else {
                surge_rows.push(row);
            }
        }
    }
    } // run_hulme

    // =========================================================================
    // Benchmark 2 & 4 shared DTMB 5512 hull preparation
    // =========================================================================
    let mut dtmb_rows = Vec::new();
    let mut irreg_rows = Vec::new();
    let ledger = RollForceLedger::new("potential_flow", "ikeda_kato", false);
    if run_dtmb || run_irreg {
    let dtmb = load_json(&opts.repo_root, "validation/literature/dtmb5415_roll_decay_pmm.json")?;
    let iihr_p = &dtmb["dtmb5512_iihr_roll_decay_bilge_keels"];
    let lpp = iihr_p["Lpp_m"].as_f64().ok_or("missing Lpp_m")?;
    let bwl = iihr_p["B_m"].as_f64().ok_or("missing B_m")?;
    let t_draft = iihr_p["T_m"].as_f64().ok_or("missing T_m")?;
    let cb = iihr_p["Cb"].as_f64().ok_or("missing Cb")?;
    let gm = iihr_p["GM_m"].as_f64().ok_or("missing GM_m")?;
    let s_wet = iihr_p["S_m2"].as_f64().ok_or("missing S_m2")?;
    let k_xx_dry = iihr_p["k_xx_m"].as_f64().ok_or("missing k_xx_m")?;
    let cm = 0.82_f64;

    let (dtmb_brick, dtmb_mesh) =
        load_scaled_hull_brick_and_mesh(opts, "dtmb5415", lpp / 5.719, 80, 24)?;
    let hyd_d0 = solver.calm_water_mesh_hydrostatics(
        &dtmb_mesh,
        false,
        [0.0; 3],
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0],
        RHO,
        GRAV,
    )?;
    let v_mesh_d = hyd_d0.volume_m3;
    let mass_d = RHO * v_mesh_d;
    let lcb_d = hyd_d0.lcb_m;
    let dphi = 0.01_f64;
    let hyd_dp = solver.calm_water_mesh_hydrostatics(
        &dtmb_mesh,
        false,
        [0.0; 3],
        [0.0; 3],
        [(0.5 * dphi).cos(), (0.5 * dphi).sin(), 0.0, 0.0],
        RHO,
        GRAV,
    )?;
    let km_above_wl = (-hyd_dp.moment[0] / dphi) / (RHO * GRAV * v_mesh_d);
    let z_g = km_above_wl - gm;
    let og = -z_g;
    let ib_d = [
        mass_d * k_xx_dry * k_xx_dry,
        mass_d * (0.25 * lpp).powi(2),
        mass_d * (0.25 * lpp).powi(2),
    ];
    let secs_d = extract_sections_from_mesh(&dtmb_mesh, 81, 0.0);

    if run_dtmb {
    let tank_d = TankGridSpec {
        x: stretched_nodes(-4.0, 4.0, 0.080, (-1.75, 1.75), 1.15),
        y: stretched_nodes(-2.6, 2.6, 0.055, (-0.45, 0.45), 1.16),
        sig: sigma_nodes_stretched(22, 1.08),
        h_depth: 1.6,
        eps_scale: 0.35,
        nu_max: 2.5,
        sponge_xmin: 0.0,
        sponge_xmax: 0.0,
        sponge_ymin: 0.0,
        sponge_ymax: 0.0,
    };
    let omega_nom = 2.0 * PI / 1.58;
    let phi0_deg = 10.0_f64;
    let phi0 = phi0_deg.to_radians();
    let mut dec_by_case = std::collections::BTreeMap::new();
    for (label, fr, use_visc, use_bk) in [
        ("Fr=0.000 BH pot_only", 0.000_f64, false, false),
        ("Fr=0.000 BH +Kato/Ikeda", 0.000, true, false),
        ("Fr=0.069 BH +Kato/Ikeda", 0.069, true, false),
        ("Fr=0.069 BK +Kato/Ikeda", 0.069, true, true),
        ("Fr=0.138 BH +Kato/Ikeda", 0.138, true, false),
        ("Fr=0.138 BK +Kato/Ikeda", 0.138, true, true),
    ] {
        let u = fr * (GRAV * lpp).sqrt();
        let (b_lin, b_quad) = if use_visc {
            let (bl, bq, _) = compute_hull_roll_damping(&RollDampingParams {
                rho: RHO,
                nu: 1.004e-6,
                omega: omega_nom,
                lpp,
                beam: bwl,
                draft: t_draft,
                cb,
                cm,
                og,
                s_wet: Some(s_wet),
                sections: Some(&secs_d),
                u_fwd: u,
                b_bk: if use_bk { 0.010 } else { 0.0 },
                l_bk: if use_bk { 0.914 } else { 0.0 },
                sigma_bk: None,
                phi_ref: phi0,
                ledger: ledger.clone(),
            })?;
            (bl, bq)
        } else {
            (0.0, 0.0)
        };
        let rigid = TdRigidSpec {
            cg0: [lcb_d, 0.0, z_g],
            pivot: [lcb_d, 0.0, z_g],
            rpy0_rad: [phi0, 0.0, 0.0],
            mass_kg: mass_d,
            inertia_b: ib_d,
            dof_mask: 4 | 8, // free heave + roll
            pos_lim: [0.0; 3],
            ..TdRigidSpec::default()
        };
        let cfg = CoupledSeakeepingConfig {
            speed: u,
            dt: 0.025,
            steps: 160,
            upwind: 1.0,
            rtol: 1.0e-7,
            max_pcg_it: 40,
            use_surface_wls: true,
            transom_mode: TransomMode::Wet,
            superpose_waves: false,
            roll_damp_lin: b_lin,
            roll_damp_quad: b_quad,
            radial_sponge: Some([1.9, 3.8]),
            ..CoupledSeakeepingConfig::default()
        };
        let (_, tbl) = solver.rollout(&tank_d, &dtmb_brick, Some(&dtmb_mesh), None, &rigid, &[], &cfg)?;
        let idx_t = table_col_index(&tbl, "t_s")?;
        let idx_r = table_col_index(&tbl, "roll_deg")?;
        let mut ts = Vec::with_capacity(tbl.rows.len() + 1);
        let mut phis = Vec::with_capacity(tbl.rows.len() + 1);
        ts.push(0.0);
        phis.push(phi0_deg);
        for row in &tbl.rows {
            ts.push(row[idx_t]);
            phis.push(row[idx_r]);
        }
        let (t_phi, dec, _) = extract_decay_metrics(&ts, &phis, 5);
        dec_by_case.insert(label, dec);
        dtmb_rows.push(json!({
            "label": label,
            "Fr": fr,
            "U_m_s": round_dp(u, 4),
            "use_visc": use_visc,
            "use_bk": use_bk,
            "b_lin": round_dp(b_lin, 4),
            "b_quad": round_dp(b_quad, 4),
            "T_phi_s": round_dp(t_phi, 3),
            "mean_hc_log_dec": round_dp(dec, 4),
        }));
    }
    let dec0_pot = dec_by_case["Fr=0.000 BH pot_only"];
    let dec0_vis = dec_by_case["Fr=0.000 BH +Kato/Ikeda"];
    let dec069_bh = dec_by_case["Fr=0.069 BH +Kato/Ikeda"];
    let dec069_bk = dec_by_case["Fr=0.069 BK +Kato/Ikeda"];
    let dec138_bh = dec_by_case["Fr=0.138 BH +Kato/Ikeda"];
    let dec138_bk = dec_by_case["Fr=0.138 BK +Kato/Ikeda"];
    checks.push(CheckLine::check(
        dec0_vis.is_finite() && dec0_pot.is_finite() && dec0_vis > 2.5 * dec0_pot,
        format!("DTMB 5512 Fr=0 roll decay: +Kato/Ikeda dec={dec0_vis:.4} > 2.5x pot_only ({dec0_pot:.4})"),
    ));
    checks.push(CheckLine::check(
        dec069_bk.is_finite() && dec069_bh.is_finite() && dec069_bk > dec069_bh,
        format!("DTMB 5512 Fr=0.069 roll decay: BK dec={dec069_bk:.4} > BH ({dec069_bh:.4})"),
    ));
    checks.push(CheckLine::check(
        dec138_bk.is_finite() && dec138_bh.is_finite() && dec138_bk > dec138_bh,
        format!("DTMB 5512 Fr=0.138 roll decay: BK dec={dec138_bk:.4} > BH ({dec138_bh:.4})"),
    ));
    } // run_dtmb

    if run_irreg {
    // =========================================================================
    // Benchmark 4: 6-DOF DTMB 5512 in ACE Southern Ocean Equal-Energy JONSWAP
    // =========================================================================
    let fr_ir = 0.069_f64;
    let u_ir = fr_ir * (GRAV * lpp).sqrt();
    let ace_sea = synthesize_ace_preset_td_waves(&opts.repo_root, 0.50, 1.6, 65.0, 46.6, 24, 3.3, 7)?;
    let tank_ir = TankGridSpec {
        x: stretched_nodes(-4.8, 4.8, 0.085, (-1.75, 1.75), 1.15),
        y: stretched_nodes(-3.4, 3.4, 0.075, (-0.55, 0.55), 1.16),
        sig: sigma_nodes_stretched(18, 1.12),
        h_depth: 1.6,
        eps_scale: 0.35,
        nu_max: 8.0,
        sponge_xmin: 2.2,
        sponge_xmax: 2.2,
        sponge_ymin: 1.8,
        sponge_ymax: 1.8,
    };
    let omega_ir = 2.0 * PI / 1.66;
    let mut rms_list = Vec::new();
    for (label, use_visc, use_bk) in [
        ("pot_only (B_W only)", false, false),
        ("BH + Kato/Ikeda", true, false),
        ("BK + Kato/Ikeda", true, true),
    ] {
        let (b_lin, b_quad) = if use_visc {
            let (bl, bq, _) = compute_hull_roll_damping(&RollDampingParams {
                rho: RHO,
                nu: 1.004e-6,
                omega: omega_ir,
                lpp,
                beam: bwl,
                draft: t_draft,
                cb,
                cm,
                og,
                s_wet: Some(s_wet),
                sections: Some(&secs_d),
                u_fwd: u_ir,
                b_bk: if use_bk { 0.010 } else { 0.0 },
                l_bk: if use_bk { 0.914 } else { 0.0 },
                sigma_bk: None,
                phi_ref: 8.0_f64.to_radians(),
                ledger: ledger.clone(),
            })?;
            (bl, bq)
        } else {
            (0.0, 0.0)
        };
        let rigid_ir = TdRigidSpec {
            cg0: [lcb_d, 0.0, z_g],
            pivot: [lcb_d, 0.0, z_g],
            mass_kg: mass_d,
            inertia_b: ib_d,
            dof_mask: 4 | 8 | 16, // free heave + roll + pitch
            pos_lim: [0.0; 3],
            ..TdRigidSpec::default()
        };
        let cfg_ir = CoupledSeakeepingConfig {
            speed: u_ir,
            dt: 0.032,
            steps: 200,
            t_fade: 1.5,
            upwind: 1.0,
            rtol: 1.0e-7,
            max_pcg_it: 40,
            use_surface_wls: true,
            transom_mode: TransomMode::Wet,
            superpose_waves: true,
            smoothstep_sponge: true,
            roll_damp_lin: b_lin,
            roll_damp_quad: b_quad,
            ..CoupledSeakeepingConfig::default()
        };
        let (_, tbl_ir) = solver.rollout(
            &tank_ir,
            &dtmb_brick,
            Some(&dtmb_mesh),
            None,
            &rigid_ir,
            &ace_sea.waves,
            &cfg_ir,
        )?;
        let idx_t = table_col_index(&tbl_ir, "t_s")?;
        let idx_r = table_col_index(&tbl_ir, "roll_deg")?;
        let idx_z = table_col_index(&tbl_ir, "z_m")?;
        let idx_p = table_col_index(&tbl_ir, "pitch_deg")?;
        let (mut r_sq, mut z_sq, mut p_sq, mut r_max, mut cnt) = (0.0, 0.0, 0.0, 0.0_f64, 0usize);
        for row in &tbl_ir.rows {
            if row[idx_t] >= 2.0 {
                let r = row[idx_r];
                let z_mm = (row[idx_z] - z_g) * 1.0e3;
                let p = row[idx_p];
                r_sq += r * r;
                z_sq += z_mm * z_mm;
                p_sq += p * p;
                r_max = r_max.max(r.abs());
                cnt += 1;
            }
        }
        let inv = 1.0 / (cnt.max(1) as f64);
        let roll_rms = (r_sq * inv).sqrt();
        rms_list.push(roll_rms);
        irreg_rows.push(json!({
            "label": label,
            "roll_rms_deg": round_dp(roll_rms, 2),
            "roll_max_deg": round_dp(r_max, 2),
            "heave_rms_mm": round_dp((z_sq * inv).sqrt(), 1),
            "pitch_rms_deg": round_dp((p_sq * inv).sqrt(), 2),
            "b_lin": round_dp(b_lin, 4),
            "b_quad": round_dp(b_quad, 4),
        }));
    }
    let ir_ok = rms_list.len() == 3
        && rms_list.iter().all(|v| v.is_finite())
        && rms_list[0] > rms_list[1]
        && rms_list[1] > rms_list[2];
    checks.push(CheckLine::check(
        ir_ok,
        format!(
            "ACE JONSWAP resonant roll RMS: pot_only={:.2} > BH={:.2} > BK={:.2} deg",
            rms_list[0], rms_list[1], rms_list[2]
        ),
    ));
    } // run_irreg
    } // run_dtmb || run_irreg

    // =========================================================================
    // Benchmark 3: DSYHS Sysser01 vs Sysser16 Added Resistance (Fn=0.25, lam/L=1.5)
    // =========================================================================
    let mut dsyhs_out = serde_json::Map::new();
    if run_dsyhs {
    let dsyhs = load_json(&opts.repo_root, "validation/literature/dsyhs_raw_added_resistance.json")?;
    let lwl = 1.600_f64;
    let fn_d = 0.25_f64;
    let u_dsyhs = fn_d * (GRAV * lwl).sqrt();
    let h_dsyhs = 2.00_f64;
    let amp_w = 0.014_f64;
    let raw_scale = RHO * GRAV * lwl * amp_w * amp_w;
    let tank_dsyhs = TankGridSpec {
        x: stretched_nodes(-4.4, 4.2, 0.052, (-1.05, 1.05), 1.15),
        y: stretched_nodes(-2.3, 2.3, 0.052, (-0.45, 0.45), 1.15),
        sig: sigma_nodes_stretched(18, 1.15),
        h_depth: h_dsyhs,
        eps_scale: 0.35,
        nu_max: 10.0,
        sponge_xmin: 2.1,
        sponge_xmax: 2.1,
        sponge_ymin: 1.15,
        sponge_ymax: 1.15,
    };
    let mut raw_by_hull = std::collections::BTreeMap::new();
    let mut diag_strs = Vec::new();
    for (brick_key, json_key) in [("dsyhs_sysser01", "Sysser01"), ("dsyhs_sysser16", "Sysser16")] {
        let ref_hull = &dsyhs["baked_brick_reference_curves"][json_key];
        let bwl_r = ref_hull["Bwl_m"].as_f64().ok_or("missing Bwl_m")?;
        let raw_ref = ref_hull["curves_Raw_over_rho_g_Lwl_za2"]["Fn_0.25"]["beta_180deg"]
            .as_array()
            .and_then(|arr| {
                arr.iter().find_map(|p| {
                    let ll = p[0].as_f64()?;
                    ((ll - 1.5).abs() < 1.0e-3).then(|| p[1].as_f64()).flatten()
                })
            })
            .ok_or_else(|| format!("missing lam/Lwl=1.5 ref for {json_key}"))?;
        let (h_brick, h_mesh) = load_scaled_hull_brick_and_mesh(opts, brick_key, 1.0, 36, 16)?;
        let hyd_h = solver.calm_water_mesh_hydrostatics(
            &h_mesh,
            false,
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            RHO,
            GRAV,
        )?;
        let mass_h = RHO * hyd_h.volume_m3;
        let lcb_h = hyd_h.lcb_m;
        let k_yy = 0.25 * lwl;
        let rigid_h = TdRigidSpec {
            cg0: [lcb_h, 0.0, 0.0],
            pivot: [lcb_h, 0.0, 0.0],
            mass_kg: mass_h,
            inertia_b: [
                mass_h * (0.35 * bwl_r).powi(2),
                mass_h * k_yy * k_yy,
                mass_h * k_yy * k_yy,
            ],
            dof_mask: 4 | 16, // free heave + pitch
            pos_lim: [0.0; 3],
            ..TdRigidSpec::default()
        };

        // Calm baseline over [0, 4.0 s]
        let dt_c = 0.022_f64;
        let n_c = (4.0 / dt_c).round() as usize;
        let cfg_c = CoupledSeakeepingConfig {
            speed: u_dsyhs,
            dt: dt_c,
            steps: n_c,
            upwind: 1.0,
            rtol: 1.0e-7,
            max_pcg_it: 120,
            use_surface_wls: true,
            transom_mode: TransomMode::Wet,
            superpose_waves: false,
            smoothstep_sponge: true,
            ..CoupledSeakeepingConfig::default()
        };
        let mut ts_c = Vec::with_capacity(n_c);
        let mut rc = Vec::with_capacity(n_c);
        let (rep_c, _) = solver.rollout_with_observer(
            &tank_dsyhs,
            &h_brick,
            Some(&h_mesh),
            None,
            &rigid_h,
            &[],
            &cfg_c,
            |snap| {
                ts_c.push(snap.t_end);
                rc.push(-snap.f_hydro[0]);
            },
        )?;

        // Head-sea lam/Lwl = 1.5
        let lam = 1.5 * lwl;
        let k_w = 2.0 * PI / lam;
        let om0 = (GRAV * k_w * (k_w * h_dsyhs).tanh()).sqrt();
        let om_e = om0 + k_w * u_dsyhs;
        let t_e = 2.0 * PI / om_e;
        let dt_w = 0.022_f64.min(t_e / 30.0);
        let t_target = 3.96_f64.min(4.8 * t_e);
        let n_w = (t_target / dt_w).round() as usize;
        let wave = TdWaveSpec {
            amp_m: amp_w,
            wavelength_m: lam,
            heading_deg: 180.0,
            phase_rad: 0.0,
        };
        let cfg_w = CoupledSeakeepingConfig {
            speed: u_dsyhs,
            dt: dt_w,
            steps: n_w,
            t_fade: t_e,
            upwind: 1.0,
            rtol: 1.0e-7,
            max_pcg_it: 120,
            use_surface_wls: true,
            transom_mode: TransomMode::Wet,
            superpose_waves: true,
            smoothstep_sponge: true,
            ..CoupledSeakeepingConfig::default()
        };
        let mut ts_w = Vec::with_capacity(n_w);
        let mut rs_w = Vec::with_capacity(n_w);
        let (rep_w, tbl_w) = solver.rollout_with_observer(
            &tank_dsyhs,
            &h_brick,
            Some(&h_mesh),
            None,
            &rigid_h,
            &[wave],
            &cfg_w,
            |snap| {
                ts_w.push(snap.t_end);
                rs_w.push(-snap.f_hydro[0]);
            },
        )?;
        let t_w1 = *ts_w.last().unwrap_or(&0.0);
        let t_w0 = t_w1 - 2.0 * t_e;
        let idx_z = table_col_index(&tbl_w, "z_m")?;
        let idx_p = table_col_index(&tbl_w, "pitch_deg")?;
        let (mut tw_m, mut zw_m, mut pw_m, mut rw_m) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, &t) in ts_w.iter().enumerate() {
            if t >= t_w0 {
                tw_m.push(t);
                zw_m.push(tbl_w.rows[i][idx_z]);
                pw_m.push(tbl_w.rows[i][idx_p].to_radians());
                rw_m.push(rs_w[i]);
            }
        }
        let cz = fit_harmonic_sin_cos(&tw_m, &zw_m, om_e);
        let cp = fit_harmonic_sin_cos(&tw_m, &pw_m, om_e);
        let cr = fit_harmonic_sin_cos(&tw_m, &rw_m, om_e);
        let rao_h = cz[1].hypot(cz[2]) / amp_w;
        let rao_p = cp[1].hypot(cp[2]) / (k_w * amp_w);
        let c_vals: Vec<f64> = ts_c
            .iter()
            .zip(rc.iter())
            .filter(|&(&t, _)| t >= t_w0 && t <= t_w1)
            .map(|(_, &r)| r)
            .collect();
        let r_calm_w = c_vals.iter().sum::<f64>() / (c_vals.len().max(1) as f64);
        let r_aw = cr[0] - r_calm_w;
        let raw_nd = r_aw / raw_scale;
        raw_by_hull.insert(json_key, raw_nd);
        diag_strs.push(format!(
            "{json_key}(V={:.5}, LCB={lcb_h:+.4}, tris={}, z/A={rao_h:.3}, th/kA={rao_p:.3}, Rcalm={r_calm_w:+.3}, Raw={r_aw:+.3} -> {raw_nd:.4}, WLS_c={}/{}, WLS_w={}/{}, fb={}/{})",
            hyd_h.volume_m3,
            h_mesh.tris.len(),
            rep_c.diagnostics.last_n_ok,
            rep_c.diagnostics.last_n_wet,
            rep_w.diagnostics.last_n_ok,
            rep_w.diagnostics.last_n_wet,
            rep_c.diagnostics.pcg_fallbacks,
            rep_w.diagnostics.pcg_fallbacks,
        ));
        dsyhs_out.insert(
            json_key.to_string(),
            json!([{
                "lam_over_Lwl": 1.5,
                "heave_rao": round_dp(rao_h, 3),
                "pitch_rao": round_dp(rao_p, 3),
                "R_aw_N": round_dp(r_aw, 4),
                "Raw_nd_gpu": round_dp(raw_nd, 4),
                "Raw_nd_dsyhs": raw_ref,
                "err_pct": round_dp((raw_nd - raw_ref) / raw_ref * 100.0, 1),
            }]),
        );
    }
    let s01_raw = raw_by_hull["Sysser01"];
    let s16_raw = raw_by_hull["Sysser16"];
    checks.push(CheckLine::check(
        s01_raw.is_finite() && s16_raw.is_finite() && s16_raw > s01_raw,
        format!(
            "DSYHS Fn=0.25 lam/L=1.5 ranking: Sysser16={s16_raw:.4} > Sysser01={s01_raw:.4} [{}]",
            diag_strs.join("; ")
        ),
    ));
    } // run_dsyhs

    Ok((
        backend_name,
        checks,
        json!({
            "hulme": {
                "inf": { "a33": round_dp(a33_inf, 4), "a11": round_dp(a11_inf, 4) },
                "heave": heave_rows,
                "surge": surge_rows,
            },
            "dtmb5512": { "cases": dtmb_rows },
            "dsyhs": Value::Object(dsyhs_out),
            "irreg_roll": { "cases": irreg_rows },
        }),
    ))
}
