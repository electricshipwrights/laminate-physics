//! Native Rust HullWave M8 Practical CAD-Hull Seakeeping EFD Validation Suite
//! (`hullwave_cad_seakeeping`, replacing `scripts/validate_hullwave_cad_seakeeping.py`).
//!
//! Validates the forward Metal/CPU 6-DOF Coupled RK4 + M6 WLS + dry-transom solver
//! (`HullwaveCoupledSolver`) against towing-tank EFD on two practical ship CAD hulls:
//!
//! 1. **Test C1 — Tokyo 2015 KCS Case 2.10 (`Lpp = 7.2786 m, Fn = 0.261`)**:
//!    Calm baseline (`C0`) with cosine speed startup ramp + 5 head-wave wavelengths (`C1..C5`,
//!    `lam/Lpp = 0.651..1.951`), window-matched wave-minus-calm 1-harmonic RAO & 2-harmonic
//!    DC added-resistance extraction vs FORCE Technology EFD (`validation/literature/t2015_kcs_seakeeping.json`).
//! 2. **Test C2 — IIHR DTMB 5512 / 5415 Free-Roll Decay (`Lpp = 3.048 m, GM = 0.043 m, Fn = 0.138`)**:
//!    Waterline-clipped hydrostatic `KM_T` calibration, 3-DOF free heave + roll + pitch decay from
//!    `phi_0 = -10 deg`, parabolic peak wet natural period `T_phi`, `A44/Ixx`, and wave-radiation
//!    damping `zeta_rad` vs Irvine/Longo/Stern (2004) / Bekhit & Popescu (2021) Table 5 EFD.
//! 3. **Test C3 — DTMB 5415 Oblique 135 deg & Short-Crested 150 deg JONSWAP (`Fn = 0.280`)**:
//!    Coupled 3-DOF head (`180 deg`) symmetry vs oblique (`135 deg`) regular waves and 24-component
//!    short-crested (`150 deg`, Longuet-Higgins `s = 4`) JONSWAP irregular sea.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::Instant;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact};
use lam_sdf::{MeshSdfBaker, SdfBakeConfig};
use lam_hullwave::grid::{sigma_nodes_stretched, stretched_nodes};
use lam_hullwave::{
    CoupledSeakeepingConfig, HullwaveCoupledSolver, JonswapDiscretization, JonswapSeaSpec,
    TankGridSpec, TdRigidSpec, TdWaveSpec, TransomMode, extract_offset_mesh_from_brick,
    resample_two_level_brick, scale_recenter_flip_x_brick, synthesize_jonswap_td_waves,
};
use lam_rt::{Backend, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, load_json, round_dp};

const RHO: f64 = 1000.0;
const GRAV: f64 = 9.81;

fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let mut piv = k;
        for i in (k + 1)..n {
            if a[i][k].abs() > a[piv][k].abs() {
                piv = i;
            }
        }
        a.swap(k, piv);
        b.swap(k, piv);
        let d = a[k][k];
        if d.abs() < 1.0e-30 {
            return vec![f64::NAN; n];
        }
        for i in (k + 1)..n {
            let f = a[i][k] / d;
            for j in k..n {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    x
}

/// 1-harmonic least-squares fit `y(t) ≈ c0 + a*cos(w*t) + b*sin(w*t)` -> `(mean, amp, phase)`.
fn harmonic_fit(ts: &[f64], ys: &[f64], omega: f64) -> (f64, f64, f64) {
    let mut ata = vec![vec![0.0_f64; 3]; 3];
    let mut aty = vec![0.0_f64; 3];
    for (&t, &y) in ts.iter().zip(ys.iter()) {
        let (s, c) = (omega * t).sin_cos();
        let row = [1.0, c, s];
        for i in 0..3 {
            aty[i] += row[i] * y;
            for j in 0..3 {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    let coef = solve_linear(ata, aty);
    (coef[0], coef[1].hypot(coef[2]), (-coef[2]).atan2(coef[1]))
}

/// 2-harmonic least-squares DC extraction `[1, cos(w*t), sin(w*t), cos(2*w*t), sin(2*w*t)]`.
fn harmonic_dc_fit(ts: &[f64], ys: &[f64], omega: f64) -> f64 {
    let mut ata = vec![vec![0.0_f64; 5]; 5];
    let mut aty = vec![0.0_f64; 5];
    for (&t, &y) in ts.iter().zip(ys.iter()) {
        let (s1, c1) = (omega * t).sin_cos();
        let (s2, c2) = (2.0 * omega * t).sin_cos();
        let row = [1.0, c1, s1, c2, s2];
        for i in 0..5 {
            aty[i] += row[i] * y;
            for j in 0..5 {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    solve_linear(ata, aty)[0]
}

/// Piecewise-linear interpolation `np.interp(x, xp, fp)` with endpoint clamping.
fn interp_clamped(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if xp.is_empty() || fp.is_empty() {
        return 0.0;
    }
    if x <= xp[0] {
        return fp[0];
    }
    let last = xp.len() - 1;
    if x >= xp[last] {
        return fp[last];
    }
    let idx = xp.partition_point(|&v| v < x).saturating_sub(1).min(last - 1);
    let dx = (xp[idx + 1] - xp[idx]).max(1.0e-18);
    let t = ((x - xp[idx]) / dx).clamp(0.0, 1.0);
    fp[idx] + t * (fp[idx + 1] - fp[idx])
}

fn std_dev(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (vals.len() as f64);
    var.sqrt()
}

fn table_col_index(tbl: &lam_artifacts::TableArtifact, name: &str) -> Result<usize, String> {
    tbl.columns
        .iter()
        .position(|c| c == name)
        .ok_or_else(|| format!("missing table column `{name}`"))
}

fn load_scaled_cad_hull(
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

/// Fast CI smoke test exercising cosine `speed_ramp_t`, 2-harmonic `harmonic_dc_fit`,
/// `KM_T` hydrostatic roll calibration, and short-crested cos-2s (`spread_s = 4`) JONSWAP
/// 3-DOF coupling on a compact analytic Wigley hull with zero external brick dependencies.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let solver = HullwaveCoupledSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let (lpp, beam, draft, freeboard) = (2.0_f64, 0.25_f64, 0.125_f64, 0.12_f64);
    let mesh = MeshArtifact::from_tris_f64(
        "wigley_cad_smoke",
        &MeshArtifact::wigley_tris_f64(lpp, beam, draft, freeboard, 28, 12),
    );
    let baker = MeshSdfBaker::new(&rt)?;
    let (brick, _) = baker.bake_mesh(
        &mesh,
        &SdfBakeConfig {
            resolution: 32,
            sym_axis: 1,
            ..SdfBakeConfig::default()
        },
    )?;
    let hyd0 = solver.calm_water_mesh_hydrostatics(
        &mesh,
        false,
        [0.0; 3],
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0],
        RHO,
        GRAV,
    )?;
    let mass = RHO * hyd0.volume_m3;
    let lcb = hyd0.lcb_m;

    // 1. Calibrate KM_T at 2 deg heel and verify GM at 5 deg heel
    let gm_target = 0.035_f64;
    let phi_cal = 2.0_f64.to_radians();
    let q_cal = [(0.5 * phi_cal).cos(), (0.5 * phi_cal).sin(), 0.0, 0.0];
    let h_cal = solver.calm_water_mesh_hydrostatics(
        &mesh,
        false,
        [lcb, 0.0, 0.0],
        [lcb, 0.0, 0.0],
        q_cal,
        RHO,
        GRAV,
    )?;
    let km_wl = -h_cal.moment[0] / (mass * GRAV * phi_cal.sin());
    let z_g = km_wl - gm_target;
    let phi_chk = 5.0_f64.to_radians();
    let q_chk = [(0.5 * phi_chk).cos(), (0.5 * phi_chk).sin(), 0.0, 0.0];
    let h_chk = solver.calm_water_mesh_hydrostatics(
        &mesh,
        false,
        [lcb, 0.0, z_g],
        [lcb, 0.0, z_g],
        q_chk,
        RHO,
        GRAV,
    )?;
    let gm_chk = -h_chk.moment[0] / (mass * GRAV * phi_chk.sin());

    let tank = TankGridSpec {
        x: stretched_nodes(-2.4, 2.4, 0.14, (-1.1, 1.1), 1.25),
        y: stretched_nodes(-1.4, 1.4, 0.14, (-0.35, 0.35), 1.25),
        sig: sigma_nodes_stretched(9, 1.18),
        h_depth: 1.2,
        eps_scale: 0.35,
        nu_max: 6.0,
        sponge_xmin: 0.9,
        sponge_xmax: 0.9,
        sponge_ymin: 0.5,
        sponge_ymax: 0.5,
    };
    let ib = [
        mass * (0.35 * beam).powi(2),
        mass * (0.25 * lpp).powi(2),
        mass * (0.25 * lpp).powi(2),
    ];

    // 2. Cosine speed-ramp head-wave rollout (Test C1 mechanics)
    let rigid_c1 = TdRigidSpec {
        cg0: [lcb, 0.0, 0.0],
        pivot: [lcb, 0.0, 0.0],
        mass_kg: mass,
        inertia_b: ib,
        dof_mask: 4 | 16,
        pos_lim: [0.0; 3],
        ..TdRigidSpec::default()
    };
    let cfg_c1 = CoupledSeakeepingConfig {
        speed: 0.6,
        speed_ramp_t: 0.30,
        dt: 0.03,
        steps: 12,
        t_fade: 0.25,
        upwind: 1.0,
        rtol: 1.0e-6,
        max_pcg_it: 40,
        use_surface_wls: true,
        transom_mode: TransomMode::Auto,
        superpose_waves: true,
        ..CoupledSeakeepingConfig::default()
    };
    let w_head = TdWaveSpec {
        amp_m: 0.015,
        wavelength_m: 2.5,
        heading_deg: 180.0,
        phase_rad: 0.0,
    };
    let (rep_c1, tbl_c1) =
        solver.rollout(&tank, &brick, Some(&mesh), None, &rigid_c1, &[w_head], &cfg_c1)?;

    // 3. Short-crested cos-2s (spread_s = 4) JONSWAP 3-DOF rollout (Test C3 mechanics)
    let sea_sc = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: 0.04,
        tp: 1.2,
        gamma: 3.3,
        beta_deg: 150.0,
        h_depth: 1.2,
        k_comp: 12,
        w_lo_over_wp: 0.72,
        w_hi_over_wp: 1.65,
        seed: 5415,
        discretization: JonswapDiscretization::Jittered,
        spread_s: Some(4.0),
    })?;
    let headings: Vec<f64> = sea_sc.waves.iter().map(|w| w.heading_deg).collect();
    let heading_spread = headings
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        - headings.iter().copied().fold(f64::INFINITY, f64::min);
    let rigid_c3 = TdRigidSpec {
        cg0: [lcb, 0.0, z_g],
        pivot: [lcb, 0.0, z_g],
        mass_kg: mass,
        inertia_b: ib,
        dof_mask: 4 | 8 | 16,
        pos_lim: [0.0; 3],
        ..TdRigidSpec::default()
    };
    let cfg_c3 = CoupledSeakeepingConfig {
        speed: 0.6,
        dt: 0.03,
        steps: 10,
        t_fade: 0.25,
        upwind: 1.0,
        rtol: 1.0e-6,
        max_pcg_it: 40,
        use_surface_wls: true,
        transom_mode: TransomMode::Auto,
        superpose_waves: true,
        ..CoupledSeakeepingConfig::default()
    };
    let (rep_c3, _) = solver.rollout(
        &tank,
        &brick,
        Some(&mesh),
        None,
        &rigid_c3,
        &sea_sc.waves,
        &cfg_c3,
    )?;

    // 4. Verify 2-harmonic DC extraction recovers exact DC offset on non-integer-period window
    let omega_t = 5.0_f64;
    let ts_syn: Vec<f64> = (0..37).map(|i| 0.03 * (i as f64)).collect();
    let ys_syn: Vec<f64> = ts_syn
        .iter()
        .map(|&t| {
            1.75 + 2.5 * (omega_t * t).cos() - 1.2 * (omega_t * t).sin()
                + 0.8 * (2.0 * omega_t * t).cos()
                - 0.4 * (2.0 * omega_t * t).sin()
        })
        .collect();
    let dc_fit = harmonic_dc_fit(&ts_syn, &ys_syn, omega_t);

    let checks = vec![
        CheckLine::check(
            (gm_chk - gm_target).abs() / gm_target < 0.05 && hyd0.volume_m3 > 0.02,
            format!(
                "CAD seakeeping smoke KM_T calibration: V={:.4} m^3, GM_5deg={gm_chk:.4} m (target {gm_target:.3} m)",
                hyd0.volume_m3
            ),
        ),
        CheckLine::check(
            rep_c1.diagnostics.last_n_wet > 0
                && rep_c1.diagnostics.last_n_ok == rep_c1.diagnostics.last_n_wet
                && tbl_c1.rows.len() == 12
                && (dc_fit - 1.75).abs() < 1.0e-10,
            format!(
                "CAD seakeeping smoke speed-ramp & 2-harmonic DC: WLS {}/{}, dc_fit={dc_fit:.6}",
                rep_c1.diagnostics.last_n_ok, rep_c1.diagnostics.last_n_wet
            ),
        ),
        CheckLine::check(
            rep_c3.diagnostics.last_n_wet > 0
                && rep_c3.diagnostics.last_n_ok == rep_c3.diagnostics.last_n_wet
                && heading_spread > 15.0
                && rep_c3.result.rms_roll_deg.is_finite(),
            format!(
                "CAD seakeeping smoke short-crested JONSWAP (s=4): spread={heading_spread:.1} deg, WLS {}/{}",
                rep_c3.diagnostics.last_n_ok, rep_c3.diagnostics.last_n_wet
            ),
        ),
    ];

    Ok((
        backend_name,
        checks,
        json!({
            "suite": "hullwave_cad_seakeeping_smoke",
            "gm_5deg_m": round_dp(gm_chk, 4),
            "heading_spread_deg": round_dp(heading_spread, 1),
            "dc_fit": round_dp(dc_fit, 6),
        }),
    ))
}

fn parse_test_selection() -> Result<[bool; 3], String> {
    let raw = std::env::var("LAM_CAD_SEAKEEPING_ONLY").unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok([true, true, true]);
    }
    let mut sel = [false; 3];
    for tok in trimmed.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        match t {
            "1" | "c1" | "C1" | "kcs" => sel[0] = true,
            "2" | "c2" | "C2" | "roll" => sel[1] = true,
            "3" | "c3" | "C3" | "oblique" => sel[2] = true,
            other => {
                return Err(format!(
                    "unrecognized LAM_CAD_SEAKEEPING_ONLY token {other:?} (expected comma-separated 1, 2, 3 or all)"
                ));
            }
        }
    }
    if !sel.iter().any(|&v| v) {
        return Err(
            "LAM_CAD_SEAKEEPING_ONLY selected no tests (expected comma-separated 1, 2, 3 or all)"
                .to_string(),
        );
    }
    Ok(sel)
}

/// Full 3-test M8 CAD-hull seakeeping EFD validation suite (`hullwave_cad_seakeeping`):
/// - Test C1: Tokyo 2015 KCS Case 2.10 (5 wavelengths `C1..C5` + `C0` calm)
/// - Test C2: IIHR DTMB 5512 free-roll decay (`Fn = 0.138, phi0 = -10 deg`)
/// - Test C3: DTMB 5415 oblique `135 deg` & short-crested `150 deg` (`s = 4`) JONSWAP (`Fn = 0.280`)
///
/// Honors `opts.backend` unless `--bench-gpu` forces Apple Metal (matching `roll_hulme::run`).
/// For fast brick-free CI testing, call [`run_smoke`] directly.
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sel = parse_test_selection()?;
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let solver = HullwaveCoupledSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let mut checks = Vec::new();
    // On partial `LAM_CAD_SEAKEEPING_ONLY` runs, seed from existing EFD results (if present) so
    // unselected sections are preserved rather than clobbered.
    let mut out_root = if !sel.iter().all(|&v| v) {
        let seed_path = opts.json_out.clone().unwrap_or_else(|| {
            opts.repo_root
                .join("validation/results/hullwave_m8_cad_seakeeping_efd.json")
        });
        std::fs::read_to_string(&seed_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default()
    } else {
        serde_json::Map::new()
    };

    // =========================================================================
    // Test C1: Tokyo 2015 KCS Case 2.10 Real CAD Hull Head-Wave RAO & Added Resistance
    // =========================================================================
    if sel[0] {
        let kcs_json = load_json(&opts.repo_root, "validation/literature/t2015_kcs_seakeeping.json")?;
        let kcs_lit = &kcs_json["case_2_10_head_waves"];
        let lpp = 7.2786_f64;
        let force_lpp = kcs_lit["Lpp_m"].as_f64().ok_or("missing KCS Lpp_m")?;
        let scale_vs_force = lpp / force_lpp;
        let bwl = kcs_lit["Bwl_m"].as_f64().ok_or("missing KCS Bwl_m")? * scale_vs_force;
        let s_force_scaled = kcs_lit["wetted_surface_m2"]
            .as_f64()
            .ok_or("missing KCS wetted_surface_m2")?
            * scale_vs_force
            * scale_vs_force;
        let fn_kcs = 0.261_f64;
        let u_kcs = fn_kcs * (GRAV * lpp).sqrt();

        let (kcs_raw_brick, kcs_mesh) = load_scaled_cad_hull(opts, "kcs", 1.0, 80, 24)?;
        // Resample the flipped `h = 0.010 m` KCS CAD brick to `h_fine = 0.030 m, coarse_factor = 4`
        // (matching `load_kcs_cad_hull`'s brick spacing) so the quadratic B-spline bridges the
        // ~3 mm air gap under KCS's flat cruiser-stern overhang without pinching the sigma-grid.
        let kcs_brick = resample_two_level_brick(&kcs_raw_brick, 0.030, 4)?;
        let hyd0 = solver.calm_water_mesh_hydrostatics(
            &kcs_mesh,
            false,
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            RHO,
            GRAV,
        )?;
        let v0 = hyd0.volume_m3;
        let lcb = hyd0.lcb_m;
        let mass = RHO * v0;
        let kyy = 0.252 * lpp;
        let ib = [
            mass * (0.35 * bwl).powi(2),
            mass * kyy * kyy,
            mass * kyy * kyy,
        ];
        let q_dyn = 0.5 * RHO * u_kcs * u_kcs * s_force_scaled;

        let h_tank = 0.65 * lpp;
        let tank_kcs = TankGridSpec {
            x: stretched_nodes(
                -2.20 * lpp,
                2.00 * lpp,
                0.025 * lpp,
                (-0.62 * lpp, 0.62 * lpp),
                1.15,
            ),
            y: stretched_nodes(
                -1.15 * lpp,
                1.15 * lpp,
                0.025 * lpp,
                (-0.22 * lpp, 0.22 * lpp),
                1.15,
            ),
            sig: sigma_nodes_stretched(19, 1.16),
            h_depth: h_tank,
            eps_scale: 0.35,
            nu_max: 10.0,
            sponge_xmin: 1.15 * lpp,
            sponge_xmax: 1.15 * lpp,
            sponge_ymin: 0.60 * lpp,
            sponge_ymax: 0.60 * lpp,
        };

        let cases_arr = kcs_lit["cases"]
            .as_array()
            .ok_or("missing KCS cases array")?;
        let ct_calm_efd = cases_arr[0]["CT_0th_e3"]
            .as_f64()
            .ok_or("missing KCS C0 CT_0th_e3")?
            * 1.0e-3;
        let t_ramp = 1.50_f64;
        let ak_cap = 0.020_f64;
        let amp_cap = 0.035_f64;
        let dt_base = 0.028_f64;

        struct KcsSpec<'a> {
            c: &'a Value,
            lam_l: f64,
            lam: f64,
            k_w: f64,
            amp: f64,
            ak_sim: f64,
            omega_e: f64,
            te: f64,
            dt: f64,
            t_end: f64,
        }
        let mut specs = Vec::new();
        let mut t_calm_max = 0.0_f64;
        for c in cases_arr {
            if c["condition"].as_str() != Some("head_wave") {
                continue;
            }
            let lam_l = c["lambda_over_Lpp"].as_f64().ok_or("missing lambda_over_Lpp")?;
            let lam = lam_l * lpp;
            let k_w = 2.0 * PI / lam;
            let amp = (ak_cap / k_w).min(amp_cap);
            let ak_sim = amp * k_w;
            let omega = (GRAV * k_w * (k_w * h_tank).tanh()).sqrt();
            let omega_e = omega + k_w * u_kcs;
            let te = 2.0 * PI / omega_e;
            let t_end = t_ramp.max(1.5 * te) + 4.5 * te;
            let dt = dt_base.min(te / 34.0);
            t_calm_max = t_calm_max.max(t_end);
            specs.push(KcsSpec {
                c,
                lam_l,
                lam,
                k_w,
                amp,
                ak_sim,
                omega_e,
                te,
                dt,
                t_end,
            });
        }

        let rigid_kcs = TdRigidSpec {
            cg0: [lcb, 0.0, 0.0],
            pivot: [lcb, 0.0, 0.0],
            mass_kg: mass,
            inertia_b: ib,
            dof_mask: 4 | 16, // free heave + pitch
            pos_lim: [0.0; 3],
            ..TdRigidSpec::default()
        };

        // Run C0 calm baseline over [0, t_calm_max]
        let n_c0 = (t_calm_max / dt_base).ceil() as usize;
        let cfg_c0 = CoupledSeakeepingConfig {
            speed: u_kcs,
            speed_ramp_t: t_ramp,
            dt: dt_base,
            steps: n_c0,
            upwind: 1.0,
            rtol: 1.0e-7,
            max_pcg_it: 60,
            use_surface_wls: true,
            transom_mode: TransomMode::Auto,
            transom_nx_thresh: 0.85,
            superpose_waves: false,
            vertical_eddy_damping: true,
            overhang_cavity_guard: true,
            ..CoupledSeakeepingConfig::default()
        };
        let t0_c0 = Instant::now();
        let mut c0_t = Vec::with_capacity(n_c0);
        let mut c0_rx = Vec::with_capacity(n_c0);
        let (rep_c0, tbl_c0) = solver.rollout_with_observer(
            &tank_kcs,
            &kcs_brick,
            Some(&kcs_mesh),
            None,
            &rigid_kcs,
            &[],
            &cfg_c0,
            |snap| {
                c0_t.push(snap.t_end);
                c0_rx.push(-snap.f_hydro[0]);
            },
        )?;
        let c0_wall = t0_c0.elapsed().as_secs_f64();
        let idx_z0 = table_col_index(&tbl_c0, "z_m")?;
        let idx_p0 = table_col_index(&tbl_c0, "pitch_deg")?;
        let c0_z: Vec<f64> = tbl_c0.rows.iter().map(|r| r[idx_z0]).collect();
        let c0_th: Vec<f64> = tbl_c0.rows.iter().map(|r| r[idx_p0].to_radians()).collect();

        let (mut sum_rx_tail, mut sum_z_tail, mut sum_th_tail, mut cnt_tail) =
            (0.0, 0.0, 0.0, 0usize);
        for i in 0..c0_t.len() {
            if c0_t[i] >= t_calm_max - 3.5 {
                sum_rx_tail += c0_rx[i];
                sum_z_tail += c0_z[i];
                sum_th_tail += c0_th[i];
                cnt_tail += 1;
            }
        }
        let inv_tail = 1.0 / (cnt_tail.max(1) as f64);
        let rx_calm_tail = sum_rx_tail * inv_tail;
        let z_calm_lpp = (sum_z_tail * inv_tail) / lpp;
        let th_calm_deg = -(sum_th_tail * inv_tail).to_degrees();
        let c0_wls_ok = rep_c0.diagnostics.last_n_wet > 0
            && rep_c0.diagnostics.last_n_ok == rep_c0.diagnostics.last_n_wet;
        checks.push(CheckLine::check(
            c0_wls_ok && rx_calm_tail.is_finite(),
            format!(
                "KCS C0 calm ({c0_wall:.1}s, WLS {}/{}, dry={:.2}): R_calm={rx_calm_tail:.1}N (Cw={:.3}e-3), sink/L={z_calm_lpp:+.5}, trim={th_calm_deg:+.3} deg",
                rep_c0.diagnostics.last_n_ok,
                rep_c0.diagnostics.last_n_wet,
                rep_c0.diagnostics.last_dry_frac,
                rx_calm_tail / q_dyn * 1.0e3
            ),
        ));

        let mut rows_json = Vec::new();
        let mut by_case: BTreeMap<String, (f64, f64, f64, f64, f64)> = BTreeMap::new();
        let mut all_wls_ok = c0_wls_ok;

        for sp in &specs {
            let cname = sp.c["case"].as_str().ok_or("missing case name")?.to_string();
            let n_steps = (sp.t_end / sp.dt).ceil() as usize;
            let wave = TdWaveSpec {
                amp_m: sp.amp,
                wavelength_m: sp.lam,
                heading_deg: 180.0,
                phase_rad: 0.0,
            };
            let cfg_w = CoupledSeakeepingConfig {
                speed: u_kcs,
                speed_ramp_t: t_ramp,
                dt: sp.dt,
                steps: n_steps,
                t_fade: 1.5 * sp.te,
                upwind: 1.0,
                rtol: 1.0e-7,
                max_pcg_it: 60,
                use_surface_wls: true,
                transom_mode: TransomMode::Auto,
                transom_nx_thresh: 0.85,
                superpose_waves: true,
                vertical_eddy_damping: true,
                overhang_cavity_guard: true,
                ..CoupledSeakeepingConfig::default()
            };
            let t0_w = Instant::now();
            let mut wt = Vec::with_capacity(n_steps);
            let mut wrx = Vec::with_capacity(n_steps);
            let (rep_w, tbl_w) = solver.rollout_with_observer(
                &tank_kcs,
                &kcs_brick,
                Some(&kcs_mesh),
                None,
                &rigid_kcs,
                &[wave],
                &cfg_w,
                |snap| {
                    wt.push(snap.t_end);
                    wrx.push(-snap.f_hydro[0]);
                },
            )?;
            let wall_w = t0_w.elapsed().as_secs_f64();
            let idx_zw = table_col_index(&tbl_w, "z_m")?;
            let idx_pw = table_col_index(&tbl_w, "pitch_deg")?;

            let wls_ok_w = rep_w.diagnostics.last_n_wet > 0
                && rep_w.diagnostics.last_n_ok == rep_w.diagnostics.last_n_wet;
            all_wls_ok &= wls_ok_w;

            let t_w0 = sp.t_end - 2.0 * sp.te;
            let t_w1 = sp.t_end;
            let (mut tw, mut z_rel, mut th_rel, mut rx_rel) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for i in 0..wt.len() {
                if wt[i] >= t_w0 && wt[i] <= t_w1 {
                    let t = wt[i];
                    tw.push(t);
                    z_rel.push(tbl_w.rows[i][idx_zw] - interp_clamped(t, &c0_t, &c0_z));
                    th_rel.push(
                        tbl_w.rows[i][idx_pw].to_radians() - interp_clamped(t, &c0_t, &c0_th),
                    );
                    rx_rel.push(wrx[i] - interp_clamped(t, &c0_t, &c0_rx));
                }
            }
            let (_, z_amp, _) = harmonic_fit(&tw, &z_rel, sp.omega_e);
            let (_, th_amp, _) = harmonic_fit(&tw, &th_rel, sp.omega_e);
            let r_aw = harmonic_dc_fit(&tw, &rx_rel, sp.omega_e);
            let sigma_aw = r_aw / (RHO * GRAV * sp.amp * sp.amp * bwl * bwl / lpp);
            let ak_efd = sp.c["Ak"].as_f64().ok_or("missing KCS Ak")?;
            let dcw_e3 = ((r_aw * (ak_efd / sp.ak_sim).powi(2)) / q_dyn) * 1.0e3;

            let rao_h = z_amp / sp.amp;
            let rao_p = th_amp / (sp.k_w * sp.amp);
            let efd_h = sp.c["efd_time_history_summary"]["heave"]["amp_1st"]
                .as_f64()
                .ok_or("missing KCS efd heave")?;
            let efd_p = sp.c["efd_time_history_summary"]["pitch"]["amp_1st"]
                .as_f64()
                .ok_or("missing KCS efd pitch")?;
            let efd_dcw_e3 = (sp.c["efd_time_history_summary"]["ct"]["mean_0th"]
                .as_f64()
                .ok_or("missing KCS efd ct")?
                - ct_calm_efd)
                * 1.0e3;
            let efd_raw = (efd_dcw_e3 * 1.0e-3) * q_dyn;
            let efd_amp = ak_efd / sp.k_w;
            let efd_sigma_aw = efd_raw / (RHO * GRAV * efd_amp * efd_amp * bwl * bwl / lpp);
            let err_h = (rao_h - efd_h) / efd_h.max(1.0e-9) * 100.0;
            let err_p = (rao_p - efd_p) / efd_p.max(1.0e-9) * 100.0;

            by_case.insert(cname.clone(), (rao_h, rao_p, err_h, sigma_aw, dcw_e3));
            rows_json.push(json!({
                "case": cname,
                "lambda_over_Lpp": sp.lam_l,
                "A_mm": sp.amp * 1.0e3,
                "Ak_efd": ak_efd,
                "Ak_sim": sp.ak_sim,
                "Te_s": sp.te,
                "rao_heave": rao_h,
                "efd_heave": efd_h,
                "err_heave_pct": err_h,
                "rao_pitch": rao_p,
                "efd_pitch": efd_p,
                "err_pitch_pct": err_p,
                "dCT_e3": dcw_e3,
                "efd_dCT_e3": efd_dcw_e3,
                "sigma_aw": sigma_aw,
                "efd_sigma_aw": efd_sigma_aw,
                "wls_ok": rep_w.diagnostics.last_n_ok,
                "wls_wet": rep_w.diagnostics.last_n_wet,
                "wall_s": wall_w,
            }));
        }

        let c1 = *by_case.get("C1").ok_or("missing KCS Case 2.10 C1 result")?;
        let c2 = *by_case.get("C2").ok_or("missing KCS Case 2.10 C2 result")?;
        let c3 = *by_case.get("C3").ok_or("missing KCS Case 2.10 C3 result")?;
        let c4 = *by_case.get("C4").ok_or("missing KCS Case 2.10 C4 result")?;
        let c5 = *by_case.get("C5").ok_or("missing KCS Case 2.10 C5 result")?;
        let c1_ok = all_wls_ok
            && c1.0 < 0.35
            && c1.1 < 0.25
            && c2.0 < 0.50
            && c2.1 < 0.35
            && c3.0 > 0.70
            && c4.1 > 0.75
            && c5.2.abs() < 15.0
            && c5.1 > 0.85
            && c3.3 > 2.0
            && c3.4 > 1.0;
        checks.push(CheckLine::check(
            c1_ok,
            format!(
                "Test C1 KCS Case 2.10: C1(z={:.3},th={:.3}) C2(z={:.3},th={:.3}) C3(z={:.3},sig_aw={:.2},dCT={:+.2}) C4(th={:.3}) C5(z_err={:+.1}%,th={:.3})",
                c1.0, c1.1, c2.0, c2.1, c3.0, c3.3, c3.4, c4.1, c5.2, c5.1
            ),
        ));

        out_root.insert(
            "test_c1_kcs_case_2_10".to_string(),
            json!({
                "Lpp_m": lpp,
                "Fn": fn_kcs,
                "U_ms": u_kcs,
                "V0_m3": v0,
                "LCB_m": lcb,
                "S_force_scaled_m2": s_force_scaled,
                "amp_cap_m": amp_cap,
                "calm_R_N": rx_calm_tail,
                "calm_Cw_e3": rx_calm_tail / q_dyn * 1.0e3,
                "calm_sink_over_Lpp": z_calm_lpp,
                "calm_trim_deg": th_calm_deg,
                "cases": rows_json,
            }),
        );
    }

    // Shared DTMB 5512 / 5415 CAD hull (`Lpp = 3.048 m`) for Tests C2 & C3
    if sel[1] || sel[2] {
        let dtmb_json =
            load_json(&opts.repo_root, "validation/literature/dtmb5415_roll_decay_pmm.json")?;
        let dtmb_lit = &dtmb_json["dtmb5512_iihr_roll_decay_bilge_keels"];
        let lpp = dtmb_lit["Lpp_m"].as_f64().ok_or("missing DTMB Lpp_m")?;
        let gm_efd = dtmb_lit["GM_m"].as_f64().ok_or("missing DTMB GM_m")?;
        let k_xx = dtmb_lit["k_xx_m"].as_f64().ok_or("missing DTMB k_xx_m")?;
        let scale = lpp / 5.719_f64;

        let (dtmb_brick, dtmb_mesh) = load_scaled_cad_hull(opts, "dtmb5415", scale, 60, 16)?;
        let hyd0 = solver.calm_water_mesh_hydrostatics(
            &dtmb_mesh,
            false,
            [0.0; 3],
            [0.0; 3],
            [1.0, 0.0, 0.0, 0.0],
            RHO,
            GRAV,
        )?;
        let v0 = hyd0.volume_m3;
        let lcb = hyd0.lcb_m;
        let mass = RHO * v0;

        let phi_cal = 2.0_f64.to_radians();
        let q_cal = [(0.5 * phi_cal).cos(), (0.5 * phi_cal).sin(), 0.0, 0.0];
        let h_cal = solver.calm_water_mesh_hydrostatics(
            &dtmb_mesh,
            false,
            [lcb, 0.0, 0.0],
            [lcb, 0.0, 0.0],
            q_cal,
            RHO,
            GRAV,
        )?;
        let km_above_wl = -h_cal.moment[0] / (mass * GRAV * phi_cal.sin());
        let z_g = km_above_wl - gm_efd;
        let phi_chk = 5.0_f64.to_radians();
        let q_chk = [(0.5 * phi_chk).cos(), (0.5 * phi_chk).sin(), 0.0, 0.0];
        let h_chk = solver.calm_water_mesh_hydrostatics(
            &dtmb_mesh,
            false,
            [lcb, 0.0, z_g],
            [lcb, 0.0, z_g],
            q_chk,
            RHO,
            GRAV,
        )?;
        let gm_chk = -h_chk.moment[0] / (mass * GRAV * phi_chk.sin());
        let ib = [
            mass * k_xx * k_xx,
            mass * (0.25 * lpp).powi(2),
            mass * (0.25 * lpp).powi(2),
        ];

        // =====================================================================
        // Test C2: IIHR DTMB 5512 / 5415 Free-Roll Decay (`Fn = 0.138, phi0 = -10 deg`)
        // =====================================================================
        if sel[1] {
            let fn_c2 = dtmb_lit["Fr"].as_f64().ok_or("missing DTMB Fr")?;
            let u_c2 = fn_c2 * (GRAV * lpp).sqrt();
            let t_phi_efd = dtmb_lit["T_phi_wet_table5_mean_s"]
                .as_f64()
                .ok_or("missing T_phi_wet_table5_mean_s")?;
            let t_phi_dry = 2.0 * PI * k_xx / (GRAV * gm_efd).sqrt();

            let tank_c2 = TankGridSpec {
                x: stretched_nodes(
                    -1.45 * lpp,
                    1.45 * lpp,
                    0.030 * lpp,
                    (-0.60 * lpp, 0.60 * lpp),
                    1.12,
                ),
                y: stretched_nodes(
                    -1.20 * lpp,
                    1.20 * lpp,
                    0.025 * lpp,
                    (-0.22 * lpp, 0.22 * lpp),
                    1.12,
                ),
                sig: sigma_nodes_stretched(19, 1.16),
                h_depth: 1.60,
                eps_scale: 0.35,
                nu_max: 8.0,
                sponge_xmin: 0.55 * lpp,
                sponge_xmax: 0.55 * lpp,
                sponge_ymin: 0.45 * lpp,
                sponge_ymax: 0.45 * lpp,
            };
            let dt = 0.025_f64;
            let n_steps = (7.50 / dt).ceil() as usize;
            let rigid_c2 = TdRigidSpec {
                cg0: [lcb, 0.0, z_g],
                pivot: [lcb, 0.0, z_g],
                rpy0_rad: [(-10.0_f64).to_radians(), 0.0, 0.0],
                mass_kg: mass,
                inertia_b: ib,
                dof_mask: 4 | 8 | 16,
                pos_lim: [0.0; 3],
                ..TdRigidSpec::default()
            };
            let cfg_c2 = CoupledSeakeepingConfig {
                speed: u_c2,
                dt,
                steps: n_steps,
                upwind: 1.0,
                rtol: 1.0e-7,
                max_pcg_it: 40,
                use_surface_wls: true,
                transom_mode: TransomMode::Auto,
                superpose_waves: false,
                ..CoupledSeakeepingConfig::default()
            };
            let t0_c2 = Instant::now();
            let (rep_c2, tbl_c2) = solver.rollout(
                &tank_c2,
                &dtmb_brick,
                Some(&dtmb_mesh),
                None,
                &rigid_c2,
                &[],
                &cfg_c2,
            )?;
            let wall_c2 = t0_c2.elapsed().as_secs_f64();
            let idx_t = table_col_index(&tbl_c2, "t_s")?;
            let idx_r = table_col_index(&tbl_c2, "roll_deg")?;
            let mut ts = Vec::with_capacity(n_steps + 1);
            let mut phis = Vec::with_capacity(n_steps + 1);
            ts.push(0.0);
            phis.push(-10.0);
            for r in &tbl_c2.rows {
                ts.push(r[idx_t]);
                phis.push(r[idx_r]);
            }

            let mut peaks_t = vec![0.0_f64];
            let mut peaks_phi = vec![phis[0]];
            for i in 2..phis.len().saturating_sub(1) {
                let is_hi = phis[i] > phis[i - 1] && phis[i] >= phis[i + 1] && phis[i] > 1.0;
                let is_lo = phis[i] < phis[i - 1] && phis[i] <= phis[i + 1] && phis[i] < -1.0;
                if is_hi || is_lo {
                    let (y0, y1, y2) = (phis[i - 1], phis[i], phis[i + 1]);
                    let denom = y0 - 2.0 * y1 + y2;
                    let d_i = if denom.abs() > 1.0e-12 {
                        0.5 * (y0 - y2) / denom
                    } else {
                        0.0
                    };
                    peaks_t.push(ts[i] + d_i * dt);
                    peaks_phi.push(y1 - 0.25 * (y0 - y2) * d_i);
                }
            }
            let full_periods: Vec<f64> = (0..peaks_t.len().saturating_sub(2))
                .map(|k| peaks_t[k + 2] - peaks_t[k])
                .collect();
            let t_phi_sim = if full_periods.is_empty() {
                f64::NAN
            } else {
                full_periods.iter().sum::<f64>() / (full_periods.len() as f64)
            };
            let t_err_pct = (t_phi_sim - t_phi_efd) / t_phi_efd * 100.0;
            let amps: Vec<f64> = peaks_phi.iter().map(|p| p.abs()).collect();
            let n_half = amps.len().saturating_sub(1);
            let zeta_rad = if n_half >= 2 && *amps.last().unwrap_or(&0.0) > 0.1 {
                (amps[0] / *amps.last().unwrap()).ln() / (PI * (n_half as f64))
            } else {
                0.0
            };
            let a44_ratio = (t_phi_sim / t_phi_dry).powi(2) - 1.0;
            let wls_ok = rep_c2.diagnostics.last_n_wet > 0
                && rep_c2.diagnostics.last_n_ok == rep_c2.diagnostics.last_n_wet;
            let hyd_ok = (v0 - 0.083).abs() / 0.083 < 0.04 && (gm_chk - gm_efd).abs() / gm_efd < 0.03;
            let c2_ok = hyd_ok
                && wls_ok
                && full_periods.len() >= 3
                && t_err_pct.abs() < 6.0
                && t_phi_sim > t_phi_dry * 1.04
                && *amps.last().unwrap_or(&10.0) < amps[0] * 0.92
                && zeta_rad > 0.002;
            checks.push(CheckLine::check(
                c2_ok,
                format!(
                    "Test C2 DTMB 5512 roll decay ({wall_c2:.1}s, WLS {}/{}): V={v0:.4}, GM={gm_chk:.4}, T_phi={t_phi_sim:.4}s (EFD {t_phi_efd:.4}s, {t_err_pct:+.2}%), A44/Ixx={a44_ratio:.3}, zeta_rad={:.2}%",
                    rep_c2.diagnostics.last_n_ok,
                    rep_c2.diagnostics.last_n_wet,
                    zeta_rad * 100.0
                ),
            ));
            out_root.insert(
                "test_c2_dtmb5415_roll_decay".to_string(),
                json!({
                    "Lpp_m": lpp,
                    "Fn": fn_c2,
                    "U_ms": u_c2,
                    "GM_m": gm_chk,
                    "zG_m": z_g,
                    "T_phi_sim_s": t_phi_sim,
                    "T_phi_efd_s": t_phi_efd,
                    "T_phi_dry_s": t_phi_dry,
                    "T_phi_err_pct": t_err_pct,
                    "A44_over_Ixx": a44_ratio,
                    "zeta_rad": zeta_rad,
                    "peaks_t_s": peaks_t,
                    "peaks_phi_deg": peaks_phi,
                    "wls_ok": rep_c2.diagnostics.last_n_ok,
                    "wls_wet": rep_c2.diagnostics.last_n_wet,
                    "wall_s": wall_c2,
                }),
            );
        }

        // =====================================================================
        // Test C3: DTMB 5415 Oblique 135 deg & Short-Crested 150 deg JONSWAP (`Fn = 0.280`)
        // =====================================================================
        if sel[2] {
            let fn_c3 = 0.280_f64;
            let u_c3 = fn_c3 * (GRAV * lpp).sqrt();
            let h_tank = 2.00_f64;
            let tank_c3 = TankGridSpec {
                x: stretched_nodes(
                    -1.55 * lpp,
                    1.55 * lpp,
                    0.032 * lpp,
                    (-0.60 * lpp, 0.60 * lpp),
                    1.12,
                ),
                y: stretched_nodes(
                    -1.10 * lpp,
                    1.10 * lpp,
                    0.028 * lpp,
                    (-0.22 * lpp, 0.22 * lpp),
                    1.12,
                ),
                sig: sigma_nodes_stretched(19, 1.16),
                h_depth: h_tank,
                eps_scale: 0.35,
                nu_max: 8.0,
                sponge_xmin: 0.60 * lpp,
                sponge_xmax: 0.60 * lpp,
                sponge_ymin: 0.40 * lpp,
                sponge_ymax: 0.40 * lpp,
            };
            let lam = 1.25 * lpp;
            let k_w = 2.0 * PI / lam;
            let amp = 0.030_f64;
            let omega = (GRAV * k_w * (k_w * h_tank).tanh()).sqrt();
            let rigid_c3 = TdRigidSpec {
                cg0: [lcb, 0.0, z_g],
                pivot: [lcb, 0.0, z_g],
                mass_kg: mass,
                inertia_b: ib,
                dof_mask: 4 | 8 | 16,
                pos_lim: [0.0; 3],
                ..TdRigidSpec::default()
            };

            let run_regular = |beta_deg: f64| -> Result<(Value, bool, f64, f64), String> {
                let beta = beta_deg.to_radians();
                let omega_e = (omega - k_w * u_c3 * beta.cos()).abs();
                let te = 2.0 * PI / omega_e;
                let dt = 0.025_f64.min(te / 34.0);
                let t_end = 5.5 * te;
                let n_steps = (t_end / dt).ceil() as usize;
                let wave = TdWaveSpec {
                    amp_m: amp,
                    wavelength_m: lam,
                    heading_deg: beta_deg,
                    phase_rad: 0.0,
                };
                let cfg = CoupledSeakeepingConfig {
                    speed: u_c3,
                    dt,
                    steps: n_steps,
                    t_fade: 1.2 * te,
                    upwind: 1.0,
                    rtol: 1.0e-7,
                    max_pcg_it: 40,
                    use_surface_wls: true,
                    transom_mode: TransomMode::Auto,
                    superpose_waves: true,
                    ..CoupledSeakeepingConfig::default()
                };
                let t0 = Instant::now();
                let (rep, tbl) = solver.rollout(
                    &tank_c3,
                    &dtmb_brick,
                    Some(&dtmb_mesh),
                    None,
                    &rigid_c3,
                    &[wave],
                    &cfg,
                )?;
                let wall = t0.elapsed().as_secs_f64();
                let idx_t = table_col_index(&tbl, "t_s")?;
                let idx_z = table_col_index(&tbl, "z_m")?;
                let idx_r = table_col_index(&tbl, "roll_deg")?;
                let idx_p = table_col_index(&tbl, "pitch_deg")?;
                let (mut tw, mut zw, mut rw, mut pw) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let mut roll_max_deg = 0.0_f64;
                for row in &tbl.rows {
                    let r_deg = row[idx_r];
                    roll_max_deg = roll_max_deg.max(r_deg.abs());
                    if row[idx_t] >= t_end - 2.2 * te {
                        tw.push(row[idx_t]);
                        zw.push(row[idx_z] - z_g);
                        rw.push(r_deg.to_radians());
                        pw.push(row[idx_p].to_radians());
                    }
                }
                let (_, za, _) = harmonic_fit(&tw, &zw, omega_e);
                let (_, ra, _) = harmonic_fit(&tw, &rw, omega_e);
                let (_, pa, _) = harmonic_fit(&tw, &pw, omega_e);
                let roll_amp_deg = ra.to_degrees();
                let wls_ok = rep.diagnostics.last_n_wet > 0
                    && rep.diagnostics.last_n_ok == rep.diagnostics.last_n_wet;
                let v = json!({
                    "beta_deg": beta_deg,
                    "Te_s": te,
                    "heave_rao": za / amp,
                    "pitch_rao": pa / (k_w * amp),
                    "roll_amp_deg": roll_amp_deg,
                    "roll_max_deg": roll_max_deg,
                    "wls_ok": rep.diagnostics.last_n_ok,
                    "wls_wet": rep.diagnostics.last_n_wet,
                    "wall_s": wall,
                });
                Ok((v, wls_ok, roll_amp_deg, roll_max_deg))
            };

            let (r180_v, r180_wls, _, r180_max) = run_regular(180.0)?;
            let (r135_v, r135_wls, r135_amp, _) = run_regular(135.0)?;

            // Short-crested 24-component 150 deg (s = 4) JONSWAP sea
            let (hs_j, tp_j) = (0.055_f64, 1.55_f64);
            let sea = synthesize_jonswap_td_waves(&JonswapSeaSpec {
                hs: hs_j,
                tp: tp_j,
                gamma: 3.3,
                beta_deg: 150.0,
                h_depth: h_tank,
                k_comp: 24,
                w_lo_over_wp: 0.72,
                w_hi_over_wp: 1.65,
                seed: 5415,
                discretization: JonswapDiscretization::Jittered,
                spread_s: Some(4.0),
            })?;
            let dt_j = 0.025_f64;
            let n_j = 260usize;
            let cfg_j = CoupledSeakeepingConfig {
                speed: u_c3,
                dt: dt_j,
                steps: n_j,
                t_fade: 1.2,
                upwind: 1.0,
                rtol: 1.0e-7,
                max_pcg_it: 40,
                use_surface_wls: true,
                transom_mode: TransomMode::Auto,
                superpose_waves: true,
                ..CoupledSeakeepingConfig::default()
            };
            let t0_j = Instant::now();
            let (rep_j, tbl_j) = solver.rollout(
                &tank_c3,
                &dtmb_brick,
                Some(&dtmb_mesh),
                None,
                &rigid_c3,
                &sea.waves,
                &cfg_j,
            )?;
            let wall_j = t0_j.elapsed().as_secs_f64();
            let idx_zj = table_col_index(&tbl_j, "z_m")?;
            let idx_rj = table_col_index(&tbl_j, "roll_deg")?;
            let idx_pj = table_col_index(&tbl_j, "pitch_deg")?;
            let start_j = n_j / 4;
            let zs_j: Vec<f64> = tbl_j.rows[start_j..].iter().map(|r| r[idx_zj] - z_g).collect();
            let rs_j: Vec<f64> = tbl_j.rows[start_j..].iter().map(|r| r[idx_rj]).collect();
            let ps_j: Vec<f64> = tbl_j.rows[start_j..].iter().map(|r| r[idx_pj]).collect();
            let hs_z_mm = 4.0 * std_dev(&zs_j) * 1.0e3;
            let hs_roll_deg = 4.0 * std_dev(&rs_j);
            let hs_pitch_deg = 4.0 * std_dev(&ps_j);
            let j_wls_ok = rep_j.diagnostics.last_n_wet > 0
                && rep_j.diagnostics.last_n_ok == rep_j.diagnostics.last_n_wet;

            let c3_ok = r180_wls
                && r135_wls
                && j_wls_ok
                && r180_max < 0.05
                && r135_amp > 1.5
                && hs_z_mm > 15.0
                && hs_roll_deg > 1.5
                && hs_pitch_deg > 0.8;
            checks.push(CheckLine::check(
                c3_ok,
                format!(
                    "Test C3 DTMB 5415 oblique & short-crested JONSWAP: 180deg |phi|_max={r180_max:.4} deg, 135deg phi_amp={r135_amp:.2} deg, 150deg s=4 Hs_z={hs_z_mm:.1}mm Hs_roll={hs_roll_deg:.2}deg Hs_pitch={hs_pitch_deg:.2}deg"
                ),
            ));

            out_root.insert(
                "test_c3_dtmb5415_oblique_and_jonswap".to_string(),
                json!({
                    "Lpp_m": lpp,
                    "Fn": fn_c3,
                    "U_ms": u_c3,
                    "regular_180": r180_v,
                    "regular_135": r135_v,
                    "short_crested_150_jonswap": {
                        "Hs_wave_mm": hs_j * 1.0e3,
                        "Tp_s": tp_j,
                        "spread_s": 4.0,
                        "Hs_z_mm": hs_z_mm,
                        "Hs_roll_deg": hs_roll_deg,
                        "Hs_pitch_deg": hs_pitch_deg,
                        "wls_ok": rep_j.diagnostics.last_n_ok,
                        "wls_wet": rep_j.diagnostics.last_n_wet,
                        "wall_s": wall_j,
                    },
                }),
            );
        }
    }

    Ok((backend_name, checks, Value::Object(out_root)))
}
