//! Native Rust Milestone 4 Direct Steady Nonlinear Wave Drag Validation Suite (`hullwave_steady`,
//! replacing `scripts/validate_hullwave_steady.py`):
//!
//! Runs directly on `lam_hullwave::HullwaveForwardSolver` (5-level GMG + exact discrete FV Kelvin
//! DtN preconditioner + Anderson acceleration):
//! - **Test 4.1:** Exact flat-tank Kelvin preconditioner identity check `||P(J v) - v|| / ||v|| < 2e-3`
//! - **Optional (`LAM_HW_STEADY_SWEEP=1`):**
//!   - **Test 4.2:** Free heave+pitch Wigley (`Fn = 0.30`, 40 mm) direct steady equilibrium
//!   - **Test 4.3:** Kajitani (1983) 6-speed captive Wigley steady sweep (`Fn = 0.250..0.408`, 40 mm)

use lam_artifacts::SdfBrickArtifact;
use lam_hullwave::grid::{sigma_nodes_stretched, stretched_nodes};
use lam_hullwave::{
    ForwardSteadyConfig, HullPoseSpec, HullwaveForwardSolver, SteadyWaveConfig, TankGridSpec,
    bake_offset_hull_brick, build_wigley_grid_face_aligned,
};
use lam_rt::{Backend, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, trapz};

const GRAV: f64 = 9.81;
const RHO: f64 = 1000.0;

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e3779b97f4a7c15))
    }
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn next_unit(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

fn smooth4(a: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let mut b = a.to_vec();
    let mut tmp = vec![0.0_f64; nx * ny];
    for _ in 0..4 {
        tmp.copy_from_slice(&b);
        for ix in 1..(nx - 1) {
            for iy in 0..ny {
                tmp[ix * ny + iy] =
                    0.25 * (b[(ix - 1) * ny + iy] + 2.0 * b[ix * ny + iy] + b[(ix + 1) * ny + iy]);
            }
        }
        b.copy_from_slice(&tmp);
        for ix in 0..nx {
            for iy in 1..(ny - 1) {
                b[ix * ny + iy] =
                    0.25 * (tmp[ix * ny + (iy - 1)] + 2.0 * tmp[ix * ny + iy] + tmp[ix * ny + (iy + 1)]);
            }
        }
    }
    b
}

fn bake_dummy_far_brick() -> Result<SdfBrickArtifact, String> {
    let xs = [-0.1, 0.0, 0.1];
    let zs = [100.0, 100.1, 100.2];
    let mut hb = vec![0.05_f64; 9];
    for k in 0..3 {
        hb[k] = 0.0;
        hb[6 + k] = 0.0;
    }
    bake_offset_hull_brick(&xs, &zs, &hb, 0.05, 2)
}

fn bake_wigley_brick(fine_spacing: f64) -> Result<SdfBrickArtifact, String> {
    let (l, b, t, f) = (2.0_f64, 0.2_f64, 0.125_f64, 0.1_f64);
    let xs: Vec<f64> = (0..=80).map(|i| -0.5 * l + l * (i as f64) / 80.0).collect();
    let mut zs: Vec<f64> = (0..=24).map(|k| -t + t * (k as f64) / 24.0).collect();
    for k in 1..=8 {
        zs.push(f * (k as f64) / 8.0);
    }
    let mut hb = vec![0.0_f64; xs.len() * zs.len()];
    for (i, &xv) in xs.iter().enumerate() {
        let xi = 2.0 * xv / l;
        let fx = (1.0 - xi * xi).max(0.0);
        for (k, &zv) in zs.iter().enumerate() {
            let zt = zv.min(0.0) / t;
            let fz = (1.0 - zt * zt).max(0.0);
            hb[i * zs.len() + k] = 0.5 * b * fx * fz;
        }
    }
    bake_offset_hull_brick(&xs, &zs, &hb, fine_spacing, 4)
}

fn wigley_wetted_area(l: f64, b: f64, t: f64) -> f64 {
    let nx = 201usize;
    let nz = 101usize;
    let xs: Vec<f64> = (0..nx).map(|i| -0.5 * l + l * (i as f64) / ((nx - 1) as f64)).collect();
    let zs: Vec<f64> = (0..nz).map(|j| -t + t * (j as f64) / ((nz - 1) as f64)).collect();
    let mut line_int = vec![0.0_f64; nx];
    for (i, &xv) in xs.iter().enumerate() {
        let xi = 2.0 * xv / l;
        let col: Vec<f64> = zs
            .iter()
            .map(|&zv| {
                let zt = zv / t;
                let dydx = (b / l) * (-2.0 * xi) * (1.0 - zt * zt);
                let dydz = (b / (2.0 * t)) * (1.0 - xi * xi) * (-2.0 * zt);
                (1.0 + dydx * dydx + dydz * dydz).sqrt()
            })
            .collect();
        line_int[i] = trapz(&col, &zs);
    }
    2.0 * trapz(&line_int, &xs)
}

/// Test 4.1: Exact flat-tank Kelvin preconditioner identity (`||P(J v) - v|| / ||v|| < 2e-3`).
fn run_kelvin_unit_test(fwd: &HullwaveForwardSolver) -> Result<(CheckLine, Value), String> {
    let x = stretched_nodes(-3.0, 2.0, 0.08, (-1.5, 1.0), 1.1);
    let y = stretched_nodes(0.0, 1.5, 0.08, (0.0, 0.6), 1.1);
    // Python `sigma_nodes_stretched(14, 1.10)` returns 15 nodes (14 intervals).
    let sig = sigma_nodes_stretched(15, 1.10);
    let (nx, ny) = (x.len(), y.len());
    let nf = nx * ny;
    let h = 0.8_f64;
    let u_spd = 1.2_f64;

    let mut rng = Rng64::new(3);
    let raw_e: Vec<f64> = (0..nf).map(|_| rng.next_unit()).collect();
    let raw_p: Vec<f64> = (0..nf).map(|_| rng.next_unit()).collect();
    let v_eta = smooth4(&raw_e, nx, ny);
    let v_phi = smooth4(&raw_p, nx, ny);
    let amp = 1.0e-5_f64;

    let tank = TankGridSpec {
        x,
        y,
        sig,
        h_depth: h,
        eps_scale: 0.35,
        nu_max: 4.0,
        sponge_xmin: 1.0,
        sponge_xmax: 0.8,
        sponge_ymin: 0.0,
        sponge_ymax: 0.0,
    };
    let far_brick = bake_dummy_far_brick()?;
    let cfg = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: u_spd,
            rho: RHO,
            grav: GRAV,
            upwind: 1.0,
            pose: HullPoseSpec {
                yaw180: false,
                ..HullPoseSpec::default()
            },
            ..SteadyWaveConfig::default()
        },
        rtol: 1.0e-7,
        max_pcg_it: 60,
        use_cross: false,
        use_surface_forces: false,
        ..ForwardSteadyConfig::default()
    };

    let mut sess = fwd.create_steady_session(&tank, &far_brick, None, None, &cfg)?;
    let ep_in: Vec<f64> = v_eta.iter().map(|&v| amp * v).collect();
    let pp_in: Vec<f64> = v_phi.iter().map(|&v| amp * v).collect();
    let em_in: Vec<f64> = v_eta.iter().map(|&v| -amp * v).collect();
    let pm_in: Vec<f64> = v_phi.iter().map(|&v| -amp * v).collect();

    let ev_p = sess.eval_and_precond(&ep_in, &pp_in, 0.0, 0.0, false, true, false)?;
    let ev_m = sess.eval_and_precond(&em_in, &pm_in, 0.0, 0.0, false, true, false)?;

    let d_eta: Vec<f64> = ev_p
        .d_eta
        .iter()
        .zip(&ev_m.d_eta)
        .map(|(a, b)| 0.5 * (a - b) / amp)
        .collect();
    let d_phi: Vec<f64> = ev_p
        .d_phi
        .iter()
        .zip(&ev_m.d_phi)
        .map(|(a, b)| 0.5 * (a - b) * u_spd / amp)
        .collect();

    let diff_e: Vec<f64> = d_eta.iter().zip(&v_eta).map(|(a, b)| a - b).collect();
    let diff_p: Vec<f64> = d_phi.iter().zip(&v_phi).map(|(a, b)| a - b).collect();
    let e_eta = l2_norm(&diff_e) / l2_norm(&v_eta).max(1.0e-30);
    let e_phi = l2_norm(&diff_p) / l2_norm(&v_phi).max(1.0e-30);
    let ok = e_eta.is_finite() && e_phi.is_finite() && e_eta < 2.0e-3 && e_phi < 2.0e-3;
    Ok((
        CheckLine::check(
            ok,
            format!(
                "TEST 4.1 (exact discrete FV Jacobian inverse on GPU/CPU): ||P(Jv)_eta - v||/||v||={e_eta:.3e}, phi={e_phi:.3e} (<2e-3)"
            ),
        ),
        json!({ "e_eta": e_eta, "e_phi": e_phi }),
    ))
}

fn run_optional_wigley_sweeps(fwd: &HullwaveForwardSolver) -> Result<(Vec<CheckLine>, Value), String> {
    let (l, b, t) = (2.0_f64, 0.2_f64, 0.125_f64);
    let s_wet = wigley_wetted_area(l, b, t);
    let mass = RHO * (4.0 / 9.0) * l * b * t;
    let a_wp = (2.0 / 3.0) * l * b;
    let i_l = (1.0 / 15.0) * b * l.powi(3) / 2.0;
    let (xw, yw, sigw, h) = build_wigley_grid_face_aligned(0.04);
    let tank = TankGridSpec {
        x: xw,
        y: yw,
        sig: sigw,
        h_depth: h,
        eps_scale: 0.35,
        nu_max: 4.0,
        sponge_xmin: 1.2,
        sponge_xmax: 1.2,
        sponge_ymin: 1.2,
        sponge_ymax: 1.2,
    };
    let wb = bake_wigley_brick(0.005)?;
    let mut checks = Vec::new();

    // Test 4.2: Free-trim Wigley Fn=0.30 (40 mm)
    let u30 = 0.30 * (GRAV * l).sqrt();
    let cfg_free = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: u30,
            rho: RHO,
            grav: GRAV,
            free_2dof: true,
            mass_kg: Some(mass),
            a_wp: Some(a_wp),
            i_l: Some(i_l),
            wetted_area_m2: Some(0.0),
            upwind: 1.0,
            pose: HullPoseSpec {
                cg: [0.0, 0.0, -0.02],
                pivot: [0.0, 0.0, -0.02],
                yaw180: false,
                ..HullPoseSpec::default()
            },
            ..SteadyWaveConfig::default()
        },
        max_outer: 2,
        max_inner: 35,
        mixing: 0.85,
        use_surface_forces: false,
        ..ForwardSteadyConfig::default()
    };
    let rep_free = fwd.eval_steady(&tank, &wb, None, &cfg_free)?;
    let cw_free = rep_free.result.wave_drag_n / (0.5 * RHO * u30 * u30 * s_wet);
    let sink_mm = rep_free.result.sinkage_m * 1.0e3;
    let ok42 = rep_free.diagnostics.converged
        && (1.5e-3..=2.3e-3).contains(&cw_free)
        && (-7.0..=-3.0).contains(&sink_mm);
    checks.push(CheckLine::check(
        ok42,
        format!(
            "TEST 4.2 Free-trim Wigley Fn=0.30 (40mm): Cw={:.3}e-3 (1.5..2.3), sink={sink_mm:+.2} mm (-7..-3), conv={}",
            cw_free * 1.0e3,
            rep_free.diagnostics.converged
        ),
    ));

    // Test 4.3: Kajitani (1983) 6-speed captive Wigley sweep (40 mm)
    let refs = [
        (0.250_f64, 1.03_f64, 0.10_f64),
        (0.267, 1.12, 0.22),
        (0.289, 1.47, 0.10),
        (0.316, 1.75, 0.10),
        (0.354, 1.72, 0.10),
        (0.408, 2.69, 0.22),
    ];
    let mut rows = Vec::new();
    let mut all_ok = true;
    for (fn_v, tank_cw, rel_lim) in refs {
        let u_v = fn_v * (GRAV * l).sqrt();
        let cfg_c = ForwardSteadyConfig {
            steady: SteadyWaveConfig {
                speed: u_v,
                rho: RHO,
                grav: GRAV,
                free_2dof: false,
                wetted_area_m2: Some(0.0),
                upwind: 1.0,
                pose: HullPoseSpec {
                    yaw180: false,
                    ..HullPoseSpec::default()
                },
                ..SteadyWaveConfig::default()
            },
            max_outer: 2,
            max_inner: 35,
            mixing: 0.85,
            use_surface_forces: false,
            ..ForwardSteadyConfig::default()
        };
        let rep = fwd.eval_steady(&tank, &wb, None, &cfg_c)?;
        let cw_e3 = rep.result.wave_drag_n / (0.5 * RHO * u_v * u_v * s_wet) * 1.0e3;
        let rel_err = (cw_e3 / tank_cw - 1.0).abs();
        if !rep.diagnostics.converged || !cw_e3.is_finite() || cw_e3 <= 0.0 || rel_err > rel_lim {
            all_ok = false;
        }
        rows.push(json!({
            "Fn": fn_v,
            "Cw_e3": cw_e3,
            "tank_Cw_e3": tank_cw,
            "rel_err": rel_err,
            "converged": rep.diagnostics.converged,
        }));
    }
    checks.push(CheckLine::check(
        all_ok,
        format!("TEST 4.3 Kajitani (1983) 6-speed captive Wigley 40mm steady sweep ({} speeds)", refs.len()),
    ));

    Ok((
        checks,
        json!({
            "free_trim_fn030": { "Cw_e3": cw_free * 1.0e3, "sink_mm": sink_mm, "converged": rep_free.diagnostics.converged },
            "kajitani_40mm": rows,
        }),
    ))
}

fn resolve_runtime(opts: &ValidateOptions) -> Result<Runtime, String> {
    if opts.bench_gpu {
        Runtime::new(Backend::Metal)
            .or_else(|_| Runtime::new(opts.backend))
            .map_err(|e| e.to_string())
    } else {
        Runtime::new(opts.backend).map_err(|e| e.to_string())
    }
}

/// Runs the Milestone 4 direct steady suite (Test 4.1 by default, plus Tests 4.2 & 4.3 when `LAM_HW_STEADY_SWEEP=1`).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = resolve_runtime(opts)?;
    let backend = rt.backend().to_string();
    let fwd = HullwaveForwardSolver::new(&rt)?;

    let (c41, j41) = run_kelvin_unit_test(&fwd)?;
    let mut checks = vec![c41];
    let mut out = serde_json::Map::new();
    out.insert("kelvin_identity_4_1".to_string(), j41);

    if std::env::var("LAM_HW_STEADY_SWEEP").as_deref() == Ok("1") {
        let (cs, js) = run_optional_wigley_sweeps(&fwd)?;
        checks.extend(cs);
        out.insert("wigley_sweeps".to_string(), js);
    }
    Ok((backend, checks, Value::Object(out)))
}

/// Fast smoke runner for `lam_validate_test`: runs Test 4.1 flat-tank Kelvin preconditioner identity (`< 0.5 s`).
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = resolve_runtime(opts)?;
    let backend = rt.backend().to_string();
    let fwd = HullwaveForwardSolver::new(&rt)?;
    let (c41, j41) = run_kelvin_unit_test(&fwd)?;
    Ok((backend, vec![c41], json!({ "kelvin_identity_4_1": j41 })))
}
