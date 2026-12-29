//! Rust validation runner for `lam_hullwave/hullwave_vlm_grad.lay` (`hullwave_vlm_grad` suite).
//!
//! Mirrors Tests 1-7 of `scripts/validate_hullwave_vlm_grad.py` directly on compiled Rust/C99/Metal
//! bindings (zero Python `ctypes`, zero `lam compile` / `clang` subprocesses):
//!   - Test 1: Elliptic `AR = 8` Helmbold `CL` & Prandtl `CDi` + 3-image-mode physical ordering.
//!   - Test 2: Exhaustive 54-coord central-FD vs `.vjp` parity across all 3 image modes.
//!   - Test 3: Prandtl minimum induced drag `@grad` spanwise twist optimization.
//!   - Test 4: Joint 45-DOF `(chord, twist, camber)` free-surface hydro-structural optimization.
//!   - Test 5: Multi-foil primal parity vs single-wing, main-to-aft downwash, & `dMy/dAlpha` FD parity.
//!   - Test 6: Exhaustive 80-coord 3-surface central-FD vs `.vjp` parity across all 3 image modes.
//!   - Test 7: Constrained 35.0 kt 3-surface T-foil + stabilizer + strut `@grad` co-design.
//!
//! Note: Unlike `scripts/validate_hullwave_vlm_grad.py`, this native Rust runner omits the
//! independent NumPy primal-oracle cross-checks from sub-tests 1b and 5b (`solve_steady_vlm_grad_ref`
//! and `solve_multifoil_vlm_grad_ref`), while keeping all analytical lifting-line, physical ordering,
//! single-vs-multi parity, finite-difference VJP, and `@grad` optimization checks.

use std::f64::consts::PI;

use lam_hullwave::{
    FoilFlowConfig, FoilSurfaceSpec, FoilSystemSpec, FoilVlmSolver, FoilWingSpec,
    hullwave_vlm_grad_gen as vg,
};
use lam_rt::Runtime;
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, max_or_nan};

fn linspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![start];
    }
    (0..n)
        .map(|i| start + (end - start) * (i as f64) / ((n - 1) as f64))
        .collect()
}

fn dot_wing_metrics(cot: &[f64; 5], m: &lam_hullwave::FoilWingMetrics) -> f64 {
    cot[0] * m.lift_n
        + cot[1] * m.drag_i_n
        + cot[2] * m.m_root_nm
        + cot[3] * m.pitch_m_nm
        + cot[4] * m.s_ref_m2
}

fn dot_multi_metrics(cot: &[f64; 9], m: &lam_hullwave::FoilMultiMetrics) -> f64 {
    cot[0] * m.lift_n
        + cot[1] * m.drag_i_n
        + cot[2] * m.drag_v_n
        + cot[3] * m.side_f_n
        + cot[4] * m.pitch_m_nm
        + cot[5] * m.d_my_d_alpha_nm_rad
        + cot[6] * m.m_root_nm
        + cot[7] * m.cav_pen_m2
        + cot[8] * m.s_ref_m2
}

fn symmetrize_in_place(v: &mut [f64]) {
    let n = v.len();
    for i in 0..(n / 2) {
        let avg = 0.5 * (v[i] + v[n - 1 - i]);
        v[i] = avg;
        v[n - 1 - i] = avg;
    }
}

fn add_d2_reg(vals: &[f64], grads: &mut [f64], w_reg: f64) -> f64 {
    let mut reg = 0.0;
    if vals.len() < 3 {
        return 0.0;
    }
    for i in 0..(vals.len() - 2) {
        let d2 = vals[i] - 2.0 * vals[i + 1] + vals[i + 2];
        reg += w_reg * d2 * d2;
        grads[i] += 2.0 * w_reg * d2;
        grads[i + 1] -= 4.0 * w_reg * d2;
        grads[i + 2] += 2.0 * w_reg * d2;
    }
    reg
}

fn adam_update(
    x: &mut [f64],
    g: &[f64],
    m: &mut [f64],
    v: &mut [f64],
    it: usize,
    lr: f64,
    beta1: f64,
    beta2: f64,
) {
    let b1_corr = 1.0 - beta1.powi(it as i32);
    let b2_corr = 1.0 - beta2.powi(it as i32);
    for i in 0..x.len() {
        m[i] = beta1 * m[i] + (1.0 - beta1) * g[i];
        v[i] = beta2 * v[i] + (1.0 - beta2) * g[i] * g[i];
        let m_hat = m[i] / b1_corr;
        let v_hat = v[i] / b2_corr;
        x[i] -= lr * m_hat / (v_hat.sqrt() + 1.0e-12);
    }
}

fn build_tfoil_craft_baseline() -> FoilSystemSpec {
    let ns_m = 10usize;
    let y_m = linspace(-0.90, 0.90, ns_m + 1);
    let eta_m: Vec<f64> = y_m.iter().map(|&y| y / 0.90).collect();
    let surf_main = FoilSurfaceSpec {
        surface_id: 0,
        name: "main_foil".to_string(),
        nc: 3,
        x_c4: y_m.iter().map(|&y| -0.05 * y.abs()).collect(),
        y_c4: y_m,
        z_c4: vec![-0.50; ns_m + 1],
        chord: vec![0.16; ns_m + 1],
        twist: eta_m
            .iter()
            .map(|&e| (2.8 + 4.5 * e * e).to_radians())
            .collect(),
        camber: vec![0.0; ns_m + 1],
        roll: vec![0.0; ns_m + 1],
        thick: eta_m.iter().map(|&e| 0.020 * (1.0 - 0.55 * e.abs())).collect(),
    };

    let ns_a = 6usize;
    let y_a = linspace(-0.40, 0.40, ns_a + 1);
    let eta_a: Vec<f64> = y_a.iter().map(|&y| y / 0.40).collect();
    let surf_aft = FoilSurfaceSpec {
        surface_id: 1,
        name: "aft_stabilizer".to_string(),
        nc: 2,
        x_c4: vec![-2.20; ns_a + 1],
        y_c4: y_a,
        z_c4: vec![-0.45; ns_a + 1],
        chord: vec![0.12; ns_a + 1],
        twist: vec![(-1.5_f64).to_radians(); ns_a + 1],
        camber: vec![0.0; ns_a + 1],
        roll: vec![0.0; ns_a + 1],
        thick: eta_a.iter().map(|&e| 0.011 * (1.0 - 0.45 * e.abs())).collect(),
    };

    let ns_s = 4usize;
    let z_s = linspace(-0.495, -0.02, ns_s + 1);
    let surf_strut = FoilSurfaceSpec {
        surface_id: 2,
        name: "vertical_strut".to_string(),
        nc: 2,
        x_c4: vec![0.0; ns_s + 1],
        y_c4: vec![0.0; ns_s + 1],
        z_c4: z_s,
        chord: vec![0.26; ns_s + 1],
        twist: vec![0.0; ns_s + 1],
        camber: vec![0.0; ns_s + 1],
        roll: vec![0.5 * PI; ns_s + 1],
        thick: vec![0.018; ns_s + 1],
    };

    FoilSystemSpec {
        name: "tfoil_35kt_craft".to_string(),
        surfaces: vec![surf_main, surf_aft, surf_strut],
    }
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let solver = FoilVlmSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();
    let mut checks = Vec::new();

    // --- Test 1: Elliptic AR=8 Helmbold/Prandtl + 3-Image-Mode Ordering ---
    let (u_inf, rho) = (3.0_f64, 1000.0_f64);
    let span = 2.0_f64;
    let c_root = 4.0 * span / (PI * 8.0);
    let y_ell = linspace(-0.5 * span, 0.5 * span, 25);
    let chord_ell: Vec<f64> = y_ell
        .iter()
        .map(|&y| {
            let eta = 2.0 * y / span;
            c_root * (1.0 - eta * eta).max(0.04 * 0.04).sqrt()
        })
        .collect();
    let alpha_ell = 5.0_f64.to_radians();
    let ell_wing = FoilWingSpec {
        name: "elliptic_ar8".to_string(),
        nc: 6,
        y_stat: y_ell,
        chord: chord_ell,
        twist: vec![alpha_ell; 25],
        camber: vec![0.0; 25],
        sweep: vec![0.0; 25],
        dihedral: vec![-0.35; 25],
    };
    let ell_flow = FoilFlowConfig {
        u_inf,
        rho,
        core_eps: 1.0e-4,
        wake_len: 40.0,
        image_mode: 0,
        z_img: 0.0,
        x_ref: 0.0,
        z_ref: -0.35,
        ..FoilFlowConfig::default()
    };
    let m_ell = solver.eval_wing(&ell_wing, &ell_flow)?;
    let ar = (span * span) / m_ell.s_ref_m2;
    let cdi_exact = (m_ell.cl * m_ell.cl) / (PI * ar);
    let err_cdi = (m_ell.cd_i - cdi_exact).abs() / cdi_exact;
    let e_oswald = cdi_exact / m_ell.cd_i;
    let cl_helm = (2.0 * PI * ar * alpha_ell) / (2.0 + (ar * ar + 4.0).sqrt());
    let err_cl = (m_ell.cl - cl_helm).abs() / cl_helm;

    let y2 = linspace(-0.75, 0.75, 7);
    let cam_wing = FoilWingSpec {
        name: "cambered_swept".to_string(),
        nc: 3,
        y_stat: y2.clone(),
        chord: y2.iter().map(|&y| 0.22 - 0.08 * y.abs() / 0.75).collect(),
        twist: y2
            .iter()
            .map(|&y| (4.0 - 1.5 * (y / 0.75).powi(2)).to_radians())
            .collect(),
        camber: y2.iter().map(|&y| 0.025 * (1.0 - 0.4 * y.abs() / 0.75)).collect(),
        sweep: y2.iter().map(|&y| -0.10 * y.abs()).collect(),
        dihedral: y2.iter().map(|&y| -0.32 + 0.06 * y.abs() / 0.75).collect(),
    };
    let mut lifts_img = [0.0_f64; 3];
    for (idx, im) in [-1, 0, 1].into_iter().enumerate() {
        let mut fl = FoilFlowConfig {
            u_inf,
            rho,
            core_eps: 1.0e-3,
            wake_len: 50.0,
            image_mode: im,
            z_img: 0.0,
            x_ref: 0.0,
            z_ref: -0.32,
            ..FoilFlowConfig::default()
        };
        fl.alpha_deg = 0.0;
        lifts_img[idx] = solver.eval_wing(&cam_wing, &fl)?.lift_n;
    }
    let t1_ok = err_cl < 0.03 && err_cdi < 0.05 && lifts_img[0] > lifts_img[1] && lifts_img[1] > lifts_img[2];
    let t1_msg = format!(
        "Test 1 Elliptic AR={ar:.2} & image modes: CL_err={:.2}% (<3%), CDi_err={:.2}% (<5%, e={e_oswald:.4}), L(wall)={:.1}>L(inf)={:.1}>L(FS)={:.1}",
        err_cl * 100.0,
        err_cdi * 100.0,
        lifts_img[0],
        lifts_img[1],
        lifts_img[2]
    );
    checks.push(if t1_ok { CheckLine::pass(t1_msg) } else { CheckLine::fail(t1_msg) });

    // --- Test 2: Exhaustive 54-Coord Central FD vs `.vjp` Across All 3 Image Modes ---
    let y_fd = linspace(-0.80, 0.80, 9);
    let base_fd_wing = FoilWingSpec {
        name: "fd_wing".to_string(),
        nc: 3,
        y_stat: y_fd.clone(),
        chord: y_fd.iter().map(|&y| 0.24 - 0.09 * y.abs() / 0.80).collect(),
        twist: y_fd
            .iter()
            .map(|&y| (4.5 - 1.8 * (y / 0.80).powi(2) + 0.3 * (y / 0.80)).to_radians())
            .collect(),
        camber: y_fd.iter().map(|&y| 0.025 * (1.0 - 0.35 * y.abs() / 0.80)).collect(),
        sweep: y_fd.iter().map(|&y| -0.12 * y.abs() + 0.02 * y).collect(),
        dihedral: y_fd
            .iter()
            .map(|&y| -0.34 + 0.07 * y.abs() / 0.80 + 0.015 * y)
            .collect(),
    };
    let cot2 = [0.01, 1.0, 0.05, 0.02, 10.0];
    let seed2 = vg::HwVlmGradMetrics {
        lift: cot2[0],
        dragI: cot2[1],
        mRoot: cot2[2],
        pitchM: cot2[3],
        sRef: cot2[4],
    };
    let eps = 1.0e-6;
    let mut t2_max_rel = 0.0_f64;
    for im in [0, 1, -1] {
        let fl = FoilFlowConfig {
            u_inf: 2.8,
            rho: 1000.0,
            core_eps: 1.0e-3,
            wake_len: 45.0,
            image_mode: im,
            z_img: 0.0,
            x_ref: 0.02,
            z_ref: -0.34,
            ..FoilFlowConfig::default()
        };
        let (_, g) = solver.eval_wing_vjp(&base_fd_wing, &fl, seed2)?;
        let g_vecs = [
            &g.d_y_stat,
            &g.d_chord,
            &g.d_twist,
            &g.d_camber,
            &g.d_sweep,
            &g.d_dihedral,
        ];
        for (gi, gvec) in g_vecs.iter().enumerate() {
            for idx in 0..9 {
                let mut wp = base_fd_wing.clone();
                let mut wm = base_fd_wing.clone();
                match gi {
                    0 => { wp.y_stat[idx] += eps; wm.y_stat[idx] -= eps; }
                    1 => { wp.chord[idx] += eps; wm.chord[idx] -= eps; }
                    2 => { wp.twist[idx] += eps; wm.twist[idx] -= eps; }
                    3 => { wp.camber[idx] += eps; wm.camber[idx] -= eps; }
                    4 => { wp.sweep[idx] += eps; wm.sweep[idx] -= eps; }
                    5 => { wp.dihedral[idx] += eps; wm.dihedral[idx] -= eps; }
                    _ => unreachable!(),
                }
                let mp = solver.eval_wing(&wp, &fl)?;
                let mm = solver.eval_wing(&wm, &fl)?;
                let fd = (dot_wing_metrics(&cot2, &mp) - dot_wing_metrics(&cot2, &mm)) / (2.0 * eps);
                let ad = gvec[idx];
                let rel = (ad - fd).abs() / fd.abs().max(1.0);
                t2_max_rel = max_or_nan(t2_max_rel, rel);
            }
        }
    }
    let t2_ok = t2_max_rel.is_finite() && t2_max_rel < 1.0e-5;
    let t2_msg = format!("Test 2 54-coord single-wing FD vs .vjp (3 image modes): max_rel={t2_max_rel:.2e} (<1e-5)");
    checks.push(if t2_ok { CheckLine::pass(t2_msg) } else { CheckLine::fail(t2_msg) });

    // --- Test 3: Prandtl Minimum Induced Drag (`@grad` Spanwise Twist Optimization) ---
    let ns3 = 14usize;
    let ns3_1 = ns3 + 1;
    let span3 = 1.60_f64;
    let y3 = linspace(-0.5 * span3, 0.5 * span3, ns3_1);
    let mut wing3 = FoilWingSpec {
        name: "prandtl_rect".to_string(),
        nc: 3,
        y_stat: y3.clone(),
        chord: vec![0.20; ns3_1],
        twist: y3
            .iter()
            .map(|&y| {
                let eta = 2.0 * y / span3;
                (2.0 + 4.5 * eta * eta).to_radians()
            })
            .collect(),
        camber: vec![0.0; ns3_1],
        sweep: vec![0.0; ns3_1],
        dihedral: vec![-0.40; ns3_1],
    };
    let fl3 = FoilFlowConfig {
        u_inf: 3.0,
        rho: 1000.0,
        core_eps: 1.0e-3,
        wake_len: 60.0,
        image_mode: 0,
        z_img: 0.0,
        x_ref: 0.0,
        z_ref: -0.40,
        ..FoilFlowConfig::default()
    };
    let m3_init = solver.eval_wing(&wing3, &fl3)?;
    let l_target3 = m3_init.lift_n;
    let di_init3 = m3_init.drag_i_n;
    let ar3 = (span3 * span3) / m3_init.s_ref_m2;
    let w_l3 = 500.0 * di_init3;
    let mut m_ad3 = vec![0.0; ns3_1];
    let mut v_ad3 = vec![0.0; ns3_1];
    for it in 1..=160 {
        let mc = solver.eval_wing(&wing3, &fl3)?;
        let l_err = (mc.lift_n - l_target3) / l_target3;
        let seed = vg::HwVlmGradMetrics {
            lift: 2.0 * w_l3 * l_err / l_target3,
            dragI: 1.0,
            mRoot: 0.0,
            pitchM: 0.0,
            sRef: 0.0,
        };
        let (_, mut g) = solver.eval_wing_vjp(&wing3, &fl3, seed)?;
        symmetrize_in_place(&mut g.d_twist);
        adam_update(&mut wing3.twist, &g.d_twist, &mut m_ad3, &mut v_ad3, it, 0.010, 0.85, 0.99);
    }
    let m3_opt = solver.eval_wing(&wing3, &fl3)?;
    let e_opt3 = (m3_opt.cl * m3_opt.cl) / (PI * ar3 * m3_opt.cd_i);
    let di_drop3 = (1.0 - m3_opt.drag_i_n / di_init3) * 100.0;
    let t3_ok = (m3_opt.lift_n - l_target3).abs() / l_target3 < 0.005
        && di_drop3 > 20.0
        && e_opt3 > 0.985
        && wing3.twist[ns3 / 2] > wing3.twist[0] + 0.4_f64.to_radians();
    let t3_msg = format!(
        "Test 3 Prandtl @grad twist opt: Di_drop={di_drop3:.1}% (>20%), Oswald e={e_opt3:.4} (>0.985), washout={:.2} deg",
        (wing3.twist[ns3 / 2] - wing3.twist[0]).to_degrees()
    );
    checks.push(if t3_ok { CheckLine::pass(t3_msg) } else { CheckLine::fail(t3_msg) });

    // --- Test 4: Joint 45-DOF (Chord + Twist + Camber) Free-Surface Hydro-Structural Opt ---
    let mut wing4 = FoilWingSpec {
        name: "hydro_struct_45dof".to_string(),
        nc: 3,
        y_stat: y3.clone(),
        chord: vec![0.20; ns3_1],
        twist: vec![4.0_f64.to_radians(); ns3_1],
        camber: vec![0.015; ns3_1],
        sweep: vec![0.0; ns3_1],
        dihedral: vec![-0.30; ns3_1],
    };
    let fl4 = FoilFlowConfig {
        u_inf: 3.0,
        rho: 1000.0,
        core_eps: 1.0e-3,
        wake_len: 60.0,
        image_mode: 1,
        z_img: 0.0,
        x_ref: 0.0,
        z_ref: -0.30,
        ..FoilFlowConfig::default()
    };
    let m4_init = solver.eval_wing(&wing4, &fl4)?;
    let l_target4 = m4_init.lift_n;
    let di_init4 = m4_init.drag_i_n;
    let mr_init4 = m4_init.m_root_nm;
    let s_target4 = m4_init.s_ref_m2;
    let mr_target4 = 0.85 * mr_init4;
    let (w_l4, w_m4, w_s4) = (500.0 * di_init4, 60.0 * di_init4, 120.0 * di_init4);

    let eval_loss4 = |w: &FoilWingSpec| -> Result<(f64, lam_hullwave::FoilWingMetrics, Vec<f64>, Vec<f64>, Vec<f64>), String> {
        let mv = solver.eval_wing(w, &fl4)?;
        let el_l = (mv.lift_n - l_target4) / l_target4;
        let el_m = (mv.m_root_nm - mr_target4) / mr_init4;
        let el_s = (mv.s_ref_m2 - s_target4) / s_target4;
        let seed = vg::HwVlmGradMetrics {
            lift: 2.0 * w_l4 * el_l / l_target4,
            dragI: 1.0,
            mRoot: 2.0 * w_m4 * el_m / mr_init4,
            pitchM: 0.0,
            sRef: 2.0 * w_s4 * el_s / s_target4,
        };
        let (_, mut gg) = solver.eval_wing_vjp(w, &fl4, seed)?;
        let mut reg = 0.0;
        reg += add_d2_reg(&w.chord, &mut gg.d_chord, 0.25);
        reg += add_d2_reg(&w.twist, &mut gg.d_twist, 0.15);
        reg += add_d2_reg(&w.camber, &mut gg.d_camber, 2.0);
        symmetrize_in_place(&mut gg.d_chord);
        symmetrize_in_place(&mut gg.d_twist);
        symmetrize_in_place(&mut gg.d_camber);
        let loss = mv.drag_i_n + w_l4 * el_l * el_l + w_m4 * el_m * el_m + w_s4 * el_s * el_s + reg;
        Ok((loss, mv, gg.d_chord, gg.d_twist, gg.d_camber))
    };

    let (l0_4, _, _, _, _) = eval_loss4(&wing4)?;
    let (mut mc4, mut vc4) = (vec![0.0; ns3_1], vec![0.0; ns3_1]);
    let (mut mt4, mut vt4) = (vec![0.0; ns3_1], vec![0.0; ns3_1]);
    let (mut mm4, mut vm4) = (vec![0.0; ns3_1], vec![0.0; ns3_1]);
    for it in 1..=100 {
        let (_, _, gc, gtw, gcam) = eval_loss4(&wing4)?;
        adam_update(&mut wing4.chord, &gc, &mut mc4, &mut vc4, it, 0.004, 0.85, 0.99);
        adam_update(&mut wing4.twist, &gtw, &mut mt4, &mut vt4, it, 0.004, 0.85, 0.99);
        adam_update(&mut wing4.camber, &gcam, &mut mm4, &mut vm4, it, 0.0015, 0.85, 0.99);
        for v in &mut wing4.chord { *v = v.clamp(0.08, 0.34); }
        for v in &mut wing4.twist { *v = v.clamp((-4.0_f64).to_radians(), 10.0_f64.to_radians()); }
        for v in &mut wing4.camber { *v = v.clamp(-0.01, 0.06); }
    }
    let (lf_4, m4_opt, _, _, _) = eval_loss4(&wing4)?;
    let mr_red4 = (1.0 - m4_opt.m_root_nm / mr_init4) * 100.0;
    let taper4 = wing4.chord[0] / wing4.chord[ns3 / 2];
    let t4_ok = (m4_opt.lift_n - l_target4).abs() / l_target4 < 0.01
        && (m4_opt.s_ref_m2 - s_target4).abs() / s_target4 < 0.015
        && mr_red4 > 12.0
        && lf_4 < 0.50 * l0_4
        && taper4 < 0.85;
    let t4_msg = format!(
        "Test 4 45-DOF hydro-structural @grad opt: Mroot_drop={mr_red4:.1}% (>12%), taper={taper4:.2} (<0.85), J={l0_4:.2}->{lf_4:.2}"
    );
    checks.push(if t4_ok { CheckLine::pass(t4_msg) } else { CheckLine::fail(t4_msg) });

    // --- Test 5: Multi-Foil Parity, Downwash Cross-Induction & Analytical dMy/dAlpha ---
    let y5 = linspace(-0.75, 0.75, 7);
    let w5 = FoilWingSpec {
        name: "single_vs_multi".to_string(),
        nc: 3,
        y_stat: y5.clone(),
        chord: y5.iter().map(|&y| 0.22 - 0.07 * y.abs() / 0.75).collect(),
        twist: y5
            .iter()
            .map(|&y| (4.2 - 1.2 * (y / 0.75).powi(2)).to_radians())
            .collect(),
        camber: y5.iter().map(|&y| 0.022 * (1.0 - 0.3 * y.abs() / 0.75)).collect(),
        sweep: y5.iter().map(|&y| -0.09 * y.abs()).collect(),
        dihedral: y5.iter().map(|&y| -0.35 + 0.05 * y.abs() / 0.75).collect(),
    };
    let fl5_1 = FoilFlowConfig {
        u_inf: 3.0,
        rho: 1000.0,
        nu_cst: 1.004,
        g_acc: 9.80665,
        sigma_surf: 10.0,
        core_eps: 1.0e-3,
        wake_len: 50.0,
        image_mode: 1,
        z_img: 0.0,
        x_ref: 0.0,
        z_ref: -0.35,
        ..FoilFlowConfig::default()
    };
    let m5_s = solver.eval_wing(&w5, &fl5_1)?;
    let sys5_1 = FoilSystemSpec::from_wing(&w5, 0.0)?;
    let m5_m = solver.eval_multifoil(&sys5_1, &fl5_1)?;
    let rel5_1 = max_or_nan(
        max_or_nan(
            (m5_m.lift_n - m5_s.lift_n).abs() / m5_s.lift_n.abs().max(1.0),
            (m5_m.drag_i_n - m5_s.drag_i_n).abs() / m5_s.drag_i_n.abs().max(1.0),
        ),
        max_or_nan(
            (m5_m.m_root_nm - m5_s.m_root_nm).abs() / m5_s.m_root_nm.abs().max(1.0),
            (m5_m.s_ref_m2 - m5_s.s_ref_m2).abs() / m5_s.s_ref_m2.abs().max(1.0),
        ),
    );

    let surf_main5 = FoilSurfaceSpec {
        surface_id: 0,
        name: "main".to_string(),
        nc: 2,
        x_c4: vec![-0.04, 0.00, 0.00, -0.04],
        y_c4: vec![-0.80, -0.25, 0.25, 0.80],
        z_c4: vec![-0.45, -0.48, -0.48, -0.45],
        chord: vec![0.16, 0.22, 0.22, 0.16],
        twist: vec![3.5_f64.to_radians(), 4.8_f64.to_radians(), 4.8_f64.to_radians(), 3.5_f64.to_radians()],
        camber: vec![0.015, 0.024, 0.024, 0.015],
        roll: vec![-0.04, 0.0, 0.0, 0.04],
        thick: vec![0.016, 0.024, 0.024, 0.016],
    };
    let surf_aft5 = FoilSurfaceSpec {
        surface_id: 1,
        name: "aft".to_string(),
        nc: 2,
        x_c4: vec![-2.02, -2.00, -2.02],
        y_c4: vec![-0.38, 0.00, 0.38],
        z_c4: vec![-0.42, -0.44, -0.42],
        chord: vec![0.10, 0.13, 0.10],
        twist: vec![1.0_f64.to_radians(), 1.5_f64.to_radians(), 1.0_f64.to_radians()],
        camber: vec![0.008, 0.010, 0.008],
        roll: vec![0.0, 0.0, 0.0],
        thick: vec![0.010, 0.013, 0.010],
    };
    let surf_strut5 = FoilSurfaceSpec {
        surface_id: 2,
        name: "strut".to_string(),
        nc: 2,
        x_c4: vec![0.00, 0.02, 0.04],
        y_c4: vec![0.00, 0.00, 0.00],
        z_c4: vec![-0.48, -0.26, -0.04],
        chord: vec![0.20, 0.19, 0.18],
        twist: vec![0.0, 0.0, 0.0],
        camber: vec![0.0, 0.0, 0.0],
        roll: vec![0.5 * PI; 3],
        thick: vec![0.022, 0.021, 0.020],
    };
    let fl5_dw = FoilFlowConfig {
        u_inf: 10.5,
        rho: 1025.0,
        nu_cst: 1.19,
        g_acc: 9.80665,
        sigma_surf: 1.8,
        core_eps: 1.0e-3,
        wake_len: 50.0,
        image_mode: 1,
        z_img: 0.0,
        x_ref: -0.35,
        z_ref: -0.10,
        ..FoilFlowConfig::default()
    };
    let l_main5 = solver
        .eval_multifoil(&FoilSystemSpec { name: "m".into(), surfaces: vec![surf_main5.clone()] }, &fl5_dw)?
        .lift_n;
    let l_aft5 = solver
        .eval_multifoil(&FoilSystemSpec { name: "a".into(), surfaces: vec![surf_aft5.clone()] }, &fl5_dw)?
        .lift_n;
    let l_both5 = solver
        .eval_multifoil(
            &FoilSystemSpec {
                name: "b".into(),
                surfaces: vec![surf_main5.clone(), surf_aft5.clone()],
            },
            &fl5_dw,
        )?
        .lift_n;
    let downwash_loss = (l_main5 + l_aft5) - l_both5;

    let sys5_3 = FoilSystemSpec {
        name: "3surf".to_string(),
        surfaces: vec![surf_main5, surf_aft5, surf_strut5],
    };
    let eps_a_rad = 1.0e-5_f64;
    let eps_a_deg = eps_a_rad.to_degrees();
    let mut max_stab_rel = 0.0_f64;
    for beta_deg in [0.0, 1.5] {
        let mut fl0 = fl5_dw.clone();
        fl0.x_ref = -0.25;
        fl0.alpha_deg = 1.0;
        fl0.beta_deg = beta_deg;
        let mut flp = fl0.clone();
        flp.alpha_deg = 1.0 + eps_a_deg;
        let mut flm = fl0.clone();
        flm.alpha_deg = 1.0 - eps_a_deg;
        let m0 = solver.eval_multifoil(&sys5_3, &fl0)?;
        let mp = solver.eval_multifoil(&sys5_3, &flp)?;
        let mm = solver.eval_multifoil(&sys5_3, &flm)?;
        let dmy_fd = (mp.pitch_m_nm - mm.pitch_m_nm) / (2.0 * eps_a_rad);
        let rel = (m0.d_my_d_alpha_nm_rad - dmy_fd).abs() / dmy_fd.abs().max(1.0);
        max_stab_rel = max_or_nan(max_stab_rel, rel);
    }
    let t5_ok = rel5_1.is_finite()
        && downwash_loss.is_finite()
        && max_stab_rel.is_finite()
        && rel5_1 < 1.0e-12
        && downwash_loss > 0.15 * l_aft5
        && max_stab_rel < 1.0e-7;
    let t5_msg = format!(
        "Test 5 Multi-foil parity={rel5_1:.2e}, downwash_loss={downwash_loss:.1} N (>{:.1}), dMy/da_rel={max_stab_rel:.2e}",
        0.15 * l_aft5
    );
    checks.push(if t5_ok { CheckLine::pass(t5_msg) } else { CheckLine::fail(t5_msg) });

    // --- Test 6: Exhaustive 80-Coord 3-Surface Central FD vs `.vjp` Across All 3 Image Modes ---
    let sys6 = FoilSystemSpec {
        name: "3surf_fd".to_string(),
        surfaces: vec![
            FoilSurfaceSpec {
                surface_id: 0,
                name: "main".to_string(),
                nc: 2,
                x_c4: vec![-0.04, 0.00, 0.00, -0.04],
                y_c4: vec![-0.70, -0.22, 0.22, 0.70],
                z_c4: vec![-0.42, -0.46, -0.46, -0.42],
                chord: vec![0.16, 0.22, 0.22, 0.16],
                twist: vec![3.5_f64.to_radians(), 5.0_f64.to_radians(), 5.0_f64.to_radians(), 3.5_f64.to_radians()],
                camber: vec![0.015, 0.025, 0.025, 0.015],
                roll: vec![-0.06, 0.0, 0.0, 0.06],
                thick: vec![0.016, 0.024, 0.024, 0.016],
            },
            FoilSurfaceSpec {
                surface_id: 1,
                name: "aft".to_string(),
                nc: 2,
                x_c4: vec![-1.85, -1.80, -1.85],
                y_c4: vec![-0.32, 0.00, 0.32],
                z_c4: vec![-0.38, -0.40, -0.38],
                chord: vec![0.10, 0.13, 0.10],
                twist: vec![1.0_f64.to_radians(), 1.5_f64.to_radians(), 1.0_f64.to_radians()],
                camber: vec![0.008, 0.012, 0.008],
                roll: vec![0.0, 0.0, 0.0],
                thick: vec![0.010, 0.013, 0.010],
            },
            FoilSurfaceSpec {
                surface_id: 2,
                name: "strut".to_string(),
                nc: 1,
                x_c4: vec![0.00, 0.02, 0.04],
                y_c4: vec![0.00, 0.00, 0.00],
                z_c4: vec![-0.46, -0.25, -0.04],
                chord: vec![0.18, 0.17, 0.16],
                twist: vec![0.0, 0.0, 0.0],
                camber: vec![0.0, 0.0, 0.0],
                roll: vec![0.5 * PI; 3],
                thick: vec![0.020, 0.019, 0.018],
            },
        ],
    };
    let cot6 = [1.0e-3, 1.0, 1.0, 0.02, 5.0e-3, 1.0e-4, 2.0e-3, 200.0, 5.0];
    let seed6 = vg::HwVlmMultiMetrics {
        lift: cot6[0],
        dragI: cot6[1],
        dragV: cot6[2],
        sideF: cot6[3],
        pitchM: cot6[4],
        dMyDAlpha: cot6[5],
        mRoot: cot6[6],
        cavPen: cot6[7],
        sRef: cot6[8],
    };
    let mut t6_max_rel = 0.0_f64;
    for im in [0, 1, -1] {
        let fl = FoilFlowConfig {
            u_inf: 11.0,
            alpha_deg: 1.2,
            beta_deg: 0.8,
            rho: 1025.0,
            nu_cst: 1.19,
            g_acc: 9.80665,
            sigma_surf: 0.85,
            core_eps: 1.0e-3,
            wake_len: 45.0,
            image_mode: im,
            z_img: 0.0,
            x_ref: -0.25,
            z_ref: -0.10,
        };
        let (_, g) = solver.eval_multifoil_vjp(&sys6, &fl, seed6)?;
        let g_vecs = [
            &g.d_x_c4,
            &g.d_y_c4,
            &g.d_z_c4,
            &g.d_chord,
            &g.d_twist,
            &g.d_camber,
            &g.d_roll,
            &g.d_thick,
        ];
        let mut flat_idx = 0usize;
        for (si, surf) in sys6.surfaces.iter().enumerate() {
            for li in 0..surf.x_c4.len() {
                for (gi, gvec) in g_vecs.iter().enumerate() {
                    let mut sp = sys6.clone();
                    let mut sm = sys6.clone();
                    let p_s = &mut sp.surfaces[si];
                    let m_s = &mut sm.surfaces[si];
                    match gi {
                        0 => { p_s.x_c4[li] += eps; m_s.x_c4[li] -= eps; }
                        1 => { p_s.y_c4[li] += eps; m_s.y_c4[li] -= eps; }
                        2 => { p_s.z_c4[li] += eps; m_s.z_c4[li] -= eps; }
                        3 => { p_s.chord[li] += eps; m_s.chord[li] -= eps; }
                        4 => { p_s.twist[li] += eps; m_s.twist[li] -= eps; }
                        5 => { p_s.camber[li] += eps; m_s.camber[li] -= eps; }
                        6 => { p_s.roll[li] += eps; m_s.roll[li] -= eps; }
                        7 => { p_s.thick[li] += eps; m_s.thick[li] -= eps; }
                        _ => unreachable!(),
                    }
                    let mp = solver.eval_multifoil(&sp, &fl)?;
                    let mm = solver.eval_multifoil(&sm, &fl)?;
                    let fd = (dot_multi_metrics(&cot6, &mp) - dot_multi_metrics(&cot6, &mm)) / (2.0 * eps);
                    let ad = gvec[flat_idx];
                    let rel = (ad - fd).abs() / fd.abs().max(1.0);
                    t6_max_rel = max_or_nan(t6_max_rel, rel);
                }
                flat_idx += 1;
            }
        }
    }
    let t6_ok = t6_max_rel.is_finite() && t6_max_rel < 1.0e-5;
    let t6_msg = format!("Test 6 80-coord 3-surface FD vs .vjp (3 image modes): max_rel={t6_max_rel:.2e} (<1e-5)");
    checks.push(if t6_ok { CheckLine::pass(t6_msg) } else { CheckLine::fail(t6_msg) });

    // --- Test 7: Constrained 35.0 kt 3-Surface T-Foil + Stabilizer + Strut `@grad` Co-Design ---
    let mut sys7 = build_tfoil_craft_baseline();
    let u7 = 18.0_f64;
    let rho7 = 1025.0_f64;
    let sigma7 = (101325.0 - 2338.0) / (0.5 * rho7 * u7 * u7);
    let fl7 = FoilFlowConfig {
        u_inf: u7,
        alpha_deg: 0.0,
        beta_deg: 0.0,
        rho: rho7,
        nu_cst: 1.19,
        g_acc: 9.80665,
        sigma_surf: sigma7,
        core_eps: 1.0e-3,
        wake_len: 50.0,
        image_mode: 1,
        z_img: 0.0,
        x_ref: -0.28,
        z_ref: -0.10,
    };
    let m7_init = solver.eval_multifoil(&sys7, &fl7)?;
    let l_target7 = m7_init.lift_n;
    let dmy_min7 = 30000.0_f64;
    let dtot_init7 = m7_init.drag_total_n;
    let mr_init7 = m7_init.m_root_nm;
    let mr_cap7 = 0.85 * mr_init7;
    let w_l7 = 1200.0 * dtot_init7;
    let w_my7 = 400.0 * dtot_init7;
    let w_st7 = 400.0 * dtot_init7;
    let w_mr7 = 220.0 * dtot_init7;
    let w_cv7 = 2.0e6;

    let n_m = sys7.surfaces[0].chord.len();
    let n_a = sys7.surfaces[1].chord.len();
    let n_s = sys7.surfaces[2].chord.len();
    let nst7 = n_m + n_a + n_s;

    let eval_obj7 = |sys: &FoilSystemSpec| -> Result<(f64, lam_hullwave::FoilMultiMetrics, Vec<f64>, Vec<f64>, Vec<f64>), String> {
        let mv = solver.eval_multifoil(sys, &fl7)?;
        let el_l = (mv.lift_n - l_target7) / l_target7;
        let el_my = mv.pitch_m_nm / (0.5 * l_target7);
        let el_st = ((dmy_min7 - mv.d_my_d_alpha_nm_rad) / dmy_min7).max(0.0);
        let el_mr = ((mv.m_root_nm - mr_cap7) / mr_init7).max(0.0);
        let seed = vg::HwVlmMultiMetrics {
            lift: 2.0 * w_l7 * el_l / l_target7,
            dragI: 1.0,
            dragV: 1.0,
            sideF: 0.0,
            pitchM: 2.0 * w_my7 * el_my / (0.5 * l_target7),
            dMyDAlpha: -2.0 * w_st7 * el_st / dmy_min7,
            mRoot: 2.0 * w_mr7 * el_mr / mr_init7,
            cavPen: w_cv7,
            sRef: 0.0,
        };
        let (_, mut gg) = solver.eval_multifoil_vjp(sys, &fl7, seed)?;
        let mut reg = 0.0;
        // Main wing smoothness + symmetry
        reg += add_d2_reg(&sys.surfaces[0].chord, &mut gg.d_chord[0..n_m], 20.0);
        reg += add_d2_reg(&sys.surfaces[0].twist, &mut gg.d_twist[0..n_m], 10.0);
        reg += add_d2_reg(&sys.surfaces[0].camber, &mut gg.d_camber[0..n_m], 300.0);
        symmetrize_in_place(&mut gg.d_chord[0..n_m]);
        symmetrize_in_place(&mut gg.d_twist[0..n_m]);
        symmetrize_in_place(&mut gg.d_camber[0..n_m]);
        // Aft stabilizer smoothness + symmetry
        let a0 = n_m;
        let a1 = n_m + n_a;
        reg += add_d2_reg(&sys.surfaces[1].chord, &mut gg.d_chord[a0..a1], 12.0);
        reg += add_d2_reg(&sys.surfaces[1].twist, &mut gg.d_twist[a0..a1], 8.0);
        reg += add_d2_reg(&sys.surfaces[1].camber, &mut gg.d_camber[a0..a1], 180.0);
        symmetrize_in_place(&mut gg.d_chord[a0..a1]);
        symmetrize_in_place(&mut gg.d_twist[a0..a1]);
        symmetrize_in_place(&mut gg.d_camber[a0..a1]);
        // Strut chord smoothness; keep twist=0, camber=0
        let s0 = a1;
        let s1 = nst7;
        reg += add_d2_reg(&sys.surfaces[2].chord, &mut gg.d_chord[s0..s1], 12.0);
        gg.d_twist[s0..s1].fill(0.0);
        gg.d_camber[s0..s1].fill(0.0);

        let loss = mv.drag_total_n
            + w_l7 * el_l * el_l
            + w_my7 * el_my * el_my
            + w_st7 * el_st * el_st
            + w_mr7 * el_mr * el_mr
            + w_cv7 * mv.cav_pen_m2
            + reg;
        Ok((loss, mv, gg.d_chord, gg.d_twist, gg.d_camber))
    };

    let (mut mc7, mut vc7) = (vec![0.0; nst7], vec![0.0; nst7]);
    let (mut mt7, mut vt7) = (vec![0.0; nst7], vec![0.0; nst7]);
    let (mut mm7, mut vm7) = (vec![0.0; nst7], vec![0.0; nst7]);
    let mut best_loss = f64::INFINITY;
    let mut best_metrics = m7_init.clone();

    let mut flat_c = Vec::with_capacity(nst7);
    let mut flat_t = Vec::with_capacity(nst7);
    let mut flat_m = Vec::with_capacity(nst7);
    for s in &sys7.surfaces {
        flat_c.extend_from_slice(&s.chord);
        flat_t.extend_from_slice(&s.twist);
        flat_m.extend_from_slice(&s.camber);
    }

    for it in 1..=180 {
        let (loss_it, mv_it, gc, gtw, gcam) = eval_obj7(&sys7)?;
        if loss_it < best_loss {
            best_loss = loss_it;
            best_metrics = mv_it;
        }
        let lr_scale = if it <= 110 { 1.0 } else { 0.40 };
        adam_update(&mut flat_c, &gc, &mut mc7, &mut vc7, it, 0.0030 * lr_scale, 0.85, 0.99);
        adam_update(&mut flat_t, &gtw, &mut mt7, &mut vt7, it, 0.0040 * lr_scale, 0.85, 0.99);
        adam_update(&mut flat_m, &gcam, &mut mm7, &mut vm7, it, 0.0018 * lr_scale, 0.85, 0.99);

        // Apply manufacturing & thickness-ratio bounds and copy back into sys7
        for i in 0..n_m {
            let c_lo = 0.08_f64.max(sys7.surfaces[0].thick[i] / 0.16);
            flat_c[i] = flat_c[i].clamp(c_lo, 0.26);
            flat_t[i] = flat_t[i].clamp((-3.0_f64).to_radians(), 8.0_f64.to_radians());
            flat_m[i] = flat_m[i].clamp(0.0, 0.05);
            sys7.surfaces[0].chord[i] = flat_c[i];
            sys7.surfaces[0].twist[i] = flat_t[i];
            sys7.surfaces[0].camber[i] = flat_m[i];
        }
        for i in 0..n_a {
            let k = n_m + i;
            let c_lo = 0.06_f64.max(sys7.surfaces[1].thick[i] / 0.16);
            flat_c[k] = flat_c[k].clamp(c_lo, 0.18);
            flat_t[k] = flat_t[k].clamp((-5.0_f64).to_radians(), 6.0_f64.to_radians());
            flat_m[k] = flat_m[k].clamp(-0.03, 0.04);
            sys7.surfaces[1].chord[i] = flat_c[k];
            sys7.surfaces[1].twist[i] = flat_t[k];
            sys7.surfaces[1].camber[i] = flat_m[k];
        }
        for i in 0..n_s {
            let k = n_m + n_a + i;
            let c_lo = 0.13_f64.max(sys7.surfaces[2].thick[i] / 0.14);
            flat_c[k] = flat_c[k].clamp(c_lo, 0.28);
            sys7.surfaces[2].chord[i] = flat_c[k];
        }
    }
    let (loss_fin, mv_fin, _, _, _) = eval_obj7(&sys7)?;
    if loss_fin < best_loss {
        best_metrics = mv_fin;
    }

    let drag_drop7 = (1.0 - best_metrics.drag_total_n / dtot_init7) * 100.0;
    let mr_drop7 = (1.0 - best_metrics.m_root_nm / mr_init7) * 100.0;
    let t7_ok = m7_init.cav_pen_m2 > 1.0e-4
        && (best_metrics.lift_n - l_target7).abs() / l_target7 < 0.01
        && best_metrics.pitch_m_nm.abs() < 20.0
        && best_metrics.d_my_d_alpha_nm_rad > 0.95 * dmy_min7
        && best_metrics.cav_pen_m2 < 1.0e-5
        && mr_drop7 > 10.0
        && drag_drop7 > 15.0
        && best_metrics.l_over_d > m7_init.l_over_d + 3.0;
    let t7_msg = format!(
        "Test 7 35kt 3-surface T-foil @grad co-design: D_drop={drag_drop7:.1}% (>15%), L/D={:.2}->{:.2}, Mroot_drop={mr_drop7:.1}%, My={:+.1} N*m, cav={:.2e}",
        m7_init.l_over_d, best_metrics.l_over_d, best_metrics.pitch_m_nm, best_metrics.cav_pen_m2
    );
    checks.push(if t7_ok { CheckLine::pass(t7_msg) } else { CheckLine::fail(t7_msg) });

    let json_result = json!({
        "test_1_elliptic": {
            "ar": ar,
            "cl": m_ell.cl,
            "cl_helmbold": cl_helm,
            "cl_rel_err": err_cl,
            "cdi": m_ell.cd_i,
            "cdi_prandtl": cdi_exact,
            "cdi_rel_err": err_cdi,
            "oswald_e": e_oswald,
        },
        "test_2_fd_vjp_max_rel": t2_max_rel,
        "test_3_prandtl_opt": {
            "di_drop_pct": di_drop3,
            "oswald_e": e_opt3,
        },
        "test_4_hydro_struct_opt": {
            "mroot_drop_pct": mr_red4,
            "taper": taper4,
        },
        "test_5_multifoil": {
            "single_wing_rel_err": rel5_1,
            "downwash_loss_n": downwash_loss,
            "dmy_dalpha_fd_rel_err": max_stab_rel,
        },
        "test_6_multifoil_fd_vjp_max_rel": t6_max_rel,
        "test_7_tfoil_codesign": {
            "baseline_drag_n": dtot_init7,
            "optimized_drag_n": best_metrics.drag_total_n,
            "drag_drop_pct": drag_drop7,
            "baseline_l_over_d": m7_init.l_over_d,
            "optimized_l_over_d": best_metrics.l_over_d,
            "mroot_drop_pct": mr_drop7,
            "pitch_m_nm": best_metrics.pitch_m_nm,
            "dmy_dalpha_nm_rad": best_metrics.d_my_d_alpha_nm_rad,
            "cav_pen_m2": best_metrics.cav_pen_m2,
        }
    });

    Ok((backend_name, checks, json_result))
}
