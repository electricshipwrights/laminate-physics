//! First-principles verification suite for 2nd-order finite-depth Stokes + Wheeler-stretched
//! incident wave kinematics in `stdlib/waves.lam` and `lam_hullwave/hullwave_coupled.lay`
//! (`stokes2` suite, replacing `scripts/validate_hullwave_stokes2.py`).

use std::f64::consts::PI;

use lam_artifacts::MeshArtifact;
use lam_gen_hullwave as hw;
use lam_gen_hullwave_coupled as hwc;
use lam_gen_hullwave_rk4 as hwrk4;
use lam_rt::Runtime;
use lam_sdf::{MeshSdfBaker, SdfBakeConfig};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, max_or_nan};

const GRAV: f64 = 9.81;

fn stokes2_exact_dd(amp: f64, k: f64, omega: f64, h: f64, psi: f64) -> (f64, f64) {
    let kh = k * h;
    let ch = kh.cosh();
    let sh = kh.sinh();
    let c_eta2 = ch * (2.0 + (2.0 * kh).cosh()) / (4.0 * sh.powi(3));
    let c_phi2 = (3.0 / 8.0) * (2.0 * kh).cosh() / sh.powi(4);
    let eta = amp * psi.cos() + c_eta2 * k * amp * amp * (2.0 * psi).cos();
    let phi_s = (GRAV * amp / omega) * psi.sin() + omega * amp * amp * (0.5 + c_phi2) * (2.0 * psi).sin();
    (eta, phi_s)
}

fn stokes2_wheeler_vel(amp: f64, k: f64, omega: f64, h: f64, z: f64, psi: f64) -> (f64, f64) {
    let (eta, _) = stokes2_exact_dd(amp, k, omega, h, psi);
    let zp = ((z - eta) * h / (h + eta).max(0.1 * h)).clamp(-h, 0.0);
    let kh = k * h;
    let kzh = k * (zp + h);
    let c1 = (GRAV * amp * k / omega) / kh.cosh();
    let uh1 = c1 * kzh.cosh() * psi.cos();
    let uz1 = c1 * kzh.sinh() * psi.sin();
    let c2 = (3.0 / 4.0) * k * omega * amp * amp / kh.sinh().powi(4);
    let uh2 = c2 * (2.0 * kzh).cosh() * (2.0 * psi).cos();
    let uz2 = c2 * (2.0 * kzh).sinh() * (2.0 * psi).sin();
    (uh1 + uh2, uz1 + uz2)
}

/// Probes compiled `waveStokes2OrbitalVelPre` at `(x=0, y=0, z)` with `phase=psi`, `beta=0`
/// via `hw1_cutcell_stokes2_wave_rhs_f64` using 3 synthetic unit-area probe cells (`hullS = -e_i`).
fn probe_wheeler_vel(
    rt: &Runtime,
    k_c: &hwc::HullwaveCoupledKernels,
    amp: f64,
    wk: f64,
    omega: f64,
    h: f64,
    z: f64,
    psi: f64,
) -> Result<[f64; 3], String> {
    let mk_cell = |sx: f64, sy: f64, sz: f64| hwc::HwCutCellData_lay_F64 {
        act: 1.0,
        hullXB: hwc::Vec3_F64 { x: 0.0, y: 0.0, z },
        hullS: hwc::Vec3_F64 { x: sx, y: sy, z: sz },
        ..hwc::HwCutCellData_lay_F64::default()
    };
    let cells = [mk_cell(-1.0, 0.0, 0.0), mk_cell(0.0, -1.0, 0.0), mk_cell(0.0, 0.0, -1.0)];
    let cut_buf = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
    let phi_d = rt.buffer_from_slice(&[0.0_f64]).map_err(|e| e.to_string())?;
    let zero_v = hwc::Vec3_F64 { x: 0.0, y: 0.0, z: 0.0 };
    let out = k_c
        .hw1_cutcell_stokes2_wave_rhs_f64(
            &cut_buf,
            &phi_d,
            zero_v,
            zero_v,
            zero_v,
            amp,
            wk,
            omega,
            0.0,
            psi,
            1.0,
            0.0,
            0.0,
            h,
            GRAV,
            hwc::Tuple2::new(1, hwc::Tuple2_2::new(1, 3)),
            0,
        )
        .map_err(|e| e.to_string())?;
    let sl = out.as_slice();
    Ok([sl[0], sl[1], sl[2]])
}

/// Exact spectral derivative `df/dx` of a periodic real signal sampled uniformly on `[0, period)`.
fn periodic_spectral_deriv(f: &[f64], period: f64) -> Vec<f64> {
    let n = f.len();
    let nf = n as f64;
    let two_pi = 2.0 * PI;
    let mut re = vec![0.0_f64; n];
    let mut im = vec![0.0_f64; n];
    for k in 0..n {
        let mut sr = 0.0;
        let mut si = 0.0;
        let angle_k = -two_pi * (k as f64) / nf;
        for (j, &fj) in f.iter().enumerate() {
            let (s, c) = (angle_k * (j as f64)).sin_cos();
            sr += fj * c;
            si += fj * s;
        }
        // Multiply by i * omega_k (zeroing Nyquist mode for even n)
        let k_signed = if k * 2 < n {
            k as f64
        } else if k * 2 == n {
            0.0
        } else {
            (k as f64) - nf
        };
        let omega_k = two_pi * k_signed / period;
        re[k] = -omega_k * si;
        im[k] = omega_k * sr;
    }
    let mut df = vec![0.0_f64; n];
    for j in 0..n {
        let mut acc = 0.0;
        let angle_j = two_pi * (j as f64) / nf;
        for k in 0..n {
            let (s, c) = (angle_j * (k as f64)).sin_cos();
            acc += re[k] * c - im[k] * s;
        }
        df[j] = acc / nf;
    }
    df
}

fn sphere_mesh(radius: f64, n_lat: usize, n_lon: usize) -> MeshArtifact {
    let pt = |i: usize, j: usize| -> [f64; 3] {
        let theta = PI * (i as f64) / (n_lat as f64);
        let phi = 2.0 * PI * ((j % n_lon) as f64) / (n_lon as f64);
        let st = theta.sin();
        [radius * st * phi.cos(), radius * st * phi.sin(), radius * theta.cos()]
    };
    let mut tris = Vec::with_capacity(2 * n_lat * n_lon);
    for i in 0..n_lat {
        for j in 0..n_lon {
            let p00 = pt(i, j);
            let p10 = pt(i + 1, j);
            let p11 = pt(i + 1, j + 1);
            let p01 = pt(i, j + 1);
            if i > 0 {
                tris.push([p00[0], p00[1], p00[2], p10[0], p10[1], p10[2], p01[0], p01[1], p01[2]]);
            }
            if i + 1 < n_lat {
                tris.push([p10[0], p10[1], p10[2], p11[0], p11[1], p11[2], p01[0], p01[1], p01[2]]);
            }
        }
    }
    MeshArtifact::from_tris_f64("stokes2_sphere", &tris)
}

fn copy_cutcell_to_coupled(src: &hw::HwCutCellData_lay_F64) -> hwc::HwCutCellData_lay_F64 {
    hwc::HwCutCellData_lay_F64 {
        cx: hwc::Complex_F64 { re: src.cx.re, im: src.cx.im },
        cy: hwc::Complex_F64 { re: src.cy.re, im: src.cy.im },
        cz: hwc::Complex_F64 { re: src.cz.re, im: src.cz.im },
        cXs: src.cXs,
        cYs: src.cYs,
        dex: src.dex,
        act: src.act,
        phiSdf: src.phiSdf,
        hullS: hwc::Vec3_F64 { x: src.hullS.x, y: src.hullS.y, z: src.hullS.z },
        hullXB: hwc::Vec3_F64 { x: src.hullXB.x, y: src.hullXB.y, z: src.hullXB.z },
        hullNB: hwc::Vec3_F64 { x: src.hullNB.x, y: src.hullNB.y, z: src.hullNB.z },
    }
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let k_hw = hw::HullwaveKernels::new(&rt).map_err(|e| e.to_string())?;
    let k_rk4 = hwrk4::HullwaveRk4Kernels::new(&rt).map_err(|e| e.to_string())?;
    let k_c = hwc::HullwaveCoupledKernels::new(&rt).map_err(|e| e.to_string())?;
    let sdf_baker = MeshSdfBaker::new(&rt)?;

    let mut checks = Vec::new();

    // --- S1a: Exact Dean & Dalrymple (1991) cosh/sinh parity across kh in [0.8..10] ---
    let mut max_fs_err = 0.0_f64;
    let mut max_vel_err = 0.0_f64;
    let mut max_bot_w = 0.0_f64;
    let x0_buf = rt.buffer_from_slice(&[0.0_f64]).map_err(|e| e.to_string())?;
    let y0_buf = rt.buffer_from_slice(&[0.0_f64]).map_err(|e| e.to_string())?;
    let fs1_buf = rt.buffer_from_slice(&[0_i32]).map_err(|e| e.to_string())?;
    for kh_target in [0.8_f64, 1.5, 3.0, 10.0] {
        let wk = 1.5;
        let h = kh_target / wk;
        let omega = (GRAV * wk * kh_target.tanh()).sqrt();
        let amp = 0.08 / wk;
        for psi in [0.0_f64, 0.45, 1.2, 2.1, PI] {
            let (eta_dd, phi_dd) = stokes2_exact_dd(amp, wk, omega, h, psi);
            let fs_out = k_c
                .hw_stokes2_wave_target_f64(
                    &x0_buf,
                    &y0_buf,
                    &fs1_buf,
                    amp,
                    wk,
                    omega,
                    0.0,
                    psi,
                    0.0,
                    0.0,
                    h,
                    GRAV,
                    hwc::Tuple2_2::new(1, 1),
                )
                .map_err(|e| e.to_string())?;
            let eta_k = fs_out.as_slice()[0].re;
            let phi_k = fs_out.as_slice()[0].im;
            max_fs_err = max_or_nan(
                max_fs_err,
                max_or_nan((eta_k - eta_dd).abs(), (phi_k - phi_dd).abs()),
            );

            for z_rel in [-h, -0.5 * h, 0.0, 0.5 * eta_dd.max(0.0)] {
                let vel = probe_wheeler_vel(&rt, &k_c, amp, wk, omega, h, z_rel, psi)?;
                let (uh_dd, uz_dd) = stokes2_wheeler_vel(amp, wk, omega, h, z_rel, psi);
                max_vel_err = max_or_nan(
                    max_vel_err,
                    max_or_nan(
                        (vel[0] - uh_dd).abs(),
                        max_or_nan((vel[2] - uz_dd).abs(), vel[1].abs()),
                    ),
                );
                if (z_rel + h).abs() < 1.0e-12 {
                    max_bot_w = max_or_nan(max_bot_w, vel[2].abs());
                }
            }
        }
    }
    checks.push(CheckLine::check(
        max_fs_err.is_finite()
            && max_vel_err.is_finite()
            && max_bot_w.is_finite()
            && max_fs_err < 1.0e-13
            && max_vel_err < 1.0e-13
            && max_bot_w < 1.0e-14,
        format!("S1a Dean-Dalrymple parity (kh in [0.8..10]): fs_err={max_fs_err:.2e}, vel_err={max_vel_err:.2e}, seabed |w|={max_bot_w:.2e}"),
    ));

    // --- S1b: Wheeler clamping for z = eta, z > eta, z < -h, and k == 0 guard ---
    let (k_st, h_st) = (2.0_f64, 3.0_f64);
    let om_st = (GRAV * k_st * (k_st * h_st).tanh()).sqrt();
    let amp_st = 0.20 / k_st;
    let (eta_cr, _) = stokes2_exact_dd(amp_st, k_st, om_st, h_st, 0.0);
    let v_cr = probe_wheeler_vel(&rt, &k_c, amp_st, k_st, om_st, h_st, eta_cr, 0.0)?;
    let v_above = probe_wheeler_vel(&rt, &k_c, amp_st, k_st, om_st, h_st, eta_cr + 0.5, 0.0)?;
    let v_below = probe_wheeler_vel(&rt, &k_c, amp_st, k_st, om_st, h_st, -h_st - 0.5, 0.5)?;
    let v_k0 = probe_wheeler_vel(&rt, &k_c, 0.1, 0.0, 1.0, 2.0, -0.5, 0.7)?;
    let fs_k0 = k_c
        .hw_stokes2_wave_target_f64(
            &x0_buf, &y0_buf, &fs1_buf, 0.1, 0.0, 1.0, 0.0, 0.7, 0.0, 0.0, 2.0, GRAV,
            hwc::Tuple2_2::new(1, 1),
        )
        .map_err(|e| e.to_string())?;
    let fs_k0_val = fs_k0.as_slice()[0];
    let s1b_ok = (v_above[0] - v_cr[0]).abs() < 1.0e-14
        && v_below[2].abs() < 1.0e-14
        && v_k0[0].abs() < 1.0e-14
        && v_k0[1].abs() < 1.0e-14
        && v_k0[2].abs() < 1.0e-14
        && (fs_k0_val.re - 0.1 * 0.7_f64.cos()).abs() < 1.0e-13
        && (fs_k0_val.im - (GRAV * 0.1 / 1.0) * 0.7_f64.sin()).abs() < 1.0e-13;
    checks.push(CheckLine::check(
        s1b_ok,
        format!(
            "S1b Wheeler guards: |u(z>eta)-u(z=eta)|={:.2e}, |w(z<-h)|={:.2e}, k=0 |u|={:.2e}",
            (v_above[0] - v_cr[0]).abs(),
            v_below[2].abs(),
            v_k0[0].abs()
        ),
    ));

    // --- S1c: Compiled-kernel Zakharov nonlinear kinematic & dynamic free-surface BC order ---
    let k_bc = 1.5_f64;
    let h_bc = 1.2_f64; // kh = 1.8 (intermediate depth)
    let kh_bc = k_bc * h_bc;
    let om_bc = (GRAV * k_bc * kh_bc.tanh()).sqrt();
    let nx_bc = 64usize;
    let lam_bc = 2.0 * PI / k_bc;
    let x_bc: Vec<f64> = (0..nx_bc)
        .map(|i| lam_bc * (i as f64) / (nx_bc as f64))
        .collect();
    let x_bc_buf = rt.buffer_from_slice(&x_bc).map_err(|e| e.to_string())?;
    let y_bc_buf = rt.buffer_from_slice(&[0.0_f64]).map_err(|e| e.to_string())?;
    let fs_bc_buf = rt.buffer_from_slice(&vec![0_i32; nx_bc]).map_err(|e| e.to_string())?;
    let dt_fd = 1.0e-5_f64;
    let steepnesses = [0.02_f64, 0.04, 0.08];
    let ch = kh_bc.cosh();
    let sh4 = kh_bc.sinh().powi(4);

    let mut r_kin_a = Vec::new();
    let mut r_kin_s = Vec::new();
    let mut r_dyn_a = Vec::new();
    let mut r_dyn_s = Vec::new();

    for &ka in &steepnesses {
        let a = ka / k_bc;
        let run_st2_t = |tv: f64| -> Result<(Vec<f64>, Vec<f64>), String> {
            let out = k_c
                .hw_stokes2_wave_target_f64(
                    &x_bc_buf,
                    &y_bc_buf,
                    &fs_bc_buf,
                    a,
                    k_bc,
                    om_bc,
                    0.0,
                    0.0,
                    tv,
                    0.0,
                    h_bc,
                    GRAV,
                    hwc::Tuple2_2::new(nx_bc as i32, 1),
                )
                .map_err(|e| e.to_string())?;
            let sl = out.as_slice();
            Ok((sl.iter().map(|c| c.re).collect(), sl.iter().map(|c| c.im).collect()))
        };

        let (eta_s0, phi_s0) = run_st2_t(0.0)?;
        let (eta_sp, phi_sp) = run_st2_t(dt_fd)?;
        let (eta_sm, phi_sm) = run_st2_t(-dt_fd)?;
        let eta_x_s = periodic_spectral_deriv(&eta_s0, lam_bc);
        let phi_x_s = periodic_spectral_deriv(&phi_s0, lam_bc);

        let mut rk_a_sq = 0.0;
        let mut rk_s_sq = 0.0;
        let mut rd_a_vec = Vec::with_capacity(nx_bc);
        let mut rd_s_vec = Vec::with_capacity(nx_bc);
        let c2p = (3.0 / 8.0) * om_bc * a * a / sh4;

        for i in 0..nx_bc {
            let psi = k_bc * x_bc[i];
            let (s_psi, c_psi) = psi.sin_cos();
            let eta_a0 = a * c_psi;
            let deta_dt_a = om_bc * a * s_psi;
            let dphi_dt_a = -GRAV * a * c_psi;
            let eta_x_a = -k_bc * a * s_psi;
            let phi_x_a = (GRAV * a * k_bc / om_bc) * c_psi;

            let deta_dt_s = (eta_sp[i] - eta_sm[i]) / (2.0 * dt_fd);
            let dphi_dt_s = (phi_sp[i] - phi_sm[i]) / (2.0 * dt_fd);

            let w_a = (GRAV * a * k_bc / om_bc) * (k_bc * (eta_a0 + h_bc)).sinh() / ch * s_psi;
            let w_s = (GRAV * a * k_bc / om_bc) * (k_bc * (eta_s0[i] + h_bc)).sinh() / ch * s_psi
                + 2.0 * k_bc * c2p * (2.0 * k_bc * (eta_s0[i] + h_bc)).sinh() * (2.0 * psi).sin();

            let rka = deta_dt_a - (1.0 + eta_x_a * eta_x_a) * w_a + eta_x_a * phi_x_a;
            let rks = deta_dt_s - (1.0 + eta_x_s[i] * eta_x_s[i]) * w_s + eta_x_s[i] * phi_x_s[i];
            rk_a_sq += rka * rka;
            rk_s_sq += rks * rks;

            rd_a_vec.push(dphi_dt_a + GRAV * eta_a0 + 0.5 * phi_x_a * phi_x_a - 0.5 * (1.0 + eta_x_a * eta_x_a) * w_a * w_a);
            rd_s_vec.push(dphi_dt_s + GRAV * eta_s0[i] + 0.5 * phi_x_s[i] * phi_x_s[i] - 0.5 * (1.0 + eta_x_s[i] * eta_x_s[i]) * w_s * w_s);
        }
        let mean_a = rd_a_vec.iter().sum::<f64>() / (nx_bc as f64);
        let mean_s = rd_s_vec.iter().sum::<f64>() / (nx_bc as f64);
        let rd_a_sq: f64 = rd_a_vec.iter().map(|v| (v - mean_a).powi(2)).sum();
        let rd_s_sq: f64 = rd_s_vec.iter().map(|v| (v - mean_s).powi(2)).sum();

        r_kin_a.push((rk_a_sq / (nx_bc as f64)).sqrt() / (om_bc * a));
        r_kin_s.push((rk_s_sq / (nx_bc as f64)).sqrt() / (om_bc * a));
        r_dyn_a.push((rd_a_sq / (nx_bc as f64)).sqrt() / (GRAV * a));
        r_dyn_s.push((rd_s_sq / (nx_bc as f64)).sqrt() / (GRAV * a));
    }

    let log_r = (steepnesses[0] / steepnesses[1]).ln();
    let pk_a = (r_kin_a[0] / r_kin_a[1]).ln() / log_r + 1.0;
    let pk_s = (r_kin_s[0] / r_kin_s[1]).ln() / log_r + 1.0;
    let pd_a = (r_dyn_a[0] / r_dyn_a[1]).ln() / log_r + 1.0;
    let pd_s = (r_dyn_s[0] / r_dyn_s[1]).ln() / log_r + 1.0;
    let s1_ok = pk_s > pk_a + 0.85
        && pd_s > pd_a + 0.85
        && r_kin_s[2] < 0.20 * r_kin_a[2]
        && r_dyn_s[2] < 0.20 * r_dyn_a[2];
    checks.push(CheckLine::check(
        s1_ok,
        format!(
            "S1c Zakharov nonlinear BC order (kA=0.02..0.08): kin p={pk_s:.2} vs Airy {pk_a:.2}, dyn p={pd_s:.2} vs Airy {pd_a:.2}"
        ),
    ));

    // --- S2: Compiled HullWave Kernels (hw_stokes2_wave_target & hw1_cutcell_stokes2_wave_rhs) ---
    let (nx, ny, nz) = (11usize, 9usize, 6usize);
    let n = nx * ny * nz;
    let nf = nx * ny;
    let h_depth = 0.85_f64;
    let x: Vec<f64> = (0..nx).map(|i| -0.8 + 1.6 * (i as f64) / ((nx - 1) as f64)).collect();
    let y: Vec<f64> = (0..ny).map(|i| -0.6 + 1.2 * (i as f64) / ((ny - 1) as f64)).collect();
    let sig: Vec<f64> = (0..nz).map(|i| -1.0 + (i as f64) / ((nz - 1) as f64)).collect();
    let x_buf = rt.buffer_from_slice(&x).map_err(|e| e.to_string())?;
    let y_buf = rt.buffer_from_slice(&y).map_err(|e| e.to_string())?;
    let sig_buf = rt.buffer_from_slice(&sig).map_err(|e| e.to_string())?;
    let fs_shape = rt.buffer_from_slice(&vec![0_i32; nf]).map_err(|e| e.to_string())?;
    let grid_shape = rt.buffer_from_slice(&vec![0_i32; n]).map_err(|e| e.to_string())?;

    let k_w = 2.0 * PI / 1.4;
    let om_w = (GRAV * k_w * (k_w * h_depth).tanh()).sqrt();
    let amp_w = 0.15 / k_w;
    let st2_tgt = k_c
        .hw_stokes2_wave_target_f64(
            &x_buf,
            &y_buf,
            &fs_shape,
            amp_w,
            k_w,
            om_w,
            PI,
            0.0,
            0.0,
            0.0,
            h_depth,
            GRAV,
            hwc::Tuple2_2::new(nx as i32, ny as i32),
        )
        .map_err(|e| e.to_string())?;
    let eta_t: Vec<f64> = st2_tgt.as_slice().iter().map(|c| c.re).collect();
    let phi_t: Vec<f64> = st2_tgt.as_slice().iter().map(|c| c.im).collect();
    let eta_finite = eta_t.iter().all(|v| v.is_finite()) && phi_t.iter().all(|v| v.is_finite());
    let crest = eta_t.iter().copied().fold(f64::NEG_INFINITY, max_or_nan);
    let trough = -eta_t
        .iter()
        .map(|&v| -v)
        .fold(f64::NEG_INFINITY, max_or_nan);
    let asym = crest / trough.abs().max(1.0e-12);
    checks.push(CheckLine::check(
        eta_finite && asym.is_finite() && asym > 1.12,
        format!("S2a Stokes-2 crest/trough asymmetry (kA=0.15): crest={crest:+.4} m, trough={trough:+.4} m, ratio={asym:.3} (>1.12)"),
    ));

    // Deep-water overflow-free F32 vs F64 parity at kh = 50
    let h_deep = 50.0 / k_w;
    let om_deep = (GRAV * k_w).sqrt();
    let x_f32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let y_f32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
    let x_f32_buf = rt.buffer_from_slice(&x_f32).map_err(|e| e.to_string())?;
    let y_f32_buf = rt.buffer_from_slice(&y_f32).map_err(|e| e.to_string())?;
    let st2_deep_f64 = k_c
        .hw_stokes2_wave_target_f64(
            &x_buf,
            &y_buf,
            &fs_shape,
            amp_w,
            k_w,
            om_deep,
            PI,
            0.1,
            0.2,
            0.0,
            h_deep,
            GRAV,
            hwc::Tuple2_2::new(nx as i32, ny as i32),
        )
        .map_err(|e| e.to_string())?;
    let st2_deep_f32 = k_c
        .hw_stokes2_wave_target_f32(
            &x_f32_buf,
            &y_f32_buf,
            &fs_shape,
            amp_w as f32,
            k_w as f32,
            om_deep as f32,
            PI as f32,
            0.1,
            0.2,
            0.0,
            h_deep as f32,
            GRAV as f32,
            hwc::Tuple2_2::new(nx as i32, ny as i32),
        )
        .map_err(|e| e.to_string())?;
    let mut deep_err = 0.0_f64;
    let mut deep_finite = true;
    for (c32, c64) in st2_deep_f32.as_slice().iter().zip(st2_deep_f64.as_slice().iter()) {
        if !c32.re.is_finite() || !c32.im.is_finite() || !c64.re.is_finite() || !c64.im.is_finite() {
            deep_finite = false;
        }
        deep_err = max_or_nan(
            deep_err,
            max_or_nan(
                (c32.re as f64 - c64.re).abs(),
                (c32.im as f64 - c64.im).abs(),
            ),
        );
    }
    checks.push(CheckLine::check(
        deep_finite && deep_err.is_finite() && deep_err < 1.0e-5,
        format!("S2b Deep-water kh=50 F32 vs F64 parity: max_abs_err={deep_err:.3e} (<1e-5, finite={deep_finite})"),
    ));

    // Surface-piercing sphere cut-cell operator with wavy crest eta > 0
    let sph_mesh = sphere_mesh(0.38, 16, 24);
    let (brick, _) = sdf_baker.bake_mesh(
        &sph_mesh,
        &SdfBakeConfig {
            resolution: 32,
            sym_axis: 1,
            ..SdfBakeConfig::default()
        },
    )?;
    let pool_f64: Vec<f64> = brick.pool.iter().map(|&v| v as f64).collect();
    let coarse_f64: Vec<f64> = brick.coarse.iter().map(|&v| v as f64).collect();
    let pool_buf = rt.buffer_from_slice(&pool_f64).map_err(|e| e.to_string())?;
    let slots_buf = rt.buffer_from_slice(&brick.slots).map_err(|e| e.to_string())?;
    let coarse_buf = rt.buffer_from_slice(&coarse_f64).map_err(|e| e.to_string())?;
    let m = &brick.meta;
    let cg = [0.0_f64, 0.0, -0.05];

    let rk4_bdims = hwrk4::SdfTwoLevelDims {
        nx: m.dims[0] as i32,
        ny: m.dims[1] as i32,
        nz: m.dims[2] as i32,
        blockSize: m.block_size as i32,
        bdx: m.block_dims[0] as i32,
        bdy: m.block_dims[1] as i32,
        bdz: m.block_dims[2] as i32,
        cnx: m.coarse.dims[0] as i32,
        cny: m.coarse.dims[1] as i32,
        cnz: m.coarse.dims[2] as i32,
        symAxis: m.sym_axis,
    };
    let rk4_bgeom = hwrk4::SdfTwoLevelGeom_lay_F64 {
        fineOrigin: hwrk4::Vec3_F64 { x: m.origin[0], y: m.origin[1], z: m.origin[2] },
        fineSpacing: hwrk4::Vec3_F64 { x: m.spacing[0], y: m.spacing[1], z: m.spacing[2] },
        coarseOrigin: hwrk4::Vec3_F64 { x: m.coarse.origin[0], y: m.coarse.origin[1], z: m.coarse.origin[2] },
        coarseSpacing: hwrk4::Vec3_F64 { x: m.coarse.spacing[0], y: m.coarse.spacing[1], z: m.coarse.spacing[2] },
        symValue: m.sym_value,
    };
    let rk4_pose = hwrk4::SdfPose_lay_F64 {
        cg: hwrk4::Vec3_F64 { x: cg[0], y: cg[1], z: cg[2] },
        pivot: hwrk4::Vec3_F64 { x: 0.0, y: 0.0, z: 0.0 },
        quat: hwrk4::Quat2x2_F64 {
            wx: hwrk4::Complex_F64 { re: 1.0, im: 0.0 },
            yz: hwrk4::Complex_F64 { re: 0.0, im: 0.0 },
        },
        demihullOffset: 0.0,
    };
    let eta_buf = rt.buffer_from_slice(&eta_t).map_err(|e| e.to_string())?;
    let phi_buf = rt.buffer_from_slice(&phi_t).map_err(|e| e.to_string())?;
    let wp = k_rk4
        .hw_fs_waterplane_fill_f64(
            &eta_buf,
            &phi_buf,
            &x_buf,
            &y_buf,
            hwrk4::Tuple2::new(nx as i32, ny as i32),
            &pool_buf,
            &slots_buf,
            &coarse_buf,
            rk4_bdims,
            rk4_bgeom,
            rk4_pose,
            0,
        )
        .map_err(|e| e.to_string())?;
    let wp_eta: Vec<f64> = wp.as_slice().iter().map(|w| w.eta).collect();
    let wp_phi: Vec<f64> = wp.as_slice().iter().map(|w| w.phiS).collect();
    let wp_eta_buf = rt.buffer_from_slice(&wp_eta).map_err(|e| e.to_string())?;
    let wp_phi_buf = rt.buffer_from_slice(&wp_phi).map_err(|e| e.to_string())?;

    let hw_bdims = hw::SdfTwoLevelDims {
        nx: rk4_bdims.nx,
        ny: rk4_bdims.ny,
        nz: rk4_bdims.nz,
        blockSize: rk4_bdims.blockSize,
        bdx: rk4_bdims.bdx,
        bdy: rk4_bdims.bdy,
        bdz: rk4_bdims.bdz,
        cnx: rk4_bdims.cnx,
        cny: rk4_bdims.cny,
        cnz: rk4_bdims.cnz,
        symAxis: rk4_bdims.symAxis,
    };
    let hw_bgeom = hw::SdfTwoLevelGeom_lay_F64 {
        fineOrigin: hw::Vec3_F64 { x: m.origin[0], y: m.origin[1], z: m.origin[2] },
        fineSpacing: hw::Vec3_F64 { x: m.spacing[0], y: m.spacing[1], z: m.spacing[2] },
        coarseOrigin: hw::Vec3_F64 { x: m.coarse.origin[0], y: m.coarse.origin[1], z: m.coarse.origin[2] },
        coarseSpacing: hw::Vec3_F64 { x: m.coarse.spacing[0], y: m.coarse.spacing[1], z: m.coarse.spacing[2] },
        symValue: m.sym_value,
    };
    let hw_pose = hw::SdfPose_lay_F64 {
        cg: hw::Vec3_F64 { x: cg[0], y: cg[1], z: cg[2] },
        pivot: hw::Vec3_F64 { x: 0.0, y: 0.0, z: 0.0 },
        quat: hw::Quat2x2_F64 {
            wx: hw::Complex_F64 { re: 1.0, im: 0.0 },
            yz: hw::Complex_F64 { re: 0.0, im: 0.0 },
        },
        demihullOffset: 0.0,
    };
    let cut_hw = k_hw
        .hw1_cutcell_assemble_f64(
            &x_buf,
            &y_buf,
            &sig_buf,
            &wp_eta_buf,
            &grid_shape,
            h_depth,
            hw::Tuple2::new(nx as i32, hw::Tuple2_2::new(ny as i32, nz as i32)),
            &pool_buf,
            &slots_buf,
            &coarse_buf,
            hw_bdims,
            hw_bgeom,
            hw_pose,
        )
        .map_err(|e| e.to_string())?;
    let cut_c_vec: Vec<hwc::HwCutCellData_lay_F64> =
        cut_hw.as_slice().iter().map(copy_cutcell_to_coupled).collect();
    let cut_c_buf = rt.buffer_from_slice(&cut_c_vec).map_err(|e| e.to_string())?;

    let u_body = hwc::Vec3_F64 { x: 0.8, y: 0.0, z: 0.05 };
    let omega_b = hwc::Vec3_F64 { x: 0.0, y: -0.1, z: 0.0 };
    let x_g = hwc::Vec3_F64 { x: cg[0], y: cg[1], z: cg[2] };
    let dims3 = hwc::Tuple2::new(nx as i32, hwc::Tuple2_2::new(ny as i32, nz as i32));

    // S2c: Exact 0-ULP parity when waveFade == 0 OR waveAmp == 0
    let mut zero_diffs = Vec::new();
    for (amp_z, fade_z) in [(amp_w, 0.0_f64), (0.0_f64, 1.0_f64)] {
        let ra = k_c
            .hw1_cutcell_wave_rhs_f64(
                &cut_c_buf, &wp_phi_buf, u_body, omega_b, x_g,
                amp_z, k_w, om_w, PI, 0.0, fade_z, 0.1, 0.0, h_depth, GRAV, dims3, 1,
            )
            .map_err(|e| e.to_string())?;
        let rs = k_c
            .hw1_cutcell_stokes2_wave_rhs_f64(
                &cut_c_buf, &wp_phi_buf, u_body, omega_b, x_g,
                amp_z, k_w, om_w, PI, 0.0, fade_z, 0.1, 0.0, h_depth, GRAV, dims3, 1,
            )
            .map_err(|e| e.to_string())?;
        let max_d = ra
            .as_slice()
            .iter()
            .zip(rs.as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, max_or_nan);
        zero_diffs.push(max_d);
    }
    checks.push(CheckLine::check(
        zero_diffs[0].is_finite() && zero_diffs[1].is_finite() && zero_diffs[0] == 0.0 && zero_diffs[1] == 0.0,
        format!(
            "S2c Zero-amplitude & zero-fade 0-ULP RHS parity (Stokes2 vs Airy): fade0={:.2e}, amp0={:.2e}",
            zero_diffs[0], zero_diffs[1]
        ),
    ));

    // S2d: O((kA)^2) convergence to Airy as kA -> 0 (small-amplitude linear limit)
    let mut diffs_lin = Vec::new();
    for a_small in [1.0e-3_f64, 1.0e-4_f64] {
        let ra = k_c
            .hw1_cutcell_wave_rhs_f64(
                &cut_c_buf, &wp_phi_buf, u_body, omega_b, x_g,
                a_small, k_w, om_w, PI, 0.2, 1.0, 0.1, 0.0, h_depth, GRAV, dims3, 1,
            )
            .map_err(|e| e.to_string())?;
        let rs = k_c
            .hw1_cutcell_stokes2_wave_rhs_f64(
                &cut_c_buf, &wp_phi_buf, u_body, omega_b, x_g,
                a_small, k_w, om_w, PI, 0.2, 1.0, 0.1, 0.0, h_depth, GRAV, dims3, 1,
            )
            .map_err(|e| e.to_string())?;
        let norm = ra
            .as_slice()
            .iter()
            .zip(rs.as_slice().iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        diffs_lin.push(norm / a_small);
    }
    let ratio_lin = diffs_lin[0] / diffs_lin[1].max(1.0e-30);
    checks.push(CheckLine::check(
        ratio_lin > 9.0 && ratio_lin < 11.0,
        format!(
            "S2d Linear limit ||rhs_st2 - rhs_airy||/A (1e-3 -> 1e-4): {:.3e} -> {:.3e} (ratio={ratio_lin:.2}, expect ~10)",
            diffs_lin[0], diffs_lin[1]
        ),
    ));

    let result = json!({
        "suite": "stokes2",
        "backend": backend_name,
        "zakharov_order": {
            "kin_airy": pk_a,
            "kin_stokes2": pk_s,
            "dyn_airy": pd_a,
            "dyn_stokes2": pd_s,
        },
        "crest_trough_asym": asym,
        "deep_kh50_f32_err": deep_err,
        "zero_parity_diffs": zero_diffs,
        "linear_limit_ratio": ratio_lin,
    });
    Ok((backend_name, checks, result))
}
