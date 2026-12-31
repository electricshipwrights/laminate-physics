//! First-principles unsteady hydrofoil VLM verification suite (`vlm_unsteady`,
//! replacing `scripts/validate_vlm_unsteady.py`):
//!
//! - **U1:** Newman (1977) / Korotkin (2009) free-surface (`imageMode = +1`) & rigid-lid
//!   (`imageMode = -1`) modal added-mass ratio `A33(h/c) / A33(inf)` + exact `A = A^T`.
//! - **U2:** Theodorsen (1935) unsteady plunging (`k = 0.10, 0.25, 0.50`) and quarter-chord
//!   offset-pivot pitching (`k = 0.25`) wing (`AR = 32`) with acceleration-split `gammaDot_0`.
//! - **U3:** Sears (1941) fixed hydrofoil in sinusoidal vertical wave gust (`k = 0.25, 0.50`).
//! - **U4:** Live coupled 4-stage RK4 + VLM free-surface rollout (`HullwaveCoupledSolver`).

use std::f64::consts::PI;

use lam_artifacts::MeshArtifact;
use lam_gen_hullwave_vlm::{
    HullwaveVlmKernels, HwVlmRing_lay_F32, HwVlmWorldPanel_lay_F32, Vec3,
};
use lam_hullwave::{
    CoupledForcedMotion, CoupledSeakeepingConfig, CoupledVlmFoilSpec, HullwaveCoupledSolver,
    TankGridSpec, TdRigidSpec,
};
use lam_hullwave::grid::sigma_nodes_stretched;
use lam_rt::{Backend, Runtime};
use lam_sdf::{MeshSdfBaker, SdfBakeConfig};
use serde_json::{Value, json};

use crate::hullwave_vlm::{make_foil_mesh, solve_steady_vlm, theodorsen_c, v3};
use crate::{CheckLine, ValidateOptions, max_or_nan};

fn min_or_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a
    } else {
        b
    }
}

const RHO_W: f64 = 1000.0;

#[derive(Clone, Copy)]
struct C64(f64, f64);

impl C64 {
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
    fn phase_deg(self) -> f64 {
        self.1.atan2(self.0).to_degrees()
    }
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        Self((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
}

fn bessel_j0_j1(x: f64) -> (f64, f64) {
    let hx = 0.5 * x;
    let hx2 = hx * hx;
    let mut j0 = 1.0_f64;
    let mut j1 = hx;
    let mut t0 = 1.0_f64;
    let mut t1 = hx;
    for m in 1..30 {
        let mf = m as f64;
        t0 *= -hx2 / (mf * mf);
        j0 += t0;
        t1 *= -hx2 / (mf * (mf + 1.0));
        j1 += t1;
    }
    (j0, j1)
}

fn sears_s(k: f64) -> C64 {
    let (j0, j1) = bessel_j0_j1(k);
    let (cr, ci) = theodorsen_c(k);
    C64(j0, -j1).mul(C64(cr, ci)).add(C64(0.0, j1))
}

fn steady_cl_alpha_3d(
    rt: &Runtime,
    k: &HullwaveVlmKernels,
    chord: f64,
    span: f64,
    nc: usize,
    ns: usize,
    u_inf: f64,
) -> Result<f64, String> {
    let alpha = 1.0_f64.to_radians();
    let (wp, te, s_ref) =
        make_foil_mesh(chord, span, nc, ns, 0.0, alpha, 0.0, false, true, false, 1.0e-4, 0.0);
    let (_, _, f_circ) = solve_steady_vlm(rt, k, &wp, &te, u_inf, 30.0 * chord)?;
    Ok(f_circ[2] / (0.5 * RHO_W * u_inf * u_inf * s_ref * alpha))
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let k = HullwaveVlmKernels::new(&rt).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let z3 = v3(0.0, 0.0, 0.0);

    let mut checks = Vec::new();

    // =========================================================================
    // U1: Free-Surface & Rigid-Lid Modal Added Mass A33(h/c) / A33(inf)
    // =========================================================================
    let (u1_ok, a33_inf, ratios_fs, ratios_lid, sym_err_u1) = {
        let (chord, span) = (0.20_f64, 2.00_f64); // AR = 10
        let (wp0, _, _) =
            make_foil_mesh(chord, span, 12, 16, 0.0, 0.0, 0.0, false, true, true, 1.0e-4, 0.0);
        let wp0_b = rt.buffer_from_slice(&wp0).map_err(|e| e.to_string())?;
        let a_inf = k
            .hw_vlm_modal_added_mass_f32(&wp0_b, z3, RHO_W as f32, 0, 0.0)
            .map_err(|e| e.to_string())?
            .to_vec();
        let a33_inf = a_inf[2 * 6 + 2] as f64;
        let a33_2d = RHO_W * PI * (0.5 * chord).powi(2) * span;
        let mut sym = 0.0_f64;
        for r in 0..6 {
            for c in 0..6 {
                sym = max_or_nan(sym, (a_inf[r * 6 + c] as f64 - a_inf[c * 6 + r] as f64).abs());
            }
        }
        let depths = [10.0_f64, 2.0, 1.0, 0.5, 0.25, 0.12, 0.03];
        let mut r_fs = Vec::with_capacity(depths.len());
        let mut r_lid = Vec::with_capacity(depths.len());
        for &hc in &depths {
            let h = hc * chord;
            let (wp_h, _, _) =
                make_foil_mesh(chord, span, 12, 16, -h, 0.0, 0.0, false, true, true, 1.0e-4, 0.0);
            let wp_hb = rt.buffer_from_slice(&wp_h).map_err(|e| e.to_string())?;
            let a_fs = k
                .hw_vlm_modal_added_mass_f32(&wp_hb, v3(0.0, 0.0, -h), RHO_W as f32, 1, 0.0)
                .map_err(|e| e.to_string())?
                .to_vec();
            let a_lid = k
                .hw_vlm_modal_added_mass_f32(&wp_hb, v3(0.0, 0.0, -h), RHO_W as f32, -1, 0.0)
                .map_err(|e| e.to_string())?
                .to_vec();
            r_fs.push((a_fs[2 * 6 + 2] as f64) / a33_inf);
            r_lid.push((a_lid[2 * 6 + 2] as f64) / a33_inf);
        }
        let mono_fs = r_fs.windows(2).all(|w| w[0].is_finite() && w[1].is_finite() && w[0] > w[1]);
        let mono_lid =
            r_lid.windows(2).all(|w| w[0].is_finite() && w[1].is_finite() && w[0] < w[1]);
        let ok = sym.is_finite()
            && sym < 1.0e-4
            && a33_inf >= 0.85 * a33_2d
            && a33_inf <= 1.02 * a33_2d
            && mono_fs
            && mono_lid
            && r_fs[0] > 0.98
            && r_fs[0] < 1.005
            && *r_fs.last().unwrap() >= 0.50
            && *r_fs.last().unwrap() <= 0.62
            && *r_lid.last().unwrap() > 2.5;
        (ok, a33_inf, r_fs, r_lid, sym)
    };
    checks.push(CheckLine::check(
        u1_ok,
        format!(
            "U1 Newman/Korotkin modal A33(h/c): A33_inf={a33_inf:.2} kg, sym={sym_err_u1:.1e}, FS=[{:.3}..{:.3}], lid_shallow={:.2}",
            ratios_fs[0],
            ratios_fs.last().unwrap(),
            ratios_lid.last().unwrap()
        ),
    ));

    // =========================================================================
    // U2: Theodorsen (1935) Unsteady Plunging & Offset-Pivot Pitching (AR = 32)
    // =========================================================================
    let (chord, ar, u_inf) = (0.25_f64, 32.0_f64, 4.0_f64);
    let span = ar * chord;
    let (nc, ns) = (12usize, 18usize);
    let (wp0, te_idx, s_ref) =
        make_foil_mesh(chord, span, nc, ns, 0.0, 0.0, 0.0, false, true, false, 1.0e-4, 0.0);
    let nb = wp0.len();
    let wp0_b = rt.buffer_from_slice(&wp0).map_err(|e| e.to_string())?;
    let te_b = rt.buffer_from_slice(&te_idx).map_err(|e| e.to_string())?;
    let u_inf_b = rt
        .buffer_from_slice(&vec![v3(u_inf, 0.0, 0.0); nb])
        .map_err(|e| e.to_string())?;
    let u_zero_b = rt.buffer_from_slice(&vec![z3; nb]).map_err(|e| e.to_string())?;
    let wake_zero_b = rt
        .alloc_zeroed::<HwVlmRing_lay_F32>(ns)
        .map_err(|e| e.to_string())?;
    let a_foil = k
        .hw_vlm_modal_added_mass_f32(&wp0_b, z3, RHO_W as f32, 0, 0.0)
        .map_err(|e| e.to_string())?
        .to_vec();
    let a33 = a_foil[2 * 6 + 2] as f64;
    let cl_alpha_3d = steady_cl_alpha_3d(&rt, &k, chord, span, nc, ns, u_inf)?;
    let ar_fac = cl_alpha_3d / (2.0 * PI);

    let mut u2a_ok = true;
    let mut u2a_max_amp = 0.0_f64;
    let mut u2a_max_ph = 0.0_f64;
    for k_red in [0.10_f64, 0.25, 0.50] {
        let omega = 2.0 * u_inf * k_red / chord;
        let period = 2.0 * PI / omega;
        let w0 = 0.02 * u_inf;
        let h0 = w0 / omega;
        let n_per_cyc = ((u_inf * period / (0.20 * chord)).ceil() as usize).max(48);
        let dt = period / (n_per_cyc as f64);
        let n_cyc = 3usize;
        let n_steps = n_cyc * n_per_cyc;
        let n_rows = ((16.0 * chord / (u_inf * dt)).ceil() as usize).max(120);
        let mut wk_b = rt
            .alloc_zeroed::<HwVlmRing_lay_F32>(n_rows * ns)
            .map_err(|e| e.to_string())?;
        let (mut head_row, mut prev_row, mut has_prev) = (0i32, 0i32, 0i32);
        let mut g_prev = vec![0.0_f32; nb];
        let mut w_prev = 0.0_f64;
        let mut has_gprev = false;
        let mut ts = Vec::with_capacity(n_steps);
        let mut f_split = Vec::with_capacity(n_steps);
        let mut f_nogdot = Vec::with_capacity(n_steps);

        for step in 0..n_steps {
            let t = (step as f64) * dt;
            let (s_om, c_om) = (omega * t).sin_cos();
            let z_t = h0 * s_om;
            let w_t = w0 * c_om;
            let az_t = -omega * w0 * s_om;

            let wp_shifted: Vec<HwVlmWorldPanel_lay_F32> = wp0
                .iter()
                .map(|p| {
                    let mut q = *p;
                    q.p0.z += z_t as f32;
                    q.p1.z += z_t as f32;
                    q.p2.z += z_t as f32;
                    q.p3.z += z_t as f32;
                    q.xc.z += z_t as f32;
                    q
                })
                .collect();
            let wp_b = rt.buffer_from_slice(&wp_shifted).map_err(|e| e.to_string())?;
            let cg_v = v3(0.0, 0.0, z_t);
            let vel_v = v3(0.0, 0.0, w_t);
            let g_b = k
                .hw_vlm_solve_gamma_f32(&wp_b, &wk_b, &u_inf_b, cg_v, vel_v, z3, 0, 0.0)
                .map_err(|e| e.to_string())?;
            let g_cur = g_b.to_vec();
            let gdot0: Vec<f32> = if has_gprev {
                let dw = w_t - w_prev;
                let g_acc = k
                    .hw_vlm_solve_gamma_f32(
                        &wp_b,
                        &wake_zero_b,
                        &u_zero_b,
                        cg_v,
                        v3(0.0, 0.0, dw),
                        z3,
                        0,
                        0.0,
                    )
                    .map_err(|e| e.to_string())?
                    .to_vec();
                (0..nb)
                    .map(|i| (((g_cur[i] as f64) - (g_prev[i] as f64) - (g_acc[i] as f64)) / dt) as f32)
                    .collect()
            } else {
                vec![0.0; nb]
            };
            let gdot_b = rt.buffer_from_slice(&gdot0).map_err(|e| e.to_string())?;
            let fout = k
                .hw_vlm_forces_f32(&wp_b, &g_b, &gdot_b, &wk_b, &u_inf_b, cg_v, vel_v, z3, RHO_W as f32, 0, 0.0)
                .map_err(|e| e.to_string())?;
            ts.push(t);
            f_split.push(fout.force.z as f64 - a33 * az_t);
            f_nogdot.push(fout.circForce.z as f64 - a33 * az_t);

            g_prev = g_cur;
            w_prev = w_t;
            has_gprev = true;
            wk_b = k
                .hw_vlm_wake_step_f32(
                    &wk_b,
                    &wp_b,
                    &g_b,
                    &te_b,
                    head_row,
                    prev_row,
                    has_prev,
                    v3(u_inf, 0.0, 0.0),
                    dt as f32,
                    1.0e-3,
                    ns as i32,
                )
                .map_err(|e| e.to_string())?;
            prev_row = head_row;
            head_row = (head_row + 1) % (n_rows as i32);
            has_prev = 1;
        }

        let start = (n_cyc - 1) * n_per_cyc;
        let len_c = n_per_cyc as f64;
        let mut l_hat_s = C64(0.0, 0.0);
        let mut l_hat_no = C64(0.0, 0.0);
        for i in start..n_steps {
            let (s_b, c_b) = (-omega * ts[i]).sin_cos();
            l_hat_s = l_hat_s.add(C64(f_split[i] * c_b, f_split[i] * s_b));
            l_hat_no = l_hat_no.add(C64(f_nogdot[i] * c_b, f_nogdot[i] * s_b));
        }
        l_hat_s = C64(2.0 * l_hat_s.0 / len_c, 2.0 * l_hat_s.1 / len_c);
        l_hat_no = C64(2.0 * l_hat_no.0 / len_c, 2.0 * l_hat_no.1 / len_c);

        let l_qs = 0.5 * RHO_W * u_inf * u_inf * s_ref * (w0 / u_inf) * cl_alpha_3d;
        let (cr, ci) = theodorsen_c(k_red);
        let l_hat_theo = C64(-l_qs * cr, -a33 * omega * w0 - l_qs * ci);
        let denom = C64(-l_qs, 0.0);
        let tf_s = l_hat_s.div(denom);
        let tf_no = l_hat_no.div(denom);
        let tf_th = l_hat_theo.div(denom);

        let amp_err = (tf_s.abs() - tf_th.abs()).abs() / tf_th.abs();
        let ph_err = (tf_s.phase_deg() - tf_th.phase_deg()).abs();
        let amp_old = (tf_no.abs() - tf_th.abs()).abs() / tf_th.abs();
        let ph_old = (tf_no.phase_deg() - tf_th.phase_deg()).abs();
        u2a_max_amp = max_or_nan(u2a_max_amp, amp_err);
        u2a_max_ph = max_or_nan(u2a_max_ph, ph_err);
        if !amp_err.is_finite() || !ph_err.is_finite() || amp_err >= 0.11 || ph_err >= 6.0 {
            u2a_ok = false;
        }
        if k_red >= 0.25
            && (!amp_old.is_finite()
                || !ph_old.is_finite()
                || (amp_err + 0.01 * ph_err) >= (amp_old + 0.01 * ph_old))
        {
            u2a_ok = false;
        }
    }
    checks.push(CheckLine::check(
        u2a_ok,
        format!(
            "U2a Theodorsen plunge (k=0.10..0.50, acceleration-split): max_amp_err={:.2}% (<11%), max_phase_err={u2a_max_ph:.2} deg (<6 deg)",
            100.0 * u2a_max_amp
        ),
    ));

    // U2b: Offset-pivot pitch about quarter-chord (`x_piv = -0.25*chord`, `A35 == A53 != 0`)
    let (u2b_ok, p_amp_err, p_ph_err) = {
        let x_piv = -0.25 * chord;
        let a_off = k
            .hw_vlm_modal_added_mass_f32(&wp0_b, v3(x_piv, 0.0, 0.0), RHO_W as f32, 0, 0.0)
            .map_err(|e| e.to_string())?
            .to_vec();
        let a35 = a_off[2 * 6 + 4] as f64;
        let a53 = a_off[4 * 6 + 2] as f64;
        let a55 = a_off[4 * 6 + 4] as f64;
        let sym_off_ok = (a35 - a53).abs() < 1.0e-4 && a55 > 0.0;

        let k_p = 0.25_f64;
        let b_half = 0.5 * chord;
        let a_th = x_piv / b_half; // -0.5
        let om_p = 2.0 * u_inf * k_p / chord;
        let per_p = 2.0 * PI / om_p;
        let alpha0 = 0.02_f64;
        let n_per_p = ((u_inf * per_p / (0.15 * chord)).ceil() as usize).max(64);
        let dt_p = per_p / (n_per_p as f64);
        let n_cyc_p = 3usize;
        let n_steps_p = n_cyc_p * n_per_p;
        let n_rows_p = ((16.0 * chord / (u_inf * dt_p)).ceil() as usize).max(120);
        let mut wk_p = rt
            .alloc_zeroed::<HwVlmRing_lay_F32>(n_rows_p * ns)
            .map_err(|e| e.to_string())?;
        let (mut hr, mut pr, mut hp) = (0i32, 0i32, 0i32);
        let mut g_prev = vec![0.0_f32; nb];
        let mut om_prev = 0.0_f64;
        let mut has_gp = false;
        let mut ts_p = Vec::with_capacity(n_steps_p);
        let mut fz_p = Vec::with_capacity(n_steps_p);

        for step in 0..n_steps_p {
            let t = (step as f64) * dt_p;
            let (s_o, c_o) = (om_p * t).sin_cos();
            let th_y = alpha0 * s_o;
            let om_y = alpha0 * om_p * c_o;
            let dom_y = -alpha0 * om_p * om_p * s_o;
            let (st, ct) = th_y.sin_cos();
            let rot_pt = |p: Vec3| -> Vec3 {
                let rx = p.x as f64 - x_piv;
                let rz = p.z as f64;
                v3(x_piv + ct * rx + st * rz, p.y as f64, -st * rx + ct * rz)
            };
            let wp_rot: Vec<HwVlmWorldPanel_lay_F32> = wp0
                .iter()
                .map(|p| {
                    let mut q = *p;
                    q.p0 = rot_pt(p.p0);
                    q.p1 = rot_pt(p.p1);
                    q.p2 = rot_pt(p.p2);
                    q.p3 = rot_pt(p.p3);
                    q.xc = rot_pt(p.xc);
                    q.n = v3(
                        ct * (p.n.x as f64) + st * (p.n.z as f64),
                        p.n.y as f64,
                        -st * (p.n.x as f64) + ct * (p.n.z as f64),
                    );
                    q
                })
                .collect();
            let wp_b = rt.buffer_from_slice(&wp_rot).map_err(|e| e.to_string())?;
            let piv_v = v3(x_piv, 0.0, 0.0);
            let om_v = v3(0.0, om_y, 0.0);
            let g_b = k
                .hw_vlm_solve_gamma_f32(&wp_b, &wk_p, &u_inf_b, piv_v, z3, om_v, 0, 0.0)
                .map_err(|e| e.to_string())?;
            let g_cur = g_b.to_vec();
            let gdot0: Vec<f32> = if has_gp {
                let g_acc = k
                    .hw_vlm_solve_gamma_f32(
                        &wp_b,
                        &wake_zero_b,
                        &u_zero_b,
                        piv_v,
                        z3,
                        v3(0.0, om_y - om_prev, 0.0),
                        0,
                        0.0,
                    )
                    .map_err(|e| e.to_string())?
                    .to_vec();
                (0..nb)
                    .map(|i| (((g_cur[i] as f64) - (g_prev[i] as f64) - (g_acc[i] as f64)) / dt_p) as f32)
                    .collect()
            } else {
                vec![0.0; nb]
            };
            let gdot_b = rt.buffer_from_slice(&gdot0).map_err(|e| e.to_string())?;
            let fout = k
                .hw_vlm_forces_f32(&wp_b, &g_b, &gdot_b, &wk_p, &u_inf_b, piv_v, z3, om_v, RHO_W as f32, 0, 0.0)
                .map_err(|e| e.to_string())?;
            ts_p.push(t);
            fz_p.push(fout.force.z as f64 - a35 * dom_y);
            g_prev = g_cur;
            om_prev = om_y;
            has_gp = true;
            wk_p = k
                .hw_vlm_wake_step_f32(
                    &wk_p,
                    &wp_b,
                    &g_b,
                    &te_b,
                    hr,
                    pr,
                    hp,
                    v3(u_inf, 0.0, 0.0),
                    dt_p as f32,
                    1.0e-3,
                    ns as i32,
                )
                .map_err(|e| e.to_string())?;
            pr = hr;
            hr = (hr + 1) % (n_rows_p as i32);
            hp = 1;
        }
        let start = (n_cyc_p - 1) * n_per_p;
        let len_c = n_per_p as f64;
        let mut l_hat = C64(0.0, 0.0);
        for i in start..n_steps_p {
            let (s_b, c_b) = (-om_p * ts_p[i]).sin_cos();
            l_hat = l_hat.add(C64(fz_p[i] * c_b, fz_p[i] * s_b));
        }
        l_hat = C64(2.0 * l_hat.0 / len_c, 2.0 * l_hat.1 / len_c);
        let l_qs_p = 0.5 * RHO_W * u_inf * u_inf * s_ref * alpha0 * cl_alpha_3d;
        let tf_p = l_hat.div(C64(0.0, -l_qs_p));
        let (cr, ci) = theodorsen_c(k_p);
        let nc_fac = (a33 / (RHO_W * PI * b_half * b_half * span)) / ar_fac;
        let tf_th = C64(cr, ci)
            .mul(C64(1.0, k_p * (0.5 - a_th)))
            .add(C64(0.5 * a_th * k_p * k_p * nc_fac, 0.5 * k_p * nc_fac));
        let amp_err = (tf_p.abs() - tf_th.abs()).abs() / tf_th.abs();
        let ph_err = (tf_p.phase_deg() - tf_th.phase_deg()).abs();
        (
            sym_off_ok && amp_err.is_finite() && ph_err.is_finite() && amp_err < 0.10 && ph_err < 6.0,
            amp_err,
            ph_err,
        )
    };
    checks.push(CheckLine::check(
        u2b_ok,
        format!(
            "U2b Theodorsen quarter-chord pitch (k=0.25, A35/A53/A55): amp_err={:.2}% (<10%), phase_err={p_ph_err:.2} deg (<6 deg)",
            100.0 * p_amp_err
        ),
    ));

    // =========================================================================
    // U3: Sears (1941) Fixed Hydrofoil in Sinusoidal Vertical Wave Gust
    // =========================================================================
    let mut u3_ok = true;
    let mut u3_max_err = 0.0_f64;
    let x_min = wp0.iter().map(|p| p.p0.x as f64).fold(f64::INFINITY, min_or_nan);
    let x_max = wp0.iter().map(|p| p.p2.x as f64).fold(f64::NEG_INFINITY, max_or_nan);
    let x_mid = 0.5 * (x_min + x_max);

    for k_red in [0.25_f64, 0.50] {
        let omega = 2.0 * u_inf * k_red / chord;
        let k_g = omega / u_inf;
        let period = 2.0 * PI / omega;
        let w0 = 0.02 * u_inf;
        let n_per_cyc = ((u_inf * period / (0.20 * chord)).ceil() as usize).max(48);
        let dt = period / (n_per_cyc as f64);
        let n_cyc = 3usize;
        let n_steps = n_cyc * n_per_cyc;
        let n_rows = ((16.0 * chord / (u_inf * dt)).ceil() as usize).max(120);
        let mut wk_b = rt
            .alloc_zeroed::<HwVlmRing_lay_F32>(n_rows * ns)
            .map_err(|e| e.to_string())?;
        let (mut hr, mut pr, mut hp) = (0i32, 0i32, 0i32);
        let mut g_prev = vec![0.0_f32; nb];
        let mut has_gp = false;
        let mut ts = Vec::with_capacity(n_steps);
        let mut f_with = Vec::with_capacity(n_steps);
        let mut f_no = Vec::with_capacity(n_steps);

        for step in 0..n_steps {
            let t = (step as f64) * dt;
            let u_ext: Vec<Vec3> = wp0
                .iter()
                .map(|p| v3(u_inf, 0.0, w0 * (k_g * (p.xc.x as f64 - x_mid) - omega * t).cos()))
                .collect();
            let u_ext_b = rt.buffer_from_slice(&u_ext).map_err(|e| e.to_string())?;
            let g_b = k
                .hw_vlm_solve_gamma_f32(&wp0_b, &wk_b, &u_ext_b, z3, z3, z3, 0, 0.0)
                .map_err(|e| e.to_string())?;
            let g_cur = g_b.to_vec();
            let gdot: Vec<f32> = if has_gp {
                (0..nb).map(|i| (((g_cur[i] as f64) - (g_prev[i] as f64)) / dt) as f32).collect()
            } else {
                vec![0.0; nb]
            };
            let gdot_b = rt.buffer_from_slice(&gdot).map_err(|e| e.to_string())?;
            let fout = k
                .hw_vlm_forces_f32(&wp0_b, &g_b, &gdot_b, &wk_b, &u_ext_b, z3, z3, z3, RHO_W as f32, 0, 0.0)
                .map_err(|e| e.to_string())?;
            ts.push(t);
            f_with.push(fout.force.z as f64);
            f_no.push(fout.circForce.z as f64);
            g_prev = g_cur;
            has_gp = true;
            wk_b = k
                .hw_vlm_wake_step_f32(
                    &wk_b,
                    &wp0_b,
                    &g_b,
                    &te_b,
                    hr,
                    pr,
                    hp,
                    v3(u_inf, 0.0, 0.0),
                    dt as f32,
                    1.0e-3,
                    ns as i32,
                )
                .map_err(|e| e.to_string())?;
            pr = hr;
            hr = (hr + 1) % (n_rows as i32);
            hp = 1;
        }

        let start = (n_cyc - 1) * n_per_cyc;
        let len_c = n_per_cyc as f64;
        let mut s_with = C64(0.0, 0.0);
        let mut s_no = C64(0.0, 0.0);
        for i in start..n_steps {
            let (s_b, c_b) = (-omega * ts[i]).sin_cos();
            s_with = s_with.add(C64(f_with[i] * c_b, f_with[i] * s_b));
            s_no = s_no.add(C64(f_no[i] * c_b, f_no[i] * s_b));
        }
        let l_qs = 0.5 * RHO_W * u_inf * u_inf * s_ref * (w0 / u_inf) * cl_alpha_3d;
        s_with = C64(2.0 * s_with.0 / (len_c * l_qs), 2.0 * s_with.1 / (len_c * l_qs));
        s_no = C64(2.0 * s_no.0 / (len_c * l_qs), 2.0 * s_no.1 / (len_c * l_qs));
        let s_ex = sears_s(k_red);
        let err_w = s_with.sub(s_ex).abs() / s_ex.abs();
        let err_n = s_no.sub(s_ex).abs() / s_ex.abs();
        u3_max_err = max_or_nan(u3_max_err, err_w);
        if !err_w.is_finite() || !err_n.is_finite() || err_w >= 0.14 || err_w >= 0.35 * err_n {
            u3_ok = false;
        }
    }
    checks.push(CheckLine::check(
        u3_ok,
        format!(
            "U3 Sears (1941) fixed-foil sinusoidal wave gust (k=0.25, 0.50): max_complex_err={:.2}% (<14%, >2.8x better than gammaDot=0)",
            100.0 * u3_max_err
        ),
    ));

    // =========================================================================
    // U4: End-to-End Coupled RK4 + Free-Surface VLM Unsteady Verification
    //     (U4a: Aitken VLM<->phi_r shallow added-mass split; U4b: 4-stage RK4
    //      scratch-wake gammaDot_0; U4c: coupled Wigley + 3-deg lifting foil)
    // =========================================================================
    let u4_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt_u4 = Runtime::new(u4_backend).map_err(|e| e.to_string())?;
    let cpl = HullwaveCoupledSolver::new(&rt_u4)?;
    let baker = MeshSdfBaker::new(&rt_u4)?;
    let wig_mesh = MeshArtifact::from_tris_f64(
        "vlm_u4_wigley",
        &MeshArtifact::wigley_tris_f64(2.0, 0.40, 0.125, 0.12, 41, 16),
    );
    let (brick_u4, _) = baker.bake_mesh(
        &wig_mesh,
        &SdfBakeConfig {
            resolution: 32,
            sym_axis: 1,
            ..SdfBakeConfig::default()
        },
    )?;

    // U4a/U4b domain: full 48x48x17 grid on Metal (`--bench-gpu`, matching original Python suite);
    // compact 24x24x11 grid on CPU-only CI so U4a & U4b still execute live in CI.
    let (n_xy_u4, n_sig_u4) = if opts.bench_gpu { (48usize, 17usize) } else { (24usize, 11usize) };
    let lin_nodes = |a: f64, b: f64, n: usize| -> Vec<f64> {
        (0..n)
            .map(|i| a + (b - a) * (i as f64) / ((n - 1) as f64))
            .collect()
    };
    let tank_foil_only = TankGridSpec {
        x: lin_nodes(-2.0, 2.0, n_xy_u4),
        y: lin_nodes(-2.4, 2.4, n_xy_u4),
        sig: sigma_nodes_stretched(n_sig_u4, 1.15),
        h_depth: 1.6,
        nu_max: 0.0,
        sponge_xmin: 0.0,
        sponge_xmax: 0.0,
        sponge_ymin: 0.0,
        sponge_ymax: 0.0,
        eps_scale: 1.0,
    };

    // U4a: U = 0 high-frequency impulsive forced heave (`kh >= 8.9 >> 1`) at deep and shallow
    // submergence verifying Aitken VLM <-> phi_r + `vlm_mean_eta` eliminates spurious anti-added-mass.
    let u4a_depths: &[(f64, f64)] = if opts.bench_gpu {
        &[(2.50, 0.03), (0.50, 0.08), (0.35, 0.12)]
    } else {
        &[(2.50, 0.04), (0.50, 0.12)]
    };
    let (u4a_nc, u4a_ns, u4a_steps) = if opts.bench_gpu {
        (4usize, 10usize, 16usize)
    } else {
        (3usize, 6usize, 10usize)
    };
    let mut u4a_ok = true;
    let mut u4a_rows = Vec::new();
    for &(hc, max_ratio) in u4a_depths {
        let chord_a = 0.40_f64;
        let span_a = 2.40_f64; // AR = 6
        let z_sub = -hc * chord_a;
        let mut foil_a =
            CoupledVlmFoilSpec::rectangular_wing(span_a, chord_a, 0.0, z_sub, 0.0, u4a_nc, u4a_ns, 4);
        foil_a.wake_eps = 1.0e-3;
        foil_a.vlm_iters = 8;
        let rigid_a = TdRigidSpec {
            mass_kg: 50.0,
            inertia_b: [10.0, 10.0, 10.0],
            dof_mask: 0, // all DOFs constrained; DOF 2 driven by forced_motion
            ..TdRigidSpec::default()
        };
        let om = 25.0_f64;
        let amp = 0.0005_f64;
        let dt = 0.005_f64;
        let cfg_a = CoupledSeakeepingConfig {
            speed: 0.0,
            dt,
            steps: u4a_steps,
            use_surface_wls: false,
            superpose_waves: false,
            has_hull: false,
            forced_motion: Some(CoupledForcedMotion {
                dof: 2,
                amp,
                omega: om,
                ramp_t: 0.0,
            }),
            ..CoupledSeakeepingConfig::default()
        };
        let mut ratios = Vec::new();
        let mut a33_last = 0.0_f64;
        cpl.rollout_with_observer(
            &tank_foil_only,
            &brick_u4,
            None,
            Some(&foil_a),
            &rigid_a,
            &[],
            &cfg_a,
            |snap| {
                if snap.step >= 4 {
                    a33_last = snap.foil_added_mass[2 * 6 + 2];
                    let f_am_gdot = snap.foil_force_total[2] - snap.foil_force_circ[2];
                    let az = -amp * om * om * (om * snap.t_end).sin();
                    if az.abs() > 0.3 * amp * om * om {
                        ratios.push((f_am_gdot / (a33_last * az).abs().max(1.0e-12)).abs());
                    }
                }
            },
        )?;
        let mean_r = if ratios.is_empty() {
            f64::NAN
        } else {
            ratios.iter().sum::<f64>() / (ratios.len() as f64)
        };
        let pass_d = a33_last.is_finite() && a33_last > 0.0 && mean_r.is_finite() && mean_r < max_ratio;
        u4a_ok &= pass_d;
        u4a_rows.push(json!({
            "h_over_c": hc,
            "a33_kg": a33_last,
            "mean_am_gdot_ratio": mean_r,
            "gate": max_ratio,
        }));
    }
    checks.push(CheckLine::check(
        u4a_ok,
        format!(
            "U4a Coupled Aitken VLM<->phi_r added-mass split ({}, {}x{}x{}): {}",
            rt_u4.backend(),
            n_xy_u4,
            n_xy_u4,
            n_sig_u4,
            u4a_rows
                .iter()
                .map(|r| format!(
                    "h/c={:.2}: ratio={:.4} (<{:.2})",
                    r["h_over_c"].as_f64().unwrap_or(0.0),
                    r["mean_am_gdot_ratio"].as_f64().unwrap_or(f64::NAN),
                    r["gate"].as_f64().unwrap_or(0.0),
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    ));

    // U4b: Forward speed (U = 3.0 m/s, k = 0.25) forced heave verifying wake-consistent RK4 gammaDot_0
    let (u4b_nc, u4b_ns, u4b_rows, u4b_steps, u4b_start) = if opts.bench_gpu {
        (6usize, 10usize, 32usize, 40usize, 15usize)
    } else {
        (4usize, 6usize, 20usize, 20usize, 8usize)
    };
    let mut foil_b =
        CoupledVlmFoilSpec::rectangular_wing(1.50, 0.25, 0.0, -0.60, 0.0, u4b_nc, u4b_ns, u4b_rows);
    foil_b.wake_eps = 1.0e-3;
    foil_b.vlm_iters = 2;
    let u_fwd = 3.0_f64;
    let k_r = 0.25_f64;
    let om_u = 2.0 * u_fwd * k_r / 0.25;
    let amp_u = 0.02 * u_fwd / om_u;
    let cfg_b = CoupledSeakeepingConfig {
        speed: u_fwd,
        dt: 0.015,
        steps: u4b_steps,
        use_surface_wls: false,
        superpose_waves: false,
        has_hull: false,
        forced_motion: Some(CoupledForcedMotion {
            dof: 2,
            amp: amp_u,
            omega: om_u,
            ramp_t: 0.05,
        }),
        ..CoupledSeakeepingConfig::default()
    };
    let rigid_b = TdRigidSpec {
        mass_kg: 50.0,
        inertia_b: [10.0, 10.0, 10.0],
        dof_mask: 0,
        ..TdRigidSpec::default()
    };
    let mut max_am_b = 0.0_f64;
    let mut max_tot_b = 0.0_f64;
    cpl.rollout_with_observer(
        &tank_foil_only,
        &brick_u4,
        None,
        Some(&foil_b),
        &rigid_b,
        &[],
        &cfg_b,
        |snap| {
            if snap.step >= u4b_start {
                let f_am = (snap.foil_force_total[2] - snap.foil_force_circ[2]).abs();
                let f_tot = snap.foil_force_total[2].abs();
                max_am_b = max_or_nan(max_am_b, f_am);
                max_tot_b = max_or_nan(max_tot_b, f_tot);
            }
        },
    )?;
    let ratio_u4b = max_am_b / max_tot_b.max(1.0e-9);
    let u4b_ok = max_am_b.is_finite()
        && max_tot_b.is_finite()
        && max_tot_b > 1.0
        && max_am_b > 0.02 * max_tot_b
        && max_am_b < 0.60 * max_tot_b;
    checks.push(CheckLine::check(
        u4b_ok,
        format!(
            "U4b Coupled RK4 scratch-wake gammaDot_0 (U=3.0 m/s, k=0.25): max|F_am|={max_am_b:.2} N, max|F_tot|={max_tot_b:.2} N, ratio={ratio_u4b:.3} (0.02..0.60)"
        ),
    ));

    // U4c: Coupled Wigley hull + 3-deg submerged lifting hydrofoil free heave+pitch rollout
    let tank_u4 = TankGridSpec::auto_for_brick(&brick_u4, 8, 6, Some(1.6));
    let foil_u4 = CoupledVlmFoilSpec::rectangular_wing(0.80, 0.16, 0.0, -0.35, 3.0, 3, 6, 12);
    let rigid_u4 = TdRigidSpec {
        dof_mask: 20, // heave + pitch
        ..TdRigidSpec::default()
    };
    let cfg_u4 = CoupledSeakeepingConfig {
        speed: 3.0,
        dt: 0.015,
        steps: 12,
        avg_start_step: 4,
        use_surface_wls: false,
        superpose_waves: false,
        ..CoupledSeakeepingConfig::default()
    };
    let (u4_rpt, _) = cpl.rollout(&tank_u4, &brick_u4, None, Some(&foil_u4), &rigid_u4, &[], &cfg_u4)?;
    let foil_f = u4_rpt.diagnostics.last_foil_force_n;
    let am_diag = u4_rpt.diagnostics.last_added_mass_diag;
    let u4c_ok = u4_rpt.diagnostics.has_vlm
        && u4_rpt.result.mean_force_n.iter().all(|v| v.is_finite())
        && u4_rpt.result.final_cg.iter().all(|v| v.is_finite())
        && foil_f.is_some_and(|f| f.iter().all(|v| v.is_finite()) && f[2] > 0.0)
        && am_diag[2].is_finite()
        && am_diag[2] > 0.0
        && am_diag[4].is_finite()
        && am_diag[4] > 0.0;
    checks.push(CheckLine::check(
        u4c_ok,
        format!(
            "U4c Coupled Wigley + 3-deg foil RK4 ({}): steps={}, Fz_foil={:.1} N, A33={:.1} kg, A55={:.1} kg*m^2",
            u4_rpt.result.backend,
            u4_rpt.result.steps,
            foil_f.map_or(f64::NAN, |f| f[2]),
            am_diag[2],
            am_diag[4],
        ),
    ));

    let result = json!({
        "suite": "vlm_unsteady",
        "backend": backend_name,
        "u1_added_mass": {
            "a33_inf_kg": a33_inf,
            "sym_err": sym_err_u1,
            "ratios_fs": ratios_fs,
            "ratios_lid": ratios_lid,
        },
        "u2_theodorsen": {
            "plunge_max_amp_err": u2a_max_amp,
            "plunge_max_phase_deg": u2a_max_ph,
            "pitch_amp_err": p_amp_err,
            "pitch_phase_deg": p_ph_err,
        },
        "u3_sears": {
            "max_complex_err": u3_max_err,
        },
        "u4_coupled_rk4_vlm": {
            "u4a_added_mass_split": u4a_rows,
            "u4b_rk4_gdot0": {
                "max_f_am_n": max_am_b,
                "max_f_tot_n": max_tot_b,
                "ratio": ratio_u4b,
            },
            "u4c_wigley_foil": u4_rpt,
        },
    });
    Ok((backend_name, checks, result))
}
