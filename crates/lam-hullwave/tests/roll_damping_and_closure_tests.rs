//! Focused verification suite porting `scripts/test_roll_damping_and_closure.py` to native Rust:
//!   1. Kato (1958) + Ikeda (1977) + Kawahara (2009) bare-hull viscous roll damping & Force-Ownership Ledger
//!   2. Ikeda bilge-keel (`B_BKN0`, `B_BKH0`, `B_BKL`) & forward-speed (`B_F(U)`, `B_E(U)`, `B_L(U)`) damping
//!   3. Vertical cross-flow eddy damping & `VerticalForceLedger`
//!   4. Equal-energy CDF-median JONSWAP, ACE, S175 & empirical buoy wave synthesis
//!   5. Pre-bake watertight mesh manifoldness, winding & submerged open-edge diagnostics
//!   6. Analytic Mathieu principal-tongue parametric-roll stability map (7/7 Floquet match)
//!   7. Small-amplitude (`A -> 0`) nonlinear-to-linear hydrostatic closure, `O(h^2)` tangent convergence,
//!      and non-trivial 2D closed `(z, phi)` zero-work energy conservation
//!   8. Upstream validation literature datasets (`validation/literature/*.json`) integrity

use std::env;
use std::f64::consts::PI;
use std::fs;
use std::path::PathBuf;

use lam_artifacts::MeshArtifact;
use lam_hullwave::{
    JonswapDiscretization, JonswapSeaSpec, RollDampingParams, RollForceLedger, VerticalForceLedger,
    bare_hull_visc_roll_torque, compute_hull_roll_damping, extract_sections_from_mesh,
    extract_sections_from_wigley, extract_station_sections_from_tris,
    heave_pitch_section_force_moment, heave_section_eddy_cd, heave_section_visc_coeffs,
    hull_vertical_damping_stations, ikeda_bilge_keel_arm, ikeda_bilge_keel_hull_coeffs,
    ikeda_bilge_keel_lift_coeff, ikeda_bilge_keel_normal_coeffs, ikeda_bilge_keel_vel_factor,
    ikeda_eddy_speed_factor, ikeda_f1, ikeda_hull_eddy_quad_coeff, ikeda_hull_lift_coeff,
    ikeda_section_cr, jonswap_spectrum, kato_friction_coeff, kato_friction_speed_factor,
    kato_roll_radius, kato_wetted_area_approx, kawahara_eddy_quad_coeff,
    kawahara_methodical_hull_sections, synthesize_ace_preset_td_waves,
    synthesize_empirical_equal_energy_td_waves, synthesize_jonswap_td_waves,
    synthesize_s175_preset_td_waves,
};

fn repo_root() -> PathBuf {
    if let Ok(srcdir) = env::var("TEST_SRCDIR")
        && !srcdir.is_empty()
    {
        let base = PathBuf::from(srcdir);
        for cand in [base.join("_main"), base.join("laminate_physics"), base] {
            if cand.join("validation/literature").is_dir() {
                return cand;
            }
        }
    }
    let mut cur = env::current_dir().expect("cwd");
    loop {
        if cur.join("validation/literature").is_dir() {
            return cur;
        }
        if !cur.pop() {
            panic!("could not locate validation/literature");
        }
    }
}

fn make_box_tris_f64(lx: f64, ly: f64, z_bot: f64, z_top: f64) -> Vec<[f64; 9]> {
    let (hx, hy) = (0.5 * lx, 0.5 * ly);
    MeshArtifact::box_tris_f64(-hx, hx, -hy, hy, z_bot, z_top)
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn rot_xyz(phi: f64, theta: f64) -> [[f64; 3]; 3] {
    let (sp, cp) = phi.sin_cos();
    let (st, ct) = theta.sin_cos();
    // Ry @ Rx
    [
        [ct, st * sp, st * cp],
        [0.0, cp, -sp],
        [-st, ct * sp, ct * cp],
    ]
}

fn mat3_vec(r: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

/// Exact Sutherland-Hodgman clip of a 3D triangle against `z <= 0`.
fn clip_tri_below_z0(tri: [[f64; 3]; 3]) -> Vec<[[f64; 3]; 3]> {
    let mut out = Vec::with_capacity(4);
    for i in 0..3 {
        let a = tri[i];
        let b = tri[(i + 1) % 3];
        let ia = a[2] <= 0.0;
        let ib = b[2] <= 0.0;
        if ia {
            out.push(a);
        }
        if ia != ib {
            let t = a[2] / (a[2] - b[2]);
            out.push([
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                a[2] + t * (b[2] - a[2]),
            ]);
        }
    }
    if out.len() < 3 {
        return Vec::new();
    }
    let mut tris = Vec::with_capacity(out.len() - 2);
    for k in 1..(out.len() - 1) {
        tris.push([out[0], out[k], out[k + 1]]);
    }
    tris
}

/// Exact degree-2 edge-midpoint surface-integral hydrostatic force & moment about CG.
fn hydrostatic_wrench(
    tris_body: &[[f64; 9]],
    z_heave: f64,
    phi: f64,
    theta: f64,
    x_g_body: [f64; 3],
    mass: f64,
    rho: f64,
    g: f64,
) -> (f64, [f64; 3], [f64; 3]) {
    let r = rot_xyz(phi, theta);
    let pivot = [x_g_body[0], x_g_body[1], x_g_body[2] + z_heave];
    let qp_bary = [(0.5_f64, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5)];
    let mut f = [0.0_f64; 3];
    let mut m = [0.0_f64; 3];
    let mut vol = 0.0_f64;

    for t in tris_body {
        let mut tw = [[0.0_f64; 3]; 3];
        for v in 0..3 {
            let rel = [
                t[3 * v] - x_g_body[0],
                t[3 * v + 1] - x_g_body[1],
                t[3 * v + 2] - x_g_body[2],
            ];
            let rw = mat3_vec(r, rel);
            tw[v] = [rw[0] + pivot[0], rw[1] + pivot[1], rw[2] + pivot[2]];
        }
        for sub in clip_tri_below_z0(tw) {
            let [v0, v1, v2] = sub;
            let cr = cross3(
                [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]],
                [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]],
            );
            let n_da = [0.5 * cr[0], 0.5 * cr[1], 0.5 * cr[2]];
            let z_mean = (v0[2] + v1[2] + v2[2]) / 3.0;
            vol += z_mean * n_da[2];
            for &(w0, w1, w2) in &qp_bary {
                let pq = [
                    w0 * v0[0] + w1 * v1[0] + w2 * v2[0],
                    w0 * v0[1] + w1 * v1[1] + w2 * v2[1],
                    w0 * v0[2] + w1 * v1[2] + w2 * v2[2],
                ];
                let scale = rho * g * pq[2] / 3.0;
                let df = [scale * n_da[0], scale * n_da[1], scale * n_da[2]];
                let arm = [pq[0] - pivot[0], pq[1] - pivot[1], pq[2] - pivot[2]];
                let dm = cross3(arm, df);
                for k in 0..3 {
                    f[k] += df[k];
                    m[k] += dm[k];
                }
            }
        }
    }
    f[2] -= mass * g;
    (vol, f, m)
}

#[test]
fn test_kato_ikeda_kawahara_invariants() {
    // 1. Kawahara (2009) Eq. 26 `+` sign fix in f1
    assert!(ikeda_f1(0.95) > 0.9999);
    assert!(ikeda_f1(0.40) < 0.005);
    assert!((ikeda_f1(0.70) - 0.5).abs() < 1.0e-12);

    // 2. Kato skin-friction scaling & positivity
    let r_f = kato_roll_radius(0.5, 0.25, 0.65, -0.02);
    let s_wet = kato_wetted_area_approx(3.0, 0.25, 0.65, 0.5);
    let b_f1 = kato_friction_coeff(1000.0, s_wet, r_f, 1.0e-6, 4.0);
    let b_f4 = kato_friction_coeff(1000.0, s_wet, r_f, 1.0e-6, 16.0);
    assert!(b_f1 > 0.0 && (b_f4 / b_f1 - 2.0).abs() < 1.0e-12);

    // 3. Passivity across full hull-section parameter sweep
    for bd in [1.2_f64, 2.0, 3.0, 4.5, 6.0] {
        for sig in [0.15_f64, 0.50, 0.70, 0.85, 0.98, 1.00] {
            for og_d in [-0.4_f64, -0.1, 0.0, 0.2, 0.45] {
                let cr = ikeda_section_cr(bd * 0.2, 0.2, sig, og_d * 0.2);
                assert!(cr.is_finite() && cr >= 0.0, "cr={cr} for bd={bd}, sig={sig}, og_d={og_d}");
            }
        }
    }
    for p in [-1.2_f64, -0.1, 0.0, 0.1, 1.2] {
        let tau = bare_hull_visc_roll_torque(p, 1.5, 0.8);
        assert!(tau * p <= 0.0, "non-passive roll torque at p={p}: tau={tau}");
    }

    // 4. Cross-check sectional Ikeda (1977) vs Kawahara (2009) Eq. 31 on methodical cargo hulls
    for (cb, bd, og_d) in [(0.65_f64, 3.5_f64, 0.0_f64), (0.75, 3.5, 0.0)] {
        let (lpp, cm) = (120.0, 0.98);
        let (_, d, secs) = kawahara_methodical_hull_sections(lpp, bd, cb, cm, 161);
        let bq_sec = ikeda_hull_eddy_quad_coeff(1025.0, &secs, og_d * d);
        let bq_kaw = kawahara_eddy_quad_coeff(1025.0, lpp, d, bd, cb, cm, og_d);
        let rel_diff = (bq_sec - bq_kaw).abs() / bq_kaw.max(1.0e-12);
        assert!(
            rel_diff < 0.12,
            "Cb={cb}: Sectional Ikeda ({bq_sec:.3e}) vs Kawahara ({bq_kaw:.3e}) rel_diff={rel_diff:.3}"
        );
    }

    // 5. Force-Ownership Ledger guards against double-counting wave damping or VOF viscosity
    assert!(RollForceLedger::new("potential_flow", "ikeda_kato", false).validate().is_ok());
    assert!(RollForceLedger::new("potential_flow", "ikeda_kato", true).validate().is_err());
    assert!(RollForceLedger::new("vof", "ikeda_kato", false).validate().is_err());

    // 6. Section extraction convergence (Wigley 81 vs 161 stations) & exact box-mesh extraction
    let s81 = extract_sections_from_wigley(3.0, 0.3, 0.1875, 81);
    let s161 = extract_sections_from_wigley(3.0, 0.3, 0.1875, 161);
    let b81 = ikeda_hull_eddy_quad_coeff(1000.0, &s81, 0.0);
    let b161 = ikeda_hull_eddy_quad_coeff(1000.0, &s161, 0.0);
    assert!((b81 - b161).abs() / b161 < 0.015);

    let box_mesh = MeshArtifact::from_tris_f64("box", &make_box_tris_f64(4.0, 1.0, -0.25, 0.35));
    let box_secs = extract_sections_from_mesh(&box_mesh, 20, 0.0);
    assert_eq!(box_secs.len(), 20);
    for s in &box_secs {
        assert!((s.beam - 1.0).abs() < 1.0e-5);
        assert!((s.draft - 0.25).abs() < 1.0e-5);
        assert!(s.sigma > 0.99);
        assert!((s.dx - 0.2).abs() < 1.0e-6);
    }

    // 7. Vertex-on-plane x = xm regression (both extract_sections_from_mesh & extract_station_sections_from_tris)
    let tri_on_plane = [
        [-1.0, 0.5, -0.5, 0.0, 0.5, 0.0, 1.0, 0.5, -0.5],
        [-1.0, 0.5, 0.0, 0.0, 0.5, -0.5, 1.0, 0.5, 0.0],
    ];
    let secs_vop = extract_station_sections_from_tris(&tri_on_plane, 1, 0.0);
    assert_eq!(secs_vop.len(), 1);
    assert!((secs_vop[0].beam - 1.0).abs() < 1.0e-5);
    assert!((secs_vop[0].draft - 0.5).abs() < 1.0e-5);
    let vop_mesh = MeshArtifact::from_tris_f64("vop", &tri_on_plane);
    let secs_vop_mesh = extract_sections_from_mesh(&vop_mesh, 1, 0.0);
    assert_eq!(secs_vop_mesh.len(), 1);
    assert!((secs_vop_mesh[0].beam - 1.0).abs() < 1.0e-5);
    assert!((secs_vop_mesh[0].draft - 0.5).abs() < 1.0e-5);

    // 8. Zero/degenerate input guards (must return finite 0.0)
    for (bad_b, bad_d, bad_s) in [(0.0, 1.0, 0.8), (1.0, 0.0, 0.8), (1.0, 1.0, 0.0)] {
        let val = ikeda_section_cr(bad_b, bad_d, bad_s, 0.0);
        assert!(val.is_finite() && val == 0.0);
    }
}

#[test]
fn test_ikeda_bilge_keel_and_forward_speed_damping() {
    // 1. Kawahara (2009) Fig 1(a) benchmark
    let (lpp, beam, draft, cb, cm, og) = (120.0_f64, 20.0_f64, 5.0_f64, 0.65_f64, 0.98_f64, -1.0_f64);
    let (b_bk, l_bk) = (0.025 * beam, 0.20 * lpp);
    let omega = 1.0 / (beam / (2.0 * 9.81)).sqrt();
    let phi_a = 10.0_f64.to_radians();
    let rho = 1000.0;
    let l_arm = ikeda_bilge_keel_arm(beam, draft, cm, og);
    let f_vel = ikeda_bilge_keel_vel_factor(cm);
    let (bn_l, bn_q) = ikeda_bilge_keel_normal_coeffs(rho, l_arm, f_vel, b_bk, omega);
    let (bh_l, bh_q) = ikeda_bilge_keel_hull_coeffs(rho, beam, draft, cm, og, b_bk, omega, phi_a);
    let b_bk_eq = ((bn_l + bh_l) + (8.0 / (3.0 * PI)) * omega * phi_a * (bn_q + bh_q)) * l_bk;

    // Exact Fourier equivalence with ITTC Eq. (50)
    let cd_ittc = 22.5 * b_bk / (PI * l_arm * phi_a * f_vel) + 2.4;
    let b_n_ittc = (8.0 / (3.0 * PI))
        * rho
        * l_arm.powi(3)
        * omega
        * phi_a
        * b_bk
        * f_vel.powi(2)
        * cd_ittc;
    let b_n_split = bn_l + (8.0 / (3.0 * PI)) * omega * phi_a * bn_q;
    assert!((b_n_split - b_n_ittc).abs() < 1.0e-9 * b_n_ittc);

    let nabla = lpp * beam * draft * cb;
    let b_hat_bk = b_bk_eq / (rho * nabla * beam * beam) * (beam / (2.0 * 9.81)).sqrt();
    assert!(b_hat_bk > 0.0080 && b_hat_bk < 0.0110, "b_hat_bk={b_hat_bk}");

    // 1b. Square-box symmetry check on Ikeda B_0 (ITTC Eq. 55)
    let (_, bq_sq) = ikeda_bilge_keel_hull_coeffs(1000.0, 2.0, 1.0, 1.0, 0.0, 0.01, 1.0, 0.0);
    let s0_sq = 1.95 * 0.01;
    let a0_sq = 2.0 * s0_sq - s0_sq * s0_sq;
    let b0_sq = 1.0 / 3.0 + 2.0 / 6.0;
    let bq_sq_exact = 0.6 * 1000.0 * 2.0 * (1.3 * 1.3) * (a0_sq + b0_sq);
    assert!((bq_sq - bq_sq_exact).abs() < 1.0e-9 * bq_sq_exact);

    // 1c. Smooth vanishing at b_bk = 0
    let (bl_zero, bq_zero) = ikeda_bilge_keel_hull_coeffs(rho, beam, draft, cm, og, 0.0, omega, phi_a);
    assert_eq!(bl_zero, 0.0);
    assert_eq!(bq_zero, 0.0);

    // 1d. Smooth continuity of ikeda_hull_lift_coeff across cm = 0.92
    let bl_lo = ikeda_hull_lift_coeff(rho, 2.0, lpp, beam, draft, 0.9199, og);
    let bl_hi = ikeda_hull_lift_coeff(rho, 2.0, lpp, beam, draft, 0.9201, og);
    assert!((bl_hi - bl_lo).abs() / bl_lo.max(1.0e-9) < 0.02);

    // 2. Zero-speed limit
    assert!((kato_friction_speed_factor(0.0, omega, lpp) - 1.0).abs() < 1.0e-12);
    assert!((ikeda_eddy_speed_factor(0.0, omega, lpp) - 1.0).abs() < 1.0e-12);
    assert_eq!(ikeda_hull_lift_coeff(rho, 0.0, lpp, beam, draft, cm, og), 0.0);
    assert_eq!(ikeda_bilge_keel_lift_coeff(rho, 0.0, l_arm, b_bk), 0.0);

    // 3. Forward-speed monotonicity
    let b_l_1 = ikeda_hull_lift_coeff(rho, 1.0, lpp, beam, draft, cm, og);
    let b_l_4 = ikeda_hull_lift_coeff(rho, 4.0, lpp, beam, draft, cm, og);
    assert!((b_l_4 / b_l_1 - 4.0).abs() < 1.0e-12);
    assert!(kato_friction_speed_factor(4.0, omega, lpp) > kato_friction_speed_factor(1.0, omega, lpp));
    assert!(ikeda_eddy_speed_factor(4.0, omega, lpp) < ikeda_eddy_speed_factor(1.0, omega, lpp));
    assert!(ikeda_bilge_keel_lift_coeff(rho, 4.0, l_arm, b_bk) > ikeda_bilge_keel_lift_coeff(rho, 1.0, l_arm, b_bk));

    // 4. High-level compute_hull_roll_damping enforces RollForceLedger
    let p0 = RollDampingParams {
        rho: 1000.0,
        nu: 1.004e-6,
        omega: 3.95,
        lpp: 3.048,
        beam: 0.409,
        draft: 0.132,
        cb: 0.506,
        cm: 0.82,
        og: -0.051,
        s_wet: Some(1.459),
        sections: None,
        u_fwd: 0.0,
        b_bk: 0.0,
        l_bk: 0.0,
        sigma_bk: None,
        phi_ref: 10.0_f64.to_radians(),
        ledger: RollForceLedger::default(),
    };
    let (b_lin0, b_quad0, brk0) = compute_hull_roll_damping(&p0).unwrap();
    let mut pbk = p0.clone();
    pbk.u_fwd = 0.75;
    pbk.b_bk = 0.010;
    pbk.l_bk = 0.914;
    let (b_lin_bk, b_quad_bk, brk_bk) = compute_hull_roll_damping(&pbk).unwrap();
    assert_eq!(brk0.b_l, 0.0);
    assert_eq!(brk0.b_bk_lin, 0.0);
    assert!(brk_bk.b_l > 0.0 && brk_bk.b_bk_lin > 0.0 && brk_bk.b_bk_lift > 0.0);
    assert!(b_lin_bk > b_lin0 && b_quad_bk > b_quad0);
    let mut bad = p0;
    bad.ledger = RollForceLedger::new("potential_flow", "ikeda_kato", true);
    assert!(compute_hull_roll_damping(&bad).is_err());
}

#[test]
fn test_mathieu_principal_tongue_7_of_7() {
    let w0 = 2.0 * PI / 1.5;
    let zeta = 0.02_f64;
    let h_mod = 0.25_f64;
    let ratios = [1.75_f64, 1.85, 1.95, 2.00, 2.05, 2.15, 2.25];
    let expected = [false, false, true, true, true, false, false];

    let rk4 = |y: [f64; 2], t: f64, dt: f64, we: f64| -> [f64; 2] {
        let rhs = |yy: [f64; 2], tt: f64| -> [f64; 2] {
            [
                yy[1],
                -2.0 * zeta * w0 * yy[1] - (w0 * w0) * (1.0 + h_mod * (we * tt).cos()) * yy[0],
            ]
        };
        let k1 = rhs(y, t);
        let k2 = rhs([y[0] + 0.5 * dt * k1[0], y[1] + 0.5 * dt * k1[1]], t + 0.5 * dt);
        let k3 = rhs([y[0] + 0.5 * dt * k2[0], y[1] + 0.5 * dt * k2[1]], t + 0.5 * dt);
        let k4 = rhs([y[0] + dt * k3[0], y[1] + dt * k3[1]], t + dt);
        [
            y[0] + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
            y[1] + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        ]
    };

    let mut matches = 0usize;
    for (&ratio, &exp_instab) in ratios.iter().zip(&expected) {
        let we = ratio * w0;
        let te = 2.0 * PI / we;
        let n_sub = 200usize;
        let dt = te / (n_sub as f64);

        // 2x2 Floquet monodromy matrix
        let mut m = [[0.0_f64; 2]; 2];
        for col in 0..2 {
            let mut y = [0.0_f64; 2];
            y[col] = 1.0;
            for k in 0..n_sub {
                y = rk4(y, (k as f64) * dt, dt, we);
            }
            m[0][col] = y[0];
            m[1][col] = y[1];
        }
        // Spectral radius of 2x2 real matrix M: lambda = (tr +- sqrt(tr^2 - 4 det)) / 2
        let tr = m[0][0] + m[1][1];
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let disc = tr * tr - 4.0 * det;
        let rho_floquet = if disc >= 0.0 {
            let s = disc.sqrt();
            (0.5 * (tr + s)).abs().max((0.5 * (tr - s)).abs())
        } else {
            det.max(0.0).sqrt()
        };
        let floquet_unstable = rho_floquet > 1.0;

        // 40-period direct time-domain integration
        let mut y = [1.0e-3_f64, 0.0];
        let mut peak_early = 0.0_f64;
        let mut peak_late = 0.0_f64;
        let n_per = 40usize;
        for p_idx in 0..n_per {
            let mut p_max = 0.0_f64;
            for k in 0..n_sub {
                y = rk4(y, ((p_idx * n_sub + k) as f64) * dt, dt, we);
                p_max = p_max.max(y[0].abs());
            }
            if p_idx == 2 {
                peak_early = p_max;
            }
            if p_idx + 1 == n_per {
                peak_late = p_max;
            }
        }
        let td_unstable = peak_late > 2.0 * peak_early;
        assert_eq!(floquet_unstable, exp_instab, "ratio={ratio} rho={rho_floquet:.4}");
        assert_eq!(td_unstable, floquet_unstable, "ratio={ratio} early={peak_early:.3e} late={peak_late:.3e}");
        matches += 1;
    }
    assert_eq!(matches, 7);
}

#[test]
fn test_hydrostatic_small_amp_closure_tangent_o_h2_and_zero_work_cycle() {
    let (l, b, t, h) = (4.0_f64, 1.0, 0.25, 0.60);
    let (rho, g) = (1025.0_f64, 9.81);
    let vol_exact = l * b * t;
    let mass = rho * vol_exact;
    let z_g = -0.05;
    let x_g = [0.0, 0.0, z_g];
    let tris = make_box_tris_f64(l, b, -t, h - t);

    let c33_exact = rho * g * (l * b);
    let gm_t_exact = (-0.5 * t) + (b * b) / (12.0 * t) - z_g;
    let gm_l_exact = (-0.5 * t) + (l * l) / (12.0 * t) - z_g;
    let c44_exact = rho * g * vol_exact * gm_t_exact;
    let c55_exact = rho * g * vol_exact * gm_l_exact;

    // 1. Equilibrium at zero pose
    let (vol0, f0, m0) = hydrostatic_wrench(&tris, 0.0, 0.0, 0.0, x_g, mass, rho, g);
    assert!((vol0 - vol_exact).abs() < 1.0e-12);
    assert!(f0[2].abs() < 1.0e-10);
    assert!((m0[0] * m0[0] + m0[1] * m0[1] + m0[2] * m0[2]).sqrt() < 1.0e-10);

    // 2. Small-amplitude A -> 0 linear closure & O(h^2) contraction
    let mut errs_c44 = Vec::new();
    let mut errs_c55 = Vec::new();
    for h_ang in [0.04_f64, 0.02, 0.01] {
        let (_, _, mp) = hydrostatic_wrench(&tris, 0.0, h_ang, 0.0, x_g, mass, rho, g);
        let (_, _, mm) = hydrostatic_wrench(&tris, 0.0, -h_ang, 0.0, x_g, mass, rho, g);
        let c44_fd = -(mp[0] - mm[0]) / (2.0 * h_ang);
        errs_c44.push((c44_fd - c44_exact).abs() / c44_exact);

        let (_, _, tp) = hydrostatic_wrench(&tris, 0.0, 0.0, h_ang, x_g, mass, rho, g);
        let (_, _, tm) = hydrostatic_wrench(&tris, 0.0, 0.0, -h_ang, x_g, mass, rho, g);
        let c55_fd = -(tp[1] - tm[1]) / (2.0 * h_ang);
        errs_c55.push((c55_fd - c55_exact).abs() / c55_exact);
    }

    let (_, fp, _) = hydrostatic_wrench(&tris, 1.0e-3, 0.0, 0.0, x_g, mass, rho, g);
    let (_, fm, _) = hydrostatic_wrench(&tris, -1.0e-3, 0.0, 0.0, x_g, mass, rho, g);
    let c33_fd = -(fp[2] - fm[2]) / 2.0e-3;
    assert!((c33_fd - c33_exact).abs() / c33_exact < 1.0e-12);

    assert!(errs_c44[1] / errs_c44[0] < 0.27 && errs_c44[2] / errs_c44[1] < 0.27);
    assert!(errs_c55[1] / errs_c55[0] < 0.27 && errs_c55[2] / errs_c55[1] < 0.27);

    let (_, _, m_tiny) = hydrostatic_wrench(&tris, 0.0, 1.0e-4, 0.0, x_g, mass, rho, g);
    assert!(((-m_tiny[0] / 1.0e-4) - c44_exact).abs() / c44_exact < 1.0e-7);

    // 3. Non-trivial 2D closed heave+heel cycle: curl(Fz, Mx) == 0
    let phi_max = 15.0_f64.to_radians();
    let z_max = 0.03;
    let n_seg = 60usize;
    let mut net_work = 0.0_f64;
    let trapz = |xs: &[f64], ys: &[f64]| -> f64 {
        xs.windows(2)
            .zip(ys.windows(2))
            .map(|(x, y)| 0.5 * (y[0] + y[1]) * (x[1] - x[0]))
            .sum()
    };
    let ps: Vec<f64> = (0..=n_seg).map(|i| phi_max * (i as f64) / (n_seg as f64)).collect();
    let zs: Vec<f64> = (0..=n_seg).map(|i| z_max * (i as f64) / (n_seg as f64)).collect();
    let mxs: Vec<f64> = ps.iter().map(|&p| hydrostatic_wrench(&tris, 0.0, p, 0.0, x_g, mass, rho, g).2[0]).collect();
    net_work += trapz(&ps, &mxs);
    let fzs: Vec<f64> = zs.iter().map(|&z| hydrostatic_wrench(&tris, z, phi_max, 0.0, x_g, mass, rho, g).1[2]).collect();
    net_work += trapz(&zs, &fzs);
    let ps_rev: Vec<f64> = ps.iter().rev().copied().collect();
    let mxs_hi: Vec<f64> = ps_rev.iter().map(|&p| hydrostatic_wrench(&tris, z_max, p, 0.0, x_g, mass, rho, g).2[0]).collect();
    net_work += trapz(&ps_rev, &mxs_hi);
    let zs_rev: Vec<f64> = zs.iter().rev().copied().collect();
    let fzs_0: Vec<f64> = zs_rev.iter().map(|&z| hydrostatic_wrench(&tris, z, 0.0, 0.0, x_g, mass, rho, g).1[2]).collect();
    net_work += trapz(&zs_rev, &fzs_0);
    assert!(net_work.abs() < 1.0e-4, "2D closed (z, phi) cycle work={net_work:.3e} J");
}

#[test]
fn test_jonswap_equal_energy_cdf_discretization() {
    let root = repo_root();
    let (hs, tp, gamma) = (2.5_f64, 9.0, 3.3);
    let sea_eq = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs,
        tp,
        gamma,
        beta_deg: 180.0,
        h_depth: 50.0,
        k_comp: 32,
        seed: 42,
        discretization: JonswapDiscretization::EqualEnergy,
        ..JonswapSeaSpec::default()
    })
    .unwrap();
    assert!((sea_eq.hs_discrete - hs).abs() < 1.0e-12);
    let a_exp = hs / (8.0 * 32.0_f64).sqrt();
    for w in &sea_eq.waves {
        assert!((w.amp_m - a_exp).abs() < 1.0e-12);
    }
    let oms: Vec<f64> = sea_eq
        .waves
        .iter()
        .map(|w| {
            let k = 2.0 * PI / w.wavelength_m;
            (9.81 * k * (k * 50.0).tanh()).sqrt()
        })
        .collect();
    let d_oms: Vec<f64> = oms.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(d_oms.iter().all(|&d| d > 0.0));
    let min_dw = d_oms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_dw = d_oms.iter().copied().fold(0.0_f64, f64::max);
    assert!(min_dw < 0.5 * max_dw);
    assert!(sea_eq.peak_dw_over_fwhm.unwrap() < 0.25);

    // Default jittered mode stays backward-compatible
    let sea_jit = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs,
        tp,
        gamma,
        beta_deg: 180.0,
        h_depth: 50.0,
        k_comp: 32,
        seed: 42,
        discretization: JonswapDiscretization::Jittered,
        ..JonswapSeaSpec::default()
    })
    .unwrap();
    assert_eq!(sea_jit.waves.len(), 32);

    // ACE & S175 presets
    let sea_ace = synthesize_ace_preset_td_waves(&root, 0.90, 2.0, 180.0, 46.6, 24, 3.3, 1).unwrap();
    assert!((sea_ace.hs_discrete - sea_ace.hs).abs() < 1.0e-12);

    let (sea_s175, s_op) =
        synthesize_s175_preset_td_waves(&root, "H0024", 2.5, 180.0, 1.0, 24, 3.3, 1).unwrap();
    assert!((sea_s175.hs_discrete - 0.024).abs() < 1.0e-12);
    assert!((sea_s175.tp - 0.80).abs() < 1.0e-6);
    assert!((s_op - 0.042).abs() < 1.0e-6);

    // hs == 0.0 calm sea in equal_energy mode must not crash
    let sea_calm = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: 0.0,
        tp: 6.0,
        gamma: 3.3,
        beta_deg: 180.0,
        h_depth: 50.0,
        k_comp: 16,
        seed: 1,
        discretization: JonswapDiscretization::EqualEnergy,
        ..JonswapSeaSpec::default()
    })
    .unwrap();
    assert_eq!(sea_calm.hs_discrete, 0.0);
    assert_eq!(sea_calm.waves.len(), 16);
    assert!(sea_calm.waves.iter().all(|w| w.amp_m == 0.0));

    // Empirical buoy equal-energy synthesis
    let f_hz: Vec<f64> = (0..81).map(|i| 0.05 + 0.40 * (i as f64) / 80.0).collect();
    let s_f: Vec<f64> = f_hz
        .iter()
        .map(|&f| jonswap_spectrum(2.0 * PI * f, 2.0, 9.0, 3.3) * 2.0 * PI)
        .collect();
    let sea_emp = synthesize_empirical_equal_energy_td_waves(&f_hz, &s_f, 50.0, 180.0, 16, 1).unwrap();
    let a0 = sea_emp.waves[0].amp_m;
    assert!(a0 > 0.0 && sea_emp.waves.iter().all(|w| (w.amp_m - a0).abs() < 1.0e-12 * a0));

    // Invalid empirical inputs must return Err (never silently mask NaN or produce inf wavelength)
    assert!(synthesize_empirical_equal_energy_td_waves(&f_hz, &s_f, 0.0, 180.0, 16, 1).is_err());
    let mut bad_sf = s_f.clone();
    bad_sf[5] = f64::NAN;
    assert!(synthesize_empirical_equal_energy_td_waves(&f_hz, &bad_sf, 50.0, 180.0, 16, 1).is_err());
    let mut bad_f = f_hz.clone();
    bad_f[5] = bad_f[4];
    assert!(synthesize_empirical_equal_energy_td_waves(&bad_f, &s_f, 50.0, 180.0, 16, 1).is_err());
}

#[test]
fn test_prebake_watertight_mesh_manifold_check() {
    let box_t = make_box_tris_f64(1.0, 1.0, -0.5, 0.5);
    let r_ok = MeshArtifact::audit_manifold_f64(&box_t, 0.0, 0.005, 2.0e-6).unwrap();
    assert!(r_ok.is_watertight_manifold);
    assert_eq!(r_ok.open_edges, 0);
    assert_eq!(r_ok.submerged_open_edges, 0);
    assert_eq!(r_ok.inconsistent_winding_edges, 0);
    assert!((r_ok.signed_volume_m3 - 1.0).abs() < 1.0e-12);

    // Remove bottom face (first 2 tris at z = -0.5): 4 submerged open edges of total length 4.0 m
    let r_open = MeshArtifact::audit_manifold_f64(&box_t[2..], 0.0, 0.005, 2.0e-6).unwrap();
    assert!(!r_open.is_watertight_manifold);
    assert_eq!(r_open.open_edges, 4);
    assert_eq!(r_open.submerged_open_edges, 4);
    assert!((r_open.submerged_open_length_m - 4.0).abs() < 1.0e-12);

    // Flip orientation of 1 triangle: 3 inconsistent-winding edges
    let mut box_flip = box_t.clone();
    box_flip[0] = [
        box_t[0][0], box_t[0][1], box_t[0][2],
        box_t[0][6], box_t[0][7], box_t[0][8],
        box_t[0][3], box_t[0][4], box_t[0][5],
    ];
    let r_flip = MeshArtifact::audit_manifold_f64(&box_flip, 0.0, 0.005, 2.0e-6).unwrap();
    assert!(!r_flip.is_watertight_manifold);
    assert_eq!(r_flip.inconsistent_winding_edges, 3);

    // to_body_frame odd & double reflections must preserve outward winding (+vol)
    let box_ref = MeshArtifact::to_body_frame_f64(&box_t, 1.0, true, 0.0, 0.0, false);
    let r_ref = MeshArtifact::audit_manifold_f64(&box_ref, 0.0, 0.005, 2.0e-6).unwrap();
    assert!(r_ref.is_watertight_manifold && (r_ref.signed_volume_m3 - 1.0).abs() < 1.0e-12);
    let box_dref = MeshArtifact::to_body_frame_f64(&box_t, 1.0, true, 0.0, 0.0, true);
    assert!(MeshArtifact::audit_manifold_f64(&box_dref, 0.0, 0.005, 2.0e-6).unwrap().is_watertight_manifold);

    // Waterline-crossing crack must still flag submerged_open_edges
    let tall = make_box_tris_f64(1.0, 1.0, -0.15, 0.50);
    let no_side: Vec<[f64; 9]> = tall
        .into_iter()
        .filter(|t| !((t[0] - 0.5).abs() < 1.0e-9 && (t[3] - 0.5).abs() < 1.0e-9 && (t[6] - 0.5).abs() < 1.0e-9))
        .collect();
    let r_wl = MeshArtifact::audit_manifold_f64(&no_side, 0.0, 0.005, 2.0e-6).unwrap();
    assert!(r_wl.submerged_open_edges > 0);

    // Degenerate zero-area collinear triangle must not corrupt edge topology
    let mut with_deg = box_t.clone();
    with_deg.push([0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let r_deg = MeshArtifact::audit_manifold_f64(&with_deg, 0.0, 0.005, 2.0e-6).unwrap();
    assert!(r_deg.is_watertight_manifold && r_deg.degenerate_triangles == 1);

    // Vertices jittered within weld_tol must weld cleanly
    let mut jitter = box_t.clone();
    jitter[0][0] += 0.8e-6;
    let r_weld = MeshArtifact::audit_manifold_f64(&jitter, 0.0, 0.005, 2.0e-6).unwrap();
    assert!(r_weld.is_watertight_manifold);

    // -0.0 vs +0.0 vertices at weld_tol == 0.0 must still weld cleanly
    let mut neg_zero = make_box_tris_f64(1.0, 1.0, 0.0, 1.0);
    neg_zero[0][2] = -0.0;
    assert!(MeshArtifact::audit_manifold_f64(&neg_zero, 0.5, 0.005, 0.0).unwrap().is_watertight_manifold);

    // Non-finite coordinates, negative weld_tol, and extreme overflow coordinates must return Err
    let mut nan_box = box_t.clone();
    nan_box[0][0] = f64::NAN;
    assert!(MeshArtifact::audit_manifold_f64(&nan_box, 0.0, 0.005, 2.0e-6).is_err());
    assert!(MeshArtifact::audit_manifold_f64(&box_t, 0.0, 0.005, -1.0e-6).is_err());
    let mut huge_box = box_t;
    huge_box[0][0] = 1.0e30;
    assert!(MeshArtifact::audit_manifold_f64(&huge_box, 0.0, 0.005, 1.0e-6).is_err());
}

#[test]
fn test_new_validation_datasets() {
    let lit = repo_root().join("validation/literature");
    let read_json = |name: &str| -> serde_json::Value {
        let raw = fs::read_to_string(lit.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {name}: {e}"))
    };

    // Hulme (1982) hemisphere
    let hulme = read_json("hulme_1982_hemisphere.json");
    let asym = &hulme["normalizations"]["asymptotic_limits"];
    assert!((asym["heave_a33_k0R_inf"].as_f64().unwrap() - 0.5000).abs() < 1.0e-4);
    assert!((asym["surge_a11_k0R_inf"].as_f64().unwrap() - 0.2732).abs() < 1.0e-4);
    assert!(hulme["heave_table1"].as_array().unwrap().len() >= 26);
    assert!(hulme["surge_table2"].as_array().unwrap().len() >= 28);

    // DSYHS RAW added resistance
    let dsyhs = read_json("dsyhs_raw_added_resistance.json");
    assert_eq!(dsyhs["block_count"].as_u64().unwrap(), 88);
    let s01 = dsyhs["baked_brick_reference_curves"]["Sysser01"]["curves_Raw_over_rho_g_Lwl_za2"]
        ["Fn_0.35"]["beta_180deg"]
        .as_array()
        .unwrap();
    let max_raw = s01
        .iter()
        .map(|p| p[1].as_f64().unwrap())
        .fold(0.0_f64, f64::max);
    assert!(max_raw > 0.25);

    // DTMB 5415 / 5512 enriched roll decay
    let dtmb = read_json("dtmb5415_roll_decay_pmm.json");
    let iihr = &dtmb["dtmb5512_iihr_advancing_full_archive"];
    assert_eq!(iihr["n_raw_runs"].as_u64().unwrap(), 139);
    let rows = iihr["bk_minus_bh_10deg_by_Fr"].as_array().unwrap();
    assert!(rows.len() >= 5);
    for row in rows {
        assert!(row["delta_BK_minus_BH_log_dec"].as_f64().unwrap() > 0.0);
    }
    assert!(
        (dtmb["dtmb5415_strathclyde_roll_decay_bare_zero_speed"]["T_phi_measured_table4_s"]
            .as_f64()
            .unwrap()
            - 1.3699)
            .abs()
            < 1.0e-4
    );

    // ACE Southern Ocean & S175 modern extreme waves
    let ace = read_json("ace_full_scale_sea_state.json");
    assert!(ace["summary_statistics"]["n_valid_5min_records"].as_u64().unwrap() > 17000);
    assert_eq!(ace["curated_sea_states"].as_array().unwrap().len(), 12);

    let s175 = read_json("s175_modern_extreme_waves.json");
    assert_eq!(s175["logbook_sheets"].as_object().unwrap().len(), 5);
}

#[test]
fn test_vertical_eddy_damping_and_ledger() {
    // 1. VerticalForceLedger rejects double-counting wave radiation or layering on VOF
    assert!(VerticalForceLedger::default().validate().is_ok());
    assert!(
        VerticalForceLedger {
            wave_radiation_owner: "potential_flow".into(),
            viscous_vertical_owner: "cross_flow_eddy".into(),
            include_wave_term: true,
        }
        .validate()
        .is_err()
    );
    assert!(
        VerticalForceLedger {
            wave_radiation_owner: "vof".into(),
            viscous_vertical_owner: "cross_flow_eddy".into(),
            include_wave_term: false,
        }
        .validate()
        .is_err()
    );

    // 2. Geometry selectivity: slender parabolic Wigley << full flat-bottom container midbody
    let cd_wig = heave_section_eddy_cd(0.30, 0.1875, 2.0 / 3.0);
    let cd_kcs = heave_section_eddy_cd(1.019, 0.342, 0.985);
    assert!(cd_wig > 0.0 && cd_wig < 0.12 && cd_kcs > 0.70);
    assert_eq!(heave_section_eddy_cd(0.0, 0.3, 0.9), 0.0);

    // 3. Exact passivity (fz*w + my*q <= 0) & odd symmetry
    let (bl, bq) = heave_section_visc_coeffs(1000.0, 1.019, 0.342, 0.95, 2.205, 1.0);
    assert!(bl > 0.0 && bq > 0.0);
    for rx in [-2.5_f64, 0.0, 1.75] {
        for wb in [-0.4_f64, 0.0, 0.3] {
            for qb in [-0.25_f64, 0.0, 0.18] {
                let (fz, my) = heave_pitch_section_force_moment(wb, qb, rx, bl * 0.2, bq * 0.2);
                assert!(fz * wb + my * qb <= 1.0e-15);
                let (fz_n, my_n) = heave_pitch_section_force_moment(-wb, -qb, rx, bl * 0.2, bq * 0.2);
                assert!((fz_n + fz).abs() < 1.0e-12 && (my_n + my).abs() < 1.0e-12);
            }
        }
    }

    // 4. Box mesh section extraction, PSD 2x2 damping matrix, & |r_x|^3 B55_quad scaling
    let box_t = make_box_tris_f64(4.0, 1.0, -0.5, 0.5);
    let secs = extract_station_sections_from_tris(&box_t, 16, 0.0);
    assert_eq!(secs.len(), 16);
    for s in &secs {
        assert!((s.beam - 1.0).abs() < 1.0e-4);
        assert!((s.draft - 0.5).abs() < 1.0e-4);
        assert!(s.sigma > 0.99);
        assert!((s.dx - 0.25).abs() < 1.0e-9);
    }
    let (stations, bd) =
        hull_vertical_damping_stations(1000.0, &secs, 0.25, 2.0, 0.70, &VerticalForceLedger::default())
            .unwrap();
    assert_eq!(stations.len(), 16);
    assert!(bd.b33_lin > 0.0 && bd.b55_lin > 0.0);
    assert!(bd.b33_lin * bd.b55_lin - bd.b35_lin * bd.b35_lin >= 0.0);
    let q_test = 0.35;
    let my_sum: f64 = stations
        .iter()
        .map(|s| heave_pitch_section_force_moment(0.0, q_test, s[0], s[1], s[2]).1)
        .sum();
    let my_exp = -(bd.b55_lin * q_test + bd.b55_quad * q_test.abs() * q_test);
    assert!((my_sum - my_exp).abs() < 1.0e-10);

    // 5. Centerplane-spanning flat-bottom plate & fully submerged bulb
    let flat_plate = [
        [-1.0, -0.5, -0.4, 1.0, -0.5, -0.4, 1.0, 0.5, -0.4],
        [-1.0, -0.5, -0.4, 1.0, 0.5, -0.4, -1.0, 0.5, -0.4],
    ];
    let secs_plate = extract_station_sections_from_tris(&flat_plate, 4, 0.0);
    assert_eq!(secs_plate.len(), 4);
    for s in &secs_plate {
        assert!((s.beam - 1.0).abs() < 1.0e-6 && (s.draft - 0.4).abs() < 1.0e-6);
    }

    let bulb = make_box_tris_f64(2.0, 0.6, -0.5, -0.25);
    let secs_bulb = extract_station_sections_from_tris(&bulb, 4, 0.0);
    assert_eq!(secs_bulb.len(), 4);
    for s in &secs_bulb {
        assert!((s.beam - 0.6).abs() < 1.0e-4);
        assert!((s.draft - 0.5).abs() < 1.0e-4);
        assert!((s.sigma - 0.5).abs() < 0.04, "bulb sigma={}", s.sigma);
    }
}
