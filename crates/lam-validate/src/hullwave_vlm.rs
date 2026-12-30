//! Native Rust Milestone 7 Validation Suite (`hullwave_vlm`, replacing `scripts/validate_hullwave_vlm.py`):
//! Potential-Split Vortex-Lattice Method (VLM) & Circular-Buffer Frozen Wake (`lam_hullwave/hullwave_vlm.lay`).
//!
//! Validates all 7 foil & coupling benchmarks directly on compiled `HullwaveVlmKernels`:
//! - 7.1: Thin-aerofoil theory (high-AR flat plate `CL = 2*pi*sin(alpha)` & parabolic camber `4*pi*f/c`)
//! - 7.2: 3D Elliptic wing (`AR = 8`) lift slope vs Helmbold & induced drag `CDi` vs `CL^2/(pi*AR)`
//! - 7.3: Flat-plate heave & pitch added mass (`hw_vlm_modal_added_mass_f64`) vs analytic `pi/4*rho*c^2*b`
//! - 7.4: Wagner indicial step response with circular wake buffer wrap-around
//! - 7.5: Theodorsen unsteady harmonic heave oscillation (`k = 0.2`, amplitude & phase vs `C(k) + ik/2`)
//! - 7.6: Submerged hydrofoil two-way potential split (`phi = phi_r + phi_v`) on 3D sigma-grid free surface
//! - 7.7: Coupled 6-DOF heaving light hull + submerged lifting foil at high added-mass ratio (`A33/M > 4.5`)
//!        + mutual hull-foil Neumann no-penetration sign check (`hw_vlm_cutcell_rhs_f64`)

use std::f64::consts::PI;

use lam_gen_hullwave_vlm::{
    Complex_F64, HullwaveVlmKernels, HwCutCellData_lay_F64, HwVlmPanel_lay_F64, HwVlmRing_lay_F64,
    HwVlmWorldPanel_lay_F64, Quat2x2_F64, Tuple2, Tuple2_2, Vec3_F64,
};
use lam_rt::Runtime;
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, max_or_nan};

const RHO_W: f64 = 1000.0;
const GRAV: f64 = 9.81;

fn v3(x: f64, y: f64, z: f64) -> Vec3_F64 {
    Vec3_F64 { x, y, z }
}

fn sub3(a: Vec3_F64, b: Vec3_F64) -> Vec3_F64 {
    Vec3_F64 {
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
    }
}

fn cross3(a: Vec3_F64, b: Vec3_F64) -> Vec3_F64 {
    Vec3_F64 {
        x: a.y * b.z - a.z * b.y,
        y: a.z * b.x - a.x * b.z,
        z: a.x * b.y - a.y * b.x,
    }
}

fn norm3(a: Vec3_F64) -> f64 {
    (a.x * a.x + a.y * a.y + a.z * a.z).sqrt()
}

fn quat_id() -> Quat2x2_F64 {
    Quat2x2_F64 {
        wx: Complex_F64 { re: 1.0, im: 0.0 },
        yz: Complex_F64 { re: 0.0, im: 0.0 },
    }
}

fn wpanel_to_body_panel(wp: &HwVlmWorldPanel_lay_F64) -> HwVlmPanel_lay_F64 {
    HwVlmPanel_lay_F64 {
        p0: wp.p0,
        p1: wp.p1,
        p2: wp.p2,
        p3: wp.p3,
        xc: wp.xc,
        n: wp.n,
        area: wp.area,
        coreEps: wp.coreEps,
        foilId: 0,
        upIdx: wp.upIdx,
        isTe: wp.isTe,
        spanIdx: wp.spanIdx,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_foil_mesh(
    chord: f64,
    span: f64,
    nc: usize,
    ns: usize,
    z0: f64,
    alpha_rad: f64,
    camber: f64,
    elliptic: bool,
    cosine_span: bool,
    cosine_chord: bool,
    core_eps: f64,
    x_center: f64,
) -> (Vec<HwVlmWorldPanel_lay_F64>, Vec<i32>, f64) {
    let (sa, ca) = alpha_rad.sin_cos();
    let y_edges: Vec<f64> = (0..=ns)
        .map(|i| {
            let f = (i as f64) / (ns as f64);
            if cosine_span {
                0.5 * span * (PI * f).cos()
            } else {
                0.5 * span * (1.0 - 2.0 * f)
            }
        })
        .collect();
    let s_edges: Vec<f64> = (0..=nc)
        .map(|i| {
            let f = (i as f64) / (nc as f64);
            if cosine_chord {
                0.5 * (1.0 - (PI * f).cos())
            } else {
                f
            }
        })
        .collect();
    let mut s_v = vec![0.0_f64; nc + 1];
    let mut s_c = vec![0.0_f64; nc];
    for ic in 0..nc {
        let ds = s_edges[ic + 1] - s_edges[ic];
        s_v[ic] = s_edges[ic] + 0.25 * ds;
        s_c[ic] = s_edges[ic] + 0.75 * ds;
    }
    s_v[nc] = 1.0 + 0.25 * (s_edges[nc] - s_edges[nc - 1]);

    let chord_at = |y: f64| -> f64 {
        if !elliptic {
            return chord;
        }
        let eta = (2.0 * y / span).abs().min(0.985);
        chord * (1.0 - eta * eta).sqrt()
    };
    let surf_pt = |s_frac: f64, y: f64, c_loc: f64| -> Vec3_F64 {
        let xi = (s_frac - 0.5) * c_loc;
        let zc = 4.0 * camber * s_frac * (1.0 - s_frac) * c_loc;
        let xr = xi * ca + zc * sa;
        let zr = -xi * sa + zc * ca;
        v3(x_center + xr, y, z0 + zr)
    };
    let surf_normal = |s_frac: f64| -> Vec3_F64 {
        let dz_ds = 4.0 * camber * (1.0 - 2.0 * s_frac);
        let (mut nx0, mut nz0) = (-dz_ds, 1.0);
        let inv = 1.0 / nx0.hypot(nz0);
        nx0 *= inv;
        nz0 *= inv;
        v3(nx0 * ca + nz0 * sa, 0.0, -nx0 * sa + nz0 * ca)
    };

    let nb = nc * ns;
    let mut wpanels = vec![HwVlmWorldPanel_lay_F64::default(); nb];
    let mut te_idx = vec![0i32; ns];
    let mut s_ref = 0.0_f64;
    for ic in 0..nc {
        let (s0_v, s1_v, sc_l) = (s_v[ic], s_v[ic + 1], s_c[ic]);
        let (s_a, s_b) = (s_edges[ic], s_edges[ic + 1]);
        for ispan in 0..ns {
            let (y0, y1) = (y_edges[ispan], y_edges[ispan + 1]);
            let ym = 0.5 * (y0 + y1);
            let (cm, c0, c1) = (chord_at(ym), chord_at(y0), chord_at(y1));
            let p0 = surf_pt(s0_v, y0, c0);
            let p1 = surf_pt(s0_v, y1, c1);
            let p2 = surf_pt(s1_v, y1, c1);
            let p3 = surf_pt(s1_v, y0, c0);
            let xc = surf_pt(sc_l, ym, cm);
            let n = surf_normal(sc_l);
            let pa0 = surf_pt(s_a, y0, c0);
            let pa1 = surf_pt(s_a, y1, c1);
            let pa2 = surf_pt(s_b, y1, c1);
            let pa3 = surf_pt(s_b, y0, c0);
            let area = 0.5
                * (norm3(cross3(sub3(pa1, pa0), sub3(pa2, pa0)))
                    + norm3(cross3(sub3(pa2, pa0), sub3(pa3, pa0))));
            s_ref += area;
            let idx = ic * ns + ispan;
            wpanels[idx] = HwVlmWorldPanel_lay_F64 {
                p0,
                p1,
                p2,
                p3,
                xc,
                n,
                area,
                coreEps: core_eps,
                upIdx: if ic > 0 { ((ic - 1) * ns + ispan) as i32 } else { -1 },
                isTe: if ic == nc - 1 { 1 } else { 0 },
                spanIdx: ispan as i32,
            };
            if ic == nc - 1 {
                te_idx[ispan] = idx as i32;
            }
        }
    }
    (wpanels, te_idx, s_ref)
}

fn make_long_steady_wake(
    wpanels: &[HwVlmWorldPanel_lay_F64],
    te_idx: &[i32],
    length: f64,
    wake_eps: f64,
) -> Vec<HwVlmRing_lay_F64> {
    te_idx
        .iter()
        .map(|&ti| {
            let te = &wpanels[ti as usize];
            HwVlmRing_lay_F64 {
                p0: te.p3,
                p1: te.p2,
                p2: v3(te.p2.x + length, te.p2.y, te.p2.z),
                p3: v3(te.p3.x + length, te.p3.y, te.p3.z),
                gamma: 0.0,
                coreEps: wake_eps,
            }
        })
        .collect()
}

fn solve_steady_vlm(
    rt: &Runtime,
    k: &HullwaveVlmKernels,
    wpanels: &[HwVlmWorldPanel_lay_F64],
    te_idx: &[i32],
    u_inf: f64,
    wake_len: f64,
) -> Result<(Vec<f64>, Vec<HwVlmRing_lay_F64>, Vec3_F64), String> {
    let nb = wpanels.len();
    let wp_b = rt.buffer_from_slice(wpanels).map_err(|e| e.to_string())?;
    let mut wake = make_long_steady_wake(wpanels, te_idx, wake_len, 1.0e-4);
    let u_ext: Vec<Vec3_F64> = vec![v3(u_inf, 0.0, 0.0); nb];
    let u_ext_b = rt.buffer_from_slice(&u_ext).map_err(|e| e.to_string())?;
    let z3 = v3(0.0, 0.0, 0.0);
    let mut gamma = vec![0.0_f64; nb];
    for _ in 0..120 {
        let wk_b = rt.buffer_from_slice(&wake).map_err(|e| e.to_string())?;
        let g_new = k
            .hw_vlm_solve_gamma_f64(&wp_b, &wk_b, &u_ext_b, z3, z3, z3, 0, 0.0)
            .map_err(|e| e.to_string())?
            .to_vec();
        let mut diff = 0.0_f64;
        for (a, b) in g_new.iter().zip(gamma.iter()) {
            diff = max_or_nan(diff, (a - b).abs());
        }
        gamma = g_new;
        for (col, &ti) in te_idx.iter().enumerate() {
            wake[col].gamma = gamma[ti as usize];
        }
        if diff < 1.0e-12 {
            break;
        }
    }
    let g_b = rt.buffer_from_slice(&gamma).map_err(|e| e.to_string())?;
    let gdot_b = rt.alloc_zeroed::<f64>(nb).map_err(|e| e.to_string())?;
    let wk_b = rt.buffer_from_slice(&wake).map_err(|e| e.to_string())?;
    let fout = k
        .hw_vlm_forces_f64(&wp_b, &g_b, &gdot_b, &wk_b, &u_ext_b, z3, z3, z3, RHO_W, 0, 0.0)
        .map_err(|e| e.to_string())?;
    Ok((gamma, wake, fout.circForce))
}

fn theodorsen_c(k: f64) -> (f64, f64) {
    // High-accuracy Bessel J0, J1 via trapezoidal quadrature & Y0, Y1 via Abramowitz & Stegun series
    let n = 4096usize;
    let dth = PI / (n as f64);
    let mut j0 = 0.0_f64;
    let mut j1 = 0.0_f64;
    for i in 0..=n {
        let th = (i as f64) * dth;
        let w = if i == 0 || i == n { 0.5 } else { 1.0 };
        j0 += w * (k * th.sin()).cos();
        j1 += w * (th - k * th.sin()).cos();
    }
    j0 *= dth / PI;
    j1 *= dth / PI;
    let gamma_e = 0.5772156649015329_f64;
    let mut s0 = 0.0_f64;
    let mut harm = 0.0_f64;
    let mut term = 1.0_f64;
    for m in 1..25 {
        term *= -(0.25 * k * k) / ((m * m) as f64);
        harm += 1.0 / (m as f64);
        s0 += term * harm;
    }
    let y0 = (2.0 / PI) * (((0.5 * k).ln() + gamma_e) * j0 - s0);

    let mut s1 = 0.0_f64;
    let mut hm = 0.0_f64;
    let mut t1 = 0.5 * k;
    for m in 0..25 {
        let h_next = hm + 1.0 / ((m + 1) as f64);
        s1 += t1 * (hm + h_next);
        hm = h_next;
        t1 *= -(0.25 * k * k) / (((m + 1) * (m + 2)) as f64);
    }
    let y1 = (2.0 / PI) * (((0.5 * k).ln() + gamma_e) * j1 - 1.0 / k - 0.5 * s1);
    // H0^(2) = J0 - i Y0, H1^(2) = J1 - i Y1
    // C(k) = H1 / (H1 + i H0) = (J1 - i Y1) / ((J1 + Y0) + i (J0 - Y1))
    let (ar, ai) = (j1, -y1);
    let (br, bi) = (j1 + y0, j0 - y1);
    let den = br * br + bi * bi;
    ((ar * br + ai * bi) / den, (ai * br - ar * bi) / den)
}

fn sigma_nodes_stretched(nz: usize, beta: f64) -> Vec<f64> {
    let sh = beta.sinh();
    (0..nz)
        .map(|k| {
            let u = (k as f64) / ((nz - 1) as f64);
            -((beta * (1.0 - u)).sinh() / sh)
        })
        .collect()
}

fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>, String> {
    let n = b.len();
    for col in 0..n {
        let mut piv = col;
        for row in (col + 1)..n {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let diag = a[col][col];
        if !diag.is_finite() || diag.abs() < 1.0e-18 {
            return Err("singular linear system in hullwave_vlm".to_string());
        }
        for row in (col + 1)..n {
            let f = a[row][col] / diag;
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut rhs = b[i];
        for j in (i + 1)..n {
            rhs -= a[i][j] * x[j];
        }
        x[i] = rhs / a[i][i];
    }
    Ok(x)
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let k = HullwaveVlmKernels::new(&rt).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let mut checks = Vec::new();
    let z3 = v3(0.0, 0.0, 0.0);

    // --- Test 7.1: Thin-Aerofoil Theory (Flat Plate & Parabolic Camber) ---
    let mut t71_max_err = 0.0_f64;
    {
        let u_inf = 2.0_f64;
        let q_dyn = 0.5 * RHO_W * u_inf * u_inf;
        let (chord, span, nc, ns) = (0.25, 60.0, 8, 25);
        let mid_col = ns / 2;
        for deg in [2.0_f64, 5.0, 8.0] {
            let alpha = deg.to_radians();
            let (wp, te_idx, _) =
                make_foil_mesh(chord, span, nc, ns, 0.0, alpha, 0.0, false, true, false, 1.0e-4, 0.0);
            let (gamma, _, _) = solve_steady_vlm(&rt, &k, &wp, &te_idx, u_inf, 200.0)?;
            let g2d = -gamma[te_idx[mid_col] as usize];
            let cl_2d = (RHO_W * u_inf * g2d) / (q_dyn * chord);
            let cl_exact = 2.0 * PI * alpha.sin();
            t71_max_err = max_or_nan(t71_max_err, (cl_2d - cl_exact).abs() / cl_exact);
        }
        for camb in [0.02_f64, 0.04] {
            let (wp, te_idx, _) =
                make_foil_mesh(chord, span, nc, ns, 0.0, 0.0, camb, false, true, false, 1.0e-4, 0.0);
            let (gamma, _, _) = solve_steady_vlm(&rt, &k, &wp, &te_idx, u_inf, 200.0)?;
            let g2d = -gamma[te_idx[mid_col] as usize];
            let cl_2d = (RHO_W * u_inf * g2d) / (q_dyn * chord);
            let cl_exact = 4.0 * PI * camb;
            t71_max_err = max_or_nan(t71_max_err, (cl_2d - cl_exact).abs() / cl_exact);
        }
    }
    let ok71 = t71_max_err.is_finite() && t71_max_err < 0.02;
    checks.push(if ok71 {
        CheckLine::pass(format!("7.1 Thin-aerofoil flat plate & camber CL: max_err={:.2}% (<2%)", 100.0 * t71_max_err))
    } else {
        CheckLine::fail(format!("7.1 Thin-aerofoil flat plate & camber CL: max_err={:.2}%", 100.0 * t71_max_err))
    });

    // --- Test 7.2: 3D Elliptic Wing (AR = 8) vs Helmbold & Induced Drag ---
    let (err_cl72, err_cdi72, e_oswald) = {
        let u_inf = 2.0_f64;
        let q_dyn = 0.5 * RHO_W * u_inf * u_inf;
        let span = 2.0_f64;
        let c0 = 4.0 * span / (PI * 8.0);
        let alpha = 5.0_f64.to_radians();
        let (wp, te_idx, s_ref) =
            make_foil_mesh(c0, span, 6, 24, 0.0, alpha, 0.0, true, false, false, 1.0e-4, 0.0);
        let ar = (span * span) / s_ref;
        let (_, _, f_circ) = solve_steady_vlm(&rt, &k, &wp, &te_idx, u_inf, 40.0)?;
        let cl = f_circ.z / (q_dyn * s_ref);
        let cdi = f_circ.x / (q_dyn * s_ref);
        let cl_alpha = cl / alpha;
        let cl_alpha_hb = (2.0 * PI * ar) / (2.0 + (ar * ar + 4.0).sqrt());
        let cdi_ex = (cl * cl) / (PI * ar);
        (
            (cl_alpha - cl_alpha_hb).abs() / cl_alpha_hb,
            (cdi - cdi_ex).abs() / cdi_ex,
            cdi_ex / cdi.max(1.0e-12),
        )
    };
    let ok72 = err_cl72.is_finite() && err_cdi72.is_finite() && err_cl72 < 0.02 && err_cdi72 < 0.06;
    checks.push(if ok72 {
        CheckLine::pass(format!(
            "7.2 3D Elliptic wing (AR=8): CLa_err={:.2}% (<2%), CDi_err={:.2}% (<6%), e={e_oswald:.3}",
            100.0 * err_cl72,
            100.0 * err_cdi72
        ))
    } else {
        CheckLine::fail(format!(
            "7.2 3D Elliptic wing (AR=8): CLa_err={:.2}%, CDi_err={:.2}%",
            100.0 * err_cl72,
            100.0 * err_cdi72
        ))
    });

    // --- Test 7.3: Flat-Plate Heave & Pitch Added Mass ---
    let (err33, err55, sym_err) = {
        let (chord, span) = (0.25_f64, 20.0_f64);
        let (wp, _, _) =
            make_foil_mesh(chord, span, 20, 20, 0.0, 0.0, 0.0, false, true, true, 1.0e-4, 0.0);
        let wp_b = rt.buffer_from_slice(&wp).map_err(|e| e.to_string())?;
        let am = k
            .hw_vlm_modal_added_mass_f64(&wp_b, z3, RHO_W, 0, 0.0)
            .map_err(|e| e.to_string())?
            .to_vec();
        let a33_ex = RHO_W * (PI / 4.0) * chord * chord * span;
        let a55_ex = RHO_W * (PI / 128.0) * chord.powi(4) * span;
        let mut sym = 0.0_f64;
        for r in 0..6 {
            for c in 0..6 {
                sym = max_or_nan(sym, (am[r * 6 + c] - am[c * 6 + r]).abs());
            }
        }
        (
            (am[2 * 6 + 2] - a33_ex).abs() / a33_ex,
            (am[4 * 6 + 4] - a55_ex).abs() / a55_ex,
            sym,
        )
    };
    let ok73 = sym_err.is_finite()
        && err33.is_finite()
        && err55.is_finite()
        && sym_err < 1.0e-13
        && err33 < 0.015
        && err55 < 0.03;
    checks.push(if ok73 {
        CheckLine::pass(format!(
            "7.3 Flat-plate added mass: A33_err={:.2}% (<1.5%), A55_err={:.2}% (<3%), sym={sym_err:.1e}",
            100.0 * err33,
            100.0 * err55
        ))
    } else {
        CheckLine::fail(format!(
            "7.3 Flat-plate added mass: A33_err={:.2}%, A55_err={:.2}%, sym={sym_err:.1e}",
            100.0 * err33,
            100.0 * err55
        ))
    });

    // --- Test 7.4: Wagner Indicial Step Response (Circular Wake Buffer + Wrap-Around) ---
    let (t74_ok, t74_max_err) = {
        let u_inf = 2.0_f64;
        let (chord, span, nc, ns) = (0.20, 40.0, 16, 15);
        let mid = ns / 2;
        let alpha = 2.0_f64.to_radians();
        let (wp, te_idx, _) =
            make_foil_mesh(chord, span, nc, ns, 0.0, alpha, 0.0, false, true, false, 1.0e-4, 0.0);
        let nb = wp.len();
        let (g_steady, _, _) = solve_steady_vlm(&rt, &k, &wp, &te_idx, u_inf, 160.0)?;
        let dy_mid = (wp[mid].p1.y - wp[mid].p0.y).abs();
        let l2d_steady = RHO_W * u_inf * (-g_steady[te_idx[mid] as usize]) * dy_mid;

        let dt = (chord / (nc as f64)) / u_inf;
        let n_steps = 98usize;
        let n_wake_rows = 72usize;
        let wp_b = rt.buffer_from_slice(&wp).map_err(|e| e.to_string())?;
        let te_b = rt.buffer_from_slice(&te_idx).map_err(|e| e.to_string())?;
        let mut wk_b = rt
            .alloc_zeroed::<HwVlmRing_lay_F64>(n_wake_rows * ns)
            .map_err(|e| e.to_string())?;
        let u_ext_b = rt
            .buffer_from_slice(&vec![v3(u_inf, 0.0, 0.0); nb])
            .map_err(|e| e.to_string())?;
        let u_conv = v3(u_inf, 0.0, 0.0);

        let mut gamma_prev = vec![0.0_f64; nb];
        let mut l2d_c_prev = 0.0_f64;
        let mut head_row = 0i32;
        let mut prev_row = 0i32;
        let targets = [2.0_f64, 4.0, 8.0, 12.0];
        let mut sampled: [Option<(f64, f64)>; 4] = [None; 4];
        let mut all_finite = true;

        for step in 0..n_steps {
            let g_b = k
                .hw_vlm_solve_gamma_f64(&wp_b, &wk_b, &u_ext_b, z3, z3, z3, 0, 0.0)
                .map_err(|e| e.to_string())?;
            let gamma = g_b.to_vec();
            let gamma_dot: Vec<f64> = if step == 0 {
                vec![0.0; nb]
            } else {
                gamma
                    .iter()
                    .zip(gamma_prev.iter())
                    .map(|(a, b)| (a - b) / dt)
                    .collect()
            };
            if step % 8 == 0 || step == n_steps - 1 {
                let gdot_b = rt.buffer_from_slice(&gamma_dot).map_err(|e| e.to_string())?;
                let fout = k
                    .hw_vlm_forces_f64(&wp_b, &g_b, &gdot_b, &wk_b, &u_ext_b, z3, z3, z3, RHO_W, 0, 0.0)
                    .map_err(|e| e.to_string())?;
                if !fout.force.x.is_finite() || !fout.force.y.is_finite() || !fout.force.z.is_finite() {
                    all_finite = false;
                }
            }
            let l2d_c = RHO_W * u_inf * (-gamma[te_idx[mid] as usize]) * dy_mid;
            if step > 0 {
                let mut l2d_a = 0.0_f64;
                for ic in 0..nc {
                    l2d_a += -RHO_W * gamma_dot[ic * ns + mid] * wp[ic * ns + mid].area;
                }
                let s_nd = 2.0 * u_inf * (((step as f64) - 0.5) * dt) / chord;
                let ratio = (0.5 * (l2d_c + l2d_c_prev) + l2d_a) / l2d_steady;
                for (ti, &ts) in targets.iter().enumerate() {
                    if sampled[ti].is_none() && s_nd >= ts - 1.0e-9 {
                        sampled[ti] = Some((s_nd, ratio));
                    }
                }
            }
            wk_b = k
                .hw_vlm_wake_step_f64(
                    &wk_b,
                    &wp_b,
                    &g_b,
                    &te_b,
                    head_row,
                    prev_row,
                    if step > 0 { 1 } else { 0 },
                    u_conv,
                    dt,
                    1.0e-4,
                    ns as i32,
                )
                .map_err(|e| e.to_string())?;
            prev_row = head_row;
            head_row = (head_row + 1) % (n_wake_rows as i32);
            gamma_prev = gamma;
            l2d_c_prev = l2d_c;
        }
        let mut max_e = 0.0_f64;
        let mut ok = all_finite;
        for (ti, &ts) in targets.iter().enumerate() {
            if let Some((s_nd, ratio)) = sampled[ti] {
                let wref = 1.0 - 0.165 * (-0.0455 * s_nd).exp() - 0.335 * (-0.30 * s_nd).exp();
                let err = (ratio - wref).abs() / wref;
                max_e = max_or_nan(max_e, err);
                let tol = if ts <= 2.0 { 0.06 } else { 0.04 };
                if !err.is_finite() || err >= tol {
                    ok = false;
                }
            } else {
                ok = false;
            }
        }
        (ok, max_e)
    };
    checks.push(if t74_ok {
        CheckLine::pass(format!("7.4 Wagner indicial step (circular wake wrap-around): max_err={:.2}%", 100.0 * t74_max_err))
    } else {
        CheckLine::fail(format!("7.4 Wagner indicial step: max_err={:.2}%", 100.0 * t74_max_err))
    });

    // --- Test 7.5: Theodorsen Harmonic Heave Oscillation (k = 0.2) ---
    let (amp_err75, phase_err75) = {
        let u_inf = 2.0_f64;
        let (chord, span, nc, ns) = (0.20, 8.0, 6, 16);
        let k_red = 0.20_f64;
        let omega_f = 2.0 * u_inf * k_red / chord;
        let period = 2.0 * PI / omega_f;
        let z_amp = 0.004_f64;

        let (wp_base, te_idx, _) =
            make_foil_mesh(chord, span, nc, ns, 0.0, 0.0, 0.0, false, false, false, 1.0e-4, 0.0);
        let nb = wp_base.len();
        let panels: Vec<HwVlmPanel_lay_F64> = wp_base.iter().map(wpanel_to_body_panel).collect();
        let panels_b = rt.buffer_from_slice(&panels).map_err(|e| e.to_string())?;
        let te_b = rt.buffer_from_slice(&te_idx).map_err(|e| e.to_string())?;
        let u_ext_b = rt
            .buffer_from_slice(&vec![v3(u_inf, 0.0, 0.0); nb])
            .map_err(|e| e.to_string())?;

        let steps_per_period = 48usize;
        let dt = period / (steps_per_period as f64);
        let n_periods = 3usize;
        let n_steps = n_periods * steps_per_period;
        let n_wake_rows = 80usize;
        let mut wk_b = rt
            .alloc_zeroed::<HwVlmRing_lay_F64>(n_wake_rows * ns)
            .map_err(|e| e.to_string())?;
        let mut gamma_prev = vec![0.0_f64; nb];
        let mut head_row = 0i32;
        let mut prev_row = 0i32;
        let mut t_hist = Vec::new();
        let mut l_hist = Vec::new();

        for step in 0..n_steps {
            let t = (step as f64) * dt;
            let z_t = z_amp * (omega_f * t).sin();
            let w_t = z_amp * omega_f * (omega_f * t).cos();
            let wp_b = k
                .hw_vlm_transform_f64(&panels_b, v3(0.0, 0.0, z_t), z3, quat_id())
                .map_err(|e| e.to_string())?;
            let g_b = k
                .hw_vlm_solve_gamma_f64(&wp_b, &wk_b, &u_ext_b, v3(0.0, 0.0, z_t), v3(0.0, 0.0, w_t), z3, 0, 0.0)
                .map_err(|e| e.to_string())?;
            let gamma = g_b.to_vec();
            let gdot: Vec<f64> = if step == 0 {
                vec![0.0; nb]
            } else {
                gamma.iter().zip(gamma_prev.iter()).map(|(a, b)| (a - b) / dt).collect()
            };
            let gdot_b = rt.buffer_from_slice(&gdot).map_err(|e| e.to_string())?;
            let fout = k
                .hw_vlm_forces_f64(&wp_b, &g_b, &gdot_b, &wk_b, &u_ext_b, v3(0.0, 0.0, z_t), v3(0.0, 0.0, w_t), z3, RHO_W, 0, 0.0)
                .map_err(|e| e.to_string())?;
            if step >= (n_periods - 1) * steps_per_period {
                t_hist.push(t);
                l_hist.push(fout.force.z);
            }
            wk_b = k
                .hw_vlm_wake_step_f64(
                    &wk_b,
                    &wp_b,
                    &g_b,
                    &te_b,
                    head_row,
                    prev_row,
                    if step > 0 { 1 } else { 0 },
                    v3(u_inf, 0.0, 0.0),
                    dt,
                    1.0e-4,
                    ns as i32,
                )
                .map_err(|e| e.to_string())?;
            prev_row = head_row;
            head_row = (head_row + 1) % (n_wake_rows as i32);
            gamma_prev = gamma;
        }
        let inv_n = 1.0 / (t_hist.len() as f64);
        let a_c = 2.0 * inv_n * t_hist.iter().zip(&l_hist).map(|(t, l)| l * (omega_f * t).cos()).sum::<f64>();
        let a_s = 2.0 * inv_n * t_hist.iter().zip(&l_hist).map(|(t, l)| l * (omega_f * t).sin()).sum::<f64>();
        let (l_re, l_im) = (a_c, -a_s);

        let (ck_re, ck_im) = theodorsen_c(k_red);
        let ar = span / chord;
        let ar_corr = ar / (ar + 2.0);
        let scale = -PI * RHO_W * u_inf * chord * span * (z_amp * omega_f);
        let ex_re = scale * (ar_corr * ck_re);
        let ex_im = scale * (ar_corr * ck_im + 0.5 * k_red);

        let amp_num = l_re.hypot(l_im);
        let amp_ex = ex_re.hypot(ex_im);
        let amp_err = (amp_num - amp_ex).abs() / amp_ex;
        let ph_num = l_im.atan2(l_re).to_degrees();
        let ph_ref = ex_im.atan2(ex_re).to_degrees();
        let mut dph = (ph_num - ph_ref + 180.0).rem_euclid(360.0) - 180.0;
        if dph < -180.0 {
            dph += 360.0;
        }
        (amp_err, dph.abs())
    };
    let ok75 = amp_err75.is_finite() && phase_err75.is_finite() && amp_err75 < 0.08 && phase_err75 < 6.0;
    checks.push(if ok75 {
        CheckLine::pass(format!(
            "7.5 Theodorsen harmonic heave (k=0.2): amp_err={:.2}% (<8%), phase_err={phase_err75:.2} deg (<6 deg)",
            100.0 * amp_err75
        ))
    } else {
        CheckLine::fail(format!(
            "7.5 Theodorsen harmonic heave: amp_err={:.2}%, phase_err={phase_err75:.2} deg",
            100.0 * amp_err75
        ))
    });

    // --- Test 7.6: Submerged Hydrofoil Two-Way Potential Split on 3D Sigma-Grid ---
    let (eta_wake_amp, cl_fs, cd_wave, fs_finite) = {
        let (nx, ny, nz) = (40usize, 16usize, 11usize);
        let nf = nx * ny;
        let n3 = nx * ny * nz;
        let h_depth = 1.6_f64;
        let u_inf = 1.4_f64;
        let x: Vec<f64> = (0..nx).map(|i| -2.5 + 7.0 * (i as f64) / ((nx - 1) as f64)).collect();
        let y: Vec<f64> = (0..ny).map(|j| -1.4 + 2.8 * (j as f64) / ((ny - 1) as f64)).collect();
        let sig = sigma_nodes_stretched(nz, 1.5);
        let dx_u = x[1] - x[0];
        let dy_u = y[1] - y[0];
        let z_nodes: Vec<f64> = sig.iter().map(|&s| -h_depth + (s + 1.0) * h_depth).collect();

        let (wp, te_idx, s_ref) = make_foil_mesh(
            0.25,
            0.80,
            4,
            8,
            -0.25,
            6.0_f64.to_radians(),
            0.0,
            false,
            false,
            false,
            1.0e-4,
            0.0,
        );
        let (nb, ns) = (wp.len(), te_idx.len());
        let q_dyn = 0.5 * RHO_W * u_inf * u_inf;
        let (_, _, f_unb) = solve_steady_vlm(&rt, &k, &wp, &te_idx, u_inf, 20.0)?;
        let cdi_unb = f_unb.x / (q_dyn * s_ref);

        let mut sp_mask = vec![0.0_f64; nf];
        for ix in 0..nx {
            let sx_lo = ((x[0] + 0.8 - x[ix]) / 0.8).max(0.0);
            let sx_hi = ((x[ix] - (x[nx - 1] - 1.0)) / 1.0).max(0.0);
            let rx = sx_lo.max(sx_hi).powi(2);
            for iy in 0..ny {
                let sy_lo = ((y[0] + 0.35 - y[iy]) / 0.35).max(0.0);
                let sy_hi = ((y[iy] - (y[ny - 1] - 0.35)) / 0.35).max(0.0);
                let ry = sy_lo.max(sy_hi).powi(2);
                sp_mask[ix * ny + iy] = rx.max(ry);
            }
        }

        // Precompute orthonormal DCT-II bases Cx (nx x nx), Cy (ny x ny) and vertical profile G_prof (nx x ny x nz)
        let dct2 = |n: usize| -> Vec<f64> {
            let mut c = vec![0.0_f64; n * n];
            for m in 0..n {
                let sc = if m == 0 { (1.0 / (n as f64)).sqrt() } else { (2.0 / (n as f64)).sqrt() };
                for i in 0..n {
                    c[m * n + i] = sc * (PI * (m as f64) * ((i as f64) + 0.5) / (n as f64)).cos();
                }
            }
            c
        };
        let cx = dct2(nx);
        let cy = dct2(ny);
        let lam_x: Vec<f64> = (0..nx)
            .map(|m| 2.0 * (1.0 - (PI * (m as f64) / (nx as f64)).cos()) / (dx_u * dx_u))
            .collect();
        let lam_y: Vec<f64> = (0..ny)
            .map(|m| 2.0 * (1.0 - (PI * (m as f64) / (ny as f64)).cos()) / (dy_u * dy_u))
            .collect();
        let dz_f: Vec<f64> = (0..(nz - 1)).map(|iz| z_nodes[iz + 1] - z_nodes[iz]).collect();
        let mut dz_c = vec![0.0_f64; nz];
        dz_c[0] = 0.5 * dz_f[0];
        dz_c[nz - 1] = 0.5 * dz_f[nz - 2];
        for iz in 1..(nz - 1) {
            dz_c[iz] = 0.5 * (dz_f[iz - 1] + dz_f[iz]);
        }
        let mut g_prof = vec![0.0_f64; n3];
        for mx in 0..nx {
            for my in 0..ny {
                let k2 = lam_x[mx] + lam_y[my];
                let mut cp = vec![0.0_f64; nz - 1];
                for iz in 0..(nz - 1) {
                    let alo = if iz > 0 { 1.0 / dz_f[iz - 1] } else { 0.0 };
                    let ahi = 1.0 / dz_f[iz];
                    let diag = alo + ahi + dz_c[iz] * k2;
                    cp[iz] = if iz == 0 {
                        -ahi / diag
                    } else {
                        -ahi / (diag + alo * cp[iz - 1])
                    };
                }
                let base = (mx * ny + my) * nz;
                g_prof[base + nz - 1] = 1.0;
                for iz in (0..(nz - 1)).rev() {
                    g_prof[base + iz] = -cp[iz] * g_prof[base + iz + 1];
                }
            }
        }

        let solve_laplace_3d = |top_bc: &[f64]| -> Vec<f64> {
            // tmp[mx, b] = sum_a Cx[mx, a] * top_bc[a, b]
            let mut tmp = vec![0.0_f64; nx * ny];
            for mx in 0..nx {
                for b in 0..ny {
                    let mut s = 0.0;
                    for a in 0..nx {
                        s += cx[mx * nx + a] * top_bc[a * ny + b];
                    }
                    tmp[mx * ny + b] = s;
                }
            }
            // top_hat[mx, my] = sum_b tmp[mx, b] * Cy[my, b]
            let mut top_hat = vec![0.0_f64; nx * ny];
            for mx in 0..nx {
                for my in 0..ny {
                    let mut s = 0.0;
                    for b in 0..ny {
                        s += tmp[mx * ny + b] * cy[my * ny + b];
                    }
                    top_hat[mx * ny + my] = s;
                }
            }
            // mid[a, my, iz] = sum_mx Cx[mx, a] * top_hat[mx, my] * G_prof[mx, my, iz]
            let mut mid = vec![0.0_f64; n3];
            for a in 0..nx {
                for my in 0..ny {
                    for iz in 0..nz {
                        let mut s = 0.0;
                        for mx in 0..nx {
                            s += cx[mx * nx + a] * top_hat[mx * ny + my] * g_prof[(mx * ny + my) * nz + iz];
                        }
                        mid[(a * ny + my) * nz + iz] = s;
                    }
                }
            }
            let mut phi3d = vec![0.0_f64; n3];
            for a in 0..nx {
                for b in 0..ny {
                    for iz in 0..nz {
                        let mut s = 0.0;
                        for my in 0..ny {
                            s += mid[(a * ny + my) * nz + iz] * cy[my * ny + b];
                        }
                        phi3d[(a * ny + b) * nz + iz] = s;
                    }
                }
            }
            phi3d
        };

        let fs_dx = |arr: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0_f64; nf];
            for iy in 0..ny {
                out[ny + iy] = (arr[ny + iy] - arr[iy]) / dx_u;
                for ix in 2..nx {
                    out[ix * ny + iy] = (3.0 * arr[ix * ny + iy]
                        - 4.0 * arr[(ix - 1) * ny + iy]
                        + arr[(ix - 2) * ny + iy])
                        / (2.0 * dx_u);
                }
            }
            out
        };

        let dt = 0.035_f64;
        let n_steps = 80usize;
        let n_wake_rows = 48usize;
        let wp_b = rt.buffer_from_slice(&wp).map_err(|e| e.to_string())?;
        let te_b = rt.buffer_from_slice(&te_idx).map_err(|e| e.to_string())?;
        let x_b = rt.buffer_from_slice(&x).map_err(|e| e.to_string())?;
        let y_b = rt.buffer_from_slice(&y).map_err(|e| e.to_string())?;
        let sig_b = rt.buffer_from_slice(&sig).map_err(|e| e.to_string())?;
        let pts_foil: Vec<Vec3_F64> = wp.iter().map(|p| p.xc).collect();
        let pts_foil_b = rt.buffer_from_slice(&pts_foil).map_err(|e| e.to_string())?;
        let dims_t = Tuple2 {
            _1: nx as i32,
            _2: Tuple2_2 { _1: ny as i32, _2: nz as i32 },
        };

        let mut wk_b = rt
            .alloc_zeroed::<HwVlmRing_lay_F64>(n_wake_rows * ns)
            .map_err(|e| e.to_string())?;
        let mut eta = vec![0.0_f64; nf];
        let mut phi_s = vec![0.0_f64; nf];
        let mut phi_r = vec![0.0_f64; n3];
        let mut phi_v_prev = vec![0.0_f64; nf];
        let mut gamma_prev = vec![0.0_f64; nb];
        let mut head_row = 0i32;
        let mut prev_row = 0i32;
        let mut f_final = z3;
        let d0 = z_nodes[nz - 1] - z_nodes[nz - 2];
        let d1 = z_nodes[nz - 1] - z_nodes[nz - 3];

        for step in 0..n_steps {
            let ramp = (((step + 1) as f64) / 10.0).min(1.0);
            let eval_stage = |eta_in: &[f64],
                              phis_in: &[f64],
                              phi_r_in: &[f64],
                              phi_v_in: &[f64],
                              wk_ref: &lam_rt::Buffer<HwVlmRing_lay_F64>|
             -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<Vec3_F64>), String> {
                let phi_top_prev: Vec<f64> = phis_in.iter().zip(phi_v_in).map(|(a, b)| a - b).collect();
                let pr_b = rt.buffer_from_slice(phi_r_in).map_err(|e| e.to_string())?;
                let pt_b = rt.buffer_from_slice(&phi_top_prev).map_err(|e| e.to_string())?;
                let eta_b = rt.buffer_from_slice(eta_in).map_err(|e| e.to_string())?;
                let ur = k
                    .hw_vlm_interp_grid_vel_f64(&pts_foil_b, &pr_b, &pt_b, 1, &eta_b, &x_b, &y_b, &sig_b, h_depth, dims_t)
                    .map_err(|e| e.to_string())?
                    .to_vec();
                let u_tot: Vec<Vec3_F64> = ur
                    .iter()
                    .map(|u| v3(u_inf * ramp + u.x, u.y, u.z))
                    .collect();
                let u_tot_b = rt.buffer_from_slice(&u_tot).map_err(|e| e.to_string())?;
                let g_b = k
                    .hw_vlm_solve_gamma_f64(&wp_b, wk_ref, &u_tot_b, z3, z3, z3, 0, 0.0)
                    .map_err(|e| e.to_string())?;
                let fs_v = k
                    .hw_vlm_eval_fs_f64(&wp_b, &g_b, wk_ref, &x_b, &y_b, &eta_b, ny as i32)
                    .map_err(|e| e.to_string())?
                    .to_vec();
                let phi_v_fs: Vec<f64> = fs_v.iter().map(|f| f.phi).collect();
                let top_bc: Vec<f64> = phis_in.iter().zip(&phi_v_fs).map(|(a, b)| a - b).collect();
                let phi_r_cur = solve_laplace_3d(&top_bc);
                let dex = fs_dx(eta_in);
                let dpx = fs_dx(phis_in);
                let mut d_eta = vec![0.0_f64; nf];
                let mut d_phi = vec![0.0_f64; nf];
                for ij in 0..nf {
                    let b3 = ij * nz;
                    let w_r = ((d0 + d1) / (d0 * d1)) * phi_r_cur[b3 + nz - 1]
                        - (d1 / (d0 * (d1 - d0))) * phi_r_cur[b3 + nz - 2]
                        + (d0 / (d1 * (d1 - d0))) * phi_r_cur[b3 + nz - 3];
                    let w_tot = w_r + fs_v[ij].vel.z;
                    d_eta[ij] = -u_inf * dex[ij] + w_tot - 4.0 * sp_mask[ij] * eta_in[ij];
                    d_phi[ij] = -u_inf * dpx[ij] - GRAV * eta_in[ij] - 4.0 * sp_mask[ij] * phis_in[ij];
                }
                Ok((d_eta, d_phi, g_b.to_vec(), phi_r_cur, phi_v_fs, u_tot))
            };

            let (de1, dp1, _g1, pr1, pv1, _ut1) = eval_stage(&eta, &phi_s, &phi_r, &phi_v_prev, &wk_b)?;
            let eta_p: Vec<f64> = eta.iter().zip(&de1).map(|(a, d)| a + dt * d).collect();
            let phis_p: Vec<f64> = phi_s.iter().zip(&dp1).map(|(a, d)| a + dt * d).collect();
            let (de2, dp2, g2, pr2, pv2, ut2) = eval_stage(&eta_p, &phis_p, &pr1, &pv1, &wk_b)?;
            phi_r = pr2;
            phi_v_prev = pv2;
            for ij in 0..nf {
                eta[ij] += 0.5 * dt * (de1[ij] + de2[ij]);
                phi_s[ij] += 0.5 * dt * (dp1[ij] + dp2[ij]);
            }
            let gdot: Vec<f64> = if step == 0 {
                vec![0.0; nb]
            } else {
                g2.iter().zip(&gamma_prev).map(|(a, b)| (a - b) / dt).collect()
            };
            let g2_b = rt.buffer_from_slice(&g2).map_err(|e| e.to_string())?;
            let gdot_b = rt.buffer_from_slice(&gdot).map_err(|e| e.to_string())?;
            let ut2_b = rt.buffer_from_slice(&ut2).map_err(|e| e.to_string())?;
            let fout = k
                .hw_vlm_forces_f64(&wp_b, &g2_b, &gdot_b, &wk_b, &ut2_b, z3, z3, z3, RHO_W, 0, 0.0)
                .map_err(|e| e.to_string())?;
            f_final = fout.force;
            wk_b = k
                .hw_vlm_wake_step_f64(
                    &wk_b,
                    &wp_b,
                    &g2_b,
                    &te_b,
                    head_row,
                    prev_row,
                    if step > 0 { 1 } else { 0 },
                    v3(u_inf, 0.0, 0.0),
                    dt,
                    1.0e-3,
                    ns as i32,
                )
                .map_err(|e| e.to_string())?;
            prev_row = head_row;
            head_row = (head_row + 1) % (n_wake_rows as i32);
            gamma_prev = g2;
        }
        let iy_mid = ny / 2;
        let mut emin = f64::INFINITY;
        let mut emax = f64::NEG_INFINITY;
        for ix in 0..nx {
            if x[ix] >= 0.4 && x[ix] <= 3.0 {
                let v = eta[ix * ny + iy_mid];
                emin = emin.min(v);
                emax = emax.max(v);
            }
        }
        let cd_tot = f_final.x / (q_dyn * s_ref);
        let cl_f = f_final.z / (q_dyn * s_ref);
        let finite = eta.iter().all(|v| v.is_finite()) && phi_s.iter().all(|v| v.is_finite());
        (0.5 * (emax - emin), cl_f, cd_tot - cdi_unb, finite)
    };
    let ok76 = fs_finite && eta_wake_amp > 0.002 && cd_wave > 0.0 && cl_fs > 0.25;
    checks.push(if ok76 {
        CheckLine::pass(format!(
            "7.6 Submerged foil potential-split FS: eta_amp={:.2} mm (>2mm), CL={cl_fs:.3}, CD_wave={cd_wave:+.5} (>0)",
            eta_wake_amp * 1000.0
        ))
    } else {
        CheckLine::fail(format!(
            "7.6 Submerged foil potential-split FS: eta_amp={:.2} mm, CL={cl_fs:.3}, CD_wave={cd_wave:+.5}",
            eta_wake_amp * 1000.0
        ))
    });

    // --- Test 7.7: Coupled 6-DOF Heaving Hull + Foil at High Added-Mass Ratio (A33/M > 4.5) ---
    let (am_ratio, z_max, z_end, pen_err, hull_rhs_norm, t77_finite) = {
        let u_inf = 3.0_f64;
        let (chord, span, nc, ns) = (0.22, 1.40, 4, 12);
        let (wp_base, te_idx, _) = make_foil_mesh(
            chord,
            span,
            nc,
            ns,
            -0.45,
            3.0_f64.to_radians(),
            0.0,
            false,
            false,
            false,
            1.0e-4,
            0.0,
        );
        let nb = wp_base.len();
        let panels: Vec<HwVlmPanel_lay_F64> = wp_base.iter().map(wpanel_to_body_panel).collect();
        let panels_b = rt.buffer_from_slice(&panels).map_err(|e| e.to_string())?;
        let wp_base_b = rt.buffer_from_slice(&wp_base).map_err(|e| e.to_string())?;
        let te_b = rt.buffer_from_slice(&te_idx).map_err(|e| e.to_string())?;
        let u_ext_b = rt
            .buffer_from_slice(&vec![v3(u_inf, 0.0, 0.0); nb])
            .map_err(|e| e.to_string())?;

        let a_foil = k
            .hw_vlm_modal_added_mass_f64(&wp_base_b, z3, RHO_W, 0, 0.0)
            .map_err(|e| e.to_string())?
            .to_vec();
        let a33_foil = a_foil[2 * 6 + 2];
        let a33_hull = 12.0_f64;
        let mass = 10.0_f64;
        let ratio = (a33_hull + a33_foil) / mass;
        let k_heave = RHO_W * GRAV * 0.25;
        let m_eff = mass + a33_hull + a33_foil;

        let (g_eq, _, f_eq) = solve_steady_vlm(&rt, &k, &wp_base, &te_idx, u_inf, 30.0)?;
        let g_eq_b = rt.buffer_from_slice(&g_eq).map_err(|e| e.to_string())?;
        let f_trim = f_eq.z;

        let dt = 0.012_f64;
        let n_steps = 60usize;
        let n_wake_rows = 40usize;
        let mut wk_b = rt
            .alloc_zeroed::<HwVlmRing_lay_F64>(n_wake_rows * ns)
            .map_err(|e| e.to_string())?;
        for s_init in 0..12i32 {
            wk_b = k
                .hw_vlm_wake_step_f64(
                    &wk_b,
                    &wp_base_b,
                    &g_eq_b,
                    &te_b,
                    s_init % (n_wake_rows as i32),
                    (s_init - 1).rem_euclid(n_wake_rows as i32),
                    if s_init > 0 { 1 } else { 0 },
                    v3(u_inf, 0.0, 0.0),
                    dt,
                    1.0e-4,
                    ns as i32,
                )
                .map_err(|e| e.to_string())?;
        }
        let mut head_row = 12 % (n_wake_rows as i32);
        let mut prev_row = 11 % (n_wake_rows as i32);
        let zero_nb = rt.alloc_zeroed::<f64>(nb).map_err(|e| e.to_string())?;

        let mut z = 0.04_f64;
        let mut w = 0.0_f64;
        let mut z_max_v = z.abs();
        let mut finite = true;
        let mut last_wp_b = wp_base_b;
        let mut last_g_b = g_eq_b;

        for _ in 0..n_steps {
            let accel_eval = |z_c: f64, w_c: f64, wk_ref: &lam_rt::Buffer<HwVlmRing_lay_F64>| -> Result<(f64, lam_rt::Buffer<f64>, lam_rt::Buffer<HwVlmWorldPanel_lay_F64>), String> {
                let wp_c = k
                    .hw_vlm_transform_f64(&panels_b, v3(0.0, 0.0, z_c), z3, quat_id())
                    .map_err(|e| e.to_string())?;
                let g_c = k
                    .hw_vlm_solve_gamma_f64(&wp_c, wk_ref, &u_ext_b, v3(0.0, 0.0, z_c), v3(0.0, 0.0, w_c), z3, 0, 0.0)
                    .map_err(|e| e.to_string())?;
                let fout = k
                    .hw_vlm_forces_f64(&wp_c, &g_c, &zero_nb, wk_ref, &u_ext_b, v3(0.0, 0.0, z_c), v3(0.0, 0.0, w_c), z3, RHO_W, 0, 0.0)
                    .map_err(|e| e.to_string())?;
                let f_net = (fout.circForce.z - f_trim) - k_heave * z_c;
                Ok((f_net / m_eff, g_c, wp_c))
            };
            let (a1, _, _) = accel_eval(z, w, &wk_b)?;
            let z_mid = z + 0.5 * dt * w;
            let w_mid = w + 0.5 * dt * a1;
            let (a2, g2_b, wp2_b) = accel_eval(z_mid, w_mid, &wk_b)?;
            z += dt * w_mid;
            w += dt * a2;
            if !z.is_finite() || !w.is_finite() {
                finite = false;
            }
            z_max_v = max_or_nan(z_max_v, z.abs());
            wk_b = k
                .hw_vlm_wake_step_f64(
                    &wk_b,
                    &wp2_b,
                    &g2_b,
                    &te_b,
                    head_row,
                    prev_row,
                    1,
                    v3(u_inf, 0.0, 0.0),
                    dt,
                    1.0e-4,
                    ns as i32,
                )
                .map_err(|e| e.to_string())?;
            prev_row = head_row;
            head_row = (head_row + 1) % (n_wake_rows as i32);
            last_wp_b = wp2_b;
            last_g_b = g2_b;
        }

        // Mutual hull cut-cell Neumann coupling & sign verification
        let mut cut_strip = vec![HwCutCellData_lay_F64::default(); 64];
        for (idx, c) in cut_strip.iter_mut().enumerate() {
            c.act = 1.0;
            if idx < 8 {
                c.hullS = v3(0.0, 0.0, -0.02);
                c.hullXB = v3(-0.4 + 0.1 * (idx as f64), 0.0, -0.08);
            }
        }
        let cs_b = rt.buffer_from_slice(&cut_strip).map_err(|e| e.to_string())?;
        let cc_rhs = k
            .hw_vlm_cutcell_rhs_f64(&cs_b, &last_wp_b, &last_g_b, &wk_b)
            .map_err(|e| e.to_string())?
            .to_vec();
        let rhs_norm = cc_rhs.iter().map(|v| v * v).sum::<f64>().sqrt();

        let (nz_c, dz_c, area_c, v_body_z) = (12usize, 0.04_f64, 0.01_f64, 0.15_f64);
        let x_wall = v3(0.0, 0.0, -0.15);
        let mut cut_col = vec![HwCutCellData_lay_F64::default(); nz_c];
        for c in &mut cut_col {
            c.act = 1.0;
        }
        cut_col[0].hullS = v3(0.0, 0.0, area_c);
        cut_col[0].hullXB = x_wall;
        let cc_col_b = rt.buffer_from_slice(&cut_col).map_err(|e| e.to_string())?;
        let rhs_vlm = k
            .hw_vlm_cutcell_rhs_f64(&cc_col_b, &last_wp_b, &last_g_b, &wk_b)
            .map_err(|e| e.to_string())?
            .to_vec();
        let pt_b = rt.buffer_from_slice(&[x_wall]).map_err(|e| e.to_string())?;
        let uv_wall = k
            .hw_vlm_eval_points_f64(&last_wp_b, &last_g_b, &wk_b, &pt_b)
            .map_err(|e| e.to_string())?
            .to_vec()[0]
            .vel
            .z;

        let c_face = area_c / dz_c;
        let mut a_col = vec![vec![0.0_f64; nz_c]; nz_c];
        for row in 0..(nz_c - 1) {
            if row > 0 {
                a_col[row][row - 1] = -c_face;
                a_col[row][row] += c_face;
            }
            a_col[row][row + 1] = -c_face;
            a_col[row][row] += c_face;
        }
        a_col[nz_c - 1][nz_c - 1] = 1.0;
        let mut b_col = vec![0.0_f64; nz_c];
        b_col[0] = -(v_body_z * area_c) + rhs_vlm[0];
        let phi_col = solve_linear_system(a_col, b_col)?;
        let ur_z = (phi_col[1] - phi_col[0]) / dz_c;
        let pen = ((ur_z + uv_wall) - v_body_z).abs();
        (ratio, z_max_v, z.abs(), pen, rhs_norm, finite && uv_wall.abs() > 1.0e-3)
    };
    let ok77 = t77_finite
        && am_ratio > 4.5
        && z_max < 0.045
        && z_end < 0.025
        && hull_rhs_norm > 1.0e-5
        && pen_err < 1.0e-12;
    checks.push(if ok77 {
        CheckLine::pass(format!(
            "7.7 Coupled 6-DOF high added-mass (A33/M={am_ratio:.2}): max|z|={:.1}mm, end|z|={:.1}mm, pen_err={pen_err:.1e}",
            z_max * 1000.0,
            z_end * 1000.0
        ))
    } else {
        CheckLine::fail(format!(
            "7.7 Coupled 6-DOF high added-mass: A33/M={am_ratio:.2}, max|z|={:.1}mm, end|z|={:.1}mm, pen_err={pen_err:.1e}",
            z_max * 1000.0,
            z_end * 1000.0
        ))
    });

    let result = json!({
        "suite": "hullwave_vlm",
        "backend": backend_name,
        "t71_thin_aerofoil_max_err": t71_max_err,
        "t72_elliptic_wing": { "cl_alpha_err": err_cl72, "cdi_err": err_cdi72, "oswald_e": e_oswald },
        "t73_added_mass": { "a33_err": err33, "a55_err": err55, "sym_err": sym_err },
        "t74_wagner_max_err": t74_max_err,
        "t75_theodorsen": { "amp_err": amp_err75, "phase_err_deg": phase_err75 },
        "t76_submerged_fs": { "eta_wake_amp_m": eta_wake_amp, "cl_fs": cl_fs, "cd_wave": cd_wave },
        "t77_coupled_6dof": { "am_ratio": am_ratio, "z_max_m": z_max, "z_end_m": z_end, "pen_err": pen_err, "hull_rhs_norm": hull_rhs_norm },
    });
    Ok((backend_name, checks, result))
}
