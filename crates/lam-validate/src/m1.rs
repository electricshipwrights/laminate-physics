//! Full M1 analytic panel (`lam_froude/froude.lay`) + mesh SE(3) hydrostatics (`lam_hydro/hydrostatics.lay`)
//! validation suite (`m1`, replacing `scripts/run_validation.py`).
//!
//! Validates:
//! - A2: Exact Katz-Plotkin / Hess-Smith square-panel potential `B(h), C(h)` (`f7_quad_1img`)
//! - A3: Method-of-Images physical BCs (`f2_katz_plotkin_4img`: rigid-lid +1, free-surface -1, `ySym`)
//! - A4: Extreme G2 panel geometries (`near_waterline`, `thin_foil_AR50`, `transom_corner`)
//! - H1/H2: Wigley smooth mesh hydrostatics + `@grad A_wp` & Scribanti (1904) box-barge GZ(5..25 deg)
//! - H3: Southampton NPL Report 71 10-model hydrostatics (`Cb`, slenderness `L / Vol^(1/3)`)

use lam_gen_froude::{
    BodyImageFlags, Complex, FroudeKernels, PanelGeom, PanelSurf, Quad, Vec3, WeightedPanelGeom,
};
use lam_hydro::{HydrostaticsSolver, RigidPose};
use lam_rt::{Backend, LamBool, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan};

fn v3(p: [f64; 3]) -> Vec3 {
    Vec3 {
        x: p[0] as f32,
        y: p[1] as f32,
        z: p[2] as f32,
    }
}

fn rel_err(a: f64, b: f64, floor: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    (a - b).abs() / b.abs().max(floor)
}

fn exact_square_bc(a_half: f64, h: f64) -> (f64, f64) {
    let pi4 = 4.0 * std::f64::consts::PI;
    if h == 0.0 {
        let b_ex = -(1.0 / pi4) * (8.0 * a_half * 1.0_f64.asinh());
        return (b_ex, -0.5);
    }
    let a2 = a_half * a_half;
    let s = (a2 / (h * (2.0 * a2 + h * h).sqrt())).atan();
    let i_src = 8.0 * a_half * (a_half / (a2 + h * h).sqrt()).asinh() - 4.0 * h * s;
    (-i_src / pi4, (4.0 * s) / pi4)
}

fn make_panel_geom(
    q: [[f64; 3]; 4],
    cent: [f64; 3],
    norm: [f64; 3],
    area: f64,
    diag: f64,
) -> PanelGeom {
    PanelGeom {
        quad: Quad {
            p0: v3(q[0]),
            p1: v3(q[1]),
            p2: v3(q[2]),
            p3: v3(q[3]),
        },
        surf: PanelSurf {
            cent: v3(cent),
            norm: v3(norm),
            areaDiag: Complex {
                re: area as f32,
                im: diag as f32,
            },
        },
    }
}

fn loft_symmetric_half_grid(grid: &[Vec<[f64; 3]>]) -> Vec<[f64; 9]> {
    let nu = grid.len();
    let nv = grid[0].len();
    let mir = |p: [f64; 3]| [p[0], -p[1], p[2]];
    let push_tri = |out: &mut Vec<[f64; 9]>, a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        out.push([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]);
    };
    let mut tris = Vec::with_capacity(nu * nv * 4);
    for i in 0..(nu - 1) {
        for j in 0..(nv - 1) {
            let p00 = grid[i][j];
            let p10 = grid[i + 1][j];
            let p11 = grid[i + 1][j + 1];
            let p01 = grid[i][j + 1];
            let (m00, m10, m11, m01) = (mir(p00), mir(p10), mir(p11), mir(p01));
            push_tri(&mut tris, p00, p01, p11);
            push_tri(&mut tris, p00, p11, p10);
            push_tri(&mut tris, m00, m11, m01);
            push_tri(&mut tris, m00, m10, m11);
        }
        // Bottom keel flat (j = 0)
        let (b0, b1) = (grid[i][0], grid[i + 1][0]);
        let (bm0, bm1) = (mir(b0), mir(b1));
        if b0[1] > 0.0 || b1[1] > 0.0 {
            push_tri(&mut tris, b0, b1, bm1);
            push_tri(&mut tris, b0, bm1, bm0);
        }
        // Deck cap (j = nv - 1)
        let (d0, d1) = (grid[i][nv - 1], grid[i + 1][nv - 1]);
        let (dm0, dm1) = (mir(d0), mir(d1));
        push_tri(&mut tris, d0, dm0, dm1);
        push_tri(&mut tris, d0, dm1, d1);
    }
    // Aft cap (i = 0) & bow cap (i = nu - 1)
    for j in 0..(nv - 1) {
        let (a0, a1) = (grid[0][j], grid[0][j + 1]);
        let (am0, am1) = (mir(a0), mir(a1));
        push_tri(&mut tris, a0, am0, am1);
        push_tri(&mut tris, a0, am1, a1);
        let (f0, f1) = (grid[nu - 1][j], grid[nu - 1][j + 1]);
        let (fm0, fm1) = (mir(f0), mir(f1));
        push_tri(&mut tris, f0, f1, fm1);
        push_tri(&mut tris, f0, fm1, fm0);
    }
    // Ensure positive outward orientation
    let mut vol6 = 0.0_f64;
    for t in &tris {
        let (ax, ay, az) = (t[0], t[1], t[2]);
        let (bx, by, bz) = (t[3], t[4], t[5]);
        let (cx, cy, cz) = (t[6], t[7], t[8]);
        vol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
    }
    if vol6 < 0.0 {
        for t in &mut tris {
            let tmp = [t[3], t[4], t[5]];
            t[3] = t[6];
            t[4] = t[7];
            t[5] = t[8];
            t[6] = tmp[0];
            t[7] = tmp[1];
            t[8] = tmp[2];
        }
    }
    tris
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let froude = FroudeKernels::new(&rt).map_err(|e| e.to_string())?;
    let hydro = HydrostaticsSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let froude_gpu = if opts.bench_gpu {
        let rt_gpu = Runtime::new(Backend::Metal).map_err(|e| e.to_string())?;
        Some((rt_gpu.device_name().to_string(), FroudeKernels::new(&rt_gpu).map_err(|e| e.to_string())?))
    } else {
        None
    };

    let mut checks = Vec::new();

    // --- A2: Hess-Smith / Katz-Plotkin exact square-panel potential B(h), C(h) ---
    let a = 0.5_f64;
    let sq_geom = make_panel_geom(
        [[-a, -a, 0.0], [a, -a, 0.0], [a, a, 0.0], [-a, a, 0.0]],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        4.0 * a * a,
        2.0 * a * 2.0_f64.sqrt(),
    );
    let mut max_near = 0.0_f64;
    let mut max_far = 0.0_f64;
    let mut max_par_a2 = 0.0_f64;
    for h in [0.05_f64, 0.25, 1.0, 15.0] {
        let (b_ex, c_ex) = exact_square_bc(a, h);
        let r = froude
            .f7_quad_1img(v3([0.0, 0.0, h]), sq_geom, LamBool::TRUE)
            .map_err(|e| e.to_string())?;
        let eb = rel_err(r.re as f64, b_ex, 1.0e-12);
        let ec = rel_err(r.im as f64, c_ex, 1.0e-12);
        if h <= 1.0 {
            max_near = max_or_nan(max_near, max_or_nan(eb, ec));
        } else {
            max_far = max_or_nan(max_far, max_or_nan(eb, ec));
        }
        if let Some((_, ref fg)) = froude_gpu {
            let rm = fg
                .f7_quad_1img(v3([0.0, 0.0, h]), sq_geom, LamBool::TRUE)
                .map_err(|e| e.to_string())?;
            let pb = rel_err(rm.re as f64, r.re as f64, 1.0e-10);
            let pc = rel_err(rm.im as f64, r.im as f64, 1.0e-10);
            max_par_a2 = max_or_nan(max_par_a2, max_or_nan(pb, pc));
        }
    }
    // Note: `//lam_froude:froude_rust` exposes native F32 bindings (`f7_quad_1img`, `f2_katz_plotkin_4img`),
    // so A2/A3 CPU gates use the F32 precision floor (`2e-6` near, `2e-3` far, `5e-6` images, `2e-4` FD).
    let a2_ok = max_near.is_finite()
        && max_far.is_finite()
        && max_near < 2.0e-6
        && max_far < 2.0e-3
        && (!opts.bench_gpu || (max_par_a2.is_finite() && max_par_a2 < 2.0e-6));
    let a2_msg = format!(
        "A2 Hess-Smith square-panel exact B,C (f7_quad_1img): near_rel={max_near:.2e}, far_rel={max_far:.2e}{}",
        if opts.bench_gpu {
            format!(", metal_parity={max_par_a2:.2e}")
        } else {
            String::new()
        }
    );
    checks.push(if a2_ok { CheckLine::pass(a2_msg) } else { CheckLine::fail(a2_msg) });

    // --- A3: Method-of-Images physical BCs (rigid-lid +1, free-surface -1, ySym) ---
    let a_sub = 0.2_f64;
    let sub_geom = make_panel_geom(
        [
            [-a_sub, -a_sub, -0.8],
            [a_sub, -a_sub, -0.8],
            [a_sub, a_sub, -0.8],
            [-a_sub, a_sub, -0.8],
        ],
        [0.0, 0.0, -0.8],
        [0.0, 0.0, 1.0],
        4.0 * a_sub * a_sub,
        2.0 * a_sub * 2.0_f64.sqrt(),
    );
    let y_geom = make_panel_geom(
        [
            [-a_sub, 0.5 - a_sub, -0.8],
            [a_sub, 0.5 - a_sub, -0.8],
            [a_sub, 0.5 + a_sub, -0.8],
            [-a_sub, 0.5 + a_sub, -0.8],
        ],
        [0.0, 0.5, -0.8],
        [0.0, 0.0, 1.0],
        4.0 * a_sub * a_sub,
        2.0 * a_sub * 2.0_f64.sqrt(),
    );
    let (b1, c1) = exact_square_bc(a_sub, 0.4);
    let (b2, c2) = exact_square_bc(a_sub, 1.2);
    let flags_z = BodyImageFlags {
        actPrimary: LamBool::TRUE,
        ySym: LamBool::FALSE,
        hasZ: LamBool::TRUE,
        twoSurfZ: 0.0,
    };
    let r_gnd = froude
        .f2_katz_plotkin_4img(
            v3([0.0, 0.0, -0.4]),
            WeightedPanelGeom { geom: sub_geom, imgW: 1.0 },
            flags_z,
        )
        .map_err(|e| e.to_string())?;
    let r_fs = froude
        .f2_katz_plotkin_4img(
            v3([0.0, 0.0, -0.4]),
            WeightedPanelGeom { geom: sub_geom, imgW: -1.0 },
            flags_z,
        )
        .map_err(|e| e.to_string())?;
    let err_gnd = max_or_nan(
        rel_err(r_gnd.re as f64, b1 + b2, 1.0e-10),
        rel_err(r_gnd.im as f64, c1 + c2, 1.0e-10),
    );
    let err_fs = max_or_nan(
        rel_err(r_fs.re as f64, b1 - b2, 1.0e-10),
        rel_err(r_fs.im as f64, c1 - c2, 1.0e-10),
    );
    let r_fs_z0 = froude
        .f2_katz_plotkin_4img(
            v3([0.6, 0.3, 0.0]),
            WeightedPanelGeom { geom: sub_geom, imgW: -1.0 },
            flags_z,
        )
        .map_err(|e| e.to_string())?;
    let err_fs_bc = max_or_nan((r_fs_z0.re as f64).abs(), (r_fs_z0.im as f64).abs());
    let dz_bc = 2.0e-3_f64;
    let r_gp = froude
        .f2_katz_plotkin_4img(
            v3([0.6, 0.3, dz_bc]),
            WeightedPanelGeom { geom: sub_geom, imgW: 1.0 },
            flags_z,
        )
        .map_err(|e| e.to_string())?;
    let r_gm = froude
        .f2_katz_plotkin_4img(
            v3([0.6, 0.3, -dz_bc]),
            WeightedPanelGeom { geom: sub_geom, imgW: 1.0 },
            flags_z,
        )
        .map_err(|e| e.to_string())?;
    let err_gnd_neumann = max_or_nan(
        ((r_gp.re as f64) - (r_gm.re as f64)).abs(),
        ((r_gp.im as f64) - (r_gm.im as f64)).abs(),
    ) / (2.0 * dz_bc);
    let r_ys1 = froude
        .f2_katz_plotkin_4img(
            v3([0.6, 0.0, -0.4]),
            WeightedPanelGeom { geom: y_geom, imgW: 0.0 },
            BodyImageFlags {
                actPrimary: LamBool::TRUE,
                ySym: LamBool::TRUE,
                hasZ: LamBool::FALSE,
                twoSurfZ: 0.0,
            },
        )
        .map_err(|e| e.to_string())?;
    let r_ys0 = froude
        .f2_katz_plotkin_4img(
            v3([0.6, 0.0, -0.4]),
            WeightedPanelGeom { geom: y_geom, imgW: 0.0 },
            BodyImageFlags {
                actPrimary: LamBool::TRUE,
                ySym: LamBool::FALSE,
                hasZ: LamBool::FALSE,
                twoSurfZ: 0.0,
            },
        )
        .map_err(|e| e.to_string())?;
    let err_ysym = max_or_nan(
        rel_err(r_ys1.re as f64, 2.0 * (r_ys0.re as f64), 1.0e-10),
        rel_err(r_ys1.im as f64, 2.0 * (r_ys0.im as f64), 1.0e-10),
    );
    let mut max_par_a3 = 0.0_f64;
    if let Some((_, ref fg)) = froude_gpu {
        let a3_probes = [
            (v3([0.0, 0.0, -0.4]), WeightedPanelGeom { geom: sub_geom, imgW: 1.0 }, flags_z, r_gnd),
            (v3([0.0, 0.0, -0.4]), WeightedPanelGeom { geom: sub_geom, imgW: -1.0 }, flags_z, r_fs),
            (v3([0.6, 0.3, 0.0]), WeightedPanelGeom { geom: sub_geom, imgW: -1.0 }, flags_z, r_fs_z0),
            (v3([0.6, 0.3, dz_bc]), WeightedPanelGeom { geom: sub_geom, imgW: 1.0 }, flags_z, r_gp),
            (v3([0.6, 0.3, -dz_bc]), WeightedPanelGeom { geom: sub_geom, imgW: 1.0 }, flags_z, r_gm),
            (
                v3([0.6, 0.0, -0.4]),
                WeightedPanelGeom { geom: y_geom, imgW: 0.0 },
                BodyImageFlags {
                    actPrimary: LamBool::TRUE,
                    ySym: LamBool::TRUE,
                    hasZ: LamBool::FALSE,
                    twoSurfZ: 0.0,
                },
                r_ys1,
            ),
        ];
        for (pt, wpg, fl, r_cpu) in a3_probes {
            let rm = fg
                .f2_katz_plotkin_4img(pt, wpg, fl)
                .map_err(|e| e.to_string())?;
            let pb = rel_err(rm.re as f64, r_cpu.re as f64, 1.0e-6);
            let pc = rel_err(rm.im as f64, r_cpu.im as f64, 1.0e-6);
            max_par_a3 = max_or_nan(max_par_a3, max_or_nan(pb, pc));
        }
    }
    let a3_ok = err_gnd.is_finite()
        && err_fs.is_finite()
        && err_fs_bc.is_finite()
        && err_gnd_neumann.is_finite()
        && err_ysym.is_finite()
        && err_gnd < 5.0e-6
        && err_fs < 5.0e-6
        && err_fs_bc < 5.0e-6
        && err_gnd_neumann < 2.0e-4
        && err_ysym < 5.0e-6
        && (!opts.bench_gpu || (max_par_a3.is_finite() && max_par_a3 < 5.0e-6));
    let a3_msg = format!(
        "A3 Method-of-Images BCs (f2_katz_plotkin_4img): gnd={err_gnd:.2e}, fs={err_fs:.2e}, fs_z0={err_fs_bc:.2e}, lid_dz={err_gnd_neumann:.2e}, ySym={err_ysym:.2e}{}",
        if opts.bench_gpu {
            format!(", metal_parity={max_par_a3:.2e}")
        } else {
            String::new()
        }
    );
    checks.push(if a3_ok { CheckLine::pass(a3_msg) } else { CheckLine::fail(a3_msg) });

    // --- A4: Extreme G2 geometry cases on f7_quad_1img ---
    let extreme_cases = [
        (
            "near_waterline",
            [0.5, 0.2, -1.0e-4],
            make_panel_geom(
                [
                    [0.0, 0.0, -2.0e-4],
                    [0.4, 0.0, -2.0e-4],
                    [0.4, 0.4, -2.0e-4],
                    [0.0, 0.4, -2.0e-4],
                ],
                [0.2, 0.2, -2.0e-4],
                [0.0, 0.0, 1.0],
                0.16,
                0.4 * 2.0_f64.sqrt(),
            ),
        ),
        (
            "thin_foil_AR50",
            [2.05, 0.5, -0.35],
            make_panel_geom(
                [
                    [2.0, 0.0, -0.4],
                    [2.02, 0.0, -0.4],
                    [2.02, 1.0, -0.4],
                    [2.0, 1.0, -0.4],
                ],
                [2.01, 0.5, -0.4],
                [0.0, 0.0, 1.0],
                0.02,
                0.02_f64.hypot(1.0),
            ),
        ),
        (
            "transom_corner",
            [5.05, 0.42, -0.05],
            make_panel_geom(
                [
                    [5.0, 0.0, -0.2],
                    [5.0, 0.4, -0.2],
                    [5.0, 0.4, 0.0],
                    [5.0, 0.0, 0.0],
                ],
                [5.0, 0.2, -0.1],
                [1.0, 0.0, 0.0],
                0.08,
                0.4_f64.hypot(0.2),
            ),
        ),
    ];
    let mut a4_ok = true;
    let mut a4_max_par = 0.0_f64;
    for (_, pt, geom) in &extreme_cases {
        let rc = froude
            .f7_quad_1img(v3(*pt), *geom, LamBool::TRUE)
            .map_err(|e| e.to_string())?;
        if !rc.re.is_finite() || !rc.im.is_finite() {
            a4_ok = false;
        }
        if let Some((_, ref fg)) = froude_gpu {
            let rm = fg
                .f7_quad_1img(v3(*pt), *geom, LamBool::TRUE)
                .map_err(|e| e.to_string())?;
            let p = max_or_nan(
                rel_err(rm.re as f64, rc.re as f64, 1.0e-8),
                rel_err(rm.im as f64, rc.im as f64, 1.0e-8),
            );
            a4_max_par = max_or_nan(a4_max_par, p);
        }
    }
    if opts.bench_gpu && (!a4_max_par.is_finite() || a4_max_par >= 5.0e-5) {
        a4_ok = false;
    }
    let a4_msg = format!(
        "A4 G2 extreme geometries (near_waterline, thin_foil_AR50, transom_corner): finite={a4_ok}{}",
        if opts.bench_gpu {
            format!(", metal_parity={a4_max_par:.2e}")
        } else {
            String::new()
        }
    );
    checks.push(if a4_ok { CheckLine::pass(a4_msg) } else { CheckLine::fail(a4_msg) });

    // --- H1 & H2: Wigley mesh hydrostatics + Scribanti box barge GZ(5..25 deg) ---
    let (_, hydro_checks, hydro_json) = crate::hydro_m1::run(opts)?;
    checks.extend(hydro_checks);

    // --- H3: Southampton NPL Report 71 10-model hydrostatics ---
    let npl = load_json(&opts.repo_root, "validation/literature/southampton_npl_r71.json")?;
    let l_npl = npl["L_m"].as_f64().ok_or("missing L_m in southampton_npl_r71.json")?;
    let cb_ref = npl["Cb"].as_f64().ok_or("missing Cb in southampton_npl_r71.json")?;
    let x_over_l: Vec<f64> = npl["x_over_L"]
        .as_array()
        .ok_or("missing x_over_L")?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let z_over_t: Vec<f64> = npl["z_over_T"]
        .as_array()
        .ok_or("missing z_over_T")?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let hb_norm: Vec<Vec<f64>> = npl["half_breadth_over_half_beam"]
        .as_array()
        .ok_or("missing half_breadth_over_half_beam")?
        .iter()
        .map(|row| {
            row.as_array()
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default()
        })
        .collect();
    let mut xs_n: Vec<f64> = x_over_l.iter().map(|&xol| -0.5 * l_npl + xol * l_npl).collect();
    let mut hb_rows = hb_norm;
    if xs_n.len() >= 2 && xs_n[xs_n.len() - 1] < xs_n[0] {
        xs_n.reverse();
        hb_rows.reverse();
    }

    let models = npl["models"].as_object().ok_or("missing models in southampton_npl_r71.json")?;
    let mut max_cb_err = 0.0_f64;
    let mut max_slend_err = 0.0_f64;
    for (_m_name, m_spec) in models {
        let lb = m_spec["LB"].as_f64().ok_or("missing LB")?;
        let bt = m_spec["BT"].as_f64().ok_or("missing BT")?;
        let slend_ref = m_spec["slenderness"].as_f64().ok_or("missing slenderness")?;
        let b_m = l_npl / lb;
        let t_m = b_m / bt;
        let zs_m: Vec<f64> = z_over_t.iter().map(|&zt| (zt - 1.0) * t_m).collect();
        let mut grid = Vec::with_capacity(xs_n.len());
        for (i, &x) in xs_n.iter().enumerate() {
            let mut col = Vec::with_capacity(zs_m.len());
            for (j, &z) in zs_m.iter().enumerate() {
                let y = (0.5 * b_m * hb_rows[i][j]).max(0.0);
                col.push([x, y, z]);
            }
            grid.push(col);
        }
        let npl_tris = loft_symmetric_half_grid(&grid);
        let res = hydro.eval_tris_f64(&npl_tris, &RigidPose::identity(), false)?;
        let cb = res.volume / (l_npl * b_m * t_m);
        let slend = l_npl / res.volume.cbrt();
        max_cb_err = max_or_nan(max_cb_err, rel_err(cb, cb_ref, 1.0e-12));
        max_slend_err = max_or_nan(max_slend_err, rel_err(slend, slend_ref, 1.0e-12));
    }
    let h3_ok = max_cb_err.is_finite()
        && max_slend_err.is_finite()
        && max_cb_err < 0.04
        && max_slend_err < 0.015;
    let h3_msg = format!(
        "H3 Southampton NPL 10-model series (hydro_mesh_eval): max_Cb_rel={:.2}%, max_slend_rel={:.2}%",
        100.0 * max_cb_err,
        100.0 * max_slend_err
    );
    checks.push(if h3_ok { CheckLine::pass(h3_msg) } else { CheckLine::fail(h3_msg) });

    let result = json!({
        "suite": "m1",
        "backend": backend_name,
        "analytic_panels": {
            "a2_near_rel": max_near,
            "a2_far_rel": max_far,
            "a2_metal_parity": if opts.bench_gpu { Value::from(max_par_a2) } else { Value::Null },
            "a3_gnd_rel": err_gnd,
            "a3_fs_rel": err_fs,
            "a3_fs_z0": err_fs_bc,
            "a3_lid_neumann": err_gnd_neumann,
            "a3_ysym_rel": err_ysym,
            "a4_metal_parity": if opts.bench_gpu { Value::from(a4_max_par) } else { Value::Null },
        },
        "hydro": hydro_json,
        "npl_10_models": {
            "count": models.len(),
            "max_cb_rel_err": max_cb_err,
            "max_slenderness_rel_err": max_slend_err,
        }
    });
    Ok((backend_name, checks, result))
}
