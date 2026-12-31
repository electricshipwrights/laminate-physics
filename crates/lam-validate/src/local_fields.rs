//! Native Rust Local Surface, Wall-Shear & Flow-Field Validation Suite (`local_fields`,
//! replacing `scripts/validate_local_fields.py`).
//!
//! Validates local physical distributions and pressure-vs-friction drag decompositions (L2–L5
//! on the Oberkampf & Trucano measurement specificity ladder) on compiled `lam_interfoam`
//! stretched SDF `k-omega SST` (+ MYC-PLIC) bindings:
//! 1. `suboff`: DARPA SUBOFF AFF-1 (`Re_L ~ 1.33e7`, single-phase `k-omega SST`) — axial
//!    `Cp(x/L)` taps `hu1..hu5` [L3], Spalding wall-law `Cf(x/L)` taps `hp5..hp17` [L4],
//!    and exact `CT = CT_p + CT_v` drag decomposition [L2].
//! 2. `naca0012`: 2D NACA 0012 (`alpha = 0 deg, 10 deg`, `Re_c = 3e6`, `k-omega SST`) —
//!    45-tap surface `Cp(x/c)` vs NASA TMR Ladson (1987) [L3] + `CD = CD_p + CD_v` [L2].
//! 3. `kcs`: Tokyo 2015 KCS (`Fn = 0.260`, stretched two-phase `k-omega SST + MYC-PLIC`) —
//!    propeller-plane outer-hull wake `u/U_0(y/L, z/L)` vs Case 2.7 `U_prop_EFD.dat` [L5],
//!    bare-hull nominal wake `1 - w_n`, and `CT = CT_p + CT_v` drag decomposition [L2].
//!
//! Set `LAM_LOCAL_FIELDS_ONLY=suboff,naca0012,kcs` (or any comma-separated subset) to run a
//! subset of suites while preserving previously recorded suites in `--json-out`.

use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use lam_artifacts::SdfBrickArtifact;
use lam_cfd::foil_sdf::SdfPoseSpec;
use lam_cfd::interfoam::{
    GRAV, IfSdfCell, IfSdfSCell, InterfoamBodyKind, InterfoamPressureSolver, InterfoamSolver,
    InterfoamTurbulence, InterfoamVofScheme, MgScratch, StretchedGrid3D, bake_suboff_brick,
    build_naca4_stretched_geom_2d, build_stretched_cells, make_foil_chord_axis, make_sdf_cell,
    make_stretched_axis_free, make_wall_bounded_stretched_axis, pack_dims as pack_if_dims,
    pack_if_cfg, suboff_radius_m, zero_solid_vel,
};
use lam_cfd::interfoam_gen as ifg;
use lam_rt::{Backend, Buffer, Runtime};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, round_dp};

const SPALDING_KAPPA: f64 = 0.41;
const SPALDING_E: f64 = 9.8;
const G_STD: f64 = 9.80665;

fn ittc57_cf(re: f64) -> f64 {
    let d = re.max(1.0e4).log10() - 2.0;
    0.075 / (d * d)
}

fn pearson_r(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.len() < 2 {
        return 0.0;
    }
    if a.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut num = 0.0_f64;
    let mut da = 0.0_f64;
    let mut db = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xa = x - ma;
        let yb = y - mb;
        num += xa * yb;
        da += xa * xa;
        db += yb * yb;
    }
    let den = (da * db).sqrt();
    if !den.is_finite() {
        f64::NAN
    } else if den > 1.0e-18 {
        num / den
    } else {
        0.0
    }
}

fn rmse(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let s: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).powi(2))
        .sum();
    (s / (a.len() as f64)).sqrt()
}

/// Invert Spalding's universal wall law (`kappa = 0.41, E = 9.8`) to `(u_tau, y_plus, u_plus)`.
fn spalding_u_tau(u_tan: f64, y_wall: f64, nu_mol: f64) -> (f64, f64, f64) {
    if !u_tan.is_finite() || !y_wall.is_finite() || !nu_mol.is_finite() || nu_mol <= 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let u_pos = u_tan.max(0.0);
    if u_pos <= 1.0e-12 || y_wall <= 1.0e-12 {
        return (0.0, 0.0, 0.0);
    }
    let rey = (u_pos * y_wall) / nu_mol.max(1.0e-12);
    let inv_e = 1.0 / SPALDING_E;
    let mut u_plus = if rey < 120.0 {
        rey.sqrt()
    } else {
        ((SPALDING_E * rey / 15.0).max(2.0).ln() / SPALDING_KAPPA).max(5.0)
    };
    for _ in 0..30 {
        let ku = (SPALDING_KAPPA * u_plus).min(30.0);
        let ek = ku.exp();
        let poly = 1.0 + ku + 0.5 * ku * ku + (1.0 / 6.0) * ku * ku * ku;
        let yp = u_plus + inv_e * (ek - poly);
        let dyp = 1.0 + inv_e * SPALDING_KAPPA * (ek - 1.0 - ku - 0.5 * ku * ku);
        let f = u_plus * yp - rey;
        let df = yp + u_plus * dyp;
        let step = f / df.max(1.0e-12);
        u_plus = (u_plus - step).clamp(1.0e-6, 60.0);
        if step.abs() < 1.0e-10 * u_plus.max(1.0) {
            break;
        }
    }
    let u_tau = u_pos / u_plus.max(1.0e-12);
    let y_plus = (y_wall * u_tau) / nu_mol.max(1.0e-12);
    (u_tau, y_plus, u_plus)
}

fn bracket_axis(arr: &[f64], val: f64) -> (usize, usize, f64) {
    let n = arr.len();
    if n <= 1 || val <= arr[0] {
        return (0, 0, 0.0);
    }
    if val >= arr[n - 1] {
        return (n - 1, n - 1, 0.0);
    }
    let i1 = arr.partition_point(|&v| v < val).clamp(1, n - 1);
    let i0 = i1 - 1;
    let t = ((val - arr[i0]) / (arr[i1] - arr[i0]).max(1.0e-15)).clamp(0.0, 1.0);
    (i0, i1, t)
}

fn trilinear_sample(
    field: &[f64],
    dims: [usize; 3],
    cx: &[f64],
    cy: &[f64],
    cz: &[f64],
    x: f64,
    y: f64,
    z: f64,
) -> f64 {
    let [_nx, ny, nz] = dims;
    let (ix0, ix1, tx) = bracket_axis(cx, x);
    let (iy0, iy1, ty) = bracket_axis(cy, y);
    let (iz0, iz1, tz) = bracket_axis(cz, z);
    let at = |i: usize, j: usize, k: usize| field[(i * ny + j) * nz + k];
    let c00 = at(ix0, iy0, iz0) * (1.0 - tx) + at(ix1, iy0, iz0) * tx;
    let c10 = at(ix0, iy1, iz0) * (1.0 - tx) + at(ix1, iy1, iz0) * tx;
    let c01 = at(ix0, iy0, iz1) * (1.0 - tx) + at(ix1, iy0, iz1) * tx;
    let c11 = at(ix0, iy1, iz1) * (1.0 - tx) + at(ix1, iy1, iz1) * tx;
    let c0 = c00 * (1.0 - ty) + c10 * ty;
    let c1 = c01 * (1.0 - ty) + c11 * ty;
    c0 * (1.0 - tz) + c1 * tz
}

fn trilinear_sample_fluid(
    field: &[f64],
    phi_field: &[f64],
    dims: [usize; 3],
    cx: &[f64],
    cy: &[f64],
    cz: &[f64],
    x: f64,
    y: f64,
    z: f64,
) -> f64 {
    let [nx, ny, nz] = dims;
    let ix = cx.partition_point(|&v| v < x).saturating_sub(1).min(nx.saturating_sub(2));
    let iy = cy.partition_point(|&v| v < y).saturating_sub(1).min(ny.saturating_sub(2));
    let iz = cz.partition_point(|&v| v < z).saturating_sub(1).min(nz.saturating_sub(2));
    let tx = if nx >= 2 {
        ((x - cx[ix]) / (cx[ix + 1] - cx[ix]).max(1.0e-12)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ty = if ny >= 2 {
        ((y - cy[iy]) / (cy[iy + 1] - cy[iy]).max(1.0e-12)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let tz = if nz >= 2 {
        ((z - cz[iz]) / (cz[iz + 1] - cz[iz]).max(1.0e-12)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut val = 0.0_f64;
    let mut w_tot = 0.0_f64;
    for (di, wx) in [(0usize, 1.0 - tx), (1.min(nx - 1 - ix), tx)] {
        for (dj, wy) in [(0usize, 1.0 - ty), (1.min(ny - 1 - iy), ty)] {
            for (dk, wz) in [(0usize, 1.0 - tz), (1.min(nz - 1 - iz), tz)] {
                let idx = ((ix + di) * ny + (iy + dj)) * nz + (iz + dk);
                if phi_field[idx] > 0.0 {
                    let w = wx * wy * wz;
                    val += w * field[idx];
                    w_tot += w;
                }
            }
        }
    }
    if w_tot > 1.0e-12 {
        val / w_tot
    } else {
        trilinear_sample(field, dims, cx, cy, cz, x, y, z)
    }
}

fn check_cells_finite(cells: &[IfSdfSCell], label: &str) -> Result<(), String> {
    for (idx, sc) in cells.iter().enumerate() {
        let c = &sc._1;
        let ok = c._1._1._1.re.is_finite()
            && c._1._1._1.im.is_finite()
            && c._1._1._2.re.is_finite()
            && c._1._1._2.im.is_finite()
            && c._1._2.re.is_finite()
            && c._1._2.im.is_finite()
            && c._2._1.x.is_finite()
            && c._2._1.y.is_finite()
            && c._2._1.z.is_finite()
            && c._2._2._1.x.is_finite()
            && c._2._2._1.y.is_finite()
            && c._2._2._1.z.is_finite()
            && c._2._2._2.x.is_finite()
            && c._2._2._2.y.is_finite()
            && c._2._2._2.z.is_finite()
            && sc._2.x.is_finite()
            && sc._2.y.is_finite()
            && sc._2.z.is_finite();
        if !ok {
            return Err(format!("{label} produced non-finite state at cell {idx}"));
        }
    }
    Ok(())
}

/// Evaluates viscous-only `(fx_v, fz_v)` by zeroing `p_rgh` and `gz` in a host copy of `cells`.
fn eval_viscous_only_forces(
    rt: &Runtime,
    ifoam: &InterfoamSolver,
    cells: &[IfSdfSCell],
    dims_raw: lam_cfd::interfoam::IfDims,
    cfg: lam_cfd::interfoam::IfCfg,
) -> Result<(f64, f64), String> {
    let mut v_cells = cells.to_vec();
    for sc in &mut v_cells {
        sc._1._2._2._1.x = 0.0; // p_rgh = 0
        sc._1._1._1._2.re = 0.0; // gz = 0
    }
    let buf = rt.buffer_from_slice(&v_cells).map_err(|e| e.to_string())?;
    let d = ifoam.read_stretched_forces(&buf, dims_raw, cfg)?;
    Ok((d.fx_n, d.fz_n))
}

fn euler_to_quat(roll: f64, pitch: f64, yaw: f64) -> [f64; 4] {
    let (sr, cr) = (0.5 * roll).sin_cos();
    let (sp, cp) = (0.5 * pitch).sin_cos();
    let (sy, cy) = (0.5 * yaw).sin_cos();
    [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]
}

fn parse_kcs_u_prop_efd(path: &Path) -> Result<Vec<[f64; 5]>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut n_nodes: usize = 0;
    let mut in_data = false;
    let mut pts = Vec::new();
    for line in text.lines() {
        if let Some(pos) = line.find("Nodes=") {
            let rest = &line[pos + 6..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<usize>() {
                n_nodes = n;
            }
            continue;
        }
        if line.trim_start().starts_with("DT=") {
            in_data = true;
            continue;
        }
        if in_data && (n_nodes == 0 || pts.len() < n_nodes) {
            let vals: Vec<&str> = line.split_whitespace().collect();
            if vals.len() == 5 {
                let mut row = [0.0_f64; 5];
                let mut ok = true;
                for (k, s) in vals.iter().enumerate() {
                    if let Ok(v) = s.parse::<f64>()
                        && v.is_finite()
                    {
                        row[k] = v;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    pts.push(row);
                }
            }
        }
    }
    if pts.is_empty() {
        return Err(format!("parsed 0 wake points from {}", path.display()));
    }
    if n_nodes > 0 && pts.len() != n_nodes {
        return Err(format!(
            "parsed {} wake points from {} (header declared Nodes={n_nodes})",
            pts.len(),
            path.display()
        ));
    }
    Ok(pts)
}

/// Exact NACA 0012 surface point `(wx, wz)` and outward unit normal `(nx, nz)` in tunnel coordinates.
fn naca0012_surface_point_and_normal(
    xc: f64,
    side: f64,
    chord: f64,
    alpha_deg: f64,
    x_qc: f64,
    z_qc: f64,
) -> (f64, f64, f64, f64) {
    let t = 0.12_f64;
    let xc_c = xc.clamp(0.0, 1.0);
    let yt = 5.0
        * t
        * (0.2969 * xc_c.max(1.0e-12).sqrt()
            - 0.1260 * xc_c
            - 0.3516 * xc_c * xc_c
            + 0.2843 * xc_c * xc_c * xc_c
            - 0.1036 * xc_c * xc_c * xc_c * xc_c);
    let (nx_b, nz_b) = if xc_c < 1.0e-5 {
        (-1.0, 0.0)
    } else {
        let dyt = 5.0
            * t
            * (0.14845 / xc_c.sqrt()
                - 0.1260
                - 0.7032 * xc_c
                + 0.8529 * xc_c * xc_c
                - 0.4144 * xc_c * xc_c * xc_c);
        let n_mag = dyt.hypot(1.0);
        (-dyt / n_mag, side / n_mag)
    };
    let bx = (xc_c - 0.25) * chord;
    let bz = side * yt * chord;
    let (sa, ca) = alpha_deg.to_radians().sin_cos();
    let wx = x_qc + bx * ca + bz * sa;
    let wz = z_qc - bx * sa + bz * ca;
    let nx_w = nx_b * ca + nz_b * sa;
    let nz_w = -nx_b * sa + nz_b * ca;
    (wx, wz, nx_w, nz_w)
}

// =============================================================================
// Suite 1: DARPA SUBOFF AFF-1 Axial Cp(x/L), Cf(x/L) & Drag Decomposition
// =============================================================================

fn run_suboff_local(
    opts: &ValidateOptions,
    rt: &Runtime,
    ifoam: &InterfoamSolver,
) -> Result<(CheckLine, Value), String> {
    let sub = load_json(&opts.repo_root, "validation/literature/darpa_suboff.json")?;
    let l = sub["bare_hull_particulars"]["L_total_m"]
        .as_f64()
        .ok_or("missing darpa_suboff L_total_m")?;
    let s_ref = sub["bare_hull_particulars"]["wetted_surface_m2"]
        .as_f64()
        .ok_or("missing darpa_suboff wetted_surface_m2")?;
    let pt0 = &sub["table14_dtmb_tow_tank_resistance"]["AFF1_bare_hull"]["points"][0];
    let u = pt0["U_m_s"].as_f64().ok_or("missing SUBOFF U_m_s")?;
    let r_efd = pt0["R_N"].as_f64().ok_or("missing SUBOFF R_N")?;
    let rho = 1000.0_f64;
    let nu_mol = 1.0e-6_f64;
    let q_inf = 0.5 * rho * u * u;
    let ct_efd_e3 = r_efd / (0.5 * 999.0 * u * u * s_ref) * 1.0e3;
    let cf_ittc_e3 = ittc57_cf(u * l / nu_mol) * 1.0e3;

    let bk = bake_suboff_brick(0.016)?;
    let dx = 0.055_f64;
    let dims = [144usize, 40, 40];
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let origin = [-1.50, -0.5 * (ny as f64) * dx, -0.5 * (nz as f64) * dx];
    let dt = 0.28 * dx / u;
    let n_spin = 500usize;
    let sgrid = StretchedGrid3D::uniform(dims, origin, dx);
    let dims_raw = pack_if_dims(dims);
    let if_cfg = pack_if_cfg(dt, dx, u, 0.0, 0.78, 0.58);

    // Uniform closed single-phase tunnel (z_ref = 100.0 -> alpha = 1 everywhere, rigid top wall bc = -1.0)
    let base_cells = build_stretched_cells(dims, &sgrid, |ix, iy, iz| -> IfSdfCell {
        let mut sp = 0.0_f64;
        if ix < 6 {
            let s = ((6 - ix) as f64) / 6.0;
            sp = 0.65 * s * s;
        } else if ix >= nx - 10 {
            let s = ((ix - (nx - 10) + 1) as f64) / 10.0;
            sp = 0.65 * s * s;
        }
        let bc = if iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1 {
            -1.0
        } else {
            sp
        };
        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
        let z = origin[2] + ((iz as f64) + 0.5) * dx;
        let gz = GRAV * (z - 100.0);
        make_sdf_cell(
            fl,
            1.0e-4 * fl,
            gz,
            bc,
            10.0,
            0.0,
            [u * fl, 0.0, 0.0],
            0.0,
            [1.0, 1.0, 1.0],
        )
    });

    let baked = ifoam.bake_stretched_sdf_geom(
        &base_cells,
        &sgrid,
        0.0,
        &InterfoamBodyKind::Brick(bk),
        &SdfPoseSpec::default(),
    )?;
    let mut grid = zero_solid_vel(rt, &baked)?;
    drop(baked);
    let mut kw: Buffer<ifg::Complex> = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;
    let mut mg = MgScratch::alloc_with_sst(rt, dims, true)?;

    let t0 = Instant::now();
    ifoam.step_stretched_sdf_n(
        &mut grid,
        Some(&mut kw),
        dims_raw,
        if_cfg,
        &mut mg,
        InterfoamTurbulence::Sst,
        InterfoamPressureSolver::Mg5,
        InterfoamVofScheme::SinglePhaseFrozen,
        n_spin,
    )?;
    let wall_s = t0.elapsed().as_secs_f64();
    let st_cells = grid.to_vec();
    check_cells_finite(&st_cells, "suboff_local")?;

    let d_tot = ifoam.read_stretched_forces(&grid, dims_raw, if_cfg)?;
    let (fx_v, _fz_v) = eval_viscous_only_forces(rt, ifoam, &st_cells, dims_raw, if_cfg)?;
    let fx_tot = d_tot.fx_n;
    let fx_p = fx_tot - fx_v;
    let ct_tot_e3 = fx_tot / (q_inf * s_ref) * 1.0e3;
    let ct_p_e3 = fx_p / (q_inf * s_ref) * 1.0e3;
    let ct_v_e3 = fx_v / (q_inf * s_ref) * 1.0e3;

    let p_field: Vec<f64> = st_cells.iter().map(|c| c._1._2._2._1.x as f64).collect();
    let u_field: Vec<f64> = st_cells.iter().map(|c| c._1._2._1.x as f64).collect();
    let v_field: Vec<f64> = st_cells.iter().map(|c| c._1._2._1.y as f64).collect();
    let w_field: Vec<f64> = st_cells.iter().map(|c| c._1._2._1.z as f64).collect();

    let thetas = [0.0, 0.5 * PI, PI, 1.5 * PI];
    let p_inf: f64 = thetas
        .iter()
        .map(|&th| {
            trilinear_sample(
                &p_field,
                dims,
                &sgrid.cx,
                &sgrid.cy,
                &sgrid.cz,
                -0.80,
                0.70 * th.cos(),
                0.70 * th.sin(),
            )
        })
        .sum::<f64>()
        / 4.0;

    let surface_geom = |x_m: f64| -> (f64, f64, f64) {
        let r0 = suboff_radius_m(x_m);
        if x_m <= 1.0e-5 {
            return (0.0, -1.0, 0.0);
        }
        let h_fd = 0.005_f64.min(0.5 * x_m).min(0.5 * (l - x_m).max(1.0e-4));
        let rp = suboff_radius_m((x_m + h_fd).min(l));
        let rm = suboff_radius_m((x_m - h_fd).max(0.0));
        let dr_dx = (rp - rm) / (2.0 * h_fd).max(1.0e-9);
        let n_mag = (-dr_dx).hypot(1.0);
        (r0, -dr_dx / n_mag, 1.0 / n_mag)
    };

    let t13 = &sub["table13_sample_bare_hull_surface_data"];
    let cp_probe_d = 1.25 * dx;
    let cp_taps = t13["pressure_Cp_taps_hu1_to_hu5"]
        .as_array()
        .ok_or("missing SUBOFF pressure_Cp_taps_hu1_to_hu5")?;
    let mut cp_rows = Vec::with_capacity(cp_taps.len());
    let mut cp_preds = Vec::with_capacity(cp_taps.len());
    let mut cp_efds = Vec::with_capacity(cp_taps.len());
    for tap in cp_taps {
        let x_over_l = tap["x_over_L"].as_f64().ok_or("missing tap x_over_L")?;
        let cp_efd = tap["Cp"].as_f64().ok_or("missing tap Cp")?;
        let tap_name = tap["tap"].as_str().unwrap_or("");
        let x_m = x_over_l * l;
        let (r0, n_x, n_r) = surface_geom(x_m);
        let x_p = x_m + cp_probe_d * n_x;
        let r_p = r0 + cp_probe_d * n_r;
        let p_loc = if r_p < 1.0e-6 {
            trilinear_sample(&p_field, dims, &sgrid.cx, &sgrid.cy, &sgrid.cz, x_p, 0.0, 0.0)
        } else {
            thetas
                .iter()
                .map(|&th| {
                    trilinear_sample(
                        &p_field,
                        dims,
                        &sgrid.cx,
                        &sgrid.cy,
                        &sgrid.cz,
                        x_p,
                        r_p * th.cos(),
                        r_p * th.sin(),
                    )
                })
                .sum::<f64>()
                / 4.0
        };
        let cp_pred = (p_loc - p_inf) / q_inf;
        let cp_r5 = round_dp(cp_pred, 5);
        cp_preds.push(cp_r5);
        cp_efds.push(cp_efd);
        cp_rows.push(json!({
            "tap": tap_name,
            "x_over_L": x_over_l,
            "Cp_pred": cp_r5,
            "Cp_efd": cp_efd,
            "err": round_dp(cp_pred - cp_efd, 5),
        }));
    }
    let cp_rmse = rmse(&cp_preds, &cp_efds);
    let cp_r = pearson_r(&cp_preds, &cp_efds);

    let cf_probe_d = 1.25 * dx;
    let cf_taps = t13["skin_friction_Cf_taps_hp5_to_hp17"]
        .as_array()
        .ok_or("missing SUBOFF skin_friction_Cf_taps_hp5_to_hp17")?;
    let mut cf_rows = Vec::with_capacity(cf_taps.len());
    let mut cf_preds = Vec::with_capacity(cf_taps.len());
    let mut cf_efds = Vec::with_capacity(cf_taps.len());
    for tap in cf_taps {
        let x_over_l = tap["x_over_L"].as_f64().ok_or("missing cf tap x_over_L")?;
        let cf_efd = tap["Cf"].as_f64().ok_or("missing cf tap Cf")?;
        let tap_name = tap["tap"].as_str().unwrap_or("");
        let x_m = x_over_l * l;
        let (r0, n_x, n_r) = surface_geom(x_m);
        let x_p = x_m + cf_probe_d * n_x;
        let r_p = r0 + cf_probe_d * n_r;
        let mut ut_sum = 0.0_f64;
        for &th in &thetas {
            let (sy_t, cy_t) = th.sin_cos();
            let (px, py, pz) = (x_p, r_p * cy_t, r_p * sy_t);
            let ux = trilinear_sample(&u_field, dims, &sgrid.cx, &sgrid.cy, &sgrid.cz, px, py, pz);
            let uy = trilinear_sample(&v_field, dims, &sgrid.cx, &sgrid.cy, &sgrid.cz, px, py, pz);
            let uz = trilinear_sample(&w_field, dims, &sgrid.cx, &sgrid.cy, &sgrid.cz, px, py, pz);
            let (nx3, ny3, nz3) = (n_x, n_r * cy_t, n_r * sy_t);
            let vn = ux * nx3 + uy * ny3 + uz * nz3;
            let ut2 = (ux - vn * nx3).powi(2) + (uy - vn * ny3).powi(2) + (uz - vn * nz3).powi(2);
            ut_sum += ut2.max(0.0).sqrt();
        }
        let u_tan = ut_sum / 4.0;
        let (u_tau, y_plus, _) = spalding_u_tau(u_tan, cf_probe_d, nu_mol);
        let cf_pred = 2.0 * (u_tau / u).powi(2);
        let cf_r7 = round_dp(cf_pred, 7);
        cf_preds.push(cf_r7);
        cf_efds.push(cf_efd);
        cf_rows.push(json!({
            "tap": tap_name,
            "x_over_L": x_over_l,
            "Cf_pred": cf_r7,
            "Cf_efd": cf_efd,
            "y_plus": round_dp(y_plus, 1),
            "rel_err": round_dp((cf_pred - cf_efd) / cf_efd.max(1.0e-12), 4),
        }));
    }
    let cf_rmse = rmse(&cf_preds, &cf_efds);
    let cf_mean_pred = cf_preds.iter().sum::<f64>() / (cf_preds.len().max(1) as f64);
    let cf_mean_efd = cf_efds.iter().sum::<f64>() / (cf_efds.len().max(1) as f64);
    let cf_mean_rel = (cf_mean_pred - cf_mean_efd) / cf_mean_efd.max(1.0e-12);

    let ok = [
        ct_tot_e3,
        ct_p_e3,
        ct_v_e3,
        cp_rmse,
        cp_r,
        cf_rmse,
        cf_mean_pred,
        cf_mean_rel,
    ]
    .into_iter()
    .all(f64::is_finite);
    let check = CheckLine::check(
        ok,
        format!(
            "SUBOFF AFF-1 SST ({wall_s:.1}s): CT={ct_tot_e3:.3}e-3 [Cp={ct_p_e3:.3}+Cv={ct_v_e3:.3}], Cp_RMSE={cp_rmse:.4} (r={cp_r:.4}), Cf_mean_rel={:+.1}%",
            cf_mean_rel * 100.0
        ),
    );
    let val = json!({
        "U_m_s": u,
        "L_m": l,
        "grid": format!("{nx}x{ny}x{nz}"),
        "dx_m": dx,
        "wall_s": round_dp(wall_s, 2),
        "drag_decomp": {
            "R_total_N": round_dp(fx_tot, 4),
            "R_pressure_N": round_dp(fx_p, 4),
            "R_viscous_N": round_dp(fx_v, 4),
            "R_efd_N": r_efd,
            "CT_total_e3": round_dp(ct_tot_e3, 4),
            "CT_pressure_e3": round_dp(ct_p_e3, 4),
            "CT_viscous_e3": round_dp(ct_v_e3, 4),
            "CT_efd_e3": round_dp(ct_efd_e3, 4),
            "CF_ittc57_e3": round_dp(cf_ittc_e3, 4),
            "pressure_share_pct": round_dp(100.0 * fx_p / fx_tot.abs().max(1.0e-12), 2),
            "viscous_share_pct": round_dp(100.0 * fx_v / fx_tot.abs().max(1.0e-12), 2),
        },
        "cp_taps": cp_rows,
        "cp_rmse": round_dp(cp_rmse, 5),
        "cp_r": round_dp(cp_r, 5),
        "cf_taps": cf_rows,
        "cf_rmse": round_dp(cf_rmse, 7),
        "cf_mean_pred": round_dp(cf_mean_pred, 7),
        "cf_mean_efd": round_dp(cf_mean_efd, 7),
        "cf_mean_rel_err": round_dp(cf_mean_rel, 4),
    });
    Ok((check, val))
}

// =============================================================================
// Suite 2: 2D NACA 0012 Surface Cp(x/c) vs NASA TMR Ladson (1987) + Drag Split
// =============================================================================

fn run_naca0012_local(
    opts: &ValidateOptions,
    rt: &Runtime,
    ifoam: &InterfoamSolver,
) -> Result<(Vec<CheckLine>, Value), String> {
    let tmr = load_json(&opts.repo_root, "validation/literature/naca0012_ladson_tmr.json")?;
    let cp_sets = &tmr["ladson_1987_tm100526_cp"];
    let chord = 0.50_f64;
    let u = 6.0_f64; // Re_c = 3.0e6
    let rho = 1000.0_f64;
    let q_inf = 0.5 * rho * u * u;
    let (c_dz, c_dx_le, c_dx_te, c_dx_mid) = (96usize, 144usize, 80usize, 64usize);
    let dz_fine = chord / (c_dz as f64);
    let dx_le = chord / (c_dx_le as f64);
    let dx_te = chord / (c_dx_te as f64);
    let dx_mid = chord / (c_dx_mid as f64);
    let ny = 4usize;
    let dy = chord / 48.0;

    let (cx, wx, _) = make_foil_chord_axis(
        -0.27 * chord,
        -0.18 * chord,
        dx_le,
        0.65 * chord,
        0.78 * chord,
        dx_te,
        -2.2 * chord,
        4.0 * chord,
        Some(dx_mid),
        1.14,
        1.15,
        16,
    )?;
    let (cz, wz) = make_wall_bounded_stretched_axis(
        -5.0 * chord,
        5.0 * chord,
        -0.14 * chord,
        0.16 * chord,
        dz_fine,
        30,
        30,
        1.15,
        Some(0.0),
    )?;
    let cy: Vec<f64> = (0..ny).map(|j| ((j as f64) + 0.5) * dy).collect();
    let wy = vec![dy; ny];
    let dims = [cx.len(), ny, cz.len()];
    let [nx, _, nz] = dims;
    let n_cells = nx * ny * nz;
    let wx_min = wx.iter().copied().fold(f64::INFINITY, f64::min);
    let dx_min = wx_min.min(dz_fine);
    let dt = 0.22 * dx_min / u;
    let n_steps = (8.0 * chord / (u * dt)).round() as usize;
    let q_s = q_inf * chord * ((ny as f64) * dy);
    let (x_qc, z_qc) = (0.0_f64, 0.0_f64);

    let x0 = cx[0];
    let x1 = cx[nx - 1];
    let x_in_end = -1.25 * chord;
    let x_out_start = 2.25 * chord;
    let span_in = (x_in_end - x0).max(1.0e-6);
    let span_out = (x1 - x_out_start).max(1.0e-6);
    let bc_x: Vec<f64> = cx
        .iter()
        .map(|&xf| {
            if xf < x_in_end {
                let t = (x_in_end - xf) / span_in;
                0.65 * t * t
            } else if xf > x_out_start {
                let t = (xf - x_out_start) / span_out;
                0.65 * t * t
            } else {
                0.0
            }
        })
        .collect();

    let sgrid = StretchedGrid3D { cx, wx, cy, wy, cz, wz };
    let dims_raw = pack_if_dims(dims);
    let if_cfg = pack_if_cfg(dt, dz_fine, u, 0.0, 0.78, 0.58);
    let mut mg = MgScratch::alloc_with_sst(rt, dims, true)?;

    let cases = [
        ("alpha0", 0.0_f64, "Re=3 million, alpha=.0083, fixed transition", 0.0_f64, 0.0081_f64),
        ("alpha10", 10.0, "Re=3 million, alpha=10.0130, fixed transition", 1.078, 0.0124),
    ];
    let mut checks = Vec::new();
    let mut out_cases = Map::new();
    let probe_d = dz_fine;
    let y_mid = sgrid.cy.iter().sum::<f64>() / (ny as f64);

    for (tag, alpha, lad_key, cl_efd, cd_efd) in cases {
        let (phi2, ox2, oy2, oz2) = build_naca4_stretched_geom_2d(
            &sgrid.cx,
            &sgrid.wx,
            &sgrid.cz,
            &sgrid.wz,
            dy,
            0.0,
            0.0,
            0.12,
            chord,
            alpha,
            x_qc,
            z_qc,
        )?;
        let init_cells = build_stretched_cells(dims, &sgrid, |ix, _iy, iz| -> IfSdfCell {
            let bc = if iz == 0 || iz == nz - 1 { -1.0 } else { bc_x[ix] };
            let fl = if bc > -0.5 { 1.0 } else { 0.0 };
            let id2 = ix * nz + iz;
            let phi = phi2[id2];
            let dmin = sgrid.wx[ix].min(sgrid.wz[iz]).min(dy);
            let sig = (0.5 - phi / (2.0 * 0.65 * dmin)).clamp(0.0, 1.0);
            let chi = sig * sig * (3.0 - 2.0 * sig) * fl;
            let u0 = if phi > 0.0 { u * fl } else { 0.0 };
            make_sdf_cell(
                fl,
                1.0e-5 * fl,
                -1.0e-3,
                bc,
                phi,
                chi,
                [u0, 0.0, 0.0],
                0.0,
                [ox2[id2], oy2[id2], oz2[id2]],
            )
        });
        let mut grid = rt.buffer_from_slice(&init_cells).map_err(|e| e.to_string())?;
        let mut kw: Buffer<ifg::Complex> = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;

        let t0 = Instant::now();
        ifoam.step_stretched_sdf_n(
            &mut grid,
            Some(&mut kw),
            dims_raw,
            if_cfg,
            &mut mg,
            InterfoamTurbulence::Sst,
            InterfoamPressureSolver::Mg5,
            InterfoamVofScheme::SinglePhaseFrozen,
            n_steps,
        )?;
        let wall_s = t0.elapsed().as_secs_f64();
        let st_cells = grid.to_vec();
        check_cells_finite(&st_cells, &format!("naca0012_{tag}"))?;

        let d_tot = ifoam.read_stretched_forces(&grid, dims_raw, if_cfg)?;
        let (fx_v, _) = eval_viscous_only_forces(rt, ifoam, &st_cells, dims_raw, if_cfg)?;
        let cl = d_tot.fz_n / q_s;
        let cd = d_tot.fx_n / q_s;
        let cd_v = fx_v / q_s;
        let cd_p = cd - cd_v;

        let p_field: Vec<f64> = st_cells.iter().map(|c| c._1._2._2._1.x as f64).collect();
        let phi_field: Vec<f64> = st_cells.iter().map(|c| c._1._1._2.re as f64).collect();
        let p_inf = trilinear_sample_fluid(
            &p_field,
            &phi_field,
            dims,
            &sgrid.cx,
            &sgrid.cy,
            &sgrid.cz,
            -1.0 * chord,
            y_mid,
            z_qc,
        );

        let taps = cp_sets[lad_key]
            .as_array()
            .ok_or_else(|| format!("missing Ladson Cp dataset `{lad_key}`"))?;
        let idx_le = taps
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a["x_over_c"]
                    .as_f64()
                    .unwrap_or(f64::INFINITY)
                    .total_cmp(&b["x_over_c"].as_f64().unwrap_or(f64::INFINITY))
            })
            .map(|(i, _)| i)
            .unwrap_or(0);

        let mut cp_all_pred = Vec::with_capacity(taps.len());
        let mut cp_all_efd = Vec::with_capacity(taps.len());
        let mut cp_mid_pred = Vec::new();
        let mut cp_mid_efd = Vec::new();
        let mut sampled_taps = Vec::with_capacity(taps.len());
        for (idx, tp) in taps.iter().enumerate() {
            let xc = tp["x_over_c"].as_f64().ok_or("missing tap x_over_c")?;
            let cp_efd = tp["cp"].as_f64().ok_or("missing tap cp")?;
            let side = if idx < idx_le { -1.0 } else { 1.0 };
            let (wx_p, wz_p, nx_w, nz_w) =
                naca0012_surface_point_and_normal(xc, side, chord, alpha, x_qc, z_qc);
            let p_loc = trilinear_sample_fluid(
                &p_field,
                &phi_field,
                dims,
                &sgrid.cx,
                &sgrid.cy,
                &sgrid.cz,
                wx_p + probe_d * nx_w,
                y_mid,
                wz_p + probe_d * nz_w,
            );
            let cp_pred = (p_loc - p_inf) / q_inf;
            cp_all_pred.push(cp_pred);
            cp_all_efd.push(cp_efd);
            if (0.05..=0.95).contains(&xc) {
                cp_mid_pred.push(cp_pred);
                cp_mid_efd.push(cp_efd);
            }
            sampled_taps.push(json!({
                "x_over_c": xc,
                "side": if side < 0.0 { "lower" } else { "upper" },
                "Cp_pred": round_dp(cp_pred, 4),
                "Cp_efd": round_dp(cp_efd, 4),
            }));
        }
        let rmse_all = rmse(&cp_all_pred, &cp_all_efd);
        let r_all = pearson_r(&cp_all_pred, &cp_all_efd);
        let rmse_mid = rmse(&cp_mid_pred, &cp_mid_efd);
        let r_mid = pearson_r(&cp_mid_pred, &cp_mid_efd);

        checks.push(CheckLine::check(
            [cl, cd, cd_p, cd_v, rmse_all, r_all, rmse_mid, r_mid]
                .into_iter()
                .all(f64::is_finite),
            format!(
                "NACA 0012 a={alpha:.1} deg ({wall_s:.1}s): CL={cl:+.4} (EFD {cl_efd:+.3}), CD={cd:.4} [Cp={cd_p:.4}+Cv={cd_v:.4}], Cp_RMSE={rmse_all:.4} (r={r_all:.4})"
            ),
        ));
        out_cases.insert(
            tag.to_string(),
            json!({
                "alpha_deg": alpha,
                "ladson_key": lad_key,
                "n_taps_all": taps.len(),
                "n_taps_mid": cp_mid_pred.len(),
                "wall_s": round_dp(wall_s, 2),
                "CL": round_dp(cl, 5),
                "CL_efd": cl_efd,
                "drag_decomp": {
                    "CD_total": round_dp(cd, 5),
                    "CD_pressure": round_dp(cd_p, 5),
                    "CD_viscous": round_dp(cd_v, 5),
                    "CD_efd": cd_efd,
                    "pressure_share_pct": round_dp(100.0 * cd_p / cd.abs().max(1.0e-12), 2),
                    "viscous_share_pct": round_dp(100.0 * cd_v / cd.abs().max(1.0e-12), 2),
                },
                "cp_rmse_all": round_dp(rmse_all, 5),
                "cp_r_all": round_dp(r_all, 5),
                "cp_rmse_mid": round_dp(rmse_mid, 5),
                "cp_r_mid": round_dp(r_mid, 5),
                "taps": sampled_taps,
            }),
        );
    }

    Ok((
        checks,
        json!({
            "c_cells": c_dz,
            "grid": format!("{nx}x{ny}x{nz}"),
            "Re_c": 3.0e6,
            "cases": out_cases,
        }),
    ))
}

// =============================================================================
// Suite 3: Tokyo 2015 KCS Propeller-Plane Wake [L5] & Drag Decomposition [L2]
// =============================================================================

fn run_kcs_local(
    opts: &ValidateOptions,
    rt: &Runtime,
    ifoam: &InterfoamSolver,
) -> Result<(CheckLine, Value), String> {
    let lit = load_json(&opts.repo_root, "validation/literature/literature_validation.json")?;
    let kcs_meta = &lit["cad_hull_benchmarks"]["kcs_tokyo_2015"];
    let pts = kcs_meta["points"]
        .as_array()
        .ok_or("missing kcs_tokyo_2015 points")?;
    let kcs_pt = pts
        .iter()
        .find(|p| p["Fn"].as_f64().is_some_and(|f| (f - 0.260).abs() < 0.002))
        .ok_or("missing KCS Fn=0.260 point")?;

    let l = kcs_meta["Lpp_m"].as_f64().ok_or("missing KCS Lpp_m")?;
    let b = kcs_meta["Bwl_m"].as_f64().ok_or("missing KCS Bwl_m")?;
    let t = kcs_meta["T_m"].as_f64().ok_or("missing KCS T_m")?;
    let s_wet = kcs_meta["wetted_surface_m2"]
        .as_f64()
        .ok_or("missing KCS wetted_surface_m2")?;
    let u = 0.260 * (G_STD * l).sqrt();
    let ct_efd_e3 = kcs_pt["Ct_efd_e3"].as_f64().ok_or("missing KCS Ct_efd_e3")?;
    let r_efd = ct_efd_e3 * 1.0e-3 * 0.5 * 999.0 * u * u * s_wet;
    let cf_ittc_e3 = ittc57_cf(u * l / 1.0e-6) * 1.0e3;
    let pitch_deg = kcs_pt["trim_deg"].as_f64().ok_or("missing KCS trim_deg")?;
    let z_shift = 0.01 * kcs_pt["sinkage_cm"].as_f64().ok_or("missing KCS sinkage_cm")?;

    let brick_path = opts.repo_root.join("validation/bricks/kcs.json");
    if !brick_path.is_file() {
        return Err(format!(
            "missing required KCS SDF brick at {} (pass --repo-root pointing to checkout containing validation/bricks/)",
            brick_path.display()
        ));
    }
    let bk = SdfBrickArtifact::read_laminate(&brick_path)?;

    let dims = [128usize, 48, 40];
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let (n_lo_x, n_hi_x) = (20usize, 24usize);
    let n_fine_x = nx - (n_lo_x + n_hi_x);
    let hx = (1.06 - (-0.06)) * l / (n_fine_x as f64);
    let (cx, wx, _) = make_stretched_axis_free(
        nx,
        -0.06 * l,
        1.06 * l,
        hx,
        None,
        None,
        Some(n_lo_x),
        Some(n_hi_x),
        1.20,
        None,
    )?;
    let hy = b / 16.0;
    let y_tgt = (5.0 * b).max(0.75 * l);
    let (cy, wy, _) = make_stretched_axis_free(
        ny,
        -0.5625 * b,
        0.5625 * b,
        hy,
        Some(-y_tgt),
        Some(y_tgt),
        None,
        None,
        1.23,
        Some(0.0),
    )?;
    let hz = t / 8.0;
    let h_tgt = (8.5 * t).max(0.65 * l).max(u * u / (0.38 * 0.38 * G_STD));
    let (cz, wz, _) = make_stretched_axis_free(
        nz,
        -1.125 * t,
        0.375 * t,
        hz,
        Some(-h_tgt),
        Some((2.0 * t).max(0.10 * l)),
        None,
        Some(6),
        1.26,
        Some(0.0),
    )?;

    let wx_min = wx.iter().copied().fold(f64::INFINITY, f64::min);
    let wy_min = wy.iter().copied().fold(f64::INFINITY, f64::min);
    let wz_min = wz.iter().copied().fold(f64::INFINITY, f64::min);
    let dx_ref = (wx_min * wy_min * wz_min).cbrt();
    let dt = (0.30 * wx_min / u).min(0.50 * wy_min.min(wz_min) / u);
    let dims_raw = pack_if_dims(dims);
    let if_cfg = pack_if_cfg(dt, dx_ref, u, 1.0, 0.78, 0.58);

    // Physical-coordinate cubic wave-absorbing far-field sponge (`_build_open_water_if_base_s`)
    let x_sp_in = -1.30 * l;
    let x_sp_out = 2.50 * l;
    let span_in = (x_sp_in - cx[0]).max(1.0e-6);
    let span_out = (cx[nx - 1] - x_sp_out).max(1.0e-6);
    let bc_x: Vec<f64> = cx
        .iter()
        .map(|&x| {
            if x < x_sp_in {
                let s = (x_sp_in - x) / span_in;
                0.65 * s * s * s
            } else if x > x_sp_out {
                let s = (x - x_sp_out) / span_out;
                0.65 * s * s * s
            } else {
                0.0
            }
        })
        .collect();
    let sgrid = StretchedGrid3D { cx, wx, cy, wy, cz, wz };
    let base_cells = build_stretched_cells(dims, &sgrid, |ix, iy, iz| -> IfSdfCell {
        let bc = if iy == 0 || iy == ny - 1 || iz == 0 {
            -1.0
        } else if iz == nz - 1 {
            -2.0
        } else {
            bc_x[ix]
        };
        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
        let atm = if bc < -1.75 { 1.0 } else { 0.0 };
        let z = sgrid.cz[iz];
        let dz = sgrid.wz[iz];
        let alpha = (0.5 - z / dz.max(1.0e-6)).clamp(0.0, 1.0) * fl;
        make_sdf_cell(
            alpha,
            1.0e-5 * fl,
            GRAV * z,
            bc,
            10.0,
            0.0,
            [u * (fl + atm), 0.0, 0.0],
            0.0,
            [1.0, 1.0, 1.0],
        )
    });

    let pose = SdfPoseSpec {
        cg: [0.5 * l, 0.0, z_shift],
        pivot: [0.5 * l, 0.0, 0.0],
        quat: euler_to_quat(0.0, pitch_deg.to_radians(), 0.0),
        demihull_offset: 0.0,
    };
    let baked = ifoam.bake_stretched_sdf_geom(
        &base_cells,
        &sgrid,
        0.0,
        &InterfoamBodyKind::Brick(bk),
        &pose,
    )?;
    // Zero solid velocity (`st0[..., 6:9][phi <= 0] = 0.0`; note Python keeps nu_t = 1e-5 as-is,
    // while `zero_solid_vel` zeros nu_t inside solid where it is unused)
    let mut grid = zero_solid_vel(rt, &baked)?;
    drop(baked);

    let mut mg = MgScratch::alloc_with_sst(rt, dims, true)?;
    // 12-sweep frozen-VOF initial projection (`sched_init`), then reset `p_rgh` triple to 0
    ifoam.project_frozen_vof_n(&mut grid, dims_raw, if_cfg, &mut mg, 12)?;
    {
        let mut proj_cells = grid.to_vec();
        for sc in &mut proj_cells {
            sc._1._2._2._1 = ifg::Vec3 { x: 0.0, y: 0.0, z: 0.0 };
        }
        grid = rt.buffer_from_slice(&proj_cells).map_err(|e| e.to_string())?;
    }

    let n_spin = ((3.2 * l / (u * dt)).round() as usize).clamp(450, 900);
    let mut kw: Buffer<ifg::Complex> = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    ifoam.step_stretched_sdf_n(
        &mut grid,
        Some(&mut kw),
        dims_raw,
        if_cfg,
        &mut mg,
        InterfoamTurbulence::Sst,
        InterfoamPressureSolver::Mg5,
        InterfoamVofScheme::MycPlic,
        n_spin,
    )?;
    let wall_s = t0.elapsed().as_secs_f64();
    let st_cells = grid.to_vec();
    check_cells_finite(&st_cells, "kcs_local")?;

    let d_tot = ifoam.read_stretched_forces(&grid, dims_raw, if_cfg)?;
    let (fx_v, _) = eval_viscous_only_forces(rt, ifoam, &st_cells, dims_raw, if_cfg)?;
    let fx_tot = d_tot.fx_n;
    let fx_p = fx_tot - fx_v;
    let q_inf = 0.5 * 1000.0 * u * u;
    let ct_tot_e3 = fx_tot / (q_inf * s_wet) * 1.0e3;
    let ct_p_e3 = fx_p / (q_inf * s_wet) * 1.0e3;
    let ct_v_e3 = fx_v / (q_inf * s_wet) * 1.0e3;

    // L5: Sample propeller-plane wake velocity field u/U_0 at x/L_pp = 0.9911 (Case 2.7) and 0.9825
    let efd_path = opts.repo_root.join("validation/sources/kcs/U_prop_EFD.dat");
    let efd_pts = parse_kcs_u_prop_efd(&efd_path)?;
    let u_field: Vec<f64> = st_cells.iter().map(|c| (c._1._2._1.x as f64) / u).collect();

    let z_hub_l = -0.02913_f64;
    let r_prop_l = 0.03435 / 2.0;
    let r_hub_l = 0.18 * r_prop_l;
    let x_plane_c27 = 0.9911 * l;
    let mut outer_pred = Vec::new();
    let mut outer_efd = Vec::new();
    let mut upper_pred = Vec::new();
    let mut upper_efd = Vec::new();
    for pt in &efd_pts {
        let (y_l, z_l, u_efd) = (pt[0], pt[1], pt[2]);
        let r_l = y_l.hypot(z_l - z_hub_l);
        if r_l > 1.15 * r_prop_l {
            let u_p = trilinear_sample(
                &u_field,
                dims,
                &sgrid.cx,
                &sgrid.cy,
                &sgrid.cz,
                x_plane_c27,
                y_l * l,
                z_l * l + z_shift,
            );
            outer_pred.push(u_p);
            outer_efd.push(u_efd);
            if z_l > -0.012 {
                upper_pred.push(u_p);
                upper_efd.push(u_efd);
            }
        }
    }
    if outer_pred.is_empty() || upper_pred.is_empty() {
        return Err(format!(
            "KCS wake sampling matched insufficient EFD points (outer={}, upper={})",
            outer_pred.len(),
            upper_pred.len()
        ));
    }
    let outer_rmse = rmse(&outer_pred, &outer_efd);
    let outer_r = pearson_r(&outer_pred, &outer_efd);
    let mean_outer_pred = outer_pred.iter().sum::<f64>() / (outer_pred.len() as f64);
    let mean_outer_efd = outer_efd.iter().sum::<f64>() / (outer_efd.len() as f64);
    let upper_mean_pred = upper_pred.iter().sum::<f64>() / (upper_pred.len() as f64);
    let upper_mean_efd = upper_efd.iter().sum::<f64>() / (upper_efd.len() as f64);

    // Equal-area polar annulus quadrature at x/L_pp = 0.9825
    let x_plane_nom = 0.9825 * l;
    let (nr_ann, nt_ann) = (12usize, 36usize);
    let mut disk_sum = 0.0_f64;
    for ir in 0..nr_ann {
        let frac = ((ir as f64) + 0.5) / (nr_ann as f64);
        let rr = (r_hub_l * r_hub_l + frac * (r_prop_l * r_prop_l - r_hub_l * r_hub_l)).sqrt();
        for it in 0..nt_ann {
            let tt = ((it as f64) + 0.5) * (2.0 * PI / (nt_ann as f64));
            let y_q = (rr * tt.sin()) * l;
            let z_q = (z_hub_l + rr * tt.cos()) * l + z_shift;
            disk_sum += trilinear_sample(&u_field, dims, &sgrid.cx, &sgrid.cy, &sgrid.cz, x_plane_nom, y_q, z_q);
        }
    }
    let n_disk = nr_ann * nt_ann;
    let one_minus_wn = disk_sum / (n_disk as f64);
    let wn_nom = 1.0 - one_minus_wn;
    let one_minus_wn_ref = 0.704_f64;

    let ok = [
        ct_tot_e3,
        ct_p_e3,
        ct_v_e3,
        outer_rmse,
        outer_r,
        mean_outer_pred,
        upper_mean_pred,
        one_minus_wn,
    ]
    .into_iter()
    .all(f64::is_finite);
    let check = CheckLine::check(
        ok,
        format!(
            "KCS SST+PLIC ({wall_s:.1}s): CT={ct_tot_e3:.3}e-3 [Cp={ct_p_e3:.3}+Cv={ct_v_e3:.3}], wake RMSE={outer_rmse:.4} (r={outer_r:.4}), 1-w_n={one_minus_wn:.3}"
        ),
    );
    let val = json!({
        "Fn": 0.260,
        "U_m_s": round_dp(u, 4),
        "L_m": l,
        "grid": format!("{nx}x{ny}x{nz}"),
        "wall_s": round_dp(wall_s, 2),
        "drag_decomp": {
            "R_total_N": round_dp(fx_tot, 4),
            "R_pressure_N": round_dp(fx_p, 4),
            "R_viscous_N": round_dp(fx_v, 4),
            "R_efd_N": round_dp(r_efd, 4),
            "CT_total_e3": round_dp(ct_tot_e3, 4),
            "CT_pressure_e3": round_dp(ct_p_e3, 4),
            "CT_viscous_e3": round_dp(ct_v_e3, 4),
            "CT_efd_e3": round_dp(ct_efd_e3, 4),
            "CF_ittc57_e3": round_dp(cf_ittc_e3, 4),
            "pressure_share_pct": round_dp(100.0 * fx_p / fx_tot.abs().max(1.0e-12), 2),
            "viscous_share_pct": round_dp(100.0 * fx_v / fx_tot.abs().max(1.0e-12), 2),
        },
        "wake_outer_hull": {
            "x_over_Lpp": 0.9911,
            "n_points": outer_pred.len(),
            "u_over_U_rmse": round_dp(outer_rmse, 5),
            "u_over_U_r": round_dp(outer_r, 5),
            "mean_u_pred": round_dp(mean_outer_pred, 5),
            "mean_u_efd": round_dp(mean_outer_efd, 5),
            "upper_wake_n": upper_pred.len(),
            "upper_wake_mean_pred": round_dp(upper_mean_pred, 5),
            "upper_wake_mean_efd": round_dp(upper_mean_efd, 5),
        },
        "wake_nominal_disk": {
            "x_over_Lpp": 0.9825,
            "quadrature": "equal_area_annulus_r_0.18_to_1.0_Rp",
            "n_points": n_disk,
            "one_minus_wn_pred": round_dp(one_minus_wn, 5),
            "wn_pred": round_dp(wn_nom, 5),
            "one_minus_wn_ref": one_minus_wn_ref,
        },
    });
    Ok((check, val))
}

fn parse_selection_str(raw: &str) -> Result<(bool, bool, bool), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok((true, true, true));
    }
    let (mut sub, mut naca, mut kcs) = (false, false, false);
    for tok in trimmed.split(',').map(|s| s.trim().to_ascii_lowercase()) {
        if tok.is_empty() {
            return Err(format!(
                "empty token in LAM_LOCAL_FIELDS_ONLY=`{raw}` (expected suboff,naca0012,kcs or all)"
            ));
        }
        match tok.as_str() {
            "suboff" => sub = true,
            "naca0012" => naca = true,
            "kcs" => kcs = true,
            other => {
                return Err(format!(
                    "unknown LAM_LOCAL_FIELDS_ONLY token `{other}` (expected suboff, naca0012, kcs, or all)"
                ));
            }
        }
    }
    if !(sub || naca || kcs) {
        return Err("LAM_LOCAL_FIELDS_ONLY selected no suites".to_string());
    }
    Ok((sub, naca, kcs))
}

fn parse_selection() -> Result<(bool, bool, bool), String> {
    match std::env::var("LAM_LOCAL_FIELDS_ONLY") {
        Ok(raw) => parse_selection_str(&raw),
        Err(_) => Ok((true, true, true)),
    }
}

fn load_partial_suites(json_out: Option<&Path>) -> Result<Map<String, Value>, String> {
    let Some(p) = json_out else {
        return Ok(Map::new());
    };
    match std::fs::read_to_string(p) {
        Ok(s) => {
            let v: Value = serde_json::from_str(&s)
                .map_err(|e| format!("parse existing partial JSON {}: {e}", p.display()))?;
            v.get("suites")
                .and_then(Value::as_object)
                .cloned()
                .ok_or_else(|| {
                    format!("existing partial JSON {} missing object `suites`", p.display())
                })
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
        Err(e) => Err(format!("read existing partial JSON {}: {e}", p.display())),
    }
}

/// Fast brick-free CPU/Metal smoke test for `bazel test //crates/lam-validate:lam_validate_test`.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let ifoam = InterfoamSolver::new(&rt)?;
    let mut checks = Vec::new();

    // 1. Analytical SUBOFF radius & Spalding wall-law inversion + coarse SUBOFF brick
    let r_mid = suboff_radius_m(2.0);
    let (u_tau, y_plus, u_plus) = spalding_u_tau(3.0, 0.05, 1.0e-6);
    let sub_bk = bake_suboff_brick(0.08)?;
    let phi_in = sub_bk.sample_phi([2.0, 0.0, 0.0]);
    let phi_out = sub_bk.sample_phi([2.0, 0.40, 0.0]);
    checks.push(CheckLine::check(
        (r_mid - 0.254).abs() < 1.0e-4
            && u_tau > 0.05
            && y_plus > 100.0
            && u_plus > 10.0
            && phi_in < -0.15
            && phi_out > 0.10,
        format!(
            "Smoke SUBOFF & Spalding: r_mid={r_mid:.4} m, u_tau={u_tau:.4}, y+={y_plus:.0}, phi_in={phi_in:.3}, phi_out={phi_out:.3}"
        ),
    ));

    // 2. NACA 0012 foil chord axis + 2D stretched geom + 2-step SST + viscous drag split
    let chord = 0.50;
    let (cx, wx, _) = make_foil_chord_axis(
        -0.27 * chord,
        -0.18 * chord,
        chord / 24.0,
        0.65 * chord,
        0.78 * chord,
        chord / 16.0,
        -1.0 * chord,
        1.5 * chord,
        Some(chord / 16.0),
        1.14,
        1.15,
        8,
    )?;
    let (cz, wz) = make_wall_bounded_stretched_axis(
        -1.0 * chord,
        1.0 * chord,
        -0.14 * chord,
        0.16 * chord,
        chord / 16.0,
        4,
        4,
        1.15,
        Some(0.0),
    )?;
    let ny = 2usize;
    let dy = 0.05;
    let dims = [cx.len(), ny, cz.len()];
    let (phi2, ox2, oy2, oz2) =
        build_naca4_stretched_geom_2d(&cx, &wx, &cz, &wz, dy, 0.0, 0.0, 0.12, chord, 5.0, 0.0, 0.0)?;
    let cy: Vec<f64> = (0..ny).map(|j| ((j as f64) + 0.5) * dy).collect();
    let wy = vec![dy; ny];
    let sgrid = StretchedGrid3D { cx, wx, cy, wy, cz, wz };
    let nz = dims[2];
    let cells = build_stretched_cells(dims, &sgrid, |ix, _iy, iz| {
        let bc = if iz == 0 || iz == nz - 1 { -1.0 } else { 0.0 };
        let fl = if bc > -0.5 { 1.0 } else { 0.0 };
        let id2 = ix * nz + iz;
        let phi = phi2[id2];
        let dmin = sgrid.wx[ix].min(sgrid.wz[iz]).min(dy);
        let sig = (0.5 - phi / (2.0 * 0.65 * dmin)).clamp(0.0, 1.0);
        make_sdf_cell(
            fl,
            1.0e-5 * fl,
            -1.0e-3,
            bc,
            phi,
            sig * sig * (3.0 - 2.0 * sig) * fl,
            [if phi > 0.0 { 2.0 * fl } else { 0.0 }, 0.0, 0.0],
            0.0,
            [ox2[id2], oy2[id2], oz2[id2]],
        )
    });
    let mut grid = rt.buffer_from_slice(&cells).map_err(|e| e.to_string())?;
    let mut kw: Buffer<ifg::Complex> = rt
        .alloc_zeroed(dims[0] * dims[1] * dims[2])
        .map_err(|e| e.to_string())?;
    let mut mg = MgScratch::alloc_with_sst(&rt, dims, true)?;
    let dims_raw = pack_if_dims(dims);
    let cfg = pack_if_cfg(0.001, chord / 16.0, 2.0, 0.0, 0.78, 0.58);
    ifoam.project_frozen_vof_n(&mut grid, dims_raw, cfg, &mut mg, 1)?;
    ifoam.step_stretched_sdf_n(
        &mut grid,
        Some(&mut kw),
        dims_raw,
        cfg,
        &mut mg,
        InterfoamTurbulence::Sst,
        InterfoamPressureSolver::Mg5,
        InterfoamVofScheme::SinglePhaseFrozen,
        1,
    )?;
    let st_v = grid.to_vec();
    check_cells_finite(&st_v, "local_fields_smoke")?;
    let d_tot = ifoam.read_stretched_forces(&grid, dims_raw, cfg)?;
    let (fx_v, _) = eval_viscous_only_forces(&rt, &ifoam, &st_v, dims_raw, cfg)?;
    checks.push(CheckLine::check(
        d_tot.fx_n.is_finite() && fx_v.is_finite(),
        format!(
            "Smoke NACA 0012 stretched SST + frozen-VOF projection: Fx_tot={:.3} N, Fx_visc={fx_v:.3} N",
            d_tot.fx_n
        ),
    ));

    Ok((
        backend_name,
        checks,
        json!({
            "suite": "local_fields_smoke",
            "suboff_r_mid": r_mid,
            "naca_grid": format!("{}x{}x{}", dims[0], dims[1], dims[2]),
        }),
    ))
}

/// Full local surface, wall-shear, and stern-wake validation suite (`local_fields`).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let (run_sub, run_naca, run_kcs) = parse_selection()?;
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let ifoam = InterfoamSolver::new(&rt)?;

    let mut suites_obj = if !(run_sub && run_naca && run_kcs) {
        load_partial_suites(opts.json_out.as_deref())?
    } else {
        Map::new()
    };

    let mut checks = Vec::new();
    if run_sub {
        let (c, v) = run_suboff_local(opts, &rt, &ifoam)?;
        checks.push(c);
        suites_obj.insert("suboff".to_string(), v);
    }
    if run_naca {
        let (cs, v) = run_naca0012_local(opts, &rt, &ifoam)?;
        checks.extend(cs);
        suites_obj.insert("naca0012".to_string(), v);
    }
    if run_kcs {
        let (c, v) = run_kcs_local(opts, &rt, &ifoam)?;
        checks.push(c);
        suites_obj.insert("kcs".to_string(), v);
    }

    Ok((
        backend_name,
        checks,
        json!({
            "schema": 1,
            "suites": suites_obj,
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_and_partial_json_helpers() {
        assert_eq!(parse_selection_str("").unwrap(), (true, true, true));
        assert_eq!(parse_selection_str("all").unwrap(), (true, true, true));
        assert_eq!(parse_selection_str("suboff,kcs").unwrap(), (true, false, true));
        assert!(parse_selection_str("suboff,").is_err());
        assert!(parse_selection_str("unknown").is_err());

        let tmp = std::env::temp_dir().join(format!(
            "lam_local_fields_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let missing = tmp.join("missing.json");
        assert!(load_partial_suites(Some(&missing)).unwrap().is_empty());

        let valid = tmp.join("partial.json");
        std::fs::write(&valid, r#"{"schema":1,"suites":{"suboff":{"cp_rmse":0.16}}}"#).unwrap();
        let map = load_partial_suites(Some(&valid)).unwrap();
        assert_eq!(map["suboff"]["cp_rmse"].as_f64().unwrap(), 0.16);

        let corrupt = tmp.join("corrupt.json");
        std::fs::write(&corrupt, "{bad json").unwrap();
        assert!(load_partial_suites(Some(&corrupt)).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn nan_propagation_spalding_trilinear_and_naca_normal() {
        assert!((pearson_r(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]) - 1.0).abs() < 1.0e-12);
        assert!(pearson_r(&[1.0, f64::NAN, 3.0], &[2.0, 4.0, 6.0]).is_nan());

        let (ut, yp, up) = spalding_u_tau(3.0, 0.05, 1.0e-6);
        assert!(ut.is_finite() && ut > 0.05 && yp > 100.0 && up > 10.0);
        let (ut_n, yp_n, up_n) = spalding_u_tau(f64::NAN, 0.05, 1.0e-6);
        assert!(ut_n.is_nan() && yp_n.is_nan() && up_n.is_nan());

        // Fluid-masked trilinear sampling ignores solid (phi <= 0) corner values.
        let cx = [0.0, 1.0];
        let cy = [0.0, 1.0];
        let cz = [0.0, 1.0];
        let mut field = vec![10.0; 8];
        let mut phi = vec![1.0; 8];
        field[0] = -999.0;
        phi[0] = -0.1;
        let v = trilinear_sample_fluid(&field, &phi, [2, 2, 2], &cx, &cy, &cz, 0.5, 0.5, 0.5);
        assert!((v - 10.0).abs() < 1.0e-12, "expected fluid-only average 10.0, got {v}");

        // NACA 0012 outward unit normal at mid-chord upper/lower surfaces.
        let (_, zu, nx_u, nz_u) = naca0012_surface_point_and_normal(0.3, 1.0, 1.0, 0.0, 0.0, 0.0);
        let (_, zl, nx_l, nz_l) = naca0012_surface_point_and_normal(0.3, -1.0, 1.0, 0.0, 0.0, 0.0);
        assert!((zu + zl).abs() < 1.0e-12 && zu > 0.05);
        assert!((nx_u.hypot(nz_u) - 1.0).abs() < 1.0e-12 && nz_u > 0.9);
        assert!((nx_l.hypot(nz_l) - 1.0).abs() < 1.0e-12 && nz_l < -0.9);
    }

    #[test]
    fn parse_kcs_u_prop_efd_valid_and_truncated() {
        let tmp = std::env::temp_dir().join(format!(
            "lam_kcs_efd_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let ok_p = tmp.join("ok.dat");
        std::fs::write(
            &ok_p,
            "ZONE T=\"EFD\" Nodes=2\nDT=(SINGLE)\n0.01 -0.02 0.85 0.01 -0.02\n0.02 -0.01 0.90 0.00 -0.01\n",
        )
        .unwrap();
        let pts = parse_kcs_u_prop_efd(&ok_p).unwrap();
        assert_eq!(pts.len(), 2);
        assert!((pts[0][2] - 0.85).abs() < 1.0e-12);

        let trunc_p = tmp.join("trunc.dat");
        std::fs::write(
            &trunc_p,
            "ZONE T=\"EFD\" Nodes=3\nDT=(SINGLE)\n0.01 -0.02 0.85 0.01 -0.02\n0.02 -0.01 NaN 0.00 -0.01\n",
        )
        .unwrap();
        assert!(parse_kcs_u_prop_efd(&trunc_p).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
