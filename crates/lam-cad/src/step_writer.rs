//! Pure-Rust ISO 10303-21 AP214 (`AUTOMOTIVE_DESIGN`) NURBS B-Rep STEP writer and topological auditor.
//!
//! Exports watertight multi-solid clamped B-spline B-Rep assemblies (`MANIFOLD_SOLID_BREP` in mm)
//! with zero external CAD dependencies and audits syntax, entity references, opposite `.T./.F.`
//! edge orientation pairing, and Euler characteristic `chi = V - E + F = 2` on every solid.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

/// Clamped tensor-product B-spline surface control net (`nu * nv` points in row-major `(i, j)` order).
#[derive(Clone, Debug)]
pub struct BsplineSurfaceData {
    pub ctrl: Vec<[f64; 3]>,
    pub nu: usize,
    pub nv: usize,
    pub deg_u: usize,
    pub deg_v: usize,
    pub u_mults: Vec<usize>,
    pub u_dist: Vec<f64>,
    pub u_knots: Vec<f64>,
    pub v_mults: Vec<usize>,
    pub v_dist: Vec<f64>,
    pub v_knots: Vec<f64>,
}

/// Evaluates all `n_ctrl` clamped B-spline basis functions of degree `p` at parameter `t` (Cox-de Boor).
/// Returns zeros if `knots.len() < n_ctrl + p + 1` or `n_ctrl == 0`.
pub fn bspline_basis_row(t: f64, p: usize, knots: &[f64], n_ctrl: usize) -> Vec<f64> {
    let mut n = vec![0.0; n_ctrl];
    if n_ctrl == 0 || knots.len() < n_ctrl + p + 1 || !t.is_finite() {
        return n;
    }
    if t >= knots[knots.len() - 1] {
        n[n_ctrl - 1] = 1.0;
        return n;
    }
    if t <= knots[0] {
        n[0] = 1.0;
        return n;
    }
    for i in 0..n_ctrl {
        if knots[i] <= t && t < knots[i + 1] {
            n[i] = 1.0;
            break;
        }
    }
    for d in 1..=p {
        let mut next = vec![0.0; n_ctrl];
        for i in 0..n_ctrl {
            let den1 = knots[i + d] - knots[i];
            let den2 = knots[i + d + 1] - knots[i + 1];
            let mut v = 0.0;
            if den1 > 1.0e-15 && n[i] != 0.0 {
                v += ((t - knots[i]) / den1) * n[i];
            }
            if den2 > 1.0e-15 && i + 1 < n_ctrl && n[i + 1] != 0.0 {
                v += ((knots[i + d + 1] - t) / den2) * n[i + 1];
            }
            next[i] = v;
        }
        n = next;
    }
    n
}

/// Builds a clamped knot vector by averaging interior parameters (Piegl & Tiller Eq. 9.8).
pub fn make_clamped_knots(params: &[f64], degree: usize) -> Result<(Vec<f64>, Vec<usize>, Vec<f64>), String> {
    let n = params.len();
    if n < 2 {
        return Err(format!("make_clamped_knots requires at least 2 parameters, got {n}"));
    }
    if degree == 0 {
        return Err("make_clamped_knots requires degree >= 1".to_string());
    }
    if !params.iter().all(|v| v.is_finite()) {
        return Err("make_clamped_knots parameters must be finite".to_string());
    }
    for w in params.windows(2) {
        if w[1] < w[0] {
            return Err(format!("make_clamped_knots parameters must be non-decreasing ({} > {})", w[0], w[1]));
        }
    }
    let p = degree.min(n - 1);
    let m_int = n.saturating_sub(p + 1);
    let mut distinct = Vec::with_capacity(m_int + 2);
    let mut mults = Vec::with_capacity(m_int + 2);
    distinct.push(params[0]);
    mults.push(p + 1);
    for j in 1..=m_int {
        let avg = params[j..(j + p)].iter().sum::<f64>() / (p as f64);
        distinct.push(avg);
        mults.push(1);
    }
    distinct.push(params[n - 1]);
    mults.push(p + 1);

    let mut full = Vec::with_capacity(n + p + 1);
    for (&kv, &mu) in distinct.iter().zip(mults.iter()) {
        for _ in 0..mu {
            full.push(kv);
        }
    }
    Ok((full, mults, distinct))
}

/// Converts a full clamped knot vector `[a,...,a, ..., b,...,b]` into STEP `(mults, distinct)`.
pub fn knots_to_mults_dist(knots: &[f64], deg: usize) -> Result<(Vec<usize>, Vec<f64>), String> {
    if deg == 0 {
        return Err("knots_to_mults_dist requires deg >= 1".to_string());
    }
    if knots.len() < 2 * deg + 2 {
        return Err(format!(
            "clamped knot vector too short ({}) for degree {deg}",
            knots.len()
        ));
    }
    if !knots.iter().all(|v| v.is_finite()) {
        return Err("knot vector contains non-finite values".to_string());
    }
    for w in knots.windows(2) {
        if w[1] < w[0] - 1.0e-15 {
            return Err(format!(
                "knot vector must be non-decreasing ({} > {})",
                w[0], w[1]
            ));
        }
    }
    let k0 = knots[0];
    let kn = knots[knots.len() - 1];
    for &k in &knots[..=deg] {
        if (k - k0).abs() > 1.0e-12 {
            return Err(format!("knot vector is not clamped at start ({k} != {k0})"));
        }
    }
    for &k in &knots[(knots.len() - deg - 1)..] {
        if (k - kn).abs() > 1.0e-12 {
            return Err(format!("knot vector is not clamped at end ({k} != {kn})"));
        }
    }
    let mut dist: Vec<f64> = Vec::new();
    let mut mults: Vec<usize> = Vec::new();
    for &kv in knots {
        if let Some(&last) = dist.last()
            && (kv - last).abs() <= 1.0e-12
        {
            *mults.last_mut().unwrap() += 1;
        } else {
            dist.push(kv);
            mults.push(1);
        }
    }
    if mults.len() < 2 {
        return Err("knot vector must have at least 2 distinct knots".to_string());
    }
    Ok((mults, dist))
}

fn solve_dense_multi_rhs(a_in: &[f64], b_in: &[f64], n: usize, nrhs: usize) -> Result<Vec<f64>, String> {
    if a_in.len() != n * n || b_in.len() != n * nrhs {
        return Err("solve_dense_multi_rhs dimension mismatch".to_string());
    }
    if !a_in.iter().all(|v| v.is_finite()) || !b_in.iter().all(|v| v.is_finite()) {
        return Err("solve_dense_multi_rhs received non-finite matrix/RHS entries".to_string());
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..n {
        let mut piv = col;
        let mut max_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_abs {
                max_abs = v;
                piv = row;
            }
        }
        if !max_abs.is_finite() || max_abs < 1.0e-15 {
            return Err(format!(
                "singular B-spline interpolation matrix at column {col}/{n} (pivot={max_abs:e})"
            ));
        }
        if piv != col {
            for k in col..n {
                a.swap(col * n + k, piv * n + k);
            }
            for r in 0..nrhs {
                b.swap(col * nrhs + r, piv * nrhs + r);
            }
        }
        let inv_diag = 1.0 / a[col * n + col];
        for row in (col + 1)..n {
            let f = a[row * n + col] * inv_diag;
            if f != 0.0 {
                for k in (col + 1)..n {
                    a[row * n + k] -= f * a[col * n + k];
                }
                for r in 0..nrhs {
                    b[row * nrhs + r] -= f * b[col * nrhs + r];
                }
            }
        }
    }
    let mut x = vec![0.0; n * nrhs];
    for row in (0..n).rev() {
        let inv_diag = 1.0 / a[row * n + row];
        for r in 0..nrhs {
            let mut sum = b[row * nrhs + r];
            for k in (row + 1)..n {
                sum -= a[row * n + k] * x[k * nrhs + r];
            }
            let val = sum * inv_diag;
            if !val.is_finite() {
                return Err("non-finite solution in B-spline linear solve".to_string());
            }
            x[row * nrhs + r] = val;
        }
    }
    Ok(x)
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn check_finite_pts(pts: &[[f64; 3]], ctx: &str) -> Result<(), String> {
    for (idx, p) in pts.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return Err(format!("{ctx}: non-finite coordinate at index {idx}: {p:?}"));
        }
    }
    Ok(())
}

/// Exact tensor-product clamped B-spline surface interpolation of a `nu x nv` 3D point grid.
pub fn fit_bspline_surface(
    grid: &[[f64; 3]],
    nu: usize,
    nv: usize,
    deg_u: usize,
    deg_v: usize,
    u_params: Option<&[f64]>,
    v_params: Option<&[f64]>,
) -> Result<BsplineSurfaceData, String> {
    if grid.len() != nu * nv || nu < 2 || nv < 2 {
        return Err(format!(
            "invalid grid size {} for {nu}x{nv} B-spline surface",
            grid.len()
        ));
    }
    check_finite_pts(grid, "fit_bspline_surface")?;
    let pu = deg_u.min(nu - 1);
    let pv = deg_v.min(nv - 1);
    if pu == 0 || pv == 0 {
        return Err("fit_bspline_surface requires deg_u >= 1 and deg_v >= 1".to_string());
    }

    let u_p: Vec<f64> = match u_params {
        Some(p) => {
            if p.len() != nu {
                return Err(format!("u_params length {} != nu ({nu})", p.len()));
            }
            p.to_vec()
        }
        None => {
            let mut acc = vec![0.0; nu];
            for j in 0..nv {
                let mut cum = vec![0.0; nu];
                for i in 1..nu {
                    cum[i] = cum[i - 1] + dist3(grid[i * nv + j], grid[(i - 1) * nv + j]);
                }
                let tot = cum[nu - 1];
                for i in 0..nu {
                    acc[i] += if tot > 1.0e-12 {
                        cum[i] / tot
                    } else {
                        (i as f64) / ((nu - 1) as f64)
                    };
                }
            }
            for v in &mut acc {
                *v /= nv as f64;
            }
            acc[0] = 0.0;
            acc[nu - 1] = 1.0;
            acc
        }
    };

    let v_p: Vec<f64> = match v_params {
        Some(p) => {
            if p.len() != nv {
                return Err(format!("v_params length {} != nv ({nv})", p.len()));
            }
            p.to_vec()
        }
        None => {
            let mut acc = vec![0.0; nv];
            for i in 0..nu {
                let mut cum = vec![0.0; nv];
                for j in 1..nv {
                    cum[j] = cum[j - 1] + dist3(grid[i * nv + j], grid[i * nv + (j - 1)]);
                }
                let tot = cum[nv - 1];
                for j in 0..nv {
                    acc[j] += if tot > 1.0e-12 {
                        cum[j] / tot
                    } else {
                        (j as f64) / ((nv - 1) as f64)
                    };
                }
            }
            for v in &mut acc {
                *v /= nu as f64;
            }
            acc[0] = 0.0;
            acc[nv - 1] = 1.0;
            acc
        }
    };

    let (u_knots, u_mults, u_dist) = make_clamped_knots(&u_p, pu)?;
    let (v_knots, v_mults, v_dist) = make_clamped_knots(&v_p, pv)?;

    let mut bu = vec![0.0; nu * nu];
    for (r, &t) in u_p.iter().enumerate() {
        let row = bspline_basis_row(t, pu, &u_knots, nu);
        bu[r * nu..(r + 1) * nu].copy_from_slice(&row);
    }
    let mut bv = vec![0.0; nv * nv];
    for (r, &t) in v_p.iter().enumerate() {
        let row = bspline_basis_row(t, pv, &v_knots, nv);
        bv[r * nv..(r + 1) * nv].copy_from_slice(&row);
    }

    let mut ctrl = vec![[0.0; 3]; nu * nv];
    for k in 0..3 {
        let mut rhs_u = vec![0.0; nu * nv];
        for i in 0..nu {
            for j in 0..nv {
                rhs_u[i * nv + j] = grid[i * nv + j][k];
            }
        }
        let tmp = solve_dense_multi_rhs(&bu, &rhs_u, nu, nv)?;
        let mut rhs_v = vec![0.0; nv * nu];
        for j in 0..nv {
            for i in 0..nu {
                rhs_v[j * nu + i] = tmp[i * nv + j];
            }
        }
        let sol_v = solve_dense_multi_rhs(&bv, &rhs_v, nv, nu)?;
        for i in 0..nu {
            for j in 0..nv {
                ctrl[i * nv + j][k] = sol_v[j * nu + i];
            }
        }
    }

    Ok(BsplineSurfaceData {
        ctrl,
        nu,
        nv,
        deg_u: pu,
        deg_v: pv,
        u_mults,
        u_dist,
        u_knots,
        v_mults,
        v_dist,
        v_knots,
    })
}

/// Evaluates a clamped tensor-product B-spline surface at `(u, v)`.
pub fn eval_bspline_surface(surf: &BsplineSurfaceData, u: f64, v: f64) -> [f64; 3] {
    let bu = bspline_basis_row(u, surf.deg_u, &surf.u_knots, surf.nu);
    let bv = bspline_basis_row(v, surf.deg_v, &surf.v_knots, surf.nv);
    let mut out = [0.0; 3];
    for i in 0..surf.nu {
        let bi = bu[i];
        if bi == 0.0 {
            continue;
        }
        for j in 0..surf.nv {
            let w = bi * bv[j];
            if w != 0.0 {
                let p = surf.ctrl[i * surf.nv + j];
                out[0] += w * p[0];
                out[1] += w * p[1];
                out[2] += w * p[2];
            }
        }
    }
    out
}

/// Escapes an ASCII STEP string literal (ISO 10303-21: `'` -> `''`, `\` -> `\\`, strip CR/LF).
fn escape_step_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\'' => out.push_str("''"),
            '\\' => out.push_str("\\\\"),
            '\r' | '\n' => out.push(' '),
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
            _ => out.push('_'),
        }
    }
    out
}

fn fmt_step_float(v: f64) -> Result<String, String> {
    if !v.is_finite() {
        return Err(format!("cannot format non-finite STEP float: {v}"));
    }
    let v = if v.abs() < 1.0e-14 { 0.0 } else { v };
    let s = if v == 0.0 {
        "0.".to_string()
    } else if v.abs() >= 1.0e-4 && v.abs() < 1.0e10 {
        format!("{v:.10}").trim_end_matches('0').to_string()
    } else {
        format!("{v:.9E}")
    };
    if !s.contains('.') && !s.contains('E') && !s.contains('e') {
        Ok(format!("{s}."))
    } else {
        Ok(s)
    }
}

/// Standards-compliant ISO 10303-21 AP214 (`AUTOMOTIVE_DESIGN`) NURBS B-Rep STEP writer (mm).
pub struct StepAp214Writer {
    name: String,
    description: String,
    product_description: String,
    next_id: usize,
    lines: Vec<String>,
}

impl StepAp214Writer {
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        product_description: impl Into<String>,
    ) -> Self {
        Self {
            name: escape_step_str(&name.into()),
            description: escape_step_str(&description.into()),
            product_description: escape_step_str(&product_description.into()),
            next_id: 1,
            lines: Vec::new(),
        }
    }

    pub fn add(&mut self, entity: &str) -> usize {
        let eid = self.next_id;
        self.next_id += 1;
        self.lines.push(format!("#{eid}={entity};"));
        eid
    }

    pub fn point(&mut self, xyz: [f64; 3], label: &str) -> Result<usize, String> {
        let lbl = escape_step_str(label);
        let s = format!(
            "CARTESIAN_POINT('{lbl}',({},{},{}))",
            fmt_step_float(xyz[0])?,
            fmt_step_float(xyz[1])?,
            fmt_step_float(xyz[2])?
        );
        Ok(self.add(&s))
    }

    pub fn direction(&mut self, d: [f64; 3], label: &str) -> Result<usize, String> {
        let lbl = escape_step_str(label);
        let s = format!(
            "DIRECTION('{lbl}',({},{},{}))",
            fmt_step_float(d[0])?,
            fmt_step_float(d[1])?,
            fmt_step_float(d[2])?
        );
        Ok(self.add(&s))
    }

    pub fn axis2(&mut self, origin: [f64; 3], z_dir: [f64; 3], x_dir: [f64; 3], label: &str) -> Result<usize, String> {
        let lbl = escape_step_str(label);
        let p = self.point(origin, label)?;
        let dz = self.direction(z_dir, "")?;
        let dx = self.direction(x_dir, "")?;
        let s = format!("AXIS2_PLACEMENT_3D('{lbl}',#{p},#{dz},#{dx})");
        Ok(self.add(&s))
    }

    pub fn vertex(&mut self, xyz: [f64; 3], label: &str) -> Result<usize, String> {
        let lbl = escape_step_str(label);
        let p = self.point(xyz, label)?;
        let s = format!("VERTEX_POINT('{lbl}',#{p})");
        Ok(self.add(&s))
    }

    pub fn bspline_curve(
        &mut self,
        ctrl: &[[f64; 3]],
        deg: usize,
        mults: &[usize],
        dist: &[f64],
        label: &str,
    ) -> Result<usize, String> {
        let lbl = escape_step_str(label);
        let mut pids = Vec::with_capacity(ctrl.len());
        for &p in ctrl {
            pids.push(format!("#{}", self.point(p, "")?));
        }
        let m_s: Vec<String> = mults.iter().map(|m| m.to_string()).collect();
        let mut k_s = Vec::with_capacity(dist.len());
        for &k in dist {
            k_s.push(fmt_step_float(k)?);
        }
        let s = format!(
            "B_SPLINE_CURVE_WITH_KNOTS('{lbl}',{deg},({}),.UNSPECIFIED.,.F.,.F.,({}),({}),.UNSPECIFIED.)",
            pids.join(","),
            m_s.join(","),
            k_s.join(",")
        );
        Ok(self.add(&s))
    }

    pub fn bspline_surface(&mut self, surf: &BsplineSurfaceData, label: &str) -> Result<usize, String> {
        let lbl = escape_step_str(label);
        let mut rows = Vec::with_capacity(surf.nu);
        for i in 0..surf.nu {
            let mut row_ids = Vec::with_capacity(surf.nv);
            for j in 0..surf.nv {
                row_ids.push(format!("#{}", self.point(surf.ctrl[i * surf.nv + j], "")?));
            }
            rows.push(format!("({})", row_ids.join(",")));
        }
        let um_s: Vec<String> = surf.u_mults.iter().map(|m| m.to_string()).collect();
        let vm_s: Vec<String> = surf.v_mults.iter().map(|m| m.to_string()).collect();
        let mut uk_s = Vec::with_capacity(surf.u_dist.len());
        for &k in &surf.u_dist {
            uk_s.push(fmt_step_float(k)?);
        }
        let mut vk_s = Vec::with_capacity(surf.v_dist.len());
        for &k in &surf.v_dist {
            vk_s.push(fmt_step_float(k)?);
        }
        let s = format!(
            "B_SPLINE_SURFACE_WITH_KNOTS('{lbl}',{},{},({}),.UNSPECIFIED.,.F.,.F.,.F.,({}),({}),({}),({}),.UNSPECIFIED.)",
            surf.deg_u,
            surf.deg_v,
            rows.join(","),
            um_s.join(","),
            vm_s.join(","),
            uk_s.join(","),
            vk_s.join(",")
        );
        Ok(self.add(&s))
    }

    pub fn edge_curve(&mut self, v_start: usize, v_end: usize, curve_id: usize, label: &str) -> usize {
        let lbl = escape_step_str(label);
        let s = format!("EDGE_CURVE('{lbl}',#{v_start},#{v_end},#{curve_id},.T.)");
        self.add(&s)
    }

    pub fn advanced_face(
        &mut self,
        surf_id: usize,
        oriented_edges: &[(usize, bool)],
        same_sense: bool,
        label: &str,
    ) -> usize {
        let lbl = escape_step_str(label);
        let oe_ids: Vec<String> = oriented_edges
            .iter()
            .map(|&(eid, orient)| {
                let oe = self.add(&format!(
                    "ORIENTED_EDGE('',*,*,#{eid},{})",
                    if orient { ".T." } else { ".F." }
                ));
                format!("#{oe}")
            })
            .collect();
        let loop_id = self.add(&format!("EDGE_LOOP('',({}))", oe_ids.join(",")));
        let bound_id = self.add(&format!("FACE_OUTER_BOUND('',#{loop_id},.T.)"));
        self.add(&format!(
            "ADVANCED_FACE('{lbl}',(#{bound_id}),#{surf_id},{})",
            if same_sense { ".T." } else { ".F." }
        ))
    }

    /// Emits an exact solved variational bicubic B-spline hull (`ctrl_m` in metres, `nv * nu`
    /// row-major `(j, m)`) as a closed, orientable 3-face `MANIFOLD_SOLID_BREP` in mm
    /// (`V = 4, E = 5, F = 3, chi = 2`). Returns `(solid_id, max_seam_dev_mm)`.
    pub fn add_exact_vbs_hull_solid(
        &mut self,
        ctrl_m: &[[f64; 3]],
        u_knots: &[f64],
        v_knots: &[f64],
        nu: usize,
        nv: usize,
        name: &str,
    ) -> Result<(usize, f64), String> {
        if ctrl_m.len() != nu * nv || nu < 4 || nv < 4 {
            return Err(format!(
                "invalid VBS control net len {} for {nu}x{nv}",
                ctrl_m.len()
            ));
        }
        if u_knots.len() != nu + 4 {
            return Err(format!(
                "VBS u_knots length {} != nu + 4 ({})",
                u_knots.len(),
                nu + 4
            ));
        }
        if v_knots.len() != nv + 4 {
            return Err(format!(
                "VBS v_knots length {} != nv + 4 ({})",
                v_knots.len(),
                nv + 4
            ));
        }
        check_finite_pts(ctrl_m, "add_exact_vbs_hull_solid")?;
        let safe_name = escape_step_str(name);

        let mut p_jm = vec![[0.0; 3]; nv * nu];
        for j in 0..nv {
            for m in 0..nu {
                let mut p = ctrl_m[j * nu + m];
                p = [p[0] * 1000.0, p[1] * 1000.0, p[2] * 1000.0];
                if j == 0 || m == 0 || m + 1 == nu {
                    p[1] = 0.0;
                }
                p_jm[j * nu + m] = p;
            }
        }
        let mut p_port_mj = vec![[0.0; 3]; nu * nv];
        for m in 0..nu {
            for j in 0..nv {
                let mut p = p_jm[j * nu + m];
                p[1] = -p[1];
                if j == 0 || m == 0 || m + 1 == nu {
                    p[1] = 0.0;
                }
                p_port_mj[m * nv + j] = p;
            }
        }

        let (u_mults, u_dist) = knots_to_mults_dist(u_knots, 3)?;
        let (v_mults, v_dist) = knots_to_mults_dist(v_knots, 3)?;

        let s_stbd = BsplineSurfaceData {
            ctrl: p_jm.clone(),
            nu: nv,
            nv: nu,
            deg_u: 3,
            deg_v: 3,
            u_mults: v_mults.clone(),
            u_dist: v_dist.clone(),
            u_knots: v_knots.to_vec(),
            v_mults: u_mults.clone(),
            v_dist: u_dist.clone(),
            v_knots: u_knots.to_vec(),
        };
        let s_port = BsplineSurfaceData {
            ctrl: p_port_mj.clone(),
            nu,
            nv,
            deg_u: 3,
            deg_v: 3,
            u_mults: u_mults.clone(),
            u_dist: u_dist.clone(),
            u_knots: u_knots.to_vec(),
            v_mults: v_mults.clone(),
            v_dist: v_dist.clone(),
            v_knots: v_knots.to_vec(),
        };
        let mut deck_ctrl = vec![[0.0; 3]; nu * 2];
        for m in 0..nu {
            deck_ctrl[m * 2] = p_port_mj[m * nv + (nv - 1)];
            deck_ctrl[m * 2 + 1] = p_jm[(nv - 1) * nu + m];
        }
        let s_deck = BsplineSurfaceData {
            ctrl: deck_ctrl,
            nu,
            nv: 2,
            deg_u: 3,
            deg_v: 1,
            u_mults: u_mults.clone(),
            u_dist: u_dist.clone(),
            u_knots: u_knots.to_vec(),
            v_mults: vec![2, 2],
            v_dist: vec![0.0, 1.0],
            v_knots: vec![0.0, 0.0, 1.0, 1.0],
        };

        let u0 = u_knots[0];
        let u1 = u_knots[u_knots.len() - 1];
        let v0 = v_knots[0];
        let v1 = v_knots[v_knots.len() - 1];
        let mut max_dev = 0.0f64;
        for k in 0..=16 {
            let s = (k as f64) / 16.0;
            let tu = u0 + (u1 - u0) * s;
            let tv = v0 + (v1 - v0) * s;
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_stbd, tv, u0),
                eval_bspline_surface(&s_port, u0, tv),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_stbd, tv, u1),
                eval_bspline_surface(&s_port, u1, tv),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_stbd, v0, tu),
                eval_bspline_surface(&s_port, tu, v0),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_stbd, v1, tu),
                eval_bspline_surface(&s_deck, tu, 1.0),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_port, tu, v1),
                eval_bspline_surface(&s_deck, tu, 0.0),
            ));
        }
        if !max_dev.is_finite() || max_dev >= 1.0e-11 {
            return Err(format!(
                "exact VBS hull NURBS seam gap {max_dev:e} mm >= 1e-11 mm"
            ));
        }

        let v_sk = self.vertex(p_jm[0], &format!("{safe_name}_stern_keel"))?;
        let v_bk = self.vertex(p_jm[nu - 1], &format!("{safe_name}_bow_keel"))?;
        let v_sd = self.vertex(p_jm[(nv - 1) * nu], &format!("{safe_name}_stern_deck"))?;
        let v_bd = self.vertex(p_jm[(nv - 1) * nu + (nu - 1)], &format!("{safe_name}_bow_deck"))?;

        let c_stern_pts: Vec<[f64; 3]> = (0..nv).map(|j| p_jm[j * nu]).collect();
        let c_bow_pts: Vec<[f64; 3]> = (0..nv).map(|j| p_jm[j * nu + (nu - 1)]).collect();
        let c_keel_pts: Vec<[f64; 3]> = (0..nu).map(|m| p_jm[m]).collect();
        let c_sheer_s_pts: Vec<[f64; 3]> = (0..nu).map(|m| p_jm[(nv - 1) * nu + m]).collect();
        let c_sheer_p_pts: Vec<[f64; 3]> = (0..nu).map(|m| p_port_mj[m * nv + (nv - 1)]).collect();

        let c_stern = self.bspline_curve(&c_stern_pts, 3, &v_mults, &v_dist, &format!("{safe_name}_c_stern"))?;
        let c_bow = self.bspline_curve(&c_bow_pts, 3, &v_mults, &v_dist, &format!("{safe_name}_c_bow"))?;
        let c_keel = self.bspline_curve(&c_keel_pts, 3, &u_mults, &u_dist, &format!("{safe_name}_c_keel"))?;
        let c_sheer_s = self.bspline_curve(&c_sheer_s_pts, 3, &u_mults, &u_dist, &format!("{safe_name}_c_sheer_stbd"))?;
        let c_sheer_p = self.bspline_curve(&c_sheer_p_pts, 3, &u_mults, &u_dist, &format!("{safe_name}_c_sheer_port"))?;

        let e_stern = self.edge_curve(v_sk, v_sd, c_stern, &format!("{safe_name}_e_stern"));
        let e_bow = self.edge_curve(v_bk, v_bd, c_bow, &format!("{safe_name}_e_bow"));
        let e_keel = self.edge_curve(v_sk, v_bk, c_keel, &format!("{safe_name}_e_keel"));
        let e_sheer_s = self.edge_curve(v_sd, v_bd, c_sheer_s, &format!("{safe_name}_e_sheer_stbd"));
        let e_sheer_p = self.edge_curve(v_sd, v_bd, c_sheer_p, &format!("{safe_name}_e_sheer_port"));

        let id_stbd = self.bspline_surface(&s_stbd, &format!("{safe_name}_surf_starboard"))?;
        let id_port = self.bspline_surface(&s_port, &format!("{safe_name}_surf_port"))?;
        let id_deck = self.bspline_surface(&s_deck, &format!("{safe_name}_surf_deck"))?;

        let f_stbd = self.advanced_face(
            id_stbd,
            &[(e_stern, true), (e_sheer_s, true), (e_bow, false), (e_keel, false)],
            true,
            &format!("{safe_name}_starboard"),
        );
        let f_port = self.advanced_face(
            id_port,
            &[(e_keel, true), (e_bow, true), (e_sheer_p, false), (e_stern, false)],
            true,
            &format!("{safe_name}_port"),
        );
        let f_deck = self.advanced_face(
            id_deck,
            &[(e_sheer_p, true), (e_sheer_s, false)],
            true,
            &format!("{safe_name}_deck"),
        );

        let shell = self.add(&format!(
            "CLOSED_SHELL('{safe_name}_shell',(#{f_stbd},#{f_port},#{f_deck}))"
        ));
        let solid = self.add(&format!("MANIFOLD_SOLID_BREP('{safe_name}',#{shell})"));
        Ok((solid, max_dev))
    }

    /// Emits a closed, orientable 5-face `MANIFOLD_SOLID_BREP` foil/strut/blade solid in mm
    /// (`V = 6, E = 9, F = 5, chi = 2`) from `nu x nv` suction and pressure point grids.
    pub fn add_blade_solid(
        &mut self,
        suc: &[[f64; 3]],
        prs: &[[f64; 3]],
        nu: usize,
        nv: usize,
        name: &str,
    ) -> Result<(usize, f64), String> {
        if suc.len() != nu * nv || prs.len() != nu * nv || nu < 4 || nv < 4 {
            return Err(format!(
                "invalid blade grids ({}, {}) for {nu}x{nv}",
                suc.len(),
                prs.len()
            ));
        }
        check_finite_pts(suc, "add_blade_solid(suc)")?;
        check_finite_pts(prs, "add_blade_solid(prs)")?;
        let safe_name = escape_step_str(name);

        let mut u_acc = vec![0.0; nu];
        for g in [suc, prs] {
            for j in 0..nv {
                let mut cum = vec![0.0; nu];
                for i in 1..nu {
                    cum[i] = cum[i - 1] + dist3(g[i * nv + j], g[(i - 1) * nv + j]);
                }
                let tot = cum[nu - 1].max(1.0e-12);
                for i in 0..nu {
                    u_acc[i] += cum[i] / tot;
                }
            }
        }
        let mut u_shared: Vec<f64> = u_acc.iter().map(|&v| v / (2.0 * nv as f64)).collect();
        u_shared[0] = 0.0;
        u_shared[nu - 1] = 1.0;
        let mut u_rev: Vec<f64> = u_shared.iter().rev().map(|&u| 1.0 - u).collect();
        u_rev[0] = 0.0;
        u_rev[nu - 1] = 1.0;

        let mut v_acc = vec![0.0; nv];
        for g in [suc, prs] {
            for i in 0..nu {
                let mut cum = vec![0.0; nv];
                for j in 1..nv {
                    cum[j] = cum[j - 1] + dist3(g[i * nv + j], g[i * nv + (j - 1)]);
                }
                let tot = cum[nv - 1].max(1.0e-12);
                for j in 0..nv {
                    v_acc[j] += cum[j] / tot;
                }
            }
        }
        let mut v_shared: Vec<f64> = v_acc.iter().map(|&v| v / (2.0 * nu as f64)).collect();
        v_shared[0] = 0.0;
        v_shared[nv - 1] = 1.0;
        let lin2 = [0.0, 1.0];

        let mut prs_rev = vec![[0.0; 3]; nu * nv];
        for i in 0..nu {
            for j in 0..nv {
                prs_rev[i * nv + j] = prs[(nu - 1 - i) * nv + j];
            }
        }
        let mut te_grid = vec![[0.0; 3]; 2 * nv];
        for j in 0..nv {
            te_grid[j] = suc[(nu - 1) * nv + j];
            te_grid[nv + j] = prs[(nu - 1) * nv + j];
        }
        let mut tip_grid = vec![[0.0; 3]; nu * 2];
        let mut root_grid = vec![[0.0; 3]; nu * 2];
        for i in 0..nu {
            tip_grid[i * 2] = suc[i * nv + (nv - 1)];
            tip_grid[i * 2 + 1] = prs[i * nv + (nv - 1)];
            root_grid[i * 2] = prs[i * nv];
            root_grid[i * 2 + 1] = suc[i * nv];
        }

        let s_suc = fit_bspline_surface(suc, nu, nv, 3, 3, Some(&u_shared), Some(&v_shared))?;
        let s_prs = fit_bspline_surface(&prs_rev, nu, nv, 3, 3, Some(&u_rev), Some(&v_shared))?;
        let s_te = fit_bspline_surface(&te_grid, 2, nv, 1, 3, Some(&lin2), Some(&v_shared))?;
        let s_tip = fit_bspline_surface(&tip_grid, nu, 2, 3, 1, Some(&u_shared), Some(&lin2))?;
        let s_root = fit_bspline_surface(&root_grid, nu, 2, 3, 1, Some(&u_shared), Some(&lin2))?;

        let mut max_dev = 0.0f64;
        for k in 0..=16 {
            let t = (k as f64) / 16.0;
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_suc, 0.0, t),
                eval_bspline_surface(&s_prs, 1.0, t),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_suc, 1.0, t),
                eval_bspline_surface(&s_te, 0.0, t),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_prs, 0.0, t),
                eval_bspline_surface(&s_te, 1.0, t),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_suc, t, 1.0),
                eval_bspline_surface(&s_tip, t, 0.0),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_prs, 1.0 - t, 1.0),
                eval_bspline_surface(&s_tip, t, 1.0),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_suc, t, 0.0),
                eval_bspline_surface(&s_root, t, 1.0),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_prs, 1.0 - t, 0.0),
                eval_bspline_surface(&s_root, t, 0.0),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_te, t, 1.0),
                eval_bspline_surface(&s_tip, 1.0, t),
            ));
            max_dev = max_dev.max(dist3(
                eval_bspline_surface(&s_te, t, 0.0),
                eval_bspline_surface(&s_root, 1.0, 1.0 - t),
            ));
        }
        if !max_dev.is_finite() || max_dev >= 1.0e-10 {
            return Err(format!(
                "B-spline blade surface sewing gap {max_dev:e} mm >= 1e-10 mm on {safe_name}"
            ));
        }

        let v0 = self.vertex(suc[0], &format!("{safe_name}_root_le"))?;
        let v1 = self.vertex(suc[(nu - 1) * nv], &format!("{safe_name}_root_te_s"))?;
        let v2 = self.vertex(prs[(nu - 1) * nv], &format!("{safe_name}_root_te_p"))?;
        let v3 = self.vertex(suc[nv - 1], &format!("{safe_name}_tip_le"))?;
        let v4 = self.vertex(suc[(nu - 1) * nv + (nv - 1)], &format!("{safe_name}_tip_te_s"))?;
        let v5 = self.vertex(prs[(nu - 1) * nv + (nv - 1)], &format!("{safe_name}_tip_te_p"))?;

        let row = |s: &BsplineSurfaceData, i: usize| -> Vec<[f64; 3]> {
            (0..s.nv).map(|j| s.ctrl[i * s.nv + j]).collect()
        };
        let col = |s: &BsplineSurfaceData, j: usize| -> Vec<[f64; 3]> {
            (0..s.nu).map(|i| s.ctrl[i * s.nv + j]).collect()
        };

        let c_le = self.bspline_curve(&row(&s_suc, 0), s_suc.deg_v, &s_suc.v_mults, &s_suc.v_dist, &format!("{safe_name}_c_le"))?;
        let c_te_s = self.bspline_curve(&row(&s_suc, nu - 1), s_suc.deg_v, &s_suc.v_mults, &s_suc.v_dist, &format!("{safe_name}_c_te_s"))?;
        let c_te_p = self.bspline_curve(&row(&s_prs, 0), s_prs.deg_v, &s_prs.v_mults, &s_prs.v_dist, &format!("{safe_name}_c_te_p"))?;
        let c_root_s = self.bspline_curve(&col(&s_suc, 0), s_suc.deg_u, &s_suc.u_mults, &s_suc.u_dist, &format!("{safe_name}_c_root_s"))?;
        let c_root_te = self.bspline_curve(&col(&s_te, 0), s_te.deg_u, &s_te.u_mults, &s_te.u_dist, &format!("{safe_name}_c_root_te"))?;
        let c_root_p = self.bspline_curve(&col(&s_prs, 0), s_prs.deg_u, &s_prs.u_mults, &s_prs.u_dist, &format!("{safe_name}_c_root_p"))?;
        let c_tip_s = self.bspline_curve(&col(&s_suc, nv - 1), s_suc.deg_u, &s_suc.u_mults, &s_suc.u_dist, &format!("{safe_name}_c_tip_s"))?;
        let c_tip_te = self.bspline_curve(&col(&s_te, nv - 1), s_te.deg_u, &s_te.u_mults, &s_te.u_dist, &format!("{safe_name}_c_tip_te"))?;
        let c_tip_p = self.bspline_curve(&col(&s_prs, nv - 1), s_prs.deg_u, &s_prs.u_mults, &s_prs.u_dist, &format!("{safe_name}_c_tip_p"))?;

        let e_le = self.edge_curve(v0, v3, c_le, &format!("{safe_name}_e_le"));
        let e_te_s = self.edge_curve(v1, v4, c_te_s, &format!("{safe_name}_e_te_s"));
        let e_te_p = self.edge_curve(v2, v5, c_te_p, &format!("{safe_name}_e_te_p"));
        let e_root_s = self.edge_curve(v0, v1, c_root_s, &format!("{safe_name}_e_root_s"));
        let e_root_te = self.edge_curve(v1, v2, c_root_te, &format!("{safe_name}_e_root_te"));
        let e_root_p = self.edge_curve(v2, v0, c_root_p, &format!("{safe_name}_e_root_p"));
        let e_tip_s = self.edge_curve(v3, v4, c_tip_s, &format!("{safe_name}_e_tip_s"));
        let e_tip_te = self.edge_curve(v4, v5, c_tip_te, &format!("{safe_name}_e_tip_te"));
        let e_tip_p = self.edge_curve(v5, v3, c_tip_p, &format!("{safe_name}_e_tip_p"));

        let id_suc = self.bspline_surface(&s_suc, &format!("{safe_name}_surf_suction"))?;
        let id_prs = self.bspline_surface(&s_prs, &format!("{safe_name}_surf_pressure"))?;
        let id_te = self.bspline_surface(&s_te, &format!("{safe_name}_surf_te"))?;
        let id_tip = self.bspline_surface(&s_tip, &format!("{safe_name}_surf_tip"))?;
        let id_root = self.bspline_surface(&s_root, &format!("{safe_name}_surf_root"))?;

        let f_suc = self.advanced_face(
            id_suc,
            &[(e_root_s, true), (e_te_s, true), (e_tip_s, false), (e_le, false)],
            true,
            &format!("{safe_name}_suction"),
        );
        let f_te = self.advanced_face(
            id_te,
            &[(e_root_te, true), (e_te_p, true), (e_tip_te, false), (e_te_s, false)],
            true,
            &format!("{safe_name}_te"),
        );
        let f_prs = self.advanced_face(
            id_prs,
            &[(e_root_p, true), (e_le, true), (e_tip_p, false), (e_te_p, false)],
            true,
            &format!("{safe_name}_pressure"),
        );
        let f_tip = self.advanced_face(
            id_tip,
            &[(e_tip_s, true), (e_tip_te, true), (e_tip_p, true)],
            true,
            &format!("{safe_name}_tip"),
        );
        let f_root = self.advanced_face(
            id_root,
            &[(e_root_p, false), (e_root_te, false), (e_root_s, false)],
            true,
            &format!("{safe_name}_root"),
        );

        let shell = self.add(&format!(
            "CLOSED_SHELL('{safe_name}_shell',(#{f_suc},#{f_te},#{f_prs},#{f_tip},#{f_root}))"
        ));
        let solid = self.add(&format!("MANIFOLD_SOLID_BREP('{safe_name}',#{shell})"));
        Ok((solid, max_dev))
    }

    /// Finalizes the AP214 product & representation context and returns the full ASCII STEP file text.
    pub fn finalize_to_string(mut self, solid_ids: &[usize], file_name: &str) -> Result<String, String> {
        let app_ctx = self.add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')");
        self.add(&format!(
            "APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})"
        ));
        let prod_ctx = self.add(&format!("PRODUCT_CONTEXT('',#{app_ctx},'mechanical')"));
        let name = self.name.clone();
        let prod_desc = self.product_description.clone();
        let prod = self.add(&format!(
            "PRODUCT('{name}','{name}','{prod_desc}',(#{prod_ctx}))"
        ));
        self.add(&format!("PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{prod}))"));
        let pdf = self.add(&format!("PRODUCT_DEFINITION_FORMATION('1.0','',#{prod})"));
        let pd_ctx = self.add(&format!(
            "PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')"
        ));
        let pd = self.add(&format!("PRODUCT_DEFINITION('design','',#{pdf},#{pd_ctx})"));
        let pds = self.add(&format!("PRODUCT_DEFINITION_SHAPE('','',#{pd})"));

        let u_len = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))");
        let u_ang = self.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))");
        let u_sol = self.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())");
        let unc = self.add(&format!(
            "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.0E-06),#{u_len},'distance_accuracy_value','confusion accuracy')"
        ));
        let gctx = self.add(&format!(
            "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))\
             GLOBAL_UNIT_ASSIGNED_CONTEXT((#{u_len},#{u_ang},#{u_sol}))\
             REPRESENTATION_CONTEXT('{name}','3D'))"
        ));
        let root_ax = self.axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], "world_origin")?;
        let mut items = Vec::with_capacity(1 + solid_ids.len());
        items.push(format!("#{root_ax}"));
        for &sid in solid_ids {
            items.push(format!("#{sid}"));
        }
        let rep = self.add(&format!(
            "ADVANCED_BREP_SHAPE_REPRESENTATION('{name}',({}),#{gctx})",
            items.join(",")
        ));
        self.add(&format!("SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})"));

        let safe_fname = escape_step_str(file_name);
        let mut out = String::new();
        out.push_str("ISO-10303-21;\nHEADER;\n");
        out.push_str(&format!("FILE_DESCRIPTION(('{}'),'2;1');\n", self.description));
        out.push_str(&format!(
            "FILE_NAME('{safe_fname}','2026-12-25T16:45:00',('Laminate Physics'),('electricshipwrights'),'laminate-step-writer 1.0','laminate-physics','');\n"
        ));
        out.push_str("FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n");
        out.push_str("ENDSEC;\nDATA;\n");
        for ln in &self.lines {
            out.push_str(ln);
            out.push('\n');
        }
        out.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
        Ok(out)
    }

    pub fn finalize_and_write(self, solid_ids: &[usize], out_path: &Path) -> Result<(), String> {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating dir {}: {e}", parent.display()))?;
        }
        let fname = out_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.step");
        let txt = self.finalize_to_string(solid_ids, fname)?;
        fs::write(out_path, txt.as_bytes())
            .map_err(|e| format!("failed writing STEP {}: {e}", out_path.display()))
    }
}

/// Topological audit result for one `MANIFOLD_SOLID_BREP` in a STEP file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepSolidAudit {
    pub solid_id: usize,
    pub vertices: usize,
    pub edges: usize,
    pub faces: usize,
    pub chi: isize,
}

/// Full topological audit report for an ISO 10303-21 AP214 STEP file.
#[derive(Clone, Debug)]
pub struct StepAuditReport {
    pub file_bytes: usize,
    pub n_entities: usize,
    pub n_solids: usize,
    pub solids: Vec<StepSolidAudit>,
}

fn extract_hash_refs(s: &str) -> Vec<usize> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            if in_str && i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                i += 2;
                continue;
            }
            in_str = !in_str;
            i += 1;
            continue;
        }
        if !in_str && bytes[i] == b'#' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end > start
                && let Ok(v) = s[start..end].parse::<usize>()
            {
                out.push(v);
            }
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

fn parse_trailing_step_bool(body: &str, ctx: &str) -> Result<bool, String> {
    let t = body.trim();
    if t.ends_with(",.T.)") {
        Ok(true)
    } else if t.ends_with(",.F.)") {
        Ok(false)
    } else {
        Err(format!("{ctx} missing trailing .T./.F. flag"))
    }
}

/// Extracts the list of `#id` refs inside the first parenthesized list `(#1,#2,...)` of an entity body.
fn extract_first_ref_list(body: &str) -> Option<Vec<usize>> {
    let open = body.find("(#")?;
    let rest = &body[open + 1..];
    let close = rest.find(')')?;
    Some(extract_hash_refs(&rest[..close]))
}

/// Audits ISO 10303-21 syntax, zero duplicate/dangling `#id` refs, exact `.T./.F.` pairing on
/// every `EDGE_CURVE`, and Euler characteristic `chi = V - E + F = 2` on every `MANIFOLD_SOLID_BREP`.
pub fn audit_step_str(txt: &str) -> Result<StepAuditReport, String> {
    let file_bytes = txt.len();
    let norm = txt.replace("\r\n", "\n");
    if !norm.starts_with("ISO-10303-21;\nHEADER;") {
        return Err("missing ISO-10303-21 header".to_string());
    }
    if !norm.trim_end().ends_with("ENDSEC;\nEND-ISO-10303-21;") {
        return Err("missing ISO-10303-21 trailer".to_string());
    }
    let after_data = norm
        .split_once("DATA;\n")
        .ok_or_else(|| "missing DATA section".to_string())?
        .1;
    let data_sec = after_data
        .split_once("\nENDSEC;")
        .ok_or_else(|| "missing ENDSEC after DATA".to_string())?
        .0;

    let mut entities: BTreeMap<usize, &str> = BTreeMap::new();
    for raw in data_sec.lines() {
        let ln = raw.trim();
        if ln.is_empty() {
            continue;
        }
        let rest = ln
            .strip_prefix('#')
            .ok_or_else(|| format!("malformed STEP line: {ln}"))?;
        let (id_s, body_semi) = rest
            .split_once('=')
            .ok_or_else(|| format!("malformed STEP line (missing '='): {ln}"))?;
        let body = body_semi
            .strip_suffix(';')
            .ok_or_else(|| format!("malformed STEP line (missing ';'): {ln}"))?;
        let eid = id_s
            .parse::<usize>()
            .map_err(|_| format!("invalid STEP entity id '{id_s}'"))?;
        if entities.insert(eid, body).is_some() {
            return Err(format!("duplicate STEP entity #{eid}"));
        }
    }

    for (&eid, &body) in &entities {
        for r in extract_hash_refs(body) {
            if !entities.contains_key(&r) {
                return Err(format!("STEP entity #{eid} references undefined #{r}"));
            }
        }
    }

    let mut solids = Vec::new();
    for (&eid, &body) in &entities {
        if !body.starts_with("MANIFOLD_SOLID_BREP(") {
            continue;
        }
        let sh_id = *extract_hash_refs(body)
            .first()
            .ok_or_else(|| format!("solid #{eid} missing CLOSED_SHELL ref"))?;
        let sh_body = entities[&sh_id];
        if !sh_body.starts_with("CLOSED_SHELL(") {
            return Err(format!("solid #{eid} does not reference CLOSED_SHELL"));
        }
        let face_ids = extract_hash_refs(sh_body);
        let mut seen_faces: BTreeSet<usize> = BTreeSet::new();
        for &fid in &face_ids {
            if !seen_faces.insert(fid) {
                return Err(format!("solid #{eid} references duplicate face #{fid}"));
            }
        }

        let mut edge_orients: BTreeMap<usize, Vec<bool>> = BTreeMap::new();
        let mut verts: BTreeSet<usize> = BTreeSet::new();

        for &fid in &face_ids {
            let fb = entities[&fid];
            if !fb.starts_with("ADVANCED_FACE(") {
                return Err(format!("shell face #{fid} is not ADVANCED_FACE"));
            }
            let face_sense = parse_trailing_step_bool(fb, &format!("ADVANCED_FACE #{fid}"))?;
            let bound_ids = extract_first_ref_list(fb)
                .ok_or_else(|| format!("ADVANCED_FACE #{fid} missing bound list"))?;
            if bound_ids.is_empty() {
                return Err(format!("ADVANCED_FACE #{fid} has empty bound list"));
            }

            for bnd_id in bound_ids {
                let bnd_body = entities[&bnd_id];
                if !(bnd_body.starts_with("FACE_OUTER_BOUND(") || bnd_body.starts_with("FACE_BOUND(")) {
                    return Err(format!("face #{fid} bound #{bnd_id} is not FACE_OUTER_BOUND/FACE_BOUND"));
                }
                let bnd_sense = parse_trailing_step_bool(bnd_body, &format!("FACE_BOUND #{bnd_id}"))?;
                let loop_id = *extract_hash_refs(bnd_body)
                    .first()
                    .ok_or_else(|| format!("FACE_BOUND #{bnd_id} missing loop ref"))?;
                let loop_body = entities[&loop_id];
                if !loop_body.starts_with("EDGE_LOOP(") {
                    return Err(format!("bound #{bnd_id} loop #{loop_id} is not EDGE_LOOP"));
                }
                let oe_ids = extract_hash_refs(loop_body);
                for oe_id in oe_ids {
                    let oe_body = entities[&oe_id];
                    if !oe_body.starts_with("ORIENTED_EDGE(") {
                        return Err(format!("loop #{loop_id} ref #{oe_id} is not ORIENTED_EDGE"));
                    }
                    let ec_id = *extract_hash_refs(oe_body)
                        .first()
                        .ok_or_else(|| format!("ORIENTED_EDGE #{oe_id} missing edge ref"))?;
                    let oe_ori = parse_trailing_step_bool(oe_body, &format!("ORIENTED_EDGE #{oe_id}"))?;
                    let ec_body = entities[&ec_id];
                    if !ec_body.starts_with("EDGE_CURVE(") {
                        return Err(format!("ORIENTED_EDGE #{oe_id} ref #{ec_id} is not EDGE_CURVE"));
                    }
                    let ec_refs = extract_hash_refs(ec_body);
                    if ec_refs.len() < 2 {
                        return Err(format!("EDGE_CURVE #{ec_id} missing vertex refs"));
                    }
                    // Effective traversal orientation along EDGE_CURVE (v_start -> v_end) on the oriented shell.
                    let eff_ori = !(oe_ori ^ bnd_sense ^ face_sense);
                    edge_orients.entry(ec_id).or_default().push(eff_ori);
                    verts.insert(ec_refs[0]);
                    verts.insert(ec_refs[1]);
                }
            }
        }

        for (&ec_id, oris) in &edge_orients {
            let n_t = oris.iter().filter(|&&o| o).count();
            let n_f = oris.iter().filter(|&&o| !o).count();
            if oris.len() != 2 || n_t != 1 || n_f != 1 {
                return Err(format!(
                    "solid #{eid} edge #{ec_id} non-manifold orientations: {oris:?}"
                ));
            }
        }
        let v = verts.len();
        let e = edge_orients.len();
        let f = face_ids.len();
        let chi = (v as isize) - (e as isize) + (f as isize);
        if chi != 2 {
            return Err(format!(
                "solid #{eid} Euler characteristic {chi} != 2 (V={v}, E={e}, F={f})"
            ));
        }
        solids.push(StepSolidAudit {
            solid_id: eid,
            vertices: v,
            edges: e,
            faces: f,
            chi,
        });
    }

    if solids.is_empty() {
        return Err("STEP file contains zero MANIFOLD_SOLID_BREP solids".to_string());
    }

    Ok(StepAuditReport {
        file_bytes,
        n_entities: entities.len(),
        n_solids: solids.len(),
        solids,
    })
}

pub fn audit_step_file(path: &Path) -> Result<StepAuditReport, String> {
    let txt = fs::read_to_string(path)
        .map_err(|e| format!("failed reading STEP {}: {e}", path.display()))?;
    audit_step_str(&txt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CadImporter, TessellationOptions, Tessellator};

    #[test]
    fn step_writer_blade_solid_audits_and_roundtrips_through_importer() {
        let (nu, nv) = (9usize, 6usize);
        let mut suc = vec![[0.0; 3]; nu * nv];
        let mut prs = vec![[0.0; 3]; nu * nv];
        for i in 0..nu {
            let beta = std::f64::consts::PI * (i as f64) / ((nu - 1) as f64);
            let s = 0.5 * (1.0 - beta.cos());
            let yt = 5.0 * 0.12 * (0.2969 * s.sqrt() - 0.1260 * s - 0.3516 * s * s + 0.2843 * s.powi(3) - 0.1036 * s.powi(4)).max(0.0)
                + 0.004 * s;
            let yt = if i == 0 { 0.0 } else { yt };
            for j in 0..nv {
                let y = 100.0 - 200.0 * (j as f64) / ((nv - 1) as f64);
                let x = (0.25 - s) * 100.0;
                suc[i * nv + j] = [x, y, yt * 100.0];
                prs[i * nv + j] = [x, y, -yt * 100.0];
            }
        }
        let mut w = StepAp214Writer::new("test'foil", "Unit test's foil\n(mm)", "Test \\ foil");
        let (sid, max_dev) = w.add_blade_solid(&suc, &prs, nu, nv, "foil'1").unwrap();
        assert!(max_dev < 1.0e-10, "max_dev={max_dev:e}");
        let txt = w.finalize_to_string(&[sid], "test_foil.step").unwrap();

        let audit = audit_step_str(&txt).unwrap();
        assert_eq!(audit.n_solids, 1);
        assert_eq!(audit.solids[0].chi, 2);
        assert_eq!(audit.solids[0].faces, 5);
        assert_eq!(audit.solids[0].edges, 9);
        assert_eq!(audit.solids[0].vertices, 6);

        // CRLF line endings must also audit cleanly
        let crlf = txt.replace('\n', "\r\n");
        assert_eq!(audit_step_str(&crlf).unwrap().n_solids, 1);

        let model = CadImporter::read_bytes(txt.as_bytes(), None, Some("test_foil.step")).unwrap();
        assert_eq!(model.faces.len(), 5);
        let tess = Tessellator::tessellate(&model, &TessellationOptions::default());
        assert!(tess.signed_volume > 0.0, "expected positive enclosed volume, got {}", tess.signed_volume);

        // Negative auditor checks: dangling reference, flipped orientation, zero solids
        let bad_ref = txt.replacen("#1=", "#999999=", 1);
        assert!(audit_step_str(&bad_ref).is_err());
        let bad_ori = txt.replacen(",.F.);", ",.T.);", 1);
        assert!(audit_step_str(&bad_ori).is_err());
        let no_solids = StepAp214Writer::new("empty", "empty", "empty")
            .finalize_to_string(&[], "empty.step")
            .unwrap();
        assert!(audit_step_str(&no_solids).is_err());
    }

    #[test]
    fn step_writer_vbs_hull_solid_and_input_guards() {
        let (nu, nv) = (6usize, 5usize);
        let u_knots = vec![0.0, 0.0, 0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 1.0, 1.0];
        let v_knots = vec![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
        let mut ctrl = vec![[0.0; 3]; nu * nv];
        for j in 0..nv {
            let v = (j as f64) / ((nv - 1) as f64);
            let z = -0.125 + 0.225 * v;
            let fz = (v * std::f64::consts::FRAC_PI_2).sin();
            for m in 0..nu {
                let u = (m as f64) / ((nu - 1) as f64);
                let xi = 2.0 * u - 1.0;
                let x = xi;
                let y = if j == 0 || m == 0 || m + 1 == nu {
                    0.0
                } else {
                    0.10 * (1.0 - xi * xi) * fz
                };
                ctrl[j * nu + m] = [x, y, z];
            }
        }
        let mut w = StepAp214Writer::new("vbs_hull", "VBS hull (mm)", "VBS hull");
        let (sid, dev) = w.add_exact_vbs_hull_solid(&ctrl, &u_knots, &v_knots, nu, nv, "hull").unwrap();
        assert!(dev < 1.0e-11);
        let txt = w.finalize_to_string(&[sid], "vbs_hull.step").unwrap();
        let aud = audit_step_str(&txt).unwrap();
        assert_eq!(aud.n_solids, 1);
        assert_eq!(aud.solids[0].faces, 3);
        assert_eq!(aud.solids[0].edges, 5);
        assert_eq!(aud.solids[0].vertices, 4);
        assert_eq!(aud.solids[0].chi, 2);

        let model = CadImporter::read_bytes(txt.as_bytes(), None, Some("vbs_hull.step")).unwrap();
        assert_eq!(model.faces.len(), 3);
        let tess = Tessellator::tessellate(&model, &TessellationOptions::default());
        assert!(tess.signed_volume > 0.0, "expected positive hull volume, got {}", tess.signed_volume);

        // Guard checks: bad knot lengths, degree 0, unclamped knots, non-finite coords
        assert!(make_clamped_knots(&[0.0, 1.0], 0).is_err());
        assert!(make_clamped_knots(&[], 3).is_err());
        assert!(knots_to_mults_dist(&[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0], 3).is_err());
        let mut w_bad = StepAp214Writer::new("bad", "bad", "bad");
        assert!(w_bad.point([f64::NAN, 0.0, 0.0], "p").is_err());
        assert!(w_bad.add_exact_vbs_hull_solid(&ctrl, &u_knots[..8], &v_knots, nu, nv, "h").is_err());
        let mut bad_ctrl = ctrl;
        bad_ctrl[0][0] = f64::INFINITY;
        assert!(w_bad.add_exact_vbs_hull_solid(&bad_ctrl, &u_knots, &v_knots, nu, nv, "h").is_err());
    }
}
