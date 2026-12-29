//! Exact conversions of analytic CAD curves and surfaces to rational B-splines (`NurbsCurve` / `NurbsSurface`).

use std::f64::consts::PI;

use crate::math::{Frame, V3, clamped_usize, cross, dot, length, normalize};
use crate::nurbs::{CadError, NurbsCurve, NurbsSurface};

pub struct Analytic;

impl Analytic {
    pub fn line(a: V3, b: V3, dim: usize) -> Result<NurbsCurve, CadError> {
        NurbsCurve::new(1, vec![0.0, 0.0, 1.0, 1.0], vec![a, b], None, dim)
    }

    pub fn polyline(
        points: Vec<V3>,
        params: Option<Vec<f64>>,
        dim: usize,
    ) -> Result<NurbsCurve, CadError> {
        if points.len() < 2 {
            return Err(CadError::InvalidGeometry(
                "polyline needs at least 2 points".to_string(),
            ));
        }
        let mut t = if let Some(p) = params {
            if p.len() != points.len() {
                return Err(CadError::InvalidGeometry(
                    "polyline parameter count mismatch".to_string(),
                ));
            }
            p
        } else {
            let mut acc = Vec::with_capacity(points.len());
            acc.push(0.0);
            for i in 1..points.len() {
                acc.push(acc[i - 1] + length(points[i] - points[i - 1]).max(1e-300));
            }
            acc
        };
        for i in 1..t.len() {
            if !(t[i] > t[i - 1]) {
                t[i] = t[i - 1] + (t[i - 1].abs() * 1e-12).max(1e-300);
            }
        }
        let mut knots = Vec::with_capacity(t.len() + 2);
        knots.push(t[0]);
        knots.extend_from_slice(&t);
        knots.push(*t.last().unwrap());
        NurbsCurve::new(1, knots, points, None, dim)
    }

    pub fn conic_arc(
        center: V3,
        x_axis: V3,
        y_axis: V3,
        a0: f64,
        a1: f64,
        dim: usize,
    ) -> Result<NurbsCurve, CadError> {
        let sweep = a1 - a0;
        if !(sweep > 0.0 && sweep <= 2.0 * PI * (1.0 + 1e-9)) {
            return Err(CadError::InvalidGeometry(format!(
                "conic arc sweep {sweep} outside (0, 2*pi]"
            )));
        }
        let n_seg = clamped_usize((sweep / (0.5 * PI) - 1e-9).ceil(), 1, 8);
        let da = sweep / (n_seg as f64);
        let w_mid = (0.5 * da).cos();
        let at = |a: f64, scale: f64| -> V3 { center + (x_axis * a.cos() + y_axis * a.sin()) * scale };

        let mut ctrl = vec![at(a0, 1.0)];
        let mut weights = vec![1.0];
        let mut knots = vec![a0, a0, a0];
        for i in 0..n_seg {
            let s0 = a0 + (i as f64) * da;
            let s1 = if i + 1 == n_seg { a1 } else { s0 + da };
            ctrl.push(at(s0 + 0.5 * da, 1.0 / w_mid));
            weights.push(w_mid);
            ctrl.push(at(s1, 1.0));
            weights.push(1.0);
            knots.push(s1);
            knots.push(s1);
        }
        knots.push(a1);
        if (sweep - 2.0 * PI).abs() <= 1e-12 {
            let first = ctrl[0];
            if let Some(last) = ctrl.last_mut() {
                *last = first;
            }
        }
        NurbsCurve::new(2, knots, ctrl, Some(weights), dim)
    }

    pub fn circle(frame: Frame, radius: f64, a0: f64, a1: f64) -> Result<NurbsCurve, CadError> {
        Self::conic_arc(frame.origin, frame.x * radius, frame.y * radius, a0, a1, 3)
    }

    pub fn piecewise_cubic(
        breaks: &[f64],
        coeffs: &[(V3, V3, V3, V3)],
        dim: usize,
    ) -> Result<NurbsCurve, CadError> {
        if breaks.len() != coeffs.len() + 1 || coeffs.is_empty() {
            return Err(CadError::InvalidGeometry(
                "piecewise cubic: break / segment count mismatch".to_string(),
            ));
        }
        let mut ctrl = Vec::with_capacity(3 * coeffs.len() + 1);
        let mut knots = vec![breaks[0]; 4];
        for (i, &(c0, c1, c2, c3)) in coeffs.iter().enumerate() {
            let h = breaks[i + 1] - breaks[i];
            let b0 = c0;
            let b1 = c0 + c1 * (h / 3.0);
            let b2 = c0 + c1 * (2.0 * h / 3.0) + c2 * (h * h / 3.0);
            let b3 = c0 + c1 * h + c2 * (h * h) + c3 * (h * h * h);
            if i == 0 {
                ctrl.push(b0);
            }
            ctrl.extend_from_slice(&[b1, b2, b3]);
            let mult = if i + 1 == coeffs.len() { 4 } else { 3 };
            knots.resize(knots.len() + mult, breaks[i + 1]);
        }
        NurbsCurve::new(3, knots, ctrl, None, dim)
    }

    pub fn plane(
        origin: V3,
        x_dir: V3,
        y_dir: V3,
        u_range: (f64, f64),
        v_range: (f64, f64),
    ) -> Result<NurbsSurface, CadError> {
        let (u0, u1) = u_range;
        let (v0, v1) = v_range;
        if !(u1 > u0 && v1 > v0) {
            return Err(CadError::InvalidGeometry(
                "plane patch has an empty range".to_string(),
            ));
        }
        let at = |u: f64, v: f64| -> V3 { origin + x_dir * u + y_dir * v };
        NurbsSurface::new(
            1,
            1,
            vec![u0, u0, u1, u1],
            vec![v0, v0, v1, v1],
            2,
            2,
            vec![at(u0, v0), at(u0, v1), at(u1, v0), at(u1, v1)],
            None,
            false,
            false,
        )
    }

    pub fn revolved(
        profile: &NurbsCurve,
        axis_point: V3,
        axis_dir: V3,
        a0: f64,
        a1: f64,
    ) -> Result<NurbsSurface, CadError> {
        let ez = normalize(axis_dir);
        let unit = Self::conic_arc(
            V3::ZERO,
            V3::new(1.0, 0.0, 0.0),
            V3::new(0.0, 1.0, 0.0),
            a0,
            a1,
            3,
        )?;
        let nu = unit.count();
        let nv = profile.count();
        let mut ctrl = vec![V3::ZERO; nu * nv];
        let mut weights = vec![1.0; nu * nv];
        for j in 0..nv {
            let rel = profile.ctrl[j] - axis_point;
            let h = dot(rel, ez);
            let radial = rel - ez * h;
            let tangent = cross(ez, radial);
            let foot = axis_point + ez * h;
            for i in 0..nu {
                ctrl[i * nv + j] = foot + radial * unit.ctrl[i].x + tangent * unit.ctrl[i].y;
                weights[i * nv + j] = unit.weights[i] * profile.weights[j];
            }
        }
        let full = ((a1 - a0) - 2.0 * PI).abs() <= 1e-9;
        NurbsSurface::new(
            2,
            profile.degree,
            unit.knots,
            profile.knots.clone(),
            nu,
            nv,
            ctrl,
            Some(weights),
            full,
            false,
        )
    }

    pub fn extruded(
        profile: &NurbsCurve,
        direction: V3,
        v_range: (f64, f64),
    ) -> Result<NurbsSurface, CadError> {
        let (v0, v1) = v_range;
        if !(v1 > v0) {
            return Err(CadError::InvalidGeometry(
                "extrusion has an empty range".to_string(),
            ));
        }
        let mut ctrl = Vec::with_capacity(profile.count() * 2);
        let mut weights = Vec::with_capacity(profile.count() * 2);
        for i in 0..profile.count() {
            ctrl.push(profile.ctrl[i] + direction * v0);
            ctrl.push(profile.ctrl[i] + direction * v1);
            weights.push(profile.weights[i]);
            weights.push(profile.weights[i]);
        }
        NurbsSurface::new(
            profile.degree,
            1,
            profile.knots.clone(),
            vec![v0, v0, v1, v1],
            profile.count(),
            2,
            ctrl,
            Some(weights),
            false,
            false,
        )
    }

    pub fn cylinder(
        frame: Frame,
        radius: f64,
        h_range: (f64, f64),
    ) -> Result<NurbsSurface, CadError> {
        if !(radius > 0.0 && h_range.1 > h_range.0) {
            return Err(CadError::InvalidGeometry("degenerate cylinder".to_string()));
        }
        let a = frame.origin + frame.x * radius + frame.z * h_range.0;
        let b = frame.origin + frame.x * radius + frame.z * h_range.1;
        let prof = NurbsCurve::new(
            1,
            vec![h_range.0, h_range.0, h_range.1, h_range.1],
            vec![a, b],
            None,
            3,
        )?;
        Self::revolved(&prof, frame.origin, frame.z, 0.0, 2.0 * PI)
    }

    pub fn cone(
        frame: Frame,
        radius: f64,
        semi_angle: f64,
        h_range: (f64, f64),
    ) -> Result<NurbsSurface, CadError> {
        if !(h_range.1 > h_range.0) {
            return Err(CadError::InvalidGeometry("degenerate cone".to_string()));
        }
        let t = semi_angle.tan();
        let r0 = radius + h_range.0 * t;
        let r1 = radius + h_range.1 * t;
        let a = frame.origin + frame.x * r0 + frame.z * h_range.0;
        let b = frame.origin + frame.x * r1 + frame.z * h_range.1;
        let prof = NurbsCurve::new(
            1,
            vec![h_range.0, h_range.0, h_range.1, h_range.1],
            vec![a, b],
            None,
            3,
        )?;
        Self::revolved(&prof, frame.origin, frame.z, 0.0, 2.0 * PI)
    }

    pub fn sphere(frame: Frame, radius: f64) -> Result<NurbsSurface, CadError> {
        if !(radius > 0.0) {
            return Err(CadError::InvalidGeometry("degenerate sphere".to_string()));
        }
        let prof = Self::conic_arc(
            frame.origin,
            frame.x * radius,
            frame.z * radius,
            -0.5 * PI,
            0.5 * PI,
            3,
        )?;
        Self::revolved(&prof, frame.origin, frame.z, 0.0, 2.0 * PI)
    }

    pub fn torus(
        frame: Frame,
        major_radius: f64,
        minor_radius: f64,
    ) -> Result<NurbsSurface, CadError> {
        if !(minor_radius > 0.0) {
            return Err(CadError::InvalidGeometry("degenerate torus".to_string()));
        }
        let prof = Self::conic_arc(
            frame.origin + frame.x * major_radius,
            frame.x * minor_radius,
            frame.z * minor_radius,
            0.0,
            2.0 * PI,
            3,
        )?;
        let mut s = Self::revolved(&prof, frame.origin, frame.z, 0.0, 2.0 * PI)?;
        s.closed_v = true;
        Ok(s)
    }

    pub const MAX_SUM_CONTROL_POINTS: usize = 1 << 20;

    pub fn sum(
        curve_u: &NurbsCurve,
        curve_v: &NurbsCurve,
        base_point: V3,
    ) -> Result<NurbsSurface, CadError> {
        let n_ctrl = curve_u
            .count()
            .checked_mul(curve_v.count())
            .filter(|&n| n <= Self::MAX_SUM_CONTROL_POINTS)
            .ok_or_else(|| {
                CadError::InvalidGeometry(format!(
                    "sum surface control net {}x{} exceeds limit {}",
                    curve_u.count(),
                    curve_v.count(),
                    Self::MAX_SUM_CONTROL_POINTS
                ))
            })?;
        let mut ctrl = Vec::with_capacity(n_ctrl);
        let mut weights = Vec::with_capacity(n_ctrl);
        for i in 0..curve_u.count() {
            for j in 0..curve_v.count() {
                ctrl.push(curve_u.ctrl[i] + curve_v.ctrl[j] - base_point);
                weights.push(curve_u.weights[i] * curve_v.weights[j]);
            }
        }
        NurbsSurface::new(
            curve_u.degree,
            curve_v.degree,
            curve_u.knots.clone(),
            curve_v.knots.clone(),
            curve_u.count(),
            curve_v.count(),
            ctrl,
            Some(weights),
            false,
            false,
        )
    }

    pub fn ruled(c0: &NurbsCurve, c1: &NurbsCurve) -> Result<NurbsSurface, CadError> {
        let normalized = |c: &NurbsCurve| -> Vec<f64> {
            let (lo, hi) = c.domain();
            c.knots.iter().map(|&k| (k - lo) / (hi - lo)).collect()
        };
        let k0 = normalized(c0);
        let k1 = normalized(c1);
        if c0.degree == c1.degree
            && c0.count() == c1.count()
            && k0
                .iter()
                .zip(k1.iter())
                .all(|(&a, &b)| (a - b).abs() <= 1e-12)
        {
            let mut ctrl = Vec::with_capacity(c0.count() * 2);
            let mut weights = Vec::with_capacity(c0.count() * 2);
            for i in 0..c0.count() {
                ctrl.push(c0.ctrl[i]);
                ctrl.push(c1.ctrl[i]);
                weights.push(c0.weights[i]);
                weights.push(c1.weights[i]);
            }
            return NurbsSurface::new(
                c0.degree,
                1,
                k0,
                vec![0.0, 0.0, 1.0, 1.0],
                c0.count(),
                2,
                ctrl,
                Some(weights),
                false,
                false,
            );
        }

        let spans = (c0.breaks(None, None).len().saturating_sub(1))
            .max(c1.breaks(None, None).len().saturating_sub(1))
            .max(1);
        let n = 8 * spans + 1;
        let mut ctrl = Vec::with_capacity(n * 2);
        let mut t = Vec::with_capacity(n);
        let (d0a, d0b) = c0.domain();
        let (d1a, d1b) = c1.domain();
        for k in 0..n {
            let s = (k as f64) / ((n - 1) as f64);
            t.push(s);
            ctrl.push(c0.evaluate(d0a + s * (d0b - d0a)));
            ctrl.push(c1.evaluate(d1a + s * (d1b - d1a)));
        }
        let mut knots_u = Vec::with_capacity(n + 2);
        knots_u.push(0.0);
        knots_u.extend_from_slice(&t);
        knots_u.push(1.0);
        NurbsSurface::new(
            1,
            1,
            knots_u,
            vec![0.0, 0.0, 1.0, 1.0],
            n,
            2,
            ctrl,
            None,
            false,
            false,
        )
    }

    fn extent(values: &[f64], margin: f64, floor: f64) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in values {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if !lo.is_finite() {
            lo = 0.0;
            hi = 0.0;
        }
        let pad = (margin * (hi - lo)).max(floor);
        (lo - pad, hi + pad)
    }

    pub fn bounded_plane(
        frame: Frame,
        boundary: &[V3],
        margin: f64,
    ) -> Result<NurbsSurface, CadError> {
        if boundary.is_empty() {
            return Err(CadError::InvalidGeometry(
                "plane face has no boundary to size it by".to_string(),
            ));
        }
        let mut xs = Vec::with_capacity(boundary.len());
        let mut ys = Vec::with_capacity(boundary.len());
        for &p in boundary {
            let l = frame.local(p);
            xs.push(l.x);
            ys.push(l.y);
        }
        let x_span = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - xs.iter().copied().fold(f64::INFINITY, f64::min);
        let y_span = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - ys.iter().copied().fold(f64::INFINITY, f64::min);
        let size = x_span.max(y_span).max(1e-12);
        Self::plane(
            frame.origin,
            frame.x,
            frame.y,
            Self::extent(&xs, margin, 1e-3 * size),
            Self::extent(&ys, margin, 1e-3 * size),
        )
    }

    pub fn bounded_cylinder(
        frame: Frame,
        radius: f64,
        boundary: &[V3],
        margin: f64,
    ) -> Result<NurbsSurface, CadError> {
        if boundary.is_empty() {
            return Err(CadError::InvalidGeometry(
                "cylindrical face has no boundary to size it by".to_string(),
            ));
        }
        let hs: Vec<f64> = boundary.iter().map(|&p| frame.local(p).z).collect();
        Self::cylinder(
            frame,
            radius,
            Self::extent(&hs, margin, 1e-3 * radius.max(1e-12)),
        )
    }

    pub fn bounded_cone(
        frame: Frame,
        radius: f64,
        semi_angle: f64,
        boundary: &[V3],
        margin: f64,
    ) -> Result<NurbsSurface, CadError> {
        if boundary.is_empty() {
            return Err(CadError::InvalidGeometry(
                "conical face has no boundary to size it by".to_string(),
            ));
        }
        let hs: Vec<f64> = boundary.iter().map(|&p| frame.local(p).z).collect();
        let t = semi_angle.tan();
        let h_max = hs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let h_min = hs.iter().copied().fold(f64::INFINITY, f64::min);
        let span = h_max - h_min;
        let floor = 1e-3 * radius.abs().max(span * t.abs()).max(1e-12);
        let (mut h0, mut h1) = Self::extent(&hs, margin, floor);
        if t.abs() > 1e-14 {
            let apex = -radius / t;
            let mean: f64 = hs.iter().sum::<f64>() / (hs.len() as f64);
            if (mean - apex) * t >= 0.0 {
                if t > 0.0 {
                    h0 = h0.max(apex);
                } else {
                    h1 = h1.min(apex);
                }
            } else if t > 0.0 {
                h1 = h1.min(apex);
            } else {
                h0 = h0.max(apex);
            }
            if !(h1 > h0) {
                h1 = h0 + 1e-9 * h0.abs().max(1.0);
            }
        }
        Self::cone(frame, radius, semi_angle, (h0, h1))
    }
}
