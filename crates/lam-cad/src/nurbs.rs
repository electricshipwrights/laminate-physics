//! Rational B-spline basis, curve, and tensor-product surface evaluation (Piegl & Tiller A2.1 / A2.2).

use std::fmt;

use crate::math::{Affine, Bounds3, V3, length, wrap_periodic};

#[derive(Clone, Debug, PartialEq)]
pub enum CadError {
    UnsupportedFormat(String),
    Malformed(String),
    InvalidGeometry(String),
}

impl fmt::Display for CadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedFormat(s) => write!(f, "Unsupported CAD format: {s}"),
            Self::Malformed(s) => write!(f, "Malformed CAD file: {s}"),
            Self::InvalidGeometry(s) => write!(f, "Invalid geometry: {s}"),
        }
    }
}

impl std::error::Error for CadError {}

pub struct Bspline;

impl Bspline {
    pub const MAX_DEGREE: usize = 255;
    pub const MAX_MAGNITUDE: f64 = 1e100;

    #[inline]
    pub fn is_usable_weight(w: f64) -> bool {
        w >= 1.0 / Self::MAX_MAGNITUDE && w <= Self::MAX_MAGNITUDE
    }

    /// Span `s` with `knots[s] <= u < knots[s + 1]` for `u` inside `[knots[p], knots[n]]`.
    #[inline]
    pub fn find_span(knots: &[f64], p: usize, n: usize, u: f64) -> usize {
        if u >= knots[n] {
            let mut s = n - 1;
            while s > p && knots[s] >= knots[n] {
                s -= 1;
            }
            return s;
        }
        if u <= knots[p] {
            let mut s = p;
            while s < n - 1 && knots[s + 1] <= knots[p] {
                s += 1;
            }
            return s;
        }
        let mut lo = p;
        let mut hi = n;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if u >= knots[mid] {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Non-zero basis values `n_out[0..=p]` and optional first derivatives `dn_out[0..=p]`.
    #[inline]
    pub fn basis(
        knots: &[f64],
        p: usize,
        span: usize,
        u: f64,
        n_out: &mut [f64],
        mut dn_out: Option<&mut [f64]>,
        lower: &mut [f64],
    ) {
        n_out[0] = 1.0;
        if p == 0 {
            if let Some(dn) = dn_out.as_deref_mut() {
                dn[0] = 0.0;
            }
            return;
        }
        for j in 1..=p {
            if j == p {
                lower[..p].copy_from_slice(&n_out[..p]);
            }
            let mut saved = 0.0;
            for r in 0..j {
                let right = knots[span + r + 1] - u;
                let left = u - knots[span + 1 - (j - r)];
                let den = right + left;
                let temp = if den != 0.0 { n_out[r] / den } else { 0.0 };
                n_out[r] = saved + right * temp;
                saved = left * temp;
            }
            n_out[j] = saved;
        }
        let Some(dn) = dn_out else {
            return;
        };
        let dp = p as f64;
        for a in 0..=p {
            let mut d = 0.0;
            if a >= 1 {
                let den = knots[span + a] - knots[span - p + a];
                if den != 0.0 {
                    d += dp * lower[a - 1] / den;
                }
            }
            if a < p {
                let den = knots[span + a + 1] - knots[span - p + a + 1];
                if den != 0.0 {
                    d -= dp * lower[a] / den;
                }
            }
            dn[a] = d;
        }
    }

    pub fn clamped_uniform_knots(count: usize, p: usize, t0: f64, t1: f64) -> Vec<f64> {
        let mut k = vec![t0; p + 1];
        let interior = count.saturating_sub(p + 1);
        for i in 1..=interior {
            k.push(t0 + (t1 - t0) * (i as f64) / ((interior + 1) as f64));
        }
        k.resize(k.len() + p + 1, t1);
        k
    }

    pub fn breaks(knots: &[f64], p: usize, n: usize) -> Vec<f64> {
        let mut out: Vec<f64> = Vec::new();
        for &kv in &knots[p..=n] {
            if out.last().is_none_or(|&last| kv > last) {
                out.push(kv);
            }
        }
        out
    }

    pub fn validate(knots: &[f64], p: usize, n: usize, what: &str) -> Result<(), CadError> {
        if p < 1 {
            return Err(CadError::InvalidGeometry(format!("{what}: degree {p} < 1")));
        }
        if p > Self::MAX_DEGREE {
            return Err(CadError::InvalidGeometry(format!(
                "{what}: degree {p} > {}",
                Self::MAX_DEGREE
            )));
        }
        if n < p + 1 {
            return Err(CadError::InvalidGeometry(format!(
                "{what}: {n} control points for degree {p}"
            )));
        }
        if knots.len() != n + p + 1 {
            return Err(CadError::InvalidGeometry(format!(
                "{what}: {} knots, expected n + p + 1 = {}",
                knots.len(),
                n + p + 1
            )));
        }
        if !knots.iter().all(|k| k.abs() <= Self::MAX_MAGNITUDE) {
            return Err(CadError::InvalidGeometry(format!(
                "{what}: knot that is not finite"
            )));
        }
        for i in 1..knots.len() {
            if !(knots[i] >= knots[i - 1]) {
                return Err(CadError::InvalidGeometry(format!(
                    "{what}: knots are not non-decreasing"
                )));
            }
        }
        if !(knots[n] > knots[p]) {
            return Err(CadError::InvalidGeometry(format!(
                "{what}: empty parameter domain"
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NurbsCurve {
    pub degree: usize,
    pub knots: Vec<f64>,
    pub ctrl: Vec<V3>,
    pub weights: Vec<f64>,
    pub dim: usize,
    pub is_rational: bool,
}

impl NurbsCurve {
    pub fn new(
        degree: usize,
        knots: Vec<f64>,
        ctrl: Vec<V3>,
        weights: Option<Vec<f64>>,
        dim: usize,
    ) -> Result<Self, CadError> {
        Bspline::validate(&knots, degree, ctrl.len(), "curve")?;
        let w = weights.unwrap_or_else(|| vec![1.0; ctrl.len()]);
        if w.len() != ctrl.len() {
            return Err(CadError::InvalidGeometry(
                "curve: weight count mismatch".to_string(),
            ));
        }
        if !w.iter().copied().all(Bspline::is_usable_weight) {
            return Err(CadError::InvalidGeometry(
                "curve: weight that is not positive, or out of range".to_string(),
            ));
        }
        if !ctrl.iter().all(|c| c.is_within(Bspline::MAX_MAGNITUDE)) {
            return Err(CadError::InvalidGeometry(
                "curve: control point that is not finite".to_string(),
            ));
        }
        let is_rational = w.iter().any(|&wi| (wi - w[0]).abs() > 1e-14);
        Ok(Self {
            degree,
            knots,
            ctrl,
            weights: w,
            dim,
            is_rational,
        })
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.ctrl.len()
    }

    #[inline]
    pub fn domain(&self) -> (f64, f64) {
        (self.knots[self.degree], self.knots[self.ctrl.len()])
    }

    #[inline]
    pub fn evaluate(&self, t: f64) -> V3 {
        self.evaluate_d1(t, false).0
    }

    pub fn evaluate_d1(&self, t: f64, want_derivative: bool) -> (V3, V3) {
        let p = self.degree;
        let n = self.ctrl.len();
        let u = t.clamp(self.knots[p], self.knots[n]);
        let mut n_buf = [0.0f64; Bspline::MAX_DEGREE + 1];
        let mut dn_buf = [0.0f64; Bspline::MAX_DEGREE + 1];
        let mut low_buf = [0.0f64; Bspline::MAX_DEGREE + 1];
        let span = Bspline::find_span(&self.knots, p, n, u);
        Bspline::basis(
            &self.knots,
            p,
            span,
            u,
            &mut n_buf[..=p],
            if want_derivative {
                Some(&mut dn_buf[..=p])
            } else {
                None
            },
            &mut low_buf[..=p],
        );
        let mut a = V3::ZERO;
        let mut ad = V3::ZERO;
        let mut w = 0.0;
        let mut wd = 0.0;
        for k in 0..=p {
            let i = span - p + k;
            let bw = n_buf[k] * self.weights[i];
            a += self.ctrl[i] * bw;
            w += bw;
            if want_derivative {
                let dbw = dn_buf[k] * self.weights[i];
                ad += self.ctrl[i] * dbw;
                wd += dbw;
            }
        }
        let pt = a / w;
        let deriv = if want_derivative {
            (ad - pt * wd) / w
        } else {
            V3::ZERO
        };
        (pt, deriv)
    }

    pub fn is_usable(&self) -> bool {
        self.ctrl.iter().all(|c| c.is_within(Bspline::MAX_MAGNITUDE))
    }

    pub fn transformed(&self, m: Affine) -> Self {
        if m.is_identity() {
            return self.clone();
        }
        Self {
            degree: self.degree,
            knots: self.knots.clone(),
            ctrl: self.ctrl.iter().map(|&c| m.point(c)).collect(),
            weights: self.weights.clone(),
            dim: self.dim,
            is_rational: self.is_rational,
        }
    }

    pub fn breaks(&self, t0: Option<f64>, t1: Option<f64>) -> Vec<f64> {
        let (lo, hi) = self.domain();
        let mut a = t0.unwrap_or(lo).clamp(lo, hi);
        let mut b = t1.unwrap_or(hi).clamp(lo, hi);
        if b < a {
            std::mem::swap(&mut a, &mut b);
        }
        let mut out = vec![a];
        for k in Bspline::breaks(&self.knots, self.degree, self.count()) {
            if k > a && k < b {
                out.push(k);
            }
        }
        out.push(b);
        out
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NurbsSurface {
    pub deg_u: usize,
    pub deg_v: usize,
    pub knots_u: Vec<f64>,
    pub knots_v: Vec<f64>,
    pub nu: usize,
    pub nv: usize,
    pub ctrl: Vec<V3>,
    pub weights: Vec<f64>,
    pub is_rational: bool,
    pub closed_u: bool,
    pub closed_v: bool,
}

impl NurbsSurface {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        deg_u: usize,
        deg_v: usize,
        knots_u: Vec<f64>,
        knots_v: Vec<f64>,
        nu: usize,
        nv: usize,
        ctrl: Vec<V3>,
        weights: Option<Vec<f64>>,
        closed_u: bool,
        closed_v: bool,
    ) -> Result<Self, CadError> {
        Bspline::validate(&knots_u, deg_u, nu, "surface u")?;
        Bspline::validate(&knots_v, deg_v, nv, "surface v")?;
        if ctrl.len() != nu.checked_mul(nv).unwrap_or(usize::MAX) {
            return Err(CadError::InvalidGeometry(
                "surface: control net size mismatch".to_string(),
            ));
        }
        let w = weights.unwrap_or_else(|| vec![1.0; ctrl.len()]);
        if w.len() != ctrl.len() {
            return Err(CadError::InvalidGeometry(
                "surface: weight count mismatch".to_string(),
            ));
        }
        if !w.iter().copied().all(Bspline::is_usable_weight) {
            return Err(CadError::InvalidGeometry(
                "surface: weight that is not positive, or out of range".to_string(),
            ));
        }
        if !ctrl.iter().all(|c| c.is_within(Bspline::MAX_MAGNITUDE)) {
            return Err(CadError::InvalidGeometry(
                "surface: control point that is not finite".to_string(),
            ));
        }
        let is_rational = w.iter().any(|&wi| (wi - w[0]).abs() > 1e-14);
        Ok(Self {
            deg_u,
            deg_v,
            knots_u,
            knots_v,
            nu,
            nv,
            ctrl,
            weights: w,
            is_rational,
            closed_u,
            closed_v,
        })
    }

    #[inline]
    pub fn domain_u(&self) -> (f64, f64) {
        (self.knots_u[self.deg_u], self.knots_u[self.nu])
    }

    #[inline]
    pub fn domain_v(&self) -> (f64, f64) {
        (self.knots_v[self.deg_v], self.knots_v[self.nv])
    }

    #[inline]
    pub fn wrap(&self, u: f64, v: f64) -> (f64, f64) {
        let (u0, u1) = self.domain_u();
        let (v0, v1) = self.domain_v();
        let uu = if self.closed_u {
            wrap_periodic(u, u0, u1)
        } else {
            u
        };
        let vv = if self.closed_v {
            wrap_periodic(v, v0, v1)
        } else {
            v
        };
        (uu.clamp(u0, u1), vv.clamp(v0, v1))
    }

    #[inline]
    pub fn evaluate(&self, u: f64, v: f64) -> V3 {
        self.evaluate_d1_inner(u, v, false, true).0
    }

    #[inline]
    pub fn evaluate_d1(&self, u_in: f64, v_in: f64, want_derivatives: bool) -> (V3, V3, V3) {
        self.evaluate_d1_inner(u_in, v_in, want_derivatives, true)
    }

    #[inline]
    pub fn evaluate_d1_unwrapped(&self, u_in: f64, v_in: f64, want_derivatives: bool) -> (V3, V3, V3) {
        self.evaluate_d1_inner(u_in, v_in, want_derivatives, false)
    }

    fn evaluate_d1_inner(
        &self,
        u_in: f64,
        v_in: f64,
        want_derivatives: bool,
        apply_wrap: bool,
    ) -> (V3, V3, V3) {
        let p = self.deg_u;
        let q = self.deg_v;
        let (u, v) = if apply_wrap {
            self.wrap(u_in, v_in)
        } else {
            let (u0, u1) = self.domain_u();
            let (v0, v1) = self.domain_v();
            (u_in.clamp(u0, u1), v_in.clamp(v0, v1))
        };
        let mut nu_b = [0.0f64; Bspline::MAX_DEGREE + 1];
        let mut dnu_b = [0.0f64; Bspline::MAX_DEGREE + 1];
        let mut low_u = [0.0f64; Bspline::MAX_DEGREE + 1];
        let mut nv_b = [0.0f64; Bspline::MAX_DEGREE + 1];
        let mut dnv_b = [0.0f64; Bspline::MAX_DEGREE + 1];
        let mut low_v = [0.0f64; Bspline::MAX_DEGREE + 1];

        let su = Bspline::find_span(&self.knots_u, p, self.nu, u);
        Bspline::basis(
            &self.knots_u,
            p,
            su,
            u,
            &mut nu_b[..=p],
            if want_derivatives {
                Some(&mut dnu_b[..=p])
            } else {
                None
            },
            &mut low_u[..=p],
        );

        let sv = Bspline::find_span(&self.knots_v, q, self.nv, v);
        Bspline::basis(
            &self.knots_v,
            q,
            sv,
            v,
            &mut nv_b[..=q],
            if want_derivatives {
                Some(&mut dnv_b[..=q])
            } else {
                None
            },
            &mut low_v[..=q],
        );

        let mut a = V3::ZERO;
        let mut au = V3::ZERO;
        let mut av = V3::ZERO;
        let mut w = 0.0;
        let mut wu = 0.0;
        let mut wv = 0.0;

        for i in 0..=p {
            let row = (su - p + i) * self.nv + (sv - q);
            let mut ra = V3::ZERO;
            let mut rav = V3::ZERO;
            let mut rw = 0.0;
            let mut rwv = 0.0;
            for j in 0..=q {
                let wt = self.weights[row + j];
                let c = self.ctrl[row + j];
                let b = nv_b[j] * wt;
                ra += c * b;
                rw += b;
                if want_derivatives {
                    let db = dnv_b[j] * wt;
                    rav += c * db;
                    rwv += db;
                }
            }
            a += ra * nu_b[i];
            w += rw * nu_b[i];
            if want_derivatives {
                au += ra * dnu_b[i];
                wu += rw * dnu_b[i];
                av += rav * nu_b[i];
                wv += rwv * nu_b[i];
            }
        }

        let pt = a / w;
        if !want_derivatives {
            return (pt, V3::ZERO, V3::ZERO);
        }
        (pt, (au - pt * wu) / w, (av - pt * wv) / w)
    }

    pub fn is_usable(&self) -> bool {
        self.ctrl.iter().all(|c| c.is_within(Bspline::MAX_MAGNITUDE))
    }

    pub fn transformed(&self, m: Affine) -> Self {
        if m.is_identity() {
            return self.clone();
        }
        Self {
            deg_u: self.deg_u,
            deg_v: self.deg_v,
            knots_u: self.knots_u.clone(),
            knots_v: self.knots_v.clone(),
            nu: self.nu,
            nv: self.nv,
            ctrl: self.ctrl.iter().map(|&c| m.point(c)).collect(),
            weights: self.weights.clone(),
            is_rational: self.is_rational,
            closed_u: self.closed_u,
            closed_v: self.closed_v,
        }
    }

    pub fn breaks_u(&self) -> Vec<f64> {
        Bspline::breaks(&self.knots_u, self.deg_u, self.nu)
    }

    pub fn breaks_v(&self) -> Vec<f64> {
        Bspline::breaks(&self.knots_v, self.deg_v, self.nv)
    }

    pub fn control_bounds(&self) -> Bounds3 {
        let mut b = Bounds3::new();
        for &c in &self.ctrl {
            b.add(c);
        }
        b
    }

    #[inline]
    fn evaluate_unwrapped(&self, u: f64, v: f64) -> V3 {
        self.evaluate_d1_inner(u, v, false, false).0
    }

    pub fn detect_closure(&mut self, rel_tol: f64) {
        let scale = self.control_bounds().diagonal().max(1e-300);
        let (u0, u1) = self.domain_u();
        let (v0, v1) = self.domain_v();

        let coincide = |f: &dyn Fn(f64) -> (V3, V3)| -> bool {
            let mut max_gap = 0.0f64;
            let mut spread = 0.0f64;
            let mut first: Option<V3> = None;
            for k in 0..=16 {
                let (a, b) = f((k as f64) / 16.0);
                max_gap = max_gap.max(length(a - b));
                if let Some(f0) = first {
                    spread = spread.max(length(a - f0));
                } else {
                    first = Some(a);
                }
            }
            max_gap <= rel_tol * scale && spread > rel_tol * scale
        };

        self.closed_u = coincide(&|t| {
            let v = v0 + (v1 - v0) * t;
            (self.evaluate_unwrapped(u0, v), self.evaluate_unwrapped(u1, v))
        });
        self.closed_v = coincide(&|t| {
            let u = u0 + (u1 - u0) * t;
            (self.evaluate_unwrapped(u, v0), self.evaluate_unwrapped(u, v1))
        });
    }
}
