//! Adaptive chord-tolerance surface span sizing, singularity (pole) detection, and
//! damped Gauss-Newton point inversion (`SurfaceSampling`).

use crate::math::{Bounds3, V2, V3, clamped_usize, cross, dot, length, length_sq};
use crate::nurbs::NurbsSurface;

/// What the tessellator needs to know about one surface: how finely each knot span has to be
/// divided to stay within the chord tolerance, where the surface collapses to a point, and a
/// lattice of sample points to start point inversion from.
#[derive(Clone, Debug)]
pub(crate) struct SurfaceSampling {
    pub surface: NurbsSurface,
    pub u0: f64,
    pub u1: f64,
    pub v0: f64,
    pub v1: f64,
    pub u_breaks: Vec<f64>,
    pub v_breaks: Vec<f64>,
    pub u_div: Vec<usize>,
    pub v_div: Vec<usize>,
    /// Sample lattice (`lat_u.len() * lat_v.len()` points, `u` index major).
    pub lat_u: Vec<f64>,
    pub lat_v: Vec<f64>,
    pub lat: Vec<V3>,
    /// Diagonal of the sampled surface: the length scale for relative tolerances.
    pub scale: f64,
    /// The surface collapses to a single point along this boundary.
    pub pole_u0: bool,
    pub pole_u1: bool,
    pub pole_v0: bool,
    pub pole_v1: bool,
    #[allow(dead_code)]
    pub bounds: Bounds3,
}

impl SurfaceSampling {
    /// The most divisions one knot span is cut into.
    pub const DEFAULT_MAX_DIVISIONS: usize = 4096;

    pub fn new(s: &NurbsSurface, tol: f64, max_edge: f64) -> Self {
        Self::with_max_divisions(s, tol, max_edge, Self::DEFAULT_MAX_DIVISIONS)
    }

    pub fn with_max_divisions(
        s: &NurbsSurface,
        tol: f64,
        max_edge: f64,
        max_divisions: usize,
    ) -> Self {
        let (u0, u1) = s.domain_u();
        let (v0, v1) = s.domain_v();
        let u_breaks = s.breaks_u();
        let v_breaks = s.breaks_v();
        let su = u_breaks.len() - 1;
        let sv = v_breaks.len() - 1;

        let sub_samples = |spans: usize| -> usize {
            if spans <= 1 {
                8
            } else if spans <= 64 {
                4
            } else {
                2
            }
        };
        let mu = sub_samples(su);
        let mv = sub_samples(sv);

        let positions = |br: &[f64], m: usize| -> Vec<f64> {
            let mut out = Vec::with_capacity((br.len() - 1) * m + 1);
            for i in 0..(br.len() - 1) {
                for k in 0..m {
                    out.push(br[i] + (br[i + 1] - br[i]) * (k as f64) / (m as f64));
                }
            }
            out.push(br[br.len() - 1]);
            out
        };

        let lu = positions(&u_breaks, mu);
        let lv = positions(&v_breaks, mv);
        let nu = lu.len();
        let nv = lv.len();
        let mut pts = vec![V3::ZERO; nu * nv];
        // Unit normals; zero where the surface is singular.
        let mut nrm = vec![V3::ZERO; nu * nv];

        // Evaluate without periodic wrapping so both ends of a closed direction are sampled.
        let mut open = s.clone();
        open.closed_u = false;
        open.closed_v = false;
        let mut bb = Bounds3::new();
        for i in 0..nu {
            for j in 0..nv {
                let (p, du_vec, dv_vec) = open.evaluate_d1(lu[i], lv[j], true);
                pts[i * nv + j] = p;
                let n = cross(du_vec, dv_vec);
                let l = length(n);
                if l > 1e-12 * length(du_vec) * length(dv_vec) && l > 0.0 {
                    nrm[i * nv + j] = n / l;
                }
                bb.add(p);
            }
        }
        let diag = bb.diagonal().max(1e-300);

        let is_pole = |idx: &dyn Fn(usize) -> usize, n: usize| -> bool {
            let first = pts[idx(0)];
            for k in 1..n {
                if length(pts[idx(k)] - first) > 1e-9 * diag {
                    return false;
                }
            }
            true
        };
        let pole_u0 = is_pole(&|k| k, nv);
        let pole_u1 = is_pole(&|k| (nu - 1) * nv + k, nv);
        let pole_v0 = is_pole(&|k| k * nv, nu);
        let pole_v1 = is_pole(&|k| k * nv + nv - 1, nu);

        // A collapsed edge that is a hair short of a point (a cone clamped just off its apex) still
        // has derivatives, but they are rounding noise: no normal there.
        if pole_u0 {
            for n in nrm.iter_mut().take(nv) {
                *n = V3::ZERO;
            }
        }
        if pole_u1 {
            for j in 0..nv {
                nrm[(nu - 1) * nv + j] = V3::ZERO;
            }
        }
        if pole_v0 {
            for i in 0..nu {
                nrm[i * nv] = V3::ZERO;
            }
        }
        if pole_v1 {
            for i in 0..nu {
                nrm[i * nv + nv - 1] = V3::ZERO;
            }
        }

        // Divisions per span from second differences: a piece of a span cut in `n` has a sag of
        // about |S''| (span / n)^2 / 8, and |S''| (span / m)^2 is the second difference `d`.
        let tol_safe = tol.max(1e-12 * diag);
        let divisions = |d: f64, len: f64, m: usize| -> usize {
            let mut n = clamped_usize(
                ((m as f64) * (d / (8.0 * tol_safe)).sqrt()).ceil(),
                1,
                max_divisions,
            );
            if max_edge > 0.0 {
                n = n.max(clamped_usize((len / max_edge).ceil(), 1, max_divisions));
            }
            n
        };

        // Only the part of a second difference along the surface normal is a chord error; the
        // rest is the parameterization sliding within the surface. On the surface's own boundary
        // the whole of it counts, because there the curve itself is the edge of the mesh.
        // Returned by sign (towards the normal, away from it), so that bends in `u` and in `v`
        // can be told apart from a saddle, where they do not add up.
        let bend = |d: V3, at: usize, boundary: bool| -> (f64, f64) {
            let n = nrm[at];
            if boundary || (n.x == 0.0 && n.y == 0.0 && n.z == 0.0) {
                let l = length(d);
                return (l, l);
            }
            let b = dot(d, n);
            (b.max(0.0), (-b).max(0.0))
        };

        let mut du = vec![1usize; su];
        let mut dv = vec![1usize; sv];
        let mut bend_u = vec![(0.0f64, 0.0f64); su];
        let mut bend_v = vec![(0.0f64, 0.0f64); sv];
        for i in 0..su {
            let mut worst = 1usize;
            for j in 0..nv {
                let edge = j == 0 || j == nv - 1;
                let mut d = 0.0f64;
                let mut len = 0.0f64;
                for k in 0..mu {
                    let a = pts[(i * mu + k) * nv + j];
                    let b = pts[(i * mu + k + 1) * nv + j];
                    len += length(b - a);
                    if k >= 1 {
                        let z = pts[(i * mu + k - 1) * nv + j];
                        let (up, down) = bend(z - a * 2.0 + b, (i * mu + k) * nv + j, edge);
                        d = d.max(up).max(down);
                        bend_u[i] = (bend_u[i].0.max(up), bend_u[i].1.max(down));
                    }
                }
                worst = worst.max(divisions(d, len, mu));
            }
            du[i] = worst;
        }
        for j in 0..sv {
            let mut worst = 1usize;
            for i in 0..nu {
                let edge = i == 0 || i == nu - 1;
                let mut d = 0.0f64;
                let mut len = 0.0f64;
                for k in 0..mv {
                    let a = pts[i * nv + j * mv + k];
                    let b = pts[i * nv + j * mv + k + 1];
                    len += length(b - a);
                    if k >= 1 {
                        let z = pts[i * nv + j * mv + k - 1];
                        let (up, down) = bend(z - a * 2.0 + b, i * nv + j * mv + k, edge);
                        d = d.max(up).max(down);
                        bend_v[j] = (bend_v[j].0.max(up), bend_v[j].1.max(down));
                    }
                }
                worst = worst.max(divisions(d, len, mv));
            }
            dv[j] = worst;
        }

        // Twist: a bilinear cell split along a diagonal is off by |S_uv . n| du dv / 4 at its centre.
        let mut twists = vec![0.0f64; su * sv];
        for i in 0..su {
            for j in 0..sv {
                let mut twist = 0.0f64;
                for a in 0..mu {
                    for b in 0..mv {
                        let i0 = i * mu + a;
                        let j0 = j * mv + b;
                        let c00 = i0 * nv + j0;
                        let c10 = (i0 + 1) * nv + j0;
                        let c01 = i0 * nv + j0 + 1;
                        let c11 = (i0 + 1) * nv + j0 + 1;
                        let t = pts[c00] - pts[c10] - pts[c01] + pts[c11];
                        let n = nrm[c00] + nrm[c10] + nrm[c01] + nrm[c11];
                        let l = length(n);
                        let tw = if l > 1e-6 {
                            dot(t, n).abs() / l
                        } else {
                            length(t)
                        };
                        twist = twist.max(tw);
                    }
                }
                twists[i * sv + j] = twist;
                let need = ((mu * mv) as f64) * twist / (4.0 * tol_safe);
                let have = (du[i] * dv[j]) as f64;
                if need > have {
                    let f = (need / have).sqrt();
                    du[i] = clamped_usize(((du[i] as f64) * f).ceil(), 1, max_divisions);
                    dv[j] = clamped_usize(((dv[j] as f64) * f).ceil(), 1, max_divisions);
                }
            }
        }

        // The three add up along the diagonal of a cell: a triangle whose legs sag by `a` and `b`
        // is off by `a + b` (plus the twist) at the middle of its long side when both bend the
        // same way. Scale the divisions until the sum, not each part, is within the tolerance.
        let mut grow_u = vec![1.0f64; su];
        let mut grow_v = vec![1.0f64; sv];
        for i in 0..su {
            let ku = ((mu * mu) as f64) / (8.0 * tol_safe * ((du[i] * du[i]) as f64));
            for j in 0..sv {
                let kv = ((mv * mv) as f64) / (8.0 * tol_safe * ((dv[j] * dv[j]) as f64));
                let same_way =
                    (bend_u[i].0 * ku + bend_v[j].0 * kv).max(bend_u[i].1 * ku + bend_v[j].1 * kv);
                let total = same_way
                    + ((mu * mv) as f64) * twists[i * sv + j]
                        / (4.0 * tol_safe * ((du[i] * dv[j]) as f64));
                if total > 1.0 {
                    let f = total.sqrt();
                    grow_u[i] = grow_u[i].max(f);
                    grow_v[j] = grow_v[j].max(f);
                }
            }
        }
        for i in 0..su {
            if grow_u[i] > 1.0 {
                du[i] = clamped_usize(((du[i] as f64) * grow_u[i]).ceil(), 1, max_divisions);
            }
        }
        for j in 0..sv {
            if grow_v[j] > 1.0 {
                dv[j] = clamped_usize(((dv[j] as f64) * grow_v[j]).ceil(), 1, max_divisions);
            }
        }

        Self {
            surface: s.clone(),
            u0,
            u1,
            v0,
            v1,
            u_breaks,
            v_breaks,
            u_div: du,
            v_div: dv,
            lat_u: lu,
            lat_v: lv,
            lat: pts,
            scale: diag,
            pole_u0,
            pole_u1,
            pole_v0,
            pole_v1,
            bounds: bb,
        }
    }

    #[inline]
    pub fn period_u(&self) -> f64 {
        self.u1 - self.u0
    }

    #[inline]
    pub fn period_v(&self) -> f64 {
        self.v1 - self.v0
    }

    /// Grid cells of the untrimmed surface at the current divisions.
    /// A floating-point number: summed over the faces of a large model it can pass any integer.
    #[inline]
    pub fn cell_count(&self) -> f64 {
        let su: usize = self.u_div.iter().sum();
        let sv: usize = self.v_div.iter().sum();
        (su as f64) * (sv as f64)
    }

    fn lines(br: &[f64], div: &[usize]) -> Vec<f64> {
        let total: usize = div.iter().sum();
        let mut out = Vec::with_capacity(total + 1);
        for (i, &d) in div.iter().enumerate() {
            for k in 0..d {
                out.push(br[i] + (br[i + 1] - br[i]) * (k as f64) / (d as f64));
            }
        }
        out.push(br[br.len() - 1]);
        out
    }

    pub fn u_lines(&self) -> Vec<f64> {
        Self::lines(&self.u_breaks, &self.u_div)
    }

    pub fn v_lines(&self) -> Vec<f64> {
        Self::lines(&self.v_breaks, &self.v_div)
    }

    #[inline]
    fn span(br: &[f64], x: f64) -> usize {
        let mut lo = 0usize;
        let mut hi = br.len() - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if x >= br[mid] {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Target grid spacing `(du, dv)` at a (possibly unwrapped) parameter point.
    pub fn spacing(&self, p: V2) -> V2 {
        let (u, v) = self.surface.wrap(p.x, p.y);
        let i = Self::span(&self.u_breaks, u);
        let j = Self::span(&self.v_breaks, v);
        V2::new(
            (self.u_breaks[i + 1] - self.u_breaks[i]) / (self.u_div[i] as f64),
            (self.v_breaks[j + 1] - self.v_breaks[j]) / (self.v_div[j] as f64),
        )
    }

    /// The `count` lattice parameters closest to `p`, nearest first.
    pub fn seeds(&self, p: V3, count: usize) -> Vec<V2> {
        let mut best: Vec<(f64, usize)> = Vec::with_capacity(count + 1);
        for (k, &lp) in self.lat.iter().enumerate() {
            let d = length_sq(lp - p);
            if best.len() < count || d < best[best.len() - 1].0 {
                let mut at = best.len();
                while at > 0 && best[at - 1].0 > d {
                    at -= 1;
                }
                best.insert(at, (d, k));
                if best.len() > count {
                    best.pop();
                }
            }
        }
        let nv = self.lat_v.len();
        best.into_iter()
            .map(|(_, k)| V2::new(self.lat_u[k / nv], self.lat_v[k % nv]))
            .collect()
    }

    /// Damped Gauss-Newton descent on the squared distance to `p`, from `seed`.
    /// Returns the (unwrapped) parameters it stops at and the squared distance there.
    fn descend(&self, p: V3, seed: V2) -> (V2, f64) {
        let s = &self.surface;
        let ru = self.u1 - self.u0;
        let rv = self.v1 - self.v0;
        let mut u = seed.x;
        let mut v = seed.y;
        let (pt0, mut su, mut sv) = s.evaluate_d1(u, v, true);
        let mut r = pt0 - p;
        let mut f = dot(r, r);
        let stop = 1e-30 * self.scale * self.scale;
        for _ in 0..60 {
            if f <= stop {
                break;
            }
            let a = dot(su, su);
            let b = dot(su, sv);
            let c = dot(sv, sv);
            let gu = dot(su, r);
            let gv = dot(sv, r);
            let a_ok = a * ru * ru > 1e-20 * self.scale * self.scale;
            let c_ok = c * rv * rv > 1e-20 * self.scale * self.scale;
            if !a_ok && !c_ok {
                break;
            }
            let mut du = 0.0f64;
            let mut dv = 0.0f64;
            let det = a * c - b * b;
            if a_ok && c_ok && det > 1e-10 * a * c {
                du = -(c * gu - b * gv) / det;
                dv = -(a * gv - b * gu) / det;
            } else if a_ok && (!c_ok || gu * gu * c >= gv * gv * a) {
                du = -gu / a;
            } else {
                dv = -gv / c;
            }
            // Open directions stop at the boundary: a step that points outwards is dropped and
            // the other parameter is solved on its own.
            let pin_u = !s.closed_u && ((u <= self.u0 && du < 0.0) || (u >= self.u1 && du > 0.0));
            let pin_v = !s.closed_v && ((v <= self.v0 && dv < 0.0) || (v >= self.v1 && dv > 0.0));
            if pin_u && pin_v {
                break;
            }
            if pin_u {
                du = 0.0;
                dv = if c_ok { -gv / c } else { 0.0 };
                if !s.closed_v && ((v <= self.v0 && dv < 0.0) || (v >= self.v1 && dv > 0.0)) {
                    break;
                }
            } else if pin_v {
                dv = 0.0;
                du = if a_ok { -gu / a } else { 0.0 };
                if !s.closed_u && ((u <= self.u0 && du < 0.0) || (u >= self.u1 && du > 0.0)) {
                    break;
                }
            }
            if !s.closed_u {
                du = (u + du).clamp(self.u0, self.u1) - u;
            }
            if !s.closed_v {
                dv = (v + dv).clamp(self.v0, self.v1) - v;
            }
            let cap = 0.3;
            if du.abs() > cap * ru {
                du = if du < 0.0 { -cap * ru } else { cap * ru };
            }
            if dv.abs() > cap * rv {
                dv = if dv < 0.0 { -cap * rv } else { cap * rv };
            }
            if du * du * a + dv * dv * c <= 1e-30 * self.scale * self.scale {
                break;
            }
            let mut step = 1.0f64;
            let mut improved = false;
            for _ in 0..8 {
                let un = u + step * du;
                let vn = v + step * dv;
                let (pn, sun, svn) = s.evaluate_d1(un, vn, true);
                let rn = pn - p;
                let fn_val = dot(rn, rn);
                if fn_val < f {
                    u = un;
                    v = vn;
                    su = sun;
                    sv = svn;
                    r = rn;
                    f = fn_val;
                    improved = true;
                    break;
                }
                step *= 0.5;
            }
            if !improved {
                break;
            }
        }
        (V2::new(u, v), f)
    }

    /// Closest point on the surface by damped Gauss-Newton from `seed`.
    /// Returns parameters inside the domain and the remaining distance.
    pub fn project(&self, p: V3, seed: V2) -> (V2, f64) {
        let s = &self.surface;
        let (mut q, mut f) = self.descend(p, seed);
        // A descent that runs into a pole stops there: every direction along the collapsed edge
        // is the same point, so the solver cannot tell which meridian leads on. Look around.
        if f > 1e-24 * self.scale * self.scale {
            let ru = self.u1 - self.u0;
            let rv = self.v1 - self.v0;
            let mut restart: Option<V2> = None;
            let mut scan = |along_u: bool, fixed: f64, inward: f64| {
                // Step off the pole by about the remaining distance, on every lattice meridian.
                let eval_u = if along_u {
                    q.x
                } else {
                    fixed + inward * 1e-3 * ru
                };
                let eval_v = if along_u {
                    fixed + inward * 1e-3 * rv
                } else {
                    q.y
                };
                let (_, du, dv) = s.evaluate_d1(eval_u, eval_v, true);
                let speed = length(if along_u { dv } else { du }).max(1e-300);
                let range = if along_u { rv } else { ru };
                let step = (0.05 * range).min(f.sqrt() / speed);
                let mut best = f;
                let coords = if along_u { &self.lat_u } else { &self.lat_v };
                for &c in coords {
                    let cand = if along_u {
                        V2::new(c, fixed + inward * step)
                    } else {
                        V2::new(fixed + inward * step, c)
                    };
                    let d = length_sq(s.evaluate(cand.x, cand.y) - p);
                    if d < best {
                        best = d;
                        restart = Some(cand);
                    }
                }
            };
            if self.pole_v0 && q.y <= self.v0 + 1e-12 * rv {
                scan(true, self.v0, 1.0);
            }
            if self.pole_v1 && q.y >= self.v1 - 1e-12 * rv {
                scan(true, self.v1, -1.0);
            }
            if self.pole_u0 && q.x <= self.u0 + 1e-12 * ru {
                scan(false, self.u0, 1.0);
            }
            if self.pole_u1 && q.x >= self.u1 - 1e-12 * ru {
                scan(false, self.u1, -1.0);
            }
            if let Some(r_seed) = restart {
                let (q2, f2) = self.descend(p, r_seed);
                if f2 < f {
                    q = q2;
                    f = f2;
                }
            }
        }
        let (uw, vw) = s.wrap(q.x, q.y);
        (V2::new(uw, vw), f.sqrt())
    }

    /// Parameters of the surface point closest to `p`; `hint` is tried first (curve continuation).
    ///
    /// When `searching` is true and the projection from `hint` does not land on `p`, look from
    /// every other seed as well. Without it the hint's projection is the answer.
    pub fn invert(&self, p: V3, hint: Option<V2>, searching: bool) -> (V2, f64) {
        let good = 1e-7 * self.scale;
        let mut best: Option<(V2, f64)> = None;
        if let Some(h) = hint {
            let r = self.project(p, h);
            if r.1 <= good || !searching {
                return r;
            }
            best = Some(r);
        }
        for seed in self.seeds(p, 3) {
            let r = self.project(p, seed);
            if best.is_none_or(|b| r.1 < b.1) {
                best = Some(r);
            }
            if r.1 <= good {
                break;
            }
        }
        best.unwrap()
    }
}
