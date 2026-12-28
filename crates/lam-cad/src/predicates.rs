//! Exact planar Shewchuk geometric predicates (`orient`, `in_circle`, `signed_area`, `contains`).

use crate::math::V2;

pub struct Predicates;

impl Predicates {
    #[inline]
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let x = a + b;
        let bv = x - a;
        let av = x - bv;
        (x, (a - av) + (b - bv))
    }

    /// Twice the signed area of `a, b, c`: positive when counter-clockwise. Exact sign.
    #[inline]
    pub fn orient(a: V2, b: V2, c: V2) -> f64 {
        let l = (a.x - c.x) * (b.y - c.y);
        let r = (a.y - c.y) * (b.x - c.x);
        let det = l - r;
        if det.abs() > 3.3306690738754716e-16 * (l.abs() + r.abs()) {
            return det;
        }
        Self::orient_exact(a, b, c)
    }

    /// Exact evaluation via floating-point expansion using hardware FMA (`mul_add`).
    pub fn orient_exact(a: V2, b: V2, c: V2) -> f64 {
        let mut e = [0.0f64; 16];
        let mut n = 0usize;

        let mut add = |x: f64| {
            let mut q = x;
            let mut out = 0usize;
            for i in 0..n {
                let (s, err) = Self::two_sum(q, e[i]);
                q = s;
                if err != 0.0 {
                    e[out] = err;
                    out += 1;
                }
            }
            e[out] = q;
            n = out + 1;
        };

        let mut add_product = |x: f64, y: f64| {
            let hi = x * y;
            let lo = x.mul_add(y, -hi);
            if lo != 0.0 {
                add(lo);
            }
            add(hi);
        };

        add_product(a.x, b.y);
        add_product(-a.x, c.y);
        add_product(-c.x, b.y);
        add_product(-a.y, b.x);
        add_product(a.y, c.x);
        add_product(c.y, b.x);

        for i in (0..n).rev() {
            if e[i] != 0.0 {
                return e[i];
            }
        }
        0.0
    }

    /// Positive when `d` lies strictly inside the circle through counter-clockwise `a, b, c`.
    #[inline]
    pub fn in_circle(a: V2, b: V2, c: V2, d: V2) -> f64 {
        let ax = a.x - d.x;
        let ay = a.y - d.y;
        let bx = b.x - d.x;
        let by = b.y - d.y;
        let cx = c.x - d.x;
        let cy = c.y - d.y;
        let a2 = ax * ax + ay * ay;
        let b2 = bx * bx + by * by;
        let c2 = cx * cx + cy * cy;
        ax * (by * c2 - b2 * cy) - ay * (bx * c2 - b2 * cx) + a2 * (bx * cy - by * cx)
    }

    pub fn signed_area(ring: &[V2]) -> f64 {
        if ring.len() < 3 {
            return 0.0;
        }
        let o = ring[0];
        let mut s = 0.0;
        for i in 1..(ring.len() - 1) {
            let p = ring[i] - o;
            let q = ring[i + 1] - o;
            s += p.x * q.y - p.y * q.x;
        }
        0.5 * s
    }

    /// Even-odd point-in-ring test (half-open rule so shared vertices are counted once).
    pub fn contains(ring: &[V2], p: V2) -> bool {
        if ring.is_empty() {
            return false;
        }
        let mut inside = false;
        let mut j = ring.len() - 1;
        for i in 0..ring.len() {
            let a = ring[i];
            let b = ring[j];
            if (a.y <= p.y) != (b.y <= p.y) {
                let o = if a.y < b.y {
                    Self::orient(a, b, p)
                } else {
                    Self::orient(b, a, p)
                };
                if o > 0.0 {
                    inside = !inside;
                }
            }
            j = i;
        }
        inside
    }
}
