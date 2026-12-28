//! Core 2D/3D vector, affine transform, orthonormal frame, and bounding-box math for `lam-cad`.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V2 {
    pub x: f64,
    pub y: f64,
}

impl V2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn is_within(self, limit: f64) -> bool {
        self.x.abs() <= limit && self.y.abs() <= limit
    }
}

#[inline]
pub const fn v2(x: f64, y: f64) -> V2 {
    V2 { x, y }
}

impl Add for V2 {
    type Output = Self;
    #[inline]
    fn add(self, r: Self) -> Self {
        Self {
            x: self.x + r.x,
            y: self.y + r.y,
        }
    }
}
impl AddAssign for V2 {
    #[inline]
    fn add_assign(&mut self, r: Self) {
        self.x += r.x;
        self.y += r.y;
    }
}
impl Sub for V2 {
    type Output = Self;
    #[inline]
    fn sub(self, r: Self) -> Self {
        Self {
            x: self.x - r.x,
            y: self.y - r.y,
        }
    }
}
impl SubAssign for V2 {
    #[inline]
    fn sub_assign(&mut self, r: Self) {
        self.x -= r.x;
        self.y -= r.y;
    }
}
impl Mul<f64> for V2 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
        }
    }
}
impl Mul<V2> for f64 {
    type Output = V2;
    #[inline]
    fn mul(self, v: V2) -> V2 {
        v * self
    }
}
impl Div<f64> for V2 {
    type Output = Self;
    #[inline]
    fn div(self, s: f64) -> Self {
        Self {
            x: self.x / s,
            y: self.y / s,
        }
    }
}
impl Neg for V2 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl V3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn splat(v: f64) -> Self {
        Self { x: v, y: v, z: v }
    }

    #[inline]
    pub fn is_within(self, limit: f64) -> bool {
        self.x.abs() <= limit && self.y.abs() <= limit && self.z.abs() <= limit
    }

    #[inline]
    pub fn min(self, o: Self) -> Self {
        Self {
            x: self.x.min(o.x),
            y: self.y.min(o.y),
            z: self.z.min(o.z),
        }
    }

    #[inline]
    pub fn max(self, o: Self) -> Self {
        Self {
            x: self.x.max(o.x),
            y: self.y.max(o.y),
            z: self.z.max(o.z),
        }
    }
}

#[inline]
pub const fn v3(x: f64, y: f64, z: f64) -> V3 {
    V3 { x, y, z }
}

impl Add for V3 {
    type Output = Self;
    #[inline]
    fn add(self, r: Self) -> Self {
        Self {
            x: self.x + r.x,
            y: self.y + r.y,
            z: self.z + r.z,
        }
    }
}
impl AddAssign for V3 {
    #[inline]
    fn add_assign(&mut self, r: Self) {
        self.x += r.x;
        self.y += r.y;
        self.z += r.z;
    }
}
impl Sub for V3 {
    type Output = Self;
    #[inline]
    fn sub(self, r: Self) -> Self {
        Self {
            x: self.x - r.x,
            y: self.y - r.y,
            z: self.z - r.z,
        }
    }
}
impl SubAssign for V3 {
    #[inline]
    fn sub_assign(&mut self, r: Self) {
        self.x -= r.x;
        self.y -= r.y;
        self.z -= r.z;
    }
}
impl Mul<f64> for V3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }
}
impl Mul<V3> for f64 {
    type Output = V3;
    #[inline]
    fn mul(self, v: V3) -> V3 {
        v * self
    }
}
impl Div<f64> for V3 {
    type Output = Self;
    #[inline]
    fn div(self, s: f64) -> Self {
        Self {
            x: self.x / s,
            y: self.y / s,
            z: self.z / s,
        }
    }
}
impl Neg for V3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }
}

#[inline]
pub fn dot(a: V3, b: V3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

#[inline]
pub fn dot2(a: V2, b: V2) -> f64 {
    a.x * b.x + a.y * b.y
}

#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    V3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

#[inline]
pub fn length(a: V3) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
pub fn length2(a: V2) -> f64 {
    dot2(a, a).sqrt()
}

#[inline]
pub fn length_sq(a: V3) -> f64 {
    dot(a, a)
}

#[inline]
pub fn length2_sq(a: V2) -> f64 {
    dot2(a, a)
}

#[inline]
pub fn normalize(a: V3) -> V3 {
    let l = length(a);
    if l > 0.0 { a / l } else { a }
}

/// `x` rounded toward zero and clamped to `[lo, hi]`; NaN gives `lo`.
#[inline]
pub fn clamped_int(x: f64, lo: isize, hi: isize) -> isize {
    if !(x > lo as f64) {
        return lo;
    }
    if x >= hi as f64 {
        return hi;
    }
    x as isize
}

#[inline]
pub fn clamped_usize(x: f64, lo: usize, hi: usize) -> usize {
    clamped_int(x, lo as isize, hi as isize) as usize
}

/// Map `x` into `[lo, hi]` modulo `hi - lo`; values already inside are unchanged.
#[inline]
pub fn wrap_periodic(x: f64, lo: f64, hi: f64) -> f64 {
    let period = hi - lo;
    if !(period > 0.0) || (x >= lo && x <= hi) {
        return x;
    }
    let turns = ((x - lo) / period).floor();
    if !turns.is_finite() {
        return lo;
    }
    x - turns * period
}

/// Affine map `x -> m * x + t` (rows of `m` are `r0`, `r1`, `r2`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    pub r0: V3,
    pub r1: V3,
    pub r2: V3,
    pub t: V3,
}

impl Default for Affine {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Affine {
    pub const IDENTITY: Self = Self {
        r0: V3::new(1.0, 0.0, 0.0),
        r1: V3::new(0.0, 1.0, 0.0),
        r2: V3::new(0.0, 0.0, 1.0),
        t: V3::ZERO,
    };

    pub const fn new(r0: V3, r1: V3, r2: V3, t: V3) -> Self {
        Self { r0, r1, r2, t }
    }

    pub const fn from_columns(ex: V3, ey: V3, ez: V3, origin: V3) -> Self {
        Self {
            r0: V3::new(ex.x, ey.x, ez.x),
            r1: V3::new(ex.y, ey.y, ez.y),
            r2: V3::new(ex.z, ey.z, ez.z),
            t: origin,
        }
    }

    pub const fn translation(d: V3) -> Self {
        Self {
            r0: V3::new(1.0, 0.0, 0.0),
            r1: V3::new(0.0, 1.0, 0.0),
            r2: V3::new(0.0, 0.0, 1.0),
            t: d,
        }
    }

    pub const fn scale(s: f64) -> Self {
        Self {
            r0: V3::new(s, 0.0, 0.0),
            r1: V3::new(0.0, s, 0.0),
            r2: V3::new(0.0, 0.0, s),
            t: V3::ZERO,
        }
    }

    #[inline]
    pub fn point(&self, p: V3) -> V3 {
        V3::new(
            dot(self.r0, p) + self.t.x,
            dot(self.r1, p) + self.t.y,
            dot(self.r2, p) + self.t.z,
        )
    }

    #[inline]
    pub fn vector(&self, v: V3) -> V3 {
        V3::new(dot(self.r0, v), dot(self.r1, v), dot(self.r2, v))
    }

    #[inline]
    pub fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }

    pub fn is_within(&self, limit: f64) -> bool {
        self.r0.is_within(limit)
            && self.r1.is_within(limit)
            && self.r2.is_within(limit)
            && self.t.is_within(limit)
    }

    pub fn determinant(&self) -> f64 {
        dot(self.r0, cross(self.r1, self.r2))
    }

    /// `self * other`: apply `other` first, then `self`.
    pub fn composed(&self, other: Self) -> Self {
        let c0 = V3::new(other.r0.x, other.r1.x, other.r2.x);
        let c1 = V3::new(other.r0.y, other.r1.y, other.r2.y);
        let c2 = V3::new(other.r0.z, other.r1.z, other.r2.z);
        Self {
            r0: V3::new(dot(self.r0, c0), dot(self.r0, c1), dot(self.r0, c2)),
            r1: V3::new(dot(self.r1, c0), dot(self.r1, c1), dot(self.r1, c2)),
            r2: V3::new(dot(self.r2, c0), dot(self.r2, c1), dot(self.r2, c2)),
            t: self.point(other.t),
        }
    }

    pub fn inverse(&self) -> Option<Self> {
        let d = self.determinant();
        if !d.is_finite() || d.abs() <= 1e-300 {
            return None;
        }
        let c0 = cross(self.r1, self.r2) / d;
        let c1 = cross(self.r2, self.r0) / d;
        let c2 = cross(self.r0, self.r1) / d;
        let i0 = V3::new(c0.x, c1.x, c2.x);
        let i1 = V3::new(c0.y, c1.y, c2.y);
        let i2 = V3::new(c0.z, c1.z, c2.z);
        let it = V3::new(-dot(i0, self.t), -dot(i1, self.t), -dot(i2, self.t));
        Some(Self::new(i0, i1, i2, it))
    }
}

/// Right-handed orthonormal frame with `z` along `axis` and `x` along the normal part of `ref_dir`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub origin: V3,
    pub x: V3,
    pub y: V3,
    pub z: V3,
}

impl Frame {
    pub fn from_axis(origin: V3, axis: V3, ref_dir: Option<V3>) -> Self {
        let ez = normalize(axis);
        let mut ex = None;
        if let Some(r) = ref_dir {
            let rp = r - ez * dot(r, ez);
            if length(rp) > 1e-12 {
                ex = Some(normalize(rp));
            }
        }
        let ex = ex.unwrap_or_else(|| {
            let seed = if ez.x.abs() < 0.9 {
                V3::new(1.0, 0.0, 0.0)
            } else {
                V3::new(0.0, 1.0, 0.0)
            };
            normalize(seed - ez * dot(seed, ez))
        });
        Self {
            origin,
            x: ex,
            y: cross(ez, ex),
            z: ez,
        }
    }

    pub const fn new(origin: V3, x: V3, y: V3, z: V3) -> Self {
        Self { origin, x, y, z }
    }

    #[inline]
    pub fn local(&self, p: V3) -> V3 {
        let d = p - self.origin;
        V3::new(dot(d, self.x), dot(d, self.y), dot(d, self.z))
    }

    #[inline]
    pub fn world(&self, l: V3) -> V3 {
        self.origin + self.x * l.x + self.y * l.y + self.z * l.z
    }

    pub fn affine(&self) -> Affine {
        Affine::from_columns(self.x, self.y, self.z, self.origin)
    }
}

/// Axis-aligned 3D bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds3 {
    pub lo: V3,
    pub hi: V3,
}

impl Default for Bounds3 {
    fn default() -> Self {
        Self::new()
    }
}

impl Bounds3 {
    pub const fn new() -> Self {
        Self {
            lo: V3::splat(f64::INFINITY),
            hi: V3::splat(f64::NEG_INFINITY),
        }
    }

    #[inline]
    pub fn add(&mut self, p: V3) {
        if self.is_empty() {
            self.lo = p;
            self.hi = p;
        } else {
            self.lo = self.lo.min(p);
            self.hi = self.hi.max(p);
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        !(self.lo.x <= self.hi.x)
    }

    #[inline]
    pub fn diagonal(&self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            length(self.hi - self.lo)
        }
    }
}
