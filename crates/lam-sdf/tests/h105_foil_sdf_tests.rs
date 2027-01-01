//! Native Rust H105 2D/3D foil SDF verification suite & compiled Laminate C99 parity check,
//! replacing `scripts/check_sdf_foil_py.py` (Parts 1–5 & P2-2; P2-8 static `@grad -> *Primal*`
//! guard lives in `crates/lam-devtools/src/grad_primal_guard.rs`):
//!
//! 1. Chine H105 fixture contours (`lam_sdf_foil/h105_section_ref.json`, `< 1e-12`) & Horner vs
//!    Bernstein equivalence (`< 1e-15`) across all 11 sections.
//! 2. Second-order jet derivatives vs finite differences (`< 1e-6`) & leading-edge curvature continuity.
//! 3. Independent Bernstein `sdf_reference` oracle vs known normal offsets (`< 1e-10`) and
//!    ray-casting sign agreement (`0` disagreements across ~60k points).
//! 4. Kernel algorithm mirror (`h105Sdf2`: 4 seeds, 10 trust-region Newton steps, 2 starts,
//!    1 polish step) convergence & `FoilFootTol` residual (`< 1e-7`, `rel < 1e-5`, `flips == 0`).
//! 5. 3D finite-span foil planform (`Foil3D`), Sampson unit-gradient (`< 1e-12` & FD `< 1e-6`),
//!    conservative OBB lower bound (`0` violations), mirrored root interior, & bit-exact hybrid
//!    two-level brick+foil CSG OBB skip parity (`== 0.0`).
//! 6. Direct validation of compiled Laminate C99 `h105_sdf2_f64` (`bench_c`) against the
//!    independent Bernstein `sdf_reference` oracle and kernel mirror across all 11 sections
//!    (`fault=0x0`, `band_phi < 1e-11`, `band_g < 1e-7`, `out_rel < 1e-5`, `flips == 0`).

use std::env;
use std::f64::consts::PI;
use std::fs;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};

const FOOT_TOL: f64 = 1.0e-5; // `FoilFootTol` in stdlib/sdf_foil.lam

const BT: [f64; 6] = [0.095931, 0.101461, 0.207744, 0.141241, 0.214563, 0.105691];
const BNOSE: f64 = 0.199820;
const BC: [f64; 5] = [0.080249, -0.003853, 0.105852, 0.032940, 0.154909];
const C5: [f64; 6] = [1.0, 5.0, 10.0, 10.0, 5.0, 1.0];
const C4: [f64; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
const ETA_T0: f64 = 0.379438116534871;
const T0: f64 = 0.125780798001186;
const ETA_C0: f64 = 0.645935633293794;
const F0: f64 = 0.016827654576420;

const HPC: [f64; 5] = [0.080249, -0.336408, 1.162842, -1.505696, 0.753922];
const HDC: [f64; 6] = [0.080249, -0.833314, 4.497750, -10.674152, 11.298090, -4.523532];
const HPT: [f64; 6] = [0.095931, 0.027650, 1.007530, -2.735390, 2.930750, -1.220780];

#[inline(never)]
fn max_or_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        lo + u * (hi - lo)
    }

    fn normal(&mut self, mean: f64, std: f64) -> f64 {
        let u1 = self.uniform(1.0e-15, 1.0);
        let u2 = self.uniform(0.0, 2.0 * PI);
        mean + std * (-2.0 * u1.ln()).sqrt() * u2.cos()
    }
}

// ---------------------------------------------------------------------------
// Second-order Jet (value, first derivative, second derivative)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Jet {
    v: f64,
    d: f64,
    dd: f64,
}

impl Jet {
    fn c(v: f64) -> Self {
        Self { v, d: 0.0, dd: 0.0 }
    }
    fn var(v: f64) -> Self {
        Self { v, d: 1.0, dd: 0.0 }
    }
    fn recip(self) -> Self {
        let r = 1.0 / self.v;
        Self {
            v: r,
            d: -self.d * r * r,
            dd: 2.0 * self.d * self.d * r * r * r - self.dd * r * r,
        }
    }
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        Self {
            v: s,
            d: self.d / (2.0 * s),
            dd: self.dd / (2.0 * s) - self.d * self.d / (4.0 * s * s * s),
        }
    }
    fn powi(self, n: usize) -> Self {
        let mut r = Self::c(1.0);
        for _ in 0..n {
            r = r * self;
        }
        r
    }
}

impl Add for Jet {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self { v: self.v + rhs.v, d: self.d + rhs.d, dd: self.dd + rhs.dd }
    }
}
impl Sub for Jet {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self { v: self.v - rhs.v, d: self.d - rhs.d, dd: self.dd - rhs.dd }
    }
}
impl Neg for Jet {
    type Output = Self;
    fn neg(self) -> Self {
        Self { v: -self.v, d: -self.d, dd: -self.dd }
    }
}
impl Mul for Jet {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            d: self.d * rhs.v + self.v * rhs.d,
            dd: self.dd * rhs.v + 2.0 * self.d * rhs.d + self.v * rhs.dd,
        }
    }
}
impl Div for Jet {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        self * rhs.recip()
    }
}

// ---------------------------------------------------------------------------
// H105 Section (Horner mirror of stdlib/sdf_foil.lam + independent Bernstein)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct H105Kw {
    thickness: f64,
    x_thickness: f64,
    camber: f64,
    x_camber: f64,
    le_radius: Option<f64>,
    te_wedge_deg: Option<f64>,
    le_camber_deg: Option<f64>,
    te_camber_deg: Option<f64>,
    te_thickness: f64,
}

impl Default for H105Kw {
    fn default() -> Self {
        Self {
            thickness: T0,
            x_thickness: ETA_T0,
            camber: F0,
            x_camber: ETA_C0,
            le_radius: None,
            te_wedge_deg: None,
            le_camber_deg: None,
            te_camber_deg: None,
            te_thickness: 0.0,
        }
    }
}

impl H105Kw {
    fn lam_params(&self) -> [f64; 13] {
        let (le_r, has_le_r) = self.le_radius.map_or((0.0, 0.0), |v| (v, 1.0));
        let (te_w, has_te_w) = self.te_wedge_deg.map_or((0.0, 0.0), |v| (v.to_radians(), 1.0));
        let (le_a, has_le_a) = self.le_camber_deg.map_or((0.0, 0.0), |v| (v.to_radians(), 1.0));
        let (te_a, has_te_a) = self.te_camber_deg.map_or((0.0, 0.0), |v| (v.to_radians(), 1.0));
        [
            self.thickness,
            self.x_thickness,
            self.camber,
            self.x_camber,
            le_r,
            te_w,
            le_a,
            te_a,
            self.te_thickness,
            has_le_r,
            has_te_w,
            has_le_a,
            has_te_a,
        ]
    }
}

#[derive(Clone, Copy, Debug)]
struct H105 {
    te_thickness: f64,
    g_c: f64,
    s_c: f64,
    dm_le: f64,
    dm_te: f64,
    g_t: f64,
    s_t: f64,
    da_le: f64,
    ds_te: f64,
}

impl H105 {
    fn new(kw: H105Kw) -> Self {
        let g_c = (ETA_C0 * (1.0 - kw.x_camber)) / (kw.x_camber * (1.0 - ETA_C0));
        let s_c = kw.camber / F0;
        let t_le = kw
            .le_camber_deg
            .map_or(g_c * s_c * BC[0], |deg| deg.to_radians().tan());
        let t_te = kw
            .te_camber_deg
            .map_or(-(s_c * BC[4]) / g_c, |deg| deg.to_radians().tan());
        let dm_le = t_le / g_c - s_c * BC[0];
        let dm_te = -g_c * t_te - s_c * BC[4];

        let g_t = (ETA_T0 * (1.0 - kw.x_thickness)) / (kw.x_thickness * (1.0 - ETA_T0));
        let s_t = kw.thickness / T0;
        let cos_le = 1.0 / 1.0_f64.hypot(t_le);
        let da_le = if let Some(le_r) = kw.le_radius {
            let b0 = (2.0 * le_r.max(1.0e-12) / cos_le).sqrt();
            b0 / g_t.sqrt() - s_t * BT[0]
        } else {
            0.0
        };
        let ds_te = if let Some(te_w) = kw.te_wedge_deg {
            let th = (0.5 * te_w.to_radians()).tan();
            g_t * (th + 0.5 * kw.te_thickness) - s_t * BT[5]
        } else {
            0.0
        };
        Self {
            te_thickness: kw.te_thickness,
            g_c,
            s_c,
            dm_le,
            dm_te,
            g_t,
            s_t,
            da_le,
            ds_te,
        }
    }

    fn camber_line_horner_jet(&self, xi: Jet) -> (Jet, Jet) {
        let g = self.g_c;
        let den = Jet::c(1.0) + Jet::c(g - 1.0) * xi;
        let inv_den = den.recip();
        let eta = Jet::c(g) * xi * inv_den;
        let deta = Jet::c(g) * (inv_den * inv_den);
        let ev = eta.v;
        let om_v = 1.0 - ev;
        let s_v = (((HPC[4] * ev + HPC[3]) * ev + HPC[2]) * ev + HPC[1]) * ev + HPC[0];
        let ds = ((((Jet::c(HDC[5]) * eta + Jet::c(HDC[4])) * eta + Jet::c(HDC[3])) * eta
            + Jet::c(HDC[2]))
            * eta
            + Jet::c(HDC[1]))
            * eta
            + Jet::c(HDC[0]);
        let is_l = ev <= ETA_C0;
        let w = eta * Jet::c(if is_l { -1.0 / ETA_C0 } else { 1.0 / (1.0 - ETA_C0) })
            + Jet::c(if is_l { 1.0 } else { -ETA_C0 / (1.0 - ETA_C0) });
        let w2 = w * w;
        let wv = w.v;
        let w2v = w2.v;
        let yc_v = (ev * om_v * s_v) * self.s_c
            + (if is_l { ev * self.dm_le } else { om_v * self.dm_te }) * (w2v * wv);
        let dyc = (ds * Jet::c(self.s_c)
            + (w2 * (Jet::c(4.0) * w - Jet::c(3.0)))
                * Jet::c(if is_l { self.dm_le } else { -self.dm_te }))
            * deta;
        let yc = Jet {
            v: yc_v,
            d: dyc.v * xi.d,
            dd: dyc.d * xi.d + dyc.v * xi.dd,
        };
        (yc, dyc)
    }

    fn camber_line_bernstein_jet(&self, xi: Jet) -> (Jet, Jet) {
        let g = self.g_c;
        let den = Jet::c(1.0) + Jet::c(g - 1.0) * xi;
        let eta = Jet::c(g) * xi / den;
        let deta = Jet::c(g) / (den * den);
        let om = Jet::c(1.0) - eta;
        let mut s = Jet::c(0.0);
        let mut ds = Jet::c(0.0);
        for k in 0..5 {
            let b = Jet::c(BC[k] * C4[k]) * eta.powi(k) * om.powi(4 - k);
            s = s + b;
            ds = ds + b * (Jet::c(k as f64 + 1.0) - Jet::c(6.0) * eta);
        }
        let mut yc = Jet::c(self.s_c) * (eta * om * s);
        let mut dyc = Jet::c(self.s_c) * ds;
        if eta.v <= ETA_C0 {
            let q = Jet::c(1.0) - eta / Jet::c(ETA_C0);
            yc = yc + Jet::c(self.dm_le) * eta * q * q * q;
            dyc = dyc + Jet::c(self.dm_le) * q * q * (Jet::c(1.0) - Jet::c(4.0 / ETA_C0) * eta);
        } else {
            let sg = (eta - Jet::c(ETA_C0)) / Jet::c(1.0 - ETA_C0);
            yc = yc + Jet::c(self.dm_te) * om * sg * sg * sg;
            dyc = dyc + Jet::c(self.dm_te) * sg * sg * (Jet::c(3.0) - Jet::c(4.0) * sg);
        }
        (yc, dyc * deta)
    }

    fn signed_half_thickness_horner_jet(&self, u: Jet) -> Jet {
        let g = self.g_t;
        let xi = u * u;
        let den = Jet::c(1.0) + Jet::c(g - 1.0) * xi;
        let inv_den = den.recip();
        let eta = Jet::c(g) * xi * inv_den;
        let om = Jet::c(1.0) - eta;
        let sgn = if u.v >= 0.0 { 1.0 } else { -1.0 };
        let sse = u * (Jet::c(g) * inv_den).sqrt();
        let om3 = om * om * om;
        let s = ((((Jet::c(HPT[5]) * eta + Jet::c(HPT[4])) * eta + Jet::c(HPT[3])) * eta
            + Jet::c(HPT[2]))
            * eta
            + Jet::c(HPT[1]))
            * eta
            + Jet::c(HPT[0]);
        let y = (sse * om * s + (eta * om3 * om3) * Jet::c(sgn * BNOSE)) * Jet::c(self.s_t)
            + xi * Jet::c(sgn * 0.5 * self.te_thickness);
        let is_l = eta.v <= ETA_T0;
        let w = eta * Jet::c(if is_l { -1.0 / ETA_T0 } else { 1.0 / (1.0 - ETA_T0) })
            + Jet::c(if is_l { 1.0 } else { -ETA_T0 / (1.0 - ETA_T0) });
        let w3 = w * w * w;
        let m_base = if is_l { sse } else { om };
        y + (m_base * w3) * Jet::c(if is_l { self.da_le } else { sgn * self.ds_te })
    }

    fn signed_half_thickness_bernstein_jet(&self, u: Jet) -> Jet {
        let g = self.g_t;
        let xi = u * u;
        let den = Jet::c(1.0) + Jet::c(g - 1.0) * xi;
        let eta = Jet::c(g) * xi / den;
        let om = Jet::c(1.0) - eta;
        let sgn = if u.v >= 0.0 { 1.0 } else { -1.0 };
        let su_sqrt_eta = u * (Jet::c(g) / den).sqrt();
        let mut s = Jet::c(0.0);
        for k in 0..6 {
            s = s + Jet::c(BT[k] * C5[k]) * eta.powi(k) * om.powi(5 - k);
        }
        let mut y = Jet::c(self.s_t)
            * (su_sqrt_eta * om * s + Jet::c(sgn * BNOSE) * eta * om.powi(6));
        y = y + Jet::c(sgn * 0.5 * self.te_thickness) * xi;
        if eta.v <= ETA_T0 {
            let q = Jet::c(1.0) - eta / Jet::c(ETA_T0);
            y = y + Jet::c(self.da_le) * su_sqrt_eta * q * q * q;
        } else {
            let sg = (eta - Jet::c(ETA_T0)) / Jet::c(1.0 - ETA_T0);
            y = y + Jet::c(sgn * self.ds_te) * om * sg * sg * sg;
        }
        y
    }

    fn p_horner_jet(&self, u: Jet) -> (Jet, Jet) {
        let xi = u * u;
        let (yc, dyc) = self.camber_line_horner_jet(xi);
        let y = self.signed_half_thickness_horner_jet(u);
        let inv_h = (Jet::c(1.0) + dyc * dyc).sqrt().recip();
        (xi - y * dyc * inv_h, yc + y * inv_h)
    }

    fn p_bernstein_jet(&self, u: Jet) -> (Jet, Jet) {
        let xi = u * u;
        let (yc, dyc) = self.camber_line_bernstein_jet(xi);
        let y = self.signed_half_thickness_bernstein_jet(u);
        let h = (Jet::c(1.0) + dyc * dyc).sqrt();
        (xi - y * dyc / h, yc + y / h)
    }

    fn p_horner(&self, u: f64) -> [f64; 2] {
        let (x, z) = self.p_horner_jet(Jet::c(u));
        [x.v, z.v]
    }

    fn p_bernstein(&self, u: f64) -> [f64; 2] {
        let (x, z) = self.p_bernstein_jet(Jet::c(u));
        [x.v, z.v]
    }

    fn te_meta(&self) -> ([f64; 2], [f64; 2], [f64; 2], f64, [f64; 2]) {
        let dyc = -(self.s_c * BC[4] + self.dm_te) / self.g_c;
        let inv_h = 1.0 / (1.0 + dyc * dyc).sqrt();
        let half_te = 0.5 * self.te_thickness;
        let dx_te = half_te * dyc * inv_h;
        let dz_te = half_te * inv_h;
        let p_u = [1.0 - dx_te, dz_te];
        let p_l = [1.0 + dx_te, -dz_te];
        let t_unit = [dyc * inv_h, -inv_h];
        let tl = self.te_thickness.max(1.0e-12);
        let n_seg = [inv_h, dyc * inv_h];
        (p_u, p_l, t_unit, tl, n_seg)
    }

    fn contour(&self, n: usize) -> Vec<[f64; 2]> {
        let xi: Vec<f64> = (0..=n)
            .map(|k| 0.5 * (1.0 - (PI * (k as f64) / (n as f64)).cos()))
            .collect();
        let mut pts = Vec::with_capacity(2 * n + 1);
        for k in (1..=n).rev() {
            pts.push(self.p_horner(-xi[k].sqrt()));
        }
        for k in 0..=n {
            pts.push(self.p_horner(xi[k].sqrt()));
        }
        pts
    }
}

fn foot_newton_ref(sec: &H105, q: [f64; 2], mut u: f64, steps: usize) -> f64 {
    let mut b = 0.25;
    let mut fprev = 0.0;
    for _ in 0..steps {
        let (x, z) = sec.p_bernstein_jet(Jet::var(u));
        let (rx, rz) = (x.v - q[0], z.v - q[1]);
        let f = rx * x.d + rz * z.d;
        let s2 = x.d * x.d + z.d * z.d;
        let fp = s2 + rx * x.dd + rz * z.dd;
        if f * fprev < 0.0 {
            b *= 0.5;
        }
        fprev = f;
        let du = if fp > 1.0e-14 * s2 {
            (-f / fp).clamp(-b, b)
        } else if f >= 0.0 {
            -b
        } else {
            b
        };
        u = (u + du).clamp(-1.0, 1.0);
        if du.abs() < 1.0e-15 {
            break;
        }
    }
    u
}

fn foot_newton_kernel(sec: &H105, q: [f64; 2], mut u: f64, steps: usize, b0: f64) -> f64 {
    let mut b = b0;
    let mut du_prev = 0.0;
    let mut done = false;
    for _ in 0..steps {
        let du = if done {
            0.0
        } else {
            let (x, z) = sec.p_horner_jet(Jet::var(u));
            let (rx, rz) = (x.v - q[0], z.v - q[1]);
            let f = rx * x.d + rz * z.d;
            let s2 = x.d * x.d + z.d * z.d;
            let fp = s2 + rx * x.dd + rz * z.dd;
            let b_n = if (-f) * du_prev < 0.0 { 0.5 * b } else { b };
            if fp > 1.0e-12 * s2 {
                (-f / fp).clamp(-b_n, b_n)
            } else if f >= 0.0 {
                -b_n
            } else {
                b_n
            }
        };
        let u_next = (u + du).clamp(-1.0, 1.0);
        let b_next = if du * du_prev < 0.0 { 0.5 * b } else { b };
        done = done || (u_next - u).abs() < 1.0e-12;
        u = u_next;
        b = b_next;
        du_prev = du;
    }
    u
}

fn foot_polish(sec: &H105, q: [f64; 2], u: f64) -> f64 {
    if u.abs() >= 1.0 {
        return u;
    }
    let (x, z) = sec.p_horner_jet(Jet::var(u));
    let (rx, rz) = (x.v - q[0], z.v - q[1]);
    let f = rx * x.d + rz * z.d;
    let s2 = x.d * x.d + z.d * z.d;
    let fp = s2 + rx * x.dd + rz * z.dd;
    if fp > 1.0e-12 * s2 {
        let du = (-f / fp).clamp(-0.05, 0.05);
        (u + du).clamp(-1.0, 1.0)
    } else {
        u
    }
}

fn foot_residual(sec: &H105, q: [f64; 2], u: f64) -> f64 {
    if u.abs() >= 1.0 {
        return 0.0;
    }
    let (x, z) = sec.p_horner_jet(Jet::var(u));
    let (rx, rz) = (x.v - q[0], z.v - q[1]);
    (rx * x.d + rz * z.d) / (x.d.hypot(z.d) * rx.hypot(rz).max(1.0))
}

fn classify(sec: &H105, q: [f64; 2], u: f64, d2_floor: f64, use_bernstein: bool) -> (f64, [f64; 2]) {
    let eval = |uu: f64| {
        if use_bernstein {
            sec.p_bernstein_jet(Jet::var(uu))
        } else {
            sec.p_horner_jet(Jet::var(uu))
        }
    };
    let nrm = |uu: f64| {
        let (a, b) = eval(uu);
        let l = a.d.hypot(b.d);
        [-b.d / l, a.d / l]
    };
    let (x, z) = eval(u);
    let (dx, dz) = (q[0] - x.v, q[1] - z.v);
    if u.abs() < 1.0 {
        let n = nrm(u);
        return (dx * n[0] + dz * n[1], n);
    }
    let n1 = nrm(u);
    let n2 = if sec.te_thickness > 0.0 {
        sec.te_meta().4
    } else {
        nrm(-u)
    };
    let inside = (dx * n1[0] + dz * n1[1] < 0.0) && (dx * n2[0] + dz * n2[1] < 0.0);
    let s = if inside { -1.0 } else { 1.0 };
    let d = (dx * dx + dz * dz).max(d2_floor).sqrt();
    (s * d, [s * dx / d, s * dz / d])
}

fn with_te(sec: &H105, q: [f64; 2], phi: f64, g: [f64; 2]) -> (f64, [f64; 2], bool, f64) {
    if sec.te_thickness <= 0.0 {
        return (phi, g, false, 0.0);
    }
    let (p_u, _, t_unit, tl, n_seg) = sec.te_meta();
    let (dx, dz) = (q[0] - p_u[0], q[1] - p_u[1]);
    let w = ((dx * t_unit[0] + dz * t_unit[1]) / tl).clamp(0.0, 1.0);
    let phi_seg = dx * n_seg[0] + dz * n_seg[1];
    if phi_seg.abs() < phi.abs() && w > 0.0 && w < 1.0 {
        (phi_seg, n_seg, true, w)
    } else {
        (phi, g, false, 0.0)
    }
}

struct RefOracle {
    sec: H105,
    u_grid: Vec<f64>,
    pts: Vec<[f64; 2]>,
}

impl RefOracle {
    fn new(sec: H105) -> Self {
        let n = 8001usize;
        let u_grid: Vec<f64> = (0..n)
            .map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let pts: Vec<[f64; 2]> = u_grid.iter().map(|&u| sec.p_bernstein(u)).collect();
        Self { sec, u_grid, pts }
    }

    fn eval(&self, q: [f64; 2]) -> (f64, [f64; 2]) {
        let mid = self.u_grid.len() / 2;
        let mut best_e = f64::INFINITY;
        let mut best_u = 0.0;
        for (lo, hi) in [(0, mid + 1), (mid, self.u_grid.len())] {
            let mut bi = lo;
            let mut bd2 = f64::INFINITY;
            for i in lo..hi {
                let dx = self.pts[i][0] - q[0];
                let dz = self.pts[i][1] - q[1];
                let d2 = dx * dx + dz * dz;
                if d2 < bd2 {
                    bd2 = d2;
                    bi = i;
                }
            }
            let u = foot_newton_ref(&self.sec, q, self.u_grid[bi], 50);
            let p = self.sec.p_bernstein(u);
            let e = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
            if e < best_e {
                best_e = e;
                best_u = u;
            }
        }
        let (phi, g) = classify(&self.sec, q, best_u, 1.0e-28, true);
        let (phi, g, _, _) = with_te(&self.sec, q, phi, g);
        (phi, g)
    }
}

fn sdf_kernel_with_foot(
    sec: &H105,
    q: [f64; 2],
    seeds: usize,
    newton_steps: usize,
    starts: usize,
) -> (f64, [f64; 2], f64, bool, f64) {
    let d2 = |u: f64| {
        let p = sec.p_horner(u);
        (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)
    };
    let mut best_e = f64::INFINITY;
    let mut best_u = 0.0;
    for side in [1.0_f64, -1.0] {
        let mut us: Vec<f64> = (0..seeds)
            .map(|k| side * (k as f64 + 0.5) / (seeds as f64))
            .collect();
        us.sort_by(|&a, &b| d2(a).total_cmp(&d2(b)));
        for &u0 in us.iter().take(starts) {
            let u = foot_newton_kernel(sec, q, u0, newton_steps, 1.0 / (seeds as f64));
            let e = d2(u);
            if e < best_e {
                best_e = e;
                best_u = u;
            }
        }
    }
    for uc in [1.0_f64, -1.0] {
        let e = d2(uc);
        if e < best_e {
            best_e = e;
            best_u = uc;
        }
    }
    let u = foot_polish(sec, q, best_u);
    let (phi_c, g_c) = classify(sec, q, u, 1.0e-24, false);
    let (phi, g, use_seg, w_seg) = with_te(sec, q, phi_c, g_c);
    (phi, g, u, use_seg, w_seg)
}

fn evolute_points(sec: &H105, rng: &mut Rng, n: usize) -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    for _ in 0..n {
        let u = rng.uniform(-0.999, 0.999);
        let (x, z) = sec.p_horner_jet(Jet::var(u));
        let l = x.d.hypot(z.d);
        let k_out = (z.d * x.dd - x.d * z.dd) / (l * l * l);
        if k_out >= 0.0 || -1.0 / k_out > 60.0 {
            continue;
        }
        let r = -1.0 / k_out;
        for _ in 0..3 {
            let f = rng.uniform(0.7, 2.0);
            out.push([x.v - f * r * z.d / l, z.v + f * r * x.d / l]);
        }
    }
    out
}

fn winding_inside(poly: &[[f64; 2]], q: [f64; 2]) -> bool {
    let n = poly.len();
    let mut count = 0usize;
    for i in 0..n {
        let j = (i + 1) % n;
        let (x1, z1) = (poly[i][0], poly[i][1]);
        let (x2, z2) = (poly[j][0], poly[j][1]);
        if (z1 > q[1]) != (z2 > q[1]) && q[0] < (x2 - x1) * (q[1] - z1) / (z2 - z1 + 1.0e-300) + x1 {
            count += 1;
        }
    }
    count % 2 == 1
}

fn all_test_sections() -> Vec<(&'static str, H105Kw)> {
    vec![
        ("baseline", H105Kw::default()),
        (
            "thick18_camber4",
            H105Kw {
                thickness: 0.18,
                camber: 0.04,
                x_camber: 0.75,
                ..Default::default()
            },
        ),
        (
            "thin08",
            H105Kw {
                thickness: 0.08,
                camber: 0.01,
                ..Default::default()
            },
        ),
        (
            "symmetric12",
            H105Kw {
                thickness: 0.12,
                camber: 0.0,
                ..Default::default()
            },
        ),
        (
            "te_thick_1pct",
            H105Kw {
                thickness: 0.12,
                te_thickness: 0.01,
                ..Default::default()
            },
        ),
        (
            "te_thick_thin",
            H105Kw {
                thickness: 0.12,
                camber: 0.025,
                te_thickness: 0.0002,
                ..Default::default()
            },
        ),
        (
            "morphed_full",
            H105Kw {
                thickness: 0.11,
                x_thickness: 0.41,
                camber: 0.022,
                x_camber: 0.61,
                le_radius: Some(0.0052),
                te_wedge_deg: Some(11.0),
                le_camber_deg: Some(3.5),
                te_camber_deg: Some(-5.5),
                te_thickness: 0.0,
            },
        ),
        (
            "te_camber0",
            H105Kw {
                te_camber_deg: Some(0.0),
                ..Default::default()
            },
        ),
        (
            "te_camber2",
            H105Kw {
                te_camber_deg: Some(2.0),
                ..Default::default()
            },
        ),
        (
            "reflex",
            H105Kw {
                thickness: 0.12,
                camber: 0.02,
                le_camber_deg: Some(-5.0),
                te_camber_deg: Some(5.0),
                ..Default::default()
            },
        ),
        (
            "reflex_thin",
            H105Kw {
                thickness: 0.08,
                camber: 0.02,
                le_camber_deg: Some(-5.0),
                te_camber_deg: Some(8.0),
                ..Default::default()
            },
        ),
    ]
}

// ---------------------------------------------------------------------------
// 3D Foil Planform, OBB Lower Bound & Hybrid Two-Level Brick + Foil CSG
// ---------------------------------------------------------------------------

type Mat3 = [[f64; 3]; 3];

fn quat_to_rot_transpose(q: [f64; 4]) -> Mat3 {
    let [w, x, y, z] = q;
    let r00 = 1.0 - 2.0 * (y * y + z * z);
    let r01 = 2.0 * (x * y - w * z);
    let r02 = 2.0 * (x * z + w * y);
    let r10 = 2.0 * (x * y + w * z);
    let r11 = 1.0 - 2.0 * (x * x + z * z);
    let r12 = 2.0 * (y * z - w * x);
    let r20 = 2.0 * (x * z - w * y);
    let r21 = 2.0 * (y * z + w * x);
    let r22 = 1.0 - 2.0 * (x * x + y * y);
    [[r00, r10, r20], [r01, r11, r21], [r02, r12, r22]]
}

fn mat3_mul_vec(m: Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_t_mul_vec(m: Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

fn fold_axis_full(coord: f64, sym_val: f64, demi: f64) -> (f64, f64) {
    let d_outer = coord - sym_val;
    let (c1, f1) = if d_outer < 0.0 {
        (sym_val - d_outer, -1.0)
    } else {
        (coord, 1.0)
    };
    let c2 = c1 - demi;
    let delta = c2 - sym_val;
    if delta < 0.0 {
        (sym_val - delta, -f1)
    } else {
        (c2, f1)
    }
}

fn fold_body_point(b_pt: [f64; 3], sym_axis: i32, sym_val: f64, demi: f64) -> ([f64; 3], [f64; 3]) {
    let mut out = b_pt;
    let mut flips = [1.0; 3];
    if (0..=2).contains(&sym_axis) {
        let ax = sym_axis as usize;
        let (c, f) = fold_axis_full(out[ax], sym_val, demi);
        out[ax] = c;
        flips[ax] = f;
    }
    (out, flips)
}

fn overshoot(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        v - lo
    } else if v > hi {
        v - hi
    } else {
        0.0
    }
}

fn resolve_deriv_s(p_list: [f64; 13], sec: &H105, d_thick_tip: f64, d_camb_tip: f64) -> [f64; 6] {
    let le_r = p_list[4];
    let le_a = p_list[6];
    let has_le_r = p_list[9] > 0.5;
    let has_te_w = p_list[10] > 0.5;
    let has_le_a = p_list[11] > 0.5;
    let has_te_a = p_list[12] > 0.5;
    let ds_c = d_camb_tip / F0;
    let ds_t = d_thick_tip / T0;
    let t_le = if has_le_a { le_a.tan() } else { sec.g_c * sec.s_c * BC[0] };
    let dt_le = if has_le_a { 0.0 } else { sec.g_c * ds_c * BC[0] };
    let dt_te = if has_te_a { 0.0 } else { -(ds_c * BC[4]) / sec.g_c };
    let ddm_le = dt_le / sec.g_c - ds_c * BC[0];
    let ddm_te = -(sec.g_c * dt_te) - ds_c * BC[4];
    let cos_le = 1.0 / (1.0 + t_le * t_le).sqrt();
    let b0 = (2.0 * le_r.max(1.0e-12) / cos_le).sqrt();
    let db0 = b0 * (0.5 * t_le * dt_le / (1.0 + t_le * t_le));
    let dda_le = if has_le_r {
        db0 / sec.g_t.sqrt() - ds_t * BT[0]
    } else {
        0.0
    };
    let dds_te = if has_te_w { -ds_t * BT[5] } else { 0.0 };
    [ds_t, dda_le, dds_te, ds_c, ddm_le, ddm_te]
}

fn point_deriv_s(sec: &H105, dc: [f64; 6], u: f64) -> [f64; 2] {
    let [ds_t, dda_le, dds_te, ds_c, ddm_le, ddm_te] = dc;
    let xi = u * u;
    let den_c = 1.0 + (sec.g_c - 1.0) * xi;
    let inv_den_c = 1.0 / den_c;
    let eta_c = (sec.g_c * xi) * inv_den_c;
    let deta_c = sec.g_c * (inv_den_c * inv_den_c);
    let om_c = 1.0 - eta_c;
    let s_c_base = (((HPC[4] * eta_c + HPC[3]) * eta_c + HPC[2]) * eta_c + HPC[1]) * eta_c + HPC[0];
    let ds_c_base = ((((HDC[5] * eta_c + HDC[4]) * eta_c + HDC[3]) * eta_c + HDC[2]) * eta_c + HDC[1])
        * eta_c
        + HDC[0];
    let is_lc = eta_c <= ETA_C0;
    let w_c = eta_c * (if is_lc { -1.0 / ETA_C0 } else { 1.0 / (1.0 - ETA_C0) })
        + (if is_lc { 1.0 } else { -ETA_C0 / (1.0 - ETA_C0) });
    let w_c2 = w_c * w_c;
    let m_yc = (if is_lc { eta_c } else { om_c }) * (w_c2 * w_c);
    let m_dyc = w_c2 * (if is_lc { 4.0 * w_c - 3.0 } else { 3.0 - 4.0 * w_c });
    let dyc = (ds_c_base * sec.s_c + m_dyc * (if is_lc { sec.dm_le } else { sec.dm_te })) * deta_c;
    let d_yc_ds =
        (eta_c * om_c * s_c_base) * ds_c + m_yc * (if is_lc { ddm_le } else { ddm_te });
    let d_dyc_ds =
        (ds_c_base * ds_c + m_dyc * (if is_lc { ddm_le } else { ddm_te })) * deta_c;

    let den_t = 1.0 + (sec.g_t - 1.0) * xi;
    let inv_den_t = 1.0 / den_t;
    let eta_t = (sec.g_t * xi) * inv_den_t;
    let om_t = 1.0 - eta_t;
    let sgn = if u >= 0.0 { 1.0 } else { -1.0 };
    let sse = u * (sec.g_t * inv_den_t).sqrt();
    let om_t3 = om_t * om_t * om_t;
    let s_t_base = ((((HPT[5] * eta_t + HPT[4]) * eta_t + HPT[3]) * eta_t + HPT[2]) * eta_t + HPT[1])
        * eta_t
        + HPT[0];
    let y_t_base = sse * om_t * s_t_base + (eta_t * om_t3 * om_t3) * (sgn * BNOSE);
    let is_lt = eta_t <= ETA_T0;
    let w_t = eta_t * (if is_lt { -1.0 / ETA_T0 } else { 1.0 / (1.0 - ETA_T0) })
        + (if is_lt { 1.0 } else { -ETA_T0 / (1.0 - ETA_T0) });
    let m_yt = (if is_lt { sse } else { om_t * sgn }) * (w_t * w_t * w_t);
    let y_s = y_t_base * sec.s_t
        + xi * (sgn * 0.5 * sec.te_thickness)
        + m_yt * (if is_lt { sec.da_le } else { sec.ds_te });
    let d_ys_ds = y_t_base * ds_t + m_yt * (if is_lt { dda_le } else { dds_te });

    let h2 = 1.0 + dyc * dyc;
    let inv_h = 1.0 / h2.sqrt();
    let inv_h3 = inv_h / h2;
    [
        -(d_ys_ds * dyc * inv_h + y_s * d_dyc_ds * inv_h3),
        d_yc_ds + d_ys_ds * inv_h - y_s * dyc * d_dyc_ds * inv_h3,
    ]
}

#[derive(Clone, Copy)]
struct Foil3D {
    section: H105Kw,
    span_min: f64,
    span_max: f64,
    chord_root: f64,
    chord_tip: f64,
    sweep_tip: f64,
    dihedral_tip: f64,
    twist_root: f64,
    twist_tip: f64,
    d_thickness_tip: f64,
    d_camber_tip: f64,
    tip_radius: f64,
    cap_min: bool,
    mount_origin: [f64; 3],
    mount_quat: [f64; 4],
    sym_axis: i32,
    sym_value: f64,
    demi_off: f64,
    csg_op: i32,
    smooth_k: f64,
    active: bool,
}

impl Foil3D {
    fn box_spec(&self) -> ([f64; 3], [f64; 3], f64) {
        let p = self.section.lam_params();
        let (thickness, camber, te_thk) = (p[0], p[2], p[8]);
        let span_len = (self.span_max - self.span_min).max(1.0e-12);
        let c_max = self.chord_root.max(self.chord_tip).max(1.0e-12);
        let max_t = thickness
            .abs()
            .max((thickness + self.d_thickness_tip).abs())
            + 0.5 * te_thk.abs();
        let max_c = camber.abs().max((camber + self.d_camber_tip).abs());
        let x_piv0 = 0.25 * self.chord_root;
        let x_piv1 = self.sweep_tip + 0.25 * self.chord_tip;
        let z_piv0 = 0.0_f64;
        let z_piv1 = self.dihedral_tip;
        let rx = 0.85 * c_max;
        let rz = (0.18 + 0.85 * max_t + 1.5 * max_c) * c_max;
        let d_twist_abs = (self.twist_tip - self.twist_root).abs();
        let sin_end = self.twist_root.sin().abs().max(self.twist_tip.sin().abs());
        let sin_max = if d_twist_abs > 0.5 { 1.0 } else { sin_end };
        let ex_half = rx + rz * sin_max;
        let ez_half = rz + rx * sin_max;
        let min_pt = [
            x_piv0.min(x_piv1) - ex_half,
            self.span_min,
            z_piv0.min(z_piv1) - ez_half,
        ];
        let max_pt = [
            x_piv0.max(x_piv1) + ex_half,
            self.span_max,
            z_piv0.max(z_piv1) + ez_half,
        ];
        let d_chord = self.chord_tip - self.chord_root;
        let dx_piv_ds = self.sweep_tip + 0.25 * d_chord;
        let piv_slope = dx_piv_ds.hypot(self.dihedral_tip);
        let morph_bound =
            c_max * (1.2 * self.d_thickness_tip.abs() + 2.5 * self.d_camber_tip.abs());
        let slope_bound =
            (piv_slope + 0.90 * d_chord.abs() + 0.90 * c_max * d_twist_abs + morph_bound) / span_len;
        let inv_lip = 1.0 / (1.0 + slope_bound * slope_bound).sqrt();
        (min_pt, max_pt, inv_lip)
    }

    fn box_dist_body(&self, craft_body_pt: [f64; 3]) -> f64 {
        let (min_pt, max_pt, inv_lip) = self.box_spec();
        let mount_rot_t = quat_to_rot_transpose(self.mount_quat);
        let (b_fold, _) = fold_body_point(craft_body_pt, self.sym_axis, self.sym_value, self.demi_off);
        let rel = [
            b_fold[0] - self.mount_origin[0],
            b_fold[1] - self.mount_origin[1],
            b_fold[2] - self.mount_origin[2],
        ];
        let p_foil = mat3_mul_vec(mount_rot_t, rel);
        let ex = overshoot(p_foil[0], min_pt[0], max_pt[0]);
        let ey = if self.cap_min {
            overshoot(p_foil[1], min_pt[1], max_pt[1])
        } else {
            (p_foil[1] - max_pt[1]).max(0.0)
        };
        let ez = overshoot(p_foil[2], min_pt[2], max_pt[2]);
        let d2 = ex * ex + ey * ey + ez * ez;
        (if d2 > 0.0 { d2.sqrt() } else { 0.0 }) * inv_lip
    }

    fn eval_body(&self, craft_rot_t: Mat3, craft_body_pt: [f64; 3]) -> (f64, [f64; 3]) {
        let mount_rot_t = quat_to_rot_transpose(self.mount_quat);
        let (b_fold, sym_flips) =
            fold_body_point(craft_body_pt, self.sym_axis, self.sym_value, self.demi_off);
        let rel = [
            b_fold[0] - self.mount_origin[0],
            b_fold[1] - self.mount_origin[1],
            b_fold[2] - self.mount_origin[2],
        ];
        let p_foil = mat3_mul_vec(mount_rot_t, rel);

        let span_len = (self.span_max - self.span_min).max(1.0e-12);
        let s_raw = (p_foil[1] - self.span_min) / span_len;
        let s = s_raw.clamp(0.0, 1.0);
        let in_span = s_raw > 0.0 && s_raw < 1.0;

        let d_chord = self.chord_tip - self.chord_root;
        let c = (self.chord_root + d_chord * s).max(1.0e-12);
        let d_twist = self.twist_tip - self.twist_root;
        let a = self.twist_root + d_twist * s;
        let x_piv = s * self.sweep_tip + 0.25 * c;
        let z_piv = s * self.dihedral_tip;

        let (sa, ca) = a.sin_cos();
        let dxf = p_foil[0] - x_piv;
        let dzf = p_foil[2] - z_piv;
        let dxs = dxf * ca - dzf * sa;
        let dzs = dxf * sa + dzf * ca;
        let q = [0.25 + dxs / c, dzs / c];

        let mut sec_kw = self.section;
        sec_kw.thickness += s * self.d_thickness_tip;
        sec_kw.camber += s * self.d_camber_tip;
        let sec = H105::new(sec_kw);
        let (phi2, g2, u_star, use_seg, w_seg) = sdf_kernel_with_foot(&sec, q, 4, 10, 2);

        let dc = resolve_deriv_s(sec_kw.lam_params(), &sec, self.d_thickness_tip, self.d_camber_tip);
        let dp_foot_ds = if use_seg {
            let dpu = point_deriv_s(&sec, dc, 1.0);
            let dpl = point_deriv_s(&sec, dc, -1.0);
            [
                dpu[0] + w_seg * (dpl[0] - dpu[0]),
                dpu[1] + w_seg * (dpl[1] - dpu[1]),
            ]
        } else {
            point_deriv_s(&sec, dc, u_star)
        };

        let x_surf_u = (q[0] - phi2 * g2[0]) - 0.25;
        let z_surf_u = q[1] - phi2 * g2[1];
        let dx_piv_ds = self.sweep_tip + 0.25 * d_chord;
        let rot_piv_x = -dx_piv_ds * ca + self.dihedral_tip * sa;
        let rot_piv_z = -dx_piv_ds * sa - self.dihedral_tip * ca;
        let v_sec_x = rot_piv_x - c * z_surf_u * d_twist - x_surf_u * d_chord - c * dp_foot_ds[0];
        let v_sec_z = rot_piv_z + c * x_surf_u * d_twist - z_surf_u * d_chord - c * dp_foot_ds[1];
        let df_dy_surf = (g2[0] * v_sec_x + g2[1] * v_sec_z) / span_len;
        let inv_norm = 1.0 / (1.0 + df_dy_surf * df_dy_surf).sqrt();

        let d_sec = (c * phi2) * inv_norm;
        let df_dx = g2[0] * ca + g2[1] * sa;
        let df_dz = -g2[0] * sa + g2[1] * ca;
        let g_sec = [
            df_dx * inv_norm,
            if in_span { df_dy_surf * inv_norm } else { 0.0 },
            df_dz * inv_norm,
        ];

        let d_lo = self.span_min - p_foil[1];
        let d_hi = p_foil[1] - self.span_max;
        let use_lo = self.cap_min && d_lo > d_hi;
        let d_span = if use_lo { d_lo } else { d_hi };
        let g_span = [0.0, if use_lo { -1.0 } else { 1.0 }, 0.0];

        let r = self.tip_radius.max(0.0);
        let ra = d_sec + r;
        let rb = d_span + r;
        let pa = ra.max(0.0);
        let pb = rb.max(0.0);
        let h2 = pa * pa + pb * pb;
        let (phi, g_foil) = if h2 > 0.0 {
            let inv_h = 1.0 / h2.sqrt();
            (
                ra.max(rb).min(0.0) + h2.sqrt() - r,
                [
                    (g_sec[0] * pa + g_span[0] * pb) * inv_h,
                    (g_sec[1] * pa + g_span[1] * pb) * inv_h,
                    (g_sec[2] * pa + g_span[2] * pb) * inv_h,
                ],
            )
        } else {
            (
                ra.max(rb).min(0.0) - r,
                if ra >= rb { g_sec } else { g_span },
            )
        };

        let g_fold = mat3_t_mul_vec(mount_rot_t, g_foil);
        let g_body = [
            g_fold[0] * sym_flips[0],
            g_fold[1] * sym_flips[1],
            g_fold[2] * sym_flips[2],
        ];
        (phi, mat3_t_mul_vec(craft_rot_t, g_body))
    }
}

fn csg_op_sample(op: i32, sa: (f64, [f64; 3]), sb: (f64, [f64; 3]), k: f64) -> (f64, [f64; 3]) {
    let (a, ga) = sa;
    let (b, gb) = sb;
    match op {
        0 => if a <= b { (a, ga) } else { (b, gb) },
        1 => {
            if k > 1.0e-12 {
                let h = (k - (a - b).abs()).max(0.0) / k;
                let phi = a.min(b) - (k / 6.0) * h * h * h;
                let wb = if a <= b { 0.5 * h * h } else { 1.0 - 0.5 * h * h };
                let wa = 1.0 - wb;
                (
                    phi,
                    [
                        ga[0] * wa + gb[0] * wb,
                        ga[1] * wa + gb[1] * wb,
                        ga[2] * wa + gb[2] * wb,
                    ],
                )
            } else if a <= b {
                (a, ga)
            } else {
                (b, gb)
            }
        }
        2 => csg_op_sample(4, sa, (-b, [-gb[0], -gb[1], -gb[2]]), k),
        3 => csg_op_sample(5, sa, (-b, [-gb[0], -gb[1], -gb[2]]), k),
        4 => if a >= b { (a, ga) } else { (b, gb) },
        5 => {
            if k > 1.0e-12 {
                let h = (k - (a - b).abs()).max(0.0) / k;
                let phi = a.max(b) + (k / 6.0) * h * h * h;
                let wb = if a >= b { 0.5 * h * h } else { 1.0 - 0.5 * h * h };
                let wa = 1.0 - wb;
                (
                    phi,
                    [
                        ga[0] * wa + gb[0] * wb,
                        ga[1] * wa + gb[1] * wb,
                        ga[2] * wa + gb[2] * wb,
                    ],
                )
            } else if a >= b {
                (a, ga)
            } else {
                (b, gb)
            }
        }
        _ => panic!("unknown csg op {op}"),
    }
}

fn csg_can_skip_phi(op: i32, acc: f64, d_box: f64, k: f64) -> bool {
    if d_box <= 0.0 {
        return false;
    }
    match op {
        0 => d_box > acc,
        1 => d_box > acc + k,
        2 => d_box > -acc,
        3 => d_box > -acc + k,
        _ => false,
    }
}

// ============================================================================
// Tests
// ============================================================================

#[test]
fn h105_contours_horner_jets_and_kernel_convergence() {
    let ref_path = PathBuf::from(env::var("H105_REF_JSON").expect("H105_REF_JSON env"));
    let ref_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&ref_path).expect("read h105_section_ref.json"))
            .expect("parse h105_section_ref.json");

    // 1. Chine fixture contours (< 1e-12) and Horner vs Bernstein (< 1e-15)
    for (name, kw, n) in [
        ("baseline_n16", H105Kw::default(), 16usize),
        (
            "morphed_t010_c025_n12",
            H105Kw {
                thickness: 0.10,
                camber: 0.025,
                ..Default::default()
            },
            12usize,
        ),
    ] {
        let sec = H105::new(kw);
        let c = sec.contour(n);
        let rx = ref_json[name]["x"].as_array().expect("x array");
        let rz = ref_json[name]["z"].as_array().expect("z array");
        assert_eq!(c.len(), rx.len());
        let mut max_e = 0.0_f64;
        for (i, pt) in c.iter().enumerate() {
            max_e = max_or_nan(max_e, (pt[0] - rx[i].as_f64().unwrap()).abs());
            max_e = max_or_nan(max_e, (pt[1] - rz[i].as_f64().unwrap()).abs());
        }
        assert!(max_e.is_finite() && max_e < 1.0e-12, "fixture {name}: max_e={max_e:.3e}");
    }

    let sections = all_test_sections();
    let mut max_hb = 0.0_f64;
    for &(_, kw) in &sections {
        let sec = H105::new(kw);
        for i in 0..=200 {
            let u = -1.0 + 2.0 * (i as f64) / 200.0;
            let ph = sec.p_horner(u);
            let pb = sec.p_bernstein(u);
            max_hb = max_or_nan(max_hb, (ph[0] - pb[0]).abs());
            max_hb = max_or_nan(max_hb, (ph[1] - pb[1]).abs());
        }
    }
    assert!(max_hb.is_finite() && max_hb < 1.0e-15, "Horner vs Bernstein max diff={max_hb:.3e}");

    // 2. Jet derivatives vs finite differences & leading-edge curvature continuity
    let base = H105::new(H105Kw::default());
    for u in [-0.9_f64, -0.3, -1.0e-3, 1.0e-3, 0.2, 0.7, 0.99] {
        let (x, z) = base.p_horner_jet(Jet::var(u));
        let h = 1.0e-5;
        let pp = base.p_horner(u + h);
        let pm = base.p_horner(u - h);
        let fdx = (pp[0] - pm[0]) / (2.0 * h);
        let fdz = (pp[1] - pm[1]) / (2.0 * h);
        assert!(
            (x.d - fdx).abs() < 1.0e-6 && (z.d - fdz).abs() < 1.0e-6,
            "jet vs FD mismatch at u={u}: ({}, {}) vs ({fdx}, {fdz})",
            x.d,
            z.d
        );
    }
    let curv = |u: f64| {
        let (x, z) = base.p_horner_jet(Jet::var(u));
        (x.d * z.dd - z.d * x.dd) / (x.d * x.d + z.d * z.d).powf(1.5)
    };
    let eff_rle = ref_json["scalars"]["eff_rle_baseline"].as_f64().unwrap();
    let k_l = curv(-1.0e-7);
    let k_r = curv(1.0e-7);
    assert!(
        (k_l - k_r).abs() < 1.0e-2 && (k_l - (-1.0 / eff_rle)).abs() < 1.0e-2,
        "LE curvature discontinuity: left={k_l}, right={k_r}, expected={}",
        -1.0 / eff_rle
    );

    // 3 & 4. Known normal offsets, ray-casting sign parity, kernel convergence & FoilFootTol
    let mut rng = Rng::new(1);
    for &(name, kw) in &sections {
        let sec = H105::new(kw);
        let oracle = RefOracle::new(sec);
        let poly: Vec<[f64; 2]> = (0..=20000)
            .map(|i| sec.p_bernstein(-1.0 + 2.0 * (i as f64) / 20000.0))
            .collect();
        let rle = 0.004;

        let mut max_off_err = 0.0_f64;
        for _ in 0..300 {
            let u = rng.uniform(-0.98, 0.98);
            let (x, z) = sec.p_bernstein_jet(Jet::var(u));
            let l = x.d.hypot(z.d);
            let n = [-z.d / l, x.d / l];
            let d = rng.uniform(-0.5, 1.0) * rle;
            let q = [x.v + d * n[0], z.v + d * n[1]];
            let (phi_r, _) = oracle.eval(q);
            max_off_err = max_or_nan(max_off_err, (phi_r - d).abs());
        }
        assert!(
            max_off_err.is_finite() && max_off_err < 1.0e-10,
            "[{name}] reference vs known offsets max_err={max_off_err:.3e}"
        );

        let mut qs = Vec::with_capacity(6500);
        for _ in 0..3000 {
            qs.push([rng.uniform(-0.15, 1.15), rng.uniform(-0.2, 0.25)]);
        }
        for _ in 0..1500 {
            let p = sec.p_horner(rng.uniform(-1.0, 1.0));
            qs.push([p[0] + rng.normal(0.0, 0.01), p[1] + rng.normal(0.0, 0.01)]);
        }
        for _ in 0..800 {
            qs.push([rng.uniform(-3.0, 4.0), rng.uniform(-3.0, 3.0)]);
        }
        for _ in 0..400 {
            let ang = rng.uniform(0.0, 2.0 * PI);
            let rad = rng.uniform(5.0, 50.0);
            qs.push([0.5 + rad * ang.cos(), rad * ang.sin()]);
        }
        qs.extend_from_slice(&[
            [0.934, -1.356],
            [0.966, -1.049],
            [2.63, -23.73],
            [1.002, -2.022],
            [0.990, -1.988],
            [1.2049, -4.8544],
            [1.3135, -6.2019],
            [1.0675, -3.5282],
            [0.8895, -2.0569],
            [0.8822, -1.9590],
            [1.7287, -18.7969],
            [0.0, 0.0],
            [1.0, 0.0],
        ]);
        qs.extend(evolute_points(&sec, &mut rng, 300));

        let mut r_vals = Vec::with_capacity(qs.len());
        let mut sign_bad = 0usize;
        for &q in &qs {
            let (phi_r, _) = oracle.eval(q);
            r_vals.push(phi_r);
            if phi_r.abs() > 1.0e-9 && (phi_r < 0.0) != winding_inside(&poly, q) {
                sign_bad += 1;
            }
        }
        assert_eq!(sign_bad, 0, "[{name}] reference sign disagreements with ray casting");

        let mut max_band_e = 0.0_f64;
        let mut max_out_rel = 0.0_f64;
        let mut max_res = 0.0_f64;
        let mut flips = 0usize;
        for (&q, &phi_r) in qs.iter().zip(&r_vals) {
            let (phi_k, _, u_k, _, _) = sdf_kernel_with_foot(&sec, q, 4, 10, 2);
            let res = foot_residual(&sec, q, u_k).abs();
            max_res = max_or_nan(max_res, res);
            let err = (phi_k - phi_r).abs();
            if phi_r.abs() < 0.05 {
                max_band_e = max_or_nan(max_band_e, err);
            } else {
                max_out_rel = max_or_nan(max_out_rel, err / phi_r.abs());
            }
            if phi_r.abs() > 1.0e-12 && (phi_k < 0.0) != (phi_r < 0.0) {
                flips += 1;
            }
        }
        assert!(
            max_band_e.is_finite() && max_band_e < 1.0e-7,
            "[{name}] band max err={max_band_e:.3e}"
        );
        assert!(
            max_out_rel.is_finite() && max_out_rel < 1.0e-5,
            "[{name}] outside max rel err={max_out_rel:.3e}"
        );
        assert_eq!(flips, 0, "[{name}] kernel sign flips");
        assert!(
            max_res.is_finite() && max_res < 1.0e-2 * FOOT_TOL,
            "[{name}] foot residual={max_res:.3e}"
        );
    }
}

#[test]
fn foil3d_sampson_gradient_obb_lower_bound_and_csg_skip() {
    let q_roll_m90 = [(-0.25 * PI).cos(), (-0.25 * PI).sin(), 0.0, 0.0];
    let q_roll_30 = [
        (0.5 * 30.0_f64.to_radians()).cos(),
        (0.5 * 30.0_f64.to_radians()).sin(),
        0.0,
        0.0,
    ];
    let q_pitch_5 = [
        (0.5 * 5.0_f64.to_radians()).cos(),
        0.0,
        (0.5 * 5.0_f64.to_radians()).sin(),
        0.0,
    ];

    let foils: [(&str, Foil3D); 4] = [
        (
            "mirrored_swept_main_foil",
            Foil3D {
                section: H105Kw { thickness: 0.12, camber: 0.025, ..Default::default() },
                span_min: 0.0,
                span_max: 0.65,
                chord_root: 0.28,
                chord_tip: 0.16,
                sweep_tip: 0.18,
                dihedral_tip: 0.09,
                twist_root: 3.5_f64.to_radians(),
                twist_tip: (-1.5_f64).to_radians(),
                d_thickness_tip: -0.02,
                d_camber_tip: -0.008,
                tip_radius: 0.006,
                cap_min: false,
                mount_origin: [0.10, 0.0, -0.45],
                mount_quat: [1.0, 0.0, 0.0, 0.0],
                sym_axis: 1,
                sym_value: 0.0,
                demi_off: 0.0,
                csg_op: 1,
                smooth_k: 0.03,
                active: true,
            },
        ),
        (
            "canted_v_foil_open_root",
            Foil3D {
                section: H105Kw { thickness: 0.12, camber: 0.02, ..Default::default() },
                span_min: 0.0,
                span_max: 0.55,
                chord_root: 0.22,
                chord_tip: 0.14,
                sweep_tip: 0.10,
                dihedral_tip: 0.0,
                twist_root: 2.0_f64.to_radians(),
                twist_tip: (-1.0_f64).to_radians(),
                d_thickness_tip: -0.02,
                d_camber_tip: -0.005,
                tip_radius: 0.005,
                cap_min: false,
                mount_origin: [0.05, 0.0, -0.35],
                mount_quat: q_roll_30,
                sym_axis: 1,
                sym_value: 0.0,
                demi_off: 0.0,
                csg_op: 1,
                smooth_k: 0.03,
                active: true,
            },
        ),
        (
            "vertical_t_strut",
            Foil3D {
                section: H105Kw {
                    thickness: 0.12,
                    camber: 0.0,
                    te_thickness: 0.004,
                    ..Default::default()
                },
                span_min: 0.0,
                span_max: 0.50,
                chord_root: 0.22,
                chord_tip: 0.18,
                sweep_tip: 0.04,
                dihedral_tip: 0.0,
                twist_root: 0.0,
                twist_tip: 0.0,
                d_thickness_tip: 0.0,
                d_camber_tip: 0.0,
                tip_radius: 0.004,
                cap_min: true,
                mount_origin: [0.12, 0.0, 0.02],
                mount_quat: q_roll_m90,
                sym_axis: -1,
                sym_value: 0.0,
                demi_off: 0.0,
                csg_op: 1,
                smooth_k: 0.025,
                active: true,
            },
        ),
        (
            "extreme_sweep_twist",
            Foil3D {
                section: H105Kw {
                    thickness: 0.16,
                    camber: 0.035,
                    le_camber_deg: Some(-4.0),
                    te_camber_deg: Some(5.0),
                    ..Default::default()
                },
                span_min: -0.35,
                span_max: 0.45,
                chord_root: 0.32,
                chord_tip: 0.12,
                sweep_tip: 0.42,
                dihedral_tip: -0.18,
                twist_root: 12.0_f64.to_radians(),
                twist_tip: (-10.0_f64).to_radians(),
                d_thickness_tip: -0.05,
                d_camber_tip: -0.02,
                tip_radius: 0.005,
                cap_min: true,
                mount_origin: [-0.2, 0.1, -0.3],
                mount_quat: q_pitch_5,
                sym_axis: -1,
                sym_value: 0.0,
                demi_off: 0.0,
                csg_op: 1,
                smooth_k: 0.04,
                active: true,
            },
        ),
    ];

    let rot_t_id = quat_to_rot_transpose([1.0, 0.0, 0.0, 0.0]);
    let mut rng = Rng::new(42);
    for &(fname, foil) in &foils {
        let mut violations = 0usize;
        let mut skipped = 0usize;
        for idx in 0..2000 {
            let pt = if idx < 1500 {
                [
                    rng.uniform(-0.8, 1.2),
                    rng.uniform(-1.0, 1.0),
                    rng.uniform(-1.0, 0.4),
                ]
            } else {
                [
                    rng.uniform(-12.0, 12.0),
                    rng.uniform(-12.0, 12.0),
                    rng.uniform(-12.0, 12.0),
                ]
            };
            let d_box = foil.box_dist_body(pt);
            if d_box > 0.0 {
                skipped += 1;
                let (phi, _) = foil.eval_body(rot_t_id, pt);
                if d_box > phi + 1.0e-12 {
                    violations += 1;
                }
            }
        }
        assert!(skipped > 500, "[{fname}] OBB never triggered early-out (skipped={skipped})");
        assert_eq!(violations, 0, "[{fname}] OBB lower bound violations");

        let h_fd = 1.0e-6;
        let mount_rot_t = quat_to_rot_transpose(foil.mount_quat);
        let mut gn_err = 0.0_f64;
        let mut fd_err = 0.0_f64;
        let mut fdn_err = 0.0_f64;
        for s_val in [0.25_f64, 0.50, 0.75] {
            let y_f = foil.span_min + s_val * (foil.span_max - foil.span_min);
            let c_s = foil.chord_root + s_val * (foil.chord_tip - foil.chord_root);
            let a_s = foil.twist_root + s_val * (foil.twist_tip - foil.twist_root);
            let x_piv = s_val * foil.sweep_tip + 0.25 * c_s;
            let z_piv = s_val * foil.dihedral_tip;
            let mut sec_kw = foil.section;
            sec_kw.thickness += s_val * foil.d_thickness_tip;
            sec_kw.camber += s_val * foil.d_camber_tip;
            let sec_s = H105::new(sec_kw);
            let (sa, ca) = a_s.sin_cos();
            for u_val in [-0.65_f64, 0.55] {
                let [ux, uz] = sec_s.p_horner(u_val);
                let dxs = (ux - 0.25) * c_s;
                let dzs = uz * c_s;
                let p_f = [x_piv + dxs * ca + dzs * sa, y_f, z_piv - dxs * sa + dzs * ca];
                let p_b = [
                    foil.mount_origin[0]
                        + mount_rot_t[0][0] * p_f[0]
                        + mount_rot_t[1][0] * p_f[1]
                        + mount_rot_t[2][0] * p_f[2],
                    foil.mount_origin[1]
                        + mount_rot_t[0][1] * p_f[0]
                        + mount_rot_t[1][1] * p_f[1]
                        + mount_rot_t[2][1] * p_f[2],
                    foil.mount_origin[2]
                        + mount_rot_t[0][2] * p_f[0]
                        + mount_rot_t[1][2] * p_f[1]
                        + mount_rot_t[2][2] * p_f[2],
                ];
                if foil.sym_axis == 1 && p_b[1] <= foil.sym_value + 0.02 {
                    continue;
                }
                let (phi0, g0) = foil.eval_body(rot_t_id, p_b);
                assert!(phi0.abs() < 1.0e-12, "[{fname}] expected surface phi=0, got {phi0}");
                let gnorm = (g0[0] * g0[0] + g0[1] * g0[1] + g0[2] * g0[2]).sqrt();
                gn_err = max_or_nan(gn_err, (gnorm - 1.0).abs());
                let mut g_fd = [0.0_f64; 3];
                for ax in 0..3 {
                    let mut pp = p_b;
                    let mut pm = p_b;
                    pp[ax] += h_fd;
                    pm[ax] -= h_fd;
                    g_fd[ax] =
                        (foil.eval_body(rot_t_id, pp).0 - foil.eval_body(rot_t_id, pm).0) / (2.0 * h_fd);
                }
                for k in 0..3 {
                    fd_err = max_or_nan(fd_err, (g0[k] - g_fd[k]).abs());
                }
                let fd_norm = (g_fd[0] * g_fd[0] + g_fd[1] * g_fd[1] + g_fd[2] * g_fd[2]).sqrt();
                fdn_err = max_or_nan(fdn_err, (fd_norm - 1.0).abs());
            }
        }
        assert!(
            gn_err.is_finite() && gn_err < 1.0e-12 && fd_err < 1.0e-6 && fdn_err < 1.0e-6,
            "[{fname}] Sampson gradient check failed: gn={gn_err:.2e}, fd={fd_err:.2e}, fdn={fdn_err:.2e}"
        );
    }

    // Mirrored open root interior must be strictly inside (phi < -0.01)
    let (phi_root, _) = foils[0].1.eval_body(rot_t_id, [0.20, 0.0, -0.45]);
    assert!(phi_root < -0.01, "mirrored_root phi={phi_root}");

    // Hybrid two-level sparse SdfBrickArtifact + 3 foils CSG: OBB skip must be bit-identical
    // to full evaluation and actually trigger skips.
    let ellipsoid_phi =
        |x: f64, y: f64, z: f64| (x / 1.0).hypot((y / 0.22).hypot((z - 0.05) / 0.16)) - 0.45;
    let pad_3d = |raw: &[f32], dims: [usize; 3], sym_axis: i32| -> Vec<f32> {
        let [nx, ny, nz] = dims;
        let (px, py, pz) = (nx + 2, ny + 2, nz + 2);
        let mut g = vec![0.0_f32; px * py * pz];
        let gi = |i: usize, j: usize, k: usize| (i * py + j) * pz + k;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    g[gi(i + 1, j + 1, k + 1)] = raw[(i * ny + j) * nz + k];
                }
            }
        }
        for j in 1..=ny {
            for k in 1..=nz {
                g[gi(0, j, k)] = if sym_axis == 0 { g[gi(2, j, k)] } else { 2.0 * g[gi(1, j, k)] - g[gi(2, j, k)] };
                g[gi(nx + 1, j, k)] = 2.0 * g[gi(nx, j, k)] - g[gi(nx - 1, j, k)];
            }
        }
        for i in 0..px {
            for k in 1..=nz {
                g[gi(i, 0, k)] = if sym_axis == 1 { g[gi(i, 2, k)] } else { 2.0 * g[gi(i, 1, k)] - g[gi(i, 2, k)] };
                g[gi(i, ny + 1, k)] = 2.0 * g[gi(i, ny, k)] - g[gi(i, ny - 1, k)];
            }
        }
        for i in 0..px {
            for j in 0..py {
                g[gi(i, j, 0)] = if sym_axis == 2 { g[gi(i, j, 2)] } else { 2.0 * g[gi(i, j, 1)] - g[gi(i, j, 2)] };
                g[gi(i, j, nz + 1)] = 2.0 * g[gi(i, j, nz)] - g[gi(i, j, nz - 1)];
            }
        }
        g
    };
    let fine_dims = [6usize, 4, 4];
    let fine_origin = [-0.6_f64, 0.0, -0.25];
    let fine_spacing = [0.24_f64, 0.12, 0.14];
    let coarse_dims = [4usize, 4, 4];
    let coarse_origin = [-1.2_f64, 0.0, -0.6];
    let coarse_spacing = [0.8_f64, 0.4, 0.4];
    let bs = 2usize;
    let band = 0.15_f64;
    let mut fine_raw = vec![0.0_f32; fine_dims[0] * fine_dims[1] * fine_dims[2]];
    for i in 0..fine_dims[0] {
        for j in 0..fine_dims[1] {
            for k in 0..fine_dims[2] {
                let x = fine_origin[0] + (i as f64) * fine_spacing[0];
                let y = fine_origin[1] + (j as f64) * fine_spacing[1];
                let z = fine_origin[2] + (k as f64) * fine_spacing[2];
                fine_raw[(i * fine_dims[1] + j) * fine_dims[2] + k] = ellipsoid_phi(x, y, z) as f32;
            }
        }
    }
    let fine_pad = pad_3d(&fine_raw, fine_dims, 1);
    let block_dims = [fine_dims[0] / bs, fine_dims[1] / bs, fine_dims[2] / bs];
    let mut slots = vec![-1i32; block_dims[0] * block_dims[1] * block_dims[2]];
    let mut pool = Vec::new();
    let e = bs + 2;
    let mut active_blocks = 0usize;
    for bi in 0..block_dims[0] {
        for bj in 0..block_dims[1] {
            for bk in 0..block_dims[2] {
                let mut blk = Vec::with_capacity(e * e * e);
                let mut near = false;
                for li in 0..e {
                    for lj in 0..e {
                        for lk in 0..e {
                            let gi = bi * bs + li;
                            let gj = bj * bs + lj;
                            let gk = bk * bs + lk;
                            let v = fine_pad[(gi * (fine_dims[1] + 2) + gj) * (fine_dims[2] + 2) + gk];
                            if (v as f64).abs() <= band {
                                near = true;
                            }
                            blk.push(v);
                        }
                    }
                }
                if near {
                    slots[(bi * block_dims[1] + bj) * block_dims[2] + bk] = active_blocks as i32;
                    pool.extend_from_slice(&blk);
                    active_blocks += 1;
                }
            }
        }
    }
    let mut coarse_raw = vec![0.0_f32; coarse_dims[0] * coarse_dims[1] * coarse_dims[2]];
    for i in 0..coarse_dims[0] {
        for j in 0..coarse_dims[1] {
            for k in 0..coarse_dims[2] {
                let x = coarse_origin[0] + (i as f64) * coarse_spacing[0];
                let y = coarse_origin[1] + (j as f64) * coarse_spacing[1];
                let z = coarse_origin[2] + (k as f64) * coarse_spacing[2];
                coarse_raw[(i * coarse_dims[1] + j) * coarse_dims[2] + k] =
                    ellipsoid_phi(x, y, z) as f32;
            }
        }
    }
    let hull_brick = SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: fine_dims,
            origin: fine_origin,
            spacing: fine_spacing,
            sym_axis: 1,
            sym_value: 0.0,
            block_size: bs,
            block_dims,
            active_blocks,
            band,
            coarse: SdfCoarseMeta {
                dims: coarse_dims,
                origin: coarse_origin,
                spacing: coarse_spacing,
            },
        },
        slots,
        pool,
        coarse: pad_3d(&coarse_raw, coarse_dims, 1),
    };
    hull_brick.validate().expect("valid two-level hull brick");
    assert!(active_blocks > 0, "expected non-empty narrow-band fine blocks");

    let hull_eval = |p: [f64; 3]| -> (f64, [f64; 3]) {
        let h = 1.0e-6;
        let phi = hull_brick.sample_phi(p);
        let g = [
            (hull_brick.sample_phi([p[0] + h, p[1], p[2]])
                - hull_brick.sample_phi([p[0] - h, p[1], p[2]]))
                / (2.0 * h),
            (hull_brick.sample_phi([p[0], p[1] + h, p[2]])
                - hull_brick.sample_phi([p[0], p[1] - h, p[2]]))
                / (2.0 * h),
            (hull_brick.sample_phi([p[0], p[1], p[2] + h])
                - hull_brick.sample_phi([p[0], p[1], p[2] - h]))
                / (2.0 * h),
        ];
        (phi, g)
    };
    let craft_foils = [foils[0].1, foils[1].1, foils[2].1];
    let mut max_skip_diff = 0.0_f64;
    let mut csg_skips = 0usize;
    for _ in 0..250 {
        let pt = [
            rng.uniform(-1.0, 1.5),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 0.5),
        ];
        let mut acc_skip = hull_eval(pt);
        let mut acc_full = acc_skip;
        for f in &craft_foils {
            if !f.active {
                continue;
            }
            if csg_can_skip_phi(f.csg_op, acc_skip.0, f.box_dist_body(pt), f.smooth_k) {
                csg_skips += 1;
            } else {
                acc_skip = csg_op_sample(f.csg_op, acc_skip, f.eval_body(rot_t_id, pt), f.smooth_k);
            }
            acc_full = csg_op_sample(f.csg_op, acc_full, f.eval_body(rot_t_id, pt), f.smooth_k);
        }
        max_skip_diff = max_or_nan(max_skip_diff, (acc_skip.0 - acc_full.0).abs());
        for k in 0..3 {
            max_skip_diff = max_or_nan(max_skip_diff, (acc_skip.1[k] - acc_full.1[k]).abs());
        }
    }
    assert!(csg_skips > 50, "hybrid craft CSG OBB skip never fired (csg_skips={csg_skips})");
    assert_eq!(max_skip_diff, 0.0, "hybrid craft CSG OBB skip diff={max_skip_diff:.3e}");
}

struct TmpDirGuard(PathBuf);
impl Drop for TmpDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn compiled_laminate_c99_h105_sdf2_f64_vs_reference_oracle() {
    let dir = PathBuf::from(env::var("H105_SDF2_F64_DIR").expect("H105_SDF2_F64_DIR env"));
    let exe = dir.join("bench_c");
    assert!(exe.is_file(), "missing prebuilt C99 binary at {}", exe.display());

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let base_tmp = env::var_os("TEST_TMPDIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir);
    let tmp_guard = TmpDirGuard(base_tmp.join(format!("h105_sdf2_c99_{}_{}", std::process::id(), stamp)));
    let tmp = &tmp_guard.0;
    fs::create_dir_all(tmp).expect("mkdir tmp");

    let mut rng = Rng::new(2026);
    for &(name, kw) in &all_test_sections() {
        let sec = H105::new(kw);
        let oracle = RefOracle::new(sec);

        let mut pts = Vec::new();
        for _ in 0..120 {
            let p = sec.p_bernstein(rng.uniform(-1.0, 1.0));
            pts.push([p[0] + rng.normal(0.0, 0.01), p[1] + rng.normal(0.0, 0.01)]);
        }
        for _ in 0..80 {
            let a = rng.uniform(0.0, 2.0 * PI);
            let r = rng.uniform(2.0, 50.0);
            pts.push([0.5 + r * a.cos(), r * a.sin()]);
        }
        if sec.te_thickness > 0.0 {
            let (p_u, p_l, _, _, n_seg) = sec.te_meta();
            for w in [0.2_f64, 0.5, 0.8] {
                let mx = p_u[0] + w * (p_l[0] - p_u[0]);
                let mz = p_u[1] + w * (p_l[1] - p_u[1]);
                for dn in [0.0005_f64, 0.002, 0.01, -0.0005] {
                    pts.push([mx + dn * n_seg[0], mz + dn * n_seg[1]]);
                }
            }
        }
        pts.extend_from_slice(&[
            [0.934, -1.356],
            [0.966, -1.049],
            [2.63, -23.73],
            [1.002, -2.022],
            [0.990, -1.988],
            [1.2049, -4.8544],
            [1.3135, -6.2019],
            [0.8895, -2.0569],
            [1.7287, -18.7969],
        ]);
        pts.extend(evolute_points(&sec, &mut rng, 40));

        let in_path = tmp.join(format!("{name}_in.bin"));
        let out_path = tmp.join(format!("{name}_out.bin"));
        let mut bytes = Vec::with_capacity((pts.len() * 2 + 13) * 8);
        for p in &pts {
            bytes.extend_from_slice(&p[0].to_le_bytes());
            bytes.extend_from_slice(&p[1].to_le_bytes());
        }
        for v in kw.lam_params() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&in_path, &bytes).expect("write input");

        let out = Command::new(&exe)
            .arg(&in_path)
            .arg(&out_path)
            .arg("1")
            .arg(format!("N={}", pts.len()))
            .output()
            .expect("spawn bench_c");
        assert!(
            out.status.success(),
            "[{name}] bench_c failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let fault = stdout
            .split("fault=0x")
            .nth(1)
            .and_then(|s| s.split(|c: char| !c.is_ascii_hexdigit()).next())
            .and_then(|hex| u64::from_str_radix(hex, 16).ok());
        assert_eq!(fault, Some(0), "[{name}] non-zero or missing fault in stdout: {stdout}");

        let raw_out = fs::read(&out_path).expect("read out.bin");
        assert_eq!(raw_out.len(), pts.len() * 3 * 8, "[{name}] output byte length mismatch");
        let vals: Vec<f64> = raw_out
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let mut max_band_phi_ref = 0.0_f64;
        let mut max_band_g_ref = 0.0_f64;
        let mut max_out_rel_ref = 0.0_f64;
        let mut max_phi_mir = 0.0_f64;
        let mut max_g_mir = 0.0_f64;
        let mut flips = 0usize;

        for (i, &q) in pts.iter().enumerate() {
            let (phi_l, gx_l, gz_l) = (vals[3 * i], vals[3 * i + 1], vals[3 * i + 2]);
            assert!(
                phi_l.is_finite() && gx_l.is_finite() && gz_l.is_finite(),
                "[{name}] non-finite C99 output at i={i}"
            );
            let (phi_r, g_r) = oracle.eval(q);
            let (phi_p, g_p, _, _, _) = sdf_kernel_with_foot(&sec, q, 4, 10, 2);
            let ep_r = (phi_l - phi_r).abs();
            let eg_r = max_or_nan((gx_l - g_r[0]).abs(), (gz_l - g_r[1]).abs());
            if phi_r.abs() < 0.05 {
                max_band_phi_ref = max_or_nan(max_band_phi_ref, ep_r);
                max_band_g_ref = max_or_nan(max_band_g_ref, eg_r);
            } else {
                max_out_rel_ref = max_or_nan(max_out_rel_ref, ep_r / phi_r.abs());
            }
            max_phi_mir = max_or_nan(max_phi_mir, (phi_l - phi_p).abs());
            max_g_mir = max_or_nan(
                max_g_mir,
                max_or_nan((gx_l - g_p[0]).abs(), (gz_l - g_p[1]).abs()),
            );
            if phi_r.abs() > 1.0e-12 && (phi_l < 0.0) != (phi_r < 0.0) {
                flips += 1;
            }
        }
        assert!(
            max_band_phi_ref < 1.0e-11
                && max_band_g_ref < 1.0e-7
                && max_out_rel_ref < 1.0e-5
                && max_phi_mir < 1.0e-12
                && max_g_mir < 1.0e-9
                && flips == 0,
            "[{name}] C99 parity failed: band_phi={max_band_phi_ref:.2e}, band_g={max_band_g_ref:.2e}, \
             out_rel={max_out_rel_ref:.2e}, mir_phi={max_phi_mir:.2e}, mir_g={max_g_mir:.2e}, flips={flips}"
        );
    }
}
