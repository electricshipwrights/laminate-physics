//! Bare-hull & bilge-keel viscous roll damping (Kato 1958 + Ikeda 1977/1978/1994 +
//! Kawahara 2009 + ITTC 7.5-02-07-04.5 Rev. 01), explicit Force-Ownership Ledgers,
//! sectional vertical cross-flow eddy damping, and JONSWAP / ACE irregular-sea synthesis.
//!
//! Pure-Rust equivalent of `scripts/roll_damping.py` and the core JONSWAP/ACE synthesis
//! routines of `scripts/irregular_sea.py`, aligned with `stdlib/roll_damping.lam`.
//!
//! Conventions:
//! - `og`: vertical distance from calm waterplane to roll axis (CG), POSITIVE DOWNWARD
//!   (`og = draft - KG = -zG_waterline_up`).
//! - `p`: body-frame roll rate [rad/s]. Returned moments oppose motion (`M * p <= 0`).

use std::f64::consts::PI;
use std::path::Path;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
use serde::{Deserialize, Serialize};

use crate::seakeeping_td::TdWaveSpec;

const GRAV: f64 = 9.81;

fn kato_laminar_factor() -> f64 {
    4.0 * 1.328 * (2.0 * PI).sqrt() / (3.0 * PI * 3.22_f64.sqrt())
}

/// Explicit force-ownership ledger ensuring wave-radiation and viscous roll damping
/// never have duplicate or missing owners.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollForceLedger {
    /// `"potential_flow"` | `"vof"` | `"empirical"`
    pub wave_radiation_owner: String,
    /// `"none"` | `"ikeda_kato"` | `"kawahara_kato"` | `"vof"`
    pub viscous_roll_owner: String,
    pub include_ikeda_wave_term: bool,
}

impl Default for RollForceLedger {
    fn default() -> Self {
        Self {
            wave_radiation_owner: "potential_flow".to_string(),
            viscous_roll_owner: "ikeda_kato".to_string(),
            include_ikeda_wave_term: false,
        }
    }
}

impl RollForceLedger {
    pub fn new(
        wave_radiation_owner: &str,
        viscous_roll_owner: &str,
        include_ikeda_wave_term: bool,
    ) -> Self {
        Self {
            wave_radiation_owner: wave_radiation_owner.to_string(),
            viscous_roll_owner: viscous_roll_owner.to_string(),
            include_ikeda_wave_term,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if matches!(self.wave_radiation_owner.as_str(), "potential_flow" | "vof")
            && self.include_ikeda_wave_term
        {
            return Err(format!(
                "ForceLedger violation: Ikeda wave-making term (B_W) cannot be enabled when {:?} already owns wave-radiation damping.",
                self.wave_radiation_owner
            ));
        }
        if self.wave_radiation_owner == "vof"
            && matches!(self.viscous_roll_owner.as_str(), "ikeda_kato" | "kawahara_kato")
        {
            return Err(
                "ForceLedger violation: empirical Ikeda/Kato viscous roll damping cannot be layered on top of a viscous VOF solver (`lam_seakeeping`)."
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// Explicit force-ownership ledger ensuring heave/pitch wave-radiation and viscous
/// cross-flow eddy damping never have duplicate or missing owners.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerticalForceLedger {
    pub wave_radiation_owner: String,
    pub viscous_vertical_owner: String,
    pub include_wave_term: bool,
}

impl Default for VerticalForceLedger {
    fn default() -> Self {
        Self {
            wave_radiation_owner: "potential_flow".to_string(),
            viscous_vertical_owner: "cross_flow_eddy".to_string(),
            include_wave_term: false,
        }
    }
}

impl VerticalForceLedger {
    pub fn validate(&self) -> Result<(), String> {
        if matches!(self.wave_radiation_owner.as_str(), "potential_flow" | "vof")
            && self.include_wave_term
        {
            return Err(format!(
                "VerticalForceLedger violation: empirical wave-radiation term cannot be enabled when {:?} already owns heave/pitch wave radiation.",
                self.wave_radiation_owner
            ));
        }
        if self.wave_radiation_owner == "vof" && self.viscous_vertical_owner == "cross_flow_eddy" {
            return Err(
                "VerticalForceLedger violation: empirical vertical cross-flow eddy damping cannot be layered on top of a viscous VOF solver (`lam_seakeeping`)."
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// Immersed hull cross-section `(beam, draft, sigma, dx)` for sectional Ikeda eddy integration.
#[derive(Clone, Copy, Debug)]
pub struct HullSection {
    pub x_m: f64,
    pub beam: f64,
    pub draft: f64,
    pub sigma: f64,
    pub dx: f64,
}

pub fn kato_roll_radius(beam: f64, draft: f64, cb: f64, og: f64) -> f64 {
    ((0.887 + 0.145 * cb) * (1.7 * draft + cb * beam) - 2.0 * og) / PI
}

pub fn kato_wetted_area_approx(lpp: f64, draft: f64, cb: f64, beam: f64) -> f64 {
    lpp * (1.75 * draft + cb * beam)
}

/// Linear Kato laminar friction roll-damping coefficient `B_F` [N*m*s/rad].
pub fn kato_friction_coeff(rho: f64, s_wet: f64, r_f: f64, nu: f64, omega: f64) -> f64 {
    kato_laminar_factor() * rho * s_wet * (r_f * r_f) * (nu * omega).max(0.0).sqrt()
}

pub fn ikeda_bilge_radius(beam: f64, draft: f64, sigma: f64) -> f64 {
    if sigma >= 1.0 || beam <= 0.0 || draft <= 0.0 {
        return 0.0;
    }
    let d_safe = draft.max(1.0e-6);
    let b_safe = beam.max(1.0e-6);
    let h0 = b_safe / (2.0 * d_safe);
    let r_raw = 2.0 * d_safe * (h0 * (1.0 - sigma) / (4.0 - PI)).max(0.0).sqrt();
    r_raw.min(d_safe).min(0.5 * b_safe)
}

pub fn ikeda_f1(sigma: f64) -> f64 {
    0.5 * (1.0 + (20.0 * (sigma - 0.7)).tanh())
}

pub fn ikeda_f2(sigma: f64) -> f64 {
    let ps = PI * sigma;
    0.5 * (1.0 - ps.cos()) - 1.5 * (1.0 - (-5.0 * (1.0 - sigma)).exp()) * ps.sin().powi(2)
}

pub fn ikeda_f3(sigma: f64) -> f64 {
    1.0 + 4.0 * (-1.65e5 * (1.0 - sigma).powi(2)).max(-80.0).exp()
}

pub fn ikeda_cp(gamma: f64) -> f64 {
    let g = gamma.max(0.0);
    0.5 * (0.87 * (-g).exp() - 4.0 * (-0.187 * g).exp() + 3.0)
}

pub fn ikeda_lewis_rmax(m_lewis: f64, a1: f64, a3: f64, psi: f64) -> f64 {
    let t1 = (1.0 + a1) * psi.sin() - a3 * (3.0 * psi).sin();
    let t2 = (1.0 - a1) * psi.cos() + a3 * (3.0 * psi).cos();
    m_lewis * (t1 * t1 + t2 * t2).sqrt()
}

/// Ikeda, Himeno & Tanaka (1977) Eq. (10) & Appendix Eqs. (A-1)-(A-10) sectional `C_R >= 0`.
pub fn ikeda_section_cr(beam: f64, draft: f64, sigma: f64, og: f64) -> f64 {
    if beam <= 0.0 || draft <= 0.0 || sigma <= 0.0 {
        return 0.0;
    }
    let h0 = beam / (2.0 * draft);
    let og_d = og / draft;
    let denom_og = 1.0 - og_d;
    if denom_og <= 1.0e-6 {
        return 0.0;
    }
    let h0p = h0 / denom_og;
    let sig_p = (sigma - og_d) / denom_og;
    if sig_p <= 1.0e-6 || h0p <= 1.0e-6 {
        return 0.0;
    }

    let q = (h0p - 1.0) / (h0p + 1.0);
    let n = 4.0 * sig_p / PI;
    let k = n * (1.0 - q * q) + q * q;
    let disc = 3.0 - 2.0 * k;
    if disc <= 1.0e-12 {
        return 0.0;
    }
    let a3 = (-k + disc.sqrt()) / (k + 3.0);
    let a1 = q * (1.0 + a3);
    let m_lewis = 0.5 * beam / (1.0 + a1 + a3);

    let psi1 = 0.0_f64;
    let r1 = ikeda_lewis_rmax(m_lewis, a1, a3, psi1);
    let (mut psi, mut r_max) = (psi1, r1);
    if a3.abs() > 1.0e-9 {
        let ratio = a1 * (1.0 + a3) / (4.0 * a3);
        if ratio.abs() <= 1.0 {
            let psi2 = 0.5 * ratio.clamp(-1.0, 1.0).acos();
            let r2 = ikeda_lewis_rmax(m_lewis, a1, a3, psi2);
            if r2 > r1 {
                psi = psi2;
                r_max = r2;
            }
        }
    }

    let h_val = 1.0
        + a1 * a1
        + 9.0 * a3 * a3
        + 2.0 * a1 * (1.0 - 3.0 * a3) * (2.0 * psi).cos()
        - 6.0 * a3 * (4.0 * psi).cos();
    let a_val = -2.0 * a3 * (5.0 * psi).cos()
        + a1 * (1.0 - a3) * (3.0 * psi).cos()
        + ((6.0 - 3.0 * a1) * a3 * a3 + (a1 * a1 - 3.0 * a1) * a3 + a1 * a1) * psi.cos();
    let b_val = -2.0 * a3 * (5.0 * psi).sin()
        + a1 * (1.0 - a3) * (3.0 * psi).sin()
        + ((6.0 + 3.0 * a1) * a3 * a3 + (3.0 * a1 + a1 * a1) * a3 + a1 * a1) * psi.sin();
    let f3 = ikeda_f3(sigma);
    let gamma = (PI.sqrt() * f3 / (2.0 * draft * denom_og * (h0p * sig_p).sqrt()))
        * (r_max + (2.0 * m_lewis / h_val.max(1.0e-12)) * a_val.hypot(b_val));

    let c_p = ikeda_cp(gamma);
    let f1 = ikeda_f1(sigma);
    let f2 = ikeda_f2(sigma);
    let r_d = ikeda_bilge_radius(beam, draft, sigma) / draft;
    let bracket = (1.0 - f1 * r_d) * (1.0 - og_d - f1 * r_d) + f2 * (h0 - f1 * r_d).powi(2);
    (bracket * c_p * (r_max / draft).powi(2)).max(0.0)
}

/// Integrate sectional eddy quadratic damping `B_E2 = 0.5*rho * sum(d_s^4 * C_R * dx)` [N*m*s^2/rad^2].
pub fn ikeda_hull_eddy_quad_coeff(rho: f64, sections: &[HullSection], og: f64) -> f64 {
    sections
        .iter()
        .map(|s| 0.5 * rho * s.draft.powi(4) * ikeda_section_cr(s.beam, s.draft, s.sigma, og) * s.dx)
        .sum()
}

/// Kawahara, Maekawa & Ikeda (2009) STAB Eq. (31) whole-hull eddy coefficient `C_R`.
pub fn kawahara_eddy_cr(b_over_d: f64, cb: f64, cm: f64, og_over_d: f64) -> f64 {
    let (x1, x2, x3, x4) = (b_over_d, cb, cm, og_over_d);
    let a_e = (-0.0182 * x2 + 0.0155) * (x1 - 1.8).powi(3)
        - 79.414 * x2.powi(4)
        + 215.695 * x2.powi(3)
        - 215.883 * x2.powi(2)
        + 93.894 * x2
        - 14.848;
    let b_e1 = (-0.2 * x1 + 1.6)
        * (3.98 * x2 - 5.1525)
        * x4
        * ((0.9717 * x2 * x2 - 1.55 * x2 + 0.723) * x4 + (0.04567 * x2 + 0.9408));
    let b_e2 = (0.25 * x4 + 0.95) * x4 - 219.2 * x2.powi(3) + 443.7 * x2.powi(2) - 283.3 * x2 + 59.6;
    let b_e3 = (46.5 - 15.0 * x1) * x2 + 11.2 * x1 - 28.6;
    let exp_arg = (b_e1 + b_e2 * x3.powf(b_e3)).clamp(-60.0, 60.0);
    (a_e * exp_arg.exp()).max(0.0)
}

pub fn kawahara_eddy_quad_coeff(
    rho: f64,
    lpp: f64,
    draft: f64,
    b_over_d: f64,
    cb: f64,
    cm: f64,
    og_over_d: f64,
) -> f64 {
    0.5 * rho * lpp * draft.powi(4) * kawahara_eddy_cr(b_over_d, cb, cm, og_over_d)
}

pub fn bare_hull_visc_roll_torque(p: f64, b_lin_fric: f64, b_quad_eddy: f64) -> f64 {
    -(b_lin_fric * p + b_quad_eddy * p.abs() * p)
}

/// Tamiya (1972) / ITTC (2021) Eq. (41) forward-speed friction multiplier.
pub fn kato_friction_speed_factor(u_fwd: f64, omega: f64, lpp: f64) -> f64 {
    1.0 + 4.1 * u_fwd.max(0.0) / (omega * lpp).max(1.0e-12)
}

/// Ikeda et al. (1978a) / ITTC (2021) Eq. (45) forward-speed eddy decay factor.
pub fn ikeda_eddy_speed_factor(u_fwd: f64, omega: f64, lpp: f64) -> f64 {
    let a = 0.04 * omega * lpp;
    let u = u_fwd.max(0.0);
    (a * a) / (u * u + a * a + 1.0e-24)
}

/// Ikeda et al. (1978a,b) / ITTC (2021) Eqs. (33)-(36) forward-speed hull-lift damping `B_L`.
pub fn ikeda_hull_lift_coeff(
    rho: f64,
    u_fwd: f64,
    lpp: f64,
    beam: f64,
    draft: f64,
    cm: f64,
    og: f64,
) -> f64 {
    let d_safe = draft.max(1.0e-6);
    let l_safe = lpp.max(1.0e-6);
    let l0 = 0.3 * d_safe;
    let l_r = 0.5 * d_safe;
    let kappa = 0.05 * (1.0 + (200.0 * (cm - 0.92)).tanh())
        + 0.10 * (1.0 + (200.0 * (cm - 0.97)).tanh());
    let k_n = (2.0 * PI * (d_safe / l_safe) + kappa * (4.1 * (beam / l_safe) - 0.045)).max(0.0);
    let og_term = 1.0 - 1.4 * og / l_r + 0.7 * (og * og) / (l0 * l_r);
    (0.5 * rho * u_fwd.max(0.0) * l_safe * d_safe * k_n * l0 * l_r * og_term).max(0.0)
}

/// ITTC (2021) Eq. (56) lever arm `l` [m] from roll axis (CG) to bilge-keel root.
pub fn ikeda_bilge_keel_arm(beam: f64, draft: f64, sigma: f64, og: f64) -> f64 {
    let d_safe = draft.max(1.0e-6);
    let b_safe = beam.max(1.0e-6);
    let h0 = b_safe / (2.0 * d_safe);
    let m1 = ikeda_bilge_radius(b_safe, d_safe, sigma) / d_safe;
    let m2 = og / d_safe;
    let c_arc = 1.0 - 0.5_f64.sqrt();
    d_safe * (h0 - c_arc * m1).hypot(1.0 - m2 - c_arc * m1)
}

/// ITTC (2021) Eq. (51) / Kawahara (2009) Eq. (37) bilge velocity increment factor `f`.
pub fn ikeda_bilge_keel_vel_factor(sigma: f64) -> f64 {
    1.0 + 0.3 * (-160.0 * (1.0 - sigma).max(0.0)).max(-80.0).exp()
}

/// Exact time-domain `(b_lin_per_len, b_quad_per_len)` split of Ikeda bilge-keel normal-force
/// damping `B'_{BKN0}` (ITTC Eqs. 48 & 50) for a port+starboard pair.
pub fn ikeda_bilge_keel_normal_coeffs(
    rho: f64,
    l_arm: f64,
    f_vel: f64,
    b_bk: f64,
    omega: f64,
) -> (f64, f64) {
    let b_lin = (60.0 / (PI * PI)) * rho * (l_arm * l_arm) * omega * (b_bk * b_bk) * f_vel;
    let b_quad = 2.4 * rho * l_arm.powi(3) * b_bk * (f_vel * f_vel);
    (b_lin, b_quad)
}

/// Exact time-domain `(b_lin_per_len, b_quad_per_len)` split of Ikeda bilge-keel hull-pressure
/// damping `B'_{BKH0}` (ITTC Eqs. 52-57) for a port+starboard pair at reference roll amplitude `phi_ref`.
#[allow(clippy::too_many_arguments)]
pub fn ikeda_bilge_keel_hull_coeffs(
    rho: f64,
    beam: f64,
    draft: f64,
    sigma: f64,
    og: f64,
    b_bk: f64,
    omega: f64,
    phi_ref: f64,
) -> (f64, f64) {
    let d_safe = draft.max(1.0e-6);
    let b_safe = beam.max(1.0e-6);
    let bk_pos = b_bk.max(0.0);
    let bk_gate = 1.0 - (-bk_pos / (1.0e-4 * d_safe)).max(-80.0).exp();
    let h0 = b_safe / (2.0 * d_safe);
    let r_bilge = ikeda_bilge_radius(b_safe, d_safe, sigma);
    let m1 = r_bilge / d_safe;
    let m2 = og / d_safe;
    let m3 = 1.0 - m1 - m2;
    let m4 = h0 - m1;
    let l_arm = ikeda_bilge_keel_arm(b_safe, d_safe, sigma, og);
    let f_vel = ikeda_bilge_keel_vel_factor(sigma);
    let s0 = 0.3 * PI * l_arm * phi_ref.max(0.0) * f_vel + 1.95 * bk_pos;

    let d_h = (h0 - 0.215 * m1).max(1.0e-6);
    let d_1 = (1.0 - 0.215 * m1).max(1.0e-6);
    let denom = d_h * d_1;
    let m5 = (0.414 * h0 + 0.0651 * m1 * m1 - (0.382 * h0 + 0.0106) * m1) / denom;
    let m6 = (0.414 * h0 + 0.0651 * m1 * m1 - (0.382 + 0.0106 * h0) * m1) / denom;

    let arc_len = 0.25 * PI * r_bilge;
    let (m7, m8) = if s0 > arc_len {
        let m7_v = s0 / d_safe - 0.25 * PI * m1;
        (m7_v, m7_v + (2.0_f64.sqrt() - 1.0) * m1)
    } else {
        let ang = (s0 / r_bilge.max(1.0e-9)).clamp(0.0, 0.25 * PI);
        (0.0, 2.0_f64.sqrt() * m1 * (1.0 - ang.cos()))
    };

    let a0 = (m3 + m4) * m8 - m7 * m7;
    let b0 = m4.powi(3) / (3.0 * d_h)
        + ((1.0 - m1).powi(2) * (2.0 * m3 - m2)) / (6.0 * d_1)
        + m1 * (m3 * m5 + m4 * m6);
    let d_sq = d_safe * d_safe;
    let b_lin =
        bk_gate * ((30.0 / (PI * PI)) * rho * l_arm * f_vel * omega * bk_pos * d_sq * a0).max(0.0);
    let b_quad = bk_gate * (0.6 * rho * (l_arm * l_arm) * (f_vel * f_vel) * d_sq * (a0 + b0)).max(0.0);
    (b_lin, b_quad)
}

/// Ikeda et al. (1994) / ITTC (2021) Eqs. (58)-(59) linear forward-speed bilge-keel lift `B_BKL`.
pub fn ikeda_bilge_keel_lift_coeff(rho: f64, u_fwd: f64, l_arm: f64, b_bk: f64) -> f64 {
    PI * rho * u_fwd.max(0.0) * (l_arm * l_arm) * (b_bk * b_bk)
}

#[allow(clippy::too_many_arguments)]
pub fn total_visc_roll_coeffs(
    b_f0: f64,
    b_e20: f64,
    b_l: f64,
    b_bk_lin: f64,
    b_bk_quad: f64,
    b_bk_lift: f64,
    u_fwd: f64,
    omega: f64,
    lpp: f64,
) -> (f64, f64) {
    let b_f = b_f0 * kato_friction_speed_factor(u_fwd, omega, lpp);
    let b_e2 = b_e20 * ikeda_eddy_speed_factor(u_fwd, omega, lpp);
    (b_f + b_l + b_bk_lin + b_bk_lift, b_e2 + b_bk_quad)
}

#[derive(Clone, Debug)]
pub struct RollDampingParams<'a> {
    pub rho: f64,
    pub nu: f64,
    pub omega: f64,
    pub lpp: f64,
    pub beam: f64,
    pub draft: f64,
    pub cb: f64,
    pub cm: f64,
    pub og: f64,
    pub s_wet: Option<f64>,
    pub sections: Option<&'a [HullSection]>,
    pub u_fwd: f64,
    pub b_bk: f64,
    pub l_bk: f64,
    pub sigma_bk: Option<f64>,
    pub phi_ref: f64,
    pub ledger: RollForceLedger,
}

#[derive(Clone, Copy, Debug)]
pub struct RollDampingBreakdown {
    pub r_f: f64,
    pub s_wet: f64,
    pub b_f0: f64,
    pub b_f: f64,
    pub b_e20: f64,
    pub b_e2: f64,
    pub b_l: f64,
    pub b_bk_lin: f64,
    pub b_bk_quad: f64,
    pub b_bk_lift: f64,
    pub l_arm_bk: f64,
    pub b_lin_total: f64,
    pub b_quad_total: f64,
    pub b_eq_at_phi_ref: f64,
}

/// High-level viscous roll damping builder returning `(b_lin_total, b_quad_total, breakdown)`.
/// Validates `params.ledger`, strictly excluding wave-making roll damping `B_W`.
pub fn compute_hull_roll_damping(
    p: &RollDampingParams<'_>,
) -> Result<(f64, f64, RollDampingBreakdown), String> {
    p.ledger.validate()?;
    let sw = p
        .s_wet
        .unwrap_or_else(|| kato_wetted_area_approx(p.lpp, p.draft, p.cb, p.beam));
    let r_f = kato_roll_radius(p.beam, p.draft, p.cb, p.og);
    let b_f0 = kato_friction_coeff(p.rho, sw, r_f, p.nu, p.omega);
    let b_e20 = match p.sections {
        Some(secs) if !secs.is_empty() => ikeda_hull_eddy_quad_coeff(p.rho, secs, p.og),
        _ => kawahara_eddy_quad_coeff(
            p.rho,
            p.lpp,
            p.draft,
            p.beam / p.draft,
            p.cb,
            p.cm,
            p.og / p.draft,
        ),
    };
    let b_l = if p.u_fwd > 0.0 {
        ikeda_hull_lift_coeff(p.rho, p.u_fwd, p.lpp, p.beam, p.draft, p.cm, p.og)
    } else {
        0.0
    };

    let (mut b_bk_lin, mut b_bk_quad, mut b_bk_lift, mut l_arm) = (0.0, 0.0, 0.0, 0.0);
    if p.b_bk > 0.0 && p.l_bk > 0.0 {
        let sig_b = p.sigma_bk.unwrap_or(p.cm);
        l_arm = ikeda_bilge_keel_arm(p.beam, p.draft, sig_b, p.og);
        let f_vel = ikeda_bilge_keel_vel_factor(sig_b);
        let (bn_l, bn_q) = ikeda_bilge_keel_normal_coeffs(p.rho, l_arm, f_vel, p.b_bk, p.omega);
        let (bh_l, bh_q) = ikeda_bilge_keel_hull_coeffs(
            p.rho, p.beam, p.draft, sig_b, p.og, p.b_bk, p.omega, p.phi_ref,
        );
        b_bk_lin = (bn_l + bh_l) * p.l_bk;
        b_bk_quad = (bn_q + bh_q) * p.l_bk;
        b_bk_lift = if p.u_fwd > 0.0 {
            ikeda_bilge_keel_lift_coeff(p.rho, p.u_fwd, l_arm, p.b_bk)
        } else {
            0.0
        };
    }

    let (b_lin, b_quad) = total_visc_roll_coeffs(
        b_f0, b_e20, b_l, b_bk_lin, b_bk_quad, b_bk_lift, p.u_fwd, p.omega, p.lpp,
    );
    let brk = RollDampingBreakdown {
        r_f,
        s_wet: sw,
        b_f0,
        b_f: b_f0 * kato_friction_speed_factor(p.u_fwd, p.omega, p.lpp),
        b_e20,
        b_e2: b_e20 * ikeda_eddy_speed_factor(p.u_fwd, p.omega, p.lpp),
        b_l,
        b_bk_lin,
        b_bk_quad,
        b_bk_lift,
        l_arm_bk: l_arm,
        b_lin_total: b_lin,
        b_quad_total: b_quad,
        b_eq_at_phi_ref: b_lin + (8.0 / (3.0 * PI)) * p.omega * p.phi_ref * b_quad,
    };
    Ok((b_lin, b_quad, brk))
}

/// Extract midpoint immersed cross-sections directly from a 3D triangulated [`MeshArtifact`]
/// in z-up waterline frame (`z <= z_wl`).
pub fn extract_sections_from_mesh(
    mesh: &MeshArtifact,
    n_stations: usize,
    z_wl: f64,
) -> Vec<HullSection> {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut wet_tris: Vec<[[f64; 3]; 3]> = Vec::new();
    for t in &mesh.tris {
        let p = [
            [t[0] as f64, t[1] as f64, t[2] as f64],
            [t[3] as f64, t[4] as f64, t[5] as f64],
            [t[6] as f64, t[7] as f64, t[8] as f64],
        ];
        if p[0][2].min(p[1][2]).min(p[2][2]) < z_wl {
            for v in &p {
                x_min = x_min.min(v[0]);
                x_max = x_max.max(v[0]);
            }
            wet_tris.push(p);
        }
    }
    if wet_tris.is_empty() || n_stations == 0 || x_max <= x_min {
        return Vec::new();
    }

    let dx = (x_max - x_min) / (n_stations as f64);
    let mut sections = Vec::with_capacity(n_stations);
    let edges = [(0usize, 1usize), (1, 2), (2, 0)];

    for i in 0..n_stations {
        let xm = x_min + ((i as f64) + 0.5) * dx;
        let mut segs: Vec<(f64, f64, f64, f64)> = Vec::new();
        for tri in &wet_tris {
            let t_xmin = tri[0][0].min(tri[1][0]).min(tri[2][0]);
            let t_xmax = tri[0][0].max(tri[1][0]).max(tri[2][0]);
            if xm < t_xmin || xm > t_xmax {
                continue;
            }
            let mut hits: Vec<(f64, f64)> = Vec::with_capacity(3);
            for &(e0, e1) in &edges {
                let x0 = tri[e0][0];
                let x1 = tri[e1][0];
                if (x0 - xm) * (x1 - xm) <= 0.0 && (x1 - x0).abs() > 1.0e-12 {
                    let s = (xm - x0) / (x1 - x0);
                    let y = tri[e0][1] + s * (tri[e1][1] - tri[e0][1]);
                    let z = tri[e0][2] + s * (tri[e1][2] - tri[e0][2]);
                    hits.push((y, z));
                }
            }
            if hits.len() < 2 {
                continue;
            }
            let mut best_d2 = -1.0_f64;
            let (mut p0, mut p1) = (hits[0], hits[1]);
            for a_i in 0..hits.len() {
                for b_i in (a_i + 1)..hits.len() {
                    let d2 =
                        (hits[a_i].0 - hits[b_i].0).powi(2) + (hits[a_i].1 - hits[b_i].1).powi(2);
                    if d2 > best_d2 {
                        best_d2 = d2;
                        p0 = hits[a_i];
                        p1 = hits[b_i];
                    }
                }
            }
            if best_d2 <= 1.0e-24 {
                continue;
            }
            let (mut y0, mut z0) = p0;
            let (mut y1, mut z1) = p1;
            if z0 > z_wl && z1 > z_wl {
                continue;
            }
            if z0 > z_wl {
                let s = (z_wl - z1) / (z0 - z1).max(1.0e-12);
                y0 = y1 + s * (y0 - y1);
                z0 = z_wl;
            } else if z1 > z_wl {
                let s = (z_wl - z0) / (z1 - z0).max(1.0e-12);
                y1 = y0 + s * (y1 - y0);
                z1 = z_wl;
            }
            segs.push((y0, z0, y1, z1));
        }
        if segs.is_empty() {
            continue;
        }
        let z_bot = segs
            .iter()
            .fold(f64::INFINITY, |acc, s| acc.min(s.1).min(s.3));
        let d_s = z_wl - z_bot;
        if d_s <= 1.0e-6 {
            continue;
        }
        let n_z = 64usize;
        let dz = d_s / (n_z as f64);
        let mut y_env = vec![0.0_f64; n_z];
        for &(y0, z0, y1, z1) in &segs {
            let (zlo, zhi) = if z0 <= z1 { (z0, z1) } else { (z1, z0) };
            if zhi - zlo <= 1.0e-12 {
                let k = (((z0 - z_bot) / dz).floor() as isize).clamp(0, (n_z - 1) as isize) as usize;
                y_env[k] = y_env[k].max(y0.abs()).max(y1.abs());
            } else {
                for (k, slot) in y_env.iter_mut().enumerate() {
                    let zm = z_bot + ((k as f64) + 0.5) * dz;
                    if zm >= zlo - 1.0e-9 && zm <= zhi + 1.0e-9 {
                        let t = (zm - z0) / (z1 - z0);
                        let yv = (y0 + t * (y1 - y0)).abs();
                        if yv > *slot {
                            *slot = yv;
                        }
                    }
                }
            }
        }
        let nz_idx: Vec<usize> = y_env
            .iter()
            .enumerate()
            .filter_map(|(k, &v)| (v > 0.0).then_some(k))
            .collect();
        if nz_idx.is_empty() {
            continue;
        }
        if nz_idx.len() < n_z {
            // Bridge interior gaps linearly and flat-extrapolate leading/trailing zero bins (matching `roll_damping.py`)
            let first = *nz_idx.first().unwrap();
            let last = *nz_idx.last().unwrap();
            for win in nz_idx.windows(2) {
                let (k0, k1) = (win[0], win[1]);
                if k1 > k0 + 1 {
                    let (v0, v1) = (y_env[k0], y_env[k1]);
                    for k in (k0 + 1)..k1 {
                        let frac = ((k - k0) as f64) / ((k1 - k0) as f64);
                        y_env[k] = v0 + frac * (v1 - v0);
                    }
                }
            }
            for k in 0..first {
                y_env[k] = y_env[first];
            }
            for k in (last + 1)..n_z {
                y_env[k] = y_env[last];
            }
        }
        let y_max = y_env.iter().copied().fold(0.0_f64, f64::max);
        let b_s = 2.0 * y_max;
        let area_s = 2.0 * y_env.iter().sum::<f64>() * dz;
        let sig_s = (area_s / (b_s * d_s).max(1.0e-12)).clamp(0.05, 0.999);
        sections.push(HullSection {
            x_m: xm,
            beam: b_s,
            draft: d_s,
            sigma: sig_s,
            dx,
        });
    }
    sections
}

pub fn heave_section_eddy_cd(beam: f64, draft: f64, sigma: f64) -> f64 {
    if beam <= 0.0 || draft <= 0.0 || sigma <= 0.0 {
        return 0.0;
    }
    let d_safe = draft.max(1.0e-6);
    let b_safe = beam.max(1.0e-6);
    let f1 = ikeda_f1(sigma);
    let r_over_d = (ikeda_bilge_radius(b_safe, d_safe, sigma) / d_safe).clamp(0.0, 1.0);
    let sharp = (1.0 - 0.55 * r_over_d).max(0.0);
    (1.2 * f1 * sharp * sharp).max(0.0)
}

/// Sectional linear & quadratic vertical cross-flow damping per unit length `(b'_lin, b'_quad)`.
pub fn heave_section_visc_coeffs(
    rho: f64,
    beam: f64,
    draft: f64,
    sigma: f64,
    u_fwd: f64,
    c_speed: f64,
) -> (f64, f64) {
    let cd = heave_section_eddy_cd(beam, draft, sigma);
    let q_base = 0.5 * rho * beam.max(0.0) * cd;
    (q_base * c_speed.max(0.0) * u_fwd.max(0.0), q_base)
}

/// Time-domain sectional vertical force and pitch moment `(fz, my)` at station lever arm `r_x`.
pub fn heave_pitch_section_force_moment(
    w_body: f64,
    q_body: f64,
    r_x: f64,
    b_lin: f64,
    b_quad: f64,
) -> (f64, f64) {
    let w_loc = w_body - r_x * q_body;
    let fz = -(b_lin * w_loc + b_quad * w_loc.abs() * w_loc);
    (fz, -r_x * fz)
}

/// Construct Kawahara et al. (2009) methodical hull sections with parallel middle body `pmb`
/// and fullness-matched sectional area (`Cb = Cp * Cm`) and waterplane (`Cw`) curves.
pub fn kawahara_methodical_hull_sections(
    lpp: f64,
    b_over_d: f64,
    cb: f64,
    cm: f64,
    n_stations: usize,
) -> (f64, f64, Vec<HullSection>) {
    let cp = cb / cm;
    let d = lpp / (6.0 * b_over_d);
    let beam = b_over_d * d;
    let pmb = (2.0 * (cb - 0.525)).clamp(0.0, 0.6);
    let cw = (cb + 0.14).min(0.95);
    let f_end = ((cp - pmb) / (1.0 - pmb).max(1.0e-3)).clamp(0.1, 0.95);
    let p_s = f_end / (1.0 - f_end).max(1.0e-3);
    let f_w = ((cw - pmb) / (1.0 - pmb).max(1.0e-3)).clamp(0.1, 0.95);
    let p_w = f_w / (1.0 - f_w).max(1.0e-3);
    let dx = lpp / (n_stations as f64);
    let mut sections = Vec::with_capacity(n_stations);
    for i in 0..n_stations {
        let u = (i as f64 + 0.5) / (n_stations as f64);
        let s = 2.0 * u.min(1.0 - u);
        let (y1, y2) = if s >= 1.0 - pmb {
            (1.0, 1.0)
        } else {
            let t = s / (1.0 - pmb).max(1.0e-6);
            (1.0 - (1.0 - t).powf(p_s), 1.0 - (1.0 - t).powf(p_w))
        };
        let b_s = beam * y2;
        let area_s = (cm * beam * d) * y1;
        if b_s > 1.0e-6 {
            let sig_s = (area_s / (b_s * d)).clamp(0.1, 0.999);
            sections.push(HullSection {
                x_m: -0.5 * lpp + (i as f64 + 0.5) * dx,
                beam: b_s,
                draft: d,
                sigma: sig_s,
                dx,
            });
        }
    }
    (beam, d, sections)
}

/// Analytic parabolic Wigley hull cross-sections `(beam, draft, sigma = 2/3, dx)`.
pub fn extract_sections_from_wigley(
    lpp: f64,
    beam: f64,
    draft: f64,
    n_stations: usize,
) -> Vec<HullSection> {
    let dx = lpp / (n_stations as f64);
    let mut sections = Vec::with_capacity(n_stations);
    for i in 0..n_stations {
        let x = -0.5 * lpp + (i as f64 + 0.5) * dx;
        let xi = 2.0 * x / lpp;
        let b_s = beam * (1.0 - xi * xi).max(0.0);
        if b_s > 1.0e-6 {
            sections.push(HullSection {
                x_m: x,
                beam: b_s,
                draft,
                sigma: 2.0 / 3.0,
                dx,
            });
        }
    }
    sections
}

#[derive(Clone, Copy, Debug)]
pub struct StationSection {
    pub x_m: f64,
    pub beam: f64,
    pub draft: f64,
    pub sigma: f64,
    pub dx: f64,
}

/// Extract immersed midpoint cross-sections `(x_m, beam, draft, sigma, dx)` from `f64` triangles
/// (`roll_damping.py:extract_station_sections_from_tris`), bridging interior seam gaps without
/// extrapolating above fully submerged bulbs or below keels.
pub fn extract_station_sections_from_tris(
    tris: &[[f64; 9]],
    n_stations: usize,
    z_wl: f64,
) -> Vec<StationSection> {
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut any_wet = false;
    for t in tris {
        let zmin = t[2].min(t[5]).min(t[8]);
        if zmin < z_wl {
            any_wet = true;
            for x in [t[0], t[3], t[6]] {
                x_min = x_min.min(x);
                x_max = x_max.max(x);
            }
        }
    }
    if !any_wet || n_stations == 0 || !(x_max > x_min) {
        return Vec::new();
    }
    let dx = (x_max - x_min) / (n_stations as f64);
    let mut sections = Vec::with_capacity(n_stations);
    for i in 0..n_stations {
        let xm = x_min + (i as f64 + 0.5) * dx;
        let mut segs: Vec<(f64, f64, f64, f64)> = Vec::new();
        for t in tris {
            let zmin = t[2].min(t[5]).min(t[8]);
            if zmin >= z_wl {
                continue;
            }
            let tx_min = t[0].min(t[3]).min(t[6]);
            let tx_max = t[0].max(t[3]).max(t[6]);
            if tx_min > xm || tx_max < xm {
                continue;
            }
            let v = [[t[0], t[1], t[2]], [t[3], t[4], t[5]], [t[6], t[7], t[8]]];
            let mut hits = Vec::with_capacity(3);
            for (e0, e1) in [(0, 1), (1, 2), (2, 0)] {
                let (x0, x1) = (v[e0][0], v[e1][0]);
                if (x0 - xm) * (x1 - xm) <= 0.0 && (x1 - x0).abs() > 1.0e-12 {
                    let s = (xm - x0) / (x1 - x0);
                    let y = v[e0][1] + s * (v[e1][1] - v[e0][1]);
                    let z = v[e0][2] + s * (v[e1][2] - v[e0][2]);
                    hits.push((y, z));
                }
            }
            if hits.len() < 2 {
                continue;
            }
            let mut best_d2 = -1.0_f64;
            let mut p0 = hits[0];
            let mut p1 = hits[1];
            for a in 0..hits.len() {
                for b in (a + 1)..hits.len() {
                    let d2 = (hits[a].0 - hits[b].0).powi(2) + (hits[a].1 - hits[b].1).powi(2);
                    if d2 > best_d2 {
                        best_d2 = d2;
                        p0 = hits[a];
                        p1 = hits[b];
                    }
                }
            }
            if best_d2 <= 1.0e-24 {
                continue;
            }
            let (mut y0, mut z0) = p0;
            let (mut y1, mut z1) = p1;
            if z0 > z_wl && z1 > z_wl {
                continue;
            }
            if z0 > z_wl {
                let s = (z_wl - z1) / (z0 - z1).max(1.0e-12);
                y0 = y1 + s * (y0 - y1);
                z0 = z_wl;
            } else if z1 > z_wl {
                let s = (z_wl - z0) / (z1 - z0).max(1.0e-12);
                y1 = y0 + s * (y1 - y0);
                z1 = z_wl;
            }
            segs.push((y0, z0, y1, z1));
        }
        if segs.is_empty() {
            continue;
        }
        let z_bot = segs
            .iter()
            .fold(f64::INFINITY, |acc, s| acc.min(s.1).min(s.3));
        let d_s = z_wl - z_bot;
        if d_s <= 1.0e-6 {
            continue;
        }
        let n_z = 64usize;
        let dz = d_s / (n_z as f64);
        let mut y_env = vec![0.0_f64; n_z];
        for &(y0, z0, y1, z1) in &segs {
            let (zlo, zhi) = if z0 <= z1 { (z0, z1) } else { (z1, z0) };
            if zhi - zlo <= 1.0e-12 {
                let k = (((z0 - z_bot) / dz).floor() as isize).clamp(0, (n_z - 1) as isize) as usize;
                y_env[k] = y_env[k].max(y0.abs()).max(y1.abs());
            } else {
                for (k, slot) in y_env.iter_mut().enumerate() {
                    let zm = z_bot + (k as f64 + 0.5) * dz;
                    if zm >= zlo - 1.0e-9 && zm <= zhi + 1.0e-9 {
                        let t = (zm - z0) / (z1 - z0);
                        *slot = slot.max((y0 + t * (y1 - y0)).abs());
                    }
                }
            }
        }
        let nz_idx: Vec<usize> = y_env
            .iter()
            .enumerate()
            .filter_map(|(k, &v)| (v > 0.0).then_some(k))
            .collect();
        if nz_idx.is_empty() {
            continue;
        }
        if nz_idx.len() < n_z {
            // Bridge interior seam gaps only; leave regions outside [nz_idx[0], nz_idx.last()] at 0.
            let mut filled = vec![0.0_f64; n_z];
            for w in nz_idx.windows(2) {
                let (k0, k1) = (w[0], w[1]);
                let (v0, v1) = (y_env[k0], y_env[k1]);
                for k in k0..=k1 {
                    let frac = (k - k0) as f64 / (k1 - k0) as f64;
                    filled[k] = v0 + frac * (v1 - v0);
                }
            }
            if nz_idx.len() == 1 {
                filled[nz_idx[0]] = y_env[nz_idx[0]];
            }
            y_env = filled;
        }
        let y_max = y_env.iter().copied().fold(0.0_f64, f64::max);
        let b_s = 2.0 * y_max;
        let area_s = 2.0 * y_env.iter().sum::<f64>() * dz;
        let sig_s = (area_s / (b_s * d_s).max(1.0e-12)).clamp(0.05, 0.999);
        sections.push(StationSection {
            x_m: xm,
            beam: b_s,
            draft: d_s,
            sigma: sig_s,
            dx,
        });
    }
    sections
}

#[derive(Clone, Copy, Debug)]
pub struct VerticalDampingBreakdown {
    pub n_stations: usize,
    pub b33_lin: f64,
    pub b35_lin: f64,
    pub b55_lin: f64,
    pub b33_quad: f64,
    pub b55_quad: f64,
}

/// Assemble sectional `(r_x, b_lin_s, b_quad_s)` stations & vertical damping matrix totals,
/// enforcing [`VerticalForceLedger`].
pub fn hull_vertical_damping_stations(
    rho: f64,
    station_sections: &[StationSection],
    x_cg: f64,
    u_fwd: f64,
    c_speed: f64,
    ledger: &VerticalForceLedger,
) -> Result<(Vec<[f64; 3]>, VerticalDampingBreakdown), String> {
    ledger.validate()?;
    let mut rows = Vec::with_capacity(station_sections.len());
    let (mut b33_l, mut b35_l, mut b55_l, mut b33_q, mut b55_q) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for s in station_sections {
        let (bl_p, bq_p) = heave_section_visc_coeffs(rho, s.beam, s.draft, s.sigma, u_fwd, c_speed);
        let bl = bl_p * s.dx;
        let bq = bq_p * s.dx;
        let rx = s.x_m - x_cg;
        rows.push([rx, bl, bq]);
        b33_l += bl;
        b35_l += -rx * bl;
        b55_l += rx * rx * bl;
        b33_q += bq;
        b55_q += rx.abs().powi(3) * bq;
    }
    Ok((
        rows,
        VerticalDampingBreakdown {
            n_stations: station_sections.len(),
            b33_lin: b33_l,
            b35_lin: b35_l,
            b55_lin: b55_l,
            b33_quad: b33_q,
            b55_quad: b55_q,
        },
    ))
}

// ---------------------------------------------------------------------------
// Finite-depth JONSWAP & ACE Southern Ocean irregular-sea wave synthesis
// ---------------------------------------------------------------------------

/// Finite-depth linear dispersion `omega^2 = g * k * tanh(k * h)`.
pub fn dispersion_wavenumber(omega: f64, h: f64) -> f64 {
    if !omega.is_finite() || omega <= 0.0 || !h.is_finite() || h <= 0.0 {
        return 0.0;
    }
    let mut k = (omega * omega / GRAV).max(1.0e-9);
    for _ in 0..60 {
        let th = (k * h).tanh();
        let f = GRAV * k * th - omega * omega;
        let df = GRAV * th + GRAV * k * h * (1.0 - th * th);
        let dk = f / df;
        k -= dk;
        if dk.abs() < 1.0e-14 * k {
            break;
        }
    }
    k
}

fn jonswap_unnorm(omega: f64, wp: f64, gamma: f64) -> f64 {
    if omega <= 0.0 {
        return 0.0;
    }
    let ws = omega.max(1.0e-9);
    let sig = if ws <= wp { 0.07 } else { 0.09 };
    let r = (-((ws - wp).powi(2)) / (2.0 * sig * sig * wp * wp)).exp();
    ws.powi(-5) * (-1.25 * (wp / ws).powi(4)).exp() * gamma.powf(r)
}

fn jonswap_m0_shape(tp: f64, gamma: f64) -> f64 {
    let wp = 2.0 * PI / tp;
    let n = 40_000usize;
    let w0 = 0.2 * wp;
    let w1 = 12.0 * wp;
    let dw = (w1 - w0) / (n as f64);
    let mut sum = 0.0_f64;
    for i in 0..=n {
        sum += jonswap_unnorm(w0 + (i as f64) * dw, wp, gamma);
    }
    sum * dw
}

/// JONSWAP one-sided spectral density `S(omega)` [m^2 s / rad] normalized so `4 * sqrt(m0) == hs`.
pub fn jonswap_spectrum(omega: f64, hs: f64, tp: f64, gamma: f64) -> f64 {
    let wp = 2.0 * PI / tp;
    let m0_shape = jonswap_m0_shape(tp, gamma);
    jonswap_unnorm(omega, wp, gamma) * (hs * hs / 16.0) / m0_shape.max(1.0e-30)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JonswapDiscretization {
    Jittered,
    EqualEnergy,
}

#[derive(Clone, Debug)]
pub struct JonswapSeaSpec {
    pub hs: f64,
    pub tp: f64,
    pub gamma: f64,
    /// Encounter heading [deg] (`180` = head seas, `90` = beam, `65` = stern-quartering).
    pub beta_deg: f64,
    pub h_depth: f64,
    pub k_comp: usize,
    pub w_lo_over_wp: f64,
    pub w_hi_over_wp: f64,
    pub seed: u64,
    pub discretization: JonswapDiscretization,
    /// Optional Longuet-Higgins `cos^(2s)(theta / 2)` directional spreading exponent (`None` = long-crested).
    pub spread_s: Option<f64>,
}

impl Default for JonswapSeaSpec {
    fn default() -> Self {
        Self {
            hs: 0.05,
            tp: 1.5,
            gamma: 3.3,
            beta_deg: 180.0,
            h_depth: 1.6,
            k_comp: 24,
            w_lo_over_wp: 0.65,
            w_hi_over_wp: 2.6,
            seed: 1,
            discretization: JonswapDiscretization::EqualEnergy,
            spread_s: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct JonswapSeaResult {
    pub hs: f64,
    pub hs_discrete: f64,
    pub tp: f64,
    pub peak_dw_over_fwhm: Option<f64>,
    pub waves: Vec<TdWaveSpec>,
}

/// Deterministic splitmix64 PRNG matching clean uniform `[0, 1)` phase draws without external deps.
struct SplitMix64(u64);
impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        lo + (hi - lo) * u
    }
}

/// Synthesizes a `k_comp`-component linear Airy irregular sea as HullWave [`TdWaveSpec`] components.
pub fn synthesize_jonswap_td_waves(spec: &JonswapSeaSpec) -> Result<JonswapSeaResult, String> {
    if spec.k_comp == 0 {
        return Err("k_comp must be >= 1".to_string());
    }
    if !spec.hs.is_finite() || spec.hs < 0.0 || !spec.tp.is_finite() || spec.tp <= 0.0 {
        return Err(format!("invalid JONSWAP Hs={} Tp={}", spec.hs, spec.tp));
    }
    if !spec.gamma.is_finite() || spec.gamma <= 0.0 {
        return Err(format!("invalid JONSWAP gamma={}", spec.gamma));
    }
    if !spec.h_depth.is_finite() || spec.h_depth <= 0.0 {
        return Err(format!("invalid water depth h_depth={}", spec.h_depth));
    }
    if !spec.beta_deg.is_finite() {
        return Err(format!("invalid wave heading beta_deg={}", spec.beta_deg));
    }
    if !spec.w_lo_over_wp.is_finite()
        || !spec.w_hi_over_wp.is_finite()
        || spec.w_lo_over_wp <= 0.0
        || spec.w_hi_over_wp <= spec.w_lo_over_wp
    {
        return Err(format!(
            "invalid JONSWAP frequency band [{}, {}]",
            spec.w_lo_over_wp, spec.w_hi_over_wp
        ));
    }
    if let Some(s) = spec.spread_s
        && (!s.is_finite() || s <= 0.0)
    {
        return Err(format!("spread_s must be positive and finite (got {s})"));
    }
    let wp = 2.0 * PI / spec.tp;
    let w_lo = spec.w_lo_over_wp * wp;
    let w_hi = spec.w_hi_over_wp * wp;
    let dw = (w_hi - w_lo) / (spec.k_comp as f64);
    let mut rng = SplitMix64::new(spec.seed);

    let mut waves = Vec::with_capacity(spec.k_comp);
    let mut peak_dw_over_fwhm = None;

    match spec.discretization {
        JonswapDiscretization::Jittered => {
            let m0_shape = jonswap_m0_shape(spec.tp, spec.gamma);
            for i in 0..spec.k_comp {
                let w = w_lo + ((i as f64) + rng.uniform(0.15, 0.85)) * dw;
                let s_w = jonswap_unnorm(w, wp, spec.gamma) * (spec.hs * spec.hs / 16.0)
                    / m0_shape.max(1.0e-30);
                let amp = (2.0 * s_w * dw).max(0.0).sqrt();
                let k = dispersion_wavenumber(w, spec.h_depth);
                let phase = rng.uniform(0.0, 2.0 * PI);
                waves.push(TdWaveSpec {
                    amp_m: amp,
                    wavelength_m: 2.0 * PI / k,
                    heading_deg: spec.beta_deg,
                    phase_rad: phase,
                });
            }
        }
        JonswapDiscretization::EqualEnergy => {
            let n_grid = 16_384usize;
            let dw_g = (w_hi - w_lo) / (n_grid as f64);
            let mut w_grid = Vec::with_capacity(n_grid + 1);
            let mut s_grid = Vec::with_capacity(n_grid + 1);
            let mut s_peak = 0.0_f64;
            for i in 0..=n_grid {
                let w = w_lo + (i as f64) * dw_g;
                let s = jonswap_unnorm(w, wp, spec.gamma);
                s_peak = s_peak.max(s);
                w_grid.push(w);
                s_grid.push(s);
            }
            let mut cdf = vec![0.0_f64; n_grid + 1];
            for i in 0..n_grid {
                cdf[i + 1] = cdf[i] + 0.5 * (s_grid[i] + s_grid[i + 1]) * dw_g;
            }
            let m0_band = *cdf.last().unwrap();
            if m0_band <= 0.0 {
                return Err(format!("JONSWAP spectrum has zero energy in [{w_lo}, {w_hi}]"));
            }
            for c in &mut cdf {
                *c /= m0_band;
            }
            let mut w_med = Vec::with_capacity(spec.k_comp);
            let mut j = 0usize;
            for i in 0..spec.k_comp {
                let q = ((i as f64) + 0.5) / (spec.k_comp as f64);
                while j + 2 < cdf.len() && cdf[j + 1] < q {
                    j += 1;
                }
                let denom = (cdf[j + 1] - cdf[j]).max(1.0e-18);
                let frac = ((q - cdf[j]) / denom).clamp(0.0, 1.0);
                w_med.push(w_grid[j] + frac * (w_grid[j + 1] - w_grid[j]));
            }
            let amp_eq = spec.hs / (8.0 * (spec.k_comp as f64)).sqrt();
            for &w in &w_med {
                let k = dispersion_wavenumber(w, spec.h_depth);
                let phase = rng.uniform(0.0, 2.0 * PI);
                waves.push(TdWaveSpec {
                    amp_m: amp_eq,
                    wavelength_m: 2.0 * PI / k,
                    heading_deg: spec.beta_deg,
                    phase_rad: phase,
                });
            }
            let first_half = s_grid.iter().position(|&s| s >= 0.5 * s_peak);
            let last_half = s_grid.iter().rposition(|&s| s >= 0.5 * s_peak);
            let fwhm = match (first_half, last_half) {
                (Some(a), Some(b)) if b > a => w_grid[b] - w_grid[a],
                _ => w_hi - w_lo,
            };
            let local_dw = if w_med.len() >= 2 {
                let mut i_near = 0usize;
                for (idx, &w) in w_med.iter().enumerate() {
                    if (w - wp).abs() < (w_med[i_near] - wp).abs() {
                        i_near = idx;
                    }
                }
                if i_near == 0 {
                    w_med[1] - w_med[0]
                } else if i_near + 1 == w_med.len() {
                    w_med[i_near] - w_med[i_near - 1]
                } else {
                    0.5 * (w_med[i_near + 1] - w_med[i_near - 1])
                }
            } else {
                w_hi - w_lo
            };
            peak_dw_over_fwhm = Some(local_dw / fwhm.max(1.0e-12));
        }
    }

    // Apply stratified single-summation Longuet-Higgins cos-2s directional spreading AFTER
    // frequency/amplitude/phase draws so paired long- vs short-crested runs share (omega, a, eps).
    if let Some(spread_s) = spec.spread_s {
        let n_th = 20_000usize;
        let d_th = (2.0 * PI) / (n_th as f64);
        let mut th_grid = Vec::with_capacity(n_th + 1);
        let mut cdf = Vec::with_capacity(n_th + 1);
        let mut acc = 0.0_f64;
        for i in 0..=n_th {
            let th = -PI + (i as f64) * d_th;
            th_grid.push(th);
            acc += (0.5 * th).cos().max(0.0).powf(2.0 * spread_s);
            cdf.push(acc);
        }
        let norm = acc.max(1.0e-30);
        for c in &mut cdf {
            *c /= norm;
        }
        let mut perm: Vec<usize> = (0..spec.k_comp).collect();
        for i in (1..perm.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }
        for (idx, w) in waves.iter_mut().enumerate() {
            let u = ((perm[idx] as f64) + rng.uniform(0.0, 1.0)) / (spec.k_comp as f64);
            let mut lo = 0usize;
            let mut hi = n_th;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if cdf[mid] < u {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let denom = (cdf[hi] - cdf[lo]).max(1.0e-18);
            let frac = ((u - cdf[lo]) / denom).clamp(0.0, 1.0);
            let th = th_grid[lo] + frac * (th_grid[hi] - th_grid[lo]);
            w.heading_deg = spec.beta_deg + th.to_degrees();
        }
    }

    let m0_disc: f64 = 0.5 * waves.iter().map(|w| w.amp_m * w.amp_m).sum::<f64>();
    Ok(JonswapSeaResult {
        hs: spec.hs,
        hs_discrete: 4.0 * m0_disc.sqrt(),
        tp: spec.tp,
        peak_dw_over_fwhm,
        waves,
    })
}

/// Synthesizes an Antarctic Circumnavigation Expedition (ACE) Southern Ocean JONSWAP sea state
/// from `validation/literature/ace_full_scale_sea_state.json`, Froude-scaled by `froude_scale`.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_ace_preset_td_waves(
    repo_root: &Path,
    hs_quantile: f64,
    h_depth: f64,
    beta_deg: f64,
    froude_scale: f64,
    k_comp: usize,
    gamma: f64,
    seed: u64,
) -> Result<JonswapSeaResult, String> {
    if !froude_scale.is_finite() || froude_scale <= 0.0 {
        return Err(format!("froude_scale must be > 0 (got {froude_scale})"));
    }
    let path = repo_root.join("validation/literature/ace_full_scale_sea_state.json");
    let raw = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let curated = val["curated_sea_states"]
        .as_array()
        .ok_or("missing curated_sea_states in ace_full_scale_sea_state.json")?;
    let best = curated
        .iter()
        .min_by(|a, b| {
            let qa = a["hs_quantile"].as_f64().unwrap_or(0.0);
            let qb = b["hs_quantile"].as_f64().unwrap_or(0.0);
            (qa - hs_quantile)
                .abs()
                .partial_cmp(&(qb - hs_quantile).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .ok_or("empty curated_sea_states")?;
    let hs_full = best["Hs_m"].as_f64().ok_or("missing Hs_m")?;
    let tp_full = best["Tp_s"].as_f64().ok_or("missing Tp_s")?;
    synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: hs_full / froude_scale,
        tp: tp_full / froude_scale.sqrt(),
        gamma,
        beta_deg,
        h_depth,
        k_comp,
        w_lo_over_wp: 0.65,
        w_hi_over_wp: 2.6,
        seed,
        discretization: JonswapDiscretization::EqualEnergy,
        spread_s: None,
    })
}

/// Synthesizes one of the TU Delft S175 extreme-wave campaign JONSWAP sea states
/// (`H0016`, `H0020`, `H0024`) from `validation/literature/s175_modern_extreme_waves.json`.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_s175_preset_td_waves(
    repo_root: &Path,
    sea_state_id: &str,
    h_depth: f64,
    beta_deg: f64,
    froude_scale: f64,
    k_comp: usize,
    gamma: f64,
    seed: u64,
) -> Result<(JonswapSeaResult, f64), String> {
    if !froude_scale.is_finite() || froude_scale <= 0.0 {
        return Err(format!("froude_scale must be > 0 (got {froude_scale})"));
    }
    let path = repo_root.join("validation/literature/s175_modern_extreme_waves.json");
    let raw = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let states = &val["campaign_summary"]["sea_states"];
    let st_info = states
        .get(sea_state_id)
        .ok_or_else(|| format!("unknown S175 sea_state_id {sea_state_id}"))?;
    let hs_digits = sea_state_id
        .strip_prefix('H')
        .ok_or_else(|| format!("invalid S175 sea_state_id {sea_state_id}"))?;
    let hs_tank = hs_digits
        .parse::<f64>()
        .map_err(|_| format!("cannot parse Hs from {sea_state_id}"))?
        * 1.0e-3;
    let s_op = st_info["spectral_steepness_s_op"]
        .as_f64()
        .ok_or("missing spectral_steepness_s_op")?;
    let tp_tank = if let Some(tp) = st_info.get("tp_tank_s").and_then(|v| v.as_f64()) {
        tp
    } else {
        let hs_tag = format!("hs{hs_tank:.3}");
        let mut tp_vals = Vec::new();
        if let Some(sheets) = val["logbook_sheets"].as_object() {
            for sheet in sheets.values() {
                if let Some(rows) = sheet["rows"].as_array() {
                    for row in rows.iter().skip(1) {
                        if let Some(wf) = row.get(3).and_then(|v| v.as_str())
                            && wf.contains(&hs_tag)
                            && let Some(after) = wf.split("tpk").nth(1)
                        {
                            let num: String = after
                                .chars()
                                .take_while(|c| c.is_ascii_digit() || *c == '.')
                                .collect();
                            if let Ok(v) = num.parse::<f64>() {
                                tp_vals.push(v);
                            }
                        }
                    }
                }
            }
        }
        if tp_vals.is_empty() {
            0.80
        } else {
            tp_vals.sort_by(f64::total_cmp);
            let m = tp_vals.len();
            if m % 2 == 1 {
                tp_vals[m / 2]
            } else {
                0.5 * (tp_vals[m / 2 - 1] + tp_vals[m / 2])
            }
        }
    };
    let sea = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: hs_tank / froude_scale,
        tp: tp_tank / froude_scale.sqrt(),
        gamma,
        beta_deg,
        h_depth,
        k_comp,
        w_lo_over_wp: 0.65,
        w_hi_over_wp: 2.6,
        seed,
        discretization: JonswapDiscretization::EqualEnergy,
        spread_s: None,
    })?;
    Ok((sea, s_op))
}

/// Synthesize equal-energy components directly from an empirical `(freq_hz, s_f)` buoy spectrum.
pub fn synthesize_empirical_equal_energy_td_waves(
    freq_hz: &[f64],
    s_f: &[f64],
    h_depth: f64,
    beta_deg: f64,
    k_comp: usize,
    seed: u64,
) -> Result<JonswapSeaResult, String> {
    if freq_hz.len() < 2 || freq_hz.len() != s_f.len() || k_comp == 0 {
        return Err("invalid empirical spectrum inputs".to_string());
    }
    if !h_depth.is_finite() || h_depth <= 0.0 {
        return Err(format!("invalid water depth h_depth={h_depth}"));
    }
    if !beta_deg.is_finite() {
        return Err(format!("invalid wave heading beta_deg={beta_deg}"));
    }
    for i in 0..freq_hz.len() {
        if !freq_hz[i].is_finite() || freq_hz[i] < 0.0 {
            return Err(format!("invalid freq_hz[{i}]={}", freq_hz[i]));
        }
        if !s_f[i].is_finite() || s_f[i] < 0.0 {
            return Err(format!("invalid s_f[{i}]={}", s_f[i]));
        }
        if i > 0 && !(freq_hz[i] > freq_hz[i - 1]) {
            return Err(format!(
                "freq_hz must be strictly increasing at index {i}: {} <= {}",
                freq_hz[i],
                freq_hz[i - 1]
            ));
        }
    }
    let mut cdf = vec![0.0_f64; freq_hz.len()];
    for i in 0..(freq_hz.len() - 1) {
        let df = freq_hz[i + 1] - freq_hz[i];
        cdf[i + 1] = cdf[i] + 0.5 * (s_f[i] + s_f[i + 1]) * df;
    }
    let m0 = *cdf.last().unwrap();
    if m0 <= 0.0 || !m0.is_finite() {
        return Err("empirical spectrum has zero energy".to_string());
    }
    let hs = 4.0 * m0.sqrt();
    let amp_eq = hs / (8.0 * (k_comp as f64)).sqrt();
    for c in &mut cdf {
        *c /= m0;
    }
    let mut peak_i = 0usize;
    for i in 1..s_f.len() {
        if s_f[i] > s_f[peak_i] {
            peak_i = i;
        }
    }
    let tp = 1.0 / freq_hz[peak_i].max(1.0e-6);
    let mut rng = SplitMix64::new(seed);
    let mut waves = Vec::with_capacity(k_comp);
    let mut j = 0usize;
    for i in 0..k_comp {
        let q = (i as f64 + 0.5) / (k_comp as f64);
        while j + 2 < cdf.len() && cdf[j + 1] < q {
            j += 1;
        }
        let denom = (cdf[j + 1] - cdf[j]).max(1.0e-18);
        let frac = ((q - cdf[j]) / denom).clamp(0.0, 1.0);
        let f = freq_hz[j] + frac * (freq_hz[j + 1] - freq_hz[j]);
        let w = 2.0 * PI * f.max(1.0e-6);
        let k = dispersion_wavenumber(w, h_depth);
        waves.push(TdWaveSpec {
            amp_m: amp_eq,
            wavelength_m: 2.0 * PI / k,
            heading_deg: beta_deg,
            phase_rad: rng.uniform(0.0, 2.0 * PI),
        });
    }
    let m0_disc: f64 = 0.5 * waves.iter().map(|w| w.amp_m * w.amp_m).sum::<f64>();
    Ok(JonswapSeaResult {
        hs,
        hs_discrete: 4.0 * m0_disc.sqrt(),
        tp,
        peak_dw_over_fwhm: None,
        waves,
    })
}

// ---------------------------------------------------------------------------
// Analytic sphere & two-level SDF brick / offset-hull geometry helpers
// ---------------------------------------------------------------------------

/// Watertight UV-sphere triangle mesh centered at the origin with outward normals.
pub fn make_sphere_mesh(radius: f64, n_theta: usize, n_phi: usize) -> MeshArtifact {
    let mut tris: Vec<[f64; 9]> = Vec::with_capacity(2 * n_theta * n_phi);
    let pt = |th: f64, ph: f64| -> [f64; 3] {
        [
            radius * th.sin() * ph.cos(),
            radius * th.sin() * ph.sin(),
            radius * th.cos(),
        ]
    };
    for i in 0..n_theta {
        let th0 = PI * (i as f64) / (n_theta as f64);
        let th1 = PI * ((i + 1) as f64) / (n_theta as f64);
        for j in 0..n_phi {
            let ph0 = 2.0 * PI * (j as f64) / (n_phi as f64);
            let ph1 = 2.0 * PI * ((j + 1) as f64) / (n_phi as f64);
            let p00 = pt(th0, ph0);
            let p10 = pt(th1, ph0);
            let p11 = pt(th1, ph1);
            let p01 = pt(th0, ph1);
            for (a, mut b, mut c) in [(p00, p10, p11), (p00, p11, p01)] {
                let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let cr = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                let norm = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
                if norm < 1.0e-14 {
                    continue;
                }
                let mid = [
                    (a[0] + b[0] + c[0]) / 3.0,
                    (a[1] + b[1] + c[1]) / 3.0,
                    (a[2] + b[2] + c[2]) / 3.0,
                ];
                if cr[0] * mid[0] + cr[1] * mid[1] + cr[2] * mid[2] < 0.0 {
                    std::mem::swap(&mut b, &mut c);
                }
                tris.push([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]);
            }
        }
    }
    MeshArtifact::from_tris_f64("sphere", &tris)
}

/// Builds an exact format-v2 two-level `SDFBrick` for a sphere of radius `radius` centered at
/// `(0, 0, 0)` with `y = 0` mirror symmetry (`sym_axis = 1`), matching `validate_hullwave_m1.bake_sphere_brick`.
pub fn bake_analytic_sphere_brick(radius: f64, fine_spacing: f64) -> SdfBrickArtifact {
    let pad = 0.06_f64;
    let lo = -radius - pad;
    let hi = radius + pad;
    let nx = ((hi - lo) / fine_spacing).ceil() as usize + 1;
    let ny = (hi / fine_spacing).ceil() as usize + 1;
    let nz = nx;
    let ch = fine_spacing * 4.0;
    let cnx = ((hi - lo) / ch).ceil() as usize + 1;
    let cny = (hi / ch).ceil() as usize + 1;
    let cnz = cnx;
    let bs = 8usize;
    let be = bs + 2;
    let bdx = nx.div_ceil(bs);
    let bdy = ny.div_ceil(bs);
    let bdz = nz.div_ceil(bs);
    let band = 0.05_f64;

    let phi_at = |x: f64, y: f64, z: f64| -> f32 {
        ((x * x + y * y + z * z).sqrt() - radius) as f32
    };

    // Padded coarse grid `[cnx+2, cny+2, cnz+2]` with 1-node linear extrapolation halo
    let (pcx, pcy, pcz) = (cnx + 2, cny + 2, cnz + 2);
    let mut coarse = vec![0.0_f32; pcx * pcy * pcz];
    for ix in 0..pcx {
        let x = lo + ((ix as isize - 1) as f64) * ch;
        for iy in 0..pcy {
            let y = ((iy as isize - 1) as f64) * ch;
            for iz in 0..pcz {
                let z = lo + ((iz as isize - 1) as f64) * ch;
                coarse[(ix * pcy + iy) * pcz + iz] = phi_at(x, y, z);
            }
        }
    }

    // Sparse active fine blocks within narrow band `|phi| <= band`
    let mut slots = vec![-1i32; bdx * bdy * bdz];
    let mut pool: Vec<f32> = Vec::new();
    let mut active_blocks = 0usize;
    let mut block_buf = vec![0.0_f32; be * be * be];
    for bx in 0..bdx {
        for by in 0..bdy {
            for bz in 0..bdz {
                let mut active = false;
                for lx in 0..be {
                    let gx = (bx * bs) as isize + (lx as isize) - 1;
                    let x = lo + (gx as f64) * fine_spacing;
                    for ly in 0..be {
                        let gy = (by * bs) as isize + (ly as isize) - 1;
                        let y = (gy as f64) * fine_spacing;
                        for lz in 0..be {
                            let gz = (bz * bs) as isize + (lz as isize) - 1;
                            let z = lo + (gz as f64) * fine_spacing;
                            let p = phi_at(x, y, z);
                            if (p as f64).abs() <= band {
                                active = true;
                            }
                            block_buf[(lx * be + ly) * be + lz] = p;
                        }
                    }
                }
                if active {
                    slots[(bx * bdy + by) * bdz + bz] = active_blocks as i32;
                    pool.extend_from_slice(&block_buf);
                    active_blocks += 1;
                }
            }
        }
    }
    if pool.is_empty() {
        pool.resize(be * be * be, 1.0);
    }

    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [nx, ny, nz],
            origin: [lo, 0.0, lo],
            spacing: [fine_spacing, fine_spacing, fine_spacing],
            block_size: bs,
            block_dims: [bdx, bdy, bdz],
            active_blocks,
            sym_axis: 1,
            sym_value: 0.0,
            band,
            coarse: SdfCoarseMeta {
                dims: [cnx, cny, cnz],
                origin: [lo, 0.0, lo],
                spacing: [ch, ch, ch],
            },
        },
        slots,
        pool,
        coarse,
    }
}

/// Uniformly scales an [`SdfBrickArtifact`] by `scale`, shifts `x` so the solid bbox midpoint
/// sits at `x = 0`, and optionally flips the `x` axis (`x -> -x`) so canonical `-x = bow` bricks
/// sit in HullWave's `+x = bow` frame with zero re-baking.
pub fn scale_recenter_flip_x_brick(
    src: &SdfBrickArtifact,
    scale: f64,
    flip_x: bool,
) -> Result<SdfBrickArtifact, String> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!("scale must be positive and finite (got {scale})"));
    }
    src.validate()?;
    let m = &src.meta;
    if flip_x && m.sym_axis == 0 {
        return Err("scale_recenter_flip_x_brick cannot flip_x when sym_axis == 0".to_string());
    }
    let [nx, ny, nz] = m.dims;
    let [cnx, cny, cnz] = m.coarse.dims;
    let [bdx, bdy, bdz] = m.block_dims;
    let bs = m.block_size;

    // Locate solid x-bounds `[x_lo, x_hi]` on the fine grid to center midship at x = 0
    let bx0 = m.origin[0];
    let bx1 = m.origin[0] + ((nx.saturating_sub(1)) as f64) * m.spacing[0];
    let by1 = m.origin[1] + ((ny.saturating_sub(1)) as f64) * m.spacing[1];
    let bz0 = m.origin[2];
    let bz1 = m.origin[2] + ((nz.saturating_sub(1)) as f64) * m.spacing[2];
    let mut x_lo = f64::INFINITY;
    let mut x_hi = f64::NEG_INFINITY;
    let mut z_lo = f64::INFINITY;
    let mut z_hi = f64::NEG_INFINITY;
    let mut y_hi_solid = m.origin[1];
    let (sx, sy, sz) = (121usize, 17usize, 33usize);
    for ix in 0..sx {
        let x = bx0 + (bx1 - bx0) * (ix as f64) / ((sx - 1) as f64);
        for iy in 0..sy {
            let y = m.origin[1] + (by1 - m.origin[1]) * (iy as f64) / ((sy - 1) as f64);
            for iz in 0..sz {
                let z = bz0 + (bz1 - bz0) * (iz as f64) / ((sz - 1) as f64);
                if src.sample_phi([x, y, z]) <= 0.0 {
                    x_lo = x_lo.min(x);
                    x_hi = x_hi.max(x);
                    z_lo = z_lo.min(z);
                    z_hi = z_hi.max(z);
                    y_hi_solid = y_hi_solid.max(y);
                }
            }
        }
    }
    let x_mid = if x_lo.is_finite() {
        let dx_s = (bx1 - bx0) / ((sx - 1) as f64);
        let y_probe_hi = (y_hi_solid + (by1 - m.origin[1]) / ((sy - 1) as f64)).min(by1);
        let has_x = |x: f64| -> bool {
            for iy in 0..9 {
                let y = m.origin[1] + (y_probe_hi - m.origin[1]) * (iy as f64) / 8.0;
                for iz in 0..33 {
                    let z = z_lo + (z_hi - z_lo) * (iz as f64) / 32.0;
                    if src.sample_phi([x, y, z]) <= 0.0 {
                        return true;
                    }
                }
            }
            false
        };
        let (mut lo, mut hi) = ((x_lo - dx_s).max(bx0), x_lo);
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            if has_x(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        x_lo = hi;
        let (mut lo, mut hi) = (x_hi, (x_hi + dx_s).min(bx1));
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            if has_x(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        x_hi = lo;
        0.5 * (x_lo + x_hi)
    } else {
        0.5 * (bx0 + bx1)
    };

    let sf = scale as f32;
    let mut out = src.clone();
    out.meta.spacing = [
        m.spacing[0] * scale,
        m.spacing[1] * scale,
        m.spacing[2] * scale,
    ];
    out.meta.band = m.band * scale;
    out.meta.sym_value = m.sym_value * scale;
    out.meta.coarse.spacing = [
        m.coarse.spacing[0] * scale,
        m.coarse.spacing[1] * scale,
        m.coarse.spacing[2] * scale,
    ];

    if !flip_x {
        out.meta.origin = [
            (m.origin[0] - x_mid) * scale,
            m.origin[1] * scale,
            m.origin[2] * scale,
        ];
        out.meta.coarse.origin = [
            (m.coarse.origin[0] - x_mid) * scale,
            m.coarse.origin[1] * scale,
            m.coarse.origin[2] * scale,
        ];
        for v in &mut out.pool {
            *v *= sf;
        }
        for v in &mut out.coarse {
            *v *= sf;
        }
        return Ok(out);
    }

    // Flip X (`x_new = -(x_old - x_mid) * scale`):
    // Coarse padded array has shape `[cnx+2, cny+2, cnz+2]` where index `ix` corresponds to
    // `x_old = c_orig_x + (ix - 1) * ch`. Reversing `ix -> (cnx + 1) - ix` maps
    // `x_old_max = c_orig_x + (cnx - 1) * ch` to `ix_new = 1`, so `c_orig_x_new = -(x_old_max - x_mid) * scale`.
    let c_x_old_max = m.coarse.origin[0] + ((cnx.saturating_sub(1)) as f64) * m.coarse.spacing[0];
    out.meta.coarse.origin = [
        -(c_x_old_max - x_mid) * scale,
        m.coarse.origin[1] * scale,
        m.coarse.origin[2] * scale,
    ];
    let (pcx, pcy, pcz) = (cnx + 2, cny + 2, cnz + 2);
    let mut new_coarse = vec![0.0_f32; src.coarse.len()];
    for ix in 0..pcx {
        let ix_old = pcx - 1 - ix;
        for iy in 0..pcy {
            for iz in 0..pcz {
                new_coarse[(ix * pcy + iy) * pcz + iz] =
                    src.coarse[(ix_old * pcy + iy) * pcz + iz] * sf;
            }
        }
    }
    out.coarse = new_coarse;

    // Fine grid: preserve exact `dims[0] = nx` so trailing zero-padded slices in `bx_old = bdx - 1`
    // (whenever `nx % block_size != 0`) are NEVER shifted into the active fine domain.
    // Padded fine node `px_new in 0..=nx+1` maps identically to `px_old = (nx + 1) - px_new`.
    let f_x_old_max = m.origin[0] + ((nx.saturating_sub(1)) as f64) * m.spacing[0];
    out.meta.origin = [
        -(f_x_old_max - x_mid) * scale,
        m.origin[1] * scale,
        m.origin[2] * scale,
    ];
    if bs > 0 && !src.slots.is_empty() {
        let be = bs + 2;
        let blk_len = be * be * be;
        let mut new_slots = vec![-1i32; bdx * bdy * bdz];
        let mut new_pool: Vec<f32> = Vec::with_capacity(src.pool.len());
        let mut active_blocks = 0usize;
        let mut blk = vec![0.0_f32; blk_len];

        for bx_new in 0..bdx {
            let gx_new_lo = bx_new * bs;
            if gx_new_lo >= nx {
                continue;
            }
            let gx_new_hi = ((bx_new + 1) * bs).min(nx) - 1;
            let bx_old_lo = ((nx - 1) - gx_new_hi) / bs;
            let bx_old_hi = ((nx - 1) - gx_new_lo) / bs;

            for by in 0..bdy {
                for bz in 0..bdz {
                    let any_active = (bx_old_lo..=bx_old_hi)
                        .any(|bx_o| src.slots[(bx_o * bdy + by) * bdz + bz] >= 0);
                    if !any_active {
                        continue;
                    }
                    blk.fill(0.0);
                    for lx_new in 0..be {
                        let px_new = bx_new * bs + lx_new;
                        if px_new > nx + 1 {
                            continue;
                        }
                        let px_old = (nx + 1) - px_new;
                        let gx_old_c = px_old.saturating_sub(1).min(nx - 1);
                        let bx_old = gx_old_c / bs;
                        let lx_old = px_old - bx_old * bs;
                        let s_old = src.slots[(bx_old * bdy + by) * bdz + bz];
                        if s_old >= 0 {
                            let src_base = (s_old as usize) * blk_len;
                            for ly in 0..be {
                                let py = by * bs + ly;
                                if py > ny + 1 {
                                    continue;
                                }
                                for lz in 0..be {
                                    let pz = bz * bs + lz;
                                    if pz > nz + 1 {
                                        continue;
                                    }
                                    blk[(lx_new * be + ly) * be + lz] =
                                        src.pool[src_base + (lx_old * be + ly) * be + lz] * sf;
                                }
                            }
                        } else {
                            // Apron slice crossing an inactive old block (far from band): sample exact coarse SDF
                            let x_old = m.origin[0] + ((px_old as isize) - 1) as f64 * m.spacing[0];
                            for ly in 0..be {
                                let py = by * bs + ly;
                                if py > ny + 1 {
                                    continue;
                                }
                                let y_old =
                                    m.origin[1] + ((py as isize) - 1) as f64 * m.spacing[1];
                                for lz in 0..be {
                                    let pz = bz * bs + lz;
                                    if pz > nz + 1 {
                                        continue;
                                    }
                                    let z_old =
                                        m.origin[2] + ((pz as isize) - 1) as f64 * m.spacing[2];
                                    blk[(lx_new * be + ly) * be + lz] =
                                        (src.sample_phi([x_old, y_old, z_old]) as f32) * sf;
                                }
                            }
                        }
                    }
                    new_slots[(bx_new * bdy + by) * bdz + bz] = active_blocks as i32;
                    new_pool.extend_from_slice(&blk);
                    active_blocks += 1;
                }
            }
        }
        if new_pool.is_empty() {
            new_pool.resize(blk_len, 1.0);
        }
        out.meta.active_blocks = active_blocks;
        out.slots = new_slots;
        out.pool = new_pool;
    } else if !src.pool.is_empty() {
        let (px, py, pz) = (nx + 2, ny + 2, nz + 2);
        if src.pool.len() != px * py * pz {
            return Err(format!(
                "dense pool length {} does not match padded dims {}x{}x{}",
                src.pool.len(),
                px,
                py,
                pz
            ));
        }
        let mut new_pool = vec![0.0_f32; src.pool.len()];
        for ix in 0..px {
            let ix_old = px - 1 - ix;
            for iy in 0..py {
                for iz in 0..pz {
                    new_pool[(ix * py + iy) * pz + iz] =
                        src.pool[(ix_old * py + iy) * pz + iz] * sf;
                }
            }
        }
        out.pool = new_pool;
    }

    Ok(out)
}

/// Resamples an existing validated two-level [`SdfBrickArtifact`] onto a target isotropic fine
/// spacing `h_fine` with coarse grid spacing `h_fine * coarse_factor` (`block_size = 8`, narrow
/// band `3.2 * h_fine`, exact `y = 0` symmetry mirror ghost layer when `sym_axis == 1`).
///
/// Useful for matching a coarser sigma-grid's overhang smoothing scale (e.g. `h_fine = 0.030 m`,
/// `coarse_factor = 4` on KCS Case 2.10) directly from a high-resolution CAD SDF brick without
/// triangle-mesh winding-number artifacts on the symmetry plane.
pub fn resample_two_level_brick(
    src: &SdfBrickArtifact,
    h_fine: f64,
    coarse_factor: usize,
) -> Result<SdfBrickArtifact, String> {
    if !h_fine.is_finite() || h_fine <= 0.0 {
        return Err(format!("h_fine must be finite and positive, got {h_fine}"));
    }
    if coarse_factor == 0 {
        return Err("coarse_factor must be >= 1".to_string());
    }
    src.validate()?;
    let m = &src.meta;
    let bx0 = m.origin[0];
    let bx1 = m.origin[0] + ((m.dims[0].saturating_sub(1)) as f64) * m.spacing[0];
    let by0 = m.origin[1];
    let by1 = m.origin[1] + ((m.dims[1].saturating_sub(1)) as f64) * m.spacing[1];
    let bz0 = m.origin[2];
    let bz1 = m.origin[2] + ((m.dims[2].saturating_sub(1)) as f64) * m.spacing[2];

    let pad_f = 4.25 * h_fine;
    let f_ox = if m.sym_axis == 0 { m.sym_value } else { bx0 - pad_f };
    let f_oy = if m.sym_axis == 1 { m.sym_value } else { by0 - pad_f };
    let f_oz = if m.sym_axis == 2 { m.sym_value } else { bz0 - pad_f };
    let f_xhi = bx1 + pad_f;
    let f_yhi = by1 + pad_f;
    let f_zhi = bz1 + pad_f;

    let checked_dim = |extent: f64, h: f64, label: &str| -> Result<usize, String> {
        let raw = (extent / h).ceil();
        if !raw.is_finite() || raw < 0.0 || raw > 2047.0 {
            return Err(format!(
                "resampled {label} dimension exceeds 2048 safety cap (extent={extent}, h={h})"
            ));
        }
        Ok(((raw as usize) + 1).max(4))
    };
    let nx = checked_dim(f_xhi - f_ox, h_fine, "fine x")?;
    let ny = checked_dim(f_yhi - f_oy, h_fine, "fine y")?;
    let nz = checked_dim(f_zhi - f_oz, h_fine, "fine z")?;
    let total_fine = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| "resampled fine grid dims overflow".to_string())?;
    if total_fine > 64_000_000 {
        return Err(format!(
            "resampled fine grid {nx}x{ny}x{nz} ({total_fine} nodes) exceeds 64M node safety cap"
        ));
    }

    let bs = 8usize;
    let be = bs + 2;
    let blk_len = be * be * be;
    let bdx = nx.div_ceil(bs);
    let bdy = ny.div_ceil(bs);
    let bdz = nz.div_ceil(bs);
    let band = 3.2 * h_fine;

    // 1. Evaluate fine grid once on `[0..nx, 0..ny, 0..nz]`
    let mut fine_vals = vec![0.0_f32; nx * ny * nz];
    for ix in 0..nx {
        let x = f_ox + (ix as f64) * h_fine;
        for iy in 0..ny {
            let y = f_oy + (iy as f64) * h_fine;
            let row = (ix * ny + iy) * nz;
            for iz in 0..nz {
                let z = f_oz + (iz as f64) * h_fine;
                fine_vals[row + iz] = src.sample_phi([x, y, z]) as f32;
            }
        }
    }

    // 2. Pack sparse active narrow-band blocks (`|phi| <= band + h_fine`, matching `hull_sdf_baker.py`)
    let act_band = band + h_fine;
    let mut slots = vec![-1i32; bdx * bdy * bdz];
    let mut pool: Vec<f32> = Vec::new();
    let mut active_blocks = 0usize;
    let mut blk = vec![0.0_f32; blk_len];
    for bx in 0..bdx {
        let ix_end = ((bx + 1) * bs).min(nx);
        for by in 0..bdy {
            let iy_end = ((by + 1) * bs).min(ny);
            for bz in 0..bdz {
                let iz_end = ((bz + 1) * bs).min(nz);
                let mut hit = false;
                'scan: for ix in (bx * bs)..ix_end {
                    for iy in (by * bs)..iy_end {
                        let row = (ix * ny + iy) * nz;
                        for iz in (bz * bs)..iz_end {
                            if (fine_vals[row + iz].abs() as f64) <= act_band {
                                hit = true;
                                break 'scan;
                            }
                        }
                    }
                }
                if !hit {
                    continue;
                }
                for lx in 0..be {
                    let gx = (bx * bs + lx) as isize - 1;
                    let x = f_ox + (gx as f64) * h_fine;
                    for ly in 0..be {
                        let gy = (by * bs + ly) as isize - 1;
                        let y = f_oy + (gy as f64) * h_fine;
                        for lz in 0..be {
                            let gz = (bz * bs + lz) as isize - 1;
                            let val = if gx >= 0
                                && (gx as usize) < nx
                                && gy >= 0
                                && (gy as usize) < ny
                                && gz >= 0
                                && (gz as usize) < nz
                            {
                                fine_vals[((gx as usize) * ny + (gy as usize)) * nz + (gz as usize)]
                            } else {
                                let z = f_oz + (gz as f64) * h_fine;
                                src.sample_phi([x, y, z]) as f32
                            };
                            blk[(lx * be + ly) * be + lz] = val;
                        }
                    }
                }
                slots[(bx * bdy + by) * bdz + bz] = active_blocks as i32;
                pool.extend_from_slice(&blk);
                active_blocks += 1;
            }
        }
    }
    if pool.is_empty() {
        // Leave all slots = -1 and active_blocks = 0 so sampling falls back cleanly to the
        // coarse grid (matching `scale_recenter_flip_x_brick`) while keeping a non-empty GPU buffer.
        pool.resize(blk_len, 1.0);
    }

    // 3. Coarse background grid (`h_c = coarse_factor * h_fine`, 2-cell exterior margin)
    let h_c = h_fine * (coarse_factor as f64);
    let pad_c = 2.0 * h_c;
    let c_ox = if m.sym_axis == 0 { m.sym_value } else { f_ox - pad_c };
    let c_oy = if m.sym_axis == 1 { m.sym_value } else { f_oy - pad_c };
    let c_oz = if m.sym_axis == 2 { m.sym_value } else { f_oz - pad_c };
    let f_x_end = f_ox + ((nx - 1) as f64) * h_fine;
    let f_y_end = f_oy + ((ny - 1) as f64) * h_fine;
    let f_z_end = f_oz + ((nz - 1) as f64) * h_fine;
    let cnx = checked_dim(f_x_end + pad_c - c_ox, h_c, "coarse x")?;
    let cny = checked_dim(f_y_end + pad_c - c_oy, h_c, "coarse y")?;
    let cnz = checked_dim(f_z_end + pad_c - c_oz, h_c, "coarse z")?;
    let (pcx, pcy, pcz) = (cnx + 2, cny + 2, cnz + 2);
    let mut coarse = vec![0.0_f32; pcx * pcy * pcz];
    for ix in 0..pcx {
        let x = c_ox + ((ix as isize) - 1) as f64 * h_c;
        for iy in 0..pcy {
            let y = c_oy + ((iy as isize) - 1) as f64 * h_c;
            for iz in 0..pcz {
                let z = c_oz + ((iz as isize) - 1) as f64 * h_c;
                coarse[(ix * pcy + iy) * pcz + iz] = src.sample_phi([x, y, z]) as f32;
            }
        }
    }

    let out = SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [nx, ny, nz],
            origin: [f_ox, f_oy, f_oz],
            spacing: [h_fine, h_fine, h_fine],
            sym_axis: m.sym_axis,
            sym_value: m.sym_value,
            band,
            block_size: bs,
            block_dims: [bdx, bdy, bdz],
            active_blocks,
            coarse: SdfCoarseMeta {
                dims: [cnx, cny, cnz],
                origin: [c_ox, c_oy, c_oz],
                spacing: [h_c, h_c, h_c],
            },
        },
        slots,
        pool,
        coarse,
    };
    out.validate()?;
    Ok(out)
}

/// Extracts a watertight offset-hull triangle [`MeshArtifact`] directly from a symmetric
/// (`sym_axis = 1`, `sym_value = 0`) [`SdfBrickArtifact`] by bisecting `phi(x, y, z) == 0` for
/// half-breadth `hb(x, z) >= 0` on an `(nx_s, nz_s)` surface grid, matching `make_offset_hull_tris`.
pub fn extract_offset_mesh_from_brick(
    name: &str,
    brick: &SdfBrickArtifact,
    nx_s: usize,
    nz_s: usize,
) -> Result<MeshArtifact, String> {
    if nx_s == 0 || nz_s == 0 {
        return Err(format!(
            "extract_offset_mesh_from_brick requires nx_s >= 1 and nz_s >= 1 (got {nx_s}x{nz_s})"
        ));
    }
    brick.validate()?;
    let m = &brick.meta;
    if m.sym_axis != 1 || m.sym_value.abs() > 1.0e-12 {
        return Err(format!(
            "extract_offset_mesh_from_brick requires sym_axis == 1 and sym_value == 0 (got sym_axis={}, sym_value={})",
            m.sym_axis, m.sym_value
        ));
    }
    let bx0 = m.origin[0];
    let bx1 = m.origin[0] + ((m.dims[0].saturating_sub(1)) as f64) * m.spacing[0];
    let by1 = m.origin[1] + ((m.dims[1].saturating_sub(1)) as f64) * m.spacing[1];
    let bz0 = m.origin[2];
    let bz1 = m.origin[2] + ((m.dims[2].saturating_sub(1)) as f64) * m.spacing[2];

    // 1. Find tight solid bounding box `[x_lo, x_hi] x [0, y_hi] x [z_lo, z_hi]`
    let (mut x_lo, mut x_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut z_lo, mut z_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut y_hi = 0.0_f64;
    let (px, py, pz) = (161usize, 33usize, 65usize);
    for ix in 0..px {
        let x = bx0 + (bx1 - bx0) * (ix as f64) / ((px - 1) as f64);
        for iy in 0..py {
            let y = by1 * (iy as f64) / ((py - 1) as f64);
            for iz in 0..pz {
                let z = bz0 + (bz1 - bz0) * (iz as f64) / ((pz - 1) as f64);
                if brick.sample_phi([x, y, z]) <= 0.0 {
                    x_lo = x_lo.min(x);
                    x_hi = x_hi.max(x);
                    z_lo = z_lo.min(z);
                    z_hi = z_hi.max(z);
                    y_hi = y_hi.max(y);
                }
            }
        }
    }
    if !x_lo.is_finite() || !z_lo.is_finite() || y_hi <= 1.0e-6 {
        return Err(format!("brick {name} has no solid interior"));
    }
    // Tighten x/z bounds to exact `phi <= 0` extremities (avoiding empty-fluid skirts outside hull)
    let dx_m = (bx1 - bx0) / ((px - 1) as f64);
    let dz_m = (bz1 - bz0) / ((pz - 1) as f64);
    let has_solid_at_x = |x: f64, zlo_b: f64, zhi_b: f64| -> bool {
        for iz in 0..33 {
            let z = zlo_b + (zhi_b - zlo_b) * (iz as f64) / 32.0;
            if brick.sample_phi([x, 0.0, z]) <= 0.0 {
                return true;
            }
        }
        false
    };
    let has_solid_at_z = |z: f64, xlo_b: f64, xhi_b: f64| -> bool {
        for ix in 0..49 {
            let x = xlo_b + (xhi_b - xlo_b) * (ix as f64) / 48.0;
            if brick.sample_phi([x, 0.0, z]) <= 0.0 {
                return true;
            }
        }
        false
    };
    {
        let (mut lo, mut hi) = ((x_lo - dx_m).max(bx0), x_lo);
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            if has_solid_at_x(mid, z_lo, z_hi) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        x_lo = hi;
        let (mut lo, mut hi) = (x_hi, (x_hi + dx_m).min(bx1));
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            if has_solid_at_x(mid, z_lo, z_hi) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        x_hi = lo;
        let (mut lo, mut hi) = ((z_lo - dz_m).max(bz0), z_lo);
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            if has_solid_at_z(mid, x_lo, x_hi) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        z_lo = hi;
        let (mut lo, mut hi) = (z_hi, (z_hi + dz_m).min(bz1));
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            if has_solid_at_z(mid, x_lo, x_hi) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        z_hi = lo;
    }
    let y_search_max = (y_hi + 2.0 * m.spacing[1]).min(by1);

    let xs: Vec<f64> = (0..=nx_s)
        .map(|i| x_lo + (x_hi - x_lo) * (i as f64) / (nx_s as f64))
        .collect();
    let zs: Vec<f64> = (0..=nz_s)
        .map(|k| z_lo + (z_hi - z_lo) * (k as f64) / (nz_s as f64))
        .collect();

    // 2. Sample half-breadth `hb[i * (nz_s + 1) + k]` by scanning from y_search_max inward
    let ny_scan = 48usize;
    let mut hb = vec![0.0_f64; (nx_s + 1) * (nz_s + 1)];
    for (i, &x) in xs.iter().enumerate() {
        for (k, &z) in zs.iter().enumerate() {
            // Find outermost y where phi(x, y, z) <= 0
            let mut y_in = -1.0_f64;
            let mut y_out = y_search_max;
            for j in (0..=ny_scan).rev() {
                let y = y_search_max * (j as f64) / (ny_scan as f64);
                let p = brick.sample_phi([x, y, z]);
                if p <= 0.0 {
                    y_in = y;
                    break;
                }
                y_out = y;
            }
            if y_in >= 0.0 {
                let mut lo = y_in;
                let mut hi = y_out;
                for _ in 0..16 {
                    let mid = 0.5 * (lo + hi);
                    if brick.sample_phi([x, mid, z]) <= 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                hb[i * (nz_s + 1) + k] = 0.5 * (lo + hi);
            }
        }
    }

    // 3. Build watertight closed triangle mesh (port + starboard + ends + keel + deck)
    let mut tris: Vec<[f64; 9]> = Vec::new();
    let mut push_tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        if (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt() >= 1.0e-13 {
            tris.push([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]);
        }
    };
    let h_at = |i: usize, k: usize| hb[i * (nz_s + 1) + k];

    for side in [1.0_f64, -1.0_f64] {
        for i in 0..nx_s {
            for k in 0..nz_s {
                let (y00, y10, y11, y01) =
                    (h_at(i, k), h_at(i + 1, k), h_at(i + 1, k + 1), h_at(i, k + 1));
                if y00.max(y10).max(y11).max(y01) < 1.0e-8 {
                    continue;
                }
                let p00 = [xs[i], side * y00, zs[k]];
                let p10 = [xs[i + 1], side * y10, zs[k]];
                let p11 = [xs[i + 1], side * y11, zs[k + 1]];
                let p01 = [xs[i], side * y01, zs[k + 1]];
                if side > 0.0 {
                    push_tri(p00, p11, p10);
                    push_tri(p00, p01, p11);
                } else {
                    push_tri(p00, p10, p11);
                    push_tri(p00, p11, p01);
                }
            }
        }
    }
    // Stern (x = xs[0], outward -x) & Bow (x = xs[nx_s], outward +x) closures
    for (end_i, plus_x) in [(0usize, false), (nx_s, true)] {
        for k in 0..nz_s {
            let (y0, y1) = (h_at(end_i, k), h_at(end_i, k + 1));
            if y0.max(y1) < 1.0e-8 {
                continue;
            }
            let p0p = [xs[end_i], y0, zs[k]];
            let p0m = [xs[end_i], -y0, zs[k]];
            let p1m = [xs[end_i], -y1, zs[k + 1]];
            let p1p = [xs[end_i], y1, zs[k + 1]];
            if plus_x {
                push_tri(p0p, p1m, p0m);
                push_tri(p0p, p1p, p1m);
            } else {
                push_tri(p0p, p0m, p1m);
                push_tri(p0p, p1m, p1p);
            }
        }
    }
    // Keel (z = zs[0], outward -z) & Deck (z = zs[nz_s], outward +z) closures
    for (k_end, plus_z) in [(0usize, false), (nz_s, true)] {
        for i in 0..nx_s {
            let (y0, y1) = (h_at(i, k_end), h_at(i + 1, k_end));
            if y0.max(y1) < 1.0e-8 {
                continue;
            }
            let p0p = [xs[i], y0, zs[k_end]];
            let p1p = [xs[i + 1], y1, zs[k_end]];
            let p1m = [xs[i + 1], -y1, zs[k_end]];
            let p0m = [xs[i], -y0, zs[k_end]];
            if plus_z {
                // (p1m - p0p) x (p1p - p0p) = (+dx, -2y, 0) x (+dx, 0, 0) = (0, 0, +2*dx*y) -> +z
                push_tri(p0p, p1m, p1p);
                push_tri(p0p, p0m, p1m);
            } else {
                // (p1p - p0p) x (p1m - p0p) = (0, 0, -2*dx*y) -> -z
                push_tri(p0p, p1p, p1m);
                push_tri(p0p, p1m, p0m);
            }
        }
    }

    Ok(MeshArtifact::from_tris_f64(name, &tris))
}

/// Extracts a clean `(xs, zs, hb)` half-breadth offset table (row-major `xs.len() * zs.len()`,
/// including `z = 0.0` explicitly when the hull crosses the waterline) from a symmetric
/// (`sym_axis == 1`) [`SdfBrickArtifact`] by bisecting `phi(x, y, z) == 0` in `y >= 0`.
pub fn extract_offset_table_from_brick(
    brick: &SdfBrickArtifact,
    n_x: usize,
    n_z: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    if n_x < 2 || n_z < 2 {
        return Err(format!(
            "extract_offset_table_from_brick requires n_x >= 2 and n_z >= 2 (got {n_x}x{n_z})"
        ));
    }
    brick.validate()?;
    let m = &brick.meta;
    if m.sym_axis != 1 || m.sym_value.abs() > 1.0e-12 {
        return Err(format!(
            "extract_offset_table_from_brick requires sym_axis == 1 and sym_value == 0 (got sym_axis={}, sym_value={})",
            m.sym_axis, m.sym_value
        ));
    }
    let bx0 = m.origin[0];
    let bx1 = m.origin[0] + ((m.dims[0].saturating_sub(1)) as f64) * m.spacing[0];
    let by1 = m.origin[1] + ((m.dims[1].saturating_sub(1)) as f64) * m.spacing[1];
    let bz0 = m.origin[2];
    let bz1 = m.origin[2] + ((m.dims[2].saturating_sub(1)) as f64) * m.spacing[2];

    let (px, pz) = (161usize, 81usize);
    let x_scan: Vec<f64> = (0..px)
        .map(|i| bx0 + (bx1 - bx0) * (i as f64) / ((px - 1) as f64))
        .collect();
    let z_scan: Vec<f64> = (0..pz)
        .map(|k| bz0 + (bz1 - bz0) * (k as f64) / ((pz - 1) as f64))
        .collect();
    let (mut ix_lo, mut ix_hi) = (usize::MAX, 0usize);
    let (mut iz_lo, mut iz_hi) = (usize::MAX, 0usize);
    for (i, &x) in x_scan.iter().enumerate() {
        for (k, &z) in z_scan.iter().enumerate() {
            if brick.sample_phi([x, 0.0, z]) < 0.0 {
                ix_lo = ix_lo.min(i);
                ix_hi = ix_hi.max(i);
                iz_lo = iz_lo.min(k);
                iz_hi = iz_hi.max(k);
            }
        }
    }
    if ix_lo == usize::MAX || iz_lo == usize::MAX {
        return Err("brick has no solid interior along centerplane y = 0".to_string());
    }
    let x_lo = x_scan[ix_lo.saturating_sub(1)];
    let x_hi = x_scan[(ix_hi + 1).min(px - 1)];
    let z_lo = z_scan[iz_lo.saturating_sub(1)];
    let z_hi = z_scan[(iz_hi + 1).min(pz - 1)];

    let xs: Vec<f64> = (0..n_x)
        .map(|i| x_lo + (x_hi - x_lo) * (i as f64) / ((n_x - 1) as f64))
        .collect();
    let zs: Vec<f64> = if z_lo < 0.0 && z_hi > 0.0 && n_z >= 3 {
        let n_below = (((n_z as f64) * (-z_lo) / (z_hi - z_lo).max(1.0e-6)).round() as usize)
            .max(12.min(n_z - 1))
            .max(2)
            .min(n_z - 1);
        let n_above = (n_z - n_below + 1).max(6);
        let mut v = Vec::with_capacity(n_below + n_above - 1);
        for k in 0..n_below {
            v.push(z_lo + (0.0 - z_lo) * (k as f64) / ((n_below - 1) as f64));
        }
        for k in 1..n_above {
            v.push(z_hi * (k as f64) / ((n_above - 1) as f64));
        }
        v
    } else {
        (0..n_z)
            .map(|k| z_lo + (z_hi - z_lo) * (k as f64) / ((n_z - 1) as f64))
            .collect()
    };

    let nz_out = zs.len();
    let mut hb = vec![0.0_f64; n_x * nz_out];
    for (i, &x) in xs.iter().enumerate() {
        for (k, &z) in zs.iter().enumerate() {
            if brick.sample_phi([x, 0.0, z]) < 0.0 {
                let (mut lo, mut hi) = (0.0_f64, by1);
                for _ in 0..22 {
                    let mid = 0.5 * (lo + hi);
                    if brick.sample_phi([x, mid, z]) < 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                hb[i * nz_out + k] = 0.5 * (lo + hi);
            }
        }
    }
    Ok((xs, zs, hb))
}

/// Builds a closed outward-CCW triangle [`MeshArtifact`] directly from a symmetric `(xs, zs, hb)`
/// half-breadth offset table (`hb[ix * zs.len() + iz] >= 0`), optionally capping at `z_cap`.
///
/// Mirrors `make_offset_hull_tris` / `gen_lam_hydro.py:offset_table_to_closed_tris`.
pub fn offset_table_to_mesh(
    name: &str,
    xs_in: &[f64],
    zs_in: &[f64],
    hb_in: &[f64],
    z_cap: Option<f64>,
) -> Result<MeshArtifact, String> {
    let nx_in = xs_in.len();
    let nz_in = zs_in.len();
    if nx_in < 2 || nz_in < 2 || hb_in.len() != nx_in * nz_in {
        return Err(format!(
            "invalid offset table dimensions: xs={} zs={} hb={}",
            nx_in,
            nz_in,
            hb_in.len()
        ));
    }
    if xs_in.iter().any(|v| !v.is_finite())
        || zs_in.iter().any(|v| !v.is_finite())
        || hb_in.iter().any(|v| !v.is_finite())
    {
        return Err("offset table contains non-finite coordinates or half-breadths".to_string());
    }
    if zs_in.windows(2).any(|w| !(w[1] > w[0])) {
        return Err("offset table zs must be strictly ascending".to_string());
    }
    let reverse_x = xs_in[nx_in - 1] < xs_in[0];
    let xs: Vec<f64> = if reverse_x {
        xs_in.iter().rev().copied().collect()
    } else {
        xs_in.to_vec()
    };
    if xs.windows(2).any(|w| !(w[1] > w[0])) {
        return Err("offset table xs must be strictly monotonic".to_string());
    }
    let zs: Vec<f64> = match z_cap {
        Some(zc) => {
            let mut v: Vec<f64> = zs_in.iter().copied().filter(|&z| z < zc - 1.0e-12).collect();
            v.push(zc);
            v
        }
        None => zs_in.to_vec(),
    };
    let nz = zs.len();
    if nz < 2 {
        return Err(format!("z_cap left fewer than 2 vertical levels (nz={nz})"));
    }

    let interp_y = |i_src: usize, zq: f64| -> f64 {
        let row = &hb_in[i_src * nz_in..(i_src + 1) * nz_in];
        if zq <= zs_in[0] {
            return row[0].max(0.0);
        }
        if zq >= zs_in[nz_in - 1] {
            return row[nz_in - 1].max(0.0);
        }
        let k = zs_in.partition_point(|&z| z < zq).saturating_sub(1).min(nz_in - 2);
        let dz = zs_in[k + 1] - zs_in[k];
        let t = if dz.abs() > 1.0e-15 {
            ((zq - zs_in[k]) / dz).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (row[k] + t * (row[k + 1] - row[k])).max(0.0)
    };
    let mut hb = vec![0.0_f64; nx_in * nz];
    for i in 0..nx_in {
        let i_src = if reverse_x { nx_in - 1 - i } else { i };
        for (k, &z) in zs.iter().enumerate() {
            hb[i * nz + k] = interp_y(i_src, z);
        }
    }

    let mut tris: Vec<[f64; 9]> = Vec::new();
    let mut push_tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        if (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt() >= 1.0e-13 {
            tris.push([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]);
        }
    };
    let h_at = |i: usize, k: usize| hb[i * nz + k];
    let nx = nx_in - 1;
    let nz_m1 = nz - 1;

    for side in [1.0_f64, -1.0_f64] {
        for i in 0..nx {
            for k in 0..nz_m1 {
                let (y00, y10, y11, y01) =
                    (h_at(i, k), h_at(i + 1, k), h_at(i + 1, k + 1), h_at(i, k + 1));
                if y00.max(y10).max(y11).max(y01) < 1.0e-8 {
                    continue;
                }
                let p00 = [xs[i], side * y00, zs[k]];
                let p10 = [xs[i + 1], side * y10, zs[k]];
                let p11 = [xs[i + 1], side * y11, zs[k + 1]];
                let p01 = [xs[i], side * y01, zs[k + 1]];
                if side > 0.0 {
                    push_tri(p00, p11, p10);
                    push_tri(p00, p01, p11);
                } else {
                    push_tri(p00, p10, p11);
                    push_tri(p00, p11, p01);
                }
            }
        }
    }
    for (end_i, plus_x) in [(0usize, false), (nx, true)] {
        for k in 0..nz_m1 {
            let (y0, y1) = (h_at(end_i, k), h_at(end_i, k + 1));
            if y0.max(y1) < 1.0e-8 {
                continue;
            }
            let p0p = [xs[end_i], y0, zs[k]];
            let p0m = [xs[end_i], -y0, zs[k]];
            let p1m = [xs[end_i], -y1, zs[k + 1]];
            let p1p = [xs[end_i], y1, zs[k + 1]];
            if plus_x {
                push_tri(p0p, p1m, p0m);
                push_tri(p0p, p1p, p1m);
            } else {
                push_tri(p0p, p0m, p1m);
                push_tri(p0p, p1m, p1p);
            }
        }
    }
    for (k_end, plus_z) in [(0usize, false), (nz_m1, true)] {
        for i in 0..nx {
            let (y0, y1) = (h_at(i, k_end), h_at(i + 1, k_end));
            if y0.max(y1) < 1.0e-8 {
                continue;
            }
            let p0p = [xs[i], y0, zs[k_end]];
            let p1p = [xs[i + 1], y1, zs[k_end]];
            let p1m = [xs[i + 1], -y1, zs[k_end]];
            let p0m = [xs[i], -y0, zs[k_end]];
            if plus_z {
                push_tri(p0p, p1m, p1p);
                push_tri(p0p, p0m, p1m);
            } else {
                push_tri(p0p, p1p, p1m);
                push_tri(p0p, p1m, p0m);
            }
        }
    }
    Ok(MeshArtifact::from_tris_f64(name, &tris))
}

fn point_tri_dist2(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let d1 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2];
    let d2 = ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2];
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap[0] * ap[0] + ap[1] * ap[1] + ap[2] * ap[2];
    }
    let bp = [p[0] - b[0], p[1] - b[1], p[2] - b[2]];
    let d3 = ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2];
    let d4 = ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2];
    if d3 >= 0.0 && d4 <= d3 {
        return bp[0] * bp[0] + bp[1] * bp[1] + bp[2] * bp[2];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = [a[0] + v * ab[0] - p[0], a[1] + v * ab[1] - p[1], a[2] + v * ab[2] - p[2]];
        return q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    }
    let cp = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let d5 = ab[0] * cp[0] + ab[1] * cp[1] + ab[2] * cp[2];
    let d6 = ac[0] * cp[0] + ac[1] * cp[1] + ac[2] * cp[2];
    if d6 >= 0.0 && d5 <= d6 {
        return cp[0] * cp[0] + cp[1] * cp[1] + cp[2] * cp[2];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = [a[0] + w * ac[0] - p[0], a[1] + w * ac[1] - p[1], a[2] + w * ac[2] - p[2]];
        return q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = [
            b[0] + w * (c[0] - b[0]) - p[0],
            b[1] + w * (c[1] - b[1]) - p[1],
            b[2] + w * (c[2] - b[2]) - p[2],
        ];
        return q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = [
        a[0] + ab[0] * v + ac[0] * w - p[0],
        a[1] + ab[1] * v + ac[1] * w - p[1],
        a[2] + ab[2] * v + ac[2] * w - p[2],
    ];
    q[0] * q[0] + q[1] * q[1] + q[2] * q[2]
}

/// Pure-Rust port of `hull_sdf_baker.py:OffsetHull` + `bake_two_level_brick`: bakes a symmetric
/// (`sym_axis = 1, sym_value = 0`) format-v2 two-level [`SdfBrickArtifact`] directly from a
/// half-breadth offset table `(xs, zs, hb)` with exact triangle distance and `O(1)` analytical
/// inside classification (zero winding-number artifacts on `y = 0`).
pub fn bake_offset_hull_brick(
    xs: &[f64],
    zs: &[f64],
    hb: &[f64],
    h_fine: f64,
    coarse_factor: usize,
) -> Result<SdfBrickArtifact, String> {
    let nx_t = xs.len();
    let nz_t = zs.len();
    if nx_t < 2 || nz_t < 2 || hb.len() != nx_t * nz_t {
        return Err(format!(
            "invalid offset table dims: xs={} zs={} hb={}",
            nx_t,
            nz_t,
            hb.len()
        ));
    }
    if !h_fine.is_finite() || h_fine <= 0.0 {
        return Err(format!("h_fine must be positive and finite, got {h_fine}"));
    }
    if coarse_factor == 0 {
        return Err("coarse_factor must be >= 1".to_string());
    }
    if xs.iter().any(|v| !v.is_finite())
        || zs.iter().any(|v| !v.is_finite())
        || hb.iter().any(|v| !v.is_finite())
    {
        return Err("offset table contains non-finite coordinates or half-breadths".to_string());
    }
    if xs.windows(2).any(|w| !(w[1] > w[0])) || zs.windows(2).any(|w| !(w[1] > w[0])) {
        return Err("offset table xs and zs must be strictly ascending".to_string());
    }

    let x_lo = xs[0];
    let x_hi = xs[nx_t - 1];
    let z_lo = zs[0];
    let z_hi = zs[nz_t - 1];
    let y_hi = hb.iter().copied().fold(0.0_f64, f64::max);
    if y_hi <= 1.0e-8 {
        return Err("offset table has zero half-breadth everywhere".to_string());
    }
    let h_at = |i: usize, k: usize| hb[i * nz_t + k].max(0.0);

    // Build starboard (`y >= 0`) boundary triangles (side skin + end/keel/deck caps)
    let mut tris: Vec<([f64; 3], [f64; 3], [f64; 3])> = Vec::new();
    let mut add_tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cr = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        if cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2] > 1.0e-26 {
            tris.push((a, b, c));
        }
    };
    for i in 0..(nx_t - 1) {
        for k in 0..(nz_t - 1) {
            let (y00, y10, y11, y01) =
                (h_at(i, k), h_at(i + 1, k), h_at(i + 1, k + 1), h_at(i, k + 1));
            if y00.max(y10).max(y11).max(y01) < 1.0e-10 {
                continue;
            }
            let p00 = [xs[i], y00, zs[k]];
            let p10 = [xs[i + 1], y10, zs[k]];
            let p11 = [xs[i + 1], y11, zs[k + 1]];
            let p01 = [xs[i], y01, zs[k + 1]];
            add_tri(p00, p10, p11);
            add_tri(p00, p11, p01);
        }
    }
    // Bow/stern caps (`y in [0, hb]`)
    for end_i in [0usize, nx_t - 1] {
        for k in 0..(nz_t - 1) {
            let (y0, y1) = (h_at(end_i, k), h_at(end_i, k + 1));
            if y0.max(y1) < 1.0e-10 {
                continue;
            }
            let a = [xs[end_i], 0.0, zs[k]];
            let b = [xs[end_i], y0, zs[k]];
            let c = [xs[end_i], y1, zs[k + 1]];
            let d = [xs[end_i], 0.0, zs[k + 1]];
            add_tri(a, b, c);
            add_tri(a, c, d);
        }
    }
    // Keel/deck caps (`y in [0, hb]`)
    for k_end in [0usize, nz_t - 1] {
        for i in 0..(nx_t - 1) {
            let (y0, y1) = (h_at(i, k_end), h_at(i + 1, k_end));
            if y0.max(y1) < 1.0e-10 {
                continue;
            }
            let a = [xs[i], 0.0, zs[k_end]];
            let b = [xs[i + 1], 0.0, zs[k_end]];
            let c = [xs[i + 1], y1, zs[k_end]];
            let d = [xs[i], y0, zs[k_end]];
            add_tri(a, b, c);
            add_tri(a, c, d);
        }
    }

    // Spatial 2D `(x, z)` bin grid for exact expanding-ring nearest-triangle search
    let (gx_n, gz_n) = (32usize, 16usize);
    let dx_bin = (x_hi - x_lo).max(1.0e-6) / (gx_n as f64);
    let dz_bin = (z_hi - z_lo).max(1.0e-6) / (gz_n as f64);
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); gx_n * gz_n];
    let mut tri_aabb: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(tris.len());
    for (ti, &(a, b, c)) in tris.iter().enumerate() {
        let lo = [
            a[0].min(b[0]).min(c[0]),
            a[1].min(b[1]).min(c[1]),
            a[2].min(b[2]).min(c[2]),
        ];
        let hi = [
            a[0].max(b[0]).max(c[0]),
            a[1].max(b[1]).max(c[1]),
            a[2].max(b[2]).max(c[2]),
        ];
        tri_aabb.push((lo, hi));
        let bx0 = (((lo[0] - x_lo) / dx_bin).floor() as isize).clamp(0, (gx_n - 1) as isize) as usize;
        let bx1 = (((hi[0] - x_lo) / dx_bin).floor() as isize).clamp(0, (gx_n - 1) as isize) as usize;
        let bz0 = (((lo[2] - z_lo) / dz_bin).floor() as isize).clamp(0, (gz_n - 1) as isize) as usize;
        let bz1 = (((hi[2] - z_lo) / dz_bin).floor() as isize).clamp(0, (gz_n - 1) as isize) as usize;
        for bx in bx0..=bx1 {
            for bz in bz0..=bz1 {
                bins[bx * gz_n + bz].push(ti);
            }
        }
    }

    let is_inside = |x: f64, y_abs: f64, z: f64| -> bool {
        if x < x_lo || x > x_hi || z < z_lo || z > z_hi {
            return false;
        }
        let ix = xs.partition_point(|&v| v < x).saturating_sub(1).min(nx_t - 2);
        let iz = zs.partition_point(|&v| v < z).saturating_sub(1).min(nz_t - 2);
        let tx = ((x - xs[ix]) / (xs[ix + 1] - xs[ix]).max(1.0e-15)).clamp(0.0, 1.0);
        let tz = ((z - zs[iz]) / (zs[iz + 1] - zs[iz]).max(1.0e-15)).clamp(0.0, 1.0);
        let h00 = h_at(ix, iz);
        let h10 = h_at(ix + 1, iz);
        let h11 = h_at(ix + 1, iz + 1);
        let h01 = h_at(ix, iz + 1);
        let h_val = if tx >= tz {
            (1.0 - tx) * h00 + (tx - tz) * h10 + tz * h11
        } else {
            (1.0 - tz) * h00 + tx * h11 + (tz - tx) * h01
        };
        h_val >= 1.0e-10 && y_abs < h_val
    };

    let signed_dist = |x: f64, y_raw: f64, z: f64| -> f64 {
        let p = [x, y_raw.abs(), z];
        let bx_c = (((x - x_lo) / dx_bin).floor() as isize).clamp(0, (gx_n - 1) as isize);
        let bz_c = (((z - z_lo) / dz_bin).floor() as isize).clamp(0, (gz_n - 1) as isize);
        let mut best_d2 = f64::INFINITY;
        let max_r = gx_n.max(gz_n) as isize;
        for r in 0..=max_r {
            // Exact lower bound on squared (x, z) distance to any bin at Chebyshev ring `r`
            if r > 0 {
                let dx_min = if r > 1 { ((r - 1) as f64) * dx_bin } else { 0.0 };
                let dz_min = if r > 1 { ((r - 1) as f64) * dz_bin } else { 0.0 };
                let ring_lb = dx_min.min(dz_min);
                if ring_lb * ring_lb >= best_d2 {
                    break;
                }
            }
            let bx_lo = (bx_c - r).max(0) as usize;
            let bx_hi = (bx_c + r).min((gx_n - 1) as isize) as usize;
            let bz_lo = (bz_c - r).max(0) as usize;
            let bz_hi = (bz_c + r).min((gz_n - 1) as isize) as usize;
            for bx in bx_lo..=bx_hi {
                let cell_x0 = x_lo + (bx as f64) * dx_bin;
                let cell_x1 = cell_x0 + dx_bin;
                let dcx = if p[0] < cell_x0 {
                    cell_x0 - p[0]
                } else if p[0] > cell_x1 {
                    p[0] - cell_x1
                } else {
                    0.0
                };
                if dcx * dcx >= best_d2 {
                    continue;
                }
                for bz in bz_lo..=bz_hi {
                    if r > 0
                        && (bx as isize - bx_c).abs() < r
                        && (bz as isize - bz_c).abs() < r
                    {
                        continue;
                    }
                    let cell_z0 = z_lo + (bz as f64) * dz_bin;
                    let cell_z1 = cell_z0 + dz_bin;
                    let dcz = if p[2] < cell_z0 {
                        cell_z0 - p[2]
                    } else if p[2] > cell_z1 {
                        p[2] - cell_z1
                    } else {
                        0.0
                    };
                    if dcx * dcx + dcz * dcz >= best_d2 {
                        continue;
                    }
                    for &ti in &bins[bx * gz_n + bz] {
                        let (lo, hi) = tri_aabb[ti];
                        let dx = (lo[0] - p[0]).max(0.0).max(p[0] - hi[0]);
                        let dy = (lo[1] - p[1]).max(0.0).max(p[1] - hi[1]);
                        let dz = (lo[2] - p[2]).max(0.0).max(p[2] - hi[2]);
                        if dx * dx + dy * dy + dz * dz >= best_d2 {
                            continue;
                        }
                        let (a, b, c) = tris[ti];
                        let d2 = point_tri_dist2(p, a, b, c);
                        if d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                }
            }
        }
        let d = best_d2.sqrt();
        if is_inside(p[0], p[1], p[2]) { -d } else { d }
    };

    let checked_dim = |extent: f64, h: f64, label: &str| -> Result<usize, String> {
        let raw = (extent / h).ceil();
        if !raw.is_finite() || raw < 0.0 || raw > 2047.0 {
            return Err(format!(
                "baked {label} dimension exceeds 2048 safety cap (extent={extent}, h={h})"
            ));
        }
        Ok(((raw as usize) + 1).max(4))
    };

    let pad_f = 4.25 * h_fine;
    let f_ox = x_lo - pad_f;
    let f_oy = 0.0_f64;
    let f_oz = z_lo - pad_f;
    let nx = checked_dim((x_hi + pad_f) - f_ox, h_fine, "fine x")?;
    let ny = checked_dim((y_hi + pad_f) - f_oy, h_fine, "fine y")?;
    let nz = checked_dim((z_hi + pad_f) - f_oz, h_fine, "fine z")?;
    let total_fine = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| "baked fine grid dims overflow".to_string())?;
    if total_fine > 64_000_000 {
        return Err(format!(
            "baked fine grid {nx}x{ny}x{nz} ({total_fine} nodes) exceeds 64M node safety cap"
        ));
    }

    let bs = 8usize;
    let be = bs + 2;
    let blk_len = be * be * be;
    let bdx = nx.div_ceil(bs);
    let bdy = ny.div_ceil(bs);
    let bdz = nz.div_ceil(bs);
    let band = 3.2 * h_fine;
    let act_band = band + h_fine;

    let mut fine_vals = vec![0.0_f32; total_fine];
    for ix in 0..nx {
        let x = f_ox + (ix as f64) * h_fine;
        for iy in 0..ny {
            let y = f_oy + (iy as f64) * h_fine;
            let row = (ix * ny + iy) * nz;
            for iz in 0..nz {
                let z = f_oz + (iz as f64) * h_fine;
                fine_vals[row + iz] = signed_dist(x, y, z) as f32;
            }
        }
    }

    let mut slots = vec![-1i32; bdx * bdy * bdz];
    let mut pool: Vec<f32> = Vec::new();
    let mut active_blocks = 0usize;
    let mut blk = vec![0.0_f32; blk_len];
    for bx in 0..bdx {
        let ix_end = ((bx + 1) * bs).min(nx);
        for by in 0..bdy {
            let iy_end = ((by + 1) * bs).min(ny);
            for bz in 0..bdz {
                let iz_end = ((bz + 1) * bs).min(nz);
                let mut hit = false;
                'scan: for ix in (bx * bs)..ix_end {
                    for iy in (by * bs)..iy_end {
                        let row = (ix * ny + iy) * nz;
                        for iz in (bz * bs)..iz_end {
                            if (fine_vals[row + iz].abs() as f64) <= act_band {
                                hit = true;
                                break 'scan;
                            }
                        }
                    }
                }
                if !hit {
                    continue;
                }
                for lx in 0..be {
                    let gx = (bx * bs + lx) as isize - 1;
                    let x = f_ox + (gx as f64) * h_fine;
                    for ly in 0..be {
                        let gy = (by * bs + ly) as isize - 1;
                        let y = f_oy + (gy as f64) * h_fine;
                        for lz in 0..be {
                            let gz = (bz * bs + lz) as isize - 1;
                            let val = if gx >= 0
                                && (gx as usize) < nx
                                && gy >= 0
                                && (gy as usize) < ny
                                && gz >= 0
                                && (gz as usize) < nz
                            {
                                fine_vals[((gx as usize) * ny + (gy as usize)) * nz + (gz as usize)]
                            } else {
                                let z = f_oz + (gz as f64) * h_fine;
                                signed_dist(x, y, z) as f32
                            };
                            blk[(lx * be + ly) * be + lz] = val;
                        }
                    }
                }
                slots[(bx * bdy + by) * bdz + bz] = active_blocks as i32;
                pool.extend_from_slice(&blk);
                active_blocks += 1;
            }
        }
    }
    if pool.is_empty() {
        pool.resize(blk_len, 1.0);
    }

    let h_c = h_fine * (coarse_factor as f64);
    let pad_c = 2.0 * h_c;
    let c_ox = f_ox - pad_c;
    let c_oy = 0.0_f64;
    let c_oz = f_oz - pad_c;
    let f_x_end = f_ox + ((nx - 1) as f64) * h_fine;
    let f_y_end = f_oy + ((ny - 1) as f64) * h_fine;
    let f_z_end = f_oz + ((nz - 1) as f64) * h_fine;
    let cnx = checked_dim((f_x_end + pad_c) - c_ox, h_c, "coarse x")?;
    let cny = checked_dim((f_y_end + pad_c) - c_oy, h_c, "coarse y")?;
    let cnz = checked_dim((f_z_end + pad_c) - c_oz, h_c, "coarse z")?;
    let (pcx, pcy, pcz) = (cnx + 2, cny + 2, cnz + 2);
    let total_coarse = pcx
        .checked_mul(pcy)
        .and_then(|v| v.checked_mul(pcz))
        .ok_or_else(|| "baked coarse grid dims overflow".to_string())?;
    if total_coarse > 64_000_000 {
        return Err(format!(
            "baked coarse grid {pcx}x{pcy}x{pcz} ({total_coarse} nodes) exceeds 64M node safety cap"
        ));
    }
    let mut coarse = vec![0.0_f32; total_coarse];
    for ix in 0..pcx {
        let x = c_ox + ((ix as isize) - 1) as f64 * h_c;
        for iy in 0..pcy {
            let y = c_oy + ((iy as isize) - 1) as f64 * h_c;
            for iz in 0..pcz {
                let z = c_oz + ((iz as isize) - 1) as f64 * h_c;
                coarse[(ix * pcy + iy) * pcz + iz] = signed_dist(x, y, z) as f32;
            }
        }
    }

    let out = SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [nx, ny, nz],
            origin: [f_ox, f_oy, f_oz],
            spacing: [h_fine, h_fine, h_fine],
            sym_axis: 1,
            sym_value: 0.0,
            band,
            block_size: bs,
            block_dims: [bdx, bdy, bdz],
            active_blocks,
            coarse: SdfCoarseMeta {
                dims: [cnx, cny, cnz],
                origin: [c_ox, c_oy, c_oz],
                spacing: [h_c, h_c, h_c],
            },
        },
        slots,
        pool,
        coarse,
    };
    out.validate()?;
    Ok(out)
}
