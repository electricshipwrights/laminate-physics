//! Generalized 6-DOF Salvesen–Tuck–Faltinsen (STF) strip-theory RAO polars, Gerritsma–Beukelman /
//! Maruo added resistance in waves, directional JONSWAP irregular-sea statistics, ISO 2631-1 Motion
//! Sickness Incidence (`MSI`), Ochi slamming probability, and `@grad` station-beam optimization
//! (`lam_seakeeping/seakeeping_strip.lay`).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use lam_artifacts::{StationsSpec, TableArtifact};
use lam_opt::{FdCheckReport, LbfgsConfig, LbfgsResult, lbfgs_b_minimize, verify_central_fd};
use lam_rt::Runtime;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::seakeeping_strip_gen as sg;

/// One hull cross-section strip (`x < 0` forward toward bow, `x > 0` aft toward stern, `z <= 0` below WL).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StripSection {
    pub x: f64,
    pub dx: f64,
    pub half_beam: f64,
    pub draft: f64,
    pub area: f64,
    pub zb: f64,
}

impl StripSection {
    pub(crate) fn to_gen(self) -> sg::StripStation {
        sg::StripStation {
            x: self.x,
            dx: self.dx,
            b: self.half_beam,
            draft: self.draft,
            area: self.area,
            zB: self.zb,
        }
    }
}

/// Complete strip-theory hull + mass/viscous/slamming specification.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StripVesselSpec {
    pub name: String,
    #[serde(default = "default_rho")]
    pub rho: f64,
    #[serde(default = "default_grav")]
    pub grav: f64,
    pub length_m: f64,
    pub beam_m: f64,
    pub draft_m: f64,
    /// Vertical centre of gravity above keel `KG` [m] (`z_G = kg_m - draft_m` relative to WL).
    pub kg_m: f64,
    pub kxx_m: f64,
    pub kyy_m: f64,
    pub kzz_m: f64,
    /// `0.0` = round bilge, `0.75` = hard chine (Ikeda vortex-shedding roll damping).
    #[serde(default)]
    pub chine_factor: f64,
    /// Bow slamming reference station `x_bow` [m] (`< 0` forward of midships).
    pub x_bow_m: f64,
    pub z_bow_draft_m: f64,
    pub v_slam_crit_mps: f64,
    pub u_ref_damp_mps: f64,
    pub sections: Vec<StripSection>,
}

fn default_rho() -> f64 {
    1025.0
}
fn default_grav() -> f64 {
    9.81
}

impl StripVesselSpec {
    pub(crate) fn to_gen_params(&self) -> sg::StripVesselParams {
        sg::StripVesselParams {
            rho: self.rho,
            g: self.grav,
            lengthL: self.length_m,
            beamB: self.beam_m,
            draftT: self.draft_m,
            kg: self.kg_m,
            kxx: self.kxx_m,
            kyy: self.kyy_m,
            kzz: self.kzz_m,
            chineFactor: self.chine_factor,
            xBow: self.x_bow_m,
            zBowDraft: self.z_bow_draft_m,
            vSlamCrit: self.v_slam_crit_mps,
            uRefDamp: self.u_ref_damp_mps.max(0.1),
        }
    }

    /// Standard analytic parabolic Wigley hull (`L = 3.0 m, B = 0.60 m, T = 0.1875 m` by default).
    pub fn wigley(length_m: f64, beam_m: f64, draft_m: f64, n_stations: usize) -> Self {
        Self::journee_family(
            "wigley",
            length_m,
            beam_m,
            draft_m,
            0.0,
            0.0,
            0.0,
            n_stations,
        )
    }

    /// TU Delft Journée (1992, Report 0909) Wigley Model IV (`L = 3.0 m, B = 0.60 m, T = 0.1875 m, a2 = 0.2`).
    pub fn journee_iv(n_stations: usize) -> Self {
        Self::journee_family("journee_iv", 3.0, 0.60, 0.1875, 0.2, 0.0, 0.0, n_stations)
    }

    /// Full-scale ITTC S-175 container ship parametric strip benchmark (`Lpp = 175 m, B = 25.4 m, T = 9.5 m`).
    pub fn s175_container(n_stations: usize) -> Self {
        let l = 175.0;
        let b = 25.4;
        let t = 9.5;
        let ns = n_stations.max(12);
        let dx = l / (ns as f64);
        let mut sections = Vec::with_capacity(ns);
        for i in 0..ns {
            let x = -0.5 * l + ((i as f64) + 0.5) * dx;
            let xi = (2.0 * x / l).clamp(-1.0, 1.0);
            // Full midbody with fine container-ship entrance & stern bulb fullness
            let wl_env = (1.0 - xi.powi(4)).max(0.04);
            let hb = 0.5 * b * wl_env;
            let sig_s = (0.86 - 0.34 * xi * xi).clamp(0.48, 0.92);
            let d_loc = if xi < -0.85 { t * 0.85 } else { t };
            let area = 2.0 * hb * d_loc * sig_s;
            let zb = -(0.46 - 0.06 * xi * xi) * d_loc;
            sections.push(StripSection {
                x,
                dx,
                half_beam: hb,
                draft: d_loc,
                area,
                zb,
            });
        }
        Self {
            name: "s175_container".to_string(),
            rho: 1025.0,
            grav: 9.81,
            length_m: l,
            beam_m: b,
            draft_m: t,
            kg_m: 9.52,
            kxx_m: 0.328 * b,
            kyy_m: 0.24 * l,
            kzz_m: 0.24 * l,
            chine_factor: 0.0,
            x_bow_m: -0.40 * l,
            z_bow_draft_m: t,
            v_slam_crit_mps: 0.093 * (9.81 * l).sqrt(),
            u_ref_damp_mps: 0.275 * (9.81 * l).sqrt(),
            sections,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn journee_family(
        name: &str,
        length_m: f64,
        beam_m: f64,
        draft_m: f64,
        a2: f64,
        alpha: f64,
        chine: f64,
        n_stations: usize,
    ) -> Self {
        let ns = n_stations.max(8);
        let dx = length_m / (ns as f64);
        let mut sections = Vec::with_capacity(ns);
        for i in 0..ns {
            let x = -0.5 * length_m + ((i as f64) + 0.5) * dx;
            let xi = 2.0 * x / length_m;
            let wl_fac = ((1.0 - xi * xi) * (1.0 + a2 * xi * xi)).max(1.0e-4);
            let b = 0.5 * beam_m * wl_fac;
            let (area, zb) = if alpha == 0.0 && a2 == 0.0 {
                let sig_s = 2.0 / 3.0 - chine / 6.0;
                (2.0 * b * draft_m * sig_s, -0.375 * draft_m)
            } else {
                let nq = 64usize;
                let mut area_acc = 0.0;
                let mut mom_acc = 0.0;
                for q in 0..=nq {
                    let zq = (q as f64) / (nq as f64);
                    let w = if q == 0 || q == nq { 0.5 } else { 1.0 } / (nq as f64);
                    let eta = (1.0 - zq * zq) * wl_fac
                        + alpha * (zq * zq) * (1.0 - zq.powi(8)) * (1.0 - xi * xi).powi(4);
                    let y = 0.5 * beam_m * eta.max(0.0);
                    area_acc += w * 2.0 * draft_m * y;
                    mom_acc += w * 2.0 * draft_m * draft_m * y * (-zq);
                }
                let z_b = if area_acc > 1.0e-12 {
                    mom_acc / area_acc
                } else {
                    -0.4 * draft_m
                };
                (area_acc, z_b)
            };
            sections.push(StripSection {
                x,
                dx,
                half_beam: b,
                draft: draft_m,
                area,
                zb,
            });
        }
        Self {
            name: name.to_string(),
            rho: 1000.0,
            grav: 9.81,
            length_m,
            beam_m,
            draft_m,
            kg_m: draft_m,
            kxx_m: 0.32 * beam_m,
            kyy_m: 0.25 * length_m,
            kzz_m: 0.25 * length_m,
            chine_factor: chine,
            x_bow_m: -0.40 * length_m,
            z_bow_draft_m: draft_m,
            v_slam_crit_mps: 0.093 * (9.81 * length_m).sqrt(),
            u_ref_damp_mps: (0.20 * (9.81 * length_m).sqrt()).max(0.5),
            sections,
        }
    }

    /// Slices a canonical `.stations.json` polygon hull at waterline `zwl` into `StripVesselSpec`.
    ///
    /// Note: in `StationsSpec` (`lam-hydro` / `hull_cad`), `x` increases from bow (`x_min`) or aft;
    /// centering `x` around `lcg_override.unwrap_or(x_mid)` places stations in `[-L/2, +L/2]`.
    pub fn from_stations_spec(
        spec: &StationsSpec,
        zwl: f64,
        rho: f64,
        kg_above_keel: Option<f64>,
        chine_factor: f64,
        flip_x_bow_neg: bool,
    ) -> Result<Self, String> {
        let mut clean = spec.clone();
        clean.validate_and_normalize_ccw()?;
        let n = clean.stations.len();
        if n < 2 {
            return Err("StationsSpec must contain at least 2 stations".to_string());
        }
        let x_first = clean.stations.first().unwrap().x;
        let x_last = clean.stations.last().unwrap().x;
        let lpp = (x_last - x_first).abs().max(1.0e-3);
        let x_mid = 0.5 * (x_first + x_last);

        let mut dxs = vec![0.0; n];
        dxs[0] = 0.5 * (clean.stations[1].x - clean.stations[0].x).abs();
        dxs[n - 1] = 0.5 * (clean.stations[n - 1].x - clean.stations[n - 2].x).abs();
        for i in 1..(n - 1) {
            dxs[i] = 0.5 * (clean.stations[i + 1].x - clean.stations[i - 1].x).abs();
        }

        let mut max_beam: f64 = 1.0e-3;
        let mut max_draft: f64 = 1.0e-3;
        let mut sections = Vec::with_capacity(n);

        for (i, st) in clean.stations.iter().enumerate() {
            let (hb, draft, area, zb) = clip_polygon_below_wl(&st.vertices, zwl);
            max_beam = max_beam.max(2.0 * hb);
            max_draft = max_draft.max(draft);
            let dx = dxs[i].max(1.0e-5);
            let x_rel = if flip_x_bow_neg {
                -(st.x - x_mid)
            } else {
                st.x - x_mid
            };
            sections.push(StripSection {
                x: x_rel,
                dx,
                half_beam: hb.max(1.0e-4),
                draft: draft.max(1.0e-4),
                area: area.max(2.0e-8),
                zb,
            });
        }
        sections.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap());

        let kg_m = kg_above_keel.unwrap_or(0.85 * max_draft);
        let bow_sec = sections
            .iter()
            .min_by(|a, b| {
                (a.x + 0.40 * lpp)
                    .abs()
                    .partial_cmp(&(b.x + 0.40 * lpp).abs())
                    .unwrap()
            })
            .copied()
            .unwrap_or(sections[0]);

        Ok(Self {
            name: clean.name,
            rho,
            grav: 9.81,
            length_m: lpp,
            beam_m: max_beam,
            draft_m: max_draft,
            kg_m,
            kxx_m: 0.34 * max_beam,
            kyy_m: 0.25 * lpp,
            kzz_m: 0.25 * lpp,
            chine_factor,
            x_bow_m: -0.40 * lpp,
            z_bow_draft_m: bow_sec.draft.max(0.25 * max_draft),
            v_slam_crit_mps: 0.093 * (9.81 * lpp).sqrt(),
            u_ref_damp_mps: (0.25 * (9.81 * lpp).sqrt()).max(0.5),
            sections,
        })
    }
}

/// Clips a CCW `(y, z)` station polygon against `z <= zwl`, returning `(half_beam_wl, draft, area, zb_rel_wl)`.
fn clip_polygon_below_wl(verts: &[[f64; 2]], zwl: f64) -> (f64, f64, f64, f64) {
    if verts.len() < 3 {
        return (1.0e-4, 1.0e-4, 2.0e-8, -0.5e-4);
    }
    let mut clipped: Vec<[f64; 2]> = Vec::with_capacity(verts.len() + 2);
    let mut wl_ys: Vec<f64> = Vec::new();
    let m = verts.len();
    for i in 0..m {
        let a = verts[i];
        let b = verts[(i + 1) % m];
        let da = zwl - a[1];
        let db = zwl - b[1];
        let a_in = da >= -1.0e-12;
        if a_in {
            clipped.push(a);
            if da.abs() <= 1.0e-9 {
                wl_ys.push(a[0]);
            }
        }
        if (da > 1.0e-12 && db < -1.0e-12) || (da < -1.0e-12 && db > 1.0e-12) {
            let t = da / (da - db);
            let y_x = a[0] + t * (b[0] - a[0]);
            clipped.push([y_x, zwl]);
            wl_ys.push(y_x);
        }
    }
    if clipped.len() < 3 {
        return (1.0e-4, 1.0e-4, 2.0e-8, -0.5e-4);
    }
    let mut two_a = 0.0;
    let mut six_mz = 0.0;
    let mut min_z = zwl;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..clipped.len() {
        let p = clipped[i];
        let q = clipped[(i + 1) % clipped.len()];
        let cross = p[0] * q[1] - q[0] * p[1];
        two_a += cross;
        six_mz += (p[1] + q[1]) * cross;
        min_z = min_z.min(p[1]);
        min_y = min_y.min(p[0]);
        max_y = max_y.max(p[0]);
    }
    let area = (0.5 * two_a).abs();
    let draft = (zwl - min_z).max(1.0e-4);
    let zb = if two_a.abs() > 1.0e-14 {
        ((six_mz / (3.0 * two_a)) - zwl).clamp(-draft, 0.0)
    } else {
        -0.4 * draft
    };
    let hb = if wl_ys.len() >= 2 {
        let y_lo = wl_ys.iter().copied().fold(f64::INFINITY, f64::min);
        let y_hi = wl_ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (y_hi - y_lo)
    } else {
        0.5 * (max_y - min_y).max(0.0)
    };
    (hb.max(1.0e-4), draft, area.max(2.0e-8), zb)
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StripHydroSummary {
    pub backend: String,
    pub volume_m3: f64,
    pub mass_kg: f64,
    pub lcb_m: f64,
    pub vcb_m: f64,
    pub awp_m2: f64,
    pub lcf_m: f64,
    pub gm_t_m: f64,
    pub c33_n_m: f64,
    pub c44_nm_rad: f64,
    pub c55_nm_rad: f64,
    pub t_roll_nat_s: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StripPolarConfig {
    /// Forward vessel speed `U_0` [m/s].
    pub speed_mps: f64,
    /// Encounter wave headings [deg] (`180` = head seas, `135` = bow-quartering, `90` = beam, `0` = following).
    pub headings_deg: Vec<f64>,
    /// Minimum wavelength-to-ship-length ratio `lambda / L`.
    #[serde(default = "default_lam_min")]
    pub lambda_over_l_min: f64,
    /// Maximum wavelength-to-ship-length ratio `lambda / L`.
    #[serde(default = "default_lam_max")]
    pub lambda_over_l_max: f64,
    /// Number of wavelength points per heading.
    #[serde(default = "default_n_freqs")]
    pub n_freqs: usize,
    /// Water depth `h` [m].
    #[serde(default = "default_depth_m")]
    pub depth_m: f64,
    /// Optional soft horizontal mooring natural frequency `omega_moor` [rad/s] (`0.0` = unrestrained).
    #[serde(default)]
    pub omega_moor: f64,
}

fn default_lam_min() -> f64 {
    0.50
}
fn default_lam_max() -> f64 {
    2.50
}
fn default_n_freqs() -> usize {
    25
}
fn default_depth_m() -> f64 {
    100.0
}

impl Default for StripPolarConfig {
    fn default() -> Self {
        Self {
            speed_mps: 1.085,
            headings_deg: vec![90.0, 135.0, 180.0],
            lambda_over_l_min: default_lam_min(),
            lambda_over_l_max: default_lam_max(),
            n_freqs: default_n_freqs(),
            depth_m: default_depth_m(),
            omega_moor: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StripPolarSummary {
    pub backend: String,
    pub n_queries: usize,
    pub speed_mps: f64,
    pub froude_number: f64,
    pub peak_heave_rao: f64,
    pub peak_roll_rao: f64,
    pub peak_pitch_rao: f64,
    pub peak_sigma_aw_x: f64,
    pub hydro: StripHydroSummary,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct IrregularSeaConfig {
    /// Significant wave height `H_s` [m].
    pub hs_m: f64,
    /// Peak spectral period `T_p` [s].
    pub tp_s: f64,
    /// JONSWAP peak-enhancement factor `gamma` (`3.3` = North Sea JONSWAP, `1.0` = Bretschneider / Pierson–Moskowitz).
    #[serde(default = "default_gamma")]
    pub gamma: f64,
    /// Mean wave encounter heading [deg] (`180` = head seas, `135` = bow-quartering, `90` = beam).
    #[serde(default = "default_head_sea_deg")]
    pub heading_deg: f64,
    /// Longuet–Higgins `cos^(2s)(theta/2)` directional spreading (`<= 0` = long-crested unidirectional).
    #[serde(default = "default_spread_s")]
    pub spread_s: f64,
    /// Vessel forward speed `U_0` [m/s].
    #[serde(default)]
    pub speed_mps: f64,
    /// Water depth `h` [m].
    #[serde(default = "default_depth_m")]
    pub depth_m: f64,
    /// Soft horizontal mooring natural frequency [rad/s].
    #[serde(default)]
    pub omega_moor: f64,
    /// Number of spectral frequency bins across `[0.35 * wp, 3.0 * wp]`.
    #[serde(default = "default_n_omega")]
    pub n_omega: usize,
    /// Number of directional spreading bins when `spread_s > 0`.
    #[serde(default = "default_n_beta")]
    pub n_beta: usize,
    /// Exposure duration [hours] for ISO 2631-1 / O'Hanlon–McCauley Motion Sickness Incidence (`MSI`).
    #[serde(default = "default_exposure_hr")]
    pub exposure_hours: f64,
}

fn default_gamma() -> f64 {
    3.3
}
fn default_head_sea_deg() -> f64 {
    180.0
}
fn default_spread_s() -> f64 {
    8.0
}
fn default_n_omega() -> usize {
    32
}
fn default_n_beta() -> usize {
    7
}
fn default_exposure_hr() -> f64 {
    2.0
}

impl Default for IrregularSeaConfig {
    fn default() -> Self {
        Self {
            hs_m: 2.5,
            tp_s: 8.0,
            gamma: 3.3,
            heading_deg: 180.0,
            spread_s: default_spread_s(),
            speed_mps: 5.0,
            depth_m: 100.0,
            omega_moor: 0.0,
            n_omega: 32,
            n_beta: 7,
            exposure_hours: 2.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct IrregularSeaResult {
    pub backend: String,
    pub hs_m: f64,
    pub tp_s: f64,
    pub gamma: f64,
    pub heading_deg: f64,
    pub speed_mps: f64,
    pub m0_wave_m2: f64,
    pub rms_surge_m: f64,
    pub rms_sway_m: f64,
    pub rms_heave_m: f64,
    pub rms_roll_deg: f64,
    pub rms_pitch_deg: f64,
    pub rms_yaw_deg: f64,
    pub rms_bow_accel_g: f64,
    pub mean_added_resistance_n: f64,
    pub p_bow_emergence: f64,
    pub p_slam: f64,
    /// O'Hanlon & McCauley (1974) / ISO 2631-1 Motion Sickness Incidence [%] over `exposure_hours`.
    pub msi_pct: f64,
    pub hydro: StripHydroSummary,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct IrregularSeaGrad {
    pub primal: IrregularSeaResult,
    pub d_section_half_beam: Vec<f64>,
    pub d_section_area: Vec<f64>,
    pub d_kg: f64,
    pub d_chine_factor: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StripOptConfig {
    pub sea: IrregularSeaConfig,
    /// Weight on vertical bow acceleration `rms_bow_accel_g` in the composite seakeeping objective.
    #[serde(default = "default_w_accel")]
    pub accel_weight: f64,
    /// Weight on non-dimensional mean added resistance `R_aw / (rho * g * H_s^2 * B^2 / L)`.
    #[serde(default = "default_w_raw")]
    pub added_drag_weight: f64,
    /// Weight on pitch RMS [deg].
    #[serde(default = "default_w_pitch")]
    pub pitch_weight: f64,
    #[serde(default = "default_min_beam_scale")]
    pub min_beam_scale: f64,
    #[serde(default = "default_max_beam_scale")]
    pub max_beam_scale: f64,
    #[serde(default = "default_smooth_w")]
    pub smoothness_weight: f64,
    #[serde(default)]
    pub check_fd: bool,
    #[serde(default)]
    pub lbfgs: LbfgsConfig,
}

fn default_w_accel() -> f64 {
    10.0
}
fn default_w_raw() -> f64 {
    1.0
}
fn default_w_pitch() -> f64 {
    0.25
}
fn default_min_beam_scale() -> f64 {
    0.75
}
fn default_max_beam_scale() -> f64 {
    1.25
}
fn default_smooth_w() -> f64 {
    0.05
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StripOptReport {
    pub backend: String,
    pub conserved_volume_m3: f64,
    pub final_volume_m3: f64,
    pub initial_bow_accel_g: f64,
    pub final_bow_accel_g: f64,
    pub initial_added_resistance_n: f64,
    pub final_added_resistance_n: f64,
    pub initial_msi_pct: f64,
    pub final_msi_pct: f64,
    pub initial_objective: f64,
    pub final_objective: f64,
    pub beam_scales: Vec<f64>,
    pub lbfgs: LbfgsResult,
    pub fd_check: Option<FdCheckReport>,
}

/// Solver bundle for `lam_seakeeping/seakeeping_strip.lay`.
pub struct StripSeakeepingSolver {
    kernels: sg::StripKernels,
}

impl StripSeakeepingSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = sg::StripKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    pub fn raw_kernels(&self) -> &sg::StripKernels {
        &self.kernels
    }

    fn hydro_summary(&self, h: sg::StripHydro, grav: f64) -> StripHydroSummary {
        let gm_t = if h.vol > 1.0e-12 {
            h.c44 / (h.mass.max(1.0e-12) * grav.max(1.0e-9))
        } else {
            0.0
        };
        let i44_eff = 1.20 * h.i44.max(1.0e-12);
        let t_roll = if h.c44 > 1.0e-9 {
            2.0 * PI * (i44_eff / h.c44).sqrt()
        } else {
            0.0
        };
        StripHydroSummary {
            backend: self.runtime().backend().to_string(),
            volume_m3: h.vol,
            mass_kg: h.mass,
            lcb_m: h.xB,
            vcb_m: h.zB,
            awp_m2: h.aWp,
            lcf_m: h.xF,
            gm_t_m: gm_t,
            c33_n_m: h.c33,
            c44_nm_rad: h.c44,
            c55_nm_rad: h.c55,
            t_roll_nat_s: t_roll,
        }
    }

    /// Evaluates strip-table hydrostatics & rigid-body inertia (`strip_hydrostatics_f64`).
    pub fn eval_hydrostatics(&self, vessel: &StripVesselSpec) -> Result<StripHydroSummary, String> {
        let sta_gen: Vec<sg::StripStation> = vessel.sections.iter().map(|s| s.to_gen()).collect();
        let sta_buf = self
            .runtime()
            .buffer_from_slice(&sta_gen)
            .map_err(|e| e.to_string())?;
        let h = self
            .kernels
            .strip_hydrostatics_f64(&sta_buf, vessel.to_gen_params())
            .map_err(|e| e.to_string())?;
        Ok(self.hydro_summary(h, vessel.grav))
    }

    /// Evaluates a vectorized `(heading x wavelength)` 6-DOF RAO polar & Gerritsma–Beukelman added resistance.
    pub fn eval_rao_polar(
        &self,
        vessel: &StripVesselSpec,
        cfg: &StripPolarConfig,
    ) -> Result<(StripPolarSummary, TableArtifact), String> {
        if cfg.headings_deg.is_empty() {
            return Err("headings_deg must contain at least one heading".to_string());
        }
        let nf_per_head = cfg.n_freqs.max(2);
        let h_depth = cfg.depth_m.max(0.1);
        let sta_gen: Vec<sg::StripStation> = vessel.sections.iter().map(|s| s.to_gen()).collect();
        let sta_buf = self
            .runtime()
            .buffer_from_slice(&sta_gen)
            .map_err(|e| e.to_string())?;
        let v_params = vessel.to_gen_params();
        let hydro = self
            .kernels
            .strip_hydrostatics_f64(&sta_buf, v_params)
            .map_err(|e| e.to_string())?;

        let mut queries = Vec::with_capacity(cfg.headings_deg.len() * nf_per_head);
        let mut meta = Vec::with_capacity(cfg.headings_deg.len() * nf_per_head);
        for &beta_deg in &cfg.headings_deg {
            for j in 0..nf_per_head {
                let frac = (j as f64) / ((nf_per_head - 1) as f64);
                let lam_over_l =
                    cfg.lambda_over_l_min + frac * (cfg.lambda_over_l_max - cfg.lambda_over_l_min);
                let lam = (lam_over_l * vessel.length_m).max(1.0e-3);
                let k = 2.0 * PI / lam;
                let omega0 = (vessel.grav * k * (k * h_depth).tanh()).sqrt();
                queries.push(sg::StripWaveQuery {
                    omega0,
                    k,
                    betaRad: beta_deg.to_radians(),
                    u0: cfg.speed_mps,
                    depthH: h_depth,
                    omegaMoor: cfg.omega_moor,
                });
                meta.push((beta_deg, lam_over_l, omega0));
            }
        }

        let q_buf = self
            .runtime()
            .buffer_from_slice(&queries)
            .map_err(|e| e.to_string())?;
        let hits_buf = self
            .kernels
            .strip_rao_6dof_f64(&sta_buf, hydro, v_params, &q_buf)
            .map_err(|e| e.to_string())?;
        let hits = hits_buf.as_slice();

        let mut peak_heave: f64 = 0.0;
        let mut peak_roll: f64 = 0.0;
        let mut peak_pitch: f64 = 0.0;
        let mut peak_saw_x: f64 = 0.0;
        let mut rows = Vec::with_capacity(hits.len());

        for (&(beta_deg, lam_over_l, omega0), h) in meta.iter().zip(hits.iter()) {
            peak_heave = peak_heave.max(h.heaveRao);
            peak_roll = peak_roll.max(h.rollRao);
            peak_pitch = peak_pitch.max(h.pitchRao);
            peak_saw_x = peak_saw_x.max(h.sigmaAwX);
            rows.push(vec![
                beta_deg,
                lam_over_l,
                omega0,
                h.omegaE,
                h.surgeRao,
                h.swayRao,
                h.heaveRao,
                h.rollRao,
                h.pitchRao,
                h.yawRao,
                h.sigmaAwX,
                h.zBowRao,
            ]);
        }

        let fn_num = cfg.speed_mps / (vessel.grav * vessel.length_m.max(1.0e-4)).sqrt();
        let mut summary_map = BTreeMap::new();
        summary_map.insert("froude_number".to_string(), fn_num);
        summary_map.insert("peak_heave_rao".to_string(), peak_heave);
        summary_map.insert("peak_roll_rao".to_string(), peak_roll);
        summary_map.insert("peak_pitch_rao".to_string(), peak_pitch);
        summary_map.insert("peak_sigma_aw_x".to_string(), peak_saw_x);

        let summary = StripPolarSummary {
            backend: self.runtime().backend().to_string(),
            n_queries: hits.len(),
            speed_mps: cfg.speed_mps,
            froude_number: fn_num,
            peak_heave_rao: peak_heave,
            peak_roll_rao: peak_roll,
            peak_pitch_rao: peak_pitch,
            peak_sigma_aw_x: peak_saw_x,
            hydro: self.hydro_summary(hydro, vessel.grav),
        };
        let table = TableArtifact {
            title: format!("{} 6-DOF STF Strip RAO Polar", vessel.name),
            columns: vec![
                "heading_deg".to_string(),
                "lambda_over_l".to_string(),
                "omega0_rad_s".to_string(),
                "omega_e_rad_s".to_string(),
                "surge_rao".to_string(),
                "sway_rao".to_string(),
                "heave_rao".to_string(),
                "roll_rao_ka".to_string(),
                "pitch_rao_ka".to_string(),
                "yaw_rao_ka".to_string(),
                "sigma_aw_x".to_string(),
                "z_bow_rao".to_string(),
            ],
            units: vec![
                "deg".to_string(),
                "-".to_string(),
                "rad/s".to_string(),
                "rad/s".to_string(),
                "m/m".to_string(),
                "m/m".to_string(),
                "m/m".to_string(),
                "rad/rad".to_string(),
                "rad/rad".to_string(),
                "rad/rad".to_string(),
                "-".to_string(),
                "m/m".to_string(),
            ],
            rows,
            summary: summary_map,
        };
        Ok((summary, table))
    }

    fn build_jonswap_bins(
        &self,
        vessel: &StripVesselSpec,
        sea: &IrregularSeaConfig,
    ) -> Result<(Vec<sg::StripWaveQuery>, Vec<f64>, f64), String> {
        let rt = self.runtime();
        let n_om = sea.n_omega.max(6);
        let n_bt = if sea.spread_s > 0.0 {
            sea.n_beta.max(3) | 1
        } else {
            1
        };
        let wp = 2.0 * PI / sea.tp_s.max(0.05);
        let om_lo = 0.35 * wp;
        let om_hi = 3.00 * wp;
        let d_om = (om_hi - om_lo) / (n_om as f64);
        let beta_mean = sea.heading_deg.to_radians();
        let (bt_lo, d_bt) = if n_bt > 1 {
            let span = 1.5 * PI; // [-135 deg, +135 deg] around mean heading
            (beta_mean - 0.5 * span, span / (n_bt as f64))
        } else {
            (beta_mean, 1.0)
        };

        let nf = n_om * n_bt;
        let mut om_grid = Vec::with_capacity(nf);
        let mut bt_grid = Vec::with_capacity(nf);
        let mut dom_grid = vec![d_om; nf];
        let mut dbt_grid = vec![d_bt; nf];
        for ib in 0..n_bt {
            let bt = if n_bt > 1 {
                bt_lo + ((ib as f64) + 0.5) * d_bt
            } else {
                beta_mean
            };
            for io in 0..n_om {
                let om = om_lo + ((io as f64) + 0.5) * d_om;
                om_grid.push(om);
                bt_grid.push(bt);
            }
        }
        let _ = (&mut dom_grid, &mut dbt_grid);

        let om_buf = rt.buffer_from_slice(&om_grid).map_err(|e| e.to_string())?;
        let bt_buf = rt.buffer_from_slice(&bt_grid).map_err(|e| e.to_string())?;
        let dom_buf = rt.buffer_from_slice(&dom_grid).map_err(|e| e.to_string())?;
        let dbt_buf = rt.buffer_from_slice(&dbt_grid).map_err(|e| e.to_string())?;

        let bins_buf = self
            .kernels
            .strip_jonswap_grid_f64(
                &om_buf,
                &bt_buf,
                &dom_buf,
                &dbt_buf,
                sg::StripSpecParams {
                    hs: sea.hs_m.max(1.0e-6),
                    tp: sea.tp_s.max(0.05),
                    gamma: sea.gamma.max(1.0),
                    betaMeanRad: beta_mean,
                    spreadS: sea.spread_s,
                    u0: sea.speed_mps,
                    depthH: sea.depth_m.max(0.1),
                    g: vessel.grav,
                },
            )
            .map_err(|e| e.to_string())?;

        let mut queries = Vec::with_capacity(nf);
        let mut weights = Vec::with_capacity(nf);
        let mut m0_sum = 0.0;
        for b in bins_buf.as_slice() {
            queries.push(sg::StripWaveQuery {
                omega0: b.omega0,
                k: b.k,
                betaRad: b.betaRad,
                u0: sea.speed_mps,
                depthH: sea.depth_m.max(0.1),
                omegaMoor: sea.omega_moor,
            });
            weights.push(b.weightE);
            m0_sum += b.weightE;
        }
        Ok((queries, weights, m0_sum))
    }

    /// Evaluates directional JONSWAP irregular-sea 6-DOF RMS motions, vertical bow acceleration,
    /// mean added resistance, Ochi slamming probability, and ISO 2631-1 Motion Sickness Incidence (`MSI`).
    pub fn eval_irregular_sea(
        &self,
        vessel: &StripVesselSpec,
        sea: &IrregularSeaConfig,
    ) -> Result<IrregularSeaResult, String> {
        let rt = self.runtime();
        let (queries, weights, m0_wave) = self.build_jonswap_bins(vessel, sea)?;
        let sta_gen: Vec<sg::StripStation> = vessel.sections.iter().map(|s| s.to_gen()).collect();
        let sta_buf = rt.buffer_from_slice(&sta_gen).map_err(|e| e.to_string())?;
        let q_buf = rt.buffer_from_slice(&queries).map_err(|e| e.to_string())?;
        let w_buf = rt.buffer_from_slice(&weights).map_err(|e| e.to_string())?;
        let v_params = vessel.to_gen_params();

        let hydro = self
            .kernels
            .strip_hydrostatics_f64(&sta_buf, v_params)
            .map_err(|e| e.to_string())?;
        let raos = self
            .kernels
            .strip_rao_6dof_f64(&sta_buf, hydro, v_params, &q_buf)
            .map_err(|e| e.to_string())?;
        let resp = self
            .kernels
            .strip_spectral_response_f64(&raos, &q_buf, &w_buf, v_params)
            .map_err(|e| e.to_string())?;

        let msi_pct = ohanlon_mccauley_msi_pct(resp.rmsBowAccelG, sea. exposure_hours);
        Ok(IrregularSeaResult {
            backend: rt.backend().to_string(),
            hs_m: sea.hs_m,
            tp_s: sea.tp_s,
            gamma: sea.gamma,
            heading_deg: sea.heading_deg,
            speed_mps: sea.speed_mps,
            m0_wave_m2: m0_wave,
            rms_surge_m: resp.rmsSurge,
            rms_sway_m: resp.rmsSway,
            rms_heave_m: resp.rmsHeave,
            rms_roll_deg: resp.rmsRollDeg,
            rms_pitch_deg: resp.rmsPitchDeg,
            rms_yaw_deg: resp.rmsYawDeg,
            rms_bow_accel_g: resp.rmsBowAccelG,
            mean_added_resistance_n: resp.rawMeanN,
            p_bow_emergence: resp.pBowEmerge,
            p_slam: resp.pSlam,
            msi_pct,
            hydro: self.hydro_summary(hydro, vessel.grav),
        })
    }

    /// Composes all 3 `@grad` strip kernels (`strip_hydrostatics_f64` -> `strip_rao_6dof_f64` ->
    /// `strip_spectral_response_f64`) end-to-end and backpropagates `seed` wrt section geometry & vessel params.
    pub fn eval_irregular_sea_vjp(
        &self,
        vessel: &StripVesselSpec,
        sea: &IrregularSeaConfig,
        seed: sg::StripSpectralResp,
    ) -> Result<IrregularSeaGrad, String> {
        let rt = self.runtime();
        let (queries, weights, m0_wave) = self.build_jonswap_bins(vessel, sea)?;
        let sta_gen: Vec<sg::StripStation> = vessel.sections.iter().map(|s| s.to_gen()).collect();
        let sta_buf = rt.buffer_from_slice(&sta_gen).map_err(|e| e.to_string())?;
        let q_buf = rt.buffer_from_slice(&queries).map_err(|e| e.to_string())?;
        let w_buf = rt.buffer_from_slice(&weights).map_err(|e| e.to_string())?;
        let v_params = vessel.to_gen_params();

        let (hydro, t_hyd) = self
            .kernels
            .strip_hydrostatics_f64_fwd(&sta_buf, v_params)
            .map_err(|e| e.to_string())?;
        let (raos, t_rao) = self
            .kernels
            .strip_rao_6dof_f64_fwd(&sta_buf, hydro, v_params, &q_buf)
            .map_err(|e| e.to_string())?;
        let (resp, t_sp) = self
            .kernels
            .strip_spectral_response_f64_fwd(&raos, &q_buf, &w_buf, v_params)
            .map_err(|e| e.to_string())?;

        let g_sp = self
            .kernels
            .strip_spectral_response_f64_bwd(&t_sp, seed)
            .map_err(|e| e.to_string())?;
        let g_rao = self
            .kernels
            .strip_rao_6dof_f64_bwd(&t_rao, &g_sp.d_raos)
            .map_err(|e| e.to_string())?;
        let g_hyd = self
            .kernels
            .strip_hydrostatics_f64_bwd(&t_hyd, g_rao.d_hydro)
            .map_err(|e| e.to_string())?;

        let d_sta_r = g_rao.d_stations.as_slice();
        let d_sta_h = g_hyd.d_stations.as_slice();
        let d_b: Vec<f64> = d_sta_r
            .iter()
            .zip(d_sta_h.iter())
            .map(|(a, b)| a.b + b.b)
            .collect();
        let d_area: Vec<f64> = d_sta_r
            .iter()
            .zip(d_sta_h.iter())
            .map(|(a, b)| a.area + b.area)
            .collect();

        let d_kg = g_sp.d_vessel.kg + g_rao.d_vessel.kg + g_hyd.d_vessel.kg;
        let d_chine =
            g_sp.d_vessel.chineFactor + g_rao.d_vessel.chineFactor + g_hyd.d_vessel.chineFactor;

        let primal = IrregularSeaResult {
            backend: rt.backend().to_string(),
            hs_m: sea.hs_m,
            tp_s: sea.tp_s,
            gamma: sea.gamma,
            heading_deg: sea.heading_deg,
            speed_mps: sea.speed_mps,
            m0_wave_m2: m0_wave,
            rms_surge_m: resp.rmsSurge,
            rms_sway_m: resp.rmsSway,
            rms_heave_m: resp.rmsHeave,
            rms_roll_deg: resp.rmsRollDeg,
            rms_pitch_deg: resp.rmsPitchDeg,
            rms_yaw_deg: resp.rmsYawDeg,
            rms_bow_accel_g: resp.rmsBowAccelG,
            mean_added_resistance_n: resp.rawMeanN,
            p_bow_emergence: resp.pBowEmerge,
            p_slam: resp.pSlam,
            msi_pct: ohanlon_mccauley_msi_pct(resp.rmsBowAccelG, sea.exposure_hours),
            hydro: self.hydro_summary(hydro, vessel.grav),
        };
        Ok(IrregularSeaGrad {
            primal,
            d_section_half_beam: d_b,
            d_section_area: d_area,
            d_kg,
            d_chine_factor: d_chine,
        })
    }

    /// Optimizes longitudinal station beam distribution on a `.stations.json` hull via `@grad` L-BFGS-B
    /// to reduce irregular-sea bow vertical acceleration, pitch RMS, and mean added resistance at
    /// **exact conserved displaced volume**.
    pub fn optimize_stations_irregular_sea(
        &self,
        base_spec: &StationsSpec,
        zwl: f64,
        rho: f64,
        cfg: &StripOptConfig,
    ) -> Result<(StationsSpec, StripOptReport), String> {
        let base_vessel = StripVesselSpec::from_stations_spec(base_spec, zwl, rho, None, 0.0, false)?;
        let ns = base_vessel.sections.len();
        let w_vol: Vec<f64> = base_vessel
            .sections
            .iter()
            .map(|s| s.area * s.dx)
            .collect();
        let v0: f64 = w_vol.iter().sum();
        if v0 <= 1.0e-9 {
            return Err("submerged volume at zwl is zero; increase zwl or check stations".to_string());
        }

        if !cfg.min_beam_scale.is_finite()
            || !cfg.max_beam_scale.is_finite()
            || cfg.min_beam_scale <= 0.0
            || cfg.min_beam_scale > 1.0
            || cfg.max_beam_scale < 1.0
        {
            return Err(format!(
                "invalid StripOptConfig beam scale bounds [{}, {}] (require finite 0 < min <= 1.0 <= max)",
                cfg.min_beam_scale, cfg.max_beam_scale
            ));
        }
        let (queries, weights, _m0) = self.build_jonswap_bins(&base_vessel, &cfg.sea)?;
        let rt = self.runtime();
        let q_buf = rt.buffer_from_slice(&queries).map_err(|e| e.to_string())?;
        let w_buf = rt.buffer_from_slice(&weights).map_err(|e| e.to_string())?;

        let raw_scale = (rho
            * base_vessel.grav
            * cfg.sea.hs_m.max(1.0e-3).powi(2)
            * base_vessel.beam_m.powi(2)
            / base_vessel.length_m.max(1.0e-3))
        .max(1.0e-6);

        let build_scaled_vessel = |scales: &[f64]| -> (StripVesselSpec, Vec<f64>, f64) {
            let v_raw: f64 = w_vol
                .iter()
                .zip(scales.iter())
                .map(|(&w, &s)| w * s)
                .sum::<f64>()
                .max(1.0e-15);
            let alpha = v0 / v_raw;
            let mults: Vec<f64> = scales.iter().map(|&s| alpha * s).collect();
            let mut v = base_vessel.clone();
            let mut max_b = 1.0e-4f64;
            for (i, sec) in v.sections.iter_mut().enumerate() {
                sec.half_beam = base_vessel.sections[i].half_beam * mults[i];
                sec.area = base_vessel.sections[i].area * mults[i];
                max_b = max_b.max(2.0 * sec.half_beam);
            }
            v.beam_m = max_b;
            (v, mults, v_raw)
        };

        let eval_obj_and_grad = |scales: &[f64]| -> Result<(f64, Vec<f64>, sg::StripSpectralResp), String> {
            let (v_cur, mults, v_raw) = build_scaled_vessel(scales);
            let alpha = v0 / v_raw;
            let sta_gen: Vec<sg::StripStation> = v_cur.sections.iter().map(|s| s.to_gen()).collect();
            let sta_buf = rt.buffer_from_slice(&sta_gen).map_err(|e| e.to_string())?;
            // Keep beamB fixed at base_vessel.beam_m inside StripVesselParams so roll normalization and
            // smoothness stay C^infinity across station crossings.
            let mut v_params = v_cur.to_gen_params();
            v_params.beamB = base_vessel.beam_m;

            let (hydro, t_hyd) = self
                .kernels
                .strip_hydrostatics_f64_fwd(&sta_buf, v_params)
                .map_err(|e| e.to_string())?;
            let (raos, t_rao) = self
                .kernels
                .strip_rao_6dof_f64_fwd(&sta_buf, hydro, v_params, &q_buf)
                .map_err(|e| e.to_string())?;
            let (resp, t_sp) = self
                .kernels
                .strip_spectral_response_f64_fwd(&raos, &q_buf, &w_buf, v_params)
                .map_err(|e| e.to_string())?;

            let mut loss = cfg.accel_weight * resp.rmsBowAccelG
                + cfg.added_drag_weight * (resp.rawMeanN / raw_scale)
                + cfg.pitch_weight * resp.rmsPitchDeg;
            // Evaluate smoothness and box-bound penalties on **applied** multipliers `mults`,
            // eliminating the scale-invariance loophole (`scales -> c * scales`).
            let mut dm_reg = vec![0.0; ns];
            for i in 1..(ns - 1) {
                let d2 = mults[i - 1] - 2.0 * mults[i] + mults[i + 1];
                loss += 0.5 * cfg.smoothness_weight * d2 * d2;
                let g_sm = cfg.smoothness_weight * d2;
                dm_reg[i - 1] += g_sm;
                dm_reg[i] -= 2.0 * g_sm;
                dm_reg[i + 1] += g_sm;
            }
            let box_pen_k = 1.0e4;
            for i in 0..ns {
                if mults[i] < cfg.min_beam_scale {
                    let viol = mults[i] - cfg.min_beam_scale;
                    loss += 0.5 * box_pen_k * viol * viol;
                    dm_reg[i] += box_pen_k * viol;
                } else if mults[i] > cfg.max_beam_scale {
                    let viol = mults[i] - cfg.max_beam_scale;
                    loss += 0.5 * box_pen_k * viol * viol;
                    dm_reg[i] += box_pen_k * viol;
                }
            }

            let mut seed = sg::StripSpectralResp::default();
            seed.rmsBowAccelG = cfg.accel_weight;
            seed.rawMeanN = cfg.added_drag_weight / raw_scale;
            seed.rmsPitchDeg = cfg.pitch_weight;

            let g_sp = self
                .kernels
                .strip_spectral_response_f64_bwd(&t_sp, seed)
                .map_err(|e| e.to_string())?;
            let g_rao = self
                .kernels
                .strip_rao_6dof_f64_bwd(&t_rao, &g_sp.d_raos)
                .map_err(|e| e.to_string())?;
            let g_hyd = self
                .kernels
                .strip_hydrostatics_f64_bwd(&t_hyd, g_rao.d_hydro)
                .map_err(|e| e.to_string())?;

            let dr = g_rao.d_stations.as_slice();
            let dh = g_hyd.d_stations.as_slice();
            let mut dm = vec![0.0; ns];
            let mut dot = 0.0;
            for i in 0..ns {
                dm[i] = (dr[i].b + dh[i].b) * base_vessel.sections[i].half_beam
                    + (dr[i].area + dh[i].area) * base_vessel.sections[i].area
                    + dm_reg[i];
                dot += dm[i] * mults[i];
            }

            let mut grad = vec![0.0; ns];
            for k in 0..ns {
                grad[k] = alpha * dm[k] - (dot / v_raw) * w_vol[k];
            }
            // Gauge-fixing anchor `0.5 * 1e-2 * (v_raw / v0 - 1)^2` pins the neutral scale degree of freedom.
            let w_gauge = 1.0e-2;
            let vr_err = v_raw / v0 - 1.0;
            loss += 0.5 * w_gauge * vr_err * vr_err;
            let dg_dv = w_gauge * vr_err / v0;
            for k in 0..ns {
                grad[k] += dg_dv * w_vol[k];
            }
            Ok((loss, grad, resp))
        };

        let x0 = vec![1.0; ns];
        let (init_obj, init_grad, init_resp) = eval_obj_and_grad(&x0)?;

        let fd_check = if cfg.check_fd {
            // Optimal central-FD step O(eps_mach^(1/3)) ~ 5e-6 avoids f64 roundoff noise (~1e-9 at 1e-6)
            // dominating near-zero bow/stern station gradients while keeping O(h^2) truncation < 1e-10.
            let fd = verify_central_fd(&x0, &init_grad, 5.0e-6, |s_pert| -> Result<f64, String> {
                Ok(eval_obj_and_grad(s_pert)?.0)
            })?;
            Some(fd)
        } else {
            None
        };

        let bounds = vec![(cfg.min_beam_scale, cfg.max_beam_scale); ns];
        let lbfgs =
            lbfgs_b_minimize(&x0, &bounds, &cfg.lbfgs, |s| -> Result<(f64, Vec<f64>), String> {
                let (f, g, _) = eval_obj_and_grad(s)?;
                Ok((f, g))
            })?;

        // Enforce exact volume conservation AND strict `[min_beam_scale, max_beam_scale]` bounds on applied `final_mults`
        let (_v_opt, mut final_mults, _) = build_scaled_vessel(&lbfgs.x);
        if final_mults
            .iter()
            .any(|&m| m < cfg.min_beam_scale - 1e-12 || m > cfg.max_beam_scale + 1e-12)
        {
            let s_min = lbfgs
                .x
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .max(1e-12);
            let s_max = lbfgs
                .x
                .iter()
                .copied()
                .fold(0.0f64, f64::max)
                .max(1e-12);
            let mut c_lo = (cfg.min_beam_scale / s_max) * 0.5;
            let mut c_hi = (cfg.max_beam_scale / s_min) * 2.0;
            for _ in 0..64 {
                let c_mid = 0.5 * (c_lo + c_hi);
                let cand: Vec<f64> = lbfgs
                    .x
                    .iter()
                    .map(|&s| (c_mid * s).clamp(cfg.min_beam_scale, cfg.max_beam_scale))
                    .collect();
                let v_mid: f64 = w_vol.iter().zip(cand.iter()).map(|(&w, &m)| w * m).sum();
                if v_mid < v0 {
                    c_lo = c_mid;
                } else {
                    c_hi = c_mid;
                }
                final_mults = cand;
                if (v_mid - v0).abs() <= 1e-13 * v0.max(1.0) {
                    break;
                }
            }
        }
        let (final_obj, _fg, final_resp) = eval_obj_and_grad(&final_mults)?;
        let final_vol: f64 = w_vol
            .iter()
            .zip(final_mults.iter())
            .map(|(&w, &m)| w * m)
            .sum();

        let mut opt_spec = base_spec.clone();
        opt_spec.validate_and_normalize_ccw()?;
        // Map sorted StripSection order back to StationsSpec order (identical when flip_x_bow_neg = false)
        for (st, &m) in opt_spec.stations.iter_mut().zip(final_mults.iter()) {
            for v in &mut st.vertices {
                v[0] *= m;
            }
        }

        let report = StripOptReport {
            backend: rt.backend().to_string(),
            conserved_volume_m3: v0,
            final_volume_m3: final_vol,
            initial_bow_accel_g: init_resp.rmsBowAccelG,
            final_bow_accel_g: final_resp.rmsBowAccelG,
            initial_added_resistance_n: init_resp.rawMeanN,
            final_added_resistance_n: final_resp.rawMeanN,
            initial_msi_pct: ohanlon_mccauley_msi_pct(init_resp.rmsBowAccelG, cfg.sea.exposure_hours),
            final_msi_pct: ohanlon_mccauley_msi_pct(final_resp.rmsBowAccelG, cfg.sea.exposure_hours),
            initial_objective: init_obj,
            final_objective: final_obj,
            beam_scales: final_mults,
            lbfgs,
            fd_check,
        };
        Ok((opt_spec, report))
    }
}

/// O'Hanlon & McCauley (1974) / Lloyd (1989) Motion Sickness Incidence [%] from vertical RMS
/// acceleration `a_z` [in g's] over `exposure_hours`.
pub fn ohanlon_mccauley_msi_pct(rms_accel_g: f64, exposure_hours: f64) -> f64 {
    if rms_accel_g <= 1.0e-7 {
        return 0.0;
    }
    // Standard Lloyd / O'Hanlon-McCauley log-normal cumulative incidence scaled by sqrt(t_hr / 2.0)
    let t_fac = (exposure_hours.max(0.05) / 2.0).sqrt();
    let a_eff = rms_accel_g * t_fac;
    let z = (a_eff.log10() - (-0.70)) / 0.40;
    50.0 * (1.0 + erf_approx(z / std::f64::consts::SQRT_2))
}

fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (`|err| < 1.5e-7`)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}
