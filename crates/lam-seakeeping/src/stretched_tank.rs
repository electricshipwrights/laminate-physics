//! Stage-2 Hybrid stretched-grid VOF wave basin (`lam_seakeeping/seakeeping.lay`) and
//! exact HullWave-to-VOF potential-flow field projection (`project_hullwave_to_vof_ic`).
//!
//! Implements the unified Phase 4 multi-fidelity bridge on `lam_seakeeping/seakeeping.lay`:
//! - Rectilinear stretched 3D grids with exact `z = 0` free-surface face alignment and 4-wall sponges
//! - Stage-2 Hybrid stretched SST (`sk2_stretched_mom_sst_hybrid_predict` +
//!   `sk6_stretched_forces_moments_hybrid`)
//! - Exact sigma-grid `grad(phi)` projection from `lam_hullwave` `(eta_hw, phi_hw, z_eq, theta_eq)`
//!   into stretched VOF initial conditions `(alpha0, vel0, z_0_sk, pitch_0_sk)` with smooth
//!   domain/sponge/air blending and cut-cell velocity perturbation clamping.

use std::collections::BTreeMap;

use lam_artifacts::{SdfBrickArtifact, TableArtifact, VolumeFieldArtifact, WaveFieldArtifact};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::seakeeping_gen as sk;
use crate::tank_common::{
    AutoreleasePool, SkSCell, SkSea, SkStretchedStepper, SkWaveForcing, euler_zyx_to_quat,
    make_sk_cell, pack_sk_frame, unpack_sk_volume_field,
};
use crate::wave_tank::{
    SeakeepingStepDiag, SeakeepingTankResult, SeakeepingWaveTankSolver, WaveTankFrameSnapshot,
    WaveTankIrregularSeaSpec, WaveTankWaveSpec,
};

/// ITTC-1957 model-ship correlation line skin-friction coefficient `C_F(Re)`.
/// Returns `f64::NAN` on non-finite input; clamps finite Reynolds numbers to `>= 1e4`.
pub fn ittc57_cf(re: f64) -> f64 {
    if !re.is_finite() {
        return f64::NAN;
    }
    let re_safe = re.max(1.0e4);
    let denom = re_safe.log10() - 2.0;
    0.075 / (denom * denom)
}

/// Returns `(R_f [N], C_F)` from the ITTC-57 correlation line.
/// Returns `(0.0, 0.0)` at `u == 0.0`, and `(NaN, NaN)` when physical parameters are non-finite
/// or non-positive (`length <= 0`, `s_wet < 0`, `rho <= 0`, `nu <= 0`).
pub fn ittc57_friction_drag(u: f64, length: f64, s_wet: f64, rho: f64, nu: f64) -> (f64, f64) {
    if !(u.is_finite()
        && length.is_finite()
        && s_wet.is_finite()
        && rho.is_finite()
        && nu.is_finite())
        || length <= 0.0
        || s_wet < 0.0
        || rho <= 0.0
        || nu <= 0.0
    {
        return (f64::NAN, f64::NAN);
    }
    if u == 0.0 {
        return (0.0, 0.0);
    }
    let cf = ittc57_cf(u.abs() * length / nu);
    let rf = 0.5 * rho * (u * u) * s_wet * cf;
    (rf, cf)
}

/// 1D dual-focus rectilinear stretched axis `(centers, widths, faces)` with uniform fine cells
/// across `[x_bow_lo, x_bow_hi]` and `[x_st_lo, x_st_hi]`, symmetric geometric stretching across
/// the mid-region `[x_bow_hi, x_st_lo]`, and geometric far-field growth upstream/downstream.
#[allow(clippy::too_many_arguments)]
pub fn make_dual_focus_axis(
    x_bow_lo: f64,
    x_bow_hi: f64,
    n_bow: usize,
    x_st_lo: f64,
    x_st_hi: f64,
    n_st: usize,
    n_mid: usize,
    n_up: usize,
    n_dn: usize,
    max_ratio: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    if n_bow == 0 || n_st == 0 || n_mid == 0 {
        return Err("make_dual_focus_axis requires n_bow, n_st, n_mid > 0".to_string());
    }
    if ![x_bow_lo, x_bow_hi, x_st_lo, x_st_hi]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err("make_dual_focus_axis bounds must be finite".to_string());
    }
    if !(x_bow_hi > x_bow_lo && x_st_lo > x_bow_hi && x_st_hi > x_st_lo) {
        return Err("make_dual_focus_axis requires x_bow_lo < x_bow_hi < x_st_lo < x_st_hi".to_string());
    }
    if !max_ratio.is_finite() || max_ratio < 1.0 {
        return Err(format!("max_ratio must be finite and >= 1.0 (got {max_ratio})"));
    }
    let dx_b = (x_bow_hi - x_bow_lo) / (n_bow as f64);
    let dx_s = (x_st_hi - x_st_lo) / (n_st as f64);
    let l_mid = x_st_lo - x_bow_hi;

    let mid_widths = |r: f64| -> Vec<f64> {
        let half = n_mid / 2;
        let mut out = Vec::with_capacity(n_mid);
        for k in 0..half {
            out.push(dx_b * r.powi((k + 1) as i32));
        }
        if n_mid % 2 == 1 {
            out.push(0.5 * (dx_b + dx_s) * r.powi((half + 1) as i32));
        }
        for k in (0..half).rev() {
            out.push(dx_s * r.powi((k + 1) as i32));
        }
        out
    };

    let mut lo_r = (1.0 / max_ratio).min(0.85);
    let mut hi_r = max_ratio;
    for _ in 0..60 {
        let mid = 0.5 * (lo_r + hi_r);
        let sum: f64 = mid_widths(mid).iter().sum();
        if sum < l_mid {
            lo_r = mid;
        } else {
            hi_r = mid;
        }
    }
    let mut w_mid = mid_widths(0.5 * (lo_r + hi_r));
    let mid_sum: f64 = w_mid.iter().sum();
    if !mid_sum.is_finite() || mid_sum <= 0.0 {
        return Err("make_dual_focus_axis mid-region width sum overflowed".to_string());
    }
    let scale = l_mid / mid_sum;
    for w in &mut w_mid {
        *w *= scale;
    }

    let mut w_up = Vec::with_capacity(n_up);
    let mut up_sum = 0.0;
    for k in (0..n_up).rev() {
        let exp = i32::try_from(k + 1)
            .map_err(|_| format!("make_dual_focus_axis n_up={n_up} exceeds i32 exponent range"))?;
        let w = dx_b * max_ratio.powi(exp);
        if !w.is_finite() || w <= 0.0 {
            return Err(format!("make_dual_focus_axis upstream ramp overflowed at n_up={n_up}"));
        }
        up_sum += w;
        w_up.push(w);
    }
    let mut w_dn = Vec::with_capacity(n_dn);
    for k in 0..n_dn {
        let exp = i32::try_from(k + 1)
            .map_err(|_| format!("make_dual_focus_axis n_dn={n_dn} exceeds i32 exponent range"))?;
        let w = dx_s * max_ratio.powi(exp);
        if !w.is_finite() || w <= 0.0 {
            return Err(format!("make_dual_focus_axis downstream ramp overflowed at n_dn={n_dn}"));
        }
        w_dn.push(w);
    }

    let n_total = n_up
        .checked_add(n_bow)
        .and_then(|v| v.checked_add(n_mid))
        .and_then(|v| v.checked_add(n_st))
        .and_then(|v| v.checked_add(n_dn))
        .ok_or_else(|| "make_dual_focus_axis total cell count overflowed".to_string())?;
    let mut widths = Vec::with_capacity(n_total);
    widths.extend_from_slice(&w_up);
    widths.extend(std::iter::repeat_n(dx_b, n_bow));
    widths.extend_from_slice(&w_mid);
    widths.extend(std::iter::repeat_n(dx_s, n_st));
    widths.extend_from_slice(&w_dn);

    if widths.iter().any(|w| !w.is_finite() || *w <= 0.0) {
        return Err("make_dual_focus_axis produced non-finite or non-positive widths".to_string());
    }
    let mut max_adj = 1.0_f64;
    for pair in widths.windows(2) {
        let r = (pair[1] / pair[0]).max(pair[0] / pair[1]);
        if !r.is_finite() {
            return Err("make_dual_focus_axis produced non-finite adjacent width ratio".to_string());
        }
        max_adj = max_adj.max(r);
    }
    if max_adj > max_ratio + 1e-4 {
        return Err(format!(
            "max dual-focus stretch ratio {max_adj:.4} exceeds max_ratio {max_ratio}"
        ));
    }

    let mut faces = Vec::with_capacity(n_total + 1);
    let mut centers = Vec::with_capacity(n_total);
    let mut cur = x_bow_lo - up_sum;
    if !cur.is_finite() {
        return Err("make_dual_focus_axis starting face overflowed".to_string());
    }
    faces.push(cur);
    for &w in &widths {
        centers.push(cur + 0.5 * w);
        cur += w;
        if !cur.is_finite() {
            return Err("make_dual_focus_axis face coordinate overflowed".to_string());
        }
        faces.push(cur);
    }
    Ok((centers, widths, faces))
}

/// 1D rectilinear stretched axis `(centers, widths, faces)` with uniform `h_fine` core
/// over `[fine_lo, fine_hi]` and geometric stretching (`ratio <= max_ratio`) in the margins.
pub fn make_stretched_axis(
    n_total: usize,
    fine_lo: f64,
    fine_hi: f64,
    h_fine: f64,
    n_lo_opt: Option<usize>,
    n_hi_opt: Option<usize>,
    max_ratio: f64,
    snap_face: Option<f64>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    if !h_fine.is_finite() || h_fine <= 0.0 {
        return Err(format!("h_fine must be finite and > 0 (got {h_fine})"));
    }
    if !max_ratio.is_finite() || max_ratio < 1.0 {
        return Err(format!("max_ratio must be finite and >= 1.0 (got {max_ratio})"));
    }
    if n_total < 4 {
        return Err(format!("n_total must be >= 4 (got {n_total})"));
    }

    let (fine_lo_adj, fine_hi_adj, n_fine_raw) = if let Some(sf) = snap_face {
        let k_lo = ((fine_lo - sf) / h_fine).floor() as isize;
        let k_hi = ((fine_hi - sf) / h_fine).ceil() as isize;
        let nf = (k_hi - k_lo).max(1) as usize;
        (sf + (k_lo as f64) * h_fine, sf + (k_hi as f64) * h_fine, nf)
    } else {
        let nf = (((fine_hi - fine_lo) / h_fine).round() as usize).max(1);
        let mid = 0.5 * (fine_lo + fine_hi);
        let half = 0.5 * (nf as f64) * h_fine;
        (mid - half, mid + half, nf)
    };

    // Ensure at least 2 margin cells (1 low, 1 high) if n_total <= n_fine_raw + 1.
    // When `snap_face` is set, trim symmetrically from both ends while keeping `snap_face`
    // an exact cell face inside `[fine_lo_eff, fine_hi_eff]` whenever it was in the requested core.
    let (fine_lo_eff, n_fine) = if n_fine_raw + 2 > n_total {
        let nf = n_total - 2;
        if let Some(sf) = snap_face {
            let k_lo_raw = ((fine_lo - sf) / h_fine).floor() as isize;
            let k_hi_raw = ((fine_hi - sf) / h_fine).ceil() as isize;
            let excess = n_fine_raw - nf;
            let trim_lo = excess / 2;
            let trim_hi = excess - trim_lo;
            let mut k_lo = k_lo_raw + (trim_lo as isize);
            let mut k_hi = k_hi_raw - (trim_hi as isize);
            if k_lo_raw <= 0 && k_hi_raw >= 0 {
                if k_lo > 0 {
                    let shift = k_lo;
                    k_lo -= shift;
                    k_hi -= shift;
                } else if k_hi < 0 {
                    let shift = -k_hi;
                    k_lo += shift;
                    k_hi += shift;
                }
            }
            let _ = k_hi;
            (sf + (k_lo as f64) * h_fine, nf)
        } else {
            let mid = 0.5 * (fine_lo_adj + fine_hi_adj);
            (mid - 0.5 * (nf as f64) * h_fine, nf)
        }
    } else {
        (fine_lo_adj, n_fine_raw)
    };

    let rem = n_total - n_fine;
    let (n_lo, n_hi) = match (n_lo_opt, n_hi_opt) {
        (Some(nl), _) => {
            let nl_c = nl.min(rem);
            (nl_c, rem - nl_c)
        }
        (None, Some(nh)) => {
            let nh_c = nh.min(rem);
            (rem - nh_c, nh_c)
        }
        (None, None) => (rem / 2, rem - rem / 2),
    };

    let mut widths = Vec::with_capacity(n_total);
    let mut lo_sum = 0.0;
    for k in 0..n_lo {
        let w = h_fine * max_ratio.powi((n_lo - k) as i32);
        lo_sum += w;
        widths.push(w);
    }
    widths.extend(std::iter::repeat_n(h_fine, n_fine));
    for k in 0..n_hi {
        widths.push(h_fine * max_ratio.powi((k + 1) as i32));
    }

    let mut faces = Vec::with_capacity(n_total + 1);
    let mut centers = Vec::with_capacity(n_total);
    let mut cur = fine_lo_eff - lo_sum;
    faces.push(cur);
    for &w in &widths {
        centers.push(cur + 0.5 * w);
        cur += w;
        faces.push(cur);
    }
    Ok((centers, widths, faces))
}

/// Rectilinear stretched 3D VOF wave-basin grid with 4-wall sponges & exact `z = 0` face alignment.
#[derive(Clone, Debug)]
pub struct StretchedTankGrid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub cx: Vec<f64>,
    pub wx: Vec<f64>,
    pub fx: Vec<f64>,
    pub cy: Vec<f64>,
    pub wy: Vec<f64>,
    pub fy: Vec<f64>,
    pub cz: Vec<f64>,
    pub wz: Vec<f64>,
    pub fz: Vec<f64>,
    /// Boundary / sponge tag per cell `(ix * ny + iy) * nz + iz`.
    pub bc: Vec<f32>,
    /// Wet water column depth `h = -fz[1]` [m] (`iz = 0` is solid tank bed).
    pub water_depth: f64,
    /// Reference core cell size `cbrt(min_dx * min_dy * min_dz)` [m].
    pub dx_ref: f64,
}

impl StretchedTankGrid {
    /// Builds a stretched VOF basin (monohull; `demihull_offset = 0.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        nx: usize,
        ny: usize,
        nz: usize,
        fine_x_lo: f64,
        fine_x_hi: f64,
        dx_core: f64,
        fine_y_half: f64,
        dy_core: f64,
        fine_z_lo: f64,
        fine_z_hi: f64,
        dz_core: f64,
        nx_sp: usize,
        ny_sp: usize,
    ) -> Result<Self, String> {
        Self::build_with_demihull(
            nx,
            ny,
            nz,
            fine_x_lo,
            fine_x_hi,
            dx_core,
            fine_y_half,
            dy_core,
            fine_z_lo,
            fine_z_hi,
            dz_core,
            nx_sp,
            ny_sp,
            0.0,
        )
    }

    /// Builds a stretched VOF basin, optionally clustering symmetric dual-focus transverse cells
    /// around both catamaran demihull centerplanes `y = +-demihull_offset` with an exact cell face
    /// snapped at `y = 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_demihull(
        nx: usize,
        ny: usize,
        nz: usize,
        fine_x_lo: f64,
        fine_x_hi: f64,
        dx_core: f64,
        fine_y_half: f64,
        dy_core: f64,
        fine_z_lo: f64,
        fine_z_hi: f64,
        dz_core: f64,
        nx_sp: usize,
        ny_sp: usize,
        demihull_offset: f64,
    ) -> Result<Self, String> {
        if nx < 8 || ny < 6 || nz < 8 {
            return Err(format!(
                "stretched tank dims ({nx}, {ny}, {nz}) too small (require nx>=8, ny>=6, nz>=8)"
            ));
        }
        if ![
            fine_x_lo,
            fine_x_hi,
            dx_core,
            fine_y_half,
            dy_core,
            fine_z_lo,
            fine_z_hi,
            dz_core,
            demihull_offset,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err("StretchedTankGrid::build_with_demihull arguments must be finite".to_string());
        }
        if dx_core <= 0.0 || dy_core <= 0.0 || dz_core <= 0.0 {
            return Err(format!(
                "core cell spacings must be > 0 (got dx={dx_core}, dy={dy_core}, dz={dz_core})"
            ));
        }
        if demihull_offset < 0.0 {
            return Err(format!(
                "demihull_offset must be finite and >= 0 (got {demihull_offset})"
            ));
        }
        let n_fine_x = (((fine_x_hi - fine_x_lo) / dx_core).round() as usize)
            .max(1)
            .min(nx.saturating_sub(2));
        let rem_x = nx.saturating_sub(n_fine_x);
        let n_lo_x = if rem_x >= 4 {
            ((rem_x * 2) / 5).max(2).min(rem_x.saturating_sub(2))
        } else {
            rem_x / 2
        };

        let k_lo_z = (fine_z_lo / dz_core).floor() as isize;
        let k_hi_z = (fine_z_hi / dz_core).ceil() as isize;
        let n_fine_z = ((k_hi_z - k_lo_z).max(1) as usize).min(nz.saturating_sub(2));
        let rem_z = nz.saturating_sub(n_fine_z);
        let n_hi_z = if rem_z >= 4 {
            (rem_z / 4).max(2).min(rem_z.saturating_sub(2))
        } else {
            rem_z / 2
        };

        let (cx, wx, fx) = make_stretched_axis(
            nx,
            fine_x_lo,
            fine_x_hi,
            dx_core,
            Some(n_lo_x),
            None,
            1.14,
            None,
        )?;
        let y_demi = demihull_offset;
        let (cy, wy, fy) = if y_demi > 1.0e-6 {
            if !ny.is_multiple_of(2) {
                return Err(format!(
                    "Dual-focus catamaran grid requires even ny for exact y=0 face-snap, got ny={ny}"
                ));
            }
            if ny < 12 {
                return Err(format!(
                    "Dual-focus catamaran grid requires ny >= 12, got ny={ny}"
                ));
            }
            let max_ratio_y = 1.20;
            let mut half_pad = fine_y_half.max(1.5 * dy_core).min(0.72 * y_demi);
            if 2.0 * (y_demi - half_pad) < 1.85 * dy_core {
                half_pad = (0.5 * dy_core).max(y_demi - 0.925 * dy_core);
            }
            if !(half_pad > 0.0 && half_pad < y_demi) {
                return Err(format!(
                    "Dual-focus catamaran grid infeasible for demihull_offset={y_demi}, dy_core={dy_core}"
                ));
            }
            let n_focus_cap = (ny / 2).saturating_sub(3).max(4);
            let mut n_focus = ((2.0 * half_pad) / dy_core)
                .round()
                .clamp(4.0, n_focus_cap as f64) as usize;
            let dx_f = (2.0 * half_pad) / (n_focus as f64);
            let gap = (2.0 * (y_demi - half_pad)).max(1.0e-6);
            let n_mid_cap = ny.saturating_sub(8).max(2);
            let mut n_mid_max_ratio = ((gap / (dx_f / 1.15))
                .floor()
                .clamp(2.0, n_mid_cap as f64)) as usize;
            if !n_mid_max_ratio.is_multiple_of(2) {
                n_mid_max_ratio = n_mid_max_ratio.saturating_sub(1).max(2);
            }
            let mut n_mid = ((gap / (1.05 * dx_f))
                .round()
                .clamp(2.0, n_mid_max_ratio as f64)) as usize;
            if !n_mid.is_multiple_of(2) {
                n_mid = n_mid.saturating_sub(1).max(2);
            }
            let min_out_pref = (ny_sp + 2).max(4);
            while 2 * n_focus + n_mid + 2 * min_out_pref > ny && n_focus > 4 {
                n_focus -= 1;
            }
            while 2 * n_focus + n_mid + 2 * min_out_pref > ny && n_mid > 4 {
                n_mid -= 2;
            }
            while 2 * n_focus + n_mid + 4 > ny && n_focus > 2 {
                n_focus -= 1;
            }
            while 2 * n_focus + n_mid + 4 > ny && n_mid > 2 {
                n_mid -= 2;
            }
            let rem_y = ny
                .checked_sub(2 * n_focus + n_mid)
                .ok_or_else(|| format!("Dual-focus catamaran grid cannot fit in ny={ny}"))?;
            let n_out = rem_y / 2;
            if n_out < 2 || 2 * n_focus + n_mid + 2 * n_out != ny {
                return Err(format!(
                    "Dual-focus cell allocation mismatch: ny={ny}, n_focus={n_focus}, n_mid={n_mid}, n_out={n_out}"
                ));
            }
            make_dual_focus_axis(
                -y_demi - half_pad,
                -y_demi + half_pad,
                n_focus,
                y_demi - half_pad,
                y_demi + half_pad,
                n_focus,
                n_mid,
                n_out,
                n_out,
                max_ratio_y,
            )?
        } else {
            make_stretched_axis(
                ny,
                -fine_y_half,
                fine_y_half,
                dy_core,
                None,
                None,
                1.16,
                Some(0.0),
            )?
        };
        let (cz, wz, fz) = make_stretched_axis(
            nz,
            fine_z_lo,
            fine_z_hi,
            dz_core,
            None,
            Some(n_hi_z),
            1.16,
            Some(0.0),
        )?;

        let water_depth = (-fz[1]).max(0.05);
        let min_wx = wx.iter().copied().fold(f64::INFINITY, f64::min);
        let min_wy = wy.iter().copied().fold(f64::INFINITY, f64::min);
        let min_wz = wz.iter().copied().fold(f64::INFINITY, f64::min);
        let dx_ref = (min_wx * min_wy * min_wz).cbrt();

        let n = nx * ny * nz;
        let mut bc = vec![0.0f32; n];
        let idx = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;

        let sponge_ramp = |dist: usize, n_sp: usize| -> f32 {
            let s = (1.0 - (dist as f64 + 0.5) / (n_sp as f64)).clamp(0.0, 1.0);
            (s * s) as f32
        };
        // Inlet (+bc) and outlet (-bc) sponges along x
        if nx_sp > 0 {
            let x_in_end = (nx_sp + 1).min(nx.saturating_sub(1));
            for ix in 1..x_in_end {
                let val = sponge_ramp(ix - 1, nx_sp);
                for iy in 0..ny {
                    for iz in 0..nz {
                        let k = idx(ix, iy, iz);
                        bc[k] = bc[k].max(val);
                    }
                }
            }
            let x_out_start = nx.saturating_sub(1 + nx_sp).max(1);
            for ix in x_out_start..(nx - 1) {
                let val = -sponge_ramp(nx - 2 - ix, nx_sp);
                for iy in 0..ny {
                    for iz in 0..nz {
                        let k = idx(ix, iy, iz);
                        bc[k] = bc[k].min(val);
                    }
                }
            }
        }
        // Side-wall absorbing sponges (-bc) along y
        if ny_sp > 0 {
            let mut apply_y_band = |iy: usize, val: f32| {
                for ix in 0..nx {
                    for iz in 0..nz {
                        let k = idx(ix, iy, iz);
                        if bc[k] <= 0.0 {
                            bc[k] = bc[k].min(val);
                        }
                    }
                }
            };
            let y_lo_end = (ny_sp + 1).min(ny.saturating_sub(1));
            for iy in 1..y_lo_end {
                apply_y_band(iy, -sponge_ramp(iy - 1, ny_sp));
            }
            let y_hi_start = ny.saturating_sub(1 + ny_sp).max(1);
            for iy in y_hi_start..(ny - 1) {
                apply_y_band(iy, -sponge_ramp(ny - 2 - iy, ny_sp));
            }
        }

        // Domain walls & top open atmosphere
        for ix in 0..nx {
            for iy in 0..ny {
                bc[idx(ix, iy, 0)] = -1.25;
                bc[idx(ix, iy, nz - 1)] = -2.0;
            }
        }
        for ix in 0..nx {
            for iz in 0..nz {
                bc[idx(ix, 0, iz)] = -1.25;
                bc[idx(ix, ny - 1, iz)] = -1.25;
            }
        }
        for iy in 0..ny {
            for iz in 0..nz {
                bc[idx(0, iy, iz)] = -1.25;
                bc[idx(nx - 1, iy, iz)] = -1.25;
            }
        }

        Ok(Self {
            nx,
            ny,
            nz,
            cx,
            wx,
            fx,
            cy,
            wy,
            fy,
            cz,
            wz,
            fz,
            bc,
            water_depth,
            dx_ref,
        })
    }

    /// Auto-sizes a stretched VOF basin around an `SDFBrick` hull while scaling default core
    /// spacings to `dims` so sponges and stretched margins always clear the hull.
    pub fn auto_for_brick(
        brick: &SdfBrickArtifact,
        dims: [usize; 3],
        dx_core_override: Option<f64>,
    ) -> Result<Self, String> {
        Self::auto_for_brick_with_offset(brick, dims, dx_core_override, 0.0)
    }

    /// Auto-sizes a stretched VOF basin around an `SDFBrick` hull, using a symmetric dual-focus
    /// catamaran transverse axis when `demihull_offset > 0.0`.
    pub fn auto_for_brick_with_offset(
        brick: &SdfBrickArtifact,
        dims: [usize; 3],
        dx_core_override: Option<f64>,
        demihull_offset: f64,
    ) -> Result<Self, String> {
        if !demihull_offset.is_finite() || demihull_offset < 0.0 {
            return Err(format!(
                "demihull_offset must be finite and >= 0 (got {demihull_offset})"
            ));
        }
        let [nx, ny, nz] = dims;
        let (l_est, b_est, t_est, f_est) = estimate_brick_dimensions(brick);
        let fine_x_lo = -0.65 * l_est;
        let fine_x_hi = 0.95 * l_est;
        let fine_y_half = if demihull_offset > 1.0e-6 {
            (0.65 * b_est).max(0.05 * l_est)
        } else {
            (0.75 * b_est).max(0.20 * l_est)
        };
        let fine_z_lo = -1.6 * t_est;
        let fine_z_hi = (0.8 * f_est).max(0.06 * l_est);

        // Cap default fine core to ~55% of each axis so stretched margins + 4-wall sponges fit cleanly;
        // on production grids (e.g. nx=160), `l_est / 40.0` still governs verbatim.
        let min_dx_fit = (fine_x_hi - fine_x_lo) / ((0.55 * (nx as f64)).max(4.0));
        let dx_c = dx_core_override.unwrap_or_else(|| (l_est / 40.0).max(min_dx_fit).max(0.02));
        let min_dy_fit = (2.0 * fine_y_half) / ((0.55 * (ny as f64)).max(4.0));
        let dy_c = if demihull_offset > 1.0e-6 {
            (b_est / 6.0).max(0.50 * dx_c).max(0.002)
        } else if dx_core_override.is_some() {
            (0.85 * dx_c).max(min_dy_fit).max(0.002)
        } else {
            (b_est / 8.0).max(0.70 * dx_c).max(min_dy_fit)
        };
        let min_dz_fit = (fine_z_hi - fine_z_lo) / ((0.55 * (nz as f64)).max(4.0));
        let dz_c = if dx_core_override.is_some() {
            (0.55 * dx_c).max(min_dz_fit).max(0.002)
        } else {
            (t_est / 4.5).max(0.45 * dx_c).max(min_dz_fit)
        };

        let nx_sp = (nx / 10).clamp(3, 12);
        let ny_sp = (ny / 8).clamp(2, 8);
        let tank = Self::build_with_demihull(
            nx,
            ny,
            nz,
            fine_x_lo,
            fine_x_hi,
            dx_c,
            fine_y_half,
            dy_c,
            fine_z_lo,
            fine_z_hi,
            dz_c,
            nx_sp,
            ny_sp,
            demihull_offset,
        )?;
        let m = &brick.meta;
        let hull_x_lo = m.origin[0];
        let hull_x_hi = m.origin[0] + ((m.dims[0].saturating_sub(1)) as f64) * m.spacing[0];
        if tank.fx[1] > hull_x_lo || tank.fx[nx - 1] < hull_x_hi {
            return Err(format!(
                "stretched tank x-interior [{:.3}, {:.3}] m clips hull [{:.3}, {:.3}] m at dims={:?}, dx_core={:.4} m (increase `nx` or coarsen `dx_core`)",
                tank.fx[1], tank.fx[nx - 1], hull_x_lo, hull_x_hi, dims, dx_c
            ));
        }
        Ok(tank)
    }
}

/// Estimates `(length, beam, draft, freeboard)` from a format-v2 `SDFBrick`'s fine bounding box.
pub fn estimate_brick_dimensions(brick: &SdfBrickArtifact) -> (f64, f64, f64, f64) {
    let m = &brick.meta;
    let x_lo = m.origin[0];
    let x_hi = m.origin[0] + ((m.dims[0].saturating_sub(1)) as f64) * m.spacing[0];
    let y_lo = m.origin[1];
    let y_hi = m.origin[1] + ((m.dims[1].saturating_sub(1)) as f64) * m.spacing[1];
    let z_lo = m.origin[2];
    let z_hi = m.origin[2] + ((m.dims[2].saturating_sub(1)) as f64) * m.spacing[2];
    let length = (x_hi - x_lo).abs().max(0.5);
    let beam = if m.sym_axis == 1 {
        (2.0 * y_hi.abs().max(y_lo.abs())).max(0.1 * length)
    } else {
        (y_hi - y_lo).abs().max(0.1 * length)
    };
    let draft = (-z_lo).max(0.04 * length);
    let freeboard = z_hi.max(0.04 * length);
    (length, beam, draft, freeboard)
}

/// Converts HullWave steady equilibrium `(z_eq_hw, theta_eq_hw)` into `lam_seakeeping`
/// 2-DOF pose `(heave_sk [m], pitch_sk [rad])`.
pub fn hw_to_sk_pose(z_eq_hw: f64, theta_eq_hw: f64, yaw180: bool) -> (f64, f64) {
    (z_eq_hw, if yaw180 { -theta_eq_hw } else { theta_eq_hw })
}

/// 1D second-order non-uniform numerical derivative matching `numpy.gradient(f, x, edge_order=2)`.
fn grad1d_nonuniform(f: &[f64], x: &[f64]) -> Vec<f64> {
    let n = f.len();
    let mut out = vec![0.0; n];
    if n <= 1 {
        return out;
    }
    if n == 2 {
        let dx = (x[1] - x[0]).abs().max(1.0e-12) * (x[1] - x[0]).signum().max(-1.0);
        let d = (f[1] - f[0]) / dx;
        out[0] = d;
        out[1] = d;
        return out;
    }
    // Interior second-order Lagrange derivative on (x[i-1], x[i], x[i+1])
    for i in 1..(n - 1) {
        let hs = x[i] - x[i - 1];
        let hd = x[i + 1] - x[i];
        let denom = hs + hd;
        if hs.abs() < 1.0e-14 || hd.abs() < 1.0e-14 || denom.abs() < 1.0e-14 {
            out[i] = 0.0;
        } else {
            out[i] = (hs * hs * f[i + 1] + (hd * hd - hs * hs) * f[i] - hd * hd * f[i - 1])
                / (hs * hd * denom);
        }
    }
    // Left boundary (second-order one-sided on x[0], x[1], x[2])
    {
        let h1 = x[1] - x[0];
        let h2 = x[2] - x[1];
        let hs = h1 + h2;
        if h1.abs() > 1.0e-14 && h2.abs() > 1.0e-14 && hs.abs() > 1.0e-14 {
            let a = -(2.0 * h1 + h2) / (h1 * hs);
            let b = hs / (h1 * h2);
            let c = -h1 / (h2 * hs);
            out[0] = a * f[0] + b * f[1] + c * f[2];
        } else if h1.abs() > 1.0e-14 {
            out[0] = (f[1] - f[0]) / h1;
        } else {
            out[0] = 0.0;
        }
    }
    // Right boundary (second-order one-sided on x[n-3], x[n-2], x[n-1])
    {
        let h1 = x[n - 2] - x[n - 3];
        let h2 = x[n - 1] - x[n - 2];
        let hs = h1 + h2;
        if h1.abs() > 1.0e-14 && h2.abs() > 1.0e-14 && hs.abs() > 1.0e-14 {
            let a = h2 / (h1 * hs);
            let b = -hs / (h1 * h2);
            let c = (2.0 * h2 + h1) / (h2 * hs);
            out[n - 1] = a * f[n - 3] + b * f[n - 2] + c * f[n - 1];
        } else if h2.abs() > 1.0e-14 {
            out[n - 1] = (f[n - 1] - f[n - 2]) / h2;
        } else {
            out[n - 1] = 0.0;
        }
    }
    out
}

/// Computes physical Cartesian velocity perturbation `(ux, uy, uz) = grad(phi)` on a sigma grid
/// supporting both HullWave's `sig in [-1, 0]` (`z = eta + sig * H`) and `[0, 1]` conventions.
pub fn compute_sigma_grad_phi(
    xw: &[f64],
    yw: &[f64],
    sigw: &[f64],
    h_hw: f64,
    eta_hw: &[f64],
    phi_hw: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let nx = xw.len();
    let ny = yw.len();
    let nz = sigw.len();
    let nf = nx * ny;
    let n = nf * nz;
    if nx == 0 || ny == 0 || nz == 0 {
        return Err("compute_sigma_grad_phi requires non-empty xw, yw, sigw".to_string());
    }
    if eta_hw.len() != nf || phi_hw.len() != n {
        return Err(format!(
            "compute_sigma_grad_phi shape mismatch: eta={} (expected {nf}), phi={} (expected {n})",
            eta_hw.len(),
            phi_hw.len()
        ));
    }

    let sig_span = (sigw[nz - 1] - sigw[0]).max(1.0e-12);
    let s01: Vec<f64> = sigw.iter().map(|&s| (s - sigw[0]) / sig_span).collect();

    // Strided 1D gradient helper along an arbitrary `(base, stride)` line
    let grad_strided = |src: &[f64], dst: &mut [f64], coords: &[f64], base: usize, stride: usize| {
        let line: Vec<f64> = (0..coords.len()).map(|k| src[base + k * stride]).collect();
        let d = grad1d_nonuniform(&line, coords);
        for (k, &v) in d.iter().enumerate() {
            dst[base + k * stride] = v;
        }
    };

    // deta/dx and deta/dy on (nx, ny)
    let mut deta_dx = vec![0.0; nf];
    for iy in 0..ny {
        grad_strided(eta_hw, &mut deta_dx, xw, iy, ny);
    }
    let mut deta_dy = vec![0.0; nf];
    for ix in 0..nx {
        let d = grad1d_nonuniform(&eta_hw[ix * ny..(ix + 1) * ny], yw);
        deta_dy[ix * ny..(ix + 1) * ny].copy_from_slice(&d);
    }

    // dphi/dx|_s, dphi/dy|_s, dphi/ds01 on (nx, ny, nz)
    let mut dphi_dx_s = vec![0.0; n];
    let mut dphi_dy_s = vec![0.0; n];
    let mut dphi_ds01 = vec![0.0; n];

    for ix in 0..nx {
        for iy in 0..ny {
            let base = (ix * ny + iy) * nz;
            let d = grad1d_nonuniform(&phi_hw[base..base + nz], &s01);
            dphi_ds01[base..base + nz].copy_from_slice(&d);
        }
    }
    for iy in 0..ny {
        for iz in 0..nz {
            grad_strided(phi_hw, &mut dphi_dx_s, xw, iy * nz + iz, ny * nz);
        }
    }
    for ix in 0..nx {
        for iz in 0..nz {
            grad_strided(phi_hw, &mut dphi_dy_s, yw, ix * ny * nz + iz, nz);
        }
    }

    let mut ux = vec![0.0; n];
    let mut uy = vec![0.0; n];
    let mut uz = vec![0.0; n];
    for ix in 0..nx {
        for iy in 0..ny {
            let f_idx = ix * ny + iy;
            let h_col = (h_hw + eta_hw[f_idx]).max(1.0e-6);
            let inv_h = 1.0 / h_col;
            let dex = deta_dx[f_idx];
            let dey = deta_dy[f_idx];
            for iz in 0..nz {
                let k = f_idx * nz + iz;
                let ds = dphi_ds01[k];
                let s_over_h = s01[iz] * inv_h;
                uz[k] = ds * inv_h;
                ux[k] = dphi_dx_s[k] - s_over_h * dex * ds;
                uy[k] = dphi_dy_s[k] - s_over_h * dey * ds;
            }
        }
    }
    Ok((ux, uy, uz))
}

#[inline]
fn interp1d_weight(axis: &[f64], q: f64) -> (usize, usize, f64) {
    let n = axis.len();
    if n <= 1 {
        return (0, 0, 0.0);
    }
    let qc = q.clamp(axis[0], axis[n - 1]);
    let pos = axis.partition_point(|&v| v <= qc);
    let i1 = pos.clamp(1, n - 1);
    let i0 = i1 - 1;
    let denom = (axis[i1] - axis[i0]).max(1.0e-12);
    let t = ((qc - axis[i0]) / denom).clamp(0.0, 1.0);
    (i0, i1, t)
}

#[inline]
fn smoothstep01(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Projected HullWave -> VOF initial condition `(alpha0, vel0, z_0_sk, pitch_0_sk)` + diagnostics.
#[derive(Clone, Debug)]
pub struct VofWarmStart {
    pub alpha0: Vec<f32>,
    /// Initial velocity `[u, v, w]` per cell `(ix * ny + iy) * nz + iz`.
    pub vel0: Vec<[f32; 3]>,
    pub eta_sk: Vec<f64>,
    pub z_0_sk: f64,
    pub pitch_0_sk: f64,
    pub eta_min_mm: f64,
    pub eta_max_mm: f64,
    pub u_pert_max_mps: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WarmStartStats {
    pub eta_min_mm: f64,
    pub eta_max_mm: f64,
    pub u_pert_max_mps: f64,
    pub z_0_sk_mm: f64,
    pub pitch_0_sk_deg: f64,
}

impl VofWarmStart {
    pub fn stats(&self) -> WarmStartStats {
        WarmStartStats {
            eta_min_mm: self.eta_min_mm,
            eta_max_mm: self.eta_max_mm,
            u_pert_max_mps: self.u_pert_max_mps,
            z_0_sk_mm: self.z_0_sk * 1.0e3,
            pitch_0_sk_deg: self.pitch_0_sk.to_degrees(),
        }
    }
}

/// Projects a converged `lam_hullwave` steady potential-flow state `(eta_hw, phi_hw, z_eq, theta_eq)`
/// onto a `lam_seakeeping` rectilinear stretched VOF grid.
///
/// Projects a converged `lam_hullwave` steady potential-flow state `(eta_hw, phi_hw, z_eq, theta_eq)`
/// onto a `lam_seakeeping` rectilinear stretched VOF grid (`tank`).
#[allow(clippy::too_many_arguments)]
pub fn project_hullwave_to_vof_ic(
    xw: &[f64],
    yw: &[f64],
    sigw: &[f64],
    h_hw: f64,
    eta_hw: &[f64],
    phi_hw: &[f64],
    u_inf: f64,
    tank: &StretchedTankGrid,
    z_eq_hw: f64,
    theta_eq_hw: f64,
    yaw180: bool,
    u_pert_cap_ratio: f64,
    domain_taper_frac: f64,
) -> Result<VofWarmStart, String> {
    let (ux_hw, uy_hw, uz_hw) = compute_sigma_grad_phi(xw, yw, sigw, h_hw, eta_hw, phi_hw)?;
    let nwx = xw.len();
    let nwy = yw.len();
    let nwz = sigw.len();
    let hw_idx3 = |ix: usize, iy: usize, iz: usize| (ix * nwy + iy) * nwz + iz;

    let lx = (xw[nwx - 1] - xw[0]).max(1.0e-6);
    let ly = (yw[nwy - 1] - yw[0]).max(1.0e-6);
    let mx = (domain_taper_frac * lx).max(1.0e-6);
    let my = (domain_taper_frac * ly).max(1.0e-6);

    let nx = tank.nx;
    let ny = tank.ny;
    let nz = tank.nz;
    let n = nx * ny * nz;

    let mut alpha0 = vec![0.0f32; n];
    let mut vel0 = vec![[0.0f32; 3]; n];
    let mut eta_sk = vec![0.0f64; nx * ny];
    let iz_mid = if nz >= 3 { (nz / 2).clamp(1, nz - 2) } else { 0 };
    let u_cap = (u_pert_cap_ratio * u_inf.abs().max(0.25)).max(0.5);
    let sig_span = sigw[nwz - 1] - sigw[0];

    let mut eta_min = f64::INFINITY;
    let mut eta_max = f64::NEG_INFINITY;
    let mut u_pert_max = 0.0f64;

    for ix in 0..nx {
        let x_sk = tank.cx[ix];
        let xq = if yaw180 { -x_sk } else { x_sk };
        let wx_dom = smoothstep01((xq - xw[0]) / mx) * smoothstep01((xw[nwx - 1] - xq) / mx);
        let (ix0, ix1, tx) = interp1d_weight(xw, xq);

        for iy in 0..ny {
            let y_sk = tank.cy[iy];
            let yq = if yaw180 { -y_sk } else { y_sk };
            let wy_dom = smoothstep01((yq - yw[0]) / my) * smoothstep01((yw[nwy - 1] - yq) / my);
            let w_dom = wx_dom * wy_dom;
            let (iy0, iy1, ty) = interp1d_weight(yw, yq);

            let w00 = (1.0 - tx) * (1.0 - ty);
            let w10 = tx * (1.0 - ty);
            let w01 = (1.0 - tx) * ty;
            let w11 = tx * ty;

            let eta_raw = w00 * eta_hw[ix0 * nwy + iy0]
                + w10 * eta_hw[ix1 * nwy + iy0]
                + w01 * eta_hw[ix0 * nwy + iy1]
                + w11 * eta_hw[ix1 * nwy + iy1];
            let h_raw = (h_hw + eta_raw).max(1.0e-6);

            let bc_mid = tank.bc[(ix * ny + iy) * nz + iz_mid] as f64;
            let w_sp_2d = if bc_mid <= -1.125 {
                0.0
            } else {
                (1.0 - bc_mid.abs()).clamp(0.0, 1.0)
            };
            let eta_2d = eta_raw * w_dom * w_sp_2d;
            eta_sk[ix * ny + iy] = eta_2d;
            eta_min = eta_min.min(eta_2d);
            eta_max = eta_max.max(eta_2d);

            for iz in 0..nz {
                let k = (ix * ny + iy) * nz + iz;
                let bc = tank.bc[k] as f64;
                let z_sk = tank.cz[iz];
                let dz_sk = tank.wz[iz].max(1.0e-6);

                let w_sp = if bc <= -1.125 {
                    0.0
                } else {
                    (1.0 - bc.abs()).clamp(0.0, 1.0)
                };
                let w_tot = w_sp * w_dom;
                let eta_3d = eta_raw * w_tot;

                let s01_q = ((z_sk + h_hw) / h_raw).clamp(0.0, 1.0);
                let sig_q = sigw[0] + sig_span * s01_q;
                let (iz0, iz1, tz) = interp1d_weight(sigw, sig_q);

                let trilin = |f: &[f64]| -> f64 {
                    let f_lo = w00 * f[hw_idx3(ix0, iy0, iz0)]
                        + w10 * f[hw_idx3(ix1, iy0, iz0)]
                        + w01 * f[hw_idx3(ix0, iy1, iz0)]
                        + w11 * f[hw_idx3(ix1, iy1, iz0)];
                    let f_hi = w00 * f[hw_idx3(ix0, iy0, iz1)]
                        + w10 * f[hw_idx3(ix1, iy0, iz1)]
                        + w01 * f[hw_idx3(ix0, iy1, iz1)]
                        + w11 * f[hw_idx3(ix1, iy1, iz1)];
                    (1.0 - tz) * f_lo + tz * f_hi
                };

                let mut ux_i = trilin(&ux_hw);
                let mut uy_i = trilin(&uy_hw);
                let mut uz_i = trilin(&uz_hw);
                let u_mag = (ux_i * ux_i + uy_i * uy_i + uz_i * uz_i).sqrt();
                if u_mag > u_cap {
                    let sc = u_cap / u_mag.max(1.0e-12);
                    ux_i *= sc;
                    uy_i *= sc;
                    uz_i *= sc;
                }

                let w_air = smoothstep01(0.5 + (eta_3d - z_sk) / (2.0 * dz_sk));
                let w_vel = w_tot * w_air;

                // Note on `yaw180`: `lam_hullwave` always advances in `+x` (freestream `-U` along `-x`,
                // Kelvin wake trailing into `-x`), whereas `lam_seakeeping` always flows `+u_inf` along
                // `+x` (inlet at `-x`, wake downstream at `+x`). Therefore canonical bow-at-`-x` bricks
                // MUST run HullWave with `yaw180 = true`, so rotating the HullWave field 180 deg around
                // `z` maps HullWave's `-U` freestream and Kelvin wake onto Seakeeping's `+u_inf` frame.
                let (vx, vy, vz) = if bc <= -1.125 && bc >= -1.75 {
                    (0.0, 0.0, 0.0)
                } else if bc < -1.75 {
                    (u_inf, 0.0, 0.0)
                } else if yaw180 {
                    (u_inf - w_vel * ux_i, -w_vel * uy_i, w_vel * uz_i)
                } else {
                    (u_inf + w_vel * ux_i, w_vel * uy_i, w_vel * uz_i)
                };

                vel0[k] = [vx as f32, vy as f32, vz as f32];
                if bc > -1.125 {
                    let du = ((vx - u_inf).powi(2) + vy * vy + vz * vz).sqrt();
                    u_pert_max = u_pert_max.max(du);
                }

                let a = if bc <= -1.125 {
                    0.0
                } else {
                    (0.5 + (eta_3d - z_sk) / dz_sk).clamp(0.0, 1.0)
                };
                alpha0[k] = a as f32;
            }
        }
    }

    let (z_0_sk, pitch_0_sk) = hw_to_sk_pose(z_eq_hw, theta_eq_hw, yaw180);
    Ok(VofWarmStart {
        alpha0,
        vel0,
        eta_sk,
        z_0_sk,
        pitch_0_sk,
        eta_min_mm: if eta_min.is_finite() { eta_min * 1.0e3 } else { 0.0 },
        eta_max_mm: if eta_max.is_finite() { eta_max * 1.0e3 } else { 0.0 },
        u_pert_max_mps: u_pert_max,
    })
}

/// Earliest step index after which the rolling mean stays within `rel_tol` of the tail mean.
/// Returns `series.len()` if the series is too short or contains any non-finite (`NaN`/`Inf`) value.
pub fn measure_settling_step(series: &[f64], rel_tol: f64, tail_frac: f64, window: usize) -> usize {
    let n = series.len();
    let w = window.max(1);
    if n < w.max(10) || !series.iter().all(|v| v.is_finite()) {
        return n;
    }
    let tail_n = ((tail_frac * (n as f64)).round() as usize).clamp(10, n);
    let target = series[n - tail_n..].iter().sum::<f64>() / (tail_n as f64);
    let scale = target.abs().max(1.0e-6);

    let mut run_sum: f64 = series[..w].iter().sum();
    let mut last_out: Option<usize> = None;
    for i in 0..=(n - w) {
        if i > 0 {
            run_sum += series[i + w - 1] - series[i - 1];
        }
        let mean_i = run_sum / (w as f64);
        if (mean_i - target).abs() > rel_tol * scale {
            last_out = Some(i);
        }
    }
    match last_out {
        None => w,
        Some(idx) => n.min(idx + 1 + w),
    }
}

fn default_strut_count() -> usize {
    1
}
fn default_strut_chord() -> f64 {
    0.22
}
fn default_strut_cd() -> f64 {
    0.014
}

/// Sub-grid 3D lifting-line hydrofoil specification for stretched VOF seakeeping runs.
/// Uses HullWave's `+x = bow` frame (`x_center > 0` = bow, `z_sub < 0` = submerged depth),
/// automatically mapped to the VOF tank's `-x = bow` coordinates during force evaluation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SubgridFoilSpec {
    pub span: f64,
    pub chord: f64,
    pub x_center: f64,
    pub z_sub: f64,
    pub alpha_deg: f64,
    /// Number of vertical surface-piercing struts supporting this foil (default `1`; `0` if baked in hull SDF).
    #[serde(default = "default_strut_count")]
    pub strut_count: usize,
    /// Strut chord [m] for viscous profile drag (default `0.22`).
    #[serde(default = "default_strut_chord")]
    pub strut_chord: f64,
    /// Strut viscous drag coefficient `C_D` (default `0.014`).
    #[serde(default = "default_strut_cd")]
    pub strut_cd: f64,
}

impl SubgridFoilSpec {
    pub fn validate(&self) -> Result<(), String> {
        if !self.span.is_finite() || self.span <= 0.0 {
            return Err(format!("SubgridFoilSpec.span must be finite and > 0 (got {})", self.span));
        }
        if !self.chord.is_finite() || self.chord <= 0.0 {
            return Err(format!("SubgridFoilSpec.chord must be finite and > 0 (got {})", self.chord));
        }
        if !self.x_center.is_finite() {
            return Err(format!("SubgridFoilSpec.x_center must be finite (got {})", self.x_center));
        }
        if !self.z_sub.is_finite() || self.z_sub >= 0.0 {
            return Err(format!(
                "SubgridFoilSpec.z_sub must be finite and < 0 (submerged depth, got {})",
                self.z_sub
            ));
        }
        if !self.alpha_deg.is_finite() || self.alpha_deg.abs() > 45.0 {
            return Err(format!(
                "SubgridFoilSpec.alpha_deg must be finite and within [-45, 45] deg (got {})",
                self.alpha_deg
            ));
        }
        if !self.strut_chord.is_finite() || self.strut_chord < 0.0 {
            return Err(format!(
                "SubgridFoilSpec.strut_chord must be finite and >= 0 (got {})",
                self.strut_chord
            ));
        }
        if !self.strut_cd.is_finite() || self.strut_cd < 0.0 {
            return Err(format!(
                "SubgridFoilSpec.strut_cd must be finite and >= 0 (got {})",
                self.strut_cd
            ));
        }
        Ok(())
    }
}

fn speed_ramp_kinematics(u_target: f64, ramp_t: f64, t: f64) -> (f64, f64) {
    if ramp_t > 1.0e-9 {
        if t <= 0.0 {
            (0.0, 0.0)
        } else if t < ramp_t {
            let arg = std::f64::consts::PI * t / ramp_t;
            let u = u_target * 0.5 * (1.0 - arg.cos());
            let s = u_target * (0.5 * t - 0.5 * (ramp_t / std::f64::consts::PI) * arg.sin());
            (u, s)
        } else {
            (u_target, u_target * (t - 0.5 * ramp_t))
        }
    } else {
        (u_target, u_target * t)
    }
}

/// Smooth `C^2` cosine-bell turning maneuver kinematics `(course_yaw_rad, r_rad_s)`.
/// Positive `turn_deg` commands a starboard turn (clockwise from above, negative rotation about `+z`).
fn turn_maneuver_kinematics(turn_deg: f64, start_s: f64, dur_s: f64, t: f64) -> (f64, f64) {
    if turn_deg.abs() <= 1.0e-9 || dur_s <= 1.0e-9 {
        return (0.0, 0.0);
    }
    let psi_target = -turn_deg.to_radians();
    if t <= start_s {
        (0.0, 0.0)
    } else if t < start_s + dur_s {
        let u = (t - start_s) / dur_s;
        let tau = 2.0 * std::f64::consts::PI * u;
        let psi = psi_target * (u - tau.sin() / (2.0 * std::f64::consts::PI));
        let r = (psi_target / dur_s) * (1.0 - tau.cos());
        (psi, r)
    } else {
        (psi_target, 0.0)
    }
}

#[inline]
fn quat_rot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, qx, qy, qz] = q;
    let tx = 2.0 * (qy * v[2] - qz * v[1]);
    let ty = 2.0 * (qz * v[0] - qx * v[2]);
    let tz = 2.0 * (qx * v[1] - qy * v[0]);
    [
        v[0] + w * tx + (qy * tz - qz * ty),
        v[1] + w * ty + (qz * tx - qx * tz),
        v[2] + w * tz + (qx * ty - qy * tx),
    ]
}

/// Computes exact small-pitch ZYX Euler Lagrangian non-inertial frame-rotation coupling torques
/// `[mx_coup, my_coup, mz_coup]` in tank axes for a vessel with effective principal inertias
/// `(i_xx, i_yy, i_zz)` at heel `roll_rad`, tank-frame roll/pitch rates `(wx, wy)`, and frame
/// yaw kinematics `(r_turn, alpha_turn)`.
///
/// Properties:
/// - Identically `[0, 0, 0]` when `r_turn == 0 && alpha_turn == 0`.
/// - For an isotropic sphere (`i_xx == i_yy == i_zz == I`), pitch acceleration from `alpha_turn`
///   and centrifugal heel from `r_turn^2` both vanish identically while gyroscopic precession
///   `(+I*r*wy, -I*r*wx)` and Euler yaw inertia `-I*alpha_turn` are exact.
#[inline]
pub fn compute_frame_rot_couplings(
    i_xx: f64,
    i_yy: f64,
    i_zz: f64,
    roll_rad: f64,
    wx: f64,
    wy: f64,
    r_turn: f64,
    alpha_turn: f64,
) -> [f64; 3] {
    let (sr, cr) = roll_rad.sin_cos();
    let c2m_s2 = cr * cr - sr * sr;
    let d_zy = i_zz - i_yy;
    let mx_coup = -d_zy * r_turn * r_turn * sr * cr - (d_zy * c2m_s2 - i_xx) * r_turn * wy;
    let my_coup = -(i_xx - d_zy * c2m_s2) * r_turn * wx + d_zy * alpha_turn * sr * cr;
    let mz_coup = -i_zz * alpha_turn;
    [mx_coup, my_coup, mz_coup]
}

/// Evaluates coupled sub-grid 3D spanwise lifting-line hydrofoils & vertical struts
/// `(fx, fy, fz, mx, my, mz, a33, a35, a44, a55, a66)` in the VOF tank's `-x = bow, +y = stbd, +z = up`
/// frame with 8-strip spanwise integration, 3D incident wave orbital kinematics, smooth wingtip
/// breach ventilation taper, vertical-strut lateral resistance, and 3D added-mass inertia.
#[allow(clippy::too_many_arguments)]
fn eval_subgrid_foils<W>(
    foils: &[SubgridFoilSpec],
    u_cur: f64,
    r_turn: f64,
    cg: [f64; 3],
    cg0: [f64; 3],
    roll_rad: f64,
    pitch_rad: f64,
    yaw_rad: f64,
    vz: f64,
    wx: f64,
    wy: f64,
    wz_drift: f64,
    wave_kin: W,
) -> ([f64; 3], [f64; 3], [f64; 5])
where
    W: Fn(f64, f64, f64) -> (f64, f64, f64, f64),
{
    if foils.is_empty() {
        return ([0.0; 3], [0.0; 3], [0.0; 5]);
    }
    // Match VOF liquid density (`rhoOf(1.0) = 1000.0 kg/m^3` in `stdlib/vof.lam`).
    const RHO: f64 = 1000.0;
    // Near-field tandem downwash fraction (~36% of far-wake 2*CL/(pi*AR_eff) at typical 3-4 m foil spacing).
    const TANDEM_DOWNWASH_FAC: f64 = 0.72;
    const N_STRIPS: usize = 8;
    let pi = std::f64::consts::PI;
    let q_rot = euler_zyx_to_quat(roll_rad, pitch_rad, yaw_rad);
    let ex_b = quat_rot(q_rot, [1.0, 0.0, 0.0]);
    let ey_b = quat_rot(q_rot, [0.0, 1.0, 0.0]);
    let ez_b = quat_rot(q_rot, [0.0, 0.0, 1.0]);

    // Sort indices bow-to-aft (`x_center` descending) so aft foils receive bow downwash
    let mut order: Vec<usize> = (0..foils.len()).collect();
    order.sort_by(|&a, &b| {
        foils[b]
            .x_center
            .partial_cmp(&foils[a].x_center)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut f_tot = [0.0f64; 3];
    let mut m_tot = [0.0f64; 3];
    // [a33, a35, a44, a55, a66]
    let mut am = [0.0f64; 5];
    let mut bow_downwash_sum = 0.0;
    let mut bow_downwash_cnt = 0usize;
    let mut bow_x_ref: Option<f64> = None;

    for idx in order {
        let f = &foils[idx];
        if !(f.span > 0.0 && f.chord > 0.0) {
            continue;
        }
        let bx = -f.x_center - cg0[0];
        let bz = f.z_sub - cg0[2];
        let ar = (f.span / f.chord).max(1.0);
        let dy_s = f.span / (N_STRIPS as f64);
        let da_s = dy_s * f.chord;
        let h_vent = (0.5 * f.chord).max(0.05);

        let eps_dw = if let Some(xb) = bow_x_ref {
            if xb - f.x_center > 0.5 && bow_downwash_cnt > 0 {
                bow_downwash_sum / (bow_downwash_cnt as f64)
            } else {
                0.0
            }
        } else {
            0.0
        };

        let mut cl_weighted_acc = 0.0;
        let mut ar_weighted_acc = 0.0;
        let mut w_sub_acc = 0.0;

        for is in 0..N_STRIPS {
            let by = (-0.5 + ((is as f64) + 0.5) / (N_STRIPS as f64)) * f.span - cg0[1];
            let r = quat_rot(q_rot, [bx, by, bz]);
            let xw = cg[0] + r[0];
            let yw = cg[1] + r[1];
            let zw = cg[2] + r[2];

            let (eta_w, u_orb, v_orb, w_orb) = wave_kin(xw, yw, zw);
            let sub_raw = eta_w - zw;
            if sub_raw <= 0.0 {
                continue;
            }
            let w_sub = smoothstep01(sub_raw / h_vent);
            let sub = sub_raw.max(0.05);
            let sigma_fs = (-2.48 * (2.0 * sub / f.span).powf(0.768)).exp();
            let fs_fac = 1.0 / (1.0 + 0.12 * f.chord / sub);
            let a33_s = w_sub
                * RHO
                * (0.25 * pi * f.chord * f.chord * dy_s)
                * fs_fac
                * (1.0 - 0.35 * sigma_fs);
            // Exact world-frame added-mass projection via `tau = r x ez_b`
            let tau = [
                r[1] * ez_b[2] - r[2] * ez_b[1],
                r[2] * ez_b[0] - r[0] * ez_b[2],
                r[0] * ez_b[1] - r[1] * ez_b[0],
            ];
            am[0] += a33_s * ez_b[2] * ez_b[2];
            am[1] += a33_s * ez_b[2] * tau[1];
            am[2] += a33_s * tau[0] * tau[0];
            am[3] += a33_s * tau[1] * tau[1];
            am[4] += a33_s * tau[2] * tau[2];

            // Body velocity at strip in tank frame: `v_b = [0, 0, vz] + omega_drift x r`,
            // while calm ocean in the rotating tank frame is `u_ocean = [U + r_turn * yw, -r_turn * xw, 0]`.
            let vbx = wy * r[2] - wz_drift * r[1];
            let vby = wz_drift * r[0] - wx * r[2];
            let vbz = vz + wx * r[1] - wy * r[0];
            let ur = [
                u_cur + r_turn * yw + u_orb - vbx,
                -r_turn * xw + v_orb - vby,
                w_orb - vbz,
            ];
            // Project relative inflow into foil chord (`ex_b`) and normal (`ez_b`) plane
            let u_ch = ur[0] * ex_b[0] + ur[1] * ex_b[1] + ur[2] * ex_b[2];
            let w_n = ur[0] * ez_b[0] + ur[1] * ez_b[1] + ur[2] * ez_b[2];
            let u_2d = u_ch.hypot(w_n);
            if u_2d < 0.05 || u_ch.abs() < 0.02 {
                continue;
            }
            let alpha_kin = (w_n / u_ch.abs().max(0.5)).atan();
            let alpha_eff = (f.alpha_deg.to_radians() + alpha_kin - eps_dw).clamp(-0.32, 0.32);
            let ar_eff = ar / (1.0 + sigma_fs);
            let cl_alpha = 2.0 * pi * (ar_eff / (ar_eff + 2.0)) * fs_fac;
            let cl = (cl_alpha * alpha_eff).clamp(-1.25, 1.25);
            let cd_i = (cl * cl) / (pi * ar_eff * 0.92);
            let cd_0 = 0.011;
            let q_dyn = 0.5 * RHO * u_2d * u_2d;
            let lift = w_sub * q_dyn * da_s * cl;
            let drag = w_sub * q_dyn * da_s * (cd_i + cd_0);

            // Relative-wind in-plane basis: drag along `(u_ch*ex_b + w_n*ez_b)/u_2d`, lift perpendicular
            let inv_u = 1.0 / u_2d;
            let sgn = u_ch.signum();
            let ed = [
                (u_ch * ex_b[0] + w_n * ez_b[0]) * inv_u,
                (u_ch * ex_b[1] + w_n * ez_b[1]) * inv_u,
                (u_ch * ex_b[2] + w_n * ez_b[2]) * inv_u,
            ];
            let el = [
                sgn * (-w_n * ex_b[0] + u_ch * ez_b[0]) * inv_u,
                sgn * (-w_n * ex_b[1] + u_ch * ez_b[1]) * inv_u,
                sgn * (-w_n * ex_b[2] + u_ch * ez_b[2]) * inv_u,
            ];
            let df = [
                drag * ed[0] + lift * el[0],
                drag * ed[1] + lift * el[1],
                drag * ed[2] + lift * el[2],
            ];
            f_tot[0] += df[0];
            f_tot[1] += df[1];
            f_tot[2] += df[2];
            m_tot[0] += r[1] * df[2] - r[2] * df[1];
            m_tot[1] += r[2] * df[0] - r[0] * df[2];
            m_tot[2] += r[0] * df[1] - r[1] * df[0];

            cl_weighted_acc += w_sub * cl;
            ar_weighted_acc += w_sub * ar_eff;
            w_sub_acc += w_sub;
        }

        // Surface-piercing vertical struts: exact tilted centerline, relative-wind drag + side force
        if f.strut_count > 0 && f.strut_chord > 0.0 {
            let n_st = f.strut_count;
            let h_vent_s = (0.5 * f.strut_chord).max(0.05);
            for k in 0..n_st {
                let y_st = if n_st == 1 {
                    0.0
                } else if n_st == 2 {
                    let half = 0.28 * f.span;
                    if k == 0 { -half } else { half }
                } else {
                    let frac = (k as f64) / ((n_st - 1) as f64);
                    (-0.35 + 0.70 * frac) * f.span
                };
                let r_bot = quat_rot(q_rot, [bx, y_st - cg0[1], bz]);
                let xw_bot = cg[0] + r_bot[0];
                let yw_bot = cg[1] + r_bot[1];
                let zw_bot = cg[2] + r_bot[2];
                let (eta_w, _, _, _) = wave_kin(xw_bot, yw_bot, zw_bot);
                let sub_raw = eta_w - zw_bot;
                if sub_raw <= 0.0 {
                    continue;
                }
                let w_st = smoothstep01(sub_raw / h_vent_s);
                let l_sub = sub_raw / ez_b[2].abs().max(0.25);
                // March half-way up the tilted strut centerline along `ez_b`
                let r_mid = [
                    r_bot[0] + 0.5 * l_sub * ez_b[0],
                    r_bot[1] + 0.5 * l_sub * ez_b[1],
                    r_bot[2] + 0.5 * l_sub * ez_b[2],
                ];
                let xw_mid = cg[0] + r_mid[0];
                let yw_mid = cg[1] + r_mid[1];
                let (_, u_orb, v_orb, w_orb) =
                    wave_kin(xw_mid, yw_mid, cg[2] + r_mid[2]);
                let a_st = w_st * RHO * (0.25 * pi * f.strut_chord * f.strut_chord * l_sub);
                let tau_s = [
                    r_mid[1] * ey_b[2] - r_mid[2] * ey_b[1],
                    r_mid[2] * ey_b[0] - r_mid[0] * ey_b[2],
                    r_mid[0] * ey_b[1] - r_mid[1] * ey_b[0],
                ];
                am[2] += a_st * tau_s[0] * tau_s[0];
                am[3] += a_st * tau_s[1] * tau_s[1];
                am[4] += a_st * tau_s[2] * tau_s[2];

                let vbx = wy * r_mid[2] - wz_drift * r_mid[1];
                let vby = wz_drift * r_mid[0] - wx * r_mid[2];
                let vbz = vz + wx * r_mid[1] - wy * r_mid[0];
                let ur = [
                    u_cur + r_turn * yw_mid + u_orb - vbx,
                    -r_turn * xw_mid + v_orb - vby,
                    w_orb - vbz,
                ];
                let u_ch = ur[0] * ex_b[0] + ur[1] * ex_b[1] + ur[2] * ex_b[2];
                let v_lat = ur[0] * ey_b[0] + ur[1] * ey_b[1] + ur[2] * ey_b[2];
                let u_2ds = u_ch.hypot(v_lat);
                if u_2ds < 0.05 || u_ch.abs() < 0.02 {
                    continue;
                }
                let beta_s = (v_lat / u_ch.abs().max(0.5)).atan().clamp(-0.32, 0.32);
                let ar_s = (l_sub / f.strut_chord).max(0.05);
                let cl_s =
                    (0.75 * 2.0 * pi * (ar_s / (ar_s + 2.0)) * beta_s).clamp(-0.95, 0.95);
                let cd_s = f.strut_cd + (cl_s * cl_s) / (pi * ar_s.max(0.25) * 0.85);
                let q_s = 0.5 * RHO * u_2ds * u_2ds;
                let area_s = f.strut_chord * l_sub;
                let drag_s = w_st * q_s * area_s * cd_s;
                let side_s = w_st * q_s * area_s * cl_s;

                let inv_us = 1.0 / u_2ds;
                let sgn_s = u_ch.signum();
                let ed_s = [
                    (u_ch * ex_b[0] + v_lat * ey_b[0]) * inv_us,
                    (u_ch * ex_b[1] + v_lat * ey_b[1]) * inv_us,
                    (u_ch * ex_b[2] + v_lat * ey_b[2]) * inv_us,
                ];
                let el_s = [
                    sgn_s * (-v_lat * ex_b[0] + u_ch * ey_b[0]) * inv_us,
                    sgn_s * (-v_lat * ex_b[1] + u_ch * ey_b[1]) * inv_us,
                    sgn_s * (-v_lat * ex_b[2] + u_ch * ey_b[2]) * inv_us,
                ];
                let df = [
                    drag_s * ed_s[0] + side_s * el_s[0],
                    drag_s * ed_s[1] + side_s * el_s[1],
                    drag_s * ed_s[2] + side_s * el_s[2],
                ];
                f_tot[0] += df[0];
                f_tot[1] += df[1];
                f_tot[2] += df[2];
                m_tot[0] += r_mid[1] * df[2] - r_mid[2] * df[1];
                m_tot[1] += r_mid[2] * df[0] - r_mid[0] * df[2];
                m_tot[2] += r_mid[0] * df[1] - r_mid[1] * df[0];
            }
        }

        if w_sub_acc > 1.0e-6 {
            let sub_frac = w_sub_acc / (N_STRIPS as f64);
            let cl_m = cl_weighted_acc / w_sub_acc;
            let ar_m = ar_weighted_acc / w_sub_acc;
            match bow_x_ref {
                None => {
                    bow_x_ref = Some(f.x_center);
                    bow_downwash_sum += sub_frac * TANDEM_DOWNWASH_FAC * cl_m / (pi * ar_m);
                    bow_downwash_cnt += 1;
                }
                Some(xb) if (xb - f.x_center).abs() <= 0.5 => {
                    bow_downwash_sum += sub_frac * TANDEM_DOWNWASH_FAC * cl_m / (pi * ar_m);
                    bow_downwash_cnt += 1;
                }
                _ => {}
            }
        }
    }
    (f_tot, m_tot, am)
}

/// Configuration for the Stage-2 stretched hybrid VOF wave basin (`lam_seakeeping/seakeeping.lay`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StretchedWaveTankConfig {
    pub dims: [usize; 3],
    /// Optional core longitudinal spacing `dx_core` [m] (`None` auto-sizes from brick length).
    #[serde(default)]
    pub dx_core: Option<f64>,
    /// Optional explicit time step `dt` [s] (`None` auto-sizes from CFL on `min(dx_core, dz_core)`).
    #[serde(default)]
    pub dt: Option<f64>,
    #[serde(default)]
    pub u_inf: f64,
    /// Optional cosine forward-speed startup ramp duration [s] (`0` = impulsive steady speed).
    #[serde(default)]
    pub speed_ramp_t: f64,
    /// Optional sub-grid 3D lifting-line hydrofoils coupled into the VOF FSI integrator.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tfoils: Vec<SubgridFoilSpec>,
    /// Optional smooth starboard course turn angle [deg] (`0` = straight course; `90` = head -> beam seas).
    #[serde(default)]
    pub turn_deg: f64,
    /// Start time [s] of the course turn maneuver (default `4.0`).
    #[serde(default = "default_turn_start_s")]
    pub turn_start_s: f64,
    /// Duration [s] of the smooth `C^2` cosine-bell turn maneuver (default `9.0`).
    #[serde(default = "default_turn_dur_s")]
    pub turn_dur_s: f64,
    /// Enable free roll + leeway-yaw 4-DOF with optional explicit `I_xx` [kg*m^2] (auto-enabled when `turn_deg != 0`).
    #[serde(default)]
    pub free_roll_ixx: Option<f64>,
    /// Use 8-level MG-PCG (`sk4_stretched_prgh_poisson_pcg`) instead of 5-level MG (`sk4_stretched_prgh_mg`).
    #[serde(default)]
    pub use_pcg: bool,
    #[serde(default)]
    pub wave: WaveTankWaveSpec,
    #[serde(default)]
    pub irregular_sea: Option<WaveTankIrregularSeaSpec>,
    #[serde(default)]
    pub cg0: [f64; 3],
    #[serde(default)]
    pub init_pitch_rad: f64,
    #[serde(default)]
    pub demihull_offset: f64,
    /// Explicit 2-DOF `(mass_kg, i_yy_kg_m2)` for free heave + pitch.
    #[serde(default)]
    pub free_heave_pitch: Option<(f64, f64)>,
    /// Auto-estimate `(mass_kg, i_yy)` from hydrostatic tare when `free_heave_pitch` is `None`.
    #[serde(default)]
    pub free_heave_pitch_auto: bool,
    /// Under-relaxation factor `gamma in (0, 1]` for 2-DOF FSI acceleration (default `0.35`).
    #[serde(default = "default_fsi_gamma")]
    pub fsi_gamma: f64,
    /// Smooth linear ramp steps on net 2-DOF restoring forces (default `15`).
    #[serde(default = "default_fsi_ramp_steps")]
    pub fsi_ramp_steps: usize,
    /// Compute 2-step calm-water (`U = 0`) hydrostatic tare `(fz0, my0)` before moving-body run.
    #[serde(default = "default_true")]
    pub tare_static: bool,
}

fn default_true() -> bool {
    true
}
fn default_fsi_gamma() -> f64 {
    0.35
}
fn default_fsi_ramp_steps() -> usize {
    15
}
fn default_turn_start_s() -> f64 {
    4.0
}
fn default_turn_dur_s() -> f64 {
    9.0
}

impl StretchedWaveTankConfig {
    pub fn auto_for_brick(
        brick: &SdfBrickArtifact,
        dims: [usize; 3],
        u_inf: f64,
        dx_core: Option<f64>,
    ) -> Self {
        let _ = brick;
        Self {
            dims,
            dx_core,
            dt: None,
            u_inf,
            speed_ramp_t: 0.0,
            tfoils: Vec::new(),
            turn_deg: 0.0,
            turn_start_s: default_turn_start_s(),
            turn_dur_s: default_turn_dur_s(),
            free_roll_ixx: None,
            use_pcg: false,
            wave: WaveTankWaveSpec::default(),
            irregular_sea: None,
            cg0: [0.0, 0.0, 0.0],
            init_pitch_rad: 0.0,
            demihull_offset: 0.0,
            free_heave_pitch: None,
            free_heave_pitch_auto: false,
            fsi_gamma: default_fsi_gamma(),
            fsi_ramp_steps: default_fsi_ramp_steps(),
            tare_static: true,
        }
    }
}

impl SeakeepingWaveTankSolver {
    /// Runs the Stage-2 stretched hybrid VOF wave basin (with optional HullWave `warm_start`).
    pub fn run_stretched_simulation(
        &self,
        brick: &SdfBrickArtifact,
        grid_spec: &StretchedTankGrid,
        cfg: &StretchedWaveTankConfig,
        warm_start: Option<&VofWarmStart>,
        steps: usize,
    ) -> Result<(SeakeepingTankResult, TableArtifact), String> {
        let mut noop = |_f: WaveTankFrameSnapshot| -> Result<(), String> { Ok(()) };
        let (res, tbl, _) =
            self.run_stretched_impl(brick, grid_spec, cfg, warm_start, steps, false, 0, &mut noop)?;
        Ok((res, tbl))
    }

    /// Runs the Stage-2 stretched hybrid VOF wave basin and captures final `VolumeFieldArtifact` & `WaveFieldArtifact`.
    pub fn run_stretched_simulation_with_field(
        &self,
        brick: &SdfBrickArtifact,
        grid_spec: &StretchedTankGrid,
        cfg: &StretchedWaveTankConfig,
        warm_start: Option<&VofWarmStart>,
        steps: usize,
    ) -> Result<
        (
            SeakeepingTankResult,
            TableArtifact,
            VolumeFieldArtifact,
            WaveFieldArtifact,
        ),
        String,
    > {
        let mut noop = |_f: WaveTankFrameSnapshot| -> Result<(), String> { Ok(()) };
        let (res, tbl, fields) =
            self.run_stretched_impl(brick, grid_spec, cfg, warm_start, steps, true, 0, &mut noop)?;
        let (vf, wf) = fields.expect("fields requested");
        Ok((res, tbl, vf, wf))
    }

    /// Runs the Stage-2 stretched hybrid VOF wave basin with in-loop frame snapshots for animation/storyboard rendering.
    #[allow(clippy::too_many_arguments)]
    pub fn run_stretched_simulation_with_frames<F>(
        &self,
        brick: &SdfBrickArtifact,
        grid_spec: &StretchedTankGrid,
        cfg: &StretchedWaveTankConfig,
        warm_start: Option<&VofWarmStart>,
        steps: usize,
        frame_every: usize,
        mut on_frame: F,
    ) -> Result<
        (
            SeakeepingTankResult,
            TableArtifact,
            VolumeFieldArtifact,
            WaveFieldArtifact,
        ),
        String,
    >
    where
        F: FnMut(WaveTankFrameSnapshot) -> Result<(), String>,
    {
        let stride = frame_every.max(1);
        let (res, tbl, fields) = self.run_stretched_impl(
            brick,
            grid_spec,
            cfg,
            warm_start,
            steps,
            true,
            stride,
            &mut on_frame,
        )?;
        let (vf, wf) = fields.expect("fields requested");
        Ok((res, tbl, vf, wf))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_stretched_impl<F>(
        &self,
        brick: &SdfBrickArtifact,
        tank: &StretchedTankGrid,
        cfg: &StretchedWaveTankConfig,
        warm_start: Option<&VofWarmStart>,
        steps: usize,
        capture_field: bool,
        frame_every: usize,
        on_frame: &mut F,
    ) -> Result<
        (
            SeakeepingTankResult,
            TableArtifact,
            Option<(VolumeFieldArtifact, WaveFieldArtifact)>,
        ),
        String,
    >
    where
        F: FnMut(WaveTankFrameSnapshot) -> Result<(), String>,
    {
        if let Some((m, iyy)) = cfg.free_heave_pitch
            && (!m.is_finite() || m <= 0.0 || !iyy.is_finite() || iyy <= 0.0)
        {
            return Err(format!(
                "invalid free_heave_pitch=(mass_kg={m}, i_yy={iyy}) (must be finite and > 0)"
            ));
        }
        if !cfg.u_inf.is_finite() {
            return Err(format!("u_inf must be finite (got {})", cfg.u_inf));
        }
        if !cfg.speed_ramp_t.is_finite() || cfg.speed_ramp_t < 0.0 {
            return Err(format!(
                "speed_ramp_t must be finite and >= 0 (got {})",
                cfg.speed_ramp_t
            ));
        }
        if warm_start.is_some() && cfg.speed_ramp_t > 1.0e-9 {
            return Err(
                "cannot combine steady HullWave warm_start with speed_ramp_t > 0 (warm_start already carries +u_inf)"
                    .to_string(),
            );
        }
        if !cfg.turn_deg.is_finite() {
            return Err(format!("turn_deg must be finite (got {})", cfg.turn_deg));
        }
        if cfg.turn_deg.abs() > 1.0e-9 {
            if !cfg.turn_start_s.is_finite() || cfg.turn_start_s < 0.0 {
                return Err(format!(
                    "turn_start_s must be finite and >= 0 (got {})",
                    cfg.turn_start_s
                ));
            }
            if !cfg.turn_dur_s.is_finite() || cfg.turn_dur_s <= 1.0e-9 {
                return Err(format!(
                    "turn_dur_s must be finite and > 1e-9 (got {})",
                    cfg.turn_dur_s
                ));
            }
            if warm_start.is_some() {
                return Err("cannot combine steady warm_start with a turning maneuver".to_string());
            }
        }
        if let Some(ixx) = cfg.free_roll_ixx {
            if !ixx.is_finite() || ixx <= 0.0 {
                return Err(format!("free_roll_ixx must be finite and > 0 (got {ixx})"));
            }
            if cfg.free_heave_pitch.is_none() && !cfg.free_heave_pitch_auto {
                return Err(
                    "free_roll_ixx requires free_heave_pitch or free_heave_pitch_auto".to_string(),
                );
            }
        }
        for foil in &cfg.tfoils {
            foil.validate()?;
        }
        if let Some(irreg) = &cfg.irregular_sea {
            irreg.validate()?;
        }
        let nx = tank.nx;
        let ny = tank.ny;
        let nz = tank.nz;
        let n = nx * ny * nz;
        if let Some(ws) = warm_start
            && (ws.alpha0.len() != n || ws.vel0.len() != n)
        {
            return Err(format!(
                "VofWarmStart length mismatch: alpha0={}, vel0={}, expected {n}",
                ws.alpha0.len(),
                ws.vel0.len()
            ));
        }

        let (l_est, b_est, t_est, f_est) = estimate_brick_dimensions(brick);
        let rt = self.runtime();
        let has_turn = cfg.turn_deg.abs() > 1.0e-9;
        let min_dx = tank.wx.iter().copied().fold(f64::INFINITY, f64::min);
        let min_dy = tank.wy.iter().copied().fold(f64::INFINITY, f64::min);
        let min_dz = tank.wz.iter().copied().fold(f64::INFINITY, f64::min);
        let x_abs_max = tank.cx.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let y_abs_max = tank.cy.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let r_peak = if has_turn {
            2.0 * cfg.turn_deg.abs().to_radians() / cfg.turn_dur_s
        } else {
            0.0
        };
        let inv_t_cfl = (cfg.u_inf.abs().max(0.5) / min_dx.min(min_dz).max(1.0e-6))
            .max((cfg.u_inf.abs() + r_peak * 0.5 * b_est) / min_dx.max(1.0e-6))
            .max((r_peak * 0.5 * l_est) / min_dy.max(1.0e-6));
        // Far-field turning crossflow `|r * x_max|` at `y = 0` (fine `min_dy`) is handled stably
        // by adaptive VOF sub-cycling (`sk5`) and CFL-scaled `(aFrameRot - adv) / denomAdv` (`sk2`)
        // as long as it stays well below `sk5`'s `capY = 2.5 * dy / dt` clamp (`Co_turn <= 0.85`).
        let dt_core = (0.22 / inv_t_cfl.max(1.0e-6)).min(0.005);
        let inv_t_turn_far = ((cfg.u_inf.abs() + r_peak * y_abs_max) / min_dx.max(1.0e-6))
            .max((r_peak * x_abs_max) / min_dy.max(1.0e-6));
        let dt_turn_safe = if has_turn && inv_t_turn_far > 1.0e-6 {
            0.85 / inv_t_turn_far
        } else {
            f64::INFINITY
        };
        let dt = cfg.dt.unwrap_or_else(|| dt_core.min(dt_turn_safe));
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!("dt must be finite and > 0 (got {dt})"));
        }

        let dx_ref = tank.dx_ref as f32;
        let water_depth = tank.water_depth as f32;
        let eps_sdf = 0.85 * dx_ref;

        let stepper = SkStretchedStepper::new(
            rt,
            self.raw_kernels(),
            brick,
            [nx, ny, nz],
            cfg.demihull_offset,
            cfg.use_pcg,
        )?;

        // Build SkSCell array helper; when turning across wave headings (e.g. head -> beam),
        // compute a seamless 4-wall positive active wave-relaxation perimeter (including corners!)
        // so oblique/beam waves enter cleanly from `-y`/`+y` without corner reflection gaps.
        let nx_sp_turn = (nx / 10).clamp(3, 12);
        let ny_sp_turn = (ny / 8).clamp(2, 8);
        let sp_ramp = |dist: usize, n_sp: usize| -> f32 {
            let s = (1.0 - (dist as f64 + 0.5) / (n_sp as f64)).clamp(0.0, 1.0);
            (s * s) as f32
        };
        let build_cells = |u_val: f64, ws: Option<&VofWarmStart>| -> Vec<SkSCell> {
            let mut cells = Vec::with_capacity(n);
            for ix in 0..nx {
                let x = tank.cx[ix] as f32;
                let wx = tank.wx[ix] as f32;
                let sp_x = if has_turn && ix >= 1 && ix < nx - 1 {
                    let s_in = if ix - 1 < nx_sp_turn {
                        sp_ramp(ix - 1, nx_sp_turn)
                    } else {
                        0.0
                    };
                    let s_out = if nx - 2 - ix < nx_sp_turn {
                        sp_ramp(nx - 2 - ix, nx_sp_turn)
                    } else {
                        0.0
                    };
                    s_in.max(s_out)
                } else {
                    0.0
                };
                for iy in 0..ny {
                    let y = tank.cy[iy] as f32;
                    let wy = tank.wy[iy] as f32;
                    let sp_y = if has_turn && iy >= 1 && iy < ny - 1 {
                        let s_lo = if iy - 1 < ny_sp_turn {
                            sp_ramp(iy - 1, ny_sp_turn)
                        } else {
                            0.0
                        };
                        let s_hi = if ny - 2 - iy < ny_sp_turn {
                            sp_ramp(ny - 2 - iy, ny_sp_turn)
                        } else {
                            0.0
                        };
                        s_lo.max(s_hi)
                    } else {
                        0.0
                    };
                    let sp_4wall = sp_x.max(sp_y);
                    for iz in 0..nz {
                        let k = (ix * ny + iy) * nz + iz;
                        let z = tank.cz[iz] as f32;
                        let wz = tank.wz[iz] as f32;
                        let mut bc = tank.bc[k];
                        if has_turn && bc > -1.125 {
                            bc = sp_4wall;
                        }
                        let is_fluid = bc > -1.125 && bc > -1.75;
                        let alpha = if let Some(w) = ws {
                            w.alpha0[k]
                        } else if bc <= -1.125 {
                            0.0
                        } else {
                            ((0.5 - (tank.cz[iz] / tank.wz[iz].max(1.0e-6))).clamp(0.0, 1.0)) as f32
                        };
                        let vel = if let Some(w) = ws {
                            w.vel0[k]
                        } else if bc > -1.125 || bc < -1.75 {
                            [u_val as f32, 0.0, 0.0]
                        } else {
                            [0.0, 0.0, 0.0]
                        };
                        let nu_t = if is_fluid { 1.0e-5f32 } else { 0.0f32 };
                        cells.push(SkSCell {
                            _1: make_sk_cell(alpha, nu_t, bc, [x, y, z], vel),
                            _2: sk::Vec3 {
                                x: wx,
                                y: wy,
                                z: wz,
                            },
                        });
                    }
                }
            }
            cells
        };

        let hull_dims = [l_est as f32, b_est as f32, t_est as f32, f_est as f32, 0.0];
        let forcing = SkWaveForcing::new(
            dt,
            dx_ref,
            water_depth,
            hull_dims,
            eps_sdf,
            &cfg.wave,
            cfg.irregular_sea.as_ref(),
        );
        let make_sk_cfg_full = |u_val: f64,
                                course_yaw: f64,
                                ship_xy: [f64; 2],
                                w_amp_val: f64,
                                t_s: f64,
                                cg_cur: [f64; 3],
                                roll: f64,
                                pitch: f64,
                                yaw: f64,
                                vz_cur: f64,
                                omega_cur: [f64; 3]| {
            let quat = euler_zyx_to_quat(roll, pitch, yaw);
            forcing.pack_cfg_turning(
                u_val,
                course_yaw,
                ship_xy,
                w_amp_val,
                t_s,
                cg_cur,
                quat,
                [0.0, 0.0, vz_cur],
                omega_cur,
                true,
            )
        };

        // Optional 2-step calm-water (`U = 0`, upright at `cg0`) hydrostatic tare
        let (fz_tare, mx_tare, my_tare, mz_tare) = if cfg.tare_static
            && (cfg.free_heave_pitch.is_some() || cfg.free_heave_pitch_auto)
        {
            let cal_cells = build_cells(0.0, None);
            let mut cal_grid = rt
                .buffer_from_slice(&cal_cells)
                .map_err(|e| e.to_string())?;
            let mut cal_kw = rt
                .alloc_zeroed::<sk::Complex>(n)
                .map_err(|e| e.to_string())?;
            let calm_cfg =
                make_sk_cfg_full(0.0, 0.0, [0.0, 0.0], 0.0, 0.0, cfg.cg0, 0.0, 0.0, 0.0, 0.0, [0.0; 3]);
            let calm_sea = SkSea::default();
            cal_grid = stepper.slice_hull(&cal_grid, calm_cfg)?;
            let mut last_w = stepper.eval_forces(&cal_grid, calm_cfg)?;
            for _ in 0..2 {
                (cal_grid, cal_kw) = stepper.step(&cal_grid, &cal_kw, calm_cfg, calm_sea)?;
                last_w = stepper.eval_forces(&cal_grid, calm_cfg)?;
            }
            (
                last_w._2._1.z as f64,
                last_w._2._2.x as f64,
                last_w._2._2.y as f64,
                last_w._2._2.z as f64,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        // Main simulation state (optionally warm-started from HullWave projection)
        let u_init = if cfg.speed_ramp_t > 1.0e-9 {
            0.0
        } else {
            cfg.u_inf
        };
        let init_cells = build_cells(u_init, warm_start);
        let mut grid = rt
            .buffer_from_slice(&init_cells)
            .map_err(|e| e.to_string())?;
        let mut kw = rt
            .alloc_zeroed::<sk::Complex>(n)
            .map_err(|e| e.to_string())?;

        let mut cg = cfg.cg0;
        let mut roll_rad = 0.0f64;
        let mut pitch_rad = cfg.init_pitch_rad;
        let mut yaw_drift_rad = 0.0f64;
        if let Some(ws) = warm_start {
            cg[2] += ws.z_0_sk;
            pitch_rad = ws.pitch_0_sk;
        }
        let mut vz = 0.0f64;
        let mut wx = 0.0f64;
        let mut wy = 0.0f64;
        let mut wz_drift = 0.0f64;
        let mut ship_xy = [0.0f64, 0.0f64];

        let init_cfg = make_sk_cfg_full(
            u_init,
            0.0,
            ship_xy,
            cfg.wave.amp_m,
            0.0,
            cg,
            roll_rad,
            pitch_rad,
            yaw_drift_rad,
            0.0,
            [0.0; 3],
        );
        grid = stepper.slice_hull(&grid, init_cfg)?;

        let w0 = stepper.eval_forces(&grid, init_cfg)?;
        let initial_vol = w0._1.re as f64;

        let free_hp = cfg.free_heave_pitch.or_else(|| {
            if cfg.free_heave_pitch_auto {
                let fz_ref = if fz_tare.abs() > 1.0e-3 {
                    fz_tare
                } else {
                    w0._2._1.z as f64
                };
                let m_kg = (fz_ref / 9.81).max(1.0);
                let i_yy = m_kg * (0.25 * l_est).powi(2);
                Some((m_kg, i_yy))
            } else {
                None
            }
        });
        let fz_tare_eff = if cfg.tare_static && fz_tare.abs() > 1.0e-6 {
            fz_tare
        } else if let Some((mass_kg, _)) = free_hp {
            if warm_start.is_some() {
                mass_kg * 9.81
            } else {
                w0._2._1.z as f64
            }
        } else {
            0.0
        };
        let mx_tare_eff = if cfg.tare_static { mx_tare } else { 0.0 };
        let my_tare_eff = if cfg.tare_static { my_tare } else { 0.0 };
        let mz_tare_eff = if cfg.tare_static { mz_tare } else { 0.0 };
        let enable_4dof = (has_turn || cfg.free_roll_ixx.is_some()) && free_hp.is_some();
        let i_xx_eff = free_hp.map(|(mass_kg, _)| {
            cfg.free_roll_ixx.unwrap_or_else(|| {
                let b_hull = if cfg.demihull_offset > 1.0e-6 {
                    2.0 * cfg.demihull_offset + 0.55 * b_est
                } else {
                    (0.55 * b_est).max(0.05 * l_est)
                };
                mass_kg * (0.35 * b_hull).powi(2)
            })
        });
        let mut yaw_err_int = 0.0f64;

        let extract_snapshot =
            |grid_buf: &lam_rt::Buffer<SkSCell>| -> Result<(VolumeFieldArtifact, WaveFieldArtifact), String> {
                let cells = grid_buf.to_vec();
                let name = "seakeeping_stretched_hybrid";
                let vf = unpack_sk_volume_field(
                    name,
                    tank.cx.clone(),
                    tank.cy.clone(),
                    tank.cz.clone(),
                    cells.iter().map(|sc| &sc._1),
                );
                let wf = extract_stretched_wave_field(tank, &cells, name);
                Ok((vf, wf))
            };

        let n_steps = steps.max(1);
        let gamma = cfg.fsi_gamma.clamp(0.05, 1.0);
        let mut az_f = 0.0f64;
        let mut ax_f = 0.0f64;
        let mut ay_f = 0.0f64;
        let mut awz_f = 0.0f64;
        let mut rows = Vec::with_capacity(n_steps);
        let mut sum_fx = 0.0;
        let mut sum_fz = 0.0;
        let mut sum_my = 0.0;
        let mut peak_co = 0.0f64;
        let mut last_diag = SeakeepingStepDiag {
            step: 0,
            t_s: 0.0,
            water_vol_m3: initial_vol,
            kin_energy_j: 0.0,
            force_n: [0.0; 3],
            moment_nm: [0.0; 3],
            max_co: 0.0,
            max_u_water_mps: 0.0,
            vel_clip_hits: 0.0,
            vof_clip_hits: 0.0,
            heave_m: cg[2] - cfg.cg0[2],
            pitch_deg: pitch_rad.to_degrees(),
        };
        let mut final_fields: Option<(VolumeFieldArtifact, WaveFieldArtifact)> = None;
        let mut sliced_for_step = 1usize;

        for step_idx in 1..=n_steps {
            let _pool = AutoreleasePool::new();
            let t_cur = ((step_idx - 1) as f64) * dt;
            let t_next = (step_idx as f64) * dt;
            let (u_cur, _s_cur) = speed_ramp_kinematics(cfg.u_inf, cfg.speed_ramp_t, t_cur);
            let (u_next, s_next) = speed_ramp_kinematics(cfg.u_inf, cfg.speed_ramp_t, t_next);
            let du_dt = (u_next - u_cur) / dt;
            let (_course_yaw_cur, r_cur) =
                turn_maneuver_kinematics(cfg.turn_deg, cfg.turn_start_s, cfg.turn_dur_s, t_cur);
            let (course_yaw_next, r_turn) =
                turn_maneuver_kinematics(cfg.turn_deg, cfg.turn_start_s, cfg.turn_dur_s, t_next);
            let alpha_turn = (r_turn - r_cur) / dt;
            if has_turn {
                let (course_yaw_mid, _) = turn_maneuver_kinematics(
                    cfg.turn_deg,
                    cfg.turn_start_s,
                    cfg.turn_dur_s,
                    t_cur + 0.5 * dt,
                );
                let u_mid = 0.5 * (u_cur + u_next);
                ship_xy[0] -= u_mid * course_yaw_mid.cos() * dt;
                ship_xy[1] -= u_mid * course_yaw_mid.sin() * dt;
            } else {
                ship_xy = [-s_next, 0.0];
            }
            // Pass `[wx, wy, wz_drift]` to VOF `hullBodyVel` (exact time derivative of VOF hull
            // quaternion `euler_zyx_to_quat(roll, pitch, yaw_drift)`, preventing hull transpiration),
            // and pass `r_turn` separately from `wz_drift` to `eval_subgrid_foils` so foil strips and
            // struts see the exact tank-origin rotating ocean flow `u_ocean(xw, yw) = (U + r*yw, -r*xw, 0)`.
            let omega_vof = [wx, wy, wz_drift];
            let sk_cfg = make_sk_cfg_full(
                u_next,
                course_yaw_next,
                ship_xy,
                cfg.wave.amp_m,
                t_next,
                cg,
                roll_rad,
                pitch_rad,
                yaw_drift_rad,
                vz,
                omega_vof,
            );
            let sk_sea = forcing.pack_sea_turning(course_yaw_next, ship_xy, t_next);

            if free_hp.is_some() && step_idx > sliced_for_step {
                grid = stepper.slice_hull(&grid, sk_cfg)?;
                sliced_for_step = step_idx;
            }

            // Non-inertial moving/turning frame (`stdlib.frame.FrameKin[F32]`): exact d'Alembert,
            // Coriolis, centrifugal, and Euler accelerations run directly inside `sk2` & `sk5` on GPU
            // (zero host-side `grid.to_vec()` velocity copies).
            if has_turn || cfg.speed_ramp_t > 1.0e-9 {
                let sk_frame = pack_sk_frame(
                    [u_next, 0.0],
                    [du_dt, 0.0],
                    [r_turn, alpha_turn],
                    course_yaw_next,
                    ship_xy,
                );
                (grid, kw) = stepper.step_with_frame(&grid, &kw, sk_cfg, sk_sea, sk_frame)?;
            } else {
                (grid, kw) = stepper.step(&grid, &kw, sk_cfg, sk_sea)?;
            }

            let w = stepper.eval_forces(&grid, sk_cfg)?;
            let vol = w._1.re as f64;
            let ke = w._1.im as f64;
            let (f_foil, m_foil, am_foil) = eval_subgrid_foils(
                &cfg.tfoils,
                u_next,
                r_turn,
                cg,
                cfg.cg0,
                roll_rad,
                pitch_rad,
                yaw_drift_rad,
                vz,
                wx,
                wy,
                wz_drift,
                |xw, yw, zw| {
                    forcing.eval_kinematics_turning(
                        xw,
                        yw,
                        zw,
                        cfg.wave.amp_m,
                        course_yaw_next,
                        ship_xy,
                        t_next,
                        true,
                    )
                },
            );
            let [a33_foil, a35_foil, a44_foil, a55_foil, a66_foil] = am_foil;
            let force = [
                w._2._1.x as f64 + f_foil[0],
                w._2._1.y as f64 + f_foil[1],
                w._2._1.z as f64 + f_foil[2],
            ];
            let moment = [
                w._2._2.x as f64 + m_foil[0],
                w._2._2.y as f64 + m_foil[1],
                w._2._2.z as f64 + m_foil[2],
            ];

            if let Some((mass_kg, i_yy)) = free_hp {
                let ramp = if cfg.fsi_ramp_steps > 0 && step_idx <= cfg.fsi_ramp_steps {
                    (step_idx as f64) / (cfg.fsi_ramp_steps as f64)
                } else {
                    1.0
                };
                let step_1dof = |pos: &mut f64,
                                 vel: &mut f64,
                                 acc_f: &mut f64,
                                 acc_raw: f64,
                                 ref_pos: f64,
                                 lim: f64| {
                    *acc_f = gamma * acc_raw + (1.0 - gamma) * *acc_f;
                    let v_new = *vel + dt * *acc_f;
                    *pos += 0.5 * dt * (*vel + v_new);
                    *vel = v_new;
                    if *pos - ref_pos > lim {
                        *pos = ref_pos + lim;
                        if *vel > 0.0 {
                            *vel = 0.0;
                        }
                    } else if *pos - ref_pos < -lim {
                        *pos = ref_pos - lim;
                        if *vel < 0.0 {
                            *vel = 0.0;
                        }
                    }
                };
                let m33 = mass_kg + a33_foil;
                let m55 = i_yy + a55_foil;
                let i_xx_tot = i_xx_eff.unwrap_or(1.0) + a44_foil;
                let i_zz_eff = 1.15 * i_yy + a66_foil;
                // Exact small-pitch ZYX Lagrangian frame-rotation coupling torques
                // (identically `[0, 0, 0]` when `r_turn == alpha_turn == 0`).
                let [mx_frame_coup, my_frame_coup, mz_frame_coup] = if enable_4dof {
                    compute_frame_rot_couplings(
                        i_xx_tot, m55, i_zz_eff, roll_rad, wx, wy, r_turn, alpha_turn,
                    )
                } else {
                    [0.0; 3]
                };
                let fz_net = (force[2] - fz_tare_eff) * ramp;
                let my_net = (moment[1] - my_tare_eff + my_frame_coup) * ramp;
                let det = (m33 * m55 - a35_foil * a35_foil).max(1.0e-6 * m33 * m55);
                let az_raw = (m55 * fz_net - a35_foil * my_net) / det;
                let ay_raw = (m33 * my_net - a35_foil * fz_net) / det;
                let z_lim = (0.45f64).max(1.5 * t_est);
                step_1dof(&mut cg[2], &mut vz, &mut az_f, az_raw, cfg.cg0[2], z_lim);
                step_1dof(&mut pitch_rad, &mut wy, &mut ay_f, ay_raw, 0.0, 0.65);

                if enable_4dof {
                    // Roll 3rd DOF (coupled to 3D VOF + 8-strip foil roll torque, added mass, and
                    // frame-rotation gyroscopic/centrifugal inertia coupling).
                    let mx_net = (moment[0] - mx_tare_eff + mx_frame_coup) * ramp;
                    let ax_raw = mx_net / i_xx_tot;
                    step_1dof(&mut roll_rad, &mut wx, &mut ax_f, ax_raw, 0.0, 0.65);

                    // Leeway-yaw 4th DOF with PID rudder autopilot trimmed to track the physical
                    // turning drift angle `beta_cmd = 0.42 * r * L_hull / U` cleanly against yaw damping `N_r * r`
                    // and Euler yaw angular-acceleration inertia `-I_zz * alpha_turn`.
                    let l_hull = (0.75 * l_est).max(0.5);
                    let beta_cmd = if has_turn {
                        let u_taper = smoothstep01(u_next.abs() / 0.5) * u_next.signum();
                        (0.42 * r_turn * l_hull / u_next.abs().max(1.0) * u_taper).clamp(-0.18, 0.18)
                    } else {
                        0.0
                    };
                    let yaw_err = yaw_drift_rad - beta_cmd;
                    yaw_err_int = (yaw_err_int + yaw_err * dt).clamp(-0.08, 0.08);
                    let k_psi = 36.0 * i_zz_eff;
                    let c_psi = 10.0 * i_zz_eff;
                    let ki_psi = 18.0 * i_zz_eff;
                    let mz_rudder = -k_psi * yaw_err - c_psi * wz_drift - ki_psi * yaw_err_int;
                    let mz_net = (moment[2] - mz_tare_eff + mz_rudder + mz_frame_coup) * ramp;
                    let awz_raw = mz_net / i_zz_eff;
                    step_1dof(&mut yaw_drift_rad, &mut wz_drift, &mut awz_f, awz_raw, 0.0, 0.22);
                }

                let want_this_frame =
                    (frame_every > 0 && (step_idx % frame_every == 0 || step_idx == n_steps))
                        || (step_idx == n_steps && capture_field);
                if want_this_frame {
                    let sync_cfg = make_sk_cfg_full(
                        u_next,
                        course_yaw_next,
                        ship_xy,
                        cfg.wave.amp_m,
                        t_next,
                        cg,
                        roll_rad,
                        pitch_rad,
                        yaw_drift_rad,
                        vz,
                        [wx, wy, wz_drift],
                    );
                    grid = stepper.slice_hull(&grid, sync_cfg)?;
                    sliced_for_step = step_idx + 1;
                }
            }

            // Note: stretched kernels do not ship a dedicated per-cell CFL/clip reduction yet;
            // `est_co` estimates convective + turning-crossflow + heave Courant number while clip counters stay 0.
            let u_co = (u_next.abs() + r_turn.abs() * y_abs_max) / min_dx.max(1.0e-6);
            let v_co = (r_turn.abs() * x_abs_max) / min_dy.max(1.0e-6);
            let w_co = vz.abs() / min_dz.max(1.0e-6);
            let est_co = (u_co.max(v_co) + w_co) * dt;
            peak_co = peak_co.max(est_co);
            sum_fx += force[0];
            sum_fz += force[2];
            sum_my += moment[1];

            let heave_m = cg[2] - cfg.cg0[2];
            let pitch_deg = pitch_rad.to_degrees();
            last_diag = SeakeepingStepDiag {
                step: step_idx,
                t_s: t_next,
                water_vol_m3: vol,
                kin_energy_j: ke,
                force_n: force,
                moment_nm: moment,
                max_co: est_co,
                max_u_water_mps: u_next.abs(),
                vel_clip_hits: 0.0,
                vof_clip_hits: 0.0,
                heave_m,
                pitch_deg,
            };
            let mut row = vec![
                step_idx as f64,
                t_next,
                vol,
                ke,
                force[0],
                force[1],
                force[2],
                moment[0],
                moment[1],
                moment[2],
                est_co,
                0.0,
                heave_m,
                pitch_deg,
            ];
            if enable_4dof {
                row.push(roll_rad.to_degrees());
                row.push(yaw_drift_rad.to_degrees());
                row.push((-course_yaw_next).to_degrees());
            }
            rows.push(row);

            if frame_every > 0 && (step_idx % frame_every == 0 || step_idx == n_steps) {
                let (vf, wf) = extract_snapshot(&grid)?;
                if step_idx == n_steps {
                    final_fields = Some((vf.clone(), wf.clone()));
                }
                on_frame(WaveTankFrameSnapshot {
                    step: step_idx,
                    t_s: t_next,
                    cg,
                    roll_rad,
                    pitch_rad,
                    yaw_rad: yaw_drift_rad,
                    course_yaw_rad: course_yaw_next,
                    ship_xy,
                    heave_m,
                    fx_n: force[0],
                    fy_n: force[1],
                    fz_n: force[2],
                    mx_nm: moment[0],
                    my_nm: moment[1],
                    mz_nm: moment[2],
                    max_co: est_co,
                    field: vf,
                    wave: wf,
                })?;
            }
        }

        let inv_n = 1.0 / (n_steps as f64);
        let mass_err = (last_diag.water_vol_m3 - initial_vol).abs() / initial_vol.max(1.0e-12);
        let result = SeakeepingTankResult {
            backend: rt.backend().to_string(),
            n_cells: n,
            steps: n_steps,
            initial_water_vol_m3: initial_vol,
            final_water_vol_m3: last_diag.water_vol_m3,
            mass_conservation_rel_err: mass_err,
            mean_fx_n: sum_fx * inv_n,
            mean_fz_n: sum_fz * inv_n,
            mean_my_nm: sum_my * inv_n,
            max_co: peak_co,
            total_clip_hits: 0.0,
            last_step: last_diag,
        };

        let mut summary = BTreeMap::new();
        summary.insert("n_cells".into(), n as f64);
        summary.insert("steps".into(), n_steps as f64);
        summary.insert("mass_conservation_rel_err".into(), mass_err);
        summary.insert("mean_fx_n".into(), result.mean_fx_n);
        summary.insert("mean_fz_n".into(), result.mean_fz_n);
        summary.insert("mean_my_nm".into(), result.mean_my_nm);
        summary.insert("water_depth_m".into(), tank.water_depth);
        summary.insert("dx_ref_m".into(), tank.dx_ref);
        summary.insert("hybrid".into(), 1.0);
        summary.insert("warm_started".into(), if warm_start.is_some() { 1.0 } else { 0.0 });

        let mut columns = vec![
            "step".into(),
            "t_s".into(),
            "water_vol_m3".into(),
            "kin_energy_j".into(),
            "fx_n".into(),
            "fy_n".into(),
            "fz_n".into(),
            "mx_nm".into(),
            "my_nm".into(),
            "mz_nm".into(),
            "max_co".into(),
            "clip_hits".into(),
            "heave_m".into(),
            "pitch_deg".into(),
        ];
        let mut units = vec![
            "-".into(),
            "s".into(),
            "m^3".into(),
            "J".into(),
            "N".into(),
            "N".into(),
            "N".into(),
            "N*m".into(),
            "N*m".into(),
            "N*m".into(),
            "-".into(),
            "-".into(),
            "m".into(),
            "deg".into(),
        ];
        if enable_4dof {
            columns.extend(["roll_deg".into(), "yaw_deg".into(), "course_deg".into()]);
            units.extend(["deg".into(), "deg".into(), "deg".into()]);
        }
        let table = TableArtifact {
            title: "Seakeeping Stage-2 Stretched Hybrid Wave Tank History".to_string(),
            columns,
            units,
            rows,
            summary,
        };
        let fields = if capture_field {
            if let Some(cached) = final_fields {
                Some(cached)
            } else {
                Some(extract_snapshot(&grid)?)
            }
        } else {
            None
        };
        Ok((result, table, fields))
    }
}

/// Integrates column water heights on a rectilinear stretched tank using exact cell widths
/// `tank.wz` and exact bed face `tank.fz[1]` (zero calm-water DC offset), then bilinearly
/// resamples onto a uniform `(x, y)` grid for spatially faithful `WaveFieldArtifact` rendering.
pub fn extract_stretched_wave_field(
    tank: &StretchedTankGrid,
    cells: &[SkSCell],
    name: &str,
) -> WaveFieldArtifact {
    let nx = tank.nx;
    let ny = tank.ny;
    let nz = tank.nz;
    let z_floor = tank.fz[1];

    // Interior fluid span along x and y (`1..nx-1`, `1..ny-1` excluding outer -1.25 wall cells)
    let x_start = if nx > 2 { 1 } else { 0 };
    let x_end = if nx > 2 { nx - 1 } else { nx };
    let y_start = if ny > 2 { 1 } else { 0 };
    let y_end = if ny > 2 { ny - 1 } else { ny };
    let inx = x_end - x_start;
    let iny = y_end - y_start;

    let mut eta_st = vec![0.0f64; inx * iny];
    for ix_loc in 0..inx {
        let ix = x_start + ix_loc;
        for iy_loc in 0..iny {
            let iy = y_start + iy_loc;
            let mut h_col = 0.0f64;
            let mut has_fluid = false;
            for iz in 1..nz.saturating_sub(1) {
                let c = &cells[(ix * ny + iy) * nz + iz]._1;
                let bc = c._1._1._2 as f64;
                if bc > -1.125 {
                    has_fluid = true;
                    let a = (c._1._1._1.re as f64).clamp(0.0, 1.0);
                    h_col += a * tank.wz[iz];
                }
            }
            eta_st[ix_loc * iny + iy_loc] = if has_fluid { z_floor + h_col } else { 0.0 };
        }
    }

    let xs_in = &tank.cx[x_start..x_end];
    let ys_in = &tank.cy[y_start..y_end];
    let x_lo = xs_in[0];
    let x_hi = xs_in[inx - 1];
    let y_lo = ys_in[0];
    let y_hi = ys_in[iny - 1];

    // Resample onto a uniform grid preserving resolution across the full interior span
    let dx_min = tank.wx[x_start..x_end]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(1.0e-6);
    let dy_min = tank.wy[y_start..y_end]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(1.0e-6);
    let unx = ((((x_hi - x_lo) / dx_min).round() as usize) + 1).clamp(inx.max(2), 256);
    let uny = ((((y_hi - y_lo) / dy_min).round() as usize) + 1).clamp(iny.max(2), 192);
    let udx = if unx > 1 {
        (x_hi - x_lo) / ((unx - 1) as f64)
    } else {
        dx_min
    };
    let udy = if uny > 1 {
        (y_hi - y_lo) / ((uny - 1) as f64)
    } else {
        dy_min
    };

    let mut eta_u = vec![0.0f32; unx * uny];
    for ix in 0..unx {
        let xq = x_lo + (ix as f64) * udx;
        let (ix0, ix1, tx) = interp1d_weight(xs_in, xq);
        for iy in 0..uny {
            let yq = y_lo + (iy as f64) * udy;
            let (iy0, iy1, ty) = interp1d_weight(ys_in, yq);
            let v00 = eta_st[ix0 * iny + iy0];
            let v10 = eta_st[ix1 * iny + iy0];
            let v01 = eta_st[ix0 * iny + iy1];
            let v11 = eta_st[ix1 * iny + iy1];
            let v = (1.0 - tx) * ((1.0 - ty) * v00 + ty * v01)
                + tx * ((1.0 - ty) * v10 + ty * v11);
            eta_u[ix * uny + iy] = v as f32;
        }
    }

    WaveFieldArtifact {
        name: name.to_string(),
        nx: unx,
        ny: uny,
        origin: [x_lo, y_lo],
        spacing: [udx, udy],
        sym_y: false,
        eta: eta_u,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_grad_phi_matches_analytic_linear_field() {
        // phi(x, y, z) = 2x - 3y + 5z, eta(x, y) = 0.04*x - 0.02*y, h = 2.0
        let xw: Vec<f64> = (0..7).map(|i| -1.5 + 0.5 * (i as f64)).collect();
        let yw: Vec<f64> = (0..5).map(|j| -1.0 + 0.5 * (j as f64)).collect();
        let sigw: Vec<f64> = (0..6).map(|k| -1.0 + 0.2 * (k as f64)).collect();
        let h_hw = 2.0;
        let nx = xw.len();
        let ny = yw.len();
        let nz = sigw.len();

        let mut eta = vec![0.0; nx * ny];
        let mut phi = vec![0.0; nx * ny * nz];
        for (ix, &x) in xw.iter().enumerate() {
            for (iy, &y) in yw.iter().enumerate() {
                let e = 0.04 * x - 0.02 * y;
                eta[ix * ny + iy] = e;
                let h_tot = h_hw + e;
                for (iz, &s) in sigw.iter().enumerate() {
                    let z = e + s * h_tot;
                    phi[(ix * ny + iy) * nz + iz] = 2.0 * x - 3.0 * y + 5.0 * z;
                }
            }
        }

        let (ux, uy, uz) = compute_sigma_grad_phi(&xw, &yw, &sigw, h_hw, &eta, &phi).unwrap();
        for k in 0..(nx * ny * nz) {
            assert!((ux[k] - 2.0).abs() < 1.0e-10, "ux[{k}] = {}", ux[k]);
            assert!((uy[k] + 3.0).abs() < 1.0e-10, "uy[{k}] = {}", uy[k]);
            assert!((uz[k] - 5.0).abs() < 1.0e-10, "uz[{k}] = {}", uz[k]);
        }
    }

    #[test]
    fn project_hullwave_to_vof_respects_walls_atmosphere_and_sponges() {
        let tank = StretchedTankGrid::build(
            16, 10, 12, -1.0, 1.5, 0.25, 0.6, 0.25, -0.5, 0.25, 0.15, 3, 2,
        )
        .unwrap();
        let xw: Vec<f64> = (0..9).map(|i| -2.0 + 0.5 * (i as f64)).collect();
        let yw: Vec<f64> = (0..7).map(|j| -1.5 + 0.5 * (j as f64)).collect();
        let sigw: Vec<f64> = (0..5).map(|k| -1.0 + 0.25 * (k as f64)).collect();
        let eta = vec![0.03; xw.len() * yw.len()];
        let phi = vec![0.1; xw.len() * yw.len() * sigw.len()];

        let ws = project_hullwave_to_vof_ic(
            &xw, &yw, &sigw, tank.water_depth, &eta, &phi, 1.5, &tank, -0.01, 0.02, true, 1.25,
            0.08,
        )
        .unwrap();
        assert_eq!(ws.alpha0.len(), tank.nx * tank.ny * tank.nz);
        assert!((ws.z_0_sk + 0.01).abs() < 1e-12);
        assert!((ws.pitch_0_sk + 0.02).abs() < 1e-12);
        // Solid wall cells must have zero velocity & zero alpha; atmosphere keeps freestream +U
        for k in 0..tank.bc.len() {
            if tank.bc[k] <= -1.125 && tank.bc[k] >= -1.75 {
                assert_eq!(ws.vel0[k], [0.0, 0.0, 0.0]);
                assert_eq!(ws.alpha0[k], 0.0);
            } else if tank.bc[k] < -1.75 {
                assert!((ws.vel0[k][0] - 1.5).abs() < 1e-6);
                assert_eq!(ws.alpha0[k], 0.0);
            }
        }
    }

    #[test]
    fn measure_settling_step_detects_converged_tail_and_rejects_nan() {
        let mut s = vec![10.0; 100];
        for i in 0..20 {
            s[i] = 15.0;
        }
        let step = measure_settling_step(&s, 0.03, 0.25, 10);
        assert!(step <= 35, "expected early settling step, got {step}");

        let mut s_nan = vec![10.0; 50];
        s_nan[25] = f64::NAN;
        assert_eq!(measure_settling_step(&s_nan, 0.03, 0.25, 10), 50);
    }

    #[test]
    fn stretched_axis_clamping_preserves_symmetry_and_zero_face_and_dc_free_wave() {
        // 1. Clamped symmetric y-axis keeps y = 0 exact face & symmetry
        let (cy, _, fy) = make_stretched_axis(10, -2.0, 2.0, 0.25, None, None, 1.14, Some(0.0)).unwrap();
        assert!(fy.iter().any(|&f| f.abs() < 1.0e-12), "y=0 face missing: {fy:?}");
        assert!((cy[0] + cy[cy.len() - 1]).abs() < 1.0e-10, "y symmetry broken: {cy:?}");

        // 2. Clamped z-axis keeps z = 0 exact face
        let (_, _, fz) = make_stretched_axis(8, -1.5, 0.5, 0.15, None, Some(2), 1.14, Some(0.0)).unwrap();
        assert!(fz.iter().any(|&f| f.abs() < 1.0e-12), "z=0 face missing: {fz:?}");

        // 3. Calm-water stretched wave field has zero DC bias (< 1e-6 m)
        let tank = StretchedTankGrid::build(
            16, 10, 12, -1.0, 1.5, 0.25, 0.6, 0.25, -0.5, 0.25, 0.15, 3, 2,
        )
        .unwrap();
        let n = tank.nx * tank.ny * tank.nz;
        let mut cells = vec![SkSCell::default(); n];
        for ix in 0..tank.nx {
            for iy in 0..tank.ny {
                for iz in 0..tank.nz {
                    let k = (ix * tank.ny + iy) * tank.nz + iz;
                    let bc = tank.bc[k];
                    let alpha = if bc <= -1.125 {
                        0.0f32
                    } else if tank.cz[iz] < 0.0 {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    cells[k]._1._1._1._1.re = alpha;
                    cells[k]._1._1._1._2 = bc;
                }
            }
        }
        let wf = extract_stretched_wave_field(&tank, &cells, "calm_check");
        assert!(
            wf.max_abs_eta() < 1.0e-6,
            "calm water stretched wave field had non-zero DC bias: {}",
            wf.max_abs_eta()
        );

        // 4. Default `auto_for_brick` at compact `[48, 24, 20]` never clips a 2m Wigley hull bow
        let fake_brick = SdfBrickArtifact {
            meta: lam_artifacts::SdfBrickMeta {
                format_version: 2,
                dims: [21, 5, 7],
                origin: [-1.0, 0.0, -0.25],
                spacing: [0.1, 0.1, 0.1],
                band: 0.35,
                block_size: 4,
                block_dims: [6, 2, 2],
                active_blocks: 1,
                sym_axis: 1,
                sym_value: 0.0,
                coarse: lam_artifacts::SdfCoarseMeta {
                    dims: [11, 3, 4],
                    origin: [-1.0, 0.0, -0.25],
                    spacing: [0.2, 0.2, 0.2],
                },
            },
            pool: vec![1.0; 64],
            slots: vec![-1; 24],
            coarse: vec![1.0; 132],
        };
        let auto_tank = StretchedTankGrid::auto_for_brick(&fake_brick, [48, 24, 20], None)
            .expect("auto_for_brick at default [48,24,20]");
        assert!(
            auto_tank.fx[1] < -1.0 && auto_tank.fx[47] > 1.0,
            "hull [-1, 1] clipped by [{}, {}]",
            auto_tank.fx[1],
            auto_tank.fx[47]
        );
    }

    #[test]
    fn speed_ramp_kinematics_is_c1_and_exact_integral() {
        let u_max = 7.6;
        let ramp = 4.0;
        let dt = 1.0e-5;
        assert_eq!(speed_ramp_kinematics(u_max, ramp, 0.0), (0.0, 0.0));
        let (u_end, s_end) = speed_ramp_kinematics(u_max, ramp, ramp);
        assert!((u_end - u_max).abs() < 1.0e-12);
        assert!((s_end - 0.5 * u_max * ramp).abs() < 1.0e-12);
        for &t in &[0.5, 1.7, 3.2, 4.0, 5.5] {
            let (u, _) = speed_ramp_kinematics(u_max, ramp, t);
            let (_, sp) = speed_ramp_kinematics(u_max, ramp, t + dt);
            let (_, sm) = speed_ramp_kinematics(u_max, ramp, t - dt);
            let ds_dt = (sp - sm) / (2.0 * dt);
            assert!(
                (ds_dt - u).abs() < 1.0e-8,
                "ds/dt={ds_dt} != u={u} at t={t}"
            );
        }
    }

    #[test]
    fn subgrid_foils_have_positive_lift_damping_and_breach_cutoff() {
        let foils = vec![
            SubgridFoilSpec {
                span: 3.2,
                chord: 0.22,
                x_center: 1.45,
                z_sub: -1.05,
                alpha_deg: 4.5,
                strut_count: 2,
                strut_chord: 0.22,
                strut_cd: 0.014,
            },
            SubgridFoilSpec {
                span: 2.6,
                chord: 0.24,
                x_center: -2.25,
                z_sub: -1.05,
                alpha_deg: 5.5,
                strut_count: 2,
                strut_chord: 0.22,
                strut_cd: 0.014,
            },
        ];
        for f in &foils {
            f.validate().expect("valid foil");
        }
        let calm = |_: f64, _: f64, _: f64| (0.0, 0.0, 0.0, 0.0);
        let cg0 = [0.0, 0.0, 0.0];
        let (f0, m0, am0) =
            eval_subgrid_foils(&foils, 7.6, 0.0, cg0, cg0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, calm);
        assert!(f0[0] > 0.0 && f0[2] > 5_000.0 && am0[0] > 100.0 && am0[2] > 100.0 && am0[3] > 500.0);
        // Upward heave velocity vz > 0 must reduce lift (positive heave damping)
        let (f_up, _, _) =
            eval_subgrid_foils(&foils, 7.6, 0.0, cg0, cg0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, calm);
        assert!(f_up[2] < f0[2], "expected heave damping: fz_up={} vs fz0={}", f_up[2], f0[2]);
        // Positive roll rate wx > 0 must produce negative roll damping moment Mx < 0
        let (_, m_wx, _) =
            eval_subgrid_foils(&foils, 7.6, 0.0, cg0, cg0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0, calm);
        assert!(m_wx[0] < m0[0] - 500.0, "expected roll damping: mx_wx={} vs mx0={}", m_wx[0], m0[0]);
        // Positive bow-up pitch rate wy > 0 must produce negative restoring pitch moment
        let (_, m_wy, _) =
            eval_subgrid_foils(&foils, 7.6, 0.0, cg0, cg0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0, calm);
        assert!(m_wy[1] < m0[1], "expected pitch damping: my_wy={} vs my0={}", m_wy[1], m0[1]);
        // Smooth breach taper: near surface (1 mm submerged) lift is near zero, fully breached is exact zero
        let (f_skim, _, am_skim) = eval_subgrid_foils(
            &foils,
            7.6,
            0.0,
            [0.0, 0.0, 1.049],
            cg0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            calm,
        );
        assert!(f_skim[2] < 0.01 * f0[2] && am_skim[0] < 0.01 * am0[0]);
        let (f_air, m_air, am_air) = eval_subgrid_foils(
            &foils,
            7.6,
            0.0,
            [0.0, 0.0, 1.5],
            cg0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            calm,
        );
        assert_eq!((f_air, m_air, am_air), ([0.0; 3], [0.0; 3], [0.0; 5]));
        // Positive upward wave orbital velocity increases foil AoA and lift
        let (f_wup, _, _) = eval_subgrid_foils(
            &foils,
            7.6,
            0.0,
            cg0,
            cg0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            |_, _, _| (0.0, 0.0, 0.0, 0.35),
        );
        assert!(f_wup[2] > f0[2], "expected wave orbital lift excitation");
        // Relative-wind basis: steady nose-down pitch (-3 deg with +4.5/+5.5 deg incidence)
        // must still produce strictly positive drag Fx > 0 (never spurious negative thrust).
        let (f_nd, _, _) = eval_subgrid_foils(
            &foils,
            7.6,
            0.0,
            cg0,
            cg0,
            0.0,
            (-3.0_f64).to_radians(),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            calm,
        );
        assert!(f_nd[0] > 0.0 && f_nd[2] > 0.0, "expected positive drag/lift at nose-down pitch: {f_nd:?}");
        // Frame-origin vs offset-CG turning invariance: rotating frame `u_ocean = (U + r*y, -r*x, 0)`
        // at a nonzero LCG `cg_off = [1.0, 0.0, 0.0]` must produce the same lateral strut force as
        // an equivalent wave crossflow `v_orb = -r * xw` when `r_turn == 0`.
        let cg_off = [1.0, 0.0, 0.0];
        let r_t = -0.35;
        let (f_rot, m_rot, _) = eval_subgrid_foils(
            &foils, 7.6, r_t, cg_off, cg_off, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, calm,
        );
        let (f_eq, m_eq, _) = eval_subgrid_foils(
            &foils,
            7.6,
            0.0,
            cg_off,
            cg_off,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            |xw, yw, _| (0.0, r_t * yw, -r_t * xw, 0.0),
        );
        for k in 0..3 {
            assert!(
                (f_rot[k] - f_eq[k]).abs() < 1.0e-9 && (m_rot[k] - m_eq[k]).abs() < 1.0e-9,
                "offset-CG frame-origin turning mismatch on axis {k}: rot=({f_rot:?},{m_rot:?}) vs eq=({f_eq:?},{m_eq:?})"
            );
        }
    }

    #[test]
    fn turn_maneuver_kinematics_is_c2_and_exact_integral() {
        assert_eq!(turn_maneuver_kinematics(90.0, 4.0, 9.0, 3.5), (0.0, 0.0));
        let (psi_end, r_end) = turn_maneuver_kinematics(90.0, 4.0, 9.0, 13.5);
        assert!((psi_end + std::f64::consts::FRAC_PI_2).abs() < 1.0e-12);
        assert_eq!(r_end, 0.0);
        let dt = 1.0e-5;
        for &t in &[4.5, 6.2, 8.5, 11.1] {
            let (_, r) = turn_maneuver_kinematics(90.0, 4.0, 9.0, t);
            let (pp, _) = turn_maneuver_kinematics(90.0, 4.0, 9.0, t + dt);
            let (pm, _) = turn_maneuver_kinematics(90.0, 4.0, 9.0, t - dt);
            let dpsi_dt = (pp - pm) / (2.0 * dt);
            assert!((dpsi_dt - r).abs() < 1.0e-8, "dpsi/dt={dpsi_dt} != r={r}");
        }
    }
}
