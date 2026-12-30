//! Stage-2 Hybrid stretched-grid VOF wave basin (`lam_seakeeping/seakeeping.lay`) and
//! exact HullWave-to-VOF potential-flow field projection (`project_hullwave_to_vof_ic`).
//!
//! Matches `scripts/multifidelity_hull.py` and `lam_seakeeping/seakeeping.lay`:
//! - Rectilinear stretched 3D grids with exact `z = 0` free-surface face alignment and 4-wall sponges
//! - Stage-2 Hybrid stretched SST (`sk2_stretched_mom_sst_hybrid_predict` +
//!   `sk6_stretched_forces_moments_hybrid`) or baseline smooth SST (`sk2_stretched_mom_sst_predict`)
//! - Exact sigma-grid `grad(phi)` projection from `lam_hullwave` `(eta_hw, phi_hw, z_eq, theta_eq)`
//!   into stretched VOF initial conditions `(alpha0, vel0, z_0_sk, pitch_0_sk)` with smooth
//!   domain/sponge/air blending and cut-cell velocity perturbation clamping.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use lam_artifacts::{SdfBrickArtifact, TableArtifact, VolumeFieldArtifact, WaveFieldArtifact};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::seakeeping_gen as sk;
use crate::wave_tank::{
    JonswapComp, SeakeepingStepDiag, SeakeepingTankResult, SeakeepingWaveTankSolver,
    WaveTankFrameSnapshot, WaveTankIrregularSeaSpec, WaveTankWaveSpec, solve_dispersion_k,
    synthesize_jonswap_components,
};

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
    /// Builds a stretched VOF basin matching `scripts/multifidelity_hull.py:build_stretched_vof_tank_grid`.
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
        if nx < 8 || ny < 6 || nz < 8 {
            return Err(format!(
                "stretched tank dims ({nx}, {ny}, {nz}) too small (require nx>=8, ny>=6, nz>=8)"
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
        let (cy, wy, fy) = make_stretched_axis(
            ny,
            -fine_y_half,
            fine_y_half,
            dy_core,
            None,
            None,
            1.16,
            Some(0.0),
        )?;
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

        // Inlet (+bc) and outlet (-bc) sponges along x
        if nx_sp > 0 {
            let x_in_end = (nx_sp + 1).min(nx.saturating_sub(1));
            for ix in 1..x_in_end {
                let s = (1.0 - ((ix as f64) - 0.5) / (nx_sp as f64)).clamp(0.0, 1.0);
                let val = (s * s) as f32;
                for iy in 0..ny {
                    for iz in 0..nz {
                        let k = idx(ix, iy, iz);
                        bc[k] = bc[k].max(val);
                    }
                }
            }
            let x_out_start = nx.saturating_sub(1 + nx_sp).max(1);
            for ix in x_out_start..(nx - 1) {
                let s = (1.0 - (((nx - 2 - ix) as f64) + 0.5) / (nx_sp as f64)).clamp(0.0, 1.0);
                let val = -((s * s) as f32);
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
            let y_lo_end = (ny_sp + 1).min(ny.saturating_sub(1));
            for iy in 1..y_lo_end {
                let s = (1.0 - ((iy as f64) - 0.5) / (ny_sp as f64)).clamp(0.0, 1.0);
                let val = -((s * s) as f32);
                for ix in 0..nx {
                    for iz in 0..nz {
                        let k = idx(ix, iy, iz);
                        if bc[k] <= 0.0 {
                            bc[k] = bc[k].min(val);
                        }
                    }
                }
            }
            let y_hi_start = ny.saturating_sub(1 + ny_sp).max(1);
            for iy in y_hi_start..(ny - 1) {
                let s = (1.0 - (((ny - 2 - iy) as f64) + 0.5) / (ny_sp as f64)).clamp(0.0, 1.0);
                let val = -((s * s) as f32);
                for ix in 0..nx {
                    for iz in 0..nz {
                        let k = idx(ix, iy, iz);
                        if bc[k] <= 0.0 {
                            bc[k] = bc[k].min(val);
                        }
                    }
                }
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

    /// Auto-sizes a stretched VOF basin around an `SDFBrick` hull using the `multifidelity_hull.py`
    /// heuristic while scaling default core spacings to `dims` so sponges and stretched margins
    /// always clear the hull (never clipping the bow on compact `[48, 24, 20]` grids).
    pub fn auto_for_brick(
        brick: &SdfBrickArtifact,
        dims: [usize; 3],
        dx_core_override: Option<f64>,
    ) -> Result<Self, String> {
        let [nx, ny, nz] = dims;
        let (l_est, b_est, t_est, f_est) = estimate_brick_dimensions(brick);
        let fine_x_lo = -0.65 * l_est;
        let fine_x_hi = 0.95 * l_est;
        let fine_y_half = (0.75 * b_est).max(0.20 * l_est);
        let fine_z_lo = -1.6 * t_est;
        let fine_z_hi = (0.8 * f_est).max(0.06 * l_est);

        // Cap default fine core to ~55% of each axis so stretched margins + 4-wall sponges fit cleanly;
        // on production grids (e.g. nx=160), `l_est / 40.0` still governs verbatim.
        let min_dx_fit = (fine_x_hi - fine_x_lo) / ((0.55 * (nx as f64)).max(4.0));
        let dx_c = dx_core_override.unwrap_or_else(|| (l_est / 40.0).max(min_dx_fit).max(0.02));
        let min_dy_fit = (2.0 * fine_y_half) / ((0.55 * (ny as f64)).max(4.0));
        let dy_c = (b_est / 8.0).max(0.70 * dx_c).max(min_dy_fit);
        let min_dz_fit = (fine_z_hi - fine_z_lo) / ((0.55 * (nz as f64)).max(4.0));
        let dz_c = (t_est / 4.5).max(0.45 * dx_c).max(min_dz_fit);

        let nx_sp = (nx / 10).clamp(3, 12);
        let ny_sp = (ny / 8).clamp(2, 8);
        let tank = Self::build(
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

    // deta/dx and deta/dy on (nx, ny)
    let mut deta_dx = vec![0.0; nf];
    let mut col_x = vec![0.0; nx];
    for iy in 0..ny {
        for ix in 0..nx {
            col_x[ix] = eta_hw[ix * ny + iy];
        }
        let d = grad1d_nonuniform(&col_x, xw);
        for ix in 0..nx {
            deta_dx[ix * ny + iy] = d[ix];
        }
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
    let idx3 = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;

    // Along z (contiguous!)
    for ix in 0..nx {
        for iy in 0..ny {
            let base = (ix * ny + iy) * nz;
            let d = grad1d_nonuniform(&phi_hw[base..base + nz], &s01);
            dphi_ds01[base..base + nz].copy_from_slice(&d);
        }
    }
    // Along x
    let mut line_x = vec![0.0; nx];
    for iy in 0..ny {
        for iz in 0..nz {
            for ix in 0..nx {
                line_x[ix] = phi_hw[idx3(ix, iy, iz)];
            }
            let d = grad1d_nonuniform(&line_x, xw);
            for ix in 0..nx {
                dphi_dx_s[idx3(ix, iy, iz)] = d[ix];
            }
        }
    }
    // Along y
    let mut line_y = vec![0.0; ny];
    for ix in 0..nx {
        for iz in 0..nz {
            for iy in 0..ny {
                line_y[iy] = phi_hw[idx3(ix, iy, iz)];
            }
            let d = grad1d_nonuniform(&line_y, yw);
            for iy in 0..ny {
                dphi_dy_s[idx3(ix, iy, iz)] = d[iy];
            }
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
/// Exact Rust counterpart of `scripts/multifidelity_hull.py:project_hullwave_to_vof_ic`.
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
    /// Use Phase-3 Stage-2 Hybrid stretched SST (`sk2_stretched_mom_sst_hybrid_predict` +
    /// `sk6_stretched_forces_moments_hybrid`); when false uses smooth stretched SST.
    #[serde(default = "default_true")]
    pub use_hybrid: bool,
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
            use_hybrid: true,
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

        let rt = self.runtime();
        let min_dx = tank.wx.iter().copied().fold(f64::INFINITY, f64::min);
        let min_dz = tank.wz.iter().copied().fold(f64::INFINITY, f64::min);
        let dt = cfg
            .dt
            .unwrap_or_else(|| (0.22 * min_dx.min(min_dz) / cfg.u_inf.abs().max(0.5)).min(0.005));
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!("dt must be finite and > 0 (got {dt})"));
        }

        let (l_est, b_est, t_est, f_est) = estimate_brick_dimensions(brick);
        let dx_ref = tank.dx_ref as f32;
        let water_depth = tank.water_depth as f32;
        let eps_sdf = 0.85 * dx_ref;

        let dims_tup = sk::Tuple2_7 {
            _1: nx as i32,
            _2: sk::Tuple2_8 {
                _1: ny as i32,
                _2: nz as i32,
            },
        };

        // Upload brick buffers
        let pool_v = if brick.pool.is_empty() {
            vec![0.0f32]
        } else {
            brick.pool.clone()
        };
        let pool_b = rt.buffer_from_slice(&pool_v).map_err(|e| e.to_string())?;
        let slots_b = rt
            .buffer_from_slice(&brick.slots)
            .map_err(|e| e.to_string())?;
        let coarse_b = rt
            .buffer_from_slice(&brick.coarse)
            .map_err(|e| e.to_string())?;
        let m = &brick.meta;
        let bdims = sk::SdfTwoLevelDims {
            nx: m.dims[0] as i32,
            ny: m.dims[1] as i32,
            nz: m.dims[2] as i32,
            blockSize: m.block_size as i32,
            bdx: m.block_dims[0] as i32,
            bdy: m.block_dims[1] as i32,
            bdz: m.block_dims[2] as i32,
            cnx: m.coarse.dims[0] as i32,
            cny: m.coarse.dims[1] as i32,
            cnz: m.coarse.dims[2] as i32,
            symAxis: m.sym_axis,
        };
        let bgeom = sk::SdfTwoLevelGeom_lay_F32 {
            fineOrigin: sk::Vec3 {
                x: m.origin[0] as f32,
                y: m.origin[1] as f32,
                z: m.origin[2] as f32,
            },
            fineSpacing: sk::Vec3 {
                x: m.spacing[0] as f32,
                y: m.spacing[1] as f32,
                z: m.spacing[2] as f32,
            },
            coarseOrigin: sk::Vec3 {
                x: m.coarse.origin[0] as f32,
                y: m.coarse.origin[1] as f32,
                z: m.coarse.origin[2] as f32,
            },
            coarseSpacing: sk::Vec3 {
                x: m.coarse.spacing[0] as f32,
                y: m.coarse.spacing[1] as f32,
                z: m.coarse.spacing[2] as f32,
            },
            symValue: m.sym_value as f32,
        };

        let mg_len = |lvl: u32| -> usize {
            let mut d = [nx, ny, nz];
            for _ in 0..lvl {
                d = [d[0].div_ceil(2), d[1].div_ceil(2), d[2].div_ceil(2)];
            }
            d[0] * d[1] * d[2]
        };
        let s1 = rt
            .alloc_zeroed::<i32>(mg_len(1))
            .map_err(|e| e.to_string())?;
        let s2 = rt
            .alloc_zeroed::<i32>(mg_len(2))
            .map_err(|e| e.to_string())?;
        let s3 = rt
            .alloc_zeroed::<i32>(mg_len(3))
            .map_err(|e| e.to_string())?;
        let s4 = rt
            .alloc_zeroed::<i32>(mg_len(4))
            .map_err(|e| e.to_string())?;

        // Build SkSCell array helper
        let build_cells = |u_val: f64, ws: Option<&VofWarmStart>| -> Vec<sk::Tuple2_22> {
            let mut cells = Vec::with_capacity(n);
            for ix in 0..nx {
                let x = tank.cx[ix] as f32;
                let wx = tank.wx[ix] as f32;
                for iy in 0..ny {
                    let y = tank.cy[iy] as f32;
                    let wy = tank.wy[iy] as f32;
                    for iz in 0..nz {
                        let k = (ix * ny + iy) * nz + iz;
                        let z = tank.cz[iz] as f32;
                        let wz = tank.wz[iz] as f32;
                        let bc = tank.bc[k];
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
                        let sk_cell = sk::Tuple2 {
                            _1: sk::Tuple2_2 {
                                _1: sk::Tuple2_3 {
                                    _1: sk::Complex {
                                        re: alpha,
                                        im: nu_t,
                                    },
                                    _2: bc,
                                },
                                _2: sk::Complex { re: 10.0, im: 0.0 },
                            },
                            _2: sk::Tuple2_4 {
                                _1: sk::Vec3 { x, y, z },
                                _2: sk::Tuple2_5 {
                                    _1: sk::Vec3 {
                                        x: vel[0],
                                        y: vel[1],
                                        z: vel[2],
                                    },
                                    _2: sk::Tuple2_6 {
                                        _1: sk::Vec3::default(),
                                        _2: sk::Vec3 {
                                            x: 1.0,
                                            y: 1.0,
                                            z: 1.0,
                                        },
                                    },
                                },
                            },
                        };
                        cells.push(sk::Tuple2_22 {
                            _1: sk_cell,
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

        // Regular & irregular sea parameters
        let wlen = cfg.wave.wavelength_m.max(0.25);
        let k_mag = 2.0 * PI / wlen;
        let dir_rad = cfg.wave.direction_deg.to_radians();
        let w_kx = (k_mag * dir_rad.cos()) as f32;
        let w_ky = (k_mag * dir_rad.sin()) as f32;
        let kh = (k_mag * (water_depth as f64)).min(50.0);
        let w_om0 = (9.81 * k_mag * kh.tanh()).sqrt();

        let jonswap_comps: Option<Vec<JonswapComp>> = cfg
            .irregular_sea
            .as_ref()
            .map(|s| synthesize_jonswap_components(s, water_depth as f64));
        let _ = solve_dispersion_k;

        let make_sk_cfg = |u_val: f64,
                           w_amp_val: f64,
                           t_s: f64,
                           cg_cur: [f64; 3],
                           pitch: f64,
                           vz_cur: f64,
                           wy_cur: f64|
         -> sk::Tuple2_9 {
            let ramp = if cfg.wave.ramp_s > 1.0e-6 {
                (t_s / cfg.wave.ramp_s).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let amp_eff = if jonswap_comps.is_some() {
                0.0f32
            } else {
                (w_amp_val * ramp) as f32
            };
            let ome = w_om0 + (w_kx as f64) * u_val;
            let phase = (ome * t_s) as f32;
            let (sp, cp) = (0.5 * pitch).sin_cos();
            sk::Tuple2_9 {
                _1: sk::Tuple2_10 {
                    _1: sk::Tuple2_11 {
                        _1: sk::Complex {
                            re: dt as f32,
                            im: dx_ref,
                        },
                        _2: sk::Tuple2_12 {
                            _1: sk::Complex {
                                re: u_val as f32,
                                im: 1.0,
                            },
                            _2: sk::Complex { re: 0.78, im: 0.42 },
                        },
                    },
                    _2: sk::Tuple2_13 {
                        _1: sk::Tuple2_14 {
                            _1: sk::Tuple2_15 {
                                _1: amp_eff,
                                _2: sk::Complex { re: w_kx, im: w_ky },
                            },
                            _2: sk::Complex {
                                re: w_om0 as f32,
                                im: phase,
                            },
                        },
                        _2: water_depth,
                    },
                },
                _2: sk::Tuple2_16 {
                    _1: sk::Tuple2_17 {
                        _1: sk::Tuple2_12 {
                            _1: sk::Complex {
                                re: l_est as f32,
                                im: b_est as f32,
                            },
                            _2: sk::Complex {
                                re: t_est as f32,
                                im: f_est as f32,
                            },
                        },
                        _2: sk::Complex {
                            re: 0.0,
                            im: eps_sdf,
                        },
                    },
                    _2: sk::Tuple2_18 {
                        _1: sk::Tuple2_19 {
                            _1: sk::Vec3 {
                                x: cg_cur[0] as f32,
                                y: cg_cur[1] as f32,
                                z: cg_cur[2] as f32,
                            },
                            _2: sk::Tuple2_12 {
                                _1: sk::Complex {
                                    re: cp as f32,
                                    im: 0.0,
                                },
                                _2: sk::Complex {
                                    re: sp as f32,
                                    im: 0.0,
                                },
                            },
                        },
                        _2: sk::Tuple2_6 {
                            _1: sk::Vec3 {
                                x: 0.0,
                                y: 0.0,
                                z: vz_cur as f32,
                            },
                            _2: sk::Vec3 {
                                x: 0.0,
                                y: wy_cur as f32,
                                z: 0.0,
                            },
                        },
                    },
                },
            }
        };

        let make_sk_sea = |t_s: f64| -> sk::Tuple2_20 {
            let Some(comps) = &jonswap_comps else {
                return sk::Tuple2_20::default();
            };
            let spec = cfg.irregular_sea.as_ref().unwrap();
            let ramp = if spec.ramp_s > 1.0e-6 {
                (t_s / spec.ramp_s).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let mut arr = [sk::Tuple2_14::default(); 32];
            for (slot, c) in arr.iter_mut().zip(comps.iter()) {
                let ome = c.omega0 + c.kx * cfg.u_inf;
                let phase = ome * t_s + c.eps;
                *slot = sk::Tuple2_14 {
                    _1: sk::Tuple2_15 {
                        _1: (c.amp * ramp) as f32,
                        _2: sk::Complex {
                            re: c.kx as f32,
                            im: c.ky as f32,
                        },
                    },
                    _2: sk::Complex {
                        re: c.omega0 as f32,
                        im: phase as f32,
                    },
                };
            }
            sk::Tuple2_20 { _1: 1.0f32, _2: arr }
        };

        let kernels = self.raw_kernels();
        let demi = cfg.demihull_offset as f32;

        let eval_forces = |g_buf: &lam_rt::Buffer<sk::Tuple2_22>, sk_cfg: sk::Tuple2_9| -> Result<sk::Tuple2_21, String> {
            if cfg.use_hybrid {
                kernels
                    .sk6_stretched_forces_moments_hybrid(g_buf, dims_tup, sk_cfg)
                    .map_err(|e| e.to_string())
            } else {
                kernels
                    .sk6_stretched_forces_moments(g_buf, dims_tup, sk_cfg)
                    .map_err(|e| e.to_string())
            }
        };

        // Optional 2-step calm-water (`U = 0`, upright at `cg0`) hydrostatic tare matching `multifidelity_hull.py`
        let (fz_tare, my_tare) = if cfg.tare_static
            && (cfg.free_heave_pitch.is_some() || cfg.free_heave_pitch_auto)
        {
            let cal_cells = build_cells(0.0, None);
            let mut cal_grid = rt
                .buffer_from_slice(&cal_cells)
                .map_err(|e| e.to_string())?;
            let mut cal_kw = rt
                .alloc_zeroed::<sk::Complex>(n)
                .map_err(|e| e.to_string())?;
            let calm_cfg = make_sk_cfg(0.0, 0.0, 0.0, cfg.cg0, 0.0, 0.0, 0.0);
            let calm_sea = sk::Tuple2_20::default();
            cal_grid = kernels
                .sk0_sdf_stretched_two_level_hull(
                    &cal_grid, &pool_b, &slots_b, &coarse_b, bdims, bgeom, demi, calm_cfg,
                )
                .map_err(|e| e.to_string())?;
            let mut last_w = eval_forces(&cal_grid, calm_cfg)?;
            for _ in 0..2 {
                let (g2, kw_next) = if cfg.use_hybrid {
                    kernels
                        .sk2_stretched_mom_sst_hybrid_predict(
                            &cal_grid, &cal_kw, dims_tup, calm_cfg, calm_sea,
                        )
                        .map_err(|e| e.to_string())?
                } else {
                    kernels
                        .sk2_stretched_mom_sst_predict(
                            &cal_grid, &cal_kw, dims_tup, calm_cfg, calm_sea,
                        )
                        .map_err(|e| e.to_string())?
                };
                cal_kw = kw_next;
                let g3 = kernels
                    .sk3_stretched_prgh_rhs_init(&g2, dims_tup, calm_cfg, calm_sea)
                    .map_err(|e| e.to_string())?;
                let g4 = if cfg.use_pcg {
                    kernels
                        .sk4_stretched_prgh_poisson_pcg(&g3, dims_tup, calm_cfg, calm_sea)
                        .map_err(|e| e.to_string())?
                } else {
                    kernels
                        .sk4_stretched_prgh_mg(&g3, dims_tup, calm_cfg, calm_sea, &s1, &s2, &s3, &s4)
                        .map_err(|e| e.to_string())?
                };
                cal_grid = kernels
                    .sk5_stretched_vof_vel_step(&g4, dims_tup, calm_cfg, calm_sea)
                    .map_err(|e| e.to_string())?;
                last_w = eval_forces(&cal_grid, calm_cfg)?;
            }
            (last_w._2._1.z as f64, last_w._2._2.y as f64)
        } else {
            (0.0, 0.0)
        };

        // Main simulation state (optionally warm-started from HullWave projection)
        let init_cells = build_cells(cfg.u_inf, warm_start);
        let mut grid = rt
            .buffer_from_slice(&init_cells)
            .map_err(|e| e.to_string())?;
        let mut kw = rt
            .alloc_zeroed::<sk::Complex>(n)
            .map_err(|e| e.to_string())?;

        let mut cg = cfg.cg0;
        let mut pitch_rad = cfg.init_pitch_rad;
        if let Some(ws) = warm_start {
            cg[2] += ws.z_0_sk;
            pitch_rad = ws.pitch_0_sk;
        }
        let mut vz = 0.0f64;
        let mut wy = 0.0f64;

        let init_cfg = make_sk_cfg(cfg.u_inf, cfg.wave.amp_m, 0.0, cg, pitch_rad, 0.0, 0.0);
        grid = kernels
            .sk0_sdf_stretched_two_level_hull(
                &grid, &pool_b, &slots_b, &coarse_b, bdims, bgeom, demi, init_cfg,
            )
            .map_err(|e| e.to_string())?;

        let w0 = eval_forces(&grid, init_cfg)?;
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
            // When calm-water tare is disabled, balance against weight `m * g` rather than
            // `w0._2._1.z` at a warm-started wavy/sunken pose (which would cancel sinkage restoring force).
            if warm_start.is_some() {
                mass_kg * 9.81
            } else {
                w0._2._1.z as f64
            }
        } else {
            0.0
        };
        let my_tare_eff = if cfg.tare_static { my_tare } else { 0.0 };

        let extract_snapshot =
            |grid_buf: &lam_rt::Buffer<sk::Tuple2_22>| -> Result<(VolumeFieldArtifact, WaveFieldArtifact), String> {
                let cells = grid_buf.to_vec();
                let mut alpha = Vec::with_capacity(n);
                let mut nu_t = Vec::with_capacity(n);
                let mut bc = Vec::with_capacity(n);
                let mut phi = Vec::with_capacity(n);
                let mut chi = Vec::with_capacity(n);
                let mut p_rgh = Vec::with_capacity(n);
                let mut velocity = Vec::with_capacity(n);
                for sc in &cells {
                    let c = &sc._1;
                    alpha.push(c._1._1._1.re);
                    nu_t.push(c._1._1._1.im);
                    bc.push(c._1._1._2);
                    phi.push(c._1._2.re);
                    chi.push(c._1._2.im);
                    p_rgh.push(c._2._2._2._1.x);
                    velocity.push([c._2._2._1.x, c._2._2._1.y, c._2._2._1.z]);
                }
                let mut scalars = BTreeMap::new();
                scalars.insert("alpha".to_string(), alpha);
                scalars.insert("p_rgh".to_string(), p_rgh);
                scalars.insert("nu_t".to_string(), nu_t);
                scalars.insert("phi".to_string(), phi);
                scalars.insert("chi".to_string(), chi);
                scalars.insert("bc".to_string(), bc);
                let mut vectors = BTreeMap::new();
                vectors.insert("velocity".to_string(), velocity);
                let name = if cfg.use_hybrid {
                    "seakeeping_stretched_hybrid"
                } else {
                    "seakeeping_stretched"
                };
                let mut vf = VolumeFieldArtifact {
                    name: name.to_string(),
                    xs: tank.cx.clone(),
                    ys: tank.cy.clone(),
                    zs: tank.cz.clone(),
                    scalars,
                    vectors,
                };
                vf.compute_derived_velocity_fields();
                let wf = extract_stretched_wave_field(tank, &cells, name);
                Ok((vf, wf))
            };

        let n_steps = steps.max(1);
        let gamma = cfg.fsi_gamma.clamp(0.05, 1.0);
        let mut az_f = 0.0f64;
        let mut ay_f = 0.0f64;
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
            let t_cur = ((step_idx - 1) as f64) * dt;
            let t_next = (step_idx as f64) * dt;
            let sk_cfg = make_sk_cfg(cfg.u_inf, cfg.wave.amp_m, t_cur, cg, pitch_rad, vz, wy);
            let sk_sea = make_sk_sea(t_cur);

            if free_hp.is_some() && step_idx > sliced_for_step {
                grid = kernels
                    .sk0_sdf_stretched_two_level_hull(
                        &grid, &pool_b, &slots_b, &coarse_b, bdims, bgeom, demi, sk_cfg,
                    )
                    .map_err(|e| e.to_string())?;
                sliced_for_step = step_idx;
            }

            let (g2, kw_next) = if cfg.use_hybrid {
                kernels
                    .sk2_stretched_mom_sst_hybrid_predict(&grid, &kw, dims_tup, sk_cfg, sk_sea)
                    .map_err(|e| e.to_string())?
            } else {
                kernels
                    .sk2_stretched_mom_sst_predict(&grid, &kw, dims_tup, sk_cfg, sk_sea)
                    .map_err(|e| e.to_string())?
            };
            kw = kw_next;
            let g3 = kernels
                .sk3_stretched_prgh_rhs_init(&g2, dims_tup, sk_cfg, sk_sea)
                .map_err(|e| e.to_string())?;
            let g4 = if cfg.use_pcg {
                kernels
                    .sk4_stretched_prgh_poisson_pcg(&g3, dims_tup, sk_cfg, sk_sea)
                    .map_err(|e| e.to_string())?
            } else {
                kernels
                    .sk4_stretched_prgh_mg(&g3, dims_tup, sk_cfg, sk_sea, &s1, &s2, &s3, &s4)
                    .map_err(|e| e.to_string())?
            };
            grid = kernels
                .sk5_stretched_vof_vel_step(&g4, dims_tup, sk_cfg, sk_sea)
                .map_err(|e| e.to_string())?;

            let w = eval_forces(&grid, sk_cfg)?;
            let vol = w._1.re as f64;
            let ke = w._1.im as f64;
            let force = [w._2._1.x as f64, w._2._1.y as f64, w._2._1.z as f64];
            let moment = [w._2._2.x as f64, w._2._2.y as f64, w._2._2.z as f64];

            if let Some((mass_kg, i_yy)) = free_hp {
                let ramp = if cfg.fsi_ramp_steps > 0 && step_idx <= cfg.fsi_ramp_steps {
                    (step_idx as f64) / (cfg.fsi_ramp_steps as f64)
                } else {
                    1.0
                };
                let fz_net = (force[2] - fz_tare_eff) * ramp;
                let my_net = (moment[1] - my_tare_eff) * ramp;

                let az_raw = fz_net / mass_kg;
                az_f = gamma * az_raw + (1.0 - gamma) * az_f;
                let vz_new = vz + dt * az_f;
                cg[2] += 0.5 * dt * (vz + vz_new);
                vz = vz_new;
                let z_lim = (0.45f64).max(1.5 * t_est);
                if cg[2] - cfg.cg0[2] > z_lim {
                    cg[2] = cfg.cg0[2] + z_lim;
                    if vz > 0.0 {
                        vz = 0.0;
                    }
                } else if cg[2] - cfg.cg0[2] < -z_lim {
                    cg[2] = cfg.cg0[2] - z_lim;
                    if vz < 0.0 {
                        vz = 0.0;
                    }
                }

                let ay_raw = my_net / i_yy;
                ay_f = gamma * ay_raw + (1.0 - gamma) * ay_f;
                let wy_new = wy + dt * ay_f;
                pitch_rad += 0.5 * dt * (wy + wy_new);
                wy = wy_new;
                if pitch_rad > 0.65 {
                    pitch_rad = 0.65;
                    if wy > 0.0 {
                        wy = 0.0;
                    }
                } else if pitch_rad < -0.65 {
                    pitch_rad = -0.65;
                    if wy < 0.0 {
                        wy = 0.0;
                    }
                }

                let want_this_frame =
                    (frame_every > 0 && (step_idx % frame_every == 0 || step_idx == n_steps))
                        || (step_idx == n_steps && capture_field);
                if want_this_frame {
                    let sync_cfg = make_sk_cfg(
                        cfg.u_inf,
                        cfg.wave.amp_m,
                        t_next,
                        cg,
                        pitch_rad,
                        vz,
                        wy,
                    );
                    grid = kernels
                        .sk0_sdf_stretched_two_level_hull(
                            &grid, &pool_b, &slots_b, &coarse_b, bdims, bgeom, demi, sync_cfg,
                        )
                        .map_err(|e| e.to_string())?;
                    sliced_for_step = step_idx + 1;
                }
            }

            // Note: stretched kernels do not ship a dedicated per-cell CFL/clip reduction yet;
            // `est_co` uses the convective + heave velocity estimate while clip counters stay 0.
            let est_co = (cfg.u_inf.abs() + vz.abs()) * dt / min_dx.min(min_dz).max(1.0e-6);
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
                max_u_water_mps: cfg.u_inf.abs(),
                vel_clip_hits: 0.0,
                vof_clip_hits: 0.0,
                heave_m,
                pitch_deg,
            };
            rows.push(vec![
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
            ]);

            if frame_every > 0 && (step_idx % frame_every == 0 || step_idx == n_steps) {
                let (vf, wf) = extract_snapshot(&grid)?;
                if step_idx == n_steps {
                    final_fields = Some((vf.clone(), wf.clone()));
                }
                on_frame(WaveTankFrameSnapshot {
                    step: step_idx,
                    t_s: t_next,
                    cg,
                    pitch_rad,
                    heave_m,
                    fx_n: force[0],
                    fz_n: force[2],
                    my_nm: moment[1],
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
        summary.insert("hybrid".into(), if cfg.use_hybrid { 1.0 } else { 0.0 });
        summary.insert("warm_started".into(), if warm_start.is_some() { 1.0 } else { 0.0 });

        let table = TableArtifact {
            title: if cfg.use_hybrid {
                "Seakeeping Stage-2 Stretched Hybrid Wave Tank History".to_string()
            } else {
                "Seakeeping Stretched Wave Tank History".to_string()
            },
            columns: vec![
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
            ],
            units: vec![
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
            ],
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
    cells: &[sk::Tuple2_22],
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
        let mut cells = vec![sk::Tuple2_22::default(); n];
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
                    cells[k]._1._1._1.re = alpha;
                    cells[k]._1._1._2 = bc;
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
}
