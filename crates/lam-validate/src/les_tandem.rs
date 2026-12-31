//! Native Rust Phase 2 Hydrofoil Tip-Vortex & Tandem Aft-Stabilizer Wake Benchmark
//! (`lam_les/les.lay`, `les_tandem` suite, replacing `scripts/run_les_tandem_wake.py`).
//!
//! 1. `speed_benchmark_221k`: `96x48x48 = 221,184`-cell `Re = 10^6`, `alpha = 14 deg`
//!    NACA-4415 hydrofoil + NACA-0012 T-strut (`1,800` steps) with Vreman-LES & WALE-LES
//!    plus 25-step C99 vs Metal parity.
//! 2. `wake_evolution_332k`: `144x48x48 = 331,776`-cell `Re = 10^5`, `alpha = 8 deg`
//!    NACA-4415 cruising foil (`2,000` spin-up + `24x25` avg steps), 2D Q-criterion
//!    port/starboard tip-vortex tracking across `x - x_TE in [0.25..4.00 C]` vs Chine
//!    potential-flow horseshoe wake reference.
//! 3. `tandem_stabilizer_3C`: isolated vs tandem NACA-0012 aft stabilizer
//!    (`x_stab - x_TE = 3.0 C`, `b_stab = 0.65 b`, `alpha_stab = +6 deg`) measuring
//!    time-averaged main-on-aft downwash lift interference.

use std::f64::consts::PI;
use std::time::Instant;

use lam_cfd::les::{D3Q19Populations, LesSgsModel, LesSolver, pack_les_ctx};
use lam_cfd::les_gen as lg;
use lam_rt::{Backend, Buffer, Runtime};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, max_or_nan, round_dp};

const U_INF: f64 = 0.085;
const CHORD: f64 = 22.0;
const RE_FOIL: f64 = 1.0e6;
const NU0: f64 = (U_INF * CHORD) / RE_FOIL;
const FOIL_X_QC: f64 = 23.0;
const FOIL_Z_QC: f64 = 23.5;
const FOIL_Y_MIN: f64 = 9.0;
const FOIL_Y_MAX: f64 = 38.0;
const STRUT_Y_MID: f64 = 23.5;
const STRUT_CHORD: f64 = 13.0;

const SPEED_SPONGE_RATE: f64 = 0.28;
const WAKE_SPONGE_RATE: f64 = 0.08;
const MIN_RESOLVED_CORE_CELLS: f64 = 2.0;

const WAKE_SPINUP_STEPS: usize = 2000;
const WAKE_AVG_SAMPLES: usize = 24;
const WAKE_AVG_INTERVAL: usize = 25;

const D3Q19_LINKS: [(usize, usize, (isize, isize, isize)); 18] = [
    (1, 2, (1, 0, 0)),
    (2, 1, (-1, 0, 0)),
    (3, 4, (0, 1, 0)),
    (4, 3, (0, -1, 0)),
    (5, 6, (0, 0, 1)),
    (6, 5, (0, 0, -1)),
    (7, 8, (1, 1, 0)),
    (8, 7, (-1, -1, 0)),
    (9, 10, (1, -1, 0)),
    (10, 9, (-1, 1, 0)),
    (11, 12, (1, 0, 1)),
    (12, 11, (-1, 0, -1)),
    (13, 14, (1, 0, -1)),
    (14, 13, (-1, 0, 1)),
    (15, 16, (0, 1, 1)),
    (16, 15, (0, -1, -1)),
    (17, 18, (0, 1, -1)),
    (18, 17, (0, -1, 1)),
];

fn foil_signed_dist(x: f64, y: f64, z: f64) -> f64 {
    let alpha_rad = 14.0_f64.to_radians();
    let (sin_a, cos_a) = alpha_rad.sin_cos();
    let dx = x - FOIL_X_QC;
    let dz = z - FOIL_Z_QC;
    let xi = dx * cos_a - dz * sin_a + 0.25 * CHORD;
    let zeta = dx * sin_a + dz * cos_a;
    let c = (xi / CHORD).clamp(0.0, 1.0);
    let (m_cam, p_cam, t_max) = (0.04_f64, 0.4_f64, 0.16_f64);
    let zc = if c < p_cam {
        m_cam / (p_cam * p_cam) * (2.0 * p_cam * c - c * c)
    } else {
        m_cam / ((1.0 - p_cam).powi(2)) * ((1.0 - 2.0 * p_cam) + 2.0 * p_cam * c - c * c)
    };
    let yt = 5.0
        * t_max
        * (0.2969 * c.max(0.0).sqrt() - 0.1260 * c - 0.3516 * c * c + 0.2843 * c.powi(3)
            - 0.1015 * c.powi(4));
    let half_t = (yt * CHORD).max(0.55 * (PI * c).sin());
    let d_xi = if xi < 0.0 {
        -xi
    } else if xi > CHORD {
        xi - CHORD
    } else {
        0.0
    };
    let d_zeta = (zeta - zc * CHORD).abs() - half_t;
    let d_span = if y < FOIL_Y_MIN {
        FOIL_Y_MIN - y
    } else if y > FOIL_Y_MAX {
        y - FOIL_Y_MAX
    } else {
        0.0
    };
    let dist_foil = if d_xi <= 0.0 && d_zeta <= 0.0 && d_span <= 0.0 {
        d_xi.max(d_zeta).max(d_span)
    } else {
        (d_xi.max(0.0).powi(2) + d_zeta.max(0.0).powi(2) + d_span.max(0.0).powi(2)).sqrt()
    };

    let s_xi = (x - (FOIL_X_QC - 1.5)) + 0.25 * STRUT_CHORD;
    let sc = (s_xi / STRUT_CHORD).clamp(0.0, 1.0);
    let s_yt = 5.0
        * 0.15
        * (0.2969 * sc.max(0.0).sqrt() - 0.1260 * sc - 0.3516 * sc * sc + 0.2843 * sc.powi(3)
            - 0.1015 * sc.powi(4));
    let s_half_w = (s_yt * STRUT_CHORD).max(0.45 * (PI * sc).sin());
    let ds_x = if s_xi < 0.0 {
        -s_xi
    } else if s_xi > STRUT_CHORD {
        s_xi - STRUT_CHORD
    } else {
        0.0
    };
    let ds_y = (y - STRUT_Y_MID).abs() - s_half_w;
    let ds_z = if z < FOIL_Z_QC { FOIL_Z_QC - z } else { 0.0 };
    let dist_strut = if ds_x <= 0.0 && ds_y <= 0.0 && ds_z <= 0.0 {
        ds_x.max(ds_y).max(ds_z)
    } else {
        (ds_x.max(0.0).powi(2) + ds_y.max(0.0).powi(2) + ds_z.max(0.0).powi(2)).sqrt()
    };
    dist_foil.min(dist_strut)
}

#[allow(clippy::too_many_arguments)]
fn naca_cambered_sdf(
    x: f64,
    y: f64,
    z: f64,
    x_qc: f64,
    z_qc: f64,
    y_min: f64,
    y_max: f64,
    chord: f64,
    alpha_deg: f64,
    m_cam: f64,
    p_cam: f64,
    t_max: f64,
    min_half_t: f64,
) -> f64 {
    let (sa, ca) = alpha_deg.to_radians().sin_cos();
    let dx = x - x_qc;
    let dz = z - z_qc;
    let xi = dx * ca - dz * sa + 0.25 * chord;
    let zeta = dx * sa + dz * ca;
    let c = (xi / chord).clamp(0.0, 1.0);
    let zc = if m_cam > 0.0 {
        if c < p_cam {
            (m_cam / (p_cam * p_cam)) * (2.0 * p_cam * c - c * c)
        } else {
            (m_cam / ((1.0 - p_cam).powi(2))) * ((1.0 - 2.0 * p_cam) + 2.0 * p_cam * c - c * c)
        }
    } else {
        0.0
    };
    let yt = 5.0
        * t_max
        * (0.2969 * c.max(0.0).sqrt() - 0.1260 * c - 0.3516 * c * c + 0.2843 * c.powi(3)
            - 0.1015 * c.powi(4));
    let half_t = (yt * chord).max(min_half_t * (PI * c).sin());
    let d_xi = if xi < 0.0 {
        -xi
    } else if xi > chord {
        xi - chord
    } else {
        0.0
    };
    let d_zeta = (zeta - zc * chord).abs() - half_t;
    let d_span = if y < y_min {
        y_min - y
    } else if y > y_max {
        y - y_max
    } else {
        0.0
    };
    if d_xi <= 0.0 && d_zeta <= 0.0 && d_span <= 0.0 {
        d_xi.max(d_zeta).max(d_span)
    } else {
        (d_xi.max(0.0).powi(2) + d_zeta.max(0.0).powi(2) + d_span.max(0.0).powi(2)).sqrt()
    }
}

fn make_cell(ux: f64, uy: f64, uz: f64) -> lg::Tuple2 {
    lg::Tuple2 {
        _1: D3Q19Populations::equilibrium(1.0, [ux, uy, uz]).to_raw(),
        _2: lg::Tuple2_4 {
            _1: lg::Vec3 {
                x: ux as f32,
                y: uy as f32,
                z: uz as f32,
            },
            _2: 0.0,
        },
    }
}

fn max_state_diff(a: &[lg::Tuple2], b: &[lg::Tuple2]) -> f64 {
    let mut d = 0.0_f64;
    for (ca, cb) in a.iter().zip(b.iter()) {
        let fa = D3Q19Populations::from_raw(ca._1).f;
        let fb = D3Q19Populations::from_raw(cb._1).f;
        for i in 0..19 {
            d = max_or_nan(d, (fa[i] - fb[i]).abs());
        }
        d = max_or_nan(d, (ca._2._1.x as f64 - cb._2._1.x as f64).abs());
        d = max_or_nan(d, (ca._2._1.y as f64 - cb._2._1.y as f64).abs());
        d = max_or_nan(d, (ca._2._1.z as f64 - cb._2._1.z as f64).abs());
        d = max_or_nan(d, (ca._2._2 as f64 - cb._2._2 as f64).abs());
    }
    d
}

fn wrap_idx(
    ix: usize,
    iy: usize,
    iz: usize,
    dx: isize,
    dy: isize,
    dz: isize,
    dims: [usize; 3],
) -> usize {
    let [nx, ny, nz] = dims;
    let x = ((ix as isize + dx).rem_euclid(nx as isize)) as usize;
    let y = ((iy as isize + dy).rem_euclid(ny as isize)) as usize;
    let z = ((iz as isize + dz).rem_euclid(nz as isize)) as usize;
    (x * ny + y) * nz + z
}

fn momentum_exchange_forces(
    cells: &[lg::Tuple2],
    dims: [usize; 3],
    body_id: &[i8],
    target_body: i8,
) -> [f64; 3] {
    let [nx, ny, nz] = dims;
    let mut fx = 0.0_f64;
    let mut fy = 0.0_f64;
    let mut fz = 0.0_f64;
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let idx = (ix * ny + iy) * nz + iz;
                if body_id[idx] != 0 {
                    continue;
                }
                let f_here = D3Q19Populations::from_raw(cells[idx]._1).f;
                for &(pi, oi, (cx, cy, cz)) in &D3Q19_LINKS {
                    let nidx = wrap_idx(ix, iy, iz, cx, cy, cz, dims);
                    if body_id[nidx] == target_body {
                        let f_nbr = D3Q19Populations::from_raw(cells[nidx]._1).f;
                        let imp = f_here[pi] + f_nbr[oi];
                        fx += (cx as f64) * imp;
                        fy += (cy as f64) * imp;
                        fz += (cz as f64) * imp;
                    }
                }
            }
        }
    }
    [fx, fy, fz]
}

fn decode_and_accumulate(
    cells: &[lg::Tuple2],
    ux_acc: &mut [f64],
    uy_acc: &mut [f64],
    uz_acc: &mut [f64],
    nut_acc: &mut [f64],
) -> bool {
    let mut all_finite = true;
    for (idx, c) in cells.iter().enumerate() {
        let f = D3Q19Populations::from_raw(c._1).f;
        let rho_raw: f64 = f.iter().sum();
        let rho = rho_raw.max(1.0e-12);
        let vx = ((f[1] - f[2]) + (f[7] - f[8] + f[9] - f[10]) + (f[11] - f[12] + f[13] - f[14]))
            / rho;
        let vy = ((f[3] - f[4]) + (f[7] - f[8] - f[9] + f[10]) + (f[15] - f[16] + f[17] - f[18]))
            / rho;
        let vz = ((f[5] - f[6]) + (f[11] - f[12] - f[13] + f[14]) + (f[15] - f[16] - f[17] + f[18]))
            / rho;
        let nt_raw = c._2._2 as f64;
        if !rho_raw.is_finite()
            || !vx.is_finite()
            || !vy.is_finite()
            || !vz.is_finite()
            || !nt_raw.is_finite()
        {
            all_finite = false;
        }
        let nt = if nt_raw.is_nan() {
            f64::NAN
        } else {
            nt_raw.max(0.0)
        };
        ux_acc[idx] += vx;
        uy_acc[idx] += vy;
        uz_acc[idx] += vz;
        nut_acc[idx] += nt;
    }
    all_finite
}

fn chine_horseshoe_downwash_deg(dx_over_c: f64, gamma_over_uc: f64, span_b: f64, chord: f64) -> f64 {
    let dx = dx_over_c * chord;
    let t = ((dx - 0.8 * chord) / (1.8 * chord)).clamp(0.0, 1.0);
    let w_dn = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let r_core = (0.01 * (1.0 - w_dn) + 0.10 * w_dn) * chord;
    let gamma = gamma_over_uc * U_INF * chord;
    let half_b = 0.5 * span_b;
    let n_y = 33usize;
    let mut wz_sum = 0.0_f64;
    for i in 0..n_y {
        let y = -0.32 * span_b + (0.64 * span_b) * (i as f64) / ((n_y - 1) as f64);
        let dx_b = dx + 0.75 * chord;
        let dy1 = y + half_b;
        let dy2 = half_b - y;
        let rc2 = r_core * r_core;
        let ax1 = 0.5 * (1.0 + dx / (dx * dx + dy1 * dy1 + rc2).sqrt());
        let ax2 = 0.5 * (1.0 + dx / (dx * dx + dy2 * dy2 + rc2).sqrt());
        let wz_trail = -(gamma / (2.0 * PI))
            * ((dy1 / (dy1 * dy1 + rc2)) * ax1 + (dy2 / (dy2 * dy2 + rc2)) * ax2);
        let r1 = (dx_b * dx_b + dy1 * dy1 + rc2).sqrt();
        let r2 = (dx_b * dx_b + dy2 * dy2 + rc2).sqrt();
        let wz_bound =
            -(gamma / (4.0 * PI)) * (dx_b / (dx_b * dx_b + rc2)) * (dy1 / r1 + dy2 / r2);
        wz_sum += wz_trail + wz_bound;
    }
    let mean_wz = wz_sum / (n_y as f64);
    (-mean_wz).atan2(U_INF).to_degrees()
}

struct VortexPlaneMeas {
    yc: f64,
    zc: f64,
    omega_pk_norm: f64,
    swirl_pk_norm: f64,
    hit_search_edge: bool,
    rc_lat: f64,
    ut_max: f64,
    hit_lower_bin: bool,
    hit_upper_bin: bool,
    gamma_norm: f64,
    core_nut_ratio: f64,
}

#[allow(clippy::too_many_arguments)]
fn measure_tip_vortex_at_plane(
    wx_p: &[f64],
    swirl_p: &[f64],
    uy_p: &[f64],
    uz_p: &[f64],
    nut_p: &[f64],
    ny: usize,
    nz: usize,
    yc_seed: f64,
    zc_seed: f64,
    search_radius: f64,
    sign: f64,
    y_mid: f64,
    nu0_val: f64,
    r_bins: &[f64],
) -> VortexPlaneMeas {
    let (y_dom_lo, y_dom_hi) = if sign < 0.0 {
        (4.0, y_mid - 2.5)
    } else {
        (y_mid + 2.5, (ny.saturating_sub(5)) as f64)
    };
    let (z_dom_lo, z_dom_hi) = (4.0_f64, (nz.saturating_sub(5)) as f64);
    let sr2 = search_radius * search_radius;

    let mut best_val = -1.0e9_f64;
    let mut iy_pk = 0usize;
    let mut iz_pk = 0usize;
    for iy in 0..ny {
        let yf = iy as f64;
        for iz in 0..nz {
            let zf = iz as f64;
            let idx = iy * nz + iz;
            let sw = if sign * wx_p[idx] > 0.0 {
                swirl_p[idx]
            } else {
                0.0
            };
            let d2 = (yf - yc_seed).powi(2) + (zf - zc_seed).powi(2);
            if yf >= y_dom_lo
                && yf <= y_dom_hi
                && zf >= z_dom_lo
                && zf <= z_dom_hi
                && d2 <= sr2
                && sw > best_val
            {
                best_val = sw;
                iy_pk = iy;
                iz_pk = iz;
            }
        }
    }
    let pk_idx = iy_pk * nz + iz_pk;
    let omega_pk = (sign * wx_p[pk_idx]).max(0.0);
    let swirl_pk = if sign * wx_p[pk_idx] > 0.0 {
        swirl_p[pk_idx].max(0.0)
    } else {
        0.0
    };
    let dist_pk = ((iy_pk as f64 - yc_seed).powi(2) + (iz_pk as f64 - zc_seed).powi(2)).sqrt();
    let on_dom_edge = iy_pk <= (y_dom_lo.ceil() as usize)
        || iy_pk >= (y_dom_hi.floor() as usize)
        || iz_pk <= (z_dom_lo.ceil() as usize)
        || iz_pk >= (z_dom_hi.floor() as usize);
    let mut nbr_max = 0.0_f64;
    for iy in iy_pk.saturating_sub(1)..=(iy_pk + 1).min(ny - 1) {
        for iz in iz_pk.saturating_sub(1)..=(iz_pk + 1).min(nz - 1) {
            let idx = iy * nz + iz;
            let sw = if sign * wx_p[idx] > 0.0 {
                swirl_p[idx]
            } else {
                0.0
            };
            nbr_max = max_or_nan(nbr_max, sw);
        }
    }
    let is_local_max = swirl_pk > 0.0 && swirl_pk >= nbr_max - 1.0e-12;
    let hit_search_edge =
        dist_pk >= (search_radius - 0.35).max(1.5) || on_dom_edge || !is_local_max;

    let mut w2_sum = 0.0_f64;
    let mut wy_sum = 0.0_f64;
    let mut wz_sum = 0.0_f64;
    for iy in iy_pk.saturating_sub(2)..=(iy_pk + 2).min(ny - 1) {
        for iz in iz_pk.saturating_sub(2)..=(iz_pk + 2).min(nz - 1) {
            let idx = iy * nz + iz;
            let sw = if sign * wx_p[idx] > 0.0 {
                swirl_p[idx]
            } else {
                0.0
            };
            if sw > 0.0 {
                let w2 = sw * sw;
                w2_sum += w2;
                wy_sum += w2 * (iy as f64);
                wz_sum += w2 * (iz as f64);
            }
        }
    }
    let (yc, zc) = if w2_sum > 1.0e-19 {
        (wy_sum / w2_sum, wz_sum / w2_sum)
    } else {
        (iy_pk as f64, iz_pk as f64)
    };

    let in_half = |yf: f64| -> bool {
        if sign < 0.0 {
            yf >= 2.0 && yf <= y_mid - 1.0
        } else {
            yf >= y_mid + 1.0 && yf <= (ny - 3) as f64
        }
    };
    let mut ut_prof = Vec::new();
    for &rb in r_bins {
        let mut s_ut = 0.0_f64;
        let mut cnt = 0usize;
        for iy in 0..ny {
            let yf = iy as f64;
            if !in_half(yf) {
                continue;
            }
            for iz in 3..nz.saturating_sub(3) {
                let zf = iz as f64;
                let dy = yf - yc;
                let dz = zf - zc;
                let r = dy.hypot(dz);
                if r >= rb - 0.5 && r < rb + 0.5 && r > 1.0e-6 {
                    let idx = iy * nz + iz;
                    let ut = sign * (-uy_p[idx] * (dz / r) + uz_p[idx] * (dy / r));
                    s_ut += ut;
                    cnt += 1;
                }
            }
        }
        if cnt >= 4 {
            ut_prof.push((rb, (s_ut / (cnt as f64)).max(0.0)));
        }
    }
    let (rc_lat, ut_max, hit_lower_bin, hit_upper_bin) = if !ut_prof.is_empty() {
        let mut idx_best = 0usize;
        for (i, &(_, u)) in ut_prof.iter().enumerate() {
            if u > ut_prof[idx_best].1 {
                idx_best = i;
            }
        }
        (
            ut_prof[idx_best].0,
            ut_prof[idx_best].1,
            idx_best == 0,
            idx_best + 1 == ut_prof.len(),
        )
    } else {
        (MIN_RESOLVED_CORE_CELLS, 0.0, true, false)
    };

    let mut gamma_sum = 0.0_f64;
    let mut nut_sum = 0.0_f64;
    let mut nut_cnt = 0usize;
    let core_r = MIN_RESOLVED_CORE_CELLS.max(rc_lat);
    for iy in 0..ny {
        let yf = iy as f64;
        for iz in 0..nz {
            let zf = iz as f64;
            let r = (yf - yc).hypot(zf - zc);
            let idx = iy * nz + iz;
            if r <= 7.5 && in_half(yf) && zf >= 3.0 && zf <= (nz - 4) as f64 {
                let swx = sign * wx_p[idx];
                if swx > 0.0 {
                    gamma_sum += swx;
                }
            }
            if r <= core_r {
                nut_sum += nut_p[idx];
                nut_cnt += 1;
            }
        }
    }
    let gamma_norm = gamma_sum / (U_INF * CHORD);
    let core_nut_ratio = if nut_cnt > 0 {
        (nut_sum / (nut_cnt as f64)) / nu0_val
    } else {
        0.0
    };

    VortexPlaneMeas {
        yc,
        zc,
        omega_pk_norm: omega_pk * CHORD / U_INF,
        swirl_pk_norm: swirl_pk * CHORD / U_INF,
        hit_search_edge,
        rc_lat,
        ut_max,
        hit_lower_bin,
        hit_upper_bin,
        gamma_norm,
        core_nut_ratio,
    }
}

fn analyze_wake_stations(
    ux: &[f64],
    uy: &[f64],
    uz: &[f64],
    nu_t: &[f64],
    dims: [usize; 3],
    nu0_val: f64,
) -> (Vec<Value>, Value) {
    let [nx, ny, nz] = dims;
    let a_rad = 8.0_f64.to_radians();
    let x_te = 21.0 + 0.75 * CHORD * a_rad.cos();
    let z_te = 24.0 - 0.75 * CHORD * a_rad.sin();
    let y_mid = 23.5_f64;
    let b_span = 27.0_f64;

    let mut target_ixs: Vec<(usize, f64)> = [0.25, 0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00]
        .iter()
        .map(|&m| {
            let ix_t = ((x_te + m * CHORD).round() as usize)
                .max(40)
                .min(nx.saturating_sub(11));
            (ix_t, m)
        })
        .collect();
    target_ixs.sort_by_key(|&(ix, _)| ix);
    target_ixs.dedup_by_key(|x| x.0);

    let r_bins: Vec<f64> = (0..52)
        .map(|i| 0.75 + (13.5 - 0.75) * (i as f64) / 51.0)
        .collect();
    let min_resolved_over_c = MIN_RESOLVED_CORE_CELLS / CHORD;

    let ix_min = target_ixs.first().unwrap().0;
    let ix_max = target_ixs.last().unwrap().0;
    let (mut yc_port, mut zc_port) = (10.5_f64, z_te);
    let (mut yc_stbd, mut zc_stbd) = (2.0 * y_mid - 10.5, z_te);
    let mut gamma_ref_near: Option<f64> = None;

    let mut stations = Vec::new();
    let mut wx_p = vec![0.0_f64; ny * nz];
    let mut sw_p = vec![0.0_f64; ny * nz];
    let mut uy_p = vec![0.0_f64; ny * nz];
    let mut uz_p = vec![0.0_f64; ny * nz];
    let mut nt_p = vec![0.0_f64; ny * nz];

    for ix in ix_min..=ix_max {
        for iy in 0..ny {
            let yp = (iy + 1) % ny;
            let ym = (iy + ny - 1) % ny;
            for iz in 0..nz {
                let zp = (iz + 1) % nz;
                let zm = (iz + nz - 1) % nz;
                let idx = (ix * ny + iy) * nz + iz;
                let p_idx = iy * nz + iz;
                let duy_dy = 0.5 * (uy[(ix * ny + yp) * nz + iz] - uy[(ix * ny + ym) * nz + iz]);
                let duz_dy = 0.5 * (uz[(ix * ny + yp) * nz + iz] - uz[(ix * ny + ym) * nz + iz]);
                let duy_dz = 0.5 * (uy[(ix * ny + iy) * nz + zp] - uy[(ix * ny + iy) * nz + zm]);
                let duz_dz = 0.5 * (uz[(ix * ny + iy) * nz + zp] - uz[(ix * ny + iy) * nz + zm]);
                let wx = duz_dy - duy_dz;
                let sh = duz_dy + duy_dz;
                let q_yz = 0.25 * (wx * wx - 2.0 * (duy_dy * duy_dy + duz_dz * duz_dz) - sh * sh);
                wx_p[p_idx] = wx;
                sw_p[p_idx] = (4.0 * q_yz).max(0.0).sqrt();
                uy_p[p_idx] = uy[idx];
                uz_p[p_idx] = uz[idx];
                nt_p[p_idx] = nu_t[idx];
            }
        }
        let s_rad = if ix == ix_min { 3.5 } else { 2.6 };
        let port = measure_tip_vortex_at_plane(
            &wx_p, &sw_p, &uy_p, &uz_p, &nt_p, ny, nz, yc_port, zc_port, s_rad, -1.0, y_mid,
            nu0_val, &r_bins,
        );
        let stbd = measure_tip_vortex_at_plane(
            &wx_p, &sw_p, &uy_p, &uz_p, &nt_p, ny, nz, yc_stbd, zc_stbd, s_rad, 1.0, y_mid,
            nu0_val, &r_bins,
        );
        if !port.hit_search_edge && port.swirl_pk_norm >= 0.35 {
            yc_port = port.yc;
            zc_port = port.zc;
        }
        if !stbd.hit_search_edge && stbd.swirl_pk_norm >= 0.35 {
            yc_stbd = stbd.yc;
            zc_stbd = stbd.zc;
        }
        let Some(&(_, xc_mult)) = target_ixs.iter().find(|&&(t_ix, _)| t_ix == ix) else {
            continue;
        };
        let dx_c = (ix as f64 - x_te) / CHORD;
        let span_port = 2.0 * (y_mid - port.yc).abs() / b_span;
        let span_stbd = 2.0 * (stbd.yc - y_mid).abs() / b_span;
        let span_asym = (span_port - span_stbd).abs();
        let gamma_avg = 0.5 * (port.gamma_norm + stbd.gamma_norm);
        if xc_mult <= 0.55 && gamma_avg > 0.01 {
            gamma_ref_near = Some(gamma_ref_near.map_or(gamma_avg, |g| g.max(gamma_avg)));
        }

        let mut reject_reasons: Vec<&'static str> = Vec::new();
        if port.hit_search_edge || stbd.hit_search_edge {
            reject_reasons.push("hit_search_edge_or_non_local_max");
        }
        if port.swirl_pk_norm.min(stbd.swirl_pk_norm) < 0.35 {
            reject_reasons.push("low_swirling_strength");
        }
        if port.omega_pk_norm.min(stbd.omega_pk_norm) < 0.50 {
            reject_reasons.push("low_peak_vorticity");
        }
        if let Some(gr) = gamma_ref_near
            && gamma_avg < 0.35 * gr
        {
            reject_reasons.push("circulation_drop_below_35pct_near_wake");
        }
        if span_asym > 0.12 {
            reject_reasons.push("port_starboard_asymmetry");
        }
        let vortex_tracked = reject_reasons.is_empty();
        let rc_cells_mean = 0.5 * (port.rc_lat + stbd.rc_lat);
        let hit_lower = port.hit_lower_bin || stbd.hit_lower_bin;
        let hit_upper = port.hit_upper_bin || stbd.hit_upper_bin;
        let sub_2cell = rc_cells_mean < MIN_RESOLVED_CORE_CELLS;
        let grid_resolved = vortex_tracked && !sub_2cell && !hit_lower && !hit_upper;
        let reported_rc_over_c = rc_cells_mean.max(MIN_RESOLVED_CORE_CELLS) / CHORD;

        let (mut sum_ux, mut sum_uz, mut sum_q, mut cnt_s) = (0.0_f64, 0.0_f64, 0.0_f64, 0usize);
        for iy in 15..=32.min(ny - 1) {
            for iz in 21..=24.min(nz - 1) {
                let idx = (ix * ny + iy) * nz + iz;
                sum_ux += ux[idx];
                sum_uz += uz[idx];
                sum_q += ux[idx] * ux[idx] + uz[idx] * uz[idx];
                cnt_s += 1;
            }
        }
        let mean_ux = sum_ux / (cnt_s.max(1) as f64);
        let mean_uz = sum_uz / (cnt_s.max(1) as f64);
        let downwash_deg = (-mean_uz).atan2(mean_ux.max(1.0e-8)).to_degrees();
        let eta_q = (sum_q / (cnt_s.max(1) as f64)) / (U_INF * U_INF);

        stations.push(json!({
            "x_minus_xTE_over_C": round_dp(dx_c, 3),
            "ix": ix,
            "vortex_tracked": vortex_tracked,
            "reject_reasons": reject_reasons,
            "vortex_y_span_frac": round_dp(0.5 * (span_port + span_stbd), 4),
            "port_starboard_span_asym": round_dp(span_asym, 4),
            "vortex_dz_over_C": round_dp((0.5 * (port.zc + stbd.zc) - z_te) / CHORD, 4),
            "raw_core_radius_cells": round_dp(rc_cells_mean, 3),
            "raw_core_radius_over_C": round_dp(rc_cells_mean / CHORD, 4),
            "core_radius_over_C": round_dp(reported_rc_over_c, 4),
            "core_grid_resolved": grid_resolved,
            "core_sub_2cell_floor": sub_2cell,
            "core_hit_lower_bin": hit_lower,
            "core_hit_upper_bin": hit_upper,
            "min_resolved_core_over_C": round_dp(min_resolved_over_c, 4),
            "peak_swirl_over_Uinf": round_dp(0.5 * (port.ut_max + stbd.ut_max) / U_INF, 4),
            "peak_omega_x_norm": round_dp(0.5 * (port.omega_pk_norm + stbd.omega_pk_norm), 3),
            "peak_swirl_strength_norm": round_dp(0.5 * (port.swirl_pk_norm + stbd.swirl_pk_norm), 3),
            "gamma_over_UinfC": round_dp(gamma_avg, 4),
            "core_nut_over_nu0": round_dp(0.5 * (port.core_nut_ratio + stbd.core_nut_ratio), 1),
            "stab_downwash_deg": round_dp(downwash_deg, 3),
            "stab_dyn_press_eta_q": round_dp(eta_q, 4),
        }));
    }

    let aft_cands: Vec<&Value> = stations
        .iter()
        .filter(|s| {
            let x = s["x_minus_xTE_over_C"].as_f64().unwrap_or(0.0);
            (1.90..=3.60).contains(&x)
        })
        .collect();
    let aft_tracked: Vec<&Value> = aft_cands
        .iter()
        .copied()
        .filter(|s| s["vortex_tracked"].as_bool() == Some(true))
        .collect();
    let use_st = if aft_tracked.is_empty() {
        &aft_cands
    } else {
        &aft_tracked
    };
    let mean_min_max = |vs: &[f64]| -> (f64, f64, f64) {
        if vs.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let mn = vs.iter().sum::<f64>() / (vs.len() as f64);
        let lo = vs.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = vs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (mn, lo, hi)
    };
    let col = |slice: &[&Value], key: &str| -> Vec<f64> {
        slice.iter().filter_map(|s| s[key].as_f64()).collect()
    };
    let spans = col(use_st, "vortex_y_span_frac");
    let dws = col(&aft_cands, "stab_downwash_deg");
    let etas = col(&aft_cands, "stab_dyn_press_eta_q");
    let nuts = col(use_st, "core_nut_over_nu0");
    let raw_cells = col(use_st, "raw_core_radius_cells");
    let rep_rcs = col(use_st, "core_radius_over_C");
    let (sp_m, sp_lo, sp_hi) = mean_min_max(&spans);
    let (dw_m, dw_lo, dw_hi) = mean_min_max(&dws);
    let dw_std = if dws.is_empty() {
        0.0
    } else {
        (dws.iter().map(|v| (v - dw_m).powi(2)).sum::<f64>() / (dws.len() as f64)).sqrt()
    };
    let (et_m, et_lo, et_hi) = mean_min_max(&etas);
    let (nu_m, nu_lo, nu_hi) = mean_min_max(&nuts);
    let (_, rc_lo, rc_hi) = mean_min_max(&raw_cells);
    let (_, rr_lo, rr_hi) = mean_min_max(&rep_rcs);

    let summary = json!({
        "x_over_C_window": [2.0, 3.5],
        "n_stations_in_window": aft_cands.len(),
        "n_vortex_tracked": aft_tracked.len(),
        "span_frac_mean": round_dp(sp_m, 4),
        "span_frac_range": [round_dp(sp_lo, 4), round_dp(sp_hi, 4)],
        "raw_core_radius_cells_range": [round_dp(rc_lo, 3), round_dp(rc_hi, 3)],
        "reported_core_radius_over_C_range": [round_dp(rr_lo, 4), round_dp(rr_hi, 4)],
        "any_core_sub_2cell_floor": use_st.iter().any(|s| s["core_sub_2cell_floor"].as_bool() == Some(true)),
        "any_core_hit_upper_bin": use_st.iter().any(|s| s["core_hit_upper_bin"].as_bool() == Some(true)),
        "core_nut_over_nu0_mean": round_dp(nu_m, 1),
        "core_nut_over_nu0_range": [round_dp(nu_lo, 1), round_dp(nu_hi, 1)],
        "stab_downwash_deg_mean": round_dp(dw_m, 3),
        "stab_downwash_deg_std": round_dp(dw_std, 3),
        "stab_downwash_deg_range": [round_dp(dw_lo, 3), round_dp(dw_hi, 3)],
        "stab_eta_q_mean": round_dp(et_m, 4),
        "stab_eta_q_range": [round_dp(et_lo, 4), round_dp(et_hi, 4)],
    });
    (stations, summary)
}

fn build_wake_domain(
    dims: [usize; 3],
    include_main: bool,
    include_stab: bool,
    alpha_main_deg: f64,
    alpha_stab_deg: f64,
) -> (Vec<lg::Tuple2>, Vec<i32>, Vec<i8>) {
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let mut cells = Vec::with_capacity(n_cells);
    let mut bc = Vec::with_capacity(n_cells);
    let mut body_id = vec![0i8; n_cells];
    let solid_cell = make_cell(0.0, 0.0, 0.0);

    for ix in 0..nx {
        let x = ix as f64;
        for iy in 0..ny {
            let y = iy as f64;
            for iz in 0..nz {
                let z = iz as f64;
                let idx = (ix * ny + iy) * nz + iz;
                let d_main = if include_main {
                    naca_cambered_sdf(
                        x, y, z, 21.0, 24.0, 10.0, 37.0, CHORD, alpha_main_deg, 0.04, 0.4, 0.15,
                        0.55,
                    )
                } else {
                    1.0e6
                };
                let d_stab = if include_stab {
                    naca_cambered_sdf(
                        x, y, z, 103.5, 23.0, 14.7, 32.3, 12.0, alpha_stab_deg, 0.0, 0.4, 0.12,
                        0.50,
                    )
                } else {
                    1.0e6
                };
                let sd = d_main.min(d_stab);
                if sd <= 0.0 {
                    bc.push(1);
                    cells.push(solid_cell);
                    body_id[idx] = if d_main <= d_stab { 1 } else { 2 };
                } else {
                    let is_sp = ix <= 3 || ix >= nx - 10 || iz <= 2 || iz >= nz - 3;
                    bc.push(if is_sp { 2 } else { 0 });
                    let damp = 1.0 - (-sd / 1.6).exp();
                    cells.push(make_cell(U_INF * damp, 0.0, 0.0));
                }
            }
        }
    }
    (cells, bc, body_id)
}

struct WakeAvgOut {
    total_steps: usize,
    step_ms: f64,
    ux_mean: Vec<f64>,
    uy_mean: Vec<f64>,
    uz_mean: Vec<f64>,
    nut_mean: Vec<f64>,
    force_stats: Vec<(i8, [f64; 3], [f64; 3])>,
    all_finite: bool,
}

#[allow(clippy::too_many_arguments)]
fn run_time_averaged_wake(
    solver: &LesSolver,
    dims: [usize; 3],
    spinup: usize,
    avg_samples: usize,
    avg_interval: usize,
    init_cells: &[lg::Tuple2],
    bc: &[i32],
    body_id: &[i8],
    tracked_bodies: &[i8],
    sgs: LesSgsModel,
    nu0_val: f64,
    sp_rate: f64,
) -> Result<WakeAvgOut, String> {
    let rt = solver.runtime();
    let n_cells = dims[0] * dims[1] * dims[2];
    let bc_b = rt.buffer_from_slice(bc).map_err(|e| e.to_string())?;
    let ctx = pack_les_ctx(dims, nu0_val, 0.98, sgs, [U_INF, 0.0, 0.0], sp_rate);

    let mut state = rt
        .buffer_from_slice(init_cells)
        .map_err(|e| e.to_string())?;
    let mut scratch: Buffer<lg::Tuple2> = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    solver.step_vox_n(&mut state, &mut scratch, &bc_b, ctx, spinup)?;
    let mut step_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut ux_acc = vec![0.0_f64; n_cells];
    let mut uy_acc = vec![0.0_f64; n_cells];
    let mut uz_acc = vec![0.0_f64; n_cells];
    let mut nut_acc = vec![0.0_f64; n_cells];
    let mut f_hist: Vec<Vec<[f64; 3]>> = vec![Vec::with_capacity(avg_samples); tracked_bodies.len()];
    let mut all_finite = true;

    for _ in 0..avg_samples {
        let ts = Instant::now();
        solver.step_vox_n(&mut state, &mut scratch, &bc_b, ctx, avg_interval)?;
        step_ms += ts.elapsed().as_secs_f64() * 1000.0;
        let host = state.to_vec();
        all_finite &= decode_and_accumulate(&host, &mut ux_acc, &mut uy_acc, &mut uz_acc, &mut nut_acc);
        for (bi, &tb) in tracked_bodies.iter().enumerate() {
            f_hist[bi].push(momentum_exchange_forces(&host, dims, body_id, tb));
        }
    }

    let inv_n = 1.0 / (avg_samples.max(1) as f64);
    for i in 0..n_cells {
        ux_acc[i] *= inv_n;
        uy_acc[i] *= inv_n;
        uz_acc[i] *= inv_n;
        nut_acc[i] *= inv_n;
    }
    let mut force_stats = Vec::with_capacity(tracked_bodies.len());
    for (bi, &tb) in tracked_bodies.iter().enumerate() {
        let s = &f_hist[bi];
        let mut mean = [0.0_f64; 3];
        for v in s {
            for c in 0..3 {
                mean[c] += v[c] * inv_n;
            }
        }
        let mut std = [0.0_f64; 3];
        for v in s {
            for c in 0..3 {
                std[c] += (v[c] - mean[c]).powi(2) * inv_n;
            }
        }
        for c in 0..3 {
            std[c] = std[c].sqrt();
        }
        force_stats.push((tb, mean, std));
    }

    Ok(WakeAvgOut {
        total_steps: spinup + avg_samples * avg_interval,
        step_ms,
        ux_mean: ux_acc,
        uy_mean: uy_acc,
        uz_mean: uz_acc,
        nut_mean: nut_acc,
        force_stats,
        all_finite,
    })
}

/// Fast CI smoke test exercising `les4_d3q19_les_step`, NACA-4415 foil SDF, Ladd
/// momentum-exchange lift/drag, and Chine horseshoe downwash on a compact `32x16x16` box.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let solver = LesSolver::new(&rt).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();

    let dims = [32usize, 16, 16];
    let [nx, ny, nz] = dims;
    let n_cells = nx * ny * nz;
    let mut cells = Vec::with_capacity(n_cells);
    let mut bc = Vec::with_capacity(n_cells);
    let mut body_id = vec![0i8; n_cells];
    let solid_cell = make_cell(0.0, 0.0, 0.0);
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let idx = (ix * ny + iy) * nz + iz;
                let sd = naca_cambered_sdf(
                    ix as f64, iy as f64, iz as f64, 10.0, 8.0, 3.0, 12.0, 8.0, 8.0, 0.04, 0.4,
                    0.15, 0.55,
                );
                if sd <= 0.0 {
                    bc.push(1);
                    cells.push(solid_cell);
                    body_id[idx] = 1;
                } else {
                    let is_sp = ix <= 2 || ix >= nx - 4 || iz <= 1 || iz >= nz - 2;
                    bc.push(if is_sp { 2 } else { 0 });
                    cells.push(make_cell(U_INF * (1.0 - (-sd / 1.5).exp()), 0.0, 0.0));
                }
            }
        }
    }

    let nu_s = (U_INF * 8.0) / 1.0e4;
    let out = run_time_averaged_wake(
        &solver,
        dims,
        15,
        2,
        5,
        &cells,
        &bc,
        &body_id,
        &[1],
        LesSgsModel::Wale,
        nu_s,
        WAKE_SPONGE_RATE,
    )?;
    let f_mean = out.force_stats[0].1;
    let dw_chine = chine_horseshoe_downwash_deg(3.0, 0.25, 27.0, CHORD);
    let ok = out.all_finite
        && f_mean.iter().all(|v| v.is_finite())
        && f_mean[0] > 0.0
        && dw_chine.is_finite()
        && dw_chine > 0.0;
    let checks = vec![CheckLine::check(
        ok,
        format!(
            "LES tandem smoke (32x16x16, 25 steps): F=({:.4e}, {:.4e}, {:.4e}), Chine eps(3C)={dw_chine:.2} deg",
            f_mean[0], f_mean[1], f_mean[2]
        ),
    )];
    Ok((
        backend_name,
        checks,
        json!({ "suite": "les_tandem_smoke", "force_mean": f_mean, "chine_downwash_deg": dw_chine }),
    ))
}

/// Full Phase 2 hydrofoil tip-vortex & tandem aft-stabilizer wake benchmark (`les_tandem`),
/// emitting `lam_les/tandem_wake_results.json`.
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let sweep_backend = if opts.bench_gpu {
        Backend::Metal
    } else {
        opts.backend
    };
    let rt = Runtime::new(sweep_backend).map_err(|e| e.to_string())?;
    let solver = LesSolver::new(&rt).map_err(|e| e.to_string())?;
    let backend_name = rt.backend().to_string();
    let is_metal = backend_name == "metal";

    let cpu_rt = if opts.bench_gpu {
        Some(Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let cpu_solver = match &cpu_rt {
        Some(rtc) => Some(LesSolver::new(rtc).map_err(|e| e.to_string())?),
        None => None,
    };

    let mut checks = Vec::new();
    let mut root_map = Map::new();

    // =========================================================================
    // Phase 2A: 96x48x48 (221k cells, Re=10^6, alpha=14 deg) Speed & Parity
    // =========================================================================
    let dims_a = [96usize, 48, 48];
    let [nx_a, ny_a, nz_a] = dims_a;
    let n_a = nx_a * ny_a * nz_a;
    let mut cells_a = Vec::with_capacity(n_a);
    let mut bc_a = Vec::with_capacity(n_a);
    let solid_cell = make_cell(0.0, 0.0, 0.0);
    for ix in 0..nx_a {
        for iy in 0..ny_a {
            for iz in 0..nz_a {
                let sd = foil_signed_dist(ix as f64, iy as f64, iz as f64);
                if sd <= 0.0 {
                    bc_a.push(1);
                    cells_a.push(solid_cell);
                } else {
                    let is_sp = ix <= 2 || ix >= nx_a - 4 || iz <= 1 || (iz >= nz_a - 2 && sd > 2.5);
                    bc_a.push(if is_sp { 2 } else { 0 });
                    let damp = 1.0 - (-sd / 1.8).exp();
                    let pert_z = 0.004
                        * U_INF
                        * (-(((ix as f64 - 30.0).powi(2) + (iz as f64 - 25.0).powi(2)) / 36.0)).exp()
                        * (0.3 * iy as f64).sin();
                    cells_a.push(make_cell(U_INF * damp, 0.0, pert_z * damp));
                }
            }
        }
    }
    let bc_a_b = rt.buffer_from_slice(&bc_a).map_err(|e| e.to_string())?;
    let mut scratch_a: Buffer<lg::Tuple2> = rt.alloc_zeroed(n_a).map_err(|e| e.to_string())?;
    let mut speed_map = Map::new();
    for (name, sgs) in [
        ("vreman_les", LesSgsModel::Mixed { c_vreman: 0.07225, c_wale: 0.0 }),
        ("wale_les", LesSgsModel::Wale),
    ] {
        let ctx_a = pack_les_ctx(dims_a, NU0, 0.98, sgs, [U_INF, 0.0, 0.0], SPEED_SPONGE_RATE);
        let (par_diff, c_ms_per_step, c_mlups) = if let Some(sc) = &cpu_solver {
            let rtc = sc.runtime();
            let bc_c = rtc.buffer_from_slice(&bc_a).map_err(|e| e.to_string())?;
            let mut st_c = rtc.buffer_from_slice(&cells_a).map_err(|e| e.to_string())?;
            let mut scr_c: Buffer<lg::Tuple2> = rtc.alloc_zeroed(n_a).map_err(|e| e.to_string())?;
            let tc0 = Instant::now();
            sc.step_vox_n(&mut st_c, &mut scr_c, &bc_c, ctx_a, 25)?;
            let c_ms = tc0.elapsed().as_secs_f64() * 1000.0;
            let mut st_m = rt.buffer_from_slice(&cells_a).map_err(|e| e.to_string())?;
            solver.step_vox_n(&mut st_m, &mut scratch_a, &bc_a_b, ctx_a, 25)?;
            let d25 = max_state_diff(&st_c.to_vec(), &st_m.to_vec());
            let cms = c_ms / 25.0;
            let cml = (25.0 * n_a as f64) / (c_ms * 1000.0).max(1.0e-9);
            (Some(d25), Some(cms), Some(cml))
        } else {
            (None, None, None)
        };

        let mut st = rt.buffer_from_slice(&cells_a).map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        solver.step_vox_n(&mut st, &mut scratch_a, &bc_a_b, ctx_a, 1800)?;
        let run_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let host = st.to_vec();
        let (mut mass, mut px, mut pz, mut nut_sum, mut nut_max, mut n_fl) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0usize);
        let mut all_fin = true;
        for (c, &bcv) in host.iter().zip(bc_a.iter()) {
            if bcv == 1 {
                continue;
            }
            n_fl += 1;
            let f = D3Q19Populations::from_raw(c._1).f;
            let rho_r: f64 = f.iter().sum();
            let rho = rho_r.max(1.0e-12);
            let ux = ((f[1] - f[2]) + (f[7] - f[8] + f[9] - f[10]) + (f[11] - f[12] + f[13] - f[14]))
                / rho;
            let uz = ((f[5] - f[6]) + (f[11] - f[12] - f[13] + f[14]) + (f[15] - f[16] - f[17] + f[18]))
                / rho;
            let nt_r = c._2._2 as f64;
            if !rho_r.is_finite() || !ux.is_finite() || !uz.is_finite() || !nt_r.is_finite() {
                all_fin = false;
            }
            let nt = if nt_r.is_nan() { f64::NAN } else { nt_r.max(0.0) };
            mass += rho;
            px += rho * ux;
            pz += rho * uz;
            nut_sum += nt;
            nut_max = max_or_nan(nut_max, nt);
        }
        let ms_per_step = run_ms / 1800.0;
        let mlups = (1800.0 * n_a as f64) / (run_ms * 1000.0).max(1.0e-9);
        let bw_gbs = (mlups * 1.0e6 * 244.0) / 1.0e9;
        let mut rec = Map::new();
        if let (Some(cms), Some(cml)) = (c_ms_per_step, c_mlups) {
            rec.insert("cpu_c99_ms_per_step".into(), json!(round_dp(cms, 4)));
            rec.insert("cpu_c99_mlups".into(), json!(round_dp(cml, 2)));
            rec.insert("gpu_speedup_over_1core_c99".into(), json!(round_dp(cms / ms_per_step.max(1.0e-9), 2)));
        }
        if is_metal {
            rec.insert("gpu_ms_1800".into(), json!(round_dp(run_ms, 3)));
            rec.insert("gpu_ms_per_step".into(), json!(round_dp(ms_per_step, 4)));
            rec.insert("gpu_mlups".into(), json!(round_dp(mlups, 2)));
        } else {
            rec.insert("cpu_ms_1800".into(), json!(round_dp(run_ms, 3)));
            rec.insert("cpu_ms_per_step".into(), json!(round_dp(ms_per_step, 4)));
            rec.insert("cpu_mlups".into(), json!(round_dp(mlups, 2)));
        }
        rec.insert("logical_bw_gbs".into(), json!(round_dp(bw_gbs, 2)));
        rec.insert("dram_bw_share_pct".into(), json!(round_dp(100.0 * bw_gbs / 68.25, 1)));
        rec.insert("parity_25step_max_diff".into(), json!(par_diff));
        rec.insert("final_fluid_mass".into(), json!(round_dp(mass, 2)));
        rec.insert("final_mom_x".into(), json!(round_dp(px, 3)));
        rec.insert("final_mom_z".into(), json!(round_dp(pz, 3)));
        rec.insert("nut_over_nu0_mean".into(), json!(round_dp((nut_sum / n_fl.max(1) as f64) / NU0, 2)));
        rec.insert("nut_over_nu0_max".into(), json!(round_dp(nut_max / NU0, 2)));
        speed_map.insert(name.to_string(), Value::Object(rec));

        let par_ok = par_diff.is_none_or(|d| d.is_finite() && d < 1.0e-4);
        checks.push(CheckLine::check(
            all_fin && par_ok && mass > 0.0,
            format!(
                "Phase 2A speed221k {name}: {ms_per_step:.4} ms/step ({mlups:.1} MLUPS), Pz={pz:.2}{}",
                par_diff.map(|d| format!(", parity25={d:.2e}")).unwrap_or_default()
            ),
        ));
    }
    root_map.insert("speed_benchmark_221k".into(), Value::Object(speed_map));

    // =========================================================================
    // Phase 2B & 2C: 144x48x48 (332k cells, Re=10^5) Wake Evolution & Tandem
    // =========================================================================
    let dims_w = [144usize, 48, 48];
    let n_w = dims_w[0] * dims_w[1] * dims_w[2];
    let re_wake = 1.0e5_f64;
    let nu0_wake = (U_INF * CHORD) / re_wake;
    let q_s_main = 0.5 * U_INF * U_INF * (CHORD * 27.0);
    let q_s_stab = 0.5 * U_INF * U_INF * (12.0 * 17.6);

    let (cells_m, bc_m, bid_m) = build_wake_domain(dims_w, true, false, 8.0, 0.0);
    let mut wake_models = Map::new();
    let mut wale_cl_main = 0.1_f64;
    let mut wale_stations: Vec<Value> = Vec::new();
    for (name, sgs) in [("vreman_les", LesSgsModel::Vreman), ("wale_les", LesSgsModel::Wale)] {
        let out = run_time_averaged_wake(
            &solver, dims_w, WAKE_SPINUP_STEPS, WAKE_AVG_SAMPLES, WAKE_AVG_INTERVAL,
            &cells_m, &bc_m, &bid_m, &[1], sgs, nu0_wake, WAKE_SPONGE_RATE,
        )?;
        let (stations, aft_summary) =
            analyze_wake_stations(&out.ux_mean, &out.uy_mean, &out.uz_mean, &out.nut_mean, dims_w, nu0_wake);
        let (_, f_m, f_s) = out.force_stats[0];
        let cl_main = f_m[2] / q_s_main;
        let cl_std = f_s[2] / q_s_main;
        let cd_main = f_m[0] / q_s_main;
        let cd_std = f_s[0] / q_s_main;
        let ms_per_step = out.step_ms / (out.total_steps as f64);
        let mlups = ((out.total_steps * n_w) as f64) / (out.step_ms * 1000.0).max(1.0e-9);
        if name == "wale_les" {
            wale_cl_main = cl_main;
            wale_stations = stations.clone();
        }
        let mut wm = Map::new();
        wm.insert("sponge_rate".into(), json!(WAKE_SPONGE_RATE));
        wm.insert("total_steps".into(), json!(out.total_steps));
        wm.insert("spinup_steps".into(), json!(WAKE_SPINUP_STEPS));
        wm.insert("avg_window_steps".into(), json!(WAKE_AVG_SAMPLES * WAKE_AVG_INTERVAL));
        wm.insert("avg_samples".into(), json!(WAKE_AVG_SAMPLES));
        wm.insert(if is_metal { "gpu_ms" } else { "cpu_ms" }.into(), json!(round_dp(out.step_ms, 2)));
        wm.insert("ms_per_step".into(), json!(round_dp(ms_per_step, 4)));
        wm.insert("mlups".into(), json!(round_dp(mlups, 2)));
        wm.insert("main_foil_CL".into(), json!(round_dp(cl_main, 4)));
        wm.insert("main_foil_CL_std".into(), json!(round_dp(cl_std, 4)));
        wm.insert("main_foil_CD".into(), json!(round_dp(cd_main, 4)));
        wm.insert("main_foil_CD_std".into(), json!(round_dp(cd_std, 4)));
        wm.insert("aft_region_summary_2C_to_3p5C".into(), aft_summary.clone());
        wm.insert("stations".into(), Value::Array(stations));
        wake_models.insert(name.to_string(), Value::Object(wm));

        checks.push(CheckLine::check(
            out.all_finite && cl_main.is_finite() && cl_main > 0.0 && cd_main.is_finite() && cd_main > 0.0,
            format!(
                "Phase 2B wake332k {name}: CL={cl_main:.4}+/-{cl_std:.4}, CD={cd_main:.4}, eps_stab={:.2} deg",
                aft_summary["stab_downwash_deg_mean"].as_f64().unwrap_or(f64::NAN)
            ),
        ));
    }

    let gamma_ref = (0.5 * wale_cl_main).max(0.05);
    let chine_ref: Vec<Value> = wale_stations
        .iter()
        .map(|st| {
            let dxc = st["x_minus_xTE_over_C"].as_f64().unwrap_or(0.0);
            json!({
                "x_minus_xTE_over_C": dxc,
                "vortex_y_span_frac": 1.0,
                "vortex_dz_over_C": 0.0,
                "core_radius_over_C": 0.10,
                "stab_downwash_deg": round_dp(chine_horseshoe_downwash_deg(dxc, gamma_ref, 27.0, CHORD), 3),
                "stab_dyn_press_eta_q": 1.0,
            })
        })
        .collect();
    let chine_aft: Vec<f64> = chine_ref
        .iter()
        .filter(|s| {
            let x = s["x_minus_xTE_over_C"].as_f64().unwrap_or(0.0);
            (1.90..=3.60).contains(&x)
        })
        .filter_map(|s| s["stab_downwash_deg"].as_f64())
        .collect();
    let ch_mean = chine_aft.iter().sum::<f64>() / (chine_aft.len().max(1) as f64);
    let ch_lo = chine_aft.iter().copied().fold(f64::INFINITY, f64::min);
    let ch_hi = chine_aft.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    // Phase 2C: Isolated stabilizer vs tandem main + aft stabilizer
    let (cells_is, bc_is, bid_is) = build_wake_domain(dims_w, false, true, 8.0, 6.0);
    let out_iso = run_time_averaged_wake(
        &solver, dims_w, WAKE_SPINUP_STEPS, WAKE_AVG_SAMPLES, WAKE_AVG_INTERVAL,
        &cells_is, &bc_is, &bid_is, &[2], LesSgsModel::Wale, nu0_wake, WAKE_SPONGE_RATE,
    )?;
    let (_, f_iso, f_iso_std) = out_iso.force_stats[0];
    let cl_iso = f_iso[2] / q_s_stab;
    let cl_iso_std = f_iso_std[2] / q_s_stab;
    let cd_iso = f_iso[0] / q_s_stab;
    let cd_iso_std = f_iso_std[0] / q_s_stab;

    let (cells_td, bc_td, bid_td) = build_wake_domain(dims_w, true, true, 8.0, 6.0);
    let mut tandem_map = Map::new();
    tandem_map.insert("reynolds_number".into(), json!(re_wake));
    tandem_map.insert("sponge_rate".into(), json!(WAKE_SPONGE_RATE));
    tandem_map.insert("spinup_steps".into(), json!(WAKE_SPINUP_STEPS));
    tandem_map.insert("avg_window_steps".into(), json!(WAKE_AVG_SAMPLES * WAKE_AVG_INTERVAL));
    tandem_map.insert("avg_samples".into(), json!(WAKE_AVG_SAMPLES));
    tandem_map.insert(
        "isolated_stabilizer_wale".into(),
        json!({
            "CL_stab": round_dp(cl_iso, 4),
            "CL_stab_std": round_dp(cl_iso_std, 4),
            "CD_stab": round_dp(cd_iso, 4),
            "CD_stab_std": round_dp(cd_iso_std, 4),
        }),
    );

    for (name, sgs) in [("vreman_les", LesSgsModel::Vreman), ("wale_les", LesSgsModel::Wale)] {
        let out_td = run_time_averaged_wake(
            &solver, dims_w, WAKE_SPINUP_STEPS, WAKE_AVG_SAMPLES, WAKE_AVG_INTERVAL,
            &cells_td, &bc_td, &bid_td, &[1, 2], sgs, nu0_wake, WAKE_SPONGE_RATE,
        )?;
        let (_, f_mn, f_mn_s) = out_td.force_stats[0];
        let (_, f_st, f_st_s) = out_td.force_stats[1];
        let cl_mn = f_mn[2] / q_s_main;
        let cl_mn_s = f_mn_s[2] / q_s_main;
        let cl_st = f_st[2] / q_s_stab;
        let cl_st_s = f_st_s[2] / q_s_stab;
        let cd_st = f_st[0] / q_s_stab;
        let cd_st_s = f_st_s[0] / q_s_stab;
        let loss_pct = 100.0 * (cl_iso - cl_st) / cl_iso.abs().max(1.0e-6);
        let mut td_rec = Map::new();
        td_rec.insert("CL_main".into(), json!(round_dp(cl_mn, 4)));
        td_rec.insert("CL_main_std".into(), json!(round_dp(cl_mn_s, 4)));
        td_rec.insert("CL_stab".into(), json!(round_dp(cl_st, 4)));
        td_rec.insert("CL_stab_std".into(), json!(round_dp(cl_st_s, 4)));
        td_rec.insert("CD_stab".into(), json!(round_dp(cd_st, 4)));
        td_rec.insert("CD_stab_std".into(), json!(round_dp(cd_st_s, 4)));
        td_rec.insert("downwash_lift_reduction_pct".into(), json!(round_dp(loss_pct, 1)));
        td_rec.insert(if is_metal { "gpu_ms" } else { "cpu_ms" }.into(), json!(round_dp(out_td.step_ms, 2)));
        tandem_map.insert(name.to_string(), Value::Object(td_rec));

        checks.push(CheckLine::check(
            out_iso.all_finite
                && cl_iso.is_finite()
                && cd_iso.is_finite()
                && cl_iso > 0.0
                && out_td.all_finite
                && cl_mn.is_finite()
                && cl_st.is_finite()
                && cd_st.is_finite()
                && loss_pct.is_finite()
                && loss_pct > 0.0,
            format!(
                "Phase 2C tandem332k {name}: CL_main={cl_mn:.4}, CL_stab={cl_st:.4} (iso={cl_iso:.4}, downwash_loss={loss_pct:.1}%)"
            ),
        ));
    }

    root_map.insert("wake_evolution_332k".into(), Value::Object(wake_models));
    root_map.insert(
        "chine_potential_wake_ref".into(),
        json!({
            "matched_gamma_over_UinfC": round_dp(gamma_ref, 4),
            "assumed_rCore_over_C": 0.10,
            "aft_downwash_deg_mean_2C_to_3p5C": round_dp(ch_mean, 3),
            "aft_downwash_deg_range_2C_to_3p5C": [round_dp(ch_lo, 3), round_dp(ch_hi, 3)],
            "stations": chine_ref,
        }),
    );
    root_map.insert("tandem_stabilizer_3C".into(), Value::Object(tandem_map));

    Ok((backend_name, checks, Value::Object(root_map)))
}
