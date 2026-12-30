//! Pure-Rust sigma-grid cell packer, Fornberg 5-point mirror-wall stencils, and exact discrete
//! finite-volume Kelvin DtN preconditioner builder (`lam_hullwave/hullwave_grad{,_2dof}.lay`).

use lam_artifacts::SdfBrickArtifact;
use lam_rt::{Buffer, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::hullwave_grad_2dof_gen as g2;
use crate::hullwave_grad_gen as g0;
use crate::hullwave_grad_td_gen as gtd;

/// Measured hull solid bounds and calm-waterplane (`z = 0`) geometric properties of an [`SdfBrickArtifact`].
#[derive(Clone, Copy, Debug)]
pub struct HullBrickMetrics {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub z_min: f64,
    pub z_max: f64,
    pub length: f64,
    pub beam: f64,
    pub a_wp: f64,
    pub i_l: f64,
}

impl HullBrickMetrics {
    pub fn from_brick(brick: &SdfBrickArtifact) -> Self {
        let m = &brick.meta;
        let bx0 = m.origin[0];
        let bx1 = m.origin[0] + ((m.dims[0].saturating_sub(1)) as f64) * m.spacing[0];
        let by1 = m.origin[1] + ((m.dims[1].saturating_sub(1)) as f64) * m.spacing[1];
        let by0 = if m.sym_axis == 1 {
            2.0 * m.sym_value - by1
        } else {
            m.origin[1]
        };
        let bz0 = m.origin[2];
        let bz1 = m.origin[2] + ((m.dims[2].saturating_sub(1)) as f64) * m.spacing[2];

        // 1. Scan solid interior (`phi <= 0`) on a 41 x 21 x 21 probe lattice
        let (sx, sy, sz) = (41usize, 21usize, 21usize);
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;

        for ix in 0..sx {
            let x = bx0 + (bx1 - bx0) * (ix as f64) / ((sx - 1) as f64);
            for iy in 0..sy {
                let y = by0 + (by1 - by0) * (iy as f64) / ((sy - 1) as f64);
                for iz in 0..sz {
                    let z = bz0 + (bz1 - bz0) * (iz as f64) / ((sz - 1) as f64);
                    if brick.sample_phi([x, y, z]) <= 0.0 {
                        x_min = x_min.min(x);
                        x_max = x_max.max(x);
                        y_min = y_min.min(y);
                        y_max = y_max.max(y);
                        z_min = z_min.min(z);
                        z_max = z_max.max(z);
                    }
                }
            }
        }

        if !x_min.is_finite() {
            x_min = bx0;
            x_max = bx1;
            y_min = by0;
            y_max = by1;
            z_min = bz0;
            z_max = bz1;
        }
        if m.sym_axis == 1 {
            let half = (y_max - m.sym_value).abs().max((m.sym_value - y_min).abs());
            y_min = m.sym_value - half;
            y_max = m.sym_value + half;
        }

        let length = (x_max - x_min).max(0.2);
        let beam = (y_max - y_min).max(0.08);

        // 2. Integrate calm waterplane (`z = 0`) on a 64 x 32 midpoint grid
        let (wx, wy) = (64usize, 32usize);
        let dx = length / (wx as f64);
        let dy = beam / (wy as f64);
        let mut a_wp = 0.0;
        let mut x_mom = 0.0;
        let mut wet_xs = Vec::new();
        for ix in 0..wx {
            let x = x_min + ((ix as f64) + 0.5) * dx;
            for iy in 0..wy {
                let y = y_min + ((iy as f64) + 0.5) * dy;
                if brick.sample_phi([x, y, 0.0]) <= 0.0 {
                    let da = dx * dy;
                    a_wp += da;
                    x_mom += x * da;
                    wet_xs.push(x);
                }
            }
        }

        let (a_wp_eff, i_l_eff) = if a_wp > 1.0e-5 {
            let x_cf = x_mom / a_wp;
            let da = dx * dy;
            let il: f64 = wet_xs.iter().map(|&x| (x - x_cf) * (x - x_cf) * da).sum();
            (a_wp, il.max(a_wp * length * length / 24.0))
        } else {
            // Submerged body (no waterplane): fallback geometric scale
            let a_est = 0.70 * length * beam;
            (a_est, a_est * length * length / 16.0)
        };

        Self {
            x_min,
            x_max,
            y_min,
            y_max,
            z_min,
            z_max,
            length,
            beam,
            a_wp: a_wp_eff,
            i_l: i_l_eff,
        }
    }
}
/// Stretched or uniform 3D sigma-tank discretization specification.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TankGridSpec {
    /// Strictly increasing longitudinal node coordinates `x` [m] (`+x` bow).
    pub x: Vec<f64>,
    /// Strictly increasing transverse node coordinates `y` [m] (`+y` port).
    pub y: Vec<f64>,
    /// Strictly increasing vertical sigma levels in `[-1.0, 0.0]` (`sig.len() >= 5`).
    pub sig: Vec<f64>,
    /// Calm-water tank depth `h` [m] (`z = -h` flat bottom, `z = 0` calm waterline).
    pub h_depth: f64,
    /// Cut-cell mollification half-width factor (`0.25` fine grids, `0.35..0.60` coarse grids).
    #[serde(default = "default_eps_scale")]
    pub eps_scale: f64,
    /// Peak cubic sponge absorption rate [1/s] at tank boundaries.
    #[serde(default = "default_nu_max")]
    pub nu_max: f64,
    /// Sponge ramp width at aft (`x_min`) boundary [m].
    #[serde(default)]
    pub sponge_xmin: f64,
    /// Sponge ramp width at bow (`x_max`) boundary [m].
    #[serde(default)]
    pub sponge_xmax: f64,
    /// Sponge ramp width at starboard (`y_min`) boundary [m].
    #[serde(default)]
    pub sponge_ymin: f64,
    /// Sponge ramp width at port (`y_max`) boundary [m].
    #[serde(default)]
    pub sponge_ymax: f64,
}

fn default_eps_scale() -> f64 {
    0.35
}
fn default_nu_max() -> f64 {
    4.0
}

impl TankGridSpec {
    /// Uniform `nx * ny * nz` rectangular sigma tank.
    pub fn uniform(
        x_min: f64,
        x_max: f64,
        nx: usize,
        y_min: f64,
        y_max: f64,
        ny: usize,
        nz: usize,
        h_depth: f64,
        eps_scale: f64,
    ) -> Self {
        let nx = nx.max(5);
        let ny = ny.max(4);
        let nz = nz.max(5);
        let x: Vec<f64> = (0..nx)
            .map(|i| x_min + (x_max - x_min) * (i as f64) / ((nx - 1) as f64))
            .collect();
        let y: Vec<f64> = (0..ny)
            .map(|i| y_min + (y_max - y_min) * (i as f64) / ((ny - 1) as f64))
            .collect();
        let sig: Vec<f64> = (0..nz)
            .map(|i| -1.0 + (i as f64) / ((nz - 1) as f64))
            .collect();
        let lx = (x_max - x_min).abs();
        Self {
            x,
            y,
            sig,
            h_depth,
            eps_scale,
            nu_max: 4.0,
            sponge_xmin: 0.22 * lx,
            sponge_xmax: 0.18 * lx,
            sponge_ymin: 0.0,
            sponge_ymax: 0.0,
        }
    }

    /// Automatically sizes a fore-and-aft symmetric stretched sigma tank around the solid hull in `brick`.
    pub fn auto_for_brick(
        brick: &SdfBrickArtifact,
        cells_per_len: usize,
        nz: usize,
        h_depth: Option<f64>,
    ) -> Self {
        Self::auto_for_brick_with_offset(brick, cells_per_len, nz, h_depth, 0.0)
    }

    /// Automatically sizes a fore-and-aft symmetric stretched sigma tank around `brick`, widening
    /// the transverse fine core and tank walls to cover catamaran demihulls placed at `y = +-demihull_offset`.
    pub fn auto_for_brick_with_offset(
        brick: &SdfBrickArtifact,
        cells_per_len: usize,
        nz: usize,
        h_depth: Option<f64>,
        demihull_offset: f64,
    ) -> Self {
        let hm = HullBrickMetrics::from_brick(brick);
        let l_hull = hm.length;
        let b_hull = hm.beam;
        let x_mid = 0.5 * (hm.x_min + hm.x_max);
        let off = if demihull_offset.is_finite() {
            demihull_offset.abs()
        } else {
            0.0
        };
        let y_mid = if off > 1.0e-9 {
            0.0
        } else {
            0.5 * (hm.y_min + hm.y_max)
        };

        let cpl = cells_per_len.clamp(6, 64);
        let x_core_half = 0.55 * l_hull;
        let delta_x = (2.0 * x_core_half) / (cpl as f64);

        let base_dy = delta_x.min(0.24 * b_hull);
        let y_core_half = off + 0.575 * b_hull;
        // Odd count of transverse core intervals so nodes straddle y_mid symmetrically
        let ny_core_raw = (((2.0 * y_core_half) / base_dy).round() as usize).max(3);
        let ny_core = if ny_core_raw % 2 == 0 {
            ny_core_raw + 1
        } else {
            ny_core_raw
        };
        let delta_y = (2.0 * y_core_half) / (ny_core as f64);

        // Symmetric tank extent around `(x_mid, y_mid)` so symmetric hulls have zero rest drag/moment
        let x_tank_half = 1.45 * l_hull;
        let y_tank_half = (off + 0.5 * b_hull + 0.65 * l_hull).max(y_core_half + 3.0 * delta_y);

        let x = stretched_nodes(
            x_mid - x_tank_half,
            x_mid + x_tank_half,
            delta_x,
            (x_mid - x_core_half, x_mid + x_core_half),
            1.18,
        );
        let y = stretched_nodes(
            y_mid - y_tank_half,
            y_mid + y_tank_half,
            delta_y,
            (y_mid - y_core_half, y_mid + y_core_half),
            1.22,
        );
        let nz_eff = nz.max(5);
        let draft_est = (-hm.z_min).max(0.10);
        let h = h_depth.unwrap_or_else(|| (0.45 * l_hull).max(3.5 * draft_est).max(0.8));
        // Stretch vertical sigma layers toward z = 0 so the hull draft is resolved even on small nz
        let sig_ratio = if h / (nz_eff as f64) > 0.6 * draft_est {
            1.42
        } else {
            1.18
        };
        let sig = sigma_nodes_stretched(nz_eff, sig_ratio);
        Self {
            x,
            y,
            sig,
            h_depth: h,
            eps_scale: if cpl <= 10 { 0.40 } else { 0.28 },
            nu_max: 4.0,
            sponge_xmin: 0.45 * l_hull,
            sponge_xmax: 0.45 * l_hull,
            sponge_ymin: 0.0,
            sponge_ymax: 0.0,
        }
    }

    pub fn dims(&self) -> (usize, usize, usize) {
        (self.x.len(), self.y.len(), self.sig.len())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.x.len() < 5 {
            return Err(format!("TankGridSpec requires nx >= 5 (got {})", self.x.len()));
        }
        if self.y.len() < 3 {
            return Err(format!("TankGridSpec requires ny >= 3 (got {})", self.y.len()));
        }
        if self.sig.len() < 5 {
            return Err(format!(
                "TankGridSpec requires nz >= 5 sigma levels (got {})",
                self.sig.len()
            ));
        }
        if self.h_depth <= 0.0 || !self.h_depth.is_finite() {
            return Err(format!("invalid tank depth h_depth={}", self.h_depth));
        }
        for (name, arr) in [("x", &self.x), ("y", &self.y), ("sig", &self.sig)] {
            if !arr[0].is_finite() {
                return Err(format!("{name}[0] must be finite (got {})", arr[0]));
            }
            for i in 1..arr.len() {
                if !arr[i].is_finite() || !(arr[i] > arr[i - 1]) {
                    return Err(format!(
                        "{name} coordinates must be finite and strictly increasing ({name}[{}]={} <= {name}[{}]={})",
                        i,
                        arr[i],
                        i - 1,
                        arr[i - 1]
                    ));
                }
            }
        }
        if (self.sig[0] + 1.0).abs() > 1e-6 || self.sig[self.sig.len() - 1].abs() > 1e-6 {
            return Err(format!(
                "sig must span [-1.0, 0.0] (got [{}, {}])",
                self.sig[0],
                self.sig[self.sig.len() - 1]
            ));
        }
        Ok(())
    }
}

/// Stretched 1D grid generator matching HullWave's `stretched_nodes(a, b, delta, core, ratio)`.
pub fn stretched_nodes(a: f64, b: f64, delta: f64, core: (f64, f64), ratio: f64) -> Vec<f64> {
    let (mut ca, mut cb) = core;
    if !(cb > ca) {
        let mid = 0.5 * (a + b);
        let half = (0.1 * (b - a).abs()).max(1e-6);
        ca = mid - half;
        cb = mid + half;
    }
    let delta = if delta.is_finite() && delta > 0.0 {
        delta
    } else {
        (cb - ca) / 4.0
    };
    let ratio = if ratio.is_finite() && ratio > 1.0 {
        ratio
    } else {
        1.05
    };
    let nc = (((cb - ca) / delta).round() as usize).max(2);
    let dc = (cb - ca) / (nc as f64);
    let xc: Vec<f64> = (0..=nc).map(|i| ca + dc * (i as f64)).collect();

    let grow = |l_out: f64| -> Vec<f64> {
        if l_out <= 1e-12 {
            return Vec::new();
        }
        let mut n = 1usize;
        let geom_sum = |r: f64, count: usize| -> f64 {
            (1..=count).map(|m| dc * r.powi(m as i32)).sum()
        };
        while geom_sum(ratio, n) < l_out {
            n += 1;
        }
        if dc * (n as f64) >= l_out {
            return (1..=n).map(|m| l_out * (m as f64) / (n as f64)).collect();
        }
        let mut lo = 1.0f64;
        let mut hi = ratio;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if geom_sum(mid, n) > l_out {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let r = 0.5 * (lo + hi);
        let mut acc = 0.0;
        let mut out = Vec::with_capacity(n);
        for m in 1..=n {
            acc += dc * r.powi(m as i32);
            out.push(acc);
        }
        if let Some(last) = out.last_mut() {
            *last = l_out;
        }
        out
    };

    let left = grow(ca - a);
    let right = grow(b - cb);
    let mut all = Vec::with_capacity(left.len() + xc.len() + right.len());
    for &d in left.iter().rev() {
        all.push(ca - d);
    }
    all.extend_from_slice(&xc);
    for &d in &right {
        all.push(cb + d);
    }
    all
}

/// Stretched vertical sigma levels in `[-1.0, 0.0]` bunched smoothly toward `sig = 0`.
pub fn sigma_nodes_stretched(nz_nodes: usize, ratio: f64) -> Vec<f64> {
    let n_intervals = nz_nodes.max(5) - 1;
    let weights: Vec<f64> = (0..n_intervals).map(|m| ratio.powi(m as i32)).collect();
    let sum_w: f64 = weights.iter().sum();
    let mut s_desc = Vec::with_capacity(n_intervals + 1);
    s_desc.push(0.0);
    let mut acc = 0.0;
    for w in weights {
        acc += w / sum_w;
        s_desc.push(-acc);
    }
    if let Some(last) = s_desc.last_mut() {
        *last = -1.0;
    }
    s_desc.reverse();
    s_desc
}

/// Exact 1D Fornberg finite-difference weights `c[node][deriv_order]` at evaluation point `z`.
pub fn fornberg_weights(z: f64, x: &[f64], m_max: usize) -> Vec<Vec<f64>> {
    let n = x.len();
    let mut c = vec![vec![0.0; m_max + 1]; n];
    if n == 0 {
        return c;
    }
    let mut c1 = 1.0;
    let mut c4 = x[0] - z;
    c[0][0] = 1.0;
    for i in 1..n {
        let mn = i.min(m_max);
        let mut c2 = 1.0;
        let c5 = c4;
        c4 = x[i] - z;
        for j in 0..i {
            let c3 = x[i] - x[j];
            c2 *= c3;
            if j + 1 == i {
                for k in (1..=mn).rev() {
                    c[i][k] = c1 * ((k as f64) * c[i - 1][k - 1] - c5 * c[i - 1][k]) / c2;
                }
                c[i][0] = -c1 * c5 * c[i - 1][0] / c2;
            }
            for k in (1..=mn).rev() {
                c[j][k] = (c4 * c[j][k] - (k as f64) * c[j][k - 1]) / c3;
            }
            c[j][0] = c4 * c[j][0] / c3;
        }
        c1 = c2;
    }
    c
}

/// 5-point mirror-wall `d/dx` (`d1`) and fourth-difference dissipation (`d4`) stencils.
pub fn build_hstencil(x: &[f64]) -> (Vec<[usize; 5]>, Vec<[f64; 5]>, Vec<[f64; 5]>) {
    let n = x.len();
    let mut idx = vec![[0usize; 5]; n];
    let mut d1 = vec![[0.0f64; 5]; n];
    let mut d4 = vec![[0.0f64; 5]; n];
    if n <= 1 {
        return (idx, d1, d4);
    }
    let l4 = [1.0 / 12.0, -4.0 / 12.0, 6.0 / 12.0, -4.0 / 12.0, 1.0 / 12.0];
    let n_isize = n as isize;
    for i in 0..n {
        let mut pos = [0.0f64; 5];
        for (m, off) in [-2isize, -1, 0, 1, 2].into_iter().enumerate() {
            let j = (i as isize) + off;
            if j < 0 {
                let jm = ((-j) as usize).min(n - 1);
                pos[m] = 2.0 * x[0] - x[jm];
                idx[i][m] = jm;
            } else if j >= n_isize {
                let jm_raw = 2 * (n_isize - 1) - j;
                let jm = jm_raw.max(0) as usize;
                pos[m] = 2.0 * x[n - 1] - x[jm];
                idx[i][m] = jm;
            } else {
                let ju = j as usize;
                pos[m] = x[ju];
                idx[i][m] = ju;
            }
        }
        let w = fornberg_weights(x[i], &pos, 4);
        for m in 0..5 {
            d1[i][m] = w[m][1];
        }
        let h_loc = if i == 0 {
            x[1] - x[0]
        } else if i + 1 == n {
            x[n - 1] - x[n - 2]
        } else {
            0.5 * (x[i + 1] - x[i - 1])
        };
        if n >= 3 {
            // Exact non-uniform 4th-derivative weights scaled by h^3/12: identical to
            // [1,-4,6,-4,1]/(12*h) on uniform grids while annihilating degree 0..3 on stretched grids.
            let scale = h_loc.powi(3) / 12.0;
            for m in 0..5 {
                d4[i][m] = w[m][4] * scale;
            }
        } else {
            for m in 0..5 {
                d4[i][m] = l4[m] / h_loc;
            }
        }
    }
    (idx, d1, d4)
}

/// Folds mirror-wall 5-point `build_hstencil` weights into `.shift3d` offsets `{-2, -1, 0, +1, +2}`
/// and returns `(w1, w4, d1_dense, d4_dense)`.
pub fn build_shift3d_stencil_1d(
    a: &[f64],
) -> Result<(Vec<[f64; 5]>, Vec<[f64; 5]>, Vec<f64>, Vec<f64>), String> {
    let n = a.len();
    let (idx, sd1, sd4) = build_hstencil(a);
    let mut w1 = vec![[0.0f64; 5]; n];
    let mut w4 = vec![[0.0f64; 5]; n];
    let mut d1_mat = vec![0.0f64; n * n];
    let mut d4_mat = vec![0.0f64; n * n];
    for i in 0..n {
        for m in 0..5 {
            let j = idx[i][m];
            let off = (j as isize) - (i as isize) + 2;
            if !(0..=4).contains(&off) {
                return Err(format!(
                    "mirror stencil index j={j} outside +-2 range for i={i} (len={n})"
                ));
            }
            let ou = off as usize;
            w1[i][ou] += sd1[i][m];
            w4[i][ou] += sd4[i][m];
            d1_mat[i * n + j] += sd1[i][m];
            d4_mat[i * n + j] += sd4[i][m];
        }
    }
    Ok((w1, w4, d1_mat, d4_mat))
}

/// 5-point one-sided weights for `d/dsig` at `sig = 0` over `[sig[nz-1], sig[nz-2], ..., sig[nz-5]]`.
pub fn build_wsig(sig: &[f64]) -> Result<[f64; 5], String> {
    if sig.len() < 5 {
        return Err(format!("build_wsig requires >= 5 sigma nodes, got {}", sig.len()));
    }
    let nz = sig.len();
    let top5 = [
        sig[nz - 1],
        sig[nz - 2],
        sig[nz - 3],
        sig[nz - 4],
        sig[nz - 5],
    ];
    let w = fornberg_weights(0.0, &top5, 1);
    Ok([w[0][1], w[1][1], w[2][1], w[3][1], w[4][1]])
}

/// Cubic boundary sponge damping rate `nu[ix * ny + iy]` [1/s].
pub fn relaxation_coeff(
    x: &[f64],
    y: &[f64],
    nu_max: f64,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
) -> Vec<f64> {
    let (nx, ny) = (x.len(), y.len());
    let (x0, x1) = (x[0], x[nx - 1]);
    let (y0, y1) = (y[0], y[ny - 1]);
    let ramp = |d: f64, w: f64| -> f64 {
        if w > 0.0 {
            (1.0 - d / w).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let mut nu = vec![0.0; nx * ny];
    for ix in 0..nx {
        let rx = ramp(x[ix] - x0, xmin).max(ramp(x1 - x[ix], xmax));
        for iy in 0..ny {
            let ry = if ny > 1 {
                ramp(y[iy] - y0, ymin).max(ramp(y1 - y[iy], ymax))
            } else {
                0.0
            };
            let rho = rx.max(ry);
            nu[ix * ny + iy] = nu_max * rho * rho * rho;
        }
    }
    nu
}

/// Cyclic Jacobi symmetric eigensolver (`A = Q * diag(evals) * Q^T`), sorted ascending by eigenvalue.
fn jacobi_symmetric_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut q = vec![0.0; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    if n <= 1 {
        return (vec![a.first().copied().unwrap_or(0.0)], q);
    }

    let diag_scale = (0..n)
        .map(|i| a[i * n + i].abs())
        .fold(1.0f64, f64::max);
    let tol = 1.0e-15 * diag_scale;

    for _sweep in 0..80 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for r in (p + 1)..n {
                max_off = max_off.max(a[p * n + r].abs());
            }
        }
        if max_off <= tol {
            break;
        }
        for p in 0..n {
            for r in (p + 1)..n {
                let apq = a[p * n + r];
                if apq.abs() <= tol * 0.01 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[r * n + r];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[r * n + r] = aqq + t * apq;
                a[p * n + r] = 0.0;
                a[r * n + p] = 0.0;

                for k in 0..n {
                    if k != p && k != r {
                        let akp = a[k * n + p];
                        let akr = a[k * n + r];
                        let nkp = c * akp - s * akr;
                        let nkr = s * akp + c * akr;
                        a[k * n + p] = nkp;
                        a[p * n + k] = nkp;
                        a[k * n + r] = nkr;
                        a[r * n + k] = nkr;
                    }
                    let qkp = q[k * n + p];
                    let qkr = q[k * n + r];
                    q[k * n + p] = c * qkp - s * qkr;
                    q[k * n + r] = s * qkp + c * qkr;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[i * n + i]
            .partial_cmp(&a[j * n + j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut evals = vec![0.0; n];
    let mut q_sorted = vec![0.0; n * n];
    for (m, &col) in order.iter().enumerate() {
        evals[m] = a[col * n + col];
        // Canonicalize sign: first significant entry positive
        let mut sign = 1.0;
        for row in 0..n {
            let v = q[row * n + col];
            if v.abs() > 1.0e-8 {
                if v < 0.0 {
                    sign = -1.0;
                }
                break;
            }
        }
        for row in 0..n {
            q_sorted[row * n + m] = sign * q[row * n + col];
        }
    }
    (evals, q_sorted)
}

/// Exact discrete 1D FV second-difference eigenmodes `(evals, V, Vinv, W)` with mirror Neumann walls.
pub fn second_diff_modes_fv(x: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = x.len();
    if n == 1 {
        return (vec![0.0], vec![1.0], vec![1.0], vec![1.0]);
    }
    let mut w = vec![0.0; n];
    w[0] = 0.5 * (x[1] - x[0]);
    w[n - 1] = 0.5 * (x[n - 1] - x[n - 2]);
    for i in 1..(n - 1) {
        w[i] = 0.5 * (x[i + 1] - x[i - 1]);
    }

    let mut s_mat = vec![0.0; n * n];
    for i in 0..(n - 1) {
        let c = 1.0 / (x[i + 1] - x[i]);
        s_mat[i * n + (i + 1)] = c;
        s_mat[(i + 1) * n + i] = c;
        s_mat[i * n + i] -= c;
        s_mat[(i + 1) * n + (i + 1)] -= c;
    }

    let sw: Vec<f64> = w.iter().map(|wi| wi.sqrt()).collect();
    let mut b_mat = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            b_mat[i * n + j] = s_mat[i * n + j] / (sw[i] * sw[j]);
        }
    }

    let (evals, q) = jacobi_symmetric_eigen(&b_mat, n);
    let mut v = vec![0.0; n * n];
    let mut v_inv = vec![0.0; n * n];
    for i in 0..n {
        for m in 0..n {
            v[i * n + m] = q[i * n + m] / sw[i];
            v_inv[m * n + i] = q[i * n + m] * sw[i];
        }
    }
    (evals, v, v_inv, w)
}

/// Exact discrete vertical Dirichlet-to-Neumann `kappa(lambda)` on the sigma column.
pub fn column_dtn_fv(lam_s: &[f64], sig: &[f64], h: f64, wsig: &[f64; 5]) -> Vec<f64> {
    let nz = sig.len();
    let n = nz - 1;
    let mut ws = vec![0.0; n];
    for iz in 0..n {
        let sm = if iz > 0 {
            0.5 * (sig[iz - 1] + sig[iz])
        } else {
            sig[0]
        };
        let sp = 0.5 * (sig[iz] + sig[iz + 1]);
        ws[iz] = sp - sm;
    }
    let ds: Vec<f64> = (0..n).map(|iz| sig[iz + 1] - sig[iz]).collect();

    let mut sub = vec![0.0; n];
    let mut sup = vec![0.0; n];
    let mut diag_base = vec![0.0; n];
    for iz in 0..n {
        if iz > 0 {
            let c = 1.0 / (h * ds[iz - 1]);
            diag_base[iz] += c;
            sub[iz] = -c;
        }
        let cp = 1.0 / (h * ds[iz]);
        diag_base[iz] += cp;
        if iz + 1 < n {
            sup[iz] = -cp;
        }
    }
    let rhs_last = 1.0 / (h * ds[n - 1]);

    // Thomas tridiagonal solve per eigenvalue `lam`
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];
    let mut phi = vec![0.0; nz];
    phi[nz - 1] = 1.0;

    let mut kappa = Vec::with_capacity(lam_s.len());
    for &lam in lam_s {
        for iz in 0..n {
            let b_diag = diag_base[iz] - lam * h * ws[iz];
            let rhs_i = if iz + 1 == n { rhs_last } else { 0.0 };
            if iz == 0 {
                c_prime[0] = sup[0] / b_diag;
                d_prime[0] = rhs_i / b_diag;
            } else {
                let denom = b_diag - sub[iz] * c_prime[iz - 1];
                c_prime[iz] = if iz + 1 < n { sup[iz] / denom } else { 0.0 };
                d_prime[iz] = (rhs_i - sub[iz] * d_prime[iz - 1]) / denom;
            }
        }
        phi[n - 1] = d_prime[n - 1];
        for iz in (0..(n - 1)).rev() {
            phi[iz] = d_prime[iz] - c_prime[iz] * phi[iz + 1];
        }
        let dphi_dsig = wsig[0] * phi[nz - 1]
            + wsig[1] * phi[nz - 2]
            + wsig[2] * phi[nz - 3]
            + wsig[3] * phi[nz - 4]
            + wsig[4] * phi[nz - 5];
        kappa.push(dphi_dsig / h);
    }
    kappa
}

/// Partial-pivoted Gauss-Jordan matrix inversion for dense `n x n` row-major `f64` matrices.
pub fn invert_dense(mat: &[f64], n: usize) -> Result<Vec<f64>, String> {
    assert_eq!(mat.len(), n * n);
    let mut a = mat.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }

    for col in 0..n {
        let mut piv = col;
        let mut max_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_abs {
                max_abs = v;
                piv = row;
            }
        }
        if max_abs < 1.0e-15 || !max_abs.is_finite() {
            return Err(format!(
                "singular Kelvin preconditioner block at column {col}/{n} (pivot={max_abs:e})"
            ));
        }
        if piv != col {
            for k in 0..n {
                a.swap(col * n + k, piv * n + k);
                inv.swap(col * n + k, piv * n + k);
            }
        }
        let inv_diag = 1.0 / a[col * n + col];
        for k in 0..n {
            a[col * n + k] *= inv_diag;
            inv[col * n + k] *= inv_diag;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[row * n + col];
            if factor != 0.0 {
                for k in 0..n {
                    a[row * n + k] -= factor * a[col * n + k];
                    inv[row * n + k] -= factor * inv[col * n + k];
                }
            }
        }
    }
    Ok(inv)
}

/// Precomputed free-surface stencils and Kelvin DtN preconditioner tables for a given tank & `u_frame`.
#[derive(Clone, Debug)]
pub struct KelvinTables {
    pub wx1: Vec<[f64; 5]>,
    pub wx4: Vec<[f64; 5]>,
    pub wy1: Vec<[f64; 5]>,
    pub wy4: Vec<[f64; 5]>,
    pub wsig: [f64; 5],
    pub nu: Vec<f64>,
    pub s_w: Vec<f64>,
    pub a_mat: Vec<f64>,
    pub k_inv: Vec<f64>,
    pub vy: Vec<f64>,
    pub vy_inv: Vec<f64>,
    pub nu_m: Vec<f64>,
}

impl KelvinTables {
    pub fn build(
        spec: &TankGridSpec,
        u_frame: f64,
        upwind: f64,
        grav: f64,
    ) -> Result<Self, String> {
        spec.validate()?;
        let (nx, ny, _nz) = spec.dims();
        let (wx1, wx4, d1x, d4x) = build_shift3d_stencil_1d(&spec.x)?;
        let (wy1, wy4, _d1y, _d4y) = build_shift3d_stencil_1d(&spec.y)?;
        let wsig = build_wsig(&spec.sig)?;
        let nu = relaxation_coeff(
            &spec.x,
            &spec.y,
            spec.nu_max,
            spec.sponge_xmin,
            spec.sponge_xmax,
            spec.sponge_ymin,
            spec.sponge_ymax,
        );

        let nu_x: Vec<f64> = (0..nx)
            .map(|ix| {
                (0..ny)
                    .map(|iy| nu[ix * ny + iy])
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let nu_y: Vec<f64> = (0..ny)
            .map(|iy| {
                (0..nx)
                    .map(|ix| nu[ix * ny + iy])
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();

        // Use a small floor speed when preconditioning near U = 0 so Km stays well-conditioned
        let u_eff = if u_frame.abs() < 0.05 {
            0.05_f64.copysign(if u_frame == 0.0 { 1.0 } else { u_frame })
        } else {
            u_frame
        };

        let mut a_mat = vec![0.0; nx * nx];
        for i in 0..nx {
            for j in 0..nx {
                a_mat[i * nx + j] =
                    u_eff * d1x[i * nx + j] - (upwind * u_eff.abs()) * d4x[i * nx + j];
            }
            a_mat[i * nx + i] -= nu_x[i];
        }

        let (lam_x, vx, vx_inv, w_x) = second_diff_modes_fv(&spec.x);
        let (lam_y, vy, vy_inv, w_y) = second_diff_modes_fv(&spec.y);

        let nu_m: Vec<f64> = (0..ny)
            .map(|m| {
                (0..ny)
                    .map(|iy| {
                        let vym = vy[iy * ny + m];
                        w_y[iy] * nu_y[iy] * vym * vym
                    })
                    .sum()
            })
            .collect();

        let mut k_inv = Vec::with_capacity(ny * nx * nx);
        let mut am = vec![0.0; nx * nx];
        let mut km = vec![0.0; nx * nx];
        for m in 0..ny {
            let lam_sum: Vec<f64> = lam_x.iter().map(|&lx| lx + lam_y[m]).collect();
            let kap = column_dtn_fv(&lam_sum, &spec.sig, spec.h_depth, &wsig);
            am.copy_from_slice(&a_mat);
            for i in 0..nx {
                am[i * nx + i] -= nu_m[m];
            }
            // Km = (Am * Am) / grav + Vx * diag(kap) * Vx_inv
            for i in 0..nx {
                for j in 0..nx {
                    let mut sq = 0.0;
                    let mut dtn = 0.0;
                    for q in 0..nx {
                        sq += am[i * nx + q] * am[q * nx + j];
                        dtn += vx[i * nx + q] * kap[q] * vx_inv[q * nx + j];
                    }
                    km[i * nx + j] = sq / grav + dtn;
                }
            }
            let inv_m = invert_dense(&km, nx)?;
            k_inv.extend_from_slice(&inv_m);
        }

        let mut s_w = vec![0.0; nx * ny];
        for ix in 0..nx {
            for iy in 0..ny {
                s_w[ix * ny + iy] = (w_x[ix] * w_y[iy]).sqrt();
            }
        }

        Ok(Self {
            wx1,
            wx4,
            wy1,
            wy4,
            wsig,
            nu,
            s_w,
            a_mat,
            k_inv,
            vy,
            vy_inv,
            nu_m,
        })
    }

    pub fn pack_fs_cells_0dof(&self, spec: &TankGridSpec) -> Vec<g0::HwgFsCell_lay_F64> {
        let (nx, ny, _) = spec.dims();
        let mut out = Vec::with_capacity(nx * ny);
        for ix in 0..nx {
            for iy in 0..ny {
                let idx = ix * ny + iy;
                let wx1 = self.wx1[ix];
                let wx4 = self.wx4[ix];
                let wy1 = self.wy1[iy];
                let wy4 = self.wy4[iy];
                out.push(g0::HwgFsCell_lay_F64 {
                    pos: g0::Complex_F64 {
                        re: spec.x[ix],
                        im: spec.y[iy],
                    },
                    sW: self.s_w[idx],
                    nu: self.nu[idx],
                    d1Xm2: wx1[0],
                    d1Xm1: wx1[1],
                    d1X0: wx1[2],
                    d1Xp1: wx1[3],
                    d1Xp2: wx1[4],
                    d4Xm2: wx4[0],
                    d4Xm1: wx4[1],
                    d4X0: wx4[2],
                    d4Xp1: wx4[3],
                    d4Xp2: wx4[4],
                    d1Ym2: wy1[0],
                    d1Ym1: wy1[1],
                    d1Y0: wy1[2],
                    d1Yp1: wy1[3],
                    d1Yp2: wy1[4],
                    d4Ym2: wy4[0],
                    d4Ym1: wy4[1],
                    d4Y0: wy4[2],
                    d4Yp1: wy4[3],
                    d4Yp2: wy4[4],
                });
            }
        }
        out
    }

    pub fn pack_fs_cells_2dof(&self, spec: &TankGridSpec) -> Vec<g2::HwgFsCell_lay_F64> {
        self.pack_fs_cells_0dof(spec)
            .into_iter()
            .map(|c| g2::HwgFsCell_lay_F64 {
                pos: g2::Complex_F64 {
                    re: c.pos.re,
                    im: c.pos.im,
                },
                sW: c.sW,
                nu: c.nu,
                d1Xm2: c.d1Xm2,
                d1Xm1: c.d1Xm1,
                d1X0: c.d1X0,
                d1Xp1: c.d1Xp1,
                d1Xp2: c.d1Xp2,
                d4Xm2: c.d4Xm2,
                d4Xm1: c.d4Xm1,
                d4X0: c.d4X0,
                d4Xp1: c.d4Xp1,
                d4Xp2: c.d4Xp2,
                d1Ym2: c.d1Ym2,
                d1Ym1: c.d1Ym1,
                d1Y0: c.d1Y0,
                d1Yp1: c.d1Yp1,
                d1Yp2: c.d1Yp2,
                d4Ym2: c.d4Ym2,
                d4Ym1: c.d4Ym1,
                d4Y0: c.d4Y0,
                d4Yp1: c.d4Yp1,
                d4Yp2: c.d4Yp2,
            })
            .collect()
    }
}

pub fn pack_grid_cells_0dof(spec: &TankGridSpec) -> Vec<g0::HwgGridCell_lay_F64> {
    let (nx, ny, nz) = spec.dims();
    let mut out = Vec::with_capacity(nx * ny * nz);
    for ix in 0..nx {
        let xm = if ix > 0 {
            0.5 * (spec.x[ix - 1] + spec.x[ix])
        } else {
            spec.x[0]
        };
        let xp = if ix + 1 < nx {
            0.5 * (spec.x[ix] + spec.x[ix + 1])
        } else {
            spec.x[nx - 1]
        };
        let wx = xp - xm;
        let dxm = if ix > 0 {
            spec.x[ix] - spec.x[ix - 1]
        } else {
            spec.x[1] - spec.x[0]
        };
        let dxp = if ix + 1 < nx {
            spec.x[ix + 1] - spec.x[ix]
        } else {
            spec.x[nx - 1] - spec.x[nx - 2]
        };
        let dxspan = if ix > 0 && ix + 1 < nx {
            spec.x[ix + 1] - spec.x[ix - 1]
        } else if ix == 0 {
            dxp
        } else {
            dxm
        };

        for iy in 0..ny {
            let ym = if iy > 0 {
                0.5 * (spec.y[iy - 1] + spec.y[iy])
            } else {
                spec.y[0]
            };
            let yp = if iy + 1 < ny {
                0.5 * (spec.y[iy] + spec.y[iy + 1])
            } else {
                spec.y[ny - 1]
            };
            let wy = yp - ym;
            let dym = if iy > 0 {
                spec.y[iy] - spec.y[iy - 1]
            } else {
                spec.y[1] - spec.y[0]
            };
            let dyp = if iy + 1 < ny {
                spec.y[iy + 1] - spec.y[iy]
            } else {
                spec.y[ny - 1] - spec.y[ny - 2]
            };
            let dyspan = if iy > 0 && iy + 1 < ny {
                spec.y[iy + 1] - spec.y[iy - 1]
            } else if iy == 0 {
                dyp
            } else {
                dym
            };

            for iz in 0..nz {
                let sm = if iz > 0 {
                    0.5 * (spec.sig[iz - 1] + spec.sig[iz])
                } else {
                    spec.sig[0]
                };
                let sp = if iz + 1 < nz {
                    0.5 * (spec.sig[iz] + spec.sig[iz + 1])
                } else {
                    spec.sig[nz - 1]
                };
                let ws = sp - sm;
                let dsm = if iz > 0 {
                    spec.sig[iz] - spec.sig[iz - 1]
                } else {
                    spec.sig[1] - spec.sig[0]
                };
                let dsp = if iz + 1 < nz {
                    spec.sig[iz + 1] - spec.sig[iz]
                } else {
                    spec.sig[nz - 1] - spec.sig[nz - 2]
                };
                let dsspan = if iz > 0 && iz + 1 < nz {
                    spec.sig[iz + 1] - spec.sig[iz - 1]
                } else if iz == 0 {
                    dsp
                } else {
                    dsm
                };
                let dz_phys = ws * spec.h_depth;

                out.push(g0::HwgGridCell_lay_F64 {
                    pos: g0::Vec3_F64 {
                        x: spec.x[ix],
                        y: spec.y[iy],
                        z: spec.sig[iz],
                    },
                    wCell: g0::Vec3_F64 {
                        x: wx,
                        y: wy,
                        z: ws,
                    },
                    dFace: g0::Vec3_F64 {
                        x: dxm,
                        y: dym,
                        z: dsm,
                    },
                    dPlus: g0::Vec3_F64 {
                        x: dxp,
                        y: dyp,
                        z: dsp,
                    },
                    dSpan: g0::Vec3_F64 {
                        x: dxspan,
                        y: dyspan,
                        z: dsspan,
                    },
                    sMid: g0::Complex_F64 { re: sm, im: sp },
                    bMask: g0::Vec3_F64 {
                        x: if iz + 1 == nz { 1.0 } else { 0.0 },
                        y: if iz + 2 == nz { 1.0 } else { 0.0 },
                        z: if ix > 0 && ix + 1 < nx { 1.0 } else { 0.0 },
                    },
                    eMask: g0::Vec3_F64 {
                        x: if ix > 0 { 1.0 } else { 0.0 },
                        y: if ix + 1 < nx { 1.0 } else { 0.0 },
                        z: if iy > 0 { 1.0 } else { 0.0 },
                    },
                    fMask: g0::Vec3_F64 {
                        x: if iy + 1 < ny { 1.0 } else { 0.0 },
                        y: if iz > 0 { 1.0 } else { 0.0 },
                        z: if iz + 1 < nz { 1.0 } else { 0.0 },
                    },
                    epsF: g0::Vec3_F64 {
                        x: spec.eps_scale * wx,
                        y: spec.eps_scale * wy,
                        z: spec.eps_scale * dz_phys,
                    },
                });
            }
        }
    }
    out
}

pub fn pack_grid_cells_2dof(spec: &TankGridSpec) -> Vec<g2::HwgGridCell_lay_F64> {
    let v3 = |p: g0::Vec3_F64| g2::Vec3_F64 {
        x: p.x,
        y: p.y,
        z: p.z,
    };
    pack_grid_cells_0dof(spec)
        .into_iter()
        .map(|c| g2::HwgGridCell_lay_F64 {
            pos: v3(c.pos),
            wCell: v3(c.wCell),
            dFace: v3(c.dFace),
            dPlus: v3(c.dPlus),
            dSpan: v3(c.dSpan),
            sMid: g2::Complex_F64 {
                re: c.sMid.re,
                im: c.sMid.im,
            },
            bMask: v3(c.bMask),
            eMask: v3(c.eMask),
            fMask: v3(c.fMask),
            epsF: v3(c.epsF),
        })
        .collect()
}

/// Device-allocated `f64` SDFBrick buffers & metadata converted safely from [`SdfBrickArtifact`].
pub struct BrickBuffersF64 {
    pub pool: Buffer<f64>,
    pub slots: Buffer<i32>,
    pub coarse: Buffer<f64>,
    pub dims0: g0::SdfTwoLevelDims,
    pub geom0: g0::SdfTwoLevelGeom_lay_F64,
    pub dims2: g2::SdfTwoLevelDims,
    pub geom2: g2::SdfTwoLevelGeom_lay_F64,
}

impl BrickBuffersF64 {
    pub fn from_artifact(rt: &Runtime, brick: &SdfBrickArtifact) -> Result<Self, String> {
        let m = &brick.meta;
        let pool_f64: Vec<f64> = if brick.pool.is_empty() {
            let e = m.block_size.max(4) + 2;
            vec![0.0; e * e * e]
        } else {
            brick.pool.iter().map(|&v| v as f64).collect()
        };
        let coarse_f64: Vec<f64> = brick.coarse.iter().map(|&v| v as f64).collect();
        Self::from_slices(rt, m, &pool_f64, &brick.slots, &coarse_f64)
    }

    pub fn from_slices(
        rt: &Runtime,
        m: &lam_artifacts::SdfBrickMeta,
        pool_f64: &[f64],
        slots_i32: &[i32],
        coarse_f64: &[f64],
    ) -> Result<Self, String> {
        let pool = rt.buffer_from_slice(pool_f64).map_err(|e| e.to_string())?;
        let slots = rt.buffer_from_slice(slots_i32).map_err(|e| e.to_string())?;
        let coarse = rt.buffer_from_slice(coarse_f64).map_err(|e| e.to_string())?;

        let dims0 = g0::SdfTwoLevelDims {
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
        let geom0 = g0::SdfTwoLevelGeom_lay_F64 {
            fineOrigin: g0::Vec3_F64 {
                x: m.origin[0],
                y: m.origin[1],
                z: m.origin[2],
            },
            fineSpacing: g0::Vec3_F64 {
                x: m.spacing[0],
                y: m.spacing[1],
                z: m.spacing[2],
            },
            coarseOrigin: g0::Vec3_F64 {
                x: m.coarse.origin[0],
                y: m.coarse.origin[1],
                z: m.coarse.origin[2],
            },
            coarseSpacing: g0::Vec3_F64 {
                x: m.coarse.spacing[0],
                y: m.coarse.spacing[1],
                z: m.coarse.spacing[2],
            },
            symValue: m.sym_value,
        };
        let dims2 = g2::SdfTwoLevelDims {
            nx: dims0.nx,
            ny: dims0.ny,
            nz: dims0.nz,
            blockSize: dims0.blockSize,
            bdx: dims0.bdx,
            bdy: dims0.bdy,
            bdz: dims0.bdz,
            cnx: dims0.cnx,
            cny: dims0.cny,
            cnz: dims0.cnz,
            symAxis: dims0.symAxis,
        };
        let geom2 = g2::SdfTwoLevelGeom_lay_F64 {
            fineOrigin: g2::Vec3_F64 {
                x: m.origin[0],
                y: m.origin[1],
                z: m.origin[2],
            },
            fineSpacing: g2::Vec3_F64 {
                x: m.spacing[0],
                y: m.spacing[1],
                z: m.spacing[2],
            },
            coarseOrigin: g2::Vec3_F64 {
                x: m.coarse.origin[0],
                y: m.coarse.origin[1],
                z: m.coarse.origin[2],
            },
            coarseSpacing: g2::Vec3_F64 {
                x: m.coarse.spacing[0],
                y: m.coarse.spacing[1],
                z: m.coarse.spacing[2],
            },
            symValue: m.sym_value,
        };
        Ok(Self {
            pool,
            slots,
            coarse,
            dims0,
            geom0,
            dims2,
            geom2,
        })
    }
}

/// Packs 3D `HwgGridCell` array for time-domain `hullwave_grad_td` (F64).
pub fn pack_grid_cells_td_f64(spec: &TankGridSpec) -> Vec<gtd::HwgGridCell_lay_F64> {
    let v3 = |p: g0::Vec3_F64| gtd::Vec3_F64 {
        x: p.x,
        y: p.y,
        z: p.z,
    };
    pack_grid_cells_0dof(spec)
        .into_iter()
        .map(|c| gtd::HwgGridCell_lay_F64 {
            pos: v3(c.pos),
            wCell: v3(c.wCell),
            dFace: v3(c.dFace),
            dPlus: v3(c.dPlus),
            dSpan: v3(c.dSpan),
            sMid: gtd::Complex_F64 {
                re: c.sMid.re,
                im: c.sMid.im,
            },
            bMask: v3(c.bMask),
            eMask: v3(c.eMask),
            fMask: v3(c.fMask),
            epsF: v3(c.epsF),
        })
        .collect()
}

/// Packs 3D `HwgGridCell` array for time-domain `hullwave_grad_td` (native F32).
pub fn pack_grid_cells_td_f32(spec: &TankGridSpec) -> Vec<gtd::HwgGridCell_lay_F32> {
    let v3 = |p: g0::Vec3_F64| gtd::Vec3 {
        x: p.x as f32,
        y: p.y as f32,
        z: p.z as f32,
    };
    pack_grid_cells_0dof(spec)
        .into_iter()
        .map(|c| gtd::HwgGridCell_lay_F32 {
            pos: v3(c.pos),
            wCell: v3(c.wCell),
            dFace: v3(c.dFace),
            dPlus: v3(c.dPlus),
            dSpan: v3(c.dSpan),
            sMid: gtd::Complex {
                re: c.sMid.re as f32,
                im: c.sMid.im as f32,
            },
            bMask: v3(c.bMask),
            eMask: v3(c.eMask),
            fMask: v3(c.fMask),
            epsF: v3(c.epsF),
        })
        .collect()
}

/// Packs 2D free-surface Fornberg stencil & sponge `HwgFsCell` table for time-domain `hullwave_grad_td`
/// (skips steady Kelvin DtN matrix inversion). Returns `(fs_cells_f64, wsig)`.
pub fn pack_fs_cells_td_f64(
    spec: &TankGridSpec,
) -> Result<(Vec<gtd::HwgFsCell_lay_F64>, [f64; 5]), String> {
    spec.validate()?;
    let (nx, ny, _) = spec.dims();
    let (wx1, wx4, _, _) = build_shift3d_stencil_1d(&spec.x)?;
    let (wy1, wy4, _, _) = build_shift3d_stencil_1d(&spec.y)?;
    let wsig = build_wsig(&spec.sig)?;
    let nu = relaxation_coeff(
        &spec.x,
        &spec.y,
        spec.nu_max,
        spec.sponge_xmin,
        spec.sponge_xmax,
        spec.sponge_ymin,
        spec.sponge_ymax,
    );
    let mut out = Vec::with_capacity(nx * ny);
    for ix in 0..nx {
        for iy in 0..ny {
            let idx = ix * ny + iy;
            out.push(gtd::HwgFsCell_lay_F64 {
                pos: gtd::Complex_F64 {
                    re: spec.x[ix],
                    im: spec.y[iy],
                },
                sW: 1.0,
                nu: nu[idx],
                d1Xm2: wx1[ix][0],
                d1Xm1: wx1[ix][1],
                d1X0: wx1[ix][2],
                d1Xp1: wx1[ix][3],
                d1Xp2: wx1[ix][4],
                d4Xm2: wx4[ix][0],
                d4Xm1: wx4[ix][1],
                d4X0: wx4[ix][2],
                d4Xp1: wx4[ix][3],
                d4Xp2: wx4[ix][4],
                d1Ym2: wy1[iy][0],
                d1Ym1: wy1[iy][1],
                d1Y0: wy1[iy][2],
                d1Yp1: wy1[iy][3],
                d1Yp2: wy1[iy][4],
                d4Ym2: wy4[iy][0],
                d4Ym1: wy4[iy][1],
                d4Y0: wy4[iy][2],
                d4Yp1: wy4[iy][3],
                d4Yp2: wy4[iy][4],
            });
        }
    }
    Ok((out, wsig))
}

/// Native-F32 counterpart of [`pack_fs_cells_td_f64`].
pub fn pack_fs_cells_td_f32(
    spec: &TankGridSpec,
) -> Result<(Vec<gtd::HwgFsCell_lay_F32>, [f32; 5]), String> {
    let (cells64, wsig64) = pack_fs_cells_td_f64(spec)?;
    let cells32 = cells64
        .into_iter()
        .map(|c| gtd::HwgFsCell_lay_F32 {
            pos: gtd::Complex {
                re: c.pos.re as f32,
                im: c.pos.im as f32,
            },
            sW: c.sW as f32,
            nu: c.nu as f32,
            d1Xm2: c.d1Xm2 as f32,
            d1Xm1: c.d1Xm1 as f32,
            d1X0: c.d1X0 as f32,
            d1Xp1: c.d1Xp1 as f32,
            d1Xp2: c.d1Xp2 as f32,
            d4Xm2: c.d4Xm2 as f32,
            d4Xm1: c.d4Xm1 as f32,
            d4X0: c.d4X0 as f32,
            d4Xp1: c.d4Xp1 as f32,
            d4Xp2: c.d4Xp2 as f32,
            d1Ym2: c.d1Ym2 as f32,
            d1Ym1: c.d1Ym1 as f32,
            d1Y0: c.d1Y0 as f32,
            d1Yp1: c.d1Yp1 as f32,
            d1Yp2: c.d1Yp2 as f32,
            d4Ym2: c.d4Ym2 as f32,
            d4Ym1: c.d4Ym1 as f32,
            d4Y0: c.d4Y0 as f32,
            d4Yp1: c.d4Yp1 as f32,
            d4Yp2: c.d4Yp2 as f32,
        })
        .collect();
    let wsig32 = [
        wsig64[0] as f32,
        wsig64[1] as f32,
        wsig64[2] as f32,
        wsig64[3] as f32,
        wsig64[4] as f32,
    ];
    Ok((cells32, wsig32))
}
