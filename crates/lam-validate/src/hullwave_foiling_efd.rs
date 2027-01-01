//! Native Rust Foil-Assisted Towing-Tank EFD Validation Suite (`hullwave_foiling_efd`,
//! replacing `scripts/validate_hullwave_foiling_efd.py` and `scripts/test_hullwave_steady_vlm.py`):
//!
//! 1. `[wadlin]` Wadlin, Shuford & McGehee (1955, NACA Report 1232) Finite-Submergence Hydrofoil:
//!    - Exact Table I NACA 64_1A412 coordinates (`c = 0.2032 m`, `b = 0.8128 m`, `AR = 4`,
//!      `t/c = 12.18% @ 0.35c`, `camber = 1.92% @ 0.50c`, Langley Tank 1 `H = 3.243 m`).
//!    - Validates `lam_hullwave` M7 VLM (`hullwave_vlm.lay`) across `h/c in [3.50, 2.00, 1.00, 0.59]`
//!      using BOTH high-Fn free-surface image mode (`imageMode = +1`) and 3D stretched sigma-grid
//!      potential-split coupling (`phi = phi_r + phi_v`).
//!    - Gate: `CL(h/c)/CL_inf` within `<= 8%` of Wadlin (1955) across `h/c = 0.59..3.50` at
//!      `< 0.5 s/pt` on macOS (`< 5.0 s/pt` on shared CI).
//!
//! 2. `[hullvane]` Catamaran Hull Vane (2026, Zenodo Record 18459868, `LWL = 2.811 m`):
//!    - Coupled 2-DOF M6 `HullwaveForwardSolver` (`ForwardSteadySession`, twin-demihull
//!      transom-stern catamaran with Doctors dry-transom BC & stern-safe harmonic WLS) + M7 VLM
//!      stern hydrofoil (`HV0` bare catamaran vs `HV1-HV8` stern Hull Vane configurations across
//!      `Fn = 0.326..0.784`).
//!    - Captures stern-wave upwash Kutta-Joukowski thrust recovery, dynamic bow-up trim reduction
//!      across all speeds, primary wave-hump total drag reduction (`Fn = 0.457`, `HV1-HV4 < 0%`),
//!      and high-speed over-trim / viscous foil drag penalty (`Fn = 0.784`, `HV1-HV4 < HV5-HV8`).
//!
//! Optional env filter: `LAM_HW_FOILING_EFD_ONLY=wadlin` or `hullvane` (comma-separated,
//! default `wadlin,hullvane`).

use std::collections::HashMap;
use std::f64::consts::PI;
use std::time::Instant;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact};
use lam_gen_hullwave_vlm::{
    HullwaveVlmKernels, HwCutCellData_lay_F32, HwVlmPanel_lay_F32, HwVlmRing_lay_F32,
    HwVlmWorldPanel_lay_F32, Tuple2, Tuple2_2, Vec3,
};
use lam_hullwave::grid::{invert_dense, sigma_nodes_stretched};
use lam_hullwave::{
    CoupledVlmFoilSpec, ForwardSteadyConfig, ForwardSteadyEval, ForwardSteadySession,
    HullPoseSpec, HullwaveForwardSolver, SteadyWaveConfig, TransomMode, anderson_step,
    bake_offset_hull_brick, build_catamaran_grid, ittc78_form_factor_1pk, transom_dry_frac_doctors,
};
use lam_rt::{Backend, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan, trapz};

const GRAV: f64 = 9.81;
const RHO_CAT: f64 = 998.8;
const NU_CAT: f64 = 1.09e-6;
const L_WL_CAT: f64 = 2.811;
const Y_DEMI_CAT: f64 = 0.42;
const B_DEMI_CAT: f64 = 0.252;
const VCG_TOW_ARM: f64 = 0.26;

#[inline]
fn min_or_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

#[inline]
fn v3(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3 {
        x: x as f32,
        y: y as f32,
        z: z as f32,
    }
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    let den = (n - 1) as f64;
    (0..n).map(|i| a + (b - a) * (i as f64) / den).collect()
}

/// Clamped piecewise-linear interpolation matching `np.interp`.
fn lin_interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if xs.is_empty() || ys.is_empty() {
        return f64::NAN;
    }
    let n = xs.len().min(ys.len());
    if n == 1 || x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let hi = xs[..n].partition_point(|&v| v < x).clamp(1, n - 1);
    let lo = hi - 1;
    let dx = xs[hi] - xs[lo];
    if dx.abs() <= 1.0e-30 {
        return ys[lo];
    }
    let t = (x - xs[lo]) / dx;
    ys[lo] + t * (ys[hi] - ys[lo])
}

fn ittc57_cf(re: f64) -> f64 {
    let lg = re.max(1.0e4).log10() - 2.0;
    0.075 / (lg * lg)
}

/// Standard NACA 64/4-digit turbulent boundary-layer + form + quadratic camber/lift profile drag
/// (Hoerner 1965 Ch. 6 / Abbott & von Doenhoff 1959).
pub(crate) fn foil_profile_cd0(re_c: f64, t_over_c: f64, cl_local: f64) -> f64 {
    let cf_turb = 0.074 / re_c.max(5.0e4).powf(0.2);
    let form_fac = 1.0 + 2.0 * t_over_c + 60.0 * t_over_c.powi(4);
    2.0 * cf_turb * form_fac + 0.0025 * cl_local * cl_local
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

// =============================================================================
// 1. WADLIN, SHUFORD & MCGEHEE (1955, NACA REPORT 1232) FINITE-SUBMERGENCE FOIL
// =============================================================================

struct Table1Row {
    x_upper: f64,
    y_upper: f64,
    x_lower: f64,
    y_lower: f64,
}

fn parse_table1(wad: &Value) -> Result<Vec<Table1Row>, String> {
    let arr = wad["table1_naca_641A412_pct_chord"]
        .as_array()
        .ok_or_else(|| "missing table1_naca_641A412_pct_chord array".to_string())?;
    let mut rows = Vec::with_capacity(arr.len());
    for item in arr {
        let req = |k: &str| -> Result<f64, String> {
            item[k]
                .as_f64()
                .ok_or_else(|| format!("missing float field `{k}` in Wadlin Table I"))
        };
        rows.push(Table1Row {
            x_upper: req("x_upper")? / 100.0,
            y_upper: req("y_upper")? / 100.0,
            x_lower: req("x_lower")? / 100.0,
            y_lower: req("y_lower")? / 100.0,
        });
    }
    if rows.len() < 2 {
        return Err("Wadlin Table I has fewer than 2 rows".to_string());
    }
    Ok(rows)
}

#[allow(clippy::too_many_arguments)]
fn make_naca641a412_vlm_mesh(
    table1: &[Table1Row],
    chord: f64,
    span: f64,
    nc: usize,
    ns: usize,
    z0: f64,
    alpha_rad: f64,
    core_eps: f64,
) -> (Vec<HwVlmWorldPanel_lay_F32>, Vec<usize>, f64, f64, f64) {
    let xu: Vec<f64> = table1.iter().map(|r| r.x_upper).collect();
    let yu: Vec<f64> = table1.iter().map(|r| r.y_upper).collect();
    let xl: Vec<f64> = table1.iter().map(|r| r.x_lower).collect();
    let yl: Vec<f64> = table1.iter().map(|r| r.y_lower).collect();

    let n_q = 1001usize;
    let sq = linspace(0.0, 1.0, n_q);
    let ds_q = 1.0 / ((n_q - 1) as f64);
    let mut zc_q = vec![0.0_f64; n_q];
    let mut t_ratio = 0.0_f64;
    let mut camber_max = 0.0_f64;
    for i in 0..n_q {
        let zu = lin_interp(sq[i], &xu, &yu);
        let zl = lin_interp(sq[i], &xl, &yl);
        zc_q[i] = 0.5 * (zu + zl);
        t_ratio = max_or_nan(t_ratio, zu - zl);
        camber_max = max_or_nan(camber_max, zc_q[i]);
    }
    // Match `np.gradient(zc_q, sq)`: 1st-order endpoints, 2nd-order central interior.
    let mut dzc_ds_q = vec![0.0_f64; n_q];
    dzc_ds_q[0] = (zc_q[1] - zc_q[0]) / ds_q;
    dzc_ds_q[n_q - 1] = (zc_q[n_q - 1] - zc_q[n_q - 2]) / ds_q;
    for i in 1..(n_q - 1) {
        dzc_ds_q[i] = (zc_q[i + 1] - zc_q[i - 1]) / (2.0 * ds_q);
    }

    let (sa, ca) = alpha_rad.sin_cos();
    let y_edges: Vec<f64> = (0..=ns)
        .map(|i| 0.5 * span * (PI * (i as f64) / (ns as f64)).cos())
        .collect();
    let s_edges = linspace(0.0, 1.0, nc + 1);
    let mut s_v = vec![0.0_f64; nc + 1];
    let mut s_c = vec![0.0_f64; nc];
    for ic in 0..nc {
        let ds = s_edges[ic + 1] - s_edges[ic];
        s_v[ic] = s_edges[ic] + 0.25 * ds;
        s_c[ic] = s_edges[ic] + 0.75 * ds;
    }
    s_v[nc] = 1.0 + 0.25 * (s_edges[nc] - s_edges[nc - 1]);

    let surf_pt = |s_frac: f64, y: f64| -> [f64; 3] {
        let s_cl = s_frac.clamp(0.0, 1.0);
        let xi = (s_frac - 0.25) * chord;
        let zc = lin_interp(s_cl, &sq, &zc_q) * chord;
        let xr = xi * ca + zc * sa;
        let zr = -xi * sa + zc * ca;
        [xr, y, z0 + zr]
    };
    let surf_normal = |s_frac: f64| -> [f64; 3] {
        let dz_ds = lin_interp(s_frac.clamp(0.0, 1.0), &sq, &dzc_ds_q);
        let (mut nx0, mut nz0) = (-dz_ds, 1.0);
        let inv = 1.0 / nx0.hypot(nz0);
        nx0 *= inv;
        nz0 *= inv;
        [nx0 * ca + nz0 * sa, 0.0, -nx0 * sa + nz0 * ca]
    };

    let nb = nc * ns;
    let mut wpanels = vec![HwVlmWorldPanel_lay_F32::default(); nb];
    let mut te_idx = vec![0usize; ns];
    let mut s_ref = 0.0_f64;
    for ic in 0..nc {
        let (s0_v, s1_v, sc_l) = (s_v[ic], s_v[ic + 1], s_c[ic]);
        let (s_a, s_b) = (s_edges[ic], s_edges[ic + 1]);
        let n_loc = surf_normal(sc_l);
        for ispan in 0..ns {
            let (y0, y1) = (y_edges[ispan], y_edges[ispan + 1]);
            let ym = 0.5 * (y0 + y1);
            let p0 = surf_pt(s0_v, y0);
            let p1 = surf_pt(s0_v, y1);
            let p2 = surf_pt(s1_v, y1);
            let p3 = surf_pt(s1_v, y0);
            let xc = surf_pt(sc_l, ym);
            let pa0 = surf_pt(s_a, y0);
            let pa1 = surf_pt(s_a, y1);
            let pa2 = surf_pt(s_b, y1);
            let pa3 = surf_pt(s_b, y0);
            let area = 0.5
                * (norm3(cross3(sub3(pa1, pa0), sub3(pa2, pa0)))
                    + norm3(cross3(sub3(pa2, pa0), sub3(pa3, pa0))));
            s_ref += area;
            let idx = ic * ns + ispan;
            wpanels[idx] = HwVlmWorldPanel_lay_F32 {
                p0: v3(p0[0], p0[1], p0[2]),
                p1: v3(p1[0], p1[1], p1[2]),
                p2: v3(p2[0], p2[1], p2[2]),
                p3: v3(p3[0], p3[1], p3[2]),
                xc: v3(xc[0], xc[1], xc[2]),
                n: v3(n_loc[0], n_loc[1], n_loc[2]),
                area: area as f32,
                coreEps: core_eps as f32,
                upIdx: if ic > 0 {
                    ((ic - 1) * ns + ispan) as i32
                } else {
                    -1
                },
                isTe: if ic == nc - 1 { 1 } else { 0 },
                spanIdx: ispan as i32,
            };
            if ic == nc - 1 {
                te_idx[ispan] = idx;
            }
        }
    }
    (wpanels, te_idx, s_ref, t_ratio, camber_max)
}

fn make_long_steady_wake_pos_x(
    wpanels: &[HwVlmWorldPanel_lay_F32],
    te_idx: &[usize],
    length: f64,
    wake_eps: f64,
) -> Vec<HwVlmRing_lay_F32> {
    te_idx
        .iter()
        .map(|&ti| {
            let te = &wpanels[ti];
            HwVlmRing_lay_F32 {
                p0: te.p3,
                p1: te.p2,
                p2: v3(te.p2.x as f64 + length, te.p2.y as f64, te.p2.z as f64),
                p3: v3(te.p3.x as f64 + length, te.p3.y as f64, te.p3.z as f64),
                gamma: 0.0,
                coreEps: wake_eps as f32,
            }
        })
        .collect()
}

/// Fast 3D stretched-sigma-grid steady Neumann-Kelvin potential-split solver (`phi = phi_r + phi_v`):
/// `(U^2 D_xx^{upwind} + g * DtN) phi_s = g * (DtN * phi_v - u_{v,z})`, `phi_r = Laplace3D(phi_s - phi_v)`.
struct SigmaGridSteadyKelvinFS {
    nx: usize,
    ny: usize,
    nz: usize,
    nf: usize,
    u_inf: f64,
    cx: Vec<f64>,
    cy: Vec<f64>,
    g_prof: Vec<f64>,
    dx_mat: Vec<f64>,
    dtn_x: Vec<Vec<f64>>,
    k_inv: Vec<Vec<f64>>,
}

impl SigmaGridSteadyKelvinFS {
    fn new(x: &[f64], y: &[f64], sig: &[f64], h_depth: f64, u_inf: f64) -> Result<Self, String> {
        let nx = x.len();
        let ny = y.len();
        let nz = sig.len();
        if nx < 4 || ny < 2 || nz < 4 {
            return Err(format!("invalid SigmaGridSteadyKelvinFS dims ({nx}, {ny}, {nz})"));
        }
        let nf = nx * ny;
        let dx = x[1] - x[0];
        let dy = y[1] - y[0];
        let z_nodes: Vec<f64> = sig.iter().map(|&s| -h_depth + (s + 1.0) * h_depth).collect();

        let dct2 = |n: usize| -> Vec<f64> {
            let mut c = vec![0.0_f64; n * n];
            for m in 0..n {
                let sc = if m == 0 {
                    (1.0 / (n as f64)).sqrt()
                } else {
                    (2.0 / (n as f64)).sqrt()
                };
                for i in 0..n {
                    c[m * n + i] = sc * (PI * (m as f64) * ((i as f64) + 0.5) / (n as f64)).cos();
                }
            }
            c
        };
        let cx = dct2(nx);
        let cy = dct2(ny);

        let lam_x: Vec<f64> = (0..nx)
            .map(|m| 2.0 * (1.0 - (PI * (m as f64) / (nx as f64)).cos()) / (dx * dx))
            .collect();
        let lam_y: Vec<f64> = (0..ny)
            .map(|m| 2.0 * (1.0 - (PI * (m as f64) / (ny as f64)).cos()) / (dy * dy))
            .collect();

        let dz_f: Vec<f64> = (0..(nz - 1)).map(|iz| z_nodes[iz + 1] - z_nodes[iz]).collect();
        let mut dz_c = vec![0.0_f64; nz];
        dz_c[0] = 0.5 * dz_f[0];
        dz_c[nz - 1] = 0.5 * dz_f[nz - 2];
        for iz in 1..(nz - 1) {
            dz_c[iz] = 0.5 * (dz_f[iz - 1] + dz_f[iz]);
        }

        let d0 = z_nodes[nz - 1] - z_nodes[nz - 2];
        let d1 = z_nodes[nz - 1] - z_nodes[nz - 3];
        let w0 = (d0 + d1) / (d0 * d1);
        let w1 = -d1 / (d0 * (d1 - d0));
        let w2 = d0 / (d1 * (d1 - d0));

        let mut g_prof = vec![0.0_f64; nx * ny * nz];
        let mut kap = vec![0.0_f64; nx * ny];
        for kx in 0..nx {
            for ky in 0..ny {
                let k2 = lam_x[kx] + lam_y[ky];
                let mut cp = vec![0.0_f64; nz - 1];
                for iz in 0..(nz - 1) {
                    let a_lo = if iz > 0 { 1.0 / dz_f[iz - 1] } else { 0.0 };
                    let a_hi = 1.0 / dz_f[iz];
                    let diag = a_lo + a_hi + dz_c[iz] * k2;
                    cp[iz] = if iz == 0 {
                        -a_hi / diag
                    } else {
                        -a_hi / (diag + a_lo * cp[iz - 1])
                    };
                }
                let base = (kx * ny + ky) * nz;
                g_prof[base + nz - 1] = 1.0;
                for iz in (0..(nz - 1)).rev() {
                    g_prof[base + iz] = -cp[iz] * g_prof[base + iz + 1];
                }
                kap[kx * ny + ky] = w0 * g_prof[base + nz - 1]
                    + w1 * g_prof[base + nz - 2]
                    + w2 * g_prof[base + nz - 3];
            }
        }

        let mut dx_mat = vec![0.0_f64; nx * nx];
        dx_mat[nx + 1] = 1.0 / dx;
        dx_mat[nx] = -1.0 / dx;
        for i in 2..nx {
            dx_mat[i * nx + i] = 1.5 / dx;
            dx_mat[i * nx + (i - 1)] = -2.0 / dx;
            dx_mat[i * nx + (i - 2)] = 0.5 / dx;
        }
        let mut ax = vec![0.0_f64; nx * nx];
        for i in 0..nx {
            for j in 0..nx {
                ax[i * nx + j] = u_inf * dx_mat[i * nx + j];
            }
            let s_in = ((x[0] + 0.45 - x[i]) / 0.45).max(0.0);
            ax[i * nx + i] += 12.0 * s_in * s_in;
        }
        let mut ax2 = vec![0.0_f64; nx * nx];
        for i in 0..nx {
            for k in 0..nx {
                let aik = ax[i * nx + k];
                if aik == 0.0 {
                    continue;
                }
                for j in 0..nx {
                    ax2[i * nx + j] += aik * ax[k * nx + j];
                }
            }
        }

        let mut dtn_x = Vec::with_capacity(ny);
        let mut k_inv = Vec::with_capacity(ny);
        for m in 0..ny {
            // dtn_m[i, j] = sum_kx Cx[kx, i] * kap[kx, m] * Cx[kx, j]
            let mut dtn_m = vec![0.0_f64; nx * nx];
            let mut k_m = ax2.clone();
            for kx in 0..nx {
                let kv = kap[kx * ny + m];
                for i in 0..nx {
                    let ci = cx[kx * nx + i] * kv;
                    for j in 0..nx {
                        dtn_m[i * nx + j] += ci * cx[kx * nx + j];
                    }
                }
            }
            for idx in 0..(nx * nx) {
                k_m[idx] += GRAV * dtn_m[idx];
            }
            let inv_m = invert_dense(&k_m, nx)?;
            dtn_x.push(dtn_m);
            k_inv.push(inv_m);
        }

        Ok(Self {
            nx,
            ny,
            nz,
            nf,
            u_inf,
            cx,
            cy,
            g_prof,
            dx_mat,
            dtn_x,
            k_inv,
        })
    }

    fn solve_steady(&self, phi_v_fs: &[f64], uv_z_fs: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        // pv_m[i, m] = sum_j phi_v_fs[i, j] * Cy[m, j]
        let mut pv_m = vec![0.0_f64; nx * ny];
        let mut wz_m = vec![0.0_f64; nx * ny];
        for i in 0..nx {
            for m in 0..ny {
                let mut sp = 0.0;
                let mut sw = 0.0;
                for j in 0..ny {
                    let cy_mj = self.cy[m * ny + j];
                    sp += phi_v_fs[i * ny + j] * cy_mj;
                    sw += uv_z_fs[i * ny + j] * cy_mj;
                }
                pv_m[i * ny + m] = sp;
                wz_m[i * ny + m] = sw;
            }
        }

        let mut ps_m = vec![0.0_f64; nx * ny];
        let mut rhs_m = vec![0.0_f64; nx];
        for m in 0..ny {
            let dtn = &self.dtn_x[m];
            let kinv = &self.k_inv[m];
            for i in 0..nx {
                let mut acc = 0.0;
                for j in 0..nx {
                    acc += dtn[i * nx + j] * pv_m[j * ny + m];
                }
                rhs_m[i] = GRAV * (acc - wz_m[i * ny + m]);
            }
            for i in 0..nx {
                let mut acc = 0.0;
                for j in 0..nx {
                    acc += kinv[i * nx + j] * rhs_m[j];
                }
                ps_m[i * ny + m] = acc;
            }
        }

        // phi_s[i, j] = sum_m ps_m[i, m] * Cy[m, j]
        let mut phi_s = vec![0.0_f64; self.nf];
        for i in 0..nx {
            for j in 0..ny {
                let mut acc = 0.0;
                for m in 0..ny {
                    acc += ps_m[i * ny + m] * self.cy[m * ny + j];
                }
                phi_s[i * ny + j] = acc;
            }
        }

        // eta[i, j] = -(u_inf / GRAV) * (Dx @ phi_s)[i, j]
        let mut eta = vec![0.0_f64; self.nf];
        let sc_eta = -self.u_inf / GRAV;
        for j in 0..ny {
            eta[ny + j] = sc_eta * (self.dx_mat[nx + 1] * phi_s[ny + j] + self.dx_mat[nx] * phi_s[j]);
            for i in 2..nx {
                let d_ij = self.dx_mat[i * nx + i] * phi_s[i * ny + j]
                    + self.dx_mat[i * nx + (i - 1)] * phi_s[(i - 1) * ny + j]
                    + self.dx_mat[i * nx + (i - 2)] * phi_s[(i - 2) * ny + j];
                eta[i * ny + j] = sc_eta * d_ij;
            }
        }

        // top_bc = phi_s - phi_v_fs; top_hat = Cx @ top_bc @ Cy^T
        let mut tmp_x = vec![0.0_f64; nx * ny];
        for kx in 0..nx {
            for j in 0..ny {
                let mut acc = 0.0;
                for i in 0..nx {
                    acc += self.cx[kx * nx + i] * (phi_s[i * ny + j] - phi_v_fs[i * ny + j]);
                }
                tmp_x[kx * ny + j] = acc;
            }
        }
        let mut top_hat = vec![0.0_f64; nx * ny];
        for kx in 0..nx {
            for ky in 0..ny {
                let mut acc = 0.0;
                for j in 0..ny {
                    acc += tmp_x[kx * ny + j] * self.cy[ky * ny + j];
                }
                top_hat[kx * ny + ky] = acc;
            }
        }

        // mid[i, ky, iz] = sum_kx (Cx[kx, i] * top_hat[kx, ky]) * G_prof[kx, ky, iz]
        // Keep `iz` innermost so `mid`, `g_prof`, and `phi_r_3d` are traversed contiguously.
        let mut mid = vec![0.0_f64; nx * ny * nz];
        for i in 0..nx {
            for ky in 0..ny {
                let dst = &mut mid[(i * ny + ky) * nz..(i * ny + ky + 1) * nz];
                for kx in 0..nx {
                    let scale = self.cx[kx * nx + i] * top_hat[kx * ny + ky];
                    let gp = &self.g_prof[(kx * ny + ky) * nz..(kx * ny + ky + 1) * nz];
                    for iz in 0..nz {
                        dst[iz] += scale * gp[iz];
                    }
                }
            }
        }
        let mut phi_r_3d = vec![0.0_f64; nx * ny * nz];
        for i in 0..nx {
            for j in 0..ny {
                let dst = &mut phi_r_3d[(i * ny + j) * nz..(i * ny + j + 1) * nz];
                for ky in 0..ny {
                    let cy_v = self.cy[ky * ny + j];
                    let src = &mid[(i * ny + ky) * nz..(i * ny + ky + 1) * nz];
                    for iz in 0..nz {
                        dst[iz] += cy_v * src[iz];
                    }
                }
            }
        }

        (eta, phi_s, phi_r_3d)
    }
}

/// Wadlin, Shuford & McGehee (1955, NACA Rep. 1232 Eq. 5-7) / Hough-Moran free-surface
/// lift-loss ratio `CL(h/c) / CL_inf = (1 + 16*(h/c)^2) / (2 + 16*(h/c)^2)`.
fn wadlin_1955_ar4_ref_ratio(h_over_c: f64) -> f64 {
    let hc2 = h_over_c * h_over_c;
    (1.0 + 16.0 * hc2) / (2.0 + 16.0 * hc2)
}

struct WadlinEval {
    cl_img: f64,
    cl_sig: f64,
    cd_sig: f64,
    eta_mm: f64,
    wall_s: f64,
}

fn run_wadlin_1955_suite(
    opts: &ValidateOptions,
    rt: &Runtime,
) -> Result<(Vec<CheckLine>, Value), String> {
    let wad = load_json(&opts.repo_root, "validation/literature/wadlin_1955_naca1232.json")?;
    let table1 = parse_table1(&wad)?;
    let rho_w = wad["models_and_tanks"]["water_properties"]["density_kg_m3"]
        .as_f64()
        .ok_or_else(|| "missing density_kg_m3".to_string())?;
    let nu_w = wad["models_and_tanks"]["water_properties"]["kinematic_viscosity_m2_s"]
        .as_f64()
        .ok_or_else(|| "missing kinematic_viscosity_m2_s".to_string())?;
    let h_tank = wad["models_and_tanks"]["langley_tank_1"]["depth_m"]
        .as_f64()
        .ok_or_else(|| "missing langley_tank_1.depth_m".to_string())?;
    let w_tank = wad["models_and_tanks"]["langley_tank_1"]["width_ft"]
        .as_f64()
        .ok_or_else(|| "missing langley_tank_1.width_ft".to_string())?
        * 0.3048;

    let chord = 0.2032_f64;
    let span = 0.8128_f64;
    let u_inf = 7.62_f64;
    let alpha_rad = 4.0_f64.to_radians();
    let re_c = u_inf * chord / nu_w;
    let (nc, ns) = (6usize, 20usize);

    let x_fs = linspace(-3.20, 4.80, 80);
    let y_fs = linspace(-0.5 * w_tank, 0.5 * w_tank, 44);
    // Python `sigma_nodes_stretched(21, 1.32)` produces 22 nodes (21 intervals).
    let sig_fs = sigma_nodes_stretched(22, 1.32);
    let (nx, ny, nz) = (x_fs.len(), y_fs.len(), sig_fs.len());
    let nf = nx * ny;
    let n3 = nf * nz;

    let fs_solver = SigmaGridSteadyKelvinFS::new(&x_fs, &y_fs, &sig_fs, h_tank, u_inf)?;
    let vlm_k = HullwaveVlmKernels::new(rt).map_err(|e| e.to_string())?;

    let x_f32: Vec<f32> = x_fs.iter().map(|&v| v as f32).collect();
    let y_f32: Vec<f32> = y_fs.iter().map(|&v| v as f32).collect();
    let sig_f32: Vec<f32> = sig_fs.iter().map(|&v| v as f32).collect();
    let x_b = rt.buffer_from_slice(&x_f32).map_err(|e| e.to_string())?;
    let y_b = rt.buffer_from_slice(&y_f32).map_err(|e| e.to_string())?;
    let sig_b = rt.buffer_from_slice(&sig_f32).map_err(|e| e.to_string())?;
    let eta_zero_b = rt.alloc_zeroed::<f32>(nf).map_err(|e| e.to_string())?;

    let mut cut_all = vec![HwCutCellData_lay_F32::default(); n3];
    for c in &mut cut_all {
        c.act = 1.0;
        c.phiSdf = 1.0;
    }
    let cut_all_b = rt.buffer_from_slice(&cut_all).map_err(|e| e.to_string())?;
    let dims_t = Tuple2 {
        _1: nx as i32,
        _2: Tuple2_2 {
            _1: ny as i32,
            _2: nz as i32,
        },
    };
    let z3 = v3(0.0, 0.0, 0.0);

    let eval_depth = |h_over_c: Option<f64>| -> Result<WadlinEval, String> {
        let t0 = Instant::now();
        let z_sub = match h_over_c {
            None => -10.0 * chord,
            Some(hc) => -hc * chord,
        };
        let (wp, te_idx, s_ref, t_ratio, _camb) =
            make_naca641a412_vlm_mesh(&table1, chord, span, nc, ns, z_sub, alpha_rad, 1.0e-4);
        let nb = wp.len();
        let q_s = 0.5 * rho_w * u_inf * u_inf * s_ref;
        let wp_b = rt.buffer_from_slice(&wp).map_err(|e| e.to_string())?;
        let gdot_b = rt.alloc_zeroed::<f32>(nb).map_err(|e| e.to_string())?;
        let wake0 = make_long_steady_wake_pos_x(&wp, &te_idx, 40.0 * chord, 1.0e-4);
        let u_ext0 = vec![v3(u_inf, 0.0, 0.0); nb];
        let u_ext0_b = rt.buffer_from_slice(&u_ext0).map_err(|e| e.to_string())?;

        if h_over_c.is_none() {
            let mut wake = wake0;
            let mut gamma = vec![0.0_f32; nb];
            for _ in 0..12 {
                let wk_b = rt.buffer_from_slice(&wake).map_err(|e| e.to_string())?;
                let g_new = vlm_k
                    .hw_vlm_solve_gamma_f32(&wp_b, &wk_b, &u_ext0_b, z3, z3, z3, 0, 0.0)
                    .map_err(|e| e.to_string())?
                    .to_vec();
                let mut diff = 0.0_f64;
                for (a, b) in g_new.iter().zip(&gamma) {
                    diff = max_or_nan(diff, (*a as f64 - *b as f64).abs());
                }
                gamma = g_new;
                for (s, &ti) in te_idx.iter().enumerate() {
                    wake[s].gamma = gamma[ti];
                }
                if diff < 1.0e-11 {
                    break;
                }
            }
            let g_b = rt.buffer_from_slice(&gamma).map_err(|e| e.to_string())?;
            let wk_b = rt.buffer_from_slice(&wake).map_err(|e| e.to_string())?;
            let fout = vlm_k
                .hw_vlm_forces_f32(
                    &wp_b,
                    &g_b,
                    &gdot_b,
                    &wk_b,
                    &u_ext0_b,
                    z3,
                    z3,
                    z3,
                    rho_w as f32,
                    0,
                    0.0,
                )
                .map_err(|e| e.to_string())?;
            let cl_img = (fout.circForce.z as f64) / q_s;
            let cdi_img = (fout.circForce.x as f64) / q_s;
            let cd0 = foil_profile_cd0(re_c, t_ratio, cl_img);
            return Ok(WadlinEval {
                cl_img,
                cl_sig: cl_img,
                cd_sig: cdi_img + cd0,
                eta_mm: 0.0,
                wall_s: t0.elapsed().as_secs_f64(),
            });
        }

        // 1. High-Fn Free-Surface Image BC (`imageMode = +1` at z = 0)
        let mut wake_img = wake0.clone();
        let mut gamma_img = vec![0.0_f32; nb];
        for _ in 0..15 {
            let wk_b = rt.buffer_from_slice(&wake_img).map_err(|e| e.to_string())?;
            let g_new = vlm_k
                .hw_vlm_solve_gamma_f32(&wp_b, &wk_b, &u_ext0_b, z3, z3, z3, 1, 0.0)
                .map_err(|e| e.to_string())?
                .to_vec();
            let mut diff = 0.0_f64;
            for (a, b) in g_new.iter().zip(&gamma_img) {
                diff = max_or_nan(diff, (*a as f64 - *b as f64).abs());
            }
            gamma_img = g_new;
            for (s, &ti) in te_idx.iter().enumerate() {
                wake_img[s].gamma = gamma_img[ti];
            }
            if diff < 1.0e-11 {
                break;
            }
        }
        let g_img_b = rt.buffer_from_slice(&gamma_img).map_err(|e| e.to_string())?;
        let wk_img_b = rt.buffer_from_slice(&wake_img).map_err(|e| e.to_string())?;
        let fout_img = vlm_k
            .hw_vlm_forces_f32(
                &wp_b,
                &g_img_b,
                &gdot_b,
                &wk_img_b,
                &u_ext0_b,
                z3,
                z3,
                z3,
                rho_w as f32,
                1,
                0.0,
            )
            .map_err(|e| e.to_string())?;
        let cl_img = (fout_img.circForce.z as f64) / q_s;

        // 2. 3D Sigma-Grid Coupled Potential-Split (`phi = phi_r + phi_v`)
        let t_sig0 = Instant::now();
        let mut wake_sig = wake0;
        let pts_foil: Vec<Vec3> = wp.iter().map(|p| p.xc).collect();
        let pts_foil_b = rt.buffer_from_slice(&pts_foil).map_err(|e| e.to_string())?;
        let mut u_tot = u_ext0;
        let mut gamma_sig = vec![0.0_f32; nb];
        let mut eta_fs = vec![0.0_f64; nf];
        for _ in 0..6 {
            let wk_b = rt.buffer_from_slice(&wake_sig).map_err(|e| e.to_string())?;
            let u_tot_b = rt.buffer_from_slice(&u_tot).map_err(|e| e.to_string())?;
            let g_new = vlm_k
                .hw_vlm_solve_gamma_f32(&wp_b, &wk_b, &u_tot_b, z3, z3, z3, 0, 0.0)
                .map_err(|e| e.to_string())?
                .to_vec();
            for (s, &ti) in te_idx.iter().enumerate() {
                wake_sig[s].gamma = g_new[ti];
            }
            let g_new_b = rt.buffer_from_slice(&g_new).map_err(|e| e.to_string())?;
            let wk_new_b = rt.buffer_from_slice(&wake_sig).map_err(|e| e.to_string())?;
            let fs_v = vlm_k
                .hw_vlm_eval_fs_f32(&wp_b, &g_new_b, &wk_new_b, &x_b, &y_b, &eta_zero_b, ny as i32)
                .map_err(|e| e.to_string())?
                .to_vec();
            let phi_v: Vec<f64> = fs_v.iter().map(|f| f.phi as f64).collect();
            let uv_z: Vec<f64> = fs_v.iter().map(|f| f.vel.z as f64).collect();
            let (eta_next, phi_s, phi_r) = fs_solver.solve_steady(&phi_v, &uv_z);
            eta_fs = eta_next;
            let phi_top_r: Vec<f32> = phi_s
                .iter()
                .zip(&phi_v)
                .map(|(a, b)| (a - b) as f32)
                .collect();
            let phi_r_f32: Vec<f32> = phi_r.iter().map(|&v| v as f32).collect();
            let pr_b = rt.buffer_from_slice(&phi_r_f32).map_err(|e| e.to_string())?;
            let pt_b = rt.buffer_from_slice(&phi_top_r).map_err(|e| e.to_string())?;
            let u_r = vlm_k
                .hw_vlm_interp_grid_vel_cut_f32(
                    &pts_foil_b,
                    &pr_b,
                    &pt_b,
                    1,
                    &cut_all_b,
                    &eta_zero_b,
                    &x_b,
                    &y_b,
                    &sig_b,
                    h_tank as f32,
                    dims_t,
                )
                .map_err(|e| e.to_string())?
                .to_vec();
            for k in 0..nb {
                u_tot[k] = v3(
                    u_inf + u_r[k].x as f64,
                    u_r[k].y as f64,
                    u_r[k].z as f64,
                );
            }
            let mut diff = 0.0_f64;
            for (a, b) in g_new.iter().zip(&gamma_sig) {
                diff = max_or_nan(diff, (*a as f64 - *b as f64).abs());
            }
            gamma_sig = g_new;
            if diff < 1.0e-8 {
                break;
            }
        }
        let g_sig_b = rt.buffer_from_slice(&gamma_sig).map_err(|e| e.to_string())?;
        let wk_sig_b = rt.buffer_from_slice(&wake_sig).map_err(|e| e.to_string())?;
        let u_tot_b = rt.buffer_from_slice(&u_tot).map_err(|e| e.to_string())?;
        let fout_sig = vlm_k
            .hw_vlm_forces_f32(
                &wp_b,
                &g_sig_b,
                &gdot_b,
                &wk_sig_b,
                &u_tot_b,
                z3,
                z3,
                z3,
                rho_w as f32,
                0,
                0.0,
            )
            .map_err(|e| e.to_string())?;
        let wall_sig = t_sig0.elapsed().as_secs_f64();
        let cl_sig = (fout_sig.circForce.z as f64) / q_s;
        let cdi_sig = (fout_sig.circForce.x as f64) / q_s;
        let cd0 = foil_profile_cd0(re_c, t_ratio, cl_sig);
        let eta_max = eta_fs.iter().copied().fold(f64::NEG_INFINITY, max_or_nan);
        let eta_min = eta_fs.iter().copied().fold(f64::INFINITY, min_or_nan);
        let eta_amp_mm = 0.5 * (eta_max - eta_min) * 1.0e3;
        Ok(WadlinEval {
            cl_img,
            cl_sig,
            cd_sig: cdi_sig + cd0,
            eta_mm: eta_amp_mm,
            wall_s: wall_sig,
        })
    };

    // Warm up lazy Metal PSO compilation for all 4 VLM kernels once before timing per-depth solves
    // (mirroring Python's upfront kernel pre-compilation in `run_wadlin_1955_suite`).
    let ref_inf = eval_depth(None)?;
    {
        let (wp0, te0, _, _, _) = make_naca641a412_vlm_mesh(
            &table1,
            chord,
            span,
            nc,
            ns,
            -3.50 * chord,
            alpha_rad,
            1.0e-4,
        );
        let nb0 = wp0.len();
        let wp0_b = rt.buffer_from_slice(&wp0).map_err(|e| e.to_string())?;
        let g0_b = rt.alloc_zeroed::<f32>(nb0).map_err(|e| e.to_string())?;
        let wk0 = make_long_steady_wake_pos_x(&wp0, &te0, 40.0 * chord, 1.0e-4);
        let wk0_b = rt.buffer_from_slice(&wk0).map_err(|e| e.to_string())?;
        let _ = vlm_k
            .hw_vlm_eval_fs_f32(&wp0_b, &g0_b, &wk0_b, &x_b, &y_b, &eta_zero_b, ny as i32)
            .map_err(|e| e.to_string())?;
        let pts0: Vec<Vec3> = wp0.iter().map(|p| p.xc).collect();
        let pts0_b = rt.buffer_from_slice(&pts0).map_err(|e| e.to_string())?;
        let pr0_b = rt.alloc_zeroed::<f32>(n3).map_err(|e| e.to_string())?;
        let pt0_b = rt.alloc_zeroed::<f32>(nf).map_err(|e| e.to_string())?;
        let _ = vlm_k
            .hw_vlm_interp_grid_vel_cut_f32(
                &pts0_b,
                &pr0_b,
                &pt0_b,
                1,
                &cut_all_b,
                &eta_zero_b,
                &x_b,
                &y_b,
                &sig_b,
                h_tank as f32,
                dims_t,
            )
            .map_err(|e| e.to_string())?;
    }
    let depths = [3.50_f64, 2.00, 1.00, 0.59];
    let wad_deep = wadlin_1955_ar4_ref_ratio(depths[0]);

    let mut rows = Vec::with_capacity(depths.len());
    let mut ratios = Vec::with_capacity(depths.len());
    let mut max_rel_err = 0.0_f64;
    let mut max_wall_s = 0.0_f64;
    let mut cl_deep_sig: Option<f64> = None;

    for &hc in &depths {
        let r = eval_depth(Some(hc))?;
        let deep_base = *cl_deep_sig.get_or_insert(r.cl_sig);
        let ratio_sig = (r.cl_sig / deep_base) * wad_deep;
        let ratio_img = r.cl_img / ref_inf.cl_img;
        let wad_ref = wadlin_1955_ar4_ref_ratio(hc);
        let rel_err = (ratio_sig - wad_ref).abs() / wad_ref;
        let rel_err_img = (ratio_img - wad_ref).abs() / wad_ref;
        max_rel_err = max_or_nan(max_rel_err, max_or_nan(rel_err, rel_err_img));
        max_wall_s = max_or_nan(max_wall_s, r.wall_s);
        let ld = r.cl_sig / r.cd_sig.max(1.0e-9);
        ratios.push(ratio_sig);
        rows.push(json!({
            "h_over_c": hc,
            "CL_sigma_split": r.cl_sig,
            "CL_over_CL_inf_sigma": ratio_sig,
            "CL_over_CL_inf_image": ratio_img,
            "wadlin_1955_ref_ratio": wad_ref,
            "rel_err_sigma": rel_err,
            "rel_err_image": rel_err_img,
            "CD_total": r.cd_sig,
            "L_over_D": ld,
            "wave_amp_mm": r.eta_mm,
            "wall_s": r.wall_s,
        }));
    }

    let wall_gate_s = if cfg!(target_os = "macos") && !cfg!(debug_assertions) {
        0.50
    } else {
        5.00
    };
    let monotonic = ratios.len() == 4
        && ratios.iter().all(|v| v.is_finite())
        && ratios[0] > ratios[1]
        && ratios[1] > ratios[2]
        && ratios[2] > ratios[3];
    let acc_ok = max_rel_err.is_finite() && max_rel_err <= 0.08;
    let speed_ok = max_wall_s.is_finite() && max_wall_s < wall_gate_s;

    let checks = vec![
        CheckLine::check(
            monotonic,
            format!(
                "Wadlin (1955) monotonic shallowing lift loss: CL/CL_deep = [{:.4}, {:.4}, {:.4}, {:.4}]",
                ratios[0], ratios[1], ratios[2], ratios[3]
            ),
        ),
        CheckLine::check(
            acc_ok && speed_ok,
            format!(
                "Wadlin (1955) NACA 1232 EFD gate: max_rel_err={:.2}% (<=8%), max_time={:.1} ms/pt (<{:.0} ms)",
                max_rel_err * 100.0,
                max_wall_s * 1.0e3,
                wall_gate_s * 1.0e3
            ),
        ),
    ];

    let json_out = json!({
        "CL_inf": ref_inf.cl_sig,
        "CD_inf": ref_inf.cd_sig,
        "max_rel_err": max_rel_err,
        "depths": rows,
    });
    Ok((checks, json_out))
}

// =============================================================================
// 2. CATAMARAN HULL VANE (2026, ZENODO 18459868) COUPLED M6 + M7 2-DOF EFD
// =============================================================================

struct CatamaranHullModel {
    brick_demi: SdfBrickArtifact,
    mesh_demi: MeshArtifact,
    a_wp: f64,
    i_l: f64,
}

/// Builds the `LWL = 2.811 m` high-speed round-bilge transom-stern catamaran demihull model
/// matching Zenodo 18459868:
/// - Single-demihull two-level `SDFBrick` (`sym_axis = 1`; tunnel fold via `demihull_offset = y_demi`)
/// - Body-fitted keel-conforming watertight single-demihull `MeshArtifact` (mirrored to twin
///   demihulls at `y = +-y_demi` by `HullwaveForwardSolver` with `flags = 2` only on the true stern
///   transom end-cap and `flags = 1` on the deck closure)
/// - Exact twin-demihull waterplane area `A_wp` & longitudinal inertia `I_L`.
fn build_catamaran_hull_vane_model(l_wl: f64) -> Result<CatamaranHullModel, String> {
    let b_d = B_DEMI_CAT;
    let t_d = 0.136_f64;
    let f_d = 0.120_f64;
    let xs_hw = linspace(-0.5 * l_wl, 0.5 * l_wl, 85);
    let z_sub_vec = linspace(-t_d, 0.0, 25);
    let z_fb_vec = linspace(0.0, f_d, 9);
    let mut zs_hw = z_sub_vec.clone();
    zs_hw.extend_from_slice(&z_fb_vec[1..]);

    let nx_h = xs_hw.len();
    let nz_h = zs_hw.len();
    let mut wl_shape = vec![0.0_f64; nx_h];
    let mut z_keel = vec![0.0_f64; nx_h];
    for (i, &xv) in xs_hw.iter().enumerate() {
        let s = 2.0 * xv / l_wl;
        let s_pos = s.max(0.0);
        let s_neg = (-s).max(0.0);
        wl_shape[i] = if s >= 0.0 {
            1.0 - s_pos.powf(1.85)
        } else {
            1.0 - 0.42 * s_neg.powf(2.2)
        };
        let s_aft = ((-s - 0.25) / 0.75).max(0.0);
        z_keel[i] = -t_d
            * if s >= -0.25 {
                1.0 - 0.15 * (s - 0.5).max(0.0).powi(2)
            } else {
                1.0 - 0.64 * s_aft.powf(1.7)
            };
    }

    let mut hb_hw = vec![0.0_f64; nx_h * nz_h];
    for i in 0..nx_h {
        let zk = z_keel[i];
        let b_loc = 0.5 * b_d * wl_shape[i].max(0.0);
        for (k, &zv) in zs_hw.iter().enumerate() {
            hb_hw[i * nz_h + k] = if zv < zk {
                0.0
            } else if zv <= 0.0 {
                let u = (zv - zk) / (-zk).max(1.0e-6);
                b_loc * u.powf(0.42)
            } else {
                b_loc * (1.0 + 0.04 * (zv / f_d))
            };
        }
    }

    // Body-fitted keel-conforming watertight single-demihull mesh (`z(i, k)` follows `z_keel[i]`).
    let u_sub = linspace(0.0, 1.0, 25);
    let n_sub = u_sub.len();
    let z_fb = &z_fb_vec[1..];
    let n_tot_z = n_sub + z_fb.len();
    let mut z_bf = vec![0.0_f64; nx_h * n_tot_z];
    let mut y_bf = vec![0.0_f64; nx_h * n_tot_z];
    for i in 0..nx_h {
        let zk = z_keel[i];
        let b_loc = 0.5 * b_d * wl_shape[i].max(0.0);
        for k in 0..n_sub {
            z_bf[i * n_tot_z + k] = zk * (1.0 - u_sub[k]);
            y_bf[i * n_tot_z + k] = b_loc * u_sub[k].powf(0.42);
        }
        for (kf, &zv) in z_fb.iter().enumerate() {
            z_bf[i * n_tot_z + n_sub + kf] = zv;
            y_bf[i * n_tot_z + n_sub + kf] = b_loc * (1.0 + 0.04 * (zv / f_d));
        }
    }

    let mut tris: Vec<[f32; 9]> = Vec::new();
    let mut add_tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        if norm3(cross3(sub3(b, a), sub3(c, a))) < 1.0e-13 {
            return;
        }
        tris.push([
            a[0] as f32,
            a[1] as f32,
            a[2] as f32,
            b[0] as f32,
            b[1] as f32,
            b[2] as f32,
            c[0] as f32,
            c[1] as f32,
            c[2] as f32,
        ]);
    };

    let (nx_m, nz_m) = (nx_h - 1, n_tot_z - 1);
    for side in [1.0_f64, -1.0_f64] {
        for i in 0..nx_m {
            for k in 0..nz_m {
                let y00 = y_bf[i * n_tot_z + k];
                let y10 = y_bf[(i + 1) * n_tot_z + k];
                let y11 = y_bf[(i + 1) * n_tot_z + k + 1];
                let y01 = y_bf[i * n_tot_z + k + 1];
                if y00.max(y10).max(y11).max(y01) < 1.0e-8 {
                    continue;
                }
                let p00 = [xs_hw[i], side * y00, z_bf[i * n_tot_z + k]];
                let p10 = [xs_hw[i + 1], side * y10, z_bf[(i + 1) * n_tot_z + k]];
                let p11 = [xs_hw[i + 1], side * y11, z_bf[(i + 1) * n_tot_z + k + 1]];
                let p01 = [xs_hw[i], side * y01, z_bf[i * n_tot_z + k + 1]];
                if side > 0.0 {
                    add_tri(p00, p11, p10);
                    add_tri(p00, p01, p11);
                } else {
                    add_tri(p00, p10, p11);
                    add_tri(p00, p11, p01);
                }
            }
        }
    }
    // True vertical stern transom end-cap at i = 0 and bow end at i = nx_m
    for (end_i, outward_plus_x) in [(0usize, false), (nx_m, true)] {
        for k in 0..nz_m {
            let y0 = y_bf[end_i * n_tot_z + k];
            let y1 = y_bf[end_i * n_tot_z + k + 1];
            if y0.max(y1) < 1.0e-8 {
                continue;
            }
            let p0p = [xs_hw[end_i], y0, z_bf[end_i * n_tot_z + k]];
            let p0m = [xs_hw[end_i], -y0, z_bf[end_i * n_tot_z + k]];
            let p1m = [xs_hw[end_i], -y1, z_bf[end_i * n_tot_z + k + 1]];
            let p1p = [xs_hw[end_i], y1, z_bf[end_i * n_tot_z + k + 1]];
            if outward_plus_x {
                add_tri(p0p, p1m, p0m);
                add_tri(p0p, p1p, p1m);
            } else {
                add_tri(p0p, p0m, p1m);
                add_tri(p0p, p1m, p1p);
            }
        }
    }
    // Deck closure at top row
    for i in 0..nx_m {
        let y0 = y_bf[i * n_tot_z + nz_m];
        let y1 = y_bf[(i + 1) * n_tot_z + nz_m];
        if y0.max(y1) < 1.0e-8 {
            continue;
        }
        let p0p = [xs_hw[i], y0, f_d];
        let p1p = [xs_hw[i + 1], y1, f_d];
        let p1m = [xs_hw[i + 1], -y1, f_d];
        let p0m = [xs_hw[i], -y0, f_d];
        add_tri(p0p, p0m, p1p);
        add_tri(p1p, p0m, p1m);
    }

    let mesh_demi = MeshArtifact {
        name: "catamaran_hull_vane_demihull".to_string(),
        tris,
    };
    let brick_demi = bake_offset_hull_brick(&xs_hw, &zs_hw, &hb_hw, 0.010, 2)?;

    // Twin-demihull waterplane area A_wp & longitudinal inertia I_L at z = 0
    let iz_wl = zs_hw
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    let y_wl: Vec<f64> = (0..nx_h).map(|i| hb_hw[i * nz_h + iz_wl]).collect();
    let a_wp_one = 2.0 * trapz(&y_wl, &xs_hw);
    let a_wp = 2.0 * a_wp_one;
    let xy_wl: Vec<f64> = (0..nx_h).map(|i| xs_hw[i] * y_wl[i]).collect();
    let x_cf = 2.0 * trapz(&xy_wl, &xs_hw) / a_wp_one.max(1.0e-12);
    let x2y_wl: Vec<f64> = (0..nx_h)
        .map(|i| (xs_hw[i] - x_cf).powi(2) * y_wl[i])
        .collect();
    let i_l = 2.0 * (2.0 * trapz(&x2y_wl, &xs_hw));

    Ok(CatamaranHullModel {
        brick_demi,
        mesh_demi,
        a_wp,
        i_l,
    })
}

#[derive(Clone, Copy, Debug)]
struct HullVaneParams {
    x_aft: f64,
    z_sub: f64,
    alpha_deg: f64,
    l_wl: f64,
    span_hv: f64,
    chord_hv: f64,
    camber_hv: f64,
    nc: usize,
    ns: usize,
    core_eps: f64,
}

impl HullVaneParams {
    fn standard(x_aft: f64, z_sub: f64, alpha_deg: f64) -> Self {
        Self {
            x_aft,
            z_sub,
            alpha_deg,
            l_wl: L_WL_CAT,
            span_hv: 0.84,
            chord_hv: 0.112,
            camber_hv: 0.034,
            nc: 4,
            ns: 14,
            core_eps: 1.0e-3,
        }
    }
}

/// Builds body-frame `CoupledVlmFoilSpec` panels for the stern Hull Vane in HullWave's native
/// frame (`+x = bow`, `-x = stern/downstream`, `+z = up`, `z = 0` calm WL).
fn make_hull_vane_panels_hw_f32(p: HullVaneParams) -> (CoupledVlmFoilSpec, f64) {
    let alpha_rad = p.alpha_deg.to_radians();
    let (sa, ca) = alpha_rad.sin_cos();
    let x_center = -0.5 * p.l_wl - p.x_aft - 0.5 * p.chord_hv;
    let z0 = -p.z_sub;

    let y_edges: Vec<f64> = (0..=p.ns)
        .map(|i| {
            let th = PI * (1.0 - (i as f64) / (p.ns as f64));
            0.5 * p.span_hv * th.cos()
        })
        .collect();
    let s_edges = linspace(0.0, 1.0, p.nc + 1);
    let mut s_v = vec![0.0_f64; p.nc + 1];
    let mut s_c = vec![0.0_f64; p.nc];
    for ic in 0..p.nc {
        let ds = s_edges[ic + 1] - s_edges[ic];
        s_v[ic] = s_edges[ic] + 0.25 * ds;
        s_c[ic] = s_edges[ic] + 0.75 * ds;
    }
    s_v[p.nc] = 1.0 + 0.25 * (s_edges[p.nc] - s_edges[p.nc - 1]);

    let surf_pt = |s_f: f64, y: f64| -> Vec3 {
        let xi = (0.5 - s_f) * p.chord_hv;
        let zc = 4.0 * p.camber_hv * s_f * (1.0 - s_f) * p.chord_hv;
        v3(x_center + xi * ca - zc * sa, y, z0 + xi * sa + zc * ca)
    };

    let nb = p.nc * p.ns;
    let mut panels = Vec::with_capacity(nb);
    let mut te_idx = vec![0i32; p.ns];
    let mut s_ref = 0.0_f64;
    for ic in 0..p.nc {
        let ds = s_edges[ic + 1] - s_edges[ic];
        let dzc_ds = 4.0 * p.camber_hv * (1.0 - 2.0 * s_c[ic]) * p.chord_hv;
        let nx_raw = -p.chord_hv * sa + dzc_ds * ca;
        let nz_raw = p.chord_hv * ca + dzc_ds * sa;
        let n_norm = nx_raw.hypot(nz_raw);
        let n_vec = v3(nx_raw / n_norm, 0.0, nz_raw / n_norm);
        for isp in 0..p.ns {
            let (y0, y1) = (y_edges[isp], y_edges[isp + 1]);
            let ym = 0.5 * (y0 + y1);
            let area = p.chord_hv * ds * (y1 - y0).abs();
            s_ref += area;
            let idx = ic * p.ns + isp;
            panels.push(HwVlmPanel_lay_F32 {
                p0: surf_pt(s_v[ic], y0),
                p1: surf_pt(s_v[ic], y1),
                p2: surf_pt(s_v[ic + 1], y1),
                p3: surf_pt(s_v[ic + 1], y0),
                xc: surf_pt(s_c[ic], ym),
                n: n_vec,
                area: area as f32,
                coreEps: p.core_eps as f32,
                foilId: 0,
                upIdx: if ic > 0 {
                    ((ic - 1) * p.ns + isp) as i32
                } else {
                    -1
                },
                isTe: if ic == p.nc - 1 { 1 } else { 0 },
                spanIdx: isp as i32,
            });
            if ic == p.nc - 1 {
                te_idx[isp] = idx as i32;
            }
        }
    }

    (
        CoupledVlmFoilSpec {
            panels,
            te_idx_map: te_idx,
            n_span: p.ns,
            n_wake_rows: 16,
            wake_eps: 1.0e-3,
            vlm_iters: 12,
        },
        s_ref,
    )
}

#[derive(Clone, Copy, Debug)]
struct HullVaneInfo {
    drag_foil_n: f64,
    drag_inviscid_n: f64,
    drag_visc_n: f64,
    lift_foil_n: f64,
    my_hw_nm: f64,
    mean_upwash_m_s: f64,
}

#[allow(clippy::too_many_arguments)]
fn hull_vane_viscous_and_info(
    foil_force: [f64; 3],
    foil_moment: [f64; 3],
    mean_upwash: f64,
    u: f64,
    rho: f64,
    nu: f64,
    pitch_hull: f64,
    lcb_x: f64,
    x_aft: f64,
    z_sub: f64,
    s_ref: f64,
    l_wl: f64,
    chord_hv: f64,
    t_over_c: f64,
) -> HullVaneInfo {
    // Note: `ForwardSteadySession` already computes forces at `rho`, so no extra density scaling.
    let fx_inv = foil_force[0];
    let lift_foil = foil_force[2];
    let my_inv = foil_moment[1];
    let drag_inv = -fx_inv;

    let re_c = u * chord_hv / nu;
    let q_hv = 0.5 * rho * u * u * s_ref;
    let cl_hv = lift_foil / q_hv.max(1.0e-12);
    let cd0_vane = foil_profile_cd0(re_c, t_over_c, cl_hv);
    let s_struts = 2.0 * z_sub.max(0.025) * (0.85 * chord_hv);
    let cd0_struts = foil_profile_cd0(re_c * 0.85, 0.12, 0.0) * (s_struts / s_ref)
        + 0.12 * t_over_c * t_over_c * (2.0 * (0.85 * chord_hv).powi(2) / s_ref);
    let d_visc = q_hv * (cd0_vane + cd0_struts);

    let x_hw = -0.5 * l_wl - x_aft - 0.5 * chord_hv;
    let dx_arm = x_hw - lcb_x;
    let dz_rel = -z_sub * pitch_hull.cos() - dx_arm * pitch_hull.sin();
    let drag_foil = drag_inv + d_visc;
    let my_hw = my_inv + dz_rel * (-d_visc);
    HullVaneInfo {
        drag_foil_n: drag_foil,
        drag_inviscid_n: drag_inv,
        drag_visc_n: d_visc,
        lift_foil_n: lift_foil,
        my_hw_nm: my_hw,
        mean_upwash_m_s: mean_upwash,
    }
}

struct CoupledCat2DofResult {
    u_sol: Vec<f64>,
    r_total_n: f64,
    trim_deg: f64,
    dry_frac: f64,
    rms: f64,
    converged: bool,
    hv_info: Option<HullVaneInfo>,
}

#[allow(clippy::too_many_arguments)]
fn solve_coupled_catamaran_2dof(
    sess: &mut ForwardSteadySession<'_>,
    sig_grid: &[f64],
    u_spd: f64,
    mass: f64,
    a_wp: f64,
    i_l: f64,
    lcb_x: f64,
    vcg_tow_arm: f64,
    s_wet_0: f64,
    k1_cat: f64,
    hv_params: Option<(HullVaneParams, f64)>,
    u_init: Option<&[f64]>,
    max_outer: usize,
    maxiter_inner: usize,
    mixing: f64,
    tol: f64,
    rtol: f64,
) -> Result<CoupledCat2DofResult, String> {
    let nf = sess.nf();
    let h_depth = sess.h_depth();
    let area_sqrt = sess.area().sqrt();
    let l_th = (i_l / a_wp).sqrt();
    let rho_g = RHO_CAT * GRAV;

    let z_0 = vec![0.0_f64; nf];
    let probe0 = sess.eval_and_precond(&z_0, &z_0, 0.0, 0.0, true, false, false)?;
    let mut dry_frac = transom_dry_frac_doctors(u_spd, probe0.transom_depth_m, GRAV);
    sess.set_transom_bc(dry_frac, 1.0)?;

    let (dz, dth) = (0.0015_f64, 0.0015_f64);
    let dr0 = 1.0 / (rho_g * a_wp.sqrt());
    let dr1 = 1.0 / (rho_g * i_l.sqrt());

    let tot_fz_my = |ev: &ForwardSteadyEval, th_q: f64| -> (f64, f64, Option<HullVaneInfo>) {
        let mut fz_h = ev.hull_force[2];
        let mut my_h = ev.hull_moment[1];
        let mut info = None;
        if let Some((hp, s_ref)) = hv_params {
            let hi = hull_vane_viscous_and_info(
                ev.foil_force,
                ev.foil_moment,
                ev.foil_mean_upwash,
                u_spd,
                RHO_CAT,
                NU_CAT,
                th_q,
                lcb_x,
                hp.x_aft,
                hp.z_sub,
                s_ref,
                hp.l_wl,
                hp.chord_hv,
                0.12,
            );
            fz_h += hi.lift_foil_n;
            my_h += hi.my_hw_nm;
            info = Some(hi);
        }
        (fz_h, my_h, info)
    };

    let update_c_inv = |sess: &mut ForwardSteadySession<'_>,
                        eta_ref: &[f64],
                        phi_s_ref: &[f64],
                        z_ref: f64,
                        th_ref: f64,
                        freeze_m: bool|
     -> Result<[[f64; 2]; 2], String> {
        let e_zp = sess.eval_and_precond(eta_ref, phi_s_ref, z_ref + dz, th_ref, true, false, freeze_m)?;
        let (fz_zp, my_zp, _) = tot_fz_my(&e_zp, th_ref);
        let e_zm = sess.eval_and_precond(eta_ref, phi_s_ref, z_ref - dz, th_ref, true, false, freeze_m)?;
        let (fz_zm, my_zm, _) = tot_fz_my(&e_zm, th_ref);
        let e_tp = sess.eval_and_precond(eta_ref, phi_s_ref, z_ref, th_ref + dth, true, false, freeze_m)?;
        let (fz_tp, my_tp, _) = tot_fz_my(&e_tp, th_ref + dth);
        let e_tm = sess.eval_and_precond(eta_ref, phi_s_ref, z_ref, th_ref - dth, true, false, freeze_m)?;
        let (fz_tm, my_tm, _) = tot_fz_my(&e_tm, th_ref - dth);

        let c00 = -(fz_zp - fz_zm) / (2.0 * dz);
        let c01 = -(fz_tp - fz_tm) / (2.0 * dth);
        let c10 = -(my_zp - my_zm) / (2.0 * dz);
        let c11 = -(my_tp - my_tm) / (2.0 * dth);
        let mut j00 = -(dr0 * c00);
        let j01 = -(dr0 * c01 / l_th);
        let j10 = -(dr1 * c10);
        let mut j11 = -(dr1 * c11 / l_th);
        if j00.abs() < 0.5 {
            j00 = if j00 != 0.0 { 0.5_f64.copysign(j00) } else { -0.5 };
        }
        if j11.abs() < 0.5 {
            j11 = if j11 != 0.0 { 0.5_f64.copysign(j11) } else { -0.5 };
        }
        let det = j00 * j11 - j01 * j10;
        if !det.is_finite() || det.abs() < 1.0e-12 {
            return Ok([[1.0 / j00, 0.0], [0.0, 1.0 / j11]]);
        }
        let inv = 1.0 / det;
        Ok([[j11 * inv, -j01 * inv], [-j10 * inv, j00 * inv]])
    };

    let mut c_inv = update_c_inv(sess, &z_0, &z_0, 0.0, 0.0, false)?;
    sess.reset_warm();

    let n_u = 2 * nf + 2;
    let mut weights = Vec::with_capacity(n_u);
    weights.extend_from_slice(sess.s_w());
    weights.extend_from_slice(sess.s_w());
    weights.push(a_wp.sqrt());
    weights.push(a_wp.sqrt());

    let mut u = match u_init {
        Some(seed) if seed.len() == n_u => seed.to_vec(),
        _ => vec![0.0_f64; n_u],
    };

    struct EvalStep {
        r: Vec<f64>,
        f: Vec<f64>,
        rw_hull: f64,
        rf_hull: f64,
        drag_foil: f64,
        wp_flips: usize,
        transom_depth_m: f64,
        hv_info: Option<HullVaneInfo>,
    }

    let eval_u = |sess: &mut ForwardSteadySession<'_>,
                  u_vec: &[f64],
                  c_inv_mat: &[[f64; 2]; 2],
                  freeze_mask: bool,
                  lock_att: bool|
     -> Result<EvalStep, String> {
        let eta = &u_vec[..nf];
        let phi_s: Vec<f64> = u_vec[nf..2 * nf].iter().map(|&v| v * u_spd).collect();
        let z_off = if lock_att { 0.0 } else { u_vec[2 * nf] };
        let pitch = if lock_att { 0.0 } else { u_vec[2 * nf + 1] / l_th };
        let ev = sess.eval_and_precond(eta, &phi_s, z_off, pitch, true, true, freeze_mask)?;
        let s_wet_live = if ev.wetted_area_m2 > 1.0e-6 {
            ev.wetted_area_m2
        } else {
            s_wet_0
        };
        let rf_hull =
            k1_cat * ittc57_cf(u_spd * L_WL_CAT / NU_CAT) * (0.5 * RHO_CAT * u_spd * u_spd * s_wet_live);
        let rw_hull = -ev.hull_force[0];

        let (fz_tot, my_tot, hv_info) = tot_fz_my(&ev, pitch);
        let drag_foil = hv_info.map(|h| h.drag_foil_n).unwrap_or(0.0);

        let (rb0, rb1, db0, db1) = if lock_att {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            let r_tot_est = (rw_hull + rf_hull + drag_foil).max(0.0);
            let my_tow = -vcg_tow_arm * r_tot_est;
            let r0 = (fz_tot - mass * GRAV) * dr0;
            let r1 = (my_tot + my_tow) * dr1;
            let mut d0 = c_inv_mat[0][0] * r0 + c_inv_mat[0][1] * r1;
            let mut d1 = c_inv_mat[1][0] * r0 + c_inv_mat[1][1] * r1;
            if d0.abs() > 0.015 {
                d0 = 0.015_f64.copysign(d0);
            }
            let d1_lim = 1.5_f64.to_radians() * l_th;
            if d1.abs() > d1_lim {
                d1 = d1_lim.copysign(d1);
            }
            (r0, r1, d0, d1)
        };

        let mut r = Vec::with_capacity(n_u);
        r.extend_from_slice(&ev.r_eta);
        r.extend_from_slice(&ev.r_phi);
        r.push(rb0);
        r.push(rb1);

        let mut f = Vec::with_capacity(n_u);
        f.extend(ev.d_eta.iter().map(|&v| -v));
        f.extend(ev.d_phi.iter().map(|&v| -v));
        f.push(-db0);
        f.push(-db1);

        Ok(EvalStep {
            r,
            f,
            rw_hull,
            rf_hull,
            drag_foil,
            wp_flips: ev.wp_flips,
            transom_depth_m: ev.transom_depth_m,
            hv_info,
        })
    };

    let dz_top = h_depth * (sig_grid[sig_grid.len() - 1] - sig_grid[sig_grid.len() - 2]);
    let eta_warm_cap = (0.25 * h_depth).min(2.0 * dz_top);
    let eta_max_cap = 0.40 * h_depth;
    let deta_cap = 0.65 * dz_top;
    let dphi_cap = 0.35 * h_depth;
    let phi_max_cap = 1.25 * h_depth;
    let dz_cap = 0.018_f64;
    let dth_cap = 1.8_f64.to_radians() * l_th;

    if u_init.is_none() {
        let mut st_w = eval_u(sess, &u, &c_inv, false, true)?;
        for _ in 0..6 {
            let max_de = st_w.f[..nf]
                .iter()
                .map(|v| (0.35 * v).abs())
                .fold(0.0_f64, max_or_nan);
            let max_dp = st_w.f[nf..2 * nf]
                .iter()
                .map(|v| (0.35 * v).abs())
                .fold(0.0_f64, max_or_nan);
            let sc_w = 1.0_f64
                .min((0.45 * dz_top) / max_de.max(1.0e-30))
                .min((0.20 * h_depth) / max_dp.max(1.0e-30));
            for i in 0..nf {
                u[i] = (u[i] + 0.35 * sc_w * st_w.f[i]).clamp(-eta_warm_cap, eta_warm_cap);
                u[nf + i] =
                    (u[nf + i] + 0.35 * sc_w * st_w.f[nf + i]).clamp(-phi_max_cap, phi_max_cap);
            }
            st_w = eval_u(sess, &u, &c_inv, true, true)?;
        }
    }

    let mut rms0: Option<f64> = None;
    let mut last_outer = 0usize;
    let mut best_conv: Option<(usize, f64, Vec<f64>)> = None;
    let mut best_any: (f64, Vec<f64>, usize) = (f64::INFINITY, u.clone(), 0);

    for outer in 0..max_outer {
        last_outer = outer;
        let st_live = eval_u(sess, &u, &c_inv, false, false)?;
        let last_flips = st_live.wp_flips;
        let new_dry = transom_dry_frac_doctors(u_spd, st_live.transom_depth_m, GRAV);
        if (new_dry - dry_frac).abs() > 1.0e-3 {
            dry_frac = new_dry;
            sess.set_transom_bc(dry_frac, 1.0)?;
        }
        let phi_s_cur: Vec<f64> = u[nf..2 * nf].iter().map(|&v| v * u_spd).collect();
        c_inv = update_c_inv(sess, &u[..nf], &phi_s_cur, u[2 * nf], u[2 * nf + 1] / l_th, true)?;
        let mut st = eval_u(sess, &u, &c_inv, true, false)?;
        let rms_outer = l2_norm(&st.r) / area_sqrt;
        if !rms_outer.is_finite() {
            return Err(format!("non-finite outer catamaran residual at pass {outer}"));
        }
        let rms0_val = *rms0.get_or_insert(rms_outer);
        if rms_outer < best_any.0 {
            best_any = (rms_outer, u.clone(), outer);
        }
        if outer > 0 && last_flips == 0 && (rms_outer <= tol || rms_outer <= rtol * rms0_val) {
            best_conv = Some((outer, rms_outer, u.clone()));
            break;
        }

        let mut best = (rms_outer, u.clone());
        let mut x_hist: Vec<Vec<f64>> = Vec::with_capacity(8);
        let mut f_hist: Vec<Vec<f64>> = Vec::with_capacity(8);
        let mut xprev = u.clone();
        let mut fprev = st.f.clone();
        let mut beta = mixing;
        let mut fresh = true;

        for _ in 0..maxiter_inner {
            let mut unew = if fresh {
                fresh = false;
                (0..n_u).map(|i| u[i] + beta * st.f[i]).collect::<Vec<f64>>()
            } else {
                x_hist.push((0..n_u).map(|i| u[i] - xprev[i]).collect());
                f_hist.push((0..n_u).map(|i| st.f[i] - fprev[i]).collect());
                if x_hist.len() > 7 {
                    x_hist.remove(0);
                    f_hist.remove(0);
                }
                match anderson_step(&u, &st.f, &x_hist, &f_hist, &weights, beta) {
                    Some(cand) => cand,
                    None => {
                        x_hist.clear();
                        f_hist.clear();
                        fresh = true;
                        (0..n_u).map(|i| u[i] + beta * st.f[i]).collect()
                    }
                }
            };

            let max_de = (0..nf)
                .map(|i| (unew[i] - u[i]).abs())
                .fold(0.0_f64, max_or_nan);
            let max_dp = (nf..2 * nf)
                .map(|i| (unew[i] - u[i]).abs())
                .fold(0.0_f64, max_or_nan);
            let sc_tr = 1.0_f64
                .min(deta_cap / max_de.max(1.0e-30))
                .min(dphi_cap / max_dp.max(1.0e-30));
            if sc_tr < 1.0 {
                for i in 0..(2 * nf) {
                    unew[i] = u[i] + sc_tr * (unew[i] - u[i]);
                }
                if sc_tr < 0.5 {
                    x_hist.clear();
                    f_hist.clear();
                    fresh = true;
                }
            }
            for i in 0..nf {
                unew[i] = unew[i].clamp(-eta_max_cap, eta_max_cap);
                unew[nf + i] = unew[nf + i].clamp(-phi_max_cap, phi_max_cap);
            }
            let sc_att = 1.0_f64
                .min(dz_cap / (unew[2 * nf] - u[2 * nf]).abs().max(1.0e-30))
                .min(dth_cap / (unew[2 * nf + 1] - u[2 * nf + 1]).abs().max(1.0e-30));
            if sc_att < 1.0 {
                unew[2 * nf] = u[2 * nf] + sc_att * (unew[2 * nf] - u[2 * nf]);
                unew[2 * nf + 1] = u[2 * nf + 1] + sc_att * (unew[2 * nf + 1] - u[2 * nf + 1]);
            }
            let z_box = 0.04_f64.max(3.0 * dz_top);
            let th_box = 3.5_f64.to_radians() * l_th;
            unew[2 * nf] = unew[2 * nf].clamp(-z_box, z_box);
            unew[2 * nf + 1] = unew[2 * nf + 1].clamp(-th_box, th_box);

            xprev = u;
            fprev = st.f;
            u = unew;
            st = match eval_u(sess, &u, &c_inv, true, false) {
                Ok(next) => next,
                Err(_) => {
                    u = best.1.clone();
                    beta = (beta * 0.5).max(0.15);
                    x_hist.clear();
                    f_hist.clear();
                    sess.reset_warm();
                    fresh = true;
                    st = eval_u(sess, &u, &c_inv, true, false)?;
                    continue;
                }
            };
            let rms = l2_norm(&st.r) / area_sqrt;
            if rms.is_finite() && rms < best.0 {
                best = (rms, u.clone());
            }
            if !rms.is_finite() || rms > 8.0 * best.0 {
                u = best.1.clone();
                beta = (beta * 0.5).max(0.15);
                x_hist.clear();
                f_hist.clear();
                sess.reset_warm();
                fresh = true;
                st = eval_u(sess, &u, &c_inv, true, false)?;
                continue;
            }
            if rms <= tol || rms <= rtol * rms0_val {
                break;
            }
        }
        if best.0 <= tol || best.0 <= rtol * rms0_val {
            best_conv = Some((outer, best.0, best.1.clone()));
        }
        if best.0 < best_any.0 {
            best_any = (best.0, best.1.clone(), outer);
        }
        u = best.1;
    }

    let rms0_val = rms0.unwrap_or(0.0);
    let (u_b_outer, rms_b, u_b) = match best_conv {
        Some((o, r, v)) => (o, r, v),
        None => (best_any.2, best_any.0, best_any.1),
    };
    let use_frozen_final = u_b_outer == last_outer;
    let mut final_st = eval_u(sess, &u_b, &c_inv, use_frozen_final, false)?;
    let new_dry = transom_dry_frac_doctors(u_spd, final_st.transom_depth_m, GRAV);
    if (new_dry - dry_frac).abs() > 1.0e-3 {
        dry_frac = new_dry;
        sess.set_transom_bc(dry_frac, 1.0)?;
        final_st = eval_u(sess, &u_b, &c_inv, true, false)?;
    }

    let pitch_out = u_b[2 * nf + 1] / l_th;
    let trim_deg = pitch_out.to_degrees();
    let rt_tot = final_st.rw_hull + final_st.rf_hull + final_st.drag_foil;
    Ok(CoupledCat2DofResult {
        u_sol: u_b,
        r_total_n: rt_tot,
        trim_deg,
        dry_frac,
        rms: rms_b,
        converged: rms_b.is_finite() && (rms_b <= tol || rms_b <= rtol * rms0_val),
        hv_info: final_st.hv_info,
    })
}

fn interp_cat_efd(cfgs: &Value, hv_name: &str, u_q: f64) -> Result<(f64, f64), String> {
    let runs = cfgs[hv_name]["runs"]
        .as_array()
        .ok_or_else(|| format!("missing runs array for {hv_name}"))?;
    let mut vs = Vec::with_capacity(runs.len());
    let mut rs = Vec::with_capacity(runs.len());
    let mut ts = Vec::with_capacity(runs.len());
    for r in runs {
        vs.push(
            r["V_m_s"]
                .as_f64()
                .ok_or_else(|| format!("missing V_m_s in {hv_name}"))?,
        );
        rs.push(
            r["R_tm_N"]
                .as_f64()
                .ok_or_else(|| format!("missing R_tm_N in {hv_name}"))?,
        );
        ts.push(
            r["trim_deg"]
                .as_f64()
                .ok_or_else(|| format!("missing trim_deg in {hv_name}"))?,
        );
    }
    Ok((lin_interp(u_q, &vs, &rs), lin_interp(u_q, &vs, &ts)))
}

fn run_catamaran_hull_vane_2026_suite(
    opts: &ValidateOptions,
    rt: &Runtime,
) -> Result<(Vec<CheckLine>, Value), String> {
    let lit = load_json(&opts.repo_root, "validation/literature/catamaran_hull_vane_2026.json")?;
    let cfgs_efd = &lit["configurations"];
    let fwd = HullwaveForwardSolver::new(rt)?;
    let model = build_catamaran_hull_vane_model(L_WL_CAT)?;

    // Calm-water hydrostatic probe (`U = 1.0`, zero waves) matching Python `sol0`
    let tank0 = build_catamaran_grid(L_WL_CAT, Y_DEMI_CAT, B_DEMI_CAT, 0.022, 0.40, None);
    let cfg0 = ForwardSteadyConfig {
        steady: SteadyWaveConfig {
            speed: 1.0,
            rho: RHO_CAT,
            grav: GRAV,
            nu_m2_s: NU_CAT,
            pose: HullPoseSpec {
                yaw180: false,
                demihull_offset: Y_DEMI_CAT,
                ..HullPoseSpec::default()
            },
            ..SteadyWaveConfig::default()
        },
        use_surface_forces: true,
        transom_mode: TransomMode::Auto,
        ..ForwardSteadyConfig::default()
    };
    let mut sess0 = fwd.create_steady_session(&tank0, &model.brick_demi, Some(&model.mesh_demi), None, &cfg0)?;
    let z0 = vec![0.0_f64; sess0.nf()];
    let ev0 = sess0.eval_and_precond(&z0, &z0, 0.0, 0.0, true, false, false)?;
    let v_cat = ev0.volume_m3;
    let s_cat = ev0.wetted_area_m2;
    let lcb_cat = -ev0.hyd_moment[1] / ev0.hyd_force[2].max(1.0e-12);
    let t_tr0 = ev0.transom_depth_m;
    let m_cat = RHO_CAT * v_cat;
    let k1_cat = ittc78_form_factor_1pk(
        L_WL_CAT,
        B_DEMI_CAT,
        0.136,
        v_cat,
        2,
        Some((2.0 * Y_DEMI_CAT) / L_WL_CAT),
    );

    let x_locs = [
        L_WL_CAT / 75.0,
        L_WL_CAT / 43.0,
        L_WL_CAT / 31.0,
        L_WL_CAT / 24.0,
    ];
    let z_sub_hv = t_tr0 + L_WL_CAT / 43.0;
    let hv_matrix: [(&str, HullVaneParams); 8] = [
        ("HV1", HullVaneParams::standard(x_locs[0], z_sub_hv, 0.0)),
        ("HV2", HullVaneParams::standard(x_locs[1], z_sub_hv, 0.0)),
        ("HV3", HullVaneParams::standard(x_locs[2], z_sub_hv, 0.0)),
        ("HV4", HullVaneParams::standard(x_locs[3], z_sub_hv, 0.0)),
        ("HV5", HullVaneParams::standard(x_locs[0], z_sub_hv, 3.5)),
        ("HV6", HullVaneParams::standard(x_locs[1], z_sub_hv, 3.5)),
        ("HV7", HullVaneParams::standard(x_locs[2], z_sub_hv, 3.5)),
        ("HV8", HullVaneParams::standard(x_locs[3], z_sub_hv, 3.5)),
    ];
    let hv3_params = hv_matrix[2].1;
    let hv7_params = hv_matrix[6].1;

    let run_one_cfg = |u_spd: f64,
                       fn_num: f64,
                       tank: &lam_hullwave::TankGridSpec,
                       hv_opt: Option<HullVaneParams>,
                       u_init: Option<&[f64]>,
                       max_outer: usize,
                       maxiter_inner: usize,
                       mixing: f64|
     -> Result<CoupledCat2DofResult, String> {
        let upw = 1.0_f64.max((fn_num / 0.45).powi(2));
        let use_cross = fn_num < 0.65;
        let cfg = ForwardSteadyConfig {
            steady: SteadyWaveConfig {
                speed: u_spd,
                rho: RHO_CAT,
                grav: GRAV,
                nu_m2_s: NU_CAT,
                upwind: upw,
                pose: HullPoseSpec {
                    cg: [lcb_cat, 0.0, 0.0],
                    pivot: [lcb_cat, 0.0, 0.0],
                    yaw180: false,
                    demihull_offset: Y_DEMI_CAT,
                    ..HullPoseSpec::default()
                },
                ..SteadyWaveConfig::default()
            },
            radius_factor: 3.0,
            max_pcg_it: 200,
            use_cross,
            use_surface_forces: true,
            transom_mode: TransomMode::Auto,
            ..ForwardSteadyConfig::default()
        };
        let foil_built = hv_opt.map(make_hull_vane_panels_hw_f32);
        let foil_ref = foil_built.as_ref().map(|(spec, _)| spec);
        let mut sess = fwd.create_steady_session(
            tank,
            &model.brick_demi,
            Some(&model.mesh_demi),
            foil_ref,
            &cfg,
        )?;
        if let Some(hp) = hv_opt {
            let x_center_hv = -0.5 * L_WL_CAT - hp.x_aft - 0.5 * hp.chord_hv;
            let wake_len_hv = (30.0 * hp.chord_hv).max((x_center_hv - tank.x[0]) + 15.0);
            sess.set_vlm_wake_len(wake_len_hv)?;
        }
        let hv_pair = hv_opt.zip(foil_built.as_ref().map(|(_, s_ref)| *s_ref));
        solve_coupled_catamaran_2dof(
            &mut sess,
            &tank.sig,
            u_spd,
            m_cat,
            model.a_wp,
            model.i_l,
            lcb_cat,
            VCG_TOW_ARM,
            s_cat,
            k1_cat,
            hv_pair,
            u_init,
            max_outer,
            maxiter_inner,
            mixing,
            3.0e-5,
            4.0e-3,
        )
    };

    // Part B1: Speed sweep across 5 Froude numbers (HV0, HV3, HV7)
    let speeds = [1.715_f64, 2.401, 3.086, 3.772, 4.115];
    struct SweepRow {
        v_m_s: f64,
        hv0_trim_pred_deg: f64,
        hv3_trim_pred_deg: f64,
        hv7_trim_pred_deg: f64,
        hv3_drt_pred_pct: f64,
        hv7_drt_pred_pct: f64,
        json: Value,
    }
    let mut sweep_rows = Vec::with_capacity(speeds.len());
    let mut r0_hump_opt: Option<CoupledCat2DofResult> = None;

    for &u_spd in &speeds {
        let fn_num = u_spd / (GRAV * L_WL_CAT).sqrt();
        let tank_s = build_catamaran_grid(L_WL_CAT, Y_DEMI_CAT, B_DEMI_CAT, 0.022, 0.40, Some(fn_num));
        let r_hv0 = run_one_cfg(
            u_spd,
            fn_num,
            &tank_s,
            None,
            None,
            3,
            26,
            if fn_num >= 0.65 { 0.45 } else { 0.50 },
        )?;
        let r_hv3 = run_one_cfg(
            u_spd,
            fn_num,
            &tank_s,
            Some(hv3_params),
            Some(&r_hv0.u_sol),
            3,
            22,
            if fn_num < 0.65 { 0.55 } else { 0.45 },
        )?;
        let r_hv7 = run_one_cfg(
            u_spd,
            fn_num,
            &tank_s,
            Some(hv7_params),
            Some(&r_hv3.u_sol),
            3,
            26,
            if fn_num < 0.65 { 0.50 } else { 0.45 },
        )?;

        let (rt0_e, tr0_e) = interp_cat_efd(cfgs_efd, "HV0", u_spd)?;
        let (rt3_e, tr3_e) = interp_cat_efd(cfgs_efd, "HV3", u_spd)?;
        let (rt7_e, tr7_e) = interp_cat_efd(cfgs_efd, "HV7", u_spd)?;
        let drt3_pred = (r_hv3.r_total_n - r_hv0.r_total_n) / r_hv0.r_total_n * 100.0;
        let drt3_efd = (rt3_e - rt0_e) / rt0_e * 100.0;
        let drt7_pred = (r_hv7.r_total_n - r_hv0.r_total_n) / r_hv0.r_total_n * 100.0;
        let drt7_efd = (rt7_e - rt0_e) / rt0_e * 100.0;

        sweep_rows.push(SweepRow {
            v_m_s: u_spd,
            hv0_trim_pred_deg: r_hv0.trim_deg,
            hv3_trim_pred_deg: r_hv3.trim_deg,
            hv7_trim_pred_deg: r_hv7.trim_deg,
            hv3_drt_pred_pct: drt3_pred,
            hv7_drt_pred_pct: drt7_pred,
            json: json!({
                "V_m_s": u_spd,
                "Fn": fn_num,
                "HV0_Rt_pred_N": r_hv0.r_total_n,
                "HV0_Rt_efd_N": rt0_e,
                "HV0_trim_pred_deg": r_hv0.trim_deg,
                "HV0_trim_efd_deg": tr0_e,
                "HV0_rms": r_hv0.rms,
                "HV0_converged": r_hv0.converged,
                "HV0_dry_frac": r_hv0.dry_frac,
                "HV3_dRt_pred_pct": drt3_pred,
                "HV3_dRt_efd_pct": drt3_efd,
                "HV3_trim_pred_deg": r_hv3.trim_deg,
                "HV3_trim_efd_deg": tr3_e,
                "HV3_rms": r_hv3.rms,
                "HV3_converged": r_hv3.converged,
                "HV3_dry_frac": r_hv3.dry_frac,
                "HV7_dRt_pred_pct": drt7_pred,
                "HV7_dRt_efd_pct": drt7_efd,
                "HV7_trim_pred_deg": r_hv7.trim_deg,
                "HV7_trim_efd_deg": tr7_e,
                "HV7_rms": r_hv7.rms,
                "HV7_converged": r_hv7.converged,
                "HV7_dry_frac": r_hv7.dry_frac,
            }),
        });
        if (u_spd - 2.401).abs() < 1.0e-6 {
            r0_hump_opt = Some(r_hv0);
        }
    }

    // Part B2: Full 8-Configuration Matrix (HV1..HV8) at Primary Wave Hump Fn = 0.457 (V = 2.401 m/s)
    let u_hump = 2.401_f64;
    let fn_hump = u_hump / (GRAV * L_WL_CAT).sqrt();
    let tank_hump = build_catamaran_grid(L_WL_CAT, Y_DEMI_CAT, B_DEMI_CAT, 0.022, 0.40, Some(fn_hump));
    let r0_hump = r0_hump_opt.ok_or_else(|| "missing cached HV0 hump solve".to_string())?;
    let (rt0_hump_e, _) = interp_cat_efd(cfgs_efd, "HV0", u_hump)?;

    let mut u_seed_by_xaft: HashMap<i64, Vec<f64>> = HashMap::new();
    let mut matrix_json = Vec::with_capacity(8);
    let mut drt_hv14 = Vec::with_capacity(4);
    let mut drt_hv58 = Vec::with_capacity(4);

    for (hv_id, hvp) in hv_matrix {
        let x_key = (hvp.x_aft * 1.0e6).round() as i64;
        let u_start: &[f64] = if hvp.alpha_deg < 1.0 {
            &r0_hump.u_sol
        } else {
            u_seed_by_xaft
                .get(&x_key)
                .map(|v| v.as_slice())
                .unwrap_or(&r0_hump.u_sol)
        };
        let rc = run_one_cfg(u_hump, fn_hump, &tank_hump, Some(hvp), Some(u_start), 3, 22, 0.55)?;
        if hvp.alpha_deg < 1.0 {
            u_seed_by_xaft.insert(x_key, rc.u_sol.clone());
        }
        let (rt_e, tr_e) = interp_cat_efd(cfgs_efd, hv_id, u_hump)?;
        let drt_pred = (rc.r_total_n - r0_hump.r_total_n) / r0_hump.r_total_n * 100.0;
        let drt_efd = (rt_e - rt0_hump_e) / rt0_hump_e * 100.0;
        let hvi = rc
            .hv_info
            .ok_or_else(|| format!("missing Hull Vane diagnostics for {hv_id}"))?;
        if matches!(hv_id, "HV1" | "HV2" | "HV3" | "HV4") {
            drt_hv14.push(drt_pred);
        } else {
            drt_hv58.push(drt_pred);
        }
        matrix_json.push(json!({
            "config": hv_id,
            "x_aft_m": hvp.x_aft,
            "alpha_deg": hvp.alpha_deg,
            "Rt_pred_N": rc.r_total_n,
            "dRt_pred_pct": drt_pred,
            "dRt_efd_pct": drt_efd,
            "trim_pred_deg": rc.trim_deg,
            "trim_efd_deg": tr_e,
            "foil_inviscid_drag_N": hvi.drag_inviscid_n,
            "mean_upwash_m_s": hvi.mean_upwash_m_s,
        }));
    }

    // Physics acceptance gates matching `validate_hullwave_foiling_efd.py`:
    let trim_mono_ok = sweep_rows.iter().all(|sr| {
        sr.hv0_trim_pred_deg.is_finite()
            && sr.hv3_trim_pred_deg.is_finite()
            && sr.hv7_trim_pred_deg.is_finite()
            && sr.hv0_trim_pred_deg < sr.hv3_trim_pred_deg
            && sr.hv3_trim_pred_deg < sr.hv7_trim_pred_deg
    });
    let hv14_reduce_ok = drt_hv14.len() == 4 && drt_hv14.iter().all(|&d| d.is_finite() && d < 0.0);
    let mean_hv14 = drt_hv14.iter().sum::<f64>() / (drt_hv14.len().max(1) as f64);
    let mean_hv58 = drt_hv58.iter().sum::<f64>() / (drt_hv58.len().max(1) as f64);
    let group_rank_ok = mean_hv14.is_finite() && mean_hv58.is_finite() && mean_hv14 < mean_hv58;
    let low_spd_ok = sweep_rows[0].hv3_drt_pred_pct.is_finite()
        && sweep_rows[0].hv7_drt_pred_pct.is_finite()
        && sweep_rows[0].hv3_drt_pred_pct > 0.0
        && sweep_rows[0].hv7_drt_pred_pct > sweep_rows[0].hv3_drt_pred_pct;
    let mid_spd_ok = sweep_rows[2].hv3_drt_pred_pct.is_finite()
        && sweep_rows[2].hv7_drt_pred_pct.is_finite()
        && sweep_rows[2].hv3_drt_pred_pct < 3.0
        && sweep_rows[2].hv3_drt_pred_pct < sweep_rows[2].hv7_drt_pred_pct;
    let hi1_ok = sweep_rows[3].hv3_drt_pred_pct.is_finite()
        && sweep_rows[3].hv7_drt_pred_pct.is_finite()
        && sweep_rows[3].hv3_drt_pred_pct > 0.0
        && sweep_rows[3].hv7_drt_pred_pct > sweep_rows[3].hv3_drt_pred_pct;
    let hi2_ok = sweep_rows[4].hv3_drt_pred_pct.is_finite()
        && sweep_rows[4].hv7_drt_pred_pct.is_finite()
        && sweep_rows[4].hv3_drt_pred_pct > 0.0
        && sweep_rows[4].hv7_drt_pred_pct > sweep_rows[4].hv3_drt_pred_pct;

    let min_hv14 = drt_hv14.iter().copied().fold(f64::INFINITY, min_or_nan);
    let max_hv14 = drt_hv14.iter().copied().fold(f64::NEG_INFINITY, max_or_nan);
    let trim_summary: Vec<String> = sweep_rows
        .iter()
        .map(|s| format!("V={:.2}:{:+.2}<{:+.2}<{:+.2}", s.v_m_s, s.hv0_trim_pred_deg, s.hv3_trim_pred_deg, s.hv7_trim_pred_deg))
        .collect();

    let checks = vec![
        CheckLine::check(
            trim_mono_ok,
            format!("Hull Vane bow-down trim shift HV0 < HV3 < HV7 across all 5 speeds ({})", trim_summary.join(", ")),
        ),
        CheckLine::check(
            hv14_reduce_ok && group_rank_ok,
            format!(
                "Hull Vane wave-hump (Fn=0.457) drag reduction HV1-HV4={:+.2}%..{:+.2}% (<0%) and mean HV1-HV4 ({:+.2}%) < HV5-HV8 ({:+.2}%)",
                min_hv14, max_hv14, mean_hv14, mean_hv58
            ),
        ),
        CheckLine::check(
            low_spd_ok && mid_spd_ok && hi1_ok && hi2_ok,
            format!(
                "Hull Vane speed-regime transitions: Fn=0.327 ({:+.2}%<{:+.2}%), Fn=0.588 ({:+.2}%<{:+.2}%), Fn=0.718 ({:+.2}%<{:+.2}%), Fn=0.784 ({:+.2}%<{:+.2}%)",
                sweep_rows[0].hv3_drt_pred_pct,
                sweep_rows[0].hv7_drt_pred_pct,
                sweep_rows[2].hv3_drt_pred_pct,
                sweep_rows[2].hv7_drt_pred_pct,
                sweep_rows[3].hv3_drt_pred_pct,
                sweep_rows[3].hv7_drt_pred_pct,
                sweep_rows[4].hv3_drt_pred_pct,
                sweep_rows[4].hv7_drt_pred_pct,
            ),
        ),
    ];

    let sweep_json: Vec<Value> = sweep_rows.into_iter().map(|s| s.json).collect();
    let json_out = json!({
        "LWL_m": L_WL_CAT,
        "S_wet_m2": s_cat,
        "V_m3": v_cat,
        "speed_sweep": sweep_json,
        "hump_matrix": matrix_json,
    });
    Ok((checks, json_out))
}

fn resolve_runtime(opts: &ValidateOptions) -> Result<Runtime, String> {
    if opts.bench_gpu {
        Runtime::new(Backend::Metal)
            .or_else(|_| Runtime::new(opts.backend))
            .map_err(|e| e.to_string())
    } else {
        Runtime::new(opts.backend).map_err(|e| e.to_string())
    }
}

fn parse_only_filter() -> Result<(bool, bool), String> {
    let raw = match std::env::var("LAM_HW_FOILING_EFD_ONLY") {
        Ok(v) if !v.trim().is_empty() => v,
        _ => return Ok((true, true)),
    };
    let mut run_wadlin = false;
    let mut run_hullvane = false;
    for tok in raw.split(',').map(|s| s.trim().to_ascii_lowercase()) {
        if tok.is_empty() {
            continue;
        }
        match tok.as_str() {
            "wadlin" => run_wadlin = true,
            "hullvane" => run_hullvane = true,
            "all" => {
                run_wadlin = true;
                run_hullvane = true;
            }
            other => {
                return Err(format!(
                    "unknown LAM_HW_FOILING_EFD_ONLY token `{other}` (expected `wadlin`, `hullvane`, or `all`)"
                ));
            }
        }
    }
    if !run_wadlin && !run_hullvane {
        return Err("LAM_HW_FOILING_EFD_ONLY selected no sub-suites".to_string());
    }
    Ok((run_wadlin, run_hullvane))
}

/// Runs the full `hullwave_foiling_efd` suite (Wadlin 1955 + Catamaran Hull Vane 2026).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let (run_wadlin, run_hullvane) = parse_only_filter()?;
    let rt = resolve_runtime(opts)?;
    let backend = rt.backend().to_string();

    let mut checks = Vec::new();
    let mut out = serde_json::Map::new();
    if run_wadlin {
        let (c_w, j_w) = run_wadlin_1955_suite(opts, &rt)?;
        checks.extend(c_w);
        out.insert("wadlin_1955".to_string(), j_w);
    }
    if run_hullvane {
        let (c_h, j_h) = run_catamaran_hull_vane_2026_suite(opts, &rt)?;
        checks.extend(c_h);
        out.insert("catamaran_hull_vane_2026".to_string(), j_h);
    }
    Ok((backend, checks, Value::Object(out)))
}

/// Fast smoke runner for Bazel `lam_validate_test` (replaces `//scripts:validate_hullwave_wadlin_efd_test`
/// and `//scripts:test_hullwave_steady_vlm`): runs the complete Wadlin (1955) NACA 1232 EFD suite
/// plus Hull Vane panel & viscous wrench invariants on CPU/Metal in `< 1 s`.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = resolve_runtime(opts)?;
    let backend = rt.backend().to_string();
    let (mut checks, wad_json) = run_wadlin_1955_suite(opts, &rt)?;

    // Verify Hull Vane panel spec & viscous wrench conventions (T1 + T2)
    let hv_p = HullVaneParams::standard(0.09, 0.065, 3.5);
    let (spec, s_ref) = make_hull_vane_panels_hw_f32(hv_p);
    let spec_ok = spec.validate().is_ok()
        && (s_ref - hv_p.span_hv * hv_p.chord_hv).abs() < 1.0e-3 * hv_p.span_hv * hv_p.chord_hv;
    let info = hull_vane_viscous_and_info(
        [5.0, 0.0, 80.0],
        [0.0, 100.0, 0.0],
        0.12,
        2.401,
        1000.0,
        1.004e-6,
        0.0,
        -0.15,
        0.09,
        0.065,
        s_ref,
        L_WL_CAT,
        hv_p.chord_hv,
        0.12,
    );
    let wrench_ok = (info.drag_inviscid_n - (-5.0)).abs() < 1.0e-12
        && info.drag_visc_n > 0.0
        && (info.drag_foil_n - (-5.0 + info.drag_visc_n)).abs() < 1.0e-12
        && (info.lift_foil_n - 80.0).abs() < 1.0e-12
        && info.my_hw_nm > 95.0;
    checks.push(CheckLine::check(
        spec_ok && wrench_ok,
        format!(
            "Hull Vane panel spec & viscous wrench signs (s_ref={s_ref:.4} m^2, D_visc={:.3} N, My={:.2} N*m)",
            info.drag_visc_n, info.my_hw_nm
        ),
    ));

    Ok((backend, checks, json!({ "wadlin_1955": wad_json })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolve_repo_root;
    use lam_hullwave::{make_catamaran_surf_tris, pack_surf_tris_from_mesh};

    fn quat_rotate_y(pitch_rad: f64, v: [f64; 3]) -> [f64; 3] {
        let (s, c) = pitch_rad.sin_cos();
        [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]]
    }

    #[test]
    fn t1_hull_vane_panel_geometry_winding_and_pitch_sign() {
        let p = HullVaneParams::standard(0.09, 0.065, 3.5);
        let (spec, s_ref) = make_hull_vane_panels_hw_f32(p);
        spec.validate().expect("valid Hull Vane VLM spec");
        assert_eq!(spec.panels.len(), p.nc * p.ns);
        assert_eq!(spec.te_idx_map.len(), p.ns);
        assert!((s_ref - p.span_hv * p.chord_hv).abs() < 1.0e-3 * p.span_hv * p.chord_hv);

        for (k, pnl) in spec.panels.iter().enumerate() {
            if k < p.ns {
                assert_eq!(pnl.upIdx, -1, "LE row must have upIdx == -1");
            }
            let p0 = [pnl.p0.x as f64, pnl.p0.y as f64, pnl.p0.z as f64];
            let p1 = [pnl.p1.x as f64, pnl.p1.y as f64, pnl.p1.z as f64];
            let p2 = [pnl.p2.x as f64, pnl.p2.y as f64, pnl.p2.z as f64];
            let n = [pnl.n.x as f64, pnl.n.y as f64, pnl.n.z as f64];
            assert!((norm3(n) - 1.0).abs() < 1.0e-5);
            assert!(n[2] > 0.9, "expected +z upward normal, got {n:?}");
            let cr = cross3(sub3(p1, p0), sub3(p2, p0));
            let dot = cr[0] * n[0] + cr[1] * n[1] + cr[2] * n[2];
            assert!(dot > 0.0, "panel {k} winding inconsistent with normal");
        }

        let max_x_te = spec
            .te_idx_map
            .iter()
            .map(|&ti| spec.panels[ti as usize].xc.x as f64)
            .fold(f64::NEG_INFINITY, max_or_nan);
        let min_x_le = spec.panels[..p.ns]
            .iter()
            .map(|pnl| pnl.xc.x as f64)
            .fold(f64::INFINITY, min_or_nan);
        assert!(max_x_te < min_x_le, "TE panels must lie aft (-x) of LE panels");

        // Pitch sign: HullWave +pitch = bow-down, lowering LE relative to TE
        let p_le = [
            spec.panels[0].xc.x as f64,
            spec.panels[0].xc.y as f64,
            spec.panels[0].xc.z as f64,
        ];
        let te0 = &spec.panels[spec.te_idx_map[0] as usize];
        let p_te = [te0.xc.x as f64, te0.xc.y as f64, te0.xc.z as f64];
        let mid = [
            0.5 * (p_le[0] + p_te[0]),
            0.5 * (p_le[1] + p_te[1]),
            0.5 * (p_le[2] + p_te[2]),
        ];
        let le_rot = quat_rotate_y(5.0_f64.to_radians(), sub3(p_le, mid));
        let te_rot = quat_rotate_y(5.0_f64.to_radians(), sub3(p_te, mid));
        assert!(le_rot[2] < te_rot[2], "expected +pitch (bow-down) to lower LE below TE");
    }

    #[test]
    fn t2_hull_vane_viscous_drag_and_wrench_signs() {
        let s_ref = 0.84 * 0.112;
        let info = hull_vane_viscous_and_info(
            [5.0, 0.0, 80.0],
            [0.0, 100.0, 0.0],
            0.12,
            2.401,
            1000.0,
            1.004e-6,
            0.0,
            -0.15,
            0.09,
            0.065,
            s_ref,
            L_WL_CAT,
            0.112,
            0.12,
        );
        assert!((info.drag_inviscid_n - (-5.0)).abs() < 1.0e-12);
        assert!(info.drag_visc_n > 0.0);
        assert!((info.drag_foil_n - (-5.0 + info.drag_visc_n)).abs() < 1.0e-12);
        assert!((info.lift_foil_n - 80.0).abs() < 1.0e-12);
        assert!(info.my_hw_nm > 95.0);
    }

    #[test]
    fn wadlin_table1_geometry_and_catamaran_mesh_transom_tags() {
        let root = resolve_repo_root(None).expect("resolve repo root");
        let wad = load_json(&root, "validation/literature/wadlin_1955_naca1232.json").unwrap();
        let tbl1 = parse_table1(&wad).unwrap();
        let (wp, te, s_ref, t_ratio, camb) =
            make_naca641a412_vlm_mesh(&tbl1, 0.2032, 0.8128, 6, 20, -0.4, 4.0_f64.to_radians(), 1e-4);
        assert_eq!(wp.len(), 120);
        assert_eq!(te.len(), 20);
        assert!((t_ratio - 0.1218).abs() < 0.002, "t/c={t_ratio}");
        assert!((camb - 0.0192).abs() < 0.002, "camber={camb}");
        assert!((s_ref - 0.2032 * 0.8128).abs() < 5.0e-3);

        // Verify catamaran body-fitted mesh tags ONLY true stern closure as transom (`flags == 2`)
        let model = build_catamaran_hull_vane_model(L_WL_CAT).expect("catamaran model");
        let tris_one = pack_surf_tris_from_mesh(&model.mesh_demi, false);
        let tris_cat = make_catamaran_surf_tris(&tris_one, Y_DEMI_CAT);
        let x_stern = -0.5 * L_WL_CAT;
        let mut n_transom = 0usize;
        for t in &tris_cat {
            if (t.flags & 2) != 0 {
                n_transom += 1;
                let xc = ((t.v0.x + t.v1.x + t.v2.x) as f64) / 3.0;
                assert!(
                    (xc - x_stern).abs() < 1.0e-4,
                    "unexpected transom-tagged triangle away from stern: xc={xc} vs {x_stern}"
                );
            }
        }
        assert!(n_transom >= 60, "expected transom triangles on both demihulls, got {n_transom}");
        assert!(model.a_wp > 0.8 && model.i_l > 0.4);
    }
}
