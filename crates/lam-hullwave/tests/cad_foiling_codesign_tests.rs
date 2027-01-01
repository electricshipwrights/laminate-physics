//! End-to-End Differentiable Variational B-Spline Hull CAD -> 2-DOF + VLM Foiling Co-Design -> AP214 STEP.
//!
//! Native Rust port of `scripts/demo_cad_foiling_codesign_step.py`, verifying all 3 C99 CI gates
//! in-process via `lam_rt::Runtime` (`hull_cad.lay` + `hullwave_grad_foiling.lay` +
//! `hullwave_grad_2dof.lay` + `lam_cad::step_writer` + `lam_cad::CadImporter`):
//!   - Gate 1: Cross-package 4-kernel `@grad` + Envelope VJP vs full-rebake central FD across all
//!     9 joint hull-CAD + stern-foil parameters (`max_rel < 1e-3`, `cos_sim > 0.999999`).
//!   - Gate 2: Constant-displacement joint L-BFGS-B co-optimization (`>= 18%` total resistance
//!     reduction with `< 0.50%` submerged volume drift).
//!   - Gate 3: 4-solid ISO 10303-21 AP214 NURBS STEP & watertight binary STL export + topological
//!     audit (`chi = 2`, 0 dangling refs, exact `.T./.F.` pairing, `< 1e-10 mm` seam, round-trip
//!     `CadImporter` parse, 0 open/non-manifold/flipped STL edges, V-strut root/tip connectivity).

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use lam_artifacts::{MeshArtifact, SdfBrickMeta, SdfCoarseMeta};
use lam_cad::step_writer::{StepAp214Writer, audit_step_file};
use lam_cad::{CadImporter, TessellationOptions, Tessellator};
use lam_hullwave::grid::{
    KelvinTables, TankGridSpec, pack_brick_meta_foiling, pack_grid_cells_2dof,
    pack_grid_cells_foiling,
};
use lam_hullwave::hullwave_grad_2dof_gen as g2;
use lam_hullwave::hullwave_grad_foiling_gen as gf;
use lam_hydro::hull_cad_gen as hc;
use lam_hydro::pad_linear_3d_f64;
use lam_opt::{LbfgsConfig, lbfgs_b_minimize};
use lam_rt::{Backend, Buffer, Runtime};

const RHO: f64 = 1000.0;
const GRAV: f64 = 9.81;

const GL16_X: [f64; 16] = [
    -0.989400934991649932596,
    -0.944575023073232576078,
    -0.865631202387831743880,
    -0.755404408355003033895,
    -0.617876244402643748447,
    -0.458016777657227386342,
    -0.281603550779258913230,
    -0.095012509837637440185,
    0.095012509837637440185,
    0.281603550779258913230,
    0.458016777657227386342,
    0.617876244402643748447,
    0.755404408355003033895,
    0.865631202387831743880,
    0.944575023073232576078,
    0.989400934991649932596,
];

const GL16_W: [f64; 16] = [
    0.027152459411754094852,
    0.062253523938647892863,
    0.095158511682492784810,
    0.124628971255533872052,
    0.149595988816576732081,
    0.169156519395002538189,
    0.182603415044923588867,
    0.189450610455068496285,
    0.189450610455068496285,
    0.182603415044923588867,
    0.169156519395002538189,
    0.149595988816576732081,
    0.124628971255533872052,
    0.095158511682492784810,
    0.062253523938647892863,
    0.027152459411754094852,
];

// ============================================================================
// 1. Sparse Linear Two-Level SDFBrick Padding Operator & Exact Transpose
// ============================================================================

fn pad_1d_weights(n: usize, p_idx: usize, even_low: bool) -> Vec<(usize, f64)> {
    if n == 1 {
        return vec![(0, 1.0)];
    }
    if (1..=n).contains(&p_idx) {
        return vec![(p_idx - 1, 1.0)];
    }
    if p_idx == 0 {
        return if even_low {
            vec![(1, 1.0)]
        } else {
            vec![(0, 2.0), (1, -1.0)]
        };
    }
    if p_idx == n + 1 {
        return vec![(n - 1, 2.0), (n - 2, -1.0)];
    }
    panic!("invalid padded index {p_idx} for n={n}");
}

/// Exact transpose (VJP) of `pad_linear_3d_f64(values, dims, sym_axis)`.
fn pad_linear_3d_vjp(d_padded: &[f64], dims: [usize; 3], sym_axis: i32) -> Vec<f64> {
    let [nx, ny, nz] = dims;
    let (px, py, pz) = (nx + 2, ny + 2, nz + 2);
    assert_eq!(d_padded.len(), px * py * pz);

    // Reverse x-pad
    let mut g_yz = vec![0.0; nx * py * pz];
    if nx == 1 {
        for ix in 0..px {
            for iy in 0..py {
                for iz in 0..pz {
                    g_yz[iy * pz + iz] += d_padded[(ix * py + iy) * pz + iz];
                }
            }
        }
    } else {
        for ix in 0..nx {
            for iy in 0..py {
                for iz in 0..pz {
                    g_yz[(ix * py + iy) * pz + iz] += d_padded[((ix + 1) * py + iy) * pz + iz];
                }
            }
        }
        for iy in 0..py {
            for iz in 0..pz {
                let g0 = d_padded[iy * pz + iz];
                if sym_axis == 0 {
                    g_yz[(py + iy) * pz + iz] += g0;
                } else {
                    g_yz[iy * pz + iz] += 2.0 * g0;
                    g_yz[(py + iy) * pz + iz] -= g0;
                }
                let gn = d_padded[((nx + 1) * py + iy) * pz + iz];
                g_yz[((nx - 1) * py + iy) * pz + iz] += 2.0 * gn;
                g_yz[((nx - 2) * py + iy) * pz + iz] -= gn;
            }
        }
    }

    // Reverse y-pad
    let mut g_z = vec![0.0; nx * ny * pz];
    if ny == 1 {
        for ix in 0..nx {
            for iy in 0..py {
                for iz in 0..pz {
                    g_z[ix * pz + iz] += g_yz[(ix * py + iy) * pz + iz];
                }
            }
        }
    } else {
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..pz {
                    g_z[(ix * ny + iy) * pz + iz] += g_yz[(ix * py + (iy + 1)) * pz + iz];
                }
            }
            for iz in 0..pz {
                let g0 = g_yz[(ix * py) * pz + iz];
                if sym_axis == 1 {
                    g_z[(ix * ny + 1) * pz + iz] += g0;
                } else {
                    g_z[(ix * ny) * pz + iz] += 2.0 * g0;
                    g_z[(ix * ny + 1) * pz + iz] -= g0;
                }
                let gn = g_yz[(ix * py + (ny + 1)) * pz + iz];
                g_z[(ix * ny + (ny - 1)) * pz + iz] += 2.0 * gn;
                g_z[(ix * ny + (ny - 2)) * pz + iz] -= gn;
            }
        }
    }

    // Reverse z-pad
    let mut g_in = vec![0.0; nx * ny * nz];
    if nz == 1 {
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..pz {
                    g_in[ix * ny + iy] += g_z[(ix * ny + iy) * pz + iz];
                }
            }
        }
    } else {
        for ix in 0..nx {
            for iy in 0..ny {
                let base_in = (ix * ny + iy) * nz;
                let base_z = (ix * ny + iy) * pz;
                for iz in 0..nz {
                    g_in[base_in + iz] += g_z[base_z + iz + 1];
                }
                let g0 = g_z[base_z];
                if sym_axis == 2 {
                    g_in[base_in + 1] += g0;
                } else {
                    g_in[base_in] += 2.0 * g0;
                    g_in[base_in + 1] -= g0;
                }
                let gn = g_z[base_z + (nz + 1)];
                g_in[base_in + (nz - 1)] += 2.0 * gn;
                g_in[base_in + (nz - 2)] -= gn;
            }
        }
    }
    g_in
}

// ============================================================================
// 2. Parametric Variational B-Spline Hull CAD Engine (`lam_cad/hull_cad.lay`)
// ============================================================================

fn hull_target_volume_and_grad(theta_hull: [f64; 3], l: f64, b0: f64, t0: f64) -> (f64, [f64; 3]) {
    let [th_p, th_l, th_r] = theta_hull;
    let scale = (2.0 / 3.0) * l;
    let mut vol = 0.0;
    let mut dv_dp = 0.0;
    let mut dv_dl = 0.0;
    let mut dv_dr = 0.0;
    for k in 0..16 {
        let xi = GL16_X[k];
        let w = GL16_W[k];
        let omx2 = 1.0 - xi * xi;
        let phi_p = (omx2 * omx2) * (xi * xi - 1.0 / 7.0);
        let phi_l = xi * (omx2 * omx2);
        let phi_r = -xi * omx2;
        let t_xi = t0 + th_r * phi_r;
        let y_wl = 0.5 * b0 * omx2 + th_p * phi_p + th_l * phi_l;
        vol += w * t_xi * y_wl;
        dv_dp += w * t_xi * phi_p;
        dv_dl += w * t_xi * phi_l;
        dv_dr += w * phi_r * y_wl;
    }
    (scale * vol, [scale * dv_dp, scale * dv_dl, scale * dv_dr])
}

fn non_empty_spans(knots: &[f64]) -> Vec<i32> {
    let last = knots.len() - 5;
    (3..=last)
        .filter(|&i| knots[i + 1] > knots[i])
        .map(|i| i as i32)
        .collect()
}

struct VariationalHullCadEngine {
    kernels: hc::HullCadKernels,
    l: f64,
    b0: f64,
    t0: f64,
    f0: f64,
    v0: f64,
    nu: usize,
    nv: usize,
    u_knots: Vec<f64>,
    v_knots: Vec<f64>,
    c_u: Vec<f64>,
    c_v: Vec<f64>,
    dof_buf: Buffer<i32>,
    uk_buf: Buffer<f64>,
    vk_buf: Buffer<f64>,
    c_proj_w: Buffer<f64>,
    sys_mats: [Buffer<f64>; 3],
    fair_zero: Buffer<f64>,
    zero_base: Buffer<hc::Vec3_F64>,
    pin_m: [Buffer<f64>; 3],
    pin_s: [Buffer<f64>; 3],
    seed_u: Buffer<f64>,
    seed_v: Buffer<f64>,
    sign_u: Buffer<f64>,
    sign_v: Buffer<f64>,
    sign_t_idx: Buffer<i32>,
    bake_params: hc::VbsSdfBakeParams,
}

impl VariationalHullCadEngine {
    fn new(rt: &Runtime, l: f64, b0: f64, t0: f64, f0: f64, nu: usize, nv: usize) -> Result<Self, String> {
        let kernels = hc::HullCadKernels::new(rt).map_err(|e| e.to_string())?;
        let n_dof = nu * nv;
        let v0 = (4.0 / 9.0) * l * b0 * t0;

        let mut u_knots = vec![0.0; 3];
        for i in 0..(nu - 2) {
            u_knots.push((i as f64) / ((nu - 3) as f64));
        }
        u_knots.extend_from_slice(&[1.0, 1.0, 1.0]);

        let mut v_knots = vec![0.0; 3];
        for i in 0..(nv - 2) {
            v_knots.push((i as f64) / ((nv - 3) as f64));
        }
        v_knots.extend_from_slice(&[1.0, 1.0, 1.0]);

        let u_spans = non_empty_spans(&u_knots);
        let v_spans = non_empty_spans(&v_knots);
        let (nus, nvs) = (u_spans.len(), v_spans.len());
        let nq = nus * 4 * nvs * 4;
        let dof_idx: Vec<i32> = (0..n_dof as i32).collect();
        let q_idx: Vec<i32> = (0..nq as i32).collect();

        // 15 longitudinal stations x 9 girth samples
        let (n_st, n_gv) = (15usize, 9usize);
        let mut c_u = Vec::with_capacity(n_st * n_gv);
        let mut c_v = Vec::with_capacity(n_st * n_gv);
        let mut c_w = Vec::with_capacity(n_st * n_gv);
        for iu in 0..n_st {
            let uv = (iu as f64) / ((n_st - 1) as f64);
            let is_end = iu == 0 || iu + 1 == n_st;
            for iv in 0..n_gv {
                let vv = (iv as f64) / ((n_gv - 1) as f64);
                let is_edge = iv == 0 || iv + 1 == n_gv;
                c_u.push(uv);
                c_v.push(vv);
                c_w.push(if is_end || is_edge { 400.0 } else { 80.0 });
            }
        }
        let nc = c_u.len();
        let c_side = vec![1i32; nc];

        let dof_buf = rt.buffer_from_slice(&dof_idx).map_err(|e| e.to_string())?;
        let q_buf = rt.buffer_from_slice(&q_idx).map_err(|e| e.to_string())?;
        let uk_buf = rt.buffer_from_slice(&u_knots).map_err(|e| e.to_string())?;
        let vk_buf = rt.buffer_from_slice(&v_knots).map_err(|e| e.to_string())?;
        let usp_buf = rt.buffer_from_slice(&u_spans).map_err(|e| e.to_string())?;
        let vsp_buf = rt.buffer_from_slice(&v_spans).map_err(|e| e.to_string())?;
        let cu_buf = rt.buffer_from_slice(&c_u).map_err(|e| e.to_string())?;
        let cv_buf = rt.buffer_from_slice(&c_v).map_err(|e| e.to_string())?;
        let cw_buf = rt.buffer_from_slice(&c_w).map_err(|e| e.to_string())?;
        let cs_buf = rt.buffer_from_slice(&c_side).map_err(|e| e.to_string())?;

        let c_proj_w = kernels
            .hull_vbs_constraint_proj_f64(&dof_buf, &uk_buf, &vk_buf, &cu_buf, &cv_buf, &cw_buf, &cs_buf, nu as i32, nv as i32, 1)
            .map_err(|e| e.to_string())?;
        let c_raw = kernels
            .hull_vbs_constraint_proj_f64(&dof_buf, &uk_buf, &vk_buf, &cu_buf, &cv_buf, &cw_buf, &cs_buf, nu as i32, nv as i32, 0)
            .map_err(|e| e.to_string())?;

        // Pin y == 0 identically along keel (j=0), stern post (m=0), and bow stem (m=nu-1)
        let mut pin_m_vec = [vec![0.0; n_dof], vec![0.0; n_dof], vec![0.0; n_dof]];
        let pin_s_vec = [vec![0.0; n_dof], vec![0.0; n_dof], vec![0.0; n_dof]];
        let mut y_pinned_dofs = Vec::new();
        for j in 0..nv {
            for m in 0..nu {
                if j == 0 || m == 0 || m + 1 == nu {
                    let dof = j * nu + m;
                    pin_m_vec[1][dof] = 1.0;
                    y_pinned_dofs.push(dof);
                }
            }
        }
        let pin_m = [
            rt.buffer_from_slice(&pin_m_vec[0]).map_err(|e| e.to_string())?,
            rt.buffer_from_slice(&pin_m_vec[1]).map_err(|e| e.to_string())?,
            rt.buffer_from_slice(&pin_m_vec[2]).map_err(|e| e.to_string())?,
        ];
        let pin_s = [
            rt.buffer_from_slice(&pin_s_vec[0]).map_err(|e| e.to_string())?,
            rt.buffer_from_slice(&pin_s_vec[1]).map_err(|e| e.to_string())?,
            rt.buffer_from_slice(&pin_s_vec[2]).map_err(|e| e.to_string())?,
        ];
        let fair_zero = rt.alloc_zeroed::<f64>(n_dof * n_dof).map_err(|e| e.to_string())?;
        let zero_base = rt.alloc_zeroed::<hc::Vec3_F64>(n_dof).map_err(|e| e.to_string())?;
        let chine_lu = rt.buffer_from_slice(&vec![1.0f64; nus]).map_err(|e| e.to_string())?;

        let ap = hc::VbsAssembleParams {
            nu: nu as i32,
            nv: nv as i32,
            stretchW: 0.05,
            fadeV: 0.0,
            fadeU0: 0.0,
            fadeU1: 1.0,
            fadeTanW: 0.0,
            fadeCurvW: 0.0,
            symEdge: 0,
            symAxis: 1,
            rbAxis: 2,
            rbWeight: 5.0e5,
        };
        let sys_dims = hc::HullVbsSystemAxisF64Dims {
            N: n_dof,
            NUK: u_knots.len(),
            NVK: v_knots.len(),
            NUS: nus,
            NC: nc,
        };

        let build_sys = |metric_buf: &Buffer<hc::VbsQuadMetric>, l_ref: f64| -> Result<[Buffer<f64>; 3], String> {
            let bend = kernels
                .hull_vbs_fairing_mat_f64(&dof_buf, &uk_buf, &vk_buf, &usp_buf, &vsp_buf, metric_buf, nu as i32, 0)
                .map_err(|e| e.to_string())?;
            let stretch = kernels
                .hull_vbs_fairing_mat_f64(&dof_buf, &uk_buf, &vk_buf, &usp_buf, &vsp_buf, metric_buf, nu as i32, 1)
                .map_err(|e| e.to_string())?;
            let sx = kernels
                .hull_vbs_system_axis_f64(sys_dims, &bend, &stretch, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_buf, &chine_lu, l_ref, ap, 0)
                .map_err(|e| e.to_string())?;
            let sy_raw = kernels
                .hull_vbs_system_axis_f64(sys_dims, &bend, &stretch, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_buf, &chine_lu, l_ref, ap, 1)
                .map_err(|e| e.to_string())?;
            let sz = kernels
                .hull_vbs_system_axis_f64(sys_dims, &bend, &stretch, &c_proj_w, &c_raw, &uk_buf, &vk_buf, &usp_buf, &chine_lu, l_ref, ap, 2)
                .map_err(|e| e.to_string())?;
            // Apply Dirichlet pin on stern post (m=0) and bow stem (m=nu-1) in sysY in addition to keel (j=0)
            let mut sy_vec = sy_raw.to_vec();
            for &dof in &y_pinned_dofs {
                for k in 0..n_dof {
                    sy_vec[dof * n_dof + k] = 0.0;
                    sy_vec[k * n_dof + dof] = 0.0;
                }
                sy_vec[dof * n_dof + dof] = 1.0;
            }
            let sy = rt.buffer_from_slice(&sy_vec).map_err(|e| e.to_string())?;
            Ok([sx, sy, sz])
        };

        let seed_u_vec: Vec<f64> = (0..25).map(|i| (i as f64) / 24.0).collect();
        let seed_v_vec: Vec<f64> = (0..15).map(|i| (i as f64) / 14.0).collect();
        let sign_u_vec: Vec<f64> = (0..19).map(|i| (i as f64) / 18.0).collect();
        let sign_v_vec: Vec<f64> = (0..11).map(|i| (i as f64) / 10.0).collect();
        let nst = 4 * (sign_u_vec.len() - 1) * (sign_v_vec.len() - 1) + (2 * (sign_u_vec.len() - 1) - 2);
        let sign_t_vec: Vec<i32> = (0..nst as i32).collect();

        let seed_u = rt.buffer_from_slice(&seed_u_vec).map_err(|e| e.to_string())?;
        let seed_v = rt.buffer_from_slice(&seed_v_vec).map_err(|e| e.to_string())?;
        let sign_u = rt.buffer_from_slice(&sign_u_vec).map_err(|e| e.to_string())?;
        let sign_v = rt.buffer_from_slice(&sign_v_vec).map_err(|e| e.to_string())?;
        let sign_t_idx = rt.buffer_from_slice(&sign_t_vec).map_err(|e| e.to_string())?;
        let bake_params = hc::VbsSdfBakeParams {
            nu: nu as i32,
            nv: nv as i32,
            symY: 0.0,
            vChine: 0.0,
            capDeck: 1,
            capTransom: 0,
            capBow: 0,
        };

        // Pass 1: uniform metric bootstrap on baseline theta = [0, 0, 0]
        let unif_met = rt
            .buffer_from_slice(&vec![hc::VbsQuadMetric { lu: 1.0, lv: 1.0, lRef: 1.0 }; nq])
            .map_err(|e| e.to_string())?;
        let sys_p1 = build_sys(&unif_met, 1.0)?;

        let tgt0 = Self::eval_targets_static(&c_u, &c_v, l, b0, t0, f0, v0, [0.0, 0.0, 0.0]).0;
        let tgt0_v3: Vec<hc::Vec3_F64> = tgt0
            .iter()
            .map(|p| hc::Vec3_F64 { x: p[0], y: p[1], z: p[2] })
            .collect();
        let tgt0_buf = rt.buffer_from_slice(&tgt0_v3).map_err(|e| e.to_string())?;
        let boot_ctrl = kernels
            .hull_vbs_solve_f64(
                &sys_p1[0],
                &sys_p1[1],
                &sys_p1[2],
                &fair_zero,
                &c_proj_w,
                &tgt0_buf,
                &zero_base,
                &pin_m[0],
                &pin_m[1],
                &pin_m[2],
                &pin_s[0],
                &pin_s[1],
                &pin_s[2],
            )
            .map_err(|e| e.to_string())?;

        // Pass 2: physical arc-length metric frozen on baseline cruiser surface
        let phys_met = kernels
            .hull_vbs_metric_f64(&boot_ctrl, &uk_buf, &vk_buf, &usp_buf, &vsp_buf, &q_buf, nu as i32)
            .map_err(|e| e.to_string())?;
        let l_ref = phys_met.as_slice()[0].lRef;
        let sys_mats = build_sys(&phys_met, l_ref)?;

        Ok(Self {
            kernels,
            l,
            b0,
            t0,
            f0,
            v0,
            nu,
            nv,
            u_knots,
            v_knots,
            c_u,
            c_v,
            dof_buf,
            uk_buf,
            vk_buf,
            c_proj_w,
            sys_mats,
            fair_zero,
            zero_base,
            pin_m,
            pin_s,
            seed_u,
            seed_v,
            sign_u,
            sign_v,
            sign_t_idx,
            bake_params,
        })
    }

    fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    fn eval_targets_and_jac(&self, theta_hull: [f64; 3]) -> (Vec<[f64; 3]>, [Vec<[f64; 3]>; 3]) {
        Self::eval_targets_static(&self.c_u, &self.c_v, self.l, self.b0, self.t0, self.f0, self.v0, theta_hull)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_targets_static(
        c_u: &[f64],
        c_v: &[f64],
        l: f64,
        b0: f64,
        t0: f64,
        f0: f64,
        v0: f64,
        theta_hull: [f64; 3],
    ) -> (Vec<[f64; 3]>, [Vec<[f64; 3]>; 3]) {
        let nc = c_u.len();
        let [th_p, th_l, th_r] = theta_hull;
        let (vol_raw, dvol_raw) = hull_target_volume_and_grad(theta_hull, l, b0, t0);
        let alpha_v = v0 / vol_raw;
        let dalpha_v = [
            -(v0 / (vol_raw * vol_raw)) * dvol_raw[0],
            -(v0 / (vol_raw * vol_raw)) * dvol_raw[1],
            -(v0 / (vol_raw * vol_raw)) * dvol_raw[2],
        ];
        let v_wl = t0 / (t0 + f0);

        let mut targets = Vec::with_capacity(nc);
        let mut jac = [
            vec![[0.0; 3]; nc],
            vec![[0.0; 3]; nc],
            vec![[0.0; 3]; nc],
        ];

        for k in 0..nc {
            let u = c_u[k];
            let v = c_v[k];
            let xi = 2.0 * u - 1.0;
            let x = 0.5 * l * xi;
            let omx2 = (1.0 - xi * xi).max(0.0);
            let phi_p = (omx2 * omx2) * (xi * xi - 1.0 / 7.0);
            let phi_l = xi * (omx2 * omx2);
            let phi_r = -xi * omx2;

            let t_u = t0 + th_r * phi_r;
            let below = v <= v_wl;
            let ang_sub = 0.5 * PI * (v / v_wl).min(1.0);
            let ang_top = 0.5 * PI * ((v - v_wl) / (1.0 - v_wl)).max(0.0);
            let (sin_sub, cos_sub) = ang_sub.sin_cos();
            let sin_top = ang_top.sin();

            let z = if below { -t_u * cos_sub } else { f0 * sin_top };
            let dz_dthr = if below { -phi_r * cos_sub } else { 0.0 };
            let fz = if below { sin_sub * sin_sub } else { 1.0 + 0.08 * sin_top * sin_top };
            let y_base = (0.5 * b0 * omx2 + th_p * phi_p + th_l * phi_l) * fz;
            let pinned = v <= 1.0e-14 || u <= 1.0e-14 || u >= 1.0 - 1.0e-14;
            let y = if pinned { 0.0 } else { alpha_v * y_base };

            targets.push([x, y, z]);
            if !pinned {
                jac[0][k][1] = dalpha_v[0] * y_base + alpha_v * phi_p * fz;
                jac[1][k][1] = dalpha_v[1] * y_base + alpha_v * phi_l * fz;
                jac[2][k][1] = dalpha_v[2] * y_base;
            }
            jac[2][k][2] = dz_dthr;
        }
        (targets, jac)
    }

    fn solve_controls_from_targets(&self, targets: &[[f64; 3]]) -> Result<(Buffer<hc::Vec3_F64>, Vec<[f64; 3]>), String> {
        let tgt_v3: Vec<hc::Vec3_F64> = targets
            .iter()
            .map(|p| hc::Vec3_F64 { x: p[0], y: p[1], z: p[2] })
            .collect();
        let tgt_buf = self.runtime().buffer_from_slice(&tgt_v3).map_err(|e| e.to_string())?;
        let ctrl_buf = self
            .kernels
            .hull_vbs_solve_f64(
                &self.sys_mats[0],
                &self.sys_mats[1],
                &self.sys_mats[2],
                &self.fair_zero,
                &self.c_proj_w,
                &tgt_buf,
                &self.zero_base,
                &self.pin_m[0],
                &self.pin_m[1],
                &self.pin_m[2],
                &self.pin_s[0],
                &self.pin_s[1],
                &self.pin_s[2],
            )
            .map_err(|e| e.to_string())?;
        let ctrl_vec: Vec<[f64; 3]> = ctrl_buf.as_slice().iter().map(|c| [c.x, c.y, c.z]).collect();
        Ok((ctrl_buf, ctrl_vec))
    }

    fn solve_controls_vjp(&self, targets: &[[f64; 3]], d_ctrl: &[[f64; 3]]) -> Result<Vec<[f64; 3]>, String> {
        let tgt_v3: Vec<hc::Vec3_F64> = targets
            .iter()
            .map(|p| hc::Vec3_F64 { x: p[0], y: p[1], z: p[2] })
            .collect();
        let d_ctrl_v3: Vec<hc::Vec3_F64> = d_ctrl
            .iter()
            .map(|g| hc::Vec3_F64 { x: g[0], y: g[1], z: g[2] })
            .collect();
        let tgt_buf = self.runtime().buffer_from_slice(&tgt_v3).map_err(|e| e.to_string())?;
        let d_ctrl_buf = self.runtime().buffer_from_slice(&d_ctrl_v3).map_err(|e| e.to_string())?;
        let (_, tape) = self
            .kernels
            .hull_vbs_solve_f64_fwd(
                &self.sys_mats[0],
                &self.sys_mats[1],
                &self.sys_mats[2],
                &self.fair_zero,
                &self.c_proj_w,
                &tgt_buf,
                &self.zero_base,
                &self.pin_m[0],
                &self.pin_m[1],
                &self.pin_m[2],
                &self.pin_s[0],
                &self.pin_s[1],
                &self.pin_s[2],
            )
            .map_err(|e| e.to_string())?;
        let grad = self
            .kernels
            .hull_vbs_solve_f64_bwd(&tape, &d_ctrl_buf)
            .map_err(|e| e.to_string())?;
        Ok(grad.d_targets.as_slice().iter().map(|g| [g.x, g.y, g.z]).collect())
    }

    fn build_watertight_tris(&self, ctrl_buf: &Buffer<hc::Vec3_F64>, nu_mesh: usize, nv_mesh: usize) -> Result<Vec<[[f64; 3]; 3]>, String> {
        let u_g: Vec<f64> = (0..nu_mesh).map(|i| (i as f64) / ((nu_mesh - 1) as f64)).collect();
        let v_g: Vec<f64> = (0..nv_mesh).map(|i| (i as f64) / ((nv_mesh - 1) as f64)).collect();
        let nt = 4 * (nu_mesh - 1) * (nv_mesh - 1) + (2 * (nu_mesh - 1) - 2);
        let t_idx: Vec<i32> = (0..nt as i32).collect();
        let ug_buf = self.runtime().buffer_from_slice(&u_g).map_err(|e| e.to_string())?;
        let vg_buf = self.runtime().buffer_from_slice(&v_g).map_err(|e| e.to_string())?;
        let ti_buf = self.runtime().buffer_from_slice(&t_idx).map_err(|e| e.to_string())?;
        let out_t = self
            .kernels
            .hull_vbs_watertight_tris_f32(
                ctrl_buf,
                &self.uk_buf,
                &self.vk_buf,
                &ug_buf,
                &vg_buf,
                &ti_buf,
                self.nu as i32,
                self.nv as i32,
                0.0,
                0,
                0,
            )
            .map_err(|e| e.to_string())?;
        Ok(out_t
            .as_slice()
            .iter()
            .map(|t| {
                [
                    [t.a.x as f64, t.a.y as f64, t.a.z as f64],
                    [t.b.x as f64, t.b.y as f64, t.b.z as f64],
                    [t.c.x as f64, t.c.y as f64, t.c.z as f64],
                ]
            })
            .collect())
    }

    fn submerged_volume_m3(&self, ctrl_buf: &Buffer<hc::Vec3_F64>) -> Result<f64, String> {
        let tris = self.build_watertight_tris(ctrl_buf, 97, 41)?;
        let mut vol = 0.0f64;
        let mut add_sub_tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
            let cz_n = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            let z_avg = (a[2] + b[2] + c[2]) / 3.0;
            vol += 0.5 * cz_n * z_avg;
        };
        for tri in tris {
            let zmin = tri[0][2].min(tri[1][2]).min(tri[2][2]);
            let zmax = tri[0][2].max(tri[1][2]).max(tri[2][2]);
            if zmin >= 0.0 {
                continue;
            }
            if zmax <= 0.0 {
                add_sub_tri(tri[0], tri[1], tri[2]);
                continue;
            }
            let mut out_p: Vec<[f64; 3]> = Vec::with_capacity(4);
            for idx in 0..3 {
                let cur = tri[idx];
                let prv = tri[(idx + 2) % 3];
                let cur_in = cur[2] <= 0.0;
                let prv_in = prv[2] <= 0.0;
                if cur_in != prv_in {
                    let t = (0.0 - prv[2]) / (cur[2] - prv[2]);
                    out_p.push([
                        prv[0] + t * (cur[0] - prv[0]),
                        prv[1] + t * (cur[1] - prv[1]),
                        prv[2] + t * (cur[2] - prv[2]),
                    ]);
                }
                if cur_in {
                    out_p.push(cur);
                }
            }
            for k in 1..(out_p.len().saturating_sub(1)) {
                add_sub_tri(out_p[0], out_p[k], out_p[k + 1]);
            }
        }
        Ok(vol)
    }

    fn bake_sdf_points(
        &self,
        ctrl_buf: &Buffer<hc::Vec3_F64>,
        pts_buf: &Buffer<hc::Vec3_F64>,
    ) -> Result<(Vec<f64>, Buffer<hc::VbsSdfHit>), String> {
        let sign_tris = self
            .kernels
            .hull_vbs_watertight_tris_f32(
                ctrl_buf,
                &self.uk_buf,
                &self.vk_buf,
                &self.sign_u,
                &self.sign_v,
                &self.sign_t_idx,
                self.nu as i32,
                self.nv as i32,
                0.0,
                0,
                0,
            )
            .map_err(|e| e.to_string())?;
        let hits = self
            .kernels
            .hull_vbs_sdf_bake_f64(
                ctrl_buf,
                &self.uk_buf,
                &self.vk_buf,
                &self.seed_u,
                &self.seed_v,
                &sign_tris,
                pts_buf,
                self.bake_params,
            )
            .map_err(|e| e.to_string())?;
        let phis: Vec<f64> = hits.as_slice().iter().map(|h| h.phi).collect();
        Ok((phis, hits))
    }

    fn pullback_sdf_hits(
        &self,
        hits: &Buffer<hc::VbsSdfHit>,
        grad_phi: &[f64],
    ) -> Result<Vec<[f64; 3]>, String> {
        let gp_buf = self.runtime().buffer_from_slice(grad_phi).map_err(|e| e.to_string())?;
        let out_pb = self
            .kernels
            .hull_vbs_sdf_pullback_f64(
                &self.dof_buf,
                &self.uk_buf,
                &self.vk_buf,
                hits,
                &gp_buf,
                self.nu as i32,
                self.nv as i32,
            )
            .map_err(|e| e.to_string())?;
        Ok(out_pb.as_slice().iter().map(|g| [g.x, g.y, g.z]).collect())
    }
}

struct DirectVbsTwoLevelBrickBaker {
    meta: SdfBrickMeta,
    slots: Vec<i32>,
    pool_len: usize,
    pts_coarse_buf: Buffer<hc::Vec3_F64>,
    pts_fine_u_buf: Buffer<hc::Vec3_F64>,
    np_fine_u: usize,
    map_p_out: Vec<usize>,
    map_u_idx: Vec<usize>,
    map_weight: Vec<f64>,
}

impl DirectVbsTwoLevelBrickBaker {
    fn new(
        cad: &VariationalHullCadEngine,
        ctrl_base: &Buffer<hc::Vec3_F64>,
        l: f64,
        b: f64,
        t: f64,
        f: f64,
        fine_spacing: f64,
        band: f64,
        block_size: usize,
    ) -> Result<Self, String> {
        let pad = 0.11;
        let (x0, x1) = (-0.5 * l - pad, 0.5 * l + pad);
        let (y0, y1) = (0.0, 0.5 * b + pad);
        let (z0, z1) = (-t - pad, f + pad);
        let nx = ((x1 - x0) / fine_spacing).ceil() as usize + 1;
        let ny = ((y1 - y0) / fine_spacing).ceil() as usize + 1;
        let nz = ((z1 - z0) / fine_spacing).ceil() as usize + 1;
        let ch = fine_spacing * 4.0;
        let cnx = ((x1 - x0) / ch).ceil() as usize + 1;
        let cny = ((y1 - y0) / ch).ceil() as usize + 1;
        let cnz = ((z1 - z0) / ch).ceil() as usize + 1;
        let sym_axis = 1i32;

        let bdx = nx.div_ceil(block_size);
        let bdy = ny.div_ceil(block_size);
        let bdz = nz.div_ceil(block_size);

        let mut pts_coarse = Vec::with_capacity(cnx * cny * cnz);
        for ix in 0..cnx {
            for iy in 0..cny {
                for iz in 0..cnz {
                    pts_coarse.push(hc::Vec3_F64 {
                        x: x0 + (ix as f64) * ch,
                        y: y0 + (iy as f64) * ch,
                        z: z0 + (iz as f64) * ch,
                    });
                }
            }
        }
        let pts_coarse_buf = cad.runtime().buffer_from_slice(&pts_coarse).map_err(|e| e.to_string())?;

        let mut blk_centers = Vec::with_capacity(bdx * bdy * bdz);
        let mut blk_radii = Vec::with_capacity(bdx * bdy * bdz);
        let mut blk_coords = Vec::with_capacity(bdx * bdy * bdz);
        for bx in 0..bdx {
            for by in 0..bdy {
                for bz in 0..bdz {
                    let cx = block_size.min(nx - bx * block_size);
                    let cy = block_size.min(ny - by * block_size);
                    let cz = block_size.min(nz - bz * block_size);
                    blk_centers.push(hc::Vec3_F64 {
                        x: x0 + ((bx * block_size) as f64 + 0.5 * ((cx - 1) as f64)) * fine_spacing,
                        y: y0 + ((by * block_size) as f64 + 0.5 * ((cy - 1) as f64)) * fine_spacing,
                        z: z0 + ((bz * block_size) as f64 + 0.5 * ((cz - 1) as f64)) * fine_spacing,
                    });
                    let dx = (cx - 1) as f64;
                    let dy = (cy - 1) as f64;
                    let dz = (cz - 1) as f64;
                    blk_radii.push(0.5 * fine_spacing * (dx * dx + dy * dy + dz * dz).sqrt());
                    blk_coords.push((bx, by, bz));
                }
            }
        }
        let blk_pts_buf = cad.runtime().buffer_from_slice(&blk_centers).map_err(|e| e.to_string())?;
        let (phi_blk, _) = cad.bake_sdf_points(ctrl_base, &blk_pts_buf)?;

        let reach = band + fine_spacing;
        let mut slots = vec![-1i32; bdx * bdy * bdz];
        let mut active_blocks = Vec::new();
        for (idx_b, &(bx, by, bz)) in blk_coords.iter().enumerate() {
            if phi_blk[idx_b].abs() - blk_radii[idx_b] < reach {
                slots[(bx * bdy + by) * bdz + bz] = active_blocks.len() as i32;
                active_blocks.push((bx, by, bz));
            }
        }

        let eb = block_size + 2;
        let pool_len = active_blocks.len() * eb * eb * eb;
        let wx_tbl: Vec<Vec<(usize, f64)>> = (0..(nx + 2)).map(|px| pad_1d_weights(nx, px, sym_axis == 0)).collect();
        let wy_tbl: Vec<Vec<(usize, f64)>> = (0..(ny + 2)).map(|py| pad_1d_weights(ny, py, sym_axis == 1)).collect();
        let wz_tbl: Vec<Vec<(usize, f64)>> = (0..(nz + 2)).map(|pz| pad_1d_weights(nz, pz, sym_axis == 2)).collect();

        let mut needed_flat: BTreeSet<usize> = BTreeSet::new();
        let mut raw_triplets: Vec<(usize, usize, f64)> = Vec::new();
        for (s, &(bx, by, bz)) in active_blocks.iter().enumerate() {
            let s_base = s * eb * eb * eb;
            for lx in 0..eb {
                let px = bx * block_size + lx;
                if px > nx + 1 {
                    continue;
                }
                for ly in 0..eb {
                    let py = by * block_size + ly;
                    if py > ny + 1 {
                        continue;
                    }
                    for lz in 0..eb {
                        let pz = bz * block_size + lz;
                        if pz > nz + 1 {
                            continue;
                        }
                        let p_out = s_base + (lx * eb + ly) * eb + lz;
                        for &(ix, wx) in &wx_tbl[px] {
                            for &(iy, wy) in &wy_tbl[py] {
                                for &(iz, wz) in &wz_tbl[pz] {
                                    let f_idx = (ix * ny + iy) * nz + iz;
                                    needed_flat.insert(f_idx);
                                    raw_triplets.push((p_out, f_idx, wx * wy * wz));
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut flat_to_u: BTreeMap<usize, usize> = BTreeMap::new();
        let mut pts_fine_u = Vec::with_capacity(needed_flat.len());
        for (u_i, f_idx) in needed_flat.into_iter().enumerate() {
            flat_to_u.insert(f_idx, u_i);
            let ix = f_idx / (ny * nz);
            let rem = f_idx - ix * ny * nz;
            let iy = rem / nz;
            let iz = rem - iy * nz;
            pts_fine_u.push(hc::Vec3_F64 {
                x: x0 + (ix as f64) * fine_spacing,
                y: y0 + (iy as f64) * fine_spacing,
                z: z0 + (iz as f64) * fine_spacing,
            });
        }
        let np_fine_u = pts_fine_u.len();
        let pts_fine_u_buf = cad.runtime().buffer_from_slice(&pts_fine_u).map_err(|e| e.to_string())?;

        let mut map_p_out = Vec::with_capacity(raw_triplets.len());
        let mut map_u_idx = Vec::with_capacity(raw_triplets.len());
        let mut map_weight = Vec::with_capacity(raw_triplets.len());
        for (p_out, f_idx, w) in raw_triplets {
            map_p_out.push(p_out);
            map_u_idx.push(flat_to_u[&f_idx]);
            map_weight.push(w);
        }

        let meta = SdfBrickMeta {
            format_version: 2,
            dims: [nx, ny, nz],
            origin: [x0, y0, z0],
            spacing: [fine_spacing; 3],
            block_size,
            block_dims: [bdx, bdy, bdz],
            active_blocks: active_blocks.len(),
            sym_axis,
            sym_value: 0.0,
            band,
            coarse: SdfCoarseMeta {
                dims: [cnx, cny, cnz],
                origin: [x0, y0, z0],
                spacing: [ch; 3],
            },
        };

        Ok(Self {
            meta,
            slots,
            pool_len,
            pts_coarse_buf,
            pts_fine_u_buf,
            np_fine_u,
            map_p_out,
            map_u_idx,
            map_weight,
        })
    }

    fn bake_brick(
        &self,
        cad: &VariationalHullCadEngine,
        ctrl_buf: &Buffer<hc::Vec3_F64>,
    ) -> Result<(Vec<f64>, Vec<f64>, Buffer<hc::VbsSdfHit>, Buffer<hc::VbsSdfHit>), String> {
        let (phi_f, hits_f) = cad.bake_sdf_points(ctrl_buf, &self.pts_fine_u_buf)?;
        let (phi_c, hits_c) = cad.bake_sdf_points(ctrl_buf, &self.pts_coarse_buf)?;

        let mut pool_f64 = vec![0.0; self.pool_len];
        for k in 0..self.map_p_out.len() {
            pool_f64[self.map_p_out[k]] += self.map_weight[k] * phi_f[self.map_u_idx[k]];
        }
        let coarse_f64 = pad_linear_3d_f64(&phi_c, self.meta.coarse.dims, self.meta.sym_axis);
        Ok((pool_f64, coarse_f64, hits_f, hits_c))
    }

    fn pullback_to_controls(
        &self,
        cad: &VariationalHullCadEngine,
        d_pool: &[f64],
        d_coarse: &[f64],
        hits_f: &Buffer<hc::VbsSdfHit>,
        hits_c: &Buffer<hc::VbsSdfHit>,
    ) -> Result<Vec<[f64; 3]>, String> {
        let mut d_phi_f = vec![0.0; self.np_fine_u];
        for k in 0..self.map_p_out.len() {
            d_phi_f[self.map_u_idx[k]] += self.map_weight[k] * d_pool[self.map_p_out[k]];
        }
        let d_phi_c = pad_linear_3d_vjp(d_coarse, self.meta.coarse.dims, self.meta.sym_axis);
        let d_ctrl_f = cad.pullback_sdf_hits(hits_f, &d_phi_f)?;
        let d_ctrl_c = cad.pullback_sdf_hits(hits_c, &d_phi_c)?;
        Ok(d_ctrl_f
            .into_iter()
            .zip(d_ctrl_c)
            .map(|(a, b)| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
            .collect())
    }
}

// ============================================================================
// 3. Stretched Free-Surface Tank & Stern-Foil VLM Reference Lattice
// ============================================================================

fn make_face_aligned_wigley_tank(dx_c: f64, dy_c: f64, nz_m1: usize, h_depth: f64) -> TankGridSpec {
    let n_x_half = (1.2 / dx_c).ceil() as usize;
    let mut x_core = Vec::with_capacity(2 * n_x_half);
    for i in (0..n_x_half).rev() {
        x_core.push(-((i as f64) + 0.5) * dx_c);
    }
    for i in 0..n_x_half {
        x_core.push(((i as f64) + 0.5) * dx_c);
    }
    let mut left = Vec::new();
    let mut cur = x_core[0];
    let mut step = dx_c * 1.12;
    while cur - step > -3.6 + 0.5 * step {
        cur -= step;
        left.push(cur);
        step *= 1.12;
    }
    left.push(-3.6);
    left.reverse();
    let mut right = Vec::new();
    cur = *x_core.last().unwrap();
    step = dx_c * 1.12;
    while cur + step < 2.6 - 0.5 * step {
        cur += step;
        right.push(cur);
        step *= 1.12;
    }
    right.push(2.6);
    let mut x = Vec::with_capacity(left.len() + x_core.len() + right.len());
    x.extend_from_slice(&left);
    x.extend_from_slice(&x_core);
    x.extend_from_slice(&right);

    let mut y_pos = vec![0.5 * dy_c];
    while *y_pos.last().unwrap() + dy_c <= 0.25 {
        y_pos.push(*y_pos.last().unwrap() + dy_c);
    }
    step = dy_c * 1.18;
    while *y_pos.last().unwrap() + step < 1.8 - 0.5 * step {
        y_pos.push(*y_pos.last().unwrap() + step);
        step *= 1.18;
    }
    y_pos.push(1.8);
    let mut y = Vec::with_capacity(2 * y_pos.len());
    for &v in y_pos.iter().rev() {
        y.push(-v);
    }
    y.extend_from_slice(&y_pos);

    // sigma_nodes_stretched(nz_m1, 1.15)
    let ratio: f64 = 1.15;
    let ds: Vec<f64> = (0..nz_m1).map(|k| ratio.powi((nz_m1 - 1 - k) as i32)).collect();
    let s_tot: f64 = ds.iter().sum();
    let mut sig = Vec::with_capacity(nz_m1 + 1);
    sig.push(-1.0);
    let mut acc = 0.0;
    for d in ds {
        acc += d / s_tot;
        sig.push(-1.0 + acc);
    }
    *sig.last_mut().unwrap() = 0.0;

    TankGridSpec {
        x,
        y,
        sig,
        h_depth,
        eps_scale: 0.25,
        nu_max: 4.0,
        sponge_xmin: 1.2,
        sponge_xmax: 1.2,
        sponge_ymin: 0.6,
        sponge_ymax: 0.6,
    }
}

fn build_foil_ref_lattice(nc: usize, ns: usize) -> (Vec<gf::HwgFoilRefPanel_lay_F64>, Vec<i32>) {
    let eta_edges: Vec<f64> = (0..=ns)
        .map(|i| (PI * (i as f64) / (ns as f64)).cos())
        .collect();
    let ds = 1.0 / (nc as f64);
    let nb = nc * ns;
    let mut foil_ref = Vec::with_capacity(nb);
    let mut foil_topo = Vec::with_capacity(nb);
    for ic in 0..nc {
        let s_start = (ic as f64) * ds;
        let s_end = ((ic + 1) as f64) * ds;
        let s0 = s_start + 0.25 * ds;
        let s1 = if ic + 1 == nc { 1.0 } else { s_end + 0.25 * ds };
        let sc = s_start + 0.75 * ds;
        let is_te = if ic + 1 == nc { 1i32 } else { 0i32 };
        for isp in 0..ns {
            let up_idx = if ic > 0 { ((ic - 1) * ns + isp) as i32 } else { -1i32 };
            foil_ref.push(gf::HwgFoilRefPanel_lay_F64 {
                s0,
                s1,
                sc,
                ds,
                eta0: eta_edges[isp],
                eta1: eta_edges[isp + 1],
            });
            foil_topo.push((up_idx + 1) * 2 + is_te);
        }
    }
    (foil_ref, foil_topo)
}

fn pack_wsig5_gf(w: [f64; 5]) -> gf::Tuple2 {
    gf::Tuple2::new(w[0], gf::Tuple2_2::new(w[1], gf::Tuple2_3::new(w[2], gf::Tuple2_4::new(w[3], w[4]))))
}

fn pack_wsig5_g2(w: [f64; 5]) -> g2::Tuple2 {
    g2::Tuple2::new(w[0], g2::Tuple2_2::new(w[1], g2::Tuple2_3::new(w[2], g2::Tuple2_4::new(w[3], w[4]))))
}

fn identity_pose_gf() -> gf::SdfPose_lay_F64 {
    gf::SdfPose_lay_F64 {
        cg: gf::Vec3_F64 { x: 0.0, y: 0.0, z: 0.0 },
        pivot: gf::Vec3_F64 { x: 0.0, y: 0.0, z: 0.0 },
        quat: gf::Quat2x2_F64 {
            wx: gf::Complex_F64 { re: 1.0, im: 0.0 },
            yz: gf::Complex_F64 { re: 0.0, im: 0.0 },
        },
        demihullOffset: 0.0,
    }
}

fn identity_pose_g2() -> g2::SdfPose_lay_F64 {
    g2::SdfPose_lay_F64 {
        cg: g2::Vec3_F64 { x: 0.0, y: 0.0, z: 0.0 },
        pivot: g2::Vec3_F64 { x: 0.0, y: 0.0, z: 0.0 },
        quat: g2::Quat2x2_F64 {
            wx: g2::Complex_F64 { re: 1.0, im: 0.0 },
            yz: g2::Complex_F64 { re: 0.0, im: 0.0 },
        },
        demihullOffset: 0.0,
    }
}

// ============================================================================
// 4. Stern Foil & Canted V-Strut CAD Geometry, Connectivity & Watertight STL
// ============================================================================

fn naca4_half_thickness(s: f64, tc: f64, te_frac: f64) -> f64 {
    let sc = s.clamp(0.0, 1.0);
    if sc == 0.0 {
        return 0.0;
    }
    let yt_base = 5.0
        * tc
        * (0.2969 * sc.sqrt() - 0.1260 * sc - 0.3516 * sc * sc + 0.2843 * sc.powi(3) - 0.1036 * sc.powi(4));
    yt_base.max(0.0) + 0.5 * te_frac * sc
}

fn build_stern_foil_grid_mm(
    x_f: f64,
    z_f: f64,
    alpha_root: f64,
    twist_tip: f64,
    chord_root: f64,
    tc: f64,
    half_span: f64,
    taper: f64,
    camber: f64,
    nu: usize,
    nv: usize,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let eta_0 = (1.0 + 0.02 * 0.02_f64).sqrt() - 0.02;
    let mut suc = vec![[0.0; 3]; nu * nv];
    let mut prs = vec![[0.0; 3]; nu * nv];

    let mut s_u = Vec::with_capacity(nu);
    for i in 0..nu {
        let beta = PI * (i as f64) / ((nu - 1) as f64);
        s_u.push(if i == 0 { 0.0 } else if i + 1 == nu { 1.0 } else { 0.5 * (1.0 - beta.cos()) });
    }

    for j in 0..nv {
        let y = half_span - 2.0 * half_span * (j as f64) / ((nv - 1) as f64);
        let eta = y.abs() / half_span.max(1.0e-12);
        let eta_sm = ((eta * eta + 0.02 * 0.02).sqrt() - 0.02) / eta_0.max(1.0e-12);
        let c = chord_root * (1.0 - (1.0 - taper) * eta_sm);
        let tw = alpha_root + twist_tip * eta_sm;
        let (sa, ca) = tw.sin_cos();

        for i in 0..nu {
            let s = s_u[i];
            let yt = naca4_half_thickness(s, tc, 0.008);
            let yc = 4.0 * camber * s * (1.0 - s);
            let th_c = (4.0 * camber * (1.0 - 2.0 * s)).atan();
            let (st, ct) = th_c.sin_cos();

            let s_suc = s - yt * st;
            let s_prs = s + yt * st;
            let z_suc = (yc + yt * ct) * c;
            let z_prs = (yc - yt * ct) * c;
            let xi_suc = (0.25 - s_suc) * c;
            let xi_prs = (0.25 - s_prs) * c;

            suc[i * nv + j] = [
                1000.0 * (x_f + xi_suc * ca - z_suc * sa),
                1000.0 * y,
                1000.0 * (z_f + xi_suc * sa + z_suc * ca),
            ];
            prs[i * nv + j] = [
                1000.0 * (x_f + xi_prs * ca - z_prs * sa),
                1000.0 * y,
                1000.0 * (z_f + xi_prs * sa + z_prs * ca),
            ];
        }
    }
    (suc, prs)
}

#[allow(clippy::too_many_arguments)]
fn build_mounting_strut_grid_mm(
    x_f: f64,
    z_f: f64,
    y_mount: f64,
    alpha_root: f64,
    twist_tip: f64,
    chord_root: f64,
    half_span: f64,
    taper: f64,
    camber: f64,
    nu: usize,
    nv: usize,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let sgn = if y_mount >= 0.0 { 1.0 } else { -1.0 };
    let (x_top, y_top, z_top) = (-0.78, sgn * 0.012, 0.030);
    let eta_0 = (1.0 + 0.02 * 0.02_f64).sqrt() - 0.02;
    let eta_m = y_mount.abs() / half_span.max(1.0e-12);
    let eta_sm = ((eta_m * eta_m + 0.02 * 0.02).sqrt() - 0.02) / eta_0.max(1.0e-12);
    let c_foil_mount = chord_root * (1.0 - (1.0 - taper) * eta_sm);
    let tw_mount = alpha_root + twist_tip * eta_sm;
    let zc_qc = 0.75 * camber * c_foil_mount;

    let x_bot = x_f - zc_qc * tw_mount.sin();
    let y_bot = y_mount;
    let z_bot = z_f + zc_qc * tw_mount.cos();
    let dp = [x_bot - x_top, y_bot - y_top, z_bot - z_top];

    let c_strut_top = 0.044_f64.max(0.70 * chord_root);
    let c_strut_bot = 0.48 * c_foil_mount;

    let mut s_u = Vec::with_capacity(nu);
    for i in 0..nu {
        let beta = PI * (i as f64) / ((nu - 1) as f64);
        s_u.push(if i == 0 { 0.0 } else if i + 1 == nu { 1.0 } else { 0.5 * (1.0 - beta.cos()) });
    }

    let mut suc = vec![[0.0; 3]; nu * nv];
    let mut prs = vec![[0.0; 3]; nu * nv];
    for j in 0..nv {
        let tau = (j as f64) / ((nv - 1) as f64);
        let p_ax = [
            (1.0 - tau) * x_top + tau * x_bot,
            (1.0 - tau) * y_top + tau * y_bot,
            (1.0 - tau) * z_top + tau * z_bot,
        ];
        let c_j = (1.0 - tau) * c_strut_top + tau * c_strut_bot;
        let tw_j = tau * tw_mount;
        let (sa, ca) = tw_j.sin_cos();
        let e_u = [-ca, 0.0, -sa];
        let n_raw = [
            e_u[1] * dp[2] - e_u[2] * dp[1],
            e_u[2] * dp[0] - e_u[0] * dp[2],
            e_u[0] * dp[1] - e_u[1] * dp[0],
        ];
        let n_len = (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]).sqrt().max(1.0e-12);
        let e_n = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];

        for i in 0..nu {
            let s = s_u[i];
            let xi_ij = (0.25 - s) * c_j;
            let yt_ij = naca4_half_thickness(s, 0.10, 0.008) * c_j;
            let p_c = [p_ax[0] + xi_ij * ca, p_ax[1], p_ax[2] + xi_ij * sa];
            suc[i * nv + j] = [
                1000.0 * (p_c[0] + yt_ij * e_n[0]),
                1000.0 * (p_c[1] + yt_ij * e_n[1]),
                1000.0 * (p_c[2] + yt_ij * e_n[2]),
            ];
            prs[i * nv + j] = [
                1000.0 * (p_c[0] - yt_ij * e_n[0]),
                1000.0 * (p_c[1] - yt_ij * e_n[1]),
                1000.0 * (p_c[2] - yt_ij * e_n[2]),
            ];
        }
    }
    (suc, prs)
}

fn blade_grids_to_watertight_tris_mm(suc: &[[f64; 3]], prs: &[[f64; 3]], nu: usize, nv: usize) -> Vec<[f64; 9]> {
    let mut tris = Vec::new();
    let push_tri = |dst: &mut Vec<[f64; 9]>, a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        dst.push([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]);
    };
    let push_quad = |dst: &mut Vec<[f64; 9]>, p00: [f64; 3], p10: [f64; 3], p11: [f64; 3], p01: [f64; 3]| {
        push_tri(dst, p00, p10, p11);
        push_tri(dst, p00, p11, p01);
    };
    for i in 0..(nu - 1) {
        for j in 0..(nv - 1) {
            push_quad(&mut tris, suc[i * nv + j], suc[(i + 1) * nv + j], suc[(i + 1) * nv + j + 1], suc[i * nv + j + 1]);
        }
    }
    for i in 0..(nu - 1) {
        let ir = nu - 1 - i;
        let irn = nu - 2 - i;
        for j in 0..(nv - 1) {
            push_quad(&mut tris, prs[ir * nv + j], prs[irn * nv + j], prs[irn * nv + j + 1], prs[ir * nv + j + 1]);
        }
    }
    for j in 0..(nv - 1) {
        push_quad(&mut tris, suc[(nu - 1) * nv + j], prs[(nu - 1) * nv + j], prs[(nu - 1) * nv + j + 1], suc[(nu - 1) * nv + j + 1]);
    }
    push_tri(&mut tris, suc[nv - 1], suc[nv + nv - 1], prs[nv + nv - 1]);
    for i in 1..(nu - 1) {
        push_quad(&mut tris, suc[i * nv + nv - 1], suc[(i + 1) * nv + nv - 1], prs[(i + 1) * nv + nv - 1], prs[i * nv + nv - 1]);
    }
    push_tri(&mut tris, suc[0], prs[nv], suc[nv]);
    for i in 1..(nu - 1) {
        push_quad(&mut tris, prs[i * nv], prs[(i + 1) * nv], suc[(i + 1) * nv], suc[i * nv]);
    }
    tris
}

#[allow(clippy::too_many_arguments)]
fn audit_strut_connectivity(
    cad: &VariationalHullCadEngine,
    ctrl_buf: &Buffer<hc::Vec3_F64>,
    struts: &[(&str, &[[f64; 3]], &[[f64; 3]], usize, usize)],
    x_f: f64,
    z_f: f64,
    alpha_r: f64,
    twist_t: f64,
    chord_r: f64,
    tc: f64,
    half_span: f64,
    taper: f64,
    camber: f64,
) -> Result<(), String> {
    let eta_0 = (1.0 + 0.02 * 0.02_f64).sqrt() - 0.02;
    for &(name, suc_mm, prs_mm, nu, nv) in struts {
        let mut top_pts = Vec::with_capacity(2 * nu);
        for i in 0..nu {
            let p = suc_mm[i * nv];
            top_pts.push(hc::Vec3_F64 { x: p[0] * 1.0e-3, y: p[1] * 1.0e-3, z: p[2] * 1.0e-3 });
        }
        for i in 0..nu {
            let p = prs_mm[i * nv];
            top_pts.push(hc::Vec3_F64 { x: p[0] * 1.0e-3, y: p[1] * 1.0e-3, z: p[2] * 1.0e-3 });
        }
        let top_buf = cad.runtime().buffer_from_slice(&top_pts).map_err(|e| e.to_string())?;
        let (phi_top_m, _) = cad.bake_sdf_points(ctrl_buf, &top_buf)?;
        let max_hull_sdf_mm = phi_top_m.iter().copied().fold(f64::NEG_INFINITY, f64::max) * 1000.0;
        assert!(
            max_hull_sdf_mm < -5.0,
            "{name} top root cap not embedded inside hull_vbs: max SDF = {max_hull_sdf_mm:+.2} mm"
        );

        let mut min_foil_margin_mm = f64::INFINITY;
        for grid in [suc_mm, prs_mm] {
            for i in 0..nu {
                let p = grid[i * nv + (nv - 1)];
                let (xv, yv, zv) = (p[0] * 1.0e-3, p[1] * 1.0e-3, p[2] * 1.0e-3);
                let eta_v = yv.abs() / half_span.max(1.0e-12);
                let eta_sm = ((eta_v * eta_v + 0.02 * 0.02).sqrt() - 0.02) / eta_0.max(1.0e-12);
                let c_loc = chord_r * (1.0 - (1.0 - taper) * eta_sm);
                let tw_loc = alpha_r + twist_t * eta_sm;
                let (sa_v, ca_v) = tw_loc.sin_cos();
                let xi_v = (xv - x_f) * ca_v + (zv - z_f) * sa_v;
                let zl_v = -(xv - x_f) * sa_v + (zv - z_f) * ca_v;
                let s_v = 0.25 - xi_v / c_loc.max(1.0e-12);
                let yc_v = 4.0 * camber * s_v * (1.0 - s_v) * c_loc;
                let yt_v = naca4_half_thickness(s_v.clamp(0.0, 1.0), tc, 0.008) * c_loc;
                let z_margin_mm = 1000.0 * (yt_v - (zl_v - yc_v).abs());
                let c_margin_mm = 1000.0 * c_loc * s_v.min(1.0 - s_v);
                let s_margin_mm = 1000.0 * (half_span - yv.abs());
                min_foil_margin_mm = min_foil_margin_mm.min(z_margin_mm).min(c_margin_mm).min(s_margin_mm);
            }
        }
        assert!(
            min_foil_margin_mm > 0.30,
            "{name} bottom tip cap protrudes outside stern_hydrofoil: min margin = {min_foil_margin_mm:+.3} mm"
        );
    }
    Ok(())
}

// ============================================================================
// 5. End-to-End CI Verification Test (Gates 1, 2, and 3)
// ============================================================================

struct TempDirGuard(std::path::PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn end_to_end_cad_foiling_codesign_and_ap214_step() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let cad = VariationalHullCadEngine::new(&rt, 2.0, 0.20, 0.125, 0.10, 9, 6).expect("VBS CAD engine");

    let (tgt0, _) = cad.eval_targets_and_jac([0.0, 0.0, 0.0]);
    let (ctrl0_buf, ctrl0_vec) = cad.solve_controls_from_targets(&tgt0).expect("baseline VBS solve");
    let vol0_m3 = cad.submerged_volume_m3(&ctrl0_buf).expect("baseline submerged vol");
    let baker = DirectVbsTwoLevelBrickBaker::new(&cad, &ctrl0_buf, 2.0, 0.20, 0.125, 0.10, 0.015, 0.080, 8)
        .expect("direct VBS two-level brick baker");
    let (pool0, coarse0, _, _) = baker.bake_brick(&cad, &ctrl0_buf).expect("baseline brick bake");

    // 3D stretched free-surface tank + 2x6 = 12-panel stern Hull-Vane VLM lattice
    let tank = make_face_aligned_wigley_tank(0.0625, 0.050, 9, 0.80);
    let (nx, ny, nz) = tank.dims();
    let nf = nx * ny;
    let fn_num = 0.32;
    let u_speed = fn_num * (GRAV * 2.0).sqrt();
    let awp_w = 2.0 * 0.10 * (4.0 / 3.0);
    let il_w = 2.0 * 0.10 * (2.0 / 3.0 - 2.0 / 5.0);
    let mass_w = RHO * vol0_m3;
    let (half_span, camber, taper, nu_visc_cst, wake_len) = (0.15, 0.020, 0.80, 1.09, 5.0);

    let kelvin = KelvinTables::build(&tank, u_speed, 1.0, GRAV).expect("Kelvin tables");
    let gc_f = rt.buffer_from_slice(&pack_grid_cells_foiling(&tank)).unwrap();
    let fc_f = rt.buffer_from_slice(&kelvin.pack_fs_cells_foiling(&tank)).unwrap();
    let u0_f = rt.alloc_zeroed::<gf::Complex_F64>(nf).unwrap();
    let (foil_ref_v, foil_topo_v) = build_foil_ref_lattice(2, 6);
    let nb = foil_ref_v.len();
    let g0_f = rt.alloc_zeroed::<f64>(nb).unwrap();
    let x_shape_buf = rt.buffer_from_slice(&tank.x).unwrap();
    let foil_ref_buf = rt.buffer_from_slice(&foil_ref_v).unwrap();
    let foil_topo_buf = rt.buffer_from_slice(&foil_topo_v).unwrap();
    let a_mat_buf = rt.buffer_from_slice(&kelvin.a_mat).unwrap();
    let k_inv_buf = rt.buffer_from_slice(&kelvin.k_inv).unwrap();
    let vy_buf = rt.buffer_from_slice(&kelvin.vy).unwrap();
    let vy_inv_buf = rt.buffer_from_slice(&kelvin.vy_inv).unwrap();
    let nu_m_buf = rt.buffer_from_slice(&kelvin.nu_m).unwrap();
    let slots_buf = rt.buffer_from_slice(&baker.slots).unwrap();

    let wsig_gf = pack_wsig5_gf(kelvin.wsig);
    let dims_gf = gf::Tuple2_5::new(nx as i32, gf::Tuple2_6::new(ny as i32, nz as i32));
    let (brick_dims_gf, brick_geom_gf) = pack_brick_meta_foiling(&baker.meta);
    let pose_gf = identity_pose_gf();

    let foil_k = gf::HullwaveGradFoilingKernels::new(&rt).expect("foiling grad kernels");
    let bare_k = g2::HullwaveGrad2dofKernels::new(&rt).expect("2dof bare grad kernels");

    // Bare un-foiled 2-DOF reference wave drag
    let gc_2 = rt.buffer_from_slice(&pack_grid_cells_2dof(&tank)).unwrap();
    let fc_2 = rt.buffer_from_slice(&kelvin.pack_fs_cells_2dof(&tank)).unwrap();
    let u0_2 = rt.alloc_zeroed::<g2::Complex_F64>(nf).unwrap();
    let pool0_buf = rt.buffer_from_slice(&pool0).unwrap();
    let coarse0_buf = rt.buffer_from_slice(&coarse0).unwrap();
    let dims_g2 = g2::Tuple2_5::new(nx as i32, g2::Tuple2_6::new(ny as i32, nz as i32));
    let bb0 = lam_hullwave::grid::BrickBuffersF64::from_slices(&rt, &baker.meta, &pool0, &baker.slots, &coarse0).unwrap();
    let r_bare = bare_k
        .hw_grad_steady_2dof_wave_drag_f64(
            &gc_2, &fc_2, &u0_2, g2::Complex_F64 { re: 0.0, im: 0.0 }, &x_shape_buf,
            pack_wsig5_g2(kelvin.wsig), &a_mat_buf, &k_inv_buf, &vy_buf, &vy_inv_buf, &nu_m_buf,
            tank.h_depth, RHO, GRAV, u_speed, 1.0, 0.65,
            mass_w, awp_w, il_w, dims_g2, 1.0e-9, 20000, 1.0e-8, 90, 0.0, 0.0,
            &pool0_buf, &slots_buf, &coarse0_buf, bb0.dims2, bb0.geom2, identity_pose_g2(),
        )
        .expect("bare hull 2dof drag");
    assert!(r_bare.is_finite() && r_bare > 0.0, "invalid bare drag {r_bare}");

    let foil_args = |theta: &[f64]| {
        let (x_f, z_f, alpha_r, twist_t, chord_r, tc) = (theta[3], theta[4], theta[5], theta[6], theta[7], theta[8]);
        (
            gf::Vec3_F64 { x: x_f, y: 0.0, z: z_f },
            gf::Vec3_F64 { x: alpha_r, y: twist_t, z: 0.0 },
            gf::Vec3_F64 { x: chord_r, y: taper * chord_r, z: half_span },
            gf::Complex_F64 { re: camber, im: tc },
        )
    };

    let eval_primal = |theta: &[f64], pcg_tol: f64, conv_tol: f64| -> Result<f64, String> {
        let (tgt, _) = cad.eval_targets_and_jac([theta[0], theta[1], theta[2]]);
        let (ctrl_buf, _) = cad.solve_controls_from_targets(&tgt)?;
        let (pool, coarse, _, _) = baker.bake_brick(&cad, &ctrl_buf)?;
        let pool_buf = rt.buffer_from_slice(&pool).map_err(|e| e.to_string())?;
        let coarse_buf = rt.buffer_from_slice(&coarse).map_err(|e| e.to_string())?;
        let (fpos, fang, fgeom, fsec) = foil_args(theta);
        foil_k
            .hw_grad_steady_2dof_foiling_drag_f64(
                &gc_f, &fc_f, &u0_f, gf::Complex_F64 { re: 0.0, im: 0.0 }, &g0_f, &x_shape_buf,
                &foil_ref_buf, &foil_topo_buf, fpos, fang, fgeom, fsec, nu_visc_cst, wake_len,
                wsig_gf, &a_mat_buf, &k_inv_buf, &vy_buf, &vy_inv_buf, &nu_m_buf,
                tank.h_depth, RHO, GRAV, u_speed, 1.0, 0.60,
                mass_w, awp_w, il_w, dims_gf, pcg_tol, 20000, conv_tol, 180, 0.0, 0.0,
                &pool_buf, &slots_buf, &coarse_buf, brick_dims_gf, brick_geom_gf, pose_gf,
            )
            .map_err(|e| e.to_string())
    };

    let eval_diag = |theta: &[f64]| -> Result<([f64; 8], f64), String> {
        let (tgt, _) = cad.eval_targets_and_jac([theta[0], theta[1], theta[2]]);
        let (ctrl_buf, _) = cad.solve_controls_from_targets(&tgt)?;
        let (pool, coarse, _, _) = baker.bake_brick(&cad, &ctrl_buf)?;
        let pool_buf = rt.buffer_from_slice(&pool).map_err(|e| e.to_string())?;
        let coarse_buf = rt.buffer_from_slice(&coarse).map_err(|e| e.to_string())?;
        let (fpos, fang, fgeom, fsec) = foil_args(theta);
        let (diag_buf, _, _, _) = foil_k
            .hw_foiling_steady_2dof_diag_f64(
                &gc_f, &fc_f, &u0_f, gf::Complex_F64 { re: 0.0, im: 0.0 }, &g0_f, &x_shape_buf,
                &foil_ref_buf, &foil_topo_buf, fpos, fang, fgeom, fsec, nu_visc_cst, wake_len,
                wsig_gf, &a_mat_buf, &k_inv_buf, &vy_buf, &vy_inv_buf, &nu_m_buf,
                tank.h_depth, RHO, GRAV, u_speed, 1.0, 0.60,
                mass_w, awp_w, il_w, dims_gf, 1.0e-9, 20000, 1.0e-8, 180, 0.0, 0.0,
                &pool_buf, &slots_buf, &coarse_buf, brick_dims_gf, brick_geom_gf, pose_gf,
            )
            .map_err(|e| e.to_string())?;
        let s = diag_buf.as_slice();
        let d8 = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
        Ok((d8, cad.submerged_volume_m3(&ctrl_buf)?))
    };

    let eval_val_and_grad = |theta: &[f64], pcg_tol: f64, conv_tol: f64| -> Result<(f64, Vec<f64>), String> {
        let (tgt, jac_t) = cad.eval_targets_and_jac([theta[0], theta[1], theta[2]]);
        let (ctrl_buf, _) = cad.solve_controls_from_targets(&tgt)?;
        let (pool, coarse, hits_f, hits_c) = baker.bake_brick(&cad, &ctrl_buf)?;
        let pool_buf = rt.buffer_from_slice(&pool).map_err(|e| e.to_string())?;
        let coarse_buf = rt.buffer_from_slice(&coarse).map_err(|e| e.to_string())?;
        let (fpos, fang, fgeom, fsec) = foil_args(theta);
        let (val, grad) = foil_k
            .hw_grad_steady_2dof_foiling_drag_f64_vjp(
                &gc_f, &fc_f, &u0_f, gf::Complex_F64 { re: 0.0, im: 0.0 }, &g0_f, &x_shape_buf,
                &foil_ref_buf, &foil_topo_buf, fpos, fang, fgeom, fsec, nu_visc_cst, wake_len,
                wsig_gf, &a_mat_buf, &k_inv_buf, &vy_buf, &vy_inv_buf, &nu_m_buf,
                tank.h_depth, RHO, GRAV, u_speed, 1.0, 0.60,
                mass_w, awp_w, il_w, dims_gf, pcg_tol, 20000, conv_tol, 180, 0.0, 0.0,
                &pool_buf, &slots_buf, &coarse_buf, brick_dims_gf, brick_geom_gf, pose_gf,
                1.0,
            )
            .map_err(|e| e.to_string())?;

        // Note: `HwGradSteady2dofFoilingDragF64Grad` field names are shifted by non-diff integer
        // parameters (`foilTopo`, `dims`, `pcgMaxIt`, `convMaxIt`, `slots`, `brickDims`), so
        // `d_foil_topo` = dFoilPos, `d_foil_pos` = dFoilAngles, `d_foil_angles` = dFoilGeom,
        // `d_foil_geom` = dFoilSection, `d_conv_tol` = dPool, and `d_conv_max_it` = dCoarse.
        let d_fpos = grad.d_foil_topo;
        let d_fang = grad.d_foil_pos;
        let d_fgeom = grad.d_foil_angles;
        let d_fsec = grad.d_foil_geom;
        let d_pool = grad.d_conv_tol.as_slice();
        let d_coarse = grad.d_conv_max_it.as_slice();
        assert_eq!(d_pool.len(), pool.len());
        assert_eq!(d_coarse.len(), coarse.len());

        let d_ctrl = baker.pullback_to_controls(&cad, d_pool, d_coarse, &hits_f, &hits_c)?;
        let d_tgt = cad.solve_controls_vjp(&tgt, &d_ctrl)?;
        let mut g_out = vec![0.0; 9];
        for k in 0..3 {
            let mut acc = 0.0;
            for i in 0..d_tgt.len() {
                acc += d_tgt[i][0] * jac_t[k][i][0]
                    + d_tgt[i][1] * jac_t[k][i][1]
                    + d_tgt[i][2] * jac_t[k][i][2];
            }
            g_out[k] = acc;
        }
        g_out[3] = d_fpos.x;
        g_out[4] = d_fpos.z;
        g_out[5] = d_fang.x;
        g_out[6] = d_fang.y;
        g_out[7] = d_fgeom.x + taper * d_fgeom.y;
        g_out[8] = d_fsec.im;
        Ok((val, g_out))
    };

    let names = [
        "cad_prism_m",
        "cad_lcb_m",
        "cad_rocker_m",
        "foil_x_m",
        "foil_z_m",
        "foil_alpha_rad",
        "foil_twist_rad",
        "foil_chord_m",
        "foil_tc",
    ];
    let theta0 = [
        0.000,
        0.000,
        0.000,
        -1.08,
        -0.14,
        5.2_f64.to_radians(),
        1.2_f64.to_radians(),
        0.100,
        0.155,
    ];
    let bounds = [
        (-0.025, 0.025),
        (-0.025, 0.025),
        (-0.020, 0.020),
        (-1.28, -1.03),
        (-0.22, -0.09),
        ((-2.5_f64).to_radians(), 6.0_f64.to_radians()),
        ((-3.5_f64).to_radians(), 2.5_f64.to_radians()),
        (0.048, 0.105),
        (0.085, 0.160),
    ];

    // -------------------------------------------------------------------------
    // GATE 1: 4-Kernel Cross-Package @grad + Envelope VJP vs Full-Rebake Central FD
    // -------------------------------------------------------------------------
    let (val0, g_ad0) = eval_val_and_grad(&theta0, 1.0e-11, 1.0e-10).expect("Gate 1 VJP");
    assert!(val0.is_finite() && val0 > 0.0, "invalid baseline J={val0}");

    let eps_fd = 2.0e-5;
    let mut max_rel_fd = 0.0_f64;
    let mut g_fd_vec = vec![0.0; 9];
    for k in 0..9 {
        let mut tp = theta0;
        let mut tm = theta0;
        tp[k] += eps_fd;
        tm[k] -= eps_fd;
        let vp = eval_primal(&tp, 1.0e-11, 1.0e-10).expect("FD +eps");
        let vm = eval_primal(&tm, 1.0e-11, 1.0e-10).expect("FD -eps");
        let g_fd = (vp - vm) / (2.0 * eps_fd);
        g_fd_vec[k] = g_fd;
        let rel = (g_ad0[k] - g_fd).abs() / g_fd.abs().max(g_ad0[k].abs()).max(1.0e-8);
        max_rel_fd = max_rel_fd.max(rel);
        eprintln!(
            "  Gate 1 dJ/d({:15}): AD = {:+13.6e} | FD = {:+13.6e} | rel = {:.2e}",
            names[k], g_ad0[k], g_fd, rel
        );
    }
    let dot_gg: f64 = g_ad0.iter().zip(&g_fd_vec).map(|(a, b)| a * b).sum();
    let n_ad: f64 = g_ad0.iter().map(|a| a * a).sum::<f64>().sqrt();
    let n_fd: f64 = g_fd_vec.iter().map(|a| a * a).sum::<f64>().sqrt();
    let cos_sim = dot_gg / (n_ad * n_fd);
    assert!(
        max_rel_fd < 1.0e-3,
        "Gate 1 cross-package CAD->CFD VJP max_rel {max_rel_fd:.2e} >= 1e-3"
    );
    assert!(
        cos_sim > 0.999999,
        "Gate 1 gradient cosine similarity {cos_sim:.9} <= 0.999999"
    );

    // -------------------------------------------------------------------------
    // GATE 2: Constant-Displacement Joint L-BFGS-B Hull-CAD + Stern-Foil Co-Design
    // -------------------------------------------------------------------------
    let (diag0, vol_init) = eval_diag(&theta0).expect("baseline diag");
    let scales = [0.018, 0.018, 0.015, 0.15, 0.06, 0.05, 0.05, 0.04, 0.04];
    let x0_s: Vec<f64> = (0..9).map(|k| theta0[k] / scales[k]).collect();
    let bounds_s: Vec<(f64, f64)> = (0..9).map(|k| (bounds[k].0 / scales[k], bounds[k].1 / scales[k])).collect();

    let lbfgs_cfg = LbfgsConfig {
        max_iters: 6,
        history_size: 6,
        gtol: 1.0e-6,
    };
    let opt_res = lbfgs_b_minimize(&x0_s, &bounds_s, &lbfgs_cfg, |x_s| {
        let mut th = [0.0; 9];
        for k in 0..9 {
            th[k] = x_s[k] * scales[k];
        }
        let (val, g_th) = eval_val_and_grad(&th, 1.0e-9, 1.0e-8)?;
        let g_s: Vec<f64> = (0..9).map(|k| g_th[k] * scales[k]).collect();
        Ok::<_, String>((val, g_s))
    })
    .expect("Gate 2 L-BFGS-B");

    let mut theta_opt = [0.0; 9];
    for k in 0..9 {
        theta_opt[k] = opt_res.x[k] * scales[k];
    }
    let (diag_opt, vol_opt) = eval_diag(&theta_opt).expect("optimized diag");
    let red_vs_base_pct = (diag0[0] - diag_opt[0]) / diag0[0].abs().max(1.0e-12) * 100.0;
    let vol_drift_pct = (vol_opt - vol_init) / vol_init * 100.0;
    eprintln!(
        "  Gate 2: R_bare={r_bare:.4} N | R_base={:.4} N -> R_opt={:.4} N (-{red_vs_base_pct:.2}%) | dV={vol_drift_pct:+.3}%",
        diag0[0], diag_opt[0]
    );
    assert!(
        red_vs_base_pct >= 18.0,
        "Gate 2 expected >= 18% total drag reduction, got {red_vs_base_pct:.2}%"
    );
    assert!(
        vol_drift_pct.abs() < 0.50,
        "Gate 2 submerged displacement drift {vol_drift_pct:+.3}% >= 0.50%"
    );

    // -------------------------------------------------------------------------
    // GATE 3: 4-Solid ISO 10303-21 AP214 NURBS STEP & Watertight Binary STL Audit
    // -------------------------------------------------------------------------
    let base_tmp = std::env::var_os("TEST_TMPDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let tmp_dir = base_tmp.join(format!("cad_foiling_codesign_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let _tmp_guard = TempDirGuard(tmp_dir.clone());

    let (tgt_opt, _) = cad.eval_targets_and_jac([theta_opt[0], theta_opt[1], theta_opt[2]]);
    let (ctrl_opt_buf, ctrl_opt_vec) = cad.solve_controls_from_targets(&tgt_opt).expect("opt VBS solve");

    for (label, ctrl_buf, ctrl_vec, th) in [
        ("foiling_craft_vbs_baseline", &ctrl0_buf, &ctrl0_vec, theta0),
        ("foiling_craft_vbs_opt", &ctrl_opt_buf, &ctrl_opt_vec, theta_opt),
    ] {
        let (x_f, z_f, alpha_r, twist_t, chord_r, tc) = (th[3], th[4], th[5], th[6], th[7], th[8]);
        let (nu_f, nv_f) = (27usize, 21usize);
        let (nu_s, nv_s) = (23usize, 13usize);
        let (foil_suc, foil_prs) = build_stern_foil_grid_mm(
            x_f, z_f, alpha_r, twist_t, chord_r, tc, half_span, taper, camber, nu_f, nv_f,
        );
        let (stbd_suc, stbd_prs) = build_mounting_strut_grid_mm(
            x_f, z_f, 0.080, alpha_r, twist_t, chord_r, half_span, taper, camber, nu_s, nv_s,
        );
        let (port_suc, port_prs) = build_mounting_strut_grid_mm(
            x_f, z_f, -0.080, alpha_r, twist_t, chord_r, half_span, taper, camber, nu_s, nv_s,
        );

        audit_strut_connectivity(
            &cad,
            ctrl_buf,
            &[
                ("strut_starboard", &stbd_suc, &stbd_prs, nu_s, nv_s),
                ("strut_port", &port_suc, &port_prs, nu_s, nv_s),
            ],
            x_f, z_f, alpha_r, twist_t, chord_r, tc, half_span, taper, camber,
        )
        .expect("V-strut connectivity audit");

        // 1. 4-solid AP214 NURBS STEP write + strict topological audit + round-trip CadImporter check
        let mut w = StepAp214Writer::new(
            label,
            format!("Laminate @grad Co-Designed Variational B-Spline Hull + Stern Hydrofoil Craft ({label}, mm)"),
            "Laminate Differentiable CAD-to-CFD Foiling Marine Craft Assembly",
        );
        let (sid_hull, dev_hull) = w
            .add_exact_vbs_hull_solid(ctrl_vec, &cad.u_knots, &cad.v_knots, cad.nu, cad.nv, "hull_vbs")
            .expect("add_exact_vbs_hull_solid");
        let (sid_foil, dev_foil) = w.add_blade_solid(&foil_suc, &foil_prs, nu_f, nv_f, "stern_hydrofoil").expect("add foil");
        let (sid_st_s, dev_st_s) = w.add_blade_solid(&stbd_suc, &stbd_prs, nu_s, nv_s, "strut_starboard").expect("add stbd strut");
        let (sid_st_p, dev_st_p) = w.add_blade_solid(&port_suc, &port_prs, nu_s, nv_s, "strut_port").expect("add port strut");

        let max_seam_dev = dev_hull.max(dev_foil).max(dev_st_s).max(dev_st_p);
        assert!(max_seam_dev < 1.0e-10, "{label} STEP seam dev {max_seam_dev:e} mm >= 1e-10");

        let step_path = tmp_dir.join(format!("{label}.step"));
        w.finalize_and_write(&[sid_hull, sid_foil, sid_st_s, sid_st_p], &step_path)
            .expect("write STEP");
        let step_audit = audit_step_file(&step_path).expect("audit STEP");
        assert_eq!(step_audit.n_solids, 4, "{label}: expected 4 solids");
        assert!(step_audit.solids.iter().all(|s| s.chi == 2));

        // Round-trip verify with pure-Rust `lam_cad::CadImporter`
        let step_bytes = std::fs::read(&step_path).expect("read STEP");
        let model = CadImporter::read_bytes(&step_bytes, None, Some("craft.step")).expect("CadImporter STEP round-trip");
        assert_eq!(model.faces.len(), 3 + 5 + 5 + 5, "{label}: expected 18 faces across 4 solids");
        let tess = Tessellator::tessellate(&model, &TessellationOptions::default());
        assert!(tess.signed_volume > 0.0, "{label}: expected positive STEP volume");

        // 2. Watertight binary STL per-solid & combined audit
        let hull_tris_m = cad.build_watertight_tris(ctrl_buf, 81, 33).expect("hull STL tris");
        let hull_tris_mm: Vec<[f64; 9]> = hull_tris_m
            .into_iter()
            .map(|t| {
                [
                    t[0][0] * 1000.0, t[0][1] * 1000.0, t[0][2] * 1000.0,
                    t[1][0] * 1000.0, t[1][1] * 1000.0, t[1][2] * 1000.0,
                    t[2][0] * 1000.0, t[2][1] * 1000.0, t[2][2] * 1000.0,
                ]
            })
            .collect();
        let foil_tris_mm = blade_grids_to_watertight_tris_mm(&foil_suc, &foil_prs, nu_f, nv_f);
        let st_s_tris_mm = blade_grids_to_watertight_tris_mm(&stbd_suc, &stbd_prs, nu_s, nv_s);
        let st_p_tris_mm = blade_grids_to_watertight_tris_mm(&port_suc, &port_prs, nu_s, nv_s);

        for (sname, tris) in [
            ("hull_vbs", &hull_tris_mm),
            ("stern_hydrofoil", &foil_tris_mm),
            ("strut_starboard", &st_s_tris_mm),
            ("strut_port", &st_p_tris_mm),
        ] {
            let aud = MeshArtifact::audit_manifold_f64(tris, 0.0, 0.0, 1.0e-5)
                .unwrap_or_else(|e| panic!("{label}/{sname} manifold audit failed: {e}"));
            assert_eq!(aud.open_edges, 0, "{label}/{sname} has open edges");
            assert_eq!(aud.nonmanifold_edges, 0, "{label}/{sname} has non-manifold edges");
            assert_eq!(aud.inconsistent_winding_edges, 0, "{label}/{sname} has flipped edges");
            assert!(aud.signed_volume_m3 > 0.0, "{label}/{sname} non-positive volume {}", aud.signed_volume_m3);
            assert!(aud.is_watertight_manifold, "{label}/{sname} not watertight manifold");
        }

        let mut merged_mm = Vec::with_capacity(
            hull_tris_mm.len() + foil_tris_mm.len() + st_s_tris_mm.len() + st_p_tris_mm.len(),
        );
        merged_mm.extend_from_slice(&hull_tris_mm);
        merged_mm.extend_from_slice(&foil_tris_mm);
        merged_mm.extend_from_slice(&st_s_tris_mm);
        merged_mm.extend_from_slice(&st_p_tris_mm);

        let merged_aud = MeshArtifact::audit_manifold_f64(&merged_mm, 0.0, 0.0, 1.0e-5)
            .unwrap_or_else(|e| panic!("{label}/combined f64 manifold audit failed: {e}"));
        assert_eq!(merged_aud.open_edges, 0, "{label}/combined has open edges");
        assert_eq!(merged_aud.nonmanifold_edges, 0, "{label}/combined has non-manifold edges");
        assert_eq!(merged_aud.inconsistent_winding_edges, 0, "{label}/combined has flipped edges");
        assert!(merged_aud.signed_volume_m3 > 0.0);

        let merged_f32: Vec<[f32; 9]> = merged_mm
            .iter()
            .map(|t| [
                t[0] as f32, t[1] as f32, t[2] as f32,
                t[3] as f32, t[4] as f32, t[5] as f32,
                t[6] as f32, t[7] as f32, t[8] as f32,
            ])
            .collect();
        let mesh_art = MeshArtifact { name: label.to_string(), tris: merged_f32 };
        let stl_path = tmp_dir.join(format!("{label}.stl"));
        mesh_art.write_binary_stl(&stl_path).expect("write binary STL");
        let rt_stl = MeshArtifact::read_stl(&stl_path).expect("read back binary STL");
        assert_eq!(rt_stl.tris.len(), merged_mm.len());
        let rt_f64: Vec<[f64; 9]> = rt_stl
            .tris
            .iter()
            .map(|t| [
                t[0] as f64, t[1] as f64, t[2] as f64,
                t[3] as f64, t[4] as f64, t[5] as f64,
                t[6] as f64, t[7] as f64, t[8] as f64,
            ])
            .collect();
        let rt_aud = MeshArtifact::audit_manifold_f64(&rt_f64, 0.0, 0.0, 1.0e-4)
            .unwrap_or_else(|e| panic!("{label}/roundtrip STL manifold audit failed: {e}"));
        assert_eq!(rt_aud.open_edges, 0, "{label}/roundtrip STL has open edges");
        assert_eq!(rt_aud.nonmanifold_edges, 0, "{label}/roundtrip STL has non-manifold edges");
        assert_eq!(rt_aud.inconsistent_winding_edges, 0, "{label}/roundtrip STL has flipped edges");
        assert!(rt_aud.signed_volume_m3 > 0.0);
    }
}
