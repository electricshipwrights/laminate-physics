//! Native Rust validation suite for watertight 5-face propeller CAD (`lam_hullwave/prop_cad.lay`)
//! and GPU/CPU closed triangle-mesh to format-v2 SDFBrick baking (`lam_sdf_brick/sdf_mesh_bake.lay`,
//! `prop_cad` suite replacing `scripts/validate_prop_cad_and_sdf_bake.py`).

use std::time::Instant;

use lam_artifacts::MeshArtifact;
use lam_hullwave::{PropSpec, PropVlmSolver};
use lam_rt::{Backend, Runtime};
use lam_sdf::{MeshSdfBaker, SdfBakeConfig};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions};

fn box_mesh(lo: [f32; 3], hi: [f32; 3]) -> MeshArtifact {
    let [x0, y0, z0] = lo;
    let [x1, y1, z1] = hi;
    let v = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let idx = [
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (3, 7, 6),
        (3, 6, 2),
        (0, 4, 7),
        (0, 7, 3),
        (1, 2, 6),
        (1, 6, 5),
    ];
    MeshArtifact {
        name: "unit_box".to_string(),
        tris: idx
            .iter()
            .map(|&(a, b, c)| {
                [
                    v[a][0], v[a][1], v[a][2], v[b][0], v[b][1], v[b][2], v[c][0], v[c][1], v[c][2],
                ]
            })
            .collect(),
    }
}

fn exact_box_sdf(p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> f64 {
    let mut out2 = 0.0;
    let mut max_q = f64::NEG_INFINITY;
    for k in 0..3 {
        let c = 0.5 * (lo[k] + hi[k]);
        let b = 0.5 * (hi[k] - lo[k]);
        let q = (p[k] - c).abs() - b;
        max_q = max_q.max(q);
        let q_pos = q.max(0.0);
        out2 += q_pos * q_pos;
    }
    out2.sqrt() + max_q.min(0.0)
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let prop_solver = PropVlmSolver::new(&rt)?;
    let baker = MeshSdfBaker::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let mut checks = Vec::new();

    // 1. Exact analytical closed box SDF accuracy (`sdf_mesh_bake`)
    let lo = [-0.5_f32, -0.4, -0.3];
    let hi = [0.5_f32, 0.4, 0.3];
    let bm = box_mesh(lo, hi);
    let b_audit = bm.audit();
    let (b_brick, b_sum) = baker.bake_mesh(
        &bm,
        &SdfBakeConfig {
            resolution: 18,
            h_fine: None,
            sym_axis: -1,
            sym_value: 0.0,
            band_cells: 4.0,
            ..SdfBakeConfig::default()
        },
    )?;
    let probes = [
        [0.0, 0.0, 0.0],
        [0.2, 0.1, -0.1],
        [0.7, 0.0, 0.0],
        [0.0, 0.0, 0.5],
        [-0.5, 0.0, 0.0],
    ];
    let lo64 = [lo[0] as f64, lo[1] as f64, lo[2] as f64];
    let hi64 = [hi[0] as f64, hi[1] as f64, hi[2] as f64];
    let mut max_box_err = 0.0f64;
    for p in probes {
        let got = b_brick.sample_phi(p);
        let exp = exact_box_sdf(p, lo64, hi64);
        max_box_err = crate::max_or_nan(max_box_err, (got - exp).abs());
    }
    let box_ok = b_audit.is_watertight && max_box_err.is_finite() && max_box_err < 0.03;
    let box_msg = format!(
        "sdf_mesh_bake closed box SDF parity: fine={:?}, active={}/{}, max_probe_err={max_box_err:.4} m",
        b_sum.fine_dims, b_sum.active_blocks, b_sum.total_blocks
    );
    checks.push(if box_ok {
        CheckLine::pass(box_msg)
    } else {
        CheckLine::fail(box_msg)
    });

    // 2. Watertight 5-face propeller blade CAD (`prop_cad.lay`) on VP1304-like 5-blade rotor
    let vp_spec = PropSpec::vp1304_like(0.25);
    let vp_mesh = prop_solver.build_blade_mesh(&vp_spec, 16, 12, 0.5, true)?;
    let vp_audit = vp_mesh.audit();
    let vp_ok = vp_audit.is_watertight
        && vp_audit.open_edges == 0
        && vp_audit.non_manifold_edges == 0
        && vp_audit.enclosed_volume > 0.0;
    let vp_msg = format!(
        "prop_cad VP1304 5-blade watertight STL: tris={}, vol={:.3e} m^3, open={}, non_manifold={}",
        vp_audit.triangle_count, vp_audit.enclosed_volume, vp_audit.open_edges, vp_audit.non_manifold_edges
    );
    checks.push(if vp_ok {
        CheckLine::pass(vp_msg)
    } else {
        CheckLine::fail(vp_msg)
    });

    // 3. Single blade mesh -> asymmetric format-v2 SDFBrick bake
    let blade_mesh = prop_solver.build_blade_mesh(&vp_spec, 12, 10, 0.5, false)?;
    let blade_audit = blade_mesh.audit();
    let (blade_brick, blade_sum) = baker.bake_mesh(
        &blade_mesh,
        &SdfBakeConfig {
            resolution: 20,
            h_fine: None,
            sym_axis: -1,
            sym_value: 0.0,
            band_cells: 3.5,
            ..SdfBakeConfig::default()
        },
    )?;
    let blade_ok = blade_audit.is_watertight
        && blade_sum.min_phi < 0.0
        && blade_sum.max_phi > 0.0
        && blade_sum.active_blocks > 0;
    let blade_msg = format!(
        "prop_cad blade -> format-v2 SDFBrick bake: fine={:?}, active={}/{}, phi=[{:.4}, {:.4}]",
        blade_sum.fine_dims,
        blade_sum.active_blocks,
        blade_sum.total_blocks,
        blade_sum.min_phi,
        blade_sum.max_phi
    );
    checks.push(if blade_ok {
        CheckLine::pass(blade_msg)
    } else {
        CheckLine::fail(blade_msg)
    });

    // 4. Optional Apple Metal GPU vs C99 CPU parity & benchmark on mesh SDF bake
    let mut gpu_bench = Value::Null;
    if opts.bench_gpu {
        let rt_cpu = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
        let baker_cpu = MeshSdfBaker::new(&rt_cpu)?;
        let cfg = SdfBakeConfig {
            resolution: 20,
            h_fine: None,
            sym_axis: -1,
            sym_value: 0.0,
            band_cells: 3.5,
            ..SdfBakeConfig::default()
        };
        let t0 = Instant::now();
        let (c_brick, _) = baker_cpu.bake_mesh(&blade_mesh, &cfg)?;
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let rt_gpu = Runtime::new(Backend::Metal).map_err(|e| e.to_string())?;
        let baker_gpu = MeshSdfBaker::new(&rt_gpu)?;
        let tg = Instant::now();
        let (g_brick, _) = baker_gpu.bake_mesh(&blade_mesh, &cfg)?;
        let gpu_ms = tg.elapsed().as_secs_f64() * 1000.0;
        let (coarse_diff, pool_diff) = crate::sdf_brick_parity_diff(&c_brick, &g_brick)?;
        let max_diff = crate::max_or_nan(coarse_diff, pool_diff);
        let ok = max_diff.is_finite() && max_diff < 1.0e-4;
        let msg = format!(
            "sdf_mesh_bake Metal GPU vs C99 CPU parity: coarse={coarse_diff:.2e}, fine_pool={pool_diff:.2e}, cpu={cpu_ms:.1} ms, metal={gpu_ms:.1} ms"
        );
        checks.push(if ok {
            CheckLine::pass(msg)
        } else {
            CheckLine::fail(msg)
        });
        gpu_bench = json!({
            "device": rt_gpu.device_name(),
            "cpu_ms": cpu_ms,
            "metal_ms": gpu_ms,
            "coarse_max_abs_diff": coarse_diff,
            "pool_max_abs_diff": pool_diff,
            "max_abs_diff": max_diff,
        });
    }

    let result = json!({
        "suite": "prop_cad",
        "backend": backend_name,
        "box_max_err_m": max_box_err,
        "vp1304_5blade": {
            "triangles": vp_audit.triangle_count,
            "volume_m3": vp_audit.enclosed_volume,
            "is_watertight": vp_audit.is_watertight,
        },
        "blade_sdf": {
            "fine_dims": blade_brick.meta.dims,
            "active_blocks": blade_sum.active_blocks,
            "min_phi": blade_sum.min_phi,
            "max_phi": blade_sum.max_phi,
        },
        "gpu_bench": gpu_bench,
    });
    Ok((backend_name, checks, result))
}
