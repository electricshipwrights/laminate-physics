//! Native Rust validation suite for variational bicubic B-spline hull CAD (`lam_hydro/hull_cad.lay`)
//! and direct Newton SDF brick baking (`hull_cad` suite, replacing `scripts/validate_hull_cad.py`).

use std::time::Instant;

use lam_artifacts::VbsHullSpec;
use lam_hydro::VbsHullSolver;
use lam_rt::{Backend, Runtime};
use serde_json::{Value, json};

use crate::{CheckLine, ValidateOptions};

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let solver = VbsHullSolver::new(&rt)?;
    let backend_name = rt.backend().to_string();

    let mut checks = Vec::new();
    let mut hull_records = Vec::new();

    let presets = [
        ("wedge", VbsHullSpec::wedge(2.0, 0.30, 0.25)),
        ("wigley", VbsHullSpec::wigley(4.0, 0.80, 0.25, 0.20)),
        (
            "warped-planing",
            VbsHullSpec::warped_planing(4.0, 1.10, 0.22, 0.28, 18.0),
        ),
    ];

    for (label, spec) in &presets {
        let solved = solver.solve(spec)?;
        let mesh = solver.tessellate(&solved, 24, 16)?;
        let audit = mesh.audit();
        let st = solver.extract_stations(&solved, 17)?;
        let mesh_ok = audit.is_watertight
            && audit.open_edges == 0
            && audit.non_manifold_edges == 0
            && audit.enclosed_volume > 0.0
            && st.stations.len() == 17;
        let msg = format!(
            "VBS `{label}` solve + watertight STL + 17 stations: tris={}, vol={:.4} m^3, open={}, non_manifold={}",
            audit.triangle_count, audit.enclosed_volume, audit.open_edges, audit.non_manifold_edges
        );
        checks.push(if mesh_ok {
            CheckLine::pass(msg)
        } else {
            CheckLine::fail(msg)
        });

        let brick = solver.bake_direct_sdf(&solved, 0.10, 0.15)?;
        let x_mid = brick.meta.origin[0]
            + 0.5 * ((brick.meta.dims[0].saturating_sub(1)) as f64) * brick.meta.spacing[0];
        let phi_inside = brick.sample_phi([x_mid, 0.0, -0.05]);
        let phi_outside = brick.sample_phi([x_mid, 2.0, 0.5]);
        let sdf_ok = phi_inside < 0.0
            && phi_outside > 0.5
            && brick.meta.format_version == 2
            && brick.meta.active_blocks > 0;
        let smsg = format!(
            "VBS `{label}` direct Newton SDFBrick v2: fine={:?}, active_blocks={}, phi_in={:.4}, phi_out={:.4}",
            brick.meta.dims, brick.meta.active_blocks, phi_inside, phi_outside
        );
        checks.push(if sdf_ok {
            CheckLine::pass(smsg)
        } else {
            CheckLine::fail(smsg)
        });

        hull_records.push(json!({
            "preset": label,
            "triangle_count": audit.triangle_count,
            "enclosed_volume_m3": audit.enclosed_volume,
            "is_watertight": audit.is_watertight,
            "sdf_dims": brick.meta.dims,
            "active_blocks": brick.meta.active_blocks,
            "phi_inside": phi_inside,
            "phi_outside": phi_outside,
        }));
    }

    // Optional Apple Metal GPU parity & timing check on direct Newton SDF bake
    let mut gpu_bench = Value::Null;
    if opts.bench_gpu {
        let wigley = VbsHullSpec::wigley(4.0, 0.80, 0.25, 0.20);
        let rt_cpu = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
        let s_cpu = VbsHullSolver::new(&rt_cpu)?;
        let sol_cpu = s_cpu.solve(&wigley)?;
        let t0 = Instant::now();
        let b_cpu = s_cpu.bake_direct_sdf(&sol_cpu, 0.10, 0.15)?;
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let rt_gpu = Runtime::new(Backend::Metal).map_err(|e| e.to_string())?;
        let s_gpu = VbsHullSolver::new(&rt_gpu)?;
        let sol_gpu = s_gpu.solve(&wigley)?;
        let tg = Instant::now();
        let b_gpu = s_gpu.bake_direct_sdf(&sol_gpu, 0.10, 0.15)?;
        let gpu_ms = tg.elapsed().as_secs_f64() * 1000.0;
        let (coarse_diff, pool_diff) = crate::sdf_brick_parity_diff(&b_cpu, &b_gpu)?;
        let max_diff = crate::max_or_nan(coarse_diff, pool_diff);
        let ok = max_diff.is_finite() && max_diff < 1.0e-4;
        let msg = format!(
            "VBS direct SDF Metal GPU vs C99 CPU parity: coarse={coarse_diff:.2e}, fine_pool={pool_diff:.2e}, cpu={cpu_ms:.1} ms, metal={gpu_ms:.1} ms"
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
        "suite": "hull_cad",
        "backend": backend_name,
        "hulls": hull_records,
        "gpu_bench": gpu_bench,
    });
    Ok((backend_name, checks, result))
}
