//! End-to-end verification of the Rust vertical slice across `Backend::Cpu` and `Backend::Metal`:
//!   1. Analytic box-barge hydrostatics, 2-DOF equilibrium, GZ curve, and `@grad` waterplane area
//!      matching `lam_hydro/hydrostatics.guide.md` on both CPU and Metal (`df64`), plus clockwise
//!      station healing and unreachable-displacement safety.
//!   2. Analytic 4x4 flat-sided wedge variational B-spline solve, surface eval, watertight STL audit,
//!      direct Newton SDF, and full Envelope-Theorem + `@grad` `hull_vbs_solve_f64_bwd` target pullback
//!      matching `lam_cad/hull_cad.guide.md` and central finite differences.
//!   3. Closed-mesh -> format-v2 two-level `SDFBrick` baking (`lam-sdf`) on CPU vs Metal, plus disk
//!      round-trip and quadratic B-spline probe accuracy.
//!   4. `@grad` L-BFGS-B station-beam optimization (`lam-hydro` + `lam-opt`) conserving displacement
//!      to `< 1e-12` while increasing `BM_L`, verified against central finite differences.
//!   5. Full `lamx` CLI pipeline invocation (`list`, `schema`, `hull solve`, `sdf bake`, `hydro eq/gz/opt`,
//!      `artifact inspect`, `view status`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use lam_artifacts::{HullStation, MeshArtifact, SdfBrickArtifact, VbsHullSpec};
use lam_hydro::{
    EquilibriumConfig, GzSweepConfig, HydroOptConfig, HydrostaticsSolver, RigidPose, VbsHullSolver,
};
use lam_opt::{LbfgsConfig, verify_central_fd};
use lam_rt::{Backend, Runtime};
use lam_sdf::{MeshSdfBaker, SdfBakeConfig};

fn available_backends() -> Vec<Backend> {
    let mut out = vec![Backend::Cpu];
    match Runtime::new(Backend::Metal) {
        Ok(rt) => {
            println!("Metal backend active on GPU: {}", rt.device_name());
            out.push(Backend::Metal);
        }
        Err(e) => {
            if std::env::var("LAMX_REQUIRE_METAL").as_deref() == Ok("1") {
                panic!("LAMX_REQUIRE_METAL=1 but Backend::Metal failed to initialize: {e}");
            }
        }
    }
    out
}

#[test]
fn hydrostatics_analytic_cpu_metal_parity_and_safeguards() {
    let backends = available_backends();
    let barge = MeshArtifact::box_barge(4.0, 1.0, 1.0);

    let mut cpu_gz_rows = Vec::new();
    for &be in &backends {
        let rt = Runtime::new(be).expect("init runtime");
        let solver = HydrostaticsSolver::new(&rt).expect("init hydro solver");

        // 1. At identity pose, draft = 0.5 -> Volume = 4 * 1 * 0.5 = 2.0, CB = (2.0, 0.0, -0.25),
        //    S_wet = 4*1 + 2*(4*0.5 + 1*0.5) = 9.0, A_wp = 4.0,
        //    BM_T = (4 * 1^3 / 12) / 2 = 1/6, BM_L = (1 * 4^3 / 12) / 2 = 8/3,
        //    @grad -dVol/d(cg.z) = A_wp = 4.0!
        let eval = solver
            .eval(&barge, &RigidPose::identity(), true)
            .expect("eval");
        assert!((eval.volume - 2.0).abs() < 1e-6, "{be:?}: vol={}", eval.volume);
        assert!((eval.cb[0] - 2.0).abs() < 1e-6, "{be:?}: cb_x={}", eval.cb[0]);
        assert!(eval.cb[1].abs() < 1e-6, "{be:?}: cb_y={}", eval.cb[1]);
        assert!((eval.cb[2] + 0.25).abs() < 1e-6, "{be:?}: cb_z={}", eval.cb[2]);
        assert!((eval.wetted_area - 9.0).abs() < 1e-5, "{be:?}: swet={}", eval.wetted_area);
        assert!((eval.waterplane_area - 4.0).abs() < 1e-5, "{be:?}: awp={}", eval.waterplane_area);
        assert!((eval.bm_t - 1.0 / 6.0).abs() < 1e-5, "{be:?}: bm_t={}", eval.bm_t);
        assert!((eval.bm_l - 8.0 / 3.0).abs() < 1e-5, "{be:?}: bm_l={}", eval.bm_l);
        let awp = eval.waterplane_area_grad_z.unwrap();
        assert!((awp - 4.0).abs() < 1e-6, "{be:?}: grad -dVol/d(cg.z)={awp}");

        // 2. Float at half displacement (target_vol = 1.0 -> T = 0.25 -> hull rises by +0.25 m)
        let eq = solver
            .solve_equilibrium_2dof(
                &barge,
                &EquilibriumConfig {
                    heel_deg: 0.0,
                    lcg: 2.0,
                    tcg: 0.0,
                    kg: -0.2,
                    target_vol: 1.0,
                    ext_pitch_moment_vol: 0.0,
                    cg_z0: None,
                    pitch_deg0: 0.0,
                },
            )
            .expect("equilibrium");
        assert!((eq.dz - 0.25).abs() < 1e-6, "{be:?}: dz={}", eq.dz);
        assert!(eq.trim_rad.abs() < 1e-7);
        assert!(eq.gz.abs() < 1e-7);

        // 3. Unreachable displacement (> enclosed volume 4.0) is cleanly rejected
        let bad = solver.solve_equilibrium_2dof(
            &barge,
            &EquilibriumConfig {
                heel_deg: 0.0,
                lcg: 2.0,
                tcg: 0.0,
                kg: -0.2,
                target_vol: 10.0,
                ext_pitch_moment_vol: 0.0,
                cg_z0: None,
                pitch_deg0: 0.0,
            },
        );
        assert!(bad.is_err(), "{be:?}: expected unreachable displacement error");

        // 4. Inverted-winding mesh (negative enclosed volume) is cleanly rejected
        let mut inverted = barge.clone();
        for t in &mut inverted.tris {
            // swap vertex b (3..6) and c (6..9)
            let b = [t[3], t[4], t[5]];
            t[3] = t[6];
            t[4] = t[7];
            t[5] = t[8];
            t[6] = b[0];
            t[7] = b[1];
            t[8] = b[2];
        }
        assert!(
            solver.solve_equilibrium_2dof(
                &inverted,
                &EquilibriumConfig {
                    heel_deg: 0.0,
                    lcg: 2.0,
                    tcg: 0.0,
                    kg: -0.2,
                    target_vol: 1.0,
                    ext_pitch_moment_vol: 0.0,
                    cg_z0: None,
                    pitch_deg0: 0.0,
                },
            ).is_err(),
            "{be:?}: expected inverted mesh error"
        );

        // 5. GZ sweep parity between CPU and Metal (exact Scribanti: z_CB = -0.375, KG = -0.2, BM_T = 1/3
        //    -> GM_T0 = 0.158333, GZ(20 deg) = sin(20)*(0.158333 + 0.5*(1/3)*tan^2(20)) = 0.06170467)
        let (summary, table) = solver
            .sweep_gz_curve(
                &barge,
                &GzSweepConfig {
                    lcg: 2.0,
                    tcg: 0.0,
                    kg: -0.2,
                    target_vol: 1.0,
                    heel_min_deg: 0.0,
                    heel_max_deg: 20.0,
                    n_heels: 5,
                },
            )
            .expect("gz sweep");
        assert!(
            (summary.max_gz_m - 0.06170467).abs() < 1e-5,
            "{be:?}: max_gz={}",
            summary.max_gz_m
        );
        if be == Backend::Cpu {
            cpu_gz_rows = table.rows;
        } else {
            for (r_cpu, r_mtl) in cpu_gz_rows.iter().zip(table.rows.iter()) {
                for (a, b) in r_cpu.iter().zip(r_mtl.iter()) {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "CPU vs Metal GZ mismatch: {a} vs {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn vbs_hull_cad_analytic_wedge_watertight_and_grad_pullback() {
    for be in available_backends() {
        let rt = Runtime::new(be).expect("runtime");
        let solver = VbsHullSolver::new(&rt).expect("vbs solver");

        // 1. Analytic 4x4 flat-sided wedge from `hull_cad.guide.md`: length=4, half_beam=0.6, draft=0.4
        let wedge = VbsHullSpec::wedge(4.0, 0.6, 0.4);
        let solved = solver.solve(&wedge).expect("solve wedge");
        // l_ref = sqrt(4 * sqrt(0.6^2 + 0.4^2)) = 1.6983643
        assert!(
            (solved.l_ref - 1.6983643).abs() < 1e-5,
            "{be:?}: l_ref={}",
            solved.l_ref
        );
        // Control point (m=1, j=1) = index 5 -> (4/3, 0.2, -0.2666667)
        let c5 = solved.controls[5];
        assert!((c5[0] - 4.0 / 3.0).abs() < 1e-4);
        assert!((c5[1] - 0.2).abs() < 1e-4);
        assert!((c5[2] + 0.4 * 2.0 / 3.0).abs() < 1e-4);

        // Watertight STL audit on both wedge and 9x6 round-bilge Wigley + 8x7 hard-chine planing hull
        for spec in [
            wedge.clone(),
            VbsHullSpec::wigley(4.0, 0.8, 0.25, 0.20),
            VbsHullSpec::warped_planing(4.0, 1.0, 0.22, 0.25, 18.0),
        ] {
            let sh = solver.solve(&spec).expect("solve hull");
            let mesh = solver.tessellate(&sh, 21, 15).expect("tessellate");
            let audit = mesh.audit();
            assert!(
                audit.is_watertight,
                "{be:?} {}: open_edges={}, non_manifold={}",
                spec.id, audit.open_edges, audit.non_manifold_edges
            );
            assert!(audit.enclosed_volume > 0.05);
        }

        // 2. End-to-end Envelope-Theorem + `@grad hull_vbs_solve_f64_bwd` VJP check vs central FD!
        let probe_pts = vec![[2.0, 0.0, -0.1], [2.0, 0.5, -0.5]];
        let grad_phi = vec![0.0, 1.0]; // Objective L = phi at second point (2, 0.5, -0.5)
        let (phis, d_targets) = solver
            .eval_sdf_target_pullback(&wedge, &probe_pts, &grad_phi)
            .expect("pullback");
        // Analytic distances from `hull_cad.guide.md`: phi[0] = -0.1, phi[1] = 0.26 / sqrt(0.52) = 0.360555
        assert!((phis[0] + 0.1).abs() < 1e-4, "{be:?}: phi[0]={}", phis[0]);
        assert!(
            (phis[1] - 0.3605551).abs() < 1e-4,
            "{be:?}: phi[1]={}",
            phis[1]
        );
        // Target (m=1, j=1) = constraint 5: analytic gradient from guide is (0, -0.1755, +0.2633)
        let g5 = d_targets[5];
        assert!(g5[0].abs() < 1e-3);
        assert!((g5[1] + 0.1755).abs() < 2e-3, "{be:?}: g5.y={}", g5[1]);
        assert!((g5[2] - 0.2633).abs() < 2e-3, "{be:?}: g5.z={}", g5[2]);

        // Also verify against central finite differences perturbing target 5's (y, z) coordinates
        let ana = vec![g5[1], g5[2]];
        let fd = verify_central_fd(&[0.0, 0.0], &ana, 1.0e-5, |delta| -> Result<f64, String> {
            let mut sp = wedge.clone();
            sp.constraints[5].target[1] += delta[0];
            sp.constraints[5].target[2] += delta[1];
            let (p, _) = solver.eval_sdf_target_pullback(&sp, &probe_pts, &grad_phi)?;
            Ok(p[1])
        })
        .expect("fd check");
        assert!(
            fd.max_rel_err < 1.0e-4,
            "{be:?}: VBS->SDF @grad FD max_rel_err={}",
            fd.max_rel_err
        );
    }
}

#[test]
fn sdf_mesh_bake_cpu_metal_and_disk_roundtrip() {
    let box_mesh = MeshArtifact::unit_box(1.0, 0.5, 0.5);
    let cfg = SdfBakeConfig {
        resolution: 24,
        sym_axis: -1,
        ..SdfBakeConfig::default()
    };

    let tmp = std::env::temp_dir().join(format!("lamx_sdf_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let mut ref_sample: Option<f64> = None;
    for be in available_backends() {
        let rt = Runtime::new(be).unwrap();
        let baker = MeshSdfBaker::new(&rt).unwrap();
        let (brick, summary) = baker.bake_mesh(&box_mesh, &cfg).unwrap();
        assert!(summary.active_blocks > 0);
        assert!(summary.min_phi < -0.15);

        let base = tmp.join("box.sdf");
        brick.write_laminate(&base).unwrap();
        let loaded = SdfBrickArtifact::read_laminate(&base).unwrap();

        // Point (0.75, 0.0, 0.0) is 0.25 outside the +x face (x = 0.5)
        let phi_out = loaded.sample_phi([0.75, 0.0, 0.0]);
        assert!(
            (phi_out - 0.25).abs() < 1.5e-2,
            "{be:?}: phi_out={phi_out}"
        );
        // Origin (0, 0, 0) is strictly inside
        let phi_in = loaded.sample_phi([0.0, 0.0, 0.0]);
        assert!(phi_in < -0.15, "{be:?}: phi_in={phi_in}");

        if let Some(prev) = ref_sample {
            assert!((phi_out - prev).abs() < 1e-5);
        } else {
            ref_sample = Some(phi_out);
        }
    }
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn hydro_grad_lbfgs_optimization_conserves_volume() {
    let wigley = MeshArtifact::wigley(4.0, 0.8, 0.25, 0.20, 20, 10);
    for be in available_backends() {
        let rt = Runtime::new(be).unwrap();
        let solver = HydrostaticsSolver::new(&rt).unwrap();
        let (_opt_mesh, report) = solver
            .optimize_mesh_beam_bml(
                &wigley,
                &HydroOptConfig {
                    cg_z: 0.0,
                    n_bands: 9,
                    min_beam_scale: 0.75,
                    max_beam_scale: 1.25,
                    smoothness_weight: 0.05,
                    check_fd: true,
                    lbfgs: LbfgsConfig {
                        max_iters: 15,
                        ..LbfgsConfig::default()
                    },
                },
            )
            .expect("optimize_mesh_beam_bml");

        let fd = report.fd_check.expect("fd_check");
        assert!(
            fd.max_rel_err < 1.0e-5,
            "{be:?}: @grad VJP vs FD max_rel_err={}",
            fd.max_rel_err
        );
        assert!(
            (report.final_volume - report.conserved_volume).abs() < 1.0e-10,
            "{be:?}: volume drifted {} -> {}",
            report.conserved_volume,
            report.final_volume
        );
        assert!(
            report.optimized_bm_l > report.initial_bm_l * 1.08,
            "{be:?}: expected >= 8% BM_L improvement, got {} -> {}",
            report.initial_bm_l,
            report.optimized_bm_l
        );
    }
}

#[test]
fn lamx_cli_end_to_end_pipeline() {
    let bin = PathBuf::from(
        std::env::var("LAMX_BIN")
            .or_else(|_| std::env::var("CARGO_BIN_EXE_lamx"))
            .expect("LAMX_BIN must point to compiled lamx binary"),
    );
    let tmp = std::env::temp_dir().join(format!("lamx_cli_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let stl = tmp.join("wigley.stl");
    let stations = tmp.join("wigley.stations.json");
    let sdf = tmp.join("wigley_mesh.sdf");
    let gz_table = tmp.join("wigley_gz.table.json");
    let opt_stl = tmp.join("wigley_opt.stl");

    // 1. `lamx --json list`
    let out = Command::new(&bin).args(["--json", "list"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(v["domains"].as_array().unwrap().len() >= 5);

    // 2. `lamx --json hull solve --preset wigley --stl ... --stations ...`
    let out = Command::new(&bin)
        .args([
            "--json",
            "hull",
            "solve",
            "--preset",
            "wigley",
            "--stl",
            stl.to_str().unwrap(),
            "--stations",
            stations.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let solve_json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(solve_json["mesh_audit"]["is_watertight"], true);

    // 3. `lamx --json sdf bake`
    let out = Command::new(&bin)
        .args([
            "--json",
            "sdf",
            "bake",
            stl.to_str().unwrap(),
            "-o",
            sdf.to_str().unwrap(),
            "--resolution",
            "32",
            "--sym-y",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    // 4. `lamx --json hydro gz`
    let out = Command::new(&bin)
        .args([
            "--json",
            "hydro",
            "gz",
            stl.to_str().unwrap(),
            "--disp",
            "0.22",
            "--lcg",
            "0.0",
            "--kg",
            "-0.05",
            "-o",
            gz_table.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let gz_json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(gz_json["summary"]["max_gz_m"].as_f64().unwrap() > 0.05);

    // 5. `lamx --json hydro opt --check-fd`
    let out = Command::new(&bin)
        .args([
            "--json",
            "hydro",
            "opt",
            stl.to_str().unwrap(),
            "--cg-z",
            "0.0",
            "--check-fd",
            "-o",
            opt_stl.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let opt_json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(opt_json["report"]["bm_l_gain_pct"].as_f64().unwrap() > 5.0);

    // 6. `lamx --json artifact inspect` + `lamx --json view status`
    for target in [&stl, &sdf, &gz_table] {
        let out = Command::new(&bin)
            .args(["--json", "artifact", "inspect", target.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }
    let out = Command::new(&bin)
        .args(["--json", "view", "status"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    // 7. Single-process `lamx --json run workflow.toml` chaining `$hull -> $sdf + $opt -> $gz_opt` in memory!
    let wf_toml = tmp.join("study.workflow.toml");
    let wf_out = tmp.join("wf_outputs");
    fs::write(
        &wf_toml,
        r#"
name = "e2e_in_memory_study"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
length = 4.0
beam = 0.8
draft = 0.25
freeboard = 0.20

[[step]]
op = "sdf.bake"
id = "brick"
mesh = "$hull"
resolution = 32
sym_y = true

[[step]]
op = "sdf.inspect"
id = "probe_check"
brick = "$brick"
probes = [[0.0, 0.0, -0.05], [0.0, 0.8, 0.0]]

[[step]]
op = "hydro.opt"
id = "opt"
mesh = "$hull"
cg_z = 0.0
check_fd = true

[[step]]
op = "hydro.gz"
id = "gz_opt"
mesh = "$opt"
disp = 0.22
lcg = 0.0
kg = -0.05
n_heels = 13
out = "gz_opt.table.json"

[[step]]
op = "view.plot"
table = "$gz_opt"
x = "heel_deg"
y = "gz_m"
if_connected = true
"#,
    )
    .unwrap();

    // Validate `--dry-run` first, plus `lamx schema workflow` (full, `--list-ops`, and `--op`)
    let schema_out = Command::new(&bin)
        .args(["schema", "workflow"])
        .output()
        .unwrap();
    assert!(schema_out.status.success());

    let list_ops_out = Command::new(&bin)
        .args(["--json", "schema", "workflow", "--list-ops"])
        .output()
        .unwrap();
    assert!(
        list_ops_out.status.success(),
        "{}",
        String::from_utf8_lossy(&list_ops_out.stderr)
    );
    let list_ops_json: serde_json::Value = serde_json::from_slice(&list_ops_out.stdout).unwrap();
    let ops_arr = list_ops_json["ops"].as_array().unwrap();
    assert!(ops_arr.len() >= 35, "expected >= 35 workflow ops, got {}", ops_arr.len());
    assert!(ops_arr.iter().any(|o| o["op"] == "hullwave.steady"));

    let op_schema_out = Command::new(&bin)
        .args(["schema", "workflow", "--op", "hullwave.steady"])
        .output()
        .unwrap();
    assert!(
        op_schema_out.status.success(),
        "{}",
        String::from_utf8_lossy(&op_schema_out.stderr)
    );
    assert!(
        op_schema_out.stdout.len() < schema_out.stdout.len() / 10,
        "single-op schema should be compact (got {} vs full {})",
        op_schema_out.stdout.len(),
        schema_out.stdout.len()
    );
    let op_schema_json: serde_json::Value = serde_json::from_slice(&op_schema_out.stdout).unwrap();
    assert_eq!(op_schema_json["op"], "hullwave.steady");
    assert!(op_schema_json["schema"]["properties"]["speed"].is_object());
    assert!(op_schema_json["definitions"]["TransomMode"].is_object());

    let bad_op_out = Command::new(&bin)
        .args(["schema", "workflow", "--op", "HULLWAVE.NOPE"])
        .output()
        .unwrap();
    assert!(!bad_op_out.status.success());
    let bad_op_err = String::from_utf8_lossy(&bad_op_out.stderr);
    assert!(
        bad_op_err.contains("hullwave.steady"),
        "expected case-insensitive close match suggestion, got: {bad_op_err}"
    );

    let empty_op_out = Command::new(&bin)
        .args(["schema", "workflow", "--op", ""])
        .output()
        .unwrap();
    assert!(!empty_op_out.status.success());
    let empty_op_err = String::from_utf8_lossy(&empty_op_out.stderr);
    assert!(
        empty_op_err.contains("available:") && !empty_op_err.contains("closest matches:"),
        "expected available list (not closest matches) for empty op, got: {empty_op_err}"
    );

    let plain_list_out = Command::new(&bin)
        .args(["schema", "workflow", "--list-ops"])
        .output()
        .unwrap();
    assert!(plain_list_out.status.success());
    let plain_list_str = String::from_utf8_lossy(&plain_list_out.stdout);
    assert!(plain_list_str.contains("hullwave.steady"));

    let missing_target_out = Command::new(&bin)
        .args(["schema", "--list-ops"])
        .output()
        .unwrap();
    assert!(!missing_target_out.status.success());

    let wrong_target_out = Command::new(&bin)
        .args(["schema", "table", "--op", "hullwave.steady"])
        .output()
        .unwrap();
    assert!(!wrong_target_out.status.success());

    let dry_out = Command::new(&bin)
        .args(["--json", "run", wf_toml.to_str().unwrap(), "--dry-run"])
        .output()
        .unwrap();
    assert!(dry_out.status.success(), "{}", String::from_utf8_lossy(&dry_out.stderr));

    let run_out = Command::new(&bin)
        .args([
            "--json",
            "run",
            wf_toml.to_str().unwrap(),
            "--out-dir",
            wf_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run_out.status.success(),
        "{}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let wf_json: serde_json::Value = serde_json::from_slice(&run_out.stdout).unwrap();
    let steps = wf_json["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 6);
    // Inside hull (0, 0, -0.05) -> phi < 0; outside hull (0, 0.8, 0) -> phi > 0
    assert!(steps[2]["result"]["probes"][0]["phi"].as_f64().unwrap() < 0.0);
    assert!(steps[2]["result"]["probes"][1]["phi"].as_f64().unwrap() > 0.2);
    assert!(steps[3]["result"]["report"]["bm_l_gain_pct"].as_f64().unwrap() > 5.0);
    assert!(steps[4]["result"]["summary"]["max_gz_m"].as_f64().unwrap() > 0.05);
    assert!(wf_out.join("gz_opt.table.json").is_file());

    // 8. Pure-Rust CAD import (`cad.import` -> `sdf.bake` -> `sdf.inspect`) on STEP + Rhino 3DM fixtures!
    let step_fixture = PathBuf::from("lam_cad/fixtures/nsph.step");
    let rhino_fixture = PathBuf::from("lam_cad/fixtures/cylinder.3dm");
    assert!(
        step_fixture.is_file(),
        "missing STEP fixture {}",
        step_fixture.display()
    );
    assert!(
        rhino_fixture.is_file(),
        "missing 3DM fixture {}",
        rhino_fixture.display()
    );
    {
        let cad_stl = tmp.join("cylinder.stl");
        let cad_out = Command::new(&bin)
            .args([
                "--json",
                "cad",
                "import",
                rhino_fixture.to_str().unwrap(),
                "-o",
                cad_stl.to_str().unwrap(),
                "--rel-tol",
                "1e-3",
            ])
            .output()
            .unwrap();
        assert!(
            cad_out.status.success(),
            "{}",
            String::from_utf8_lossy(&cad_out.stderr)
        );
        let cad_json: serde_json::Value = serde_json::from_slice(&cad_out.stdout).unwrap();
        let cyl_vol = std::f64::consts::PI * 2.25 * 4.0;
        let got_vol = cad_json["summary"]["signed_volume"].as_f64().unwrap();
        assert!(
            (got_vol / cyl_vol - 1.0).abs() < 5e-3,
            "cylinder.3dm vol={got_vol} expected {cyl_vol}"
        );
        assert_eq!(cad_json["mesh_audit"]["is_watertight"], true);

        let cad_wf = tmp.join("cad_to_sdf.workflow.toml");
        let abs_step = fs::canonicalize(&step_fixture).unwrap();
        fs::write(
            &cad_wf,
            format!(
                r#"
name = "cad_step_to_sdf"

[[step]]
op = "cad.import"
id = "cad_sphere"
path = {:?}
rel_tol = 1e-3

[[step]]
op = "sdf.bake"
id = "sphere_sdf"
mesh = "$cad_sphere"
resolution = 32

[[step]]
op = "sdf.inspect"
id = "sphere_probes"
brick = "$sphere_sdf"
probes = [[0.0, 0.0, 0.0], [7.0, 0.0, 0.0]]
"#,
                abs_step.to_string_lossy()
            ),
        )
        .unwrap();
        let cad_wf_out = Command::new(&bin)
            .args(["--json", "run", cad_wf.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            cad_wf_out.status.success(),
            "{}",
            String::from_utf8_lossy(&cad_wf_out.stderr)
        );
        let cad_wf_json: serde_json::Value = serde_json::from_slice(&cad_wf_out.stdout).unwrap();
        let csteps = cad_wf_json["steps"].as_array().unwrap();
        // nsph.step is a rational NURBS sphere of radius 5 centered at origin:
        // phi(0,0,0) < -1.0 (inside), phi(7,0,0) ~ +2.0 (outside)
        let phi_center = csteps[2]["result"]["probes"][0]["phi"].as_f64().unwrap();
        let phi_outside = csteps[2]["result"]["probes"][1]["phi"].as_f64().unwrap();
        assert!(phi_center < -1.0, "expected inside sphere, got {phi_center}");
        assert!(
            (phi_outside - 2.0).abs() < 0.2,
            "expected ~2.0 outside r=5 sphere, got {phi_outside}"
        );
    }

    // 9. Multi-physics co-design `workflow.toml` (`hull.solve` -> `sweep(hullwave.steady)`
    //    -> `foil.opt` -> `prop.opt` -> `sweep(prop.eval)` -> `self_prop.solve` -> `prop.mesh` -> `sdf.bake`)!
    let codesign_wf = tmp.join("codesign.workflow.toml");
    let codesign_out = tmp.join("codesign_outputs");
    fs::write(
        &codesign_wf,
        r#"
name = "e2e_hullwave_propulsion_codesign"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
length = 3.2
beam = 0.64
draft = 0.22
freeboard = 0.18
bake_direct_sdf = true
h_fine = 0.12

[[step]]
op = "sweep"
id = "drag"
out = "drag_polar.table.json"
[step.over]
speed = [1.2, 1.6]
[step.run]
op = "hullwave.steady"
brick = "$hull"
mesh = "$hull"
free_2dof = true
cells_per_len = 8
nz = 5
wetted_area_m2 = 2.1
waterline_length_m = 3.2

[[step]]
op = "foil.opt"
id = "opt_foil"
span = 1.4
chord = 0.18
u_inf = 3.0
target_lift_n = 280.0
ns = 8
nc = 2
max_iters = 15
check_fd = true
out = "opt_wing.foil.json"

[[step]]
op = "prop.opt"
id = "opt_prop"
preset = "guide-3b"
n_rps = 15.0
j_adv = 1.0
kt_target = 0.295
max_iters = 12
check_fd = true
out = "opt.prop.json"

[[step]]
op = "sweep"
id = "prop_ow"
out = "prop_ow.table.json"
[step.over]
j_adv = { start = 0.5, stop = 1.2, n = 5 }
[step.run]
op = "prop.eval"
prop = "$opt_prop"
n_rps = 15.0

[[step]]
op = "self_prop.solve"
id = "sp"
polar = "$drag"
prop_curve = "$prop_ow"
wake_frac = 0.12
thrust_ded = 0.08
out = "self_prop.table.json"

[[step]]
op = "prop.mesh"
id = "prop_stl"
prop = "$opt_prop"
nu = 13
nv = 9
out = "prop_blades.stl"

[[step]]
op = "sdf.bake"
id = "prop_sdf"
mesh = "$prop_stl"
resolution = 24
"#,
    )
    .unwrap();

    let cs_run = Command::new(&bin)
        .args([
            "--json",
            "run",
            codesign_wf.to_str().unwrap(),
            "--out-dir",
            codesign_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cs_run.status.success(),
        "{}",
        String::from_utf8_lossy(&cs_run.stderr)
    );
    let cs_json: serde_json::Value = serde_json::from_slice(&cs_run.stdout).unwrap();
    let cs_steps = cs_json["steps"].as_array().unwrap();
    assert_eq!(cs_steps.len(), 8);
    let drag_pts = cs_steps[1]["result"]["points"].as_array().unwrap();
    assert_eq!(drag_pts.len(), 2);
    let max_rt = drag_pts
        .iter()
        .filter_map(|p| p["result"]["total_drag_n"].as_f64())
        .fold(0.0_f64, f64::max);
    assert!(max_rt > 5.0, "expected max total_drag_n > 5 N, got {max_rt}");
    assert!(
        cs_steps[2]["result"]["report"]["fd_check"]["max_rel_err"]
            .as_f64()
            .unwrap()
            < 1.0e-4
    );
    assert!(
        cs_steps[3]["result"]["report"]["fd_check"]["max_rel_err"]
            .as_f64()
            .unwrap()
            < 1.0e-4
    );
    let peak_eta_d = cs_steps[5]["result"]["summary"]["peak_eta_d"]
        .as_f64()
        .unwrap();
    assert!(
        peak_eta_d > 0.50 && peak_eta_d < 1.0,
        "expected physical self-propulsion peak_eta_d in (0.50, 1.0), got {peak_eta_d}"
    );
    assert_eq!(cs_steps[6]["result"]["mesh_audit"]["is_watertight"], true);
    assert!(
        cs_steps[7]["result"]["summary"]["active_blocks"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(codesign_out.join("self_prop.table.json").is_file());
    assert!(codesign_out.join("prop_blades.stl").is_file());

    // 10. Seakeeping + roll-damping co-design `workflow.toml` (`seakeeping.roll_opt` -> `hull.solve`
    //     -> `seakeeping.strip_opt` -> `seakeeping.irregular` -> `seakeeping.rao` -> `seakeeping.tank`)!
    let sk_wf = tmp.join("seakeeping.workflow.toml");
    let sk_out = tmp.join("seakeeping_outputs");
    fs::write(
        &sk_wf,
        r#"
name = "e2e_seakeeping_roll_codesign"

[[step]]
op = "seakeeping.roll_opt"
id = "roll_hull"
preset = "wigley"
length = 3.0
beam = 0.60
draft = 0.1875
freeboard = 0.16
zeta_target = 0.085
u_fwd_mps = 1.0
max_iters = 15
check_fd = true
out = "roll_opt.vbs.json"

[[step]]
op = "hull.solve"
id = "hull"
vbs = "$roll_hull"
bake_direct_sdf = true
h_fine = 0.12

[[step]]
op = "seakeeping.strip_opt"
id = "opt_sta"
stations = "$hull"
rho = 1000.0
hs_m = 0.10
tp_s = 1.45
heading_deg = 135.0
speed_mps = 1.085
depth_m = 1.80
max_iters = 12
check_fd = true
out = "seakeep_opt.stations.json"

[[step]]
op = "seakeeping.irregular"
id = "irreg"
stations = "$opt_sta"
rho = 1000.0
hs_m = 0.10
tp_s = 1.45
heading_deg = 135.0
speed_mps = 1.085
depth_m = 1.80
with_grad = true

[[step]]
op = "seakeeping.rao"
id = "rao_polar"
stations = "$opt_sta"
rho = 1000.0
speed_mps = 1.085
headings_deg = [90.0, 180.0]
n_freqs = 5
out = "rao.table.json"

[[step]]
op = "seakeeping.tank"
id = "wave_tank"
brick = "$hull"
dx = 0.25
steps = 3
u_inf = 0.5
wave_amp_m = 0.015
wavelength_m = 1.8
out = "tank_hist.table.json"
"#,
    )
    .unwrap();

    let sk_run = Command::new(&bin)
        .args([
            "--json",
            "run",
            sk_wf.to_str().unwrap(),
            "--out-dir",
            sk_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        sk_run.status.success(),
        "{}",
        String::from_utf8_lossy(&sk_run.stderr)
    );
    let sk_json: serde_json::Value = serde_json::from_slice(&sk_run.stdout).unwrap();
    let sk_steps = sk_json["steps"].as_array().unwrap();
    assert_eq!(sk_steps.len(), 6);
    assert!(
        sk_steps[0]["result"]["report"]["fd_check"]["max_rel_err"]
            .as_f64()
            .unwrap()
            < 1.0e-5
    );
    assert!(
        sk_steps[2]["result"]["report"]["fd_check"]["max_rel_err"]
            .as_f64()
            .unwrap()
            < 1.0e-5
    );
    assert!(
        sk_steps[3]["result"]["primal"]["rms_bow_accel_g"]
            .as_f64()
            .unwrap()
            > 0.005
    );
    assert_eq!(sk_steps[4]["result"]["summary"]["n_queries"].as_u64().unwrap(), 10);
    assert_eq!(
        sk_steps[5]["result"]["result"]["total_clip_hits"]
            .as_f64()
            .unwrap(),
        0.0
    );
    assert!(sk_out.join("roll_opt.vbs.json").is_file());
    assert!(sk_out.join("rao.table.json").is_file());
    assert!(sk_out.join("tank_hist.table.json").is_file());

    // 11. Single-phase LES + two-phase InterFoam SDF + AMC NACA 0009 viscous hydrofoil polar `workflow.toml`!
    let cfd_wf = tmp.join("cfd.workflow.toml");
    let cfd_out = tmp.join("cfd_outputs");
    fs::write(
        &cfd_wf,
        r#"
name = "e2e_cfd_les_interfoam_and_amc_foil"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
length = 2.0
beam = 0.40
draft = 0.125
freeboard = 0.10
bake_direct_sdf = true
h_fine = 0.12

[[step]]
op = "les.wake"
id = "wake"
brick = "$hull"
dx = 0.20
u_lat = 0.06
reynolds = 2000.0
steps = 3
out = "les_wake.table.json"

[[step]]
op = "interfoam.tank"
id = "tow"
brick = "$hull"
dx = 0.20
u_inf = 0.6
stretched = true
steps = 3
out = "if_tow.table.json"

[[step]]
op = "sweep"
id = "amc_polar"
out = "amc_polar.table.json"
csv = "amc_polar.csv"
[step.over]
alpha_deg = [0.0, 4.0]
[step.run]
op = "foil.viscous"
preset = "amc-naca0009"
reynolds = 1000000.0
cells_per_chord = 10.0
steps_override = 3
stretched = true
"#,
    )
    .unwrap();

    let cfd_run = Command::new(&bin)
        .args([
            "--json",
            "run",
            cfd_wf.to_str().unwrap(),
            "--out-dir",
            cfd_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cfd_run.status.success(),
        "{}",
        String::from_utf8_lossy(&cfd_run.stderr)
    );
    let cfd_json: serde_json::Value = serde_json::from_slice(&cfd_run.stdout).unwrap();
    let cfd_steps = cfd_json["steps"].as_array().unwrap();
    assert_eq!(cfd_steps.len(), 4);
    assert!(
        cfd_steps[1]["result"]["summary"]["mass_drift_rel"]
            .as_f64()
            .unwrap()
            < 0.05
    );
    assert!(
        cfd_steps[2]["result"]["summary"]["vol_drift_pct"]
            .as_f64()
            .unwrap()
            < 1.0
    );
    let amc_pts = cfd_steps[3]["result"]["points"].as_array().unwrap();
    assert_eq!(amc_pts.len(), 2);
    let amc_a4 = &amc_pts[1]["result"]["summary"]["points"][0];
    assert!(amc_a4["cl"].as_f64().unwrap() > 0.05);
    assert!(amc_a4["cm"].as_f64().unwrap() > 0.0);
    assert_eq!(amc_a4["cl_efd"].as_f64(), Some(0.32632));
    assert!(cfd_out.join("les_wake.table.json").is_file());
    assert!(cfd_out.join("if_tow.table.json").is_file());
    assert!(cfd_out.join("amc_polar.table.json").is_file());
    assert!(cfd_out.join("amc_polar.csv").is_file());

    let _ = fs::remove_dir_all(&tmp);
    let _ = HullStation {
        x: 0.0,
        vertices: vec![],
    };
}

#[test]
fn review_regressions_opt_symmetry_validation_and_workflow_guards() {
    // 1. lam-opt: NaN gradient never marks converged, and clipped uphill steps are rejected
    let nan_res = lam_opt::lbfgs_b_minimize(
        &[0.5, -0.5],
        &[(-1.0, 1.0), (-1.0, 1.0)],
        &lam_opt::LbfgsConfig::default(),
        |_| Ok::<_, String>((1.0, vec![f64::NAN, f64::NAN])),
    )
    .unwrap();
    assert!(!nan_res.converged);
    assert!(nan_res.history[0].proj_grad_inf.is_nan());

    let box_res = lam_opt::lbfgs_b_minimize(
        &[0.01, 0.8],
        &[(0.0, 1.0), (-1.0, 1.0)],
        &lam_opt::LbfgsConfig {
            max_iters: 30,
            history_size: 4,
            gtol: 1e-8,
        },
        |v| {
            let f = 50.0 * (v[0] - 0.001).powi(2) + 0.5 * (v[1] - 0.2).powi(2);
            let g = vec![100.0 * (v[0] - 0.001), v[1] - 0.2];
            Ok::<_, String>((f, g))
        },
    )
    .unwrap();
    assert!(box_res.converged);
    for w in box_res.history.windows(2) {
        assert!(w[1].objective <= w[0].objective + 1e-12);
    }

    // 2. MeshArtifact::wigley exact transverse symmetry -> CB_y == 0 and upright GZ == 0
    let rt = Runtime::new(Backend::Cpu).unwrap();
    let hydro = HydrostaticsSolver::new(&rt).unwrap();
    let wigley = MeshArtifact::wigley(4.0, 0.8, 0.25, 0.20, 20, 10);
    let eval = hydro.eval(&wigley, &RigidPose::identity(), false).unwrap();
    assert!(
        eval.cb[1].abs() < 1e-12,
        "expected symmetric wigley CB_y=0, got {}",
        eval.cb[1]
    );
    let eq0 = hydro
        .solve_equilibrium_2dof(
            &wigley,
            &EquilibriumConfig {
                heel_deg: 0.0,
                lcg: 0.0,
                tcg: 0.0,
                kg: -0.05,
                target_vol: eval.volume,
                ext_pitch_moment_vol: 0.0,
                cg_z0: None,
                pitch_deg0: 0.0,
            },
        )
        .unwrap();
    assert!(eq0.gz.abs() < 1e-12, "expected upright GZ=0, got {}", eq0.gz);

    // 3. Applied beam scales strictly obey [min_beam_scale, max_beam_scale] while conserving volume
    let (_opt_mesh, opt_rep) = hydro
        .optimize_mesh_beam_bml(
            &wigley,
            &HydroOptConfig {
                cg_z: 0.0,
                n_bands: 9,
                min_beam_scale: 0.80,
                max_beam_scale: 1.20,
                smoothness_weight: 0.05,
                check_fd: true,
                lbfgs: lam_opt::LbfgsConfig {
                    max_iters: 20,
                    ..lam_opt::LbfgsConfig::default()
                },
            },
        )
        .unwrap();
    for (i, &s) in opt_rep.beam_scales.iter().enumerate() {
        assert!(
            (0.80 - 1e-9..=1.20 + 1e-9).contains(&s),
            "applied beam_scale[{i}]={s} escaped [0.80, 1.20]"
        );
    }
    assert!((opt_rep.final_volume - opt_rep.conserved_volume).abs() < 1e-11);
    assert!(opt_rep.fd_check.unwrap().max_rel_err < 1e-5);

    // 4. Degenerate-only MeshArtifact is never marked watertight
    let degen = MeshArtifact {
        name: "degen".to_string(),
        tris: vec![[0.0; 9]],
    };
    assert!(!degen.audit().is_watertight);

    // 5. Workflow guards: unknown field, path-traversal step.id, and typed ref mismatch fail `--dry-run`
    let bin = PathBuf::from(
        std::env::var("LAMX_BIN")
            .or_else(|_| std::env::var("CARGO_BIN_EXE_lamx"))
            .expect("LAMX_BIN must point to compiled lamx binary"),
    );
    let tmp = std::env::temp_dir().join(format!("lamx_rev219_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let bad_typo = tmp.join("bad_typo.toml");
    fs::write(
        &bad_typo,
        "name = \"t\"\n[[step]]\nop = \"hydro.preset\"\nkind = \"wigley\"\ntypo_field = 1\n",
    )
    .unwrap();
    let out = Command::new(&bin)
        .args(["run", bad_typo.to_str().unwrap(), "--dry-run"])
        .output()
        .unwrap();
    assert!(!out.status.success(), "expected deny_unknown_fields failure");

    let bad_id = tmp.join("bad_id.toml");
    fs::write(
        &bad_id,
        "name = \"t\"\n[[step]]\nop = \"hydro.preset\"\nid = \"../escape\"\nkind = \"wigley\"\n",
    )
    .unwrap();
    let out = Command::new(&bin)
        .args(["run", bad_id.to_str().unwrap(), "--dry-run"])
        .output()
        .unwrap();
    assert!(!out.status.success(), "expected path traversal id failure");

    let bad_type = tmp.join("bad_type.toml");
    fs::write(
        &bad_type,
        "name = \"t\"\n[[step]]\nop = \"hydro.preset\"\nid = \"st\"\nkind = \"wigley\"\n[[step]]\nop = \"sdf.inspect\"\nbrick = \"$st\"\n",
    )
    .unwrap();
    let out = Command::new(&bin)
        .args(["run", bad_type.to_str().unwrap(), "--dry-run"])
        .output()
        .unwrap();
    assert!(
        !out.status.success(),
        "expected typed ref mismatch failure in --dry-run"
    );

    // 6. Native Rust validation runner CLI (`lamx validate list` & `lamx --json validate run hydro_m1`)
    let vlist = Command::new(&bin)
        .args(["--json", "validate", "list"])
        .output()
        .unwrap();
    assert!(
        vlist.status.success(),
        "lamx validate list failed: {}",
        String::from_utf8_lossy(&vlist.stderr)
    );
    let vlist_json: serde_json::Value = serde_json::from_slice(&vlist.stdout).unwrap();
    assert!(vlist_json["suites"].as_array().unwrap().len() >= 4);

    let hydro_out = tmp.join("hydro_m1.json");
    let vrun = Command::new(&bin)
        .args([
            "--json",
            "validate",
            "run",
            "hydro_m1",
            "--json-out",
            hydro_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        vrun.status.success(),
        "lamx validate run hydro_m1 failed: {}",
        String::from_utf8_lossy(&vrun.stderr)
    );
    let vrun_json: serde_json::Value = serde_json::from_slice(&vrun.stdout).unwrap();
    assert_eq!(vrun_json["passed"], serde_json::Value::Bool(true));
    assert!(hydro_out.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cfd_free_surface_viz_and_render_e2e() {
    let bin = std::env::var("LAMX_BIN").expect("LAMX_BIN env var set by Bazel");
    let tmp = std::env::temp_dir().join(format!("lamx_viz_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Full in-memory CFD -> 2D slice PNG + wave heatmap PNG + 3D raymarched hull+wave PNG
    // + Surface Nets free-surface STL + ParaView .vtr export workflow!
    let viz_wf = tmp.join("viz.workflow.toml");
    let viz_out = tmp.join("viz_outputs");
    fs::write(
        &viz_wf,
        r#"
name = "e2e_cfd_free_surface_viz"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
length = 2.0
beam = 0.40
draft = 0.125
freeboard = 0.10
bake_direct_sdf = true
h_fine = 0.10
sdf = "hull.sdf"

[[step]]
op = "seakeeping.tank"
id = "tank"
brick = "$hull"
dx = 0.20
steps = 3
u_inf = 0.6
wave_amp_m = 0.02
wavelength_m = 1.6
vtr = "tank.vtr"
field_out = "tank"
wave_out = "wake"
iso_stl = "free_surface_direct.stl"

[[step]]
op = "render.slice"
id = "slice_alpha"
field = "$tank"
scalar = "alpha"
axis = "y"
coord = 0.0
width = 240
out = "slice_alpha.png"

[[step]]
op = "render.slice"
id = "slice_umag"
field = "$tank"
scalar = "u_mag"
axis = "y"
coord = 0.0
width = 240
out = "slice_umag.png"

[[step]]
op = "render.wave"
id = "wave_map"
wave = "$tank"
width = 240
out = "wave_eta.png"

[[step]]
op = "render.sdf"
id = "hull_3d"
brick = "$hull"
wave = "$tank"
mode = "shaded"
width = 160
height = 100
ssaa = 2
show_lines = true
out = "hull_wave_3d.png"

[[step]]
op = "render.isosurface"
id = "iso"
field = "$tank"
scalar = "alpha"
iso = 0.5
stl = "free_surface_step.stl"
"#,
    )
    .unwrap();

    let run = Command::new(&bin)
        .args([
            "--json",
            "run",
            viz_wf.to_str().unwrap(),
            "--out-dir",
            viz_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "viz workflow failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    let steps = parsed["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 7);
    assert!(steps[6]["result"]["triangles"].as_u64().unwrap() > 10);

    // Check PNG magic headers for all 4 rendered images
    for png_name in [
        "slice_alpha.png",
        "slice_umag.png",
        "wave_eta.png",
        "hull_wave_3d.png",
    ] {
        let bytes = fs::read(viz_out.join(png_name)).expect(png_name);
        assert!(bytes.len() > 200, "{png_name} too small");
        assert_eq!(&bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10], "{png_name}");
    }

    // Check ParaView .vtr XML and free-surface STLs
    let vtr_txt = fs::read_to_string(viz_out.join("tank.vtr")).unwrap();
    assert!(vtr_txt.contains("<RectilinearGrid"));
    assert!(vtr_txt.contains("Name=\"alpha\""));
    assert!(vtr_txt.contains("Name=\"vorticity_mag\""));
    assert!(viz_out.join("free_surface_direct.stl").is_file());
    assert!(viz_out.join("free_surface_step.stl").is_file());

    // Check `lamx artifact inspect` on `.field.json` and `.wave.json`
    let insp_f = Command::new(&bin)
        .args([
            "--json",
            "artifact",
            "inspect",
            viz_out.join("tank.field.json").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(insp_f.status.success(), "{}", String::from_utf8_lossy(&insp_f.stderr));
    let f_json: serde_json::Value = serde_json::from_slice(&insp_f.stdout).unwrap();
    assert_eq!(f_json["kind"], "volume_field");

    let insp_w = Command::new(&bin)
        .args([
            "--json",
            "artifact",
            "inspect",
            viz_out.join("wake.wave.json").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(insp_w.status.success(), "{}", String::from_utf8_lossy(&insp_w.stderr));
    let w_json: serde_json::Value = serde_json::from_slice(&insp_w.stdout).unwrap();
    assert_eq!(w_json["kind"], "wave_field");

    // Check standalone CLI `lamx render slice` from saved `.field.json`
    let cli_slice = viz_out.join("cli_slice.png");
    let r_cli = Command::new(&bin)
        .args([
            "--json",
            "render",
            "slice",
            viz_out.join("tank.field.json").to_str().unwrap(),
            "--field",
            "vorticity_mag",
            "--axis",
            "y",
            "--width",
            "200",
            "-o",
            cli_slice.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(r_cli.status.success(), "{}", String::from_utf8_lossy(&r_cli.stderr));
    let cli_bytes = fs::read(&cli_slice).unwrap();
    assert_eq!(&cli_bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    // Check JONSWAP 32-component irregular sea + free 2-DOF heave/pitch + split 3D/2D APNG & storyboard!
    let irreg_apng = viz_out.join("irreg_sea.apng");
    let irreg_sb = viz_out.join("irreg_storyboard.png");
    let r_irreg = Command::new(&bin)
        .args([
            "--json",
            "seakeeping",
            "tank",
            "--brick",
            viz_out.join("hull.sdf.json").to_str().unwrap(),
            "--dx",
            "0.22",
            "--steps",
            "4",
            "--speed",
            "0.6",
            "--hs",
            "0.04",
            "--tp",
            "1.4",
            "--spread-deg",
            "15",
            "--free-heave-pitch",
            "--frame-every",
            "2",
            "--layout",
            "split",
            "--video-width",
            "160",
            "--video-height",
            "100",
            "--apng",
            irreg_apng.to_str().unwrap(),
            "--storyboard",
            irreg_sb.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        r_irreg.status.success(),
        "irregular sea video CLI failed:\n{}",
        String::from_utf8_lossy(&r_irreg.stderr)
    );
    let irreg_json: serde_json::Value = serde_json::from_slice(&r_irreg.stdout).unwrap();
    assert_eq!(irreg_json["video"]["frame_count"].as_u64(), Some(2));
    let apng_bytes = fs::read(&irreg_apng).unwrap();
    assert_eq!(&apng_bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    assert!(apng_bytes.windows(4).any(|w| w == b"acTL"));
    let sb_bytes = fs::read(&irreg_sb).unwrap();
    assert_eq!(&sb_bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

    // Verify `workflow.toml` deserializes `layout = "3d"`, `"slice"`, and `"split"` cleanly
    let wf_layouts = tmp.join("layouts.workflow.toml");
    fs::write(
        &wf_layouts,
        r#"
name = "layout_serde_check"

[[step]]
op = "hull.solve"
id = "h"
preset = "wigley"
bake_direct_sdf = true
h_fine = 0.12

[[step]]
op = "seakeeping.tank"
id = "t1"
brick = "$h"
layout = "3d"
apng = "t1.apng"

[[step]]
op = "seakeeping.tank"
id = "t2"
layout = "slice"
storyboard = "t2.png"

[[step]]
op = "seakeeping.tank"
id = "t3"
brick = "$h"
layout = "split"
free_heave_pitch = true
video_width = 96
apng = "t3.apng"
[step.irregular_sea]
hs_m = 0.05
tp_s = 1.5
"#,
    )
    .unwrap();
    let dry = Command::new(&bin)
        .args(["run", wf_layouts.to_str().unwrap(), "--dry-run"])
        .output()
        .unwrap();
    assert!(
        dry.status.success(),
        "workflow layout serde dry-run failed:\n{}",
        String::from_utf8_lossy(&dry.stderr)
    );

    // 14. Embedded `lamx skill`, `lamx doctor`, relocatable `lamx-dist.tar.gz`, and standalone prefix install
    let r_skill = Command::new(&bin)
        .args(["--json", "skill"])
        .output()
        .unwrap();
    assert!(
        r_skill.status.success(),
        "lamx skill failed:\n{}",
        String::from_utf8_lossy(&r_skill.stderr)
    );
    let skill_json: serde_json::Value = serde_json::from_slice(&r_skill.stdout).unwrap();
    assert_eq!(skill_json["name"].as_str(), Some("laminate-physics-cli"));
    let skill_md = skill_json["skill_markdown"].as_str().unwrap();
    assert!(skill_md.contains("name: laminate-physics-cli"));
    assert!(skill_md.contains("lamx --json run"));

    let skill_dir = tmp.join("custom_skill");
    let r_skill_install = Command::new(&bin)
        .args([
            "--json",
            "skill",
            "--dir",
            skill_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        r_skill_install.status.success(),
        "lamx skill --dir failed:\n{}",
        String::from_utf8_lossy(&r_skill_install.stderr)
    );
    let installed_skill = fs::read_to_string(skill_dir.join("SKILL.md")).unwrap();
    assert_eq!(installed_skill, skill_md);

    // Conflicting `--target` + `--dir` must fail fast
    let r_conflict = Command::new(&bin)
        .args([
            "skill",
            "--target",
            "claude",
            "--dir",
            skill_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!r_conflict.status.success());

    // `--target claude` implies `--install` (no need to pass `--install` separately)
    let fake_home = tmp.join("fake_home");
    fs::create_dir_all(&fake_home).unwrap();
    let r_target_install = Command::new(&bin)
        .env("HOME", &fake_home)
        .args(["--json", "skill", "--target", "claude"])
        .output()
        .unwrap();
    assert!(
        r_target_install.status.success(),
        "lamx skill --target claude failed:\n{}",
        String::from_utf8_lossy(&r_target_install.stderr)
    );
    assert_eq!(
        fs::read_to_string(fake_home.join(".claude/skills/laminate-physics-cli/SKILL.md")).unwrap(),
        skill_md
    );

    let r_doc = Command::new(&bin)
        .args(["--json", "doctor", "--strict"])
        .output()
        .unwrap();
    assert!(
        r_doc.status.success(),
        "lamx doctor --strict failed:\n{}",
        String::from_utf8_lossy(&r_doc.stderr)
    );
    let doc_json: serde_json::Value = serde_json::from_slice(&r_doc.stdout).unwrap();
    assert_eq!(doc_json["version"].as_str(), Some("0.1.0"));
    assert!(doc_json["active_backend"].as_str().is_some());
    assert!(doc_json["validation_data_root"].as_str().is_some());
    assert!(doc_json["skill_embedded_bytes"].as_u64().unwrap() > 500);

    // Unpack `lamx-dist.tar.gz` via the Rust `install_lamx` binary into an isolated temp prefix
    // (exercising both the built-in strict doctor smoke check and `--install-skill agents`).
    let dist_tar = std::env::var("LAMX_DIST_TAR").expect("LAMX_DIST_TAR env");
    let install_bin = std::env::var("LAMX_INSTALL_BIN").expect("LAMX_INSTALL_BIN env");
    let prefix = tmp.join("standalone_prefix");
    let r_inst = Command::new(&install_bin)
        .env("HOME", &fake_home)
        .args([
            "--dist-tar",
            &dist_tar,
            "--prefix",
            prefix.to_str().unwrap(),
            "--install-skill",
            "agents",
        ])
        .output()
        .unwrap();
    assert!(
        r_inst.status.success(),
        "install_lamx failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&r_inst.stdout),
        String::from_utf8_lossy(&r_inst.stderr)
    );

    let installed_bin = prefix.join("bin").join("lamx");
    assert!(installed_bin.is_file());
    assert!(prefix.join("share/lamx/SKILL.md").is_file());
    assert!(prefix.join("share/lamx/README.txt").is_file());
    assert!(prefix.join("share/lamx/validation/baselines.json").is_file());
    assert_eq!(
        fs::read_to_string(fake_home.join(".agents/skills/laminate-physics-cli/SKILL.md")).unwrap(),
        skill_md
    );

    let unrelated_cwd = tmp.join("empty_cwd");
    fs::create_dir_all(&unrelated_cwd).unwrap();
    let r_reloc_doc = Command::new(&installed_bin)
        .current_dir(&unrelated_cwd)
        .env_remove("BUILD_WORKSPACE_DIRECTORY")
        .env_remove("TEST_SRCDIR")
        .env_remove("LAMX_DATA_DIR")
        .args(["--json", "doctor"])
        .output()
        .unwrap();
    assert!(
        r_reloc_doc.status.success(),
        "relocated lamx doctor failed:\n{}",
        String::from_utf8_lossy(&r_reloc_doc.stderr)
    );
    let reloc_doc: serde_json::Value = serde_json::from_slice(&r_reloc_doc.stdout).unwrap();
    let expected_share = fs::canonicalize(prefix.join("share/lamx")).unwrap();
    let actual_share =
        fs::canonicalize(reloc_doc["validation_data_root"].as_str().unwrap()).unwrap();
    assert_eq!(actual_share, expected_share);

    let r_reloc_val = Command::new(&installed_bin)
        .current_dir(&unrelated_cwd)
        .env_remove("BUILD_WORKSPACE_DIRECTORY")
        .env_remove("TEST_SRCDIR")
        .env_remove("LAMX_DATA_DIR")
        .args(["--json", "validate", "run", "hydro_m1"])
        .output()
        .unwrap();
    assert!(
        r_reloc_val.status.success(),
        "relocated lamx validate failed:\n{}",
        String::from_utf8_lossy(&r_reloc_val.stderr)
    );
    let reloc_val: serde_json::Value = serde_json::from_slice(&r_reloc_val.stdout).unwrap();
    assert_eq!(reloc_val["passed"].as_bool(), Some(true));

    // Also verify the standalone shell release installer (`scripts/install_lamx.sh`)
    // against a local `SHA256SUMS.txt` + platform tarball, including tamper rejection.
    let install_sh = fs::canonicalize(std::env::var("LAMX_INSTALL_SH").expect("LAMX_INSTALL_SH env")).unwrap();
    let platform = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "darwin-arm64"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "linux-x86_64"
    } else {
        ""
    };
    if !platform.is_empty() {
        let local_rel = tmp.join("local_release");
        fs::create_dir_all(&local_rel).unwrap();
        let tar_name = format!("lamx-0.1.99-{platform}.tar.gz");
        let staged_tar = local_rel.join(&tar_name);
        fs::copy(&dist_tar, &staged_tar).unwrap();
        let sha_out = if cfg!(target_os = "macos") {
            Command::new("shasum")
                .args(["-a", "256", staged_tar.to_str().unwrap()])
                .output()
                .unwrap()
        } else {
            Command::new("sha256sum")
                .arg(staged_tar.to_str().unwrap())
                .output()
                .unwrap()
        };
        assert!(sha_out.status.success(), "sha256 hash failed");
        let digest = String::from_utf8(sha_out.stdout)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .to_lowercase();
        fs::write(
            local_rel.join("SHA256SUMS.txt"),
            format!("{digest}  {tar_name}\n"),
        )
        .unwrap();

        // Exercise relative `--prefix` resolution (so post-install `cd /tmp && lamx doctor --strict` works).
        let sh_prefix = tmp.join("sh_standalone_prefix");
        let sh_home = tmp.join("sh_fake_home");
        fs::create_dir_all(&sh_home).unwrap();
        let r_sh = Command::new("bash")
            .current_dir(&tmp)
            .env("HOME", &sh_home)
            .args([
                install_sh.to_str().unwrap(),
                "--from-dir",
                local_rel.to_str().unwrap(),
                "--prefix",
                "./sh_standalone_prefix",
                "--install-skill",
                "claude",
            ])
            .output()
            .unwrap();
        assert!(
            r_sh.status.success(),
            "install_lamx.sh failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&r_sh.stdout),
            String::from_utf8_lossy(&r_sh.stderr)
        );
        assert!(sh_prefix.join("bin/lamx").is_file());
        assert!(sh_prefix.join("share/lamx/validation/baselines.json").is_file());
        assert_eq!(
            fs::read_to_string(sh_home.join(".claude/skills/laminate-physics-cli/SKILL.md"))
                .unwrap(),
            skill_md
        );

        // Tampered SHA-256 must fail cleanly and leave the existing install untouched.
        fs::write(
            local_rel.join("SHA256SUMS.txt"),
            format!("{:0>64}  {tar_name}\n", "0"),
        )
        .unwrap();
        let r_bad = Command::new("bash")
            .env("HOME", &sh_home)
            .args([
                install_sh.to_str().unwrap(),
                "--from-dir",
                local_rel.to_str().unwrap(),
                "--prefix",
                sh_prefix.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            !r_bad.status.success(),
            "install_lamx.sh unexpectedly accepted a mismatched SHA-256"
        );
        assert!(
            String::from_utf8_lossy(&r_bad.stderr).contains("SHA-256 mismatch"),
            "expected SHA-256 mismatch error, got:\n{}",
            String::from_utf8_lossy(&r_bad.stderr)
        );
        assert!(sh_prefix.join("bin/lamx").is_file());
    }

    // 15. Multi-fidelity HullWave -> Stage-2 Stretched Hybrid VOF warm-start workflow & CLI
    let mf_wf = tmp.join("multifidelity.workflow.toml");
    let mf_out = tmp.join("mf_out");
    fs::write(
        &mf_wf,
        r#"
name = "e2e_multifidelity_stage2_hybrid"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
length = 2.0
beam = 0.40
draft = 0.125
freeboard = 0.10
bake_direct_sdf = true
h_fine = 0.10
sdf = "wigley_mf"

[[step]]
op = "hullwave.steady"
id = "hw"
brick = "$hull"
mesh = "$hull"
speed = 1.1
cells_per_len = 8
nz = 5
yaw180 = true
free_2dof = true
wave_out = "hw_wake"

[[step]]
op = "seakeeping.tank"
id = "vof_warm"
brick = "$hull"
stretched = true
dims = [20, 10, 12]
steps = 3
u_inf = 1.1
free_heave_pitch = true
warm_start = "$hw"
wave_out = "vof_wake"
out = "vof_warm.table.json"

[[step]]
op = "render.wave"
id = "hw_wave_png"
wave = "$hw"
width = 200
out = "hw_wave.png"

[[step]]
op = "hullwave.seakeeping"
id = "hw_sk_fwd"
brick = "$hull"
mesh = "$hull"
speed = 1.0
wave_amp_m = 0.02
wavelength_m = 3.0
dof_mask = 20
cells_per_len = 8
nz = 5
steps = 2
dt = 0.02
yaw180 = true
out = "hw_sk_fwd.table.json"

[[step]]
op = "seakeeping.multifidelity"
id = "mf"
brick = "$hull"
mesh = "$hull"
speed = 1.1
steps = 3
dims = [20, 10, 12]
hw_cells_per_len = 8
hw_nz = 5
free_2dof = true
compare_cold = true
out = "mf.table.json"
"#,
    )
    .unwrap();
    let r_mf = Command::new(&bin)
        .args([
            "--json",
            "run",
            mf_wf.to_str().unwrap(),
            "--out-dir",
            mf_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        r_mf.status.success(),
        "multifidelity workflow failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&r_mf.stdout),
        String::from_utf8_lossy(&r_mf.stderr)
    );
    let mf_json: serde_json::Value = serde_json::from_slice(&r_mf.stdout).unwrap();
    let mf_steps = mf_json["steps"].as_array().unwrap();
    assert_eq!(mf_steps.len(), 6);
    assert!(mf_out.join("hw_wake.wave.json").is_file());
    assert!(mf_out.join("hw_wave.png").is_file());
    assert!(mf_out.join("vof_warm.table.json").is_file());
    assert!(mf_out.join("hw_sk_fwd.table.json").is_file());
    assert!(mf_out.join("mf.table.json").is_file());
    assert!(
        mf_steps[1]["result"]["diagnostics"]["used_surface_wls"]
            .as_bool()
            .unwrap_or(false),
        "expected hullwave.steady with mesh=$hull to use M6 WLS surface quadrature: {}",
        mf_steps[1]["result"]
    );
    assert!(
        mf_steps[4]["result"]["result"]["diagnostics"]["used_surface_wls"]
            .as_bool()
            .unwrap_or(false),
        "expected hullwave.seakeeping with mesh=$hull to use forward M6 WLS RK4: {}",
        mf_steps[4]["result"]
    );
    let sk_tbl: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(mf_out.join("hw_sk_fwd.table.json")).unwrap())
            .unwrap();
    assert_eq!(sk_tbl["rows"].as_array().unwrap().len(), 2);
    assert_eq!(sk_tbl["columns"].as_array().unwrap().len(), 13);
    assert_eq!(sk_tbl["summary"]["speed_mps"].as_f64(), Some(1.0));
    assert_eq!(sk_tbl["summary"]["dof_mask"].as_f64(), Some(20.0));

    // Verify `lamx schema hullwave-seakeeping` emits clean CoupledSeakeepingConfig without dead fields
    let schema_sk = Command::new(&bin)
        .args(["schema", "hullwave-seakeeping"])
        .output()
        .unwrap();
    assert!(schema_sk.status.success());
    let sk_schema_txt = String::from_utf8_lossy(&schema_sk.stdout);
    assert!(sk_schema_txt.contains("roll_damp_lin"));
    assert!(sk_schema_txt.contains("rtol"));
    assert!(!sk_schema_txt.contains("pcg_tol"));

    // Verify standalone CLI forward seakeeping and `--grad` conflict rejection
    let sdf_path = mf_out.join("wigley_mf.json");
    let cli_bad_grad = Command::new(&bin)
        .args([
            "hullwave",
            "seakeeping",
            sdf_path.to_str().unwrap(),
            "--grad",
            "--yaw180",
        ])
        .output()
        .unwrap();
    assert!(
        !cli_bad_grad.status.success(),
        "expected `--grad --yaw180` to fail loudly"
    );

    // Verify `--dry-run` catches `with_grad = true` + `mesh` conflict in workflow.toml
    let bad_wf = tmp.join("bad_grad_sk.workflow.toml");
    fs::write(
        &bad_wf,
        r#"
name = "bad_grad_sk"
[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
bake_direct_sdf = true
[[step]]
op = "hullwave.seakeeping"
brick = "$hull"
mesh = "$hull"
with_grad = true
"#,
    )
    .unwrap();
    let dry_bad = Command::new(&bin)
        .args(["run", bad_wf.to_str().unwrap(), "--dry-run"])
        .output()
        .unwrap();
    assert!(
        !dry_bad.status.success(),
        "expected `--dry-run` to reject `with_grad = true` with `mesh`"
    );

    assert!(
        mf_steps[5]["result"]["cold_comparison"]["cold_settle_step"]
            .as_u64()
            .is_some()
    );
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn interfoam_animation_render_sequence_and_view_play_e2e() {
    let bin = std::env::var("LAMX_BIN").expect("LAMX_BIN env var set by Bazel");
    let tmp = std::env::temp_dir().join(format!("lamx_if_anim_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. InterFoam tank in-loop APNG + storyboard + snapshots-dir export
    let db_apng = tmp.join("tank.apng");
    let db_sb = tmp.join("tank_sb.png");
    let db_snaps = tmp.join("tank_snaps");
    let db_run = Command::new(&bin)
        .args([
            "--json",
            "interfoam",
            "tank",
            "--preset",
            "h105-tstrut",
            "--dx",
            "0.12",
            "--steps",
            "4",
            "--frame-every",
            "2",
            "--video-width",
            "160",
            "--apng",
            db_apng.to_str().unwrap(),
            "--storyboard",
            db_sb.to_str().unwrap(),
            "--snapshots-dir",
            db_snaps.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        db_run.status.success(),
        "interfoam tank anim failed:\n{}",
        String::from_utf8_lossy(&db_run.stderr)
    );
    let db_json: serde_json::Value = serde_json::from_slice(&db_run.stdout).unwrap();
    assert_eq!(db_json["video"]["frame_count"].as_u64(), Some(2));
    assert_eq!(db_json["snapshots"]["frame_count"].as_u64(), Some(2));
    let db_apng_bytes = fs::read(&db_apng).unwrap();
    assert!(db_apng_bytes.windows(4).any(|w| w == b"acTL"));
    assert_eq!(&fs::read(&db_sb).unwrap()[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    assert!(db_snaps.join("sequence.json").is_file());
    assert!(db_snaps.join("step_00002.field.json").is_file());
    assert!(db_snaps.join("step_00004.field.json").is_file());

    // 2. Single-process workflow: hull.solve -> interfoam.tank (stretched + split APNG + snapshots_dir)
    //    -> render.sequence (offline re-render of u_mag slice from saved snapshots)
    let wf_path = tmp.join("if_anim.workflow.toml");
    let wf_out = tmp.join("wf_out");
    fs::write(
        &wf_path,
        r#"
name = "interfoam_anim_and_sequence_e2e"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
length = 2.0
beam = 0.40
draft = 0.125
freeboard = 0.10
bake_direct_sdf = true
h_fine = 0.10
sdf = "hull.sdf"

[[step]]
op = "interfoam.tank"
id = "tow"
brick = "$hull"
dx = 0.25
steps = 4
u_inf = 0.8
stretched = true
frame_every = 2
layout = "split"
video_width = 144
video_height = 96
apng = "tow_split.apng"
storyboard = "tow_sb.png"
snapshots_dir = "tow_snaps"

[[step]]
op = "render.sequence"
id = "re_slice"
snapshots_dir = "tow_snaps"
layout = "slice"
slice_field = "u_mag"
width = 144
apng = "tow_umag.apng"
storyboard = "tow_umag_sb.png"

[[step]]
op = "render.sequence"
id = "re_3d"
snapshots_dir = "tow_snaps"
brick = "$hull"
layout = "3d"
width = 144
height = 96
show_lines = true
apng = "tow_3d_rerender.apng"
"#,
    )
    .unwrap();
    let wf_run = Command::new(&bin)
        .args([
            "--json",
            "run",
            wf_path.to_str().unwrap(),
            "--out-dir",
            wf_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        wf_run.status.success(),
        "interfoam anim workflow failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&wf_run.stdout),
        String::from_utf8_lossy(&wf_run.stderr)
    );
    let wf_json: serde_json::Value = serde_json::from_slice(&wf_run.stdout).unwrap();
    let steps = wf_json["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 4);
    assert_eq!(steps[1]["result"]["video"]["frame_count"].as_u64(), Some(2));
    assert_eq!(steps[1]["result"]["snapshots"]["frame_count"].as_u64(), Some(2));
    assert_eq!(steps[2]["result"]["frame_count"].as_u64(), Some(2));
    assert_eq!(steps[3]["result"]["frame_count"].as_u64(), Some(2));
    for f in ["tow_split.apng", "tow_umag.apng", "tow_3d_rerender.apng"] {
        let bytes = fs::read(wf_out.join(f)).expect(f);
        assert!(bytes.windows(4).any(|w| w == b"acTL"), "{f} missing acTL");
    }

    // 3. Offline CLI `lamx render sequence` with `sequence.json` removed (filename-based discovery)
    let tow_snaps = wf_out.join("tow_snaps");
    fs::remove_file(tow_snaps.join("sequence.json")).unwrap();
    let cli_seq_apng = tmp.join("cli_seq.apng");
    let seq_cli = Command::new(&bin)
        .args([
            "--json",
            "render",
            "sequence",
            tow_snaps.to_str().unwrap(),
            "--brick",
            wf_out.join("hull.sdf.json").to_str().unwrap(),
            "--layout",
            "3d",
            "--width",
            "128",
            "--height",
            "80",
            "--apng",
            cli_seq_apng.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        seq_cli.status.success(),
        "lamx render sequence CLI failed:\n{}",
        String::from_utf8_lossy(&seq_cli.stderr)
    );
    let seq_json: serde_json::Value = serde_json::from_slice(&seq_cli.stdout).unwrap();
    assert_eq!(seq_json["frame_count"].as_u64(), Some(2));
    assert!(fs::read(&cli_seq_apng).unwrap().windows(4).any(|w| w == b"acTL"));

    // 3b. Regression: mixed numbered + unnumbered stems in filename-based discovery must sort
    //     under a strict total order without panicking.
    let mixed_snaps = tmp.join("mixed_snaps");
    fs::create_dir_all(&mixed_snaps).unwrap();
    let copy_field_pair = |src_stem: &str, dst_stem: &str| {
        let json_txt = fs::read_to_string(tow_snaps.join(format!("{src_stem}.field.json")))
            .unwrap()
            .replace(src_stem, dst_stem);
        fs::write(mixed_snaps.join(format!("{dst_stem}.field.json")), json_txt).unwrap();
        fs::copy(
            tow_snaps.join(format!("{src_stem}.field.bin")),
            mixed_snaps.join(format!("{dst_stem}.field.bin")),
        )
        .unwrap();
    };
    copy_field_pair("step_00002", "a_10");
    copy_field_pair("step_00004", "final");
    copy_field_pair("step_00002", "c_2");
    let mixed_apng = tmp.join("mixed.apng");
    let mixed_run = Command::new(&bin)
        .args([
            "--json",
            "render",
            "sequence",
            mixed_snaps.to_str().unwrap(),
            "--layout",
            "slice",
            "--width",
            "96",
            "--apng",
            mixed_apng.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        mixed_run.status.success(),
        "mixed numbered/unnumbered render sequence failed:\n{}",
        String::from_utf8_lossy(&mixed_run.stderr)
    );
    let mixed_json: serde_json::Value = serde_json::from_slice(&mixed_run.stdout).unwrap();
    assert_eq!(mixed_json["frame_count"].as_u64(), Some(3));
    assert!(fs::read(&mixed_apng).unwrap().windows(4).any(|w| w == b"acTL"));

    // 3c. Regression: single-phase (`--vof frozen`) snapshot sequence records `wave_json: null`
    //     and `lamx render sequence --layout 3d` respects that without synthesizing a ceiling wave.
    let frozen_snaps = tmp.join("frozen_snaps");
    let frozen_run = Command::new(&bin)
        .args([
            "--json",
            "interfoam",
            "tank",
            "--brick",
            wf_out.join("hull.sdf.json").to_str().unwrap(),
            "--dx",
            "0.25",
            "--steps",
            "2",
            "--vof",
            "frozen",
            "--frame-every",
            "1",
            "--snapshots-dir",
            frozen_snaps.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        frozen_run.status.success(),
        "frozen single-phase interfoam tank failed:\n{}",
        String::from_utf8_lossy(&frozen_run.stderr)
    );
    let frozen_manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(frozen_snaps.join("sequence.json")).unwrap()).unwrap();
    let frozen_frames = frozen_manifest["frames"].as_array().unwrap();
    assert_eq!(frozen_frames.len(), 2);
    assert!(frozen_frames[0]["wave_json"].is_null());
    let frozen_3d_apng = tmp.join("frozen_3d.apng");
    let frozen_seq = Command::new(&bin)
        .args([
            "--json",
            "render",
            "sequence",
            frozen_snaps.to_str().unwrap(),
            "--brick",
            wf_out.join("hull.sdf.json").to_str().unwrap(),
            "--layout",
            "3d",
            "--width",
            "96",
            "--height",
            "64",
            "--apng",
            frozen_3d_apng.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        frozen_seq.status.success(),
        "frozen render sequence 3d failed:\n{}",
        String::from_utf8_lossy(&frozen_seq.stderr)
    );
    assert!(fs::read(&frozen_3d_apng).unwrap().windows(4).any(|w| w == b"acTL"));

    // 4. Live Lam Studio `lamx view play` tested end-to-end against a local mock Unix socket server,
    //    including a sequence manifest with non-zero frame-1 `cg`/`pitch_rad` verifying transformed
    //    world raymarch bounds (`rcfg.boxMin`/`boxMax`).
    #[cfg(unix)]
    {
        use std::io::{BufRead, BufReader, Write};
        use std::os::unix::net::UnixListener;
        use std::sync::{Arc, Mutex};

        let play_manifest = serde_json::json!({
            "version": 1,
            "solver": "interfoam.tank",
            "fps": 120.0,
            "frames": [
                {
                    "step": 2,
                    "t_s": 0.02,
                    "wave_json": "step_00002.wave.json",
                    "cg": [0.0, 0.0, 0.0],
                    "pitch_rad": 0.0
                },
                {
                    "step": 4,
                    "t_s": 0.04,
                    "wave_json": "step_00004.wave.json",
                    "cg": [0.0, 0.0, 0.25],
                    "pitch_rad": 0.30
                }
            ]
        });
        fs::write(
            tow_snaps.join("sequence.json"),
            serde_json::to_vec_pretty(&play_manifest).unwrap(),
        )
        .unwrap();

        let sock_path = tmp.join("mock_stage.sock");
        let listener = UnixListener::bind(&sock_path).expect("bind mock stage.sock");
        let seen_tools: Arc<Mutex<Vec<(String, bool, Option<(f64, f64)>)>>> =
            Arc::new(Mutex::new(Vec::new()));
        let seen_bg = Arc::clone(&seen_tools);
        let server = std::thread::spawn(move || {
            let mut next_buf = 1usize;
            for stream_res in listener.incoming() {
                let Ok(mut stream) = stream_res else { break };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    continue;
                }
                let req: serde_json::Value = serde_json::from_str(&line).unwrap();
                let tool = req["tool"].as_str().unwrap_or("").to_string();
                let has_camera = req["arguments"].get("camera").is_some();
                let box_z = req["arguments"]
                    .pointer("/params/rcfg/boxMin/z")
                    .and_then(|v| v.as_f64())
                    .zip(
                        req["arguments"]
                            .pointer("/params/rcfg/boxMax/z")
                            .and_then(|v| v.as_f64()),
                    );
                seen_bg.lock().unwrap().push((tool.clone(), has_camera, box_z));
                let payload = match tool.as_str() {
                    "load_sdf_brick" => serde_json::json!({
                        "pool": "b_pool",
                        "slots": "b_slots",
                        "coarse": "b_coarse",
                    }),
                    "alloc_buffer" => {
                        let id = format!("b_alloc_{next_buf}");
                        next_buf += 1;
                        serde_json::json!({ "id": id })
                    }
                    "write_buffer" => serde_json::json!({ "ok": true }),
                    "open_view_kernel" => serde_json::json!({
                        "id": req["arguments"]["id"].as_str().unwrap_or("lamx_play"),
                    }),
                    "__stop__" => break,
                    _ => serde_json::json!({ "ok": true }),
                };
                let resp = serde_json::json!({
                    "isError": false,
                    "content": [{ "type": "text", "text": payload.to_string() }]
                });
                let mut out = serde_json::to_vec(&resp).unwrap();
                out.push(b'\n');
                let _ = stream.write_all(&out);
                let _ = stream.flush();
            }
        });

        let play_run = Command::new(&bin)
            .env("LAM_STAGE_SOCKET", &sock_path)
            .args([
                "--json",
                "view",
                "play",
                wf_out.join("hull.sdf.json").to_str().unwrap(),
                "--waves-dir",
                tow_snaps.to_str().unwrap(),
                "--fps",
                "120",
                "--loops",
                "2",
                "--id",
                "test_play",
            ])
            .output()
            .unwrap();
        // Shut down mock server cleanly
        if let Ok(mut s) = std::os::unix::net::UnixStream::connect(&sock_path) {
            let _ = s.write_all(b"{\"tool\":\"__stop__\",\"arguments\":{}}\n");
        }
        let _ = server.join();

        assert!(
            play_run.status.success(),
            "lamx view play failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&play_run.stdout),
            String::from_utf8_lossy(&play_run.stderr)
        );
        let play_json: serde_json::Value = serde_json::from_slice(&play_run.stdout).unwrap();
        assert_eq!(play_json["frames_in_sequence"].as_u64(), Some(2));
        assert_eq!(play_json["loops_completed"].as_u64(), Some(2));
        assert_eq!(play_json["total_frames_streamed"].as_u64(), Some(4));

        let tools = seen_tools.lock().unwrap();
        let open_calls: Vec<(bool, Option<(f64, f64)>)> = tools
            .iter()
            .filter(|(t, _, _)| t == "open_view_kernel")
            .map(|(_, cam, bz)| (*cam, *bz))
            .collect();
        // Frame 0 sets initial camera; subsequent 3 updates omit `camera` so orbit state is preserved!
        let cam_flags: Vec<bool> = open_calls.iter().map(|(c, _)| *c).collect();
        assert_eq!(cam_flags, vec![true, false, false, false]);
        // Frame 1 has shifted cg.z (+0.25) and pitch (+0.30 rad), so world raymarch boxMax.z must grow!
        let (_, zmax0) = open_calls[0].1.expect("frame 0 box_z");
        let (_, zmax1) = open_calls[1].1.expect("frame 1 box_z");
        assert!(
            zmax1 > zmax0 + 0.15,
            "expected rotated/heaved world boxMax.z to grow: frame0={zmax0}, frame1={zmax1}"
        );
        let write_calls = tools.iter().filter(|(t, _, _)| t == "write_buffer").count();
        assert_eq!(write_calls, 4);
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn hullwave_opt_seakeeping_grad_and_expanded_validate_e2e() {
    let bin = std::env::var("LAMX_BIN").expect("LAMX_BIN env var set by Bazel");
    let tmp = std::env::temp_dir().join(format!("lamx_opt_val_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Single-process workflow: hull.solve -> hullwave.opt (2-DOF + FD check) -> hullwave.seakeeping (@grad)
    let wf_path = tmp.join("opt_chain.workflow.toml");
    let wf_out = tmp.join("opt_out");
    fs::write(
        &wf_path,
        r#"
name = "e2e_grad_opt_chain"

[[step]]
op = "hull.solve"
id = "hull"
preset = "wigley"
length = 2.0
beam = 0.40
draft = 0.125
freeboard = 0.10
bake_direct_sdf = true
h_fine = 0.10
sdf = "base_hull"

[[step]]
op = "hullwave.opt"
id = "hw_opt"
brick = "$hull"
speed = 1.35
free_2dof = true
cells_per_len = 10
nz = 6
max_morph_m = 0.02
reg_weight = 10.0
max_iters = 4
check_fd = true
out = "hw_opt_hull"

[[step]]
op = "hullwave.seakeeping"
id = "hw_sk"
brick = "$hw_opt"
speed = 1.0
wave_amp_m = 0.02
wavelength_m = 2.5
cells_per_len = 6
nz = 5
steps = 3
avg_start_step = 1
dt = 0.02
with_grad = true
"#,
    )
    .unwrap();

    let run = Command::new(&bin)
        .args([
            "--json",
            "run",
            wf_path.to_str().unwrap(),
            "--out-dir",
            wf_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "grad opt workflow failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    let steps = parsed["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 3);
    assert!(
        steps[1]["result"]["report"]["fd_check"]["max_rel_err"]
            .as_f64()
            .unwrap()
            < 5.0e-3,
        "hullwave.opt FD check failed: {}",
        steps[1]["result"]
    );
    assert!(
        steps[2]["result"]["d_coarse_l2"].as_f64().unwrap() > 0.0,
        "hullwave.seakeeping @grad failed: {}",
        steps[2]["result"]
    );
    assert!(wf_out.join("hw_opt_hull.json").is_file());

    // 2. Verify `lamx validate list` includes the 3 newly ported fast suites
    let vlist = Command::new(&bin)
        .args(["--json", "validate", "list"])
        .output()
        .unwrap();
    assert!(vlist.status.success(), "{}", String::from_utf8_lossy(&vlist.stderr));
    let vlist_json: serde_json::Value = serde_json::from_slice(&vlist.stdout).unwrap();
    let ids: Vec<&str> = vlist_json["suites"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["id"].as_str())
        .collect();
    for expected in ["hull_cad", "prop_cad", "hullwave_grad"] {
        assert!(ids.contains(&expected), "missing {expected} in {ids:?}");
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn e2e_serve_html_sse_and_live_updates() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::process::Stdio;
    use std::time::Duration;

    struct ChildGuard(std::process::Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let bin = std::env::var("LAMX_BIN").expect("LAMX_BIN env var set by Bazel");
    let tmp = std::env::temp_dir().join(format!(
        "lamx_serve_e2e_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let _tmp_guard = TempDirGuard(tmp.clone());

    // 1. Create a tiny box SDF brick, a table artifact, a static PNG, and frame 0 of a sequence.
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let baker = lam_sdf::MeshSdfBaker::new(&rt).expect("sdf baker");
    let mesh = lam_artifacts::MeshArtifact::unit_box(2.4, 0.5, 0.34);
    let (brick, _) = baker
        .bake_mesh(
            &mesh,
            &lam_sdf::SdfBakeConfig {
                resolution: 28,
                sym_axis: 1,
                ..lam_sdf::SdfBakeConfig::default()
            },
        )
        .expect("bake hull");
    let brick_path = tmp.join("wigley.sdf");
    brick.write_laminate(&brick_path).expect("save brick");

    let table = lam_artifacts::TableArtifact {
        title: "Drag Polar".to_string(),
        columns: vec!["speed_mps".to_string(), "drag_n".to_string()],
        units: vec!["m/s".to_string(), "N".to_string()],
        rows: vec![vec![1.0, 4.2], vec![1.5, 9.8], vec![2.0, 18.5]],
        summary: std::collections::BTreeMap::from([("max_drag_n".to_string(), 18.5)]),
    };
    table.save_json(&tmp.join("drag.table.json")).unwrap();
    lam_artifacts::write_rgb_png(&tmp.join("preview.png"), 8, 8, &vec![64u8; 8 * 8 * 3]).unwrap();

    let make_frame_artifacts = |step: usize, phase: f64| {
        let (nx, ny, nz) = (12, 8, 8);
        let xs: Vec<f64> = (0..nx).map(|i| -2.5 + 5.0 * (i as f64) / ((nx - 1) as f64)).collect();
        let ys: Vec<f64> = (0..ny).map(|j| -1.0 + 2.0 * (j as f64) / ((ny - 1) as f64)).collect();
        let zs: Vec<f64> = (0..nz).map(|k| -0.6 + 1.2 * (k as f64) / ((nz - 1) as f64)).collect();
        let mut alpha = vec![0.0_f32; nx * ny * nz];
        let mut u_mag = vec![0.0_f32; nx * ny * nz];
        for ix in 0..nx {
            for iy in 0..ny {
                let eta = 0.05 * (xs[ix] * 1.2 + phase).sin();
                for iz in 0..nz {
                    let idx = ix * ny * nz + iy * nz + iz;
                    alpha[idx] = if zs[iz] < eta { 1.0 } else { 0.0 };
                    u_mag[idx] = (1.0 + 0.2 * (zs[iz] as f32).abs()).max(0.0);
                }
            }
        }
        let mut scalars = std::collections::BTreeMap::new();
        scalars.insert("alpha".to_string(), alpha);
        scalars.insert("u_mag".to_string(), u_mag);
        let vf = lam_artifacts::VolumeFieldArtifact {
            name: format!("step_{step:05}"),
            xs,
            ys,
            zs,
            scalars,
            vectors: std::collections::BTreeMap::new(),
        };
        let wf = vf.extract_wave_field(0.0, false).expect("extract wave");
        let base = tmp.join(format!("step_{step:05}"));
        vf.write_laminate(&base).expect("write field");
        wf.write_laminate(&base).expect("write wave");
    };

    make_frame_artifacts(1, 0.0);
    let seq1 = serde_json::json!({
        "version": 1,
        "frames": [{
            "step": 1, "t_s": 0.1, "z_ref": 0.0,
            "cg": [0.0, 0.0, 0.01], "pitch_rad": 0.01,
            "field_json": "step_00001.field.json",
            "wave_json": "step_00001.wave.json"
        }]
    });
    fs::write(tmp.join("sequence.json"), serde_json::to_string_pretty(&seq1).unwrap()).unwrap();

    // 2. Spawn `lamx --json serve` on an ephemeral loopback port.
    let mut child_guard = ChildGuard(
        Command::new(&bin)
            .args([
                "--backend",
                "cpu",
                "--json",
                "serve",
                tmp.to_str().unwrap(),
                "--bind",
                "127.0.0.1:0",
                "--poll-ms",
                "100",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn lamx serve"),
    );

    let mut stdout_reader = BufReader::new(child_guard.0.stdout.take().unwrap());
    let mut first_line = String::new();
    stdout_reader
        .read_line(&mut first_line)
        .expect("read startup json line");
    let boot: serde_json::Value =
        serde_json::from_str(&first_line).expect("parse startup json");
    let addr = boot["bind"].as_str().expect("bind addr").to_string();

    let http_get = |path: &str| -> (u16, String, Vec<u8>) {
        let mut s = TcpStream::connect(&addr).expect("connect http");
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        write!(s, "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
        s.flush().unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        let split = buf.windows(4).position(|w| w == b"\r\n\r\n").expect("http header sep");
        let hdr = String::from_utf8_lossy(&buf[..split]).into_owned();
        let status: u16 = hdr
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, hdr, buf[split + 4..].to_vec())
    };

    // 3. Verify HTML, state, 3D SDF JPEG/PNG, 2D slice, wave map, table, raw image, and traversal rejection.
    let (st, hdr, body) = http_get("/");
    assert_eq!(st, 200);
    assert!(hdr.contains("text/html"));
    let html_str = String::from_utf8_lossy(&body);
    assert!(html_str.contains("EventSource('/events')"));
    assert!(html_str.contains("/static/raymarch_gl.js"));

    // Verify embedded WebGL2 JS modules are served cleanly.
    for js_route in [
        "/static/shaders.js",
        "/static/sdf_brick.js",
        "/static/raymarch_gl.js",
        "/static/trace_6dof.js",
    ] {
        let (st, hdr, body) = http_get(js_route);
        assert_eq!(st, 200, "route {js_route} failed");
        assert!(hdr.contains("application/javascript"), "{js_route} hdr: {hdr}");
        assert!(body.len() > 200, "{js_route} unexpectedly empty");
    }

    // Verify raw GPU binary brick & wave streaming endpoints for native WebGL2 client raymarching.
    let (st, hdr, body) = http_get("/raw/brick/meta");
    assert_eq!(st, 200);
    assert!(hdr.contains("application/json"));
    let bmeta: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(bmeta["formatVersion"], serde_json::json!(2));

    for part in ["blocks", "pool", "coarse"] {
        let (st, hdr, body) = http_get(&format!("/raw/brick/bin?part={part}"));
        assert_eq!(st, 200, "raw brick part {part} failed");
        assert!(hdr.contains("application/octet-stream"));
        assert!(!body.is_empty() && body.len() % 4 == 0);
    }
    let (st, _, _) = http_get("/raw/brick/bin?part=invalid_part");
    assert_eq!(st, 400);

    let (st, hdr, body) = http_get("/raw/wave?frame=0");
    assert_eq!(st, 200);
    assert!(hdr.contains("application/octet-stream"));
    assert!(hdr.contains("X-Lamx-Wave-Nx: 12"));
    assert!(hdr.contains("X-Lamx-Wave-Ny: 8"));
    assert_eq!(body.len(), 12 * 8 * 4);

    // Invalid non-numeric `?frame=abc` on `/raw/wave` must return 404 rather than falling back.
    let (st, _, _) = http_get("/raw/wave?frame=abc");
    assert_eq!(st, 404);

    // HEAD `/raw/brick/bin?part=pool` must return 200 with Content-Length and empty body.
    {
        let (_, _, pool_body) = http_get("/raw/brick/bin?part=pool");
        let mut s = TcpStream::connect(&addr).expect("connect head brick pool");
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        write!(
            s,
            "HEAD /raw/brick/bin?part=pool HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        s.flush().unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        let split = buf.windows(4).position(|w| w == b"\r\n\r\n").expect("head sep");
        let hdr = String::from_utf8_lossy(&buf[..split]);
        assert!(hdr.starts_with("HTTP/1.1 200 OK"), "HEAD brick bin hdr: {hdr}");
        assert!(
            hdr.contains(&format!("Content-Length: {}", pool_body.len())),
            "HEAD Content-Length mismatch: {hdr}"
        );
        assert!(buf[split + 4..].is_empty(), "HEAD response must have empty body");
    }

    // Format-v2 brick using `activeBlockCount` alias (plain `.json` + sibling `.bin` files)
    // and symlink-escape rejection for sibling `.bin` files inside the watched directory.
    {
        let v2_base = tmp.join("alt_v2");
        brick.write_laminate(&v2_base).expect("write v2 alt brick");
        let alt_json_path = tmp.join("alt_v2.json");
        let alt_raw = fs::read_to_string(&alt_json_path).unwrap();
        let alt_aliased = alt_raw.replace("\"active_blocks\"", "\"activeBlockCount\"");
        fs::write(&alt_json_path, alt_aliased).unwrap();

        #[cfg(unix)]
        {
            let outside_secret = tmp.with_file_name(format!(
                "{}_outside_secret.bin",
                tmp.file_name().unwrap().to_string_lossy()
            ));
            fs::write(&outside_secret, b"TOP_SECRET_OUTSIDE_DATA_12345678").unwrap();
            // Regular `.sdf.json` with symlinked `.pool.bin` pointing outside watched dir.
            let evil_brick = tmp.join("evil.sdf");
            brick.write_laminate(&evil_brick).unwrap();
            let evil_pool = tmp.join("evil.sdf.pool.bin");
            fs::remove_file(&evil_pool).unwrap();
            std::os::unix::fs::symlink(&outside_secret, &evil_pool).unwrap();

            // Regular `.wave.json` with symlinked `.wave.bin` pointing outside watched dir.
            let evil_wave_bin = tmp.join("evil.wave.bin");
            std::os::unix::fs::symlink(&outside_secret, &evil_wave_bin).unwrap();
            fs::write(
                tmp.join("evil.wave.json"),
                serde_json::json!({
                    "format": "laminate_wave_field_v1",
                    "name": "evil",
                    "nx": 2,
                    "ny": 4,
                    "origin": [0.0, 0.0],
                    "spacing": [0.1, 0.1],
                    "sym_y": false,
                    "min_eta": 0.0,
                    "max_eta": 0.0,
                    "max_abs_eta": 0.0,
                    "eta_file": "evil.wave.bin"
                })
                .to_string(),
            )
            .unwrap();

            // Poll until watcher picks up `alt_v2.json` and `evil.wave.json`.
            let mut found_alt = false;
            for _ in 0..30 {
                let (st, _, body) = http_get("/api/state");
                if st == 200 {
                    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    if v["bricks"]
                        .as_array()
                        .is_some_and(|arr| arr.iter().any(|x| x == "alt_v2.json"))
                    {
                        found_alt = true;
                        break;
                    }
                }
                std::thread::sleep(Duration::from_millis(80));
            }
            assert!(found_alt, "expected watcher to discover Format-v2 alt_v2.json");

            let (st, _, alt_meta_body) = http_get("/raw/brick/meta?name=alt_v2.json");
            assert_eq!(st, 200);
            let alt_meta: serde_json::Value = serde_json::from_slice(&alt_meta_body).unwrap();
            assert_eq!(alt_meta["formatVersion"], serde_json::json!(2));

            let (st, _, leaked) = http_get("/raw/brick/bin?name=evil.sdf.json&part=pool");
            assert_eq!(st, 404, "symlinked .pool.bin must be rejected with 404");
            assert!(
                !String::from_utf8_lossy(&leaked).contains("TOP_SECRET"),
                "symlink target leaked via /raw/brick/bin"
            );

            let (st, _, leaked_w) = http_get("/raw/wave?source=evil.wave.json");
            assert_eq!(st, 404, "symlinked .wave.bin must be rejected with 404");
            assert!(
                !String::from_utf8_lossy(&leaked_w).contains("TOP_SECRET"),
                "symlink target leaked via /raw/wave"
            );

            let _ = fs::remove_file(&outside_secret);
        }
    }

    let (st, _, body) = http_get("/api/state");
    assert_eq!(st, 200);
    let state: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(state["has_brick"], serde_json::json!(true));
    assert_eq!(state["frames"].as_array().unwrap().len(), 1);
    assert_eq!(state["tables"].as_array().unwrap().len(), 1);
    assert_eq!(state["images"].as_array().unwrap().len(), 1);

    // 3D SDF rendering is WebGL2-only (server-side /render/sdf removed).
    let (st, _, _) = http_get("/render/sdf?w=192&h=128");
    assert_eq!(st, 404);

    let (st, hdr, body) = http_get("/render/slice?field=alpha&axis=y&w=240");
    assert_eq!(st, 200);
    assert!(hdr.contains("image/jpeg"));
    assert!(hdr.contains("X-Lamx-Field: alpha"));
    assert!(hdr.contains("X-Lamx-Min:"));
    assert_eq!(&body[..2], &[0xFF, 0xD8]);

    let (st, hdr, body) = http_get("/render/wave?w=240");
    assert_eq!(st, 200);
    assert!(hdr.contains("image/jpeg"));
    assert_eq!(&body[..2], &[0xFF, 0xD8]);

    let (st, _, body) = http_get("/api/table?name=drag.table.json");
    assert_eq!(st, 200);
    let tbl: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(tbl["rows"].as_array().unwrap().len(), 3);

    let (st, hdr, body) = http_get("/raw/image?name=preview.png");
    assert_eq!(st, 200);
    assert!(hdr.contains("image/png"));
    assert_eq!(&body[..8], b"\x89PNG\r\n\x1a\n");

    // Path traversal must be rejected via allowlist lookup.
    let (st, _, _) = http_get("/raw/image?name=../../etc/passwd");
    assert_eq!(st, 404);

    // HEAD /events must return headers promptly without streaming an infinite body.
    {
        let mut s = TcpStream::connect(&addr).expect("connect head events");
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        write!(s, "HEAD /events HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
        s.flush().unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        let resp = String::from_utf8_lossy(&buf);
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "HEAD /events resp: {resp}");
    }

    // Oversized HTTP header must be rejected with 431 without unbounded allocation.
    {
        let mut s = TcpStream::connect(&addr).expect("connect oversized");
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let big = "A".repeat(20 * 1024);
        let _ = write!(s, "GET /{big} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let _ = s.flush();
        let mut buf = Vec::new();
        let _ = s.read_to_end(&mut buf);
        let resp = String::from_utf8_lossy(&buf);
        assert!(resp.starts_with("HTTP/1.1 431"), "oversized header resp: {resp}");
    }

    // 4. Verify live SSE pushes a new state when frame 2 lands on disk.
    let mut sse = TcpStream::connect(&addr).expect("connect sse");
    sse.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    write!(sse, "GET /events HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
    sse.flush().unwrap();
    let mut sse_reader = BufReader::new(sse);
    let read_sse_state = |r: &mut BufReader<TcpStream>| -> serde_json::Value {
        loop {
            let mut line = String::new();
            let n = r.read_line(&mut line).expect("read sse line");
            assert!(n > 0, "unexpected EOF on SSE stream");
            if let Some(rest) = line.strip_prefix("data: ") {
                return serde_json::from_str(rest.trim()).expect("parse sse json");
            }
        }
    };
    let s1 = read_sse_state(&mut sse_reader);
    assert_eq!(s1["frames"].as_array().unwrap().len(), 1);

    make_frame_artifacts(2, 1.0);
    let seq2 = serde_json::json!({
        "version": 1,
        "frames": [
            {
                "step": 1, "t_s": 0.1, "z_ref": 0.0,
                "cg": [0.0, 0.0, 0.01], "pitch_rad": 0.01,
                "field_json": "step_00001.field.json",
                "wave_json": "step_00001.wave.json"
            },
            {
                "step": 2, "t_s": 0.2, "z_ref": 0.0,
                "cg": [0.0, 0.0, 0.025], "pitch_rad": 0.03,
                "field_json": "step_00002.field.json",
                "wave_json": "step_00002.wave.json"
            }
        ]
    });
    fs::write(tmp.join(".sequence.json.tmp"), serde_json::to_string_pretty(&seq2).unwrap()).unwrap();
    fs::rename(tmp.join(".sequence.json.tmp"), tmp.join("sequence.json")).unwrap();

    let s2 = read_sse_state(&mut sse_reader);
    assert_eq!(s2["frames"].as_array().unwrap().len(), 2);
    assert!(s2["pose_history"].is_object());

    // 5. Also verify `lamx guide serve` prints the guide cleanly.
    let guide_out = Command::new(&bin).args(["guide", "serve"]).output().unwrap();
    assert!(guide_out.status.success());
    assert!(String::from_utf8_lossy(&guide_out.stdout).contains("--tailscale"));

    // 6. Verify bare IPv6 `--bind ::1 --port 0` parses cleanly without failing on colons.
    let mut v6_guard = ChildGuard(
        Command::new(&bin)
            .args([
                "--backend",
                "cpu",
                "--json",
                "serve",
                tmp.to_str().unwrap(),
                "--bind",
                "::1",
                "--port",
                "0",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn ipv6 serve"),
    );
    let mut v6_out = BufReader::new(v6_guard.0.stdout.take().unwrap());
    let mut v6_line = String::new();
    let _ = v6_out.read_line(&mut v6_line);
    if !v6_line.is_empty() {
        let v6_boot: serde_json::Value = serde_json::from_str(&v6_line).expect("parse ipv6 boot");
        assert!(
            v6_boot["bind"].as_str().unwrap_or("").starts_with("[::1]:"),
            "unexpected ipv6 bind: {v6_boot}"
        );
    } else {
        // Only acceptable failure on hosts without IPv6 loopback is OS bind failure, never arg parse error.
        let mut err_buf = String::new();
        let _ = v6_guard.0.stderr.take().unwrap().read_to_string(&mut err_buf);
        assert!(
            !err_buf.contains("invalid `--bind`"),
            "bare IPv6 address failed parsing: {err_buf}"
        );
    }
    drop(v6_guard);
    drop(child_guard);
}

#[test]
fn e2e_serve_v2_compare_adjoint_telemetry_and_inprocess_live() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::process::Stdio;
    use std::time::Duration;

    struct ChildGuard(std::process::Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let bin = std::env::var("LAMX_BIN").expect("LAMX_BIN env var set by Bazel");
    let tmp = std::env::temp_dir().join(format!(
        "lamx_serve_v2_e2e_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let _tmp_guard = TempDirGuard(tmp.clone());

    let http_get = |addr: &str, path: &str| -> (u16, String, Vec<u8>) {
        let mut s = TcpStream::connect(addr).expect("connect http");
        s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
        write!(
            s,
            "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        s.flush().unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        let split = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("http header sep");
        let hdr = String::from_utf8_lossy(&buf[..split]).into_owned();
        let status: u16 = hdr
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (status, hdr, buf[split + 4..].to_vec())
    };

    // 1. Bake two bricks + standalone adjoint JSON + force telemetry manifest for standalone Compare & Adjoint.
    let rt = Runtime::new(Backend::Cpu).expect("cpu runtime");
    let baker = lam_sdf::MeshSdfBaker::new(&rt).expect("sdf baker");
    let (brick_a, _) = baker
        .bake_mesh(
            &lam_artifacts::MeshArtifact::unit_box(2.0, 0.44, 0.28),
            &lam_sdf::SdfBakeConfig {
                resolution: 24,
                sym_axis: 1,
                ..lam_sdf::SdfBakeConfig::default()
            },
        )
        .expect("bake brick A");
    let (brick_b, _) = baker
        .bake_mesh(
            &lam_artifacts::MeshArtifact::unit_box(2.0, 0.56, 0.28),
            &lam_sdf::SdfBakeConfig {
                resolution: 20,
                sym_axis: 1,
                ..lam_sdf::SdfBakeConfig::default()
            },
        )
        .expect("bake brick B");
    let path_a = tmp.join("baseline.sdf");
    let path_b = tmp.join("optimized.sdf");
    brick_a.write_laminate(&path_a).unwrap();
    brick_b.write_laminate(&path_b).unwrap();

    let adj_path = tmp.join("grad.adjoint.json");
    let d_pool: Vec<f32> = (0..brick_a.pool.len())
        .map(|i| if i % 2 == 0 { 0.35 } else { -0.15 })
        .collect();
    let d_coarse: Vec<f32> = (0..brick_a.coarse.len())
        .map(|i| if i % 3 == 0 { 0.25 } else { -0.10 })
        .collect();
    let adj_json = serde_json::json!({
        "d_pool": d_pool,
        "d_coarse": d_coarse,
    });
    fs::write(&adj_path, serde_json::to_string(&adj_json).unwrap()).unwrap();

    let seq_dir = tmp.join("snaps");
    fs::create_dir_all(&seq_dir).unwrap();
    let seq = serde_json::json!({
        "version": 1,
        "frames": [
            {"step": 1, "t_s": 0.1, "z_ref": 0.0, "cg": [0.0, 0.0, 0.01], "pitch_rad": 0.01, "fx_n": 12.5, "fz_n": 240.0, "my_nm": 1.2, "max_co": 0.05},
            {"step": 2, "t_s": 0.2, "z_ref": 0.0, "cg": [0.0, 0.0, -0.02], "pitch_rad": -0.02, "fx_n": 18.2, "fz_n": 255.0, "my_nm": -0.8, "max_co": 0.06}
        ]
    });
    fs::write(seq_dir.join("sequence.json"), serde_json::to_string_pretty(&seq).unwrap()).unwrap();

    let mut srv = ChildGuard(
        Command::new(&bin)
            .args([
                "--backend",
                "cpu",
                "--json",
                "serve",
                seq_dir.to_str().unwrap(),
                "--brick",
                path_a.to_str().unwrap(),
                "--compare",
                path_b.to_str().unwrap(),
                "--adjoint",
                adj_path.to_str().unwrap(),
                "--bind",
                "127.0.0.1:0",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn standalone compare serve"),
    );
    let mut srv_out = BufReader::new(srv.0.stdout.take().unwrap());
    let mut boot_line = String::new();
    srv_out.read_line(&mut boot_line).unwrap();
    let boot: serde_json::Value = serde_json::from_str(&boot_line).unwrap();
    let addr = boot["bind"].as_str().unwrap().to_string();

    let (st, _, body) = http_get(&addr, "/api/state");
    assert_eq!(st, 200);
    let state: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(state["bricks"].as_array().unwrap().len(), 2);
    assert_eq!(state["has_adjoint"], serde_json::json!(true));
    assert_eq!(
        state["adjoint_bricks"],
        serde_json::json!(["baseline.sdf.json"]),
        "adjoint_bricks should only list bricks matching adjoint buffer dimensions"
    );
    assert_eq!(state["telemetry_history"]["has_forces"], serde_json::json!(true));
    assert_eq!(state["telemetry_history"]["fx_n"][0], serde_json::json!(12.5));

    // Unknown brick must return 404 rather than silently falling back; /render/sdf is removed.
    let (st, _, _) = http_get(&addr, "/render/sdf?brick=baseline.sdf.json&w=160&h=100");
    assert_eq!(st, 404);
    let (st, _, _) = http_get(&addr, "/raw/brick/meta?name=does_not_exist.sdf.json");
    assert_eq!(st, 404);

    // Raw binary brick & adjoint endpoints for native WebGL2 compare + adjoint heatmap.
    let (st, _, body) = http_get(&addr, "/raw/brick/meta?name=baseline.sdf.json");
    assert_eq!(st, 200);
    let bm: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(bm["hasAdjoint"], serde_json::json!(true));
    assert!(bm["adjointRefMag"].as_f64().unwrap_or(0.0) > 0.0);

    // Mismatched brick B must report hasAdjoint=false and 404 on d_pool/d_coarse.
    let (st, _, body_b) = http_get(&addr, "/raw/brick/meta?name=optimized.sdf.json");
    assert_eq!(st, 200);
    let bm_b: serde_json::Value = serde_json::from_slice(&body_b).unwrap();
    assert_eq!(bm_b["hasAdjoint"], serde_json::json!(false));
    let (st, _, _) = http_get(&addr, "/raw/brick/bin?name=optimized.sdf.json&part=d_pool");
    assert_eq!(st, 404);
    let (st, _, _) = http_get(&addr, "/raw/brick/bin?name=optimized.sdf.json&part=d_coarse");
    assert_eq!(st, 404);

    let (st, _, pool_a) = http_get(&addr, "/raw/brick/bin?name=baseline.sdf.json&part=pool");
    assert_eq!(st, 200);
    let (st, _, pool_b) = http_get(&addr, "/raw/brick/bin?name=optimized.sdf.json&part=pool");
    assert_eq!(st, 200);
    assert_ne!(pool_a, pool_b, "compare bricks should stream distinct binary pools");

    let (st, _, dp_bytes) = http_get(&addr, "/raw/brick/bin?name=baseline.sdf.json&part=d_pool");
    assert_eq!(st, 200);
    assert_eq!(dp_bytes.len(), d_pool.len() * 4);
    let (st, _, dc_bytes) = http_get(&addr, "/raw/brick/bin?name=baseline.sdf.json&part=d_coarse");
    assert_eq!(st, 200);
    assert_eq!(dc_bytes.len(), d_coarse.len() * 4);

    // Verify 6DOF quat/roll/yaw metadata is present on sequence frames.
    assert_eq!(state["frames"][0]["quat"].as_array().unwrap().len(), 4);

    drop(srv);

    // 2. In-process `--serve` on `lamx seakeeping tank` (zero disk snapshots, live in-memory brick + frames + forces).
    let mut live_tank = ChildGuard(
        Command::new(&bin)
            .args([
                "--backend",
                "cpu",
                "--json",
                "seakeeping",
                "tank",
                "--brick",
                path_a.to_str().unwrap(),
                "--dx",
                "0.25",
                "--steps",
                "4",
                "--frame-every",
                "2",
                "--serve",
                "--serve-port",
                "0",
                "--serve-hold",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn live seakeeping tank"),
    );

    let mut stderr_reader = BufReader::new(live_tank.0.stderr.take().unwrap());
    let mut live_line = String::new();
    stderr_reader.read_line(&mut live_line).expect("read live_serve json on stderr");
    let live_info: serde_json::Value =
        serde_json::from_str(&live_line).expect("parse live_serve stderr json");
    let live_addr = live_info["live_serve_bind"].as_str().unwrap().to_string();

    // Poll `/api/state` until the 4-step run marks itself complete while held open.
    let mut final_state = serde_json::Value::Null;
    for _ in 0..80 {
        if let Ok(Some(exit_st)) = live_tank.0.try_wait() {
            panic!("live_tank exited prematurely with {exit_st}");
        }
        let (st, _, body) = http_get(&live_addr, "/api/state");
        assert_eq!(st, 200);
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        if v["run_status"]["status"] == serde_json::json!("complete") {
            final_state = v;
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(
        final_state["run_status"]["status"],
        serde_json::json!("complete"),
        "expected live seakeeping tank to complete: {final_state}"
    );
    assert!(
        final_state["frames"].as_array().unwrap().len() >= 2,
        "expected in-memory streamed frames"
    );
    assert_eq!(
        final_state["telemetry_history"]["has_forces"],
        serde_json::json!(true)
    );
    let (st, hdr, slice_jpg) = http_get(&live_addr, "/render/slice?field=alpha&axis=y&w=200");
    assert_eq!(st, 200);
    assert!(hdr.contains("image/jpeg"));
    assert_eq!(&slice_jpg[..2], &[0xFF, 0xD8]);

    let (st, hdr, wave_jpg) = http_get(&live_addr, "/render/wave?w=200");
    assert_eq!(st, 200);
    assert!(hdr.contains("image/jpeg"));
    assert_eq!(&wave_jpg[..2], &[0xFF, 0xD8]);

    // Live in-memory `--serve` must also stream raw binary brick & wave grids for native WebGL2 playback.
    let (st, hdr, live_bmeta_body) = http_get(&live_addr, "/raw/brick/meta");
    assert_eq!(st, 200);
    assert!(hdr.contains("application/json"));
    let live_bmeta: serde_json::Value = serde_json::from_slice(&live_bmeta_body).unwrap();
    assert_eq!(live_bmeta["formatVersion"], serde_json::json!(2));

    for part in ["blocks", "pool", "coarse"] {
        let (st, hdr, live_part) = http_get(&live_addr, &format!("/raw/brick/bin?part={part}"));
        assert_eq!(st, 200, "live in-memory raw brick part {part} failed");
        assert!(hdr.contains("application/octet-stream"));
        assert!(!live_part.is_empty() && live_part.len() % 4 == 0);
    }

    let (st, hdr, raw_wave) = http_get(&live_addr, "/raw/wave?frame=0");
    assert_eq!(st, 200);
    assert!(hdr.contains("application/octet-stream"));
    assert!(hdr.contains("X-Lamx-Wave-Nx:"));
    assert!(!raw_wave.is_empty() && raw_wave.len() % 4 == 0);

    drop(live_tank);
}

#[test]
fn all_example_workflows_pass_dry_run() {
    let bin = std::env::var("LAMX_BIN").expect("LAMX_BIN env var set by Bazel");
    let examples_dir = std::path::Path::new("crates/lamx/examples");
    let mut workflows: Vec<std::path::PathBuf> = fs::read_dir(examples_dir)
        .expect("read crates/lamx/examples")
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("toml"))
        .collect();
    workflows.sort();
    assert!(
        workflows.len() >= 4,
        "expected >= 4 example workflows, found {workflows:?}"
    );
    for wf in workflows {
        let out = Command::new(&bin)
            .args(["run", wf.to_str().unwrap(), "--dry-run"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "example workflow {} failed --dry-run:\nstdout: {}\nstderr: {}",
            wf.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn generic_sweep_and_prop_eval_workflow_e2e() {
    let bin = std::env::var("LAMX_BIN").expect("LAMX_BIN env var set by Bazel");
    let tmp = std::env::temp_dir().join(format!("lamx_sweep_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // 1. Verify `lamx schema workflow --op sweep` and `--op prop.eval`
    for op_name in ["sweep", "prop.eval"] {
        let out = Command::new(&bin)
            .args(["schema", "workflow", "--op", op_name])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "schema --op {op_name} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["op"], op_name);
    }

    // 2. Verify invalid sweep specs fail `--dry-run` cleanly (bad $ref, empty over, nested sweep)
    let bad_cases = [
        (
            "bad_ref",
            r#"
[[step]]
op = "sweep"
[step.over]
heel_deg = [0.0, 10.0]
[step.run]
op = "hydro.eval"
mesh = "$missing_hull"
"#,
            "missing_hull",
        ),
        (
            "empty_over",
            r#"
[[step]]
op = "sweep"
[step.over]
[step.run]
op = "foil.eval"
"#,
            "at least one parameter axis",
        ),
        (
            "nested_sweep",
            r#"
[[step]]
op = "sweep"
[step.over]
x = [1.0]
[step.run]
op = "sweep"
"#,
            "nested",
        ),
        (
            "bad_point_1",
            r#"
[[step]]
op = "sweep"
[step.over]
twist_deg = [1.0, "not_a_number"]
[step.run]
op = "foil.eval"
"#,
            "point #1",
        ),
        (
            "disallowed_inner_out",
            r#"
[[step]]
op = "sweep"
[step.over]
j_adv = [0.6, 0.8]
[step.run]
op = "prop.eval"
preset = "vp1304"
out = "overwrite.prop.json"
"#,
            "cannot set file output",
        ),
    ];
    for (name, toml_src, needle) in bad_cases {
        let p = tmp.join(format!("{name}.toml"));
        fs::write(&p, toml_src).unwrap();
        let out = Command::new(&bin)
            .args(["run", p.to_str().unwrap(), "--dry-run"])
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected {name} to fail --dry-run");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains(needle),
            "expected `{needle}` in stderr for {name}, got: {err}"
        );
    }

    // 3. Run the end-to-end parameter_sweep.workflow.toml (1D range hydro.eval, 2D Cartesian foil.eval, 1D range prop.eval)
    let val_list = Command::new(&bin)
        .args(["--json", "validate", "list"])
        .output()
        .unwrap();
    assert!(val_list.status.success());
    let val_json: serde_json::Value = serde_json::from_slice(&val_list.stdout).unwrap();
    assert!(
        val_json["suites"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["id"] == "dambreak"),
        "expected `dambreak` suite in `lamx validate list`"
    );

    let out = Command::new(&bin)
        .args([
            "--json",
            "--backend",
            "cpu",
            "run",
            "crates/lamx/examples/parameter_sweep.workflow.toml",
            "--out-dir",
            tmp.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "parameter_sweep workflow failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let steps = report["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 4);

    // Step 1: hydro.eval range sweep (4 heel angles)
    assert_eq!(steps[1]["op"], "sweep");
    assert_eq!(steps[1]["result"]["inner_op"], "hydro.eval");
    assert_eq!(steps[1]["result"]["n_points"], 4);
    assert!(tmp.join("heel_sweep.csv").is_file());

    // Step 2: foil.eval 2D Cartesian sweep (2 depths x 3 twists = 6 points)
    assert_eq!(steps[2]["op"], "sweep");
    assert_eq!(steps[2]["result"]["inner_op"], "foil.eval");
    assert_eq!(steps[2]["result"]["n_points"], 6);
    assert!(tmp.join("foil_grid.csv").is_file());

    // Step 3: prop.eval range sweep (4 advance ratios)
    assert_eq!(steps[3]["op"], "sweep");
    assert_eq!(steps[3]["result"]["inner_op"], "prop.eval");
    assert_eq!(steps[3]["result"]["n_points"], 4);
    let prop_csv = fs::read_to_string(tmp.join("prop_j.csv")).unwrap();
    assert!(prop_csv.lines().next().unwrap().contains("j_adv"));
    assert!(prop_csv.lines().next().unwrap().contains("kt"));
    assert!(prop_csv.lines().next().unwrap().contains("diam_m"));
    assert_eq!(prop_csv.lines().count(), 5); // header + 4 rows

    // 4. Sweeping foil.eval across alpha_deg including 0.0 produces a unified schema & loadable TableArtifact
    let foil_alpha_wf = tmp.join("foil_alpha.workflow.toml");
    fs::write(
        &foil_alpha_wf,
        r#"
name = "foil_alpha_sweep_test"
[[step]]
op = "sweep"
id = "alpha_polar"
out = "foil_alpha.table.json"
[step.over]
alpha_deg = [-2.0, 0.0, 2.0, 4.0]
[step.run]
op = "foil.eval"
span = 1.4
chord = 0.18
u_inf = 6.0
"#,
    )
    .unwrap();
    let fa_out = Command::new(&bin)
        .args([
            "--json",
            "--backend",
            "cpu",
            "run",
            foil_alpha_wf.to_str().unwrap(),
            "--out-dir",
            tmp.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        fa_out.status.success(),
        "foil alpha sweep failed:\n{}",
        String::from_utf8_lossy(&fa_out.stderr)
    );
    let fa_tbl = lam_artifacts::TableArtifact::load_json(&tmp.join("foil_alpha.table.json")).unwrap();
    assert_eq!(fa_tbl.rows.len(), 4);
    let (_, cls) = fa_tbl.column_values("cl").expect("unified cl column");
    assert!(cls.iter().all(|v| v.is_finite()), "expected finite cl across alpha=0: {cls:?}");

    // 5. TableArtifact with NaN cells round-trips cleanly through JSON null <-> NaN
    let nan_tbl = lam_artifacts::TableArtifact {
        title: "heterogeneous".to_string(),
        columns: vec!["x".into(), "y".into()],
        units: vec![],
        rows: vec![vec![1.0, f64::NAN], vec![2.0, 3.5]],
        summary: std::collections::BTreeMap::new(),
    };
    let nan_path = tmp.join("nan_roundtrip.table.json");
    nan_tbl.save_json(&nan_path).unwrap();
    let loaded_nan = lam_artifacts::TableArtifact::load_json(&nan_path).unwrap();
    assert!(loaded_nan.rows[0][1].is_nan());
    assert_eq!(loaded_nan.rows[1][1], 3.5);
}
