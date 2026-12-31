use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use lam_devtools::parse::{
    extract_grad_kernel_defs, extract_kernel_defs, extract_lam_imports, parse_calls,
    strip_lam_comments,
};
use lam_devtools::tar_util::{
    TarEntry, decode_tar, encode_tar, parse_pax_records, read_tar_gz, write_tar_gz,
};
use serde_json::{Value, json};

fn fresh_tmp(prefix: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), stamp));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn lam_parser_extracts_imports_kernels_and_grad() {
    let src = r#"
        // import fake.comment.*
        /* kernel def commented_out[N](x: F64) -> F64 { x } */
        import stdlib.math.*
        import lam_hydro.common.helper
        kernel def regular_k[N](x: F64) -> F64 { x }
        @grad(mode = "vjp") @fast kernel def grad_k[N](x: F64) -> F64 { x }
    "#;
    let clean = strip_lam_comments(src);
    let imports = extract_lam_imports(&clean);
    assert!(imports.contains(&("stdlib".to_string(), "math".to_string())));
    assert!(imports.contains(&("lam_hydro".to_string(), "common".to_string())));
    assert_eq!(imports.len(), 2);
    assert_eq!(extract_kernel_defs(&clean), vec!["regular_k", "grad_k"]);
    assert_eq!(extract_grad_kernel_defs(&clean), vec!["grad_k"]);
}

#[test]
fn tar_roundtrip_handles_long_pax_paths_and_rejects_symlinks() {
    let tmp = fresh_tmp("lam_tar_test");
    let long_path = format!("share/lamx/validation/{}/deep_file.json", "a".repeat(260));
    let entries = vec![
        TarEntry {
            path: "bin/lamx".to_string(),
            mode: 0o755,
            data: b"binary-content".to_vec(),
        },
        TarEntry {
            path: long_path.clone(),
            mode: 0o644,
            data: b"{\"ok\":true}\n".to_vec(),
        },
    ];
    let gz1 = tmp.join("a.tar.gz");
    let gz2 = tmp.join("b.tar.gz");
    write_tar_gz(&gz1, &entries).unwrap();
    write_tar_gz(&gz2, &entries).unwrap();
    // Deterministic gzip output
    assert_eq!(fs::read(&gz1).unwrap(), fs::read(&gz2).unwrap());

    let decoded = read_tar_gz(&gz1).unwrap();
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].path, "bin/lamx");
    assert_eq!(decoded[0].data, b"binary-content");
    assert_eq!(decoded[1].path, long_path);
    assert_eq!(decoded[1].data, b"{\"ok\":true}\n");

    // Craft a tar header with a symlink typeflag ('2') and verify decode_tar rejects it.
    let mut raw = encode_tar(&entries[..1]).unwrap();
    raw[156] = b'2';
    // Recompute header checksum
    raw[148..156].fill(b' ');
    let csum: u32 = raw[..512].iter().map(|&b| b as u32).sum();
    let cs = format!("{csum:06o}\0 ");
    raw[148..156].copy_from_slice(cs.as_bytes());
    let err = decode_tar(&raw).unwrap_err();
    assert!(err.contains("Unsupported link entry"), "unexpected err: {err}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn pack_trace_preserves_6dof_pivot_and_rejects_mixed_waves() {
    let bin = std::env::var("PACK_TRACE_BIN").expect("PACK_TRACE_BIN");
    let tmp = fresh_tmp("lam_pack_trace_test");

    let make_wave = |stem: &str, val: f32| {
        let bin_name = format!("{stem}.wave.bin");
        let mut bytes = Vec::with_capacity(4 * 3 * 4);
        for _ in 0..(4 * 3) {
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        fs::write(tmp.join(&bin_name), &bytes).unwrap();
        fs::write(
            tmp.join(format!("{stem}.wave.json")),
            json!({
                "nx": 4, "ny": 3, "origin": [-1.0, 0.0], "spacing": [0.5, 0.5], "sym_y": true,
                "min_eta": val, "max_eta": val, "max_abs_eta": val.abs(), "eta_file": bin_name
            })
            .to_string(),
        )
        .unwrap();
    };
    make_wave("step_00001", 0.05);
    make_wave("step_00002", -0.04);

    fs::write(
        tmp.join("sequence.json"),
        json!({
            "version": 1,
            "frames": [
                {
                    "step": 1, "t_s": 0.0, "cg": [0.1, 0.0, 0.02], "pivot": [0.05, 0.0, -0.03],
                    "quat": [1, 0, 0, 0], "demihull_offset": 0.45, "wave_json": "step_00001.wave.json"
                },
                {
                    "step": 2, "t_s": 0.1, "cg": [0.2, 0.0, -0.01], "pivot": [0.05, 0.0, -0.03],
                    "quat": [1, 0, 0, 0], "demihull_offset": 0.45, "wave_json": "step_00002.wave.json"
                }
            ]
        })
        .to_string(),
    )
    .unwrap();

    let out_base = tmp.join("packed");
    let res = Command::new(&bin)
        .args([tmp.to_str().unwrap(), "-o", out_base.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "pack_trace failed:\n{}",
        String::from_utf8_lossy(&res.stderr)
    );
    let packed: Value =
        serde_json::from_str(&fs::read_to_string(tmp.join("packed.6dof.json")).unwrap()).unwrap();
    assert_eq!(packed["frames"][0]["pivot"], json!([0.05, 0.0, -0.03]));
    assert_eq!(packed["frames"][0]["demihull_offset"], json!(0.45));
    assert_eq!(packed["pivot"], json!([0.05, 0.0, -0.03]));
    assert_eq!(packed["demihullOffset"], json!(0.45));
    assert_eq!(packed["waveGrid"]["nx"], json!(4));
    assert_eq!(packed["waveGrid"]["ny"], json!(3));
    assert_eq!(packed["waveGrid"]["symY"], json!(true));
    assert_eq!(
        fs::metadata(tmp.join("packed.waves.bin")).unwrap().len(),
        2 * 4 * 3 * 4
    );

    // Mixed present/missing wave_json must fail loudly.
    fs::write(
        tmp.join("sequence.json"),
        json!({
            "version": 1,
            "frames": [
                {"step": 1, "t_s": 0.0, "cg": [0, 0, 0], "wave_json": "step_00001.wave.json"},
                {"step": 2, "t_s": 0.1, "cg": [0, 0, 0]}
            ]
        })
        .to_string(),
    )
    .unwrap();
    let bad = Command::new(&bin)
        .args([tmp.to_str().unwrap(), "-o", tmp.join("bad").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad.status.success(), "expected pack_trace to reject mixed wave_json");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn lam_rust_archive_compiles_c99_static_lib() {
    let bin = std::env::var("LAM_RUST_ARCHIVE_BIN").expect("LAM_RUST_ARCHIVE_BIN");
    let tmp = fresh_tmp("lam_archive_test");
    let gen_dir = tmp.join("gen");
    fs::create_dir_all(&gen_dir).unwrap();
    fs::write(gen_dir.join("bundle_registry.c"), "int lam_reg_fn(void) { return 42; }\n").unwrap();
    fs::write(gen_dir.join("c_k0.c"), "int lam_k0_fn(int x) { return x + 1; }\n").unwrap();
    let out_a = tmp.join("libtest_bundle.a");
    let res = Command::new(&bin)
        .args([
            "--gen-dir",
            gen_dir.to_str().unwrap(),
            "--out-archive",
            out_a.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "lam_rust_archive failed:\n{}",
        String::from_utf8_lossy(&res.stderr)
    );
    let bytes = fs::read(&out_a).unwrap();
    assert!(bytes.starts_with(b"!<arch>\n"), "not a valid static archive");

    // Compile error must fail cleanly with nonzero status
    fs::write(gen_dir.join("c_k1.c"), "int broken( { syntax error }\n").unwrap();
    let bad = Command::new(&bin)
        .args([
            "--gen-dir",
            gen_dir.to_str().unwrap(),
            "--out-archive",
            tmp.join("bad.a").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success(), "expected lam_rust_archive to fail on syntax error");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn parse_calls_handles_utf8_escapes_raw_strings_and_ignores_defs_and_methods() {
    let src = r#"
def lam_corpus(name = "fake"):
    pass

obj.Suite("fake_method", "title", "solver", "x.py")

Suite(
    "real_suite",
    r"raw\"quote",
    "utf8\é_ok",
    rf"two_prefix",
    vv = VV_CODE,
)
"#;
    let calls = parse_calls(src, &["lam_corpus", "Suite"], false);
    assert_eq!(calls.len(), 1, "should ignore def and obj.Suite: {calls:?}");
    assert_eq!(calls[0].func, "Suite");
    assert_eq!(calls[0].positional[0].as_str(), Some("real_suite"));
    assert_eq!(calls[0].positional[1].as_str(), Some(r#"raw\"quote"#));
    assert_eq!(calls[0].positional[2].as_str(), Some("utf8\\é_ok"));
    assert_eq!(calls[0].positional[3].as_str(), Some("two_prefix"));
}

#[test]
fn lam_test_runner_verifies_grad_pass_and_rejects_skipped_kernel() {
    let runner = std::env::var("LAM_TEST_RUNNER_BIN").expect("LAM_TEST_RUNNER_BIN");
    let tmp = fresh_tmp("lam_runner_test");
    let lay = tmp.join("demo.lay");
    fs::write(&lay, "@grad kernel def gk1[N](x: F64) -> F64 { x }\n").unwrap();
    let probs = tmp.join("problems.json");
    fs::write(&probs, "[]").unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let fake_lam_ok = tmp.join("fake_lam_ok.sh");
        fs::write(
            &fake_lam_ok,
            "#!/bin/sh\n\
             echo '=== Exhaustive Gradient & VJP Parity Check ==='\n\
             echo '  PASS gk1 -> ok'\n\
             echo 'Grad Summary: 1 passed'\n",
        )
        .unwrap();
        fs::set_permissions(&fake_lam_ok, fs::Permissions::from_mode(0o755)).unwrap();

        let ok = Command::new(&runner)
            .args([
                "grad",
                "--lam",
                fake_lam_ok.to_str().unwrap(),
                "--corpus",
                lay.to_str().unwrap(),
                "--problems",
                probs.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(ok.status.success(), "expected grad pass: {}", String::from_utf8_lossy(&ok.stderr));

        let fake_lam_skip = tmp.join("fake_lam_skip.sh");
        fs::write(
            &fake_lam_skip,
            "#!/bin/sh\n\
             echo '=== Exhaustive Gradient & VJP Parity Check ==='\n\
             echo '  SKIP gk1 (missing problem)'\n\
             echo 'Grad Summary: 0 passed, 1 skipped'\n",
        )
        .unwrap();
        fs::set_permissions(&fake_lam_skip, fs::Permissions::from_mode(0o755)).unwrap();

        let bad = Command::new(&runner)
            .args([
                "grad",
                "--lam",
                fake_lam_skip.to_str().unwrap(),
                "--corpus",
                lay.to_str().unwrap(),
                "--problems",
                probs.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(!bad.status.success(), "expected skipped @grad kernel to fail");
        assert!(
            String::from_utf8_lossy(&bad.stderr).contains("skipped/unverified"),
            "unexpected stderr: {}",
            String::from_utf8_lossy(&bad.stderr)
        );
    }
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn tar_rejects_malformed_pax_truncated_header_and_handles_non_ascii_long_path() {
    assert!(parse_pax_records(b"1 path=x\n").is_err());
    assert!(parse_pax_records(b"999 path=x\n").is_err());
    assert!(parse_pax_records(b"6 \xC3\xA9\n").is_err());

    // Truncated trailing header (100 bytes instead of 512) must fail
    let mut raw = encode_tar(&[TarEntry {
        path: "ok.txt".to_string(),
        mode: 0o644,
        data: b"hi".to_vec(),
    }])
    .unwrap();
    // Replace EOF zero blocks with 100 garbage bytes
    let cut = raw.len() - 1024;
    raw.truncate(cut);
    raw.extend_from_slice(&[b'x'; 100]);
    assert!(decode_tar(&raw).is_err());

    // Non-ASCII path > 100 bytes must round-trip cleanly via PAX without char-boundary panic
    let non_ascii = format!("share/lamx/validation/{}_η.json", "é".repeat(60));
    let encoded = encode_tar(&[TarEntry {
        path: non_ascii.clone(),
        mode: 0o644,
        data: b"{}".to_vec(),
    }])
    .unwrap();
    let decoded = decode_tar(&encoded).unwrap();
    assert_eq!(decoded[0].path, non_ascii);
}

#[test]
fn pack_dist_and_install_lamx_security_and_normalization() {
    let pack_bin = std::env::var("PACK_DIST_BIN").expect("PACK_DIST_BIN");
    let inst_bin = std::env::var("INSTALL_LAMX_BIN").expect("INSTALL_LAMX_BIN");
    let tmp = fresh_tmp("lam_pack_inst_test");

    let fake_lamx = tmp.join("lamx");
    fs::write(&fake_lamx, "#!/bin/sh\nexit 0\n").unwrap();
    let skill = tmp.join("SKILL.md");
    fs::write(&skill, "# skill\n").unwrap();
    let val_dir = tmp.join("validation");
    fs::create_dir_all(&val_dir).unwrap();
    let baselines = val_dir.join("baselines.json");
    fs::write(&baselines, "{}\n").unwrap();

    let tar1 = tmp.join("dist1.tar.gz");
    let tar2 = tmp.join("dist2.tar.gz");
    for out in [&tar1, &tar2] {
        let r = Command::new(&pack_bin)
            .args([
                "--lamx-bin",
                fake_lamx.to_str().unwrap(),
                "--skill-md",
                skill.to_str().unwrap(),
                "--out",
                out.to_str().unwrap(),
                baselines.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(r.status.success(), "pack_dist failed: {}", String::from_utf8_lossy(&r.stderr));
    }
    assert_eq!(fs::read(&tar1).unwrap(), fs::read(&tar2).unwrap(), "pack_dist must be deterministic");

    // Archive with leading `./bin/lamx` must normalize and install cleanly (--skip-doctor).
    let dot_tar = tmp.join("dot.tar.gz");
    write_tar_gz(
        &dot_tar,
        &[
            TarEntry { path: "./bin/lamx".to_string(), mode: 0o755, data: b"#!/bin/sh\n".to_vec() },
            TarEntry {
                path: "./share/lamx/validation/baselines.json".to_string(),
                mode: 0o644,
                data: b"{}".to_vec(),
            },
        ],
    )
    .unwrap();
    let dot_prefix = tmp.join("dot_prefix");
    let r_dot = Command::new(&inst_bin)
        .args([
            "--dist-tar",
            dot_tar.to_str().unwrap(),
            "--prefix",
            dot_prefix.to_str().unwrap(),
            "--skip-doctor",
        ])
        .output()
        .unwrap();
    assert!(
        r_dot.status.success(),
        "./bin/lamx install failed: {}",
        String::from_utf8_lossy(&r_dot.stderr)
    );
    assert!(dot_prefix.join("bin/lamx").is_file());

    // Archive with `..` traversal must be rejected before mutating prefix.
    let evil_tar = tmp.join("evil.tar.gz");
    write_tar_gz(
        &evil_tar,
        &[
            TarEntry { path: "bin/lamx".to_string(), mode: 0o755, data: b"x".to_vec() },
            TarEntry { path: "../escape.txt".to_string(), mode: 0o644, data: b"pwn".to_vec() },
            TarEntry {
                path: "share/lamx/validation/baselines.json".to_string(),
                mode: 0o644,
                data: b"{}".to_vec(),
            },
        ],
    )
    .unwrap();
    let evil_prefix = tmp.join("evil_prefix");
    let r_evil = Command::new(&inst_bin)
        .args([
            "--dist-tar",
            evil_tar.to_str().unwrap(),
            "--prefix",
            evil_prefix.to_str().unwrap(),
            "--skip-doctor",
        ])
        .output()
        .unwrap();
    assert!(!r_evil.status.success(), "expected traversal archive to fail");
    assert!(!tmp.join("escape.txt").exists());

    // pack_trace path traversal rejection
    let pt_bin = std::env::var("PACK_TRACE_BIN").expect("PACK_TRACE_BIN");
    let snaps = tmp.join("snaps_evil");
    fs::create_dir_all(&snaps).unwrap();
    fs::write(
        snaps.join("sequence.json"),
        json!({"version": 1, "frames": [{"step": 1, "t_s": 0.0, "cg": [0, 0, 0], "wave_json": "/etc/passwd"}]})
            .to_string(),
    )
    .unwrap();
    let r_pt = Command::new(&pt_bin)
        .args([snaps.to_str().unwrap(), "-o", tmp.join("pt_out").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!r_pt.status.success(), "expected pack_trace to reject absolute wave_json");

    let _ = fs::remove_dir_all(&tmp);
}
