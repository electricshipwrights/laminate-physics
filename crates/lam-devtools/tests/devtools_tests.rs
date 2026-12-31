use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use lam_devtools::parse::{
    extract_grad_kernel_defs, extract_kernel_defs, extract_lam_imports, strip_lam_comments,
};
use lam_devtools::tar_util::{TarEntry, decode_tar, encode_tar, read_tar_gz, write_tar_gz};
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
    let _ = fs::remove_dir_all(&tmp);
}
