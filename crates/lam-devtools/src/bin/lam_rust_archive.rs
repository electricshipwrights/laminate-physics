//! Bazel build action helper that compiles a `lam compile -target rust` directory
//! (`bundle_registry.c`, `c_k*.c`, and macOS `bundle_metal.m`) or a single Objective-C source
//! in parallel into a deterministic static library `.a`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn which_in_path(name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(name);
        if is_executable_file(&cand) {
            return Some(cand);
        }
    }
    None
}

fn find_cc(explicit: &str) -> Result<PathBuf, String> {
    if !explicit.is_empty() && Path::new(explicit).exists() {
        return Ok(PathBuf::from(explicit));
    }
    for cand in [
        "/Library/Developer/CommandLineTools/usr/bin/clang",
        "/usr/bin/clang",
        "/usr/bin/cc",
    ] {
        if Path::new(cand).exists() {
            return Ok(PathBuf::from(cand));
        }
    }
    which_in_path("clang")
        .or_else(|| which_in_path("cc"))
        .ok_or_else(|| "Could not locate C compiler (`clang` or `cc`)".to_string())
}

fn find_ar(explicit: &str) -> Result<PathBuf, String> {
    if !explicit.is_empty() && Path::new(explicit).exists() {
        return Ok(PathBuf::from(explicit));
    }
    for cand in [
        "/Library/Developer/CommandLineTools/usr/bin/ar",
        "/usr/bin/ar",
    ] {
        if Path::new(cand).exists() {
            return Ok(PathBuf::from(cand));
        }
    }
    which_in_path("ar").ok_or_else(|| "Could not locate archiver (`ar`)".to_string())
}

fn macos_sdk_flags() -> Vec<String> {
    let clt = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk";
    if Path::new(clt).is_dir() {
        return vec!["-isysroot".to_string(), clt.to_string()];
    }
    if let Ok(out) = Command::new("xcrun").arg("--show-sdk-path").output()
        && out.status.success()
    {
        let sdk = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !sdk.is_empty() && Path::new(&sdk).is_dir() {
            return vec!["-isysroot".to_string(), sdk];
        }
    }
    Vec::new()
}

fn absolutize(p: &str) -> Result<PathBuf, String> {
    let pb = PathBuf::from(p);
    if pb.is_absolute() {
        Ok(pb)
    } else {
        env::current_dir()
            .map(|cwd| cwd.join(pb))
            .map_err(|e| format!("current_dir: {e}"))
    }
}

fn run() -> Result<(), String> {
    let mut gen_dir = String::new();
    let mut objc_src = String::new();
    let mut out_archive = String::new();
    let mut cc_arg = String::new();
    let mut ar_arg = String::new();
    let mut is_macos = false;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--gen-dir" => gen_dir = args.next().ok_or("missing value for --gen-dir")?,
            "--objc-src" => objc_src = args.next().ok_or("missing value for --objc-src")?,
            "--out-archive" => out_archive = args.next().ok_or("missing value for --out-archive")?,
            "--cc" => cc_arg = args.next().ok_or("missing value for --cc")?,
            "--ar" => ar_arg = args.next().ok_or("missing value for --ar")?,
            "--macos" => is_macos = true,
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    if out_archive.is_empty() {
        return Err("missing required --out-archive".to_string());
    }

    let out_archive_path = absolutize(&out_archive)?;
    let cc = find_cc(&cc_arg)?;
    let ar = find_ar(&ar_arg)?;
    let sysroot_flags = if is_macos || !objc_src.is_empty() {
        macos_sdk_flags()
    } else {
        Vec::new()
    };

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let obj_dir = env::temp_dir().join(format!("lam_rust_objs_{}_{}", std::process::id(), stamp));
    fs::create_dir_all(&obj_dir)
        .map_err(|e| format!("create temp obj dir {}: {e}", obj_dir.display()))?;
    let _guard = TempDirGuard(obj_dir.clone());

    let mut tasks: Vec<(Vec<String>, PathBuf)> = Vec::new();
    if !objc_src.is_empty() {
        let src = absolutize(&objc_src)?;
        let obj = obj_dir.join("0000_objc.o");
        let mut cmd = vec![cc.to_string_lossy().into_owned()];
        cmd.extend(sysroot_flags.iter().cloned());
        cmd.extend([
            "-fobjc-arc".to_string(),
            "-O3".to_string(),
            "-ffp-contract=off".to_string(),
            "-fPIC".to_string(),
            "-c".to_string(),
            src.to_string_lossy().into_owned(),
            "-o".to_string(),
            obj.to_string_lossy().into_owned(),
        ]);
        tasks.push((cmd, obj));
    } else {
        if gen_dir.is_empty() {
            return Err("either --gen-dir or --objc-src is required".to_string());
        }
        let gen_path = absolutize(&gen_dir)?;
        let mut c_sources = vec![gen_path.join("bundle_registry.c")];
        let mut ck_files: Vec<PathBuf> = fs::read_dir(&gen_path)
            .map_err(|e| format!("read {}: {e}", gen_path.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("c_k") && n.ends_with(".c"))
            })
            .collect();
        ck_files.sort();
        c_sources.extend(ck_files);

        for (idx, src) in c_sources.iter().enumerate() {
            let stem = src
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unit");
            let obj = obj_dir.join(format!("{idx:04}_{stem}.o"));
            let mut cmd = vec![cc.to_string_lossy().into_owned()];
            cmd.extend(sysroot_flags.iter().cloned());
            cmd.extend([
                "-std=c99".to_string(),
                "-O3".to_string(),
                "-ffp-contract=off".to_string(),
                "-fPIC".to_string(),
                "-Wno-unused-parameter".to_string(),
                "-Wno-unused-variable".to_string(),
                "-Wno-unused-function".to_string(),
                "-I".to_string(),
                gen_path.to_string_lossy().into_owned(),
                "-c".to_string(),
                src.to_string_lossy().into_owned(),
                "-o".to_string(),
                obj.to_string_lossy().into_owned(),
            ]);
            tasks.push((cmd, obj));
        }

        if is_macos {
            let metal_m = gen_path.join("bundle_metal.m");
            if metal_m.is_file() {
                let obj = obj_dir.join("9999_bundle_metal.o");
                let mut cmd = vec![cc.to_string_lossy().into_owned()];
                cmd.extend(sysroot_flags.iter().cloned());
                cmd.extend([
                    "-fobjc-arc".to_string(),
                    "-O3".to_string(),
                    "-ffp-contract=off".to_string(),
                    "-fPIC".to_string(),
                    "-I".to_string(),
                    gen_path.to_string_lossy().into_owned(),
                    "-c".to_string(),
                    metal_m.to_string_lossy().into_owned(),
                    "-o".to_string(),
                    obj.to_string_lossy().into_owned(),
                ]);
                tasks.push((cmd, obj));
            }
        }
    }

    let n_workers = tasks
        .len()
        .min(
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
        )
        .max(1);
    let next_idx = AtomicUsize::new(0);
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(|| loop {
                if first_err.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                    break;
                }
                let idx = next_idx.fetch_add(1, Ordering::SeqCst);
                if idx >= tasks.len() {
                    break;
                }
                let (ref cmd, _) = tasks[idx];
                let res = Command::new(&cmd[0]).args(&cmd[1..]).output();
                match res {
                    Ok(out) if out.status.success() => {}
                    Ok(out) => {
                        let msg = format!(
                            "Command failed ({}): {}\nstdout:\n{}\nstderr:\n{}",
                            out.status,
                            cmd.join(" "),
                            String::from_utf8_lossy(&out.stdout),
                            String::from_utf8_lossy(&out.stderr)
                        );
                        let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.is_none() {
                            *guard = Some(msg);
                        }
                        break;
                    }
                    Err(e) => {
                        let msg = format!("Failed spawning {}: {e}", cmd[0]);
                        let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.is_none() {
                            *guard = Some(msg);
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }

    let objs: Vec<PathBuf> = tasks.into_iter().map(|(_, o)| o).collect();
    if let Some(parent) = out_archive_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create archive dir {}: {e}", parent.display()))?;
    }
    if out_archive_path.exists() {
        let _ = fs::remove_file(&out_archive_path);
    }

    let is_libtool = ar.file_name().and_then(|n| n.to_str()) == Some("libtool");
    let ar_out = if is_libtool {
        Command::new(&ar)
            .args(["-static", "-no_warning_for_no_symbols", "-o"])
            .arg(&out_archive_path)
            .args(&objs)
            .env("ZERO_AR_DATE", "1")
            .output()
            .map_err(|e| format!("spawn libtool: {e}"))?
    } else {
        let first = Command::new(&ar)
            .arg("rcsD")
            .arg(&out_archive_path)
            .args(&objs)
            .env("ZERO_AR_DATE", "1")
            .output()
            .map_err(|e| format!("spawn ar: {e}"))?;
        if first.status.success() {
            first
        } else {
            let _ = fs::remove_file(&out_archive_path);
            Command::new(&ar)
                .arg("rcs")
                .arg(&out_archive_path)
                .args(&objs)
                .env("ZERO_AR_DATE", "1")
                .output()
                .map_err(|e| format!("spawn ar fallback: {e}"))?
        }
    };
    if !ar_out.status.success() {
        return Err(format!(
            "ar failed:\n{}\n{}",
            String::from_utf8_lossy(&ar_out.stdout),
            String::from_utf8_lossy(&ar_out.stderr)
        ));
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("lam_rust_archive error: {e}");
            ExitCode::FAILURE
        }
    }
}
