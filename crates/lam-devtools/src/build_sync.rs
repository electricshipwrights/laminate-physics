//! Verifies that Bazel `BUILD.bazel` files stay strictly in sync with Laminate `.lam`/`.lay`
//! sources and `scripts/test_*.py` suites.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::parse::{
    StarCall, extract_grad_kernel_defs, extract_kernel_defs, extract_lam_imports, parse_calls,
    strip_lam_comments,
};

#[derive(Clone, Debug)]
pub struct BuildSyncSummary {
    pub checked_modules: usize,
    pub checked_corpora: usize,
    pub checked_py_tests: usize,
    pub failures: Vec<String>,
}

fn normalize_dep_label(pkg: &str, label: &str) -> Option<(String, String)> {
    if let Some(rest) = label.strip_prefix(':') {
        return Some((pkg.to_string(), rest.to_string()));
    }
    if let Some(rest) = label.strip_prefix("//") {
        if let Some((p, t)) = rest.split_once(':') {
            return Some((p.to_string(), t.to_string()));
        }
        let target = rest.rsplit('/').next().unwrap_or(rest);
        return Some((rest.to_string(), target.to_string()));
    }
    None
}

fn sorted_dir_entries(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    paths.sort();
    paths
}

pub fn check_build_sync(root: &Path) -> BuildSyncSummary {
    let mut failures = Vec::new();
    let mut pkg_dirs = Vec::new();
    let stdlib_dir = root.join("stdlib");
    if stdlib_dir.is_dir() {
        pkg_dirs.push(stdlib_dir);
    }
    for p in sorted_dir_entries(root) {
        if p.is_dir()
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("lam_"))
        {
            pkg_dirs.push(p);
        }
    }

    let mut checked_corpora = 0usize;
    let mut checked_modules = 0usize;

    for pkg_dir in pkg_dirs {
        let pkg = pkg_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let build_path = pkg_dir.join("BUILD.bazel");
        if !build_path.is_file() {
            failures.push(format!("{pkg}/BUILD.bazel is missing"));
            continue;
        }
        let build_src = match fs::read_to_string(&build_path) {
            Ok(s) => s,
            Err(e) => {
                failures.push(format!("failed reading {pkg}/BUILD.bazel: {e}"));
                continue;
            }
        };
        let calls = parse_calls(&build_src, &["lam_corpus", "lam_library"], true);
        let mut corpora: BTreeMap<String, StarCall> = BTreeMap::new();
        let mut libraries: BTreeMap<String, StarCall> = BTreeMap::new();
        for c in calls {
            if c.func == "lam_corpus" {
                if let Some(lay) = c.kwargs.get("lay").and_then(|v| v.as_str()) {
                    corpora.insert(lay.to_string(), c);
                }
            } else if c.func == "lam_library"
                && let Some(name) = c.kwargs.get("name").and_then(|v| v.as_str())
            {
                libraries.insert(name.to_string(), c);
            }
        }

        let mut src_to_deps: BTreeMap<String, BTreeSet<(String, String)>> = BTreeMap::new();
        for call in libraries.values() {
            let deps: BTreeSet<(String, String)> = call
                .kwargs
                .get("deps")
                .map(|v| v.as_str_list())
                .unwrap_or_default()
                .iter()
                .filter_map(|d| normalize_dep_label(&pkg, d))
                .collect();
            for s in call
                .kwargs
                .get("srcs")
                .map(|v| v.as_str_list())
                .unwrap_or_default()
            {
                src_to_deps.insert(s, deps.clone());
            }
        }
        for (lay, call) in &corpora {
            let deps: BTreeSet<(String, String)> = call
                .kwargs
                .get("deps")
                .map(|v| v.as_str_list())
                .unwrap_or_default()
                .iter()
                .filter_map(|d| normalize_dep_label(&pkg, d))
                .collect();
            src_to_deps.insert(lay.clone(), deps.clone());
            if let Some(lam) = call.kwargs.get("lam").and_then(|v| v.as_str()) {
                src_to_deps.insert(lam.to_string(), deps);
            }
        }

        let mut lam_files: Vec<PathBuf> = sorted_dir_entries(&pkg_dir)
            .into_iter()
            .filter(|p| {
                p.is_file()
                    && matches!(
                        p.extension().and_then(|e| e.to_str()),
                        Some("lam" | "lay")
                    )
            })
            .collect();
        lam_files.sort();

        for src_path in lam_files {
            let fname = src_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            let rel = format!("{pkg}/{fname}");
            let raw = match fs::read_to_string(&src_path) {
                Ok(s) => s,
                Err(e) => {
                    failures.push(format!("failed reading {rel}: {e}"));
                    continue;
                }
            };
            let clean = strip_lam_comments(&raw);
            let imports = extract_lam_imports(&clean);
            let kernels = extract_kernel_defs(&clean);
            let grad_kernels = extract_grad_kernel_defs(&clean);
            checked_modules += 1;

            let Some(declared_deps) = src_to_deps.get(&fname) else {
                failures.push(format!(
                    "{rel}: not listed in any lam_library or lam_corpus in {pkg}/BUILD.bazel"
                ));
                continue;
            };

            for (imp_pkg, imp_mod) in &imports {
                if !declared_deps.contains(&(imp_pkg.clone(), imp_mod.clone())) {
                    failures.push(format!(
                        "{rel}: imports `{imp_pkg}.{imp_mod}.*` but `//{imp_pkg}:{imp_mod}` is missing from deps in {pkg}/BUILD.bazel"
                    ));
                }
            }

            if fname.ends_with(".lay") && !kernels.is_empty() {
                checked_corpora += 1;
                match corpora.get(&fname) {
                    None => failures.push(format!(
                        "{rel}: defines {} kernel(s) but has no lam_corpus() in {pkg}/BUILD.bazel",
                        kernels.len()
                    )),
                    Some(call) => {
                        let declared_grad = call
                            .kwargs
                            .get("has_grad")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        let actual_grad = !grad_kernels.is_empty();
                        if declared_grad != actual_grad {
                            failures.push(format!(
                                "{rel}: has_grad={declared_grad} in {pkg}/BUILD.bazel, but source has {} @grad kernel(s)",
                                grad_kernels.len()
                            ));
                        }
                    }
                }
            }
        }
    }

    // Check that every scripts/test_*.py file is registered as a lam_py_test in scripts/BUILD.bazel.
    let scripts_dir = root.join("scripts");
    let scripts_build = scripts_dir.join("BUILD.bazel");
    let mut checked_py_tests = 0usize;
    if !scripts_build.is_file() {
        failures.push("scripts/BUILD.bazel is missing".to_string());
    } else if let Ok(src) = fs::read_to_string(&scripts_build) {
        let calls = parse_calls(&src, &["lam_py_test"], true);
        let registered: BTreeSet<String> = calls
            .into_iter()
            .filter_map(|c| {
                c.kwargs
                    .get("script")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string)
            })
            .collect();
        for p in sorted_dir_entries(&scripts_dir) {
            if p.is_file()
                && let Some(fname) = p.file_name().and_then(|n| n.to_str())
                && fname.starts_with("test_")
                && fname.ends_with(".py")
            {
                checked_py_tests += 1;
                if !registered.contains(fname) {
                    failures.push(format!(
                        "scripts/{fname}: missing lam_py_test(script = {fname:?}, ...) target in scripts/BUILD.bazel"
                    ));
                }
            }
        }
    }

    BuildSyncSummary {
        checked_modules,
        checked_corpora,
        checked_py_tests,
        failures,
    }
}
