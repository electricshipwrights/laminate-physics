"""Starlark build & test rules for Laminate v2 solvers, kernels, pipelines, Rust crates, and Python tests."""

load("@rules_cc//cc:defs.bzl", "CcInfo", "cc_common")
load("@rules_cc//cc:find_cc_toolchain.bzl", "find_cc_toolchain", "use_cc_toolchain")
load("@rules_rust//rust:defs.bzl", "rust_library")

LamLibraryInfo = provider(
    doc = "Transitive Laminate `.lam`/`.lay` source files.",
    fields = {
        "srcs": "Direct `.lam`/`.lay` source files.",
        "transitive_srcs": "Depset of all transitive `.lam`/`.lay` source files.",
    },
)

LamPrebuiltInfo = provider(
    doc = "Prebuilt relocatable Laminate kernel and pipeline runner directories.",
    fields = {
        "kernels": "Depset of structs describing prebuilt `lam_kernel` artifacts.",
        "pipelines": "Depset of structs describing prebuilt `lam_pipeline` artifacts.",
        "dirs": "Depset of output directory TreeArtifacts.",
    },
)

def _shell_quote(s):
    return "'" + s.replace("'", "'\"'\"'") + "'"

def _write_runfiles_launcher(ctx, out_file, body_lines):
    ws = ctx.workspace_name
    script = "\n".join([
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'if [ -n "${TEST_SRCDIR:-}" ]; then',
        '  RF="${TEST_SRCDIR}"',
        'elif [ -n "${RUNFILES_DIR:-}" ]; then',
        '  RF="${RUNFILES_DIR}"',
        'elif [ -d "$0.runfiles" ]; then',
        '  RF="$0.runfiles"',
        "else",
        '  echo "ERROR: could not locate Bazel runfiles directory" >&2',
        "  exit 1",
        "fi",
        'WS="$RF/{ws}"'.format(ws = ws),
        'cd "$WS"',
        'export TMPDIR="${TEST_TMPDIR:-${TMPDIR:-/tmp}}"',
    ] + body_lines) + "\n"
    ctx.actions.write(output = out_file, content = script, is_executable = True)

def _collect_lam_srcs(deps, direct = []):
    return depset(
        direct = direct,
        transitive = [d[LamLibraryInfo].transitive_srcs for d in deps],
    )

# ---------------------------------------------------------------------------
# 1. lam_library
# ---------------------------------------------------------------------------

def _lam_library_impl(ctx):
    transitive = _collect_lam_srcs(ctx.attr.deps, direct = ctx.files.srcs)
    return [
        DefaultInfo(files = transitive),
        LamLibraryInfo(srcs = ctx.files.srcs, transitive_srcs = transitive),
    ]

lam_library = rule(
    implementation = _lam_library_impl,
    attrs = {
        "srcs": attr.label_list(allow_files = [".lam", ".lay"], mandatory = True),
        "deps": attr.label_list(providers = [LamLibraryInfo]),
    },
)

# ---------------------------------------------------------------------------
# 2. lam_lamp_compile (build action -> cached .lamp plugin TreeArtifact)
# ---------------------------------------------------------------------------

def _lam_lamp_compile_impl(ctx):
    bundle_name = ctx.attr.bundle_name or ctx.label.name
    out_dir = ctx.actions.declare_directory(bundle_name + ".lamp")
    lam_bin = ctx.executable._lam
    corpus = ctx.file.corpus
    inputs = depset(
        direct = [ctx.file._laminate_toml, ctx.file._host_fingerprint, lam_bin, corpus],
        transitive = [_collect_lam_srcs(ctx.attr.deps)],
    )
    args = ctx.actions.args()
    args.add("compile")
    args.add("-target", "lamp")
    args.add("-metallib=" + ctx.attr.metallib)
    args.add("-bundle", bundle_name)
    args.add("-out", out_dir.path)
    args.add(corpus.path)

    env = {}
    if ctx.attr.gomemlimit:
        env["GOMEMLIMIT"] = ctx.attr.gomemlimit

    ctx.actions.run(
        executable = lam_bin,
        arguments = [args],
        inputs = inputs,
        outputs = [out_dir],
        env = env,
        use_default_shell_env = True,
        mnemonic = "LamLampCompile",
        progress_message = "Compiling %s.lamp from %s (metallib=%s)" % (
            bundle_name,
            corpus.short_path,
            ctx.attr.metallib,
        ),
    )
    return [DefaultInfo(files = depset([out_dir]))]

lam_lamp_compile = rule(
    implementation = _lam_lamp_compile_impl,
    attrs = {
        "bundle_name": attr.string(default = ""),
        "corpus": attr.label(allow_single_file = [".lay"], mandatory = True),
        "deps": attr.label_list(providers = [LamLibraryInfo]),
        "metallib": attr.string(default = "auto", values = ["auto", "require", "off"]),
        "gomemlimit": attr.string(default = "5GiB"),
        "_lam": attr.label(
            default = Label("@lam_compiler//:lam"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_laminate_toml": attr.label(
            default = Label("//:laminate.toml"),
            allow_single_file = True,
        ),
        "_host_fingerprint": attr.label(
            default = Label("@lam_host_toolchain//:fingerprint.txt"),
            allow_single_file = True,
        ),
    },
)

# ---------------------------------------------------------------------------
# 2b. lam_rust_codegen & lam_rust_native_lib (hermetic Rust + C99/Metal rules)
# ---------------------------------------------------------------------------

LamRustGenInfo = provider(
    doc = "Generated `-target rust` directory and typed `bindings.rs` file.",
    fields = {
        "gen_dir": "TreeArtifact directory produced by `lam compile -target rust`.",
        "bindings_rs": "Extracted `bindings.rs` File for `rust_library`.",
    },
)

def _lam_rust_codegen_impl(ctx):
    bundle_name = ctx.attr.bundle_name or ctx.label.name
    gen_dir = ctx.actions.declare_directory(ctx.label.name + "_dir")
    bindings_rs = ctx.actions.declare_file(ctx.label.name + "_bindings.rs")
    lam_bin = ctx.executable._lam
    corpus = ctx.file.corpus
    inputs = depset(
        direct = [ctx.file._laminate_toml, lam_bin, corpus],
        transitive = [_collect_lam_srcs(ctx.attr.deps)],
    )
    args = ctx.actions.args()
    args.add("compile")
    args.add("-target", "rust")
    args.add("-bundle", bundle_name)
    if ctx.attr.rust_type:
        args.add("-rust-type", ctx.attr.rust_type)
    args.add("-out", gen_dir.path)
    args.add(corpus.path)

    env = {}
    if ctx.attr.gomemlimit:
        env["GOMEMLIMIT"] = ctx.attr.gomemlimit

    ctx.actions.run(
        executable = lam_bin,
        arguments = [args],
        inputs = inputs,
        outputs = [gen_dir],
        env = env,
        use_default_shell_env = True,
        mnemonic = "LamRustCompile",
        progress_message = "Compiling Rust/C99/Metal bundle %s from %s" % (bundle_name, corpus.short_path),
    )
    ctx.actions.run_shell(
        inputs = [gen_dir],
        outputs = [bindings_rs],
        arguments = [gen_dir.path, bindings_rs.path],
        command = 'cp -f "$1/bindings.rs" "$2"',
        mnemonic = "LamRustExtractBindings",
    )
    return [
        DefaultInfo(files = depset([bindings_rs])),
        LamRustGenInfo(gen_dir = gen_dir, bindings_rs = bindings_rs),
    ]

lam_rust_codegen = rule(
    implementation = _lam_rust_codegen_impl,
    attrs = {
        "bundle_name": attr.string(default = ""),
        "rust_type": attr.string(default = ""),
        "corpus": attr.label(allow_single_file = [".lay"], mandatory = True),
        "deps": attr.label_list(providers = [LamLibraryInfo]),
        "gomemlimit": attr.string(default = "5GiB"),
        "_lam": attr.label(
            default = Label("@lam_compiler//:lam"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_laminate_toml": attr.label(
            default = Label("//:laminate.toml"),
            allow_single_file = True,
        ),
    },
)

def _lam_rust_native_lib_impl(ctx):
    gen_info = ctx.attr.gen[LamRustGenInfo]
    gen_dir = gen_info.gen_dir
    archive = ctx.actions.declare_file("lib%s.a" % ctx.label.name)
    cc_toolchain = find_cc_toolchain(ctx)
    feature_configuration = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )

    args = ctx.actions.args()
    args.add("--gen-dir", gen_dir.path)
    args.add("--out-archive", archive.path)
    if cc_toolchain.compiler_executable:
        args.add("--cc", cc_toolchain.compiler_executable)
    if cc_toolchain.ar_executable:
        args.add("--ar", cc_toolchain.ar_executable)
    if ctx.attr.is_macos:
        args.add("--macos")

    ctx.actions.run(
        executable = ctx.executable._archiver,
        arguments = [args],
        inputs = depset(
            direct = [gen_dir, ctx.file._host_fingerprint],
            transitive = [cc_toolchain.all_files],
        ),
        outputs = [archive],
        use_default_shell_env = True,
        mnemonic = "LamRustNativeArchive",
        progress_message = "Compiling C99/Metal static library for %s" % ctx.label.name,
    )

    lib_to_link = cc_common.create_library_to_link(
        actions = ctx.actions,
        cc_toolchain = cc_toolchain,
        feature_configuration = feature_configuration,
        static_library = archive,
        alwayslink = False,
    )
    link_flags = ["-framework", "Foundation", "-framework", "Metal"] if ctx.attr.is_macos else ["-lm", "-lpthread"]
    linker_input = cc_common.create_linker_input(
        owner = ctx.label,
        libraries = depset([lib_to_link]),
        user_link_flags = link_flags,
    )
    linking_context = cc_common.create_linking_context(
        linker_inputs = depset([linker_input]),
    )
    return [
        DefaultInfo(files = depset([archive])),
        CcInfo(linking_context = linking_context),
    ]

lam_rust_native_lib = rule(
    implementation = _lam_rust_native_lib_impl,
    toolchains = use_cc_toolchain(),
    fragments = ["cpp"],
    attrs = {
        "gen": attr.label(providers = [LamRustGenInfo], mandatory = True),
        "is_macos": attr.bool(default = False),
        "_cc_toolchain": attr.label(default = Label("@bazel_tools//tools/cpp:current_cc_toolchain")),
        "_archiver": attr.label(
            default = Label("//crates/lam-devtools:lam_rust_archive"),
            executable = True,
            cfg = "exec",
        ),
        "_host_fingerprint": attr.label(
            default = Label("@lam_host_toolchain//:fingerprint.txt"),
            allow_single_file = True,
        ),
    },
)

def _lam_objc_static_lib_impl(ctx):
    archive = ctx.actions.declare_file("lib%s.a" % ctx.label.name)
    cc_toolchain = find_cc_toolchain(ctx)
    feature_configuration = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )
    args = ctx.actions.args()
    args.add("--objc-src", ctx.file.src.path)
    args.add("--out-archive", archive.path)
    args.add("--macos")
    if cc_toolchain.compiler_executable:
        args.add("--cc", cc_toolchain.compiler_executable)
    if cc_toolchain.ar_executable:
        args.add("--ar", cc_toolchain.ar_executable)

    ctx.actions.run(
        executable = ctx.executable._archiver,
        arguments = [args],
        inputs = depset(
            direct = [ctx.file.src, ctx.file._host_fingerprint],
            transitive = [cc_toolchain.all_files],
        ),
        outputs = [archive],
        use_default_shell_env = True,
        mnemonic = "LamObjCArchive",
        progress_message = "Compiling Objective-C Metal host archive for %s" % ctx.label.name,
    )
    lib_to_link = cc_common.create_library_to_link(
        actions = ctx.actions,
        cc_toolchain = cc_toolchain,
        feature_configuration = feature_configuration,
        static_library = archive,
        alwayslink = False,
    )
    linker_input = cc_common.create_linker_input(
        owner = ctx.label,
        libraries = depset([lib_to_link]),
        user_link_flags = ["-framework", "Foundation", "-framework", "Metal"],
    )
    return [
        DefaultInfo(files = depset([archive])),
        CcInfo(linking_context = cc_common.create_linking_context(linker_inputs = depset([linker_input]))),
    ]

lam_objc_static_lib = rule(
    implementation = _lam_objc_static_lib_impl,
    toolchains = use_cc_toolchain(),
    fragments = ["cpp"],
    attrs = {
        "src": attr.label(allow_single_file = [".m"], mandatory = True),
        "_cc_toolchain": attr.label(default = Label("@bazel_tools//tools/cpp:current_cc_toolchain")),
        "_archiver": attr.label(
            default = Label("//crates/lam-devtools:lam_rust_archive"),
            executable = True,
            cfg = "exec",
        ),
        "_host_fingerprint": attr.label(
            default = Label("@lam_host_toolchain//:fingerprint.txt"),
            allow_single_file = True,
        ),
    },
)

# ---------------------------------------------------------------------------
# 3. lam_kernel & lam_pipeline (build actions -> relocatable cached binaries)
# ---------------------------------------------------------------------------

def _lam_kernel_impl(ctx):
    out_dir = ctx.actions.declare_directory(ctx.label.name + "_out")
    lam_bin = ctx.executable._lam
    corpus = ctx.file.corpus
    tool = ctx.file._build_tool
    lam_sim_py = ctx.file._lam_sim

    inputs = depset(
        direct = [ctx.file._laminate_toml, ctx.file._host_fingerprint, lam_bin, corpus, tool, lam_sim_py],
        transitive = [_collect_lam_srcs(ctx.attr.deps)],
    )
    args = ctx.actions.args()
    args.add(tool.path)
    args.add("kernel")
    args.add("--lam", lam_bin.path)
    args.add("--corpus", corpus.path)
    args.add("--entry", ctx.attr.entry)
    args.add("--out", out_dir.path)
    args.add("--io-dtype", ctx.attr.io_dtype)
    if ctx.attr.dims:
        args.add("--dims", ctx.attr.dims)
    if ctx.attr.allow_cli_dims:
        args.add("--allow-cli-dims")
    if ctx.attr.build_sim:
        args.add("--build-sim")
    if ctx.attr.build_metal:
        args.add("--build-metal")

    ctx.actions.run(
        executable = ctx.executable._python3,
        arguments = [args],
        inputs = inputs,
        outputs = [out_dir],
        use_default_shell_env = True,
        mnemonic = "LamKernelCompile",
        progress_message = "Compiling Laminate kernel %s:%s (%s)" % (
            corpus.short_path,
            ctx.attr.entry,
            ctx.attr.io_dtype,
        ),
    )

    meta = struct(
        corpus = corpus.short_path,
        entry = ctx.attr.entry,
        dims = ctx.attr.dims,
        io_dtype = ctx.attr.io_dtype,
        allow_cli_dims = ctx.attr.allow_cli_dims,
        build_sim = ctx.attr.build_sim,
        has_metal = ctx.attr.build_metal,
        dir_short_path = out_dir.short_path,
    )
    return [
        DefaultInfo(files = depset([out_dir])),
        LamPrebuiltInfo(
            kernels = depset([meta]),
            pipelines = depset([]),
            dirs = depset([out_dir]),
        ),
    ]

lam_kernel = rule(
    implementation = _lam_kernel_impl,
    attrs = {
        "corpus": attr.label(allow_single_file = [".lay"], mandatory = True),
        "deps": attr.label_list(providers = [LamLibraryInfo]),
        "entry": attr.string(mandatory = True),
        "dims": attr.string(default = ""),
        "io_dtype": attr.string(default = "f32", values = ["f32", "f64"]),
        "allow_cli_dims": attr.bool(default = False),
        "build_sim": attr.bool(default = False),
        "build_metal": attr.bool(default = False),
        "_lam": attr.label(
            default = Label("@lam_compiler//:lam"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_laminate_toml": attr.label(
            default = Label("//:laminate.toml"),
            allow_single_file = True,
        ),
        "_host_fingerprint": attr.label(
            default = Label("@lam_host_toolchain//:fingerprint.txt"),
            allow_single_file = True,
        ),
        "_python3": attr.label(
            default = Label("@lam_host_toolchain//:python3.sh"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_build_tool": attr.label(
            default = Label("//bazel:lam_build_tool.py"),
            allow_single_file = True,
        ),
        "_lam_sim": attr.label(
            default = Label("//scripts:lam_sim.py"),
            allow_single_file = True,
        ),
    },
)

def _lam_pipeline_impl(ctx):
    out_dir = ctx.actions.declare_directory(ctx.label.name + "_out")
    lam_bin = ctx.executable._lam
    corpus = ctx.file.corpus
    tool = ctx.file._build_tool
    lam_sim_py = ctx.file._lam_sim

    inputs = depset(
        direct = [ctx.file._laminate_toml, ctx.file._host_fingerprint, lam_bin, corpus, tool, lam_sim_py],
        transitive = [_collect_lam_srcs(ctx.attr.deps)],
    )
    args = ctx.actions.args()
    args.add(tool.path)
    args.add("pipeline")
    args.add("--lam", lam_bin.path)
    args.add("--corpus", corpus.path)
    args.add("--schedule", ctx.attr.schedule)
    args.add("--n-cells", str(ctx.attr.n_cells))
    args.add("--out", out_dir.path)
    if ctx.attr.build_metal:
        args.add("--build-metal")

    ctx.actions.run(
        executable = ctx.executable._python3,
        arguments = [args],
        inputs = inputs,
        outputs = [out_dir],
        use_default_shell_env = True,
        mnemonic = "LamPipelineCompile",
        progress_message = "Compiling Laminate pipeline %s (N=%d)" % (
            corpus.short_path,
            ctx.attr.n_cells,
        ),
    )

    meta = struct(
        corpus = corpus.short_path,
        schedule = ctx.attr.schedule,
        n_cells = ctx.attr.n_cells,
        has_metal = ctx.attr.build_metal,
        dir_short_path = out_dir.short_path,
    )
    return [
        DefaultInfo(files = depset([out_dir])),
        LamPrebuiltInfo(
            kernels = depset([]),
            pipelines = depset([meta]),
            dirs = depset([out_dir]),
        ),
    ]

lam_pipeline = rule(
    implementation = _lam_pipeline_impl,
    attrs = {
        "corpus": attr.label(allow_single_file = [".lay"], mandatory = True),
        "deps": attr.label_list(providers = [LamLibraryInfo]),
        "schedule": attr.string(mandatory = True),
        "n_cells": attr.int(mandatory = True),
        "build_metal": attr.bool(default = False),
        "_lam": attr.label(
            default = Label("@lam_compiler//:lam"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_laminate_toml": attr.label(
            default = Label("//:laminate.toml"),
            allow_single_file = True,
        ),
        "_host_fingerprint": attr.label(
            default = Label("@lam_host_toolchain//:fingerprint.txt"),
            allow_single_file = True,
        ),
        "_python3": attr.label(
            default = Label("@lam_host_toolchain//:python3.sh"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_build_tool": attr.label(
            default = Label("//bazel:lam_build_tool.py"),
            allow_single_file = True,
        ),
        "_lam_sim": attr.label(
            default = Label("//scripts:lam_sim.py"),
            allow_single_file = True,
        ),
    },
)

# ---------------------------------------------------------------------------
# 4. Corpus verification test rules
# ---------------------------------------------------------------------------

def _lam_corpus_test_impl(ctx):
    exe = ctx.actions.declare_file(ctx.label.name + "_run.sh")
    lam_bin = ctx.executable._lam
    runner = ctx.executable._runner
    corpus = ctx.file.corpus
    problems = ctx.file.problems

    _write_runfiles_launcher(ctx, exe, [
        'exec "$WS/{runner}" check --lam {lam} --corpus {corpus} --problems {problems} --backend {backend}'.format(
            runner = runner.short_path,
            lam = _shell_quote(lam_bin.short_path),
            corpus = _shell_quote(corpus.short_path),
            problems = _shell_quote(problems.short_path),
            backend = _shell_quote(ctx.attr.backend),
        ),
    ])

    runfiles_depset = depset(
        direct = [ctx.file._laminate_toml, ctx.file._host_fingerprint, lam_bin, runner, corpus, problems],
        transitive = [_collect_lam_srcs(ctx.attr.deps)],
    )
    runfiles = ctx.runfiles(transitive_files = runfiles_depset).merge(
        ctx.attr._runner[DefaultInfo].default_runfiles,
    )
    return [DefaultInfo(
        executable = exe,
        runfiles = runfiles,
    )]

lam_corpus_test = rule(
    implementation = _lam_corpus_test_impl,
    test = True,
    attrs = {
        "corpus": attr.label(allow_single_file = [".lay"], mandatory = True),
        "problems": attr.label(allow_single_file = [".json"], mandatory = True),
        "deps": attr.label_list(providers = [LamLibraryInfo]),
        "backend": attr.string(
            default = "vm",
            values = ["vm", "c", "c-emu", "metal", "both", "all"],
        ),
        "_lam": attr.label(
            default = Label("@lam_compiler//:lam"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_laminate_toml": attr.label(
            default = Label("//:laminate.toml"),
            allow_single_file = True,
        ),
        "_host_fingerprint": attr.label(
            default = Label("@lam_host_toolchain//:fingerprint.txt"),
            allow_single_file = True,
        ),
        "_runner": attr.label(
            default = Label("//crates/lam-devtools:lam_test_runner"),
            executable = True,
            cfg = "target",
        ),
    },
)

def _lam_grad_test_impl(ctx):
    exe = ctx.actions.declare_file(ctx.label.name + "_run.sh")
    lam_bin = ctx.executable._lam
    runner = ctx.executable._runner
    corpus = ctx.file.corpus
    problems = ctx.file.problems

    _write_runfiles_launcher(ctx, exe, [
        'exec "$WS/{runner}" grad --lam {lam} --corpus {corpus} --problems {problems} --backend {backend}'.format(
            runner = runner.short_path,
            lam = _shell_quote(lam_bin.short_path),
            corpus = _shell_quote(corpus.short_path),
            problems = _shell_quote(problems.short_path),
            backend = _shell_quote(ctx.attr.backend),
        ),
    ])

    runfiles_depset = depset(
        direct = [ctx.file._laminate_toml, ctx.file._host_fingerprint, lam_bin, runner, corpus, problems],
        transitive = [_collect_lam_srcs(ctx.attr.deps)],
    )
    runfiles = ctx.runfiles(transitive_files = runfiles_depset).merge(
        ctx.attr._runner[DefaultInfo].default_runfiles,
    )
    return [DefaultInfo(
        executable = exe,
        runfiles = runfiles,
    )]

lam_grad_test = rule(
    implementation = _lam_grad_test_impl,
    test = True,
    attrs = {
        "corpus": attr.label(allow_single_file = [".lay"], mandatory = True),
        "problems": attr.label(allow_single_file = [".json"], mandatory = True),
        "deps": attr.label_list(providers = [LamLibraryInfo]),
        "backend": attr.string(default = "c", values = ["vm", "c", "c-emu", "metal"]),
        "_lam": attr.label(
            default = Label("@lam_compiler//:lam"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_laminate_toml": attr.label(
            default = Label("//:laminate.toml"),
            allow_single_file = True,
        ),
        "_host_fingerprint": attr.label(
            default = Label("@lam_host_toolchain//:fingerprint.txt"),
            allow_single_file = True,
        ),
        "_runner": attr.label(
            default = Label("//crates/lam-devtools:lam_test_runner"),
            executable = True,
            cfg = "target",
        ),
    },
)

def _lam_compile_only_test_impl(ctx):
    exe = ctx.actions.declare_file(ctx.label.name + "_run.sh")
    lam_bin = ctx.executable._lam
    runner = ctx.executable._runner
    corpus = ctx.file.corpus

    _write_runfiles_launcher(ctx, exe, [
        'exec "$WS/{runner}" compile_only --lam {lam} --corpus {corpus} --backend {backend}'.format(
            runner = runner.short_path,
            lam = _shell_quote(lam_bin.short_path),
            corpus = _shell_quote(corpus.short_path),
            backend = _shell_quote(ctx.attr.backend),
        ),
    ])

    runfiles_depset = depset(
        direct = [ctx.file._laminate_toml, ctx.file._host_fingerprint, lam_bin, runner, corpus],
        transitive = [_collect_lam_srcs(ctx.attr.deps)],
    )
    runfiles = ctx.runfiles(transitive_files = runfiles_depset).merge(
        ctx.attr._runner[DefaultInfo].default_runfiles,
    )
    return [DefaultInfo(
        executable = exe,
        runfiles = runfiles,
    )]

lam_compile_only_test = rule(
    implementation = _lam_compile_only_test_impl,
    test = True,
    attrs = {
        "corpus": attr.label(allow_single_file = [".lay"], mandatory = True),
        "deps": attr.label_list(providers = [LamLibraryInfo]),
        "backend": attr.string(default = "vm", values = ["vm", "c"]),
        "_lam": attr.label(
            default = Label("@lam_compiler//:lam"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_laminate_toml": attr.label(
            default = Label("//:laminate.toml"),
            allow_single_file = True,
        ),
        "_host_fingerprint": attr.label(
            default = Label("@lam_host_toolchain//:fingerprint.txt"),
            allow_single_file = True,
        ),
        "_runner": attr.label(
            default = Label("//crates/lam-devtools:lam_test_runner"),
            executable = True,
            cfg = "target",
        ),
    },
)

# ---------------------------------------------------------------------------
# 5. lam_py_test & lam_py_binary (with automatic LAM_BIN & LAM_PREBUILT_MANIFEST)
# ---------------------------------------------------------------------------

def _lam_py_common_impl(ctx):
    exe = ctx.actions.declare_file(ctx.label.name + "_run.sh")
    script = ctx.file.script

    kernels_list = []
    pipelines_list = []
    prebuilt_dirs = []
    for p in ctx.attr.prebuilt:
        info = p[LamPrebuiltInfo]
        prebuilt_dirs.append(info.dirs)
        for k in info.kernels.to_list():
            kernels_list.append({
                "corpus": k.corpus,
                "entry": k.entry,
                "dims": k.dims,
                "io_dtype": k.io_dtype,
                "allow_cli_dims": k.allow_cli_dims,
                "build_sim": k.build_sim,
                "has_metal": k.has_metal,
                "dir": k.dir_short_path,
            })
        for pl in info.pipelines.to_list():
            pipelines_list.append({
                "corpus": pl.corpus,
                "schedule": pl.schedule,
                "n_cells": pl.n_cells,
                "has_metal": pl.has_metal,
                "dir": pl.dir_short_path,
            })

    direct_files = [ctx.file._laminate_toml, ctx.file._host_fingerprint, ctx.executable._python3, script] + ctx.files.data
    body = []

    if ctx.attr.needs_lam:
        lam_bin = ctx.executable._lam
        direct_files.append(lam_bin)
        body.append('export LAM_BIN="$WS/{lam}"'.format(lam = lam_bin.short_path))

    if kernels_list or pipelines_list:
        manifest = ctx.actions.declare_file(ctx.label.name + "_prebuilt_manifest.json")
        ctx.actions.write(
            output = manifest,
            content = json.encode_indent({
                "kernels": kernels_list,
                "pipelines": pipelines_list,
            }) + "\n",
        )
        direct_files.append(manifest)
        body.append('export LAM_PREBUILT_MANIFEST="$WS/{m}"'.format(m = manifest.short_path))

    body.append('export LAMINATE_CACHE_DIR="${TEST_TMPDIR:-${TMPDIR:-/tmp}}/lam_cache"')
    body.append('export PYTHONDONTWRITEBYTECODE=1')

    for k, v in sorted(ctx.attr.env.items()):
        body.append("export {k}={v}".format(k = k, v = _shell_quote(v)))

    extra_args = " ".join([
        _shell_quote(a).replace("{TEST_TMPDIR}", "'\"${TEST_TMPDIR:-${TMPDIR:-/tmp}}\"'")
        for a in ctx.attr.script_args
    ])
    cmd = 'exec "$WS/{py}" "$WS/{script}"'.format(
        py = ctx.executable._python3.short_path,
        script = script.short_path,
    )
    if extra_args:
        cmd += " " + extra_args
    cmd += ' "$@"'
    body.append(cmd)

    _write_runfiles_launcher(ctx, exe, body)

    runfiles_depset = depset(
        direct = direct_files,
        transitive = [_collect_lam_srcs(ctx.attr.lam_deps)] + prebuilt_dirs,
    )
    return [DefaultInfo(
        executable = exe,
        runfiles = ctx.runfiles(transitive_files = runfiles_depset),
    )]

_LAM_PY_ATTRS = {
    "script": attr.label(allow_single_file = [".py"], mandatory = True),
    "script_args": attr.string_list(default = []),
    "data": attr.label_list(allow_files = True),
    "lam_deps": attr.label_list(providers = [LamLibraryInfo]),
    "prebuilt": attr.label_list(providers = [LamPrebuiltInfo]),
    "env": attr.string_dict(default = {}),
    "needs_lam": attr.bool(default = True),
    "_lam": attr.label(
        default = Label("@lam_compiler//:lam"),
        allow_single_file = True,
        executable = True,
        cfg = "exec",
    ),
    "_laminate_toml": attr.label(
        default = Label("//:laminate.toml"),
        allow_single_file = True,
    ),
    "_host_fingerprint": attr.label(
        default = Label("@lam_host_toolchain//:fingerprint.txt"),
        allow_single_file = True,
    ),
    "_python3": attr.label(
        default = Label("@lam_host_toolchain//:python3.sh"),
        allow_single_file = True,
        executable = True,
        cfg = "exec",
    ),
}

lam_py_test = rule(
    implementation = _lam_py_common_impl,
    test = True,
    attrs = _LAM_PY_ATTRS,
)

lam_py_binary = rule(
    implementation = _lam_py_common_impl,
    executable = True,
    attrs = _LAM_PY_ATTRS,
)

def _lam_fixture_check_test_impl(ctx):
    exe = ctx.actions.declare_file(ctx.label.name + "_run.sh")
    runner = ctx.executable._runner
    direct_files = [
        ctx.file._laminate_toml,
        ctx.file._host_fingerprint,
        ctx.executable._python3,
        runner,
    ] + ctx.files.data
    body = [
        'export PYTHON3_BIN="$WS/{py}"'.format(py = ctx.executable._python3.short_path),
        'export LAMINATE_CACHE_DIR="${TEST_TMPDIR:-${TMPDIR:-/tmp}}/lam_cache"',
        'export PYTHONDONTWRITEBYTECODE=1',
    ]
    if ctx.attr.needs_lam:
        lam_bin = ctx.executable._lam
        direct_files.append(lam_bin)
        body.append('export LAM_BIN="$WS/{lam}"'.format(lam = lam_bin.short_path))
    else:
        body.append('export LAM_BIN=""')

    extra_args = " ".join([_shell_quote(a) for a in ctx.attr.tool_args])
    cmd = 'exec "$WS/{runner}"'.format(runner = runner.short_path)
    if extra_args:
        cmd += " " + extra_args
    cmd += ' "$@"'
    body.append(cmd)

    _write_runfiles_launcher(ctx, exe, body)

    runfiles_depset = depset(
        direct = direct_files,
        transitive = [_collect_lam_srcs(ctx.attr.lam_deps)],
    )
    runfiles = ctx.runfiles(transitive_files = runfiles_depset).merge(
        ctx.attr._runner[DefaultInfo].default_runfiles,
    )
    return [DefaultInfo(
        executable = exe,
        runfiles = runfiles,
    )]

lam_fixture_check_test = rule(
    implementation = _lam_fixture_check_test_impl,
    test = True,
    attrs = {
        "tool_args": attr.string_list(default = []),
        "data": attr.label_list(allow_files = True),
        "lam_deps": attr.label_list(providers = [LamLibraryInfo]),
        "needs_lam": attr.bool(default = True),
        "_runner": attr.label(
            default = Label("//crates/lam-devtools:check_fixtures"),
            executable = True,
            cfg = "target",
        ),
        "_lam": attr.label(
            default = Label("@lam_compiler//:lam"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_laminate_toml": attr.label(
            default = Label("//:laminate.toml"),
            allow_single_file = True,
        ),
        "_host_fingerprint": attr.label(
            default = Label("@lam_host_toolchain//:fingerprint.txt"),
            allow_single_file = True,
        ),
        "_python3": attr.label(
            default = Label("@lam_host_toolchain//:python3.sh"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
    },
)

# ---------------------------------------------------------------------------
# 6. High-level macro: lam_corpus
# ---------------------------------------------------------------------------

def lam_corpus(
        name,
        lay,
        lam = None,
        problems = None,
        deps = [],
        has_grad = False,
        grad_slow = False,
        grad_local_only = False,
        has_c_emu = False,
        compile_only = False,
        vm_size = "small",
        c_size = "medium",
        metal_size = "medium",
        grad_size = "large",
        c_timeout = "moderate",
        grad_timeout = "long",
        has_lamp = False,
        lamp_metallib = "auto",
        extra_tags = []):
    """Declares a Laminate corpus library and its VM, C99, Metal, @grad, Rust, and optional `.lamp` targets."""
    srcs = [lay] + ([lam] if lam else [])
    lib_name = name + "_lib"

    lam_library(
        name = lib_name,
        srcs = srcs,
        deps = deps,
        visibility = ["//visibility:public"],
    )

    if compile_only:
        lam_compile_only_test(
            name = name + "_vm_test",
            corpus = lay,
            deps = [":" + lib_name],
            backend = "vm",
            tags = ["fast", "primal", "vm"] + extra_tags,
            size = "small",
        )
        lam_compile_only_test(
            name = name + "_c_test",
            corpus = lay,
            deps = [":" + lib_name],
            backend = "c",
            tags = ["primal", "c99"] + extra_tags,
            size = "medium",
        )
    else:
        if problems == None:
            fail("lam_corpus(%s) requires `problems` unless `compile_only = True`" % name)

        lam_corpus_test(
            name = name + "_vm_test",
            corpus = lay,
            problems = problems,
            deps = [":" + lib_name],
            backend = "vm",
            tags = ["fast", "primal", "vm"] + extra_tags,
            size = vm_size,
        )
        lam_corpus_test(
            name = name + "_c_test",
            corpus = lay,
            problems = problems,
            deps = [":" + lib_name],
            backend = "both",
            tags = ["primal", "c99"] + extra_tags,
            size = c_size,
            timeout = c_timeout,
        )
        lam_corpus_test(
            name = name + "_metal_test",
            corpus = lay,
            problems = problems,
            deps = [":" + lib_name],
            backend = "metal",
            # The host fingerprint doesn't identify the GPU, so never share Metal verdicts between machines.
            tags = ["metal", "no-sandbox", "exclusive-if-local", "no-remote-cache"] + extra_tags,
            size = metal_size,
            target_compatible_with = ["@platforms//os:macos"],
        )

        if has_c_emu:
            lam_corpus_test(
                name = name + "_c_emu_test",
                corpus = lay,
                problems = problems,
                deps = [":" + lib_name],
                backend = "c-emu",
                tags = ["c-emu", "c99"] + extra_tags,
                size = "large",
                timeout = "long" if c_timeout in ("short", "moderate") else c_timeout,
            )

        if has_grad:
            grad_tags = (
                ["grad"] +
                (["slow"] if grad_slow else []) +
                (["local_only"] if grad_local_only else []) +
                extra_tags
            )
            lam_grad_test(
                name = name + "_grad_test",
                corpus = lay,
                problems = problems,
                deps = [":" + lib_name],
                backend = "c",
                tags = grad_tags,
                size = grad_size,
                timeout = grad_timeout,
            )

    if has_lamp:
        lam_lamp_compile(
            name = name + "_lamp",
            bundle_name = name,
            corpus = lay,
            deps = [":" + lib_name],
            metallib = lamp_metallib,
            tags = ["manual"] + extra_tags,
            target_compatible_with = ["@platforms//os:macos"],
            visibility = ["//visibility:public"],
        )

    rust_crate_stem = name.replace("-", "_")
    lam_rust_codegen(
        name = name + "_rust_gen",
        bundle_name = rust_crate_stem,
        corpus = lay,
        deps = [":" + lib_name],
        tags = ["manual"] + extra_tags,
    )
    lam_rust_native_lib(
        name = name + "_rust_native",
        gen = ":" + name + "_rust_gen",
        is_macos = select({
            "@platforms//os:macos": True,
            "//conditions:default": False,
        }),
        tags = ["manual"] + extra_tags,
    )
    rust_library(
        name = name + "_rust",
        srcs = [":" + name + "_rust_gen"],
        crate_name = "lam_gen_" + rust_crate_stem,
        edition = "2024",
        tags = ["manual"] + extra_tags,
        visibility = ["//visibility:public"],
        deps = [
            "//bazel:lam_rt",
            ":" + name + "_rust_native",
        ],
    )
