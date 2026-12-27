"""Bazel rule for the native (Swift) `.lamp` plugin in this package."""

def _swift_lamp_impl(ctx):
    out_dir = ctx.actions.declare_directory(ctx.attr.bundle_name + ".lamp")
    script = ctx.file.script

    # SwiftPM keeps its build directory and caches under a temporary directory, so the action
    # writes nothing outside its declared output. It runs unsandboxed because SwiftPM needs the
    # host toolchain (and nests its own sandbox otherwise).
    command = """
set -eu
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
export SCRATCH="$scratch/build"
export SWIFT_BUILD_FLAGS="--disable-sandbox --cache-path $scratch/cache --config-path $scratch/config --security-path $scratch/security"
export CLANG_MODULE_CACHE_PATH="$scratch/clang-module-cache"
sh "{script}" "$PWD/{out}" > "$scratch/log" 2>&1 || {{ cat "$scratch/log"; exit 1; }}
""".format(script = script.path, out = out_dir.path)
    ctx.actions.run_shell(
        inputs = ctx.files.srcs + [script],
        outputs = [out_dir],
        command = command,
        use_default_shell_env = True,
        execution_requirements = {"no-sandbox": "1", "no-remote": "1"},
        mnemonic = "SwiftLampBuild",
        progress_message = "Building %s.lamp (Swift plugin)" % ctx.attr.bundle_name,
    )
    return [DefaultInfo(files = depset([out_dir]))]

swift_lamp = rule(
    implementation = _swift_lamp_impl,
    doc = "Builds a SwiftPM package into a `.lamp` bundle directory (libkernels.dylib, kernels.metal, manifest.json).",
    attrs = {
        "bundle_name": attr.string(mandatory = True),
        "srcs": attr.label_list(allow_files = True, mandatory = True),
        "script": attr.label(allow_single_file = True, mandatory = True),
    },
)
