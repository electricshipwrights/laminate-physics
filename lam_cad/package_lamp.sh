#!/bin/sh
# Build cad_import.lamp: libkernels.dylib (the Swift plugin), kernels.metal, manifest.json and
# guide.md (cad_import.guide.md, the agent-facing guide Lam Studio serves).
#   usage: lam_cad/package_lamp.sh [OUT_DIR]     (default: lam_cad/.build/cad_import.lamp)
# SCRATCH overrides SwiftPM's build directory. SWIFT_STATE names a directory for SwiftPM's caches,
# configuration and security state, and turns its own sandbox off; Bazel sets both to a
# temporary directory so the build writes nothing outside its output.
set -eu
pkg="$(cd "$(dirname "$0")" && pwd -P)"
out="${1:-$pkg/.build/cad_import.lamp}"
scratch="${SCRATCH:-$pkg/.build}"
# The extra flags are kept as positional parameters, so a path with spaces stays one argument.
set --
if [ -n "${SWIFT_STATE:-}" ]; then
    set -- --disable-sandbox --cache-path "$SWIFT_STATE/cache" --config-path "$SWIFT_STATE/config" --security-path "$SWIFT_STATE/security"
fi
swift build -c release --package-path "$pkg" --scratch-path "$scratch" "$@"
bin="$(swift build -c release --package-path "$pkg" --scratch-path "$scratch" "$@" --show-bin-path)"
rm -rf "$out"
mkdir -p "$out"
"$bin/cad-import" --write-lamp "$out"
lib="$bin/libkernels.dylib"
[ -f "$lib" ] || lib="$bin/libkernels.so"
cp "$lib" "$out/"
cp "$pkg/cad_import.guide.md" "$out/guide.md"
echo "wrote $out"
