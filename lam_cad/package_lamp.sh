#!/bin/sh
# Build cad_import.lamp: libkernels.dylib (the Swift plugin), kernels.metal, manifest.json and
# guide.md (cad_import.guide.md, the agent-facing guide Lam Studio serves).
#   usage: lam_cad/package_lamp.sh [OUT_DIR]     (default: lam_cad/.build/cad_import.lamp)
# SCRATCH overrides SwiftPM's build directory (Bazel points it at a temporary directory).
set -eu
pkg="$(cd "$(dirname "$0")" && pwd -P)"
out="${1:-$pkg/.build/cad_import.lamp}"
scratch="${SCRATCH:-$pkg/.build}"
swift build -c release --package-path "$pkg" --scratch-path "$scratch" ${SWIFT_BUILD_FLAGS:-}
bin="$(swift build -c release --package-path "$pkg" --scratch-path "$scratch" ${SWIFT_BUILD_FLAGS:-} --show-bin-path)"
rm -rf "$out"
mkdir -p "$out"
"$bin/cad-import" --write-lamp "$out"
lib="$bin/libkernels.dylib"
[ -f "$lib" ] || lib="$bin/libkernels.so"
cp "$lib" "$out/"
cp "$pkg/cad_import.guide.md" "$out/guide.md"
echo "wrote $out"
