#!/usr/bin/env bash
# Sync shared WebGL2 SDF raymarcher modules from web/sdf-raymarch/src/ -> docs/viewer/
# and verify JavaScript syntax.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/web/sdf-raymarch/src"
DST="$ROOT/docs/viewer"
SHARED=(raymarch_gl.js sdf_brick.js shaders.js trace_6dof.js)

for f in "${SHARED[@]}"; do
  cp "$SRC/$f" "$DST/$f"
done

node --check "$DST"/*.js
echo "Synced ${#SHARED[@]} shared viewer modules to docs/viewer/ and passed syntax checks."
