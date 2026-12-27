#!/bin/sh
# Regenerate the CAD fixtures in Tests/CadImportTests/Fixtures from our own geometry.
#   STEP / IGES: Open CASCADE's DRAWEXE (brew install opencascade)
#   3DM:         rhino3dm (pip install rhino3dm numpy); PYTHON picks the interpreter
set -eu
here="$(cd "$(dirname "$0")" && pwd -P)"
out="$here/../Tests/CadImportTests/Fixtures"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
(cd "$work" && DRAWEXE -b -f "$here/gen_fixtures.tcl" > draw.log 2>&1) || { cat "$work/draw.log"; exit 1; }
"${PYTHON:-python3}" "$here/gen_fixtures_3dm.py" "$work"
# The IGES writer records the login name of whoever ran it; keep it out of the repository.
for f in "$work"/*.igs; do
  LC_ALL=C awk -v user="$(id -un)" '{
    n = length(user); needle = n "H" user; i = index($0, needle)
    if (i > 0) { pad = sprintf("%" n "s", ""); gsub(/ /, "x", pad); $0 = substr($0, 1, i - 1) n "H" pad substr($0, i + length(needle)) }
    print
  }' "$f" > "$f.tmp" && mv "$f.tmp" "$f"
done
cp "$work"/*.step "$work"/*.igs "$work"/*.3dm "$out/"
# The guide's worked example reads nsph.step as an array of byte values. If the file's size changes,
# update the buffer length in cad_import.guide.md (testGuideMatchesTheKernels checks both).
"${PYTHON:-python3}" - "$out/nsph.step" "$here/../cad_import.guide.data.json" <<'PY'
import sys
data = open(sys.argv[1], "rb").read()
rows = [", ".join(str(b) for b in data[i:i + 40]) for i in range(0, len(data), 40)]
open(sys.argv[2], "w").write('{"step": [\n  ' + ",\n  ".join(rows) + "\n]}\n")
PY
ls -l "$out"
