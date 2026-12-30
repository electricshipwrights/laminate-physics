#!/bin/sh
# Regenerate the CAD fixtures in lam_cad/fixtures from our own geometry.
#   STEP / IGES: Open CASCADE's DRAWEXE (brew install opencascade)
#   3DM:         rhino3dm (pip install rhino3dm numpy); PYTHON picks the interpreter
set -eu
here="$(cd "$(dirname "$0")" && pwd -P)"
out="$here/../fixtures"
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
ls -l "$out"
