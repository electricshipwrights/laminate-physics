#!/usr/bin/env python3
"""
Settled interFoam SDF forces as a body moves by a fraction of a grid cell.

A real hull or foil has the same drag wherever it sits on the grid, so the spread over shifts is numerical error.
Runs the coupled solver to 3.2 s, then averages 80 force samples up to 6.4 s. Example:

  python3 scripts/study_sdf_position.py wigley --scale 1 --axis y --shifts 0 0.25 0.5
  python3 scripts/study_sdf_position.py h105 --scale 2 --axis z --shifts 0 0.25 0.5 0.75 --mode les

Shifting along z also changes the depth of the body by that fraction of a cell.
Needs Metal. At scale 2 each shift takes several times longer than at scale 1.
"""
from __future__ import annotations

import argparse

import numpy as np

from lam_cli import find_lam_bin
from validate_interfoam_sdf import h105_strut_foils, report_foil_resolution
from validate_sdf_grid_convergence import ROOT, SETTLED_CASES, settled_sdf_forces


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=sorted(SETTLED_CASES))
    ap.add_argument("--scale", type=int, default=1, help="Grid refinement factor")
    ap.add_argument("--axis", choices="xyz", default="y")
    ap.add_argument("--shifts", type=float, nargs="+", default=[0.0, 0.25, 0.5], help="Shifts in cells")
    ap.add_argument("--mode", choices=("sa", "les"), default="sa")
    ap.add_argument("--poisson", type=int, default=12, help="Pressure sweeps per step")
    args = ap.parse_args()

    _, dx0, _, speed, _, _ = SETTLED_CASES[args.case]
    is_foil = args.case == "h105"
    if is_foil:
        foil = h105_strut_foils()[0]
        report_foil_resolution(0.5 * (foil.chord_root + foil.chord_tip), dx0 / args.scale)

    results = []
    for shift, drag, lift, (first, second), dvol, _dvol_win in settled_sdf_forces(
        find_lam_bin(ROOT), args.case, args.scale, args.shifts, args.axis, args.mode, args.poisson,
    ):
        results.append((drag, lift))
        line = f"{args.case} {args.scale}x {args.mode} {args.axis}+{shift:<5} drag {drag:7.2f} N (halves {first:.2f} / {second:.2f})"
        if is_foil:
            line += f"  lift {lift:7.1f} N  L/D {lift / drag:.3f}"
        else:
            line += f"  Ct {drag / (0.5 * 1000.0 * speed ** 2 * 0.931):.5f}"
        print(line + f"  dVol {dvol:.2f}%", flush=True)

    drags, lifts = np.array(results).T
    for name, vals in [("drag", drags)] + ([("lift", lifts)] if is_foil else []):
        lo, hi = vals.min(), vals.max()
        print(f"{name} range {lo:.2f} to {hi:.2f} N" + (f", spread {100 * (hi / lo - 1):.1f}%" if lo > 0.0 else ""))


if __name__ == "__main__":
    main()
