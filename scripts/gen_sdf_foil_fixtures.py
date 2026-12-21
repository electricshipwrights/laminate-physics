#!/usr/bin/env python3
"""Generates `lam_sdf_foil/problems.json` from the Python reference `scripts/sdf_foil_py.py`."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from sdf_foil_py import H105, lam_params, sdf_kernel  # noqa: E402


def pair(a, b):
    return {"pair": [a, b]}


def rtuple(*xs):
    acc = xs[-1]
    for x in reversed(xs[:-1]):
        acc = pair(x, acc)
    return acc


SECTIONS = {
    "baseline": {},
    "thick18_camber4": dict(thickness=0.18, camber=0.04, xCamber=0.75),
    "te_thick_1pct": dict(thickness=0.12, teThickness=0.01),
    "morphed_full": dict(thickness=0.11, xThickness=0.41, camber=0.022, xCamber=0.61, leRadius=0.0052,
                         teWedgeAngleDeg=11.0, leCamberAngleDeg=3.5, teCamberAngleDeg=-5.5),
    # Reflex camber: concave aft lower surface, several near-equal local feet far below it.
    "reflex": dict(thickness=0.12, camber=0.02, leCamberAngleDeg=-5.0, teCamberAngleDeg=5.0),
}


def query_points(sec, rng, n_near=24, n_far=12):
    pts = []
    for u in rng.uniform(-1.0, 1.0, n_near):
        x, z = sec.P(float(u))
        pts.append((x + rng.normal(0, 0.01), z + rng.normal(0, 0.01)))
    for q in np.column_stack([rng.uniform(-0.2, 1.2, n_far), rng.uniform(-0.25, 0.25, n_far)]):
        pts.append((float(q[0]), float(q[1])))
    # Leading-edge and trailing-edge neighbourhoods.
    pts += [(-0.004, 0.0), (-0.002, 0.01), (0.002, -0.006), (1.01, 0.0), (1.005, 0.004), (0.995, -0.003)]
    # Far field, including points from the PR #14 reviews: the old camber-line start, TE 2-cycles, Gauss-Newton
    # crawl below a concave aft surface, and a reflex-section sign flip.
    pts += [(0.934, -1.356), (0.966, -1.049), (2.63, -23.73), (1.002, -2.022), (0.990, -1.988), (-3.0, 2.0),
            (12.0, 0.5), (1.2049, -4.8544), (0.8895, -2.0569), (0.8822, -1.9590), (1.7287, -18.7969)]
    for a, r in zip(rng.uniform(0, 2 * math.pi, 3), rng.uniform(2, 40, 3)):
        pts.append((0.5 + r * math.cos(a), r * math.sin(a)))
    return pts


def sdf_problem(name, dtype, tol, rng, g3_budget=None):
    tests = []
    for key, kw in SECTIONS.items():
        sec = H105(**kw)
        pts = query_points(sec, rng)
        out = []
        for q in pts:
            phi, g, _ = sdf_kernel(sec, q)
            out.append(rtuple(phi, g[0], g[1]))
        tests.append({"in": [[pair(*q) for q in pts], rtuple(*lam_params(kw))], "out": out})
    prob = {"id": name, "tol": tol, "tests": tests}
    if g3_budget:
        prob["g3_budget"] = g3_budget
    return prob


def band_area(sec, pts, eps):
    total = 0.0
    for q in pts:
        phi = sdf_kernel(sec, q)[0]
        t = min(1.0, max(0.0, 0.5 - phi / (2 * eps)))
        total += t * t * (3 - 2 * t) * (1 + 0.3 * q[0])
    return total


def band_problem(rng):
    tests = []
    for key in ("baseline", "morphed_full"):
        kw = SECTIONS[key]
        sec = H105(**kw)
        # Points within the smoothing band of the surface, away from the TE corner, so the
        # functional is smooth for central finite differences.
        pts = []
        for u in rng.uniform(-0.9, 0.9, 10):
            x, z = sec.P(float(u))
            pts.append((x + rng.normal(0, 0.004), z + rng.normal(0, 0.004)))
        eps = 0.02
        tests.append({"in": [[pair(*q) for q in pts], rtuple(*lam_params(kw)), eps],
                      "out": band_area(sec, pts, eps)})
    return {"id": "h105_band_area_f64", "tol": 1e-11, "tests": tests}


def main():
    rng = np.random.default_rng(105)
    problems = [
        # df64 vs the 64-bit oracle: phi agrees to 1e-15; the gradient (foot-point normal) to ~1e-8 at the
        # leading edge, where curvature (218/chord) amplifies rounding in u*.
        sdf_problem("h105_sdf2_f64", "f64", 1e-8, rng),
        sdf_problem("h105_sdf2_f32", "f32", 5e-5, rng,
                    g3_budget="F32 Newton foot point on a curved section: phi agrees to ~4e-8, the gradient "
                              "(unit normal at the foot point) to ~2.3e-5 at the leading edge, from u* rounding times "
                              "curvature (218/chord)"),
        band_problem(rng),
    ]
    path = os.path.join(ROOT, "lam_sdf_foil", "problems.json")
    with open(path, "w") as f:
        json.dump(problems, f, indent=2)
        f.write("\n")
    print(f"wrote {path}: " + ", ".join(f"{p['id']} ({len(p['tests'])} tests)" for p in problems))


if __name__ == "__main__":
    main()
