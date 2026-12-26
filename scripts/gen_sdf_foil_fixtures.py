#!/usr/bin/env python3
"""Generates `lam_sdf_foil/problems.json` from `scripts/sdf_foil_py.py` & `scripts/sdf_brick_py.py`.

Covers:
  1. 2D analytic H105 section (`h105_sdf2_f64`, `h105_sdf2_f32`, `@grad h105_band_area_f64`)
  2. 3D finite-span foil planform + OBB early-out (`h105_foil3d_sample_f64`, `h105_foil3d_chi_f32`,
     `@grad h105_foil3d_volume_f64`)
  3. Hybrid two-level `SDFBrick` hull + 4 analytic H105 foils/struts CSG (`h105_craft_sample_f64`,
     `h105_craft_chi_f32`, `@grad h105_craft_volume_f64`)
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from sdf_brick_py import build_two_level_brick_py  # noqa: E402
from sdf_foil_py import (  # noqa: E402
    Foil3D,
    H105,
    eval_two_level_craft_py,
    lam_params,
    sdf_kernel,
    smoothstep_chi_py,
)


def pair(a, b):
    return {"pair": [a, b]}


def rtuple(*xs):
    acc = xs[-1]
    for x in reversed(xs[:-1]):
        acc = pair(x, acc)
    return acc


def jint(n: int):
    return {"int": int(n)}


def vec3(v):
    return rtuple(float(v[0]), float(v[1]), float(v[2]))


def quat2x2(q):
    return pair(pair(float(q[0]), float(q[1])), pair(float(q[2]), float(q[3])))


def pack_pose(cg, pivot, quat, demi_off):
    return rtuple(vec3(cg), vec3(pivot), quat2x2(quat), float(demi_off))


def pack_foil3d(f: Foil3D):
    sec = rtuple(*lam_params(f.section_kwargs))
    pf = rtuple(
        f.span_min, f.span_max, f.chord_root, f.chord_tip,
        f.sweep_tip, f.dihedral_tip, f.twist_root, f.twist_tip,
        f.d_thickness_tip, f.d_camber_tip, f.tip_radius, bool(f.cap_min),
    )
    return rtuple(
        sec, pf, vec3(f.mount_origin), quat2x2(f.mount_quat),
        jint(f.sym_axis), float(f.sym_value), float(f.demi_off),
        jint(f.csg_op), float(f.smooth_k), bool(f.active),
    )


def pack_two_level_dims(bk: dict):
    fnx, fny, fnz = bk["fine_dims"]
    bdx, bdy, bdz = bk["block_dims"]
    cnx, cny, cnz = bk["coarse_dims"]
    return rtuple(
        jint(fnx), jint(fny), jint(fnz),
        jint(bk["block_size"]),
        jint(bdx), jint(bdy), jint(bdz),
        jint(cnx), jint(cny), jint(cnz),
        jint(bk["sym_axis"]),
    )


def pack_two_level_geom(bk: dict):
    return rtuple(
        vec3(bk["fine_origin"]),
        vec3(bk["fine_spacing"]),
        vec3(bk["coarse_origin"]),
        vec3(bk["coarse_spacing"]),
        float(bk["sym_value"]),
    )


def euler_to_quat(roll: float, pitch: float, yaw: float):
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


SECTIONS = {
    "baseline": {},
    "thick18_camber4": dict(thickness=0.18, camber=0.04, xCamber=0.75),
    "te_thick_1pct": dict(thickness=0.12, teThickness=0.01),
    # Thin open-TE cambered section: guards F32 cancellation-free TE segment normal (would err ~1.6e-4 if pL-pU canceled).
    "te_thick_thin": dict(thickness=0.12, camber=0.025, teThickness=0.0002),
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
    pts += [(-0.004, 0.0), (-0.002, 0.01), (0.002, -0.006), (1.01, 0.0), (1.005, 0.004), (0.995, -0.003)]
    if sec.teThickness > 0.0:
        # Directly behind the open TE segment (exercises `useSeg == true` even for thin TE thicknesses).
        p_u, p_l, _, _, n_seg = sec.te_meta()
        mid = (0.5 * (p_u[0] + p_l[0]), 0.5 * (p_u[1] + p_l[1]))
        pts += [
            (mid[0] + 0.0005 * n_seg[0], mid[1] + 0.0005 * n_seg[1]),
            (mid[0] + 0.002 * n_seg[0], mid[1] + 0.002 * n_seg[1]),
        ]
    pts += [(0.934, -1.356), (0.966, -1.049), (2.63, -23.73), (1.002, -2.022), (0.990, -1.988), (-3.0, 2.0),
            (12.0, 0.5), (1.2049, -4.8544), (0.8895, -2.0569), (0.8822, -1.9590), (1.7287, -18.7969)]
    for a, r in zip(rng.uniform(0, 2 * math.pi, 3), rng.uniform(2, 40, 3)):
        pts.append((0.5 + r * math.cos(a), r * math.sin(a)))
    return pts


def sdf_problem(name, dtype, tol, rng, max_dispatches, max_w_dyn, g3_budget=None):
    tests = []
    for key, kw in SECTIONS.items():
        sec = H105(**kw)
        pts = query_points(sec, rng)
        out = []
        for q in pts:
            phi, g, _ = sdf_kernel(sec, q)
            out.append(rtuple(phi, g[0], g[1]))
        tests.append({"in": [[pair(*q) for q in pts], rtuple(*lam_params(kw))], "out": out})
    prob = {"id": name, "tol": tol, "max_dispatches": max_dispatches, "max_w_dyn": max_w_dyn}
    if g3_budget:
        prob["g3_budget"] = g3_budget
    prob["tests"] = tests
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
        pts = []
        for u in rng.uniform(-0.9, 0.9, 10):
            x, z = sec.P(float(u))
            pts.append((x + rng.normal(0, 0.004), z + rng.normal(0, 0.004)))
        eps = 0.02
        tests.append({"in": [[pair(*q) for q in pts], rtuple(*lam_params(kw)), eps],
                      "out": band_area(sec, pts, eps)})
    return {"id": "h105_band_area_f64", "tol": 1e-11, "max_dispatches": 3, "max_w_dyn": 19750, "tests": tests}


# ---------------------------------------------------------------- 3D foil & hybrid craft fixtures

def make_demo_foils():
    q_strut = euler_to_quat(-0.5 * math.pi, 0.0, 0.0)  # +y_foil -> -z_body (descending vertical strut)
    main_wing = Foil3D(
        section_kwargs=dict(thickness=0.12, camber=0.024, xCamber=0.62),
        span_min=0.0, span_max=0.60,
        chord_root=0.26, chord_tip=0.15,
        sweep_tip=0.14, dihedral_tip=0.06,
        twist_root=math.radians(3.0), twist_tip=math.radians(-1.0),
        d_thickness_tip=-0.02, d_camber_tip=-0.006,
        tip_radius=0.006, cap_min=False,
        mount_origin=(0.05, 0.0, -0.42), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.035, active=True,
    )
    t_strut = Foil3D(
        section_kwargs=dict(thickness=0.12, camber=0.0, teThickness=0.005),
        span_min=0.0, span_max=0.44,
        chord_root=0.20, chord_tip=0.16,
        sweep_tip=0.03, dihedral_tip=0.0,
        twist_root=0.0, twist_tip=0.0,
        tip_radius=0.004, cap_min=True,
        mount_origin=(0.08, 0.0, 0.02), mount_quat=q_strut,
        sym_axis=-1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.03, active=True,
    )
    aft_stab = Foil3D(
        section_kwargs=dict(thickness=0.10, camber=0.012),
        span_min=0.0, span_max=0.30,
        chord_root=0.14, chord_tip=0.10,
        sweep_tip=0.05, dihedral_tip=0.0,
        twist_root=math.radians(-1.5), twist_tip=math.radians(-1.5),
        tip_radius=0.003, cap_min=False,
        mount_origin=(0.65, 0.0, -0.35), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0,
        csg_op=0, smooth_k=0.0, active=False,
    )
    inactive = Foil3D(active=False)
    return main_wing, t_strut, aft_stab, inactive


def foil3d_problems(rng):
    main_wing, t_strut, _, _ = make_demo_foils()
    pose_id = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)
    pose_rot = ((0.05, -0.02, 0.03), (0.02, 0.0, -0.01), euler_to_quat(0.08, -0.05, 0.04), 0.0)

    # Points spanning near-foil, root centerline (y=0), port mirror (y<0), rounded tip, and far-field OBB skip.
    pts_wing = [
        (0.14, 0.0, -0.42), (0.18, 0.25, -0.39), (0.22, -0.25, -0.40), (0.30, 0.58, -0.35),
        (0.10, 0.15, -0.44), (0.26, 0.42, -0.37), (0.04, 0.08, -0.41), (0.38, 0.65, -0.32),
        (1.80, 0.20, 0.50), (-1.50, -1.20, -1.20),
    ]
    pts_strut = [
        (0.14, 0.0, -0.20), (0.16, 0.015, -0.22), (0.16, -0.015, -0.22), (0.12, 0.0, -0.42),
        (0.28, 0.02, -0.10), (0.07, -0.01, -0.35), (-1.2, 0.9, 0.6), (1.5, -0.8, -0.9),
    ]

    sample_tests = []
    chi_tests = []
    eps = 0.035
    for foil, pose, pts in [(main_wing, pose_id, pts_wing), (t_strut, pose_rot, pts_strut)]:
        cg, piv, quat, demi = pose
        out_s = []
        out_c = []
        for p in pts:
            phi, g = foil.eval_world(cg, piv, quat, p)
            out_s.append(pair(phi, vec3(g)))
            out_c.append(smoothstep_chi_py(phi, eps))
        sample_tests.append({"in": [[vec3(p) for p in pts], pack_foil3d(foil), pack_pose(*pose)], "out": out_s})
        chi_tests.append({"in": [[vec3(p) for p in pts], pack_foil3d(foil), pack_pose(*pose), eps], "out": out_c})

    # Smooth @grad volume test: points inside the smoothstep band (away from y=0 mirror & tip corners)
    # plus 2 far-field OBB-skipped points (zero cotangent, verifies early-out under @grad).
    vol_pts = [
        (0.15, 0.14, -0.395), (0.20, 0.28, -0.382), (0.24, 0.42, -0.365),
        (0.18, -0.22, -0.422), (0.12, 0.34, -0.405), (0.28, 0.48, -0.378),
        (0.21, 0.19, -0.432), (0.16, -0.36, -0.372),
        (2.40, 1.30, 0.80), (-2.10, -1.50, -1.40),
    ]
    vol_eps = 0.04
    vol_out = 0.0
    for p in vol_pts:
        phi, _ = main_wing.eval_world(pose_rot[0], pose_rot[1], pose_rot[2], p)
        chi = smoothstep_chi_py(phi, vol_eps)
        vol_out += chi * (1.0 + 0.2 * p[0] - 0.1 * p[2])
    vol_tests = [{
        "in": [[vec3(p) for p in vol_pts], pack_foil3d(main_wing), pack_pose(*pose_rot), vol_eps],
        "out": vol_out,
    }]

    return [
        {"id": "h105_foil3d_sample_f64", "tol": 1e-8, "max_dispatches": 1, "max_w_dyn": 19300, "tests": sample_tests},
        {
            "id": "h105_foil3d_chi_f32",
            "tol": 5e-5,
            "max_dispatches": 1,
            "max_w_dyn": 2200,
            "g3_budget": "F32 3D H105 Newton foot point + smoothstep chi(phi, eps)",
            "tests": chi_tests,
        },
        {"id": "h105_foil3d_volume_f64", "tol": 1e-10, "max_dispatches": 3, "max_w_dyn": 22650, "tests": vol_tests},
    ]


def hybrid_craft_problems():
    # Compact two-level hull SDFBrick (fast G4 central-FD across all pool + coarse + foil coords).
    hull_fn = lambda x, y, z: math.hypot(x / 1.0, math.hypot(y / 0.24, (z - 0.04) / 0.16)) - 0.42
    bk = build_two_level_brick_py(
        exact_fn=hull_fn,
        fine_dims=(4, 4, 4),
        fine_origin=(-0.55, 0.0, -0.22),
        fine_spacing=(0.38, 0.16, 0.16),
        coarse_dims=(4, 4, 4),
        coarse_origin=(-1.1, 0.0, -0.55),
        coarse_spacing=(0.75, 0.40, 0.40),
        block_size=2,
        band=0.14,
        sym_axis=1,
        sym_value=0.0,
    )
    main_wing, t_strut, aft_stab, inactive = make_demo_foils()
    foils4 = [main_wing, t_strut, aft_stab, inactive]
    pose = ((0.02, -0.01, 0.01), (0.0, 0.0, 0.0), euler_to_quat(0.04, -0.03, 0.02), 0.0)
    cg, piv, quat, demi = pose

    # Points covering: hull fine band, hull-strut fillet, strut-foil T-junction fillet, wing tip,
    # port mirror wing, and far-field (both OBB-skipped and coarse-brick fallback).
    pts_sample = [
        (0.0, 0.12, -0.06),      # hull fine band
        (0.14, 0.04, -0.05),     # hull-strut fillet
        (0.15, 0.03, -0.40),     # strut-foil T-junction fillet
        (0.20, 0.30, -0.39),     # starboard main wing
        (0.20, -0.30, -0.39),    # port mirrored main wing
        (0.16, 0.01, -0.24),     # mid vertical strut
        (0.32, 0.56, -0.35),     # near wingtip
        (1.60, 0.90, 0.40),      # far-field (OBB skipped)
        (-1.40, -0.80, -0.90),   # far-field (OBB skipped)
    ]
    eps = 0.045
    out_s = []
    out_c = []
    for p in pts_sample:
        phi, g = eval_two_level_craft_py(bk, cg, piv, quat, demi, foils4, p, use_obb_skip=True)
        out_s.append(pair(phi, vec3(g)))
        out_c.append(smoothstep_chi_py(phi, eps))

    packed_foils = [pack_foil3d(f) for f in foils4]
    common_in = [
        [float(x) for x in bk["pool_f64"]],
        [jint(int(s)) for s in bk["slots"]],
        [float(x) for x in bk["coarse_f64"]],
        [vec3(p) for p in pts_sample],
        pack_two_level_dims(bk),
        pack_two_level_geom(bk),
        pack_pose(*pose),
        packed_foils,
    ]

    # Smooth @grad volume points (submerged z < 0, spanning hull band, strut-hull fillet, T-junction,
    # wing band, and 2 OBB-skipped far-field points).
    pts_vol = [
        (-0.18, 0.13, -0.055),
        (0.14, 0.045, -0.065),
        (0.16, 0.035, -0.385),
        (0.21, 0.28, -0.388),
        (0.19, -0.24, -0.418),
        (0.15, 0.018, -0.23),
        (1.90, 1.10, -0.20),
        (-1.80, -1.20, -0.30),
    ]
    vol_eps = 0.05
    vol_out = 0.0
    for p in pts_vol:
        phi, _ = eval_two_level_craft_py(bk, cg, piv, quat, demi, foils4, p, use_obb_skip=True)
        chi = smoothstep_chi_py(phi, vol_eps)
        sub_w = max(0.0, min(1.0, 0.5 - p[2] / (2.0 * vol_eps)))
        vol_out += chi * sub_w * (1.0 + 0.15 * p[0])

    vol_in = [
        [float(x) for x in bk["pool_f64"]],
        [jint(int(s)) for s in bk["slots"]],
        [float(x) for x in bk["coarse_f64"]],
        [vec3(p) for p in pts_vol],
        pack_two_level_dims(bk),
        pack_two_level_geom(bk),
        pack_pose(*pose),
        packed_foils,
        vol_eps,
    ]

    return [
        {
            "id": "h105_craft_sample_f64",
            "tol": 1e-8,
            "max_dispatches": 1,
            "max_w_dyn": 44050,
            "tests": [{"in": common_in, "out": out_s}],
        },
        {
            "id": "h105_craft_chi_f32",
            "tol": 5e-5,
            "max_dispatches": 1,
            "max_w_dyn": 4820,
            "g3_budget": "F32 hybrid TwoLevelBrick + 3D H105 CSG smoothstep chi",
            "tests": [{"in": common_in + [eps], "out": out_c}],
        },
        {
            "id": "h105_craft_volume_f64",
            "tol": 1e-10,
            "max_dispatches": 5,
            "max_w_dyn": 845,
            "tests": [{"in": vol_in, "out": vol_out}],
        },
    ]


def main():
    rng = np.random.default_rng(105)
    problems = [
        sdf_problem("h105_sdf2_f64", "f64", 1e-8, rng, max_dispatches=1, max_w_dyn=19500),
        sdf_problem("h105_sdf2_f32", "f32", 5e-5, rng, max_dispatches=1, max_w_dyn=3550,
                    g3_budget="F32 Newton foot point on a curved section: phi agrees to ~4e-8, the gradient "
                              "(unit normal at the foot point) to ~2.3e-5 at the leading edge, from u* rounding times "
                              "curvature (218/chord)"),
        band_problem(rng),
    ] + foil3d_problems(rng) + hybrid_craft_problems()

    path = os.path.join(ROOT, "lam_sdf_foil", "problems.json")
    with open(path, "w") as f:
        json.dump(problems, f, indent=2)
        f.write("\n")
    print(f"wrote {path}: " + ", ".join(f"{p['id']} ({len(p['tests'])} tests)" for p in problems))


if __name__ == "__main__":
    main()
