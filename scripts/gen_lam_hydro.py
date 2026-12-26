#!/usr/bin/env python3
"""
Generates fixture (`lam_hydro/problems.json`) and GPU benchmark (`lam_hydro/bench_4096.json`)
JSON files for `lam_hydro/hydrostatics.lay` (the hand-written `.lam`/`.lay` sources are not
modified by this script).

Covers all 8 kernels: `g1_section_hydro`, `g2_hull_volume_cb`, `g3_equilibrium_zwl`,
`g4_pitched_hull_cb`, `g5_batch_2dof_eq`, `g6_free_trim_stability`, `m1_hull_hydro_bml`,
and `m2_hull_equilibrium`.
"""
import json
import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gen_hydro_benchmarks as ref


V_FIXED = 8
S_FIXED = 9


def pad_poly(poly, target_v=V_FIXED):
    assert len(poly) <= target_v
    return list(poly) + [list(poly[-1])] * (target_v - len(poly))


def rect_hull(hull, target_v=V_FIXED, target_s=None):
    st_list = [[st[0], pad_poly(st[1], target_v)] for st in hull]
    if target_s is not None:
        assert len(st_list) <= target_s
        st_list = st_list + [st_list[-1]] * (target_s - len(st_list))
    return st_list


def jpair(a, b):
    return {"pair": [a, b]}


def jtuple(items):
    return {"tuple": list(items)}


def jpoly(poly):
    return [jpair(float(p[0]), float(p[1])) for p in poly]


def jhull(hull, target_s=None):
    rh = rect_hull(hull, target_v=V_FIXED, target_s=target_s)
    return [jpair(float(st[0]), jpoly(st[1])) for st in rh]


def hull_bml_oracle(hull, phi, zwl):
    """Exact 64-bit closed-form M1 (Volume, CB, BM_L) oracle matching hydrostatics.lam."""
    vol, lcb, ycb, zcb = ref.hull_volume_cb(hull, phi, zwl)
    awp = mx = ixx0 = 0.0
    breadths = [(st[0], ref.section_waterplane(st[1], phi, zwl)[0]) for st in hull]
    for i in range(len(breadths) - 1):
        x0, b0 = breadths[i]
        x1, b1 = breadths[i + 1]
        if x1 <= x0:
            continue
        dx = x1 - x0
        awp += 0.5 * dx * (b0 + b1)
        mx += (dx / 6.0) * (b0 * (2.0 * x0 + x1) + b1 * (x0 + 2.0 * x1))
        ixx0 += (dx / 12.0) * (
            b0 * (3.0 * x0 * x0 + 2.0 * x0 * x1 + x1 * x1)
            + b1 * (x0 * x0 + 2.0 * x0 * x1 + 3.0 * x1 * x1)
        )
    if awp > 1e-12 and vol > 1e-12:
        xcf = mx / awp
        il = max(0.0, ixx0 - awp * xcf * xcf)
        bml = il / vol
    else:
        bml = 0.0
    return jpair(vol, jpair(jtuple([lcb, ycb, zcb]), bml))


def scale_hull(hull, s):
    return [[st[0] * s, [[p[0] * s, p[1] * s] for p in st[1]]] for st in hull]


def make_box_hull(length, beam, depth, n_stations, y_offset=0.0):
    hb = 0.5 * beam
    poly = [
        [y_offset - hb, 0.0],
        [y_offset + hb, 0.0],
        [y_offset + hb, depth],
        [y_offset - hb, depth],
    ]
    return [[length * i / (n_stations - 1), poly] for i in range(n_stations)]


def make_vwedge_hull(length, half_beam, depth, n_stations):
    poly = [[0.0, 0.0], [half_beam, depth], [-half_beam, depth]]
    return [[length * i / (n_stations - 1), poly] for i in range(n_stations)]


def hull_equilibrium_m2_oracle(hull, phi, lcg, kg, target_vol, m_y_ext_vol, zwl0, theta0):
    """Independent 64-bit 2D Newton-Raphson oracle for coupled `(zwl, theta)` equilibrium.

    Solves the physical equilibrium residuals directly (`V(zwl, theta) == target_vol` and
    `V * (x_b - x_g(theta)) == m_y_ext_vol`) using a central finite-difference 2x2 Jacobian
    and backtracking line search, completely independent of the kernel's fixed-point step.
    """
    xs = [st[0] for st in hull]
    hull_len = max(max(xs) - min(xs), 1e-6)
    v_scale = max(abs(target_vol), 1e-9)
    kg_cos_phi = kg * math.cos(phi)
    kg_sin_phi = kg * math.sin(phi)

    def residuals(z, th):
        vol, xb, yb, _ = ref.pitched_hull_cb(hull, phi, th, z)
        xg = lcg * math.cos(th) - kg_cos_phi * math.sin(th)
        return vol - target_vol, vol * (xb - xg) - m_y_ext_vol, yb

    z, th = float(zwl0), float(theta0)
    h = 1e-7
    rel = float("inf")
    for it in range(50):
        f1, f2, yb = residuals(z, th)
        rel = max(abs(f1) / v_scale, abs(f2) / (v_scale * hull_len))
        if rel <= 1e-14:
            return [z, th, yb - kg_sin_phi]
        f1_zp, f2_zp, _ = residuals(z + h, th)
        f1_zm, f2_zm, _ = residuals(z - h, th)
        f1_tp, f2_tp, _ = residuals(z, th + h)
        f1_tm, f2_tm, _ = residuals(z, th - h)
        j11 = (f1_zp - f1_zm) / (2.0 * h)
        j21 = (f2_zp - f2_zm) / (2.0 * h)
        j12 = (f1_tp - f1_tm) / (2.0 * h)
        j22 = (f2_tp - f2_tm) / (2.0 * h)
        det = j11 * j22 - j12 * j21
        if abs(det) < 1e-24:
            raise RuntimeError(f"Singular 2D Newton Jacobian at iter {it}: det={det}")
        dz = -(j22 * f1 - j12 * f2) / det
        dth = -(-j21 * f1 + j11 * f2) / det
        step = 1.0
        for _ in range(12):
            zn = z + step * dz
            thn = max(-0.7, min(0.7, th + step * dth))
            nf1, nf2, _ = residuals(zn, thn)
            nrel = max(abs(nf1) / v_scale, abs(nf2) / (v_scale * hull_len))
            if nrel < rel or step < 1e-3:
                z, th = zn, thn
                break
            step *= 0.5
    raise RuntimeError(f"2D Newton-Raphson failed to converge (rel={rel:.3e})")


def main():
    # Verify rectangular vertex padding preserves exact 2-DOF hydrostatics to < 1e-12
    skiff_rect = rect_hull(ref.CHINE_SKIFF)
    s_orig = ref.free_trim_stability(ref.CHINE_SKIFF, 3.3, 0.72, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
    s_rect = ref.free_trim_stability(skiff_rect, 3.3, 0.72, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
    for a, b in zip(s_orig, s_rect):
        assert abs(a - b) < 1e-12, f"Padding mismatch: {s_orig} vs {s_rect}"
    print("Rectangular tensor padding check passed (< 1e-12)!")

    # Independent 2D Newton-Raphson + closed-form exact values for m2_hull_equilibrium:
    cat_demihull = [[x, [[1.4, 0.0], [1.6, 0.0], [1.6, 2.0], [1.4, 2.0]]] for x in (0.0, 5.0, 10.0)]
    m2_t0_num = hull_equilibrium_m2_oracle(ref.BOX_BARGE, 0.0, 5.0, 0.8, 40.0, 0.0, 1.3, 0.04)
    assert max(abs(a - b) for a, b in zip(m2_t0_num, [1.0, 0.0, 0.0])) < 1e-13, m2_t0_num
    m2_t0 = [1.0, 0.0, 0.0]  # Exact closed-form: L=10, B=4, V=40 -> zwl=1.0, symmetric lcg=5.0 -> theta=0, gz=0

    m2_t1 = hull_equilibrium_m2_oracle(ref.BOX_BARGE, 0.0, 4.3, 1.1, 40.0, 0.0, 0.5, 0.0)
    assert abs(m2_t1[2]) < 1e-14, m2_t1
    m2_t1 = [m2_t1[0], m2_t1[1], 0.0]  # Exact gz=0 by port/starboard symmetry at phi=0

    m2_t2 = hull_equilibrium_m2_oracle(ref.VHULL, 0.15, 3.15, 0.85, 6.0, 0.35, 1.1, 0.0)

    m2_t3 = hull_equilibrium_m2_oracle(cat_demihull, 0.0, 5.2, 0.9, 2.0, 0.15, 0.8, 0.0)
    assert abs(m2_t3[2] - 1.5) < 1e-14, m2_t3
    m2_t3 = [m2_t3[0], m2_t3[1], 1.5]  # Exact gz=1.5 for wall-sided demihull centered at y=1.5 with phi=0

    # P1-9 light-draft V-wedge regressions (L=10, half_beam=2, depth=2, S=5):
    # T=0.05 symmetric (V=0.025) from deep guess zwl0=1.0, and T=0.02 trimmed + external moment (V=0.004)
    vwedge_5 = make_vwedge_hull(10.0, 2.0, 2.0, 5)
    m2_vw_005_num = hull_equilibrium_m2_oracle(vwedge_5, 0.0, 5.0, 0.8, 10.0 * 0.05**2, 0.0, 1.0, 0.0)
    assert max(abs(a - b) for a, b in zip(m2_vw_005_num, [0.05, 0.0, 0.0])) < 1e-13, m2_vw_005_num
    m2_vw_005 = [0.05, 0.0, 0.0]

    m2_vw_002_trim = hull_equilibrium_m2_oracle(vwedge_5, 0.0, 4.95, 0.8, 10.0 * 0.02**2, 0.0005, 0.5, 0.0)
    assert abs(m2_vw_002_trim[2]) < 1e-14, m2_vw_002_trim
    m2_vw_002_trim = [m2_vw_002_trim[0], m2_vw_002_trim[1], 0.0]

    problems = [
        {
            "id": "g1_section_hydro",
            "title": "Allocation-Free Submerged Section Area & Moments",
            "effect": "poly phi zwl -- (area, (my, mz))",
            "description": (
                "Given a closed CCW 2D section polygon array [(y_0, z_0), ...], heel angle phi (radians), "
                "and world waterline zwl: transform vertices into world (Y, Z) where Y = y*cos(phi) + z*sin(phi) "
                "and Z = -y*sin(phi) + z*cos(phi), shift Z' = Z - zwl, and integrate submerged (Z' <= 0) "
                "[area, my, mz] WITHOUT dynamic vertex lists: for each cyclic edge (P_i, P_{(i+1)%V}) via `dup 1 rotate`, "
                "clamp any endpoint with Z' > 0 onto its Z'=0 intercept (X_zero, 0.0) (contributing 0 if both Z' > 0), "
                "accumulate Green's theorem shoelace terms via `reduce`, unshift mz = mz_shifted + area*zwl, "
                "and return right-nested pair (area, (my, mz)) (or (0.0, (0.0, 0.0)) if area <= 0)."
            ),
            "max_dispatches": 4,
            "max_w_dyn": 225.0,
            "tests": [
                {"in": [jpoly(ref.BOX_SEC), 0.0, 1.0], "out": jtuple(ref.section_hydro(ref.BOX_SEC, 0.0, 1.0))},
                {"in": [jpoly(ref.BOX_SEC), 0.5, 0.2], "out": jtuple(ref.section_hydro(ref.BOX_SEC, 0.5, 0.2))},
                {"in": [jpoly(ref.BOX_SEC), 1.1, 0.5], "out": jtuple(ref.section_hydro(ref.BOX_SEC, 1.1, 0.5))},
                {"in": [jpoly(ref.V_SEC), 0.35, 1.1], "out": jtuple(ref.section_hydro(ref.V_SEC, 0.35, 1.1))},
                {"in": [jpoly(skiff_rect[4][1]), 0.0, 0.25], "out": jtuple(ref.section_hydro(skiff_rect[4][1], 0.0, 0.25))},
                {"in": [jpoly(skiff_rect[2][1]), 0.6, 0.45], "out": jtuple(ref.section_hydro(skiff_rect[2][1], 0.6, 0.45))},
            ],
        },
        {
            "id": "g2_hull_volume_cb",
            "title": "3D Multi-Station Volume & World Center of Buoyancy",
            "effect": "hull phi zwl -- (vol, (lcb, (ycb, zcb)))",
            "description": (
                "Given rectangularized 3D hull [(x_0, poly_0), ...], heel phi, and waterline zwl: "
                "map section hydrostatics across stations and integrate area(x), x*area(x), my(x), and mz(x) "
                "across adjacent station intervals via `0 1 slice`, `1 0 slice`, `zip`, and `reduce` (trapezoidal rule), "
                "returning (vol, (lcb, (ycb, zcb)))."
            ),
            "max_dispatches": 4,
            "max_w_dyn": 1050.0,
            "tests": [
                {"in": [jhull(ref.BOX_BARGE), 0.0, 1.0], "out": jtuple(ref.hull_volume_cb(ref.BOX_BARGE, 0.0, 1.0))},
                {"in": [jhull(ref.BOX_BARGE), 0.4, 0.3], "out": jtuple(ref.hull_volume_cb(ref.BOX_BARGE, 0.4, 0.3))},
                {"in": [jhull(ref.VHULL), 0.0, 1.0], "out": jtuple(ref.hull_volume_cb(ref.VHULL, 0.0, 1.0))},
                {"in": [jhull(skiff_rect), 0.0, 0.45], "out": jtuple(ref.hull_volume_cb(skiff_rect, 0.0, 0.45))},
                {"in": [jhull(skiff_rect), 0.5, 0.35], "out": jtuple(ref.hull_volume_cb(skiff_rect, 0.5, 0.35))},
            ],
        },
        {
            "id": "g3_equilibrium_zwl",
            "title": "Scale-Free 1-DOF Sinkage Equilibrium Solver",
            "effect": "hull phi target_vol -- zwl",
            "description": (
                "Given 3D hull, heel phi, and target_vol: compute [z_min, z_max] across all heeled hull vertices "
                "via `map`/`reduce` and solve for world waterline zwl where displaced volume equals target_vol "
                "(using a fixed 12-step `reduce` over `12 iota`; note float32 precision ~1e-6)."
            ),
            "max_dispatches": 1,
            "max_w_dyn": 2230.0,
            "tests": [
                {"in": [jhull(ref.BOX_BARGE, S_FIXED), 0.0, 40.0], "out": ref.equilibrium_zwl(ref.BOX_BARGE, 0.0, 40.0)},
                {"in": [jhull(ref.BOX_BARGE, S_FIXED), 0.6, 40.0], "out": ref.equilibrium_zwl(ref.BOX_BARGE, 0.6, 40.0)},
                {"in": [jhull(ref.BIG_BARGE, S_FIXED), 0.3, 960.0], "out": ref.equilibrium_zwl(ref.BIG_BARGE, 0.3, 960.0)},
                {"in": [jhull(skiff_rect, S_FIXED), 0.0, 3.2], "out": ref.equilibrium_zwl(skiff_rect, 0.0, 3.2)},
                {"in": [jhull(skiff_rect, S_FIXED), 0.75, 3.2], "out": ref.equilibrium_zwl(skiff_rect, 0.75, 3.2)},
                # Millimeter-scale regression (s=1.5e-3, L=15mm, targetVol=1.35e-7 m^3; compatible with G4 central-FD)
                {"in": [jhull(scale_hull(ref.BOX_BARGE, 1.5e-3), S_FIXED), 0.0, 40.0 * (1.5e-3 ** 3)], "out": ref.equilibrium_zwl(ref.BOX_BARGE, 0.0, 40.0) * 1.5e-3},
            ],
        },
        {
            "id": "g4_pitched_hull_cb",
            "title": "3D Heeled & Pitched Hull Volume and World Buoyancy Center",
            "effect": "hull phi theta zwl -- (vol, (xb, (yb, zb)))",
            "description": (
                "Given 3D hull, starboard heel phi (rad), bow-up pitch/trim theta (rad, |theta| < pi/2: "
                "X = x*cos(theta) - z1*sin(theta), Y = y1, Z = x*sin(theta) + z1*cos(theta)), and world waterline zwl: "
                "station x slices at z1 <= (zwl - x*sin(theta))/cos(theta). Integrate across stations and return "
                "(vol, (xb, (yb, zb))) in 3D world coordinates."
            ),
            "max_dispatches": 4,
            "max_w_dyn": 1840.0,
            "tests": [
                {"in": [jhull(ref.BOX_BARGE), 0.0, 0.0, 1.0], "out": jtuple(ref.pitched_hull_cb(ref.BOX_BARGE, 0.0, 0.0, 1.0))},
                {"in": [jhull(ref.BOX_BARGE), 0.0, 0.1, 1.4], "out": jtuple(ref.pitched_hull_cb(ref.BOX_BARGE, 0.0, 0.1, 1.4))},
                {"in": [jhull(ref.BOX_BARGE), 0.4, -0.08, 0.2], "out": jtuple(ref.pitched_hull_cb(ref.BOX_BARGE, 0.4, -0.08, 0.2))},
                {"in": [jhull(skiff_rect), 0.5, -0.05, 0.25], "out": jtuple(ref.pitched_hull_cb(skiff_rect, 0.5, -0.05, 0.25))},
                {"in": [jhull(skiff_rect), 1.1, 0.08, -0.2], "out": jtuple(ref.pitched_hull_cb(skiff_rect, 1.1, 0.08, -0.2))},
            ],
        },
        {
            "id": "g5_batch_2dof_eq",
            "title": "Parallel Batch 2-DOF Free-Trim Equilibrium Sweep (Metal GPU Kernel)",
            "effect": "hull lcg kg target_vol heels -- [ (zwl_i, (theta_i, gz_i)), ... ]",
            "description": (
                "Given 3D hull, lcg, kg (body CG = [lcg, 0, kg], world X_G = lcg*cos(theta) - (kg*cos(phi))*sin(theta), "
                "world Y_G = kg*sin(phi)), target_vol, and array of heel angles `heels`: map coupled 2-DOF free-trim "
                "equilibrium (vol == target_vol and X_B - X_G == 0 on theta in [-0.6, 0.6]) across `heels` via `map` "
                "(so top-level `map` compiles directly to 1 GPU thread per heel angle on Metal!), returning the array of "
                "(zwl, (theta, gz)) tuples where gz = Y_B - kg*sin(phi)."
            ),
            "max_dispatches": 1,
            "max_w_dyn": 16900.0,
            "tests": [
                {
                    "in": [jhull(ref.BOX_BARGE, S_FIXED), 4.3, 1.1, 40.0, [0.0, 0.25, 0.5]],
                    "out": [jtuple(ref.equilibrium_2dof(ref.BOX_BARGE, p, 40.0, 4.3, 1.1)) for p in [0.0, 0.25, 0.5]],
                },
                {
                    "in": [jhull(skiff_rect, S_FIXED), 3.3, 0.72, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]],
                    "out": [jtuple(ref.equilibrium_2dof(skiff_rect, p, 3.2, 3.3, 0.72)) for p in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]],
                },
                # Sub-centimeter / millimeter-scale regression (s=3e-4, L~2mm, targetVol=8.64e-11 m^3):
                # guards both inner solveZwlPitchedRotArr (volTol/zTol) and outer equilibrium2DofArr (fbTol) against absolute floors.
                {
                    "in": [
                        jhull(scale_hull(skiff_rect, 3e-4), S_FIXED),
                        3.3 * 3e-4,
                        0.72 * 3e-4,
                        3.2 * (3e-4 ** 3),
                        [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
                    ],
                    "out": [
                        jtuple([r[0] * 3e-4, r[1], r[2] * 3e-4])
                        for r in (ref.equilibrium_2dof(skiff_rect, p, 3.2, 3.3, 0.72) for p in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
                    ],
                },
            ],
        },
        {
            "id": "g6_free_trim_stability",
            "title": "2-DOF Free-Trim Stability Curve Summary",
            "effect": "hull lcg kg target_vol heels -- (trim0, (max_gz, (avs, dyn_area)))",
            "description": (
                "Given 3D hull, lcg, kg, target_vol, and ascending heel grid `heels` (starting at 0.0 and extending past capsize "
                "where free-trim GZ <= 0): evaluate `@g5_batch_2dof_eq`'s 2-DOF equilibrium sweep and reduce the curve to "
                "(trim0, (max_gz, (avs, dyn_area))) where trim0 is theta at index 0 (`0 at`), max_gz is maximum GZ, "
                "avs is linearly interpolated first positive-to-nonpositive GZ crossing, and dyn_area is the trapezoidal "
                "integral of GZ(phi) from 0.0 up to [avs, 0.0]."
            ),
            "max_dispatches": 6,
            "max_w_dyn": 16700.0,
            "tests": [
                {
                    "in": [jhull(ref.BOX_BARGE, S_FIXED), 4.4, 1.35, 40.0, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]],
                    "out": jtuple(ref.free_trim_stability(ref.BOX_BARGE, 4.4, 1.35, 40.0, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75])),
                },
                {
                    "in": [jhull(skiff_rect, S_FIXED), 3.3, 0.72, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]],
                    "out": jtuple(ref.free_trim_stability(skiff_rect, 3.3, 0.72, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])),
                },
                {
                    "in": [jhull(skiff_rect, S_FIXED), 3.85, 0.72, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]],
                    "out": jtuple(ref.free_trim_stability(skiff_rect, 3.85, 0.72, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])),
                },
            ],
        },
        {
            "id": "m1_hull_hydro_bml",
            "title": "Closed-Form M1 Fixed-Waterline Hydrostatics (Volume, CB, BM_L)",
            "max_dispatches": 4,
            "max_w_dyn": 2115.0,
            "tests": [
                {"in": [jhull(ref.BOX_BARGE), 0.0, 1.0], "out": hull_bml_oracle(ref.BOX_BARGE, 0.0, 1.0)},
                {"in": [jhull(ref.VHULL), 0.0, 1.0], "out": hull_bml_oracle(ref.VHULL, 0.0, 1.0)},
            ],
        },
        {
            "id": "m2_hull_equilibrium",
            "title": "Phase 2 Runtime-[S] 2-DOF Sinkage-Trim Equilibrium (Solver.converge + IFT @grad)",
            "effect": "hull phi lcg kg targetVol mYExtVol zwl0 theta0 -- Vec3(zwlEq, thetaEq, gz)",
            "description": (
                "Coupled 2-DOF (zwl, theta) hydrostatic + hydrodynamic equilibrium over arbitrary runtime [S] "
                "stations via Solver.converge with exact trapezoidal Newton step and IFT reverse-mode AD."
            ),
            "max_dispatches": 42,
            "max_w_dyn": 7250.0,
            "tests": [
                {
                    "in": [jhull(ref.BOX_BARGE), 0.0, 5.0, 0.8, 40.0, 0.0, 1.3, 0.04],
                    "out": jtuple(m2_t0),
                },
                {
                    "in": [jhull(ref.BOX_BARGE), 0.0, 4.3, 1.1, 40.0, 0.0, 0.5, 0.0],
                    "out": jtuple(m2_t1),
                },
                {
                    "in": [jhull(ref.VHULL), 0.15, 3.15, 0.85, 6.0, 0.35, 1.1, 0.0],
                    "out": jtuple(m2_t2),
                },
                {
                    "in": [jhull(cat_demihull), 0.0, 5.2, 0.9, 2.0, 0.15, 0.8, 0.0],
                    "out": jtuple(m2_t3),
                },
                # PR #47 review regressions: rough initial guesses (shallow V-wedge, high-pitch box barge)
                # and short/low-CG hulls where vol*(zB - zG) dominates longitudinal pitch stiffness.
                {"in": [jhull(make_vwedge_hull(10.0, 2.0, 2.0, 5)), 0.0, 5.0, 0.8, 22.5, 0.0, 0.6, 0.0], "out": jtuple([1.5, 0.0, 0.0])},
                {"in": [jhull(make_box_hull(10.0, 4.0, 2.0, 9)), 0.0, 5.0, 0.8, 40.0, 0.0, 1.0, 0.3], "out": jtuple([1.0, 0.0, 0.0])},
                {"in": [jhull(make_box_hull(3.0, 4.0, 2.0, 9)), 0.0, 1.55, -1.0, 12.0, 0.0, 1.0, 0.0], "out": jtuple(ref.equilibrium_2dof(make_box_hull(3.0, 4.0, 2.0, 9), 0.0, 12.0, 1.55, -1.0))},
                {"in": [jhull(make_box_hull(5.0, 4.0, 2.0, 9)), 0.0, 2.55, -3.0, 20.0, 0.0, 0.8, 0.0], "out": jtuple(ref.equilibrium_2dof(make_box_hull(5.0, 4.0, 2.0, 9), 0.0, 20.0, 2.55, -3.0))},
                # P1-9 light-draft V-wedge regressions (symmetric T=0.05 from zwl0=1.0, and T=0.02 trimmed + mYExtVol)
                {"in": [jhull(vwedge_5), 0.0, 5.0, 0.8, 10.0 * 0.05**2, 0.0, 1.0, 0.0], "out": jtuple(m2_vw_005)},
                {"in": [jhull(vwedge_5), 0.0, 4.95, 0.8, 10.0 * 0.02**2, 0.0005, 0.5, 0.0], "out": jtuple(m2_vw_002_trim)},
            ],
        },
    ]

    out_dir = os.path.join(ROOT, "lam_hydro")
    os.makedirs(out_dir, exist_ok=True)
    probs_path = os.path.join(out_dir, "problems.json")
    gen_ids = {p["id"] for p in problems}
    if os.path.exists(probs_path):
        with open(probs_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        problems.extend(p for p in existing if p["id"] not in gen_ids)

    fd, tmp_path = tempfile.mkstemp(prefix=".problems.", suffix=".json", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(problems, f, indent=2)
            f.write("\n")
        os.replace(tmp_path, probs_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    # Also generate a 4,096-angle high-resolution GPU benchmark input for g5_batch_2dof_eq!
    # Padded to 9 stations x 8 vertices matching `Arr[HullStationTuple, 9]` in `hydrostatics.lay`.
    n_gpu = 4096
    heels_4k = [2.0 * i / (n_gpu - 1) for i in range(n_gpu)]
    bench_problems = [
        {
            "id": "g5_batch_2dof_eq",
            "title": "4096-Angle Parallel GPU Benchmark",
            "effect": "hull lcg kg target_vol heels -- results",
            "description": "4096 parallel 2-DOF free-trim equilibrium solves across 0..2.0 rad (9x8 padded hull)",
            "tests": [
                {
                    "in": [jhull(skiff_rect, S_FIXED), 3.3, 0.72, 3.2, heels_4k],
                    "out": [jtuple([0.0, 0.0, 0.0])] * n_gpu,
                }
            ],
        }
    ]
    with open(os.path.join(out_dir, "bench_4096.json"), "w") as f:
        json.dump(bench_problems, f)

    print(f"Generated {len(problems)} Laminate milestones in {probs_path} + 4,096-thread GPU benchmark!")


if __name__ == "__main__":
    main()
