#!/usr/bin/env python3
"""
Exact polygonal 3D station-based boat hull hydrostatics oracle & benchmark generator.
Cross-checks numerical polygon integration against closed-form naval architecture identities
(wall-sided box barge GZ formula, 90-deg heeled equilibrium, and 45-deg V-hull KM = 4/3 d).
"""
import json
import math
import os

EPS = 1e-9


def heel_point(pt, phi):
    y, z = pt
    c, s = math.cos(phi), math.sin(phi)
    return [y * c + z * s, -y * s + z * c]


def clip_polygon_zwl(world_poly, zwl):
    if not world_poly:
        return []
    out = []
    prev = world_poly[-1]
    prev_in = prev[1] <= zwl
    for curr in world_poly:
        curr_in = curr[1] <= zwl
        if curr_in:
            if not prev_in:
                t = (zwl - prev[1]) / (curr[1] - prev[1])
                out.append([prev[0] + t * (curr[0] - prev[0]), zwl])
            out.append(curr)
        elif prev_in:
            t = (zwl - prev[1]) / (curr[1] - prev[1])
            out.append([prev[0] + t * (curr[0] - prev[0]), zwl])
        prev = curr
        prev_in = curr_in
    return out


def poly_moments(clipped):
    if len(clipped) < 3:
        return [0.0, 0.0, 0.0]
    a2 = 0.0
    my6 = 0.0
    mz6 = 0.0
    p0 = clipped[-1]
    for p1 in clipped:
        cross = p0[0] * p1[1] - p1[0] * p0[1]
        a2 += cross
        my6 += (p0[0] + p1[0]) * cross
        mz6 += (p0[1] + p1[1]) * cross
        p0 = p1
    area = 0.5 * a2
    if area <= 1e-12:
        return [0.0, 0.0, 0.0]
    return [area, my6 / 6.0, mz6 / 6.0]


def section_hydro(poly, phi, zwl):
    wpoly = [heel_point(p, phi) for p in poly]
    clipped = clip_polygon_zwl(wpoly, zwl)
    return poly_moments(clipped)


def section_waterplane(poly, phi, zwl):
    wpoly = [heel_point(p, phi) for p in poly]
    clipped = clip_polygon_zwl(wpoly, zwl)
    area, _, _ = poly_moments(clipped)
    if area <= 1e-12:
        return [0.0, 0.0, 0.0]
    b = 0.0
    m1 = 0.0
    m2 = 0.0
    p0 = clipped[-1]
    for p1 in clipped:
        if abs(p0[1] - zwl) <= 1e-7 and abs(p1[1] - zwl) <= 1e-7:
            y0, y1 = p0[0], p1[0]
            b += (y0 - y1)
            m1 += 0.5 * (y0 * y0 - y1 * y1)
            m2 += (y0 * y0 * y0 - y1 * y1 * y1) / 3.0
        p0 = p1
    return [b, m1, m2]


def trapz_pairs(xs, fs):
    total = 0.0
    for i in range(len(xs) - 1):
        total += 0.5 * (fs[i] + fs[i + 1]) * (xs[i + 1] - xs[i])
    return total


def hull_volume_cb(hull, phi, zwl):
    xs = [st[0] for st in hull]
    moms = [section_hydro(st[1], phi, zwl) for st in hull]
    areas = [m[0] for m in moms]
    x_areas = [xs[i] * areas[i] for i in range(len(xs))]
    mys = [m[1] for m in moms]
    mzs = [m[2] for m in moms]
    vol = trapz_pairs(xs, areas)
    lcb = trapz_pairs(xs, x_areas) / vol
    ycb = trapz_pairs(xs, mys) / vol
    zcb = trapz_pairs(xs, mzs) / vol
    return [vol, lcb, ycb, zcb]


def hull_metacentric(hull, phi, zwl, kg):
    vol, _, _, zcb = hull_volume_cb(hull, phi, zwl)
    xs = [st[0] for st in hull]
    wps = [section_waterplane(st[1], phi, zwl) for st in hull]
    bs = [w[0] for w in wps]
    x_bs = [xs[i] * bs[i] for i in range(len(xs))]
    m1s = [w[1] for w in wps]
    m2s = [w[2] for w in wps]
    awp = trapz_pairs(xs, bs)
    lcf = trapz_pairs(xs, x_bs) / awp
    tcf = trapz_pairs(xs, m1s) / awp
    it = trapz_pairs(xs, m2s) - awp * tcf * tcf
    bmt = it / vol
    gmt = zcb + bmt - kg * math.cos(phi)
    return [awp, lcf, tcf, bmt, gmt]


def equilibrium_zwl(hull, phi, target_vol):
    all_z = [heel_point(pt, phi)[1] for st in hull for pt in st[1]]
    lo, hi = min(all_z), max(all_z)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        xs = [st[0] for st in hull]
        areas = [section_hydro(st[1], phi, mid)[0] for st in hull]
        v = trapz_pairs(xs, areas)
        if v < target_vol:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def gz_curve(hull, kg, target_vol, heels):
    curve = []
    for phi in heels:
        zwl = equilibrium_zwl(hull, phi, target_vol)
        _, _, ycb, _ = hull_volume_cb(hull, phi, zwl)
        gz = ycb - kg * math.sin(phi)
        curve.append([phi, gz])
    return curve


def stability_metrics(hull, kg, target_vol, heels):
    zwl0 = equilibrium_zwl(hull, 0.0, target_vol)
    _, _, _, _, gm0 = hull_metacentric(hull, 0.0, zwl0, kg)
    curve = gz_curve(hull, kg, target_vol, heels)
    max_gz = max(pt[1] for pt in curve)

    # First positive-to-nonpositive zero crossing (for i >= 1 or where gz_i > 0 and gz_{i+1} <= 0)
    avs = heels[-1]
    dyn_area = 0.0
    for i in range(len(curve) - 1):
        p0, g0 = curve[i]
        p1, g1 = curve[i + 1]
        if i > 0 and g0 > 0.0 and g1 <= 0.0:
            avs = p0 + (p1 - p0) * (g0 / (g0 - g1))
            dyn_area += 0.5 * g0 * (avs - p0)
            break
        elif i == 0 and g0 <= 0.0 and g1 > 0.0:
            dyn_area += 0.5 * (g0 + g1) * (p1 - p0)
        else:
            dyn_area += 0.5 * (g0 + g1) * (p1 - p0)
    return [gm0, max_gz, avs, dyn_area]


def pitched_hull_cb(hull, phi, theta, zwl):
    ct, st = math.cos(theta), math.sin(theta)
    xs = [s[0] for s in hull]
    moms = [section_hydro(x_poly[1], phi, (zwl - x_poly[0] * st) / ct) for x_poly in hull]
    areas = [m[0] for m in moms]
    vol = trapz_pairs(xs, areas)
    if vol <= 1e-12:
        return [0.0, 0.0, 0.0, 0.0]
    xb = trapz_pairs(xs, [xs[i] * areas[i] for i in range(len(xs))]) / vol
    y1b = trapz_pairs(xs, [m[1] for m in moms]) / vol
    z1b = trapz_pairs(xs, [m[2] for m in moms]) / vol
    Xb = xb * ct - z1b * st
    Yb = y1b
    Zb = xb * st + z1b * ct
    return [vol, Xb, Yb, Zb]


def solve_zwl_pitched(hull, phi, theta, target_vol):
    ct, st = math.cos(theta), math.sin(theta)
    all_Z = []
    for x, poly in hull:
        for pt in poly:
            _, z1 = heel_point(pt, phi)
            all_Z.append(x * st + z1 * ct)
    lo, hi = min(all_Z), max(all_Z)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        xs = [s[0] for s in hull]
        areas = [section_hydro(s[1], phi, (mid - s[0] * st) / ct)[0] for s in hull]
        if trapz_pairs(xs, areas) < target_vol:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def equilibrium_2dof(hull, phi, target_vol, lcg, kg):
    def residual(theta):
        zwl = solve_zwl_pitched(hull, phi, theta, target_vol)
        _, Xb, Yb, _ = pitched_hull_cb(hull, phi, theta, zwl)
        ct, st = math.cos(theta), math.sin(theta)
        Xg = lcg * ct - (kg * math.cos(phi)) * st
        return Xb - Xg, zwl, Yb

    lo, hi = -0.6, 0.6
    r_lo = residual(lo)[0]
    r_hi = residual(hi)[0]
    assert r_lo > 0 and r_hi < 0, f"2-DOF trim bracket failed at phi={phi}: r_lo={r_lo}, r_hi={r_hi}"
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if residual(mid)[0] > 0:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    _, zwl, Yb = residual(theta)
    gz = Yb - kg * math.sin(phi)
    return [zwl, theta, gz]


def free_trim_stability(hull, lcg, kg, target_vol, heels):
    pts = [equilibrium_2dof(hull, phi, target_vol, lcg, kg) for phi in heels]
    trim0 = pts[0][1]
    curve = [[heels[i], pts[i][2]] for i in range(len(heels))]
    max_gz = max(pt[1] for pt in curve)
    avs = heels[-1]
    dyn_area = 0.0
    for i in range(len(curve) - 1):
        p0, g0 = curve[i]
        p1, g1 = curve[i + 1]
        if i > 0 and g0 > 0.0 and g1 <= 0.0:
            avs = p0 + (p1 - p0) * (g0 / (g0 - g1))
            dyn_area += 0.5 * g0 * (avs - p0)
            break
        else:
            dyn_area += 0.5 * (g0 + g1) * (p1 - p0)
    return [trim0, max_gz, avs, dyn_area]


# =============================================================================
# Reference Hull Fixtures & Analytical Sanity Checks
# =============================================================================

BOX_SEC = [[-2.0, 0.0], [2.0, 0.0], [2.0, 2.0], [-2.0, 2.0]]
BOX_BARGE = [[0.0, BOX_SEC], [5.0, BOX_SEC], [10.0, BOX_SEC]]

BIG_BOX_SEC = [[-6.0, 0.0], [6.0, 0.0], [6.0, 8.0], [-6.0, 8.0]]
BIG_BARGE = [[0.0, BIG_BOX_SEC], [40.0, BIG_BOX_SEC]]

V_SEC = [[0.0, 0.0], [2.0, 2.0], [-2.0, 2.0]]
VHULL = [[0.0, V_SEC], [6.0, V_SEC]]

CHINE_SKIFF = [
    [0.0, [[-0.3, 0.15], [0.3, 0.15], [1.1, 0.55], [1.2, 1.1], [-1.2, 1.1], [-1.1, 0.55]]],
    [1.5, [[-0.2, 0.05], [0.2, 0.05], [1.35, 0.5], [1.5, 1.15], [-1.5, 1.15], [-1.35, 0.5]]],
    [4.0, [[0.0, 0.0], [1.45, 0.45], [1.65, 1.2], [-1.65, 1.2], [-1.45, 0.45]]],
    [6.5, [[0.0, 0.1], [0.9, 0.6], [1.25, 1.3], [-1.25, 1.3], [-0.9, 0.6]]],
    [8.0, [[0.0, 0.35], [0.25, 0.85], [0.45, 1.4], [-0.45, 1.4], [-0.25, 0.85]]],
]


def verify_analytical_identities():
    # 1. Wall-sided box barge check (L=10, B=4, D=2, V=40 -> d=1.0, KB=0.5, BM=4/3, KG=1.0 -> GM0=5/6)
    awp, lcf, tcf, bmt, gmt = hull_metacentric(BOX_BARGE, 0.0, 1.0, 1.0)
    assert abs(awp - 40.0) < 1e-12
    assert abs(bmt - 4.0 / 3.0) < 1e-12
    assert abs(gmt - 5.0 / 6.0) < 1e-12

    for phi in [0.15, 0.3, 0.45]:  # below deck/bilge corner immersion (atan(0.5) = 0.46365 rad)
        _, gz_num = gz_curve(BOX_BARGE, 1.0, 40.0, [phi])[0]
        gz_exact = math.sin(phi) * (5.0 / 6.0 + 0.5 * (4.0 / 3.0) * (math.tan(phi) ** 2))
        assert abs(gz_num - gz_exact) < 1e-9, f"Wall-sided mismatch at {phi}: {gz_num} vs {gz_exact}"

    # At 90 deg (pi/2), half-full box [0,2]x[-2,2] has world Y in [0,2] -> Y_B = 1.0, Y_G = KG * 1 -> GZ = 1.0 - KG
    _, gz_90 = gz_curve(BOX_BARGE, 1.35, 40.0, [math.pi / 2.0])[0]
    assert abs(gz_90 - (-0.35)) < 1e-9

    # 2. 45-deg V-hull check at d=1.0: V=6.0, KB=2/3, BM=2/3, KG=0.8 -> GM0 = 4/3 - 0.8 = 8/15
    _, _, _, bmt_v, gmt_v = hull_metacentric(VHULL, 0.0, 1.0, 0.8)
    assert abs(bmt_v - 2.0 / 3.0) < 1e-12
    assert abs(gmt_v - (4.0 / 3.0 - 0.8)) < 1e-12

    # 3. Exact 2-DOF longitudinal GM_L check on fine-grid BOX_BARGE (L=10, B=4, d=1, V=40, KB=0.5, KG=1.0):
    # I_L = B * L^3 / 12 = 1000/3 -> BM_L = 25/3 -> GM_L = KB + BM_L - KG = 0.5 + 25/3 - 1.0 = 47/6 m.
    box_fine = [[0.05 * i, BOX_SEC] for i in range(201)]
    _, theta_small, _ = equilibrium_2dof(box_fine, 0.0, 40.0, 4.99, 1.0)
    gml_exact = 0.5 + 25.0 / 3.0 - 1.0
    assert abs(theta_small - (0.01 / gml_exact)) < 1e-6, f"GM_L trim mismatch: {theta_small} vs {0.01 / gml_exact}"
    print("All 1-DOF and 2-DOF analytical naval-architecture checks passed!")


def fmt_lam(val):
    if isinstance(val, list):
        if not val:
            return "[ ]"
        return "[ " + " ".join(fmt_lam(x) for x in val) + " ]"
    if isinstance(val, float):
        # Clean decimal formatting avoiding tiny -0.0
        if abs(val) < 1e-14:
            val = 0.0
        s = f"{val:.10g}"
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return s
    return str(val)


def build_problems():
    verify_analytical_identities()

    problems = [
        {
            "id": "m1_heel_transform",
            "title": "2D Starboard Heel Coordinate Transform",
            "effect": "[y z] phi -- [Y Z]",
            "description": (
                "Transform a 2D hull body point [y z] (y > 0 starboard, z > 0 up from baseline) "
                "by starboard heel angle phi (radians) into world coordinates [Y Z], where "
                "Y = y*cos(phi) + z*sin(phi) and Z = -y*sin(phi) + z*cos(phi)."
            ),
            "tests": [
                {"in": f"{fmt_lam([2.0, 1.0])} 0.0", "out": fmt_lam(heel_point([2.0, 1.0], 0.0))},
                {"in": f"{fmt_lam([2.0, 0.0])} 0.5", "out": fmt_lam(heel_point([2.0, 0.0], 0.5))},
                {"in": f"{fmt_lam([-1.5, 1.2])} 0.75", "out": fmt_lam(heel_point([-1.5, 1.2], 0.75))},
                {"in": f"{fmt_lam([0.0, 1.8])} 1.25", "out": fmt_lam(heel_point([0.0, 1.8], 1.25))},
            ],
        },
        {
            "id": "m2_section_hydro",
            "title": "Submerged Section Area & First Moments",
            "effect": "poly phi zwl -- [area my mz]",
            "description": (
                "Given a closed CCW 2D transverse hull section polygon [[y_0 z_0] ...], heel angle phi (radians), "
                "and world waterline height zwl: transform vertices into world (Y, Z), clip to the submerged "
                "half-plane Z <= zwl (Sutherland-Hodgman), and return [area my mz] via Green's theorem / shoelace: "
                "area = integral(1 dY dZ), my = integral(Y dY dZ), mz = integral(Z dY dZ). "
                "Return [0.0 0.0 0.0] if the section is dry (area <= 0)."
            ),
            "tests": [
                {"in": f"{fmt_lam(BOX_SEC)} 0.0 1.0", "out": fmt_lam(section_hydro(BOX_SEC, 0.0, 1.0))},
                {"in": f"{fmt_lam(BOX_SEC)} 0.5 0.2", "out": fmt_lam(section_hydro(BOX_SEC, 0.5, 0.2))},
                {"in": f"{fmt_lam(BOX_SEC)} 1.1 0.5", "out": fmt_lam(section_hydro(BOX_SEC, 1.1, 0.5))},
                {"in": f"{fmt_lam(V_SEC)} 0.35 1.1", "out": fmt_lam(section_hydro(V_SEC, 0.35, 1.1))},
                {"in": f"{fmt_lam(CHINE_SKIFF[4][1])} 0.0 0.25", "out": fmt_lam(section_hydro(CHINE_SKIFF[4][1], 0.0, 0.25))},
                {"in": f"{fmt_lam(CHINE_SKIFF[2][1])} 0.6 0.45", "out": fmt_lam(section_hydro(CHINE_SKIFF[2][1], 0.6, 0.45))},
            ],
        },
        {
            "id": "m3_section_waterplane",
            "title": "Section Waterplane Breadth & Transverse Moments",
            "effect": "poly phi zwl -- [breadth wp_m1 wp_m2]",
            "description": (
                "Given a closed CCW section polygon, heel phi (radians), and waterline zwl: "
                "if submerged area <= 0 (or completely submerged below zwl with no boundary on Z = zwl), return [0.0 0.0 0.0]. "
                "Otherwise, along the wetted waterplane chord(s) on Z = zwl (in a CCW clipped polygon, top edges on Z = zwl "
                "run from Y_right to Y_left), return [breadth wp_m1 wp_m2] where breadth = sum(Y_R - Y_L), "
                "wp_m1 = sum(0.5*(Y_R^2 - Y_L^2)), and wp_m2 = sum((Y_R^3 - Y_L^3)/3)."
            ),
            "tests": [
                {"in": f"{fmt_lam(BOX_SEC)} 0.0 1.0", "out": fmt_lam(section_waterplane(BOX_SEC, 0.0, 1.0))},
                {"in": f"{fmt_lam(BOX_SEC)} 0.5 0.2", "out": fmt_lam(section_waterplane(BOX_SEC, 0.5, 0.2))},
                {"in": f"{fmt_lam(BOX_SEC)} 0.9 0.4", "out": fmt_lam(section_waterplane(BOX_SEC, 0.9, 0.4))},
                {"in": f"{fmt_lam(BOX_SEC)} 0.0 -0.5", "out": fmt_lam(section_waterplane(BOX_SEC, 0.0, -0.5))},
                {"in": f"{fmt_lam(BOX_SEC)} 0.0 3.0", "out": fmt_lam(section_waterplane(BOX_SEC, 0.0, 3.0))},
                {"in": f"{fmt_lam(CHINE_SKIFF[2][1])} 0.45 0.5", "out": fmt_lam(section_waterplane(CHINE_SKIFF[2][1], 0.45, 0.5))},
            ],
        },
        {
            "id": "m4_hull_volume_cb",
            "title": "3D Multi-Station Displacement & Center of Buoyancy",
            "effect": "hull phi zwl -- [vol lcb ycb zcb]",
            "description": (
                "Given a 3D hull [[x_0 poly_0] [x_1 poly_1] ...], heel phi (radians), and waterline zwl: "
                "integrate section area(x), x*area(x), my(x), and mz(x) longitudinally across unevenly spaced stations "
                "using the piecewise-linear trapezoidal rule sum(0.5*(f_i + f_{i+1})*(x_{i+1} - x_i)), returning "
                "[vol lcb ycb zcb] where lcb = int(x*area)/vol, ycb = int(my)/vol, zcb = int(mz)/vol (world coordinates)."
            ),
            "tests": [
                {"in": f"{fmt_lam(BOX_BARGE)} 0.0 1.0", "out": fmt_lam(hull_volume_cb(BOX_BARGE, 0.0, 1.0))},
                {"in": f"{fmt_lam(BOX_BARGE)} 0.4 0.3", "out": fmt_lam(hull_volume_cb(BOX_BARGE, 0.4, 0.3))},
                {"in": f"{fmt_lam(VHULL)} 0.0 1.0", "out": fmt_lam(hull_volume_cb(VHULL, 0.0, 1.0))},
                {"in": f"{fmt_lam(CHINE_SKIFF)} 0.0 0.45", "out": fmt_lam(hull_volume_cb(CHINE_SKIFF, 0.0, 0.45))},
                {"in": f"{fmt_lam(CHINE_SKIFF)} 0.5 0.35", "out": fmt_lam(hull_volume_cb(CHINE_SKIFF, 0.5, 0.35))},
            ],
        },
        {
            "id": "m5_hull_metacentric",
            "title": "3D Waterplane Properties & Metacentric Stability",
            "effect": "hull phi zwl kg -- [awp lcf tcf bmt gmt]",
            "description": (
                "Given 3D hull, heel phi (radians), waterline zwl, and vertical center of gravity kg (with y_G = 0): "
                "integrate section waterplane [breadth wp_m1 wp_m2] longitudinally via trapezoidal rule to compute "
                "awp = int(breadth dx), lcf = int(x*breadth dx)/awp, tcf = int(wp_m1 dx)/awp, "
                "transverse inertia I_T = int(wp_m2 dx) - awp * tcf^2, bmt = I_T / vol, "
                "and gmt = zcb + bmt - kg * cos(phi). Return [awp lcf tcf bmt gmt]."
            ),
            "tests": [
                {"in": f"{fmt_lam(BOX_BARGE)} 0.0 1.0 1.0", "out": fmt_lam(hull_metacentric(BOX_BARGE, 0.0, 1.0, 1.0))},
                {"in": f"{fmt_lam(VHULL)} 0.0 1.0 0.8", "out": fmt_lam(hull_metacentric(VHULL, 0.0, 1.0, 0.8))},
                {"in": f"{fmt_lam(CHINE_SKIFF)} 0.0 0.45 0.55", "out": fmt_lam(hull_metacentric(CHINE_SKIFF, 0.0, 0.45, 0.55))},
                {"in": f"{fmt_lam(CHINE_SKIFF)} 0.35 0.35 0.55", "out": fmt_lam(hull_metacentric(CHINE_SKIFF, 0.35, 0.35, 0.55))},
            ],
        },
        {
            "id": "m6_equilibrium_zwl",
            "title": "1-DOF Hydrostatic Sinkage Equilibrium Solver",
            "effect": "hull phi target_vol -- zwl",
            "description": (
                "Given 3D hull, heel phi (radians), and target displacement volume target_vol (0 < target_vol < max_vol): "
                "find the world waterline height zwl such that displaced volume equals target_vol (within 1e-7). "
                "Bracket zwl using the minimum and maximum world Z across all heeled hull vertices so any hull scale works."
            ),
            "tests": [
                {"in": f"{fmt_lam(BOX_BARGE)} 0.0 40.0", "out": fmt_lam(equilibrium_zwl(BOX_BARGE, 0.0, 40.0))},
                {"in": f"{fmt_lam(BOX_BARGE)} 0.6 40.0", "out": fmt_lam(equilibrium_zwl(BOX_BARGE, 0.6, 40.0))},
                {"in": f"{fmt_lam(BIG_BARGE)} 0.3 960.0", "out": fmt_lam(equilibrium_zwl(BIG_BARGE, 0.3, 960.0))},
                {"in": f"{fmt_lam(CHINE_SKIFF)} 0.0 3.2", "out": fmt_lam(equilibrium_zwl(CHINE_SKIFF, 0.0, 3.2))},
                {"in": f"{fmt_lam(CHINE_SKIFF)} 0.75 3.2", "out": fmt_lam(equilibrium_zwl(CHINE_SKIFF, 0.75, 3.2))},
            ],
        },
        {
            "id": "m7_gz_curve",
            "title": "Righting Arm GZ(phi) Stability Curve",
            "effect": "hull kg target_vol heels -- [[phi_0 gz_0] ...]",
            "description": (
                "Given 3D hull, vertical CG height kg (symmetric y_G = 0, so world Y_G = kg * sin(phi)), target_vol, "
                "and list of heel angles heels = [phi_0 phi_1 ...] (radians): at each heel angle phi, solve equilibrium zwl, "
                "compute world horizontal buoyancy center ycb, and compute righting arm gz = ycb - kg * sin(phi). "
                "Return [[phi_0 gz_0] [phi_1 gz_1] ...]."
            ),
            "tests": [
                {
                    "in": f"{fmt_lam(BOX_BARGE)} 1.0 40.0 {fmt_lam([0.0, 0.2, 0.4, 0.6, 1.0, 1.5707963268])}",
                    "out": fmt_lam(gz_curve(BOX_BARGE, 1.0, 40.0, [0.0, 0.2, 0.4, 0.6, 1.0, 1.5707963268])),
                },
                {
                    "in": f"{fmt_lam(CHINE_SKIFF)} 0.58 3.2 {fmt_lam([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])}",
                    "out": fmt_lam(gz_curve(CHINE_SKIFF, 0.58, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])),
                },
            ],
        },
        {
            "id": "m8_stability_metrics",
            "title": "Intact Stability Summary (GM0, Max GZ, AVS, Dynamical Energy)",
            "effect": "hull kg target_vol heels -- [gm0 max_gz avs dyn_area]",
            "description": (
                "Given 3D hull, kg, target_vol, and ascending heel grid heels = [0.0 phi_1 ... phi_K] (radians, starting at 0.0 "
                "with positive initial stability and extending past capsize where GZ <= 0): compute and return [gm0 max_gz avs dyn_area]:\n"
                "1. gm0: upright GMT at phi = 0.0 and equilibrium draft.\n"
                "2. max_gz: maximum GZ value achieved on the grid.\n"
                "3. avs: Angle of Vanishing Stability (radians), linearly interpolated phi_i + (phi_{i+1} - phi_i)*(gz_i / (gz_i - gz_{i+1})) "
                "on the first interval (i >= 1) where gz_i > 0 and gz_{i+1} <= 0.\n"
                "4. dyn_area: positive dynamical stability energy (m*rad) = trapezoidal integral of GZ(phi) from phi = 0.0 up to [avs 0.0]."
            ),
            "tests": [
                {
                    "in": f"{fmt_lam(BOX_BARGE)} 1.35 40.0 {fmt_lam([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])}",
                    "out": fmt_lam(stability_metrics(BOX_BARGE, 1.35, 40.0, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])),
                },
                {
                    "in": f"{fmt_lam(VHULL)} 1.15 6.0 {fmt_lam([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5])}",
                    "out": fmt_lam(stability_metrics(VHULL, 1.15, 6.0, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5])),
                },
                {
                    "in": f"{fmt_lam(CHINE_SKIFF)} 0.72 3.2 {fmt_lam([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25])}",
                    "out": fmt_lam(stability_metrics(CHINE_SKIFF, 0.72, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25])),
                },
            ],
        },
        {
            "id": "m9_pitched_hull_cb",
            "title": "3D Heeled & Pitched Hull Volume and World Buoyancy Center",
            "effect": "hull phi theta zwl -- [vol xb yb zb]",
            "description": (
                "Given 3D hull [[x_0 poly_0] ...], starboard heel angle phi (radians), pitch/trim angle theta (radians, "
                "bow-up positive about horizontal world Y axis: X = x*cos(theta) - z1*sin(theta), Y = y1, "
                "Z = x*sin(theta) + z1*cos(theta), where [y1 z1] is the phi-heeled section point and |theta| < pi/2), "
                "and world waterline height zwl: on each station x, submergence Z <= zwl corresponds to "
                "z1 <= (zwl - x*sin(theta)) / cos(theta). Integrate across stations via trapezoidal rule and return "
                "[vol xb yb zb] where [xb yb zb] is the 3D center of buoyancy in world (X, Y, Z) coordinates."
            ),
            "tests": [
                {"in": f"{fmt_lam(BOX_BARGE)} 0.0 0.0 1.0", "out": fmt_lam(pitched_hull_cb(BOX_BARGE, 0.0, 0.0, 1.0))},
                {"in": f"{fmt_lam(BOX_BARGE)} 0.0 0.1 1.4", "out": fmt_lam(pitched_hull_cb(BOX_BARGE, 0.0, 0.1, 1.4))},
                {"in": f"{fmt_lam(BOX_BARGE)} 0.4 -0.08 0.2", "out": fmt_lam(pitched_hull_cb(BOX_BARGE, 0.4, -0.08, 0.2))},
                {"in": f"{fmt_lam(CHINE_SKIFF)} 0.5 -0.05 0.25", "out": fmt_lam(pitched_hull_cb(CHINE_SKIFF, 0.5, -0.05, 0.25))},
                {"in": f"{fmt_lam(CHINE_SKIFF)} 1.1 0.08 -0.2", "out": fmt_lam(pitched_hull_cb(CHINE_SKIFF, 1.1, 0.08, -0.2))},
            ],
        },
        {
            "id": "m10_equilibrium_2dof",
            "title": "2-DOF Coupled Sinkage & Free-Trim Equilibrium Solver",
            "effect": "hull phi target_vol lcg kg -- [zwl theta gz]",
            "description": (
                "Given 3D hull, heel angle phi (radians), target_vol, longitudinal CG lcg, and vertical CG kg "
                "(body CG = [lcg, 0, kg], so world X_G = lcg*cos(theta) - (kg*cos(phi))*sin(theta) and world Y_G = kg*sin(phi)): "
                "solve simultaneously for world waterline zwl and trim angle theta in [-0.6, 0.6] radians such that "
                "vol(phi, theta, zwl) == target_vol AND longitudinal pitching lever X_B - X_G == 0 (within 1e-6). "
                "Return [zwl theta gz] where gz = Y_B - kg*sin(phi)."
            ),
            "tests": [
                {"in": f"{fmt_lam(BOX_BARGE)} 0.0 40.0 5.0 1.0", "out": fmt_lam(equilibrium_2dof(BOX_BARGE, 0.0, 40.0, 5.0, 1.0))},
                {"in": f"{fmt_lam(BOX_BARGE)} 0.0 40.0 4.3 1.1", "out": fmt_lam(equilibrium_2dof(BOX_BARGE, 0.0, 40.0, 4.3, 1.1))},
                {"in": f"{fmt_lam(BOX_BARGE)} 0.5 40.0 4.3 1.1", "out": fmt_lam(equilibrium_2dof(BOX_BARGE, 0.5, 40.0, 4.3, 1.1))},
                {"in": f"{fmt_lam(CHINE_SKIFF)} 0.0 3.2 3.3 0.72", "out": fmt_lam(equilibrium_2dof(CHINE_SKIFF, 0.0, 3.2, 3.3, 0.72))},
                {"in": f"{fmt_lam(CHINE_SKIFF)} 0.75 3.2 3.3 0.72", "out": fmt_lam(equilibrium_2dof(CHINE_SKIFF, 0.75, 3.2, 3.3, 0.72))},
                {"in": f"{fmt_lam(CHINE_SKIFF)} 0.5 3.2 3.85 0.65", "out": fmt_lam(equilibrium_2dof(CHINE_SKIFF, 0.5, 3.2, 3.85, 0.65))},
            ],
        },
        {
            "id": "m11_free_trim_stability",
            "title": "2-DOF Free-Trim Stability Curve Summary",
            "effect": "hull lcg kg target_vol heels -- [trim0 max_gz avs dyn_area]",
            "description": (
                "Given 3D hull, lcg, kg, target_vol, and ascending heel grid heels = [0.0 phi_1 ... phi_K] (radians, "
                "starting at 0.0 and extending past capsize where free-trim GZ <= 0): evaluate 2-DOF free-trim equilibrium "
                "at each heel angle in heels and return [trim0 max_gz avs dyn_area]:\n"
                "1. trim0: upright equilibrium trim angle theta (radians) at phi = 0.0.\n"
                "2. max_gz: maximum free-trim GZ across the grid.\n"
                "3. avs: free-trim Angle of Vanishing Stability (radians), linearly interpolated on the first interval (i >= 1) "
                "where gz_i > 0 and gz_{i+1} <= 0.\n"
                "4. dyn_area: positive free-trim dynamical stability energy (m*rad) = trapezoidal integral of free-trim GZ(phi) "
                "from phi = 0.0 up to [avs 0.0]."
            ),
            "tests": [
                {
                    "in": f"{fmt_lam(BOX_BARGE)} 4.4 1.35 40.0 {fmt_lam([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75])}",
                    "out": fmt_lam(free_trim_stability(BOX_BARGE, 4.4, 1.35, 40.0, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75])),
                },
                {
                    "in": f"{fmt_lam(CHINE_SKIFF)} 3.3 0.72 3.2 {fmt_lam([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])}",
                    "out": fmt_lam(free_trim_stability(CHINE_SKIFF, 3.3, 0.72, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])),
                },
                {
                    "in": f"{fmt_lam(CHINE_SKIFF)} 3.85 0.72 3.2 {fmt_lam([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])}",
                    "out": fmt_lam(free_trim_stability(CHINE_SKIFF, 3.85, 0.72, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])),
                },
            ],
        },
    ]

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    hydro_dir = os.path.join(root_dir, "hydro")
    os.makedirs(hydro_dir, exist_ok=True)
    out_path = os.path.join(hydro_dir, "problems.json")
    with open(out_path, "w") as f:
        json.dump(problems, f, indent=2)

    print(f"Generated {len(problems)} milestones in {out_path}:")
    for p in problems:
        print(f"  - @{p['id']}: {len(p['tests'])} tests ({p['effect']})")
    for name, hull, kg, vol, grid in [
        ("BOX_BARGE", BOX_BARGE, 1.35, 40.0, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]),
        ("VHULL", VHULL, 1.15, 6.0, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5]),
        ("CHINE_SKIFF", CHINE_SKIFF, 0.72, 3.2, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25]),
    ]:
        c = gz_curve(hull, kg, vol, grid)
        sm = stability_metrics(hull, kg, vol, grid)
        assert sm[0] > 0 and sm[1] > 0 and 0.3 < sm[2] < grid[-1], f"{name} bad AVS: {sm}, curve={c}"
        print(f"  {name} stability summary [gm0, max_gz, avs_rad ({math.degrees(sm[2]):.1f} deg), dyn_area]: {sm}")


if __name__ == "__main__":
    build_problems()
