#!/usr/bin/env python3
"""
Generates lam_froude/problems.json using an exact 64-bit Python oracle ported
from Chine's Sources/ChineKernels/{DualScalar.swift, Images.swift}, plus 64-bit
central finite-difference Jacobians for @f5_katz_plotkin_4img_jac and
@f6_wake_doublet_4img_jac.
"""
import json
import math
import os


def v3_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v3_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v3_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def v3_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v3_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v3_norm_sq(a):
    return v3_dot(a, a)


def smoothstep5(t):
    u = min(max(t, 0.0), 1.0)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def softplus_min(x, floor=0.05, delta=1e-3):
    u = (x - floor) / delta
    if u > 20.0:
        sp = u
    elif u < -20.0:
        sp = 0.0
    else:
        sp = math.log(1.0 + math.exp(u))
    return floor + delta * sp


def reflect_v3_y(v):
    return (v[0], -v[1], v[2])


def reflect_v3_z(v, two_surf_z):
    return (v[0], v[1], two_surf_z - v[2])


def neg_v3_z(v):
    return (v[0], v[1], -v[2])


def reflect_quad_y(q):
    p0, p1, p2, p3 = [reflect_v3_y(p) for p in q]
    return (p0, p3, p2, p1)


def reflect_quad_z(q, two_surf_z):
    p0, p1, p2, p3 = [reflect_v3_z(p, two_surf_z) for p in q]
    return (p0, p3, p2, p1)


def triangle_source_doublet(P, triA, triB, triC, exclude_doublet=False):
    e1 = v3_sub(triB, triA)
    e2 = v3_sub(triC, triA)
    nRaw = v3_cross(e1, e2)
    area2Sq = v3_norm_sq(nRaw)
    if area2Sq <= 1e-26:
        return (0.0, 0.0)
    inv_len = 1.0 / math.sqrt(area2Sq)
    nTri = v3_scale(nRaw, inv_len)

    ua = v3_sub(P, triA)
    ub = v3_sub(P, triB)
    uc = v3_sub(P, triC)
    ra = math.sqrt(v3_norm_sq(ua) + 1e-24)
    rb = math.sqrt(v3_norm_sq(ub) + 1e-24)
    rc = math.sqrt(v3_norm_sq(uc) + 1e-24)

    det = v3_dot(ua, v3_cross(ub, uc))
    den = (
        ra * rb * rc
        + v3_dot(ua, ub) * rc
        + v3_dot(ub, uc) * ra
        + v3_dot(uc, ua) * rb
    )
    active = not exclude_doublet
    non_zero = active and ((det * det + den * den) > 1e-26)
    omega = (2.0 * math.atan2(det, den)) if non_zero else 0.0
    z = 0.0 if exclude_doublet else v3_dot(ua, nTri)

    def edge_contrib(pM, pP, rM, rP):
        edge = v3_sub(pP, pM)
        lSq = v3_norm_sq(edge)
        if lSq <= 1e-24:
            return 0.0
        lE = math.sqrt(lSq)
        lHat = v3_scale(edge, 1.0 / lE)
        mE = v3_cross(lHat, nTri)
        dE = v3_dot(v3_sub(pM, P), mE)
        sumR = rP + rM
        log_num = max(sumR + lE, 1e-14)
        log_den = max(sumR - lE, 1e-14)
        return dE * math.log(log_num / log_den)

    edge_sum = (
        edge_contrib(triA, triB, ra, rb)
        + edge_contrib(triB, triC, rb, rc)
        + edge_contrib(triC, triA, rc, ra)
    )
    iSrc = edge_sum - z * omega
    inv4pi = 1.0 / (4.0 * math.pi)
    bTri = -inv4pi * iSrc
    cTri = (inv4pi * omega) if active else 0.0
    return (bTri, cTri)


def quad_source_doublet(P, quad, cent, norm, area, diag, is_self=False):
    diff = v3_sub(P, cent)
    rSq = v3_norm_sq(diff)
    rSafe = math.sqrt(rSq + 1e-24)
    diagSafe = max(diag, 1e-12)
    rho = rSafe / diagSafe
    inv4pi = 1.0 / (4.0 * math.pi)
    bFar = (-inv4pi) * area / rSafe
    cFar = (inv4pi * area) * v3_dot(diff, norm) / (rSafe * rSq + 1e-24)

    if (not is_self) and rho >= 6.5:
        return (bFar, cFar)

    b1, c1 = triangle_source_doublet(P, quad[0], quad[1], quad[2], exclude_doublet=is_self)
    b2, c2 = triangle_source_doublet(P, quad[0], quad[2], quad[3], exclude_doublet=is_self)
    bNear = b1 + b2
    cNear = c1 + c2
    if is_self:
        return (bNear, -0.5)
    if rho <= 4.5:
        return (bNear, cNear)
    wFar = smoothstep5((rho - 4.5) / 2.0)
    return ((1.0 - wFar) * bNear + wFar * bFar, (1.0 - wFar) * cNear + wFar * cFar)


def body_4img_oracle(P, quad, cent, norm, area, diag, imgW, act_primary, y_sym, has_z, two_surf_z):
    is_self = not act_primary
    bSum, cSum = quad_source_doublet(P, quad, cent, norm, area, diag, is_self=is_self)
    if y_sym:
        by, cy = quad_source_doublet(
            P, reflect_quad_y(quad), reflect_v3_y(cent), reflect_v3_y(norm), area, diag, is_self=False
        )
        bSum += by
        cSum += cy
    if has_z:
        qz = reflect_quad_z(quad, two_surf_z)
        cz = reflect_v3_z(cent, two_surf_z)
        nz = neg_v3_z(norm)
        bz, cz_val = quad_source_doublet(P, qz, cz, nz, area, diag, is_self=False)
        bSum += imgW * bz
        cSum += imgW * cz_val
        if y_sym:
            byz, cyz = quad_source_doublet(
                P, reflect_quad_y(qz), reflect_v3_y(cz), reflect_v3_y(nz), area, diag, is_self=False
            )
            bSum += imgW * byz
            cSum += imgW * cyz
    return (bSum, cSum)


def wake_doublet_1img(P, wake_quad, chord):
    p0, p1, p2, p3 = wake_quad
    _, c1 = triangle_source_doublet(P, p0, p1, p2, exclude_doublet=False)
    _, c2 = triangle_source_doublet(P, p0, p2, p3, exclude_doublet=False)
    cExact = c1 + c2

    is_ref = abs(p1[0] - p0[0]) < abs(p3[0] - p0[0])
    teA = p0
    teB = p1 if is_ref else p3
    xTE = 0.5 * (teA[0] + teB[0])
    teDy = teB[1] - teA[1]
    teDz = teB[2] - teA[2]
    stripDs = math.sqrt(teDy * teDy + teDz * teDz + 1e-24)
    cRef = max(chord if chord > 0.0 else stripDs, 0.01)
    dx = P[0] - xTE
    wDn = smoothstep5((dx - 0.8 * cRef) / (1.8 * cRef))

    sgn = -1.0 if is_ref else 1.0
    r1y = P[1] - teA[1]
    r1z = P[2] - teA[2]
    r2y = P[1] - teB[1]
    r2z = P[2] - teB[2]
    crossX = r1y * r2z - r1z * r2y
    rCore = 0.10 * cRef
    dotYZ = r1y * r2y + r1z * r2z + rCore * rCore
    nz = (crossX * crossX + dotYZ * dotYZ) > 1e-26
    ym = 0.5 * (teA[1] + teB[1])
    zm = 0.5 * (teA[2] + teB[2])
    rhoDy = P[1] - ym
    rhoDz = P[2] - zm
    dist = math.sqrt(dx * dx + rhoDy * rhoDy + rhoDz * rhoDz + 1e-24)
    axFactor = 0.5 * (1.0 + dx / dist)
    cReg = (sgn / (2.0 * math.pi)) * math.atan2(crossX, dotYZ) * axFactor if nz else 0.0
    return (1.0 - wDn) * cExact + wDn * cReg


def wake_4img_oracle(P, wake_quad, chord, imgW, y_sym, has_z, two_surf_z):
    c = wake_doublet_1img(P, wake_quad, chord)
    if y_sym:
        c += wake_doublet_1img(P, reflect_quad_y(wake_quad), chord)
    if has_z:
        wz = reflect_quad_z(wake_quad, two_surf_z)
        c += imgW * wake_doublet_1img(P, wz, chord)
        if y_sym:
            c += imgW * wake_doublet_1img(P, reflect_quad_y(wz), chord)
    return c


def froude_weights_oracle(vel, gravity, l_hull_raw, surface_z, comps):
    l_hull = softplus_min(l_hull_raw, 0.05, 1e-3)
    fr_hull_sq = 2.0 * math.pi * vel * vel / (gravity * l_hull)
    w_hull = (1.0 - fr_hull_sq) / (1.0 + fr_hull_sq)
    w_comps = []
    for a_sum, az_sum in comps:
        mean_z = (az_sum / a_sum) if a_sum > 1e-12 else (surface_z - 0.05)
        h_comp = softplus_min(surface_z - mean_z, 0.05, 1e-3)
        fr_sq = (vel * vel) / (gravity * h_comp)
        w_comps.append((1.0 - fr_sq) / (1.0 + fr_sq))
    return (w_hull, w_comps)


# JSON packers
def j_pair(a, b):
    return {"pair": [a, b]}


def j_tuple(*xs):
    return {"tuple": list(xs)}


def j_v3(v):
    return j_tuple(float(v[0]), float(v[1]), float(v[2]))


def j_quad(q):
    return j_tuple(j_v3(q[0]), j_v3(q[1]), j_v3(q[2]), j_v3(q[3]))


def j_panel_geom(q, cent, norm, area, diag):
    return j_pair(j_quad(q), j_tuple(j_v3(cent), j_v3(norm), j_pair(float(area), float(diag))))


def make_panel(x0, y0, z0, dx, dy, dz_x=0.02, dz_y=0.03):
    p0 = (x0, y0, z0)
    p1 = (x0 + dx, y0, z0 + dz_x)
    p2 = (x0 + dx, y0 + dy, z0 + dz_x + dz_y)
    p3 = (x0, y0 + dy, z0 + dz_y)
    cent = (
        0.25 * (p0[0] + p1[0] + p2[0] + p3[0]),
        0.25 * (p0[1] + p1[1] + p2[1] + p3[1]),
        0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
    )
    d1 = v3_sub(p2, p0)
    d2 = v3_sub(p3, p1)
    cr = v3_cross(d1, d2)
    cr_len = math.sqrt(v3_norm_sq(cr))
    area = 0.5 * cr_len
    norm = v3_scale(cr, 1.0 / cr_len)
    diag = max(math.sqrt(v3_norm_sq(d1)), math.sqrt(v3_norm_sq(d2)))
    return (p0, p1, p2, p3), cent, norm, area, diag


def fd_body_jac(P, q, cent, norm, area, diag, imgW, act_primary, y_sym, has_z, two_surf_z, eps=1e-6):
    # Pack 22 active scalars: P(3), q(12), cent(3), norm(3), area(1), diag(1), imgW(1) -> wait: 3+12+3+3+1+1+1 = 24 scalars!
    vec = (
        list(P)
        + list(q[0]) + list(q[1]) + list(q[2]) + list(q[3])
        + list(cent)
        + list(norm)
        + [area, diag, imgW]
    )

    def unpack_eval(v):
        P_ = tuple(v[0:3])
        q_ = (tuple(v[3:6]), tuple(v[6:9]), tuple(v[9:12]), tuple(v[12:15]))
        c_ = tuple(v[15:18])
        n_ = tuple(v[18:21])
        a_, d_, w_ = v[21], v[22], v[23]
        return body_4img_oracle(P_, q_, c_, n_, a_, d_, w_, act_primary, y_sym, has_z, two_surf_z)

    b0, c0 = unpack_eval(vec)
    gb = []
    gc = []
    for k in range(len(vec)):
        vp = list(vec)
        vm = list(vec)
        vp[k] += eps
        vm[k] -= eps
        bp, cp = unpack_eval(vp)
        bm, cm = unpack_eval(vm)
        gb.append((bp - bm) / (2.0 * eps))
        gc.append((cp - cm) / (2.0 * eps))

    def pack_grad(g):
        dP = j_v3(g[0:3])
        dQ = j_quad((g[3:6], g[6:9], g[9:12], g[12:15]))
        dC = j_v3(g[15:18])
        dN = j_v3(g[18:21])
        dG = j_pair(dQ, j_tuple(dC, dN, j_pair(g[21], g[22])))
        return j_pair(dP, j_pair(dG, g[23]))

    return j_tuple(j_pair(b0, c0), pack_grad(gb), pack_grad(gc))


def fd_wake_jac(P, wq, chord, imgW, y_sym, has_z, two_surf_z, eps=1e-6):
    # 17 scalars: P(3), wq(12), chord(1), imgW(1)
    vec = list(P) + list(wq[0]) + list(wq[1]) + list(wq[2]) + list(wq[3]) + [chord, imgW]

    def unpack_eval(v):
        P_ = tuple(v[0:3])
        q_ = (tuple(v[3:6]), tuple(v[6:9]), tuple(v[9:12]), tuple(v[12:15]))
        ch_, w_ = v[15], v[16]
        return wake_4img_oracle(P_, q_, ch_, w_, y_sym, has_z, two_surf_z)

    cw0 = unpack_eval(vec)
    gw = []
    for k in range(len(vec)):
        vp = list(vec)
        vm = list(vec)
        vp[k] += eps
        vm[k] -= eps
        gw.append((unpack_eval(vp) - unpack_eval(vm)) / (2.0 * eps))

    dP = j_v3(gw[0:3])
    dQ = j_quad((gw[3:6], gw[6:9], gw[9:12], gw[12:15]))
    dArg2 = j_pair(j_pair(dQ, gw[15]), gw[16])
    return j_pair(cw0, j_pair(dP, dArg2))


def main():

    # 1. @f1_froude_weights
    f1_tests = []
    for vel, grav, l_hull, surf_z, comps in [
        (9.26, 9.80665, 8.5, 0.0, [(1.2, -0.48), (0.45, -0.1125), (0.0, 0.0)]),
        (3.50, 9.80665, 11.0, 0.0, [(2.4, -1.92), (0.8, -0.20)]),
        (14.0, 9.80665, 6.0, 0.02, [(0.9, -0.25), (0.3, -0.02)]),
    ]:
        wh, wc = froude_weights_oracle(vel, grav, l_hull, surf_z, comps)
        f1_tests.append({
            "in": [
                j_pair(j_pair(vel, grav), j_pair(l_hull, surf_z)),
                [j_pair(a, az) for (a, az) in comps],
            ],
            "out": j_pair(wh, wc),
        })

    # Sample panels & wakes
    pA = make_panel(1.2, 0.35, -0.28, 0.24, 0.18, 0.015, 0.025)
    pB = make_panel(2.0, 0.55, -0.42, 0.22, 0.20, -0.01, 0.02)
    pC = make_panel(3.8, 0.15, -0.19, 0.30, 0.16, 0.005, 0.01)

    # 2. @f2_katz_plotkin_4img
    f2_cases = [
        # Self panel with full 4-image Froude blend
        (pA[1], pA, -0.62, False, True, True, 0.0),
        # Near-field (rho ~ 1.8)
        ((1.35, 0.48, -0.19), pA, -0.75, True, True, True, 0.0),
        # Smoothstep5 transition zone (4.5 < rho < 6.5, rho ~ 5.3)
        ((2.85, 0.42, -0.31), pA, 0.35, True, True, True, 0.0),
        # Far-field monopole/dipole (rho > 8)
        ((5.2, 1.1, -0.6), pB, -0.88, True, False, True, 0.04),
        # Infinite fluid (hasZ = False, ySym = True)
        ((2.1, 0.2, -0.35), pB, 1.0, True, True, False, 0.0),
    ]
    f2_tests = []
    for P, pan, imgW, act, ySym, hasZ, twoSurfZ in f2_cases:
        q, cent, norm, area, diag = pan
        b, c = body_4img_oracle(P, q, cent, norm, area, diag, imgW, act, ySym, hasZ, twoSurfZ)
        f2_tests.append({
            "in": [
                j_v3(P),
                j_pair(j_panel_geom(q, cent, norm, area, diag), imgW),
                j_tuple(act, ySym, hasZ, twoSurfZ),
            ],
            "out": j_pair(b, c),
        })

    # 3. @f3_wake_doublet_4img
    wq1 = ((2.22, 0.30, -0.38), (502.22, 0.30, -0.38), (502.22, 0.52, -0.36), (2.22, 0.52, -0.36))
    wq2 = ((2.22, 0.52, -0.36), (502.22, 0.52, -0.36), (502.22, 0.74, -0.33), (2.22, 0.74, -0.33))
    f3_cases = [
        # Near trailing edge (wDn = 0, pure exact 2-triangle Katz-Plotkin)
        ((2.10, 0.41, -0.31), wq1, 0.26, -0.78, True, True, 0.0),
        # Smoothstep5 downstream transition zone (dx ~ 1.5 * chord)
        ((2.62, 0.43, -0.34), wq1, 0.26, -0.78, True, True, 0.0),
        # Far downstream inside vortex core neighborhood (wDn = 1, regularized atan2)
        ((4.50, 0.415, -0.368), wq1, 0.26, -0.82, True, True, 0.0),
        # Fallback chord <= 0 (uses stripDs)
        ((3.40, 0.60, -0.29), wq2, -1.0, 0.45, False, True, 0.02),
    ]
    f3_tests = []
    for P, wq, chord, imgW, ySym, hasZ, twoSurfZ in f3_cases:
        cw = wake_4img_oracle(P, wq, chord, imgW, ySym, hasZ, twoSurfZ)
        f3_tests.append({
            "in": [
                j_v3(P),
                j_pair(j_pair(j_quad(wq), chord), imgW),
                j_tuple(ySym, hasZ, twoSurfZ),
            ],
            "out": cw,
        })

    # 4. @f4_morino_row_pot
    f4_tests = []
    panels_all = [(0, pA, -0.62, 0.18, -0.45), (1, pB, -0.78, -0.12, 0.64), (2, pC, -0.55, 0.09, -0.21)]
    wakes_all = [(wq1, 0.26, -0.78, 0.52), (wq2, 0.24, -0.78, -0.31)]
    for self_id, P_row, ySym, hasZ in [(0, pA[1], True, True), (1, pB[1], True, True), (-1, (2.6, 0.4, -0.3), False, True)]:
        tot = 0.0
        j_body = []
        for pid, pan, iw, sig, mu in panels_all:
            q, cent, norm, area, diag = pan
            b, c = body_4img_oracle(P_row, q, cent, norm, area, diag, iw, pid != self_id, ySym, hasZ, 0.0)
            tot += b * sig + c * mu
            j_body.append(j_pair(j_pair({"int": pid}, j_pair(j_panel_geom(q, cent, norm, area, diag), iw)), j_pair(sig, mu)))
        j_wakes = []
        for wq, ch, iw, gam in wakes_all:
            cw = wake_4img_oracle(P_row, wq, ch, iw, ySym, hasZ, 0.0)
            tot += cw * gam
            j_wakes.append(j_pair(j_pair(j_pair(j_quad(wq), ch), iw), gam))
        f4_tests.append({
            "in": [
                j_pair(j_v3(P_row), {"int": self_id}),
                j_body,
                j_wakes,
                j_tuple(ySym, hasZ, 0.0),
            ],
            "out": tot,
        })

    # 5. @f5_katz_plotkin_4img_jac (checked against 64-bit central FD!)
    f5_tests = []
    for P, pan, imgW, act, ySym, hasZ, twoSurfZ in f2_cases[:4]:
        q, cent, norm, area, diag = pan
        f5_tests.append({
            "in": [
                j_v3(P),
                j_pair(j_panel_geom(q, cent, norm, area, diag), imgW),
                j_tuple(act, ySym, hasZ, twoSurfZ),
            ],
            "out": fd_body_jac(P, q, cent, norm, area, diag, imgW, act, ySym, hasZ, twoSurfZ),
        })

    # 6. @f6_wake_doublet_4img_jac (checked against 64-bit central FD!)
    f6_tests = []
    for P, wq, chord, imgW, ySym, hasZ, twoSurfZ in f3_cases[:3]:
        f6_tests.append({
            "in": [
                j_v3(P),
                j_pair(j_pair(j_quad(wq), chord), imgW),
                j_tuple(ySym, hasZ, twoSurfZ),
            ],
            "out": fd_wake_jac(P, wq, chord, imgW, ySym, hasZ, twoSurfZ),
        })

    # 7. @f7_quad_1img & 8. @f8_quad_1img_jac
    f7_tests = []
    f8_tests = []
    for P, pan, _, act, _, _, _ in f2_cases[:4]:
        q, cent, norm, area, diag = pan
        b1, c1 = quad_source_doublet(P, q, cent, norm, area, diag, is_self=not act)
        f7_tests.append({
            "in": [j_v3(P), j_panel_geom(q, cent, norm, area, diag), act],
            "out": j_pair(b1, c1),
        })
        vec = list(P) + list(q[0]) + list(q[1]) + list(q[2]) + list(q[3]) + list(cent) + list(norm) + [area, diag]
        def eval1(v):
            return quad_source_doublet(
                tuple(v[0:3]),
                (tuple(v[3:6]), tuple(v[6:9]), tuple(v[9:12]), tuple(v[12:15])),
                tuple(v[15:18]), tuple(v[18:21]), v[21], v[22], is_self=not act
            )
        gb, gc = [], []
        eps = 1e-6
        for k in range(len(vec)):
            vp, vm = list(vec), list(vec)
            vp[k] += eps; vm[k] -= eps
            bp, cp = eval1(vp); bm, cm = eval1(vm)
            gb.append((bp - bm) / (2.0 * eps))
            gc.append((cp - cm) / (2.0 * eps))
        def pack1(g):
            return j_pair(
                j_v3(g[0:3]),
                j_pair(j_quad((g[3:6], g[6:9], g[9:12], g[12:15])), j_tuple(j_v3(g[15:18]), j_v3(g[18:21]), j_pair(g[21], g[22]))),
            )
        f8_tests.append({
            "in": [j_v3(P), j_panel_geom(q, cent, norm, area, diag), act],
            "out": j_tuple(j_pair(b1, c1), pack1(gb), pack1(gc)),
        })

    # 9. @f9_wake_1img_jac
    f9_tests = []
    for P, wq, chord, _, _, _, _ in f3_cases[:3]:
        cw1 = wake_doublet_1img(P, wq, chord)
        vec = list(P) + list(wq[0]) + list(wq[1]) + list(wq[2]) + list(wq[3]) + [chord]
        def evalw1(v):
            return wake_doublet_1img(tuple(v[0:3]), (tuple(v[3:6]), tuple(v[6:9]), tuple(v[9:12]), tuple(v[12:15])), v[15])
        gw = []
        eps = 1e-6
        for k in range(len(vec)):
            vp, vm = list(vec), list(vec)
            vp[k] += eps; vm[k] -= eps
            gw.append((evalw1(vp) - evalw1(vm)) / (2.0 * eps))
        f9_tests.append({
            "in": [j_v3(P), j_pair(j_quad(wq), chord)],
            "out": j_pair(cw1, j_pair(j_v3(gw[0:3]), j_pair(j_quad((gw[3:6], gw[6:9], gw[9:12], gw[12:15])), gw[15]))),
        })

    # 10. @f10_wake_1img
    f10_tests = []
    for P, wq, chord, _, _, _, _ in f3_cases:
        f10_tests.append({
            "in": [j_v3(P), j_pair(j_quad(wq), chord)],
            "out": wake_doublet_1img(P, wq, chord),
        })

    def j_zero_panel_geom():
        return j_pair(
            j_quad(((0.0, 0.0, 0.0),) * 4),
            j_tuple(j_v3((0.0, 0.0, 0.0)), j_v3((0.0, 0.0, 0.0)), j_pair(0.0, 0.0)),
        )

    def make_trans_panel_tangent(shift):
        return (
            (shift, shift, shift, shift),
            shift,
            (0.0, 0.0, 0.0),
            0.0,
            0.0,
        )

    def make_scale_panel_tangent(pan):
        q, cent, _, area, diag = pan
        dq = tuple(v3_sub(p, cent) for p in q)
        return (dq, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 2.0 * area, diag)

    def perturb_panel(pan, dpan, s):
        q, cent, norm, area, diag = pan
        dq, dcent, dnorm, darea, ddiag = dpan
        return (
            tuple(v3_add(q[k], v3_scale(dq[k], s)) for k in range(4)),
            v3_add(cent, v3_scale(dcent, s)),
            v3_add(norm, v3_scale(dnorm, s)),
            area + s * darea,
            diag + s * ddiag,
        )

    def body_dual3_entry_oracle(pt_v, pt_d0, pt_d1, pan_v, pan_d0, pan_d1, eps=1e-6):
        diff = v3_sub(pt_v, pan_v[1])
        tol = 1e-2 * max(pan_v[4], 1e-12)
        is_self = v3_norm_sq(diff) <= tol * tol
        b0, c0 = quad_source_doublet(pt_v, *pan_v, is_self=is_self)
        if is_self:
            # Closed-form exact self tangents (no FD ULP noise):
            # - d0 is a rigid translation of both pt and panel -> dB/d0 = 0, dC/d0 = 0.
            # - d1 is a uniform panel dilation about its centroid -> B ~ L so dB/d1 = B, dC/d1 = 0.
            return j_pair(
                j_tuple(b0, 0.0, b0),
                j_tuple(-0.5, 0.0, 0.0),
            )
        bp0, cp0 = quad_source_doublet(v3_add(pt_v, v3_scale(pt_d0, eps)), *perturb_panel(pan_v, pan_d0, eps), is_self=False)
        bm0, cm0 = quad_source_doublet(v3_add(pt_v, v3_scale(pt_d0, -eps)), *perturb_panel(pan_v, pan_d0, -eps), is_self=False)
        bp1, cp1 = quad_source_doublet(v3_add(pt_v, v3_scale(pt_d1, eps)), *perturb_panel(pan_v, pan_d1, eps), is_self=False)
        bm1, cm1 = quad_source_doublet(v3_add(pt_v, v3_scale(pt_d1, -eps)), *perturb_panel(pan_v, pan_d1, -eps), is_self=False)
        return j_pair(
            j_tuple(b0, (bp0 - bm0) / (2.0 * eps), (bp1 - bm1) / (2.0 * eps)),
            j_tuple(c0, (cp0 - cm0) / (2.0 * eps), (cp1 - cm1) / (2.0 * eps)),
        )

    # 2x2 self-influence + cross-influence case:
    # - Panel 0: pA at x ~ 1.32, exact centroid pt = pA.cent.
    # - Panel 1: small ~5 cm panel at x ~ 10.02 (|x| / diag ~ 202 > 170) with pt perturbed by
    #   1 F32 ULP (2^-20 m ~ 9.54e-7 m > 1e-5 * diag, < 1e-2 * diag) to pin F32 ULP tolerance.
    # - d0 = rigid +x translation (diagonal dB/d0 = 0, dC/d0 = 0),
    # - d1 = uniform panel dilation about centroid (diagonal dB/d1 = B_ii != 0, C_ii = -0.5 with dC/d1 = 0).
    pFar = make_panel(10.0, 0.35, -0.28, 0.035, 0.035, 0.002, 0.002)
    ulp_f32_at_10 = math.ldexp(1.0, -20)
    pt_far_ulp = (pFar[1][0] + ulp_f32_at_10, pFar[1][1], pFar[1][2])
    shift_x = (1.0, 0.0, 0.0)
    zero3 = (0.0, 0.0, 0.0)
    bd_pts2 = [
        (pA[1], shift_x, zero3),
        (pt_far_ulp, shift_x, zero3),
    ]
    bd_pans2 = [
        (pA, make_trans_panel_tangent(shift_x), make_scale_panel_tangent(pA)),
        (pFar, make_trans_panel_tangent(shift_x), make_scale_panel_tangent(pFar)),
    ]
    bd_out2 = [
        body_dual3_entry_oracle(pt_v, pt_d0, pt_d1, pan_v, pan_d0, pan_d1)
        for (pt_v, pt_d0, pt_d1) in bd_pts2
        for (pan_v, pan_d0, pan_d1) in bd_pans2
    ]

    problems = [
        {
            "id": "f1_froude_weights",
            "title": "Froude-Blended Hull & Submerged Component Image Weights",
            "effect": "((vel, gravity), (l_hull, surface_z)) comp_areas -- (w_hull, w_comps)",
            "description": "Computes Froude-blended free-surface image reflection weights (1 - Fr^2)/(1 + Fr^2) for a surface hull (Fr^2 = 2*pi*U^2/(g*L_hull)) and arbitrarily many submerged foil/strut components (Fr^2 = U^2/(g*h_sub)) with C^inf softplus depth floor.",
            "max_dispatches": 2,
            "max_w_dyn": 48,
            "tests": f1_tests,
        },
        {
            "id": "f2_katz_plotkin_4img",
            "title": "4-Image Froude-Blended Katz-Plotkin Quad Source & Doublet Kernel",
            "effect": "field_pt (panel_geom, img_w) (active_primary, (y_sym, (has_z, two_surf_z))) -- (b4, c4)",
            "description": "Exact 2-triangle Katz-Plotkin constant source and doublet potential influence with smoothstep5 far-field monopole/dipole transition across all 4 symmetry/free-surface images (primary, starboard y-mirror, Froude-weighted z-mirror, and Froude-weighted yz-mirror).",
            "max_dispatches": 1,
            "max_w_dyn": 1375,
            "tests": f2_tests,
        },
        {
            "id": "f3_wake_doublet_4img",
            "title": "4-Image Froude-Blended Wake Doublet & Vortex-Core Desingularized Kernel",
            "effect": "field_pt ((wake_quad, chord), img_w) (y_sym, (has_z, two_surf_z)) -- cw4",
            "description": "Semi-infinite trailing wake strip doublet potential across 4 Froude-blended images with downstream smoothstep5 transition to a 0.10*chord Rankine vortex-core regularized sheet kernel.",
            "max_dispatches": 1,
            "max_w_dyn": 595,
            "tests": f3_tests,
        },
        {
            "id": "f4_morino_row_pot",
            "title": "Batched Froude-Blended Morino Body + Wake Row Potential",
            "effect": "(field_pt, self_id) body_panels wake_strips (y_sym, (has_z, two_surf_z)) -- phi_row",
            "description": "Evaluates a full row of the Froude-blended Morino BEM residual sum_j (B_ij * sigma_j + C_ij * mu_j) + sum_k (Cw_ik * gamma_k).",
            "max_dispatches": 5,
            "max_w_dyn": 1975,
            "tests": f4_tests,
        },
        {
            "id": "f5_katz_plotkin_4img_jac",
            "title": "Single-Tape Reverse-Mode 2x24 Jacobian of 4-Image Katz-Plotkin Kernel",
            "effect": "field_pt (panel_geom, img_w) flags -- ((b4, c4), (grad_b4, grad_c4))",
            "description": "Synthesized via `./lam grad -split`: executes the 4-image Katz-Plotkin primal + tape once and sweeps both (1,0) and (0,1) cotangents to emit exact partials of (b4, c4) wrt all 24 active geometry & Froude-weight scalars.",
            "max_dispatches": 1,
            "max_w_dyn": 4790,
            "tests": f5_tests,
        },
        {
            "id": "f6_wake_doublet_4img_jac",
            "title": "Reverse-Mode 17-Scalar Gradient of 4-Image Wake Doublet Kernel",
            "effect": "field_pt ((wake_quad, chord), img_w) flags -- (cw4, grad_cw4)",
            "description": "Synthesized via `./lam grad`: emits exact primal cw4 and all 17 partials wrt field point, 4 wake quad vertices, reference chord, and Froude image weight.",
            "tol": 5e-6,
            "g3_budget": "Single-precision F32 4-image reverse-mode AD accumulation vs 64-bit reference oracle",
            "max_dispatches": 1,
            "max_w_dyn": 2010,
            "tests": f6_tests,
        },
        {
            "id": "f7_quad_1img",
            "title": "Single-Image Katz-Plotkin Quad Source & Doublet Kernel",
            "effect": "field_pt panel_geom active_bool -- (b, c)",
            "description": "Single-image 2-triangle Katz-Plotkin source and doublet influence with smoothstep5 far-field monopole/dipole blend.",
            "max_dispatches": 1,
            "max_w_dyn": 540,
            "tests": f7_tests,
        },
        {
            "id": "f8_quad_1img_jac",
            "title": "Single-Tape Reverse-Mode 2x23 Jacobian of Single-Image Katz-Plotkin Kernel",
            "effect": "field_pt panel_geom active_bool -- ((b, c), (grad_b, grad_c))",
            "description": "Synthesized via `./lam grad -split`: low-register-pressure single-image 2x23 Jacobian block for dynamic 4-image GPU dispatch.",
            "max_dispatches": 1,
            "max_w_dyn": 1495,
            "tests": f8_tests,
        },
        {
            "id": "f9_wake_1img_jac",
            "title": "Reverse-Mode 16-Scalar Gradient of Single-Image Wake Doublet Kernel",
            "effect": "field_pt (wake_quad, chord) -- (cw, grad_cw)",
            "description": "Synthesized via `./lam grad`: low-register-pressure single-image wake gradient block for dynamic 4-image GPU dispatch.",
            "max_dispatches": 1,
            "max_w_dyn": 530,
            "tests": f9_tests,
        },
        {
            "id": "f10_wake_1img",
            "title": "Single-Image Wake Doublet & Vortex-Core Desingularized Kernel",
            "effect": "field_pt (wake_quad, chord) -- cw",
            "description": "Single-image trailing wake strip doublet potential with smoothstep5 downstream transition to 0.10*chord Rankine vortex-core regularized sheet kernel.",
            "max_dispatches": 1,
            "max_w_dyn": 220,
            "tests": f10_tests,
        },
        {
            "id": "bodyDual3",
            "title": "Shared-Tape Dual2 2D Body Influence Matrix Assembly",
            "effect": "pts panels -- Buf2D[(Dual2[F32], Dual2[F32]), M, N]",
            "description": "Shared-tape 2D Dual2 body influence matrix assembly with geometric self-influence detection (|pt - cent| <= 1e-2 * diag -> exact -0.5 solid angle with zero doublet tangents).",
            "max_dispatches": 2,
            "max_w_dyn": 1645,
            "tests": [
                {
                    "in": [
                        [j_tuple(j_v3((1.35, 0.48, -0.19)), j_v3((1.0, 0.0, 0.0)), j_v3((0.0, 1.0, 0.0)))],
                        [j_tuple(j_panel_geom(*pA), j_zero_panel_geom(), j_zero_panel_geom())],
                    ],
                    "out": [
                        (lambda b0, c0, bx, cx, by, cy: j_pair(j_tuple(b0, bx, by), j_tuple(c0, cx, cy)))(
                            *quad_source_doublet((1.35, 0.48, -0.19), *pA, is_self=False),
                            *[
                                (quad_source_doublet((1.35 + 1e-6, 0.48, -0.19), *pA, is_self=False)[k] - quad_source_doublet((1.35 - 1e-6, 0.48, -0.19), *pA, is_self=False)[k]) / 2e-6
                                for k in (0, 1)
                            ],
                            *[
                                (quad_source_doublet((1.35, 0.48 + 1e-6, -0.19), *pA, is_self=False)[k] - quad_source_doublet((1.35, 0.48 - 1e-6, -0.19), *pA, is_self=False)[k]) / 2e-6
                                for k in (0, 1)
                            ],
                        )
                    ],
                },
                {
                    "in": [
                        [j_tuple(j_v3(pv), j_v3(pd0), j_v3(pd1)) for (pv, pd0, pd1) in bd_pts2],
                        [j_tuple(j_panel_geom(*pv), j_panel_geom(*pd0), j_panel_geom(*pd1)) for (pv, pd0, pd1) in bd_pans2],
                    ],
                    "out": bd_out2,
                },
            ],
        },
        {
            "id": "wakeDual3",
            "title": "Shared-Tape Dual2 2D Wake Influence Matrix Assembly",
            "effect": "pts wakes -- Buf2D[Dual2[F32], M, W]",
            "description": "Shared-tape 2D Dual2 wake influence matrix assembly for single-image trailing wake strips.",
            "max_dispatches": 2,
            "max_w_dyn": 580,
            "tests": [
                {
                    "in": [
                        [j_tuple(j_v3((2.1, 0.41, -0.31)), j_v3((1.0, 0.0, 0.0)), j_v3((0.0, 0.0, 1.0)))],
                        [j_tuple(
                            j_pair(j_quad(wq1), 0.26),
                            j_pair(j_quad(((0.0, 0.0, 0.0),) * 4), 0.0),
                            j_pair(j_quad(((0.0, 0.0, 0.0),) * 4), 0.0),
                        )],
                    ],
                    "out": [
                        j_tuple(
                            wake_doublet_1img((2.1, 0.41, -0.31), wq1, 0.26),
                            (wake_doublet_1img((2.1 + 1e-6, 0.41, -0.31), wq1, 0.26) - wake_doublet_1img((2.1 - 1e-6, 0.41, -0.31), wq1, 0.26)) / 2e-6,
                            (wake_doublet_1img((2.1, 0.41, -0.31 + 1e-6), wq1, 0.26) - wake_doublet_1img((2.1, 0.41, -0.31 - 1e-6), wq1, 0.26)) / 2e-6,
                        )
                    ],
                }
            ],
        },
    ]

    out_path = os.path.join(os.path.dirname(__file__), "..", "lam_froude", "problems.json")
    with open(out_path, "w") as f:
        json.dump(problems, f, indent=2)
    print(f"Generated {out_path} ({len(problems)} problems)")


if __name__ == "__main__":
    main()
