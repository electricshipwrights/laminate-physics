#!/usr/bin/env python3
"""
Generate verified test fixtures for `lam_rankine/problems.json` using an independent
64-bit Python/NumPy reference oracle matching Chine's RankineFS.swift / DualScalar.swift.
"""
from __future__ import annotations

import json
import math
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INV4PI = 1.0 / (4.0 * math.pi)


def v3_dict(v):
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def make_panel_geom(p0, p1, p2, p3):
    p0, p1, p2, p3 = [np.asarray(p, dtype=np.float64) for p in (p0, p1, p2, p3)]
    cent = 0.25 * (p0 + p1 + p2 + p3)
    d1 = p2 - p0
    d2 = p3 - p1
    n_raw = np.cross(d1, d2)
    area = 0.5 * float(np.linalg.norm(n_raw))
    norm = n_raw / max(float(np.linalg.norm(n_raw)), 1e-24)
    diag = max(float(np.linalg.norm(d1)), float(np.linalg.norm(d2)))
    return {
        "p0": p0, "p1": p1, "p2": p2, "p3": p3,
        "cent": cent, "norm": norm, "area": area, "diag": diag,
    }


def panel_to_json(p):
    return {
        "p0": v3_dict(p["p0"]), "p1": v3_dict(p["p1"]),
        "p2": v3_dict(p["p2"]), "p3": v3_dict(p["p3"]),
        "cent": v3_dict(p["cent"]), "norm": v3_dict(p["norm"]),
        "area": float(p["area"]), "diag": float(p["diag"]),
    }


def fs_panel_to_json(p):
    d = panel_to_json(p)
    d["colloc"] = v3_dict(p["colloc"])
    return d


def reflect_y(p):
    def ry(v):
        return np.array([v[0], -v[1], v[2]], dtype=np.float64)
    return {
        "p0": ry(p["p0"]), "p1": ry(p["p3"]), "p2": ry(p["p2"]), "p3": ry(p["p1"]),
        "cent": ry(p["cent"]), "norm": ry(p["norm"]), "area": p["area"], "diag": p["diag"],
    }


def reflect_z(p, two_surf_z):
    def rz(v):
        return np.array([v[0], v[1], two_surf_z - v[2]], dtype=np.float64)
    n = p["norm"]
    return {
        "p0": rz(p["p0"]), "p1": rz(p["p3"]), "p2": rz(p["p2"]), "p3": rz(p["p1"]),
        "cent": rz(p["cent"]), "norm": np.array([n[0], n[1], -n[2]], dtype=np.float64),
        "area": p["area"], "diag": p["diag"],
    }


def smooth5(t):
    u = max(0.0, min(1.0, t))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def tri_sd_ref(pt, a, b, c, active=True):
    n_raw = np.cross(b - a, c - a)
    a2 = float(np.linalg.norm(n_raw))
    if a2 <= 1e-13:
        return 0.0, 0.0
    n_tri = n_raw / a2
    ua, ub, uc = pt - a, pt - b, pt - c
    ra = math.sqrt(float(np.dot(ua, ua)) + 1e-24)
    rb = math.sqrt(float(np.dot(ub, ub)) + 1e-24)
    rc = math.sqrt(float(np.dot(uc, uc)) + 1e-24)
    ha, hb, hc = ua / ra, ub / rb, uc / rc
    det = float(np.dot(ha, np.cross(hb, hc)))
    d_ab, d_bc, d_ca = float(np.dot(ha, hb)), float(np.dot(hb, hc)), float(np.dot(hc, ha))
    if d_ab < d_bc and d_ab < d_ca:
        p, q, r = ha, hb, hc
    elif d_bc < d_ca:
        p, q, r = hb, hc, ha
    else:
        p, q, r = hc, ha, hb
    s = p + q
    den = float(np.dot(s, 0.5 * s + r))
    omega = 2.0 * math.atan2(det, den) if (active and det * det + den * den > 1e-26) else 0.0
    z = float(np.dot(ua, n_tri)) if active else 0.0
    edge_sum = 0.0
    for pm, pp, rm, rp in ((a, b, ra, rb), (b, c, rb, rc), (c, a, rc, ra)):
        edge = pp - pm
        le = float(np.linalg.norm(edge))
        if le <= 1e-12:
            continue
        me = np.cross(edge / le, n_tri)
        de = float(np.dot(pm - pt, me))
        u1, u2 = pt - pm, pt - pp
        cross_norm = float(np.dot(np.cross(u1, u2), np.cross(u1, u2)))
        dot_u = float(np.dot(u1, u2))
        prod_r = rp * rm
        edge_rp = cross_norm / max(prod_r - dot_u, 1e-14) if dot_u < 0.0 else (prod_r + dot_u)
        num = max(rp + rm + le, 1e-14)
        den_e = max((2.0 * edge_rp) / num, 1e-14)
        edge_sum += de * math.log(num / den_e)
    return -INV4PI * (edge_sum - z * omega), (INV4PI * omega if active else 0.0)


def quad_sd_ref(pt, p, active=True):
    diff = pt - p["cent"]
    r2 = float(np.dot(diff, diff))
    r = math.sqrt(r2 + 1e-24)
    rho = r / max(p["diag"], 1e-12)
    b_far = -INV4PI * p["area"] / r
    c_far = INV4PI * p["area"] * float(np.dot(diff, p["norm"])) / max(r * r2, 1e-12)
    b1, c1 = tri_sd_ref(pt, p["p0"], p["p1"], p["p2"], active)
    b2, c2 = tri_sd_ref(pt, p["p0"], p["p2"], p["p3"], active)
    b_near = b1 + b2
    c_near = (c1 + c2) if active else -0.5
    w = smooth5((rho - 4.5) * 0.5) if active else 0.0
    return b_near + (b_far - b_near) * w, c_near + (c_far - c_near) * w


def quad_sd_dx_fd(pt, p, h=1e-7):
    ex = np.array([h, 0.0, 0.0])
    bp, cp = quad_sd_ref(pt + ex, p, True)
    bm, cm = quad_sd_ref(pt - ex, p, True)
    return (bp - bm) / (2 * h), (cp - cm) / (2 * h)


def safe_signed_dy(dy):
    return min(dy, -1e-12) if dy < 0.0 else max(dy, 1e-12)


def build_dawson_block_ref(y_grid, damp_w, nx, ny, dx, u_inf, grav, centerline_sym):
    nf = len(y_grid)
    if nx <= 0 or ny <= 0 or nx * ny != nf:
        return [
            {
                "idx0": k, "w0": 0.0,
                "idx1": k, "w1": 0.0,
                "idx2": k, "w2": 0.0,
                "idx3": k, "w3": 0.0,
                "idxL": k, "wL": 0.0,
                "idxR": k, "wR": 0.0,
            }
            for k in range(nf)
        ]
    u2g = u_inf * u_inf / grav
    ug = u_inf / grav
    rows = []
    for k in range(nf):
        i, j = k // ny, k % ny
        if i == 0:
            sw0, sw1, sw2, sw3 = 0.0, 0.0, 0.0, 0.0
        elif i == 1:
            sw0, sw1, sw2, sw3 = 1.0 / dx, -1.0 / dx, 0.0, 0.0
        elif i == 2:
            sw0, sw1, sw2, sw3 = 1.5 / dx, -2.0 / dx, 0.5 / dx, 0.0
        else:
            sw0, sw1, sw2, sw3 = (10.0 / 6.0) / dx, (-15.0 / 6.0) / dx, 1.0 / dx, (-1.0 / 6.0) / dx
        i1 = (i - 1) * ny + j if i >= 1 else k
        i2 = (i - 2) * ny + j if i >= 2 else k
        i3 = (i - 3) * ny + j if i >= 3 else k
        ip = (i - 1) * ny + j if i > 0 else k
        inxt = (i + 1) * ny + j if i + 1 < nx else k
        dx_span = 2.0 * dx if (i > 0 and i + 1 < nx) else dx
        dy_dx = 0.0 if (i == 0 or nx <= 1) else (y_grid[inxt] - y_grid[ip]) / dx_span
        jL = i * ny + (j - 1) if j > 0 else k
        jR = i * ny + (j + 1) if j + 1 < ny else k
        lat_act = (i > 0) and (ny >= 2) and not (j == 0 and centerline_sym)
        if not lat_act:
            wL, wR = 0.0, 0.0
        elif j == 0:
            wL, wR = 0.0, 1.0 / safe_signed_dy(y_grid[jR] - y_grid[k])
        elif j + 1 == ny:
            wL, wR = -1.0 / safe_signed_dy(y_grid[k] - y_grid[jL]), 0.0
        else:
            dyc = safe_signed_dy(y_grid[jR] - y_grid[jL])
            wL, wR = -1.0 / dyc, 1.0 / dyc
        wLat0 = -(wL + wR)
        w0 = ug if i == 0 else (u2g * (sw0 - dy_dx * wLat0) + ug * damp_w[k])
        rows.append({
            "idx0": k, "w0": float(w0),
            "idx1": i1, "w1": float(u2g * sw1),
            "idx2": i2, "w2": float(u2g * sw2),
            "idx3": i3, "w3": float(u2g * sw3),
            "idxL": jL, "wL": float(-u2g * dy_dx * wL),
            "idxR": jR, "wR": float(-u2g * dy_dx * wR),
        })
    return rows


def build_wigley_half_hull(L=4.0, B=0.4, T=0.25, nu=4, nv=2):
    """Build starboard-half (`y >= 0`) Wigley parabolic hull with outward normals + BodyGradStencils."""
    xs = np.linspace(-0.5 * L, 0.5 * L, nu + 1)
    zs = np.linspace(-T, 0.0, nv + 1)  # v=0 keel -> v=nv waterline
    pts = np.zeros((nu + 1, nv + 1, 3))
    for i, x in enumerate(xs):
        fx = max(0.0, 1.0 - (2.0 * x / L) ** 2)
        for j, z in enumerate(zs):
            fz = max(0.0, 1.0 - (z / T) ** 2)
            y = 0.5 * B * fx * fz
            pts[i, j] = [x, y, z]

    panels = []
    for i in range(nu):
        for j in range(nv):
            # Outward normal on starboard half (+y): (p1-p0) along +x, (p3-p0) along +z -> cross is -y,
            # so order (p00, p01, p11, p10) gives (+z) x (+x) = +y (outward into fluid)!
            p = make_panel_geom(pts[i, j], pts[i, j + 1], pts[i + 1, j + 1], pts[i + 1, j])
            panels.append(p)

    # Surface gradient stencils along u (i=0..nu-1) and v (j=0..nv-1):
    stencils = []
    for i in range(nu):
        for j in range(nv):
            idx = i * nv + j
            c0 = panels[idx]["cent"]
            n0 = panels[idx]["norm"]
            # u-direction stencil:
            if nu == 1:
                iUm, iU0, iUp = idx, idx, idx
                wUm, wU0, wUp = 0.0, 0.0, 0.0
                tU = np.array([1.0, 0.0, 0.0])
            elif i == 0:
                iUm, iU0, iUp = idx, idx, (i + 1) * nv + j
                du = panels[iUp]["cent"] - c0
                ds = max(float(np.linalg.norm(du)), 1e-12)
                tU = du / ds
                wUm, wU0, wUp = 0.0, -1.0 / ds, 1.0 / ds
            elif i == nu - 1:
                iUm, iU0, iUp = (i - 1) * nv + j, idx, idx
                du = c0 - panels[iUm]["cent"]
                ds = max(float(np.linalg.norm(du)), 1e-12)
                tU = du / ds
                wUm, wU0, wUp = -1.0 / ds, 1.0 / ds, 0.0
            else:
                iUm, iU0, iUp = (i - 1) * nv + j, idx, (i + 1) * nv + j
                du = panels[iUp]["cent"] - panels[iUm]["cent"]
                ds = max(float(np.linalg.norm(du)), 1e-12)
                tU = du / ds
                wUm, wU0, wUp = -1.0 / ds, 0.0, 1.0 / ds
            # Project tU into panel tangent plane:
            tU = tU - np.dot(tU, n0) * n0
            tU /= max(float(np.linalg.norm(tU)), 1e-12)

            # v-direction stencil:
            if nv == 1:
                iVm, iV0, iVp = idx, idx, idx
                wVm, wV0, wVp = 0.0, 0.0, 0.0
                tV = np.cross(n0, tU)
            elif j == 0:
                iVm, iV0, iVp = idx, idx, i * nv + (j + 1)
                dv = panels[iVp]["cent"] - c0
                ds = max(float(np.linalg.norm(dv)), 1e-12)
                tV = dv / ds
                wVm, wV0, wVp = 0.0, -1.0 / ds, 1.0 / ds
            elif j == nv - 1:
                iVm, iV0, iVp = i * nv + (j - 1), idx, idx
                dv = c0 - panels[iVm]["cent"]
                ds = max(float(np.linalg.norm(dv)), 1e-12)
                tV = dv / ds
                wVm, wV0, wVp = -1.0 / ds, 1.0 / ds, 0.0
            else:
                iVm, iV0, iVp = i * nv + (j - 1), idx, i * nv + (j + 1)
                dv = panels[iVp]["cent"] - panels[iVm]["cent"]
                ds = max(float(np.linalg.norm(dv)), 1e-12)
                tV = dv / ds
                wVm, wV0, wVp = -1.0 / ds, 0.0, 1.0 / ds
            tV = tV - np.dot(tV, n0) * n0
            tV /= max(float(np.linalg.norm(tV)), 1e-12)

            stencils.append({
                "tU": v3_dict(tU), "iUm": iUm, "wUm": wUm, "iU0": iU0, "wU0": wU0, "iUp": iUp, "wUp": wUp,
                "tV": v3_dict(tV), "iVm": iVm, "wVm": wVm, "iV0": iV0, "wV0": wV0, "iVp": iVp, "wVp": wVp,
                "activeWeight": 1.0,
            })
    return panels, stencils


def build_fs_grid_outside_hull(L=4.0, B=0.4, nx=6, ny=2, surface_z=0.0):
    """Build starboard (`y >= 0`) curvilinear free-surface grid with upstream Dawson collocation shift (28% from LE)."""
    x0, x1 = -0.9 * L, 1.4 * L
    xs = np.linspace(x0, x1, nx + 1)
    dx = float(xs[1] - xs[0])
    etas = np.linspace(0.0, 1.0, ny + 1)
    w_lat = 1.2 * L

    def y_inner(x):
        if abs(x) < 0.5 * L:
            return 0.5 * B * max(0.0, 1.0 - (2.0 * x / L) ** 2) + 0.02 * L
        return 0.02 * L

    pts = np.zeros((nx + 1, ny + 1, 3))
    for i, x in enumerate(xs):
        yi = y_inner(x)
        for j, eta in enumerate(etas):
            y = yi + w_lat * (0.25 * eta + 0.75 * eta * eta)
            pts[i, j] = [x, y, surface_z]

    fs_panels = []
    y_grid = []
    damp_w = []
    for i in range(nx):
        for j in range(ny):
            p00, p10, p11, p01 = pts[i, j], pts[i + 1, j], pts[i + 1, j + 1], pts[i, j + 1]
            # Upward normal (+z): (p10-p00) = +x, (p01-p00) = +y -> +x x +y = +z!
            p = make_panel_geom(p00, p10, p11, p01)
            m_fore = 0.5 * (p00 + p01)
            m_aft = 0.5 * (p10 + p11)
            p["colloc"] = 0.72 * m_fore + 0.28 * m_aft
            fs_panels.append(p)
            y_grid.append(float(p["colloc"][1]))
            eta_mid = 0.5 * (etas[j] + etas[j + 1])
            s = max(0.0, (eta_mid - 0.72) / 0.28)
            damp_w.append(2.0 * s * s)

    return fs_panels, y_grid, damp_w, dx


def build_waterline_segs(body_panels, fs_panels, nu, nv, y_sym=True):
    """Build waterline lip segments along top row j = nv - 1 matching nearest FS panel."""
    sym_f = 2.0 if y_sym else 1.0
    segs = []
    for i in range(nu):
        p = body_panels[i * nv + (nv - 1)]
        # Top edge from p1 (x_i, y_i, 0) to p2 (x_{i+1}, y_{i+1}, 0):
        edge = p["p2"] - p["p1"]
        ds = float(np.linalg.norm(edge[:2]))
        # Outward horizontal normal (dy, -dx) / ds:
        nx_wl = edge[1] / max(ds, 1e-12)
        mid = 0.5 * (p["p1"] + p["p2"])
        # Find 2 closest FS panels for smooth interpolation:
        dists = [(float(np.linalg.norm(fp["colloc"] - mid)), k) for k, fp in enumerate(fs_panels)]
        dists.sort()
        k0, k1 = dists[0][1], dists[min(1, len(dists) - 1)][1]
        w0 = 1.0 / max(dists[0][0], 1e-6)
        w1 = 1.0 / max(dists[min(1, len(dists) - 1)][0], 1e-6)
        s = w0 + w1
        segs.append({
            "fsIdx0": int(k0), "fsW0": float(w0 / s),
            "fsIdx1": int(k1), "fsW1": float(w1 / s),
            "nxDs": float(sym_f * nx_wl * ds),
        })
    return segs


def solve_rankine_ref(body, fs, dawson, u_inf, grav, surface_z, y_sym):
    nB, nF = len(body), len(fs)
    M = nB + nF
    two_z = 2.0 * surface_z
    v_rel = np.array([u_inf, 0.0, 0.0])
    sigma = np.array([-float(np.dot(v_rel, p["norm"])) for p in body])

    aBB = np.zeros((nB, nB))
    bBB = np.zeros((nB, nB))
    for i, pi in enumerate(body):
        for j, pj in enumerate(body):
            b0, c0 = quad_sd_ref(pi["cent"], pj, i != j)
            bz, cz = quad_sd_ref(pi["cent"], reflect_z(pj, two_z), True)
            b, c = b0 + bz, c0 + cz
            if y_sym:
                py = reflect_y(pj)
                by0, cy0 = quad_sd_ref(pi["cent"], py, True)
                byz, cyz = quad_sd_ref(pi["cent"], reflect_z(py, two_z), True)
                b += by0 + byz
                c += cy0 + cyz
            bBB[i, j] = b
            aBB[i, j] = c
    rhsBB = -bBB @ sigma
    muRL = np.linalg.solve(aBB, rhsBB)

    aBF = np.zeros((nB, nF))
    for i, pi in enumerate(body):
        for j, fj in enumerate(fs):
            b0, _ = quad_sd_ref(pi["cent"], fj, True)
            if y_sym:
                b0 += quad_sd_ref(pi["cent"], reflect_y(fj), True)[0]
            aBF[i, j] = b0

    dBx = np.zeros((nF, nB))
    dCx = np.zeros((nF, nB))
    for i, fi in enumerate(fs):
        for j, pj in enumerate(body):
            db, dc = quad_sd_dx_fd(fi["colloc"], pj)
            if y_sym:
                dby, dcy = quad_sd_dx_fd(fi["colloc"], reflect_y(pj))
                db += dby
                dc += dcy
            dBx[i, j] = 2.0 * db
            dCx[i, j] = 2.0 * dc
    dBxSig = dBx @ sigma

    phiX = np.zeros((nF, nF))
    for i, fi in enumerate(fs):
        for j, fj in enumerate(fs):
            db, _ = quad_sd_dx_fd(fi["colloc"], fj)
            if y_sym:
                db += quad_sd_dx_fd(fi["colloc"], reflect_y(fj))[0]
            phiX[i, j] = db

    def apply_d(mat_or_vec):
        out = np.zeros_like(mat_or_vec)
        for i, dr in enumerate(dawson):
            out[i] = (
                dr["w0"] * mat_or_vec[dr["idx0"]]
                + dr["w1"] * mat_or_vec[dr["idx1"]]
                + dr["w2"] * mat_or_vec[dr["idx2"]]
                + dr["w3"] * mat_or_vec[dr["idx3"]]
                + dr["wL"] * mat_or_vec[dr["idxL"]]
                + dr["wR"] * mat_or_vec[dr["idxR"]]
            )
        return out

    A = np.zeros((M, M))
    A[:nB, :nB] = aBB
    A[:nB, nB:] = aBF
    A[nB:, :nB] = apply_d(dCx)
    A[nB:, nB:] = apply_d(phiX) - 0.5 * np.eye(nF)
    rhs = np.concatenate([rhsBB, -apply_d(dBxSig)])
    sol = np.linalg.solve(A, rhs)
    mu = sol[:nB]
    sigmaFS = sol[nB:]
    phiXFS = dBxSig + dCx @ mu + phiX @ sigmaFS
    zetaFS = -(u_inf / grav) * phiXFS
    return mu, muRL, sigmaFS, zetaFS


def integrate_loads_ref(body, stencils, wl_segs, mu, muRL, zetaFS, u_inf, rho, grav, x_ref, y_sym):
    v_rel = np.array([u_inf, 0.0, 0.0])
    sym_f = 2.0 if y_sym else 1.0

    def sum_loads(m_vec):
        tot = np.zeros(3)
        for p, gs in zip(body, stencils):
            tU = np.array([gs["tU"]["x"], gs["tU"]["y"], gs["tU"]["z"]])
            tV = np.array([gs["tV"]["x"], gs["tV"]["y"], gs["tV"]["z"]])
            dmu_u = gs["wUm"] * m_vec[gs["iUm"]] + gs["wU0"] * m_vec[gs["iU0"]] + gs["wUp"] * m_vec[gs["iUp"]]
            dmu_v = gs["wVm"] * m_vec[gs["iVm"]] + gs["wV0"] * m_vec[gs["iV0"]] + gs["wVp"] * m_vec[gs["iVp"]]
            grad_mu = tU * dmu_u + tV * dmu_v
            v_tan = v_rel - p["norm"] * float(np.dot(v_rel, p["norm"]))
            v_surf = v_tan + grad_mu
            p_dyn = 0.5 * rho * (float(np.dot(v_rel, v_rel)) - float(np.dot(v_surf, v_surf)))
            wA = gs["activeWeight"] * sym_f * p["area"]
            fx = -p_dyn * p["norm"][0] * wA
            fz = -p_dyn * p["norm"][2] * wA
            my = p["cent"][2] * fx - (p["cent"][0] - x_ref) * fz
            tot += np.array([fx, fz, my])
        return tot

    dyn = sum_loads(mu)
    rl = sum_loads(muRL)
    fx_lip = -0.5 * rho * grav * sum(
        (seg["fsW0"] * zetaFS[seg["fsIdx0"]] + seg["fsW1"] * zetaFS[seg["fsIdx1"]]) ** 2 * seg["nxDs"]
        for seg in wl_segs
    )
    d_wave = float(dyn[0] - rl[0] + fx_lip)
    return {
        "dWave": d_wave, "fZDyn": float(dyn[1]), "mYDyn": float(dyn[2]),
        "fXLip": float(fx_lip), "fXDyn": float(dyn[0]), "fXRL": float(rl[0]),
    }


def main():
    # 1. r1_panel_sd_dx: 2 FS points x 2 body panels, ySym=false and ySym=true:
    pts1 = [np.array([-0.5, 0.4, 0.0]), np.array([0.8, 1.1, 0.0])]
    pA = make_panel_geom([-0.8, 0.2, -0.5], [-0.8, 0.2, -0.1], [-0.2, 0.35, -0.1], [-0.2, 0.35, -0.5])
    pB = make_panel_geom([0.1, 0.3, -0.6], [0.1, 0.3, -0.15], [0.7, 0.15, -0.15], [0.7, 0.15, -0.6])
    r1_tests = []
    for y_sym in (False, True):
        out_flat = []
        for pt in pts1:
            for p in (pA, pB):
                db, dc = quad_sd_dx_fd(pt, p)
                if y_sym:
                    dby, dcy = quad_sd_dx_fd(pt, reflect_y(p))
                    db += dby
                    dc += dcy
                out_flat.append({"pair": [2.0 * db, 2.0 * dc]})
        r1_tests.append({
            "in": [[v3_dict(pt) for pt in pts1], [panel_to_json(pA), panel_to_json(pB)], y_sym],
            "out": out_flat,
        })

    # 2. r2_build_dawson_block: 5 x 3 curvilinear block (increasing y, decreasing port-side y, and mismatched shape guard):
    nx2, ny2, dx2, u2, g2 = 5, 3, 0.5, 2.2, 9.81
    y2 = [0.2 + 0.05 * i + 0.4 * j + 0.1 * j * j for i in range(nx2) for j in range(ny2)]
    y2_dec = [-y for y in y2]
    d2 = [0.0 if j < 2 else 0.5 for i in range(nx2) for j in range(ny2)]
    r2_out_sym = build_dawson_block_ref(y2, d2, nx2, ny2, dx2, u2, g2, True)
    r2_out_nosym = build_dawson_block_ref(y2, d2, nx2, ny2, dx2, u2, g2, False)
    r2_out_dec = build_dawson_block_ref(y2_dec, d2, nx2, ny2, dx2, u2, g2, False)
    r2_out_bad_shape = build_dawson_block_ref(y2, d2, nx2 - 1, ny2, dx2, u2, g2, False)

    # 3 & 4 & 5: compact 3x1 Wigley half-hull (3 body panels) + 5x2 FS grid (10 FS panels, M=13) for fast FD @grad!
    body3, st3 = build_wigley_half_hull(L=4.0, B=0.5, T=0.3, nu=3, nv=1)
    fs3, yg3, dw3, dx3 = build_fs_grid_outside_hull(L=4.0, B=0.5, nx=5, ny=2, surface_z=0.0)
    u3, rho3, g3 = 2.0, 1025.0, 9.81
    daw3 = build_dawson_block_ref(yg3, dw3, 5, 2, dx3, u3, g3, False)
    wl3 = build_waterline_segs(body3, fs3, 3, 1, y_sym=True)
    cidx3 = list(range(len(body3) + len(fs3)))
    mu3, muRL3, sig3, zeta3 = solve_rankine_ref(body3, fs3, daw3, u3, g3, 0.0, True)
    loads3 = integrate_loads_ref(body3, st3, wl3, mu3, muRL3, zeta3, u3, rho3, g3, 0.0, True)

    # Larger 4x2 Wigley half-hull (8 body panels) + 6x2 FS grid (12 FS panels, M=20) second primal check:
    body4, st4 = build_wigley_half_hull(L=4.0, B=0.4, T=0.25, nu=4, nv=2)
    fs4, yg4, dw4, dx4 = build_fs_grid_outside_hull(L=4.0, B=0.4, nx=6, ny=2, surface_z=0.0)
    u4 = 2.2
    daw4 = build_dawson_block_ref(yg4, dw4, 6, 2, dx4, u4, g3, False)
    wl4 = build_waterline_segs(body4, fs4, 4, 2, y_sym=True)
    cidx4 = list(range(len(body4) + len(fs4)))
    mu4, muRL4, sig4, zeta4 = solve_rankine_ref(body4, fs4, daw4, u4, g3, 0.0, True)
    loads4 = integrate_loads_ref(body4, st4, wl4, mu4, muRL4, zeta4, u4, rho3, g3, 0.0, True)

    # Equilibrium fixture (stiff hydrostatic restoring kHeave, kPitch for clean rapid convergence):
    k_heave = 1.5e4
    k_pitch = 2.5e4
    k_cross = 500.0

    def xform_pt(p, x_ref, sink, trim):
        dx = p[0] - x_ref
        ct, st = math.cos(trim), math.sin(trim)
        return np.array([x_ref + dx * ct + p[2] * st, p[1], -dx * st + p[2] * ct - sink], dtype=np.float64)

    def xform_dir(d, trim):
        ct, st = math.cos(trim), math.sin(trim)
        return np.array([d[0] * ct + d[2] * st, d[1], -d[0] * st + d[2] * ct], dtype=np.float64)

    def eval_eq_state(body0, st0, fs, daw, wl, u_inf, rho, grav, surf_z, x_ref, y_sym, sink, trim):
        b_at = []
        for p in body0:
            b_at.append({
                "p0": xform_pt(p["p0"], x_ref, sink, trim),
                "p1": xform_pt(p["p1"], x_ref, sink, trim),
                "p2": xform_pt(p["p2"], x_ref, sink, trim),
                "p3": xform_pt(p["p3"], x_ref, sink, trim),
                "cent": xform_pt(p["cent"], x_ref, sink, trim),
                "norm": xform_dir(p["norm"], trim),
                "area": p["area"],
                "diag": p["diag"],
            })
        s_at = []
        for gs in st0:
            tu = np.array([gs["tU"]["x"], gs["tU"]["y"], gs["tU"]["z"]], dtype=np.float64)
            tv = np.array([gs["tV"]["x"], gs["tV"]["y"], gs["tV"]["z"]], dtype=np.float64)
            g2 = dict(gs)
            g2["tU"] = v3_dict(xform_dir(tu, trim))
            g2["tV"] = v3_dict(xform_dir(tv, trim))
            s_at.append(g2)
        mu_e, muRL_e, _, zeta_e = solve_rankine_ref(b_at, fs, daw, u_inf, grav, surf_z, y_sym)
        return integrate_loads_ref(b_at, s_at, wl, mu_e, muRL_e, zeta_e, u_inf, rho, grav, x_ref, y_sym)

    det_k = max(k_heave * k_pitch - k_cross * k_cross, 1e-9)
    inv_det_k = 1.0 / det_k
    l_scale = max(math.sqrt(k_pitch / max(k_heave, 1e-9)), 1.0)
    sink, trim = 0.0, 0.0
    for _ in range(60):
        ld = eval_eq_state(body3, st3, fs3, daw3, wl3, u3, rho3, g3, 0.0, 0.0, True, sink, trim)
        r_z = ld["fZDyn"] + k_heave * sink + k_cross * trim
        r_m = ld["mYDyn"] - k_cross * sink - k_pitch * trim
        ds = max(-0.25, min(0.25, (k_pitch * r_z + k_cross * r_m) * inv_det_k))
        dth = max(-0.15, min(0.15, (-k_cross * r_z - k_heave * r_m) * inv_det_k))
        sink = sink - 0.7 * ds
        trim = max(-0.4, min(0.4, trim - 0.7 * dth))
        f_scale = max(1.0, max(k_heave * 0.1, abs(ld["fZDyn"])))
        rel_res = max(abs(r_z) / f_scale, abs(r_m) / (f_scale * l_scale))
        if rel_res <= 1e-11:
            break
    eq_out = {"tuple": [sink, trim]}

    probs = [
        {
            "id": "r1_panel_sd_dx",
            "title": "F64 Katz-Plotkin Rigid-Lid Streamwise Derivatives (dBx, dCx)",
            "effect": "pts panels ySym -- Buf2D[Complex(dBx, dCx), M, N]",
            "description": "Evaluates analytical streamwise derivatives (dB/dx, dC/dx) on z = surfaceZ with rigid-lid (2x) and optional y-symmetry images (exact 2-triangle Katz-Plotkin for rho <= 4.5, smooth5-blended to far-field monopole/dipole over 4.5..6.5 diagonals), verified against central FD of quadSd.",
            "tests": r1_tests,
        },
        {
            "id": "r2_build_dawson_block",
            "title": "Curvilinear 4-Point Dawson Upstream Free-Surface Stencil + Rayleigh Sponge",
            "effect": "yGrid dampW nx ny dx uInf grav centerlineSym -- Buf[DawsonRow, NF]",
            "description": "Builds sparse 6-tap curvilinear Dawson upstream finite-difference rows with inflow radiation BC (i=0), Rayleigh lateral sponge, signed -dy/dx * df/dy metric correction, and nx*ny == NF bounds guard.",
            "tests": [
                {"in": [y2, d2, nx2, ny2, dx2, u2, g2, True], "out": r2_out_sym},
                {"in": [y2, d2, nx2, ny2, dx2, u2, g2, False], "out": r2_out_nosym},
                {"in": [y2_dec, d2, nx2, ny2, dx2, u2, g2, False], "out": r2_out_dec},
                {"in": [y2, d2, nx2 - 1, ny2, dx2, u2, g2, False], "out": r2_out_bad_shape},
            ],
        },
        {
            "id": "r3_rankine_fs_solve",
            "title": "Coupled Morino + Dawson Free-Surface Rankine BEM Solver (Solver.luSolve)",
            "effect": "body fs dawson coupledIdx uInf grav surfaceZ ySym -- (mu, sigmaFS, zetaFS)",
            "description": "Assembles coupled (NB+NF)x(NB+NF) rigid-lid Morino + Dawson linearized free-surface system via tabulate2d -> Buf2D and solves via Solver.luSolve.",
            "tests": [
                {
                    "in": [[panel_to_json(p) for p in body3], [fs_panel_to_json(f) for f in fs3], daw3, cidx3, u3, g3, 0.0, True],
                    "out": {"tuple": [mu3.tolist(), sig3.tolist(), zeta3.tolist()]},
                },
            ],
        },
        {
            "id": "r4_rankine_fs_loads",
            "title": "Free-Surface Rankine BEM Wave Resistance, Dynamic Pressure Loads, & Waterline Lip",
            "effect": "body gradSt fs dawson wlSegs coupledIdx uInf rho grav surfaceZ xRef ySym -- RankineForces",
            "description": "End-to-end coupled Rankine BEM + rigid-lid tare subtraction + Bernoulli dynamic pressure + second-order waterline lip drag.",
            "tests": [
                {
                    "in": [[panel_to_json(p) for p in body3], st3, [fs_panel_to_json(f) for f in fs3], daw3, wl3, cidx3, u3, rho3, g3, 0.0, 0.0, True],
                    "out": loads3,
                },
                {
                    "in": [[panel_to_json(p) for p in body4], st4, [fs_panel_to_json(f) for f in fs4], daw4, wl4, cidx4, u4, rho3, g3, 0.0, 0.0, True],
                    "out": loads4,
                },
            ],
        },
        {
            "id": "r5_rankine_equilibrium",
            "title": "Dynamic 2-DOF Sinkage-Trim Rankine Equilibrium (Solver.converge + Solver.luSolve + IFT @grad)",
            "effect": "body0 gradSt0 fs dawson wlSegs coupledIdx uInf rho grav surfaceZ xRef ySym kHeave kPitch kCross sink0 trim0 -- (sinkEq, trimEq)",
            "description": "Balances coupled Rankine BEM dynamic lift & pitching moment against hydrostatic restoring stiffness using Solver.converge with exact IFT reverse-mode AD.",
            "tests": [
                {
                    "in": [
                        [panel_to_json(p) for p in body3], st3, [fs_panel_to_json(f) for f in fs3],
                        daw3, wl3, cidx3, u3, rho3, g3, 0.0, 0.0, True,
                        k_heave, k_pitch, k_cross, 0.0, 0.0,
                    ],
                    "out": eq_out,
                },
            ],
        },
    ]

    out_path = os.path.join(ROOT, "lam_rankine", "problems.json")
    with open(out_path, "w") as f:
        json.dump(probs, f, indent=2)
    print(f"Wrote {out_path}")
    print(f"  loads3 (3x1 + 5x2): {loads3}")
    print(f"  loads4 (4x2 + 6x2): {loads4}")
    print(f"  eq3    (sink, trim): ({sink:.8e}, {trim:.8e})")


if __name__ == "__main__":
    main()
