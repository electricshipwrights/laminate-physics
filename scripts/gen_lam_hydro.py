#!/usr/bin/env python3
"""
Independent 64-bit Python reference oracle & deterministic fixture generator
for `lam_hydro/hydrostatics.lay` (`MeshTri[F64]` + `SE(3)` `RigidPose[F64]`).

Generates `lam_hydro/problems.json` covering all 6 kernels:
  1. `hydro_mesh_widen_f32`
  2. `hydro_mesh_eval`      (`@grad`)
  3. `hydro_mesh_eq_1dof`   (`@grad`)
  4. `hydro_mesh_eq_2dof`   (`@grad`)
  5. `hydro_mesh_gz_curve`
  6. `hydro_mesh_stability`
"""
from __future__ import annotations

import json
import math
import os
from typing import Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# =============================================================================
# 1. Exact 64-bit Python Mesh & SE(3) Hydrostatics Oracle
# =============================================================================

def v3_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v3_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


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


def quat_normalize(q):
    w, x, y, z = q
    inv = 1.0 / math.sqrt(w * w + x * x + y * y + z * z + 1.0e-24)
    return (w * inv, x * inv, y * inv, z * inv)


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_roll_x(phi: float):
    return (math.cos(0.5 * phi), math.sin(0.5 * phi), 0.0, 0.0)


def quat_pitch_y(theta: float):
    return (math.cos(0.5 * theta), 0.0, math.sin(0.5 * theta), 0.0)


def quat_to_rot(q):
    w, x, y, z = quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def rot_mul_vec(rot, v):
    return (v3_dot(rot[0], v), v3_dot(rot[1], v), v3_dot(rot[2], v))


def make_box_tris(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
    """Outward-oriented 12-triangle closed box `[x0,x1] x [y0,y1] x [z0,z1]`."""
    p000 = (x0, y0, z0)
    p100 = (x1, y0, z0)
    p110 = (x1, y1, z0)
    p010 = (x0, y1, z0)
    p001 = (x0, y0, z1)
    p101 = (x1, y0, z1)
    p111 = (x1, y1, z1)
    p011 = (x0, y1, z1)
    return [
        # Bottom (-z)
        (p000, p010, p110), (p000, p110, p100),
        # Top (+z)
        (p001, p101, p111), (p001, p111, p011),
        # Back (-x)
        (p000, p001, p011), (p000, p011, p010),
        # Front (+x)
        (p100, p110, p111), (p100, p111, p101),
        # Right (-y)
        (p000, p100, p101), (p000, p101, p001),
        # Left (+y)
        (p010, p011, p111), (p010, p111, p110),
    ]


def make_wedge_box_tris(length: float = 4.0, beam: float = 1.0, depth: float = 1.0):
    """Closed 16-triangle V-bottom hull (`z in [-depth/2, +depth/2]`) for nontrivial trim/GZ."""
    hb = 0.5 * beam
    z_keel = -0.5 * depth
    z_chine = -0.15 * depth
    z_deck = 0.5 * depth
    # Tapered bow at x = length (half beam 0.2*hb), full transom at x = 0
    s0 = [(0.0, 0.0, z_keel), (0.0, hb, z_chine), (0.0, hb, z_deck), (0.0, -hb, z_deck), (0.0, -hb, z_chine)]
    s1 = [(length, 0.0, z_keel + 0.05), (length, 0.35 * hb, z_chine + 0.05), (length, 0.45 * hb, z_deck + 0.05),
          (length, -0.45 * hb, z_deck + 0.05), (length, -0.35 * hb, z_chine + 0.05)]
    tris = []
    # Side & bottom & deck quads (outward normal): loop around section CCW in (y, z)
    for k in range(5):
        kn = (k + 1) % 5
        a0, b0 = s0[k], s0[kn]
        a1, b1 = s1[k], s1[kn]
        # Along +x with (a0 -> b0) CCW in (y,z): (a1 - a0) x (b0 - a0) points INWARD, so outward is (a0, b0, b1), (a0, b1, a1)
        tris.append((a0, b0, b1))
        tris.append((a0, b1, a1))
    # Stern cap at x = 0 (outward -x): CW in (y,z) -> reverse of CCW fan
    for k in range(1, 4):
        tris.append((s0[0], s0[k + 1], s0[k]))
    # Bow cap at x = length (outward +x): CCW in (y,z)
    for k in range(1, 4):
        tris.append((s1[0], s1[k], s1[k + 1]))
    return tris


def flatten_tris(tris) -> list[float]:
    """Flatten `[(a, b, c), ...]` into `9 * NT` floats matching `Buf[MeshTri[F64], NT]`."""
    out: list[float] = []
    for a, b, c in tris:
        out.extend((float(a[0]), float(a[1]), float(a[2]),
                    float(b[0]), float(b[1]), float(b[2]),
                    float(c[0]), float(c[1]), float(c[2])))
    return out


def flatten_pose(cg, pivot, quat) -> list[float]:
    """Flatten `(cg, pivot, quat)` into 10 floats matching `RigidPose[F64]`."""
    return [
        float(cg[0]), float(cg[1]), float(cg[2]),
        float(pivot[0]), float(pivot[1]), float(pivot[2]),
        float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
    ]


def mesh_signed_volume(tris) -> float:
    return sum((1.0 / 6.0) * v3_dot(a, v3_cross(b, c)) for a, b, c in tris)


def loft_sections_to_tris(sections):
    """Loft `[(x_i, [(y, z), ...]), ...]` (CCW in `(y, z)`, uniform vertex count) into a closed outward mesh."""
    if len(sections) < 2:
        raise ValueError("need at least 2 stations to loft")
    # Ensure stations are ordered by increasing x
    if sections[-1][0] < sections[0][0]:
        sections = list(reversed(sections))
    m = len(sections[0][1])
    pts = [[(float(x), float(y), float(z)) for (y, z) in poly] for x, poly in sections]
    tris = []
    for i in range(len(pts) - 1):
        s0, s1 = pts[i], pts[i + 1]
        for k in range(m):
            kn = (k + 1) % m
            a0, b0 = s0[k], s0[kn]
            a1, b1 = s1[k], s1[kn]
            tris.append((a0, b0, b1))
            tris.append((a0, b1, a1))
    # Aft cap at x_0 (outward -x) and bow cap at x_{-1} (outward +x)
    c0 = (pts[0][0][0], sum(p[1] for p in pts[0]) / m, sum(p[2] for p in pts[0]) / m)
    c1 = (pts[-1][0][0], sum(p[1] for p in pts[-1]) / m, sum(p[2] for p in pts[-1]) / m)
    for k in range(m):
        kn = (k + 1) % m
        tris.append((c0, pts[0][kn], pts[0][k]))
        tris.append((c1, pts[-1][k], pts[-1][kn]))
    if mesh_signed_volume(tris) < 0.0:
        tris = [(a, c, b) for (a, b, c) in tris]
    return tris


def _loft_symmetric_half_grid(grid, sym_fore_aft: bool = False):
    """Loft a starboard half-surface `grid[i][j] = (x_i, y>=0, z_j)` into a bit-symmetric closed outward mesh."""
    nu = len(grid)
    nv = len(grid[0])
    mir = lambda p: (p[0], -p[1], p[2])
    tris = []
    for i in range(nu - 1):
        flip_diag = sym_fore_aft and (2 * i >= nu - 1)
        # Starboard (+y) and exact mirror port (-y) hull skin
        for j in range(nv - 1):
            p00, p10 = grid[i][j], grid[i + 1][j]
            p11, p01 = grid[i + 1][j + 1], grid[i][j + 1]
            m00, m10, m11, m01 = mir(p00), mir(p10), mir(p11), mir(p01)
            if not flip_diag:
                tris.append((p00, p01, p11))
                tris.append((p00, p11, p10))
                tris.append((m00, m11, m01))
                tris.append((m00, m10, m11))
            else:
                tris.append((p00, p01, p10))
                tris.append((p01, p11, p10))
                tris.append((m00, m10, m01))
                tris.append((m01, m10, m11))
        # Bottom keel flat (j = 0, outward -z) if y > 0
        b0, b1 = grid[i][0], grid[i + 1][0]
        bm0, bm1 = mir(b0), mir(b1)
        if b0[1] > 0.0 or b1[1] > 0.0:
            tris.append((b0, b1, bm1))
            tris.append((b0, bm1, bm0))
        # Deck cap (j = nv - 1, outward +z)
        d0, d1 = grid[i][nv - 1], grid[i + 1][nv - 1]
        dm0, dm1 = mir(d0), mir(d1)
        tris.append((d0, dm0, dm1))
        tris.append((d0, dm1, d1))
    # Aft cap at i = 0 (outward -x) & bow cap at i = nu - 1 (outward +x)
    for j in range(nv - 1):
        a0, a1 = grid[0][j], grid[0][j + 1]
        am0, am1 = mir(a0), mir(a1)
        tris.append((a0, am0, am1))
        tris.append((a0, am1, a1))
        f0, f1 = grid[-1][j], grid[-1][j + 1]
        fm0, fm1 = mir(f0), mir(f1)
        tris.append((f0, f1, fm1))
        tris.append((f0, fm1, fm0))
    if mesh_signed_volume(tris) < 0.0:
        tris = [(a, c, b) for (a, b, c) in tris]
    return tris


def make_wigley_tris(
    length: float = 10.0,
    beam: float = 1.0,
    draft: float = 0.625,
    freeboard: float = 0.375,
    n_x: int = 40,
    n_z: int = 16,
):
    """Exact outward-CCW closed triangle mesh of a smooth parabolic Wigley hull (bit-symmetric in x & y)."""
    z_levels = [-draft + (draft + freeboard) * (j / n_z) for j in range(n_z + 1)]
    grid = []
    for i in range(n_x + 1):
        x = -0.5 * length + length * (i / n_x)
        fx = max(0.0, 1.0 - (2.0 * x / length) ** 2)
        col = []
        for z in z_levels:
            fz = max(0.0, 1.0 - (z / draft) ** 2) if z <= 0.0 else 1.0
            y = 0.5 * beam * fx * fz
            col.append((x, y, z))
        grid.append(col)
    return _loft_symmetric_half_grid(grid, sym_fore_aft=True)


def offset_table_to_closed_tris(xs, zs, hb, z_cap: float | None = None):
    """Build a closed outward-CCW triangle mesh directly from a symmetric `(xs, zs, half_breadths[ix][iz])` table."""
    xs_f = [float(x) for x in xs]
    zs_f = [float(z) for z in zs]
    if xs_f[-1] < xs_f[0]:
        xs_f = list(reversed(xs_f))
        hb = list(reversed(hb))
    if z_cap is not None:
        keep_z = [z for z in zs_f if z < z_cap - 1e-12]
        keep_z.append(float(z_cap))
    else:
        keep_z = list(zs_f)

    def interp_y(row, zq):
        if zq <= zs_f[0]:
            return max(0.0, float(row[0]))
        if zq >= zs_f[-1]:
            return max(0.0, float(row[-1]))
        for k in range(len(zs_f) - 1):
            if zs_f[k] <= zq <= zs_f[k + 1]:
                dz = zs_f[k + 1] - zs_f[k]
                t = (zq - zs_f[k]) / dz if dz > 1e-15 else 0.0
                return max(0.0, float(row[k]) + t * (float(row[k + 1]) - float(row[k])))
        return max(0.0, float(row[-1]))

    grid = []
    for i, x in enumerate(xs_f):
        row = hb[i]
        col = [(x, interp_y(row, z), z) for z in keep_z]
        grid.append(col)
    return _loft_symmetric_half_grid(grid, sym_fore_aft=False)


def _wet_tri_moments(p0, p1, p2, s: float):
    e1 = v3_sub(p1, p0)
    e2 = v3_sub(p2, p0)
    cr = v3_cross(e1, e2)
    a2z = s * cr[2]
    area = 0.5 * math.sqrt(v3_dot(cr, cr))
    z0, z1, z2 = p0[2], p1[2], p2[2]
    zsum = z0 + z1 + z2
    vol = (1.0 / 6.0) * a2z * zsum
    mx = (1.0 / 24.0) * a2z * (p0[0] * (zsum + z0) + p1[0] * (zsum + z1) + p2[0] * (zsum + z2))
    my = (1.0 / 24.0) * a2z * (p0[1] * (zsum + z0) + p1[1] * (zsum + z1) + p2[1] * (zsum + z2))
    mz = (1.0 / 24.0) * a2z * (z0 * z0 + z1 * z1 + z2 * z2 + z0 * z1 + z1 * z2 + z2 * z0)
    return vol, mx, my, mz, area


def eval_mesh_hydro_py(tris, cg, pivot, quat):
    rot = quat_to_rot(quat)
    vol = mx = my = mz = swet = 0.0
    awp = mx_wp = my_wp = ixx_wp = iyy_wp = 0.0
    vol_tot = 0.0
    for a, b, c in tris:
        vol_tot += (1.0 / 6.0) * v3_dot(a, v3_cross(b, c))
        w = [v3_add(cg, rot_mul_vec(rot, v3_sub(p, pivot))) for p in (a, b, c)]
        s = 1.0
        if w[0][2] > w[1][2]:
            w[0], w[1] = w[1], w[0]
            s = -s
        if w[1][2] > w[2][2]:
            w[1], w[2] = w[2], w[1]
            s = -s
        if w[0][2] > w[1][2]:
            w[0], w[1] = w[1], w[0]
            s = -s
        p0, p1, p2 = w
        if p0[2] >= 0.0:
            continue
        elif p2[2] < 0.0:
            dv, dmx, dmy, dmz, da = _wet_tri_moments(p0, p1, p2, s)
            vol += dv; mx += dmx; my += dmy; mz += dmz; swet += da
        elif p1[2] >= 0.0:
            t01 = -p0[2] / (p1[2] - p0[2])
            t02 = -p0[2] / (p2[2] - p0[2])
            q01 = (p0[0] + t01 * (p1[0] - p0[0]), p0[1] + t01 * (p1[1] - p0[1]), 0.0)
            q02 = (p0[0] + t02 * (p2[0] - p0[0]), p0[1] + t02 * (p2[1] - p0[1]), 0.0)
            dv, dmx, dmy, dmz, da = _wet_tri_moments(p0, q01, q02, s)
            vol += dv; mx += dmx; my += dmy; mz += dmz; swet += da
            qa, qb = q02, q01
            cr = s * (qa[0] * qb[1] - qa[1] * qb[0])
            awp += 0.5 * cr
            mx_wp += (1.0 / 6.0) * (qa[0] + qb[0]) * cr
            my_wp += (1.0 / 6.0) * (qa[1] + qb[1]) * cr
            ixx_wp += (1.0 / 12.0) * (qa[1] ** 2 + qa[1] * qb[1] + qb[1] ** 2) * cr
            iyy_wp += (1.0 / 12.0) * (qa[0] ** 2 + qa[0] * qb[0] + qb[0] ** 2) * cr
        else:
            t02 = -p0[2] / (p2[2] - p0[2])
            t12 = -p1[2] / (p2[2] - p1[2])
            q02 = (p0[0] + t02 * (p2[0] - p0[0]), p0[1] + t02 * (p2[1] - p0[1]), 0.0)
            q12 = (p1[0] + t12 * (p2[0] - p1[0]), p1[1] + t12 * (p2[1] - p1[1]), 0.0)
            for t in ((p0, p1, q12), (p0, q12, q02)):
                dv, dmx, dmy, dmz, da = _wet_tri_moments(t[0], t[1], t[2], s)
                vol += dv; mx += dmx; my += dmy; mz += dmz; swet += da
            qa, qb = q02, q12
            cr = s * (qa[0] * qb[1] - qa[1] * qb[0])
            awp += 0.5 * cr
            mx_wp += (1.0 / 6.0) * (qa[0] + qb[0]) * cr
            my_wp += (1.0 / 6.0) * (qa[1] + qb[1]) * cr
            ixx_wp += (1.0 / 12.0) * (qa[1] ** 2 + qa[1] * qb[1] + qb[1] ** 2) * cr
            iyy_wp += (1.0 / 12.0) * (qa[0] ** 2 + qa[0] * qb[0] + qb[0] ** 2) * cr

    cb = (mx / vol, my / vol, mz / vol) if vol > 1e-30 else (0.0, 0.0, 0.0)
    if awp > 1e-30:
        xcf, ycf = mx_wp / awp, my_wp / awp
        it = max(ixx_wp - awp * ycf * ycf, 0.0)
        il = max(iyy_wp - awp * xcf * xcf, 0.0)
    else:
        xcf = ycf = it = il = 0.0
    bmt = it / vol if vol > 1e-30 else 0.0
    bml = il / vol if vol > 1e-30 else 0.0
    return {
        "vol": vol, "cb": cb, "swet": swet, "awp": awp, "cf": (xcf, ycf),
        "bmT": bmt, "bmL": bml, "volTotal": vol_tot,
        "mx": mx, "my": my, "mz": mz, "ixxWp": ixx_wp, "iyyWp": iyy_wp,
        "mxWp": mx_wp, "myWp": my_wp, "iL": il,
    }


def _mesh_bounds(tris):
    xs = [p[0] for tr in tris for p in tr]
    ys = [p[1] for tr in tris for p in tr]
    zs = [p[2] for tr in tris for p in tr]
    span = (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
    diag = math.sqrt(span[0] ** 2 + span[1] ** 2 + span[2] ** 2 + 1e-24)
    return span, diag


def solve_eq_1dof_py(tris, pose0, target_vol: float):
    cg0, piv, q0 = pose0[0], pose0[1], quat_normalize(pose0[2])
    span, diag = _mesh_bounds(tris)
    depth = max(span[2], 0.05 * diag, 1e-6)
    awp_fl = max(abs(target_vol) / depth, 1e-12) * 0.05
    dz = 0.0
    for _ in range(200):
        cg = (cg0[0], cg0[1], cg0[2] + dz)
        r = eval_mesh_hydro_py(tris, cg, piv, q0)
        fv = r["vol"] - target_vol
        step = max(-0.35 * depth, min(0.35 * depth, fv / max(r["awp"], awp_fl)))
        dz_next = dz + step
        if abs(dz_next - dz) < 1e-13:
            dz = dz_next
            break
        dz = dz_next
    return ((cg0[0], cg0[1], cg0[2] + dz), piv, q0)


def solve_eq_2dof_py(tris, pose0, target_vol: float, my_ext_vol: float = 0.0):
    cg0, piv, q0 = pose0[0], pose0[1], quat_normalize(pose0[2])
    span, diag = _mesh_bounds(tris)
    hull_len = max(span[0], 0.1 * diag, 1e-6)
    depth = max(span[2], 0.05 * diag, 1e-6)
    awp_ref = max(abs(target_vol), 1e-12) / depth
    awp_fl = 0.05 * awp_ref
    il_fl = 0.01 * awp_ref * hull_len * hull_len
    dz, dth = 0.0, 0.0
    for _ in range(250):
        q = quat_mul(quat_pitch_y(dth), q0)
        cg = (cg0[0], cg0[1], cg0[2] + dz)
        r = eval_mesh_hydro_py(tris, cg, piv, q)
        fv = r["vol"] - target_vol
        fm = (r["mx"] - r["vol"] * cg[0]) - my_ext_vol
        awp_s = max(r["awp"], awp_fl)
        has_wp = r["awp"] > awp_fl
        xcf = r["mxWp"] / awp_s if has_wp else cg[0]
        dxcf = max(-0.5 * hull_len, min(0.5 * hull_len, xcf - cg[0])) if has_wp else 0.0
        kth = max(r["iL"] + (r["mz"] - r["vol"] * cg[2]), il_fl)
        raw_dth = -(fm - dxcf * fv) / kth
        raw_dz = (fv / awp_s) + dxcf * raw_dth
        step_dz = max(-0.35 * depth, min(0.35 * depth, raw_dz))
        step_dth = max(-0.20, min(0.20, raw_dth))
        ndz = dz + step_dz
        ndth = max(-1.2, min(1.2, dth + step_dth))
        if max(abs(ndz - dz), abs(ndth - dth)) < 1e-13:
            dz, dth = ndz, ndth
            break
        dz, dth = ndz, ndth
    q = quat_mul(quat_pitch_y(dth), q0)
    cg = (cg0[0], cg0[1], cg0[2] + dz)
    r = eval_mesh_hydro_py(tris, cg, piv, q)
    gz = cg[1] - r["cb"][1]
    return {
        "pose": (cg, piv, q), "dz": dz, "trim": dth,
        "gz": gz, "swet": r["swet"], "bmT": r["bmT"], "bmL": r["bmL"],
        "cb": r["cb"],
    }


def solve_gz_curve_py(tris, base_pose, heels: Sequence[float], target_vol: float):
    cg0, piv, q0 = base_pose[0], base_pose[1], quat_normalize(base_pose[2])
    pts = []
    gm_t0 = 0.0
    for idx, phi in enumerate(heels):
        qh = quat_mul(quat_roll_x(phi), q0)
        eq = solve_eq_2dof_py(tris, (cg0, piv, qh), target_vol, 0.0)
        if idx == 0:
            gm_t0 = (eq["cb"][2] + eq["bmT"]) - eq["pose"][0][2]
        pts.append({
            "phi": phi, "dz": eq["dz"], "trim": eq["trim"],
            "gz": eq["gz"], "pose": eq["pose"],
        })
    return pts, gm_t0


def solve_stability_py(tris, base_pose, heels: Sequence[float], target_vol: float):
    pts, gm_t0 = solve_gz_curve_py(tris, base_pose, heels, target_vol)
    n = len(pts)
    trim0 = pts[0]["trim"]
    best = max(pts, key=lambda p: p["gz"])
    max_gz = best["gz"]
    phi_max_gz = best["phi"]
    min_cross = 1.0e30
    for i in range(n - 1):
        gz0, gz1 = pts[i]["gz"], pts[i + 1]["gz"]
        if gz0 > 0.0 and gz1 <= 0.0:
            phi0, phi1 = pts[i]["phi"], pts[i + 1]["phi"]
            cross = phi0 + (phi1 - phi0) * (gz0 / (gz0 - gz1))
            min_cross = min(min_cross, cross)
    avs = min_cross if min_cross <= pts[-1]["phi"] else pts[-1]["phi"]
    dyn_area = 0.0
    for i in range(n - 1):
        phi0, phi1 = pts[i]["phi"], pts[i + 1]["phi"]
        gz0, gz1 = pts[i]["gz"], pts[i + 1]["gz"]
        if phi1 <= avs:
            dyn_area += 0.5 * (gz0 + gz1) * (phi1 - phi0)
        elif phi0 < avs < phi1:
            dyn_area += 0.5 * gz0 * (avs - phi0)
    return {
        "trim0": trim0, "maxGz": max_gz, "phiMaxGz": phi_max_gz,
        "avs": avs, "dynArea": dyn_area, "gmT0": gm_t0,
    }


# =============================================================================
# 2. Laminate JSON Wire Encoders
# =============================================================================

def jpair(a, b):
    return {"pair": [a, b]}


def j_v3(v):
    return jpair(float(v[0]), jpair(float(v[1]), float(v[2])))


def j_c(a, b):
    return jpair(float(a), float(b))


def j_quat(q):
    return jpair(j_c(q[0], q[1]), j_c(q[2], q[3]))


def j_pose(pose):
    cg, piv, q = pose
    return jpair(j_v3(cg), jpair(j_v3(piv), j_quat(q)))


def j_tri(tr):
    return jpair(j_v3(tr[0]), jpair(j_v3(tr[1]), j_v3(tr[2])))


def j_hydro_res(r):
    return jpair(
        float(r["vol"]),
        jpair(
            j_v3(r["cb"]),
            jpair(
                float(r["swet"]),
                jpair(
                    float(r["awp"]),
                    jpair(
                        j_c(r["cf"][0], r["cf"][1]),
                        jpair(float(r["bmT"]), jpair(float(r["bmL"]), float(r["volTotal"]))),
                    ),
                ),
            ),
        ),
    )


def j_eq_res(e):
    return jpair(
        j_pose(e["pose"]),
        jpair(float(e["gz"]), jpair(float(e["swet"]), jpair(float(e["bmT"]), float(e["bmL"])))),
    )


def j_gz_pt(p):
    return jpair(
        float(p["phi"]),
        jpair(float(p["dz"]), jpair(float(p["trim"]), jpair(float(p["gz"]), j_pose(p["pose"])))),
    )


def j_stab(s):
    return jpair(
        float(s["trim0"]),
        jpair(
            float(s["maxGz"]),
            jpair(float(s["phiMaxGz"]), jpair(float(s["avs"]), jpair(float(s["dynArea"]), float(s["gmT0"])))),
        ),
    )


def main() -> int:
    barge = make_box_tris(0.0, 4.0, -0.5, 0.5, -0.5, 0.5)
    cat = (
        make_box_tris(0.0, 2.0, -0.9, -0.5, -0.3, 0.3)
        + make_box_tris(0.0, 2.0, 0.5, 0.9, -0.3, 0.3)
    )
    wedge = make_wedge_box_tris(4.0, 1.0, 1.0)

    # Analytical sanity assertions against closed-form Scribanti / parallel-axis formulas
    r_barge = eval_mesh_hydro_py(barge, (2.0, 0.0, 0.0), (2.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    assert abs(r_barge["vol"] - 2.0) < 1e-14
    assert abs(r_barge["cb"][2] - (-0.25)) < 1e-14
    assert abs(r_barge["swet"] - 9.0) < 1e-14
    assert abs(r_barge["awp"] - 4.0) < 1e-14
    assert abs(r_barge["bmT"] - (1.0 / 6.0)) < 1e-14
    assert abs(r_barge["bmL"] - (8.0 / 3.0)) < 1e-14
    assert abs(r_barge["volTotal"] - 4.0) < 1e-14

    # Twin-hull catamaran parallel-axis theorem check:
    # Each hull: L=2, B=0.4, T=0.3 -> V_1 = 0.24, A_1 = 0.8, I_T1 = 2*0.4^3/12 = 0.01066667
    # Total V = 0.48, A_wp = 1.6, I_T = 2*(I_T1 + 0.8 * 0.7^2) = 0.80533333, BM_T = I_T / 0.48
    r_cat = eval_mesh_hydro_py(cat, (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    expected_bmt_cat = 2.0 * (2.0 * (0.4 ** 3) / 12.0 + 0.8 * (0.7 ** 2)) / 0.48
    assert abs(r_cat["vol"] - 0.48) < 1e-14
    assert abs(r_cat["awp"] - 1.6) < 1e-14
    assert abs(r_cat["bmT"] - expected_bmt_cat) < 1e-14

    # Exact Scribanti (1904) box-barge GZ check at phi = 0.2 rad (V = 1.0 -> T = 0.25, KG = 0.30):
    # KB = 0.125, BM_T = 1/(12*0.25) = 1/3, GM_T = 0.125 + 1/3 - 0.30 = 0.15833333333333333
    # GZ(phi) = sin(phi) * (GM_T + 0.5 * BM_T * tan(phi)^2)
    barge_base = ((2.0, 0.0, 0.0), (2.0, 0.0, -0.2), (1.0, 0.0, 0.0, 0.0))
    gz_pts_barge, gm_t0_barge = solve_gz_curve_py(barge, barge_base, [0.0, 0.1, 0.2, 0.35, 0.6, 1.0], 1.0)
    bm_exact = 1.0 / 3.0
    gm_exact = 0.125 + bm_exact - 0.30
    assert abs(gm_t0_barge - gm_exact) < 1e-13
    for pt in gz_pts_barge[:3]:
        phi = pt["phi"]
        scribanti = math.sin(phi) * (gm_exact + 0.5 * bm_exact * (math.tan(phi) ** 2))
        assert abs(pt["gz"] - scribanti) < 1e-13, f"phi={phi}: {pt['gz']} vs {scribanti}"

    # Build problem entries
    # 1. hydro_mesh_widen_f32
    t_widen = [
        {
            "in": [[j_tri(tr) for tr in barge[:4]]],
            "out": [j_tri(tr) for tr in barge[:4]],
        }
    ]

    # 2. hydro_mesh_eval (@grad)
    pose_barge_0 = ((2.0, 0.0, 0.0), (2.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    q_tilted = quat_mul(quat_pitch_y(0.08), quat_roll_x(0.22))
    pose_barge_t = ((2.0, 0.0, -0.05), (2.0, 0.0, -0.1), q_tilted)
    r_barge_t = eval_mesh_hydro_py(barge, *pose_barge_t)
    pose_cat_0 = ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    pose_wedge_t = ((1.8, 0.0, -0.03), (1.8, 0.0, -0.15), quat_mul(quat_pitch_y(-0.05), quat_roll_x(0.18)))
    r_wedge_t = eval_mesh_hydro_py(wedge, *pose_wedge_t)

    t_eval = [
        {"in": [[j_tri(tr) for tr in barge], j_pose(pose_barge_0)], "out": j_hydro_res(r_barge)},
        {"in": [[j_tri(tr) for tr in barge], j_pose(pose_barge_t)], "out": j_hydro_res(r_barge_t)},
        {"in": [[j_tri(tr) for tr in cat], j_pose(pose_cat_0)], "out": j_hydro_res(r_cat)},
        {"in": [[j_tri(tr) for tr in wedge], j_pose(pose_wedge_t)], "out": j_hydro_res(r_wedge_t)},
    ]

    # 3. hydro_mesh_eq_1dof (@grad)
    p1_a = ((2.0, 0.0, 0.10), (2.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    eq1_a = solve_eq_1dof_py(barge, p1_a, 1.0)
    assert abs(eq1_a[0][2] - 0.25) < 1e-13
    p1_b = ((2.0, 0.0, -0.05), (2.0, 0.0, -0.15), quat_roll_x(0.20))
    eq1_b = solve_eq_1dof_py(barge, p1_b, 1.5)
    t_eq1 = [
        {"in": [[j_tri(tr) for tr in barge], j_pose(p1_a), 1.0], "out": j_pose(eq1_a)},
        {"in": [[j_tri(tr) for tr in barge], j_pose(p1_b), 1.5], "out": j_pose(eq1_b)},
    ]

    # 4. hydro_mesh_eq_2dof (@grad)
    p2_a = ((2.0, 0.0, 0.0), (2.0, 0.0, -0.2), (1.0, 0.0, 0.0, 0.0))
    eq2_a = solve_eq_2dof_py(barge, p2_a, 1.0, 0.0)
    p2_b = ((1.85, 0.0, 0.0), (1.85, 0.0, -0.18), quat_roll_x(0.15))
    eq2_b = solve_eq_2dof_py(barge, p2_b, 1.4, 0.12)
    p2_c = ((1.70, 0.0, 0.0), (1.70, 0.0, -0.15), quat_roll_x(0.18))
    eq2_c = solve_eq_2dof_py(wedge, p2_c, 0.9, -0.08)
    t_eq2 = [
        {"in": [[j_tri(tr) for tr in barge], j_pose(p2_a), 1.0, 0.0], "out": j_eq_res(eq2_a)},
        {"in": [[j_tri(tr) for tr in barge], j_pose(p2_b), 1.4, 0.12], "out": j_eq_res(eq2_b)},
        {"in": [[j_tri(tr) for tr in wedge], j_pose(p2_c), 0.9, -0.08], "out": j_eq_res(eq2_c)},
    ]

    # 5. hydro_mesh_gz_curve
    heels_gz = [0.0, 0.1, 0.2, 0.35, 0.6, 1.0]
    wedge_base = ((1.70, 0.0, 0.0), (1.70, 0.0, -0.10), (1.0, 0.0, 0.0, 0.0))
    gz_pts_wedge, _ = solve_gz_curve_py(wedge, wedge_base, heels_gz, 0.9)
    t_gz = [
        {
            "in": [[j_tri(tr) for tr in barge], j_pose(barge_base), heels_gz, 1.0],
            "out": [j_gz_pt(p) for p in gz_pts_barge],
        },
        {
            "in": [[j_tri(tr) for tr in wedge], j_pose(wedge_base), heels_gz, 0.9],
            "out": [j_gz_pt(p) for p in gz_pts_wedge],
        },
    ]

    # 6. hydro_mesh_stability
    heels_stab = [math.radians(float(d)) for d in range(0, 181, 10)]
    stab_barge = solve_stability_py(barge, barge_base, heels_stab, 1.0)
    stab_wedge = solve_stability_py(wedge, wedge_base, heels_stab, 0.9)
    t_stab = [
        {
            "in": [[j_tri(tr) for tr in barge], j_pose(barge_base), heels_stab, 1.0],
            "out": j_stab(stab_barge),
        },
        {
            "in": [[j_tri(tr) for tr in wedge], j_pose(wedge_base), heels_stab, 0.9],
            "out": j_stab(stab_wedge),
        },
    ]

    doc = [
            {
                "id": "hydro_mesh_widen_f32",
                "title": "GPU MeshTri F32 -> F64 Widening Adapter",
                "description": "Widens outward-oriented MeshTri[F32] triangles (from lam_cad / hull_cad) to MeshTri[F64] zero-copy on GPU.",
                "entry": "hydro_mesh_widen_f32",
                "tests": t_widen,
                "tol": 1e-6,
                "max_dispatches": 1,
                "max_w_dyn": 1.0,
            },
            {
                "id": "hydro_mesh_eval",
                "title": "Exact SE(3) Watertight Mesh Hydrostatics & Waterplane Stability (@grad)",
                "description": "Closed-form 3D divergence-theorem volume/CB/S_wet and 2D Green's-theorem waterplane A_wp/CF/BM_T/BM_L on arbitrary closed outward meshes.",
                "entry": "hydro_mesh_eval",
                "tests": t_eval,
                "tol": 1e-9,
                "max_dispatches": 4,
                "max_w_dyn": 2000.0,
            },
            {
                "id": "hydro_mesh_eq_1dof",
                "title": "SE(3) 1-DOF Heave Equilibrium (@grad IFT)",
                "description": "Solves vertical heave cg.z for target displacement at fixed SE(3) orientation via Solver.converge with exact IFT reverse-mode AD.",
                "entry": "hydro_mesh_eq_1dof",
                "tests": t_eq1,
                "tol": 1e-9,
                "max_dispatches": 7,
                "max_w_dyn": 4000.0,
            },
            {
                "id": "hydro_mesh_eq_2dof",
                "title": "SE(3) Coupled 2-DOF Heave-Pitch Equilibrium (@grad IFT)",
                "description": "Solves coupled heave cg.z and world-+y pitch for target displacement and external pitching moment with exact analytical waterplane Newton Jacobian.",
                "entry": "hydro_mesh_eq_2dof",
                "tests": t_eq2,
                "tol": 1e-9,
                "max_dispatches": 16,
                "max_w_dyn": 8500.0,
            },
            {
                "id": "hydro_mesh_gz_curve",
                "title": "Batched SE(3) Free-Trim GZ Stability Curve",
                "description": "Solves coupled 2-DOF free-trim equilibrium across arbitrary runtime [H] heel angles and [NT] triangles via tiled reduce2d inside Solver.converge.",
                "entry": "hydro_mesh_gz_curve",
                "tests": t_gz,
                "tol": 1e-8,
                "max_dispatches": 36,
                "max_w_dyn": 198000.0,
            },
            {
                "id": "hydro_mesh_stability",
                "title": "Free-Trim Intact Stability Summary (GM_T, Max GZ, AVS, Dynamic Area)",
                "description": "Computes regulatory intact-stability metrics from a batched SE(3) free-trim GZ sweep over an arbitrary closed triangle mesh.",
                "entry": "hydro_mesh_stability",
                "tests": t_stab,
                "tol": 1e-8,
                "max_dispatches": 40,
                "max_w_dyn": 198000.0,
            },
    ]

    out_path = os.path.join(ROOT, "lam_hydro", "problems.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print(f"Wrote {out_path} ({len(doc)} kernels, {sum(len(p['tests']) for p in doc)} tests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
