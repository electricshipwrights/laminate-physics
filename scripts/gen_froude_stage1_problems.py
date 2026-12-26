#!/usr/bin/env python3
"""
Generates `lam_froude/problems_stage1.json` with multi-regime fixtures whose
`Dual2` directional derivatives (`d0`, `d1`) are independently certified via
64-bit central finite differences of the 64-bit primal oracle (never
bootstrapped from `Dual2`).

Also provides the reference host-side `build_near_pairs` and
`validate_near_pairs` implementations matching the `NearPairIdx` contract in
`lam_froude/froude_stage1.lay`.
"""
from __future__ import annotations

import json
import math
import os
import random
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT, "lam_froude", "problems_stage1.json")
INV_4PI = 1.0 / (4.0 * math.pi)
INV_2PI = 1.0 / (2.0 * math.pi)
FAR_CUTOFF_SQ = 42.25  # 6.5^2


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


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


def v3_norm_sq(a):
    return v3_dot(a, a)


def smooth5(t: float) -> float:
    u = min(max(t, 0.0), 1.0)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def reflect_v3_img(v, is_y: bool, is_z: bool):
    return (v[0], -v[1] if is_y else v[1], -v[2] if is_z else v[2])


def reflect_quad_img(q, is_y: bool, is_z: bool):
    # Matches reflectQuadImg in froude_stage1.lam: reflectZ(0.0) then reflectY
    if is_z:
        p0, p1, p2, p3 = [(p[0], p[1], -p[2]) for p in q]
        q = (p0, p3, p2, p1)
    if is_y:
        p0, p1, p2, p3 = [(p[0], -p[1], p[2]) for p in q]
        q = (p0, p3, p2, p1)
    return q


def diff_img_f64(pt, cent, two_surf_z: float, is_y: bool, is_z: bool):
    dx = pt[0] - cent[0]
    dy = (pt[1] + cent[1]) if is_y else (pt[1] - cent[1])
    cz = (two_surf_z - cent[2]) if is_z else cent[2]
    dz = pt[2] - cz
    return (dx, dy, dz)


def diff_img_f32(pt, cent, two_surf_z: float, is_y: bool, is_z: bool):
    dx, dy, dz = diff_img_f64(pt, cent, two_surf_z, is_y, is_z)
    return (f32(dx), f32(dy), f32(dz))


# =============================================================================
# Reference Host Near-Pair Builder & Invariant Validator
# =============================================================================

def enabled_images(flags: dict) -> list[int]:
    imgs = [0]
    if flags["ySym"]:
        imgs.append(1)
    if flags["hasZ"]:
        imgs.append(2)
        if flags["ySym"]:
            imgs.append(3)
    return imgs


def is_near_gpu_f32(row: dict, pan: dict, two_surf_z: float, img: int) -> bool:
    """Exact bit-matched GPU F32 cutoff predicate used by `*Far4Img` and `*NearPairs`."""
    is_y = img in (1, 3)
    is_z = img in (2, 3)
    is_self = (img == 0) and (row["selfId"] == pan["panelId"])
    if is_self:
        return True
    d = diff_img_f32(row["pt"], pan["cent"], two_surf_z, is_y, is_z)
    diag = max(f32(pan["diag"]), f32(1e-12))
    cut2 = f32(f32(FAR_CUTOFF_SQ) * f32(diag * diag))
    r2 = f32(f32(d[0] * d[0]) + f32(d[1] * d[1]) + f32(d[2] * d[2]))
    return r2 < cut2


def build_near_pairs(
    rows: list[dict],
    panels: list[dict],
    flags: dict,
    outer_cutoff_sq: float = FAR_CUTOFF_SQ,
) -> list[tuple[int, int, int]]:
    """
    Reference host-side `NearPairIdx(row, col, img)` builder.

    Pass `outer_cutoff_sq == 42.25` for the exact GPU F32 near set, or a
    slightly larger value (e.g. `42.5`) for a conservative superset that avoids
    F64/F32 boundary drops (GPU `*NearPairs` zeroes any extra far pairs).
    """
    if outer_cutoff_sq < FAR_CUTOFF_SQ:
        raise ValueError(f"outer_cutoff_sq={outer_cutoff_sq} < {FAR_CUTOFF_SQ} would drop near pairs")
    imgs = enabled_images(flags)
    two_surf_z = flags["twoSurfZ"]
    pairs: list[tuple[int, int, int]] = []
    for r_idx, row in enumerate(rows):
        for c_idx, pan in enumerate(panels):
            for img in imgs:
                if is_near_gpu_f32(row, pan, two_surf_z, img):
                    pairs.append((r_idx, c_idx, img))
                elif outer_cutoff_sq > FAR_CUTOFF_SQ:
                    is_y = img in (1, 3)
                    is_z = img in (2, 3)
                    d = diff_img_f64(row["pt"], pan["cent"], two_surf_z, is_y, is_z)
                    diag = max(pan["diag"], 1e-12)
                    if v3_norm_sq(d) < outer_cutoff_sq * diag * diag:
                        pairs.append((r_idx, c_idx, img))
    return pairs


def validate_near_pairs(
    pairs: list[tuple[int, int, int]],
    rows: list[dict],
    panels: list[dict],
    flags: dict,
) -> None:
    """Enforces all four mandatory `NearPairIdx` host invariants."""
    m = len(rows)
    n = len(panels)
    allowed = set(enabled_images(flags))
    seen: set[tuple[int, int, int]] = set()
    for r_idx, c_idx, img in pairs:
        if not (0 <= r_idx < m):
            raise ValueError(f"NearPairIdx row {r_idx} out of range [0, {m})")
        if not (0 <= c_idx < n):
            raise ValueError(f"NearPairIdx col {c_idx} out of range [0, {n})")
        if img not in allowed:
            raise ValueError(f"NearPairIdx img={img} not enabled for flags={flags}")
        key = (r_idx, c_idx, img)
        if key in seen:
            raise ValueError(f"Duplicate NearPairIdx {key}")
        seen.add(key)

    required = set(build_near_pairs(rows, panels, flags, outer_cutoff_sq=FAR_CUTOFF_SQ))
    missing = required - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} required near pair(s), e.g. {next(iter(missing))}")


# =============================================================================
# Independent 64-Bit Primal Oracle
# =============================================================================

def farfield_1img(d, norm, area: float) -> tuple[float, float]:
    r2 = v3_norm_sq(d)
    r_safe = math.sqrt(r2 + 1e-24)
    a4pi = INV_4PI * area
    b = -a4pi / r_safe
    r3_safe = max(r_safe * r2, 1e-12)
    c = a4pi * v3_dot(d, norm) / r3_safe
    return (b, c)


def tri_edge_contrib(pt, p_m, p_p, r_m: float, r_p: float, n_tri) -> float:
    edge = v3_sub(p_p, p_m)
    l_sq = v3_norm_sq(edge)
    if l_sq <= 1e-24:
        return 0.0
    l_e = math.sqrt(l_sq)
    l_hat = v3_scale(edge, 1.0 / l_e)
    m_e = v3_cross(l_hat, n_tri)
    d_e = v3_dot(v3_sub(p_m, pt), m_e)
    sum_r = r_p + r_m
    u1 = v3_sub(pt, p_m)
    u2 = v3_sub(pt, p_p)
    cross_norm = v3_norm_sq(v3_cross(u1, u2))
    dot_u = v3_dot(u1, u2)
    prod_r = r_p * r_m
    if dot_u < 0.0:
        edge_rp = cross_norm / max(prod_r - dot_u, 1e-14)
    else:
        edge_rp = prod_r + dot_u
    log_num = max(sum_r + l_e, 1e-14)
    log_den = max((2.0 * edge_rp) / log_num, 1e-14)
    return d_e * math.log(max(log_num / log_den, 1e-20))


def tri_solid_angle(ua, ub, uc, ra: float, rb: float, rc: float, active: bool) -> float:
    if not active:
        return 0.0
    ha = v3_scale(ua, 1.0 / ra)
    hb = v3_scale(ub, 1.0 / rb)
    hc = v3_scale(uc, 1.0 / rc)
    det = v3_dot(ha, v3_cross(hb, hc))
    d_ab = v3_dot(ha, hb)
    d_bc = v3_dot(hb, hc)
    d_ca = v3_dot(hc, ha)
    if d_ab < d_bc:
        p1, q1, r1, min1 = ha, hb, hc, d_ab
    else:
        p1, q1, r1, min1 = hb, hc, ha, d_bc
    if min1 < d_ca:
        p, q, r = p1, q1, r1
    else:
        p, q, r = hc, ha, hb
    s = v3_add(p, q)
    den = v3_dot(s, v3_add(v3_scale(s, 0.5), r))
    if det * det + den * den <= 1e-26:
        return 0.0
    return 2.0 * math.atan2(det, den)


def tri_sd(pt, a, b, c, active: bool) -> tuple[float, float]:
    n_raw = v3_cross(v3_sub(b, a), v3_sub(c, a))
    area2_sq = v3_norm_sq(n_raw)
    if area2_sq <= 1e-26:
        return (0.0, 0.0)
    n_tri = v3_scale(n_raw, 1.0 / math.sqrt(area2_sq))
    ua = v3_sub(pt, a)
    ub = v3_sub(pt, b)
    uc = v3_sub(pt, c)
    ra = math.sqrt(v3_norm_sq(ua) + 1e-24)
    rb = math.sqrt(v3_norm_sq(ub) + 1e-24)
    rc = math.sqrt(v3_norm_sq(uc) + 1e-24)
    omega = tri_solid_angle(ua, ub, uc, ra, rb, rc, active)
    z = v3_dot(ua, n_tri) if active else 0.0
    edge_sum = (
        tri_edge_contrib(pt, a, b, ra, rb, n_tri)
        + tri_edge_contrib(pt, b, c, rb, rc, n_tri)
        + tri_edge_contrib(pt, c, a, rc, ra, n_tri)
    )
    i_src = edge_sum - z * omega
    return (-INV_4PI * i_src, (INV_4PI * omega) if active else 0.0)


def tri_c(pt, a, b, c) -> float:
    n_raw = v3_cross(v3_sub(b, a), v3_sub(c, a))
    if v3_norm_sq(n_raw) <= 1e-26:
        return 0.0
    ua = v3_sub(pt, a)
    ub = v3_sub(pt, b)
    uc = v3_sub(pt, c)
    ra = math.sqrt(v3_norm_sq(ua) + 1e-24)
    rb = math.sqrt(v3_norm_sq(ub) + 1e-24)
    rc = math.sqrt(v3_norm_sq(uc) + 1e-24)
    return INV_4PI * tri_solid_angle(ua, ub, uc, ra, rb, rc, True)


def quad_sd(pt, q_rel, norm, area: float, diag: float, active: bool) -> tuple[float, float]:
    r_sq = v3_norm_sq(pt)
    r_safe = math.sqrt(r_sq + 1e-24)
    diag_safe = max(diag, 1e-12)
    rho = r_safe / diag_safe
    b_far, c_far = farfield_1img(pt, norm, area)
    b1, c1 = tri_sd(pt, q_rel[0], q_rel[1], q_rel[2], active)
    b2, c2 = tri_sd(pt, q_rel[0], q_rel[2], q_rel[3], active)
    b_near = b1 + b2
    c_near = (c1 + c2) if active else -0.5
    w_far = smooth5((rho - 4.5) * 0.5) if active else 0.0
    return (b_near + (b_far - b_near) * w_far, c_near + (c_far - c_near) * w_far)


def body_one_img_far(row: dict, pan: dict, two_surf_z: float, is_self: bool, is_y: bool, is_z: bool, force_far: bool | None = None):
    d = diff_img_f64(row["pt"], pan["cent"], two_surf_z, is_y, is_z)
    diag = max(pan["diag"], 1e-12)
    cut2 = FAR_CUTOFF_SQ * diag * diag
    r2 = v3_norm_sq(d)
    take_far = ((not is_self) and r2 >= cut2) if force_far is None else force_far
    if take_far:
        norm_img = reflect_v3_img(pan["norm"], is_y, is_z)
        return farfield_1img(d, norm_img, pan["area"])
    return (0.0, 0.0)


def body_one_img_near(row: dict, pan: dict, two_surf_z: float, img: int, force_near: bool | None = None):
    is_y = img in (1, 3)
    is_z = img in (2, 3)
    is_self = (img == 0) and (row["selfId"] == pan["panelId"])
    d = diff_img_f64(row["pt"], pan["cent"], two_surf_z, is_y, is_z)
    diag = max(pan["diag"], 1e-12)
    cut2 = FAR_CUTOFF_SQ * diag * diag
    r2 = v3_norm_sq(d)
    take_near = (is_self or r2 < cut2) if force_near is None else force_near
    if take_near:
        norm_img = reflect_v3_img(pan["norm"], is_y, is_z)
        q_img = reflect_quad_img(pan["qRel"], is_y, is_z)
        b, c = quad_sd(d, q_img, norm_img, pan["area"], pan["diag"], not is_self)
        w = pan["imgW"] if is_z else 1.0
        return (b * w, c * w)
    return (0.0, 0.0)


def body_4img_far(row: dict, pan: dict, flags: dict, branch_mask: dict | None = None):
    two_surf_z = flags["twoSurfZ"]
    is_self = row["selfId"] == pan["panelId"]
    b0, c0 = body_one_img_far(row, pan, two_surf_z, is_self, False, False, None if branch_mask is None else branch_mask[0])
    b1, c1 = (0.0, 0.0)
    if flags["ySym"]:
        b1, c1 = body_one_img_far(row, pan, two_surf_z, False, True, False, None if branch_mask is None else branch_mask[1])
    bz, cz = (0.0, 0.0)
    if flags["hasZ"]:
        b2, c2 = body_one_img_far(row, pan, two_surf_z, False, False, True, None if branch_mask is None else branch_mask[2])
        b3, c3 = (0.0, 0.0)
        if flags["ySym"]:
            b3, c3 = body_one_img_far(row, pan, two_surf_z, False, True, True, None if branch_mask is None else branch_mask[3])
        bz = (b2 + b3) * pan["imgW"]
        cz = (c2 + c3) * pan["imgW"]
    return (b0 + b1 + bz, c0 + c1 + cz)


def body_4img_monolithic(row: dict, pan: dict, flags: dict):
    """Exact monolithic 4-image reference (used to assert Far + Near == Monolithic)."""
    two_surf_z = flags["twoSurfZ"]
    bt, ct = 0.0, 0.0
    for img in enabled_images(flags):
        is_y = img in (1, 3)
        is_z = img in (2, 3)
        is_self = (img == 0) and (row["selfId"] == pan["panelId"])
        d = diff_img_f64(row["pt"], pan["cent"], two_surf_z, is_y, is_z)
        diag = max(pan["diag"], 1e-12)
        if (not is_self) and v3_norm_sq(d) >= FAR_CUTOFF_SQ * diag * diag:
            b, c = farfield_1img(d, reflect_v3_img(pan["norm"], is_y, is_z), pan["area"])
            w = pan["imgW"] if is_z else 1.0
            bt += b * w
            ct += c * w
        else:
            b, c = body_one_img_near(row, pan, two_surf_z, img, force_near=True)
            bt += b
            ct += c
    return (bt, ct)


def wake_one_img(pt, wk: dict, two_surf_z: float, is_y: bool, is_z: bool) -> float:
    d = diff_img_f64(pt, wk["wMid"], two_surf_z, is_y, is_z)
    q = reflect_quad_img(wk["qRel"], is_y, is_z)
    c_exact = tri_c(d, q[0], q[1], q[2]) + tri_c(d, q[0], q[2], q[3])
    is_ref = abs(q[1][0] - q[0][0]) < abs(q[3][0] - q[0][0])
    te_a = q[0]
    te_b = q[1] if is_ref else q[3]
    sgn = -1.0 if is_ref else 1.0

    te_mid = v3_scale(v3_add(te_a, te_b), 0.5)
    d_mid = v3_sub(d, te_mid)
    dist = math.sqrt(v3_norm_sq(d_mid) + 1e-24)
    dx = d_mid[0]
    ax_factor = (dx / dist + 1.0) * 0.5

    te_dy = te_b[1] - te_a[1]
    te_dz = te_b[2] - te_a[2]
    strip_ds = math.sqrt(te_dy * te_dy + te_dz * te_dz + 1e-24)
    c_ref = max(wk["chord"] if wk["chord"] > 0.0 else strip_ds, 0.01)

    r1y, r1z = d[1] - te_a[1], d[2] - te_a[2]
    r2y, r2z = d[1] - te_b[1], d[2] - te_b[2]
    cross_x = r1y * r2z - r1z * r2y
    r_core = c_ref * 0.10
    dot_yz = r1y * r2y + r1z * r2z + r_core * r_core
    nz = (cross_x * cross_x + dot_yz * dot_yz) > 1e-26
    ang = math.atan2(cross_x, dot_yz) if nz else 0.0
    c_reg = sgn * INV_2PI * ang * ax_factor
    w_dn = smooth5((dx / c_ref - 0.8) / 1.8)
    return c_exact + (c_reg - c_exact) * w_dn


def wake_4img(pt, wk: dict, flags: dict) -> float:
    two_surf_z = flags["twoSurfZ"]
    p0 = wake_one_img(pt, wk, two_surf_z, False, False)
    p1 = wake_one_img(pt, wk, two_surf_z, True, False) if flags["ySym"] else 0.0
    if flags["hasZ"]:
        p2 = wake_one_img(pt, wk, two_surf_z, False, True)
        p3 = wake_one_img(pt, wk, two_surf_z, True, True) if flags["ySym"] else 0.0
        z_half = (p2 + p3) * wk["imgW"]
    else:
        z_half = 0.0
    return p0 + p1 + z_half


# =============================================================================
# Independent 64-Bit Central Finite-Difference Derivative Oracle
# =============================================================================

def perturb_body_row(row: dict, eps: float, which: int) -> dict:
    dk = "d0" if which == 0 else "d1"
    return {
        "pt": v3_add(row["pt"], v3_scale(row[dk], eps)),
        "selfId": row["selfId"],
    }


def perturb_body_panel(pan: dict, eps: float, which: int) -> dict:
    i = which
    return {
        "panelId": pan["panelId"],
        "cent": v3_add(pan["cent"], v3_scale(pan[f"centD{i}"], eps)),
        "qRel": tuple(v3_add(v, v3_scale(dv, eps)) for v, dv in zip(pan["qRel"], pan[f"qRelD{i}"])),
        "norm": v3_add(pan["norm"], v3_scale(pan[f"normD{i}"], eps)),
        "area": pan["area"] + eps * pan[f"areaD{i}"],
        "diag": pan["diag"] + eps * pan[f"diagD{i}"],
        "imgW": pan["imgW"] + eps * pan[f"imgWD{i}"],
    }


def perturb_wake_row(row: dict, eps: float, which: int):
    dk = "d0" if which == 0 else "d1"
    return v3_add(row["pt"], v3_scale(row[dk], eps))


def perturb_wake_col(wk: dict, eps: float, which: int) -> dict:
    i = which
    return {
        "wMid": v3_add(wk["wMid"], v3_scale(wk[f"wMidD{i}"], eps)),
        "qRel": tuple(v3_add(v, v3_scale(dv, eps)) for v, dv in zip(wk["qRel"], wk[f"qRelD{i}"])),
        "chord": wk["chord"] + eps * wk[f"chordD{i}"],
        "imgW": wk["imgW"] + eps * wk[f"imgWD{i}"],
    }


def central_fd_dual2_pair(fn, h: float = 1e-6):
    b0, c0 = fn(0.0, 0)
    bp0, cp0 = fn(h, 0)
    bm0, cm0 = fn(-h, 0)
    bp1, cp1 = fn(h, 1)
    bm1, cm1 = fn(-h, 1)
    db0 = (bp0 - bm0) / (2.0 * h)
    dc0 = (cp0 - cm0) / (2.0 * h)
    db1 = (bp1 - bm1) / (2.0 * h)
    dc1 = (cp1 - cm1) / (2.0 * h)

    # Secondary step check to certify FD truncation/rounding convergence
    h2 = 2.0 * h
    bp0_2, cp0_2 = fn(h2, 0)
    bm0_2, cm0_2 = fn(-h2, 0)
    bp1_2, cp1_2 = fn(h2, 1)
    bm1_2, cm1_2 = fn(-h2, 1)
    for d1, d2 in (
        (db0, (bp0_2 - bm0_2) / (2.0 * h2)),
        (dc0, (cp0_2 - cm0_2) / (2.0 * h2)),
        (db1, (bp1_2 - bm1_2) / (2.0 * h2)),
        (dc1, (cp1_2 - cm1_2) / (2.0 * h2)),
    ):
        err = abs(d1 - d2) / max(1.0, abs(d1))
        assert err < 1e-7, f"Central FD step check failed: {d1} vs {d2} (rel={err:.2e})"
    return ((b0, db0, db1), (c0, dc0, dc1))


def central_fd_dual2_scalar(fn, h: float = 1e-6):
    v0 = fn(0.0, 0)
    vp0, vm0 = fn(h, 0), fn(-h, 0)
    vp1, vm1 = fn(h, 1), fn(-h, 1)
    d0 = (vp0 - vm0) / (2.0 * h)
    d1 = (vp1 - vm1) / (2.0 * h)
    h2 = 2.0 * h
    for da, db in (
        (d0, (fn(h2, 0) - fn(-h2, 0)) / (2.0 * h2)),
        (d1, (fn(h2, 1) - fn(-h2, 1)) / (2.0 * h2)),
    ):
        err = abs(da - db) / max(1.0, abs(da))
        assert err < 1e-7, f"Wake central FD step check failed: {da} vs {db} (rel={err:.2e})"
    return (v0, d0, d1)


def body_far_dual2_fd(row: dict, pan: dict, flags: dict):
    two_surf_z = flags["twoSurfZ"]
    is_self = row["selfId"] == pan["panelId"]
    # Lock the discrete cutoff branch at eps=0 (piecewise smooth away from cutoff)
    bmask = {}
    for img in range(4):
        is_y = img in (1, 3)
        is_z = img in (2, 3)
        d = diff_img_f64(row["pt"], pan["cent"], two_surf_z, is_y, is_z)
        diag = max(pan["diag"], 1e-12)
        bmask[img] = (not (img == 0 and is_self)) and (v3_norm_sq(d) >= FAR_CUTOFF_SQ * diag * diag)

    def eval_eps(eps: float, which: int):
        r = perturb_body_row(row, eps, which) if eps != 0.0 else row
        p = perturb_body_panel(pan, eps, which) if eps != 0.0 else pan
        return body_4img_far(r, p, flags, branch_mask=bmask)

    return central_fd_dual2_pair(eval_eps)


def body_near_dual2_fd(row: dict, pan: dict, two_surf_z: float, img: int):
    is_y = img in (1, 3)
    is_z = img in (2, 3)
    is_self = (img == 0) and (row["selfId"] == pan["panelId"])
    d = diff_img_f64(row["pt"], pan["cent"], two_surf_z, is_y, is_z)
    diag = max(pan["diag"], 1e-12)
    take_near = is_self or (v3_norm_sq(d) < FAR_CUTOFF_SQ * diag * diag)

    def eval_eps(eps: float, which: int):
        r = perturb_body_row(row, eps, which) if eps != 0.0 else row
        p = perturb_body_panel(pan, eps, which) if eps != 0.0 else pan
        return body_one_img_near(r, p, two_surf_z, img, force_near=take_near)

    return central_fd_dual2_pair(eval_eps)


def wake_4img_dual2_fd(row: dict, wk: dict, flags: dict):
    def eval_eps(eps: float, which: int):
        pt = perturb_wake_row(row, eps, which) if eps != 0.0 else row["pt"]
        w = perturb_wake_col(wk, eps, which) if eps != 0.0 else wk
        return wake_4img(pt, w, flags)

    return central_fd_dual2_scalar(eval_eps)


# =============================================================================
# JSON Encoders matching Laminate v2 `.lay` ABI
# =============================================================================

def jpair(a, b):
    return {"pair": [a, b]}


def jtuple(xs):
    return {"tuple": list(xs)}


def jquad(q):
    return jtuple([jtuple(p) for p in q])


def j_flags(flags: dict):
    return jtuple([flags["ySym"], flags["hasZ"], flags["twoSurfZ"]])


def j_body_row(row: dict):
    return jpair(jtuple(row["pt"]), row["selfId"])


def j_body_row_d2(row: dict):
    return jtuple([jtuple(row["pt"]), jtuple(row["d0"]), jtuple(row["d1"]), row["selfId"]])


def j_body_pan(pan: dict):
    return jtuple([
        pan["panelId"],
        jtuple(pan["cent"]),
        jquad(pan["qRel"]),
        jtuple(pan["norm"]),
        jpair(pan["area"], pan["diag"]),
        pan["imgW"],
    ])


def j_body_pan_d2(pan: dict):
    return jtuple([
        pan["panelId"],
        jtuple(pan["cent"]),
        jtuple(pan["centD0"]),
        jtuple(pan["centD1"]),
        jquad(pan["qRel"]),
        jquad(pan["qRelD0"]),
        jquad(pan["qRelD1"]),
        jtuple(pan["norm"]),
        jtuple(pan["normD0"]),
        jtuple(pan["normD1"]),
        jpair(pan["area"], pan["diag"]),
        jpair(pan["areaD0"], pan["diagD0"]),
        jpair(pan["areaD1"], pan["diagD1"]),
        jtuple([pan["imgW"], pan["imgWD0"], pan["imgWD1"]]),
    ])


def j_pair_idx(p: tuple[int, int, int]):
    return jtuple([p[0], p[1], p[2]])


def j_d2_pair(dp):
    return jpair(jtuple(dp[0]), jtuple(dp[1]))


def j_wake_row_d2(row: dict):
    return jtuple([jtuple(row["pt"]), jtuple(row["d0"]), jtuple(row["d1"])])


def j_wake_col(wk: dict):
    return jtuple([jtuple(wk["wMid"]), jquad(wk["qRel"]), wk["chord"], wk["imgW"]])


def j_wake_col_d2(wk: dict):
    return jtuple([
        jtuple(wk["wMid"]),
        jtuple(wk["wMidD0"]),
        jtuple(wk["wMidD1"]),
        jquad(wk["qRel"]),
        jquad(wk["qRelD0"]),
        jquad(wk["qRelD1"]),
        jtuple([wk["chord"], wk["chordD0"], wk["chordD1"]]),
        jtuple([wk["imgW"], wk["imgWD0"], wk["imgWD1"]]),
    ])


# =============================================================================
# Multi-Regime Geometry Builders (Body & Wake)
# =============================================================================

def make_panel_from_quad(panel_id: int, q_world, img_w: float, rng: random.Random) -> dict:
    cent = tuple(sum(p[a] for p in q_world) * 0.25 for a in range(3))
    q_rel = tuple(v3_sub(p, cent) for p in q_world)
    cr = v3_cross(v3_sub(q_world[2], q_world[0]), v3_sub(q_world[3], q_world[1]))
    cr_len = math.sqrt(v3_norm_sq(cr))
    area = 0.5 * cr_len
    norm = v3_scale(cr, 1.0 / cr_len)
    d02 = math.sqrt(v3_norm_sq(v3_sub(q_world[2], q_world[0])))
    d13 = math.sqrt(v3_norm_sq(v3_sub(q_world[3], q_world[1])))
    diag = max(d02, d13)

    def rvec(scale):
        return tuple(rng.uniform(-scale, scale) for _ in range(3))

    # Realistic non-zero tangents on ALL fields (including vertex, normal, area, diag, imgW)
    return {
        "panelId": panel_id,
        "cent": cent,
        "centD0": rvec(0.4),
        "centD1": rvec(0.4),
        "qRel": q_rel,
        "qRelD0": tuple(rvec(0.08) for _ in range(4)),
        "qRelD1": tuple(rvec(0.08) for _ in range(4)),
        "norm": norm,
        "normD0": rvec(0.15),
        "normD1": rvec(0.15),
        "area": area,
        "areaD0": rng.uniform(-0.04, 0.04),
        "areaD1": rng.uniform(-0.04, 0.04),
        "diag": diag,
        "diagD0": rng.uniform(-0.03, 0.03),
        "diagD1": rng.uniform(-0.03, 0.03),
        "imgW": img_w,
        "imgWD0": rng.uniform(-0.06, 0.06),
        "imgWD1": rng.uniform(-0.06, 0.06),
    }


def make_body_case(flags: dict, seed: int, extra_far_margin: float = FAR_CUTOFF_SQ):
    rng = random.Random(seed)
    panels = [
        # Panel 0: hull panel moderately close to y=0 and z=surfZ (diag ~ 0.51)
        make_panel_from_quad(
            0,
            [(1.0, 0.20, -0.35), (1.4, 0.20, -0.35), (1.4, 0.45, -0.15), (1.0, 0.45, -0.15)],
            -0.68,
            rng,
        ),
        # Panel 1: small thin-foil panel far downstream (diag ~ 0.26)
        make_panel_from_quad(
            1,
            [(5.20, 0.30, -0.50), (5.26, 0.30, -0.50), (5.26, 0.55, -0.495), (5.20, 0.55, -0.495)],
            -0.82,
            rng,
        ),
        # Panel 2: shallow panel right below free surface and near centerline (diag ~ 0.34)
        make_panel_from_quad(
            2,
            [(2.40, 0.06, -0.14), (2.68, 0.08, -0.16), (2.66, 0.22, -0.04), (2.38, 0.20, -0.02)],
            0.44,
            rng,
        ),
    ]

    p0 = panels[0]
    p1 = panels[1]
    p2 = panels[2]

    def mk_row(pt, self_id: int):
        return {
            "pt": pt,
            "d0": tuple(rng.uniform(-0.5, 0.5) for _ in range(3)),
            "d1": tuple(rng.uniform(-0.5, 0.5) for _ in range(3)),
            "selfId": self_id,
        }

    # Stratified rows hitting EVERY geometric regime:
    rows = [
        # 0: Self-panel on Panel 0 (c = -0.5, near-field primary, near y/z images)
        mk_row(p0["cent"], 0),
        # 1: Thin-foil ultra-near opposite surface on Panel 1 (sub-mm offset along normal)
        mk_row(v3_add(p1["cent"], v3_scale(p1["norm"], 0.002)), -1),
        # 2: Smooth-blend regime on Panel 0 (rho ~ 5.4, where smooth5 has active derivative!)
        mk_row(v3_add(p0["cent"], (5.4 * p0["diag"], 0.12, -0.08)), -1),
        # 3: Just inside cutoff on Panel 1 (rho ~ 6.1, near-field)
        mk_row(v3_add(p1["cent"], (-6.1 * p1["diag"], 0.05, 0.04)), -1),
        # 4: Just outside cutoff on Panel 1 (rho ~ 6.8, far-field)
        mk_row(v3_add(p1["cent"], (6.8 * p1["diag"], -0.08, 0.03)), -1),
        # 5: Close to y=0 & free surface (Panel 2 y-image & z-image both near-field!)
        mk_row((2.52, 0.04, -0.05), 2),
        # 6: Far-field from all 3 panels across all 4 images
        mk_row((11.5, 4.2, -3.1), -1),
    ]

    pairs = build_near_pairs(rows, panels, flags, outer_cutoff_sq=extra_far_margin)
    validate_near_pairs(pairs, rows, panels, flags)

    # Compute Far & Near outputs (primal + FD-certified Dual2) and verify Far + Near == Monolithic
    far_primal = []
    far_d2 = []
    for row in rows:
        for pan in panels:
            far_primal.append(body_4img_far(row, pan, flags))
            far_d2.append(body_far_dual2_fd(row, pan, flags))

    near_primal = []
    near_d2 = []
    for r_idx, c_idx, img in pairs:
        near_primal.append(body_one_img_near(rows[r_idx], panels[c_idx], flags["twoSurfZ"], img))
        near_d2.append(body_near_dual2_fd(rows[r_idx], panels[c_idx], flags["twoSurfZ"], img))

    # Cross-check Far + scatter_add(Near) == monolithic 4-image oracle (primal)
    m, n = len(rows), len(panels)
    acc = [list(bc) for bc in far_primal]
    for (r_idx, c_idx, _), (nb, nc) in zip(pairs, near_primal):
        acc[r_idx * n + c_idx][0] += nb
        acc[r_idx * n + c_idx][1] += nc
    for r_idx, row in enumerate(rows):
        for c_idx, pan in enumerate(panels):
            mb, mc = body_4img_monolithic(row, pan, flags)
            ab, ac = acc[r_idx * n + c_idx]
            assert abs(ab - mb) < 1e-13 and abs(ac - mc) < 1e-13, (
                f"Far+Near != Monolithic at ({r_idx},{c_idx}): ({ab},{ac}) vs ({mb},{mc})"
            )

    return {
        "rows": rows,
        "panels": panels,
        "flags": flags,
        "pairs": pairs,
        "far_primal": far_primal,
        "near_primal": near_primal,
        "far_d2": far_d2,
        "near_d2": near_d2,
    }


def make_wake_strip(w_mid, dy_half: float, dz_half: float, length: float, chord: float, img_w: float, is_ref: bool, rng: random.Random) -> dict:
    if is_ref:
        # |p1.x - p0.x| < |p3.x - p0.x| -> TE is (p0, p1), wake extends along p3/p2
        q_rel = (
            (0.0, -dy_half, -dz_half),
            (0.0, dy_half, dz_half),
            (length, dy_half, dz_half),
            (length, -dy_half, -dz_half),
        )
    else:
        # |p3.x - p0.x| < |p1.x - p0.x| -> TE is (p0, p3), wake extends along p1/p2
        q_rel = (
            (0.0, -dy_half, -dz_half),
            (length, -dy_half, -dz_half),
            (length, dy_half, dz_half),
            (0.0, dy_half, dz_half),
        )

    def rvec(scale):
        return tuple(rng.uniform(-scale, scale) for _ in range(3))

    return {
        "wMid": w_mid,
        "wMidD0": rvec(0.35),
        "wMidD1": rvec(0.35),
        "qRel": q_rel,
        "qRelD0": tuple(rvec(0.05) for _ in range(4)),
        "qRelD1": tuple(rvec(0.05) for _ in range(4)),
        "chord": chord,
        "chordD0": rng.uniform(-0.04, 0.04) if chord > 0.0 else 0.0,
        "chordD1": rng.uniform(-0.04, 0.04) if chord > 0.0 else 0.0,
        "imgW": img_w,
        "imgWD0": rng.uniform(-0.06, 0.06),
        "imgWD1": rng.uniform(-0.06, 0.06),
    }


def make_wake_case(flags: dict, seed: int):
    rng = random.Random(seed)
    wakes = [
        # Wake 0: standard orientation (is_ref=False), explicit chord > 0
        make_wake_strip((2.20, 0.40, -0.35), 0.12, 0.015, 200.0, 0.28, -0.85, False, rng),
        # Wake 1: flipped orientation (is_ref=True), chord == 0.0 (exercises stripDs fallback!)
        make_wake_strip((2.50, 0.18, -0.18), 0.10, 0.025, 180.0, 0.0, 0.52, True, rng),
    ]

    def mk_row(pt):
        return {
            "pt": pt,
            "d0": tuple(rng.uniform(-0.4, 0.4) for _ in range(3)),
            "d1": tuple(rng.uniform(-0.4, 0.4) for _ in range(3)),
        }

    # Stratified rows across all 3 wake regimes:
    #   upstream (dx/cRef < 0.8), smooth-blend (0.8 < dx/cRef < 2.6), downstream (dx/cRef > 2.6)
    rows = [
        mk_row((1.65, 0.30, -0.40)),  # upstream of both wakes
        mk_row((2.65, 0.38, -0.30)),  # smooth-blend of wake 0 (dx=0.45, dx/0.28=1.61) & wake 1 (dx=0.15)
        mk_row((3.40, 0.25, -0.22)),  # downstream regularized core of both wakes
        mk_row((2.90, 0.06, -0.09)),  # near y=0 symmetry plane and near free surface
    ]

    primal = [wake_4img(row["pt"], wk, flags) for row in rows for wk in wakes]
    d2 = [wake_4img_dual2_fd(row, wk, flags) for row in rows for wk in wakes]
    return {"rows": rows, "wakes": wakes, "flags": flags, "primal": primal, "d2": d2}


def main():
    body_flag_configs = [
        ({"ySym": True, "hasZ": True, "twoSurfZ": 0.14}, 101, FAR_CUTOFF_SQ),
        # Case 2 intentionally passes a slightly conservative outer cutoff (45.0 > 42.25)
        # to verify `*NearPairs` zeroes any extra far pairs without double-counting.
        ({"ySym": True, "hasZ": False, "twoSurfZ": 0.0}, 102, 45.0),
        ({"ySym": False, "hasZ": True, "twoSurfZ": -0.30}, 103, FAR_CUTOFF_SQ),
        ({"ySym": False, "hasZ": False, "twoSurfZ": 0.0}, 104, FAR_CUTOFF_SQ),
    ]
    body_cases = [make_body_case(fl, sd, mgn) for fl, sd, mgn in body_flag_configs]

    wake_flag_configs = [
        ({"ySym": True, "hasZ": True, "twoSurfZ": 0.14}, 201),
        ({"ySym": False, "hasZ": False, "twoSurfZ": 0.0}, 202),
        ({"ySym": True, "hasZ": False, "twoSurfZ": 0.0}, 203),
        ({"ySym": False, "hasZ": True, "twoSurfZ": -0.22}, 204),
    ]
    wake_cases = [make_wake_case(fl, sd) for fl, sd in wake_flag_configs]

    problems = [
        {
            "id": "bodyPrimalFar4Img",
            "title": "Stage 1 4-Image Far-Field Monopole/Dipole Body Matrix Assembly",
            "effect": "pts panels flags -- bc_far_mat",
            "description": "4-image Froude-blended far-field body influence matrix (r^2 >= 42.25*diag^2, zero near-field divergence).",
            "tol": 2e-05,
            "g3_budget": "docs/froude_precision_budget.md",
            "max_dispatches": 2,
            "max_w_dyn": 130,
            "tests": [
                {
                    "in": [
                        [j_body_row(r) for r in c["rows"]],
                        [j_body_pan(p) for p in c["panels"]],
                        j_flags(c["flags"]),
                    ],
                    "out": [jpair(b, cc) for b, cc in c["far_primal"]],
                }
                for c in body_cases
            ],
        },
        {
            "id": "bodyPrimalNearPairs",
            "title": "Stage 1 Compact Near-Field Exact Katz-Plotkin Body Pair Assembly",
            "effect": "pts panels pairs twoSurfZ -- bc_near_vec",
            "description": "Exact Katz-Plotkin source/doublet assembly over host-provided NearPairIdx list (isSelf || r^2 < 42.25*diag^2).",
            "tol": 2e-05,
            "g3_budget": "docs/froude_precision_budget.md",
            "max_dispatches": 2,
            "max_w_dyn": 680,
            "tests": [
                {
                    "in": [
                        [j_body_row(r) for r in c["rows"]],
                        [j_body_pan(p) for p in c["panels"]],
                        [j_pair_idx(p) for p in c["pairs"]],
                        c["flags"]["twoSurfZ"],
                    ],
                    "out": [jpair(b, cc) for b, cc in c["near_primal"]],
                }
                for c in body_cases
            ],
        },
        {
            "id": "bodyDual3Far4Img",
            "title": "Stage 1 4-Image Far-Field Forward-Mode Dual2 Body Matrix Assembly",
            "effect": "pts_d2 panels_d2 flags -- bc_far_d2_mat",
            "description": "Forward-mode Dual2 far-field body matrix verified against independent 64-bit central FD.",
            "tol": 2e-05,
            "g3_budget": "docs/froude_precision_budget.md",
            "max_dispatches": 2,
            "max_w_dyn": 240,
            "tests": [
                {
                    "in": [
                        [j_body_row_d2(r) for r in c["rows"]],
                        [j_body_pan_d2(p) for p in c["panels"]],
                        j_flags(c["flags"]),
                    ],
                    "out": [j_d2_pair(dp) for dp in c["far_d2"]],
                }
                for c in body_cases
            ],
        },
        {
            "id": "bodyDual3NearPairs",
            "title": "Stage 1 Compact Near-Field Forward-Mode Dual2 Body Pair Assembly",
            "effect": "pts_d2 panels_d2 pairs twoSurfZ -- bc_near_d2_vec",
            "description": "Forward-mode Dual2 exact Katz-Plotkin near-pair assembly verified against independent 64-bit central FD.",
            "tol": 2e-05,
            "g3_budget": "docs/froude_precision_budget.md",
            "max_dispatches": 2,
            "max_w_dyn": 2315,
            "tests": [
                {
                    "in": [
                        [j_body_row_d2(r) for r in c["rows"]],
                        [j_body_pan_d2(p) for p in c["panels"]],
                        [j_pair_idx(p) for p in c["pairs"]],
                        c["flags"]["twoSurfZ"],
                    ],
                    "out": [j_d2_pair(dp) for dp in c["near_d2"]],
                }
                for c in body_cases
            ],
        },
        {
            "id": "wakePrimal4Img",
            "title": "Stage 1 4-Image Trailing-Wake Doublet Matrix Assembly",
            "effect": "pts wakes flags -- wake_mat",
            "description": "4-image regularized trailing-wake doublet influence matrix across upstream, blend, and core regimes.",
            "tol": 2e-05,
            "g3_budget": "docs/froude_precision_budget.md",
            "max_dispatches": 2,
            "max_w_dyn": 645,
            "tests": [
                {
                    "in": [
                        [jtuple(r["pt"]) for r in c["rows"]],
                        [j_wake_col(w) for w in c["wakes"]],
                        j_flags(c["flags"]),
                    ],
                    "out": c["primal"],
                }
                for c in wake_cases
            ],
        },
        {
            "id": "wakeDual3_4Img",
            "title": "Stage 1 4-Image Forward-Mode Dual2 Trailing-Wake Matrix Assembly",
            "effect": "pts_d2 wakes_d2 flags -- wake_d2_mat",
            "description": "Forward-mode Dual2 4-image wake doublet matrix verified against independent 64-bit central FD.",
            "tol": 2e-05,
            "g3_budget": "docs/froude_precision_budget.md",
            "max_dispatches": 2,
            "max_w_dyn": 1830,
            "tests": [
                {
                    "in": [
                        [j_wake_row_d2(r) for r in c["rows"]],
                        [j_wake_col_d2(w) for w in c["wakes"]],
                        j_flags(c["flags"]),
                    ],
                    "out": [jtuple(x) for x in c["d2"]],
                }
                for c in wake_cases
            ],
        },
    ]

    with open(OUT_PATH, "w") as f:
        json.dump(problems, f, indent=2)
        f.write("\n")

    print(
        f"Wrote {OUT_PATH}: {len(problems)} kernels, "
        f"{sum(len(p['tests']) for p in problems)} FD-certified multi-regime tests "
        f"(near pairs per body case: {[len(c['pairs']) for c in body_cases]})."
    )


if __name__ == "__main__":
    main()
