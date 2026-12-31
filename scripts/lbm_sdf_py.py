#!/usr/bin/env python3
"""
64-bit Reference Oracle for SDF-Brick & Bouzidi (2001) Curved-Wall D3Q19 LBM
shared by `scripts/gen_lam_les.py`, `scripts/interfoam_helpers.py`, `scripts/validate_hummingbird.py`,
and `scripts/validate_sdf_grid_convergence.py`.

Matches `stdlib/lbm.lam` and `stdlib/lbm.lay` bit-for-bit across VM, C99, and Metal.
"""
from __future__ import annotations

import math
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from sdf_brick_py import build_two_level_brick_py, sample_two_level_brick_py
from sdf_foil_py import Foil3D, eval_two_level_craft_py, lam_params

# D3Q19 9 opposite velocity pairs: (delta, getter(c19) -> [f_pos, f_neg])
D3Q19_PAIRS = [
    ((1, 0, 0), lambda c: c[1][0]),
    ((0, 1, 0), lambda c: c[1][1]),
    ((0, 0, 1), lambda c: c[1][2]),
    ((1, 1, 0), lambda c: c[2][0][0]),
    ((1, -1, 0), lambda c: c[2][0][1]),
    ((1, 0, 1), lambda c: c[2][1][0]),
    ((1, 0, -1), lambda c: c[2][1][1]),
    ((0, 1, 1), lambda c: c[2][2][0]),
    ((0, 1, -1), lambda c: c[2][2][1]),
]

D3Q19_DELTAS_18 = [
    (-1, 0, 0), (1, 0, 0),
    (0, -1, 0), (0, 1, 0),
    (0, 0, -1), (0, 0, 1),
    (-1, -1, 0), (1, 1, 0),
    (-1, 1, 0), (1, -1, 0),
    (-1, 0, -1), (1, 0, 1),
    (-1, 0, 1), (1, 0, -1),
    (0, -1, -1), (0, 1, 1),
    (0, -1, 1), (0, 1, -1),
]


def jint(n: int):
    return {"int": int(n)}


def jpair(a, b):
    return {"pair": [a, b]}


def rtuple(*xs):
    acc = xs[-1]
    for x in reversed(xs[:-1]):
        acc = jpair(x, acc)
    return acc


def jvec3(v):
    return rtuple(float(v[0]), float(v[1]), float(v[2]))


def jquat2x2(q):
    return jpair(jpair(float(q[0]), float(q[1])), jpair(float(q[2]), float(q[3])))


def pack_pose(cg, pivot, quat, demi_off):
    return rtuple(jvec3(cg), jvec3(pivot), jquat2x2(quat), float(demi_off))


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
        jvec3(bk["fine_origin"]),
        jvec3(bk["fine_spacing"]),
        jvec3(bk["coarse_origin"]),
        jvec3(bk["coarse_spacing"]),
        float(bk["sym_value"]),
    )


def pack_foil3d(f: Foil3D):
    sec = rtuple(*lam_params(f.section_kwargs))
    pf = rtuple(
        f.span_min, f.span_max, f.chord_root, f.chord_tip,
        f.sweep_tip, f.dihedral_tip, f.twist_root, f.twist_tip,
        f.d_thickness_tip, f.d_camber_tip, f.tip_radius, bool(f.cap_min),
    )
    return rtuple(
        sec, pf, jvec3(f.mount_origin), jquat2x2(f.mount_quat),
        jint(f.sym_axis), float(f.sym_value), float(f.demi_off),
        jint(f.csg_op), float(f.smooth_k), bool(f.active),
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


def wrap_idx(ix: int, iy: int, iz: int, dx: int, dy: int, dz: int, dims: tuple[int, int, int]) -> int:
    nx, ny, nz = dims
    return (((ix + dx) % nx) * ny + ((iy + dy) % ny)) * nz + ((iz + dz) % nz)


def sdf_link_q_py(phi_c: float, phi_nbr: float) -> float:
    denom = max(phi_c - phi_nbr, 1e-6)
    return max(0.0, min(1.0, phi_c / denom))


def bouzidi_incoming_slip_py(
    f_from_nbr: float,
    f_into_wall: float,
    f_away_wall: float,
    f_opp_nbr: float,
    phi_c: float,
    phi_wall: float,
    phi_opp: float,
    w_link: float = 0.0,
    rho_w: float = 1.0,
    c_dot_u: float = 0.0,
) -> float:
    if not (phi_c > 0.0 and phi_wall <= 0.0):
        return f_from_nbr
    q = sdf_link_q_py(phi_c, phi_wall)
    slip_term = (6.0 * w_link * rho_w) * c_dot_u
    if q < 0.5:
        base = (2.0 * q) * f_into_wall + (1.0 - 2.0 * q) * f_opp_nbr if phi_opp > 0.0 else f_into_wall
        return base + slip_term
    inv2q = 0.5 / max(q, 0.5)
    return inv2q * f_into_wall + (1.0 - inv2q) * f_away_wall + inv2q * slip_term


def bouzidi_incoming_py(
    f_from_nbr: float,
    f_into_wall: float,
    f_away_wall: float,
    f_opp_nbr: float,
    phi_c: float,
    phi_wall: float,
    phi_opp: float,
) -> float:
    return bouzidi_incoming_slip_py(f_from_nbr, f_into_wall, f_away_wall, f_opp_nbr, phi_c, phi_wall, phi_opp)


def bouzidi_pair_slip_py(f_str_pair, c_pair, phi_c: float, phi_m: float, phi_p: float, w_link: float, rho_w: float, c_dot_u: float):
    f_pos = bouzidi_incoming_slip_py(f_str_pair[0], c_pair[1], c_pair[0], f_str_pair[1], phi_c, phi_m, phi_p, w_link, rho_w, c_dot_u)
    f_neg = bouzidi_incoming_slip_py(f_str_pair[1], c_pair[0], c_pair[1], f_str_pair[0], phi_c, phi_p, phi_m, w_link, rho_w, -c_dot_u)
    return [f_pos, f_neg]


def bouzidi_pair_py(f_str_pair, c_pair, phi_c: float, phi_m: float, phi_p: float):
    return bouzidi_pair_slip_py(f_str_pair, c_pair, phi_c, phi_m, phi_p, 0.0, 1.0, 0.0)


def bouzidi_pair_force_slip_py(f_str_pair, c_pair, phi_c: float, phi_m: float, phi_p: float, w_link: float, rho_w: float, c_dot_u: float) -> float:
    out = 0.0
    if phi_c > 0.0 and phi_p <= 0.0:
        f_neg = bouzidi_incoming_slip_py(f_str_pair[1], c_pair[0], c_pair[1], f_str_pair[0], phi_c, phi_p, phi_m, w_link, rho_w, -c_dot_u)
        out += c_pair[0] + f_neg
    if phi_c > 0.0 and phi_m <= 0.0:
        f_pos = bouzidi_incoming_slip_py(f_str_pair[0], c_pair[1], c_pair[0], f_str_pair[1], phi_c, phi_m, phi_p, w_link, rho_w, c_dot_u)
        out -= c_pair[1] + f_pos
    return out


def bouzidi_pair_force_py(f_str_pair, c_pair, phi_c: float, phi_m: float, phi_p: float) -> float:
    return bouzidi_pair_force_slip_py(f_str_pair, c_pair, phi_c, phi_m, phi_p, 0.0, 1.0, 0.0)


def sdf_grad_axis_slip_py(u_m, u_p, phi_c: float, phi_m: float, phi_p: float, u_wall):
    m_solid = phi_m <= 0.0
    p_solid = phi_p <= 0.0
    dm = sdf_link_q_py(phi_c, phi_m) if m_solid else 1.0
    dp = sdf_link_q_py(phi_c, phi_p) if p_solid else 1.0
    um = u_wall if m_solid else u_m
    up = u_wall if p_solid else u_p
    inv_d = 1.0 / max(dm + dp, 0.5)
    return [(up[j] - um[j]) * inv_d for j in range(3)]


def sdf_grad_axis_py(u_m, u_p, phi_c: float, phi_m: float, phi_p: float):
    return sdf_grad_axis_slip_py(u_m, u_p, phi_c, phi_m, phi_p, [0.0, 0.0, 0.0])


def spalding_yplus_deriv_py(u_plus: float, kappa: float = 0.41, inv_e: float = 1.0 / 9.8):
    up = max(0.0, u_plus)
    ku = min(kappa * up, 25.0)
    if ku < 0.1:
        exc = (ku ** 4 / 24.0) * (1.0 + ku * (0.2 + ku / 30.0))
        dexc = (ku ** 3 / 6.0) * (1.0 + ku * (0.25 + ku * 0.05))
    else:
        eku = math.exp(ku)
        exc = max(0.0, eku - (1.0 + ku + 0.5 * ku * ku + (ku ** 3) / 6.0))
        dexc = max(0.0, eku - (1.0 + ku + 0.5 * ku * ku))
    return up + inv_e * exc, 1.0 + kappa * inv_e * dexc, exc


def spalding_lbm_wall_state_py(u_tan_ref: float, y_ref: float, y1: float, nu_mol: float, kappa: float = 0.41, inv_e: float = 1.0 / 9.8):
    e_val = 1.0 / inv_e
    inv_k = 1.0 / kappa
    nu_safe = max(nu_mol, 1e-12)
    y_safe = max(y_ref, 1e-12)
    u_pos = max(u_tan_ref, 0.0)
    rey = (u_pos * y_safe) / nu_safe
    if rey <= 0.0:
        u_plus = 0.0
    else:
        u_visc = math.sqrt(rey)
        u_rough = max(1.0, inv_k * math.log(1.0 + e_val * rey * 0.05))
        u_log = max(1.0, inv_k * math.log(1.0 + e_val * (rey / u_rough)))
        u_plus = min(u_visc, u_log)
        for _ in range(6):
            yp, dyp, _ = spalding_yplus_deriv_py(u_plus, kappa, inv_e)
            u_plus = max(0.0, min(60.0, u_plus - (u_plus * yp - rey) / max(yp + u_plus * dyp, 1e-12)))
    y_plus, _, _ = spalding_yplus_deriv_py(u_plus, kappa, inv_e)
    u_tau = (nu_safe * y_plus) / y_safe

    y1_pos = max(y1, 1e-6)
    y1_plus = (y1_pos * u_tau) / nu_safe
    if y1_plus <= 0.0:
        u1_plus = 0.0
    else:
        u1_plus = min(y1_plus, max(1.0, inv_k * math.log(1.0 + e_val * y1_plus)))
        for _ in range(6):
            yp1, dyp1, _ = spalding_yplus_deriv_py(u1_plus, kappa, inv_e)
            u1_plus = max(0.0, min(60.0, u1_plus - (yp1 - y1_plus) / max(dyp1, 1e-12)))
    _, df1, _ = spalding_yplus_deriv_py(u1_plus, kappa, inv_e)
    df1 = max(df1, 1.0)
    u_tan1_target = min(0.25, min(u_pos, u_tau * u1_plus))
    dy_plus = max(0.0, y_plus - y1_plus)
    du_plus = max(0.0, u_plus - u1_plus)
    df_mean = max(df1, dy_plus / max(du_plus, 1e-3)) if (dy_plus > 1e-3 and du_plus > 1e-3) else df1
    nu_t_wall_loc = min(0.12, nu_safe * max(0.0, df_mean - 1.0))
    wm_blend = max(0.0, min(1.0, 1.0 - 1.0 / df1))
    return u_tau, u_tan1_target, nu_t_wall_loc, wm_blend


def spalding_navier_slip_vel_py(u_self, n_hat, u_tau: float, u_tan1_target: float, phi: float, nu_tot_wall: float, wm_blend: float):
    if wm_blend <= 0.0:
        return [0.0, 0.0, 0.0]
    u_tan_vec, u_tan_mag = wall_tan_component_py(u_self, n_hat)
    du_wall = (u_tau * u_tau * max(phi, 1e-4)) / max(nu_tot_wall, 1e-12)
    u_slip_mag = min(0.25, min(u_tan1_target, min(0.95 * u_tan_mag, wm_blend * max(0.0, u_tan_mag - du_wall))))
    scale = (u_slip_mag / max(u_tan_mag, 1e-12)) if u_tan_mag > 1e-12 else 0.0
    return [c * scale for c in u_tan_vec]


def sdf_normal_from_phi6_py(phi_ax):
    (p_xm, p_xp), (p_ym, p_yp), (p_zm, p_zp) = phi_ax
    gx, gy, gz = 0.5 * (p_xp - p_xm), 0.5 * (p_yp - p_ym), 0.5 * (p_zp - p_zm)
    inv_l = 1.0 / math.sqrt(gx * gx + gy * gy + gz * gz + 1e-12)
    return [gx * inv_l, gy * inv_l, gz * inv_l]


def wall_tan_component_py(vel, n_hat):
    n_len = math.sqrt(sum(c * c for c in n_hat) + 1e-24)
    nh = [c / n_len for c in n_hat]
    vn = sum(v * n for v, n in zip(vel, nh))
    ut = [v - vn * n for v, n in zip(vel, nh)]
    ut_sq = sum(c * c for c in ut)
    return ut, (math.sqrt(ut_sq + 1e-24) if ut_sq > 1e-24 else 0.0)


def sdf_outward_probe_from_nbr6_py(nbr6_u, u_self, phi_c: float, phi_ax, n_hat):
    (uxm, uxp), (uym, uyp), (uzm, uzp) = nbr6_u
    (pxm, pxp), (pym, pyp), (pzm, pzp) = phi_ax
    px_out, ux_out = (pxp, uxp) if n_hat[0] >= 0.0 else (pxm, uxm)
    wx = n_hat[0] * n_hat[0] if px_out > phi_c else 0.0
    py_out, uy_out = (pyp, uyp) if n_hat[1] >= 0.0 else (pym, uym)
    wy = n_hat[1] * n_hat[1] if py_out > phi_c else 0.0
    pz_out, uz_out = (pzp, uzp) if n_hat[2] >= 0.0 else (pzm, uzm)
    wz = n_hat[2] * n_hat[2] if pz_out > phi_c else 0.0
    w_sum = wx + wy + wz
    if w_sum > 1e-6:
        inv_w = 1.0 / w_sum
        u_out = [(ux_out[j] * wx + uy_out[j] * wy + uz_out[j] * wz) * inv_w for j in range(3)]
        y_out = (px_out * wx + py_out * wy + pz_out * wz) * inv_w
        return u_out, y_out
    return u_self, max(phi_c, 0.25)


def build_sdf_geom_from_phi_py(phi_lat: list[float], sponge_mask: list[int], dims: tuple[int, int, int]):
    nx, ny, nz = dims
    out = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                idx = (ix * ny + iy) * nz + iz
                pc = phi_lat[idx]
                if pc <= 0.0:
                    out.append((1, pc))
                else:
                    has_solid = any(
                        phi_lat[wrap_idx(ix, iy, iz, dx, dy, dz, dims)] <= 0.0
                        for dx, dy, dz in D3Q19_DELTAS_18
                    )
                    is_sp = sponge_mask[idx] == 2
                    if has_solid:
                        bc = 4 if is_sp else 3
                    else:
                        bc = 2 if is_sp else 0
                    out.append((bc, pc))
    return out


def grid_pts_py(dims: tuple[int, int, int], grid_origin: tuple[float, float, float], dx_phys: float):
    nx, ny, nz = dims
    ox, oy, oz = grid_origin
    pts = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                pts.append((ox + (ix + 0.5) * dx_phys, oy + (iy + 0.5) * dx_phys, oz + (iz + 0.5) * dx_phys))
    return pts


def quat_to_rot_transpose(q):
    w, x, y, z = q
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return ((r00, r10, r20), (r01, r11, r21), (r02, r12, r22))


def sample_two_level_geom_py(
    bk: dict,
    pose: tuple,
    dims: tuple[int, int, int],
    grid_origin: tuple[float, float, float],
    dx_phys: float,
    sponge_mask: list[int],
):
    cg, piv, quat, demi = pose
    rot_t = quat_to_rot_transpose(quat)
    inv_dx = 1.0 / dx_phys
    pts = grid_pts_py(dims, grid_origin, dx_phys)
    phi_lat = []
    for p in pts:
        phi, _ = sample_two_level_brick_py(bk, cg, piv, rot_t, demi, p)
        phi_lat.append(phi * inv_dx)
    return build_sdf_geom_from_phi_py(phi_lat, sponge_mask, dims)


def sample_two_level_craft_geom_py(
    bk: dict,
    pose: tuple,
    foils: list[Foil3D],
    dims: tuple[int, int, int],
    grid_origin: tuple[float, float, float],
    dx_phys: float,
    sponge_mask: list[int],
):
    cg, piv, quat, demi = pose
    inv_dx = 1.0 / dx_phys
    pts = grid_pts_py(dims, grid_origin, dx_phys)
    phi_lat = []
    for p in pts:
        phi, _ = eval_two_level_craft_py(bk, cg, piv, quat, demi, foils, p, use_obb_skip=True)
        phi_lat.append(phi * inv_dx)
    return build_sdf_geom_from_phi_py(phi_lat, sponge_mask, dims)


def bouzidi_cell_slip_py(idx: int, f_str, c_loc, geom_grid, dims: tuple[int, int, int], rho_w: float, u_wall):
    nx, ny, nz = dims
    yz = ny * nz
    ix = idx // yz
    rem = idx % yz
    iy = rem // nz
    iz = rem % nz
    phi_c = geom_grid[idx][1]

    def p_at(dx, dy, dz):
        return geom_grid[wrap_idx(ix, iy, iz, dx, dy, dz, dims)][1]

    p_xm, p_xp = p_at(-1, 0, 0), p_at(1, 0, 0)
    p_ym, p_yp = p_at(0, -1, 0), p_at(0, 1, 0)
    p_zm, p_zp = p_at(0, 0, -1), p_at(0, 0, 1)
    w_ax = 1.0 / 18.0
    w_ed = 1.0 / 36.0
    ux, uy, uz = u_wall

    ax = [
        bouzidi_pair_slip_py(f_str[1][0], c_loc[1][0], phi_c, p_xm, p_xp, w_ax, rho_w, ux),
        bouzidi_pair_slip_py(f_str[1][1], c_loc[1][1], phi_c, p_ym, p_yp, w_ax, rho_w, uy),
        bouzidi_pair_slip_py(f_str[1][2], c_loc[1][2], phi_c, p_zm, p_zp, w_ax, rho_w, uz),
    ]
    ed = [
        [
            bouzidi_pair_slip_py(f_str[2][0][0], c_loc[2][0][0], phi_c, p_at(-1, -1, 0), p_at(1, 1, 0), w_ed, rho_w, ux + uy),
            bouzidi_pair_slip_py(f_str[2][0][1], c_loc[2][0][1], phi_c, p_at(-1, 1, 0), p_at(1, -1, 0), w_ed, rho_w, ux - uy),
        ],
        [
            bouzidi_pair_slip_py(f_str[2][1][0], c_loc[2][1][0], phi_c, p_at(-1, 0, -1), p_at(1, 0, 1), w_ed, rho_w, ux + uz),
            bouzidi_pair_slip_py(f_str[2][1][1], c_loc[2][1][1], phi_c, p_at(-1, 0, 1), p_at(1, 0, -1), w_ed, rho_w, ux - uz),
        ],
        [
            bouzidi_pair_slip_py(f_str[2][2][0], c_loc[2][2][0], phi_c, p_at(0, -1, -1), p_at(0, 1, 1), w_ed, rho_w, uy + uz),
            bouzidi_pair_slip_py(f_str[2][2][1], c_loc[2][2][1], phi_c, p_at(0, -1, 1), p_at(0, 1, -1), w_ed, rho_w, uy - uz),
        ],
    ]
    return (f_str[0], ax, ed), ((p_xm, p_xp), (p_ym, p_yp), (p_zm, p_zp))


def bouzidi_cell_py(idx: int, f_str, c_loc, geom_grid, dims: tuple[int, int, int]):
    return bouzidi_cell_slip_py(idx, f_str, c_loc, geom_grid, dims, 1.0, [0.0, 0.0, 0.0])


def bouzidi_pair_slip_drho_py(phi_c: float, phi_m: float, phi_p: float, w_link: float, rho_w: float, c_dot_u: float) -> float:
    s = (6.0 * w_link * rho_w) * c_dot_u
    out = 0.0
    if phi_c > 0.0 and phi_m <= 0.0:
        qm = sdf_link_q_py(phi_c, phi_m)
        out += (1.0 if qm < 0.5 else 0.5 / max(qm, 0.5)) * s
    if phi_c > 0.0 and phi_p <= 0.0:
        qp = sdf_link_q_py(phi_c, phi_p)
        out -= (1.0 if qp < 0.5 else 0.5 / max(qp, 0.5)) * s
    return out


def bouzidi_cell_navier_slip_py(idx: int, f_str, c_loc, geom_grid, dims: tuple[int, int, int], rho_w: float, u_slip):
    (f0, ax, ed), p_ax = bouzidi_cell_slip_py(idx, f_str, c_loc, geom_grid, dims, rho_w, u_slip)
    nx, ny, nz = dims
    yz = ny * nz
    ix = idx // yz
    rem = idx % yz
    iy = rem // nz
    iz = rem % nz
    phi_c = geom_grid[idx][1]

    def p_at(dx, dy, dz):
        return geom_grid[wrap_idx(ix, iy, iz, dx, dy, dz, dims)][1]

    (p_xm, p_xp), (p_ym, p_yp), (p_zm, p_zp) = p_ax
    w_ax = 1.0 / 18.0
    w_ed = 1.0 / 36.0
    ux, uy, uz = u_slip
    dr_ax = (
        bouzidi_pair_slip_drho_py(phi_c, p_xm, p_xp, w_ax, rho_w, ux)
        + bouzidi_pair_slip_drho_py(phi_c, p_ym, p_yp, w_ax, rho_w, uy)
        + bouzidi_pair_slip_drho_py(phi_c, p_zm, p_zp, w_ax, rho_w, uz)
    )
    dr_ed = (
        bouzidi_pair_slip_drho_py(phi_c, p_at(-1, -1, 0), p_at(1, 1, 0), w_ed, rho_w, ux + uy)
        + bouzidi_pair_slip_drho_py(phi_c, p_at(-1, 1, 0), p_at(1, -1, 0), w_ed, rho_w, ux - uy)
        + bouzidi_pair_slip_drho_py(phi_c, p_at(-1, 0, -1), p_at(1, 0, 1), w_ed, rho_w, ux + uz)
        + bouzidi_pair_slip_drho_py(phi_c, p_at(-1, 0, 1), p_at(1, 0, -1), w_ed, rho_w, ux - uz)
        + bouzidi_pair_slip_drho_py(phi_c, p_at(0, -1, -1), p_at(0, 1, 1), w_ed, rho_w, uy + uz)
        + bouzidi_pair_slip_drho_py(phi_c, p_at(0, -1, 1), p_at(0, 1, -1), w_ed, rho_w, uy - uz)
    )
    return (f0 - (dr_ax + dr_ed), ax, ed), p_ax


def bouzidi_force_cell_slip_py(idx: int, f_str, c_loc, geom_grid, dims: tuple[int, int, int], rho_w: float, u_wall):
    nx, ny, nz = dims
    yz = ny * nz
    ix = idx // yz
    rem = idx % yz
    iy = rem // nz
    iz = rem % nz
    phi_c = geom_grid[idx][1]

    def p_at(dx, dy, dz):
        return geom_grid[wrap_idx(ix, iy, iz, dx, dy, dz, dims)][1]

    w_ax = 1.0 / 18.0
    w_ed = 1.0 / 36.0
    ux, uy, uz = u_wall

    fx_ax = bouzidi_pair_force_slip_py(f_str[1][0], c_loc[1][0], phi_c, p_at(-1, 0, 0), p_at(1, 0, 0), w_ax, rho_w, ux)
    fy_ax = bouzidi_pair_force_slip_py(f_str[1][1], c_loc[1][1], phi_c, p_at(0, -1, 0), p_at(0, 1, 0), w_ax, rho_w, uy)
    fz_ax = bouzidi_pair_force_slip_py(f_str[1][2], c_loc[1][2], phi_c, p_at(0, 0, -1), p_at(0, 0, 1), w_ax, rho_w, uz)

    f_xyp = bouzidi_pair_force_slip_py(f_str[2][0][0], c_loc[2][0][0], phi_c, p_at(-1, -1, 0), p_at(1, 1, 0), w_ed, rho_w, ux + uy)
    f_xym = bouzidi_pair_force_slip_py(f_str[2][0][1], c_loc[2][0][1], phi_c, p_at(-1, 1, 0), p_at(1, -1, 0), w_ed, rho_w, ux - uy)
    f_xzp = bouzidi_pair_force_slip_py(f_str[2][1][0], c_loc[2][1][0], phi_c, p_at(-1, 0, -1), p_at(1, 0, 1), w_ed, rho_w, ux + uz)
    f_xzm = bouzidi_pair_force_slip_py(f_str[2][1][1], c_loc[2][1][1], phi_c, p_at(-1, 0, 1), p_at(1, 0, -1), w_ed, rho_w, ux - uz)
    f_yzp = bouzidi_pair_force_slip_py(f_str[2][2][0], c_loc[2][2][0], phi_c, p_at(0, -1, -1), p_at(0, 1, 1), w_ed, rho_w, uy + uz)
    f_yzm = bouzidi_pair_force_slip_py(f_str[2][2][1], c_loc[2][2][1], phi_c, p_at(0, -1, 1), p_at(0, 1, -1), w_ed, rho_w, uy - uz)

    return [
        fx_ax + f_xyp + f_xym + f_xzp + f_xzm,
        fy_ax + f_xyp - f_xym + f_yzp + f_yzm,
        fz_ax + f_xzp - f_xzm + f_yzp - f_yzm,
    ]


def bouzidi_pair_force_slip_deltap_py(
    f_str_pair, c_pair, phi_c: float, phi_m: float, phi_p: float, w_link: float, rho_w: float, c_dot_u: float
) -> float:
    out = 0.0
    f_rest = 2.0 * w_link
    if phi_c > 0.0 and phi_p <= 0.0:
        f_neg = bouzidi_incoming_slip_py(
            f_str_pair[1], c_pair[0], c_pair[1], f_str_pair[0], phi_c, phi_p, phi_m, w_link, rho_w, -c_dot_u
        )
        out += (c_pair[0] + f_neg) - f_rest
    if phi_c > 0.0 and phi_m <= 0.0:
        f_pos = bouzidi_incoming_slip_py(
            f_str_pair[0], c_pair[1], c_pair[0], f_str_pair[1], phi_c, phi_m, phi_p, w_link, rho_w, c_dot_u
        )
        out -= (c_pair[1] + f_pos) - f_rest
    return out


def bouzidi_force_cell_slip_deltap_py(
    idx: int, f_str, c_loc, geom_grid, dims: tuple[int, int, int], rho_w: float, u_wall
):
    nx, ny, nz = dims
    yz = ny * nz
    ix = idx // yz
    rem = idx % yz
    iy = rem // nz
    iz = rem % nz
    phi_c = geom_grid[idx][1]

    def p_at(dx, dy, dz):
        return geom_grid[wrap_idx(ix, iy, iz, dx, dy, dz, dims)][1]

    w_ax = 1.0 / 18.0
    w_ed = 1.0 / 36.0
    ux, uy, uz = u_wall
    fx_ax = bouzidi_pair_force_slip_deltap_py(f_str[1][0], c_loc[1][0], phi_c, p_at(-1, 0, 0), p_at(1, 0, 0), w_ax, rho_w, ux)
    fy_ax = bouzidi_pair_force_slip_deltap_py(f_str[1][1], c_loc[1][1], phi_c, p_at(0, -1, 0), p_at(0, 1, 0), w_ax, rho_w, uy)
    fz_ax = bouzidi_pair_force_slip_deltap_py(f_str[1][2], c_loc[1][2], phi_c, p_at(0, 0, -1), p_at(0, 0, 1), w_ax, rho_w, uz)
    f_xyp = bouzidi_pair_force_slip_deltap_py(f_str[2][0][0], c_loc[2][0][0], phi_c, p_at(-1, -1, 0), p_at(1, 1, 0), w_ed, rho_w, ux + uy)
    f_xym = bouzidi_pair_force_slip_deltap_py(f_str[2][0][1], c_loc[2][0][1], phi_c, p_at(-1, 1, 0), p_at(1, -1, 0), w_ed, rho_w, ux - uy)
    f_xzp = bouzidi_pair_force_slip_deltap_py(f_str[2][1][0], c_loc[2][1][0], phi_c, p_at(-1, 0, -1), p_at(1, 0, 1), w_ed, rho_w, ux + uz)
    f_xzm = bouzidi_pair_force_slip_deltap_py(f_str[2][1][1], c_loc[2][1][1], phi_c, p_at(-1, 0, 1), p_at(1, 0, -1), w_ed, rho_w, ux - uz)
    f_yzp = bouzidi_pair_force_slip_deltap_py(f_str[2][2][0], c_loc[2][2][0], phi_c, p_at(0, -1, -1), p_at(0, 1, 1), w_ed, rho_w, uy + uz)
    f_yzm = bouzidi_pair_force_slip_deltap_py(f_str[2][2][1], c_loc[2][2][1], phi_c, p_at(0, -1, 1), p_at(0, 1, -1), w_ed, rho_w, uy - uz)
    return [
        fx_ax + f_xyp + f_xym + f_xzp + f_xzm,
        fy_ax + f_xyp - f_xym + f_yzp + f_yzm,
        fz_ax + f_xzp - f_xzm + f_yzp - f_yzm,
    ]


def bouzidi_pair_force_deltap_py(f_str_pair, c_pair, phi_c: float, phi_m: float, phi_p: float, w_link: float) -> float:
    out = 0.0
    f_rest = 2.0 * w_link
    if phi_c > 0.0 and phi_p <= 0.0:
        f_neg = bouzidi_incoming_py(f_str_pair[1], c_pair[0], c_pair[1], f_str_pair[0], phi_c, phi_p, phi_m)
        out += (c_pair[0] + f_neg) - f_rest
    if phi_c > 0.0 and phi_m <= 0.0:
        f_pos = bouzidi_incoming_py(f_str_pair[0], c_pair[1], c_pair[0], f_str_pair[1], phi_c, phi_m, phi_p)
        out -= (c_pair[1] + f_pos) - f_rest
    return out


def bouzidi_force_cell_deltap_py(idx: int, f_str, c_loc, geom_grid, dims: tuple[int, int, int]):
    nx, ny, nz = dims
    yz = ny * nz
    ix = idx // yz
    rem = idx % yz
    iy = rem // nz
    iz = rem % nz
    phi_c = geom_grid[idx][1]

    def p_at(dx, dy, dz):
        return geom_grid[wrap_idx(ix, iy, iz, dx, dy, dz, dims)][1]

    w_ax = 1.0 / 18.0
    w_ed = 1.0 / 36.0
    fx_ax = bouzidi_pair_force_deltap_py(f_str[1][0], c_loc[1][0], phi_c, p_at(-1, 0, 0), p_at(1, 0, 0), w_ax)
    fy_ax = bouzidi_pair_force_deltap_py(f_str[1][1], c_loc[1][1], phi_c, p_at(0, -1, 0), p_at(0, 1, 0), w_ax)
    fz_ax = bouzidi_pair_force_deltap_py(f_str[1][2], c_loc[1][2], phi_c, p_at(0, 0, -1), p_at(0, 0, 1), w_ax)
    f_xyp = bouzidi_pair_force_deltap_py(f_str[2][0][0], c_loc[2][0][0], phi_c, p_at(-1, -1, 0), p_at(1, 1, 0), w_ed)
    f_xym = bouzidi_pair_force_deltap_py(f_str[2][0][1], c_loc[2][0][1], phi_c, p_at(-1, 1, 0), p_at(1, -1, 0), w_ed)
    f_xzp = bouzidi_pair_force_deltap_py(f_str[2][1][0], c_loc[2][1][0], phi_c, p_at(-1, 0, -1), p_at(1, 0, 1), w_ed)
    f_xzm = bouzidi_pair_force_deltap_py(f_str[2][1][1], c_loc[2][1][1], phi_c, p_at(-1, 0, 1), p_at(1, 0, -1), w_ed)
    f_yzp = bouzidi_pair_force_deltap_py(f_str[2][2][0], c_loc[2][2][0], phi_c, p_at(0, -1, -1), p_at(0, 1, 1), w_ed)
    f_yzm = bouzidi_pair_force_deltap_py(f_str[2][2][1], c_loc[2][2][1], phi_c, p_at(0, -1, 1), p_at(0, 1, -1), w_ed)
    return [
        fx_ax + f_xyp + f_xym + f_xzp + f_xzm,
        fy_ax + f_xyp - f_xym + f_yzp + f_yzm,
        fz_ax + f_xzp - f_xzm + f_yzp - f_yzm,
    ]


def sdf_cell_area_from_phi6_py(phi_ax, n_hat) -> float:
    (p_xm, p_xp), (p_ym, p_yp), (p_zm, p_zp) = phi_ax
    cx = (1.0 if p_xm <= 0.0 else 0.0) + (1.0 if p_xp <= 0.0 else 0.0)
    cy = (1.0 if p_ym <= 0.0 else 0.0) + (1.0 if p_yp <= 0.0 else 0.0)
    cz = (1.0 if p_zm <= 0.0 else 0.0) + (1.0 if p_zp <= 0.0 else 0.0)
    return cx * abs(n_hat[0]) + cy * abs(n_hat[1]) + cz * abs(n_hat[2])


def sdf_surface_stress_force_py(rho: float, u_tau: float, d_area: float, t_hat, n_hat):
    p_excess = (1.0 / 3.0) * (rho - 1.0)
    return [(-p_excess * d_area) * n_hat[j] + (rho * u_tau * u_tau * d_area) * t_hat[j] for j in range(3)]


def wall_model_pi_neq_py(rho: float, u_tau: float, nu_tot: float, t_hat, n_hat):
    coeff = -max(rho, 1e-12) * (u_tau * u_tau) * (1.0 + (1.0 / 6.0) / max(nu_tot, 1e-6))
    diag = [2.0 * t_hat[0] * n_hat[0] * coeff, 2.0 * t_hat[1] * n_hat[1] * coeff, 2.0 * t_hat[2] * n_hat[2] * coeff]
    off = [
        (t_hat[0] * n_hat[1] + t_hat[1] * n_hat[0]) * coeff,
        (t_hat[0] * n_hat[2] + t_hat[2] * n_hat[0]) * coeff,
        (t_hat[1] * n_hat[2] + t_hat[2] * n_hat[1]) * coeff,
    ]
    return diag, off


def bouzidi_force_cell_py(idx: int, f_str, c_loc, geom_grid, dims: tuple[int, int, int]):
    return bouzidi_force_cell_slip_py(idx, f_str, c_loc, geom_grid, dims, 1.0, [0.0, 0.0, 0.0])


def phi_ax_at_py(idx: int, geom_grid, dims: tuple[int, int, int]):
    nx, ny, nz = dims
    yz = ny * nz
    ix = idx // yz
    rem = idx % yz
    iy = rem // nz
    iz = rem % nz
    def p_at(dx, dy, dz):
        return geom_grid[wrap_idx(ix, iy, iz, dx, dy, dz, dims)][1]
    return ((p_at(-1, 0, 0), p_at(1, 0, 0)), (p_at(0, -1, 0), p_at(0, 1, 0)), (p_at(0, 0, -1), p_at(0, 0, 1)))


def urans_outward_idx_py(idx: int, n_hat, dims: tuple[int, int, int]) -> int:
    nx, ny, nz = dims
    yz = ny * nz
    ix = idx // yz
    rem = idx % yz
    iy = rem // nz
    iz = rem % nz
    ax, ay, az = abs(n_hat[0]), abs(n_hat[1]), abs(n_hat[2])
    if ax >= ay and ax >= az:
        dx, dy, dz = (1 if n_hat[0] >= 0.0 else -1), 0, 0
    elif ay >= az:
        dx, dy, dz = 0, (1 if n_hat[1] >= 0.0 else -1), 0
    else:
        dx, dy, dz = 0, 0, (1 if n_hat[2] >= 0.0 else -1)
    return wrap_idx(ix, iy, iz, dx, dy, dz, dims)


def make_test_brick_and_craft():
    """Compact two-level ellipsoid hull brick + 4-slot H105 wing/T-strut CSG fixture for unit tests."""
    hull_fn = lambda x, y, z: 0.25 * (math.hypot(x / 0.30, math.hypot(y / 0.18, (z - 0.02) / 0.15)) - 1.0)
    bk = build_two_level_brick_py(
        exact_fn=hull_fn,
        fine_dims=(4, 4, 4),
        fine_origin=(-0.33, 0.0, -0.16),
        fine_spacing=(0.22, 0.10, 0.11),
        coarse_dims=(4, 4, 4),
        coarse_origin=(-0.60, 0.0, -0.35),
        coarse_spacing=(0.40, 0.25, 0.25),
        block_size=2,
        band=0.14,
        sym_axis=1,
        sym_value=0.0,
    )
    main_wing = Foil3D(
        section_kwargs=dict(thickness=0.14, camber=0.025, xCamber=0.45),
        span_min=0.0, span_max=0.45,
        chord_root=0.22, chord_tip=0.14,
        sweep_tip=0.04, dihedral_tip=0.02,
        twist_root=0.14, twist_tip=0.10,
        d_thickness_tip=0.0, d_camber_tip=0.0,
        tip_radius=0.015, cap_min=False,
        mount_origin=(0.04, 0.0, -0.24),
        mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.03, active=True,
    )
    t_strut = Foil3D(
        section_kwargs=dict(thickness=0.12, camber=0.0),
        span_min=0.0, span_max=0.26,
        chord_root=0.16, chord_tip=0.14,
        sweep_tip=0.0, dihedral_tip=0.0,
        twist_root=0.0, twist_tip=0.0,
        d_thickness_tip=0.0, d_camber_tip=0.0,
        tip_radius=0.01, cap_min=True,
        mount_origin=(0.05, 0.0, -0.02),
        mount_quat=euler_to_quat(-0.5 * math.pi, 0.0, 0.0),
        sym_axis=-1, sym_value=0.0, demi_off=0.0,
        csg_op=1, smooth_k=0.03, active=True,
    )
    inactive = Foil3D(
        section_kwargs=dict(),
        span_min=0.0, span_max=0.1,
        chord_root=0.1, chord_tip=0.1,
        sweep_tip=0.0, dihedral_tip=0.0,
        twist_root=0.0, twist_tip=0.0,
        d_thickness_tip=0.0, d_camber_tip=0.0,
        tip_radius=0.01, cap_min=True,
        mount_origin=(0.0, 0.0, 0.0),
        mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=-1, sym_value=0.0, demi_off=0.0,
        csg_op=0, smooth_k=0.0, active=False,
    )
    foils4 = [main_wing, t_strut, inactive, inactive]
    pose = ((0.02, -0.01, 0.01), (0.0, 0.0, 0.0), euler_to_quat(0.03, -0.04, 0.02), 0.0)
    return bk, foils4, pose


def build_tgv_initial_fields(N: int, u0: float = 0.08, re_num: float = 1600.0):
    """Exact Chapman-Enskog D3Q19 initial populations for the 3D Taylor-Green Vortex on [0, 2*pi)^3."""
    import numpy as np

    L_ref = N / (2.0 * math.pi)
    nu0 = (u0 * L_ref) / re_num
    omega0 = 1.0 / (0.5 + 3.0 * nu0)
    gam0 = 1.0 - omega0

    idx = np.arange(N, dtype=np.float64)
    x = (2.0 * math.pi * idx) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    ux = u0 * np.sin(X) * np.cos(Y) * np.cos(Z)
    uy = -u0 * np.cos(X) * np.sin(Y) * np.cos(Z)
    uz = np.zeros_like(ux)

    p0 = (u0 * u0 / 16.0) * (np.cos(2.0 * X) + np.cos(2.0 * Y)) * (np.cos(2.0 * Z) + 2.0)
    rho = 1.0 + 3.0 * p0

    inv_L = 1.0 / L_ref
    dux_dx = (u0 * inv_L) * np.cos(X) * np.cos(Y) * np.cos(Z)
    dux_dy = -(u0 * inv_L) * np.sin(X) * np.sin(Y) * np.cos(Z)
    dux_dz = -(u0 * inv_L) * np.sin(X) * np.cos(Y) * np.sin(Z)
    duy_dx = (u0 * inv_L) * np.sin(X) * np.sin(Y) * np.cos(Z)
    duy_dy = -(u0 * inv_L) * np.cos(X) * np.cos(Y) * np.cos(Z)
    duy_dz = (u0 * inv_L) * np.cos(X) * np.sin(Y) * np.sin(Z)

    fac = -rho / (3.0 * omega0)
    pxx = fac * (2.0 * dux_dx)
    pyy = fac * (2.0 * duy_dy)
    pzz = np.zeros_like(pxx)
    pxy = fac * (dux_dy + duy_dx)
    pxz = fac * dux_dz
    pyz = fac * duy_dz
    tr3 = (pxx + pyy + pzz) / 3.0

    u2 = ux * ux + uy * uy + uz * uz
    b0 = 1.0 - 1.5 * u2

    def ep(wr, cu, f1_val):
        ev = wr * (b0 + 4.5 * cu * cu) + gam0 * f1_val
        od = 3.0 * wr * cu
        return ev + od, ev - od

    f0 = (1.0 / 3.0) * rho * b0 + gam0 * (-1.5 * tr3)
    w_ax = (1.0 / 18.0) * rho
    w_ed = (1.0 / 36.0) * rho

    fxp, fxm = ep(w_ax, ux, 0.25 * (pxx - tr3))
    fyp, fym = ep(w_ax, uy, 0.25 * (pyy - tr3))
    fzp, fzm = ep(w_ax, uz, 0.25 * (pzz - tr3))

    bxy = pxx + pyy - tr3
    bxz = pxx + pzz - tr3
    byz = pyy + pzz - tr3
    xy_pp, xy_mm = ep(w_ed, ux + uy, 0.125 * (bxy + 2.0 * pxy))
    xy_pm, xy_mp = ep(w_ed, ux - uy, 0.125 * (bxy - 2.0 * pxy))
    xz_pp, xz_mm = ep(w_ed, ux + uz, 0.125 * (bxz + 2.0 * pxz))
    xz_pm, xz_mp = ep(w_ed, ux - uz, 0.125 * (bxz - 2.0 * pxz))
    yz_pp, yz_mm = ep(w_ed, uy + uz, 0.125 * (byz + 2.0 * pyz))
    yz_pm, yz_mp = ep(w_ed, uy - uz, 0.125 * (byz - 2.0 * pyz))

    f19 = np.stack(
        [
            f0,
            fxp, fxm, fyp, fym, fzp, fzm,
            xy_pp, xy_mm, xy_pm, xy_mp,
            xz_pp, xz_mm, xz_pm, xz_mp,
            yz_pp, yz_mm, yz_pm, yz_mp,
        ],
        axis=-1,
    ).astype(np.float32).reshape(-1, 19)

    u3 = np.stack([ux, uy, uz], axis=-1).astype(np.float32).reshape(-1, 3)
    return f19, u3, float(nu0), float(L_ref)


# ---------------------------------------------------------------------------
# Shared SDF-brick & LBM Metal runner helpers (used by remaining Python CFD
# validation scripts after `validate_lbm_sdf.py` was ported to Rust).
# ---------------------------------------------------------------------------

LES_CORPUS = os.path.join(os.path.dirname(SCRIPT_DIR), "lam_les", "les.lay")


def ensure_wigley_brick(repo_root: str | None = None) -> str:
    """Ensures `validation/bricks/wigley_kajitani` exists, baking it if missing."""
    import subprocess

    root = repo_root or os.path.dirname(SCRIPT_DIR)
    base = os.path.join(root, "validation", "bricks", "wigley_kajitani")
    needed = (f"{base}.json", f"{base}.pool.bin", f"{base}.blocks.bin", f"{base}.coarse.bin")
    if not all(os.path.isfile(p) for p in needed):
        bake_script = os.path.join(root, "scripts", "bake_reference_bricks.py")
        print(f"Baking missing reference brick via `{bake_script} --only wigley_kajitani`...")
        subprocess.run([sys.executable, bake_script, "--only", "wigley_kajitani"], check=True)
    return base


def eq19_grid(rho, ux, uy, uz):
    """Vectorized D3Q19 equilibrium matching `stdlib/lbm.lam` flat 19-float layout."""
    import numpy as np

    u2 = ux * ux + uy * uy + uz * uz
    b0 = 1.0 - 1.5 * u2
    out = np.empty(rho.shape + (19,), dtype=np.float32)
    out[..., 0] = (1.0 / 3.0) * rho * b0
    w_ax = (1.0 / 18.0) * rho
    w_ed = (1.0 / 36.0) * rho

    def set_pair(idx_p, idx_m, w, cu):
        ev = w * (b0 + 4.5 * cu * cu)
        od = 3.0 * w * cu
        out[..., idx_p] = ev + od
        out[..., idx_m] = ev - od

    set_pair(1, 2, w_ax, ux)
    set_pair(3, 4, w_ax, uy)
    set_pair(5, 6, w_ax, uz)
    set_pair(7, 8, w_ed, ux + uy)
    set_pair(9, 10, w_ed, ux - uy)
    set_pair(11, 12, w_ed, ux + uz)
    set_pair(13, 14, w_ed, ux - uz)
    set_pair(15, 16, w_ed, uy + uz)
    set_pair(17, 18, w_ed, uy - uz)
    return out


def parse_sim_stdout(stdout: str) -> dict:
    import re

    m = re.search(
        r"steps=(\d+)\s+cells=(\d+)\s+gpu_ms=([0-9.]+)\s+wall_ms=([0-9.]+)\s+ms_per_step=([0-9.]+)\s+MLUPS=([0-9.]+)",
        stdout,
    )
    if m:
        return {
            "steps": int(m.group(1)),
            "cells": int(m.group(2)),
            "gpu_ms": float(m.group(3)),
            "wall_ms": float(m.group(4)),
            "ms_per_step": float(m.group(5)),
            "mlups": float(m.group(6)),
        }
    return {"raw": stdout.strip()}


def pack_two_level_dims_f32(bk: dict) -> list[float]:
    fnx, fny, fnz = bk["fine_dims"]
    bdx, bdy, bdz = bk["block_dims"]
    cnx, cny, cnz = bk["coarse_dims"]
    return [
        float(fnx), float(fny), float(fnz),
        float(bk["block_size"]),
        float(bdx), float(bdy), float(bdz),
        float(cnx), float(cny), float(cnz),
        float(bk["sym_axis"]),
    ]


def pack_two_level_geom_f32(bk: dict) -> list[float]:
    return [
        *[float(x) for x in bk["fine_origin"]],
        *[float(x) for x in bk["fine_spacing"]],
        *[float(x) for x in bk["coarse_origin"]],
        *[float(x) for x in bk["coarse_spacing"]],
        float(bk["sym_value"]),
    ]


def pack_pose_f32(cg, pivot, quat, demi_off) -> list[float]:
    return [
        *[float(x) for x in cg],
        *[float(x) for x in pivot],
        *[float(x) for x in quat],
        float(demi_off),
    ]


def pack_foil3d_f32(f: Foil3D) -> list[float]:
    sec = [float(x) for x in lam_params(f.section_kwargs)]
    pf = [
        float(f.span_min), float(f.span_max), float(f.chord_root), float(f.chord_tip),
        float(f.sweep_tip), float(f.dihedral_tip), float(f.twist_root), float(f.twist_tip),
        float(f.d_thickness_tip), float(f.d_camber_tip), float(f.tip_radius),
        1.0 if f.cap_min else 0.0,
    ]
    return (
        sec
        + pf
        + [float(x) for x in f.mount_origin]
        + [float(x) for x in f.mount_quat]
        + [float(f.sym_axis), float(f.sym_value), float(f.demi_off), float(f.csg_op), float(f.smooth_k)]
        + [1.0 if f.active else 0.0]
    )


def run_sdf_diag_metal(
    diag_dir: str,
    state_f32,
    geom_f32,
    dims: tuple[int, int, int],
    nu0: float,
    is_urans: bool,
):
    import subprocess
    import numpy as np

    n_cells = dims[0] * dims[1] * dims[2]
    in_bin = os.path.join(diag_dir, "diag_in.bin")
    out_bin = os.path.join(diag_dir, "diag_out.bin")
    tail = np.array([float(dims[0]), float(dims[1]), float(dims[2]), float(nu0)], dtype=np.float32)
    np.concatenate([state_f32.reshape(-1), geom_f32.reshape(-1), tail]).tofile(in_bin)
    subprocess.run(
        [os.path.join(diag_dir, "bench_metal"), in_bin, out_bin, "1", f"N={n_cells}"],
        capture_output=True, text=True, check=True,
    )
    out = np.fromfile(out_bin, dtype=np.float32)
    if is_urans:
        return dict(mass=float(out[0]), max_ratio=float(out[1]), mom=out[2:5].tolist(), force=out[5:8].tolist())
    return dict(mass=float(out[0]), ke=float(out[1]), max_ratio=float(out[2]), mom=out[3:6].tolist(), force=out[6:9].tolist())


def pack_les_state(dims: tuple[int, int, int], is_solid, u_inf: float):
    import numpy as np

    rho = np.ones(dims, dtype=np.float32)
    ux = np.where(is_solid, 0.0, u_inf).astype(np.float32)
    uy = np.zeros(dims, dtype=np.float32)
    uz = np.zeros(dims, dtype=np.float32)
    f19 = eq19_grid(rho, ux, uy, uz)
    state = np.zeros(dims + (23,), dtype=np.float32)
    state[..., :19] = f19
    state[..., 19] = ux
    return state


def run_lbm_sim(
    bdir: str,
    bin_name: str,
    state0,
    geom_flat,
    dims: tuple[int, int, int],
    steps: int,
    nu0: float,
    u_inf: float,
    sponge_rate: float,
    is_urans: bool,
    sigma_hrr: float = 0.98,
    c_v: float = 0.036,
    c_w: float = 0.0,
):
    import subprocess
    import numpy as np

    n_cells = dims[0] * dims[1] * dims[2]
    in_bin = os.path.join(bdir, f"{bin_name}_in.bin")
    out_bin = os.path.join(bdir, f"{bin_name}_out.bin")
    if is_urans:
        tail = np.array([dims[0], dims[1], dims[2], nu0, u_inf, 0.0, 0.0, sponge_rate], dtype=np.float32)
    else:
        tail = np.array(
            [dims[0], dims[1], dims[2], nu0, sigma_hrr, c_v, c_w, u_inf, 0.0, 0.0, sponge_rate],
            dtype=np.float32,
        )
    np.concatenate([state0.reshape(-1), geom_flat.reshape(-1), tail]).tofile(in_bin)
    res = subprocess.run(
        [os.path.join(bdir, bin_name), in_bin, out_bin, str(steps), f"N={n_cells}"],
        capture_output=True, text=True, check=True,
    )
    out = np.fromfile(out_bin, dtype=np.float32)
    return parse_sim_stdout(res.stdout), out
