#!/usr/bin/env python3
"""
64-bit Reference Oracle & Test/Fixture Generator for `lam_urans/urans.lam`:
3D Lattice-Boltzmann D3Q19 + Spalart-Allmaras One-Equation Eddy-Viscosity Unsteady RANS.

Generates:
1. `lam_urans/problems.json` — 5 progressive verification milestones (`u1`..`u5`) tested on
   3D lattices (`4 x 3 x 3 = 36` cells) with non-trivial 3D turbulent shear, solid obstacle
   bounce-back cells, and far-field freestream sponge cells.
2. Full-scale 3D submerged cambered hydrofoil + vertical piercing strut simulation initializer
   (`--make-sim`, e.g. `96 x 48 x 48 = 221,184` 3D lattice cells = `4.42M` D3Q19+SA DOFs/step
   at Re = 1.0e6 and alpha = 14 deg) for Apple M1 Metal GPU time-stepping (`sim_metal`).
"""
import json
import math
import os
import random
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URANS_DIR = os.path.join(ROOT, "lam_urans")


def jint(n):
    return {"int": int(n)}


def jpair(a, b):
    return {"pair": [a, b]}


def jtuple(xs):
    return {"tuple": list(xs)}


# =============================================================================
# 1. Exact 64-bit D3Q19 + Spalart-Allmaras URANS Reference Physics
# =============================================================================
# Cell19 layout:
#   f0: float
#   ax6: ((fxp, fxm), ((fyp, fym), (fzp, fzm)))
#   ed12: (xy4, (xz4, yz4)), each ab4 = ((f_pp, f_mm), (f_pm, f_mp))

def j_cell19(f0, ax6, ed12):
    (fxp, fxm), (fyp, fym), (fzp, fzm) = ax6
    xy4, xz4, yz4 = ed12
    def j_ab4(q):
        return jpair(jpair(q[0][0], q[0][1]), jpair(q[1][0], q[1][1]))
    j_ax = jtuple([jpair(fxp, fxm), jpair(fyp, fym), jpair(fzp, fzm)])
    j_ed = jtuple([j_ab4(xy4), j_ab4(xz4), j_ab4(yz4)])
    return jpair(f0, jpair(j_ax, j_ed))


def flatten_cell19(c19):
    f0, ax6, ed12 = c19
    out = [f0]
    for p in ax6:
        out.extend(p)
    for q4 in ed12:
        out.extend(q4[0])
        out.extend(q4[1])
    return out


def unflatten_cell19(vals, off=0):
    f0 = vals[off]
    ax6 = [
        [vals[off + 1], vals[off + 2]],
        [vals[off + 3], vals[off + 4]],
        [vals[off + 5], vals[off + 6]],
    ]
    ed12 = [
        [[vals[off + 7], vals[off + 8]], [vals[off + 9], vals[off + 10]]],
        [[vals[off + 11], vals[off + 12]], [vals[off + 13], vals[off + 14]]],
        [[vals[off + 15], vals[off + 16]], [vals[off + 17], vals[off + 18]]],
    ]
    return (f0, ax6, ed12)


def eq_pair_py(w_rho, b0, cu):
    ev = w_rho * (b0 + 4.5 * cu * cu)
    od = 3.0 * w_rho * cu
    return [ev + od, ev - od]


def eq_cell19_py(rho, u):
    ux, uy, uz = u
    u2 = ux * ux + uy * uy + uz * uz
    b0 = 1.0 - 1.5 * u2
    f0 = (1.0 / 3.0) * rho * b0
    wr_ax = (1.0 / 18.0) * rho
    wr_ed = (1.0 / 36.0) * rho
    ax6 = [
        eq_pair_py(wr_ax, b0, ux),
        eq_pair_py(wr_ax, b0, uy),
        eq_pair_py(wr_ax, b0, uz),
    ]
    ed12 = [
        [eq_pair_py(wr_ed, b0, ux + uy), eq_pair_py(wr_ed, b0, ux - uy)],
        [eq_pair_py(wr_ed, b0, ux + uz), eq_pair_py(wr_ed, b0, ux - uz)],
        [eq_pair_py(wr_ed, b0, uy + uz), eq_pair_py(wr_ed, b0, uy - uz)],
    ]
    return (f0, ax6, ed12)


def u1_moments_eq_py(c19):
    f0, ax6, ed12 = c19
    sx = [p[0] + p[1] for p in ax6]
    dx = [p[0] - p[1] for p in ax6]

    q_s = []
    q_da = []
    q_db = []
    for (pp, mm), (pm, mp) in ed12:
        sp, dp = pp + mm, pp - mm
        sm, dm = pm + mp, pm - mp
        q_s.append(sp + sm)
        q_da.append(dp + dm)
        q_db.append(dp - dm)

    rho = f0 + sum(sx) + sum(q_s)
    rho_safe = max(rho, 1e-12)
    jx = dx[0] + q_da[0] + q_da[1]
    jy = dx[1] + q_db[0] + q_da[2]
    jz = dx[2] + q_db[1] + q_db[2]
    u = [jx / rho_safe, jy / rho_safe, jz / rho_safe]
    return (rho, u), eq_cell19_py(rho, u)


def sa_nu_t_py(nu_tilde, nu0):
    nt = max(nu_tilde, 0.0)
    chi = nt / max(nu0, 1e-12)
    chi3 = chi * chi * chi
    fv1 = chi3 / (chi3 + 357.911)
    return nt * fv1, nt, chi, fv1


def u2_sa_rlbm_collide_py(c19, nu_tilde, nu0):
    (rho, u), eq19 = u1_moments_eq_py(c19)
    _, ax6, ed12 = c19
    _, eq_ax6, eq_ed12 = eq19

    ex = [(ax6[i][0] + ax6[i][1]) - (eq_ax6[i][0] + eq_ax6[i][1]) for i in range(3)]
    ep = []
    em = []
    for k in range(3):
        sp_neq = (ed12[k][0][0] + ed12[k][0][1]) - (eq_ed12[k][0][0] + eq_ed12[k][0][1])
        sm_neq = (ed12[k][1][0] + ed12[k][1][1]) - (eq_ed12[k][1][0] + eq_ed12[k][1][1])
        ep.append(sp_neq)
        em.append(sm_neq)

    es_xy = ep[0] + em[0]
    es_xz = ep[1] + em[1]
    es_yz = ep[2] + em[2]

    pxx = ex[0] + es_xy + es_xz
    pyy = ex[1] + es_xy + es_yz
    pzz = ex[2] + es_xz + es_yz
    pxy = ep[0] - em[0]
    pxz = ep[1] - em[1]
    pyz = ep[2] - em[2]

    nu_t, _, _, _ = sa_nu_t_py(nu_tilde, nu0)
    omega = 1.0 / (0.5 + 3.0 * (nu0 + nu_t))

    pi_norm2 = pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz)
    strain = (1.5 * omega / max(rho, 1e-12)) * math.sqrt(2.0 * pi_norm2 + 1e-30)

    tr_third = (pxx + pyy + pzz) / 3.0
    gam = 1.0 - omega

    f0_eq = eq19[0]
    f0_col = f0_eq + gam * (-1.5 * tr_third)

    def add_both(pair_eq, f1_val):
        df = gam * f1_val
        return [pair_eq[0] + df, pair_eq[1] + df]

    col_ax6 = [
        add_both(eq_ax6[0], 0.25 * (pxx - tr_third)),
        add_both(eq_ax6[1], 0.25 * (pyy - tr_third)),
        add_both(eq_ax6[2], 0.25 * (pzz - tr_third)),
    ]
    b_xy = pxx + pyy - tr_third
    b_xz = pxx + pzz - tr_third
    b_yz = pyy + pzz - tr_third
    col_ed12 = [
        [add_both(eq_ed12[0][0], 0.125 * (b_xy + 2.0 * pxy)), add_both(eq_ed12[0][1], 0.125 * (b_xy - 2.0 * pxy))],
        [add_both(eq_ed12[1][0], 0.125 * (b_xz + 2.0 * pxz)), add_both(eq_ed12[1][1], 0.125 * (b_xz - 2.0 * pxz))],
        [add_both(eq_ed12[2][0], 0.125 * (b_yz + 2.0 * pyz)), add_both(eq_ed12[2][1], 0.125 * (b_yz - 2.0 * pyz))],
    ]
    return (omega, strain), (f0_col, col_ax6, col_ed12)


def sa_cell_update_py(nu_c, nbr6, u, strain, bc_code, wall_dist, nu0):
    if bc_code == 1:
        return 0.0
    if bc_code == 2:
        return 3.0 * nu0

    (nxm, nxp), (nym, nyp), (nzm, nzp) = nbr6
    ux, uy, uz = u
    nt = max(nu_c, 0.0)

    ax = ux * (nt - nxm if ux > 0.0 else nxp - nt)
    ay = uy * (nt - nym if uy > 0.0 else nyp - nt)
    az = uz * (nt - nzm if uz > 0.0 else nzp - nt)
    adv = -(ax + ay + az)

    lap = (nxm + nxp + nym + nyp + nzm + nzp) - 6.0 * nt
    gx = 0.5 * (nxp - nxm)
    gy = 0.5 * (nyp - nym)
    gz = 0.5 * (nzp - nzm)
    grad2 = gx * gx + gy * gy + gz * gz
    diff = 1.5 * ((nu0 + nt) * lap + 1.622 * grad2)

    _, _, chi, fv1 = sa_nu_t_py(nt, nu0)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)
    d2 = max(wall_dist * wall_dist, 0.25)
    k2_d2 = 0.1681 * d2
    s_tilde = max(strain + (nt / k2_d2) * fv2, 1e-12)
    prod = 0.1355 * s_tilde * nt

    r = min(nt / (s_tilde * k2_d2), 10.0)
    fw = (2.0 * r) / math.sqrt(3.0 + r * r)
    denom = 1.0 + 3.2391 * fw * (nt / d2)
    cand = max(0.0, nt + adv + diff + prod) / denom
    return min(cand, 0.05)


def shift3d_py(arr, dims, delta):
    nx, ny, nz = dims
    dx, dy, dz = delta
    out = [None] * len(arr)
    for ix in range(nx):
        sx = (ix + dx) % nx
        for iy in range(ny):
            sy = (iy + dy) % ny
            for iz in range(nz):
                sz = (iz + dz) % nz
                out[(ix * ny + iy) * nz + iz] = arr[(sx * ny + sy) * nz + sz]
    return out


def u3_sa_transport_py(nu_field, flow_field, dims, nu0):
    xm = shift3d_py(nu_field, dims, (-1, 0, 0))
    xp = shift3d_py(nu_field, dims, (+1, 0, 0))
    ym = shift3d_py(nu_field, dims, (0, -1, 0))
    yp = shift3d_py(nu_field, dims, (0, +1, 0))
    zm = shift3d_py(nu_field, dims, (0, 0, -1))
    zp = shift3d_py(nu_field, dims, (0, 0, +1))
    out = []
    for i, (nu_c, (u, strain, bc, dw)) in enumerate(zip(nu_field, flow_field)):
        nbr6 = ([xm[i], xp[i]], [ym[i], yp[i]], [zm[i], zp[i]])
        out.append(sa_cell_update_py(nu_c, nbr6, u, strain, bc, dw, nu0))
    return out


def bounce_back_py(c19):
    f0, ax6, ed12 = c19
    b_ax = [[p[1], p[0]] for p in ax6]
    b_ed = [[[q[0][1], q[0][0]], [q[1][1], q[1][0]]] for q in ed12]
    return (f0, b_ax, b_ed)


def blend_cell19_py(c_a, c_b, rate):
    fa = flatten_cell19(c_a)
    fb = flatten_cell19(c_b)
    om = 1.0 - rate
    return unflatten_cell19([om * a + rate * b for a, b in zip(fa, fb)])


def u4_urans_step_py(state_grid, geom_grid, dims, nu0, u_inf, sponge_rate):
    # 1. Zero-copy D3Q19 pull-streaming across 19 lattice velocities:
    #    f_plus along +c arrives from -c; f_minus along -c arrives from +c!
    c19_grid = [s[0] for s in state_grid]
    nu_grid = [s[1] for s in state_grid]

    def stream_pair(d_plus, getter):
        dx, dy, dz = d_plus
        from_minus = shift3d_py(c19_grid, dims, (-dx, -dy, -dz))
        from_plus = shift3d_py(c19_grid, dims, (+dx, +dy, +dz))
        return [[getter(cm)[0], getter(cp)[1]] for cm, cp in zip(from_minus, from_plus)]

    ax_x = stream_pair((1, 0, 0), lambda c: c[1][0])
    ax_y = stream_pair((0, 1, 0), lambda c: c[1][1])
    ax_z = stream_pair((0, 0, 1), lambda c: c[1][2])

    xy_p = stream_pair((1, 1, 0), lambda c: c[2][0][0])
    xy_m = stream_pair((1, -1, 0), lambda c: c[2][0][1])
    xz_p = stream_pair((1, 0, 1), lambda c: c[2][1][0])
    xz_m = stream_pair((1, 0, -1), lambda c: c[2][1][1])
    yz_p = stream_pair((0, 1, 1), lambda c: c[2][2][0])
    yz_m = stream_pair((0, 1, -1), lambda c: c[2][2][1])

    nxm = shift3d_py(nu_grid, dims, (-1, 0, 0))
    nxp = shift3d_py(nu_grid, dims, (+1, 0, 0))
    nym = shift3d_py(nu_grid, dims, (0, -1, 0))
    nyp = shift3d_py(nu_grid, dims, (0, +1, 0))
    nzm = shift3d_py(nu_grid, dims, (0, 0, -1))
    nzp = shift3d_py(nu_grid, dims, (0, 0, +1))

    eq_inf = eq_cell19_py(1.0, u_inf)
    next_grid = []
    for i in range(len(state_grid)):
        f_str = (
            c19_grid[i][0],
            [ax_x[i], ax_y[i], ax_z[i]],
            [[xy_p[i], xy_m[i]], [xz_p[i], xz_m[i]], [yz_p[i], yz_m[i]]],
        )
        bc, dw = geom_grid[i]
        (_, u_loc), _ = u1_moments_eq_py(f_str)
        (_, strain), f_col = u2_sa_rlbm_collide_py(f_str, nu_grid[i], nu0)
        nbr6 = ([nxm[i], nxp[i]], [nym[i], nyp[i]], [nzm[i], nzp[i]])
        nu_next = sa_cell_update_py(nu_grid[i], nbr6, u_loc, strain, bc, dw, nu0)

        if bc == 1:
            f_next = bounce_back_py(f_str)
        elif bc == 2:
            f_next = blend_cell19_py(f_col, eq_inf, sponge_rate)
        else:
            f_next = f_col
        next_grid.append((f_next, nu_next))
    return next_grid


def u5_diagnostics_py(state_grid, geom_grid, nu0):
    mass = 0.0
    max_ratio = 0.0
    mx = my = mz = 0.0
    for (c19, nu_t_var), (bc, _) in zip(state_grid, geom_grid):
        if bc == 1:
            continue
        (rho, u), _ = u1_moments_eq_py(c19)
        nu_t, _, _, _ = sa_nu_t_py(nu_t_var, nu0)
        ratio = nu_t / max(nu0, 1e-12)
        if ratio > max_ratio:
            max_ratio = ratio
        mass += rho
        mx += rho * u[0]
        my += rho * u[1]
        mz += rho * u[2]
    return (mass, max_ratio), [mx, my, mz]


# =============================================================================
# 2. Build `lam_urans/problems.json` Verification Test Suite
# =============================================================================

def make_perturbed_cell19(rng, rho, u, amp=0.008):
    base = flatten_cell19(eq_cell19_py(rho, u))
    pert = [max(1e-5, v + amp * rng.uniform(-1.0, 1.0) * (0.2 if i > 0 else 1.0)) for i, v in enumerate(base)]
    return unflatten_cell19(pert)


def generate_problems():
    os.makedirs(URANS_DIR, exist_ok=True)
    rng = random.Random(2026)

    c_a = make_perturbed_cell19(rng, 1.015, [0.072, -0.018, 0.024])
    c_b = make_perturbed_cell19(rng, 0.988, [-0.035, 0.061, -0.012])

    (rho_a, u_a), eq_a = u1_moments_eq_py(c_a)
    (rho_b, u_b), eq_b = u1_moments_eq_py(c_b)

    (om_a, st_a), col_a = u2_sa_rlbm_collide_py(c_a, 0.0018, 0.0001)
    (om_b, st_b), col_b = u2_sa_rlbm_collide_py(c_b, 0.00005, 0.0002)

    # 3D test lattice: 4 x 3 x 3 = 36 cells
    dims = (4, 3, 3)
    n_cells = 36
    nu0 = 0.00015
    u_inf = [0.075, 0.0, 0.018]
    sponge_rate = 0.25

    state_36 = []
    geom_36 = []
    flow_36 = []
    nu_36 = []
    for ix in range(dims[0]):
        for iy in range(dims[1]):
            for iz in range(dims[2]):
                if ix == 0:
                    bc = 2  # sponge inflow
                elif ix == 2 and iy == 1 and iz == 1:
                    bc = 1  # solid obstacle cell
                else:
                    bc = 0  # interior turbulent fluid
                dw = max(0.5, math.sqrt((ix - 2.0) ** 2 + (iy - 1.0) ** 2 + (iz - 1.0) ** 2))
                u_cell = [0.07 + 0.01 * math.sin(ix + iy), 0.015 * math.cos(iz), 0.02 * math.sin(iy - iz)]
                c19 = make_perturbed_cell19(rng, 1.0 + 0.01 * math.cos(ix + iz), u_cell, amp=0.004)
                nt = 0.0 if bc == 1 else (3.0 * nu0 if bc == 2 else 0.0012 * (1.0 + 0.4 * math.sin(ix + iy + iz)))
                state_36.append((c19, nt))
                geom_36.append((bc, dw))
                nu_36.append(nt)
                flow_36.append((u_cell, 0.025 * (1.0 + 0.3 * ix), bc, dw))

    nu_next_36 = u3_sa_transport_py(nu_36, flow_36, dims, nu0)
    state_next_36 = u4_urans_step_py(state_36, geom_36, dims, nu0, u_inf, sponge_rate)
    (mass_36, max_rat_36), mom_36 = u5_diagnostics_py(state_next_36, geom_36, nu0)

    problems = [
        {
            "id": "u1_d3q19_moments_eq",
            "title": "D3Q19 Macroscopic Moments & Truncated Maxwell-Boltzmann Equilibrium",
            "effect": "cell19 -- ((rho, (ux, (uy, uz))), eq_cell19)",
            "description": "Computes density rho, 3D velocity u, and 2nd-order D3Q19 equilibrium populations.",
            "tests": [
                {"in": [j_cell19(*c_a)], "out": jpair(jpair(rho_a, jtuple(u_a)), j_cell19(*eq_a))},
                {"in": [j_cell19(*c_b)], "out": jpair(jpair(rho_b, jtuple(u_b)), j_cell19(*eq_b))},
            ],
        },
        {
            "id": "u2_sa_eddy_and_rlbm_collide",
            "title": "Spalart-Allmaras Eddy Viscosity & Regularized Hermite D3Q19 Collision",
            "effect": "cell19 nu_tilde nu0 -- ((omega_eff, strain_mag), collided_cell19)",
            "description": "Projects non-equilibrium stress Pi_neq, evaluates |S| and SA fv1 damping -> omega_eff, and collides via 2nd-order Hermite regularization.",
            "tests": [
                {"in": [j_cell19(*c_a), 0.0018, 0.0001], "out": jpair(jpair(om_a, st_a), j_cell19(*col_a))},
                {"in": [j_cell19(*c_b), 0.00005, 0.0002], "out": jpair(jpair(om_b, st_b), j_cell19(*col_b))},
            ],
        },
        {
            "id": "u3_sa_transport_step",
            "title": "3D Spalart-Allmaras Turbulent Eddy-Viscosity Transport Step (shift3d)",
            "effect": "nu_field flow_field dims nu0 -- next_nu_field",
            "description": "3D upwind advection + self-diffusion + shear production + Patankar near-wall destruction using 6-neighbor shift3d pulls.",
            "tests": [
                {
                    "in": [
                        nu_36,
                        [jpair(jtuple(u), jpair(st, jpair(jint(bc), dw))) for u, st, bc, dw in flow_36],
                        jtuple([jint(d) for d in dims]),
                        nu0,
                    ],
                    "out": nu_next_36,
                }
            ],
        },
        {
            "id": "u4_d3q19_sa_urans_step",
            "title": "Fused 3D GPU D3Q19 + Spalart-Allmaras URANS Time-Stepper",
            "effect": "state_grid static_ctx -- next_state_grid",
            "description": "Streams all 19 D3Q19 velocities + 6 SA neighbors via zero-copy shift3d, applies solid hydrofoil bounce-back & freestream sponge BCs, and collides with SA eddy viscosity.",
            "tests": [
                {
                    "in": [
                        [jpair(j_cell19(*c19), nt) for c19, nt in state_36],
                        jpair(
                            [jpair(jint(bc), dw) for bc, dw in geom_36],
                            jpair(jtuple([jint(d) for d in dims]), jpair(nu0, jpair(jtuple(u_inf), sponge_rate))),
                        ),
                    ],
                    "out": [jpair(j_cell19(*c19), nt) for c19, nt in state_next_36],
                }
            ],
        },
        {
            "id": "u5_hydrofoil_diagnostics",
            "title": "3D Turbulent Flow Conservation, Peak Eddy-Viscosity Ratio & Momentum Integral",
            "effect": "state_grid geom_grid nu0 -- ((fluid_mass, max_eddy_ratio), (mom_x, (mom_y, mom_z)))",
            "description": "Reduces total fluid mass, peak nu_t / nu_0 eddy-viscosity amplification, and 3D hydrodynamic momentum across the 3D domain.",
            "tests": [
                {
                    "in": [
                        [jpair(j_cell19(*c19), nt) for c19, nt in state_next_36],
                        [jpair(jint(bc), dw) for bc, dw in geom_36],
                        nu0,
                    ],
                    "out": jpair(jpair(mass_36, max_rat_36), jtuple(mom_36)),
                }
            ],
        },
    ]

    out_path = os.path.join(URANS_DIR, "problems.json")
    with open(out_path, "w") as f:
        json.dump(problems, f, indent=2)
    print(f"Wrote {out_path} ({len(problems)} 3D D3Q19+SA URANS milestones)!")


if __name__ == "__main__":
    generate_problems()
