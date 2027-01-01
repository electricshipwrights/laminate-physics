#!/usr/bin/env python3
"""
End-to-End Differentiable 2-DOF Hull + Potential-Split VLM Hydrofoil Co-Design Optimizer
(`lam_hullwave/hullwave_grad_foiling.lay` + independent M6 `MetalSurfaceSteadySolver` + M7 VLM check).

Jointly optimizes 8 coupled hull-and-hydrofoil design variables at fixed vessel displacement (`M * g`)
and simultaneous 3D nonlinear free-surface + 2-DOF free sinkage/trim + two-way VLM equilibrium:
  - Hull `SDFBrick` shape modes (`pool` + `coarse`):
      1. `c_prism`     [m]   : midship/shoulder prismatic fullness morph `w(x) * (x^2 - 0.25)`
      2. `c_lcb`       [m]   : fore-aft LCB / stern-rocker morph `w(x) * x`
  - Stern Hull-Vane / hydrofoil parameters:
      3. `x_f`         [m]   : longitudinal stern-wave station (relative to midship, `-X` = stern)
      4. `z_f`         [m]   : submergence depth (`< 0` below calm waterline)
      5. `alpha_root`  [rad] : root angle of attack
      6. `twist_tip`   [rad] : spanwise tip washout twist
      7. `chord_root`  [m]   : foil root chord (`chord_tip = 0.80 * chord_root`)
      8. `t_over_c`    [-]   : section thickness ratio (`>= 0.085` structural minimum)

Pipeline:
  1. Verifies all 8 chain-rule `.vjp` partial derivatives against central finite differences
     (`max_rel < 1e-4`) at the initial baseline configuration.
  2. Runs `scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)` to minimize total craft
     wave + induced + viscous foil profile resistance `R_total = R_w,hull + D_i,foil + D_0,foil`
     at exact 2-DOF equilibrium (`F_z,hull + F_z,foil == M * g`, `M_y,hull + M_y,foil == 0`).
  3. Cross-checks baseline vs `@grad`-optimized hull+foil in the independent forward
     M6 `MetalSurfaceSteadySolver` (3-pt Gauss harmonic WLS) + M7 `VlmKernelLib` 2-DOF solver.

Usage:
  python3 scripts/optimize_foiling_craft_ad.py
  python3 scripts/optimize_foiling_craft_ad.py --no-metal-check
  python3 scripts/optimize_foiling_craft_ad.py --json-out /tmp/foiling_opt.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from types import SimpleNamespace
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_lam_hullwave_grad import (
    build_kelvin_for_shift3d,
    pack_hwg_fs_cells,
    pack_hwg_grid_cells,
)
from gen_lam_hullwave_grad_foiling import build_foil_ref_lattice
from lam_cli import find_lam_bin
from hullwave_grad_py import _make_face_aligned_wigley_grid
from validate_hullwave_m1 import KernelRunner, bake_wigley_brick, pack_brick_meta
from validate_hullwave_rk4 import GRAV, RHO, relaxation_coeff


def lbfgs_box_minimize(
    obj_and_grad,
    x0: np.ndarray,
    bounds: list[tuple[float, float]],
    callback=None,
    maxiter: int = 14,
    m_hist: int = 6,
    gtol: float = 1e-6,
) -> SimpleNamespace:
    """Pure-NumPy projected L-BFGS optimizer with active-set box masking & Armijo backtracking
    (zero external `scipy` dependency so CI and system Python run out-of-the-box)."""
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    x = np.clip(np.array(x0, dtype=np.float64), lo, hi)
    f, g = obj_and_grad(x)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []

    nit = 0
    for it in range(1, maxiter + 1):
        # Projected gradient norm: zero on active bounds where -g points outward
        pg = x - np.clip(x - g, lo, hi)
        if float(np.linalg.norm(pg, ord=np.inf)) <= gtol:
            break

        active = ((x <= lo + 1e-12) & (g > 0.0)) | ((x >= hi - 1e-12) & (g < 0.0))
        free = ~active

        # Two-loop L-BFGS recursion restricted to currently free coordinates
        q = g.copy()
        q[active] = 0.0
        k_len = len(s_hist)
        alphas = np.zeros(k_len, dtype=np.float64)
        rhos = np.zeros(k_len, dtype=np.float64)
        for i in range(k_len - 1, -1, -1):
            si = np.where(free, s_hist[i], 0.0)
            yi = np.where(free, y_hist[i], 0.0)
            sy = float(np.dot(si, yi))
            if sy > 1e-14:
                rhos[i] = 1.0 / sy
                alphas[i] = rhos[i] * float(np.dot(si, q))
                q = q - alphas[i] * yi

        if k_len > 0:
            s_last = np.where(free, s_hist[-1], 0.0)
            y_last = np.where(free, y_hist[-1], 0.0)
            yy = float(np.dot(y_last, y_last))
            sy = float(np.dot(s_last, y_last))
            gamma_h = (sy / yy) if (yy > 1e-14 and sy > 1e-14) else (1.0 / max(float(np.linalg.norm(q)), 1.0))
        else:
            gamma_h = 0.6 / max(float(np.linalg.norm(q)), 1.0)

        r = gamma_h * q
        r[active] = 0.0
        for i in range(k_len):
            if rhos[i] > 0.0:
                si = np.where(free, s_hist[i], 0.0)
                yi = np.where(free, y_hist[i], 0.0)
                beta = rhos[i] * float(np.dot(yi, r))
                r = r + si * (alphas[i] - beta)
        d = -r
        d[active] = 0.0
        if float(np.dot(g, d)) >= -1e-12 * float(np.linalg.norm(g)) * max(float(np.linalg.norm(d)), 1e-12):
            s_hist.clear()
            y_hist.clear()
            d = np.where(free, -g, 0.0) / max(float(np.linalg.norm(g[free])), 1.0)

        # Projected Armijo backtracking line search
        alpha = 1.0
        accepted = False
        for _ in range(8):
            x_try = np.clip(x + alpha * d, lo, hi)
            dx = x_try - x
            if float(np.linalg.norm(dx)) < 1e-13:
                break
            f_try, g_try = obj_and_grad(x_try)
            if f_try <= f + 1e-4 * float(np.dot(g, dx)):
                sy = float(np.dot(dx, g_try - g))
                if sy > 1e-12 * float(np.linalg.norm(dx)) * float(np.linalg.norm(g_try - g)):
                    s_hist.append(dx)
                    y_hist.append(g_try - g)
                    if len(s_hist) > m_hist:
                        s_hist.pop(0)
                        y_hist.pop(0)
                x, f, g = x_try, f_try, g_try
                nit = it
                accepted = True
                if callback is not None:
                    callback(x)
                break
            alpha *= 0.5
        if not accepted:
            break
    return SimpleNamespace(x=x, fun=f, nit=nit)


def shape_modes_wigley(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compactly supported C1-smooth hull morphs on `x in [-1, 1]` keeping endpoints `L = 2.0 m` fixed."""
    w = np.maximum(0.0, 1.0 - xs * xs) ** 2
    return w * (xs * xs - 0.25), w * xs


def build_sdf_basis_arrays(br: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bs = int(br["block_size"])
    eb = bs + 2
    nbx, nby, nbz = [int(v) for v in br["block_dims"]]
    ox = float(br["fine_origin"][0])
    hx = float(br["fine_spacing"][0])
    slots = br["slots"]
    n_pool = len(br["pool_f64"])
    b0_pool = np.zeros(n_pool, dtype=np.float64)
    b1_pool = np.zeros(n_pool, dtype=np.float64)
    lx = np.arange(eb, dtype=np.float64)
    blk_len = eb ** 3
    for bx in range(nbx):
        for by in range(nby):
            for bz in range(nbz):
                slot = int(slots[(bx * nby + by) * nbz + bz])
                if slot < 0:
                    continue
                xs = ox + (bx * bs + lx - 1.0) * hx
                m0, m1 = shape_modes_wigley(xs)
                base = slot * blk_len
                b0_pool[base:base + blk_len] = np.broadcast_to(m0[:, None, None], (eb, eb, eb)).ravel()
                b1_pool[base:base + blk_len] = np.broadcast_to(m1[:, None, None], (eb, eb, eb)).ravel()

    cnx, cny, cnz = [int(v) for v in br["coarse_dims"]]
    cox = float(br["coarse_origin"][0])
    chx = float(br["coarse_spacing"][0])
    cx = cox + (np.arange(cnx + 2, dtype=np.float64) - 1.0) * chx
    cm0, cm1 = shape_modes_wigley(cx)
    b0_coarse = np.broadcast_to(cm0[:, None, None], (cnx + 2, cny + 2, cnz + 2)).ravel()
    b1_coarse = np.broadcast_to(cm1[:, None, None], (cnx + 2, cny + 2, cnz + 2)).ravel()
    return b0_pool, b1_pool, b0_coarse, b1_coarse


def build_morphed_wigley_tris(c_prism: float, c_lcb: float, L: float = 2.0, B: float = 0.20, T: float = 0.125, F: float = 0.10):
    """Builds exact watertight surface triangle mesh for the SDF-morphed Wigley hull `phi_W + c0*m0 + c1*m1 == 0`
    so M6 `MetalSurfaceSteadySolver` cross-checks the exact optimized hull surface."""
    from sdf_brick_py import analytic_wigley_phi_body
    from validate_hullwave_surface import make_offset_hull_tris

    xs = np.linspace(-0.5 * L, 0.5 * L, 81, dtype=np.float64)
    zs = np.concatenate([np.linspace(-T - 0.02, 0.0, 22), np.linspace(0.0, F, 7)[1:]])
    m0_x, m1_x = shape_modes_wigley(xs)
    dphi_x = c_prism * m0_x + c_lcb * m1_x

    hb = np.zeros((len(xs), len(zs)), dtype=np.float64)
    ys_probe = np.linspace(0.0, 0.5 * B + 0.06, 241, dtype=np.float64)
    for i, xv in enumerate(xs):
        for k, zv in enumerate(zs):
            vals = np.array([analytic_wigley_phi_body(float(xv), float(yv), float(zv), L, B, T, F, 0.0) for yv in ys_probe]) + dphi_x[i]
            if vals[0] >= 0.0:
                hb[i, k] = 0.0
            else:
                idx = int(np.searchsorted(vals, 0.0))
                if idx <= 0:
                    hb[i, k] = 0.0
                elif idx >= len(ys_probe):
                    hb[i, k] = float(ys_probe[-1])
                else:
                    y0, y1 = ys_probe[idx - 1], ys_probe[idx]
                    v0, v1 = vals[idx - 1], vals[idx]
                    hb[i, k] = float(y0 - v0 * (y1 - y0) / max(v1 - v0, 1e-15))
    return make_offset_hull_tris(xs, zs, hb, stride_x=1, stride_z=1, tag_transom=False)


def setup_foiling_grad_problem(fn: float = 0.32, h_w: float = 0.80, nc: int = 2, ns: int = 6) -> dict:
    """Shared stretched 3D free-surface grid, Kelvin preconditioner, and VLM reference lattice for `@grad` foiling co-design."""
    x_w, y_w, sig_w = _make_face_aligned_wigley_grid(0.0625, 0.050, 9)
    Nx, Ny, Nz = len(x_w), len(y_w), len(sig_w)
    N, NF = Nx * Ny * Nz, Nx * Ny
    U = fn * math.sqrt(GRAV * 2.0)
    nu_w = relaxation_coeff(x_w, y_w, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=0.6, ymax=0.6)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        wx1, wx4, wy1, wy4, wsig, A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_for_shift3d(
            x_w, y_w, sig_w, h_w, nu_w, U, upwind=1.0, grav=GRAV,
        )
    gc_w = pack_hwg_grid_cells(x_w, y_w, sig_w, h_w, eps_scale=0.25)
    fc_w = pack_hwg_fs_cells(x_w, y_w, sW, nu_w, wx1, wx4, wy1, wy4)
    foil_ref, foil_topo = build_foil_ref_lattice(nc=nc, ns=ns, cosine_span=True)
    NB = len(foil_ref)
    off_fpos = 29 * N + 24 * NF + 2 * NF + 2 + NB + Nx + 6 * NB
    return dict(
        x_w=x_w, y_w=y_w, sig_w=sig_w, Nx=Nx, Ny=Ny, Nz=Nz, N=N, NF=NF,
        h_w=h_w, fn=fn, U=U, gc_w=gc_w, fc_w=fc_w,
        wsig=wsig, A=A, k_inv=k_inv, Vy=Vy, Vyinv=Vyinv, nu_m=nu_m,
        foil_ref=foil_ref, foil_topo=foil_topo, NB=NB, off_fpos=off_fpos,
        awp_w=2.0 * 0.10 * (4.0 / 3.0),
        il_w=2.0 * 0.10 * (2.0 / 3.0 - 2.0 / 5.0),
    )


def pack_foiling_grad_arrs(
    ctx: dict,
    brick: dict,
    foil_params: tuple[float, float, float, float, float, float],
    mass_w: float,
    *,
    pool_override: np.ndarray | None = None,
    coarse_override: np.ndarray | None = None,
    half_span: float = 0.15,
    taper: float = 0.80,
    dihedral: float = 0.0,
    camber: float = 0.020,
    nu_visc_cst: float = 1.09,
    wake_len: float = 5.0,
    cg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pcg_tol: float = 1e-9,
    conv_tol: float = 1e-8,
) -> list[np.ndarray]:
    """Pack input arrays for `hw_grad_steady_2dof_foiling_drag_f64` and `hw_foiling_steady_2dof_diag_f64`."""
    x_f, z_f, alpha_r, twist_t, chord_r, tc = [float(v) for v in foil_params]
    return [
        ctx["gc_w"], ctx["fc_w"],
        np.zeros((ctx["NF"], 2), dtype=np.float64), np.array([0.0, 0.0]), np.zeros(ctx["NB"], dtype=np.float64), ctx["x_w"],
        ctx["foil_ref"], ctx["foil_topo"],
        np.array([x_f, 0.0, z_f], dtype=np.float64),
        np.array([alpha_r, twist_t, dihedral], dtype=np.float64),
        np.array([chord_r, taper * chord_r, half_span], dtype=np.float64),
        np.array([camber, tc], dtype=np.float64),
        np.array([nu_visc_cst]), np.array([wake_len]),
        np.array(ctx["wsig"]), ctx["A"].ravel(), ctx["k_inv"].ravel(), ctx["Vy"].ravel(), ctx["Vyinv"].ravel(), ctx["nu_m"],
        np.array([ctx["h_w"]]), np.array([RHO]), np.array([GRAV]), np.array([ctx["U"]]),
        np.array([1.0]), np.array([0.60]),
        np.array([mass_w]), np.array([ctx["awp_w"]]), np.array([ctx["il_w"]]),
        np.array([ctx["Nx"], ctx["Ny"], ctx["Nz"]]), np.array([pcg_tol]), np.array([20000]),
        np.array([conv_tol]), np.array([180]),
        np.array([0.0]), np.array([0.0]),
        brick["pool_f64"] if pool_override is None else pool_override,
        brick["slots"],
        brick["coarse_f64"] if coarse_override is None else coarse_override,
        pack_brick_meta(brick, cg),
    ]


def eval_bare_hull_wave_drag(
    runner_bare: KernelRunner,
    ctx: dict,
    brick: dict,
    mass_w: float,
    cg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> float:
    """Evaluate bare un-foiled 2-DOF steady wave drag reference via `hw_grad_steady_2dof_wave_drag_f64`."""
    Nx, Ny, Nz, N, NF = ctx["Nx"], ctx["Ny"], ctx["Nz"], ctx["N"], ctx["NF"]
    bare_arrs = [
        ctx["gc_w"], ctx["fc_w"], np.zeros((NF, 2), dtype=np.float64), np.array([0.0, 0.0]), ctx["x_w"],
        np.array(ctx["wsig"]), ctx["A"].ravel(), ctx["k_inv"].ravel(), ctx["Vy"].ravel(), ctx["Vyinv"].ravel(), ctx["nu_m"],
        np.array([ctx["h_w"]]), np.array([RHO]), np.array([GRAV]), np.array([ctx["U"]]),
        np.array([1.0]), np.array([0.65]),
        np.array([mass_w]), np.array([ctx["awp_w"]]), np.array([ctx["il_w"]]),
        np.array([Nx, Ny, Nz]), np.array([1e-9]), np.array([20000]),
        np.array([1e-8]), np.array([90]),
        np.array([0.0]), np.array([0.0]),
        brick["pool_f64"], brick["slots"], brick["coarse_f64"], pack_brick_meta(brick, cg),
    ]
    bare_dims = dict(
        N=N, NX=Nx, NY=Ny, NF=NF, NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
        P=len(brick["pool_f64"]), S=len(brick["slots"]), C=len(brick["coarse_f64"]),
    )
    out, _, _, flt = runner_bare.run("hw_grad_steady_2dof_wave_drag_f64", bare_arrs, bare_dims)
    assert flt == 0
    return float(out[0])


def run_forward_metal_foiling_crosscheck(
    lam_bin: str,
    build_dir: str,
    prepare_design_fn,
    p_base: np.ndarray,
    p_opt: np.ndarray,
    U: float,
    mass: float,
    awp: float,
    il: float,
    *,
    half_span: float,
    taper: float = 0.80,
    nu_visc: float = 1.09e-6,
    header_title: str = "STEP 3: INDEPENDENT FORWARD M6 METAL SURFACE WLS + M7 VLM CROSS-CHECK",
    header_width: int = 78,
    tmp_prefix: str = "opt_foiling_vlm_",
    mirror_port_y: bool = False,
    check_convergence: bool = False,
) -> dict:
    """Shared independent forward M6 `MetalSurfaceSteadySolver` + M7 `VlmKernelLib` 2-DOF cross-check.

    `prepare_design_fn(p_vec)` returns `(br, tris, x_f, chord_r, tc, make_foil_fn)` where
    `make_foil_fn(z_off, pitch)` returns `(wp, te_idx, s_ref, x_qc_hw, z_world)`.
    """
    def foil_profile_cd0(re_c: float, t_over_c: float, cl_local: float = 0.0) -> float:
        cf_turb = 0.074 / (max(re_c, 5e4) ** 0.2)
        form_fac = 1.0 + 2.0 * t_over_c + 60.0 * (t_over_c ** 4)
        return 2.0 * cf_turb * form_fac + 0.0025 * (cl_local ** 2)

    from validate_hullwave_surface import (
        MetalSurfaceSteadySolver,
        build_metal_surface_lib,
        build_wigley_grid_face_aligned,
    )
    from hullwave_vlm_py import NP_VEC3, VlmKernelLib, make_long_steady_wake

    print("\n" + "=" * header_width)
    print(header_title)
    print("=" * header_width)
    metal_lib = build_metal_surface_lib(lam_bin, build_dir)
    x_m, y_m, sig_m, h_m = build_wigley_grid_face_aligned(0.04)
    nu_m = relaxation_coeff(x_m, y_m, nu_max=4.0, xmin=1.2, xmax=1.2, ymin=1.2, ymax=1.2)

    def eval_forward(label: str, p_vec: np.ndarray, vlm_lib: VlmKernelLib) -> dict:
        br, tris, x_f, chord_r, tc, make_foil_fn = prepare_design_fn(p_vec)
        sol = MetalSurfaceSteadySolver(
            metal_lib, x_m, y_m, sig_m, h_m, nu_m, br, tris,
            U=U, xG0=(0.0, 0.0, 0.0), pivot=(0.0, 0.0, 0.0), use_surface_forces=True,
        )
        try:
            NF = sol.NF
            L_th = math.sqrt(il / awp)
            rho_g = RHO * GRAV
            z_0 = np.zeros(NF, dtype=np.float64)
            dz, dth = 0.002, 0.002
            _, _, _, _, f_zp = sol.eval_and_precond(z_0, z_0, z_off=+dz, pitch_rad=0.0, do_forces=True, do_precond=False)
            _, _, _, _, f_zm = sol.eval_and_precond(z_0, z_0, z_off=-dz, pitch_rad=0.0, do_forces=True, do_precond=False)
            _, _, _, _, f_tp = sol.eval_and_precond(z_0, z_0, z_off=0.0, pitch_rad=+dth, do_forces=True, do_precond=False)
            _, _, _, _, f_tm = sol.eval_and_precond(z_0, z_0, z_off=0.0, pitch_rad=-dth, do_forces=True, do_precond=False)
            C_mat = np.array([
                [-(f_zp[2] - f_zm[2]) / (2 * dz), -(f_tp[2] - f_tm[2]) / (2 * dth)],
                [-(f_zp[4] - f_zm[4]) / (2 * dz), -(f_tp[4] - f_tm[4]) / (2 * dth)],
            ], dtype=np.float64)
            c_mean = 0.5 * (1.0 + taper) * chord_r
            span = 2.0 * half_span
            q_est = 0.5 * RHO * U * U * (span * c_mean)
            C_mat[0, 1] += q_est * 3.5
            C_mat[1, 1] += q_est * 3.5 * abs(x_f)
            Dr = np.array([1.0 / (rho_g * math.sqrt(awp)), 1.0 / (rho_g * math.sqrt(il))], dtype=np.float64)
            Du = np.array([1.0, L_th], dtype=np.float64)
            C_inv = np.linalg.inv(-(Dr[:, None] * C_mat / Du[None, :]))
            sol.reset_warm()

            weights = np.concatenate([sol.sW.ravel(), sol.sW.ravel(), np.full(2, math.sqrt(awp))])
            u = np.zeros(2 * NF + 2, dtype=np.float64)
            k_wave = GRAV / (U * U)
            last_parts: dict[str, float] = {}

            def eval_step(u_vec: np.ndarray, freeze_mask: bool):
                eta = u_vec[:NF]
                phiS = u_vec[NF : 2 * NF] * U
                z_off = float(u_vec[2 * NF])
                pitch = float(u_vec[2 * NF + 1] / L_th)
                re, rp, de, dp, frc = sol.eval_and_precond(
                    eta, phiS, z_off=z_off, pitch_rad=pitch,
                    do_forces=True, do_precond=True, freeze_wp_mask=freeze_mask,
                )
                rw_h = -float(frc[0])
                wp, te_idx, s_ref, x_qc_hw, z_world = make_foil_fn(z_off, pitch)
                nb = len(wp)
                wake = make_long_steady_wake(wp, te_idx, length=30.0 * c_mean)
                eta_2d = eta.reshape(sol.Nx, sol.Ny)
                u_ext = np.zeros(nb, dtype=NP_VEC3)
                eta_s = []
                for pi in range(nb):
                    xp_hw = x_qc_hw - float(wp[pi]["xc"]["x"])
                    yp = float(wp[pi]["xc"]["y"])
                    if mirror_port_y:
                        yp = abs(yp)
                    zp = float(wp[pi]["xc"]["z"])
                    ix_p = int(np.clip(np.searchsorted(x_m, xp_hw) - 1, 1, len(x_m) - 3))
                    iy_p = int(np.clip(np.searchsorted(y_m, yp) - 1, 0, len(y_m) - 2))
                    ty = np.clip((yp - y_m[iy_p]) / max(y_m[iy_p + 1] - y_m[iy_p], 1e-12), 0.0, 1.0)
                    e_xm = (1.0 - ty) * eta_2d[ix_p - 1, iy_p] + ty * eta_2d[ix_p - 1, iy_p + 1]
                    e_x0 = (1.0 - ty) * eta_2d[ix_p, iy_p] + ty * eta_2d[ix_p, iy_p + 1]
                    e_xp = (1.0 - ty) * eta_2d[ix_p + 1, iy_p] + ty * eta_2d[ix_p + 1, iy_p + 1]
                    deta_dx = (e_xp - e_xm) / max(x_m[ix_p + 1] - x_m[ix_p - 1], 1e-9)
                    att = math.exp(k_wave * min(0.0, zp - e_x0))
                    u_ext[pi]["x"] = U * (1.0 - float(np.clip(k_wave * e_x0 * att, -0.20, 0.20)))
                    u_ext[pi]["y"] = 0.0
                    u_ext[pi]["z"] = float(np.clip(-U * deta_dx * att, -0.25 * U, 0.25 * U))
                    eta_s.append(e_x0)
                z_img = float(np.mean(eta_s))
                if z_world > z_img - 0.35 * c_mean:
                    z_img = z_world + 0.35 * c_mean
                z3 = (0.0, 0.0, 0.0)
                gam = np.zeros(nb, dtype=np.float64)
                for _ in range(10):
                    gn = vlm_lib.solve_gamma(wp, wake, u_ext, z3, z3, z3, image_mode=1, z_img=z_img)
                    wake["gamma"] = gn[te_idx]
                    if np.max(np.abs(gn - gam)) < 1e-10:
                        gam = gn
                        break
                    gam = gn
                _, _, f_circ, _ = vlm_lib.forces(wp, gam, np.zeros(nb), wake, u_ext, z3, z3, z3, RHO, image_mode=1, z_img=z_img)
                q_s = 0.5 * RHO * U * U * s_ref
                cl_f = float(f_circ[2]) / max(q_s, 1e-12)
                d0_f = q_s * foil_profile_cd0(U * c_mean / nu_visc, tc, cl_f)
                di_f = float(f_circ[0])
                fz_f = float(f_circ[2])
                my_f = z_world * (-(di_f + d0_f)) - x_qc_hw * fz_f

                rb = np.array([
                    (frc[2] + fz_f - mass * GRAV) / (rho_g * math.sqrt(awp)),
                    (frc[4] + my_f) / (rho_g * math.sqrt(il)),
                ], dtype=np.float64)
                r = np.concatenate([re, rp, rb])
                f = -np.concatenate([de, dp, C_inv @ rb])
                last_parts["rw_h"] = rw_h
                last_parts["di_f"] = di_f
                last_parts["d0_f"] = d0_f
                last_parts["fz_h"] = float(frc[2])
                last_parts["fz_f"] = fz_f
                last_parts["z_mm"] = z_off * 1e3
                last_parts["trim_deg"] = math.degrees(pitch)
                return r, f

            r, f = eval_step(u, freeze_mask=False)
            rms0 = float(np.linalg.norm(r)) / math.sqrt(sol.area)
            best = (rms0, u.copy(), 0)
            X_h, F_h = [], []
            xp, fp = u.copy(), f.copy()
            beta = 0.60
            fresh = True
            n_iters = 0
            for it_a in range(1, 27):
                n_iters = it_a
                if fresh:
                    un = u + beta * f
                    fresh = False
                else:
                    X_h.append(u - xp); F_h.append(f - fp)
                    if len(X_h) > 7:
                        X_h.pop(0); F_h.pop(0)
                    m = len(X_h)
                    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                        Fm = np.column_stack(F_h) * weights[:, None]
                        fw = f * weights
                        Gm = Fm.T @ Fm
                        Gm[np.arange(m), np.arange(m)] += 1e-10 * max(float(np.trace(Gm)) / m, 1e-30)
                        gam_a = np.linalg.solve(Gm, Fm.T @ fw)
                        un = u + beta * f - (np.column_stack(X_h) + beta * np.column_stack(F_h)) @ gam_a
                xp, fp = u.copy(), f.copy()
                u = un
                r, f = eval_step(u, freeze_mask=True)
                rms = float(np.linalg.norm(r)) / math.sqrt(sol.area)
                if rms < best[0]:
                    best = (rms, u.copy(), it_a)
                if rms <= 3e-5 or rms <= 3e-3 * rms0:
                    break
            if check_convergence:
                assert best[0] <= 5e-4 or best[0] <= 2e-2 * rms0, (
                    f"Gate 4 forward M6+M7 Anderson failed to converge for {label}: "
                    f"rms_final={best[0]:.3e} (rms_init={rms0:.3e}, iters={n_iters})"
                )
            eval_step(best[1], freeze_mask=True)
            rt = last_parts["rw_h"] + last_parts["di_f"] + last_parts["d0_f"]
            extra = f" | rms={best[0]:.2e} ({n_iters}it)" if check_convergence else ""
            print(
                f"  [{label:10s}] R_tot = {rt:6.3f} N "
                f"(Rw_hull={last_parts['rw_h']:6.3f}, Di_foil={last_parts['di_f']:+6.3f}, D0_foil={last_parts['d0_f']:5.3f}) | "
                f"Fz_h={last_parts['fz_h']:6.2f}N, Fz_f={last_parts['fz_f']:+6.2f}N | "
                f"sink={last_parts['z_mm']:+5.2f}mm, trim={last_parts['trim_deg']:+6.3f}deg{extra}"
            )
            res = {"R_total_N": rt, **last_parts}
            if check_convergence:
                res.update({"anderson_iters": int(n_iters), "rms_init": float(rms0), "rms_final": float(best[0])})
            return res
        finally:
            sol.close()

    with tempfile.TemporaryDirectory(prefix=tmp_prefix) as td:
        vlm_lib = VlmKernelLib(lam_bin, td)
        res_base = eval_forward("Baseline", p_base, vlm_lib)
        res_opt = eval_forward("Optimized", p_opt, vlm_lib)

    pct_fwd = (res_opt["R_total_N"] - res_base["R_total_N"]) / max(abs(res_base["R_total_N"]), 1e-12) * 100.0
    print(
        f"  -> Independent Forward Metal M6+M7 Confirmation: "
        f"R_tot = {res_base['R_total_N']:.3f} -> {res_opt['R_total_N']:.3f} N ({pct_fwd:+.2f}%)"
    )
    assert res_opt["R_total_N"] < 0.88 * res_base["R_total_N"], (
        f"Expected independent forward Metal M6+M7 drag reduction > 12%, got {pct_fwd:+.2f}%"
    )
    return {"baseline": res_base, "optimized": res_opt, "reduction_pct": -pct_fwd}


def run_forward_metal_crosscheck(
    lam_bin: str,
    build_dir: str,
    brick_base: dict,
    b0_p: np.ndarray,
    b1_p: np.ndarray,
    b0_c: np.ndarray,
    b1_c: np.ndarray,
    p_init: np.ndarray,
    p_opt: np.ndarray,
    U: float,
    mass: float,
    awp: float,
    il: float,
    half_span: float,
    camber: float,
    nu_visc: float,
) -> dict:
    """Independently cross-checks baseline `p_init` vs `@grad`-optimized `p_opt` in forward
    M6 `MetalSurfaceSteadySolver` (3-pt Gauss harmonic WLS) + M7 `VlmKernelLib` (`hullwave_vlm.lay`)."""
    from hullwave_vlm_py import make_foil_mesh

    def _prepare(p_vec: np.ndarray):
        c_prism, c_lcb, x_f, z_f, alpha_r, twist_t, chord_r, tc = [float(v) for v in p_vec]
        br = dict(brick_base)
        br["pool_f64"] = brick_base["pool_f64"] + c_prism * b0_p + c_lcb * b1_p
        br["coarse_f64"] = brick_base["coarse_f64"] + c_prism * b0_c + c_lcb * b1_c
        br["pool_f32"] = br["pool_f64"].astype(np.float32)
        br["coarse_f32"] = br["coarse_f64"].astype(np.float32)
        tris = build_morphed_wigley_tris(c_prism, c_lcb)
        c_mean = 0.90 * chord_r
        span = 2.0 * half_span

        def _make_foil(z_off: float, pitch: float):
            z_world = z_off + z_f - x_f * math.sin(pitch)
            alpha_eff = (alpha_r + 0.5 * twist_t) - pitch
            wp, te_idx, s_ref = make_foil_mesh(
                chord=c_mean, span=span, nc=4, ns=14,
                z0=z_world, alpha_rad=alpha_eff, camber=camber, cosine_span=True,
            )
            return wp, te_idx, s_ref, x_f, z_world

        return br, tris, x_f, chord_r, tc, _make_foil

    return run_forward_metal_foiling_crosscheck(
        lam_bin, build_dir, _prepare, p_init, p_opt,
        U=U, mass=mass, awp=awp, il=il,
        half_span=half_span, taper=0.80, nu_visc=nu_visc,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maxiter", type=int, default=14, help="Maximum L-BFGS-B iterations")
    ap.add_argument("--build-dir", default="/tmp/hw_surface_metal_build")
    ap.add_argument("--no-metal-check", action="store_true", help="Skip forward Metal GPU cross-check")
    ap.add_argument("--only-metal-from-json", default=None, help="Run only Step 3 Metal GPU check from saved JSON")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    foiling_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad_foiling.lay")
    grad_2dof_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad_2dof.lay")

    if args.only_metal_from_json:
        with open(args.only_metal_from_json, encoding="utf-8") as f:
            saved = json.load(f)
        brick_w = bake_wigley_brick()
        b0_p, b1_p, b0_c, b1_c = build_sdf_basis_arrays(brick_w)
        names = ["c_prism", "c_lcb", "x_f", "z_f", "alpha_root", "twist_tip", "chord_root", "t_over_c"]
        p_init = np.array([saved["p_baseline"][k] for k in names], dtype=np.float64)
        p_opt = np.array([saved["p_optimized"][k] for k in names], dtype=np.float64)
        awp_w = 2.0 * 0.10 * (4.0 / 3.0)
        il_w = 2.0 * 0.10 * (2.0 / 3.0 - 2.0 / 5.0)
        metal_summary = run_forward_metal_crosscheck(
            lam_bin, args.build_dir, brick_w, b0_p, b1_p, b0_c, b1_c,
            p_init, p_opt, U=float(saved["U_m_s"]), mass=float(saved["mass_kg"]), awp=awp_w, il=il_w,
            half_span=0.15, camber=0.020, nu_visc=1.09e-6,
        )
        saved["forward_metal_crosscheck"] = metal_summary
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(saved, f, indent=2)
        print("\nFORWARD METAL M6 + M7 CROSS-CHECK PASSED!")
        return 0

    print("=" * 78)
    print("DIFFERENTIABLE 2-DOF HULL + POTENTIAL-SPLIT VLM HYDROFOIL CO-DESIGN (@GRAD)")
    print("=" * 78)

    # 1. Setup 2.0 m Wigley hull SDFBrick + face-aligned 3D stretched tank + 2x6 = 12-panel stern Hull Vane
    brick_w = bake_wigley_brick()
    b0_p, b1_p, b0_c, b1_c = build_sdf_basis_arrays(brick_w)
    p0_base = brick_w["pool_f64"].copy()
    c0_base = brick_w["coarse_f64"].copy()
    P_len, C_len = len(p0_base), len(c0_base)

    ctx = setup_foiling_grad_problem(fn=0.32, h_w=0.80, nc=2, ns=6)
    Nx, Ny, Nz, N, NF, NB = ctx["Nx"], ctx["Ny"], ctx["Nz"], ctx["N"], ctx["NF"], ctx["NB"]
    fn, U = ctx["fn"], ctx["U"]
    awp_w, il_w = ctx["awp_w"], ctx["il_w"]
    vol_w = awp_w * 0.125 * (2.0 / 3.0)
    mass_w = RHO * vol_w

    half_span = 0.15  # Stern Hull Vane span = 0.30 m (AR ~ 3.5..6.5)
    camber = 0.020
    taper = 0.80
    nu_visc = 1.09e-6

    print(
        f"  Grid: {Nx}x{Ny}x{Nz} = {N:,} cells (NF={NF}), Fn={fn:.2f} (U={U:.3f} m/s), "
        f"M={mass_w:.3f} kg, VLM panels NB={NB} (2x6)"
    )

    with tempfile.TemporaryDirectory(prefix="opt_foiling_ad_") as wd:
        runner = KernelRunner(lam_bin, foiling_lay, os.path.join(wd, "foil_c"), dtype="f64", backend="c")
        runner_bare = KernelRunner(lam_bin, grad_2dof_lay, os.path.join(wd, "bare_c"), dtype="f64", backend="c")

        # Bare un-foiled 2-DOF Wigley hull wave drag reference at identical displacement & speed
        r_bare = eval_bare_hull_wave_drag(runner_bare, ctx, brick_w, mass_w)
        print(f"  Bare un-foiled 2-DOF Wigley wave drag reference at Fn={fn:.2f}: R_w,bare = {r_bare:.4f} N")

        steady_dims = dict(
            N=N, NX=Nx, NY=Ny, NF=NF,
            NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
            NB=NB, P=P_len, S=len(brick_w["slots"]), C=C_len,
        )
        off_fpos = ctx["off_fpos"]
        expected_vjp_len = (
            off_fpos + 11 + 2 + 5 + (Nx * Nx) + (Ny * Nx * Nx) + 2 * (Ny * Ny) + Ny + 13 + P_len + C_len + 13 + 11
        )

        def pack_design(p_vec: np.ndarray, pcg_tol: float = 1e-9, conv_tol: float = 1e-8):
            c_prism, c_lcb = float(p_vec[0]), float(p_vec[1])
            return pack_foiling_grad_arrs(
                ctx, brick_w, tuple(float(v) for v in p_vec[2:]), mass_w,
                pool_override=p0_base + c_prism * b0_p + c_lcb * b1_p,
                coarse_override=c0_base + c_prism * b0_c + c_lcb * b1_c,
                half_span=half_span, taper=taper, camber=camber,
                pcg_tol=pcg_tol, conv_tol=conv_tol,
            )

        def eval_primal(p_vec: np.ndarray, pcg_tol: float = 1e-9, conv_tol: float = 1e-8) -> float:
            arrs = pack_design(p_vec, pcg_tol=pcg_tol, conv_tol=conv_tol)
            out, _, _, flt = runner.run("hw_grad_steady_2dof_foiling_drag_f64", arrs, steady_dims)
            assert flt == 0, f"Primal faulted flt=0x{flt:x} at p={p_vec}"
            return float(out[0])

        def eval_diag(p_vec: np.ndarray, pcg_tol: float = 1e-9, conv_tol: float = 1e-8) -> np.ndarray:
            arrs = pack_design(p_vec, pcg_tol=pcg_tol, conv_tol=conv_tol)
            out, _, _, flt = runner.run("hw_foiling_steady_2dof_diag_f64", arrs, steady_dims)
            assert flt == 0, f"Diag faulted flt=0x{flt:x} at p={p_vec}"
            return out

        def eval_val_and_grad(p_vec: np.ndarray, pcg_tol: float = 1e-10, conv_tol: float = 1e-9) -> tuple[float, np.ndarray, float, float]:
            arrs = pack_design(p_vec, pcg_tol=pcg_tol, conv_tol=conv_tol)
            j_out, p_ms, _, flt_p = runner.run("hw_grad_steady_2dof_foiling_drag_f64", arrs, steady_dims)
            v_out, v_ms, _, flt_v = runner.run("hw_grad_steady_2dof_foiling_drag_f64.vjp", arrs + [np.array([1.0])], steady_dims)
            assert flt_p == 0 and flt_v == 0, f"Faulted primal=0x{flt_p:x} vjp=0x{flt_v:x}"
            assert len(v_out) == expected_vjp_len, f"Unexpected VJP length {len(v_out)} != {expected_vjp_len}"

            d_fpos = v_out[off_fpos:off_fpos + 3]
            d_fang = v_out[off_fpos + 3:off_fpos + 6]
            d_fgeom = v_out[off_fpos + 6:off_fpos + 9]
            d_fsec = v_out[off_fpos + 9:off_fpos + 11]
            d_coarse = v_out[-(11 + 13 + C_len):-(11 + 13)]
            d_pool = v_out[-(11 + 13 + C_len + P_len):-(11 + 13 + C_len)]

            g_prism = float(np.dot(d_pool, b0_p) + np.dot(d_coarse, b0_c))
            g_lcb = float(np.dot(d_pool, b1_p) + np.dot(d_coarse, b1_c))
            g_xf = float(d_fpos[0])
            g_zf = float(d_fpos[2])
            g_alpha = float(d_fang[0])
            g_twist = float(d_fang[1])
            g_chord = float(d_fgeom[0] + taper * d_fgeom[1])
            g_tc = float(d_fsec[1])
            grad = np.array([g_prism, g_lcb, g_xf, g_zf, g_alpha, g_twist, g_chord, g_tc], dtype=np.float64)
            return float(j_out[0]), grad, p_ms, v_ms

        # Initial baseline: un-tuned stern hydrofoil aft of stern post x = -1.00 m
        # (high AoA +5.2 deg, thick 15.5% section, chord 0.100 m)
        names = ["c_prism", "c_lcb", "x_f", "z_f", "alpha_root", "twist_tip", "chord_root", "t_over_c"]
        p0 = np.array([
            0.000,                  # c_prism [m]
            0.000,                  # c_lcb [m]
            -1.08,                  # x_f [m] (strictly aft of Wigley stern x = -1.00 m)
            -0.14,                  # z_f [m]
            math.radians(5.2),      # alpha_root [rad]
            math.radians(1.2),      # twist_tip [rad]
            0.100,                  # chord_root [m]
            0.155,                  # t_over_c [-]
        ], dtype=np.float64)
        bounds = [
            (-0.022, +0.022),                       # c_prism [m]
            (-0.022, +0.022),                       # c_lcb [m]
            (-1.28, -1.03),                         # x_f [m] (strictly aft of stern post x = -1.00 m)
            (-0.22, -0.09),                         # z_f [m]
            (math.radians(-2.5), math.radians(6.0)),# alpha_root [rad]
            (math.radians(-3.5), math.radians(2.5)),# twist_tip [rad]
            (0.048, 0.105),                         # chord_root [m]
            (0.085, 0.160),                         # t_over_c [-] (structural thickness floor 8.5%)
        ]

        # ---------------------------------------------------------------------
        # STEP 1: Verify exact `.vjp` AD parity against central FD on all 8 co-design variables!
        # ---------------------------------------------------------------------
        print("\n" + "-" * 78)
        print("STEP 1: CENTRAL-FD vs REVERSE-MODE `.vjp` PARITY ACROSS HULL + FOIL PARAMETERS")
        print("-" * 78)
        val0_fd, g_ad0, p0_ms, v0_ms = eval_val_and_grad(p0, pcg_tol=1e-11, conv_tol=1e-10)
        print(f"  Baseline J = {val0_fd:.6f} N | Primal = {p0_ms:.1f} ms | VJP = {v0_ms:.1f} ms ({v0_ms / max(p0_ms, 1e-9):.2f}x)")
        eps_fd = 1e-5
        max_rel_fd = 0.0
        fd_table = []
        for k, nm in enumerate(names):
            pp = p0.copy(); pp[k] += eps_fd
            pm = p0.copy(); pm[k] -= eps_fd
            vp = eval_primal(pp, pcg_tol=1e-11, conv_tol=1e-10)
            vm = eval_primal(pm, pcg_tol=1e-11, conv_tol=1e-10)
            g_fd = (vp - vm) / (2.0 * eps_fd)
            rel = abs(g_ad0[k] - g_fd) / max(abs(g_fd), abs(g_ad0[k]), 1e-8)
            max_rel_fd = max(max_rel_fd, rel)
            print(f"  dJ/d({nm:10s}): AD = {g_ad0[k]:+13.6e} | FD = {g_fd:+13.6e} | rel_err = {rel:.2e}")
            fd_table.append({"param": nm, "grad_ad": float(g_ad0[k]), "grad_fd": float(g_fd), "rel_err": float(rel)})
        assert max_rel_fd < 1e-4, f"Co-design VJP vs central-FD max_rel {max_rel_fd:.2e} exceeds 1e-4 gate!"
        print(f"  -> PASS 8-parameter Hull+Foil 2-DOF `.vjp` parity: max_rel = {max_rel_fd:.2e} (< 1e-4)")

        # ---------------------------------------------------------------------
        # STEP 2: L-BFGS-B Joint Hull `SDFBrick` + Stern Hydrofoil Co-Optimization
        # ---------------------------------------------------------------------
        print("\n" + "-" * 78)
        print("STEP 2: L-BFGS-B JOINT HULL + STERN HYDROFOIL 2-DOF CO-OPTIMIZATION")
        print("-" * 78)
        diag0 = eval_diag(p0)
        history = []

        # Scale variables to O(1) for crisp L-BFGS-B Hessian conditioning across mm hull morphs & rad foil angles
        scales = np.array([0.015, 0.015, 0.15, 0.06, 0.05, 0.05, 0.04, 0.04], dtype=np.float64)
        x0_s = p0 / scales
        bounds_s = [(lo / s, hi / s) for (lo, hi), s in zip(bounds, scales)]

        t_opt0 = time.perf_counter()

        def obj_scaled(x_s: np.ndarray) -> tuple[float, np.ndarray]:
            p_cur = x_s * scales
            val, grad_p, _, _ = eval_val_and_grad(p_cur, pcg_tol=1e-9, conv_tol=1e-8)
            return val, grad_p * scales

        def cb_scaled(x_s: np.ndarray):
            p_cur = x_s * scales
            d = eval_diag(p_cur)
            it = len(history) + 1
            history.append({
                "iter": it,
                "R_total_N": float(d[0]),
                "R_wave_hull_N": float(d[1]),
                "D_circ_foil_N": float(d[2]),
                "D_prof_foil_N": float(d[3]),
                "Fz_hull_N": float(d[4]),
                "Fz_foil_N": float(d[5]),
                "sink_mm": float(d[6] * 1e3),
                "trim_deg": float(math.degrees(d[7])),
                "params": [float(v) for v in p_cur],
            })
            print(
                f"  Iter {it:2d}: R_tot = {d[0]:6.4f} N "
                f"(Rw={d[1]:6.4f}, Di={d[2]:+7.4f}, D0={d[3]:6.4f}) | "
                f"Fz_f={d[5]:+6.2f}N, z={d[6]*1e3:+5.2f}mm, tr={math.degrees(d[7]):+6.3f}d | "
                f"c=({p_cur[0]*1e3:+5.1f},{p_cur[1]*1e3:+5.1f})mm, xf={p_cur[2]:+.3f}, zf={p_cur[3]:+.3f}, "
                f"aoa={math.degrees(p_cur[4]):+.2f}d, ch={p_cur[6]:.3f}, tc={p_cur[7]:.3f}"
            )

        print(
            f"  Iter  0: R_tot = {diag0[0]:6.4f} N "
            f"(Rw={diag0[1]:6.4f}, Di={diag0[2]:+7.4f}, D0={diag0[3]:6.4f}) | "
            f"Fz_f={diag0[5]:+6.2f}N, z={diag0[6]*1e3:+5.2f}mm, tr={math.degrees(diag0[7]):+6.3f}d | "
            f"c=({p0[0]*1e3:+5.1f},{p0[1]*1e3:+5.1f})mm, xf={p0[2]:+.3f}, zf={p0[3]:+.3f}, "
            f"aoa={math.degrees(p0[4]):+.2f}d, ch={p0[6]:.3f}, tc={p0[7]:.3f}"
        )

        res = lbfgs_box_minimize(
            obj_scaled,
            x0_s,
            bounds=bounds_s,
            callback=cb_scaled,
            maxiter=args.maxiter,
            gtol=1e-6,
        )
        opt_wall_s = time.perf_counter() - t_opt0
        p_opt = res.x * scales
        diag_opt = eval_diag(p_opt)

        r0_tot = float(diag0[0])
        r_opt_tot = float(diag_opt[0])
        red_vs_base_pct = (r0_tot - r_opt_tot) / max(abs(r0_tot), 1e-12) * 100.0
        red_vs_bare_pct = (r_bare - r_opt_tot) / max(abs(r_bare), 1e-12) * 100.0

        print("\n  Co-Design Summary (@grad 2-DOF Hull + Potential-Split VLM Equilibrium):")
        print(f"    Bare Un-Foiled Wigley Hull : R_w     = {r_bare:7.4f} N")
        print(f"    Baseline Hull + Foil (It 0): R_total = {r0_tot:7.4f} N (Rw={diag0[1]:.4f}, Di={diag0[2]:+.4f}, D0={diag0[3]:.4f})")
        print(f"    Optimized Hull + Foil      : R_total = {r_opt_tot:7.4f} N (Rw={diag_opt[1]:.4f}, Di={diag_opt[2]:+.4f}, D0={diag_opt[3]:.4f})")
        print(
            f"    Total Resistance Reduction : -{red_vs_base_pct:.2f}% vs baseline foil-craft "
            f"(-{red_vs_bare_pct:.2f}% vs bare hull) in {res.nit} L-BFGS-B iters ({opt_wall_s:.1f}s)"
        )
        assert red_vs_base_pct >= 15.0, (
            f"Expected >= 15-25% total drag reduction from @grad co-design, got {red_vs_base_pct:.2f}%"
        )

    metal_summary = None
    if not args.no_metal_check:
        metal_summary = run_forward_metal_crosscheck(
            lam_bin, args.build_dir, brick_w, b0_p, b1_p, b0_c, b1_c,
            p0, p_opt, U=U, mass=mass_w, awp=awp_w, il=il_w,
            half_span=half_span, camber=camber, nu_visc=nu_visc,
        )

    out_summary = {
        "Fn": fn,
        "U_m_s": U,
        "mass_kg": mass_w,
        "R_bare_hull_N": r_bare,
        "R_baseline_N": r0_tot,
        "R_optimized_N": r_opt_tot,
        "reduction_vs_baseline_pct": red_vs_base_pct,
        "reduction_vs_bare_hull_pct": red_vs_bare_pct,
        "fd_max_rel_err": max_rel_fd,
        "fd_checks": fd_table,
        "p_baseline": dict(zip(names, [float(v) for v in p0])),
        "p_optimized": dict(zip(names, [float(v) for v in p_opt])),
        "history": history,
        "forward_metal_crosscheck": metal_summary,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out_summary, f, indent=2)
        print(f"\nWrote {args.json_out}")

    print("\nALL @GRAD HULL + HYDROFOIL CO-DESIGN GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
