"""Shared grid & kernel-argument helpers for `lam_hullwave/hullwave_grad_2dof.lay` callers."""
from __future__ import annotations

import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from validate_hullwave_m1 import pack_brick_meta, sigma_nodes_stretched
from validate_hullwave_rk4 import GRAV, RHO


def make_steady_2dof_args(
    grid_cells, fs_cells, x, wsig, A, k_inv, Vy, Vyinv, nu_m,
    h, u_frame, upwind, beta_mix, mass, awp, il, dims, pcg_tol, pcg_max_it, conv_tol, conv_max_it,
    w_z, w_th, brick, cg, att0=(0.0, 0.0),
):
    Nx, Ny, Nz = dims
    N, NF = Nx * Ny * Nz, Nx * Ny
    b_pool, b_slots, b_coarse = brick["pool_f64"], brick["slots"], brick["coarse_f64"]
    b_meta = pack_brick_meta(brick, cg)
    arrs = [
        grid_cells, fs_cells, np.zeros((NF, 2), dtype=np.float64),
        np.array([float(att0[0]), float(att0[1])], dtype=np.float64), x,
        np.array(wsig), A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
        np.array([h]), np.array([RHO]), np.array([GRAV]), np.array([u_frame]),
        np.array([upwind]), np.array([beta_mix]),
        np.array([mass]), np.array([awp]), np.array([il]),
        np.array([Nx, Ny, Nz]), np.array([pcg_tol]), np.array([pcg_max_it]),
        np.array([conv_tol]), np.array([conv_max_it]),
        np.array([w_z]), np.array([w_th]),
        b_pool, b_slots, b_coarse, b_meta,
    ]
    dim_map = dict(
        N=N, NX=Nx, NY=Ny, NF=NF,
        NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx,
        P=len(b_pool), S=len(b_slots), C=len(b_coarse),
    )
    return arrs, dim_map


def _make_face_aligned_wigley_grid(dx_c: float, dy_c: float, nz_m1: int):
    n_x_half = int(math.ceil(1.2 / dx_c))
    x_pos = (0.5 + np.arange(n_x_half, dtype=np.float64)) * dx_c
    xc_core = np.concatenate([-x_pos[::-1], x_pos])
    left, cur, step = [], float(xc_core[0]), dx_c * 1.12
    while cur - step > -3.6 + 0.5 * step:
        cur -= step
        left.append(cur)
        step *= 1.12
    left.append(-3.6)
    left.reverse()
    right, cur, step = [], float(xc_core[-1]), dx_c * 1.12
    while cur + step < 2.6 - 0.5 * step:
        cur += step
        right.append(cur)
        step *= 1.12
    right.append(2.6)
    x_c = np.concatenate([left, xc_core, right])

    y_pos = [0.5 * dy_c]
    while y_pos[-1] + dy_c <= 0.25:
        y_pos.append(y_pos[-1] + dy_c)
    step = dy_c * 1.18
    while y_pos[-1] + step < 1.8 - 0.5 * step:
        y_pos.append(y_pos[-1] + step)
        step *= 1.18
    y_pos.append(1.8)
    y_c = np.concatenate([-np.array(y_pos[::-1]), np.array(y_pos)])
    sig_c = sigma_nodes_stretched(nz_m1, 1.15)
    return x_c, y_c, sig_c
