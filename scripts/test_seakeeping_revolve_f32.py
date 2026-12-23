#!/usr/bin/env python3
"""
Focused regression test for PR #80:
  1. Verifies `sk_evolve_two_level_fsi_f64.vjp` with `steps = 16 > 12` (forcing Revolve
     offline checkpoint recomputation, since `Solver.evolve(..., steps, 12)` has 12 slots)
     matches central finite differences to `rel_err < 1e-6`.
  2. On macOS with Metal GPU, verifies `sk_evolve_two_level_fsi_f32` and `.vjp` at
     `steps = 16 > 12` agree closely with F64 (`F_x` rel diff < 1e-4, gradient cosine > 0.99999).
"""

import math
import os
import sys
import tempfile

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from lam_cli import find_lam_bin  # noqa: E402
import optimize_hull_fsi as opt  # noqa: E402


def _build_small_problem():
    nx, ny, nz = 8, 4, 4
    dx = 0.25
    dt = 0.02
    steps = 16  # > 12 Revolve checkpoint slots -> exercises offline recomputation!
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5 - 0.5 * ny) * dx
    zs = (np.arange(nz) + 0.5 - 0.5 * nz) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).astype(np.float64)

    bc_tag = np.full((nx, ny, nz), opt.BC_FLUID, dtype=np.int32)
    bc_tag[0, :, :] = opt.BC_DIRICHLET_INLET
    bc_tag[-1, :, :] = opt.BC_OPEN_OUTLET
    sponge_w = np.zeros((nx, ny, nz), dtype=np.float64)

    cg = (3.5 * dx, 0.0, 0.0)
    pivot = (0.0, 0.0, 0.0)
    quat = (1.0, 0.0, 0.0, 0.0)
    demi_off = 0.0
    eps_sdf = 1.0 * dx

    R0 = 0.30
    brick = opt.build_two_level_brick_py(
        exact_fn=lambda x, y, z: math.sqrt(x * x + y * y + z * z) - R0,
        fine_dims=(6, 4, 4),
        fine_origin=(-0.60, 0.0, -0.40),
        fine_spacing=(1.20 / 5.0, 0.40 / 3.0, 0.80 / 3.0),
        coarse_dims=(5, 4, 4),
        coarse_origin=(-1.2, 0.0, -0.8),
        coarse_spacing=(2.4 / 4.0, 0.8 / 3.0, 1.6 / 3.0),
        block_size=2,
        band=1.2,
        sym_axis=1,
        sym_value=0.0,
    )
    dense = opt.unpack_dense_fine_grid(brick["pool_f64"], brick)
    dense[:, 0, :] = dense[:, 2, :]
    pool = opt.pack_dense_fine_grid(dense, brick)
    coarse = brick["coarse_f64"].copy()

    phys = dict(
        rhoWater=1000.0, rhoAir=1.2, nu=5e-4, nuAlpha=1e-4,
        gammaBrink=300.0, uInf=1.2, gravZ=0.0, pcgMaxIt=120,
    )
    alpha0 = np.ones((nx, ny, nz), dtype=np.float64)
    vel0 = np.zeros((nx, ny, nz, 3), dtype=np.float64)
    vel0[..., 0] = 1.2
    p0 = np.zeros((nx, ny, nz), dtype=np.float64)
    return dict(
        pts=pts, bc_tag=bc_tag, sponge_w=sponge_w, alpha0=alpha0, vel0=vel0, p0=p0,
        dims=(nx, ny, nz), dx=dx, dt=dt, steps=steps, phys=phys,
        dense=dense, pool=pool, slots=brick["slots"], coarse=coarse, brick=brick,
        cg=cg, pivot=pivot, quat=quat, demi_off=demi_off, eps_sdf=eps_sdf,
    )


def main() -> int:
    lam_bin = find_lam_bin(ROOT)
    cache_dir = opt._default_cache_dir()
    prob = _build_small_problem()

    # Small 8x4x4 grid runs in <1s even at -O0; avoids a multi-minute -O3 clang pass on 667k-line VJP C in CI.
    eng_f64 = opt.SeakeepingFsiEngine(lam_bin, cache_dir, rebuild=False, opt_flag="-O0")
    fx_f64 = eng_f64.eval_primal(
        prob["pts"], prob["bc_tag"], prob["sponge_w"], prob["alpha0"], prob["vel0"], prob["p0"],
        prob["dims"], prob["dx"], prob["dt"], prob["steps"], prob["phys"],
        prob["pool"], prob["slots"], prob["coarse"], prob["brick"],
        prob["cg"], prob["pivot"], prob["quat"], prob["demi_off"], prob["eps_sdf"],
    )
    vjp_f64 = eng_f64.eval_vjp(
        prob["pts"], prob["bc_tag"], prob["sponge_w"], prob["alpha0"], prob["vel0"], prob["p0"],
        prob["dims"], prob["dx"], prob["dt"], prob["steps"], prob["phys"],
        prob["pool"], prob["slots"], prob["coarse"], prob["brick"],
        prob["cg"], prob["pivot"], prob["quat"], prob["demi_off"], prob["eps_sdf"],
    )
    g_dense = opt.scatter_grad_to_dense(vjp_f64["d_pool"], prob["brick"])
    order = np.argsort(np.abs(g_dense).reshape(-1))[::-1]

    eps_fd = 1e-6
    max_rel = 0.0
    for k in range(3):
        idx = tuple(int(c) for c in np.unravel_index(order[k * 3], g_dense.shape))
        dp = prob["dense"].copy(); dp[idx] += eps_fd
        dm = prob["dense"].copy(); dm[idx] -= eps_fd
        fp = eng_f64.eval_primal(
            prob["pts"], prob["bc_tag"], prob["sponge_w"], prob["alpha0"], prob["vel0"], prob["p0"],
            prob["dims"], prob["dx"], prob["dt"], prob["steps"], prob["phys"],
            opt.pack_dense_fine_grid(dp, prob["brick"]), prob["slots"], prob["coarse"], prob["brick"],
            prob["cg"], prob["pivot"], prob["quat"], prob["demi_off"], prob["eps_sdf"],
        )
        fm = eng_f64.eval_primal(
            prob["pts"], prob["bc_tag"], prob["sponge_w"], prob["alpha0"], prob["vel0"], prob["p0"],
            prob["dims"], prob["dx"], prob["dt"], prob["steps"], prob["phys"],
            opt.pack_dense_fine_grid(dm, prob["brick"]), prob["slots"], prob["coarse"], prob["brick"],
            prob["cg"], prob["pivot"], prob["quat"], prob["demi_off"], prob["eps_sdf"],
        )
        fd = (fp - fm) / (2.0 * eps_fd)
        ad = float(g_dense[idx])
        rel = abs(ad - fd) / max(abs(fd), 1e-12)
        max_rel = max(max_rel, rel)
        print(f"  Revolve-16 F64 coeff {idx}: VJP={ad:+.8f} FD={fd:+.8f} rel={rel:.2e}")
        if rel >= 1e-6:
            raise AssertionError(f"Revolve-16 F64 VJP/FD mismatch at {idx}: rel={rel:.2e}")
    print(f"PASS Revolve-16 F64 checkpoint recomputation VJP/FD (Fx={fx_f64:.4f} N, max_rel={max_rel:.2e})")

    if sys.platform == "darwin":
        eng_f32 = opt.SeakeepingFsiMetalF32Engine(lam_bin, cache_dir, rebuild=False)
        fx_f32 = eng_f32.eval_primal(
            prob["pts"], prob["bc_tag"], prob["sponge_w"], prob["alpha0"], prob["vel0"], prob["p0"],
            prob["dims"], prob["dx"], prob["dt"], prob["steps"], prob["phys"],
            prob["pool"], prob["slots"], prob["coarse"], prob["brick"],
            prob["cg"], prob["pivot"], prob["quat"], prob["demi_off"], prob["eps_sdf"],
        )
        vjp_f32 = eng_f32.eval_vjp(
            prob["pts"], prob["bc_tag"], prob["sponge_w"], prob["alpha0"], prob["vel0"], prob["p0"],
            prob["dims"], prob["dx"], prob["dt"], prob["steps"], prob["phys"],
            prob["pool"], prob["slots"], prob["coarse"], prob["brick"],
            prob["cg"], prob["pivot"], prob["quat"], prob["demi_off"], prob["eps_sdf"],
        )
        fx_rel = abs(fx_f32 - fx_f64) / max(abs(fx_f64), 1e-12)
        g64 = vjp_f64["d_pool"]
        g32 = vjp_f32["d_pool"]
        cos = float(np.dot(g64, g32) / (np.linalg.norm(g64) * np.linalg.norm(g32) + 1e-30))
        print(f"PASS Revolve-16 Metal F32 vs F64 (Fx_rel={fx_rel:.2e}, grad_cos={cos:.8f})")
        if fx_rel >= 1e-4 or cos <= 0.99999:
            raise AssertionError(f"Revolve-16 Metal F32 mismatch: fx_rel={fx_rel:.2e}, cos={cos:.8f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
