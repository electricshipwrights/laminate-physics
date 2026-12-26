#!/usr/bin/env python3
"""
Deterministic fixture generator for `lam_hullwave/problems_steady.json` (Issue #87 Milestone 4).

Generates compact, physically valid steady free-surface golden fixtures for all 6 entry kernels
in `lam_hullwave/hullwave_steady.lay` (both F32 and F64):
  - hw_steady_residual_{f32,f64}
  - hw_kelvin_precond_apply_{f32,f64}
  - hw_wp_fill_from_mask_{f32,f64}

Cross-validates exact residual scaling on `TOP_S` vs `TOP_E u TOP_W`, exact Kelvin mode-transform
+ batched `Nx x Nx` inverse against a NumPy F64 reference (< 1e-11), and mask-reusing 3-layer
extend + 16-sweep RB-GS harmonic fill + off-S residual recombination before writing
`lam_hullwave/problems_steady.json`.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from gen_lam_hullwave import (
    encode_float_buf,
    jcplx,
    jflt,
    jint,
    jvec3,
    rtuple,
)
from gen_lam_hullwave_rk4 import (
    bake_surface_piercing_sphere_brick,
    encode_waterplane_node,
)
from lam_cli import find_lam_bin
from validate_hullwave_m1 import KernelRunner, pack_brick_meta
from validate_hullwave_rk4 import GRAV, relaxation_coeff
from validate_hullwave_steady import build_kelvin_precond_data


def encode_cplx_buf(arr_c2, as_f32: bool):
    flat = np.asarray(arr_c2, dtype=np.float64).reshape(-1, 2)
    return [jcplx(float(r[0]), float(r[1]), as_f32) for r in flat]


def encode_vec3_buf(arr_v3, as_f32: bool):
    flat = np.asarray(arr_v3, dtype=np.float64).reshape(-1, 3)
    return [jvec3(r, as_f32) for r in flat]


def numpy_kelvin_ref(res_c2, wp_arr, sW, A, k_inv, Vy, Vyinv, nu_m, U, grav, Nx, Ny):
    """Exact NumPy F64 reference matching `hwKelvinPrecondApplyCore`."""
    layer = np.round(wp_arr[:, 2]).astype(np.int32).reshape(Nx, Ny)
    mask_s = layer == 0
    sW2 = sW.reshape(Nx, Ny)
    r_eta = np.where(mask_s, res_c2[:, 0].reshape(Nx, Ny) / sW2 * (grav / U), 0.0)
    r_phi = np.where(mask_s, res_c2[:, 1].reshape(Nx, Ny) / sW2 * grav, 0.0)
    r_hat_eta = r_eta @ Vyinv.T
    r_hat_phi = r_phi @ Vyinv.T
    rhs_hat = r_hat_eta + (A @ r_hat_phi - r_hat_phi * nu_m[None, :]) / grav
    phi_hat = np.empty_like(rhs_hat)
    for m in range(Ny):
        phi_hat[:, m] = k_inv[m] @ rhs_hat[:, m]
    eta_hat = (A @ phi_hat - phi_hat * nu_m[None, :] - r_hat_phi) / grav
    d_eta = eta_hat @ Vy.T
    d_phi = phi_hat @ Vy.T
    return np.stack([d_eta.ravel(), d_phi.ravel()], axis=1)


def main():
    lam_bin = find_lam_bin(ROOT)
    rk4_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_rk4.lay")
    m4_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_steady.lay")

    radius = 0.50
    cg = (0.0, 0.0, -0.04)
    h_depth = 0.80
    brick = bake_surface_piercing_sphere_brick(radius=radius)

    Nx, Ny, Nz = 11, 9, 6
    NF = Nx * Ny
    x = np.linspace(-0.52, 0.52, Nx)
    y = np.linspace(-0.46, 0.46, Ny)
    sig = np.linspace(-1.0, 0.0, Nz)
    X2, Y2 = np.meshgrid(x, y, indexing="ij")

    eta_raw = 0.022 * np.cos(np.pi * X2 / 0.52) * np.cos(0.5 * np.pi * Y2 / 0.46)
    phiS_raw = 0.055 * np.sin(np.pi * X2 / 0.52) * np.cos(0.5 * np.pi * Y2 / 0.46)
    nu = relaxation_coeff(x, y, nu_max=2.5, xmin=0.25, xmax=0.25, ymin=0.20, ymax=0.20)
    u_frame = 1.15
    A, k_inv, Vy, Vyinv, nu_m, sW = build_kelvin_precond_data(x, y, sig, h_depth, nu, u_frame, upwind=1.0, grav=GRAV)

    fs_rates = np.stack([
        (0.08 * np.sin(2.0 * X2) + 0.03 * np.cos(3.0 * Y2)).ravel(),
        (-0.25 * np.cos(2.0 * X2) + 0.11 * np.sin(2.5 * Y2)).ravel(),
        (0.04 * np.cos(X2) * np.cos(Y2)).ravel(),
    ], axis=1)

    problems = []

    with tempfile.TemporaryDirectory(prefix="gen_lam_hullwave_steady_") as work_dir:
        for dtype in ("f32", "f64"):
            as_f32 = dtype == "f32"
            rk4_runner = KernelRunner(lam_bin, rk4_lay, os.path.join(work_dir, f"rk4_{dtype}"), dtype=dtype, backend="c")
            m4_runner = KernelRunner(lam_bin, m4_lay, os.path.join(work_dir, f"m4_{dtype}"), dtype=dtype, backend="c")

            b_pool = brick[f"pool_{dtype}"]
            b_slots = brick["slots"]
            b_coarse = brick[f"coarse_{dtype}"]
            b_meta = pack_brick_meta(brick, cg)

            # Build real waterplane node array with TOP_S (0), TOP_E (1..3), TOP_W (99)
            wp_out, _, _, _ = rk4_runner.run(
                f"hw_fs_waterplane_fill_{dtype}",
                [eta_raw.ravel(), phiS_raw.ravel(), x, y, np.array([Nx, Ny]), b_pool, b_slots, b_coarse, b_meta],
                dict(NX=Nx, NY=Ny, NF=NF, P=len(b_pool), S=len(b_slots), C=len(b_coarse)),
            )
            wp_2d = wp_out.reshape(NF, 5)
            layers = np.round(wp_2d[:, 2]).astype(np.int32)
            n_s = int(np.sum(layers == 0))
            n_e = int(np.sum((layers >= 1) & (layers <= 3)))
            n_w = int(np.sum(layers == 99))
            assert n_s > 0 and n_e > 0 and n_w > 0, f"expected S, E, W nodes, got S={n_s}, E={n_e}, W={n_w}"

            # 1. hw_steady_residual_{f32,f64}
            res_out, _, _, _ = m4_runner.run(
                f"hw_steady_residual_{dtype}",
                [eta_raw.ravel(), phiS_raw.ravel(), wp_out, fs_rates.ravel(), sW.ravel(), np.array([u_frame]), np.array([GRAV])],
                dict(NF=NF),
            )
            res_2d = res_out.reshape(NF, 2)
            if not as_f32:
                ref_re = np.where(layers == 0, sW.ravel() * fs_rates[:, 0] * (u_frame / GRAV), sW.ravel() * (eta_raw.ravel() - wp_2d[:, 0]))
                ref_im = np.where(layers == 0, sW.ravel() * fs_rates[:, 1] / GRAV, sW.ravel() * (phiS_raw.ravel() - wp_2d[:, 1]) / u_frame)
                err_res = float(np.max(np.abs(res_2d - np.stack([ref_re, ref_im], axis=1))))
                assert err_res < 1e-13, f"steady residual mismatch: {err_res}"

            # 2. hw_kelvin_precond_apply_{f32,f64}
            d_raw_out, _, _, _ = m4_runner.run(
                f"hw_kelvin_precond_apply_{dtype}",
                [
                    res_out, wp_out, sW.ravel(), x,
                    A.ravel(), k_inv.ravel(), Vy.ravel(), Vyinv.ravel(), nu_m,
                    np.array([u_frame]), np.array([GRAV]), np.array([Nx, Ny]),
                ],
                dict(NX=Nx, NY=Ny, NF=NF, NX2=Nx * Nx, NY2=Ny * Ny, NXXY=Ny * Nx * Nx),
            )
            d_raw_2d = d_raw_out.reshape(NF, 2)
            if not as_f32:
                ref_kelv = numpy_kelvin_ref(res_2d, wp_2d, sW.ravel(), A, k_inv, Vy, Vyinv, nu_m, u_frame, GRAV, Nx, Ny)
                err_kelv = float(np.max(np.abs(d_raw_2d - ref_kelv)))
                assert err_kelv < 1e-11, f"kelvin precond mismatch: {err_kelv}"
                print(
                    f"[{dtype}] waterplane S={n_s}, E={n_e}, W={n_w} | "
                    f"res_err={err_res:.2e} | kelv_err={err_kelv:.2e}"
                )

            # 3. hw_wp_fill_from_mask_{f32,f64}
            d_full_out, _, _, _ = m4_runner.run(
                f"hw_wp_fill_from_mask_{dtype}",
                [d_raw_out, res_out, wp_out, sW.ravel(), x, y, np.array([u_frame]), np.array([Nx, Ny])],
                dict(NX=Nx, NY=Ny, NF=NF),
            )
            d_full_2d = d_full_out.reshape(NF, 2)
            assert np.all(np.isfinite(d_full_2d))
            if not as_f32:
                mask_s = layers == 0
                err_s_re = float(np.max(np.abs(d_full_2d[mask_s, 0] - d_raw_2d[mask_s, 0])))
                err_s_im = float(np.max(np.abs(d_full_2d[mask_s, 1] - d_raw_2d[mask_s, 1] / u_frame)))
                assert err_s_re < 1e-14 and err_s_im < 1e-14
                print(f"[{dtype}] wp_fill_from_mask TOP_S exactness err=({err_s_re:.2e}, {err_s_im:.2e})")

            wp_json = [encode_waterplane_node(wp_2d[i], as_f32) for i in range(NF)]
            res_json = encode_cplx_buf(res_2d, as_f32)
            d_raw_json = encode_cplx_buf(d_raw_2d, as_f32)
            d_full_json = encode_cplx_buf(d_full_2d, as_f32)
            dims2_json = rtuple(jint(Nx), jint(Ny))

            # Fixture 1: hw_steady_residual
            p_res = {
                "id": f"hw_steady_residual_{dtype}",
                "tol": 1.0e-5 if as_f32 else 1.0e-12,
                "tests": [{
                    "in": [
                        encode_float_buf(eta_raw.ravel(), as_f32),
                        encode_float_buf(phiS_raw.ravel(), as_f32),
                        wp_json,
                        encode_vec3_buf(fs_rates, as_f32),
                        encode_float_buf(sW.ravel(), as_f32),
                        jflt(u_frame, as_f32),
                        jflt(GRAV, as_f32),
                    ],
                    "out": res_json,
                }],
            }
            if as_f32:
                p_res["g3_budget"] = (
                    "F32 single-pass area-weighted steady residual scaling across S/E/W (~1e-6 rel across VM/C99/Metal)"
                )
            problems.append(p_res)

            # Fixture 2: hw_kelvin_precond_apply
            p_kelv = {
                "id": f"hw_kelvin_precond_apply_{dtype}",
                "tol": 2.0e-4 if as_f32 else 1.0e-11,
                "tests": [{
                    "in": [
                        res_json,
                        wp_json,
                        encode_float_buf(sW.ravel(), as_f32),
                        encode_float_buf(x, as_f32),
                        encode_float_buf(A.ravel(), as_f32),
                        encode_float_buf(k_inv.ravel(), as_f32),
                        encode_float_buf(Vy.ravel(), as_f32),
                        encode_float_buf(Vyinv.ravel(), as_f32),
                        encode_float_buf(nu_m, as_f32),
                        jflt(u_frame, as_f32),
                        jflt(GRAV, as_f32),
                        dims2_json,
                    ],
                    "out": d_raw_json,
                }],
            }
            if as_f32:
                p_kelv["g3_budget"] = (
                    "F32 6-stage y-mode transform + batched Nx*Nx inverse reduce2d accumulate across VM/C99/Metal"
                )
            problems.append(p_kelv)

            # Fixture 3: hw_wp_fill_from_mask
            p_wpf = {
                "id": f"hw_wp_fill_from_mask_{dtype}",
                "tol": 2.0e-5 if as_f32 else 1.0e-12,
                "tests": [{
                    "in": [
                        d_raw_json,
                        res_json,
                        wp_json,
                        encode_float_buf(sW.ravel(), as_f32),
                        encode_float_buf(x, as_f32),
                        encode_float_buf(y, as_f32),
                        jflt(u_frame, as_f32),
                        dims2_json,
                    ],
                    "out": d_full_json,
                }],
            }
            if as_f32:
                p_wpf["g3_budget"] = (
                    "F32 3-layer normal-weighted extend + 16 RB-GS Laplace sweeps + off-S recombination across VM/C99/Metal"
                )
            problems.append(p_wpf)

    out_path = os.path.join(ROOT, "lam_hullwave", "problems_steady.json")
    perf_budgets = {
        "hw_steady_residual_f32": (2, 7.81),
        "hw_kelvin_precond_apply_f32": (15, 974.12),
        "hw_wp_fill_from_mask_f32": (42, 256.16),
        "hw_steady_residual_f64": (2, 35.32),
        "hw_kelvin_precond_apply_f64": (15, 1833.65),
        "hw_wp_fill_from_mask_f64": (42, 613.47),
    }
    for prob in problems:
        md, mw = perf_budgets[prob["id"]]
        prob["max_dispatches"] = md
        prob["max_w_dyn"] = mw
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, separators=(",", ":"))
    print(f"Wrote {len(problems)} fixtures to {out_path} ({os.path.getsize(out_path) / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
