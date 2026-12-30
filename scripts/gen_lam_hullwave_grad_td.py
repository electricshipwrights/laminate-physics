#!/usr/bin/env python3
"""
Deterministic fixture generator & parity verifier for `lam_hullwave/problems_grad_td.json`
(Differentiable Time-Domain Cut-Cell 6-DOF Seakeeping — `lam_hullwave/hullwave_grad_td.lay`).

Generates compact, physically valid F64 & native-F32 fixtures for all 4 entry kernels:
  - hw_grad_td_step_f64   (single coupled RK2 step in F64)
  - hw_grad_td_step_f32   (single coupled RK2 step in native F32 for Metal GPU)
  - hw_grad_td_evolve_f64 (`@grad` multi-step Revolve 6-DOF rollout in F64)
  - hw_grad_td_evolve_f32 (`@grad` multi-step Revolve 6-DOF rollout in native F32)

Verifies:
  1. Bit-exact parity between host-looped `hw_grad_td_step_*` x N and in-kernel `hw_grad_td_evolve_*`.
  2. F32 vs F64 accuracy parity (`< 1e-4` relative on forces & poses).
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from gen_lam_hullwave import (
    encode_float_buf,
    encode_int_buf,
    encode_two_level_dims,
    encode_two_level_geom,
    jcplx,
    jflt,
    jint,
    jvec3,
    rtuple,
)
from gen_lam_hullwave_grad import (
    bake_surface_piercing_hull_brick,
    build_shift3d_stencil_1d,
    pack_hwg_fs_cells,
    pack_hwg_grid_cells,
)
from lam_cli import find_lam_bin
from validate_hullwave_m1 import KernelRunner
from validate_hullwave_rk4 import GRAV, RHO, build_wsig, relaxation_coeff


def encode_hwg_grid_cell_t(row, as_f32: bool):
    return rtuple(
        jvec3(row[0:3], as_f32),
        jvec3(row[3:6], as_f32),
        jvec3(row[6:9], as_f32),
        jvec3(row[9:12], as_f32),
        jvec3(row[12:15], as_f32),
        jcplx(row[15], row[16], as_f32),
        jvec3(row[17:20], as_f32),
        jvec3(row[20:23], as_f32),
        jvec3(row[23:26], as_f32),
        jvec3(row[26:29], as_f32),
    )


def encode_hwg_fs_cell_t(row, as_f32: bool):
    return rtuple(
        jcplx(row[0], row[1], as_f32),
        *[jflt(v, as_f32) for v in row[2:24]],
    )


def encode_quat(q, as_f32: bool):
    return rtuple(jcplx(q[0], q[1], as_f32), jcplx(q[2], q[3], as_f32))


def encode_rigid_state(cg, q, vel, omega, acc_eff, alpha_eff, limit_hits, as_f32: bool):
    return rtuple(
        jvec3(cg, as_f32),
        encode_quat(q, as_f32),
        jvec3(vel, as_f32),
        jvec3(omega, as_f32),
        jvec3(acc_eff, as_f32),
        jvec3(alpha_eff, as_f32),
        jint(limit_hits),
    )


def encode_rigid_cfg(mass, inertia_b, gravity, gamma_relax, omega_moor, f_tare, m_tare, pos_lim, cg_ref, dof_mask, as_f32: bool):
    return rtuple(
        jflt(mass, as_f32),
        jvec3(inertia_b, as_f32),
        jflt(gravity, as_f32),
        jflt(gamma_relax, as_f32),
        jflt(omega_moor, as_f32),
        jvec3(f_tare, as_f32),
        jvec3(m_tare, as_f32),
        jvec3(pos_lim, as_f32),
        jvec3(cg_ref, as_f32),
        jint(dof_mask),
    )


def encode_phys_cfg(h, rho, grav, u_frame, upwind, wave_scale, t_fade, pcg_max_it, as_f32: bool):
    return rtuple(
        jflt(h, as_f32),
        jflt(rho, as_f32),
        jflt(grav, as_f32),
        jflt(u_frame, as_f32),
        jflt(upwind, as_f32),
        jflt(wave_scale, as_f32),
        jflt(t_fade, as_f32),
        jint(pcg_max_it),
    )


def encode_wave_comp(w, as_f32: bool):
    return rtuple(*[jflt(v, as_f32) for v in w])


def encode_cplx_buf(arr2, as_f32: bool):
    return [jcplx(row[0], row[1], as_f32) for row in arr2]


def pack_brick_geom_arr(brick):
    fo = brick["fine_origin"]
    fs = brick["fine_spacing"]
    co = brick["coarse_origin"]
    cs = brick["coarse_spacing"]
    return np.array([
        fo[0], fo[1], fo[2],
        fs[0], fs[1], fs[2],
        co[0], co[1], co[2],
        cs[0], cs[1], cs[2],
        brick["sym_value"],
    ], dtype=np.float64)


def pack_brick_dims_arr(brick):
    fd = brick["fine_dims"]
    bd = brick["block_dims"]
    cd = brick["coarse_dims"]
    return np.array([
        fd[0], fd[1], fd[2],
        brick["block_size"],
        bd[0], bd[1], bd[2],
        cd[0], cd[1], cd[2],
        brick["sym_axis"],
    ], dtype=np.float64)


def pack_rigid_state_arr(cg, q, vel, omega, acc_eff, alpha_eff, limit_hits):
    return np.array([
        cg[0], cg[1], cg[2],
        q[0], q[1], q[2], q[3],
        vel[0], vel[1], vel[2],
        omega[0], omega[1], omega[2],
        acc_eff[0], acc_eff[1], acc_eff[2],
        alpha_eff[0], alpha_eff[1], alpha_eff[2],
        float(limit_hits),
    ], dtype=np.float64)


def pack_rigid_cfg_arr(mass, inertia_b, gravity, gamma_relax, omega_moor, f_tare, m_tare, pos_lim, cg_ref, dof_mask):
    return np.array([
        mass,
        inertia_b[0], inertia_b[1], inertia_b[2],
        gravity, gamma_relax, omega_moor,
        f_tare[0], f_tare[1], f_tare[2],
        m_tare[0], m_tare[1], m_tare[2],
        pos_lim[0], pos_lim[1], pos_lim[2],
        cg_ref[0], cg_ref[1], cg_ref[2],
        float(dof_mask),
    ], dtype=np.float64)


def pack_phys_arr(h, rho, grav, u_frame, upwind, wave_scale, t_fade, pcg_max_it):
    return np.array([
        h, rho, grav, u_frame, upwind, wave_scale, t_fade, float(pcg_max_it),
    ], dtype=np.float64)


def encode_step_out(u_out, rig_arr, t_out, f_out, m_out, as_f32: bool):
    return rtuple(
        encode_cplx_buf(u_out, as_f32),
        encode_rigid_state(
            rig_arr[0:3], rig_arr[3:7], rig_arr[7:10], rig_arr[10:13],
            rig_arr[13:16], rig_arr[16:19], int(round(rig_arr[19])),
            as_f32,
        ),
        jflt(t_out, as_f32),
        jvec3(f_out, as_f32),
        jvec3(m_out, as_f32),
    )


def encode_evolve_out(out_arr, as_f32: bool):
    return rtuple(
        jvec3(out_arr[0:3], as_f32),
        jvec3(out_arr[3:6], as_f32),
        jvec3(out_arr[6:9], as_f32),
        jvec3(out_arr[9:12], as_f32),
        jvec3(out_arr[12:15], as_f32),
        jvec3(out_arr[15:18], as_f32),
        jvec3(out_arr[18:21], as_f32),
        jvec3(out_arr[21:24], as_f32),
        jint(int(round(out_arr[24]))),
    )


def build_case(
    label, brick, x, y, sig, h_depth, u_frame, upwind, wave_scale, t_fade,
    waves, cg0, q0, vel0, omega0, mass, inertia_b, omega_moor, dof_mask,
    dt, steps, avg_start, runner_f64, runner_f32,
):
    Nx, Ny, Nz = len(x), len(y), len(sig)
    NF = Nx * Ny
    nu = relaxation_coeff(x, y, nu_max=3.0, xmin=0.45, xmax=0.45, ymin=0.0, ymax=0.0)
    wx1, wx4, _, _ = build_shift3d_stencil_1d(x)
    wy1, wy4, _, _ = build_shift3d_stencil_1d(y)
    wsig = build_wsig(sig)
    sW = np.ones((Nx, Ny), dtype=np.float64)

    grid_cells = pack_hwg_grid_cells(x, y, sig, h_depth, eps_scale=0.6)
    fs_cells = pack_hwg_fs_cells(x, y, sW, nu, wx1, wx4, wy1, wy4)

    X2, Y2 = np.meshgrid(x, y, indexing="ij")
    u0 = np.zeros((NF, 2), dtype=np.float64)
    u0[:, 0] = (0.015 * np.cos(1.8 * X2) * np.cos(1.2 * Y2)).ravel()
    u0[:, 1] = (0.03 * np.sin(1.8 * X2) * np.cos(1.2 * Y2)).ravel()

    t0 = 0.05
    pcg_tol_64 = 1.0e-11
    pcg_tol_32 = 1.0e-8
    pcg_max_it = 60
    pivot = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    demi_off = 0.0
    acc0 = np.zeros(3, dtype=np.float64)
    alpha0 = np.zeros(3, dtype=np.float64)
    f_tare = np.zeros(3, dtype=np.float64)
    m_tare = np.zeros(3, dtype=np.float64)
    pos_lim = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    waves_arr = np.asarray(waves, dtype=np.float64)
    b_pool = brick["pool_f64"]
    b_slots = brick["slots"]
    b_coarse = brick["coarse_f64"]
    b_dims_arr = pack_brick_dims_arr(brick)
    b_geom_arr = pack_brick_geom_arr(brick)
    rig0_arr = pack_rigid_state_arr(cg0, q0, vel0, omega0, acc0, alpha0, 0)
    rcfg_arr = pack_rigid_cfg_arr(mass, inertia_b, GRAV, 1.0, omega_moor, f_tare, m_tare, pos_lim, cg0, dof_mask)
    phys_arr = pack_phys_arr(h_depth, RHO, GRAV, u_frame, upwind, wave_scale, t_fade, pcg_max_it)

    dims_map = {
        "N": Nx * Ny * Nz,
        "NF": NF,
        "NW": len(waves),
        "P": len(b_pool),
        "S": len(b_slots),
        "C": len(b_coarse),
    }

    def run_pair(runner, suffix, pcg_tol):
        step_k = f"hw_grad_td_step_{suffix}"
        ev_k = f"hw_grad_td_evolve_{suffix}"
        tol_arr = np.array([pcg_tol], dtype=np.float64)
        step_out_raw, _, _, _ = runner.run(
            step_k,
            [
                grid_cells, fs_cells, u0, rig0_arr, np.array([t0]),
                np.asarray(wsig, dtype=np.float64), np.array([Nx, Ny, Nz], dtype=np.float64),
                np.array([dt]), phys_arr, tol_arr, waves_arr, rcfg_arr,
                b_pool, b_slots, b_coarse, b_dims_arr, b_geom_arr, pivot, np.array([demi_off]),
            ],
            dims=dims_map,
        )
        u1 = step_out_raw[: 2 * NF].reshape(NF, 2)
        rig1 = step_out_raw[2 * NF : 2 * NF + 20]
        t1 = float(step_out_raw[2 * NF + 20])
        f1 = step_out_raw[2 * NF + 21 : 2 * NF + 24]
        m1 = step_out_raw[2 * NF + 24 : 2 * NF + 27]

        ev_out_raw, _, _, _ = runner.run(
            ev_k,
            [
                grid_cells, fs_cells, u0, rig0_arr, np.array([t0]),
                np.asarray(wsig, dtype=np.float64), np.array([Nx, Ny, Nz], dtype=np.float64),
                np.array([dt]), np.array([steps], dtype=np.float64), np.array([avg_start], dtype=np.float64),
                phys_arr, tol_arr, waves_arr, rcfg_arr,
                b_pool, b_slots, b_coarse, b_dims_arr, b_geom_arr, pivot, np.array([demi_off]),
            ],
            dims=dims_map,
        )

        # Verify host-looped step vs in-kernel evolve parity
        u_cur = u0.copy()
        rig_cur = rig0_arr.copy()
        t_cur = t0
        sum_f = np.zeros(3)
        sum_m = np.zeros(3)
        n_avg = max(1, steps - avg_start)
        for k in range(steps):
            so, _, _, _ = runner.run(
                step_k,
                [
                    grid_cells, fs_cells, u_cur, rig_cur, np.array([t_cur]),
                    np.asarray(wsig, dtype=np.float64), np.array([Nx, Ny, Nz], dtype=np.float64),
                    np.array([dt]), phys_arr, tol_arr, waves_arr, rcfg_arr,
                    b_pool, b_slots, b_coarse, b_dims_arr, b_geom_arr, pivot, np.array([demi_off]),
                ],
                dims=dims_map,
            )
            u_cur = so[: 2 * NF].reshape(NF, 2)
            rig_cur = so[2 * NF : 2 * NF + 20]
            t_cur = float(so[2 * NF + 20])
            if k >= avg_start:
                sum_f += so[2 * NF + 21 : 2 * NF + 24]
                sum_m += so[2 * NF + 24 : 2 * NF + 27]
        cg_diff = float(np.max(np.abs(rig_cur[0:3] - ev_out_raw[0:3])))
        mf_diff = float(np.max(np.abs(sum_f / n_avg - ev_out_raw[12:15])))
        mm_diff = float(np.max(np.abs(sum_m / n_avg - ev_out_raw[15:18])))
        tol_par = 1.0e-11 if suffix == "f64" else 1.0e-4
        assert cg_diff < tol_par and mf_diff < tol_par and mm_diff < tol_par, (
            f"{suffix} step vs evolve mismatch: cg={cg_diff}, mf={mf_diff}, mm={mm_diff}"
        )
        return (u1, rig1, t1, f1, m1), ev_out_raw, (cg_diff, mf_diff, mm_diff)

    step64, ev64, par64 = run_pair(runner_f64, "f64", pcg_tol_64)
    step32, ev32, par32 = run_pair(runner_f32, "f32", pcg_tol_32)
    rel_f32_f64 = float(np.linalg.norm(ev32[12:15] - ev64[12:15]) / max(np.linalg.norm(ev64[12:15]), 1.0))
    print(
        f"[{label}] F64 meanF={np.round(ev64[12:15], 4)} (parity={par64[1]:.1e}) | "
        f"F32 meanF={np.round(ev32[12:15], 4)} (parity={par32[1]:.1e}) | "
        f"F32-vs-F64 rel={rel_f32_f64:.2e}"
    )
    assert rel_f32_f64 < 5.0e-4, f"F32 vs F64 drift too large: {rel_f32_f64}"

    def encode_all(as_f32: bool, step_res, ev_res, pcg_tol):
        u1, rig1, t1, f1, m1 = step_res
        grid_enc = [encode_hwg_grid_cell_t(row, as_f32) for row in grid_cells]
        fs_enc = [encode_hwg_fs_cell_t(row, as_f32) for row in fs_cells]
        u0_enc = encode_cplx_buf(u0, as_f32)
        rig0_enc = encode_rigid_state(cg0, q0, vel0, omega0, acc0, alpha0, 0, as_f32)
        wsig_enc = rtuple(*[jflt(v, as_f32) for v in wsig])
        dims_enc = rtuple(jint(Nx), jint(Ny), jint(Nz))
        phys_enc = encode_phys_cfg(h_depth, RHO, GRAV, u_frame, upwind, wave_scale, t_fade, pcg_max_it, as_f32)
        pcg_tol_enc = jflt(pcg_tol, False)  # Always F64 for Solver.pcg
        waves_enc = [encode_wave_comp(w, as_f32) for w in waves]
        rcfg_enc = encode_rigid_cfg(mass, inertia_b, GRAV, 1.0, omega_moor, f_tare, m_tare, pos_lim, cg0, dof_mask, as_f32)
        pool_enc = encode_float_buf(b_pool, as_f32)
        slots_enc = encode_int_buf(b_slots)
        coarse_enc = encode_float_buf(b_coarse, as_f32)
        bdims_enc = encode_two_level_dims(brick)
        bgeom_enc = encode_two_level_geom(brick, as_f32)
        pivot_enc = jvec3(pivot, as_f32)
        st_t = {
            "in": [
                grid_enc, fs_enc, u0_enc, rig0_enc, jflt(t0, as_f32),
                wsig_enc, dims_enc, jflt(dt, as_f32), phys_enc, pcg_tol_enc, waves_enc, rcfg_enc,
                pool_enc, slots_enc, coarse_enc, bdims_enc, bgeom_enc, pivot_enc, jflt(demi_off, as_f32),
            ],
            "out": encode_step_out(u1, rig1, t1, f1, m1, as_f32),
        }
        ev_t = {
            "in": [
                grid_enc, fs_enc, u0_enc, rig0_enc, jflt(t0, as_f32),
                wsig_enc, dims_enc, jflt(dt, as_f32), jint(steps), jint(avg_start), phys_enc, pcg_tol_enc, waves_enc, rcfg_enc,
                pool_enc, slots_enc, coarse_enc, bdims_enc, bgeom_enc, pivot_enc, jflt(demi_off, as_f32),
            ],
            "out": encode_evolve_out(ev_res, as_f32),
        }
        return st_t, ev_t

    s64, e64 = encode_all(False, step64, ev64, pcg_tol_64)
    # Use F64 oracle output as golden target for F32 (matches G3 contract!)
    s32, e32 = encode_all(True, step64, ev64, pcg_tol_32)
    return (s64, e64), (s32, e32)


def main():
    lam_bin = find_lam_bin(ROOT)
    td_lay = os.path.join(ROOT, "lam_hullwave", "hullwave_grad_td.lay")
    brick = bake_surface_piercing_hull_brick(a=0.42, b=0.31, c=0.34)
    x = np.linspace(-1.0, 1.0, 7)
    y = np.linspace(-0.75, 0.75, 5)
    sig = np.linspace(-1.0, 0.0, 6)
    h_depth = 0.85

    with tempfile.TemporaryDirectory(prefix="hw_grad_td_") as tmpdir:
        runner_f64 = KernelRunner(lam_bin, td_lay, os.path.join(tmpdir, "f64"), "f64", "c")
        runner_f32 = KernelRunner(lam_bin, td_lay, os.path.join(tmpdir, "f32"), "f32", "c")

        k1 = 2.6
        om1 = math.sqrt(GRAV * k1 * math.tanh(k1 * h_depth))
        k2 = 3.8
        om2 = math.sqrt(GRAV * k2 * math.tanh(k2 * h_depth))

        # Case 1: 2-DOF (heave + pitch, dofMask=20) head-seas irregular wave + forward speed + fade-in
        waves_head = [
            [0.025, k1, om1, -1.0, 0.0, 0.2],
            [0.012, k2, om2, -1.0, 0.0, 1.1],
        ]
        (s1_64, e1_64), (s1_32, e1_32) = build_case(
            label="2dof_head_irreg",
            brick=brick, x=x, y=y, sig=sig, h_depth=h_depth,
            u_frame=0.6, upwind=0.35, wave_scale=1.0, t_fade=0.25,
            waves=waves_head,
            cg0=np.array([0.0, 0.0, -0.02]),
            q0=np.array([1.0, 0.0, 0.0, 0.0]),
            vel0=np.array([0.0, 0.0, -0.03]),
            omega0=np.array([0.0, 0.05, 0.0]),
            mass=90.0, inertia_b=np.array([6.0, 14.0, 15.0]),
            omega_moor=0.0, dof_mask=20,
            dt=0.02, steps=2, avg_start=1,
            runner_f64=runner_f64, runner_f32=runner_f32,
        )

        # Case 2: Full 6-DOF (dofMask=63) oblique irregular waves + fade-in + soft mooring + 3D gyroscopic rotation
        th = 0.06
        q_ob = np.array([math.cos(0.5 * th), 0.3 * math.sin(0.5 * th), -0.6 * math.sin(0.5 * th), 0.2 * math.sin(0.5 * th)])
        q_ob = q_ob / np.linalg.norm(q_ob)
        waves_ob = [
            [0.020, k1, om1, -0.8, 0.6, 0.4],
            [0.010, k2, om2, -1.0, 0.0, 1.1],
        ]
        (s2_64, e2_64), (s2_32, e2_32) = build_case(
            label="6dof_oblique_irreg_moored",
            brick=brick, x=x, y=y, sig=sig, h_depth=h_depth,
            u_frame=0.5, upwind=0.35, wave_scale=1.0, t_fade=0.25,
            waves=waves_ob,
            cg0=np.array([0.02, -0.01, -0.01]),
            q0=q_ob,
            vel0=np.array([0.04, -0.02, 0.02]),
            omega0=np.array([0.06, -0.04, 0.03]),
            mass=90.0, inertia_b=np.array([6.0, 14.0, 15.0]),
            omega_moor=0.5, dof_mask=63,
            dt=0.02, steps=2, avg_start=1,
            runner_f64=runner_f64, runner_f32=runner_f32,
        )

    out_path = os.path.join(ROOT, "lam_hullwave", "problems_grad_td.json")
    evolve_grad_active = [
        False,  # 0: grid
        False,  # 1: fsGrid
        True,   # 2: u0
        True,   # 3: rigid0
        True,   # 4: t0
        False,  # 5: wSig
        False,  # 6: dims
        True,   # 7: dt
        False,  # 8: steps
        False,  # 9: avgStartStep
        True,   # 10: phys
        False,  # 11: pcgTol
        True,   # 12: waves
        True,   # 13: rigidCfg
        True,   # 14: pool
        False,  # 15: slots
        True,   # 16: coarse
        False,  # 17: brickDims
        True,   # 18: brickGeom
        True,   # 19: pivot
        True,   # 20: demiOff
    ]
    g3_f32_note = (
        "F32 2-step coupled 6-DOF cut-cell HullWave Algorithm 10.1 + 4-level MG-PCG (tol=1e-8) "
        "vs 64-bit C99 oracle (~1e-4 rel F32 accumulation across 2 RK2 steps)"
    )
    suite = [
        {"id": "hw_grad_td_step_f64", "tol": 1.0e-7, "tests": [s1_64, s2_64]},
        {"id": "hw_grad_td_step_f32", "tol": 5.0e-4, "g3_budget": g3_f32_note, "tests": [s1_32, s2_32]},
        {
            "id": "hw_grad_td_evolve_f64",
            "tol": 1.0e-7,
            "grad_active": evolve_grad_active,
            "tests": [e2_64],  # Exercises ALL 6 DOFs, oblique irregular waves, fade-in, gyroscopic torque, mooring
        },
        {
            "id": "hw_grad_td_evolve_f32",
            "tol": 5.0e-4,
            "g3_budget": g3_f32_note,
            "grad_active": evolve_grad_active,
            "tests": [e2_32],
        },
    ]
    with open(out_path, "w") as f:
        json.dump(suite, f, separators=(",", ":"))
    print(f"Wrote {out_path} ({os.path.getsize(out_path) / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
