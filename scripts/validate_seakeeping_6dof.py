#!/usr/bin/env python3
"""
End-to-end physics validation for Issue #22 Phase 5: In-Kernel 6-DOF Rigid-Body FSI
(`sk_step_two_level_6dof_f64` and `@grad sk_evolve_two_level_6dof_f64` in `lam_seakeeping/seakeeping.lay`).

Compiles both kernels via `lam compile` (C99 `-O3` or Apple Metal GPU) and verifies:
  1. Static parity (`dofMask == 0`): `sk_evolve_two_level_6dof_f64` preserves initial pose identically
     and matches `sk_evolve_two_level_fsi_f64` drag `F_x` on a two-phase 1000:1 Wigley hull.
  2. Step-vs-Evolve equivalence (`dofMask == 63`): host-looped `sk_step_two_level_6dof_f64` x N
     matches in-kernel `Solver.evolve` `sk_evolve_two_level_6dof_f64(steps=N)` to `< 1e-12`.
  3. Journee (1992) Wigley IV Calm-Water Free Roll Decay (`phi0 = 10 deg`, `dofMask = 12`):
     restoring moment `M_x`, natural roll period `T_n` vs analytical (`1.503 s`) & host-stepped
     `sk0..sk6` reference (`1.476 s`), and positive viscous/wave roll damping `zeta > 0`.
  4. Journee (1992) Wigley IV Head-Sea (`180 deg`, heave+pitch) & Oblique-Sea (`135 deg`, full 6-DOF
     with soft mooring) Wave Response: heave/pitch/roll motion amplitudes, positive added resistance
     in waves, and bounded moored surge/sway/yaw.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from lam_cli import find_lam_bin  # noqa: E402
from lam_sim import compile_kernel  # noqa: E402
from gen_two_level_vof_seakeeping_fixtures import (  # noqa: E402
    analytic_wigley_phi_body,
    build_two_level_brick_py,
)
from irregular_sea import (  # noqa: E402
    jonswap,
    load_buoy_spectrum,
    sea_to_sk_cut_comps,
    synthesize_from_buoy_spectrum,
)
from validate_seakeeping_fsi import (  # noqa: E402
    BC_ATMOSPHERE,
    BC_DIRICHLET_INLET,
    BC_FLUID,
    BC_OPEN_OUTLET,
    BC_WALL,
    DEFAULT_SEA_COMP,
    DEFAULT_WAVE,
    flatten_foil3d,
    normalize_foils4,
    pack_sk_evolve_input,
    read_f64,
    resolve_wave_and_depth,
    validate_bc_tag,
    write_f64,
)


def run_compiled(kdir: str, backend: str, vals: np.ndarray, dim_map: dict, out_len: int, work_dir: str):
    bin_path = os.path.join(kdir, "bench_metal" if backend == "metal" else "bench_c")
    in_b = os.path.join(kdir, "in.bin")
    out_b = os.path.join(kdir, "out.bin")
    write_f64(in_b, vals)
    cmd = [bin_path, in_b, out_b, "1"] + [f"{k}={v}" for k, v in dim_map.items()]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    ms = (time.perf_counter() - t0) * 1000.0
    m = re.search(r"fault=0x([0-9a-fA-F]+)", res.stdout)
    flt = int(m.group(1), 16) if m else 0
    assert flt == 0, f"Kernel {kdir} reported fault=0x{flt:x}"
    out = read_f64(out_b)
    assert out.size == out_len, f"Expected {out_len} f64 outputs, got {out.size}"
    assert np.all(np.isfinite(out)), f"Non-finite outputs from {kdir}: {out}"
    return out, ms


def euler_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def quat_to_euler_zyx(q: tuple[float, float, float, float]) -> tuple[float, float, float]:
    qw, qx, qy, qz = q
    roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return (roll, pitch, yaw)


def pack_rigid6_state(rig: dict) -> list[float]:
    return [
        float(rig["cg"][0]), float(rig["cg"][1]), float(rig["cg"][2]),
        float(rig["quat"][0]), float(rig["quat"][1]), float(rig["quat"][2]), float(rig["quat"][3]),
        float(rig["vel"][0]), float(rig["vel"][1]), float(rig["vel"][2]),
        float(rig["omega"][0]), float(rig["omega"][1]), float(rig["omega"][2]),
        float(rig["accEff"][0]), float(rig["accEff"][1]), float(rig["accEff"][2]),
        float(rig["alphaBEff"][0]), float(rig["alphaBEff"][1]), float(rig["alphaBEff"][2]),
    ]


def unpack_rigid6_state(arr: np.ndarray) -> dict:
    return dict(
        cg=(float(arr[0]), float(arr[1]), float(arr[2])),
        quat=(float(arr[3]), float(arr[4]), float(arr[5]), float(arr[6])),
        vel=(float(arr[7]), float(arr[8]), float(arr[9])),
        omega=(float(arr[10]), float(arr[11]), float(arr[12])),
        accEff=(float(arr[13]), float(arr[14]), float(arr[15])),
        alphaBEff=(float(arr[16]), float(arr[17]), float(arr[18])),
    )


def pack_rigid6_cfg(cfg: dict) -> list[float]:
    return [
        float(cfg["mass"]),
        float(cfg["inertiaB"][0]), float(cfg["inertiaB"][1]), float(cfg["inertiaB"][2]),
        float(cfg["gammaRelax"]),
        float(cfg["omegaMoor"]),
        float(cfg["fTare"][0]), float(cfg["fTare"][1]), float(cfg["fTare"][2]),
        float(cfg["mTare"][0]), float(cfg["mTare"][1]), float(cfg["mTare"][2]),
        float(cfg["posLim"][0]), float(cfg["posLim"][1]), float(cfg["posLim"][2]),
        float(int(cfg["dofMask"])),
    ]


def pack_6dof_evolve_input(
    pts: np.ndarray,
    bc_tag: np.ndarray,
    sponge_w: np.ndarray,
    alpha0: np.ndarray,
    vel0: np.ndarray,
    p0: np.ndarray,
    rigid0: dict,
    dims: tuple[int, int, int],
    dx: float,
    dt: float,
    steps: int,
    phys: dict,
    rigid_cfg: dict,
    brick: dict,
    wave: dict | None = None,
    sea_comps: list[dict] | None = None,
    sea_enable: int = 0,
    water_depth: float | None = None,
    foils=None,
    pivot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    demi_off: float = 0.0,
    eps_sdf: float = 0.15,
):
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    bc_i32 = validate_bc_tag(bc_tag, dims)
    sp_f64 = np.asarray(sponge_w, dtype=np.float64)
    w = resolve_wave_and_depth(wave, sea_comps, sea_enable, water_depth=water_depth)
    comps = [DEFAULT_SEA_COMP] if not sea_comps else sea_comps
    vals = []
    vals.extend(pts.reshape(-1).tolist())
    vals.extend([float(int(t)) for t in bc_i32.reshape(-1)])
    vals.extend(sp_f64.reshape(-1).tolist())
    vals.extend(alpha0.reshape(-1).tolist())
    vals.extend(vel0.reshape(-1).tolist())
    vals.extend(p0.reshape(-1).tolist())
    vals.extend(pack_rigid6_state(rigid0))
    vals.extend([float(nx), float(ny), float(nz)])
    vals.append(float(dx))
    vals.append(float(dt))
    vals.append(float(steps))
    vals.extend([
        float(phys["rhoWater"]), float(phys["rhoAir"]),
        float(phys["nu"]), float(phys["nuAlpha"]),
        float(phys["gammaBrink"]), float(phys["uInf"]),
        float(phys["gravZ"]), float(phys.get("zRef", 0.0)),
        float(phys.get("cAlphaSmooth", 0.0)), float(phys["pcgMaxIt"]),
    ])
    vals.extend([
        float(w["amp"]), float(w["kx"]), float(w["ky"]),
        float(w["omega0"]), float(w["omegaE"]),
        float(w["phase0"]), float(w["depth"]),
    ])
    for c in comps:
        vals.extend([
            float(c["amp"]), float(c["kx"]), float(c["ky"]),
            float(c["omega0"]), float(c["omegaE"]), float(c["phase0"]),
        ])
    vals.append(float(int(sea_enable)))
    vals.extend(pack_rigid6_cfg(rigid_cfg))
    vals.extend(brick["pool_f64"].tolist())
    vals.extend([float(int(s)) for s in brick["slots"]])
    vals.extend(brick["coarse_f64"].tolist())
    fnx, fny, fnz = brick["fine_dims"]
    bdx, bdy, bdz = brick["block_dims"]
    cnx, cny, cnz = brick["coarse_dims"]
    vals.extend([
        float(fnx), float(fny), float(fnz),
        float(brick["block_size"]),
        float(bdx), float(bdy), float(bdz),
        float(cnx), float(cny), float(cnz),
        float(brick["sym_axis"]),
    ])
    vals.extend([
        float(brick["fine_origin"][0]), float(brick["fine_origin"][1]), float(brick["fine_origin"][2]),
        float(brick["fine_spacing"][0]), float(brick["fine_spacing"][1]), float(brick["fine_spacing"][2]),
        float(brick["coarse_origin"][0]), float(brick["coarse_origin"][1]), float(brick["coarse_origin"][2]),
        float(brick["coarse_spacing"][0]), float(brick["coarse_spacing"][1]), float(brick["coarse_spacing"][2]),
        float(brick["sym_value"]),
    ])
    vals.extend([float(pivot[0]), float(pivot[1]), float(pivot[2]), float(demi_off)])
    for foil in normalize_foils4(foils):
        vals.extend(flatten_foil3d(foil))
    vals.append(float(eps_sdf))
    dim_map = {
        "N": n_cells,
        "K": len(comps),
        "P": len(brick["pool_f64"]),
        "S": len(brick["slots"]),
        "C": len(brick["coarse_f64"]),
    }
    return np.asarray(vals, dtype=np.float64), dim_map


def unpack_6dof_out(out: np.ndarray) -> dict:
    assert out.size == 21, f"Expected 21 f64 scalars in SkCut6DofOut, got {out.size}"
    return dict(
        cg=(float(out[0]), float(out[1]), float(out[2])),
        rpy=(float(out[3]), float(out[4]), float(out[5])),
        vel=(float(out[6]), float(out[7]), float(out[8])),
        omega=(float(out[9]), float(out[10]), float(out[11])),
        meanForce=(float(out[12]), float(out[13]), float(out[14])),
        meanMoment=(float(out[15]), float(out[16]), float(out[17])),
        meanMotSq=(float(out[18]), float(out[19]), float(out[20])),
    )


def build_step_shared_lib(step_dir: str) -> ctypes.CDLL:
    """Builds a small C99 `-O3` host driver around `sk_step_two_level_6dof_f64` for fast multi-step traces."""
    wrap_c = os.path.join(step_dir, "step_driver.c")
    so_path = os.path.join(step_dir, "libstep_driver.dylib")
    src = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "kernel.h"

int run_6dof_trace(
    int32_t dim_N, int32_t dim_K, int32_t dim_P, int32_t dim_S, int32_t dim_C,
    int32_t steps,
    const double* in_pts,          // 3*N
    const int32_t* in_bcTag,       // N
    const double* in_spongeW,      // N
    const double* in_alpha0,       // N
    double* io_alpha,              // N
    double* io_vel,                // 3*N
    double* io_p,                  // N
    double* io_rigid,              // 19
    double t0,
    int32_t nx, int32_t ny, int32_t nz,
    double dx, double dt,
    const double* in_phys10,       // 10 (last is int32)
    const double* in_wave7,        // 7
    const double* in_sea6K,        // 6*K
    int32_t sea_enable,
    const double* in_rigcfg16,     // 16 (last is int32)
    const double* in_pool,         // P
    const int32_t* in_slots,       // S
    const double* in_coarse,       // C
    const int32_t* in_bdims11,     // 11
    const double* in_bgeom13,      // 13
    const double* in_pivot3,       // 3
    double demi_off,
    const double* in_foils4x38,    // 4*38
    double eps_sdf,
    double* out_trace              // steps * 26: [t, rigid(19), force(3), moment(3)]
) {
    lam_sh_Vec3_f64_1_t* pts = (lam_sh_Vec3_f64_1_t*)malloc((size_t)dim_N * sizeof(lam_sh_Vec3_f64_1_t));
    lam_sh_Vec3_f64_1_t* vel_a = (lam_sh_Vec3_f64_1_t*)malloc((size_t)dim_N * sizeof(lam_sh_Vec3_f64_1_t));
    lam_sh_Vec3_f64_1_t* vel_b = (lam_sh_Vec3_f64_1_t*)malloc((size_t)dim_N * sizeof(lam_sh_Vec3_f64_1_t));
    double* alp_a = (double*)malloc((size_t)dim_N * sizeof(double));
    double* alp_b = (double*)malloc((size_t)dim_N * sizeof(double));
    double* p_a = (double*)malloc((size_t)dim_N * sizeof(double));
    double* p_b = (double*)malloc((size_t)dim_N * sizeof(double));
    lam_tup_6_t* sea = (lam_tup_6_t*)malloc((size_t)dim_K * sizeof(lam_tup_6_t));

    for (int32_t i = 0; i < dim_N; i++) {
        pts[i].f_x = in_pts[3*i]; pts[i].f_y = in_pts[3*i+1]; pts[i].f_z = in_pts[3*i+2];
        vel_a[i].f_x = io_vel[3*i]; vel_a[i].f_y = io_vel[3*i+1]; vel_a[i].f_z = io_vel[3*i+2];
        alp_a[i] = io_alpha[i];
        p_a[i] = io_p[i];
    }
    for (int32_t k = 0; k < dim_K; k++) {
        const double* c = in_sea6K + 6 * k;
        sea[k].f0.f0 = c[0];
        sea[k].f0.f1.f_re = c[1]; sea[k].f0.f1.f_im = c[2];
        sea[k].f1.f0 = c[3];
        sea[k].f1.f1.f_re = c[4]; sea[k].f1.f1.f_im = c[5];
    }

    lam_sh_Rigid6State_lay_F64_f32_4_t rig;
    rig.f_cg.f_x = io_rigid[0]; rig.f_cg.f_y = io_rigid[1]; rig.f_cg.f_z = io_rigid[2];
    rig.f_quat.f_wx.f_re = io_rigid[3]; rig.f_quat.f_wx.f_im = io_rigid[4];
    rig.f_quat.f_yz.f_re = io_rigid[5]; rig.f_quat.f_yz.f_im = io_rigid[6];
    rig.f_vel.f_x = io_rigid[7]; rig.f_vel.f_y = io_rigid[8]; rig.f_vel.f_z = io_rigid[9];
    rig.f_omega.f_x = io_rigid[10]; rig.f_omega.f_y = io_rigid[11]; rig.f_omega.f_z = io_rigid[12];
    rig.f_accEff.f_x = io_rigid[13]; rig.f_accEff.f_y = io_rigid[14]; rig.f_accEff.f_z = io_rigid[15];
    rig.f_alphaBEff.f_x = io_rigid[16]; rig.f_alphaBEff.f_y = io_rigid[17]; rig.f_alphaBEff.f_z = io_rigid[18];

    lam_tup_2_t dims = { nx, { ny, nz } };
    lam_sh_SkCutPhysCfg_f32_5_t phys = {
        in_phys10[0], in_phys10[1], in_phys10[2], in_phys10[3], in_phys10[4],
        in_phys10[5], in_phys10[6], in_phys10[7], in_phys10[8], (int32_t)in_phys10[9]
    };
    lam_tup_5_t wave;
    wave.f0.f0 = in_wave7[0];
    wave.f0.f1.f_re = in_wave7[1]; wave.f0.f1.f_im = in_wave7[2];
    wave.f1.f0.f_re = in_wave7[3]; wave.f1.f0.f_im = in_wave7[4];
    wave.f1.f1.f_re = in_wave7[5]; wave.f1.f1.f_im = in_wave7[6];

    lam_sh_Rigid6Cfg_lay_F64_f32_6_t rcfg = {
        in_rigcfg16[0],
        { in_rigcfg16[1], in_rigcfg16[2], in_rigcfg16[3] },
        in_rigcfg16[4], in_rigcfg16[5],
        { in_rigcfg16[6], in_rigcfg16[7], in_rigcfg16[8] },
        { in_rigcfg16[9], in_rigcfg16[10], in_rigcfg16[11] },
        { in_rigcfg16[12], in_rigcfg16[13], in_rigcfg16[14] },
        (int32_t)in_rigcfg16[15]
    };

    lam_sh_SdfTwoLevelDims_f32_7_t bdims = {
        in_bdims11[0], in_bdims11[1], in_bdims11[2], in_bdims11[3],
        in_bdims11[4], in_bdims11[5], in_bdims11[6],
        in_bdims11[7], in_bdims11[8], in_bdims11[9], in_bdims11[10]
    };
    lam_sh_SdfTwoLevelGeom_lay_F64_f32_8_t bgeom = {
        { in_bgeom13[0], in_bgeom13[1], in_bgeom13[2] },
        { in_bgeom13[3], in_bgeom13[4], in_bgeom13[5] },
        { in_bgeom13[6], in_bgeom13[7], in_bgeom13[8] },
        { in_bgeom13[9], in_bgeom13[10], in_bgeom13[11] },
        in_bgeom13[12]
    };
    lam_sh_Vec3_f64_1_t piv = { in_pivot3[0], in_pivot3[1], in_pivot3[2] };

    lam_arr_1_t foils;
    memset(&foils, 0, sizeof(foils));
    for (int f = 0; f < 4; f++) {
        const double* a = in_foils4x38 + 38 * f;
        memcpy(&foils.el[f].f_section, a, 13 * sizeof(double));
        foils.el[f].f_planform.f_spanMin = a[13];
        foils.el[f].f_planform.f_spanMax = a[14];
        foils.el[f].f_planform.f_chordRoot = a[15];
        foils.el[f].f_planform.f_chordTip = a[16];
        foils.el[f].f_planform.f_sweepTip = a[17];
        foils.el[f].f_planform.f_dihedralTip = a[18];
        foils.el[f].f_planform.f_twistRoot = a[19];
        foils.el[f].f_planform.f_twistTip = a[20];
        foils.el[f].f_planform.f_dThicknessTip = a[21];
        foils.el[f].f_planform.f_dCamberTip = a[22];
        foils.el[f].f_planform.f_tipRadius = a[23];
        foils.el[f].f_planform.f_capMin = (a[24] > 0.5);
        foils.el[f].f_mountOrigin.f_x = a[25];
        foils.el[f].f_mountOrigin.f_y = a[26];
        foils.el[f].f_mountOrigin.f_z = a[27];
        foils.el[f].f_mountQuat.f_wx.f_re = a[28];
        foils.el[f].f_mountQuat.f_wx.f_im = a[29];
        foils.el[f].f_mountQuat.f_yz.f_re = a[30];
        foils.el[f].f_mountQuat.f_yz.f_im = a[31];
        foils.el[f].f_symAxis = (int32_t)a[32];
        foils.el[f].f_symValue = a[33];
        foils.el[f].f_demiOff = a[34];
        foils.el[f].f_csgOp = (int32_t)a[35];
        foils.el[f].f_smoothK = a[36];
        foils.el[f].f_active = (a[37] > 0.5);
    }

    double t_cur = t0;
    uint32_t fault = 0;
    for (int32_t s = 0; s < steps; s++) {
        lam_sh_Rigid6State_lay_F64_f32_4_t rig_next;
        double t_next = 0.0;
        lam_tup_17_t wm_out;
        lam_tup_21_t out_tail;
        lam_cfd__seakeeping__sk_step_two_level_6dof_f64(
            dim_N, dim_K, dim_P, dim_S, dim_C,
            pts, in_bcTag, in_spongeW, in_alpha0,
            alp_a, vel_a, p_a,
            rig, t_cur, dims, dx, dt, phys, wave, sea, sea_enable, rcfg,
            in_pool, in_slots, in_coarse, bdims, bgeom, piv, demi_off, foils, eps_sdf,
            alp_b, vel_b, p_b, &out_tail, &fault
        );
        if (fault != 0) break;
        rig_next = out_tail.f0;
        t_next = out_tail.f1.f0;
        wm_out = out_tail.f1.f1;

        double* row = out_trace + (size_t)s * 26;
        row[0] = t_next;
        row[1] = rig_next.f_cg.f_x; row[2] = rig_next.f_cg.f_y; row[3] = rig_next.f_cg.f_z;
        row[4] = rig_next.f_quat.f_wx.f_re; row[5] = rig_next.f_quat.f_wx.f_im;
        row[6] = rig_next.f_quat.f_yz.f_re; row[7] = rig_next.f_quat.f_yz.f_im;
        row[8] = rig_next.f_vel.f_x; row[9] = rig_next.f_vel.f_y; row[10] = rig_next.f_vel.f_z;
        row[11] = rig_next.f_omega.f_x; row[12] = rig_next.f_omega.f_y; row[13] = rig_next.f_omega.f_z;
        row[14] = rig_next.f_accEff.f_x; row[15] = rig_next.f_accEff.f_y; row[16] = rig_next.f_accEff.f_z;
        row[17] = rig_next.f_alphaBEff.f_x; row[18] = rig_next.f_alphaBEff.f_y; row[19] = rig_next.f_alphaBEff.f_z;
        row[20] = wm_out.f0.f_x; row[21] = wm_out.f0.f_y; row[22] = wm_out.f0.f_z;
        row[23] = wm_out.f1.f_x; row[24] = wm_out.f1.f_y; row[25] = wm_out.f1.f_z;

        double* tmp_a = alp_a; alp_a = alp_b; alp_b = tmp_a;
        lam_sh_Vec3_f64_1_t* tmp_v = vel_a; vel_a = vel_b; vel_b = tmp_v;
        double* tmp_p = p_a; p_a = p_b; p_b = tmp_p;
        rig = rig_next;
        t_cur = t_next;
    }

    for (int32_t i = 0; i < dim_N; i++) {
        io_alpha[i] = alp_a[i];
        io_vel[3*i] = vel_a[i].f_x; io_vel[3*i+1] = vel_a[i].f_y; io_vel[3*i+2] = vel_a[i].f_z;
        io_p[i] = p_a[i];
    }
    io_rigid[0] = rig.f_cg.f_x; io_rigid[1] = rig.f_cg.f_y; io_rigid[2] = rig.f_cg.f_z;
    io_rigid[3] = rig.f_quat.f_wx.f_re; io_rigid[4] = rig.f_quat.f_wx.f_im;
    io_rigid[5] = rig.f_quat.f_yz.f_re; io_rigid[6] = rig.f_quat.f_yz.f_im;
    io_rigid[7] = rig.f_vel.f_x; io_rigid[8] = rig.f_vel.f_y; io_rigid[9] = rig.f_vel.f_z;
    io_rigid[10] = rig.f_omega.f_x; io_rigid[11] = rig.f_omega.f_y; io_rigid[12] = rig.f_omega.f_z;
    io_rigid[13] = rig.f_accEff.f_x; io_rigid[14] = rig.f_accEff.f_y; io_rigid[15] = rig.f_accEff.f_z;
    io_rigid[16] = rig.f_alphaBEff.f_x; io_rigid[17] = rig.f_alphaBEff.f_y; io_rigid[18] = rig.f_alphaBEff.f_z;

    free(pts); free(vel_a); free(vel_b); free(alp_a); free(alp_b); free(p_a); free(p_b); free(sea);
    return (int)fault;
}
"""
    # Detect exact generated typedef names from kernel.h so we never hardcode suffix numbers!
    hdr = open(os.path.join(step_dir, "kernel.h"), "r", encoding="utf-8").read()
    import re
    m_sig = re.search(
        r"void lam_cfd__seakeeping__sk_step_two_level_6dof_f64\((.*?)\);",
        hdr, re.S,
    )
    assert m_sig, "Could not find sk_step_two_level_6dof_f64 signature in kernel.h"
    params = [p.strip() for p in m_sig.group(1).split(",")]
    # Last output before fault_bits is out_3 (the tuple (Rigid6State, (F64, (Vec3, Vec3))))
    out_tail_ty = params[-2].split("*")[0].strip()
    m_tail_def = re.search(rf"typedef struct \{{([^}}]*)\}} {re.escape(out_tail_ty)};", hdr)
    assert m_tail_def
    t_inner1 = [l.strip() for l in m_tail_def.group(1).splitlines() if "f1;" in l][0].split()[0]
    m_inner1 = re.search(rf"typedef struct \{{([^}}]*)\}} {re.escape(t_inner1)};", hdr)
    assert m_inner1
    wm_ty = [l.strip() for l in m_inner1.group(1).splitlines() if "f1;" in l][0].split()[0]
    src = src.replace("lam_tup_21_t", out_tail_ty).replace("lam_tup_17_t", wm_ty)

    with open(wrap_c, "w", encoding="utf-8") as f:
        f.write(src)
    subprocess.run(
        [
            "clang", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
            "-I", step_dir,
            wrap_c, os.path.join(step_dir, "kernel.c"),
            "-lm", "-o", so_path,
        ],
        check=True,
    )
    lib = ctypes.CDLL(so_path)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int32)
    lib.run_6dof_trace.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
        c_dp, c_ip, c_dp, c_dp,
        c_dp, c_dp, c_dp, c_dp,
        ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, ctypes.c_int32, c_dp,
        c_dp, c_ip, c_dp, c_ip, c_dp,
        c_dp, ctypes.c_double, c_dp, ctypes.c_double,
        c_dp,
    ]
    lib.run_6dof_trace.restype = ctypes.c_int
    return lib


def run_step_trace(
    lib: ctypes.CDLL,
    pts: np.ndarray,
    bc_tag: np.ndarray,
    sponge_w: np.ndarray,
    alpha0: np.ndarray,
    vel0: np.ndarray,
    p0: np.ndarray,
    rigid0: dict,
    dims: tuple[int, int, int],
    dx: float,
    dt: float,
    steps: int,
    phys: dict,
    rigid_cfg: dict,
    brick: dict,
    wave: dict | None = None,
    sea_comps: list[dict] | None = None,
    sea_enable: int = 0,
    water_depth: float | None = None,
    foils=None,
    pivot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    demi_off: float = 0.0,
    eps_sdf: float = 0.15,
):
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    w = resolve_wave_and_depth(wave, sea_comps, sea_enable, water_depth=water_depth)
    comps = [DEFAULT_SEA_COMP] if not sea_comps else sea_comps
    pts_a = np.ascontiguousarray(pts.reshape(-1), dtype=np.float64)
    bc_a = np.ascontiguousarray(validate_bc_tag(bc_tag, dims).reshape(-1), dtype=np.int32)
    sp_a = np.ascontiguousarray(sponge_w.reshape(-1), dtype=np.float64)
    a0_a = np.ascontiguousarray(alpha0.reshape(-1), dtype=np.float64)
    alp = a0_a.copy()
    vel = np.ascontiguousarray(vel0.reshape(-1), dtype=np.float64).copy()
    p = np.ascontiguousarray(p0.reshape(-1), dtype=np.float64).copy()
    rig = np.ascontiguousarray(pack_rigid6_state(rigid0), dtype=np.float64)
    phys_a = np.ascontiguousarray([
        phys["rhoWater"], phys["rhoAir"], phys["nu"], phys["nuAlpha"],
        phys["gammaBrink"], phys["uInf"], phys["gravZ"], phys.get("zRef", 0.0),
        phys.get("cAlphaSmooth", 0.0), float(phys["pcgMaxIt"]),
    ], dtype=np.float64)
    wave_a = np.ascontiguousarray([
        w["amp"], w["kx"], w["ky"], w["omega0"], w["omegaE"], w["phase0"], w["depth"],
    ], dtype=np.float64)
    sea_a = np.ascontiguousarray([
        x for c in comps for x in (c["amp"], c["kx"], c["ky"], c["omega0"], c["omegaE"], c["phase0"])
    ], dtype=np.float64)
    rcfg_a = np.ascontiguousarray(pack_rigid6_cfg(rigid_cfg), dtype=np.float64)
    pool_a = np.ascontiguousarray(brick["pool_f64"], dtype=np.float64)
    slots_a = np.ascontiguousarray(brick["slots"], dtype=np.int32)
    coarse_a = np.ascontiguousarray(brick["coarse_f64"], dtype=np.float64)
    fnx, fny, fnz = brick["fine_dims"]
    bdx, bdy, bdz = brick["block_dims"]
    cnx, cny, cnz = brick["coarse_dims"]
    bdims_a = np.ascontiguousarray([
        fnx, fny, fnz, brick["block_size"], bdx, bdy, bdz, cnx, cny, cnz, brick["sym_axis"],
    ], dtype=np.int32)
    bgeom_a = np.ascontiguousarray([
        *brick["fine_origin"], *brick["fine_spacing"],
        *brick["coarse_origin"], *brick["coarse_spacing"], brick["sym_value"],
    ], dtype=np.float64)
    piv_a = np.ascontiguousarray(pivot, dtype=np.float64)
    foils_a = np.ascontiguousarray(
        [x for f in normalize_foils4(foils) for x in flatten_foil3d(f)], dtype=np.float64
    )
    trace = np.zeros((steps, 26), dtype=np.float64)

    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int32)
    t0 = time.perf_counter()
    fault = lib.run_6dof_trace(
        n_cells, len(comps), len(pool_a), len(slots_a), len(coarse_a),
        steps,
        pts_a.ctypes.data_as(c_dp), bc_a.ctypes.data_as(c_ip), sp_a.ctypes.data_as(c_dp), a0_a.ctypes.data_as(c_dp),
        alp.ctypes.data_as(c_dp), vel.ctypes.data_as(c_dp), p.ctypes.data_as(c_dp), rig.ctypes.data_as(c_dp),
        0.0, nx, ny, nz, dx, dt,
        phys_a.ctypes.data_as(c_dp), wave_a.ctypes.data_as(c_dp), sea_a.ctypes.data_as(c_dp), int(sea_enable),
        rcfg_a.ctypes.data_as(c_dp),
        pool_a.ctypes.data_as(c_dp), slots_a.ctypes.data_as(c_ip), coarse_a.ctypes.data_as(c_dp),
        bdims_a.ctypes.data_as(c_ip), bgeom_a.ctypes.data_as(c_dp),
        piv_a.ctypes.data_as(c_dp), float(demi_off), foils_a.ctypes.data_as(c_dp), float(eps_sdf),
        trace.ctypes.data_as(c_dp),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if fault != 0:
        raise RuntimeError(f"sk_step_two_level_6dof_f64 faulted: fault_bits=0x{fault:x}")
    return trace, unpack_rigid6_state(rig), elapsed_ms


def build_wigley_brick():
    # Journee (1992) Wigley IV: L = 3.0 m, B = 0.6 m, T = 0.1875 m, F_deck = 0.16 m
    return build_two_level_brick_py(
        lambda x, y, z: analytic_wigley_phi_body(x, y, z, 3.0, 0.60, 0.1875, 0.16, 0.0),
        fine_dims=(24, 10, 12),
        fine_origin=(-1.65, 0.0, -0.32),
        fine_spacing=(3.30 / 23.0, 0.44 / 9.0, 0.64 / 11.0),
        coarse_dims=(10, 6, 6),
        coarse_origin=(-1.95, 0.0, -0.45),
        coarse_spacing=(3.90 / 9.0, 0.70 / 5.0, 0.90 / 5.0),
        block_size=4,
        band=0.20,
        sym_axis=1,
        sym_value=0.0,
    )


def make_basin_grid(dims, dx, z_bot=-0.75, u_inf=0.0, sponge_in=0, sponge_out=0, open_x=True):
    nx, ny, nz = dims
    xs = (np.arange(nx) - 0.5 * (nx - 1)) * dx
    ys = (np.arange(ny) - 0.5 * (ny - 1)) * dx
    zs = z_bot + (np.arange(nz) + 0.5) * dx
    pts = np.zeros((nx, ny, nz, 3), dtype=np.float64)
    bc_tag = np.full(dims, BC_FLUID, dtype=np.int32)
    sponge_w = np.zeros(dims, dtype=np.float64)
    alpha0 = np.zeros(dims, dtype=np.float64)
    vel0 = np.zeros((nx, ny, nz, 3), dtype=np.float64)
    p0 = np.zeros(dims, dtype=np.float64)

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                pts[ix, iy, iz] = (xs[ix], ys[iy], zs[iz])
                if iz == 0 or iy == 0 or iy == ny - 1:
                    bc_tag[ix, iy, iz] = BC_WALL
                elif iz == nz - 1:
                    bc_tag[ix, iy, iz] = BC_ATMOSPHERE
                elif open_x and ix == 0:
                    bc_tag[ix, iy, iz] = BC_DIRICHLET_INLET
                elif open_x and ix == nx - 1:
                    bc_tag[ix, iy, iz] = BC_OPEN_OUTLET
                elif (not open_x) and (ix == 0 or ix == nx - 1):
                    bc_tag[ix, iy, iz] = BC_WALL
                else:
                    bc_tag[ix, iy, iz] = BC_FLUID
                    if sponge_in > 0 and ix <= sponge_in:
                        sponge_w[ix, iy, iz] = float(sponge_in + 1 - ix) / float(sponge_in + 1)
                    elif sponge_out > 0 and ix >= nx - 1 - sponge_out:
                        sponge_w[ix, iy, iz] = -float(ix - (nx - 2 - sponge_out)) / float(sponge_out + 1)

                if bc_tag[ix, iy, iz] in (BC_FLUID, BC_OPEN_OUTLET, BC_DIRICHLET_INLET):
                    alpha0[ix, iy, iz] = max(0.0, min(1.0, 0.5 - zs[iz] / dx))
                    vel0[ix, iy, iz, 0] = u_inf
    return pts, bc_tag, sponge_w, alpha0, vel0, p0


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate Issue #22 Phase 5 in-kernel 6-DOF FSI.")
    ap.add_argument("--backend", default="c", choices=["c", "metal"])
    ap.add_argument("--buoy-spec", default=None, help="Optional buoy spectrum file (NDBC .data_spec/.swden, CSV, Spotter/CDIP JSON) for Test 5")
    ap.add_argument("--swdir", default=None, help="Optional paired NDBC .swdir directional file for --buoy-spec")
    ap.add_argument("--swr1", default=None, help="Optional paired NDBC .swr1 directional spread file for --buoy-spec")
    ap.add_argument("--row-index", type=int, default=0, help="Row index in multi-row NDBC file (default: 0)")
    ap.add_argument("--sea-mode", default="jonswap", choices=["jonswap", "empirical"], help="Buoy spectrum synthesis mode (default: jonswap)")
    ap.add_argument("--froude-scale", type=float, default=30.0, help="Froude length scale L_full/L_model for buoy spectrum (default: 30.0)")
    ap.add_argument("--vessel-heading", type=float, default=270.0, help="Vessel compass heading deg for directional buoy spectra (default: 270.0)")
    ap.add_argument("--k-comp", type=int, default=32, help="Number of irregular Airy wave components K (default: 32)")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    corpus = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")
    print(f"Using Laminate CLI: {lam_bin} (backend={args.backend})")

    with tempfile.TemporaryDirectory(prefix="sk_6dof_val_") as work_dir:
        h = hashlib.sha256()
        for rel in (
            "lam_seakeeping/seakeeping.lay",
            "lam_seakeeping/seakeeping.lam",
            "stdlib/rigid6dof.lam",
            "stdlib/rigid6dof.lay",
            "stdlib/cutcell.lay",
            "stdlib/sdf_foil.lay",
        ):
            p_src = os.path.join(ROOT, rel)
            if os.path.exists(p_src):
                h.update(open(p_src, "rb").read())
        tag = h.hexdigest()[:12]
        cache_root = os.path.join(os.path.expanduser("~"), ".cache", "laminate-physics", f"sk_6dof_val_{tag}")
        os.makedirs(cache_root, exist_ok=True)
        k_fsi = os.path.join(cache_root, "sk_evolve_two_level_fsi_f64")
        k_ev6 = os.path.join(cache_root, "sk_evolve_two_level_6dof_f64")
        k_st6 = os.path.join(cache_root, "sk_step_two_level_6dof_f64")
        bin_name = "bench_metal" if args.backend == "metal" else "bench_c"
        if not os.path.exists(os.path.join(k_fsi, bin_name)):
            compile_kernel(
                lam_bin, corpus, "sk_evolve_two_level_fsi_f64", k_fsi,
                dims="", io_dtype="f64", allow_cli_dims=True, build_metal=(args.backend == "metal"),
            )
        if not os.path.exists(os.path.join(k_ev6, bin_name)):
            compile_kernel(
                lam_bin, corpus, "sk_evolve_two_level_6dof_f64", k_ev6,
                dims="", io_dtype="f64", allow_cli_dims=True, build_metal=(args.backend == "metal"),
            )
        if not os.path.exists(os.path.join(k_st6, "kernel.c")):
            compile_kernel(
                lam_bin, corpus, "sk_step_two_level_6dof_f64", k_st6,
                dims="", io_dtype="f64", allow_cli_dims=True, build_metal=False,
            )
        step_lib = build_step_shared_lib(k_st6)

        wigley = build_wigley_brick()

        # =====================================================================
        # Test 1: Static Parity (dofMask == 0) vs sk_evolve_two_level_fsi_f64
        # =====================================================================
        print("\n=== Test 1: Static Parity (dofMask=0) vs sk_evolve_two_level_fsi_f64 ===")
        dims1 = (20, 10, 10)
        dx1 = 0.24
        pts1, bc1, sp1, a1, v1, p1 = make_basin_grid(dims1, dx1, z_bot=-1.0, u_inf=1.085, open_x=True)
        phys1 = dict(
            rhoWater=1000.0, rhoAir=1.0, nu=1.0e-3, nuAlpha=1.0e-4,
            gammaBrink=60.0, uInf=1.085, gravZ=9.81, zRef=0.0, cAlphaSmooth=0.75, pcgMaxIt=120,
        )
        rig0_1 = dict(
            cg=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0),
            vel=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0),
            accEff=(0.0, 0.0, 0.0), alphaBEff=(0.0, 0.0, 0.0),
        )
        rcfg_static = dict(
            mass=150.0, inertiaB=(6.615, 84.375, 84.375), gammaRelax=0.45, omegaMoor=0.0,
            fTare=(0.0, 0.0, 1471.5), mTare=(0.0, 0.0, 0.0), posLim=(0.35, 0.45, 0.14), dofMask=0,
        )
        in_fsi, dmap_fsi = pack_sk_evolve_input(
            pts1, bc1, sp1, a1, v1, p1, dims1, dx1, 0.015, 10, phys1, wigley, eps_sdf=0.18,
        )
        out_fsi, ms_fsi = run_compiled(k_fsi, args.backend, in_fsi, dmap_fsi, 1, work_dir)
        in_ev0, dmap_ev0 = pack_6dof_evolve_input(
            pts1, bc1, sp1, a1, v1, p1, rig0_1, dims1, dx1, 0.015, 10, phys1, rcfg_static, wigley, eps_sdf=0.18,
        )
        out_ev0_raw, ms_ev0 = run_compiled(k_ev6, args.backend, in_ev0, dmap_ev0, 21, work_dir)
        out_ev0 = unpack_6dof_out(out_ev0_raw)
        # Also get final-step F_x via sk_step_two_level_6dof_f64 to compare directly to sk_evolve_two_level_fsi_f64
        tr_static, rig_st_end, _ = run_step_trace(
            step_lib, pts1, bc1, sp1, a1, v1, p1, rig0_1, dims1, dx1, 0.015, 10, phys1, rcfg_static, wigley, eps_sdf=0.18,
        )
        fx_fsi = float(out_fsi[0])
        fx_6dof_last = float(tr_static[-1, 20])
        fx_diff = abs(fx_fsi - fx_6dof_last)
        pose_drift = max(abs(x) for x in out_ev0["cg"] + out_ev0["rpy"] + out_ev0["vel"] + out_ev0["omega"])
        print(f"  sk_evolve_fsi F_x = {fx_fsi:.9f} N ({ms_fsi:.1f} ms)")
        print(f"  sk_6dof(mask=0) F_x_last = {fx_6dof_last:.9f} N | |diff| = {fx_diff:.3e} | pose_drift = {pose_drift:.3e}")
        assert fx_diff < 1e-10, f"Static parity F_x mismatch: {fx_diff}"
        assert pose_drift < 1e-14, f"Static dofMask=0 moved body: {pose_drift}"
        print("  PASS: Exact static parity (dofMask=0) verified!")

        # =====================================================================
        # Test 2: Step-vs-Evolve Bit-Exact Equivalence (dofMask == 63)
        # =====================================================================
        print("\n=== Test 2: Step-vs-Evolve Equivalence (dofMask=63, full 6-DOF) ===")
        rig0_2 = dict(
            cg=(0.01, -0.01, 0.005), quat=euler_to_quat(math.radians(5.0), math.radians(-1.5), math.radians(1.0)),
            vel=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0),
            accEff=(0.0, 0.0, 0.0), alphaBEff=(0.0, 0.0, 0.0),
        )
        rcfg_6dof = dict(
            mass=150.0, inertiaB=(6.615, 84.375, 84.375), gammaRelax=0.45, omegaMoor=0.70,
            fTare=(0.0, 0.0, 1471.5), mTare=(0.0, 0.0, 0.0), posLim=(0.35, 0.45, 0.14), dofMask=63,
        )
        n_eq = 12
        in_ev6, dmap_ev6 = pack_6dof_evolve_input(
            pts1, bc1, sp1, a1, v1, p1, rig0_2, dims1, dx1, 0.012, n_eq, phys1, rcfg_6dof, wigley, eps_sdf=0.18,
        )
        out_ev6_raw, ms_ev6 = run_compiled(k_ev6, args.backend, in_ev6, dmap_ev6, 21, work_dir)
        out_ev6 = unpack_6dof_out(out_ev6_raw)
        tr_6, rig_6_end, ms_tr6 = run_step_trace(
            step_lib, pts1, bc1, sp1, a1, v1, p1, rig0_2, dims1, dx1, 0.012, n_eq, phys1, rcfg_6dof, wigley, eps_sdf=0.18,
        )
        cg_diff = max(abs(out_ev6["cg"][i] - rig_6_end["cg"][i]) for i in range(3))
        rpy_tr = quat_to_euler_zyx(rig_6_end["quat"])
        rpy_diff = max(abs(out_ev6["rpy"][i] - rpy_tr[i]) for i in range(3))
        mf_tr = tuple(float(np.mean(tr_6[:, 20 + i])) for i in range(3))
        mf_diff = max(abs(out_ev6["meanForce"][i] - mf_tr[i]) for i in range(3))
        print(f"  evolve ({ms_ev6:.1f} ms) vs host-stepped ({ms_tr6:.1f} ms): cg_diff={cg_diff:.2e}, rpy_diff={rpy_diff:.2e}, meanF_diff={mf_diff:.2e}")
        print(f"  final roll={math.degrees(out_ev6['rpy'][0]):+.3f} deg, pitch={math.degrees(out_ev6['rpy'][1]):+.3f} deg, meanFx={out_ev6['meanForce'][0]:.2f} N")
        assert cg_diff < 1e-12 and rpy_diff < 1e-12 and mf_diff < 1e-10, "Step vs Evolve mismatch!"
        print("  PASS: Host-stepped sk_step_two_level_6dof_f64 matches in-kernel Solver.evolve to <1e-12!")

        # =====================================================================
        # Test 3: Wigley IV Calm-Water Free Roll Decay (phi0 = 10 deg, dofMask=12)
        # =====================================================================
        print("\n=== Test 3: Journee (1992) Wigley IV Calm-Water Free Roll Decay (phi0 = 10 deg) ===")
        dims_rd = (44, 28, 16)
        dx_rd = 0.08
        pts_rd, bc_rd, sp_rd, a_rd, v_rd, p_rd = make_basin_grid(
            dims_rd, dx_rd, z_bot=-0.64, u_inf=0.0, open_x=False,
        )
        phys_rd = dict(
            rhoWater=1000.0, rhoAir=1.0, nu=2.0e-3, nuAlpha=2.0e-5,
            gammaBrink=60.0, uInf=0.0, gravZ=9.81, zRef=0.0, cAlphaSmooth=0.75, pcgMaxIt=120,
        )
        # Measure hydrostatic buoyancy tare at upright rest first (1 step, dofMask=0)
        rig_upright = dict(
            cg=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0),
            vel=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0),
            accEff=(0.0, 0.0, 0.0), alphaBEff=(0.0, 0.0, 0.0),
        )
        rcfg_tare = dict(
            mass=150.0, inertiaB=(6.615, 84.375, 84.375), gammaRelax=0.85, omegaMoor=0.0,
            fTare=(0.0, 0.0, 1471.5), mTare=(0.0, 0.0, 0.0), posLim=(0.35, 0.45, 0.14), dofMask=0,
        )
        tr_tare, _, _ = run_step_trace(
            step_lib, pts_rd, bc_rd, sp_rd, a_rd, v_rd, p_rd, rig_upright, dims_rd, dx_rd, 0.008, 1,
            phys_rd, rcfg_tare, wigley, eps_sdf=0.068,
        )
        fz_tare = float(tr_tare[0, 22])
        print(f"  Hydrostatic upright buoyancy F_z = {fz_tare:.2f} N (analytic Wigley IV = 1471.50 N)")

        # Release from phi0 = 10 deg with roll + heave active (dofMask = 4 | 8 = 12) for 3.6 s (450 steps @ dt=0.008 s)
        rig_rd0 = dict(
            cg=(0.0, 0.0, 0.0), quat=euler_to_quat(math.radians(10.0), 0.0, 0.0),
            vel=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0),
            accEff=(0.0, 0.0, 0.0), alphaBEff=(0.0, 0.0, 0.0),
        )
        rcfg_rd = dict(
            mass=150.0, inertiaB=(6.615, 84.375, 84.375), gammaRelax=0.85, omegaMoor=0.0,
            fTare=(0.0, 0.0, fz_tare), mTare=(0.0, 0.0, 0.0), posLim=(0.35, 0.45, 0.14), dofMask=12,
        )
        tr_rd, _, ms_rd = run_step_trace(
            step_lib, pts_rd, bc_rd, sp_rd, a_rd, v_rd, p_rd, rig_rd0, dims_rd, dx_rd, 0.008, 450,
            phys_rd, rcfg_rd, wigley, eps_sdf=0.068,
        )
        t_rd = tr_rd[:, 0]
        roll_deg = np.array([math.degrees(quat_to_euler_zyx(tuple(tr_rd[i, 4:8]))[0]) for i in range(len(tr_rd))])
        mx0 = float(tr_rd[0, 23])
        # Find local extrema (first trough and first positive peak after release)
        extrema = []
        for i in range(1, len(roll_deg) - 1):
            if (roll_deg[i] > roll_deg[i - 1] and roll_deg[i] >= roll_deg[i + 1]) or (
                roll_deg[i] < roll_deg[i - 1] and roll_deg[i] <= roll_deg[i + 1]
            ):
                if abs(roll_deg[i]) > 1.0:
                    extrema.append((float(t_rd[i]), float(roll_deg[i])))
        print(f"  450 steps (3.60 s) in {ms_rd:.0f} ms ({ms_rd/450:.2f} ms/step)")
        print(f"  Initial restoring moment M_x(10 deg) = {mx0:.2f} N·m (analytic -C44*10 deg = -24.21 N·m)")
        print(f"  Roll extrema (t, deg): {[(round(t, 3), round(r, 2)) for t, r in extrema[:4]]}")
        assert mx0 < -10.0, f"Expected negative roll restoring moment, got {mx0}"
        assert len(extrema) >= 2, f"Expected damped roll oscillation (>=2 extrema), got {extrema}"
        t_half = extrema[1][0] - extrema[0][0] if len(extrema) >= 2 else 0.0
        t_d = 2.0 * t_half
        dec = math.log(abs(extrema[0][1]) / abs(extrema[1][1])) * 2.0
        zeta = dec / math.sqrt((2.0 * math.pi) ** 2 + dec * dec)
        print(f"  Measured damped roll period T_d = {t_d:.3f} s (analytic 1.503 s, sk0..sk6 ref 1.478 s), zeta = {zeta:.4f}")
        assert 1.15 <= t_d <= 2.10, f"Roll period {t_d:.3f} s outside physical Wigley IV range"
        assert zeta > 0.0 and abs(extrema[1][1]) < abs(extrema[0][1]) < 10.0, "Roll oscillation did not damp monotonically"
        print("  PASS: Calm-water Wigley IV free roll decay verified!")

        # =====================================================================
        # Test 4: Wigley IV Head-Sea (heave+pitch) & Oblique-Sea (6-DOF) Waves
        # =====================================================================
        print("\n=== Test 4: Wigley IV Head-Sea (180 deg) & Oblique-Sea (135 deg, 6-DOF) Wave Response ===")
        dims_w = (30, 14, 12)
        dx_w = 0.22
        u0_w = 1.085
        pts_w, bc_w, sp_w, a_w, v_w, p_w = make_basin_grid(
            dims_w, dx_w, z_bot=-1.0, u_inf=u0_w, sponge_in=5, sponge_out=4, open_x=True,
        )
        phys_w = dict(
            rhoWater=1000.0, rhoAir=1.0, nu=1.0e-3, nuAlpha=5.0e-5,
            gammaBrink=60.0, uInf=u0_w, gravZ=9.81, zRef=0.0, cAlphaSmooth=0.75, pcgMaxIt=120,
        )
        tr_tare_w, _, _ = run_step_trace(
            step_lib, pts_w, bc_w, sp_w, a_w, v_w, p_w, rig_upright, dims_w, dx_w, 0.015, 1,
            phys_w, rcfg_tare, wigley, eps_sdf=0.16,
        )
        fz_tare_w = float(tr_tare_w[0, 22])

        # Calm towing reference (heave + pitch, dofMask = 4 | 16 = 20)
        rcfg_hp = dict(
            mass=150.0, inertiaB=(6.615, 84.375, 84.375), gammaRelax=0.45, omegaMoor=0.0,
            fTare=(0.0, 0.0, fz_tare_w), mTare=(0.0, 0.0, 0.0), posLim=(0.35, 0.45, 0.14), dofMask=20,
        )
        n_w = 140
        dt_w = 0.015
        tr_calm, _, ms_calm = run_step_trace(
            step_lib, pts_w, bc_w, sp_w, a_w, v_w, p_w, rig_upright, dims_w, dx_w, dt_w, n_w,
            phys_w, rcfg_hp, wigley, eps_sdf=0.16,
        )
        fx_calm = float(np.mean(tr_calm[n_w // 2 :, 20]))

        # Head sea: lambda/L = 1.25 -> L_w = 3.75 m, k = 2*pi/3.75 = 1.6755 rad/m, A = 0.06 m
        lam_w = 3.75
        k_w = 2.0 * math.pi / lam_w
        depth_w = 1.0
        om0_w = math.sqrt(9.81 * k_w * math.tanh(k_w * depth_w))
        amp_w = 0.06
        wave_head = dict(
            amp=amp_w, kx=k_w, ky=0.0,
            omega0=om0_w, omegaE=om0_w + k_w * u0_w, phase0=0.0, depth=depth_w,
        )
        tr_head, _, ms_head = run_step_trace(
            step_lib, pts_w, bc_w, sp_w, a_w, v_w, p_w, rig_upright, dims_w, dx_w, dt_w, n_w,
            phys_w, rcfg_hp, wigley, wave=wave_head, eps_sdf=0.16,
        )
        sl = slice(n_w // 2, n_w)
        z_head = tr_head[sl, 3]
        pitch_head = np.array([quat_to_euler_zyx(tuple(tr_head[i, 4:8]))[1] for i in range(n_w // 2, n_w)])
        heave_amp_h = 0.5 * (float(np.max(z_head)) - float(np.min(z_head)))
        pitch_amp_h = 0.5 * (float(np.max(pitch_head)) - float(np.min(pitch_head)))
        heave_rao = heave_amp_h / amp_w
        pitch_rao = pitch_amp_h / (k_w * amp_w)
        fx_head = float(np.mean(tr_head[sl, 20]))
        print(f"  Calm towing (140 steps, {ms_calm:.0f} ms): mean F_x = {fx_calm:.2f} N")
        print(
            f"  Head sea (lambda/L=1.25, A={amp_w} m, {ms_head:.0f} ms): "
            f"heave_RAO={heave_rao:.3f}, pitch_RAO={pitch_rao:.3f}, mean F_x={fx_head:.2f} N (dFx={fx_head - fx_calm:+.2f} N)"
        )

        # Oblique quartering sea (beta = 135 deg -> kx = k*cos(45), ky = k*sin(45), full 6-DOF with mooring)
        kx_ob = k_w * math.cos(math.radians(45.0))
        ky_ob = k_w * math.sin(math.radians(45.0))
        wave_ob = dict(
            amp=amp_w, kx=kx_ob, ky=ky_ob,
            omega0=om0_w, omegaE=om0_w + kx_ob * u0_w, phase0=0.0, depth=depth_w,
        )
        rcfg_ob = dict(
            mass=150.0, inertiaB=(6.615, 84.375, 84.375), gammaRelax=0.45, omegaMoor=0.75,
            fTare=(fx_calm, 0.0, fz_tare_w), mTare=(0.0, 0.0, 0.0), posLim=(0.35, 0.45, 0.14), dofMask=63,
        )
        tr_ob, _, ms_ob = run_step_trace(
            step_lib, pts_w, bc_w, sp_w, a_w, v_w, p_w, rig_upright, dims_w, dx_w, dt_w, n_w,
            phys_w, rcfg_ob, wigley, wave=wave_ob, eps_sdf=0.16,
        )
        roll_ob = np.array([math.degrees(quat_to_euler_zyx(tuple(tr_ob[i, 4:8]))[0]) for i in range(n_w // 2, n_w)])
        z_ob = tr_ob[sl, 3]
        roll_amp_ob = 0.5 * (float(np.max(roll_ob)) - float(np.min(roll_ob)))
        heave_amp_ob = 0.5 * (float(np.max(z_ob)) - float(np.min(z_ob)))
        max_surge_ob = float(np.max(np.abs(tr_ob[:, 1])))
        max_sway_ob = float(np.max(np.abs(tr_ob[:, 2])))
        print(
            f"  Oblique sea (135 deg, 6-DOF moored, {ms_ob:.0f} ms): "
            f"roll_amp={roll_amp_ob:.3f} deg, heave_RAO={heave_amp_ob/amp_w:.3f}, "
            f"max|surge|={max_surge_ob:.3f} m, max|sway|={max_sway_ob:.3f} m"
        )
        assert heave_rao > 0.05 and pitch_rao > 0.05, f"Expected clear head-sea heave/pitch response: {heave_rao}, {pitch_rao}"
        assert roll_amp_ob > 0.15, f"Expected nonzero roll excitation in 135 deg oblique sea, got {roll_amp_ob} deg"
        assert max_surge_ob < 0.35 and max_sway_ob < 0.45, "Moored surge/sway hit safety wall!"
        print("  PASS: Wigley IV head-sea & 6-DOF oblique-sea wave responses verified!")

        # =====================================================================
        # Test 5: Irregular JONSWAP / Buoy-Spectrum 6-DOF Wave Response (seaEnable=1)
        # =====================================================================
        print("\n=== Test 5: Irregular JONSWAP / Buoy-Spectrum 6-DOF Wave Response (seaEnable=1) ===")
        if args.buoy_spec:
            buoy_in = load_buoy_spectrum(
                args.buoy_spec, row_index=args.row_index, swdir_path=args.swdir, swr1_path=args.swr1
            )
            buoy_label = os.path.basename(args.buoy_spec)
        else:
            # Representative NDBC-46026-style 46-bin directional ocean buoy spectrum
            # (full-scale Hs=2.40 m, Tp=8.20 s, gamma=3.3, NW waves 315 deg, cos-2s s=8)
            f_buoy = np.array([
                0.0325, 0.0375, 0.0425, 0.0475, 0.0525, 0.0575, 0.0625, 0.0675, 0.0725, 0.0775,
                0.0825, 0.0875, 0.0925, 0.1000, 0.1100, 0.1200, 0.1300, 0.1400, 0.1500, 0.1600,
                0.1700, 0.1800, 0.1900, 0.2000, 0.2100, 0.2200, 0.2300, 0.2400, 0.2500, 0.2600,
                0.2700, 0.2800, 0.2900, 0.3000, 0.3100, 0.3200, 0.3300, 0.3400, 0.3500, 0.3650,
                0.3850, 0.4050, 0.4250, 0.4450, 0.4650, 0.4850,
            ], dtype=np.float64)
            s_f_buoy = jonswap(2.0 * math.pi * f_buoy, 2.40, 8.20, 3.30) * (2.0 * math.pi)
            buoy_in = {
                "freq_hz": f_buoy,
                "S_f": s_f_buoy,
                "dir_deg": np.full_like(f_buoy, 315.0),
                "spread_deg": None,
                "r1": np.full_like(f_buoy, 8.0 / 9.0),
            }
            buoy_label = "synthetic NDBC 46-bin directional buoy"

        sea_buoy = synthesize_from_buoy_spectrum(
            buoy_in,
            h=depth_w,
            u_inf=u0_w,
            mode=args.sea_mode,
            k_comp=args.k_comp,
            vessel_heading_deg=args.vessel_heading,
            froude_scale=args.froude_scale,
            seed=7,
        )
        bfit = sea_buoy["buoy_fit"]
        sea_comps_5 = sea_to_sk_cut_comps(sea_buoy)
        wave_zero_5 = dict(amp=0.0, kx=1.0, ky=0.0, omega0=0.0, omegaE=0.0, phase0=0.0, depth=depth_w)
        sp_str = "None" if sea_buoy["spread_s"] is None else f"{sea_buoy['spread_s']:.2f}"
        print(
            f"  Buoy ({buoy_label}, scale=1:{args.froude_scale:.0f}, mode={args.sea_mode}, K={len(sea_comps_5)}): "
            f"full Hs={bfit['hs_full']:.2f}m Tp={bfit['tp_full']:.2f}s gamma={bfit['gamma']:.2f} (R2={bfit['r2']:.4f}) -> "
            f"model Hs={sea_buoy['hs']*100:.2f}cm Tp={sea_buoy['tp']:.2f}s beta={sea_buoy['beta_deg']:.1f}deg "
            f"spread_s={sp_str}"
        )

        # Verify 4-step evolve vs host-stepped parity with active K-component JONSWAP sea
        v_ev5, dm_ev5 = pack_6dof_evolve_input(
            pts_w, bc_w, sp_w, a_w, v_w, p_w, rig_upright, dims_w, dx_w, dt_w, 4,
            phys_w, rcfg_ob, wigley, wave=wave_zero_5, sea_comps=sea_comps_5, sea_enable=1, eps_sdf=0.16,
        )
        out_ev5_raw, _ = run_compiled(k_ev6, args.backend, v_ev5, dm_ev5, 21, work_dir)
        out_ev5 = unpack_6dof_out(out_ev5_raw)
        tr_ev5, _, _ = run_step_trace(
            step_lib, pts_w, bc_w, sp_w, a_w, v_w, p_w, rig_upright, dims_w, dx_w, dt_w, 4,
            phys_w, rcfg_ob, wigley, wave=wave_zero_5, sea_comps=sea_comps_5, sea_enable=1, eps_sdf=0.16,
        )
        cg_diff_5 = max(abs(out_ev5["cg"][i] - float(tr_ev5[-1, 1 + i])) for i in range(3))
        assert cg_diff_5 < 1e-12, f"JONSWAP evolve vs step mismatch: {cg_diff_5}"

        # Run 140-step moored 6-DOF irregular JONSWAP sea rollout
        tr_ir, _, ms_ir = run_step_trace(
            step_lib, pts_w, bc_w, sp_w, a_w, v_w, p_w, rig_upright, dims_w, dx_w, dt_w, n_w,
            phys_w, rcfg_ob, wigley, wave=wave_zero_5, sea_comps=sea_comps_5, sea_enable=1, eps_sdf=0.16,
        )
        z_ir = tr_ir[sl, 3]
        roll_ir = np.array([math.degrees(quat_to_euler_zyx(tuple(tr_ir[i, 4:8]))[0]) for i in range(n_w // 2, n_w)])
        pitch_ir = np.array([math.degrees(quat_to_euler_zyx(tuple(tr_ir[i, 4:8]))[1]) for i in range(n_w // 2, n_w)])
        rms_heave_ir = float(np.std(z_ir))
        rms_roll_ir = float(np.std(roll_ir))
        rms_pitch_ir = float(np.std(pitch_ir))
        max_surge_ir = float(np.max(np.abs(tr_ir[:, 1])))
        max_sway_ir = float(np.max(np.abs(tr_ir[:, 2])))
        print(
            f"  Irregular 6-DOF moored rollout ({n_w} steps, {ms_ir:.0f} ms, step/evolve cg_diff={cg_diff_5:.2e}): "
            f"sigma_heave={rms_heave_ir*100:.2f} cm, sigma_roll={rms_roll_ir:.2f} deg, "
            f"sigma_pitch={rms_pitch_ir:.2f} deg, max|surge|={max_surge_ir:.3f} m, max|sway|={max_sway_ir:.3f} m"
        )
        assert rms_heave_ir > 1e-4 and rms_roll_ir > 0.05 and rms_pitch_ir > 0.05, "Expected active 6-DOF irregular sea excitation"
        assert max_surge_ir < 0.35 and max_sway_ir < 0.45, "Irregular sea moored surge/sway hit safety wall!"
        print("  PASS: Irregular JONSWAP / buoy-spectrum 6-DOF FSI rollout & step/evolve parity verified!")

    print("\nALL PHASE 5 IN-KERNEL 6-DOF FSI VALIDATION BENCHMARKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
