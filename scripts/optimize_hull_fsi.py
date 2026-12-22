#!/usr/bin/env python3
"""
End-to-end differentiable 3D hull shape & pose optimization driven by Laminate's compiled
reverse-mode `@grad` VJP (`sk_evolve_two_level_fsi_f64.vjp` in `lam_seakeeping/seakeeping.lay`).

Zero external dependencies beyond NumPy + Python stdlib (built-in pure-Python PNG & 5x7 font renderer).

Demonstrates:
  1. Live VJP vs Central-FD gradient parity check on a real 3D finite-Re towing grid.
  2. Demo 1 (`--demo shape`): Constant-displacement 3D free-form `SDFBrick` shape optimization
     (bluff 3D sphere -> streamlined low-drag hull at exact constant 3D volume `V / V0 = 1.00000000`,
     combining Sobolev-smoothed `dPool` gradients, tangent-plane volume projection, and 3D
     Sussman-Godunov Eikonal SDF re-distancing `|grad phi| -> 1`).
  3. Demo 2 (`--demo trim`): Constant-displacement two-phase 1000:1 water+air free-surface
     Wigley hull trim optimization (`g = 9.81`, open inlet/outlet/atmosphere, driven by `dPose`
     from `sk_evolve_two_level_fsi_f64.vjp` with implicit constant-displacement heave equilibrium).
  4. Demo 3 (`--demo seakeeping`): Coupled 6-DOF wave seakeeping & H105 stabilizer foil optimization.
  5. Demo 4 (`--demo foil`): Coarse-grid (`dx = 0.22 m`) 3D H105 hydrofoil `@grad dFoils`
     gradient check & unconstrained (no lift constraint) box-bounded drag-minimization demo
     (Wigley hull + submerged H105 T-foil & vertical strut in two-phase `1000:1` free-surface
     towing; verifies 5-parameter VJP vs Central-FD parity `< 1e-4` and reports vertical force
     `F_z` before and after).

Outputs (saved to `--out-dir`):
  - `hull_shape_opt.png`:  3-panel iter-0 `dFx/dphi` adjoint sensitivity + `z=0` & `y=0` before/after slices.
  - `wigley_trim_opt.png`: 2-panel Wigley waterline profile before/after + `F_x(trim)` landscape & `@grad` path.
  - `foil_shape_opt.png`:  4-panel coarse-grid Wigley+T-foil profile, H105 section, `F_x` trace, & parameter paths.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import math
import os
import re
import stat
import struct
import subprocess
import sys
import tempfile
import time
import zlib
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from lam_cli import find_lam_bin  # noqa: E402
from lam_sim import _clang_cmd  # noqa: E402
from gen_two_level_vof_seakeeping_fixtures import (  # noqa: E402
    analytic_wigley_phi_body,
    build_two_level_brick_py,
    quat_to_rot_transpose,
    sample_two_level_brick_py,
    smoothstep_chi,
)
from sdf_foil_py import Foil3D, H105, lam_params  # noqa: E402
from irregular_sea import (  # noqa: E402
    eta_linear,
    load_buoy_spectrum,
    sea_grid_fields,
    sea_to_sk_cut_comps,
    synthesize_from_buoy_spectrum,
    synthesize_jonswap,
)


# ---------------------------------------------------------------------------
# Direct ctypes ABI bindings for compiled C99 `-O3` primal + `.vjp` shared libs
# (pointer-argument C wrappers avoid libffi ARM64 large-struct-by-value quirks)
# ---------------------------------------------------------------------------

class Vec3F64(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class Tup2I32(ctypes.Structure):
    _fields_ = [("f0", ctypes.c_int32), ("f1", ctypes.c_int32)]


class Tup3I32(ctypes.Structure):
    _fields_ = [("f0", ctypes.c_int32), ("f1", Tup2I32)]


class SkCutPhysCfgC(ctypes.Structure):
    _fields_ = [
        ("rhoWater", ctypes.c_double),
        ("rhoAir", ctypes.c_double),
        ("nu", ctypes.c_double),
        ("nuAlpha", ctypes.c_double),
        ("gammaBrink", ctypes.c_double),
        ("uInf", ctypes.c_double),
        ("gravZ", ctypes.c_double),
        ("zRef", ctypes.c_double),
        ("cAlphaSmooth", ctypes.c_double),
        ("pcgMaxIt", ctypes.c_int32),
    ]


class SkCutPhysCfgCotC(ctypes.Structure):
    _fields_ = [
        ("rhoWater", ctypes.c_double),
        ("rhoAir", ctypes.c_double),
        ("nu", ctypes.c_double),
        ("nuAlpha", ctypes.c_double),
        ("gammaBrink", ctypes.c_double),
        ("uInf", ctypes.c_double),
        ("gravZ", ctypes.c_double),
        ("zRef", ctypes.c_double),
        ("cAlphaSmooth", ctypes.c_double),
    ]


class SdfTwoLevelDimsC(ctypes.Structure):
    _fields_ = [
        ("nx", ctypes.c_int32),
        ("ny", ctypes.c_int32),
        ("nz", ctypes.c_int32),
        ("blockSize", ctypes.c_int32),
        ("bdx", ctypes.c_int32),
        ("bdy", ctypes.c_int32),
        ("bdz", ctypes.c_int32),
        ("cnx", ctypes.c_int32),
        ("cny", ctypes.c_int32),
        ("cnz", ctypes.c_int32),
        ("symAxis", ctypes.c_int32),
    ]


class SdfTwoLevelGeomC(ctypes.Structure):
    _fields_ = [
        ("fineOrigin", Vec3F64),
        ("fineSpacing", Vec3F64),
        ("coarseOrigin", Vec3F64),
        ("coarseSpacing", Vec3F64),
        ("symValue", ctypes.c_double),
    ]


class ComplexF64(ctypes.Structure):
    _fields_ = [("re", ctypes.c_double), ("im", ctypes.c_double)]


class SkCutWaveAmpKC(ctypes.Structure):
    _fields_ = [("amp", ctypes.c_double), ("kxy", ComplexF64)]


class SkCutWaveFreqC(ctypes.Structure):
    _fields_ = [("omega0E", ComplexF64), ("phaseDepth", ComplexF64)]


class SkCutWaveC(ctypes.Structure):
    _fields_ = [("ampK", SkCutWaveAmpKC), ("freq", SkCutWaveFreqC)]


class SkCutSeaCompFreqC(ctypes.Structure):
    _fields_ = [("omega0", ctypes.c_double), ("omEPhase", ComplexF64)]


class SkCutSeaCompC(ctypes.Structure):
    _fields_ = [("ampK", SkCutWaveAmpKC), ("freq", SkCutSeaCompFreqC)]


class Quat2x2C(ctypes.Structure):
    _fields_ = [("wx", ComplexF64), ("yz", ComplexF64)]


class SdfPoseC(ctypes.Structure):
    _fields_ = [
        ("cg", Vec3F64),
        ("pivot", Vec3F64),
        ("quat", Quat2x2C),
        ("demihullOffset", ctypes.c_double),
    ]


class H105ParamsC(ctypes.Structure):
    _fields_ = [
        ("thickness", ctypes.c_double),
        ("xThickness", ctypes.c_double),
        ("camber", ctypes.c_double),
        ("xCamber", ctypes.c_double),
        ("leRadius", ctypes.c_double),
        ("teWedge", ctypes.c_double),
        ("leCamberAngle", ctypes.c_double),
        ("teCamberAngle", ctypes.c_double),
        ("teThickness", ctypes.c_double),
        ("hasLeRadius", ctypes.c_double),
        ("hasTeWedge", ctypes.c_double),
        ("hasLeCamberAngle", ctypes.c_double),
        ("hasTeCamberAngle", ctypes.c_double),
    ]


class FoilPlanformC(ctypes.Structure):
    _fields_ = [
        ("spanMin", ctypes.c_double),
        ("spanMax", ctypes.c_double),
        ("chordRoot", ctypes.c_double),
        ("chordTip", ctypes.c_double),
        ("sweepTip", ctypes.c_double),
        ("dihedralTip", ctypes.c_double),
        ("twistRoot", ctypes.c_double),
        ("twistTip", ctypes.c_double),
        ("dThicknessTip", ctypes.c_double),
        ("dCamberTip", ctypes.c_double),
        ("tipRadius", ctypes.c_double),
        ("capMin", ctypes.c_uint8),
    ]


class SdfFoil3DC(ctypes.Structure):
    _fields_ = [
        ("section", H105ParamsC),
        ("planform", FoilPlanformC),
        ("mountOrigin", Vec3F64),
        ("mountQuat", Quat2x2C),
        ("symAxis", ctypes.c_int32),
        ("symValue", ctypes.c_double),
        ("demiOff", ctypes.c_double),
        ("csgOp", ctypes.c_int32),
        ("smoothK", ctypes.c_double),
        ("active", ctypes.c_uint8),
    ]


class FoilArr4C(ctypes.Structure):
    _fields_ = [("el", SdfFoil3DC * 4)]


class FoilPlanformCotC(ctypes.Structure):
    _fields_ = [
        ("spanMin", ctypes.c_double),
        ("spanMax", ctypes.c_double),
        ("chordRoot", ctypes.c_double),
        ("chordTip", ctypes.c_double),
        ("sweepTip", ctypes.c_double),
        ("dihedralTip", ctypes.c_double),
        ("twistRoot", ctypes.c_double),
        ("twistTip", ctypes.c_double),
        ("dThicknessTip", ctypes.c_double),
        ("dCamberTip", ctypes.c_double),
        ("tipRadius", ctypes.c_double),
    ]


class SdfFoil3DCotC(ctypes.Structure):
    _fields_ = [
        ("section", H105ParamsC),
        ("planform", FoilPlanformCotC),
        ("mountOrigin", Vec3F64),
        ("mountQuat", Quat2x2C),
        ("symValue", ctypes.c_double),
        ("demiOff", ctypes.c_double),
        ("smoothK", ctypes.c_double),
    ]


class FoilArr4CotC(ctypes.Structure):
    _fields_ = [("el", SdfFoil3DCotC * 4)]


assert ctypes.sizeof(H105ParamsC) == 104
assert ctypes.sizeof(FoilPlanformC) == 96
assert ctypes.sizeof(SdfFoil3DC) == 304
assert ctypes.sizeof(FoilArr4C) == 1216
assert ctypes.sizeof(FoilPlanformCotC) == 88
assert ctypes.sizeof(SdfFoil3DCotC) == 272
assert ctypes.sizeof(FoilArr4CotC) == 1088


# Native F32 ABI structs for Apple Metal GPU `@grad sk_evolve_two_level_fsi_f32` (fast coarse stage
# prior to multi-threaded F64 polish).
class Vec3F32(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float)]


class ComplexF32(ctypes.Structure):
    _fields_ = [("re", ctypes.c_float), ("im", ctypes.c_float)]


class SkCutPhysCfgF32C(ctypes.Structure):
    _fields_ = [
        ("rhoWater", ctypes.c_float),
        ("rhoAir", ctypes.c_float),
        ("nu", ctypes.c_float),
        ("nuAlpha", ctypes.c_float),
        ("gammaBrink", ctypes.c_float),
        ("uInf", ctypes.c_float),
        ("gravZ", ctypes.c_float),
        ("zRef", ctypes.c_float),
        ("cAlphaSmooth", ctypes.c_float),
        ("pcgMaxIt", ctypes.c_int32),
    ]


class SkCutPhysCfgF32CotC(ctypes.Structure):
    _fields_ = [
        ("rhoWater", ctypes.c_float),
        ("rhoAir", ctypes.c_float),
        ("nu", ctypes.c_float),
        ("nuAlpha", ctypes.c_float),
        ("gammaBrink", ctypes.c_float),
        ("uInf", ctypes.c_float),
        ("gravZ", ctypes.c_float),
        ("zRef", ctypes.c_float),
        ("cAlphaSmooth", ctypes.c_float),
    ]


class SdfTwoLevelGeomF32C(ctypes.Structure):
    _fields_ = [
        ("fineOrigin", Vec3F32),
        ("fineSpacing", Vec3F32),
        ("coarseOrigin", Vec3F32),
        ("coarseSpacing", Vec3F32),
        ("symValue", ctypes.c_float),
    ]


class SkCutWaveAmpKF32C(ctypes.Structure):
    _fields_ = [("amp", ctypes.c_float), ("kxy", ComplexF32)]


class SkCutWaveFreqF32C(ctypes.Structure):
    _fields_ = [("omega0E", ComplexF32), ("phaseDepth", ComplexF32)]


class SkCutWaveF32C(ctypes.Structure):
    _fields_ = [("ampK", SkCutWaveAmpKF32C), ("freq", SkCutWaveFreqF32C)]


class SkCutSeaCompFreqF32C(ctypes.Structure):
    _fields_ = [("omega0", ctypes.c_float), ("omEPhase", ComplexF32)]


class SkCutSeaCompF32C(ctypes.Structure):
    _fields_ = [("ampK", SkCutWaveAmpKF32C), ("freq", SkCutSeaCompFreqF32C)]


class Quat2x2F32C(ctypes.Structure):
    _fields_ = [("wx", ComplexF32), ("yz", ComplexF32)]


class SdfPoseF32C(ctypes.Structure):
    _fields_ = [
        ("cg", Vec3F32),
        ("pivot", Vec3F32),
        ("quat", Quat2x2F32C),
        ("demihullOffset", ctypes.c_float),
    ]


class H105ParamsF32C(ctypes.Structure):
    _fields_ = [
        ("thickness", ctypes.c_float),
        ("xThickness", ctypes.c_float),
        ("camber", ctypes.c_float),
        ("xCamber", ctypes.c_float),
        ("leRadius", ctypes.c_float),
        ("teWedge", ctypes.c_float),
        ("leCamberAngle", ctypes.c_float),
        ("teCamberAngle", ctypes.c_float),
        ("teThickness", ctypes.c_float),
        ("hasLeRadius", ctypes.c_float),
        ("hasTeWedge", ctypes.c_float),
        ("hasLeCamberAngle", ctypes.c_float),
        ("hasTeCamberAngle", ctypes.c_float),
    ]


class FoilPlanformF32C(ctypes.Structure):
    _fields_ = [
        ("spanMin", ctypes.c_float),
        ("spanMax", ctypes.c_float),
        ("chordRoot", ctypes.c_float),
        ("chordTip", ctypes.c_float),
        ("sweepTip", ctypes.c_float),
        ("dihedralTip", ctypes.c_float),
        ("twistRoot", ctypes.c_float),
        ("twistTip", ctypes.c_float),
        ("dThicknessTip", ctypes.c_float),
        ("dCamberTip", ctypes.c_float),
        ("tipRadius", ctypes.c_float),
        ("capMin", ctypes.c_uint8),
    ]


class SdfFoil3DF32C(ctypes.Structure):
    _fields_ = [
        ("section", H105ParamsF32C),
        ("planform", FoilPlanformF32C),
        ("mountOrigin", Vec3F32),
        ("mountQuat", Quat2x2F32C),
        ("symAxis", ctypes.c_int32),
        ("symValue", ctypes.c_float),
        ("demiOff", ctypes.c_float),
        ("csgOp", ctypes.c_int32),
        ("smoothK", ctypes.c_float),
        ("active", ctypes.c_uint8),
    ]


class FoilArr4F32C(ctypes.Structure):
    _fields_ = [("el", SdfFoil3DF32C * 4)]


class FoilPlanformF32CotC(ctypes.Structure):
    _fields_ = [
        ("spanMin", ctypes.c_float),
        ("spanMax", ctypes.c_float),
        ("chordRoot", ctypes.c_float),
        ("chordTip", ctypes.c_float),
        ("sweepTip", ctypes.c_float),
        ("dihedralTip", ctypes.c_float),
        ("twistRoot", ctypes.c_float),
        ("twistTip", ctypes.c_float),
        ("dThicknessTip", ctypes.c_float),
        ("dCamberTip", ctypes.c_float),
        ("tipRadius", ctypes.c_float),
    ]


class SdfFoil3DF32CotC(ctypes.Structure):
    _fields_ = [
        ("section", H105ParamsF32C),
        ("planform", FoilPlanformF32CotC),
        ("mountOrigin", Vec3F32),
        ("mountQuat", Quat2x2F32C),
        ("symValue", ctypes.c_float),
        ("demiOff", ctypes.c_float),
        ("smoothK", ctypes.c_float),
    ]


class FoilArr4F32CotC(ctypes.Structure):
    _fields_ = [("el", SdfFoil3DF32CotC * 4)]


class Rigid6StateC(ctypes.Structure):
    _fields_ = [
        ("cg", Vec3F64),
        ("quat", Quat2x2C),
        ("vel", Vec3F64),
        ("omega", Vec3F64),
        ("accEff", Vec3F64),
        ("alphaBEff", Vec3F64),
        ("limitHits", ctypes.c_int32),
    ]


class Rigid6StateCotC(ctypes.Structure):
    _fields_ = [
        ("cg", Vec3F64),
        ("quat", Quat2x2C),
        ("vel", Vec3F64),
        ("omega", Vec3F64),
        ("accEff", Vec3F64),
        ("alphaBEff", Vec3F64),
    ]


class Rigid6CfgC(ctypes.Structure):
    _fields_ = [
        ("mass", ctypes.c_double),
        ("inertiaB", Vec3F64),
        ("gravity", ctypes.c_double),
        ("gammaRelax", ctypes.c_double),
        ("omegaMoor", ctypes.c_double),
        ("fTare", Vec3F64),
        ("mTare", Vec3F64),
        ("posLim", Vec3F64),
        ("cgRef", Vec3F64),
        ("dofMask", ctypes.c_int32),
    ]


class Rigid6CfgCotC(ctypes.Structure):
    _fields_ = [
        ("mass", ctypes.c_double),
        ("inertiaB", Vec3F64),
        ("gravity", ctypes.c_double),
        ("gammaRelax", ctypes.c_double),
        ("omegaMoor", ctypes.c_double),
        ("fTare", Vec3F64),
        ("mTare", Vec3F64),
        ("posLim", Vec3F64),
        ("cgRef", Vec3F64),
    ]


class SkCut6DofOutC(ctypes.Structure):
    _fields_ = [
        ("cg", Vec3F64),
        ("rpy", Vec3F64),
        ("vel", Vec3F64),
        ("omega", Vec3F64),
        ("meanForce", Vec3F64),
        ("meanMoment", Vec3F64),
        ("meanMotSq", Vec3F64),
        ("limitHits", ctypes.c_int32),
    ]


class SkCut6DofOutCotC(ctypes.Structure):
    _fields_ = [
        ("cg", Vec3F64),
        ("rpy", Vec3F64),
        ("vel", Vec3F64),
        ("omega", Vec3F64),
        ("meanForce", Vec3F64),
        ("meanMoment", Vec3F64),
        ("meanMotSq", Vec3F64),
    ]


assert ctypes.sizeof(Rigid6StateC) == 160
assert ctypes.sizeof(Rigid6StateCotC) == 152
assert ctypes.sizeof(Rigid6CfgC) == 160
assert ctypes.sizeof(Rigid6CfgCotC) == 152
assert ctypes.sizeof(SkCut6DofOutC) == 176
assert ctypes.sizeof(SkCut6DofOutCotC) == 168


BC_FLUID = 0
BC_WALL = 1
BC_ATMOSPHERE = 2
BC_OPEN_OUTLET = 3
BC_DIRICHLET_INLET = 4


_PRIMAL_WRAP_C = """
#include "kernel.h"
void wrap_primal(
    int32_t dim_N, int32_t dim_K, int32_t dim_P, int32_t dim_S, int32_t dim_C,
    const lam_sh_Vec3_f64_1_t* in_pts, const int32_t* in_bcTag, const double* in_spongeW,
    const double* in_alpha0, const lam_sh_Vec3_f64_1_t* in_vel0, const double* in_p0,
    const lam_tup_2_t* in_dims, double in_dx, double in_dt, int32_t in_steps,
    const lam_sh_SkCutPhysCfg_f32_2_t* in_phys,
    const lam_tup_5_t* in_wave, const lam_tup_6_t* in_seaComps, int32_t in_seaEnable,
    const double* in_pool, const int32_t* in_slots, const double* in_coarse,
    const lam_sh_SdfTwoLevelDims_f32_4_t* in_brickDims,
    const lam_sh_SdfTwoLevelGeom_lay_F64_f32_5_t* in_brickGeom,
    const lam_sh_SdfPose_lay_F64_f32_7_t* in_pose,
    const lam_arr_1_t* in_foils,
    double in_epsSdf, double* out_0, uint32_t* fault_bits
) {
    lam_cfd__seakeeping__sk_evolve_two_level_fsi_f64(
        dim_N, dim_K, dim_P, dim_S, dim_C,
        in_pts, in_bcTag, in_spongeW, in_alpha0, in_vel0, in_p0,
        *in_dims, in_dx, in_dt, in_steps, *in_phys,
        *in_wave, in_seaComps, in_seaEnable,
        in_pool, in_slots, in_coarse,
        *in_brickDims, *in_brickGeom, *in_pose, *in_foils, in_epsSdf,
        out_0, fault_bits
    );
}
"""

_VJP_WRAP_C = """
#include "kernel.h"
void wrap_vjp(
    int32_t dim_N, int32_t dim_K, int32_t dim_P, int32_t dim_S, int32_t dim_C,
    const lam_sh_Vec3_f64_1_t* in_pts, const int32_t* in_bcTag, const double* in_spongeW,
    const double* in_alpha0, const lam_sh_Vec3_f64_1_t* in_vel0, const double* in_p0,
    const lam_tup_2_t* in_dims, double in_dx, double in_dt, int32_t in_steps,
    const lam_sh_SkCutPhysCfg_f32_2_t* in_phys,
    const lam_tup_5_t* in_wave, const lam_tup_6_t* in_seaComps, int32_t in_seaEnable,
    const double* in_pool, const int32_t* in_slots, const double* in_coarse,
    const lam_sh_SdfTwoLevelDims_f32_4_t* in_brickDims,
    const lam_sh_SdfTwoLevelGeom_lay_F64_f32_5_t* in_brickGeom,
    const lam_sh_SdfPose_lay_F64_f32_7_t* in_pose,
    const lam_arr_1_t* in_foils,
    double in_epsSdf, double in_dOut,
    lam_sh_Vec3_f64_1_t* out_0, double* out_1, double* out_2,
    lam_sh_Vec3_f64_1_t* out_3, double* out_4, double* out_5, double* out_6,
    lam_sh_SkCutPhysCfg__Cot_f32_11_t* out_7,
    lam_tup_5_t* out_8, lam_tup_6_t* out_9,
    double* out_10, double* out_11,
    lam_sh_SdfTwoLevelGeom_lay_F64_f32_5_t* out_12,
    lam_sh_SdfPose_lay_F64_f32_7_t* out_13,
    lam_arr_2_t* out_14, double* out_15, uint32_t* fault_bits
) {
    lam_cfd__seakeeping__sk_evolve_two_level_fsi_f64__vjp(
        dim_N, dim_K, dim_P, dim_S, dim_C,
        in_pts, in_bcTag, in_spongeW, in_alpha0, in_vel0, in_p0,
        *in_dims, in_dx, in_dt, in_steps, *in_phys,
        *in_wave, in_seaComps, in_seaEnable,
        in_pool, in_slots, in_coarse,
        *in_brickDims, *in_brickGeom, *in_pose, *in_foils, in_epsSdf, in_dOut,
        out_0, out_1, out_2, out_3, out_4, out_5, out_6,
        out_7, out_8, out_9, out_10, out_11, out_12, out_13, out_14, out_15, fault_bits
    );
}
"""


def _default_cache_dir() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "laminate-physics", "sk_fsi_opt")


def _corpus_source_paths() -> list[str]:
    paths: list[str] = []
    for pat in (
        os.path.join(ROOT, "lam_seakeeping", "*.lam"),
        os.path.join(ROOT, "lam_seakeeping", "*.lay"),
        os.path.join(ROOT, "stdlib", "*.lam"),
        os.path.join(ROOT, "stdlib", "*.lay"),
    ):
        paths.extend(glob.glob(pat))
    toml_path = os.path.join(ROOT, "laminate.toml")
    if os.path.isfile(toml_path):
        paths.append(toml_path)
    return sorted(set(paths))


def _compute_cache_key(lam_bin: str | None, wrap_src: str) -> str:
    h = hashlib.sha256()
    for p in _corpus_source_paths():
        rel = os.path.relpath(p, ROOT).encode("utf-8")
        h.update(rel)
        h.update(b"\x00")
        with open(p, "rb") as f:
            h.update(f.read())
        h.update(b"\x00")
    h.update(wrap_src.encode("utf-8"))
    h.update(b"\x00")
    if lam_bin is not None:
        real_lam = os.path.realpath(lam_bin)
        with open(real_lam, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


def _assert_safe_cache_path(path: str, is_dir: bool = True) -> None:
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"Refusing symlink in cache path: {path}")
    if is_dir and not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Expected cache directory, found non-directory: {path}")
    if (not is_dir) and not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"Expected regular cache file, found non-file: {path}")
    if hasattr(os, "getuid"):
        if st.st_uid != os.getuid():
            raise RuntimeError(f"Cache path {path} is owned by uid {st.st_uid}, expected {os.getuid()}")
        if (st.st_mode & 0o022) != 0:
            raise RuntimeError(
                f"Cache path {path} is group- or world-writable (mode {oct(stat.S_IMODE(st.st_mode))}); refusing to load."
            )


def _ensure_private_dir(path: str) -> None:
    if not os.path.lexists(path):
        os.makedirs(path, mode=0o700, exist_ok=True)
        os.chmod(path, 0o700)
    _assert_safe_cache_path(path, is_dir=True)


def ensure_dylib(
    lam_bin: str | None,
    entry: str,
    cache_dir: str,
    subdir: str,
    wrap_src: str,
    rebuild: bool = False,
) -> str:
    _ensure_private_dir(cache_dir)
    key = _compute_cache_key(lam_bin, wrap_src)
    out_dir = os.path.join(cache_dir, f"{subdir}_{key}")
    _ensure_private_dir(out_dir)

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    dylib = os.path.join(out_dir, f"libkernel_wrap{ext}")
    c_src = os.path.join(out_dir, "kernel.c")
    w_src = os.path.join(out_dir, "wrap.c")
    lay_src = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")

    watch_paths = _corpus_source_paths()
    if lam_bin is not None:
        watch_paths.append(os.path.realpath(lam_bin))
    src_mtime = max(os.path.getmtime(p) for p in watch_paths if os.path.exists(p))

    need_compile = rebuild or (not os.path.isfile(c_src)) or (
        lam_bin is not None and os.path.getmtime(c_src) < src_mtime
    )
    if need_compile:
        if lam_bin is None:
            raise RuntimeError(f"Missing compiled {c_src} and could not locate `lam` CLI.")
        print(f"Compiling {entry} via {lam_bin} -> {out_dir} ...")
        subprocess.run(
            [lam_bin, "compile", "-corpus", lay_src, "-entry", entry, "-out", out_dir],
            check=True,
        )
    if rebuild or (not os.path.isfile(w_src)) or open(w_src, encoding="utf-8").read() != wrap_src:
        with open(w_src, "w", encoding="utf-8") as f:
            f.write(wrap_src)
    if (
        rebuild
        or need_compile
        or (not os.path.isfile(dylib))
        or os.path.getmtime(dylib) < max(os.path.getmtime(c_src), os.path.getmtime(w_src))
    ):
        mt_flags = ["-pthread", "-DLAM_USE_PTHREADS"] if sys.platform.startswith("linux") else []
        cmd = _clang_cmd() + ["-O3"] + mt_flags + ["-shared", "-fPIC", "-I", out_dir, c_src, w_src, "-lm", "-o", dylib]
        print(f"Building shared library {dylib} ...")
        subprocess.run(cmd, check=True)
    _assert_safe_cache_path(out_dir, is_dir=True)
    _assert_safe_cache_path(dylib, is_dir=False)
    return dylib


def _generate_pointer_wrapper_c(kernel_h_path: str, symbol: str, wrap_name: str) -> str:
    """Parse exact C prototype from `kernel.h` and emit a pointer-arg wrapper
    (immune to auto-numbered typedef suffixes and ARM64 large-struct-by-value libffi quirks)."""
    hdr = open(kernel_h_path, encoding="utf-8").read()
    m = re.search(rf"void\s+{re.escape(symbol)}\s*\(([^)]+)\)\s*;", hdr)
    if not m:
        raise RuntimeError(f"Could not find prototype for {symbol} in {kernel_h_path}")
    params = [p.strip() for p in m.group(1).split(",") if p.strip()]
    sig_parts = []
    call_parts = []
    for p in params:
        p_clean = re.sub(r"\brestrict\b", "", p).strip()
        toks = p_clean.split()
        name = toks[-1]
        ty = " ".join(toks[:-1])
        is_ptr = "*" in ty
        is_struct = (not is_ptr) and ("lam_" in ty)
        if is_struct:
            sig_parts.append(f"const {ty}* {name}")
            call_parts.append(f"*{name}")
        else:
            sig_parts.append(f"{ty} {name}")
            call_parts.append(name)
    return (
        '#include "kernel.h"\n'
        f"void {wrap_name}(\n    "
        + ",\n    ".join(sig_parts)
        + "\n) {\n    "
        + f"{symbol}(\n        "
        + ",\n        ".join(call_parts)
        + "\n    );\n}\n"
    )


def ensure_dylib_dynamic(
    lam_bin: str | None,
    entry: str,
    symbol: str,
    wrap_name: str,
    cache_dir: str,
    subdir: str,
    opt_flag: str = "-O2",
    rebuild: bool = False,
) -> str:
    _ensure_private_dir(cache_dir)
    key = _compute_cache_key(lam_bin, f"{entry}|{symbol}|{wrap_name}|{opt_flag}")
    out_dir = os.path.join(cache_dir, f"{subdir}_{key}")
    _ensure_private_dir(out_dir)

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    dylib = os.path.join(out_dir, f"libkernel_wrap{ext}")
    c_src = os.path.join(out_dir, "kernel.c")
    h_src = os.path.join(out_dir, "kernel.h")
    w_src = os.path.join(out_dir, "wrap.c")
    lay_src = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")

    watch_paths = _corpus_source_paths()
    if lam_bin is not None:
        watch_paths.append(os.path.realpath(lam_bin))
    src_mtime = max(os.path.getmtime(p) for p in watch_paths if os.path.exists(p))

    need_compile = rebuild or (not os.path.isfile(c_src)) or (not os.path.isfile(h_src)) or (
        lam_bin is not None and os.path.getmtime(c_src) < src_mtime
    )
    if need_compile:
        if lam_bin is None:
            raise RuntimeError(f"Missing compiled {c_src} and could not locate `lam` CLI.")
        print(f"Compiling {entry} via {lam_bin} -> {out_dir} ...")
        subprocess.run(
            [lam_bin, "compile", "-corpus", lay_src, "-entry", entry, "-out", out_dir],
            check=True,
        )
    wrap_src = _generate_pointer_wrapper_c(h_src, symbol, wrap_name)
    if rebuild or (not os.path.isfile(w_src)) or open(w_src, encoding="utf-8").read() != wrap_src:
        with open(w_src, "w", encoding="utf-8") as f:
            f.write(wrap_src)
    if (
        rebuild
        or need_compile
        or (not os.path.isfile(dylib))
        or os.path.getmtime(dylib) < max(os.path.getmtime(c_src), os.path.getmtime(w_src))
    ):
        mt_flags = ["-pthread", "-DLAM_USE_PTHREADS"] if sys.platform.startswith("linux") else []
        cmd = _clang_cmd() + [opt_flag] + mt_flags + ["-shared", "-fPIC", "-I", out_dir, c_src, w_src, "-lm", "-o", dylib]
        print(f"Building shared library {dylib} ({opt_flag}) ...")
        subprocess.run(cmd, check=True)
    _assert_safe_cache_path(out_dir, is_dir=True)
    _assert_safe_cache_path(dylib, is_dir=False)
    return dylib


def _generate_metal_wrapper_m(bench_metal_m_path: str, metal_path: str, metal_symbol: str, wrap_name: str) -> str:
    """Wrap `lam compile`'s `bench_metal.m` into a persistent in-process Objective-C Metal dylib
    that compiles `kernel.metal` and caches `MTLDevice`/`MTLCommandQueue`/`MTLComputePipelineState` once."""
    src = open(bench_metal_m_path, encoding="utf-8").read()
    main_marker = "\nint main(int argc, char** argv) {"
    idx = src.find(main_marker)
    if idx < 0:
        raise RuntimeError(f"Could not locate main() in {bench_metal_m_path}")
    prefix = src[:idx]
    main_body = src[idx:]

    m_sig = re.search(rf"static\s+void\s+{re.escape(metal_symbol)}\s*\(([^)]+)\)", prefix)
    if not m_sig:
        raise RuntimeError(f"Could not find {metal_symbol} in {bench_metal_m_path}")
    all_params = [p.strip() for p in m_sig.group(1).split(",") if p.strip()]
    # Skip leading (dev, queue, psos)
    params = all_params[3:]

    # Extract PSO count & names from main_body
    pso_entries = re.findall(r'psos\[(\d+)\]\s*=\s*\[dev newComputePipelineStateWithFunction:\[lib newFunctionWithName:@"([^"]+)"\]', main_body)
    if not pso_entries:
        raise RuntimeError(f"Could not extract PSO entries from {bench_metal_m_path}")
    num_psos = max(int(k) for k, _ in pso_entries) + 1

    # Map buffer local names (`_in_0`, `_out_0`, ...) to their byte-length expressions from main_body
    buf_len_by_var = {}
    for var, expr in re.findall(r"id<MTLBuffer>\s+(\w+)\s*=\s*\[dev newBufferWithLength:([^;]+?)\s+options:", main_body):
        buf_len_by_var[var] = expr.strip()

    # Map metal_run call argument names to parameter indices
    m_call = re.search(rf"{re.escape(metal_symbol)}\s*\(([^;]+)\);", main_body)
    if not m_call:
        raise RuntimeError(f"Could not find call to {metal_symbol} in {bench_metal_m_path}")
    call_args = [a.strip().lstrip("&") for a in m_call.group(1).split(",")[3:]]
    if len(call_args) != len(params):
        raise RuntimeError(f"Metal param/call count mismatch: {len(params)} vs {len(call_args)}")

    sig_parts = []
    prep_lines = []
    call_parts = ["_g_dev", "_g_queue", "_g_psos"]
    copyout_lines = []
    for p, arg_var in zip(params, call_args):
        toks = p.split()
        name = toks[-1]
        ty = " ".join(toks[:-1])
        if ty == "id<MTLBuffer>":
            len_expr = buf_len_by_var.get(arg_var)
            if not len_expr:
                raise RuntimeError(f"Missing buffer length expression for {name} ({arg_var})")
            is_out = name.startswith("out_")
            sig_parts.append(f"{'void*' if is_out else 'const void*'} {name}")
            prep_lines.append(f"        NSUInteger _sz_{name} = ({len_expr}); if (_sz_{name} == 0u) _sz_{name} = 4u;")
            prep_lines.append(f"        id<MTLBuffer> _mb_{name} = [_g_dev newBufferWithLength:_sz_{name} options:MTLResourceStorageModeShared];")
            if not is_out:
                prep_lines.append(f"        if ({name} && ({len_expr}) > 0u) memcpy([_mb_{name} contents], {name}, ({len_expr}));")
            else:
                copyout_lines.append(f"        if ({name} && ({len_expr}) > 0u) memcpy({name}, [_mb_{name} contents], ({len_expr}));")
            call_parts.append(f"_mb_{name}")
        elif ("*" not in ty) and ("lam_" in ty):
            sig_parts.append(f"const {ty}* {name}")
            call_parts.append(f"*{name}")
        else:
            sig_parts.append(f"{ty} {name}")
            call_parts.append(name)

    pso_init_lines = []
    for k, fn_name in pso_entries:
        pso_init_lines.append(
            f'            _g_psos[{k}] = [_g_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"{fn_name}"] error:&err];\n'
            f'            if (!_g_psos[{k}]) {{ fprintf(stderr, "Metal PSO {fn_name} failed: %s\\n", [[err localizedDescription] UTF8String]); return 6; }}'
        )

    metal_path_esc = metal_path.replace("\\", "\\\\").replace('"', '\\"')
    pso_init_str = "\n".join(pso_init_lines)
    sig_str = ",\n    ".join(sig_parts)
    prep_str = "\n".join(prep_lines)
    call_str = ",\n            ".join(call_parts)
    copyout_str = "\n".join(copyout_lines)
    wrapper = f"""
static id<MTLDevice> _g_dev = nil;
static id<MTLCommandQueue> _g_queue = nil;
static id<MTLComputePipelineState> __strong _g_psos[{num_psos}];
static int _g_metal_inited = 0;

static int _lam_ensure_metal_init(void) {{
    if (_g_metal_inited) return 0;
    @autoreleasepool {{
        _g_dev = MTLCreateSystemDefaultDevice();
        if (!_g_dev) return 2;
        NSError* err = nil;
        NSString* msl = [NSString stringWithContentsOfFile:@"{metal_path_esc}" encoding:NSUTF8StringEncoding error:&err];
        if (!msl) return 3;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {{
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }} else {{
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
            #pragma clang diagnostic pop
        }}
#else
        opts.fastMathEnabled = NO;
#endif
        id<MTLLibrary> lib = [_g_dev newLibraryWithSource:msl options:opts error:&err];
        if (!lib) {{ fprintf(stderr, "Metal compile failed: %s\\n", [[err localizedDescription] UTF8String]); return 4; }}
{pso_init_str}
        _g_queue = [_g_dev newCommandQueue];
        if (!_g_queue) return 5;
        _g_metal_inited = 1;
    }}
    return 0;
}}

void {wrap_name}(
    {sig_str}
) {{
    @autoreleasepool {{
        if (_lam_ensure_metal_init() != 0) {{
            if (fault_bits) *fault_bits |= LAM_FAULT_OOB;
            return;
        }}
{prep_str}
        {metal_symbol}(
            {call_str}
        );
{copyout_str}
    }}
}}
"""
    return prefix + "\n" + wrapper


def ensure_metal_dylib_dynamic(
    lam_bin: str | None,
    entry: str,
    metal_symbol: str,
    wrap_name: str,
    cache_dir: str,
    subdir: str,
    opt_flag: str = "-O2",
    rebuild: bool = False,
) -> str:
    if sys.platform != "darwin":
        raise RuntimeError("Metal F32 GPU runner requires macOS (Apple Metal)")
    _ensure_private_dir(cache_dir)
    key = _compute_cache_key(lam_bin, f"metal|{entry}|{metal_symbol}|{wrap_name}|{opt_flag}")
    out_dir = os.path.join(cache_dir, f"{subdir}_{key}")
    _ensure_private_dir(out_dir)

    dylib = os.path.join(out_dir, "libkernel_metal.dylib")
    bm_src = os.path.join(out_dir, "bench_metal.m")
    metal_src = os.path.join(out_dir, "kernel.metal")
    w_src = os.path.join(out_dir, "wrap_metal.m")
    lay_src = os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")

    watch_paths = _corpus_source_paths()
    if lam_bin is not None:
        watch_paths.append(os.path.realpath(lam_bin))
    src_mtime = max(os.path.getmtime(p) for p in watch_paths if os.path.exists(p))

    need_compile = rebuild or (not os.path.isfile(bm_src)) or (not os.path.isfile(metal_src)) or (
        lam_bin is not None and os.path.getmtime(bm_src) < src_mtime
    )
    if need_compile:
        if lam_bin is None:
            raise RuntimeError(f"Missing compiled {bm_src} and could not locate `lam` CLI.")
        print(f"Compiling Metal {entry} via {lam_bin} -> {out_dir} ...")
        subprocess.run(
            [lam_bin, "compile", "-corpus", lay_src, "-entry", entry, "-out", out_dir],
            check=True,
        )
    wrap_src = _generate_metal_wrapper_m(bm_src, metal_src, metal_symbol, wrap_name)
    if rebuild or (not os.path.isfile(w_src)) or open(w_src, encoding="utf-8").read() != wrap_src:
        with open(w_src, "w", encoding="utf-8") as f:
            f.write(wrap_src)
    if (
        rebuild
        or need_compile
        or (not os.path.isfile(dylib))
        or os.path.getmtime(dylib) < max(os.path.getmtime(bm_src), os.path.getmtime(w_src))
    ):
        cmd = _clang_cmd() + [
            "-x", "objective-c", "-fobjc-arc", opt_flag, "-shared", "-fPIC",
            "-framework", "Foundation", "-framework", "Metal",
            w_src, "-lm", "-o", dylib,
        ]
        print(f"Building Metal shared library {dylib} ({opt_flag}) ...")
        subprocess.run(cmd, check=True)
    _assert_safe_cache_path(out_dir, is_dir=True)
    _assert_safe_cache_path(dylib, is_dir=False)
    return dylib


class SeakeepingFsiEngine:
    """Zero-overhead in-process C99 `-O3` runner for both primal `sk_evolve_two_level_fsi_f64`
    and reverse-mode `@grad` `sk_evolve_two_level_fsi_f64.vjp`."""

    def __init__(self, lam_bin: str | None, cache_dir: str, rebuild: bool = False):
        primal_so = ensure_dylib(
            lam_bin, "sk_evolve_two_level_fsi_f64", cache_dir, "sk_primal", _PRIMAL_WRAP_C, rebuild=rebuild
        )
        vjp_so = ensure_dylib(
            lam_bin, "sk_evolve_two_level_fsi_f64.vjp", cache_dir, "sk_vjp", _VJP_WRAP_C, rebuild=rebuild
        )
        self.lib_p = ctypes.CDLL(primal_so)
        self.lib_v = ctypes.CDLL(vjp_so)

        self.fn_p = self.lib_p.wrap_primal
        self.fn_v = self.lib_v.wrap_vjp

        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_v3_p = ctypes.POINTER(Vec3F64)

        common_in = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_v3_p, c_i32_p, c_dbl_p, c_dbl_p, c_v3_p, c_dbl_p,
            ctypes.POINTER(Tup3I32), ctypes.c_double, ctypes.c_double, ctypes.c_int32,
            ctypes.POINTER(SkCutPhysCfgC),
            ctypes.POINTER(SkCutWaveC), ctypes.POINTER(SkCutSeaCompC), ctypes.c_int32,
            c_dbl_p, c_i32_p, c_dbl_p,
            ctypes.POINTER(SdfTwoLevelDimsC), ctypes.POINTER(SdfTwoLevelGeomC), ctypes.POINTER(SdfPoseC),
            ctypes.POINTER(FoilArr4C),
            ctypes.c_double,
        ]
        self.fn_p.argtypes = common_in + [c_dbl_p, c_u32_p]
        self.fn_p.restype = None

        self.fn_v.argtypes = common_in + [
            ctypes.c_double,  # in_dOut
            c_v3_p, c_dbl_p, c_dbl_p, c_v3_p, c_dbl_p,
            c_dbl_p, c_dbl_p, ctypes.POINTER(SkCutPhysCfgCotC),
            ctypes.POINTER(SkCutWaveC), ctypes.POINTER(SkCutSeaCompC),
            c_dbl_p, c_dbl_p, ctypes.POINTER(SdfTwoLevelGeomC),
            ctypes.POINTER(SdfPoseC), ctypes.POINTER(FoilArr4CotC), c_dbl_p, c_u32_p,
        ]
        self.fn_v.restype = None

    @staticmethod
    def _validate_bc_and_sponge(bc_tag, sponge_w, dims):
        bc_i32 = np.asarray(bc_tag, dtype=np.int32)
        if bc_i32.shape != tuple(dims):
            raise ValueError(f"Expected bc_tag shape {tuple(dims)}, got {bc_i32.shape}")
        if np.any((bc_i32 < BC_FLUID) | (bc_i32 > BC_DIRICHLET_INLET)):
            raise ValueError(f"Invalid bc_tag values outside [{BC_FLUID}..{BC_DIRICHLET_INLET}]")
        if bc_i32.shape[0] > 1 and np.any(bc_i32[1:, :, :] == BC_DIRICHLET_INLET):
            raise ValueError(
                "BC_DIRICHLET_INLET is only supported on the outer x-min face (ix == 0); "
                "found BC_DIRICHLET_INLET at ix > 0"
            )
        sp_f64 = np.asarray(sponge_w, dtype=np.float64)
        if sp_f64.shape != tuple(dims):
            raise ValueError(f"Expected sponge_w shape {tuple(dims)}, got {sp_f64.shape}")
        return np.ascontiguousarray(bc_i32, dtype=np.int32), np.ascontiguousarray(sp_f64, dtype=np.float64)

    @staticmethod
    def _resolve_wave(wave, sea_comps, sea_enable: int, water_depth: float | None = None) -> dict:
        default_wave = {"amp": 0.0, "kx": 1.0, "ky": 0.0, "omega0": 0.0, "omegaE": 0.0, "phase0": 0.0, "depth": 1.0}
        sea_on = int(sea_enable) != 0
        if wave is None:
            if sea_on:
                if water_depth is None:
                    raise ValueError(
                        "sea_enable requires an explicit basin water depth: pass `water_depth=<meters>` "
                        "or a `wave` dict with `depth > 0`"
                    )
                d = float(water_depth)
                if not (math.isfinite(d) and d > 0.0):
                    raise ValueError(f"water_depth must be finite and > 0, got {water_depth}")
                w = dict(default_wave, depth=d)
            elif water_depth is not None:
                d = float(water_depth)
                if not (math.isfinite(d) and d > 0.0):
                    raise ValueError(f"water_depth must be finite and > 0, got {water_depth}")
                w = dict(default_wave, depth=d)
            else:
                w = default_wave
        else:
            if "depth" not in wave:
                raise ValueError("wave dict must include an explicit positive 'depth'")
            d = float(wave["depth"])
            if not (math.isfinite(d) and d > 0.0):
                raise ValueError(f"wave['depth'] must be finite and > 0, got {wave['depth']}")
            if water_depth is not None and abs(float(water_depth) - d) > 1e-12:
                raise ValueError(f"Conflicting water_depth ({water_depth}) and wave['depth'] ({d})")
            w = dict(wave, depth=d)
        if sea_on and sea_comps:
            for idx, c in enumerate(sea_comps):
                if "depth" in c and abs(float(c["depth"]) - w["depth"]) > 1e-12:
                    raise ValueError(
                        f"sea_comps[{idx}]['depth'] ({c['depth']}) does not match basin water depth ({w['depth']})"
                    )
        return w

    def _make_structs(self, dims, phys, brick, cg, pivot, quat, demi_off, wave=None, sea_comps=None, sea_enable=0, water_depth=None):
        nx, ny, nz = dims
        dims_c = Tup3I32(nx, Tup2I32(ny, nz))
        phys_c = SkCutPhysCfgC(
            phys["rhoWater"], phys["rhoAir"], phys["nu"], phys["nuAlpha"],
            phys["gammaBrink"], phys["uInf"], phys["gravZ"], float(phys.get("zRef", 0.0)),
            float(phys.get("cAlphaSmooth", 0.0)), int(phys["pcgMaxIt"]),
        )
        w = self._resolve_wave(wave, sea_comps, sea_enable, water_depth=water_depth)
        wave_c = SkCutWaveC(
            SkCutWaveAmpKC(float(w["amp"]), ComplexF64(float(w["kx"]), float(w["ky"]))),
            SkCutWaveFreqC(
                ComplexF64(float(w["omega0"]), float(w["omegaE"])),
                ComplexF64(float(w["phase0"]), float(w["depth"])),
            ),
        )
        fnx, fny, fnz = brick["fine_dims"]
        bdx, bdy, bdz = brick["block_dims"]
        cnx, cny, cnz = brick["coarse_dims"]
        bdims_c = SdfTwoLevelDimsC(
            fnx, fny, fnz, int(brick["block_size"]), bdx, bdy, bdz, cnx, cny, cnz, int(brick["sym_axis"])
        )
        bgeom_c = SdfTwoLevelGeomC(
            Vec3F64(*brick["fine_origin"]), Vec3F64(*brick["fine_spacing"]),
            Vec3F64(*brick["coarse_origin"]), Vec3F64(*brick["coarse_spacing"]),
            float(brick["sym_value"]),
        )
        pose_c = SdfPoseC(
            Vec3F64(*cg), Vec3F64(*pivot),
            Quat2x2C(ComplexF64(quat[0], quat[1]), ComplexF64(quat[2], quat[3])),
            float(demi_off),
        )
        return dims_c, phys_c, wave_c, bdims_c, bgeom_c, pose_c

    def _make_sea_array(self, sea_comps):
        comps = sea_comps or [{"amp": 0.0, "kx": 1.0, "ky": 0.0, "omega0": 0.0, "omegaE": 0.0, "phase0": 0.0}]
        arr = (SkCutSeaCompC * len(comps))()
        for i, c in enumerate(comps):
            arr[i] = SkCutSeaCompC(
                SkCutWaveAmpKC(float(c["amp"]), ComplexF64(float(c["kx"]), float(c["ky"]))),
                SkCutSeaCompFreqC(float(c["omega0"]), ComplexF64(float(c["omegaE"]), float(c["phase0"]))),
            )
        return arr, len(comps)

    @staticmethod
    def _make_foils_arr(foils: list[Foil3D] | None) -> FoilArr4C:
        if foils is None:
            specs = [Foil3D(active=False) for _ in range(4)]
        else:
            if len(foils) > 4:
                raise ValueError(f"Expected at most 4 foils, got {len(foils)}")
            specs = list(foils) + [Foil3D(active=False) for _ in range(4 - len(foils))]
        arr = FoilArr4C()
        for i, f in enumerate(specs):
            sec = [float(x) for x in lam_params(f.section_kwargs)]
            arr.el[i] = SdfFoil3DC(
                section=H105ParamsC(*sec),
                planform=FoilPlanformC(
                    float(f.span_min), float(f.span_max), float(f.chord_root), float(f.chord_tip),
                    float(f.sweep_tip), float(f.dihedral_tip), float(f.twist_root), float(f.twist_tip),
                    float(f.d_thickness_tip), float(f.d_camber_tip), float(f.tip_radius),
                    1 if f.cap_min else 0,
                ),
                mountOrigin=Vec3F64(*[float(v) for v in f.mount_origin]),
                mountQuat=Quat2x2C(
                    ComplexF64(float(f.mount_quat[0]), float(f.mount_quat[1])),
                    ComplexF64(float(f.mount_quat[2]), float(f.mount_quat[3])),
                ),
                symAxis=int(f.sym_axis),
                symValue=float(f.sym_value),
                demiOff=float(f.demi_off),
                csgOp=int(f.csg_op),
                smoothK=float(f.smooth_k),
                active=1 if f.active else 0,
            )
        return arr

    def eval_primal(
        self, pts, bc_tag, sponge_w, alpha0, vel0, p0, dims, dx, dt, steps, phys,
        pool, slots, coarse, brick, cg, pivot, quat, demi_off, eps_sdf,
        wave=None, sea_comps=None, sea_enable: int = 0, water_depth: float | None = None,
        foils: list[Foil3D] | None = None,
    ) -> float:
        pts_a = np.ascontiguousarray(pts, dtype=np.float64)
        bc_a, sp_a = self._validate_bc_and_sponge(bc_tag, sponge_w, dims)
        a0_a = np.ascontiguousarray(alpha0, dtype=np.float64)
        v0_a = np.ascontiguousarray(vel0, dtype=np.float64)
        p0_a = np.ascontiguousarray(p0, dtype=np.float64)
        pool_a = np.ascontiguousarray(pool, dtype=np.float64)
        slots_a = np.ascontiguousarray(slots, dtype=np.int32)
        coarse_a = np.ascontiguousarray(coarse, dtype=np.float64)
        dims_c, phys_c, wave_c, bdims_c, bgeom_c, pose_c = self._make_structs(
            dims, phys, brick, cg, pivot, quat, demi_off,
            wave=wave, sea_comps=sea_comps, sea_enable=sea_enable, water_depth=water_depth,
        )
        foils_c = self._make_foils_arr(foils)
        sea_arr, K = self._make_sea_array(sea_comps)
        out_fx = ctypes.c_double(0.0)
        flt = ctypes.c_uint32(0)
        self.fn_p(
            bc_a.size, K, pool_a.size, slots_a.size, coarse_a.size,
            pts_a.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            bc_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sp_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            a0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            v0_a.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            p0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(dims_c), float(dx), float(dt), int(steps), ctypes.byref(phys_c),
            ctypes.byref(wave_c), sea_arr, int(sea_enable),
            pool_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            slots_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            coarse_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(bdims_c), ctypes.byref(bgeom_c), ctypes.byref(pose_c),
            ctypes.byref(foils_c), float(eps_sdf),
            ctypes.byref(out_fx), ctypes.byref(flt),
        )
        if flt.value != 0:
            raise RuntimeError(f"Primal fault=0x{flt.value:x}")
        return float(out_fx.value)

    def eval_vjp(
        self, pts, bc_tag, sponge_w, alpha0, vel0, p0, dims, dx, dt, steps, phys,
        pool, slots, coarse, brick, cg, pivot, quat, demi_off, eps_sdf,
        wave=None, sea_comps=None, sea_enable: int = 0, water_depth: float | None = None,
        foils: list[Foil3D] | None = None,
    ) -> dict:
        pts_a = np.ascontiguousarray(pts, dtype=np.float64)
        bc_a, sp_a = self._validate_bc_and_sponge(bc_tag, sponge_w, dims)
        a0_a = np.ascontiguousarray(alpha0, dtype=np.float64)
        v0_a = np.ascontiguousarray(vel0, dtype=np.float64)
        p0_a = np.ascontiguousarray(p0, dtype=np.float64)
        pool_a = np.ascontiguousarray(pool, dtype=np.float64)
        slots_a = np.ascontiguousarray(slots, dtype=np.int32)
        coarse_a = np.ascontiguousarray(coarse, dtype=np.float64)
        dims_c, phys_c, wave_c, bdims_c, bgeom_c, pose_c = self._make_structs(
            dims, phys, brick, cg, pivot, quat, demi_off,
            wave=wave, sea_comps=sea_comps, sea_enable=sea_enable, water_depth=water_depth,
        )
        foils_c = self._make_foils_arr(foils)
        sea_arr, K = self._make_sea_array(sea_comps)

        N, P, S, C = bc_a.size, pool_a.size, slots_a.size, coarse_a.size
        d_pts = np.zeros((N, 3), dtype=np.float64)
        d_sp = np.zeros(N, dtype=np.float64)
        d_a0 = np.zeros(N, dtype=np.float64)
        d_v0 = np.zeros((N, 3), dtype=np.float64)
        d_p0 = np.zeros(N, dtype=np.float64)
        d_dx = ctypes.c_double(0.0)
        d_dt = ctypes.c_double(0.0)
        d_phys = SkCutPhysCfgCotC()
        d_wave = SkCutWaveC()
        d_sea = (SkCutSeaCompC * K)()
        d_pool = np.zeros(P, dtype=np.float64)
        d_coarse = np.zeros(C, dtype=np.float64)
        d_bgeom = SdfTwoLevelGeomC()
        d_pose = SdfPoseC()
        d_foils = FoilArr4CotC()
        d_eps = ctypes.c_double(0.0)
        flt = ctypes.c_uint32(0)

        self.fn_v(
            N, K, P, S, C,
            pts_a.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            bc_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sp_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            a0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            v0_a.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            p0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(dims_c), float(dx), float(dt), int(steps), ctypes.byref(phys_c),
            ctypes.byref(wave_c), sea_arr, int(sea_enable),
            pool_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            slots_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            coarse_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(bdims_c), ctypes.byref(bgeom_c), ctypes.byref(pose_c),
            ctypes.byref(foils_c), float(eps_sdf),
            1.0,  # dOut = 1.0
            d_pts.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            d_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d_a0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d_v0.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            d_p0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(d_dx), ctypes.byref(d_dt), ctypes.byref(d_phys),
            ctypes.byref(d_wave), d_sea,
            d_pool.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d_coarse.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(d_bgeom), ctypes.byref(d_pose), ctypes.byref(d_foils), ctypes.byref(d_eps),
            ctypes.byref(flt),
        )
        if flt.value != 0:
            raise RuntimeError(f"VJP fault=0x{flt.value:x}")
        return {
            "d_pool": d_pool,
            "d_coarse": d_coarse,
            "d_sponge_w": d_sp,
            "d_wave_amp": float(d_wave.ampK.amp),
            "d_cg": np.array([d_pose.cg.x, d_pose.cg.y, d_pose.cg.z], dtype=np.float64),
            "d_quat": np.array([d_pose.quat.wx.re, d_pose.quat.wx.im, d_pose.quat.yz.re, d_pose.quat.yz.im], dtype=np.float64),
            "d_demi": float(d_pose.demihullOffset),
            "d_uInf": float(d_phys.uInf),
            "d_cAlphaSmooth": float(d_phys.cAlphaSmooth),
            "d_foils": [
                {
                    "thickness": float(d_foils.el[i].section.thickness),
                    "xThickness": float(d_foils.el[i].section.xThickness),
                    "camber": float(d_foils.el[i].section.camber),
                    "xCamber": float(d_foils.el[i].section.xCamber),
                    "chordRoot": float(d_foils.el[i].planform.chordRoot),
                    "chordTip": float(d_foils.el[i].planform.chordTip),
                    "sweepTip": float(d_foils.el[i].planform.sweepTip),
                    "dihedralTip": float(d_foils.el[i].planform.dihedralTip),
                    "twistRoot": float(d_foils.el[i].planform.twistRoot),
                    "twistTip": float(d_foils.el[i].planform.twistTip),
                    "dThicknessTip": float(d_foils.el[i].planform.dThicknessTip),
                    "dCamberTip": float(d_foils.el[i].planform.dCamberTip),
                    "mountOrigin": np.array([
                        d_foils.el[i].mountOrigin.x,
                        d_foils.el[i].mountOrigin.y,
                        d_foils.el[i].mountOrigin.z,
                    ], dtype=np.float64),
                    "mountQuat": np.array([
                        d_foils.el[i].mountQuat.wx.re,
                        d_foils.el[i].mountQuat.wx.im,
                        d_foils.el[i].mountQuat.yz.re,
                        d_foils.el[i].mountQuat.yz.im,
                    ], dtype=np.float64),
                    "smoothK": float(d_foils.el[i].smoothK),
                }
                for i in range(4)
            ],
        }


class SeakeepingFsiMetalF32Engine:
    """In-process Apple Metal GPU native-F32 runner for `sk_evolve_two_level_fsi_f32`
    and its reverse-mode `@grad` `sk_evolve_two_level_fsi_f32.vjp` (fast coarse optimization
    stage prior to multi-threaded F64 polish)."""

    is_f32 = True

    def __init__(self, lam_bin: str | None, cache_dir: str, rebuild: bool = False):
        primal_so = ensure_metal_dylib_dynamic(
            lam_bin,
            "sk_evolve_two_level_fsi_f32",
            "lam_cfd__seakeeping__sk_evolve_two_level_fsi_f32_metal_run",
            "wrap_primal_f32_metal",
            cache_dir,
            "sk_primal_f32_metal",
            opt_flag="-O2",
            rebuild=rebuild,
        )
        vjp_so = ensure_metal_dylib_dynamic(
            lam_bin,
            "sk_evolve_two_level_fsi_f32.vjp",
            "lam_cfd__seakeeping__sk_evolve_two_level_fsi_f32__vjp_metal_run",
            "wrap_vjp_f32_metal",
            cache_dir,
            "sk_vjp_f32_metal",
            opt_flag="-O2",
            rebuild=rebuild,
        )
        self.lib_p = ctypes.CDLL(primal_so)
        self.lib_v = ctypes.CDLL(vjp_so)
        self.fn_p = self.lib_p.wrap_primal_f32_metal
        self.fn_v = self.lib_v.wrap_vjp_f32_metal

        c_void_p = ctypes.c_void_p
        c_flt_p = ctypes.POINTER(ctypes.c_float)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)

        common_in = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            ctypes.POINTER(Tup3I32), ctypes.c_float, ctypes.c_float, ctypes.c_int32,
            ctypes.POINTER(SkCutPhysCfgF32C),
            ctypes.POINTER(SkCutWaveF32C), c_void_p, ctypes.c_int32,
            c_void_p, c_void_p, c_void_p,
            ctypes.POINTER(SdfTwoLevelDimsC), ctypes.POINTER(SdfTwoLevelGeomF32C), ctypes.POINTER(SdfPoseF32C),
            ctypes.POINTER(FoilArr4F32C),
            ctypes.c_float,
        ]
        self.fn_p.argtypes = common_in + [c_flt_p, c_u32_p]
        self.fn_p.restype = None

        self.fn_v.argtypes = common_in + [
            ctypes.c_float,  # in_dOut
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_flt_p, c_flt_p, ctypes.POINTER(SkCutPhysCfgF32CotC),
            ctypes.POINTER(SkCutWaveF32C), c_void_p,
            c_void_p, c_void_p, ctypes.POINTER(SdfTwoLevelGeomF32C),
            ctypes.POINTER(SdfPoseF32C), ctypes.POINTER(FoilArr4F32CotC), c_flt_p, c_u32_p,
        ]
        self.fn_v.restype = None

    def _make_structs(self, dims, phys, brick, cg, pivot, quat, demi_off, wave=None, sea_comps=None, sea_enable=0, water_depth=None):
        nx, ny, nz = dims
        dims_c = Tup3I32(nx, Tup2I32(ny, nz))
        phys_c = SkCutPhysCfgF32C(
            float(phys["rhoWater"]), float(phys["rhoAir"]), float(phys["nu"]), float(phys["nuAlpha"]),
            float(phys["gammaBrink"]), float(phys["uInf"]), float(phys["gravZ"]), float(phys.get("zRef", 0.0)),
            float(phys.get("cAlphaSmooth", 0.0)), int(phys["pcgMaxIt"]),
        )
        w = SeakeepingFsiEngine._resolve_wave(wave, sea_comps, sea_enable, water_depth=water_depth)
        wave_c = SkCutWaveF32C(
            SkCutWaveAmpKF32C(float(w["amp"]), ComplexF32(float(w["kx"]), float(w["ky"]))),
            SkCutWaveFreqF32C(
                ComplexF32(float(w["omega0"]), float(w["omegaE"])),
                ComplexF32(float(w["phase0"]), float(w["depth"])),
            ),
        )
        fnx, fny, fnz = brick["fine_dims"]
        bdx, bdy, bdz = brick["block_dims"]
        cnx, cny, cnz = brick["coarse_dims"]
        bdims_c = SdfTwoLevelDimsC(
            fnx, fny, fnz, int(brick["block_size"]), bdx, bdy, bdz, cnx, cny, cnz, int(brick["sym_axis"])
        )
        bgeom_c = SdfTwoLevelGeomF32C(
            Vec3F32(*brick["fine_origin"]), Vec3F32(*brick["fine_spacing"]),
            Vec3F32(*brick["coarse_origin"]), Vec3F32(*brick["coarse_spacing"]),
            float(brick["sym_value"]),
        )
        pose_c = SdfPoseF32C(
            Vec3F32(*cg), Vec3F32(*pivot),
            Quat2x2F32C(ComplexF32(quat[0], quat[1]), ComplexF32(quat[2], quat[3])),
            float(demi_off),
        )
        return dims_c, phys_c, wave_c, bdims_c, bgeom_c, pose_c

    def _make_sea_array(self, sea_comps):
        comps = sea_comps or [{"amp": 0.0, "kx": 1.0, "ky": 0.0, "omega0": 0.0, "omegaE": 0.0, "phase0": 0.0}]
        arr = (SkCutSeaCompF32C * len(comps))()
        for i, c in enumerate(comps):
            arr[i] = SkCutSeaCompF32C(
                SkCutWaveAmpKF32C(float(c["amp"]), ComplexF32(float(c["kx"]), float(c["ky"]))),
                SkCutSeaCompFreqF32C(float(c["omega0"]), ComplexF32(float(c["omegaE"]), float(c["phase0"]))),
            )
        return arr, len(comps)

    @staticmethod
    def _make_foils_arr(foils: list[Foil3D] | None) -> FoilArr4F32C:
        if foils is None:
            foils = []
        padded = list(foils[:4]) + [Foil3D(active=False) for _ in range(max(0, 4 - len(foils)))]
        arr = FoilArr4F32C()
        for i, f in enumerate(padded):
            sec = [float(x) for x in lam_params(f.section_kwargs)]
            arr.el[i] = SdfFoil3DF32C(
                section=H105ParamsF32C(*sec),
                planform=FoilPlanformF32C(
                    float(f.span_min), float(f.span_max),
                    float(f.chord_root), float(f.chord_tip),
                    float(f.sweep_tip), float(f.dihedral_tip),
                    float(f.twist_root), float(f.twist_tip),
                    float(f.d_thickness_tip), float(f.d_camber_tip),
                    float(f.tip_radius), 1 if f.cap_min else 0,
                ),
                mountOrigin=Vec3F32(*f.mount_origin),
                mountQuat=Quat2x2F32C(
                    ComplexF32(float(f.mount_quat[0]), float(f.mount_quat[1])),
                    ComplexF32(float(f.mount_quat[2]), float(f.mount_quat[3])),
                ),
                symAxis=int(f.sym_axis),
                symValue=float(f.sym_value),
                demiOff=float(f.demi_off),
                csgOp=int(f.csg_op),
                smoothK=float(f.smooth_k),
                active=1 if f.active else 0,
            )
        return arr

    def eval_primal(
        self, pts, bc_tag, sponge_w, alpha0, vel0, p0, dims, dx, dt, steps, phys,
        pool, slots, coarse, brick, cg, pivot, quat, demi_off, eps_sdf,
        wave=None, sea_comps=None, sea_enable: int = 0, water_depth: float | None = None,
        foils: list[Foil3D] | None = None,
    ) -> float:
        pts_a = np.ascontiguousarray(pts, dtype=np.float32)
        bc_a, sp_f64 = SeakeepingFsiEngine._validate_bc_and_sponge(bc_tag, sponge_w, dims)
        sp_a = np.ascontiguousarray(sp_f64, dtype=np.float32)
        a0_a = np.ascontiguousarray(alpha0, dtype=np.float32)
        v0_a = np.ascontiguousarray(vel0, dtype=np.float32)
        p0_a = np.ascontiguousarray(p0, dtype=np.float32)
        pool_a = np.ascontiguousarray(pool, dtype=np.float32)
        slots_a = np.ascontiguousarray(slots, dtype=np.int32)
        coarse_a = np.ascontiguousarray(coarse, dtype=np.float32)
        dims_c, phys_c, wave_c, bdims_c, bgeom_c, pose_c = self._make_structs(
            dims, phys, brick, cg, pivot, quat, demi_off,
            wave=wave, sea_comps=sea_comps, sea_enable=sea_enable, water_depth=water_depth,
        )
        foils_c = self._make_foils_arr(foils)
        sea_arr, K = self._make_sea_array(sea_comps)
        out_fx = ctypes.c_float(0.0)
        flt = ctypes.c_uint32(0)
        self.fn_p(
            bc_a.size, K, pool_a.size, slots_a.size, coarse_a.size,
            pts_a.ctypes.data, bc_a.ctypes.data, sp_a.ctypes.data,
            a0_a.ctypes.data, v0_a.ctypes.data, p0_a.ctypes.data,
            ctypes.byref(dims_c), float(dx), float(dt), int(steps), ctypes.byref(phys_c),
            ctypes.byref(wave_c), ctypes.addressof(sea_arr), int(sea_enable),
            pool_a.ctypes.data, slots_a.ctypes.data, coarse_a.ctypes.data,
            ctypes.byref(bdims_c), ctypes.byref(bgeom_c), ctypes.byref(pose_c),
            ctypes.byref(foils_c), float(eps_sdf),
            ctypes.byref(out_fx), ctypes.byref(flt),
        )
        if flt.value != 0:
            raise RuntimeError(f"Metal F32 primal fault=0x{flt.value:x}")
        return float(out_fx.value)

    def eval_vjp(
        self, pts, bc_tag, sponge_w, alpha0, vel0, p0, dims, dx, dt, steps, phys,
        pool, slots, coarse, brick, cg, pivot, quat, demi_off, eps_sdf,
        wave=None, sea_comps=None, sea_enable: int = 0, water_depth: float | None = None,
        foils: list[Foil3D] | None = None,
    ) -> dict:
        pts_a = np.ascontiguousarray(pts, dtype=np.float32)
        bc_a, sp_f64 = SeakeepingFsiEngine._validate_bc_and_sponge(bc_tag, sponge_w, dims)
        sp_a = np.ascontiguousarray(sp_f64, dtype=np.float32)
        a0_a = np.ascontiguousarray(alpha0, dtype=np.float32)
        v0_a = np.ascontiguousarray(vel0, dtype=np.float32)
        p0_a = np.ascontiguousarray(p0, dtype=np.float32)
        pool_a = np.ascontiguousarray(pool, dtype=np.float32)
        slots_a = np.ascontiguousarray(slots, dtype=np.int32)
        coarse_a = np.ascontiguousarray(coarse, dtype=np.float32)
        dims_c, phys_c, wave_c, bdims_c, bgeom_c, pose_c = self._make_structs(
            dims, phys, brick, cg, pivot, quat, demi_off,
            wave=wave, sea_comps=sea_comps, sea_enable=sea_enable, water_depth=water_depth,
        )
        foils_c = self._make_foils_arr(foils)
        sea_arr, K = self._make_sea_array(sea_comps)

        N, P, S, C = bc_a.size, pool_a.size, slots_a.size, coarse_a.size
        d_pts = np.zeros((N, 3), dtype=np.float32)
        d_sp = np.zeros(N, dtype=np.float32)
        d_a0 = np.zeros(N, dtype=np.float32)
        d_v0 = np.zeros((N, 3), dtype=np.float32)
        d_p0 = np.zeros(N, dtype=np.float32)
        d_dx = ctypes.c_float(0.0)
        d_dt = ctypes.c_float(0.0)
        d_phys = SkCutPhysCfgF32CotC()
        d_wave = SkCutWaveF32C()
        d_sea = (SkCutSeaCompF32C * K)()
        d_pool = np.zeros(P, dtype=np.float32)
        d_coarse = np.zeros(C, dtype=np.float32)
        d_bgeom = SdfTwoLevelGeomF32C()
        d_pose = SdfPoseF32C()
        d_foils = FoilArr4F32CotC()
        d_eps = ctypes.c_float(0.0)
        flt = ctypes.c_uint32(0)

        self.fn_v(
            N, K, P, S, C,
            pts_a.ctypes.data, bc_a.ctypes.data, sp_a.ctypes.data,
            a0_a.ctypes.data, v0_a.ctypes.data, p0_a.ctypes.data,
            ctypes.byref(dims_c), float(dx), float(dt), int(steps), ctypes.byref(phys_c),
            ctypes.byref(wave_c), ctypes.addressof(sea_arr), int(sea_enable),
            pool_a.ctypes.data, slots_a.ctypes.data, coarse_a.ctypes.data,
            ctypes.byref(bdims_c), ctypes.byref(bgeom_c), ctypes.byref(pose_c),
            ctypes.byref(foils_c), float(eps_sdf),
            1.0,  # dOut = 1.0
            d_pts.ctypes.data, d_sp.ctypes.data, d_a0.ctypes.data,
            d_v0.ctypes.data, d_p0.ctypes.data,
            ctypes.byref(d_dx), ctypes.byref(d_dt), ctypes.byref(d_phys),
            ctypes.byref(d_wave), ctypes.addressof(d_sea),
            d_pool.ctypes.data, d_coarse.ctypes.data,
            ctypes.byref(d_bgeom), ctypes.byref(d_pose), ctypes.byref(d_foils), ctypes.byref(d_eps),
            ctypes.byref(flt),
        )
        if flt.value != 0:
            raise RuntimeError(f"Metal F32 VJP fault=0x{flt.value:x}")
        return {
            "d_pool": d_pool.astype(np.float64),
            "d_coarse": d_coarse.astype(np.float64),
            "d_sponge_w": d_sp.astype(np.float64),
            "d_wave_amp": float(d_wave.ampK.amp),
            "d_cg": np.array([d_pose.cg.x, d_pose.cg.y, d_pose.cg.z], dtype=np.float64),
            "d_quat": np.array([d_pose.quat.wx.re, d_pose.quat.wx.im, d_pose.quat.yz.re, d_pose.quat.yz.im], dtype=np.float64),
            "d_demi": float(d_pose.demihullOffset),
            "d_uInf": float(d_phys.uInf),
            "d_cAlphaSmooth": float(d_phys.cAlphaSmooth),
        }


class Seakeeping6DofEngine:
    """In-process C99 runner for coupled 6-DOF FSI (`sk_evolve_two_level_6dof_f64`)
    and its reverse-mode `@grad` VJP (`sk_evolve_two_level_6dof_f64.vjp`)."""

    def __init__(self, lam_bin: str | None, cache_dir: str, rebuild: bool = False, load_vjp: bool = True):
        primal_so = ensure_dylib_dynamic(
            lam_bin,
            "sk_evolve_two_level_6dof_f64",
            "lam_cfd__seakeeping__sk_evolve_two_level_6dof_f64",
            "wrap_primal6",
            cache_dir,
            "sk6_primal",
            opt_flag="-O2",
            rebuild=rebuild,
        )
        self.lib_p = ctypes.CDLL(primal_so)
        self.fn_p = self.lib_p.wrap_primal6
        self.lib_v = None
        self.fn_v = None
        if load_vjp:
            vjp_so = ensure_dylib_dynamic(
                lam_bin,
                "sk_evolve_two_level_6dof_f64.vjp",
                "lam_cfd__seakeeping__sk_evolve_two_level_6dof_f64__vjp",
                "wrap_vjp6",
                cache_dir,
                "sk6_vjp",
                opt_flag="-O1",
                rebuild=rebuild,
            )
            self.lib_v = ctypes.CDLL(vjp_so)
            self.fn_v = self.lib_v.wrap_vjp6

        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_v3_p = ctypes.POINTER(Vec3F64)

        common_in = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_v3_p, c_i32_p, c_dbl_p, c_dbl_p, c_v3_p, c_dbl_p,
            ctypes.POINTER(Rigid6StateC),
            ctypes.POINTER(Tup3I32), ctypes.c_double, ctypes.c_double, ctypes.c_int32,
            ctypes.POINTER(SkCutPhysCfgC),
            ctypes.POINTER(SkCutWaveC), ctypes.POINTER(SkCutSeaCompC), ctypes.c_int32,
            ctypes.POINTER(Rigid6CfgC),
            c_dbl_p, c_i32_p, c_dbl_p,
            ctypes.POINTER(SdfTwoLevelDimsC), ctypes.POINTER(SdfTwoLevelGeomC),
            c_v3_p, ctypes.c_double,
            ctypes.POINTER(FoilArr4C),
            ctypes.c_double,
        ]
        self.fn_p.argtypes = common_in + [ctypes.POINTER(SkCut6DofOutC), c_u32_p]
        self.fn_p.restype = None

        if self.fn_v is not None:
            self.fn_v.argtypes = common_in + [
                ctypes.POINTER(SkCut6DofOutCotC),  # in_dOut
                c_v3_p, c_dbl_p, c_dbl_p, c_v3_p, c_dbl_p,
                ctypes.POINTER(Rigid6StateCotC),
                c_dbl_p, c_dbl_p, ctypes.POINTER(SkCutPhysCfgCotC),
                ctypes.POINTER(SkCutWaveC), ctypes.POINTER(SkCutSeaCompC),
                ctypes.POINTER(Rigid6CfgCotC),
                c_dbl_p, c_dbl_p, ctypes.POINTER(SdfTwoLevelGeomC),
                c_v3_p, c_dbl_p, ctypes.POINTER(FoilArr4CotC), c_dbl_p,
                c_u32_p,
            ]
            self.fn_v.restype = None

    @staticmethod
    def _make_rigid_structs(rigid0: dict, rigid_cfg: dict) -> tuple[Rigid6StateC, Rigid6CfgC]:
        q = rigid0["quat"]
        r0 = Rigid6StateC(
            cg=Vec3F64(*[float(v) for v in rigid0["cg"]]),
            quat=Quat2x2C(ComplexF64(float(q[0]), float(q[1])), ComplexF64(float(q[2]), float(q[3]))),
            vel=Vec3F64(*[float(v) for v in rigid0.get("vel", (0.0, 0.0, 0.0))]),
            omega=Vec3F64(*[float(v) for v in rigid0.get("omega", (0.0, 0.0, 0.0))]),
            accEff=Vec3F64(*[float(v) for v in rigid0.get("accEff", (0.0, 0.0, 0.0))]),
            alphaBEff=Vec3F64(*[float(v) for v in rigid0.get("alphaBEff", (0.0, 0.0, 0.0))]),
            limitHits=int(rigid0.get("limitHits", 0)),
        )
        rc = Rigid6CfgC(
            mass=float(rigid_cfg["mass"]),
            inertiaB=Vec3F64(*[float(v) for v in rigid_cfg["inertiaB"]]),
            gravity=float(rigid_cfg.get("gravity", 9.81)),
            gammaRelax=float(rigid_cfg["gammaRelax"]),
            omegaMoor=float(rigid_cfg["omegaMoor"]),
            fTare=Vec3F64(*[float(v) for v in rigid_cfg.get("fTare", (0.0, 0.0, 0.0))]),
            mTare=Vec3F64(*[float(v) for v in rigid_cfg.get("mTare", (0.0, 0.0, 0.0))]),
            posLim=Vec3F64(*[float(v) for v in rigid_cfg.get("posLim", (1.0, 1.0, 0.5))]),
            cgRef=Vec3F64(*[float(v) for v in rigid_cfg.get("cgRef", rigid0["cg"])]),
            dofMask=int(rigid_cfg["dofMask"]),
        )
        return r0, rc

    def _pack_common(self, pts, bc_tag, sponge_w, alpha0, vel0, p0, rigid0, dims, phys,
                     rigid_cfg, pool, slots, coarse, brick, pivot, wave, sea_comps, sea_enable, water_depth, foils):
        pts_a = np.ascontiguousarray(pts, dtype=np.float64)
        bc_a, sp_a = SeakeepingFsiEngine._validate_bc_and_sponge(bc_tag, sponge_w, dims)
        a0_a = np.ascontiguousarray(alpha0, dtype=np.float64)
        v0_a = np.ascontiguousarray(vel0, dtype=np.float64)
        p0_a = np.ascontiguousarray(p0, dtype=np.float64)
        pool_a = np.ascontiguousarray(pool, dtype=np.float64)
        slots_a = np.ascontiguousarray(slots, dtype=np.int32)
        coarse_a = np.ascontiguousarray(coarse, dtype=np.float64)

        nx, ny, nz = dims
        dims_c = Tup3I32(nx, Tup2I32(ny, nz))
        phys_c = SkCutPhysCfgC(
            phys["rhoWater"], phys["rhoAir"], phys["nu"], phys["nuAlpha"],
            phys["gammaBrink"], phys["uInf"], phys["gravZ"], float(phys.get("zRef", 0.0)),
            float(phys.get("cAlphaSmooth", 0.0)), int(phys["pcgMaxIt"]),
        )
        w = SeakeepingFsiEngine._resolve_wave(wave, sea_comps, sea_enable, water_depth=water_depth)
        wave_c = SkCutWaveC(
            SkCutWaveAmpKC(float(w["amp"]), ComplexF64(float(w["kx"]), float(w["ky"]))),
            SkCutWaveFreqC(
                ComplexF64(float(w["omega0"]), float(w["omegaE"])),
                ComplexF64(float(w["phase0"]), float(w["depth"])),
            ),
        )
        comps = sea_comps or [{"amp": 0.0, "kx": 1.0, "ky": 0.0, "omega0": 0.0, "omegaE": 0.0, "phase0": 0.0}]
        sea_arr = (SkCutSeaCompC * len(comps))()
        for i, c in enumerate(comps):
            sea_arr[i] = SkCutSeaCompC(
                SkCutWaveAmpKC(float(c["amp"]), ComplexF64(float(c["kx"]), float(c["ky"]))),
                SkCutSeaCompFreqC(float(c["omega0"]), ComplexF64(float(c["omegaE"]), float(c["phase0"]))),
            )
        fnx, fny, fnz = brick["fine_dims"]
        bdx, bdy, bdz = brick["block_dims"]
        cnx, cny, cnz = brick["coarse_dims"]
        bdims_c = SdfTwoLevelDimsC(
            fnx, fny, fnz, int(brick["block_size"]), bdx, bdy, bdz, cnx, cny, cnz, int(brick["sym_axis"])
        )
        bgeom_c = SdfTwoLevelGeomC(
            Vec3F64(*brick["fine_origin"]), Vec3F64(*brick["fine_spacing"]),
            Vec3F64(*brick["coarse_origin"]), Vec3F64(*brick["coarse_spacing"]),
            float(brick["sym_value"]),
        )
        r0_c, rc_c = self._make_rigid_structs(rigid0, rigid_cfg)
        piv_c = Vec3F64(*[float(v) for v in pivot])
        foils_c = SeakeepingFsiEngine._make_foils_arr(foils)
        return (
            pts_a, bc_a, sp_a, a0_a, v0_a, p0_a, pool_a, slots_a, coarse_a,
            r0_c, dims_c, phys_c, wave_c, sea_arr, len(comps), rc_c, bdims_c, bgeom_c, piv_c, foils_c,
        )

    def eval_primal(
        self, pts, bc_tag, sponge_w, alpha0, vel0, p0, rigid0, dims, dx, dt, steps, phys, rigid_cfg,
        pool, slots, coarse, brick, pivot=(0.0, 0.0, 0.0), demi_off=0.0, eps_sdf=0.25,
        wave=None, sea_comps=None, sea_enable: int = 0, water_depth: float | None = None,
        foils: list[Foil3D] | None = None,
    ) -> dict:
        (
            pts_a, bc_a, sp_a, a0_a, v0_a, p0_a, pool_a, slots_a, coarse_a,
            r0_c, dims_c, phys_c, wave_c, sea_arr, K, rc_c, bdims_c, bgeom_c, piv_c, foils_c,
        ) = self._pack_common(
            pts, bc_tag, sponge_w, alpha0, vel0, p0, rigid0, dims, phys,
            rigid_cfg, pool, slots, coarse, brick, pivot, wave, sea_comps, sea_enable, water_depth, foils,
        )
        out_c = SkCut6DofOutC()
        flt = ctypes.c_uint32(0)
        self.fn_p(
            bc_a.size, K, pool_a.size, slots_a.size, coarse_a.size,
            pts_a.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            bc_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sp_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            a0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            v0_a.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            p0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(r0_c),
            ctypes.byref(dims_c), float(dx), float(dt), int(steps),
            ctypes.byref(phys_c), ctypes.byref(wave_c), sea_arr, int(sea_enable),
            ctypes.byref(rc_c),
            pool_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            slots_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            coarse_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(bdims_c), ctypes.byref(bgeom_c),
            ctypes.byref(piv_c), float(demi_off),
            ctypes.byref(foils_c), float(eps_sdf),
            ctypes.byref(out_c), ctypes.byref(flt),
        )
        if flt.value != 0:
            raise RuntimeError(f"6-DOF primal fault=0x{flt.value:x}")
        return {
            "cg": np.array([out_c.cg.x, out_c.cg.y, out_c.cg.z], dtype=np.float64),
            "rpy": np.array([out_c.rpy.x, out_c.rpy.y, out_c.rpy.z], dtype=np.float64),
            "vel": np.array([out_c.vel.x, out_c.vel.y, out_c.vel.z], dtype=np.float64),
            "omega": np.array([out_c.omega.x, out_c.omega.y, out_c.omega.z], dtype=np.float64),
            "meanForce": np.array([out_c.meanForce.x, out_c.meanForce.y, out_c.meanForce.z], dtype=np.float64),
            "meanMoment": np.array([out_c.meanMoment.x, out_c.meanMoment.y, out_c.meanMoment.z], dtype=np.float64),
            "meanMotSq": np.array([out_c.meanMotSq.x, out_c.meanMotSq.y, out_c.meanMotSq.z], dtype=np.float64),
            "limitHits": int(out_c.limitHits),
        }

    def eval_vjp(
        self, pts, bc_tag, sponge_w, alpha0, vel0, p0, rigid0, dims, dx, dt, steps, phys, rigid_cfg,
        pool, slots, coarse, brick, d_out: dict, pivot=(0.0, 0.0, 0.0), demi_off=0.0, eps_sdf=0.25,
        wave=None, sea_comps=None, sea_enable: int = 0, water_depth: float | None = None,
        foils: list[Foil3D] | None = None,
    ) -> dict:
        if self.fn_v is None:
            raise RuntimeError("Seakeeping6DofEngine was initialized with load_vjp=False")
        (
            pts_a, bc_a, sp_a, a0_a, v0_a, p0_a, pool_a, slots_a, coarse_a,
            r0_c, dims_c, phys_c, wave_c, sea_arr, K, rc_c, bdims_c, bgeom_c, piv_c, foils_c,
        ) = self._pack_common(
            pts, bc_tag, sponge_w, alpha0, vel0, p0, rigid0, dims, phys,
            rigid_cfg, pool, slots, coarse, brick, pivot, wave, sea_comps, sea_enable, water_depth, foils,
        )
        d_out_c = SkCut6DofOutCotC(
            cg=Vec3F64(*[float(v) for v in d_out.get("cg", (0.0, 0.0, 0.0))]),
            rpy=Vec3F64(*[float(v) for v in d_out.get("rpy", (0.0, 0.0, 0.0))]),
            vel=Vec3F64(*[float(v) for v in d_out.get("vel", (0.0, 0.0, 0.0))]),
            omega=Vec3F64(*[float(v) for v in d_out.get("omega", (0.0, 0.0, 0.0))]),
            meanForce=Vec3F64(*[float(v) for v in d_out.get("meanForce", (0.0, 0.0, 0.0))]),
            meanMoment=Vec3F64(*[float(v) for v in d_out.get("meanMoment", (0.0, 0.0, 0.0))]),
            meanMotSq=Vec3F64(*[float(v) for v in d_out.get("meanMotSq", (0.0, 0.0, 0.0))]),
        )
        N, P, S, C = bc_a.size, pool_a.size, slots_a.size, coarse_a.size
        d_pts = np.zeros((N, 3), dtype=np.float64)
        d_sp = np.zeros(N, dtype=np.float64)
        d_a0 = np.zeros(N, dtype=np.float64)
        d_v0 = np.zeros((N, 3), dtype=np.float64)
        d_p0 = np.zeros(N, dtype=np.float64)
        d_r0 = Rigid6StateCotC()
        d_dx = ctypes.c_double(0.0)
        d_dt = ctypes.c_double(0.0)
        d_phys = SkCutPhysCfgCotC()
        d_wave = SkCutWaveC()
        d_sea = (SkCutSeaCompC * K)()
        d_rc = Rigid6CfgCotC()
        d_pool = np.zeros(P, dtype=np.float64)
        d_coarse = np.zeros(C, dtype=np.float64)
        d_bgeom = SdfTwoLevelGeomC()
        d_piv = Vec3F64()
        d_demi = ctypes.c_double(0.0)
        d_foils = FoilArr4CotC()
        d_eps = ctypes.c_double(0.0)
        flt = ctypes.c_uint32(0)

        self.fn_v(
            N, K, P, S, C,
            pts_a.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            bc_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sp_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            a0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            v0_a.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            p0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(r0_c),
            ctypes.byref(dims_c), float(dx), float(dt), int(steps),
            ctypes.byref(phys_c), ctypes.byref(wave_c), sea_arr, int(sea_enable),
            ctypes.byref(rc_c),
            pool_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            slots_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            coarse_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(bdims_c), ctypes.byref(bgeom_c),
            ctypes.byref(piv_c), float(demi_off),
            ctypes.byref(foils_c), float(eps_sdf),
            ctypes.byref(d_out_c),
            d_pts.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            d_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d_a0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d_v0.ctypes.data_as(ctypes.POINTER(Vec3F64)),
            d_p0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(d_r0),
            ctypes.byref(d_dx), ctypes.byref(d_dt), ctypes.byref(d_phys),
            ctypes.byref(d_wave), d_sea, ctypes.byref(d_rc),
            d_pool.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d_coarse.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(d_bgeom), ctypes.byref(d_piv), ctypes.byref(d_demi),
            ctypes.byref(d_foils), ctypes.byref(d_eps),
            ctypes.byref(flt),
        )
        if flt.value != 0:
            raise RuntimeError(f"6-DOF VJP fault=0x{flt.value:x}")
        return {
            "d_pool": d_pool,
            "d_coarse": d_coarse,
            "d_rigid0_cg": np.array([d_r0.cg.x, d_r0.cg.y, d_r0.cg.z], dtype=np.float64),
            "d_rigid0_quat": np.array([d_r0.quat.wx.re, d_r0.quat.wx.im, d_r0.quat.yz.re, d_r0.quat.yz.im], dtype=np.float64),
            "d_rigid0_vel": np.array([d_r0.vel.x, d_r0.vel.y, d_r0.vel.z], dtype=np.float64),
            "d_rigid0_omega": np.array([d_r0.omega.x, d_r0.omega.y, d_r0.omega.z], dtype=np.float64),
            "d_inertiaB": np.array([d_rc.inertiaB.x, d_rc.inertiaB.y, d_rc.inertiaB.z], dtype=np.float64),
            "d_mass": float(d_rc.mass),
            "d_foils": [
                {
                    "thickness": float(d_foils.el[i].section.thickness),
                    "camber": float(d_foils.el[i].section.camber),
                    "chordRoot": float(d_foils.el[i].planform.chordRoot),
                    "chordTip": float(d_foils.el[i].planform.chordTip),
                    "sweepTip": float(d_foils.el[i].planform.sweepTip),
                    "dihedralTip": float(d_foils.el[i].planform.dihedralTip),
                    "twistRoot": float(d_foils.el[i].planform.twistRoot),
                    "twistTip": float(d_foils.el[i].planform.twistTip),
                    "dThicknessTip": float(d_foils.el[i].planform.dThicknessTip),
                    "dCamberTip": float(d_foils.el[i].planform.dCamberTip),
                    "mountOrigin": np.array([
                        d_foils.el[i].mountOrigin.x,
                        d_foils.el[i].mountOrigin.y,
                        d_foils.el[i].mountOrigin.z,
                    ], dtype=np.float64),
                    "smoothK": float(d_foils.el[i].smoothK),
                }
                for i in range(4)
            ],
        }


class SeakeepingFsiMetalF32Engine:
    """In-process Apple Metal GPU native-F32 runner for `sk_evolve_two_level_fsi_f32`
    and its reverse-mode `@grad` `sk_evolve_two_level_fsi_f32.vjp` (fast coarse optimization
    stage prior to multi-threaded F64 polish)."""

    is_f32 = True

    def __init__(self, lam_bin: str | None, cache_dir: str, rebuild: bool = False):
        primal_so = ensure_metal_dylib_dynamic(
            lam_bin,
            "sk_evolve_two_level_fsi_f32",
            "lam_cfd__seakeeping__sk_evolve_two_level_fsi_f32_metal_run",
            "wrap_primal_f32_metal",
            cache_dir,
            "sk_primal_f32_metal",
            opt_flag="-O2",
            rebuild=rebuild,
        )
        vjp_so = ensure_metal_dylib_dynamic(
            lam_bin,
            "sk_evolve_two_level_fsi_f32.vjp",
            "lam_cfd__seakeeping__sk_evolve_two_level_fsi_f32__vjp_metal_run",
            "wrap_vjp_f32_metal",
            cache_dir,
            "sk_vjp_f32_metal",
            opt_flag="-O2",
            rebuild=rebuild,
        )
        self.lib_p = ctypes.CDLL(primal_so)
        self.lib_v = ctypes.CDLL(vjp_so)
        self.fn_p = self.lib_p.wrap_primal_f32_metal
        self.fn_v = self.lib_v.wrap_vjp_f32_metal

        c_void_p = ctypes.c_void_p
        c_flt_p = ctypes.POINTER(ctypes.c_float)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)

        common_in = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            ctypes.POINTER(Tup3I32), ctypes.c_float, ctypes.c_float, ctypes.c_int32,
            ctypes.POINTER(SkCutPhysCfgF32C),
            ctypes.POINTER(SkCutWaveF32C), c_void_p, ctypes.c_int32,
            c_void_p, c_void_p, c_void_p,
            ctypes.POINTER(SdfTwoLevelDimsC), ctypes.POINTER(SdfTwoLevelGeomF32C), ctypes.POINTER(SdfPoseF32C),
            ctypes.POINTER(FoilArr4F32C),
            ctypes.c_float,
        ]
        self.fn_p.argtypes = common_in + [c_flt_p, c_u32_p]
        self.fn_p.restype = None

        self.fn_v.argtypes = common_in + [
            ctypes.c_float,  # in_dOut
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
            c_flt_p, c_flt_p, ctypes.POINTER(SkCutPhysCfgF32CotC),
            ctypes.POINTER(SkCutWaveF32C), c_void_p,
            c_void_p, c_void_p, ctypes.POINTER(SdfTwoLevelGeomF32C),
            ctypes.POINTER(SdfPoseF32C), ctypes.POINTER(FoilArr4F32CotC), c_flt_p, c_u32_p,
        ]
        self.fn_v.restype = None

    def _make_structs(self, dims, phys, brick, cg, pivot, quat, demi_off, wave=None, sea_comps=None, sea_enable=0, water_depth=None):
        nx, ny, nz = dims
        dims_c = Tup3I32(nx, Tup2I32(ny, nz))
        phys_c = SkCutPhysCfgF32C(
            float(phys["rhoWater"]), float(phys["rhoAir"]), float(phys["nu"]), float(phys["nuAlpha"]),
            float(phys["gammaBrink"]), float(phys["uInf"]), float(phys["gravZ"]), float(phys.get("zRef", 0.0)),
            float(phys.get("cAlphaSmooth", 0.0)), int(phys["pcgMaxIt"]),
        )
        w = SeakeepingFsiEngine._resolve_wave(wave, sea_comps, sea_enable, water_depth=water_depth)
        wave_c = SkCutWaveF32C(
            SkCutWaveAmpKF32C(float(w["amp"]), ComplexF32(float(w["kx"]), float(w["ky"]))),
            SkCutWaveFreqF32C(
                ComplexF32(float(w["omega0"]), float(w["omegaE"])),
                ComplexF32(float(w["phase0"]), float(w["depth"])),
            ),
        )
        fnx, fny, fnz = brick["fine_dims"]
        bdx, bdy, bdz = brick["block_dims"]
        cnx, cny, cnz = brick["coarse_dims"]
        bdims_c = SdfTwoLevelDimsC(
            fnx, fny, fnz, int(brick["block_size"]), bdx, bdy, bdz, cnx, cny, cnz, int(brick["sym_axis"])
        )
        bgeom_c = SdfTwoLevelGeomF32C(
            Vec3F32(*brick["fine_origin"]), Vec3F32(*brick["fine_spacing"]),
            Vec3F32(*brick["coarse_origin"]), Vec3F32(*brick["coarse_spacing"]),
            float(brick["sym_value"]),
        )
        pose_c = SdfPoseF32C(
            Vec3F32(*cg), Vec3F32(*pivot),
            Quat2x2F32C(ComplexF32(quat[0], quat[1]), ComplexF32(quat[2], quat[3])),
            float(demi_off),
        )
        return dims_c, phys_c, wave_c, bdims_c, bgeom_c, pose_c

    def _make_sea_array(self, sea_comps):
        comps = sea_comps or [{"amp": 0.0, "kx": 1.0, "ky": 0.0, "omega0": 0.0, "omegaE": 0.0, "phase0": 0.0}]
        arr = (SkCutSeaCompF32C * len(comps))()
        for i, c in enumerate(comps):
            arr[i] = SkCutSeaCompF32C(
                SkCutWaveAmpKF32C(float(c["amp"]), ComplexF32(float(c["kx"]), float(c["ky"]))),
                SkCutSeaCompFreqF32C(float(c["omega0"]), ComplexF32(float(c["omegaE"]), float(c["phase0"]))),
            )
        return arr, len(comps)

    @staticmethod
    def _make_foils_arr(foils: list[Foil3D] | None) -> FoilArr4F32C:
        if foils is None:
            foils = []
        padded = list(foils[:4]) + [Foil3D(active=False) for _ in range(max(0, 4 - len(foils)))]
        arr = FoilArr4F32C()
        for i, f in enumerate(padded):
            sec = [float(x) for x in lam_params(f.section_kwargs)]
            arr.el[i] = SdfFoil3DF32C(
                section=H105ParamsF32C(*sec),
                planform=FoilPlanformF32C(
                    float(f.span_min), float(f.span_max),
                    float(f.chord_root), float(f.chord_tip),
                    float(f.sweep_tip), float(f.dihedral_tip),
                    float(f.twist_root), float(f.twist_tip),
                    float(f.d_thickness_tip), float(f.d_camber_tip),
                    float(f.tip_radius), 1 if f.cap_min else 0,
                ),
                mountOrigin=Vec3F32(*f.mount_origin),
                mountQuat=Quat2x2F32C(
                    ComplexF32(float(f.mount_quat[0]), float(f.mount_quat[1])),
                    ComplexF32(float(f.mount_quat[2]), float(f.mount_quat[3])),
                ),
                symAxis=int(f.sym_axis),
                symValue=float(f.sym_value),
                demiOff=float(f.demi_off),
                csgOp=int(f.csg_op),
                smoothK=float(f.smooth_k),
                active=1 if f.active else 0,
            )
        return arr

    def eval_primal(
        self, pts, bc_tag, sponge_w, alpha0, vel0, p0, dims, dx, dt, steps, phys,
        pool, slots, coarse, brick, cg, pivot, quat, demi_off, eps_sdf,
        wave=None, sea_comps=None, sea_enable: int = 0, water_depth: float | None = None,
        foils: list[Foil3D] | None = None,
    ) -> float:
        pts_a = np.ascontiguousarray(pts, dtype=np.float32)
        bc_a, sp_f64 = SeakeepingFsiEngine._validate_bc_and_sponge(bc_tag, sponge_w, dims)
        sp_a = np.ascontiguousarray(sp_f64, dtype=np.float32)
        a0_a = np.ascontiguousarray(alpha0, dtype=np.float32)
        v0_a = np.ascontiguousarray(vel0, dtype=np.float32)
        p0_a = np.ascontiguousarray(p0, dtype=np.float32)
        pool_a = np.ascontiguousarray(pool, dtype=np.float32)
        slots_a = np.ascontiguousarray(slots, dtype=np.int32)
        coarse_a = np.ascontiguousarray(coarse, dtype=np.float32)
        dims_c, phys_c, wave_c, bdims_c, bgeom_c, pose_c = self._make_structs(
            dims, phys, brick, cg, pivot, quat, demi_off,
            wave=wave, sea_comps=sea_comps, sea_enable=sea_enable, water_depth=water_depth,
        )
        foils_c = self._make_foils_arr(foils)
        sea_arr, K = self._make_sea_array(sea_comps)
        out_fx = ctypes.c_float(0.0)
        flt = ctypes.c_uint32(0)
        self.fn_p(
            bc_a.size, K, pool_a.size, slots_a.size, coarse_a.size,
            pts_a.ctypes.data, bc_a.ctypes.data, sp_a.ctypes.data,
            a0_a.ctypes.data, v0_a.ctypes.data, p0_a.ctypes.data,
            ctypes.byref(dims_c), float(dx), float(dt), int(steps), ctypes.byref(phys_c),
            ctypes.byref(wave_c), ctypes.addressof(sea_arr), int(sea_enable),
            pool_a.ctypes.data, slots_a.ctypes.data, coarse_a.ctypes.data,
            ctypes.byref(bdims_c), ctypes.byref(bgeom_c), ctypes.byref(pose_c),
            ctypes.byref(foils_c), float(eps_sdf),
            ctypes.byref(out_fx), ctypes.byref(flt),
        )
        if flt.value != 0:
            raise RuntimeError(f"Metal F32 primal fault=0x{flt.value:x}")
        return float(out_fx.value)

    def eval_vjp(
        self, pts, bc_tag, sponge_w, alpha0, vel0, p0, dims, dx, dt, steps, phys,
        pool, slots, coarse, brick, cg, pivot, quat, demi_off, eps_sdf,
        wave=None, sea_comps=None, sea_enable: int = 0, water_depth: float | None = None,
        foils: list[Foil3D] | None = None,
    ) -> dict:
        pts_a = np.ascontiguousarray(pts, dtype=np.float32)
        bc_a, sp_f64 = SeakeepingFsiEngine._validate_bc_and_sponge(bc_tag, sponge_w, dims)
        sp_a = np.ascontiguousarray(sp_f64, dtype=np.float32)
        a0_a = np.ascontiguousarray(alpha0, dtype=np.float32)
        v0_a = np.ascontiguousarray(vel0, dtype=np.float32)
        p0_a = np.ascontiguousarray(p0, dtype=np.float32)
        pool_a = np.ascontiguousarray(pool, dtype=np.float32)
        slots_a = np.ascontiguousarray(slots, dtype=np.int32)
        coarse_a = np.ascontiguousarray(coarse, dtype=np.float32)
        dims_c, phys_c, wave_c, bdims_c, bgeom_c, pose_c = self._make_structs(
            dims, phys, brick, cg, pivot, quat, demi_off,
            wave=wave, sea_comps=sea_comps, sea_enable=sea_enable, water_depth=water_depth,
        )
        foils_c = self._make_foils_arr(foils)
        sea_arr, K = self._make_sea_array(sea_comps)

        N, P, S, C = bc_a.size, pool_a.size, slots_a.size, coarse_a.size
        d_pts = np.zeros((N, 3), dtype=np.float32)
        d_sp = np.zeros(N, dtype=np.float32)
        d_a0 = np.zeros(N, dtype=np.float32)
        d_v0 = np.zeros((N, 3), dtype=np.float32)
        d_p0 = np.zeros(N, dtype=np.float32)
        d_dx = ctypes.c_float(0.0)
        d_dt = ctypes.c_float(0.0)
        d_phys = SkCutPhysCfgF32CotC()
        d_wave = SkCutWaveF32C()
        d_sea = (SkCutSeaCompF32C * K)()
        d_pool = np.zeros(P, dtype=np.float32)
        d_coarse = np.zeros(C, dtype=np.float32)
        d_bgeom = SdfTwoLevelGeomF32C()
        d_pose = SdfPoseF32C()
        d_foils = FoilArr4F32CotC()
        d_eps = ctypes.c_float(0.0)
        flt = ctypes.c_uint32(0)

        self.fn_v(
            N, K, P, S, C,
            pts_a.ctypes.data, bc_a.ctypes.data, sp_a.ctypes.data,
            a0_a.ctypes.data, v0_a.ctypes.data, p0_a.ctypes.data,
            ctypes.byref(dims_c), float(dx), float(dt), int(steps), ctypes.byref(phys_c),
            ctypes.byref(wave_c), ctypes.addressof(sea_arr), int(sea_enable),
            pool_a.ctypes.data, slots_a.ctypes.data, coarse_a.ctypes.data,
            ctypes.byref(bdims_c), ctypes.byref(bgeom_c), ctypes.byref(pose_c),
            ctypes.byref(foils_c), float(eps_sdf),
            1.0,  # dOut = 1.0
            d_pts.ctypes.data, d_sp.ctypes.data, d_a0.ctypes.data,
            d_v0.ctypes.data, d_p0.ctypes.data,
            ctypes.byref(d_dx), ctypes.byref(d_dt), ctypes.byref(d_phys),
            ctypes.byref(d_wave), ctypes.addressof(d_sea),
            d_pool.ctypes.data, d_coarse.ctypes.data,
            ctypes.byref(d_bgeom), ctypes.byref(d_pose), ctypes.byref(d_foils), ctypes.byref(d_eps),
            ctypes.byref(flt),
        )
        if flt.value != 0:
            raise RuntimeError(f"Metal F32 VJP fault=0x{flt.value:x}")
        return {
            "d_pool": d_pool.astype(np.float64),
            "d_coarse": d_coarse.astype(np.float64),
            "d_sponge_w": d_sp.astype(np.float64),
            "d_wave_amp": float(d_wave.ampK.amp),
            "d_cg": np.array([d_pose.cg.x, d_pose.cg.y, d_pose.cg.z], dtype=np.float64),
            "d_quat": np.array([d_pose.quat.wx.re, d_pose.quat.wx.im, d_pose.quat.yz.re, d_pose.quat.yz.im], dtype=np.float64),
            "d_demi": float(d_pose.demihullOffset),
            "d_uInf": float(d_phys.uInf),
            "d_cAlphaSmooth": float(d_phys.cAlphaSmooth),
        }


# ---------------------------------------------------------------------------
# Vectorized two-level B-spline SDF helpers, volume gradient, Sobolev & Eikonal
# ---------------------------------------------------------------------------

def bspline_q_weights(t: np.ndarray):
    w0 = 0.5 * (0.5 - t) ** 2
    w1 = 0.75 - t * t
    w2 = 0.5 * (0.5 + t) ** 2
    return w0, w1, w2


def precompute_fine_sampling_map(brick: dict, pts_flat: np.ndarray, cg: tuple[float, float, float]):
    fnx, fny, fnz = brick["fine_dims"]
    fo = np.array(brick["fine_origin"], dtype=np.float64)
    fs = np.array(brick["fine_spacing"], dtype=np.float64)
    B = int(brick["block_size"])
    P_b = B + 2
    _, bdy, bdz = brick["block_dims"]
    slots = np.asarray(brick["slots"], dtype=np.int32)
    sv = float(brick["sym_value"])

    bx = pts_flat[:, 0] - cg[0]
    by = pts_flat[:, 1] - cg[1]
    bz = pts_flat[:, 2] - cg[2]
    by_f = np.where(by < sv, 2.0 * sv - by, by)

    ux = (bx - fo[0]) / fs[0]
    uy = (by_f - fo[1]) / fs[1]
    uz = (bz - fo[2]) / fs[2]

    in_fine = (ux >= 0.0) & (ux <= fnx - 1) & (uy >= 0.0) & (uy <= fny - 1) & (uz >= 0.0) & (uz <= fnz - 1)
    ix = np.clip(np.floor(ux + 0.5).astype(np.int32), 0, fnx - 1)
    iy = np.clip(np.floor(uy + 0.5).astype(np.int32), 0, fny - 1)
    iz = np.clip(np.floor(uz + 0.5).astype(np.int32), 0, fnz - 1)

    flat_blk = ((ix // B) * bdy + (iy // B)) * bdz + (iz // B)
    sl = np.where(in_fine, slots[np.clip(flat_blk, 0, len(slots) - 1)], -1)
    act_cells = np.nonzero(sl >= 0)[0]

    wx = bspline_q_weights(ux[act_cells] - ix[act_cells])
    wy = bspline_q_weights(uy[act_cells] - iy[act_cells])
    wz = bspline_q_weights(uz[act_cells] - iz[act_cells])

    lx = (ix[act_cells] % B) + 1
    ly = (iy[act_cells] % B) + 1
    lz = (iz[act_cells] % B) + 1
    base = sl[act_cells] * (P_b ** 3)

    idxs = np.empty((len(act_cells), 27), dtype=np.int32)
    wts = np.empty((len(act_cells), 27), dtype=np.float64)
    k = 0
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            for dc in (-1, 0, 1):
                idxs[:, k] = base + ((lx + da) * P_b + (ly + db)) * P_b + (lz + dc)
                wts[:, k] = wx[da + 1] * wy[db + 1] * wz[dc + 1]
                k += 1

    return {"act_cells": act_cells, "idxs": idxs, "wts": wts, "n_cells": len(pts_flat)}


def eval_vol_and_grad_from_pool(pool: np.ndarray, fmap: dict, fm_flat: np.ndarray, dx: float, eps_sdf: float):
    phi_act = np.sum(pool[fmap["idxs"]] * fmap["wts"], axis=1)
    t = np.clip((eps_sdf - phi_act) / (2.0 * eps_sdf), 0.0, 1.0)
    chi_act = t * t * (3.0 - 2.0 * t)
    dchi_dphi = -3.0 * t * (1.0 - t) / eps_sdf
    w_cell = (dx ** 3) * fm_flat[fmap["act_cells"]]
    vol = float(np.sum(w_cell * chi_act))
    g_pool = np.zeros_like(pool)
    np.add.at(g_pool, fmap["idxs"], (w_cell * dchi_dphi)[:, None] * fmap["wts"])
    return vol, g_pool, phi_act


def unpack_dense_fine_grid(pool: np.ndarray, brick: dict) -> np.ndarray:
    fnx, fny, fnz = brick["fine_dims"]
    B = int(brick["block_size"])
    P_b = B + 2
    bdx, bdy, bdz = brick["block_dims"]
    slots = brick["slots"]
    dense = np.zeros((fnx + 2, fny + 2, fnz + 2), dtype=np.float64)
    counts = np.zeros_like(dense)
    for bx in range(bdx):
        for by in range(bdy):
            for bz in range(bdz):
                sl = int(slots[(bx * bdy + by) * bdz + bz])
                if sl < 0:
                    continue
                blk = pool[sl * (P_b ** 3) : (sl + 1) * (P_b ** 3)].reshape(P_b, P_b, P_b)
                x0, y0, z0 = bx * B, by * B, bz * B
                x1, y1, z1 = min(x0 + P_b, fnx + 2), min(y0 + P_b, fny + 2), min(z0 + P_b, fnz + 2)
                dense[x0:x1, y0:y1, z0:z1] += blk[: x1 - x0, : y1 - y0, : z1 - z0]
                counts[x0:x1, y0:y1, z0:z1] += 1.0
    return np.where(counts > 0.0, dense / np.maximum(counts, 1.0), 10.0)


def pack_dense_fine_grid(dense: np.ndarray, brick: dict) -> np.ndarray:
    fnx, fny, fnz = brick["fine_dims"]
    B = int(brick["block_size"])
    P_b = B + 2
    bdx, bdy, bdz = brick["block_dims"]
    slots = brick["slots"]
    n_act = int(np.sum(slots >= 0))
    pool = np.zeros(n_act * (P_b ** 3), dtype=np.float64)
    for bx in range(bdx):
        for by in range(bdy):
            for bz in range(bdz):
                sl = int(slots[(bx * bdy + by) * bdz + bz])
                if sl < 0:
                    continue
                blk = np.zeros((P_b, P_b, P_b), dtype=np.float64)
                x0, y0, z0 = bx * B, by * B, bz * B
                for lx in range(P_b):
                    gx = min(max(x0 + lx, 0), fnx + 1)
                    for ly in range(P_b):
                        gy = min(max(y0 + ly, 0), fny + 1)
                        for lz in range(P_b):
                            gz = min(max(z0 + lz, 0), fnz + 1)
                            blk[lx, ly, lz] = dense[gx, gy, gz]
                pool[sl * (P_b ** 3) : (sl + 1) * (P_b ** 3)] = blk.reshape(-1)
    return pool


def scatter_grad_to_dense(g_pool: np.ndarray, brick: dict) -> np.ndarray:
    """Exact transpose of `pack_dense_fine_grid` across overlapping block halos."""
    fnx, fny, fnz = brick["fine_dims"]
    B = int(brick["block_size"])
    P_b = B + 2
    bdx, bdy, bdz = brick["block_dims"]
    slots = brick["slots"]
    g_dense = np.zeros((fnx + 2, fny + 2, fnz + 2), dtype=np.float64)
    for bx in range(bdx):
        for by in range(bdy):
            for bz in range(bdz):
                sl = int(slots[(bx * bdy + by) * bdz + bz])
                if sl < 0:
                    continue
                blk = g_pool[sl * (P_b ** 3) : (sl + 1) * (P_b ** 3)].reshape(P_b, P_b, P_b)
                x0, y0, z0 = bx * B, by * B, bz * B
                for lx in range(P_b):
                    gx = min(max(x0 + lx, 0), fnx + 1)
                    for ly in range(P_b):
                        gy = min(max(y0 + ly, 0), fny + 1)
                        for lz in range(P_b):
                            gz = min(max(z0 + lz, 0), fnz + 1)
                            g_dense[gx, gy, gz] += blk[lx, ly, lz]
    return g_dense


def gaussian_smooth_3d(arr: np.ndarray, sigma: float = 1.35, n_passes: int = 2) -> np.ndarray:
    r = max(1, int(math.ceil(2.5 * sigma)))
    ks = np.arange(-r, r + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (ks / sigma) ** 2)
    ker /= np.sum(ker)
    out = arr.copy()
    for _ in range(n_passes):
        for ax in range(3):
            pad_w = [(0, 0), (0, 0), (0, 0)]
            pad_w[ax] = (r, r)
            mode = "reflect" if ax == 1 else "edge"
            padded = np.pad(out, pad_w, mode=mode)
            res = np.zeros_like(out)
            n_ax = out.shape[ax]
            for k_idx, w in enumerate(ker):
                slc = [slice(None), slice(None), slice(None)]
                slc[ax] = slice(k_idx, k_idx + n_ax)
                res += w * padded[tuple(slc)]
            out = res
    return out


def redistance_sdf_3d(
    phi0: np.ndarray,
    spacing: tuple[float, float, float],
    n_steps: int = 16,
    cfl: float = 0.4,
) -> np.ndarray:
    """Sussman-Smereka-Osher 3D Godunov upwind Eikonal re-distancing (`|grad phi| -> 1`)
    preserving `phi = 0` so the optimized SDFBrick remains a genuine watertight unit-gradient SDF."""
    hx, hy, hz = spacing
    h_min = min(hx, hy, hz)
    dtau = cfl * h_min
    s0 = phi0 / np.sqrt(phi0 * phi0 + h_min * h_min)
    phi = phi0.copy()
    for _ in range(n_steps):
        phi[:, 0, :] = phi[:, 2, :]
        p_xm = np.pad(phi[:-1, :, :], ((1, 0), (0, 0), (0, 0)), mode="edge")
        p_xp = np.pad(phi[1:, :, :], ((0, 1), (0, 0), (0, 0)), mode="edge")
        p_ym = np.pad(phi[:, :-1, :], ((0, 0), (1, 0), (0, 0)), mode="edge")
        p_yp = np.pad(phi[:, 1:, :], ((0, 0), (0, 1), (0, 0)), mode="edge")
        p_zm = np.pad(phi[:, :, :-1], ((0, 0), (0, 0), (1, 0)), mode="edge")
        p_zp = np.pad(phi[:, :, 1:], ((0, 0), (0, 0), (0, 1)), mode="edge")

        dxm, dxp = (phi - p_xm) / hx, (p_xp - phi) / hx
        dym, dyp = (phi - p_ym) / hy, (p_yp - phi) / hy
        dzm, dzp = (phi - p_zm) / hz, (p_zp - phi) / hz

        gx_pos = np.maximum(np.maximum(dxm, 0.0) ** 2, np.minimum(dxp, 0.0) ** 2)
        gy_pos = np.maximum(np.maximum(dym, 0.0) ** 2, np.minimum(dyp, 0.0) ** 2)
        gz_pos = np.maximum(np.maximum(dzm, 0.0) ** 2, np.minimum(dzp, 0.0) ** 2)
        gx_neg = np.maximum(np.minimum(dxm, 0.0) ** 2, np.maximum(dxp, 0.0) ** 2)
        gy_neg = np.maximum(np.minimum(dym, 0.0) ** 2, np.maximum(dyp, 0.0) ** 2)
        gz_neg = np.maximum(np.minimum(dzm, 0.0) ** 2, np.maximum(dzp, 0.0) ** 2)

        g_sq = np.where(s0 >= 0.0, gx_pos + gy_pos + gz_pos, gx_neg + gy_neg + gz_neg)
        phi = phi - dtau * s0 * (np.sqrt(g_sq) - 1.0)
    phi[:, 0, :] = phi[:, 2, :]
    return phi


def project_constant_volume(
    dense_base: np.ndarray,
    direction: np.ndarray,
    step: float,
    box_mask: np.ndarray,
    brick: dict,
    fmap: dict,
    fm_flat: np.ndarray,
    dx: float,
    eps_sdf: float,
    v_target: float,
):
    trial0 = redistance_sdf_3d(dense_base + step * box_mask * direction, brick["fine_spacing"], n_steps=16)
    outer_floor = np.where(box_mask < 0.01, np.maximum(trial0, 0.25), trial0)
    lo, hi = -0.5, 0.5
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        cand = np.where(box_mask < 0.01, np.maximum(outer_floor + mid, 0.20), outer_floor + mid)
        cand[:, 0, :] = cand[:, 2, :]
        v_mid, _, _ = eval_vol_and_grad_from_pool(pack_dense_fine_grid(cand, brick), fmap, fm_flat, dx, eps_sdf)
        if v_mid > v_target:
            lo = mid
        else:
            hi = mid
    c_vol = 0.5 * (lo + hi)
    dense_new = np.where(box_mask < 0.01, np.maximum(outer_floor + c_vol, 0.20), outer_floor + c_vol)
    dense_new[:, 0, :] = dense_new[:, 2, :]
    pool_new = pack_dense_fine_grid(dense_new, brick)
    v_new, _, _ = eval_vol_and_grad_from_pool(pool_new, fmap, fm_flat, dx, eps_sdf)
    return dense_new, pool_new, v_new


# ---------------------------------------------------------------------------
# Pure-Python PNG writer & crisp 5x7 bitmap text / drawing primitives
# ---------------------------------------------------------------------------

def write_png_rgb(path: str, img: np.ndarray) -> None:
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


_FONT_5X7 = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "a": ["00000", "00000", "01110", "00001", "01111", "10001", "01111"],
    "b": ["10000", "10000", "11110", "10001", "10001", "10001", "11110"],
    "c": ["00000", "00000", "01110", "10000", "10000", "10001", "01110"],
    "d": ["00001", "00001", "01111", "10001", "10001", "10001", "01111"],
    "e": ["00000", "00000", "01110", "10001", "11111", "10000", "01110"],
    "f": ["00110", "01001", "01000", "11100", "01000", "01000", "01000"],
    "g": ["00000", "01111", "10001", "10001", "01111", "00001", "01110"],
    "h": ["10000", "10000", "11110", "10001", "10001", "10001", "10001"],
    "i": ["00100", "00000", "01100", "00100", "00100", "00100", "01110"],
    "j": ["00010", "00000", "00110", "00010", "00010", "10010", "01100"],
    "k": ["10000", "10000", "10010", "10100", "11000", "10100", "10010"],
    "l": ["01100", "00100", "00100", "00100", "00100", "00100", "01110"],
    "m": ["00000", "00000", "11010", "10101", "10101", "10001", "10001"],
    "n": ["00000", "00000", "11110", "10001", "10001", "10001", "10001"],
    "o": ["00000", "00000", "01110", "10001", "10001", "10001", "01110"],
    "p": ["00000", "11110", "10001", "10001", "11110", "10000", "10000"],
    "q": ["00000", "01111", "10001", "10001", "01111", "00001", "00001"],
    "r": ["00000", "00000", "10110", "11001", "10000", "10000", "10000"],
    "s": ["00000", "00000", "01111", "10000", "01110", "00001", "11110"],
    "t": ["01000", "01000", "11100", "01000", "01000", "01001", "00110"],
    "u": ["00000", "00000", "10001", "10001", "10001", "10011", "01101"],
    "v": ["00000", "00000", "10001", "10001", "10001", "01010", "00100"],
    "w": ["00000", "00000", "10001", "10001", "10101", "10101", "01010"],
    "x": ["00000", "00000", "10001", "01010", "00100", "01010", "10001"],
    "y": ["00000", "10001", "10001", "01111", "00001", "00010", "01100"],
    "z": ["00000", "00000", "11111", "00010", "00100", "01000", "11111"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ",": ["00000", "00000", "00000", "00000", "00100", "00100", "01000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "[": ["01110", "01000", "01000", "01000", "01000", "01000", "01110"],
    "]": ["01110", "00010", "00010", "00010", "00010", "00010", "01110"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "%": ["11001", "11010", "00010", "00100", "01000", "01011", "10011"],
    ">": ["10000", "01000", "00100", "00010", "00100", "01000", "10000"],
    "@": ["01110", "10001", "10111", "10101", "10110", "10000", "01110"],
    "&": ["01100", "10010", "10100", "01000", "10101", "10010", "01101"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def draw_text(img: np.ndarray, x: int, y: int, text: str, color=(25, 30, 40), scale: int = 2):
    h, w, _ = img.shape
    cx = x
    for ch in text:
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    y0, x0 = y + gy * scale, cx + gx * scale
                    if 0 <= y0 < h and 0 <= x0 < w:
                        img[y0 : min(y0 + scale, h), x0 : min(x0 + scale, w)] = color
        cx += 6 * scale


def draw_line(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, color, thickness: int = 2):
    h, w, _ = img.shape
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) * 1.5))
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    r = thickness // 2
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            xi = np.clip(np.round(xs + dx).astype(np.int32), 0, w - 1)
            yi = np.clip(np.round(ys + dy).astype(np.int32), 0, h - 1)
            img[yi, xi] = color


def draw_circle(img: np.ndarray, cx: float, cy: float, radius: int, fill_color, border_color=None):
    h, w, _ = img.shape
    y0, y1 = max(0, int(cy) - radius - 2), min(h, int(cy) + radius + 3)
    x0, x1 = max(0, int(cx) - radius - 2), min(w, int(cx) + radius + 3)
    if y1 <= y0 or x1 <= x0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - cx, yy - cy)
    img[y0:y1, x0:x1][d <= radius] = fill_color
    if border_color is not None:
        img[y0:y1, x0:x1][(d > radius - 1.5) & (d <= radius + 0.6)] = border_color


def _eval_dense_bspline_slice(dense: np.ndarray, brick: dict, XX: np.ndarray, YY: np.ndarray, ZZ: np.ndarray) -> np.ndarray:
    fnx, fny, fnz = brick["fine_dims"]
    fo = brick["fine_origin"]
    fs = brick["fine_spacing"]
    ux = (XX - fo[0]) / fs[0]
    uy = (np.abs(YY) - fo[1]) / fs[1]
    uz = (ZZ - fo[2]) / fs[2]
    ix = np.clip(np.floor(ux + 0.5).astype(np.int32), 0, fnx - 1)
    iy = np.clip(np.floor(uy + 0.5).astype(np.int32), 0, fny - 1)
    iz = np.clip(np.floor(uz + 0.5).astype(np.int32), 0, fnz - 1)
    wx = bspline_q_weights(ux - ix)
    wy = bspline_q_weights(uy - iy)
    wz = bspline_q_weights(uz - iz)
    out = np.zeros_like(XX, dtype=np.float64)
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            for dc in (-1, 0, 1):
                out += wx[da + 1] * wy[db + 1] * wz[dc + 1] * dense[ix + 1 + da, iy + 1 + db, iz + 1 + dc]
    return out


# ---------------------------------------------------------------------------
# Demo 1: Constant-Volume 3D Free-Form SDFBrick Shape Optimization
# ---------------------------------------------------------------------------

def run_shape_optimization(
    engine: SeakeepingFsiEngine | SeakeepingFsiMetalF32Engine,
    n_iters: int = 14,
    grid_dims: tuple[int, int, int] = (24, 12, 12),
    polish_engine: SeakeepingFsiEngine | None = None,
    polish_iters: int = 0,
) -> dict:
    is_f32_stage = getattr(engine, "is_f32", False)
    mode_tag = (
        f"Metal F32 ({max(n_iters - polish_iters, 0)} iters) -> MT F64 polish ({polish_iters} iters)"
        if (is_f32_stage and polish_engine is not None and polish_iters > 0)
        else ("Metal F32 @grad" if is_f32_stage else "MT F64 @grad")
    )
    print("\n" + "=" * 78)
    print("DEMO 1: Constant-Displacement 3D Free-Form SDFBrick Shape Optimization")
    print(f"        (Bluff 3D Sphere -> Streamlined Low-Drag Hull via {mode_tag})")
    print("=" * 78)

    nx, ny, nz = grid_dims
    dx = 0.15 * (24.0 / nx)
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5 - 0.5 * ny) * dx
    zs = (np.arange(nz) + 0.5 - 0.5 * nz) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).astype(np.float64)
    pts_flat = pts.reshape(-1, 3)

    bc_tag = np.full((nx, ny, nz), BC_FLUID, dtype=np.int32)
    bc_tag[0, :, :] = BC_DIRICHLET_INLET
    bc_tag[-1, :, :] = BC_OPEN_OUTLET
    sponge_w = np.zeros((nx, ny, nz), dtype=np.float64)
    fm_flat = np.isin(bc_tag, (BC_FLUID, BC_OPEN_OUTLET, BC_DIRICHLET_INLET)).astype(np.float64).reshape(-1)

    R0 = 0.28
    cg = (9.0 * 0.15, 0.0, 0.0)
    pivot = (0.0, 0.0, 0.0)
    quat = (1.0, 0.0, 0.0, 0.0)
    demi_off = 0.0
    eps_sdf = 1.0 * dx

    sphere_fn = lambda x, y, z: math.sqrt(x * x + y * y + z * z) - R0
    fnx, fny, fnz = 16, 8, 12
    f_ox, f_oy, f_oz = -0.82, 0.0, -0.56
    f_hx, f_hy, f_hz = 1.80 / (fnx - 1), 0.56 / (fny - 1), 1.12 / (fnz - 1)
    brick = build_two_level_brick_py(
        exact_fn=sphere_fn,
        fine_dims=(fnx, fny, fnz),
        fine_origin=(f_ox, f_oy, f_oz),
        fine_spacing=(f_hx, f_hy, f_hz),
        coarse_dims=(9, 6, 9),
        coarse_origin=(-1.6, 0.0, -1.2),
        coarse_spacing=(3.2 / 8.0, 1.2 / 5.0, 2.4 / 8.0),
        block_size=2,
        band=1.2,
        sym_axis=1,
        sym_value=0.0,
    )
    print(f"  Grid: {nx}x{ny}x{nz} ({nx*ny*nz:,} cells, dx={dx:.4f}m) | Fine SDFBrick: {brick['fine_dims']} "
          f"(active blocks={int(np.sum(brick['slots']>=0))}/{len(brick['slots'])}, pool={len(brick['pool_f64'])})")

    GX, GY, GZ = np.meshgrid(np.arange(fnx + 2), np.arange(fny + 2), np.arange(fnz + 2), indexing="ij")
    mx = np.clip(np.minimum(GX - 1.0, fnx - GX) / 2.0, 0.0, 1.0)
    my = np.clip((fny - GY) / 2.0, 0.0, 1.0)
    mz = np.clip(np.minimum(GZ - 1.0, fnz - GZ) / 2.0, 0.0, 1.0)
    box_mask = (mx * my * mz) ** 2

    U = 1.5
    dt = 0.025 * (24.0 / nx)
    steps = max(int(round(35 * (nx / 24.0))), 10)
    phys = dict(
        rhoWater=1000.0, rhoAir=1.2, nu=5e-4, nuAlpha=1e-4,
        gammaBrink=500.0, uInf=U, gravZ=0.0, pcgMaxIt=140,
    )
    alpha0 = np.ones((nx, ny, nz), dtype=np.float64)
    vel0 = np.zeros((nx, ny, nz, 3), dtype=np.float64)
    vel0[..., 0] = U
    p0 = np.zeros((nx, ny, nz), dtype=np.float64)

    fmap = precompute_fine_sampling_map(brick, pts_flat, cg)
    dense = unpack_dense_fine_grid(brick["pool_f64"], brick)
    dense[:, 0, :] = dense[:, 2, :]
    pool = pack_dense_fine_grid(dense, brick)
    coarse = brick["coarse_f64"].copy()
    v0, _, _ = eval_vol_and_grad_from_pool(pool, fmap, fm_flat, dx, eps_sdf)
    print(f"  Initial sphere volume V_0 = {v0:.6f} m^3 (analytic 4/3 pi R^3 = {4/3*math.pi*R0**3:.6f} m^3)")

    active_engine = engine
    # Live VJP vs Central-FD gradient check on iteration 0
    t0 = time.perf_counter()
    fx0 = active_engine.eval_primal(pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
                                    pool, brick["slots"], coarse, brick, cg, pivot, quat, demi_off, eps_sdf)
    tp = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    vjp0 = active_engine.eval_vjp(pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
                                  pool, brick["slots"], coarse, brick, cg, pivot, quat, demi_off, eps_sdf)
    tv = (time.perf_counter() - t1) * 1000.0
    g_dense0 = scatter_grad_to_dense(vjp0["d_pool"], brick)

    flat_order = np.argsort(np.abs(g_dense0).reshape(-1))[::-1]
    print(f"  Timing: primal = {tp:.0f} ms, full @grad VJP = {tv:.0f} ms (overhead = {tv/tp:.2f}x)")
    if not is_f32_stage:
        print("  VJP vs Central-FD check on top-3 active 3D SDFBrick coefficients:")
        eps_fd = 1e-6
        for rank in range(3):
            idx_3d = tuple(int(c) for c in np.unravel_index(flat_order[rank * 5], g_dense0.shape))
            dp_plus = dense.copy(); dp_plus[idx_3d] += eps_fd
            dp_minus = dense.copy(); dp_minus[idx_3d] -= eps_fd
            fp = active_engine.eval_primal(pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
                                           pack_dense_fine_grid(dp_plus, brick), brick["slots"], coarse, brick, cg, pivot, quat, demi_off, eps_sdf)
            fm_v = active_engine.eval_primal(pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
                                             pack_dense_fine_grid(dp_minus, brick), brick["slots"], coarse, brick, cg, pivot, quat, demi_off, eps_sdf)
            fd = (fp - fm_v) / (2.0 * eps_fd)
            ad = float(g_dense0[idx_3d])
            rel = abs(ad - fd) / max(abs(fd), 1e-12)
            print(f"    coeff {idx_3d}: VJP = {ad:+12.6f}, FD = {fd:+12.6f}, rel_err = {rel:.2e}")
            if rel >= 1e-5:
                raise RuntimeError(f"VJP/FD mismatch on coeff {idx_3d}: rel_err={rel:.2e}")

    # Projected Sobolev Gradient Descent + Eikonal Re-Distancing on Exact Constant-Volume Manifold
    dense_init = dense.copy()
    history = []
    step_size = 0.08
    fx = fx0
    vjp = vjp0
    xs_f = f_ox + np.arange(fnx) * f_hx
    ys_f = f_oy + np.arange(fny) * f_hy
    zs_f = f_oz + np.arange(fnz) * f_hz
    switch_iter = max(n_iters - polish_iters, 0) if (polish_engine is not None and polish_iters > 0) else n_iters + 1

    for it in range(n_iters + 1):
        if it == switch_iter and active_engine is not polish_engine:
            print(f"  --- Switching from F32 Metal GPU to multi-threaded F64 polish at iter {it} ---")
            active_engine = polish_engine
            t_p0 = time.perf_counter()
            fx = active_engine.eval_primal(pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
                                           pool, brick["slots"], coarse, brick, cg, pivot, quat, demi_off, eps_sdf)
            t_v0 = time.perf_counter()
            vjp = active_engine.eval_vjp(pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
                                         pool, brick["slots"], coarse, brick, cg, pivot, quat, demi_off, eps_sdf)
            t_v1 = time.perf_counter()
            print(f"  F64 polish handoff: primal = {(t_v0 - t_p0)*1e3:.0f} ms, VJP = {(t_v1 - t_v0)*1e3:.0f} ms, F_x(F64) = {fx:.3f} N")
            step_size = min(step_size, 0.05)

        vol, g_vol_pool, _ = eval_vol_and_grad_from_pool(pool, fmap, fm_flat, dx, eps_sdf)
        interior = dense[1 : fnx + 1, 1 : fny + 1, 1 : fnz + 1]
        phi_min = float(np.min(interior))
        gx_c = (dense[2:, 1:-1, 1:-1] - dense[:-2, 1:-1, 1:-1]) / (2.0 * f_hx)
        gy_c = (dense[1:-1, 2:, 1:-1] - dense[1:-1, :-2, 1:-1]) / (2.0 * f_hy)
        gz_c = (dense[1:-1, 1:-1, 2:] - dense[1:-1, 1:-1, :-2]) / (2.0 * f_hz)
        gmag = np.sqrt(gx_c * gx_c + gy_c * gy_c + gz_c * gz_c)
        band_m = np.abs(interior) < 0.18
        mean_g = float(np.mean(gmag[band_m])) if np.any(band_m) else 1.0
        in_mask = interior <= 0.0
        if np.any(in_mask):
            ixs, iys, izs = np.nonzero(in_mask)
            L_body = float(xs_f[ixs.max()] - xs_f[ixs.min()])
            B_body = float(2.0 * ys_f[iys.max()])
            H_body = float(zs_f[izs.max()] - zs_f[izs.min()])
        else:
            L_body = B_body = H_body = 0.0

        stage_lbl = "F32" if getattr(active_engine, "is_f32", False) else "F64"
        history.append(dict(it=it, fx=fx, vol=vol, L=L_body, B=B_body, H=H_body, phi_min=phi_min, mean_g=mean_g, stage=stage_lbl))
        print(
            f"  iter {it:2d} [{stage_lbl}]: F_x = {fx:8.3f} N ({(fx/fx0 - 1)*100:+6.1f}%)  "
            f"V/V0 = {vol/v0:.8f}  L={L_body:.2f}m B={B_body:.2f}m H={H_body:.2f}m  "
            f"min_phi={phi_min:+.3f} |grad_phi|={mean_g:.2f}"
        )
        if it == n_iters:
            break

        g_fx_dense = scatter_grad_to_dense(vjp["d_pool"], brick)
        g_vol_dense = scatter_grad_to_dense(g_vol_pool, brick)
        # Fold mirror ghost row `[:, 0, :]` (tied to `[:, 2, :]`) into the free node before mirroring.
        g_fx_dense[:, 2, :] += g_fx_dense[:, 0, :]
        g_fx_dense[:, 0, :] = g_fx_dense[:, 2, :]
        g_vol_dense[:, 2, :] += g_vol_dense[:, 0, :]
        g_vol_dense[:, 0, :] = g_vol_dense[:, 2, :]

        s_fx = gaussian_smooth_3d(g_fx_dense * box_mask, sigma=1.35, n_passes=2) * box_mask
        s_vol = gaussian_smooth_3d(g_vol_dense * box_mask, sigma=1.35, n_passes=2) * box_mask

        # Inner products over independent nodes (`j >= 1`); ghost row `j == 0` is already folded into `j == 2`.
        denom_v = float(np.sum(s_vol[:, 1:, :] * g_vol_dense[:, 1:, :]))
        lam = float(np.sum(s_fx[:, 1:, :] * g_vol_dense[:, 1:, :])) / max(abs(denom_v), 1e-18)
        d_raw = -(s_fx - lam * s_vol)
        d_max = float(np.max(np.abs(d_raw)))
        if d_max < 1e-12:
            break
        d_dir = d_raw / d_max

        accepted = False
        cur_step = step_size
        for _ in range(7):
            dense_try, pool_try, _ = project_constant_volume(
                dense, d_dir, cur_step, box_mask, brick, fmap, fm_flat, dx, eps_sdf, v0
            )
            fx_try = active_engine.eval_primal(pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
                                               pool_try, brick["slots"], coarse, brick, cg, pivot, quat, demi_off, eps_sdf)
            if fx_try < fx - 1e-4:
                dense, pool, fx = dense_try, pool_try, fx_try
                step_size = min(cur_step * 1.15, 0.12)
                accepted = True
                break
            cur_step *= 0.5

        if not accepted:
            if active_engine is not polish_engine and polish_engine is not None and polish_iters > 0:
                switch_iter = it + 1
                print("  F32 line search converged; advancing early to F64 polish.")
            else:
                print("  Line search converged (no further decrease).")
                break

        if (it + 1) != switch_iter:
            vjp = active_engine.eval_vjp(pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
                                         pool, brick["slots"], coarse, brick, cg, pivot, quat, demi_off, eps_sdf)

    reduction = (1.0 - fx / fx0) * 100.0
    print(f"  => RESULT: Drag reduced from {fx0:.2f} N -> {fx:.2f} N (-{reduction:.1f}%) "
          f"at exact constant volume V/V0 = {history[-1]['vol']/v0:.8f}!")
    if abs(history[-1]["vol"] / v0 - 1.0) >= 1e-7:
        raise RuntimeError(f"Constant-volume constraint violated: V/V0={history[-1]['vol']/v0:.8f}")
    if reduction <= 25.0:
        print(f"  WARNING: Shape drag reduction ({reduction:.1f}%) did not exceed 25.0% threshold.")
    return {
        "history": history,
        "reduction_pct": reduction,
        "dense_init": dense_init,
        "dense_opt": dense,
        "g_dense0": g_dense0,
        "brick": brick,
    }


def render_shape_png(shape_res: dict, out_path: str) -> None:
    brick = shape_res["brick"]
    W, H_p = 760, 320
    xs_q = np.linspace(-0.80, 0.96, W)
    ys_q = np.linspace(0.54, -0.54, H_p)
    zs_q = np.linspace(0.54, -0.54, H_p)

    XX_xy, YY_xy = np.meshgrid(xs_q, ys_q, indexing="xy")
    ZZ_xy = np.zeros_like(XX_xy)
    phi0_xy = _eval_dense_bspline_slice(shape_res["dense_init"], brick, XX_xy, YY_xy, ZZ_xy)
    phi1_xy = _eval_dense_bspline_slice(shape_res["dense_opt"], brick, XX_xy, YY_xy, ZZ_xy)
    g0_xy = _eval_dense_bspline_slice(shape_res["g_dense0"], brick, XX_xy, YY_xy, ZZ_xy)

    XX_xz, ZZ_xz = np.meshgrid(xs_q, zs_q, indexing="xy")
    YY_xz = np.zeros_like(XX_xz)
    phi0_xz = _eval_dense_bspline_slice(shape_res["dense_init"], brick, XX_xz, YY_xz, ZZ_xz)
    phi1_xz = _eval_dense_bspline_slice(shape_res["dense_opt"], brick, XX_xz, YY_xz, ZZ_xz)

    fx0 = shape_res["history"][0]["fx"]
    fx1 = shape_res["history"][-1]["fx"]
    red = (1.0 - fx1 / fx0) * 100.0

    # Panel 1: Iter 0 adjoint sensitivity
    vmax = float(np.percentile(np.abs(g0_xy), 99.5)) + 1e-12
    v = np.clip(g0_xy / vmax, -1.0, 1.0)
    r = np.where(v >= 0, 255.0, 255.0 * (1.0 + 0.85 * v))
    g = 255.0 * (1.0 - 0.82 * np.abs(v))
    b = np.where(v <= 0, 255.0, 255.0 * (1.0 - 0.85 * v))
    p1 = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)
    p1[np.abs(phi0_xy) < 0.012] = [25, 25, 30]
    draw_text(p1, 14, 12, "Iter 0 @grad Sensitivity dFx/dphi (Red=Push Out, Blue=Pull In)", (20, 28, 42), scale=2)

    def make_slice_panel(phi0, phi1, title: str):
        img = np.full((H_p, W, 3), 248, dtype=np.uint8)
        img[::40, :, :] = 235
        img[:, ::40, :] = 235
        img[phi0 <= 0.0] = [215, 218, 224]
        img[phi1 <= 0.0] = [44, 123, 182]
        img[np.abs(phi1) < 0.010] = [10, 48, 92]
        xx_i = np.arange(W)[None, :]
        yy_i = np.arange(H_p)[:, None]
        dash = ((xx_i + yy_i) // 6) % 2 == 0
        img[(np.abs(phi0) < 0.010) & dash] = [90, 90, 100]
        draw_text(img, 14, 12, title, (18, 30, 50), scale=2)
        return img

    p2 = make_slice_panel(phi0_xy, phi1_xy, f"Top View (z=0): {fx0:.1f} N -> {fx1:.1f} N (-{red:.1f}%, V/V0=1.0000)")
    p3 = make_slice_panel(phi0_xz, phi1_xz, "Side View (y=0): Constant-Displacement Eikonal SDF [Flow ->]")
    sep = np.full((10, W, 3), 40, dtype=np.uint8)
    full = np.concatenate([p1, sep, p2, sep, p3], axis=0)
    write_png_rgb(out_path, full)
    print(f"Saved Demo 1 shape figure -> {out_path} ({full.shape[1]}x{full.shape[0]} px)")


# ---------------------------------------------------------------------------
# Demo 2: Two-Phase 1000:1 Free-Surface Wigley Hull Trim Optimization
# ---------------------------------------------------------------------------

def run_wigley_trim_optimization(
    engine: SeakeepingFsiEngine,
    n_iters: int = 8,
    sweep_landscape: bool = True,
) -> dict:
    print("\n" + "=" * 78)
    print("DEMO 2: Constant-Displacement Two-Phase 1000:1 Wigley Hull Trim Optimization")
    print("        (g = 9.81, Open Inlet/Outlet/Atmosphere, via @grad dPose)")
    print("=" * 78)

    nx, ny, nz = 24, 12, 12
    dx = 0.22
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5 - 0.5 * ny) * dx
    zs = (np.arange(nz) + 0.5 - 0.5 * nz) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).astype(np.float64)
    pts_flat = pts.reshape(-1, 3)

    bc_tag = np.full((nx, ny, nz), BC_FLUID, dtype=np.int32)
    bc_tag[0, :, :] = BC_DIRICHLET_INLET
    bc_tag[-1, :, :] = BC_OPEN_OUTLET
    bc_tag[:, :, -1] = BC_ATMOSPHERE
    sponge_w = np.zeros((nx, ny, nz), dtype=np.float64)
    fm = np.isin(bc_tag, (BC_FLUID, BC_OPEN_OUTLET, BC_DIRICHLET_INLET)).astype(np.float64)

    L, B, T = 2.0, 0.56, 0.36
    xc = 2.00
    eps_sdf = 0.85 * dx
    hull_fn = lambda x, y, z: analytic_wigley_phi_body(x, y, z, L, B, T, 0.15 * L, 0.25 * T)
    brick = build_two_level_brick_py(
        exact_fn=hull_fn,
        fine_dims=(24, 10, 12),
        fine_origin=(-0.65 * L, 0.0, -1.3 * T),
        fine_spacing=(1.30 * L / 23.0, 0.80 * B / 9.0, (1.3 * T + 0.3 * L) / 11.0),
        coarse_dims=(10, 6, 7),
        coarse_origin=(-1.0 * L, 0.0, -2.0 * T),
        coarse_spacing=(2.0 * L / 9.0, 1.5 * B / 5.0, (2.0 * T + 0.6 * L) / 6.0),
        block_size=2,
        band=0.15 * L,
        sym_axis=1,
        sym_value=0.0,
    )

    U = 1.25
    dt = 0.02
    steps = 40
    grav_z = 9.81
    phys = dict(
        rhoWater=1000.0, rhoAir=1.2, nu=1e-3, nuAlpha=1e-3,
        gammaBrink=400.0, uInf=U, gravZ=grav_z, pcgMaxIt=140,
    )
    alpha0 = (Z <= 0.0).astype(np.float64)
    alpha0[:, :, -1] = 0.0
    vel0 = np.zeros((nx, ny, nz, 3), dtype=np.float64)
    vel0[..., 0] = U * (bc_tag != BC_ATMOSPHERE)
    p0 = np.zeros((nx, ny, nz), dtype=np.float64)
    water_mask = (alpha0 * fm).reshape(-1)
    cell_vol = dx ** 3
    sub_idx = np.nonzero((water_mask > 0.5) & (np.abs(pts_flat[:, 0] - xc) < 1.5) & (np.abs(pts_flat[:, 1]) < 0.7))[0]

    def submerged_vol(theta_rad: float, z_cg: float) -> float:
        q = (math.cos(0.5 * theta_rad), 0.0, math.sin(0.5 * theta_rad), 0.0)
        rot_t = quat_to_rot_transpose(q)
        v = 0.0
        cg = (xc, 0.0, z_cg)
        for idx in sub_idx:
            phi, _ = sample_two_level_brick_py(brick, cg, (0.0, 0.0, 0.0), rot_t, 0.0, tuple(pts_flat[idx]))
            v += smoothstep_chi(phi, eps_sdf)
        return cell_vol * v

    v_target = submerged_vol(0.0, 0.0)

    def solve_equilibrium_heave(theta_rad: float) -> float:
        lo, hi = -0.35, 0.35
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            if submerged_vol(theta_rad, mid) > v_target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def eval_primal_trim(theta_rad: float):
        z_cg = solve_equilibrium_heave(theta_rad)
        q = (math.cos(0.5 * theta_rad), 0.0, math.sin(0.5 * theta_rad), 0.0)
        fx = engine.eval_primal(
            pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
            brick["pool_f64"], brick["slots"], brick["coarse_f64"], brick,
            (xc, 0.0, z_cg), (0.0, 0.0, 0.0), q, 0.0, eps_sdf,
        )
        return fx, z_cg

    def eval_fx_and_dtheta(theta_rad: float):
        fx, z_cg = eval_primal_trim(theta_rad)
        q = (math.cos(0.5 * theta_rad), 0.0, math.sin(0.5 * theta_rad), 0.0)
        vjp = engine.eval_vjp(
            pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
            brick["pool_f64"], brick["slots"], brick["coarse_f64"], brick,
            (xc, 0.0, z_cg), (0.0, 0.0, 0.0), q, 0.0, eps_sdf,
        )
        dq = np.array([-0.5 * math.sin(0.5 * theta_rad), 0.0, 0.5 * math.cos(0.5 * theta_rad), 0.0])
        df_dtheta_fixed_z = float(np.dot(vjp["d_quat"], dq))
        df_dz = float(vjp["d_cg"][2])
        eps_t = 1e-4
        dz_dtheta = (solve_equilibrium_heave(theta_rad + eps_t) - solve_equilibrium_heave(theta_rad - eps_t)) / (2.0 * eps_t)
        return fx, z_cg, df_dtheta_fixed_z + df_dz * dz_dtheta

    theta = math.radians(-10.0)
    history = []
    lr = 0.015

    for it in range(n_iters + 1):
        fx, z_cg, g_th = eval_fx_and_dtheta(theta)
        history.append(dict(it=it, theta_deg=math.degrees(theta), z_cg=z_cg, fx=fx, grad_deg=g_th * math.pi / 180.0))
        print(
            f"  iter {it:2d}: trim = {math.degrees(theta):+6.2f} deg  heave = {z_cg:+.4f} m  "
            f"F_x = {fx:8.3f} N  dFx/d(trim) = {g_th * math.pi / 180.0:+7.3f} N/deg"
        )
        if it == n_iters or abs(g_th * math.pi / 180.0) < 0.05:
            break
        step_th = -float(np.clip(lr * g_th, -math.radians(3.5), math.radians(3.5)))
        for _ in range(5):
            th_try = float(np.clip(theta + step_th, math.radians(-12.0), math.radians(12.0)))
            fx_try, _ = eval_primal_trim(th_try)
            if fx_try < fx:
                theta = th_try
                break
            step_th *= 0.5
        else:
            break

    red = (1.0 - history[-1]["fx"] / history[0]["fx"]) * 100.0
    print(f"  => RESULT: Trim optimized {history[0]['theta_deg']:+.2f} deg -> {history[-1]['theta_deg']:+.2f} deg, "
          f"F_x: {history[0]['fx']:.2f} N -> {history[-1]['fx']:.2f} N (-{red:.1f}%) at constant displacement!")
    if red <= 5.0:
        print(f"  WARNING: Trim drag reduction ({red:.1f}%) did not exceed 5.0% threshold.")

    sweep_degs = None
    sweep_fxs = None
    if sweep_landscape:
        print("  Sweeping 33-point constant-displacement F_x(trim) landscape for visualization...")
        sweep_degs = np.linspace(-10.0, 8.0, 33)
        sweep_fxs = np.array([eval_primal_trim(math.radians(float(td)))[0] for td in sweep_degs])

    return {
        "history": history,
        "reduction_pct": red,
        "hull_fn": hull_fn,
        "sweep_degs": sweep_degs,
        "sweep_fxs": sweep_fxs,
    }


def render_trim_png(trim_res: dict, out_path: str) -> None:
    history = trim_res["history"]
    hull_fn = trim_res["hull_fn"]
    h0, h1 = history[0], history[-1]
    red = (1.0 - h1["fx"] / h0["fx"]) * 100.0

    # Panel 1: Side-view y = 0 Wigley hull at calm waterline z = 0
    W, H1 = 920, 410
    p1 = np.full((H1, W, 3), 245, dtype=np.uint8)
    x_min, x_max = -1.65, 1.65
    z_min, z_max = -0.68, 0.92
    XX, ZZ = np.meshgrid(np.linspace(x_min, x_max, W), np.linspace(z_max, z_min, H1), indexing="xy")
    p1[ZZ > 0.0] = [244, 248, 253]
    p1[ZZ <= 0.0] = [208, 232, 248]

    for gx in np.arange(-1.2, 1.3, 0.4):
        ix = int(round((gx - x_min) / (x_max - x_min) * (W - 1)))
        p1[:, ix] = np.clip(p1[:, ix].astype(np.int32) - 10, 0, 255).astype(np.uint8)
    for gz in np.arange(-0.6, 0.85, 0.2):
        iz = int(round((z_max - gz) / (z_max - z_min) * (H1 - 1)))
        p1[iz, :] = np.clip(p1[iz, :].astype(np.int32) - 10, 0, 255).astype(np.uint8)

    def eval_hull_xz(theta_deg: float, z_cg: float) -> np.ndarray:
        th = math.radians(theta_deg)
        c, s = math.cos(th), math.sin(th)
        bx = c * XX - s * (ZZ - z_cg)
        bz = s * XX + c * (ZZ - z_cg)
        out = np.empty_like(XX)
        for j in range(H1):
            for i in range(W):
                out[j, i] = hull_fn(float(bx[j, i]), 0.0, float(bz[j, i]))
        return out

    phi_i = eval_hull_xz(h0["theta_deg"], h0["z_cg"])
    phi_o = eval_hull_xz(h1["theta_deg"], h1["z_cg"])

    mi = phi_i <= 0.0
    p1[mi] = (0.55 * p1[mi] + 0.45 * np.array([175, 178, 185])).astype(np.uint8)
    mo = phi_o <= 0.0
    p1[mo & (ZZ > 0.0)] = [78, 146, 201]
    p1[mo & (ZZ <= 0.0)] = [34, 102, 162]
    p1[np.abs(phi_o) < 0.009] = [12, 46, 86]

    yy_i, xx_i = np.mgrid[0:H1, 0:W]
    dash = ((xx_i + yy_i) // 7) % 2 == 0
    p1[(np.abs(phi_i) < 0.009) & dash] = [95, 95, 105]

    iz0 = int(round((z_max - 0.0) / (z_max - z_min) * (H1 - 1)))
    p1[iz0 - 1 : iz0 + 2, :] = [20, 115, 185]

    draw_text(p1, 18, 12, "DEMO 2: Two-Phase 1000:1 Wigley Hull Trim Optimization (g=9.81, U=1.25 m/s)", (18, 30, 50), scale=2)
    draw_text(p1, 18, 34, "Side Profile (y = 0) at Constant Submerged Volume V = V0  [Flow ->]", (65, 80, 100), scale=2)
    p1[58:108, 18:680] = [252, 253, 255]
    p1[58:60, 18:680] = [190, 200, 215]; p1[106:108, 18:680] = [190, 200, 215]
    p1[58:108, 18:20] = [190, 200, 215]; p1[58:108, 678:680] = [190, 200, 215]
    draw_line(p1, 28, 72, 56, 72, (95, 95, 105), 3)
    draw_text(p1, 66, 65, f"Iter 0: trim = {h0['theta_deg']:+.2f} deg   Fx = {h0['fx']:.1f} N", (70, 75, 85), scale=2)
    draw_line(p1, 28, 93, 56, 93, (12, 46, 86), 4)
    draw_text(p1, 66, 86, f"Iter {h1['it']}: trim = {h1['theta_deg']:+.2f} deg   Fx = {h1['fx']:.1f} N (-{red:.1f}%)", (12, 46, 86), scale=2)
    draw_text(p1, W - 205, iz0 - 20, "Waterline z = 0", (20, 100, 165), scale=2)

    # Panel 2: Constant-displacement drag landscape + @grad path
    H2 = 380
    p2 = np.full((H2, W, 3), 252, dtype=np.uint8)
    m_l, m_r, m_t, m_b = 88, 36, 54, 58
    pw, ph = W - m_l - m_r, H2 - m_t - m_b
    all_th = [h["theta_deg"] for h in history]
    all_fx = [h["fx"] for h in history]
    if trim_res["sweep_degs"] is not None:
        all_th.extend(float(x) for x in trim_res["sweep_degs"])
        all_fx.extend(float(x) for x in trim_res["sweep_fxs"])
    th_min = min(-10.5, min(all_th) - 0.5)
    th_max = max(8.5, max(all_th) + 0.5)
    fx_span = max(max(all_fx) - min(all_fx), 5.0)
    fx_min = min(all_fx) - 0.22 * fx_span
    fx_max = max(all_fx) + 0.22 * fx_span

    def to_px(td: float, fv: float):
        return m_l + (td - th_min) / (th_max - th_min) * pw, m_t + (fx_max - fv) / (fx_max - fx_min) * ph

    p2[m_t : m_t + ph, m_l : m_l + pw] = [248, 250, 253]
    for td in range(int(math.ceil(th_min / 2.0)) * 2, int(math.floor(th_max / 2.0)) * 2 + 1, 2):
        px, _ = to_px(td, fx_min)
        draw_line(p2, px, m_t, px, m_t + ph, (226, 232, 240), 1)
        draw_text(p2, int(px) - 14, m_t + ph + 10, f"{td:+d}", (50, 60, 75), scale=2)
    for k in range(5):
        fv = fx_min + (fx_max - fx_min) * k / 4.0
        _, py = to_px(th_min, fv)
        draw_line(p2, m_l, py, m_l + pw, py, (226, 232, 240), 1)
        draw_text(p2, 16, int(py) - 6, f"{fv:5.1f}N", (50, 60, 75), scale=2)

    draw_line(p2, m_l, m_t, m_l, m_t + ph, (60, 70, 85), 2)
    draw_line(p2, m_l, m_t + ph, m_l + pw, m_t + ph, (60, 70, 85), 2)
    draw_line(p2, m_l, m_t, m_l + pw, m_t, (200, 210, 222), 1)
    draw_line(p2, m_l + pw, m_t, m_l + pw, m_t + ph, (200, 210, 222), 1)

    if trim_res["sweep_degs"] is not None:
        s_d, s_f = trim_res["sweep_degs"], trim_res["sweep_fxs"]
        for k in range(len(s_d) - 1):
            x0, y0 = to_px(float(s_d[k]), float(s_f[k]))
            x1, y1 = to_px(float(s_d[k + 1]), float(s_f[k + 1]))
            draw_line(p2, x0, y0, x1, y1, (38, 108, 168), 3)

    for k in range(len(history) - 1):
        x0, y0 = to_px(history[k]["theta_deg"], history[k]["fx"])
        x1, y1 = to_px(history[k + 1]["theta_deg"], history[k + 1]["fx"])
        draw_line(p2, x0, y0, x1, y1, (222, 92, 28), 3)

    last_it = h1["it"]
    for h in history:
        px, py = to_px(h["theta_deg"], h["fx"])
        if h["it"] == 0:
            draw_circle(p2, px, py, 7, (222, 92, 28), (120, 35, 10))
            draw_text(p2, int(px) + 12, int(py) - 16, f"Iter 0 ({h['theta_deg']:+.1f} deg, {h['fx']:.0f} N)", (180, 62, 16), scale=2)
        elif h["it"] == 1:
            draw_circle(p2, px, py, 5, (235, 130, 50), (140, 50, 15))
            draw_text(p2, int(px) + 12, int(py) - 8, f"Iter 1 ({h['theta_deg']:+.1f} deg)", (180, 75, 22), scale=2)
        elif h["it"] == last_it:
            draw_circle(p2, px, py, 8, (30, 155, 85), (12, 80, 42))
            draw_text(p2, int(px) - 25, int(py) - 48, f"Iter {last_it} Optimum ({h['theta_deg']:+.2f} deg, {h['fx']:.1f} N)", (18, 110, 55), scale=2)
        else:
            draw_circle(p2, px, py, 4, (235, 140, 55), (140, 55, 15))

    draw_text(p2, m_l, 16, "Constant-Displacement Drag Landscape Fx(trim) & @grad Adjoint Path", (18, 30, 50), scale=2)
    draw_text(p2, m_l + pw // 2 - 120, H2 - 24, "Running Trim Angle (deg)", (40, 50, 65), scale=2)

    sep = np.full((10, W, 3), 38, dtype=np.uint8)
    full = np.concatenate([p1, sep, p2], axis=0)
    write_png_rgb(out_path, full)
    print(f"Saved Demo 2 trim figure  -> {out_path} ({full.shape[1]}x{full.shape[0]} px)")


# ---------------------------------------------------------------------------
# Demo 3: Coupled 6-DOF Wave Seakeeping & H105 Stabilizer Foil Optimization
# ---------------------------------------------------------------------------

def _euler_zyx_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _dquat_dpitch(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return 0.5 * np.array([
        -cr * sp * cy + sr * cp * sy,
        -sr * sp * cy - cr * cp * sy,
        cr * cp * cy - sr * sp * sy,
        -cr * sp * sy - sr * cp * cy,
    ], dtype=np.float64)


def run_seakeeping_6dof_optimization(
    engine6: Seakeeping6DofEngine,
    n_iters: int = 10,
    sea_cfg: dict | None = None,
) -> dict:
    use_irreg = sea_cfg is not None and sea_cfg.get("kind") in ("jonswap", "buoy")
    print("\n" + "=" * 78)
    if use_irreg:
        print("DEMO 3: Coupled 6-DOF Irregular JONSWAP / Buoy-Spectrum Seakeeping @grad Opt")
        print("        (Two-Phase 1000:1 Short-Crested/Irregular Sea, dofMask=28, 6-DOF VJP)")
    else:
        print("DEMO 3: Coupled 6-DOF Wave Seakeeping & H105 Stabilizer Foil Optimization")
        print("        (Two-Phase 1000:1 Oblique Waves, dofMask=28, via @grad 6-DOF VJP)")
    print("=" * 78)

    nx, ny, nz = 20, 12, 10
    dx = 0.25
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5 - 0.5 * ny) * dx
    zs = (np.arange(nz) + 0.5 - 0.5 * nz) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).astype(np.float64)

    bc_tag = np.full((nx, ny, nz), BC_FLUID, dtype=np.int32)
    bc_tag[0, :, :] = BC_DIRICHLET_INLET
    bc_tag[-1, :, :] = BC_OPEN_OUTLET
    bc_tag[:, :, -1] = BC_ATMOSPHERE
    sponge_w = np.zeros((nx, ny, nz), dtype=np.float64)
    # 4-wall directional wave-maker perimeter (inlet + side walls) & outlet damping beach
    sponge_w = np.where(X < 0.75, 0.45 * (1.0 - X / 0.75) ** 2, sponge_w)
    sponge_w = np.where(X > 4.25, -0.35 * ((X - 4.25) / 0.75) ** 2, sponge_w)
    y_half = 0.5 * ny * dx
    wy_side = np.where(np.abs(Y) > y_half - 0.50, 0.35 * ((np.abs(Y) - (y_half - 0.50)) / 0.50) ** 2, 0.0)
    sponge_w = np.where(sponge_w >= 0.0, np.maximum(sponge_w, wy_side), sponge_w)

    # Hydrostatically stable Wigley hull with lowered CG (`pivot = (0, 0, -0.32)` -> positive righting
    # moment Mx(5 deg) < -25 N*m on the dx=0.25 m grid, verified to right itself in calm water below).
    L, B, T = 2.0, 0.72, 0.20
    xc = 2.15
    piv_z = -0.32
    pivot = (0.0, 0.0, piv_z)
    eps_sdf = 0.20
    hull_fn = lambda x, y, z: analytic_wigley_phi_body(x, y, z, L, B, T, 0.16 * L, 0.20 * T)
    brick = build_two_level_brick_py(
        exact_fn=hull_fn,
        fine_dims=(20, 8, 10),
        fine_origin=(-0.65 * L, 0.0, -1.35 * T),
        fine_spacing=(1.30 * L / 19.0, 0.80 * B / 7.0, (1.35 * T + 0.28 * L) / 9.0),
        coarse_dims=(9, 6, 7),
        coarse_origin=(-1.0 * L, 0.0, -2.0 * T),
        coarse_spacing=(2.0 * L / 8.0, 1.5 * B / 5.0, (2.0 * T + 0.5 * L) / 6.0),
        block_size=2,
        band=0.16 * L,
        sym_axis=1,
        sym_value=0.0,
    )

    U = 1.20
    grav_z = 9.81
    depth_basin = 1.25
    # Each realization stores (wave_dict, sea_comps_or_None, sea_enable, alpha0_wave, vel0_wave)
    sea_realizations: list[tuple[dict, list[dict] | None, int, np.ndarray, np.ndarray]] = []

    def _init_wave_fields(w_d: dict, sea_obj=None) -> tuple[np.ndarray, np.ndarray]:
        a_init = np.zeros((nx, ny, nz), dtype=np.float64)
        v_init = np.zeros((nx, ny, nz, 3), dtype=np.float64)
        v_init[..., 0] = U
        eta_xy = np.zeros((nx, ny), dtype=np.float64)
        if w_d["amp"] > 0.0:
            k_m = math.hypot(w_d["kx"], w_d["ky"])
            psi = w_d["kx"] * X[:, :, 0] + w_d["ky"] * Y[:, :, 0] - w_d["phase0"]
            cp = np.cos(psi)
            eta_xy += w_d["amp"] * cp + 0.5 * k_m * (w_d["amp"] ** 2) * (2.0 * cp * cp - 1.0)
        if sea_obj is not None:
            eta_xy += eta_linear(sea_obj, X[:, :, 0], Y[:, :, 0], 0.0)
        eta_3d = eta_xy[:, :, None]
        a_init = np.clip(0.5 - (Z - eta_3d) / dx, 0.0, 1.0)
        a_init[:, :, -1] = 0.0
        if w_d["amp"] > 0.0:
            k_m = max(math.hypot(w_d["kx"], w_d["ky"]), 1e-6)
            psi3 = w_d["kx"] * X + w_d["ky"] * Y - w_d["phase0"]
            cp3, sp3 = np.cos(psi3), np.sin(psi3)
            zw = np.minimum(Z - eta_3d, 0.0)
            sz = np.clip(zw + depth_basin, 0.0, depth_basin)
            ep = np.exp(k_m * (sz - depth_basin))
            em = np.exp(-k_m * (sz + depth_basin))
            ds = max(1.0 - math.exp(-2.0 * max(k_m * depth_basin, 0.05)), 1e-6)
            u_orb = w_d["amp"] * w_d["omega0"] * ((ep + em) / ds) * cp3
            w_orb = w_d["amp"] * w_d["omega0"] * ((ep - em) / ds) * sp3
            v_init[..., 0] += u_orb * (w_d["kx"] / k_m)
            v_init[..., 1] += u_orb * (w_d["ky"] / k_m)
            v_init[..., 2] += w_orb
        if sea_obj is not None:
            us, vs, ws, _ = sea_grid_fields(sea_obj, X, Y, Z, eta_3d, depth_basin)
            v_init[..., 0] += us
            v_init[..., 1] += vs
            v_init[..., 2] += ws
        v_init[bc_tag == BC_ATMOSPHERE] = 0.0
        return a_init, v_init

    sea_summary = "Regular oblique wave (beta=135 deg, A=7.0cm, lambda=3.0m)"
    if use_irreg:
        n_seeds = max(1, int(sea_cfg.get("n_seeds", 2)))
        base_seed = int(sea_cfg.get("seed", 1))
        k_comp = int(sea_cfg.get("k_comp", 24))
        wave_zero = dict(amp=0.0, kx=1.0, ky=0.0, omega0=0.0, omegaE=0.0, phase0=0.0, depth=depth_basin)
        if sea_cfg["kind"] == "buoy":
            buoy = load_buoy_spectrum(
                sea_cfg["buoy_spec"],
                row_index=int(sea_cfg.get("row_index", 0)),
                swdir_path=sea_cfg.get("swdir"),
                swr1_path=sea_cfg.get("swr1"),
            )
            for s_i in range(n_seeds):
                sea_i = synthesize_from_buoy_spectrum(
                    buoy,
                    h=depth_basin,
                    u_inf=U,
                    mode=str(sea_cfg.get("sea_mode", "jonswap")),
                    k_comp=k_comp,
                    vessel_heading_deg=float(sea_cfg.get("vessel_heading", 0.0)),
                    beta_deg=sea_cfg.get("beta_deg"),
                    spread_s=sea_cfg.get("spread_s"),
                    froude_scale=float(sea_cfg.get("froude_scale", 1.0)),
                    seed=base_seed + s_i,
                )
                a_w0, v_w0 = _init_wave_fields(wave_zero, sea_i)
                sea_realizations.append((wave_zero, sea_to_sk_cut_comps(sea_i), 1, a_w0, v_w0))
            bf = sea_i["buoy_fit"]
            sp_str = "None" if sea_i["spread_s"] is None else f"{sea_i['spread_s']:.2f}"
            sea_summary = (
                f"Buoy ({os.path.basename(sea_cfg['buoy_spec'])}, {sea_cfg.get('sea_mode','jonswap')}, "
                f"1:{sea_cfg.get('froude_scale',1.0):.0f}): Hs={sea_i['hs']*100:.1f}cm Tp={sea_i['tp']:.2f}s "
                f"g={sea_i['gamma']:.2f} (R2={bf['r2']:.3f}) beta={sea_i['beta_deg']:.0f}deg "
                f"s={sp_str} K={k_comp} x {n_seeds} seeds"
            )
        else:
            for s_i in range(n_seeds):
                sea_i = synthesize_jonswap(
                    hs=float(sea_cfg.get("hs", 0.12)),
                    tp=float(sea_cfg.get("tp", 1.45)),
                    gamma=float(sea_cfg.get("gamma", 3.3)),
                    beta_deg=float(sea_cfg.get("beta_deg", 135.0)),
                    h=depth_basin,
                    u_inf=U,
                    k_comp=k_comp,
                    seed=base_seed + s_i,
                    spread_s=sea_cfg.get("spread_s", 8.0),
                )
                a_w0, v_w0 = _init_wave_fields(wave_zero, sea_i)
                sea_realizations.append((wave_zero, sea_to_sk_cut_comps(sea_i), 1, a_w0, v_w0))
            sp_str = "None" if sea_i["spread_s"] is None else f"{sea_i['spread_s']:.2f}"
            sea_summary = (
                f"JONSWAP Hs={sea_i['hs']*100:.1f}cm Tp={sea_i['tp']:.2f}s g={sea_i['gamma']:.2f} "
                f"beta={sea_i['beta_deg']:.0f}deg s={sp_str} K={k_comp} x {n_seeds} seeds"
            )
    else:
        # Kernel & irregular_sea convention: beta = 135 deg bow-quartering -> alpha_w = 180 - 135 = 45 deg,
        # kx = +k*cos(45 deg) > 0 (waves propagate +x from inlet onto bow), omegaE = omega0 + kx*U.
        lam_w = 3.0
        k_w = 2.0 * math.pi / lam_w
        alpha_w = math.radians(180.0 - 135.0)
        kx = k_w * math.cos(alpha_w)
        ky = k_w * math.sin(alpha_w)
        omega0 = math.sqrt(grav_z * k_w * math.tanh(k_w * depth_basin))
        omega_e = omega0 + U * kx
        wave = dict(amp=0.070, kx=kx, ky=ky, omega0=omega0, omegaE=omega_e, phase0=0.0, depth=depth_basin)
        a_w0, v_w0 = _init_wave_fields(wave, None)
        sea_realizations.append((wave, None, 0, a_w0, v_w0))

    dt = 0.02
    steps = int(sea_cfg.get("steps", 55)) if sea_cfg else 55
    phys = dict(
        rhoWater=1000.0, rhoAir=1.2, nu=1.5e-3, nuAlpha=1e-3,
        gammaBrink=350.0, uInf=U, gravZ=grav_z, zRef=0.0, cAlphaSmooth=0.5, pcgMaxIt=120,
    )
    alpha0_calm = np.clip(0.5 - Z / dx, 0.0, 1.0)
    alpha0_calm[:, :, -1] = 0.0
    vel0_calm = np.zeros((nx, ny, nz, 3), dtype=np.float64)
    vel0_calm[..., 0] = U * (bc_tag != BC_ATMOSPHERE)
    p0 = np.zeros((nx, ny, nz), dtype=np.float64)

    # Calibrate calm hydrostatic vertical tare for the positively-stable B=0.72 m Wigley hull
    mass = 130.0
    inertia_b = (8.0, 28.0, 28.0)
    tare_rigid0 = dict(
        cg=(xc, 0.0, piv_z), quat=(1.0, 0.0, 0.0, 0.0),
        vel=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0),
        accEff=(0.0, 0.0, 0.0), alphaBEff=(0.0, 0.0, 0.0),
    )
    tare_cfg = dict(
        mass=mass, inertiaB=inertia_b, gammaRelax=0.80, omegaMoor=0.0,
        fTare=(0.0, 0.0, 0.0), mTare=(0.0, 0.0, 0.0), posLim=(0.8, 0.8, 0.4),
        cgRef=(xc, 0.0, piv_z), dofMask=0,
    )

    def make_foil(twist_deg: float, chord: float, camber: float, mount_x: float) -> list[Foil3D]:
        tw = math.radians(twist_deg)
        return [
            Foil3D(
                section_kwargs=dict(thickness=0.14, x_thickness=0.30, camber=camber, x_camber=0.40),
                span_min=0.28,
                span_max=0.84,
                chord_root=chord,
                chord_tip=chord,
                sweep_tip=0.04,
                dihedral_tip=0.0,
                twist_root=tw,
                twist_tip=tw,
                d_thickness_tip=0.0,
                d_camber_tip=0.0,
                tip_radius=0.015,
                cap_min=False,
                mount_origin=(mount_x, 0.0, -0.18),
                mount_quat=(1.0, 0.0, 0.0, 0.0),
                sym_axis=1,
                sym_value=0.0,
                demi_off=0.0,
                csg_op=0,
                smooth_k=0.04,
                active=True,
            )
        ]

    # Static calm buoyancy check (1 step) to separate physical weight m*g from grid residual tare
    calm_wave = dict(amp=0.0, kx=1.0, ky=0.0, omega0=0.0, omegaE=0.0, phase0=0.0, depth=depth_basin)
    tare_out = engine6.eval_primal(
        pts, bc_tag, np.zeros_like(sponge_w), alpha0_calm, np.zeros_like(vel0_calm), p0, tare_rigid0,
        (nx, ny, nz), dx, dt, 1, dict(phys, uInf=0.0), dict(tare_cfg, gravity=9.81),
        brick["pool_f64"], brick["slots"], brick["coarse_f64"], brick,
        pivot=pivot, eps_sdf=eps_sdf, wave=calm_wave, foils=make_foil(0.0, 0.14, 0.0, 0.0),
    )
    fz_buoy = float(tare_out["meanForce"][2])
    fz_res_tare = fz_buoy - mass * 9.81
    my_tare = float(tare_out["meanMoment"][1])

    # Free heave + roll + pitch (dofMask = 4 | 8 | 16 = 28), explicit gravity=9.81, symplectic Euler
    rigid_cfg = dict(
        mass=mass,
        inertiaB=inertia_b,
        gravity=9.81,
        gammaRelax=0.85,
        omegaMoor=0.0,
        fTare=(0.0, 0.0, fz_res_tare),
        mTare=(0.0, my_tare, 0.0),
        posLim=(0.8, 0.8, 0.35),
        cgRef=(xc, 0.0, piv_z),
        dofMask=28,
    )

    # Verify positive hydrostatic stability in calm water before wave optimization (5 deg heel must right itself!)
    stab_rig0 = dict(
        cg=(xc, 0.0, piv_z), quat=_euler_zyx_to_quat(math.radians(5.0), 0.0, 0.0),
        vel=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0),
        accEff=(0.0, 0.0, 0.0), alphaBEff=(0.0, 0.0, 0.0),
    )
    stab_out = engine6.eval_primal(
        pts, bc_tag, np.zeros_like(sponge_w), alpha0_calm, np.zeros_like(vel0_calm), p0, stab_rig0,
        (nx, ny, nz), dx, dt, 25, dict(phys, uInf=0.0), rigid_cfg,
        brick["pool_f64"], brick["slots"], brick["coarse_f64"], brick,
        pivot=pivot, eps_sdf=eps_sdf, wave=calm_wave, foils=make_foil(0.0, 0.14, 0.0, 0.0),
    )
    stab_roll_end = math.degrees(float(stab_out["rpy"][0]))
    assert abs(stab_roll_end) < 5.0 and abs(float(stab_out["cg"][0]) - xc) < 1e-12 and stab_out["limitHits"] == 0, (
        f"Demo hull failed calm-water stability check: roll(0.5s)={stab_roll_end:.2f} deg, "
        f"cg.x={stab_out['cg'][0]:.4f}, limitHits={stab_out['limitHits']}"
    )

    # Start from level upright rest (roll0 = 0 deg) so ALL roll motion is genuinely wave-driven!
    roll0_rad = 0.0

    # Objective J = w_h * mean(dz^2) + w_phi * mean(roll^2) + w_theta * mean(pitch^2) + w_fx * mean(Fx)
    w_h, w_phi, w_theta, w_fx = 8000.0, 6000.0, 4000.0, 0.02
    d_out_seed = {"meanMotSq": (w_h, w_phi, w_theta), "meanForce": (w_fx, 0.0, 0.0)}

    def eval_obj_and_out(params: np.ndarray, pool_override=None):
        twist_deg, chord, camber, mount_x, trim_deg = [float(v) for v in params]
        q0 = _euler_zyx_to_quat(roll0_rad, math.radians(trim_deg), 0.0)
        rig0 = dict(
            cg=(xc, 0.0, piv_z), quat=q0,
            vel=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0),
            accEff=(0.0, 0.0, 0.0), alphaBEff=(0.0, 0.0, 0.0),
        )
        foils = make_foil(twist_deg, chord, camber, mount_x)
        pool_use = brick["pool_f64"] if pool_override is None else pool_override
        n_r = len(sea_realizations)
        obj_acc = 0.0
        mot_acc = np.zeros(3, dtype=np.float64)
        frc_acc = np.zeros(3, dtype=np.float64)
        last_out = None
        total_hits = 0
        for w_r, sc_r, se_r, a_r, v_r in sea_realizations:
            out_r = engine6.eval_primal(
                pts, bc_tag, sponge_w, a_r, v_r, p0, rig0,
                (nx, ny, nz), dx, dt, steps, phys, rigid_cfg,
                pool_use, brick["slots"], brick["coarse_f64"], brick,
                pivot=pivot, eps_sdf=eps_sdf, wave=w_r, sea_comps=sc_r, sea_enable=se_r, foils=foils,
            )
            m = out_r["meanMotSq"]
            fx = float(out_r["meanForce"][0])
            obj_acc += w_h * float(m[0]) + w_phi * float(m[1]) + w_theta * float(m[2]) + w_fx * fx
            mot_acc += m
            frc_acc += out_r["meanForce"]
            total_hits += int(out_r["limitHits"])
            last_out = out_r
        out_avg = dict(last_out, meanMotSq=mot_acc / n_r, meanForce=frc_acc / n_r, limitHits=total_hits)
        return obj_acc / n_r, out_avg, rig0, foils

    def eval_grad(params: np.ndarray):
        obj, out, rig0, foils = eval_obj_and_out(params)
        n_r = len(sea_realizations)
        inv_r = 1.0 / n_r
        g_acc = np.zeros(5, dtype=np.float64)
        d_pool_acc = np.zeros_like(brick["pool_f64"])
        trim_rad = math.radians(float(params[4]))
        dq_dpitch = _dquat_dpitch(roll0_rad, trim_rad, 0.0)
        for w_r, sc_r, se_r, a_r, v_r in sea_realizations:
            vjp = engine6.eval_vjp(
                pts, bc_tag, sponge_w, a_r, v_r, p0, rig0,
                (nx, ny, nz), dx, dt, steps, phys, rigid_cfg,
                brick["pool_f64"], brick["slots"], brick["coarse_f64"], brick,
                d_out_seed, pivot=pivot, eps_sdf=eps_sdf, wave=w_r, sea_comps=sc_r, sea_enable=se_r, foils=foils,
            )
            df = vjp["d_foils"][0]
            g_acc += inv_r * np.array([
                (df["twistRoot"] + df["twistTip"]) * (math.pi / 180.0),
                df["chordRoot"] + df["chordTip"],
                df["camber"],
                float(df["mountOrigin"][0]),
                float(np.dot(vjp["d_rigid0_quat"], dq_dpitch)) * (math.pi / 180.0),
            ], dtype=np.float64)
            d_pool_acc += inv_r * vjp["d_pool"]
        return obj, out, g_acc, {"d_pool": d_pool_acc}

    # Starting point: level upright hull with small, sub-optimally trimmed H105 roll-stabilizer foils
    params = np.array([6.0, 0.12, 0.02, 0.25, -2.5], dtype=np.float64)
    lo_b = np.array([-14.0, 0.08, -0.06, -0.55, -6.0], dtype=np.float64)
    hi_b = np.array([14.0, 0.34, 0.06, 0.55, 6.0], dtype=np.float64)
    scales = np.array([4.0, 0.06, 0.025, 0.20, 2.0], dtype=np.float64)
    names = ["twist_deg", "chord_m", "camber", "mount_x", "trim_deg"]

    # Zero-wave calm control at the same starting configuration to prove motion is genuinely wave-driven!
    q0_ctrl = _euler_zyx_to_quat(roll0_rad, math.radians(float(params[4])), 0.0)
    rig0_ctrl = dict(
        cg=(xc, 0.0, piv_z), quat=q0_ctrl,
        vel=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0),
        accEff=(0.0, 0.0, 0.0), alphaBEff=(0.0, 0.0, 0.0),
    )
    calm_ctrl = engine6.eval_primal(
        pts, bc_tag, sponge_w, alpha0_calm, vel0_calm, p0, rig0_ctrl,
        (nx, ny, nz), dx, dt, steps, phys, rigid_cfg,
        brick["pool_f64"], brick["slots"], brick["coarse_f64"], brick,
        pivot=pivot, eps_sdf=eps_sdf, wave=calm_wave, foils=make_foil(*params[:4]),
    )
    ctrl_rms_roll = math.degrees(math.sqrt(max(float(calm_ctrl["meanMotSq"][1]), 0.0)))
    ctrl_rms_h = math.sqrt(max(float(calm_ctrl["meanMotSq"][0]), 0.0))

    # Step 1: Live VJP vs Central-FD Parity Check (5 design params + top SDFBrick pool coeff)
    t0 = time.perf_counter()
    obj0, out0, _, _ = eval_obj_and_out(params)
    tp = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    _, _, g0, vjp0 = eval_grad(params)
    tv = (time.perf_counter() - t1) * 1000.0
    wave_rms_roll0 = math.degrees(math.sqrt(max(float(out0["meanMotSq"][1]), 0.0)))
    wave_rms_h0 = math.sqrt(max(float(out0["meanMotSq"][0]), 0.0))
    print(f"  Sea:  {sea_summary}")
    print(f"  Grid: {nx}x{ny}x{nz} (dx={dx}m, steps={steps}, dt={dt}s, T={steps*dt:.2f}s) | Weight={mass*9.81:.1f} N, Buoy={fz_buoy:.1f} N (res tare={fz_res_tare:+.1f} N)")
    print(f"  Stability check: calm 5.0 deg release -> roll(0.5s) = {stab_roll_end:+.2f} deg (righting OK, cg.x={stab_out['cg'][0]:.2f} m, limitHits={stab_out['limitHits']})")
    print(f"  Wave vs calm control: RMS roll = {wave_rms_roll0:.2f} deg (calm {ctrl_rms_roll:.3f} deg), RMS heave = {wave_rms_h0*100:.2f} cm (calm {ctrl_rms_h*100:.2f} cm), limitHits={out0['limitHits']}")
    assert calm_ctrl["limitHits"] == 0 and out0["limitHits"] == 0, (
        f"Position limit hit in Demo 3 initial/calm evaluation: calm={calm_ctrl['limitHits']}, wave={out0['limitHits']}"
    )
    assert wave_rms_roll0 > max(0.3, 5.0 * ctrl_rms_roll), (
        f"Demo roll motion ({wave_rms_roll0:.3f} deg) did not clearly exceed zero-wave calm control ({ctrl_rms_roll:.3f} deg)"
    )
    print(f"  Timing: primal = {tp:.0f} ms, full 6-DOF @grad VJP = {tv:.0f} ms (overhead = {tv/tp:.2f}x)")
    print("  VJP vs Central-FD parity check through coupled 6-DOF FSI + TwoLevelBrick + H105 Foil:")
    fd_eps = [1e-5, 1e-6, 1e-6, 1e-6, 1e-5]
    parity_rows = []
    for i, nm in enumerate(names):
        dp = np.zeros_like(params); dp[i] = fd_eps[i]
        fp, _, _, _ = eval_obj_and_out(params + dp)
        fm_v, _, _, _ = eval_obj_and_out(params - dp)
        fd = (fp - fm_v) / (2.0 * fd_eps[i])
        ad = float(g0[i])
        rel = abs(ad - fd) / max(abs(fd), 1e-12)
        parity_rows.append((nm, ad, fd, rel))
        print(f"    {nm:10s}: VJP = {ad:+13.6f}, FD = {fd:+13.6f}, rel_err = {rel:.2e}")
        if rel >= 1e-4:
            raise RuntimeError(f"6-DOF VJP/FD mismatch on {nm}: rel_err={rel:.2e}")

    top_pool = int(np.argmax(np.abs(vjp0["d_pool"])))
    p_plus = brick["pool_f64"].copy(); p_plus[top_pool] += 1e-6
    p_minus = brick["pool_f64"].copy(); p_minus[top_pool] -= 1e-6
    fp_p, _, _, _ = eval_obj_and_out(params, pool_override=p_plus)
    fm_p, _, _, _ = eval_obj_and_out(params, pool_override=p_minus)
    fd_p = (fp_p - fm_p) / 2e-6
    ad_p = float(vjp0["d_pool"][top_pool])
    rel_p = abs(ad_p - fd_p) / max(abs(fd_p), 1e-12)
    parity_rows.append((f"pool[{top_pool}]", ad_p, fd_p, rel_p))
    print(f"    pool[{top_pool:4d}]: VJP = {ad_p:+13.6f}, FD = {fd_p:+13.6f}, rel_err = {rel_p:.2e}")
    if rel_p >= 1e-4:
        raise RuntimeError(f"6-DOF VJP/FD mismatch on pool[{top_pool}]: rel_err={rel_p:.2e}")

    # Step 2: Projected scaled gradient descent with backtracking line search
    history = []
    obj, out, g = obj0, out0, g0
    step_alpha = 0.65

    for it in range(n_iters + 1):
        assert out["limitHits"] == 0, f"Demo 3 iter {it} touched position limit: limitHits={out['limitHits']}"
        m = out["meanMotSq"]
        rms_h = math.sqrt(max(float(m[0]), 0.0))
        rms_roll = math.degrees(math.sqrt(max(float(m[1]), 0.0)))
        rms_pitch = math.degrees(math.sqrt(max(float(m[2]), 0.0)))
        fx = float(out["meanForce"][0])
        history.append(dict(
            it=it, obj=obj, rms_h=rms_h, rms_roll=rms_roll, rms_pitch=rms_pitch,
            fx=fx, params=params.copy(),
        ))
        print(
            f"  iter {it:2d}: J = {obj:7.3f} ({(obj/obj0 - 1)*100:+6.1f}%)  "
            f"RMS[dz={rms_h*100:4.2f}cm, roll={rms_roll:4.2f}deg, pitch={rms_pitch:4.2f}deg]  "
            f"Fx={fx:6.1f}N  tw={params[0]:+5.1f}deg c={params[1]:.3f}m cam={params[2]:+.3f} "
            f"mx={params[3]:+.2f}m trim={params[4]:+5.2f}deg"
        )
        if it == n_iters:
            break

        # Scaled normalized descent direction respecting box bounds
        g_sc = g * scales
        # Zero out components pushing against active bounds
        for i in range(len(params)):
            if (params[i] <= lo_b[i] + 1e-9 and g_sc[i] > 0.0) or (params[i] >= hi_b[i] - 1e-9 and g_sc[i] < 0.0):
                g_sc[i] = 0.0
        gnorm = float(np.linalg.norm(g_sc))
        if gnorm < 1e-8:
            break
        d_sc = -g_sc / gnorm

        accepted = False
        cur_a = step_alpha
        next_state = None
        for _ in range(7):
            p_try = np.clip(params + cur_a * d_sc * scales, lo_b, hi_b)
            try:
                obj_try, out_try, _, _ = eval_obj_and_out(p_try)
            except RuntimeError as exc:
                print(f"    line search alpha={cur_a:.3f} faulted ({exc}); rejecting & halving step.")
                cur_a *= 0.5
                continue
            if int(out_try.get("limitHits", 0)) > 0:
                print(
                    f"    line search alpha={cur_a:.3f} hit position limit "
                    f"(limitHits={out_try['limitHits']}); rejecting & halving step."
                )
                cur_a *= 0.5
                continue
            if math.isfinite(obj_try) and obj_try < obj - 1e-5:
                try:
                    obj_g, out_g, g_g, _ = eval_grad(p_try)
                except RuntimeError as exc:
                    print(f"    line search alpha={cur_a:.3f} VJP faulted ({exc}); rejecting & halving step.")
                    cur_a *= 0.5
                    continue
                if int(out_g.get("limitHits", 0)) > 0 or not (math.isfinite(obj_g) and np.all(np.isfinite(g_g))):
                    cur_a *= 0.5
                    continue
                params = p_try
                next_state = (obj_g, out_g, g_g)
                step_alpha = min(cur_a * 1.15, 0.90)
                accepted = True
                break
            cur_a *= 0.5
        if not accepted:
            print("  Line search converged (no feasible objective decrease without faults/limit hits).")
            break

        obj, out, g = next_state

    red = (1.0 - history[-1]["obj"] / history[0]["obj"]) * 100.0
    print(
        f"  => RESULT: 6-DOF Seakeeping Objective J reduced {history[0]['obj']:.2f} -> "
        f"{history[-1]['obj']:.2f} (-{red:.1f}%), RMS pitch {history[0]['rms_pitch']:.2f} -> "
        f"{history[-1]['rms_pitch']:.2f} deg, RMS roll {history[0]['rms_roll']:.2f} -> "
        f"{history[-1]['rms_roll']:.2f} deg!"
    )
    return {
        "history": history,
        "reduction_pct": red,
        "parity_rows": parity_rows,
        "timing_ms": (tp, tv),
    }


def render_seakeeping_6dof_png(res: dict, out_path: str) -> None:
    history = res["history"]
    h0, h1 = history[0], history[-1]
    red = res["reduction_pct"]
    W, H = 920, 440
    img = np.full((H, W, 3), 250, dtype=np.uint8)

    m_l, m_r, m_t, m_b = 88, 42, 72, 66
    pw, ph = W - m_l - m_r, H - m_t - m_b
    n_it = max(len(history) - 1, 1)
    objs = [h["obj"] for h in history]
    y_min = min(objs) * 0.85
    y_max = max(objs) * 1.08
    if y_max <= y_min + 1e-6:
        y_max = y_min + 1.0

    def to_px(it_v: float, ov: float):
        return m_l + (it_v / n_it) * pw, m_t + (y_max - ov) / (y_max - y_min) * ph

    img[m_t : m_t + ph, m_l : m_l + pw] = [245, 248, 253]
    for k in range(5):
        fv = y_min + (y_max - y_min) * k / 4.0
        _, py = to_px(0.0, fv)
        draw_line(img, m_l, py, m_l + pw, py, (224, 230, 238), 1)
        draw_text(img, 14, int(py) - 6, f"{fv:6.1f}", (50, 60, 75), scale=2)
    for h in history:
        px, _ = to_px(float(h["it"]), y_min)
        draw_line(img, px, m_t, px, m_t + ph, (228, 234, 242), 1)
        draw_text(img, int(px) - 6, m_t + ph + 10, f"{h['it']}", (50, 60, 75), scale=2)

    draw_line(img, m_l, m_t, m_l, m_t + ph, (55, 65, 80), 2)
    draw_line(img, m_l, m_t + ph, m_l + pw, m_t + ph, (55, 65, 80), 2)

    for k in range(len(history) - 1):
        x0, y0 = to_px(float(history[k]["it"]), history[k]["obj"])
        x1, y1 = to_px(float(history[k + 1]["it"]), history[k + 1]["obj"])
        draw_line(img, x0, y0, x1, y1, (26, 108, 178), 3)
    for h in history:
        px, py = to_px(float(h["it"]), h["obj"])
        col = (220, 90, 30) if h["it"] == 0 else ((28, 152, 82) if h["it"] == h1["it"] else (35, 115, 185))
        draw_circle(img, px, py, 6 if h["it"] in (0, h1["it"]) else 4, col, (20, 35, 55))

    max_rel = max(r[3] for r in res["parity_rows"])
    draw_text(img, 18, 14, "DEMO 3: Coupled 6-DOF Wave Seakeeping + H105 Stabilizer Foil @grad Optimization", (18, 30, 50), scale=2)
    draw_text(
        img, 18, 38,
        f"J: {h0['obj']:.1f} -> {h1['obj']:.1f} (-{red:.1f}%) | RMS pitch {h0['rms_pitch']:.2f}->{h1['rms_pitch']:.2f} deg | VJP/FD max rel {max_rel:.1e}",
        (45, 70, 95), scale=2,
    )
    draw_text(img, m_l + pw // 2 - 110, H - 26, "@grad Optimization Iteration", (40, 50, 65), scale=2)
    write_png_rgb(out_path, img)
    print(f"Saved Demo 3 6-DOF figure -> {out_path} ({W}x{H} px)")


# ---------------------------------------------------------------------------
# Demo 4: Coarse-Grid 3D H105 Hydrofoil @grad Check & Unconstrained Drag Demo
# ---------------------------------------------------------------------------

def run_foil_optimization(
    engine: SeakeepingFsiEngine,
    n_iters: int = 10,
    force_engine: Seakeeping6DofEngine | None = None,
) -> dict:
    print("\n" + "=" * 78)
    print("DEMO 4: 3D H105 Hydrofoil @grad dFoils Check & Unconstrained Drag Demo")
    print("        (Coarse 24x12x14 grid, dx=0.22m, no lift constraint; gradient check)")
    print("=" * 78)

    nx, ny, nz = 24, 12, 14
    dx = 0.22
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5 - 0.5 * ny) * dx
    zs = (np.arange(nz) + 0.5 - 0.5 * nz) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).astype(np.float64)

    bc_tag = np.full((nx, ny, nz), BC_FLUID, dtype=np.int32)
    bc_tag[0, :, :] = BC_DIRICHLET_INLET
    bc_tag[-1, :, :] = BC_OPEN_OUTLET
    bc_tag[:, :, -1] = BC_ATMOSPHERE
    sponge_w = np.zeros((nx, ny, nz), dtype=np.float64)

    L, B, T = 2.0, 0.36, 0.34
    xc = 2.10
    eps_sdf = 0.85 * dx
    hull_fn = lambda x, y, z: analytic_wigley_phi_body(x, y, z, L, B, T, 0.15 * L, 0.25 * T)
    brick = build_two_level_brick_py(
        exact_fn=hull_fn,
        fine_dims=(24, 10, 12),
        fine_origin=(-0.65 * L, 0.0, -1.3 * T),
        fine_spacing=(1.30 * L / 23.0, 0.80 * B / 9.0, (1.3 * T + 0.3 * L) / 11.0),
        coarse_dims=(10, 6, 7),
        coarse_origin=(-1.0 * L, 0.0, -2.0 * T),
        coarse_spacing=(2.0 * L / 9.0, 1.5 * B / 5.0, (2.0 * T + 0.6 * L) / 6.0),
        block_size=2,
        band=0.15 * L,
        sym_axis=1,
        sym_value=0.0,
    )

    U = 1.50
    dt = 0.02
    steps = 40
    phys = dict(
        rhoWater=1000.0, rhoAir=1.2, nu=1e-3, nuAlpha=1e-3,
        gammaBrink=450.0, uInf=U, gravZ=9.81, zRef=0.0, pcgMaxIt=140,
    )
    alpha0 = (Z <= 0.0).astype(np.float64)
    alpha0[:, :, -1] = 0.0
    vel0 = np.zeros((nx, ny, nz, 3), dtype=np.float64)
    vel0[..., 0] = U * (bc_tag != BC_ATMOSPHERE)
    p0 = np.zeros((nx, ny, nz), dtype=np.float64)

    cg = (xc, 0.0, 0.0)
    pivot = (0.0, 0.0, 0.0)
    quat = (1.0, 0.0, 0.0, 0.0)
    q_strut = (math.cos(-0.25 * math.pi), math.sin(-0.25 * math.pi), 0.0, 0.0)
    rigid0_fixed = dict(cg=cg, quat=quat)
    rigid_cfg_fixed = dict(
        mass=100.0, inertiaB=(10.0, 10.0, 10.0), gravity=9.81,
        gammaRelax=1.0, omegaMoor=0.0, dofMask=0,
    )
    phys_calm = dict(phys, uInf=0.0)
    vel0_calm = np.zeros_like(vel0)

    def make_foils(pitch_deg: float, t_max: float, camber_max: float, c_root: float = 0.48, z_root: float = -0.78):
        a = math.radians(pitch_deg)
        wing = Foil3D(
            section_kwargs=dict(thickness=t_max, camber=camber_max, xCamber=0.62),
            span_min=0.0, span_max=0.68,
            chord_root=c_root, chord_tip=0.32,
            sweep_tip=0.10, dihedral_tip=0.05,
            twist_root=a, twist_tip=a,
            tip_radius=0.015, cap_min=False,
            mount_origin=(-0.10, 0.0, z_root), mount_quat=(1.0, 0.0, 0.0, 0.0),
            sym_axis=1, sym_value=0.0, demi_off=0.0,
            csg_op=1, smooth_k=0.06, active=True,
        )
        strut = Foil3D(
            section_kwargs=dict(thickness=0.14, camber=0.0, teThickness=0.005),
            span_min=0.0, span_max=0.55,
            chord_root=0.32, chord_tip=0.26,
            tip_radius=0.01, cap_min=True,
            mount_origin=(-0.05, 0.0, -0.24), mount_quat=q_strut,
            sym_axis=-1, sym_value=0.0, demi_off=0.0,
            csg_op=1, smooth_k=0.05, active=True,
        )
        return [wing, strut]

    def eval_craft(foils):
        return engine.eval_primal(
            pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
            brick["pool_f64"], brick["slots"], brick["coarse_f64"], brick,
            cg, pivot, quat, 0.0, eps_sdf, foils=foils,
        )

    def eval_craft_vjp(foils):
        return engine.eval_vjp(
            pts, bc_tag, sponge_w, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
            brick["pool_f64"], brick["slots"], brick["coarse_f64"], brick,
            cg, pivot, quat, 0.0, eps_sdf, foils=foils,
        )

    def eval_craft_force_3d(foils, calm: bool = False) -> np.ndarray | None:
        if force_engine is None:
            return None
        if calm:
            out = force_engine.eval_primal(
                pts, bc_tag, sponge_w, alpha0, vel0_calm, p0,
                rigid0_fixed, (nx, ny, nz), dx, dt, 1, phys_calm, rigid_cfg_fixed,
                brick["pool_f64"], brick["slots"], brick["coarse_f64"], brick,
                pivot=pivot, demi_off=0.0, eps_sdf=eps_sdf, foils=foils,
            )
            return np.asarray(out["meanForce"], dtype=np.float64)
        # `sk_evolve_two_level_fsi_f64` returns the final-step force (`step == steps`), whereas
        # `sk_evolve_two_level_6dof_f64` returns the step-averaged `meanForce = sumForce / steps`.
        # Differencing `steps * mean(steps) - (steps - 1) * mean(steps - 1)` recovers the exact
        # final-step 3D force vector `(F_x, F_y, F_z)`.
        out_n = force_engine.eval_primal(
            pts, bc_tag, sponge_w, alpha0, vel0, p0,
            rigid0_fixed, (nx, ny, nz), dx, dt, steps, phys, rigid_cfg_fixed,
            brick["pool_f64"], brick["slots"], brick["coarse_f64"], brick,
            pivot=pivot, demi_off=0.0, eps_sdf=eps_sdf, foils=foils,
        )
        out_nm1 = force_engine.eval_primal(
            pts, bc_tag, sponge_w, alpha0, vel0, p0,
            rigid0_fixed, (nx, ny, nz), dx, dt, steps - 1, phys, rigid_cfg_fixed,
            brick["pool_f64"], brick["slots"], brick["coarse_f64"], brick,
            pivot=pivot, demi_off=0.0, eps_sdf=eps_sdf, foils=foils,
        )
        return steps * np.asarray(out_n["meanForce"], dtype=np.float64) - (steps - 1) * np.asarray(out_nm1["meanForce"], dtype=np.float64)

    fx_bare = eval_craft(None)
    f3_bare = eval_craft_force_3d(None, calm=False)
    f3_bare_calm = eval_craft_force_3d(None, calm=True)
    fz_bare = float(f3_bare[2]) if f3_bare is not None else float("nan")
    fz_bare_calm = float(f3_bare_calm[2]) if f3_bare_calm is not None else float("nan")

    # Box bounds only (unconstrained drag minimization; no lift constraint):
    # pitch in [-6, +8] deg, tMax in [0.09, 0.26], camberMax in [0.0, 0.06]
    lo = np.array([-6.0, 0.09, 0.00], dtype=np.float64)
    hi = np.array([8.0, 0.26, 0.06], dtype=np.float64)
    scale = hi - lo
    x = np.array([7.0, 0.24, 0.05], dtype=np.float64)

    t0 = time.perf_counter()
    fx0 = eval_craft(make_foils(*x))
    tp = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    vjp0 = eval_craft_vjp(make_foils(*x))
    tv = (time.perf_counter() - t1) * 1000.0
    df0 = vjp0["d_foils"][0]

    f3_0 = eval_craft_force_3d(make_foils(*x), calm=False)
    f3_0_calm = eval_craft_force_3d(make_foils(*x), calm=True)
    if f3_0 is not None:
        if abs(float(f3_0[0]) - fx0) > 1e-9 * max(1.0, abs(fx0)):
            raise RuntimeError(f"Fixed-pose 6-DOF F_x mismatch: {f3_0[0]} vs {fx0}")
        fz0 = float(f3_0[2])
        fz0_calm = float(f3_0_calm[2])
    else:
        fz0 = fz0_calm = float("nan")

    c_root_m = 0.48
    t_cells_0 = x[1] * c_root_m / dx
    print(
        f"  Grid: {nx}x{ny}x{nz} (dx={dx}m, U={U:.2f} m/s, g=9.81; root foil thickness = {t_cells_0:.2f} cells — sub-cell coarse grid)"
    )
    print(
        f"  Bare Wigley: F_x = {fx_bare:.3f} N, F_z = {fz_bare:.2f} N (calm F_z = {fz_bare_calm:.2f} N)"
    )
    print(
        f"  Init Craft : F_x = {fx0:.3f} N (+{fx0 - fx_bare:.3f} N foil+strut), "
        f"F_z = {fz0:.2f} N (dF_z foil+strut = {fz0 - fz_bare:+.2f} N; "
        f"foil+strut F_z change vs calm water = {(fz0 - fz_bare) - (fz0_calm - fz_bare_calm):+.2f} N, not resolved lift)"
    )
    print(f"  Timing: primal = {tp:.0f} ms, full @grad VJP = {tv:.0f} ms (overhead = {tv / tp:.2f}x)")

    # Automated VJP vs Central-FD verification across 5 active foil design parameters
    print("  VJP vs Central-FD check on 5 active H105 T-foil design parameters (gate: rel_err < 1e-4):")
    eps_fd = 1e-6
    fd_specs = [
        ("pitch_rad", df0["twistRoot"] + df0["twistTip"], lambda d: make_foils(x[0] + math.degrees(d), x[1], x[2])),
        ("tMax", df0["thickness"], lambda d: make_foils(x[0], x[1] + d, x[2])),
        ("camberMax", df0["camber"], lambda d: make_foils(x[0], x[1], x[2] + d)),
        ("cRoot", df0["chordRoot"], lambda d: make_foils(x[0], x[1], x[2], c_root=0.48 + d)),
        ("zRoot", float(df0["mountOrigin"][2]), lambda d: make_foils(x[0], x[1], x[2], z_root=-0.78 + d)),
    ]
    vjp_fd_checks = []
    for name, ad, mk in fd_specs:
        fp = eval_craft(mk(+eps_fd))
        fm_v = eval_craft(mk(-eps_fd))
        fd = (fp - fm_v) / (2.0 * eps_fd)
        rel = abs(ad - fd) / max(abs(fd), 1e-12)
        vjp_fd_checks.append(dict(name=name, vjp=float(ad), fd=float(fd), rel_err=float(rel)))
        print(f"    {name:10s}: VJP = {ad:+12.6f}, FD = {fd:+12.6f}, rel_err = {rel:.2e}")
        if rel >= 1e-4:
            raise RuntimeError(f"Foil VJP/FD mismatch on {name}: rel_err={rel:.2e} >= 1e-4")

    # Unconstrained (no lift constraint) box-bounded active-set projected gradient descent
    fx = fx0
    vjp = vjp0
    history = []
    step_size = 0.25
    accepted_steps = 0
    total_faulted_steps = 0
    stopped_all_faulted = False

    for it in range(n_iters + 1):
        df = vjp["d_foils"][0]
        g = np.array([
            (df["twistRoot"] + df["twistTip"]) * (math.pi / 180.0),
            df["thickness"],
            df["camber"],
        ], dtype=np.float64)
        g_u = g * scale
        # Active-set projection onto [lo, hi]: zero out blocked outward components
        g_proj = g_u.copy()
        for k in range(3):
            if (x[k] <= lo[k] + 1e-12 and g_proj[k] > 0.0) or (x[k] >= hi[k] - 1e-12 and g_proj[k] < 0.0):
                g_proj[k] = 0.0
        gn = float(np.linalg.norm(g_proj))

        foil_drag = fx - fx_bare
        history.append(dict(
            it=it,
            aoa_deg=float(x[0]),
            t_max=float(x[1]),
            camber_max=float(x[2]),
            fx=float(fx),
            foil_drag=float(foil_drag),
            grad_aoa_deg=float(g[0]),
            grad_tmax=float(g[1]),
            grad_camber=float(g[2]),
            proj_gnorm=gn,
        ))
        print(
            f"  iter {it:2d}: AoA = {x[0]:+6.2f} deg  tMax = {x[1]:.4f}  camber = {x[2]:.4f}  "
            f"F_x = {fx:8.3f} N ({(fx / fx0 - 1.0) * 100.0:+6.1f}%)  "
            f"dF_foil = {foil_drag:8.3f} N  ||g_proj|| = {gn:6.2f}"
        )
        if it == n_iters or gn < 1.0:
            break

        d_u = -g_proj / gn
        accepted = False
        cur_step = step_size
        next_vjp = None
        tried_steps = 0
        faulted_steps = 0
        for _ in range(7):
            x_try = np.clip(x + cur_step * d_u * scale, lo, hi)
            if float(np.linalg.norm((x_try - x) / scale)) < 1e-9:
                break
            tried_steps += 1
            foils_try = make_foils(*x_try)
            try:
                fx_try = eval_craft(foils_try)
            except RuntimeError as exc:
                faulted_steps += 1
                total_faulted_steps += 1
                print(f"    line search step={cur_step:.3f} faulted ({exc}); rejecting & halving step.")
                cur_step *= 0.5
                continue
            if not math.isfinite(fx_try):
                faulted_steps += 1
                total_faulted_steps += 1
                cur_step *= 0.5
                continue
            if fx_try < fx - 1e-4:
                try:
                    vjp_try = eval_craft_vjp(foils_try)
                except RuntimeError as exc:
                    faulted_steps += 1
                    total_faulted_steps += 1
                    print(f"    line search step={cur_step:.3f} VJP faulted ({exc}); rejecting & halving step.")
                    cur_step *= 0.5
                    continue
                df_try = vjp_try["d_foils"][0]
                g_try = np.array([
                    (df_try["twistRoot"] + df_try["twistTip"]) * (math.pi / 180.0),
                    df_try["thickness"],
                    df_try["camber"],
                ], dtype=np.float64)
                if not np.all(np.isfinite(g_try)):
                    faulted_steps += 1
                    total_faulted_steps += 1
                    cur_step *= 0.5
                    continue
                x = x_try
                fx = fx_try
                next_vjp = vjp_try
                step_size = min(cur_step * 1.25, 0.45)
                accepted = True
                accepted_steps += 1
                break
            cur_step *= 0.5

        if not accepted:
            if tried_steps > 0 and faulted_steps == tried_steps:
                stopped_all_faulted = True
                print(f"  Line search stopped: all {faulted_steps} steps faulted.")
            else:
                print("  Line search converged (no further feasible decrease).")
            break

        vjp = next_vjp

    f3_1 = eval_craft_force_3d(make_foils(*x), calm=False)
    f3_1_calm = eval_craft_force_3d(make_foils(*x), calm=True)
    if f3_1 is not None:
        if abs(float(f3_1[0]) - fx) > 1e-9 * max(1.0, abs(fx)):
            raise RuntimeError(f"Fixed-pose 6-DOF final F_x mismatch: {f3_1[0]} vs {fx}")
        fz1 = float(f3_1[2])
        fz1_calm = float(f3_1_calm[2])
    else:
        fz1 = fz1_calm = float("nan")

    foil_fz0 = fz0 - fz_bare
    foil_fz1 = fz1 - fz_bare
    foil_fz_vs_calm0 = foil_fz0 - (fz0_calm - fz_bare_calm)
    foil_fz_vs_calm1 = foil_fz1 - (fz1_calm - fz_bare_calm)

    red_craft = (1.0 - fx / fx0) * 100.0
    red_foil = (1.0 - (fx - fx_bare) / (fx0 - fx_bare)) * 100.0
    h0, h1 = history[0], history[-1]
    t_cells_1 = h1["t_max"] * c_root_m / dx
    max_rel = max(c["rel_err"] for c in vjp_fd_checks)
    print(
        f"  => RESULT (coarse dx={dx}m gradient check + unconstrained box-bounded drag descent, no lift constraint):\n"
        f"     VJP/FD max rel_err = {max_rel:.2e} (< 1e-4) | root thickness = {t_cells_0:.2f} -> {t_cells_1:.2f} cells (grid-dependent)\n"
        f"     Params : AoA {h0['aoa_deg']:+.2f} -> {h1['aoa_deg']:+.2f} deg, "
        f"tMax {h0['t_max']:.3f} -> {h1['t_max']:.3f}, camber {h0['camber_max']:.3f} -> {h1['camber_max']:.3f}\n"
        f"     Drag Fx: craft {fx0:.2f} -> {fx:.2f} N (foil+strut {fx0 - fx_bare:.2f} -> {fx - fx_bare:.2f} N)\n"
        f"     Vert Fz: craft {fz0:.2f} -> {fz1:.2f} N (foil+strut dF_z {foil_fz0:+.2f} -> {foil_fz1:+.2f} N; "
        f"foil+strut F_z change relative to calm water {foil_fz_vs_calm0:+.2f} -> {foil_fz_vs_calm1:+.2f} N, not resolved lift)"
    )

    return {
        "history": history,
        "vjp_fd_checks": vjp_fd_checks,
        "fx_bare": float(fx_bare),
        "fz_bare": float(fz_bare),
        "fz0": float(fz0),
        "fz1": float(fz1),
        "foil_fz0": float(foil_fz0),
        "foil_fz1": float(foil_fz1),
        "foil_fz_vs_calm0": float(foil_fz_vs_calm0),
        "foil_fz_vs_calm1": float(foil_fz_vs_calm1),
        "accepted_steps": int(accepted_steps),
        "faulted_steps": int(total_faulted_steps),
        "stopped_all_faulted": bool(stopped_all_faulted),
        "reduction_pct": float(red_craft),
        "foil_reduction_pct": float(red_foil),
        "hull_fn": hull_fn,
        "make_foils": make_foils,
        "bounds": {"lo": lo.tolist(), "hi": hi.tolist()},
        "timing_ms": {"primal": float(tp), "vjp": float(tv)},
    }


def render_foil_png(foil_res: dict, out_path: str) -> None:
    history = foil_res["history"]
    hull_fn = foil_res["hull_fn"]
    fx_bare = foil_res["fx_bare"]
    h0, h1 = history[0], history[-1]

    W_half, H_top = 520, 390
    W_full = 2 * W_half + 10

    # --- Top-Left Panel: Craft Side Profile (y = 0) at Waterline z = 0 ---
    p_tl = np.full((H_top, W_half, 3), 245, dtype=np.uint8)
    x_min, x_max = -1.35, 1.35
    z_min, z_max = -1.18, 0.56
    XX, ZZ = np.meshgrid(np.linspace(x_min, x_max, W_half), np.linspace(z_max, z_min, H_top), indexing="xy")
    p_tl[ZZ > 0.0] = [244, 248, 253]
    p_tl[ZZ <= 0.0] = [210, 234, 249]

    for gx in np.arange(-1.0, 1.1, 0.5):
        ix = int(round((gx - x_min) / (x_max - x_min) * (W_half - 1)))
        p_tl[:, ix] = np.clip(p_tl[:, ix].astype(np.int32) - 10, 0, 255).astype(np.uint8)
    for gz in np.arange(-1.0, 0.5, 0.25):
        iz = int(round((z_max - gz) / (z_max - z_min) * (H_top - 1)))
        p_tl[iz, :] = np.clip(p_tl[iz, :].astype(np.int32) - 10, 0, 255).astype(np.uint8)

    # Evaluate Wigley hull on y = 0 (vectorized)
    phi_hull = np.empty_like(XX)
    for j in range(H_top):
        for i in range(W_half):
            phi_hull[j, i] = hull_fn(float(XX[j, i]), 0.0, float(ZZ[j, i]))
    mh = phi_hull <= 0.0
    p_tl[mh & (ZZ > 0.0)] = [120, 152, 182]
    p_tl[mh & (ZZ <= 0.0)] = [78, 118, 156]
    p_tl[np.abs(phi_hull) < 0.009] = [32, 58, 86]

    # Draw vertical strut rectangle on y = 0 (x in [-0.05, 0.27], z in [-0.79, -0.24])
    def xz_to_px(xv: float, zv: float):
        return (xv - x_min) / (x_max - x_min) * (W_half - 1), (z_max - zv) / (z_max - z_min) * (H_top - 1)

    sx0, sz0 = xz_to_px(-0.05, -0.24)
    sx1, sz1 = xz_to_px(0.24, -0.78)
    p_tl[int(sz0):int(sz1), int(sx0):int(sx1)] = [95, 115, 138]
    draw_line(p_tl, sx0, sz0, sx0, sz1, (35, 50, 68), 2)
    draw_line(p_tl, sx1, sz0, sx1, sz1, (35, 50, 68), 2)

    # Draw initial & optimized T-foil root section on craft profile
    def foil_world_contour(aoa_deg: float, t_max: float, camber_max: float, chord: float = 0.48, x0: float = -0.10, z0: float = -0.78):
        sec = H105(thickness=t_max, camber=camber_max, xCamber=0.62)
        c_pts = sec.contour(80)  # (N, 2) in unit chord [0, 1]
        # Pivot at quarter-chord (0.25, 0.0), rotated by -aoa_deg in (x, z) so +AoA raises LE, lowers TE
        a = math.radians(aoa_deg)
        ca, sa = math.cos(a), math.sin(a)
        dx_s = (c_pts[:, 0] - 0.25) * chord
        dz_s = c_pts[:, 1] * chord
        x_w = x0 + 0.25 * chord + dx_s * ca + dz_s * sa
        z_w = z0 - dx_s * sa + dz_s * ca
        return x_w, z_w

    def fill_poly(img: np.ndarray, xs_px: np.ndarray, ys_px: np.ndarray, color):
        h, w, _ = img.shape
        y_lo = max(0, int(math.floor(np.min(ys_px))))
        y_hi = min(h - 1, int(math.ceil(np.max(ys_px))))
        n = len(xs_px)
        for y_row in range(y_lo, y_hi + 1):
            x_ints = []
            for k in range(n - 1):
                y1, y2 = ys_px[k], ys_px[k + 1]
                if (y1 <= y_row < y2) or (y2 <= y_row < y1):
                    t_r = (y_row - y1) / (y2 - y1)
                    x_ints.append(xs_px[k] + t_r * (xs_px[k + 1] - xs_px[k]))
            x_ints.sort()
            for m in range(0, len(x_ints) - 1, 2):
                xl = max(0, int(math.ceil(x_ints[m])))
                xr = min(w - 1, int(math.floor(x_ints[m + 1])))
                if xr >= xl:
                    img[y_row, xl : xr + 1] = color

    xw0, zw0 = foil_world_contour(h0["aoa_deg"], h0["t_max"], h0["camber_max"])
    xw1, zw1 = foil_world_contour(h1["aoa_deg"], h1["t_max"], h1["camber_max"])
    px0 = (xw0 - x_min) / (x_max - x_min) * (W_half - 1)
    pz0 = (z_max - zw0) / (z_max - z_min) * (H_top - 1)
    px1 = (xw1 - x_min) / (x_max - x_min) * (W_half - 1)
    pz1 = (z_max - zw1) / (z_max - z_min) * (H_top - 1)
    fill_poly(p_tl, px0, pz0, (195, 198, 205))
    fill_poly(p_tl, px1, pz1, (28, 128, 178))
    for k in range(len(px0) - 1):
        if k % 2 == 0:
            draw_line(p_tl, px0[k], pz0[k], px0[k + 1], pz0[k + 1], (105, 108, 118), 2)
    for k in range(len(px1) - 1):
        draw_line(p_tl, px1[k], pz1[k], px1[k + 1], pz1[k + 1], (10, 52, 92), 2)

    iz0 = int(round((z_max - 0.0) / (z_max - z_min) * (H_top - 1)))
    p_tl[iz0 - 1 : iz0 + 2, :] = [20, 115, 185]
    draw_text(p_tl, 12, 10, "Wigley Hull + H105 T-Foil (y=0)", (18, 30, 50), scale=2)
    draw_text(p_tl, 12, 30, "Coarse dx=0.22m, U=1.5 m/s (no lift constraint)", (65, 80, 100), scale=1)
    draw_text(p_tl, 12, iz0 - 14, "z=0", (20, 100, 165), scale=1)
    draw_text(p_tl, 12, H_top - 22, f"Craft Fx: {h0['fx']:.1f} -> {h1['fx']:.1f} N (coarse)", (12, 48, 86), scale=2)

    # --- Top-Right Panel: Zoomed H105 Foil Cross-Section Comparison ---
    p_tr = np.full((H_top, W_half, 3), 250, dtype=np.uint8)
    cx_min, cx_max = -0.14, 1.14
    cz_min, cz_max = -0.34, 0.34
    for gx in np.arange(0.0, 1.05, 0.25):
        ix = int(round((gx - cx_min) / (cx_max - cx_min) * (W_half - 1)))
        p_tr[:, ix] = [232, 236, 242]
    for gz in np.arange(-0.25, 0.26, 0.125):
        iz = int(round((cz_max - gz) / (cz_max - cz_min) * (H_top - 1)))
        p_tr[iz, :] = [232, 236, 242]
    iz_mid = int(round((cz_max - 0.0) / (cz_max - cz_min) * (H_top - 1)))
    p_tr[iz_mid, :] = [200, 210, 222]

    def unit_foil_px(aoa_deg: float, t_max: float, camber_max: float):
        sec = H105(thickness=t_max, camber=camber_max, xCamber=0.62)
        c_pts = sec.contour(120)
        a = math.radians(aoa_deg)
        ca, sa = math.cos(a), math.sin(a)
        dx_s = c_pts[:, 0] - 0.25
        dz_s = c_pts[:, 1]
        xr = 0.25 + dx_s * ca + dz_s * sa
        zr = -dx_s * sa + dz_s * ca
        px = (xr - cx_min) / (cx_max - cx_min) * (W_half - 1)
        pz = (cz_max - zr) / (cz_max - cz_min) * (H_top - 1)
        return px, pz

    ux0, uz0 = unit_foil_px(h0["aoa_deg"], h0["t_max"], h0["camber_max"])
    ux1, uz1 = unit_foil_px(h1["aoa_deg"], h1["t_max"], h1["camber_max"])
    fill_poly(p_tr, ux0, uz0, (222, 225, 232))
    fill_poly(p_tr, ux1, uz1, (48, 142, 192))
    for k in range(len(ux0) - 1):
        if k % 3 != 2:
            draw_line(p_tr, ux0[k], uz0[k], ux0[k + 1], uz0[k + 1], (105, 110, 122), 2)
    for k in range(len(ux1) - 1):
        draw_line(p_tr, ux1[k], uz1[k], ux1[k + 1], uz1[k + 1], (10, 50, 90), 3)

    draw_text(p_tr, 12, 10, "H105 Section: Coarse-Grid Descent", (18, 30, 50), scale=2)
    draw_line(p_tr, 16, 44, 44, 44, (105, 110, 122), 3)
    draw_text(
        p_tr, 52, 38,
        f"Init: AoA={h0['aoa_deg']:+.1f} deg, t={h0['t_max']:.2f}, c={h0['camber_max']:.3f}",
        (80, 86, 98), scale=1,
    )
    draw_line(p_tr, 16, 62, 44, 62, (10, 50, 90), 4)
    draw_text(
        p_tr, 52, 56,
        f"End:  AoA={h1['aoa_deg']:+.2f} deg, t={h1['t_max']:.2f}, c={h1['camber_max']:.3f}",
        (10, 50, 90), scale=1,
    )
    t_c0 = h0["t_max"] * 0.48 / 0.22
    t_c1 = h1["t_max"] * 0.48 / 0.22
    draw_text(p_tr, 12, H_top - 22, f"Root t: {t_c0:.2f} -> {t_c1:.2f} cells (Flow ->)", (18, 86, 125), scale=2)

    # --- Bottom-Left Panel: Drag Convergence Fx(iter) ---
    H_bot = 360
    p_bl = np.full((H_bot, W_half, 3), 252, dtype=np.uint8)
    m_l, m_r, m_t, m_b = 72, 24, 48, 48
    pw, ph = W_half - m_l - m_r, H_bot - m_t - m_b
    it_max = max(1, h1["it"])
    fxs = [h["fx"] for h in history]
    y_lo = math.floor((min(fxs) - 80.0) / 100.0) * 100.0
    y_hi = math.ceil((max(fxs) + 80.0) / 100.0) * 100.0
    if y_hi <= y_lo + 100.0:
        y_hi = y_lo + 200.0

    def to_px_bl(it_v: float, fv: float):
        return m_l + (it_v / it_max) * pw, m_t + (y_hi - fv) / (y_hi - y_lo) * ph

    p_bl[m_t : m_t + ph, m_l : m_l + pw] = [247, 250, 253]
    for tick_f in np.linspace(y_lo, y_hi, 5):
        _, py = to_px_bl(0, tick_f)
        draw_line(p_bl, m_l, py, m_l + pw, py, (226, 232, 240), 1)
        draw_text(p_bl, 8, int(py) - 4, f"{tick_f:5.0f} N", (55, 65, 80), scale=1)
    for it_t in range(0, it_max + 1, max(1, it_max // 5)):
        px, _ = to_px_bl(it_t, y_lo)
        draw_line(p_bl, px, m_t, px, m_t + ph, (226, 232, 240), 1)
        draw_text(p_bl, int(px) - 4, m_t + ph + 10, f"{it_t}", (55, 65, 80), scale=2)
    draw_line(p_bl, m_l, m_t, m_l, m_t + ph, (60, 70, 85), 2)
    draw_line(p_bl, m_l, m_t + ph, m_l + pw, m_t + ph, (60, 70, 85), 2)

    for k in range(len(history) - 1):
        x0, y0 = to_px_bl(history[k]["it"], history[k]["fx"])
        x1, y1 = to_px_bl(history[k + 1]["it"], history[k + 1]["fx"])
        draw_line(p_bl, x0, y0, x1, y1, (220, 88, 26), 3)
    for h in history:
        px, py = to_px_bl(h["it"], h["fx"])
        col = (28, 152, 82) if h["it"] == h1["it"] else (220, 88, 26)
        rad = 6 if h["it"] in (0, h1["it"]) else 4
        draw_circle(p_bl, px, py, rad, col, (40, 40, 45))

    draw_text(p_bl, m_l, 12, "Unconstrained Fx (dx=0.22m)", (18, 30, 50), scale=2)
    bx0, by0 = m_l + pw - 220, m_t + 10
    p_bl[by0 - 4 : by0 + 36, bx0 - 6 : m_l + pw - 6] = [253, 254, 255]
    draw_text(p_bl, bx0, by0, f"Bare Wigley Hull: {fx_bare:.1f} N", (70, 82, 98), scale=1)
    draw_text(p_bl, bx0, by0 + 16, f"Init {h0['fx']:.1f} -> End {h1['fx']:.1f} N", (18, 105, 58), scale=1)
    draw_text(p_bl, m_l + pw // 2 - 48, H_bot - 18, "Iteration", (40, 50, 65), scale=2)

    # --- Bottom-Right Panel: Foil Parameter Trajectories (Normalized to Structural Bounds) ---
    p_br = np.full((H_bot, W_half, 3), 252, dtype=np.uint8)
    p_br[m_t : m_t + ph, m_l : m_l + pw] = [247, 250, 253]
    for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
        py = m_t + (1.0 - frac) * ph
        draw_line(p_br, m_l, py, m_l + pw, py, (226, 232, 240), 1)
        draw_text(p_br, 14, int(py) - 4, f"{int(round(frac * 100)):3d}%", (55, 65, 80), scale=1)
    for it_t in range(0, it_max + 1, max(1, it_max // 5)):
        px = m_l + (it_t / it_max) * pw
        draw_line(p_br, px, m_t, px, m_t + ph, (226, 232, 240), 1)
        draw_text(p_br, int(px) - 4, m_t + ph + 10, f"{it_t}", (55, 65, 80), scale=2)
    draw_line(p_br, m_l, m_t, m_l, m_t + ph, (60, 70, 85), 2)
    draw_line(p_br, m_l, m_t + ph, m_l + pw, m_t + ph, (60, 70, 85), 2)

    lo_b = foil_res["bounds"]["lo"]
    hi_b = foil_res["bounds"]["hi"]
    series = [
        ("AoA", [h["aoa_deg"] for h in history], lo_b[0], hi_b[0], (34, 114, 184), f"AoA: {h0['aoa_deg']:+.1f}->{h1['aoa_deg']:+.2f} deg"),
        ("tMax", [h["t_max"] for h in history], lo_b[1], hi_b[1], (216, 92, 32), f"tMax: {h0['t_max']:.2f}->{h1['t_max']:.2f}"),
        ("camber", [h["camber_max"] for h in history], lo_b[2], hi_b[2], (34, 148, 86), f"camber: {h0['camber_max']:.3f}->{h1['camber_max']:.3f}"),
    ]
    lx0, ly0 = m_l + pw - 210, m_t + 10
    p_br[ly0 - 4 : ly0 + 54, lx0 - 6 : m_l + pw - 6] = [253, 254, 255]
    for s_idx, (_, vals, v_lo, v_hi, col, leg) in enumerate(series):
        pts_xy = [
            (m_l + (history[k]["it"] / it_max) * pw, m_t + (1.0 - (vals[k] - v_lo) / (v_hi - v_lo)) * ph)
            for k in range(len(history))
        ]
        for k in range(len(pts_xy) - 1):
            draw_line(p_br, pts_xy[k][0], pts_xy[k][1], pts_xy[k + 1][0], pts_xy[k + 1][1], col, 3)
        for px, py in pts_xy:
            draw_circle(p_br, px, py, 4, col, (30, 35, 45))
        ly = ly0 + s_idx * 17
        draw_line(p_br, lx0, ly + 3, lx0 + 18, ly + 3, col, 3)
        draw_text(p_br, lx0 + 24, ly, leg, col, scale=1)

    draw_text(p_br, m_l, 12, "Foil Parameters (% of Box)", (18, 30, 50), scale=2)
    draw_text(p_br, m_l + pw // 2 - 48, H_bot - 18, "Iteration", (40, 50, 65), scale=2)

    vsep_top = np.full((H_top, 10, 3), 38, dtype=np.uint8)
    vsep_bot = np.full((H_bot, 10, 3), 38, dtype=np.uint8)
    hsep = np.full((10, W_full, 3), 38, dtype=np.uint8)
    top_row = np.concatenate([p_tl, vsep_top, p_tr], axis=1)
    bot_row = np.concatenate([p_bl, vsep_bot, p_br], axis=1)
    full = np.concatenate([top_row, hsep, bot_row], axis=0)
    write_png_rgb(out_path, full)
    print(f"Saved Demo 4 foil figure  -> {out_path} ({full.shape[1]}x{full.shape[0]} px)")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="End-to-end differentiable 3D hull shape & pose optimization via @grad sk_evolve_two_level_fsi_f64.vjp."
    )
    ap.add_argument(
        "--demo",
        default="all",
        choices=["all", "shape", "trim", "foil", "seakeeping"],
        help="Which demo(s) to run (default: all [shape+trim+foil]; use 'seakeeping' for coupled 6-DOF wave FSI @grad opt)",
    )
    ap.add_argument("--shape-iters", type=int, default=14, help="Max iterations for Demo 1 free-form SDFBrick shape opt")
    ap.add_argument(
        "--precision",
        default="f64",
        choices=["f64", "f32", "f32-polish"],
        help="Precision track for Demo 1 shape opt: f64 (multi-threaded C99), f32 (Metal GPU), or f32-polish (Metal F32 -> MT F64 polish)",
    )
    ap.add_argument("--polish-iters", type=int, default=4, help="Final F64 polish iterations when --precision f32-polish")
    ap.add_argument("--grid", default="24x12x12", help="Fluid mesh dimensions NxMxK for Demo 1 (default: 24x12x12)")
    ap.add_argument("--trim-iters", type=int, default=8, help="Max iterations for Demo 2 two-phase Wigley trim opt")
    ap.add_argument("--seakeeping-iters", type=int, default=10, help="Max iterations for Demo 3 coupled 6-DOF wave FSI opt")
    ap.add_argument("--foil-iters", type=int, default=10, help="Max iterations for Demo 4 3D H105 hydrofoil opt")
    ap.add_argument("--jonswap", action="store_true", help="Use irregular JONSWAP waves in --demo seakeeping")
    ap.add_argument("--buoy-spec", default=None, help="Configure --demo seakeeping JONSWAP/empirical sea from a buoy spectrum file (NDBC .data_spec/.swden, CSV, Spotter/CDIP JSON)")
    ap.add_argument("--swdir", default=None, help="Optional paired NDBC .swdir directional file for --buoy-spec")
    ap.add_argument("--swr1", default=None, help="Optional paired NDBC .swr1 directional spread file for --buoy-spec")
    ap.add_argument("--row-index", type=int, default=0, help="Row index in multi-row NDBC buoy file (default: 0)")
    ap.add_argument("--sea-mode", default="jonswap", choices=["jonswap", "empirical"], help="Buoy spectrum synthesis mode (default: jonswap)")
    ap.add_argument("--hs", type=float, default=0.12, help="JONSWAP significant wave height Hs [m] (default: 0.12)")
    ap.add_argument("--tp", type=float, default=1.45, help="JONSWAP peak period Tp [s] (default: 1.45)")
    ap.add_argument("--gamma", type=float, default=3.3, help="JONSWAP peak enhancement factor gamma (default: 3.3)")
    ap.add_argument("--beta", type=float, default=None, help="Encounter heading beta [deg] (180=head, 135=bow-quartering, 90=beam; overrides buoy direction if set)")
    ap.add_argument("--spread-s", type=float, default=None, help="Longuet-Higgins cos-2s directional spread exponent (default: 8.0 for --jonswap, buoy-derived for --buoy-spec)")
    ap.add_argument("--froude-scale", type=float, default=1.0, help="Froude length scale L_full/L_model for --buoy-spec (default: 1.0)")
    ap.add_argument("--vessel-heading", type=float, default=0.0, help="Vessel compass heading [deg] for directional --buoy-spec (default: 0.0)")
    ap.add_argument("--k-comp", type=int, default=24, help="Number of irregular Airy wave components K (default: 24)")
    ap.add_argument("--jonswap-seeds", type=int, default=2, help="Number of random-phase wave realizations averaged per @grad step (default: 2)")
    ap.add_argument("--seakeeping-steps", type=int, default=55, help="Timesteps per 6-DOF rollout in --demo seakeeping (default: 55)")
    ap.add_argument("--skip-landscape", action="store_true", help="Skip 33-point F_x(trim) sweep in Demo 2 plot")
    ap.add_argument("--rebuild", action="store_true", help="Force recompilation of cached primal & VJP shared libraries")
    ap.add_argument(
        "--check",
        action="store_true",
        help="Fail with non-zero exit if benchmark checks fail (25%% shape, 5%% trim, 10%% seakeeping; foil gates on VJP/FD parity < 1e-4 & >=1 accepted descent step)",
    )
    ap.add_argument(
        "--cache-dir",
        default=_default_cache_dir(),
        help="Private per-user directory to cache compiled primal & VJP C99 shared libraries",
    )
    ap.add_argument(
        "--out-dir",
        default=os.path.join(tempfile.gettempdir(), "laminate_sk_fsi_opt_out"),
        help="Directory for output PNG figures",
    )
    args = ap.parse_args()

    try:
        lam_bin = find_lam_bin(ROOT)
    except RuntimeError:
        lam_bin = None

    if args.demo == "seakeeping":
        sea_cfg = None
        if args.buoy_spec:
            sea_cfg = dict(
                kind="buoy",
                buoy_spec=args.buoy_spec,
                swdir=args.swdir,
                swr1=args.swr1,
                row_index=args.row_index,
                sea_mode=args.sea_mode,
                froude_scale=args.froude_scale,
                vessel_heading=args.vessel_heading,
                beta_deg=args.beta,
                spread_s=args.spread_s,
                k_comp=args.k_comp,
                n_seeds=args.jonswap_seeds,
                steps=args.seakeeping_steps,
            )
        elif args.jonswap:
            sea_cfg = dict(
                kind="jonswap",
                hs=args.hs,
                tp=args.tp,
                gamma=args.gamma,
                beta_deg=135.0 if args.beta is None else args.beta,
                spread_s=8.0 if args.spread_s is None else args.spread_s,
                k_comp=args.k_comp,
                n_seeds=args.jonswap_seeds,
                steps=args.seakeeping_steps,
            )
        elif args.seakeeping_steps != 55:
            sea_cfg = dict(kind="regular", steps=args.seakeeping_steps)
        engine6 = Seakeeping6DofEngine(lam_bin, args.cache_dir, rebuild=args.rebuild)
        sk_res = run_seakeeping_6dof_optimization(engine6, n_iters=args.seakeeping_iters, sea_cfg=sea_cfg)
        render_seakeeping_6dof_png(sk_res, os.path.join(args.out_dir, "seakeeping_6dof_opt.png"))
        if args.check and sk_res["reduction_pct"] <= 10.0:
            raise RuntimeError(f"Expected >10.0% 6-DOF seakeeping reduction, got {sk_res['reduction_pct']:.1f}%")
        print("\nCOUPLED 6-DOF SEAKEEPING @GRAD OPTIMIZATION DEMO PASSED.")
        return 0

    grid_parts = [int(x) for x in args.grid.lower().split("x")]
    if len(grid_parts) != 3 or any(x <= 0 for x in grid_parts):
        raise ValueError(f"Invalid --grid {args.grid!r}; expected NxMxK (e.g. 48x24x24)")
    grid_dims = (grid_parts[0], grid_parts[1], grid_parts[2])

    engine_f64 = None
    engine_f32 = None
    if args.precision in ("f32", "f32-polish"):
        engine_f32 = SeakeepingFsiMetalF32Engine(lam_bin, args.cache_dir, rebuild=args.rebuild)
    if args.precision in ("f64", "f32-polish") or args.demo in ("all", "trim"):
        engine_f64 = SeakeepingFsiEngine(lam_bin, args.cache_dir, rebuild=args.rebuild)

    if args.demo in ("all", "shape"):
        shape_engine = engine_f32 if engine_f32 is not None else engine_f64
        polish_eng = engine_f64 if args.precision == "f32-polish" else None
        polish_n = args.polish_iters if args.precision == "f32-polish" else 0
        shape_res = run_shape_optimization(
            shape_engine, n_iters=args.shape_iters, grid_dims=grid_dims,
            polish_engine=polish_eng, polish_iters=polish_n,
        )
        render_shape_png(shape_res, os.path.join(args.out_dir, "hull_shape_opt.png"))
        if args.check and shape_res["reduction_pct"] <= 25.0:
            raise RuntimeError(f"Expected >25.0% shape drag reduction, got {shape_res['reduction_pct']:.1f}%")

    if args.demo in ("all", "trim"):
        trim_res = run_wigley_trim_optimization(
            engine_f64, n_iters=args.trim_iters, sweep_landscape=(not args.skip_landscape)
        )
        render_trim_png(trim_res, os.path.join(args.out_dir, "wigley_trim_opt.png"))
        if args.check and trim_res["reduction_pct"] <= 5.0:
            raise RuntimeError(f"Expected >5.0% trim drag reduction, got {trim_res['reduction_pct']:.1f}%")

    if args.demo in ("all", "foil"):
        force_engine = Seakeeping6DofEngine(lam_bin, args.cache_dir, rebuild=args.rebuild, load_vjp=False)
        foil_res = run_foil_optimization(engine, n_iters=args.foil_iters, force_engine=force_engine)
        render_foil_png(foil_res, os.path.join(args.out_dir, "foil_shape_opt.png"))
        if args.check:
            max_rel = max(c["rel_err"] for c in foil_res["vjp_fd_checks"])
            if max_rel >= 1e-4:
                raise RuntimeError(f"Expected foil VJP/FD rel_err < 1e-4, got {max_rel:.2e}")
            h0, h1 = foil_res["history"][0], foil_res["history"][-1]
            if not (math.isfinite(h1["fx"]) and math.isfinite(foil_res["fz1"])):
                raise RuntimeError("Non-finite force in Demo 4 foil run")
            if foil_res["stopped_all_faulted"] or foil_res["accepted_steps"] < 1:
                raise RuntimeError(
                    f"Expected at least 1 accepted descent step in Demo 4 "
                    f"(accepted={foil_res['accepted_steps']}, stopped_all_faulted={foil_res['stopped_all_faulted']})"
                )
            if h1["fx"] >= h0["fx"]:
                raise RuntimeError(f"Expected strict drag decrease in Demo 4, got {h0['fx']:.3f} -> {h1['fx']:.3f}")

    print("\nALL DIFFERENTIABLE FSI HULL/POSE/FOIL OPTIMIZATION DEMOS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
