#!/usr/bin/env python3
"""
End-to-end physics validation for `lam_seakeeping`'s upgraded finite-Re differentiable FSI kernel
(`sk_evolve_two_level_fsi_f64` in `lam_seakeeping/seakeeping.lay`).

Compiles `sk_evolve_two_level_fsi_f64` via `lam compile` (C99 `-O3` oracle or Apple Metal GPU) and
verifies three finite-Re hydrodynamic benchmarks on real two-level `SDFBrick` geometries:

  1. Exact Open-Water Freestream Preservation (`chi = 0` => `|F_x| < 1e-12` N across inlet/outlet BCs).
  2. Finite-Re Hydrodynamic Drag Scaling (`F_x ~ U^2`) on a 3D two-level `SDFBrick` sphere across a
     4x speed / ~14x drag sweep (log-log exponent `p` in `[1.80, 2.10]`, vs linear Stokes `p = 1.0`).
  3. Two-Phase 1000:1 Water+Air Free-Surface Wigley Hull Towing (`g = 9.81`, open atmosphere `bc = -2`,
     open inlet/outlet `bc = +1 / -1`): speed-drag scaling and physical heave-draft sensitivity.
"""
from __future__ import annotations

import argparse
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
from sdf_foil_py import Foil3D, lam_params  # noqa: E402


# Discrete BC topology tags matching stdlib/cutcell.lay:
BC_FLUID = 0
BC_WALL = 1
BC_ATMOSPHERE = 2
BC_OPEN_OUTLET = 3
BC_DIRICHLET_INLET = 4

DEFAULT_WAVE = dict(amp=0.0, kx=1.0, ky=0.0, omega0=0.0, omegaE=0.0, phase0=0.0, depth=1.0)
DEFAULT_SEA_COMP = dict(amp=0.0, kx=1.0, ky=0.0, omega0=0.0, omegaE=0.0, phase0=0.0)


def write_f64(path: str, vals) -> None:
    np.asarray(vals, dtype=np.float64).tofile(path)


def read_f64(path: str) -> np.ndarray:
    return np.fromfile(path, dtype=np.float64)


def validate_bc_tag(bc_tag: np.ndarray, dims: tuple[int, int, int]) -> np.ndarray:
    """Validates discrete `bc_tag` shape, enum range, and outer x-min inlet placement."""
    bc_i32 = np.asarray(bc_tag, dtype=np.int32)
    if bc_i32.shape != dims:
        raise ValueError(f"Expected bc_tag shape {dims}, got {bc_i32.shape}")
    if np.any((bc_i32 < BC_FLUID) | (bc_i32 > BC_DIRICHLET_INLET)):
        raise ValueError(f"Invalid bc_tag values outside [{BC_FLUID}..{BC_DIRICHLET_INLET}]")
    if bc_i32.shape[0] > 1 and np.any(bc_i32[1:, :, :] == BC_DIRICHLET_INLET):
        raise ValueError(
            "BC_DIRICHLET_INLET is only supported on the outer x-min face (ix == 0); "
            "found BC_DIRICHLET_INLET at ix > 0"
        )
    return bc_i32


def resolve_wave_and_depth(
    wave: dict | None,
    sea_comps: list[dict] | None,
    sea_enable: int,
    water_depth: float | None = None,
) -> dict:
    """Resolves `SkCutWave` and enforces explicit basin water depth when `sea_enable` is active."""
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
            w = dict(DEFAULT_WAVE, depth=d)
        elif water_depth is not None:
            d = float(water_depth)
            if not (math.isfinite(d) and d > 0.0):
                raise ValueError(f"water_depth must be finite and > 0, got {water_depth}")
            w = dict(DEFAULT_WAVE, depth=d)
        else:
            w = dict(DEFAULT_WAVE)
    else:
        if "depth" not in wave:
            raise ValueError("wave dict must include an explicit positive 'depth'")
        d = float(wave["depth"])
        if not (math.isfinite(d) and d > 0.0):
            raise ValueError(f"wave['depth'] must be finite and > 0, got {wave['depth']}")
        if water_depth is not None and abs(float(water_depth) - d) > 1e-12:
            raise ValueError(
                f"Conflicting water_depth ({water_depth}) and wave['depth'] ({d})"
            )
        w = dict(wave, depth=d)

    if sea_on and sea_comps:
        for idx, c in enumerate(sea_comps):
            if "depth" in c and abs(float(c["depth"]) - w["depth"]) > 1e-12:
                raise ValueError(
                    f"sea_comps[{idx}]['depth'] ({c['depth']}) does not match basin water depth ({w['depth']})"
                )
    return w


def flatten_foil3d(foil: Foil3D) -> list[float]:
    """Flattens one `Foil3D` into 38 f64 scalars matching `SdfFoil3D[F64]` field order."""
    sec = [float(x) for x in lam_params(foil.section_kwargs)]
    assert len(sec) == 13
    return sec + [
        float(foil.span_min),
        float(foil.span_max),
        float(foil.chord_root),
        float(foil.chord_tip),
        float(foil.sweep_tip),
        float(foil.dihedral_tip),
        float(foil.twist_root),
        float(foil.twist_tip),
        float(foil.d_thickness_tip),
        float(foil.d_camber_tip),
        float(foil.tip_radius),
        1.0 if foil.cap_min else 0.0,
        float(foil.mount_origin[0]),
        float(foil.mount_origin[1]),
        float(foil.mount_origin[2]),
        float(foil.mount_quat[0]),
        float(foil.mount_quat[1]),
        float(foil.mount_quat[2]),
        float(foil.mount_quat[3]),
        float(int(foil.sym_axis)),
        float(foil.sym_value),
        float(foil.demi_off),
        float(int(foil.csg_op)),
        float(foil.smooth_k),
        1.0 if foil.active else 0.0,
    ]


def normalize_foils4(foils: list[Foil3D] | None) -> list[Foil3D]:
    """Normalizes an optional list of up to 4 `Foil3D` specs to a 4-element array (padding with inactive slots)."""
    if foils is None:
        return [Foil3D(active=False) for _ in range(4)]
    if len(foils) > 4:
        raise ValueError(f"Expected at most 4 foils, got {len(foils)}")
    return list(foils) + [Foil3D(active=False) for _ in range(4 - len(foils))]


def pack_sk_evolve_input(
    pts: np.ndarray,
    bc_tag: np.ndarray,
    sponge_w: np.ndarray,
    alpha0: np.ndarray,
    vel0: np.ndarray,
    p0: np.ndarray,
    dims: tuple[int, int, int],
    dx: float,
    dt: float,
    steps: int,
    phys: dict,
    brick: dict,
    wave: dict | None = None,
    sea_comps: list[dict] | None = None,
    sea_enable: int = 0,
    water_depth: float | None = None,
    foils: list[Foil3D] | None = None,
    cg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pivot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    demi_off: float = 0.0,
    eps_sdf: float = 0.15,
):
    """Packs binary f64 input vector matching `sk_evolve_two_level_fsi_f64` parameter order."""
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    bc_i32 = validate_bc_tag(bc_tag, dims)
    sp_f64 = np.asarray(sponge_w, dtype=np.float64)
    if sp_f64.shape != dims:
        raise ValueError(f"Expected sponge_w shape {dims}, got {sp_f64.shape}")
    w = resolve_wave_and_depth(wave, sea_comps, sea_enable, water_depth=water_depth)
    comps = [DEFAULT_SEA_COMP] if not sea_comps else sea_comps
    vals = []
    vals.extend(pts.reshape(-1).tolist())
    vals.extend([float(int(t)) for t in bc_i32.reshape(-1)])
    vals.extend(sp_f64.reshape(-1).tolist())
    vals.extend(alpha0.reshape(-1).tolist())
    vals.extend(vel0.reshape(-1).tolist())
    vals.extend(p0.reshape(-1).tolist())
    vals.extend([float(nx), float(ny), float(nz)])
    vals.append(float(dx))
    vals.append(float(dt))
    vals.append(float(steps))
    # SkCutPhysCfg: rhoWater, rhoAir, nu, nuAlpha, gammaBrink, uInf, gravZ, zRef, cAlphaSmooth, pcgMaxIt
    vals.extend([
        float(phys["rhoWater"]),
        float(phys["rhoAir"]),
        float(phys["nu"]),
        float(phys["nuAlpha"]),
        float(phys["gammaBrink"]),
        float(phys["uInf"]),
        float(phys["gravZ"]),
        float(phys.get("zRef", 0.0)),
        float(phys.get("cAlphaSmooth", 0.0)),
        float(phys["pcgMaxIt"]),
    ])
    # SkCutWave: ((amp, (kx, ky)), ((omega0, omegaE), (phase0, depth)))
    vals.extend([
        float(w["amp"]), float(w["kx"]), float(w["ky"]),
        float(w["omega0"]), float(w["omegaE"]),
        float(w["phase0"]), float(w["depth"]),
    ])
    # seaComps: Buf[SkCutSeaComp, K] where SkCutSeaComp = ((amp, (kx, ky)), (omega0, (omegaE, phase0)))
    for c in comps:
        vals.extend([
            float(c["amp"]), float(c["kx"]), float(c["ky"]),
            float(c["omega0"]), float(c["omegaE"]), float(c["phase0"]),
        ])
    vals.append(float(int(sea_enable)))
    vals.extend(brick["pool_f64"].tolist())
    vals.extend([float(int(s)) for s in brick["slots"]])
    vals.extend(brick["coarse_f64"].tolist())
    fnx, fny, fnz = brick["fine_dims"]
    bdx, bdy, bdz = brick["block_dims"]
    cnx, cny, cnz = brick["coarse_dims"]
    # SdfTwoLevelDims: fineDims(3), blockSize(1), blockDims(3), coarseDims(3), symAxis(1)
    vals.extend([
        float(fnx), float(fny), float(fnz),
        float(brick["block_size"]),
        float(bdx), float(bdy), float(bdz),
        float(cnx), float(cny), float(cnz),
        float(brick["sym_axis"]),
    ])
    # SdfTwoLevelGeom: fineOrigin(3), fineSpacing(3), coarseOrigin(3), coarseSpacing(3), symValue(1)
    vals.extend([float(x) for x in brick["fine_origin"]])
    vals.extend([float(x) for x in brick["fine_spacing"]])
    vals.extend([float(x) for x in brick["coarse_origin"]])
    vals.extend([float(x) for x in brick["coarse_spacing"]])
    vals.append(float(brick["sym_value"]))
    # SdfPose: cg(3), pivot(3), quat(4), demihullOffset(1)
    vals.extend([
        float(cg[0]), float(cg[1]), float(cg[2]),
        float(pivot[0]), float(pivot[1]), float(pivot[2]),
        float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
        float(demi_off),
    ])
    # Arr[SdfFoil3D[F64], 4]: 4 x 38 scalars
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
    return vals, dim_map


def pack_vof3_evolve_input(
    pts: np.ndarray,
    bc_tag: np.ndarray,
    alpha0: np.ndarray,
    vel: np.ndarray,
    dims: tuple[int, int, int],
    dx: float,
    dt: float,
    diff: float,
    c_alpha_smooth: float,
    steps: int,
    brick: dict,
    cg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pivot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    demi_off: float = 0.0,
    eps_sdf: float = 0.15,
):
    """Packs binary f64 input vector matching `vof3_evolve_two_level_f64` parameter order."""
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    bc_i32 = validate_bc_tag(bc_tag, dims)
    vals = []
    vals.extend(pts.reshape(-1).tolist())
    vals.extend([float(int(t)) for t in bc_i32.reshape(-1)])
    vals.extend(alpha0.reshape(-1).tolist())
    vals.extend(vel.reshape(-1).tolist())
    vals.extend([float(nx), float(ny), float(nz)])
    vals.extend([float(dx), float(dt), float(diff), float(c_alpha_smooth), float(steps)])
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
    vals.extend([float(x) for x in brick["fine_origin"]])
    vals.extend([float(x) for x in brick["fine_spacing"]])
    vals.extend([float(x) for x in brick["coarse_origin"]])
    vals.extend([float(x) for x in brick["coarse_spacing"]])
    vals.append(float(brick["sym_value"]))
    vals.extend([
        float(cg[0]), float(cg[1]), float(cg[2]),
        float(pivot[0]), float(pivot[1]), float(pivot[2]),
        float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
        float(demi_off),
    ])
    vals.append(float(eps_sdf))
    dim_map = {
        "N": n_cells,
        "P": len(brick["pool_f64"]),
        "S": len(brick["slots"]),
        "C": len(brick["coarse_f64"]),
    }
    return vals, dim_map


_VOF_FIELD_DIAG_LAY = """
package cfd.vof_diag

import stdlib.core.*
import stdlib.vec.*
import stdlib.stencil3d.*
import stdlib.waves.*
import stdlib.cutcell.*

case class VofDiagState[N](
  alpha: Buf[F64, N],
  vel:   Buf[Vec3[F64], N],
  p:     Buf[F64, N],
)

case class VofDiagPhys(
  rhoWater:     F64,
  rhoAir:       F64,
  nu:           F64,
  nuAlpha:      F64,
  gammaBrink:   F64,
  uInf:         F64,
  gravZ:        F64,
  zRef:         F64,
  cAlphaSmooth: F64,
  pcgMaxIt:     I32,
)

type VofDiagWave = ((F64, Complex[F64]), (Complex[F64], Complex[F64]))

kernel def vof_diag_two_phase_alpha[N](
  pts:      Buf[Vec3[F64], N],
  bcTag:    Buf[I32, N],
  spongeW:  Buf[F64, N],
  chiIn:    Buf[F64, N],
  alpha0:   Buf[F64, N],
  vel0:     Buf[Vec3[F64], N],
  p0:       Buf[F64, N],
  dims:     (I32, I32, I32),
  dx:       F64,
  dt:       F64,
  steps:    I32,
  phys:     VofDiagPhys,
  wave:     VofDiagWave,
): Buf[F64, N] = {
  val isXMin = spongeW.map { _ => 1.0 }.view.shift3d(dims, (-1, 0, 0), Halo.Zero).map { w => 1.0 - w }.toBuf
  val fm: Buf[F64, N] = bcTag.map { tag => cutIsFluidDom(tag) }
  val nw: Buf[F64, N] = bcTag.map { tag => cutNotWall(tag) }
  val inMask = bcTag.view.zip(isXMin.view).map { (tag, xm) =>
    val isIn: F64 = cutIsDirichletInlet(tag)
    xm * isIn
  }.toBuf
  val outMask: Buf[F64, N] = bcTag.map { tag => cutIsOpenOutlet(tag) }
  val pFree = fm.view.zip(outMask.view).map { (f, om) => f * (1.0 - om) }.toBuf
  val spWave = spongeW.view.zip(fm.view).map { (w, fi) => fi * cutSpongeWaveWeight(w) }.toBuf
  val spCalm = spongeW.view.zip(fm.view).map { (w, fi) => fi * cutSpongeCalmWeight(w) }.toBuf
  val chi = chiIn.view.zip(fm.view).map { (c, f) => c * f }.toBuf

  val invDx = 1.0 / dx
  val inv2Dx = 0.5 / dx
  val invDx2 = invDx * invDx
  val sigmaReg = 1.0e-10 * invDx2 / phys.rhoWater
  val dPin = invDx2 / phys.rhoWater

  val fmNbr = cutNbrPairs(fm, dims)
  val ap = cutFaceApertures(chi, fm, dims)
  val apP = cutFaceApertures(chi, nw, dims)
  val gScale = cutGradScale(nw, dims)
  val gScaleFm = cutGradScale(fm, dims)

  val nwXm = nw.view.shift3d(dims, (-1, 0, 0), Halo.Zero)
  val inFluxW = inMask.view.zip(nwXm).zip(chi.view).map { (imn, ci) =>
    val (im, nwm) = imn
    im * (1.0 - nwm) * (1.0 - ci) * phys.uInf
  }.toBuf

  val brinkDenom = chi.map { ci => 1.0 + dt * phys.gammaBrink * ci }
  val zBuf = pts.map { pt => pt.z - phys.zRef }
  val gzFace = cutFaceGz(zBuf, dims, phys.gravZ)
  val alphaCalm = zBuf.map { zRel => waveAlphaSmooth(zRel, 0.0, dx) }

  val t0: F64 = 0.0
  val (stFinal, _) = Solver.evolve((VofDiagState(alpha0, vel0, p0), t0), steps, 3) { stT =>
    val (st, tCur) = stT
    val tNext = tCur + dt
    val a = st.alpha
    val u = st.vel
    val p = st.p

    val uxBuf = u.map { v => v.x }
    val uyBuf = u.map { v => v.y }
    val uzBuf = u.map { v => v.z }
    val faceU = cutFaceVelComps(uxBuf, uyBuf, uzBuf, dims)

    val wDepth = wave._2._2.im
    val waveTarget = pts.view.zip(zBuf.view).zip(spWave.view).map { (pz, sw) =>
      val (pt, zRel) = pz
      if (sw > 0.0) {
        val wAmp = wave._1._1
        val wKx = wave._1._2.re
        val wKy = wave._1._2.im
        val wOm0 = wave._2._1.re
        val wOmE = wave._2._1.im
        val wPh0 = wave._2._2.re
        val wK = (wKx.sq + wKy.sq + 1.0e-12).sqrt
        val psi = wKx * pt.x + wKy * pt.y - (wPh0 + wOmE * tNext)
        val cp = psi.cos
        val sp = psi.sin
        val etaP = wAmp * cp + 0.5 * wK * wAmp.sq * (2.0 * cp.sq - 1.0)
        val aWave = waveAlphaSmooth(zRel, etaP, dx)
        val (epm, den) = waveVertProfileSmooth(zRel, etaP, wK, wDepth)
        val uOrb = wAmp * wOm0 * ((epm.re + epm.im) / den.re) * cp
        val velP = Vec3(
          phys.uInf + uOrb * (wKx / wK),
          uOrb * (wKy / wK),
          wAmp * wOm0 * ((epm.re - epm.im) / den.re) * sp,
        )
        val prghP = phys.rhoWater * phys.gravZ * etaP * ((epm.re + epm.im) / den.im) * aWave
        (aWave, (velP, prghP))
      } else {
        (0.0, (Vec3(0.0, 0.0, 0.0), 0.0))
      }
    }.toBuf

    val advA = cutAdvectUpwind(a, faceU, ap, dims, invDx)
    val divC = cutVofCompressDiv(a, u, ap, gScaleFm, dims, invDx, phys.cAlphaSmooth)
    val lapA = cutLapFromAp(a, ap, dims, invDx2)
    val alphaNext = a.view.zip(alpha0.view).zip(advA.view.zip(divC.view).zip(lapA.view))
      .zip(waveTarget.view.zip(alphaCalm.view))
      .zip(spWave.view.zip(spCalm.view))
      .zip(fm.view.zip(inMask.view))
      .map { (rest, fmi) =>
        val ((((ai, a0i), ((adva, dc), la)), (wt, ac)), (sw, sc)) = rest
        val (fi, im) = fmi
        val aStep = ai + dt * fi * (-adva - dc + phys.nuAlpha * la)
        val aSp1 = lerp(aStep, wt._1, sw)
        val aSp2 = lerp(aSp1, ac, sc)
        im * a0i + (1.0 - im) * aSp2
      }.toBuf

    val advUx = cutAdvectUpwind(uxBuf, faceU, ap, dims, invDx)
    val advUy = cutAdvectUpwind(uyBuf, faceU, ap, dims, invDx)
    val advUz = cutAdvectUpwind(uzBuf, faceU, ap, dims, invDx)
    val lapUx = cutLapFromAp(uxBuf, ap, dims, invDx2)
    val lapUy = cutLapFromAp(uyBuf, ap, dims, invDx2)
    val lapUz = cutLapFromAp(uzBuf, ap, dims, invDx2)

    val velStar = u.view
      .zip(advUx.view.zip(advUy.view).zip(advUz.view))
      .zip(lapUx.view.zip(lapUy.view).zip(lapUz.view))
      .zip(chi.view.zip(brinkDenom.view))
      .zip(waveTarget.view.zip(spWave.view.zip(spCalm.view)))
      .zip(fm.view.zip(inMask.view))
      .map { (rest, fmi) =>
        val (((((ui, ((ax, ay), az)), ((lx, ly), lz)), (ci, den)), (wt, (sw, sc)))) = rest
        val (fi, im) = fmi
        val vPred = Vec3(
          fi * (ui.x + dt * (-ax + phys.nu * lx)) / den,
          fi * (ui.y + dt * (-ay + phys.nu * ly)) / den,
          fi * (ui.z + dt * (-az + phys.nu * lz)) / den,
        )
        val vWave = wt._2._1 * (1.0 - ci)
        val vCalm = Vec3((1.0 - ci) * phys.uInf, 0.0, 0.0)
        val vSp = vPred.lerpTo(vWave, sw).lerpTo(vCalm, sc)
        Vec3(
          im * vCalm.x + (1.0 - im) * vSp.x,
          (1.0 - im) * vSp.y,
          (1.0 - im) * vSp.z,
        )
      }.toBuf

    val rhoPhys = alphaNext.map { ai =>
      phys.rhoAir + (phys.rhoWater - phys.rhoAir) * ai.clamp(0.0, 1.0)
    }
    val rhoEff = rhoPhys.view.zip(brinkDenom.view).map { (r, den) => r * den }.toBuf

    val beta = cutFaceMobility(rhoEff, apP, fmNbr, dims)
    val buoy = cutFaceBuoyancy(rhoPhys, fmNbr, gzFace, dims)
    val rhs = cutPrghRhs(velStar, pFree, inFluxW, apP, beta, buoy, fmNbr, dims, invDx, dt)
    val mgL0 = cutMgBuildLevel0Zero(pFree, beta, dims, invDx2, sigmaReg, dPin)
    val mgL1 = cutMgCoarsen(mgL0)
    val mgL2 = cutMgCoarsen(mgL1)

    val pGuess = p.view.zip(pFree.view).map { (pi, pf) => pi * pf }.toBuf
    val pSolved = Solver.pcg(rhs, pGuess, 1.0e-10, phys.pcgMaxIt)(
      operator = { v => cutPoissonApply(v, pFree, beta, dims, invDx2, sigmaReg, dPin) },
      precond = { r => cutMgVcycle3(mgL0, mgL1, mgL2, r, 0) },
    )
    val pNext = pSolved.view.zip(pFree.view).zip(waveTarget.view).zip(spWave.view.zip(spCalm.view))
      .map { (pwt, swc) =>
        val ((pi, pf), wt) = pwt
        val (sw, sc) = swc
        val pBase = pi * pf
        val pSp = lerp(lerp(pBase, wt._2._2, sw), 0.0, sc)
        pSp * pf
      }.toBuf

    val velNext = cutPrghVelCorrectView(velStar, pNext, gScale, beta, buoy, fm, dims, inv2Dx, dt)
      .zip(waveTarget.view.zip(spWave.view.zip(spCalm.view)))
      .zip(chi.view.zip(inMask.view))
      .map { (vcw, cim) =>
        val (vc, (wt, (sw, sc))) = vcw
        val (ci, im) = cim
        val vWave = wt._2._1 * (1.0 - ci)
        val vCalm = Vec3((1.0 - ci) * phys.uInf, 0.0, 0.0)
        val vSp = vc.lerpTo(vWave, sw).lerpTo(vCalm, sc)
        Vec3(
          im * vCalm.x + (1.0 - im) * vSp.x,
          (1.0 - im) * vSp.y,
          (1.0 - im) * vSp.z,
        )
      }.toBuf

    (VofDiagState(alphaNext, velNext, pNext), tNext)
  }

  stFinal.alpha
}
"""


def make_grid_pts(nx: int, ny: int, nz: int, dx: float):
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5 - 0.5 * ny) * dx
    zs = (np.arange(nz) + 0.5 - 0.5 * nz) * dx
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).astype(np.float64)
    return X, Y, Z, pts


def bake_sphere_brick(radius: float):
    sphere_fn = lambda x, y, z: math.sqrt(x * x + y * y + z * z) - radius
    return build_two_level_brick_py(
        exact_fn=sphere_fn,
        fine_dims=(16, 10, 16),
        fine_origin=(-1.5 * radius, 0.0, -1.5 * radius),
        fine_spacing=(3.0 * radius / 15.0, 1.5 * radius / 9.0, 3.0 * radius / 15.0),
        coarse_dims=(9, 6, 9),
        coarse_origin=(-3.0 * radius, 0.0, -3.0 * radius),
        coarse_spacing=(6.0 * radius / 8.0, 3.0 * radius / 5.0, 6.0 * radius / 8.0),
        block_size=2,
        band=0.5 * radius,
        sym_axis=1,
        sym_value=0.0,
    )


def bake_empty_brick():
    # Strictly positive SDF (+10 m everywhere) => chi === 0 everywhere
    empty_fn = lambda x, y, z: 10.0
    return build_two_level_brick_py(
        exact_fn=empty_fn,
        fine_dims=(4, 4, 4),
        fine_origin=(-1.0, 0.0, -1.0),
        fine_spacing=(0.5, 0.5, 0.5),
        coarse_dims=(4, 4, 4),
        coarse_origin=(-2.0, 0.0, -2.0),
        coarse_spacing=(1.0, 1.0, 1.0),
        block_size=2,
        band=0.1,
        sym_axis=1,
        sym_value=0.0,
    )


def bake_wigley_brick(L: float, B: float, T: float):
    hull_fn = lambda x, y, z: analytic_wigley_phi_body(x, y, z, L, B, T, 0.15 * L, 0.25 * T)
    return build_two_level_brick_py(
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate finite-Re hydrodynamics of sk_evolve_two_level_fsi_f64.")
    ap.add_argument("--backend", default="c", choices=["c", "metal"], help="Compiled backend (default: c)")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    print(f"Using Laminate CLI: {lam_bin} (backend={args.backend})")

    with tempfile.TemporaryDirectory(prefix="sk_fsi_val_") as work_dir:
        kdir = os.path.join(work_dir, "sk_evolve_two_level_fsi_f64")
        compile_kernel(
            lam_bin,
            os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay"),
            "sk_evolve_two_level_fsi_f64",
            kdir,
            dims="",
            io_dtype="f64",
            allow_cli_dims=True,
            build_metal=(args.backend == "metal"),
        )
        bin_path = os.path.join(kdir, "bench_metal" if args.backend == "metal" else "bench_c")

        def run_fsi(
            pts, bc_tag, sponge_w, alpha0, vel0, p0, dims, dx, dt, steps, phys, brick, cg, eps_sdf,
            wave=None, sea_comps=None, sea_enable=0, water_depth=None, foils=None,
        ):
            vals, dim_map = pack_sk_evolve_input(
                pts, bc_tag, sponge_w, alpha0, vel0, p0, dims, dx, dt, steps, phys, brick,
                wave=wave, sea_comps=sea_comps, sea_enable=sea_enable, water_depth=water_depth,
                foils=foils, cg=cg, eps_sdf=eps_sdf,
            )
            in_b = os.path.join(kdir, "in.bin")
            out_b = os.path.join(kdir, "out.bin")
            write_f64(in_b, vals)
            cmd = [bin_path, in_b, out_b, "1"] + [f"{k}={v}" for k, v in dim_map.items()]
            t0 = time.perf_counter()
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            ms = (time.perf_counter() - t0) * 1000.0
            m = re.search(r"fault=0x([0-9a-fA-F]+)", res.stdout)
            flt = int(m.group(1), 16) if m else 0
            out = read_f64(out_b)
            assert flt == 0, f"Kernel reported fault=0x{flt:x}"
            assert math.isfinite(out[0]), f"Non-finite F_x={out[0]}"
            return float(out[0]), ms

        # ------------------------------------------------------------------
        # 1. Exact Open-Water Uniform Freestream Preservation
        # ------------------------------------------------------------------
        print("\n=== Test 1: Open-Water Uniform Freestream Preservation (chi = 0) ===")
        nx, ny, nz = 12, 6, 6
        dx = 0.25
        _, _, _, pts = make_grid_pts(nx, ny, nz, dx)
        bc_tag = np.full((nx, ny, nz), BC_FLUID, dtype=np.int32)
        bc_tag[0, :, :] = BC_DIRICHLET_INLET
        bc_tag[-1, :, :] = BC_OPEN_OUTLET
        sponge_zero = np.zeros((nx, ny, nz), dtype=np.float64)
        empty_brick = bake_empty_brick()
        for U in (0.5, 1.5):
            alpha0 = np.ones((nx, ny, nz), dtype=np.float64)
            vel0 = np.zeros((nx, ny, nz, 3), dtype=np.float64)
            vel0[..., 0] = U
            p0 = np.zeros((nx, ny, nz), dtype=np.float64)
            phys = dict(
                rhoWater=1000.0, rhoAir=1.2, nu=1e-3, nuAlpha=1e-4,
                gammaBrink=500.0, uInf=U, gravZ=0.0, pcgMaxIt=120,
            )
            fx, ms = run_fsi(
                pts, bc_tag, sponge_zero, alpha0, vel0, p0, (nx, ny, nz), dx, 0.02, 30, phys, empty_brick, (0.0, 0.0, 0.0), 0.2
            )
            print(f"  U={U:.2f} m/s: F_x = {fx:.3e} N ({ms:.1f} ms)")
            assert abs(fx) < 1e-12, f"Freestream preservation violated: |F_x|={abs(fx)}"
        print("  PASS: Exact freestream preservation (|F_x| < 1e-12 N)")

        # ------------------------------------------------------------------
        # 2. Finite-Re Hydrodynamic Drag Scaling (F_x ~ U^2) on 3D SDFBrick Sphere
        # ------------------------------------------------------------------
        print("\n=== Test 2: Finite-Re Hydrodynamic Drag Scaling (F_x ~ U^2, Two-Level SDFBrick Sphere) ===")
        nx, ny, nz = 28, 16, 16
        dx = 0.15
        X, Y, Z, pts = make_grid_pts(nx, ny, nz, dx)
        bc_tag = np.full((nx, ny, nz), BC_FLUID, dtype=np.int32)
        bc_tag[0, :, :] = BC_DIRICHLET_INLET
        bc_tag[-1, :, :] = BC_OPEN_OUTLET
        sponge_zero = np.zeros((nx, ny, nz), dtype=np.float64)
        R = 0.30
        xc = 9.0 * dx
        eps_sdf = 1.0 * dx
        sphere_brick = bake_sphere_brick(R)
        a_ref = math.pi * R * R
        rho_w = 1000.0
        nu = 1e-4
        dt = 0.02

        speeds = [0.50, 1.00, 1.50, 2.00]
        fxs = []
        cds = []
        for U in speeds:
            steps = int(round(3.6 / (U * dt)))  # fixed convective travel L_conv = 3.6 m (12 R)
            alpha0 = np.ones((nx, ny, nz), dtype=np.float64)
            # Smooth initial velocity outside sphere
            r_dist = np.sqrt((X - xc) ** 2 + Y ** 2 + Z ** 2)
            t_chi = np.clip((eps_sdf - (r_dist - R)) / (2.0 * eps_sdf), 0.0, 1.0)
            chi_init = t_chi * t_chi * (3.0 - 2.0 * t_chi)
            vel0 = np.zeros((nx, ny, nz, 3), dtype=np.float64)
            vel0[..., 0] = U * (1.0 - chi_init)
            p0 = np.zeros((nx, ny, nz), dtype=np.float64)
            phys = dict(
                rhoWater=rho_w, rhoAir=1.2, nu=nu, nuAlpha=1e-4,
                gammaBrink=500.0, uInf=U, gravZ=0.0, pcgMaxIt=160,
            )
            fx, ms = run_fsi(
                pts, bc_tag, sponge_zero, alpha0, vel0, p0, (nx, ny, nz), dx, dt, steps, phys,
                sphere_brick, (xc, 0.0, 0.0), eps_sdf,
            )
            cd = fx / (0.5 * rho_w * U * U * a_ref)
            re_num = U * (2.0 * R) / nu
            fxs.append(fx)
            cds.append(cd)
            print(
                f"  U={U:4.2f} m/s  Re={re_num:6.0f}  steps={steps:3d}  "
                f"F_x={fx:9.3f} N  C_D={cd:.3f}  ({ms:.0f} ms)"
            )
        slope, _ = np.polyfit(np.log(speeds), np.log(fxs), 1)
        cd_spread = (max(cds) - min(cds)) / np.mean(cds) * 100.0
        print(f"  => Fitted power-law exponent p in F_x ~ U^p : p = {slope:.4f} (C_D spread = {cd_spread:.1f}%)")
        assert 1.80 <= slope <= 2.10, f"Expected quadratic finite-Re drag scaling (p in [1.80, 2.10]), got p={slope:.4f}"
        assert cd_spread < 15.0, f"Expected nearly constant C_D across speed sweep, got spread={cd_spread:.1f}%"
        print("  PASS: Finite-Re quadratic drag scaling F_x ~ U^2 verified!")

        # ------------------------------------------------------------------
        # 3. Two-Phase 1000:1 Water+Air Free-Surface Wigley Hull Towing & Incident Waves
        # ------------------------------------------------------------------
        print("\n=== Test 3: Two-Phase 1000:1 Water+Air Free-Surface Wigley Hull Towing (g = 9.81) ===")
        nx, ny, nz = 24, 12, 12
        dx = 0.25
        X, Y, Z, pts = make_grid_pts(nx, ny, nz, dx)
        bc_tag = np.full((nx, ny, nz), BC_FLUID, dtype=np.int32)
        bc_tag[0, :, :] = BC_DIRICHLET_INLET
        bc_tag[-1, :, :] = BC_OPEN_OUTLET
        bc_tag[:, :, -1] = BC_ATMOSPHERE
        sponge_zero = np.zeros((nx, ny, nz), dtype=np.float64)
        L, B, T = 2.0, 0.40, 0.40
        xc = 2.25
        eps_sdf = 1.0 * dx
        wigley_brick = bake_wigley_brick(L, B, T)
        grav_z = 9.81

        def run_wigley(
            U: float, heave_z: float, steps: int = 80, nu_alpha: float = 1e-3, z_shift: float = 0.0,
            sponge_w=None, wave=None, sea_comps=None, sea_enable: int = 0, water_depth: float | None = None,
            foils: list[Foil3D] | None = None, c_alpha_smooth: float = 0.0,
        ):
            pts_s = pts.copy()
            pts_s[..., 2] += z_shift
            alpha0 = (pts_s[..., 2] <= z_shift).astype(np.float64)
            alpha0[:, :, -1] = 0.0
            vel0 = np.zeros((nx, ny, nz, 3), dtype=np.float64)
            vel0[..., 0] = U * (bc_tag != BC_ATMOSPHERE)
            # Piezometric p_rgh = p + rho * g * (z - zRef) starts identically at 0 in flat hydrostatic water!
            p0 = np.zeros((nx, ny, nz), dtype=np.float64)
            phys = dict(
                rhoWater=rho_w, rhoAir=1.2, nu=1e-3, nuAlpha=nu_alpha,
                gammaBrink=400.0, uInf=U, gravZ=grav_z, zRef=z_shift,
                cAlphaSmooth=c_alpha_smooth, pcgMaxIt=160,
            )
            sp = sponge_zero if sponge_w is None else sponge_w
            return run_fsi(
                pts_s, bc_tag, sp, alpha0, vel0, p0, (nx, ny, nz), dx, 0.02, steps, phys,
                wigley_brick, (xc, 0.0, heave_z + z_shift), eps_sdf,
                wave=wave, sea_comps=sea_comps, sea_enable=sea_enable, water_depth=water_depth,
                foils=foils,
            )

        # Also check exact hydrostatic rest (U = 0, nuAlpha = 0) with open inlet/outlet/atmosphere & g = 9.81!
        fx_rest, ms_rest = run_wigley(0.0, heave_z=0.0, steps=20, nu_alpha=0.0)
        fx_u1, ms1 = run_wigley(1.0, heave_z=0.0, steps=90)
        fx_u15, ms15 = run_wigley(1.5, heave_z=0.0, steps=60)
        fx_heave, msh = run_wigley(1.0, heave_z=0.12, steps=90)
        # Shifted-waterline invariance check (z_ref = +0.75 m, e.g. z in [0, H] with still water at z = 0.75):
        fx_rest_shift, _ = run_wigley(0.0, heave_z=0.0, steps=20, nu_alpha=0.0, z_shift=0.75)
        fx_u1_shift, _ = run_wigley(1.0, heave_z=0.0, steps=90, z_shift=0.75)
        ratio_u = fx_u15 / fx_u1
        print(f"  U=0.00 m/s, heave= 0.00 m (hydrostatic rest): F_x = {fx_rest:.3e} N ({ms_rest:.0f} ms)")
        print(f"  U=0.00 m/s, zRef=+0.75 m (shifted rest):      F_x = {fx_rest_shift:.3e} N (|dFx| = {abs(fx_rest_shift - fx_rest):.2e})")
        print(f"  U=1.00 m/s, heave= 0.00 m: F_x = {fx_u1:9.3f} N ({ms1:.0f} ms)")
        print(f"  U=1.00 m/s, zRef=+0.75 m:  F_x = {fx_u1_shift:9.3f} N (|dFx| = {abs(fx_u1_shift - fx_u1):.2e})")
        print(f"  U=1.50 m/s, heave= 0.00 m: F_x = {fx_u15:9.3f} N ({ms15:.0f} ms)  [ratio = {ratio_u:.2f}x, U^2 = 2.25x]")
        print(f"  U=1.00 m/s, heave=+0.12 m: F_x = {fx_heave:9.3f} N ({msh:.0f} ms)  [dFx = {fx_heave - fx_u1:+.3f} N]")
        # epsU = 1e-6 smooth-upwind regularization introduces O(1e-4 N) residual (~1e-6 of towing drag)
        assert abs(fx_rest) < 1e-2, f"Expected hydrostatic rest |F_x| < 1e-2 N, got {fx_rest}"
        assert abs(fx_rest_shift - fx_rest) < 1e-9, f"Shifted-waterline rest drift: {fx_rest_shift} vs {fx_rest}"
        assert abs(fx_u1_shift - fx_u1) < 1e-9, f"Shifted-waterline towing drift: {fx_u1_shift} vs {fx_u1}"
        assert fx_u1 > 0.0 and fx_u15 > fx_u1 * 1.8, f"Expected superlinear Wigley towing drag, got ratio={ratio_u:.2f}"
        assert fx_heave < fx_u1, f"Expected raising hull (+heave) to reduce drag, got {fx_heave} vs {fx_u1}"
        print("  PASS: Two-phase 1000:1 free-surface Wigley hull hydrostatic rest, zRef shift invariance, towing & heave sensitivity verified!")

        # ------------------------------------------------------------------
        # 4. Decoupled Wave-Maker & Calm-Beach Sponge Relaxation (`spongeW != 0`)
        # ------------------------------------------------------------------
        print("\n=== Test 4: Decoupled (bcTag, spongeW) Incident Stokes Wave-Maker + Absorbing Beach ===")
        sponge_wave = np.zeros((nx, ny, nz), dtype=np.float64)
        for ix in range(1, 5):
            sponge_wave[ix, :, :] = ((5.0 - ix) / 4.0) ** 2   # smooth inlet wave-maker ramp
        for ix in range(nx - 4, nx - 1):
            sponge_wave[ix, :, :] = -(((ix - (nx - 5.0)) / 3.0) ** 2)  # smooth calm absorbing beach
        w_kx = 2.0 * math.pi / 3.0
        w_om0 = math.sqrt(grav_z * w_kx * math.tanh(w_kx * 1.5))
        wave_head = dict(
            amp=0.08, kx=w_kx, ky=0.0,
            omega0=w_om0, omegaE=w_om0 + w_kx * 1.0,
            phase0=0.0, depth=1.5,
        )
        wave_zero = dict(wave_head, amp=0.0)
        fx_calm_sp, ms_cs = run_wigley(1.0, heave_z=0.0, steps=60, sponge_w=sponge_wave, wave=wave_zero)
        fx_wave_p0, ms_w0 = run_wigley(1.0, heave_z=0.0, steps=60, sponge_w=sponge_wave, wave=wave_head)
        fx_wave_pi, ms_wpi = run_wigley(
            1.0, heave_z=0.0, steps=60, sponge_w=sponge_wave, wave=dict(wave_head, phase0=math.pi)
        )
        print(f"  Calm sponge (amp=0.00 m):          F_x = {fx_calm_sp:9.3f} N ({ms_cs:.0f} ms)")
        print(f"  Incident wave (amp=0.08, phi=0):   F_x = {fx_wave_p0:9.3f} N ({ms_w0:.0f} ms)")
        print(f"  Incident wave (amp=0.08, phi=pi):  F_x = {fx_wave_pi:9.3f} N ({ms_wpi:.0f} ms)")
        assert abs(fx_wave_p0 - fx_calm_sp) > 1.0, "Expected incident wave forcing to perturb hull F_x"
        assert abs(fx_wave_p0 - fx_wave_pi) > 1.0, "Expected opposite wave phases (0 vs pi) to produce distinct F_x"
        print("  PASS: Decoupled (bcTag, spongeW) wave-maker & beach relaxation verified!")

        # ------------------------------------------------------------------
        # 5. Hybrid Two-Level Wigley Hull + Analytic 3D H105 Hydrofoil & T-Strut
        # ------------------------------------------------------------------
        print("\n=== Test 5: Hybrid Two-Level Wigley Hull + Analytic 3D H105 T-Foil & Strut ===")
        q_strut = (math.cos(-0.25 * math.pi), math.sin(-0.25 * math.pi), 0.0, 0.0)
        def make_tfoil(thickness: float, twist_deg: float):
            wing = Foil3D(
                section_kwargs=dict(thickness=thickness, camber=0.024, xCamber=0.62),
                span_min=0.0, span_max=0.95,
                chord_root=0.45, chord_tip=0.30,
                sweep_tip=0.12, dihedral_tip=0.06,
                twist_root=math.radians(twist_deg), twist_tip=math.radians(twist_deg * 0.5),
                tip_radius=0.01, cap_min=False,
                mount_origin=(-0.10, 0.0, -0.70), mount_quat=(1.0, 0.0, 0.0, 0.0),
                sym_axis=1, sym_value=0.0, demi_off=0.0,
                csg_op=1, smooth_k=0.06, active=True,
            )
            strut = Foil3D(
                section_kwargs=dict(thickness=0.14, camber=0.0, teThickness=0.005),
                span_min=0.0, span_max=0.50,
                chord_root=0.35, chord_tip=0.28,
                tip_radius=0.01, cap_min=True,
                mount_origin=(-0.05, 0.0, -0.22), mount_quat=q_strut,
                sym_axis=-1, sym_value=0.0, demi_off=0.0,
                csg_op=1, smooth_k=0.05, active=True,
            )
            return [wing, strut]

        fx_foils_base, ms_fb = run_wigley(1.0, heave_z=0.0, steps=60, foils=make_tfoil(0.14, 2.0))
        fx_foils_thick, ms_ft = run_wigley(1.0, heave_z=0.0, steps=60, foils=make_tfoil(0.24, 6.0))
        fx_bare_60, ms_b60 = run_wigley(1.0, heave_z=0.0, steps=60, foils=None)
        print(f"  Bare Wigley hull (60 steps):               F_x = {fx_bare_60:9.3f} N ({ms_b60:.0f} ms)")
        print(f"  Hull + H105 T-foil (t=0.14, AoA=2 deg):    F_x = {fx_foils_base:9.3f} N ({ms_fb:.0f} ms)  [{(fx_foils_base - fx_bare_60):+.3f} N]")
        print(f"  Hull + H105 T-foil (t=0.24, AoA=6 deg):    F_x = {fx_foils_thick:9.3f} N ({ms_ft:.0f} ms)  [{(fx_foils_thick - fx_foils_base):+.3f} N]")
        assert fx_foils_base > fx_bare_60 + 2.0, (
            f"Expected submerged H105 T-foil + strut to add drag: {fx_foils_base} vs bare {fx_bare_60}"
        )
        assert fx_foils_thick > fx_foils_base + 0.5, (
            f"Expected thicker/higher-AoA foil to increase drag: {fx_foils_thick} vs {fx_foils_base}"
        )
        print("  PASS: Hybrid TwoLevelBrick hull + analytic 3D H105 T-foil/strut drag & sensitivity verified!")

        # ------------------------------------------------------------------
        # 6. Smooth Differentiable VOF Interface Compression (`cAlphaSmooth`):
        #    Sharpness + Water-Volume Conservation (`|dV / V0| < 0.001`)
        # ------------------------------------------------------------------
        print("\n=== Test 6: Smooth Differentiable VOF Interface Compression (Sharpness & Volume Conservation) ===")

        # 6A. Compiled `vof3_evolve_two_level_f64` closed-box solenoidal vortex conservation check
        vof_kdir = os.path.join(work_dir, "vof3_evolve_two_level_f64")
        compile_kernel(
            lam_bin,
            os.path.join(ROOT, "lam_vof", "vof3d.lay"),
            "vof3_evolve_two_level_f64",
            vof_kdir,
            dims="",
            io_dtype="f64",
            allow_cli_dims=True,
            build_metal=(args.backend == "metal"),
        )
        vof_bin = os.path.join(vof_kdir, "bench_metal" if args.backend == "metal" else "bench_c")

        vnx, vny, vnz = 18, 10, 18
        vdx = 0.15
        vxs = (np.arange(vnx) + 0.5) * vdx
        vys = (np.arange(vny) + 0.5 - 0.5 * vny) * vdx
        vzs = (np.arange(vnz) + 0.5) * vdx
        VX, VY, VZ = np.meshgrid(vxs, vys, vzs, indexing="ij")
        vpts = np.stack([VX, VY, VZ], axis=-1).astype(np.float64)
        vbc = np.full((vnx, vny, vnz), BC_FLUID, dtype=np.int32)
        vbc[0, :, :] = BC_WALL
        vbc[-1, :, :] = BC_WALL
        vbc[:, 0, :] = BC_WALL
        vbc[:, -1, :] = BC_WALL
        vbc[:, :, 0] = BC_WALL
        vbc[:, :, -1] = BC_WALL
        # Exact divergence-free 2D Taylor-Green vortex inside interior `[1..vnx-2] x [1..vnz-2]` (zero wall normal vel)
        x_lo, x_hi = vxs[1] - 0.5 * vdx, vxs[-2] + 0.5 * vdx
        z_lo, z_hi = vzs[1] - 0.5 * vdx, vzs[-2] + 0.5 * vdx
        Lx_in, Lz_in = x_hi - x_lo, z_hi - z_lo
        sx = np.pi * (VX - x_lo) / Lx_in
        sz = np.pi * (VZ - z_lo) / Lz_in
        vfm = (vbc == BC_FLUID).astype(np.float64)
        vvel = np.zeros((vnx, vny, vnz, 3), dtype=np.float64)
        vvel[..., 0] = vfm * (0.45 * np.sin(sx) * np.cos(sz))
        vvel[..., 2] = vfm * (-0.45 * np.cos(sx) * np.sin(sz))
        # Smoothly initialized water blob well inside the vortex
        r_drop = np.sqrt((VX - 0.42 * (x_lo + x_hi)) ** 2 + (VZ - 0.50 * (z_lo + z_hi)) ** 2)
        valpha0 = vfm / (1.0 + np.exp((r_drop - 0.48) / (0.35 * vdx)))
        v0_vof = float(np.sum(vfm * valpha0) * (vdx ** 3))

        for c_a in (0.0, 1.0):
            v_vals, v_dims = pack_vof3_evolve_input(
                vpts, vbc, valpha0, vvel, (vnx, vny, vnz), vdx, 0.015, 0.0, c_a, 40,
                empty_brick, cg=(0.0, 0.0, 0.0), eps_sdf=0.2,
            )
            vin_b = os.path.join(vof_kdir, "in.bin")
            vout_b = os.path.join(vof_kdir, "out.bin")
            write_f64(vin_b, v_vals)
            cmd = [vof_bin, vin_b, vout_b, "1"] + [f"{k}={v}" for k, v in v_dims.items()]
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            m = re.search(r"fault=0x([0-9a-fA-F]+)", res.stdout)
            assert (int(m.group(1), 16) if m else 0) == 0, f"vof3 fault: {res.stdout}"
            v_fin = float(read_f64(vout_b)[0])
            dv_rel = abs(v_fin - v0_vof) / v0_vof
            print(f"  [6A vof3_evolve_two_level_f64] cAlphaSmooth={c_a:.1f}: V0={v0_vof:.6f}, V1={v_fin:.6f}, |dV/V0|={dv_rel:.2e}")
            assert dv_rel < 1e-3, f"vof3 volume conservation failed (cAlphaSmooth={c_a}): |dV/V0|={dv_rel:.2e}"

        # 6B. Compiled `stdlib.cutcell` full-field `1000:1` free-surface sharpness + volume conservation
        # Symlink `laminate.toml` and `stdlib` inside `work_dir` so `lam compile` resolves `stdlib.*`
        # without writing any temporary `.lay` file inside the repository tree.
        os.symlink(os.path.join(ROOT, "laminate.toml"), os.path.join(work_dir, "laminate.toml"))
        os.symlink(os.path.join(ROOT, "stdlib"), os.path.join(work_dir, "stdlib"))
        diag_lay = os.path.join(work_dir, "vof_diag.lay")
        with open(diag_lay, "w", encoding="utf-8") as f:
            f.write(_VOF_FIELD_DIAG_LAY)
        diag_kdir = os.path.join(work_dir, "vof_diag_two_phase_alpha")
        compile_kernel(
            lam_bin,
            diag_lay,
            "vof_diag_two_phase_alpha",
            diag_kdir,
            dims="",
            io_dtype="f64",
            allow_cli_dims=True,
            build_metal=(args.backend == "metal"),
        )
        diag_bin = os.path.join(diag_kdir, "bench_metal" if args.backend == "metal" else "bench_c")

        def run_diag_alpha(pts_d, bc_d, sp_d, chi_d, a0_d, v0_d, p0_d, dims_d, dx_d, dt_d, steps_d, phys_d, wave_d):
            nx_d, ny_d, nz_d = dims_d
            w = resolve_wave_and_depth(wave_d, None, 0)
            vals = []
            vals.extend(pts_d.reshape(-1).tolist())
            vals.extend([float(int(t)) for t in bc_d.reshape(-1)])
            vals.extend(sp_d.reshape(-1).tolist())
            vals.extend(chi_d.reshape(-1).tolist())
            vals.extend(a0_d.reshape(-1).tolist())
            vals.extend(v0_d.reshape(-1).tolist())
            vals.extend(p0_d.reshape(-1).tolist())
            vals.extend([float(nx_d), float(ny_d), float(nz_d), float(dx_d), float(dt_d), float(steps_d)])
            vals.extend([
                float(phys_d["rhoWater"]), float(phys_d["rhoAir"]), float(phys_d["nu"]), float(phys_d["nuAlpha"]),
                float(phys_d["gammaBrink"]), float(phys_d["uInf"]), float(phys_d["gravZ"]), float(phys_d.get("zRef", 0.0)),
                float(phys_d.get("cAlphaSmooth", 0.0)), float(phys_d["pcgMaxIt"]),
            ])
            vals.extend([
                float(w["amp"]), float(w["kx"]), float(w["ky"]),
                float(w["omega0"]), float(w["omegaE"]), float(w["phase0"]), float(w["depth"]),
            ])
            in_b = os.path.join(diag_kdir, "in.bin")
            out_b = os.path.join(diag_kdir, "out.bin")
            write_f64(in_b, vals)
            cmd = [diag_bin, in_b, out_b, "1", f"N={nx_d * ny_d * nz_d}"]
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            m = re.search(r"fault=0x([0-9a-fA-F]+)", res.stdout)
            assert (int(m.group(1), 16) if m else 0) == 0, f"vof_diag fault: {res.stdout}"
            return read_f64(out_b).reshape(dims_d)

        # 6B-1: Closed-tank 1000:1 free-surface gravity wave sloshing (`g = 9.81`, `BcWall` sides/bottom, `BcAtmosphere` top)
        snx, sny, snz = 20, 6, 14
        sdx = 0.20
        SX, SY, SZ, spts = make_grid_pts(snx, sny, snz, sdx)
        sbc = np.full((snx, sny, snz), BC_FLUID, dtype=np.int32)
        sbc[0, :, :] = BC_WALL
        sbc[-1, :, :] = BC_WALL
        sbc[:, 0, :] = BC_WALL
        sbc[:, -1, :] = BC_WALL
        sbc[:, :, 0] = BC_WALL
        sbc[:, :, -1] = BC_ATMOSPHERE
        sfm = (sbc == BC_FLUID).astype(np.float64)
        ssp = np.zeros((snx, sny, snz), dtype=np.float64)
        schi = np.zeros((snx, sny, snz), dtype=np.float64)
        Lx_slosh = (snx - 2) * sdx
        eta_slosh = 0.22 * np.cos(np.pi * (SX - sdx) / Lx_slosh)
        sa0 = sfm / (1.0 + np.exp(2.0 * (SZ - eta_slosh) / (0.65 * sdx)))
        sv0 = np.zeros((snx, sny, snz, 3), dtype=np.float64)
        sp0 = np.zeros((snx, sny, snz), dtype=np.float64)
        v0_slosh = float(np.sum(sfm * (1.0 - schi) * sa0) * (sdx ** 3))
        slosh_metrics = {}
        for c_a in (0.0, 1.0):
            sphys = dict(
                rhoWater=1000.0, rhoAir=1.2, nu=1e-3, nuAlpha=1e-4,
                gammaBrink=400.0, uInf=0.0, gravZ=grav_z, zRef=0.0,
                cAlphaSmooth=c_a, pcgMaxIt=160,
            )
            a_fin = run_diag_alpha(spts, sbc, ssp, schi, sa0, sv0, sp0, (snx, sny, snz), sdx, 0.02, 60, sphys, None)
            a_fl = a_fin[sfm > 0.5]
            v_fin = float(np.sum(sfm * (1.0 - schi) * a_fin) * (sdx ** 3))
            dv_rel = abs(v_fin - v0_slosh) / v0_slosh
            w_alpha = float(np.sum(sfm * (1.0 - schi) * 4.0 * a_fin * (1.0 - a_fin)) * (sdx ** 3))
            smeared = int(np.sum((sfm > 0.5) & (a_fin > 0.05) & (a_fin < 0.95)))
            slosh_metrics[c_a] = (w_alpha, smeared, float(a_fl.min()), float(a_fl.max()), dv_rel)
            print(
                f"  [6B-1 1000:1 Sloshing 60 steps] cAlphaSmooth={c_a:.1f}: "
                f"W_alpha={w_alpha:.5f} m^3, smeared={smeared:3d}, "
                f"alpha=[{a_fl.min():+.6f}, {a_fl.max():.6f}], |dV/V0|={dv_rel:.2e}"
            )
            assert a_fl.min() >= -1e-6 and a_fl.max() <= 1.0 + 1e-6, (
                f"Sloshing alpha overshoot/undershoot (cAlpha={c_a}): [{a_fl.min()}, {a_fl.max()}]"
            )
            assert dv_rel < 1e-3, f"Sloshing V1 volume conservation failed (cAlpha={c_a}): |dV/V0|={dv_rel:.2e}"
        w0_s, sm0_s, _, _, _ = slosh_metrics[0.0]
        w1_s, sm1_s, _, _, _ = slosh_metrics[1.0]
        sharp_gain_s = (1.0 - w1_s / w0_s) * 100.0
        print(f"  => Sloshing sharpness gain: W_alpha reduced by {sharp_gain_s:.1f}% ({w0_s:.5f} -> {w1_s:.5f}), smeared {sm0_s} -> {sm1_s}")
        assert w1_s < 0.90 * w0_s and sm1_s < sm0_s, (
            f"Expected cAlphaSmooth=1.0 to sharpen sloshing interface: W={w1_s} vs {w0_s}, smeared={sm1_s} vs {sm0_s}"
        )

        # 6B-2: Open 1000:1 Wigley hull towing + incident Stokes wave propagation (`sk_evolve_two_level_fsi_f64` + field diagnostic)
        fx_rest_c1, _ = run_wigley(0.0, heave_z=0.0, steps=20, nu_alpha=0.0, c_alpha_smooth=1.0)
        fx_wave_c0, _ = run_wigley(1.0, heave_z=0.0, steps=60, sponge_w=sponge_wave, wave=wave_head, c_alpha_smooth=0.0)
        fx_wave_c1, _ = run_wigley(1.0, heave_z=0.0, steps=60, sponge_w=sponge_wave, wave=wave_head, c_alpha_smooth=1.0)
        print(
            f"  [6B-2 sk_evolve_two_level_fsi_f64 1000:1] hydrostatic rest (cAlpha=1.0): F_x={fx_rest_c1:.3e} N; "
            f"wave towing F_x(cAlpha=0.0)={fx_wave_c0:.3f} N, F_x(cAlpha=1.0)={fx_wave_c1:.3f} N"
        )
        assert abs(fx_rest_c1) < 1e-2, f"Hydrostatic rest perturbed by cAlphaSmooth=1.0: F_x={fx_rest_c1}"
        assert fx_wave_c1 > 0.0 and math.isfinite(fx_wave_c1), f"Invalid towing+wave drag with cAlphaSmooth=1.0: {fx_wave_c1}"

        # Measure actual free-surface sharpness on the same 1000:1 towing + incident Stokes wave tank
        tfm = np.isin(bc_tag, (BC_FLUID, BC_OPEN_OUTLET, BC_DIRICHLET_INLET)).astype(np.float64)
        tchi = np.zeros((nx, ny, nz), dtype=np.float64)
        ta0 = (Z <= 0.0).astype(np.float64)
        ta0[:, :, -1] = 0.0
        tv0 = np.zeros((nx, ny, nz, 3), dtype=np.float64)
        tv0[..., 0] = 1.0 * (bc_tag != BC_ATMOSPHERE)
        tp0 = np.zeros((nx, ny, nz), dtype=np.float64)
        wave_metrics = {}
        for c_a in (0.0, 1.0):
            tphys = dict(
                rhoWater=1000.0, rhoAir=1.2, nu=1e-3, nuAlpha=1e-3,
                gammaBrink=400.0, uInf=1.0, gravZ=grav_z, zRef=0.0,
                cAlphaSmooth=c_a, pcgMaxIt=160,
            )
            a_fin = run_diag_alpha(pts, bc_tag, sponge_wave, tchi, ta0, tv0, tp0, (nx, ny, nz), dx, 0.02, 60, tphys, wave_head)
            a_fl = a_fin[tfm > 0.5]
            w_alpha = float(np.sum(tfm * 4.0 * a_fin * (1.0 - a_fin)) * (dx ** 3))
            smeared = int(np.sum((tfm > 0.5) & (a_fin > 0.05) & (a_fin < 0.95)))
            wave_metrics[c_a] = (w_alpha, smeared, float(a_fl.min()), float(a_fl.max()))
            print(
                f"  [6B-2 1000:1 Wave+Towing 60 steps] cAlphaSmooth={c_a:.1f}: "
                f"W_alpha={w_alpha:.5f} m^3, smeared={smeared:3d}, alpha=[{a_fl.min():+.6f}, {a_fl.max():.6f}]"
            )
            assert a_fl.min() >= -1e-6 and a_fl.max() <= 1.0 + 1e-6, (
                f"Wave+towing alpha overshoot/undershoot (cAlpha={c_a}): [{a_fl.min()}, {a_fl.max()}]"
            )
        w0_w, sm0_w, _, _ = wave_metrics[0.0]
        w1_w, sm1_w, _, _ = wave_metrics[1.0]
        sharp_gain_w = (1.0 - w1_w / w0_w) * 100.0
        print(f"  => Wave+towing sharpness gain: W_alpha reduced by {sharp_gain_w:.1f}% ({w0_w:.5f} -> {w1_w:.5f}), smeared {sm0_w} -> {sm1_w}")
        assert w1_w < 0.95 * w0_w and sm1_w <= sm0_w, (
            f"Expected cAlphaSmooth=1.0 to sharpen towing+wave interface: W={w1_w} vs {w0_w}, smeared={sm1_w} vs {sm0_w}"
        )
        print("  PASS: Smooth VOF interface compression sharpness, [0, 1] boundedness & V1 volume conservation verified!")

    print("\nALL SEAKEEPING FINITE-RE FSI VALIDATION BENCHMARKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
