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
    # SkCutPhysCfg: rhoWater, rhoAir, nu, nuAlpha, gammaBrink, uInf, gravZ, zRef, pcgMaxIt
    vals.extend([
        float(phys["rhoWater"]),
        float(phys["rhoAir"]),
        float(phys["nu"]),
        float(phys["nuAlpha"]),
        float(phys["gammaBrink"]),
        float(phys["uInf"]),
        float(phys["gravZ"]),
        float(phys.get("zRef", 0.0)),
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
            foils: list[Foil3D] | None = None,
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
                gammaBrink=400.0, uInf=U, gravZ=grav_z, zRef=z_shift, pcgMaxIt=160,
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

    print("\nALL SEAKEEPING FINITE-RE FSI VALIDATION BENCHMARKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
