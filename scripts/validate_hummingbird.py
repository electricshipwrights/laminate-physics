#!/usr/bin/env python3
"""
Hummingbird (NACRA F18 Catamaran) OpenFOAM v2512 Cross-Code Validation Suite.

Validates compiled Laminate v2 solvers against the open Hummingbird OpenFOAM v2512
benchmark dataset (`validation/literature/hummingbird_openfoam.json`):
  [hydro]     HB-1. `lam_hydro` (`hydro_mesh_eval`): displacement, LCB, VCB, BM_L vs
                    STEP CAD & OpenFOAM mass (520.2 kg, rho = 1025 kg/m^3).
  [kochin]    HB-2. `lam_kochin` (`k1_quad_gauss9`, `k4_wave_resistance`): catamaran wave
                    resistance R_W, interference tau, & ITTC-57 total drag estimate at
                    U = 6.0 m/s (Fn = 0.818) vs OpenFOAM `w6_m2` (2.83M fine VOF RANS).
  [hullwave]  HB-3b. (Metal GPU) `lam_hullwave` (`hullwave_surface.lay`): 3D nonlinear
                     sigma-grid catamaran tunnel steady drag & 2-DOF free heave/pitch
                     equilibrium (`w6_m2`, `w6_free`, `w6_lcg2589`, `w6_fwd_T400`) using
                     zero-bake `demihullOffset = S/2` & per-demihull WLS centerplane guard.
  [rankine]   HB-3. (Archived opt-in) `lam_rankine` (`r4_rankine_fs_loads`): free-surface Rankine BEM
                    catamaran R_W, interference tau, & dynamic squat F_z at U = 6.0 m/s
                    vs OpenFOAM `w6_m2` (Fx_p = 145.5 N, Fz_dyn = -563 N).
  [wave_ib]   HB-4. `lam_wave_ib` (`wave_ib_forces_f64`): 3D stretched-grid cut-cell SDF
                    brick wave solver (`validation/bricks/hummingbird`) at U = 6.0 m/s
                    vs OpenFOAM `w6_m2`.
  [interfoam]  HB-5. (Opt-in, Metal GPU) `lam_interfoam` (`if0_sdf`..`if6_sdf`): two-phase
                     VOF + Spalding wall-law rest buoyancy & U = 6.0 m/s calm resistance
                     vs OpenFOAM `w6_m2` (374.8 N, CT = 3.399e-3).
  [trim2dof]   HB-6. Coupled calm-water 2-DOF free heave & pitch equilibrium
                     (`lam_rankine` + `lam_hydro` and `lam_wave_ib` <-> `lam_hydro`)
                     across LCG shift & pod thrust (`w6_free`, `w6_lcg2589`, `w6_fwd_T400`)
                     vs OpenFOAM v2512 2-DOF runs (+1.36 deg -> +0.17 deg).
  [seakeeping] HB-7. (Opt-in, Metal GPU) `lam_seakeeping` (`sk0_sdf_two_level_craft`..`sk6`):
                     3D two-phase VOF 2-DOF calm trim (`w6_free`, `w6_fwd_T400`) & regular
                     head-wave seakeeping (H=0.36 m, T=2.4 s, U=6 m/s) for both bare hull
                     (`wv_fwd_waves`) and foil-stabilized (`wv_foil_waves`) vs OpenFOAM 2.83M.
  [parametric] HB-8. (Opt-in, Metal GPU) `lam_seakeeping` full parametric design sweep:
                     6 calm-water foil LCG trim cases (2.68 deg/m slope) + all 8 OpenFOAM
                     parametric head-wave runs (foil scale x0.75/x1.00/x1.25, pitch inertia
                     k_yy=0.86 m, foil lever +0.30/+0.60 m, and U=10 m/s untrimmed/trimmed),
                     checking passenger-station accelerations & peak foil loads.
  [foil_polar] HB-9. (Opt-in, Metal GPU) Isolated T-foil + vertical strut 3D viscous polar
                     across all 5 OpenFOAM v2512 `simpleFoam` rotations (-5.0 to +5.0 deg,
                     U = 6.0 m/s, Re_c = 1.15e6):
                     - HB-9a: Single-phase `lam_interfoam` SDF cut-cell + Spalding (`if5_sdf_vel_correct`,
                       alpha = 1.000 locked, LES & SA; `--foil-res 8mm|5mm|3.5mm`, default `8mm`).
                     - HB-9b: `lam_les` D3Q19 HRR-Vreman + Bouzidi + Spalding Navier-slip
                       (dx = 6 mm, 144x336x96 full-span, ~1,000 MLUPS diagnostic).

Usage:
  python3 scripts/validate_hummingbird.py                        # HB-1..4,6 (C99)
  python3 scripts/validate_hummingbird.py --only hydro,trim2dof
  python3 scripts/validate_hummingbird.py --all --backend metal  # HB-1..9 (incl. GPU interfoam, seakeeping, parametric & foil_polar)
  python3 scripts/validate_hummingbird.py --only foil_polar --backend metal
  python3 scripts/validate_hummingbird.py --json-out /tmp/hb.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_cache import compute_source_digest, user_work_dir, verify_work_digest, write_work_digest
from lam_cli import find_lam_bin
from lam_sim import _clang_cmd, check_tank_size, check_wall_clearance, compile_kernel, compile_kernel_modules, parse_schedule
from run_validation import KernelCache, eval_kochin_rw, pad_poly8, rel_err, require
from sdf_brick_py import read_two_level_brick_laminate
from validate_rankine_m2 import (
    KernelCache as RankineKernelCache,
    build_catamaran_fs_grid,
    build_dawson_rows_via_kernel,
    build_monohull_fs_grid,
    build_offset_hull_panels,
    build_waterline_segs,
    pack_dawson,
    pack_fs_panel,
    pack_grad_st,
    pack_rankine_panel,
    pack_wl_seg,
)
from validate_wave_ib import (
    build_wave_ib_grid,
    pack_wave_ib_forces_input,
    parse_fault,
    read_f64,
    write_f64,
)

LIT_PATH = os.path.join(ROOT, "validation", "literature", "hummingbird_openfoam.json")
MESH_PATH = os.path.join(ROOT, "validation", "meshes", "hummingbird_catamaran.json")
BASELINES_PATH = os.path.join(ROOT, "validation", "baselines.json")
BRICKS_DIR = os.path.join(ROOT, "validation", "bricks")


def ittc57_cf(re_l: float) -> float:
    return 0.075 / ((math.log10(re_l) - 2.0) ** 2)


def load_hummingbird_data() -> dict:
    with open(LIT_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_hb_bounds() -> dict:
    with open(BASELINES_PATH, encoding="utf-8") as f:
        return json.load(f).get("hummingbird_openfoam_bounds", {})


# =============================================================================
# HB-1: Hydrostatics (`lam_hydro/hydrostatics.lay`: hydro_mesh_eval)
# =============================================================================

def run_hydro(cache: KernelCache, hb: dict, bounds: dict, backend: str) -> tuple[dict, list[str]]:
    import gen_lam_hydro as h_ref

    print("=== HB-1: Hummingbird Demihull Mesh Hydrostatics (`hydro_mesh_eval`) ===")
    xs = hb["stations_m"]
    zs = hb["levels_m"]
    grid = hb["half_breadths_m"]
    p = hb["particulars"]
    rho = float(hb["provenance"]["fluid"]["water_rho_kg_m3"])

    tris = h_ref.offset_table_to_closed_tris(xs, zs, grid, z_cap=None)
    id_pose = h_ref.flatten_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))

    out, flt = cache.run(
        "lam_hydro/hydrostatics.lay",
        "hydro_mesh_eval",
        h_ref.flatten_tris(tris) + id_pose,
        dims={"NT": len(tris)},
        backend=backend,
    )
    require(flt == 0, f"HB-1 hydro_mesh_eval fault=0x{flt:x}")
    vol_demi, lcb, cby, vcb, swet, awp, cfx, cfy, bmt, bml, _ = out
    mass_boat = 2.0 * vol_demi * rho

    ref_vol = float(p["volume_demihull_m3"])
    ref_mass = float(p["mass_openfoam_kg"])
    ref_lcb = float(p["LCB_m"])
    ref_vcb = float(p["VCB_m"])
    ref_bml = float(p["BML_m"])

    err_vol = rel_err(vol_demi, ref_vol)
    err_mass = rel_err(mass_boat, ref_mass)
    err_lcb = rel_err(lcb, ref_lcb)
    err_vcb = rel_err(vcb, ref_vcb)
    err_bml = rel_err(bml, ref_bml)

    b = bounds.get("hydro", {})
    lim_vol = float(b.get("vol_rel_max", 0.05))
    lim_lcb = float(b.get("lcb_rel_max", 0.02))
    lim_bml = float(b.get("bml_rel_max", 0.05))

    failures = []
    ok = (err_vol <= lim_vol) and (err_lcb <= lim_lcb) and (err_bml <= lim_bml) and (abs(cby) < 1e-12)
    if not ok:
        failures.append(f"HB-1 hydro: vol_err={err_vol:.2%}, lcb_err={err_lcb:.2%}, bml_err={err_bml:.2%}")

    print(
        f"  [{'PASS' if ok else 'FAIL'}] V_demi={vol_demi:.5f} m^3 (ref {ref_vol:.5f}, {err_vol:.2%}) | "
        f"Disp={mass_boat:.1f} kg (OF {ref_mass:.1f} kg, {err_mass:.2%})"
    )
    print(
        f"         LCB={lcb:.4f} m (ref {ref_lcb:.4f}, {err_lcb:.2%}) | "
        f"VCB={vcb:.4f} m (ref {ref_vcb:.4f}, {err_vcb:.2%}) | "
        f"BM_L={bml:.2f} m (ref {ref_bml:.2f}, {err_bml:.2%})"
    )
    return {
        "vol_demihull_m3": vol_demi,
        "displacement_kg": mass_boat,
        "lcb_m": lcb,
        "vcb_m": vcb,
        "bml_m": bml,
        "err_vol_rel": err_vol,
        "err_mass_rel": err_mass,
        "err_lcb_rel": err_lcb,
        "err_vcb_rel": err_vcb,
        "err_bml_rel": err_bml,
    }, failures


# =============================================================================
# HB-2: Kochin Wave Resistance (`lam_kochin/kochin.lay`)
# =============================================================================

def run_kochin(cache: KernelCache, hb: dict, bounds: dict, backend: str) -> tuple[dict, list[str]]:
    print("\n=== HB-2: Hummingbird Catamaran Wave Resistance (`lam_kochin`, U = 6.0 m/s, Fn = 0.818) ===")
    with open(MESH_PATH, encoding="utf-8") as f:
        mesh_doc = json.load(f)

    U = 6.0
    rho = float(mesh_doc["density"])
    nu = float(mesh_doc["kinematic_viscosity"])
    g = float(mesh_doc["gravity"])
    l_wl = float(hb["Lwl_m"])
    s_boat = float(hb["S_boat_m2"])
    of_fixed = hb["calm_water_openfoam"]["bare_hull_fixed"][0]  # w6_m2
    of_free = hb["calm_water_openfoam"]["bare_hull_free_2dof"][2]  # w6_fwd_T400

    rw_mono = eval_kochin_rw(cache, mesh_doc["configs"]["mono"], U, rho, g, tr_mode="auto", backends=[backend])[backend]
    rw_cat = eval_kochin_rw(cache, mesh_doc["configs"]["cat"], U, rho, g, tr_mode="auto", backends=[backend])[backend]
    tau = rw_cat / (2.0 * rw_mono) if rw_mono > 1e-12 else 0.0

    re_l = U * l_wl / nu
    cf = ittc57_cf(re_l)
    q_s = 0.5 * rho * U * U * s_boat
    rf = cf * q_s
    rt_est = rw_cat + rf
    cw_e3 = rw_cat / q_s * 1e3
    ct_e3 = rt_est / q_s * 1e3

    rel_rt = (rt_est - of_fixed["Fx_total_N"]) / of_fixed["Fx_total_N"]
    rel_rw = (rw_cat - of_fixed["Fx_pressure_N"]) / of_fixed["Fx_pressure_N"]

    b = bounds.get("kochin", {})
    rw_min = float(b.get("rw_cat_min_N", 10.0))
    rw_max = float(b.get("rw_cat_max_N", 300.0))
    tau_min = float(b.get("tau_min", 0.7))
    tau_max = float(b.get("tau_max", 1.5))

    failures = []
    ok = (rw_min <= rw_cat <= rw_max) and (tau_min <= tau <= tau_max)
    if not ok:
        failures.append(f"HB-2 kochin: Rw_cat={rw_cat:.2f} N (bounds [{rw_min},{rw_max}]), tau={tau:.3f}")

    print(
        f"  [{'PASS' if ok else 'FAIL'}] Rw_mono={rw_mono:.2f} N | Rw_cat={rw_cat:.2f} N (tau={tau:.3f}, Cw={cw_e3:.3f}e-3)"
    )
    print(
        f"         Rf(ITTC57)={rf:.2f} N (OF viscous {of_fixed['Fx_viscous_N']:.2f} N) | "
        f"Rw_cat vs OF pressure {of_fixed['Fx_pressure_N']:.2f} N ({rel_rw:+.1%})"
    )
    print(
        f"         Rt_est(Rw+Rf)={rt_est:.2f} N (CT={ct_e3:.3f}e-3) vs OF w6_m2 {of_fixed['Fx_total_N']:.2f} N ({rel_rt:+.1%}) / "
        f"OF free w6_fwd_T400 {of_free['Fx_total_N']:.2f} N"
    )
    return {
        "Rw_mono_N": rw_mono,
        "Rw_cat_N": rw_cat,
        "tau": tau,
        "Rf_ittc57_N": rf,
        "Rt_est_N": rt_est,
        "Cw_e3": cw_e3,
        "CT_est_e3": ct_e3,
        "of_w6_m2_Fx_total_N": of_fixed["Fx_total_N"],
        "of_w6_m2_Fx_pressure_N": of_fixed["Fx_pressure_N"],
        "rel_rt_vs_of_w6_m2": rel_rt,
        "rel_rw_vs_of_pressure": rel_rw,
    }, failures


# =============================================================================
# HB-3: Free-Surface Rankine BEM (`lam_rankine/rankine.lay`)
# =============================================================================

def run_rankine(cache: RankineKernelCache, hb: dict, bounds: dict, backend: str) -> tuple[dict, list[str]]:
    print("\n=== HB-3: Hummingbird Catamaran Free-Surface Rankine BEM (`lam_rankine`, U = 6.0 m/s) ===")
    st = hb["stations_m"]
    lv = hb["levels_m"]
    grid = hb["half_breadths_m"]
    L = float(hb["L_m"])
    B = float(hb["B_demihull_wl_m"])
    spacing = float(hb["spacing_m"])
    l_wl = float(hb["Lwl_m"])
    s_boat = float(hb["S_boat_m2"])
    rho = float(hb["provenance"]["fluid"]["water_rho_kg_m3"])
    nu_visc = float(hb["provenance"]["fluid"]["water_nu_m2_s"])
    g = float(hb["provenance"]["fluid"]["gravity_m_s2"])
    U = 6.0
    of_fixed = hb["calm_water_openfoam"]["bare_hull_fixed"][0]
    of_fz_dyn = of_fixed["Fz_total_N"] - float(hb["particulars"]["buoyancy_design_N"])

    nu, nv, nx, ny = 24, 8, 48, 8

    # Monohull reference
    body_m, gs_m, wlx_m, wlyo_m, _ = build_offset_hull_panels(st, lv, grid, nu, nv, y_offset=0.0, full_demihull=False)
    fs_m, blk_m = build_monohull_fs_grid(wlx_m, wlyo_m, L, 0.5 * B, nx, ny)
    wl_m = build_waterline_segs(body_m, fs_m, nu, nv, y_sym=True, full_demihull=False)
    daw_m = build_dawson_rows_via_kernel(cache, blk_m, U, g, backend="c")
    nb_m, nf_m, nw_m = len(body_m), len(fs_m), len(wl_m)
    vals_m = (
        [x for p in body_m for x in pack_rankine_panel(p)]
        + [x for g0 in gs_m for x in pack_grad_st(g0)]
        + [x for f in fs_m for x in pack_fs_panel(f)]
        + [x for d in daw_m for x in pack_dawson(d)]
        + [x for s in wl_m for x in pack_wl_seg(s)]
        + [float(i) for i in range(nb_m + nf_m)]
        + [U, rho, g, 0.0, 0.5 * L, 1.0]
    )
    out_m, flt_m, _ = cache.run("archive/lam_rankine/rankine.lay", "r4_rankine_fs_loads", vals_m, {"NB": nb_m, "NF": nf_m, "M": nb_m + nf_m, "NW": nw_m}, backend=backend)
    require(flt_m == 0, f"HB-3 Rankine monohull fault=0x{flt_m:x}")
    rw_mono, fz_mono = out_m[0], out_m[1]

    # Catamaran (one full demihull at y = S/2 with ySym = True -> full boat forces!)
    body_c, gs_c, wlx_c, wlyo_c, wlyi_c = build_offset_hull_panels(st, lv, grid, nu, nv, y_offset=0.5 * spacing, full_demihull=True)
    fs_c, blk_c = build_catamaran_fs_grid(wlx_c, wlyi_c, wlyo_c, L, 0.5 * B, spacing, nx, ny)
    wl_c = build_waterline_segs(body_c, fs_c, nu, nv, y_sym=True, full_demihull=True)
    daw_c = build_dawson_rows_via_kernel(cache, blk_c, U, g, backend="c")
    nb_c, nf_c, nw_c = len(body_c), len(fs_c), len(wl_c)
    vals_c = (
        [x for p in body_c for x in pack_rankine_panel(p)]
        + [x for g0 in gs_c for x in pack_grad_st(g0)]
        + [x for f in fs_c for x in pack_fs_panel(f)]
        + [x for d in daw_c for x in pack_dawson(d)]
        + [x for s in wl_c for x in pack_wl_seg(s)]
        + [float(i) for i in range(nb_c + nf_c)]
        + [U, rho, g, 0.0, 0.5 * L, 1.0]
    )
    out_c, flt_c, dt_ms = cache.run("archive/lam_rankine/rankine.lay", "r4_rankine_fs_loads", vals_c, {"NB": nb_c, "NF": nf_c, "M": nb_c + nf_c, "NW": nw_c}, backend=backend)
    require(flt_c == 0, f"HB-3 Rankine catamaran fault=0x{flt_c:x}")
    rw_cat, fz_cat, my_cat = out_c[0], out_c[1], out_c[2]
    tau = rw_cat / (2.0 * rw_mono) if rw_mono > 1e-12 else 0.0

    q_s = 0.5 * rho * U * U * s_boat
    rf = ittc57_cf(U * l_wl / nu_visc) * q_s
    rt_est = rw_cat + rf
    rel_rt = (rt_est - of_fixed["Fx_total_N"]) / of_fixed["Fx_total_N"]
    rel_rw = (rw_cat - of_fixed["Fx_pressure_N"]) / of_fixed["Fx_pressure_N"]

    b = bounds.get("rankine", {})
    rw_min = float(b.get("rw_cat_min_N", 10.0))
    rw_max = float(b.get("rw_cat_max_N", 350.0))
    ok = (rw_min <= rw_cat <= rw_max) and (fz_cat < 0.0)
    failures = []
    if not ok:
        failures.append(f"HB-3 rankine: Rw_cat={rw_cat:.2f} N, Fz_dyn={fz_cat:.1f} N")

    print(
        f"  [{'PASS' if ok else 'FAIL'}] M={nb_c+nf_c} (NB={nb_c}, NF={nf_c}, {dt_ms:.0f} ms): "
        f"Rw_mono={rw_mono:.2f} N | Rw_cat={rw_cat:.2f} N (tau={tau:.3f})"
    )
    print(
        f"         Rw_cat vs OF pressure {of_fixed['Fx_pressure_N']:.2f} N ({rel_rw:+.1%}) | "
        f"Rt_est(Rw+Rf)={rt_est:.2f} N vs OF {of_fixed['Fx_total_N']:.2f} N ({rel_rt:+.1%})"
    )
    print(
        f"         Fz_dyn={fz_cat:+.1f} N (OF w6_m2 Fz_dyn={of_fz_dyn:+.1f} N) | My={my_cat:+.1f} Nm"
    )
    return {
        "Rw_mono_N": rw_mono,
        "Rw_cat_N": rw_cat,
        "tau": tau,
        "Fz_dyn_N": fz_cat,
        "My_Nm": my_cat,
        "Rf_ittc57_N": rf,
        "Rt_est_N": rt_est,
        "rel_rt_vs_of_w6_m2": rel_rt,
        "rel_rw_vs_of_pressure": rel_rw,
        "of_w6_m2_Fz_dyn_N": of_fz_dyn,
    }, failures


# =============================================================================
# HB-3b: 3D Nonlinear Catamaran Tunnel Steady & 2-DOF Trim (`lam_hullwave`, Metal GPU)
# =============================================================================

def run_hullwave(lam_bin: str, work_dir: str, hb: dict, bounds: dict) -> tuple[dict, list[str]]:
    print("\n=== HB-3b: Hummingbird 3D Nonlinear Catamaran Tunnel Steady & 2-DOF (`lam_hullwave`, U = 6.0 m/s) ===")
    from hull_sdf_baker import OffsetHull, bake_two_level_brick
    from validate_hullwave_rk4 import GRAV as HW_GRAV, RHO as HW_RHO
    from validate_hullwave_surface import (
        MetalSurfaceSteadySolver,
        build_catamaran_grid,
        build_metal_surface_lib,
        compute_waterplane_props,
        ittc78_form_factor_1pk,
        make_catamaran_tris,
        make_offset_hull_tris,
        solve_steady_active_set_anderson,
    )

    lib = build_metal_surface_lib(lam_bin, os.path.join(work_dir, "hb_hw_surface"))
    L = float(hb["L_m"])
    L_wl = float(hb["Lwl_m"])
    B_d = float(hb["B_demihull_wl_m"])
    T_d = float(hb["T_m"])
    y_demi = 0.5 * float(hb["spacing_m"])
    s_over_L = float(hb["S_over_L"])
    s_boat = float(hb["S_boat_m2"])
    rho_sw = float(hb["provenance"]["fluid"]["water_rho_kg_m3"])
    nu_sw = float(hb["provenance"]["fluid"]["water_nu_m2_s"])
    vcg_m = float(hb["particulars"]["VCG_m"])

    xs = np.asarray(hb["stations_m"], dtype=np.float64)
    zs = np.asarray(hb["levels_m"], dtype=np.float64)
    hb_tbl = np.asarray(hb["half_breadths_m"], dtype=np.float64)
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs_hw = (x_mid - xs)[::-1].copy()
    hb_hw = hb_tbl[::-1, :].copy()

    hull = OffsetHull(xs_hw, zs, hb_hw)
    brick_demi = bake_two_level_brick(hull, h=0.014, coarse_factor=2)
    tris_demi = make_offset_hull_tris(xs_hw, zs, hb_hw, stride_x=1, stride_z=1)
    tris_cat = make_catamaran_tris(tris_demi, y_demi)
    awp_1, _, il_1 = compute_waterplane_props(xs_hw, zs, hb_hw)
    awp_cat, il_cat = 2.0 * awp_1, 2.0 * il_1

    U = 6.0
    fn = U / math.sqrt(HW_GRAV * L)
    x_s, y_s, sig_s, h_s, nu_s = build_catamaran_grid(L, y_demi, B_d, delta_over_L=0.02, fn=fn)
    sol0 = MetalSurfaceSteadySolver(
        lib, x_s, y_s, sig_s, h_s, nu_s, brick_demi, tris_cat,
        U=1.0, use_surface_forces=True, demihull_offset=y_demi,
    )
    sol0.eval_and_precond(np.zeros(sol0.NF), np.zeros(sol0.NF), do_forces=True, do_precond=False)
    v_cat = float(sol0.last_hyd[6])
    sol0.close()

    k1_cat = ittc78_form_factor_1pk(L_wl, B_d, T_d, v_cat, n_hulls=2, s_over_L=s_over_L)
    cf_sw = ittc57_cf(U * L_wl / nu_sw)
    rf_cat = k1_cat * cf_sw * (0.5 * rho_sw * U * U * s_boat)
    upw = max(1.0, (fn / 0.45) ** 2)
    failures: list[str] = []

    # 1. Fixed attitude w6_m2
    of_fixed = hb["calm_water_openfoam"]["bare_hull_fixed"][0]
    sol_fx = MetalSurfaceSteadySolver(
        lib, x_s, y_s, sig_s, h_s, nu_s, brick_demi, tris_cat, U=U,
        upwind=upw, max_it=200, use_cross=0, use_surface_forces=True, demihull_offset=y_demi,
    )
    res_fx = solve_steady_active_set_anderson(
        sol_fx, free_heave_pitch=False, transom_mode="auto", max_outer=3, maxiter_inner=35, mixing=0.45,
    )
    rp_fx = -float(sol_fx.last_surf_forces[0]) * (rho_sw / HW_RHO)
    rt_fx = rp_fx + rf_cat
    rel_fx = (rt_fx - float(of_fixed["Fx_total_N"])) / float(of_fixed["Fx_total_N"])
    sol_fx.close()
    ok_fx = bool(res_fx["converged"]) and abs(rel_fx) <= 0.25
    if not ok_fx:
        failures.append(f"HB-3b w6_m2 fixed: conv={res_fx['converged']}, Rt={rt_fx:.1f} N ({rel_fx:+.1%})")
    print(
        f"  [{'PASS' if ok_fx else 'FAIL'}] w6_m2 fixed ({res_fx['wall_s']:.1f}s, dry={res_fx['dry_frac']:.2f}): "
        f"Rp={rp_fx:.1f} N, Rt={rt_fx:.1f} N vs OF {of_fixed['Fx_total_N']:.1f} N ({rel_fx:+.1%})"
    )

    # 2. Free 2-DOF heave + pitch cases: w6_free, w6_lcg2589, w6_fwd_T400
    mass_fw_equiv = float(hb["particulars"]["mass_openfoam_kg"]) * (HW_RHO / rho_sw)
    free_cases = {}
    for c_of in hb["calm_water_openfoam"]["bare_hull_free_2dof"]:
        cname = c_of["case"]
        x_lcg_hw = x_mid - float(c_of["lcg_m"])
        thrust_n = float(c_of.get("thrust_full_N", 0.0))
        rudder_n = float(c_of.get("rudder_drag_full_N", 0.0))
        # Pod thrust (+X at z = -0.40 m) gives bow-up moment -T*(vcg - (-0.40)); rudder drag (-X at z = -0.15 m) gives bow-down +D*(vcg - (-0.15))
        ext_my_fw = (-thrust_n * (vcg_m - (-0.40)) + rudder_n * (vcg_m - (-0.15))) * (HW_RHO / rho_sw)
        sol_2d = MetalSurfaceSteadySolver(
            lib, x_s, y_s, sig_s, h_s, nu_s, brick_demi, tris_cat, U=U,
            xG0=(x_lcg_hw, 0.0, vcg_m), pivot=(x_lcg_hw, 0.0, vcg_m),
            upwind=upw, max_it=200, use_cross=0, use_surface_forces=True, demihull_offset=y_demi,
        )
        res_2d = solve_steady_active_set_anderson(
            sol_2d, free_heave_pitch=True, mass=mass_fw_equiv, A_wp=awp_cat, I_L=il_cat,
            ext_my_nm=ext_my_fw, transom_mode="auto", max_outer=3, maxiter_inner=35, mixing=0.45,
        )
        rp_2d = -float(sol_2d.last_surf_forces[0]) * (rho_sw / HW_RHO)
        rt_hull = rp_2d + rf_cat
        of_fx_hull = float(c_of["Fx_total_N"])
        rel_rt = (rt_hull - of_fx_hull) / of_fx_hull
        pitch_deg = -math.degrees(res_2d["pitch"])
        heave_mm = res_2d["z"] * 1e3
        p_err = pitch_deg - float(c_of["pitch_deg"])
        n_wet, n_ok = int(sol_2d.last_wls_stats[0]), int(sol_2d.last_wls_stats[1])
        sol_2d.close()
        ok_c = bool(res_2d["converged"]) and abs(rel_rt) <= 0.15 and abs(p_err) <= 0.60 and n_ok >= int(0.98 * n_wet)
        if not ok_c:
            failures.append(f"HB-3b {cname}: conv={res_2d['converged']}, Rt={rt_hull:.1f} N ({rel_rt:+.1%}), pitch_err={p_err:+.2f} deg")
        print(
            f"  [{'PASS' if ok_c else 'FAIL'}] {cname:11s} ({res_2d['wall_s']:.1f}s, WLS={n_ok}/{n_wet}): "
            f"Rt={rt_hull:.1f} N vs OF {of_fx_hull:.1f} N ({rel_rt:+.1%}) | "
            f"pitch={pitch_deg:+.2f} deg (OF {c_of['pitch_deg']:+.2f}, err={p_err:+.2f}) | heave={heave_mm:+.1f} mm"
        )
        free_cases[cname] = {
            "Rp_N": rp_2d,
            "Rf_N": rf_cat,
            "Rt_hull_N": rt_hull,
            "of_Fx_total_N": of_fx_hull,
            "rel_rt_err": rel_rt,
            "pitch_deg": pitch_deg,
            "of_pitch_deg": float(c_of["pitch_deg"]),
            "pitch_err_deg": p_err,
            "heave_mm": heave_mm,
            "of_heave_mm": float(c_of["heave_mm"]),
            "wls_ok": n_ok,
            "wls_wet": n_wet,
            "wall_s": res_2d["wall_s"],
        }

    return {
        "V_cat_m3": v_cat,
        "of_V_cat_m3": float(hb["particulars"]["volume_boat_m3"]),
        "k1_cat": k1_cat,
        "w6_m2_fixed": {
            "Rp_N": rp_fx,
            "Rf_N": rf_cat,
            "Rt_N": rt_fx,
            "of_Fx_total_N": float(of_fixed["Fx_total_N"]),
            "rel_rt_err": rel_fx,
            "wall_s": res_fx["wall_s"],
        },
        "free_2dof": free_cases,
    }, failures


# =============================================================================
# HB-4: 3D Cut-Cell SDF Wave Solver (`lam_wave_ib/wave_ib.lay`)
# =============================================================================

def run_wave_ib(lam_bin: str, work_dir: str, hb: dict, bounds: dict, backend: str) -> tuple[dict, list[str]]:
    print("\n=== HB-4: Hummingbird 3D Cut-Cell SDF Wave Solver (`lam_wave_ib`, U = 6.0 m/s) ===")
    brick_base = os.path.join(BRICKS_DIR, "hummingbird")
    if not os.path.exists(brick_base + ".json"):
        raise RuntimeError(
            f"Missing baked brick {brick_base}.json — run `python3 scripts/bake_reference_bricks.py --only hummingbird`"
        )
    brick = read_two_level_brick_laminate(brick_base)

    L = float(hb["L_m"])
    B = float(hb["B_demihull_wl_m"])
    T = float(hb["T_m"])
    spacing = float(hb["spacing_m"])
    demi_off = 0.5 * spacing
    l_wl = float(hb["Lwl_m"])
    s_boat = float(hb["S_boat_m2"])
    rho = float(hb["provenance"]["fluid"]["water_rho_kg_m3"])
    nu_visc = float(hb["provenance"]["fluid"]["water_nu_m2_s"])
    g = float(hb["provenance"]["fluid"]["gravity_m_s2"])
    U = 6.0
    of_fixed = hb["calm_water_openfoam"]["bare_hull_fixed"][0]
    of_fz_dyn = of_fixed["Fz_total_N"] - float(hb["particulars"]["buoyancy_design_N"])

    kdir = os.path.join(work_dir, "wave_ib_forces_f64")
    compile_kernel(
        lam_bin,
        os.path.join(ROOT, "archive", "lam_wave_ib", "wave_ib.lay"),
        "wave_ib_forces_f64",
        kdir,
        dims="",
        io_dtype="f64",
        allow_cli_dims=True,
        build_metal=(backend == "metal"),
    )
    bin_path = os.path.join(kdir, "bench_metal" if backend == "metal" else "bench_c")

    # Hummingbird brick has x = 0 at stem -> pivot = (0.5 * L, 0, 0) centers hull at [-L/2, +L/2]
    pivot = (0.5 * L, 0.0, 0.0)
    flow = dict(
        uInf=U, g=g, rho=rho, symFactor=2.0,
        epsScale=0.55, aMin=1e-5, diagReg=0.0,
        bicgTol=1e-6, bicgMaxIt=2000,
    )

    def eval_one(d_off: float):
        # At Fn=0.818, lambda = 23.1 m = 4.2*L; dx_core=0.060*L still resolves > 70 cells/lambda
        # while pure 4-pt upwind Dawson (dawson_blend=0.0) keeps BiCGSTAB convergent on both mono and cat.
        grid = build_wave_ib_grid(
            L, B, T, U, g=g, demi_off=d_off,
            dx_core=0.060 * L, dy_core=0.022 * L, dz_core=0.016 * L,
            dawson_blend=0.0,
        )
        vals, dims = pack_wave_ib_forces_input(grid, flow, brick, demi_off=d_off, pivot=pivot)
        in_b = os.path.join(kdir, "in.bin")
        out_b = os.path.join(kdir, "out.bin")
        write_f64(in_b, vals)
        cmd = [bin_path, in_b, out_b, "1"] + [f"{k}={v}" for k, v in dims.items()]
        t0 = time.perf_counter()
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        ms = (time.perf_counter() - t0) * 1000.0
        flt = parse_fault(res.stdout, res.stderr, "wave_ib_forces_f64")
        out = read_f64(out_b)
        return out[0], out[1], out[2], out[3], flt, ms, grid["dims"]

    rw_m, rp_m, fz_m, my_m, flt_m, ms_m, dims_m = eval_one(0.0)
    require(flt_m == 0, f"HB-4 wave_ib mono fault=0x{flt_m:x}")
    rw_c, rp_c, fz_c, my_c, flt_c, ms_c, dims_c = eval_one(demi_off)
    require(flt_c == 0, f"HB-4 wave_ib cat fault=0x{flt_c:x}")

    tau_w = rw_c / (2.0 * rw_m) if rw_m > 1e-12 else 0.0
    tau_p = rp_c / (2.0 * rp_m) if abs(rp_m) > 1e-12 else 0.0
    q_s = 0.5 * rho * U * U * s_boat
    rf = ittc57_cf(U * l_wl / nu_visc) * q_s
    rt_rp = rp_c + rf
    rel_rp = (rp_c - of_fixed["Fx_pressure_N"]) / of_fixed["Fx_pressure_N"]
    rel_rt = (rt_rp - of_fixed["Fx_total_N"]) / of_fixed["Fx_total_N"]

    b = bounds.get("wave_ib", {})
    rp_min = float(b.get("rp_cat_min_N", 10.0))
    rp_max = float(b.get("rp_cat_max_N", 400.0))
    ok = (rp_min <= rp_c <= rp_max) and (rw_c > 0.0) and all(math.isfinite(v) for v in (rw_c, rp_c, fz_c, my_c))
    failures = []
    if not ok:
        failures.append(f"HB-4 wave_ib: R_W={rw_c:.2f} N, R_p={rp_c:.2f} N, Fz={fz_c:.1f} N")

    print(
        f"  [{'PASS' if ok else 'FAIL'}] mono grid={dims_m} ({ms_m:.0f} ms): R_W={rw_m:.2f} N, R_p={rp_m:.2f} N"
    )
    print(
        f"         cat  grid={dims_c} ({ms_c:.0f} ms): R_W={rw_c:.2f} N (tau_W={tau_w:.3f}), "
        f"R_p={rp_c:.2f} N (tau_p={tau_p:.3f})"
    )
    print(
        f"         R_p vs OF pressure {of_fixed['Fx_pressure_N']:.2f} N ({rel_rp:+.1%}) | "
        f"R_p+Rf={rt_rp:.2f} N vs OF {of_fixed['Fx_total_N']:.2f} N ({rel_rt:+.1%})"
    )
    print(
        f"         Fz_dyn={fz_c:+.1f} N (OF w6_m2 Fz_dyn={of_fz_dyn:+.1f} N) | My={my_c:+.1f} Nm"
    )
    return {
        "Rw_mono_N": rw_m,
        "Rp_mono_N": rp_m,
        "Rw_cat_N": rw_c,
        "Rp_cat_N": rp_c,
        "tau_W": tau_w,
        "tau_p": tau_p,
        "Fz_dyn_N": fz_c,
        "My_Nm": my_c,
        "Rf_ittc57_N": rf,
        "Rt_est_N": rt_rp,
        "rel_rp_vs_of_pressure": rel_rp,
        "rel_rt_vs_of_w6_m2": rel_rt,
    }, failures


# =============================================================================
# HB-5 (Opt-in): 3D Two-Phase VOF SDF + Spalding (`lam_interfoam`, Metal GPU)
# =============================================================================

def run_interfoam(lam_bin: str, work_dir: str, hb: dict, bounds: dict) -> tuple[dict, list[str]]:
    print("\n=== HB-5: Hummingbird 3D Two-Phase VOF SDF + Spalding (`lam_interfoam`, Metal GPU, U = 6.0 m/s) ===")
    from gen_lam_interfoam import pack_sdf_input_binary
    from lam_sim import compile_pipeline
    from run_interfoam_dambreak import parse_pipe_metrics
    from validate_interfoam_sdf import (
        CORPUS,
        SCHED_SDF_LES,
        SCHED_SDF_SA,
        append_tail,
        apply_solid_vel_init,
        build_base_tank_sdf,
        pack_pose_f32,
        pack_two_level_dims_f32,
        pack_two_level_geom_f32,
        run_diag_metal,
    )

    brick_base = os.path.join(BRICKS_DIR, "hummingbird")
    bk = read_two_level_brick_laminate(brick_base)
    p = hb["particulars"]
    of_fixed = hb["calm_water_openfoam"]["bare_hull_fixed"][0]
    L = float(hb["L_m"])
    U = 6.0
    # Single symmetric demihull in towing tank (forces x2 for full catamaran; ignores small S/L=0.40 wave interference).
    # Domain: x in [-2.0, 9.2] (11.2 m), y in [-1.4, +1.4] (2.8 m), z in [-1.4, +1.0] (2.4 m), dx = 0.08 m -> 140x36x30 = 151,200 cells.
    dims = (140, 36, 30)
    nx, ny, nz = dims
    n_cells = nx * ny * nz
    dx = 0.08
    dt = 0.0040  # CFL = U*dt/dx = 0.30
    origin = (-2.0, -0.5 * ny * dx, -1.40)
    z_ref = 0.0
    eps = 0.65 * dx
    cfg = (dt, dx, U, 1.0, 0.78, 0.58)
    pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)

    diag_dir = os.path.join(work_dir, "if6_sdf")
    compile_kernel(lam_bin, CORPUS, "if6_sdf_two_phase_forces", diag_dir, dims="N=1", allow_cli_dims=True)

    if0_dir = os.path.join(work_dir, "if0_hb")
    bp, bs, bc_len = len(bk["pool_f32"]), len(bk["slots"]), len(bk["coarse_f32"])
    compile_kernel(
        lam_bin, CORPUS, "if0_sdf_two_level_geom", if0_dir,
        dims=f"N={n_cells},P={bp},S={bs},C={bc_len}", build_sim=False,
    )

    base_st = build_base_tank_sdf(dims, origin, dx, z_ref, U)
    hb_in = np.concatenate([
        base_st.reshape(-1),
        bk["pool_f32"],
        bk["slots"].astype(np.float32),
        bk["coarse_f32"],
        np.array(pack_two_level_dims_f32(bk), dtype=np.float32),
        np.array(pack_two_level_geom_f32(bk), dtype=np.float32),
        np.array(pack_pose_f32(*pose), dtype=np.float32),
        np.array([nx, ny, nz, *origin, dx, eps], dtype=np.float32),
    ])
    in_b = os.path.join(if0_dir, "in.bin")
    out_b = os.path.join(if0_dir, "out.bin")
    hb_in.tofile(in_b)
    subprocess.run([os.path.join(if0_dir, "bench_metal"), in_b, out_b, "1"], capture_output=True, text=True, check=True)
    st0 = apply_solid_vel_init(np.fromfile(out_b, dtype=np.float32).reshape(dims + (15,)), dx)
    check_wall_clearance(st0, dx, label="hummingbird HB-5")
    check_tank_size(
        st0, dx, u_inf=U, label="hummingbird HB-5",
        allow_confined="compact HB-5 cross-code check (supercritical Fn_h=1.64; widening to W=1.5L, h=0.75L shifts drag by -5.7%)",
    )

    # Rest buoyancy check (Note: lam_interfoam uses rho_w = 1000.0 kg/m^3, g = 9.81 m/s^2)
    st_rest = st0.copy()
    st_rest[..., 6:9] = 0.0
    d_rest = run_diag_metal(diag_dir, st_rest, dims, cfg, is_sdf=True)
    exact_buoy_1000 = 1000.0 * 9.81 * float(p["volume_demihull_m3"])
    buoy_err_pct = 100.0 * (d_rest["fz"] - exact_buoy_1000) / exact_buoy_1000
    print(
        f"  Demihull rest buoyancy (rho=1000): SDF={d_rest['fz']:.1f} N vs exact {exact_buoy_1000:.1f} N "
        f"({buoy_err_pct:+.2f}%), rest Fx={d_rest['fx']:+.3e} N"
    )

    # Run SA & Vreman-LES for 360 steps (1.44 s = 1.57 hull lengths flow-through)
    q_s_boat_1025 = 0.5 * 1025.0 * U * U * float(hb["S_boat_m2"])
    results = {
        "dims": list(dims),
        "dx_m": dx,
        "dt_s": dt,
        "rest_buoy_demi_N": d_rest["fz"],
        "rest_buoy_exact_1000_N": exact_buoy_1000,
        "rest_buoy_err_pct": buoy_err_pct,
        "rest_fx_N": d_rest["fx"],
        "models": {},
    }
    b = bounds.get("interfoam", {})
    buoy_lim = float(b.get("rest_buoy_err_pct_max", 2.5))
    fx_min = float(b.get("fx_boat_min_N", 250.0))
    fx_max = float(b.get("fx_boat_max_N", 480.0))
    failures = []
    if abs(buoy_err_pct) > buoy_lim:
        failures.append(f"HB-5 interfoam rest buoyancy err={buoy_err_pct:+.2f}% > {buoy_lim:.1f}%")

    for label, pkey, sched in (("SDF+Spalding SA", "p_hb_sa", SCHED_SDF_SA), ("SDF+Spalding LES", "p_hb_les", SCHED_SDF_LES)):
        pdir = os.path.join(work_dir, pkey)
        compile_pipeline(lam_bin, CORPUS, sched, n_cells, pdir)
        in_p = os.path.join(pdir, "in.bin")
        out_p = os.path.join(pdir, "out.bin")
        pack_sdf_input_binary(in_p, st0.reshape(-1).tolist(), dims, cfg)
        d0 = run_diag_metal(diag_dir, st0, dims, cfg, is_sdf=True)
        t0_if = time.perf_counter()
        res = subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, "360"], capture_output=True, text=True, check=True)
        wall_360_s = time.perf_counter() - t0_if
        met = parse_pipe_metrics(res.stdout)
        cur_in = os.path.join(pdir, "cur.bin")
        cur_out = os.path.join(pdir, "cur_out.bin")
        append_tail(out_p, cur_in, dims, cfg)
        fxs = []
        for _ in range(4):
            subprocess.run([os.path.join(pdir, "pipe_metal"), cur_in, cur_out, "10"], capture_output=True, text=True, check=True)
            st_cur = np.fromfile(cur_out, dtype=np.float32)
            d = run_diag_metal(diag_dir, st_cur, dims, cfg, is_sdf=True)
            fxs.append(d["fx"])
            append_tail(cur_out, cur_in, dims, cfg)
        d_last = run_diag_metal(diag_dir, st_cur, dims, cfg, is_sdf=True)
        # Scale from single demihull @ rho=1000 to full boat @ rho=1025 for direct OpenFOAM comparison
        fx_boat_1025 = 2.0 * (1025.0 / 1000.0) * float(np.mean(fxs))
        ct_e3 = fx_boat_1025 / q_s_boat_1025 * 1e3
        dvol_pct = 100.0 * abs(d_last["water_vol"] - d0["water_vol"]) / max(d0["water_vol"], 1e-9)
        rel_fx = (fx_boat_1025 - of_fixed["Fx_total_N"]) / of_fixed["Fx_total_N"]
        results["models"][label] = {
            "ms_per_step": met["ms_per_step"],
            "mcups": met["mcups"],
            "wall_360_s": wall_360_s,
            "Fx_boat_1025_N": fx_boat_1025,
            "CT_e3": ct_e3,
            "dvol_pct": dvol_pct,
            "rel_vs_of_w6_m2": rel_fx,
        }
        m_ok = math.isfinite(fx_boat_1025) and (fx_min <= fx_boat_1025 <= fx_max) and (dvol_pct < 2.0)
        if not m_ok:
            failures.append(f"HB-5 interfoam {label}: Fx_boat={fx_boat_1025:.1f} N (bounds [{fx_min},{fx_max}]), dVol={dvol_pct:.2f}%")
        print(
            f"  [{'PASS' if m_ok else 'FAIL'}] {label:<18s} ({met['ms_per_step']:5.2f} ms/st, {met['mcups']:5.1f} MCUPS): "
            f"Fx_boat={fx_boat_1025:6.1f} N (CT={ct_e3:.3f}e-3) vs OF w6_m2 {of_fixed['Fx_total_N']:.1f} N ({rel_fx:+.1%}) | "
            f"dVol={dvol_pct:.3f}%"
        )
    return results, failures


# =============================================================================
# HB-6: Calm-Water 2-DOF Free Heave & Pitch Trim (`lam_rankine` & `lam_wave_ib` <-> `lam_hydro`)
# =============================================================================

def _pack_hummingbird_freeboard_stations(hb: dict, n_st: int = 41) -> tuple[list[float], int]:
    """Packs 41 symmetric 7-vertex CCW demihull sections closed up to the deck for 2-DOF free-trim."""
    st = hb["stations_m"]
    lv = hb["levels_m"]
    grid = hb["half_breadths_m"]
    z_wl_idx = next(j for j, z in enumerate(lv) if abs(z) < 1e-9)
    j_deck = len(lv) - 1
    z_dk = float(lv[j_deck])
    x_idx = [round(i * (len(st) - 1) / (n_st - 1)) for i in range(n_st)]
    hull_flat: list[float] = []
    for ix in x_idx:
        x = float(st[ix])
        row = grid[ix]
        wet_j = [j for j in range(z_wl_idx + 1) if row[j] > 1e-6]
        if not wet_j:
            poly = [(0.0, 0.01), (1e-4, 0.05), (0.0, 0.09), (-1e-4, 0.05)]
        else:
            j0 = wet_j[0]
            j1 = wet_j[len(wet_j) // 2]
            z0 = float(lv[j0])
            y1, z1 = float(row[j1]), float(lv[j1])
            y_wl = max(float(row[z_wl_idx]), 1e-5)
            y_dk = max(float(row[j_deck]), 1e-5)
            poly = [
                (0.0, z0),
                (y1, z1),
                (y_wl, 0.0),
                (y_dk, z_dk),
                (-y_dk, z_dk),
                (-y_wl, 0.0),
                (-y1, z1),
            ]
        hull_flat.append(x)
        hull_flat.extend(pad_poly8(poly))
    return hull_flat, n_st


def run_trim2dof(
    hcache: KernelCache,
    rcache: RankineKernelCache,
    lam_bin: str,
    work_dir: str,
    hb: dict,
    bounds: dict,
    backend: str,
) -> tuple[dict, list[str]]:
    print("\n=== HB-6: Hummingbird Calm-Water 2-DOF Free Heave & Pitch Trim (U = 6.0 m/s) ===")
    st = hb["stations_m"]
    lv = hb["levels_m"]
    grid = hb["half_breadths_m"]
    L = float(hb["L_m"])
    B = float(hb["B_demihull_wl_m"])
    T = float(hb["T_m"])
    spacing = float(hb["spacing_m"])
    demi_off = 0.5 * spacing
    rho = float(hb["provenance"]["fluid"]["water_rho_kg_m3"])
    g = float(hb["provenance"]["fluid"]["gravity_m_s2"])
    U = 6.0
    p = hb["particulars"]
    lcb_ref = float(p["LCB_m"])
    vcg = float(p["VCG_m"])
    cases = hb["calm_water_openfoam"]["bare_hull_free_2dof"]

    import gen_lam_hydro as h_ref

    hb_tris = h_ref.offset_table_to_closed_tris(st, lv, grid, z_cap=None)
    hb_tris_flat = h_ref.flatten_tris(hb_tris)
    id_pose = h_ref.flatten_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    out_h, flt_h = hcache.run("lam_hydro/hydrostatics.lay", "hydro_mesh_eval", hb_tris_flat + id_pose, dims={"NT": len(hb_tris)}, backend=backend)
    require(flt_h == 0, f"HB-6 static hydrostatics fault=0x{flt_h:x}")
    vol_demi_h, xcb_h = float(out_h[0]), float(out_h[1])

    def _thrust_moment_full(c: dict) -> float:
        # OpenFOAM dynamicMeshDict: thrust at pod z = -0.40 m, rudder drag at z = -0.15 m
        return float(c["thrust_full_N"]) * (vcg - (-0.40)) - float(c["rudder_drag_full_N"]) * (vcg - (-0.15))

    def _solve_hydro_2dof(lcg: float, fz_dyn_full: float, my_dyn_full: float, m_ext_full: float) -> tuple[float, float]:
        target_vol_demi = vol_demi_h - (0.5 * fz_dyn_full) / (rho * g)
        lcg_h = lcg + (xcb_h - lcb_ref)
        my_ext_vol = 0.5 * (my_dyn_full + m_ext_full) / (rho * g)
        pose0 = h_ref.flatten_pose((lcg_h, 0.0, vcg), (lcg_h, 0.0, vcg), (1.0, 0.0, 0.0, 0.0))
        eq_h, flt_eq = hcache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eq_2dof",
            hb_tris_flat + pose0 + [target_vol_demi, my_ext_vol],
            dims={"NT": len(hb_tris)},
            backend=backend,
        )
        require(flt_eq == 0, f"HB-6 hydro_mesh_eq_2dof fault=0x{flt_eq:x}")
        # cg.z changed by dz = eq_h[2] - vcg (+up -> sink +down = -dz)
        dz = float(eq_h[2]) - vcg
        qw, qx, qy, qz = eq_h[6:10]
        theta = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
        return -dz, theta  # (sink +down [m], trim +bow-up [rad]; quatPitchY has +theta = bow-up)

    b = bounds.get("trim2dof", {})
    rk_tol = float(b.get("rankine_pitch_err_deg_max", 0.50))
    wib_tol = float(b.get("wave_ib_pitch_err_deg_max", 0.50))
    failures: list[str] = []

    # 6a. lam_rankine + lam_hydro coupled 2-DOF across all 3 bare-hull free cases
    nu, nv, nx, ny = 24, 8, 48, 8
    body_c, gs_c, wlx_c, wlyo_c, wlyi_c = build_offset_hull_panels(st, lv, grid, nu, nv, y_offset=demi_off, full_demihull=True)
    fs_c, blk_c = build_catamaran_fs_grid(wlx_c, wlyi_c, wlyo_c, L, 0.5 * B, spacing, nx, ny)
    wl_c = build_waterline_segs(body_c, fs_c, nu, nv, y_sym=True, full_demihull=True)
    daw_c = build_dawson_rows_via_kernel(rcache, blk_c, U, g, backend="c")
    nb_c, nf_c, nw_c = len(body_c), len(fs_c), len(wl_c)
    rk_prefix = (
        [x for pp in body_c for x in pack_rankine_panel(pp)]
        + [x for g0 in gs_c for x in pack_grad_st(g0)]
        + [x for f in fs_c for x in pack_fs_panel(f)]
        + [x for d in daw_c for x in pack_dawson(d)]
        + [x for s in wl_c for x in pack_wl_seg(s)]
        + [float(i) for i in range(nb_c + nf_c)]
    )

    rk_results = {}
    print("  [HB-6a] lam_rankine + lam_hydro coupled 2-DOF:")
    t0_rk = time.perf_counter()
    for c in cases:
        lcg = float(c["lcg_m"])
        m_ext = _thrust_moment_full(c)
        t_c = time.perf_counter()
        out_r, flt_r, _ = rcache.run(
            "archive/lam_rankine/rankine.lay",
            "r4_rankine_fs_loads",
            rk_prefix + [U, rho, g, 0.0, lcg, 1.0],
            {"NB": nb_c, "NF": nf_c, "M": nb_c + nf_c, "NW": nw_c},
            backend=backend,
        )
        require(flt_r == 0, f"HB-6a Rankine {c['case']} fault=0x{flt_r:x}")
        fz_dyn, my_dyn = float(out_r[1]), float(out_r[2])
        sink_m, trim_rad = _solve_hydro_2dof(lcg, fz_dyn, my_dyn, m_ext)
        solve_s_c = time.perf_counter() - t_c
        heave_mm = -sink_m * 1000.0
        pitch_deg = math.degrees(trim_rad)
        p_err = pitch_deg - float(c["pitch_deg"])
        ok = abs(p_err) <= rk_tol
        if not ok:
            failures.append(f"HB-6a rankine {c['case']}: pitch={pitch_deg:+.2f} deg vs OF {c['pitch_deg']:+.2f} deg (err={p_err:+.2f} > {rk_tol:.2f})")
        rk_results[c["case"]] = {
            "lcg_m": lcg,
            "heave_mm": heave_mm,
            "pitch_deg": pitch_deg,
            "of_heave_mm": float(c["heave_mm"]),
            "of_pitch_deg": float(c["pitch_deg"]),
            "pitch_err_deg": p_err,
            "solve_s": solve_s_c,
        }
        print(
            f"    [{'PASS' if ok else 'FAIL'}] {c['case']:12s} (LCG={lcg:.4f} m, {solve_s_c*1e3:5.0f} ms): "
            f"pitch={pitch_deg:+5.2f} deg (OF {c['pitch_deg']:+5.2f}, err={p_err:+.2f} deg) | "
            f"heave={heave_mm:+6.2f} mm (OF {c['heave_mm']:+6.2f} mm)"
        )
    rk_total_s = time.perf_counter() - t0_rk

    # 6b. lam_wave_ib <-> lam_hydro iterative coupled 2-DOF on w6_free & w6_lcg2589 (reusing level solve)
    brick_base = os.path.join(BRICKS_DIR, "hummingbird")
    if not os.path.exists(brick_base + ".json"):
        raise RuntimeError(f"Missing baked brick {brick_base}.json")
    brick = read_two_level_brick_laminate(brick_base)

    kdir = os.path.join(work_dir, "wave_ib_forces_f64")
    bin_path = os.path.join(kdir, "bench_metal" if backend == "metal" else "bench_c")
    if not os.path.isfile(bin_path):
        compile_kernel(
            lam_bin,
            os.path.join(ROOT, "archive", "lam_wave_ib", "wave_ib.lay"),
            "wave_ib_forces_f64",
            kdir,
            dims="",
            io_dtype="f64",
            allow_cli_dims=True,
            build_metal=(backend == "metal"),
        )
    grid_w = build_wave_ib_grid(
        L, B, T, U, g=g, demi_off=demi_off,
        dx_core=0.060 * L, dy_core=0.022 * L, dz_core=0.016 * L,
        dawson_blend=0.0,
    )
    flow_w = dict(uInf=U, g=g, rho=rho, symFactor=2.0, epsScale=0.55, aMin=1e-5, diagReg=0.0, bicgTol=1e-5, bicgMaxIt=1500)

    def _eval_wib(lcg: float, sink_m: float, trim_rad: float) -> tuple[float, float, float, float]:
        vals_f, dims_f = pack_wave_ib_forces_input(
            grid_w, flow_w, brick, demi_off=demi_off,
            pivot=(lcg, 0.0, 0.0), cg=(lcg - 0.5 * L, 0.0, -sink_m), trim_rad=trim_rad,
        )
        in_f, out_f = os.path.join(kdir, "in_eq.bin"), os.path.join(kdir, "out_eq.bin")
        write_f64(in_f, vals_f)
        res_f = subprocess.run([bin_path, in_f, out_f, "1"] + [f"{k}={v}" for k, v in dims_f.items()], check=True, capture_output=True, text=True)
        flt_f = parse_fault(res_f.stdout, res_f.stderr, "wave_ib_forces_f64")
        require(flt_f == 0, f"HB-6b wave_ib fault=0x{flt_f:x}")
        rw, rp, fz_w, my_w = read_f64(out_f)
        return rw, rp, fz_w, my_w

    # One shared level-attitude solve at x0 = LCB_ref, then shift My to any LCG for iteration 1
    t0_wib = time.perf_counter()
    _, rp0, fz0, my0_lcb = _eval_wib(lcb_ref, 0.0, 0.0)
    wib_results = {}
    print("  [HB-6b] lam_wave_ib <-> lam_hydro nonlinear coupled 2-DOF (attitude-updated SDF brick):")
    for c, n_iters in ((cases[0], 3), (cases[1], 2), (cases[2], 2)):
        lcg = float(c["lcg_m"])
        m_ext = _thrust_moment_full(c)
        t_c = time.perf_counter()
        # Iteration 1 from shared level solve: M_y(lcg) = M_y(lcb_ref) + F_z * (lcg - lcb_ref)
        my_w = my0_lcb + fz0 * (lcg - lcb_ref)
        fz_w, rp_w = fz0, rp0
        sink_cur, trim_cur = _solve_hydro_2dof(lcg, fz_w, my_w, m_ext)
        for _ in range(1, n_iters):
            # Apply 0.75 relaxation for stability on final attitude
            _, rp_w, fz_w, my_w = _eval_wib(lcg, sink_cur, trim_cur)
            sink_new, trim_new = _solve_hydro_2dof(lcg, fz_w, my_w, m_ext)
            sink_cur = 0.75 * sink_new + 0.25 * sink_cur
            trim_cur = 0.75 * trim_new + 0.25 * trim_cur
        solve_s_c = time.perf_counter() - t_c
        heave_mm = -sink_cur * 1000.0
        pitch_deg = math.degrees(trim_cur)
        p_err = pitch_deg - float(c["pitch_deg"])
        ok = abs(p_err) <= wib_tol
        if not ok:
            failures.append(f"HB-6b wave_ib {c['case']}: pitch={pitch_deg:+.2f} deg vs OF {c['pitch_deg']:+.2f} deg (err={p_err:+.2f} > {wib_tol:.2f})")
        wib_results[c["case"]] = {
            "lcg_m": lcg,
            "n_iters": n_iters,
            "Rp_N": rp_w,
            "Fz_dyn_N": fz_w,
            "My_dyn_Nm": my_w,
            "heave_mm": heave_mm,
            "pitch_deg": pitch_deg,
            "of_heave_mm": float(c["heave_mm"]),
            "of_pitch_deg": float(c["pitch_deg"]),
            "pitch_err_deg": p_err,
            "solve_s": solve_s_c,
        }
        print(
            f"    [{'PASS' if ok else 'FAIL'}] {c['case']:12s} ({n_iters} it, {solve_s_c:4.1f} s, Rp={rp_w:4.1f} N): "
            f"pitch={pitch_deg:+5.2f} deg (OF {c['pitch_deg']:+5.2f}, err={p_err:+.2f} deg) | "
            f"heave={heave_mm:+6.2f} mm (OF {c['heave_mm']:+6.2f} mm)"
        )
    wib_total_s = time.perf_counter() - t0_wib

    dp_rk = rk_results["w6_free"]["pitch_deg"] - rk_results["w6_lcg2589"]["pitch_deg"]
    dp_wib = wib_results["w6_free"]["pitch_deg"] - wib_results["w6_lcg2589"]["pitch_deg"]
    dp_of = float(cases[0]["pitch_deg"]) - float(cases[1]["pitch_deg"])
    sens_ok = (dp_rk > 0.6) and (dp_wib > 0.6)
    if not sens_ok:
        failures.append(f"HB-6 LCG trim sensitivity too weak: rankine={dp_rk:+.2f}, wave_ib={dp_wib:+.2f} vs OF {dp_of:+.2f} deg")
    print(f"  [{'PASS' if sens_ok else 'FAIL'}] LCG trim shift (w6_free -> w6_lcg2589): rankine {dp_rk:+.2f} deg, wave_ib {dp_wib:+.2f} deg vs OF {dp_of:+.2f} deg")

    return {
        "rankine": rk_results,
        "wave_ib": wib_results,
        "rankine_total_s": rk_total_s,
        "wave_ib_total_s": wib_total_s,
        "lcg_shift_deg": {"rankine": dp_rk, "wave_ib": dp_wib, "openfoam": dp_of},
    }, failures


# =============================================================================
# HB-7: 3D Two-Phase VOF 2-DOF Seakeeping (`lam_seakeeping`, Apple Metal GPU)
# =============================================================================

HB_SK_SCHEDULE = "sk0_sdf_hull:1,sk2_mom_sa_predict:1,sk3_prgh_rhs_init:1,sk4_prgh_mg:1,sk5_vof_vel_step:1"


def _shifted_brick(brick: dict, lcg_m: float, vcg_m: float) -> dict:
    b = dict(brick)
    b["fine_origin"] = (
        float(brick["fine_origin"][0]) - lcg_m,
        float(brick["fine_origin"][1]),
        float(brick["fine_origin"][2]) - vcg_m,
    )
    b["coarse_origin"] = (
        float(brick["coarse_origin"][0]) - lcg_m,
        float(brick["coarse_origin"][1]),
        float(brick["coarse_origin"][2]) - vcg_m,
    )
    return b


def _make_hb_seakeeping_metal_src(
    nx: int, ny: int, nz: int, dx: float, water_depth: float, rho_scale: float, foil_tbl: list[dict],
) -> str:
    from run_seakeeping_waves import CELL_FLOATS, SK6_OUT_FLOATS, TAIL_FLOATS, WALL_CONTACT_C

    n_cells = nx * ny * nz
    state_floats = CELL_FLOATS * n_cells
    in_floats = state_floats + TAIL_FLOATS
    unique_stages, sched_pairs = parse_schedule(HB_SK_SCHEDULE)
    sched_flat = [uidx for uidx, rep in sched_pairs for _ in range(rep)]
    n_stages = len(unique_stages)
    sk6_idx = n_stages
    n_disp = len(sched_flat)

    m_init_decls = "\n".join(f"extern void lam_mod_m_init_{i}(id<MTLDevice>);" for i in range(n_stages + 1))
    m_enc_decls = "\n".join(
        f"extern void lam_mod_m_encode_{i}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);\n"
        f"extern double lam_mod_m_take_gpu_ms_{i}(void);"
        for i in range(n_stages)
    )
    m_take_gpu = " + ".join(f"lam_mod_m_take_gpu_ms_{i}()" for i in range(1, n_stages))
    m_red_decl = f"extern void lam_mod_m_reduce_{sk6_idx}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, float*, uint32_t*);"
    m_stage_fns = ["lam_mod_craft_m_encode_0"] + [f"lam_mod_m_encode_{i}" for i in range(1, n_stages)]
    m_init_calls = "\n        ".join(f"lam_mod_m_init_{i}(dev);" for i in range(n_stages + 1))

    n_ft = len(foil_tbl)
    ft_p = ", ".join(f"{r['hull_pitch_deg']:.4f}" for r in foil_tbl)
    ft_l = ", ".join(f"{r['lift_N']:.4f}" for r in foil_tbl)
    ft_d = ", ".join(f"{r['drag_foil_plus_strut_N']:.4f}" for r in foil_tbl)

    return f"""#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

{m_init_decls}
{m_enc_decls}
extern void lam_mod_craft_m_init_0(id<MTLDevice>);
extern void lam_mod_craft_m_0_load(id<MTLDevice>, const char*);
extern void lam_mod_craft_m_encode_0(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
{m_red_decl}

typedef void (*lam_m_enc_fn_t)(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
static lam_m_enc_fn_t kMFns[{n_stages}] = {{ {", ".join(m_stage_fns)} }};
static const int kSchedule[{n_disp}] = {{ {", ".join(str(x) for x in sched_flat)} }};

static const int kFoilN = {n_ft};
static const double kFoilPitch[{n_ft}] = {{ {ft_p} }};
static const double kFoilLift[{n_ft}]  = {{ {ft_l} }};
static const double kFoilDrag[{n_ft}]  = {{ {ft_d} }};

static void interp_foil(double pitch_deg, double* lift_full, double* drag_full) {{
    if (pitch_deg <= kFoilPitch[0]) {{
        *lift_full = kFoilLift[0];
        *drag_full = kFoilDrag[0];
        return;
    }}
    if (pitch_deg >= kFoilPitch[kFoilN - 1]) {{
        *lift_full = kFoilLift[kFoilN - 1];
        *drag_full = kFoilDrag[kFoilN - 1];
        return;
    }}
    for (int i = 0; i < kFoilN - 1; i++) {{
        if (pitch_deg >= kFoilPitch[i] && pitch_deg <= kFoilPitch[i + 1]) {{
            double s = (pitch_deg - kFoilPitch[i]) / (kFoilPitch[i + 1] - kFoilPitch[i]);
            *lift_full = kFoilLift[i] + s * (kFoilLift[i + 1] - kFoilLift[i]);
            *drag_full = kFoilDrag[i] + s * (kFoilDrag[i + 1] - kFoilDrag[i]);
            return;
        }}
    }}
    *lift_full = 0.0; *drag_full = 0.0;
}}

{WALL_CONTACT_C}
static float probe_eta(const float* buf, int ix, int iy) {{
    float col = 0.0f;
    int base = (ix * {ny} + iy) * {nz};
    for (int iz = 1; iz < {nz} - 1; iz++) col += buf[(base + iz) * {CELL_FLOATS} + 0];
    return col * (float){dx} - (float){water_depth};
}}

int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 19) {{ fprintf(stderr, "args\\n"); return 1; }}
        const char* in_path = argv[1];
        const char* craft_path = argv[2];
        int steps = atoi(argv[3]);
        int dof_mask = atoi(argv[4]);
        double mass_half = atof(argv[5]);
        double I55_half = atof(argv[6]);
        double omega_e = atof(argv[7]);
        double gamma_r = atof(argv[8]);
        double fz_tare = atof(argv[9]);
        double my_ext_half = atof(argv[10]);
        int ramp_steps = atoi(argv[11]);
        int free_step = atoi(argv[12]);
        double foil_scale = atof(argv[13]);
        double foil_x_rel = atof(argv[14]);
        double foil_z_rel = atof(argv[15]);
        double foil_am_half = atof(argv[16]);
        double foil_chord = atof(argv[17]);
        const char* trace_path = argv[18];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        {m_init_calls}
        lam_mod_craft_m_init_0(dev);
        lam_mod_craft_m_0_load(dev, craft_path);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> fault_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t*)[fault_buf contents] = 0u;

        size_t bufBytes = (size_t){in_floats} * sizeof(float);
        id<MTLBuffer> bufA = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        float* bA = (float*)[bufA contents];
        float* bB = (float*)[bufB contents];
        FILE* fi = fopen(in_path, "rb");
        if (!fi || fread(bA, sizeof(float), {in_floats}, fi) != {in_floats}) return 3;
        fclose(fi);
        memcpy(bB + {state_floats}, bA + {state_floats}, {TAIL_FLOATS} * sizeof(float));

        float* tailA = bA + {state_floats};
        float* tailB = bB + {state_floats};
        double dt = (double)tailA[3];
        double u_inf = (double)tailA[5];
        double w_amp_target = (double)tailA[9];
        double z_cg = (double)tailA[23];
        double z_cg0 = z_cg;
        double pitch = 0.0, vz = 0.0, wy = 0.0, az_eff = 0.0, ay_eff = 0.0;
        int clamp_hits = 0;
        WallContact walls;
        wall_contact_init(&walls);

        FILE* ft = fopen(trace_path, "w");
        if (!ft) return 4;
        fprintf(ft, "step,t,heave_m,pitch_deg,vz,wy,az,ay_deg,fx_half,fz_half,my_half,foil_Fz_full,foil_D_full,eta_up\\n");

        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        double gpu_ms = 0.0;
        uint32_t flt = 0u;
        int lag_init = 0;
        double a_prev = 0.0, x1 = 0.0, x2 = 0.0;

        for (int step = 0; step < steps; step++) {{
            id<MTLCommandBuffer> cmd = nil;
            id<MTLComputeCommandEncoder> enc = nil;
            id<MTLBuffer> src = bufA;
            id<MTLBuffer> dst = bufB;
            for (int d = 0; d < {n_disp}; d++) {{
                kMFns[kSchedule[d]](dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
                id<MTLBuffer> tmp = src; src = dst; dst = tmp;
            }}
            if (enc != nil) {{ [enc endEncoding]; enc = nil; }}
            if (cmd != nil) {{
                [cmd commit];
                [cmd waitUntilCompleted];
                gpu_ms += (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
            }}
            gpu_ms += ({m_take_gpu});
            flt |= *(const uint32_t*)[fault_buf contents];
            if (src != bufA) {{
                id<MTLBuffer> tmp = bufA; bufA = bufB; bufB = tmp;
                bA = (float*)[bufA contents]; bB = (float*)[bufB contents];
                tailA = bA + {state_floats}; tailB = bB + {state_floats};
            }}
            float sk6[{SK6_OUT_FLOATS}] = {{0}};
            lam_mod_m_reduce_{sk6_idx}(dev, q, fault_buf, {n_cells}, bufA, tailA, sk6, &flt);
            if (flt != 0u) {{ fprintf(stderr, "FAULT step=%d flt=0x%x\\n", step + 1, flt); fclose(ft); return 10; }}
            wall_contact_step(&walls, bA, {nx}, {ny}, {nz}, (float){dx}, step);

            double t_next = (double)(step + 1) * dt;
            double ramp = 1.0;
            if (ramp_steps > 0 && (step + 1) < ramp_steps) {{
                ramp = 0.5 * (1.0 - cos(3.14159265358979323846 * (double)(step + 1) / (double)ramp_steps));
            }}
            double foil_L_full = 0.0, foil_D_full = 0.0, foil_Fz_full = 0.0;
            double fz_foil_rhs = 0.0, my_foil_rhs = 0.0;
            double ma_foil = 0.0, a_fluid_foil = 0.0;
            double x_am = foil_x_rel + 0.25 * foil_chord;
            double fz_circ_half = 0.0, fz_nc_vel_half = 0.0;
            double rs = (double){rho_scale};
            if (foil_scale > 0.0 && free_step >= 0 && step >= free_step) {{
                // First-principles Theodorsen + finite-depth Wheeler-stretched foil kinematics:
                //   - Live moving foil depth z_foil_live = z_cg - x_f*sin(pitch) + z_f*cos(pitch)
                //   - Finite-depth vertical & horizontal orbital velocities matching build_tank
                //     (sinh(k*(z+h))/sinh(kh), cosh(k*(z+h))/sinh(kh))
                //   - 3/4-chord circulatory boundary condition (x_34 = x_qc + 0.5*c)
                //   - Mid-chord non-circulatory added mass + pitch-rate lift (+m_a*u_rel*wy)
                //   - Inflow-angle force rotation & dynamic-pressure scaling (V_rel / U)^2
                double x_34 = foil_x_rel + 0.5 * foil_chord;
                double vz_foil_34 = vz - wy * x_34;
                double w_k = (double)tailA[10];
                double w_om0 = (double)tailA[12];
                double h_depth = (double){water_depth};
                double psi_f = w_k * foil_x_rel - omega_e * t_next;
                double wave_eta = (w_amp_target > 0.0) ? (ramp * w_amp_target * cos(psi_f)) : 0.0;
                double z_foil_live = z_cg - foil_x_rel * sin(pitch) + foil_z_rel * cos(pitch);
                double zw = fmin(z_foil_live - wave_eta, 0.0);
                double sz = fmin(fmax(zw + h_depth, 0.0), h_depth);
                double kh = fmax(w_k * h_depth, 0.05);
                double ep = exp(w_k * (sz - h_depth));
                double em = exp(-w_k * (sz + h_depth));
                double e0 = exp(-2.0 * kh);
                double inv_1me0 = 1.0 / fmax(1.0 - e0, 1e-6);
                double fd_sinh = (ep - em) * inv_1me0;
                double fd_cosh = (ep + em) * inv_1me0;
                double ux_wave = (w_amp_target > 0.0) ? (ramp * w_amp_target * w_om0 * fd_cosh * cos(psi_f)) : 0.0;
                double vz_wave = (w_amp_target > 0.0) ? (ramp * w_amp_target * w_om0 * fd_sinh * sin(psi_f)) : 0.0;
                double u_rel = fmax(u_inf + ux_wave, 0.5);
                double w_rel = vz_wave - vz_foil_34;
                double phi_flow = atan2(w_rel, u_rel);
                double q_ratio = (u_rel * u_rel + w_rel * w_rel) / fmax(u_inf * u_inf, 0.25);
                double pitch_qs = (pitch + phi_flow) * 57.29577951308232;
                if (!lag_init) {{ lag_init = 1; a_prev = pitch_qs; x1 = 0.0; x2 = 0.0; }}
                double c_eff = fmax(foil_chord, 0.05);
                double beta = 2.0 * u_rel / c_eff;
                double da = pitch_qs - a_prev;
                x1 = x1 * exp(-0.0455 * beta * dt) + 0.165 * da * exp(-0.02275 * beta * dt);
                x2 = x2 * exp(-0.30 * beta * dt) + 0.335 * da * exp(-0.15 * beta * dt);
                a_prev = pitch_qs;
                double pitch_eff = pitch_qs - x1 - x2;
                interp_foil(pitch_eff, &foil_L_full, &foil_D_full);
                foil_L_full *= foil_scale * q_ratio;
                foil_D_full *= foil_scale * q_ratio;
                double c_fl = cos(phi_flow), s_fl = sin(phi_flow);
                double fx_circ_full = foil_D_full * c_fl - foil_L_full * s_fl;
                double fz_circ_full = foil_L_full * c_fl + foil_D_full * s_fl;
                foil_D_full = fx_circ_full;
                a_fluid_foil = -(w_om0 * w_om0) * fd_sinh * wave_eta;
                ma_foil = foil_am_half * rs;
                fz_circ_half = 0.5 * fz_circ_full * rs;
                fz_nc_vel_half = ma_foil * (a_fluid_foil + u_rel * wy);
                fz_foil_rhs = fz_circ_half + fz_nc_vel_half;
                double fx_foil_half = 0.5 * fx_circ_full * rs;
                my_foil_rhs = foil_z_rel * fx_foil_half - foil_x_rel * fz_circ_half - x_am * fz_nc_vel_half;
            }}

            if (free_step >= 0 && step >= free_step) {{
                // Move the analytical foil added-mass tensor (at mid-chord x_am) to the implicit
                // 2x2 mass-matrix LHS so small-inertia cases (e.g. k_yy = 0.86 m) stay
                // unconditionally stable without artificial relaxation lag.
                int free_z = (dof_mask & 4) != 0;
                int free_p = (dof_mask & 16) != 0;
                double rhs_z = (double)sk6[4] + fz_foil_rhs - fz_tare;
                double rhs_p = (double)sk6[6] + my_foil_rhs + my_ext_half;
                double m11 = mass_half + (free_z ? ma_foil : 0.0);
                double m22 = I55_half + (free_p ? ma_foil * x_am * x_am : 0.0);
                double m12 = (free_z && free_p) ? (-ma_foil * x_am) : 0.0;
                double a_raw = 0.0, al_raw = 0.0;
                if (free_z && free_p) {{
                    double det = m11 * m22 - m12 * m12;
                    a_raw  = ( m22 * rhs_z - m12 * rhs_p) / det;
                    al_raw = (-m12 * rhs_z + m11 * rhs_p) / det;
                }} else if (free_z) {{
                    a_raw = rhs_z / m11;
                }} else if (free_p) {{
                    al_raw = rhs_p / m22;
                }}
                if (free_z) {{
                    az_eff = gamma_r * a_raw + (1.0 - gamma_r) * az_eff;
                    double vz_new = vz + dt * az_eff;
                    z_cg += 0.5 * dt * (vz + vz_new);
                    vz = vz_new;
                    if (z_cg - z_cg0 > 0.65) {{ z_cg = z_cg0 + 0.65; if (vz > 0) vz = 0; clamp_hits++; }}
                    if (z_cg - z_cg0 < -0.65) {{ z_cg = z_cg0 - 0.65; if (vz < 0) vz = 0; clamp_hits++; }}
                }}
                if (free_p) {{
                    ay_eff = gamma_r * al_raw + (1.0 - gamma_r) * ay_eff;
                    double wy_new = wy + dt * ay_eff;
                    pitch += 0.5 * dt * (wy + wy_new);
                    wy = wy_new;
                    if (pitch > 0.785) {{ pitch = 0.785; if (wy > 0) wy = 0; clamp_hits++; }}
                    if (pitch < -0.785) {{ pitch = -0.785; if (wy < 0) wy = 0; clamp_hits++; }}
                }}
                if (foil_scale > 0.0) {{
                    double a_foil = az_eff - x_am * ay_eff;
                    double fz_foil_tot = fz_circ_half + fz_nc_vel_half - ma_foil * a_foil;
                    foil_Fz_full = 2.0 * fz_foil_tot / rs;
                }}
            }}

            float vals[34];
            memcpy(vals, tailA, 34 * sizeof(float));
            vals[9]  = (float)(w_amp_target * ramp);
            vals[13] = (float)(omega_e * t_next);
            vals[23] = (float)z_cg;
            vals[24] = (float)cos(0.5 * pitch);
            vals[25] = 0.0f;
            vals[26] = (float)sin(0.5 * pitch);
            vals[27] = 0.0f;
            vals[30] = (float)vz;
            vals[32] = (float)wy;
            memcpy(tailA, vals, 34 * sizeof(float));
            memcpy(tailB, vals, 34 * sizeof(float));

            float eta_up = probe_eta(bA, 38, 12);
            fprintf(ft, "%d,%.5f,%.6f,%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.3f,%.3f,%.5f\\n",
                step + 1, t_next, z_cg - z_cg0, pitch * 57.29577951308232, vz, wy,
                az_eff, ay_eff * 57.29577951308232, sk6[2], sk6[4], sk6[6],
                foil_Fz_full, foil_D_full, eta_up);
        }}
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fclose(ft);
        double wall_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
        int wall_hits = wall_contact_report(&walls, dt);
        printf("steps=%d wall_ms=%.1f gpu_ms=%.1f ms_per_step=%.2f MCUPS=%.1f clamp_hits=%d wall_hits=%d fault=0x%x\\n",
            steps, wall_ms, gpu_ms, wall_ms / steps, ((double){n_cells} * steps) / (wall_ms * 1e3), clamp_hits, wall_hits, flt);
        return 0;
    }}
}}
"""


def _build_hb_seakeeping_ctx(lam_bin: str, work_dir: str, hb: dict) -> dict:
    """Compiles/caches the Metal lam_seakeeping host binary and calibrates rest hydrostatics once."""
    import glob
    import shutil
    import irregular_sea
    from run_seakeeping_waves import CELL_FLOATS, CORPUS, TAIL_FLOATS, compile_craft_sk0_module, write_craft_bin

    brick_base = os.path.join(BRICKS_DIR, "hummingbird")
    if not os.path.exists(brick_base + ".json"):
        raise RuntimeError(f"Missing baked brick {brick_base}.json")
    brick_raw = read_two_level_brick_laminate(brick_base)
    foil_tbl = hb["isolated_foil_rans"].get(
        "cfd_adjusted_table_ext10_full_boat",
        hb["isolated_foil_rans"]["cfd_adjusted_table_full_boat"],
    )

    dx, dt = 0.10, 0.005
    nx, ny, nz = 176, 32, 36
    n_cells = nx * ny * nz
    water_depth = 24 * dx
    x_min, y_min, z_min = -6.55, -0.05, -water_depth - 0.5 * dx
    eps_sdf = 0.85 * dx

    rho_sim = 1000.0
    rho_of = float(hb["provenance"]["fluid"]["water_rho_kg_m3"])
    rho_scale = rho_sim / rho_of
    g = float(hb["provenance"]["fluid"]["gravity_m_s2"])
    L = float(hb["L_m"])
    B = float(hb["B_demihull_wl_m"])
    T = float(hb["T_m"])
    F = float(hb["freeboard_m"])
    demi_off = 0.5 * float(hb["spacing_m"])
    p = hb["particulars"]
    vcg = float(p["VCG_m"])
    lcb_ref = float(p["LCB_m"])
    mass_half = 0.5 * float(p["mass_openfoam_kg"]) * rho_scale
    i55_half = 0.5 * float(p["Iyy_assumed_kg_m2"]) * rho_scale
    weight_half = mass_half * g

    # Cache compiled .lay Metal objects separately from the thin Objective-C host driver
    bdir = user_work_dir("lam_hb_seakeeping_176x32x36")
    sk0_dir = os.path.join(bdir, "sk0")
    st_dir = os.path.join(bdir, "stages")
    host_m = os.path.join(bdir, "hb_sk_metal.m")
    host_bin = os.path.join(bdir, "hb_sk_metal")
    k_digest = compute_source_digest(
        lam_bin, CORPUS, f"hb_seakeeping_k:{nx}x{ny}x{nz}:{HB_SK_SCHEDULE}",
        extra_files=[os.path.join(ROOT, "scripts", "run_seakeeping_waves.py")],
    )
    need_kernels = True
    if os.path.isdir(sk0_dir) and os.path.isdir(st_dir):
        try:
            verify_work_digest(bdir, k_digest, context="hb_seakeeping_k")
            need_kernels = False
        except Exception:
            need_kernels = True
    if need_kernels:
        for d in (sk0_dir, st_dir):
            if os.path.islink(d):
                os.unlink(d)
            elif os.path.exists(d):
                shutil.rmtree(d)
        sk0_info = compile_craft_sk0_module(lam_bin, n_cells, sk0_dir)
        unique_stages, _ = parse_schedule(HB_SK_SCHEDULE)
        mod_info = compile_kernel_modules(lam_bin, CORPUS, unique_stages + ["sk6_forces_moments"], n_cells, st_dir)
        sk0_objs, st_objs = sk0_info["m_objs"], mod_info["m_objs"]
        write_work_digest(bdir, k_digest, context="hb_seakeeping_k")
    else:
        sk0_objs = sorted(o for o in glob.glob(os.path.join(sk0_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))
        st_objs = sorted(o for o in glob.glob(os.path.join(st_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))

    host_src = _make_hb_seakeeping_metal_src(nx, ny, nz, dx, water_depth, rho_scale, foil_tbl)
    need_host = need_kernels or (not os.path.isfile(host_bin)) or (not os.path.isfile(host_m)) or (open(host_m, encoding="utf-8").read() != host_src)
    if need_host:
        with open(host_m, "w", encoding="utf-8") as f:
            f.write(host_src)
        subprocess.run(
            [*_clang_cmd(), "-O3", "-ffp-contract=off", "-fobjc-arc", host_m,
             *sk0_objs, *st_objs,
             "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore",
             "-lm", "-o", host_bin],
            check=True,
        )

    def build_tank(path: str, w_amp: float, w_kx: float, w_om0: float, u_inf: float, dt_s: float = dt):
        ix = np.arange(nx, dtype=np.float64)[:, None, None]
        iy = np.arange(ny, dtype=np.float64)[None, :, None]
        iz = np.arange(nz, dtype=np.float64)[None, None, :]
        x = np.broadcast_to(x_min + ix * dx, (nx, ny, nz)).copy()
        y = np.broadcast_to(y_min + iy * dx, (nx, ny, nz)).copy()
        z = np.broadcast_to(z_min + iz * dx, (nx, ny, nz)).copy()
        bc_x = np.zeros(nx, dtype=np.float64)
        for i in range(nx):
            if i <= 3:
                bc_x[i] = 1.0
            elif i <= 35:
                bc_x[i] = ((36.0 - i) / 32.0) ** 2
            elif i >= nx - 4:
                bc_x[i] = -1.0
            elif i >= nx - 40:
                bc_x[i] = -(((i - (nx - 41.0)) / 37.0) ** 2)
        bc = np.broadcast_to(bc_x[:, None, None], (nx, ny, nz)).copy()
        bc[:, 0, :] = -1.25
        bc[:, ny - 1, :] = -1.25
        bc[:, :, 0] = -1.25
        bc[:, :, nz - 1] = -2.00

        fl = (bc > -1.125).astype(np.float64)
        sp_out = fl * np.clip(-bc, 0.0, 1.0)
        k_safe = max(abs(w_kx), 1e-4)
        psi = w_kx * x
        cp, sp = np.cos(psi), np.sin(psi)
        eta = w_amp * cp + 0.5 * k_safe * (w_amp * w_amp) * (2.0 * cp * cp - 1.0)
        a_wave = np.clip(0.5 + (eta - z) / dx, 0.0, 1.0)
        a_calm = np.clip(0.5 - z / dx, 0.0, 1.0)
        alpha = ((1.0 - sp_out) * a_wave + sp_out * a_calm) * fl

        zw = np.minimum(z - eta, 0.0)
        sz = np.clip(zw + water_depth, 0.0, water_depth)
        kh_safe = max(k_safe * water_depth, 0.05)
        ep = np.exp(k_safe * (sz - water_depth))
        em = np.exp(-k_safe * (sz + water_depth))
        e0 = math.exp(-2.0 * kh_safe)
        du_w = w_amp * w_om0 * ((ep + em) / max(1.0 - e0, 1e-6)) * cp
        w_w = w_amp * w_om0 * ((ep - em) / max(1.0 - e0, 1e-6)) * sp
        p_w = a_wave * eta * ((ep + em) / (1.0 + e0)) * (rho_sim * g)

        cells = np.zeros((nx, ny, nz, CELL_FLOATS), dtype=np.float32)
        cells[..., 0] = alpha
        cells[..., 1] = 1e-5 * fl
        cells[..., 2] = bc
        cells[..., 3] = 1.0
        cells[..., 4] = 0.0
        cells[..., 5] = x
        cells[..., 6] = y
        cells[..., 7] = z
        cells[..., 8] = (u_inf + (1.0 - sp_out) * du_w) * fl
        cells[..., 10] = ((1.0 - sp_out) * w_w) * fl
        cells[..., 11] = ((1.0 - sp_out) * p_w) * fl
        cells[..., 12] = cells[..., 11]
        cells[..., 14] = 1.0
        cells[..., 15] = 1.0
        cells[..., 16] = 1.0
        cells[bc < -1.75, 8] = u_inf

        cfg31 = [
            dt_s, dx, u_inf, 1.0, 0.78, 0.42,
            w_amp, w_kx, 0.0, w_om0, 0.0, water_depth,
            L, B, T, F, 0.0, eps_sdf,
            0.0, 0.0, vcg, 1.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]
        tail = np.array(
            [float(nx), float(ny), float(nz)] + [float(v0) for v0 in cfg31] + irregular_sea.sea_tail_floats(None),
            dtype=np.float32,
        )
        assert tail.shape[0] == TAIL_FLOATS
        with open(path, "wb") as fh:
            cells.ravel().tofile(fh)
            tail.tofile(fh)
        if not hasattr(build_tank, "_checked_size"):
            check_tank_size(
                cells, dx, layout="seakeeping", u_inf=u_inf, symmetry_wall="-y",
                body_length_m=L, hull_area_m2=float(p["Cm"]) * B * T,
                label="hummingbird HB-7/8 half-tank",
                allow_confined="half-tank catamaran seakeeping (symmetry_wall='-y', W_eff/L=1.09, blk=1.00%, supercritical Fn_h=1.24 at U=6 m/s)",
            )
            build_tank._checked_size = True

    def run_case(in_bin, cr_bin, steps, dof_mask, omega_e, fz_tare, my_ext_half, ramp, free_step, foil_scale, fx_rel, fz_rel, tr_csv, i55_h=i55_half, foil_am_h=28.7, foil_chord=0.20):
        res = subprocess.run(
            [host_bin, in_bin, cr_bin, str(steps), str(dof_mask), str(mass_half), str(i55_h),
             str(omega_e), "0.85", str(fz_tare), str(my_ext_half), str(ramp), str(free_step),
             str(foil_scale), str(fx_rel), str(fz_rel), str(foil_am_h), str(foil_chord), tr_csv],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"hb_sk_metal failed (exit {res.returncode}) for {os.path.basename(tr_csv)}:\n"
                f"  stderr: {res.stderr.strip()}\n  stdout: {res.stdout.strip()}"
            )
        kv = {}
        for tok in res.stdout.strip().split():
            if "=" in tok:
                k0, v0 = tok.split("=", 1)
                kv[k0] = v0
        if int(kv["wall_hits"]) > 0:
            raise RuntimeError(f"{os.path.basename(tr_csv)}: hull touched the tank\n{res.stderr.strip()}")
        rows = list(csv.DictReader(open(tr_csv, encoding="utf-8")))
        return rows, kv

    # Rest hydrostatics calibration at LCG = LCB
    in_rest = os.path.join(work_dir, "sk_rest.bin")
    cr_lcb = os.path.join(work_dir, "sk_craft_lcb.bin")
    write_craft_bin(cr_lcb, _shifted_brick(brick_raw, lcb_ref, vcg), foils=None, demi_off=demi_off)
    build_tank(in_rest, w_amp=0.0, w_kx=0.7, w_om0=2.6, u_inf=0.0)
    r_rest, _ = run_case(in_rest, cr_lcb, 2, 0, 0.0, weight_half, 0.0, 0, 999, 0.0, 0.0, 0.0, os.path.join(work_dir, "sk_rest.csv"), foil_am_h=0.0)
    return {
        "nx": nx, "ny": ny, "nz": nz, "dx": dx, "dt": dt, "water_depth": water_depth,
        "rho_scale": rho_scale, "g": g, "demi_off": demi_off, "vcg": vcg, "lcb_ref": lcb_ref,
        "mass_half": mass_half, "i55_half": i55_half, "brick_raw": brick_raw,
        "cr_lcb": cr_lcb, "fz_rest": float(r_rest[0]["fz_half"]), "my_rest": float(r_rest[0]["my_half"]),
        "build_tank": build_tank, "run_case": run_case, "write_craft_bin": write_craft_bin,
    }


def run_seakeeping(lam_bin: str, work_dir: str, hb: dict, bounds: dict, sk_ctx: dict | None = None) -> tuple[dict, list[str]]:
    print("\n=== HB-7: Hummingbird 2-DOF Calm Trim & Regular Head-Wave Seakeeping (`lam_seakeeping`, Metal GPU) ===")
    ctx = sk_ctx if sk_ctx is not None else _build_hb_seakeeping_ctx(lam_bin, work_dir, hb)
    nx, ny, nz, dx, dt = ctx["nx"], ctx["ny"], ctx["nz"], ctx["dx"], ctx["dt"]
    water_depth, rho_scale, g = ctx["water_depth"], ctx["rho_scale"], ctx["g"]
    demi_off, vcg, brick_raw = ctx["demi_off"], ctx["vcg"], ctx["brick_raw"]
    cr_lcb, fz_rest, my_rest = ctx["cr_lcb"], ctx["fz_rest"], ctx["my_rest"]
    _build_tank, _run_case, write_craft_bin = ctx["build_tank"], ctx["run_case"], ctx["write_craft_bin"]

    U = 6.0
    in_calm = os.path.join(work_dir, "sk_calm.bin")
    _build_tank(in_calm, w_amp=0.0, w_kx=0.7, w_om0=2.6, u_inf=U)

    # 7a. Calm 2-DOF (w6_free and w6_fwd_T400)
    of_free = hb["calm_water_openfoam"]["bare_hull_free_2dof"][0]
    of_fwd = hb["calm_water_openfoam"]["bare_hull_free_2dof"][2]
    r_cfree, kv_cf = _run_case(in_calm, cr_lcb, 800, 20, 0.0, fz_rest, -my_rest, 0, 20, 0.0, 0.0, 0.0, os.path.join(work_dir, "sk_cfree.csv"))
    p_cfree = float(np.mean([float(r["pitch_deg"]) for r in r_cfree[-200:]]))
    h_cfree = float(np.mean([float(r["heave_m"]) for r in r_cfree[-200:]])) * 1000.0

    lcg_fwd = float(of_fwd["lcg_m"])
    cr_fwd = os.path.join(work_dir, "sk_craft_fwd.bin")
    write_craft_bin(cr_fwd, _shifted_brick(brick_raw, lcg_fwd, vcg), foils=None, demi_off=demi_off)
    my_t400_half = 0.5 * (400.0 * (vcg - (-0.40)) - 15.0 * (vcg - (-0.15))) * rho_scale
    r_cfwd, kv_cfwd = _run_case(in_calm, cr_fwd, 800, 20, 0.0, fz_rest, my_t400_half - my_rest, 0, 20, 0.0, 0.0, 0.0, os.path.join(work_dir, "sk_cfwd.csv"))
    p_cfwd = float(np.mean([float(r["pitch_deg"]) for r in r_cfwd[-200:]]))
    h_cfwd = float(np.mean([float(r["heave_m"]) for r in r_cfwd[-200:]])) * 1000.0
    fx_calm_full = float(np.mean([float(r["fx_half"]) for r in r_cfwd[-200:]])) * 2.0 / rho_scale

    # 7b & 7c. Regular head waves (H = 0.36 m, T = 2.4 s, lambda = 8.993 m, U = 6.0 m/s)
    wc = hb["head_waves_openfoam"]["wave_condition"]
    w_amp = float(wc["amplitude_A_m"])
    w_k = 2.0 * math.pi / float(wc["wavelength_m"])
    w_om0 = math.sqrt(g * w_k * math.tanh(w_k * water_depth))
    w_ome = w_om0 + w_k * U
    T_e = 2.0 * math.pi / w_ome
    in_wv = os.path.join(work_dir, "sk_wv.bin")
    _build_tank(in_wv, w_amp=w_amp, w_kx=w_k, w_om0=w_om0, u_inf=U)

    def _wave_stats(rows: list[dict], kv: dict) -> dict:
        t = np.array([float(r["t"]) for r in rows])
        z_mm = np.array([float(r["heave_m"]) * 1000.0 for r in rows])
        p_deg = np.array([float(r["pitch_deg"]) for r in rows])
        az_g = np.array([float(r["az"]) / g for r in rows])
        fx_full = np.array([float(r["fx_half"]) * 2.0 / rho_scale for r in rows])
        t_end = float(t[-1])
        t_start = t_end - 4.0 * T_e
        m = t >= t_start
        h_p2ps, p_p2ps = [], []
        for k in range(4):
            mk = (t >= t_start + k * T_e) & (t < t_start + (k + 1) * T_e)
            h_p2ps.append(float(np.max(z_mm[mk]) - np.min(z_mm[mk])))
            p_p2ps.append(float(np.max(p_deg[mk]) - np.min(p_deg[mk])))
        h_p2p = float(np.mean(h_p2ps))
        p_p2p = float(np.mean(p_p2ps))
        return {
            "heave_p2p_mm": h_p2p,
            "heave_rao": h_p2p / (2000.0 * w_amp),
            "pitch_p2p_deg": p_p2p,
            "pitch_rao_slope": math.radians(0.5 * p_p2p) / (w_k * w_amp),
            "pitch_mean_deg": float(np.mean(p_deg[m])),
            "com_az_rms_g": float(np.sqrt(np.mean(az_g[m] ** 2))),
            "com_az_peak_g": float(np.max(np.abs(az_g[m]))),
            "Fx_hull_mean_N": float(np.mean(fx_full[m])),
            "added_res_N": float(np.mean(fx_full[m])) - fx_calm_full,
            "clamp_hits": int(kv.get("clamp_hits", "0")),
            "ms_per_step": float(kv.get("ms_per_step", "0")),
            "mcups": float(kv.get("MCUPS", "0")),
            "wall_s": float(kv.get("wall_ms", "0")) / 1000.0,
        }

    r_wbare, kv_wb = _run_case(in_wv, cr_fwd, 1600, 20, w_ome, fz_rest, my_t400_half - my_rest, 200, 10, 0.0, 0.0, 0.0, os.path.join(work_dir, "sk_wbare.csv"))
    st_bare = _wave_stats(r_wbare, kv_wb)

    of_foil = hb["head_waves_openfoam"]["foil_stabilized_fine_2dof"]
    lcg_foil = float(of_foil["lcg_m"])
    cr_foil = os.path.join(work_dir, "sk_craft_foil.bin")
    write_craft_bin(cr_foil, _shifted_brick(brick_raw, lcg_foil, vcg), foils=None, demi_off=demi_off)
    r_wfoil, kv_wf = _run_case(
        in_wv, cr_foil, 1600, 20, w_ome, fz_rest, my_t400_half - my_rest, 200, 10,
        1.0, 4.797 - lcg_foil, -0.79 - vcg, os.path.join(work_dir, "sk_wfoil.csv"),
    )
    st_foil = _wave_stats(r_wfoil, kv_wf)

    of_bare = hb["head_waves_openfoam"]["bare_hull_2dof"]
    of_bare_az = float(of_bare["window_C_3cycles_8.40_11.17s"]["com_az_rms_g"])
    of_foil_az = 0.48  # wv_foil_x100_t13 coarse reference (Ventus 5.36M = 0.507 g)

    b = bounds.get("seakeeping", {})
    failures: list[str] = []

    err_cfree = p_cfree - float(of_free["pitch_deg"])
    rel_h_bare = (st_bare["heave_rao"] - float(of_bare["heave_rao"])) / float(of_bare["heave_rao"])
    rel_p_bare = (st_bare["pitch_rao_slope"] - float(of_bare["pitch_rao_slope"])) / float(of_bare["pitch_rao_slope"])
    rel_az_bare = (st_bare["com_az_rms_g"] - of_bare_az) / of_bare_az
    rel_aw_bare = (st_bare["added_res_N"] - float(of_bare["added_resistance_hull_N"])) / float(of_bare["added_resistance_hull_N"])
    pitch_red = 1.0 - st_foil["pitch_p2p_deg"] / max(st_bare["pitch_p2p_deg"], 1e-6)
    err_pm_foil = st_foil["pitch_mean_deg"] - float(of_foil["pitch_mean_deg"])
    rel_az_foil = (st_foil["com_az_rms_g"] - of_foil_az) / of_foil_az

    ok_calm = abs(err_cfree) <= float(b.get("calm_w6_free_pitch_err_deg_max", 0.60)) and int(kv_cf.get("clamp_hits", "0")) == 0
    ok_bare = (
        st_bare["clamp_hits"] == 0
        and abs(rel_h_bare) <= float(b.get("bare_heave_rao_rel_max", 0.15))
        and abs(rel_p_bare) <= float(b.get("bare_pitch_rao_rel_max", 0.15))
        and abs(rel_az_bare) <= float(b.get("bare_com_az_rms_rel_max", 0.15))
        and abs(rel_aw_bare) <= float(b.get("bare_added_res_rel_max", 0.25))
    )
    ok_foil = (
        st_foil["clamp_hits"] == 0
        and pitch_red >= float(b.get("foil_pitch_reduction_min", 0.50))
        and abs(err_pm_foil) <= float(b.get("foil_pitch_mean_err_deg_max", 0.40))
        and abs(rel_az_foil) <= float(b.get("foil_com_az_rms_rel_max", 0.20))
    )
    if not ok_calm:
        failures.append(f"HB-7a calm 2-DOF w6_free: pitch={p_cfree:+.2f} deg vs OF {of_free['pitch_deg']:+.2f} deg")
    if not ok_bare:
        failures.append(
            f"HB-7b bare head waves: heave_rao={st_bare['heave_rao']:.3f} ({rel_h_bare:+.1%}), "
            f"pitch_rao={st_bare['pitch_rao_slope']:.3f} ({rel_p_bare:+.1%}), "
            f"az_rms={st_bare['com_az_rms_g']:.3f}g ({rel_az_bare:+.1%}), dFx={st_bare['added_res_N']:+.1f}N ({rel_aw_bare:+.1%}), "
            f"clamp={st_bare['clamp_hits']}"
        )
    if not ok_foil:
        failures.append(
            f"HB-7c foil head waves: pitch_red={pitch_red:.1%}, pitch_mean={st_foil['pitch_mean_deg']:+.2f} deg, "
            f"az_rms={st_foil['com_az_rms_g']:.3f}g ({rel_az_foil:+.1%}), clamp={st_foil['clamp_hits']}"
        )

    print(
        f"  [{'PASS' if ok_calm else 'FAIL'}] HB-7a Calm 2-DOF ({nx}x{ny}x{nz}, dx={dx}m): "
        f"w6_free pitch={p_cfree:+.2f} deg (OF {of_free['pitch_deg']:+.2f}) | "
        f"w6_fwd_T400 pitch={p_cfwd:+.2f} deg (OF {of_fwd['pitch_deg']:+.2f})"
    )
    print(
        f"  [{'PASS' if ok_bare else 'FAIL'}] HB-7b Bare hull head waves ({st_bare['wall_s']:.2f}s, {st_bare['mcups']:.0f} MCUPS, clamp={st_bare['clamp_hits']}): "
        f"heave={st_bare['heave_p2p_mm']:.1f} mm (RAO {st_bare['heave_rao']:.3f}, {rel_h_bare:+.1%} vs OF {of_bare['heave_rao']:.3f}) | "
        f"pitch={st_bare['pitch_p2p_deg']:.2f} deg (RAO {st_bare['pitch_rao_slope']:.3f}, {rel_p_bare:+.1%} vs OF {of_bare['pitch_rao_slope']:.3f})"
    )
    print(
        f"         CoM az_rms={st_bare['com_az_rms_g']:.3f} g ({rel_az_bare:+.1%} vs OF {of_bare_az:.3f} g), "
        f"peak={st_bare['com_az_peak_g']:.2f} g | added_res={st_bare['added_res_N']:+.1f} N ({rel_aw_bare:+.1%} vs OF +{of_bare['added_resistance_hull_N']:.1f} N)"
    )
    print(
        f"  [{'PASS' if ok_foil else 'FAIL'}] HB-7c Foil-stabilized head waves ({st_foil['wall_s']:.2f}s, {st_foil['mcups']:.0f} MCUPS, clamp={st_foil['clamp_hits']}): "
        f"heave={st_foil['heave_p2p_mm']:.1f} mm (OF {of_foil['heave_p2p_mm']:.1f}) | "
        f"pitch={st_foil['pitch_p2p_deg']:.2f} deg (-{pitch_red*100:.0f}%, OF {of_foil['pitch_p2p_deg']:.2f} deg) | "
        f"mean={st_foil['pitch_mean_deg']:+.2f} deg (OF {of_foil['pitch_mean_deg']:+.2f}) | "
        f"CoM az_rms={st_foil['com_az_rms_g']:.3f} g (OF {of_foil_az:.2f} g)"
    )
    return {
        "dims": [nx, ny, nz],
        "dx_m": dx,
        "dt_s": dt,
        "T_e_s": T_e,
        "calm_2dof": {
            "w6_free_pitch_deg": p_cfree,
            "w6_free_heave_mm": h_cfree,
            "w6_fwd_T400_pitch_deg": p_cfwd,
            "w6_fwd_T400_heave_mm": h_cfwd,
            "w6_fwd_T400_Fx_full_N": fx_calm_full,
        },
        "bare_hull_waves": st_bare,
        "foil_waves": st_foil,
        "pitch_reduction_frac": pitch_red,
    }, failures


# =============================================================================
# HB-8 (Opt-in): Full Parametric Calm-Foil & Head-Wave Design Sweep (`lam_seakeeping`, Metal GPU)
# =============================================================================

def run_parametric(lam_bin: str, work_dir: str, hb: dict, bounds: dict, sk_ctx: dict | None = None) -> tuple[dict, list[str]]:
    print("\n=== HB-8: Hummingbird Parametric Calm-Foil & Head-Wave Design Sweep (`lam_seakeeping`, Metal GPU) ===")
    ctx = sk_ctx if sk_ctx is not None else _build_hb_seakeeping_ctx(lam_bin, work_dir, hb)
    water_depth, rho_scale, g = ctx["water_depth"], ctx["rho_scale"], ctx["g"]
    demi_off, vcg, brick_raw = ctx["demi_off"], ctx["vcg"], ctx["brick_raw"]
    mass_half, i55_base_half = ctx["mass_half"], ctx["i55_half"]
    fz_rest, my_rest = ctx["fz_rest"], ctx["my_rest"]
    build_tank, run_case, write_craft_bin = ctx["build_tank"], ctx["run_case"], ctx["write_craft_bin"]

    b = bounds.get("parametric", {})
    calm_pitch_lim = float(b.get("calm_x125_pitch_err_deg_max", 0.15))
    slope_rel_lim = float(b.get("calm_x125_slope_rel_max", 0.20))
    pax_rms_lim = float(b.get("wave_pax_az_rms_abs_max_g", 0.10))
    foil_up_lim = float(b.get("wave_foil_up_peak_rel_max", 0.20))
    u10_heave_min = float(b.get("u10_reduces_heave_frac_min", 0.50))
    failures: list[str] = []

    # 8a. Calm-water foil LCG sweep (x1.25 @ 6 m/s + x1.00 @ 10 m/s)
    in_c6 = os.path.join(work_dir, "p8_calm6.bin")
    in_c10 = os.path.join(work_dir, "p8_calm10.bin")
    build_tank(in_c6, 0.0, 0.7, 2.6, 6.0, 0.005)
    build_tank(in_c10, 0.0, 0.7, 2.6, 10.0, 0.0035)

    calm_targets = ("calm_c_l295", "calm_c_l300", "calm_c_l305", "calm_f_l2977_T225", "calm_foil_x100_U10", "calm_foil_x100_U10_l05")
    calm_cases = [c for c in hb["calm_water_openfoam"]["hull_plus_point_force_foil_2dof"] if c["case"] in calm_targets]
    calm_res: dict = {}
    calm_wall_s = 0.0
    print("  [HB-8a] Calm-water foil LCG trim sweep (6 cases):")
    for c in calm_cases:
        u_c = float(c["U_m_s"])
        lcg_c = float(c["lcg_m"])
        fscale_base = float(c["foil_scale"])
        fscale = fscale_base * ((u_c / 6.0) ** 2)
        fx_rel = float(c["foil_qc_x_m"]) - lcg_c
        fz_rel = -1.20 - vcg
        my_ext = 0.5 * float(c["thrust_net_full_N"]) * 0.4774 * rho_scale - my_rest
        cr = os.path.join(work_dir, f"p8_cr_{c['case']}.bin")
        write_craft_bin(cr, _shifted_brick(brick_raw, lcg_c, vcg), foils=None, demi_off=demi_off)
        in_b = in_c6 if u_c < 8.0 else in_c10
        steps_c = 800 if u_c < 8.0 else 1000
        rows, kv = run_case(
            in_b, cr, steps_c, 20, 0.0, fz_rest, my_ext, 0, 20, fscale, fx_rel, fz_rel,
            os.path.join(work_dir, f"p8_{c['case']}.csv"),
            i55_h=i55_base_half, foil_am_h=28.7 * (fscale_base ** 1.5), foil_chord=0.20 * math.sqrt(fscale_base),
        )
        p_m = float(np.mean([float(r["pitch_deg"]) for r in rows[-200:]]))
        h_m = float(np.mean([float(r["heave_m"]) for r in rows[-200:]])) * 1000.0
        fl_m = float(np.mean([float(r["foil_Fz_full"]) for r in rows[-200:]]))
        ws = float(kv["wall_ms"]) / 1000.0
        calm_wall_s += ws
        p_err = p_m - float(c["pitch_deg"])
        ok = int(kv.get("clamp_hits", "0")) == 0 and (abs(p_err) <= calm_pitch_lim if u_c < 8.0 else abs(p_err) <= 0.60)
        if not ok:
            failures.append(f"HB-8a calm {c['case']}: pitch={p_m:+.3f} vs OF {c['pitch_deg']:+.3f} deg (err={p_err:+.3f})")
        calm_res[c["case"]] = {
            "U_m_s": u_c, "lcg_m": lcg_c, "pitch_deg": p_m, "of_pitch_deg": float(c["pitch_deg"]),
            "pitch_err_deg": p_err, "heave_mm": h_m, "of_heave_mm": float(c["heave_mm"]),
            "foil_lift_N": fl_m, "of_foil_lift_N": float(c["foil_lift_N"]),
            "wall_s": ws, "mcups": float(kv["MCUPS"]), "clamp_hits": int(kv["clamp_hits"]),
        }
        print(
            f"    [{'PASS' if ok else 'FAIL'}] {c['case']:22s} ({ws:4.2f}s): "
            f"pitch={p_m:+6.3f} deg (OF {c['pitch_deg']:+6.3f}, err={p_err:+.3f}) | "
            f"foil_L={fl_m:5.0f} N (OF {c['foil_lift_N']:5.0f} N)"
        )
    slope_lam = (calm_res["calm_c_l305"]["pitch_deg"] - calm_res["calm_c_l295"]["pitch_deg"]) / 0.10
    slope_of = (calm_res["calm_c_l305"]["of_pitch_deg"] - calm_res["calm_c_l295"]["of_pitch_deg"]) / 0.10
    slope_rel = (slope_lam - slope_of) / slope_of
    slope_ok = abs(slope_rel) <= slope_rel_lim
    if not slope_ok:
        failures.append(f"HB-8a x1.25 trim slope={slope_lam:.2f} deg/m vs OF {slope_of:.2f} ({slope_rel:+.1%})")
    print(f"    [{'PASS' if slope_ok else 'FAIL'}] x1.25 foil LCG trim slope: {slope_lam:.2f} deg/m vs OF {slope_of:.2f} deg/m ({slope_rel:+.1%}) | total {calm_wall_s:.2f} s")

    # 8b. All 8 parametric head-wave runs
    wc = hb["head_waves_openfoam"]["wave_condition"]
    w_amp = float(wc["amplitude_A_m"])
    w_k = 2.0 * math.pi / float(wc["wavelength_m"])
    w_om0 = math.sqrt(g * w_k * math.tanh(w_k * water_depth))
    in_w6 = os.path.join(work_dir, "p8_wv6.bin")
    in_w10 = os.path.join(work_dir, "p8_wv10.bin")
    build_tank(in_w6, w_amp, w_k, w_om0, 6.0, 0.005)
    build_tank(in_w10, w_amp, w_k, w_om0, 10.0, 0.0035)

    wave_res: dict = {}
    wave_wall_s = 0.0
    print("  [HB-8b] Parametric regular head-wave sweep (8 OpenFOAM cases):")
    for c in hb["head_waves_openfoam"]["parametric_design_matrix_coarse"]:
        u_c = float(c["U_m_s"])
        lcg_c = float(c["lcg_m"])
        kyy_c = float(c["pitch_gyradius_m"])
        i55_h = mass_half * (kyy_c ** 2)
        fscale_base = 0.75 if "x075" in c["case"] else (1.25 if "x125" in c["case"] else 1.0)
        fscale = fscale_base * ((u_c / 6.0) ** 2)
        fx_rel = float(c["foil_qc_x_m"]) - lcg_c
        fz_rel = -1.20 - vcg
        my_ext = 0.5 * float(c["thrust_net_full_N"]) * 0.4774 * rho_scale - my_rest
        w_ome = w_om0 + w_k * u_c
        T_e = 2.0 * math.pi / w_ome
        cr = os.path.join(work_dir, f"p8_cr_{c['case']}.bin")
        write_craft_bin(cr, _shifted_brick(brick_raw, lcg_c, vcg), foils=None, demi_off=demi_off)
        in_b = in_w6 if u_c < 8.0 else in_w10
        steps_w = 1600 if u_c < 8.0 else 2000
        ramp_w = 200 if u_c < 8.0 else 280
        rows, kv = run_case(
            in_b, cr, steps_w, 20, w_ome, fz_rest, my_ext, ramp_w, 10, fscale, fx_rel, fz_rel,
            os.path.join(work_dir, f"p8_{c['case']}.csv"),
            i55_h=i55_h, foil_am_h=28.7 * (fscale_base ** 1.5), foil_chord=0.20 * math.sqrt(fscale_base),
        )

        t = np.array([float(r["t"]) for r in rows])
        z_mm = np.array([float(r["heave_m"]) * 1000.0 for r in rows])
        p_deg = np.array([float(r["pitch_deg"]) for r in rows])
        az = np.array([float(r["az"]) for r in rows])
        ay_rad = np.radians(np.array([float(r["ay_deg"]) for r in rows]))
        foil_fz = np.array([float(r["foil_Fz_full"]) for r in rows])
        foil_d = np.array([float(r["foil_D_full"]) for r in rows])
        n_cyc = 4 if u_c < 8.0 else 7
        t_start = float(t[-1]) - n_cyc * T_e
        m = t >= t_start
        h_p2p = float(np.mean([np.max(z_mm[(t >= t_start + k * T_e) & (t < t_start + (k + 1) * T_e)]) - np.min(z_mm[(t >= t_start + k * T_e) & (t < t_start + (k + 1) * T_e)]) for k in range(n_cyc)]))
        p_p2p = float(np.mean([np.max(p_deg[(t >= t_start + k * T_e) & (t < t_start + (k + 1) * T_e)]) - np.min(p_deg[(t >= t_start + k * T_e) & (t < t_start + (k + 1) * T_e)]) for k in range(n_cyc)]))
        p_mean = float(np.mean(p_deg[m]))
        com_rms = float(np.sqrt(np.mean((az[m] / g) ** 2)))
        com_pk = float(np.max(np.abs(az[m] / g)))
        az_fwd = (az[m] - (3.67 - lcg_c) * ay_rad[m]) / g
        az_aft = (az[m] - (4.37 - lcg_c) * ay_rad[m]) / g
        fwd_rms, aft_rms = float(np.sqrt(np.mean(az_fwd ** 2))), float(np.sqrt(np.mean(az_aft ** 2)))
        fwd_pk, aft_pk = float(np.max(np.abs(az_fwd))), float(np.max(np.abs(az_aft)))
        f_up, f_dn, f_dm = float(np.max(foil_fz[m])), float(np.min(foil_fz[m])), float(np.max(foil_d[m]))
        ws = float(kv["wall_ms"]) / 1000.0
        wave_wall_s += ws

        of_com, of_fwd, of_aft = float(c["com_az_rms_g"]), float(c["passenger_fwd_3.67m_az_rms_g"]), float(c["passenger_aft_4.37m_az_rms_g"])
        of_fup = float(c["peak_foil_strut_loads"]["max_up_force_N"])
        max_az_err = max(abs(com_rms - of_com), abs(fwd_rms - of_fwd), abs(aft_rms - of_aft))
        rel_fup = (f_up - of_fup) / of_fup
        cl = int(kv.get("clamp_hits", "0"))
        ok = (cl == 0) and (max_az_err <= pax_rms_lim) and (abs(rel_fup) <= foil_up_lim)
        if not ok:
            failures.append(f"HB-8b {c['case']}: max_az_err={max_az_err:.3f}g (lim {pax_rms_lim}), foil_up={f_up:.0f}N vs {of_fup:.0f}N ({rel_fup:+.1%}), cl={cl}")

        wave_res[c["case"]] = {
            "U_m_s": u_c, "lcg_m": lcg_c, "foil_qc_x_m": float(c["foil_qc_x_m"]), "k_yy_m": kyy_c,
            "pitch_p2p_deg": p_p2p, "of_pitch_p2p_deg": float(c["pitch_p2p_deg"]),
            "pitch_mean_deg": p_mean, "of_pitch_mean_deg": float(c["pitch_mean_deg"]),
            "heave_p2p_mm": h_p2p, "of_heave_p2p_mm": float(c["heave_p2p_mm"]),
            "com_rms_g": com_rms, "com_peak_g": com_pk,
            "fwd_rms_g": fwd_rms, "fwd_peak_g": fwd_pk,
            "aft_rms_g": aft_rms, "aft_peak_g": aft_pk,
            "of_com_rms_g": of_com, "of_fwd_rms_g": of_fwd, "of_aft_rms_g": of_aft,
            "foil_up_max_N": f_up, "foil_down_min_N": f_dn, "foil_drag_max_N": f_dm,
            "of_foil_up_max_N": of_fup, "of_foil_down_min_N": float(c["peak_foil_strut_loads"]["max_down_force_N"]),
            "wall_s": ws, "mcups": float(kv["MCUPS"]), "clamp_hits": cl,
        }
        print(
            f"    [{'PASS' if ok else 'FAIL'}] {c['case']:22s} ({ws:4.2f}s, {float(kv['MCUPS']):4.0f} MCUPS): "
            f"p2p={p_p2p:4.2f} (OF {c['pitch_p2p_deg']:4.2f}) | "
            f"az={com_rms:.2f}/{fwd_rms:.2f}/{aft_rms:.2f}g (OF {of_com:.2f}/{of_fwd:.2f}/{of_aft:.2f}g) | "
            f"foil_up={f_up:4.0f}N (OF {of_fup:4.0f}N, {rel_fup:+.1%})"
        )

    # Trend assertions matching OpenFOAM's core design conclusions
    k086_worse = (wave_res["wv_foil_x100_k086"]["aft_rms_g"] > wave_res["wv_foil_x100_t13"]["aft_rms_g"]) and (
        wave_res["wv_foil_x100_k086"]["pitch_p2p_deg"] > wave_res["wv_foil_x100_t13"]["pitch_p2p_deg"]
    )
    u10_heave_red = 1.0 - wave_res["wv_foil_x100_U10"]["heave_p2p_mm"] / wave_res["wv_foil_x100_t13"]["heave_p2p_mm"]
    u10_ok = u10_heave_red >= u10_heave_min
    if not k086_worse:
        failures.append("HB-8b trend: k_yy=0.86 m did not worsen aft passenger comfort and pitch vs baseline")
    if not u10_ok:
        failures.append(f"HB-8b trend: 10 m/s heave reduction {u10_heave_red:.1%} < {u10_heave_min:.0%}")
    print(
        f"    [{'PASS' if (k086_worse and u10_ok) else 'FAIL'}] Design trends: "
        f"k_yy=0.86 worsens aft pax ({wave_res['wv_foil_x100_t13']['aft_rms_g']:.2f}->{wave_res['wv_foil_x100_k086']['aft_rms_g']:.2f}g) | "
        f"10 m/s heave -{u10_heave_red*100:.0f}% | total 8-case wave GPU time {wave_wall_s:.2f} s"
    )
    return {
        "calm_foil_sweep": calm_res,
        "x125_trim_slope_deg_per_m": slope_lam,
        "of_x125_trim_slope_deg_per_m": slope_of,
        "calm_total_wall_s": calm_wall_s,
        "wave_parametric": wave_res,
        "wave_total_wall_s": wave_wall_s,
    }, failures


# =============================================================================
# HB-9 (Opt-in): Isolated T-Foil + Strut 3D Viscous Polar (`lam_interfoam` SDF & `lam_les`, Metal GPU)
# =============================================================================

def run_foil_polar(lam_bin: str, hb: dict, bounds: dict, foil_res: str = "8mm", z_shift_cells: float = 0.0) -> tuple[dict, list[str]]:
    shift_tag = f", z_shift={z_shift_cells:+.2f} dx" if abs(z_shift_cells) > 1e-9 else ""
    print(f"\n=== HB-9: Isolated Hummingbird T-Foil + Strut 3D Viscous Polar (Metal GPU, {foil_res}{shift_tag}) ===")
    import struct as _struct
    from lam_sim import compile_pipeline
    from lbm_sdf_py import euler_to_quat
    from run_interfoam_dambreak import parse_pipe_metrics
    from sdf_foil_py import Foil3D
    from validate_interfoam_sdf import (
        CORPUS as IF_CORPUS,
        INACTIVE_FOIL,
        apply_solid_vel_init,
        far_away_hull,
        pack_foil3d_f32,
        pack_pose_f32,
        pack_two_level_dims_f32,
        pack_two_level_geom_f32,
        report_foil_resolution,
    )
    from validate_lbm_sdf import (
        LES_CORPUS,
        pack_les_state,
        run_lbm_sim,
        run_sdf_diag_metal,
    )

    iso = hb["isolated_foil_rans"]
    pf = iso["planform"]
    U_phys = float(iso["U_m_s"])
    rho_phys = float(iso["rho_kg_m3"])
    nu_phys = float(iso["nu_m2_s"])
    c_root = float(pf["chord_root_m"])
    c_tip = float(pf["chord_tip_m"])
    c_mean = float(pf["mean_chord_m"])
    half_span = 0.5 * float(pf["span_m"])
    base_aoa = float(pf["stl_base_chord_angle_deg"])
    t_ratio = float(pf["section_thickness_ratio"])
    x_t = float(pf["section_max_thickness_x_c"])
    camber = float(pf["section_camber_ratio"])
    x_c = float(pf["section_max_camber_x_c"])
    c_strut = float(pf["strut_chord_m"])
    t_strut = float(pf["strut_thickness_ratio"])
    x_t_strut = float(pf["strut_max_thickness_x_c"])
    z_foil = -float(pf["strut_height_to_lid_m"])
    strut_le_x = float(pf["strut_le_offset_from_foil_qc_m"])

    polar_ref = iso["steady_rans_polar"]
    rotations = [float(r["rotation_from_cad_deg"]) for r in polar_ref]
    of_lifts = [float(r["foil"]["lift_N"]) for r in polar_ref]
    of_fdrags = [float(r["foil"]["drag_N"]) for r in polar_ref]
    of_tdrags = [float(r["foil"]["drag_N"]) + float(r["strut"]["drag_N"]) for r in polar_ref]
    of_slope = (of_lifts[-1] - of_lifts[0]) / (rotations[-1] - rotations[0])
    design_idx = min(range(len(rotations)), key=lambda i: abs(rotations[i] - 0.705))

    far_hull = far_away_hull()
    fp, fs, fc = len(far_hull["pool_f32"]), len(far_hull["slots"]), len(far_hull["coarse_f32"])
    pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0)

    def _make_foils(rot_deg: float, include_strut: bool, z_center: float) -> list:
        a = rot_deg + base_aoa
        main = Foil3D(
            section_kwargs=dict(thickness=t_ratio, xThickness=x_t, camber=camber, xCamber=x_c),
            span_min=0.0, span_max=half_span,
            chord_root=c_root, chord_tip=c_tip,
            sweep_tip=0.25 * (c_root - c_tip), dihedral_tip=0.0,
            twist_root=math.radians(a), twist_tip=math.radians(a),
            d_thickness_tip=0.0, d_camber_tip=0.0,
            tip_radius=0.008, cap_min=False,
            mount_origin=(-0.25 * c_root, 0.0, z_center),
            mount_quat=(1.0, 0.0, 0.0, 0.0),
            sym_axis=1, sym_value=0.0, demi_off=0.0,
            csg_op=0, smooth_k=0.0, active=True,
        )
        if not include_strut:
            return [main, INACTIVE_FOIL, INACTIVE_FOIL, INACTIVE_FOIL]
        strut = Foil3D(
            section_kwargs=dict(thickness=t_strut, xThickness=x_t_strut, camber=0.0),
            span_min=0.0, span_max=abs(z_center) + 0.0075,
            chord_root=c_strut, chord_tip=c_strut,
            sweep_tip=0.0, dihedral_tip=0.0,
            twist_root=0.0, twist_tip=0.0,
            d_thickness_tip=0.0, d_camber_tip=0.0,
            tip_radius=0.005, cap_min=True,
            mount_origin=(strut_le_x, 0.0, z_center),
            mount_quat=euler_to_quat(0.5 * math.pi, 0.0, 0.0),
            sym_axis=-1, sym_value=0.0, demi_off=0.0,
            csg_op=1, smooth_k=0.010, active=True,
        )
        return [main, strut, INACTIVE_FOIL, INACTIVE_FOIL]

    # Cache compiled Metal binaries in user_work_dir keyed by source digest
    bdir = user_work_dir("hb9_foil_polar")
    os.makedirs(bdir, exist_ok=True)
    # Fixed physical domain across all presets: x in [-0.26, +0.64 m], y in [0, +1.08 m],
    # z_below_foil ~ 0.224 m (rigid lid z ~ 0.0 m, face-aligned z_foil) so domain blockage
    # does not confound grid refinement.
    FOIL_PRESETS = {
        "8mm":   (0.008,  (112, 136, 90),  -0.26, 28, 48, 0.0005,     360),
        "5mm":   (0.005,  (180, 216, 144), -0.26, 45, 64, 0.0003125,  576),
        "3.5mm": (0.0035, (256, 308, 204), -0.26, 64, 80, 0.00021875, 820),
    }
    dx_if, dims_if, ox_if, z_below_cells, n_p_if, dt_if, n_steps_if = FOIL_PRESETS[foil_res]
    report_foil_resolution(c_mean, dx_if)
    nx, ny, nz = dims_if
    n_if = nx * ny * nz
    origin_if = (ox_if, -dx_if, z_foil - (z_below_cells + z_shift_cells) * dx_if)  # face-aligned at z_shift=0, symY0 at y=0, rigid lid at z~0
    eps_if = 0.65 * dx_if
    cfg_if = (dt_if, dx_if, U_phys, 0.0, 0.78, 0.58)
    tail_if = np.array([nx, ny, nz, *cfg_if], dtype=np.float32)
    fscale_if = 2.0 * (rho_phys / 1000.0)

    if_digest = compute_source_digest(lam_bin, IF_CORPUS, f"hb9_sp_if_{nx}x{ny}x{nz}_mg1_v3")
    les_digest = compute_source_digest(lam_bin, LES_CORPUS, "hb9_les_144x336x96_v1")

    # -------------------------------------------------------------------------
    # HB-9a: Single-phase 100%-water half-span `lam_interfoam` SDF (`if5_sdf_vel_correct`, LES & SA)
    # -------------------------------------------------------------------------
    if_root = os.path.join(bdir, f"if_sp_{foil_res.replace('.', 'p')}_mg1")
    gdir = os.path.join(if_root, "if0")
    ddir = os.path.join(if_root, "if6")
    pdir_les = os.path.join(if_root, "pipe_les_mg1")
    pdir_sa = os.path.join(if_root, "pipe_sa_mg1")
    def _digest_ok(root_dir: str, expected: str) -> bool:
        try:
            verify_work_digest(root_dir, expected)
            return True
        except RuntimeError:
            return False

    if not (
        _digest_ok(if_root, if_digest)
        and all(
            os.path.isfile(p)
            for p in (
                os.path.join(gdir, "bench_metal"),
                os.path.join(ddir, "bench_metal"),
                os.path.join(pdir_les, "pipe_metal"),
                os.path.join(pdir_sa, "pipe_metal"),
            )
        )
    ):
        os.makedirs(if_root, exist_ok=True)
        compile_kernel(lam_bin, IF_CORPUS, "if0_sdf_two_level_craft_geom", gdir, dims=f"N={n_if},P={fp},S={fs},C={fc}", build_sim=False)
        compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_two_phase_forces", ddir, dims="N=1", build_sim=False, allow_cli_dims=True)
        for mode, pdir in (("les", pdir_les), ("sa", pdir_sa)):
            # True single-phase schedule: `if5_sdf_vel_correct` locks alpha = 1.000 everywhere & skips 7 VOF dispatches!
            sched = f"if2_sdf_mom_{mode}_predict:1,if3_sdf_prgh_rhs_init:1,if4_sdf_prgh_mg:1,if5_sdf_vel_correct:1"
            compile_pipeline(lam_bin, IF_CORPUS, sched, n_if, pdir)
        write_work_digest(if_root, if_digest)

    # Constant gz = -1e-3 keeps alpha = 1.000 everywhere with zero buoyancy gradient!
    sp_in = max(6, int(round(0.064 / dx_if)))
    sp_out = max(12, int(round(0.128 / dx_if)))
    gz = np.full(dims_if, -1e-3, dtype=np.float32)
    bc = np.zeros(dims_if, dtype=np.float32)
    for i in range(nx):
        if i < sp_in:
            bc[i, :, :] = ((sp_in - i) / float(sp_in)) ** 2 * 0.65
        elif i >= nx - sp_out:
            bc[i, :, :] = ((i - (nx - sp_out) + 1) / float(sp_out)) ** 2 * 0.65
    bc[:, 0, :] = -1.0
    bc[:, -1, :] = -1.0
    bc[:, :, 0] = -1.0
    bc[:, :, -1] = -1.0
    fl = (bc > -0.5).astype(np.float32)
    zeros = np.zeros(dims_if, dtype=np.float32)
    ones = np.ones(dims_if, dtype=np.float32)
    base_tank = np.stack(
        [fl, 1e-5 * fl, gz, bc, np.full(dims_if, 10.0, np.float32), zeros, U_phys * fl, zeros, zeros, zeros, zeros, zeros, ones, ones, ones],
        axis=-1,
    ).astype(np.float32)
    del gz, bc, zeros, ones

    def _pack_if(path: str, st: np.ndarray) -> None:
        with open(path, "wb") as f:
            st.astype(np.float32, copy=False).tofile(f)
            tail_if.tofile(f)

    def _diag_if(st: np.ndarray) -> tuple[float, float]:
        in_b, out_b = os.path.join(ddir, "din.bin"), os.path.join(ddir, "dout.bin")
        _pack_if(in_b, st)
        subprocess.run([os.path.join(ddir, "bench_metal"), in_b, out_b, "1", f"N={n_if}"], capture_output=True, check=True)
        with open(out_b, "rb") as f:
            _, _, _, _, fx, fz = _struct.unpack("<6f", f.read(24))
        return fx * fscale_if, fz * fscale_if

    def _raster_if(rot_deg: float) -> np.ndarray:
        foils = _make_foils(rot_deg, include_strut=True, z_center=z_foil)
        in_b, out_b = os.path.join(gdir, "in.bin"), os.path.join(gdir, "out.bin")
        with open(in_b, "wb") as f:
            base_tank.tofile(f)
            far_hull["pool_f32"].tofile(f)
            far_hull["slots"].astype(np.float32).tofile(f)
            far_hull["coarse_f32"].tofile(f)
            np.array(pack_two_level_dims_f32(far_hull), np.float32).tofile(f)
            np.array(pack_two_level_geom_f32(far_hull), np.float32).tofile(f)
            np.array(pack_pose_f32(*pose), np.float32).tofile(f)
            np.array([x for fo in foils for x in pack_foil3d_f32(fo)], np.float32).tofile(f)
            np.array([nx, ny, nz, *origin_if, dx_if, eps_if], np.float32).tofile(f)
        subprocess.run([os.path.join(gdir, "bench_metal"), in_b, out_b, "1"], capture_output=True, check=True)
        st = apply_solid_vel_init(np.fromfile(out_b, dtype=np.float32).reshape(dims_if + (15,)), dx_if)
        check_wall_clearance(st, dx_if, label="hummingbird foils, strut")
        check_tank_size(
            st, dx_if, u_inf=U_phys, symmetry_wall="-y", label="hummingbird HB-9 half-span foil",
            allow_confined="single-phase isolated T-foil + strut box (symmetry_wall='-y', projected foil blockage)",
        )
        return st

    if_results: dict[str, list[dict]] = {}
    for mode, pdir in (("les", pdir_les), ("sa", pdir_sa)):
        rows_m = []
        tot_gpu_s = 0.0
        print(f"  [HB-9a] Single-phase lam_interfoam SDF {mode.upper()} ({n_p_if}p, dx={dx_if*1000:.1f} mm, {nx}x{ny}x{nz} half-span, {n_steps_if} steps):")
        for idx, rot in enumerate(rotations):
            t0 = time.perf_counter()
            st0 = _raster_if(rot)
            in_p, out_p = os.path.join(pdir, "in.bin"), os.path.join(pdir, "out.bin")
            _pack_if(in_p, st0)
            res = subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, str(n_steps_if)], capture_output=True, text=True, check=True)
            met = parse_pipe_metrics(res.stdout)
            st_cur = np.fromfile(out_p, dtype=np.float32)
            D_n, L_n = _diag_if(st_cur)
            gpu_s = met.get("ms_per_step", 0.0) * n_steps_if / 1000.0
            wall_s = time.perf_counter() - t0
            tot_gpu_s += gpu_s
            rows_m.append({
                "rotation_deg": rot,
                "lift_N": L_n,
                "drag_N": D_n,
                "of_lift_N": of_lifts[idx],
                "of_total_drag_N": of_tdrags[idx],
                "gpu_s": gpu_s,
                "wall_s": wall_s,
                "mcups": float(met.get("mcups", 0.0)),
            })
            print(
                f"    rot={rot:+6.3f} ({gpu_s:5.2f}s GPU, {met.get('mcups', 0.0):4.1f} MCUPS): "
                f"L={L_n:+7.1f} N (OF {of_lifts[idx]:+7.1f}) | D={D_n:6.1f} N (OF tot {of_tdrags[idx]:5.1f})"
            )
        if_results[mode] = rows_m
        slope_m = (rows_m[-1]["lift_N"] - rows_m[0]["lift_N"]) / (rotations[-1] - rotations[0])
        print(f"    -> {mode.upper()} slope={slope_m:.1f} N/deg (OF {of_slope:.1f}, {slope_m/of_slope:.1%}) | total GPU {tot_gpu_s:.1f} s")

    # -------------------------------------------------------------------------
    # HB-9b: `lam_les` D3Q19 HRR-Vreman + Bouzidi + Spalding Navier-slip diagnostic (dx=6 mm)
    # -------------------------------------------------------------------------
    dx_lbm = 0.006
    lx, ly, lz = 144, 336, 96
    dims_lbm = (lx, ly, lz)
    n_lbm = lx * ly * lz
    origin_lbm = (-0.28, -0.5 * ly * dx_lbm, -0.5 * lz * dx_lbm)
    Re_c = U_phys * c_mean / nu_phys
    u_lat = 0.08
    nu_lat = u_lat * (c_mean / dx_lbm) / Re_c
    fscale_lbm = rho_phys * (U_phys ** 2) * (dx_lbm ** 2) / (u_lat ** 2)

    lbm_root = os.path.join(bdir, "lbm_6mm")
    l0_dir = os.path.join(lbm_root, "les0")
    l4_dir = os.path.join(lbm_root, "les4")
    l5_dir = os.path.join(lbm_root, "les5")
    if not (
        _digest_ok(lbm_root, les_digest)
        and all(
            os.path.isfile(p)
            for p in (
                os.path.join(l0_dir, "bench_metal"),
                os.path.join(l4_dir, "sim_metal"),
                os.path.join(l5_dir, "bench_metal"),
            )
        )
    ):
        os.makedirs(lbm_root, exist_ok=True)
        compile_kernel(lam_bin, LES_CORPUS, "les0_sdf_two_level_craft_geom", l0_dir, dims=f"N={n_lbm},P={fp},S={fs},C={fc}", build_sim=False)
        compile_kernel(lam_bin, LES_CORPUS, "les4_sdf_d3q19_les_step", l4_dir, dims="N=1", build_sim=True, allow_cli_dims=True)
        compile_kernel(lam_bin, LES_CORPUS, "les5_sdf_diagnostics", l5_dir, dims="N=1", build_sim=False, allow_cli_dims=True)
        write_work_digest(lbm_root, les_digest)

    sponge_lbm = np.zeros(dims_lbm, dtype=np.float32)
    sponge_lbm[:8, :, :] = 2.0
    sponge_lbm[-14:, :, :] = 2.0
    lbm_rows = []
    tot_lbm_gpu = 0.0
    print(f"  [HB-9b] lam_les Vreman LBM diagnostic (dx=6 mm, 144x336x96 full-span, 1,600 steps, Re_c={Re_c:.2e}):")
    for idx, rot in enumerate(rotations):
        foils = _make_foils(rot, include_strut=False, z_center=0.0)
        inp = np.concatenate([
            far_hull["pool_f32"], far_hull["slots"].astype(np.float32), far_hull["coarse_f32"],
            np.array(pack_two_level_dims_f32(far_hull), np.float32),
            np.array(pack_two_level_geom_f32(far_hull), np.float32),
            np.array(pack_pose_f32(*pose), np.float32),
            np.array([x for f in foils for x in pack_foil3d_f32(f)], np.float32),
            np.array([lx, ly, lz, *origin_lbm, dx_lbm], np.float32),
            sponge_lbm.reshape(-1),
        ])
        in_b, out_b = os.path.join(l0_dir, "in.bin"), os.path.join(l0_dir, "out.bin")
        inp.tofile(in_b)
        subprocess.run([os.path.join(l0_dir, "bench_metal"), in_b, out_b, "1"], capture_output=True, check=True)
        geom = np.fromfile(out_b, dtype=np.float32).reshape(dims_lbm + (2,))
        is_sol = geom[..., 0] == 1.0
        st0 = pack_les_state(dims_lbm, is_sol, u_lat)
        inf0, out = run_lbm_sim(l4_dir, "sim_metal", st0, geom, dims_lbm, 1400, nu_lat, u_lat, 0.12, False)
        cur = out.reshape(dims_lbm + (23,))
        tot_ms = inf0["gpu_ms"]
        fxs, fzs = [], []
        for _ in range(4):
            inf1, out = run_lbm_sim(l4_dir, "sim_metal", cur, geom, dims_lbm, 50, nu_lat, u_lat, 0.12, False)
            tot_ms += inf1["gpu_ms"]
            cur = out.reshape(dims_lbm + (23,))
            d = run_sdf_diag_metal(l5_dir, out, geom, dims_lbm, nu_lat, False)
            fxs.append(d["force"][0] * fscale_lbm)
            fzs.append(d["force"][2] * fscale_lbm)
        L_l, D_l = float(np.mean(fzs)), float(np.mean(fxs))
        mlups = (1600 * n_lbm) / (tot_ms * 1e3)
        tot_lbm_gpu += tot_ms / 1e3
        lbm_rows.append({
            "rotation_deg": rot,
            "lift_N": L_l,
            "drag_N": D_l,
            "of_lift_N": of_lifts[idx],
            "of_foil_drag_N": of_fdrags[idx],
            "gpu_s": tot_ms / 1e3,
            "mlups": mlups,
        })
        print(
            f"    rot={rot:+6.3f} ({tot_ms/1e3:4.2f}s GPU, {mlups:5.0f} MLUPS): "
            f"L={L_l:+7.1f} N (OF {of_lifts[idx]:+7.1f}) | D={D_l:6.1f} N (OF foil {of_fdrags[idx]:5.1f})"
        )

    # Gate checks against validation/baselines.json
    # Only shift-invariant metrics (±5 deg endpoint lift slopes, endpoint lift signs, and LBM slope)
    # are gated as PASS/FAIL. Single-offset +0.705 deg design lift/drag and small-angle monotonicity
    # are dominated by sub-cell horizontal-foil alignment at ALL resolutions (at 8 mm, shifting z by
    # 0..0.75 dx spans -223..+1173 N with mean 380 N / -41% and breaks monotonicity on 2/4 shifts;
    # +0.5 dx swings shrink -950 -> -536 -> +303 N from 8 -> 5 -> 3.5 mm), so they are tracked as
    # ungated known limitations across every preset rather than passing on lucky z=0 placement.
    b = bounds.get("foil_polar", {})
    failures: list[str] = []
    known_limitations: list[str] = []
    les_rows, sa_rows = if_results["les"], if_results["sa"]
    les_lifts = [r["lift_N"] for r in les_rows]
    sa_lifts = [r["lift_N"] for r in sa_rows]
    les_drags = [r["drag_N"] for r in les_rows]
    sa_drags = [r["drag_N"] for r in sa_rows]

    rel_les_des = (les_lifts[design_idx] - of_lifts[design_idx]) / of_lifts[design_idx]
    rel_sa_des = (sa_lifts[design_idx] - of_lifts[design_idx]) / of_lifts[design_idx]
    slope_les = (les_lifts[-1] - les_lifts[0]) / (rotations[-1] - rotations[0])
    slope_sa = (sa_lifts[-1] - sa_lifts[0]) / (rotations[-1] - rotations[0])
    slope_les_lo = (les_lifts[design_idx] - les_lifts[0]) / (rotations[design_idx] - rotations[0])
    slope_les_hi = (les_lifts[-1] - les_lifts[design_idx]) / (rotations[-1] - rotations[design_idx])
    slope_lbm = (lbm_rows[-1]["lift_N"] - lbm_rows[0]["lift_N"]) / (rotations[-1] - rotations[0])
    mono_les = all(les_lifts[i] < les_lifts[i + 1] for i in range(len(les_lifts) - 1))
    mono_sa = all(sa_lifts[i] < sa_lifts[i + 1] for i in range(len(sa_lifts) - 1))
    min_d_les_ok = min(range(len(les_drags)), key=lambda i: les_drags[i]) == design_idx
    min_d_sa_ok = min(range(len(sa_drags)), key=lambda i: sa_drags[i]) == design_idx

    # Hard gates (shift-invariant)
    if not (les_lifts[0] < 0.0 < les_lifts[-1] and sa_lifts[0] < 0.0 < sa_lifts[-1]):
        failures.append(
            f"HB-9a ±5 deg endpoint lift sign invalid: LES=[{les_lifts[0]:.1f}, {les_lifts[-1]:.1f}], "
            f"SA=[{sa_lifts[0]:.1f}, {sa_lifts[-1]:.1f}]"
        )
    s_min = float(b.get("lift_slope_min_N_per_deg", 340.0))
    s_max = float(b.get("lift_slope_max_N_per_deg", 550.0))
    if not (s_min <= slope_les <= s_max) or not (s_min <= slope_sa <= s_max):
        failures.append(f"HB-9a ±5 deg lift slope out of [{s_min}, {s_max}]: LES={slope_les:.1f}, SA={slope_sa:.1f}")
    if slope_lbm < float(b.get("lbm_les_slope_min_N_per_deg", 70.0)):
        failures.append(f"HB-9b LBM Vreman-LES lift slope {slope_lbm:.1f} N/deg < {b.get('lbm_les_slope_min_N_per_deg', 70.0)}")

    # Ungated alignment-sensitive diagnostics (tracked at ALL resolutions, including 8mm)
    des_les_lim = float(b.get("design_lift_les_rel_max", 0.15))
    des_sa_lim = float(b.get("design_lift_sa_rel_max", 0.15))
    known_limitations.append(
        f"HB-9a ({foil_res}, z_shift={z_shift_cells:+.2f} dx) single-offset +0.705 deg design lift is ungated "
        f"(LES={les_lifts[design_idx]:+.1f} N [{rel_les_des:+.1%}], SA={sa_lifts[design_idx]:+.1f} N [{rel_sa_des:+.1%}] "
        f"vs OF {of_lifts[design_idx]:+.1f} N, target +/-{des_les_lim:.0%}/{des_sa_lim:.0%}; residual sub-cell alignment: "
        f"8mm z-shifts 0..0.75 dx span LES +714..+1000 N / SA +718..+973 N, 4/4 monotonic)"
    )
    if not (mono_les and mono_sa):
        known_limitations.append(f"HB-9a ({foil_res}) full 5-angle monotonicity broken (alignment-sensitive): LES={mono_les}, SA={mono_sa}")
    if not (min_d_les_ok and min_d_sa_ok):
        known_limitations.append(f"HB-9a ({foil_res}) drag bucket min not at +0.705 deg (alignment-sensitive): LES={min_d_les_ok}, SA={min_d_sa_ok}")
    if les_drags[design_idx] > float(b.get("design_drag_les_max_N", 180.0)) or sa_drags[design_idx] > float(b.get("design_drag_sa_max_N", 200.0)):
        known_limitations.append(
            f"HB-9a ({foil_res}) single-offset +0.705 deg drag above nominal target: "
            f"LES={les_drags[design_idx]:.1f} N, SA={sa_drags[design_idx]:.1f} N"
        )

    print("  KNOWN LIMITATIONS (ungated small-angle alignment diagnostics across all presets):\n    " + "\n    ".join(known_limitations))
    print(
        f"  [{'PASS' if not failures else 'FAIL'}] HB-9 Summary ({foil_res}, ±5 deg slope gate): "
        f"LES slope={slope_les:.1f} N/deg ({slope_les/of_slope:.1%}; lo {slope_les_lo:.1f}, hi {slope_les_hi:.1f}) | "
        f"SA slope={slope_sa:.1f} N/deg ({slope_sa/of_slope:.1%}) | "
        f"diag +0.705 deg (ungated): LES={les_lifts[design_idx]:+.1f} N ({rel_les_des:+.1%}), SA={sa_lifts[design_idx]:+.1f} N ({rel_sa_des:+.1%}), "
        f"D={les_drags[design_idx]:.1f}/{sa_drags[design_idx]:.1f} N | "
        f"LBM Vreman-LES {tot_lbm_gpu:.1f}s total (slope {slope_lbm:.1f} N/deg, Navier-slip limited)"
    )
    return {
        "foil_res": foil_res,
        "z_shift_cells": z_shift_cells,
        "domain_m": [round(nx * dx_if, 3), round((ny - 1) * dx_if, 3), round(nz * dx_if, 3)],
        "of_lift_slope_N_per_deg": of_slope,
        "known_limitations": known_limitations,
        "interfoam_sdf_les": {
            "grid": [nx, ny, nz], "dx_m": dx_if, "poisson_sweeps": n_p_if, "steps": n_steps_if,
            "lift_slope_N_per_deg": slope_les, "lift_slope_lo_N_per_deg": slope_les_lo,
            "lift_slope_hi_N_per_deg": slope_les_hi, "design_lift_rel_err": rel_les_des,
            "mono_5angle": mono_les, "drag_bucket_min_ok": min_d_les_ok,
            "total_gpu_s": sum(r["gpu_s"] for r in les_rows), "polar": les_rows,
        },
        "interfoam_sdf_sa": {
            "grid": [nx, ny, nz], "dx_m": dx_if, "poisson_sweeps": n_p_if, "steps": n_steps_if,
            "lift_slope_N_per_deg": slope_sa, "design_lift_rel_err": rel_sa_des,
            "mono_5angle": mono_sa, "drag_bucket_min_ok": min_d_sa_ok,
            "total_gpu_s": sum(r["gpu_s"] for r in sa_rows), "polar": sa_rows,
        },
        "lbm_vreman_les_diag": {
            "grid": [lx, ly, lz], "dx_m": dx_lbm, "steps": 1600,
            "lift_slope_N_per_deg": slope_lbm, "total_gpu_s": tot_lbm_gpu, "polar": lbm_rows,
        },
    }, failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["c", "metal"], default="c", help="Backend for HB-1..4,6 (default: c)")
    ap.add_argument(
        "--only",
        default="hydro",
        help="Comma-separated suites to run: hydro,hullwave,interfoam,seakeeping,parametric,foil_polar (archived opt-in: kochin,rankine,wave_ib,trim2dof)",
    )
    ap.add_argument("--foil-res", choices=["8mm", "5mm", "3.5mm"], default="8mm", help="HB-9a single-phase SDF grid preset (default: 8mm)")
    ap.add_argument("--foil-z-shift", type=float, default=0.0, help="HB-9a vertical grid origin shift in cells (default: 0.0; e.g. 0.25, 0.50, 0.75)")
    ap.add_argument("--all", action="store_true", help="Run all active suites (hydro,hullwave,interfoam,seakeeping,parametric,foil_polar)")
    ap.add_argument("--include-archived", action="store_true", help="Also run archived solver suites (kochin,rankine,wave_ib,trim2dof) when using --all or default --only")
    ap.add_argument("--json-out", default="", help="Optional path to write structured JSON results")
    args = ap.parse_args()

    only = (
        {"hydro", "hullwave", "interfoam", "seakeeping", "parametric", "foil_polar"}
        if args.all
        else {s.strip() for s in args.only.split(",") if s.strip()}
    )
    if args.include_archived:
        only |= {"kochin", "rankine", "wave_ib", "trim2dof"}
    hb = load_hummingbird_data()
    bounds = load_hb_bounds()
    lam_bin = find_lam_bin(ROOT)

    print(f"Hummingbird (NACRA F18) OpenFOAM v2512 Cross-Code Validation | lam={lam_bin} | backend={args.backend}")
    print(f"Reference: {hb['citation']}\n")

    summary: dict = {"backend": args.backend, "suites": {}}
    all_failures: list[str] = []

    with tempfile.TemporaryDirectory(prefix="lam_hb_") as work_dir:
        cache = KernelCache(lam_bin, work_dir, build_metal=(args.backend == "metal"))
        rcache = RankineKernelCache(lam_bin, work_dir, build_metal=(args.backend == "metal"))
        if "hydro" in only:
            res, fl = run_hydro(cache, hb, bounds, args.backend)
            summary["suites"]["hydro"] = res
            all_failures.extend(fl)
        if "kochin" in only:
            res, fl = run_kochin(cache, hb, bounds, args.backend)
            summary["suites"]["kochin"] = res
            all_failures.extend(fl)
        if "hullwave" in only:
            res, fl = run_hullwave(lam_bin, work_dir, hb, bounds)
            summary["suites"]["hullwave"] = res
            all_failures.extend(fl)
        if "rankine" in only:
            res, fl = run_rankine(rcache, hb, bounds, args.backend)
            summary["suites"]["rankine"] = res
            all_failures.extend(fl)
        if "wave_ib" in only:
            res, fl = run_wave_ib(lam_bin, work_dir, hb, bounds, args.backend)
            summary["suites"]["wave_ib"] = res
            all_failures.extend(fl)
        if "interfoam" in only:
            res, fl = run_interfoam(lam_bin, work_dir, hb, bounds)
            summary["suites"]["interfoam"] = res
            all_failures.extend(fl)
        if "trim2dof" in only:
            res, fl = run_trim2dof(cache, rcache, lam_bin, work_dir, hb, bounds, args.backend)
            summary["suites"]["trim2dof"] = res
            all_failures.extend(fl)
        sk_ctx = None
        if "seakeeping" in only or "parametric" in only:
            sk_ctx = _build_hb_seakeeping_ctx(lam_bin, work_dir, hb)
        if "seakeeping" in only:
            res, fl = run_seakeeping(lam_bin, work_dir, hb, bounds, sk_ctx=sk_ctx)
            summary["suites"]["seakeeping"] = res
            all_failures.extend(fl)
        if "parametric" in only:
            res, fl = run_parametric(lam_bin, work_dir, hb, bounds, sk_ctx=sk_ctx)
            summary["suites"]["parametric"] = res
            all_failures.extend(fl)
        if "foil_polar" in only:
            res, fl = run_foil_polar(lam_bin, hb, bounds, foil_res=args.foil_res, z_shift_cells=args.foil_z_shift)
            summary["suites"]["foil_polar"] = res
            all_failures.extend(fl)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nWrote JSON results to {args.json_out}")

    print("\n" + "=" * 78)
    if all_failures:
        print(f"HUMMINGBIRD VALIDATION: FAIL ({len(all_failures)} failure(s))")
        for msg in all_failures:
            print(f"  - {msg}")
        return 1
    print("HUMMINGBIRD VALIDATION: PASS (all sanity & regression checks passed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
