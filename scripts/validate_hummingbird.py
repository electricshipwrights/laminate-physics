#!/usr/bin/env python3
"""
Hummingbird (NACRA F18 Catamaran) OpenFOAM v2512 Cross-Code Validation Suite.

Validates compiled Laminate v2 solvers against the open Hummingbird OpenFOAM v2512
benchmark dataset (`validation/literature/hummingbird_openfoam.json`):
  [hydro]     HB-1. `lam_hydro` (`m1_hull_hydro_bml`): displacement, LCB, VCB, BM_L vs
                    STEP CAD & OpenFOAM mass (520.2 kg, rho = 1025 kg/m^3).
  [kochin]    HB-2. `lam_kochin` (`k1_quad_gauss9`, `k4_wave_resistance`): catamaran wave
                    resistance R_W, interference tau, & ITTC-57 total drag estimate at
                    U = 6.0 m/s (Fn = 0.818) vs OpenFOAM `w6_m2` (2.83M fine VOF RANS).
  [rankine]   HB-3. `lam_rankine` (`r4_rankine_fs_loads`): free-surface Rankine BEM
                    catamaran R_W, interference tau, & dynamic squat F_z at U = 6.0 m/s
                    vs OpenFOAM `w6_m2` (Fx_p = 145.5 N, Fz_dyn = -563 N).
  [wave_ib]   HB-4. `lam_wave_ib` (`wave_ib_forces_f64`): 3D stretched-grid cut-cell SDF
                    brick wave solver (`validation/bricks/hummingbird`) at U = 6.0 m/s
                    vs OpenFOAM `w6_m2`.
  [interfoam] HB-5. (Opt-in, Metal GPU) `lam_interfoam` (`if0_sdf`..`if6_sdf`): two-phase
                    VOF + Spalding wall-law rest buoyancy & U = 6.0 m/s calm resistance
                    vs OpenFOAM `w6_m2` (374.8 N, CT = 3.399e-3).

Usage:
  python3 scripts/validate_hummingbird.py                       # hydro,kochin,rankine,wave_ib (C99)
  python3 scripts/validate_hummingbird.py --only hydro,kochin
  python3 scripts/validate_hummingbird.py --all --backend metal # includes GPU interfoam
  python3 scripts/validate_hummingbird.py --json-out /tmp/hb.json
"""
from __future__ import annotations

import argparse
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

from lam_cli import find_lam_bin
from lam_sim import compile_kernel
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
# HB-1: Hydrostatics (`lam_hydro/hydrostatics.lay`: m1_hull_hydro_bml)
# =============================================================================

def run_hydro(cache: KernelCache, hb: dict, bounds: dict, backend: str) -> tuple[dict, list[str]]:
    print("=== HB-1: Hummingbird Demihull Hydrostatics (`m1_hull_hydro_bml`) ===")
    xs = hb["stations_m"]
    zs = hb["levels_m"]
    grid = hb["half_breadths_m"]
    p = hb["particulars"]
    rho = float(hb["provenance"]["fluid"]["water_rho_kg_m3"])

    # Build 7-vertex symmetric wetted cross-section polygons (keel + 2 intermediate + WL stbd/port)
    # matching the H1/H3 polygon convention in run_validation.py.
    z_arr = np.asarray(zs, dtype=np.float64)
    S = len(xs)
    hull_flat: list[float] = []
    for i, x in enumerate(xs):
        row = np.asarray(grid[i], dtype=np.float64)
        # Find submerged keel z (lowest z <= 0 with y > 1e-5)
        wet_mask = (z_arr <= 1e-9) & (row > 1e-5)
        if not np.any(wet_mask):
            poly = [(0.0, -1e-4), (1e-5, -5e-5), (1e-5, 1e-5), (-1e-5, 1e-5), (-1e-5, -5e-5)]
        else:
            zk = float(z_arr[wet_mask][0])
            if zk >= -1e-4:
                zk = -1e-4
            # 8-vertex symmetric CCW section (4 levels per side, clustered near bilge turn for U-sections)
            z0 = zk + 0.04 * (0.0 - zk)
            z1 = zk + 0.22 * (0.0 - zk)
            z2 = zk + 0.55 * (0.0 - zk)
            y0 = float(np.interp(z0, z_arr, row))
            y1 = float(np.interp(z1, z_arr, row))
            y2 = float(np.interp(z2, z_arr, row))
            y_wl = float(np.interp(0.0, z_arr, row))
            poly = [
                (y0, z0),
                (y1, z1),
                (y2, z2),
                (y_wl, 1e-5),
                (-y_wl, 1e-5),
                (-y2, z2),
                (-y1, z1),
                (-y0, z0),
            ]
        hull_flat.append(float(x))
        hull_flat.extend(pad_poly8(poly))

    out, flt = cache.run(
        "lam_hydro/hydrostatics.lay",
        "m1_hull_hydro_bml",
        hull_flat + [0.0, 0.0],
        dims={"S": S},
        backend=backend,
    )
    require(flt == 0, f"HB-1 m1_hull_hydro_bml fault=0x{flt:x}")
    vol_demi, lcb, cby, vcb, bml = out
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
    out_m, flt_m, _ = cache.run("lam_rankine/rankine.lay", "r4_rankine_fs_loads", vals_m, {"NB": nb_m, "NF": nf_m, "M": nb_m + nf_m, "NW": nw_m}, backend=backend)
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
    out_c, flt_c, dt_ms = cache.run("lam_rankine/rankine.lay", "r4_rankine_fs_loads", vals_c, {"NB": nb_c, "NF": nf_c, "M": nb_c + nf_c, "NW": nw_c}, backend=backend)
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
        os.path.join(ROOT, "lam_wave_ib", "wave_ib.lay"),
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
    st0 = apply_solid_vel_init(np.fromfile(out_b, dtype=np.float32).reshape(dims + (12,)), dx)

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
        res = subprocess.run([os.path.join(pdir, "pipe_metal"), in_p, out_p, "360"], capture_output=True, text=True, check=True)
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["c", "metal"], default="c", help="Backend for HB-1..4 (default: c)")
    ap.add_argument(
        "--only",
        default="hydro,kochin,rankine,wave_ib",
        help="Comma-separated suites to run: hydro,kochin,rankine,wave_ib,interfoam",
    )
    ap.add_argument("--all", action="store_true", help="Run all suites including GPU interfoam (HB-5)")
    ap.add_argument("--json-out", default="", help="Optional path to write structured JSON results")
    args = ap.parse_args()

    only = {"hydro", "kochin", "rankine", "wave_ib", "interfoam"} if args.all else {s.strip() for s in args.only.split(",") if s.strip()}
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
