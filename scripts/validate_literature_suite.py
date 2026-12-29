#!/usr/bin/env python3
"""
Expanded Empirical Literature Validation Suite across all Laminate Solvers.

Validates compiled Laminate v2 solvers against the 13 newly harvested towing-tank
datasets in `validation/literature/` (see `validation/literature/CATALOG.md`) and
the 9 newly wired SDF bricks (`series60_cb060`, `s175`, `fridsma_a`, `kvlcc2`,
`dtc`, `dsyhs_sysser01/16/19/20`) plus `kcs`, `jbc`, `dtmb5415`, `athena_5365`,
`wigley_kajitani`:

  [hydro]      `lam_hydro` (`hydro_mesh_eval`, `hydro_mesh_eq_2dof`):
               Series 60 Cb=0.60, ITTC S-175, Fridsma Model A (C_Delta=0.608), and DSYHS
               Sysser 1/16/19/20 upright (0 deg) + heeled (10, 20, 30 deg) mesh hydrostatics.
  [kochin]     `lam_kochin` (`k1_quad_gauss9`, `k4_wave_resistance`):
               Series 60 Cb=0.60 (SRI EFD), R/V Athena 5365 (Ratcliffe 2007 wave-cut Cw & drag),
               DSYHS Sysser 1 (UCI #1) & 16 (UCI #16).
  [rankine]    `lam_rankine` (`r4_rankine_fs_loads`):
               Series 60 Cb=0.60 (Cw vs SRI EFD), DSYHS Sysser 1 (UCI #1 EFD).
  [wave_ib]    `lam_wave_ib` (`wave_ib_forces_f64` on baked format-v2 SDF bricks):
               Series 60 Cb=0.60, DSYHS Sysser 1 & 16, KCS, DTC.
  [hullwave]   `lam_hullwave` (Metal GPU `hullwave_surface.lay` M6 Surface+WLS direct steady):
               Wigley Kajitani (1983) 26-station hull wave profiles & Cw, Series 60 Cb=0.60,
               DSYHS Sysser 1, JBC Case 1.3a 18-station hull wave profile, R/V Athena 5365.

For viscous `lam_interfoam` (SUBOFF, 6-hull VOF, Wadlin hydrofoil) and `lam_seakeeping`
(KCS Case 2.10, ITTC S-175, Fridsma A), see `scripts/validate_literature_viscous.py`.

Usage:
  python3 scripts/validate_literature_suite.py --only hydro,kochin,rankine
  python3 scripts/validate_literature_suite.py --only wave_ib,hullwave --backend metal
  python3 scripts/validate_literature_suite.py --json-out validation/literature_suite_results.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gen_validation_meshes import build_mesh_payload
from hull_sdf_baker import OffsetHull, bake_two_level_brick, sample_two_level_phi_vec
from lam_cache import user_work_dir
from lam_cli import find_lam_bin
from lam_sim import compile_kernel
from run_validation import KernelCache, eval_kochin_rw, pad_poly8, rel_err, require
from sdf_brick_py import read_two_level_brick_laminate
from validate_rankine_m2 import (
    KernelCache as RankineKernelCache,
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
    load_reference_brick,
    pack_wave_ib_forces_input,
    parse_fault as wave_ib_parse_fault,
    read_f64 as wave_ib_read_f64,
    write_f64 as wave_ib_write_f64,
)

LIT_DIR = os.path.join(ROOT, "validation", "literature")
BRICKS_DIR = os.path.join(ROOT, "validation", "bricks")
G = 9.80665
RHO_FW = 999.0
NU_FW = 1.139e-6


def ittc57_cf(re_l: float) -> float:
    return 0.075 / ((math.log10(max(re_l, 1e3)) - 2.0) ** 2)


def load_lit(name: str) -> dict:
    with open(os.path.join(LIT_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def offset_table_from_brick(brick_name: str, n_x: int = 81, n_z: int = 41) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a clean (xs, zs, hb) half-breadth table from a baked two-level SDF brick by finding
    the zero crossing phi(x, y, z) = 0 in y >= 0 at each (x, z) node."""
    bk = read_two_level_brick_laminate(os.path.join(BRICKS_DIR, brick_name))
    fo = np.asarray(bk["fine_origin"], dtype=np.float64)
    fd = np.asarray(bk["fine_dims"], dtype=np.float64)
    fh = np.asarray(bk["fine_spacing"], dtype=np.float64)
    hi = fo + (fd - 1.0) * fh
    # Scan coarse envelope to locate tight hull bounds
    x_scan = np.linspace(fo[0], hi[0], 161)
    z_scan = np.linspace(fo[2], hi[2], 81)
    X0, Z0 = np.meshgrid(x_scan, z_scan, indexing="ij")
    pts0 = np.stack([X0.ravel(), np.zeros(X0.size), Z0.ravel()], axis=-1)
    phi0 = sample_two_level_phi_vec(bk, pts0).reshape(X0.shape)
    inside = phi0 < 0.0
    ix = np.nonzero(inside.any(axis=1))[0]
    iz = np.nonzero(inside.any(axis=0))[0]
    x_lo, x_hi = float(x_scan[max(0, ix[0] - 1)]), float(x_scan[min(len(x_scan) - 1, ix[-1] + 1)])
    z_lo, z_hi = float(z_scan[max(0, iz[0] - 1)]), float(z_scan[min(len(z_scan) - 1, iz[-1] + 1)])

    xs = np.linspace(x_lo, x_hi, n_x)
    # Ensure z = 0.0 is included cleanly
    z_below = np.linspace(z_lo, 0.0, max(12, int(round(n_z * (-z_lo) / max(z_hi - z_lo, 1e-6)))))
    z_above = np.linspace(0.0, z_hi, max(6, n_z - len(z_below) + 1))
    zs = np.concatenate([z_below, z_above[1:]])

    # Vectorized bisection for y in [0, hi[1]] where phi(x, y, z) = 0
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    xf, zf = X.ravel(), Z.ravel()
    phi_c = sample_two_level_phi_vec(bk, np.stack([xf, np.zeros_like(xf), zf], axis=-1))
    wet = phi_c < 0.0
    hb = np.zeros_like(xf)
    if np.any(wet):
        xw, zw = xf[wet], zf[wet]
        lo = np.zeros_like(xw)
        hi_y = np.full_like(xw, hi[1])
        for _ in range(22):
            mid = 0.5 * (lo + hi_y)
            pm = sample_two_level_phi_vec(bk, np.stack([xw, mid, zw], axis=-1))
            lo = np.where(pm < 0.0, mid, lo)
            hi_y = np.where(pm < 0.0, hi_y, mid)
        hb[wet] = 0.5 * (lo + hi_y)
    return xs, zs, hb.reshape(len(xs), len(zs))


def pack_hydro_hull(xs, zs, grid, z_max_wl: float | None = 0.0) -> tuple[list[float], int]:
    """Pack (xs, zs, half_breadths) into `lam_hydro` 8-vertex CCW station polygons.
    If z_max_wl is None, includes the full freeboard up to zs[-1] (needed for heeled stability!)."""
    z_arr = np.asarray(zs, dtype=np.float64)
    hb_arr = np.asarray(grid, dtype=np.float64)
    hull_flat: list[float] = []
    for i, x in enumerate(xs):
        row = hb_arr[i]
        if z_max_wl is None:
            mask = row > 1e-5
        else:
            mask = (z_arr <= z_max_wl + 1e-9) & (row > 1e-5)
        if not np.any(mask):
            poly = [(0.0, -1e-4), (1e-5, -5e-5), (1e-5, 1e-5), (-1e-5, 1e-5), (-1e-5, -5e-5)]
        else:
            zk = float(z_arr[mask][0])
            zt = float(z_arr[mask][-1]) if z_max_wl is None else float(z_max_wl)
            if zt <= zk + 1e-4:
                zt = zk + 1e-4
            # 8-vertex symmetric CCW section: 4 levels per side including the keel/flat-bottom level zk
            z0 = zk
            z1 = zk + 0.22 * (zt - zk)
            z2 = zk + 0.58 * (zt - zk)
            z3 = zt + (1e-5 if z_max_wl is not None else 0.0)
            y0 = float(np.interp(z0, z_arr, row))
            y1 = float(np.interp(z1, z_arr, row))
            y2 = float(np.interp(z2, z_arr, row))
            y3 = float(np.interp(zt, z_arr, row))
            poly = [
                (y0, z0), (y1, z1), (y2, z2), (y3, z3),
                (-y3, z3), (-y2, z2), (-y1, z1), (-y0, z0),
            ]
        hull_flat.append(float(x))
        hull_flat.extend(pad_poly8(poly))
    return hull_flat, len(xs)


def build_kochin_mesh_from_offsets(xs, zs, grid, nu: int = 36, nv: int = 12, add_transom_cap: bool = False) -> dict:
    """Build a fixed-grid wetted hull panel mesh compatible with `eval_kochin_rw` via `build_mesh_payload`."""
    xs = np.asarray(xs, dtype=np.float64)
    zs = np.asarray(zs, dtype=np.float64)
    hb = np.asarray(grid, dtype=np.float64)
    wet_z = zs <= 1e-9
    wet_cols = np.any(hb[:, wet_z] > 1e-5, axis=1)
    ix = np.nonzero(wet_cols)[0]
    x_min, x_max = float(xs[ix[0]]), float(xs[ix[-1]])
    L = x_max - x_min
    B = 2.0 * float(hb[:, wet_z].max())
    s_u = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, nu + 1)))
    xq = x_min + s_u * L

    hb_x = np.empty((nu + 1, len(zs)), dtype=np.float64)
    for j in range(len(zs)):
        hb_x[:, j] = np.interp(xq, xs, hb[:, j])

    x_grid, y_grid, z_grid = [], [], []
    for i in range(nu + 1):
        row = hb_x[i]
        m = (zs <= 1e-9) & (row > 1e-5)
        zk = float(zs[m][0]) if np.any(m) else -1e-4
        zk = min(zk, -1e-4)
        zq = zk + np.linspace(0.0, 1.0, nv + 1) * (0.0 - zk)
        yq = np.interp(zq, zs, row)
        x_grid.append([float(xq[i])] * (nv + 1))
        y_grid.append([float(v) for v in yq])
        z_grid.append([float(v) for v in zq])

    payload = build_mesh_payload(x_grid, y_grid, z_grid, L=L, B=B, spacing=None, include_transom=add_transom_cap)
    payload["L_wl"] = L
    payload["S_wet"] = payload["wetted_surface_m2"]
    return payload


# =============================================================================
# 1. HYDROSTATICS (`lam_hydro`: hydro_mesh_eval + hydro_mesh_eq_2dof)
# =============================================================================

def run_hydro_suite(cache: KernelCache, backend: str) -> dict:
    import gen_lam_hydro as h_ref

    print("\n" + "=" * 78)
    print("SUITE 1: MESH SE(3) HYDROSTATICS (`lam_hydro`: hydro_mesh_eval & hydro_mesh_eq_2dof)")
    print("=" * 78)
    results = {}
    id_pose = h_ref.flatten_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))

    # 1a. Series 60 Cb=0.60 (IIHR 3.048 m geosim)
    s60 = load_lit("series60_cb060.json")
    p60 = s60["particulars_cb060_iihr_scale"]
    tris60 = h_ref.offset_table_to_closed_tris(s60["stations_m"], s60["levels_m"], s60["half_breadths_m"], z_cap=0.05)
    out, flt = cache.run("lam_hydro/hydrostatics.lay", "hydro_mesh_eval", h_ref.flatten_tris(tris60) + id_pose, dims={"NT": len(tris60)}, backend=backend)
    require(flt == 0, f"Series 60 hydro_mesh_eval fault=0x{flt:x}")
    vol, lcb, cby, vcb, swet, awp, cfx, cfy, bmt, bml, _ = out
    ref_vol = p60["Cb_published"] * p60["Lpp_m"] * p60["B_m"] * p60["T_m"]
    cb_meas = vol / (p60["Lpp_m"] * p60["B_m"] * p60["T_m"])
    ev = rel_err(vol, ref_vol)
    print(f"  [Series 60 Cb=0.60] V={vol:.5f} m^3 (ref {ref_vol:.5f}, {ev:.2%}) | Cb={cb_meas:.4f} (ref 0.600) | LCB={lcb:.4f} m ({(lcb/p60['Lpp_m']-0.5)*100:+.2f}% Lpp) | BM_L={bml:.3f} m")
    results["series60_cb060"] = {"vol_m3": vol, "ref_vol_m3": ref_vol, "err_vol_rel": ev, "cb": cb_meas, "lcb_m": lcb, "vcb_m": vcb, "bml_m": bml}

    # 1b. ITTC S-175 Container Ship (Full Scale, 175 m)
    s175 = load_lit("s175_container_ship.json")
    p175 = s175["particulars"]
    ch = s175["capytaine_hydrostatics"]
    tris175 = h_ref.offset_table_to_closed_tris(s175["stations_m"], s175["levels_m"], s175["half_breadths_m"], z_cap=1.0)
    out, flt = cache.run("lam_hydro/hydrostatics.lay", "hydro_mesh_eval", h_ref.flatten_tris(tris175) + id_pose, dims={"NT": len(tris175)}, backend=backend)
    require(flt == 0, f"S-175 hydro_mesh_eval fault=0x{flt:x}")
    vol, lcb, cby, vcb, swet, awp, cfx, cfy, bmt, bml, _ = out
    ref_vol = ch["volume_m3"]
    ev = rel_err(vol, ref_vol)
    lcb_aft_mid = lcb - 0.5 * p175["Lpp_m"]
    print(f"  [ITTC S-175 175m]   V={vol:.1f} m^3 (Capytaine {ref_vol:.1f}, {ev:.2%}) | LCB_aft_mid={lcb_aft_mid:+.3f} m (ref +2.547 m) | VCB={vcb:.3f} m | BM_L={bml:.1f} m")
    results["s175"] = {"vol_m3": vol, "ref_vol_m3": ref_vol, "err_vol_rel": ev, "lcb_aft_mid_m": lcb_aft_mid, "vcb_m": vcb, "bml_m": bml}

    # 1c. Fridsma Model A (Config A: C_Delta = 0.608, b = 0.2286 m -> V = 0.007263 m^3, static z_wl = 0.052109 m)
    fr = load_lit("fridsma_planing_series.json")
    pa = fr["parent_model_A_offsets_Lb5_beta20"]
    z_wl_fr = 0.052109
    vol_fr_ref = 0.608 * (pa["B_m"] ** 3)
    tris_fr = h_ref.offset_table_to_closed_tris(pa["stations_m"], [z - z_wl_fr for z in pa["levels_m"]], pa["half_breadths_m"], z_cap=None)
    out, flt = cache.run("lam_hydro/hydrostatics.lay", "hydro_mesh_eval", h_ref.flatten_tris(tris_fr) + id_pose, dims={"NT": len(tris_fr)}, backend=backend)
    require(flt == 0, f"Fridsma A hydro_mesh_eval fault=0x{flt:x}")
    vol, lcb, cby, vcb, swet, awp, cfx, cfy, bmt, bml, _ = out
    ev = rel_err(vol, vol_fr_ref)
    print(f"  [Fridsma Model A]   V={vol:.6f} m^3 (ref {vol_fr_ref:.6f}, {ev:.2%}) | LCB={lcb:.4f} m ({lcb/pa['L_m']*100:.1f}% L from bow) | BM_L={bml:.3f} m")
    results["fridsma_a"] = {"vol_m3": vol, "ref_vol_m3": vol_fr_ref, "err_vol_rel": ev, "lcb_m": lcb, "bml_m": bml}

    # 1d. DSYHS Sysser 01, 16, 19, 20 — Upright (0 deg) + Heeled (10, 20, 30 deg) via hydro_mesh_eq_2dof!
    dsyhs = load_lit("dsyhs_yachts.json")
    hs_map = {r["Sysser"]: r for r in dsyhs["hydrostatics_model_scale"]}
    results["dsyhs"] = {}
    for sid, snum in [("01", 1), ("16", 16), ("19", 19), ("20", 20)]:
        bname = f"dsyhs_sysser{sid}"
        xs, zs, hb = offset_table_from_brick(bname, n_x=41, n_z=25)
        r = hs_map[snum]
        tris_full = h_ref.offset_table_to_closed_tris(xs, zs, hb, z_cap=None)
        tris_flat = h_ref.flatten_tris(tris_full)
        out, flt = cache.run("lam_hydro/hydrostatics.lay", "hydro_mesh_eval", tris_flat + id_pose, dims={"NT": len(tris_full)}, backend=backend)
        require(flt == 0, f"{bname} hydro_mesh_eval fault=0x{flt:x}")
        vol0, lcb0, _, vcb0, _, _, _, _, _, bml0, _ = out
        ev0 = rel_err(vol0, r["volc0"])
        lcb0_dsyhs = 0.8 - lcb0
        heel_rows = []
        for hdeg in [0, 10, 20, 30]:
            phi_rad = math.radians(hdeg)
            pose0 = h_ref.flatten_pose((lcb0, 0.0, 0.0), (lcb0, 0.0, 0.0), h_ref.quat_roll_x(phi_rad))
            out_eq, flt_eq = cache.run(
                "lam_hydro/hydrostatics.lay",
                "hydro_mesh_eq_2dof",
                tris_flat + pose0 + [vol0, 0.0],
                dims={"NT": len(tris_full)},
                backend=backend,
            )
            require(flt_eq == 0, f"{bname} hydro_mesh_eq_2dof heel={hdeg} fault=0x{flt_eq:x}")
            pose_eq = out_eq[0:10]
            gz_eq = out_eq[10]
            # Verify heeled volume conservation via hydro_mesh_eval
            out_v, flt_v = cache.run(
                "lam_hydro/hydrostatics.lay",
                "hydro_mesh_eval",
                tris_flat + pose_eq,
                dims={"NT": len(tris_full)},
                backend=backend,
            )
            require(flt_v == 0, f"{bname} eval heel={hdeg} fault=0x{flt_v:x}")
            v_h, lcb_h = out_v[0], out_v[1]
            # Extract pitch angle from quaternion
            qw, qx, qy, qz = pose_eq[6:10]
            sin_p = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
            th_eq = math.asin(sin_p)
            lcb_h_dsyhs = 0.8 - lcb_h
            lcb_ref = r[f"lcb{hdeg}"]
            heel_rows.append({
                "heel_deg": hdeg,
                "vol_rel_err": rel_err(v_h, vol0),
                "cg_z_m": pose_eq[2],
                "trim_deg": math.degrees(th_eq),
                "gz_at_kg0_m": gz_eq,
                "lcb_dsyhs_m": lcb_h_dsyhs,
                "lcb_ref_m": lcb_ref,
            })
        h30 = heel_rows[-1]
        print(
            f"  [DSYHS Sysser {sid}]   V0={vol0:.5f} (ref {r['volc0']:.5f}, {ev0:.2%}) | "
            f"LCB0={lcb0_dsyhs:+.4f} (ref {r['lcb0']:+.4f}) | "
            f"30deg: trim={h30['trim_deg']:+.2f} deg, GZ(KG=0)={h30['gz_at_kg0_m']*1000:+.1f} mm, dV={h30['vol_rel_err']:.1e}"
        )
        results["dsyhs"][bname] = {
            "vol0_m3": vol0, "ref_vol0_m3": r["volc0"], "err_vol0_rel": ev0,
            "lcb0_dsyhs_m": lcb0_dsyhs, "ref_lcb0_m": r["lcb0"], "bml0_m": bml0,
            "heeled": heel_rows,
        }

    return results


# =============================================================================
# 2. KOCHIN WAVE RESISTANCE (`lam_kochin`: k1_quad_gauss9 + k4_wave_resistance)
# =============================================================================

def run_kochin_suite(cache: KernelCache, backend: str) -> dict:
    print("\n" + "=" * 78)
    print("SUITE 2: KOCHIN THIN-SHIP WAVE RESISTANCE (`lam_kochin`)")
    print("=" * 78)
    results = {}

    # 2a. Series 60 Cb=0.60 vs SRI EFD Cwp & Ct
    s60 = load_lit("series60_cb060.json")
    p60 = s60["particulars_cb060_iihr_scale"]
    L = p60["Lpp_m"]
    mesh60 = build_kochin_mesh_from_offsets(s60["stations_m"], s60["levels_m"], s60["half_breadths_m"], nu=36, nv=12)
    S_wet = mesh60["S_wet"]
    sri_cwp = s60["efd_cb060_sri"]["Cwp_e3_vs_Fn"]
    sri_ct = s60["efd_cb060_sri"]["Ct_e3_vs_Fn"]
    q9c = {}
    rows60 = []
    print(f"  [Series 60 Cb=0.60] Lpp={L:.3f} m, S_wet={S_wet:.4f} m^2 (SRI Cwp & Ct EFD):")
    for pt in sri_cwp:
        fn = pt["Fn"]
        if fn < 0.22 or fn > 0.36:
            continue
        U = fn * math.sqrt(G * L)
        rw = eval_kochin_rw(cache, mesh60, U, RHO_FW, G, tr_mode="none", backends=[backend], quad9_cache=q9c)[backend]
        q_s = 0.5 * RHO_FW * U * U * S_wet
        cw_e3 = rw / q_s * 1e3
        cf_e3 = ittc57_cf(U * L / NU_FW) * 1e3
        ct_est_e3 = cw_e3 + cf_e3
        ct_efd = float(np.interp(fn, [x["Fn"] for x in sri_ct], [x["Ct_e3"] for x in sri_ct]))
        rows60.append({"Fn": fn, "Cw_kochin_e3": cw_e3, "Cwp_efd_e3": pt["Cwp_e3"], "Ct_est_e3": ct_est_e3, "Ct_efd_e3": ct_efd, "Ct_rel_err": (ct_est_e3 - ct_efd) / ct_efd})
        print(f"    Fn={fn:.3f}: Cw_kochin={cw_e3:.3f}e-3 (EFD Cwp={pt['Cwp_e3']:.3f}e-3) | Ct_est={ct_est_e3:.3f} vs EFD {ct_efd:.3f} ({(ct_est_e3-ct_efd)/ct_efd:+.1%})")
    results["series60_cb060"] = rows60

    # 2b. R/V Athena Model 5365 vs Ratcliffe et al. (2007) longitudinal wave-cut Cw & bare-hull drag
    ath_geom = load_lit("athena_5365.json")
    ath_2007 = load_lit("athena_5365_compendium_2007.json")
    L_ath = ath_2007["model_particulars"]["Lpp_m"]
    mesh_ath = build_kochin_mesh_from_offsets(ath_geom["stations_m"], ath_geom["levels_m"], ath_geom["half_breadths_m"], nu=36, nv=12, add_transom_cap=True)
    S_ath = mesh_ath["S_wet"]
    q9_ath = {}
    rows_ath = []
    print(f"  [R/V Athena 5365] Lpp={L_ath:.2f} m, S_wet={S_ath:.3f} m^2 (Ratcliffe 2007 wave-cut Cw & bare-hull drag):")
    for row in ath_2007["tables_4_5_6_8_measurements"]:
        fn = row["Fn"]
        U = row["V_model_m_s"]
        rw = eval_kochin_rw(cache, mesh_ath, U, RHO_FW, G, tr_mode="auto", backends=[backend], quad9_cache=q9_ath)[backend]
        q_s = 0.5 * RHO_FW * U * U * S_ath
        cw_e3 = rw / q_s * 1e3
        rf = ittc57_cf(U * L_ath / NU_FW) * q_s
        rt_est = rw + rf
        # Bare-hull average drag (set 1 Kistler or Block Gage)
        r_efd = row.get("mean_kistler_total_N") or row.get("set1_kistler_total_N")
        cw_wc = row.get("Cw_wavecut_trunc_corr_e3")
        rows_ath.append({"Fn": fn, "U_m_s": U, "Cw_kochin_e3": cw_e3, "Cw_wavecut_efd_e3": cw_wc, "Rt_est_N": rt_est, "Rt_efd_N": r_efd, "Rt_rel_err": (rt_est - r_efd) / r_efd if r_efd else None})
        wc_str = f" (EFD wave-cut {cw_wc:.3f}e-3)" if cw_wc is not None else ""
        rt_str = f"vs EFD {r_efd:6.1f} N ({(rt_est-r_efd)/r_efd:+.1%})" if r_efd else "vs EFD n/a"
        print(f"    Fn={fn:.2f} (U={U:.2f} m/s): Cw={cw_e3:.3f}e-3{wc_str} | Rt_est={rt_est:6.1f} N {rt_str}")
    results["athena_5365_2007"] = rows_ath

    # 2c. DSYHS Sysser 01 (UCI #1, LCB=-2.3%) & 16 (UCI #16) vs UCI 308 towing-tank runs (Rr / W * 1000)
    dsyhs = load_lit("dsyhs_yachts.json")
    uci_hulls = {h["uci_hull_index"]: h for h in dsyhs["uci_upright_resistance"]["hulls"]}
    hs_map = {r["Sysser"]: r for r in dsyhs["hydrostatics_model_scale"]}
    results["dsyhs"] = {}
    for sid, snum, uci_id in [("01", 1, 1), ("16", 16, 16)]:
        bname = f"dsyhs_sysser{sid}"
        xs, zs, hb = offset_table_from_brick(bname, n_x=65, n_z=41)
        mesh_y = build_kochin_mesh_from_offsets(xs, zs, hb, nu=36, nv=12)
        L_y = hs_map[snum]["lwl0"]
        W_y = RHO_FW * G * hs_map[snum]["volc0"]
        pts = uci_hulls[uci_id]["points"]
        q9_y = {}
        rows_y = []
        print(f"  [DSYHS Sysser {sid}] Lwl={L_y:.3f} m, W={W_y:.1f} N (UCI #{uci_id} residuary resistance 1000*Rr/W):")
        for pt in pts:
            fn = pt["Fn"]
            if fn not in (0.25, 0.30, 0.35, 0.40, 0.45):
                continue
            U = fn * math.sqrt(G * L_y)
            rw = eval_kochin_rw(cache, mesh_y, U, RHO_FW, G, tr_mode="none", backends=[backend], quad9_cache=q9_y)[backend]
            rw_w_e3 = rw / W_y * 1e3
            efd_e3 = pt["Rr_over_W_e3"]
            rows_y.append({"Fn": fn, "Rw_over_W_kochin_e3": rw_w_e3, "Rr_over_W_efd_e3": efd_e3, "ratio": rw_w_e3 / efd_e3})
            print(f"    Fn={fn:.2f}: 1000*Rw/W={rw_w_e3:6.2f} vs EFD Rr/W={efd_e3:6.2f} (ratio {rw_w_e3/efd_e3:.2f}x)")
        results["dsyhs"][bname] = rows_y

    return results


# =============================================================================
# 3. FREE-SURFACE RANKINE BEM (`lam_rankine`: r4_rankine_fs_loads)
# =============================================================================

def run_rankine_monohull(rcache: RankineKernelCache, xs, zs, grid, L: float, B: float, U: float, backend: str, nu: int = 24, nv: int = 8, nx: int = 44, ny: int = 8):
    body, gs, wlx, wlyo, _ = build_offset_hull_panels(xs, zs, grid, nu, nv, y_offset=0.0, full_demihull=False)
    fs, blk = build_monohull_fs_grid(wlx, wlyo, L, 0.5 * B, nx, ny)
    wl = build_waterline_segs(body, fs, nu, nv, y_sym=True, full_demihull=False)
    daw = build_dawson_rows_via_kernel(rcache, blk, U, G, backend="c")
    nb, nf, nw = len(body), len(fs), len(wl)
    vals = (
        [x for p in body for x in pack_rankine_panel(p)]
        + [x for g0 in gs for x in pack_grad_st(g0)]
        + [x for f in fs for x in pack_fs_panel(f)]
        + [x for d in daw for x in pack_dawson(d)]
        + [x for s in wl for x in pack_wl_seg(s)]
        + [float(i) for i in range(nb + nf)]
        + [U, RHO_FW, G, 0.0, 0.5 * L, 1.0]
    )
    out, flt, dt_ms = rcache.run(
        "archive/lam_rankine/rankine.lay",
        "r4_rankine_fs_loads",
        vals,
        {"NB": nb, "NF": nf, "M": nb + nf, "NW": nw},
        backend=backend,
    )
    require(flt == 0, f"r4_rankine_fs_loads fault=0x{flt:x}")
    return out[0], out[1], out[2], dt_ms  # Rw, Fz, My, ms


def run_rankine_suite(rcache: RankineKernelCache, backend: str) -> dict:
    print("\n" + "=" * 78)
    print("SUITE 3: 3D FREE-SURFACE RANKINE BEM (`lam_rankine`: r4_rankine_fs_loads)")
    print("=" * 78)
    results = {}

    # 3a. Series 60 Cb=0.60 across Fn = 0.25, 0.28, 0.316, 0.35
    s60 = load_lit("series60_cb060.json")
    p60 = s60["particulars_cb060_iihr_scale"]
    L, B = p60["Lpp_m"], p60["B_m"]
    mesh60 = build_kochin_mesh_from_offsets(s60["stations_m"], s60["levels_m"], s60["half_breadths_m"], nu=36, nv=12)
    S_wet = mesh60["S_wet"]
    sri_cwp = s60["efd_cb060_sri"]["Cwp_e3_vs_Fn"]
    sri_ct = s60["efd_cb060_sri"]["Ct_e3_vs_Fn"]
    rows60 = []
    print(f"  [Series 60 Cb=0.60] Free-Surface Rankine BEM (Lpp={L:.3f} m):")
    for fn in [0.25, 0.28, 0.316, 0.35]:
        U = fn * math.sqrt(G * L)
        rw, fz, my, ms = run_rankine_monohull(rcache, s60["stations_m"], s60["levels_m"], s60["half_breadths_m"], L, B, U, backend)
        q_s = 0.5 * RHO_FW * U * U * S_wet
        cw_e3 = rw / q_s * 1e3
        cf_e3 = ittc57_cf(U * L / NU_FW) * 1e3
        ct_est = cw_e3 + cf_e3
        cwp_efd = float(np.interp(fn, [x["Fn"] for x in sri_cwp], [x["Cwp_e3"] for x in sri_cwp]))
        ct_efd = float(np.interp(fn, [x["Fn"] for x in sri_ct], [x["Ct_e3"] for x in sri_ct]))
        rows60.append({"Fn": fn, "Cw_rankine_e3": cw_e3, "Cwp_efd_e3": cwp_efd, "Ct_est_e3": ct_est, "Ct_efd_e3": ct_efd, "Fz_N": fz, "My_Nm": my, "ms": ms})
        print(f"    Fn={fn:.3f}: Cw={cw_e3:.3f}e-3 (EFD Cwp={cwp_efd:.3f}e-3) | Ct_est={ct_est:.3f} vs EFD {ct_efd:.3f} ({(ct_est-ct_efd)/ct_efd:+.1%}) | Fz={fz:+.1f} N ({ms:.0f} ms)")
    results["series60_cb060"] = rows60

    # 3b. DSYHS Sysser 01 (UCI #1, LCB=-2.3%) across Fn = 0.25, 0.30, 0.35, 0.40, 0.45
    dsyhs = load_lit("dsyhs_yachts.json")
    uci_1 = [h for h in dsyhs["uci_upright_resistance"]["hulls"] if h["uci_hull_index"] == 1][0]
    hs1 = [r for r in dsyhs["hydrostatics_model_scale"] if r["Sysser"] == 1][0]
    xs, zs, hb = offset_table_from_brick("dsyhs_sysser01", n_x=65, n_z=41)
    L_y, B_y = hs1["lwl0"], hs1["bwl0"]
    W_y = RHO_FW * G * hs1["volc0"]
    rows_y = []
    print(f"  [DSYHS Sysser 01] Free-Surface Rankine BEM (Lwl={L_y:.3f} m, UCI #1):")
    for fn in [0.25, 0.30, 0.35, 0.40, 0.45]:
        U = fn * math.sqrt(G * L_y)
        rw, fz, my, ms = run_rankine_monohull(rcache, xs, zs, hb, L_y, B_y, U, backend)
        rw_w_e3 = rw / W_y * 1e3
        efd_e3 = float(np.interp(fn, [p["Fn"] for p in uci_1["points"]], [p["Rr_over_W_e3"] for p in uci_1["points"]]))
        rows_y.append({"Fn": fn, "Rw_over_W_rankine_e3": rw_w_e3, "Rr_over_W_efd_e3": efd_e3, "ratio": rw_w_e3 / efd_e3, "Fz_N": fz, "ms": ms})
        print(f"    Fn={fn:.2f}: 1000*Rw/W={rw_w_e3:6.2f} vs EFD Rr/W={efd_e3:6.2f} (ratio {rw_w_e3/efd_e3:.2f}x) | Fz={fz:+.1f} N ({ms:.0f} ms)")
    results["dsyhs_sysser01"] = rows_y

    return results


# =============================================================================
# 4. 3D CUT-CELL SDFBRICK WAVE SOLVER (`lam_wave_ib`: wave_ib_forces_f64)
# =============================================================================

def run_wave_ib_suite(lam_bin: str, work_dir: str, backend: str) -> dict:
    import subprocess
    print("\n" + "=" * 78)
    print(f"SUITE 4: 3D CUT-CELL SDFBRICK WAVE SOLVER (`lam_wave_ib`, backend={backend})")
    print("=" * 78)
    kdir = os.path.join(work_dir, "lam_wave_ib__wave_ib_forces_f64")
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

    def eval_case(brick, L, B, T, U, pivot, dx_frac=0.036, dy_frac=0.018, dz_frac=0.012):
        grid = build_wave_ib_grid(L, B, T, U, g=G, dx_core=dx_frac * L, dy_core=dy_frac * L, dz_core=dz_frac * L)
        flow = dict(uInf=U, g=G, rho=RHO_FW, symFactor=2.0, epsScale=0.55, aMin=1e-5, diagReg=0.0, bicgTol=1e-7, bicgMaxIt=1200)
        vals, dims = pack_wave_ib_forces_input(grid, flow, brick, demi_off=0.0, pivot=pivot, cg=(0.0, 0.0, 0.0), trim_rad=0.0)
        in_b, out_b = os.path.join(kdir, "in.bin"), os.path.join(kdir, "out.bin")
        wave_ib_write_f64(in_b, vals)
        t0 = time.perf_counter()
        res = subprocess.run([bin_path, in_b, out_b, "1"] + [f"{k}={v}" for k, v in dims.items()], check=True, capture_output=True, text=True)
        ms = (time.perf_counter() - t0) * 1000.0
        flt = wave_ib_parse_fault(res.stdout, res.stderr, "wave_ib_forces_f64")
        require(flt == 0, f"wave_ib fault=0x{flt:x}")
        out = wave_ib_read_f64(out_b)
        return out[0], out[1], out[2], out[3], ms, grid["dims"]

    results = {}

    # 4a. Series 60 Cb=0.60
    s60 = load_lit("series60_cb060.json")
    p60 = s60["particulars_cb060_iihr_scale"]
    bk60, _ = load_reference_brick(BRICKS_DIR, "series60_cb060")
    L, B, T = p60["Lpp_m"], p60["B_m"], p60["T_m"]
    S_wet = build_kochin_mesh_from_offsets(s60["stations_m"], s60["levels_m"], s60["half_breadths_m"], nu=36, nv=12)["S_wet"]
    sri_cwp = s60["efd_cb060_sri"]["Cwp_e3_vs_Fn"]
    sri_ct = s60["efd_cb060_sri"]["Ct_e3_vs_Fn"]
    rows60 = []
    print(f"  [Series 60 Cb=0.60] baked brick (Lpp={L:.3f} m):")
    for fn in [0.25, 0.28, 0.316, 0.35]:
        U = fn * math.sqrt(G * L)
        rw, rp, fz, my, ms, gdims = eval_case(bk60, L, B, T, U, pivot=(0.5 * L, 0.0, 0.0))
        q_s = 0.5 * RHO_FW * U * U * S_wet
        cw_rw, cw_rp = rw / q_s * 1e3, rp / q_s * 1e3
        cf_e3 = ittc57_cf(U * L / NU_FW) * 1e3
        cwp_efd = float(np.interp(fn, [x["Fn"] for x in sri_cwp], [x["Cwp_e3"] for x in sri_cwp]))
        ct_efd = float(np.interp(fn, [x["Fn"] for x in sri_ct], [x["Ct_e3"] for x in sri_ct]))
        rows60.append({"Fn": fn, "Cw_Rw_e3": cw_rw, "Cw_Rp_e3": cw_rp, "Cwp_efd_e3": cwp_efd, "Ct_est_Rp_e3": cw_rp + cf_e3, "Ct_efd_e3": ct_efd, "Fz_N": fz, "ms": ms})
        print(f"    Fn={fn:.3f} {gdims}: Cw_Rw={cw_rw:.3f} Cw_Rp={cw_rp:.3f} (EFD Cwp={cwp_efd:.3f}) | Ct_Rp={cw_rp+cf_e3:.3f} vs EFD {ct_efd:.3f} ({(cw_rp+cf_e3-ct_efd)/ct_efd:+.1%}) | {ms:.0f} ms")
    results["series60_cb060"] = rows60

    # 4b. DSYHS Sysser 01 (UCI #1) & 16 (UCI #16)
    dsyhs = load_lit("dsyhs_yachts.json")
    uci_hulls = {h["uci_hull_index"]: h for h in dsyhs["uci_upright_resistance"]["hulls"]}
    hs_map = {r["Sysser"]: r for r in dsyhs["hydrostatics_model_scale"]}
    results["dsyhs"] = {}
    for sid, snum, uci_id in [("01", 1, 1), ("16", 16, 16)]:
        bname = f"dsyhs_sysser{sid}"
        bk, _ = load_reference_brick(BRICKS_DIR, bname)
        r = hs_map[snum]
        L_y, B_y, T_y = r["lwl0"], r["bwl0"], r["tc0"]
        W_y = RHO_FW * G * r["volc0"]
        pts = uci_hulls[uci_id]["points"]
        rows_y = []
        print(f"  [DSYHS Sysser {sid}] baked CAD brick (Lwl={L_y:.3f} m):")
        for fn in [0.30, 0.35, 0.40, 0.45]:
            U = fn * math.sqrt(G * L_y)
            rw, rp, fz, my, ms, gdims = eval_case(bk, L_y, B_y, T_y, U, pivot=(0.5 * L_y, 0.0, 0.0))
            rw_e3, rp_e3 = rw / W_y * 1e3, rp / W_y * 1e3
            efd_e3 = float(np.interp(fn, [p["Fn"] for p in pts], [p["Rr_over_W_e3"] for p in pts]))
            rows_y.append({"Fn": fn, "Rw_W_e3": rw_e3, "Rp_W_e3": rp_e3, "Rr_W_efd_e3": efd_e3, "ms": ms})
            print(f"    Fn={fn:.2f} {gdims}: 1000*Rw/W={rw_e3:5.2f} Rp/W={rp_e3:5.2f} vs EFD Rr/W={efd_e3:5.2f} | {ms:.0f} ms")
        results["dsyhs"][bname] = rows_y

    # 4c. Benchmark CAD ships: KCS (Fn=0.260), DTC (Fn=0.218)
    for bname, key, fn_val, L_c, B_c, T_c, S_c, ct_efd in [
        ("kcs", "kcs", 0.260, 7.2786, 1.0190, 0.3418, 9.4379, 3.557),
        ("dtc", "dtc", 0.218, 5.976, 0.859, 0.244, 6.243, 3.661),
    ]:
        bk, _ = load_reference_brick(BRICKS_DIR, bname)
        U = fn_val * math.sqrt(G * L_c)
        rw, rp, fz, my, ms, gdims = eval_case(bk, L_c, B_c, T_c, U, pivot=(0.5 * L_c, 0.0, 0.0))
        q_s = 0.5 * RHO_FW * U * U * S_c
        cw_rw, cw_rp = rw / q_s * 1e3, rp / q_s * 1e3
        cf_e3 = ittc57_cf(U * L_c / NU_FW) * 1e3
        print(f"  [{bname.upper():4s} CAD] Fn={fn_val:.3f} {gdims}: Cw_Rw={cw_rw:.3f} Cw_Rp={cw_rp:.3f} | Ct_Rp={cw_rp+cf_e3:.3f} vs EFD {ct_efd:.3f} ({(cw_rp+cf_e3-ct_efd)/ct_efd:+.1%}) | {ms:.0f} ms")
        results[bname] = {"Fn": fn_val, "Cw_Rw_e3": cw_rw, "Cw_Rp_e3": cw_rp, "Cf_ittc57_e3": cf_e3, "Ct_Rp_e3": cw_rp + cf_e3, "Ct_efd_e3": ct_efd, "Fz_N": fz, "ms": ms}

    return results


# =============================================================================
# 5. NONLINEAR STEADY SURFACE+WLS GPU SOLVER (`lam_hullwave` M6 Metal GPU)
# =============================================================================

def run_hullwave_suite(lam_bin: str, work_dir: str) -> dict:
    from validate_hullwave_surface import (
        MetalSurfaceSteadySolver,
        build_catamaran_grid,
        build_metal_surface_lib,
        build_scaled_isotropic_grid,
        compute_waterplane_props,
        ittc78_form_factor_1pk,
        make_catamaran_tris,
        make_offset_hull_tris,
        solve_steady_active_set_anderson,
    )
    print("\n" + "=" * 78)
    print("SUITE 5: GPU NONLINEAR STEADY SURFACE+WLS (`lam_hullwave` M6 Metal GPU)")
    print("=" * 78)
    lib = build_metal_surface_lib(lam_bin, os.path.join(work_dir, "hw_surface_m6"))
    results = {}

    def prepare_hw_hull(xs, zs, hb, Lpp: float, h_brick: float, stride_x: int = 1, stride_z: int = 1, tag_transom: bool = True):
        xs = np.asarray(xs, dtype=np.float64)
        zs = np.asarray(zs, dtype=np.float64)
        hb = np.asarray(hb, dtype=np.float64)
        if zs[-1] < 0.06 * Lpp:
            zs = np.append(zs, [0.06 * Lpp])
            hb = np.column_stack([hb, hb[:, -1]])
        x_mid = 0.5 * (xs[0] + xs[-1])
        xs_hw = (x_mid - xs)[::-1].copy()
        hb_hw = hb[::-1, :].copy()
        hull = OffsetHull(xs_hw, zs, hb_hw)
        tris = make_offset_hull_tris(xs_hw, zs, hb_hw, x_shift=0.0, stride_x=stride_x, stride_z=stride_z, tag_transom=tag_transom)
        brick = bake_two_level_brick(hull, h=h_brick, coarse_factor=2)
        A_wp, x_cf, I_L = compute_waterplane_props(xs_hw, zs, hb_hw)
        return xs_hw, zs, hb_hw, brick, tris, A_wp, I_L

    def sample_hull_wave_profile(eta_2d: np.ndarray, x_grid: np.ndarray, y_grid: np.ndarray, xs_hw: np.ndarray, hb_hw_wl: np.ndarray, x_query_hw: np.ndarray):
        """Sample eta(x, y) right at the hull waterline y = hb_wl(x) + 0.5*dy (outboard side)."""
        out = np.empty(len(x_query_hw), dtype=np.float64)
        dy_c = float(np.min(np.diff(y_grid)))
        for idx, xq in enumerate(x_query_hw):
            yw = float(np.interp(xq, xs_hw, hb_hw_wl)) + 0.5 * dy_c
            ix = int(np.clip(np.searchsorted(x_grid, xq) - 1, 0, len(x_grid) - 2))
            iy = int(np.clip(np.searchsorted(y_grid, yw) - 1, 0, len(y_grid) - 2))
            tx = np.clip((xq - x_grid[ix]) / max(x_grid[ix + 1] - x_grid[ix], 1e-12), 0.0, 1.0)
            ty = np.clip((yw - y_grid[iy]) / max(y_grid[iy + 1] - y_grid[iy], 1e-12), 0.0, 1.0)
            out[idx] = (
                (1 - tx) * (1 - ty) * eta_2d[ix, iy]
                + tx * (1 - ty) * eta_2d[ix + 1, iy]
                + (1 - tx) * ty * eta_2d[ix, iy + 1]
                + tx * ty * eta_2d[ix + 1, iy + 1]
            )
        return out

    # 5a. Wigley Kajitani (1983) 26-station Hull Wave Profiles + Cw (all 6 Fn, Fixed & Free!)
    kaj = load_lit("wigley_kajitani_extended.json")
    tbl1 = kaj["kajitani_1983_table1_wave_profiles_UT_2p5m"]
    st_2xL = np.asarray(tbl1["stations_2x_over_L"], dtype=np.float64)  # -1 at bow FP, +1 at stern AP
    L_w, B_w, T_w = 2.5, 0.25, 0.15625
    xs_w = np.linspace(-0.5 * L_w, 0.5 * L_w, 121)
    zs_w = np.concatenate([np.linspace(-T_w, 0.0, 33), np.linspace(0.0, T_w, 9)[1:]])
    Xw, Zw = np.meshgrid(xs_w, zs_w, indexing="ij")
    hb_w = 0.5 * B_w * (1.0 - (2.0 * Xw / L_w) ** 2) * np.where(Zw < 0.0, 1.0 - (Zw / T_w) ** 2, 1.0)
    xs_hw, zs_hw, hb_hw, bk_w, tris_w, Awp_w, IL_w = prepare_hw_hull(xs_w, zs_w, hb_w, L_w, h_brick=0.008, stride_x=2, stride_z=1)
    x_g, y_g, sig_g, h_g, nu_g = build_scaled_isotropic_grid(L_w, delta_over_L=0.02)
    iz_wl = int(np.argmin(np.abs(zs_hw)))
    # In HullWave (+X bow), bow is +L/2, stern is -L/2 -> x_hw = -0.5 * L * (2x/L)
    x_query_w = -0.5 * L_w * st_2xL
    S_w = 0.9293
    M_w = RHO_FW * (4.0 / 9.0) * L_w * B_w * T_w
    rows_w = []
    print(f"  [Wigley Kajitani 1983] 26-station hull wave profiles g*zeta/U^2 & Cw (L={L_w} m, grid={len(x_g)}x{len(y_g)}x{len(sig_g)}):")
    for fn_str, fn_val in [("Fn_0.250", 0.250), ("Fn_0.267", 0.267), ("Fn_0.289", 0.289), ("Fn_0.316", 0.316), ("Fn_0.354", 0.354), ("Fn_0.408", 0.408)]:
        U = fn_val * math.sqrt(G * L_w)
        q_dyn = 0.5 * RHO_FW * U * U * S_w
        sol = MetalSurfaceSteadySolver(lib, x_g, y_g, sig_g, h_g, nu_g, bk_w, tris_w, U=U, use_surface_forces=True)
        res = solve_steady_active_set_anderson(sol, free_heave_pitch=True, mass=M_w, A_wp=Awp_w, I_L=IL_w, transom_mode="wet", maxiter_inner=35, mixing=0.75)
        cw_e3 = (-sol.last_surf_forces[0] / q_dyn) * 1e3
        eta_prof = sample_hull_wave_profile(res["eta"], x_g, y_g, xs_hw, hb_hw[:, iz_wl], x_query_w)
        nd_pred = G * eta_prof / (U * U)
        nd_efd = np.asarray(tbl1["free_to_sink_and_trim"][fn_str], dtype=np.float64)
        corr = float(np.corrcoef(nd_pred, nd_efd)[0, 1])
        rmse = float(np.sqrt(np.mean((nd_pred - nd_efd) ** 2)))
        sol.close()
        rows_w.append({"Fn": fn_val, "Cw_e3": cw_e3, "sink_mm": res["z"] * 1e3, "trim_deg": math.degrees(res["pitch"]), "wave_profile_r": corr, "wave_profile_rmse": rmse, "wall_s": res["wall_s"]})
        print(f"    Fn={fn_val:.3f}: Cw={cw_e3:.3f}e-3 | sink={res['z']*1e3:+.2f}mm trim={math.degrees(res['pitch']):+.3f}deg | 26-pt wave profile r={corr:.4f}, RMSE={rmse:.4f} ({res['wall_s']:.1f}s)")
    results["wigley_kajitani_profiles"] = rows_w

    # 5b. Series 60 Cb=0.60 (Refined 81-station table, Free heave+pitch vs SRI EFD Cwp, Ct, sinkage, trim!)
    s60 = load_lit("series60_cb060.json")
    p60 = s60["particulars_cb060_iihr_scale"]
    L60 = p60["Lpp_m"]
    # Refine 25-station table to 81 stations x 25 levels so WLS surface triangles match fine brick smoothness
    xs60_r = np.linspace(s60["stations_m"][0], s60["stations_m"][-1], 81)
    zs60_r = np.linspace(s60["levels_m"][0], s60["levels_m"][-1], 25)
    hb60_0 = np.asarray(s60["half_breadths_m"], dtype=np.float64)
    hb60_x = np.column_stack([np.interp(xs60_r, s60["stations_m"], hb60_0[:, j]) for j in range(hb60_0.shape[1])])
    hb60_r = np.vstack([np.interp(zs60_r, s60["levels_m"], hb60_x[i, :]) for i in range(len(xs60_r))])
    xs_hw, zs_hw, hb_hw, bk60, tris60, Awp60, IL60 = prepare_hw_hull(xs60_r, zs60_r, hb60_r, L60, h_brick=0.010, stride_x=1, stride_z=1, tag_transom=True)
    x_g, y_g, sig_g, h_g, nu_g = build_scaled_isotropic_grid(L60, delta_over_L=0.02)
    sol0 = MetalSurfaceSteadySolver(lib, x_g, y_g, sig_g, h_g, nu_g, bk60, tris60, U=1.0, use_surface_forces=True)
    sol0.eval_and_precond(np.zeros(sol0.NF), np.zeros(sol0.NF), do_forces=True, do_precond=False)
    V60, S60 = float(sol0.last_hyd[6]), float(sol0.last_hyd[7])
    LCB60 = float(-sol0.last_hyd[4] / max(sol0.last_hyd[2], 1e-12))
    fx_tare60 = float(sol0.last_hyd[0])
    sol0.close()
    M60 = RHO_FW * V60
    sri_cwp = s60["efd_cb060_sri"]["Cwp_e3_vs_Fn"]
    sri_ct = s60["efd_cb060_sri"]["Ct_e3_vs_Fn"]
    sri_sink = s60["efd_cb060_sri"]["sinkage_h_over_L_vs_Fn"]
    sri_trim = s60["efd_cb060_sri"]["trim_mrad_vs_Fn"]
    rows60 = []
    print(f"  [Series 60 Cb=0.60] M6 Surface+WLS Free 2-DOF (V={V60:.5f} m^3, S={S60:.4f} m^2, Fx_calm={fx_tare60:+.2e} N):")
    for fn in [0.25, 0.28, 0.316, 0.34]:
        U = fn * math.sqrt(G * L60)
        q_dyn = 0.5 * RHO_FW * U * U * S60
        sol = MetalSurfaceSteadySolver(lib, x_g, y_g, sig_g, h_g, nu_g, bk60, tris60, U=U, xG0=(LCB60, 0.0, 0.0), pivot=(LCB60, 0.0, 0.0), use_surface_forces=True)
        res = solve_steady_active_set_anderson(sol, free_heave_pitch=True, mass=M60, A_wp=Awp60, I_L=IL60, transom_mode="auto", maxiter_inner=35, mixing=0.65)
        cw_surf = (-sol.last_surf_forces[0] / q_dyn) * 1e3
        cw_cut = (-sol.last_cut_forces[0] / q_dyn) * 1e3
        # Takeshi et al. (1987) SRI 4.0 m geosim ITTC-57 skin friction (`efd_cb060_sri` is tabulated at L=4.0 m, 20 C)
        u_sri = fn * math.sqrt(G * 4.0)
        cf_e3 = ittc57_cf(u_sri * 4.0 / 1.004e-6) * 1e3
        cwp_efd = float(np.interp(fn, [x["Fn"] for x in sri_cwp], [x["Cwp_e3"] for x in sri_cwp]))
        ct_efd = float(np.interp(fn, [x["Fn"] for x in sri_ct], [x["Ct_e3"] for x in sri_ct]))
        sink_efd_e3 = float(np.interp(fn, [x["Fn"] for x in sri_sink], [x["h_over_L"] for x in sri_sink]))
        trim_efd_deg = float(np.interp(fn, [x["Fn"] for x in sri_trim], [x["trim_deg"] for x in sri_trim]))
        sink_pred_e3 = (res["z"] / L60) * 1e3
        trim_pred_deg = math.degrees(res["pitch"])  # bow-down positive matches SRI Fig13b
        sol.close()
        rows60.append({"Fn": fn, "Cw_surf_e3": cw_surf, "Cw_cut_e3": cw_cut, "Cwp_efd_e3": cwp_efd, "Ct_surf_e3": cw_surf + cf_e3, "Ct_cut_e3": cw_cut + cf_e3, "Ct_efd_e3": ct_efd, "sink_hL_e3": sink_pred_e3, "sink_efd_e3": sink_efd_e3, "trim_deg": trim_pred_deg, "trim_efd_deg": trim_efd_deg, "conv": res["converged"], "wall_s": res["wall_s"]})
        print(f"    Fn={fn:.3f}: Cw_sw={cw_surf:+.3f} Cw_cc={cw_cut:+.3f} (EFD Cwp={cwp_efd:.3f}) | h/L*1e3={sink_pred_e3:+.2f} (EFD {sink_efd_e3:+.2f}) | trim={trim_pred_deg:+.3f}deg (EFD {trim_efd_deg:+.3f}) ({res['wall_s']:.1f}s)")
    results["series60_cb060"] = rows60

    # 5c. DSYHS Sysser 01 (UCI #1, 50 cells per Lwl = 1.60 m covering overall overhang length L_oa = 2.14 m, free 2-DOF)
    dsyhs = load_lit("dsyhs_yachts.json")
    uci_hulls = {h["uci_hull_index"]: h for h in dsyhs["uci_upright_resistance"]["hulls"]}
    hs_map = {r["Sysser"]: r for r in dsyhs["hydrostatics_model_scale"]}
    results["dsyhs"] = {}
    for sid, snum, uci_id in [("01", 1, 1)]:
        bname = f"dsyhs_sysser{sid}"
        xs_b, zs_b, hb_b = offset_table_from_brick(bname, n_x=73, n_z=41)
        r_hs = hs_map[snum]
        L_y = r_hs["lwl0"]
        L_oa = float(xs_b[-1] - xs_b[0])
        xs_hw, zs_hw, hb_hw, bk_y, tris_y, Awp_y, IL_y = prepare_hw_hull(xs_b, zs_b, hb_b, L_oa, h_brick=0.008, stride_x=1, stride_z=1)
        x_g, y_g, sig_g, h_g, nu_g = build_scaled_isotropic_grid(L_oa, delta_over_L=0.02 * (L_y / L_oa))
        sol0 = MetalSurfaceSteadySolver(lib, x_g, y_g, sig_g, h_g, nu_g, bk_y, tris_y, U=1.0, use_surface_forces=True)
        sol0.eval_and_precond(np.zeros(sol0.NF), np.zeros(sol0.NF), do_forces=True, do_precond=False)
        V_y = float(sol0.last_hyd[6])
        LCB_y = float(-sol0.last_hyd[4] / max(sol0.last_hyd[2], 1e-12))
        sol0.close()
        M_y = RHO_FW * V_y
        W_y = M_y * G
        pts = uci_hulls[uci_id]["points"]
        rows_y = []
        print(f"  [DSYHS Sysser {sid}] M6 Surface+WLS (Lwl={L_y:.2f} m, Loa={L_oa:.2f} m, V={V_y:.5f} vs ref {r_hs['volc0']:.5f}):")
        for fn in [0.30, 0.35, 0.40, 0.45]:
            U = fn * math.sqrt(G * L_y)
            sol = MetalSurfaceSteadySolver(lib, x_g, y_g, sig_g, h_g, nu_g, bk_y, tris_y, U=U, use_surface_forces=True)
            res = solve_steady_active_set_anderson(sol, free_heave_pitch=False, transom_mode="auto", maxiter_inner=30, mixing=0.50)
            rw_sw = (-sol.last_surf_forces[0] / W_y) * 1e3
            rw_cc = (-sol.last_cut_forces[0] / W_y) * 1e3
            efd_e3 = float(np.interp(fn, [p["Fn"] for p in pts], [p["Rr_over_W_e3"] for p in pts]))
            sol.close()
            rows_y.append({"Fn": fn, "Rw_sw_W_e3": rw_sw, "Rw_cc_W_e3": rw_cc, "Rr_W_efd_e3": efd_e3, "conv": res["converged"], "wall_s": res["wall_s"]})
            print(f"    Fn={fn:.2f}: 1000*Rw_sw/W={rw_sw:+5.2f} Rw_cc/W={rw_cc:+5.2f} vs EFD Rr/W={efd_e3:5.2f} (conv={res['converged']}, {res['wall_s']:.1f}s)")
        results["dsyhs"][bname] = rows_y

    # 5d. JBC Case 1.3a 18-station experimental hull wave profile (Fn = 0.142)
    jbc_lit = load_lit("t2015_jbc_wave_wake.json")
    L_j = jbc_lit["model_particulars"]["Lpp_m"]
    xs_b, zs_b, hb_b = offset_table_from_brick("jbc", n_x=81, n_z=45)
    xs_hw, zs_hw, hb_hw, bk_j, tris_j, Awp_j, IL_j = prepare_hw_hull(xs_b, zs_b, hb_b, L_j, h_brick=0.025, stride_x=2, stride_z=1)
    x_g, y_g, sig_g, h_g, nu_g = build_scaled_isotropic_grid(L_j, delta_over_L=0.02)
    U_j = 0.142 * math.sqrt(G * L_j)
    sol_j = MetalSurfaceSteadySolver(lib, x_g, y_g, sig_g, h_g, nu_g, bk_j, tris_j, U=U_j, use_surface_forces=True)
    res_j = solve_steady_active_set_anderson(sol_j, free_heave_pitch=False, transom_mode="wet", maxiter_inner=35, mixing=0.6)
    iz_wl = int(np.argmin(np.abs(zs_hw)))
    wp_pts = jbc_lit["hull_wave_profile_case_1_3a"]
    # JBC x/Lpp = 0 at FP bow, 1 at AP stern -> in HullWave (+X bow, centered at x_mid): x_hw = 0.5*L - (x/L)*L
    xq_j = np.array([0.5 * L_j - p["x_over_Lpp"] * L_j for p in wp_pts])
    zeta_pred = sample_hull_wave_profile(res_j["eta"], x_g, y_g, xs_hw, hb_hw[:, iz_wl], xq_j) / L_j
    zeta_efd = np.array([p["zeta_over_Lpp"] for p in wp_pts])
    r_j = float(np.corrcoef(zeta_pred, zeta_efd)[0, 1])
    rmse_j = float(np.sqrt(np.mean((zeta_pred - zeta_efd) ** 2)))
    sol_j.close()
    print(f"  [JBC Case 1.3a] Fn=0.142 (Lpp={L_j} m): 18-station hull wave profile r={r_j:.4f}, RMSE(zeta/Lpp)={rmse_j:.5f} (bow peak pred {zeta_pred[0]:.5f} vs EFD {zeta_efd[0]:.5f}) ({res_j['wall_s']:.1f}s)")
    results["jbc_case_1_3a_wave_profile"] = {"Fn": 0.142, "r": r_j, "rmse_zeta_over_Lpp": rmse_j, "bow_peak_pred": float(zeta_pred[0]), "bow_peak_efd": float(zeta_efd[0]), "wall_s": res_j["wall_s"]}

    # 5e. R/V Athena Model 5365 (Wet -> Transitional -> Dry Transom active-set vs Ratcliffe 2007 Tables 4-8!)
    ath_geom = load_lit("athena_5365.json")
    ath_2007 = load_lit("athena_5365_compendium_2007.json")
    L_a = ath_geom["Lpp_m"]
    # Ratcliffe et al. (2007) bare-hull 397 kg displacement condition (T = 0.190 m, 7 mm deeper/heavier than Jenkins 1984 373 kg / 0.183 m DWL)
    zs_a_in = np.asarray(ath_geom["levels_m"], dtype=np.float64) - 0.0070
    xs_hw, zs_hw, hb_hw, bk_a, tris_a, Awp_a, IL_a = prepare_hw_hull(ath_geom["stations_m"], zs_a_in, ath_geom["half_breadths_m"], L_a, h_brick=0.020, stride_x=1, stride_z=1)
    x_g0, y_g0, sig_g0, h_g0, nu_g0 = build_scaled_isotropic_grid(L_a, delta_over_L=0.02)
    sol0 = MetalSurfaceSteadySolver(lib, x_g0, y_g0, sig_g0, h_g0, nu_g0, bk_a, tris_a, U=1.0, use_surface_forces=True)
    sol0.eval_and_precond(np.zeros(sol0.NF), np.zeros(sol0.NF), do_forces=True, do_precond=False)
    V_a = float(sol0.last_hyd[6])
    S_a0 = float(sol0.last_hyd[7])
    LCB_a = float(-sol0.last_hyd[4] / max(sol0.last_hyd[2], 1e-12))
    sol0.close()
    k1_a = ittc78_form_factor_1pk(L_a, 0.836, 0.190, V_a, n_hulls=1)
    nu_20c = 1.004e-6
    rows_a = []
    print(f"  [R/V Athena 5365] M6 Surface+WLS Free 2-DOF Wet-to-Dry Transom + ITTC-78 (1+k={k1_a:.3f}, M={RHO_FW*V_a:.1f} kg):")
    for row in ath_2007["tables_4_5_6_8_measurements"]:
        fn = row["Fn"]
        U = row["V_model_m_s"]
        x_g, y_g, sig_g, h_g, nu_g = build_scaled_isotropic_grid(L_a, delta_over_L=0.02, fn=fn)
        upw = max(1.0, (fn / 0.45) ** 2)
        use_cr = 0 if fn >= 0.65 else 1
        q_dyn = 0.5 * RHO_FW * U * U * S_a0
        sol = MetalSurfaceSteadySolver(
            lib, x_g, y_g, sig_g, h_g, nu_g, bk_a, tris_a, U=U,
            xG0=(LCB_a, 0.0, 0.0), pivot=(LCB_a, 0.0, 0.0),
            upwind=upw, max_it=200, use_cross=use_cr, use_surface_forces=True,
        )
        res = solve_steady_active_set_anderson(
            sol, free_heave_pitch=True, mass=RHO_FW * V_a, A_wp=Awp_a, I_L=IL_a,
            transom_mode="auto",
            max_outer=4, maxiter_inner=40 if fn >= 0.75 else 35, mixing=0.45 if fn >= 0.65 else 0.50,
        )
        rw_n = -float(sol.last_surf_forces[0])
        rf_n = k1_a * ittc57_cf(U * L_a / nu_20c) * q_dyn
        rt_n = rw_n + rf_n
        cw_e3 = rw_n / q_dyn * 1e3
        r_efd = row.get("mean_kistler_total_N") or row.get("set1_kistler_total_N")
        trim_efd = row.get("trim_bow_up_deg")
        cw_wc = row.get("Cw_wavecut_trunc_corr_e3")
        trim_pred = -math.degrees(res["pitch"])
        sol.close()
        rows_a.append({"Fn": fn, "Cw_e3": cw_e3, "Cw_wavecut_efd_e3": cw_wc, "Rt_pred_N": rt_n, "Rt_efd_N": r_efd, "Rt_rel_err": (rt_n - r_efd) / r_efd if r_efd else None, "trim_pred_deg": trim_pred, "trim_efd_deg": trim_efd, "dry_frac": res["dry_frac"], "wall_s": res["wall_s"]})
        t_str = f"{trim_efd:+.2f}" if trim_efd is not None else "n/a"
        wc_str = f" (wc {cw_wc:.2f})" if cw_wc is not None else ""
        rt_str = f"vs EFD {r_efd:6.1f} N ({(rt_n-r_efd)/r_efd:+.1%})" if r_efd else "vs EFD n/a"
        print(f"    Fn={fn:.2f} (dry={res['dry_frac']:.2f}): Cw+tr={cw_e3:.3f}e-3{wc_str} | Rt={rt_n:6.1f} N {rt_str} | trim={trim_pred:+.2f}deg (EFD {t_str}) ({res['wall_s']:.1f}s)")
    results["athena_5365_2007"] = rows_a

    # 5f. DTMB 5415 Warship Hull (Olivieri et al. 2001 IIHR Report 421, Fn = 0.28 & 0.41)
    dt_meta = load_lit("literature_validation.json")["cad_hull_benchmarks"]["dtmb_5415"]
    L_dt = dt_meta["Lpp_m"]
    xs_dt, zs_dt, hb_dt = offset_table_from_brick("dtmb5415", n_x=185, n_z=49)
    _, _, _, bk_dt, tris_dt, Awp_dt, IL_dt = prepare_hw_hull(xs_dt, zs_dt, hb_dt, L_dt, h_brick=0.022, stride_x=4, stride_z=2)
    x_dt0, y_dt0, sig_dt0, h_dt0, nu_dt0 = build_scaled_isotropic_grid(L_dt, delta_over_L=0.02)
    sol_dt0 = MetalSurfaceSteadySolver(lib, x_dt0, y_dt0, sig_dt0, h_dt0, nu_dt0, bk_dt, tris_dt, U=1.0, use_surface_forces=True)
    sol_dt0.eval_and_precond(np.zeros(sol_dt0.NF), np.zeros(sol_dt0.NF), do_forces=True, do_precond=False)
    V_dt = float(sol_dt0.last_hyd[6])
    LCB_dt = float(-sol_dt0.last_hyd[4] / max(sol_dt0.last_hyd[2], 1e-12))
    sol_dt0.close()
    k1_dt = ittc78_form_factor_1pk(L_dt, dt_meta["Bwl_m"], dt_meta["T_m"], V_dt, n_hulls=1)
    rows_dt = []
    print(f"  [DTMB 5415] M6 Surface+WLS Free 2-DOF + ITTC-78 (1+k={k1_dt:.3f}, V={V_dt:.4f} vs {dt_meta['volume_m3']} m^3):")
    for pt in dt_meta["points"]:
        fn = pt["Fn"]
        U = fn * math.sqrt(G * L_dt)
        x_g, y_g, sig_g, h_g, nu_g = build_scaled_isotropic_grid(L_dt, delta_over_L=0.02, fn=fn)
        sol = MetalSurfaceSteadySolver(
            lib, x_g, y_g, sig_g, h_g, nu_g, bk_dt, tris_dt, U=U,
            xG0=(LCB_dt, 0.0, 0.0), pivot=(LCB_dt, 0.0, 0.0), use_surface_forces=True,
        )
        res = solve_steady_active_set_anderson(
            sol, free_heave_pitch=True, mass=RHO_FW * V_dt, A_wp=Awp_dt, I_L=IL_dt,
            transom_mode="auto", maxiter_inner=35, mixing=0.50,
        )
        q_s = 0.5 * RHO_FW * U * U * dt_meta["wetted_surface_m2"]
        cw_tr = (-float(sol.last_surf_forces[0]) / q_s) * 1e3
        cf_e3 = k1_dt * ittc57_cf(U * L_dt / nu_20c) * 1e3
        ct_pred = cw_tr + cf_e3
        ct_efd = pt["Ct_efd_e3"]
        sol.close()
        rows_dt.append({"Fn": fn, "Cw_tr_e3": cw_tr, "Ct_pred_e3": ct_pred, "Ct_efd_e3": ct_efd, "dry_frac": res["dry_frac"], "trim_pred_deg": -math.degrees(res["pitch"]), "wall_s": res["wall_s"]})
        print(f"    Fn={fn:.2f} (dry={res['dry_frac']:.2f}): Cw+tr={cw_tr:.2f} Ct={ct_pred:.2f} vs EFD {ct_efd:.2f} ({(ct_pred-ct_efd)/ct_efd:+.1%}) ({res['wall_s']:.1f}s)")
    results["dtmb5415"] = rows_dt

    # 5g. Southampton NPL 4b Catamaran Tunnel Series (Molland, Wellicome & Couser 1994 Report 71:
    #     s/L = 0.2, 0.3, 0.4, 0.5 x Fn = 0.30, 0.45, 0.50, 0.60, 0.80 = 20 EFD points)
    import bake_reference_bricks as brb
    r71 = load_lit("southampton_npl_r71.json")
    npl_recs = {(r["config"], round(r["Fn"], 2)): r for r in r71["records"] if r["model"] == "4b"}
    hull_npl_ref, info_npl = brb.hull_npl4b()
    L_npl = float(info_npl["L_m"])
    B_npl = L_npl / 9.0
    T_npl = B_npl / 2.0
    S_npl_cat_ref = 2.0 * float(r71["models"]["4b"]["area_m2"])
    _, _, _, bk_npl, tris_npl_demi, Awp_npl1, IL_npl1 = prepare_hw_hull(
        hull_npl_ref.xs, hull_npl_ref.zs, hull_npl_ref.hb, L_npl, h_brick=0.005, stride_x=1, stride_z=1,
    )
    Awp_npl_cat = 2.0 * Awp_npl1
    IL_npl_cat = 2.0 * IL_npl1
    nu_15c = 1.139e-6
    npl_cat_rows = []
    print(f"  [Southampton NPL 4b Catamaran Series] Zero-bake demihullOffset + tunnel WLS guard (L={L_npl}m, S_cat={S_npl_cat_ref:.3f}m^2):")
    for cfg_npl, s_over_L in [("s0.2", 0.2), ("s0.3", 0.3), ("s0.4", 0.4), ("s0.5", 0.5)]:
        y_demi_npl = 0.5 * s_over_L * L_npl
        tris_npl_cat = make_catamaran_tris(tris_npl_demi, y_demi_npl)
        x_n0, y_n0, sig_n0, h_n0, nu_n0 = build_catamaran_grid(L_npl, y_demi_npl, B_npl, delta_over_L=0.02)
        sol_n0 = MetalSurfaceSteadySolver(
            lib, x_n0, y_n0, sig_n0, h_n0, nu_n0, bk_npl, tris_npl_cat,
            U=1.0, use_surface_forces=True, demihull_offset=y_demi_npl,
        )
        sol_n0.eval_and_precond(np.zeros(sol_n0.NF), np.zeros(sol_n0.NF), do_forces=True, do_precond=False)
        V_npl_cat = float(sol_n0.last_hyd[6])
        LCB_npl = float(-sol_n0.last_hyd[4] / max(sol_n0.last_hyd[2], 1e-12))
        sol_n0.close()
        k1_npl_cat = ittc78_form_factor_1pk(L_npl, B_npl, T_npl, V_npl_cat, n_hulls=2, s_over_L=s_over_L)
        for fn in (0.30, 0.45, 0.50, 0.60, 0.80):
            U = fn * math.sqrt(G * L_npl)
            x_g, y_g, sig_g, h_g, nu_g = build_catamaran_grid(L_npl, y_demi_npl, B_npl, delta_over_L=0.02, fn=fn)
            upw = max(1.15 if s_over_L <= 0.25 else 1.0, (fn / 0.43) ** 2)
            use_cr = 0 if fn >= 0.65 else 1
            sol = MetalSurfaceSteadySolver(
                lib, x_g, y_g, sig_g, h_g, nu_g, bk_npl, tris_npl_cat, U=U,
                xG0=(LCB_npl, 0.0, 0.0), pivot=(LCB_npl, 0.0, 0.0),
                upwind=upw, max_it=200, use_cross=use_cr, use_surface_forces=True,
                demihull_offset=y_demi_npl,
            )
            res = solve_steady_active_set_anderson(
                sol, free_heave_pitch=True, mass=RHO_FW * V_npl_cat, A_wp=Awp_npl_cat, I_L=IL_npl_cat,
                transom_mode="auto", max_outer=4, maxiter_inner=40 if fn >= 0.75 else 35,
                mixing=0.45 if fn >= 0.65 else 0.50,
            )
            q_s = 0.5 * RHO_FW * U * U * S_npl_cat_ref
            cw_tr = (-float(sol.last_surf_forces[0]) / q_s) * 1e3
            cf_e3 = ittc57_cf(U * L_npl / nu_15c) * 1e3
            ct_pred = cw_tr + k1_npl_cat * cf_e3
            rec = npl_recs[(cfg_npl, fn)]
            ct_efd = float(rec["CT_e3"])
            sink_efd = float(rec["sinkage_pct_T"])
            tr_efd = float(rec["trim_deg"])
            sink_pred = (-res["z"] / T_npl) * 100.0
            tr_pred = -math.degrees(res["pitch"])
            n_wet, n_ok = int(sol.last_wls_stats[0]), int(sol.last_wls_stats[1])
            sol.close()
            rel_e = (ct_pred - ct_efd) / ct_efd
            npl_cat_rows.append({
                "config": cfg_npl, "s_over_L": s_over_L, "Fn": fn, "dry_frac": float(res["dry_frac"]),
                "Cw_tr_e3": cw_tr, "Ct_pred_e3": ct_pred, "Ct_efd_e3": ct_efd, "Ct_rel_err": rel_e,
                "sink_pct_T_pred": sink_pred, "sink_pct_T_efd": sink_efd,
                "trim_pred_deg": tr_pred, "trim_efd_deg": tr_efd,
                "wls_ok": n_ok, "wls_wet": n_wet,
                "rms": float(res["rms"]), "rms0": float(res["rms0"]),
                "converged": bool(res["converged"]), "wall_s": res["wall_s"],
            })
            print(
                f"    {cfg_npl} Fn={fn:.2f} (dry={res['dry_frac']:.2f}, WLS={n_ok}/{n_wet}, "
                f"rms={res['rms']:.1e}, conv={res['converged']}): "
                f"Ct={ct_pred:5.2f} vs EFD {ct_efd:5.2f} ({rel_e:+.1%}) | "
                f"sink/T={sink_pred:+5.2f}% (EFD {sink_efd:+5.2f}%) | trim={tr_pred:+5.2f}d (EFD {tr_efd:+5.2f}d) ({res['wall_s']:.1f}s)"
            )
    results["npl4b_catamaran"] = npl_cat_rows

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="hydro", help="comma-separated suites to run (active: hydro,hullwave; archived opt-in: kochin,rankine,wave_ib)")
    ap.add_argument("--backend", choices=["c", "metal"], default="c")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    VALID_SUITES = {"hydro", "kochin", "rankine", "wave_ib", "hullwave"}
    suites = [s.strip() for s in args.only.split(",") if s.strip()]
    unknown = [s for s in suites if s not in VALID_SUITES]
    if unknown:
        print(f"Unknown suite(s): {', '.join(unknown)}; valid: {', '.join(sorted(VALID_SUITES))}", file=sys.stderr)
        return 2
    lam_bin = find_lam_bin(ROOT)
    work_dir = user_work_dir("lit_suite")
    os.makedirs(work_dir, exist_ok=True)
    kcache = KernelCache(lam_bin, work_dir, build_metal=(args.backend == "metal"))
    rcache = RankineKernelCache(lam_bin, work_dir, build_metal=(args.backend == "metal"))

    out = {"backend": args.backend, "suites": {}}
    if "hydro" in suites:
        out["suites"]["hydro"] = run_hydro_suite(kcache, args.backend)
    if "kochin" in suites:
        out["suites"]["kochin"] = run_kochin_suite(kcache, args.backend)
    if "rankine" in suites:
        out["suites"]["rankine"] = run_rankine_suite(rcache, args.backend)
    if "wave_ib" in suites:
        out["suites"]["wave_ib"] = run_wave_ib_suite(lam_bin, work_dir, args.backend)
    if "hullwave" in suites:
        out["suites"]["hullwave"] = run_hullwave_suite(lam_bin, work_dir)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
