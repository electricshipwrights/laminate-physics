#!/usr/bin/env python3
"""
Bake two-level SDF bricks (format v2, `Chine/docs/sdf-brick-format.md`) of the reference vessels
that have validation data in `validation/`, and check each one.

Hulls (body frame: -X bow, +Y starboard, +Z up, z = 0 at the design waterline, metres):

  athena_5365          R/V Athena Model 5365 offsets (Jenkins 1984); x = 0 at the FP, transom aft.
  series64_5s          Series 64 Model 5s offsets (Wellicome et al. 1999); x = 0 at the FP.
  npl4b                Southampton NPL Model 4b (Molland et al. 1994, Report 71): the series'
                       normalised offsets at L = 1.6 m, L/B = 9, B/T = 2; x = 0 amidships.
  wigley_kajitani      Standard Wigley, L = 2.5 m, L/B = 10, B/T = 1.6 (Kajitani et al. 1983).
  wigley_thin_michell  Thin Wigley, L = 10 m, B/L = 0.02, T = 0.625 m (Michell 1898 benchmark).
  wigley_catamaran     Wigley demihull, L = 1.8 m (Insel & Molland 1992, model C2). One symmetric
                       demihull: set the catamaran spacing with the pose's `demihullOffset` (S/2).
  hummingbird          Hummingbird (NACRA F18) catamaran demihull, L = 5.488 m, T = 0.241 m
                       (Electric Shipwrights OpenFOAM v2512 benchmark); x = 0 at stem, spacing
                       S = 2.211 m via `demihullOffset` (S/2 = 1.1056 m).
  series60_cb060       Todd (1963) Series 60 Cb = 0.60 parent (DTMB 4210W, IIHR 3.048 m scale);
                       x = 0 at FP, z = 0 at design waterline.
  s175                 ITTC S-175 containership benchmark (1:50 model scale, Lpp = 3.50 m,
                       T = 0.190 m, 24-station ShipX MGF offsets); x = 0 at FP.
  fridsma_a            Fridsma (1969) Model A constant-deadrise (20 deg) planing hull (L = 1.143 m,
                       B = 0.2286 m, L/B = 5); x = 0 at bow stem, z = 0 at static WL (C_Delta = 0.608).

The offset-table hulls include their tabulated freeboard. The Wigley formula only defines the hull
below the waterline, so above it the waterline section is extended wall-sided to a freeboard of
`WIGLEY_FREEBOARD_OVER_T * T` (an assumption: the reference data are all for the wetted hull).

Usage:
  python3 scripts/bake_reference_bricks.py                       # bake + check all hulls
  python3 scripts/bake_reference_bricks.py --only athena_5365,npl4b --spacing-scale 2
  python3 scripts/bake_reference_bricks.py --check-only          # re-check existing files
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

from hull_sdf_baker import (  # noqa: E402
    OffsetHull,
    bake_two_level_brick,
    fine_slot_vec,
    sample_two_level_phi_vec,
    write_two_level_brick_laminate,
)
from sdf_brick_py import read_two_level_brick_laminate  # noqa: E402

LIT = os.path.join(ROOT, "validation", "literature")
OUT_DIR = os.path.join(ROOT, "validation", "bricks")
WIGLEY_FREEBOARD_OVER_T = 1.0
COARSE_FACTOR = 2  # Chine defaults to 4; 2 keeps the far field within ~5% next to these hulls' sharp edges


def _load(name):
    with open(os.path.join(LIT, name), encoding="utf-8") as f:
        return json.load(f)


def _wigley(L, B, T, n_st=161, n_lv_below=41, n_lv_above=11):
    F = WIGLEY_FREEBOARD_OVER_T * T
    xs = np.linspace(-0.5 * L, 0.5 * L, n_st)
    zs = np.concatenate([np.linspace(-T, 0.0, n_lv_below), np.linspace(0.0, F, n_lv_above)[1:]])
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    hb = 0.5 * B * (1.0 - (2.0 * X / L) ** 2) * np.where(Z < 0.0, 1.0 - (Z / T) ** 2, 1.0)
    return OffsetHull(xs, zs, hb), {
        "L_m": L, "B_m": B, "T_m": T, "freeboard_m": F,
        "volume_ref_m3": 4.0 / 9.0 * L * B * T,
        "volume_ref_source": "analytic Wigley volume (4/9) L B T",
        "origin": "amidships, centreplane, design waterline",
        "note": f"wall-sided above the waterline to z = {WIGLEY_FREEBOARD_OVER_T:g} T (assumed)",
    }


def hull_athena():
    d = _load("athena_5365.json")
    hull = OffsetHull(d["stations_m"], d["levels_m"], d["half_breadths_m"])
    return hull, {
        "citation": d["citation"], "L_m": d["Lpp_m"], "B_m": d["Bmax_m"], "T_m": d["H_m"],
        "origin": "FP (x = 0, bow), centreplane, design waterline; transom at x = Lpp",
    }


def hull_series64():
    d = _load("series64_5s.json")
    hull = OffsetHull(d["stations_m"], d["levels_m"], d["half_breadths_m"])
    return hull, {
        "citation": d["citation"], "L_m": d["L_m"], "B_m": d["B_m"], "T_m": d["T_m"],
        "volume_ref_m3": d["Cb"] * d["L_m"] * d["B_m"] * d["T_m"],
        "volume_ref_source": f"Cb L B T with published Cb = {d['Cb']}",
        "origin": "FP (x = 0, bow), centreplane, design waterline",
    }


def hull_npl4b():
    d = _load("southampton_npl_r71.json")
    L = d["L_m"]
    m = d["models"]["4b"]
    B = L / m["LB"]
    T = B / m["BT"]
    xs = [-0.5 * L + s * L for s in d["x_over_L"]]
    zs = [-T + s * T for s in d["z_over_T"]]
    hb = [[0.5 * B * v for v in row] for row in d["half_breadth_over_half_beam"]]
    return OffsetHull(xs, zs, hb), {
        "citation": d["citation"], "L_m": L, "B_m": B, "T_m": T,
        "volume_ref_m3": d["Cb"] * L * B * T,
        "volume_ref_source": f"Cb L B T with the series' published Cb = {d['Cb']}",
        "origin": "amidships, centreplane, design waterline (as validation/meshes/npl4b_catamaran.json)",
    }


def hull_wigley_kajitani():
    hull, info = _wigley(2.5, 0.25, 0.15625)
    info["citation"] = "Kajitani et al. (1983), 17th ITTC cooperative experiment, Wigley parabolic model"
    return hull, info


def hull_wigley_thin():
    hull, info = _wigley(10.0, 0.20, 0.625)
    info["citation"] = "Michell (1898); Wigley parabolic hull B/L = 0.02"
    return hull, info


def hull_wigley_catamaran():
    hull, info = _wigley(1.8, 0.18, 0.1125)
    info["citation"] = "Insel & Molland (1992), Trans. RINA 134, Wigley catamaran model C2 (one demihull)"
    info["note"] += "; catamaran spacing via the pose's demihullOffset = S/2"
    return hull, info


def hull_hummingbird():
    d = _load("hummingbird_openfoam.json")
    hull = OffsetHull(d["stations_m"], d["levels_m"], d["half_breadths_m"])
    p = d["particulars"]
    return hull, {
        "citation": d["citation"],
        "L_m": d["L_m"],
        "B_m": d["B_demihull_wl_m"],
        "T_m": d["T_m"],
        "spacing_m": d["spacing_m"],
        "volume_ref_m3": p["volume_demihull_m3"],
        "volume_ref_source": "STEP CAD demihull displacement (0.5072 m^3 full boat = 519.9 kg at rho=1025)",
        "origin": "stem (x = 0, bow), demihull centreplane, design waterline; catamaran spacing via demihullOffset = S/2 = 1.105568 m",
    }


def hull_series60_cb060():
    d = _load("series60_cb060.json")
    hull = OffsetHull(d["stations_m"], d["levels_m"], d["half_breadths_m"])
    p = d["particulars_cb060_iihr_scale"]
    return hull, {
        "citation": d["citation"],
        "L_m": p["Lpp_m"],
        "B_m": p["B_m"],
        "T_m": p["T_m"],
        "volume_ref_m3": p["Cb_published"] * p["Lpp_m"] * p["B_m"] * p["T_m"],
        "volume_ref_source": "Todd (1963) DTMB Report 1712 Series 60 Cb=0.60 parent at IIHR 3.048 m scale",
        "origin": "FP (x = 0, bow), centreplane, design waterline",
    }


def hull_s175():
    d = _load("s175_container_ship.json")
    scale = 1.0 / 50.0
    xs = [x * scale for x in d["stations_m"]]
    zs = [z * scale for z in d["levels_m"]]
    hb = [[y * scale for y in row] for row in d["half_breadths_m"]]
    p = d["particulars"]
    hull = OffsetHull(xs, zs, hb)
    return hull, {
        "citation": d["citation"],
        "L_m": p["Lpp_m"] * scale,
        "B_m": p["B_m"] * scale,
        "T_m": p["T_m"] * scale,
        "volume_ref_m3": p["volume_capytaine_m3"] * (scale ** 3),
        "volume_ref_source": "ITTC S-175 ShipX MGF displacement scaled 1:50 (Lpp = 3.50 m)",
        "origin": "FP (x = 0, bow), centreplane, design waterline",
    }


def hull_fridsma_a():
    d = _load("fridsma_planing_series.json")
    pa = d["parent_model_A_offsets_Lb5_beta20"]
    # Static draft at zero trim for Model A (Config A: C_Delta = 0.608, b = 0.2286 m -> V = 0.608*b^3 = 0.007263 m^3, 16.01 lb = 7.26 kg)
    z_wl = 0.052109
    zs = [z - z_wl for z in pa["levels_m"]]
    hull = OffsetHull(pa["stations_m"], zs, pa["half_breadths_m"])
    return hull, {
        "citation": d["citation"],
        "L_m": pa["L_m"],
        "B_m": pa["B_m"],
        "T_m": z_wl,
        "volume_ref_m3": 0.00726258,
        "volume_ref_source": "Fridsma (1969) Table 1 Config A (C_Delta = 0.608, b = 9 in -> Delta = 16.01 lb = 7.26 kg freshwater)",
        "origin": "bow stem (x = 0), centreplane, static zero-trim waterline (keel at z = -0.052109 m)",
    }


def _build_glasgow_swath(model_key):
    d = _load("glasgow_swath_chun1988.json")
    m = d["models"][model_key]
    Lb = float(m["Lb_m"])
    R = 0.5 * float(m["D_ib_m"])
    T = float(m["baseline_T_m"])
    l_be = float(m["l_be_m"])
    l_br = float(m["l_br_m"])
    z_cl = -(T - R)  # -0.1338 m
    z_top = z_cl + float(m.get("strut_top_above_hull_cl_m", 0.3644))
    struts = m.get("struts") or m["struts_baseline_Lb1p51"]

    # Dense station & waterline grid resolving ellipsoidal nose, circular hull, and parabolic struts
    xs = np.linspace(0.0, Lb, 303)
    zs_hull = np.linspace(-T, -T + 2.0 * R, 45)
    zs_strut = np.linspace(-T + 2.0 * R, z_top, 45)[1:]
    zs = np.concatenate([zs_hull, zs_strut])
    hb = np.zeros((xs.size, zs.size), dtype=np.float64)

    for ix, x in enumerate(xs):
        # Lower circular hull radius r(x)
        if x < l_be:
            u = 1.0 - x / l_be
            rx = R * math.sqrt(max(0.0, 1.0 - u * u))
        elif x <= Lb - l_br:
            rx = R
        else:
            u = max(0.0, (Lb - x) / l_br)
            rx = R * (1.0 - (1.0 - u) ** 2)

        # Strut half-thickness y_s(x)
        ys = 0.0
        for st in struts:
            x_le, x_te = float(st["x_le_m"]), float(st["x_te_m"])
            if x_le <= x <= x_te:
                half_t = 0.5 * float(st["t_m_m"])
                l_se, l_sr = float(st["l_se_m"]), float(st["l_sr_m"])
                xi = x - x_le
                zeta = x_te - x
                if xi < l_se:
                    ys = max(ys, half_t * (1.0 - (1.0 - xi / l_se) ** 2))
                elif zeta < l_sr:
                    ys = max(ys, half_t * (1.0 - (1.0 - zeta / l_sr) ** 2))
                else:
                    ys = max(ys, half_t)

        for iz, z in enumerate(zs):
            dz = z - z_cl
            yh = math.sqrt(max(0.0, rx * rx - dz * dz)) if abs(dz) < rx else 0.0
            yst = ys if z >= z_cl else 0.0
            hb[ix, iz] = max(yh, yst)

    hull = OffsetHull(xs, zs, hb)
    return hull, {
        "citation": d["citation"],
        "L_m": Lb,
        "B_m": 2.0 * R,
        "T_m": T,
        "spacing_m": 0.575,
        "volume_ref_m3": float(m["baseline_Vol_demi_m3"]),
        "volume_ref_source": f"Chun (1988) Glasgow {model_key} demihull displacement at T = 2.0*Dib = 0.1784 m",
        "origin": "lower-hull nose (x = 0, bow), demihull centreplane, design waterline z = 0; twin-hull spacing via demihullOffset = b",
    }


def hull_glasgow_swath3():
    return _build_glasgow_swath("SWATH3")


def hull_glasgow_swath1():
    return _build_glasgow_swath("SWATH1")


def hull_dtmb_series62_4667():
    d = _load("dtmb_series62_4667.json")
    off = d["scaled_4667_1_offsets_m"]
    p = d["model_4667_1_particulars"]["scaled_newcastle_model"]
    Lp = float(p["Lp_m"])
    st_x = np.array(off["station_numbers"], dtype=np.float64) * (Lp / 10.0)
    z_keel = np.array(off["heights_above_baseline"]["keel"], dtype=np.float64)
    z_chine = np.array(off["heights_above_baseline"]["chine"], dtype=np.float64)
    z_sheer = np.array(off["heights_above_baseline"]["sheer"], dtype=np.float64)
    y_chine = np.array(off["half_breadths"]["chine"], dtype=np.float64)
    y_sheer = np.array(off["half_breadths"]["sheer"], dtype=np.float64)
    wl_defs = [("WL2", 0.02), ("WL4", 0.04), ("WL6", 0.06), ("WL8", 0.08), ("WL10", 0.10), ("WL12", 0.12)]

    # Build piecewise-linear half-breadth at each station from keel -> chine -> waterlines -> sheer
    zs_raw = np.linspace(0.0, float(z_sheer.max()), 91)
    hb_st = np.zeros((st_x.size, zs_raw.size), dtype=np.float64)
    for i in range(st_x.size):
        pts_z = [z_keel[i]]
        pts_y = [0.0]
        if z_chine[i] > z_keel[i] + 1e-6 or y_chine[i] > 1e-6:
            pts_z.append(z_chine[i])
            pts_y.append(y_chine[i])
        for wname, wz in wl_defs:
            wy = off["half_breadths"][wname][i]
            if wy is not None and wz > z_keel[i] + 1e-4 and wz < z_sheer[i] - 1e-4:
                pts_z.append(wz)
                pts_y.append(float(wy))
        pts_z.append(z_sheer[i])
        pts_y.append(y_sheer[i])
        order = np.argsort(pts_z)
        pz = np.array(pts_z)[order]
        py = np.array(pts_y)[order]
        for iz, z in enumerate(zs_raw):
            if z < z_keel[i] or z > z_sheer[i]:
                hb_st[i, iz] = 0.0
            else:
                hb_st[i, iz] = float(np.interp(z, pz, py))

    # Resample stations densely along x
    xs = np.linspace(0.0, Lp, 103)
    hb = np.zeros((xs.size, zs_raw.size), dtype=np.float64)
    for iz in range(zs_raw.size):
        hb[:, iz] = np.interp(xs, st_x, hb_st[:, iz])

    # Find exact static zero-trim waterline z_wl for V = 0.00600 m^3 (6.0 kg)
    tmp_hull = OffsetHull(xs, zs_raw, hb)
    lo_z, hi_z = 0.01, 0.08
    for _ in range(24):
        mid = 0.5 * (lo_z + hi_z)
        if tmp_hull.volume_below(mid) < float(p["volume_m3"]):
            lo_z = mid
        else:
            hi_z = mid
    z_wl = 0.5 * (lo_z + hi_z)
    hull = OffsetHull(xs, zs_raw - z_wl, hb)
    return hull, {
        "citation": d["citation"],
        "L_m": Lp,
        "B_m": float(p["Bpx_m"]),
        "T_m": z_wl,
        "volume_ref_m3": float(p["volume_m3"]),
        "volume_ref_source": "DTMB Series 62 Model 4667-1 scaled Newcastle tank displacement (6.0 kg = 0.006 m^3)",
        "origin": f"Station 0 bow (x = 0), centreplane, static zero-trim waterline (keel at z = -{z_wl:.5f} m)",
    }


# name -> (builder, default fine spacing h in metres)
HULLS = {
    "athena_5365": (hull_athena, 0.010),
    "series64_5s": (hull_series64, 0.004),
    "npl4b": (hull_npl4b, 0.005),
    "wigley_kajitani": (hull_wigley_kajitani, 0.008),
    "wigley_thin_michell": (hull_wigley_thin, 0.010),
    "wigley_catamaran": (hull_wigley_catamaran, 0.005),
    "hummingbird": (hull_hummingbird, 0.008),
    "series60_cb060": (hull_series60_cb060, 0.008),
    "s175": (hull_s175, 0.008),
    "fridsma_a": (hull_fridsma_a, 0.004),
    "glasgow_swath3": (hull_glasgow_swath3, 0.004),
    "glasgow_swath1": (hull_glasgow_swath1, 0.004),
    "dtmb_series62_4667": (hull_dtmb_series62_4667, 0.004),
}


# =============================================================================
# Checks & explicit quality gates (REVIEW P3: Baked brick accuracy)
# =============================================================================

# Quadratic B-spline interpolation rounds sharp 90-deg edges (transom, stem, keel) by ~0.35h-0.45h
# locally while staying O(h^2)-accurate (p50 <= 0.01h) across smooth hull surfaces.
GATE_IN_BAND_P50_OVER_H = 0.02
GATE_IN_BAND_P99_OVER_H = 0.30
GATE_IN_BAND_MAX_OVER_H = 0.50
GATE_OUTSIDE_FAR_REL_MAX = 0.10
GATE_VOLUME_REL_MAX = 0.02


def _near_surface_points(hull, n, spread, rng):
    """Random points within `spread` of random boundary triangles (area-weighted)."""
    T = hull.tris
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    k = rng.choice(T.shape[0], size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    bary = np.stack([1 - s, s * (1 - r2), s * r2], axis=1)
    pts = np.einsum("ki,kij->kj", bary, T[k])
    return pts + rng.uniform(-spread, spread, size=(n, 3))


def check_brick(
    name,
    hull,
    info,
    base,
    n_pts=20000,
    seed=0,
    max_band_p50_over_h=GATE_IN_BAND_P50_OVER_H,
    max_band_p99_over_h=GATE_IN_BAND_P99_OVER_H,
    max_band_max_over_h=GATE_IN_BAND_MAX_OVER_H,
    max_outside_far_rel=GATE_OUTSIDE_FAR_REL_MAX,
    max_vol_rel=GATE_VOLUME_REL_MAX,
):
    rng = np.random.default_rng(seed)
    br = read_two_level_brick_laminate(base)
    h = br["fine_spacing"][0]
    band = br["band"]
    lo = np.array(br["fine_origin"])
    hi = lo + (np.array(br["fine_dims"]) - 1) * h
    c_lo = np.array(br["coarse_origin"])
    c_hi = c_lo + (np.array(br["coarse_dims"]) - 1) * np.array(br["coarse_spacing"])
    results = {}
    failures = []

    # Points: near the surface (in and just beyond the band), uniform in the fine box, and
    # uniform in the coarse box (which reaches beyond the fine box).
    P = np.concatenate([
        _near_surface_points(hull, n_pts, 2.0 * band, rng),
        rng.uniform(lo, hi, size=(n_pts, 3)),
        rng.uniform(c_lo, c_hi, size=(n_pts, 3)),
    ])
    P[:, 1] = np.abs(P[:, 1])
    phi_x = hull.signed_distance(P)
    phi_b = sample_two_level_phi_vec(br, P, use_f32=True)
    slot = fine_slot_vec(br, P)
    a = np.abs(phi_x)

    in_band = a < band
    miss = int((in_band & (slot < 0)).sum())
    results["in_band_points"] = int(in_band.sum())
    results["in_band_not_in_stored_block"] = miss
    if results["in_band_points"] == 0:
        failures.append("in_band_points == 0")
    if miss != 0:
        failures.append(f"in_band_not_in_stored_block={miss} > 0")
    err_band = np.abs(phi_b - phi_x)[in_band]
    if err_band.size > 0:
        results["in_band_abs_err_p50_over_h"] = float(np.percentile(err_band, 50) / h)
        results["in_band_abs_err_p99_over_h"] = float(np.percentile(err_band, 99) / h)
        results["in_band_abs_err_max_over_h"] = float(err_band.max() / h)
    else:
        results["in_band_abs_err_p50_over_h"] = float("inf")
        results["in_band_abs_err_p99_over_h"] = float("inf")
        results["in_band_abs_err_max_over_h"] = float("inf")
    if results["in_band_abs_err_p50_over_h"] > max_band_p50_over_h:
        failures.append(
            f"in_band_abs_err_p50_over_h={results['in_band_abs_err_p50_over_h']:.4f} > {max_band_p50_over_h}"
        )
    if results["in_band_abs_err_p99_over_h"] > max_band_p99_over_h:
        failures.append(
            f"in_band_abs_err_p99_over_h={results['in_band_abs_err_p99_over_h']:.4f} > {max_band_p99_over_h}"
        )
    if results["in_band_abs_err_max_over_h"] > max_band_max_over_h:
        failures.append(
            f"in_band_abs_err_max_over_h={results['in_band_abs_err_max_over_h']:.4f} > {max_band_max_over_h}"
        )

    far = a > h
    wrong_sign = int((far & (np.sign(phi_b) != np.sign(phi_x))).sum())
    results["sign_wrong_beyond_h"] = wrong_sign
    if wrong_sign != 0:
        failures.append(f"sign_wrong_beyond_h={wrong_sign} > 0")

    out_far = (phi_x > band)
    rel = np.abs(phi_b - phi_x)[out_far] / phi_x[out_far]
    results["outside_beyond_band_rel_err_max"] = float(rel.max()) if rel.size else 0.0
    if results["outside_beyond_band_rel_err_max"] > max_outside_far_rel:
        failures.append(
            f"outside_beyond_band_rel_err_max={results['outside_beyond_band_rel_err_max']:.4f} > {max_outside_far_rel}"
        )
    # Deep interior: not part of the format contract (which bounds the outside only); reported.
    in_far = (phi_x < -band)
    rel_in = np.abs(phi_b - phi_x)[in_far] / -phi_x[in_far]
    results["inside_beyond_band_rel_err_max"] = float(rel_in.max()) if rel_in.size else 0.0

    # Displacement below the waterline: brick (phi < 0 at cell midpoints, cells about h/2 with
    # edges on the box faces and on z = 0) vs the table's own piecewise-linear volume and, where
    # published, the reference volume.
    (x0, _, z0), (x1, y1, _) = hull.box
    edges = [(x0, x1), (0.0, y1 + h), (z0, 0.0)]
    mids, cell = [], 1.0
    for a, b in edges:
        nc = max(1, int(round((b - a) / (0.5 * h))))
        gc = (b - a) / nc
        mids.append(a + (np.arange(nc) + 0.5) * gc)
        cell *= gc
    xm, ym, zm = mids
    vol = 0.0
    for xi in range(0, xm.size, 64):
        X, Y, Z = np.meshgrid(xm[xi : xi + 64], ym, zm, indexing="ij")
        Q = np.stack([X, Y, Z], -1).reshape(-1, 3)
        vol += float((sample_two_level_phi_vec(br, Q) < 0).sum()) * cell
    vol *= 2.0
    v_pl = hull.volume_below(0.0)
    results["volume_brick_m3"] = vol
    results["volume_table_m3"] = v_pl
    results["volume_brick_vs_table_rel"] = vol / v_pl - 1.0
    if "volume_ref_m3" in info:
        results["volume_table_vs_ref_rel"] = v_pl / info["volume_ref_m3"] - 1.0
    if abs(results["volume_brick_vs_table_rel"]) > max_vol_rel:
        failures.append(
            f"|volume_brick_vs_table_rel|={abs(results['volume_brick_vs_table_rel']):.4f} > {max_vol_rel}"
        )

    results["gates"] = {
        "in_band_abs_err_p50_over_h_max": max_band_p50_over_h,
        "in_band_abs_err_p99_over_h_max": max_band_p99_over_h,
        "in_band_abs_err_max_over_h_max": max_band_max_over_h,
        "outside_beyond_band_rel_err_max": max_outside_far_rel,
        "volume_brick_vs_table_rel_max": max_vol_rel,
    }
    results["failures"] = failures
    results["ok"] = len(failures) == 0
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="comma-separated hull names (default: all)")
    ap.add_argument("--out", default=OUT_DIR, help="output directory (default: validation/bricks)")
    ap.add_argument("--spacing-scale", type=float, default=1.0, help="multiply every default fine spacing")
    ap.add_argument("--coarse-factor", type=int, default=COARSE_FACTOR, help=f"coarse spacing / fine spacing (default {COARSE_FACTOR})")
    ap.add_argument("--check-only", action="store_true", help="re-check existing files without baking")
    ap.add_argument("--no-check", action="store_true", help="bake without running the checks")
    args = ap.parse_args()

    names = [s for s in args.only.split(",") if s] or list(HULLS)
    unknown = [s for s in names if s not in HULLS]
    if unknown:
        print(f"unknown hull(s): {', '.join(unknown)}; choose from {', '.join(HULLS)}")
        return 2

    all_ok = True
    for name in names:
        build, h0 = HULLS[name]
        hull, info = build()
        h = h0 * args.spacing_scale
        base = os.path.join(args.out, name)
        if not args.check_only:
            t0 = time.time()
            br = bake_two_level_brick(hull, h, coarse_factor=args.coarse_factor)
            extra = {"reference": {"name": name, "triangles": int(hull.tris.shape[0]), **info},
                     "epsSdf": br["eps_sdf"]}
            meta = write_two_level_brick_laminate(br, base, extra=extra)
            sizes = sum(os.path.getsize(f"{base}{ext}") for ext in (".json", ".blocks.bin", ".pool.bin", ".coarse.bin"))
            print(f"[{name}] h = {h * 1000:.1f} mm  fine {tuple(meta['dims'])}  coarse {tuple(meta['coarse']['dims'])}  "
                  f"blocks {meta['activeBlockCount']}/{int(np.prod(meta['blockDims']))}  "
                  f"{sizes / 1e6:.1f} MB  ({time.time() - t0:.1f} s)")
        if not args.no_check:
            res = check_brick(name, hull, info, base)
            all_ok &= res["ok"]
            vr = f"  table vs ref {res['volume_table_vs_ref_rel'] * 100:+.2f}%" if "volume_table_vs_ref_rel" in res else ""
            print(f"[{name}] {'PASS' if res['ok'] else 'FAIL'}  "
                  f"band misses {res['in_band_not_in_stored_block']}/{res['in_band_points']}  "
                  f"sign errors {res['sign_wrong_beyond_h']}  "
                  f"band |err|/h p50 {res['in_band_abs_err_p50_over_h']:.3f} p99 {res['in_band_abs_err_p99_over_h']:.3f} "
                  f"max {res['in_band_abs_err_max_over_h']:.3f}  "
                  f"far rel max out {res['outside_beyond_band_rel_err_max'] * 100:.2f}% "
                  f"in {res['inside_beyond_band_rel_err_max'] * 100:.2f}%  "
                  f"vol brick vs table {res['volume_brick_vs_table_rel'] * 100:+.2f}%{vr}")
            if res["failures"]:
                print(f"[{name}]   GATE FAILURES: {', '.join(res['failures'])}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
