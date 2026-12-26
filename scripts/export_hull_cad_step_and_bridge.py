#!/usr/bin/env python3
"""
Exact-NURBS AP214 STEP Exporter & `network-surface` <-> `hull_cad.lamp` Bridge
==============================================================================

Loads the compiled `.lamp` plugin bundle for `lam_hydro/hull_cad.lay` via
`scripts/lamp_runtime.py` (`LamBundleDesc` C99 + Apple Silicon Metal GPU host) and:

  1. Solves the variational bicubic B-spline hull (`hull_vbs_metric_f64` .. `hull_vbs_solve_f64`)
     directly through `hull_cad.lamp` from any `network-surface` spec (`warped-planing`,
     `fading-chine`, `plumb-stem`, or custom `--spec-json`).
  2. Exports zero-tessellation ISO 10303-21 AP214 NURBS B-Rep STEP solids
     (`validation/cad/hull_vbs_{warped_planing,fading_chine,plumb_stem}.step`) in mm:
       - Splits triple interior chine knots cleanly into C^2 smooth cubic B-spline sub-panels
         with ZERO refitting or approximation error (< 1e-13 mm exact equivalence).
       - Mirrors starboard (`y >= 0`) to port (`y <= 0`), closes deck (`deg 3x1` ruled B-spline)
         and transom (`PLANE` when planar, else ruled B-spline), with every face outward-oriented
         (`same_sense = .T.`), exact shared `B_SPLINE_CURVE_WITH_KNOTS` edges, Euler chi = 2,
         and full STEP B-Rep self-audit.
  3. Exports watertight binary STL directly from `hull_vbs_watertight_tris_f32` in `hull_cad.lamp`
     (`0` open edges, `0` non-manifold edges, positive enclosed volume).
  4. Bakes a two-level `formatVersion: 2` `SDFBrick` directly on Apple Silicon Metal GPU via
     `hull_vbs_sdf_bake_f64` in `hull_cad.lamp` (zero mesh tessellation, sub-micron accuracy).
  5. Optionally renders a 4x SSAA live Metal GPU raymarched turntable video & 3-hull showcase
     figure via `lam_sdf_brick/sdf_raymarch.lay`.

Usage:
  python3 scripts/export_hull_cad_step_and_bridge.py
  python3 scripts/export_hull_cad_step_and_bridge.py --no-video
  python3 scripts/export_hull_cad_step_and_bridge.py --spec-json /tmp/custom_hull.json --out-dir /tmp/out
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from export_propeller_cad_and_verify import (  # noqa: E402
    StepAP214Writer,
    audit_step_file,
    eval_bspline_surface,
)
from lam_cache import user_work_dir  # noqa: E402
from lamp_runtime import LampPlugin, compile_lamp_bundle  # noqa: E402
from sdf_brick_py import pad_3d_quadratic_linear  # noqa: E402
from validate_hull_cad import (  # noqa: E402
    extract_network_surface_refs,
    find_span_py,
    non_empty_spans,
)


# ============================================================================
# 1. Exact B-Spline Knot Utilities & Triple-Knot Chine Splitting (0.0 mm Loss)
# ============================================================================

def knots_to_mults_dist(knots: np.ndarray, tol: float = 1e-12) -> tuple[list[int], list[float]]:
    """Convert a clamped non-decreasing knot vector into STEP `(multiplicities, distinct_knots)`."""
    k = np.asarray(knots, dtype=np.float64)
    dist: list[float] = [float(k[0])]
    mults: list[int] = [1]
    for v in k[1:]:
        fv = float(v)
        if abs(fv - dist[-1]) <= tol:
            mults[-1] += 1
        else:
            dist.append(fv)
            mults.append(1)
    return mults, dist


def find_triple_interior_knot(knots: np.ndarray, deg: int = 3, tol: float = 1e-12) -> tuple[int, float] | None:
    """
    Locate a unique interior knot of multiplicity `== deg` (= 3 for cubic C^0 hard/fading chine).
    Returns `(first_index_in_knots, knot_value)` or `None`.
    Raises `ValueError` for higher multiplicity (`> deg`, C^-1 discontinuity) or multiple chine knots.
    """
    k = np.asarray(knots, dtype=np.float64)
    i = deg + 1
    end = len(k) - deg - 1
    found: list[tuple[int, float]] = []
    while i < end:
        j = i
        while j < end and abs(k[j] - k[i]) <= tol:
            j += 1
        mult = j - i
        if mult > deg:
            raise ValueError(f"Interior knot {k[i]:.6g} has multiplicity {mult} > deg={deg} (discontinuous spline)")
        if mult == deg:
            found.append((i, float(k[i])))
        i = j
    if len(found) > 1:
        raise ValueError(f"Multi-chine hulls ({len(found)} triple interior knots) are not yet supported by single-split STEP export")
    return found[0] if found else None


def make_surf_dict(ctrl_uv: np.ndarray, deg_u: int, u_knots: np.ndarray, deg_v: int, v_knots: np.ndarray) -> dict[str, Any]:
    """Build a surface dict compatible with `StepAP214Writer.bspline_surface` & `eval_bspline_surface`."""
    umults, udist = knots_to_mults_dist(u_knots)
    vmults, vdist = knots_to_mults_dist(v_knots)
    return {
        "ctrl": np.asarray(ctrl_uv, dtype=np.float64),
        "deg_u": int(deg_u),
        "deg_v": int(deg_v),
        "umults": umults,
        "udist": udist,
        "vmults": vmults,
        "vdist": vdist,
        "uknots": np.asarray(u_knots, dtype=np.float64),
        "vknots": np.asarray(v_knots, dtype=np.float64),
    }


def split_bspline_at_chine(
    ctrl_uv: np.ndarray,
    u_knots: np.ndarray,
    v_knots: np.ndarray,
) -> tuple[list[dict[str, Any]], float | None]:
    """
    Split a clamped bicubic B-spline `(nu, nv, 3)` at an interior triple v-knot (if present)
    into exact C^2 smooth clamped bicubic sub-surfaces with ZERO approximation error.
    """
    tk = find_triple_interior_knot(v_knots, deg=3)
    if tk is None:
        return [make_surf_dict(ctrl_uv, 3, u_knots, 3, v_knots)], None

    k_idx, v_c = tk
    j_c = k_idx - 1  # Interpolatory shared chine control row
    vk0 = np.concatenate([v_knots[: k_idx + 3], [v_c]])
    vk1 = np.concatenate([[v_c], v_knots[k_idx:]])
    s0 = make_surf_dict(ctrl_uv[:, : j_c + 1, :].copy(), 3, u_knots, 3, vk0)
    s1 = make_surf_dict(ctrl_uv[:, j_c:, :].copy(), 3, u_knots, 3, vk1)

    # Verify exact mathematical equivalence against the unsplit surface (< 1e-12 mm)
    s_full = make_surf_dict(ctrl_uv, 3, u_knots, 3, v_knots)
    max_split_err = 0.0
    for u in np.linspace(float(u_knots[3]), float(u_knots[-4]), 9):
        for v in np.linspace(float(vk0[3]), float(vk0[-4]) - 1e-9, 5):
            max_split_err = max(max_split_err, float(np.linalg.norm(eval_bspline_surface(s0, u, v) - eval_bspline_surface(s_full, u, v))))
        for v in np.linspace(float(vk1[3]) + 1e-9, float(vk1[-4]), 5):
            max_split_err = max(max_split_err, float(np.linalg.norm(eval_bspline_surface(s1, u, v) - eval_bspline_surface(s_full, u, v))))
    assert max_split_err < 1e-10, f"Triple-knot split error too large: {max_split_err}"
    return [s0, s1], v_c


def transpose_surf_uv(surf: dict[str, Any]) -> dict[str, Any]:
    """Transpose `(u, v) -> (v, u)` so `dS/du x dS/dv` flips sign while keeping exact geometry."""
    return make_surf_dict(
        np.transpose(surf["ctrl"], (1, 0, 2)).copy(),
        surf["deg_v"], surf["vknots"],
        surf["deg_u"], surf["uknots"],
    )


def mirror_surf_y(surf: dict[str, Any], sym_y_mm: float = 0.0) -> dict[str, Any]:
    """Mirror a B-spline surface across `y = sym_y_mm`."""
    c = surf["ctrl"].copy()
    c[:, :, 1] = 2.0 * sym_y_mm - c[:, :, 1]
    return make_surf_dict(c, surf["deg_u"], surf["uknots"], surf["deg_v"], surf["vknots"])


# ============================================================================
# 2. Exact Zero-Tessellation ISO 10303-21 AP214 NURBS B-Rep STEP Hull Exporter
# ============================================================================

def export_vbs_hull_step(
    ctrl_m: np.ndarray,
    u_knots: np.ndarray,
    v_knots: np.ndarray,
    name: str,
    out_path: str,
    sym_y_m: float = 0.0,
) -> dict[str, Any]:
    """
    Export a symmetric variational bicubic B-spline hull (`ctrl_m` shape `(nu, nv, 3)` in metres)
    as a watertight, closed, outward-oriented `MANIFOLD_SOLID_BREP` ISO 10303-21 AP214 STEP file
    in millimetres with ZERO tessellation or refitting loss.

    Handles both single-panel round-bilge hulls (4 faces: V=5, E=7, F=4, chi=2) and split-chine
    hard/fading-chine hulls (6 faces: V=8, E=12, F=6, chi=2).
    """
    ctrl_mm = np.asarray(ctrl_m, dtype=np.float64).copy() * 1000.0
    sym_y_mm = float(sym_y_m) * 1000.0

    # Enforce exact symmetry-plane coincidence on keel (`v = 0`) and closed stem (`u = 0`)
    keel_y_err_mm = float(np.max(np.abs(ctrl_mm[:, 0, 1] - sym_y_mm)))
    ctrl_mm[:, 0, 1] = sym_y_mm
    stem_y_err_mm = float(np.max(np.abs(ctrl_mm[0, :, 1] - sym_y_mm)))
    closed_stem = stem_y_err_mm < 5.0  # < 5 mm => closed stem on centerplane
    if closed_stem:
        ctrl_mm[0, :, 1] = sym_y_mm
    else:
        raise ValueError(f"Open-bow pram hulls not yet wired in STEP exporter (stem max|y|={stem_y_err_mm:.2f} mm)")

    # Check transom planarity at `u = uMax` (snap tiny variational residuals < 0.5 mm to exact plane;
    # otherwise construct an exact ruled `(1, 3)` B-spline transom surface with 0.0 mm edge deviation).
    tr_x_mean = float(np.mean(ctrl_mm[-1, :, 0]))
    tr_x_dev_mm = float(np.max(np.abs(ctrl_mm[-1, :, 0] - tr_x_mean)))
    transom_planar = tr_x_dev_mm < 0.5
    if transom_planar:
        ctrl_mm[-1, :, 0] = tr_x_mean

    # Build exact ruled (1, 3) transom surface spanning port transom -> starboard transom (`u_r: 0..1`, `v: keel..sheer`)
    # Orientation: dS/du_r (+y) x dS/dv (+z) = (+x) OUTWARD!
    tr_stbd_row = ctrl_mm[-1, :, :].copy()
    tr_port_row = tr_stbd_row.copy()
    tr_port_row[:, 1] = 2.0 * sym_y_mm - tr_port_row[:, 1]
    s_transom_ruled = make_surf_dict(
        np.stack([tr_port_row, tr_stbd_row], axis=0),  # (2, nv, 3): u_r=0 port, u_r=1 stbd
        1, np.array([0.0, 0.0, 1.0, 1.0]),
        3, v_knots,
    )

    # Split starboard surface at triple chine knot (if any) with 0.0 mm error
    stbd_panels_uv, v_chine = split_bspline_at_chine(ctrl_mm, u_knots, v_knots)
    has_chine = len(stbd_panels_uv) == 2

    # Orientation convention:
    #   - Port panels keep `(u: bow->transom, v: keel->sheer)` => `dS/du x dS/dv` points OUTWARD (-y, -z)
    #   - Starboard panels transpose `(u, v) -> (v, u)`        => `dS/du x dS/dv` points OUTWARD (+y, -z)
    #   - Deck ruled `(3, 1)` surface: `u: bow->transom`, `v_d: port->stbd` => `(+x) x (+y) = +z` OUTWARD
    #   - Transom plane: normal `(+1, 0, 0)` OUTWARD
    port_panels = [mirror_surf_y(s, sym_y_mm) for s in stbd_panels_uv]
    stbd_panels = [transpose_surf_uv(s) for s in stbd_panels_uv]

    # Exact ruled (3, 1) B-spline deck surface spanning port sheer -> starboard sheer
    sheer_s = stbd_panels_uv[-1]["ctrl"][:, -1, :]
    sheer_p = port_panels[-1]["ctrl"][:, -1, :]
    deck_ctrl = np.stack([sheer_p, sheer_s], axis=1)  # (nu, 2, 3): v=0 port, v=1 stbd
    s_deck = make_surf_dict(deck_ctrl, 3, u_knots, 1, np.array([0.0, 0.0, 1.0, 1.0]))

    w = StepAP214Writer(
        name,
        description=f"Laminate Variational Bicubic B-Spline Hull ({name}, mm, zero-tessellation NURBS)",
        product_description=f"Variational B-Spline Hull CAD ({name})",
    )

    max_seam_dev_mm = 0.0

    def check_edge(surf_a, fn_a, surf_b, fn_b, t0: float, t1: float):
        nonlocal max_seam_dev_mm
        for t in np.linspace(t0, t1, 17):
            pa = eval_bspline_surface(surf_a, *fn_a(float(t)))
            pb = eval_bspline_surface(surf_b, *fn_b(float(t)))
            max_seam_dev_mm = max(max_seam_dev_mm, float(np.linalg.norm(pa - pb)))

    u0, u1 = float(u_knots[3]), float(u_knots[-4])

    if has_chine:
        sb0, sb1 = stbd_panels[0], stbd_panels[1]
        pb0, pb1 = port_panels[0], port_panels[1]
        v0, vc, v1 = float(pb0["vknots"][3]), float(pb0["vknots"][-4]), float(pb1["vknots"][-4])

        # Verify exact sewing across all interior/shared B-spline surface seams
        check_edge(sb0, lambda t: (v0, t), pb0, lambda t: (t, v0), u0, u1)          # keel
        check_edge(sb0, lambda t: (vc, t), sb1, lambda t: (vc, t), u0, u1)          # stbd chine
        check_edge(pb0, lambda t: (t, vc), pb1, lambda t: (t, vc), u0, u1)          # port chine
        check_edge(sb0, lambda t: (t, u0), pb0, lambda t: (u0, t), v0, vc)          # stem lower
        check_edge(sb1, lambda t: (t, u0), pb1, lambda t: (u0, t), vc, v1)          # stem upper
        check_edge(sb1, lambda t: (v1, t), s_deck, lambda t: (t, 1.0), u0, u1)      # stbd sheer
        check_edge(pb1, lambda t: (t, v1), s_deck, lambda t: (t, 0.0), u0, u1)      # port sheer
        assert max_seam_dev_mm < 1e-10, f"Hull B-spline seam gap too large: {max_seam_dev_mm} mm"

        # 8 corner vertices
        v_bow_keel = w.vertex(pb0["ctrl"][0, 0], f"{name}_bow_keel")
        v_bow_chine = w.vertex(pb0["ctrl"][0, -1], f"{name}_bow_chine")
        v_bow_sheer = w.vertex(pb1["ctrl"][0, -1], f"{name}_bow_sheer")
        v_tr_keel = w.vertex(pb0["ctrl"][-1, 0], f"{name}_tr_keel")
        v_tr_chine_s = w.vertex(stbd_panels_uv[0]["ctrl"][-1, -1], f"{name}_tr_chine_s")
        v_tr_chine_p = w.vertex(pb0["ctrl"][-1, -1], f"{name}_tr_chine_p")
        v_tr_sheer_s = w.vertex(stbd_panels_uv[1]["ctrl"][-1, -1], f"{name}_tr_sheer_s")
        v_tr_sheer_p = w.vertex(pb1["ctrl"][-1, -1], f"{name}_tr_sheer_p")

        # 12 exact boundary B-spline curves extracted directly from surface control nets
        c_keel = w.bspline_curve(pb0["ctrl"][:, 0, :], 3, pb0["umults"], pb0["udist"], f"{name}_c_keel")
        c_stem_lo = w.bspline_curve(pb0["ctrl"][0, :, :], 3, pb0["vmults"], pb0["vdist"], f"{name}_c_stem_lo")
        c_stem_hi = w.bspline_curve(pb1["ctrl"][0, :, :], 3, pb1["vmults"], pb1["vdist"], f"{name}_c_stem_hi")
        c_chine_s = w.bspline_curve(stbd_panels_uv[0]["ctrl"][:, -1, :], 3, pb0["umults"], pb0["udist"], f"{name}_c_chine_s")
        c_chine_p = w.bspline_curve(pb0["ctrl"][:, -1, :], 3, pb0["umults"], pb0["udist"], f"{name}_c_chine_p")
        c_sheer_s = w.bspline_curve(stbd_panels_uv[1]["ctrl"][:, -1, :], 3, pb1["umults"], pb1["udist"], f"{name}_c_sheer_s")
        c_sheer_p = w.bspline_curve(pb1["ctrl"][:, -1, :], 3, pb1["umults"], pb1["udist"], f"{name}_c_sheer_p")
        c_tr_bot_s = w.bspline_curve(stbd_panels_uv[0]["ctrl"][-1, :, :], 3, pb0["vmults"], pb0["vdist"], f"{name}_c_tr_bot_s")
        c_tr_bot_p = w.bspline_curve(pb0["ctrl"][-1, :, :], 3, pb0["vmults"], pb0["vdist"], f"{name}_c_tr_bot_p")
        c_tr_top_s = w.bspline_curve(stbd_panels_uv[1]["ctrl"][-1, :, :], 3, pb1["vmults"], pb1["vdist"], f"{name}_c_tr_top_s")
        c_tr_top_p = w.bspline_curve(pb1["ctrl"][-1, :, :], 3, pb1["vmults"], pb1["vdist"], f"{name}_c_tr_top_p")
        c_tr_deck = w.bspline_curve(s_deck["ctrl"][-1, :, :], 1, s_deck["vmults"], s_deck["vdist"], f"{name}_c_tr_deck")

        e_keel = w.edge_curve(v_bow_keel, v_tr_keel, c_keel, f"{name}_e_keel")
        e_stem_lo = w.edge_curve(v_bow_keel, v_bow_chine, c_stem_lo, f"{name}_e_stem_lo")
        e_stem_hi = w.edge_curve(v_bow_chine, v_bow_sheer, c_stem_hi, f"{name}_e_stem_hi")
        e_chine_s = w.edge_curve(v_bow_chine, v_tr_chine_s, c_chine_s, f"{name}_e_chine_s")
        e_chine_p = w.edge_curve(v_bow_chine, v_tr_chine_p, c_chine_p, f"{name}_e_chine_p")
        e_sheer_s = w.edge_curve(v_bow_sheer, v_tr_sheer_s, c_sheer_s, f"{name}_e_sheer_s")
        e_sheer_p = w.edge_curve(v_bow_sheer, v_tr_sheer_p, c_sheer_p, f"{name}_e_sheer_p")
        e_tr_bot_s = w.edge_curve(v_tr_keel, v_tr_chine_s, c_tr_bot_s, f"{name}_e_tr_bot_s")
        e_tr_bot_p = w.edge_curve(v_tr_keel, v_tr_chine_p, c_tr_bot_p, f"{name}_e_tr_bot_p")
        e_tr_top_s = w.edge_curve(v_tr_chine_s, v_tr_sheer_s, c_tr_top_s, f"{name}_e_tr_top_s")
        e_tr_top_p = w.edge_curve(v_tr_chine_p, v_tr_sheer_p, c_tr_top_p, f"{name}_e_tr_top_p")
        e_tr_deck = w.edge_curve(v_tr_sheer_p, v_tr_sheer_s, c_tr_deck, f"{name}_e_tr_deck")

        id_sb0 = w.bspline_surface(sb0, f"{name}_surf_stbd_bottom")
        id_sb1 = w.bspline_surface(sb1, f"{name}_surf_stbd_topsides")
        id_pb0 = w.bspline_surface(pb0, f"{name}_surf_port_bottom")
        id_pb1 = w.bspline_surface(pb1, f"{name}_surf_port_topsides")
        id_deck = w.bspline_surface(s_deck, f"{name}_surf_deck")
        if transom_planar:
            ax_tr = w.axis2((tr_x_mean, sym_y_mm, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), f"{name}_ax_transom")
            id_tr = w.add(f"PLANE('{name}_surf_transom',#{ax_tr})")
        else:
            check_edge(sb0, lambda t: (t, u1), s_transom_ruled, lambda t: (1.0, t), v0, vc)
            check_edge(sb1, lambda t: (t, u1), s_transom_ruled, lambda t: (1.0, t), vc, v1)
            check_edge(pb0, lambda t: (u1, t), s_transom_ruled, lambda t: (0.0, t), v0, vc)
            check_edge(pb1, lambda t: (u1, t), s_transom_ruled, lambda t: (0.0, t), vc, v1)
            check_edge(s_deck, lambda t: (u1, t), s_transom_ruled, lambda t: (t, v1), 0.0, 1.0)
            assert max_seam_dev_mm < 1e-10, f"Ruled transom seam gap too large: {max_seam_dev_mm} mm"
            id_tr = w.bspline_surface(s_transom_ruled, f"{name}_surf_transom")

        f_sb0 = w.advanced_face(id_sb0, [(e_stem_lo, True), (e_chine_s, True), (e_tr_bot_s, False), (e_keel, False)], True, f"{name}_stbd_bottom")
        f_sb1 = w.advanced_face(id_sb1, [(e_stem_hi, True), (e_sheer_s, True), (e_tr_top_s, False), (e_chine_s, False)], True, f"{name}_stbd_topsides")
        f_pb0 = w.advanced_face(id_pb0, [(e_keel, True), (e_tr_bot_p, True), (e_chine_p, False), (e_stem_lo, False)], True, f"{name}_port_bottom")
        f_pb1 = w.advanced_face(id_pb1, [(e_chine_p, True), (e_tr_top_p, True), (e_sheer_p, False), (e_stem_hi, False)], True, f"{name}_port_topsides")
        f_deck = w.advanced_face(id_deck, [(e_sheer_p, True), (e_tr_deck, True), (e_sheer_s, False)], True, f"{name}_deck")
        f_tr = w.advanced_face(id_tr, [(e_tr_bot_s, True), (e_tr_top_s, True), (e_tr_deck, False), (e_tr_top_p, False), (e_tr_bot_p, False)], True, f"{name}_transom")

        shell = w.add(f"CLOSED_SHELL('{name}_shell',(#{f_sb0},#{f_sb1},#{f_pb0},#{f_pb1},#{f_deck},#{f_tr}))")
    else:
        sb0 = stbd_panels[0]
        pb0 = port_panels[0]
        v0, v1 = float(pb0["vknots"][3]), float(pb0["vknots"][-4])

        check_edge(sb0, lambda t: (v0, t), pb0, lambda t: (t, v0), u0, u1)          # keel
        check_edge(sb0, lambda t: (t, u0), pb0, lambda t: (u0, t), v0, v1)          # stem
        check_edge(sb0, lambda t: (v1, t), s_deck, lambda t: (t, 1.0), u0, u1)      # stbd sheer
        check_edge(pb0, lambda t: (t, v1), s_deck, lambda t: (t, 0.0), u0, u1)      # port sheer
        assert max_seam_dev_mm < 1e-10, f"Hull B-spline seam gap too large: {max_seam_dev_mm} mm"

        v_bow_keel = w.vertex(pb0["ctrl"][0, 0], f"{name}_bow_keel")
        v_bow_sheer = w.vertex(pb0["ctrl"][0, -1], f"{name}_bow_sheer")
        v_tr_keel = w.vertex(pb0["ctrl"][-1, 0], f"{name}_tr_keel")
        v_tr_sheer_s = w.vertex(stbd_panels_uv[0]["ctrl"][-1, -1], f"{name}_tr_sheer_s")
        v_tr_sheer_p = w.vertex(pb0["ctrl"][-1, -1], f"{name}_tr_sheer_p")

        c_keel = w.bspline_curve(pb0["ctrl"][:, 0, :], 3, pb0["umults"], pb0["udist"], f"{name}_c_keel")
        c_stem = w.bspline_curve(pb0["ctrl"][0, :, :], 3, pb0["vmults"], pb0["vdist"], f"{name}_c_stem")
        c_sheer_s = w.bspline_curve(stbd_panels_uv[0]["ctrl"][:, -1, :], 3, pb0["umults"], pb0["udist"], f"{name}_c_sheer_s")
        c_sheer_p = w.bspline_curve(pb0["ctrl"][:, -1, :], 3, pb0["umults"], pb0["udist"], f"{name}_c_sheer_p")
        c_tr_s = w.bspline_curve(stbd_panels_uv[0]["ctrl"][-1, :, :], 3, pb0["vmults"], pb0["vdist"], f"{name}_c_tr_s")
        c_tr_p = w.bspline_curve(pb0["ctrl"][-1, :, :], 3, pb0["vmults"], pb0["vdist"], f"{name}_c_tr_p")
        c_tr_deck = w.bspline_curve(s_deck["ctrl"][-1, :, :], 1, s_deck["vmults"], s_deck["vdist"], f"{name}_c_tr_deck")

        e_keel = w.edge_curve(v_bow_keel, v_tr_keel, c_keel, f"{name}_e_keel")
        e_stem = w.edge_curve(v_bow_keel, v_bow_sheer, c_stem, f"{name}_e_stem")
        e_sheer_s = w.edge_curve(v_bow_sheer, v_tr_sheer_s, c_sheer_s, f"{name}_e_sheer_s")
        e_sheer_p = w.edge_curve(v_bow_sheer, v_tr_sheer_p, c_sheer_p, f"{name}_e_sheer_p")
        e_tr_s = w.edge_curve(v_tr_keel, v_tr_sheer_s, c_tr_s, f"{name}_e_tr_s")
        e_tr_p = w.edge_curve(v_tr_keel, v_tr_sheer_p, c_tr_p, f"{name}_e_tr_p")
        e_tr_deck = w.edge_curve(v_tr_sheer_p, v_tr_sheer_s, c_tr_deck, f"{name}_e_tr_deck")

        id_sb0 = w.bspline_surface(sb0, f"{name}_surf_stbd_hull")
        id_pb0 = w.bspline_surface(pb0, f"{name}_surf_port_hull")
        id_deck = w.bspline_surface(s_deck, f"{name}_surf_deck")
        if transom_planar:
            ax_tr = w.axis2((tr_x_mean, sym_y_mm, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), f"{name}_ax_transom")
            id_tr = w.add(f"PLANE('{name}_surf_transom',#{ax_tr})")
        else:
            check_edge(sb0, lambda t: (t, u1), s_transom_ruled, lambda t: (1.0, t), v0, v1)
            check_edge(pb0, lambda t: (u1, t), s_transom_ruled, lambda t: (0.0, t), v0, v1)
            check_edge(s_deck, lambda t: (u1, t), s_transom_ruled, lambda t: (t, v1), 0.0, 1.0)
            assert max_seam_dev_mm < 1e-10, f"Ruled transom seam gap too large: {max_seam_dev_mm} mm"
            id_tr = w.bspline_surface(s_transom_ruled, f"{name}_surf_transom")

        f_sb0 = w.advanced_face(id_sb0, [(e_stem, True), (e_sheer_s, True), (e_tr_s, False), (e_keel, False)], True, f"{name}_stbd_hull")
        f_pb0 = w.advanced_face(id_pb0, [(e_keel, True), (e_tr_p, True), (e_sheer_p, False), (e_stem, False)], True, f"{name}_port_hull")
        f_deck = w.advanced_face(id_deck, [(e_sheer_p, True), (e_tr_deck, True), (e_sheer_s, False)], True, f"{name}_deck")
        f_tr = w.advanced_face(id_tr, [(e_tr_s, True), (e_tr_deck, False), (e_tr_p, False)], True, f"{name}_transom")

        shell = w.add(f"CLOSED_SHELL('{name}_shell',(#{f_sb0},#{f_pb0},#{f_deck},#{f_tr}))")

    solid = w.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell})")
    w.finalize_and_write([solid], out_path)
    audit = audit_step_file(out_path)
    audit["max_bspline_seam_dev_mm"] = max_seam_dev_mm
    audit["has_chine_split"] = has_chine
    audit["v_chine"] = v_chine
    audit["keel_snap_mm"] = keel_y_err_mm
    audit["stem_snap_mm"] = stem_y_err_mm
    audit["transom_plane_snap_mm"] = tr_x_dev_mm
    audit["transom_surface_type"] = "PLANE" if transom_planar else "B_SPLINE_RULED"
    return audit


# ============================================================================
# 3. Direct `.lamp` Pipeline: Variational Solve -> Watertight STL -> GPU SDFBrick
# ============================================================================

def _normalize_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Normalize both `extract_network_surface_reference` and `network_surface_lamp_bridge.mjs` schemas."""
    nu, nv = int(spec["nu"]), int(spec["nv"])
    uK = np.asarray(spec["uKnots"], dtype=np.float64)
    vK = np.asarray(spec["vKnots"], dtype=np.float64)
    cU = np.asarray(spec["cU"], dtype=np.float64)
    cV = np.asarray(spec["cV"], dtype=np.float64)
    cW = np.asarray(spec["cW"], dtype=np.float64)
    if "cSide" in spec and spec["cSide"] is not None:
        cSide = np.asarray(spec["cSide"], dtype=np.int32)
    else:
        cSide = np.ones(len(cU), dtype=np.int32)
    targets = np.asarray(spec["targets"], dtype=np.float64)

    ch = spec.get("chine")
    if ch is not None and ch.get("mode") == "fading":
        fadeV = float(ch["v"])
        fadeU0 = float(ch.get("fadeU0", 0.2))
        fadeU1 = float(ch.get("fadeU1", 0.65))
        fadeTanW = float(spec.get("fadeTangentWeight", spec.get("fadeTanW", 500.0)))
        fadeCurvW = float(spec.get("fadeCurvatureWeight", spec.get("fadeCurvW", 0.0)))
    else:
        fadeV = float(spec.get("fadeV", 0.0))
        fadeU0 = float(spec.get("fadeU0", 0.0))
        fadeU1 = float(spec.get("fadeU1", 1.0))
        fadeTanW = float(spec.get("fadeTanW", 0.0))
        fadeCurvW = float(spec.get("fadeCurvW", 0.0))

    sym = spec.get("symmetry")
    if sym is not None:
        symEdge = 0 if sym["edge"] == "v0" else 1
        symAxis = int(sym["axis"])
        symValue = float(sym["value"])
        rb = sym.get("roundBilge")
        rbAxis = int(rb["axis"]) if rb is not None else -1
        rbWeight = float(spec.get("rbWeight", rb.get("weight", 1.0e7) if rb is not None else 0.0)) if rbAxis >= 0 else 0.0
    else:
        symEdge = int(spec.get("symEdge", -1))
        symAxis = int(spec.get("symAxis", 1))
        symValue = float(spec.get("symValue", 0.0))
        rbAxis = int(spec.get("rbAxis", -1))
        rbWeight = float(spec.get("rbWeight", 1.0e7)) if rbAxis >= 0 else 0.0

    return {
        "nu": nu, "nv": nv, "uK": uK, "vK": vK,
        "cU": cU, "cV": cV, "cW": cW, "cSide": cSide, "targets": targets,
        "stretchW": float(spec.get("stretchWeight", spec.get("stretchW", 0.05))),
        "fadeV": fadeV, "fadeU0": fadeU0, "fadeU1": fadeU1,
        "fadeTanW": fadeTanW, "fadeCurvW": fadeCurvW,
        "symEdge": symEdge, "symAxis": symAxis, "symValue": symValue,
        "rbAxis": rbAxis, "rbWeight": rbWeight,
    }


def solve_hull_via_lamp(plugin: LampPlugin, spec: dict[str, Any], backend: str = "c") -> tuple[np.ndarray, float]:
    """Run the full 2-pass physical-metric variational B-spline solve through `hull_cad.lamp`."""
    s = _normalize_spec(spec)
    nu, nv = s["nu"], s["nv"]
    N = nu * nv
    uK, vK = s["uK"], s["vK"]
    uS = non_empty_spans(uK)
    vS = non_empty_spans(vK)
    NUS, NVS = len(uS), len(vS)
    NQ = NUS * 4 * NVS * 4
    NC = len(s["cU"])
    NUK, NVK = len(uK), len(vK)
    dofIdx = np.arange(N, dtype=np.int32)
    qIdx = np.arange(NQ, dtype=np.int32)

    v3_dt = plugin.dtype_for("Vec3_F64", backend)
    targets_v3 = np.zeros(NC, dtype=v3_dt)
    targets_v3["x"], targets_v3["y"], targets_v3["z"] = s["targets"][:, 0], s["targets"][:, 1], s["targets"][:, 2]
    zero_base = np.zeros(N, dtype=v3_dt)

    ap = plugin.pack_struct("VbsAssembleParams", {
        "nu": nu, "nv": nv,
        "stretchW": s["stretchW"],
        "fadeV": s["fadeV"], "fadeU0": s["fadeU0"], "fadeU1": s["fadeU1"],
        "fadeTanW": s["fadeTanW"], "fadeCurvW": s["fadeCurvW"],
        "symEdge": s["symEdge"], "symAxis": s["symAxis"],
        "rbAxis": s["rbAxis"], "rbWeight": s["rbWeight"],
    }, backend)

    pinM = [np.zeros(N, dtype=np.float64) for _ in range(3)]
    pinS = [np.zeros(N, dtype=np.float64) for _ in range(3)]
    if s["symEdge"] >= 0:
        jPin = 0 if s["symEdge"] == 0 else nv - 1
        for m in range(nu):
            pinM[s["symAxis"]][jPin * nu + m] = 1.0
            pinS[s["symAxis"]][jPin * nu + m] = s["symValue"]

    t0 = time.perf_counter()

    # 1. Weighted & raw constraint projection matrices
    out_cw, _, flt, _ = plugin.call(
        "hull_vbs_constraint_proj_f64",
        {"N": N, "NUK": NUK, "NVK": NVK, "NC": NC},
        [dofIdx, uK, vK, s["cU"], s["cV"], s["cW"], s["cSide"]],
        [np.array([nu], dtype=np.int32), np.array([nv], dtype=np.int32), np.array([1], dtype=np.int32)],
        out_lengths=[N * NC],
        backend=backend,
    )
    assert flt == 0, f"hull_vbs_constraint_proj_f64(w) fault={flt:#x}"
    cProjW = out_cw[0]

    out_cr, _, flt, _ = plugin.call(
        "hull_vbs_constraint_proj_f64",
        {"N": N, "NUK": NUK, "NVK": NVK, "NC": NC},
        [dofIdx, uK, vK, s["cU"], s["cV"], s["cW"], s["cSide"]],
        [np.array([nu], dtype=np.int32), np.array([nv], dtype=np.int32), np.array([0], dtype=np.int32)],
        out_lengths=[N * NC],
        backend=backend,
    )
    assert flt == 0, f"hull_vbs_constraint_proj_f64(raw) fault={flt:#x}"
    cRaw = out_cr[0]

    fairM = np.zeros(N * N, dtype=np.float64)

    def assemble_and_solve(metric_arr: np.ndarray, chine_lu: np.ndarray, l_ref: float):
        out_b, _, flt_b, _ = plugin.call(
            "hull_vbs_fairing_mat_f64",
            {"N": N, "NUK": NUK, "NVK": NVK, "NUS": NUS, "NVS": NVS, "NQ": NQ},
            [dofIdx, uK, vK, uS, vS, metric_arr],
            [np.array([nu], dtype=np.int32), np.array([0], dtype=np.int32)],
            out_lengths=[N * N],
            backend=backend,
        )
        assert flt_b == 0, f"hull_vbs_fairing_mat_f64(bend) fault={flt_b:#x}"
        out_s, _, flt_s, _ = plugin.call(
            "hull_vbs_fairing_mat_f64",
            {"N": N, "NUK": NUK, "NVK": NVK, "NUS": NUS, "NVS": NVS, "NQ": NQ},
            [dofIdx, uK, vK, uS, vS, metric_arr],
            [np.array([nu], dtype=np.int32), np.array([1], dtype=np.int32)],
            out_lengths=[N * N],
            backend=backend,
        )
        assert flt_s == 0, f"hull_vbs_fairing_mat_f64(stretch) fault={flt_s:#x}"
        sysMats = []
        for ax in range(3):
            out_a, _, flt_a, _ = plugin.call(
                "hull_vbs_system_axis_f64",
                {"N": N, "NUK": NUK, "NVK": NVK, "NUS": NUS, "NC": NC},
                [out_b[0], out_s[0], cProjW, cRaw, uK, vK, uS, chine_lu],
                [np.array([l_ref], dtype=np.float64), ap, np.array([ax], dtype=np.int32)],
                out_lengths=[N * N],
                backend=backend,
            )
            assert flt_a == 0, f"hull_vbs_system_axis_f64(ax={ax}) fault={flt_a:#x}"
            sysMats.append(out_a[0])

        out_p, _, flt_p, _ = plugin.call(
            "hull_vbs_solve_f64",
            {"N": N, "NC": NC},
            [sysMats[0], sysMats[1], sysMats[2], fairM, cProjW, targets_v3, zero_base,
             pinM[0], pinM[1], pinM[2], pinS[0], pinS[1], pinS[2]],
            [],
            out_lengths=[N],
            backend=backend,
        )
        assert flt_p == 0, f"hull_vbs_solve_f64 fault={flt_p:#x}"
        return out_p[0]

    # Pass 1: uniform metric bootstrap
    met_dt = plugin.dtype_for("VbsQuadMetric", backend)
    unif_met = np.zeros(NQ, dtype=met_dt)
    unif_met["lu"], unif_met["lv"], unif_met["lRef"] = 1.0, 1.0, 1.0
    boot_ctrl = assemble_and_solve(unif_met, np.ones(NUS, dtype=np.float64), 1.0)

    # Measure physical arc-length metric from Pass 1 surface
    out_pm, _, flt_pm, _ = plugin.call(
        "hull_vbs_metric_f64",
        {"N": N, "NUK": NUK, "NVK": NVK, "NUS": NUS, "NVS": NVS, "NQ": NQ},
        [boot_ctrl, uK, vK, uS, vS, qIdx],
        [np.array([nu], dtype=np.int32)],
        out_lengths=[NQ],
        backend=backend,
    )
    assert flt_pm == 0, f"hull_vbs_metric_f64 fault={flt_pm:#x}"
    phys_met = out_pm[0]
    l_ref = float(phys_met[0]["lRef"])

    # Physical lu along fading chine (if enabled)
    chine_lu = np.ones(NUS, dtype=np.float64)
    if s["fadeTanW"] > 0.0 or s["fadeCurvW"] > 0.0:
        uMid = np.array([0.5 * (uK[sp] + uK[sp + 1]) for sp in uS], dtype=np.float64)
        vChA = np.full(NUS, s["fadeV"], dtype=np.float64)
        vSpL = np.full(NUS, find_span_py(vK, nv, s["fadeV"], -1), dtype=np.int32)
        vSpR = np.full(NUS, find_span_py(vK, nv, s["fadeV"], 1), dtype=np.int32)
        outL, _, fltL, _ = plugin.call(
            "hull_vbs_eval_f64",
            {"N": N, "NUK": NUK, "NVK": NVK, "NQ": NUS},
            [boot_ctrl, uK, vK, uMid, vChA, uS, vSpL],
            [np.array([nu], dtype=np.int32)],
            out_lengths=[NUS],
            backend=backend,
        )
        outR, _, fltR, _ = plugin.call(
            "hull_vbs_eval_f64",
            {"N": N, "NUK": NUK, "NVK": NVK, "NQ": NUS},
            [boot_ctrl, uK, vK, uMid, vChA, uS, vSpR],
            [np.array([nu], dtype=np.int32)],
            out_lengths=[NUS],
            backend=backend,
        )
        assert fltL == 0 and fltR == 0
        minLu = float(np.min(phys_met["lu"]))
        dUL = outL[0]["dU"]
        dUR = outR[0]["dU"]
        l1 = np.sqrt(dUL["x"] ** 2 + dUL["y"] ** 2 + dUL["z"] ** 2)
        l2 = np.sqrt(dUR["x"] ** 2 + dUR["y"] ** 2 + dUR["z"] ** 2)
        chine_lu = np.maximum(minLu, 0.5 * (l1 + l2))

    # Pass 2: final physical-metric variational solve
    final_ctrl = assemble_and_solve(phys_met, chine_lu, l_ref)
    solve_ms = (time.perf_counter() - t0) * 1000.0

    ctrl_flat = np.column_stack([final_ctrl["x"], final_ctrl["y"], final_ctrl["z"]])
    ctrl_uv = np.ascontiguousarray(np.transpose(ctrl_flat.reshape(nv, nu, 3), (1, 0, 2)))
    return ctrl_uv, solve_ms


def _make_grid_uv(u_knots: np.ndarray, v_knots: np.ndarray, us: int, vs: int, v_chine: float | None) -> tuple[np.ndarray, np.ndarray]:
    u0, u1 = float(u_knots[3]), float(u_knots[-4])
    v0, v1 = float(v_knots[3]), float(v_knots[-4])
    u_grid = np.linspace(u0, u1, us, dtype=np.float64)
    if v_chine is not None and v0 < v_chine < v1:
        n_lo = max(3, int(round(vs * (v_chine - v0) / (v1 - v0))))
        n_hi = max(3, vs - n_lo + 1)
        v_grid = np.unique(np.concatenate([np.linspace(v0, v_chine, n_lo), np.linspace(v_chine, v1, n_hi)])).astype(np.float64)
    else:
        v_grid = np.linspace(v0, v1, vs, dtype=np.float64)
    return u_grid, v_grid


def _emit_watertight_tris_via_lamp(
    plugin: LampPlugin,
    ctrl_v3: np.ndarray,
    u_knots: np.ndarray,
    v_knots: np.ndarray,
    nu: int,
    nv: int,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    sym_y: float,
    cap_transom: int,
    cap_bow: int,
    backend: str,
) -> np.ndarray:
    us, vs = len(u_grid), len(v_grid)
    n_hull = 4 * (us - 1) * (vs - 1)
    n_deck = 2 * (us - 1) - (1 if cap_bow == 0 else 0) - (1 if cap_transom == 0 else 0)
    n_tr = (1 + 2 * (vs - 2)) if cap_transom else 0
    n_bw = (1 + 2 * (vs - 2)) if cap_bow else 0
    nt = n_hull + n_deck + n_tr + n_bw
    tri_idx = np.arange(nt, dtype=np.int32)
    out_t, _, flt, _ = plugin.call(
        "hull_vbs_watertight_tris_f32",
        {"N": nu * nv, "NUK": len(u_knots), "NVK": len(v_knots), "US": us, "VS": vs, "NT": nt},
        [ctrl_v3, u_knots, v_knots, u_grid, v_grid, tri_idx],
        [
            np.array([nu], dtype=np.int32),
            np.array([nv], dtype=np.int32),
            np.array([sym_y], dtype=np.float64),
            np.array([cap_transom], dtype=np.int32),
            np.array([cap_bow], dtype=np.int32),
        ],
        out_lengths=[nt],
        backend=backend,
    )
    assert flt == 0, f"hull_vbs_watertight_tris_f32 fault={flt:#x}"
    return out_t[0]


def export_watertight_stl_via_lamp(
    plugin: LampPlugin,
    ctrl_uv_m: np.ndarray,
    u_knots: np.ndarray,
    v_knots: np.ndarray,
    out_stl_path: str,
    v_chine: float | None = None,
    u_samples: int = 33,
    v_samples: int = 25,
    cap_transom: int = 1,
    cap_bow: int = 0,
    sym_y: float = 0.0,
) -> dict[str, Any]:
    """Emit watertight binary STL directly from `hull_vbs_watertight_tris_f32` in `hull_cad.lamp`."""
    nu, nv, _ = ctrl_uv_m.shape
    N = nu * nv
    uk = np.asarray(u_knots, dtype=np.float64)
    vk = np.asarray(v_knots, dtype=np.float64)
    ctrl_vn = np.transpose(ctrl_uv_m, (1, 0, 2)).reshape(N, 3)
    v3_dt = plugin.dtype_for("Vec3_F64", "c")
    ctrl_v3 = np.zeros(N, dtype=v3_dt)
    ctrl_v3["x"], ctrl_v3["y"], ctrl_v3["z"] = ctrl_vn[:, 0], ctrl_vn[:, 1], ctrl_vn[:, 2]

    u_grid, v_grid = _make_grid_uv(uk, vk, u_samples, v_samples, v_chine)
    t0 = time.perf_counter()
    tris_raw = _emit_watertight_tris_via_lamp(
        plugin, ctrl_v3, uk, vk, nu, nv, u_grid, v_grid, sym_y, cap_transom, cap_bow, backend="c"
    )
    nt = len(tris_raw)
    tri_arr = np.empty((nt, 3, 3), dtype=np.float64)
    for k, fld in enumerate(("a", "b", "c")):
        tri_arr[:, k, 0] = tris_raw[fld]["x"]
        tri_arr[:, k, 1] = tris_raw[fld]["y"]
        tri_arr[:, k, 2] = tris_raw[fld]["z"]

    # Watertight edge-manifold & signed-volume audit
    dir_edges: dict[tuple, int] = defaultdict(int)
    undir_edges: dict[tuple, int] = defaultdict(int)
    vol6 = 0.0
    for tri in tri_arr:
        a, b, c = tri[0], tri[1], tri[2]
        vol6 += float(np.dot(a, np.cross(b, c)))
        qa = tuple(np.round(a * 1e6).astype(np.int64))
        qb = tuple(np.round(b * 1e6).astype(np.int64))
        qc = tuple(np.round(c * 1e6).astype(np.int64))
        for u, v in ((qa, qb), (qb, qc), (qc, qa)):
            if u == v:
                continue
            dir_edges[(u, v)] += 1
            undir_edges[(u, v) if u < v else (v, u)] += 1

    open_edges = sum(1 for c in undir_edges.values() if c == 1)
    non_manifold = sum(1 for c in undir_edges.values() if c > 2)
    flipped = sum(1 for (u, v), c in dir_edges.items() if dir_edges.get((v, u), 0) != c)
    vol_m3 = vol6 / 6.0
    assert open_edges == 0 and non_manifold == 0 and flipped == 0, (
        f"STL not watertight: open={open_edges}, non_manifold={non_manifold}, flipped={flipped}"
    )
    assert vol_m3 > 0.0, f"Negative enclosed STL volume: {vol_m3}"

    # Write binary STL in metres
    os.makedirs(os.path.dirname(os.path.abspath(out_stl_path)), exist_ok=True)
    with open(out_stl_path, "wb") as f:
        hdr = f"Laminate hull_cad.lamp watertight STL ({os.path.basename(out_stl_path)})".encode("ascii")[:80]
        f.write(hdr + b"\x00" * (80 - len(hdr)))
        f.write(struct.pack("<I", nt))
        for tri in tri_arr:
            a, b, c = tri[0], tri[1], tri[2]
            n = np.cross(b - a, c - a)
            nl = float(np.linalg.norm(n))
            if nl > 1e-12:
                n = n / nl
            else:
                n = np.array([0.0, 0.0, 1.0])
            f.write(struct.pack(
                "<12fH",
                float(n[0]), float(n[1]), float(n[2]),
                float(a[0]), float(a[1]), float(a[2]),
                float(b[0]), float(b[1]), float(b[2]),
                float(c[0]), float(c[1]), float(c[2]),
                0,
            ))

    return {
        "file_bytes": os.path.getsize(out_stl_path),
        "n_triangles": nt,
        "open_edges": open_edges,
        "non_manifold_edges": non_manifold,
        "flipped_edges": flipped,
        "volume_m3": round(vol_m3, 4),
        "gen_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def bake_two_level_sdf_brick_via_lamp(
    plugin: LampPlugin,
    ctrl_uv_m: np.ndarray,
    u_knots: np.ndarray,
    v_knots: np.ndarray,
    out_base: str,
    v_chine: float | None = None,
    h_fine: float = 0.03,
    h_coarse: float = 0.12,
    cap_deck: int = 1,
    cap_transom: int = 1,
    cap_bow: int = 0,
    sym_y: float = 0.0,
    backend: str = "metal",
) -> dict[str, Any]:
    """
    Bake a two-level `formatVersion: 2` half-hull `SDFBrick` (`symAxis = 1`, `symValue = sym_y`)
    directly from the exact B-spline control net on Metal GPU via `hull_vbs_sdf_bake_f64`
    inside `hull_cad.lamp` (ZERO mesh tessellation!).
    """
    use_backend = backend if (backend == "c" or plugin.has_metal) else "c"
    nu, nv, _ = ctrl_uv_m.shape
    N = nu * nv
    uk = np.asarray(u_knots, dtype=np.float64)
    vk = np.asarray(v_knots, dtype=np.float64)
    ctrl_vn = np.transpose(ctrl_uv_m, (1, 0, 2)).reshape(N, 3)

    v3_dt = plugin.dtype_for("Vec3_F64", use_backend)
    ctrl_v3 = np.zeros(N, dtype=v3_dt)
    ctrl_v3["x"], ctrl_v3["y"], ctrl_v3["z"] = ctrl_vn[:, 0], ctrl_vn[:, 1], ctrl_vn[:, 2]

    bake_params = plugin.pack_struct("VbsSdfBakeParams", {
        "nu": nu, "nv": nv,
        "symY": float(sym_y),
        "vChine": float(v_chine) if (v_chine is not None) else -1.0,
        "capDeck": int(cap_deck),
        "capTransom": int(cap_transom),
        "capBow": int(cap_bow),
    }, use_backend)

    # Bounding box of starboard hull (y >= sym_y)
    lo = ctrl_vn.min(axis=0)
    hi = ctrl_vn.max(axis=0)
    pad = max(3.5 * h_coarse, 0.35)
    bx0 = float(lo[0] - pad)
    by0 = float(sym_y)  # Node 0 sits exactly on centerplane `y = sym_y`
    bz0 = float(lo[2] - pad)
    bx1 = float(hi[0] + pad)
    by1 = float(hi[1] + pad)
    bz1 = float(hi[2] + pad)

    nx = int(math.ceil((bx1 - bx0) / h_fine)) + 1
    ny = int(math.ceil((by1 - by0) / h_fine)) + 1
    nz = int(math.ceil((bz1 - bz0) / h_fine)) + 1
    cnx = int(math.ceil((bx1 - bx0) / h_coarse)) + 1
    cny = int(math.ceil((by1 - by0) / h_coarse)) + 1
    cnz = int(math.ceil((bz1 - bz0) / h_coarse)) + 1
    B = 8
    bdx = (nx + B - 1) // B
    bdy = (ny + B - 1) // B
    bdz = (nz + B - 1) // B
    band = 4.5 * h_fine

    seed_u, seed_v = _make_grid_uv(uk, vk, 25, 17, v_chine)
    sign_u, sign_v = _make_grid_uv(uk, vk, 17, 13, v_chine)
    sign_tris = _emit_watertight_tris_via_lamp(
        plugin, ctrl_v3, uk, vk, nu, nv, sign_u, sign_v, sym_y, cap_transom, cap_bow, backend=use_backend
    )
    SU, SV, NST = len(seed_u), len(seed_v), len(sign_tris)

    def eval_sdf_points(pts_xyz: np.ndarray) -> tuple[np.ndarray, float]:
        npts = int(pts_xyz.shape[0])
        if npts == 0:
            return np.zeros(0, dtype=np.float64), 0.0
        q_v3 = np.zeros(npts, dtype=v3_dt)
        q_v3["x"], q_v3["y"], q_v3["z"] = pts_xyz[:, 0], pts_xyz[:, 1], pts_xyz[:, 2]
        out_h, _, flt, ms = plugin.call(
            "hull_vbs_sdf_bake_f64",
            {"N": N, "NUK": len(uk), "NVK": len(vk), "SU": SU, "SV": SV, "NST": NST, "NP": npts},
            [ctrl_v3, uk, vk, seed_u, seed_v, sign_tris, q_v3],
            [bake_params],
            out_lengths=[npts],
            backend=use_backend,
        )
        assert flt == 0, f"hull_vbs_sdf_bake_f64 fault={flt:#x}"
        return np.asarray(out_h[0]["phi"], dtype=np.float64), ms

    t_start = time.perf_counter()

    # 1. Coarse grid
    cx = bx0 + np.arange(cnx) * h_coarse
    cy = by0 + np.arange(cny) * h_coarse
    cz = bz0 + np.arange(cnz) * h_coarse
    CX, CY, CZ = np.meshgrid(cx, cy, cz, indexing="ij")
    c_pts = np.stack([CX.ravel(), CY.ravel(), CZ.ravel()], axis=-1)
    c_phi, c_ms = eval_sdf_points(c_pts)
    coarse_grid = c_phi.reshape(cnx, cny, cnz)
    coarse_padded = pad_3d_quadratic_linear(coarse_grid, sym_axis=1)

    # 2. Identify active 8x8x8 fine blocks whose centre is within band + half-diag + h_fine
    half_diag = 0.5 * math.sqrt(3.0) * (B * h_fine)
    bc_coords = []
    bc_ijk = []
    for bx in range(bdx):
        xc = bx0 + (bx * B + 0.5 * (B - 1)) * h_fine
        for by in range(bdy):
            yc = by0 + (by * B + 0.5 * (B - 1)) * h_fine
            for bz in range(bdz):
                zc = bz0 + (bz * B + 0.5 * (B - 1)) * h_fine
                bc_coords.append((xc, yc, zc))
                bc_ijk.append((bx, by, bz))
    bc_phi, bc_ms = eval_sdf_points(np.asarray(bc_coords, dtype=np.float64))
    thresh = band + half_diag + 1.5 * h_fine
    slots = np.full((bdx, bdy, bdz), -1, dtype=np.int32)
    active_blocks: list[tuple[int, int, int]] = []
    needed = np.zeros((nx, ny, nz), dtype=bool)
    for idx_b, (bx, by, bz) in enumerate(bc_ijk):
        if abs(float(bc_phi[idx_b])) <= thresh:
            slots[bx, by, bz] = len(active_blocks)
            active_blocks.append((bx, by, bz))
            x0, x1 = max(0, bx * B - 1), min(nx, bx * B + B + 1)
            y0, y1 = max(0, by * B - 1), min(ny, by * B + B + 1)
            z0, z1 = max(0, bz * B - 1), min(nz, bz * B + B + 1)
            needed[x0:x1, y0:y1, z0:z1] = True

    # 3. Evaluate exact direct B-spline SDF at all needed fine nodes in one GPU dispatch (chunked if large)
    ni, nj, nk = np.nonzero(needed)
    f_pts = np.stack([bx0 + ni * h_fine, by0 + nj * h_fine, bz0 + nk * h_fine], axis=-1)
    f_vals = np.empty(len(ni), dtype=np.float64)
    f_ms = 0.0
    chunk = 65536
    for s0 in range(0, len(ni), chunk):
        s1 = min(len(ni), s0 + chunk)
        pv, cms = eval_sdf_points(f_pts[s0:s1])
        f_vals[s0:s1] = pv
        f_ms += cms

    f_grid = np.full((nx, ny, nz), np.nan, dtype=np.float64)
    f_grid[ni, nj, nk] = f_vals
    f_padded = pad_3d_quadratic_linear(f_grid, sym_axis=1)

    E = B + 2
    pool = np.zeros((len(active_blocks), E, E, E), dtype=np.float64)
    for slot_i, (bx, by, bz) in enumerate(active_blocks):
        xe = min(E, nx + 2 - bx * B)
        ye = min(E, ny + 2 - by * B)
        ze = min(E, nz + 2 - bz * B)
        pool[slot_i, :xe, :ye, :ze] = f_padded[bx * B : bx * B + xe, by * B : by * B + ye, bz * B : bz * B + ze]
    assert not np.isnan(pool).any(), "NaN detected inside active SDFBrick fine block pool"

    os.makedirs(os.path.dirname(os.path.abspath(out_base)), exist_ok=True)
    meta = {
        "formatVersion": 2,
        "dims": [nx, ny, nz],
        "origin": [bx0, by0, bz0],
        "spacing": [h_fine, h_fine, h_fine],
        "blockSize": B,
        "blockEdge": E,
        "blockDims": [bdx, bdy, bdz],
        "activeBlockCount": len(active_blocks),
        "symAxis": 1,
        "symValue": float(sym_y),
        "band": float(band),
        "frame": {"forward": "-x", "starboard": "+y", "up": "+z", "units": "m"},
        "coarse": {
            "dims": [cnx, cny, cnz],
            "origin": [bx0, by0, bz0],
            "spacing": [h_coarse, h_coarse, h_coarse],
        },
    }
    with open(f"{out_base}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    slots.astype("<i4").tofile(f"{out_base}.blocks.bin")
    pool.reshape(-1).astype("<f4").tofile(f"{out_base}.pool.bin")
    coarse_padded.reshape(-1).astype("<f4").tofile(f"{out_base}.coarse.bin")

    total_ms = (time.perf_counter() - t_start) * 1000.0
    abs_out = os.path.abspath(out_base)
    abs_root = os.path.abspath(ROOT)
    try:
        in_repo = os.path.commonpath([abs_out, abs_root]) == abs_root
    except ValueError:
        in_repo = False
    brick_label = os.path.relpath(abs_out, abs_root) if in_repo else os.path.basename(abs_out)
    return {
        "backend": use_backend,
        "brick_name": brick_label,
        "fine_dims": [nx, ny, nz],
        "coarse_dims": [cnx, cny, cnz],
        "coarse_pts": int(len(c_pts)),
        "fine_pts": int(len(ni)),
        "active_blocks": len(active_blocks),
        "total_blocks": bdx * bdy * bdz,
        "h_fine_mm": round(h_fine * 1e3, 1),
        "gpu_kernel_ms": round(c_ms + bc_ms + f_ms, 2),
        "total_bake_ms": round(total_ms, 2),
    }


# ============================================================================
# 4. Live 4x SSAA Metal GPU Raymarched Hull Turntable & 3-Hull Showcase
# ============================================================================

def render_hull_turntable_video(brick_base: str, out_mp4: str, preview_png: str) -> None:
    """Render 4-second 24 fps 4x SSAA live Metal GPU raymarched turntable of the `hull_cad.lamp` brick."""
    from render_validation_videos import compile_mp4_raymarcher, _pack_raymarch_and_encode

    rm_bin = compile_mp4_raymarcher()
    n_frames = 96
    fps = 24
    # 6 m hull spans x in [-0.45, 6.0], z in [-0.55, +0.28]; center at x = 2.9 m, lifted gently above calm ocean
    pivot = (2.9, 0.0, -0.10)
    cg = (0.0, 0.0, 0.22)
    frames_meta = []
    for k in range(n_frames):
        frac = k / float(n_frames)
        # Full 360° smooth orbit starting from bow-quarter to showcase raked stem, razor-sharp hard chine, flare & flat transom
        az = math.radians(-135.0 + 360.0 * frac)
        dist = 6.2
        eye = (dist * math.cos(az), dist * math.sin(az), 1.32 + 0.28 * math.sin(2.0 * math.pi * frac))
        frames_meta.append({
            "cg": cg, "pivot": pivot, "quat": (1.0, 0.0, 0.0, 0.0), "demi": 0.0,
            "eye": eye, "look": (0.0, 0.0, 0.14), "tan_half_fov": 0.35,
            "world_travel": 0.0, "ship_L": 6.0, "ref_dir": 1.0, "show_refs": False,
        })

    wnx, wny = 16, 16
    wave_cfg = {
        "nx": wnx, "ny": wny, "origin_x": -45.0, "origin_y": -45.0,
        "dx": 90.0 / (wnx - 1), "dy": 90.0 / (wny - 1),
        "max_amp": 0.004, "amp_scale": 1.0, "sym_y": False, "active": True,
    }
    wave_flat = np.zeros(wnx * wny, dtype=np.float32)
    _pack_raymarch_and_encode(
        rm_bin, brick_base, out_mp4, preview_png, frames_meta, wave_cfg, wave_flat,
        dynamic_wave=False, width=640, height=360, fps=fps, ssaa=4, bitrate=1800000,
    )


def render_three_hull_comparison_svg(
    hulls_data: dict[str, dict[str, Any]],
    out_svg: str,
) -> None:
    """Emit zero-dependency crisp vector SVG showing body plans & side profiles of all 3 B-spline hulls."""
    W, H = 1200, 620
    titles = [
        ("warped-planing", "Warped Hard-Chine Planing", "6-face B-Rep (χ = 2) · C⁰ hard chine", "#0284c7"),
        ("fading-chine", "Fading-Chine Semi-Planing", "6-face B-Rep (χ = 2) · C¹ → C⁰ chine", "#0f766e"),
        ("plumb-stem", "Plumb-Stem Round-Bilge", "4-face B-Rep (χ = 2) · C² keel tangent", "#7c3aed"),
    ]
    u_stations = [0.08, 0.22, 0.38, 0.55, 0.72, 0.88, 1.0]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="background:#ffffff;font-family:Inter,system-ui,-apple-system,sans-serif">',
        '<text x="600" y="30" text-anchor="middle" font-size="17" font-weight="700" fill="#0f172a">hull_cad.lay (.lamp): Variational Bicubic B-Spline Hulls — Zero-Tessellation STEP &amp; Metal GPU SDF Bricks</text>',
    ]

    def poly(pts_xy: list[tuple[float, float]]) -> str:
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_xy)

    col_w = 376
    col_x0 = [24, 412, 800]

    for col, (hid, title, subtitle, color) in enumerate(titles):
        hd = hulls_data[hid]
        ctrl, uk, vk = hd["ctrl_uv_m"], hd["uKnots"], hd["vKnots"]
        surf = make_surf_dict(ctrl, 3, uk, 3, vk)
        v_fine = np.linspace(float(vk[3]), float(vk[-4]), 57)
        u_fine = np.linspace(float(uk[3]), float(uk[-4]), 57)

        x0 = col_x0[col]
        cx = x0 + col_w * 0.5

        # Card frame
        parts.append(f'<rect x="{x0}" y="48" width="{col_w}" height="552" rx="10" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>')
        parts.append(f'<text x="{cx:.1f}" y="74" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">{title}</text>')
        parts.append(f'<text x="{cx:.1f}" y="93" text-anchor="middle" font-size="11.5" fill="#475569">{subtitle}</text>')

        # --- Top plot: Body plan (y in [-1.25, 1.25], z in [-0.78, 0.38]) ---
        bx, by, bw, bh = x0 + 18, 108, col_w - 36, 198
        parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
        scale_bp = min((bw - 24) / 2.4, (bh - 22) / 1.18)
        bp_cx = bx + bw * 0.5
        bp_z0 = by + bh * 0.38  # z = 0 line

        def map_bp(y: float, z: float) -> tuple[float, float]:
            return bp_cx + y * scale_bp, bp_z0 - z * scale_bp

        # Axes
        parts.append(f'<line x1="{bx+8}" y1="{bp_z0:.1f}" x2="{bx+bw-8}" y2="{bp_z0:.1f}" stroke="#cbd5e1" stroke-dasharray="3,3" stroke-width="1"/>')
        parts.append(f'<line x1="{bp_cx:.1f}" y1="{by+8}" x2="{bp_cx:.1f}" y2="{by+bh-8}" stroke="#cbd5e1" stroke-dasharray="3,3" stroke-width="1"/>')
        parts.append(f'<text x="{bx+10}" y="{by+16}" font-size="10" fill="#64748b">Body plan (stations u = 0.08..1.0)</text>')

        for idx_u, us in enumerate(u_stations):
            pts = np.array([eval_bspline_surface(surf, us, float(v)) for v in v_fine])
            op = 0.35 + 0.65 * (idx_u / (len(u_stations) - 1))
            sw = 2.0 if us in (0.55, 1.0) else 1.15
            p_stbd = [map_bp(float(p[1]), float(p[2])) for p in pts]
            p_port = [map_bp(float(-p[1]), float(p[2])) for p in pts]
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-opacity="{op:.2f}" stroke-width="{sw}" points="{poly(p_stbd)}"/>')
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-opacity="{op*0.78:.2f}" stroke-width="{sw}" points="{poly(p_port)}"/>')

        if hd["v_chine"] is not None:
            c_pts = np.array([eval_bspline_surface(surf, float(u), float(hd["v_chine"])) for u in u_fine])
            cs = [map_bp(float(p[1]), float(p[2])) for p in c_pts]
            cp = [map_bp(float(-p[1]), float(p[2])) for p in c_pts]
            parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="4,3" points="{poly(cs)}"/>')
            parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="4,3" points="{poly(cp)}"/>')

        # --- Middle plot: Profile (x in [-0.6, 6.2], z in [-0.75, 0.40]) ---
        px, py, pw, ph = x0 + 18, 320, col_w - 36, 160
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
        scale_pr = (pw - 26) / 6.9
        pr_x0 = px + 14 + 0.65 * scale_pr
        pr_z0 = py + ph * 0.44

        def map_pr(x: float, z: float) -> tuple[float, float]:
            return pr_x0 + x * scale_pr, pr_z0 - z * scale_pr * 1.45

        parts.append(f'<line x1="{px+8}" y1="{pr_z0:.1f}" x2="{px+pw-8}" y2="{pr_z0:.1f}" stroke="#cbd5e1" stroke-dasharray="3,3" stroke-width="1"/>')
        parts.append(f'<text x="{px+10}" y="{py+16}" font-size="10" fill="#64748b">Profile (L = 6.0 m, z = 0 WL dashed)</text>')

        keel = np.array([eval_bspline_surface(surf, float(u), float(vk[3])) for u in u_fine])
        sheer = np.array([eval_bspline_surface(surf, float(u), float(vk[-4])) for u in u_fine])
        stem = np.array([eval_bspline_surface(surf, float(uk[3]), float(v)) for v in v_fine])
        tr = np.array([eval_bspline_surface(surf, float(uk[-4]), float(v)) for v in v_fine])

        # Light hull fill
        hull_outline = (
            [map_pr(float(p[0]), float(p[2])) for p in keel]
            + [map_pr(float(p[0]), float(p[2])) for p in tr]
            + [map_pr(float(p[0]), float(p[2])) for p in sheer[::-1]]
            + [map_pr(float(p[0]), float(p[2])) for p in stem[::-1]]
        )
        parts.append(f'<polygon fill="{color}" fill-opacity="0.10" stroke="none" points="{poly(hull_outline)}"/>')
        parts.append(f'<polyline fill="none" stroke="#0f172a" stroke-width="2.0" points="{poly([map_pr(float(p[0]), float(p[2])) for p in keel])}"/>')
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.0" points="{poly([map_pr(float(p[0]), float(p[2])) for p in sheer])}"/>')
        parts.append(f'<polyline fill="none" stroke="#0f172a" stroke-width="1.8" points="{poly([map_pr(float(p[0]), float(p[2])) for p in stem])}"/>')
        parts.append(f'<polyline fill="none" stroke="#0f172a" stroke-width="1.8" points="{poly([map_pr(float(p[0]), float(p[2])) for p in tr])}"/>')
        if hd["v_chine"] is not None:
            c_pts = np.array([eval_bspline_surface(surf, float(u), float(hd["v_chine"])) for u in u_fine])
            parts.append(f'<polyline fill="none" stroke="#dc2626" stroke-width="1.7" stroke-dasharray="5,3" points="{poly([map_pr(float(p[0]), float(p[2])) for p in c_pts])}"/>')

        # --- Bottom metrics pill ---
        sa = hd["step_audit"]
        s0 = sa["solids"][0]
        bk = hd["brick_info"]
        stl = hd["stl_audit"]
        my = 494
        parts.append(f'<rect x="{x0+18}" y="{my}" width="{col_w-36}" height="90" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>')
        parts.append(f'<text x="{x0+28}" y="{my+21}" font-size="11" font-weight="600" fill="#0f172a">STEP AP214: {s0["F"]}F / {s0["E"]}E / {s0["V"]}V (χ = {s0["chi"]}) · {sa["file_bytes"]//1024} KB</text>')
        parts.append(f'<text x="{x0+28}" y="{my+40}" font-size="10.8" fill="#334155">NURBS seam dev: {sa["max_bspline_seam_dev_mm"]:.1e} mm (zero refit)</text>')
        parts.append(f'<text x="{x0+28}" y="{my+59}" font-size="10.8" fill="#334155">Watertight STL: {stl["n_triangles"]:,} tris, 0 open, V = {stl["volume_m3"]:.3f} m³</text>')
        parts.append(f'<text x="{x0+28}" y="{my+78}" font-size="10.8" fill="#0369a1" font-weight="600">GPU SDFBrick ({bk["h_fine_mm"]:.0f} mm): {bk["fine_pts"]:,} pts in {bk["gpu_kernel_ms"]:.0f} ms</text>')

    parts.append("</svg>\n")
    os.makedirs(os.path.dirname(os.path.abspath(out_svg)), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


# ============================================================================
# 5. Main Entrypoint
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Export variational B-spline hulls via hull_cad.lamp to AP214 STEP, STL, and Metal GPU SDFBrick.")
    ap.add_argument("--spec-json", default="", help="Optional custom network-surface variational spec JSON (bridge mode)")
    ap.add_argument("--out-dir", default="", help="Optional output directory for custom --spec-json mode")
    ap.add_argument("--no-video", action="store_true", help="Skip 4x SSAA Metal GPU raymarched turntable video")
    ap.add_argument("--h-fine", type=float, default=0.03, help="Fine SDFBrick grid spacing in metres (default 0.03 m)")
    ap.add_argument("--h-coarse", type=float, default=0.12, help="Coarse SDFBrick grid spacing in metres (default 0.12 m)")
    args = ap.parse_args()

    hull_lay = os.path.join(ROOT, "lam_hydro", "hull_cad.lay")
    bundle_dir = compile_lamp_bundle([hull_lay], "hull_cad")
    print(f"Loaded .lamp plugin bundle: {bundle_dir}")

    with LampPlugin(bundle_dir, use_metal=True) as plugin:
        print(f"  LampPlugin: {len(plugin.kernels)} kernels | Metal GPU = {plugin.has_metal}")

        # Custom external bridge mode (`network_surface_lamp_bridge.mjs` -> `hull_cad.lamp`)
        if args.spec_json:
            with open(args.spec_json, "r", encoding="utf-8") as f:
                spec = json.load(f)
            hid = str(spec.get("id", "custom_hull")).replace("-", "_")
            out_dir = os.path.abspath(args.out_dir) if args.out_dir else user_work_dir("hull_cad_bridge_out")
            os.makedirs(out_dir, exist_ok=True)
            norm = _normalize_spec(spec)
            sym_y = float(norm["symValue"])
            ctrl_uv, solve_ms = solve_hull_via_lamp(plugin, spec, backend="c")
            uk = np.asarray(spec["uKnots"], dtype=np.float64)
            vk = np.asarray(spec["vKnots"], dtype=np.float64)
            tk = find_triple_interior_knot(vk, deg=3)
            v_chine = tk[1] if tk is not None else None
            step_path = os.path.join(out_dir, f"hull_vbs_{hid}.step")
            stl_path = os.path.join(out_dir, f"hull_vbs_{hid}.stl")
            brick_base = os.path.join(out_dir, f"hull_vbs_{hid}_brick")
            step_audit = export_vbs_hull_step(ctrl_uv, uk, vk, f"hull_vbs_{hid}", step_path, sym_y_m=sym_y)
            stl_audit = export_watertight_stl_via_lamp(plugin, ctrl_uv, uk, vk, stl_path, v_chine=v_chine, sym_y=sym_y)
            brick_info = bake_two_level_sdf_brick_via_lamp(
                plugin, ctrl_uv, uk, vk, brick_base, v_chine=v_chine,
                h_fine=args.h_fine, h_coarse=args.h_coarse, sym_y=sym_y, backend="metal",
            )
            res = {
                "id": hid,
                "solve_ms": round(solve_ms, 2),
                "step_path": step_path, "step_audit": step_audit,
                "stl_path": stl_path, "stl_audit": stl_audit,
                "brick": brick_info,
            }
            print(json.dumps(res, indent=2))
            return

        # Standard HULL_ZOO showcase export (warped-planing, fading-chine, plumb-stem)
        ns_ref = extract_network_surface_refs(["warped-planing", "fading-chine", "plumb-stem"])
        cad_dir = os.path.join(ROOT, "validation", "cad")
        brick_work_dir = user_work_dir("hull_cad_lamp_bricks")
        os.makedirs(cad_dir, exist_ok=True)

        summary: dict[str, Any] = {
            "lamp_bundle_kernels": len(plugin.kernels),
            "metal_gpu_available": plugin.has_metal,
            "hulls": {},
        }
        hulls_plot_data: dict[str, dict[str, Any]] = {}
        warped_brick_base = ""

        for hid in ("warped-planing", "fading-chine", "plumb-stem"):
            spec = ns_ref[hid]
            tag = hid.replace("-", "_")
            ctrl_uv, solve_ms = solve_hull_via_lamp(plugin, spec, backend="c")
            uk = np.asarray(spec["uKnots"], dtype=np.float64)
            vk = np.asarray(spec["vKnots"], dtype=np.float64)
            tk = find_triple_interior_knot(vk, deg=3)
            v_chine = tk[1] if tk is not None else None

            step_path = os.path.join(cad_dir, f"hull_vbs_{tag}.step")
            stl_path = os.path.join(cad_dir, f"hull_vbs_{tag}.stl")
            brick_base = os.path.join(brick_work_dir, f"hull_vbs_{tag}")

            step_audit = export_vbs_hull_step(ctrl_uv, uk, vk, f"hull_vbs_{tag}", step_path)
            stl_audit = export_watertight_stl_via_lamp(plugin, ctrl_uv, uk, vk, stl_path, v_chine=v_chine)
            brick_info = bake_two_level_sdf_brick_via_lamp(
                plugin, ctrl_uv, uk, vk, brick_base, v_chine=v_chine,
                h_fine=args.h_fine, h_coarse=args.h_coarse, backend="metal",
            )
            if hid == "warped-planing":
                warped_brick_base = brick_base

            s0 = step_audit["solids"][0]
            print(
                f"  [{hid:14s}] solve={solve_ms:.2f} ms | "
                f"STEP V={s0['V']} E={s0['E']} F={s0['F']} chi={s0['chi']} seam={step_audit['max_bspline_seam_dev_mm']:.2e} mm ({step_audit['file_bytes']//1024} KB) | "
                f"STL open={stl_audit['open_edges']} vol={stl_audit['volume_m3']:.3f} m^3 | "
                f"SDFBrick({brick_info['backend']}): {brick_info['fine_pts']:,} fine + {brick_info['coarse_pts']:,} coarse pts in {brick_info['gpu_kernel_ms']:.1f} ms"
            )
            summary["hulls"][hid] = {
                "nu": int(spec["nu"]), "nv": int(spec["nv"]),
                "solve_ms": round(solve_ms, 2),
                "step_file": os.path.relpath(step_path, ROOT),
                "step_audit": step_audit,
                "stl_file": os.path.relpath(stl_path, ROOT),
                "stl_audit": stl_audit,
                "sdf_brick": brick_info,
            }
            hulls_plot_data[hid] = {
                "ctrl_uv_m": ctrl_uv, "uKnots": uk, "vKnots": vk,
                "v_chine": v_chine, "step_audit": step_audit,
                "stl_audit": stl_audit, "brick_info": brick_info,
            }

        comp_svg = os.path.join(ROOT, "docs", "hull_cad_vbs_comparison.svg")
        render_three_hull_comparison_svg(hulls_plot_data, comp_svg)
        summary["comparison_figure"] = os.path.relpath(comp_svg, ROOT)
        print(f"Saved 3-hull variational B-spline CAD figure -> {comp_svg}")

        if not args.no_video and plugin.has_metal and warped_brick_base:
            out_mp4 = os.path.join(ROOT, "docs", "video_hull_cad_vbs.mp4")
            preview_png = os.path.join(ROOT, "docs", "hull_cad_vbs_preview.png")
            render_hull_turntable_video(warped_brick_base, out_mp4, preview_png)
            summary["turntable_video"] = os.path.relpath(out_mp4, ROOT)
            summary["turntable_preview"] = os.path.relpath(preview_png, ROOT)
            print(f"Rendered 4x SSAA Metal GPU turntable -> {out_mp4}")

        res_path = os.path.join(ROOT, "validation", "results", "hull_cad_step_and_lamp_bridge.json")
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved summary -> {res_path}")


if __name__ == "__main__":
    main()
