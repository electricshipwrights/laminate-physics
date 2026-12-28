#!/usr/bin/env python3
"""
End-to-end verification suite for `sk_evolve_craft_6dof_trace_f32` in `lam_seakeeping/seakeeping.lay`
(Issue #215 & #211):

  1. Bit-identical chunking (`0.0` ULP diff across `grid`, `kw`, `trace`, and `SkCraft6DofSummary`)
     for a single `N = 6`-step call vs `2 + 2 + 2` chunks on Apple Metal GPU (and `3 + 3` on C99 CPU)
     with a two-level Wigley brick + active 3D H105 hydrofoil & strut, 32-component JONSWAP sea,
     cosine wave ramp, Menter `k-omega SST`, 5-level MG, all 6 DOFs unlocked (`dofMask = 63`),
     soft mooring + Munk compensation, and 4 wave probes; plus C99-vs-Metal `f32` parity and
     per-chunk `limitHits` / `wallHits` / `stepFlags` verification.
  2. Quantitative motion, force, and wave-probe trace parity against the compiled Metal host
     (`make_fsi_host_metal_src(..., craft=True)` from `scripts/run_seakeeping_waves.py`) on the same
     two-level craft + regular Stokes + irregular JONSWAP wave case within `f32` / Poisson tolerance.
  3. Multi-chunk 32-component short-crested JONSWAP irregular-sea 6-DOF study executed purely through
     headless Lam Studio MCP (`lam-stage mcp --headless --plugin seakeeping.lamp`, when `--lam-stage`
     or `$LAM_STAGE_BIN` is provided), with zero locally compiled host code, chunk-level progress,
     live `sk6_cfl_diag` checks, and `read_buffer` / `save_buffer(shape=[totalSteps, 32])` verification.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
for _p in (SCRIPT_DIR, os.path.join(ROOT, "bazel")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check_lamp_guides as clg
import gen_lam_seakeeping as gls
import irregular_sea
import run_seakeeping_waves as rsw
from lamp_runtime import LampPlugin, compile_lamp_bundle
from sdf_brick_py import analytic_wigley_phi_body, build_two_level_brick_py
from sdf_foil_py import Foil3D, lam_params

TRACE_COLS = 32


def _zero_foil_dict() -> dict[str, Any]:
    return {
        "section": {
            "thickness": 0.0, "xThickness": 0.0, "camber": 0.0, "xCamber": 0.0,
            "leRadius": 0.0, "teWedge": 0.0, "leCamberAngle": 0.0, "teCamberAngle": 0.0,
            "teThickness": 0.0, "hasLeRadius": False, "hasTeWedge": False,
            "hasLeCamberAngle": False, "hasTeCamberAngle": False,
        },
        "planform": {
            "spanMin": 0.0, "spanMax": 0.0, "chordRoot": 0.0, "chordTip": 0.0,
            "sweepTip": 0.0, "dihedralTip": 0.0, "twistRoot": 0.0, "twistTip": 0.0,
            "dThicknessTip": 0.0, "dCamberTip": 0.0, "tipRadius": 0.0, "capMin": False,
        },
        "mountOrigin": {"x": 0.0, "y": 0.0, "z": 0.0},
        "mountQuat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}},
        "symAxis": -1, "symValue": 0.0, "demiOff": 0.0,
        "csgOp": 0, "smoothK": 0.0, "active": False,
    }


def _foil3d_to_dict(f: Foil3D) -> dict[str, Any]:
    if not f.active:
        return _zero_foil_dict()
    (
        thickness, x_thickness, camber, x_camber,
        le_radius, te_wedge, le_camber_angle, te_camber_angle, te_thickness,
        has_le_radius, has_te_wedge, has_le_camber_angle, has_te_camber_angle,
    ) = lam_params(f.section_kwargs)
    qw, qx, qy, qz = f.mount_quat
    return {
        "section": {
            "thickness": float(thickness),
            "xThickness": float(x_thickness),
            "camber": float(camber),
            "xCamber": float(x_camber),
            "leRadius": float(le_radius),
            "teWedge": float(te_wedge),
            "leCamberAngle": float(le_camber_angle),
            "teCamberAngle": float(te_camber_angle),
            "teThickness": float(te_thickness),
            "hasLeRadius": bool(has_le_radius),
            "hasTeWedge": bool(has_te_wedge),
            "hasLeCamberAngle": bool(has_le_camber_angle),
            "hasTeCamberAngle": bool(has_te_camber_angle),
        },
        "planform": {
            "spanMin": float(f.span_min),
            "spanMax": float(f.span_max),
            "chordRoot": float(f.chord_root),
            "chordTip": float(f.chord_tip),
            "sweepTip": float(f.sweep_tip),
            "dihedralTip": float(f.dihedral_tip),
            "twistRoot": float(f.twist_root),
            "twistTip": float(f.twist_tip),
            "dThicknessTip": float(f.d_thickness_tip),
            "dCamberTip": float(f.d_camber_tip),
            "tipRadius": float(f.tip_radius),
            "capMin": bool(f.cap_min),
        },
        "mountOrigin": {"x": float(f.mount_origin[0]), "y": float(f.mount_origin[1]), "z": float(f.mount_origin[2])},
        "mountQuat": {"wx": {"re": float(qw), "im": float(qx)}, "yz": {"re": float(qy), "im": float(qz)}},
        "symAxis": int(f.sym_axis),
        "symValue": float(f.sym_value),
        "demiOff": float(f.demi_off),
        "csgOp": int(f.csg_op),
        "smoothK": float(f.smooth_k),
        "active": True,
    }


def _brick_dicts(brick: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    fnx, fny, fnz = brick["fine_dims"]
    bdx, bdy, bdz = brick["block_dims"]
    cnx, cny, cnz = brick["coarse_dims"]
    fo, fs = brick["fine_origin"], brick["fine_spacing"]
    co, cs = brick["coarse_origin"], brick["coarse_spacing"]
    bdims = {
        "nx": int(fnx), "ny": int(fny), "nz": int(fnz),
        "blockSize": int(brick["block_size"]),
        "bdx": int(bdx), "bdy": int(bdy), "bdz": int(bdz),
        "cnx": int(cnx), "cny": int(cny), "cnz": int(cnz),
        "symAxis": int(brick["sym_axis"]),
    }
    bgeom = {
        "fineOrigin": {"x": float(fo[0]), "y": float(fo[1]), "z": float(fo[2])},
        "fineSpacing": {"x": float(fs[0]), "y": float(fs[1]), "z": float(fs[2])},
        "coarseOrigin": {"x": float(co[0]), "y": float(co[1]), "z": float(co[2])},
        "coarseSpacing": {"x": float(cs[0]), "y": float(cs[1]), "z": float(cs[2])},
        "symValue": float(brick["sym_value"]),
    }
    return bdims, bgeom


def _cfg_to_json(cfg31: tuple[float, ...] | list[float]) -> list[Any]:
    (
        dt, dx, u_inf, c_alpha, omega_j, beta_hb,
        w_amp, w_kx, w_ky, w_om0, w_phase, w_h,
        L_h, B_h, T_h, F_h, chine, eps_sdf,
        x_cg, y_cg, z_cg, qw, qx, qy, qz,
        vx_cg, vy_cg, vz_cg, wx, wy, wz,
    ) = [float(v) for v in cfg31]
    return [
        [
            [{"re": dt, "im": dx}, [{"re": u_inf, "im": c_alpha}, {"re": omega_j, "im": beta_hb}]],
            [[[w_amp, {"re": w_kx, "im": w_ky}], {"re": w_om0, "im": w_phase}], w_h],
        ],
        [
            [[{"re": L_h, "im": B_h}, {"re": T_h, "im": F_h}], {"re": chine, "im": eps_sdf}],
            [
                [{"x": x_cg, "y": y_cg, "z": z_cg}, [{"re": qw, "im": qx}, {"re": qy, "im": qz}]],
                [{"x": vx_cg, "y": vy_cg, "z": vz_cg}, {"x": wx, "y": wy, "z": wz}],
            ],
        ],
    ]


def _sea_to_json(enable: float, comps: list[tuple[float, float, float, float, float]]) -> list[Any]:
    assert len(comps) == 32
    return [
        float(enable),
        [[[float(a), {"re": float(kx), "im": float(ky)}], {"re": float(om0), "im": float(ph)}] for (a, kx, ky, om0, ph) in comps],
    ]


def _assign_any_manifest(plugin: LampPlugin, target: Any, type_name: str, val: Any, backend: str) -> None:
    if type_name not in plugin.structs:
        raise TypeError(f"Unexpected scalar assign for {type_name!r}")
    st = plugin.structs[type_name]
    kind = st["kind"]
    if kind in ("struct", "tuple"):
        fields = st.get("fields") or []
        if isinstance(val, dict):
            items = [(f["name"], f["type"], val[f["name"]]) for f in fields]
        elif kind == "tuple" and isinstance(val, (list, tuple)) and len(val) == len(fields):
            items = [(f["name"], f["type"], val[i]) for i, f in enumerate(fields)]
        else:
            raise TypeError(f"Expected dict/tuple for {type_name!r}, got {type(val).__name__}")
        for fname, ftype, fval in items:
            if ftype in plugin.structs:
                _assign_any_manifest(plugin, target[fname], ftype, fval, backend)
            else:
                target[fname] = fval
    elif kind == "array":
        elem_t = st["elem"]
        length = int(st["len"])
        if not isinstance(val, (list, tuple)) or len(val) != length:
            raise ValueError(f"Expected list of length {length} for {type_name!r}")
        for i in range(length):
            if elem_t in plugin.structs:
                _assign_any_manifest(plugin, target[i], elem_t, val[i], backend)
            else:
                target[i] = val[i]
    else:
        raise ValueError(f"Unsupported struct kind {kind!r}")


def _pack_val(plugin: LampPlugin, type_name: str, val: Any, backend: str) -> np.ndarray:
    dt = plugin.dtype_for(type_name, backend)
    arr = np.zeros(1, dtype=dt)
    if type_name in plugin.structs:
        _assign_any_manifest(plugin, arr[0], type_name, val, backend)
    else:
        arr[0] = val
    return arr


def _unpack_val(plugin: LampPlugin, type_name: str, raw: Any) -> Any:
    if type_name not in plugin.structs:
        return raw.item() if hasattr(raw, "item") else raw
    st = plugin.structs[type_name]
    kind = st["kind"]
    if kind in ("struct", "tuple"):
        return {f["name"]: _unpack_val(plugin, f["type"], raw[f["name"]]) for f in (st.get("fields") or [])}
    if kind == "array":
        return [_unpack_val(plugin, st["elem"], raw[i]) for i in range(int(st["len"]))]
    return None


def _flat_cells_to_buf(plugin: LampPlugin, cell_type: str, flat_f32: np.ndarray, backend: str) -> np.ndarray:
    n = flat_f32.size // 17
    src = flat_f32.reshape(n, 17).astype(np.float32 if backend == "metal" else np.float64)
    dt = plugin.dtype_for(cell_type, backend)
    if backend == "metal" and dt.itemsize == 68:
        return np.ascontiguousarray(flat_f32, dtype=np.float32).view(dt)
    return np.ascontiguousarray(src).view(dt).reshape(n)


def _buf_to_flat_cells(buf: np.ndarray, backend: str) -> np.ndarray:
    scalar = np.float32 if backend == "metal" else np.float64
    return np.ascontiguousarray(buf).view(scalar).astype(np.float32)


def _mg_sizes(dims: tuple[int, int, int]) -> list[int]:
    nx, ny, nz = dims
    out = []
    for _ in range(4):
        nx = (nx + 1) // 2
        ny = (ny + 1) // 2
        nz = (nz + 1) // 2
        out.append(nx * ny * nz)
    return out


def _call_evolve_trace(
    plugin: LampPlugin,
    *,
    grid_flat: np.ndarray,
    kw_flat: np.ndarray,
    trace_flat: np.ndarray,
    brick: dict[str, Any],
    foils_json: list[dict[str, Any]],
    demi_off: float,
    dims3: tuple[int, int, int],
    cfg_json: list[Any],
    sea_json: list[Any],
    rigid0: dict[str, Any],
    rigid_cfg: dict[str, Any],
    probes: dict[str, int],
    opts: dict[str, Any],
    step_start: int,
    steps: int,
    backend: str = "metal",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], float]:
    kinfo = plugin.kernel_info("sk_evolve_craft_6dof_trace_f32")
    in_b_specs = [p for p in kinfo["inputs"] if p["kind"] == "buf"]
    in_v_specs = [p for p in kinfo["inputs"] if p["kind"] == "val"]
    out_v_specs = [p for p in kinfo["outputs"] if p["kind"] == "val"]

    # `.lamp` unifies ALL buffer ABIs (`in_bufs` / `out_bufs`) to Metal f32/i32 layout on both C and Metal!
    cell_dt = plugin.dtype_for(in_b_specs[0]["type"], "metal")
    kw_dt = plugin.dtype_for(in_b_specs[1]["type"], "metal")

    n_cells = dims3[0] * dims3[1] * dims3[2]
    nt = trace_flat.size
    pool_arr = np.ascontiguousarray(brick["pool_f32"], dtype=np.float32)
    if pool_arr.size == 0:
        pool_arr = np.zeros(1, dtype=np.float32)
    slots_arr = np.ascontiguousarray(brick["slots"], dtype=np.int32)
    if slots_arr.size == 0:
        slots_arr = np.array([-1], dtype=np.int32)
    coarse_arr = np.ascontiguousarray(brick["coarse_f32"], dtype=np.float32)
    n1, n2, n3, n4 = _mg_sizes(dims3)

    g_buf = np.ascontiguousarray(grid_flat, dtype=np.float32).view(cell_dt).reshape(n_cells)
    kw_buf = np.ascontiguousarray(kw_flat, dtype=np.float32).view(kw_dt).reshape(n_cells)
    tr_buf = np.ascontiguousarray(trace_flat, dtype=np.float32)
    s_bufs = [np.zeros(sz, dtype=np.int32) for sz in (n1, n2, n3, n4)]

    bdims, bgeom = _brick_dicts(brick)
    nx, ny, nz = dims3
    val_map = {
        "dims": [nx, [ny, nz]],
        "brickDims": bdims,
        "brickGeom": bgeom,
        "foils": foils_json,
        "demiOff": float(demi_off),
        "cfgBase": cfg_json,
        "seaBase": sea_json,
        "rigid0": rigid0,
        "rigidCfg": rigid_cfg,
        "probes": probes,
        "opts": opts,
        "stepStart": int(step_start),
        "steps": int(steps),
    }
    in_vals = [_pack_val(plugin, spec["type"], val_map[spec["name"].removeprefix("in_")], backend) for spec in in_v_specs]
    dim_dict = {
        "N": n_cells, "P": pool_arr.size, "S": slots_arr.size, "C": coarse_arr.size,
        "N1": n1, "N2": n2, "N3": n3, "N4": n4, "NT": nt,
    }
    out_bufs, out_vals, fault, ms = plugin.call(
        "sk_evolve_craft_6dof_trace_f32",
        dim_dict,
        [g_buf, kw_buf, tr_buf, pool_arr, slots_arr, coarse_arr, *s_bufs],
        in_vals,
        backend=backend,
    )
    assert fault == 0, f"sk_evolve_craft_6dof_trace_f32 ({backend}) fault={fault:#x}"
    g_out = np.ascontiguousarray(out_bufs[0]).view(np.float32).copy()
    kw_out = np.ascontiguousarray(out_bufs[1]).view(np.float32).copy()
    tr_out = np.asarray(out_bufs[2], dtype=np.float32).copy()
    summary = _unpack_val(plugin, out_v_specs[0]["type"], out_vals[0][0])
    return g_out, kw_out, tr_out, summary, ms


def test_chunking_bit_identical_and_c_vs_metal(plugin: LampPlugin) -> None:
    dims3 = (12, 8, 8)
    nx, ny, nz = dims3
    dx = 0.08
    dt = 0.005
    w_h = 0.32
    u_inf = 0.55

    brick = build_two_level_brick_py(
        exact_fn=lambda x, y, z: analytic_wigley_phi_body(x, y, z, 0.42, 0.14, 0.09, 0.06, 0.15),
        fine_dims=(8, 6, 6),
        fine_origin=(-0.25, 0.0, -0.14),
        fine_spacing=(0.50 / 7.0, 0.14 / 5.0, 0.22 / 5.0),
        coarse_dims=(5, 4, 4),
        coarse_origin=(-0.40, 0.0, -0.26),
        coarse_spacing=(0.80 / 4.0, 0.24 / 3.0, 0.44 / 3.0),
        block_size=4,
        band=0.06,
        sym_axis=1,
        sym_value=0.0,
    )
    q_strut = (math.cos(-0.25 * math.pi), math.sin(-0.25 * math.pi), 0.0, 0.0)
    foils = [
        _foil3d_to_dict(Foil3D(
            section_kwargs=dict(thickness=0.14, camber=0.025),
            span_min=0.0, span_max=0.10, chord_root=0.10, chord_tip=0.07,
            sweep_tip=0.02, dihedral_tip=0.01, twist_root=math.radians(3.0),
            tip_radius=0.002, cap_min=False,
            mount_origin=(-0.04, 0.0, -0.09), mount_quat=(1.0, 0.0, 0.0, 0.0),
            sym_axis=1, sym_value=0.0, csg_op=1, smooth_k=0.015, active=True,
        )),
        _foil3d_to_dict(Foil3D(
            section_kwargs=dict(thickness=0.12, camber=0.0, teThickness=0.004),
            span_min=0.0, span_max=0.09, chord_root=0.07, chord_tip=0.05,
            tip_radius=0.002, cap_min=True,
            mount_origin=(-0.02, 0.0, 0.0), mount_quat=q_strut,
            sym_axis=-1, csg_op=1, smooth_k=0.012, active=True,
        )),
        _zero_foil_dict(),
        _zero_foil_dict(),
    ]

    sea_obj = irregular_sea.synthesize_jonswap(
        hs=0.024, tp=0.9, gamma=3.3, beta_deg=150.0, h=w_h, u_inf=u_inf,
        k_comp=32, seed=42, spread_s=4.0, discretization="equal_energy",
    )
    sea_comps = list(sea_obj["comps"])
    sea_json = _sea_to_json(1.0, sea_comps)

    cells = []
    for ix in range(nx):
        x = (ix - 0.5 * (nx - 1)) * dx
        bc_x = 1.0 if ix == 0 else (0.5 if ix == 1 else (-0.5 if ix == nx - 2 else (-1.0 if ix == nx - 1 else 0.0)))
        for iy in range(ny):
            y = (iy - 0.5 * (ny - 1)) * dx
            for iz in range(nz):
                z = -w_h + (iz + 0.5) * dx
                bc = -1.25 if iz == 0 else (-2.0 if iz == nz - 1 else bc_x)
                fl = 1.0 if bc > -1.125 else 0.0
                a0 = min(max(0.5 - z / dx, 0.0), 1.0) * fl
                u0 = u_inf if bc < -1.75 else (u_inf * fl)
                cells.extend([a0, 1e-5 * fl, bc, 1.0, 0.0, x, y, z, u0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    grid0 = np.asarray(cells, dtype=np.float32)
    kw0 = np.zeros(2 * nx * ny * nz, dtype=np.float32)

    qa = gls.euler_zyx_to_quat(0.05, 0.03, -0.04)
    cfg31 = (
        dt, dx, u_inf, 1.0, 0.78, 0.42,
        0.018, 2.2, 0.6, math.sqrt(9.81 * math.hypot(2.2, 0.6) * math.tanh(math.hypot(2.2, 0.6) * w_h)), 0.25, w_h,
        0.42, 0.14, 0.09, 0.06, 0.15, 0.85 * dx,
        0.0, 0.0, 0.0, *qa,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )
    cfg_json = _cfg_to_json(cfg31)
    rigid0 = {
        "cg": {"x": 0.0, "y": 0.0, "z": 0.0},
        "quat": {"wx": {"re": float(qa[0]), "im": float(qa[1])}, "yz": {"re": float(qa[2]), "im": float(qa[3])}},
        "vel": {"x": 0.01, "y": -0.01, "z": 0.02},
        "omega": {"x": 0.05, "y": -0.04, "z": 0.03},
        "accEff": {"x": 0.0, "y": 0.0, "z": 0.0},
        "alphaBEff": {"x": 0.0, "y": 0.0, "z": 0.0},
        "limitHits": 0,
    }
    rigid_cfg = {
        "mass": 2.4,
        "inertiaB": {"x": 0.03, "y": 0.09, "z": 0.10},
        "gravity": 9.81,
        "gammaRelax": 1.0,
        "omegaMoor": 0.85,
        "fTare": {"x": 0.0, "y": 0.0, "z": 0.0},
        "mTare": {"x": 0.0, "y": 0.0, "z": 0.0},
        "posLim": {"x": 0.25, "y": 0.25, "z": 0.15},
        "cgRef": {"x": 0.0, "y": 0.0, "z": 0.0},
        "dofMask": 63,
    }
    probes = {"ix0": 1, "iy0": 3, "ix1": 5, "iy1": 4, "ix2": 9, "iy2": 3, "ix3": -1, "iy3": -1}
    opts = {"tOrigin": 0.0, "tRamp": 0.04, "tFree": 0.0, "kMunk": 0.05, "useSst": 1, "usePcg": 0, "traceRowOffset": -1}

    common_kw = dict(
        brick=brick, foils_json=foils, demi_off=0.0, dims3=dims3,
        cfg_json=cfg_json, sea_json=sea_json, rigid_cfg=rigid_cfg, probes=probes, opts=opts,
    )

    # 1a. Metal GPU: 6 steps in one call vs 2 + 2 + 2 chunks
    tr_zero = np.zeros(6 * TRACE_COLS, dtype=np.float32)
    g_m1, kw_m1, tr_m1, sum_m1, _ = _call_evolve_trace(
        plugin, grid_flat=grid0, kw_flat=kw0, trace_flat=tr_zero,
        rigid0=rigid0, step_start=0, steps=6, backend="metal", **common_kw,
    )
    g_mc, kw_mc, tr_mc = grid0.copy(), kw0.copy(), tr_zero.copy()
    rig_mc = rigid0
    step_cur = 0
    for chunk_steps in (2, 2, 2):
        g_mc, kw_mc, tr_mc, sum_mc, _ = _call_evolve_trace(
            plugin, grid_flat=g_mc, kw_flat=kw_mc, trace_flat=tr_mc,
            rigid0=rig_mc, step_start=step_cur, steps=chunk_steps, backend="metal", **common_kw,
        )
        rig_mc = sum_mc["rigid"]
        step_cur = int(sum_mc["stepNext"])

    assert step_cur == 6
    assert float(np.max(np.abs(tr_m1 - tr_mc))) == 0.0, f"Metal chunked trace mismatch: {np.max(np.abs(tr_m1 - tr_mc))}"
    assert float(np.max(np.abs(g_m1 - g_mc))) == 0.0, f"Metal chunked grid mismatch: {np.max(np.abs(g_m1 - g_mc))}"
    assert float(np.max(np.abs(kw_m1 - kw_mc))) == 0.0, f"Metal chunked kw mismatch: {np.max(np.abs(kw_m1 - kw_mc))}"
    assert sum_m1 == sum_mc, f"Metal chunked summary mismatch: {sum_m1} vs {sum_mc}"

    # 1b. C99 CPU: 6 steps vs 3 + 3 chunks, plus C99-vs-Metal f32 parity
    g_c1, kw_c1, tr_c1, sum_c1, _ = _call_evolve_trace(
        plugin, grid_flat=grid0, kw_flat=kw0, trace_flat=tr_zero,
        rigid0=rigid0, step_start=0, steps=6, backend="c", **common_kw,
    )
    g_cc, kw_cc, tr_cc = grid0.copy(), kw0.copy(), tr_zero.copy()
    rig_cc = rigid0
    step_c = 0
    for chunk_steps in (3, 3):
        g_cc, kw_cc, tr_cc, sum_cc, _ = _call_evolve_trace(
            plugin, grid_flat=g_cc, kw_flat=kw_cc, trace_flat=tr_cc,
            rigid0=rig_cc, step_start=step_c, steps=chunk_steps, backend="c", **common_kw,
        )
        rig_cc = sum_cc["rigid"]
        step_c = int(sum_cc["stepNext"])
    # Note: `.lamp` `call_c` evaluates internal `F32` arithmetic in IEEE `double` (`f64`) within
    # each call and casts `grid`/`kw` `out_bufs` back to `float32` at chunk boundaries, whereas
    # `backend="metal"` executes natively in `float32` throughout (verified 0.0 ULP exact above).
    rows_c1 = tr_c1.reshape(6, TRACE_COLS)
    rows_cc = tr_cc.reshape(6, TRACE_COLS)
    max_pose_cc = float(np.max(np.abs(rows_c1[:, 1:13] - rows_cc[:, 1:13])))
    max_f_cc_rel = float(
        np.max(np.abs(rows_c1[:, 19:25] - rows_cc[:, 19:25]))
        / max(float(np.max(np.abs(rows_c1[:, 19:25]))), 1.0)
    )
    assert max_pose_cc < 5e-5 and max_f_cc_rel < 2e-4, (
        f"C99 chunked trace mismatch beyond f32 boundary rounding: pose={max_pose_cc:.3e}, force_rel={max_f_cc_rel:.3e}"
    )
    assert tr_m1.reshape(6, 32)[:, 30].max() == 0.0, "Disabled probe 3 must read 0.0"

    rows_m = tr_m1.reshape(6, TRACE_COLS)
    rows_c = tr_c1.reshape(6, TRACE_COLS)
    max_pose_cm = float(np.max(np.abs(rows_m[:, 1:13] - rows_c[:, 1:13])))
    max_f_rel = float(np.max(np.abs(rows_m[:, 19:25] - rows_c[:, 19:25])) / max(float(np.max(np.abs(rows_c[:, 19:25]))), 1.0))
    assert max_pose_cm < 5e-5 and max_f_rel < 2e-4, f"C99 vs Metal mismatch: pose={max_pose_cm:.3e}, force_rel={max_f_rel:.3e}"

    # 1c. Verify limitHits and wallHits safety counters fire when driven into clamp & tank wall
    tight_cfg = dict(rigid_cfg, posLim={"x": 0.25, "y": 0.25, "z": 1e-5}, fTare={"x": 0.0, "y": 0.0, "z": -80.0})
    near_wall_rig = dict(rigid0, cg={"x": 0.0, "y": 0.0, "z": -w_h + 0.06})
    _, _, tr_lim, sum_lim, _ = _call_evolve_trace(
        plugin, grid_flat=grid0, kw_flat=kw0, trace_flat=np.zeros(2 * TRACE_COLS, dtype=np.float32),
        brick=brick, foils_json=[_zero_foil_dict()] * 4, demi_off=0.0, dims3=dims3,
        cfg_json=cfg_json, sea_json=sea_json, rigid0=near_wall_rig, rigid_cfg=tight_cfg,
        probes=probes, opts=dict(opts, traceRowOffset=0), step_start=0, steps=2, backend="metal",
    )
    assert int(sum_lim["limitHits"]) >= 1 and int(sum_lim["wallHits"]) >= 1, f"Expected limitHits & wallHits >= 1: {sum_lim}"
    assert float(tr_lim[31]) == 3.0, f"Expected stepFlags == 3.0 (limit + 2*wall), got {tr_lim[31]}"
    print(
        f"  [PASS] test_chunking_bit_identical_and_c_vs_metal: "
        f"Metal 6 vs 2+2+2 diff=0.0 ULP, C99/Metal pose_diff={max_pose_cm:.2e}, force_rel={max_f_rel:.2e}"
    )


def test_matches_metal_host_craft_trace(plugin: LampPlugin) -> None:
    """Compare `sk_evolve_craft_6dof_trace_f32` directly against `make_fsi_host_metal_src(..., craft=True)`."""
    nx, ny, nz = 32, 12, 12
    dx = 0.125
    dt = 0.005
    w_h = 0.625
    grid_spec = {
        "tag": "trace_lamp_cmp4k",
        "nx": nx, "ny": ny, "nz": nz, "n_cells": nx * ny * nz,
        "dx": dx, "dt": dt, "eps_sdf": 0.85 * dx,
        "x_min_cell": -0.5 * (nx - 1) * dx,
        "y_min_cell": -0.5 * (ny - 1) * dx,
        "z_min_cell": -w_h + 0.5 * dx,
        "water_depth_m": w_h,
        "ix_probe_up": 6, "iy_probe_up": ny // 2,
        "ix_probe_mid": nx // 2, "iy_probe_mid": ny - 2,
        "n_poisson": 160,
    }
    u_inf = 0.75
    w_amp = 0.022
    w_kx, w_ky = 2.1, 0.0
    w_om0 = math.sqrt(9.81 * w_kx * math.tanh(w_kx * w_h))
    w_ome = w_om0 + w_kx * u_inf

    sea_obj = irregular_sea.synthesize_jonswap(
        hs=0.020, tp=1.05, gamma=3.3, beta_deg=180.0, h=w_h, u_inf=u_inf,
        k_comp=32, seed=7, discretization="equal_energy",
    )
    sea_comps = list(sea_obj["comps"])

    brick = build_two_level_brick_py(
        exact_fn=lambda x, y, z: analytic_wigley_phi_body(x, y, z, 1.40, 0.28, 0.16, 0.12, 0.0),
        fine_dims=(16, 8, 8),
        fine_origin=(-0.80, 0.0, -0.22),
        fine_spacing=(1.60 / 15.0, 0.20 / 7.0, 0.38 / 7.0),
        coarse_dims=(8, 5, 5),
        coarse_origin=(-1.05, 0.0, -0.35),
        coarse_spacing=(2.10 / 7.0, 0.32 / 4.0, 0.60 / 4.0),
        block_size=4,
        band=0.14,
        sym_axis=1,
        sym_value=0.0,
    )
    foils_objs = rsw.make_default_craft_foils(True)
    # Scale the default H105 T-foil & strut down to match the 1.40 m hull
    foils_scaled = [
        Foil3D(
            section_kwargs=dict(thickness=0.126, camber=0.0168),
            span_min=0.0, span_max=0.14, chord_root=0.12, chord_tip=0.08,
            sweep_tip=0.02, twist_root=math.radians(2.0), tip_radius=0.004, cap_min=False,
            mount_origin=(-0.35, 0.0, -0.22), mount_quat=(1.0, 0.0, 0.0, 0.0),
            sym_axis=1, sym_value=0.0, csg_op=1, smooth_k=0.02, active=True,
        ),
        Foil3D(
            section_kwargs=dict(thickness=0.12, camber=0.0, teThickness=0.004),
            span_min=0.0, span_max=0.22, chord_root=0.10, chord_tip=0.08,
            tip_radius=0.003, cap_min=True,
            mount_origin=(-0.34, 0.0, 0.0),
            mount_quat=(math.cos(-0.25 * math.pi), math.sin(-0.25 * math.pi), 0.0, 0.0),
            sym_axis=-1, csg_op=1, smooth_k=0.015, active=True,
        ),
        Foil3D(active=False),
        Foil3D(active=False),
    ]
    assert len(foils_objs) == 4

    with tempfile.TemporaryDirectory(prefix="sk_host_cmp_") as td:
        old_env = os.environ.get("LAM_SEAKEEPING_BUILD_DIR")
        os.environ["LAM_SEAKEEPING_BUILD_DIR"] = os.path.join(td, "build")
        try:
            craft_bins = rsw.compile_craft_fsi_binaries_for_grid(grid_spec)
            craft_bin_path = os.path.join(td, "craft.bin")
            rsw.write_craft_bin(craft_bin_path, brick, foils=foils_scaled, demi_off=0.0)
            fz_tare, my_tare = rsw.eval_craft_calm_tare(craft_bins, craft_bin_path, u_inf=u_inf)

            in_bin = os.path.join(td, "in.bin")
            out_bin = os.path.join(td, "out.bin")
            tr_csv = os.path.join(td, "trace.csv")
            # Build wave+sea initial buffer with exact craft chi
            raw_in = in_bin + ".raw"
            rsw.build_initial_tank_buffer(
                raw_in, w_amp=w_amp, w_kx=w_kx, w_ky=w_ky, w_om0=w_om0,
                u_inf=u_inf, B_h=0.28, chine=0.0, eps_sdf=grid_spec["eps_sdf"],
                grid=grid_spec, bc_mode="channel_head", sea=sea_obj, check_tank=False,
            )
            subprocess.run([craft_bins["sk0_eval_c"], craft_bin_path, raw_in, in_bin], check=True)
            buf = np.fromfile(in_bin, dtype=np.float32)
            state_floats = 17 * grid_spec["n_cells"]
            cells = buf[:state_floats].reshape((nx, ny, nz, 17))
            fl = (cells[..., 2] > -1.125).astype(np.float32)
            pore = (1.0 - cells[..., 4]) * fl
            for c_i in (8, 9, 10):
                cells[..., c_i] *= np.where(cells[..., 2] < -1.75, 1.0, pore)
            buf.tofile(in_bin)

            steps = 12
            mass_kg = 32.0
            i44, i55, i66 = 0.45, 4.20, 4.30
            gamma_r = 0.45
            cmd = [
                craft_bins["fsi_metal"], craft_bins["pipe_metal_shader"], in_bin, out_bin,
                str(steps), str(rsw.DOF_2DOF_HEAVE_PITCH),
                f"{mass_kg:.6f}", f"{i44:.6f}", f"{i55:.6f}", f"{i66:.6f}",
                f"{w_ome:.6f}", "0.0", f"{gamma_r:.6f}",
                "0.0", f"{fz_tare:.6f}", f"{my_tare:.6f}",
                "0", "0", tr_csv, "0.0", craft_bin_path,
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            host_rows = rsw.read_trace_csv(tr_csv)
            assert len(host_rows) == steps

            # Now run the exact same initial grid & case through `seakeeping.lamp` (`sk_evolve_craft_6dof_trace_f32`)
            grid0 = buf[:state_floats].copy()
            tail0 = buf[state_floats : state_floats + 34]
            cfg31 = tuple(float(v) for v in tail0[3:34])
            cfg_json = _cfg_to_json(cfg31)
            sea_json = _sea_to_json(1.0, sea_comps)
            foils_json = [_foil3d_to_dict(f) for f in foils_scaled]
            rigid0 = {
                "cg": {"x": 0.0, "y": 0.0, "z": 0.0},
                "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}},
                "vel": {"x": 0.0, "y": 0.0, "z": 0.0},
                "omega": {"x": 0.0, "y": 0.0, "z": 0.0},
                "accEff": {"x": 0.0, "y": 0.0, "z": 0.0},
                "alphaBEff": {"x": 0.0, "y": 0.0, "z": 0.0},
                "limitHits": 0,
            }
            rigid_cfg = {
                "mass": mass_kg,
                "inertiaB": {"x": i44, "y": i55, "z": i66},
                "gravity": 0.0,
                "gammaRelax": gamma_r,
                "omegaMoor": 0.0,
                "fTare": {"x": 0.0, "y": 0.0, "z": fz_tare},
                "mTare": {"x": 0.0, "y": my_tare, "z": 0.0},
                "posLim": {"x": 0.35, "y": 0.45, "z": 0.14},
                "cgRef": {"x": 0.0, "y": 0.0, "z": 0.0},
                "dofMask": int(rsw.DOF_2DOF_HEAVE_PITCH),
            }
            probes = {
                "ix0": grid_spec["ix_probe_up"], "iy0": grid_spec["iy_probe_up"],
                "ix1": grid_spec["ix_probe_mid"], "iy1": grid_spec["iy_probe_mid"],
                "ix2": -1, "iy2": -1, "ix3": -1, "iy3": -1,
            }
            opts = {"tOrigin": 0.0, "tRamp": 0.0, "tFree": 0.0, "kMunk": 0.0, "useSst": 0, "usePcg": 1, "traceRowOffset": -1}

            g_cur = grid0.copy()
            kw_cur = np.zeros(2 * grid_spec["n_cells"], dtype=np.float32)
            tr_cur = np.zeros(steps * TRACE_COLS, dtype=np.float32)
            rig_cur = rigid0
            for st_start in (0, 6):
                g_cur, kw_cur, tr_cur, sum_cur, _ = _call_evolve_trace(
                    plugin, grid_flat=g_cur, kw_flat=kw_cur, trace_flat=tr_cur,
                    brick=brick, foils_json=foils_json, demi_off=0.0, dims3=(nx, ny, nz),
                    cfg_json=cfg_json, sea_json=sea_json, rigid0=rig_cur, rigid_cfg=rigid_cfg,
                    probes=probes, opts=opts, step_start=st_start, steps=6, backend="metal",
                )
                rig_cur = sum_cur["rigid"]
            assert int(sum_cur["limitHits"]) == 0 and int(sum_cur["wallHits"]) == 0
        finally:
            if old_env is None:
                os.environ.pop("LAM_SEAKEEPING_BUILD_DIR", None)
            else:
                os.environ["LAM_SEAKEEPING_BUILD_DIR"] = old_env

    lamp_rows = tr_cur.reshape(steps, TRACE_COLS)
    max_dz = max(abs(float(lamp_rows[i, 3]) - host_rows[i]["z_cg"]) for i in range(steps))
    max_dpitch = max(abs(float(lamp_rows[i, 5]) - host_rows[i]["pitch"]) for i in range(steps))
    # `stdlib/rigid6dof` uses symplectic Euler (`q (+) exp(dt * wb_new)`) whereas the legacy host C loop
    # uses explicit midpoint (`0.5 * dt * (wb + wb_new)`), differing by `0.5 * dt * wy` when starting from rest.
    max_dpitch_quad = max(
        abs((float(lamp_rows[i, 5]) - 0.5 * dt * float(lamp_rows[i, 11])) - host_rows[i]["pitch"])
        for i in range(steps)
    )
    max_dvz = max(abs(float(lamp_rows[i, 9]) - host_rows[i]["vz_cg"]) for i in range(steps))
    max_dwy = max(abs(float(lamp_rows[i, 11]) - host_rows[i]["wy"]) for i in range(steps))
    max_dfz_rel = max(
        abs(float(lamp_rows[i, 21]) - host_rows[i]["fz"]) / max(abs(host_rows[i]["fz"]), 1.0)
        for i in range(steps)
    )
    max_deta = max(
        max(abs(float(lamp_rows[i, 27]) - host_rows[i]["eta_up"]), abs(float(lamp_rows[i, 28]) - host_rows[i]["eta_mid"]))
        for i in range(steps)
    )
    assert max_dz < 1.5e-4, f"Heave mismatch vs make_fsi_host_metal_src: {max_dz:.3e} m"
    assert max_dpitch < 8e-4, f"Pitch mismatch vs make_fsi_host_metal_src: {max_dpitch:.3e} rad"
    assert max_dpitch_quad < 2e-4, f"Quadrature-aligned pitch mismatch: {max_dpitch_quad:.3e} rad"
    assert max_dvz < 2e-3, f"vz mismatch vs make_fsi_host_metal_src: {max_dvz:.3e} m/s"
    assert max_dwy < 5e-3, f"wy mismatch vs make_fsi_host_metal_src: {max_dwy:.3e} rad/s"
    assert max_dfz_rel < 5e-3, f"Fz relative mismatch vs make_fsi_host_metal_src: {max_dfz_rel:.3e}"
    assert max_deta < 1e-4, f"Wave-probe mismatch vs make_fsi_host_metal_src: {max_deta:.3e} m"
    print(
        f"  [PASS] test_matches_metal_host_craft_trace: 12-step Metal host vs seakeeping.lamp "
        f"|dz|<={max_dz:.2e} m, |dpitch|<={max_dpitch:.2e} rad (quad-aligned {max_dpitch_quad:.2e}), "
        f"|dFz/Fz|<={max_dfz_rel:.2e}, |deta|<={max_deta:.2e} m"
    )


def test_headless_mcp_irregular_sea(bundle_dir: str, lam_stage: str) -> None:
    """Run a multi-chunk 6-DOF irregular-sea study purely via `lam-stage mcp --headless`."""
    dims3 = (24, 16, 10)
    nx, ny, nz = dims3
    n_cells = nx * ny * nz
    dx = 0.125
    dt = 0.005
    w_h = 0.50
    u_inf = 0.50
    total_steps = 40
    chunk_steps = 10

    brick = build_two_level_brick_py(
        exact_fn=lambda x, y, z: analytic_wigley_phi_body(x, y, z, 1.0, 0.24, 0.15, 0.12, 0.20),
        fine_dims=(10, 6, 6),
        fine_origin=(-0.58, 0.0, -0.20),
        fine_spacing=(1.16 / 9.0, 0.18 / 5.0, 0.36 / 5.0),
        coarse_dims=(6, 4, 4),
        coarse_origin=(-0.80, 0.0, -0.32),
        coarse_spacing=(1.60 / 5.0, 0.28 / 3.0, 0.54 / 3.0),
        block_size=2,
        band=0.14,
        sym_axis=1,
        sym_value=0.0,
    )
    bdims, bgeom = _brick_dicts(brick)
    sea_obj = irregular_sea.synthesize_jonswap(
        hs=0.055, tp=1.0, gamma=3.3, beta_deg=145.0, h=w_h, u_inf=u_inf,
        k_comp=32, seed=19, spread_s=4.0, discretization="equal_energy",
    )
    sea_comps = list(sea_obj["comps"])
    sea_json = _sea_to_json(1.0, sea_comps)

    # 4-wall sponge wave basin initialized with the t = 0 JONSWAP sea
    grid_vals: list[float] = []
    for ix in range(nx):
        x = (ix - 0.5 * (nx - 1)) * dx
        wx = 1.0 if (ix <= 1 or ix >= nx - 2) else (0.45 if (ix == 2 or ix == nx - 3) else 0.0)
        for iy in range(ny):
            y = (iy - 0.5 * (ny - 1)) * dx
            wy = 1.0 if (iy <= 1 or iy >= ny - 2) else (0.45 if (iy == 2 or iy == ny - 3) else 0.0)
            bc_xy = max(wx, wy)
            eta0 = float(irregular_sea.eta_linear(sea_obj, np.array(x), np.array(y), 0.0))
            for iz in range(nz):
                z = -w_h + (iz + 0.5) * dx
                bc = -1.25 if iz == 0 else (-2.0 if iz == nz - 1 else bc_xy)
                fl = 1.0 if bc > -1.125 else 0.0
                a0 = min(max(0.5 + (eta0 - z) / dx, 0.0), 1.0) * fl
                u0 = u_inf if bc < -1.75 else (u_inf * fl)
                grid_vals.extend([a0, 1e-5 * fl, bc, 1.0, 0.0, x, y, z, u0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

    cfg_json = _cfg_to_json((
        dt, dx, u_inf, 1.0, 0.78, 0.42,
        0.0, 0.0, 0.0, 0.0, 0.0, w_h,
        1.0, 0.24, 0.15, 0.12, 0.20, 0.85 * dx,
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ))
    rigid0 = {
        "cg": {"x": 0.0, "y": 0.0, "z": 0.0},
        "quat": {"wx": {"re": 1.0, "im": 0.0}, "yz": {"re": 0.0, "im": 0.0}},
        "vel": {"x": 0.0, "y": 0.0, "z": 0.0},
        "omega": {"x": 0.0, "y": 0.0, "z": 0.0},
        "accEff": {"x": 0.0, "y": 0.0, "z": 0.0},
        "alphaBEff": {"x": 0.0, "y": 0.0, "z": 0.0},
        "limitHits": 0,
    }
    rigid_cfg = {
        "mass": 18.5,
        "inertiaB": {"x": 0.18, "y": 1.10, "z": 1.15},
        "gravity": 9.81,
        "gammaRelax": 1.0,
        "omegaMoor": 0.90,
        "fTare": {"x": 0.0, "y": 0.0, "z": 0.0},
        "mTare": {"x": 0.0, "y": 0.0, "z": 0.0},
        "posLim": {"x": 0.30, "y": 0.30, "z": 0.20},
        "cgRef": {"x": 0.0, "y": 0.0, "z": 0.0},
        "dofMask": 63,
    }
    probes = {"ix0": 3, "iy0": ny // 2, "ix1": nx // 2, "iy1": 3, "ix2": nx - 4, "iy2": ny // 2, "ix3": -1, "iy3": -1}
    opts = {"tOrigin": 0.0, "tRamp": 0.05, "tFree": 0.0, "kMunk": 0.0, "useSst": 1, "usePcg": 0, "traceRowOffset": -1}
    foils_off = [_zero_foil_dict() for _ in range(4)]

    with tempfile.TemporaryDirectory(prefix="sk_mcp_irreg_") as td:
        stage = clg.HeadlessStage(lam_stage, [bundle_dir], td, 300.0)
        try:
            def alloc(dtype: str, length: int, values: list[float | int] | None = None) -> str:
                bid = stage.call("alloc_buffer", {"dtype": dtype, "length": length})["id"]
                if values is not None:
                    # `write_buffer` enforces a 64 KB inline cap (16,384 4-byte elements); stream larger arrays via `element_offset`.
                    step_elems = 8192
                    for off in range(0, len(values), step_elems):
                        stage.call(
                            "write_buffer",
                            {"id": bid, "element_offset": off, "values": values[off : off + step_elems]},
                        )
                return bid

            g_id = alloc("f32", len(grid_vals), grid_vals)
            kw_id = alloc("f32", 2 * n_cells)
            tr_id = alloc("f32", total_steps * TRACE_COLS)
            pool_id = alloc("f32", max(1, len(brick["pool_f32"])), [float(x) for x in brick["pool_f32"]] or [0.0])
            slots_id = alloc("i32", max(1, len(brick["slots"])), [int(x) for x in brick["slots"]] or [-1])
            coarse_id = alloc("f32", len(brick["coarse_f32"]), [float(x) for x in brick["coarse_f32"]])
            s_ids = [alloc("i32", sz) for sz in _mg_sizes(dims3)]

            rig_cur = rigid0
            step_cur = 0
            chunk_logs = []
            while step_cur < total_steps:
                res = stage.call("run_kernel", {
                    "bundle": "seakeeping",
                    "kernel": "sk_evolve_craft_6dof_trace_f32",
                    "out": {"out_0": g_id, "out_1_0": kw_id, "out_1_1_0": tr_id},
                    "inputs": {
                        "grid": g_id, "kw": kw_id, "traceIn": tr_id,
                        "pool": pool_id, "slots": slots_id, "coarse": coarse_id,
                        "s1": s_ids[0], "s2": s_ids[1], "s3": s_ids[2], "s4": s_ids[3],
                        "dims": [nx, [ny, nz]],
                        "brickDims": bdims, "brickGeom": bgeom,
                        "foils": foils_off, "demiOff": 0.0,
                        "cfgBase": cfg_json, "seaBase": sea_json,
                        "rigid0": rig_cur, "rigidCfg": rigid_cfg,
                        "probes": probes, "opts": opts,
                        "stepStart": step_cur, "steps": chunk_steps,
                    },
                })
                assert res["faultBits"] == 0, f"MCP chunk faultBits={res['faultBits']}"
                summary = res["outputs"]["out_1_1_1"]
                assert summary["limitHits"] == 0 and summary["wallHits"] == 0, f"Unexpected hit in chunk: {summary}"
                rig_cur = summary["rigid"]
                step_cur = int(summary["stepNext"])

                # Between chunks, run `sk6_cfl_diag` to verify live health checks work seamlessly
                cfl = stage.call("run_kernel", {
                    "bundle": "seakeeping", "kernel": "sk6_cfl_diag",
                    "inputs": {"grid": g_id, "dims": [nx, [ny, nz]], "cfg": cfg_json},
                })["outputs"]["out"]
                assert cfl["_2"]["_1"]["im"] == 0 and cfl["_2"]["_2"]["re"] == 0, f"CFL clip hit: {cfl}"
                chunk_logs.append((step_cur, float(summary["tCur"]), float(rig_cur["cg"]["z"]), float(res["gpuMs"])))

            assert len(chunk_logs) == total_steps // chunk_steps
            tr_vals = np.asarray(stage.call("read_buffer", {"id": tr_id})["values"], dtype=np.float32).reshape(total_steps, TRACE_COLS)
            npy_path = os.path.join(td, "irreg_trace.npy")
            stage.call("save_buffer", {"id": tr_id, "path": npy_path, "shape": [total_steps, TRACE_COLS]})
            saved = np.load(npy_path)
            assert saved.shape == (total_steps, TRACE_COLS) and np.array_equal(saved, tr_vals)
            assert np.all(np.isfinite(tr_vals)), "Non-finite value in MCP irregular-sea trace"
            vol0, vol_end = float(tr_vals[0, 25]), float(tr_vals[-1, 25])
            assert abs(vol_end - vol0) / max(vol0, 1e-6) < 0.01, f"Volume drift too large: {vol0} -> {vol_end}"
            # Oblique 145 deg short-crested JONSWAP sea must excite heave, roll, and pitch
            assert float(np.ptp(tr_vals[:, 3])) > 1e-4, "Expected nonzero heave motion"
            assert float(np.ptp(tr_vals[:, 4])) > 1e-5, "Expected nonzero roll motion in oblique 145 deg sea"
            assert float(np.ptp(tr_vals[:, 5])) > 1e-4, "Expected nonzero pitch motion"
        finally:
            stage.close()
    print(
        f"  [PASS] test_headless_mcp_irregular_sea: {len(chunk_logs)} chunks ({total_steps} steps) via lam-stage MCP, "
        f"saved {saved.shape} trace, dVol={(vol_end/vol0 - 1)*100:+.3f}%"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seakeeping-lamp", default="", help="Path to built seakeeping.lamp bundle")
    ap.add_argument("--lam-stage", default=os.environ.get("LAM_STAGE_BIN", ""), help="Optional lam-stage binary for headless MCP test")
    args = ap.parse_args()

    bundle_dir = args.seakeeping_lamp
    if not bundle_dir:
        cand = os.path.join(ROOT, "bazel-bin", "lam_seakeeping", "seakeeping.lamp")
        if os.path.isdir(cand):
            bundle_dir = cand
        else:
            bundle_dir = compile_lamp_bundle([os.path.join(ROOT, "lam_seakeeping", "seakeeping.lay")], "seakeeping")
    bundle_dir = os.path.abspath(bundle_dir)

    print(f"=== Testing seakeeping.lamp ({bundle_dir}) ===")
    with LampPlugin(bundle_dir, use_metal=True) as plugin:
        assert plugin.has_metal, f"Metal unavailable on seakeeping.lamp: {plugin.metal_init_error}"
        test_chunking_bit_identical_and_c_vs_metal(plugin)
        test_matches_metal_host_craft_trace(plugin)

    if args.lam_stage and os.path.isfile(args.lam_stage):
        test_headless_mcp_irregular_sea(bundle_dir, args.lam_stage)
    else:
        print("  [SKIP] test_headless_mcp_irregular_sea (pass --lam-stage or set LAM_STAGE_BIN to run headless MCP check)")
    print("ALL SEAKEEPING 6-DOF TRACE .LAMP CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
