#!/usr/bin/env python3
"""
Generates golden verification fixtures for the two-level sparse-fine + coarse SDF brick
kernels (`two_level_sample_f64`, `two_level_chi_f32`, `two_level_cutcell_volume_f64`)
in `lam_sdf_brick/problems.json`, matching `Chine/docs/sdf-brick-format.md` (format v2).

Idempotent: updates or appends the three two-level problem entries while preserving all
existing single-brick & multi-brick CSG entries in `lam_sdf_brick/problems.json`.
"""
from __future__ import annotations

import json
import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from sdf_brick_py import (
    analytic_wigley_phi_body,
    build_two_level_brick_py,
    sample_two_level_brick_py,
)

TWO_LEVEL_IDS = {
    "two_level_sample_f64",
    "two_level_chi_f32",
    "two_level_cutcell_volume_f64",
}


def pair(a, b):
    return {"pair": [a, b]}


def rtuple(*xs):
    acc = xs[-1]
    for x in reversed(xs[:-1]):
        acc = pair(x, acc)
    return acc


def jint(n: int):
    return {"int": int(n)}


def vec3(v):
    return rtuple(float(v[0]), float(v[1]), float(v[2]))


def quat2x2(q):
    return pair(pair(float(q[0]), float(q[1])), pair(float(q[2]), float(q[3])))


def q_mul(a, b):
    return (
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


def euler_to_quat(roll: float, pitch: float, yaw: float):
    qr = (math.cos(0.5 * roll), math.sin(0.5 * roll), 0.0, 0.0)
    qp = (math.cos(0.5 * pitch), 0.0, math.sin(0.5 * pitch), 0.0)
    qy = (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))
    return q_mul(q_mul(qy, qp), qr)


def quat_to_rot_transpose(q):
    """Matches `Quat2x2.toRotTranspose` in `stdlib/vec.lam` (transpose of world<-body R(q))."""
    w, x, y, z = q
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    # R^T rows = columns of R
    return (
        (r00, r10, r20),
        (r01, r11, r21),
        (r02, r12, r22),
    )


def body_to_world(cg, pivot, rot_t, b_raw):
    """Inverse of `bRaw = pivot + R^T * (world - cg)`: `world = cg + R * (bRaw - pivot)`."""
    dx, dy, dz = b_raw[0] - pivot[0], b_raw[1] - pivot[1], b_raw[2] - pivot[2]
    r1, r2, r3 = rot_t
    return (
        cg[0] + r1[0] * dx + r2[0] * dy + r3[0] * dz,
        cg[1] + r1[1] * dx + r2[1] * dy + r3[1] * dz,
        cg[2] + r1[2] * dx + r2[2] * dy + r3[2] * dz,
    )


def smoothstep_chi(phi: float, eps: float) -> float:
    sig = max(0.0, min(1.0, 0.5 - phi / (2.0 * eps)))
    return sig * sig * (3.0 - 2.0 * sig)


def encode_two_level_dims(brick: dict):
    nx, ny, nz = brick["fine_dims"]
    bdx, bdy, bdz = brick["block_dims"]
    cnx, cny, cnz = brick["coarse_dims"]
    return rtuple(
        jint(nx),
        jint(ny),
        jint(nz),
        jint(brick["block_size"]),
        jint(bdx),
        jint(bdy),
        jint(bdz),
        jint(cnx),
        jint(cny),
        jint(cnz),
        jint(brick["sym_axis"]),
    )


def encode_two_level_geom(brick: dict, as_f32: bool = False):
    cast = (lambda v: float(np.float32(v))) if as_f32 else float
    fo = tuple(cast(x) for x in brick["fine_origin"])
    fs = tuple(cast(x) for x in brick["fine_spacing"])
    co = tuple(cast(x) for x in brick["coarse_origin"])
    cs = tuple(cast(x) for x in brick["coarse_spacing"])
    sv = cast(brick["sym_value"])
    return rtuple(vec3(fo), vec3(fs), vec3(co), vec3(cs), sv)


def encode_pose(cg, pivot, q, demi: float, as_f32: bool = False):
    cast = (lambda v: float(np.float32(v))) if as_f32 else float
    cg_c = tuple(cast(x) for x in cg)
    pv_c = tuple(cast(x) for x in pivot)
    q_c = tuple(cast(x) for x in q)
    d_c = cast(demi)
    return rtuple(vec3(cg_c), vec3(pv_c), quat2x2(q_c), d_c)


def encode_sample(phi: float, grad):
    return pair(float(phi), vec3(grad))


def classify_point(brick: dict, b_raw, demi: float) -> str:
    """Returns 'fine', 'inactive_coarse', 'outer_coarse', or 'exterior_coarse' for sanity reporting."""
    bx, by, bz = b_raw
    sv = brick["sym_value"]
    if brick["sym_axis"] == 1:
        c1 = (sv - (by - sv)) if by < sv else by
        c2 = c1 - demi
        by = (sv - (c2 - sv)) if c2 < sv else c2
    nx, ny, nz = brick["fine_dims"]
    ox, oy, oz = brick["fine_origin"]
    hx, hy, hz = brick["fine_spacing"]
    ux, uy, uz = (bx - ox) / hx, (by - oy) / hy, (bz - oz) / hz
    eps_x = (nx - 1) * 1e-6 + 1e-6
    eps_y = (ny - 1) * 1e-6 + 1e-6
    eps_z = (nz - 1) * 1e-6 + 1e-6
    if (
        -eps_x <= ux <= (nx - 1) + eps_x
        and -eps_y <= uy <= (ny - 1) + eps_y
        and -eps_z <= uz <= (nz - 1) + eps_z
    ):
        B = brick["block_size"]
        bdx, bdy, bdz = brick["block_dims"]
        ix = max(0, min(nx - 1, int(math.floor(ux + 0.5))))
        iy = max(0, min(ny - 1, int(math.floor(uy + 0.5))))
        iz = max(0, min(nz - 1, int(math.floor(uz + 0.5))))
        slot = int(brick["slots"][((ix // B) * bdy + (iy // B)) * bdz + (iz // B)])
        return "fine" if slot >= 0 else "inactive_coarse"
    cnx, cny, cnz = brick["coarse_dims"]
    cox, coy, coz = brick["coarse_origin"]
    chx, chy, chz = brick["coarse_spacing"]
    cux, cuy, cuz = (bx - cox) / chx, (by - coy) / chy, (bz - coz) / chz
    if 0.0 <= cux <= cnx - 1 and 0.0 <= cuy <= cny - 1 and 0.0 <= cuz <= cnz - 1:
        return "outer_coarse"
    return "exterior_coarse"


def make_wigley_fn(L_h=2.0, B_h=0.30, T_h=0.22, F_h=0.14, chine=0.25):
    return lambda x, y, z: analytic_wigley_phi_body(x, y, z, L_h, B_h, T_h, F_h, chine)


def build_fixtures():
    hull_fn = make_wigley_fn()

    # --- Test 1: Monohull two-level brick with both active & inactive fine blocks ---
    brick1 = build_two_level_brick_py(
        exact_fn=hull_fn,
        fine_dims=(6, 4, 4),
        fine_origin=(-1.10, 0.0, -0.35),
        fine_spacing=(0.44, 0.35, 0.35),
        coarse_dims=(4, 3, 3),
        coarse_origin=(-1.60, 0.0, -0.70),
        coarse_spacing=(1.05, 0.80, 0.80),
        block_size=2,
        band=0.05,
        sym_axis=1,
        sym_value=0.0,
    )
    active1 = int(np.sum(brick1["slots"] >= 0))
    inactive1 = int(np.sum(brick1["slots"] < 0))
    assert active1 > 0 and inactive1 > 0, f"brick1 needs both active and inactive blocks, got {active1}/{inactive1}"

    cg1 = (0.15, -0.04, 0.08)
    piv1 = (0.02, 0.01, -0.03)
    q1 = euler_to_quat(0.08, -0.06, 0.12)
    rot_t1 = quat_to_rot_transpose(q1)
    demi1 = 0.0

    # Body-space targets covering active fine, mirrored fine, inactive-block fallback,
    # coarse interior outside fine box, and exterior Euclidean extension (1-axis & 3-axis).
    b_targets1 = [
        (0.05, 0.07, -0.08),    # active fine (+y)
        (-0.35, -0.11, -0.04),  # active fine (-y mirrored)
        (0.95, 0.95, 0.60),     # inactive fine block -> coarse fallback (+y)
        (-0.98, -0.92, 0.58),   # inactive fine block -> coarse fallback (-y mirrored)
        (-1.35, 0.30, -0.10),   # outside fine box, inside coarse (+y)
        (1.30, -1.25, 0.45),    # outside fine box, inside coarse (-y)
        (1.90, 0.25, -0.10),    # outside coarse (+x 1-axis ext)
        (-1.95, -1.90, 1.15),   # outside coarse (3-axis corner ext, -y)
        (0.18, 0.02, -0.16),    # near symmetry plane inside active fine
        (0.75, 0.05, -0.02),    # near bow inside active fine (last x block)
    ]
    pts1 = [body_to_world(cg1, piv1, rot_t1, b) for b in b_targets1]
    regimes1 = [classify_point(brick1, b, demi1) for b in b_targets1]
    assert {"fine", "inactive_coarse", "outer_coarse", "exterior_coarse"}.issubset(set(regimes1)), regimes1

    # --- Test 2: Catamaran (demihullOffset > 0, non-zero symValue, odd fine nx=5 with blockSize=2) ---
    brick2 = build_two_level_brick_py(
        exact_fn=hull_fn,
        fine_dims=(5, 4, 4),
        fine_origin=(-1.05, 0.02, -0.32),
        fine_spacing=(0.52, 0.38, 0.36),
        coarse_dims=(4, 3, 3),
        coarse_origin=(-1.55, 0.02, -0.68),
        coarse_spacing=(1.02, 0.85, 0.80),
        block_size=2,
        band=0.06,
        sym_axis=1,
        sym_value=0.02,
    )
    active2 = int(np.sum(brick2["slots"] >= 0))
    inactive2 = int(np.sum(brick2["slots"] < 0))
    assert active2 > 0 and inactive2 > 0, f"brick2 needs both active and inactive blocks, got {active2}/{inactive2}"

    cg2 = (-0.08, 0.05, 0.04)
    piv2 = (0.01, -0.02, 0.02)
    q2 = euler_to_quat(-0.05, 0.07, -0.09)
    rot_t2 = quat_to_rot_transpose(q2)
    demi2 = 0.45

    b_targets2 = [
        (0.05, 0.52, -0.08),    # starboard demihull outer side, active fine
        (0.10, 0.36, -0.06),    # starboard demihull inner tunnel side (flip2=-1), active fine
        (-0.20, -0.50, -0.05),  # port demihull outer side (flip1=-1), active fine
        (-0.15, -0.32, -0.04),  # port demihull inner side (flip1=-1, flip2=-1), active fine
        (0.92, 0.50, -0.06),    # last odd-width x-block (width 1) in active fine
        (0.88, 1.45, 0.62),     # inactive fine block -> coarse fallback
        (-1.30, 0.65, -0.15),   # coarse interior outside fine box
        (1.85, -2.20, 1.15),    # exterior coarse extension
    ]
    pts2 = [body_to_world(cg2, piv2, rot_t2, b) for b in b_targets2]
    regimes2 = [classify_point(brick2, b, demi2) for b in b_targets2]
    assert {"fine", "inactive_coarse", "outer_coarse", "exterior_coarse"}.issubset(set(regimes2)), regimes2

    # --- Test 3: High-res sparse-fine regression (nx = 4096 > 2048, blockSize = 8, ux > 2048) ---
    # Directly verifies `floorNonNeg16` handles fine grids exceeding 2048 nodes/axis without clamping.
    sphere_fn = lambda x, y, z: math.sqrt((x - 2.5003) ** 2 + (y - 0.0015) ** 2 + (z - 0.0012) ** 2) - 0.0025
    brick3 = build_two_level_brick_py(
        exact_fn=sphere_fn,
        fine_dims=(4096, 4, 4),
        fine_origin=(0.0, 0.0, 0.0),
        fine_spacing=(0.001, 0.001, 0.001),
        coarse_dims=(5, 3, 3),
        coarse_origin=(-0.5, 0.0, -0.5),
        coarse_spacing=(1.25, 0.5, 0.5),
        block_size=8,
        band=0.001,
        sym_axis=1,
        sym_value=0.0,
    )
    active3 = int(np.sum(brick3["slots"] >= 0))
    inactive3 = int(np.sum(brick3["slots"] < 0))
    assert 1 <= active3 <= 3 and inactive3 > 500, f"brick3 slots active={active3}, inactive={inactive3}"

    cg3 = (0.0, 0.0, 0.0)
    piv3 = (0.0, 0.0, 0.0)
    q3 = (1.0, 0.0, 0.0, 0.0)
    rot_t3 = quat_to_rot_transpose(q3)
    demi3 = 0.0
    b_targets3 = [
        (2.5003, 0.0016, 0.0014),   # ux = 2500.3 > 2048, inside active fine block (+y)
        (2.5018, -0.0012, 0.0011),  # ux = 2501.8 > 2048, inside active fine block (-y mirrored)
        (0.5000, 0.0015, 0.0015),   # ux = 500.0, inactive fine block -> coarse fallback
        (4.2000, 0.2000, 0.1000),   # outside fine box -> coarse interior
    ]
    pts3 = [body_to_world(cg3, piv3, rot_t3, b) for b in b_targets3]
    regimes3 = [classify_point(brick3, b, demi3) for b in b_targets3]
    assert regimes3[:2] == ["fine", "fine"] and "inactive_coarse" in regimes3 and "outer_coarse" in regimes3, regimes3

    # --- Test 4: Exact upper-face rounding regression (PR #49 review) ---
    # F64: nx=25, ny=4, nz=4, spacing=0.055, origin=0 -> both 24*0.055*(1/0.055) > 24 and 3*0.055*(1/0.055) > 3.
    # Fine pool = 1.0, coarse = 5.0; exact upper-face points must stay on fine (1.0), exterior (+1 cell) on coarse (5.0).
    nx4, ny4, nz4, b4 = 25, 4, 4, 4
    bdx4, bdy4, bdz4 = (nx4 + b4 - 1) // b4, (ny4 + b4 - 1) // b4, (nz4 + b4 - 1) // b4
    nslots4 = bdx4 * bdy4 * bdz4
    e4 = b4 + 2
    cnx4, cny4, cnz4 = 4, 4, 4
    brick4_f64 = {
        "fine_dims": (nx4, ny4, nz4),
        "fine_origin": (0.0, 0.0, 0.0),
        "fine_spacing": (0.055, 0.055, 0.055),
        "block_size": b4,
        "block_dims": (bdx4, bdy4, bdz4),
        "coarse_dims": (cnx4, cny4, cnz4),
        "coarse_origin": (-1.0, -1.0, -1.0),
        "coarse_spacing": (2.0, 2.0, 2.0),
        "sym_axis": -1,
        "sym_value": 0.0,
        "slots": np.arange(nslots4, dtype=np.int32),
        "pool_f64": np.full(nslots4 * e4 * e4 * e4, 1.0, dtype=np.float64),
        "coarse_f64": np.full((cnx4 + 2) * (cny4 + 2) * (cnz4 + 2), 5.0, dtype=np.float64),
    }
    cg4 = (0.0, 0.0, 0.0)
    piv4 = (0.0, 0.0, 0.0)
    q4 = (1.0, 0.0, 0.0, 0.0)
    rot_t4 = quat_to_rot_transpose(q4)
    demi4 = 0.0
    pts4_f64 = [
        (24.0 * 0.055, 0.055, 0.055),         # exact +x upper face (PR #49 reproducer)
        (0.055, 3.0 * 0.055, 0.055),          # exact +y upper face
        (0.055, 0.055, 3.0 * 0.055),          # exact +z upper face
        (24.0 * 0.055, 3.0 * 0.055, 3.0 * 0.055),  # exact (+x,+y,+z) upper corner
        (0.0, 0.0, 0.0),                      # exact lower corner
        (25.0 * 0.055, 0.055, 0.055),         # 1 cell outside +x -> coarse (5.0)
    ]
    out4_f64 = [sample_two_level_brick_py(brick4_f64, cg4, piv4, rot_t4, demi4, p) for p in pts4_f64]
    assert all(abs(phi - 1.0) < 1e-12 for phi, _ in out4_f64[:5]), out4_f64[:5]
    assert abs(out4_f64[5][0] - 5.0) < 1e-12, out4_f64[5]

    # F32: nx=ny=nz=8, spacing=0.03f, origin=0 -> float32(7*0.03f) * float32(1/0.03f) = 7.0000005f > 7.0f.
    # Fine pool = 0.05 (chi > 0), coarse = 0.25 (chi == 0 for eps=0.18).
    e4_32 = 10
    h4_32 = float(np.float32(0.03))
    face4_32 = float(np.float32(np.float32(7.0) * np.float32(0.03)))
    ext4_32 = float(np.float32(np.float32(8.0) * np.float32(0.03)))
    brick4_f32 = {
        "fine_dims": (8, 8, 8),
        "fine_origin": (0.0, 0.0, 0.0),
        "fine_spacing": (h4_32, h4_32, h4_32),
        "block_size": 8,
        "block_dims": (1, 1, 1),
        "coarse_dims": (4, 4, 4),
        "coarse_origin": (-1.0, -1.0, -1.0),
        "coarse_spacing": (2.0, 2.0, 2.0),
        "sym_axis": -1,
        "sym_value": 0.0,
        "slots": np.array([0], dtype=np.int32),
        "pool_f32": np.full(e4_32 * e4_32 * e4_32, np.float32(0.05), dtype=np.float32),
        "coarse_f32": np.full(6 * 6 * 6, np.float32(0.25), dtype=np.float32),
    }
    pts4_f32 = [
        (face4_32, h4_32, h4_32),        # exact +x upper face in F32
        (h4_32, face4_32, h4_32),        # exact +y upper face in F32
        (h4_32, h4_32, face4_32),        # exact +z upper face in F32
        (face4_32, face4_32, face4_32),  # exact (+x,+y,+z) upper corner in F32
        (0.0, 0.0, 0.0),                 # exact lower corner in F32
        (ext4_32, h4_32, h4_32),         # 1 cell outside +x -> coarse (chi == 0)
    ]

    # --- Problem 1: two_level_sample_f64 ---
    sample_tests = []
    for brick, cg, piv, q, rot_t, demi, pts in [
        (brick1, cg1, piv1, q1, rot_t1, demi1, pts1),
        (brick2, cg2, piv2, q2, rot_t2, demi2, pts2),
        (brick3, cg3, piv3, q3, rot_t3, demi3, pts3),
        (brick4_f64, cg4, piv4, q4, rot_t4, demi4, pts4_f64),
    ]:
        out = [encode_sample(*sample_two_level_brick_py(brick, cg, piv, rot_t, demi, p)) for p in pts]
        sample_tests.append({
            "in": [
                [float(x) for x in brick["pool_f64"]],
                [jint(int(s)) for s in brick["slots"]],
                [float(x) for x in brick["coarse_f64"]],
                [vec3(p) for p in pts],
                encode_two_level_dims(brick),
                encode_two_level_geom(brick, as_f32=False),
                encode_pose(cg, piv, q, demi, as_f32=False),
            ],
            "out": out,
        })

    # --- Problem 2: two_level_chi_f32 ---
    eps_chi_f32 = float(np.float32(0.18))
    chi_tests = []
    for brick, cg, piv, q, demi, pts in [
        (brick1, cg1, piv1, q1, demi1, pts1),
        (brick2, cg2, piv2, q2, demi2, pts2),
        (brick4_f32, cg4, piv4, q4, demi4, pts4_f32),
    ]:
        # Evaluate oracle on the exact F32-quantized inputs so F32 backends match tightly.
        b32 = dict(brick)
        b32["pool_f64"] = brick["pool_f32"].astype(np.float64)
        b32["coarse_f64"] = brick["coarse_f32"].astype(np.float64)
        b32["fine_origin"] = tuple(float(np.float32(x)) for x in brick["fine_origin"])
        b32["fine_spacing"] = tuple(float(np.float32(x)) for x in brick["fine_spacing"])
        b32["coarse_origin"] = tuple(float(np.float32(x)) for x in brick["coarse_origin"])
        b32["coarse_spacing"] = tuple(float(np.float32(x)) for x in brick["coarse_spacing"])
        b32["sym_value"] = float(np.float32(brick["sym_value"]))
        cg32 = tuple(float(np.float32(x)) for x in cg)
        piv32 = tuple(float(np.float32(x)) for x in piv)
        q32 = tuple(float(np.float32(x)) for x in q)
        rot_t32 = quat_to_rot_transpose(q32)
        demi32 = float(np.float32(demi))
        pts32 = [tuple(float(np.float32(x)) for x in p) for p in pts]
        out_chi = [
            smoothstep_chi(sample_two_level_brick_py(b32, cg32, piv32, rot_t32, demi32, p)[0], eps_chi_f32)
            for p in pts32
        ]
        chi_tests.append({
            "in": [
                [float(x) for x in brick["pool_f32"]],
                [jint(int(s)) for s in brick["slots"]],
                [float(x) for x in brick["coarse_f32"]],
                [vec3(p) for p in pts32],
                encode_two_level_dims(brick),
                encode_two_level_geom(brick, as_f32=True),
                encode_pose(cg, piv, q, demi, as_f32=True),
                eps_chi_f32,
            ],
            "out": out_chi,
        })

    # --- Problem 3: two_level_cutcell_volume_f64 (@grad G4 FD-verified) ---
    # Compact brick so exhaustive central-FD over ALL pool + coarse + pts + geom + pose + epsSdf is fast.
    # Choose band so some blocks are active and some are inactive, and pick query points well inside
    # the smooth interior of BOTH fine and coarse levels with 0 < chi < 1 and 0 < subW < 1.
    hull_g = make_wigley_fn(L_h=1.1, B_h=0.26, T_h=0.18, F_h=0.12, chine=0.25)
    brick_g = build_two_level_brick_py(
        exact_fn=hull_g,
        fine_dims=(4, 3, 3),
        fine_origin=(-0.60, 0.02, -0.28),
        fine_spacing=(0.40, 0.42, 0.42),
        coarse_dims=(3, 3, 3),
        coarse_origin=(-1.05, 0.02, -0.58),
        coarse_spacing=(1.05, 0.72, 0.68),
        block_size=2,
        band=0.02,
        sym_axis=1,
        sym_value=0.02,
    )
    active_g = int(np.sum(brick_g["slots"] >= 0))
    inactive_g = int(np.sum(brick_g["slots"] < 0))
    assert active_g > 0 and inactive_g > 0, f"brick_g slots={brick_g['slots'].tolist()}"

    cg_g = (0.04, -0.03, 0.02)
    piv_g = (0.01, 0.01, -0.01)
    q_g = euler_to_quat(0.05, -0.04, 0.07)
    rot_tg = quat_to_rot_transpose(q_g)
    demi_g = 0.36
    eps_g = 1.20

    # Body targets chosen far from fine/coarse box faces, block transitions, and symmetry planes
    # while landing inside the smoothstep band (|phi| < eps_g) and subW band (|p.z| < eps_g).
    b_targets_g = [
        (-0.35, 0.46, -0.08),   # active fine block (+y, flip1=+1, flip2=+1)
        (0.12, -0.26, -0.06),   # active fine block (-y, flip1=-1, flip2=-1)
        (-0.25, 1.15, 0.48),    # inactive fine block -> coarse fallback (+y)
        (-0.82, -0.52, -0.06),  # outside fine box -> coarse interior (-y)
        (0.82, 0.56, -0.05),    # outside fine box -> coarse interior (+y)
    ]
    pts_g = [body_to_world(cg_g, piv_g, rot_tg, b) for b in b_targets_g]
    regimes_g = [classify_point(brick_g, b, demi_g) for b in b_targets_g]
    assert "fine" in regimes_g and ("inactive_coarse" in regimes_g or "outer_coarse" in regimes_g), regimes_g

    vol_out = 0.0
    for idx, p in enumerate(pts_g):
        phi, _ = sample_two_level_brick_py(brick_g, cg_g, piv_g, rot_tg, demi_g, p)
        chi = smoothstep_chi(phi, eps_g)
        sub_w = max(0.0, min(1.0, 0.5 - p[2] / (2.0 * eps_g)))
        assert 0.02 < chi < 0.98, f"grad pt {idx} ({regimes_g[idx]}) chi={chi} phi={phi} not strictly in smooth band"
        assert 0.05 < sub_w < 0.95, f"grad pt {idx} subW={sub_w} p.z={p[2]} not strictly in smooth band"
        vol_out += chi * sub_w * (1.0 + 0.1 * p[0])

    grad_test = {
        "in": [
            [float(x) for x in brick_g["pool_f64"]],
            [jint(int(s)) for s in brick_g["slots"]],
            [float(x) for x in brick_g["coarse_f64"]],
            [vec3(p) for p in pts_g],
            encode_two_level_dims(brick_g),
            encode_two_level_geom(brick_g, as_f32=False),
            encode_pose(cg_g, piv_g, q_g, demi_g, as_f32=False),
            eps_g,
        ],
        "out": vol_out,
    }

    print(f"brick1: active={active1}/{len(brick1['slots'])}, pool={len(brick1['pool_f64'])}, coarse={len(brick1['coarse_f64'])}, regimes={regimes1}")
    print(f"brick2: active={active2}/{len(brick2['slots'])}, pool={len(brick2['pool_f64'])}, coarse={len(brick2['coarse_f64'])}, regimes={regimes2}")
    print(f"brick3: active={active3}/{len(brick3['slots'])}, pool={len(brick3['pool_f64'])}, coarse={len(brick3['coarse_f64'])}, regimes={regimes3}")
    print(f"brick_g: active={active_g}/{len(brick_g['slots'])}, pool={len(brick_g['pool_f64'])}, coarse={len(brick_g['coarse_f64'])}, regimes={regimes_g}, vol={vol_out:.12f}")

    return [
        {"id": "two_level_sample_f64", "tol": 1e-11, "max_dispatches": 1, "max_w_dyn": 2105, "tests": sample_tests},
        {"id": "two_level_chi_f32", "tol": 1e-6, "max_dispatches": 1, "max_w_dyn": 350, "tests": chi_tests},
        {"id": "two_level_cutcell_volume_f64", "tol": 1e-11, "max_dispatches": 3, "max_w_dyn": 31, "tests": [grad_test]},
    ]


def main() -> int:
    probs_path = os.path.join(ROOT, "lam_sdf_brick", "problems.json")
    with open(probs_path, "r", encoding="utf-8") as f:
        existing = json.load(f)
    kept = [p for p in existing if p["id"] not in TWO_LEVEL_IDS]
    new_entries = build_fixtures()
    combined = kept + new_entries
    with open(probs_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
        f.write("\n")
    print(f"Wrote {len(combined)} problems ({len(new_entries)} two-level) to {probs_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
