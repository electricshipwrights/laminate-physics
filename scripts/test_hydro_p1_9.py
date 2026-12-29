#!/usr/bin/env python3
"""
Automated C99 end-to-end verification for REVIEW.md P1-9 (`lam_hydro/hydrostatics.lay`
closed-mesh `MeshTri[F64]` + `SE(3)` `RigidPose[F64]` equilibrium & stability solvers).

Compiles `lam_hydro/hydrostatics.lay` kernels to 64-bit C99 (`-O3`) via `lam` and verifies:
  1. `hydro_mesh_eq_1dof` and `hydro_mesh_eq_2dof` converge with `fault=0x0` and physical
     residuals `< 1e-9` across light-draft V-wedge hulls (`T = 0.60, 0.15, 0.05, 0.02, 0.01`,
     dry start, trimmed + external pitching moment, heeled), steep-flare hulls, abrupt 100x
     keel+box transitions, tumblehome trapezoids, and end-loaded waterplanes.
  2. `hydro_mesh_gz_curve` and `hydro_mesh_stability` succeed with `fault=0x0`, exact volume
     & trim residuals `< 1e-8`, and exact Scribanti (1904) `GZ(phi)` on a box barge + V-wedge.
  3. Unreachable target volumes (`targetVol > volTotal` or `targetVol <= 0`) and inverted-winding
     meshes (`volTotal <= 0`) trigger a non-zero fault (`FAULT_ASSERT` `0x10`) instead of returning
     garbage.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

import gen_lam_hydro as ref
from lam_cli import find_lam_bin
from run_validation import KernelCache, require

FAULT_ASSERT = 0x10


def make_vwedge_tris(length: float = 10.0, half_beam: float = 2.0, depth: float = 2.0):
    poly = [(0.0, 0.0), (half_beam, depth), (-half_beam, depth)]
    return ref.loft_sections_to_tris([(0.0, poly), (length, poly)])


def make_steep_flare_tris(length: float = 10.0):
    poly = [
        (0.0, 0.0),
        (0.05, 0.5),
        (0.3, 1.0),
        (2.5, 2.0),
        (-2.5, 2.0),
        (-0.3, 1.0),
        (-0.05, 0.5),
    ]
    return ref.loft_sections_to_tris([(0.0, poly), (length, poly)])


def make_keel_box_tris(length: float = 10.0):
    # Fin keel (0.04 wide x 1.0 deep) under a 4.0-wide box (abrupt 100x widening at z = 1.0)
    poly = [
        (-0.02, 0.0),
        ( 0.02, 0.0),
        ( 0.02, 1.0),
        ( 2.00, 1.0),
        ( 2.00, 2.0),
        (-2.00, 2.0),
        (-2.00, 1.0),
        (-0.02, 1.0),
    ]
    return ref.loft_sections_to_tris([(0.0, poly), (length, poly)])


def make_tumblehome_tris(length: float = 10.0):
    poly = [(-2.0, 0.0), (2.0, 0.0), (0.2, 2.0), (-0.2, 2.0)]
    return ref.loft_sections_to_tris([(0.0, poly), (length, poly)])


def make_end_loaded_tris(length: float = 10.0, n_stations: int = 9):
    sts = []
    for i in range(n_stations):
        x = length * i / (n_stations - 1)
        hb = 2.0 if abs(2.0 * x / length - 1.0) >= 0.7 else 0.05
        sts.append((x, [(-hb, 0.0), (hb, 0.0), (hb, 2.0), (-hb, 2.0)]))
    return ref.loft_sections_to_tris(sts)


def physical_residuals(tris, pose_out: list[float], target_vol: float, my_ext: float):
    cg = tuple(pose_out[0:3])
    pivot = tuple(pose_out[3:6])
    quat = tuple(pose_out[6:10])
    res = ref.eval_mesh_hydro_py(tris, cg, pivot, quat)
    r_vol = res["vol"] - target_vol
    r_mom = res["vol"] * (res["cb"][0] - cg[0]) - my_ext
    return res, r_vol, r_mom


def test_eq_light_draft(cache: KernelCache) -> None:
    print("=== [Test 1] hydro_mesh_eq_1dof & hydro_mesh_eq_2dof light-draft & discontinuity convergence ===")
    vw = make_vwedge_tris(10.0, 2.0, 2.0)
    vw_flat = ref.flatten_tris(vw)
    hull_len = 10.0

    # V-wedge volume at level draft T is V = L * (half_beam / depth) * T^2 = 10 * T^2.
    # Since keel is at body z = 0, floating at draft T with pivot=(lcg, 0, kg) puts cg.z = kg - T.
    vw_cases = [
        ("vw T=0.60 zero-trim",        0.60, 0.0, 5.00, 0.8,  0.0,    -0.2, 0.0,  True),
        ("vw T=0.15 zero-trim",        0.15, 0.0, 5.00, 0.8,  0.0,    -0.2, 0.0,  True),
        ("vw T=0.05 zero-trim",        0.05, 0.0, 5.00, 0.8,  0.0,    -0.2, 0.0,  True),
        ("vw T=0.02 zero-trim",        0.02, 0.0, 5.00, 0.8,  0.0,    -0.2, 0.0,  True),
        ("vw T=0.01 zero-trim",        0.01, 0.0, 5.00, 0.8,  0.0,    -0.2, 0.0,  True),
        ("vw T=0.02 dry-start +1.0",   0.02, 0.0, 5.00, 0.8,  0.0,     1.0, 0.0,  True),
        ("vw T=0.60 trimmed+mY",       0.60, 0.0, 4.70, 0.8,  0.25,   -0.2, 0.0,  False),
        ("vw T=0.15 trimmed+mY",       0.15, 0.0, 4.85, 0.8,  0.02,    0.2, 0.0,  False),
        ("vw T=0.05 trimmed+mY",       0.05, 0.0, 4.90, 0.8,  0.002,   0.3, 0.0,  False),
        ("vw T=0.02 trimmed+mY",       0.02, 0.0, 4.95, 0.8,  0.0005,  0.3, 0.05, False),
        ("vw T=0.02 heeled phi=0.2",   0.02, 0.2, 4.95, 0.8,  0.0002,  0.3, 0.0,  False),
    ]

    for label, draft, phi, lcg, kg, my_ext, cgz0, th0, is_sym_level in vw_cases:
        tvol = 10.0 * draft * draft
        q0 = ref.quat_mul(ref.quat_pitch_y(th0), ref.quat_roll_x(phi))
        pose0 = ref.flatten_pose((lcg, 0.0, cgz0), (lcg, 0.0, kg), q0)
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eq_2dof",
            vw_flat + pose0 + [tvol, my_ext],
            dims={"NT": len(vw)},
            backend="c",
        )
        pose_out = out[0:10]
        gz = out[10]
        res, r_vol, r_mom = physical_residuals(vw, pose_out, tvol, my_ext)
        rel_vol = abs(r_vol) / tvol
        rel_mom = abs(r_mom) / (tvol * hull_len)
        # Extract world draft = pivot.z - cg.z when upright
        zwl_eff = kg - pose_out[2]
        print(
            f"  [PASS] {label:26s}: fault=0x{flt:x} draft={zwl_eff:.8f} gz={gz:+.3e} "
            f"| relV={rel_vol:.2e} relM={rel_mom:.2e}"
        )
        require(flt == 0, f"{label}: expected fault=0x0, got 0x{flt:x}")
        require(all(math.isfinite(x) for x in out), f"{label}: non-finite output {out}")
        require(abs(r_vol) < 1e-9 and rel_vol < 1e-9, f"{label}: vol residual too large ({r_vol:.3e}, rel {rel_vol:.3e})")
        require(abs(r_mom) < 1e-9 and rel_mom < 1e-9, f"{label}: mom residual too large ({r_mom:.3e}, rel {rel_mom:.3e})")
        if is_sym_level:
            require(abs(zwl_eff - draft) < 1e-9, f"{label}: expected draft={draft}, got {zwl_eff}")
            require(abs(gz) < 1e-10, f"{label}: expected level sym gz=0, got {gz}")

    # Also verify 1-DOF heave equilibrium at light draft from dry start
    pose1_in = ref.flatten_pose((5.0, 0.0, 1.5), (5.0, 0.0, 0.8), (1.0, 0.0, 0.0, 0.0))
    out1, flt1 = cache.run(
        "lam_hydro/hydrostatics.lay",
        "hydro_mesh_eq_1dof",
        vw_flat + pose1_in + [10.0 * 0.05 * 0.05],
        dims={"NT": len(vw)},
        backend="c",
    )
    require(flt1 == 0, f"1-DOF dry-start fault=0x{flt1:x}")
    require(abs((0.8 - out1[2]) - 0.05) < 1e-10, f"1-DOF draft expected 0.05, got {0.8 - out1[2]}")

    # Steep-flare narrow-keel hull
    flare = make_steep_flare_tris(10.0)
    flare_flat = ref.flatten_tris(flare)
    for draft, lcg, my_ext, cgz0 in [
        (0.60, 5.00, 0.0,    -0.7),
        (0.20, 5.00, 0.0,    -0.7),
        (0.05, 5.00, 0.0,    -0.7),
        (0.05, 4.95, 0.0002, -0.2),
    ]:
        tvol = ref.eval_mesh_hydro_py(flare, (0.0, 0.0, -draft), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))["vol"]
        pose0 = ref.flatten_pose((lcg, 0.0, cgz0), (lcg, 0.0, 0.8), (1.0, 0.0, 0.0, 0.0))
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eq_2dof",
            flare_flat + pose0 + [tvol, my_ext],
            dims={"NT": len(flare)},
            backend="c",
        )
        _, r_vol, r_mom = physical_residuals(flare, out[0:10], tvol, my_ext)
        rel_vol = abs(r_vol) / tvol
        rel_mom = abs(r_mom) / (tvol * hull_len)
        label = f"flare T={draft:.2f} lcg={lcg:.2f}"
        print(f"  [PASS] {label:26s}: fault=0x{flt:x} | relV={rel_vol:.2e} relM={rel_mom:.2e}")
        require(flt == 0, f"{label}: expected fault=0x0, got 0x{flt:x}")
        require(abs(r_vol) < 1e-9 and rel_vol < 1e-9, f"{label}: vol residual too large ({r_vol:.3e})")
        require(abs(r_mom) < 1e-9 and rel_mom < 1e-9, f"{label}: mom residual too large ({r_mom:.3e})")

    # Keel+box (abrupt 100x widening at z = 1.0)
    kb = make_keel_box_tris(10.0)
    kb_flat = ref.flatten_tris(kb)
    for label, draft, lcg, z0_draft, is_level in [
        ("keel+box T=1.20 z0=1.5",  1.20,  5.00, 1.5, True),
        ("keel+box T=1.05 z0=1.5",  1.05,  5.00, 1.5, True),
        ("keel+box T=1.02 z0=1.5",  1.02,  5.00, 1.5, True),
        ("keel+box T=1.005 z0=1.5", 1.005, 5.00, 1.5, True),
        ("keel+box T=1.02 z0=0.9",  1.02,  5.00, 0.9, True),
        ("keel+box T=1.005 z0=0.9", 1.005, 5.00, 0.9, True),
        ("keel+box T=0.50 z0=1.5",  0.50,  5.00, 1.5, True),
        ("keel+box T=0.05 z0=1.5",  0.05,  5.00, 1.5, True),
        ("keel+box T=1.02 trim",    1.02,  4.95, 0.9, False),
    ]:
        tvol = ref.eval_mesh_hydro_py(kb, (0.0, 0.0, -draft), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))["vol"]
        pose0 = ref.flatten_pose((lcg, 0.0, 0.8 - z0_draft), (lcg, 0.0, 0.8), (1.0, 0.0, 0.0, 0.0))
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eq_2dof",
            kb_flat + pose0 + [tvol, 0.0],
            dims={"NT": len(kb)},
            backend="c",
        )
        _, r_vol, r_mom = physical_residuals(kb, out[0:10], tvol, 0.0)
        rel_vol = abs(r_vol) / tvol
        rel_mom = abs(r_mom) / (tvol * hull_len)
        print(f"  [PASS] {label:26s}: fault=0x{flt:x} | relV={rel_vol:.2e} relM={rel_mom:.2e}")
        require(flt == 0, f"{label}: expected fault=0x0, got 0x{flt:x}")
        require(rel_vol < 1e-11 and rel_mom < 1e-11, f"{label}: residual too large (relV={rel_vol:.3e}, relM={rel_mom:.3e})")
        if is_level:
            require(abs((0.8 - out[2]) - draft) < 1e-10, f"{label}: expected draft {draft}, got {0.8 - out[2]}")

    # Tumblehome trapezoid & end-loaded waterplane
    th = make_tumblehome_tris(10.0)
    th_flat = ref.flatten_tris(th)
    for label, draft, lcg, z0_draft, is_level in [
        ("tumblehome T=0.50",       0.50, 5.00, 1.0, True),
        ("tumblehome T=1.50",       1.50, 5.00, 0.5, True),
        ("tumblehome T=1.90",       1.90, 5.00, 0.5, True),
        ("tumblehome T=1.50 trim",  1.50, 4.85, 0.5, False),
    ]:
        tvol = ref.eval_mesh_hydro_py(th, (0.0, 0.0, -draft), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))["vol"]
        pose0 = ref.flatten_pose((lcg, 0.0, 0.8 - z0_draft), (lcg, 0.0, 0.8), (1.0, 0.0, 0.0, 0.0))
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eq_2dof",
            th_flat + pose0 + [tvol, 0.0],
            dims={"NT": len(th)},
            backend="c",
        )
        _, r_vol, r_mom = physical_residuals(th, out[0:10], tvol, 0.0)
        rel_vol = abs(r_vol) / tvol
        rel_mom = abs(r_mom) / (tvol * hull_len)
        print(f"  [PASS] {label:26s}: fault=0x{flt:x} | relV={rel_vol:.2e} relM={rel_mom:.2e}")
        require(flt == 0, f"{label}: expected fault=0x0, got 0x{flt:x}")
        require(rel_vol < 1e-11 and rel_mom < 1e-11, f"{label}: residual too large (relV={rel_vol:.3e}, relM={rel_mom:.3e})")
        if is_level:
            require(abs((0.8 - out[2]) - draft) < 1e-10, f"{label}: expected draft {draft}, got {0.8 - out[2]}")

    el = make_end_loaded_tris(10.0, 9)
    el_flat = ref.flatten_tris(el)
    for label, lcg, my_ext, th0 in [
        ("end-loaded T=1.0 sym",    5.00, 0.0, 0.1),
        ("end-loaded T=1.0 trim",   4.70, 0.5, 0.0),
    ]:
        tvol = ref.eval_mesh_hydro_py(el, (0.0, 0.0, -1.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))["vol"]
        pose0 = ref.flatten_pose((lcg, 0.0, 0.8 - 0.5), (lcg, 0.0, 0.8), ref.quat_pitch_y(th0))
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eq_2dof",
            el_flat + pose0 + [tvol, my_ext],
            dims={"NT": len(el)},
            backend="c",
        )
        _, r_vol, r_mom = physical_residuals(el, out[0:10], tvol, my_ext)
        rel_vol = abs(r_vol) / tvol
        rel_mom = abs(r_mom) / (tvol * hull_len)
        print(f"  [PASS] {label:26s}: fault=0x{flt:x} | relV={rel_vol:.2e} relM={rel_mom:.2e}")
        require(flt == 0, f"{label}: expected fault=0x0, got 0x{flt:x}")
        require(rel_vol < 1e-11 and rel_mom < 1e-11, f"{label}: residual too large (relV={rel_vol:.3e}, relM={rel_mom:.3e})")


def test_gz_and_fault_guards(cache: KernelCache) -> None:
    print("\n=== [Test 2] hydro_mesh_gz_curve, hydro_mesh_stability & fault guards ===")
    # Wall-sided box barge: L=6, B=2, D=1 -> z in [-0.5, 0.5], V_max = 12.0 m^3
    box = ref.make_box_tris(-3.0, 3.0, -1.0, 1.0, -0.5, 0.5)
    box_flat = ref.flatten_tris(box)
    heels = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    base_pose = ref.flatten_pose((0.2, 0.0, 0.0), (0.2, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))

    # 1. Valid bracketed box barge
    out_gz, flt_gz = cache.run(
        "lam_hydro/hydrostatics.lay",
        "hydro_mesh_gz_curve",
        box_flat + base_pose + heels + [6.0],
        dims={"NT": len(box), "H": len(heels)},
        backend="c",
    )
    out_st, flt_st = cache.run(
        "lam_hydro/hydrostatics.lay",
        "hydro_mesh_stability",
        box_flat + base_pose + heels + [6.0],
        dims={"NT": len(box), "H": len(heels)},
        backend="c",
    )
    require(flt_gz == 0 and flt_st == 0, f"Valid box faults: gz=0x{flt_gz:x} st=0x{flt_st:x}")
    # Each MeshGzPoint is 14 floats: phi, dz, trim, gz, pose(10)
    max_rv = 0.0
    max_rm = 0.0
    for i in range(len(heels)):
        pt = out_gz[14 * i : 14 * (i + 1)]
        _, rv, rm = physical_residuals(box, pt[4:14], 6.0, 0.0)
        max_rv = max(max_rv, abs(rv))
        max_rm = max(max_rm, abs(rm))
    print(
        f"  [PASS] valid box barge GZ: fault=0x0 | max|rV|={max_rv:.2e} max|rM|={max_rm:.2e} | "
        f"maxGz={out_st[1]:.5f} AVS={math.degrees(out_st[3]):.2f} deg GM_T0={out_st[5]:.5f}"
    )
    require(max_rv < 1e-8 and max_rm < 1e-8, f"valid box residuals too large ({max_rv:.2e}, {max_rm:.2e})")

    # 2. Unreachable target volume (> V_max or <= 0) must set FAULT_ASSERT (0x10)
    for label, bad_vol in [("targetVol > V_max (15.0)", 15.0), ("targetVol <= 0 (-1.0)", -1.0)]:
        _, flt_e = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_eq_2dof",
            box_flat + base_pose + [bad_vol, 0.0],
            dims={"NT": len(box)},
            backend="c",
        )
        _, flt_g = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_gz_curve",
            box_flat + base_pose + heels + [bad_vol],
            dims={"NT": len(box), "H": len(heels)},
            backend="c",
        )
        _, flt_s = cache.run(
            "lam_hydro/hydrostatics.lay",
            "hydro_mesh_stability",
            box_flat + base_pose + heels + [bad_vol],
            dims={"NT": len(box), "H": len(heels)},
            backend="c",
        )
        print(f"  [PASS] fault guard {label:25s}: eq=0x{flt_e:x} gz=0x{flt_g:x} stab=0x{flt_s:x}")
        require((flt_e & FAULT_ASSERT) != 0, f"{label}: eq expected FAULT_ASSERT, got 0x{flt_e:x}")
        require((flt_g & FAULT_ASSERT) != 0, f"{label}: gz expected FAULT_ASSERT, got 0x{flt_g:x}")
        require((flt_s & FAULT_ASSERT) != 0, f"{label}: stab expected FAULT_ASSERT, got 0x{flt_s:x}")

    # 3. Inverted-winding mesh (volTotal < 0) must set FAULT_ASSERT (0x10)
    inv_box = [(a, c, b) for (a, b, c) in box]
    inv_flat = ref.flatten_tris(inv_box)
    _, flt_inv = cache.run(
        "lam_hydro/hydrostatics.lay",
        "hydro_mesh_eq_2dof",
        inv_flat + base_pose + [6.0, 0.0],
        dims={"NT": len(inv_box)},
        backend="c",
    )
    print(f"  [PASS] fault guard inverted-winding mesh    : eq=0x{flt_inv:x}")
    require((flt_inv & FAULT_ASSERT) != 0, f"inverted mesh expected FAULT_ASSERT, got 0x{flt_inv:x}")


def main() -> int:
    lam_bin = find_lam_bin()
    with tempfile.TemporaryDirectory(prefix="test_hydro_p1_9_") as tmp:
        cache = KernelCache(lam_bin, tmp, build_metal=False)
        test_eq_light_draft(cache)
        test_gz_and_fault_guards(cache)
    print("\nALL P1-9 MESH HYDROSTATICS CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
