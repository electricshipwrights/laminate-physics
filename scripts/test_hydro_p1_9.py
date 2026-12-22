#!/usr/bin/env python3
"""
Automated C99 end-to-end verification for REVIEW.md P1-9 (Hydrostatic equilibrium
solvers: `m2_hull_equilibrium` light-draft convergence & `g5`/`g6` bracket/residual
certification).

Compiles `lam_hydro/hydrostatics.lay` kernels to 64-bit C99 (`-O3`) via `lam` and
verifies:
  1. `m2_hull_equilibrium` converges with `fault=0x0` and physical residuals `< 1e-9`
     on a V-wedge hull across light drafts `0.6, 0.15, 0.05, 0.02` (plus `0.01`,
     dry initial guess, trimmed with shifted LCG, nonzero external pitching moment,
     and heeled), as well as a steep-flare narrow-keel hull at light draft `0.05`.
  2. `g5_batch_2dof_eq` and `g6_free_trim_stability` succeed with `fault=0x0` and
     exact volume & trim residuals `< 1e-8` on valid bracketed cases (including
     light-draft V-wedge and Scribanti box barge).
  3. `g5_batch_2dof_eq` and `g6_free_trim_stability` trigger a non-zero fault
     (`FAULT_DOMAIN` `0x2`) instead of silently returning garbage when given an
     unbracketed / impossible target volume (`targetVol > V_max` or `targetVol < 0`)
     or an unbracketed LCG outside the `[-0.6, 0.6]` trim window.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

import gen_hydro_benchmarks as ref
from lam_cli import find_lam_bin
from run_validation import KernelCache, pad_poly8, pad_stations9, require

FAULT_DOMAIN = 0x2


def make_vwedge(length: float = 10.0, half_beam: float = 2.0, depth: float = 2.0, n_stations: int = 5):
    poly = [(0.0, 0.0), (half_beam, depth), (-half_beam, depth)]
    return [(length * i / (n_stations - 1), poly) for i in range(n_stations)]


def make_steep_flare(length: float = 10.0, n_stations: int = 5):
    poly = [
        (0.0, 0.0),
        (0.05, 0.5),
        (0.3, 1.0),
        (2.5, 2.0),
        (-2.5, 2.0),
        (-0.3, 1.0),
        (-0.05, 0.5),
    ]
    return [(length * i / (n_stations - 1), poly) for i in range(n_stations)]


def make_keel_box(length: float = 10.0, n_stations: int = 5):
    # Fin keel (0.04 wide x 1.0 deep) under a 4.0-wide box (abrupt 100x waterplane widening at z=1.0)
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
    return [(length * i / (n_stations - 1), poly) for i in range(n_stations)]


def make_tumblehome(length: float = 10.0, n_stations: int = 5):
    # Tumblehome trapezoid: 4.0 wide at keel (z=0), narrowing to 0.4 wide at deck (z=2)
    poly = [(-2.0, 0.0), (2.0, 0.0), (0.2, 2.0), (-0.2, 2.0)]
    return [(length * i / (n_stations - 1), poly) for i in range(n_stations)]


def make_end_loaded(length: float = 10.0, n_stations: int = 9):
    # End-loaded waterplane: 4.0 wide at bow & stern ends, 0.1 wide amidships (I_L near 0.25*A_wp*L^2)
    sts = []
    for i in range(n_stations):
        x = length * i / (n_stations - 1)
        hb = 2.0 if abs(2.0 * x / length - 1.0) >= 0.7 else 0.05
        sts.append((x, [(-hb, 0.0), (hb, 0.0), (hb, 2.0), (-hb, 2.0)]))
    return sts


def flatten_hull(stations) -> list[float]:
    out: list[float] = []
    for x, poly in stations:
        out.append(float(x))
        out.extend(pad_poly8(poly))
    return out


def physical_residuals(stations, phi: float, lcg: float, kg: float, target_vol: float, my_ext: float, zwl: float, theta: float):
    hull_ref = [[x, [[p[0], p[1]] for p in poly]] for x, poly in stations]
    vol, xb, yb, _ = ref.pitched_hull_cb(hull_ref, phi, theta, zwl)
    xg = lcg * math.cos(theta) - (kg * math.cos(phi)) * math.sin(theta)
    r_vol = vol - target_vol
    r_mom = vol * (xb - xg) - my_ext
    return vol, xb, yb, r_vol, r_mom


def test_m2_light_draft(cache: KernelCache) -> None:
    print("=== [Test 1] m2_hull_equilibrium V-wedge & steep-flare light-draft convergence ===")
    vw = make_vwedge(10.0, 2.0, 2.0, 5)
    vw_flat = flatten_hull(vw)
    hull_len = 10.0

    # V-wedge volume at level draft T is V = L * (half_beam / depth) * T^2 = 10 * T^2.
    vw_cases = [
        # Zero-trim level cases at drafts 0.6, 0.15, 0.05, 0.02, 0.01 (plus dry start)
        ("vw T=0.60 zero-trim",        0.60, 0.0, 5.00, 0.8, 0.0,     1.0,  0.0,  True),
        ("vw T=0.15 zero-trim",        0.15, 0.0, 5.00, 0.8, 0.0,     1.0,  0.0,  True),
        ("vw T=0.05 zero-trim",        0.05, 0.0, 5.00, 0.8, 0.0,     1.0,  0.0,  True),
        ("vw T=0.02 zero-trim",        0.02, 0.0, 5.00, 0.8, 0.0,     1.0,  0.0,  True),
        ("vw T=0.01 zero-trim",        0.01, 0.0, 5.00, 0.8, 0.0,     1.0,  0.0,  True),
        ("vw T=0.02 dry-start -0.2",   0.02, 0.0, 5.00, 0.8, 0.0,    -0.2,  0.0,  True),
        # Trimmed & external-pitching-moment cases at light drafts
        ("vw T=0.60 trimmed+mY",       0.60, 0.0, 4.70, 0.8, 0.25,    1.0,  0.0,  False),
        ("vw T=0.15 trimmed+mY",       0.15, 0.0, 4.85, 0.8, 0.02,    0.6,  0.0,  False),
        ("vw T=0.05 trimmed+mY",       0.05, 0.0, 4.90, 0.8, 0.002,   0.5,  0.0,  False),
        ("vw T=0.02 trimmed+mY",       0.02, 0.0, 4.95, 0.8, 0.0005,  0.5,  0.05, False),
        ("vw T=0.02 heeled phi=0.2",   0.02, 0.2, 4.95, 0.8, 0.0002,  0.5,  0.0,  False),
    ]

    for label, draft, phi, lcg, kg, my_ext, zwl0, th0, is_sym_level in vw_cases:
        tvol = 10.0 * draft * draft
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "m2_hull_equilibrium",
            vw_flat + [phi, lcg, kg, tvol, my_ext, zwl0, th0],
            dims={"S": len(vw)},
            backend="c",
        )
        zwl, theta, gz = out
        _, _, _, r_vol, r_mom = physical_residuals(vw, phi, lcg, kg, tvol, my_ext, zwl, theta)
        rel_vol = abs(r_vol) / tvol
        rel_mom = abs(r_mom) / (tvol * hull_len)
        print(
            f"  [PASS] {label:26s}: fault=0x{flt:x} zwl={zwl:.8f} th={theta:+.3e} "
            f"| |rV|={abs(r_vol):.2e} (rel {rel_vol:.2e}) |rM|={abs(r_mom):.2e} (rel {rel_mom:.2e})"
        )
        require(flt == 0, f"{label}: expected fault=0x0, got 0x{flt:x}")
        require(all(math.isfinite(x) for x in out), f"{label}: non-finite output {out}")
        require(abs(r_vol) < 1e-9 and rel_vol < 1e-9, f"{label}: volume residual too large ({r_vol:.3e}, rel {rel_vol:.3e})")
        require(abs(r_mom) < 1e-9 and rel_mom < 1e-9, f"{label}: moment residual too large ({r_mom:.3e}, rel {rel_mom:.3e})")
        if is_sym_level:
            require(abs(zwl - draft) < 1e-9, f"{label}: expected zwl={draft}, got {zwl}")
            require(abs(theta) < 1e-10 and abs(gz) < 1e-10, f"{label}: expected level sym theta=0, gz=0, got ({theta}, {gz})")

    # Steep-flare narrow-keel hull (awp << awpBox at light draft)
    flare = make_steep_flare(10.0, 5)
    flare_flat = flatten_hull(flare)
    flare_ref = [[x, [[p[0], p[1]] for p in poly]] for x, poly in flare]
    for draft, lcg, my_ext, zwl0 in [
        (0.60, 5.00, 0.0,    1.5),
        (0.20, 5.00, 0.0,    1.5),
        (0.05, 5.00, 0.0,    1.5),
        (0.05, 4.95, 0.0002, 1.0),
    ]:
        tvol = ref.hull_volume_cb(flare_ref, 0.0, draft)[0]
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "m2_hull_equilibrium",
            flare_flat + [0.0, lcg, 0.8, tvol, my_ext, zwl0, 0.0],
            dims={"S": len(flare)},
            backend="c",
        )
        zwl, theta, _ = out
        _, _, _, r_vol, r_mom = physical_residuals(flare, 0.0, lcg, 0.8, tvol, my_ext, zwl, theta)
        rel_vol = abs(r_vol) / tvol
        rel_mom = abs(r_mom) / (tvol * hull_len)
        label = f"flare T={draft:.2f} lcg={lcg:.2f}"
        print(
            f"  [PASS] {label:26s}: fault=0x{flt:x} zwl={zwl:.8f} th={theta:+.3e} "
            f"| relV={rel_vol:.2e} relM={rel_mom:.2e}"
        )
        require(flt == 0, f"{label}: expected fault=0x0, got 0x{flt:x}")
        require(abs(r_vol) < 1e-9 and rel_vol < 1e-9, f"{label}: volume residual too large ({r_vol:.3e})")
        require(abs(r_mom) < 1e-9 and rel_mom < 1e-9, f"{label}: moment residual too large ({r_mom:.3e})")

    # Keel+box (abrupt 100x widening at z=1.0), tumblehome trapezoid, and end-loaded waterplane
    kb = make_keel_box(10.0, 5)
    kb_flat = flatten_hull(kb)
    kb_ref = [[x, [[p[0], p[1]] for p in poly]] for x, poly in kb]
    for label, draft, lcg, zwl0, is_level in [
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
        tvol = ref.hull_volume_cb(kb_ref, 0.0, draft)[0]
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "m2_hull_equilibrium",
            kb_flat + [0.0, lcg, 0.8, tvol, 0.0, zwl0, 0.0],
            dims={"S": len(kb)},
            backend="c",
        )
        zwl, theta, _ = out
        _, _, _, r_vol, r_mom = physical_residuals(kb, 0.0, lcg, 0.8, tvol, 0.0, zwl, theta)
        rel_vol = abs(r_vol) / tvol
        rel_mom = abs(r_mom) / (tvol * hull_len)
        print(
            f"  [PASS] {label:26s}: fault=0x{flt:x} zwl={zwl:.8f} th={theta:+.3e} "
            f"| relV={rel_vol:.2e} relM={rel_mom:.2e}"
        )
        require(flt == 0, f"{label}: expected fault=0x0, got 0x{flt:x}")
        require(rel_vol < 1e-12 and rel_mom < 1e-12, f"{label}: residual too large (relV={rel_vol:.3e}, relM={rel_mom:.3e})")
        if is_level:
            require(abs(zwl - draft) < 1e-11 and abs(theta) < 1e-11, f"{label}: expected ({draft}, 0), got ({zwl}, {theta})")

    th_h = make_tumblehome(10.0, 5)
    th_flat = flatten_hull(th_h)
    th_ref = [[x, [[p[0], p[1]] for p in poly]] for x, poly in th_h]
    for label, draft, lcg, zwl0, is_level in [
        ("tumblehome T=0.50",       0.50, 5.00, 1.0, True),
        ("tumblehome T=1.50",       1.50, 5.00, 0.5, True),
        ("tumblehome T=1.90",       1.90, 5.00, 0.5, True),
        ("tumblehome T=1.50 trim",  1.50, 4.85, 0.5, False),
    ]:
        tvol = ref.hull_volume_cb(th_ref, 0.0, draft)[0]
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "m2_hull_equilibrium",
            th_flat + [0.0, lcg, 0.8, tvol, 0.0, zwl0, 0.0],
            dims={"S": len(th_h)},
            backend="c",
        )
        zwl, theta, _ = out
        _, _, _, r_vol, r_mom = physical_residuals(th_h, 0.0, lcg, 0.8, tvol, 0.0, zwl, theta)
        rel_vol = abs(r_vol) / tvol
        rel_mom = abs(r_mom) / (tvol * hull_len)
        print(
            f"  [PASS] {label:26s}: fault=0x{flt:x} zwl={zwl:.8f} th={theta:+.3e} "
            f"| relV={rel_vol:.2e} relM={rel_mom:.2e}"
        )
        require(flt == 0, f"{label}: expected fault=0x0, got 0x{flt:x}")
        require(rel_vol < 1e-12 and rel_mom < 1e-12, f"{label}: residual too large (relV={rel_vol:.3e}, relM={rel_mom:.3e})")
        if is_level:
            require(abs(zwl - draft) < 1e-11 and abs(theta) < 1e-11, f"{label}: expected ({draft}, 0), got ({zwl}, {theta})")

    el = make_end_loaded(10.0, 9)
    el_flat = flatten_hull(el)
    el_ref = [[x, [[p[0], p[1]] for p in poly]] for x, poly in el]
    for label, lcg, my_ext, th0 in [
        ("end-loaded T=1.0 sym",    5.00, 0.0, 0.1),
        ("end-loaded T=1.0 trim",   4.70, 0.5, 0.0),
    ]:
        tvol = ref.hull_volume_cb(el_ref, 0.0, 1.0)[0]
        out, flt = cache.run(
            "lam_hydro/hydrostatics.lay",
            "m2_hull_equilibrium",
            el_flat + [0.0, lcg, 0.8, tvol, my_ext, 0.5, th0],
            dims={"S": len(el)},
            backend="c",
        )
        zwl, theta, _ = out
        _, _, _, r_vol, r_mom = physical_residuals(el, 0.0, lcg, 0.8, tvol, my_ext, zwl, theta)
        rel_vol = abs(r_vol) / tvol
        rel_mom = abs(r_mom) / (tvol * hull_len)
        print(
            f"  [PASS] {label:26s}: fault=0x{flt:x} zwl={zwl:.8f} th={theta:+.3e} "
            f"| relV={rel_vol:.2e} relM={rel_mom:.2e}"
        )
        require(flt == 0, f"{label}: expected fault=0x0, got 0x{flt:x}")
        require(rel_vol < 1e-12 and rel_mom < 1e-12, f"{label}: residual too large (relV={rel_vol:.3e}, relM={rel_mom:.3e})")


def test_g5_g6_bracketing(cache: KernelCache) -> None:
    print("\n=== [Test 2] g5_batch_2dof_eq & g6_free_trim_stability bracketing & certification ===")
    # Wall-sided box barge: L=6, B=2, D=1 -> V_max = 12.0 m^3
    box_poly = [(-1.0, -0.5), (1.0, -0.5), (1.0, 0.5), (-1.0, 0.5)]
    box_st = [(-3.0, box_poly), (3.0, box_poly)]
    box9 = pad_stations9(box_st)
    heels = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]

    # 1. Valid bracketed box barge case
    tvol_ok = 6.0
    lcg_ok, kg_ok = 0.2, 0.0
    out5, flt5 = cache.run(
        "lam_hydro/hydrostatics.lay",
        "g5_batch_2dof_eq",
        box9 + [lcg_ok, kg_ok, tvol_ok] + heels,
        dims={"H": len(heels)},
        backend="c",
    )
    out6, flt6 = cache.run(
        "lam_hydro/hydrostatics.lay",
        "g6_free_trim_stability",
        box9 + [lcg_ok, kg_ok, tvol_ok] + heels,
        dims={"H": len(heels)},
        backend="c",
    )
    require(flt5 == 0, f"g5 valid box: expected fault=0x0, got 0x{flt5:x}")
    require(flt6 == 0, f"g6 valid box: expected fault=0x0, got 0x{flt6:x}")
    max_vrel = 0.0
    max_trel = 0.0
    for i, phi in enumerate(heels):
        zwl, theta, gz = out5[3 * i : 3 * i + 3]
        vol, xb, yb, r_vol, _ = physical_residuals(box_st, phi, lcg_ok, kg_ok, tvol_ok, 0.0, zwl, theta)
        xg = lcg_ok * math.cos(theta) - (kg_ok * math.cos(phi)) * math.sin(theta)
        max_vrel = max(max_vrel, abs(r_vol) / tvol_ok)
        max_trel = max(max_trel, abs(xb - xg) / 6.0)
        require(abs(gz - (yb - kg_ok * math.sin(phi))) < 1e-12, f"g5 GZ mismatch at phi={phi}")
    print(f"  [PASS] valid box V=6.0         : g5/g6 fault=0x0, max_vrel={max_vrel:.2e}, max_trel={max_trel:.2e}, g6={out6}")
    require(max_vrel < 1e-8 and max_trel < 1e-8, f"g5 valid box residual too large: vrel={max_vrel:.2e}, trel={max_trel:.2e}")

    # 2. Valid bracketed light-draft V-wedge case (T=0.02, V=0.004 out of V_max=40.0)
    vw_st = make_vwedge(10.0, 2.0, 2.0, 5)
    vw9 = pad_stations9(vw_st)
    vw_heels = [0.0, 0.2, 0.5]
    vw_tvol = 10.0 * 0.02 * 0.02
    out5_vw, flt5_vw = cache.run(
        "lam_hydro/hydrostatics.lay",
        "g5_batch_2dof_eq",
        vw9 + [5.0, 0.8, vw_tvol] + vw_heels,
        dims={"H": len(vw_heels)},
        backend="c",
    )
    require(flt5_vw == 0, f"g5 valid light-draft V-wedge: expected fault=0x0, got 0x{flt5_vw:x}")
    vw_max_vrel = 0.0
    for i, phi in enumerate(vw_heels):
        zwl, theta, _ = out5_vw[3 * i : 3 * i + 3]
        _, _, _, r_vol, _ = physical_residuals(vw_st, phi, 5.0, 0.8, vw_tvol, 0.0, zwl, theta)
        vw_max_vrel = max(vw_max_vrel, abs(r_vol) / vw_tvol)
    print(f"  [PASS] valid V-wedge T=0.02    : g5 fault=0x0, max_vrel={vw_max_vrel:.2e}")
    require(vw_max_vrel < 1e-8, f"g5 light-draft V-wedge residual too large: {vw_max_vrel:.2e}")

    # 3. Unbracketed / impossible target volumes & unbracketed LCG MUST fault (FAULT_DOMAIN 0x2)
    invalid_cases = [
        ("targetVol > V_max (15 > 12)",  0.0, 0.0, 15.0),
        ("targetVol slightly > V_max",   0.0, 0.0, 12.01),
        ("targetVol < 0 (-1.0)",         0.0, 0.0, -1.0),
        ("unbracketed LCG outside hull", 4.0, 0.0,  6.0),
    ]
    short_heels = [0.0, 0.25, 0.5]
    for label, lcg, kg, tvol in invalid_cases:
        _, f5 = cache.run(
            "lam_hydro/hydrostatics.lay",
            "g5_batch_2dof_eq",
            box9 + [lcg, kg, tvol] + short_heels,
            dims={"H": len(short_heels)},
            backend="c",
        )
        _, f6 = cache.run(
            "lam_hydro/hydrostatics.lay",
            "g6_free_trim_stability",
            box9 + [lcg, kg, tvol] + short_heels,
            dims={"H": len(short_heels)},
            backend="c",
        )
        print(f"  [PASS] {label:28s}: g5 fault=0x{f5:x}, g6 fault=0x{f6:x} (FAULT_DOMAIN expected)")
        require(f5 != 0 and (f5 & FAULT_DOMAIN), f"g5 {label}: expected FAULT_DOMAIN (0x2), got 0x{f5:x}")
        require(f6 != 0 and (f6 & FAULT_DOMAIN), f"g6 {label}: expected FAULT_DOMAIN (0x2), got 0x{f6:x}")


def main() -> int:
    lam_bin = find_lam_bin()
    with tempfile.TemporaryDirectory(prefix="test_hydro_p1_9_") as work_dir:
        cache = KernelCache(lam_bin, work_dir, build_metal=False)
        test_m2_light_draft(cache)
        test_g5_g6_bracketing(cache)
    print("\nALL P1-9 HYDROSTATIC EQUILIBRIUM TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
