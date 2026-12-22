#!/usr/bin/env python3
"""
Unit tests for REVIEW P2-7 (`lam_cache.py` source-digest cache, per-user permissions,
caller `cache_root` validation, concurrent/atomic builds, work-dir digest checks),
REVIEW P0-5 leftover (`optimize_hull_ad.eval_kelvin_wake_grid` amplitude, phase, and
off-centerline multi-mode B+/B- handling), and REVIEW P3 (`bake_reference_bricks.check_brick`
explicit in-band and volume gates).
"""
from __future__ import annotations

import concurrent.futures
import math
import os
import stat
import sys
import tempfile
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

import lam_cache
import optimize_hull_ad as opt_ad
import bake_reference_bricks as bake_ref


def test_user_cache_root_permissions_and_symlink_rejection() -> None:
    with tempfile.TemporaryDirectory(prefix="test_lam_cache_") as tmp:
        cdir = os.path.join(tmp, "private_cache")
        os.environ["LAMINATE_CACHE_DIR_TEST"] = cdir
        got = lam_cache.user_cache_root("LAMINATE_CACHE_DIR_TEST")
        assert got == os.path.abspath(cdir)
        mode = stat.S_IMODE(os.lstat(got).st_mode)
        assert (mode & 0o077) == 0, f"Expected private 0700 mode, got {oct(mode)}"

        # Pre-existing overly-permissive directory must be tightened to 0700
        loose = os.path.join(tmp, "loose_cache")
        os.mkdir(loose, 0o755)
        os.chmod(loose, 0o755)
        os.environ["LAMINATE_CACHE_DIR_TEST"] = loose
        got_loose = lam_cache.user_cache_root("LAMINATE_CACHE_DIR_TEST")
        assert (stat.S_IMODE(os.lstat(got_loose).st_mode) & 0o077) == 0

        # Symlink at cache root must be rejected
        sym = os.path.join(tmp, "symlink_cache")
        os.symlink(cdir, sym)
        os.environ["LAMINATE_CACHE_DIR_TEST"] = sym
        try:
            lam_cache.user_cache_root("LAMINATE_CACHE_DIR_TEST")
            raise AssertionError("Expected PermissionError for symlink cache root")
        except PermissionError:
            pass
        finally:
            os.environ.pop("LAMINATE_CACHE_DIR_TEST", None)
    print("  [PASS] user_cache_root enforces 0700, tightens loose dirs, and rejects symlinks")


def test_source_digest_invalidation() -> None:
    with tempfile.TemporaryDirectory(prefix="test_lam_digest_") as tmp:
        fake_lam = os.path.join(tmp, "lam")
        with open(fake_lam, "wb") as f:
            f.write(b"lam-binary-v1")
        os.chmod(fake_lam, 0o755)

        ad_corpus = os.path.join(ROOT, "lam_ad", "kochin_ad.lay")
        extra_dep = os.path.join(tmp, "extra.lam")
        with open(extra_dep, "w", encoding="utf-8") as f:
            f.write("// v1\n")

        # Verify transitive local import discovery picks up lam_kochin/kochin_core.lam for lam_ad/kochin_ad.lay
        discovered = lam_cache._discover_local_imports([ad_corpus], repo_root=ROOT)
        kochin_core = os.path.abspath(os.path.join(ROOT, "lam_kochin", "kochin_core.lam"))
        assert kochin_core in discovered, f"Expected transitive dep {kochin_core} in {discovered}"

        d1 = lam_cache.compute_source_digest(fake_lam, ad_corpus, "ad0:P=256", extra_files=[extra_dep])
        d2 = lam_cache.compute_source_digest(fake_lam, ad_corpus, "ad0:P=256", extra_files=[extra_dep])
        assert d1 == d2, "Digest must be deterministic"

        # Key change invalidates digest
        d_key = lam_cache.compute_source_digest(fake_lam, ad_corpus, "ad0:P=512", extra_files=[extra_dep])
        assert d_key != d1

        # Extra source file change invalidates digest
        with open(extra_dep, "w", encoding="utf-8") as f:
            f.write("// v2\n")
        d_src = lam_cache.compute_source_digest(fake_lam, ad_corpus, "ad0:P=256", extra_files=[extra_dep])
        assert d_src != d1

        # Compiler binary change invalidates digest
        with open(fake_lam, "wb") as f:
            f.write(b"lam-binary-v2")
        d_bin = lam_cache.compute_source_digest(fake_lam, ad_corpus, "ad0:P=256", extra_files=[extra_dep])
        assert d_bin != d_src
    print("  [PASS] compute_source_digest tracks transitive imports, keys, sources, and compiler binary")


def test_ensure_cached_kernel_validation_and_concurrency() -> None:
    import lam_sim

    with tempfile.TemporaryDirectory(prefix="test_ensure_cache_") as tmp:
        fake_lam = os.path.join(tmp, "lam")
        with open(fake_lam, "wb") as f:
            f.write(b"lam-binary-v1")
        os.chmod(fake_lam, 0o755)
        cache_root = os.path.join(tmp, "cache")
        os.mkdir(cache_root, 0o755)
        os.chmod(cache_root, 0o755)
        ad_corpus = os.path.join(ROOT, "lam_ad", "kochin_ad.lay")

        # 1. Caller-supplied symlink cache_root must be rejected before compile
        sym_root = os.path.join(tmp, "sym_cache")
        os.symlink(cache_root, sym_root)
        try:
            lam_cache.ensure_cached_kernel(
                fake_lam, ad_corpus, "ad0_prep_panels",
                prefix="lam_ad0", required_bins=("bench_c",), dims="P=256",
                cache_root=sym_root, build_metal=False,
            )
            raise AssertionError("Expected PermissionError for symlink cache_root")
        except PermissionError:
            pass

        calls = []
        orig_compile = lam_sim.compile_kernel

        def fake_compile(lam_bin, corpus_lay, entry, out_dir, dims="", build_sim=False, **kwargs):
            time.sleep(0.05)  # widen window for concurrent callers
            calls.append((lam_bin, corpus_lay, entry, out_dir, dims, build_sim))
            os.makedirs(out_dir, exist_ok=True)
            for bname in ("bench_c", "bench_metal"):
                if bname == "bench_metal" and not kwargs.get("build_metal", True):
                    continue
                bpath = os.path.join(out_dir, bname)
                with open(bpath, "wb") as bf:
                    bf.write(b"#!/bin/sh\nexit 0\n")
                os.chmod(bpath, 0o755)

        lam_sim.compile_kernel = fake_compile
        try:
            # 2. Concurrent C-only builds (tmp_dir + atomic rename path): only 1 compile runs,
            #    caller cache_root permissions tightened to 0700, no leftover .tmp dirs.
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = [
                    pool.submit(
                        lam_cache.ensure_cached_kernel,
                        fake_lam, ad_corpus, "ad0_prep_panels",
                        prefix="lam_ad0_c", required_bins=("bench_c",), dims="P=256",
                        cache_root=cache_root, build_metal=False,
                    )
                    for _ in range(2)
                ]
                d1, d2 = [f.result() for f in futs]
            assert d1 == d2
            assert len(calls) == 1, f"Expected 1 build across concurrent callers, got {len(calls)}"
            assert (stat.S_IMODE(os.lstat(cache_root).st_mode) & 0o077) == 0
            assert not any(".tmp." in e for e in os.listdir(cache_root)), os.listdir(cache_root)

            # 3. Concurrent Metal builds (flock in-place path): only 1 compile runs, built directly in out_dir.
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = [
                    pool.submit(
                        lam_cache.ensure_cached_kernel,
                        fake_lam, ad_corpus, "ad0_prep_panels",
                        prefix="lam_ad0_m", required_bins=("bench_c", "bench_metal"), dims="P=256",
                        cache_root=cache_root, build_metal=True,
                    )
                    for _ in range(2)
                ]
                dm1, dm2 = [f.result() for f in futs]
            assert dm1 == dm2 and len(calls) == 2
            assert calls[-1][3] == dm1, "Metal build must compile directly in final out_dir"

            # 4. Tampered stamp -> forces recompile atomically
            with open(os.path.join(d1, ".build_stamp"), "w", encoding="utf-8") as sf:
                sf.write("stale_digest\n")
            d3 = lam_cache.ensure_cached_kernel(
                fake_lam, ad_corpus, "ad0_prep_panels",
                prefix="lam_ad0_c", required_bins=("bench_c",), dims="P=256",
                cache_root=cache_root, build_metal=False,
            )
            assert d3 == d1 and len(calls) == 3

            # 5. Compiler binary update -> new cache directory & recompile
            with open(fake_lam, "wb") as f:
                f.write(b"lam-binary-v2")
            d4 = lam_cache.ensure_cached_kernel(
                fake_lam, ad_corpus, "ad0_prep_panels",
                prefix="lam_ad0_c", required_bins=("bench_c",), dims="P=256",
                cache_root=cache_root, build_metal=False,
            )
            assert d4 != d1 and len(calls) == 4
        finally:
            lam_sim.compile_kernel = orig_compile
    print("  [PASS] ensure_cached_kernel validates cache_root, serializes concurrent builds, and invalidates properly")


def test_work_dir_digest_checks() -> None:
    with tempfile.TemporaryDirectory(prefix="test_work_digest_") as tmp:
        try:
            lam_cache.verify_work_digest(tmp, "abc123", context="unit")
            raise AssertionError("Expected RuntimeError when .source_digest is missing")
        except RuntimeError:
            pass

        lam_cache.write_work_digest(tmp, "abc123", context="unit --prep")
        lam_cache.verify_work_digest(tmp, "abc123", context="unit --analyze")

        try:
            lam_cache.verify_work_digest(tmp, "def456", context="unit --analyze")
            raise AssertionError("Expected RuntimeError on digest mismatch")
        except RuntimeError as exc:
            assert "mismatch" in str(exc).lower()

        # Interrupted refresh: invalidating before overwriting inputs prevents a later
        # revert to the previous digest from treating partially overwritten files as fresh.
        lam_cache.invalidate_work_digest(tmp)
        lam_cache.invalidate_work_digest(tmp)  # idempotent when already missing
        try:
            lam_cache.verify_work_digest(tmp, "abc123", context="unit after interrupted refresh")
            raise AssertionError("Expected RuntimeError after invalidate_work_digest")
        except RuntimeError:
            pass
    print("  [PASS] write_work_digest / verify_work_digest / invalidate_work_digest guard against stale work-dir state")


def test_verify_stage1_g7_build_dir_preserves_parent_perms() -> None:
    orig_lam_bin = os.environ.get("LAM_BIN")
    with tempfile.TemporaryDirectory(prefix="test_g7_build_dir_") as tmp:
        if not orig_lam_bin:
            stub_lam = os.path.join(tmp, "lam")
            with open(stub_lam, "wb") as f:
                f.write(b"#!/bin/sh\nexit 0\n")
            os.chmod(stub_lam, 0o755)
            os.environ["LAM_BIN"] = stub_lam
        try:
            import verify_stage1_g7

            shared = os.path.join(tmp, "shared_build")
            os.mkdir(shared, 0o775)
            os.chmod(shared, 0o775)
            sub = verify_stage1_g7.resolve_build_dir(shared)
            lam_cache._ensure_private_dir(sub)

            assert stat.S_IMODE(os.lstat(shared).st_mode) == 0o775, (
                f"Expected parent dir mode 0775 preserved, got {oct(stat.S_IMODE(os.lstat(shared).st_mode))}"
            )
            assert (stat.S_IMODE(os.lstat(sub).st_mode) & 0o077) == 0, (
                f"Expected private 0700 subdir, got {oct(stat.S_IMODE(os.lstat(sub).st_mode))}"
            )

            # Symlink parent directory (e.g. /tmp -> /private/tmp on macOS) must also work
            sym_parent = os.path.join(tmp, "sym_build")
            os.symlink(shared, sym_parent)
            sub_via_sym = verify_stage1_g7.resolve_build_dir(sym_parent)
            lam_cache._ensure_private_dir(sub_via_sym)
            assert sub_via_sym == sub
            assert stat.S_IMODE(os.lstat(shared).st_mode) == 0o775
        finally:
            if orig_lam_bin is None:
                os.environ.pop("LAM_BIN", None)
            else:
                os.environ["LAM_BIN"] = orig_lam_bin
    print("  [PASS] verify_stage1_g7.resolve_build_dir uses a private 0700 subdir and leaves --build-dir permissions untouched")


def _eval_wake_with_stub_lam(quads, fx, nx, ny):
    # gen_lam_ad calls find_lam_bin(ROOT) at import time; supply a temporary stub if `lam` is not visible in sandbox.
    orig_lam_bin = os.environ.get("LAM_BIN")
    with tempfile.TemporaryDirectory(prefix="test_kelvin_lam_") as tmp:
        if not orig_lam_bin:
            stub_lam = os.path.join(tmp, "lam")
            with open(stub_lam, "wb") as f:
                f.write(b"#!/bin/sh\nexit 0\n")
            os.chmod(stub_lam, 0o755)
            os.environ["LAM_BIN"] = stub_lam
        try:
            return opt_ad.eval_kelvin_wake_grid(quads, fx, nx=nx, ny=ny)
        finally:
            if orig_lam_bin is None:
                os.environ.pop("LAM_BIN", None)
            else:
                os.environ["LAM_BIN"] = orig_lam_bin


def test_kelvin_wake_amplitude_and_phase_p0_5() -> None:
    """
    Verify `optimize_hull_ad.eval_kelvin_wake_grid` matches the PR #48 / Wehausen & Laitone 13.36
    formula:
      zeta(x, y) = env(x) * (+g / (pi * U^3 * sqrt(nu)))
                   * sum_m (Re[B_+ e^{i(kx x + ky y)}] + Re[B_- e^{i(kx x - ky y)}]) * lw
    both on the centerline (single transverse mode sigma=0) AND off-centerline (y != 0) with
    multiple oblique modes (sigma > 0, ky != 0) and an off-centerline asymmetric source (y0 != 0,
    y_symmetric=False) so B_+ and B_- are distinct and independently verified!
    """
    vel = 4.0
    grav = 9.81
    nu = grav / (vel * vel)
    snu = math.sqrt(nu)
    half = 0.005  # tiny 1 cm x 1 cm source panel so Gauss 3x3 is exact to ~1e-8
    area = (2.0 * half) ** 2
    sigma_src = 2500.0  # strength m = sigma_src * area = 0.25 => O(1e-2 m) Kelvin waves (well above 1e-5 rounding)
    # p_meta = ((s_nx, s_c), (mu_eff, tr_mask)) => a_sig = 0.5 * s_nx * cr_x + area * s_c
    meta = [[0.0, sigma_src], [0.0, 0.0]]
    pref = grav / (opt_ad.PI * (vel ** 3) * snu)

    # Case A: Centerline single-mode (sigma = 0, kx = nu, ky = 0) + y_symmetric scaling
    x0, z0 = 4.0, -0.5
    quad_cl = [
        [x0 - half, -half, z0],
        [x0 + half, -half, z0],
        [x0 + half, +half, z0],
        [x0 - half, +half, z0],
    ]
    raw_w = 0.125
    fx_cl = {
        "velocity": vel,
        "gravity": grav,
        "density": 1025.0,
        "transom_weight": 0.0,
        "hollow_length": 0.0,
        "y_symmetric": False,
        "p_metas": [meta],
        "wakes": [],
        "sigma_weights": [[0.0, raw_w]],
    }
    res = _eval_wake_with_stub_lam([quad_cl], fx_cl, nx=49, ny=3)
    res_sym = _eval_wake_with_stub_lam([quad_cl], dict(fx_cl, y_symmetric=True), nx=49, ny=3)

    xs = res["xs"]
    zeta_cl = [row[0] for row in res["zeta"]]
    lw = raw_w * math.exp(-((nu / 12.0) ** 4))
    b_mag = sigma_src * area * math.exp(nu * z0)

    checked_cl = 0
    for x, z_got in zip(xs, zeta_cl):
        if x < 10.0:
            continue
        env = 0.5 * (1.0 + math.tanh((x - 4.0) / 0.5))
        z_exact = env * pref * (2.0 * b_mag * math.cos(nu * (x - x0))) * lw
        assert abs(z_got - round(z_exact, 5)) <= 1.5e-5, (
            f"Centerline x={x}: got {z_got}, expected {z_exact:.6f}"
        )
        checked_cl += 1
    assert checked_cl >= 10
    assert max(abs(z) for z in zeta_cl) > 1e-3, "Centerline wake must be non-trivial"
    for z_nosym, z_sym in zip(zeta_cl, [row[0] for row in res_sym["zeta"]]):
        assert abs(z_sym - 2.0 * z_nosym) <= 2e-5

    # Case B: Off-centerline asymmetric source (y0 = 1.25 != 0), multi-mode (sigma > 0 => ky != 0),
    # y_symmetric = False, evaluated at off-centerline field points y != 0.
    # Here B_+(sigma) = B_mag * exp(-i*(kx*x0 + ky*y0)) != B_-(sigma) = B_mag * exp(-i*(kx*x0 - ky*y0)),
    # so Re[B_+ e^{i(kx x + ky y)}] + Re[B_- e^{i(kx x - ky y)}]
    #    = B_mag * (cos(kx*(x-x0) + ky*(y-y0)) + cos(kx*(x-x0) - ky*(y-y0))).
    y0 = 1.25
    quad_off = [
        [x0 - half, y0 - half, z0],
        [x0 + half, y0 - half, z0],
        [x0 + half, y0 + half, z0],
        [x0 - half, y0 + half, z0],
    ]
    modes_multi = [[0.35, 0.20], [1.10, 0.15]]
    fx_off = dict(fx_cl, y_symmetric=False, sigma_weights=modes_multi)
    res_off = _eval_wake_with_stub_lam([quad_off], fx_off, nx=25, ny=10)
    xs_off, ys_off, grid_off = res_off["xs"], res_off["ys"], res_off["zeta"]

    checked_off = 0
    max_asym_diff = 0.0
    for ix, x in enumerate(xs_off):
        if x < 10.0:
            continue
        env = 0.5 * (1.0 + math.tanh((x - 4.0) / 0.5))
        for iy, y in enumerate(ys_off):
            if y == 0.0:
                continue
            acc_exact = 0.0
            acc_swapped = 0.0
            for sig, rw in modes_multi:
                kap = nu + sig * sig
                sk = math.sqrt(kap)
                kx = snu * sk
                ky = sig * sk
                lam = sk / snu
                lw_m = lam * rw * math.exp(-((kap / 12.0) ** 4))
                bm = sigma_src * area * math.exp(kap * z0)
                acc_exact += bm * (
                    math.cos(kx * (x - x0) + ky * (y - y0))
                    + math.cos(kx * (x - x0) - ky * (y - y0))
                ) * lw_m
                # Swapping B_+ and B_- shifts y0 -> -y0:
                acc_swapped += bm * (
                    math.cos(kx * (x - x0) + ky * (y + y0))
                    + math.cos(kx * (x - x0) - ky * (y + y0))
                ) * lw_m
            z_exact = env * pref * acc_exact
            z_swapped = env * pref * acc_swapped
            z_got = grid_off[ix][iy]
            assert abs(z_got - round(z_exact, 5)) <= 1.5e-5, (
                f"Off-CL ({x}, {y}): got {z_got}, expected {z_exact:.6f} (swapped={z_swapped:.6f})"
            )
            max_asym_diff = max(max_asym_diff, abs(z_exact - z_swapped))
            checked_off += 1
    assert checked_off >= 50
    assert max_asym_diff > 1e-4, "Test case must meaningfully distinguish B_+ from B_-"
    print(
        f"  [PASS] eval_kelvin_wake_grid matches PR #48 on centerline ({checked_cl} pts) and "
        f"off-centerline multi-mode asymmetric B+/B- ({checked_off} pts, max B+/B- sep={max_asym_diff:.4e})"
    )


def test_bake_reference_bricks_gates() -> None:
    with tempfile.TemporaryDirectory(prefix="test_brick_gates_") as tmp:
        hull, info = bake_ref.hull_wigley_catamaran()
        h = bake_ref.HULLS["wigley_catamaran"][1] * 2.0
        br = bake_ref.bake_two_level_brick(hull, h, coarse_factor=bake_ref.COARSE_FACTOR)
        base = os.path.join(tmp, "wigley_catamaran")
        bake_ref.write_two_level_brick_laminate(br, base, extra={"reference": info, "epsSdf": br["eps_sdf"]})

        assert bake_ref.GATE_IN_BAND_P50_OVER_H == 0.02
        res_ok = bake_ref.check_brick("wigley_catamaran", hull, info, base, n_pts=4000, seed=0)
        assert res_ok["ok"] is True, f"Expected pass, got failures: {res_ok['failures']}"
        assert res_ok["failures"] == []
        assert res_ok["gates"]["in_band_abs_err_p50_over_h_max"] == 0.02

        # Tightening in-band max gate must fail cleanly with explicit failure reason
        res_fail_band = bake_ref.check_brick(
            "wigley_catamaran", hull, info, base, n_pts=4000, seed=0, max_band_max_over_h=0.01
        )
        assert res_fail_band["ok"] is False
        assert any("in_band_abs_err_max_over_h" in f for f in res_fail_band["failures"]), res_fail_band["failures"]

        # Tightening volume gate must fail cleanly with explicit failure reason
        res_fail_vol = bake_ref.check_brick(
            "wigley_catamaran", hull, info, base, n_pts=4000, seed=0, max_vol_rel=1e-6
        )
        assert res_fail_vol["ok"] is False
        assert any("volume_brick_vs_table_rel" in f for f in res_fail_vol["failures"]), res_fail_vol["failures"]
    print("  [PASS] bake_reference_bricks.check_brick enforces tightened p50<=0.02h, max<=0.50h, and volume gates")


def main() -> int:
    print("Running P2-7 / P0-5 / P3 unit checks...")
    test_user_cache_root_permissions_and_symlink_rejection()
    test_source_digest_invalidation()
    test_ensure_cached_kernel_validation_and_concurrency()
    test_work_dir_digest_checks()
    test_verify_stage1_g7_build_dir_preserves_parent_perms()
    test_kelvin_wake_amplitude_and_phase_p0_5()
    test_bake_reference_bricks_gates()
    print("ALL P2-7 / P0-5 / P3 UNIT CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
