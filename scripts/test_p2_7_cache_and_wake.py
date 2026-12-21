#!/usr/bin/env python3
"""
Unit tests for REVIEW P2-7 (`lam_cache.py` source-digest cache & per-user permissions),
REVIEW P0-5 leftover (`optimize_hull_ad.eval_kelvin_wake_grid` amplitude & phase), and
REVIEW P3 (`bake_reference_bricks.check_brick` explicit in-band and volume gates).
"""
from __future__ import annotations

import math
import os
import stat
import sys
import tempfile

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
    print("  [PASS] user_cache_root enforces 0700 and rejects symlinks")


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


def test_ensure_cached_kernel_hit_and_invalidation() -> None:
    import lam_sim

    with tempfile.TemporaryDirectory(prefix="test_ensure_cache_") as tmp:
        fake_lam = os.path.join(tmp, "lam")
        with open(fake_lam, "wb") as f:
            f.write(b"lam-binary-v1")
        os.chmod(fake_lam, 0o755)
        cache_root = os.path.join(tmp, "cache")
        os.makedirs(cache_root, mode=0o700)
        ad_corpus = os.path.join(ROOT, "lam_ad", "kochin_ad.lay")

        calls = []
        orig_compile = lam_sim.compile_kernel

        def fake_compile(lam_bin, corpus_lay, entry, out_dir, dims="", build_sim=False, **kwargs):
            calls.append((lam_bin, corpus_lay, entry, out_dir, dims, build_sim))
            os.makedirs(out_dir, exist_ok=True)
            bpath = os.path.join(out_dir, "bench_c")
            with open(bpath, "wb") as bf:
                bf.write(b"#!/bin/sh\nexit 0\n")
            os.chmod(bpath, 0o755)

        lam_sim.compile_kernel = fake_compile
        try:
            d1 = lam_cache.ensure_cached_kernel(
                fake_lam, ad_corpus, "ad0_prep_panels",
                prefix="lam_ad0", required_bins=("bench_c",), dims="P=256",
                cache_root=cache_root,
            )
            assert len(calls) == 1

            # Second call with identical inputs -> cache hit (no recompile)
            d2 = lam_cache.ensure_cached_kernel(
                fake_lam, ad_corpus, "ad0_prep_panels",
                prefix="lam_ad0", required_bins=("bench_c",), dims="P=256",
                cache_root=cache_root,
            )
            assert d2 == d1 and len(calls) == 1

            # Tampered stamp -> forces recompile
            with open(os.path.join(d1, ".build_stamp"), "w", encoding="utf-8") as sf:
                sf.write("stale_digest\n")
            d3 = lam_cache.ensure_cached_kernel(
                fake_lam, ad_corpus, "ad0_prep_panels",
                prefix="lam_ad0", required_bins=("bench_c",), dims="P=256",
                cache_root=cache_root,
            )
            assert d3 == d1 and len(calls) == 2

            # Compiler binary update -> new cache directory & recompile
            with open(fake_lam, "wb") as f:
                f.write(b"lam-binary-v2")
            d4 = lam_cache.ensure_cached_kernel(
                fake_lam, ad_corpus, "ad0_prep_panels",
                prefix="lam_ad0", required_bins=("bench_c",), dims="P=256",
                cache_root=cache_root,
            )
            assert d4 != d1 and len(calls) == 3
        finally:
            lam_sim.compile_kernel = orig_compile
    print("  [PASS] ensure_cached_kernel reuses valid cache and invalidates on stamp/compiler changes")


def test_kelvin_wake_amplitude_and_phase_p0_5() -> None:
    """
    Verify `optimize_hull_ad.eval_kelvin_wake_grid` matches the PR #48 / Wehausen & Laitone 13.36
    formula:
      zeta(x, y) = env(x) * (+g / (pi * U^3 * sqrt(nu)))
                   * sum_m (Re[B_+ e^{i(kx x + ky y)}] + Re[B_- e^{i(kx x - ky y)}]) * lw
    on a single submerged source panel at x = x_src_mean = 4.0, y = 0, z = -0.5.
    For a small source panel centered at (x0, 0, z0) with sigma_val > 0 and mu = 0:
      B_+(sigma) = B_-(sigma) = sigma_val * area * exp(kappa * z0) * exp(-i * kx * x0)
    So on the centerline y = 0 with a single sigma = 0 mode (kx = nu, ky = 0, lam = 1):
      Re[B_+ e^{i kx x}] + Re[B_- e^{i kx x}] = 2 * B_0 * cos(nu * (x - x0))
      (with y_symmetric=True folding B_+ + B_- -> 2*B_0, so Re[(2B_0) e^{ip}] + Re[(2B_0) e^{ip}] = 4*B_0*cos(nu*(x-x0))).
    The old buggy formula gave half the amplitude and sin(nu*(x-x0)) (90 deg out of phase)!
    """
    vel = 4.0
    grav = 9.81
    nu = grav / (vel * vel)
    snu = math.sqrt(nu)
    x0, z0 = 4.0, -0.5
    half = 0.005  # tiny 1 cm x 1 cm source panel so Gauss 3x3 is exact to ~1e-8
    quad = [
        [x0 - half, -half, z0],
        [x0 + half, -half, z0],
        [x0 + half, +half, z0],
        [x0 - half, +half, z0],
    ]
    # meta = ((sigma, mu), (tr_mask, unused))
    sigma_src = 2.5
    meta = [[sigma_src, 0.0], [0.0, 0.0]]
    raw_w = 0.125
    fx = {
        "velocity": vel,
        "gravity": grav,
        "density": 1025.0,
        "transom_weight": 0.0,
        "hollow_length": 0.0,
        "y_symmetric": False,
        "p_metas": [meta],
        "wakes": [],
        "sigma_weights": [[0.0, raw_w]],  # single transverse mode sigma = 0 => kx = nu, ky = 0, lam = 1
    }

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
            res = opt_ad.eval_kelvin_wake_grid([quad], fx, nx=49, ny=3)
            fx_sym = dict(fx, y_symmetric=True)
            res_sym = opt_ad.eval_kelvin_wake_grid([quad], fx_sym, nx=49, ny=3)
        finally:
            if orig_lam_bin is None:
                os.environ.pop("LAM_BIN", None)
            else:
                os.environ["LAM_BIN"] = orig_lam_bin

    xs = res["xs"]
    zeta_cl = [row[0] for row in res["zeta"]]

    area = (2.0 * half) ** 2
    # At sigma = 0: kappa = nu, kx = nu, ky = 0, lam = 1, k_cap = 12.0
    lw = raw_w * math.exp(-((nu / 12.0) ** 4))
    b_mag = sigma_src * area * math.exp(nu * z0)
    pref = grav / (opt_ad.PI * (vel ** 3) * snu)

    # Check downstream points (x >= 10 m, where env ~ 1.0)
    checked = 0
    for x, z_got in zip(xs, zeta_cl):
        if x < 10.0:
            continue
        env = 0.5 * (1.0 + math.tanh((x - 4.0) / 0.5))
        # Exact PR #48 formula: Re[B_+ e^{i kx x}] + Re[B_- e^{i kx x}] = 2 * b_mag * cos(nu * (x - x0))
        z_exact = env * pref * (2.0 * b_mag * math.cos(nu * (x - x0))) * lw
        # Old buggy formula would have been +0.5 * 2 * b_mag * sin(nu*(x-x0)) = half amplitude & 90 deg shifted
        assert abs(z_got - round(z_exact, 5)) <= 1.5e-5, (
            f"At x={x}: got {z_got}, expected {z_exact:.6f} (PR #48 formula)"
        )
        checked += 1
    assert checked >= 10

    # Also verify scales linearly with y_symmetric=True (2x)
    for z_nosym, z_sym in zip(zeta_cl, [row[0] for row in res_sym["zeta"]]):
        assert abs(z_sym - 2.0 * z_nosym) <= 2e-5
    print(f"  [PASS] eval_kelvin_wake_grid matches PR #48 amplitude & cosine phase across {checked} downstream probes")


def test_bake_reference_bricks_gates() -> None:
    with tempfile.TemporaryDirectory(prefix="test_brick_gates_") as tmp:
        hull, info = bake_ref.hull_wigley_catamaran()
        h = bake_ref.HULLS["wigley_catamaran"][1] * 2.0
        br = bake_ref.bake_two_level_brick(hull, h, coarse_factor=bake_ref.COARSE_FACTOR)
        base = os.path.join(tmp, "wigley_catamaran")
        bake_ref.write_two_level_brick_laminate(br, base, extra={"reference": info, "epsSdf": br["eps_sdf"]})

        res_ok = bake_ref.check_brick("wigley_catamaran", hull, info, base, n_pts=4000, seed=0)
        assert res_ok["ok"] is True, f"Expected pass, got failures: {res_ok['failures']}"
        assert res_ok["failures"] == []
        assert "in_band_abs_err_max_over_h_max" in res_ok["gates"]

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
    print("  [PASS] bake_reference_bricks.check_brick enforces in-band and volume gates and reports failures")


def main() -> int:
    print("Running P2-7 / P0-5 / P3 unit checks...")
    test_user_cache_root_permissions_and_symlink_rejection()
    test_source_digest_invalidation()
    test_ensure_cached_kernel_hit_and_invalidation()
    test_kelvin_wake_amplitude_and_phase_p0_5()
    test_bake_reference_bricks_gates()
    print("ALL P2-7 / P0-5 / P3 UNIT CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
