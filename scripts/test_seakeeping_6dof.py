#!/usr/bin/env python3
"""
Standalone verification suite for REVIEW.md P1-8 (6-DOF host integrator in
`scripts/run_seakeeping_waves.py`) and P2-7 (dead `/Users/avi` fallback and fixed `/tmp`
build directory).

Verifies:
  1. Module import, absence of `/Users/avi` and fixed `/tmp/` defaults, `lam_cache`
     private build dir + env-var override, and CLI flags (`--acc-filter-gamma`,
     `--use-explicit-weight`).
  2. Clean compilation of embedded C99 and Objective-C/Metal 6-DOF host templates
     (`FSI_COMMON_STEP_C`, `make_fsi_host_c_src`, `make_fsi_host_metal_src`).
  3. Quantitative harmonic-oscillator free-decay check verifying the exact analytical
     phase-lag damping bias of the exponential acceleration filter (`gamma = 1.0` vs
     `gamma = 0.45`, `0.40`, `0.38`) in the compiled C99 `advance_fsi_6dof` integrator.
  4. Instrumented position/attitude limit detection (heave, roll, pitch): hitting any
     clamp increments per-DOF `clamp_hits`, emits a loud warning on stderr, and marks
     the RAO invalid (`rao_valid == False`) instead of silently succeeding.
  5. Roll tare (`mx_tare`) symmetry and equilibrium accounting (`calm_water_tare` vs
     `explicit_weight`), plus backward compatibility when optional `mx_tare` argv is
     omitted (as called by `run_seakeeping_irregular.py`).
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import lam_cache
import run_seakeeping_waves as rsw


def _clang_base() -> list[str]:
    clt_clang = "/Library/Developer/CommandLineTools/usr/bin/clang"
    clt_sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    if os.path.isfile(clt_clang) and os.path.isdir(clt_sdk):
        return [clt_clang, "-isysroot", clt_sdk]
    return ["clang"]


def test_p2_7_hygiene_and_cli():
    for fname in ("run_seakeeping_waves.py", "run_seakeeping_irregular.py"):
        src_path = os.path.join(SCRIPT_DIR, fname)
        with open(src_path, "r", encoding="utf-8") as f:
            src = f.read()
        assert "/Users/avi" not in src, f"Found dead hard-coded /Users/avi path in {fname}"
        assert '"/tmp/' not in src and "'/tmp/" not in src and "/tmp/lam_seakeeping_build" not in src, (
            f"Found fixed /tmp/ default path in {fname}"
        )

    # Importing run_seakeeping_waves must NOT eagerly create a fresh LAM_SEAKEEPING_BUILD_DIR:
    with tempfile.TemporaryDirectory() as td:
        fresh = os.path.join(td, "lazy_build_dir_not_created_at_import")
        env = os.environ.copy()
        env["LAM_SEAKEEPING_BUILD_DIR"] = fresh
        subprocess.run(
            [sys.executable, "-c", f"import sys; sys.path.insert(0, {SCRIPT_DIR!r}); import run_seakeeping_waves"],
            check=True, env=env,
        )
        assert not os.path.exists(fresh), "Importing run_seakeeping_waves eagerly created BUILD_DIR"

    # Default get_build_dir() must live inside private per-user lam_cache root when env var is unset:
    old_env = os.environ.pop("LAM_SEAKEEPING_BUILD_DIR", None)
    try:
        default_dir = rsw.get_build_dir()
        cache_root = lam_cache.user_cache_root()
        assert os.path.commonpath([default_dir, cache_root]) == cache_root, (
            f"Expected default build dir {default_dir!r} inside private cache root {cache_root!r}"
        )
        assert os.path.isdir(default_dir), f"Expected build dir {default_dir!r} to exist"
    finally:
        if old_env is not None:
            os.environ["LAM_SEAKEEPING_BUILD_DIR"] = old_env

    # Env-var override must still be honored and validated as private 0700 dir:
    with tempfile.TemporaryDirectory() as td:
        custom = os.path.join(td, "custom_seakeeping_build")
        old_env = os.environ.get("LAM_SEAKEEPING_BUILD_DIR")
        os.environ["LAM_SEAKEEPING_BUILD_DIR"] = custom
        try:
            got = rsw.get_build_dir()
            assert got == os.path.abspath(custom)
            assert (os.stat(got).st_mode & 0o077) == 0, "Expected private 0700 permissions on override build dir"
        finally:
            if old_env is None:
                os.environ.pop("LAM_SEAKEEPING_BUILD_DIR", None)
            else:
                os.environ["LAM_SEAKEEPING_BUILD_DIR"] = old_env

    # CLI flags & validation:
    ap = rsw.build_arg_parser()
    ns_default = ap.parse_args([])
    assert ns_default.acc_filter_gamma is None
    assert ns_default.use_explicit_weight is False
    assert ns_default.write_metal_snapshot is False
    assert ns_default.settle_tol == rsw.DEFAULT_SETTLE_TOL
    assert ns_default.max_sim_time_2dof == rsw.DEFAULT_MAX_SIM_TIME_2DOF_S
    assert ns_default.max_sim_time_6dof == rsw.DEFAULT_MAX_SIM_TIME_6DOF_S

    ns_custom = ap.parse_args([
        "--acc-filter-gamma", "1.0",
        "--use-explicit-weight",
        "--write-metal-snapshot",
        "--settle-tol", "0.015",
        "--max-sim-time-2dof", "30.0",
        "--max-sim-time-6dof", "60.0",
    ])
    assert ns_custom.acc_filter_gamma == 1.0
    assert ns_custom.use_explicit_weight is True
    assert ns_custom.write_metal_snapshot is True
    assert ns_custom.settle_tol == 0.015
    assert ns_custom.max_sim_time_2dof == 30.0
    assert ns_custom.max_sim_time_6dof == 60.0

    for bad in (0.0, -0.25, 1.01, float("nan"), float("inf")):
        try:
            rsw.validate_acc_filter_gamma(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"validate_acc_filter_gamma({bad}) should have raised ValueError")

    for bad_tol in (0.0, -0.01, 1.0, 1.5, float("nan"), float("inf")):
        try:
            rsw.validate_settle_tol(bad_tol)
        except ValueError:
            pass
        else:
            raise AssertionError(f"validate_settle_tol({bad_tol}) should have raised ValueError")

    print("[PASS] test_p2_7_hygiene_and_cli")


def _build_oscillator_and_clamp_harness(work_dir: str) -> str:
    """Compile a C99 test harness embedding `rsw.FSI_COMMON_STEP_C` directly."""
    harness_c = os.path.join(work_dir, "harness_6dof.c")
    harness_bin = os.path.join(work_dir, "harness_6dof")
    src = f"""#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

{rsw.FSI_COMMON_STEP_C}

static void run_oscillator(double omega_n, double zeta_true, double dt, double gamma, int steps, double phi0) {{
    double inertia_b[3] = {{ 1.0, 1.0, 1.0 }};
    double c44 = omega_n * omega_n;
    double b44 = 2.0 * zeta_true * omega_n;
    RigidState6DOF st;
    memset(&st, 0, sizeof(st));
    euler_zyx_to_quat(phi0, 0.0, 0.0, st.quat);

    float tailA[34] = {{0}};
    float tailB[34] = {{0}};
    float sk6_out[8] = {{0}};

    for (int step = 0; step < steps; step++) {{
        double roll = 0.0, pitch = 0.0, yaw = 0.0;
        quat_to_euler_zyx(st.quat, &roll, &pitch, &yaw);
        double mx = -c44 * roll - b44 * st.omega[0];
        sk6_out[5] = (float)mx;
        advance_fsi_6dof(
            &st, step, (1 << 3), 0, 0, dt,
            0.0, 1.0, 0.0, 1.0, inertia_b, gamma,
            0.0, 0.0, 0.0, 0.0, sk6_out, tailA, tailB
        );
        quat_to_euler_zyx(st.quat, &roll, &pitch, &yaw);
        printf("%.8f %.12e %.12e\\n", (step + 1) * dt, roll, st.omega[0]);
    }}
}}

static void run_clamp_test(int mode) {{
    // mode 0 = heave clamp, mode 1 = roll clamp, mode 2 = pitch clamp
    double inertia_b[3] = {{ 2.0, 2.0, 2.0 }};
    RigidState6DOF st;
    memset(&st, 0, sizeof(st));
    st.quat[0] = 1.0;

    float tailA[34] = {{0}};
    float tailB[34] = {{0}};
    float sk6_out[8] = {{0}};
    int dof_mask = 63;
    if (mode == 0) {{
        sk6_out[4] = 500.0f; // large +Fz to drive heave past +0.14 m
    }} else if (mode == 1) {{
        sk6_out[5] = 200.0f; // large +Mx to drive roll past +pi/4
    }} else if (mode == 2) {{
        sk6_out[6] = 200.0f; // large +My to drive pitch past +pi/4
    }}
    for (int step = 0; step < 80; step++) {{
        advance_fsi_6dof(
            &st, step, dof_mask, 0, 0, 0.005,
            0.0, 1.0, 0.0, 10.0, inertia_b, 1.0,
            0.0, 0.0, 0.0, 0.0, sk6_out, tailA, tailB
        );
    }}
    double roll = 0.0, pitch = 0.0, yaw = 0.0;
    quat_to_euler_zyx(st.quat, &roll, &pitch, &yaw);
    double qnorm = sqrt(st.quat[0]*st.quat[0] + st.quat[1]*st.quat[1] + st.quat[2]*st.quat[2] + st.quat[3]*st.quat[3]);
    printf("z=%.9f vz=%.9f roll=%.9f pitch=%.9f yaw=%.9f qnorm=%.12f hits=%d,%d,%d,%d,%d,%d\\n",
           st.pos[2], st.vel[2], roll, pitch, yaw, qnorm,
           st.clamp_hits[0], st.clamp_hits[1], st.clamp_hits[2],
           st.clamp_hits[3], st.clamp_hits[4], st.clamp_hits[5]);
}}

static void run_mx_tare_test(double mx_bias, double mx_pert, double mx_tare) {{
    double inertia_b[3] = {{ 5.0, 50.0, 50.0 }};
    RigidState6DOF st;
    memset(&st, 0, sizeof(st));
    st.quat[0] = 1.0;

    float tailA[34] = {{0}};
    float tailB[34] = {{0}};
    float sk6_out[8] = {{0}};
    for (int step = 0; step < 40; step++) {{
        double roll = 0.0, pitch = 0.0, yaw = 0.0;
        quat_to_euler_zyx(st.quat, &roll, &pitch, &yaw);
        double restoring = -120.0 * roll;
        sk6_out[5] = (float)(mx_bias + mx_pert + restoring);
        advance_fsi_6dof(
            &st, step, (1 << 3), 0, 0, 0.005,
            0.0, 1.0, 0.0, 150.0, inertia_b, 1.0,
            0.0, 0.0, mx_tare, 0.0, sk6_out, tailA, tailB
        );
    }}
    double roll = 0.0, pitch = 0.0, yaw = 0.0;
    quat_to_euler_zyx(st.quat, &roll, &pitch, &yaw);
    printf("%.12e %.12e\\n", roll, st.omega[0]);
}}

int main(int argc, char** argv) {{
    if (argc < 2) return 1;
    if (strcmp(argv[1], "osc") == 0) {{
        run_oscillator(atof(argv[2]), atof(argv[3]), atof(argv[4]), atof(argv[5]), atoi(argv[6]), atof(argv[7]));
    }} else if (strcmp(argv[1], "clamp") == 0) {{
        run_clamp_test(atoi(argv[2]));
    }} else if (strcmp(argv[1], "tare") == 0) {{
        run_mx_tare_test(atof(argv[2]), atof(argv[3]), atof(argv[4]));
    }} else {{
        return 2;
    }}
    return 0;
}}
"""
    with open(harness_c, "w", encoding="utf-8") as f:
        f.write(src)
    subprocess.run(
        [*_clang_base(), "-O2", "-Wall", "-Wextra", "-Wno-unused-function", "-Werror", harness_c, "-lm", "-o", harness_bin],
        check=True,
    )
    return harness_bin


def _measure_oscillator_zeta(harness_bin: str, omega_n: float, zeta_true: float, dt: float, gamma: float) -> float:
    steps = 1600  # 8.0 s (~8 periods at omega_n = 6.35 rad/s)
    res = subprocess.run(
        [harness_bin, "osc", f"{omega_n:.8f}", f"{zeta_true:.8f}", f"{dt:.8f}", f"{gamma:.8f}", str(steps), "0.10"],
        check=True, capture_output=True, text=True,
    )
    t_list, phi_list, wx_list = [], [], []
    for line in res.stdout.strip().splitlines():
        ts, ps, ws = line.split()
        t_list.append(float(ts))
        phi_list.append(float(ps))
        wx_list.append(float(ws))
    t = np.array(t_list)
    phi = np.array(phi_list)
    wx = np.array(wx_list)

    # Find half-period extrema via quadratic interpolation around wx zero crossings (skip initial startup peak):
    extrema_t = []
    extrema_amp = []
    for i in range(15, len(t) - 2):
        if (wx[i - 1] <= 0.0 and wx[i] > 0.0) or (wx[i - 1] >= 0.0 and wx[i] < 0.0):
            # Parabolic peak fit on phi[i-1..i+1]
            y0, y1, y2 = phi[i - 1], phi[i], phi[i + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-18 else 0.0
            delta = max(-1.0, min(1.0, delta))
            t_pk = t[i] + delta * dt
            y_pk = y1 - 0.25 * (y0 - y2) * delta
            if not extrema_t or (t_pk - extrema_t[-1]) > 0.25:
                extrema_t.append(t_pk)
                extrema_amp.append(abs(y_pk))

    assert len(extrema_amp) >= 8, f"Expected >= 8 extrema, got {len(extrema_amp)}"
    # Fit ln(|phi_k|) vs t_k over peaks 1..9 to avoid any step-0 filter startup transient:
    tk = np.array(extrema_t[1:9])
    lk = np.log(np.array(extrema_amp[1:9]))
    slope, _ = np.polyfit(tk, lk, 1)  # slope = -zeta_eff * omega_n_eff
    half_periods = np.diff(tk)
    omega_d = math.pi / float(np.mean(half_periods))
    # Re(s) = slope = -zeta_eff * omega_n_eff, Im(s) = omega_d = omega_n_eff * sqrt(1 - zeta_eff^2)
    sigma = -float(slope)
    zeta_eff = sigma / math.hypot(sigma, omega_d)
    return zeta_eff


def test_harmonic_oscillator_damping_bias(harness_bin: str):
    """
    Verify on a linear harmonic oscillator mirror using the actual C99 `advance_fsi_6dof`
    that low-pass filtering acceleration with `gamma < 1` introduces NEGATIVE artificial
    damping matching:
      Delta zeta_filter = -0.5 * omega_n * dt * (1 - gamma) / gamma
      Delta zeta_total  = -0.5 * omega_n * dt * (0.5 + (1 - gamma) / gamma)
    """
    hyd = rsw.exact_hull_hydrostatics(rsw.L_HULL, rsw.B_WIGLEY, rsw.T_DRAFT, 0.0)
    omega_n = hyd["omega_n_roll_est_rad_s"]  # ~6.35 rad/s
    dt = rsw.DT                              # 0.005 s
    zeta_true = 0.08

    zeta_1 = _measure_oscillator_zeta(harness_bin, omega_n, zeta_true, dt, 1.0)
    bias_1 = rsw.acc_filter_damping_bias(omega_n, dt, 1.0)
    assert bias_1["model"] == "first_order_pure_restoring_force_estimate"
    assert abs(bias_1["delta_zeta_filter"]) < 1e-15
    assert abs((zeta_1 - zeta_true) - bias_1["delta_zeta_total"]) < 5e-4, (
        f"gamma=1.0 damping shift mismatch: empirical={zeta_1 - zeta_true:.6f}, "
        f"analytical={bias_1['delta_zeta_total']:.6f}"
    )

    for gamma in (0.45, 0.40, 0.38):
        zeta_g = _measure_oscillator_zeta(harness_bin, omega_n, zeta_true, dt, gamma)
        bias = rsw.acc_filter_damping_bias(omega_n, dt, gamma)
        emp_filter_shift = zeta_g - zeta_1
        emp_total_shift = zeta_g - zeta_true

        # Phase lag on restoring force reduces apparent damping (negative damping bias):
        assert emp_filter_shift < 0.0, f"Expected negative damping shift for gamma={gamma}, got {emp_filter_shift}"
        assert abs(emp_filter_shift - bias["delta_zeta_filter"]) < 1.2e-3, (
            f"gamma={gamma} filter shift mismatch: empirical={emp_filter_shift:.6f}, "
            f"analytical={bias['delta_zeta_filter']:.6f}"
        )
        assert abs(emp_total_shift - bias["delta_zeta_total"]) < 1.5e-3, (
            f"gamma={gamma} total shift mismatch: empirical={emp_total_shift:.6f}, "
            f"analytical={bias['delta_zeta_total']:.6f}"
        )
        print(
            f"  [osc gamma={gamma:.2f}] zeta_emp={zeta_g:.5f} (true={zeta_true:.5f}): "
            f"filter_shift={emp_filter_shift:+.5f} vs analytic {bias['delta_zeta_filter']:+.5f}, "
            f"total_shift={emp_total_shift:+.5f} vs analytic {bias['delta_zeta_total']:+.5f}"
        )

    print("[PASS] test_harmonic_oscillator_damping_bias")


def test_position_and_attitude_clamps_and_rao_invalidation(harness_bin: str):
    """
    Verify heave, roll, and pitch clamp hits increment `clamp_hits`, enforce limits cleanly,
    and cause `analyze_wave_run` / `analyze_6dof_wave_run` to emit a visible warning and
    flag `rao_valid == False`.
    """
    expected = [
        (0, "z", 2, rsw.POS_LIMITS_M[2]),
        (1, "roll", 3, rsw.ANG_LIMITS_RAD[0]),
        (2, "pitch", 4, rsw.ANG_LIMITS_RAD[1]),
    ]
    for mode, dof_name, hit_idx, lim in expected:
        res = subprocess.run([harness_bin, "clamp", str(mode)], check=True, capture_output=True, text=True)
        line = res.stdout.strip()
        m_hits = re.search(r"hits=(\d+),(\d+),(\d+),(\d+),(\d+),(\d+)", line)
        assert m_hits, f"Failed to parse clamp output: {line}"
        hits_tuple = tuple(int(m_hits.group(i)) for i in range(1, 7))
        assert hits_tuple[hit_idx] > 0, f"Expected {dof_name} clamp hits > 0, got {hits_tuple}"
        m_q = re.search(r"qnorm=([0-9.eE+-]+)", line)
        assert abs(float(m_q.group(1)) - 1.0) < 1e-10, f"Quaternion lost unit norm after clamp: {line}"

        m_val = re.search(rf"{dof_name}=([0-9.eE+-]+)", line)
        assert abs(float(m_val.group(1)) - lim) < 1e-6, f"Expected {dof_name} clamped at {lim}, got {line}"

        # Build a clean settled synthetic wave trace (6+ periods) and verify RAO invalidation on clamp hit:
        omega_e = 5.0
        k_w = 1.6755
        amp = 0.04
        rows = []
        for s in range(1, 1601):
            t = s * rsw.DT
            rows.append({
                "step": float(s), "t": t,
                "x_cg": 0.01 * math.cos(omega_e * t),
                "y_cg": 0.01 * math.sin(omega_e * t),
                "z_cg": 0.03 * math.cos(omega_e * t),
                "roll": 0.05 * math.sin(omega_e * t),
                "pitch": 0.04 * math.sin(omega_e * t),
                "yaw": 0.02 * math.cos(omega_e * t),
                "fx": 10.0, "fy": 0.0, "fz": 1471.5,
                "mx": 0.0, "my": 0.0, "mz": 0.0,
                "eta_up": amp * math.cos(omega_e * t),
                "eta_mid": amp * math.cos(omega_e * t),
            })

        perf_clamped = {
            "clamp_hits_x": hits_tuple[0],
            "clamp_hits_y": hits_tuple[1],
            "clamp_hits_z": hits_tuple[2],
            "clamp_hits_roll": hits_tuple[3],
            "clamp_hits_pitch": hits_tuple[4],
            "clamp_hits_yaw": hits_tuple[5],
            "clamp_hits_total": sum(hits_tuple),
        }
        hits_dict = rsw.extract_position_limit_hits(perf_clamped)
        assert hits_dict[dof_name] > 0 and hits_dict["total"] == sum(hits_tuple)

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            m2 = rsw.analyze_wave_run(
                rows, omega_e, k_w, amp, rsw.B_WIGLEY, 8.0,
                position_limit_hits=hits_dict, acc_filter_gamma=1.0, label=f"test_{dof_name}",
            )
            m6 = rsw.analyze_6dof_wave_run(
                rows, omega_e, k_w, amp, rsw.B_WIGLEY, 8.0,
                position_limit_hits=hits_dict, acc_filter_gamma=1.0, label=f"test_6dof_{dof_name}",
            )
        stderr_txt = err_buf.getvalue()
        assert "WARNING" in stderr_txt and "INVALID" in stderr_txt, (
            f"Expected loud stderr warning when {dof_name} clamp hit, got: {stderr_txt!r}"
        )
        assert m2["rao_valid"] is False and "rao_invalid_reason" in m2
        assert m6["rao_valid"] is False and "rao_invalid_reason" in m6
        assert m2["position_limit_hits"][dof_name] == hits_tuple[hit_idx]
        assert m6["position_limit_hits"][dof_name] == hits_tuple[hit_idx]
        assert m2["acc_filter_gamma"] == 1.0 and m6["acc_filter_gamma"] == 1.0

    # Verify unclamped run is marked rao_valid == True with no warning:
    err_clean = io.StringIO()
    with contextlib.redirect_stderr(err_clean):
        m_ok = rsw.analyze_wave_run(
            rows, omega_e, k_w, amp, rsw.B_WIGLEY, 8.0,
            position_limit_hits=rsw.extract_position_limit_hits({}),
            acc_filter_gamma=1.0, label="clean",
        )
    assert m_ok["rao_valid"] is True
    assert "rao_invalid_reason" not in m_ok
    assert err_clean.getvalue() == ""

    # Verify run_seakeeping_irregular clamp validity helper flags clamped runs identically,
    # and defaults to the wide 3.20 m 4-wall basin with unfiltered gamma = 1.0 (Issue #79):
    import run_seakeeping_irregular as rsi
    assert rsi.GRID["tag"] == rsw.GRID_BASIN["tag"], f"Expected GRID_BASIN default, got {rsi.GRID['tag']}"
    assert rsi.BC_MODE == "basin_stokes_4wall", f"Expected basin_stokes_4wall default, got {rsi.BC_MODE}"
    hyd_dummy = {"mass_kg": 150.0, "I44_kgm2": 5.0, "I55_kgm2": 84.0, "I66_kgm2": 84.0}
    default_gamma_arg = float(rsi.fsi_args(10, rsw.DOF_2DOF_HEAVE_PITCH, hyd_dummy, 1.0, 0.0, 0.0, 0)[8])
    assert abs(default_gamma_arg - rsw.DEFAULT_ACC_FILTER_GAMMA_2DOF) < 1e-9, (
        f"Expected default gamma_relax={rsw.DEFAULT_ACC_FILTER_GAMMA_2DOF}, got {default_gamma_arg}"
    )
    err_irr = io.StringIO()
    with contextlib.redirect_stderr(err_irr):
        h_irr, ok_irr, reason_irr = rsi._eval_clamp_validity({"z": 3, "total": 3}, label="irr_test")
    assert ok_irr is False and reason_irr is not None and h_irr["z"] == 3
    assert "WARNING" in err_irr.getvalue() and "INVALID" in err_irr.getvalue()

    # Verify bins_match_digest error message never tells users to run non-existent --prep:
    with tempfile.TemporaryDirectory() as td:
        fake_c = os.path.join(td, "seakeeping_fsi_c")
        fake_m = os.path.join(td, "seakeeping_fsi_metal")
        open(fake_c, "w").close()
        open(fake_m, "w").close()
        err_dig = io.StringIO()
        with contextlib.redirect_stderr(err_dig):
            matched = rsw.bins_match_digest({
                "head": {"grid": rsw.GRID_HEAD, "gdir": td, "fsi_c": fake_c, "fsi_metal": fake_m}
            })
        assert matched is False
        assert "--prep" not in err_dig.getvalue(), f"Stale --prep wording in digest notice: {err_dig.getvalue()!r}"

    print("[PASS] test_position_and_attitude_clamps_and_rao_invalidation")


def test_wave_settling_convergence_and_invalidation():
    """
    Verify Issue #76 settling convergence check:
      1. Steady multi-period response passes (`settled=True`, `rao_valid=True`).
      2. Growing transient response (like the old 4.5 s run) fails (`settled=False`,
         `hit_cap_unsettled=True`, `rao_valid=False`, loud stderr warning).
      3. Beating roll response passing through a beat crest (single flat period pair)
         must NOT falsely trigger convergence.
      4. 6-DOF symmetry floor ignores unexcited near-zero DOFs while enforcing settling
         on excited roll/heave/pitch modes.
    """
    omega_e = 6.283185307179586  # T_e = 1.0 s
    k_w = 2.0944
    amp = 0.04

    def make_rows(n_steps, env_z, env_pitch, env_roll=lambda t: 0.0):
        out = []
        for s in range(1, n_steps + 1):
            t = s * rsw.DT
            out.append({
                "step": float(s), "t": t,
                "x_cg": 0.0, "y_cg": 0.0,
                "z_cg": env_z(t) * math.cos(omega_e * t),
                "roll": env_roll(t) * math.sin(omega_e * t),
                "pitch": env_pitch(t) * math.sin(omega_e * t),
                "yaw": 0.0,
                "fx": 15.0, "fy": 0.0, "fz": 1471.5,
                "mx": 0.0, "my": 0.0, "mz": 0.0,
                "eta_up": amp * math.cos(omega_e * t),
                "eta_mid": amp * math.cos(omega_e * t),
            })
        return out

    # 1. Growing transient (4.5 s, growing exponentially like old benchmark):
    rows_grow = make_rows(900, lambda t: 0.060 * (1.0 - math.exp(-t / 3.0)), lambda t: 0.08 * (1.0 - math.exp(-t / 2.5)))
    err_grow = io.StringIO()
    with contextlib.redirect_stderr(err_grow):
        m_grow = rsw.analyze_wave_run(rows_grow, omega_e, k_w, amp, rsw.B_WIGLEY, 10.0, label="grow", max_sim_time_s=4.5)
    assert m_grow["settled"] is False
    assert m_grow["settling"]["hit_cap_unsettled"] is True
    assert m_grow["rao_valid"] is False
    assert "unsettled" in m_grow["rao_invalid_reason"]
    assert "WARNING" in err_grow.getvalue() and "INVALID" in err_grow.getvalue()

    # 2. Settled steady response (7 periods):
    rows_ok = make_rows(1400, lambda t: 0.030 * (1.0 - math.exp(-t / 0.5)), lambda t: 0.06 * (1.0 - math.exp(-t / 0.5)))
    err_ok = io.StringIO()
    with contextlib.redirect_stderr(err_ok):
        m_ok = rsw.analyze_wave_run(rows_ok, omega_e, k_w, amp, rsw.B_WIGLEY, 10.0, label="settled", max_sim_time_s=25.0)
    assert m_ok["settled"] is True
    assert m_ok["mean_forces_settled"] is False
    assert m_ok["settling"]["checks_harmonic_motions_only"] is True
    assert m_ok["settling"]["mean_forces_settled"] is False
    assert len(m_ok["settling"]["mean_fx_per_period_N"]) == m_ok["settling"]["periods_completed"]
    assert m_ok["settling"]["hit_cap_unsettled"] is False
    assert m_ok["rao_valid"] is True
    assert m_ok["settling"]["max_recent_rel_change"] <= 0.02
    assert err_ok.getvalue() == ""

    # 3. Beating roll mode stopped right after its first beat crest (periods 4->5 nearly flat,
    #    preceded by steep growth): must NOT falsely settle!
    def beat_roll(t):
        return 0.15 * (1.0 - 0.8 * math.exp(-t / 8.0) * math.cos(0.70 * t))
    rows_beat_crest = make_rows(1000, lambda t: 0.030, lambda t: 0.050, env_roll=beat_roll)
    err_beat = io.StringIO()
    with contextlib.redirect_stderr(err_beat):
        m_beat = rsw.analyze_6dof_wave_run(rows_beat_crest, omega_e, k_w, amp, rsw.B_WIGLEY, 10.0, label="beat_crest")
    assert m_beat["settled"] is False
    assert m_beat["settling"]["per_dof"]["roll"]["settled"] is False
    assert m_beat["settling"]["per_dof"]["heave"]["settled"] is True
    assert m_beat["settling"]["per_dof"]["yaw"]["excited"] is False
    assert m_beat["settling"]["per_dof"]["yaw"]["settled"] is True
    assert m_beat["rao_valid"] is False

    print("[PASS] test_wave_settling_convergence_and_invalidation")


def test_roll_tare_symmetry_and_gravity_accounting(harness_bin: str):
    """Verify `mx_tare` restores exact +/- roll symmetry and equilibrium accounting is explicit."""
    mx_bias = 12.5
    mx_pert = 7.0

    def eval_tare(bias, pert, tare):
        res = subprocess.run(
            [harness_bin, "tare", f"{bias:.8f}", f"{pert:.8f}", f"{tare:.8f}"],
            check=True, capture_output=True, text=True,
        )
        r_s, w_s = res.stdout.strip().split()
        return float(r_s), float(w_s)

    # Zero perturbation with matching mx_tare stays at exact zero roll:
    roll_eq, wx_eq = eval_tare(mx_bias, 0.0, mx_bias)
    assert abs(roll_eq) < 1e-12 and abs(wx_eq) < 1e-12, f"Expected exact zero equilibrium, got ({roll_eq}, {wx_eq})"

    # Opposite +/- perturbations with mx_tare == mx_bias produce exact odd symmetry:
    roll_pos, wx_pos = eval_tare(mx_bias, +mx_pert, mx_bias)
    roll_neg, wx_neg = eval_tare(mx_bias, -mx_pert, mx_bias)
    assert roll_pos > 1e-3 and roll_neg < -1e-3
    assert abs(roll_pos + roll_neg) < 1e-8, f"Tared roll asymmetry: +={roll_pos}, -={roll_neg}"
    assert abs(wx_pos + wx_neg) < 1e-7, f"Tared wx asymmetry: +={wx_pos}, -={wx_neg}"

    # Without mx_tare (tare = 0), the bias breaks symmetry visibly:
    roll_untared_pos, _ = eval_tare(mx_bias, +mx_pert, 0.0)
    roll_untared_neg, _ = eval_tare(mx_bias, -mx_pert, 0.0)
    assert abs(roll_untared_pos + roll_untared_neg) > 1e-2, "Expected visible bias when mx_tare is omitted"

    # Check resolve_gravity_tares metadata for both modes:
    hyd = rsw.exact_hull_hydrostatics(rsw.L_HULL, rsw.B_WIGLEY, rsw.T_DRAFT, 0.0)
    calm = {"fz_tare_N": hyd["weight_N"] + 11.2, "mx_tare_Nm": 0.35, "my_tare_Nm": -1.8}
    eq_tare = rsw.resolve_gravity_tares(hyd, calm, use_explicit_weight=False)
    assert eq_tare["gravity_model"] == "calm_water_tare"
    assert abs(eq_tare["fz_tare_N"] - calm["fz_tare_N"]) < 1e-9
    assert abs(eq_tare["mx_tare_Nm"] - 0.35) < 1e-9
    assert abs(eq_tare["my_tare_Nm"] - (-1.8)) < 1e-9
    assert abs(eq_tare["calm_buoyancy_residual_N"] - 11.2) < 1e-3

    eq_wt = rsw.resolve_gravity_tares(hyd, calm, use_explicit_weight=True)
    assert eq_wt["gravity_model"] == "explicit_weight"
    assert abs(eq_wt["fz_tare_N"] - hyd["weight_N"]) < 1e-9
    assert eq_wt["mx_tare_Nm"] == 0.0 and eq_wt["my_tare_Nm"] == 0.0

    print("[PASS] test_roll_tare_symmetry_and_gravity_accounting")


def test_generated_c99_and_metal_host_templates_compile(work_dir: str):
    """
    Verify the full generated C99 and Objective-C/Metal host templates compile cleanly
    with `clang`, and execute the stub-linked C99 binary both:
      - with 17 args (omitting optional `mx_tare`, backward-compatible with `run_seakeeping_irregular.py`)
      - with 18 args (passing explicit `mx_tare`) and forcing a clamp hit to verify
        stderr warning + stdout `clamp_hits_*` token parsing!
    """
    tiny_grid = {
        "tag": "tiny_test",
        "nx": 4, "ny": 4, "nz": 4,
        "n_cells": 64,
        "x_min_cell": -0.1, "y_min_cell": -0.1,
        "ix_probe_up": 1, "iy_probe_up": 1,
        "ix_probe_mid": 2, "iy_probe_mid": 1,
    }
    c_src = rsw.make_fsi_host_c_src(tiny_grid)
    m_src = rsw.make_fsi_host_metal_src(tiny_grid)

    c_path = os.path.join(work_dir, "seakeeping_fsi_c_gen.c")
    m_path = os.path.join(work_dir, "seakeeping_fsi_metal_gen.m")
    stub_path = os.path.join(work_dir, "stubs.c")
    bin_path = os.path.join(work_dir, "seakeeping_fsi_c_gen")

    with open(c_path, "w", encoding="utf-8") as f:
        f.write(c_src)
    with open(m_path, "w", encoding="utf-8") as f:
        f.write(m_src)

    # Stub stages copy buffer; reducer emits large Fz (600 N) to trigger heave clamp when forced.
    unique_stages, _ = rsw.parse_schedule(rsw.SCHEDULE)
    n_stages = len(unique_stages)
    stub_lines = [
        "#include <stdint.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
    ]
    for i in range(n_stages):
        stub_lines.append(
            f"void lam_mod_c_{i}(int32_t n, const float* src, const float* tail, float* dst, uint32_t* flt) "
            f"{{ (void)tail; (void)flt; memcpy(dst, src, (size_t)n * 17 * sizeof(float)); }}"
        )
    stub_lines.append(
        f"void lam_mod_c_{n_stages}(int32_t n, const float* src, const float* tail, float* out, uint32_t* flt) {{"
        "  (void)n; (void)src; (void)flt;"
        "  out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 0.0f;"
        "  out[4] = (tail[9] > 0.5f) ? 600.0f : 0.0f;"
        "  out[5] = 0.0f; out[6] = 0.0f; out[7] = 0.0f;"
        "}"
    )
    with open(stub_path, "w", encoding="utf-8") as f:
        f.write("\n".join(stub_lines) + "\n")

    clang = _clang_base()
    # Compile + link generated C99 host:
    subprocess.run([*clang, "-O2", "-Wall", "-Wextra", "-Werror", c_path, stub_path, "-lm", "-o", bin_path], check=True)
    # Syntax/type-check generated Objective-C/Metal host (macOS only; Linux CI lacks Foundation/Metal headers):
    if sys.platform == "darwin":
        subprocess.run([*clang, "-O2", "-fobjc-arc", "-fsyntax-only", m_path], check=True)
    # Also verify `craft=True` host templates (PR #51 `craft.bin` + trailing settling args) syntax-check cleanly:
    c_craft_path = os.path.join(work_dir, "seakeeping_fsi_craft_c_gen.c")
    with open(c_craft_path, "w", encoding="utf-8") as f:
        f.write(rsw.make_fsi_host_c_src(tiny_grid, craft=True))
    subprocess.run([*clang, "-O2", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", c_craft_path], check=True)
    if sys.platform == "darwin":
        m_craft_path = os.path.join(work_dir, "seakeeping_fsi_craft_m_gen.m")
        with open(m_craft_path, "w", encoding="utf-8") as f:
            f.write(rsw.make_fsi_host_metal_src(tiny_grid, craft=True))
        subprocess.run([*clang, "-O2", "-fobjc-arc", "-fsyntax-only", m_craft_path], check=True)

    # Prepare tiny binary input buffer:
    in_floats = rsw.CELL_FLOATS * tiny_grid["n_cells"] + rsw.TAIL_FLOATS
    buf = np.zeros(in_floats, dtype=np.float32)
    tail = buf[rsw.CELL_FLOATS * tiny_grid["n_cells"]:]
    tail[0], tail[1], tail[2] = 4.0, 4.0, 4.0
    tail[3] = 0.005  # dt
    tail[4] = 0.05   # dx
    tail[9] = 0.0    # w_amp_target (0 => stub Fz = 0, unclamped)
    tail[14] = 0.55  # w_h
    tail[24] = 1.0   # qw = 1
    in_bin = os.path.join(work_dir, "tiny_in.bin")
    out_bin = os.path.join(work_dir, "tiny_out.bin")
    tr_csv = os.path.join(work_dir, "tiny_trace.csv")
    buf.tofile(in_bin)

    # 1. Backward-compatible 17-arg invocation (no mx_tare, unclamped):
    args17 = [
        bin_path, in_bin, out_bin, "20", "63",
        "10.0", "2.0", "2.0", "2.0", "5.0", "0.0", "1.0",
        "0.0", "0.0", "0.0", "0", "0", tr_csv,
    ]
    res_ok = subprocess.run(args17, check=True, capture_output=True, text=True)
    perf_ok = rsw.parse_perf_line(res_ok.stdout)
    hits_ok = rsw.extract_position_limit_hits(perf_ok)
    assert hits_ok["total"] == 0, f"Expected 0 clamp hits, got {hits_ok}"
    assert res_ok.stderr.strip() == ""

    # 2. 18-arg invocation (with explicit mx_tare) triggering heave clamp:
    tail[9] = 1.0  # trigger stub Fz = 600 N -> huge acceleration -> hits z limit 0.14 m
    buf.tofile(in_bin)
    args18 = [
        bin_path, in_bin, out_bin, "40", "63",
        "10.0", "2.0", "2.0", "2.0", "5.0", "0.0", "1.0",
        "0.0", "0.0", "0.0", "0", "0", tr_csv, "0.25",
    ]
    res_clamped = subprocess.run(args18, check=True, capture_output=True, text=True)
    perf_cl = rsw.parse_perf_line(res_clamped.stdout)
    hits_cl = rsw.extract_position_limit_hits(perf_cl)
    assert hits_cl["z"] > 0 and hits_cl["total"] == hits_cl["z"], f"Expected heave clamp hits, got {hits_cl}"
    assert "WARNING" in res_clamped.stderr and "RAO invalid" in res_clamped.stderr, (
        f"Expected C99 host stderr clamp warning, got: {res_clamped.stderr!r}"
    )

    # 3. Optional settling args (22-arg C99 invocation): steady/zero motion stops early before max_steps!
    tail[9] = 0.04  # small w_amp_target (<= 0.5 => stub Fz = 0 => steady zero response)
    buf.tofile(in_bin)
    args_settle = [
        bin_path, in_bin, out_bin, "4000", "20",
        "10.0", "2.0", "2.0", "2.0", "6.2831853", "0.0", "1.0",
        "0.0", "0.0", "0.0", "0", "0", tr_csv, "0.0",
        "0.02", "2.0", "5", "3",
    ]
    res_st = subprocess.run(args_settle, check=True, capture_output=True, text=True)
    perf_st = rsw.parse_perf_line(res_st.stdout)
    assert perf_st["settled"] == 1 and perf_st["settled_periods"] == 5, f"Expected early settling at 5T, got {perf_st}"
    assert perf_st["steps"] < 4000 and perf_st["max_steps"] == 4000, f"Expected early stop < 4000 steps, got {perf_st}"

    # 4. Contact with the tank floor: every wall cell stores its distance to the hull.
    cells = buf[: rsw.CELL_FLOATS * tiny_grid["n_cells"]].reshape(4, 4, 4, rsw.CELL_FLOATS)
    cells[:, :, 0, 2] = -1.25
    cells[:, :, 3, 2] = -2.0
    cells[..., 3] = 0.05 * 1.1  # the lid is open air, so its distance does not count
    for gap_cells, hits in ((0.6, 0), (0.4, 20), (-1.0, 20)):
        cells[:, :, 0, 3] = 0.05 * 5.0
        cells[1, 2, 0, 3] = 0.05 * (gap_cells + 0.5)
        buf.tofile(in_bin)
        res_w = subprocess.run(args17, check=True, capture_output=True, text=True)
        hits_w = rsw.extract_position_limit_hits(rsw.parse_perf_line(res_w.stdout))
        assert hits_w["wall"] == hits_w["total"] == hits, f"gap {gap_cells}: {hits_w}"
        assert ("touched the tank floor on 20 steps, first at t=0.005 s" in res_w.stderr) == (hits > 0), res_w.stderr

    # A step touching the floor and a side wall counts once.
    cells[:, 0, :, 2] = -1.25
    cells[1, 0, 2, 3] = 0.0
    buf.tofile(in_bin)
    res_w = subprocess.run(args17, check=True, capture_output=True, text=True)
    assert rsw.parse_perf_line(res_w.stdout)["wall_hits"] == 20, res_w.stdout
    assert "tank floor on 20 steps" in res_w.stderr and "tank -y wall on 20 steps" in res_w.stderr, res_w.stderr

    print("[PASS] test_generated_c99_and_metal_host_templates_compile")


def main():
    test_p2_7_hygiene_and_cli()
    with tempfile.TemporaryDirectory() as td:
        harness_bin = _build_oscillator_and_clamp_harness(td)
        test_harmonic_oscillator_damping_bias(harness_bin)
        test_position_and_attitude_clamps_and_rao_invalidation(harness_bin)
        test_wave_settling_convergence_and_invalidation()
        test_roll_tare_symmetry_and_gravity_accounting(harness_bin)
        test_generated_c99_and_metal_host_templates_compile(td)
    print("\nAll seakeeping 6-DOF host integrator & P2-7 tests PASSED.")


if __name__ == "__main__":
    main()
