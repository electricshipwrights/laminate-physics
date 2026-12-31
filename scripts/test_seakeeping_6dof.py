#!/usr/bin/env python3
"""
Standalone verification suite for the 6-DOF host integrator in `scripts/seakeeping_helpers.py`:
  1. Validation of `acc_filter_gamma` bounds and analytical damping-bias formula.
  2. Quantitative harmonic-oscillator free-decay check verifying the exact analytical
     phase-lag damping bias (`gamma = 1.0` vs `gamma = 0.45`, `0.40`, `0.38`) in the
     compiled C99 `advance_fsi_6dof` integrator.
  3. Instrumented position/attitude limit detection (heave, roll, pitch) and unit quaternion norm.
  4. Roll tare (`mx_tare`) symmetry.
  5. Syntax/type-check of the generated Metal implicit-FSI host template (`make_implicit_fsi_metal_src`).
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import seakeeping_helpers as skh


def _clang_base() -> list[str]:
    clt_clang = "/Library/Developer/CommandLineTools/usr/bin/clang"
    clt_sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    if os.path.isfile(clt_clang) and os.path.isdir(clt_sdk):
        return [clt_clang, "-isysroot", clt_sdk]
    return ["clang"]


def _build_oscillator_and_clamp_harness(work_dir: str) -> str:
    harness_c = os.path.join(work_dir, "harness_6dof.c")
    harness_bin = os.path.join(work_dir, "harness_6dof")
    src = f"""#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

{skh.FSI_COMMON_STEP_C}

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
    double inertia_b[3] = {{ 2.0, 2.0, 2.0 }};
    RigidState6DOF st;
    memset(&st, 0, sizeof(st));
    st.quat[0] = 1.0;

    float tailA[34] = {{0}};
    float tailB[34] = {{0}};
    float sk6_out[8] = {{0}};
    int dof_mask = 63;
    if (mode == 0) sk6_out[4] = 500.0f;
    else if (mode == 1) sk6_out[5] = 200.0f;
    else sk6_out[6] = 200.0f;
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
    steps = 1600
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

    extrema_t, extrema_amp = [], []
    for i in range(15, len(t) - 2):
        if (wx[i - 1] <= 0.0 and wx[i] > 0.0) or (wx[i - 1] >= 0.0 and wx[i] < 0.0):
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
    tk = np.array(extrema_t[1:9])
    lk = np.log(np.array(extrema_amp[1:9]))
    slope, _ = np.polyfit(tk, lk, 1)
    omega_d = math.pi / float(np.mean(np.diff(tk)))
    sigma = -float(slope)
    return sigma / math.hypot(sigma, omega_d)


def test_gamma_validation():
    for bad in (0.0, -0.25, 1.01, float("nan"), float("inf")):
        try:
            skh.validate_acc_filter_gamma(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"validate_acc_filter_gamma({bad}) should have raised ValueError")
    print("[PASS] test_gamma_validation")


def test_harmonic_oscillator_damping_bias(harness_bin: str):
    hyd = skh.exact_hull_hydrostatics(skh.L_HULL, skh.B_WIGLEY, skh.T_DRAFT, 0.0)
    omega_n = hyd["omega_n_roll_est_rad_s"]
    dt = skh.DT
    zeta_true = 0.08

    zeta_1 = _measure_oscillator_zeta(harness_bin, omega_n, zeta_true, dt, 1.0)
    bias_1 = skh.acc_filter_damping_bias(omega_n, dt, 1.0)
    assert abs(bias_1["delta_zeta_filter"]) < 1e-15
    assert abs((zeta_1 - zeta_true) - bias_1["delta_zeta_total"]) < 5e-4

    for gamma in (0.45, 0.40, 0.38):
        zeta_g = _measure_oscillator_zeta(harness_bin, omega_n, zeta_true, dt, gamma)
        bias = skh.acc_filter_damping_bias(omega_n, dt, gamma)
        assert (zeta_g - zeta_1) < 0.0
        assert abs((zeta_g - zeta_1) - bias["delta_zeta_filter"]) < 1.2e-3
        assert abs((zeta_g - zeta_true) - bias["delta_zeta_total"]) < 1.5e-3
    print("[PASS] test_harmonic_oscillator_damping_bias")


def test_clamps_and_roll_tare(harness_bin: str):
    expected = [
        (0, "z", 2, skh.POS_LIMITS_M[2]),
        (1, "roll", 3, skh.ANG_LIMITS_RAD[0]),
        (2, "pitch", 4, skh.ANG_LIMITS_RAD[1]),
    ]
    for mode, dof_name, hit_idx, lim in expected:
        res = subprocess.run([harness_bin, "clamp", str(mode)], check=True, capture_output=True, text=True)
        line = res.stdout.strip()
        m_hits = re.search(r"hits=(\d+),(\d+),(\d+),(\d+),(\d+),(\d+)", line)
        assert m_hits, line
        hits_tuple = tuple(int(m_hits.group(i)) for i in range(1, 7))
        assert hits_tuple[hit_idx] > 0, hits_tuple
        m_q = re.search(r"qnorm=([0-9.eE+-]+)", line)
        assert abs(float(m_q.group(1)) - 1.0) < 1e-10, line
        m_val = re.search(rf"{dof_name}=([0-9.eE+-]+)", line)
        assert abs(float(m_val.group(1)) - lim) < 1e-6, line

    def eval_tare(bias, pert, tare):
        res = subprocess.run(
            [harness_bin, "tare", f"{bias:.8f}", f"{pert:.8f}", f"{tare:.8f}"],
            check=True, capture_output=True, text=True,
        )
        r_s, w_s = res.stdout.strip().split()
        return float(r_s), float(w_s)

    roll_eq, wx_eq = eval_tare(12.5, 0.0, 12.5)
    assert abs(roll_eq) < 1e-12 and abs(wx_eq) < 1e-12
    roll_pos, wx_pos = eval_tare(12.5, +7.0, 12.5)
    roll_neg, wx_neg = eval_tare(12.5, -7.0, 12.5)
    assert abs(roll_pos + roll_neg) < 1e-8 and abs(wx_pos + wx_neg) < 1e-7
    print("[PASS] test_clamps_and_roll_tare")


def test_metal_fsi_template_syntax(work_dir: str):
    if sys.platform != "darwin":
        print("[SKIP] test_metal_fsi_template_syntax (macOS only)")
        return
    for with_roll in (False, True):
        src = skh.make_implicit_fsi_metal_src(
            4, 4, 4,
            cell_floats=skh.CELL_FLOATS,
            tail_floats=skh.TAIL_FLOATS,
            sk6_out_floats=skh.SK6_OUT_FLOATS,
            decls_c="",
            init_calls_c="",
            dispatch_c="",
            reduce_call_c="",
            with_roll=with_roll,
        )
        m_path = os.path.join(work_dir, f"implicit_fsi_{int(with_roll)}.m")
        with open(m_path, "w", encoding="utf-8") as f:
            f.write(src)
        subprocess.run([*_clang_base(), "-O2", "-fobjc-arc", "-fsyntax-only", m_path], check=True)
    print("[PASS] test_metal_fsi_template_syntax")


def main():
    test_gamma_validation()
    with tempfile.TemporaryDirectory() as td:
        harness_bin = _build_oscillator_and_clamp_harness(td)
        test_harmonic_oscillator_damping_bias(harness_bin)
        test_clamps_and_roll_tare(harness_bin)
        test_metal_fsi_template_syntax(td)
    print("\nAll seakeeping 6-DOF host integrator tests PASSED.")


if __name__ == "__main__":
    main()
