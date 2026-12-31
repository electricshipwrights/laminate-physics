#!/usr/bin/env python3
"""
3D 6-DOF Vessel-in-Waves Free-Surface VOF Seakeeping Driver for `lam_seakeeping/seakeeping.lam`
(26 GPU dispatches/step + coupled Quaternion Newton-Euler 6-DOF Rigid-Body FSI in Unified Apple Metal Memory).

Supports locked-DOF modes via `dof_mask` (`bit 0..5 = surge, sway, heave, roll, pitch, yaw`):
  - `dof_mask = 20` (Heave + Pitch): Journee (1992) towing-carriage 2-DOF head-wave mode on `160 x 32 x 20` (`102,400` cells)
  - `dof_mask = 28` (Heave + Roll + Pitch): Calm-water 3D Free Roll Decay mode on `128 x 64 x 20` (`163,840` cells)
  - `dof_mask = 63` (Surge + Sway + Heave + Roll + Pitch + Yaw): Full 6-DOF directional oblique & beam-wave basin mode on `128 x 64 x 20` (`163,840` cells)

Benchmarks & Validations:
1. Analytic 3D SE(3) SDF Smooth Cut-Cell Aperture vs. Binary Voxel Staircase 6-DOF Hydrostatics:
   - Archimedes buoyancy F_z vs. exact rho * g * nabla_0 = 1471.50 N
   - Sub-cell heave stiffness C_33(dz) across 21 sub-cell vertical offsets
   - Pitch restoring stiffness C_55 & spurious longitudinal force F_x at 3.0 deg pitch
   - Roll metacentric restoring stiffness C_44 & spurious lateral force F_y at 5.0 deg roll
2. 10-Step Full 6-DOF (`dof_mask = 63`) Oblique-Wave (beta = 135 deg) C99 `-O3` vs. Apple M1 Metal GPU Parity
   across all 2,129,920 state floats (260 3D kernel dispatches) + all 6 rigid-body coordinates.
3. Locked-2-DOF (`dof_mask = 20`) Journee (1992, DUT Report 0909) Wigley Hull IV Head-Wave RAO Sweep
   (lambda/L in {0.75, 1.00, 1.25, 1.50, 2.00}, Fr = 0.20) + Flared Hard-Chine V-Hull (`chine = 0.75`) comparison.
4. 6-DOF Calm-Water Free Roll Decay (`dof_mask = 28`, phi_0 = 10.0 deg, 4-wall absorbing beach):
   Round-bilge Wigley Hull IV (`chine = 0.00`) vs. Equal-Displacement Flared Hard-Chine V-Hull (`chine = 0.75`)
   natural roll period T_n,phi (vs. analytical metacentric GM_T) and logarithmic-decrement vortex/wave damping zeta_phi.
5. Full 6-DOF (`dof_mask = 63`) Directional Wave Heading Sweep (beta in {180, 135, 90} deg, lambda/L = 1.25):
   Simultaneous Surge, Sway, Heave, Roll, Pitch, Yaw RAOs + 2nd-order longitudinal & lateral wave drift forces
   compared against 64-bit 6-DOF Salvesen-Tuck-Faltinsen (1970) oblique strip theory, including beam-sea
   (beta = 90 deg) resonant roll comparison between Wigley IV and the Flared Hard-Chine V-Hull.
"""
import argparse
import cmath
import csv
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from lam_cache import (
    _ensure_private_dir,
    compute_source_digest,
    user_cache_root,
    user_work_dir,
    verify_work_digest,
    write_work_digest,
)
from lam_cli import find_lam_bin
from lam_sim import (
    _clang_cmd,
    _patch_metal_driver_for_batching,
    check_tank_size,
    check_volume_drift,
    compile_kernel,
    compile_kernel_modules,
    emit_embedded_msl_source,
    count_leaves,
    emit_read_val,
    emit_write_val,
    eval_volume_drift,
    parse_c_abi,
    parse_fault_bits,
    parse_metal_abi,
    parse_schedule,
)
from sdf_brick_py import analytic_wigley_phi_body, build_two_level_brick_py
from sdf_foil_py import Foil3D, lam_params

ROOT = os.path.dirname(SCRIPT_DIR)
SK_DIR = os.path.join(ROOT, "lam_seakeeping")

sys.path.insert(0, SK_DIR if os.path.isfile(os.path.join(SK_DIR, "gen_lam_seakeeping.py")) else SCRIPT_DIR)
import gen_lam_seakeeping as oracle
import irregular_sea

CORPUS = os.path.join(SK_DIR, "seakeeping.lay")
PROBS = os.path.join(SK_DIR, "problems.json")


def get_build_dir():
    """Lazily resolve and validate the private per-user build/work directory (never creates dirs at import time)."""
    override = os.environ.get("LAM_SEAKEEPING_BUILD_DIR", "").strip()
    if override:
        return _ensure_private_dir(override)
    return user_work_dir("lam_seakeeping_build")


_default_build_dir = get_build_dir


def __getattr__(name):
    if name == "BUILD_DIR":
        return get_build_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# 6-DOF host integrator defaults & safety bounds (recorded in every output JSON):
# Default gamma = 1.0 disables artificial acceleration low-pass filtering (which added
# negative numerical damping proportional to (1 - gamma)/gamma in v1); v2 cut-cell FSI
# runs stably at gamma = 1.0 across all 2-DOF, 3-DOF roll-decay, and 6-DOF basin cases.
DEFAULT_ACC_FILTER_GAMMA_2DOF = 1.0
DEFAULT_ACC_FILTER_GAMMA_6DOF = 1.0
POS_LIMITS_M = (0.35, 0.45, 0.14)
ANG_LIMITS_RAD = (math.pi / 4.0, math.pi / 4.0, math.pi / 2.0)

# Regular-wave settling convergence defaults (Issue #76):
# Require `DEFAULT_SETTLE_CONSEC_DIFFS` consecutive period-to-period amplitude changes AND
# the trailing window peak-to-trough span to stay within `DEFAULT_SETTLE_TOL` (2%) across
# all excited active DOFs (preventing false early stops at beat crests/troughs).
DEFAULT_SETTLE_TOL = 0.02
DEFAULT_SETTLE_MIN_PERIODS = 5
DEFAULT_SETTLE_CONSEC_DIFFS = 3
DEFAULT_MAX_SIM_TIME_2DOF_S = 25.0
DEFAULT_MAX_SIM_TIME_6DOF_S = 50.0
SETTLE_AMP_FLOOR_RAO = 0.05

# 6-DOF Buffer ABI Constants (17 floats/cell + 34 tail floats (dims + cfg) + 161 irregular-sea floats
# (`sea = (enable, Arr[SkWaveComp, 32])`) -> 8 reduced wrench scalars). Kernels without `sea` read the
# 34-float prefix only, so all pre-existing tail offsets are unchanged.
# Cell layout: [alpha, nu_t, bc, phi, chi, x, y, z, u, v, w, p_rgh, p_prev, rhs, ox, oy, oz]
CELL_FLOATS = 17
CFG_TAIL_FLOATS = 34
TAIL_FLOATS = CFG_TAIL_FLOATS + irregular_sea.SEA_TAIL_FLOATS
SK6_OUT_FLOATS = 8

DX = 0.05
DT = 0.005
WATER_DEPTH_H = 0.55   # iz=1..11 water (top of iz=11 is z = 0.000 m), iz=12..18 air, iz=0 floor, iz=19 atm
Z_MIN_CELL = -0.575    # iz=0 floor center at -0.575 m (bed face z = -0.550 m)

# Dual Warp-Aligned 3D Numerical Wave Tanks (both have NY * NZ divisible by 32-thread Apple M1 SIMDgroup!):
GRID_HEAD = {
    "tag": "head102k",
    "nx": 160,
    "ny": 32,
    "nz": 20,
    "n_cells": 160 * 32 * 20,          # 102,400 cells (8.0 m x 1.6 m x 1.0 m)
    "x_min_cell": -3.475,              # x in [-3.50, +4.50] m
    "y_min_cell": -0.775,              # y in [-0.80, +0.80] m (exact mirror symmetry y <-> -y)
    "ix_probe_up": 33,                 # x = -1.825 m (0.325 m ahead of bow)
    "iy_probe_up": 2,                  # y = -0.675 m
    "ix_probe_mid": 70,                # x = +0.025 m (midship lateral gauge)
    "iy_probe_mid": 2,                 # y = -0.675 m
}

GRID_BASIN = {
    "tag": "basin164k",
    "nx": 128,
    "ny": 64,
    "nz": 20,
    "n_cells": 128 * 64 * 20,          # 163,840 cells (6.4 m x 3.2 m x 1.0 m, NY*NZ = 1280 = 40*32)
    "x_min_cell": -3.075,              # x in [-3.10, +3.30] m
    "y_min_cell": -1.575,              # y in [-1.60, +1.60] m (exact mirror symmetry y <-> -y)
    "ix_probe_up": 22,                 # x = -1.975 m (windward unrelaxed interior bc == 0)
    "iy_probe_up": 15,                 # y = -0.825 m (windward unrelaxed interior bc == 0)
    "ix_probe_mid": 62,                # x = +0.025 m (midship lateral windward gauge)
    "iy_probe_mid": 15,                # y = -0.825 m
}

# Delft-scale open-water calm-drag grid (W = 4.80 m total / 3.60 m unsponged interior, h = 1.40 m,
# blockage A_m/(W_eff*h) ~ 1.3% vs Delft Tank 1's 0.71%, depth Froude F_nh = 0.293).
GRID_DELFT = {
    "tag": "delft553k",
    "nx": 160,
    "ny": 96,
    "nz": 36,
    "n_cells": 160 * 96 * 36,          # 552,960 cells (8.0 m x 4.8 m x 1.8 m, dx = 5 cm)
    "x_min_cell": -3.575,              # x in [-3.60, +4.40] m
    "y_min_cell": -2.375,              # y in [-2.40, +2.40] m (exact mirror symmetry y <-> -y)
    "z_min_cell": -1.425,              # iz=0 bed center at -1.425 m (bed face z = -1.40 m, h = 1.40 m)
    "water_depth_m": 1.40,             # iz=1..28 water (1.40 m), iz=29..34 air (0.30 m), iz=35 atm
    "ix_probe_up": 28,
    "iy_probe_up": 20,
    "ix_probe_mid": 72,
    "iy_probe_mid": 20,
}

# DOF Bitmasks (bit 0..5 = surge, sway, heave, roll, pitch, yaw)
DOF_2DOF_HEAVE_PITCH = 20              # (1<<2) | (1<<4): locked 2-DOF towing carriage
DOF_ROLL_DECAY = 28                    # (1<<2) | (1<<3) | (1<<4): free heave + roll + pitch
DOF_6DOF_ALL = 63                      # 0b111111: full 6-DOF surge, sway, heave, roll, pitch, yaw

# Journee (1992) Wigley Hull IV Principal Parameters (L/B = 5, C_M = 2/3, C_B = 4/9)
L_HULL = 3.00
B_WIGLEY = 0.60
B_CHINE_EQ = B_WIGLEY * (4.0 / 9.0) / (4.0 / 9.0 - 0.75 / 9.0)  # 0.7384615 m (exact 0.150 m^3 equal displacement)
T_DRAFT = 0.1875
F_DECK = 0.160
EPS_SDF = 0.85 * DX
FROUDE = 0.20
GRAV = 9.81
RHO_W = 1000.0
U_INF = FROUDE * math.sqrt(GRAV * L_HULL)  # 1.08499 m/s
WAVE_AMP = 0.040                           # A = 4.0 cm for head-wave sweep
WAVE_AMP_6DOF = 0.035                      # A = 3.5 cm for directional 6-DOF oblique/beam basin sweep
OMEGA_MOOR_6DOF = 1.15                     # Soft horizontal carriage mooring natural freq (rad/s, << omega_e)
# Static-yaw calm-water Munk destabilizing slope dMz/dpsi for bare Wigley IV at Fr=0.20 in basin164k (h=0.55 m),
# measured at about 135 N*m/rad at both yaw=-2 and -4 deg (8-12 s mean, heave/pitch free). Remeasure it if the
# pressure or momentum scheme changes. Passed per-hull only for Wigley IV forward-speed 6-DOF cases so net yaw
# stiffness stays at 1.25 * I66 * OMEGA_MOOR_6DOF^2 (~139.5 N*m/rad -> ~1.15 rad/s).
WIGLEY_BASIN_MUNK_NM_PER_RAD = 135.0

N_POISSON_SWEEPS = 18
DISPATCHES_PER_STEP = 1 + 1 + 1 + N_POISSON_SWEEPS + 1  # 22 pipeline stages/step (even!)
TURB_MODEL = "sa"


def _mom_stage_for_turb(turb_model: str = None) -> str:
    tm = (turb_model or TURB_MODEL).strip().lower()
    if tm == "sst":
        return "sk2_mom_sst_predict"
    if tm == "sa":
        return "sk2_mom_sa_predict"
    raise ValueError(f"Unsupported turbulence model: {tm!r} (expected 'sa' or 'sst')")


SCHEDULE = (
    f"sk0_sdf_hull:1,{_mom_stage_for_turb('sa')}:1,sk3_prgh_rhs_init:1,"
    f"sk4_prgh_poisson:{N_POISSON_SWEEPS},sk5_vof_vel_step:1"
)


# =============================================================================
# 1. Analytical 6-DOF Hydrostatics & Salvesen-Tuck-Faltinsen Strip-Theory Oracles
# =============================================================================

def exact_hull_hydrostatics(L_h, B_h, T_h, chine):
    vol = L_h * B_h * T_h * (4.0 / 9.0 - chine / 9.0)
    mass = RHO_W * vol
    weight_N = mass * GRAV
    awp = (2.0 / 3.0) * L_h * B_h
    c33 = RHO_W * GRAV * awp

    # Vertical center of buoyancy z_B (below design waterline z = 0) and transverse/longitudinal metacenters:
    z_b = -T_h * (3.0 - chine) / (2.0 * (4.0 - chine))
    ixx_wp = (4.0 / 105.0) * L_h * (B_h ** 3)
    bm_t = ixx_wp / vol
    gm_t = z_b + bm_t  # with z_cg,0 = 0.0 at the design waterline
    c44 = RHO_W * GRAV * vol * gm_t

    iyy_wp = (1.0 / 30.0) * B_h * (L_h ** 3)
    c55 = RHO_W * GRAV * (iyy_wp + vol * z_b)  # exact rho*g*(I_yy^wp + V*(z_B - z_G)) with z_G = 0

    # Standard ITTC/Journee principal moments of inertia (k_xx = 0.35 B, k_yy = k_zz = 0.25 L):
    i44 = mass * ((0.35 * B_h) ** 2)
    i55 = mass * ((0.25 * L_h) ** 2)
    i66 = mass * ((0.25 * L_h) ** 2)

    # Analytical undamped roll natural period including ~20% sectional roll added inertia A_44:
    a44_est = 0.20 * i44
    omega_n_roll = math.sqrt(max(c44, 1e-6) / (i44 + a44_est))
    period_n_roll = 2.0 * math.pi / omega_n_roll

    return {
        "volume_m3": vol,
        "mass_kg": mass,
        "weight_N": weight_N,
        "A_wp_m2": awp,
        "z_B_m": z_b,
        "BM_T_m": bm_t,
        "GM_T_m": gm_t,
        "C33_N_per_m": c33,
        "C44_Nm_per_rad": c44,
        "C55_Nm_per_rad": c55,
        "I44_kgm2": i44,
        "I55_kgm2": i55,
        "I66_kgm2": i66,
        "omega_n_roll_est_rad_s": omega_n_roll,
        "period_n_roll_est_s": period_n_roll,
    }


def validate_acc_filter_gamma(gamma):
    val = float(gamma)
    if not math.isfinite(val) or val <= 0.0 or val > 1.0:
        raise ValueError(f"acc_filter_gamma must be in (0, 1], got {gamma!r}")
    return val


def validate_settle_tol(tol):
    val = float(tol)
    if not math.isfinite(val) or val <= 0.0 or val >= 1.0:
        raise ValueError(f"settle_tol must be in (0, 1), got {tol!r}")
    return val


def acc_filter_damping_bias(omega_n, dt, gamma):
    """
    First-order pure-restoring-force linear-oscillator estimate of the critical-damping
    shift (Delta zeta = zeta_apparent - zeta_true) for the 6-DOF host integrator with
    exponential acceleration low-pass filter
    `a_eff[n] = gamma * a_raw[n] + (1 - gamma) * a_eff[n-1]` (gamma in (0, 1]):

      - filter_delay_steps   = (1 - gamma) / gamma   (0 when gamma = 1.0)
      - explicit_delay_steps = 0.5                   (explicit velocity + trapezoidal position)
      - delta_zeta_filter    = -0.5 * omega_n * dt * (1 - gamma) / gamma
      - delta_zeta_total     = -0.5 * omega_n * dt * (0.5 + (1 - gamma) / gamma)

    Phase lag on a restoring force injects energy (negative damping bias, so
    zeta_apparent < zeta_true and any ratio of two lightly-damped modes is inflated).
    Note: this first-order estimate models a pure restoring force only and omits
    added-mass acceleration coupling and fluid-response phase lag.
    """
    g = validate_acc_filter_gamma(gamma)
    filter_delay_steps = (1.0 - g) / g
    explicit_delay_steps = 0.5
    total_delay_steps = explicit_delay_steps + filter_delay_steps
    delta_zeta_filter = -0.5 * omega_n * dt * filter_delay_steps
    delta_zeta_total = -0.5 * omega_n * dt * total_delay_steps
    return {
        "model": "first_order_pure_restoring_force_estimate",
        "acc_filter_gamma": g,
        "omega_n_rad_s": float(omega_n),
        "dt_s": float(dt),
        "filter_delay_steps": filter_delay_steps,
        "explicit_delay_steps": explicit_delay_steps,
        "total_delay_steps": total_delay_steps,
        "delta_zeta_filter": delta_zeta_filter,
        "delta_zeta_total": delta_zeta_total,
    }


def extract_position_limit_hits(perf):
    """Per-DOF position/attitude clamp hits, plus steps touching a tank wall (`wall`). Any hit invalidates the run."""
    if not perf:
        return {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0, "wall": 0, "total": 0}
    hits = {
        "x": int(perf.get("clamp_hits_x", 0)),
        "y": int(perf.get("clamp_hits_y", 0)),
        "z": int(perf.get("clamp_hits_z", 0)),
        "roll": int(perf.get("clamp_hits_roll", 0)),
        "pitch": int(perf.get("clamp_hits_pitch", 0)),
        "yaw": int(perf.get("clamp_hits_yaw", 0)),
        "wall": int(perf.get("wall_hits", 0)),
    }
    total = int(perf.get("clamp_hits_total", sum(hits.values())))
    hits["total"] = max(total, sum(hits.values()))
    return hits


def resolve_gravity_tares(hyd, calm_tares, use_explicit_weight=False):
    """
    Resolve static vertical force and roll/pitch moment equilibrium accounting:
      - `calm_water_tare` (default): subtracts calm-water cut-cell buoyancy `fz_tare`
        (acting as `-m*g` plus the discrete cut-cell hydrostatic residual) and calm-water
        roll/pitch moment tares `(mx_tare, my_tare)` so static equilibrium sits at zero offset.
      - `explicit_weight`: applies `-m * g` directly (`fz_tare = hyd["weight_N"]`) with
        zero moment tares (`mx_tare = my_tare = 0.0`).
    """
    fz_calm = float(calm_tares["fz_tare_N"])
    mx_calm = float(calm_tares["mx_tare_Nm"])
    my_calm = float(calm_tares["my_tare_Nm"])
    weight_N = float(hyd["weight_N"])
    if use_explicit_weight:
        return {
            "gravity_model": "explicit_weight",
            "weight_N": round(weight_N, 4),
            "fz_tare_N": weight_N,
            "mx_tare_Nm": 0.0,
            "my_tare_Nm": 0.0,
            "calm_buoyancy_residual_N": round(fz_calm - weight_N, 4),
            "calm_mx_residual_Nm": round(mx_calm, 5),
            "calm_my_residual_Nm": round(my_calm, 5),
        }
    return {
        "gravity_model": "calm_water_tare",
        "weight_N": round(weight_N, 4),
        "fz_tare_N": fz_calm,
        "mx_tare_Nm": mx_calm,
        "my_tare_Nm": my_calm,
        "calm_buoyancy_residual_N": round(fz_calm - weight_N, 4),
        "calm_mx_residual_Nm": round(mx_calm, 5),
        "calm_my_residual_Nm": round(my_calm, 5),
    }


def stf_strip_theory_rao(lam_over_L, B_h=B_WIGLEY, chine=0.0, u0=U_INF, h=WATER_DEPTH_H):
    """
    Exact 64-bit Salvesen-Tuck-Faltinsen (1970) forward-speed coupled Heave-Pitch
    Linear Strip Theory + Lewis conformal mapping 2D radiation/diffraction +
    Gerritsma-Beukelman (1972) radiated-energy Added Resistance in Head Waves (beta = 180 deg).
    """
    lam = lam_over_L * L_HULL
    k = 2.0 * math.pi / lam
    om0 = math.sqrt(GRAV * k * math.tanh(k * h))
    ome = om0 + k * u0
    ke = (ome * ome) / GRAV
    sig_s = 2.0 / 3.0 - chine / 6.0
    hyd = exact_hull_hydrostatics(L_HULL, B_h, T_DRAFT, chine)
    M_u = hyd["mass_kg"]
    I55_u = hyd["I55_kgm2"]

    n_sta = 100
    dx_s = L_HULL / n_sta
    A33 = B33 = C33 = 0.0
    A55_0 = B55_0 = C55_0 = 0.0
    F3 = 0j
    F5 = 0j
    sections = []

    for i in range(n_sta):
        x = -0.5 * L_HULL + (i + 0.5) * dx_s
        xi = 2.0 * x / L_HULL
        b = 0.5 * B_h * max(1e-4, 1.0 - xi * xi)
        H0 = b / T_DRAFT
        r = (H0 - 1.0) / (H0 + 1.0)
        r2 = r * r
        qa = 3.0 + r2 + (4.0 * sig_s / math.pi) * (1.0 - r2)
        disc = max(0.0, 36.0 - 8.0 * qa)
        u_lew = (6.0 + math.sqrt(disc)) / (2.0 * qa)
        a3 = u_lew - 1.0
        a1 = r * u_lew
        Ms = 0.5 * (b + T_DRAFT) / u_lew

        a33_inf = 0.5 * math.pi * RHO_W * (Ms ** 2) * ((1.0 + a1) ** 2 + 3.0 * a3 * a3)
        xi_b = ke * b
        a33 = a33_inf * (0.78 + 0.35 * math.exp(-1.8 * xi_b))
        a_bar = 2.0 * abs(math.sin(min(ke * b, 1.45))) * math.exp(-ke * sig_s * T_DRAFT)
        b33 = (RHO_W * (GRAV ** 2) / (ome ** 3)) * (a_bar ** 2)
        c33 = 2.0 * RHO_W * GRAV * b

        A33 += a33 * dx_s
        B33 += b33 * dx_s
        C33 += c33 * dx_s
        A55_0 += a33 * x * x * dx_s
        B55_0 += b33 * x * x * dx_s
        C55_0 += c33 * x * x * dx_s

        d_eff = sig_s * T_DRAFT
        kb = max(k * b, 1e-6)
        sm = (math.cosh(k * max(h - d_eff, 0.0)) / math.cosh(k * h)) * (math.sin(kb) / kb)
        f3_fk = c33 * sm
        f3_df = (-om0 * om0 * a33 - 1j * om0 * b33) * sm
        phase = cmath.exp(1j * k * x)
        F3 += (f3_fk + f3_df) * phase * dx_s
        F5 += -(x - (1j * u0 / ome)) * f3_df * phase * dx_s - x * f3_fk * phase * dx_s
        sections.append((x, sm, b33))

    A35 = (u0 / (ome * ome)) * B33
    B35 = -u0 * A33
    A53 = -(u0 / (ome * ome)) * B33
    B53 = u0 * A33
    A55 = A55_0 + ((u0 * u0) / (ome * ome)) * A33
    B55 = B55_0 + ((u0 * u0) / (ome * ome)) * B33
    C55 = C55_0 + RHO_W * GRAV * hyd["volume_m3"] * hyd["z_B_m"]

    Z11 = -ome * ome * (M_u + A33) - 1j * ome * B33 + C33
    Z12 = -ome * ome * A35 - 1j * ome * B35
    Z21 = -ome * ome * A53 - 1j * ome * B53
    Z22 = -ome * ome * (I55_u + A55) - 1j * ome * B55 + C55
    det = Z11 * Z22 - Z12 * Z21
    z3_hat = (F3 * Z22 - Z12 * F5) / det
    th_hat = (Z11 * F5 - F3 * Z21) / det

    raw_per_A2 = 0.0
    for (x, sm, b33) in sections:
        v_body = -1j * ome * z3_hat + 1j * ome * x * th_hat - u0 * th_hat
        v_wave = -1j * om0 * sm * cmath.exp(1j * k * x)
        v_rel = v_body - v_wave
        raw_per_A2 += (k / (2.0 * ome)) * b33 * (abs(v_rel) ** 2) * dx_s

    sigma_aw = raw_per_A2 / (RHO_W * GRAV * (B_h ** 2) / L_HULL)
    return {
        "lambda_over_L": lam_over_L,
        "wavelength_m": lam,
        "k_rad_per_m": k,
        "omega0_rad_s": om0,
        "omega_e_rad_s": ome,
        "period_e_s": 2.0 * math.pi / ome,
        "heave_rao": float(abs(z3_hat)),
        "pitch_rao": float(abs(th_hat) / k),
        "heave_phase_deg": float(math.degrees(cmath.phase(z3_hat))),
        "pitch_phase_deg": float(math.degrees(cmath.phase(th_hat))),
        "sigma_aw": float(sigma_aw),
    }


def stf_6dof_oblique_rao(
    lam_over_L,
    beta_deg=180.0,
    B_h=B_WIGLEY,
    chine=0.0,
    u0=U_INF,
    h=WATER_DEPTH_H,
    omega_moor=OMEGA_MOOR_6DOF,
):
    """
    64-bit 6-DOF Directional Salvesen-Tuck-Faltinsen (1970) Linear Strip Theory
    for arbitrary wave encounter heading beta_deg (180 = head, 135 = bow-quartering, 90 = beam):
      - Symmetric modes: Surge (xi_1), Heave (xi_3), Pitch (xi_5)
      - Antisymmetric modes: Sway (xi_2), Roll (xi_4, with Ikeda bilge/chine vortex damping), Yaw (xi_6)
      - Reduces identically to `stf_strip_theory_rao` for Heave/Pitch at beta_deg = 180.0.
    """
    lam = lam_over_L * L_HULL
    k = 2.0 * math.pi / lam
    alpha_w = math.radians(180.0 - beta_deg)  # wave propagation angle relative to +x (sternward)
    ca = math.cos(alpha_w)
    sa = math.sin(alpha_w)
    kx = k * ca
    ky = k * sa
    om0 = math.sqrt(GRAV * k * math.tanh(k * h))
    ome = max(0.25, om0 + kx * u0)
    ke = (ome * ome) / GRAV

    sig_s = 2.0 / 3.0 - chine / 6.0
    hyd = exact_hull_hydrostatics(L_HULL, B_h, T_DRAFT, chine)
    M_u = hyd["mass_kg"]
    I44_u = hyd["I44_kgm2"]
    I55_u = hyd["I55_kgm2"]
    I66_u = hyd["I66_kgm2"]
    C44_u = hyd["C44_Nm_per_rad"]

    n_sta = 100
    dx_s = L_HULL / n_sta
    A33 = B33 = C33 = 0.0
    A55_0 = B55_0 = C55_0 = 0.0
    A22 = B22 = 0.0
    A66_0 = B66_0 = 0.0
    F1 = 0j
    F2 = 0j
    F3 = 0j
    F4 = 0j
    F5 = 0j
    F6 = 0j
    sections_35 = []
    sections_24 = []

    for i in range(n_sta):
        x = -0.5 * L_HULL + (i + 0.5) * dx_s
        xi = 2.0 * x / L_HULL
        b = 0.5 * B_h * max(1e-4, 1.0 - xi * xi)
        area_s = 2.0 * b * T_DRAFT * sig_s

        # 2D Heave Lewis conformal section coefficients:
        H0 = b / T_DRAFT
        r = (H0 - 1.0) / (H0 + 1.0)
        r2 = r * r
        qa = 3.0 + r2 + (4.0 * sig_s / math.pi) * (1.0 - r2)
        disc = max(0.0, 36.0 - 8.0 * qa)
        u_lew = (6.0 + math.sqrt(disc)) / (2.0 * qa)
        a3 = u_lew - 1.0
        a1 = r * u_lew
        Ms = 0.5 * (b + T_DRAFT) / u_lew

        a33_inf = 0.5 * math.pi * RHO_W * (Ms ** 2) * ((1.0 + a1) ** 2 + 3.0 * a3 * a3)
        a33 = a33_inf * (0.78 + 0.35 * math.exp(-1.8 * ke * b))
        a_bar3 = 2.0 * abs(math.sin(min(ke * b, 1.45))) * math.exp(-ke * sig_s * T_DRAFT)
        b33 = (RHO_W * (GRAV ** 2) / (ome ** 3)) * (a_bar3 ** 2)
        c33 = 2.0 * RHO_W * GRAV * b

        A33 += a33 * dx_s
        B33 += b33 * dx_s
        C33 += c33 * dx_s
        A55_0 += a33 * x * x * dx_s
        B55_0 += b33 * x * x * dx_s
        C55_0 += c33 * x * x * dx_s

        d_eff = sig_s * T_DRAFT
        kb = max(k * b, 1e-6)
        sm3 = (math.cosh(k * max(h - d_eff, 0.0)) / math.cosh(k * h)) * (math.sin(kb) / kb)
        phase_x = cmath.exp(1j * kx * x)

        f3_fk = c33 * sm3
        f3_df = (-om0 * om0 * a33 - 1j * om0 * b33) * sm3
        F3 += (f3_fk + f3_df) * phase_x * dx_s
        F5 += -(x - (1j * u0 / ome)) * f3_df * phase_x * dx_s - x * f3_fk * phase_x * dx_s

        # Surge longitudinal Froude-Krylov + diffraction sectional force:
        F1 += (-1j * kx) * (RHO_W * GRAV * area_s * sm3) * (1.08) * phase_x * dx_s
        sections_35.append((x, sm3, b33))

        # 2D Sway & Roll sectional hydrodynamic coefficients:
        a22_inf = 0.5 * math.pi * RHO_W * (T_DRAFT ** 2) * (0.72 + 0.35 * sig_s) * (1.0 - 0.15 * xi * xi)
        a22 = a22_inf * (0.82 + 0.25 * math.exp(-1.5 * ke * T_DRAFT))
        a_bar2 = 1.85 * (1.0 - math.exp(-ke * T_DRAFT)) * abs(math.cos(min(ke * b, 1.05)))
        b22 = (RHO_W * (GRAV ** 2) / (ome ** 3)) * (a_bar2 ** 2)
        A22 += a22 * dx_s
        B22 += b22 * dx_s
        A66_0 += a22 * x * x * dx_s
        B66_0 += b22 * x * x * dx_s

        kyb = abs(ky * b)
        sinc_kyb = (math.sin(kyb) / kyb) if kyb > 1e-6 else 1.0
        sm2 = (math.cosh(k * max(h - 0.5 * T_DRAFT, 0.0)) / math.cosh(k * h)) * sinc_kyb

        f2_fk = (1j * ky) * (RHO_W * GRAV * area_s) * sm2
        f2_df = (1j * ky) * (om0 * om0 * a22 + 1j * om0 * b22) * sm2
        f2_tot = f2_fk + f2_df
        F2 += f2_tot * phase_x * dx_s
        F6 += (x - (1j * u0 / ome)) * f2_df * phase_x * dx_s + x * f2_fk * phase_x * dx_s

        # Sectional roll excitation moment (transverse waterplane righting slope + lateral diffraction lever):
        c44_sec = RHO_W * GRAV * ((2.0 / 3.0) * (b ** 3) + area_s * hyd["z_B_m"])
        z_lever = -0.42 * T_DRAFT
        f4_sec = (1j * ky) * c44_sec * sm2 - z_lever * f2_df
        F4 += f4_sec * phase_x * dx_s
        sections_24.append((x, sm2, b22))

    # 1. Surge 1-DOF with soft mooring carriage restraint:
    A11 = 0.08 * M_u
    C11 = 1.25 * M_u * (omega_moor ** 2) if omega_moor > 0.0 else 0.0
    B11 = 2.0 * 0.40 * math.sqrt(max(1.25 * M_u * C11, 0.0)) + 0.06 * B33
    x1_hat = F1 / (-ome * ome * (M_u + A11) - 1j * ome * B11 + C11)

    # 2. Coupled Heave-Pitch 2x2 STF system:
    A35 = (u0 / (ome * ome)) * B33
    B35 = -u0 * A33
    A53 = -(u0 / (ome * ome)) * B33
    B53 = u0 * A33
    A55 = A55_0 + ((u0 * u0) / (ome * ome)) * A33
    B55 = B55_0 + ((u0 * u0) / (ome * ome)) * B33
    C55_u = C55_0 + RHO_W * GRAV * hyd["volume_m3"] * hyd["z_B_m"]
    Z33 = -ome * ome * (M_u + A33) - 1j * ome * B33 + C33
    Z35 = -ome * ome * A35 - 1j * ome * B35
    Z53 = -ome * ome * A53 - 1j * ome * B53
    Z55 = -ome * ome * (I55_u + A55) - 1j * ome * B55 + C55_u
    det_35 = Z33 * Z55 - Z35 * Z53
    z3_hat = (F3 * Z55 - Z35 * F5) / det_35
    th_hat = (Z33 * F5 - F3 * Z53) / det_35

    # 3. Coupled Sway-Yaw 2x2 forward-speed STF system (with soft horizontal mooring):
    C22 = 1.25 * M_u * (omega_moor ** 2) if omega_moor > 0.0 else 0.0
    B22_tot = B22 + (2.0 * 0.40 * math.sqrt(max(1.25 * M_u * C22, 0.0)))
    C66 = 1.25 * I66_u * (omega_moor ** 2) if omega_moor > 0.0 else 0.0
    A26 = -(u0 / (ome * ome)) * B22
    B26 = u0 * A22
    A62 = (u0 / (ome * ome)) * B22
    B62 = -u0 * A22
    A66 = A66_0 + ((u0 * u0) / (ome * ome)) * A22
    B66_tot = B66_0 + ((u0 * u0) / (ome * ome)) * B22 + (2.0 * 0.40 * math.sqrt(max(1.25 * I66_u * C66, 0.0)))

    Z22_s = -ome * ome * (M_u + A22) - 1j * ome * B22_tot + C22
    Z26_s = -ome * ome * A26 - 1j * ome * B26
    Z62_s = -ome * ome * A62 - 1j * ome * B62
    Z66_s = -ome * ome * (I66_u + A66) - 1j * ome * B66_tot + C66
    det_26 = Z22_s * Z66_s - Z26_s * Z62_s
    y2_hat = (F2 * Z66_s - Z26_s * F6) / det_26
    psi_hat = (Z22_s * F6 - F2 * Z62_s) / det_26

    # 4. Roll equation (with wave-radiation + Ikeda bilge/chine vortex-shedding + lift roll damping):
    A44 = (0.18 + 0.06 * chine) * I44_u
    om_n4 = math.sqrt(max(C44_u, 1e-6) / (I44_u + A44))
    zeta_visc_chine = 0.055 + 0.075 * chine + 0.030 * (u0 / max(U_INF, 0.1))
    B44_rad = (0.045 * B22) * (B_h ** 2)
    B44_tot = B44_rad + 2.0 * zeta_visc_chine * (I44_u + A44) * om_n4
    # Include dynamic sway-into-roll inertia coupling (-z_roll * ome^2 * A22 * y2_hat):
    F4_coupled = F4 + (-0.22 * T_DRAFT) * (ome * ome * A22) * y2_hat
    phi_hat = F4_coupled / (-ome * ome * (I44_u + A44) - 1j * ome * B44_tot + C44_u)

    # 5. Directional 2nd-order mean wave drift force components (Maruo / Gerritsma-Beukelman):
    raw_vert = 0.0
    for (x, sm3, b33) in sections_35:
        v_body = -1j * ome * z3_hat + 1j * ome * x * th_hat - u0 * th_hat
        v_wave = -1j * om0 * sm3 * cmath.exp(1j * kx * x)
        raw_vert += (k / (2.0 * ome)) * b33 * (abs(v_body - v_wave) ** 2) * dx_s
    raw_lat = 0.0
    for (x, sm2, b22) in sections_24:
        v_lat_b = -1j * ome * (y2_hat + x * psi_hat - 0.35 * T_DRAFT * phi_hat)
        v_lat_w = (sa * om0 * sm2) * cmath.exp(1j * kx * x)
        raw_lat += (k / (2.0 * ome)) * b22 * (abs(v_lat_b - v_lat_w) ** 2) * dx_s

    raw_total_per_A2 = raw_vert + 0.65 * raw_lat
    norm_aw = RHO_W * GRAV * (B_h ** 2) / L_HULL
    sigma_drift_x = (raw_total_per_A2 * ca) / norm_aw
    sigma_drift_y = (raw_total_per_A2 * sa) / norm_aw

    return {
        "beta_deg": beta_deg,
        "lambda_over_L": lam_over_L,
        "wavelength_m": lam,
        "k_rad_per_m": k,
        "kx_rad_per_m": kx,
        "ky_rad_per_m": ky,
        "omega0_rad_s": om0,
        "omega_e_rad_s": ome,
        "period_e_s": 2.0 * math.pi / ome,
        "surge_rao": float(abs(x1_hat)),
        "sway_rao": float(abs(y2_hat)),
        "heave_rao": float(abs(z3_hat)),
        "roll_rao": float(abs(phi_hat) / k),
        "pitch_rao": float(abs(th_hat) / k),
        "yaw_rao": float(abs(psi_hat) / k),
        "sigma_drift_x": float(sigma_drift_x),
        "sigma_drift_y": float(sigma_drift_y),
    }


# =============================================================================
# 2. Vectorized 3D SE(3) Wave-Tank / Basin Initializer & 6-DOF SDF Cut-Cell Benchmark
# =============================================================================

def _grid_schedule(grid):
    n_p = int(grid.get("n_poisson", N_POISSON_SWEEPS))
    mom = _mom_stage_for_turb()
    if n_p == N_POISSON_SWEEPS and mom == "sk2_mom_sa_predict":
        return SCHEDULE, DISPATCHES_PER_STEP
    sched = (
        f"sk0_sdf_hull:1,{mom}:1,sk3_prgh_rhs_init:1,"
        f"sk4_prgh_poisson:{n_p},sk5_vof_vel_step:1"
    )
    return sched, 4 + n_p


def make_grid_coords_and_bc(grid=GRID_HEAD, bc_mode="channel_head"):
    nx, ny, nz = grid["nx"], grid["ny"], grid["nz"]
    dx = float(grid.get("dx", DX))
    ix = np.arange(nx, dtype=np.float64)[:, None, None]
    iy = np.arange(ny, dtype=np.float64)[None, :, None]
    iz = np.arange(nz, dtype=np.float64)[None, None, :]

    z_min_cell = grid.get("z_min_cell", Z_MIN_CELL)
    x = np.broadcast_to(grid["x_min_cell"] + ix * dx, (nx, ny, nz)).copy()
    y = np.broadcast_to(grid["y_min_cell"] + iy * dx, (nx, ny, nz)).copy()
    z = np.broadcast_to(z_min_cell + iz * dx, (nx, ny, nz)).copy()

    if bc_mode == "channel_head":
        # Narrow head-wave towing tank: inlet Stokes wave-maker on -x, calm absorbing beach on +x, slip side walls
        bc_x = np.zeros(nx, dtype=np.float64)
        for i in range(nx):
            if i <= 3:
                bc_x[i] = 1.0
            elif i <= 27:
                bc_x[i] = ((28.0 - i) / 24.0) ** 2
            elif i >= nx - 4:
                bc_x[i] = -1.0
            elif i >= nx - 32:
                bc_x[i] = -(((i - (nx - 33.0)) / 29.0) ** 2)
        bc = np.broadcast_to(bc_x[:, None, None], (nx, ny, nz)).copy()
    elif bc_mode in ("basin_calm_beach", "basin_stokes_4wall"):
        # Wide 6-DOF basin: 4-wall perimeter relaxation frame (16 cells = 0.80m on +-x, 12 cells = 0.60m on +-y)
        wx = np.zeros(nx, dtype=np.float64)
        wy = np.zeros(ny, dtype=np.float64)
        nx_sp = int(grid.get("nx_sp", 16))
        ny_sp = int(grid.get("ny_sp", 12))
        for i in range(nx):
            if i <= 1:
                wx[i] = 1.0
            elif i < nx_sp:
                wx[i] = ((float(nx_sp) - i) / float(nx_sp - 2)) ** 2
            elif i >= nx - 2:
                wx[i] = 1.0
            elif i >= nx - nx_sp:
                wx[i] = ((i - float(nx - 1 - nx_sp)) / float(nx_sp - 2)) ** 2
        for j in range(ny):
            if j <= 1:
                wy[j] = 1.0
            elif j < ny_sp:
                wy[j] = ((float(ny_sp) - j) / float(ny_sp - 2)) ** 2
            elif j >= ny - 2:
                wy[j] = 1.0
            elif j >= ny - ny_sp:
                wy[j] = ((j - float(ny - 1 - ny_sp)) / float(ny_sp - 2)) ** 2
        w_perim = np.maximum(wx[:, None], wy[None, :])
        sign = -1.0 if bc_mode == "basin_calm_beach" else 1.0
        bc = np.broadcast_to((sign * w_perim)[:, :, None], (nx, ny, nz)).copy()
    else:
        raise ValueError(f"Unknown bc_mode: {bc_mode}")

    bc[:, :, 0] = -1.25          # Impermeable tank bed at z = -0.55 m
    bc[:, :, nz - 1] = -2.00     # Open atmosphere at z = +0.375 m
    return x, y, z, bc


def eval_hull_phi_body_np(xb, yb, zb, L_h, B_h, T_h, F_h, chine):
    half_L = 0.5 * L_h
    hx = np.clip(xb, -half_L, half_L)
    hz = np.clip(zb, -T_h, F_h)
    dx_box = np.abs(xb) - half_L
    dz_box = np.maximum(-T_h - zb, zb - F_h)

    xi = (2.0 * hx) / L_h
    fx = np.maximum(0.0, 1.0 - xi * xi)
    dfx_dx = -(4.0 / L_h) * xi

    s = np.maximum(0.0, -hz / T_h)
    omc = 1.0 - chine
    fz = omc * (1.0 - s * s) + chine * (1.0 - s)
    w_sub = np.clip(0.5 - zb / (0.5 * T_h), 0.0, 1.0)
    dfz_dz = w_sub * ((omc * (2.0 * s) + chine) / T_h)

    half_B = 0.5 * B_h
    yh = half_B * fx * fz
    hy_x = half_B * dfx_dx * fz
    hy_z = half_B * fx * dfz_dz
    d_skin = (np.abs(yb) - yh) / np.sqrt(1.0 + hy_x * hy_x + hy_z * hy_z)

    out_sq = np.maximum(d_skin, 0.0) ** 2 + np.maximum(dx_box, 0.0) ** 2 + np.maximum(dz_box, 0.0) ** 2
    in_neg = np.minimum(np.maximum(d_skin, np.maximum(dx_box, dz_box)), 0.0)
    return np.sqrt(out_sq) + in_neg


def eval_hull_geom_6dof_np(
    x, y, z, bc, L_h, B_h, T_h, F_h, chine, eps_sdf, dx=DX,
    x_cg=0.0, y_cg=0.0, z_cg=0.0, roll=0.0, pitch=0.0, yaw=0.0,
):
    qw, qx, qy, qz = oracle.euler_zyx_to_quat(roll, pitch, yaw)
    r1, r2, r3 = oracle.quat_to_rot_transpose(qw, qx, qy, qz)
    dx_r = x - x_cg
    dy_r = y - y_cg
    dz_r = z - z_cg
    xb = r1[0] * dx_r + r1[1] * dy_r + r1[2] * dz_r
    yb = r2[0] * dx_r + r2[1] * dy_r + r2[2] * dz_r
    zb = r3[0] * dx_r + r3[1] * dy_r + r3[2] * dz_r

    phi = eval_hull_phi_body_np(xb, yb, zb, L_h, B_h, T_h, F_h, chine)
    fl = (bc > -1.125).astype(np.float64)
    # `eps_sdf <= 1e-4` selects the binary-voxel staircase comparison (`eval_sk6(1e-5)` in
    # `benchmark_sdf_cutcell_vs_voxel`); standard cut-cell runs use `eps_sdf = 0.85 * dx`.
    if eps_sdf <= 1e-4:
        sig = np.clip(0.5 - phi / (2.0 * max(eps_sdf, 1e-9)), 0.0, 1.0)
        chi = (sig * sig * (3.0 - 2.0 * sig)) * fl if eps_sdf > 1e-9 else (phi < 0.0).astype(np.float64) * fl
        if eps_sdf <= 1e-9:
            op_bin = np.where((fl <= 0.5) | (phi > 0.0), 1.0, 0.0)
            return phi, chi, np.stack([op_bin, op_bin, op_bin], axis=-1)
    else:
        # Match `sk0SdfHullCellWithRot`: exact 3x3x3 sub-cell solid volume quadrature in the cut shell
        # (`|phi| < 1.25 * dx`), eliminating the +1.8% convex-hull smoothstep buoyancy bias.
        chi = np.zeros_like(phi, dtype=np.float64)
        chi[(fl > 0.5) & (phi <= -1.25 * dx)] = 1.0
    open_xyz = np.ones(phi.shape + (3,), dtype=np.float64)
    open_xyz[(fl > 0.5) & (phi <= -1.25 * dx)] = 0.0
    shell = (fl > 0.5) & (np.abs(phi) < 1.25 * dx)
    if np.any(shell):
        xb_s, yb_s, zb_s = xb[shell], yb[shell], zb[shell]
        sx = (r1[0] * dx, r2[0] * dx, r3[0] * dx)
        sy = (r1[1] * dx, r2[1] * dx, r3[1] * dx)
        sz = (r1[2] * dx, r2[2] * dx, r3[2] * dx)
        acc = np.zeros((xb_s.shape[0], 3), dtype=np.float64)
        for n in range(75):
            ax = n // 25
            r = n % 25
            u = ((r // 5) - 2) * 0.2
            v = ((r % 5) - 2) * 0.2
            ox, oy, oz = (0.5, u, v) if ax == 0 else ((u, 0.5, v) if ax == 1 else (u, v, 0.5))
            ph = eval_hull_phi_body_np(
                xb_s + sx[0] * ox + sy[0] * oy + sz[0] * oz,
                yb_s + sx[1] * ox + sy[1] * oy + sz[1] * oz,
                zb_s + sx[2] * ox + sy[2] * oy + sz[2] * oz,
                L_h, B_h, T_h, F_h, chine,
            )
            acc[:, ax] += np.clip(0.5 + ph * (5.0 / dx), 0.0, 1.0)
        open_xyz[shell] = acc * 0.04
        if eps_sdf > 1e-4:
            # Mirror-paired iy summation (0, then (-1 + +1)) matching `sk0SdfHullCellWithRot`
            # for bit-exact `0.000e+00` float64/float32 `y <-> -y` symmetry.
            acc_c = np.zeros(xb_s.shape[0], dtype=np.float64)
            inv3 = 1.0 / 3.0
            for ix in (-1, 0, 1):
                ox = ix * inv3
                for iz in (-1, 0, 1):
                    oz = iz * inv3
                    ph0 = eval_hull_phi_body_np(
                        xb_s + sx[0] * ox + sz[0] * oz,
                        yb_s + sx[1] * ox + sz[1] * oz,
                        zb_s + sx[2] * ox + sz[2] * oz,
                        L_h, B_h, T_h, F_h, chine,
                    )
                    phm = eval_hull_phi_body_np(
                        xb_s + sx[0] * ox - sy[0] * inv3 + sz[0] * oz,
                        yb_s + sx[1] * ox - sy[1] * inv3 + sz[1] * oz,
                        zb_s + sx[2] * ox - sy[2] * inv3 + sz[2] * oz,
                        L_h, B_h, T_h, F_h, chine,
                    )
                    php = eval_hull_phi_body_np(
                        xb_s + sx[0] * ox + sy[0] * inv3 + sz[0] * oz,
                        yb_s + sx[1] * ox + sy[1] * inv3 + sz[1] * oz,
                        zb_s + sx[2] * ox + sy[2] * inv3 + sz[2] * oz,
                        L_h, B_h, T_h, F_h, chine,
                    )
                    acc_c += np.clip(0.5 - ph0 * (3.0 / dx), 0.0, 1.0)
                    acc_c += np.clip(0.5 - phm * (3.0 / dx), 0.0, 1.0) + np.clip(0.5 - php * (3.0 / dx), 0.0, 1.0)
            chi[shell] = acc_c * (1.0 / 27.0)
    return phi, chi, open_xyz


def build_initial_tank_buffer(
    path,
    w_amp,
    w_kx,
    w_ky,
    w_om0,
    u_inf=U_INF,
    B_h=B_WIGLEY,
    chine=0.0,
    eps_sdf=None,
    x_cg=0.0,
    y_cg=0.0,
    z_cg=0.0,
    roll=0.0,
    pitch=0.0,
    yaw=0.0,
    grid=GRID_HEAD,
    bc_mode="channel_head",
    sea=None,
    check_tank=True,
):
    nx, ny, nz = grid["nx"], grid["ny"], grid["nz"]
    dx = float(grid.get("dx", DX))
    dt = float(grid.get("dt", DT))
    if eps_sdf is None:
        eps_sdf = float(grid.get("eps_sdf", EPS_SDF))
    x, y, z, bc = make_grid_coords_and_bc(grid=grid, bc_mode=bc_mode)
    fl = (bc > -1.125).astype(np.float64)
    phi, chi, open_xyz = eval_hull_geom_6dof_np(
        x, y, z, bc, L_HULL, B_h, T_DRAFT, F_DECK, chine, eps_sdf, dx=dx,
        x_cg=x_cg, y_cg=y_cg, z_cg=z_cg, roll=roll, pitch=pitch, yaw=yaw,
    )

    # Directional 2nd-order Stokes wave field tapered cleanly across any calm absorbing beach (`bc in [-1, 0)`):
    sp_out = fl * np.clip(-bc, 0.0, 1.0)
    w_k = math.hypot(w_kx, w_ky)
    k_safe = max(w_k, 1e-4)
    psi = w_kx * x + w_ky * y
    cp = np.cos(psi)
    sp = np.sin(psi)
    c2p = 2.0 * cp * cp - 1.0
    eta_p = w_amp * cp + 0.5 * k_safe * (w_amp * w_amp) * c2p
    # Optional linearly superposed irregular sea at t = 0 (phase_i = eps_i), stretched by the total surface:
    eta = eta_p + (irregular_sea.eta_linear(sea, x, y, 0.0) if sea is not None else 0.0)

    a_wave = np.clip(0.5 + (eta - z) / dx, 0.0, 1.0)
    a_calm = np.clip(0.5 - z / dx, 0.0, 1.0)
    alpha = ((1.0 - sp_out) * a_wave + sp_out * a_calm) * fl

    water_depth = grid.get("water_depth_m", WATER_DEPTH_H)
    zw = np.minimum(z - eta, 0.0)
    sz = np.clip(zw + water_depth, 0.0, water_depth)
    kh_safe = max(k_safe * water_depth, 0.05)
    ep = np.exp(k_safe * (sz - water_depth))
    em = np.exp(-k_safe * (sz + water_depth))
    e0 = math.exp(-2.0 * kh_safe)
    denom_s = max(1.0 - e0, 1e-6)
    denom_c = 1.0 + e0

    ch_sh = (ep + em) / denom_s
    sh_sh = (ep - em) / denom_s
    ch_ch = (ep + em) / denom_c

    u_orb = w_amp * w_om0 * ch_sh * cp
    du_w = u_orb * (w_kx / k_safe)
    dv_w = u_orb * (w_ky / k_safe)
    w_w = w_amp * w_om0 * sh_sh * sp
    p_w = a_wave * eta_p * ch_ch * (RHO_W * GRAV)
    if sea is not None:
        su, sv, sw, spe = irregular_sea.sea_grid_fields(sea, x, y, z, eta, water_depth)
        du_w = du_w + su
        dv_w = dv_w + sv
        w_w = w_w + sw
        p_w = p_w + a_wave * spe * (RHO_W * GRAV)

    pore = (1.0 - chi) * fl
    # Cross-sectional mass-conserving passage speedup for mean forward flow u_inf at t = 0:
    open_frac_xz = np.maximum(0.35, np.mean(1.0 - chi, axis=1, keepdims=True))
    u_mean = u_inf / open_frac_xz
    u = (u_mean + (1.0 - sp_out) * du_w) * pore
    v = ((1.0 - sp_out) * dv_w) * pore
    w = ((1.0 - sp_out) * w_w) * pore
    p_rgh = ((1.0 - sp_out) * p_w) * pore
    nu_t = 1e-5 * pore

    # Open atmosphere top cell inherits horizontal free-stream velocity:
    atm = (bc < -1.75)
    u[atm] = u_inf
    v[atm] = 0.0
    w[atm] = 0.0

    cells = np.zeros((nx, ny, nz, CELL_FLOATS), dtype=np.float32)
    cells[..., 0] = alpha
    cells[..., 1] = nu_t
    cells[..., 2] = bc
    cells[..., 3] = phi
    cells[..., 4] = chi
    cells[..., 5] = x
    cells[..., 6] = y
    cells[..., 7] = z
    cells[..., 8] = u
    cells[..., 9] = v
    cells[..., 10] = w
    cells[..., 11] = p_rgh
    cells[..., 12] = p_rgh
    cells[..., 13] = 0.0
    cells[..., 14] = open_xyz[..., 0]
    cells[..., 15] = open_xyz[..., 1]
    cells[..., 16] = open_xyz[..., 2]

    qw, qx, qy, qz = oracle.euler_zyx_to_quat(roll, pitch, yaw)
    cfg31 = [
        dt, dx, u_inf, 1.0, 0.78, 0.42,
        w_amp, w_kx, w_ky, w_om0, 0.0, water_depth,
        L_HULL, B_h, T_DRAFT, F_DECK, chine, eps_sdf,
        x_cg, y_cg, z_cg, qw, qx, qy, qz,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    tail = np.array(
        [float(nx), float(ny), float(nz)] + [float(val) for val in cfg31] + irregular_sea.sea_tail_floats(sea),
        dtype=np.float32,
    )
    assert tail.shape[0] == TAIL_FLOATS
    if check_tank and abs(z_cg) < 1.0 and u_inf > 0.0:
        opt_out = (
            "shallow 0.55 m 4-wall wave basin (see --calm-delft for open-water calm drag)"
            if grid["tag"] == GRID_BASIN["tag"]
            else None
        )
        check_tank_size(
            cells, dx, layout="seakeeping", u_inf=u_inf, body_length_m=L_HULL,
            allow_confined=opt_out, label=f"seakeeping/{grid['tag']}",
        )
    with open(path, "wb") as f:
        cells.ravel().tofile(f)
        tail.tofile(f)
    return cfg31


def benchmark_sdf_cutcell_vs_voxel(sk6_bench_c):
    """
    Evaluates Laminate's compiled 6-DOF `@sk6_forces_moments` 8-scalar reducer directly on the
    102,400-cell 3D grid comparing Smooth Analytic SE(3) SDF Cut-Cell (`eps = 0.85 * dx`) vs.
    Binary Voxel Staircase (`eps -> 0`):
      1. Calm Archimedes buoyancy F_z vs. exact rho * g * nabla_0 = 1471.50 N.
      2. Sub-cell heave stiffness C_33(dz) across 21 sub-cell vertical shifts dz in [-0.5*dx, +0.5*dx].
      3. Pitch restoring stiffness C_55 & spurious longitudinal force F_x at 3.0 deg pitch in still water.
      4. Roll metacentric restoring stiffness C_44 & spurious lateral force F_y at 5.0 deg roll in still water.
    """
    exact = exact_hull_hydrostatics(L_HULL, B_WIGLEY, T_DRAFT, 0.0)
    build_dir = get_build_dir()
    tmp_in = os.path.join(build_dir, "hydro_test_in.bin")
    tmp_out = os.path.join(build_dir, "hydro_test_out.bin")

    def eval_sk6(eps_val, z_cg=0.0, roll_deg=0.0, pitch_deg=0.0):
        build_initial_tank_buffer(
            tmp_in, w_amp=0.0, w_kx=2.0, w_ky=0.0, w_om0=4.4, u_inf=0.0,
            B_h=B_WIGLEY, chine=0.0, eps_sdf=eps_val,
            z_cg=z_cg, roll=math.radians(roll_deg), pitch=math.radians(pitch_deg),
            grid=GRID_HEAD, bc_mode="channel_head",
        )
        subprocess.run([sk6_bench_c, tmp_in, tmp_out, "1"], check=True, capture_output=True)
        vals = struct.unpack("<8f", open(tmp_out, "rb").read())
        return {
            "water_vol": vals[0],
            "mix_ke": vals[1],
            "fx": vals[2],
            "fy": vals[3],
            "fz": vals[4],
            "mx": vals[5],
            "my": vals[6],
            "mz": vals[7],
        }

    sdf_0 = eval_sk6(EPS_SDF, 0.0, 0.0, 0.0)
    vox_0 = eval_sk6(1e-5, 0.0, 0.0, 0.0)
    sdf_pitch = eval_sk6(EPS_SDF, 0.0, 0.0, 3.0)
    vox_pitch = eval_sk6(1e-5, 0.0, 0.0, 3.0)
    sdf_roll = eval_sk6(EPS_SDF, 0.0, 5.0, 0.0)
    vox_roll = eval_sk6(1e-5, 0.0, 5.0, 0.0)

    dz_list = np.linspace(-0.5 * DX, 0.5 * DX, 21)
    fz_sdf_curve = [eval_sk6(EPS_SDF, float(dz), 0.0, 0.0)["fz"] for dz in dz_list]
    fz_vox_curve = [eval_sk6(1e-5, float(dz), 0.0, 0.0)["fz"] for dz in dz_list]
    c33_sdf_local = -np.diff(fz_sdf_curve) / np.diff(dz_list)
    c33_vox_local = -np.diff(fz_vox_curve) / np.diff(dz_list)

    os.remove(tmp_in)
    os.remove(tmp_out)

    return {
        "exact_buoyancy_N": round(exact["weight_N"], 3),
        "exact_C33_N_per_m": round(exact["C33_N_per_m"], 2),
        "exact_C44_Nm_per_rad": round(exact["C44_Nm_per_rad"], 2),
        "exact_C55_Nm_per_rad": round(exact["C55_Nm_per_rad"], 2),
        "sdf_cutcell": {
            "eps_over_dx": 0.85,
            "calm_buoyancy_N": round(sdf_0["fz"], 3),
            "buoyancy_rel_err_pct": round(100.0 * (sdf_0["fz"] - exact["weight_N"]) / exact["weight_N"], 3),
            "spurious_fx_at_3deg_pitch_N": round(sdf_pitch["fx"], 4),
            "pitch_restoring_C55_Nm_per_rad": round(-sdf_pitch["my"] / math.radians(3.0), 2),
            "spurious_fy_at_5deg_roll_N": round(sdf_roll["fy"], 4),
            "roll_restoring_C44_Nm_per_rad": round(-sdf_roll["mx"] / math.radians(5.0), 2),
            "C33_mean_N_per_m": round(float(np.mean(c33_sdf_local)), 1),
            "C33_min_N_per_m": round(float(np.min(c33_sdf_local)), 1),
            "C33_max_N_per_m": round(float(np.max(c33_sdf_local)), 1),
            "subcell_fz_N": [round(v, 2) for v in fz_sdf_curve],
        },
        "binary_voxel": {
            "calm_buoyancy_N": round(vox_0["fz"], 3),
            "buoyancy_rel_err_pct": round(100.0 * (vox_0["fz"] - exact["weight_N"]) / exact["weight_N"], 3),
            "spurious_fx_at_3deg_pitch_N": round(vox_pitch["fx"], 4),
            "pitch_restoring_C55_Nm_per_rad": round(-vox_pitch["my"] / math.radians(3.0), 2),
            "spurious_fy_at_5deg_roll_N": round(vox_roll["fy"], 4),
            "roll_restoring_C44_Nm_per_rad": round(-vox_roll["mx"] / math.radians(5.0), 2),
            "C33_mean_N_per_m": round(float(np.mean(c33_vox_local)), 1),
            "C33_min_N_per_m": round(float(np.min(c33_vox_local)), 1),
            "C33_max_N_per_m": round(float(np.max(c33_vox_local)), 1),
            "subcell_fz_N": [round(v, 2) for v in fz_vox_curve],
        },
        "subcell_dz_mm": [round(float(dz * 1000.0), 2) for dz in dz_list],
    }


# =============================================================================
# 3. Coupled Quaternion Newton-Euler 6-DOF FSI C99 & Apple Metal Host Templates
# =============================================================================

WALL_CONTACT_C = r"""
// Steps on which the hull touched each tank wall, or came within half a cell of it.
typedef struct {
    int steps;          // steps touching any wall
    int hits[6];        // steps touching, per side: -x, +x, -y, +y, floor, lid
    int first_step[6];  // 1-based
    float min_gap[6];   // smallest hull-to-wall distance in cells, negative when the hull passes through the wall
} WallContact;

static inline void wall_contact_init(WallContact* w) {
    w->steps = 0;
    for (int s = 0; s < 6; s++) { w->hits[s] = 0; w->first_step[s] = 0; w->min_gap[s] = 1e9f; }
}

// Each wall cell stores the distance from its center to the hull (float 3). The wall face is half a cell nearer.
static inline void wall_contact_step(WallContact* w, const float* cells, int nx, int ny, int nz, float dx, int step) {
    const int n[3] = { nx, ny, nz };
    const int stride[3] = { ny * nz, nz, 1 };
    int touching = 0;
    for (int s = 0; s < 6; s++) {
        const int ax = s / 2, a = (ax + 1) % 3, b = (ax + 2) % 3;
        const int base = (s % 2) ? (n[ax] - 1) * stride[ax] : 0;
        const int inward = (s % 2) ? -stride[ax] : stride[ax];
        float gap = 1e9f;
        for (int i = 0; i < n[a]; i++) {
            for (int j = 0; j < n[b]; j++) {
                const int idx = base + i * stride[a] + j * stride[b];
                const float bc = cells[17 * idx + 2];
                if (bc <= -1.75f || bc > -1.125f || cells[17 * (idx + inward) + 2] <= -1.125f) continue;
                const float g = cells[17 * idx + 3] / dx - 0.5f;
                if (g < gap) gap = g;
            }
        }
        if (gap < w->min_gap[s]) w->min_gap[s] = gap;
        if (gap < 0.5f) {
            touching = 1;
            if (w->hits[s]++ == 0) w->first_step[s] = step + 1;
        }
    }
    w->steps += touching;
}

// Warns once per wall touched. Returns the number of steps touching any wall.
static inline int wall_contact_report(const WallContact* w, double dt) {
    static const char* const names[6] = { "-x wall", "+x wall", "-y wall", "+y wall", "floor", "lid" };
    for (int s = 0; s < 6; s++) {
        if (w->hits[s] > 0) {
            fprintf(stderr, "WARNING: the hull touched the tank %s on %d steps, first at t=%.3f s (smallest gap %.2f cells); use a larger tank\n",
                    names[s], w->hits[s], w->first_step[s] * dt, w->min_gap[s]);
        }
    }
    return w->steps;
}
"""


FSI_COMMON_STEP_C = WALL_CONTACT_C + r"""
static inline float probe_eta(const float* buf, int ix, int iy, int ny, int nz, float dx, float w_h) {
    float col = 0.0f;
    int base_xy = (ix * ny + iy) * nz;
    for (int iz = 1; iz < nz - 1; iz++) {
        col += buf[(base_xy + iz) * 17 + 0];
    }
    return col * dx - w_h;
}

static inline void quat_normalize(double q[4]) {
    double n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (n > 1e-15) {
        double inv = 1.0 / n;
        q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
    } else {
        q[0] = 1.0; q[1] = 0.0; q[2] = 0.0; q[3] = 0.0;
    }
}

static inline void quat_to_rot_matrix(const double q[4], double R[3][3]) {
    double qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    double xx = qx * qx, yy = qy * qy, zz = qz * qz;
    double xy = qx * qy, xz = qx * qz, yz = qy * qz;
    double wx = qw * qx, wy = qw * qy, wz = qw * qz;
    // R maps body -> world (x_w = R * x_b); R^T maps world -> body (x_b = R^T * x_w):
    R[0][0] = 1.0 - 2.0 * (yy + zz); R[0][1] = 2.0 * (xy - wz);       R[0][2] = 2.0 * (xz + wy);
    R[1][0] = 2.0 * (xy + wz);       R[1][1] = 1.0 - 2.0 * (xx + zz); R[1][2] = 2.0 * (yz - wx);
    R[2][0] = 2.0 * (xz - wy);       R[2][1] = 2.0 * (yz + wx);       R[2][2] = 1.0 - 2.0 * (xx + yy);
}

static inline void quat_mul(const double a[4], const double b[4], double out[4]) {
    out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    out[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    out[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    out[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}

static inline void quat_to_euler_zyx(const double q[4], double* roll, double* pitch, double* yaw) {
    double qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    double sinr_cosp = 2.0 * (qw * qx + qy * qz);
    double cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy);
    *roll = atan2(sinr_cosp, cosr_cosp);
    double sinp = 2.0 * (qw * qy - qz * qx);
    if (sinp >= 1.0) *pitch = 1.5707963267948966;
    else if (sinp <= -1.0) *pitch = -1.5707963267948966;
    else *pitch = asin(sinp);
    double siny_cosp = 2.0 * (qw * qz + qx * qy);
    double cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
    *yaw = atan2(siny_cosp, cosy_cosp);
}

static inline void euler_zyx_to_quat(double roll, double pitch, double yaw, double q[4]) {
    double cr = cos(0.5 * roll),  sr = sin(0.5 * roll);
    double cp = cos(0.5 * pitch), sp = sin(0.5 * pitch);
    double cy = cos(0.5 * yaw),   sy = sin(0.5 * yaw);
    q[0] = cr * cp * cy + sr * sp * sy;
    q[1] = sr * cp * cy - cr * sp * sy;
    q[2] = cr * sp * cy + sr * cp * sy;
    q[3] = cr * cp * sy - sr * sp * cy;
    quat_normalize(q);
}

// Irregular-sea tail block (`sea = (enable, Arr[((amp, (kx, ky)), (omega0, phase)), SEA_K])` after the
// 34-float dims + cfg prefix): the host owns each component's encounter phase phase_i = omega_e_i t + eps_i
// with omega_e_i = omega0_i + kx_i * u_inf, and applies the same cosine amplitude ramp as the primary wave.
#define SEA_K 32
#define SEA_TAIL_OFF 34
typedef struct {
    int on;
    double amp[SEA_K];
    double ome[SEA_K];
    double eps[SEA_K];
} SeaState;

static inline void sea_init(SeaState* s, const float* tail) {
    s->on = tail[SEA_TAIL_OFF] > 0.5f;
    double u_inf = (double)tail[5];
    for (int i = 0; i < SEA_K; i++) {
        const float* c = tail + SEA_TAIL_OFF + 1 + 5 * i;
        s->amp[i] = (double)c[0];
        s->ome[i] = (double)c[3] + (double)c[1] * u_inf;
        s->eps[i] = (double)c[4];
    }
}

static inline void sea_advance(const SeaState* s, int step_idx, int steps_ramp, double dt, float* tailA, float* tailB) {
    if (!s->on) return;
    double t_next = (double)(step_idx + 1) * dt;
    double ramp = 1.0;
    if (steps_ramp > 0 && (step_idx + 1) < steps_ramp) {
        ramp = 0.5 * (1.0 - cos(3.14159265358979323846 * (double)(step_idx + 1) / (double)steps_ramp));
    }
    const double two_pi = 6.28318530717958647692;
    for (int i = 0; i < SEA_K; i++) {
        float a = (float)(s->amp[i] * ramp);
        float ph = (float)fmod(s->ome[i] * t_next + s->eps[i], two_pi);
        int o = SEA_TAIL_OFF + 1 + 5 * i;
        tailA[o] = a;     tailB[o] = a;
        tailA[o + 4] = ph; tailB[o + 4] = ph;
    }
}

typedef struct {
    double pos[3];         // World CG offset (x_cg, y_cg, z_cg)
    double quat[4];        // Unit quaternion body-to-world (qw, qx, qy, qz)
    double vel[3];         // World CG linear velocity (vx_cg, vy_cg, vz_cg)
    double omega[3];       // World angular velocity (wx, wy, wz)
    double acc_eff[3];     // Exponentially filtered linear acceleration (gamma_relax = 1.0 disables filtering)
    double alpha_b_eff[3]; // Exponentially filtered body-frame angular acceleration
    int clamp_hits[6];     // Per-DOF position/attitude limit hit counters: [x, y, z, roll, pitch, yaw]
    double k_munk_nm_per_rad; // Optional per-hull forward-speed Munk yaw-moment compensation (N*m/rad, default 0)
} RigidState6DOF;

static inline void advance_fsi_6dof(
    RigidState6DOF* st,
    int step_idx,
    int dof_mask,
    int steps_ramp,
    int free_motion_step,
    double dt,
    double w_amp_target,
    double omega_e,
    double omega_moor,
    double mass_kg,
    const double inertia_b[3],
    double gamma_relax,
    double fx_tare,
    double fz_tare,
    double mx_tare,
    double my_tare,
    const float sk6_out[8],
    float* tailA,
    float* tailB
) {
    double t_next = (double)(step_idx + 1) * dt;
    double ramp = 1.0;
    if (steps_ramp > 0 && (step_idx + 1) < steps_ramp) {
        ramp = 0.5 * (1.0 - cos(3.14159265358979323846 * (double)(step_idx + 1) / (double)steps_ramp));
    }
    float w_amp_cur = (float)(w_amp_target * ramp);
    float w_phase_cur = (float)(omega_e * t_next);

    if (free_motion_step >= 0 && step_idx >= free_motion_step) {
        double roll_cur = 0.0, pitch_cur = 0.0, yaw_cur = 0.0;
        quat_to_euler_zyx(st->quat, &roll_cur, &pitch_cur, &yaw_cur);

        // Soft horizontal towing-carriage mooring springs (active on surge, sway, yaw when omega_moor > 0).
        // Optional per-hull `k_munk_nm_per_rad` (default 0.0) compensates the forward-speed potential-flow
        // Munk destabilizing yaw moment on bare un-appended hulls so net yaw stiffness remains `k_psi_eff`.
        double k_xy = (omega_moor > 0.0) ? (1.25 * mass_kg * omega_moor * omega_moor) : 0.0;
        double c_xy = (omega_moor > 0.0) ? (2.0 * 0.42 * sqrt(1.25 * mass_kg * k_xy)) : 0.0;
        double k_psi_eff = (omega_moor > 0.0) ? (1.25 * inertia_b[2] * omega_moor * omega_moor) : 0.0;
        double k_munk = (omega_moor > 0.0 && st->k_munk_nm_per_rad > 0.0) ? st->k_munk_nm_per_rad : 0.0;
        double k_psi = k_psi_eff + k_munk;
        double c_psi = (omega_moor > 0.0) ? (2.0 * 0.42 * sqrt(1.25 * inertia_b[2] * k_psi_eff)) : 0.0;

        // Equilibrium & gravity accounting:
        //   - In "calm_water_tare" mode (default), fz_tare = Fz_calm(z=0) substitutes for
        //     weight (-m*g) plus the discrete cut-cell buoyancy residual, and (mx_tare, my_tare)
        //     remove any calm-water roll/pitch moment residual so static equilibrium sits at 0.
        //   - In "explicit_weight" mode, the host passes fz_tare = m*g and mx_tare = my_tare = 0,
        //     so Fz_net = Fz_fluid - m*g directly.
        double f_net[3] = {
            (double)sk6_out[2] - fx_tare - k_xy * st->pos[0] - c_xy * st->vel[0],
            (double)sk6_out[3]           - k_xy * st->pos[1] - c_xy * st->vel[1],
            (double)sk6_out[4] - fz_tare
        };
        double m_world[3] = {
            (double)sk6_out[5] - mx_tare,
            (double)sk6_out[6] - my_tare,
            (double)sk6_out[7] - k_psi * yaw_cur - c_psi * st->omega[2]
        };

        // 1. Translational Newton step with optional acceleration low-pass filter (gamma_relax in (0, 1])
        //    and instrumented safety position limits (never silently ignored: recorded in clamp_hits[0..2]):
        double pos_lim[3] = { 0.35, 0.45, 0.14 };
        for (int a = 0; a < 3; a++) {
            if (dof_mask & (1 << a)) {
                double a_raw = f_net[a] / mass_kg;
                st->acc_eff[a] = gamma_relax * a_raw + (1.0 - gamma_relax) * st->acc_eff[a];
                double v_new = st->vel[a] + dt * st->acc_eff[a];
                st->pos[a] += 0.5 * dt * (st->vel[a] + v_new);
                st->vel[a] = v_new;
                if (st->pos[a] > pos_lim[a]) {
                    st->pos[a] = pos_lim[a];
                    if (st->vel[a] > 0.0) st->vel[a] = 0.0;
                    st->clamp_hits[a] += 1;
                }
                if (st->pos[a] < -pos_lim[a]) {
                    st->pos[a] = -pos_lim[a];
                    if (st->vel[a] < 0.0) st->vel[a] = 0.0;
                    st->clamp_hits[a] += 1;
                }
            } else {
                st->acc_eff[a] = 0.0;
                st->vel[a] = 0.0;
            }
        }

        // 2. Rotational 3D Euler equations in principal body axes + exact SO(3) exponential-map quaternion update:
        double R[3][3];
        quat_to_rot_matrix(st->quat, R);
        double wb[3] = {0.0, 0.0, 0.0};
        double mb[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < 3; a++) {
            wb[a] = R[0][a] * st->omega[0] + R[1][a] * st->omega[1] + R[2][a] * st->omega[2];
            mb[a] = R[0][a] * m_world[0]   + R[1][a] * m_world[1]   + R[2][a] * m_world[2];
            if (!(dof_mask & (1 << (3 + a)))) {
                wb[a] = 0.0;
            }
        }
        double gyro[3] = {
            (inertia_b[2] - inertia_b[1]) * wb[1] * wb[2],
            (inertia_b[0] - inertia_b[2]) * wb[2] * wb[0],
            (inertia_b[1] - inertia_b[0]) * wb[0] * wb[1]
        };
        double wb_mid[3] = {0.0, 0.0, 0.0};
        double wb_new[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < 3; a++) {
            if (dof_mask & (1 << (3 + a))) {
                double alpha_raw = (mb[a] - gyro[a]) / inertia_b[a];
                st->alpha_b_eff[a] = gamma_relax * alpha_raw + (1.0 - gamma_relax) * st->alpha_b_eff[a];
                wb_new[a] = wb[a] + dt * st->alpha_b_eff[a];
                wb_mid[a] = 0.5 * (wb[a] + wb_new[a]);
            } else {
                st->alpha_b_eff[a] = 0.0;
                wb_new[a] = 0.0;
                wb_mid[a] = 0.0;
            }
        }

        double dth_b[3] = { wb_mid[0] * dt, wb_mid[1] * dt, wb_mid[2] * dt };
        double th_mag = sqrt(dth_b[0]*dth_b[0] + dth_b[1]*dth_b[1] + dth_b[2]*dth_b[2]);
        double dq_b[4];
        if (th_mag > 1e-12) {
            double s = sin(0.5 * th_mag) / th_mag;
            dq_b[0] = cos(0.5 * th_mag);
            dq_b[1] = s * dth_b[0];
            dq_b[2] = s * dth_b[1];
            dq_b[3] = s * dth_b[2];
        } else {
            dq_b[0] = 1.0;
            dq_b[1] = 0.5 * dth_b[0];
            dq_b[2] = 0.5 * dth_b[1];
            dq_b[3] = 0.5 * dth_b[2];
        }
        double q_next[4];
        quat_mul(st->quat, dq_b, q_next);
        quat_normalize(q_next);
        memcpy(st->quat, q_next, 4 * sizeof(double));

        // Instrumented rotational safety limits (45 deg roll/pitch, 90 deg yaw);
        // untouched unless exceeded, and counted in clamp_hits[3..5]:
        double ang_lim[3] = { 0.7853981633974483, 0.7853981633974483, 1.5707963267948966 };
        double ang_new[3] = { 0.0, 0.0, 0.0 };
        quat_to_euler_zyx(st->quat, &ang_new[0], &ang_new[1], &ang_new[2]);
        int ang_clamped = 0;
        for (int a = 0; a < 3; a++) {
            if (dof_mask & (1 << (3 + a))) {
                if (ang_new[a] > ang_lim[a]) {
                    ang_new[a] = ang_lim[a];
                    if (wb_new[a] > 0.0) wb_new[a] = 0.0;
                    st->clamp_hits[3 + a] += 1;
                    ang_clamped = 1;
                }
                if (ang_new[a] < -ang_lim[a]) {
                    ang_new[a] = -ang_lim[a];
                    if (wb_new[a] < 0.0) wb_new[a] = 0.0;
                    st->clamp_hits[3 + a] += 1;
                    ang_clamped = 1;
                }
            }
        }
        if (ang_clamped) {
            euler_zyx_to_quat(ang_new[0], ang_new[1], ang_new[2], st->quat);
        }

        double R_new[3][3];
        quat_to_rot_matrix(st->quat, R_new);
        for (int i = 0; i < 3; i++) {
            st->omega[i] = R_new[i][0] * wb_new[0] + R_new[i][1] * wb_new[1] + R_new[i][2] * wb_new[2];
        }
    }

    float vals_update[34];
    memcpy(vals_update, tailA, 34 * sizeof(float));
    vals_update[9]  = w_amp_cur;
    vals_update[13] = w_phase_cur;
    vals_update[21] = (float)st->pos[0];
    vals_update[22] = (float)st->pos[1];
    vals_update[23] = (float)st->pos[2];
    vals_update[24] = (float)st->quat[0];
    vals_update[25] = (float)st->quat[1];
    vals_update[26] = (float)st->quat[2];
    vals_update[27] = (float)st->quat[3];
    vals_update[28] = (float)st->vel[0];
    vals_update[29] = (float)st->vel[1];
    vals_update[30] = (float)st->vel[2];
    vals_update[31] = (float)st->omega[0];
    vals_update[32] = (float)st->omega[1];
    vals_update[33] = (float)st->omega[2];

    memcpy(tailA, vals_update, 34 * sizeof(float));
    memcpy(tailB, vals_update, 34 * sizeof(float));
}

#define SETTLE_MAX_HIST 256
typedef struct {
    int enabled;
    int dof_mask;
    int min_periods;
    int consec_diffs;
    double omega_e;
    double period_e;
    double tol;
    double floor_amp[6];
    int cur_period;
    int n_samples;
    double s00, s01, s02, s11, s12, s22;
    double b0[6], b1[6], b2[6];
    int n_periods;
    double hist[6][SETTLE_MAX_HIST];
    int settled;
    int settled_periods;
} SettlingTracker;

static inline void settling_reset_accum(SettlingTracker* tr) {
    tr->n_samples = 0;
    tr->s00 = tr->s01 = tr->s02 = tr->s11 = tr->s12 = tr->s22 = 0.0;
    for (int d = 0; d < 6; d++) {
        tr->b0[d] = tr->b1[d] = tr->b2[d] = 0.0;
    }
}

static inline void settling_init(
    SettlingTracker* tr,
    double tol,
    double omega_e,
    double k_wave,
    double w_amp,
    int dof_mask,
    int min_periods,
    int consec_diffs
) {
    memset(tr, 0, sizeof(*tr));
    if (tol > 0.0 && omega_e > 1e-9 && w_amp > 1e-9 && dof_mask != 0) {
        tr->enabled = 1;
        tr->dof_mask = dof_mask;
        tr->min_periods = (min_periods > 1) ? min_periods : 2;
        tr->consec_diffs = (consec_diffs > 0) ? consec_diffs : 1;
        tr->omega_e = omega_e;
        tr->period_e = 6.28318530717958647692 / omega_e;
        tr->tol = tol;
        double f_trans = 0.05 * w_amp;
        double f_rot = 0.05 * ((k_wave > 1e-6) ? k_wave : 1.0) * w_amp;
        tr->floor_amp[0] = f_trans;
        tr->floor_amp[1] = f_trans;
        tr->floor_amp[2] = f_trans;
        tr->floor_amp[3] = f_rot;
        tr->floor_amp[4] = f_rot;
        tr->floor_amp[5] = f_rot;
    }
}

static inline double settling_solve_amp(
    double s00, double s01, double s02, double s11, double s12, double s22,
    double b0, double b1, double b2
) {
    // Exact 3x3 symmetric normal-equations solve for y ~ c0 + a*cos + b*sin:
    double c00 = s11 * s22 - s12 * s12;
    double c01 = -(s01 * s22 - s12 * s02);
    double c02 = s01 * s12 - s11 * s02;
    double det = s00 * c00 + s01 * c01 + s02 * c02;
    if (fabs(det) < 1e-18) return 0.0;
    double c11 = s00 * s22 - s02 * s02;
    double c12 = -(s00 * s12 - s01 * s02);
    double c22 = s00 * s11 - s01 * s01;
    double inv_det = 1.0 / det;
    double a_cos = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det;
    double b_sin = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det;
    return hypot(a_cos, b_sin);
}

static inline int settling_step(SettlingTracker* tr, double t, const double vals[6]) {
    if (!tr->enabled) return 0;
    double t_boundary = (double)(tr->cur_period + 1) * tr->period_e;
    if (t + 1e-9 >= t_boundary) {
        if (tr->n_samples >= 20 && tr->n_periods < SETTLE_MAX_HIST) {
            int p_idx = tr->n_periods;
            for (int d = 0; d < 6; d++) {
                if (tr->dof_mask & (1 << d)) {
                    tr->hist[d][p_idx] = settling_solve_amp(
                        tr->s00, tr->s01, tr->s02, tr->s11, tr->s12, tr->s22,
                        tr->b0[d], tr->b1[d], tr->b2[d]
                    );
                } else {
                    tr->hist[d][p_idx] = 0.0;
                }
            }
            tr->n_periods += 1;
            int req_periods = tr->min_periods;
            if (tr->consec_diffs + 1 > req_periods) req_periods = tr->consec_diffs + 1;
            if (tr->n_periods >= req_periods) {
                int all_ok = 1;
                for (int d = 0; d < 6 && all_ok; d++) {
                    if (!(tr->dof_mask & (1 << d))) continue;
                    double fl = tr->floor_amp[d];
                    double vmin = tr->hist[d][tr->n_periods - tr->consec_diffs];
                    double vmax = vmin;
                    double vsum = 0.0;
                    for (int k = tr->n_periods - tr->consec_diffs; k < tr->n_periods; k++) {
                        double vcur = tr->hist[d][k];
                        double vprv = tr->hist[d][k - 1];
                        double denom = fmax(fmax(vcur, vprv), fl);
                        double rel = fabs(vcur - vprv) / denom;
                        if (rel > tr->tol) {
                            all_ok = 0;
                            break;
                        }
                        if (vcur < vmin) vmin = vcur;
                        if (vcur > vmax) vmax = vcur;
                        vsum += vcur;
                    }
                    if (all_ok) {
                        double vmean = vsum / (double)tr->consec_diffs;
                        double span_rel = (vmax - vmin) / fmax(vmean, fl);
                        if (span_rel > tr->tol) all_ok = 0;
                    }
                }
                if (all_ok) {
                    tr->settled = 1;
                    tr->settled_periods = tr->n_periods;
                    return 1;
                }
            }
        }
        tr->cur_period += 1;
        settling_reset_accum(tr);
    }
    double c = cos(tr->omega_e * t);
    double s = sin(tr->omega_e * t);
    tr->n_samples += 1;
    tr->s00 += 1.0;
    tr->s01 += c;
    tr->s02 += s;
    tr->s11 += c * c;
    tr->s12 += c * s;
    tr->s22 += s * s;
    for (int d = 0; d < 6; d++) {
        if (tr->dof_mask & (1 << d)) {
            tr->b0[d] += vals[d];
            tr->b1[d] += vals[d] * c;
            tr->b2[d] += vals[d] * s;
        }
    }
    return 0;
}
"""


def _make_fsi_host_src(grid, *, metal=False, craft=False):
    """Unified C99 / Apple Metal FSI host generator.

    With `craft=True`, stage 0 (`sk0_sdf_hull`) is replaced by `sk0_sdf_two_level_craft`,
    and `argv` gains a trailing `craft.bin` after `mx_tare`.
    """
    n_cells = grid["n_cells"]
    state_floats = CELL_FLOATS * n_cells
    in_floats = state_floats + TAIL_FLOATS
    sched_str, n_disp = _grid_schedule(grid)
    unique_stages, sched_pairs = parse_schedule(sched_str)
    sched_flat = [uidx for uidx, rep in sched_pairs for _ in range(rep)]
    if len(sched_flat) != n_disp or (len(sched_flat) % 2) != 0:
        raise RuntimeError(f"Seakeeping schedule must have even length {n_disp}, got {len(sched_flat)}")
    n_stages = len(unique_stages)
    sk6_idx = n_stages
    sched_csv = ", ".join(str(x) for x in sched_flat)
    arg_off = 1 if metal else 0
    min_argc = 18 + arg_off
    craft_arg_idx = 19 + arg_off
    settle_base = (20 if craft else 19) + arg_off
    tag_name = "seakeeping_fsi_metal" if metal else "seakeeping_fsi_c"

    if metal:
        headers = (
            "#import <Foundation/Foundation.h>\n"
            "#import <Metal/Metal.h>\n"
        )
        decls = "\n".join(f"extern void lam_mod_m_init_{i}(id<MTLDevice>);" for i in range(n_stages + 1)) + "\n"
        decls += "\n".join(
            f"extern void lam_mod_m_encode_{i}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);\n"
            f"extern double lam_mod_m_take_gpu_ms_{i}(void);"
            for i in range(n_stages)
        )
        stage_fns = [f"lam_mod_m_encode_{i}" for i in range(n_stages)]
        craft_check = craft_init = ""
        if craft:
            assert unique_stages[0] == "sk0_sdf_hull", unique_stages
            stage_fns[0] = "lam_mod_craft_m_encode_0"
            decls += (
                "\nextern void lam_mod_craft_m_init_0(id<MTLDevice>);"
                "\nextern void lam_mod_craft_m_0_load(id<MTLDevice>, const char*);"
                "\nextern void lam_mod_craft_m_encode_0(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);"
            )
            craft_check = f'if (argc < {craft_arg_idx + 1}) {{ fprintf(stderr, "missing craft.bin argument\\n"); return 1; }}'
            craft_init = f"lam_mod_craft_m_init_0(dev);\n    lam_mod_craft_m_0_load(dev, argv[{craft_arg_idx}]);"
        decls += f"\nextern void lam_mod_m_reduce_{sk6_idx}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, float*, uint32_t*);"
        m_take_gpu = " + ".join(f"lam_mod_m_take_gpu_ms_{i}()" for i in range(1 if craft else 0, n_stages))
        m_init_calls = "\n    ".join(f"lam_mod_m_init_{i}(dev);" for i in range(n_stages + 1))
        stage_table = (
            "typedef void (*lam_m_enc_fn_t)(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);\n"
            f"static lam_m_enc_fn_t kMFns[{n_stages}] = {{\n    {', '.join(stage_fns)}\n}};"
        )
        usage_prefix = "seakeeping_fsi_metal pipeline.metal"
        pool_open, pool_close = "@autoreleasepool {", "}"
        ignore_pipe = "(void)argv[1];"
        alloc_block = f"""id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {{ fprintf(stderr, "No Metal GPU device available\\n"); return 2; }}
    {m_init_calls}
    {craft_init}
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> fault_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
    *(uint32_t*)[fault_buf contents] = 0u;
    size_t bufBytes = (size_t){in_floats} * sizeof(float);
    id<MTLBuffer> bufA = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
    float* bA = (float*)[bufA contents];
    float* bB = (float*)[bufB contents];"""
        open_rc, read_rc, trace_rc, out_rc = 7, 8, 9, 10
        timing_init = "double gpu_ms_total = 0.0;"
        step_dispatch = f"""id<MTLCommandBuffer> cmd = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        id<MTLBuffer> src = bufA;
        id<MTLBuffer> dst = bufB;
        for (int d = 0; d < {n_disp}; d++) {{
            kMFns[kSchedule[d]](dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &fault_bits);
            id<MTLBuffer> tmp = src; src = dst; dst = tmp;
        }}
        if (enc != nil) {{ [enc endEncoding]; enc = nil; }}
        if (cmd != nil) {{
            [cmd commit];
            [cmd waitUntilCompleted];
            gpu_ms_total += (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
        }}
        gpu_ms_total += ({m_take_gpu});
        fault_bits |= *(const uint32_t*)[fault_buf contents];
        lam_mod_m_reduce_{sk6_idx}(dev, q, fault_buf, {n_cells}, bufA, tailA, sk6_out, &fault_bits);"""
        fault_cleanup = ""
        free_block = ""
        perf_block = f"""double ms_per_step = gpu_ms_total / (steps_run > 0 ? steps_run : 1);
    double mcups = ((double){n_cells} * steps_run) / (gpu_ms_total * 1e3);
    double mdups = ((double){n_cells} * steps_run * {n_disp}) / (gpu_ms_total * 1e3);
    printf("steps=%d max_steps=%d dispatches_per_step=%d cells=%d gpu_ms=%.3f wall_ms=%.3f ms_per_step=%.3f MCUPS=%.2f MDUPS=%.2f fault=0x%x clamp_hits_x=%d clamp_hits_y=%d clamp_hits_z=%d clamp_hits_roll=%d clamp_hits_pitch=%d clamp_hits_yaw=%d clamp_hits_total=%d settled=%d settled_periods=%d wall_hits=%d\\n",
           steps_run, steps, {n_disp}, {n_cells}, gpu_ms_total, wall_ms, ms_per_step, mcups, mdups, fault_bits,
           st.clamp_hits[0], st.clamp_hits[1], st.clamp_hits[2],
           st.clamp_hits[3], st.clamp_hits[4], st.clamp_hits[5], clamp_hits_total,
           settle.settled, settle.settled_periods, wall_hits);"""
    else:
        headers = ""
        decls = "\n".join(
            f"extern void lam_mod_c_{i}(int32_t, const float*, const float*, float*, uint32_t*);"
            for i in range(n_stages + 1)
        )
        stage_fns = [f"lam_mod_c_{i}" for i in range(n_stages)]
        craft_check = ""
        if craft:
            assert unique_stages[0] == "sk0_sdf_hull", unique_stages
            stage_fns[0] = "lam_mod_craft_c_0"
            decls += (
                "\nextern void lam_mod_craft_c_0_load(const char*);"
                "\nextern void lam_mod_craft_c_0(int32_t, const float*, const float*, float*, uint32_t*);"
            )
            craft_check = (
                f'if (argc < {craft_arg_idx + 1}) {{ fprintf(stderr, "missing craft.bin argument\\n"); return 1; }}\n'
                f"    lam_mod_craft_c_0_load(argv[{craft_arg_idx}]);"
            )
        stage_table = (
            "typedef void (*stage_fn)(int32_t, const float*, const float*, float*, uint32_t*);\n"
            f"static const stage_fn kStages[{n_stages}] = {{\n    {', '.join(stage_fns)}\n}};"
        )
        usage_prefix = "seakeeping_fsi_c"
        pool_open, pool_close = "{", "}"
        ignore_pipe = ""
        alloc_block = (
            f"float* bA = (float*)malloc({in_floats} * sizeof(float));\n"
            f"    float* bB = (float*)malloc({in_floats} * sizeof(float));"
        )
        open_rc, read_rc, trace_rc, out_rc = 2, 3, 4, 5
        timing_init = ""
        step_dispatch = f"""float* src = bA;
        float* dst = bB;
        for (int d = 0; d < {n_disp}; d++) {{
            kStages[kSchedule[d]]({n_cells}, src, tailA, dst, &fault_bits);
            float* tmp = src; src = dst; dst = tmp;
        }}
        lam_mod_c_{sk6_idx}({n_cells}, bA, tailA, sk6_out, &fault_bits);"""
        fault_cleanup = "free(bA); free(bB);"
        free_block = "free(bA);\n    free(bB);"
        perf_block = f"""double ms_per_step = wall_ms / (steps_run > 0 ? steps_run : 1);
    double mcups = ((double){n_cells} * steps_run) / (wall_ms * 1e3);
    double mdups = ((double){n_cells} * steps_run * {n_disp}) / (wall_ms * 1e3);
    printf("steps=%d max_steps=%d dispatches_per_step=%d cells=%d wall_ms=%.3f ms_per_step=%.3f MCUPS=%.2f MDUPS=%.2f fault=0x%x clamp_hits_x=%d clamp_hits_y=%d clamp_hits_z=%d clamp_hits_roll=%d clamp_hits_pitch=%d clamp_hits_yaw=%d clamp_hits_total=%d settled=%d settled_periods=%d wall_hits=%d\\n",
           steps_run, steps, {n_disp}, {n_cells}, wall_ms, ms_per_step, mcups, mdups, fault_bits,
           st.clamp_hits[0], st.clamp_hits[1], st.clamp_hits[2],
           st.clamp_hits[3], st.clamp_hits[4], st.clamp_hits[5], clamp_hits_total,
           settle.settled, settle.settled_periods, wall_hits);"""

    return f"""{headers}#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

{decls}

{stage_table}
static const int kSchedule[{n_disp}] = {{
    {sched_csv}
}};

{FSI_COMMON_STEP_C}

int main(int argc, char** argv) {{
    {pool_open}
    if (argc < {min_argc}) {{
        fprintf(stderr, "Usage: {usage_prefix} in.bin out.bin steps dof_mask mass I44 I55 I66 omega_e omega_moor gamma fx_tare fz_tare my_tare ramp_steps free_step trace.csv [mx_tare]\\n");
        return 1;
    }}
    {ignore_pipe}
    const char* in_path = argv[{1 + arg_off}];
    const char* out_path = argv[{2 + arg_off}];
    int steps = atoi(argv[{3 + arg_off}]);
    int dof_mask = atoi(argv[{4 + arg_off}]);
    double mass_kg = atof(argv[{5 + arg_off}]);
    double inertia_b[3] = {{ atof(argv[{6 + arg_off}]), atof(argv[{7 + arg_off}]), atof(argv[{8 + arg_off}]) }};
    double omega_e = atof(argv[{9 + arg_off}]);
    double omega_moor = atof(argv[{10 + arg_off}]);
    double gamma_relax = atof(argv[{11 + arg_off}]);
    double fx_tare = atof(argv[{12 + arg_off}]);
    double fz_tare = atof(argv[{13 + arg_off}]);
    double my_tare = atof(argv[{14 + arg_off}]);
    int ramp_steps = atoi(argv[{15 + arg_off}]);
    int free_step = atoi(argv[{16 + arg_off}]);
    const char* trace_path = argv[{17 + arg_off}];
    double mx_tare = (argc >= {19 + arg_off}) ? atof(argv[{18 + arg_off}]) : 0.0;
    {craft_check}
    double settle_tol = (argc >= {settle_base + 1}) ? atof(argv[{settle_base}]) : 0.0;
    double settle_k = (argc >= {settle_base + 2}) ? atof(argv[{settle_base + 1}]) : 1.0;
    int settle_min_per = (argc >= {settle_base + 3}) ? atoi(argv[{settle_base + 2}]) : {DEFAULT_SETTLE_MIN_PERIODS};
    int settle_consec = (argc >= {settle_base + 4}) ? atoi(argv[{settle_base + 3}]) : {DEFAULT_SETTLE_CONSEC_DIFFS};
    double k_munk_arg = (argc >= {settle_base + 5}) ? atof(argv[{settle_base + 4}]) : 0.0;

    {alloc_block}
    FILE* fi = fopen(in_path, "rb");
    if (!fi) return {open_rc};
    if (fread(bA, sizeof(float), {in_floats}, fi) != {in_floats}) return {read_rc};
    fclose(fi);
    memcpy(bB + {state_floats}, bA + {state_floats}, {TAIL_FLOATS} * sizeof(float));

    float* tailA = bA + {state_floats};
    float* tailB = bB + {state_floats};
    double dt = (double)tailA[3];
    float dx = tailA[4];
    double w_amp_target = (double)tailA[9];
    float w_h = tailA[14];

    RigidState6DOF st = {{
        .pos = {{ (double)tailA[21], (double)tailA[22], (double)tailA[23] }},
        .quat = {{ (double)tailA[24], (double)tailA[25], (double)tailA[26], (double)tailA[27] }},
        .vel = {{ (double)tailA[28], (double)tailA[29], (double)tailA[30] }},
        .omega = {{ (double)tailA[31], (double)tailA[32], (double)tailA[33] }},
        .acc_eff = {{ 0.0, 0.0, 0.0 }},
        .alpha_b_eff = {{ 0.0, 0.0, 0.0 }},
        .clamp_hits = {{ 0, 0, 0, 0, 0, 0 }},
        .k_munk_nm_per_rad = k_munk_arg
    }};
    quat_normalize(st.quat);
    WallContact walls;
    wall_contact_init(&walls);
    SeaState sea;
    sea_init(&sea, tailA);
    SettlingTracker settle;
    settling_init(&settle, settle_tol, omega_e, settle_k, w_amp_target, dof_mask, settle_min_per, settle_consec);

    FILE* ft = fopen(trace_path, "w");
    if (!ft) return {trace_rc};
    fprintf(ft, "step,t,x_cg,y_cg,z_cg,roll,pitch,yaw,vx_cg,vy_cg,vz_cg,wx,wy,wz,fx,fy,fz,mx,my,mz,water_vol,mix_ke,eta_up,eta_mid\\n");

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    {timing_init}
    float sk6_out[{SK6_OUT_FLOATS}] = {{0}};
    uint32_t fault_bits = 0u;
    int steps_run = 0;

    for (int step = 0; step < steps; step++) {{
        {step_dispatch}
        if (fault_bits != 0u) {{
            fprintf(stderr, "FATAL: {tag_name} runtime fault at step %d (fault=0x%x)\\n", step + 1, fault_bits);
            fclose(ft);
            {fault_cleanup}
            return 10;
        }}
        wall_contact_step(&walls, bA, {grid['nx']}, {grid['ny']}, {grid['nz']}, dx, step);
        advance_fsi_6dof(
            &st, step, dof_mask, ramp_steps, free_step, dt, w_amp_target, omega_e, omega_moor,
            mass_kg, inertia_b, gamma_relax, fx_tare, fz_tare, mx_tare, my_tare, sk6_out, tailA, tailB
        );
        sea_advance(&sea, step, ramp_steps, dt, tailA, tailB);
        double roll_e = 0.0, pitch_e = 0.0, yaw_e = 0.0;
        quat_to_euler_zyx(st.quat, &roll_e, &pitch_e, &yaw_e);
        float eta_up = probe_eta(bA, {grid['ix_probe_up']}, {grid['iy_probe_up']}, {grid['ny']}, {grid['nz']}, dx, w_h);
        float eta_mid = probe_eta(bA, {grid['ix_probe_mid']}, {grid['iy_probe_mid']}, {grid['ny']}, {grid['nz']}, dx, w_h);
        fprintf(
            ft,
            "%d,%.6f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.7f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.6f,%.5f,%.6f,%.6f\\n",
            step + 1, (step + 1) * dt,
            st.pos[0], st.pos[1], st.pos[2], roll_e, pitch_e, yaw_e,
            st.vel[0], st.vel[1], st.vel[2], st.omega[0], st.omega[1], st.omega[2],
            sk6_out[2], sk6_out[3], sk6_out[4], sk6_out[5], sk6_out[6], sk6_out[7],
            sk6_out[0], sk6_out[1], eta_up, eta_mid
        );
        steps_run = step + 1;
        double dof_vals[6] = {{ st.pos[0], st.pos[1], st.pos[2], roll_e, pitch_e, yaw_e }};
        if (settling_step(&settle, (step + 1) * dt, dof_vals)) {{
            break;
        }}
    }}
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fclose(ft);

    FILE* fo = fopen(out_path, "wb");
    if (!fo) return {out_rc};
    fwrite(bA, sizeof(float), {in_floats}, fo);
    fclose(fo);

    int clamp_hits_total = st.clamp_hits[0] + st.clamp_hits[1] + st.clamp_hits[2]
                         + st.clamp_hits[3] + st.clamp_hits[4] + st.clamp_hits[5];
    if (clamp_hits_total > 0) {{
        fprintf(stderr,
                "WARNING: {tag_name} hit 6-DOF position/attitude limits "
                "(x=%d y=%d z=%d roll=%d pitch=%d yaw=%d total=%d) -- RAO invalid!\\n",
                st.clamp_hits[0], st.clamp_hits[1], st.clamp_hits[2],
                st.clamp_hits[3], st.clamp_hits[4], st.clamp_hits[5], clamp_hits_total);
    }}

    int wall_hits = wall_contact_report(&walls, dt);
    double wall_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
    {perf_block}
    {free_block}
    return 0;
    {pool_close}
}}
"""


def make_fsi_host_c_src(grid, craft=False):
    """C99 FSI host. With `craft=True`, stage 0 (`sk0_sdf_hull`) is replaced by `sk0_sdf_two_level_craft`,
    and `argv` gains a trailing `craft.bin` after `mx_tare`."""
    return _make_fsi_host_src(grid, metal=False, craft=craft)


def make_fsi_host_metal_src(grid, craft=False):
    """Apple Metal FSI host. With `craft=True`, stage 0 (`sk0_sdf_hull`) is replaced by `sk0_sdf_two_level_craft`,
    and `argv` gains a trailing `craft.bin` after `mx_tare`."""
    return _make_fsi_host_src(grid, metal=True, craft=craft)


def make_implicit_fsi_metal_src(
    nx: int,
    ny: int,
    nz: int,
    *,
    cell_floats: int,
    tail_floats: int,
    sk6_out_floats: int,
    decls_c: str,
    init_calls_c: str,
    dispatch_c: str,
    reduce_call_c: str,
    with_roll: bool = False,
) -> str:
    """Shared Apple Metal implicit fixed-point FSI host generator for seakeeping validation suites."""
    n_cells = nx * ny * nz
    state_floats = cell_floats * n_cells
    in_floats = state_floats + tail_floats

    if with_roll:
        cli_parse = """if (argc < 16) { fprintf(stderr, "args\\n"); return 1; }
        const char* in_path = argv[1];
        const char* hull_path = argv[2];
        int steps = atoi(argv[3]);
        int dof_mask = atoi(argv[4]);
        double mass_full = atof(argv[5]);
        double I44_full = atof(argv[6]);
        double I55_full = atof(argv[7]);
        double omega_e = atof(argv[8]);
        double fz_tare = atof(argv[9]);
        double my_tare = 0.0;
        double init_roll_rad = atof(argv[10]);
        double init_yaw_rad = atof(argv[11]);
        double gamma_r = atof(argv[12]);
        int ramp_steps = atoi(argv[13]);
        int free_step = atoi(argv[14]);
        const char* trace_path = argv[15];
        int fsi_iters = (argc >= 17) ? atoi(argv[16]) : 0;"""
        quat_helper = """static void euler_zyx_to_quat(double roll, double pitch, double yaw, float* q4) {
    double cr = cos(0.5 * roll), sr = sin(0.5 * roll);
    double cp = cos(0.5 * pitch), sp = sin(0.5 * pitch);
    double cy = cos(0.5 * yaw), sy = sin(0.5 * yaw);
    q4[0] = (float)(cr * cp * cy + sr * sp * sy);
    q4[1] = (float)(sr * cp * cy - cr * sp * sy);
    q4[2] = (float)(cr * sp * cy + sr * cp * sy);
    q4[3] = (float)(cr * cp * sy - sr * sp * cy);
}"""
        init_quat_apply = "euler_zyx_to_quat(roll, pitch, yaw, tailA + 24);\n        euler_zyx_to_quat(roll, pitch, yaw, tailB + 24);"
        trace_hdr = "step,t_s,heave_m,roll_deg,pitch_deg,fx_N,fy_N,fz_N,mx_Nm,my_Nm,mz_Nm"
        trace_fmt = "%d,%.5f,%.6f,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\\n"
        trace_args = "step + 1, t_next, z_cg - z_cg0, roll * 57.29577951308232, pitch * 57.29577951308232, sk6[2], sk6[3], sk6[4], sk6[5], sk6[6], sk6[7]"
        summary_printf = f'printf("steps=%d wall_ms=%.1f ms_per_step=%.2f MCUPS=%.1f clamp_hits=%d fsi_avg_iters=%.2f fsi_max_resid=%.4f fsi_unconverged=%ld fault=0x%x\\n", steps, wall_ms, wall_ms / steps, ((double){n_cells} * steps) / (wall_ms * 1e3), clamp_hits, fsi_avg, fsi_max_resid, fsi_unconverged, flt);'
    else:
        cli_parse = """if (argc < 14) { fprintf(stderr, "args\\n"); return 1; }
        const char* in_path = argv[1];
        const char* hull_path = argv[2];
        int steps = atoi(argv[3]);
        int dof_mask = atoi(argv[4]);
        double mass_full = atof(argv[5]);
        double I44_full = 1.0;
        double I55_full = atof(argv[6]);
        double omega_e = atof(argv[7]);
        double fz_tare = atof(argv[8]);
        double my_tare = atof(argv[9]);
        double init_roll_rad = 0.0, init_yaw_rad = 0.0, gamma_r = 1.0;
        int ramp_steps = atoi(argv[10]);
        int free_step = atoi(argv[11]);
        int fsi_iters = atoi(argv[12]);
        const char* trace_path = argv[13];"""
        quat_helper = """static void euler_zyx_to_quat(double roll, double pitch, double yaw, float* q4) {
    (void)roll; (void)yaw;
    q4[0] = (float)cos(0.5 * pitch);
    q4[1] = 0.0f;
    q4[2] = (float)sin(0.5 * pitch);
    q4[3] = 0.0f;
}"""
        init_quat_apply = ""
        trace_hdr = "step,t_s,heave_m,pitch_deg,fx_N,fz_N,my_Nm"
        trace_fmt = "%d,%.5f,%.6f,%.5f,%.4f,%.4f,%.4f\\n"
        trace_args = "step + 1, t_next, z_cg - z_cg0, pitch * 57.29577951308232, sk6[2], sk6[4], sk6[6]"
        summary_printf = f'printf("steps=%d wall_ms=%.1f ms_per_step=%.2f MCUPS=%.1f clamp_hits=%d fsi_avg_it=%.2f fsi_unconv=%ld fault=0x%x\\n", steps, wall_ms, wall_ms / steps, ((double){n_cells} * steps) / (wall_ms * 1e3), clamp_hits, fsi_avg, fsi_unconverged, flt);'

    return f"""#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

{decls_c}

{quat_helper}

static inline void trap_clamp_dof(double x0, double v0, double a, double dt, double lo, double hi, double* x_out, double* v_out, int* hits) {{
    double vn = v0 + dt * a;
    double xn = x0 + 0.5 * dt * (v0 + vn);
    if (xn > hi) {{ xn = hi; if (vn > 0.0) vn = 0.0; if (hits) (*hits)++; }}
    if (xn < lo) {{ xn = lo; if (vn < 0.0) vn = 0.0; if (hits) (*hits)++; }}
    *x_out = xn;
    *v_out = vn;
}}

int main(int argc, char** argv) {{
    @autoreleasepool {{
        {cli_parse}

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        {init_calls_c}
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> fault_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t*)[fault_buf contents] = 0u;

        size_t bufBytes = (size_t){in_floats} * sizeof(float);
        id<MTLBuffer> bufA = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf0 = (fsi_iters > 1 && dof_mask != 0 && free_step >= 0)
            ? [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared]
            : nil;
        float* bA = (float*)[bufA contents];
        float* bB = (float*)[bufB contents];
        FILE* fi = fopen(in_path, "rb");
        if (!fi) return 3;
        if (fread(bA, sizeof(float), {in_floats}, fi) != {in_floats}) {{ fclose(fi); return 3; }}
        fclose(fi);
        memcpy(bB + {state_floats}, bA + {state_floats}, {tail_floats} * sizeof(float));

        float* tailA = bA + {state_floats};
        float* tailB = bB + {state_floats};
        double dt = (double)tailA[3];
        double w_amp_target = (double)tailA[9];
        double L_hull = (double)tailA[15];
        double B_hull = (double)tailA[16];
        double z_cg = (double)tailA[23];
        double z_cg0 = z_cg;
        double roll = init_roll_rad, pitch = 0.0, yaw = init_yaw_rad;
        double vz = 0.0, wx = 0.0, wy = 0.0;
        double az_eff = 0.0, ax_eff = 0.0, ay_eff = 0.0;
        double z_lim = 0.45 * L_hull;
        if (z_lim < 0.25) z_lim = 0.25;
        // Strip-theory virtual added-mass preconditioner for implicit FSI fixed-point sub-iterations:
        // (M + A_virt) * a^(k+1) = F_net(a^k) + A_virt * a^k; cancels identically at convergence.
        double av_z = fmax(mass_full, (M_PI / 8.0) * 1000.0 * B_hull * B_hull * L_hull);
        double av_x = 0.25 * I44_full;
        double av_y = fmax(I55_full, (M_PI / 96.0) * 1000.0 * B_hull * B_hull * L_hull * L_hull * L_hull);
        {init_quat_apply}

        FILE* ft = fopen(trace_path, "w");
        if (!ft) return 4;
        fprintf(ft, "{trace_hdr}\\n");
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        uint32_t flt = 0u;
        int clamp_hits = 0;
        long fsi_steps = 0, fsi_total_iters = 0, fsi_unconverged = 0;
        double fsi_max_resid = 0.0;

        for (int step = 0; step < steps; step++) {{
            double t_next = (step + 1) * dt;
            double ramp = (ramp_steps > 0 && step < ramp_steps) ? ((double)(step + 1) / (double)ramp_steps) : 1.0;
            int use_implicit_fsi = (free_step >= 0 && step >= free_step && dof_mask != 0 && fsi_iters > 1);
            int n_fsi = use_implicit_fsi ? fsi_iters : 1;

            double z0 = z_cg, r0 = roll, p0 = pitch;
            double vz0 = vz, wx0 = wx, wy0 = wy;
            double az_k = az_eff, ax_k = ax_eff, ay_k = ay_eff;
            float sk6[{sk6_out_floats}] = {{0}};
            int iters_used = 0, converged = 0;
            double last_rmax = 0.0;

            if (use_implicit_fsi) {{
                memcpy([buf0 contents], [bufA contents], bufBytes);
            }}

            for (int it = 0; it < n_fsi; it++) {{
                if (use_implicit_fsi) {{
                    if (it > 0) {{
                        memcpy([bufA contents], [buf0 contents], bufBytes);
                        bA = (float*)[bufA contents];
                        tailA = bA + {state_floats};
                        memcpy(tailB, tailA, {tail_floats} * sizeof(float));
                    }}
                    double z_t = z0, vz_t = 0.0, r_t = r0, wx_t = 0.0, p_t = p0, wy_t = 0.0;
                    if (dof_mask & 4)  trap_clamp_dof(z0, vz0, az_k, dt, z_cg0 - z_lim, z_cg0 + z_lim, &z_t, &vz_t, NULL);
                    if (dof_mask & 8)  trap_clamp_dof(r0, wx0, ax_k, dt, -0.70, 0.70, &r_t, &wx_t, NULL);
                    if (dof_mask & 16) trap_clamp_dof(p0, wy0, ay_k, dt, -0.65, 0.65, &p_t, &wy_t, NULL);
                    tailA[23] = (float)z_t;
                    euler_zyx_to_quat(r_t, p_t, yaw, tailA + 24);
                    tailA[30] = (float)vz_t;
                    tailA[31] = (float)wx_t;
                    tailA[32] = (float)wy_t;
                    memcpy(tailB, tailA, 34 * sizeof(float));
                }}

                id<MTLCommandBuffer> cmd = nil;
                id<MTLComputeCommandEncoder> enc = nil;
                id<MTLBuffer> src = bufA, dst = bufB;
                {dispatch_c}
                if (enc != nil) {{ [enc endEncoding]; enc = nil; }}
                if (cmd != nil) {{
                    [cmd commit];
                    [cmd waitUntilCompleted];
                }}
                flt |= *(const uint32_t*)[fault_buf contents];
                if (src != bufA) {{
                    id<MTLBuffer> tmp = bufA; bufA = bufB; bufB = tmp;
                    bA = (float*)[bufA contents]; bB = (float*)[bufB contents];
                    tailA = bA + {state_floats}; tailB = bB + {state_floats};
                }}

                memset(sk6, 0, sizeof(sk6));
                {reduce_call_c}
                if (flt != 0u) {{ fprintf(stderr, "FAULT step=%d flt=0x%x\\n", step + 1, flt); fclose(ft); return 10; }}

                if (use_implicit_fsi) {{
                    double az_n = (dof_mask & 4)  ? (((double)sk6[4] - fz_tare + av_z * az_k) / (mass_full + av_z)) : 0.0;
                    double ax_n = (dof_mask & 8)  ? (((double)sk6[5] + av_x * ax_k) / (I44_full + av_x)) : 0.0;
                    double ay_n = (dof_mask & 16) ? (((double)sk6[6] - my_tare + av_y * ay_k) / (I55_full + av_y)) : 0.0;
                    double dz_r = fabs(az_n - az_k) / (fabs(az_n) + 0.1);
                    double dx_r = fabs(ax_n - ax_k) / (fabs(ax_n) + 0.1);
                    double dy_r = fabs(ay_n - ay_k) / (fabs(ay_n) + 0.1);
                    double rmax = fmax(dz_r, fmax(dx_r, dy_r));
                    iters_used = it + 1;
                    last_rmax = rmax;
                    az_k = az_n; ax_k = ax_n; ay_k = ay_n;
                    if (it >= 1 && rmax < 0.02) {{ converged = 1; break; }}
                }}
            }}
            if (use_implicit_fsi) {{
                fsi_steps++;
                fsi_total_iters += iters_used;
                if (last_rmax > fsi_max_resid) fsi_max_resid = last_rmax;
                if (!converged) fsi_unconverged++;
            }}

            if (free_step >= 0 && step >= free_step) {{
                if (use_implicit_fsi) {{
                    az_eff = az_k; ax_eff = ax_k; ay_eff = ay_k;
                }} else {{
                    if (dof_mask & 4)  az_eff = gamma_r * (((double)sk6[4] - fz_tare) / mass_full) + (1.0 - gamma_r) * az_eff;
                    if (dof_mask & 8)  ax_eff = gamma_r * ((double)sk6[5] / I44_full) + (1.0 - gamma_r) * ax_eff;
                    if (dof_mask & 16) ay_eff = gamma_r * (((double)sk6[6] - my_tare) / I55_full) + (1.0 - gamma_r) * ay_eff;
                }}
                if (dof_mask & 4)  trap_clamp_dof(z0, vz0, az_eff, dt, z_cg0 - z_lim, z_cg0 + z_lim, &z_cg, &vz, &clamp_hits);
                if (dof_mask & 8)  trap_clamp_dof(r0, wx0, ax_eff, dt, -0.70, 0.70, &roll, &wx, &clamp_hits);
                if (dof_mask & 16) trap_clamp_dof(p0, wy0, ay_eff, dt, -0.65, 0.65, &pitch, &wy, &clamp_hits);
            }}

            float vals[34];
            memcpy(vals, tailA, 34 * sizeof(float));
            vals[9]  = (float)(w_amp_target * ramp);
            vals[13] = (float)(omega_e * t_next);
            vals[23] = (float)z_cg;
            euler_zyx_to_quat(roll, pitch, yaw, vals + 24);
            vals[30] = (float)vz;
            vals[31] = (float)wx;
            vals[32] = (float)wy;
            memcpy(tailA, vals, 34 * sizeof(float));
            memcpy(tailB, vals, 34 * sizeof(float));

            fprintf(ft, "{trace_fmt}", {trace_args});
        }}
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fclose(ft);
        double wall_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
        double fsi_avg = (fsi_steps > 0) ? ((double)fsi_total_iters / (double)fsi_steps) : 1.0;
        {summary_printf}
        return 0;
    }}
}}
"""


def compile_fsi_binaries_for_grid(grid, copy_shader=False):
    tag = grid["tag"]
    n_cells = grid["n_cells"]
    gdir = os.path.join(get_build_dir(), tag)
    os.makedirs(gdir, exist_ok=True)
    pipe_dir = os.path.join(gdir, "pipe")
    sk6_dir = os.path.join(gdir, "sk6")
    lam_bin = find_lam_bin(ROOT)

    print(f"[1/3] Compiling 26-dispatch Laminate 6-DOF 3D VOF+CutCell pipeline [{tag}: {grid['nx']}x{grid['ny']}x{grid['nz']} = {n_cells:,} cells]...")
    unique_stages, _ = parse_schedule(SCHEDULE)
    mod_info = compile_kernel_modules(lam_bin, CORPUS, unique_stages + ["sk6_forces_moments"], n_cells, pipe_dir)
    print(f"[2/3] Compiling @sk6_forces_moments 8-scalar 6-wrench reducer [{tag}]...")
    compile_kernel(lam_bin, CORPUS, "sk6_forces_moments", sk6_dir, dims=f"N={n_cells}")

    c_host_path = os.path.join(gdir, "seakeeping_fsi_c.c")
    m_host_path = os.path.join(gdir, "seakeeping_fsi_metal.m")
    with open(c_host_path, "w", encoding="utf-8") as f:
        f.write(make_fsi_host_c_src(grid))
    with open(m_host_path, "w", encoding="utf-8") as f:
        f.write(make_fsi_host_metal_src(grid))

    fsi_c_bin = os.path.join(gdir, "seakeeping_fsi_c")
    fsi_m_bin = os.path.join(gdir, "seakeeping_fsi_metal")

    print(f"[3/3] Linking C99 & Apple Metal Unified-Memory 6-DOF FSI runners [{tag}]...")
    clt_clang = "/Library/Developer/CommandLineTools/usr/bin/clang"
    clt_sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    if os.path.isfile(clt_clang) and os.path.isdir(clt_sdk):
        clang_base = [clt_clang, "-isysroot", clt_sdk]
    else:
        clang_base = ["clang"]
    subprocess.run([*clang_base, "-O3", "-ffp-contract=off", c_host_path, *mod_info["c_objs"], "-lm", "-o", fsi_c_bin], check=True)
    subprocess.run(
        [*clang_base, "-O3", "-ffp-contract=off", "-fobjc-arc", m_host_path, *mod_info["m_objs"], "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", fsi_m_bin],
        check=True,
    )

    if copy_shader:
        shutil.copyfile(
            os.path.join(pipe_dir, "pipeline.metal"),
            os.path.join(SK_DIR, "generated_seakeeping_pipeline.metal"),
        )
    turb_suffix = "" if TURB_MODEL == "sa" else f":{TURB_MODEL}"
    digest = compute_source_digest(lam_bin, CORPUS, f"seakeeping_fsi:{tag}{turb_suffix}", extra_files=[os.path.abspath(__file__)])
    write_work_digest(gdir, digest, context=f"seakeeping_fsi:{tag}{turb_suffix}")
    return {
        "grid": grid,
        "pipe_metal_shader": os.path.join(pipe_dir, "pipeline.metal"),
        "sk6_bench_c": os.path.join(sk6_dir, "bench_c"),
        "fsi_c": fsi_c_bin,
        "fsi_metal": fsi_m_bin,
    }


def compile_all_fsi_binaries(write_metal_snapshot=False):
    get_build_dir()
    return {
        "head": compile_fsi_binaries_for_grid(GRID_HEAD, copy_shader=write_metal_snapshot),
        "basin": compile_fsi_binaries_for_grid(GRID_BASIN, copy_shader=False),
    }


# =============================================================================
# 4. Trace Harmonic / Decay Analysis & 2D Slice Extraction
# =============================================================================

def read_trace_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = {k: float(v) for k, v in r.items()}
            if "pitch" in d and "theta" not in d:
                d["theta"] = d["pitch"]
            rows.append(d)
    return rows


def harmonic_fit(t_arr, y_arr, omega):
    """Fits y(t) ~ c0 + a*cos(omega*t) + b*sin(omega*t) over an exact integer-period window."""
    X = np.column_stack([np.ones_like(t_arr), np.cos(omega * t_arr), np.sin(omega * t_arr)])
    beta, _, _, _ = np.linalg.lstsq(X, y_arr, rcond=None)
    c0, a_cos, b_sin = float(beta[0]), float(beta[1]), float(beta[2])
    amp = math.hypot(a_cos, b_sin)
    phase_deg = math.degrees(math.atan2(-b_sin, a_cos))
    return c0, amp, phase_deg


SETTLE_DOF_SPECS = (
    (0, "surge", "x_cg", False),
    (1, "sway", "y_cg", False),
    (2, "heave", "z_cg", False),
    (3, "roll", "roll", True),
    (4, "pitch", "pitch", True),
    (5, "yaw", "yaw", True),
)


def evaluate_wave_settling(
    rows,
    omega_e,
    k_wave,
    w_amp_nom,
    dof_mask=DOF_2DOF_HEAVE_PITCH,
    settle_tol=DEFAULT_SETTLE_TOL,
    min_periods=DEFAULT_SETTLE_MIN_PERIODS,
    consec_diffs=DEFAULT_SETTLE_CONSEC_DIFFS,
    max_sim_time_s=None,
):
    """
    Evaluate period-by-period harmonic amplitude settling for all active DOFs in `dof_mask`.
    A DOF is settled when at least `max(min_periods, consec_diffs + 1)` complete encounter
    periods have finished AND both:
      1. The last `consec_diffs` consecutive period-to-period relative amplitude changes
         `|A_k - A_{k-1}| / max(A_k, A_{k-1}, floor)` are <= `settle_tol`, AND
      2. The trailing `consec_diffs`-period spread `(max - min) / max(mean, floor)` is <= `settle_tol`.
    The amplitude floor (`SETTLE_AMP_FLOOR_RAO` * `w_amp_nom` for translation, `* k_wave` for rotation)
    prevents near-zero symmetry modes from failing on numerical noise while checking all excited modes.
    """
    tol = validate_settle_tol(settle_tol)
    t = np.array([r["t"] for r in rows], dtype=np.float64)
    T_e = 2.0 * math.pi / omega_e
    t_end = float(t[-1]) if len(t) > 0 else 0.0
    n_tot = int((t_end + 1e-9) / T_e) if T_e > 0.0 else 0

    req_periods = max(int(min_periods), int(consec_diffs) + 1)
    floor_trans = SETTLE_AMP_FLOOR_RAO * float(w_amp_nom)
    floor_rot = SETTLE_AMP_FLOOR_RAO * max(float(k_wave), 1e-6) * float(w_amp_nom)

    per_dof = {}
    checked_dofs = []
    all_settled = True
    max_rel_all = 0.0
    max_span_all = 0.0
    have_recent = False

    period_masks = []
    for p in range(n_tot):
        m = (t >= p * T_e) & (t < (p + 1) * T_e)
        if int(np.sum(m)) >= 20:
            period_masks.append(m)
    n_periods = len(period_masks)

    for bit, name, col, is_rot in SETTLE_DOF_SPECS:
        if not (int(dof_mask) & (1 << bit)):
            continue
        checked_dofs.append(name)
        vals_full = np.array([r[col] for r in rows], dtype=np.float64)
        fl = floor_rot if is_rot else floor_trans
        amps = []
        for m in period_masks:
            _, amp, _ = harmonic_fit(t[m], vals_full[m], omega_e)
            amps.append(float(amp))
        rel_changes = [
            abs(amps[i] - amps[i - 1]) / max(amps[i], amps[i - 1], fl)
            for i in range(1, len(amps))
        ]
        excited = bool(amps and max(amps) >= fl)
        if n_periods >= req_periods:
            recent_diffs = rel_changes[-consec_diffs:]
            max_recent_rel = max(recent_diffs)
            tail_w = amps[-consec_diffs:]
            mean_w = float(np.mean(tail_w))
            recent_span = (max(tail_w) - min(tail_w)) / max(mean_w, fl)
            dof_settled = (max_recent_rel <= tol) and (recent_span <= tol)
            have_recent = True
            max_rel_all = max(max_rel_all, max_recent_rel)
            max_span_all = max(max_span_all, recent_span)
        else:
            max_recent_rel = max(rel_changes[-consec_diffs:]) if rel_changes else None
            recent_span = None
            dof_settled = False

        if not dof_settled:
            all_settled = False

        scale = (180.0 / math.pi) if is_rot else 1000.0
        unit = "deg" if is_rot else "mm"
        per_dof[name] = {
            "unit": unit,
            "excited": excited,
            "settled": dof_settled,
            "period_amps": [round(a * scale, 3) for a in amps],
            "period_rel_changes": [round(d, 5) for d in rel_changes],
            "max_recent_rel_change": round(max_recent_rel, 5) if max_recent_rel is not None else None,
            "recent_span_rel": round(recent_span, 5) if recent_span is not None else None,
        }

    if not checked_dofs:
        all_settled = False

    fx_full = np.array([r["fx"] for r in rows], dtype=np.float64) if rows else np.array([], dtype=np.float64)
    fy_full = np.array([r["fy"] for r in rows], dtype=np.float64) if rows else np.array([], dtype=np.float64)
    mean_fx_per_period = [round(float(np.mean(fx_full[m])), 3) for m in period_masks]
    mean_fy_per_period = [round(float(np.mean(fy_full[m])), 3) for m in period_masks]

    return {
        "settled": all_settled,
        "checks_harmonic_motions_only": True,
        "mean_forces_settled": False,
        "mean_forces_note": (
            "Settling gate checks harmonic motion amplitudes only; calm-water drag tare (fixed 3.5 s) "
            "and per-period mean horizontal forces (added resistance / wave drift) are not gated and "
            "drift by ~1-2 N over longer runs."
        ),
        "hit_cap_unsettled": not all_settled,
        "tolerance": tol,
        "min_periods_required": int(min_periods),
        "consec_diffs_required": int(consec_diffs),
        "amp_floor_rao": SETTLE_AMP_FLOOR_RAO,
        "periods_completed": n_periods,
        "period_e_s": round(T_e, 4),
        "sim_time_s": round(t_end, 3),
        "max_sim_time_s": round(float(max_sim_time_s), 3) if max_sim_time_s is not None else None,
        "max_recent_rel_change": round(max_rel_all, 5) if have_recent else None,
        "max_recent_span_rel": round(max_span_all, 5) if have_recent else None,
        "checked_dofs": checked_dofs,
        "per_dof": per_dof,
        "mean_fx_per_period_N": mean_fx_per_period,
        "mean_fy_per_period_N": mean_fy_per_period,
    }


def _prepare_wave_analysis(
    rows,
    omega_e,
    k_wave,
    w_amp_nom,
    B_h,
    dof_mask,
    probe_thresh_ratio,
    warn_prefix,
    *,
    position_limit_hits=None,
    acc_filter_gamma=None,
    label="",
    settle_tol=DEFAULT_SETTLE_TOL,
    min_periods=DEFAULT_SETTLE_MIN_PERIODS,
    consec_diffs=DEFAULT_SETTLE_CONSEC_DIFFS,
    max_sim_time_s=None,
):
    t = np.array([r["t"] for r in rows], dtype=np.float64)
    eta_up = np.array([r["eta_up"] for r in rows], dtype=np.float64)
    eta_mid = np.array([r["eta_mid"] for r in rows], dtype=np.float64)
    settling = evaluate_wave_settling(
        rows,
        omega_e,
        k_wave,
        w_amp_nom,
        dof_mask=dof_mask,
        settle_tol=settle_tol,
        min_periods=min_periods,
        consec_diffs=consec_diffs,
        max_sim_time_s=max_sim_time_s,
    )
    T_e = 2.0 * math.pi / omega_e
    t_end = float(t[-1])
    n_per = max(1, min(3, settling["periods_completed"]))
    t_win_start = t_end - n_per * T_e
    mask = t >= t_win_start
    _, eta_up_amp, _ = harmonic_fit(t[mask], eta_up[mask], omega_e)
    _, eta_mid_amp, eta_mid_ph = harmonic_fit(t[mask], eta_mid[mask], omega_e)
    a_ref = eta_up_amp if eta_up_amp > probe_thresh_ratio * w_amp_nom else w_amp_nom
    denom_aw = RHO_W * GRAV * (a_ref ** 2) * (B_h ** 2) / L_HULL

    hits = (
        dict(position_limit_hits)
        if position_limit_hits is not None
        else {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0, "wall": 0, "total": 0}
    )
    hits.setdefault("total", sum(int(hits.get(k, 0)) for k in ("x", "y", "z", "roll", "pitch", "yaw", "wall")))
    reasons = []
    tag_str = f"[{label}] " if label else ""
    if int(hits["total"]) > 0:
        reasons.append(
            f"position/attitude limit or tank wall hit {hits['total']} times "
            f"(x={hits.get('x', 0)}, y={hits.get('y', 0)}, z={hits.get('z', 0)}, "
            f"roll={hits.get('roll', 0)}, pitch={hits.get('pitch', 0)}, yaw={hits.get('yaw', 0)}, wall={hits.get('wall', 0)})"
        )
    if not settling["settled"]:
        reasons.append(
            f"motion unsettled after {settling['periods_completed']} periods ({settling['sim_time_s']:.2f} s): "
            f"max_rel_change={settling['max_recent_rel_change']}, "
            f"max_span_rel={settling['max_recent_span_rel']} (tol={settling['tolerance']})"
        )
    rao_valid = len(reasons) == 0
    invalid_reason = "; ".join(reasons) if reasons else None
    if not rao_valid:
        print(f"WARNING {tag_str}{warn_prefix}: {invalid_reason}", file=sys.stderr)

    base = {
        "fit_periods": n_per,
        "fit_window_s": [round(float(t_win_start), 3), round(t_end, 3)],
        "a_nominal_m": round(w_amp_nom, 4),
        "a_probe_up_m": round(eta_up_amp, 4),
        "a_probe_mid_m": round(eta_mid_amp, 4),
        "a_ref_used_m": round(a_ref, 4),
        "position_limit_hits": hits,
        "settled": settling["settled"],
        "mean_forces_settled": False,
        "settling": settling,
        "rao_valid": rao_valid,
    }
    if acc_filter_gamma is not None:
        base["acc_filter_gamma"] = float(acc_filter_gamma)
    if invalid_reason is not None:
        base["rao_invalid_reason"] = invalid_reason
    return t, mask, a_ref, eta_mid_ph, denom_aw, base


def analyze_wave_run(
    rows,
    omega_e,
    k_wave,
    w_amp_nom,
    B_h,
    r_calm_fx,
    position_limit_hits=None,
    acc_filter_gamma=None,
    label="",
    settle_tol=DEFAULT_SETTLE_TOL,
    min_periods=DEFAULT_SETTLE_MIN_PERIODS,
    consec_diffs=DEFAULT_SETTLE_CONSEC_DIFFS,
    max_sim_time_s=None,
):
    t, mask, a_ref, eta_mid_ph, denom_aw, base = _prepare_wave_analysis(
        rows, omega_e, k_wave, w_amp_nom, B_h, DOF_2DOF_HEAVE_PITCH, 0.5, "Linear RAO INVALID",
        position_limit_hits=position_limit_hits, acc_filter_gamma=acc_filter_gamma, label=label,
        settle_tol=settle_tol, min_periods=min_periods, consec_diffs=consec_diffs, max_sim_time_s=max_sim_time_s,
    )
    z3 = np.array([r["z_cg"] for r in rows], dtype=np.float64)
    th = np.array([r["pitch"] for r in rows], dtype=np.float64)
    fx = np.array([r["fx"] for r in rows], dtype=np.float64)
    z_mean, z_amp, z_ph = harmonic_fit(t[mask], z3[mask], omega_e)
    th_mean, th_amp, th_ph = harmonic_fit(t[mask], th[mask], omega_e)
    fx_mean = float(np.mean(fx[mask]))
    _, fx_amp, _ = harmonic_fit(t[mask], fx[mask], omega_e)
    raw_N = fx_mean - r_calm_fx
    sigma_aw = raw_N / denom_aw
    sigma_aw_nom = raw_N / (RHO_W * GRAV * (w_amp_nom ** 2) * (B_h ** 2) / L_HULL)
    sub = rows[3::4]
    out = {
        **base,
        "heave_amp_m": round(z_amp, 5),
        "pitch_amp_deg": round(math.degrees(th_amp), 4),
        "heave_mean_mm": round(z_mean * 1000.0, 3),
        "pitch_mean_deg": round(math.degrees(th_mean), 4),
        "heave_rao_probe": round(z_amp / a_ref, 4),
        "pitch_rao_probe": round(th_amp / (k_wave * a_ref), 4),
        "heave_rao_nominal": round(z_amp / w_amp_nom, 4),
        "pitch_rao_nominal": round(th_amp / (k_wave * w_amp_nom), 4),
        "heave_phase_rel_mid_deg": round(((z_ph - eta_mid_ph + 180.0) % 360.0) - 180.0, 2),
        "pitch_phase_rel_mid_deg": round(((th_ph - eta_mid_ph + 180.0) % 360.0) - 180.0, 2),
        "mean_fx_N": round(fx_mean, 3),
        "osc_fx_amp_N": round(fx_amp, 3),
        "added_resistance_N": round(raw_N, 3),
        "sigma_aw": round(sigma_aw, 4),
        "sigma_aw_nominal": round(sigma_aw_nom, 4),
        "trace_50hz": {
            "t": [round(r["t"], 3) for r in sub],
            "z_mm": [round(r["z_cg"] * 1000.0, 2) for r in sub],
            "pitch_deg": [round(math.degrees(r["pitch"]), 3) for r in sub],
            "eta_mid_mm": [round(r["eta_mid"] * 1000.0, 2) for r in sub],
            "fx_N": [round(r["fx"], 2) for r in sub],
        },
    }
    return out


def analyze_6dof_wave_run(
    rows,
    omega_e,
    k_wave,
    w_amp_nom,
    B_h,
    r_calm_fx,
    r_calm_fy=0.0,
    position_limit_hits=None,
    acc_filter_gamma=None,
    label="",
    settle_tol=DEFAULT_SETTLE_TOL,
    min_periods=DEFAULT_SETTLE_MIN_PERIODS,
    consec_diffs=DEFAULT_SETTLE_CONSEC_DIFFS,
    max_sim_time_s=None,
):
    t, mask, a_ref, _, denom_aw, base = _prepare_wave_analysis(
        rows, omega_e, k_wave, w_amp_nom, B_h, DOF_6DOF_ALL, 0.55, "6-DOF Linear RAO INVALID",
        position_limit_hits=position_limit_hits, acc_filter_gamma=acc_filter_gamma, label=label,
        settle_tol=settle_tol, min_periods=min_periods, consec_diffs=consec_diffs, max_sim_time_s=max_sim_time_s,
    )
    x_mean, x_amp, _ = harmonic_fit(t[mask], np.array([r["x_cg"] for r in rows], dtype=np.float64)[mask], omega_e)
    y_mean, y_amp, _ = harmonic_fit(t[mask], np.array([r["y_cg"] for r in rows], dtype=np.float64)[mask], omega_e)
    z_mean, z_amp, _ = harmonic_fit(t[mask], np.array([r["z_cg"] for r in rows], dtype=np.float64)[mask], omega_e)
    phi_mean, phi_amp, _ = harmonic_fit(t[mask], np.array([r["roll"] for r in rows], dtype=np.float64)[mask], omega_e)
    th_mean, th_amp, _ = harmonic_fit(t[mask], np.array([r["pitch"] for r in rows], dtype=np.float64)[mask], omega_e)
    psi_mean, psi_amp, _ = harmonic_fit(t[mask], np.array([r["yaw"] for r in rows], dtype=np.float64)[mask], omega_e)
    fx_mean = float(np.mean(np.array([r["fx"] for r in rows], dtype=np.float64)[mask]))
    fy_mean = float(np.mean(np.array([r["fy"] for r in rows], dtype=np.float64)[mask]))
    drift_fx_N = fx_mean - r_calm_fx
    drift_fy_N = fy_mean - r_calm_fy
    sub = rows[3::4]
    return {
        **base,
        "surge_amp_mm": round(x_amp * 1000.0, 3),
        "sway_amp_mm": round(y_amp * 1000.0, 3),
        "heave_amp_mm": round(z_amp * 1000.0, 3),
        "roll_amp_deg": round(math.degrees(phi_amp), 4),
        "pitch_amp_deg": round(math.degrees(th_amp), 4),
        "yaw_amp_deg": round(math.degrees(psi_amp), 4),
        "surge_rao": round(x_amp / a_ref, 4),
        "sway_rao": round(y_amp / a_ref, 4),
        "heave_rao": round(z_amp / a_ref, 4),
        "roll_rao": round(phi_amp / (k_wave * a_ref), 4),
        "pitch_rao": round(th_amp / (k_wave * a_ref), 4),
        "yaw_rao": round(psi_amp / (k_wave * a_ref), 4),
        "mean_drift_fx_N": round(drift_fx_N, 3),
        "mean_drift_fy_N": round(drift_fy_N, 3),
        "sigma_drift_x": round(drift_fx_N / denom_aw, 4),
        "sigma_drift_y": round(drift_fy_N / denom_aw, 4),
        "mean_offset_mm": [round(x_mean * 1000.0, 2), round(y_mean * 1000.0, 2), round(z_mean * 1000.0, 2)],
        "mean_attitude_deg": [
            round(math.degrees(phi_mean), 3),
            round(math.degrees(th_mean), 3),
            round(math.degrees(psi_mean), 3),
        ],
        "trace_50hz": {
            "t": [round(r["t"], 3) for r in sub],
            "x_mm": [round(r["x_cg"] * 1000.0, 2) for r in sub],
            "y_mm": [round(r["y_cg"] * 1000.0, 2) for r in sub],
            "z_mm": [round(r["z_cg"] * 1000.0, 2) for r in sub],
            "roll_deg": [round(math.degrees(r["roll"]), 3) for r in sub],
            "pitch_deg": [round(math.degrees(r["pitch"]), 3) for r in sub],
            "yaw_deg": [round(math.degrees(r["yaw"]), 3) for r in sub],
            "eta_mid_mm": [round(r["eta_mid"] * 1000.0, 2) for r in sub],
            "fx_N": [round(r["fx"], 2) for r in sub],
            "fy_N": [round(r["fy"], 2) for r in sub],
        },
    }


def analyze_roll_decay(rows, free_step, hyd, position_limit_hits=None, acc_filter_gamma=None, label=""):
    t = np.array([r["t"] for r in rows], dtype=np.float64)
    phi_deg = np.array([math.degrees(r["roll"]) for r in rows], dtype=np.float64)
    wx = np.array([r["wx"] for r in rows], dtype=np.float64)

    rel_idx = max(0, free_step - 1)
    extrema = [(float(t[rel_idx]), float(phi_deg[rel_idx]))]
    for i in range(rel_idx + 10, len(rows) - 2):
        # Zero-crossing of roll angular velocity wx -> roll extremum!
        if (wx[i - 1] <= 0.0 and wx[i] > 0.0) or (wx[i - 1] >= 0.0 and wx[i] < 0.0):
            if (t[i] - extrema[-1][0]) >= 0.35 and abs(phi_deg[i]) >= 0.25:
                # Local extremum in a +-3 step window:
                lo = max(rel_idx, i - 3)
                hi = min(len(rows), i + 4)
                seg = phi_deg[lo:hi]
                k_loc = int(np.argmax(np.abs(seg))) + lo
                if (extrema[-1][1] * phi_deg[k_loc]) < 0.0:
                    extrema.append((float(t[k_loc]), float(phi_deg[k_loc])))

    if len(extrema) >= 3:
        half_periods = [extrema[m + 1][0] - extrema[m][0] for m in range(len(extrema) - 1)]
        t_d = 2.0 * float(np.mean(half_periods))
        idx_arr = np.arange(len(extrema), dtype=np.float64)
        ln_amp = np.log(np.maximum(1e-4, np.abs([e[1] for e in extrema])))
        slope, _ = np.polyfit(idx_arr, ln_amp, 1)
        delta_half = max(0.0, float(-slope))
        zeta = delta_half / math.sqrt(math.pi * math.pi + delta_half * delta_half)
        om_d = 2.0 * math.pi / t_d
        om_n = om_d / math.sqrt(max(1.0 - zeta * zeta, 1e-4))
        t_n = 2.0 * math.pi / om_n
    else:
        t_d = t_n = hyd["period_n_roll_est_s"]
        om_n = hyd["omega_n_roll_est_rad_s"]
        zeta = 0.0

    hits = (
        dict(position_limit_hits)
        if position_limit_hits is not None
        else {"x": 0, "y": 0, "z": 0, "roll": 0, "pitch": 0, "yaw": 0, "wall": 0, "total": 0}
    )
    hits.setdefault("total", sum(int(hits.get(k, 0)) for k in ("x", "y", "z", "roll", "pitch", "yaw", "wall")))
    decay_valid = int(hits["total"]) == 0
    if not decay_valid:
        tag_str = f"[{label}] " if label else ""
        print(
            f"WARNING {tag_str}Roll decay INVALID: position/attitude limit or tank wall hit {hits['total']} times ({hits})",
            file=sys.stderr,
        )

    sub = rows[3::4]
    out = {
        "initial_roll_deg": round(float(phi_deg[rel_idx]), 3),
        "release_time_s": round(float(t[rel_idx]), 3),
        "extrema_t_s": [round(e[0], 3) for e in extrema],
        "extrema_roll_deg": [round(e[1], 3) for e in extrema],
        "damped_period_Td_s": round(t_d, 4),
        "natural_period_Tn_s": round(t_n, 4),
        "natural_omega_n_rad_s": round(om_n, 4),
        "analytical_Tn_est_s": round(hyd["period_n_roll_est_s"], 4),
        "analytical_GM_T_m": round(hyd["GM_T_m"], 4),
        "damping_ratio_zeta": round(zeta, 4),
        "position_limit_hits": hits,
        "decay_valid": decay_valid,
        "trace_50hz": {
            "t": [round(r["t"], 3) for r in sub],
            "roll_deg": [round(math.degrees(r["roll"]), 3) for r in sub],
            "z_mm": [round(r["z_cg"] * 1000.0, 2) for r in sub],
            "mx_Nm": [round(r["mx"], 3) for r in sub],
            "eta_mid_mm": [round(r["eta_mid"] * 1000.0, 2) for r in sub],
        },
    }
    if acc_filter_gamma is not None:
        bias = acc_filter_damping_bias(om_n, DT, acc_filter_gamma)
        out["acc_filter_gamma"] = float(acc_filter_gamma)
        out["acc_filter_damping_bias"] = {
            k: (round(v, 6) if isinstance(v, float) else v) for k, v in bias.items()
        }
        out["damping_ratio_zeta_first_order_lag_est"] = round(zeta - bias["delta_zeta_total"], 4)
        out["damping_ratio_zeta_first_order_lag_note"] = (
            "First-order pure-restoring-force phase-lag estimate only; "
            "omits added-mass acceleration coupling and fluid-response lag."
        )
    return out


def quat_to_euler_zyx_py(qw, qx, qy, qz):
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def extract_2d_slices(bin_path, grid=GRID_HEAD, include_yz=False):
    nx, ny, nz = grid["nx"], grid["ny"], grid["nz"]
    state_floats = CELL_FLOATS * grid["n_cells"]
    raw = np.fromfile(bin_path, dtype=np.float32)
    cells = raw[:state_floats].reshape((nx, ny, nz, CELL_FLOATS))
    tail = raw[state_floats:]
    roll, pitch, yaw = quat_to_euler_zyx_py(
        float(tail[24]), float(tail[25]), float(tail[26]), float(tail[27])
    )

    # 1. Centerplane (x, z) slice averaging iy around y = 0 (fluid domain iz = 1..NZ-2):
    mid_xz = 0.5 * (cells[:, ny // 2 - 1, 1:nz - 1, :] + cells[:, ny // 2, 1:nz - 1, :])
    alpha_xz = np.round(mid_xz[:, :, 0], 2).tolist()
    chi_xz = np.round(mid_xz[:, :, 4], 2).tolist()
    speed_xz = np.round(np.sqrt(mid_xz[:, :, 8] ** 2 + mid_xz[:, :, 9] ** 2 + mid_xz[:, :, 10] ** 2), 2).tolist()

    # 2. 2D Free-surface elevation eta(x, y) in mm + waterline chi(x, y):
    alpha_col = np.sum(cells[:, :, 1:nz - 1, 0], axis=2) * DX - WATER_DEPTH_H
    chi_wl = np.max(cells[:, :, 10:14, 4], axis=2)
    eta_mm_xy = np.round(alpha_col * 1000.0, 1).tolist()
    chi_xy = np.round(chi_wl, 2).tolist()

    out = {
        "pose_final": {
            "x_cg_mm": round(float(tail[21]) * 1000.0, 2),
            "y_cg_mm": round(float(tail[22]) * 1000.0, 2),
            "z_cg_mm": round(float(tail[23]) * 1000.0, 2),
            "roll_deg": round(math.degrees(roll), 3),
            "pitch_deg": round(math.degrees(pitch), 3),
            "yaw_deg": round(math.degrees(yaw), 3),
        },
        "midplane_xz": {
            "nx": nx,
            "nz_fluid": nz - 2,
            "x_min_m": grid["x_min_cell"],
            "z_min_m": Z_MIN_CELL + DX,
            "dx_m": DX,
            "alpha": alpha_xz,
            "chi": chi_xz,
            "speed_mps": speed_xz,
        },
        "free_surface_xy": {
            "nx": nx,
            "ny": ny,
            "x_min_m": grid["x_min_cell"],
            "y_min_m": grid["y_min_cell"],
            "dx_m": DX,
            "eta_mm": eta_mm_xy,
            "hull_chi": chi_xy,
        },
    }
    if include_yz:
        # 3. Transverse midship cross-section (y, z) slice around x = 0 showing heeled 6-DOF roll & radiated beam waves:
        ix0 = int(round((0.0 - grid["x_min_cell"]) / DX))
        ix0 = max(1, min(nx - 2, ix0))
        mid_yz = 0.5 * (cells[ix0 - 1, :, 1:nz - 1, :] + cells[ix0, :, 1:nz - 1, :])
        out["midship_yz"] = {
            "ny": ny,
            "nz_fluid": nz - 2,
            "y_min_m": grid["y_min_cell"],
            "z_min_m": Z_MIN_CELL + DX,
            "dx_m": DX,
            "alpha": np.round(mid_yz[:, :, 0], 2).tolist(),
            "chi": np.round(mid_yz[:, :, 4], 2).tolist(),
            "speed_mps": np.round(np.sqrt(mid_yz[:, :, 8] ** 2 + mid_yz[:, :, 9] ** 2 + mid_yz[:, :, 10] ** 2), 2).tolist(),
        }
    return out


def eval_calm_hydrostatic_tare_6dof(sk6_bench_c, B_h, chine, u_inf=U_INF, grid=GRID_HEAD, bc_mode="channel_head"):
    """Evaluate calm-water cut-cell hydrostatic forces & moments (including roll tare `mx_tare_Nm`)."""
    build_dir = get_build_dir()
    tmp_in = os.path.join(build_dir, "tare_in.bin")
    tmp_out = os.path.join(build_dir, "tare_out.bin")
    build_initial_tank_buffer(
        tmp_in, w_amp=0.0, w_kx=2.0, w_ky=0.0, w_om0=4.4, u_inf=u_inf,
        B_h=B_h, chine=chine, eps_sdf=EPS_SDF,
        grid=grid, bc_mode=bc_mode,
    )
    subprocess.run([sk6_bench_c, tmp_in, tmp_out, "1"], check=True, capture_output=True)
    vals = struct.unpack("<8f", open(tmp_out, "rb").read())
    os.remove(tmp_in)
    os.remove(tmp_out)
    # vals = (water_vol, mix_ke, fx, fy, fz, mx, my, mz)
    return {
        "fx_calm_N": float(vals[2]),
        "fy_calm_N": float(vals[3]),
        "fz_tare_N": float(vals[4]),
        "mx_tare_Nm": float(vals[5]),
        "my_tare_Nm": float(vals[6]),
        "mz_calm_Nm": float(vals[7]),
    }


def eval_calm_hydrostatic_tare(sk6_bench_c, B_h, chine, u_inf=U_INF, grid=GRID_HEAD, bc_mode="channel_head"):
    tares = eval_calm_hydrostatic_tare_6dof(sk6_bench_c, B_h, chine, u_inf=u_inf, grid=grid, bc_mode=bc_mode)
    return tares["fz_tare_N"], tares["my_tare_Nm"]


def parse_perf_line(stdout):
    parse_fault_bits(stdout, "seakeeping_fsi")
    out = {}
    for tok in stdout.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = float(v) if ("." in v) else int(v, 0)
    return out


# =============================================================================
# 5. Full 6-DOF C99 vs. Metal Parity & Complete 2-DOF + 6-DOF Seakeeping Campaign
# =============================================================================

def run_c_smoke_or_parity(
    basin_bins,
    run_metal=False,
    max_vol_drift=0.05,
    acc_filter_gamma=None,
    use_explicit_weight=False,
):
    """
    Runs 10 steps (260 3D kernel dispatches) of fully unlocked 6-DOF (`dof_mask = 63`)
    bow-quartering oblique waves (beta = 135 deg, Fr = 0.20) on the 163,840-cell 6-DOF basin,
    comparing C99 `-O3` vs. Apple Metal GPU across all 2,129,920 state floats + all 6 rigid-body DOFs.
    """
    grid = basin_bins["grid"]
    n_cells = grid["n_cells"]
    state_floats = CELL_FLOATS * n_cells
    gamma_6dof = (
        validate_acc_filter_gamma(acc_filter_gamma)
        if acc_filter_gamma is not None
        else DEFAULT_ACC_FILTER_GAMMA_6DOF
    )
    hyd = exact_hull_hydrostatics(L_HULL, B_WIGLEY, T_DRAFT, 0.0)
    calm_tares = eval_calm_hydrostatic_tare_6dof(
        basin_bins["sk6_bench_c"], B_WIGLEY, 0.0, u_inf=U_INF, grid=grid, bc_mode="basin_stokes_4wall"
    )
    eq = resolve_gravity_tares(hyd, calm_tares, use_explicit_weight=use_explicit_weight)
    stf6 = stf_6dof_oblique_rao(1.25, beta_deg=135.0, B_h=B_WIGLEY, chine=0.0, u0=U_INF)

    build_dir = get_build_dir()
    in_bin = os.path.join(build_dir, "parity6_in.bin")
    out_c = os.path.join(build_dir, "parity6_out_c.bin")
    tr_c = os.path.join(build_dir, "parity6_trace_c.csv")
    build_initial_tank_buffer(
        in_bin,
        w_amp=WAVE_AMP_6DOF,
        w_kx=stf6["kx_rad_per_m"],
        w_ky=stf6["ky_rad_per_m"],
        w_om0=stf6["omega0_rad_s"],
        u_inf=U_INF,
        B_h=B_WIGLEY,
        chine=0.0,
        grid=grid,
        bc_mode="basin_stokes_4wall",
    )

    steps_p = 10
    args_common = [
        str(steps_p),
        str(DOF_6DOF_ALL),
        f"{hyd['mass_kg']:.6f}",
        f"{hyd['I44_kgm2']:.6f}",
        f"{hyd['I55_kgm2']:.6f}",
        f"{hyd['I66_kgm2']:.6f}",
        f"{stf6['omega_e_rad_s']:.6f}",
        f"{OMEGA_MOOR_6DOF:.6f}",
        f"{gamma_6dof:.6f}",
        "0.0",
        f"{eq['fz_tare_N']:.6f}",
        f"{eq['my_tare_Nm']:.6f}",
        "0",
        "0",
    ]
    mx_tare_arg = f"{eq['mx_tare_Nm']:.6f}"
    res_c = subprocess.run(
        [basin_bins["fsi_c"], in_bin, out_c, *args_common, tr_c, mx_tare_arg],
        check=True, capture_output=True, text=True,
    )
    perf_c = parse_perf_line(res_c.stdout)
    rows_c = read_trace_csv(tr_c)
    rc = rows_c[-1]
    in_cells = np.fromfile(in_bin, dtype=np.float32)[:state_floats].reshape((n_cells, CELL_FLOATS))
    fl_in = ((in_cells[:, 2] > -1.125) & (in_cells[:, 3] > -0.45 * DX)).astype(np.float64)
    vol0 = float(np.sum(fl_in * np.maximum(1.0 - in_cells[:, 4], 0.10) * in_cells[:, 0]) * (DX ** 3))
    check_volume_drift(vol0, rc["water_vol"], max_vol_drift, "seakeeping_parity_c99")
    print(
        f"  C99 10-step 6-DOF oblique FSI: {res_c.stdout.strip()} | "
        f"pos(10)=({rc['x_cg']*1e3:.3f}, {rc['y_cg']*1e3:.3f}, {rc['z_cg']*1e3:.3f}) mm, "
        f"att(10)=({math.degrees(rc['roll']):.4f}, {math.degrees(rc['pitch']):.4f}, {math.degrees(rc['yaw']):.4f}) deg"
    )

    if not run_metal:
        return {
            "c99_10step_6dof": perf_c,
            "acc_filter_gamma": gamma_6dof,
            "equilibrium_accounting": eq,
            "position_limit_hits": extract_position_limit_hits(perf_c),
        }

    out_m = os.path.join(build_dir, "parity6_out_m.bin")
    tr_m = os.path.join(build_dir, "parity6_trace_m.csv")
    res_m = subprocess.run(
        [basin_bins["fsi_metal"], basin_bins["pipe_metal_shader"], in_bin, out_m, *args_common, tr_m, mx_tare_arg],
        check=True, capture_output=True, text=True,
    )
    perf_m = parse_perf_line(res_m.stdout)
    arr_c = np.fromfile(out_c, dtype=np.float32)[:state_floats].reshape((n_cells, CELL_FLOATS))
    arr_m = np.fromfile(out_m, dtype=np.float32)[:state_floats].reshape((n_cells, CELL_FLOATS))
    diff_kin = np.abs(arr_c[:, :11] - arr_m[:, :11])
    diff_p = np.abs(arr_c[:, 11] - arr_m[:, 11])
    max_abs_kin = float(np.max(diff_kin))
    mean_abs_kin = float(np.mean(diff_kin))
    max_abs_prgh_pa = float(np.max(diff_p))
    mean_abs_prgh_pa = float(np.mean(diff_p))
    rows_m = read_trace_csv(tr_m)
    rm = rows_m[-1]
    dx_mm = abs(rc["x_cg"] - rm["x_cg"]) * 1000.0
    dy_mm = abs(rc["y_cg"] - rm["y_cg"]) * 1000.0
    dz_mm = abs(rc["z_cg"] - rm["z_cg"]) * 1000.0
    droll_deg = abs(math.degrees(rc["roll"] - rm["roll"]))
    dpitch_deg = abs(math.degrees(rc["pitch"] - rm["pitch"]))
    dyaw_deg = abs(math.degrees(rc["yaw"] - rm["yaw"]))
    print(f"  Metal 10-step 6-DOF oblique FSI: {res_m.stdout.strip()}")
    print(
        f"  10-step (260-dispatch) 6-DOF C99 vs Metal Parity: "
        f"max|alpha,chi,u|={max_abs_kin:.3e}, max|p_rgh|={max_abs_prgh_pa:.3e} Pa, "
        f"max|dpos|={max(dx_mm, dy_mm, dz_mm):.4e} mm, max|datt|={max(droll_deg, dpitch_deg, dyaw_deg):.4e} deg"
    )
    if not np.all(np.isfinite(arr_m)):
        raise RuntimeError("Non-finite float in Metal output!")
    check_volume_drift(vol0, rm["water_vol"], max_vol_drift, "seakeeping_parity_metal")
    if not (max_abs_kin < 1e-4 and max_abs_prgh_pa < 0.15):
        raise RuntimeError(f"C99 vs Metal parity exceeded tolerance: {max_abs_kin}, {max_abs_prgh_pa}")
    return {
        "grid_cells": n_cells,
        "state_floats": state_floats,
        "dof_mask": DOF_6DOF_ALL,
        "beta_deg": 135.0,
        "steps": steps_p,
        "dispatches": steps_p * DISPATCHES_PER_STEP,
        "acc_filter_gamma": gamma_6dof,
        "equilibrium_accounting": eq,
        "position_limit_hits": extract_position_limit_hits(perf_m),
        "max_abs_alpha_chi_vel": max_abs_kin,
        "mean_abs_alpha_chi_vel": mean_abs_kin,
        "max_abs_prgh_pa": max_abs_prgh_pa,
        "mean_abs_prgh_pa": mean_abs_prgh_pa,
        "surge_diff_mm": dx_mm,
        "sway_diff_mm": dy_mm,
        "heave_diff_mm": dz_mm,
        "roll_diff_deg": droll_deg,
        "pitch_diff_deg": dpitch_deg,
        "yaw_diff_deg": dyaw_deg,
        "c99_perf": perf_c,
        "metal_perf": perf_m,
        "gpu_speedup_vs_1core_c99": round(perf_c["ms_per_step"] / perf_m["ms_per_step"], 2),
    }


def run_full_gpu_campaign(
    all_bins,
    cutcell_bench,
    max_vol_drift=0.05,
    acc_filter_gamma=None,
    use_explicit_weight=False,
    settle_tol=DEFAULT_SETTLE_TOL,
    max_sim_time_2dof=DEFAULT_MAX_SIM_TIME_2DOF_S,
    max_sim_time_6dof=DEFAULT_MAX_SIM_TIME_6DOF_S,
):
    basin_bins = all_bins["basin"]
    gamma_2dof = (
        validate_acc_filter_gamma(acc_filter_gamma)
        if acc_filter_gamma is not None
        else DEFAULT_ACC_FILTER_GAMMA_2DOF
    )
    gamma_6dof = (
        validate_acc_filter_gamma(acc_filter_gamma)
        if acc_filter_gamma is not None
        else DEFAULT_ACC_FILTER_GAMMA_6DOF
    )
    settle_tol = validate_settle_tol(settle_tol)

    print("\n=== Running 10-Step Full 6-DOF Oblique-Wave (beta = 135 deg) C99 vs. Apple Metal GPU Parity ===")
    parity = run_c_smoke_or_parity(
        basin_bins,
        run_metal=True,
        max_vol_drift=max_vol_drift,
        acc_filter_gamma=gamma_6dof,
        use_explicit_weight=use_explicit_weight,
    )
    vol_violations = []
    clamp_violations = []
    settling_violations = []

    hyd_wig = exact_hull_hydrostatics(L_HULL, B_WIGLEY, T_DRAFT, 0.0)
    hyd_ch = exact_hull_hydrostatics(L_HULL, B_CHINE_EQ, T_DRAFT, 0.75)

    def execute_gpu_case(
        bins_obj,
        tag,
        steps,
        dof_mask,
        w_amp,
        w_kx,
        w_ky,
        w_om0,
        ome,
        u_inf,
        B_h,
        chine,
        hyd,
        fz_tare,
        my_tare,
        fx_tare=0.0,
        mx_tare=0.0,
        omega_moor=0.0,
        k_munk=0.0,
        gamma_relax=gamma_2dof,
        roll_init_deg=0.0,
        ramp_steps=0,
        free_step=25,
        bc_mode="basin_stokes_4wall",
        settle_cfg=None,
    ):
        grid = bins_obj["grid"]
        n_cells = grid["n_cells"]
        state_floats = CELL_FLOATS * n_cells
        build_dir = get_build_dir()
        in_p = os.path.join(build_dir, f"{tag}_in.bin")
        out_p = os.path.join(build_dir, f"{tag}_out.bin")
        tr_p = os.path.join(build_dir, f"{tag}_trace.csv")
        build_initial_tank_buffer(
            in_p,
            w_amp=w_amp,
            w_kx=w_kx,
            w_ky=w_ky,
            w_om0=w_om0,
            u_inf=u_inf,
            B_h=B_h,
            chine=chine,
            roll=math.radians(roll_init_deg),
            grid=grid,
            bc_mode=bc_mode,
        )
        cmd = [
            bins_obj["fsi_metal"],
            bins_obj["pipe_metal_shader"],
            in_p,
            out_p,
            str(steps),
            str(dof_mask),
            f"{hyd['mass_kg']:.6f}",
            f"{hyd['I44_kgm2']:.6f}",
            f"{hyd['I55_kgm2']:.6f}",
            f"{hyd['I66_kgm2']:.6f}",
            f"{ome:.6f}",
            f"{omega_moor:.6f}",
            f"{gamma_relax:.6f}",
            f"{fx_tare:.6f}",
            f"{fz_tare:.6f}",
            f"{my_tare:.6f}",
            str(ramp_steps),
            str(free_step),
            tr_p,
            f"{mx_tare:.6f}",
        ]
        if settle_cfg is not None:
            cmd.extend([
                f"{settle_cfg['tol']:.6f}",
                f"{settle_cfg['k_wave']:.6f}",
                str(int(settle_cfg.get("min_periods", DEFAULT_SETTLE_MIN_PERIODS))),
                str(int(settle_cfg.get("consec_diffs", DEFAULT_SETTLE_CONSEC_DIFFS))),
                f"{k_munk:.6f}",
            ])
        elif k_munk > 0.0:
            cmd.extend([
                "0.000000",
                "1.000000",
                str(DEFAULT_SETTLE_MIN_PERIODS),
                str(DEFAULT_SETTLE_CONSEC_DIFFS),
                f"{k_munk:.6f}",
            ])
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if res.stderr.strip():
            print(res.stderr.strip(), file=sys.stderr)
        perf = parse_perf_line(res.stdout)
        hits = extract_position_limit_hits(perf)
        if hits["total"] > 0:
            clamp_violations.append(f"seakeeping/{tag}: position_limit_hits={hits}")
        rows = read_trace_csv(tr_p)
        raw_in = np.fromfile(in_p, dtype=np.float32)[:state_floats].reshape((n_cells, CELL_FLOATS))
        fl_in = ((raw_in[:, 2] > -1.125) & (raw_in[:, 3] > -0.45 * DX)).astype(np.float64)
        vol0 = float(np.sum(fl_in * np.maximum(1.0 - raw_in[:, 4], 0.10) * raw_in[:, 0], dtype=np.float64) * (DX ** 3))
        max_drift_row = max(rows, key=lambda r: abs(r["water_vol"] - vol0))
        _, v_err = eval_volume_drift(vol0, max_drift_row["water_vol"], max_vol_drift, f"seakeeping/{tag} step={int(max_drift_row['step'])}")
        if v_err is not None:
            vol_violations.append(v_err)
        raw = np.fromfile(out_p, dtype=np.float32)[:state_floats].reshape((n_cells, CELL_FLOATS))
        alpha_min = float(np.min(raw[:, 0]))
        alpha_max = float(np.max(raw[:, 0]))
        if not np.all(np.isfinite(raw)):
            raise RuntimeError(f"NaN/Inf in {tag}")
        return perf, rows, out_p, (alpha_min, alpha_max)

    # =========================================================================
    # Part A. Locked-2-DOF (`dof_mask = 20`) Head-Wave Campaign on Wide 4-Wall Basin (`128 x 64 x 20`)
    # Uses the 3.20 m-wide 4-wall absorbing Stokes basin (`basin_stokes_4wall`) rather than the
    # 1.60 m unabsorbed `head102k` channel, whose n=1 symmetric transverse mode (6.13 rad/s at
    # h = 0.55 m) sits right beside lambda/L = 1.0 (omega_e = 6.37 rad/s) and trapped radiated waves
    # in resonance. At W = 3.20 m (h = 0.55 m), the first symmetric finite-depth mode is 3.91 rad/s,
    # while the second symmetric mode (k_y = 4*pi/3.20 = 2*pi/1.60) still sits at 6.13 rad/s; the
    # wider tank couples far more weakly to it (~0.78-0.80 without side absorbers), making the
    # 4-wall side absorbers essential (do not remove them).
    # Note: the calm-water drag tare below is a fixed 3.5 s run and is NOT gated for mean-force
    # convergence (mean drag continues to creep by ~1-2 N over 20 s), so added resistance and mean
    # drift forces are explicitly marked `mean_forces_settled = False` in the JSON.
    # =========================================================================
    eq_b_wig_u = resolve_gravity_tares(
        hyd_wig,
        eval_calm_hydrostatic_tare_6dof(
            basin_bins["sk6_bench_c"], B_WIGLEY, 0.0, u_inf=U_INF, grid=GRID_BASIN, bc_mode="basin_stokes_4wall"
        ),
        use_explicit_weight=use_explicit_weight,
    )
    print("\n=== [Part A] Locked-2-DOF Calm-Water Free-Heave/Pitch Towing Tare (Fr = 0.20, 2400 steps = 12.00 s, 128x64x20 Basin) ===")
    perf_calm, rows_calm, _, _ = execute_gpu_case(
        basin_bins, "calm_wigley4", 2400, DOF_2DOF_HEAVE_PITCH,
        0.0, 1.6755, 0.0, 4.02, 5.84, U_INF, B_WIGLEY, 0.0, hyd_wig,
        eq_b_wig_u["fz_tare_N"], eq_b_wig_u["my_tare_Nm"], mx_tare=eq_b_wig_u["mx_tare_Nm"],
        gamma_relax=gamma_2dof, bc_mode="basin_stokes_4wall",
    )
    tail_calm = rows_calm[-800:]  # settled 8.0-12.0 s window (4.0 s mean)
    r_calm_fx = float(np.mean([r["fx"] for r in tail_calm]))
    r_calm_fy = float(np.mean([r["fy"] for r in tail_calm]))
    sink_calm_mm = float(np.mean([r["z_cg"] * 1000.0 for r in tail_calm]))
    trim_calm_deg = float(np.mean([math.degrees(r["pitch"]) for r in tail_calm]))
    calm_1s_means = [
        round(float(np.mean([r["fx"] for r in rows_calm[s * 200:(s + 1) * 200]])), 3)
        for s in range(len(rows_calm) // 200)
    ]
    calm_last4 = calm_1s_means[-4:] if len(calm_1s_means) >= 4 else calm_1s_means
    calm_span_rel = (
        (max(calm_last4) - min(calm_last4)) / max(abs(r_calm_fx), 1e-6)
        if len(calm_last4) >= 4
        else float("inf")
    )
    calm_settled = bool(len(calm_last4) >= 4 and calm_span_rel <= settle_tol)
    print(
        f"  Calm-water Fr=0.20 (basin164k, 8-12 s mean): R_calm_fx = {r_calm_fx:.3f} N, R_calm_fy = {r_calm_fy:+.4f} N, "
        f"squat = {sink_calm_mm:.2f} mm, trim = {trim_calm_deg:.3f} deg, settled={calm_settled} (last4_span={calm_span_rel:.2%}) "
        f"({perf_calm['gpu_ms']:.1f} ms GPU, {perf_calm['ms_per_step']:.2f} ms/step)"
    )
    print(f"  Calm-water 1-s Fx means (1..12 s): {calm_1s_means}")

    wavelength_ratios = [0.75, 1.00, 1.25, 1.50, 2.00]
    wave_cases = []
    featured_slices = {}
    head_gpu_ms = perf_calm["gpu_ms"]
    head_steps = int(perf_calm["steps"])
    max_steps_2dof = int(round(max_sim_time_2dof / DT))
    max_steps_6dof = int(round(max_sim_time_6dof / DT))

    print(
        f"\n=== [Part A] Wigley Hull IV Locked-2-DOF Head-Wave RAO Sweep (Fr = 0.20, A = 4.0 cm, "
        f"basin164k 4-wall, settle_tol = {settle_tol:.1%}, cap = {max_sim_time_2dof:.1f} s) ==="
    )
    for r_lam in wavelength_ratios:
        stf = stf_strip_theory_rao(r_lam, B_h=B_WIGLEY, chine=0.0)
        tag = f"wigley4_lam_{str(r_lam).replace('.', 'p')}"
        perf, rows, out_p, ab = execute_gpu_case(
            basin_bins, tag, max_steps_2dof, DOF_2DOF_HEAVE_PITCH,
            WAVE_AMP, stf["k_rad_per_m"], 0.0, stf["omega0_rad_s"], stf["omega_e_rad_s"],
            U_INF, B_WIGLEY, 0.0, hyd_wig,
            eq_b_wig_u["fz_tare_N"], eq_b_wig_u["my_tare_Nm"], mx_tare=eq_b_wig_u["mx_tare_Nm"],
            gamma_relax=gamma_2dof, bc_mode="basin_stokes_4wall",
            settle_cfg={
                "tol": settle_tol,
                "k_wave": stf["k_rad_per_m"],
                "min_periods": DEFAULT_SETTLE_MIN_PERIODS,
                "consec_diffs": DEFAULT_SETTLE_CONSEC_DIFFS,
            },
        )
        steps_run = int(perf["steps"])
        hits = extract_position_limit_hits(perf)
        metrics = analyze_wave_run(
            rows, stf["omega_e_rad_s"], stf["k_rad_per_m"], WAVE_AMP, B_WIGLEY, r_calm_fx,
            position_limit_hits=hits, acc_filter_gamma=gamma_2dof, label=tag,
            settle_tol=settle_tol, min_periods=DEFAULT_SETTLE_MIN_PERIODS,
            consec_diffs=DEFAULT_SETTLE_CONSEC_DIFFS, max_sim_time_s=max_sim_time_2dof,
        )
        if not metrics["settled"]:
            settling_violations.append(
                f"seakeeping/{tag}: unsettled after {metrics['settling']['periods_completed']} periods "
                f"({metrics['settling']['sim_time_s']:.2f} s, cap {max_sim_time_2dof:.1f} s, "
                f"max_rel_change={metrics['settling']['max_recent_rel_change']}, "
                f"max_span_rel={metrics['settling']['max_recent_span_rel']})"
            )
        head_gpu_ms += perf["gpu_ms"]
        head_steps += steps_run

        print(
            f"  lam/L={r_lam:4.2f} ({steps_run} steps = {steps_run*DT:.2f}s, {metrics['settling']['periods_completed']}T, "
            f"{perf['gpu_ms']:6.1f} ms GPU, {perf['ms_per_step']:.2f} ms/step): "
            f"Heave RAO = {metrics['heave_rao_probe']:.3f} (STF {stf['heave_rao']:.3f}) | "
            f"Pitch RAO = {metrics['pitch_rao_probe']:.3f} (STF {stf['pitch_rao']:.3f}) | "
            f"sigma_AW = {metrics['sigma_aw']:.3f} (STF {stf['sigma_aw']:.3f}) | "
            f"settled={metrics['settled']} (d={metrics['settling']['max_recent_rel_change']}) "
            f"clamp_hits={hits['total']} rao_valid={metrics['rao_valid']}"
        )
        if r_lam in (1.00, 1.25, 1.50):
            featured_slices[f"wigley_{r_lam:.2f}"] = extract_2d_slices(out_p, grid=GRID_BASIN)

        wave_cases.append({
            "lambda_over_L": r_lam,
            "grid_tag": GRID_BASIN["tag"],
            "bc_mode": "basin_stokes_4wall",
            "steps": steps_run,
            "max_steps": max_steps_2dof,
            "sim_time_s": round(steps_run * DT, 2),
            "acc_filter_gamma": gamma_2dof,
            "position_limit_hits": hits,
            "settled": metrics["settled"],
            "settling": metrics["settling"],
            "rao_valid": metrics["rao_valid"],
            "perf": perf,
            "alpha_bounds": [round(ab[0], 6), round(ab[1], 6)],
            "strip_theory_ref": stf,
            "vof_cfd": metrics,
        })

    eq_b_ch_u = resolve_gravity_tares(
        hyd_ch,
        eval_calm_hydrostatic_tare_6dof(
            basin_bins["sk6_bench_c"], B_CHINE_EQ, 0.75, u_inf=U_INF, grid=GRID_BASIN, bc_mode="basin_stokes_4wall"
        ),
        use_explicit_weight=use_explicit_weight,
    )
    print(f"\n=== [Part A] Equal-Displacement Flared Hard-Chine V-Hull Head Waves (chine=0.75, B={B_CHINE_EQ:.4f} m, basin164k) ===")
    perf_ch_calm, rows_ch_calm, _, _ = execute_gpu_case(
        basin_bins, "calm_chine", 2400, DOF_2DOF_HEAVE_PITCH,
        0.0, 1.6755, 0.0, 4.02, 5.84, U_INF, B_CHINE_EQ, 0.75, hyd_ch,
        eq_b_ch_u["fz_tare_N"], eq_b_ch_u["my_tare_Nm"], mx_tare=eq_b_ch_u["mx_tare_Nm"],
        gamma_relax=gamma_2dof, bc_mode="basin_stokes_4wall",
    )
    r_calm_ch = float(np.mean([r["fx"] for r in rows_ch_calm[-800:]]))
    stf_ch = stf_strip_theory_rao(1.25, B_h=B_CHINE_EQ, chine=0.75)
    perf_ch, rows_ch, out_ch, _ = execute_gpu_case(
        basin_bins, "chine_lam_1p25", max_steps_2dof, DOF_2DOF_HEAVE_PITCH,
        WAVE_AMP, stf_ch["k_rad_per_m"], 0.0, stf_ch["omega0_rad_s"], stf_ch["omega_e_rad_s"],
        U_INF, B_CHINE_EQ, 0.75, hyd_ch,
        eq_b_ch_u["fz_tare_N"], eq_b_ch_u["my_tare_Nm"], mx_tare=eq_b_ch_u["mx_tare_Nm"],
        gamma_relax=gamma_2dof, bc_mode="basin_stokes_4wall",
        settle_cfg={
            "tol": settle_tol,
            "k_wave": stf_ch["k_rad_per_m"],
            "min_periods": DEFAULT_SETTLE_MIN_PERIODS,
            "consec_diffs": DEFAULT_SETTLE_CONSEC_DIFFS,
        },
    )
    steps_ch = int(perf_ch["steps"])
    hits_ch = extract_position_limit_hits(perf_ch)
    metrics_ch = analyze_wave_run(
        rows_ch, stf_ch["omega_e_rad_s"], stf_ch["k_rad_per_m"], WAVE_AMP, B_CHINE_EQ, r_calm_ch,
        position_limit_hits=hits_ch, acc_filter_gamma=gamma_2dof, label="chine_lam_1p25",
        settle_tol=settle_tol, min_periods=DEFAULT_SETTLE_MIN_PERIODS,
        consec_diffs=DEFAULT_SETTLE_CONSEC_DIFFS, max_sim_time_s=max_sim_time_2dof,
    )
    if not metrics_ch["settled"]:
        settling_violations.append(
            f"seakeeping/chine_lam_1p25: unsettled after {metrics_ch['settling']['periods_completed']} periods "
            f"({metrics_ch['settling']['sim_time_s']:.2f} s, cap {max_sim_time_2dof:.1f} s)"
        )
    featured_slices["chine_1.25"] = extract_2d_slices(out_ch, grid=GRID_BASIN)
    head_gpu_ms += perf_ch_calm["gpu_ms"] + perf_ch["gpu_ms"]
    head_steps += int(perf_ch_calm["steps"]) + steps_ch
    print(
        f"  Flared V-Chine lam/L=1.25 ({steps_ch} steps = {steps_ch*DT:.2f}s, {metrics_ch['settling']['periods_completed']}T, "
        f"{perf_ch['gpu_ms']:.1f} ms GPU): "
        f"Heave RAO = {metrics_ch['heave_rao_probe']:.3f} (STF {stf_ch['heave_rao']:.3f}) | "
        f"Pitch RAO = {metrics_ch['pitch_rao_probe']:.3f} (STF {stf_ch['pitch_rao']:.3f}) | "
        f"sigma_AW = {metrics_ch['sigma_aw']:.3f} (STF {stf_ch['sigma_aw']:.3f}) | "
        f"settled={metrics_ch['settled']} clamp_hits={hits_ch['total']} rao_valid={metrics_ch['rao_valid']}"
    )

    # =========================================================================
    # Part B. 6-DOF Calm-Water Free Roll Decay (`dof_mask = 28`, `128 x 64 x 20` Basin)
    # =========================================================================
    print("\n=== [Part B] 6-DOF Free Roll Decay (phi_0 = 10.0 deg, 4-Wall Beach, 700 steps = 3.50 s on 128x64x20 Basin) ===")
    eq_b_wig0 = resolve_gravity_tares(
        hyd_wig,
        eval_calm_hydrostatic_tare_6dof(
            basin_bins["sk6_bench_c"], B_WIGLEY, 0.0, u_inf=0.0, grid=GRID_BASIN, bc_mode="basin_calm_beach"
        ),
        use_explicit_weight=use_explicit_weight,
    )
    eq_b_ch0 = resolve_gravity_tares(
        hyd_ch,
        eval_calm_hydrostatic_tare_6dof(
            basin_bins["sk6_bench_c"], B_CHINE_EQ, 0.75, u_inf=0.0, grid=GRID_BASIN, bc_mode="basin_calm_beach"
        ),
        use_explicit_weight=use_explicit_weight,
    )

    roll_steps = 700
    roll_free_step = 15
    perf_rd_wig, rows_rd_wig, out_rd_wig, _ = execute_gpu_case(
        basin_bins, "roll_decay_wigley", roll_steps, DOF_ROLL_DECAY,
        0.0, 1.6755, 0.0, 4.02, 4.02, 0.0, B_WIGLEY, 0.0, hyd_wig,
        eq_b_wig0["fz_tare_N"], eq_b_wig0["my_tare_Nm"], mx_tare=eq_b_wig0["mx_tare_Nm"],
        gamma_relax=gamma_2dof, roll_init_deg=10.0, free_step=roll_free_step, bc_mode="basin_calm_beach",
    )
    hits_rd_wig = extract_position_limit_hits(perf_rd_wig)
    rd_wig = analyze_roll_decay(
        rows_rd_wig, roll_free_step, hyd_wig,
        position_limit_hits=hits_rd_wig, acc_filter_gamma=gamma_2dof, label="roll_decay_wigley",
    )
    featured_slices["roll_decay_wigley"] = extract_2d_slices(out_rd_wig, grid=GRID_BASIN, include_yz=True)
    print(
        f"  Wigley IV (chine=0.00, GM_T={hyd_wig['GM_T_m']:.3f} m): "
        f"T_n = {rd_wig['natural_period_Tn_s']:.3f} s (est {hyd_wig['period_n_roll_est_s']:.3f} s), "
        f"damping zeta = {rd_wig['damping_ratio_zeta']:.4f} (gamma={gamma_2dof:.2f}, 1st-order lag est {rd_wig['damping_ratio_zeta_first_order_lag_est']:.4f}), "
        f"extrema = {rd_wig['extrema_roll_deg']} deg ({perf_rd_wig['gpu_ms']:.1f} ms GPU)"
    )

    perf_rd_ch, rows_rd_ch, out_rd_ch, _ = execute_gpu_case(
        basin_bins, "roll_decay_chine", roll_steps, DOF_ROLL_DECAY,
        0.0, 1.6755, 0.0, 4.02, 4.02, 0.0, B_CHINE_EQ, 0.75, hyd_ch,
        eq_b_ch0["fz_tare_N"], eq_b_ch0["my_tare_Nm"], mx_tare=eq_b_ch0["mx_tare_Nm"],
        gamma_relax=gamma_2dof, roll_init_deg=10.0, free_step=roll_free_step, bc_mode="basin_calm_beach",
    )
    hits_rd_ch = extract_position_limit_hits(perf_rd_ch)
    rd_ch = analyze_roll_decay(
        rows_rd_ch, roll_free_step, hyd_ch,
        position_limit_hits=hits_rd_ch, acc_filter_gamma=gamma_2dof, label="roll_decay_chine",
    )
    featured_slices["roll_decay_chine"] = extract_2d_slices(out_rd_ch, grid=GRID_BASIN, include_yz=True)
    print(
        f"  Flared Hard-Chine (chine=0.75, GM_T={hyd_ch['GM_T_m']:.3f} m): "
        f"T_n = {rd_ch['natural_period_Tn_s']:.3f} s (est {hyd_ch['period_n_roll_est_s']:.3f} s), "
        f"damping zeta = {rd_ch['damping_ratio_zeta']:.4f} (gamma={gamma_2dof:.2f}, 1st-order lag est {rd_ch['damping_ratio_zeta_first_order_lag_est']:.4f}), "
        f"extrema = {rd_ch['extrema_roll_deg']} deg ({perf_rd_ch['gpu_ms']:.1f} ms GPU)"
    )

    basin_gpu_ms = perf_rd_wig["gpu_ms"] + perf_rd_ch["gpu_ms"]
    basin_steps = int(perf_rd_wig["steps"]) + int(perf_rd_ch["steps"])

    # =========================================================================
    # Part C. Full 6-DOF (`dof_mask = 63`) Directional Wave Heading Sweep (`128 x 64 x 20` Basin)
    # =========================================================================
    print(
        f"\n=== [Part C] Full 6-DOF Directional Oblique & Beam-Wave Basin Campaign "
        f"(128x64x20 = 163,840 cells, settle_tol = {settle_tol:.1%}, cap = {max_sim_time_6dof:.1f} s) ==="
    )
    r_basin_calm_fx = r_calm_fx
    r_basin_calm_fy = r_calm_fy
    print(f"  Reusing basin calm tare (Fr=0.20): R_calm_fx = {r_basin_calm_fx:.3f} N, R_calm_fy = {r_basin_calm_fy:+.4f} N")

    directional_specs = [
        {
            "key": "wigley_head_180",
            "label": "Wigley IV — Head Waves (beta = 180 deg, Fr = 0.20)",
            "hull": "wigley",
            "B_h": B_WIGLEY,
            "chine": 0.0,
            "hyd": hyd_wig,
            "beta_deg": 180.0,
            "u0": U_INF,
            "eq": eq_b_wig_u,
            "r_calm_fx": r_basin_calm_fx,
            "k_munk": WIGLEY_BASIN_MUNK_NM_PER_RAD,
        },
        {
            "key": "wigley_quartering_135",
            "label": "Wigley IV — Bow-Quartering Oblique Waves (beta = 135 deg, Fr = 0.20)",
            "hull": "wigley",
            "B_h": B_WIGLEY,
            "chine": 0.0,
            "hyd": hyd_wig,
            "beta_deg": 135.0,
            "u0": U_INF,
            "eq": eq_b_wig_u,
            "r_calm_fx": r_basin_calm_fx,
            "k_munk": WIGLEY_BASIN_MUNK_NM_PER_RAD,
        },
        {
            "key": "wigley_beam_90",
            "label": "Wigley IV — Beam Waves (beta = 90 deg, Fr = 0.00)",
            "hull": "wigley",
            "B_h": B_WIGLEY,
            "chine": 0.0,
            "hyd": hyd_wig,
            "beta_deg": 90.0,
            "u0": 0.0,
            "eq": eq_b_wig0,
            "r_calm_fx": 0.0,
            "k_munk": 0.0,
        },
        {
            "key": "chine_beam_90",
            "label": "Flared Hard-Chine V-Hull — Beam Waves (beta = 90 deg, Fr = 0.00)",
            "hull": "chine",
            "B_h": B_CHINE_EQ,
            "chine": 0.75,
            "hyd": hyd_ch,
            "beta_deg": 90.0,
            "u0": 0.0,
            "eq": eq_b_ch0,
            "r_calm_fx": 0.0,
            "k_munk": 0.0,
        },
    ]

    directional_6dof_cases = []
    for sp in directional_specs:
        stf6 = stf_6dof_oblique_rao(
            1.25, beta_deg=sp["beta_deg"], B_h=sp["B_h"], chine=sp["chine"], u0=sp["u0"], omega_moor=OMEGA_MOOR_6DOF
        )
        perf6, rows6, out6, ab6 = execute_gpu_case(
            basin_bins,
            f"6dof_{sp['key']}",
            max_steps_6dof,
            DOF_6DOF_ALL,
            WAVE_AMP_6DOF,
            stf6["kx_rad_per_m"],
            stf6["ky_rad_per_m"],
            stf6["omega0_rad_s"],
            stf6["omega_e_rad_s"],
            sp["u0"],
            sp["B_h"],
            sp["chine"],
            sp["hyd"],
            sp["eq"]["fz_tare_N"],
            sp["eq"]["my_tare_Nm"],
            fx_tare=sp["r_calm_fx"],
            mx_tare=sp["eq"]["mx_tare_Nm"],
            omega_moor=OMEGA_MOOR_6DOF,
            k_munk=sp["k_munk"],
            gamma_relax=gamma_6dof,
            free_step=25,
            bc_mode="basin_stokes_4wall",
            settle_cfg={
                "tol": settle_tol,
                "k_wave": stf6["k_rad_per_m"],
                "min_periods": DEFAULT_SETTLE_MIN_PERIODS,
                "consec_diffs": DEFAULT_SETTLE_CONSEC_DIFFS,
            },
        )
        steps6 = int(perf6["steps"])
        hits6 = extract_position_limit_hits(perf6)
        m6 = analyze_6dof_wave_run(
            rows6, stf6["omega_e_rad_s"], stf6["k_rad_per_m"], WAVE_AMP_6DOF, sp["B_h"], sp["r_calm_fx"],
            position_limit_hits=hits6, acc_filter_gamma=gamma_6dof, label=f"6dof_{sp['key']}",
            settle_tol=settle_tol, min_periods=DEFAULT_SETTLE_MIN_PERIODS,
            consec_diffs=DEFAULT_SETTLE_CONSEC_DIFFS, max_sim_time_s=max_sim_time_6dof,
        )
        if not m6["settled"]:
            settling_violations.append(
                f"seakeeping/6dof_{sp['key']}: unsettled after {m6['settling']['periods_completed']} periods "
                f"({m6['settling']['sim_time_s']:.2f} s, cap {max_sim_time_6dof:.1f} s, "
                f"max_rel_change={m6['settling']['max_recent_rel_change']}, "
                f"max_span_rel={m6['settling']['max_recent_span_rel']})"
            )
        basin_gpu_ms += perf6["gpu_ms"]
        basin_steps += steps6
        featured_slices[f"6dof_{sp['key']}"] = extract_2d_slices(out6, grid=GRID_BASIN, include_yz=True)

        print(
            f"  {sp['label']} ({steps6} steps = {steps6*DT:.2f}s, {m6['settling']['periods_completed']}T, "
            f"{perf6['gpu_ms']:.1f} ms GPU, {perf6['ms_per_step']:.2f} ms/step, "
            f"settled={m6['settled']} clamp_hits={hits6['total']} rao_valid={m6['rao_valid']}):\n"
            f"    RAOs [VOF vs 6-DOF STF]: "
            f"Surge={m6['surge_rao']:.3f} ({stf6['surge_rao']:.3f}), "
            f"Sway={m6['sway_rao']:.3f} ({stf6['sway_rao']:.3f}), "
            f"Heave={m6['heave_rao']:.3f} ({stf6['heave_rao']:.3f}), "
            f"Roll={m6['roll_rao']:.3f} ({stf6['roll_rao']:.3f}), "
            f"Pitch={m6['pitch_rao']:.3f} ({stf6['pitch_rao']:.3f}), "
            f"Yaw={m6['yaw_rao']:.3f} ({stf6['yaw_rao']:.3f}) | "
            f"Drift=(Fx:{m6['mean_drift_fx_N']:+.2f} N, Fy:{m6['mean_drift_fy_N']:+.2f} N)"
        )
        directional_6dof_cases.append({
            "key": sp["key"],
            "label": sp["label"],
            "hull": sp["hull"],
            "chine": sp["chine"],
            "B_m": round(sp["B_h"], 4),
            "beta_deg": sp["beta_deg"],
            "froude_number": FROUDE if sp["u0"] > 0.0 else 0.0,
            "lambda_over_L": 1.25,
            "steps": steps6,
            "max_steps": max_steps_6dof,
            "sim_time_s": round(steps6 * DT, 2),
            "acc_filter_gamma": gamma_6dof,
            "position_limit_hits": hits6,
            "settled": m6["settled"],
            "settling": m6["settling"],
            "rao_valid": m6["rao_valid"],
            "equilibrium_accounting": sp["eq"],
            "perf": perf6,
            "alpha_bounds": [round(ab6[0], 6), round(ab6[1], 6)],
            "strip_theory_6dof_ref": stf6,
            "vof_6dof_cfd": m6,
        })

    # Continuous strip-theory curves (both head-wave lambda/L sweep and directional heading beta sweep at lambda/L = 1.25):
    fine_ratios = [round(0.60 + 0.05 * i, 2) for i in range(33)]
    stf_curve_wigley = [stf_strip_theory_rao(r, B_h=B_WIGLEY, chine=0.0) for r in fine_ratios]
    stf_curve_chine = [stf_strip_theory_rao(r, B_h=B_CHINE_EQ, chine=0.75) for r in fine_ratios]

    heading_angles = [round(90.0 + 5.0 * i, 1) for i in range(19)]  # 90..180 deg
    stf6_heading_wigley_fr020 = [
        stf_6dof_oblique_rao(1.25, beta_deg=b, B_h=B_WIGLEY, chine=0.0, u0=U_INF) for b in heading_angles
    ]
    stf6_heading_wigley_fr0 = [
        stf_6dof_oblique_rao(1.25, beta_deg=b, B_h=B_WIGLEY, chine=0.0, u0=0.0) for b in heading_angles
    ]

    total_steps_all = head_steps + basin_steps
    total_gpu_ms_all = head_gpu_ms + basin_gpu_ms
    total_cell_updates = GRID_BASIN["n_cells"] * total_steps_all

    results = {
        "benchmark": "3D 6-DOF Two-Phase Free-Surface Seakeeping VOF + Analytic SE(3) SDF Smooth Cut-Cell + Implicit Brinkman Quaternion FSI",
        "integrator_config": {
            "acc_filter_gamma_override": acc_filter_gamma,
            "acc_filter_gamma_2dof_3dof": gamma_2dof,
            "acc_filter_gamma_6dof": gamma_6dof,
            "gravity_model": "explicit_weight" if use_explicit_weight else "calm_water_tare",
            "settling_config": {
                "checks_harmonic_motions_only": True,
                "mean_forces_settled": False,
                "calm_tare_settled": False,
                "tolerance": settle_tol,
                "min_periods": DEFAULT_SETTLE_MIN_PERIODS,
                "consec_diffs": DEFAULT_SETTLE_CONSEC_DIFFS,
                "amp_floor_rao": SETTLE_AMP_FLOOR_RAO,
                "max_sim_time_2dof_s": max_sim_time_2dof,
                "max_sim_time_6dof_s": max_sim_time_6dof,
            },
            "position_limits_m": {"x": POS_LIMITS_M[0], "y": POS_LIMITS_M[1], "z": POS_LIMITS_M[2]},
            "attitude_limits_rad": {
                "roll": round(ANG_LIMITS_RAD[0], 6),
                "pitch": round(ANG_LIMITS_RAD[1], 6),
                "yaw": round(ANG_LIMITS_RAD[2], 6),
            },
            "roll_damping_bias_wigley": {
                k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in acc_filter_damping_bias(hyd_wig["omega_n_roll_est_rad_s"], DT, gamma_2dof).items()
            },
            "roll_damping_bias_chine": {
                k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in acc_filter_damping_bias(hyd_ch["omega_n_roll_est_rad_s"], DT, gamma_2dof).items()
            },
            "roll_damping_bias_note": (
                "First-order pure-restoring-force linear-oscillator estimate only; "
                "omits added-mass acceleration coupling and fluid-response lag."
            ),
            "equilibrium_accounting": {
                "basin_wigley_fr020": eq_b_wig_u,
                "basin_chine_fr020": eq_b_ch_u,
                "basin_wigley_u0": eq_b_wig0,
                "basin_chine_u0": eq_b_ch0,
            },
        },
        "vessel": {
            "name": "Journee (1992, DUT Report 0909) Wigley Hull IV & Morphable Flared Hard-Chine V-Hull",
            "L_m": L_HULL,
            "B_m": B_WIGLEY,
            "B_chine_m": round(B_CHINE_EQ, 4),
            "T_m": T_DRAFT,
            "F_deck_m": F_DECK,
            "froude_number": FROUDE,
            "U0_mps": round(U_INF, 4),
            "wave_amp_m": WAVE_AMP,
            "wave_amp_6dof_m": WAVE_AMP_6DOF,
            "hydrostatics": {k: round(v, 4) for k, v in hyd_wig.items()},
            "hydrostatics_chine": {k: round(v, 4) for k, v in hyd_ch.items()},
        },
        "grid": {
            "tag": GRID_BASIN["tag"],
            "nx": GRID_BASIN["nx"],
            "ny": GRID_BASIN["ny"],
            "nz": GRID_BASIN["nz"],
            "cells": GRID_BASIN["n_cells"],
            "state_floats": CELL_FLOATS * GRID_BASIN["n_cells"],
            "dimensions_m": [round(GRID_BASIN["nx"] * DX, 2), round(GRID_BASIN["ny"] * DX, 2), round(GRID_BASIN["nz"] * DX, 2)],
            "dx_m": DX,
            "dt_s": DT,
            "water_depth_m": WATER_DEPTH_H,
            "dispatches_per_step": DISPATCHES_PER_STEP,
            "poisson_sweeps": N_POISSON_SWEEPS,
            "bc_mode": "basin_stokes_4wall",
        },
        "cutcell_benchmark_grid": {
            "tag": GRID_HEAD["tag"],
            "nx": GRID_HEAD["nx"],
            "ny": GRID_HEAD["ny"],
            "nz": GRID_HEAD["nz"],
            "cells": GRID_HEAD["n_cells"],
            "dx_m": DX,
        },
        "basin_grid_6dof": {
            "nx": GRID_BASIN["nx"],
            "ny": GRID_BASIN["ny"],
            "nz": GRID_BASIN["nz"],
            "cells": GRID_BASIN["n_cells"],
            "state_floats": CELL_FLOATS * GRID_BASIN["n_cells"],
            "dimensions_m": [round(GRID_BASIN["nx"] * DX, 2), round(GRID_BASIN["ny"] * DX, 2), round(GRID_BASIN["nz"] * DX, 2)],
            "dx_m": DX,
            "dt_s": DT,
            "water_depth_m": WATER_DEPTH_H,
            "dispatches_per_step": DISPATCHES_PER_STEP,
            "bc_modes": ["basin_calm_beach", "basin_stokes_4wall"],
        },
        "cutcell_vs_voxel_benchmark": cutcell_bench,
        "c99_vs_metal_parity": parity,
        "calm_water_reference": {
            "grid_tag": GRID_BASIN["tag"],
            "bc_mode": "basin_stokes_4wall",
            "steps": int(perf_calm["steps"]),
            "window_s": [8.0, 12.0],
            "fx_1s_means_N": calm_1s_means,
            "last4_span_rel": round(calm_span_rel, 5),
            "settled": calm_settled,
            "settling_note": f"12.0 s towing tare averaged over 8.0-12.0 s; settled requires max-min spread of last 4 1-s means <= {settle_tol:.1%}. Shallow/narrow basin164k blockage (h = 0.55 m, W = 3.20 m) adds ~3 N over Delft-scale open water.",
            "R_calm_N": round(r_calm_fx, 3),
            "dynamic_sinkage_mm": round(sink_calm_mm, 3),
            "dynamic_trim_deg": round(trim_calm_deg, 4),
            "acc_filter_gamma": gamma_2dof,
            "position_limit_hits": extract_position_limit_hits(perf_calm),
            "equilibrium_accounting": eq_b_wig_u,
            "perf": perf_calm,
        },
        "wigley_head_wave_sweep": wave_cases,
        "flared_chine_comparison_lam_1p25": {
            "chine": 0.75,
            "B_m": round(B_CHINE_EQ, 4),
            "mass_kg": round(hyd_ch["mass_kg"], 2),
            "R_calm_N": round(r_calm_ch, 3),
            "grid_tag": GRID_BASIN["tag"],
            "bc_mode": "basin_stokes_4wall",
            "steps": steps_ch,
            "max_steps": max_steps_2dof,
            "sim_time_s": round(steps_ch * DT, 2),
            "acc_filter_gamma": gamma_2dof,
            "position_limit_hits": hits_ch,
            "settled": metrics_ch["settled"],
            "settling": metrics_ch["settling"],
            "rao_valid": metrics_ch["rao_valid"],
            "perf": perf_ch,
            "strip_theory_ref": stf_ch,
            "vof_cfd": metrics_ch,
        },
        "roll_decay_6dof": {
            "dof_mask": DOF_ROLL_DECAY,
            "initial_heel_deg": 10.0,
            "steps": roll_steps,
            "sim_time_s": round(roll_steps * DT, 2),
            "acc_filter_gamma": gamma_2dof,
            "wigley": {
                "chine": 0.0,
                "B_m": B_WIGLEY,
                "GM_T_m": round(hyd_wig["GM_T_m"], 4),
                "C44_Nm_per_rad": round(hyd_wig["C44_Nm_per_rad"], 2),
                "I44_kgm2": round(hyd_wig["I44_kgm2"], 4),
                "position_limit_hits": hits_rd_wig,
                "perf": perf_rd_wig,
                "decay": rd_wig,
            },
            "flared_chine": {
                "chine": 0.75,
                "B_m": round(B_CHINE_EQ, 4),
                "GM_T_m": round(hyd_ch["GM_T_m"], 4),
                "C44_Nm_per_rad": round(hyd_ch["C44_Nm_per_rad"], 2),
                "I44_kgm2": round(hyd_ch["I44_kgm2"], 4),
                "position_limit_hits": hits_rd_ch,
                "perf": perf_rd_ch,
                "decay": rd_ch,
            },
        },
        "directional_6dof_sweep": {
            "dof_mask": DOF_6DOF_ALL,
            "lambda_over_L": 1.25,
            "wave_amp_m": WAVE_AMP_6DOF,
            "omega_moor_rad_s": OMEGA_MOOR_6DOF,
            "acc_filter_gamma": gamma_6dof,
            "basin_calm_R_N": round(r_basin_calm_fx, 3),
            "cases": directional_6dof_cases,
            "strip_theory_heading_curves": {
                "beta_deg": heading_angles,
                "fr020_surge_rao": [round(c["surge_rao"], 4) for c in stf6_heading_wigley_fr020],
                "fr020_sway_rao": [round(c["sway_rao"], 4) for c in stf6_heading_wigley_fr020],
                "fr020_heave_rao": [round(c["heave_rao"], 4) for c in stf6_heading_wigley_fr020],
                "fr020_roll_rao": [round(c["roll_rao"], 4) for c in stf6_heading_wigley_fr020],
                "fr020_pitch_rao": [round(c["pitch_rao"], 4) for c in stf6_heading_wigley_fr020],
                "fr020_yaw_rao": [round(c["yaw_rao"], 4) for c in stf6_heading_wigley_fr020],
                "fr000_roll_rao": [round(c["roll_rao"], 4) for c in stf6_heading_wigley_fr0],
                "fr000_sway_rao": [round(c["sway_rao"], 4) for c in stf6_heading_wigley_fr0],
                "fr000_heave_rao": [round(c["heave_rao"], 4) for c in stf6_heading_wigley_fr0],
            },
        },
        "strip_theory_curves": {
            "lambda_over_L": fine_ratios,
            "wigley_heave_rao": [round(c["heave_rao"], 4) for c in stf_curve_wigley],
            "wigley_pitch_rao": [round(c["pitch_rao"], 4) for c in stf_curve_wigley],
            "wigley_sigma_aw": [round(c["sigma_aw"], 4) for c in stf_curve_wigley],
            "chine_heave_rao": [round(c["heave_rao"], 4) for c in stf_curve_chine],
            "chine_pitch_rao": [round(c["pitch_rao"], 4) for c in stf_curve_chine],
            "chine_sigma_aw": [round(c["sigma_aw"], 4) for c in stf_curve_chine],
        },
        "featured_2d_slices": featured_slices,
        "campaign_totals": {
            "total_runs": 14,
            "head_wave_runs": 8,
            "basin_6dof_runs": 6,
            "head_wave_steps": head_steps,
            "basin_6dof_steps": basin_steps,
            "total_fluid_steps": total_steps_all,
            "total_gpu_dispatches": total_steps_all * DISPATCHES_PER_STEP,
            "head_gpu_time_s": round(head_gpu_ms / 1000.0, 3),
            "basin_gpu_time_s": round(basin_gpu_ms / 1000.0, 3),
            "total_gpu_time_s": round(total_gpu_ms_all / 1000.0, 3),
            "head_mean_ms_per_step": round(head_gpu_ms / head_steps, 3),
            "basin_mean_ms_per_step": round(basin_gpu_ms / basin_steps, 3),
            "mean_ms_per_step": round(total_gpu_ms_all / total_steps_all, 3),
            "mean_mcups": round(total_cell_updates / (total_gpu_ms_all * 1e3), 2),
            "mean_mdups": round((total_cell_updates * DISPATCHES_PER_STEP) / (total_gpu_ms_all * 1e3), 2),
        },
        "volume_drift_gate": {
            "max_rel_drift": max_vol_drift,
            "passed": len(vol_violations) == 0,
            "violations": vol_violations,
        },
        "position_limit_gate": {
            "passed": len(clamp_violations) == 0,
            "violations": clamp_violations,
        },
        "settling_gate": {
            "checks_harmonic_motions_only": True,
            "mean_forces_settled": False,
            "tolerance": settle_tol,
            "min_periods": DEFAULT_SETTLE_MIN_PERIODS,
            "consec_diffs": DEFAULT_SETTLE_CONSEC_DIFFS,
            "passed": len(settling_violations) == 0,
            "violations": settling_violations,
        },
    }

    out_json = os.path.join(SK_DIR, "seakeeping_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, separators=(",", ":"))
    print(f"\nSaved complete 3D 2-DOF + 6-DOF seakeeping campaign results ({os.path.getsize(out_json):,} bytes) -> {out_json}")
    print(
        f"Campaign GPU Summary: {total_steps_all:,} steps ({total_steps_all * DISPATCHES_PER_STEP:,} 3D GPU dispatches; "
        f"basin164k {total_gpu_ms_all/total_steps_all:.2f} ms/step) "
        f"in {total_gpu_ms_all/1000.0:.2f} s pure Apple Metal GPU time ({results['campaign_totals']['mean_mdups']:.1f} MDUPS)!"
    )
    if vol_violations:
        raise RuntimeError("Volume conservation gate failed:\n  " + "\n  ".join(vol_violations))
    if clamp_violations:
        raise RuntimeError("Position/attitude limit gate failed (clamped RAO invalid):\n  " + "\n  ".join(clamp_violations))
    if settling_violations:
        raise RuntimeError("Settling convergence gate failed (unsettled RAO invalid):\n  " + "\n  ".join(settling_violations))


def load_existing_bins_for_grid(grid):
    gdir = os.path.join(get_build_dir(), grid["tag"])
    return {
        "grid": grid,
        "gdir": gdir,
        "pipe_metal_shader": os.path.join(gdir, "pipe", "pipeline.metal"),
        "sk6_bench_c": os.path.join(gdir, "sk6", "bench_c"),
        "fsi_c": os.path.join(gdir, "seakeeping_fsi_c"),
        "fsi_metal": os.path.join(gdir, "seakeeping_fsi_metal"),
    }


def load_existing_bins():
    return {key: load_existing_bins_for_grid(grid) for key, grid in [("head", GRID_HEAD), ("basin", GRID_BASIN)]}


def bins_match_digest(existing):
    if not all(os.path.isfile(v["fsi_metal"]) and os.path.isfile(v["fsi_c"]) for v in existing.values()):
        return False
    try:
        lam_bin = find_lam_bin(ROOT)
        for v in existing.values():
            tag = v["grid"]["tag"]
            gdir = v.get("gdir") or os.path.dirname(v["fsi_c"])
            turb_suffix = "" if TURB_MODEL == "sa" else f":{TURB_MODEL}"
            digest = compute_source_digest(
                lam_bin, CORPUS, f"seakeeping_fsi:{tag}{turb_suffix}", extra_files=[os.path.abspath(__file__)]
            )
            verify_work_digest(gdir, digest, context=f"seakeeping_fsi:{tag}{turb_suffix}")
        return True
    except Exception as exc:
        msg = str(exc)
        msg = msg.replace("Re-run --prep before continuing.", "Re-run without --skip-compile.")
        msg = msg.replace(
            "re-run --prep to regenerate outputs matching current sources",
            "re-run without --skip-compile to regenerate binaries matching current sources",
        )
        print(f"Notice: --skip-compile cache invalidated ({msg}); recompiling.", file=sys.stderr)
        return False


_existing_bins_match_digest = bins_match_digest


# =============================================================================
# 6. Opt-In Hybrid Two-Level Craft (`sk0_sdf_two_level_craft` + H105 Foils)
# =============================================================================

def bake_wigley_two_level_brick(L_h=L_HULL, B_h=B_WIGLEY, T_h=T_DRAFT, F_h=F_DECK, chine=0.0):
    """Bakes a high-resolution starboard two-level sparse-fine + coarse SDFBrick for Wigley IV."""
    hull_fn = lambda x, y, z: analytic_wigley_phi_body(x, y, z, L_h, B_h, T_h, F_h, chine)
    return build_two_level_brick_py(
        exact_fn=hull_fn,
        fine_dims=(64, 16, 16),
        fine_origin=(-0.55 * L_h, 0.0, -T_h - 0.13),
        fine_spacing=((1.10 * L_h) / 63.0, (0.5 * B_h + 0.15) / 15.0, (T_h + F_h + 0.27) / 15.0),
        coarse_dims=(16, 8, 8),
        coarse_origin=(-0.80 * L_h, 0.0, -0.80),
        coarse_spacing=((1.60 * L_h) / 15.0, (1.20) / 7.0, (1.50) / 7.0),
        block_size=4,
        band=0.12,
        sym_axis=1,
        sym_value=0.0,
    )


def make_default_craft_foils(enable_foils=True):
    """Returns 4-slot `Foil3D` array: inactive bare hull or Wigley IV + submerged H105 T-foil & vertical strut."""
    if not enable_foils:
        return [Foil3D(active=False) for _ in range(4)]
    q_strut = (math.cos(-0.25 * math.pi), math.sin(-0.25 * math.pi), 0.0, 0.0)
    wing = Foil3D(
        section_kwargs=dict(thickness=0.16, camber=0.024, xCamber=0.62),
        span_min=0.0,
        span_max=0.45,
        chord_root=0.28,
        chord_tip=0.18,
        sweep_tip=0.06,
        dihedral_tip=0.02,
        twist_root=math.radians(3.5),
        twist_tip=math.radians(1.5),
        tip_radius=0.01,
        cap_min=False,
        mount_origin=(-0.05, 0.0, -0.33),
        mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1,
        sym_value=0.0,
        demi_off=0.0,
        csg_op=1,
        smooth_k=0.025,
        active=True,
    )
    strut = Foil3D(
        section_kwargs=dict(thickness=0.14, camber=0.0, teThickness=0.004),
        span_min=0.0,
        span_max=0.17,
        chord_root=0.24,
        chord_tip=0.20,
        tip_radius=0.01,
        cap_min=True,
        mount_origin=(-0.03, 0.0, -0.165),
        mount_quat=q_strut,
        sym_axis=-1,
        sym_value=0.0,
        demi_off=0.0,
        csg_op=1,
        smooth_k=0.025,
        active=True,
    )
    return [wing, strut, Foil3D(active=False), Foil3D(active=False)]


def _flatten_foil3d_f32(foil):
    sec = [float(x) for x in lam_params(foil.section_kwargs)]
    assert len(sec) == 13
    return sec + [
        float(foil.span_min),
        float(foil.span_max),
        float(foil.chord_root),
        float(foil.chord_tip),
        float(foil.sweep_tip),
        float(foil.dihedral_tip),
        float(foil.twist_root),
        float(foil.twist_tip),
        float(foil.d_thickness_tip),
        float(foil.d_camber_tip),
        float(foil.tip_radius),
        1.0 if foil.cap_min else 0.0,
        float(foil.mount_origin[0]),
        float(foil.mount_origin[1]),
        float(foil.mount_origin[2]),
        float(foil.mount_quat[0]),
        float(foil.mount_quat[1]),
        float(foil.mount_quat[2]),
        float(foil.mount_quat[3]),
        float(int(foil.sym_axis)),
        float(foil.sym_value),
        float(foil.demi_off),
        float(int(foil.csg_op)),
        float(foil.smooth_k),
        1.0 if foil.active else 0.0,
    ]


def write_craft_bin(path, brick, foils=None, demi_off=0.0):
    """Writes static two-level craft binary: `<int32 P, S, C>` + f32 `(pool, slots, coarse, brickDims, brickGeom, foils[4], demiOff)`."""
    if foils is None:
        specs = [Foil3D(active=False) for _ in range(4)]
    else:
        if len(foils) > 4:
            raise ValueError(f"Expected at most 4 foils, got {len(foils)}")
        specs = list(foils) + [Foil3D(active=False) for _ in range(4 - len(foils))]

    pool = np.asarray(brick["pool_f32"], dtype=np.float32).reshape(-1)
    slots = np.asarray(brick["slots"], dtype=np.float32).reshape(-1)
    coarse = np.asarray(brick["coarse_f32"], dtype=np.float32).reshape(-1)
    fnx, fny, fnz = brick["fine_dims"]
    bdx, bdy, bdz = brick["block_dims"]
    cnx, cny, cnz = brick["coarse_dims"]

    meta = [
        float(fnx), float(fny), float(fnz),
        float(brick["block_size"]),
        float(bdx), float(bdy), float(bdz),
        float(cnx), float(cny), float(cnz),
        float(brick["sym_axis"]),
    ]
    meta.extend([float(x) for x in brick["fine_origin"]])
    meta.extend([float(x) for x in brick["fine_spacing"]])
    meta.extend([float(x) for x in brick["coarse_origin"]])
    meta.extend([float(x) for x in brick["coarse_spacing"]])
    meta.append(float(brick["sym_value"]))
    for f in specs:
        meta.extend(_flatten_foil3d_f32(f))
    meta.append(float(demi_off))

    meta_arr = np.asarray(meta, dtype=np.float32)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<3i", int(pool.size), int(slots.size), int(coarse.size)))
        pool.tofile(fh)
        slots.tofile(fh)
        coarse.tofile(fh)
        meta_arr.tofile(fh)
    return {"P": int(pool.size), "S": int(slots.size), "C": int(coarse.size), "meta_floats": int(meta_arr.size)}


def compile_craft_sk0_module(lam_bin, n_cells, kdir):
    """Compiles `sk0_sdf_two_level_craft` into C99/Metal module objects + standalone `sk0_craft_eval_c`."""
    os.makedirs(kdir, exist_ok=True)
    subprocess.run(
        [
            lam_bin, "compile",
            "-corpus", CORPUS,
            "-entry", "sk0_sdf_two_level_craft",
            "-dims", f"N={n_cells},P=1024,S=64,C=420",
            "-out", kdir,
        ],
        check=True,
    )
    c_abi = parse_c_abi(kdir)
    m_abi, m_driver = parse_metal_abi(kdir)
    # Parameter layout: [0] grid, [1] pool, [2] slots, [3] coarse, [4] brickDims, [5] brickGeom, [6] foils, [7] demiOff, [8] cfg
    meta_leaves = sum(count_leaves(p.c_type, c_abi.structs) for p in c_abi.inputs[4:8])

    # 1. C99 craft module object
    c_mod = [
        "#include <math.h>",
        "#include <stdbool.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        '#include "kernel.h"',
        "",
        "static int32_t _cr_P = 0, _cr_S = 0, _cr_C = 0;",
        f"static {c_abi.inputs[1].c_type}* _cr_pool = NULL;",
        f"static {c_abi.inputs[2].c_type}* _cr_slots = NULL;",
        f"static {c_abi.inputs[3].c_type}* _cr_coarse = NULL;",
        f"static {c_abi.inputs[4].c_type} _cr_bdims;",
        f"static {c_abi.inputs[5].c_type} _cr_bgeom;",
        f"static {c_abi.inputs[6].c_type} _cr_foils;",
        f"static {c_abi.inputs[7].c_type} _cr_demi;",
        "",
        "void lam_mod_craft_c_0_load(const char* craft_path) {",
        '    FILE* f = fopen(craft_path, "rb");',
        '    if (!f) { fprintf(stderr, "cannot open craft.bin %s\\n", craft_path); exit(11); }',
        "    int32_t hdr[3] = {0, 0, 0};",
        "    if (fread(hdr, sizeof(int32_t), 3, f) != 3) { fprintf(stderr, \"short craft header\\n\"); exit(12); }",
        "    _cr_P = hdr[0]; _cr_S = hdr[1]; _cr_C = hdr[2];",
        f"    size_t body_n = (size_t)_cr_P + (size_t)_cr_S + (size_t)_cr_C + {meta_leaves}u;",
        "    float* raw = (float*)malloc(body_n * sizeof(float));",
        "    if (!raw || fread(raw, sizeof(float), body_n, f) != body_n) { fprintf(stderr, \"short craft body\\n\"); exit(13); }",
        "    fclose(f);",
        "    free(_cr_pool); free(_cr_slots); free(_cr_coarse);",
        f"    _cr_pool = ({c_abi.inputs[1].c_type}*)malloc((size_t)(_cr_P > 0 ? _cr_P : 1) * sizeof({c_abi.inputs[1].c_type}));",
        f"    _cr_slots = ({c_abi.inputs[2].c_type}*)malloc((size_t)(_cr_S > 0 ? _cr_S : 1) * sizeof({c_abi.inputs[2].c_type}));",
        f"    _cr_coarse = ({c_abi.inputs[3].c_type}*)malloc((size_t)(_cr_C > 0 ? _cr_C : 1) * sizeof({c_abi.inputs[3].c_type}));",
        "    const float* _rp = raw;",
        "    for (int32_t i = 0; i < _cr_P; i++) {",
        *emit_read_val(c_abi.inputs[1].c_type, "_cr_pool[i]", "_rp", c_abi.structs, "        "),
        "    }",
        "    for (int32_t i = 0; i < _cr_S; i++) {",
        *emit_read_val(c_abi.inputs[2].c_type, "_cr_slots[i]", "_rp", c_abi.structs, "        "),
        "    }",
        "    for (int32_t i = 0; i < _cr_C; i++) {",
        *emit_read_val(c_abi.inputs[3].c_type, "_cr_coarse[i]", "_rp", c_abi.structs, "        "),
        "    }",
        "    memset(&_cr_bdims, 0, sizeof(_cr_bdims));",
        *emit_read_val(c_abi.inputs[4].c_type, "_cr_bdims", "_rp", c_abi.structs, "    "),
        "    memset(&_cr_bgeom, 0, sizeof(_cr_bgeom));",
        *emit_read_val(c_abi.inputs[5].c_type, "_cr_bgeom", "_rp", c_abi.structs, "    "),
        "    memset(&_cr_foils, 0, sizeof(_cr_foils));",
        *emit_read_val(c_abi.inputs[6].c_type, "_cr_foils", "_rp", c_abi.structs, "    "),
        "    memset(&_cr_demi, 0, sizeof(_cr_demi));",
        *emit_read_val(c_abi.inputs[7].c_type, "_cr_demi", "_rp", c_abi.structs, "    "),
        "    free(raw);",
        "}",
        "",
        "void lam_mod_craft_c_0(int32_t dim_N, const float* state_in, const float* tail_in, float* out_f32, uint32_t* fault_out) {",
        f"    static {c_abi.inputs[0].c_type}* _in_buf = NULL;",
        f"    static {c_abi.outputs[0].c_type}* _out_buf = NULL;",
        "    static int32_t _cap = 0;",
        "    if (_cap < dim_N) {",
        f"        free(_in_buf); _in_buf = ({c_abi.inputs[0].c_type}*)malloc((size_t)dim_N * sizeof({c_abi.inputs[0].c_type}));",
        f"        free(_out_buf); _out_buf = ({c_abi.outputs[0].c_type}*)malloc((size_t)dim_N * sizeof({c_abi.outputs[0].c_type}));",
        "        _cap = dim_N;",
        "    }",
        "    const float* _rp = state_in;",
        "    for (int32_t _k = 0; _k < dim_N; _k++) {",
        *emit_read_val(c_abi.inputs[0].c_type, "_in_buf[_k]", "_rp", c_abi.structs, "        "),
        "    }",
        "    // Skip dims (3 floats) in tail_in to unpack live 31-float SkCfg:",
        "    const float* _tp = tail_in + 3;",
        f"    {c_abi.inputs[8].c_type} _cfg; memset(&_cfg, 0, sizeof(_cfg));",
        *emit_read_val(c_abi.inputs[8].c_type, "_cfg", "_tp", c_abi.structs, "    "),
        "    uint32_t _flt = 0u;",
        f"    {c_abi.fn_name}(dim_N, _cr_P, _cr_S, _cr_C, _in_buf, _cr_pool, _cr_slots, _cr_coarse, _cr_bdims, _cr_bgeom, _cr_foils, _cr_demi, _cfg, _out_buf, &_flt);",
        "    if (fault_out) *fault_out |= _flt;",
        "    float* _wp = out_f32;",
        "    for (int32_t _k = 0; _k < dim_N; _k++) {",
        *emit_write_val(c_abi.outputs[0].c_type, "_out_buf[_k]", "_wp", c_abi.structs, "        "),
        "    }",
        "}",
    ]
    c_mod_src = os.path.join(kdir, "mod_craft_c.c")
    c_mod_obj = os.path.join(kdir, "mod_craft_c.o")
    k_obj = os.path.join(kdir, "kernel.o")
    with open(c_mod_src, "w", encoding="utf-8") as f:
        f.write("\n".join(c_mod) + "\n")
    subprocess.run(_clang_cmd() + ["-O3", "-ffp-contract=off", "-c", "-o", k_obj, os.path.join(kdir, "kernel.c")], check=True)
    subprocess.run(_clang_cmd() + ["-O3", "-ffp-contract=off", "-c", "-o", c_mod_obj, c_mod_src], check=True)

    # 2. Standalone C99 initializer binary `sk0_craft_eval_c craft.bin in.bin out.bin`
    state_floats = CELL_FLOATS * n_cells
    in_floats = state_floats + TAIL_FLOATS
    eval_src = f"""#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern void lam_mod_craft_c_0_load(const char*);
extern void lam_mod_craft_c_0(int32_t, const float*, const float*, float*, uint32_t*);
int main(int argc, char** argv) {{
    if (argc < 4) return 1;
    lam_mod_craft_c_0_load(argv[1]);
    float* bIn = (float*)malloc({in_floats} * sizeof(float));
    float* bOut = (float*)malloc({in_floats} * sizeof(float));
    FILE* fi = fopen(argv[2], "rb");
    if (!fi || fread(bIn, sizeof(float), {in_floats}, fi) != {in_floats}) return 2;
    fclose(fi);
    uint32_t flt = 0u;
    lam_mod_craft_c_0({n_cells}, bIn, bIn + {state_floats}, bOut, &flt);
    if (flt != 0u) {{ fprintf(stderr, "sk0_sdf_two_level_craft C99 fault=0x%x\\n", flt); return 70; }}
    memcpy(bOut + {state_floats}, bIn + {state_floats}, {TAIL_FLOATS} * sizeof(float));
    FILE* fo = fopen(argv[3], "wb");
    if (!fo || fwrite(bOut, sizeof(float), {in_floats}, fo) != {in_floats}) return 3;
    fclose(fo);
    free(bIn); free(bOut);
    return 0;
}}
"""
    eval_c_path = os.path.join(kdir, "sk0_craft_eval.c")
    eval_bin = os.path.join(kdir, "sk0_craft_eval_c")
    with open(eval_c_path, "w", encoding="utf-8") as f:
        f.write(eval_src)
    subprocess.run(_clang_cmd() + ["-O3", "-ffp-contract=off", eval_c_path, k_obj, c_mod_obj, "-lm", "-o", eval_bin], check=True)

    # 3. Metal craft module object
    patched = _patch_metal_driver_for_batching(m_driver, m_abi.fn_name)
    n_psos = max(1, len(m_abi.pso_names))
    m_mod = [
        patched,
        *emit_embedded_msl_source(m_abi.metal_path, var_prefix="_lam_msl_craft"),
        f"static id<MTLComputePipelineState> _craft_psos[{n_psos}];",
        "static int32_t _cr_m_P = 0, _cr_m_S = 0, _cr_m_C = 0;",
        "static id<MTLBuffer> _cr_m_pool = nil;",
        "static id<MTLBuffer> _cr_m_slots = nil;",
        "static id<MTLBuffer> _cr_m_coarse = nil;",
        f"static {m_abi.inputs[4].c_type} _cr_m_bdims;",
        f"static {m_abi.inputs[5].c_type} _cr_m_bgeom;",
        f"static {m_abi.inputs[6].c_type} _cr_m_foils;",
        f"static {m_abi.inputs[7].c_type} _cr_m_demi;",
        "",
        "void lam_mod_craft_m_init_0(id<MTLDevice> dev) {",
        "    NSError* err = nil;",
        "    NSString* mslSrc = _lam_msl_craft_source();",
        '    if (!mslSrc) { fprintf(stderr, "cannot load embedded craft MSL\\n"); exit(4); }',
        "    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];",
        "#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000",
        "    if (@available(macOS 15.0, *)) {",
        "        opts.mathMode = MTLMathModeSafe;",
        "        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;",
        "    } else {",
        "        #pragma clang diagnostic push",
        '        #pragma clang diagnostic ignored "-Wdeprecated-declarations"',
        "        opts.fastMathEnabled = NO;",
        "        #pragma clang diagnostic pop",
        "    }",
        "#else",
        "    opts.fastMathEnabled = NO;",
        "#endif",
        "    id<MTLLibrary> lib = [dev newLibraryWithSource:mslSrc options:opts error:&err];",
        '    if (!lib) { fprintf(stderr, "Metal lib error: %s\\n", [[err localizedDescription] UTF8String]); exit(5); }',
    ]
    for pi, sn in enumerate(m_abi.pso_names):
        m_mod.append(
            f'    _craft_psos[{pi}] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"{sn}"] error:&err];'
        )
        m_mod.append(f"    if (!_craft_psos[{pi}]) exit(6);")
    m_mod.extend([
        "}",
        "",
        "void lam_mod_craft_m_0_load(id<MTLDevice> dev, const char* craft_path) {",
        '    FILE* f = fopen(craft_path, "rb");',
        '    if (!f) { fprintf(stderr, "cannot open craft.bin %s\\n", craft_path); exit(11); }',
        "    int32_t hdr[3] = {0, 0, 0};",
        "    if (fread(hdr, sizeof(int32_t), 3, f) != 3) { fprintf(stderr, \"short craft header\\n\"); exit(12); }",
        "    _cr_m_P = hdr[0]; _cr_m_S = hdr[1]; _cr_m_C = hdr[2];",
        f"    size_t body_n = (size_t)_cr_m_P + (size_t)_cr_m_S + (size_t)_cr_m_C + {meta_leaves}u;",
        "    float* raw = (float*)malloc(body_n * sizeof(float));",
        "    if (!raw || fread(raw, sizeof(float), body_n, f) != body_n) { fprintf(stderr, \"short craft body\\n\"); exit(13); }",
        "    fclose(f);",
        f"    _cr_m_pool = [dev newBufferWithLength:(NSUInteger)(_cr_m_P > 0 ? _cr_m_P : 1) * {m_abi.inputs[1].elem_bytes}u options:MTLResourceStorageModeShared];",
        f"    _cr_m_slots = [dev newBufferWithLength:(NSUInteger)(_cr_m_S > 0 ? _cr_m_S : 1) * {m_abi.inputs[2].elem_bytes}u options:MTLResourceStorageModeShared];",
        f"    _cr_m_coarse = [dev newBufferWithLength:(NSUInteger)(_cr_m_C > 0 ? _cr_m_C : 1) * {m_abi.inputs[3].elem_bytes}u options:MTLResourceStorageModeShared];",
        "    const float* _rp = raw;",
        f"    {m_abi.inputs[1].c_type}* _pp = ({m_abi.inputs[1].c_type}*)[_cr_m_pool contents];",
        "    for (int32_t i = 0; i < _cr_m_P; i++) {",
        *emit_read_val(m_abi.inputs[1].c_type, "_pp[i]", "_rp", m_abi.structs, "        "),
        "    }",
        f"    {m_abi.inputs[2].c_type}* _sp = ({m_abi.inputs[2].c_type}*)[_cr_m_slots contents];",
        "    for (int32_t i = 0; i < _cr_m_S; i++) {",
        *emit_read_val(m_abi.inputs[2].c_type, "_sp[i]", "_rp", m_abi.structs, "        "),
        "    }",
        f"    {m_abi.inputs[3].c_type}* _cp = ({m_abi.inputs[3].c_type}*)[_cr_m_coarse contents];",
        "    for (int32_t i = 0; i < _cr_m_C; i++) {",
        *emit_read_val(m_abi.inputs[3].c_type, "_cp[i]", "_rp", m_abi.structs, "        "),
        "    }",
        "    memset(&_cr_m_bdims, 0, sizeof(_cr_m_bdims));",
        *emit_read_val(m_abi.inputs[4].c_type, "_cr_m_bdims", "_rp", m_abi.structs, "    "),
        "    memset(&_cr_m_bgeom, 0, sizeof(_cr_m_bgeom));",
        *emit_read_val(m_abi.inputs[5].c_type, "_cr_m_bgeom", "_rp", m_abi.structs, "    "),
        "    memset(&_cr_m_foils, 0, sizeof(_cr_m_foils));",
        *emit_read_val(m_abi.inputs[6].c_type, "_cr_m_foils", "_rp", m_abi.structs, "    "),
        "    memset(&_cr_m_demi, 0, sizeof(_cr_m_demi));",
        *emit_read_val(m_abi.inputs[7].c_type, "_cr_m_demi", "_rp", m_abi.structs, "    "),
        "    free(raw);",
        "}",
        "",
        "void lam_mod_craft_m_encode_0(id<MTLDevice> dev, id<MTLCommandQueue> queue, "
        "id<MTLCommandBuffer>* cb, id<MTLComputeCommandEncoder>* enc, id<MTLBuffer> fault_buf, "
        "int32_t dim_N, id<MTLBuffer> state_in, const float* tail_in, id<MTLBuffer> state_out, uint32_t* fault_out) {",
        "    const float* _tp = tail_in + 3;",
        f"    {m_abi.inputs[8].c_type} _cfg; memset(&_cfg, 0, sizeof(_cfg));",
        *emit_read_val(m_abi.inputs[8].c_type, "_cfg", "_tp", m_abi.structs, "    "),
        "    uint32_t _flt = 0u;",
        f"    {m_abi.fn_name}_metal_encode(dev, queue, cb, enc, fault_buf, _craft_psos, dim_N, _cr_m_P, _cr_m_S, _cr_m_C, state_in, _cr_m_pool, _cr_m_slots, _cr_m_coarse, _cr_m_bdims, _cr_m_bgeom, _cr_m_foils, _cr_m_demi, _cfg, state_out, &_flt);",
        "    if (fault_out) *fault_out |= _flt;",
        "}",
    ])
    m_mod_src = os.path.join(kdir, "mod_craft_m.m")
    m_mod_obj = os.path.join(kdir, "mod_craft_m.o")
    with open(m_mod_src, "w", encoding="utf-8") as f:
        f.write("\n".join(m_mod) + "\n")
    subprocess.run(
        _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-c", "-o", m_mod_obj, m_mod_src],
        check=True,
    )
    return {
        "c_objs": [k_obj, c_mod_obj],
        "m_objs": [m_mod_obj],
        "eval_c": eval_bin,
        "metal_path": m_abi.metal_path,
    }


def _craft_digest(lam_bin, grid):
    tag = grid["tag"]
    n_p = int(grid.get("n_poisson", N_POISSON_SWEEPS))
    turb_suffix = "" if TURB_MODEL == "sa" else f":{TURB_MODEL}"
    ctx = (
        f"seakeeping_craft_fsi:{tag}{turb_suffix}"
        if n_p == N_POISSON_SWEEPS
        else f"seakeeping_craft_fsi:{tag}:p{n_p}{turb_suffix}"
    )
    extra = [os.path.abspath(__file__), os.path.join(SCRIPT_DIR, "lam_sim.py")]
    return compute_source_digest(lam_bin, CORPUS, ctx, extra_files=extra)


def compile_craft_fsi_binaries_for_grid(grid):
    """Compiles opt-in hybrid two-level craft C99 & Metal runners: the standard `SCHEDULE` pipeline
    with stage 0 swapped from `sk0_sdf_hull` to `sk0_sdf_two_level_craft`."""
    tag = grid["tag"]
    n_cells = grid["n_cells"]
    gdir = os.path.join(get_build_dir(), f"{tag}_craft")
    os.makedirs(gdir, exist_ok=True)
    sk0_dir = os.path.join(gdir, "sk0_craft")
    stages_dir = os.path.join(gdir, "stages")
    sk6_dir = os.path.join(gdir, "sk6")
    lam_bin = find_lam_bin(ROOT)

    print(f"[1/4] Compiling @sk0_sdf_two_level_craft [{tag}: {grid['nx']}x{grid['ny']}x{grid['nz']} = {n_cells:,} cells]...")
    sk0_info = compile_craft_sk0_module(lam_bin, n_cells, sk0_dir)
    print(f"[2/4] Compiling pipeline stages [{tag}_craft]...")
    sched_str, _ = _grid_schedule(grid)
    unique_stages, _ = parse_schedule(sched_str)
    mod_info = compile_kernel_modules(lam_bin, CORPUS, unique_stages + ["sk6_forces_moments"], n_cells, stages_dir)
    print(f"[3/4] Compiling @sk6_forces_moments reducer [{tag}_craft]...")
    compile_kernel(lam_bin, CORPUS, "sk6_forces_moments", sk6_dir, dims=f"N={n_cells}")

    c_host_path = os.path.join(gdir, "seakeeping_craft_fsi_c.c")
    m_host_path = os.path.join(gdir, "seakeeping_craft_fsi_metal.m")
    with open(c_host_path, "w", encoding="utf-8") as f:
        f.write(make_fsi_host_c_src(grid, craft=True))
    with open(m_host_path, "w", encoding="utf-8") as f:
        f.write(make_fsi_host_metal_src(grid, craft=True))

    bins = load_existing_craft_bins(grid)
    print(f"[4/4] Linking C99 & Apple Metal hybrid two-level craft 6-DOF FSI runners [{tag}_craft]...")
    clang_base = _clang_cmd()
    subprocess.run(
        [*clang_base, "-O3", "-ffp-contract=off", c_host_path, *sk0_info["c_objs"], *mod_info["c_objs"], "-lm", "-o", bins["fsi_c"]],
        check=True,
    )
    subprocess.run(
        [
            *clang_base, "-O3", "-ffp-contract=off", "-fobjc-arc", m_host_path,
            *sk0_info["m_objs"], *mod_info["m_objs"],
            "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore",
            "-lm", "-o", bins["fsi_metal"],
        ],
        check=True,
    )
    write_work_digest(gdir, _craft_digest(lam_bin, grid), context=f"seakeeping_craft_fsi:{tag}")
    return bins


def load_existing_craft_bins(grid=GRID_HEAD):
    gdir = os.path.join(get_build_dir(), f"{grid['tag']}_craft")
    return {
        "grid": grid,
        "gdir": gdir,
        "pipe_metal_shader": os.path.join(gdir, "stages", "pipeline.metal"),
        "sk0_eval_c": os.path.join(gdir, "sk0_craft", "sk0_craft_eval_c"),
        "sk6_bench_c": os.path.join(gdir, "sk6", "bench_c"),
        "fsi_c": os.path.join(gdir, "seakeeping_craft_fsi_c"),
        "fsi_metal": os.path.join(gdir, "seakeeping_craft_fsi_metal"),
    }


def craft_bins_match_digest(craft_bins):
    if not all(os.path.isfile(craft_bins[k]) for k in ("sk0_eval_c", "sk6_bench_c", "fsi_c", "fsi_metal")):
        return False
    grid = craft_bins["grid"]
    tag = grid["tag"]
    try:
        verify_work_digest(
            craft_bins["gdir"], _craft_digest(find_lam_bin(ROOT), grid), context=f"seakeeping_craft_fsi:{tag}"
        )
        return True
    except Exception as exc:
        print(f"Notice: --skip-compile craft cache invalidated ({exc}); recompiling.", file=sys.stderr)
        return False


def eval_craft_calm_tare(
    craft_bins, craft_bin_path, u_inf=U_INF, bc_mode="channel_head",
    z_cg=0.0, roll=0.0, pitch=0.0,
):
    """Computes exact calm hydrostatic tare `(fz_tare, my_tare)` using compiled `sk0_sdf_two_level_craft` + `sk6`."""
    grid = craft_bins["grid"]
    tmp_raw = os.path.join(get_build_dir(), "craft_tare_raw.bin")
    tmp_chi = os.path.join(get_build_dir(), "craft_tare_chi.bin")
    tmp_out = os.path.join(get_build_dir(), "craft_tare_out.bin")
    build_initial_tank_buffer(
        tmp_raw, w_amp=0.0, w_kx=2.0, w_ky=0.0, w_om0=4.4, u_inf=u_inf,
        B_h=B_WIGLEY, chine=0.0, eps_sdf=None,
        z_cg=z_cg, roll=roll, pitch=pitch,
        grid=grid, bc_mode=bc_mode, check_tank=False,
    )
    subprocess.run([craft_bins["sk0_eval_c"], craft_bin_path, tmp_raw, tmp_chi], check=True)
    subprocess.run([craft_bins["sk6_bench_c"], tmp_chi, tmp_out, "1"], check=True, capture_output=True)
    vals = struct.unpack("<8f", open(tmp_out, "rb").read())
    for p in (tmp_raw, tmp_chi, tmp_out):
        if os.path.exists(p):
            os.remove(p)
    return float(vals[4]), float(vals[6])


def build_craft_initial_buffer(craft_bins, craft_bin_path, out_path, w_amp, w_kx, w_ky, w_om0, u_inf=U_INF, bc_mode="channel_head"):
    """Initializes tank buffer with exact `chi` evaluated by compiled `sk0_sdf_two_level_craft`."""
    grid = craft_bins["grid"]
    dx = float(grid.get("dx", DX))
    tmp_raw = out_path + ".raw"
    build_initial_tank_buffer(
        tmp_raw, w_amp=w_amp, w_kx=w_kx, w_ky=w_ky, w_om0=w_om0, u_inf=u_inf,
        B_h=B_WIGLEY, chine=0.0, eps_sdf=None, grid=grid, bc_mode=bc_mode, check_tank=False,
    )
    subprocess.run([craft_bins["sk0_eval_c"], craft_bin_path, tmp_raw, out_path], check=True)
    # Re-apply zero-velocity pore mask where craft chi == 1 (including foil + strut cells)
    n_cells = grid["n_cells"]
    state_floats = CELL_FLOATS * n_cells
    buf = np.fromfile(out_path, dtype=np.float32)
    cells = buf[:state_floats].reshape((grid["nx"], grid["ny"], grid["nz"], CELL_FLOATS))
    if u_inf > 0.0:
        opt_out = (
            "shallow 0.55 m 4-wall wave basin (see --calm-delft for open-water calm drag)"
            if grid["tag"] == GRID_BASIN["tag"]
            else None
        )
        check_tank_size(
            cells, dx, layout="seakeeping", u_inf=u_inf,
            allow_confined=opt_out, label=f"seakeeping_craft/{grid['tag']}",
        )
    fl = (cells[..., 2] > -1.125).astype(np.float32)
    pore = (1.0 - cells[..., 4]) * fl
    cells[..., 8] *= np.where(cells[..., 2] < -1.75, 1.0, pore)
    cells[..., 9] *= np.where(cells[..., 2] < -1.75, 1.0, pore)
    cells[..., 10] *= np.where(cells[..., 2] < -1.75, 1.0, pore)
    buf.tofile(out_path)
    os.remove(tmp_raw)


def run_two_level_craft_smoke(craft_bins, with_foils=True, steps=None, backend="both"):
    """
    Opt-in forward 6-DOF seakeeping verification for `sk0_sdf_two_level_craft`:
      1. Exact calm hydrostatic tare for bare two-level Wigley IV vs Wigley IV + H105 T-foil & strut.
      2. 10-step C99 vs Apple Metal GPU parity check (when `backend == 'both'`).
      3. Forward calm-water 2-DOF (heave + pitch) A/B towing comparison of bare two-level Wigley IV
         vs Wigley IV + submerged H105 T-foil & vertical strut, asserting zero faults/NaNs and physical
         foil drag & pitch-heave response. Defaults to 1000 steps (5.0 s, 1.81 L_hull) on Metal and
         80 steps (0.4 s smoke run) on C99.
    """
    use_metal = backend in ("metal", "both")
    if steps is None:
        steps = 1000 if use_metal else 80
    grid = craft_bins["grid"]
    n_cells = grid["n_cells"]
    state_floats = CELL_FLOATS * n_cells
    hyd = exact_hull_hydrostatics(L_HULL, B_WIGLEY, T_DRAFT, 0.0)
    brick = bake_wigley_two_level_brick()

    bare_craft = os.path.join(get_build_dir(), "craft_bare_wigley.bin")
    foil_craft = os.path.join(get_build_dir(), "craft_wigley_tfoil.bin")
    meta_b = write_craft_bin(bare_craft, brick, foils=make_default_craft_foils(False), demi_off=0.0)
    write_craft_bin(foil_craft, brick, foils=make_default_craft_foils(True), demi_off=0.0)
    print(
        f"\n=== Hybrid Two-Level Craft (`sk0_sdf_two_level_craft`, {grid['nx']}x{grid['ny']}x{grid['nz']} = {n_cells:,} cells) ===\n"
        f"  Two-Level Wigley Brick: P={meta_b['P']} fine pool, S={meta_b['S']} slots, C={meta_b['C']} coarse"
    )

    fz_bare, my_bare = eval_craft_calm_tare(craft_bins, bare_craft, u_inf=U_INF)
    fz_foil, my_foil = eval_craft_calm_tare(craft_bins, foil_craft, u_inf=U_INF)
    print(
        f"  Calm Hydrostatic Buoyancy: exact Wigley = {hyd['weight_N']:.2f} N | "
        f"bare two-level = {fz_bare:.2f} N (err {(fz_bare / hyd['weight_N'] - 1.0) * 100.0:+.2f}%) | "
        f"with H105 T-foil+strut = {fz_foil:.2f} N (dFz = {fz_foil - fz_bare:+.2f} N)"
    )
    assert abs(fz_bare / hyd["weight_N"] - 1.0) < 0.05, f"Bare two-level Wigley buoyancy error too high: {fz_bare}"
    if with_foils:
        assert fz_foil > fz_bare + 5.0, f"Expected submerged T-foil + strut to displace water: {fz_foil} vs {fz_bare}"

    # 10-step C99 vs Metal parity on the selected craft configuration (with_foils or bare)
    target_craft = foil_craft if with_foils else bare_craft
    stf = stf_strip_theory_rao(1.25, B_h=B_WIGLEY, chine=0.0)
    if backend == "both":
        print(f"  Running 10-step C99 vs Apple Metal GPU parity ({'Wigley + H105 T-foil & strut' if with_foils else 'bare two-level Wigley'})...")
        in_p = os.path.join(get_build_dir(), "craft_parity_in.bin")
        out_c = os.path.join(get_build_dir(), "craft_parity_out_c.bin")
        out_m = os.path.join(get_build_dir(), "craft_parity_out_m.bin")
        tr_c = os.path.join(get_build_dir(), "craft_parity_trace_c.csv")
        tr_m = os.path.join(get_build_dir(), "craft_parity_trace_m.csv")
        build_craft_initial_buffer(
            craft_bins, target_craft, in_p,
            w_amp=WAVE_AMP, w_kx=stf["k_rad_per_m"], w_ky=0.0, w_om0=stf["omega0_rad_s"], u_inf=U_INF,
        )
        fz_t, my_t = (fz_foil, my_foil) if with_foils else (fz_bare, my_bare)
        args_p = [
            "10", str(DOF_2DOF_HEAVE_PITCH),
            f"{hyd['mass_kg']:.6f}", f"{hyd['I44_kgm2']:.6f}", f"{hyd['I55_kgm2']:.6f}", f"{hyd['I66_kgm2']:.6f}",
            f"{stf['omega_e_rad_s']:.6f}", "0.0", f"{DEFAULT_ACC_FILTER_GAMMA_2DOF:.6f}",
            "0.0", f"{fz_t:.6f}", f"{my_t:.6f}", "0", "0",
        ]
        res_c = subprocess.run([craft_bins["fsi_c"], in_p, out_c, *args_p, tr_c, "0.0", target_craft], check=True, capture_output=True, text=True)
        res_m = subprocess.run(
            [craft_bins["fsi_metal"], craft_bins["pipe_metal_shader"], in_p, out_m, *args_p, tr_m, "0.0", target_craft],
            check=True, capture_output=True, text=True,
        )
        arr_c = np.fromfile(out_c, dtype=np.float32)[:state_floats].reshape((n_cells, CELL_FLOATS))
        arr_m = np.fromfile(out_m, dtype=np.float32)[:state_floats].reshape((n_cells, CELL_FLOATS))
        assert np.all(np.isfinite(arr_c)) and np.all(np.isfinite(arr_m)), "Non-finite state in craft parity run!"
        max_kin = float(np.max(np.abs(arr_c[:, :11] - arr_m[:, :11])))
        max_p = float(np.max(np.abs(arr_c[:, 11] - arr_m[:, 11])))
        print(f"    C99  : {res_c.stdout.strip()}")
        print(f"    Metal: {res_m.stdout.strip()}")
        print(f"    Parity (10 steps = {10 * DISPATCHES_PER_STEP} dispatches): max|alpha,chi,u|={max_kin:.3e}, max|p_rgh|={max_p:.3e} Pa")
        assert max_kin < 1e-4 and max_p < 0.15, f"Craft C99/Metal parity exceeded tolerance: {max_kin}, {max_p}"

    # Forward calm-water towing A/B comparison (bare two-level Wigley vs Wigley + H105 T-foil & strut)
    t_sim = steps * DT
    travel_L = U_INF * t_sim / L_HULL

    def run_case(label, craft_path, fz_t, my_t):
        in_b = os.path.join(get_build_dir(), f"craft_smoke_{label}_in.bin")
        out_b = os.path.join(get_build_dir(), f"craft_smoke_{label}_out.bin")
        tr_b = os.path.join(get_build_dir(), f"craft_smoke_{label}_trace.csv")
        build_craft_initial_buffer(
            craft_bins, craft_path, in_b,
            w_amp=0.0, w_kx=stf["k_rad_per_m"], w_ky=0.0, w_om0=stf["omega0_rad_s"], u_inf=U_INF,
        )
        common = [
            str(steps), str(DOF_2DOF_HEAVE_PITCH),
            f"{hyd['mass_kg']:.6f}", f"{hyd['I44_kgm2']:.6f}", f"{hyd['I55_kgm2']:.6f}", f"{hyd['I66_kgm2']:.6f}",
            f"{stf['omega_e_rad_s']:.6f}", "0.0", f"{DEFAULT_ACC_FILTER_GAMMA_2DOF:.6f}",
            "0.0", f"{fz_t:.6f}", f"{my_t:.6f}", "0", "10", tr_b, "0.0", craft_path,
        ]
        cmd = (
            [craft_bins["fsi_metal"], craft_bins["pipe_metal_shader"], in_b, out_b, *common]
            if use_metal else [craft_bins["fsi_c"], in_b, out_b, *common]
        )
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        raw = np.fromfile(out_b, dtype=np.float32)[:state_floats].reshape((n_cells, CELL_FLOATS))
        assert np.all(np.isfinite(raw)), f"Non-finite float in craft smoke run ({label})"
        rows = read_trace_csv(tr_b)
        tail = rows[max(0, len(rows) // 2) :]
        fx_mean = float(np.mean([r["fx"] for r in tail]))
        fz_mean = float(np.mean([r["fz"] - fz_t for r in tail]))
        z_mean_mm = float(np.mean([r["z_cg"] * 1000.0 for r in tail]))
        z_end_mm = float(rows[-1]["z_cg"] * 1000.0)
        pitch_mean_deg = float(np.mean([math.degrees(r["pitch"]) for r in tail]))
        pitch_end_deg = float(math.degrees(rows[-1]["pitch"]))
        perf = parse_perf_line(res.stdout)
        if perf["clamp_hits_total"] > 0:
            raise RuntimeError(f"Craft smoke run ({label}) hit position/attitude limits: {res.stderr.strip()}")
        if perf["wall_hits"] > 0:
            raise RuntimeError(f"Craft smoke run ({label}) touched a tank wall: {res.stderr.strip()}")
        return dict(
            fx_mean=fx_mean,
            fz_net_mean=fz_mean,
            z_mean_mm=z_mean_mm,
            z_end_mm=z_end_mm,
            pitch_mean_deg=pitch_mean_deg,
            pitch_end_deg=pitch_end_deg,
            perf=perf,
            stdout=res.stdout.strip(),
        )

    print(
        f"\n  Running {steps}-step ({t_sim:.2f} s, {travel_L:.2f} L_hull) calm-water Fr=0.20 towing comparison "
        f"({'Metal GPU' if use_metal else 'C99'}, free heave+pitch; means over last half)..."
    )
    if steps < 400:
        print(f"    Note: {steps} steps ({t_sim:.2f} s) is a short start-up transient smoke run (use --craft-steps 1000 on Metal for steady comparison).")
    res_bare = run_case("bare", bare_craft, fz_bare, my_bare)
    print(
        f"    Bare Two-Level Wigley IV     : F_x = {res_bare['fx_mean']:7.3f} N, "
        f"heave = {res_bare['z_mean_mm']:+6.2f} mm (end {res_bare['z_end_mm']:+6.2f}), "
        f"pitch = {res_bare['pitch_mean_deg']:+6.3f} deg (end {res_bare['pitch_end_deg']:+6.3f}) | {res_bare['stdout']}"
    )
    if with_foils:
        res_foil = run_case("tfoil", foil_craft, fz_foil, my_foil)
        print(
            f"    Wigley + H105 T-Foil & Strut : F_x = {res_foil['fx_mean']:7.3f} N ({res_foil['fx_mean'] - res_bare['fx_mean']:+.3f} N), "
            f"heave = {res_foil['z_mean_mm']:+6.2f} mm (end {res_foil['z_end_mm']:+6.2f}), "
            f"pitch = {res_foil['pitch_mean_deg']:+6.3f} deg (end {res_foil['pitch_end_deg']:+6.3f}) | {res_foil['stdout']}"
        )
        assert res_foil["fx_mean"] > res_bare["fx_mean"] + 2.0, (
            f"Expected H105 T-foil & strut to add measurable hydrodynamic drag: {res_foil['fx_mean']} vs {res_bare['fx_mean']}"
        )
        assert abs(res_foil["z_mean_mm"] - res_bare["z_mean_mm"]) > 0.1 or abs(res_foil["pitch_mean_deg"] - res_bare["pitch_mean_deg"]) > 0.01, (
            "Expected T-foil lift/moment to alter dynamic heave/pitch response"
        )
    print("  PASS: Forward 6-DOF hybrid two-level craft (`sk0_sdf_two_level_craft`) comparison verified (0 faults, 0 NaNs)!")


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile-only", action="store_true", help="Compile binaries, run 6-DOF SDF vs Voxel benchmark & 10-step C99 smoke test")
    ap.add_argument("--run-gpu", action="store_true", help="Run 6-DOF C99 vs Metal parity + full 15-run Apple Metal GPU wave-tank & 6-DOF basin campaign")
    ap.add_argument("--skip-compile", action="store_true", help="Reuse existing digest-verified compiled binaries in the build directory")
    ap.add_argument("--max-vol-drift", type=float, default=0.05, help="Fail if |dV/V0| exceeds this relative threshold")
    ap.add_argument(
        "--acc-filter-gamma",
        type=float,
        default=None,
        help=(
            "Low-pass acceleration filter factor gamma in (0, 1] (1.0 disables artificial filtering; "
            f"default uses mode-specific stability values {DEFAULT_ACC_FILTER_GAMMA_2DOF} for 2/3-DOF "
            f"and {DEFAULT_ACC_FILTER_GAMMA_6DOF} for 6-DOF, recorded with analytical damping bias in JSON)"
        ),
    )
    ap.add_argument(
        "--use-explicit-weight",
        action="store_true",
        help="Apply analytical weight -m*g directly (fz_tare=m*g, mx_tare=my_tare=0) instead of calm-water hydrostatic tares",
    )
    ap.add_argument(
        "--settle-tol",
        type=float,
        default=DEFAULT_SETTLE_TOL,
        help=f"Relative period-to-period amplitude settling tolerance in (0, 1) (default {DEFAULT_SETTLE_TOL})",
    )
    ap.add_argument(
        "--max-sim-time-2dof",
        type=float,
        default=DEFAULT_MAX_SIM_TIME_2DOF_S,
        help=f"Maximum simulation time cap [s] for 2-DOF head-wave & flared-chine runs (default {DEFAULT_MAX_SIM_TIME_2DOF_S})",
    )
    ap.add_argument(
        "--max-sim-time-6dof",
        type=float,
        default=DEFAULT_MAX_SIM_TIME_6DOF_S,
        help=f"Maximum simulation time cap [s] for 6-DOF directional oblique/beam runs (default {DEFAULT_MAX_SIM_TIME_6DOF_S})",
    )
    ap.add_argument(
        "--write-metal-snapshot",
        action="store_true",
        help="Overwrite tracked lam_seakeeping/generated_seakeeping_pipeline.metal during compilation (off by default)",
    )
    ap.add_argument(
        "--two-level-craft",
        action="store_true",
        help="Opt-in: compile & run forward 6-DOF seakeeping with `sk0_sdf_two_level_craft` (two-level SDFBrick Wigley hull; default OFF)",
    )
    ap.add_argument(
        "--with-foils",
        action="store_true",
        help="Opt-in: attach submerged analytic 3D H105 T-foil & vertical strut to the two-level craft (implies --two-level-craft; default OFF)",
    )
    ap.add_argument(
        "--craft-steps",
        type=int,
        default=None,
        help="Number of towing steps for --two-level-craft / --with-foils comparison (default: 1000 [5.0 s, 1.81 L_hull] on Metal, 80 [0.4 s smoke] on C99)",
    )
    ap.add_argument(
        "--calm-delft",
        action="store_true",
        help="Opt-in: compile & run the Delft-scale open-water calm-drag benchmark (delft553k: 160x96x36, W=4.80 m, h=1.40 m, dx=5 cm) on Metal GPU",
    )
    ap.add_argument(
        "--delft-duration",
        type=float,
        default=15.0,
        help="Simulation duration [s] for --calm-delft benchmark (default: 15.0 s, reporting 1-s means and 8-15 s steady mean)",
    )
    ap.add_argument("--craft-backend", default="both", choices=["c", "metal", "both"], help="Backend for two-level craft smoke test (default: both)")
    ap.add_argument(
        "--turb",
        default="sa",
        choices=["sa", "sst"],
        help="Turbulence closure for seakeeping momentum stage: 'sa' (sk2_mom_sa_predict) or 'sst' (sk2_mom_sst_predict, Menter 2003 k-omega SST)",
    )
    return ap


def run_calm_delft_benchmark(duration_s=15.0, skip_compile=False, use_explicit_weight=False, acc_filter_gamma=None):
    """Reproducible Delft-scale open-water calm-drag benchmark for Journée (1992) Wigley IV at Fr = 0.20."""
    gamma_2dof = (
        validate_acc_filter_gamma(acc_filter_gamma)
        if acc_filter_gamma is not None
        else DEFAULT_ACC_FILTER_GAMMA_2DOF
    )
    existing_d = {"delft": load_existing_bins_for_grid(GRID_DELFT)}
    if skip_compile and bins_match_digest(existing_d):
        delft_bins = existing_d["delft"]
    else:
        delft_bins = compile_fsi_binaries_for_grid(GRID_DELFT, copy_shader=False)

    hyd = exact_hull_hydrostatics(L_HULL, B_WIGLEY, T_DRAFT, 0.0)
    eq = resolve_gravity_tares(
        hyd,
        eval_calm_hydrostatic_tare_6dof(
            delft_bins["sk6_bench_c"], B_WIGLEY, 0.0, u_inf=U_INF, grid=GRID_DELFT, bc_mode="basin_stokes_4wall"
        ),
        use_explicit_weight=use_explicit_weight,
    )
    steps = int(round(duration_s / DT))
    build_dir = get_build_dir()
    in_p = os.path.join(build_dir, "calm_delft_in.bin")
    out_p = os.path.join(build_dir, "calm_delft_out.bin")
    tr_p = os.path.join(build_dir, "calm_delft_trace.csv")
    build_initial_tank_buffer(
        in_p, w_amp=0.0, w_kx=1.6755, w_ky=0.0, w_om0=4.02,
        u_inf=U_INF, B_h=B_WIGLEY, chine=0.0,
        grid=GRID_DELFT, bc_mode="basin_stokes_4wall",
    )
    cmd = [
        delft_bins["fsi_metal"], delft_bins["pipe_metal_shader"], in_p, out_p,
        str(steps), str(DOF_2DOF_HEAVE_PITCH),
        f"{hyd['mass_kg']:.6f}", f"{hyd['I44_kgm2']:.6f}", f"{hyd['I55_kgm2']:.6f}", f"{hyd['I66_kgm2']:.6f}",
        "5.840000", "0.000000", f"{gamma_2dof:.6f}", "0.000000",
        f"{eq['fz_tare_N']:.6f}", f"{eq['my_tare_Nm']:.6f}", "0", "25", tr_p, f"{eq['mx_tare_Nm']:.6f}",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    perf = parse_perf_line(res.stdout)
    rows = read_trace_csv(tr_p)
    win_start = max(0, int(round(min(8.0, 0.5 * duration_s) / DT)))
    tail = rows[win_start:]
    fx_mean = float(np.mean([r["fx"] for r in tail]))
    fx_std = float(np.std([r["fx"] for r in tail]))
    fy_mean = float(np.mean([r["fy"] for r in tail]))
    squat_mm = float(np.mean([r["z_cg"] * 1e3 for r in tail]))
    trim_deg = float(np.mean([math.degrees(r["pitch"]) for r in tail]))
    one_s = [
        (s, s + 1, round(float(np.mean([r["fx"] for r in rows[s * 200:(s + 1) * 200]])), 3))
        for s in range(len(rows) // 200)
    ]
    print(
        f"\n=== Delft-Scale Calm-Water Benchmark ({GRID_DELFT['tag']}: {GRID_DELFT['nx']}x{GRID_DELFT['ny']}x{GRID_DELFT['nz']}, "
        f"W=4.80 m, h=1.40 m, dx=5 cm, free heave/pitch, {duration_s:.1f} s) ==="
    )
    print(f"  GPU: {perf['gpu_ms']/1e3:.2f} s ({perf['ms_per_step']:.2f} ms/step), fault={perf.get('fault')}")
    print("  1-s windowed Fx means (N): " + ", ".join(f"{a}-{b}s: {v:.2f}" for a, b, v in one_s))
    print(
        f"  Long-window mean ({win_start*DT:.1f}-{duration_s:.1f} s): "
        f"Fx = {fx_mean:.3f} +- {fx_std:.3f} N ({fx_mean/5.30:.2f}x Journée EFD 5.30 N), "
        f"Fy = {fy_mean:+.6f} N, squat = {squat_mm:+.2f} mm, trim = {trim_deg:+.3f} deg"
    )
    return {"grid": GRID_DELFT, "perf": perf, "fx_mean_N": fx_mean, "fx_std_N": fx_std, "fy_mean_N": fy_mean,
            "squat_mm": squat_mm, "trim_deg": trim_deg, "one_s_means": one_s}


def main():
    global TURB_MODEL, SCHEDULE
    ap = build_arg_parser()
    args = ap.parse_args()
    TURB_MODEL = args.turb
    SCHEDULE = (
        f"sk0_sdf_hull:1,{_mom_stage_for_turb(TURB_MODEL)}:1,sk3_prgh_rhs_init:1,"
        f"sk4_prgh_poisson:{N_POISSON_SWEEPS},sk5_vof_vel_step:1"
    )
    if args.acc_filter_gamma is not None:
        try:
            validate_acc_filter_gamma(args.acc_filter_gamma)
        except ValueError as exc:
            ap.error(str(exc))
    try:
        validate_settle_tol(args.settle_tol)
    except ValueError as exc:
        ap.error(str(exc))
    if args.max_sim_time_2dof <= 0.0 or args.max_sim_time_6dof <= 0.0:
        ap.error("--max-sim-time-2dof and --max-sim-time-6dof must be positive")

    if args.calm_delft:
        run_calm_delft_benchmark(
            duration_s=args.delft_duration,
            skip_compile=args.skip_compile,
            use_explicit_weight=args.use_explicit_weight,
            acc_filter_gamma=args.acc_filter_gamma,
        )
        if not (args.compile_only or args.run_gpu):
            return

    if args.two_level_craft or args.with_foils:
        existing_craft = load_existing_craft_bins(GRID_HEAD)
        if args.skip_compile and craft_bins_match_digest(existing_craft):
            craft_bins = existing_craft
        else:
            craft_bins = compile_craft_fsi_binaries_for_grid(GRID_HEAD)
        run_two_level_craft_smoke(
            craft_bins,
            with_foils=args.with_foils,
            steps=args.craft_steps,
            backend=args.craft_backend,
        )
        if not (args.compile_only or args.run_gpu):
            return

    existing = load_existing_bins()
    if args.skip_compile and bins_match_digest(existing):
        all_bins = existing
    else:
        all_bins = compile_all_fsi_binaries(write_metal_snapshot=args.write_metal_snapshot)

    print("\n=== Benchmarking Analytic SE(3) SDF Smooth Cut-Cell vs. Binary Voxel 6-DOF Hydrostatics (102,400-Cell 3D Grid) ===")
    cutcell_bench = benchmark_sdf_cutcell_vs_voxel(all_bins["head"]["sk6_bench_c"])
    print(
        f"  Exact Archimedes Buoyancy: {cutcell_bench['exact_buoyancy_N']:.2f} N | "
        f"Exact C33: {cutcell_bench['exact_C33_N_per_m']:.1f} N/m | "
        f"Exact C44: {cutcell_bench['exact_C44_Nm_per_rad']:.2f} N*m/rad | "
        f"Exact C55: {cutcell_bench['exact_C55_Nm_per_rad']:.1f} N*m/rad"
    )
    sc = cutcell_bench["sdf_cutcell"]
    bv = cutcell_bench["binary_voxel"]
    print(
        f"  Analytic SDF Cut-Cell: Fz = {sc['calm_buoyancy_N']:.2f} N ({sc['buoyancy_rel_err_pct']:+.2f}%), "
        f"C44(5 deg roll) = {sc['roll_restoring_C44_Nm_per_rad']:.2f} N*m/rad, spurious Fy = {sc['spurious_fy_at_5deg_roll_N']:+.4f} N, "
        f"spurious Fx(3 deg pitch) = {sc['spurious_fx_at_3deg_pitch_N']:+.4f} N, "
        f"sub-cell C33 in [{sc['C33_min_N_per_m']:.0f}, {sc['C33_max_N_per_m']:.0f}] N/m"
    )
    print(
        f"  Binary Voxel Staircase: Fz = {bv['calm_buoyancy_N']:.2f} N ({bv['buoyancy_rel_err_pct']:+.2f}%), "
        f"C44(5 deg roll) = {bv['roll_restoring_C44_Nm_per_rad']:.2f} N*m/rad, spurious Fy = {bv['spurious_fy_at_5deg_roll_N']:+.4f} N, "
        f"spurious Fx(3 deg pitch) = {bv['spurious_fx_at_3deg_pitch_N']:+.4f} N, "
        f"sub-cell C33 in [{bv['C33_min_N_per_m']:.0f}, {bv['C33_max_N_per_m']:.0f}] N/m"
    )

    if args.compile_only and not args.run_gpu:
        print("\n=== Running 10-Step Coupled Full 6-DOF Oblique-Wave FSI C99 Smoke Test ===")
        run_c_smoke_or_parity(
            all_bins["basin"],
            run_metal=False,
            max_vol_drift=args.max_vol_drift,
            acc_filter_gamma=args.acc_filter_gamma,
            use_explicit_weight=args.use_explicit_weight,
        )
    if args.run_gpu:
        run_full_gpu_campaign(
            all_bins,
            cutcell_bench,
            max_vol_drift=args.max_vol_drift,
            acc_filter_gamma=args.acc_filter_gamma,
            use_explicit_weight=args.use_explicit_weight,
            settle_tol=args.settle_tol,
            max_sim_time_2dof=args.max_sim_time_2dof,
            max_sim_time_6dof=args.max_sim_time_6dof,
        )


if __name__ == "__main__":
    main()
