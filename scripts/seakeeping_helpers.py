#!/usr/bin/env python3
"""Shared seakeeping helpers, 6-DOF STF strip-theory reference, Wigley Model IV brick builder,
and Apple Metal implicit-FSI host templates for stretched `lam_seakeeping` (`SkSCell`, 20 floats/cell)."""
from __future__ import annotations

import cmath
import math
import os
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import irregular_sea
from interfoam_helpers import pack_two_level_dims_f32, pack_two_level_geom_f32
from sdf_brick_py import build_two_level_brick_py

ROOT = os.path.dirname(SCRIPT_DIR)
SK_DIR = os.path.join(ROOT, "lam_seakeeping")
CORPUS = os.path.join(SK_DIR, "seakeeping.lay")

# Stretched seakeeping buffer layout: 20 floats/cell (`SkSCell`) + 34 dims/cfg floats + 161 irregular-sea floats.
CELL_FLOATS = 20
CFG_TAIL_FLOATS = 34
TAIL_FLOATS = CFG_TAIL_FLOATS + irregular_sea.SEA_TAIL_FLOATS
SK6_OUT_FLOATS = 8

SK_STRETCHED_STAGES = [
    "sk2_stretched_mom_sst_hybrid_predict",
    "sk3_stretched_prgh_rhs_init",
    "sk4_stretched_prgh_mg",
    "sk5_stretched_vof_vel_step",
    "sk6_stretched_forces_moments_hybrid",
]

# Physical constants and Journée (1992) Wigley Hull IV principal particulars
GRAV = 9.81
RHO_W = 1000.0
DT = 0.005
WATER_DEPTH_H = 0.55
L_HULL = 3.00
B_WIGLEY = 0.60
T_DRAFT = 0.1875
F_DECK = 0.160
FROUDE = 0.20
U_INF = FROUDE * math.sqrt(GRAV * L_HULL)  # 1.08499 m/s
OMEGA_MOOR_6DOF = 1.15

POS_LIMITS_M = (0.35, 0.45, 0.14)
ANG_LIMITS_RAD = (math.pi / 4.0, math.pi / 4.0, math.pi / 2.0)

# Journée (1992) Model IV exact particulars (a2 = 0.2, freshwater rho = 1000 kg/m^3, g = 9.81 m/s^2)
L_M4 = 3.000
B_M4 = 0.600
T_M4 = 0.1875
F_M4 = 0.160
A2_M4 = 0.2
VOL_M4 = (104.0 / 225.0) * L_M4 * B_M4 * T_M4  # 0.156000 m^3
AWP_M4 = (52.0 / 75.0) * L_M4 * B_M4            # 1.248000 m^2
MASS_M4 = RHO_W * VOL_M4                        # 156.0 kg
KYY_M4 = 0.25 * L_M4                            # 0.75 m
I55_M4 = MASS_M4 * (KYY_M4 ** 2)                # 87.75 kg*m^2
I44_M4 = MASS_M4 * ((0.35 * B_M4) ** 2)
I66_M4 = I55_M4
_IL_M4 = B_M4 * (L_M4 ** 3) * (1.0 / 30.0 + A2_M4 / 70.0)


def write_stretched_hull_bin(path: str, brick: dict, demi_off: float = 0.0) -> None:
    """Serialize a two-level SDF brick for `sk0_sdf_stretched_two_level_hull`."""
    with open(path, "wb") as f:
        np.array(
            [len(brick["pool_f32"]), len(brick["slots"]), len(brick["coarse_f32"])],
            dtype=np.int32,
        ).tofile(f)
        brick["pool_f32"].astype(np.float32).tofile(f)
        brick["slots"].astype(np.float32).tofile(f)
        brick["coarse_f32"].astype(np.float32).tofile(f)
        np.array(pack_two_level_dims_f32(brick), dtype=np.float32).tofile(f)
        np.array(pack_two_level_geom_f32(brick), dtype=np.float32).tofile(f)
        np.array([float(demi_off)], dtype=np.float32).tofile(f)


def exact_hull_hydrostatics(L_h, B_h, T_h, chine):
    vol = L_h * B_h * T_h * (4.0 / 9.0 - chine / 9.0)
    mass = RHO_W * vol
    weight_N = mass * GRAV
    awp = (2.0 / 3.0) * L_h * B_h
    c33 = RHO_W * GRAV * awp

    z_b = -T_h * (3.0 - chine) / (2.0 * (4.0 - chine))
    ixx_wp = (4.0 / 105.0) * L_h * (B_h ** 3)
    bm_t = ixx_wp / vol
    gm_t = z_b + bm_t
    c44 = RHO_W * GRAV * vol * gm_t

    iyy_wp = (1.0 / 30.0) * B_h * (L_h ** 3)
    c55 = RHO_W * GRAV * (iyy_wp + vol * z_b)

    i44 = mass * ((0.35 * B_h) ** 2)
    i55 = mass * ((0.25 * L_h) ** 2)
    i66 = mass * ((0.25 * L_h) ** 2)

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


def acc_filter_damping_bias(omega_n, dt, gamma):
    """First-order pure-restoring-force estimate of damping shift for causal acceleration filtering."""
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


def _stf_heave_pitch_core(lam_over_L, B_h, chine, u0, h, kx_factor=1.0, clamp_ome=False, on_station=None):
    lam = lam_over_L * L_HULL
    k = 2.0 * math.pi / lam
    kx = k * kx_factor
    om0 = math.sqrt(GRAV * k * math.tanh(k * h))
    ome = max(0.25, om0 + kx * u0) if clamp_ome else (om0 + kx * u0)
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
    sections_35 = []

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
        a33 = a33_inf * (0.78 + 0.35 * math.exp(-1.8 * ke * b))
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
        sm3 = (math.cosh(k * max(h - d_eff, 0.0)) / math.cosh(k * h)) * (math.sin(kb) / kb)
        phase_x = cmath.exp(1j * kx * x)
        f3_fk = c33 * sm3
        f3_df = (-om0 * om0 * a33 - 1j * om0 * b33) * sm3
        F3 += (f3_fk + f3_df) * phase_x * dx_s
        F5 += -(x - (1j * u0 / ome)) * f3_df * phase_x * dx_s - x * f3_fk * phase_x * dx_s
        sections_35.append((x, sm3, b33))
        if on_station is not None:
            on_station(x, xi, b, sm3, phase_x, dx_s, hyd)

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

    raw_vert = 0.0
    for (x, sm3, b33) in sections_35:
        v_body = -1j * ome * z3_hat + 1j * ome * x * th_hat - u0 * th_hat
        v_wave = -1j * om0 * sm3 * cmath.exp(1j * kx * x)
        raw_vert += (k / (2.0 * ome)) * b33 * (abs(v_body - v_wave) ** 2) * dx_s

    return {
        "lam": lam, "k": k, "kx": kx, "om0": om0, "ome": ome, "ke": ke,
        "sig_s": sig_s, "hyd": hyd, "B33": B33, "dx_s": dx_s,
        "z3_hat": z3_hat, "th_hat": th_hat, "raw_vert": raw_vert,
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
    """64-bit 6-DOF Directional Salvesen-Tuck-Faltinsen (1970) Linear Strip Theory."""
    alpha_w = math.radians(180.0 - beta_deg)
    ca = math.cos(alpha_w)
    sa = math.sin(alpha_w)
    lam = lam_over_L * L_HULL
    k = 2.0 * math.pi / lam
    kx = k * ca
    ky = k * sa
    om0 = math.sqrt(GRAV * k * math.tanh(k * h))
    ome = max(0.25, om0 + kx * u0)
    ke = (ome * ome) / GRAV
    sig_s = 2.0 / 3.0 - chine / 6.0

    acc = {"A22": 0.0, "B22": 0.0, "A66_0": 0.0, "B66_0": 0.0, "F1": 0j, "F2": 0j, "F4": 0j, "F6": 0j}
    sections_24 = []

    def _accum_oblique(x, xi, b, sm3, phase_x, dx_s, hyd):
        area_s = 2.0 * b * T_DRAFT * sig_s
        acc["F1"] += (-1j * kx) * (RHO_W * GRAV * area_s * sm3) * 1.08 * phase_x * dx_s
        a22_inf = 0.5 * math.pi * RHO_W * (T_DRAFT ** 2) * (0.72 + 0.35 * sig_s) * (1.0 - 0.15 * xi * xi)
        a22 = a22_inf * (0.82 + 0.25 * math.exp(-1.5 * ke * T_DRAFT))
        a_bar2 = 1.85 * (1.0 - math.exp(-ke * T_DRAFT)) * abs(math.cos(min(ke * b, 1.05)))
        b22 = (RHO_W * (GRAV ** 2) / (ome ** 3)) * (a_bar2 ** 2)
        acc["A22"] += a22 * dx_s
        acc["B22"] += b22 * dx_s
        acc["A66_0"] += a22 * x * x * dx_s
        acc["B66_0"] += b22 * x * x * dx_s

        kyb = abs(ky * b)
        sinc_kyb = (math.sin(kyb) / kyb) if kyb > 1e-6 else 1.0
        sm2 = (math.cosh(k * max(h - 0.5 * T_DRAFT, 0.0)) / math.cosh(k * h)) * sinc_kyb
        f2_fk = (1j * ky) * (RHO_W * GRAV * area_s) * sm2
        f2_df = (1j * ky) * (om0 * om0 * a22 + 1j * om0 * b22) * sm2
        acc["F2"] += (f2_fk + f2_df) * phase_x * dx_s
        acc["F6"] += (x - (1j * u0 / ome)) * f2_df * phase_x * dx_s + x * f2_fk * phase_x * dx_s
        c44_sec = RHO_W * GRAV * ((2.0 / 3.0) * (b ** 3) + area_s * hyd["z_B_m"])
        acc["F4"] += ((1j * ky) * c44_sec * sm2 - (-0.42 * T_DRAFT) * f2_df) * phase_x * dx_s
        sections_24.append((x, sm2, b22))

    core = _stf_heave_pitch_core(
        lam_over_L, B_h, chine, u0, h, kx_factor=ca, clamp_ome=True, on_station=_accum_oblique
    )
    hyd = core["hyd"]
    M_u = hyd["mass_kg"]
    I44_u = hyd["I44_kgm2"]
    I66_u = hyd["I66_kgm2"]
    C44_u = hyd["C44_Nm_per_rad"]
    B33 = core["B33"]
    dx_s = core["dx_s"]
    z3_hat = core["z3_hat"]
    th_hat = core["th_hat"]
    A22, B22, A66_0, B66_0 = acc["A22"], acc["B22"], acc["A66_0"], acc["B66_0"]
    F1, F2, F4, F6 = acc["F1"], acc["F2"], acc["F4"], acc["F6"]

    A11 = 0.08 * M_u
    C11 = 1.25 * M_u * (omega_moor ** 2) if omega_moor > 0.0 else 0.0
    B11 = 2.0 * 0.40 * math.sqrt(max(1.25 * M_u * C11, 0.0)) + 0.06 * B33
    x1_hat = F1 / (-ome * ome * (M_u + A11) - 1j * ome * B11 + C11)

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

    A44 = (0.18 + 0.06 * chine) * I44_u
    om_n4 = math.sqrt(max(C44_u, 1e-6) / (I44_u + A44))
    zeta_visc_chine = 0.055 + 0.075 * chine + 0.030 * (u0 / max(U_INF, 0.1))
    B44_rad = (0.045 * B22) * (B_h ** 2)
    B44_tot = B44_rad + 2.0 * zeta_visc_chine * (I44_u + A44) * om_n4
    F4_coupled = F4 + (-0.22 * T_DRAFT) * (ome * ome * A22) * y2_hat
    phi_hat = F4_coupled / (-ome * ome * (I44_u + A44) - 1j * ome * B44_tot + C44_u)

    raw_lat = 0.0
    for (x, sm2, b22) in sections_24:
        v_lat_b = -1j * ome * (y2_hat + x * psi_hat - 0.35 * T_DRAFT * phi_hat)
        v_lat_w = (sa * om0 * sm2) * cmath.exp(1j * kx * x)
        raw_lat += (k / (2.0 * ome)) * b22 * (abs(v_lat_b - v_lat_w) ** 2) * dx_s

    raw_total_per_A2 = core["raw_vert"] + 0.65 * raw_lat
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
    const int stride_f = 20;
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
                const float bc = cells[stride_f * idx + 2];
                if (bc <= -1.75f || bc > -1.125f || cells[stride_f * (idx + inward) + 2] <= -1.125f) continue;
                const float g = cells[stride_f * idx + 3] / dx - 0.5f;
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

typedef struct {
    double pos[3];
    double quat[4];
    double vel[3];
    double omega[3];
    double acc_eff[3];
    double alpha_b_eff[3];
    int clamp_hits[6];
    double k_munk_nm_per_rad;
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

        double k_xy = (omega_moor > 0.0) ? (1.25 * mass_kg * omega_moor * omega_moor) : 0.0;
        double c_xy = (omega_moor > 0.0) ? (2.0 * 0.42 * sqrt(1.25 * mass_kg * k_xy)) : 0.0;
        double k_psi_eff = (omega_moor > 0.0) ? (1.25 * inertia_b[2] * omega_moor * omega_moor) : 0.0;
        double k_munk = (omega_moor > 0.0 && st->k_munk_nm_per_rad > 0.0) ? st->k_munk_nm_per_rad : 0.0;
        double k_psi = k_psi_eff + k_munk;
        double c_psi = (omega_moor > 0.0) ? (2.0 * 0.42 * sqrt(1.25 * inertia_b[2] * k_psi_eff)) : 0.0;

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

        double R[3][3];
        quat_to_rot_matrix(st->quat, R);
        double wb[3] = {0.0, 0.0, 0.0};
        double mb[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < 3; a++) {
            wb[a] = R[0][a] * st->omega[0] + R[1][a] * st->omega[1] + R[2][a] * st->omega[2];
            mb[a] = R[0][a] * m_world[0]   + R[1][a] * m_world[1]   + R[2][a] * m_world[2];
            if (!(dof_mask & (1 << (3 + a)))) wb[a] = 0.0;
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
        if (ang_clamped) euler_zyx_to_quat(ang_new[0], ang_new[1], ang_new[2], st->quat);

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
"""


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


def _compile_stretched_sk0_module(lam_bin: str, n_cells: int, kdir: str) -> dict:
    """Compile `sk0_sdf_stretched_two_level_hull` into a Metal module object for 2-DOF FSI."""
    import subprocess
    from lam_sim import (
        _clang_cmd,
        _patch_metal_driver_for_batching,
        count_leaves,
        emit_embedded_msl_source,
        emit_read_val,
        parse_c_abi,
        parse_metal_abi,
    )

    os.makedirs(kdir, exist_ok=True)
    subprocess.run(
        [
            lam_bin, "compile",
            "-corpus", CORPUS,
            "-entry", "sk0_sdf_stretched_two_level_hull",
            "-dims", f"N={n_cells},P=1024,S=64,C=420",
            "-out", kdir,
        ],
        check=True,
    )
    m_abi, m_driver = parse_metal_abi(kdir)
    c_abi = parse_c_abi(kdir)
    meta_leaves = sum(count_leaves(p.c_type, c_abi.structs) for p in c_abi.inputs[4:7])
    patched = _patch_metal_driver_for_batching(m_driver, m_abi.fn_name)
    n_psos = max(1, len(m_abi.pso_names))
    m_mod = [
        patched,
        *emit_embedded_msl_source(m_abi.metal_path, var_prefix="_lam_msl_sk0s"),
        f"static id<MTLComputePipelineState> _sk0s_psos[{n_psos}];",
        "static int32_t _sk0s_P = 0, _sk0s_S = 0, _sk0s_C = 0;",
        "static id<MTLBuffer> _sk0s_pool = nil;",
        "static id<MTLBuffer> _sk0s_slots = nil;",
        "static id<MTLBuffer> _sk0s_coarse = nil;",
        f"static {m_abi.inputs[4].c_type} _sk0s_bdims;",
        f"static {m_abi.inputs[5].c_type} _sk0s_bgeom;",
        f"static {m_abi.inputs[6].c_type} _sk0s_demi;",
        "",
        "void lam_mod_sk0s_m_init(id<MTLDevice> dev) {",
        "    NSError* err = nil;",
        "    NSString* mslSrc = _lam_msl_sk0s_source();",
        "    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];",
        "#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000",
        "    if (@available(macOS 15.0, *)) { opts.mathMode = MTLMathModeSafe; opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; }",
        "    else { opts.fastMathEnabled = NO; }",
        "#else",
        "    opts.fastMathEnabled = NO;",
        "#endif",
        "    id<MTLLibrary> lib = [dev newLibraryWithSource:mslSrc options:opts error:&err];",
        '    if (!lib) { fprintf(stderr, "Metal lib error: %s\\n", [[err localizedDescription] UTF8String]); exit(5); }',
    ]
    for pi, sn in enumerate(m_abi.pso_names):
        m_mod.append(f'    _sk0s_psos[{pi}] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"{sn}"] error:&err];')
        m_mod.append(f"    if (!_sk0s_psos[{pi}]) exit(6);")
    m_mod.extend([
        "}",
        "void lam_mod_sk0s_m_load(id<MTLDevice> dev, const char* path) {",
        '    FILE* f = fopen(path, "rb");',
        '    if (!f) { fprintf(stderr, "cannot open hull.bin %s\\n", path); exit(11); }',
        "    int32_t hdr[3] = {0, 0, 0};",
        "    if (fread(hdr, sizeof(int32_t), 3, f) != 3) exit(12);",
        "    _sk0s_P = hdr[0]; _sk0s_S = hdr[1]; _sk0s_C = hdr[2];",
        f"    size_t body_n = (size_t)_sk0s_P + (size_t)_sk0s_S + (size_t)_sk0s_C + {meta_leaves}u;",
        "    float* raw = (float*)malloc(body_n * sizeof(float));",
        "    if (!raw || fread(raw, sizeof(float), body_n, f) != body_n) exit(13);",
        "    fclose(f);",
        "    _sk0s_pool = [dev newBufferWithLength:(size_t)(_sk0s_P > 0 ? _sk0s_P : 1) * sizeof(float) options:MTLResourceStorageModeShared];",
        "    _sk0s_slots = [dev newBufferWithLength:(size_t)(_sk0s_S > 0 ? _sk0s_S : 1) * sizeof(int32_t) options:MTLResourceStorageModeShared];",
        "    _sk0s_coarse = [dev newBufferWithLength:(size_t)(_sk0s_C > 0 ? _sk0s_C : 1) * sizeof(float) options:MTLResourceStorageModeShared];",
        "    const float* _rp = raw;",
        "    memcpy([_sk0s_pool contents], _rp, (size_t)_sk0s_P * sizeof(float)); _rp += _sk0s_P;",
        "    int32_t* sp = (int32_t*)[_sk0s_slots contents];",
        "    for (int32_t i = 0; i < _sk0s_S; i++) sp[i] = (int32_t)lroundf(*_rp++);",
        "    memcpy([_sk0s_coarse contents], _rp, (size_t)_sk0s_C * sizeof(float)); _rp += _sk0s_C;",
        "    memset(&_sk0s_bdims, 0, sizeof(_sk0s_bdims));",
        *emit_read_val(m_abi.inputs[4].c_type, "_sk0s_bdims", "_rp", m_abi.structs, "    "),
        "    memset(&_sk0s_bgeom, 0, sizeof(_sk0s_bgeom));",
        *emit_read_val(m_abi.inputs[5].c_type, "_sk0s_bgeom", "_rp", m_abi.structs, "    "),
        "    memset(&_sk0s_demi, 0, sizeof(_sk0s_demi));",
        *emit_read_val(m_abi.inputs[6].c_type, "_sk0s_demi", "_rp", m_abi.structs, "    "),
        "    free(raw);",
        "}",
        "void lam_mod_sk0s_m_encode(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLCommandBuffer>* cb, id<MTLComputeCommandEncoder>* enc, id<MTLBuffer> flt, int32_t dim_N, id<MTLBuffer> state_in, const float* tail_in, id<MTLBuffer> state_out, uint32_t* fault_out) {",
        "    const float* _tp = tail_in + 3;",
        f"    {m_abi.inputs[7].c_type} _cfg; memset(&_cfg, 0, sizeof(_cfg));",
        *emit_read_val(m_abi.inputs[7].c_type, "_cfg", "_tp", m_abi.structs, "    "),
        "    uint32_t _flt = 0u;",
        f"    {m_abi.fn_name}_metal_encode(dev, q, cb, enc, flt, _sk0s_psos, dim_N, _sk0s_P, _sk0s_S, _sk0s_C, state_in, _sk0s_pool, _sk0s_slots, _sk0s_coarse, _sk0s_bdims, _sk0s_bgeom, _sk0s_demi, _cfg, state_out, &_flt);",
        "    if (fault_out) *fault_out |= _flt;",
        "}",
    ])
    m_src = os.path.join(kdir, "mod_sk0s.m")
    m_obj = os.path.join(kdir, "mod_sk0s.o")
    with open(m_src, "w", encoding="utf-8") as f:
        f.write("\n".join(m_mod) + "\n")
    subprocess.run(
        _clang_cmd() + ["-O3", "-fobjc-arc", "-c", "-o", m_obj, m_src],
        check=True,
    )
    return {"m_obj": m_obj}

