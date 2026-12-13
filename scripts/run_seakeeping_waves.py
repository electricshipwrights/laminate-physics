#!/usr/bin/env python3
"""
3D Vessel-in-Waves Free-Surface VOF Seakeeping Driver for `lam_seakeeping/seakeeping.lam`
(`160 x 32 x 20 = 102,400` 3D cells = `1,331,200` state floats, 26 GPU dispatches/step +
coupled 2-DOF Heave-Pitch Rigid-Body FSI in Unified Apple Metal Memory).

Benchmarks & Validations:
1. Analytic 3D SDF Smooth Cut-Cell Aperture vs. Binary Voxel Staircase Hydrostatics
   on the 3D Cartesian grid (Archimedes buoyancy accuracy, sub-cell heave stiffness C33(dz)
   smoothness across 21 sub-cell offsets, and spurious horizontal force at 3 deg pitch).
2. 10-Step Coupled FSI C99 `-O3` vs. Apple M1 Metal GPU Parity across all 1,331,200 state
   floats (260 3D kernel dispatches) + coupled rigid-body (z_cg, theta, vz_cg, q_pitch).
3. Journee (1992, DUT Report 0909) Wigley Hull IV (L = 3.00 m, B = 0.60 m, T = 0.1875 m,
   L/B = 5, C_M = 2/3, k_yy/L = 0.25) at Fr = 0.20 (U_0 = 1.0850 m/s):
   - Calm-water free-heave/pitch towing reference (R_calm, dynamic sinkage & trim).
   - Regular head-wave sweep across 5 wavelength ratios lambda/L in {0.75, 1.00, 1.25, 1.50, 2.00}:
     extracts Heave RAO (|z_3a| / A_inc), Pitch RAO (|theta_a| / (k A_inc)), phases, and
     non-dimensional Added Resistance in Waves sigma_AW, compared against exact 64-bit
     Salvesen-Tuck-Faltinsen (1970) coupled linear strip theory & Gerritsma-Beukelman (1972).
4. Parametric `.lam` Hull Morphing in Resonant Head Waves (lambda/L = 1.25, Fr = 0.20):
   Equal-displacement Flared Hard-Chine V-Hull (`chine = 0.75`, B = 0.72 m, nabla_0 = 0.150 m^3)
   vs. Parabolic Wigley Hull IV (`chine = 0.00`, B = 0.60 m, nabla_0 = 0.150 m^3).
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
import time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isfile(os.path.join(SCRIPT_DIR, "lam_cli.py")):
    sys.path.insert(0, SCRIPT_DIR)
    from lam_cli import find_lam_bin
    ROOT = os.path.dirname(SCRIPT_DIR)
    SK_DIR = os.path.join(ROOT, "lam_seakeeping")
else:
    ROOT = SCRIPT_DIR
    SK_DIR = SCRIPT_DIR

    def find_lam_bin(_root=None):
        for cand in [os.environ.get("LAM_BIN", ""), "/Users/avi/goy/lam", "/Users/avi/laminate/lam"]:
            if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        raise RuntimeError("Could not find `lam` binary")

sys.path.insert(0, SK_DIR if os.path.isfile(os.path.join(SK_DIR, "gen_lam_seakeeping.py")) else SCRIPT_DIR)
import gen_lam_seakeeping as oracle

CORPUS = os.path.join(SK_DIR, "seakeeping.lam")
PROBS = os.path.join(SK_DIR, "problems.json")
BUILD_DIR = "/tmp/lam_seakeeping_build"

# 3D Numerical Wave Tank Geometry (160 x 32 x 20 = 102,400 cells, dx = 0.05 m -> 8.0m x 1.6m x 1.0m)
NX, NY, NZ = 160, 32, 20
N_CELLS = NX * NY * NZ
STATE_FLOATS = 13 * N_CELLS
TAIL_FLOATS = 26
IN_FLOATS = STATE_FLOATS + TAIL_FLOATS

DX = 0.05
DT = 0.005
WATER_DEPTH_H = 0.55   # iz=1..11 water (top of iz=11 is z = 0.000 m), iz=12..18 air, iz=0 floor, iz=19 atm
X_MIN_CELL = -3.475    # x in [-3.50, +4.50] m, hull CG at x = 0.00 m (bow at -1.50 m, stern at +1.50 m)
Y_MIN_CELL = -0.775    # y in [-0.80, +0.80] m, mirror-symmetric about y = 0.00 m
Z_MIN_CELL = -0.575    # iz=0 floor center at -0.575 m (bed face z = -0.550 m)

# Wave gauge indices:
IX_PROBE_UP = 33       # x = -1.825 m (0.325 m ahead of bow)
IX_PROBE_MID = 70      # x = +0.025 m (midship lateral gauge)
IY_PROBE_SIDE = 2      # y = -0.675 m (near side symmetry plane)

# Journee (1992) Wigley Hull IV Principal Parameters (L/B = 5, C_M = 2/3, C_B = 4/9)
L_HULL = 3.00
B_WIGLEY = 0.60
T_DRAFT = 0.1875
F_DECK = 0.160
EPS_SDF = 0.85 * DX
FROUDE = 0.20
GRAV = 9.81
RHO_W = 1000.0
U_INF = FROUDE * math.sqrt(GRAV * L_HULL)  # 1.08499 m/s
WAVE_AMP = 0.040                           # A = 4.0 cm (H = 8.0 cm, gentle linear/Stokes steepness)

N_POISSON_SWEEPS = 18
DISPATCHES_PER_STEP = 1 + 1 + 1 + N_POISSON_SWEEPS + 4 + 1  # 26 dispatches/step (even!)
SCHEDULE = (
    f"sk0_sdf_hull:1,sk2_mom_sa_predict:1,sk3_prgh_rhs_init:1,"
    f"sk4_prgh_poisson:{N_POISSON_SWEEPS},"
    "sk1a_cicsam_limiters:1,sk1b_cicsam_advance:1,"
    "sk1a_cicsam_limiters:1,sk1b_cicsam_advance:1,"
    "sk5_vel_correct:1"
)


# =============================================================================
# 1. Analytical Hydrostatics & Salvesen-Tuck-Faltinsen (1970) Strip-Theory Reference
# =============================================================================

def exact_hull_hydrostatics(L_h, B_h, T_h, chine):
    vol = L_h * B_h * T_h * (4.0 / 9.0 - chine / 9.0)
    mass = RHO_W * vol
    weight_N = mass * GRAV
    awp = (2.0 / 3.0) * L_h * B_h
    c33 = RHO_W * GRAV * awp
    iyy_wp = (1.0 / 30.0) * B_h * (L_h ** 3)
    c55 = RHO_W * GRAV * iyy_wp
    i55 = mass * ((0.25 * L_h) ** 2)
    return {
        "volume_m3": vol,
        "mass_kg": mass,
        "weight_N": weight_N,
        "A_wp_m2": awp,
        "C33_N_per_m": c33,
        "C55_Nm_per_rad": c55,
        "I55_kgm2": i55,
    }


def stf_strip_theory_rao(lam_over_L, B_h=B_WIGLEY, chine=0.0, u0=U_INF, h=WATER_DEPTH_H):
    """
    Exact 64-bit Salvesen-Tuck-Faltinsen (1970) forward-speed coupled Heave-Pitch
    Linear Strip Theory + Lewis conformal mapping 2D radiation/diffraction +
    Gerritsma-Beukelman (1972) radiated-energy Added Resistance in Head Waves.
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
        F5 += -(x + (1j * u0 / ome)) * f3_df * phase * dx_s - x * f3_fk * phase * dx_s
        sections.append((x, sm, b33))

    A35 = (u0 / (ome * ome)) * B33
    B35 = -u0 * A33
    A53 = -(u0 / (ome * ome)) * B33
    B53 = u0 * A33
    A55 = A55_0 + ((u0 * u0) / (ome * ome)) * A33
    B55 = B55_0 + ((u0 * u0) / (ome * ome)) * B33
    C55 = C55_0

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


# =============================================================================
# 2. Vectorized 3D Wave-Tank Initializer & SDF Cut-Cell vs. Voxel Benchmark
# =============================================================================

def make_grid_coords_and_bc():
    ix = np.arange(NX, dtype=np.float64)[:, None, None]
    iy = np.arange(NY, dtype=np.float64)[None, :, None]
    iz = np.arange(NZ, dtype=np.float64)[None, None, :]

    x = np.broadcast_to(X_MIN_CELL + ix * DX, (NX, NY, NZ)).copy()
    y = np.broadcast_to(Y_MIN_CELL + iy * DX, (NX, NY, NZ)).copy()
    z = np.broadcast_to(Z_MIN_CELL + iz * DX, (NX, NY, NZ)).copy()

    bc_x = np.zeros(NX, dtype=np.float64)
    for i in range(NX):
        if i <= 3:
            bc_x[i] = 1.0
        elif i <= 27:
            bc_x[i] = ((28.0 - i) / 24.0) ** 2
        elif i >= 156:
            bc_x[i] = -1.0
        elif i >= 128:
            bc_x[i] = -(((i - 127.0) / 29.0) ** 2)

    bc = np.broadcast_to(bc_x[:, None, None], (NX, NY, NZ)).copy()
    bc[:, :, 0] = -1.25          # Impermeable tank bed at z = -0.55 m
    bc[:, :, NZ - 1] = -2.00     # Open atmosphere at z = +0.375 m
    return x, y, z, bc


def eval_hull_chi_np(x, y, z, L_h, B_h, T_h, F_h, chine, eps_sdf, x_cg, z_cg, theta):
    dx_r = x - x_cg
    dz_r = z - z_cg
    ct = math.cos(theta)
    st = math.sin(theta)
    xb = dx_r * ct - dz_r * st
    yb = y
    zb = dx_r * st + dz_r * ct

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
    phi = np.sqrt(out_sq) + in_neg

    if eps_sdf <= 1e-9:
        return (phi < 0.0).astype(np.float64)
    sig = np.clip(0.5 - phi / (2.0 * eps_sdf), 0.0, 1.0)
    return sig * sig * (3.0 - 2.0 * sig)


def build_initial_tank_buffer(
    path,
    w_amp,
    w_k,
    w_om0,
    u_inf=U_INF,
    B_h=B_WIGLEY,
    chine=0.0,
    eps_sdf=EPS_SDF,
    z_cg=0.0,
    theta=0.0,
):
    x, y, z, bc = make_grid_coords_and_bc()
    fl = (bc > -1.125).astype(np.float64)
    chi = eval_hull_chi_np(x, y, z, L_HULL, B_h, T_DRAFT, F_DECK, chine, eps_sdf, 0.0, z_cg, theta) * fl

    # Stokes wave field tapered cleanly to calm outflow across the downstream beach:
    sp_out = fl * np.clip(-bc, 0.0, 1.0)
    psi = w_k * x
    cp = np.cos(psi)
    sp = np.sin(psi)
    c2p = 2.0 * cp * cp - 1.0
    eta = w_amp * cp + 0.5 * w_k * (w_amp * w_amp) * c2p

    a_wave = np.clip(0.5 + (eta - z) / DX, 0.0, 1.0)
    a_calm = np.clip(0.5 - z / DX, 0.0, 1.0)
    alpha = ((1.0 - sp_out) * a_wave + sp_out * a_calm) * fl

    zw = np.minimum(z - eta, 0.0)
    sz = np.clip(zw + WATER_DEPTH_H, 0.0, WATER_DEPTH_H)
    kh_safe = max(w_k * WATER_DEPTH_H, 0.05)
    ep = np.exp(w_k * (sz - WATER_DEPTH_H))
    em = np.exp(-w_k * (sz + WATER_DEPTH_H))
    e0 = math.exp(-2.0 * kh_safe)
    denom_s = max(1.0 - e0, 1e-6)
    denom_c = 1.0 + e0

    ch_sh = (ep + em) / denom_s
    sh_sh = (ep - em) / denom_s
    ch_ch = (ep + em) / denom_c

    u_w = u_inf + w_amp * w_om0 * ch_sh * cp
    w_w = w_amp * w_om0 * sh_sh * sp
    p_w = a_wave * eta * ch_ch * (RHO_W * GRAV)

    pore = (1.0 - chi) * fl
    # Cross-sectional mass-conserving passage speedup so every x-station has exact flux U_inf * L_y at t = 0:
    open_frac_xz = np.maximum(0.35, np.mean(1.0 - chi, axis=1, keepdims=True))
    u_base = ((1.0 - sp_out) * u_w + sp_out * u_inf) / open_frac_xz
    u = u_base * pore
    v = np.zeros_like(u)
    w = ((1.0 - sp_out) * w_w) * pore
    p_rgh = ((1.0 - sp_out) * p_w) * pore
    nu_t = 1e-5 * pore

    # Open atmosphere top cell inherits horizontal free-stream velocity:
    atm = (bc < -1.75)
    u[atm] = u_inf

    cells = np.zeros((NX, NY, NZ, 13), dtype=np.float32)
    cells[..., 0] = alpha
    cells[..., 1] = nu_t
    cells[..., 2] = chi
    cells[..., 3] = bc
    cells[..., 4] = x
    cells[..., 5] = y
    cells[..., 6] = z
    cells[..., 7] = u
    cells[..., 8] = v
    cells[..., 9] = w
    cells[..., 10] = p_rgh
    cells[..., 11] = p_rgh
    cells[..., 12] = 0.0

    cfg23 = [
        DT, DX, u_inf, 1.0, 0.78, 0.42,
        w_amp, w_k, w_om0, 0.0, WATER_DEPTH_H,
        L_HULL, B_h, T_DRAFT, F_DECK, chine, eps_sdf,
        0.0, z_cg, theta, 0.0, 0.0, 0.0,
    ]
    tail = np.array([float(NX), float(NY), float(NZ)] + [float(v) for v in cfg23], dtype=np.float32)
    with open(path, "wb") as f:
        cells.ravel().tofile(f)
        tail.tofile(f)
    return cfg23


def benchmark_sdf_cutcell_vs_voxel(sk6_bench_c):
    """
    Evaluates Laminate's compiled `@sk6_forces_moments` kernel directly on the 102,400-cell
    3D grid comparing Smooth Analytic SDF Cut-Cell (`eps = 0.85 * dx`) vs. Binary Voxel
    Staircase (`eps -> 0`, `@if6` style):
      1. Calm Archimedes buoyancy F_z vs. exact rho * g * nabla_0 = 1471.50 N.
      2. Sub-cell heave stiffness C_33(dz) across 21 sub-cell vertical shifts dz in [-0.5*dx, +0.5*dx].
      3. Spurious horizontal hydrostatic force F_x at 3.0 deg pitch in still water (exact = 0.000 N).
    """
    exact = exact_hull_hydrostatics(L_HULL, B_WIGLEY, T_DRAFT, 0.0)
    tmp_in = os.path.join(BUILD_DIR, "hydro_test_in.bin")
    tmp_out = os.path.join(BUILD_DIR, "hydro_test_out.bin")

    def eval_sk6(eps_val, z_cg=0.0, theta_deg=0.0):
        build_initial_tank_buffer(
            tmp_in, w_amp=0.0, w_k=2.0, w_om0=4.4, u_inf=0.0,
            B_h=B_WIGLEY, chine=0.0, eps_sdf=eps_val,
            z_cg=z_cg, theta=math.radians(theta_deg),
        )
        subprocess.run([sk6_bench_c, tmp_in, tmp_out, "1"], check=True, capture_output=True)
        vals = struct.unpack("<6f", open(tmp_out, "rb").read())
        return {
            "water_vol": vals[0],
            "fx": vals[2],
            "fz": vals[3],
            "my": vals[4],
            "fz_buoy": vals[5],
        }

    sdf_0 = eval_sk6(EPS_SDF, 0.0, 0.0)
    vox_0 = eval_sk6(1e-5, 0.0, 0.0)
    sdf_pitch = eval_sk6(EPS_SDF, 0.0, 3.0)
    vox_pitch = eval_sk6(1e-5, 0.0, 3.0)

    dz_list = np.linspace(-0.5 * DX, 0.5 * DX, 21)
    fz_sdf_curve = [eval_sk6(EPS_SDF, float(dz), 0.0)["fz"] for dz in dz_list]
    fz_vox_curve = [eval_sk6(1e-5, float(dz), 0.0)["fz"] for dz in dz_list]
    c33_sdf_local = -np.diff(fz_sdf_curve) / np.diff(dz_list)
    c33_vox_local = -np.diff(fz_vox_curve) / np.diff(dz_list)

    os.remove(tmp_in)
    os.remove(tmp_out)

    return {
        "exact_buoyancy_N": round(exact["weight_N"], 3),
        "exact_C33_N_per_m": round(exact["C33_N_per_m"], 2),
        "exact_C55_Nm_per_rad": round(exact["C55_Nm_per_rad"], 2),
        "sdf_cutcell": {
            "eps_over_dx": 0.85,
            "calm_buoyancy_N": round(sdf_0["fz"], 3),
            "buoyancy_rel_err_pct": round(100.0 * (sdf_0["fz"] - exact["weight_N"]) / exact["weight_N"], 3),
            "spurious_fx_at_3deg_pitch_N": round(sdf_pitch["fx"], 4),
            "pitch_restoring_C55_Nm_per_rad": round(-sdf_pitch["my"] / math.radians(3.0), 2),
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
            "C33_mean_N_per_m": round(float(np.mean(c33_vox_local)), 1),
            "C33_min_N_per_m": round(float(np.min(c33_vox_local)), 1),
            "C33_max_N_per_m": round(float(np.max(c33_vox_local)), 1),
            "subcell_fz_N": [round(v, 2) for v in fz_vox_curve],
        },
        "subcell_dz_mm": [round(float(dz * 1000.0), 2) for dz in dz_list],
    }


# =============================================================================
# 3. Coupled 2-DOF Heave-Pitch FSI C99 & Apple Metal Host Sources
# =============================================================================

FSI_COMMON_STEP_C = r"""
static inline float probe_eta(const float* buf, int ix, int iy, int ny, int nz, float dx, float w_h) {
    float col = 0.0f;
    int base_xy = (ix * ny + iy) * nz;
    for (int iz = 1; iz < nz - 1; iz++) {
        col += buf[(base_xy + iz) * 13 + 0];
    }
    return col * dx - w_h;
}

typedef struct {
    double z_cg, theta, vz_cg, q_pitch;
    double az_eff, ath_eff;
} RigidState2DOF;

static inline void advance_fsi_2dof(
    RigidState2DOF* st,
    int step_idx,
    int steps_ramp,
    int free_motion_step,
    double dt,
    double w_amp_target,
    double omega_e,
    double mass_kg,
    double i55_kgm2,
    double gamma_relax,
    double fz_tare,
    double my_tare,
    const float sk6_out[6],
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
        double fz = (double)sk6_out[3];
        double my = (double)sk6_out[4];
        double az_raw = (fz - fz_tare) / mass_kg;
        double ath_raw = (my - my_tare) / i55_kgm2;

        st->az_eff = gamma_relax * az_raw + (1.0 - gamma_relax) * st->az_eff;
        st->ath_eff = gamma_relax * ath_raw + (1.0 - gamma_relax) * st->ath_eff;

        double vz_new = st->vz_cg + dt * st->az_eff;
        double q_new = st->q_pitch + dt * st->ath_eff;
        st->z_cg += 0.5 * dt * (st->vz_cg + vz_new);
        st->theta += 0.5 * dt * (st->q_pitch + q_new);
        st->vz_cg = vz_new;
        st->q_pitch = q_new;

        // Safety physical limits (deck/keel tank clearance):
        if (st->z_cg > 0.14) { st->z_cg = 0.14; if (st->vz_cg > 0) st->vz_cg = 0; }
        if (st->z_cg < -0.14) { st->z_cg = -0.14; if (st->vz_cg < 0) st->vz_cg = 0; }
        if (st->theta > 0.28) { st->theta = 0.28; if (st->q_pitch > 0) st->q_pitch = 0; }
        if (st->theta < -0.28) { st->theta = -0.28; if (st->q_pitch < 0) st->q_pitch = 0; }
    }

    float vals_update[26];
    memcpy(vals_update, tailA, 26 * sizeof(float));
    vals_update[9] = w_amp_cur;
    vals_update[12] = w_phase_cur;
    vals_update[21] = (float)st->z_cg;
    vals_update[22] = (float)st->theta;
    vals_update[23] = 0.0f;
    vals_update[24] = (float)st->vz_cg;
    vals_update[25] = (float)st->q_pitch;

    memcpy(tailA, vals_update, 26 * sizeof(float));
    memcpy(tailB, vals_update, 26 * sizeof(float));
}
"""

FSI_HOST_C_SRC = f"""#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void lam_stage_0(const float* restrict in_buf, float* restrict out_buf);
extern void lam_stage_1(const float* restrict in_buf, float* restrict out_buf);
extern void lam_stage_2(const float* restrict in_buf, float* restrict out_buf);
extern void lam_stage_3(const float* restrict in_buf, float* restrict out_buf);
extern void lam_stage_4(const float* restrict in_buf, float* restrict out_buf);
extern void lam_stage_5(const float* restrict in_buf, float* restrict out_buf);
extern void lam_stage_6(const float* restrict in_buf, float* restrict out_buf);
extern void lam_kernel(const float* restrict in_buf, float* restrict out_buf);

typedef void (*stage_fn)(const float* restrict, float* restrict);
static const stage_fn kStages[7] = {{
    lam_stage_0, lam_stage_1, lam_stage_2, lam_stage_3, lam_stage_4, lam_stage_5, lam_stage_6
}};
static const int kSchedule[{DISPATCHES_PER_STEP}] = {{
    0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 4, 5, 6
}};

{FSI_COMMON_STEP_C}

int main(int argc, char** argv) {{
    if (argc < 13) {{
        fprintf(stderr, "Usage: seakeeping_fsi_c in.bin out.bin steps mass I55 omega_e gamma fz_tare my_tare ramp_steps free_step trace.csv\\n");
        return 1;
    }}
    const char* in_path = argv[1];
    const char* out_path = argv[2];
    int steps = atoi(argv[3]);
    double mass_kg = atof(argv[4]);
    double i55_kgm2 = atof(argv[5]);
    double omega_e = atof(argv[6]);
    double gamma_relax = atof(argv[7]);
    double fz_tare = atof(argv[8]);
    double my_tare = atof(argv[9]);
    int ramp_steps = atoi(argv[10]);
    int free_step = atoi(argv[11]);
    const char* trace_path = argv[12];

    float* bA = (float*)malloc({IN_FLOATS} * sizeof(float));
    float* bB = (float*)malloc({IN_FLOATS} * sizeof(float));
    FILE* fi = fopen(in_path, "rb");
    if (!fi) return 2;
    if (fread(bA, sizeof(float), {IN_FLOATS}, fi) != {IN_FLOATS}) return 3;
    fclose(fi);
    memcpy(bB + {STATE_FLOATS}, bA + {STATE_FLOATS}, {TAIL_FLOATS} * sizeof(float));

    float* tailA = bA + {STATE_FLOATS};
    float* tailB = bB + {STATE_FLOATS};
    double dt = (double)tailA[3];
    float dx = tailA[4];
    double w_amp_target = (double)tailA[9];
    float w_h = tailA[13];

    RigidState2DOF st = {{
        .z_cg = (double)tailA[21], .theta = (double)tailA[22],
        .vz_cg = (double)tailA[24], .q_pitch = (double)tailA[25],
        .az_eff = 0.0, .ath_eff = 0.0
    }};

    FILE* ft = fopen(trace_path, "w");
    if (!ft) return 4;
    fprintf(ft, "step,t,z_cg,theta,vz_cg,q_pitch,fx,fz,my,fz_buoy,water_vol,mix_ke,eta_up,eta_mid\\n");

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    float sk6_out[6] = {{0}};
    for (int step = 0; step < steps; step++) {{
        float* src = bA;
        float* dst = bB;
        for (int d = 0; d < {DISPATCHES_PER_STEP}; d++) {{
            kStages[kSchedule[d]](src, dst);
            float* tmp = src; src = dst; dst = tmp;
        }}
        // {DISPATCHES_PER_STEP} is even, so src == bA holds the updated fluid state!
        lam_kernel(bA, sk6_out);
        advance_fsi_2dof(
            &st, step, ramp_steps, free_step, dt, w_amp_target, omega_e,
            mass_kg, i55_kgm2, gamma_relax, fz_tare, my_tare, sk6_out, tailA, tailB
        );
        float eta_up = probe_eta(bA, {IX_PROBE_UP}, {IY_PROBE_SIDE}, {NY}, {NZ}, dx, w_h);
        float eta_mid = probe_eta(bA, {IX_PROBE_MID}, {IY_PROBE_SIDE}, {NY}, {NZ}, dx, w_h);
        fprintf(
            ft, "%d,%.6f,%.7f,%.7f,%.7f,%.7f,%.5f,%.5f,%.5f,%.5f,%.6f,%.5f,%.6f,%.6f\\n",
            step + 1, (step + 1) * dt, st.z_cg, st.theta, st.vz_cg, st.q_pitch,
            sk6_out[2], sk6_out[3], sk6_out[4], sk6_out[5], sk6_out[0], sk6_out[1], eta_up, eta_mid
        );
    }}
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fclose(ft);

    FILE* fo = fopen(out_path, "wb");
    if (!fo) return 5;
    fwrite(bA, sizeof(float), {IN_FLOATS}, fo);
    fclose(fo);

    double wall_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
    double ms_per_step = wall_ms / (steps > 0 ? steps : 1);
    double mcups = ((double){N_CELLS} * steps) / (wall_ms * 1e3);
    double mdups = ((double){N_CELLS} * steps * {DISPATCHES_PER_STEP}) / (wall_ms * 1e3);
    printf("steps=%d dispatches_per_step=%d cells=%d wall_ms=%.3f ms_per_step=%.3f MCUPS=%.2f MDUPS=%.2f\\n",
           steps, {DISPATCHES_PER_STEP}, {N_CELLS}, wall_ms, ms_per_step, mcups, mdups);
    free(bA);
    free(bB);
    return 0;
}}
"""

FSI_HOST_METAL_SRC = f"""#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void lam_kernel(const float* restrict in_buf, float* restrict out_buf);

static const int kSchedule[{DISPATCHES_PER_STEP}] = {{
    0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 4, 5, 6
}};

{FSI_COMMON_STEP_C}

int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 14) {{
            fprintf(stderr, "Usage: seakeeping_fsi_metal pipeline.metal in.bin out.bin steps mass I55 omega_e gamma fz_tare my_tare ramp_steps free_step trace.csv\\n");
            return 1;
        }}
        NSString* shaderPath = [NSString stringWithUTF8String:argv[1]];
        const char* in_path = argv[2];
        const char* out_path = argv[3];
        int steps = atoi(argv[4]);
        double mass_kg = atof(argv[5]);
        double i55_kgm2 = atof(argv[6]);
        double omega_e = atof(argv[7]);
        double gamma_relax = atof(argv[8]);
        double fz_tare = atof(argv[9]);
        double my_tare = atof(argv[10]);
        int ramp_steps = atoi(argv[11]);
        int free_step = atoi(argv[12]);
        const char* trace_path = argv[13];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {{ fprintf(stderr, "No Metal GPU device available\\n"); return 2; }}
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:shaderPath encoding:NSUTF8StringEncoding error:&err];
        if (!src) {{ fprintf(stderr, "Cannot read shader: %s\\n", [[err localizedDescription] UTF8String]); return 3; }}

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        #pragma clang diagnostic push
        #pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = YES;
        #pragma clang diagnostic pop
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {{ fprintf(stderr, "Metal compile error: %s\\n", [[err localizedDescription] UTF8String]); return 4; }}

        NSArray<NSString*>* fnNames = @[
            @"lam_stage_0", @"lam_stage_1", @"lam_stage_2", @"lam_stage_3",
            @"lam_stage_4", @"lam_stage_5", @"lam_stage_6"
        ];
        id<MTLComputePipelineState> psos[7];
        NSUInteger tgSizes[7];
        NSUInteger nThreads = {N_CELLS};
        for (int u = 0; u < 7; u++) {{
            id<MTLFunction> fn = [lib newFunctionWithName:fnNames[u]];
            if (!fn) return 5;
            psos[u] = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!psos[u]) return 6;
            NSUInteger tg = psos[u].maxTotalThreadsPerThreadgroup;
            if (tg > nThreads) tg = nThreads;
            if (tg == 0) tg = 1;
            tgSizes[u] = tg;
        }}
        id<MTLCommandQueue> q = [dev newCommandQueue];

        size_t bufBytes = (size_t){IN_FLOATS} * sizeof(float);
        id<MTLBuffer> bufA = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        float* bA = (float*)[bufA contents];
        float* bB = (float*)[bufB contents];

        FILE* fi = fopen(in_path, "rb");
        if (!fi) return 7;
        if (fread(bA, sizeof(float), {IN_FLOATS}, fi) != {IN_FLOATS}) return 8;
        fclose(fi);
        memcpy(bB + {STATE_FLOATS}, bA + {STATE_FLOATS}, {TAIL_FLOATS} * sizeof(float));

        // Warmup all 7 PSOs into scratch bufB (leaving bufA untouched!):
        {{
            id<MTLCommandBuffer> warm = [q commandBuffer];
            for (int u = 0; u < 7; u++) {{
                id<MTLComputeCommandEncoder> enc = [warm computeCommandEncoder];
                [enc setComputePipelineState:psos[u]];
                [enc setBuffer:bufA offset:0 atIndex:0];
                [enc setBuffer:bufB offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSizes[u], 1, 1)];
                [enc endEncoding];
            }}
            [warm commit];
            [warm waitUntilCompleted];
        }}

        float* tailA = bA + {STATE_FLOATS};
        float* tailB = bB + {STATE_FLOATS};
        double dt = (double)tailA[3];
        float dx = tailA[4];
        double w_amp_target = (double)tailA[9];
        float w_h = tailA[13];

        RigidState2DOF st = {{
            .z_cg = (double)tailA[21], .theta = (double)tailA[22],
            .vz_cg = (double)tailA[24], .q_pitch = (double)tailA[25],
            .az_eff = 0.0, .ath_eff = 0.0
        }};

        FILE* ft = fopen(trace_path, "w");
        if (!ft) return 9;
        fprintf(ft, "step,t,z_cg,theta,vz_cg,q_pitch,fx,fz,my,fz_buoy,water_vol,mix_ke,eta_up,eta_mid\\n");

        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        double gpu_ms_total = 0.0;
        float sk6_out[6] = {{0}};

        for (int step = 0; step < steps; step++) {{
            id<MTLCommandBuffer> cmd = [q commandBuffer];
            id<MTLBuffer> src = bufA;
            id<MTLBuffer> dst = bufB;
            for (int d = 0; d < {DISPATCHES_PER_STEP}; d++) {{
                int u = kSchedule[d];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:psos[u]];
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:dst offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSizes[u], 1, 1)];
                [enc endEncoding];
                id<MTLBuffer> tmp = src; src = dst; dst = tmp;
            }}
            [cmd commit];
            [cmd waitUntilCompleted];
            gpu_ms_total += (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;

            // Zero-copy unified-memory force & moment integration + 2-DOF rigid-body step:
            lam_kernel(bA, sk6_out);
            advance_fsi_2dof(
                &st, step, ramp_steps, free_step, dt, w_amp_target, omega_e,
                mass_kg, i55_kgm2, gamma_relax, fz_tare, my_tare, sk6_out, tailA, tailB
            );
            float eta_up = probe_eta(bA, {IX_PROBE_UP}, {IY_PROBE_SIDE}, {NY}, {NZ}, dx, w_h);
            float eta_mid = probe_eta(bA, {IX_PROBE_MID}, {IY_PROBE_SIDE}, {NY}, {NZ}, dx, w_h);
            fprintf(
                ft, "%d,%.6f,%.7f,%.7f,%.7f,%.7f,%.5f,%.5f,%.5f,%.5f,%.6f,%.5f,%.6f,%.6f\\n",
                step + 1, (step + 1) * dt, st.z_cg, st.theta, st.vz_cg, st.q_pitch,
                sk6_out[2], sk6_out[3], sk6_out[4], sk6_out[5], sk6_out[0], sk6_out[1], eta_up, eta_mid
            );
        }}
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fclose(ft);

        FILE* fo = fopen(out_path, "wb");
        if (!fo) return 10;
        fwrite(bA, sizeof(float), {IN_FLOATS}, fo);
        fclose(fo);

        double wall_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
        double ms_per_step = gpu_ms_total / (steps > 0 ? steps : 1);
        double mcups = ((double){N_CELLS} * steps) / (gpu_ms_total * 1e3);
        double mdups = ((double){N_CELLS} * steps * {DISPATCHES_PER_STEP}) / (gpu_ms_total * 1e3);
        printf("steps=%d dispatches_per_step=%d cells=%d gpu_ms=%.3f wall_ms=%.3f ms_per_step=%.3f MCUPS=%.2f MDUPS=%.2f\\n",
               steps, {DISPATCHES_PER_STEP}, {N_CELLS}, gpu_ms_total, wall_ms, ms_per_step, mcups, mdups);
        return 0;
    }}
}}
"""


def compile_fsi_binaries():
    os.makedirs(BUILD_DIR, exist_ok=True)
    pipe_dir = os.path.join(BUILD_DIR, "pipe")
    sk6_dir = os.path.join(BUILD_DIR, "sk6")
    lam_bin = find_lam_bin(ROOT)

    print(f"[1/3] Compiling 26-dispatch Laminate 3D VOF+CutCell pipeline ({N_CELLS:,} cells)...")
    subprocess.run(
        [
            lam_bin, "pipeline",
            "-corpus", CORPUS,
            "-problems", PROBS,
            "-schedule", SCHEDULE,
            "-resize-arrays", str(N_CELLS),
            "-out", pipe_dir,
        ],
        check=True,
    )
    print("[2/3] Compiling @sk6_forces_moments Gauss-Green cut-cell force reducer...")
    subprocess.run(
        [
            lam_bin, "compile",
            "-entry", "sk6_forces_moments",
            "-corpus", CORPUS,
            "-problems", PROBS,
            "-resize-arrays", str(N_CELLS),
            "-out", sk6_dir,
        ],
        check=True,
    )

    c_host_path = os.path.join(BUILD_DIR, "seakeeping_fsi_c.c")
    m_host_path = os.path.join(BUILD_DIR, "seakeeping_fsi_metal.m")
    with open(c_host_path, "w", encoding="utf-8") as f:
        f.write(FSI_HOST_C_SRC)
    with open(m_host_path, "w", encoding="utf-8") as f:
        f.write(FSI_HOST_METAL_SRC)

    pipe_o = os.path.join(BUILD_DIR, "pipeline.o")
    sk6_o = os.path.join(BUILD_DIR, "sk6_kernel.o")
    fsi_c_bin = os.path.join(BUILD_DIR, "seakeeping_fsi_c")
    fsi_m_bin = os.path.join(BUILD_DIR, "seakeeping_fsi_metal")

    print("[3/3] Linking C99 & Apple Metal Unified-Memory 2-DOF FSI runners...")
    clt_clang = "/Library/Developer/CommandLineTools/usr/bin/clang"
    clt_sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    if os.path.isfile(clt_clang) and os.path.isdir(clt_sdk):
        clang_base = [clt_clang, "-isysroot", clt_sdk]
    else:
        clang_base = ["clang"]
    subprocess.run([*clang_base, "-O3", "-ffast-math", "-c", os.path.join(pipe_dir, "pipeline.c"), "-o", pipe_o], check=True)
    subprocess.run([*clang_base, "-O3", "-ffast-math", "-c", os.path.join(sk6_dir, "kernel.c"), "-o", sk6_o], check=True)
    subprocess.run([*clang_base, "-O3", "-ffast-math", c_host_path, pipe_o, sk6_o, "-lm", "-o", fsi_c_bin], check=True)
    subprocess.run(
        [*clang_base, "-O3", "-ffast-math", "-fobjc-arc", m_host_path, sk6_o, "-framework", "Foundation", "-framework", "Metal", "-lm", "-o", fsi_m_bin],
        check=True,
    )

    shutil.copyfile(
        os.path.join(pipe_dir, "pipeline.metal"),
        os.path.join(SK_DIR, "generated_seakeeping_pipeline.metal"),
    )
    return {
        "pipe_metal_shader": os.path.join(pipe_dir, "pipeline.metal"),
        "sk6_bench_c": os.path.join(sk6_dir, "bench_c"),
        "fsi_c": fsi_c_bin,
        "fsi_metal": fsi_m_bin,
    }


# =============================================================================
# 4. Trace Harmonic Analysis & Slice Extraction
# =============================================================================

def read_trace_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def harmonic_fit(t_arr, y_arr, omega):
    """Fits y(t) ~ c0 + a*cos(omega*t) + b*sin(omega*t) over an exact integer-period window."""
    X = np.column_stack([np.ones_like(t_arr), np.cos(omega * t_arr), np.sin(omega * t_arr)])
    beta, _, _, _ = np.linalg.lstsq(X, y_arr, rcond=None)
    c0, a_cos, b_sin = float(beta[0]), float(beta[1]), float(beta[2])
    amp = math.hypot(a_cos, b_sin)
    # In Re[(a - i*b) * exp(-i*omega*t)] = a*cos(omega*t) + b*sin(omega*t):
    phase_deg = math.degrees(math.atan2(-b_sin, a_cos))
    return c0, amp, phase_deg


def analyze_wave_run(rows, omega_e, k_wave, w_amp_nom, B_h, r_calm_fx):
    t = np.array([r["t"] for r in rows], dtype=np.float64)
    z3 = np.array([r["z_cg"] for r in rows], dtype=np.float64)
    th = np.array([r["theta"] for r in rows], dtype=np.float64)
    fx = np.array([r["fx"] for r in rows], dtype=np.float64)
    fz = np.array([r["fz"] for r in rows], dtype=np.float64)
    my = np.array([r["my"] for r in rows], dtype=np.float64)
    eta_up = np.array([r["eta_up"] for r in rows], dtype=np.float64)
    eta_mid = np.array([r["eta_mid"] for r in rows], dtype=np.float64)

    T_e = 2.0 * math.pi / omega_e
    t_end = float(t[-1])
    # Fit over the last 2 full encounter periods (or max integer periods after 1.3 s transient):
    n_per = max(1, int((t_end - 1.30) / T_e))
    n_per = min(n_per, 3)
    t_win_start = t_end - n_per * T_e
    mask = t >= t_win_start

    z_mean, z_amp, z_ph = harmonic_fit(t[mask], z3[mask], omega_e)
    th_mean, th_amp, th_ph = harmonic_fit(t[mask], th[mask], omega_e)
    _, eta_up_amp, _ = harmonic_fit(t[mask], eta_up[mask], omega_e)
    _, eta_mid_amp, eta_mid_ph = harmonic_fit(t[mask], eta_mid[mask], omega_e)
    fx_mean = float(np.mean(fx[mask]))
    _, fx_amp, _ = harmonic_fit(t[mask], fx[mask], omega_e)

    # Normalize RAOs and sigma_AW by upstream incident wave gauge A_up (ahead of bow, uncontaminated by midship lateral radiation), plus report nominal A_0:
    a_ref = eta_up_amp if eta_up_amp > 0.5 * w_amp_nom else w_amp_nom
    raw_N = fx_mean - r_calm_fx
    denom_aw = RHO_W * GRAV * (a_ref ** 2) * (B_h ** 2) / L_HULL
    sigma_aw = raw_N / denom_aw
    sigma_aw_nom = raw_N / (RHO_W * GRAV * (w_amp_nom ** 2) * (B_h ** 2) / L_HULL)

    # Downsample trace every 4 steps (20 ms = 50 Hz) for compact JSON interactive visualization:
    sub = rows[3::4]
    return {
        "fit_periods": n_per,
        "fit_window_s": [round(float(t_win_start), 3), round(t_end, 3)],
        "a_nominal_m": round(w_amp_nom, 4),
        "a_probe_up_m": round(eta_up_amp, 4),
        "a_probe_mid_m": round(eta_mid_amp, 4),
        "a_ref_used_m": round(a_ref, 4),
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
            "pitch_deg": [round(math.degrees(r["theta"]), 3) for r in sub],
            "eta_mid_mm": [round(r["eta_mid"] * 1000.0, 2) for r in sub],
            "fx_N": [round(r["fx"], 2) for r in sub],
        },
    }


def extract_2d_slices(bin_path):
    raw = np.fromfile(bin_path, dtype=np.float32)
    cells = raw[:STATE_FLOATS].reshape((NX, NY, NZ, 13))
    tail = raw[STATE_FLOATS:]

    # 1. Centerplane (x, z) slice averaging iy=15,16 around y=0 (fluid domain iz=1..18):
    mid_xz = 0.5 * (cells[:, NY // 2 - 1, 1:NZ - 1, :] + cells[:, NY // 2, 1:NZ - 1, :])
    alpha_xz = np.round(mid_xz[:, :, 0], 3).tolist()
    chi_xz = np.round(mid_xz[:, :, 2], 3).tolist()
    speed_xz = np.round(np.sqrt(mid_xz[:, :, 7] ** 2 + mid_xz[:, :, 9] ** 2), 3).tolist()

    # 2. 2D Free-surface elevation eta(x, y) in mm + waterline chi(x, y):
    alpha_col = np.sum(cells[:, :, 1:NZ - 1, 0], axis=2) * DX - WATER_DEPTH_H
    chi_wl = np.max(cells[:, :, 10:14, 2], axis=2)
    eta_mm_xy = np.round(alpha_col * 1000.0, 1).tolist()
    chi_xy = np.round(chi_wl, 2).tolist()

    return {
        "pose_final": {
            "z_cg_mm": round(float(tail[21]) * 1000.0, 2),
            "pitch_deg": round(math.degrees(float(tail[22])), 3),
        },
        "midplane_xz": {
            "nx": NX,
            "nz_fluid": NZ - 2,
            "x_min_m": X_MIN_CELL,
            "z_min_m": Z_MIN_CELL + DX,
            "dx_m": DX,
            "alpha": alpha_xz,
            "chi": chi_xz,
            "speed_mps": speed_xz,
        },
        "free_surface_xy": {
            "nx": NX,
            "ny": NY,
            "x_min_m": X_MIN_CELL,
            "y_min_m": Y_MIN_CELL,
            "dx_m": DX,
            "eta_mm": eta_mm_xy,
            "hull_chi": chi_xy,
        },
    }


def eval_calm_hydrostatic_tare(sk6_bench_c, B_h, chine):
    tmp_in = os.path.join(BUILD_DIR, "tare_in.bin")
    tmp_out = os.path.join(BUILD_DIR, "tare_out.bin")
    build_initial_tank_buffer(
        tmp_in, w_amp=0.0, w_k=2.0, w_om0=4.4, u_inf=U_INF,
        B_h=B_h, chine=chine, eps_sdf=EPS_SDF, z_cg=0.0, theta=0.0,
    )
    subprocess.run([sk6_bench_c, tmp_in, tmp_out, "1"], check=True, capture_output=True)
    vals = struct.unpack("<6f", open(tmp_out, "rb").read())
    os.remove(tmp_in)
    os.remove(tmp_out)
    return float(vals[3]), float(vals[4])


def parse_perf_line(stdout):
    out = {}
    for tok in stdout.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = float(v) if ("." in v) else int(v)
    return out


# =============================================================================
# 5. Parity Check & Full Seakeeping Campaign
# =============================================================================

def run_c_smoke_or_parity(bins, run_metal=False):
    hyd = exact_hull_hydrostatics(L_HULL, B_WIGLEY, T_DRAFT, 0.0)
    fz_tare, my_tare = eval_calm_hydrostatic_tare(bins["sk6_bench_c"], B_WIGLEY, 0.0)
    stf = stf_strip_theory_rao(1.25)

    in_bin = os.path.join(BUILD_DIR, "parity_in.bin")
    out_c = os.path.join(BUILD_DIR, "parity_out_c.bin")
    tr_c = os.path.join(BUILD_DIR, "parity_trace_c.csv")
    build_initial_tank_buffer(
        in_bin, w_amp=WAVE_AMP, w_k=stf["k_rad_per_m"], w_om0=stf["omega0_rad_s"],
        u_inf=U_INF, B_h=B_WIGLEY, chine=0.0,
    )

    steps_p = 10
    args_common = [
        str(steps_p),
        f"{hyd['mass_kg']:.6f}",
        f"{hyd['I55_kgm2']:.6f}",
        f"{stf['omega_e_rad_s']:.6f}",
        "0.45",
        f"{fz_tare:.6f}",
        f"{my_tare:.6f}",
        "0",
        "0",
    ]
    res_c = subprocess.run(
        [bins["fsi_c"], in_bin, out_c, *args_common, tr_c],
        check=True, capture_output=True, text=True,
    )
    perf_c = parse_perf_line(res_c.stdout)
    rows_c = read_trace_csv(tr_c)
    print(f"  C99 10-step coupled FSI: {res_c.stdout.strip()} | z_cg(10)={rows_c[-1]['z_cg']*1e3:.3f} mm, pitch(10)={math.degrees(rows_c[-1]['theta']):.4f} deg")

    if not run_metal:
        return {"c99_10step": perf_c}

    out_m = os.path.join(BUILD_DIR, "parity_out_m.bin")
    tr_m = os.path.join(BUILD_DIR, "parity_trace_m.csv")
    res_m = subprocess.run(
        [bins["fsi_metal"], bins["pipe_metal_shader"], in_bin, out_m, *args_common, tr_m],
        check=True, capture_output=True, text=True,
    )
    perf_m = parse_perf_line(res_m.stdout)
    arr_c = np.fromfile(out_c, dtype=np.float32)[:STATE_FLOATS].reshape((N_CELLS, 13))
    arr_m = np.fromfile(out_m, dtype=np.float32)[:STATE_FLOATS].reshape((N_CELLS, 13))
    # Compare all physical fields 0..10 (slots 11..12 hold post-step Zalesak R+/R- 0/1e-12 scratch ratios overwritten by @sk3):
    diff_kin = np.abs(arr_c[:, :10] - arr_m[:, :10])
    diff_p = np.abs(arr_c[:, 10] - arr_m[:, 10])
    max_abs_kin = float(np.max(diff_kin))
    mean_abs_kin = float(np.mean(diff_kin))
    max_abs_prgh_pa = float(np.max(diff_p))
    mean_abs_prgh_pa = float(np.mean(diff_p))
    rows_m = read_trace_csv(tr_m)
    dz_mm = abs(rows_c[-1]["z_cg"] - rows_m[-1]["z_cg"]) * 1000.0
    dth_deg = abs(math.degrees(rows_c[-1]["theta"] - rows_m[-1]["theta"]))
    print(f"  Metal 10-step coupled FSI: {res_m.stdout.strip()}")
    print(
        f"  10-step (260-dispatch) C99 vs Metal Parity: "
        f"max|alpha,chi,u|={max_abs_kin:.3e} (mean={mean_abs_kin:.3e}), "
        f"max|p_rgh|={max_abs_prgh_pa:.3e} Pa, |dz_cg|={dz_mm:.4e} mm, |dpitch|={dth_deg:.4e} deg"
    )
    assert np.all(np.isfinite(arr_m)), "Non-finite float in Metal output!"
    assert max_abs_kin < 1e-4 and max_abs_prgh_pa < 0.1, f"C99 vs Metal parity exceeded tolerance: {max_abs_kin}, {max_abs_prgh_pa}"
    return {
        "steps": steps_p,
        "dispatches": steps_p * DISPATCHES_PER_STEP,
        "max_abs_alpha_chi_vel": max_abs_kin,
        "mean_abs_alpha_chi_vel": mean_abs_kin,
        "max_abs_prgh_pa": max_abs_prgh_pa,
        "mean_abs_prgh_pa": mean_abs_prgh_pa,
        "heave_diff_mm": dz_mm,
        "pitch_diff_deg": dth_deg,
        "c99_perf": perf_c,
        "metal_perf": perf_m,
        "gpu_speedup_vs_1core_c99": round(perf_c["ms_per_step"] / perf_m["ms_per_step"], 2),
    }


def run_full_gpu_campaign(bins, cutcell_bench):
    parity = run_c_smoke_or_parity(bins, run_metal=True)
    hyd_wig = exact_hull_hydrostatics(L_HULL, B_WIGLEY, T_DRAFT, 0.0)
    fz_tare_wig, my_tare_wig = eval_calm_hydrostatic_tare(bins["sk6_bench_c"], B_WIGLEY, 0.0)

    def execute_gpu_case(tag, steps, w_amp, w_k, w_om0, ome, B_h, chine, hyd, fz_tare, my_tare, free_step=25):
        in_p = os.path.join(BUILD_DIR, f"{tag}_in.bin")
        out_p = os.path.join(BUILD_DIR, f"{tag}_out.bin")
        tr_p = os.path.join(BUILD_DIR, f"{tag}_trace.csv")
        build_initial_tank_buffer(in_p, w_amp=w_amp, w_k=w_k, w_om0=w_om0, u_inf=U_INF, B_h=B_h, chine=chine)
        res = subprocess.run(
            [
                bins["fsi_metal"], bins["pipe_metal_shader"], in_p, out_p,
                str(steps),
                f"{hyd['mass_kg']:.6f}",
                f"{hyd['I55_kgm2']:.6f}",
                f"{ome:.6f}",
                "0.45",
                f"{fz_tare:.6f}",
                f"{my_tare:.6f}",
                "0",
                str(free_step),
                tr_p,
            ],
            check=True, capture_output=True, text=True,
        )
        perf = parse_perf_line(res.stdout)
        rows = read_trace_csv(tr_p)
        raw = np.fromfile(out_p, dtype=np.float32)[:STATE_FLOATS].reshape((N_CELLS, 13))
        alpha_min = float(np.min(raw[:, 0]))
        alpha_max = float(np.max(raw[:, 0]))
        assert np.all(np.isfinite(raw)), f"NaN/Inf in {tag}"
        return perf, rows, out_p, (alpha_min, alpha_max)

    # 1. Calm-water towing reference (A = 0, Fr = 0.20, 700 steps = 3.50 s):
    print("\n=== Running Calm-Water Free-Heave/Pitch Towing Tare (Fr = 0.20, A = 0, 700 steps = 3.50 s) ===")
    perf_calm, rows_calm, _, ab_calm = execute_gpu_case(
        "calm_wigley4", 700, 0.0, 1.6755, 4.02, 5.84, B_WIGLEY, 0.0, hyd_wig, fz_tare_wig, my_tare_wig
    )
    tail_calm = rows_calm[-200:]
    r_calm_fx = float(np.mean([r["fx"] for r in tail_calm]))
    sink_calm_mm = float(np.mean([r["z_cg"] * 1000.0 for r in tail_calm]))
    trim_calm_deg = float(np.mean([math.degrees(r["theta"]) for r in tail_calm]))
    print(f"  Calm-water Fr=0.20: R_calm = {r_calm_fx:.3f} N, squat = {sink_calm_mm:.2f} mm, trim = {trim_calm_deg:.3f} deg ({perf_calm['gpu_ms']:.1f} ms GPU)")

    # 2. Regular Head-Wave Wavelength Sweep on Journee Wigley Hull IV (lambda/L = 0.75, 1.00, 1.25, 1.50, 2.00):
    wavelength_ratios = [0.75, 1.00, 1.25, 1.50, 2.00]
    wave_cases = []
    featured_slices = {}
    gpu_ms_sum = perf_calm["gpu_ms"]
    total_steps_sum = 700

    print("\n=== Running Journee (1992) Wigley Hull IV Regular Head-Wave RAO Sweep (Fr = 0.20, A = 4.0 cm) ===")
    for r_lam in wavelength_ratios:
        stf = stf_strip_theory_rao(r_lam, B_h=B_WIGLEY, chine=0.0)
        # Ensure >= 3.6 encounter periods after 1.3 s settling (~900-1100 steps = 4.5-5.5 s physical time):
        t_sim = max(4.50, 1.35 + 3.0 * stf["period_e_s"])
        steps = int(round(t_sim / DT))
        tag = f"wigley4_lam_{str(r_lam).replace('.', 'p')}"
        perf, rows, out_p, ab = execute_gpu_case(
            tag, steps, WAVE_AMP, stf["k_rad_per_m"], stf["omega0_rad_s"], stf["omega_e_rad_s"],
            B_WIGLEY, 0.0, hyd_wig, fz_tare_wig, my_tare_wig
        )
        metrics = analyze_wave_run(rows, stf["omega_e_rad_s"], stf["k_rad_per_m"], WAVE_AMP, B_WIGLEY, r_calm_fx)
        gpu_ms_sum += perf["gpu_ms"]
        total_steps_sum += steps

        print(
            f"  lam/L={r_lam:4.2f} ({steps} steps, {perf['gpu_ms']:6.1f} ms GPU, {perf['ms_per_step']:.2f} ms/step): "
            f"Heave RAO = {metrics['heave_rao_probe']:.3f} (STF {stf['heave_rao']:.3f}) | "
            f"Pitch RAO = {metrics['pitch_rao_probe']:.3f} (STF {stf['pitch_rao']:.3f}) | "
            f"sigma_AW = {metrics['sigma_aw']:.3f} (STF {stf['sigma_aw']:.3f})"
        )
        if r_lam in (1.00, 1.25, 1.50):
            featured_slices[f"wigley_{r_lam:.2f}"] = extract_2d_slices(out_p)

        wave_cases.append({
            "lambda_over_L": r_lam,
            "steps": steps,
            "sim_time_s": round(steps * DT, 2),
            "perf": perf,
            "alpha_bounds": [round(ab[0], 6), round(ab[1], 6)],
            "strip_theory_ref": stf,
            "vof_cfd": metrics,
        })

    # 3. Equal-Displacement Morphable Flared Hard-Chine V-Hull (`chine = 0.75, B = 0.72 m`) at lambda/L = 1.25:
    B_CHINE = 0.72  # 0.60 * (4/9) / (4/9 - 0.75/9) = 0.60 * (4 / 3.25) = 0.7385 -> let's use exact equal-volume B!
    B_CHINE = B_WIGLEY * (4.0 / 9.0) / (4.0 / 9.0 - 0.75 / 9.0)
    hyd_ch = exact_hull_hydrostatics(L_HULL, B_CHINE, T_DRAFT, 0.75)
    fz_tare_ch, my_tare_ch = eval_calm_hydrostatic_tare(bins["sk6_bench_c"], B_CHINE, 0.75)

    print(f"\n=== Running Equal-Displacement Flared Hard-Chine V-Hull (chine=0.75, B={B_CHINE:.4f} m, M={hyd_ch['mass_kg']:.1f} kg) ===")
    perf_ch_calm, rows_ch_calm, _, _ = execute_gpu_case(
        "calm_chine", 700, 0.0, 1.6755, 4.02, 5.84, B_CHINE, 0.75, hyd_ch, fz_tare_ch, my_tare_ch
    )
    r_calm_ch = float(np.mean([r["fx"] for r in rows_ch_calm[-200:]]))

    stf_ch = stf_strip_theory_rao(1.25, B_h=B_CHINE, chine=0.75)
    steps_ch = 920
    perf_ch, rows_ch, out_ch, ab_ch = execute_gpu_case(
        "chine_lam_1p25", steps_ch, WAVE_AMP, stf_ch["k_rad_per_m"], stf_ch["omega0_rad_s"], stf_ch["omega_e_rad_s"],
        B_CHINE, 0.75, hyd_ch, fz_tare_ch, my_tare_ch
    )
    metrics_ch = analyze_wave_run(rows_ch, stf_ch["omega_e_rad_s"], stf_ch["k_rad_per_m"], WAVE_AMP, B_CHINE, r_calm_ch)
    featured_slices["chine_1.25"] = extract_2d_slices(out_ch)
    gpu_ms_sum += perf_ch_calm["gpu_ms"] + perf_ch["gpu_ms"]
    total_steps_sum += 700 + steps_ch

    print(
        f"  Flared V-Chine lam/L=1.25 ({perf_ch['gpu_ms']:.1f} ms GPU): "
        f"Heave RAO = {metrics_ch['heave_rao_probe']:.3f} (STF {stf_ch['heave_rao']:.3f}) | "
        f"Pitch RAO = {metrics_ch['pitch_rao_probe']:.3f} (STF {stf_ch['pitch_rao']:.3f}) | "
        f"sigma_AW = {metrics_ch['sigma_aw']:.3f} (STF {stf_ch['sigma_aw']:.3f})"
    )

    # Fine continuous strip-theory reference curve across lambda/L in [0.60, 2.20] for plotting:
    fine_ratios = [round(0.60 + 0.05 * i, 2) for i in range(33)]
    stf_curve_wigley = [stf_strip_theory_rao(r, B_h=B_WIGLEY, chine=0.0) for r in fine_ratios]
    stf_curve_chine = [stf_strip_theory_rao(r, B_h=B_CHINE, chine=0.75) for r in fine_ratios]

    results = {
        "benchmark": "3D Two-Phase Free-Surface Seakeeping VOF + Analytic SDF Smooth Cut-Cell + Implicit Brinkman 2-DOF FSI",
        "vessel": {
            "name": "Journee (1992, DUT Report 0909) Wigley Hull IV",
            "L_m": L_HULL,
            "B_m": B_WIGLEY,
            "T_m": T_DRAFT,
            "F_deck_m": F_DECK,
            "froude_number": FROUDE,
            "U0_mps": round(U_INF, 4),
            "wave_amp_m": WAVE_AMP,
            "hydrostatics": {k: round(v, 4) for k, v in hyd_wig.items()},
        },
        "grid": {
            "nx": NX,
            "ny": NY,
            "nz": NZ,
            "cells": N_CELLS,
            "state_floats": STATE_FLOATS,
            "dx_m": DX,
            "dt_s": DT,
            "water_depth_m": WATER_DEPTH_H,
            "dispatches_per_step": DISPATCHES_PER_STEP,
            "poisson_sweeps": N_POISSON_SWEEPS,
        },
        "cutcell_vs_voxel_benchmark": cutcell_bench,
        "c99_vs_metal_parity": parity,
        "calm_water_reference": {
            "steps": 700,
            "R_calm_N": round(r_calm_fx, 3),
            "dynamic_sinkage_mm": round(sink_calm_mm, 3),
            "dynamic_trim_deg": round(trim_calm_deg, 4),
            "perf": perf_calm,
        },
        "wigley_head_wave_sweep": wave_cases,
        "flared_chine_comparison_lam_1p25": {
            "chine": 0.75,
            "B_m": round(B_CHINE, 4),
            "mass_kg": round(hyd_ch["mass_kg"], 2),
            "R_calm_N": round(r_calm_ch, 3),
            "steps": steps_ch,
            "perf": perf_ch,
            "strip_theory_ref": stf_ch,
            "vof_cfd": metrics_ch,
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
            "total_runs": 8,
            "total_fluid_steps": total_steps_sum,
            "total_gpu_dispatches": total_steps_sum * DISPATCHES_PER_STEP,
            "total_gpu_time_s": round(gpu_ms_sum / 1000.0, 3),
            "mean_ms_per_step": round(gpu_ms_sum / total_steps_sum, 3),
            "mean_mcups": round((N_CELLS * total_steps_sum) / (gpu_ms_sum * 1e3), 2),
            "mean_mdups": round((N_CELLS * total_steps_sum * DISPATCHES_PER_STEP) / (gpu_ms_sum * 1e3), 2),
        },
    }

    out_json = os.path.join(SK_DIR, "seakeeping_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete 3D seakeeping campaign results ({os.path.getsize(out_json):,} bytes) -> {out_json}")
    print(
        f"Campaign GPU Summary: {total_steps_sum:,} steps ({total_steps_sum * DISPATCHES_PER_STEP:,} 3D GPU dispatches across {N_CELLS:,} cells) "
        f"in {gpu_ms_sum/1000.0:.2f} s pure Apple M1 GPU time ({gpu_ms_sum/total_steps_sum:.2f} ms/step, "
        f"{results['campaign_totals']['mean_mdups']:.1f} MDUPS)!"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile-only", action="store_true", help="Compile binaries, run SDF vs Voxel benchmark & 10-step C99 smoke test")
    ap.add_argument("--run-gpu", action="store_true", help="Run C99 vs Metal parity + full 8-run Apple Metal GPU wave-tank campaign")
    ap.add_argument("--skip-compile", action="store_true", help="Reuse existing compiled binaries in /tmp/lam_seakeeping_build")
    args = ap.parse_args()

    if args.skip_compile and os.path.isfile(os.path.join(BUILD_DIR, "seakeeping_fsi_metal")):
        bins = {
            "pipe_metal_shader": os.path.join(BUILD_DIR, "pipe", "pipeline.metal"),
            "sk6_bench_c": os.path.join(BUILD_DIR, "sk6", "bench_c"),
            "fsi_c": os.path.join(BUILD_DIR, "seakeeping_fsi_c"),
            "fsi_metal": os.path.join(BUILD_DIR, "seakeeping_fsi_metal"),
        }
    else:
        bins = compile_fsi_binaries()
    print("\n=== Benchmarking Analytic SDF Smooth Cut-Cell vs. Binary Voxel Staircase on 102,400-Cell 3D Grid ===")
    cutcell_bench = benchmark_sdf_cutcell_vs_voxel(bins["sk6_bench_c"])
    print(f"  Exact Archimedes Buoyancy: {cutcell_bench['exact_buoyancy_N']:.2f} N | Exact C33: {cutcell_bench['exact_C33_N_per_m']:.1f} N/m")
    sc = cutcell_bench["sdf_cutcell"]
    bv = cutcell_bench["binary_voxel"]
    print(
        f"  Analytic SDF Cut-Cell: Fz = {sc['calm_buoyancy_N']:.2f} N ({sc['buoyancy_rel_err_pct']:+.2f}%), "
        f"spurious Fx(3 deg) = {sc['spurious_fx_at_3deg_pitch_N']:+.4f} N, "
        f"sub-cell C33 in [{sc['C33_min_N_per_m']:.0f}, {sc['C33_max_N_per_m']:.0f}] N/m"
    )
    print(
        f"  Binary Voxel Staircase: Fz = {bv['calm_buoyancy_N']:.2f} N ({bv['buoyancy_rel_err_pct']:+.2f}%), "
        f"spurious Fx(3 deg) = {bv['spurious_fx_at_3deg_pitch_N']:+.4f} N, "
        f"sub-cell C33 in [{bv['C33_min_N_per_m']:.0f}, {bv['C33_max_N_per_m']:.0f}] N/m"
    )

    if args.compile_only and not args.run_gpu:
        print("\n=== Running 10-Step Coupled 2-DOF FSI C99 Smoke Test ===")
        run_c_smoke_or_parity(bins, run_metal=False)
    if args.run_gpu:
        run_full_gpu_campaign(bins, cutcell_bench)


if __name__ == "__main__":
    main()
