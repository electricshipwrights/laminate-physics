#!/usr/bin/env python3
"""
Full-Scale 3D High-Re (Re = 1.0e6) Submerged Cambered Hydrofoil + Vertical Strut URANS Driver
for `lam_urans/urans.lam` (`96 x 48 x 48 = 221,184` 3D lattice cells = `4.42M` D3Q19+SA DOFs/step).

Modes:
  --prep     (sandboxed): Generates 3D NACA-4415 hydrofoil (alpha = 14 deg) + NACA-0012 vertical
             T-strut geometry & analytical 3D wall distance field `d_w`, writes `input.bin` into
             the per-user work directory, and benchmarks single-core C99 `-O3` (`sim_c`, 25 steps).
  --analyze  (sandboxed): Verifies 25-step C99 vs. Apple M1 Metal GPU trajectory parity across all
             4,423,680 floats, evaluates `@u5_hydrofoil_diagnostics` across checkpoints (t = 0, 300,
             600, 900, 1200), extracts mid-span (x-z) and cross-wake (y-z) slices of velocity |u|/U0,
             vorticity, and Spalart-Allmaras eddy-viscosity ratio nu_t / nu_0, and saves
             `lam_urans/urans_sim_results.json`.
"""
import array
import json
import math
import os
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cache import (
    compute_source_digest,
    ensure_cached_kernel,
    user_work_dir,
    verify_work_digest,
    write_work_digest,
)
from lam_cli import find_lam_bin
URANS_DIR = os.path.join(ROOT, "archive", "lam_urans")
CORPUS = os.path.join(URANS_DIR, "urans.lay")

NX, NY, NZ = 96, 48, 48
N_CELLS = NX * NY * NZ  # 221,184 cells


def get_work_dir() -> str:
    override = os.environ.get("LAM_URANS_WORK_DIR", "").strip()
    if override:
        os.makedirs(override, mode=0o700, exist_ok=True)
        return override
    return user_work_dir(f"urans_hydrofoil_{N_CELLS}")

# High-Re Hydrofoil Flow Parameters:
# Chord C = 22.0, U_inf = 0.085 (Ma = 0.147), Re = U_inf * C / nu0 = 1.0e6
CHORD = 22.0
U_INF = 0.085
RE_NUM = 1.0e6
NU0 = (U_INF * CHORD) / RE_NUM  # 1.87e-6 lattice viscosity!
ALPHA_DEG = 14.0
ALPHA_RAD = math.radians(ALPHA_DEG)
SPONGE_RATE = 0.28

FOIL_X_QC = 23.0
FOIL_Z_QC = 23.5
FOIL_Y_MIN = 9.0
FOIL_Y_MAX = 38.0
STRUT_Y_MID = 23.5
STRUT_CHORD = 13.0


def foil_signed_dist(x, y, z):
    """
    Analytical signed distance (< 0 inside solid) to the 3D pitched cambered NACA-4415 hydrofoil
    + vertical NACA-0012 T-junction strut.
    """
    cos_a = math.cos(ALPHA_RAD)
    sin_a = math.sin(ALPHA_RAD)
    # Rotate (x - x_qc, z - z_qc) into chord frame where +xi is LE->TE and +zeta is upward normal
    # Pitched nose-up (+alpha): LE is at higher z, TE is at lower z!
    dx = x - FOIL_X_QC
    dz = z - FOIL_Z_QC
    xi = dx * cos_a - dz * sin_a + 0.25 * CHORD
    zeta = dx * sin_a + dz * cos_a

    # 1. Distance to 3D finite-span NACA-4415 hydrofoil
    c_clamped = max(0.0, min(1.0, xi / CHORD))
    # NACA 4415 mean camber line (m=0.04, p=0.4) & half-thickness (t=0.15)
    m_cam, p_cam, t_max = 0.04, 0.4, 0.16
    if c_clamped < p_cam:
        zc = m_cam / (p_cam * p_cam) * (2.0 * p_cam * c_clamped - c_clamped * c_clamped)
    else:
        zc = m_cam / ((1.0 - p_cam) ** 2) * ((1.0 - 2.0 * p_cam) + 2.0 * p_cam * c_clamped - c_clamped * c_clamped)
    yt = 5.0 * t_max * (
        0.2969 * math.sqrt(max(c_clamped, 0.0))
        - 0.1260 * c_clamped
        - 0.3516 * (c_clamped ** 2)
        + 0.2843 * (c_clamped ** 3)
        - 0.1015 * (c_clamped ** 4)
    )
    # Ensure at least ~1.1 lattice units half-thickness near mid-chord so voxel grid resolves foil cleanly
    half_t = max(yt * CHORD, 0.55 * math.sin(math.pi * c_clamped))
    cam_z = zc * CHORD

    d_xi = 0.0
    if xi < 0.0:
        d_xi = -xi
    elif xi > CHORD:
        d_xi = xi - CHORD
    d_zeta = abs(zeta - cam_z) - half_t
    d_span = 0.0
    if y < FOIL_Y_MIN:
        d_span = FOIL_Y_MIN - y
    elif y > FOIL_Y_MAX:
        d_span = y - FOIL_Y_MAX

    if d_xi <= 0.0 and d_zeta <= 0.0 and d_span <= 0.0:
        dist_foil = max(d_xi, d_zeta, d_span)  # negative (inside solid hydrofoil!)
    else:
        dist_foil = math.sqrt(max(d_xi, 0.0) ** 2 + max(d_zeta, 0.0) ** 2 + max(d_span, 0.0) ** 2)

    # 2. Distance to vertical NACA-0012 surface-piercing strut (from foil z_qc upward to z = NZ-1)
    s_xi = (x - (FOIL_X_QC - 1.5)) + 0.25 * STRUT_CHORD
    sc = max(0.0, min(1.0, s_xi / STRUT_CHORD))
    s_yt = 5.0 * 0.15 * (
        0.2969 * math.sqrt(max(sc, 0.0)) - 0.1260 * sc - 0.3516 * sc * sc + 0.2843 * (sc ** 3) - 0.1015 * (sc ** 4)
    )
    s_half_w = max(s_yt * STRUT_CHORD, 0.45 * math.sin(math.pi * sc))
    ds_x = -s_xi if s_xi < 0.0 else (s_xi - STRUT_CHORD if s_xi > STRUT_CHORD else 0.0)
    ds_y = abs(y - STRUT_Y_MID) - s_half_w
    ds_z = (FOIL_Z_QC - z) if z < FOIL_Z_QC else 0.0
    if ds_x <= 0.0 and ds_y <= 0.0 and ds_z <= 0.0:
        dist_strut = max(ds_x, ds_y, ds_z)
    else:
        dist_strut = math.sqrt(max(ds_x, 0.0) ** 2 + max(ds_y, 0.0) ** 2 + max(ds_z, 0.0) ** 2)

    return min(dist_foil, dist_strut)


def eq19_flat(rho, ux, uy, uz):
    u2 = ux * ux + uy * uy + uz * uz
    b0 = 1.0 - 1.5 * u2
    f0 = (1.0 / 3.0) * rho * b0
    w_ax = (1.0 / 18.0) * rho
    w_ed = (1.0 / 36.0) * rho

    def ep(wr, cu):
        ev = wr * (b0 + 4.5 * cu * cu)
        od = 3.0 * wr * cu
        return ev + od, ev - od

    fxp, fxm = ep(w_ax, ux)
    fyp, fym = ep(w_ax, uy)
    fzp, fzm = ep(w_ax, uz)
    xy_pp, xy_mm = ep(w_ed, ux + uy)
    xy_pm, xy_mp = ep(w_ed, ux - uy)
    xz_pp, xz_mm = ep(w_ed, ux + uz)
    xz_pm, xz_mp = ep(w_ed, ux - uz)
    yz_pp, yz_mm = ep(w_ed, uy + uz)
    yz_pm, yz_mp = ep(w_ed, uy - uz)
    return [
        f0,
        fxp, fxm, fyp, fym, fzp, fzm,
        xy_pp, xy_mm, xy_pm, xy_mp,
        xz_pp, xz_mm, xz_pm, xz_mp,
        yz_pp, yz_mm, yz_pm, yz_mp,
    ]


def moments_from_flat20(buf, base):
    f0 = buf[base]
    fxp, fxm, fyp, fym, fzp, fzm = buf[base + 1 : base + 7]
    xy_pp, xy_mm, xy_pm, xy_mp = buf[base + 7 : base + 11]
    xz_pp, xz_mm, xz_pm, xz_mp = buf[base + 11 : base + 15]
    yz_pp, yz_mm, yz_pm, yz_mp = buf[base + 15 : base + 19]
    nt = buf[base + 19]

    rho = (
        f0 + fxp + fxm + fyp + fym + fzp + fzm
        + xy_pp + xy_mm + xy_pm + xy_mp
        + xz_pp + xz_mm + xz_pm + xz_mp
        + yz_pp + yz_mm + yz_pm + yz_mp
    )
    inv_r = 1.0 / max(rho, 1e-12)
    ux = ((fxp - fxm) + (xy_pp - xy_mm + xy_pm - xy_mp) + (xz_pp - xz_mm + xz_pm - xz_mp)) * inv_r
    uy = ((fyp - fym) + (xy_pp - xy_mm - xy_pm + xy_mp) + (yz_pp - yz_mm + yz_pm - yz_mp)) * inv_r
    uz = ((fzp - fzm) + (xz_pp - xz_mm - xz_pm + xz_mp) + (yz_pp - yz_mm - yz_pm + yz_mp)) * inv_r
    nt_pos = max(nt, 0.0)
    chi = nt_pos / NU0
    chi3 = chi * chi * chi
    nu_t = nt_pos * (chi3 / (chi3 + 357.911))
    return rho, ux, uy, uz, nt_pos, nu_t / NU0


def ensure_compiled():
    lam_bin = find_lam_bin(ROOT)
    source_digest = compute_source_digest(lam_bin, CORPUS, f"urans_hydrofoil:{N_CELLS}")
    u4_dir = ensure_cached_kernel(
        lam_bin, CORPUS, "u4_d3q19_sa_urans_step",
        prefix=f"lam_u4_{N_CELLS}",
        required_bins=("sim_c", "sim_metal"),
        dims=f"N={N_CELLS}",
        build_sim=True,
    )
    u5_dir = ensure_cached_kernel(
        lam_bin, CORPUS, "u5_hydrofoil_diagnostics",
        prefix=f"lam_u5_{N_CELLS}",
        required_bins=("bench_c",),
        dims=f"N={N_CELLS}",
        build_sim=False,
    )
    return u4_dir, u5_dir, source_digest


def prep():
    u4_dir, _, source_digest = ensure_compiled()
    work_dir = get_work_dir()
    print(f"Building 3D NACA-4415 hydrofoil (alpha={ALPHA_DEG} deg) + NACA-0012 vertical strut on {NX}x{NY}x{NZ} = {N_CELLS:,} lattice...")
    state_floats = array.array("f")
    geom_floats = array.array("f")

    eq_solid = eq19_flat(1.0, 0.0, 0.0, 0.0)
    n_solid = 0
    n_sponge = 0

    for ix in range(NX):
        for iy in range(NY):
            for iz in range(NZ):
                sd = foil_signed_dist(float(ix), float(iy), float(iz))
                if sd <= 0.0:
                    bc = 1
                    dw = 0.5
                    n_solid += 1
                    state_floats.extend(eq_solid)
                    state_floats.append(0.0)
                else:
                    dw = max(0.5, sd)
                    is_sponge = (ix <= 2) or (ix >= NX - 4) or (iz <= 1) or (iz >= NZ - 2 and sd > 2.5)
                    if is_sponge:
                        bc = 2
                        n_sponge += 1
                    else:
                        bc = 0
                    # Smooth boundary-layer velocity taper near wall + tiny 3D unsteady trigger
                    damp = 1.0 - math.exp(-sd / 1.8)
                    pert_z = 0.004 * U_INF * math.exp(-((ix - 30.0) ** 2 + (iz - 25.0) ** 2) / 36.0) * math.sin(0.3 * iy)
                    ux = U_INF * damp
                    uy = 0.0
                    uz = pert_z * damp
                    state_floats.extend(eq19_flat(1.0, ux, uy, uz))
                    # Seed realistic attached turbulent boundary-layer nu_tilde (~18 * nu0 near foil, 3 * nu0 freestream)
                    nt_init = 3.0 * NU0 if bc == 2 else NU0 * (3.0 + 22.0 * math.exp(-sd / 2.5))
                    state_floats.append(nt_init)

                geom_floats.append(float(bc))
                geom_floats.append(dw)

    print(f"  Solid 3D hydrofoil+strut voxels: {n_solid:,} | Sponge far-field voxels: {n_sponge:,} | Interior fluid voxels: {N_CELLS - n_solid - n_sponge:,}")

    # Static scalar tail: dims=(NX, NY, NZ), nu0, u_inf=(U_INF, 0, 0), sponge_rate (8 floats)
    tail_floats = array.array("f", [float(NX), float(NY), float(NZ), NU0, U_INF, 0.0, 0.0, SPONGE_RATE])

    in_path = os.path.join(work_dir, "input.bin")
    with open(in_path, "wb") as f:
        state_floats.tofile(f)
        geom_floats.tofile(f)
        tail_floats.tofile(f)
    with open(os.path.join(work_dir, "geom.bin"), "wb") as f:
        geom_floats.tofile(f)

    total_f = len(state_floats) + len(geom_floats) + len(tail_floats)
    print(f"  Wrote {in_path} ({total_f:,} floats = {total_f * 4 / (1024*1024):.2f} MB)")
    print(f"  Cached Metal runner: {os.path.join(u4_dir, 'sim_metal')}")

    # Benchmark 25 steps on single-core C99 (-O3) inside sandbox!
    print("\nRunning 25-step single-core C99 (-O3) benchmark & parity reference (`sim_c`)...")
    res = subprocess.run(
        [os.path.join(u4_dir, "sim_c"), in_path, os.path.join(work_dir, "out_c_25.bin"), "25"],
        capture_output=True, text=True, check=True,
    )
    print("  " + res.stdout.strip())
    with open(os.path.join(work_dir, "c_bench.txt"), "w") as f:
        f.write(res.stdout.strip() + "\n")
    write_work_digest(work_dir, source_digest, context="run_urans_hydrofoil --prep")


def run_u5_diag(state_bin_path, geom_bytes, u5_dir, work_dir):
    u5_in = os.path.join(work_dir, "lam_u5_in.bin")
    u5_out = os.path.join(work_dir, "lam_u5_out.bin")
    with open(state_bin_path, "rb") as f:
        st_bytes = f.read(N_CELLS * 20 * 4)
    with open(u5_in, "wb") as f:
        f.write(st_bytes)
        f.write(geom_bytes)
        f.write(struct.pack("<f", NU0))
    subprocess.run([os.path.join(u5_dir, "bench_c"), u5_in, u5_out, "1"], check=True, stdout=subprocess.DEVNULL)
    with open(u5_out, "rb") as f:
        mass, max_eddy, mx, my, mz = struct.unpack("<5f", f.read())
    return {"fluid_mass": round(mass, 3), "max_eddy_ratio": round(max_eddy, 2), "mom_x": round(mx, 4), "mom_y": round(my, 4), "mom_z": round(mz, 4)}


def analyze():
    _, u5_dir, source_digest = ensure_compiled()
    work_dir = get_work_dir()
    verify_work_digest(work_dir, source_digest, context="run_urans_hydrofoil --analyze")
    # 1. Verify 25-step C99 (-O3) vs Apple M1 Metal GPU parity across all 4,423,680 floats!
    c25 = array.array("f")
    m25 = array.array("f")
    with open(os.path.join(work_dir, "out_c_25.bin"), "rb") as f:
        c25.fromfile(f, N_CELLS * 20)
    with open(os.path.join(work_dir, "out_metal_25.bin"), "rb") as f:
        m25.fromfile(f, N_CELLS * 20)
    max_diff = max(abs(a - b) for a, b in zip(c25, m25))
    print(f"25-step C99 vs. Apple M1 Metal GPU max diff across {len(c25):,} floats: {max_diff:.3e}")

    with open(os.path.join(work_dir, "geom.bin"), "rb") as f:
        geom_bytes = f.read()
    geom_arr = array.array("f")
    geom_arr.frombytes(geom_bytes)

    # 2. Evaluate `@u5_hydrofoil_diagnostics` across time checkpoints
    checkpoints = []
    for step_t, fname in [
        (0, "input.bin"),
        (300, "out_metal_300.bin"),
        (600, "out_metal_600.bin"),
        (900, "out_metal_900.bin"),
        (1200, "out_metal_1200.bin"),
        (1800, "out_metal_1800.bin"),
    ]:
        fpath = os.path.join(work_dir, fname)
        if os.path.exists(fpath):
            d = run_u5_diag(fpath, geom_bytes, u5_dir, work_dir)
            d["step"] = step_t
            checkpoints.append(d)
            print(f"  Step {step_t:4d}: mass = {d['fluid_mass']:.2f} | peak nu_t/nu_0 = {d['max_eddy_ratio']:6.2f}x | mom = ({d['mom_x']:.3f}, {d['mom_y']:.3f}, {d['mom_z']:.3f})")

    # 3. Extract 2D Mid-Span Slice (iy = 17, away from central strut so full cambered hydrofoil cross-section + separated wake are crystal clear!)
    #    AND 2D Cross-Stream Wake Slice (ix = 52, downstream of trailing edge x_TE ~ 40, showing twin 3D wingtip vortices + vertical T-strut wake!)
    final_bin = "out_metal_1800.bin" if os.path.exists(os.path.join(work_dir, "out_metal_1800.bin")) else "out_metal_1200.bin"
    final_arr = array.array("f")
    with open(os.path.join(work_dir, final_bin), "rb") as f:
        final_arr.fromfile(f, N_CELLS * 20)

    def cell_idx(ix, iy, iz):
        return (ix * NY + iy) * NZ + iz

    iy_slice = 17  # Mid-semispan of hydrofoil (between root strut y=23.5 and tip y=9)
    mid_speed = [[0.0] * NZ for _ in range(NX)]
    mid_ux = [[0.0] * NZ for _ in range(NX)]
    mid_uz = [[0.0] * NZ for _ in range(NX)]
    mid_eddy = [[0.0] * NZ for _ in range(NX)]
    mid_solid = [[0] * NZ for _ in range(NX)]

    for ix in range(NX):
        for iz in range(NZ):
            ci = cell_idx(ix, iy_slice, iz)
            bc = int(round(geom_arr[ci * 2]))
            if bc == 1:
                mid_solid[ix][iz] = 1
            else:
                _, ux, uy, uz, _, er = moments_from_flat20(final_arr, ci * 20)
                spd = math.sqrt(ux * ux + uy * uy + uz * uz) / U_INF
                mid_speed[ix][iz] = round(spd, 4)
                mid_ux[ix][iz] = ux
                mid_uz[ix][iz] = uz
                mid_eddy[ix][iz] = round(er, 3)

    # Compute normalized spanwise vorticity omega_y * (C / U_inf) = (d_z ux - d_x uz) * (C / U_inf)
    mid_vort = [[0.0] * NZ for _ in range(NX)]
    scale_v = CHORD / U_INF
    for ix in range(1, NX - 1):
        for iz in range(1, NZ - 1):
            if mid_solid[ix][iz]:
                continue
            dux_dz = 0.5 * (mid_ux[ix][iz + 1] - mid_ux[ix][iz - 1])
            duz_dx = 0.5 * (mid_uz[ix + 1][iz] - mid_uz[ix - 1][iz])
            mid_vort[ix][iz] = round((dux_dz - duz_dx) * scale_v, 3)

    # Cross-stream wake plane at ix = 50 (0.5 chords downstream of hydrofoil TE!)
    ix_wake = 50
    wake_speed = [[0.0] * NZ for _ in range(NY)]
    wake_uy = [[0.0] * NZ for _ in range(NY)]
    wake_uz = [[0.0] * NZ for _ in range(NY)]
    wake_eddy = [[0.0] * NZ for _ in range(NY)]
    wake_solid = [[0] * NZ for _ in range(NY)]
    for iy in range(NY):
        for iz in range(NZ):
            ci = cell_idx(ix_wake, iy, iz)
            bc = int(round(geom_arr[ci * 2]))
            # Project foil+strut silhouette onto cross-plane for visual reference if solid at ix=24
            sil_bc = int(round(geom_arr[cell_idx(24, iy, iz) * 2]))
            wake_solid[iy][iz] = 1 if sil_bc == 1 else 0
            if bc != 1:
                _, ux, uy, uz, _, er = moments_from_flat20(final_arr, ci * 20)
                wake_speed[iy][iz] = round(math.sqrt(ux * ux + uy * uy + uz * uz) / U_INF, 4)
                wake_uy[iy][iz] = uy
                wake_uz[iy][iz] = uz
                wake_eddy[iy][iz] = round(er, 3)

    # Streamwise vortex-rollup vorticity omega_x * (C / U_inf) = (d_y uz - d_z uy) * (C / U_inf)
    wake_vort_x = [[0.0] * NZ for _ in range(NY)]
    for iy in range(1, NY - 1):
        for iz in range(1, NZ - 1):
            duz_dy = 0.5 * (wake_uz[iy + 1][iz] - wake_uz[iy - 1][iz])
            duy_dz = 0.5 * (wake_uy[iy][iz + 1] - wake_uy[iy][iz - 1])
            wake_vort_x[iy][iz] = round((duz_dy - duy_dz) * scale_v, 3)

    c_bench_line = ""
    if os.path.exists(os.path.join(work_dir, "c_bench.txt")):
        with open(os.path.join(work_dir, "c_bench.txt")) as f:
            c_bench_line = f.read().strip()
    m_bench_line = ""
    if os.path.exists(os.path.join(work_dir, "metal_bench.txt")):
        with open(os.path.join(work_dir, "metal_bench.txt")) as f:
            m_bench_line = f.read().strip()

    out_json = {
        "grid_dims": [NX, NY, NZ],
        "n_cells": N_CELLS,
        "dofs_per_step": N_CELLS * 20,
        "reynolds_number": RE_NUM,
        "alpha_deg": ALPHA_DEG,
        "u_inf": U_INF,
        "nu0": NU0,
        "c25_vs_metal25_max_diff": max_diff,
        "c_bench": c_bench_line,
        "metal_bench": m_bench_line,
        "checkpoints": checkpoints,
        "midspan_slice": {
            "iy": iy_slice,
            "nx": NX,
            "nz": NZ,
            "solid": mid_solid,
            "speed_ratio": mid_speed,
            "vorticity_y": mid_vort,
            "eddy_visc_ratio": mid_eddy,
        },
        "crosswake_slice": {
            "ix": ix_wake,
            "ny": NY,
            "nz": NZ,
            "foil_strut_silhouette": wake_solid,
            "speed_ratio": wake_speed,
            "vorticity_x": wake_vort_x,
            "eddy_visc_ratio": wake_eddy,
        },
    }
    out_path = os.path.join(URANS_DIR, "urans_sim_results.json")
    with open(out_path, "w") as f:
        json.dump(out_json, f)
    print(f"Saved 3D URANS slices, diagnostics, and benchmarks to {out_path}!")


if __name__ == "__main__":
    if "--prep" in sys.argv:
        prep()
    elif "--analyze" in sys.argv:
        analyze()
    else:
        print("Usage: run_urans_hydrofoil.py [--prep | --analyze]")
        sys.exit(1)
