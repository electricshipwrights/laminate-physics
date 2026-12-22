#!/usr/bin/env python3
"""
3D MARIN / Kleefsman (2005) Dam-Break Volumetric GPU Simulation & 3D Isosurface Animator.

Modes (split cleanly so only `--run-gpu` touches Metal hardware):
  1. `--prep`:    Compiles `interfoam.lam` pipeline (`112 x 40 x 46 = 206,080` 3D cells) via `./lam pipeline`
                  and compiles `scripts/surface_nets_3d.c` (`clang -O3`).
  2. `--run-gpu`: Steps 1,600 physical steps (`t = 0.00 .. 1.44 s`, 49 3D snapshots every 0.030 s) on Apple M1 Metal GPU.
  3. `--post`:    Extracts 49 watertight 3D Surface-Nets meshes (`lam_interfoam/dambreak_3d_anim.json` for WebGL),
                  renders 49 2x2-SSAA 3D perspective frames with synchronized HUD, and encodes `docs/dambreak_3d.gif` via ffmpeg.
"""
import argparse
import base64
import json
import os
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cache import compute_source_digest, user_work_dir, verify_work_digest, write_work_digest
from lam_cli import find_lam_bin
from lam_sim import _clang_cmd, compile_pipeline
import struct
import subprocess
import zlib
import numpy as np

from run_interfoam_marin import (
    CORPUS,
    PROBS,
    GRAV,
    RHO_A,
    DRHO,
    MARIN_EXP_H4,
    MARIN_EXP_H2,
    MARIN_EXP_P1,
    build_marin_tank_state,
    pack_tail_bytes,
    write_full_input,
    read_state_tensor,
    parse_pipe_metrics,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IF_DIR = os.path.join(ROOT, "lam_interfoam")
DOCS_DIR = os.path.join(ROOT, "docs")
WORK_DIR = user_work_dir("marin_3d_anim")
SNAP_DIR = os.path.join(WORK_DIR, "snaps")
PPM_DIR = os.path.join(WORK_DIR, "ppms")

NX, NY, NZ = 112, 40, 46  # 206,080 3D cells (dx = 2.927 cm)
DT = 0.0009               # 0.9 ms/step -> 1,600 steps = 1.440 s physical flow
CHUNK_STEPS = 32          # 32 * 0.0009 = 0.0288 s per frame
N_CHUNKS = 50             # 51 frames total: t = 0.000 .. 1.440 s!
SCHEDULE_ANIM = (
    "if2_mom_sa_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:18,"
    "if1a_cicsam_limiters:1,if1b_cicsam_advance:1,"
    "if1a_cicsam_limiters:1,if1b_cicsam_advance:1,"
    "if5_vel_correct:1"
)


def _anim_source_digest() -> str:
    return compute_source_digest(
        find_lam_bin(ROOT),
        CORPUS,
        f"marin_3d_anim:{NX}x{NY}x{NZ}:{SCHEDULE_ANIM}",
        extra_files=[os.path.join(ROOT, "scripts", "surface_nets_3d.c")],
    )


def do_prep():
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(SNAP_DIR, exist_ok=True)
    os.makedirs(PPM_DIR, exist_ok=True)

    n_cells = NX * NY * NZ
    source_digest = _anim_source_digest()
    print(f"1. Compiling 25-dispatch/step Laminate 3D interFoam pipeline for {NX}x{NY}x{NZ} = {n_cells:,} cells...")
    compile_pipeline(find_lam_bin(ROOT), CORPUS, SCHEDULE_ANIM, n_cells, os.path.join(WORK_DIR, "pipe"))

    print("2. Compiling C99 3D Surface-Nets extractor & 2x2-SSAA water renderer...")
    subprocess.run(
        _clang_cmd() + [
            "-O3", "-ffast-math",
            "-o", os.path.join(WORK_DIR, "surface_nets_3d"),
            os.path.join(ROOT, "scripts", "surface_nets_3d.c"),
            "-lm",
        ],
        check=True,
    )

    cells_np, dx, _, _, _, _ = build_marin_tank_state(NX, NY, NZ)
    cfg = (DT, dx, 0.0, 1.0, 0.75, 0.45)
    tail = pack_tail_bytes((NX, NY, NZ), cfg)
    write_full_input(os.path.join(SNAP_DIR, "frame_000.bin"), cells_np, tail)
    write_work_digest(WORK_DIR, source_digest, context="gen_dambreak_3d_anim --prep")
    print(f"Prepared initial 3D MARIN tank state ({n_cells:,} cells, dx={dx*100:.2f} cm) in {SNAP_DIR}/frame_000.bin")


def do_run_gpu():
    verify_work_digest(WORK_DIR, _anim_source_digest(), context="gen_dambreak_3d_anim --run-gpu")
    cells_np, dx, _, _, _, _ = build_marin_tank_state(NX, NY, NZ)
    cfg = (DT, dx, 0.0, 1.0, 0.75, 0.45)
    tail = pack_tail_bytes((NX, NY, NZ), cfg)
    pipe_m = os.path.join(WORK_DIR, "pipe", "pipe_metal")

    cur_in = os.path.join(SNAP_DIR, "frame_000.bin")
    if not os.path.exists(cur_in):
        write_full_input(cur_in, cells_np, tail)

    tot_gpu_ms = 0.0
    raw_out = os.path.join(WORK_DIR, "raw_out.bin")
    for k in range(1, N_CHUNKS + 1):
        res = subprocess.run([pipe_m, cur_in, raw_out, str(CHUNK_STEPS)], capture_output=True, text=True, check=True)
        mm = parse_pipe_metrics(res.stdout)
        tot_gpu_ms += mm["total_or_gpu_ms"]
        st = read_state_tensor(raw_out, NX, NY, NZ)
        next_in = os.path.join(SNAP_DIR, f"frame_{k:03d}.bin")
        write_full_input(next_in, st, tail)
        cur_in = next_in
        if k % 10 == 0 or k == N_CHUNKS:
            t_s = k * CHUNK_STEPS * DT
            print(f"  Frame {k:02d}/{N_CHUNKS} (t = {t_s:.3f} s) | chunk gpu_ms = {mm['total_or_gpu_ms']:.1f} ms ({mm['mdups']:.1f} MDUPS)")

    meta = {
        "nx": NX, "ny": NY, "nz": NZ, "cells": NX * NY * NZ,
        "dt": DT, "chunk_steps": CHUNK_STEPS, "n_frames": N_CHUNKS + 1,
        "total_gpu_ms": round(tot_gpu_ms, 2),
    }
    with open(os.path.join(WORK_DIR, "gpu_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Completed {N_CHUNKS * CHUNK_STEPS:,} 3D GPU steps across {N_CHUNKS + 1} frames in {tot_gpu_ms/1000.0:.2f} s GPU time!")


def pack_frame_soa_delta(raw_mesh):
    if len(raw_mesh) < 8:
        raise ValueError(f"Truncated binary mesh header ({len(raw_mesh)} bytes)")
    nv, nq = struct.unpack("<2I", raw_mesh[:8])
    if nv > 65535:
        raise ValueError(f"Mesh vertex count {nv} exceeds uint16_t SOA format limit (65535)")
    expected_bytes = 8 + nv * 8 + nq * 8 + nq
    if len(raw_mesh) != expected_bytes:
        raise ValueError(
            f"Binary mesh byte length mismatch: got {len(raw_mesh)}, expected {expected_bytes} for nv={nv}, nq={nq}"
        )
    v_off = 8
    v_bytes = nv * 8
    q_off = v_off + v_bytes
    q_bytes = nq * 8
    p_off = q_off + q_bytes

    v_u16 = np.frombuffer(raw_mesh, dtype="<u2", offset=v_off, count=nv * 4).reshape(nv, 4)
    v_u8 = np.frombuffer(raw_mesh, dtype=np.uint8, offset=v_off, count=v_bytes).reshape(nv, 8)
    q_u16 = np.frombuffer(raw_mesh, dtype="<u2", offset=q_off, count=nq * 4).reshape(nq, 4)
    q_pl = np.frombuffer(raw_mesh, dtype=np.uint8, offset=p_off, count=nq)

    def delta_u16_col(col):
        d = np.empty_like(col, dtype="<u2")
        if len(col) > 0:
            d[0] = col[0]
            d[1:] = (col[1:].astype(np.int32) - col[:-1].astype(np.int32)) & 0xFFFF
        return d.tobytes()

    def delta_u8_col(col):
        d = np.empty_like(col, dtype=np.uint8)
        if len(col) > 0:
            d[0] = col[0]
            d[1:] = (col[1:].astype(np.int16) - col[:-1].astype(np.int16)) & 0xFF
        return d.tobytes()

    parts = [
        struct.pack("<2I", nv, nq),
        delta_u16_col(v_u16[:, 0]),
        delta_u16_col(v_u16[:, 1]),
        delta_u16_col(v_u16[:, 2]),
        delta_u8_col(v_u8[:, 6]),
        delta_u16_col(q_u16[:, 0]),
        delta_u16_col(q_u16[:, 1]),
        delta_u16_col(q_u16[:, 2]),
        delta_u16_col(q_u16[:, 3]),
        q_pl.tobytes(),
    ]
    return nv, nq, b"".join(parts)


def do_post():
    verify_work_digest(WORK_DIR, _anim_source_digest(), context="gen_dambreak_3d_anim --post")
    os.makedirs(PPM_DIR, exist_ok=True)
    _, dx, x_g, y_g, z_g, obs_mask = build_marin_tank_state(NX, NY, NZ)
    sn_bin = os.path.join(WORK_DIR, "surface_nets_3d")

    mid_y = NY // 2
    ix_h4 = int(round(0.582 / dx + 0.5))
    ix_h2 = int(round(2.228 / dx + 0.5))
    obs_ix_min = int(np.min(np.where(obs_mask[:, mid_y, 1])[0]))
    ix_p1 = obs_ix_min - 1
    iz_p1 = 2

    # Full interior fluid block [1..NX-2, 3..NY-4, 1..NZ-2] -> 100% 1:1 full resolution for BOTH GIF and WebGL!
    ix0, ix1 = 1, NX - 1   # 110 interior cells along x (0 .. 3.22 m)
    iy0, iy1 = 3, NY - 3   # 34 interior cells along y (-0.50 .. +0.50 m)
    iz0, iz1 = 1, NZ - 1   # 44 interior cells along z (0 .. 1.29 m)

    frames_meta = []
    stream_chunks = []
    tot_raw_bytes = 0

    for k in range(N_CHUNKS + 1):
        snap_path = os.path.join(SNAP_DIR, f"frame_{k:03d}.bin")
        st = read_state_tensor(snap_path, NX, NY, NZ)
        t_sec = round(k * CHUNK_STEPS * DT, 4)

        alpha_full = st[..., 0].copy()
        alpha_full[obs_mask] = 0.0  # carve solid MARIN box cleanly out of water body
        u, v, w = st[..., 4], st[..., 5], st[..., 6]
        spd_full = np.sqrt(u * u + v * v + w * w).astype(np.float32)

        # Measure virtual MARIN sensors H4, H2, P1
        h4_m = float(np.sum(st[ix_h4, mid_y, 1:-1, 0]) * dx)
        h2_m = float(np.sum(st[ix_h2, mid_y, 1:-1, 0]) * dx)
        a_p1 = float(st[ix_p1, mid_y, iz_p1, 0])
        rho_p1 = RHO_A + DRHO * a_p1
        p_tot_p1 = float(st[ix_p1, mid_y, iz_p1, 7]) - rho_p1 * float(st[ix_p1, mid_y, iz_p1, 2])
        p_ref_atm = -RHO_A * GRAV * (0.030 - 0.275)
        p1_kpa = max(0.0, (p_tot_p1 - p_ref_atm) / 1000.0)

        # Full-resolution padded field for BOTH 2x2-SSAA 3D GIF AND full-resolution WebGL 3D orbit meshes!
        sub_a = alpha_full[ix0:ix1, iy0:iy1, iz0:iz1]
        sub_s = spd_full[ix0:ix1, iy0:iy1, iz0:iz1]
        pad_a = np.pad(sub_a, 1, mode="constant", constant_values=0.0).astype(np.float32)
        pad_s = np.pad(sub_s, 1, mode="edge").astype(np.float32)

        full_in = os.path.join(WORK_DIR, "sn_full_in.bin")
        with open(full_in, "wb") as f:
            pad_a.tofile(f)
            pad_s.tofile(f)

        x_start = float(x_g[ix0, 0, 0] - dx)
        y_start = float(y_g[0, iy0, 0] - dx)
        z_start = float(z_g[0, 0, iz0] - dx)
        ppm_out = os.path.join(PPM_DIR, f"frame_{k:03d}.ppm")
        full_mesh_path = os.path.join(WORK_DIR, "tmp_full_mesh.bin")
        az_deg = -60.0 + 13.0 * (k / float(N_CHUNKS))
        hud_str = f"t = {t_sec:.2f} s | P1 = {p1_kpa:.2f} kPa | H4 = {h4_m:.2f} m | H2 = {h2_m:.2f} m"
        subprocess.run([
            sn_bin, full_in,
            str(pad_a.shape[0]), str(pad_a.shape[1]), str(pad_a.shape[2]),
            f"{x_start:.6f}", f"{dx:.6f}",
            f"{y_start:.6f}", f"{dx:.6f}",
            f"{z_start:.6f}", f"{dx:.6f}",
            full_mesh_path, ppm_out, f"{az_deg:.3f}", hud_str,
        ], check=True)

        raw_mesh = open(full_mesh_path, "rb").read()
        nv, nq, soa_chunk = pack_frame_soa_delta(raw_mesh)
        tot_raw_bytes += len(soa_chunk)
        stream_chunks.append(soa_chunk)
        frames_meta.append({
            "t": round(t_sec, 3),
            "h4": round(h4_m, 3),
            "h2": round(h2_m, 3),
            "p1": round(p1_kpa, 2),
            "nv": nv,
            "nq": nq,
            "nt": nq * 2,
        })

    # Encode 2-pass palette-optimized looping 3D animated GIF + keyframe PNGs for visual inspection!
    gif_path = os.path.join(DOCS_DIR, "dambreak_3d.gif")
    pal_path = os.path.join(WORK_DIR, "palette.png")
    ppm_pattern = os.path.join(PPM_DIR, "frame_%03d.ppm")
    subprocess.run([
        "/opt/homebrew/bin/ffmpeg", "-y", "-framerate", "20",
        "-i", ppm_pattern,
        "-vf", "palettegen=stats_mode=diff:max_colors=256",
        pal_path,
    ], check=True, capture_output=True)
    subprocess.run([
        "/opt/homebrew/bin/ffmpeg", "-y", "-framerate", "20",
        "-i", ppm_pattern, "-i", pal_path,
        "-lavfi", "paletteuse=dither=bayer:bayer_scale=3",
        "-loop", "0",
        gif_path,
    ], check=True, capture_output=True)

    # Also save 3 PNG keyframes in /tmp so we can visually inspect them with read_file!
    for kf in [0, 18, 28, 42]:
        subprocess.run([
            "/opt/homebrew/bin/ffmpeg", "-y",
            "-i", os.path.join(PPM_DIR, f"frame_{kf:03d}.ppm"),
            os.path.join(WORK_DIR, f"preview_{kf:03d}.png"),
        ], check=True, capture_output=True)

    gpu_meta = {}
    gm_path = os.path.join(WORK_DIR, "gpu_meta.json")
    if os.path.exists(gm_path):
        gpu_meta = json.load(open(gm_path))

    raw_stream = b"".join(stream_chunks)
    comp_stream = zlib.compress(raw_stream, level=9)
    comp_b64 = base64.b64encode(comp_stream).decode("ascii")

    meshes_js_path = os.path.join(DOCS_DIR, "dambreak_3d_meshes.js")
    web_payload = {
        "format": "soa_quad_delta_zlib_v2",
        "grid_full": [NX, NY, NZ],
        "tank_m": [3.22, 1.01, 1.00],
        "box_m": [2.3955, 2.5565, -0.2015, 0.2015, 0.0, 0.161],
        "quant_bounds": {"x_max": 3.22, "y_min": -0.51, "y_span": 1.02, "z_max": 1.25, "spd_max": 6.0},
        "gpu_meta": gpu_meta,
        "frames": frames_meta,
        "zlib_b64": comp_b64,
    }
    with open(meshes_js_path, "w") as f:
        f.write("window.DB3D_ANIM = ")
        json.dump(web_payload, f, separators=(",", ":"))
        f.write(";\n")

    anim_json_path = os.path.join(IF_DIR, "dambreak_3d_anim.json")
    meta_only = {
        "format": "soa_quad_delta_zlib_v2",
        "meshes_asset": "docs/dambreak_3d_meshes.js",
        "grid_full": [NX, NY, NZ],
        "tank_m": [3.22, 1.01, 1.00],
        "box_m": [2.3955, 2.5565, -0.2015, 0.2015, 0.0, 0.161],
        "gpu_meta": gpu_meta,
        "marin_exp": {"H4": MARIN_EXP_H4, "H2": MARIN_EXP_H2, "P1": MARIN_EXP_P1},
        "raw_soa_bytes": tot_raw_bytes,
        "zlib_bytes": len(comp_stream),
        "frames": frames_meta,
    }
    with open(anim_json_path, "w") as f:
        json.dump(meta_only, f, indent=2)

    print(f"Wrote {gif_path} ({os.path.getsize(gif_path):,} bytes)")
    print(f"Wrote {meshes_js_path} ({os.path.getsize(meshes_js_path):,} bytes; raw SOA={tot_raw_bytes:,} B -> zlib={len(comp_stream):,} B across {len(frames_meta)} FULL-RES 3D frames)")
    print(f"Wrote {anim_json_path} ({os.path.getsize(anim_json_path):,} bytes metadata)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--run-gpu", action="store_true")
    ap.add_argument("--post", action="store_true")
    args = ap.parse_args()
    if args.prep:
        do_prep()
    if args.run_gpu:
        do_run_gpu()
    if args.post:
        do_post()


if __name__ == "__main__":
    main()
