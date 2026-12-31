#!/usr/bin/env python3
"""Pack a laminate-physics CFD snapshot directory (`sequence.json` + `step_*.wave.{json,bin}`)
into a single-fetch `laminate_6dof_trace_v1` bundle (`<out>.6dof.json` + `<out>.waves.bin`)
for fast browser playback in the WebGL2 SDF raymarcher.

Usage:
  python3 web/sdf-raymarch/tools/pack_trace.py /path/to/snaps -o trace_bundle/run \
      --brick ../../validation/bricks/wigley_kajitani.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys


def euler_zyx_to_quat(roll: float, pitch: float, yaw: float) -> list[float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def pack_sequence(snaps_dir: str, out_base: str, brick_ref: str | None, name: str | None) -> None:
    manifest_path = os.path.join(snaps_dir, "sequence.json")
    if not os.path.isfile(manifest_path):
        raise SystemExit(f"Error: sequence.json not found in {snaps_dir}")

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    src_frames = manifest.get("frames", [])
    if not src_frames:
        raise SystemExit(f"Error: {manifest_path} contains zero frames")

    out_dir = os.path.dirname(os.path.abspath(out_base))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.basename(out_base)
    waves_bin_name = f"{stem}.waves.bin"
    waves_bin_path = os.path.join(out_dir, waves_bin_name)
    json_out_path = os.path.join(out_dir, f"{stem}.6dof.json")

    wave_grid_meta = None
    global_max_abs = 0.0
    packed_chunks: list[bytes] = []
    out_frames: list[dict] = []
    wave_presence: list[bool] = []

    for idx, fr in enumerate(src_frames):
        cg = fr.get("cg", [0.0, 0.0, 0.0])
        pivot = fr.get("pivot", [0.0, 0.0, 0.0])
        demi = float(fr.get("demihull_offset", fr.get("demihullOffset", 0.0)))
        if "quat" in fr and len(fr["quat"]) == 4:
            quat = [float(v) for v in fr["quat"]]
        elif "rpy_rad" in fr and len(fr["rpy_rad"]) == 3:
            quat = euler_zyx_to_quat(*[float(v) for v in fr["rpy_rad"]])
        else:
            roll = float(fr.get("roll_rad", 0.0))
            pitch = float(fr.get("pitch_rad", 0.0))
            yaw = float(fr.get("yaw_rad", 0.0))
            quat = euler_zyx_to_quat(roll, pitch, yaw)

        entry = {
            "step": int(fr.get("step", idx)),
            "t_s": float(fr.get("t_s", idx * 0.1)),
            "z_ref": float(fr.get("z_ref", 0.0)),
            "cg": [float(cg[0]), float(cg[1]), float(cg[2])],
            "pivot": [float(pivot[0]), float(pivot[1]), float(pivot[2])],
            "quat": quat,
            "demihull_offset": demi,
        }
        for opt_k in ("fx_n", "fy_n", "fz_n", "mx_nm", "my_nm", "mz_nm", "max_co"):
            if fr.get(opt_k) is not None:
                entry[opt_k] = float(fr[opt_k])

        wave_rel = fr.get("wave_json")
        wave_presence.append(bool(wave_rel))
        if wave_rel:
            w_json_path = os.path.join(snaps_dir, wave_rel)
            with open(w_json_path, encoding="utf-8") as wf:
                wmeta = json.load(wf)
            w_bin_path = os.path.join(os.path.dirname(w_json_path), wmeta["eta_file"])
            with open(w_bin_path, "rb") as wbf:
                raw = wbf.read()
            nx, ny = int(wmeta["nx"]), int(wmeta["ny"])
            origin = [float(wmeta["origin"][0]), float(wmeta["origin"][1])]
            spacing = [float(wmeta["spacing"][0]), float(wmeta["spacing"][1])]
            sym_y = bool(wmeta.get("sym_y", False))
            expected = nx * ny * 4
            if len(raw) != expected:
                raise SystemExit(f"Error: {w_bin_path} has {len(raw)} bytes, expected {expected}")
            if wave_grid_meta is None:
                wave_grid_meta = {
                    "nx": nx,
                    "ny": ny,
                    "origin": origin,
                    "spacing": spacing,
                    "symY": sym_y,
                    "wavesBin": waves_bin_name,
                }
            else:
                same_grid = (
                    (nx, ny) == (wave_grid_meta["nx"], wave_grid_meta["ny"])
                    and sym_y == wave_grid_meta["symY"]
                    and all(abs(a - b) <= 1e-9 for a, b in zip(origin, wave_grid_meta["origin"]))
                    and all(abs(a - b) <= 1e-9 for a, b in zip(spacing, wave_grid_meta["spacing"]))
                )
                if not same_grid:
                    raise SystemExit(
                        f"Error: inconsistent wave grid metadata at frame {idx}: "
                        f"dims={(nx, ny)}, origin={origin}, spacing={spacing}, sym_y={sym_y} vs {wave_grid_meta}"
                    )
            max_abs = float(wmeta.get("max_abs_eta", 0.0))
            if max_abs == 0.0:
                vals = struct.unpack(f"<{nx * ny}f", raw)
                max_abs = max((abs(v) for v in vals), default=0.0)
            global_max_abs = max(global_max_abs, max_abs)
            packed_chunks.append(raw)

        out_frames.append(entry)

    if any(wave_presence) and not all(wave_presence):
        missing = [i for i, has_w in enumerate(wave_presence) if not has_w]
        raise SystemExit(
            f"Error: cannot pack mixed frames with missing wave_json into contiguous wavesBin "
            f"(missing at frame indices {missing[:10]})"
        )

    if wave_grid_meta is not None:
        wave_grid_meta["maxAbsEta"] = global_max_abs
        with open(waves_bin_path, "wb") as bf:
            for chunk in packed_chunks:
                bf.write(chunk)

    default_pivot = out_frames[0]["pivot"]
    default_demi = out_frames[0]["demihull_offset"]
    bundle = {
        "format": "laminate_6dof_trace_v1",
        "name": name or os.path.basename(os.path.abspath(snaps_dir)),
        "brick": brick_ref,
        "pivot": default_pivot,
        "demihullOffset": default_demi,
        "waveGrid": wave_grid_meta,
        "frames": out_frames,
    }
    with open(json_out_path, "w", encoding="utf-8") as jf:
        json.dump(bundle, jf, indent=2)
        jf.write("\n")

    print(f"Wrote {json_out_path} ({len(out_frames)} frames)")
    if wave_grid_meta is not None:
        mb = sum(len(c) for c in packed_chunks) / (1024 * 1024)
        print(f"Wrote {waves_bin_path} ({wave_grid_meta['nx']}x{wave_grid_meta['ny']}, {mb:.2f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack laminate-physics sequence.json snapshots for WebGL2 playback")
    ap.add_argument("snaps_dir", help="Directory containing sequence.json and step_*.wave.{json,bin}")
    ap.add_argument("-o", "--out", required=True, help="Output base path (writes <out>.6dof.json + <out>.waves.bin)")
    ap.add_argument("--brick", default=None, help="Optional relative URL/path to SDFBrick .json")
    ap.add_argument("--name", default=None, help="Optional trace display name")
    args = ap.parse_args()
    pack_sequence(args.snaps_dir, args.out, args.brick, args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
