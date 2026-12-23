#!/usr/bin/env python3
"""
Settled interFoam SDF forces as a body moves by a fraction of a grid cell.

A real hull or foil has the same drag wherever it sits on the grid, so the spread over shifts is numerical error.
Runs the coupled solver to 3.2 s, then averages 80 force samples up to 6.4 s. Example:

  python3 scripts/study_sdf_position.py wigley --scale 1 --axis y --shifts 0 0.25 0.5
  python3 scripts/study_sdf_position.py h105 --scale 2 --axis z --shifts 0 0.25 0.5 0.75 --mode les

Shifting along z also changes the depth of the body by that fraction of a cell.
Needs Metal. At scale 2 each shift takes several times longer than at scale 1.
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import subprocess

import numpy as np

from gen_lam_interfoam import GRAV
from lam_cli import find_lam_bin
from lam_sim import compile_kernel, compile_pipeline
from validate_interfoam_sdf import (
    append_tail,
    apply_solid_vel_init,
    build_base_tank_sdf,
    far_away_hull,
    h105_strut_foils,
    pack_foil3d_f32,
    pack_pose_f32,
    pack_two_level_dims_f32,
    pack_two_level_geom_f32,
)
from validate_lbm_sdf import ensure_wigley_brick
from validate_sdf_grid_convergence import (
    BUILD_ROOT,
    IF_CORPUS,
    ROOT,
    make_if_sched,
    read_two_level_brick_laminate,
)

SETTLE_S, AVERAGE_S, SAMPLE_S = 3.2, 3.2, 0.04
CASES = {
    # dims, dx, dt, speed, grid origin (x, z), waterline z
    "wigley": ((112, 36, 36), 0.042, 0.004, 0.25 * math.sqrt(GRAV * 2.5), (-1.80, -0.84), 0.0),
    "h105": ((96, 48, 48), 0.040, 0.003, 1.95, (0.0, 0.0), 1.04),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", choices=sorted(CASES))
    ap.add_argument("--scale", type=int, default=1, help="Grid refinement factor")
    ap.add_argument("--axis", choices="xyz", default="y")
    ap.add_argument("--shifts", type=float, nargs="+", default=[0.0, 0.25, 0.5], help="Shifts in cells")
    ap.add_argument("--mode", choices=("sa", "les"), default="sa")
    ap.add_argument("--poisson", type=int, default=12, help="Pressure sweeps per step")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    dims0, dx0, dt0, speed, (ox, oz), z_ref = CASES[args.case]
    dims = tuple(n * args.scale for n in dims0)
    n = math.prod(dims)
    dx, dt = dx0 / args.scale, dt0 / args.scale
    origin = [ox, -0.5 * dims[1] * dx, oz]
    cfg = (dt, dx, speed, 1.0, 0.78, 0.58)
    foils = h105_strut_foils() if args.case == "h105" else []
    brick = far_away_hull() if foils else read_two_level_brick_laminate(ensure_wigley_brick(ROOT))

    work = os.path.join(BUILD_ROOT, f"pos_{args.case}_{args.scale}_{args.axis}_{args.mode}_{args.poisson}")
    geom_dir, diag_dir, pipe_dir = (os.path.join(work, d) for d in ("geom", "diag", "pipe"))
    kernel = "if0_sdf_two_level_craft_geom" if foils else "if0_sdf_two_level_geom"
    sizes = f"P={len(brick['pool_f32'])},S={len(brick['slots'])},C={len(brick['coarse_f32'])}"
    compile_kernel(lam_bin, IF_CORPUS, kernel, geom_dir, dims=f"N={n},{sizes}")
    compile_kernel(lam_bin, IF_CORPUS, "if6_sdf_two_phase_forces", diag_dir, dims=f"N={n}")
    compile_pipeline(lam_bin, IF_CORPUS, make_if_sched(args.mode, args.poisson), n, pipe_dir)

    base = build_base_tank_sdf(
        dims, tuple(origin), dx, z_ref, speed, sponge_in=6 * args.scale, sponge_out=10 * args.scale,
    )
    state_in, state_out = os.path.join(work, "in.bin"), os.path.join(work, "out.bin")

    def run(exe_dir: str, exe: str, src: str, dst: str, steps: int) -> None:
        subprocess.run([os.path.join(exe_dir, exe), src, dst, str(steps)], check=True, capture_output=True)

    def forces() -> tuple[float, float]:
        diag_out = os.path.join(work, "diag.bin")
        run(diag_dir, "bench_metal", state_in, diag_out, 1)
        with open(diag_out, "rb") as f:
            return struct.unpack("<6f", f.read(24))[4:]

    def write_state(cells: np.ndarray) -> None:
        cells.astype(np.float32).tofile(state_out)
        append_tail(state_out, state_in, dims, cfg)

    results = []
    for shift in args.shifts:
        org = list(origin)
        org["xyz".index(args.axis)] += shift * dx
        np.concatenate([
            base.reshape(-1), brick["pool_f32"], brick["slots"].astype(np.float32), brick["coarse_f32"],
            pack_two_level_dims_f32(brick), pack_two_level_geom_f32(brick),
            pack_pose_f32((0.0,) * 3, (0.0,) * 3, (1.0, 0.0, 0.0, 0.0), 0.0),
            [x for f in foils for x in pack_foil3d_f32(f)], [*dims, *org, dx, 0.65 * dx],
        ]).astype(np.float32).tofile(state_in)
        run(geom_dir, "bench_metal", state_in, state_out, 1)
        cells = apply_solid_vel_init(np.fromfile(state_out, np.float32).reshape(dims + (15,)), dx)

        rest = cells.copy()
        rest[..., 6:9] = 0.0
        write_state(rest)
        buoyancy = forces()[1]

        write_state(cells)
        chunk = round(SAMPLE_S / dt)
        run(pipe_dir, "pipe_metal", state_in, state_out, round(SETTLE_S / dt))
        append_tail(state_out, state_in, dims, cfg)
        samples = []
        for _ in range(round(AVERAGE_S / SAMPLE_S)):
            run(pipe_dir, "pipe_metal", state_in, state_out, chunk)
            append_tail(state_out, state_in, dims, cfg)
            samples.append(forces())
        half = len(samples) // 2
        drag, lift = np.mean(samples, axis=0)
        first, second = np.mean(samples[:half], axis=0)[0], np.mean(samples[half:], axis=0)[0]
        lift -= buoyancy
        results.append((drag, lift))
        line = f"{args.case} {args.scale}x {args.mode} {args.axis}+{shift:<5} drag {drag:7.2f} N (halves {first:.2f} / {second:.2f})"
        if foils:
            line += f"  lift {lift:7.1f} N  L/D {lift / drag:.3f}"
        else:
            line += f"  Ct {drag / (0.5 * 1000.0 * speed ** 2 * 0.931):.5f}"
        print(line, flush=True)

    drags, lifts = np.array(results).T
    for name, vals in [("drag", drags)] + ([("lift", lifts)] if foils else []):
        lo, hi = vals.min(), vals.max()
        print(f"{name} range {lo:.2f} to {hi:.2f} N" + (f", spread {100 * (hi / lo - 1):.1f}%" if lo > 0.0 else ""))


if __name__ == "__main__":
    main()
