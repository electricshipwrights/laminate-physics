#!/usr/bin/env python3
"""
Generates the real-kernel data behind the three interactive showcase demos that have no
long-running simulation results of their own (`docs/index.html` sections 13-15):

  1. `lam_hydro/stability_sweep_results.json`
       `@g5_batch_2dof_eq` 4,096-heel free-trim equilibrium sweeps (Apple Metal) at several KG
       values on the 5-station chine hull, plus `@g6_free_trim_stability` capsize summaries.
  2. `lam_froude/kernel_field_results.json`
       `@f2_katz_plotkin_4img` source/doublet and `@f3_wake_doublet_4img` wake potentials sampled
       on a transverse y-z plane at image weights w = 0 and w = 1 (the kernels are affine in w,
       which is re-verified here at w = -0.62), plus the `@f1_froude_weights` speed -> weight map.
  3. `lam_interfoam/les_stokes_anim.json`
       The 30,720-cell progressive Stokes wave from `run_interfoam_les_validation.py`, re-run in
       40-step chunks under SA-URANS and Vreman-LES to capture eta(x, t), energy and nu_t history.

Usage:  python3 scripts/gen_showcase_demo_data.py [--only hydro|froude|les]
"""
import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from lam_cli import find_lam_bin  # noqa: E402
from lam_sim import compile_kernel, compile_pipeline  # noqa: E402

HYDRO_DIR = os.path.join(ROOT, "lam_hydro")
FROUDE_DIR = os.path.join(ROOT, "lam_froude")
IF_DIR = os.path.join(ROOT, "lam_interfoam")


def read_f32(path):
    with open(path, "rb") as f:
        b = f.read()
    return list(struct.unpack("%df" % (len(b) // 4), b))


def write_f32(path, vals):
    with open(path, "wb") as f:
        f.write(struct.pack("%df" % len(vals), *vals))


def flatten_json_val(v):
    if isinstance(v, bool):
        return [1.0 if v else 0.0]
    if isinstance(v, (int, float)):
        return [float(v)]
    if isinstance(v, list):
        out = []
        for item in v:
            out.extend(flatten_json_val(item))
        return out
    if isinstance(v, dict):
        if "pair" in v:
            return flatten_json_val(v["pair"][0]) + flatten_json_val(v["pair"][1])
        if "tuple" in v:
            return flatten_json_val(v["tuple"])
    raise ValueError(f"Unsupported JSON fixture value: {v!r}")


def lam_compile(lam_bin, corpus_lay, entry, out_dir, dims=""):
    return compile_kernel(lam_bin, corpus_lay, entry, out_dir, dims=dims)


def run_kernel(build_dir, vals, backend="bench_c"):
    in_bin = os.path.join(build_dir, "in.bin")
    out_bin = os.path.join(build_dir, "out.bin")
    write_f32(in_bin, vals)
    subprocess.run([os.path.join(build_dir, backend), in_bin, out_bin, "1"], check=True, capture_output=True)
    return read_f32(out_bin)


# =============================================================================
# 1. Hydrostatics: free-trim GZ stability sweeps vs. KG
# =============================================================================

def gen_hydro(lam_bin, work):
    corpus = os.path.join(HYDRO_DIR, "hydrostatics.lay")
    bench = os.path.join(HYDRO_DIR, "bench_4096.json")
    with open(bench) as f:
        bench_prob = json.load(f)[0]
    test_in = bench_prob["tests"][0]["in"]
    hull_j, lcg, kg0, vol, heels = test_in
    stations = [{"x": s["pair"][0], "poly": [v["pair"] for v in s["pair"][1]]} for s in hull_j]
    n_heel = len(heels)

    g5_dir = lam_compile(lam_bin, corpus, "g5_batch_2dof_eq", os.path.join(work, "g5"), dims=f"H={n_heel}")
    g6_dir = lam_compile(lam_bin, corpus, "g6_free_trim_stability", os.path.join(work, "g6"), dims=f"H={n_heel}")

    base = flatten_json_val(test_in)
    n_hull = sum(1 + 2 * len(s["poly"]) for s in stations)
    assert len(base) == n_hull + 3 + n_heel
    assert abs(base[n_hull + 1] - kg0) < 1e-6 and abs(base[n_hull + 2] - vol) < 1e-6

    stride = 8
    out = {
        "source": "lam_hydro/hydrostatics.lam @g5_batch_2dof_eq + @g6_free_trim_stability (bench_4096.json hull)",
        "hull_stations": stations,
        "lcg_m": lcg,
        "target_vol_m3": vol,
        "n_heel_solved": n_heel,
        "heel_stride": stride,
        "heel_rad": [round(h, 5) for h in heels[::stride]],
        "kg_cases": [],
    }
    for kg in [0.52, 0.62, 0.72, 0.82, 0.92]:
        vals = list(base)
        vals[n_hull + 1] = kg
        gpu = run_kernel(g5_dir, vals, "bench_metal")
        cpu = run_kernel(g5_dir, vals, "bench_c")
        parity = max(abs(a - b) for a, b in zip(gpu, cpu))
        summ = run_kernel(g6_dir, vals, "bench_metal")
        zwl, theta, gz = gpu[0::3], gpu[1::3], gpu[2::3]
        out["kg_cases"].append({
            "kg_m": kg,
            "zwl_m": [round(v, 4) for v in zwl[::stride]],
            "trim_rad": [round(v, 5) for v in theta[::stride]],
            "gz_m": [round(v, 5) for v in gz[::stride]],
            "summary": {
                "trim0_rad": round(summ[0], 5),
                "max_gz_m": round(summ[1], 5),
                "avs_rad": round(summ[2], 5),
                "dyn_area_m_rad": round(summ[3], 5),
            },
            "metal_vs_c99_max_abs": parity,
        })
        print(f"  [hydro] KG={kg:.2f} m: max GZ={summ[1]:.4f} m, AVS={math.degrees(summ[2]):.1f} deg, "
              f"trim0={math.degrees(summ[0]):.2f} deg, Metal/C99 parity={parity:.2e}")
    path = os.path.join(HYDRO_DIR, "stability_sweep_results.json")
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"  wrote {path} ({os.path.getsize(path):,} bytes)")


# =============================================================================
# 2. Froude-blended panel kernels: transverse y-z potential fields
# =============================================================================

def gen_froude(lam_bin, work):
    corpus = os.path.join(FROUDE_DIR, "froude.lay")
    with open(os.path.join(FROUDE_DIR, "problems.json")) as f:
        froude_probs = {p["id"]: p for p in json.load(f)}
    f1_in = froude_probs["f1_froude_weights"]["tests"][0]["in"]
    f2_in = froude_probs["f2_katz_plotkin_4img"]["tests"][0]["in"]
    f3_in = froude_probs["f3_wake_doublet_4img"]["tests"][0]["in"]

    f1_dir = lam_compile(lam_bin, corpus, "f1_froude_weights", os.path.join(work, "f1"), dims=f"C={len(f1_in[1])}")
    f2_dir = lam_compile(lam_bin, corpus, "f2_katz_plotkin_4img", os.path.join(work, "f2"))
    f3_dir = lam_compile(lam_bin, corpus, "f3_wake_doublet_4img", os.path.join(work, "f3"))

    # Input layouts (flattened f32): f2 = field(3) verts(12) center(3) normal(3) (area, r_far)(2) w(1)
    # flags(active_primary, y_sym, has_z, surf_z)(4); f3 = field(3) wake_quad(12) chord(1) w(1) flags(3)
    f2_base = flatten_json_val(f2_in)
    f3_base = flatten_json_val(f3_in)
    assert len(f2_base) == 28 and len(f3_base) == 20
    f2_base[24:28] = [1.0, 1.0, 1.0, 0.0]  # off-panel field point, y-symmetry on, free surface at z = 0
    f3_base[17:20] = [1.0, 1.0, 0.0]

    ny, nz = 121, 61
    y_min, y_max, z_min, z_max = -1.2, 1.2, -1.2, 0.0
    ys = [y_min + (y_max - y_min) * i / (ny - 1) for i in range(ny)]
    zs = [z_min + (z_max - z_min) * j / (nz - 1) for j in range(nz)]
    x_panel = f2_base[15]          # panel centroid x
    x_wake = f3_base[3] + 0.40     # 0.40 m downstream of the trailing edge

    def f2_at(y, z, w):
        v = list(f2_base)
        v[0:3] = [x_panel, y, z]
        v[23] = w
        return run_kernel(f2_dir, v)

    def f3_at(y, z, w):
        v = list(f3_base)
        v[0:3] = [x_wake, y, z]
        v[16] = w
        return run_kernel(f3_dir, v)[0]

    fields = {k: [] for k in ("src_w0", "src_w1", "dbl_w0", "dbl_w1", "wake_w0", "wake_w1")}
    lin_err = 0.0
    for i, y in enumerate(ys):
        cols = {k: [] for k in fields}
        for j, z in enumerate(zs):
            b0, c0 = f2_at(y, z, 0.0)
            b1, c1 = f2_at(y, z, 1.0)
            w0, w1 = f3_at(y, z, 0.0), f3_at(y, z, 1.0)
            if (i * nz + j) % 97 == 0:  # affine-in-w spot check against a third real kernel evaluation
                bt, ct = f2_at(y, z, -0.62)
                wt = f3_at(y, z, -0.62)
                lin_err = max(lin_err, abs(bt - (b0 - 0.62 * (b1 - b0))), abs(ct - (c0 - 0.62 * (c1 - c0))),
                              abs(wt - (w0 - 0.62 * (w1 - w0))))
            for k, val in zip(fields, (b0, b1, c0, c1, w0, w1)):
                cols[k].append(round(val, 5))
        for k in fields:
            fields[k].append(cols[k])
        if i % 20 == 0:
            print(f"  [froude] column {i + 1}/{ny}")
    print(f"  [froude] max affine-in-w residual at w=-0.62: {lin_err:.2e}")

    # Speed -> hull image weight map from the real @f1 kernel (L_hull = 8.5 m, free surface z = 0)
    f1_base = flatten_json_val(f1_in)
    speeds = [round(0.25 * i, 2) for i in range(0, 61)]
    w_hull = []
    for u in speeds:
        v = list(f1_base)
        v[0] = u
        w_hull.append(round(run_kernel(f1_dir, v)[0], 5))

    out = {
        "source": "lam_froude/froude.lam @f1_froude_weights, @f2_katz_plotkin_4img, @f3_wake_doublet_4img (C99 -O3, f32)",
        "plane": {"ny": ny, "nz": nz, "y_min": y_min, "y_max": y_max, "z_min": z_min, "z_max": z_max,
                  "x_panel_m": round(x_panel, 4), "x_wake_m": round(x_wake, 4)},
        "panel": {"verts": [[round(c, 4) for c in f2_base[3 + 3 * k: 6 + 3 * k]] for k in range(4)],
                  "center": [round(c, 4) for c in f2_base[15:18]], "normal": [round(c, 4) for c in f2_base[18:21]]},
        "wake": {"quad": [[round(c, 4) for c in f3_base[3 + 3 * k: 6 + 3 * k]] for k in range(4)],
                 "chord_m": round(f3_base[15], 4)},
        "froude_map": {"gravity": round(f1_base[1], 5), "l_hull_m": round(f1_base[2], 4),
                       "speed_mps": speeds, "w_hull": w_hull},
        "affine_in_w_max_residual": lin_err,
        "fields": fields,
    }
    path = os.path.join(FROUDE_DIR, "kernel_field_results.json")
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"  wrote {path} ({os.path.getsize(path):,} bytes)")


# =============================================================================
# 3. interFoam SA-URANS vs. Vreman-LES: progressive Stokes wave history
# =============================================================================

def gen_les(lam_bin, work):
    import numpy as np
    import run_interfoam_les_validation as lv
    from run_interfoam_marin import pack_tail_bytes, read_state_tensor, write_full_input

    cells0, x_g, _z_g, meta = lv.build_stokes_wave_state()
    nx, ny, nz, dx = meta["nx"], meta["ny"], meta["nz"], meta["dx"]
    n_cells = nx * ny * nz
    dt, total_steps, chunk = 0.0010, 2400, 40
    tail = pack_tail_bytes((nx, ny, nz), (dt, dx, 0.0, 1.0, 0.78, 0.50))
    m0 = lv.measure_stokes_metrics(cells0, x_g, dx, meta)
    iz_lo, iz_hi = 8, 34  # nu_t slice rows kept (z = 0.15 .. 0.67 m, brackets the free surface)

    def snapshot(st, step):
        m = lv.measure_stokes_metrics(st, x_g, dx, meta)
        eta = np.mean(np.sum(st[:, :, 1:-1, 0], axis=2) * dx, axis=1) - meta["h0"]
        fr = {
            "t_s": round(step * dt, 3),
            "eta_mm": [round(float(v) * 1000.0, 2) for v in eta],
            "A1_mm": m["A1_mm"],
            "mech_energy_J": m["mech_energy_J"],
            "iface_nu_mean": m["iface_nu_over_nuw_mean"],
            "iface_nu_max": m["iface_nu_over_nuw_max"],
        }
        if step % 200 == 0:
            nu = st[:, ny // 2, iz_lo:iz_hi, 1] / lv.NU_WATER
            fr["nu_ratio_xz"] = [[int(round(float(v))) for v in row] for row in nu]
        return fr

    out = {
        "source": "lam_interfoam/interfoam.lam @if2_mom_sa_predict vs. @if2_mom_les_predict (Apple Metal pipeline, 40-step chunks)",
        "setup": {**meta, "dt_s": dt, "steps": total_steps, "chunk_steps": chunk,
                  "nu_slice_iz_lo": iz_lo, "nu_slice_iz_hi": iz_hi, "nu_slice_every_steps": 200},
        "initial": m0,
        "models": {},
    }
    for key, mom_word in [("sa_upwind", "if2_mom_sa_predict"), ("vreman_les", "if2_mom_les_predict")]:
        sched = (
            f"{mom_word}:1,if3_prgh_rhs_init:1,if4_prgh_poisson:16,"
            "if1a_cicsam_limiters:1,if1b_cicsam_advance:1,"
            "if1a_cicsam_limiters:1,if1b_cicsam_advance:1,if5_vel_correct:1"
        )
        bdir = os.path.join(work, f"stokes_{key}")
        _, pipe_m = compile_pipeline(lam_bin, lv.CORPUS, sched, n_cells, bdir)
        cur, nxt = os.path.join(bdir, "cur.bin"), os.path.join(bdir, "nxt.bin")
        write_full_input(cur, cells0, tail)
        frames = [snapshot(cells0, 0)]
        for step in range(chunk, total_steps + 1, chunk):
            subprocess.run([pipe_m, cur, nxt, str(chunk)], check=True, capture_output=True)
            st = read_state_tensor(nxt, nx, ny, nz)
            frames.append(snapshot(st, step))
            write_full_input(cur, st, tail)
        last = frames[-1]
        out["models"][key] = {
            "frames": frames,
            "amplitude_retention": round(last["A1_mm"] / m0["A1_mm"], 4),
            "energy_retention": round(last["mech_energy_J"] / m0["mech_energy_J"], 4),
        }
        print(f"  [les] {key:10s}: A1 {m0['A1_mm']:.2f} -> {last['A1_mm']:.2f} mm, "
              f"E_mech retained {out['models'][key]['energy_retention'] * 100:.1f}%, "
              f"iface nu_t/nu_w mean {last['iface_nu_mean']:.1f}x")
    path = os.path.join(IF_DIR, "les_stokes_anim.json")
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"  wrote {path} ({os.path.getsize(path):,} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["hydro", "froude", "les"])
    args = ap.parse_args()
    lam_bin = find_lam_bin(ROOT)
    work = tempfile.mkdtemp(prefix="lam_showcase_")
    try:
        for name, fn in (("hydro", gen_hydro), ("froude", gen_froude), ("les", gen_les)):
            if args.only in (None, name):
                print(f"=== {name} ===")
                fn(lam_bin, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
