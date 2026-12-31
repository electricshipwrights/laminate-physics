#!/usr/bin/env python3
"""
64-bit Reference Oracle & Fixture Generator for `lam_vof/vof3d.lay`
(generates `lam_vof/problems.json` only; `.lay` sources are hand-written):
3D Geometric VOF (MYC normal + Scardovelli-Zaleski exact PLIC + Weymouth-Yue 2010 conservative
Strang-split advection: `vof4_plic_xyz` + `vof4_plic_zyx`).

VofCell Layout (7 floats):
  VofCell = ( (alpha, t_phase), ( (r_plus, r_minus), (phi0_x, (phi0_y, phi0_z)) ) )

Dims Layout (3 ints):
  Dims = (nx, (ny, nz))

VofCfg Layout (6 floats):
  VofCfg = ( (dt_dx, d_theta), ( (w_vl, c_weller), (iso_3d, w_cicsam) ) )
"""
import json
import math
import os
import random
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOF_DIR = os.path.join(ROOT, "lam_vof")


def jint(n):
    return {"int": int(n)}


def jpair(a, b):
    return {"pair": [a, b]}


def j_dims(d):
    return jpair(jint(d[0]), jpair(jint(d[1]), jint(d[2])))


def j_vcfg(cfg):
    dt_dx, d_theta, w_vl, c_weller, iso_3d, w_cicsam = [float(x) for x in cfg]
    return jpair(
        jpair(dt_dx, d_theta),
        jpair(jpair(w_vl, c_weller), jpair(iso_3d, w_cicsam)),
    )


def j_vcell(c):
    a, tp, rp, rm, px, py, pz = [float(x) for x in c]
    return jpair(
        jpair(a, tp),
        jpair(jpair(rp, rm), jpair(px, jpair(py, pz))),
    )


def pack_vof_binary(path, cells_flat_7, dims, cfg):
    nx, ny, nz = dims
    dt_dx, d_theta, w_vl, c_weller, iso_3d, w_cicsam = cfg
    tail = [
        float(nx), float(ny), float(nz),
        float(dt_dx), float(d_theta), float(w_vl), float(c_weller), float(iso_3d), float(w_cicsam),
    ]
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(cells_flat_7)}f", *cells_flat_7))
        f.write(struct.pack("<9f", *tail))


def clamp_py(x, lo, hi):
    return min(max(x, lo), hi)


def make_vof_fixture(seed, cfg_scheme):
    rng = random.Random(seed)
    dims = (4, 4, 4)
    nx, ny, nz = dims
    # Build discrete solenoidal phi0 from random edge streamfunctions so div(phi0) == 0 identically!
    ez = [[[rng.uniform(-0.3, 0.3) for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    ey = [[[rng.uniform(-0.3, 0.3) for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]

    tp = 0.35
    grid = []
    for ix in range(nx):
        ixp = (ix + 1) % nx
        for iy in range(ny):
            iyp = (iy + 1) % ny
            for iz in range(nz):
                izp = (iz + 1) % nz
                px = (ez[ixp][iyp][iz] - ez[ixp][iy][iz]) - (ey[ixp][iy][izp] - ey[ixp][iy][iz])
                py = -(ez[ixp][iyp][iz] - ez[ix][iyp][iz])
                pz = +(ey[ixp][iy][izp] - ey[ix][iy][izp])
                r = math.sqrt((ix - 1.5)**2 + (iy - 1.6)**2 + (iz - 1.4)**2)
                a = clamp_py(1.1 - 0.55 * r + rng.uniform(-0.08, 0.08), 0.0, 1.0)
                rp = rng.uniform(0.2, 1.0)
                rm = rng.uniform(0.2, 1.0)
                grid.append((a, tp, rp, rm, px, py, pz))

    cfg = (0.18, 0.025, cfg_scheme[0], cfg_scheme[1], cfg_scheme[2], cfg_scheme[3])
    return grid, dims, cfg


def oracle_vof4_plic_step(grid, dims, cfg, order_xyz=True):
    import plic_vof_oracle as pvo
    dt_dx, d_theta = cfg[0], cfg[1]
    alphas = [c[0] for c in grid]
    cc = [1.0 if a >= 0.5 else 0.0 for a in alphas]
    phi_x = [dt_dx * math.cos(c[1] + 0.5 * d_theta) * c[4] for c in grid]
    phi_y = [dt_dx * math.cos(c[1] + 0.5 * d_theta) * c[5] for c in grid]
    phi_z = [dt_dx * math.cos(c[1] + 0.5 * d_theta) * c[6] for c in grid]
    if order_xyz:
        a1 = pvo.plic_axis_sweep_periodic(alphas, cc, phi_x, dims, 0, f32=True)
        a2 = pvo.plic_axis_sweep_periodic(a1, cc, phi_y, dims, 1, f32=True)
        a3 = pvo.plic_axis_sweep_periodic(a2, cc, phi_z, dims, 2, f32=True)
    else:
        a1 = pvo.plic_axis_sweep_periodic(alphas, cc, phi_z, dims, 2, f32=True)
        a2 = pvo.plic_axis_sweep_periodic(a1, cc, phi_y, dims, 1, f32=True)
        a3 = pvo.plic_axis_sweep_periodic(a2, cc, phi_x, dims, 0, f32=True)
    return [(a3[i], c[1] + d_theta, c[2], c[3], c[4], c[5], c[6]) for i, c in enumerate(grid)]


def generate_problems():
    os.makedirs(VOF_DIR, exist_ok=True)
    g1, d1, c1 = make_vof_fixture(301, (1.0, 1.20, 1.0, 0.0))
    g2, d2, c2 = make_vof_fixture(402, (0.0, 0.0, 1.0, 1.0))

    for idx, (g, d, c) in enumerate([(g1, d1, c1), (g2, d2, c2)], 1):
        m0 = sum(x[0] for x in g)
        g_px = oracle_vof4_plic_step(g, d, c, order_xyz=True)
        g_pz = oracle_vof4_plic_step(g, d, c, order_xyz=False)
        assert abs(sum(x[0] for x in g_px) - m0) < 1e-13, f"PLIC XYZ mass drift on fixture {idx}"
        assert abs(sum(x[0] for x in g_pz) - m0) < 1e-13, f"PLIC ZYX mass drift on fixture {idx}"

    tcs_v4_xyz = [
        {"in": [[j_vcell(x) for x in g], j_dims(d), j_vcfg(c)], "out": [j_vcell(x) for x in oracle_vof4_plic_step(g, d, c, True)]}
        for g, d, c in [(g1, d1, c1), (g2, d2, c2)]
    ]
    tcs_v4_zyx = [
        {"in": [[j_vcell(x) for x in g], j_dims(d), j_vcfg(c)], "out": [j_vcell(x) for x in oracle_vof4_plic_step(g, d, c, False)]}
        for g, d, c in [(g1, d1, c1), (g2, d2, c2)]
    ]

    problems = [
        {
            "id": "vof4_plic_xyz",
            "title": "3D Geometric VOF: MYC-PLIC + Conservative Weymouth-Yue Split (X -> Y -> Z)",
            "effect": "( StateGrid Dims VofCfg -- StateGrid )",
            "description": "Reconstructs sharp piecewise-linear interfaces via 2-pass MYC normals and Scardovelli-Zaleski cube inversion, advecting volume fraction conservatively via Weymouth-Yue X->Y->Z split sweeps.",
            "max_dispatches": 11,
            "max_w_dyn": 1050.0,
            "tests": tcs_v4_xyz,
        },
        {
            "id": "vof4_plic_zyx",
            "title": "3D Geometric VOF: MYC-PLIC + Conservative Weymouth-Yue Split (Z -> Y -> X)",
            "effect": "( StateGrid Dims VofCfg -- StateGrid )",
            "description": "Strang-symmetric companion Z->Y->X Weymouth-Yue MYC-PLIC split step for 2nd-order time-reversible geometric VOF advection.",
            "max_dispatches": 11,
            "max_w_dyn": 1050.0,
            "tests": tcs_v4_zyx,
        },
    ]

    out_path = os.path.join(VOF_DIR, "problems.json")
    fd, tmp_path = tempfile.mkstemp(prefix=".problems.", suffix=".json", dir=VOF_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(problems, f, indent=2)
            f.write("\n")
        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    print(f"Wrote {len(problems)} PLIC problems to {out_path} ({os.path.getsize(out_path):,} bytes)!")


if __name__ == "__main__":
    generate_problems()
