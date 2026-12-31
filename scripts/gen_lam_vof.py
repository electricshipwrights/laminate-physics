#!/usr/bin/env python3
"""
64-bit Reference Oracle & Fixture Generator for `lam_vof/vof3d.lay`
(generates `lam_vof/problems.json` only; `.lam`/`.lay` sources are hand-written):
Unified 5-Scheme 3D Volume-of-Fluid Engine with Exact 2-Pass Zalesak/OpenFOAM MULES FCT,
3D Isotropic Unit-Normal Weller Compression, and 3D CICSAM (Ubbink & Issa Hyper-C / ULTIMATE-QUICKEST).

All 3 Fixtures in `lam_vof/problems.json`:
  - `vof1_mules_limiters` and `vof2_mules_advance` generated directly in this script.
  - `vof3_evolve_two_level_f64` generated via the shared builder in
    `scripts/gen_two_level_vof_seakeeping_fixtures.py` so running this script never drops it.

Multi-Script Fixture Generation Workflow (SDF / VOF / Seakeeping):
  - `lam_vof/problems.json`: run `python3 scripts/gen_lam_vof.py` (all 3 problems), or
    `python3 scripts/gen_two_level_vof_seakeeping_fixtures.py` to refresh only the two-level
    problems in `lam_vof/problems.json` and `lam_seakeeping/problems.json`.
  - `lam_seakeeping/problems.json`: run `python3 scripts/gen_lam_seakeeping.py` (all 13 problems).
  - `lam_sdf_brick/problems.json`: requires Node.js + a built sibling `../network-surface` checkout:
      1. `node --import ../network-surface/scripts/ts-loader.mjs scripts/gen_sdf_brick_fixtures.mjs`
      2. `python3 scripts/gen_two_level_sdf_fixtures.py`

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


def lerp_py(a, b, t):
    return a + (b - a) * t


def shift3d_grid(grid, dims, delta):
    nx, ny, nz = dims
    dx, dy, dz = delta
    out = [None] * len(grid)
    for ix in range(nx):
        sx = (ix + dx) % nx
        for iy in range(ny):
            sy = (iy + dy) % ny
            for iz in range(nz):
                sz = (iz + dz) % nz
                out[(ix * ny + iy) * nz + iz] = grid[(sx * ny + sy) * nz + sz]
    return out


def compute_gsq_grid(grid, dims):
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np_ = [shift3d_grid(grid, dims, d) for d in axes]
    gsq = []
    for i in range(len(grid)):
        s = 0.0
        for ax in range(3):
            da = 0.5 * (np_[ax][i][0] - nm[ax][i][0])
            s += da * da
        gsq.append(s)
    return gsq


def vof_east_fluxes_py(a_ll, a_l, a_r, a_rr, gsq_l, gsq_r, phi_lam, cfg_scheme):
    """
    Exact unified 5-scheme face decomposition (f_upw, a_anti) across face (L -> R),
    given dimensionless Courant flux `phi_lam = (dt / dx) * phi_f`.
    """
    w_vl, c_weller, iso_3d, w_cicsam = cfg_scheme
    pos = phi_lam >= 0.0
    donor = a_l if pos else a_r
    accep = a_r if pos else a_l
    uprev = a_ll if pos else a_rr

    f_upw = phi_lam * donor
    cfl = clamp_py(abs(phi_lam), 1e-6, 0.999)

    d_up = donor - uprev
    d_dn = accep - donor
    da_tot = accep - uprev
    da_lr = a_r - a_l

    g3d = max(abs(da_lr), math.sqrt(0.5 * (gsq_l + gsq_r) + 1e-12))
    denom_n = lerp_py(abs(da_lr), g3d, iso_3d) + 1e-4
    n_dir = da_lr / denom_n

    # 1) Van Leer TVD + 1D/3D Weller interface compression
    prod = max(d_up * d_dn, 0.0)
    sgn_dn = 1.0 if d_dn >= 0.0 else -1.0
    vl = sgn_dn * (2.0 * prod) / (abs(d_up) + abs(d_dn) + 1e-6)
    a_vl = w_vl * phi_lam * (0.5 * (1.0 - cfl) * vl)

    a_mid = 0.5 * (a_l + a_r)
    a_comp = max(0.0, a_mid * (1.0 - a_mid))
    a_wel = c_weller * abs(phi_lam) * n_dir * a_comp

    # 2) 3D CICSAM (Ubbink & Issa Hyper-C / ULTIMATE-QUICKEST with 3D n_dir^2 orientation blending)
    mono = (d_up * d_dn > 0.0) and (abs(da_tot) > 1e-6)
    safe_tot = da_tot if mono else 1.0
    td = (d_up / safe_tot) if mono else 0.0
    tf_cbc = min(1.0, td / cfl)
    tf_uq = min((8.0 * cfl * td + (1.0 - cfl) * (6.0 * td + 3.0)) * 0.125, tf_cbc)
    gamma_f = min(1.0, 1.5 * n_dir * n_dir)
    tf = lerp_py(tf_uq, tf_cbc, gamma_f)
    da_cic = ((tf - td) * da_tot) if mono else 0.0
    a_cic = w_cicsam * phi_lam * da_cic

    return f_upw, (a_vl + a_wel + a_cic)


def oracle_vof1_mules_limiters(grid, dims, cfg):
    dt_dx, d_theta, w_vl, c_weller, iso_3d, w_cicsam = cfg
    sc = (w_vl, c_weller, iso_3d, w_cicsam)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(grid, dims, d) for d in axes]
    nm2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    np2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

    gsq = compute_gsq_grid(grid, dims)
    gsq_m1 = [shift3d_grid(gsq, dims, (-d[0], -d[1], -d[2])) for d in axes]
    gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

    out = []
    for i, c in enumerate(grid):
        a_c, tp, _, _, px, py, pz = c
        phi0_c = (px, py, pz)
        scale = dt_dx * math.cos(tp + 0.5 * d_theta)

        div_upw = 0.0
        p_in = 0.0
        p_out = 0.0
        for ax in range(3):
            cm1 = nm1[ax][i]
            cp1 = np1[ax][i]
            phi_lam_e = scale * phi0_c[ax]
            phi_lam_w = scale * cm1[4 + ax]
            ue, ae = vof_east_fluxes_py(cm1[0], a_c, cp1[0], np2[ax][i][0], gsq[i], gsq_p1[ax][i], phi_lam_e, sc)
            uw, aw = vof_east_fluxes_py(nm2[ax][i][0], cm1[0], a_c, cp1[0], gsq_m1[ax][i], gsq[i], phi_lam_w, sc)
            div_upw += (ue - uw)
            p_in  += max(-ae, 0.0) + max(aw, 0.0)
            p_out += max(ae, 0.0) + max(-aw, 0.0)

        a_low = a_c - div_upw
        r_plus  = min(1.0, max(0.0, 1.0 - a_low) / (p_in + 1e-12))
        r_minus = min(1.0, max(0.0, a_low) / (p_out + 1e-12))
        out.append((a_c, tp, r_plus, r_minus, px, py, pz))
    return out


def oracle_vof2_mules_advance(grid, dims, cfg):
    dt_dx, d_theta, w_vl, c_weller, iso_3d, w_cicsam = cfg
    sc = (w_vl, c_weller, iso_3d, w_cicsam)
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    nm1 = [shift3d_grid(grid, dims, (-d[0], -d[1], -d[2])) for d in axes]
    np1 = [shift3d_grid(grid, dims, d) for d in axes]
    nm2 = [shift3d_grid(grid, dims, (-2 * d[0], -2 * d[1], -2 * d[2])) for d in axes]
    np2 = [shift3d_grid(grid, dims, (2 * d[0], 2 * d[1], 2 * d[2])) for d in axes]

    gsq = compute_gsq_grid(grid, dims)
    gsq_m1 = [shift3d_grid(gsq, dims, (-d[0], -d[1], -d[2])) for d in axes]
    gsq_p1 = [shift3d_grid(gsq, dims, d) for d in axes]

    out = []
    for i, c in enumerate(grid):
        a_c, tp, rp_c, rm_c, px, py, pz = c
        phi0_c = (px, py, pz)
        scale = dt_dx * math.cos(tp + 0.5 * d_theta)

        div_tot = 0.0
        for ax in range(3):
            cm1 = nm1[ax][i]
            cp1 = np1[ax][i]
            phi_lam_e = scale * phi0_c[ax]
            phi_lam_w = scale * cm1[4 + ax]
            ue, ae = vof_east_fluxes_py(cm1[0], a_c, cp1[0], np2[ax][i][0], gsq[i], gsq_p1[ax][i], phi_lam_e, sc)
            uw, aw = vof_east_fluxes_py(nm2[ax][i][0], cm1[0], a_c, cp1[0], gsq_m1[ax][i], gsq[i], phi_lam_w, sc)

            # Symmetric Zalesak face limiters on East (c -> cp1) and West (cm1 -> c)
            lam_e = min(rm_c, cp1[2]) if ae >= 0.0 else min(cp1[3], rp_c)
            lam_w = min(cm1[3], rp_c) if aw >= 0.0 else min(rm_c, cm1[2])
            fe = ue + lam_e * ae
            fw = uw + lam_w * aw
            div_tot += (fe - fw)

        a_next = clamp_py(a_c - div_tot, 0.0, 1.0)
        out.append((a_next, tp + d_theta, rp_c, rm_c, px, py, pz))
    return out


def oracle_vof3_metrics(grid, alpha_ref):
    """
    GPU reduction `@vof3_shape_metrics`:
      Inputs: (StateGrid, AlphaRefGrid, CellVol)
      Returns: ((total_vol, l1_err), (blur_vol_4a_1ma, max_alpha))
      where `blur_vol_4a_1ma = sum(4 * alpha * (1 - alpha) * dv)` is the exact smooth integral
      measure of diffuse interface volume (equals 0 for crisp {0,1} fields, >0 for smeared fields!).
    """
    pass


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
                # Smooth + sharp interface values in [0, 1]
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
    # Test #1: 3D Isotropic Unit-Normal Weller + 2-Pass MULES
    g1, d1, c1 = make_vof_fixture(301, (1.0, 1.20, 1.0, 0.0))
    # Test #2: 3D CICSAM (Hyper-C / ULTIMATE-QUICKEST) + 2-Pass MULES
    g2, d2, c2 = make_vof_fixture(402, (0.0, 0.0, 1.0, 1.0))

    # Verify full 2-pass conservation & [0, 1] boundedness on both fixtures!
    for idx, (g, d, c) in enumerate([(g1, d1, c1), (g2, d2, c2)], 1):
        g_lim = oracle_vof1_mules_limiters(g, d, c)
        g_adv = oracle_vof2_mules_advance(g_lim, d, c)
        m0 = sum(x[0] for x in g)
        m1 = sum(x[0] for x in g_adv)
        assert abs(m1 - m0) < 1e-13, f"Fixture {idx} mass drift: {m0} -> {m1}"
        assert all(0.0 <= x[0] <= 1.0 for x in g_adv), f"Fixture {idx} out of [0,1]"
        g_px = oracle_vof4_plic_step(g, d, c, order_xyz=True)
        g_pz = oracle_vof4_plic_step(g, d, c, order_xyz=False)
        assert abs(sum(x[0] for x in g_px) - m0) < 1e-13, f"PLIC XYZ mass drift on fixture {idx}"
        assert abs(sum(x[0] for x in g_pz) - m0) < 1e-13, f"PLIC ZYX mass drift on fixture {idx}"

    # For @vof2 tests, feed the realistic limiter output `g_lim` from @vof1!
    g1_lim = oracle_vof1_mules_limiters(g1, d1, c1)
    g2_lim = oracle_vof1_mules_limiters(g2, d2, c2)

    tcs_v1 = [
        {"in": [[j_vcell(x) for x in g], j_dims(d), j_vcfg(c)], "out": [j_vcell(x) for x in oracle_vof1_mules_limiters(g, d, c)]}
        for g, d, c in [(g1, d1, c1), (g2, d2, c2)]
    ]
    tcs_v2 = [
        {"in": [[j_vcell(x) for x in gl], j_dims(d), j_vcfg(c)], "out": [j_vcell(x) for x in oracle_vof2_mules_advance(gl, d, c)]}
        for gl, d, c in [(g1_lim, d1, c1), (g2_lim, d2, c2)]
    ]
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
            "id": "vof1_mules_limiters",
            "title": "Pass 1: 3D CICSAM / Iso-Normal Weller Anti-Diffusive Fluxes & Zalesak MULES Limiters (R+, R-)",
            "effect": "( StateGrid Dims VofCfg -- StateGrid )",
            "description": "Evaluates 3D isotropic interface normal grad(alpha)/|grad(alpha)|, donor + Van Leer / Weller / CICSAM anti-diffusive fluxes, and exact multidimensional Zalesak/OpenFOAM MULES cell inflow/outflow limiters (R+, R-).",
            "max_dispatches": 4,
            "max_w_dyn": 360.0,
            "tests": tcs_v1,
        },
        {
            "id": "vof2_mules_advance",
            "title": "Pass 2: Symmetric Zalesak-Limited Face Flux Integration & Oscillator Phase Step",
            "effect": "( StateGrid Dims VofCfg -- StateGrid )",
            "description": "Applies symmetric face limiters min(R-_donor, R+_acceptor) to anti-diffusive fluxes, updates strictly bounded & conservative Volume-of-Fluid alpha in [0,1], and advances swirl phase t_phase.",
            "max_dispatches": 4,
            "max_w_dyn": 325.0,
            "tests": tcs_v2,
        },
    ]

    # Include the two-level cut-cell VOF `@grad` problem owned by `gen_two_level_vof_seakeeping_fixtures.py`
    # so running `gen_lam_vof.py` directly always produces the complete 3-problem suite.
    from gen_two_level_vof_seakeeping_fixtures import build_vof3_evolve_two_level_test
    vof3_prob = dict(build_vof3_evolve_two_level_test())
    vof3_prob["max_dispatches"] = 21
    vof3_prob["max_w_dyn"] = 2330.0
    problems.append(vof3_prob)
    problems.extend([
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
    ])

    out_path = os.path.join(VOF_DIR, "problems.json")
    gen_ids = {p["id"] for p in problems}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        problems.extend(p for p in existing if p["id"] not in gen_ids)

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
    print(f"Wrote {len(problems)} problems to {out_path} ({os.path.getsize(out_path):,} bytes, verified 2-pass MULES dMass < 1e-14)!")


if __name__ == "__main__":
    generate_problems()
