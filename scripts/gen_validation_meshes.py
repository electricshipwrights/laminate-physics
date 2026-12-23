#!/usr/bin/env python3
"""
Generates deterministic fixed-grid panel meshes for public literature hydrodynamic
validation benchmarks in `validation/meshes/`.

All geometries are purely analytical or derived from public published offset tables
in `validation/literature/` (Wigley 1934/1942, Kajitani et al. 1983, Insel & Molland
1992, Molland, Wellicome & Couser 1994 Ship Science Report 71).

Each exported mesh stores:
  - `quads`: list of 4-vertex panels `[[x0,y0,z0], ..., [x3,y3,z3]]` with outward
    normals (matching `lam_kochin` / `lam_ad` / `lam_froude` panel conventions)
  - `unit_coeffs`: `[aSig_per_U, 0.0, 0.0, 0.0, trMask]` for `rigid_lid_kochin`
    bare-hull Kochin wave-resistance evaluation (`aSig(U) = U * aSig_per_U`, where
    `aSig_per_U = -area * n_x`, and `doubletPatchMask = 0` on surface-piercing hulls)
  - principal particulars, wetted surface, and transom metrics (`transom_depth_m`)
"""
from __future__ import annotations

import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIT_DIR = os.path.join(ROOT, "validation", "literature")
MESH_DIR = os.path.join(ROOT, "validation", "meshes")


def cosine_space(n: int) -> list[float]:
    return [0.5 * (1.0 - math.cos(math.pi * i / n)) for i in range(n + 1)]


def v3_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v3_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v3_norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def quad_area_normal(q):
    p0, p1, p2, p3 = q
    cr = v3_cross(v3_sub(p2, p0), v3_sub(p3, p1))
    nrm = v3_norm(cr)
    area = 0.5 * nrm
    if nrm < 1e-18:
        return 0.0, (0.0, 0.0, 0.0)
    return area, (cr[0] / nrm, cr[1] / nrm, cr[2] / nrm)


def grid_to_quads(grid, flip_winding: bool = False):
    rows = len(grid)
    cols = len(grid[0])
    quads = []
    for i in range(rows - 1):
        r0 = grid[i]
        r1 = grid[i + 1]
        for j in range(cols - 1):
            p00 = r0[j]
            p10 = r1[j]
            p11 = r1[j + 1]
            p01 = r0[j + 1]
            if flip_winding:
                quads.append([list(p00), list(p10), list(p11), list(p01)])
            else:
                quads.append([list(p00), list(p01), list(p11), list(p10)])
    return quads


def build_mesh_payload(
    x_grid,
    y_half_grid,
    z_grid,
    L: float,
    B: float,
    spacing: float | None = None,
    include_transom: bool = False,
):
    """
    Converts `(nU+1) x (nV+1)` hull station/level grids into outward-normal quads,
    unit-speed `rigid_lid_kochin` panel coefficients, and wetted surface area.
    """
    n_u = len(x_grid) - 1
    n_v = len(x_grid[0]) - 1
    if spacing is not None:
        y_center = 0.5 * spacing
        grid = []
        for i in range(n_u + 1):
            row = []
            # Inboard side: v = nV down to 1
            for k in range(n_v):
                src_j = n_v - k
                row.append((x_grid[i][src_j], y_center - y_half_grid[i][src_j], z_grid[i][src_j]))
            # Keel + outboard side: v = 0..nV
            for k in range(n_v + 1):
                row.append((x_grid[i][k], y_center + y_half_grid[i][k], z_grid[i][k]))
            grid.append(row)
    else:
        y_center = 0.0
        grid = [
            [(x_grid[i][j], y_half_grid[i][j], z_grid[i][j]) for j in range(n_v + 1)]
            for i in range(n_u + 1)
        ]

    hull_quads = grid_to_quads(grid, flip_winding=False)
    quads = list(hull_quads)
    tr_masks = [0.0] * len(hull_quads)

    wetted_one_side = 0.0
    for q in hull_quads:
        area, _ = quad_area_normal(q)
        wetted_one_side += area
    wetted_surface = 2.0 * wetted_one_side  # ySymmetric = True

    transom_depth = 0.0
    transom_area = 0.0
    if include_transom:
        x_tr = x_grid[n_u]
        y_tr = y_half_grid[n_u]
        z_tr = z_grid[n_u]
        t_row0 = []
        t_row1 = []
        for j in range(n_v + 1):
            if spacing is None:
                t_row0.append((x_tr[j], 0.0, z_tr[j]))
                t_row1.append((x_tr[j], y_tr[j], z_tr[j]))
            else:
                t_row0.append((x_tr[j], y_center - y_tr[j], z_tr[j]))
                t_row1.append((x_tr[j], y_center + y_tr[j], z_tr[j]))
        t_quads = grid_to_quads([t_row0, t_row1], flip_winding=True)
        quads.extend(t_quads)
        tr_masks.extend([1.0] * len(t_quads))

        # Transom area and mean depth (matching HullMesh.swift Boltzmann smooth-max)
        a_tr = 0.0
        for j in range(n_v):
            dz = abs(z_tr[j + 1] - z_tr[j])
            ym = 0.5 * (y_tr[j] + y_tr[j + 1])
            a_tr += 2.0 * ym * dz
        y_max = max(y_tr)
        transom_area = a_tr * (2.0 if spacing is not None else 1.0)
        transom_depth = a_tr / (2.0 * max(y_max, 1e-9))

    unit_coeffs = []
    for q, tr_m in zip(quads, tr_masks):
        area, nrm = quad_area_normal(q)
        a_sig_per_u = -area * nrm[0]
        unit_coeffs.append([a_sig_per_u, 0.0, 0.0, 0.0, tr_m])

    # Default length scales (matching Equilibrium.swift defaultWaveScales: yExt = spacing + B, xExt = L, minDepth = 0.05)
    y_ext = (spacing if spacing is not None else 0.0) + B
    default_ls = [max(y_ext, 0.2), max(L, 0.5), 0.05]

    return {
        "n_panels": len(quads),
        "y_symmetric": True,
        "wetted_surface_m2": wetted_surface,
        "default_length_scales": default_ls,
        "transom_area_m2": transom_area,
        "transom_depth_m": transom_depth,
        "quads": quads,
        "unit_coeffs": unit_coeffs,
    }


def wigley_grids(L: float, B: float, T: float, n_u: int, n_v: int):
    xi_u = cosine_space(n_u)
    eta_v = cosine_space(n_v)
    x_grid, y_grid, z_grid = [], [], []
    for u in xi_u:
        x = -0.5 * L + u * L
        fx = max(0.0, 1.0 - (2.0 * x / L) ** 2)
        xr, yr, zr = [], [], []
        for v in eta_v:
            z = -T + v * T
            fz = max(0.0, 1.0 - (z / T) ** 2)
            xr.append(x)
            yr.append(0.5 * B * fx * fz)
            zr.append(z)
        x_grid.append(xr)
        y_grid.append(yr)
        z_grid.append(zr)
    return x_grid, y_grid, z_grid


def interp1d(xs: list[float], ys: list[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    t = (x - xs[lo]) / max(xs[hi] - xs[lo], 1e-30)
    return ys[lo] + t * (ys[hi] - ys[lo])


def bilinear_interp(xs: list[float], zs: list[float], grid: list[list[float]], x: float, z: float) -> float:
    if x <= xs[0]:
        i0, i1, tx = 0, 0, 0.0
    elif x >= xs[-1]:
        i0, i1, tx = len(xs) - 1, len(xs) - 1, 0.0
    else:
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= x:
                lo = mid
            else:
                hi = mid
        i0, i1 = lo, hi
        tx = (x - xs[lo]) / max(xs[hi] - xs[lo], 1e-30)
    v0 = interp1d(zs, grid[i0], z)
    v1 = interp1d(zs, grid[i1], z)
    return v0 + tx * (v1 - v0)


def npl4b_grids(npl_data: dict, n_u: int = 28, n_v: int = 9):
    L = npl_data["L_m"]
    m4b = npl_data["models"]["4b"]
    B = L / m4b["LB"]
    T = B / m4b["BT"]
    x_over_L = npl_data["x_over_L"]
    z_over_T = npl_data["z_over_T"]
    hb_norm = npl_data["half_breadth_over_half_beam"]

    # Convert to dimensional stations x in [-L/2, +L/2] and z in [-T, +0.858*T]
    xs_dim = [-0.5 * L + s * L for s in x_over_L]
    zs_dim = [-T + s * T for s in z_over_T]
    hb_dim = [[0.5 * B * v for v in row] for row in hb_norm]

    # Station keel z (lowest level where half-breadth > 1e-5 * B/2)
    z_keel_st = []
    for row in hb_dim:
        zk = 0.0
        for z_val, y_val in zip(zs_dim, row):
            if y_val > 1e-5 * (0.5 * B):
                zk = min(z_val, 0.0)
                break
        z_keel_st.append(zk)
    # Clamp bow tip keel smoothly to neighboring keel so z_top > z_keel
    if z_keel_st[0] >= -1e-4:
        z_keel_st[0] = z_keel_st[1]

    xi_u = cosine_space(n_u)
    eta_v = cosine_space(n_v)
    x_grid, y_grid, z_grid = [], [], []
    for u in xi_u:
        x = -0.5 * L + u * L
        zk = min(interp1d(xs_dim, z_keel_st, x), -1e-4)
        xr, yr, zr = [], [], []
        for v in eta_v:
            z = zk + v * (0.0 - zk)
            y = max(0.0, bilinear_interp(xs_dim, zs_dim, hb_dim, x, z))
            xr.append(x)
            yr.append(y)
            zr.append(z)
        x_grid.append(xr)
        y_grid.append(yr)
        z_grid.append(zr)
    return L, B, T, m4b["area_m2"], x_grid, y_grid, z_grid


def hummingbird_grids(hb_data: dict, n_u: int = 36, n_v: int = 10):
    xs_dim = hb_data["stations_m"]
    zs_dim = hb_data["levels_m"]
    hb_dim = hb_data["half_breadths_m"]
    L = hb_data["L_m"]
    B = hb_data["B_demihull_wl_m"]
    T = hb_data["T_m"]
    x0, x1 = xs_dim[0], xs_dim[-1]

    z_keel_st = []
    for row in hb_dim:
        zk = 0.0
        for z_val, y_val in zip(zs_dim, row):
            if y_val > 1e-5 * (0.5 * B):
                zk = min(z_val, 0.0)
                break
        z_keel_st.append(zk)
    if z_keel_st[0] >= -1e-4:
        z_keel_st[0] = z_keel_st[1]

    xi_u = cosine_space(n_u)
    eta_v = cosine_space(n_v)
    x_grid, y_grid, z_grid = [], [], []
    for u in xi_u:
        x = x0 + u * (x1 - x0)
        zk = min(interp1d(xs_dim, z_keel_st, x), -1e-4)
        xr, yr, zr = [], [], []
        for v in eta_v:
            z = zk + v * (0.0 - zk)
            y = max(0.0, bilinear_interp(xs_dim, zs_dim, hb_dim, x, z))
            xr.append(x)
            yr.append(y)
            zr.append(z)
        x_grid.append(xr)
        y_grid.append(yr)
        z_grid.append(zr)
    return L, B, T, hb_data["spacing_m"], hb_data["S_demihull_m2"], x_grid, y_grid, z_grid


def main():
    os.makedirs(MESH_DIR, exist_ok=True)

    # 1. Thin Wigley (B/L = 0.02) — VALIDATION #1B (Michell 1898 exact integral)
    xg, yg, zg = wigley_grids(L=10.0, B=0.20, T=0.625, n_u=48, n_v=14)
    thin = build_mesh_payload(xg, yg, zg, L=10.0, B=0.20, spacing=None, include_transom=False)
    thin.update({
        "name": "wigley_thin_michell",
        "citation": "Michell, J. H. (1898). The wave resistance of a ship. Phil. Mag. 45, 106-123; Wigley parabolic hull B/L=0.02.",
        "L_m": 10.0,
        "B_m": 0.20,
        "T_m": 0.625,
        "nU": 48,
        "nV": 14,
        "length_scales": [0.20, 10.0, 0.05],
        "density": 1025.0,
        "gravity": 9.80665,
    })
    with open(os.path.join(MESH_DIR, "wigley_thin_michell.json"), "w") as f:
        json.dump(thin, f, separators=(",", ":"))
    print(f"Wrote wigley_thin_michell.json ({thin['n_panels']} panels, S={thin['wetted_surface_m2']:.4f} m^2)")

    # 2. Standard Wigley (L=2.5m, L/B=10, B/T=1.6) — VALIDATION #2 (Kajitani et al. 1983 / ITTC)
    xg, yg, zg = wigley_grids(L=2.50, B=0.25, T=0.15625, n_u=36, n_v=12)
    kaj = build_mesh_payload(xg, yg, zg, L=2.50, B=0.25, spacing=None, include_transom=False)
    kaj.update({
        "name": "wigley_kajitani",
        "citation": "Kajitani et al. (1983), 17th ITTC Cooperative Experiment on Wigley Parabolic Model (L=2.5m, L/B=10, B/T=1.6).",
        "L_m": 2.50,
        "B_m": 0.25,
        "T_m": 0.15625,
        "nU": 36,
        "nV": 12,
        "density": 1000.0,
        "gravity": 9.80665,
    })
    with open(os.path.join(MESH_DIR, "wigley_kajitani.json"), "w") as f:
        json.dump(kaj, f, separators=(",", ":"))
    print(f"Wrote wigley_kajitani.json ({kaj['n_panels']} panels, S={kaj['wetted_surface_m2']:.4f} m^2)")

    # 3. Wigley Catamaran (L=1.80m, S/L in {mono, 0.2, 0.3, 0.4}) — VALIDATION #3A (Insel & Molland 1992)
    Lc, Bc, Tc = 1.80, 0.18, 0.1125
    xg, yg, zg = wigley_grids(L=Lc, B=Bc, T=Tc, n_u=28, n_v=8)
    cat_configs = {}
    for cfg, sp_ratio in [("mono", None), ("s0.2", 0.2), ("s0.3", 0.3), ("s0.4", 0.4)]:
        sp = None if sp_ratio is None else sp_ratio * Lc
        cat_configs[cfg] = build_mesh_payload(xg, yg, zg, L=Lc, B=Bc, spacing=sp, include_transom=False)
    wigley_cat = {
        "name": "wigley_catamaran",
        "citation": "Insel, M. & Molland, A. F. (1992). An investigation into the resistance components of high speed displacement catamarans. Trans. RINA 134 (Model C2).",
        "L_m": Lc,
        "B_m": Bc,
        "T_m": Tc,
        "nU": 28,
        "nV": 8,
        "density": 1000.0,
        "gravity": 9.80665,
        "configs": cat_configs,
    }
    with open(os.path.join(MESH_DIR, "wigley_catamaran.json"), "w") as f:
        json.dump(wigley_cat, f, separators=(",", ":"))
    print(f"Wrote wigley_catamaran.json (4 configs, mono={cat_configs['mono']['n_panels']} / cat={cat_configs['s0.2']['n_panels']} panels)")

    # 4. Exact Digitized Southampton NPL 4b Catamaran — VALIDATION #35 (Molland et al. 1994 Report 71)
    with open(os.path.join(LIT_DIR, "southampton_npl_r71.json")) as f:
        npl_lit = json.load(f)
    Ln, Bn, Tn, s_one, xg, yg, zg = npl4b_grids(npl_lit, n_u=28, n_v=9)
    npl_configs = {}
    for cfg, sp_ratio in [("mono", None), ("s0.2", 0.2), ("s0.3", 0.3), ("s0.4", 0.4), ("s0.5", 0.5)]:
        sp = None if sp_ratio is None else sp_ratio * Ln
        npl_configs[cfg] = build_mesh_payload(xg, yg, zg, L=Ln, B=Bn, spacing=sp, include_transom=True)
    npl4b_cat = {
        "name": "npl4b_catamaran",
        "citation": "Molland, A. F., Wellicome, J. F., & Couser, P. R. (1994). University of Southampton Ship Science Report No. 71 (Model 4b).",
        "L_m": Ln,
        "B_m": Bn,
        "T_m": Tn,
        "ref_wetted_surface_one_hull_m2": s_one,
        "nU": 28,
        "nV": 9,
        "density": 999.1,
        "kinematic_viscosity": 1.139e-6,
        "gravity": 9.80665,
        "transom_closure": "auto",
        "configs": npl_configs,
    }
    with open(os.path.join(MESH_DIR, "npl4b_catamaran.json"), "w") as f:
        json.dump(npl4b_cat, f, separators=(",", ":"))
    print(f"Wrote npl4b_catamaran.json (5 configs, mono={npl_configs['mono']['n_panels']} / cat={npl_configs['s0.2']['n_panels']} panels, tr_depth={npl_configs['mono']['transom_depth_m']:.4f} m)")

    # 5. Hummingbird (NACRA F18) Catamaran — OpenFOAM v2512 Benchmark Hull
    hb_path = os.path.join(LIT_DIR, "hummingbird_openfoam.json")
    if os.path.exists(hb_path):
        with open(hb_path) as f:
            hb_lit = json.load(f)
        Lh, Bh, Th, sp_hb, s_demi, xg, yg, zg = hummingbird_grids(hb_lit, n_u=36, n_v=10)
        hb_configs = {
            "mono": build_mesh_payload(xg, yg, zg, L=Lh, B=Bh, spacing=None, include_transom=True),
            "cat": build_mesh_payload(xg, yg, zg, L=Lh, B=Bh, spacing=sp_hb, include_transom=True),
        }
        hb_cat = {
            "name": "hummingbird_catamaran",
            "citation": hb_lit["citation"],
            "L_m": Lh,
            "Lwl_m": hb_lit["Lwl_m"],
            "B_m": Bh,
            "T_m": Th,
            "spacing_m": sp_hb,
            "ref_wetted_surface_one_hull_m2": s_demi,
            "nU": 36,
            "nV": 10,
            "density": 1025.0,
            "kinematic_viscosity": 1.05e-6,
            "gravity": 9.81,
            "transom_closure": "auto",
            "configs": hb_configs,
        }
        with open(os.path.join(MESH_DIR, "hummingbird_catamaran.json"), "w") as f:
            json.dump(hb_cat, f, separators=(",", ":"))
        print(
            f"Wrote hummingbird_catamaran.json (mono={hb_configs['mono']['n_panels']} / "
            f"cat={hb_configs['cat']['n_panels']} panels, S_cat={hb_configs['cat']['wetted_surface_m2']:.4f} m^2, "
            f"tr_depth={hb_configs['mono']['transom_depth_m']:.4f} m)"
        )


if __name__ == "__main__":
    main()
