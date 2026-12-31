#!/usr/bin/env python3
"""
64-bit Python reference implementation of the C1 quadratic B-spline SDF brick prefilter & sampler
matching `network-surface/src/sdf.ts` and `stdlib/sdf_brick.{lam,lay}`.
"""
import math
import numpy as np


def _solve_quadratic_prefilter_1d(v: np.ndarray, even_low: bool = False) -> np.ndarray:
    n = int(v.shape[0])
    out = np.zeros(n + 2, dtype=np.float64)
    if n == 1:
        out[:] = v[0]
        return out
    if even_low:
        out[n] = v[n - 1]
        m = n - 1
        off = 0.125
        diag0 = 0.375
        diag = 0.75
        b0 = 0.5 * v[0]
        if m == 1:
            b0 -= off * out[n]
            out[1] = b0 / diag0
            out[0] = out[2]
            out[3] = 2.0 * out[2] - out[1]
            return out
        cprime = np.zeros(m, dtype=np.float64)
        cprime[0] = off / diag0
        out[1] = b0 / diag0
        for k in range(1, m):
            rhs = v[k] - (off * out[n] if k == m - 1 else 0.0)
            denom = diag - off * cprime[k - 1]
            cprime[k] = (off / denom) if k < m - 1 else 0.0
            out[k + 1] = (rhs - off * out[k]) / denom
        for k in range(m - 2, -1, -1):
            out[k + 1] -= cprime[k] * out[k + 2]
        out[0] = out[2]
        out[n + 1] = 2.0 * out[n] - out[n - 1]
        return out

    out[1] = v[0]
    out[n] = v[n - 1]
    if n == 2:
        out[0] = 2.0 * out[1] - out[2]
        out[3] = 2.0 * out[2] - out[1]
        return out
    m = n - 2
    off = 0.125
    diag = 0.75
    b0 = v[1] - off * out[1]
    if m == 1:
        b0 -= off * out[n]
        out[2] = b0 / diag
        out[0] = 2.0 * out[1] - out[2]
        out[n + 1] = 2.0 * out[n] - out[n - 1]
        return out
    cprime = np.zeros(m, dtype=np.float64)
    cprime[0] = off / diag
    out[2] = b0 / diag
    for k in range(1, m):
        rhs = v[k + 1] - (off * out[n] if k == m - 1 else 0.0)
        denom = diag - off * cprime[k - 1]
        cprime[k] = (off / denom) if k < m - 1 else 0.0
        out[k + 2] = (rhs - off * out[k + 1]) / denom
    for k in range(m - 2, -1, -1):
        out[k + 2] -= cprime[k] * out[k + 3]
    out[0] = 2.0 * out[1] - out[2]
    out[n + 1] = 2.0 * out[n] - out[n - 1]
    return out


def _pad_linear_1d(v: np.ndarray, even_low: bool = False) -> np.ndarray:
    n = int(v.shape[0])
    out = np.empty(n + 2, dtype=np.float64)
    if n == 1:
        out[:] = v[0]
        return out
    out[1 : n + 1] = v
    out[0] = v[1] if even_low else (2.0 * v[0] - v[1])
    out[n + 1] = 2.0 * v[n - 1] - v[n - 2]
    return out


def pad_3d_quadratic_linear(values: np.ndarray, sym_axis: int = 1) -> np.ndarray:
    """Variation-diminishing C1 quadratic B-spline padding (`coeffs = values`, exact mirror ghost on sym_axis, linear ghosts on outer faces)."""
    nx, ny, nz = values.shape
    px, py, pz = nx + 2, ny + 2, nz + 2
    buf_z = np.empty((nx, ny, pz), dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            buf_z[ix, iy, :] = _pad_linear_1d(values[ix, iy, :], even_low=(sym_axis == 2))
    buf_yz = np.empty((nx, py, pz), dtype=np.float64)
    for ix in range(nx):
        for iz in range(pz):
            buf_yz[ix, :, iz] = _pad_linear_1d(buf_z[ix, :, iz], even_low=(sym_axis == 1))
    coeffs = np.empty((px, py, pz), dtype=np.float64)
    for iy in range(py):
        for iz in range(pz):
            coeffs[:, iy, iz] = _pad_linear_1d(buf_yz[:, iy, iz], even_low=(sym_axis == 0))
    return coeffs


def prefilter_3d_quadratic(values: np.ndarray, sym_axis: int = 1) -> np.ndarray:
    """Prefilters a `(nx, ny, nz)` nodal SDF array into `(nx+2, ny+2, nz+2)` C1 quadratic B-spline coeffs."""
    nx, ny, nz = values.shape
    px, py, pz = nx + 2, ny + 2, nz + 2
    buf_z = np.empty((nx, ny, pz), dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            buf_z[ix, iy, :] = _solve_quadratic_prefilter_1d(values[ix, iy, :], even_low=(sym_axis == 2))
    buf_yz = np.empty((nx, py, pz), dtype=np.float64)
    for ix in range(nx):
        for iz in range(pz):
            buf_yz[ix, :, iz] = _solve_quadratic_prefilter_1d(buf_z[ix, :, iz], even_low=(sym_axis == 1))
    coeffs = np.empty((px, py, pz), dtype=np.float64)
    for iy in range(py):
        for iz in range(pz):
            coeffs[:, iy, iz] = _solve_quadratic_prefilter_1d(buf_yz[:, iy, iz], even_low=(sym_axis == 0))
    return coeffs


def analytic_wigley_phi_body(xb, yb, zb, L_h, B_h, T_h, F_h, chine):
    """Exact body-frame signed distance used by `lam_seakeeping`'s analytic `hullSdfChi`."""
    half_L = 0.5 * L_h
    hx = max(-half_L, min(half_L, xb))
    hz = max(-T_h, min(F_h, zb))
    dx_box = abs(xb) - half_L
    dz_box = max(-T_h - zb, zb - F_h)
    xi = (2.0 * hx) / L_h
    fx = max(0.0, 1.0 - xi * xi)
    dfx_dx = -(4.0 / L_h) * xi
    s = max(0.0, -hz / T_h)
    omc = 1.0 - chine
    fz = omc * (1.0 - s * s) + chine * (1.0 - s)
    w_sub = max(0.0, min(1.0, 0.5 - zb / (0.5 * T_h)))
    dfz_dz = w_sub * ((omc * (2.0 * s) + chine) / T_h)
    half_B = 0.5 * B_h
    yh = half_B * fx * fz
    hy_x = half_B * dfx_dx * fz
    hy_z = half_B * fx * dfz_dz
    d_skin = (abs(yb) - yh) / math.sqrt(1.0 + hy_x * hy_x + hy_z * hy_z)
    out_sq = max(d_skin, 0.0) ** 2 + max(dx_box, 0.0) ** 2 + max(dz_box, 0.0) ** 2
    in_neg = min(max(d_skin, max(dx_box, dz_box)), 0.0)
    return math.sqrt(out_sq) + in_neg


def bake_analytic_hull_brick(L_h, B_h, T_h, F_h, chine, spacing=0.025, padding=0.14, prefilter=False):
    """Bakes a starboard C1 quadratic B-spline SDF brick for the Wigley/chine hull."""
    hx = hy = hz = float(spacing)
    x_min = -0.5 * L_h - padding
    x_max = 0.5 * L_h + padding
    y_min = 0.0
    y_max = 0.5 * B_h + padding
    z_min = -T_h - padding
    z_max = F_h + padding

    nx = max(4, int(math.ceil((x_max - x_min) / hx)) + 1)
    ny = max(4, int(math.ceil((y_max - y_min) / hy)) + 1)
    nz = max(4, int(math.ceil((z_max - z_min) / hz)) + 1)

    vals = np.empty((nx, ny, nz), dtype=np.float64)
    for ix in range(nx):
        xb = x_min + ix * hx
        for iy in range(ny):
            yb = y_min + iy * hy
            for iz in range(nz):
                zb = z_min + iz * hz
                vals[ix, iy, iz] = analytic_wigley_phi_body(xb, yb, zb, L_h, B_h, T_h, F_h, chine)

    coeffs = prefilter_3d_quadratic(vals, sym_axis=1) if prefilter else pad_3d_quadratic_linear(vals, sym_axis=1)
    return {
        "dims": (nx, ny, nz),
        "origin": (x_min, y_min, z_min),
        "spacing": (hx, hy, hz),
        "sym_axis": 1,
        "sym_value": 0.0,
        "coeffs_f64": coeffs.reshape(-1),
        "coeffs_f32": coeffs.reshape(-1).astype(np.float32),
    }


def _quad_basis_1d_py(u_coord, n_axis):
    u_c = max(0.0, min(float(n_axis - 1), u_coord))
    i_node = max(0, min(n_axis - 1, int(math.floor(u_c + 0.5))))
    s = u_c - i_node
    a = 0.5 - s
    b = 0.5 + s
    return i_node + 1, (0.5 * a * a, 0.75 - s * s, 0.5 * b * b)


def _fold_axis_py(coord, sym_val, demi):
    d_outer = coord - sym_val
    c1 = (sym_val - d_outer) if d_outer < 0.0 else coord
    c2 = c1 - demi
    delta = c2 - sym_val
    return (sym_val - delta) if delta < 0.0 else c2


def sample_brick_phi_py(coeffs_flat, dims, sym_axis, origin, spacing, sym_val, cg, rot_t, demi_off, pos):
    nx, ny, nz = dims
    py, pz = ny + 2, nz + 2
    dx, dy, dz = pos[0] - cg[0], pos[1] - cg[1], pos[2] - cg[2]
    r1, r2, r3 = rot_t
    bx = r1[0] * dx + r1[1] * dy + r1[2] * dz
    by = r2[0] * dx + r2[1] * dy + r2[2] * dz
    bz = r3[0] * dx + r3[1] * dy + r3[2] * dz
    if sym_axis == 0:
        bx = _fold_axis_py(bx, sym_val, demi_off)
    elif sym_axis == 1:
        by = _fold_axis_py(by, sym_val, demi_off)
    elif sym_axis == 2:
        bz = _fold_axis_py(bz, sym_val, demi_off)

    ox, oy, oz = origin
    hx, hy, hz = spacing
    ix, wx = _quad_basis_1d_py((bx - ox) / hx, nx)
    iy, wy = _quad_basis_1d_py((by - oy) / hy, ny)
    iz, wz = _quad_basis_1d_py((bz - oz) / hz, nz)

    phi_in = 0.0
    for da in range(3):
        x_off = (ix - 1 + da) * py
        for db in range(3):
            xy_off = (x_off + (iy - 1 + db)) * pz + (iz - 1)
            fz = (
                wz[0] * coeffs_flat[xy_off]
                + wz[1] * coeffs_flat[xy_off + 1]
                + wz[2] * coeffs_flat[xy_off + 2]
            )
            phi_in += wx[da] * wy[db] * fz

    max_x = ox + (nx - 1) * hx
    max_y = oy + (ny - 1) * hy
    max_z = oz + (nz - 1) * hz
    ex = (bx - ox) if bx < ox else ((bx - max_x) if bx > max_x else 0.0)
    ey = (by - oy) if by < oy else ((by - max_y) if by > max_y else 0.0)
    ez = (bz - oz) if bz < oz else ((bz - max_z) if bz > max_z else 0.0)
    ext2 = ex * ex + ey * ey + ez * ez
    return phi_in + (math.sqrt(ext2) if ext2 > 0.0 else 0.0)


def _quad_basis_1d_full_py(u_coord: float, n_axis: int):
    u_c = max(0.0, min(float(n_axis - 1), u_coord))
    i_node = max(0, min(n_axis - 1, int(math.floor(u_c + 0.5))))
    s = u_c - i_node
    a = 0.5 - s
    b = 0.5 + s
    return (
        i_node + 1,
        (0.5 * a * a, 0.75 - s * s, 0.5 * b * b),
        (s - 0.5, -2.0 * s, 0.5 + s),
    )


def _fold_axis_full_py(coord: float, sym_val: float, demi: float):
    d_outer = coord - sym_val
    if d_outer < 0.0:
        c1 = sym_val - d_outer
        f1 = -1.0
    else:
        c1 = coord
        f1 = 1.0
    c2 = c1 - demi
    delta = c2 - sym_val
    if delta < 0.0:
        return sym_val - delta, f1 * -1.0
    return c2, f1


def build_two_level_brick_py(
    exact_fn,
    fine_dims: tuple[int, int, int],
    fine_origin: tuple[float, float, float],
    fine_spacing: tuple[float, float, float],
    coarse_dims: tuple[int, int, int],
    coarse_origin: tuple[float, float, float],
    coarse_spacing: tuple[float, float, float],
    block_size: int = 8,
    band: float = 0.1,
    sym_axis: int = 1,
    sym_value: float = 0.0,
):
    """Builds a format-v2 two-level sparse-fine + coarse brick matching `Chine/docs/sdf-brick-format.md`."""
    nx, ny, nz = fine_dims
    ox, oy, oz = fine_origin
    hx, hy, hz = fine_spacing
    cnx, cny, cnz = coarse_dims
    cox, coy, coz = coarse_origin
    chx, chy, chz = coarse_spacing
    B = int(block_size)
    bdx = (nx + B - 1) // B
    bdy = (ny + B - 1) // B
    bdz = (nz + B - 1) // B

    # 1. Coarse level (exact at every node, linear ghosts + mirror ghost on sym_axis).
    c_vals = np.empty((cnx, cny, cnz), dtype=np.float64)
    for ix in range(cnx):
        for iy in range(cny):
            for iz in range(cnz):
                c_vals[ix, iy, iz] = exact_fn(cox + ix * chx, coy + iy * chy, coz + iz * chz)
    coarse_coeffs = pad_3d_quadratic_linear(c_vals, sym_axis=sym_axis).reshape(-1)

    # 2. Active fine blocks: |phi(centre)| - half_diag < band + max(h).
    reach = band + max(hx, hy, hz)
    slots = np.full(bdx * bdy * bdz, -1, dtype=np.int32)
    active_blocks = []
    for bx in range(bdx):
        for by in range(bdy):
            for bz in range(bdz):
                cnt = (min(B, nx - bx * B), min(B, ny - by * B), min(B, nz - bz * B))
                cx = ox + (bx * B + 0.5 * (cnt[0] - 1)) * hx
                cy = oy + (by * B + 0.5 * (cnt[1] - 1)) * hy
                cz = oz + (bz * B + 0.5 * (cnt[2] - 1)) * hz
                rad = 0.5 * math.sqrt(
                    ((cnt[0] - 1) * hx) ** 2 + ((cnt[1] - 1) * hy) ** 2 + ((cnt[2] - 1) * hz) ** 2
                )
                if abs(exact_fn(cx, cy, cz)) - rad < reach:
                    slots[(bx * bdy + by) * bdz + bz] = len(active_blocks)
                    active_blocks.append((bx, by, bz))

    # 3. Sparse fine pool: exact on interior + 1-node apron, and exact padLinear3D ghosts on brick faces.
    # For small/medium bricks, computing dense fine values & padLinear3D guarantees bit-exact match with SDFSparseLevel.build.
    f_vals = np.empty((nx, ny, nz), dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                f_vals[ix, iy, iz] = exact_fn(ox + ix * hx, oy + iy * hy, oz + iz * hz)
    f_padded = pad_3d_quadratic_linear(f_vals, sym_axis=sym_axis)
    E = B + 2
    pool = np.zeros((len(active_blocks), E, E, E), dtype=np.float64)
    for s, (bx, by, bz) in enumerate(active_blocks):
        for lx in range(E):
            px = bx * B + lx
            if px > nx + 1:
                continue
            for ly in range(E):
                py = by * B + ly
                if py > ny + 1:
                    continue
                for lz in range(E):
                    pz = bz * B + lz
                    if pz > nz + 1:
                        continue
                    pool[s, lx, ly, lz] = f_padded[px, py, pz]

    return {
        "fine_dims": (nx, ny, nz),
        "fine_origin": fine_origin,
        "fine_spacing": fine_spacing,
        "block_size": B,
        "block_dims": (bdx, bdy, bdz),
        "coarse_dims": (cnx, cny, cnz),
        "coarse_origin": coarse_origin,
        "coarse_spacing": coarse_spacing,
        "sym_axis": sym_axis,
        "sym_value": sym_value,
        "band": band,
        "slots": slots,
        "pool_f64": pool.reshape(-1),
        "pool_f32": pool.reshape(-1).astype(np.float32),
        "coarse_f64": coarse_coeffs,
        "coarse_f32": coarse_coeffs.astype(np.float32),
    }


def read_two_level_brick_laminate(base_path: str):
    """Reads a Chine `SDFBrick.writeLaminate` format-v2 two-level brick (`base.json`, `.blocks.bin`, `.pool.bin`, `.coarse.bin`)."""
    import json

    with open(f"{base_path}.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("formatVersion") != 2 or "coarse" not in meta:
        raise ValueError(f"{base_path}.json is not a format-v2 two-level SDF brick")
    c = meta["coarse"]
    slots = np.fromfile(f"{base_path}.blocks.bin", dtype="<i4")
    pool_f32 = np.fromfile(f"{base_path}.pool.bin", dtype="<f4")
    coarse_f32 = np.fromfile(f"{base_path}.coarse.bin", dtype="<f4")
    return {
        "fine_dims": tuple(meta["dims"]),
        "fine_origin": tuple(meta["origin"]),
        "fine_spacing": tuple(meta["spacing"]),
        "block_size": int(meta["blockSize"]),
        "block_dims": tuple(meta["blockDims"]),
        "coarse_dims": tuple(c["dims"]),
        "coarse_origin": tuple(c["origin"]),
        "coarse_spacing": tuple(c["spacing"]),
        "sym_axis": int(meta["symAxis"]),
        "sym_value": float(meta["symValue"]),
        "band": float(meta.get("band", 0.0)),
        "frame": meta.get("frame"),
        "slots": slots,
        "pool_f64": pool_f32.astype(np.float64),
        "pool_f32": pool_f32,
        "coarse_f64": coarse_f32.astype(np.float64),
        "coarse_f32": coarse_f32,
    }


def sample_two_level_brick_py(brick: dict, cg, pivot, rot_t, demi_off: float, pos):
    """Exact 64-bit `(phi, grad_world)` reference matching `stdlib/sdf_brick.lay`'s `sampleTwoLevelPoints` & Chine's `SDFBrick.sample`."""
    dx, dy, dz = pos[0] - cg[0], pos[1] - cg[1], pos[2] - cg[2]
    r1, r2, r3 = rot_t
    bx = pivot[0] + r1[0] * dx + r1[1] * dy + r1[2] * dz
    by = pivot[1] + r2[0] * dx + r2[1] * dy + r2[2] * dz
    bz = pivot[2] + r3[0] * dx + r3[1] * dy + r3[2] * dz
    sym_axis = brick["sym_axis"]
    sym_val = brick["sym_value"]
    flips = [1.0, 1.0, 1.0]
    if sym_axis == 0:
        bx, flips[0] = _fold_axis_full_py(bx, sym_val, demi_off)
    elif sym_axis == 1:
        by, flips[1] = _fold_axis_full_py(by, sym_val, demi_off)
    elif sym_axis == 2:
        bz, flips[2] = _fold_axis_full_py(bz, sym_val, demi_off)

    nx, ny, nz = brick["fine_dims"]
    ox, oy, oz = brick["fine_origin"]
    hx, hy, hz = brick["fine_spacing"]
    B = brick["block_size"]
    bdx, bdy, bdz = brick["block_dims"]
    ux, uy, uz = (bx - ox) / hx, (by - oy) / hy, (bz - oz) / hz
    eps_x = (nx - 1) * 1e-6 + 1e-6
    eps_y = (ny - 1) * 1e-6 + 1e-6
    eps_z = (nz - 1) * 1e-6 + 1e-6
    in_fine = (
        (-eps_x <= ux <= (nx - 1) + eps_x)
        and (-eps_y <= uy <= (ny - 1) + eps_y)
        and (-eps_z <= uz <= (nz - 1) + eps_z)
    )
    use_fine = False
    slot = -1
    if in_fine and len(brick["slots"]) > 0 and len(brick["pool_f64"]) > 0:
        ix, wx, dwx = _quad_basis_1d_full_py(ux, nx)
        iy, wy, dwy = _quad_basis_1d_full_py(uy, ny)
        iz, wz, dwz = _quad_basis_1d_full_py(uz, nz)
        blx, bly, blz = (ix - 1) // B, (iy - 1) // B, (iz - 1) // B
        slot = int(brick["slots"][(blx * bdy + bly) * bdz + blz])
        use_fine = slot >= 0

    if use_fine:
        E = B + 2
        E2 = E * E
        lx, ly, lz = (ix - 1) - blx * B, (iy - 1) - bly * B, (iz - 1) - blz * B
        base = slot * E * E2 + (lx * E + ly) * E + lz
        arr = brick["pool_f64"]
        sx, sy = E2, E
        o_use, h_use, n_use = (ox, oy, oz), (hx, hy, hz), (nx, ny, nz)
    else:
        cnx, cny, cnz = brick["coarse_dims"]
        cox, coy, coz = brick["coarse_origin"]
        chx, chy, chz = brick["coarse_spacing"]
        ix, wx, dwx = _quad_basis_1d_full_py((bx - cox) / chx, cnx)
        iy, wy, dwy = _quad_basis_1d_full_py((by - coy) / chy, cny)
        iz, wz, dwz = _quad_basis_1d_full_py((bz - coz) / chz, cnz)
        cpy, cpz = cny + 2, cnz + 2
        sx, sy = cpy * cpz, cpz
        base = (ix - 1) * sx + (iy - 1) * sy + (iz - 1)
        arr = brick["coarse_f64"]
        o_use, h_use, n_use = (cox, coy, coz), (chx, chy, chz), (cnx, cny, cnz)

    phi_in = gx_in = gy_in = gz_in = 0.0
    for da in range(3):
        wxa, dwxa = wx[da], dwx[da] / h_use[0]
        for db in range(3):
            wyb, dwyb = wy[db], dwy[db] / h_use[1]
            off = base + da * sx + db * sy
            c0, c1, c2 = arr[off], arr[off + 1], arr[off + 2]
            fz = wz[0] * c0 + wz[1] * c1 + wz[2] * c2
            dfz = (dwz[0] * c0 + dwz[1] * c1 + dwz[2] * c2) / h_use[2]
            phi_in += wxa * wyb * fz
            gx_in += dwxa * wyb * fz
            gy_in += wxa * dwyb * fz
            gz_in += wxa * wyb * dfz

    max_x = o_use[0] + (n_use[0] - 1) * h_use[0]
    max_y = o_use[1] + (n_use[1] - 1) * h_use[1]
    max_z = o_use[2] + (n_use[2] - 1) * h_use[2]
    ex = (bx - o_use[0]) if bx < o_use[0] else ((bx - max_x) if bx > max_x else 0.0)
    ey = (by - o_use[1]) if by < o_use[1] else ((by - max_y) if by > max_y else 0.0)
    ez = (bz - o_use[2]) if bz < o_use[2] else ((bz - max_z) if bz > max_z else 0.0)
    ext2 = ex * ex + ey * ey + ez * ez
    if ext2 > 0.0:
        ext = math.sqrt(ext2)
        phi = phi_in + ext
        gx = (ex / ext) if ex != 0.0 else gx_in
        gy = (ey / ext) if ey != 0.0 else gy_in
        gz = (ez / ext) if ez != 0.0 else gz_in
    else:
        phi = phi_in
        gx, gy, gz = gx_in, gy_in, gz_in

    gbx, gby, gbz = gx * flips[0], gy * flips[1], gz * flips[2]
    # gradWorld = R * gBody = (rot_t)^T * gBody
    gwx = r1[0] * gbx + r2[0] * gby + r3[0] * gbz
    gwy = r1[1] * gbx + r2[1] * gby + r3[1] * gbz
    gwz = r1[2] * gbx + r2[2] * gby + r3[2] * gbz
    return phi, (gwx, gwy, gwz)


def shift_brick_origin(brick: dict, dx: float, dy: float, dz: float) -> dict:
    """Return a shallow copy of a two-level SDF brick with fine/coarse origins shifted by `(dx, dy, dz)`."""
    out = dict(brick)
    fo = brick["fine_origin"]
    co = brick["coarse_origin"]
    out["fine_origin"] = (float(fo[0]) + dx, float(fo[1]) + dy, float(fo[2]) + dz)
    out["coarse_origin"] = (float(co[0]) + dx, float(co[1]) + dy, float(co[2]) + dz)
    return out

