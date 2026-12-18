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
