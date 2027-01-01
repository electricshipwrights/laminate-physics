#!/usr/bin/env python3
"""
Exact signed-distance bricks for hulls given as offset tables (stations x levels -> half-breadth).

The solid is the symmetric hull `{(x, y, z) : (x, z) in R, |y| < h(x, z)}`, where `h` is the
piecewise-linear interpolant of the table on a fixed triangulation of the (x, z) grid. Its
starboard boundary is the triangulated surface `y = h(x, z)` plus flat caps (deck, transom, bow,
bottom) wherever the table is nonzero on the edge of `R`. Grid triangles with `h = 0` at all three
corners are zero-thickness "fins" (no solid), so they are left out.

- Distance: exact distance to the nearest boundary triangle. Points are evaluated in spatial
  clusters; each cluster only tests triangles that can be nearer than an upper bound on its
  distance (nearest surface vertex + cluster radius), so the result is the same as a brute-force
  search, independent of how points are batched.
- Sign: the inside test uses the same piecewise-linear `h`, so sign and distance describe one solid.
- For points on the `y >= 0` side, the port half of the boundary is never nearer than its mirror
  image, so only the starboard half is searched (the brick folds `y -> |y|` before sampling).

`bake_two_level_brick` lays out the fine and coarse levels exactly as Chine's
`SDFBakeGrid` / `SDFTwoLevelBake` do (`Chine/docs/sdf-brick-format.md`), and produces the same
arrays as `sdf_brick_py.build_two_level_brick_py`, but evaluates the exact distance only at the
nodes the stored blocks read. `write_two_level_brick_laminate` writes the format-v2 files that
`sdf_brick_py.read_two_level_brick_laminate` and Chine's `SDFBrick.readLaminate` read.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from sdf_brick_py import pad_3d_quadratic_linear, read_two_level_brick_laminate

# Chine's frame for bricks: -X bow, +Y starboard, +Z up, metres.
CHINE_FRAME = {"forward": "-x", "starboard": "+y", "up": "+z", "units": "m"}


# =============================================================================
# Offset-table hull solid
# =============================================================================

class OffsetHull:
    """Symmetric hull solid from a half-breadth table `hb[i][j]` at `(xs[i], zs[j])`.

    `xs` and `zs` must be strictly increasing. Each grid cell (i, j) is split along its
    (i, j)-(i+1, j+1) diagonal; the same triangles define the surface and the inside test.
    """

    def __init__(self, xs, zs, hb):
        self.xs = np.asarray(xs, dtype=np.float64)
        self.zs = np.asarray(zs, dtype=np.float64)
        self.hb = np.maximum(np.asarray(hb, dtype=np.float64), 0.0)
        if self.hb.shape != (self.xs.size, self.zs.size):
            raise ValueError(f"hb shape {self.hb.shape} != ({self.xs.size}, {self.zs.size})")
        if self.xs.size < 2 or self.zs.size < 2:
            raise ValueError("need at least 2 stations and 2 levels")
        if np.any(np.diff(self.xs) <= 0) or np.any(np.diff(self.zs) <= 0):
            raise ValueError("stations and levels must be strictly increasing")
        self._build_triangles()

    # ---- geometry ---------------------------------------------------------

    @property
    def box(self):
        """Starboard solid AABB `((xmin, ymin, zmin), (xmax, ymax, zmax))`."""
        return (
            (float(self.xs[0]), 0.0, float(self.zs[0])),
            (float(self.xs[-1]), float(self.hb.max()), float(self.zs[-1])),
        )

    def _build_triangles(self):
        xs, zs, hb = self.xs, self.zs, self.hb
        tris = []

        # Surface y = h(x, z): two triangles per cell, diagonal (i, j)-(i+1, j+1).
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        P = np.stack([X, hb, Z], axis=-1)
        p00, p10, p11, p01 = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
        h00, h10, h11, h01 = hb[:-1, :-1], hb[1:, :-1], hb[1:, 1:], hb[:-1, 1:]
        t1 = np.stack([p00, p10, p11], axis=-2).reshape(-1, 3, 3)
        t2 = np.stack([p00, p11, p01], axis=-2).reshape(-1, 3, 3)
        keep1 = ((h00 > 0) | (h10 > 0) | (h11 > 0)).reshape(-1)
        keep2 = ((h00 > 0) | (h11 > 0) | (h01 > 0)).reshape(-1)
        tris.append(t1[keep1])
        tris.append(t2[keep2])

        # Caps: flat strips between the centreplane (y = 0) and the table edge.
        def strip(edge_pts, edge_h):
            # edge_pts: (n, 3) surface points along a table edge; their y = 0 feet close the strip.
            feet = edge_pts.copy()
            feet[:, 1] = 0.0
            a0, a1 = feet[:-1], feet[1:]
            b0, b1 = edge_pts[:-1], edge_pts[1:]
            keep = (edge_h[:-1] > 0) | (edge_h[1:] > 0)
            s1 = np.stack([a0, b0, b1], axis=1)[keep]
            s2 = np.stack([a0, b1, a1], axis=1)[keep]
            return [s1, s2]

        tris += strip(P[:, -1], hb[:, -1])   # deck (top level)
        tris += strip(P[:, 0], hb[:, 0])     # bottom (lowest level)
        tris += strip(P[0, :], hb[0, :])     # bow-end station
        tris += strip(P[-1, :], hb[-1, :])   # stern-end station (transom)

        T = np.concatenate(tris, axis=0)
        # Drop zero-area triangles (cap pieces where h = 0 at one end, etc.).
        area2 = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        T = T[area2 > 1e-18]
        self.tris = T
        self.tri_min = T.min(axis=1)
        self.tri_max = T.max(axis=1)
        # Unrounded: the culling bound in _clustered_min_dist2 needs these to be exact triangle
        # vertices. Shared vertices are already bit-identical (copied straight from xs, zs, hb, 0).
        self.verts = np.unique(T.reshape(-1, 3), axis=0)

    def half_breadth(self, x, z):
        """Piecewise-linear `h(x, z)` on the table's triangulation; 0 outside the table."""
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        xs, zs, hb = self.xs, self.zs, self.hb
        inside = (x >= xs[0]) & (x <= xs[-1]) & (z >= zs[0]) & (z <= zs[-1])
        i = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, xs.size - 2)
        j = np.clip(np.searchsorted(zs, z, side="right") - 1, 0, zs.size - 2)
        u = (x - xs[i]) / (xs[i + 1] - xs[i])
        v = (z - zs[j]) / (zs[j + 1] - zs[j])
        h00, h10, h11, h01 = hb[i, j], hb[i + 1, j], hb[i + 1, j + 1], hb[i, j + 1]
        lower = u >= v  # triangle (00, 10, 11)
        h = np.where(
            lower,
            h00 + u * (h10 - h00) + v * (h11 - h10),
            h00 + v * (h01 - h00) + u * (h11 - h01),
        )
        return np.where(inside, h, 0.0)

    def inside(self, P):
        P = np.asarray(P, dtype=np.float64)
        return np.abs(P[:, 1]) < self.half_breadth(P[:, 0], P[:, 2])

    def volume_below(self, z_cut=0.0):
        """Exact volume of the full (both sides) solid below `z = z_cut`: the integral of 2*h over
        the table's triangulation (same diagonal as `half_breadth`), triangles clipped at z_cut."""
        X, Z = np.meshgrid(self.xs, self.zs, indexing="ij")
        Q = np.stack([X, Z, self.hb], axis=-1)  # (x, z, h) at the table nodes
        q00, q10, q11, q01 = Q[:-1, :-1], Q[1:, :-1], Q[1:, 1:], Q[:-1, 1:]
        tri = np.concatenate([
            np.stack([q00, q10, q11], axis=-2).reshape(-1, 3, 3),
            np.stack([q00, q11, q01], axis=-2).reshape(-1, 3, 3),
        ])

        def integral(t):  # integral of the linear h over planar triangles (n, 3, 3)
            e1, e2 = t[:, 1, :2] - t[:, 0, :2], t[:, 2, :2] - t[:, 0, :2]
            area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
            return float((area * t[:, :, 2].mean(axis=1)).sum())

        zmax = tri[:, :, 1].max(axis=1)
        zmin = tri[:, :, 1].min(axis=1)
        total = integral(tri[zmax <= z_cut])
        pieces = []
        for t in tri[(zmin < z_cut) & (zmax > z_cut)]:
            poly = []  # Sutherland-Hodgman clip of the triangle to z <= z_cut
            for k in range(3):
                a, b = t[k], t[(k + 1) % 3]
                if a[1] <= z_cut:
                    poly.append(a)
                if (a[1] <= z_cut) != (b[1] <= z_cut):
                    poly.append(a + (z_cut - a[1]) / (b[1] - a[1]) * (b - a))
            pieces += [np.stack([poly[0], poly[k], poly[k + 1]]) for k in range(1, len(poly) - 1)]
        if pieces:
            total += integral(np.stack(pieces))
        return 2.0 * total

    # ---- signed distance --------------------------------------------------

    def signed_distance(self, P, cell=None):
        """Exact signed distance (< 0 inside) at points `P` (m, 3); `y` is folded to `|y|`."""
        P = np.array(P, dtype=np.float64, copy=True).reshape(-1, 3)
        P[:, 1] = np.abs(P[:, 1])
        if P.shape[0] == 0:
            return np.zeros(0)
        if cell is None:
            (lo, hi) = self.box
            cell = max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 40.0
        d2 = _clustered_min_dist2(P, self.tris, self.tri_min, self.tri_max, self.verts, cell)
        d = np.sqrt(d2)
        return np.where(self.inside(P), -d, d)


# =============================================================================
# Direct 3D closed / sewn triangle-mesh solid (for stepped hulls, appendages)
# =============================================================================

def _ray_parity_axis(P, tris, axis, eps=1e-12):
    """Odd-even ray-crossing parity along `+axis` (0=x, 1=y, 2=z) using 2D spatial binning.

    Uses a tiny deterministic transverse offset to avoid hitting shared triangle edges/vertices.
    """
    ax1, ax2 = (1, 2) if axis == 0 else ((0, 2) if axis == 1 else (0, 1))
    # Deterministic irrational offsets so grid-aligned points never land on mesh vertices/edges
    off1, off2 = 1.371742e-7, 2.718281e-7
    q1 = P[:, ax1] + off1
    q2 = P[:, ax2] + off2
    qa = P[:, axis]

    v0 = tris[:, 0]
    v1 = tris[:, 1]
    v2 = tris[:, 2]
    t1_min = np.minimum(np.minimum(v0[:, ax1], v1[:, ax1]), v2[:, ax1])
    t1_max = np.maximum(np.maximum(v0[:, ax1], v1[:, ax1]), v2[:, ax1])
    t2_min = np.minimum(np.minimum(v0[:, ax2], v1[:, ax2]), v2[:, ax2])
    t2_max = np.maximum(np.maximum(v0[:, ax2], v1[:, ax2]), v2[:, ax2])
    ta_max = np.maximum(np.maximum(v0[:, axis], v1[:, axis]), v2[:, axis])

    # Spatial 2D grid over the mesh's (ax1, ax2) projection
    g1_lo, g1_hi = float(t1_min.min()), float(t1_max.max())
    g2_lo, g2_hi = float(t2_min.min()), float(t2_max.max())
    nx_g = 64
    ny_g = 64
    d1 = max(g1_hi - g1_lo, 1e-9) / nx_g
    d2 = max(g2_hi - g2_lo, 1e-9) / ny_g

    # Bin points
    in_proj = (q1 >= g1_lo) & (q1 <= g1_hi) & (q2 >= g2_lo) & (q2 <= g2_hi)
    out = np.zeros(P.shape[0], dtype=bool)
    p_idx = np.nonzero(in_proj)[0]
    if p_idx.size == 0:
        return out

    # Bin triangles into 2D cells
    ix0 = np.clip(np.floor((t1_min - g1_lo) / d1).astype(np.int32), 0, nx_g - 1)
    ix1 = np.clip(np.floor((t1_max - g1_lo) / d1).astype(np.int32), 0, nx_g - 1)
    iy0 = np.clip(np.floor((t2_min - g2_lo) / d2).astype(np.int32), 0, ny_g - 1)
    iy1 = np.clip(np.floor((t2_max - g2_lo) / d2).astype(np.int32), 0, ny_g - 1)
    cells = [[] for _ in range(nx_g * ny_g)]
    for ti in range(tris.shape[0]):
        for gx in range(ix0[ti], ix1[ti] + 1):
            base = gx * ny_g
            for gy in range(iy0[ti], iy1[ti] + 1):
                cells[base + gy].append(ti)
    cells_arr = [np.asarray(c, dtype=np.int32) if c else None for c in cells]

    px = np.clip(np.floor((q1[p_idx] - g1_lo) / d1).astype(np.int32), 0, nx_g - 1)
    py = np.clip(np.floor((q2[p_idx] - g2_lo) / d2).astype(np.int32), 0, ny_g - 1)
    pkey = px * ny_g + py
    order = np.argsort(pkey, kind="stable")
    sp = pkey[order]
    brk = np.nonzero(np.diff(sp) != 0)[0] + 1
    for g_pos in np.split(np.arange(order.size), brk):
        cid = int(sp[g_pos[0]])
        cands = cells_arr[cid]
        if cands is None:
            continue
        pts = p_idx[order[g_pos]]
        # Filter candidates with ta_max >= min(qa[pts])
        cands = cands[ta_max[cands] >= qa[pts].min()]
        if cands.size == 0:
            continue
        # Barycentric 2D test in (ax1, ax2) plane + 1D ray plane intersection along axis
        A1, A2, Aa = v0[cands, ax1], v0[cands, ax2], v0[cands, axis]
        B1, B2, Ba = v1[cands, ax1], v1[cands, ax2], v1[cands, axis]
        C1, C2, Ca = v2[cands, ax1], v2[cands, ax2], v2[cands, axis]
        e1_1, e1_2 = B1 - A1, B2 - A2
        e2_1, e2_2 = C1 - A1, C2 - A2
        det = e1_1 * e2_2 - e1_2 * e2_1
        valid = np.abs(det) > eps
        if not valid.any():
            continue
        da1 = (Ba - Aa)[valid]
        da2 = (Ca - Aa)[valid]
        A1, A2, Aa = A1[valid], A2[valid], Aa[valid]
        e1_1, e1_2 = e1_1[valid], e1_2[valid]
        e2_1, e2_2 = e2_1[valid], e2_2[valid]
        inv_det = 1.0 / det[valid]

        # Chunk points to cap memory
        for s in range(0, pts.size, 512):
            sub = pts[s : s + 512]
            r1 = q1[sub, None] - A1[None, :]
            r2 = q2[sub, None] - A2[None, :]
            u = (r1 * e2_2[None, :] - r2 * e2_1[None, :]) * inv_det[None, :]
            v = (e1_1[None, :] * r2 - e1_2[None, :] * r1) * inv_det[None, :]
            hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
            if hit.any():
                a_hit = Aa[None, :] + u * da1[None, :] + v * da2[None, :]
                crossings = np.sum(hit & (a_hit > qa[sub, None]), axis=1)
                out[sub] = (crossings & 1) == 1
    return out


class ClosedMeshHull:
    """Symmetric 3D solid defined directly by a closed or sewn triangle mesh (full body or starboard).

    Supports non-single-valued geometries (stepped planing hulls, bilge keels, twin shafts/struts,
    rudders, deckhouses) that cannot be represented as `y = h(x, z)`. Uses exact point-triangle
    distances via `_clustered_min_dist2` and majority-voted 3-axis ray parity for robust sign
    determination even on sewn IGES meshes with small residual patch seams.
    """

    def __init__(self, full_tris, watertight=True):
        T = np.asarray(full_tris, dtype=np.float64).reshape(-1, 3, 3)
        area2 = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        T = T[area2 > 1e-18]
        self.full_tris = T
        self.watertight = bool(watertight)
        # Keep starboard-touching triangles for distance queries (y >= 0 folded)
        stbd = T[:, :, 1].max(axis=1) >= -1e-6
        self.tris = T[stbd]
        self.tri_min = self.tris.min(axis=1)
        self.tri_max = self.tris.max(axis=1)
        self.verts = np.unique(self.tris.reshape(-1, 3), axis=0)
        lo = T.reshape(-1, 3).min(axis=0)
        hi = T.reshape(-1, 3).max(axis=0)
        self._box = (
            (float(lo[0]), 0.0, float(lo[2])),
            (float(hi[0]), float(max(abs(lo[1]), abs(hi[1]))), float(hi[2])),
        )

    @property
    def box(self):
        return self._box

    def inside(self, P):
        P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        (lo, hi) = self._box
        in_bb = (
            (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0])
            & (np.abs(P[:, 1]) <= hi[1])
            & (P[:, 2] >= lo[2]) & (P[:, 2] <= hi[2])
        )
        out = np.zeros(P.shape[0], dtype=bool)
        idx = np.nonzero(in_bb)[0]
        if idx.size == 0:
            return out
        Q = P[idx].copy()
        Q[:, 1] = np.abs(Q[:, 1])
        if self.watertight:
            # Single-axis exact parity on guaranteed watertight mesh
            out[idx] = _ray_parity_axis(Q, self.full_tris, axis=1)
        else:
            # 3-axis majority vote: immune to isolated small IGES patch seams
            votes = (
                _ray_parity_axis(Q, self.full_tris, axis=0).astype(np.int8)
                + _ray_parity_axis(Q, self.full_tris, axis=1).astype(np.int8)
                + _ray_parity_axis(Q, self.full_tris, axis=2).astype(np.int8)
            )
            out[idx] = votes >= 2
        return out

    def volume_below(self, z_cut=0.0):
        """Volume of the full symmetric solid below `z = z_cut` via deterministic 3D quadrature."""
        (lo, hi) = self._box
        z_hi = min(hi[2], float(z_cut))
        if z_hi <= lo[2]:
            return 0.0
        # 140 x 48 x 48 starboard quadrature (~322k pts -> <0.15% error in ~1s)
        nx, ny, nz = 140, 48, 48
        dx = (hi[0] - lo[0]) / nx
        dy = (hi[1] - lo[1]) / ny
        dz = (z_hi - lo[2]) / nz
        xs = lo[0] + (np.arange(nx) + 0.5) * dx
        ys = lo[1] + (np.arange(ny) + 0.5) * dy
        zs = lo[2] + (np.arange(nz) + 0.5) * dz
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        P = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
        return float(2.0 * self.inside(P).sum() * dx * dy * dz)

    def signed_distance(self, P, cell=None):
        """Exact signed distance (< 0 inside) at points `P` (m, 3); `y` is folded to `|y|`."""
        P = np.array(P, dtype=np.float64, copy=True).reshape(-1, 3)
        P[:, 1] = np.abs(P[:, 1])
        if P.shape[0] == 0:
            return np.zeros(0)
        if cell is None:
            (lo, hi) = self.box
            cell = max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 40.0
        d2 = _clustered_min_dist2(P, self.tris, self.tri_min, self.tri_max, self.verts, cell)
        d = np.sqrt(d2)
        return np.where(self.inside(P), -d, d)


# =============================================================================
# Exact point-triangle distance (vectorized) with bound-based culling
# =============================================================================

def _point_tri_dist2(P, A, B, C):
    """Squared distance from points P (m, 3) to triangles A, B, C (k, 3): returns (m, k).

    Ericson, Real-Time Collision Detection, 5.1.5 (closest point on triangle), vectorized.
    """
    P = P[:, None, :]
    A = A[None]
    B = B[None]
    C = C[None]
    ab = B - A
    ac = C - A
    ap = P - A
    d1 = np.einsum("...i,...i->...", ab, ap)
    d2 = np.einsum("...i,...i->...", ac, ap)
    bp = P - B
    d3 = np.einsum("...i,...i->...", ab, bp)
    d4 = np.einsum("...i,...i->...", ac, bp)
    cp = P - C
    d5 = np.einsum("...i,...i->...", ab, cp)
    d6 = np.einsum("...i,...i->...", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2

    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v_in = np.where(denom != 0, vb / denom, 0.0)
        w_in = np.where(denom != 0, vc / denom, 0.0)
        # Default: interior (barycentric v on ac... written as A + ab*v + ac*w).
        cv = v_in
        cw = w_in
        # Region priorities (earlier wins), applied in reverse so the first matching region sticks.
        bc_t = np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) / ((d4 - d3) + (d5 - d6)), 0.0)
        m_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        cv = np.where(m_bc, 1.0 - bc_t, cv)
        cw = np.where(m_bc, bc_t, cw)
        ac_t = np.where(d2 - d6 != 0, d2 / (d2 - d6), 0.0)
        m_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        cv = np.where(m_ac, 0.0, cv)
        cw = np.where(m_ac, ac_t, cw)
        m_c = (d6 >= 0) & (d5 <= d6)
        cv = np.where(m_c, 0.0, cv)
        cw = np.where(m_c, 1.0, cw)
        ab_t = np.where(d1 - d3 != 0, d1 / (d1 - d3), 0.0)
        m_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        cv = np.where(m_ab, ab_t, cv)
        cw = np.where(m_ab, 0.0, cw)
        m_b = (d3 >= 0) & (d4 <= d3)
        cv = np.where(m_b, 1.0, cv)
        cw = np.where(m_b, 0.0, cw)
        m_a = (d1 <= 0) & (d2 <= 0)
        cv = np.where(m_a, 0.0, cv)
        cw = np.where(m_a, 0.0, cw)
    Q = A + ab * cv[..., None] + ac * cw[..., None]
    diff = P - Q
    return np.einsum("...i,...i->...", diff, diff)


def _aabb_box_dist2(qmin, qmax, tmin, tmax):
    gap = np.maximum(0.0, np.maximum(tmin - qmax, qmin - tmax))
    return np.einsum("ki,ki->k", gap, gap)


_POOL_ARGS = None


def _pool_init(tris, tmin, tmax, verts):
    global _POOL_ARGS
    _POOL_ARGS = (tris, tmin, tmax, verts)


def _pool_work(P, cell):
    tris, tmin, tmax, verts = _POOL_ARGS
    return _clustered_min_dist2(P, tris, tmin, tmax, verts, cell, workers=1)


def bake_workers():
    """Worker processes for distance queries: $LAMINATE_BAKE_WORKERS, else the CPU count."""
    env = os.environ.get("LAMINATE_BAKE_WORKERS")
    return max(1, int(env)) if env else max(1, os.cpu_count() or 1)


def _clustered_min_dist2(P, tris, tmin, tmax, verts, cell, tri_chunk=384, pt_chunk=1024, leaf_pts=16,
                         workers=None, parallel_min_points=20000):
    """Exact min squared distance from each point to `tris`, culled in two levels.

    Points are grouped into cells of size `cell`. Each group keeps the triangles whose AABB is
    within an upper bound of the group's box (nearest surface vertex to its centre + its radius).
    A large group is then split into sub-cells of about `leaf_pts` points, each with its own,
    tighter bound taken from the group's candidate vertices, and only those candidates are tested
    exactly. Every bound comes from a real surface vertex, so no nearest triangle is ever dropped.
    """
    keys = np.floor((P - P.min(axis=0)) / cell).astype(np.int64)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    ks = keys[order]
    brk = np.nonzero(np.any(np.diff(ks, axis=0) != 0, axis=1))[0] + 1
    groups = np.split(order, brk)
    out = np.empty(P.shape[0], dtype=np.float64)

    workers = bake_workers() if workers is None else workers
    if workers > 1 and P.shape[0] >= parallel_min_points and len(groups) > 1:
        # Whole groups to each task (results are exact, so independent of the split).
        import concurrent.futures as cf
        import multiprocessing as mp
        n_tasks = min(len(groups), 8 * workers)
        bounds = np.searchsorted(np.cumsum([g.size for g in groups]),
                                 np.linspace(0, P.shape[0], n_tasks + 1)[1:-1])
        splits = [0, *bounds.tolist(), len(groups)]  # slice the list: an object array of equal-size groups goes 2-D
        parts = [np.concatenate(groups[a:b]) for a, b in zip(splits, splits[1:]) if a < b]
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                    initializer=_pool_init, initargs=(tris, tmin, tmax, verts)) as ex:
            for part, d2 in zip(parts, ex.map(_pool_work, [P[pt] for pt in parts], [cell] * len(parts))):
                out[part] = d2
        return out

    A, B, C = tris[:, 0], tris[:, 1], tris[:, 2]

    def bound_and_cull(Q, cand_idx, cand_verts):
        qmin, qmax = Q.min(axis=0), Q.max(axis=0)
        c = 0.5 * (qmin + qmax)
        r = 0.5 * float(np.linalg.norm(qmax - qmin))
        dv = cand_verts - c
        ub = math.sqrt(float(np.einsum("ki,ki->k", dv, dv).min())) + r
        sub_min = tmin if cand_idx is None else tmin[cand_idx]
        sub_max = tmax if cand_idx is None else tmax[cand_idx]
        keep = np.nonzero(_aabb_box_dist2(qmin, qmax, sub_min, sub_max) <= ub * ub * (1 + 1e-12) + 1e-30)[0]
        return keep if cand_idx is None else cand_idx[keep]

    def exact(idx, cand):
        Q = P[idx]
        best = np.full(idx.size, np.inf)
        for t in range(0, cand.size, tri_chunk):
            ci = cand[t : t + tri_chunk]
            best = np.minimum(best, _point_tri_dist2(Q, A[ci], B[ci], C[ci]).min(axis=1))
        out[idx] = best

    for g in groups:
        for s in range(0, g.size, pt_chunk):
            idx = g[s : s + pt_chunk]
            Q = P[idx]
            cand = bound_and_cull(Q, None, verts)
            if idx.size <= leaf_pts or cand.size <= 64:
                exact(idx, cand)
                continue
            cand_verts = tris[cand].reshape(-1, 3)
            k = int(math.ceil((idx.size / leaf_pts) ** (1.0 / 3.0)))
            qmin, qmax = Q.min(axis=0), Q.max(axis=0)
            span = np.maximum(qmax - qmin, 1e-300)
            sk = np.minimum((((Q - qmin) / span) * k).astype(np.int64), k - 1)
            skey = (sk[:, 0] * k + sk[:, 1]) * k + sk[:, 2]
            so = np.argsort(skey, kind="stable")
            sb = np.nonzero(np.diff(skey[so]) != 0)[0] + 1
            for sub in np.split(so, sb):
                sidx = idx[sub]
                exact(sidx, bound_and_cull(P[sidx], cand, cand_verts))
    return out


# =============================================================================
# Two-level brick bake (Chine layout)
# =============================================================================

def bake_two_level_brick(hull: OffsetHull, h: float, coarse_factor: int = 4, block_size: int = 8,
                         eps_sdf: float | None = None, band: float | None = None, padding: float | None = None,
                         max_axis_nodes: int = 65536):
    """Bake a format-v2 two-level brick of `hull` with isotropic fine spacing `h`.

    Defaults follow `Chine/docs/sdf-brick-format.md`: eps = 0.85 * 2h, band = eps + 1.5h,
    fine padding max(3h, 2.5 eps), coarse spacing `coarse_factor * h` padded by 2 coarse cells,
    symmetry plane y = 0 at node 0 of both levels.
    """
    t0 = time.time()
    eps = 0.85 * 2.0 * h if eps_sdf is None else float(eps_sdf)
    band = eps + 1.5 * h if band is None else float(band)
    pad = max(3.0 * h, 2.5 * eps) if padding is None else float(padding)
    (sx0, sy0, sz0), (sx1, sy1, sz1) = hull.box

    # Fine grid (SDFBakeGrid): node 0 of the symmetry axis on the plane.
    o = np.array([sx0 - pad, 0.0, sz0 - pad])
    hi = np.array([sx1 + pad, sy1 + pad, sz1 + pad])
    n = np.maximum(3, np.ceil((hi - o) / h).astype(int) + 1)
    nx, ny, nz = (int(v) for v in n)
    if max(nx, ny, nz) > max_axis_nodes:
        raise ValueError(
            f"fine dims {(nx, ny, nz)} exceed {max_axis_nodes} nodes on an axis; "
            "stdlib/sdf_brick's floorNonNeg16 stencil search covers up to 65536"
        )
    fine_max = o + (n - 1) * h

    # Coarse grid (SDFTwoLevelBake): fine box grown by 2 coarse cells, node 0 on the plane.
    H = coarse_factor * h
    cpad = 2.0 * H
    c_lo = o - cpad
    c_lo[1] = 0.0
    c_hi = fine_max + cpad
    cn = np.maximum(3, np.ceil((c_hi - c_lo) / H).astype(int) + 1)
    cnx, cny, cnz = (int(v) for v in cn)

    # 1. Coarse level: exact at every node.
    ci = np.stack(np.meshgrid(np.arange(cnx), np.arange(cny), np.arange(cnz), indexing="ij"), -1).reshape(-1, 3)
    c_vals = hull.signed_distance(c_lo + ci * H, cell=8 * H).reshape(cnx, cny, cnz)
    coarse_coeffs = pad_3d_quadratic_linear(c_vals, sym_axis=1).reshape(-1)

    # 2. Active fine blocks: |phi(centre)| - half_diag < band + h.
    B = int(block_size)
    bd = (n + B - 1) // B
    bdx, bdy, bdz = (int(v) for v in bd)
    bi = np.stack(np.meshgrid(np.arange(bdx), np.arange(bdy), np.arange(bdz), indexing="ij"), -1).reshape(-1, 3)
    cnt = np.minimum(B, n[None, :] - bi * B)
    centres = o + (bi * B + 0.5 * (cnt - 1)) * h
    rad = 0.5 * np.linalg.norm((cnt - 1) * h, axis=1)
    phi_c = hull.signed_distance(centres, cell=8 * B * h)
    active = np.abs(phi_c) - rad < band + h
    slots = np.full(bdx * bdy * bdz, -1, dtype=np.int32)
    flat = (bi[:, 0] * bdy + bi[:, 1]) * bdz + bi[:, 2]
    act_idx = np.nonzero(active)[0]
    slots[flat[act_idx]] = np.arange(act_idx.size, dtype=np.int32)
    active_blocks = bi[act_idx]

    # 3. Fine nodes read by stored blocks: each block's padded window holds fine nodes
    #    block*B - 1 .. block*B + B (clipped). Ghosts only need nodes already in the window.
    need = np.zeros((nx, ny, nz), dtype=bool)
    for bx, by, bz in active_blocks:
        need[max(0, bx * B - 1) : min(nx, bx * B + B + 1),
             max(0, by * B - 1) : min(ny, by * B + B + 1),
             max(0, bz * B - 1) : min(nz, bz * B + B + 1)] = True
    f_vals = np.full((nx, ny, nz), np.nan)
    ni = np.argwhere(need)
    f_vals[need] = hull.signed_distance(o + ni * h, cell=B * h)
    f_padded = pad_3d_quadratic_linear(f_vals, sym_axis=1)

    E = B + 2
    pool = np.zeros((act_idx.size, E, E, E), dtype=np.float64)
    for s, (bx, by, bz) in enumerate(active_blocks):
        x0, y0, z0 = bx * B, by * B, bz * B
        x1, y1, z1 = min(x0 + E, nx + 2), min(y0 + E, ny + 2), min(z0 + E, nz + 2)
        pool[s, : x1 - x0, : y1 - y0, : z1 - z0] = f_padded[x0:x1, y0:y1, z0:z1]
    if np.isnan(pool).any():
        raise AssertionError("stored block read a fine node that was not evaluated")

    return {
        "fine_dims": (nx, ny, nz),
        "fine_origin": tuple(float(v) for v in o),
        "fine_spacing": (h, h, h),
        "block_size": B,
        "block_dims": (bdx, bdy, bdz),
        "coarse_dims": (cnx, cny, cnz),
        "coarse_origin": tuple(float(v) for v in c_lo),
        "coarse_spacing": (H, H, H),
        "sym_axis": 1,
        "sym_value": 0.0,
        "band": band,
        "eps_sdf": eps,
        "slots": slots,
        "pool_f64": pool.reshape(-1),
        "pool_f32": pool.reshape(-1).astype(np.float32),
        "coarse_f64": coarse_coeffs,
        "coarse_f32": coarse_coeffs.astype(np.float32),
        "bake_ms": 1000.0 * (time.time() - t0),
    }


def write_two_level_brick_laminate(brick: dict, base_path: str, frame: dict | None = CHINE_FRAME, extra: dict | None = None):
    """Write `base.json`, `base.blocks.bin`, `base.pool.bin`, `base.coarse.bin` (format v2, little-endian)."""
    nx, ny, nz = brick["fine_dims"]
    cnx, cny, cnz = brick["coarse_dims"]
    B = int(brick["block_size"])
    meta = {
        "formatVersion": 2,
        "dims": [nx, ny, nz],
        "paddedDims": [nx + 2, ny + 2, nz + 2],
        "origin": list(brick["fine_origin"]),
        "spacing": list(brick["fine_spacing"]),
        "symAxis": int(brick["sym_axis"]),
        "symValue": float(brick["sym_value"]),
        "prefiltered": False,
        "nCoeffs": (nx + 2) * (ny + 2) * (nz + 2),
        "bakeMs": round(float(brick.get("bake_ms", 0.0)), 1),
        "band": float(brick["band"]),
        "denseFine": False,
        "blockSize": B,
        "blockEdge": B + 2,
        "blockDims": list(brick["block_dims"]),
        "activeBlockCount": int((np.asarray(brick["slots"]) >= 0).sum()),
        "coarse": {
            "dims": [cnx, cny, cnz],
            "paddedDims": [cnx + 2, cny + 2, cnz + 2],
            "origin": list(brick["coarse_origin"]),
            "spacing": list(brick["coarse_spacing"]),
            "nCoeffs": (cnx + 2) * (cny + 2) * (cnz + 2),
        },
    }
    if frame is not None:
        meta["frame"] = frame
    if extra:
        meta.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(base_path)), exist_ok=True)
    with open(f"{base_path}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    np.asarray(brick["slots"], dtype="<i4").tofile(f"{base_path}.blocks.bin")
    np.asarray(brick["pool_f32"], dtype="<f4").tofile(f"{base_path}.pool.bin")
    np.asarray(brick["coarse_f32"], dtype="<f4").tofile(f"{base_path}.coarse.bin")
    return meta


# =============================================================================
# Vectorized body-frame sampling (phi only) of a two-level brick
# =============================================================================

def _quad_basis_vec(u, n):
    u = np.clip(u, 0.0, n - 1.0)
    i = np.clip(np.floor(u + 0.5).astype(np.int64), 0, n - 1)
    s = u - i
    a, b = 0.5 - s, 0.5 + s
    return i, np.stack([0.5 * a * a, 0.75 - s * s, 0.5 * b * b], axis=-1)


def _sample_level(coeff, dims, origin, spacing, P, base_fn):
    """Generic 27-point stencil; `base_fn(ix, iy, iz)` -> (flat base index, strides)."""
    n = np.asarray(dims)
    o = np.asarray(origin)
    h = np.asarray(spacing)
    ix, wx = _quad_basis_vec((P[:, 0] - o[0]) / h[0], n[0])
    iy, wy = _quad_basis_vec((P[:, 1] - o[1]) / h[1], n[1])
    iz, wz = _quad_basis_vec((P[:, 2] - o[2]) / h[2], n[2])
    base, sx, sy = base_fn(ix, iy, iz)
    phi = np.zeros(P.shape[0])
    for da in range(3):
        for db in range(3):
            off = base + da * sx + db * sy
            fz = wz[:, 0] * coeff[off] + wz[:, 1] * coeff[off + 1] + wz[:, 2] * coeff[off + 2]
            phi += wx[:, da] * wy[:, db] * fz
    hi = o + (n - 1) * h
    e = np.where(P < o, P - o, np.where(P > hi, P - hi, 0.0))
    return phi + np.sqrt(np.einsum("ki,ki->k", e, e))


def fine_slot_vec(brick, P):
    """Pool slot (or -1) of the fine block each folded body-frame point would sample."""
    n = np.asarray(brick["fine_dims"])
    o = np.asarray(brick["fine_origin"])
    h = np.asarray(brick["fine_spacing"])
    B = int(brick["block_size"])
    bdx, bdy, bdz = brick["block_dims"]
    u = (P - o) / h
    in_fine = np.all((u >= 0.0) & (u <= n - 1.0), axis=1)
    i = np.clip(np.floor(np.clip(u, 0.0, n - 1.0) + 0.5).astype(np.int64), 0, n - 1)
    b = i // B
    slot = np.asarray(brick["slots"])[(b[:, 0] * bdy + b[:, 1]) * bdz + b[:, 2]]
    return np.where(in_fine, slot, -1)


def sample_two_level_phi_vec(brick, P, use_f32=True):
    """Body-frame phi of a two-level brick at points `P` (m, 3): folds y about the symmetry plane
    (sym axis 1 only, no demihull offset) and picks the level as `sample_two_level_brick_py` does."""
    if int(brick["sym_axis"]) != 1:
        raise ValueError("only symAxis = 1 bricks are supported here")
    P = np.array(P, dtype=np.float64, copy=True).reshape(-1, 3)
    sv = float(brick["sym_value"])
    P[:, 1] = sv + np.abs(P[:, 1] - sv)
    pool = np.asarray(brick["pool_f32"] if use_f32 else brick["pool_f64"], dtype=np.float64)
    coarse = np.asarray(brick["coarse_f32"] if use_f32 else brick["coarse_f64"], dtype=np.float64)
    slot = fine_slot_vec(brick, P)
    out = np.empty(P.shape[0])

    fm = slot >= 0
    if fm.any():
        B = int(brick["block_size"])
        E = B + 2
        sl = slot[fm]

        def fine_base(ix, iy, iz):
            lx, ly, lz = ix - (ix // B) * B, iy - (iy // B) * B, iz - (iz // B) * B
            return sl * E ** 3 + (lx * E + ly) * E + lz, E * E, E

        out[fm] = _sample_level(pool, brick["fine_dims"], brick["fine_origin"], brick["fine_spacing"], P[fm], fine_base)
    cm = ~fm
    if cm.any():
        cnx, cny, cnz = brick["coarse_dims"]
        cpy, cpz = cny + 2, cnz + 2

        def coarse_base(ix, iy, iz):
            return ix * cpy * cpz + iy * cpz + iz, cpy * cpz, cpz

        out[cm] = _sample_level(coarse, brick["coarse_dims"], brick["coarse_origin"], brick["coarse_spacing"], P[cm], coarse_base)
    return out


# =============================================================================
# Brick accuracy verification gates (shared with `scripts/bake_cad_bricks.py`)
# =============================================================================

COARSE_FACTOR = 2
GATE_IN_BAND_P50_OVER_H = 0.02
GATE_IN_BAND_P99_OVER_H = 0.30
GATE_IN_BAND_MAX_OVER_H = 0.50
GATE_OUTSIDE_FAR_REL_MAX = 0.10
GATE_VOLUME_REL_MAX = 0.02


def _near_surface_points(hull, n, spread, rng):
    """Random points within `spread` of random boundary triangles (area-weighted)."""
    T = hull.tris
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    k = rng.choice(T.shape[0], size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    bary = np.stack([1 - s, s * (1 - r2), s * r2], axis=1)
    pts = np.einsum("ki,kij->kj", bary, T[k])
    return pts + rng.uniform(-spread, spread, size=(n, 3))


def check_brick(
    name,
    hull,
    info,
    base,
    n_pts=20000,
    seed=0,
    max_band_p50_over_h=GATE_IN_BAND_P50_OVER_H,
    max_band_p99_over_h=GATE_IN_BAND_P99_OVER_H,
    max_band_max_over_h=GATE_IN_BAND_MAX_OVER_H,
    max_outside_far_rel=GATE_OUTSIDE_FAR_REL_MAX,
    max_vol_rel=GATE_VOLUME_REL_MAX,
):
    rng = np.random.default_rng(seed)
    br = read_two_level_brick_laminate(base)
    h = br["fine_spacing"][0]
    band = br["band"]
    lo = np.array(br["fine_origin"])
    hi = lo + (np.array(br["fine_dims"]) - 1) * h
    c_lo = np.array(br["coarse_origin"])
    c_hi = c_lo + (np.array(br["coarse_dims"]) - 1) * np.array(br["coarse_spacing"])
    results = {}
    failures = []

    P = np.concatenate([
        _near_surface_points(hull, n_pts, 2.0 * band, rng),
        rng.uniform(lo, hi, size=(n_pts, 3)),
        rng.uniform(c_lo, c_hi, size=(n_pts, 3)),
    ])
    P[:, 1] = np.abs(P[:, 1])
    phi_x = hull.signed_distance(P)
    phi_b = sample_two_level_phi_vec(br, P, use_f32=True)
    slot = fine_slot_vec(br, P)
    a = np.abs(phi_x)

    in_band = a < band
    miss = int((in_band & (slot < 0)).sum())
    results["in_band_points"] = int(in_band.sum())
    results["in_band_not_in_stored_block"] = miss
    if results["in_band_points"] == 0:
        failures.append("in_band_points == 0")
    if miss != 0:
        failures.append(f"in_band_not_in_stored_block={miss} > 0")
    err_band = np.abs(phi_b - phi_x)[in_band]
    if err_band.size > 0:
        results["in_band_abs_err_p50_over_h"] = float(np.percentile(err_band, 50) / h)
        results["in_band_abs_err_p99_over_h"] = float(np.percentile(err_band, 99) / h)
        results["in_band_abs_err_max_over_h"] = float(err_band.max() / h)
    else:
        results["in_band_abs_err_p50_over_h"] = float("inf")
        results["in_band_abs_err_p99_over_h"] = float("inf")
        results["in_band_abs_err_max_over_h"] = float("inf")
    if results["in_band_abs_err_p50_over_h"] > max_band_p50_over_h:
        failures.append(
            f"in_band_abs_err_p50_over_h={results['in_band_abs_err_p50_over_h']:.4f} > {max_band_p50_over_h}"
        )
    if results["in_band_abs_err_p99_over_h"] > max_band_p99_over_h:
        failures.append(
            f"in_band_abs_err_p99_over_h={results['in_band_abs_err_p99_over_h']:.4f} > {max_band_p99_over_h}"
        )
    if results["in_band_abs_err_max_over_h"] > max_band_max_over_h:
        failures.append(
            f"in_band_abs_err_max_over_h={results['in_band_abs_err_max_over_h']:.4f} > {max_band_max_over_h}"
        )

    far = a > h
    wrong_sign = int((far & (np.sign(phi_b) != np.sign(phi_x))).sum())
    results["sign_wrong_beyond_h"] = wrong_sign
    if wrong_sign != 0:
        failures.append(f"sign_wrong_beyond_h={wrong_sign} > 0")

    out_far = (phi_x > band)
    rel = np.abs(phi_b - phi_x)[out_far] / phi_x[out_far]
    results["outside_beyond_band_rel_err_max"] = float(rel.max()) if rel.size else 0.0
    if results["outside_beyond_band_rel_err_max"] > max_outside_far_rel:
        failures.append(
            f"outside_beyond_band_rel_err_max={results['outside_beyond_band_rel_err_max']:.4f} > {max_outside_far_rel}"
        )
    in_far = (phi_x < -band)
    rel_in = np.abs(phi_b - phi_x)[in_far] / -phi_x[in_far]
    results["inside_beyond_band_rel_err_max"] = float(rel_in.max()) if rel_in.size else 0.0

    (x0, _, z0), (x1, y1, _) = hull.box
    edges = [(x0, x1), (0.0, y1 + h), (z0, 0.0)]
    mids, cell = [], 1.0
    for a_e, b_e in edges:
        nc = max(1, int(round((b_e - a_e) / (0.5 * h))))
        gc = (b_e - a_e) / nc
        mids.append(a_e + (np.arange(nc) + 0.5) * gc)
        cell *= gc
    xm, ym, zm = mids
    vol = 0.0
    for xi in range(0, xm.size, 64):
        X, Y, Z = np.meshgrid(xm[xi : xi + 64], ym, zm, indexing="ij")
        Q = np.stack([X, Y, Z], -1).reshape(-1, 3)
        vol += float((sample_two_level_phi_vec(br, Q) < 0).sum()) * cell
    vol *= 2.0
    v_pl = hull.volume_below(0.0)
    results["volume_brick_m3"] = vol
    results["volume_table_m3"] = v_pl
    results["volume_brick_vs_table_rel"] = vol / v_pl - 1.0
    if "volume_ref_m3" in info:
        results["volume_table_vs_ref_rel"] = v_pl / info["volume_ref_m3"] - 1.0
    if abs(results["volume_brick_vs_table_rel"]) > max_vol_rel:
        failures.append(
            f"|volume_brick_vs_table_rel|={abs(results['volume_brick_vs_table_rel']):.4f} > {max_vol_rel}"
        )

    results["gates"] = {
        "in_band_abs_err_p50_over_h_max": max_band_p50_over_h,
        "in_band_abs_err_p99_over_h_max": max_band_p99_over_h,
        "in_band_abs_err_max_over_h_max": max_band_max_over_h,
        "outside_beyond_band_rel_err_max": max_outside_far_rel,
        "volume_brick_vs_table_rel_max": max_vol_rel,
    }
    results["failures"] = failures
    results["ok"] = len(failures) == 0
    return results
