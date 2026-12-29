#!/usr/bin/env python3
"""
Rectilinear Stretched-Grid Generator (`dx(i), dy(j), dz(k)`) for `lam_interfoam` & `lam_seakeeping`.

Packs uniform fine cells across a near-body / free-surface region `[fine_lo, fine_hi]` and
stretches smoothly (adjacent cell ratio `<= max_ratio`, default `1.15`) toward far-field
boundaries or deep-water tank floors. Optionally aligns a reference coordinate (e.g. calm
waterline `z = 0.0`) to an exact cell face so two-phase hydrostatic equilibrium holds to
machine precision (`gz_f = 0.0`).
"""
from __future__ import annotations

import math
import numpy as np


def _geom_series_sum(h0: float, r: float, n: int) -> float:
    if n <= 0:
        return 0.0
    if abs(r - 1.0) < 1e-12:
        return h0 * n
    return h0 * r * (r ** n - 1.0) / (r - 1.0)


def _solve_stretch_ratio(h0: float, n: int, target_len: float, max_ratio: float) -> float:
    """Solve `sum_{k=1..n} h0 * r^k = target_len` for `r in [1.0, max_ratio]`."""
    if n <= 0 or target_len <= h0 * n:
        return 1.0
    max_len = _geom_series_sum(h0, max_ratio, n)
    if target_len >= max_len:
        return max_ratio
    lo, hi = 1.0, max_ratio
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _geom_series_sum(h0, mid, n) < target_len:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_stretched_axis(
    n_total: int,
    fine_lo: float,
    fine_hi: float,
    h_fine: float,
    lo_target: float | None = None,
    hi_target: float | None = None,
    n_lo: int | None = None,
    n_hi: int | None = None,
    max_ratio: float = 1.15,
    snap_face: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct a 1D rectilinear stretched grid `(centers, widths, faces)`.

    - Uniform fine cells of width `h_fine` cover `[fine_lo, fine_hi]`.
    - Remaining cells stretch smoothly outward with adjacent ratio `<= max_ratio`.
    - If `snap_face` is provided (e.g. `0.0` for the calm free surface), the fine region is
      anchored so `snap_face` lies on an exact cell face.
    - Returns `(centers[n_total], widths[n_total], faces[n_total + 1])` in float64.
    """
    if h_fine <= 0.0:
        raise ValueError("h_fine must be positive")
    if snap_face is not None:
        k_lo = math.floor((fine_lo - snap_face) / h_fine)
        k_hi = math.ceil((fine_hi - snap_face) / h_fine)
        fine_lo_adj = snap_face + k_lo * h_fine
        fine_hi_adj = snap_face + k_hi * h_fine
        n_fine = max(1, k_hi - k_lo)
    else:
        n_fine = max(1, int(round((fine_hi - fine_lo) / h_fine)))
        mid = 0.5 * (fine_lo + fine_hi)
        fine_lo_adj = mid - 0.5 * n_fine * h_fine
        fine_hi_adj = mid + 0.5 * n_fine * h_fine

    if n_fine > n_total:
        raise ValueError(f"Fine zone needs {n_fine} cells > n_total={n_total}")

    rem = n_total - n_fine
    if n_lo is not None and n_hi is not None:
        if n_lo + n_fine + n_hi != n_total:
            raise ValueError(f"n_lo({n_lo}) + n_fine({n_fine}) + n_hi({n_hi}) != n_total({n_total})")
    elif n_lo is not None:
        n_hi = rem - n_lo
    elif n_hi is not None:
        n_lo = rem - n_hi
    else:
        lo_need = max(0.0, fine_lo_adj - lo_target) if lo_target is not None else 1.0
        hi_need = max(0.0, hi_target - fine_hi_adj) if hi_target is not None else 1.0
        if lo_need + hi_need <= 1e-12:
            n_lo = rem // 2
            n_hi = rem - n_lo
        else:
            frac_lo = lo_need / (lo_need + hi_need)
            n_lo = int(round(rem * frac_lo))
            n_lo = max(0, min(rem, n_lo))
            n_hi = rem - n_lo

    if n_lo < 0 or n_hi < 0:
        raise ValueError(f"Invalid split: n_lo={n_lo}, n_fine={n_fine}, n_hi={n_hi}")

    r_lo = (
        max_ratio
        if lo_target is None
        else _solve_stretch_ratio(h_fine, n_lo, max(0.0, fine_lo_adj - lo_target), max_ratio)
    )
    r_hi = (
        max_ratio
        if hi_target is None
        else _solve_stretch_ratio(h_fine, n_hi, max(0.0, hi_target - fine_hi_adj), max_ratio)
    )

    w_lo = [h_fine * (r_lo ** (n_lo - k)) for k in range(n_lo)]
    w_mid = [h_fine] * n_fine
    w_hi = [h_fine * (r_hi ** (k + 1)) for k in range(n_hi)]
    widths = np.array(w_lo + w_mid + w_hi, dtype=np.float64)

    x0 = fine_lo_adj - float(np.sum(w_lo))
    faces = np.empty(n_total + 1, dtype=np.float64)
    faces[0] = x0
    faces[1:] = x0 + np.cumsum(widths)
    centers = 0.5 * (faces[:-1] + faces[1:])

    if n_total > 1:
        ratios = np.maximum(widths[1:] / widths[:-1], widths[:-1] / widths[1:])
        assert float(np.max(ratios)) <= max_ratio + 1e-6, f"Max stretch ratio {np.max(ratios):.4f} > {max_ratio}"

    return centers, widths, faces


def make_dual_focus_axis(
    x_bow_lo: float,
    x_bow_hi: float,
    n_bow: int,
    x_st_lo: float,
    x_st_hi: float,
    n_st: int,
    n_mid: int,
    n_up: int,
    n_dn: int,
    max_ratio: float = 1.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct a 1D dual-focus stretched axis `(centers, widths, faces)` with uniform fine cells
    across two curved focus regions `[x_bow_lo, x_bow_hi]` and `[x_st_lo, x_st_hi]`, symmetric
    geometric stretching across the straight mid-region `[x_bow_hi, x_st_lo]`, and geometric
    far-field growth upstream/downstream, enforcing adjacent ratio `<= max_ratio`.
    """
    w_bow = np.full(n_bow, (x_bow_hi - x_bow_lo) / n_bow, dtype=np.float64)
    w_st = np.full(n_st, (x_st_hi - x_st_lo) / n_st, dtype=np.float64)
    dx_b, dx_s = float(w_bow[0]), float(w_st[0])
    L_mid = x_st_lo - x_bow_hi

    def mid_widths(r: float) -> np.ndarray:
        half = n_mid // 2
        left = np.array([dx_b * (r ** (k + 1)) for k in range(half)], dtype=np.float64)
        right = np.array([dx_s * (r ** (k + 1)) for k in range(half)][::-1], dtype=np.float64)
        if n_mid % 2 == 0:
            return np.concatenate([left, right])
        return np.concatenate([left, [0.5 * (dx_b + dx_s) * (r ** (half + 1))], right])

    lo_r, hi_r = 0.85, max_ratio
    for _ in range(60):
        mid = 0.5 * (lo_r + hi_r)
        if float(np.sum(mid_widths(mid))) < L_mid:
            lo_r = mid
        else:
            hi_r = mid
    w_mid = mid_widths(0.5 * (lo_r + hi_r))
    w_mid *= L_mid / float(np.sum(w_mid))

    w_up = np.array([dx_b * (max_ratio ** (k + 1)) for k in range(n_up)][::-1], dtype=np.float64)
    w_dn = np.array([dx_s * (max_ratio ** (k + 1)) for k in range(n_dn)], dtype=np.float64)
    widths = np.concatenate([w_up, w_bow, w_mid, w_st, w_dn])
    x0 = x_bow_lo - float(np.sum(w_up))
    faces = np.empty(len(widths) + 1, dtype=np.float64)
    faces[0] = x0
    faces[1:] = x0 + np.cumsum(widths)
    centers = 0.5 * (faces[:-1] + faces[1:])

    ratios = np.maximum(widths[1:] / widths[:-1], widths[:-1] / widths[1:])
    assert float(np.max(ratios)) <= max_ratio + 1e-4, f"Max dual-focus stretch ratio {np.max(ratios):.4f} > {max_ratio}"
    return centers, widths, faces


def make_foil_chord_axis(
    x_le_lo: float,
    x_le_hi: float,
    dx_le: float,
    x_te_lo: float,
    x_te_hi: float,
    dx_te: float,
    lo_target: float,
    hi_target: float,
    dx_mid_max: float | None = None,
    r_mid: float = 1.11,
    max_ratio: float = 1.15,
    align_mult: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct a 1D hydrofoil chordwise stretched axis `(centers, widths, faces)` with:
      - fine leading-edge band `[x_le_lo, x_le_hi]` at spacing `~dx_le`,
      - fine trailing-edge band `[x_te_lo, x_te_hi]` at spacing `~dx_te` (`dx_te >= dx_le` allowed),
      - smooth mid-chord bridge `[x_le_hi, x_te_lo]` (optionally capped at `dx_mid_max`) meeting
        without any spacing jump,
      - geometric upstream/downstream ramps reaching `<= lo_target` and `>= hi_target`,
      - total cell count rounded up to a multiple of `align_mult` via fine near-wake cells.
    """
    if r_mid < 1.0 or r_mid > max_ratio:
        raise ValueError(f"Expected 1.0 <= r_mid ({r_mid}) <= max_ratio ({max_ratio})")
    n_le = max(2, int(round((x_le_hi - x_le_lo) / dx_le)))
    n_te = max(2, int(round((x_te_hi - x_te_lo) / dx_te)))
    h_le = (x_le_hi - x_le_lo) / n_le
    h_te = (x_te_hi - x_te_lo) / n_te
    L_mid = x_te_lo - x_le_hi
    if L_mid <= 0.0:
        raise ValueError(f"Expected x_te_lo ({x_te_lo}) > x_le_hi ({x_le_hi})")

    cap = dx_mid_max if dx_mid_max is not None else float("inf")
    left_w: list[float] = []
    right_w: list[float] = []
    cur_l, cur_r = h_le, h_te
    cur_sum = 0.0
    while cur_sum + min(min(cur_l, cur_r) * r_mid, cap) <= L_mid:
        if cur_l <= cur_r:
            cur_l = min(cur_l * r_mid, cap)
            left_w.append(cur_l)
            cur_sum += cur_l
        else:
            cur_r = min(cur_r * r_mid, cap)
            right_w.append(cur_r)
            cur_sum += cur_r
    if not left_w and not right_w:
        n_m = max(1, int(math.ceil(L_mid / max(h_le, h_te))))
        w_mid = np.full(n_m, L_mid / n_m, dtype=np.float64)
    else:
        raw_mid = left_w + right_w[::-1]
        # Only insert an interior peak cell if scaling up would violate `max_ratio` at an endpoint
        # AND inserting does not compress the endpoints below `1 / max_ratio`.
        while True:
            scale = L_mid / float(sum(raw_mid))
            r_end_l = max(raw_mid[0] * scale / h_le, h_le / (raw_mid[0] * scale))
            r_end_r = max(raw_mid[-1] * scale / h_te, h_te / (raw_mid[-1] * scale))
            if max(r_end_l, r_end_r) <= max_ratio + 1e-6:
                break
            peak = min(max(cur_l, cur_r), cap)
            next_scale = L_mid / (float(sum(raw_mid)) + peak)
            if max(h_le / (raw_mid[0] * next_scale), h_te / (raw_mid[-1] * next_scale)) > max_ratio + 1e-6:
                # Rescale only interior cells (or add a smaller peak) so endpoints stay within max_ratio
                peak = max(min(h_le, h_te), L_mid - float(sum(raw_mid)))
                raw_mid.insert(len(left_w), peak)
                break
            raw_mid.insert(len(left_w), peak)
        w_mid = np.array(raw_mid, dtype=np.float64)
        w_mid *= L_mid / float(np.sum(w_mid))

    # Upstream & downstream geometric ramps
    w_up_list: list[float] = []
    cur = h_le
    while x_le_lo - sum(w_up_list) > lo_target:
        cur *= max_ratio
        w_up_list.append(cur)
    w_up = np.array(w_up_list[::-1], dtype=np.float64)

    w_dn_list: list[float] = []
    cur = h_te
    while x_te_hi + sum(w_dn_list) < hi_target:
        cur *= max_ratio
        w_dn_list.append(cur)

    n_cur = len(w_up) + n_le + len(w_mid) + n_te + len(w_dn_list)
    n_wake_pad = (align_mult - (n_cur % align_mult)) % align_mult if align_mult > 1 else 0
    w_dn = np.array([h_te] * n_wake_pad + w_dn_list, dtype=np.float64)

    widths = np.concatenate([w_up, np.full(n_le, h_le), w_mid, np.full(n_te, h_te), w_dn])
    x0 = x_le_lo - float(np.sum(w_up))
    faces = np.empty(len(widths) + 1, dtype=np.float64)
    faces[0] = x0
    faces[1:] = x0 + np.cumsum(widths)
    centers = 0.5 * (faces[:-1] + faces[1:])

    ratios = np.maximum(widths[1:] / widths[:-1], widths[:-1] / widths[1:])
    if float(np.max(ratios)) > max_ratio + 1e-3:
        raise ValueError(
            f"make_foil_chord_axis infeasible: max stretch ratio {float(np.max(ratios)):.4f} > {max_ratio} "
            f"(L_mid={L_mid:.4g}, h_le={h_le:.4g}, h_te={h_te:.4g})"
        )
    return centers, widths, faces


def make_stretched_grid_3d(
    cx: np.ndarray,
    wx: np.ndarray,
    cy: np.ndarray,
    wy: np.ndarray,
    cz: np.ndarray,
    wz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Broadcast 1D `(centers, widths)` axes into `(nx, ny, nz, 3)` `pos` and `dxyz` float32 arrays.
    """
    nx, ny, nz = len(cx), len(cy), len(cz)
    pos = np.empty((nx, ny, nz, 3), dtype=np.float32)
    pos[..., 0] = cx[:, None, None]
    pos[..., 1] = cy[None, :, None]
    pos[..., 2] = cz[None, None, :]

    dxyz = np.empty((nx, ny, nz, 3), dtype=np.float32)
    dxyz[..., 0] = wx[:, None, None]
    dxyz[..., 1] = wy[None, :, None]
    dxyz[..., 2] = wz[None, None, :]
    return pos, dxyz
