#!/usr/bin/env python3
"""
Regression verification suite for PR #7 (Stage-1 Froude BEM & Kochin F32 AD):

1. Stage-1 Froude BEM Body (`bodyPrimalFar4Img` + `bodyPrimalNearPairs`,
   `bodyDual3Far4Img` + `bodyDual3NearPairs`):
   - Randomized 48-row x 6-panel geometry spanning self-panels, sub-mm thin-foil
     near-field, smooth-blend (4.5 < rho < 6.5), cutoff-adjacent, far-field,
     near-y-symmetry, and near-free-surface points across all 4 `(ySym, hasZ)`
     image combinations.
   - Verifies `Far + scatter_add(Near)` primal & forward-mode `Dual2` tangents
     against BOTH independent 64-bit central finite differences AND
     `lam_froude/froude.lay`'s `@grad` `f8_quad_1img_jac` summed over images.

2. Stage-1 Froude BEM Wake (`wakePrimal4Img`, `wakeDual3_4Img`):
   - Randomized 24-row x 6-strip geometry spanning upstream (`dx/cRef < 0.8`),
     smooth-blend (`0.8 < dx/cRef < 2.6`), downstream regularized core (`> 2.6`),
     `chord > 0` and `chord == 0` fallback, and both `isRef` orientations across
     all 4 `(ySym, hasZ)` image combinations.
   - Verifies primal & forward-mode `Dual2` tangents against BOTH independent
     64-bit central finite differences AND `lam_froude/froude.lay`'s `@grad`
     `f9_wake_1img_jac` summed over images.

3. Host-Side Near-Pair Contract (`NearPairIdx`):
   - Verifies `build_near_pairs` + `validate_near_pairs`, confirms a conservative
     superset (`outer_cutoff_sq = 45.0 > 42.25`) produces bit-identical compiled
     `Far + Near` matrices, and confirms `validate_near_pairs` catches missing
     pairs, duplicates, disabled images, and out-of-range indices.

4. Full-Scale `kochinCoeffsRwF32` Accuracy at `P=806, W=19, M=128`:
   - Compares native `F32` Metal GPU (`kochinCoeffsRwF32` primal and `.vjp`)
     against 64-bit IEEE C99 (`F64`) across `Fn = 0.20, 0.25, 0.45, 0.85`,
     `ySym = True/False`, and a `+20 m` x-shifted sensitivity case.

Usage:
  python3 scripts/verify_stage1_g7.py                  # C99 + Metal (default: all)
  python3 scripts/verify_stage1_g7.py --backend c      # C99-only (no GPU needed)
  python3 scripts/verify_stage1_g7.py --compile-only   # Build cached runners only
  python3 scripts/verify_stage1_g7.py --skip-kochin    # Froude + NearPair only
"""
from __future__ import annotations

import argparse
import array
import math
import os
import random
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_cli import find_lam_bin
import lam_sim
from gen_froude_stage1_problems import (
    FAR_CUTOFF_SQ,
    body_4img_monolithic,
    build_near_pairs,
    central_fd_dual2_pair,
    central_fd_dual2_scalar,
    diff_img_f64,
    enabled_images,
    make_panel_from_quad,
    make_wake_strip,
    perturb_body_panel,
    perturb_body_row,
    perturb_wake_col,
    perturb_wake_row,
    reflect_quad_img,
    reflect_v3_img,
    v3_add,
    v3_scale,
    validate_near_pairs,
    wake_4img,
)
from gen_lam_ad import DEPTH_CUTOFF, GL9, PI, mode_ctx_py, panel_mode_py, panel_prep_py, segment_phase_py


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _collect_watch_paths(seed_paths: list[str], lam_bin: str) -> list[str]:
    """Transitively collect `.lay`/`.lam` dependencies (including stdlib) plus compiler/driver mtimes."""
    seen: set[str] = set()
    queue: list[str] = []

    def add_path(p: str) -> None:
        ap = os.path.abspath(p)
        if os.path.isfile(ap) and ap not in seen:
            seen.add(ap)
            queue.append(ap)

    for p in seed_paths:
        add_path(p)
        base, ext = os.path.splitext(p)
        if ext == ".lay":
            add_path(base + ".lam")
        elif ext == ".lam":
            add_path(base + ".lay")

    # Always watch core stdlib files, lam_sim.py, and the compiler binary itself
    for rel in (
        "stdlib/core.lam",
        "stdlib/vec.lam",
        "stdlib/panels.lam",
        "stdlib/panels.lay",
        "stdlib/waves.lam",
        "scripts/lam_sim.py",
    ):
        add_path(os.path.join(ROOT, rel))
    if os.path.isfile(lam_bin):
        seen.add(os.path.abspath(lam_bin))

    import_re = re.compile(r"^\s*import\s+([A-Za-z0-9_]+)\.([A-Za-z0-9_]+)\.", re.M)
    while queue:
        cur = queue.pop()
        if not cur.endswith((".lam", ".lay")):
            continue
        try:
            text = open(cur, "r", encoding="utf-8").read()
        except OSError:
            continue
        for pkg_dir, mod_name in import_re.findall(text):
            for ext in (".lam", ".lay"):
                add_path(os.path.join(ROOT, pkg_dir, mod_name + ext))

    return sorted(seen)


def _sources_mtime(paths: list[str]) -> float:
    return max(os.path.getmtime(p) for p in paths if os.path.exists(p))


def ensure_compiled(
    lam_bin: str,
    corpus_lay: str,
    entry: str,
    out_dir: str,
    dims: str,
    build_metal: bool,
    watch_paths: list[str],
    rebuild: bool,
) -> str:
    need_files = [os.path.join(out_dir, "bench_c")]
    if build_metal:
        need_files.append(os.path.join(out_dir, "bench_metal"))
    full_watch = _collect_watch_paths([corpus_lay, *watch_paths], lam_bin)
    src_mt = _sources_mtime(full_watch)
    if (not rebuild) and all(os.path.isfile(f) and os.path.getmtime(f) >= src_mt for f in need_files):
        return out_dir
    lam_sim.compile_kernel(
        lam_bin,
        corpus_lay,
        entry,
        out_dir,
        dims=dims,
        io_dtype="f64",
        allow_cli_dims=True,
        build_metal=build_metal,
    )
    return out_dir


def run_bin(exe: str, vals: list[float], out_count: int, dim_args: list[str], tmp_dir: str, tag: str) -> array.array:
    in_path = os.path.join(tmp_dir, f"{tag}_in.bin")
    out_path = os.path.join(tmp_dir, f"{tag}_out.bin")
    with open(in_path, "wb") as f:
        array.array("d", vals).tofile(f)
    cmd = [exe, in_path, out_path, "1", *dim_args]
    res = subprocess.run(cmd, capture_output=True)
    so = res.stdout.decode("utf-8", errors="replace")
    se = res.stderr.decode("utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"Runner failed ({exe}, rc={res.returncode}):\n{so}\n{se}")
    m = re.search(r"fault=0x([0-9a-fA-F]+)", so)
    if m is None:
        raise RuntimeError(f"Missing fault=0x... line in runner output ({exe}, tag={tag}):\n{so}\n{se}")
    flt = int(m.group(1), 16)
    if flt != 0:
        raise RuntimeError(f"Non-zero fault=0x{flt:x} in runner ({exe}, tag={tag}):\n{so}\n{se}")
    out = array.array("d")
    with open(out_path, "rb") as f:
        out.frombytes(f.read())
    if len(out) != out_count:
        raise RuntimeError(f"Output length mismatch for {tag}: got {len(out)}, expected {out_count}")
    return out


def pack_body_row(r: dict) -> list[float]:
    return [*r["pt"], float(r["selfId"])]


def pack_body_row_d2(r: dict) -> list[float]:
    return [*r["pt"], *r["d0"], *r["d1"], float(r["selfId"])]


def pack_body_pan(p: dict) -> list[float]:
    out = [float(p["panelId"]), *p["cent"]]
    for v in p["qRel"]:
        out.extend(v)
    out.extend(p["norm"])
    out.extend([p["area"], p["diag"], p["imgW"]])
    return out


def pack_body_pan_d2(p: dict) -> list[float]:
    out = [float(p["panelId"]), *p["cent"], *p["centD0"], *p["centD1"]]
    for k in ("qRel", "qRelD0", "qRelD1"):
        for v in p[k]:
            out.extend(v)
    out.extend(p["norm"])
    out.extend(p["normD0"])
    out.extend(p["normD1"])
    out.extend([p["area"], p["diag"], p["areaD0"], p["diagD0"], p["areaD1"], p["diagD1"]])
    out.extend([p["imgW"], p["imgWD0"], p["imgWD1"]])
    return out


def pack_flags(flags: dict) -> list[float]:
    return [1.0 if flags["ySym"] else 0.0, 1.0 if flags["hasZ"] else 0.0, flags["twoSurfZ"]]


def pack_pairs(pairs: list[tuple[int, int, int]]) -> list[float]:
    out: list[float] = []
    for r, c, img in pairs:
        out.extend([float(r), float(c), float(img)])
    return out


def pack_wake_col(w: dict) -> list[float]:
    out = [*w["wMid"]]
    for v in w["qRel"]:
        out.extend(v)
    out.extend([w["chord"], w["imgW"]])
    return out


def pack_wake_row_d2(r: dict) -> list[float]:
    return [*r["pt"], *r["d0"], *r["d1"]]


def pack_wake_col_d2(w: dict) -> list[float]:
    out = [*w["wMid"], *w["wMidD0"], *w["wMidD1"]]
    for k in ("qRel", "qRelD0", "qRelD1"):
        for v in w[k]:
            out.extend(v)
    out.extend([w["chord"], w["chordD0"], w["chordD1"], w["imgW"], w["imgWD0"], w["imgWD1"]])
    return out


def max_scaled_err(a: list[float], b: list[float]) -> tuple[float, float]:
    max_abs = 0.0
    max_rel = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        if d > max_abs:
            max_abs = d
        rel = d / max(1.0, abs(y))
        if rel > max_rel:
            max_rel = rel
    return max_abs, max_rel


def vec_l2_and_inf(a, b) -> tuple[float, float]:
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(y * y for y in b)
    max_abs = max(abs(x - y) for x, y in zip(a, b))
    max_ref = max(abs(y) for y in b)
    return math.sqrt(num / max(den, 1e-30)), max_abs / max(max_ref, 1e-30)


def diff_img_tangent(pt_d, cent_d, is_y: bool, is_z: bool):
    return (
        pt_d[0] - cent_d[0],
        (pt_d[1] + cent_d[1]) if is_y else (pt_d[1] - cent_d[1]),
        (pt_d[2] + cent_d[2]) if is_z else (pt_d[2] - cent_d[2]),
    )


def d2_mul(a: tuple[float, float, float], w: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] * w[0], a[0] * w[1] + a[1] * w[0], a[0] * w[2] + a[2] * w[0])


def d2_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


# =============================================================================
# 1 & 2. Stage-1 Froude Body & Wake Derivative Regression
# =============================================================================

def build_random_body_suite(seed: int = 707):
    rng = random.Random(seed)
    panels = [
        make_panel_from_quad(0, [(0.8, 0.18, -0.35), (1.25, 0.18, -0.36), (1.25, 0.44, -0.14), (0.8, 0.44, -0.15)], -0.68, rng),
        make_panel_from_quad(1, [(2.10, 0.05, -0.12), (2.42, 0.06, -0.13), (2.40, 0.22, -0.03), (2.08, 0.21, -0.02)], 0.55, rng),
        make_panel_from_quad(2, [(4.80, 0.32, -0.52), (4.87, 0.32, -0.52), (4.87, 0.56, -0.514), (4.80, 0.56, -0.514)], -0.84, rng),
        make_panel_from_quad(3, [(3.20, 0.70, -0.60), (3.55, 0.72, -0.55), (3.52, 0.96, -0.38), (3.17, 0.94, -0.43)], -0.42, rng),
        make_panel_from_quad(4, [(-1.40, 0.12, -0.25), (-1.10, 0.14, -0.28), (-1.08, 0.30, -0.08), (-1.38, 0.28, -0.05)], 0.72, rng),
        make_panel_from_quad(5, [(6.10, 0.45, -0.90), (6.40, 0.45, -0.88), (6.40, 0.68, -0.75), (6.10, 0.68, -0.77)], -0.31, rng),
    ]

    def mk_row(pt, self_id: int):
        return {
            "pt": pt,
            "d0": tuple(rng.uniform(-0.5, 0.5) for _ in range(3)),
            "d1": tuple(rng.uniform(-0.5, 0.5) for _ in range(3)),
            "selfId": self_id,
        }

    rows = []
    # 6 self-panels
    for p in panels:
        rows.append(mk_row(p["cent"], p["panelId"]))
    # 6 ultra-near thin-foil opposite-side offsets (0.002 .. 0.015 m)
    for p in panels:
        off = rng.uniform(0.002, 0.015) * (1.0 if rng.random() < 0.5 else -1.0)
        rows.append(mk_row(v3_add(p["cent"], v3_scale(p["norm"], off)), -1))
    # 6 near-field (rho in 0.8..3.5)
    for p in panels:
        u = tuple(rng.uniform(-1, 1) for _ in range(3))
        un = math.sqrt(sum(c * c for c in u))
        rho = rng.uniform(0.8, 3.5)
        rows.append(mk_row(v3_add(p["cent"], v3_scale(u, rho * p["diag"] / un)), -1))
    # 6 smooth-blend (rho in 4.7..6.2 — active smooth5 derivative!)
    for p in panels:
        u = tuple(rng.uniform(-1, 1) for _ in range(3))
        un = math.sqrt(sum(c * c for c in u))
        rho = rng.uniform(4.7, 6.2)
        rows.append(mk_row(v3_add(p["cent"], v3_scale(u, rho * p["diag"] / un)), -1))
    # 6 just outside far cutoff (rho in 6.8..9.0)
    for p in panels:
        u = tuple(rng.uniform(-1, 1) for _ in range(3))
        un = math.sqrt(sum(c * c for c in u))
        rho = rng.uniform(6.8, 9.0)
        rows.append(mk_row(v3_add(p["cent"], v3_scale(u, rho * p["diag"] / un)), -1))
    # 6 near y=0 symmetry plane (exercises y-image near-field)
    for p in panels:
        rows.append(mk_row((p["cent"][0] + rng.uniform(-0.1, 0.1), rng.uniform(0.02, 0.08), p["cent"][2] + rng.uniform(-0.08, 0.08)), -1))
    # 6 near free surface z ~ 0.07 (exercises z-image near-field + imgW tangents)
    for p in panels:
        rows.append(mk_row((p["cent"][0] + rng.uniform(-0.1, 0.1), p["cent"][1] + rng.uniform(-0.08, 0.08), rng.uniform(-0.06, -0.01)), -1))
    # 6 random far-field points
    for _ in range(6):
        rows.append(mk_row((rng.uniform(-6.0, 12.0), rng.uniform(0.2, 5.0), rng.uniform(-4.0, -0.1)), -1))

    assert len(rows) == 48 and len(panels) == 6
    return rows, panels


def build_random_wake_suite(seed: int = 808):
    rng = random.Random(seed)
    wakes = [
        make_wake_strip((2.10, 0.35, -0.32), 0.11, 0.015, 200.0, 0.26, -0.85, False, rng),
        make_wake_strip((2.40, 0.15, -0.14), 0.09, 0.022, 180.0, 0.0, 0.58, True, rng),
        make_wake_strip((1.50, 0.55, -0.50), 0.14, -0.010, 220.0, 0.34, -0.40, False, rng),
        make_wake_strip((3.20, 0.08, -0.08), 0.08, 0.012, 150.0, 0.22, 0.72, True, rng),
        make_wake_strip((0.80, 0.25, -0.25), 0.12, 0.020, 250.0, 0.0, -0.62, False, rng),
        make_wake_strip((4.00, 0.42, -0.42), 0.10, -0.018, 190.0, 0.30, 0.35, True, rng),
    ]

    def mk_row(pt):
        return {
            "pt": pt,
            "d0": tuple(rng.uniform(-0.4, 0.4) for _ in range(3)),
            "d1": tuple(rng.uniform(-0.4, 0.4) for _ in range(3)),
        }

    rows = []
    for w in wakes:
        c_ref = w["chord"] if w["chord"] > 0.0 else 0.22
        rows.append(mk_row((w["wMid"][0] - rng.uniform(0.3, 1.0), w["wMid"][1] + rng.uniform(-0.2, 0.2), w["wMid"][2] + rng.uniform(-0.15, 0.15))))
        rows.append(mk_row((w["wMid"][0] + rng.uniform(1.1, 2.2) * c_ref, w["wMid"][1] + rng.uniform(-0.15, 0.15), w["wMid"][2] + rng.uniform(-0.12, 0.12))))
        rows.append(mk_row((w["wMid"][0] + rng.uniform(3.2, 7.0) * c_ref, w["wMid"][1] + rng.uniform(-0.15, 0.15), w["wMid"][2] + rng.uniform(-0.12, 0.12))))
        rows.append(mk_row((w["wMid"][0] + rng.uniform(0.2, 3.0) * c_ref, rng.uniform(0.02, 0.09), rng.uniform(-0.10, -0.02))))

    assert len(rows) == 24 and len(wakes) == 6
    return rows, wakes


def eval_f8_4img_grad_dot(f8_exe: str, row: dict, pan: dict, flags: dict, tmp_dir: str):
    """Sums `@grad` f8_quad_1img_jac from `lam_froude/froude.lay` across enabled mirror images."""
    b_tot = (0.0, 0.0, 0.0)
    c_tot = (0.0, 0.0, 0.0)
    w_d2 = (pan["imgW"], pan["imgWD0"], pan["imgWD1"])
    for img in enabled_images(flags):
        is_y = img in (1, 3)
        is_z = img in (2, 3)
        is_self = (img == 0) and (row["selfId"] == pan["panelId"])
        d = diff_img_f64(row["pt"], pan["cent"], flags["twoSurfZ"], is_y, is_z)
        q_img = reflect_quad_img(pan["qRel"], is_y, is_z)
        n_img = reflect_v3_img(pan["norm"], is_y, is_z)
        # Input: pt(3) + PanelGeom(quad(12) + cent(3) + norm(3) + areaDiag(2)) + active(1) = 24
        in_vals = [
            *d,
            *[c for p in q_img for c in p],
            0.0, 0.0, 0.0,
            *n_img,
            pan["area"],
            pan["diag"],
            0.0 if is_self else 1.0,
        ]
        # Output: Complex(2) + 2 * (Vec3(3) + PanelGeom(20)) = 2 + 46 = 48
        out = run_bin(f8_exe, in_vals, 48, [], tmp_dir, "f8")
        gb = out[2:25]
        gc = out[25:48]

        def dot_img(g, which: int) -> float:
            dd = diff_img_tangent(row[f"d{which}"], pan[f"centD{which}"], is_y, is_z)
            qd = reflect_quad_img(pan[f"qRelD{which}"], is_y, is_z)
            nd = reflect_v3_img(pan[f"normD{which}"], is_y, is_z)
            tang = [
                *dd,
                *[c for p in qd for c in p],
                0.0, 0.0, 0.0,
                *nd,
                pan[f"areaD{which}"],
                pan[f"diagD{which}"],
            ]
            return sum(x * y for x, y in zip(g, tang))

        b_img = (out[0], dot_img(gb, 0), dot_img(gb, 1))
        c_img = (out[1], dot_img(gc, 0), dot_img(gc, 1))
        if is_z:
            b_img = d2_mul(b_img, w_d2)
            c_img = d2_mul(c_img, w_d2)
        b_tot = d2_add(b_tot, b_img)
        c_tot = d2_add(c_tot, c_img)
    return (b_tot, c_tot)


def eval_f9_4img_grad_dot(f9_exe: str, row: dict, wk: dict, flags: dict, tmp_dir: str):
    """Sums `@grad` f9_wake_1img_jac from `lam_froude/froude.lay` across enabled mirror images."""
    tot = (0.0, 0.0, 0.0)
    w_d2 = (wk["imgW"], wk["imgWD0"], wk["imgWD1"])
    for img in enabled_images(flags):
        is_y = img in (1, 3)
        is_z = img in (2, 3)
        d = diff_img_f64(row["pt"], wk["wMid"], flags["twoSurfZ"], is_y, is_z)
        q_img = reflect_quad_img(wk["qRel"], is_y, is_z)
        # Input: pt(3) + WakeStrip(quad(12) + chord(1)) = 16
        in_vals = [*d, *[c for p in q_img for c in p], wk["chord"]]
        # Output: F32(1) + Vec3(3) + WakeStrip(13) = 17
        out = run_bin(f9_exe, in_vals, 17, [], tmp_dir, "f9")
        g = out[1:17]

        def dot_img(which: int) -> float:
            dd = diff_img_tangent(row[f"d{which}"], wk[f"wMidD{which}"], is_y, is_z)
            qd = reflect_quad_img(wk[f"qRelD{which}"], is_y, is_z)
            tang = [*dd, *[c for p in qd for c in p], wk[f"chordD{which}"]]
            return sum(x * y for x, y in zip(g, tang))

        cur = (out[0], dot_img(0), dot_img(1))
        if is_z:
            cur = d2_mul(cur, w_d2)
        tot = d2_add(tot, cur)
    return tot


def verify_froude_stage1(lam_bin: str, backends: list[str], build_root: str, compile_only: bool, rebuild: bool) -> None:
    print("=== Suite 1 & 2: Stage-1 Froude BEM Derivatives & Near-Pair Contract ===")
    s1_lay = os.path.join(ROOT, "lam_froude", "froude_stage1.lay")
    s1_lam = os.path.join(ROOT, "lam_froude", "froude_stage1.lam")
    ref_lay = os.path.join(ROOT, "lam_froude", "froude.lay")
    ref_lam = os.path.join(ROOT, "lam_froude", "froude.lam")
    std_panels = os.path.join(ROOT, "stdlib", "panels.lam")
    want_metal = "metal" in backends

    dirs = {}
    for name, lay, dims, watch in [
        ("bodyPrimalFar4Img", s1_lay, "M=48,N=6", [s1_lay, s1_lam, std_panels]),
        ("bodyPrimalNearPairs", s1_lay, "M=48,N=6,K=64", [s1_lay, s1_lam, std_panels]),
        ("bodyDual3Far4Img", s1_lay, "M=48,N=6", [s1_lay, s1_lam, std_panels]),
        ("bodyDual3NearPairs", s1_lay, "M=48,N=6,K=64", [s1_lay, s1_lam, std_panels]),
        ("wakePrimal4Img", s1_lay, "M=24,W=6", [s1_lay, s1_lam, std_panels]),
        ("wakeDual3_4Img", s1_lay, "M=24,W=6", [s1_lay, s1_lam, std_panels]),
        ("f8_quad_1img_jac", ref_lay, "", [ref_lay, ref_lam, std_panels]),
        ("f9_wake_1img_jac", ref_lay, "", [ref_lay, ref_lam, std_panels]),
    ]:
        d = os.path.join(build_root, name)
        need_m = want_metal and (lay == s1_lay)
        dirs[name] = ensure_compiled(lam_bin, lay, name, d, dims, need_m, watch, rebuild)

    if compile_only:
        print("  [OK] Compiled/cached all Stage-1 Froude & @grad reference runners.")
        return

    body_rows, body_panels = build_random_body_suite()
    wake_rows, wake_cols = build_random_wake_suite()
    M_b, N_b = len(body_rows), len(body_panels)
    M_w, W_w = len(wake_rows), len(wake_cols)

    flag_configs = [
        {"ySym": True, "hasZ": True, "twoSurfZ": 0.14},
        {"ySym": True, "hasZ": False, "twoSurfZ": 0.0},
        {"ySym": False, "hasZ": True, "twoSurfZ": -0.26},
        {"ySym": False, "hasZ": False, "twoSurfZ": 0.0},
    ]

    with tempfile.TemporaryDirectory(prefix="stage1_verify_io_") as io_dir:
        # ---- Negative invariant tests on validate_near_pairs ----
        fl0 = flag_configs[0]
        exact_pairs0 = build_near_pairs(body_rows, body_panels, fl0)
        validate_near_pairs(exact_pairs0, body_rows, body_panels, fl0)
        for bad_name, bad_pairs, fl_check in [
            ("missing pair", exact_pairs0[1:], fl0),
            ("duplicate pair", exact_pairs0 + [exact_pairs0[0]], fl0),
            ("disabled ySym image", build_near_pairs(body_rows, body_panels, flag_configs[2]) + [(0, 0, 1)], flag_configs[2]),
            ("disabled hasZ image", build_near_pairs(body_rows, body_panels, flag_configs[1]) + [(0, 0, 2)], flag_configs[1]),
            ("out-of-range img", exact_pairs0 + [(0, 0, 4)], fl0),
            ("out-of-range row", exact_pairs0 + [(M_b, 0, 0)], fl0),
        ]:
            try:
                validate_near_pairs(bad_pairs, body_rows, body_panels, fl_check)
            except ValueError:
                pass
            else:
                raise AssertionError(f"validate_near_pairs failed to catch: {bad_name}")
        print("  [PASS] NearPairIdx validator rejects all 6 contract violations (missing, duplicate, disabled img, OOB)")

        # ---- Precompute 64-bit central FD & @grad f8 references for Body ----
        body_fd_ref = {}
        body_grad_ref = {}
        f8_exe = os.path.join(dirs["f8_quad_1img_jac"], "bench_c")
        for fi, fl in enumerate(flag_configs):
            fd_mat = []
            for r in body_rows:
                for p in body_panels:
                    def eval_mono(eps: float, which: int, _r=r, _p=p, _fl=fl):
                        rr = perturb_body_row(_r, eps, which) if eps != 0.0 else _r
                        pp = perturb_body_panel(_p, eps, which) if eps != 0.0 else _p
                        return body_4img_monolithic(rr, pp, _fl)
                    fd_mat.append(central_fd_dual2_pair(eval_mono))
            body_fd_ref[fi] = fd_mat

            g_samples = []
            for r_i in range(0, M_b, 2):
                c_i = (r_i // 2) % N_b
                g_samples.append((r_i, c_i, eval_f8_4img_grad_dot(f8_exe, body_rows[r_i], body_panels[c_i], fl, io_dir)))
            body_grad_ref[fi] = g_samples

        for bk in backends:
            exe_name = "bench_c" if bk == "c" else "bench_metal"
            tol_primal = 1e-12 if bk == "c" else 2e-5
            tol_fd = 1e-7 if bk == "c" else 5e-5
            tol_grad = 1e-11 if bk == "c" else 5e-5

            worst_p_rel = 0.0
            worst_fd_rel = 0.0
            worst_grad_rel = 0.0
            worst_superset_diff = 0.0

            for fi, fl in enumerate(flag_configs):
                pairs = build_near_pairs(body_rows, body_panels, fl, outer_cutoff_sq=FAR_CUTOFF_SQ)
                sup_pairs = build_near_pairs(body_rows, body_panels, fl, outer_cutoff_sq=45.0)
                validate_near_pairs(pairs, body_rows, body_panels, fl)
                validate_near_pairs(sup_pairs, body_rows, body_panels, fl)

                in_pf = [x for r in body_rows for x in pack_body_row(r)] + [x for p in body_panels for x in pack_body_pan(p)] + pack_flags(fl)
                out_pf = run_bin(os.path.join(dirs["bodyPrimalFar4Img"], exe_name), in_pf, M_b * N_b * 2, [f"M={M_b}", f"N={N_b}"], io_dir, f"pf_{bk}_{fi}")

                in_pn = [x for r in body_rows for x in pack_body_row(r)] + [x for p in body_panels for x in pack_body_pan(p)] + pack_pairs(pairs) + [fl["twoSurfZ"]]
                out_pn = run_bin(os.path.join(dirs["bodyPrimalNearPairs"], exe_name), in_pn, len(pairs) * 2, [f"M={M_b}", f"N={N_b}", f"K={len(pairs)}"], io_dir, f"pn_{bk}_{fi}")

                in_pn_sup = [x for r in body_rows for x in pack_body_row(r)] + [x for p in body_panels for x in pack_body_pan(p)] + pack_pairs(sup_pairs) + [fl["twoSurfZ"]]
                out_pn_sup = run_bin(os.path.join(dirs["bodyPrimalNearPairs"], exe_name), in_pn_sup, len(sup_pairs) * 2, [f"M={M_b}", f"N={N_b}", f"K={len(sup_pairs)}"], io_dir, f"pns_{bk}_{fi}")

                primal_tot = list(out_pf)
                for k, (r_i, c_i, _) in enumerate(pairs):
                    primal_tot[(r_i * N_b + c_i) * 2 + 0] += out_pn[k * 2 + 0]
                    primal_tot[(r_i * N_b + c_i) * 2 + 1] += out_pn[k * 2 + 1]
                primal_sup = list(out_pf)
                for k, (r_i, c_i, _) in enumerate(sup_pairs):
                    primal_sup[(r_i * N_b + c_i) * 2 + 0] += out_pn_sup[k * 2 + 0]
                    primal_sup[(r_i * N_b + c_i) * 2 + 1] += out_pn_sup[k * 2 + 1]
                sup_abs, _ = max_scaled_err(primal_tot, primal_sup)
                worst_superset_diff = max(worst_superset_diff, sup_abs)
                _check(sup_abs == 0.0, f"Conservative superset near-pair list not bit-identical on {bk}: diff={sup_abs}")

                primal_ref = [v for dp in body_fd_ref[fi] for v in (dp[0][0], dp[1][0])]
                _, p_rel = max_scaled_err(primal_tot, primal_ref)
                worst_p_rel = max(worst_p_rel, p_rel)
                _check(p_rel <= tol_primal, f"Body primal Far+Near error {p_rel:.2e} > {tol_primal:.2e} ({bk}, flags={fl})")

                in_df = [x for r in body_rows for x in pack_body_row_d2(r)] + [x for p in body_panels for x in pack_body_pan_d2(p)] + pack_flags(fl)
                out_df = run_bin(os.path.join(dirs["bodyDual3Far4Img"], exe_name), in_df, M_b * N_b * 6, [f"M={M_b}", f"N={N_b}"], io_dir, f"df_{bk}_{fi}")

                in_dn = [x for r in body_rows for x in pack_body_row_d2(r)] + [x for p in body_panels for x in pack_body_pan_d2(p)] + pack_pairs(pairs) + [fl["twoSurfZ"]]
                out_dn = run_bin(os.path.join(dirs["bodyDual3NearPairs"], exe_name), in_dn, len(pairs) * 6, [f"M={M_b}", f"N={N_b}", f"K={len(pairs)}"], io_dir, f"dn_{bk}_{fi}")

                d2_tot = list(out_df)
                for k, (r_i, c_i, _) in enumerate(pairs):
                    base = (r_i * N_b + c_i) * 6
                    for j in range(6):
                        d2_tot[base + j] += out_dn[k * 6 + j]

                fd_flat = [v for dp in body_fd_ref[fi] for v in (*dp[0], *dp[1])]
                _, fd_rel = max_scaled_err(d2_tot, fd_flat)
                worst_fd_rel = max(worst_fd_rel, fd_rel)
                _check(fd_rel <= tol_fd, f"Body Dual2 vs central FD error {fd_rel:.2e} > {tol_fd:.2e} ({bk}, flags={fl})")

                for r_i, c_i, g_ref in body_grad_ref[fi]:
                    base = (r_i * N_b + c_i) * 6
                    got = d2_tot[base : base + 6]
                    exp = [*g_ref[0], *g_ref[1]]
                    _, g_rel = max_scaled_err(got, exp)
                    worst_grad_rel = max(worst_grad_rel, g_rel)
                    _check(g_rel <= tol_grad, f"Body Dual2 vs @grad f8 error {g_rel:.2e} > {tol_grad:.2e} ({bk}, ({r_i},{c_i}))")

            print(
                f"  [PASS] Body 48x6x4 [{bk:5s}]: primal_err={worst_p_rel:.2e} | "
                f"Dual2_vs_FD={worst_fd_rel:.2e} | Dual2_vs_@grad={worst_grad_rel:.2e} | "
                f"superset_diff={worst_superset_diff:.1e}"
            )

        # ---- Wake 4-Image Primal & Dual2 across all 4 flag configs ----
        wake_fd_ref = {}
        wake_grad_ref = {}
        f9_exe = os.path.join(dirs["f9_wake_1img_jac"], "bench_c")
        for fi, fl in enumerate(flag_configs):
            w_fd = []
            for r in wake_rows:
                for w in wake_cols:
                    def eval_w(eps: float, which: int, _r=r, _w=w, _fl=fl):
                        pt = perturb_wake_row(_r, eps, which) if eps != 0.0 else _r["pt"]
                        wk = perturb_wake_col(_w, eps, which) if eps != 0.0 else _w
                        return wake_4img(pt, wk, _fl)
                    w_fd.append(central_fd_dual2_scalar(eval_w))
            wake_fd_ref[fi] = w_fd

            g_samples = []
            for r_i in range(M_w):
                c_i = r_i % W_w
                g_samples.append((r_i, c_i, eval_f9_4img_grad_dot(f9_exe, wake_rows[r_i], wake_cols[c_i], fl, io_dir)))
            wake_grad_ref[fi] = g_samples

        for bk in backends:
            exe_name = "bench_c" if bk == "c" else "bench_metal"
            tol_primal = 1e-12 if bk == "c" else 2e-5
            tol_fd = 1e-7 if bk == "c" else 5e-5
            tol_grad = 1e-11 if bk == "c" else 5e-5

            worst_p_rel = 0.0
            worst_fd_rel = 0.0
            worst_grad_rel = 0.0

            for fi, fl in enumerate(flag_configs):
                in_wp = [c for r in wake_rows for c in r["pt"]] + [x for w in wake_cols for x in pack_wake_col(w)] + pack_flags(fl)
                out_wp = run_bin(os.path.join(dirs["wakePrimal4Img"], exe_name), in_wp, M_w * W_w, [f"M={M_w}", f"W={W_w}"], io_dir, f"wp_{bk}_{fi}")
                wp_ref = [x[0] for x in wake_fd_ref[fi]]
                _, p_rel = max_scaled_err(list(out_wp), wp_ref)
                worst_p_rel = max(worst_p_rel, p_rel)
                _check(p_rel <= tol_primal, f"Wake primal error {p_rel:.2e} > {tol_primal:.2e} ({bk}, flags={fl})")

                in_wd = [x for r in wake_rows for x in pack_wake_row_d2(r)] + [x for w in wake_cols for x in pack_wake_col_d2(w)] + pack_flags(fl)
                out_wd = run_bin(os.path.join(dirs["wakeDual3_4Img"], exe_name), in_wd, M_w * W_w * 3, [f"M={M_w}", f"W={W_w}"], io_dir, f"wd_{bk}_{fi}")
                wd_ref = [v for t in wake_fd_ref[fi] for v in t]
                _, fd_rel = max_scaled_err(list(out_wd), wd_ref)
                worst_fd_rel = max(worst_fd_rel, fd_rel)
                _check(fd_rel <= tol_fd, f"Wake Dual2 vs central FD error {fd_rel:.2e} > {tol_fd:.2e} ({bk}, flags={fl})")

                for r_i, c_i, g_ref in wake_grad_ref[fi]:
                    base = (r_i * W_w + c_i) * 3
                    got = list(out_wd[base : base + 3])
                    _, g_rel = max_scaled_err(got, list(g_ref))
                    worst_grad_rel = max(worst_grad_rel, g_rel)
                    _check(g_rel <= tol_grad, f"Wake Dual2 vs @grad f9 error {g_rel:.2e} > {tol_grad:.2e} ({bk}, ({r_i},{c_i}))")

            print(
                f"  [PASS] Wake 24x6x4 [{bk:5s}]: primal_err={worst_p_rel:.2e} | "
                f"Dual2_vs_FD={worst_fd_rel:.2e} | Dual2_vs_@grad={worst_grad_rel:.2e}"
            )


# =============================================================================
# 4. Full-Scale P=806, W=19, M=128 Kochin F32 Primal & VJP Accuracy
# =============================================================================

def build_kochin_806_mesh(P: int = 806, W: int = 19, x_off: float = 0.0):
    L, B, T = 6.0, 0.7, 0.35
    nx, nz = 38, 16  # 608 hull panels
    quads, coeffs = [], []

    def hull_pt(ix, iz):
        u, v = ix / nx, iz / nz
        x = (u - 0.5) * L + x_off
        z = -T * (1.0 - v)
        y = max(0.0, 0.5 * B * (1.0 - (2.0 * u - 1.0) ** 2 * 0.85) * (1.0 - (1.0 - v) ** 2))
        return [x, y, z]

    idx = 0
    for ix in range(nx):
        for iz in range(nz):
            q = [hull_pt(ix, iz), hull_pt(ix + 1, iz), hull_pt(ix + 1, iz + 1), hull_pt(ix, iz + 1)]
            is_tr = 1.0 if ix == 0 else 0.0
            s_nx = -3.5 + 0.4 * math.sin(idx * 1.37)
            s_c = 0.15 * math.cos(idx * 0.73)
            mu = 0.8 * math.sin(PI * (ix + 0.5) / nx) + 0.1 * math.sin(idx * 2.11)
            c, _ = panel_prep_py(q, ((s_nx, s_c), (mu, is_tr)), GL9, 0.0)
            quads.append(q)
            coeffs.append(c)
            idx += 1

    # 18 x 11 = 198 submerged hydrofoil panels -> total P = 806
    n_span, n_chord = 18, 11
    foil_x0, foil_c, foil_b, foil_z = -0.3 + x_off, 0.28, 1.4, -0.65
    for ispan in range(n_span):
        for ich in range(n_chord):
            y0, y1 = (ispan / n_span) * 0.5 * foil_b, ((ispan + 1) / n_span) * 0.5 * foil_b
            x0, x1 = foil_x0 + (ich / n_chord) * foil_c, foil_x0 + ((ich + 1) / n_chord) * foil_c
            z0 = foil_z + 0.015 * math.sin(PI * ich / n_chord)
            z1 = foil_z + 0.015 * math.sin(PI * (ich + 1) / n_chord)
            q = [[x0, y0, z0], [x1, y0, z1], [x1, y1, z1], [x0, y1, z0]]
            s_nx = -2.0 + 0.3 * math.sin(idx * 1.13)
            s_c = 0.2 * math.cos(idx * 0.91)
            mu = 1.2 * (1.0 - (ispan / n_span) ** 2) + 0.05 * math.cos(idx * 1.7)
            c, _ = panel_prep_py(q, ((s_nx, s_c), (mu, 0.0)), GL9, 0.0)
            quads.append(q)
            coeffs.append(c)
            idx += 1

    wakes = []
    for iw in range(W):
        y0, y1 = (iw / W) * 0.5 * foil_b, ((iw + 1) / W) * 0.5 * foil_b
        gamma = 0.45 * math.sqrt(max(1.0 - ((iw + 0.5) / W) ** 2, 0.01))
        wakes.append(([foil_x0 + foil_c, y0, foil_z], [foil_x0 + foil_c, y1, foil_z], [0.0, gamma]))
    assert len(quads) == P
    return quads, coeffs, wakes


def make_sigma_weights(M: int = 128, sig_max: float = 8.0):
    out = []
    for i in range(M):
        t0, t1 = i / M, (i + 1) / M
        tm = 0.5 * (t0 + t1)
        out.append((sig_max * (tm ** 1.6), sig_max * (t1 ** 1.6) - sig_max * (t0 ** 1.6)))
    return out


def eval_kochin_py_f64(quads, coeffs, wakes, vel, rho, grav, tr_w, hollow_len, y_sym, sig_w) -> float:
    nu = grav / (vel * vel)
    snu = math.sqrt(nu)
    pref = rho * (grav * grav) / (PI * (vel ** 4) * snu)
    panels = [(c, panel_prep_py(q, ((0.0, 0.0), (0.0, 0.0)), GL9, 0.0)[1]) for q, c in zip(quads, coeffs)]
    rw = 0.0
    for sig, w in sig_w:
        m_ctx, lam, stan = mode_ctx_py(nu, tr_w, hollow_len, sig)
        (kx, ky, kap), _ = m_ctx
        bpr = bpi = bmr = bmi = 0.0
        for bp in panels:
            (dpr, dpi), (dmr, dmi) = panel_mode_py(bp, m_ctx)
            bpr += dpr; bpi += dpi; bmr += dmr; bmi += dmi
        zcut = DEPTH_CUTOFF / max(kap, 1e-18)
        for pa, pb, (gny, gnz) in wakes:
            if max(pa[2], pb[2]) <= zcut:
                continue
            tz, typ = lam * gnz, stan * gny
            epr, epi = segment_phase_py(pa, pb, kx, ky, kap, 1.0)
            emr, emi = segment_phase_py(pa, pb, kx, ky, kap, -1.0)
            bpr += typ * epr - tz * epi
            bpi += typ * epi + tz * epr
            bmr += -typ * emr - tz * emi
            bmi += -typ * emi + tz * emr
        plw = pref * lam * w
        if y_sym:
            sr, si = bpr + bmr, bpi + bmi
            rw += plw * (sr * sr + si * si)
        else:
            rw += 0.5 * plw * (bpr * bpr + bpi * bpi + bmr * bmr + bmi * bmi)
    return rw


def pack_kochin_inputs(quads, coeffs, wakes, vel, rho, grav, tr_w, hollow_len, y_sym, sig_w, include_dout: bool) -> list[float]:
    vals: list[float] = []
    for q in quads:
        for p in q:
            vals.extend(p)
    for c in coeffs:
        vals.extend(c)
    for gp in GL9:
        vals.extend(gp)
    vals.append(0.0)
    for pa, pb, gnynz in wakes:
        vals.extend(pa)
        vals.extend(pb)
        vals.extend(gnynz)
    vals.extend([vel, rho, grav, tr_w, hollow_len, 1.0 if y_sym else 0.0])
    for s, w in sig_w:
        vals.extend([s, w])
    if include_dout:
        vals.append(1.0)
    return vals


def verify_kochin_f32_scale(lam_bin: str, backends: list[str], build_root: str, compile_only: bool, rebuild: bool) -> None:
    print("\n=== Suite 3: Full-Scale kochinCoeffsRwF32 Accuracy (P=806, W=19, M=128) ===")
    P, W, M = 806, 19, 128
    lay_path = os.path.join(ROOT, "lam_ad", "kochin_ad.lay")
    watch = [
        lay_path,
        os.path.join(ROOT, "lam_kochin", "kochin_core.lay"),
        os.path.join(ROOT, "lam_kochin", "kochin_core.lam"),
        os.path.join(ROOT, "stdlib", "waves.lam"),
    ]
    want_metal = "metal" in backends
    p_dir = ensure_compiled(lam_bin, lay_path, "kochinCoeffsRwF32", os.path.join(build_root, "kochinCoeffsRwF32"), f"P={P},W={W},M={M}", want_metal, watch, rebuild)
    v_dir = ensure_compiled(lam_bin, lay_path, "kochinCoeffsRwF32.vjp", os.path.join(build_root, "kochinCoeffsRwF32_vjp"), f"P={P},W={W},M={M}", want_metal, watch, rebuild)

    if compile_only:
        print("  [OK] Compiled/cached Kochin F32 primal & VJP runners.")
        return

    sig_w = make_sigma_weights(M=M, sig_max=8.0)
    cases = [
        ("Fn=0.20 (slow, high kx)", 1.53, True, 0.0, 2e-5, 5e-5),
        ("Fn=0.25 (slow, high kx)", 1.92, True, 0.0, 2e-5, 5e-5),
        ("Fn=0.45 (hump, ySym=T)", 3.45, True, 0.0, 2e-5, 5e-5),
        ("Fn=0.85 (fast foiling)", 6.52, True, 0.0, 2e-5, 5e-5),
        ("Fn=0.45 (ySym=F)", 3.45, False, 0.0, 2e-5, 5e-5),
        ("Fn=0.25 (x shifted +20m)", 1.92, True, 20.0, 2e-5, 2e-4),
    ]
    vjp_out_len = P * 12 + P * 5 + 28 + W * 8 + 5 + M * 2

    with tempfile.TemporaryDirectory(prefix="kochin_scale_io_") as io_dir:
        o0 = 0
        o1 = P * 12
        o2 = o1 + P * 5
        o3 = o2 + 28
        o4 = o3 + W * 8
        o5 = o4 + 5
        p_c_exe = os.path.join(p_dir, "bench_c")
        v_c_exe = os.path.join(v_dir, "bench_c")

        def check_c_vjp_directional_fd(ci: int, in_p: list[float], g_c: array.array) -> tuple[float, float, float, float]:
            """Verify all 4 differentiable VJP blocks against independent central directional FD."""
            _check(all(math.isfinite(x) for x in g_c), f"Non-finite entry in C99 VJP (case {ci})")
            # Note: in_p has ySym bool at index o4 + 5, whereas g_c omits the non-differentiable bool (5 floats at [o4:o5]).
            blocks = [
                ("quads", o0, o1, o0, o1, 1e-6),
                ("coeffs", o1, o2, o1, o2, 1e-6),
                ("wakes", o3, o4, o3, o4, 1e-6),
                ("waveParams", o4, o5, o4, o5, 1e-6),
            ]
            errs: list[float] = []
            for bi, (bname, in_lo, in_hi, g_lo, g_hi, h_fd) in enumerate(blocks):
                n = in_hi - in_lo
                rng = random.Random(1000 + ci * 17 + bi)
                d = [rng.uniform(-1.0, 1.0) for _ in range(n)]
                # Keep wake z perturbation small enough not to cross depth cutoff, and scale by input magnitude
                if bname == "coeffs":
                    # Do not perturb discrete trMask (every 5th element, index 4 mod 5)
                    for k in range(4, n, 5):
                        d[k] = 0.0
                d_norm = math.sqrt(sum(v * v for v in d))
                d = [v / max(d_norm, 1e-30) for v in d]
                ad_dot = sum(g_c[g_lo + k] * d[k] for k in range(n))
                in_plus = list(in_p)
                in_minus = list(in_p)
                for k in range(n):
                    in_plus[in_lo + k] += h_fd * d[k]
                    in_minus[in_lo + k] -= h_fd * d[k]
                rw_p = run_bin(p_c_exe, in_plus, 1, [], io_dir, f"kfd_p_{ci}_{bi}")[0]
                rw_m = run_bin(p_c_exe, in_minus, 1, [], io_dir, f"kfd_m_{ci}_{bi}")[0]
                fd_dot = (rw_p - rw_m) / (2.0 * h_fd)
                rel = abs(ad_dot - fd_dot) / max(abs(fd_dot), 1e-12)
                _check(
                    rel <= 1e-5,
                    f"C99 VJP directional FD mismatch on case {ci} ({bname}): ad={ad_dot:.6e}, fd={fd_dot:.6e}, rel={rel:.2e} > 1e-5",
                )
                errs.append(rel)
            return errs[0], errs[1], errs[2], errs[3]

        for ci, (label, vel, y_sym, x_off, tol_rw, tol_grad) in enumerate(cases):
            quads, coeffs, wakes = build_kochin_806_mesh(P=P, W=W, x_off=x_off)
            in_p = pack_kochin_inputs(quads, coeffs, wakes, vel, 1025.0, 9.80665, 0.72, 0.85, y_sym, sig_w, False)
            in_v = pack_kochin_inputs(quads, coeffs, wakes, vel, 1025.0, 9.80665, 0.72, 0.85, y_sym, sig_w, True)

            rw_c = run_bin(p_c_exe, in_p, 1, [], io_dir, f"kp_c_{ci}")[0]
            g_c = run_bin(v_c_exe, in_v, vjp_out_len, [], io_dir, f"kv_c_{ci}")

            # Verify C99 primal against independent Python F64 oracle AND C99 VJP against directional central FD for EVERY case
            rw_py = eval_kochin_py_f64(quads, coeffs, wakes, vel, 1025.0, 9.80665, 0.72, 0.85, y_sym, sig_w)
            py_rel = abs(rw_c - rw_py) / max(abs(rw_py), 1e-12)
            _check(py_rel < 1e-12, f"[{label}] C99 vs Python F64 oracle mismatch: {py_rel:.2e}")
            fd_q, fd_c, fd_w, fd_wp = check_c_vjp_directional_fd(ci, in_p, g_c)

            if want_metal:
                rw_m = run_bin(os.path.join(p_dir, "bench_metal"), in_p, 1, [], io_dir, f"kp_m_{ci}")[0]
                g_m = run_bin(os.path.join(v_dir, "bench_metal"), in_v, vjp_out_len, [], io_dir, f"kv_m_{ci}")
                rw_rel = abs(rw_m - rw_c) / max(abs(rw_c), 1e-12)
                ql2, qmax = vec_l2_and_inf(g_m[o0:o1], g_c[o0:o1])
                cl2, cmax = vec_l2_and_inf(g_m[o1:o2], g_c[o1:o2])
                wl2, _ = vec_l2_and_inf(g_m[o3:o4], g_c[o3:o4])
                wpl2, _ = vec_l2_and_inf(g_m[o4:o5], g_c[o4:o5])

                _check(rw_rel <= tol_rw, f"[{label}] Rw_rel {rw_rel:.2e} > {tol_rw:.2e}")
                _check(ql2 <= tol_grad, f"[{label}] grad.quads L2 {ql2:.2e} > {tol_grad:.2e}")
                _check(cl2 <= tol_grad, f"[{label}] grad.coeffs L2 {cl2:.2e} > {tol_grad:.2e}")
                _check(wl2 <= max(tol_grad, 1e-4), f"[{label}] grad.wakes L2 {wl2:.2e} > 1e-4")
                _check(wpl2 <= tol_grad, f"[{label}] grad.waveParams L2 {wpl2:.2e} > {tol_grad:.2e}")

                print(
                    f"  [PASS] {label:25s} | Rw64={rw_c:9.2f} (vs py={py_rel:.1e}) | Rw_rel={rw_rel:.2e} | "
                    f"gQuads={ql2:.2e} (max/inf={qmax:.2e}) | gCoeffs={cl2:.2e} | gWakes={wl2:.2e}"
                )
            else:
                print(
                    f"  [PASS] {label:25s} | Rw64={rw_c:9.2f} (vs py={py_rel:.2e}) | "
                    f"C99 VJP vs FD: quads={fd_q:.2e}, coeffs={fd_c:.2e}, wakes={fd_w:.2e}, waveP={fd_wp:.2e}"
                )


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Stage-1 Froude BEM derivatives, near-pair contract, and P=806 Kochin F32 accuracy.")
    ap.add_argument("--backend", default="all", choices=["c", "metal", "all"], help="Backends to verify (default: all)")
    ap.add_argument("--skip-froude", action="store_true")
    ap.add_argument("--skip-kochin", action="store_true")
    ap.add_argument("--compile-only", action="store_true", help="Compile/cache runners without executing tests")
    ap.add_argument("--rebuild", action="store_true", help="Force recompilation of cached runners")
    ap.add_argument("--build-dir", default="/tmp/laminate_verify_stage1_g7", help="Reusable build directory for compiled runners")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    backends = ["c", "metal"] if args.backend == "all" else [args.backend]
    os.makedirs(args.build_dir, exist_ok=True)

    if not args.skip_froude:
        verify_froude_stage1(lam_bin, backends, args.build_dir, args.compile_only, args.rebuild)
    if not args.skip_kochin:
        verify_kochin_f32_scale(lam_bin, backends, args.build_dir, args.compile_only, args.rebuild)

    print("\nAll Stage-1 G7 regression checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
