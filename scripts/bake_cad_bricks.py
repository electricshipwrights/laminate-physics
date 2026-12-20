#!/usr/bin/env python3
"""
Bake two-level SDF bricks (format v2) of benchmark hulls whose CAD is published by third parties
and not redistributed in this repository (see `validation/README.md`). The CAD is downloaded to a
local cache, checked against a pinned SHA-256, tessellated with OpenCASCADE's DRAWEXE, resampled
into a fine half-breadth table and baked by the same offset-table baker as the reference bricks.

Hulls (body frame: -X bow, +Y starboard, +Z up, x = 0 at the FP, z = 0 at the design waterline, m):

  kcs        KRISO Container Ship, SVA hull IGES (T2015 / G2010 / SIMMAN 2014), scaled from full
             scale to T2015 Model 1 (Lpp = 7.2786 m, T = 0.3418 m, displacement 1.6490 m^3).
  jbc        Japan Bulk Carrier hull IGES (T2015, NMRI model, Lpp = 7.0 m, T = 0.4125 m),
             without the energy-saving duct, boss or rudder.
  dtmb5415   DTMB 5415 bare hull IGES (SIMMAN 2008: FORCE 2004 / IIHR 2005 / INSEAN 2005), at the
             INSEAN model scale it is drawn in (Lpp = 5.719 m, T = 0.248 m), with its sonar dome.

Each hull is a single-valued half-breadth `y = h(x, z)` (true of all three), so it is sampled by
casting +y rays from the centreplane at the nodes of a fine (x, z) grid and taking the outermost
hit. This is insensitive to the CAD's small gaps and overlapping patches (a ray that slips through a
gap leaves a hole, filled from its neighbours and reported). The sampled table then defines the
solid exactly as in `hull_sdf_baker.OffsetHull`; the deck edge, transom and stem are resolved to
the table spacing. Fidelity to the CAD is checked by the distance from every CAD mesh vertex to the
table surface.

Needs OpenCASCADE's DRAWEXE (`brew install opencascade`; or set DRAWEXE=/path/to/DRAWEXE).

Usage:
  python3 scripts/bake_cad_bricks.py                    # download (cached), bake and check all
  python3 scripts/bake_cad_bricks.py --only kcs --spacing-scale 2
  python3 scripts/bake_cad_bricks.py --check-only       # re-check existing bricks
  python3 scripts/bake_cad_bricks.py --cad FILE --only kcs   # use a file you downloaded yourself
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from hull_sdf_baker import OffsetHull, bake_two_level_brick, write_two_level_brick_laminate  # noqa: E402
from bake_reference_bricks import COARSE_FACTOR, check_brick  # noqa: E402

OUT_DIR = os.path.join(ROOT, "validation", "bricks")
CACHE_DIR = os.environ.get(
    "LAMINATE_CAD_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "laminate-physics", "cad"))

T2015 = "https://t2015.nmri.go.jp/file/Geometry_IGES_files"
SIMMAN = "http://www.simman2008.dk/Technical%20data/ships/Frigate%205415/ship%20data/Geometry"

# Transform from the CAD file's coordinates (after DRAWEXE, in the file's units) to the body frame:
#   x' = sx * (x - x_fp),  y' = s * y,  z' = s * (z - z_wl);   sx = +-s (-s when the bow is at +x).
# `z_base` (file units) is the baseline the table starts at; anything below it is dropped.
HULLS = {
    "kcs": {
        "url": f"{T2015}/kcs/KCS_hull_SVA.zip",
        "sha256": "b9e334853857b819bbddfd549f4599dde7cba57a9540893b873aaae56dc99a20",
        "member": "KCS_hull_SVA/KCS_hull_SVA.igs",
        "source": "KCS hull, SVA IGES (T2015 geometry page; same as G2010 and SIMMAN 2014), full scale in mm",
        "scale": 7.2786 / 230000.0, "bow_at_plus_x": True, "x_fp": 230000.0, "z_wl": 10800.0, "z_base": 0.0,
        "sew_tol": 2.0, "deflection": 3.0, "h": 0.010,
        "ref": {"lpp_m": 7.2786, "bwl_m": 1.0190, "draft_m": 0.3418, "volume_ref_m3": 1.6490,
                "cb": 0.6505, "ref_source": "T2015 KCS Model 1 particulars (scale 31.599)"},
    },
    "jbc": {
        "url": f"{T2015}/jbc/JBC_IGES.zip",
        "sha256": "e19800ee954f4960ef0ccb5bd764b45774b3200cb5c783fdaf17f6b1661f3f9c",
        "member": "jbc.igs",
        "source": "JBC hull without ESD, NMRI IGES (T2015 geometry page), model scale in mm, origin amidships",
        "scale": 1e-3, "bow_at_plus_x": True, "x_fp": 3500.0, "z_wl": 412.5, "z_base": 0.0,
        "sew_tol": 0.05, "deflection": 0.1, "h": 0.010,
        "ref": {"lpp_m": 7.0, "bwl_m": 1.125, "draft_m": 0.4125, "volume_ref_m3": 178369.9 / 40.0 ** 3,
                "cb": 0.8580, "ref_source": "T2015 JBC full-scale particulars (Lpp 280 m) at scale 40"},
    },
    "dtmb5415": {
        "url": f"{SIMMAN}/hull%20(FORCE%202004,%20IIHR%202005,%20INSEAN%202005)/"
               "5415%20hull%20(FORCE%202004,%20IIHR%202005,%20INSEAN%202005).zip",
        "sha256": "daae8a4bca5e586721f2ee71285d390625ec299782d5ee45a4fb22a4e789f50c",
        "member": "5415.igs",
        "source": "DTMB 5415 bare hull IGES (SIMMAN 2008: FORCE 2004, IIHR 2005, INSEAN 2005), mm, x = 0 at FP",
        "scale": 1e-3, "bow_at_plus_x": False, "x_fp": 0.0, "z_wl": 248.0, "z_base": None,
        "sew_tol": 0.05, "deflection": 0.1, "h": 0.008,
        "ref": {"lpp_m": 5.719, "bwl_m": 0.768, "draft_m": 0.248, "volume_ref_m3": 0.554,
                "ref_source": "SIMMAN 2008 5415 particulars, INSEAN model (scale 24.830)"},
    },
}


# =============================================================================
# Download, cache, tessellate
# =============================================================================

def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_cad(name, spec, cad_override=None):
    """Path to the hull's CAD file: `cad_override`, or the cached download (fetched if missing)."""
    if cad_override:
        return cad_override, None
    d = os.path.join(CACHE_DIR, name)
    os.makedirs(d, exist_ok=True)
    archive = os.path.join(d, os.path.basename(spec["url"]).replace("%20", "_"))
    if not os.path.exists(archive):
        print(f"[{name}] downloading {spec['url']}")
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "laminate-physics-bake/1.0"})
        tmp = archive + ".part"
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, archive)
    digest = _sha256(archive)
    if spec["sha256"] and digest != spec["sha256"]:
        raise RuntimeError(f"{archive}: SHA-256 {digest} != pinned {spec['sha256']}; "
                           "the published file changed: check it, then update the pin")
    out = os.path.join(d, os.path.basename(spec["member"]))
    if not os.path.exists(out):
        with zipfile.ZipFile(archive) as z, z.open(spec["member"]) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return out, digest


def find_drawexe():
    exe = os.environ.get("DRAWEXE") or shutil.which("DRAWEXE")
    if not exe and shutil.which("brew"):
        prefix = subprocess.run(["brew", "--prefix", "opencascade"], capture_output=True, text=True).stdout.strip()
        cand = os.path.join(prefix, "bin", "DRAWEXE")
        exe = cand if os.path.exists(cand) else None
    if not exe:
        raise RuntimeError("DRAWEXE (OpenCASCADE) not found: brew install opencascade, or set DRAWEXE")
    return exe


_MESH_TCL = """pload MODELING DATAEXCHANGE
igesread {{{src}}} s *
sewing sw {sew} s
incmesh sw {defl} -a 5
writestl sw {{{out}}} 1
exit
"""


def tessellate(cad_path, sew_tol, deflection):
    """CAD file -> triangles (n, 3, 3) in the file's units, via DRAWEXE (sew, mesh, binary STL)."""
    with tempfile.TemporaryDirectory() as td:
        stl = os.path.join(td, "hull.stl")
        tcl = os.path.join(td, "mesh.tcl")
        with open(tcl, "w") as f:
            f.write(_MESH_TCL.format(src=os.path.abspath(cad_path), sew=sew_tol, defl=deflection, out=stl))
        r = subprocess.run([find_drawexe(), "-b", "-f", tcl], capture_output=True, text=True)
        if not os.path.exists(stl):
            raise RuntimeError(f"DRAWEXE produced no mesh:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        return read_stl(stl)


def read_stl(path):
    with open(path, "rb") as f:
        b = f.read()
    n = int(np.frombuffer(b, "<u4", 1, 80)[0]) if len(b) >= 84 else -1
    if 84 + 50 * n != len(b):
        raise ValueError(f"{path}: not a binary STL")
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    return np.frombuffer(b, rec, n, 84)["v"].astype(np.float64)


def to_body_frame(T, spec):
    s = spec["scale"]
    sx = -s if spec["bow_at_plus_x"] else s
    out = np.empty_like(T)
    out[..., 0] = sx * (T[..., 0] - spec["x_fp"])
    out[..., 1] = s * T[..., 1]
    out[..., 2] = s * (T[..., 2] - spec["z_wl"])
    return out


# =============================================================================
# Half-breadth sampling
# =============================================================================

def sample_half_breadth(T, xs, zs, rel_eps=1e-9):
    """Outermost |y| of the triangles `T` along +y rays at the grid nodes (xs[i], zs[j]); 0 where
    no triangle covers a node. Port-side triangles count through |y|."""
    H = np.zeros((xs.size, zs.size))
    tx, tz, ty = T[:, :, 0], T[:, :, 2], np.abs(T[:, :, 1])
    i0 = np.searchsorted(xs, tx.min(1), "left")
    i1 = np.searchsorted(xs, tx.max(1), "right")
    j0 = np.searchsorted(zs, tz.min(1), "left")
    j1 = np.searchsorted(zs, tz.max(1), "right")
    ni, nj = np.maximum(i1 - i0, 0), np.maximum(j1 - j0, 0)
    cnt = ni * nj
    tri = np.nonzero(cnt > 0)[0]
    n_chunks = max(1, int(cnt.sum() // 2_000_000) + 1)
    for chunk in np.array_split(tri, n_chunks):
        c = cnt[chunk]
        t = np.repeat(chunk, c)
        k = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        ii = i0[t] + k // nj[t]
        jj = j0[t] + k % nj[t]
        px, pz = xs[ii], zs[jj]
        ax, az, bx, bz, cx, cz = tx[t, 0], tz[t, 0], tx[t, 1], tz[t, 1], tx[t, 2], tz[t, 2]
        d = (bx - ax) * (cz - az) - (cx - ax) * (bz - az)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = ((px - ax) * (cz - az) - (cx - ax) * (pz - az)) / d
            v = ((bx - ax) * (pz - az) - (px - ax) * (bz - az)) / d
        ok = (d != 0) & (u >= -rel_eps) & (v >= -rel_eps) & (u + v <= 1 + rel_eps)
        y = ty[t, 0] + u * (ty[t, 1] - ty[t, 0]) + v * (ty[t, 2] - ty[t, 0])
        np.maximum.at(H, (ii[ok], jj[ok]), y[ok])
    return H


def fill_holes(H, max_iter=10):
    """Zero nodes with nonzero neighbours on both sides in x or in z are rays that slipped through
    a gap between CAD patches: replace them by the neighbours' mean. Returns (H, count)."""
    H = H.copy()
    total = 0
    for _ in range(max_iter):
        P = np.pad(H, 1)
        lx, rx, dz, uz = P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]
        hx = (lx > 0) & (rx > 0)
        hz = (dz > 0) & (uz > 0)
        hole = (H == 0) & (hx | hz)
        if not hole.any():
            break
        val = np.where(hx & hz, 0.25 * (lx + rx + dz + uz), np.where(hx, 0.5 * (lx + rx), 0.5 * (dz + uz)))
        H[hole] = val[hole]
        total += int(hole.sum())
    return H, total


def build_hull(T, spec, h, table_spacing_over_h=0.5):
    """Sample the body-frame triangles into an `OffsetHull` with table spacing ~ `table_spacing_over_h * h`."""
    P = T.reshape(-1, 3)
    if spec["z_base"] is None:
        z_base = P[:, 2].min()
    else:
        z_base = spec["scale"] * (spec["z_base"] - spec["z_wl"])
    keep = T[:, :, 2].max(1) >= z_base
    T = T[keep]
    P = T.reshape(-1, 3)
    x0, x1 = P[:, 0].min(), P[:, 0].max()
    z1 = P[:, 2].max()
    d = table_spacing_over_h * h
    xs = np.linspace(x0, x1, int(np.ceil((x1 - x0) / d)) + 1)
    zb = np.linspace(z_base, 0.0, max(2, int(np.ceil(-z_base / d)) + 1))
    za = np.linspace(0.0, z1, max(2, int(np.ceil(z1 / d)) + 1))
    zs = np.concatenate([zb, za[1:]])
    # Sample just inside the extremes, so rays at the ends and along a flat bottom hit the surface.
    eps = 1e-6 * (x1 - x0)
    xq, zq = xs.copy(), zs.copy()
    xq[0] += eps
    xq[-1] -= eps
    zq[0] += eps
    zq[-1] -= eps
    H = sample_half_breadth(T, xq, zq)
    H, holes = fill_holes(H)
    return OffsetHull(xs, zs, H), holes, T


def cad_fidelity(hull, T, h, z_min):
    """Distance from the CAD mesh vertices (folded to y >= 0, at or above the table's base) to the
    table surface, in units of h."""
    V = np.unique(T.reshape(-1, 3), axis=0)
    V[:, 1] = np.abs(V[:, 1])
    V = V[V[:, 2] >= z_min]
    d = np.abs(hull.signed_distance(V)) / h
    return {"cad_vertices": int(V.shape[0]),
            "cad_dist_p50_over_h": float(np.percentile(d, 50)),
            "cad_dist_p99_over_h": float(np.percentile(d, 99)),
            "cad_dist_max_over_h": float(d.max()),
            "cad_frac_beyond_half_h": float((d > 0.5).mean())}


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="comma-separated hull names (default: all)")
    ap.add_argument("--out", default=OUT_DIR, help="output directory (default: validation/bricks)")
    ap.add_argument("--cad", default=None, help="use this CAD file instead of downloading (one hull only)")
    ap.add_argument("--spacing-scale", type=float, default=1.0, help="multiply every default fine spacing")
    ap.add_argument("--coarse-factor", type=int, default=COARSE_FACTOR)
    ap.add_argument("--check-only", action="store_true", help="re-check existing files without baking")
    ap.add_argument("--no-check", action="store_true", help="bake without running the checks")
    args = ap.parse_args()

    names = [s for s in args.only.split(",") if s] or list(HULLS)
    unknown = [s for s in names if s not in HULLS]
    if unknown:
        print(f"unknown hull(s): {', '.join(unknown)}; choose from {', '.join(HULLS)}")
        return 2
    if args.cad and len(names) != 1:
        print("--cad needs exactly one hull in --only")
        return 2

    os.makedirs(args.out, exist_ok=True)
    all_ok = True
    for name in names:
        spec = HULLS[name]
        base = os.path.join(args.out, name)
        h = spec["h"] * args.spacing_scale
        if args.check_only:  # check against the spacing the brick was baked with
            with open(f"{base}.json", encoding="utf-8") as f:
                h = float(json.load(f)["spacing"][0])
        t0 = time.time()
        cad, digest = fetch_cad(name, spec, args.cad)
        T = to_body_frame(tessellate(cad, spec["sew_tol"], spec["deflection"]), spec)
        hull, holes, T = build_hull(T, spec, h)
        print(f"[{name}] CAD {T.shape[0]} triangles -> table {hull.xs.size} x {hull.zs.size} "
              f"({holes} hole nodes filled), {time.time() - t0:.1f} s")
        info = {**spec["ref"], "source": spec["source"], "url": spec["url"], "archive_sha256": digest,
                "table_stations": int(hull.xs.size), "table_levels": int(hull.zs.size), "table_holes_filled": holes}
        if not args.check_only:
            t0 = time.time()
            br = bake_two_level_brick(hull, h, coarse_factor=args.coarse_factor)
            meta = write_two_level_brick_laminate(
                br, base, extra={"reference": {"name": name, "triangles": int(hull.tris.shape[0]), **info},
                                 "epsSdf": br["eps_sdf"]})
            sizes = sum(os.path.getsize(f"{base}{ext}") for ext in (".json", ".blocks.bin", ".pool.bin", ".coarse.bin"))
            print(f"[{name}] h = {h * 1000:.1f} mm  fine {tuple(meta['dims'])}  coarse {tuple(meta['coarse']['dims'])}  "
                  f"blocks {meta['activeBlockCount']}/{int(np.prod(meta['blockDims']))}  "
                  f"{sizes / 1e6:.1f} MB  ({time.time() - t0:.1f} s)")
        if not args.no_check:
            res = check_brick(name, hull, info, base)
            fid = cad_fidelity(hull, T, h, hull.zs[0])
            ok = res["ok"] and fid["cad_dist_p99_over_h"] <= 0.5
            all_ok &= ok
            vr = f"  table vs ref {res['volume_table_vs_ref_rel'] * 100:+.2f}%" if "volume_table_vs_ref_rel" in res else ""
            print(f"[{name}] {'PASS' if ok else 'FAIL'}  "
                  f"band misses {res['in_band_not_in_stored_block']}/{res['in_band_points']}  "
                  f"sign errors {res['sign_wrong_beyond_h']}  "
                  f"band |err|/h p99 {res['in_band_abs_err_p99_over_h']:.3f} max {res['in_band_abs_err_max_over_h']:.3f}  "
                  f"far rel max out {res['outside_beyond_band_rel_err_max'] * 100:.2f}% "
                  f"in {res['inside_beyond_band_rel_err_max'] * 100:.2f}%  "
                  f"vol brick vs table {res['volume_brick_vs_table_rel'] * 100:+.2f}%{vr}")
            print(f"[{name}] CAD vertices -> table surface |d|/h: p50 {fid['cad_dist_p50_over_h']:.3f} "
                  f"p99 {fid['cad_dist_p99_over_h']:.3f} max {fid['cad_dist_max_over_h']:.3f} "
                  f"(> h/2: {fid['cad_frac_beyond_half_h'] * 100:.2f}% of {fid['cad_vertices']})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
