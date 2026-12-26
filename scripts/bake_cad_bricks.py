#!/usr/bin/env python3
"""
Bake two-level SDF bricks (format v2) of benchmark hulls from CAD archives (IGES / STL).
Each archive is resolved first from `validation/sources/` (checked-in open / non-commercial
source archive — see `validation/sources/LICENSE_AUDIT.md`), falling back to a local cache
(`~/.cache/laminate-physics/cad`) downloaded on demand and verified against a pinned SHA-256.
IGES files are tessellated with OpenCASCADE's DRAWEXE; STL files are read directly. Single-valued
hulls are resampled into a fine half-breadth table (`OffsetHull`); complex appended or stepped
hulls (`usna_n15`, `onrt_5613`) are baked directly from the 3D triangle mesh (`ClosedMeshHull`).

Hulls (body frame: -X bow, +Y starboard, +Z up, x = 0 at the FP, z = 0 at the design waterline, m):

  kcs             KRISO Container Ship, SVA hull IGES (T2015 / G2010 / SIMMAN 2014), scaled from full
                  scale to T2015 Model 1 (Lpp = 7.2786 m, T = 0.3418 m, displacement 1.6490 m^3).
  jbc             Japan Bulk Carrier hull IGES (T2015, NMRI model, Lpp = 7.0 m, T = 0.4125 m),
                  without the energy-saving duct, boss or rudder.
  dtmb5415        DTMB 5415 bare hull IGES (SIMMAN 2008: FORCE 2004 / IIHR 2005 / INSEAN 2005), at the
                  INSEAN model scale it is drawn in (Lpp = 5.719 m, T = 0.248 m), with its sonar dome.
  kvlcc2          KRISO VLCC2 tanker bare hull IGES (SIMMAN 2008 / G2010 / T2015), scaled from full
                  scale to MOERI 1:58 model (Lpp = 5.5172 m, T = 0.3586 m, displacement 1.6023 m^3).
  dtc             Duisburg Test Case containership (SVA Potsdam / OpenFOAM tutorial scaled STL,
                  1:59.407 model, Lpp = 5.976 m, T = 0.244 m, displacement 0.827 m^3).
  dsyhs_sysser01  Delft Systematic Yacht Hull Series Sysser 01 bare canoe body IGES (4TU CC0,
                  model scale Lwl = 1.600 m, Tc = 0.12704 m, displacement 0.03761 m^3).
  dsyhs_sysser16  DSYHS Sysser 16 bare canoe body IGES (4TU CC0, Lwl = 1.600 m, Tc = 0.18048 m).
  dsyhs_sysser19  DSYHS Sysser 19 bare canoe body IGES (4TU CC0, Lwl = 1.600 m, Tc = 0.13520 m).
  dsyhs_sysser20  DSYHS Sysser 20 bare canoe body IGES (4TU CC0, Lwl = 1.600 m, Tc = 0.13520 m).
  usna_n15        USNA N15 double-stepped planing hull watertight STL (Zenodo 23017862, CC-BY-4.0,
                  L = 1.560 m, 14.7 kg, direct 3D mesh SDF via `ClosedMeshHull`).
  onrt_5613       ONR Tumblehome (ONRT 5613) full-appendage IGES (Tokyo 2015, IIHR 1:48.935 model,
                  Lwl = 3.147 m, 72.6 kg, direct 3D mesh SDF via `ClosedMeshHull`).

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
import gzip
import hashlib
import io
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

from hull_sdf_baker import ClosedMeshHull, OffsetHull, bake_two_level_brick, write_two_level_brick_laminate  # noqa: E402
from bake_reference_bricks import COARSE_FACTOR, check_brick  # noqa: E402

OUT_DIR = os.path.join(ROOT, "validation", "bricks")
CACHE_DIR = os.environ.get(
    "LAMINATE_CAD_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "laminate-physics", "cad"))

T2015 = "https://t2015.nmri.go.jp/file/Geometry_IGES_files"
SIMMAN = "http://www.simman2008.dk/Technical%20data/ships/Frigate%205415/ship%20data/Geometry"
DSYHS_IGS_URL = "https://data.4tu.nl/ndownloader/items/555b6bdc-0352-4287-bc1c-a47eb62ec901/versions/1"
DSYHS_IGS_SHA256 = "98b9c9cab3874105ba52f27a5851fe0a9bc9aba15d926bcdd4750e42f80bf629"

# Transform from the CAD file's coordinates (after DRAWEXE/STL, in the file's units) to the body frame:
#   x' = sx * (x - x_fp),  y' = s * y,  z' = s * (sz * z - z_wl);
#   sx = -s when bow_at_plus_x else +s;  sz = -1 when z_down else +1.
# `z_base` (in z-up file units, i.e. after applying sz) is the baseline the table starts at; anything below it is dropped.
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
    "kvlcc2": {
        "url": "http://www.simman2008.dk/KVLCC/KVLCC2/KVLCC2-Hull.zip",
        "sha256": "dc032647f00a68d354ede2f4b1ee3d68cd048bc3d34d221c2a8c9aac3a6dd548",
        "member": "kvlcc2.igs",
        "source": "KVLCC2 bare hull IGES (SIMMAN 2008 / G2010 / T2015), full scale in m with bow at x=-320 and +z down",
        "scale": 1.0 / 58.0, "bow_at_plus_x": False, "z_down": True, "x_fp": -320.0, "z_wl": 20.8, "z_base": 0.0,
        "sew_tol": 0.05, "deflection": 0.25, "h": 0.010,
        "ref": {"lpp_m": 320.0 / 58.0, "bwl_m": 58.0 / 58.0, "draft_m": 20.8 / 58.0,
                "volume_ref_m3": 312622.0 / 58.0 ** 3, "cb": 0.8098,
                "ref_source": "SIMMAN 2008 / G2010 KVLCC2 MOERI model particulars (scale 58.0)"},
    },
    "dtc": {
        "url": "https://develop.openfoam.com/Development/openfoam/-/raw/master/"
               "tutorials/multiphase/interFoam/RAS/DTCHull/constant/triSurface/DTC-scaled.stl.gz",
        "sha256": "61a60ffca0aae2ffb7703cdaf1bab4de7dfeb719ccc3ea8ae9eadd1932c097a0",
        "member": None,
        "source": "Duisburg Test Case (DTC) bare hull STL (OpenFOAM tutorial, SVA Potsdam 1:59.407 model scale, m)",
        "scale": 1.0, "bow_at_plus_x": True, "x_fp": 5.976, "z_wl": 0.244, "z_base": 0.0,
        "sew_tol": 0.0, "deflection": 0.0, "h": 0.010,
        "ref": {"lpp_m": 5.976, "bwl_m": 0.859, "draft_m": 0.244, "volume_ref_m3": 0.827,
                "cb": 0.661, "ref_source": "el Moctar et al. (2012) DTC SVA Potsdam model (scale 59.407)"},
    },
    "dsyhs_sysser01": {
        "url": DSYHS_IGS_URL, "sha256": DSYHS_IGS_SHA256,
        "cache_dir": "dsyhs", "archive_name": "dsyhs_geometries_igs.zip",
        "member": ("geometriesIGSmodelscale.zip", "IGS/SYSSER01_surface.igs"),
        "source": "DSYHS Sysser 01 bare canoe body IGES (4TU.ResearchData DOI 10.4121/21501330.v1, CC0), model scale mm",
        "scale": 1e-3, "bow_at_plus_x": True, "x_fp": 1600.0, "z_wl": 127.04, "z_base": 0.0,
        "sew_tol": 0.05, "deflection": 0.2, "h": 0.005,
        "ref": {"lwl_m": 1.600, "bwl_m": 0.5072, "draft_m": 0.12704, "volume_ref_m3": 0.037614,
                "cb": 0.3648, "ref_source": "DSYHS_hydrostatics_modelscale.xlsx (4TU DOI 10.4121/21501375.v1)"},
    },
    "dsyhs_sysser16": {
        "url": DSYHS_IGS_URL, "sha256": DSYHS_IGS_SHA256,
        "cache_dir": "dsyhs", "archive_name": "dsyhs_geometries_igs.zip",
        "member": ("geometriesIGSmodelscale.zip", "IGS/SYSSER16_surface.igs"),
        "source": "DSYHS Sysser 16 bare canoe body IGES (4TU.ResearchData DOI 10.4121/21501330.v1, CC0), model scale mm",
        "scale": 1e-3, "bow_at_plus_x": True, "x_fp": 1600.0, "z_wl": 180.48, "z_base": 0.0,
        "sew_tol": 0.05, "deflection": 0.2, "h": 0.005,
        "ref": {"lwl_m": 1.600, "bwl_m": 0.5072, "draft_m": 0.18048, "volume_ref_m3": 0.050090,
                "cb": 0.3420, "ref_source": "DSYHS_hydrostatics_modelscale.xlsx (4TU DOI 10.4121/21501375.v1)"},
    },
    "dsyhs_sysser19": {
        "url": DSYHS_IGS_URL, "sha256": DSYHS_IGS_SHA256,
        "cache_dir": "dsyhs", "archive_name": "dsyhs_geometries_igs.zip",
        "member": ("geometriesIGSmodelscale.zip", "IGS/SYSSER19_surface.igs"),
        "source": "DSYHS Sysser 19 bare canoe body IGES (4TU.ResearchData DOI 10.4121/21501330.v1, CC0), model scale mm",
        "scale": 1e-3, "bow_at_plus_x": True, "x_fp": 1600.0, "z_wl": 135.20, "z_base": 0.0,
        "sew_tol": 0.05, "deflection": 0.2, "h": 0.005,
        "ref": {"lwl_m": 1.600, "bwl_m": 0.5072, "draft_m": 0.13520, "volume_ref_m3": 0.037573,
                "cb": 0.3425, "ref_source": "DSYHS_hydrostatics_modelscale.xlsx (4TU DOI 10.4121/21501375.v1)"},
    },
    "dsyhs_sysser20": {
        "url": DSYHS_IGS_URL, "sha256": DSYHS_IGS_SHA256,
        "cache_dir": "dsyhs", "archive_name": "dsyhs_geometries_igs.zip",
        "member": ("geometriesIGSmodelscale.zip", "IGS/SYSSER20_surface.igs"),
        "source": "DSYHS Sysser 20 bare canoe body IGES (4TU.ResearchData DOI 10.4121/21501330.v1, CC0), model scale mm",
        "scale": 1e-3, "bow_at_plus_x": True, "x_fp": 1600.0, "z_wl": 135.20, "z_base": 0.0,
        "sew_tol": 0.05, "deflection": 0.2, "h": 0.005,
        "ref": {"lwl_m": 1.600, "bwl_m": 0.5072, "draft_m": 0.13520, "volume_ref_m3": 0.037556,
                "cb": 0.3423, "ref_source": "DSYHS_hydrostatics_modelscale.xlsx (4TU DOI 10.4121/21501375.v1)"},
    },
    "usna_n15": {
        "url": "https://zenodo.org/records/23017862/files/N15%20model.stl/content",
        "sha256": "93313e08d5a83af886154bde43eda35638344f18651526613699980fd66e7ce6",
        "cache_dir": "usna_n15", "archive_name": "N15_model.stl",
        "member": None,
        "direct_mesh": True, "watertight": True,
        "source": "USNA N15 double-stepped planing hull watertight STL (Zenodo 23017862, CC-BY-4.0, Franciosa et al. 2026)",
        "scale": 1.0, "bow_at_plus_x": False, "x_fp": -1.07576036, "z_wl": 0.084757, "z_base": None,
        "sew_tol": 0.0, "deflection": 0.0, "h": 0.005,
        "ref": {"lpp_m": 1.55976, "bwl_m": 0.33733, "draft_m": 0.084757, "volume_ref_m3": 0.01470,
                "ref_source": "Franciosa et al. (2026) USNA N15 model (14.7 kg static displacement)"},
    },
    "onrt_5613": {
        "url": f"{T2015}/onrt/onrt_wo_gap.zip",
        "sha256": "bd747eff8f531ba4c698c4ad87fa52e7a8fa631594e49eb3eccbd2ec5c695685",
        "cache_dir": "onrt", "archive_name": "onrt_wo_gap.zip",
        "member": "onrt_wo_gap/onr5613-full_appendage_deckhous_mergedR.igs",
        "direct_mesh": True, "watertight": False,
        "source": "ONR Tumblehome (ONRT 5613) full-appendage IGES (Tokyo 2015 geometry page, IIHR 1:48.935 model scale)",
        "scale": 3.147 / 1000.0, "bow_at_plus_x": False, "x_fp": 0.0, "z_wl": 0.0, "z_base": None,
        "sew_tol": 0.5, "deflection": 0.8, "angle_deg": 12.0, "h": 0.005,
        "ref": {"lwl_m": 3.147, "bwl_m": 0.384, "draft_m": 0.112, "volume_ref_m3": 0.0726,
                "ref_source": "Tokyo 2015 ONRT Model 5613 IIHR particulars (Delta = 72.6 kg)"},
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
    """Path to the hull's CAD file: `cad_override`, repo `validation/sources/`, or cached download."""
    if cad_override:
        return cad_override, None
    d = os.path.join(CACHE_DIR, spec.get("cache_dir", name))
    os.makedirs(d, exist_ok=True)
    archive_fname = spec.get("archive_name") or os.path.basename(spec["url"]).replace("%20", "_")
    archive = os.path.join(d, archive_fname)
    # Prefer the repository-archived source in validation/sources/ when present (offline-reproducible)
    sources_root = os.path.join(ROOT, "validation", "sources")
    for sub in (name, spec.get("cache_dir", name)):
        cand = os.path.join(sources_root, sub, archive_fname)
        if os.path.isfile(cand):
            archive = cand
            break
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
    member = spec["member"]
    if member is None:
        return archive, digest
    if isinstance(member, tuple):
        outer_member, inner_member = member
        out = os.path.join(d, os.path.basename(inner_member))
        if not os.path.exists(out):
            with zipfile.ZipFile(archive) as z1, zipfile.ZipFile(io.BytesIO(z1.read(outer_member))) as z2:
                with z2.open(inner_member) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        return out, digest
    out = os.path.join(d, os.path.basename(member))
    if not os.path.exists(out):
        with zipfile.ZipFile(archive) as z, z.open(member) as src, open(out, "wb") as dst:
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
incmesh sw {defl} -a {ang}
writestl sw {{{out}}} 1
exit
"""


def tessellate(cad_path, sew_tol, deflection, angle_deg=5.0):
    """CAD file -> triangles (n, 3, 3) in the file's units. Direct STL / STL.GZ files are read
    without DRAWEXE; IGES files are sewn and meshed with OpenCASCADE's DRAWEXE."""
    low = cad_path.lower()
    if low.endswith(".stl") or low.endswith(".stl.gz"):
        return read_stl(cad_path)
    with tempfile.TemporaryDirectory() as td:
        stl = os.path.join(td, "hull.stl")
        tcl = os.path.join(td, "mesh.tcl")
        with open(tcl, "w") as f:
            f.write(_MESH_TCL.format(src=os.path.abspath(cad_path), sew=sew_tol, defl=deflection, ang=angle_deg, out=stl))
        r = subprocess.run([find_drawexe(), "-b", "-f", tcl], capture_output=True, text=True)
        if not os.path.exists(stl):
            raise RuntimeError(f"DRAWEXE produced no mesh:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        return read_stl(stl)


def read_stl(path):
    if path.lower().endswith(".gz"):
        with gzip.open(path, "rb") as f:
            b = f.read()
    else:
        with open(path, "rb") as f:
            b = f.read()
    n = int(np.frombuffer(b, "<u4", 1, 80)[0]) if len(b) >= 84 else -1
    if 84 + 50 * n == len(b):
        rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        return np.frombuffer(b, rec, n, 84)["v"].astype(np.float64)
    # Fallback: ASCII STL
    verts = []
    for line in b.decode("ascii", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            p = s.split()
            verts.append((float(p[1]), float(p[2]), float(p[3])))
    if not verts or len(verts) % 3 != 0:
        raise ValueError(f"{path}: neither a valid binary nor ASCII STL")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def to_body_frame(T, spec):
    s = spec["scale"]
    sx = -s if spec["bow_at_plus_x"] else s
    sz = -1.0 if spec.get("z_down", False) else 1.0
    out = np.empty_like(T)
    out[..., 0] = sx * (T[..., 0] - spec["x_fp"])
    out[..., 1] = s * T[..., 1]
    out[..., 2] = s * (sz * T[..., 2] - spec["z_wl"])
    # Preserve right-handed outward triangle winding under an odd reflection (det < 0)
    if (sx * sz) < 0.0:
        out[:, [1, 2], :] = out[:, [2, 1], :]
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


def _weld_vertices_exact(pts: np.ndarray, weld_tol: float) -> np.ndarray:
    """Weld vertices within Euclidean distance `<= weld_tol` without half-integer grid-bin splitting."""
    u_pts, inv = np.unique(pts, axis=0, return_inverse=True)
    n_u = u_pts.shape[0]
    if weld_tol <= 0.0 or n_u <= 1:
        return inv
    parent = np.arange(n_u, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    try:
        from scipy.spatial import cKDTree
        for a, b in cKDTree(u_pts).query_pairs(r=float(weld_tol)):
            union(int(a), int(b))
    except ImportError:
        cell = np.floor(u_pts / float(weld_tol)).astype(np.int64)
        buckets: dict[tuple[int, int, int], list[int]] = {}
        tol2 = float(weld_tol) * float(weld_tol)
        for i in range(n_u):
            cx, cy, cz = int(cell[i, 0]), int(cell[i, 1]), int(cell[i, 2])
            p = u_pts[i]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nbrs = buckets.get((cx + dx, cy + dy, cz + dz))
                        if nbrs:
                            for j in nbrs:
                                d = p - u_pts[j]
                                if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) <= tol2:
                                    union(i, j)
            buckets.setdefault((cx, cy, cz), []).append(i)

    canon = np.array([find(i) for i in range(n_u)], dtype=np.int64)
    return canon[inv]


def check_mesh_manifold(T: np.ndarray, z_wl: float = 0.0, submerged_tol: float = 0.005, weld_tol: float = 2e-6) -> dict:
    """Pre-bake topological manifoldness & submerged-open-edge diagnostic for a 3D triangle mesh `T` (n, 3, 3).

    Welds vertices within Euclidean distance `<= weld_tol`, drops zero-area collinear triangles,
    and classifies every undirected edge by incident half-edges:
      - `open_edges`: edges with count == 1 (boundary / crack)
      - `nonmanifold_edges`: edges with count > 2
      - `inconsistent_winding_edges`: 2-incident edges traversed in the same direction (flipped triangle normal)
      - `submerged_open_edges`: open edges reaching below `z_wl - submerged_tol` (including waterline-crossing cracks)
      - `signed_volume_m3`: Divergence-theorem enclosed volume `sum det(v0, v1, v2) / 6` (positive = outward normals)

    A closed, consistently-oriented watertight mesh has `is_watertight_manifold == True`
    (zero open, non-manifold, and inconsistent-winding edges, and positive signed volume).
    """
    T = np.asarray(T, dtype=np.float64)
    if T.ndim != 3 or T.shape[1:] != (3, 3) or T.shape[0] == 0:
        raise ValueError(f"Expected non-empty (n, 3, 3) triangle array, got {T.shape}")
    pts = T.reshape(-1, 3)
    idx = _weld_vertices_exact(pts, float(weld_tol)).reshape(-1, 3)

    # Signed volume & degenerate (zero-area / collinear) triangle mask
    v0, v1, v2 = T[:, 0], T[:, 1], T[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)
    area2 = np.linalg.norm(cross, axis=1)
    non_degen = area2 > 1e-16
    degenerate_tris = int(T.shape[0] - np.count_nonzero(non_degen))
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)

    # Directed half-edges on non-degenerate triangles only
    edge_dirs: dict[tuple[int, int], list[int]] = {}
    edge_pts: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for ti in range(idx.shape[0]):
        if not non_degen[ti]:
            continue
        a, b, c = int(idx[ti, 0]), int(idx[ti, 1]), int(idx[ti, 2])
        if a == b or b == c or c == a:
            continue
        tri_pts = T[ti]
        for (u, v, pi, pj) in ((a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)):
            if u < v:
                key, sgn = (u, v), 1
            else:
                key, sgn = (v, u), -1
            if key not in edge_dirs:
                edge_dirs[key] = [sgn]
                edge_pts[key] = (tri_pts[pi], tri_pts[pj])
            else:
                edge_dirs[key].append(sgn)

    open_edges = 0
    nonmanifold_edges = 0
    inconsistent_winding = 0
    submerged_open = 0
    submerged_open_len = 0.0
    z_cut = float(z_wl) - float(submerged_tol)
    for key, dirs in edge_dirs.items():
        m = len(dirs)
        if m == 1:
            open_edges += 1
            p0, p1 = edge_pts[key]
            # Catch both fully submerged open edges and cracks crossing the waterline
            if min(float(p0[2]), float(p1[2])) < z_cut:
                submerged_open += 1
                submerged_open_len += float(np.linalg.norm(p1 - p0))
        elif m == 2:
            if dirs[0] + dirs[1] != 0:
                inconsistent_winding += 1
        else:
            nonmanifold_edges += 1

    is_watertight = (
        open_edges == 0
        and nonmanifold_edges == 0
        and inconsistent_winding == 0
        and signed_vol > 0.0
    )
    return {
        "triangles": int(T.shape[0]),
        "degenerate_triangles": degenerate_tris,
        "unique_edges": len(edge_dirs),
        "open_edges": open_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "inconsistent_winding_edges": inconsistent_winding,
        "submerged_open_edges": submerged_open,
        "submerged_open_length_m": submerged_open_len,
        "signed_volume_m3": signed_vol,
        "is_watertight_manifold": is_watertight,
    }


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
        T = to_body_frame(tessellate(cad, spec["sew_tol"], spec["deflection"], spec.get("angle_deg", 5.0)), spec)
        if spec.get("direct_mesh", False):
            topo = check_mesh_manifold(T, z_wl=0.0)
            if spec.get("watertight", True) and not topo["is_watertight_manifold"]:
                raise RuntimeError(
                    f"[{name}] watertight=True mesh failed manifold check: "
                    f"open_edges={topo['open_edges']} (submerged={topo['submerged_open_edges']}, "
                    f"length={topo['submerged_open_length_m']:.4f} m), "
                    f"inconsistent_winding={topo['inconsistent_winding_edges']}, "
                    f"nonmanifold={topo['nonmanifold_edges']}, "
                    f"signed_vol={topo['signed_volume_m3']:.5f} m^3; repair mesh before baking."
                )
            hull = ClosedMeshHull(T, watertight=spec.get("watertight", True))
            holes = 0
            print(f"[{name}] direct 3D mesh {T.shape[0]} triangles -> {hull.tris.shape[0]} stbd triangles "
                  f"(watertight={hull.watertight}, open_edges={topo['open_edges']}, "
                  f"submerged_open={topo['submerged_open_edges']}, bad_wind={topo['inconsistent_winding_edges']}, "
                  f"signed_vol={topo['signed_volume_m3']:.5f} m^3), {time.time() - t0:.1f} s")
            info = {**spec["ref"], "source": spec["source"], "url": spec["url"], "archive_sha256": digest,
                    "direct_mesh": True, "watertight": hull.watertight, "mesh_topology": topo}
        else:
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
            chk_kw = {"max_band_max_over_h": 1.5} if (spec.get("direct_mesh") and not spec.get("watertight", True)) else {}
            res = check_brick(name, hull, info, base, **chk_kw)
            if spec.get("direct_mesh", False):
                fid = None
                ok = res["ok"]
            else:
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
            if fid is not None:
                print(f"[{name}] CAD vertices -> table surface |d|/h: p50 {fid['cad_dist_p50_over_h']:.3f} "
                      f"p99 {fid['cad_dist_p99_over_h']:.3f} max {fid['cad_dist_max_over_h']:.3f} "
                      f"(> h/2: {fid['cad_frac_beyond_half_h'] * 100:.2f}% of {fid['cad_vertices']})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
