#!/usr/bin/env python3
"""
End-to-end checks of `cad_import.lamp`, the native (Swift) STEP / IGES / Rhino 3DM reader in
`lam_cad/`, through the same `.lamp` bundle ABI that Lam Studio loads:

  1. `cad_scan` on one file of each format reports the closed-form volume and area.
  2. `cad_tris` / `cad_faces` fill buffers that agree with the scan, pad spare capacity with
     zero-area triangles, and refuse buffers that are too small.
  3. Face rows cover every triangle, also for mesh objects and with the mirror flag.
  4. The Metal entry point (the one Lam Studio calls by default) returns the same bytes as the C one.
  5. The triangle buffer feeds `lam_sdf_brick/sdf_mesh_bake.lay` (`sdf_mesh_eval_f32`) zero-copy,
     and the signed distance of a Rhino sphere matches the exact one to the mesh tolerance.

macOS only (the bundle holds a Swift dylib). Run with
`bazel test //scripts:test_cad_import_lamp`, or directly after
`bazel build //lam_cad:cad_import_lamp //lam_sdf_brick:sdf_mesh_bake_lamp`.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from lamp_runtime import LampPlugin

FORMAT_STEP, FORMAT_IGES, FORMAT_3DM = 1, 2, 3
BOXHOLE_VOLUME = 6000.0 - math.pi * 9.0 * 30.0
BOXHOLE_AREA = 2200.0 - 2.0 * math.pi * 9.0 + 2.0 * math.pi * 3.0 * 30.0


def options(tol: float = 0.0, rel_tol: float = 1e-4, max_edge: float = 0.0, flags: int = 0) -> list:
    return [np.float64(tol), np.float64(rel_tol), np.float64(max_edge), np.int32(flags)]


def scan(plugin: LampPlugin, data: np.ndarray, backend: str = "c", **kw) -> dict:
    _, vals, fault, _ = plugin.call("cad_scan", {"NB": data.size}, [data], options(**kw), backend=backend)
    assert fault == 0
    rec = vals[0][0]
    return {k: rec[k].item() for k in rec.dtype.names}


def triangles(plugin: LampPlugin, data: np.ndarray, capacity: int, backend: str = "c", **kw):
    bufs, vals, fault, _ = plugin.call("cad_tris", {"NB": data.size, "NT": capacity}, [data], options(**kw), backend=backend)
    assert fault == 0
    return np.asarray(bufs[0]), np.asarray(bufs[1]), int(np.asarray(vals[0]).ravel()[0])


def face_rows(plugin: LampPlugin, data: np.ndarray, capacity: int, backend: str = "c", **kw):
    bufs, vals, fault, _ = plugin.call("cad_faces", {"NB": data.size, "NF": capacity}, [data], options(**kw), backend=backend)
    assert fault == 0
    return np.asarray(bufs[0]).reshape(-1, 4), int(np.asarray(vals[0]).ravel()[0])


def mesh_measures(raw: np.ndarray) -> tuple[float, float]:
    t = raw.reshape(-1, 3, 3).astype(np.float64)
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2
    volume = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
    return float(area), float(volume)


def test_scan_all_formats(cad: LampPlugin, fixtures: str) -> None:
    cases = [
        ("boxhole.step", FORMAT_STEP, BOXHOLE_VOLUME, BOXHOLE_AREA, 7, 1e-3),
        ("boxhole_brep.igs", FORMAT_IGES, BOXHOLE_VOLUME, BOXHOLE_AREA, 7, 1e-3),
        ("boxhole_faces.igs", FORMAT_IGES, BOXHOLE_VOLUME, BOXHOLE_AREA, 7, 1e-3),
        ("cylinder.3dm", FORMAT_3DM, math.pi * 2.25 * 4, 2 * math.pi * 1.5 * 4 + 2 * math.pi * 2.25, 3, 1.0),
    ]
    for name, fmt, volume, area, faces, unit in cases:
        data = np.fromfile(os.path.join(fixtures, name), dtype=np.uint8)
        info = scan(cad, data)
        assert info["status"] == 0 and info["format"] == fmt, (name, info)
        assert info["faces"] == faces and info["warnings"] == 0, (name, info)
        assert abs(info["volume"] / volume - 1) < 2e-3, (name, info["volume"], volume)
        assert abs(info["area"] / area - 1) < 2e-3, (name, info["area"], area)
        assert abs(info["unitScale"] / unit - 1) < 1e-12, (name, info["unitScale"])
        # Flag 1 converts to metres; the mesh itself is the same.
        metres = scan(cad, data, flags=1)
        assert metres["unitScale"] == 1.0 and metres["triangles"] == info["triangles"]
        assert abs(metres["volume"] / (volume * unit**3) - 1) < 2e-3, (name, metres["volume"])
    junk = np.frombuffer(b"not a CAD file", dtype=np.uint8)
    assert scan(cad, junk)["status"] == 1
    print(f"  [PASS] cad_scan: {len(cases)} STEP / IGES / 3DM files match closed-form volume and area within 0.2%")


def test_fill_buffers(cad: LampPlugin, fixtures: str) -> None:
    data = np.fromfile(os.path.join(fixtures, "boxhole.step"), dtype=np.uint8)
    info = scan(cad, data)
    nt, nf = info["triangles"], info["faces"]
    raw, face, count = triangles(cad, data, nt + 7)
    assert raw.dtype == np.float32 and raw.size == 9 * (nt + 7) and face.size == nt + 7
    assert count == nt
    assert not raw[9 * nt :].any() and (face[nt:] == -1).all(), "spare capacity must be zero triangles with face -1"
    assert face[:nt].min() == 0 and face[:nt].max() == nf - 1
    area, volume = mesh_measures(raw)
    assert abs(area / info["area"] - 1) < 1e-5 and abs(volume / info["volume"] - 1) < 1e-5, (area, volume, info)

    bufs, vals, fault, _ = cad.call("cad_faces", {"NB": data.size, "NF": nf}, [data], options())
    rows = np.asarray(bufs[0]).reshape(-1, 4)
    assert fault == 0 and int(np.asarray(vals[0]).ravel()[0]) == nf
    assert int(rows[:, 3].sum()) == nt and rows[0, 2] == 0
    for i, (layer, body, first, n) in enumerate(rows):
        assert (face[first : first + n] == i).all(), f"face {i} does not own triangles {first}..{first + n}"
        assert body == 0 and layer == -1  # one solid; STEP fixture without layers

    try:
        triangles(cad, data, nt - 1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("cad_tris must refuse a buffer smaller than the mesh")
    print(f"  [PASS] cad_tris / cad_faces: {nt} triangles in {nf} faces agree with cad_scan; short buffers are refused")


def test_faces_cover_every_triangle(cad: LampPlugin, fixtures: str) -> None:
    # A mesh object is a face of its own, and a mirrored face keeps both halves in one row.
    cases = [("meshbig.3dm", 0), ("meshbig.3dm", 2), ("cylinder.3dm", 2), ("boxhole.step", 2 | 4), ("blocks.3dm", 2)]
    for name, flags in cases:
        data = np.fromfile(os.path.join(fixtures, name), dtype=np.uint8)
        info = scan(cad, data, flags=flags)
        nt, nf = info["triangles"], info["faces"]
        assert info["status"] == 0 and nt > 0 and nf > 0, (name, flags, info)
        _, face, count = triangles(cad, data, nt, flags=flags)
        rows, rows_count = face_rows(cad, data, nf, flags=flags)
        assert count == nt and rows_count == nf, (name, flags, count, rows_count)
        assert sorted(set(face.tolist())) == list(range(nf)), (name, flags)
        start = 0
        for i, (_, _, first, n) in enumerate(rows):
            assert first == start, f"{name} flags={flags}: face {i} starts at {first}, expected {start}"
            assert (face[first : first + n] == i).all(), f"{name} flags={flags}: face {i} does not own its triangles"
            start += n
        assert start == nt, f"{name} flags={flags}: face rows cover {start} of {nt} triangles"
        if flags & 2:
            plain = scan(cad, data, flags=flags & ~2)
            assert nt == 2 * plain["triangles"] and nf == plain["faces"], (name, info, plain)
    print(f"  [PASS] cad_faces: rows cover every triangle for {len(cases)} cases (mesh objects, mirror, flip)")


def test_metal_entry_matches_c(cad: LampPlugin, fixtures: str) -> None:
    if not cad.has_metal:
        print(f"  [SKIP] Metal entry point: no Metal device ({cad.metal_init_error})")
        return
    for name, flags in [("boxhole.step", 0), ("boxhole_brep.igs", 1), ("meshbig.3dm", 2)]:
        data = np.fromfile(os.path.join(fixtures, name), dtype=np.uint8)
        info = scan(cad, data, flags=flags)
        assert scan(cad, data, backend="metal", flags=flags) == info, name
        nt, nf = info["triangles"], info["faces"]
        raw, face, count = triangles(cad, data, nt + 5, flags=flags)
        raw_m, face_m, count_m = triangles(cad, data, nt + 5, backend="metal", flags=flags)
        assert count_m == count == nt and raw_m.tobytes() == raw.tobytes() and face_m.tobytes() == face.tobytes(), name
        rows, rows_count = face_rows(cad, data, nf, flags=flags)
        rows_m, rows_count_m = face_rows(cad, data, nf, backend="metal", flags=flags)
        assert rows_count_m == rows_count == nf and rows_m.tobytes() == rows.tobytes(), name
    data = np.fromfile(os.path.join(fixtures, "boxhole.step"), dtype=np.uint8)
    try:
        triangles(cad, data, scan(cad, data)["triangles"] - 1, backend="metal")
    except RuntimeError:
        pass
    else:
        raise AssertionError("cad_tris (Metal entry) must refuse a buffer smaller than the mesh")
    assert scan(cad, np.frombuffer(b"not a CAD file", dtype=np.uint8), backend="metal")["status"] == 1
    print("  [PASS] Metal entry point: cad_scan / cad_tris / cad_faces return the same bytes as the C entry point")


def test_feeds_sdf_mesh_bake(cad: LampPlugin, bake_dir: str, fixtures: str) -> None:
    centre, radius = np.array([1.0, 2.0, 3.0]), 2.0
    data = np.fromfile(os.path.join(fixtures, "sphere.3dm"), dtype=np.uint8)
    info = scan(cad, data)
    nt = info["triangles"]
    raw, _, count = triangles(cad, data, nt)
    assert count == nt
    rng = np.random.default_rng(3)
    pts = (centre + rng.uniform(-1.6, 1.6, size=(4000, 3)) * radius).astype(np.float32)
    exact = np.linalg.norm(pts.astype(np.float64) - centre, axis=1) - radius
    chunks = np.arange((nt + 31) // 32, dtype=np.int32)
    with LampPlugin(bake_dir, use_metal=True) as bake:
        tri = raw.view(bake.dtype_for("MeshTri_lay_F32", "metal")).reshape(-1)  # same bytes, no copy
        assert tri.size == nt
        pv = pts.view(bake.dtype_for("Vec3", "metal")).reshape(-1)
        backends = ["c"] + (["metal"] if bake.has_metal else [])
        for backend in backends:
            bufs, _, fault, _ = bake.call(
                "sdf_mesh_eval_f32", {"NP": len(pts), "NT": nt, "NC": chunks.size}, [pv, tri, chunks], [], backend=backend
            )
            phi = np.asarray(bufs[0], dtype=np.float64).ravel()
            err = np.abs(phi - exact)
            assert fault == 0
            assert int(((phi < 0) != (exact < 0)).sum()) == 0, f"{backend}: inside/outside disagrees with the exact sphere"
            # The mesh is within `tolerance` of the sphere; F32 arithmetic adds a little.
            assert err.max() < 1.25 * info["tolerance"] + 2e-5, (backend, err.max(), info["tolerance"])
            print(
                f"  [PASS] sphere.3dm -> cad_tris -> sdf_mesh_eval_f32 ({backend}): max |phi - exact| = {err.max():.2e} "
                f"(mesh tolerance {info['tolerance']:.2e}, {nt} triangles)"
            )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cad-lamp", default=os.path.join(ROOT, "bazel-bin", "lam_cad", "cad_import.lamp"))
    ap.add_argument("--bake-lamp", default=os.path.join(ROOT, "bazel-bin", "lam_sdf_brick", "sdf_mesh_bake.lamp"))
    ap.add_argument("--fixtures", default=os.path.join(ROOT, "lam_cad", "Tests", "CadImportTests", "Fixtures"))
    args = ap.parse_args()
    if sys.platform != "darwin":
        print("SKIP: cad_import.lamp is built for macOS only")
        return 0
    for path in (args.cad_lamp, args.bake_lamp):
        if not os.path.isdir(path):
            print(f"ERROR: {path} not found; run `bazel build //lam_cad:cad_import_lamp //lam_sdf_brick:sdf_mesh_bake_lamp`", file=sys.stderr)
            return 1
    print("Running cad_import.lamp end-to-end checks...")
    with LampPlugin(os.path.abspath(args.cad_lamp), use_metal=True) as cad:
        assert sorted(cad.kernels) == ["cad.cad_faces", "cad.cad_scan", "cad.cad_tris"], sorted(cad.kernels)
        test_scan_all_formats(cad, args.fixtures)
        test_fill_buffers(cad, args.fixtures)
        test_faces_cover_every_triangle(cad, args.fixtures)
        test_metal_entry_matches_c(cad, args.fixtures)
        test_feeds_sdf_mesh_bake(cad, os.path.abspath(args.bake_lamp), args.fixtures)
    print("ALL cad_import.lamp CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
