#!/usr/bin/env python3
"""
Regression and safety tests for `scripts/surface_nets_3d.c` (REVIEW P3).

Verifies:
  1. Clean compilation under `-Wall -Wextra -Werror -O2`.
  2. Normal 3D isosurface extraction, binary mesh layout, index bounds, and PPM output.
  3. Empty field (`alpha = 0`) produces a valid 0-vertex, 0-quad mesh without errors.
  4. Exact quad count on a dense alternating grid (no silent quad drops; exercises dynamic realloc).
  5. > 65,535 vertices fails loudly with non-zero exit and does not write a corrupt mesh.
  6. Truncated input, missing input, and invalid/overflowing dimensions fail cleanly with non-zero exit.
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
SRC_PATH = os.path.join(SCRIPT_DIR, "surface_nets_3d.c")
sys.path.insert(0, SCRIPT_DIR)
from lam_sim import _clang_cmd


def compile_binary(out_bin: str) -> None:
    cmd = _clang_cmd() + ["-Wall", "-Wextra", "-Werror", "-O2", SRC_PATH, "-o", out_bin, "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"clang failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")


def write_grid(path: str, alpha: np.ndarray, speed: np.ndarray) -> None:
    assert alpha.dtype == np.float32 and speed.dtype == np.float32
    assert alpha.shape == speed.shape
    with open(path, "wb") as f:
        np.ascontiguousarray(alpha).tofile(f)
        np.ascontiguousarray(speed).tofile(f)


def parse_mesh(path: str):
    raw = open(path, "rb").read()
    assert len(raw) >= 8, f"Mesh too short: {len(raw)} bytes"
    nv, nq = struct.unpack("<2I", raw[:8])
    expected = 8 + nv * 8 + nq * 8 + nq
    assert len(raw) == expected, f"Expected {expected} bytes for nv={nv}, nq={nq}; got {len(raw)}"
    q_off = 8 + nv * 8
    p_off = q_off + nq * 8
    quads = np.frombuffer(raw, dtype="<u2", offset=q_off, count=nq * 4).reshape(nq, 4)
    planes = np.frombuffer(raw, dtype=np.uint8, offset=p_off, count=nq)
    return nv, nq, quads, planes, raw


def test_normal_extraction_and_ppm(sn_bin: str, tmp: str) -> None:
    nx, ny, nz = 18, 12, 14
    alpha = np.zeros((nx, ny, nz), dtype=np.float32)
    alpha[3:12, 2:10, 2:9] = 1.0
    speed = np.full((nx, ny, nz), 1.5, dtype=np.float32)

    in_path = os.path.join(tmp, "box_in.bin")
    mesh_path = os.path.join(tmp, "box_mesh.bin")
    ppm_path = os.path.join(tmp, "box.ppm")
    write_grid(in_path, alpha, speed)

    res = subprocess.run(
        [
            sn_bin, in_path, str(nx), str(ny), str(nz),
            "0.0", "0.1", "-0.5", "0.1", "0.0", "0.08",
            mesh_path, ppm_path, "-56.0", "TEST HUD 0.50 s",
        ],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, f"Expected success, got rc={res.returncode}: {res.stderr}"

    nv, nq, quads, planes, raw = parse_mesh(mesh_path)
    assert nv > 0 and nq > 0, f"Expected non-empty mesh, got nv={nv}, nq={nq}"
    assert int(quads.max()) < nv, f"Out-of-range quad index {quads.max()} >= nv={nv}"
    assert set(np.unique(planes).tolist()).issubset({0, 1, 2, 3, 4, 5})

    # Verify gen_dambreak_3d_anim.pack_frame_soa_delta accepts the output cleanly
    from gen_dambreak_3d_anim import pack_frame_soa_delta
    p_nv, p_nq, _ = pack_frame_soa_delta(raw)
    assert (p_nv, p_nq) == (nv, nq)

    # Verify PPM output header and exact payload size
    ppm = open(ppm_path, "rb").read()
    hdr = b"P6\n800 450\n255\n"
    assert ppm.startswith(hdr), "PPM header mismatch"
    assert len(ppm) == len(hdr) + 800 * 450 * 3, f"PPM size mismatch: {len(ppm)}"
    print(f"  [PASS] normal extraction + PPM: nv={nv}, nq={nq}")


def test_empty_grid(sn_bin: str, tmp: str) -> None:
    nx, ny, nz = 6, 6, 6
    alpha = np.zeros((nx, ny, nz), dtype=np.float32)
    speed = np.zeros((nx, ny, nz), dtype=np.float32)
    in_path = os.path.join(tmp, "empty_in.bin")
    mesh_path = os.path.join(tmp, "empty_mesh.bin")
    write_grid(in_path, alpha, speed)

    res = subprocess.run(
        [sn_bin, in_path, str(nx), str(ny), str(nz), "0", "0.1", "0", "0.1", "0", "0.1", mesh_path],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, f"Empty grid failed: rc={res.returncode}, stderr={res.stderr}"
    nv, nq, _, _, _ = parse_mesh(mesh_path)
    assert nv == 0 and nq == 0
    print("  [PASS] empty grid: nv=0, nq=0")


def test_no_silent_quad_drops(sn_bin: str, tmp: str) -> None:
    # 3D checkerboard: every cell flips sign across all 3 axes.
    # For nx=ny=nz=20: n_cubes = 19^3 = 6,859 active vertices (< 65,535),
    # and every single interior edge flips sign:
    #   X-edges: (nx-1)*(ny-2)*(nz-2) = 19 * 18 * 18 = 6,156
    #   Y-edges: (nx-2)*(ny-1)*(nz-2) = 18 * 19 * 18 = 6,156
    #   Z-edges: (nx-2)*(ny-2)*(nz-1) = 18 * 18 * 19 = 6,156
    #   Total quads = 18,468 (tests high quad/vert ratio ~2.7x and exact count parity).
    nx, ny, nz = 20, 20, 20
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    alpha = ((ix + iy + iz) % 2).astype(np.float32)
    speed = np.ones((nx, ny, nz), dtype=np.float32)

    in_path = os.path.join(tmp, "checker_in.bin")
    mesh_path = os.path.join(tmp, "checker_mesh.bin")
    write_grid(in_path, alpha, speed)

    res = subprocess.run(
        [sn_bin, in_path, str(nx), str(ny), str(nz), "0", "0.05", "-0.5", "0.05", "0", "0.05", mesh_path],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, f"Checkerboard failed: rc={res.returncode}, stderr={res.stderr}"
    nv, nq, quads, _, _ = parse_mesh(mesh_path)
    expected_nv = (nx - 1) * (ny - 1) * (nz - 1)
    expected_nq = (
        (nx - 1) * (ny - 2) * (nz - 2)
        + (nx - 2) * (ny - 1) * (nz - 2)
        + (nx - 2) * (ny - 2) * (nz - 1)
    )
    assert nv == expected_nv, f"Expected {expected_nv} verts, got {nv}"
    assert nq == expected_nq, f"Expected {expected_nq} quads (no silent drops!), got {nq}"
    assert int(quads.max()) == nv - 1
    print(f"  [PASS] dense checkerboard exact quad count: nv={nv}, nq={nq}")


def test_uint16_vertex_overflow_fails_loudly(sn_bin: str, tmp: str) -> None:
    # 44^3 grid -> 43^3 = 79,507 active cubes (> 65,535 uint16_t index limit!)
    # Also emits 3 * 43 * 42 * 42 = 227,556 quads (verifies dynamic quad realloc works above 65k too).
    nx, ny, nz = 44, 44, 44
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    alpha = ((ix + iy + iz) % 2).astype(np.float32)
    speed = np.ones((nx, ny, nz), dtype=np.float32)

    in_path = os.path.join(tmp, "overflow_in.bin")
    mesh_path = os.path.join(tmp, "overflow_mesh.bin")
    write_grid(in_path, alpha, speed)

    res = subprocess.run(
        [sn_bin, in_path, str(nx), str(ny), str(nz), "0", "0.02", "-0.5", "0.02", "0", "0.02", mesh_path],
        capture_output=True, text=True,
    )
    assert res.returncode != 0, "Expected non-zero exit when n_verts > 65535!"
    assert "65535" in res.stderr or "uint16_t" in res.stderr, f"Unexpected stderr: {res.stderr}"
    assert not os.path.exists(mesh_path), "Refused overflow must not create a corrupt mesh file!"
    print(f"  [PASS] >65535 vertex overflow rejected cleanly (rc={res.returncode}): {res.stderr.strip()}")


def test_truncated_and_invalid_inputs(sn_bin: str, tmp: str) -> None:
    nx, ny, nz = 10, 10, 10
    trunc_path = os.path.join(tmp, "trunc.bin")
    mesh_path = os.path.join(tmp, "trunc_mesh.bin")
    # Write only half of alpha (500 floats instead of 2000 floats)
    with open(trunc_path, "wb") as f:
        np.zeros(500, dtype=np.float32).tofile(f)

    res = subprocess.run(
        [sn_bin, trunc_path, str(nx), str(ny), str(nz), "0", "0.1", "0", "0.1", "0", "0.1", mesh_path],
        capture_output=True, text=True,
    )
    assert res.returncode != 0, "Truncated input must fail non-zero"
    assert "truncated" in res.stderr.lower() or "read" in res.stderr.lower(), f"Unexpected stderr: {res.stderr}"
    assert not os.path.exists(mesh_path)

    # Truncated during speed field (full alpha, partial speed)
    trunc2_path = os.path.join(tmp, "trunc2.bin")
    with open(trunc2_path, "wb") as f:
        np.zeros(nx * ny * nz + 10, dtype=np.float32).tofile(f)
    res2 = subprocess.run(
        [sn_bin, trunc2_path, str(nx), str(ny), str(nz), "0", "0.1", "0", "0.1", "0", "0.1", mesh_path],
        capture_output=True, text=True,
    )
    assert res2.returncode != 0 and "speed" in res2.stderr.lower()

    # Missing file
    res3 = subprocess.run(
        [sn_bin, os.path.join(tmp, "does_not_exist.bin"), "4", "4", "4", "0", "0.1", "0", "0.1", "0", "0.1", mesh_path],
        capture_output=True, text=True,
    )
    assert res3.returncode != 0

    # Invalid dimension (< 2)
    res4 = subprocess.run(
        [sn_bin, trunc_path, "1", "4", "4", "0", "0.1", "0", "0.1", "0", "0.1", mesh_path],
        capture_output=True, text=True,
    )
    assert res4.returncode != 0

    # Huge overflowing dimensions (size_t / INT32_MAX overflow guard)
    res5 = subprocess.run(
        [sn_bin, trunc_path, "1000000", "1000000", "1000000", "0", "0.1", "0", "0.1", "0", "0.1", mesh_path],
        capture_output=True, text=True,
    )
    assert res5.returncode != 0 and "overflow" in res5.stderr.lower()
    print("  [PASS] truncated inputs, missing input, invalid dims, and size_t overflow all rejected cleanly")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="test_sn3d_") as tmp:
        sn_bin = os.path.join(tmp, "surface_nets_3d")
        print("Compiling scripts/surface_nets_3d.c with -Wall -Wextra -Werror -O2...")
        compile_binary(sn_bin)
        print("  [PASS] clean compile with -Wall -Wextra -Werror -O2")
        test_normal_extraction_and_ppm(sn_bin, tmp)
        test_empty_grid(sn_bin, tmp)
        test_no_silent_quad_drops(sn_bin, tmp)
        test_uint16_vertex_overflow_fails_loudly(sn_bin, tmp)
        test_truncated_and_invalid_inputs(sn_bin, tmp)
    print("ALL surface_nets_3d TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
