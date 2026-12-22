#!/usr/bin/env python3
"""
Apple Silicon Metal GPU 3D Visualizer for Laminate C1 Quadratic B-Spline SDF Bricks
(`lam_sdf_brick/sdf_raymarch.lay`).

Supports:
  1. Format-v2 two-level sparse-fine + coarse SDF bricks (`base.json`, `.blocks.bin`, `.pool.bin`,
     `.coarse.bin`) — e.g. all reference & CAD hulls in `validation/bricks/` and Chine exports:
       python3 scripts/render_sdf_craft.py validation/bricks/athena_5365
       python3 scripts/render_sdf_craft.py validation/bricks/athena_5365 --lines --shots studio,lines,cutcells,cutaway,zebra,diag
       python3 scripts/render_sdf_craft.py validation/bricks/wigley_catamaran --demi 0.27 --pitch 1.5 --heave -0.02
       python3 scripts/render_sdf_craft.py validation/bricks/wigley_kajitani --wave-npz wake.npz --adjoint-npz adj.npz --shots studio,adjoint

  2. Legacy 3-component packed dense CSG catamaran (`../network-surface`):
       python3 scripts/render_sdf_craft.py --legacy-catamaran
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import zlib
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
NS_ROOT = os.path.join(os.path.dirname(ROOT), "network-surface")
sys.path.insert(0, SCRIPT_DIR)
from lam_cache import compute_source_digest, user_work_dir
from lam_cli import find_lam_bin
from sdf_brick_py import read_two_level_brick_laminate

CORPUS = os.path.join(ROOT, "lam_sdf_brick", "sdf_raymarch.lay")
BUILD_DIR = user_work_dir("sdf_raymarch_runner")
DEFAULT_OUT_DIR = os.path.join(ROOT, "lam_sdf_brick", "renders")


def _clang_cmd():
    clt = "/Library/Developer/CommandLineTools/usr/bin/clang"
    sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    if os.path.isfile(clt) and os.path.isdir(sdk):
        return [clt, "-isysroot", sdk]
    return ["clang"]


def _runner_digest(lam_bin: str, key: str) -> str:
    return compute_source_digest(lam_bin, CORPUS, key, extra_files=[os.path.abspath(__file__)])


def _needs_rebuild(binary_path: str, digest: str, force: bool = False) -> bool:
    stamp_path = binary_path + ".build_stamp"
    if force or not (os.path.isfile(binary_path) and os.access(binary_path, os.X_OK)):
        return True
    try:
        return open(stamp_path, "r", encoding="utf-8").read().strip() != digest
    except OSError:
        return True


def write_png_rgb(path: str, rgb_u8: np.ndarray):
    """Zero-dependency 24-bit RGB PNG writer using stdlib zlib."""
    h, w, _ = rgb_u8.shape
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(rgb_u8[y].tobytes())
    compressed = zlib.compress(bytes(raw), level=6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def _euler_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float):
    """XYZ intrinsic roll/pitch/yaw (Chine frame: +pitch = bow-up around +Y) -> (qw, qx, qy, qz)."""
    # Note: in Chine frame (-X bow, +Y starboard, +Z up), rotating bow (-X) upward (+Z)
    # is a POSITIVE rotation about +Y (Wait: R_y(th) * (-1, 0, 0) = (-cos, 0, +sin) -> +Z! Yes!).
    cr, sr = math.cos(0.5 * math.radians(roll_deg)), math.sin(0.5 * math.radians(roll_deg))
    cp, sp = math.cos(0.5 * math.radians(pitch_deg)), math.sin(0.5 * math.radians(pitch_deg))
    cy, sy = math.cos(0.5 * math.radians(yaw_deg)), math.sin(0.5 * math.radians(yaw_deg))
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return (qw, qx, qy, qz)


def _rotated_world_aabb(bmin, bmax, pivot, cg, quat):
    """Transforms the 8 body-frame AABB corners by `p_world = cg + R(quat) * (p_body - pivot)`."""
    qw, qx, qy, qz = quat
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    R = np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)
    pv = np.asarray(pivot, dtype=np.float64)
    cg_v = np.asarray(cg, dtype=np.float64)
    corners = np.array([
        [x, y, z]
        for x in (bmin[0], bmax[0])
        for y in (bmin[1], bmax[1])
        for z in (bmin[2], bmax[2])
    ], dtype=np.float64)
    w_corners = cg_v[None, :] + (corners - pv[None, :]) @ R.T
    return w_corners.min(axis=0).tolist(), w_corners.max(axis=0).tolist()


def _aces_srgb_c_helper() -> str:
    return r"""
static inline float _lam_srgb1(float x) {
    if (x < 0.0f) x = 0.0f;
    if (x > 1.0f) x = 1.0f;
    if (x <= 0.0031308f) return 12.92f * x;
    float v = 1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
    return v > 1.0f ? 1.0f : (v < 0.0f ? 0.0f : v);
}
static inline float _lam_aces1(float v) {
    float x = (v > 0.0f ? v : 0.0f) * 1.12f;
    float r = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
    return r > 1.0f ? 1.0f : (r < 0.0f ? 0.0f : r);
}
"""


# =============================================================================
# Two-level format-v2 Metal runner
# =============================================================================

def compile_two_level_runner(force: bool = False) -> str:
    os.makedirs(BUILD_DIR, mode=0o700, exist_ok=True)
    lam_bin = find_lam_bin(ROOT)
    digest = _runner_digest(lam_bin, "render_two_level_sdf")
    runner_bin = os.path.join(BUILD_DIR, "render_two_level_runner")
    if not _needs_rebuild(runner_bin, digest, force=force):
        return runner_bin

    out_dir = os.path.join(BUILD_DIR, "two_level")
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(
        [lam_bin, "compile", "-corpus", CORPUS, "-entry", "render_two_level_sdf", "-out", out_dir],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    bench_m = os.path.join(out_dir, "bench_metal.m")
    src = open(bench_m, "r", encoding="utf-8").read()
    main_idx = src.index("\nint main(")
    body = src[:main_idx]
    pso_names = re.findall(r'newFunctionWithName:@"([^"]+)"', src[main_idx:])
    metal_path = os.path.join(out_dir, "kernel.metal")

    m_sig = re.search(r'static void lam_geom__sdf_raymarch__render_two_level_sdf_metal_run\(([^)]+)\)', body)
    sig_params = m_sig.group(1)

    def _ptype(pname):
        return re.search(rf'([A-Za-z0-9_]+)\s*\*?\s+{pname}\b', sig_params).group(1)

    t_dims = _ptype("in_dims")
    t_geom = _ptype("in_geom")
    t_pose = _ptype("in_pose")
    t_wcfg = _ptype("in_wcfg")
    t_rcfg = _ptype("in_rcfg")

    pso_init = "\n".join(
        f'        psos[{i}] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"{nm}"] error:&err];'
        f' if (!psos[{i}]) {{ fprintf(stderr, "PSO {nm} failed\\n"); return {10 + i}; }}'
        for i, nm in enumerate(pso_names)
    )

    runner_m = os.path.join(BUILD_DIR, "render_two_level_runner.m")
    runner_src = f"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
{body}
{_aces_srgb_c_helper()}

static id<MTLBuffer> _load_f32_buf(id<MTLDevice> dev, const char* path, int32_t count) {{
    NSUInteger nBytes = (NSUInteger)(count > 0 ? count : 1) * 4u;
    id<MTLBuffer> buf = [dev newBufferWithLength:nBytes options:MTLResourceStorageModeShared];
    memset([buf contents], 0, nBytes);
    if (count > 0 && path && strcmp(path, "-") != 0) {{
        FILE* f = fopen(path, "rb");
        if (!f || fread([buf contents], 4, (size_t)count, f) != (size_t)count) {{
            fprintf(stderr, "failed reading %d f32 from %s\\n", count, path);
            if (f) fclose(f);
            return nil;
        }}
        fclose(f);
    }}
    return buf;
}}

// Args: <pool> <P> <slots> <S> <coarse> <C> <dPool|-> <DP> <dCoarse|-> <DC> <waveEta|-> <W> <brick_cfg.txt> <shots.txt>
int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 15) {{ fprintf(stderr, "usage: runner pool P slots S coarse C dPool DP dCoarse DC wave W cfg shots\\n"); return 2; }}
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {{ fprintf(stderr, "No Metal device\\n"); return 3; }}
        NSError* err = nil;
        NSString* mslSrc = [NSString stringWithContentsOfFile:@"{metal_path}" encoding:NSUTF8StringEncoding error:&err];
        if (!mslSrc) return 4;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {{ opts.mathMode = MTLMathModeSafe; opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; }}
        id<MTLLibrary> lib = [dev newLibraryWithSource:mslSrc options:opts error:&err];
        if (!lib) {{ fprintf(stderr, "MTL compile err: %s\\n", [[err localizedDescription] UTF8String]); return 5; }}
        id<MTLComputePipelineState> psos[{len(pso_names)}];
{pso_init}
        id<MTLCommandQueue> q = [dev newCommandQueue];

        int32_t P  = atoi(argv[2]);
        int32_t S  = atoi(argv[4]);
        int32_t C  = atoi(argv[6]);
        int32_t DP = atoi(argv[8]);
        int32_t DC = atoi(argv[10]);
        int32_t W  = atoi(argv[12]);

        id<MTLBuffer> poolBuf    = _load_f32_buf(dev, argv[1], P);
        id<MTLBuffer> slotsBuf   = _load_f32_buf(dev, argv[3], S);
        id<MTLBuffer> coarseBuf  = _load_f32_buf(dev, argv[5], C);
        id<MTLBuffer> dPoolBuf   = _load_f32_buf(dev, argv[7], DP);
        id<MTLBuffer> dCoarseBuf = _load_f32_buf(dev, argv[9], DC);
        id<MTLBuffer> waveBuf    = _load_f32_buf(dev, argv[11], W);
        if (!poolBuf || !slotsBuf || !coarseBuf || !dPoolBuf || !dCoarseBuf || !waveBuf) return 6;

        {t_dims} dims; memset(&dims, 0, sizeof(dims));
        {t_geom} geom; memset(&geom, 0, sizeof(geom));
        {t_pose} pose; memset(&pose, 0, sizeof(pose));
        {t_wcfg} wcfg; memset(&wcfg, 0, sizeof(wcfg));
        FILE* fcfg = fopen(argv[13], "r");
        if (!fcfg) return 9;
        int w_sym = 0, w_act = 0;
        if (fscanf(fcfg,
            "%d %d %d %d %d %d %d %d %d %d %d "
            "%f %f %f %f %f %f %f %f %f %f %f %f %f "
            "%f %f %f %f %f %f %f %f %f %f %f "
            "%d %d %f %f %f %f %f %f %d %d",
            &dims.f_nx, &dims.f_ny, &dims.f_nz, &dims.f_blockSize,
            &dims.f_bdx, &dims.f_bdy, &dims.f_bdz,
            &dims.f_cnx, &dims.f_cny, &dims.f_cnz, &dims.f_symAxis,
            &geom.f_fineOrigin.f_x, &geom.f_fineOrigin.f_y, &geom.f_fineOrigin.f_z,
            &geom.f_fineSpacing.f_x, &geom.f_fineSpacing.f_y, &geom.f_fineSpacing.f_z,
            &geom.f_coarseOrigin.f_x, &geom.f_coarseOrigin.f_y, &geom.f_coarseOrigin.f_z,
            &geom.f_coarseSpacing.f_x, &geom.f_coarseSpacing.f_y, &geom.f_coarseSpacing.f_z,
            &geom.f_symValue,
            &pose.f_cg.f_x, &pose.f_cg.f_y, &pose.f_cg.f_z,
            &pose.f_pivot.f_x, &pose.f_pivot.f_y, &pose.f_pivot.f_z,
            &pose.f_quat.f_wx.f_re, &pose.f_quat.f_wx.f_im, &pose.f_quat.f_yz.f_re, &pose.f_quat.f_yz.f_im,
            &pose.f_demihullOffset,
            &wcfg.f_nx, &wcfg.f_ny, &wcfg.f_originX, &wcfg.f_originY,
            &wcfg.f_dx, &wcfg.f_dy, &wcfg.f_maxAmp, &wcfg.f_ampScale,
            &w_sym, &w_act) != 45) {{
            fprintf(stderr, "brick/wave cfg parse fail\\n");
            return 10;
        }}
        wcfg.f_symY = (uint8_t)w_sym;
        wcfg.f_active = (uint8_t)w_act;
        fclose(fcfg);

        static const float kJitter4[4][2] = {{
            {{0.25f, 0.125f}},
            {{0.875f, 0.25f}},
            {{0.125f, 0.75f}},
            {{0.75f, 0.875f}},
        }};

        FILE* fs = fopen(argv[14], "r");
        int nShots = 0;
        if (!fs || fscanf(fs, "%d", &nShots) != 1) return 11;
        for (int s = 0; s < nShots; s++) {{
            char outRaw[512];
            int w, h, mode, showW, showL, showFl, ssaa;
            float ex, ey, ez, lx, ly, lz, fov;
            float bminx, bminy, bminz, bmaxx, bmaxy, bmaxz;
            float dx, eps, snx, sny, snz, soff, sscale, fband;
            float lineSp, floorZ, adjScale;
            if (fscanf(fs,
                "%511s %d %d %d %f %f %f %f %f %f %f "
                "%f %f %f %f %f %f "
                "%f %f %f %f %f %f %f %f "
                "%d %d %f %d %f %f %d",
                outRaw, &w, &h, &mode,
                &ex, &ey, &ez, &lx, &ly, &lz, &fov,
                &bminx, &bminy, &bminz, &bmaxx, &bmaxy, &bmaxz,
                &dx, &eps, &snx, &sny, &snz, &soff, &sscale, &fband,
                &showW, &showL, &lineSp, &showFl, &floorZ, &adjScale, &ssaa) != 32) {{
                fprintf(stderr, "shot parse fail at %d\\n", s);
                return 12;
            }}
            int32_t Npix = w * h;
            id<MTLBuffer> outBuf = [dev newBufferWithLength:(NSUInteger)Npix * 12u options:MTLResourceStorageModeShared];
            {t_rcfg} rcfg; memset(&rcfg, 0, sizeof(rcfg));
            rcfg.f_width = w; rcfg.f_height = h; rcfg.f_mode = mode;
            rcfg.f_eye.f_x = ex; rcfg.f_eye.f_y = ey; rcfg.f_eye.f_z = ez;
            rcfg.f_lookAt.f_x = lx; rcfg.f_lookAt.f_y = ly; rcfg.f_lookAt.f_z = lz;
            rcfg.f_upHint.f_x = 0.0f; rcfg.f_upHint.f_y = 0.0f; rcfg.f_upHint.f_z = 1.0f;
            rcfg.f_tanHalfFov = fov;
            rcfg.f_boxMin.f_x = bminx; rcfg.f_boxMin.f_y = bminy; rcfg.f_boxMin.f_z = bminz;
            rcfg.f_boxMax.f_x = bmaxx; rcfg.f_boxMax.f_y = bmaxy; rcfg.f_boxMax.f_z = bmaxz;
            rcfg.f_dx = dx; rcfg.f_epsSdf = eps;
            rcfg.f_sliceNormal.f_x = snx; rcfg.f_sliceNormal.f_y = sny; rcfg.f_sliceNormal.f_z = snz;
            rcfg.f_sliceOffset = soff;
            rcfg.f_sceneScale = sscale;
            rcfg.f_fineBand = fband;
            rcfg.f_showWater = (uint8_t)showW;
            rcfg.f_showLines = (uint8_t)showL;
            rcfg.f_lineSpacing = lineSp;
            rcfg.f_showFloor = (uint8_t)showFl;
            rcfg.f_floorZ = floorZ;
            rcfg.f_adjScale = adjScale;

            uint32_t flt = 0u;
            double t0 = CACurrentMediaTime();
            int nPasses = (ssaa >= 4) ? 4 : 1;
            if (nPasses == 1) {{
                rcfg.f_jitterX = 0.5f; rcfg.f_jitterY = 0.5f;
                rcfg.f_outputLinear = 0;
                lam_geom__sdf_raymarch__render_two_level_sdf_metal_run(
                    dev, q, psos, P, S, C, DP, DC, W, Npix,
                    poolBuf, slotsBuf, coarseBuf, dPoolBuf, dCoarseBuf, waveBuf,
                    dims, geom, pose, wcfg, rcfg, outBuf, &flt);
                double ms = (CACurrentMediaTime() - t0) * 1e3;
                printf("shot %d (%s, %dx%d, mode=%d, 1spp): %.2f ms (fault=0x%x)\\n", s, outRaw, w, h, mode, ms, flt);
                FILE* fo = fopen(outRaw, "wb");
                fwrite([outBuf contents], 12, (size_t)Npix, fo);
                fclose(fo);
            }} else {{
                float* accum = (float*)calloc((size_t)Npix * 3u, sizeof(float));
                rcfg.f_outputLinear = 1;
                for (int k = 0; k < 4; k++) {{
                    rcfg.f_jitterX = kJitter4[k][0];
                    rcfg.f_jitterY = kJitter4[k][1];
                    lam_geom__sdf_raymarch__render_two_level_sdf_metal_run(
                        dev, q, psos, P, S, C, DP, DC, W, Npix,
                        poolBuf, slotsBuf, coarseBuf, dPoolBuf, dCoarseBuf, waveBuf,
                        dims, geom, pose, wcfg, rcfg, outBuf, &flt);
                    const float* srcP = (const float*)[outBuf contents];
                    for (size_t i = 0; i < (size_t)Npix * 3u; i++) accum[i] += srcP[i];
                }}
                for (size_t i = 0; i < (size_t)Npix * 3u; i++) {{
                    accum[i] = _lam_srgb1(_lam_aces1(accum[i] * 0.25f));
                }}
                double ms = (CACurrentMediaTime() - t0) * 1e3;
                printf("shot %d (%s, %dx%d, mode=%d, 4spp): %.2f ms (fault=0x%x)\\n", s, outRaw, w, h, mode, ms, flt);
                FILE* fo = fopen(outRaw, "wb");
                fwrite(accum, 12, (size_t)Npix, fo);
                fclose(fo);
                free(accum);
            }}
        }}
        fclose(fs);
        return 0;
    }}
}}
"""
    open(runner_m, "w", encoding="utf-8").write(runner_src)
    subprocess.run(
        _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", runner_m,
                        "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", runner_bin],
        check=True,
    )
    with open(runner_bin + ".build_stamp", "w", encoding="utf-8") as sf:
        sf.write(digest + "\n")
    return runner_bin


def _compute_two_level_bounds(brick: dict, demi: float):
    """Computes tight body-frame AABB, hull center, and dimensions for a format-v2 brick."""
    nx, ny, nz = brick["fine_dims"]
    ox, oy, oz = brick["fine_origin"]
    hx, hy, hz = brick["fine_spacing"]
    sym_axis = brick["sym_axis"]
    sym_val = brick["sym_value"]
    bmin = [ox, oy, oz]
    bmax = [ox + (nx - 1) * hx, oy + (ny - 1) * hy, oz + (nz - 1) * hz]
    if sym_axis in (0, 1, 2):
        half_span = max(bmax[sym_axis] - sym_val, 0.0)
        bmin[sym_axis] = sym_val - half_span - demi
        bmax[sym_axis] = sym_val + half_span + demi
    span = [bmax[i] - bmin[i] for i in range(3)]
    ctr = [0.5 * (bmin[i] + bmax[i]) for i in range(3)]
    return bmin, bmax, span, ctr


def _frame_camera(bmin, bmax, view_dir, aspect: float, tan_fov: float, fill: float = 0.78):
    """Places camera along `view_dir` (from lookAt toward eye) so the AABB fills `fill` of the viewport."""
    look = np.array([0.5 * (bmin[i] + bmax[i]) for i in range(3)], dtype=np.float64)
    vdir = np.asarray(view_dir, dtype=np.float64)
    vdir = vdir / np.linalg.norm(vdir)
    fwd = -vdir
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_hint)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)

    corners = np.array(
        [[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])],
        dtype=np.float64,
    )
    rel = corners - look
    tan_x = tan_fov * aspect * fill
    tan_y = tan_fov * fill
    req_d = 0.1
    for r in rel:
        z_depth = -float(np.dot(r, fwd))
        x_proj = abs(float(np.dot(r, right)))
        y_proj = abs(float(np.dot(r, cam_up)))
        req_d = max(req_d, z_depth + x_proj / tan_x, z_depth + y_proj / tan_y)
    eye = look + vdir * req_d
    return tuple(float(v) for v in eye), tuple(float(v) for v in look)


def _gaussian_blur_1d(arr: np.ndarray, axis: int, sigma: float) -> np.ndarray:
    """Zero-dependency separable 1D Gaussian blur along `axis`."""
    rad = max(1, int(math.ceil(2.5 * sigma)))
    k = np.arange(-rad, rad + 1, dtype=np.float32)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    w /= np.sum(w)
    pad_w = [(0, 0)] * arr.ndim
    pad_w[axis] = (rad, rad)
    padded = np.pad(arr, pad_w, mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    for i, wi in enumerate(w):
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(i, i + arr.shape[axis])
        out += wi * padded[tuple(sl)]
    return out


def _smooth_two_level_adjoint(dpool: np.ndarray, brick: dict, sigma_cells: float) -> np.ndarray:
    """Sobolev-smooths discrete CFD-grid scattered `dPool` impulses into a continuous surface sensitivity field."""
    if sigma_cells <= 0.0:
        return dpool
    nx, ny, nz = brick["fine_dims"]
    B = int(brick["block_size"])
    E = B + 2
    bdx, bdy, bdz = brick["block_dims"]
    slots = brick["slots"]
    n_slots = dpool.size // (E * E * E)
    if n_slots <= 0:
        return dpool
    pool_4d = dpool.reshape((n_slots, E, E, E))

    # Accumulate all block nodes (including aprons) onto padded fine grid `(nx+2, ny+2, nz+2)`
    vol = np.zeros((nx + 2, ny + 2, nz + 2), dtype=np.float32)
    for bx in range(bdx):
        for by in range(bdy):
            for bz in range(bdz):
                s = int(slots[(bx * bdy + by) * bdz + bz])
                if s < 0 or s >= n_slots:
                    continue
                x0, y0, z0 = bx * B, by * B, bz * B
                x1, y1, z1 = min(x0 + E, nx + 2), min(y0 + E, ny + 2), min(z0 + E, nz + 2)
                vol[x0:x1, y0:y1, z0:z1] += pool_4d[s, : x1 - x0, : y1 - y0, : z1 - z0]

    # Separable 3D Gaussian smoothing (continuous across block boundaries!)
    for ax in (0, 1, 2):
        vol = _gaussian_blur_1d(vol, ax, sigma_cells)

    # Gather back into sparse pool layout `(n_slots, E, E, E)`
    out = np.zeros_like(pool_4d)
    for bx in range(bdx):
        for by in range(bdy):
            for bz in range(bdz):
                s = int(slots[(bx * bdy + by) * bdz + bz])
                if s < 0 or s >= n_slots:
                    continue
                x0, y0, z0 = bx * B, by * B, bz * B
                x1, y1, z1 = min(x0 + E, nx + 2), min(y0 + E, ny + 2), min(z0 + E, nz + 2)
                out[s, : x1 - x0, : y1 - y0, : z1 - z0] = vol[x0:x1, y0:y1, z0:z1]
    return out.reshape(-1)


def _load_adjoint_arrays(args, brick: dict, P: int, C: int):
    """Loads optional reverse-mode (dPool, dCoarse) from `.npz` or raw `.bin` files as f32."""
    dpool = None
    dcoarse = None
    if args.adjoint_npz:
        z = np.load(args.adjoint_npz)
        if "dPool" in z:
            dpool = np.asarray(z["dPool"], dtype=np.float32).reshape(-1)
        elif "pool" in z:
            dpool = np.asarray(z["pool"], dtype=np.float32).reshape(-1)
        if "dCoarse" in z:
            dcoarse = np.asarray(z["dCoarse"], dtype=np.float32).reshape(-1)
        elif "coarse" in z:
            dcoarse = np.asarray(z["coarse"], dtype=np.float32).reshape(-1)
    if args.adjoint_pool:
        sz = os.path.getsize(args.adjoint_pool)
        dt = "<f8" if sz == 8 * P else "<f4"
        dpool = np.fromfile(args.adjoint_pool, dtype=dt).astype(np.float32)
    if args.adjoint_coarse:
        sz = os.path.getsize(args.adjoint_coarse)
        dt = "<f8" if sz == 8 * C else "<f4"
        dcoarse = np.fromfile(args.adjoint_coarse, dtype=dt).astype(np.float32)

    if dpool is None and dcoarse is None:
        return "-", 1, "-", 1, 1.0

    if dpool is not None and args.adj_smooth > 0.0:
        dpool = _smooth_two_level_adjoint(dpool, brick, args.adj_smooth)

    dp_path = os.path.join(BUILD_DIR, "adj_dpool.bin")
    dc_path = os.path.join(BUILD_DIR, "adj_dcoarse.bin")
    if dpool is not None:
        dpool.astype("<f4").tofile(dp_path)
        dp_len = int(dpool.size)
    else:
        dp_path, dp_len = "-", 1
    if dcoarse is not None:
        dcoarse.astype("<f4").tofile(dc_path)
        dc_len = int(dcoarse.size)
    else:
        dc_path, dc_len = "-", 1

    if args.adj_scale is not None:
        adj_scale = float(args.adj_scale)
    else:
        arr = dpool if dpool is not None else dcoarse
        nz = np.abs(arr[np.abs(arr) > 1e-10])
        adj_scale = float(np.percentile(nz, 92)) if nz.size > 0 else 1.0
        adj_scale = max(adj_scale, 1e-9)
    return dp_path, dp_len, dc_path, dc_len, adj_scale


def _load_wave_field(args):
    """Loads optional 2D wave elevation heightfield eta(x, y) from `.npz`."""
    if not args.wave_npz:
        return "-", 1, (2, 2, 0.0, 0.0, 1.0, 1.0, 0.01, 1.0, 0, 0)
    z = np.load(args.wave_npz)
    eta = np.asarray(z["eta"], dtype=np.float32)
    if eta.ndim != 2:
        raise ValueError(f"wave_npz 'eta' must be 2D (nx, ny), got shape {eta.shape}")
    nx, ny = eta.shape
    if nx > 65536 or ny > 65536:
        raise ValueError(f"wave_npz 'eta' axis length exceeds 65536 (got {nx}x{ny})")
    ox = float(z["origin_x"])
    oy = float(z["origin_y"])
    dx = float(z["dx"])
    dy = float(z["dy"])
    sym_y = int(bool(int(z["sym_y"]))) if "sym_y" in z else 0
    max_amp = max(float(np.max(np.abs(eta))), 1e-4)
    w_path = os.path.join(BUILD_DIR, "wave_eta.bin")
    eta.reshape(-1).astype("<f4").tofile(w_path)
    return w_path, int(eta.size), (nx, ny, ox, oy, dx, dy, max_amp, float(args.wave_amp_scale), sym_y, 1)


def render_two_level_brick(args):
    os.makedirs(BUILD_DIR, exist_ok=True)
    base_path = args.brick[:-5] if args.brick.endswith(".json") else args.brick
    brick_name = os.path.basename(base_path)
    meta_json = json.load(open(f"{base_path}.json", "r", encoding="utf-8"))
    brick = read_two_level_brick_laminate(base_path)

    bmin, bmax, span, ctr = _compute_two_level_bounds(brick, args.demi)
    L = max(span[0], 0.25)
    B = max(span[1], 0.1)
    D = max(span[2], 0.1)
    h_fine = max(brick["fine_spacing"])
    h_coarse = max(brick["coarse_spacing"])
    eps_brick = float(meta_json.get("epsSdf", 1.7 * h_fine))
    fine_band = float(brick.get("band", 0.0))

    # 6-DOF pose centered at amidships `(ctr[0], 0, 0)` so pitch/roll rotate naturally around midships.
    heave = float(args.heave) - float(args.sink)
    pivot = (ctr[0], 0.0, 0.0)
    cg = (ctr[0], 0.0, heave)
    quat = _euler_to_quat(args.roll, args.pitch, args.yaw)

    # Expand world AABB from the rotated + translated 8 corners of the body AABB (covers roll, pitch, yaw, heave).
    w_bmin, w_bmax = _rotated_world_aabb(bmin, bmax, pivot, cg, quat)
    dx_vox = args.dx if args.dx is not None else max(0.03, min(0.15, 0.020 * L))
    eps_vox = 0.85 * dx_vox
    dx_slice = args.dx if args.dx is not None else max(0.015, min(0.12, max(eps_brick / 0.85, 0.015 * L)))
    eps_slice = eps_brick if args.dx is None else 0.85 * dx_slice

    pad_x = max(2.0 * dx_vox, 0.05 * L)
    pad_y = max(2.5 * dx_vox, 0.12 * max(B, 0.25 * L))
    pad_z = max(2.5 * dx_vox, 0.12 * max(D, 0.20 * L))
    box_min = [w_bmin[0] - pad_x, w_bmin[1] - pad_y, w_bmin[2] - pad_z]
    box_max = [w_bmax[0] + pad_x, w_bmax[1] + pad_y, w_bmax[2] + pad_z]

    W_px, H_px = args.width, args.height
    tan_fov = math.tan(math.radians(args.fov))
    aspect = W_px / float(H_px)

    axis_map = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    s_norm = axis_map[args.slice_axis]
    default_soff = {"x": ctr[0], "y": ctr[1], "z": 0.0}[args.slice_axis]
    s_off = args.slice_offset if args.slice_offset is not None else default_soff

    cut_bmin = list(bmin)
    cut_bmax = list(bmax)
    if args.slice_axis == "x":
        cut_bmin[0] = max(cut_bmin[0], s_off)
    elif args.slice_axis == "y":
        cut_bmin[1] = max(cut_bmin[1], s_off)
    elif args.slice_axis == "z":
        cut_bmin[2] = max(cut_bmin[2], s_off)

    # Frame slightly wider when dynamic Kelvin wake is active so the trailing wave pattern is visible!
    wave_bmin = list(bmin)
    wave_bmax = list(bmax)
    if args.wave_npz:
        wave_bmax[0] += 1.05 * L
        wave_bmin[1] -= 0.42 * L
        wave_bmax[1] += 0.42 * L

    eye_studio, look_studio = _frame_camera(wave_bmin if args.wave_npz else bmin, wave_bmax if args.wave_npz else bmax,
                                            (-0.56, 0.56, 0.42 if args.wave_npz else 0.26), aspect, tan_fov, fill=0.76)
    eye_wake, look_wake = _frame_camera(wave_bmin, wave_bmax, (0.58, 0.52, 0.46), aspect, tan_fov, fill=0.78)
    # Close-in sea-level chase-boat view looking across the bow stem, bow wave, and starboard flare.
    eye_bow = (
        bmin[0] - 0.26 * L,
        bmax[1] + max(0.18 * L, 0.85 * B),
        max(0.055 * L, 0.72 * max(bmax[2], 0.05)),
    )
    look_bow = (bmin[0] + 0.26 * L, 0.0, 0.15 * bmax[2])
    eye_aft, look_aft = _frame_camera(bmin, bmax, (0.66, 0.44, 0.28), aspect, tan_fov, fill=0.78)
    eye_vox, look_vox = _frame_camera(bmin, bmax, (-0.62, 0.48, 0.30), aspect, tan_fov, fill=0.76)
    eye_cut, look_cut = _frame_camera(cut_bmin, cut_bmax, (-0.62, 0.48, 0.28), aspect, tan_fov, fill=0.74)
    eye_zebra, look_zebra = _frame_camera(bmin, bmax, (-0.64, 0.46, 0.24), aspect, tan_fov, fill=0.78)
    eye_diag, look_diag = _frame_camera(bmin, bmax, (-0.64, 0.46, 0.26), aspect, tan_fov, fill=0.78)
    eye_adj, look_adj = _frame_camera(bmin, bmax, (-0.64, 0.48, 0.22), aspect, tan_fov, fill=0.78)

    line_sp = args.line_spacing if args.line_spacing is not None else max(0.05, 0.10 * L)
    floor_z = bmin[2] - 0.03 * L
    show_floor_default = 1 if args.floor is None else int(args.floor)
    show_lines_flag = 1 if args.lines else 0

    # (filename, mode, eye, look, dx, eps, sliceN, sliceOff, showWater, showLines, showFloor)
    shot_catalog = {
        "studio": (
            f"{brick_name}_studio.png", 0, eye_studio, look_studio,
            dx_slice, eps_slice, s_norm, s_off,
            1 if args.water is None else int(args.water), show_lines_flag, show_floor_default,
        ),
        "wake": (
            f"{brick_name}_wake.png", 0, eye_wake, look_wake,
            dx_slice, eps_slice, s_norm, s_off,
            1 if args.water is None else int(args.water), show_lines_flag, show_floor_default,
        ),
        "bow": (
            f"{brick_name}_bow.png", 0, eye_bow, look_bow,
            dx_slice, eps_slice, s_norm, s_off,
            1 if args.water is None else int(args.water), show_lines_flag, show_floor_default,
        ),
        "lines": (
            f"{brick_name}_lines.png", 0, eye_studio, look_studio,
            dx_slice, eps_slice, s_norm, s_off,
            1 if args.water is None else int(args.water), 1, show_floor_default,
        ),
        "aft": (
            f"{brick_name}_aft.png", 0, eye_aft, look_aft,
            dx_slice, eps_slice, s_norm, s_off,
            1 if args.water is None else int(args.water), show_lines_flag, show_floor_default,
        ),
        "cutcells": (
            f"{brick_name}_cutcells.png", 1, eye_vox, look_vox,
            dx_vox, eps_vox, s_norm, s_off,
            0 if args.water is None else int(args.water), 0, show_floor_default,
        ),
        "cutaway": (
            f"{brick_name}_cutaway.png", 2, eye_cut, look_cut,
            dx_slice, eps_slice, s_norm, s_off,
            0 if args.water is None else int(args.water), 0, show_floor_default,
        ),
        "zebra": (
            f"{brick_name}_zebra.png", 3, eye_zebra, look_zebra,
            dx_slice, eps_slice, s_norm, s_off,
            0 if args.water is None else int(args.water), 0, show_floor_default,
        ),
        "diag": (
            f"{brick_name}_diag.png", 4, eye_diag, look_diag,
            dx_slice, eps_slice, s_norm, s_off,
            0 if args.water is None else int(args.water), 0, show_floor_default,
        ),
        "adjoint": (
            f"{brick_name}_adjoint.png", 5, eye_adj, look_adj,
            dx_slice, eps_slice, s_norm, s_off,
            0 if args.water is None else int(args.water), show_lines_flag, show_floor_default,
        ),
    }

    req_shots = [s.strip() for s in args.shots.split(",") if s.strip()]
    custom_eye = tuple(float(v) for v in args.eye.split(",")) if args.eye else None
    custom_look = tuple(float(v) for v in args.look.split(",")) if args.look else None
    shots = []
    for s in req_shots:
        if s not in shot_catalog:
            raise SystemExit(f"Unknown shot '{s}'. Valid choices: {', '.join(shot_catalog.keys())}")
        entry = list(shot_catalog[s])
        if custom_eye is not None:
            entry[2] = custom_eye
        if custom_look is not None:
            entry[3] = custom_look
        shots.append(tuple(entry))

    dp_path, dp_len, dc_path, dc_len, adj_scale = _load_adjoint_arrays(
        args, brick, len(brick["pool_f32"]), len(brick["coarse_f32"]),
    )
    w_path, w_len, w_tuple = _load_wave_field(args)

    runner_bin = compile_two_level_runner(force=args.rebuild)

    cfg_txt = os.path.join(BUILD_DIR, f"{brick_name}_cfg.txt")
    with open(cfg_txt, "w", encoding="utf-8") as f:
        nx, ny, nz = brick["fine_dims"]
        bdx, bdy, bdz = brick["block_dims"]
        cnx, cny, cnz = brick["coarse_dims"]
        fox, foy, foz = brick["fine_origin"]
        fhx, fhy, fhz = brick["fine_spacing"]
        cox, coy, coz = brick["coarse_origin"]
        chx, chy, chz = brick["coarse_spacing"]
        wnx, wny, wox, woy, wdx, wdy, wmax, wasc, wsym, wact = w_tuple
        f.write(
            f"{nx} {ny} {nz} {brick['block_size']} {bdx} {bdy} {bdz} {cnx} {cny} {cnz} {brick['sym_axis']} "
            f"{fox} {foy} {foz} {fhx} {fhy} {fhz} {cox} {coy} {coz} {chx} {chy} {chz} {brick['sym_value']} "
            f"{cg[0]} {cg[1]} {cg[2]} {pivot[0]} {pivot[1]} {pivot[2]} "
            f"{quat[0]} {quat[1]} {quat[2]} {quat[3]} {args.demi} "
            f"{wnx} {wny} {wox} {woy} {wdx} {wdy} {wmax} {wasc} {wsym} {wact}\n"
        )

    shots_txt = os.path.join(BUILD_DIR, f"{brick_name}_shots.txt")
    with open(shots_txt, "w", encoding="utf-8") as f:
        f.write(f"{len(shots)}\n")
        for fname, mode, eye, lk, dx_s, eps_s, sn, so, sw, sl, sfl in shots:
            raw_p = os.path.join(BUILD_DIR, fname.replace(".png", ".raw"))
            f.write(
                f"{raw_p} {W_px} {H_px} {mode} "
                f"{eye[0]} {eye[1]} {eye[2]} {lk[0]} {lk[1]} {lk[2]} {tan_fov} "
                f"{box_min[0]} {box_min[1]} {box_min[2]} {box_max[0]} {box_max[1]} {box_max[2]} "
                f"{dx_s} {eps_s} {sn[0]} {sn[1]} {sn[2]} {so} {L} {fine_band} "
                f"{sw} {sl} {line_sp} {sfl} {floor_z} {adj_scale} {args.ssaa}\n"
            )

    if args.build_only:
        print(f"Built Metal two-level SDF raymarcher for {brick_name} (L={L:.3f} m, h_fine={h_fine*1e3:.1f} mm, h_coarse={h_coarse*1e3:.1f} mm)")
        return

    res = subprocess.run(
        [
            runner_bin,
            f"{base_path}.pool.bin", str(len(brick["pool_f32"])),
            f"{base_path}.blocks.bin", str(len(brick["slots"])),
            f"{base_path}.coarse.bin", str(len(brick["coarse_f32"])),
            dp_path, str(dp_len),
            dc_path, str(dc_len),
            w_path, str(w_len),
            cfg_txt,
            shots_txt,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    print(res.stdout.strip())

    out_dir = args.out_dir or os.path.join(DEFAULT_OUT_DIR, brick_name)
    os.makedirs(out_dir, exist_ok=True)
    for fname, *_ in shots:
        raw_p = os.path.join(BUILD_DIR, fname.replace(".png", ".raw"))
        arr = np.fromfile(raw_p, dtype=np.float32).reshape((H_px, W_px, 3))
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        out_png = os.path.join(out_dir, fname)
        write_png_rgb(out_png, u8)
        print(f"Saved {out_png} ({os.path.getsize(out_png)/1024:.1f} KB)")


# =============================================================================
# Legacy 3-component packed dense CSG catamaran (`../network-surface`)
# =============================================================================

def bake_3comp_catamaran_atlas(atlas_bin_path: str):
    """Bakes demihull + arched bridgedeck tunnel + recessed cockpit from `network-surface`."""
    js = f"""
import fs from "node:fs";
import * as ns from {json.dumps(os.path.join(NS_ROOT, "dist", "index.js"))};
import {{ HULL_ZOO }} from {json.dumps(os.path.join(NS_ROOT, "zoo.ts"))};

const fam = HULL_ZOO.find((f) => f.id === "warped-planing");
const theta0 = fam.params.map((p) => p.defaultValue);
const model = ns.setupParametricVariationalSurface(fam.buildSpec(theta0));
const surf = model.evaluate(model.baselineTargets).surface;
let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
for (const p of surf.controlPoints) {{
  if (p[0] < minX) minX = p[0];
  if (p[0] > maxX) maxX = p[0];
  if (p[2] < minZ) minZ = p[2];
  if (p[2] > maxZ) maxZ = p[2];
}}
const scale = 0.45;
const cx = 0.5 * (minX + maxX);
const zWl = minZ + 0.42 * (maxZ - minZ);
const hullCps = surf.controlPoints.map((p) => [(p[0] - cx) * scale, p[1] * scale, (p[2] - zWl) * scale]);
const hullSurf = ns.createBSplineSurface(surf.uKnots, surf.vKnots, surf.nu, surf.nv, hullCps, surf.creases);
const hullBrick = ns.createSolidSDF(hullSurf).bakeBrick({{ spacing: 0.015, padding: 0.14, epsSdf: 0.0425, narrowBand: 0.20 }});

function makeBoxyBridge(x0, x1, yMax, zBotCenter, zBotEdge, zTop, bowLiftMax = 0.018) {{
  const uVals = [0, 0.25, 0.5, 0.75, 1.0];
  const vVals = [0, 0.25, 0.5, 0.75, 1.0];
  const groups = uVals.map((u, idx) => {{
    const x = x0 + (x1 - x0) * u;
    const samples = [], targets = [];
    const bowLift = u < 0.25 ? bowLiftMax * (1 - u / 0.25) : 0.0;
    for (const v of vVals) {{
      let y, z;
      if (v <= 0.5) {{
        const t = v / 0.5;
        y = yMax * t;
        z = zBotEdge + (zBotCenter - zBotEdge) * (1 - t * t) + bowLift;
      }} else {{
        const t = (v - 0.5) / 0.5;
        y = yMax;
        z = (zBotEdge + bowLift) + (zTop - (zBotEdge + bowLift)) * t;
      }}
      samples.push({{ u, v, weight: 5e6 }});
      targets.push([x, y, z]);
    }}
    return {{ kind: "section", name: "sec_" + idx, samples, targets }};
  }});
  const m = ns.setupParametricVariationalSurface({{
    uSpans: 4, vSpansPerPanel: [2, 2],
    chines: [{{ v: 0.5, mode: "hard" }}],
    symmetry: {{ edge: "v0", axis: 1, value: 0 }},
    groups,
  }});
  return m.evaluate(m.baselineTargets).surface;
}}
const bdBrick = ns.createSolidSDF(makeBoxyBridge(-0.72, 1.08, 0.56, 0.170, 0.048, 0.255, 0.0))
  .bakeBrick({{ spacing: 0.018, padding: 0.14, epsSdf: 0.0425, narrowBand: 0.20 }});
const ckBrick = ns.createSolidSDF(makeBoxyBridge(0.18, 0.92, 0.36, 0.210, 0.210, 0.36, 0.0))
  .bakeBrick({{ spacing: 0.018, padding: 0.12, epsSdf: 0.0425, narrowBand: 0.18 }});

const f0 = hullBrick.toFloat32Coeffs();
const f1 = bdBrick.toFloat32Coeffs();
const f2 = ckBrick.toFloat32Coeffs();
const atlas = new Float32Array(f0.length + f1.length + f2.length);
atlas.set(f0, 0);
atlas.set(f1, f0.length);
atlas.set(f2, f0.length + f1.length);
fs.writeFileSync({json.dumps(atlas_bin_path)}, Buffer.from(atlas.buffer, atlas.byteOffset, atlas.byteLength));

console.log(JSON.stringify({{
  totalCoeffs: atlas.length,
  comps: [
    {{ offset: 0, dims: [hullBrick.nx, hullBrick.ny, hullBrick.nz], origin: hullBrick.origin, spacing: hullBrick.spacing, csgOp: 0, demiOff: 0.52, smoothK: 0.0, active: 1 }},
    {{ offset: f0.length, dims: [bdBrick.nx, bdBrick.ny, bdBrick.nz], origin: bdBrick.origin, spacing: bdBrick.spacing, csgOp: 1, demiOff: 0.0, smoothK: 0.045, active: 1 }},
    {{ offset: f0.length + f1.length, dims: [ckBrick.nx, ckBrick.ny, ckBrick.nz], origin: ckBrick.origin, spacing: ckBrick.spacing, csgOp: 3, demiOff: 0.0, smoothK: 0.025, active: 1 }},
    {{ offset: 0, dims: [hullBrick.nx, hullBrick.ny, hullBrick.nz], origin: hullBrick.origin, spacing: hullBrick.spacing, csgOp: 0, demiOff: 0.0, smoothK: 0.0, active: 0 }},
  ],
}}));
"""
    proc = subprocess.run(
        ["node", "--import", os.path.join(NS_ROOT, "scripts", "ts-loader.mjs"), "--input-type=module", "-e", js],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def compile_craft_runner(force: bool = False) -> str:
    os.makedirs(BUILD_DIR, mode=0o700, exist_ok=True)
    lam_bin = find_lam_bin(ROOT)
    digest = _runner_digest(lam_bin, "render_sdf_craft")
    runner_bin = os.path.join(BUILD_DIR, "render_runner")
    if not _needs_rebuild(runner_bin, digest, force=force):
        return runner_bin

    out_dir = os.path.join(BUILD_DIR, "raymarch")
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(
        [lam_bin, "compile", "-corpus", CORPUS, "-entry", "render_sdf_craft", "-out", out_dir],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    bench_m = os.path.join(out_dir, "bench_metal.m")
    src = open(bench_m, "r", encoding="utf-8").read()
    main_idx = src.index("\nint main(")
    body = src[:main_idx]
    pso_names = re.findall(r'newFunctionWithName:@"([^"]+)"', src[main_idx:])
    metal_path = os.path.join(out_dir, "kernel.metal")

    m_sig = re.search(r'static void lam_geom__sdf_raymarch__render_sdf_craft_metal_run\(([^)]+)\)', body)
    sig_params = m_sig.group(1)

    def _ptype(pname):
        return re.search(rf'([A-Za-z0-9_]+)\s*\*?\s+{pname}\b', sig_params).group(1)

    t_comps = _ptype("in_comps")
    t_cg = _ptype("in_cg")
    t_quat = _ptype("in_quat")
    t_rcfg = _ptype("in_rcfg")

    pso_init = "\n".join(
        f'        psos[{i}] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"{nm}"] error:&err];'
        f' if (!psos[{i}]) {{ fprintf(stderr, "PSO {nm} failed\\n"); return {10 + i}; }}'
        for i, nm in enumerate(pso_names)
    )

    runner_m = os.path.join(BUILD_DIR, "render_runner.m")
    runner_src = f"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
{body}
{_aces_srgb_c_helper()}

int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 5) {{ fprintf(stderr, "usage\\n"); return 2; }}
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {{ fprintf(stderr, "No Metal device\\n"); return 3; }}
        NSError* err = nil;
        NSString* mslSrc = [NSString stringWithContentsOfFile:@"{metal_path}" encoding:NSUTF8StringEncoding error:&err];
        if (!mslSrc) return 4;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {{ opts.mathMode = MTLMathModeSafe; opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; }}
        id<MTLLibrary> lib = [dev newLibraryWithSource:mslSrc options:opts error:&err];
        if (!lib) {{ fprintf(stderr, "MTL compile err: %s\\n", [[err localizedDescription] UTF8String]); return 5; }}
        id<MTLComputePipelineState> psos[{len(pso_names)}];
{pso_init}
        id<MTLCommandQueue> q = [dev newCommandQueue];

        int32_t B = atoi(argv[2]);
        id<MTLBuffer> atlasBuf = [dev newBufferWithLength:(NSUInteger)B * 4u options:MTLResourceStorageModeShared];
        FILE* fa = fopen(argv[1], "rb");
        if (!fa || fread([atlasBuf contents], 4, (size_t)B, fa) != (size_t)B) {{ fprintf(stderr, "atlas read fail\\n"); return 6; }}
        fclose(fa);

        {t_comps} comps; memset(&comps, 0, sizeof(comps));
        FILE* fc = fopen(argv[3], "r");
        for (int i = 0; i < 4; i++) {{
            int off, nx, ny, nz, sym, op, act;
            float ox, oy, oz, hx, hy, hz, demi, sk;
            if (fscanf(fc, "%d %d %d %d %d %d %f %f %f %f %f %f %f %f %d",
                       &off, &nx, &ny, &nz, &sym, &op, &ox, &oy, &oz, &hx, &hy, &hz, &demi, &sk, &act) != 15) return 7;
            comps.el[i].f_atlasOffset = off;
            comps.el[i].f_nx = nx; comps.el[i].f_ny = ny; comps.el[i].f_nz = nz;
            comps.el[i].f_symAxis = sym; comps.el[i].f_csgOp = op;
            comps.el[i].f_geom.f_origin.f_x = ox; comps.el[i].f_geom.f_origin.f_y = oy; comps.el[i].f_geom.f_origin.f_z = oz;
            comps.el[i].f_geom.f_spacing.f_x = hx; comps.el[i].f_geom.f_spacing.f_y = hy; comps.el[i].f_geom.f_spacing.f_z = hz;
            comps.el[i].f_geom.f_symValue = 0.0f;
            comps.el[i].f_localOffset.f_x = 0.0f; comps.el[i].f_localOffset.f_y = 0.0f; comps.el[i].f_localOffset.f_z = 0.0f;
            comps.el[i].f_demiOff = demi; comps.el[i].f_smoothK = sk; comps.el[i].f_active = (uint8_t)act;
        }}
        fclose(fc);

        {t_cg} cg; cg.f_x = 0.0f; cg.f_y = 0.0f; cg.f_z = 0.0f;
        {t_quat} quat; quat.f_wx.f_re = 1.0f; quat.f_wx.f_im = 0.0f; quat.f_yz.f_re = 0.0f; quat.f_yz.f_im = 0.0f;

        static const float kJitter4[4][2] = {{
            {{0.25f, 0.125f}},
            {{0.875f, 0.25f}},
            {{0.125f, 0.75f}},
            {{0.75f, 0.875f}},
        }};

        FILE* fs = fopen(argv[4], "r");
        int nShots = 0;
        if (fscanf(fs, "%d", &nShots) != 1) return 8;
        for (int s = 0; s < nShots; s++) {{
            char outRaw[512];
            int w, h, mode, showW, showL, ssaa;
            float ex, ey, ez, lx, ly, lz, fov, dx, eps, sliceX;
            if (fscanf(fs, "%511s %d %d %d %f %f %f %f %f %f %f %f %f %f %d %d %d",
                       outRaw, &w, &h, &mode, &ex, &ey, &ez, &lx, &ly, &lz, &fov, &dx, &eps, &sliceX, &showW, &showL, &ssaa) != 17) return 9;
            int32_t Npix = w * h;
            id<MTLBuffer> outBuf = [dev newBufferWithLength:(NSUInteger)Npix * 12u options:MTLResourceStorageModeShared];
            {t_rcfg} rcfg; memset(&rcfg, 0, sizeof(rcfg));
            rcfg.f_width = w; rcfg.f_height = h; rcfg.f_mode = mode;
            rcfg.f_eye.f_x = ex; rcfg.f_eye.f_y = ey; rcfg.f_eye.f_z = ez;
            rcfg.f_lookAt.f_x = lx; rcfg.f_lookAt.f_y = ly; rcfg.f_lookAt.f_z = lz;
            rcfg.f_upHint.f_x = 0.0f; rcfg.f_upHint.f_y = 0.0f; rcfg.f_upHint.f_z = 1.0f;
            rcfg.f_tanHalfFov = fov;
            rcfg.f_boxMin.f_x = -1.65f; rcfg.f_boxMin.f_y = -1.10f; rcfg.f_boxMin.f_z = -0.40f;
            rcfg.f_boxMax.f_x =  1.65f; rcfg.f_boxMax.f_y =  1.10f; rcfg.f_boxMax.f_z =  0.50f;
            rcfg.f_dx = dx; rcfg.f_epsSdf = eps;
            rcfg.f_sliceNormal.f_x = 1.0f; rcfg.f_sliceNormal.f_y = 0.0f; rcfg.f_sliceNormal.f_z = 0.0f;
            rcfg.f_sliceOffset = sliceX;
            rcfg.f_sceneScale = 2.7f;
            rcfg.f_fineBand = 0.0f;
            rcfg.f_showWater = (uint8_t)showW;
            rcfg.f_showLines = (uint8_t)showL;
            rcfg.f_lineSpacing = 0.27f;
            rcfg.f_showFloor = (uint8_t)(showW ? 0 : 1);
            rcfg.f_floorZ = -0.32f;
            rcfg.f_adjScale = 1.0f;

            uint32_t flt = 0u;
            double t0 = CACurrentMediaTime();
            int nPasses = (ssaa >= 4) ? 4 : 1;
            if (nPasses == 1) {{
                rcfg.f_jitterX = 0.5f; rcfg.f_jitterY = 0.5f;
                rcfg.f_outputLinear = 0;
                lam_geom__sdf_raymarch__render_sdf_craft_metal_run(dev, q, psos, B, Npix, atlasBuf, comps, cg, quat, rcfg, outBuf, &flt);
                double ms = (CACurrentMediaTime() - t0) * 1e3;
                printf("shot %d (%s, %dx%d, mode=%d, 1spp): %.2f ms (fault=0x%x)\\n", s, outRaw, w, h, mode, ms, flt);
                FILE* fo = fopen(outRaw, "wb");
                fwrite([outBuf contents], 12, (size_t)Npix, fo);
                fclose(fo);
            }} else {{
                float* accum = (float*)calloc((size_t)Npix * 3u, sizeof(float));
                rcfg.f_outputLinear = 1;
                for (int k = 0; k < 4; k++) {{
                    rcfg.f_jitterX = kJitter4[k][0];
                    rcfg.f_jitterY = kJitter4[k][1];
                    lam_geom__sdf_raymarch__render_sdf_craft_metal_run(dev, q, psos, B, Npix, atlasBuf, comps, cg, quat, rcfg, outBuf, &flt);
                    const float* srcP = (const float*)[outBuf contents];
                    for (size_t i = 0; i < (size_t)Npix * 3u; i++) accum[i] += srcP[i];
                }}
                for (size_t i = 0; i < (size_t)Npix * 3u; i++) {{
                    accum[i] = _lam_srgb1(_lam_aces1(accum[i] * 0.25f));
                }}
                double ms = (CACurrentMediaTime() - t0) * 1e3;
                printf("shot %d (%s, %dx%d, mode=%d, 4spp): %.2f ms (fault=0x%x)\\n", s, outRaw, w, h, mode, ms, flt);
                FILE* fo = fopen(outRaw, "wb");
                fwrite(accum, 12, (size_t)Npix, fo);
                fclose(fo);
                free(accum);
            }}
        }}
        fclose(fs);
        return 0;
    }}
}}
"""
    open(runner_m, "w", encoding="utf-8").write(runner_src)
    subprocess.run(
        _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", runner_m,
                        "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", runner_bin],
        check=True,
    )
    with open(runner_bin + ".build_stamp", "w", encoding="utf-8") as sf:
        sf.write(digest + "\n")
    return runner_bin


def render_legacy_catamaran(args):
    meta_path = os.path.join(BUILD_DIR, "render_meta.json")
    W, H = args.width, args.height
    DX = args.dx if args.dx is not None else 0.05
    EPS = 0.85 * DX
    FOV = math.tan(math.radians(24.0))
    sl = 1 if args.lines else 0

    shots = [
        ("catamaran_tunnel_studio.png", 0, (-2.50, 0.92, 0.27), (0.02, 0.0, 0.05), 0.0, 1),
        ("catamaran_cutcells_3d.png",   1, (-2.38, 1.08, 0.42), (0.05, 0.0, 0.05), -0.15, 0),
        ("catamaran_cutaway_slice.png", 2, (-1.85, 1.18, 0.52), (0.15, 0.0, 0.05), 0.08, 0),
        ("catamaran_cockpit_aft.png",   0, (2.35, 1.10, 0.68), (0.05, 0.0, 0.06), 0.0, 1),
    ]

    if not args.run_only:
        runner_bin = compile_craft_runner(force=args.rebuild)
        atlas_bin = os.path.join(BUILD_DIR, "catamaran_3comp_atlas.bin")
        atlas_info = bake_3comp_catamaran_atlas(atlas_bin)
        comps_txt = os.path.join(BUILD_DIR, "comps.txt")
        with open(comps_txt, "w", encoding="utf-8") as f:
            for c in atlas_info["comps"]:
                f.write(
                    f"{c['offset']} {c['dims'][0]} {c['dims'][1]} {c['dims'][2]} 1 {c['csgOp']} "
                    f"{c['origin'][0]} {c['origin'][1]} {c['origin'][2]} "
                    f"{c['spacing'][0]} {c['spacing'][1]} {c['spacing'][2]} "
                    f"{c['demiOff']} {c['smoothK']} {c['active']}\n"
                )
        shots_txt = os.path.join(BUILD_DIR, "shots.txt")
        with open(shots_txt, "w", encoding="utf-8") as f:
            f.write(f"{len(shots)}\n")
            for fname, mode, eye, look, slx, sw in shots:
                raw_p = os.path.join(BUILD_DIR, fname.replace(".png", ".raw"))
                f.write(
                    f"{raw_p} {W} {H} {mode} {eye[0]} {eye[1]} {eye[2]} "
                    f"{look[0]} {look[1]} {look[2]} {FOV} {DX} {EPS} {slx} {sw} {sl} {args.ssaa}\n"
                )
        meta = {
            "runner": runner_bin,
            "atlas_bin": atlas_bin,
            "total_coeffs": atlas_info["totalCoeffs"],
            "comps_txt": comps_txt,
            "shots_txt": shots_txt,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(meta))
        if args.build_only:
            print(f"Built Metal SDF raymarcher + baked 3-component catamaran atlas ({atlas_info['totalCoeffs']*4/1024:.1f} KB f32)")
            return
    else:
        meta = json.loads(open(meta_path, "r", encoding="utf-8").read())

    res = subprocess.run(
        [meta["runner"], meta["atlas_bin"], str(meta["total_coeffs"]), meta["comps_txt"], meta["shots_txt"]],
        check=True,
        capture_output=True,
        text=True,
    )
    print(res.stdout.strip())

    out_dir = args.out_dir or DEFAULT_OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    for fname, *_ in shots:
        raw_p = os.path.join(BUILD_DIR, fname.replace(".png", ".raw"))
        arr = np.fromfile(raw_p, dtype=np.float32).reshape((H, W, 3))
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        out_png = os.path.join(out_dir, fname)
        write_png_rgb(out_png, u8)
        print(f"Saved {out_png} ({os.path.getsize(out_png)/1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser(description="Apple Metal GPU raymarcher for Laminate SDF bricks.")
    ap.add_argument("brick", nargs="?", default=None, help="Format-v2 two-level brick base path or .json (e.g. validation/bricks/athena_5365)")
    ap.add_argument("--legacy-catamaran", action="store_true", help="Render legacy 3-component network-surface dense CSG catamaran")
    ap.add_argument("--shots", default="studio,lines,cutcells,cutaway,zebra,diag",
                    help="Comma-separated shots: studio,wake,bow,lines,aft,cutcells,cutaway,zebra,diag,adjoint")
    ap.add_argument("--eye", default=None, help="Optional custom camera eye 'x,y,z' in meters")
    ap.add_argument("--look", default=None, help="Optional custom camera lookAt 'x,y,z' in meters")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=600)
    ap.add_argument("--fov", type=float, default=22.0, help="Vertical half-FOV in degrees (default: 22)")
    ap.add_argument("--ssaa", type=int, default=4, choices=[1, 4], help="Linear-HDR rotated-grid supersampling: 1 or 4 (default: 4)")
    ap.add_argument("--demi", type=float, default=0.0, help="Catamaran demihullOffset S/2 in meters (default: 0.0)")
    ap.add_argument("--heave", type=float, default=0.0, help="Vertical heave +Z in meters (default: 0.0)")
    ap.add_argument("--sink", type=float, default=0.0, help="Dynamic sinkage +down in meters (default: 0.0)")
    ap.add_argument("--pitch", type=float, default=0.0, help="Trim/pitch angle in degrees (+bow-up, default: 0.0)")
    ap.add_argument("--roll", type=float, default=0.0, help="Roll/heel angle in degrees (default: 0.0)")
    ap.add_argument("--yaw", type=float, default=0.0, help="Yaw angle in degrees (default: 0.0)")
    ap.add_argument("--lines", action="store_true", help="Enable naval-architecture station/buttock/waterline overlay")
    ap.add_argument("--line-spacing", type=float, default=None, help="Override station line spacing in meters (default: L/10)")
    ap.add_argument("--dx", type=float, default=None, help="Override CFD cut-cell / slice grid spacing dx in meters")
    ap.add_argument("--slice-axis", choices=["x", "y", "z"], default="x", help="Cutaway / voxel split normal axis (default: x)")
    ap.add_argument("--slice-offset", type=float, default=None, help="Cutaway / voxel split plane offset (default: hull center)")
    ap.add_argument("--water", dest="water", action="store_true", default=None, help="Force water surface on")
    ap.add_argument("--no-water", dest="water", action="store_false", help="Force water surface off")
    ap.add_argument("--floor", dest="floor", action="store_true", default=None, help="Force studio drop-shadow floor on when water is off")
    ap.add_argument("--no-floor", dest="floor", action="store_false", help="Disable studio drop-shadow floor")
    ap.add_argument("--wave-npz", default=None, help="Path to 2D wave heightfield .npz (keys: eta, origin_x, origin_y, dx, dy[, sym_y])")
    ap.add_argument("--wave-amp-scale", type=float, default=1.0, help="Visual wave height multiplier (default: 1.0)")
    ap.add_argument("--adjoint-npz", default=None, help="Path to @grad adjoint .npz (keys: dPool, dCoarse)")
    ap.add_argument("--adjoint-pool", default=None, help="Raw f32/f64 binary file for dPool")
    ap.add_argument("--adjoint-coarse", default=None, help="Raw f32/f64 binary file for dCoarse")
    ap.add_argument("--adj-scale", type=float, default=None, help="Override normalization scale for adjoint heat-map")
    ap.add_argument("--adj-smooth", type=float, default=3.5, help="Gaussian smoothing sigma in fine cells for sparse CFD adjoint impulses (0 = raw, default: 3.5)")
    ap.add_argument("--out-dir", default=None, help="Output PNG directory")
    ap.add_argument("--rebuild", action="store_true", help="Force recompile of Laminate Metal runner")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--run-only", action="store_true")
    args = ap.parse_args()

    if args.brick and not args.legacy_catamaran:
        render_two_level_brick(args)
    else:
        render_legacy_catamaran(args)


if __name__ == "__main__":
    main()
