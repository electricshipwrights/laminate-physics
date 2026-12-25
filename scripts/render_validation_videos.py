#!/usr/bin/env python3
"""
Render live Apple Silicon Metal GPU raymarched H.264 MP4 validation videos using
`lam_sdf_brick/sdf_raymarch.lay` (`render_two_level_sdf`) and native macOS AVFoundation.

Produces 4 physics-driven videos directly from live Metal GPU simulations:
  1. `docs/video_hullwave_dtmb5415.mp4`      — DTMB 5415 warship nonlinear Kelvin wake (`lam_hullwave` M6, Fn=0.41)
  2. `docs/video_seakeeping_kcs.mp4`         — KCS container ship in Tokyo 2015 Case 2.10 head waves (`lam_seakeeping`)
  3. `docs/video_seakeeping_fridsma.mp4`     — Fridsma Model A high-speed planing in head waves (`lam_seakeeping`, Fn=1.19)
  4. `docs/video_seakeeping_dtmb5415_roll.mp4` — DTMB 5415 free roll decay (`lam_seakeeping`, Irvine et al. 2004)

Usage:
  python3 scripts/render_validation_videos.py --only kcs,roll,fridsma,dtmb_wake
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
# Resolve bricks from the main repo if running inside a git worktree whose validation/bricks/ has no binaries
MAIN_ROOT = "/Users/avibryant/projects/laminate-physics"
BRICKS_DIR = os.path.join(ROOT, "validation", "bricks")
if not os.path.isfile(os.path.join(BRICKS_DIR, "kcs.json")):
    BRICKS_DIR = os.path.join(MAIN_ROOT, "validation", "bricks")
DOCS_DIR = os.path.join(ROOT, "docs")

sys.path.insert(0, SCRIPT_DIR)
from lam_cache import compute_source_digest, user_work_dir
from lam_cli import find_lam_bin
from lam_sim import _clang_cmd, compile_kernel_modules, parse_schedule
from render_sdf_craft import _aces_srgb_c_helper, _euler_to_quat, _rotated_world_aabb, write_png_rgb
from sdf_brick_py import read_two_level_brick_laminate
import irregular_sea
from run_seakeeping_waves import (
    CELL_FLOATS,
    CORPUS as SK_CORPUS,
    SK6_OUT_FLOATS,
    TAIL_FLOATS,
    compile_craft_sk0_module,
    write_craft_bin,
)
from validate_literature_viscous import INACTIVE_FOIL, SK_SCHEDULE, _shift_brick_origin

G = 9.81
CORPUS_RM = os.path.join(ROOT, "lam_sdf_brick", "sdf_raymarch.lay")
WORK_DIR = user_work_dir("validation_videos")


# =============================================================================
# 1. Metal GPU Raymarcher -> Hardware H.264 MP4 Encoder (AVFoundation)
# =============================================================================

def compile_mp4_raymarcher(force: bool = False) -> str:
    os.makedirs(WORK_DIR, mode=0o700, exist_ok=True)
    lam_bin = find_lam_bin(ROOT)
    digest = compute_source_digest(lam_bin, CORPUS_RM, "render_two_level_mp4_v1", extra_files=[os.path.abspath(__file__)])
    runner_bin = os.path.join(WORK_DIR, "render_two_level_mp4_runner")
    stamp = runner_bin + ".build_stamp"
    if not force and os.path.isfile(runner_bin) and os.access(runner_bin, os.X_OK):
        try:
            if open(stamp, encoding="utf-8").read().strip() == digest:
                return runner_bin
        except OSError:
            pass

    out_dir = os.path.join(WORK_DIR, "two_level_rm")
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(
        [lam_bin, "compile", "-corpus", CORPUS_RM, "-entry", "render_two_level_sdf", "-out", out_dir],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    bench_m = os.path.join(out_dir, "bench_metal.m")
    src = open(bench_m, encoding="utf-8").read()
    main_idx = src.index("\nint main(")
    body = src[:main_idx]
    pso_names = re.findall(r'newFunctionWithName:@"([^"]+)"', src[main_idx:])
    metal_path = os.path.join(out_dir, "kernel.metal")

    m_sig = re.search(r"static void lam_geom__sdf_raymarch__render_two_level_sdf_metal_run\(([^)]+)\)", body)
    sig_params = m_sig.group(1)

    def _ptype(pname):
        return re.search(rf"([A-Za-z0-9_]+)\s*\*?\s+{pname}\b", sig_params).group(1)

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

    runner_m = os.path.join(WORK_DIR, "render_two_level_mp4_runner.m")
    runner_src = f"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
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

// Usage:
//   runner <pool> <P> <slots> <S> <coarse> <C> <cfg.txt> <frames.bin> <wave_frames.bin|-> <W> <dynamic_wave:0|1> <out.mp4> <preview.raw|->
//
// frames.bin layout: N_frames * 24 float32 per frame:
//   [0..2]   pose.cg (x,y,z)
//   [3..5]   pose.pivot (x,y,z)
//   [6..9]   pose.quat (qw,qx,qy,qz)
//   [10]     pose.demihullOffset
//   [11..13] eye (x,y,z)
//   [14..16] lookAt (x,y,z)
//   [17]     tanHalfFov
//   [18..20] boxMin (x,y,z)
//   [21..23] boxMax (x,y,z)
int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 14) {{
            fprintf(stderr, "usage: runner pool P slots S coarse C cfg frames.bin wave.bin W dyn_wave out.mp4 preview.raw\\n");
            return 2;
        }}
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

        int32_t P = atoi(argv[2]);
        int32_t S = atoi(argv[4]);
        int32_t C = atoi(argv[6]);
        int32_t W = atoi(argv[10]);
        int dynWave = atoi(argv[11]);

        id<MTLBuffer> poolBuf    = _load_f32_buf(dev, argv[1], P);
        id<MTLBuffer> slotsBuf   = _load_f32_buf(dev, argv[3], S);
        id<MTLBuffer> coarseBuf  = _load_f32_buf(dev, argv[5], C);
        id<MTLBuffer> dPoolBuf   = _load_f32_buf(dev, "-", 1);
        id<MTLBuffer> dCoarseBuf = _load_f32_buf(dev, "-", 1);
        id<MTLBuffer> waveBuf    = [dev newBufferWithLength:(NSUInteger)(W > 0 ? W : 1) * 4u options:MTLResourceStorageModeShared];
        memset([waveBuf contents], 0, (NSUInteger)(W > 0 ? W : 1) * 4u);
        if (!poolBuf || !slotsBuf || !coarseBuf) return 6;

        {t_dims} dims; memset(&dims, 0, sizeof(dims));
        {t_geom} geom; memset(&geom, 0, sizeof(geom));
        {t_wcfg} wcfg; memset(&wcfg, 0, sizeof(wcfg));
        int width = 640, height = 360, fps = 24, nFrames = 1, ssaa = 4, bitrate = 1400000;
        int w_sym = 0, w_act = 0;
        float sceneScale = 1.0f, fineBand = 0.05f;
        FILE* fcfg = fopen(argv[7], "r");
        if (!fcfg) return 7;
        if (fscanf(fcfg,
            "%d %d %d %d %d %d %d %d %d %d %d "
            "%f %f %f %f %f %f %f %f %f %f %f %f %f "
            "%d %d %f %f %f %f %f %f %d %d "
            "%d %d %d %d %d %d %f %f",
            &dims.f_nx, &dims.f_ny, &dims.f_nz, &dims.f_blockSize,
            &dims.f_bdx, &dims.f_bdy, &dims.f_bdz,
            &dims.f_cnx, &dims.f_cny, &dims.f_cnz, &dims.f_symAxis,
            &geom.f_fineOrigin.f_x, &geom.f_fineOrigin.f_y, &geom.f_fineOrigin.f_z,
            &geom.f_fineSpacing.f_x, &geom.f_fineSpacing.f_y, &geom.f_fineSpacing.f_z,
            &geom.f_coarseOrigin.f_x, &geom.f_coarseOrigin.f_y, &geom.f_coarseOrigin.f_z,
            &geom.f_coarseSpacing.f_x, &geom.f_coarseSpacing.f_y, &geom.f_coarseSpacing.f_z,
            &geom.f_symValue,
            &wcfg.f_nx, &wcfg.f_ny, &wcfg.f_originX, &wcfg.f_originY,
            &wcfg.f_dx, &wcfg.f_dy, &wcfg.f_maxAmp, &wcfg.f_ampScale,
            &w_sym, &w_act,
            &width, &height, &fps, &nFrames, &ssaa, &bitrate, &sceneScale, &fineBand) != 42) {{
            fprintf(stderr, "cfg parse fail\\n");
            return 8;
        }}
        wcfg.f_symY = (uint8_t)w_sym;
        wcfg.f_active = (uint8_t)w_act;
        fclose(fcfg);

        float* frameParams = (float*)malloc((size_t)nFrames * 24u * sizeof(float));
        FILE* ff = fopen(argv[8], "rb");
        if (!ff || fread(frameParams, sizeof(float), (size_t)nFrames * 24u, ff) != (size_t)nFrames * 24u) {{
            fprintf(stderr, "frames.bin read fail\\n");
            return 9;
        }}
        fclose(ff);

        FILE* fw = NULL;
        if (W > 0 && strcmp(argv[9], "-") != 0) {{
            fw = fopen(argv[9], "rb");
            if (!fw) {{ fprintf(stderr, "wave.bin open fail\\n"); return 10; }}
            if (!dynWave) {{
                if (fread([waveBuf contents], 4, (size_t)W, fw) != (size_t)W) {{
                    fprintf(stderr, "static wave.bin read fail\\n");
                    return 11;
                }}
                fclose(fw);
                fw = NULL;
            }}
        }}

        // Setup AVAssetWriter (hardware H.264 MP4)
        NSString* outPath = [NSString stringWithUTF8String:argv[12]];
        [[NSFileManager defaultManager] removeItemAtPath:outPath error:nil];
        NSURL* outUrl = [NSURL fileURLWithPath:outPath];
        AVAssetWriter* writer = [[AVAssetWriter alloc] initWithURL:outUrl fileType:AVFileTypeMPEG4 error:&err];
        if (!writer) {{ fprintf(stderr, "AVAssetWriter err: %s\\n", [[err localizedDescription] UTF8String]); return 12; }}
        writer.shouldOptimizeForNetworkUse = YES;

        NSDictionary* videoSettings = @{{
            AVVideoCodecKey: AVVideoCodecTypeH264,
            AVVideoWidthKey: @(width),
            AVVideoHeightKey: @(height),
            AVVideoCompressionPropertiesKey: @{{
                AVVideoAverageBitRateKey: @(bitrate),
                AVVideoProfileLevelKey: AVVideoProfileLevelH264MainAutoLevel,
                AVVideoMaxKeyFrameIntervalKey: @(fps),
            }},
        }};
        AVAssetWriterInput* input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:videoSettings];
        input.expectsMediaDataInRealTime = NO;
        NSDictionary* bufAttrs = @{{
            (NSString*)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (NSString*)kCVPixelBufferWidthKey: @(width),
            (NSString*)kCVPixelBufferHeightKey: @(height),
        }};
        AVAssetWriterInputPixelBufferAdaptor* adaptor = [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input sourcePixelBufferAttributes:bufAttrs];
        [writer addInput:input];
        if (![writer startWriting]) {{ fprintf(stderr, "startWriting failed: %s\\n", [[writer.error localizedDescription] UTF8String]); return 13; }}
        [writer startSessionAtSourceTime:kCMTimeZero];

        int32_t Npix = width * height;
        id<MTLBuffer> outBuf = [dev newBufferWithLength:(NSUInteger)Npix * 12u options:MTLResourceStorageModeShared];
        float* accum = (float*)calloc((size_t)Npix * 3u, sizeof(float));
        static const float kJitter4[4][2] = {{
            {{0.25f, 0.125f}},
            {{0.875f, 0.25f}},
            {{0.125f, 0.75f}},
            {{0.75f, 0.875f}},
        }};

        int previewIdx = nFrames / 2;
        double tStartAll = CACurrentMediaTime();
        uint32_t fltAll = 0u;

        for (int f = 0; f < nFrames; f++) {{
            if (dynWave && fw) {{
                if (fread([waveBuf contents], 4, (size_t)W, fw) != (size_t)W) {{
                    fprintf(stderr, "dynamic wave read fail at frame %d\\n", f);
                    return 14;
                }}
            }}
            const float* fp = frameParams + (size_t)f * 24u;
            {t_pose} pose; memset(&pose, 0, sizeof(pose));
            pose.f_cg.f_x = fp[0]; pose.f_cg.f_y = fp[1]; pose.f_cg.f_z = fp[2];
            pose.f_pivot.f_x = fp[3]; pose.f_pivot.f_y = fp[4]; pose.f_pivot.f_z = fp[5];
            pose.f_quat.f_wx.f_re = fp[6]; pose.f_quat.f_wx.f_im = fp[7];
            pose.f_quat.f_yz.f_re = fp[8]; pose.f_quat.f_yz.f_im = fp[9];
            pose.f_demihullOffset = fp[10];

            {t_rcfg} rcfg; memset(&rcfg, 0, sizeof(rcfg));
            rcfg.f_width = width; rcfg.f_height = height; rcfg.f_mode = 0;
            rcfg.f_eye.f_x = fp[11]; rcfg.f_eye.f_y = fp[12]; rcfg.f_eye.f_z = fp[13];
            rcfg.f_lookAt.f_x = fp[14]; rcfg.f_lookAt.f_y = fp[15]; rcfg.f_lookAt.f_z = fp[16];
            rcfg.f_upHint.f_x = 0.0f; rcfg.f_upHint.f_y = 0.0f; rcfg.f_upHint.f_z = 1.0f;
            rcfg.f_tanHalfFov = fp[17];
            rcfg.f_boxMin.f_x = fp[18]; rcfg.f_boxMin.f_y = fp[19]; rcfg.f_boxMin.f_z = fp[20];
            rcfg.f_boxMax.f_x = fp[21]; rcfg.f_boxMax.f_y = fp[22]; rcfg.f_boxMax.f_z = fp[23];
            rcfg.f_dx = 0.05f; rcfg.f_epsSdf = 0.0425f;
            rcfg.f_sliceNormal.f_y = 1.0f;
            rcfg.f_sceneScale = sceneScale;
            rcfg.f_fineBand = fineBand;
            rcfg.f_showWater = 1;
            rcfg.f_showLines = 0;
            rcfg.f_showFloor = 0;

            uint32_t flt = 0u;
            int nPasses = (ssaa >= 4) ? 4 : 1;
            const float* srcRgb = (const float*)[outBuf contents];
            if (nPasses == 1) {{
                rcfg.f_jitterX = 0.5f; rcfg.f_jitterY = 0.5f; rcfg.f_outputLinear = 0;
                lam_geom__sdf_raymarch__render_two_level_sdf_metal_run(
                    dev, q, psos, P, S, C, 1, 1, (W > 0 ? W : 1), Npix,
                    poolBuf, slotsBuf, coarseBuf, dPoolBuf, dCoarseBuf, waveBuf,
                    dims, geom, pose, wcfg, rcfg, outBuf, &flt);
                for (int32_t i = 0; i < Npix * 3; i++) accum[i] = srcRgb[i];
            }} else {{
                memset(accum, 0, (size_t)Npix * 3u * sizeof(float));
                rcfg.f_outputLinear = 1;
                for (int p = 0; p < 4; p++) {{
                    rcfg.f_jitterX = kJitter4[p][0]; rcfg.f_jitterY = kJitter4[p][1];
                    lam_geom__sdf_raymarch__render_two_level_sdf_metal_run(
                        dev, q, psos, P, S, C, 1, 1, (W > 0 ? W : 1), Npix,
                        poolBuf, slotsBuf, coarseBuf, dPoolBuf, dCoarseBuf, waveBuf,
                        dims, geom, pose, wcfg, rcfg, outBuf, &flt);
                    for (int32_t i = 0; i < Npix * 3; i++) accum[i] += 0.25f * srcRgb[i];
                }}
                for (int32_t i = 0; i < Npix * 3; i++) accum[i] = _lam_srgb1(_lam_aces1(accum[i]));
            }}
            fltAll |= flt;

            if (f == previewIdx && strcmp(argv[13], "-") != 0) {{
                FILE* fpv = fopen(argv[13], "wb");
                if (fpv) {{
                    uint8_t* rgb = (uint8_t*)malloc((size_t)Npix * 3u);
                    for (int32_t i = 0; i < Npix * 3; i++) {{
                        float v = accum[i];
                        rgb[i] = (uint8_t)(v <= 0.0f ? 0 : (v >= 1.0f ? 255 : (int)(v * 255.0f + 0.5f)));
                    }}
                    fwrite(rgb, 1, (size_t)Npix * 3u, fpv);
                    fclose(fpv);
                    free(rgb);
                }}
            }}

            while (!input.readyForMoreMediaData) {{ [NSThread sleepForTimeInterval:0.002]; }}
            CVPixelBufferRef pbuf = NULL;
            CVReturn cvr = CVPixelBufferPoolCreatePixelBuffer(NULL, adaptor.pixelBufferPool, &pbuf);
            if (cvr != kCVReturnSuccess || !pbuf) {{ fprintf(stderr, "CVPixelBuffer fail %d\\n", cvr); return 15; }}
            CVPixelBufferLockBaseAddress(pbuf, 0);
            uint8_t* base = (uint8_t*)CVPixelBufferGetBaseAddress(pbuf);
            size_t bpr = CVPixelBufferGetBytesPerRow(pbuf);
            for (int y = 0; y < height; y++) {{
                uint8_t* row = base + (size_t)y * bpr;
                const float* sp = accum + (size_t)y * (size_t)width * 3u;
                for (int x = 0; x < width; x++) {{
                    float r = sp[3 * x + 0], g = sp[3 * x + 1], b = sp[3 * x + 2];
                    row[4 * x + 0] = (uint8_t)(b <= 0.0f ? 0 : (b >= 1.0f ? 255 : (int)(b * 255.0f + 0.5f)));
                    row[4 * x + 1] = (uint8_t)(g <= 0.0f ? 0 : (g >= 1.0f ? 255 : (int)(g * 255.0f + 0.5f)));
                    row[4 * x + 2] = (uint8_t)(r <= 0.0f ? 0 : (r >= 1.0f ? 255 : (int)(r * 255.0f + 0.5f)));
                    row[4 * x + 3] = 255;
                }}
            }}
            CVPixelBufferUnlockBaseAddress(pbuf, 0);
            CMTime pts = CMTimeMake(f, fps);
            if (![adaptor appendPixelBuffer:pbuf withPresentationTime:pts]) {{
                fprintf(stderr, "appendPixelBuffer failed at %d: %s\\n", f, [[writer.error localizedDescription] UTF8String]);
                CVPixelBufferRelease(pbuf);
                return 16;
            }}
            CVPixelBufferRelease(pbuf);
        }}

        if (fw) fclose(fw);
        [input markAsFinished];
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [writer finishWritingWithCompletionHandler:^{{ dispatch_semaphore_signal(sem); }}];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        double totalS = CACurrentMediaTime() - tStartAll;
        printf("Rendered %d frames (%dx%d, %dspp) to %s in %.2fs (%.1f ms/frame, fault=0x%x)\\n",
            nFrames, width, height, ssaa, argv[12], totalS, totalS * 1e3 / nFrames, fltAll);
        free(frameParams);
        free(accum);
        return (writer.status == AVAssetWriterStatusCompleted) ? 0 : 17;
    }}
}}
"""
    with open(runner_m, "w", encoding="utf-8") as f:
        f.write(runner_src)
    subprocess.run(
        [*_clang_cmd(), "-O3", "-fobjc-arc", runner_m,
         "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore",
         "-framework", "AVFoundation", "-framework", "CoreMedia", "-framework", "CoreVideo",
         "-lm", "-o", runner_bin],
        check=True,
    )
    with open(stamp, "w", encoding="utf-8") as f:
        f.write(digest)
    return runner_bin


# =============================================================================
# 2. Seakeeping Metal GPU runner with 2D VOF eta(x, y, t) + 6-DOF pose capture
# =============================================================================

def compile_sk_capture_runner(lam_bin: str, nx: int, ny: int, nz: int) -> tuple[str, str]:
    n_cells = nx * ny * nz
    bdir = os.path.join(WORK_DIR, f"sk_cap_{nx}x{ny}x{nz}")
    sk0_dir = os.path.join(bdir, "sk0")
    st_dir = os.path.join(bdir, "stages")
    os.makedirs(bdir, exist_ok=True)
    # Symlink cached compiled Metal stage objects if already built by literature validation
    for legacy_name in [f"lam_lit_seakeeping_{nx}x{ny}x{nz}", "lam_lit_pass2", "lam_lit_viscous"]:
        cand = user_work_dir(legacy_name)
        for sub in [f"sk_{nx}x{ny}x{nz}", ""]:
            base_c = os.path.join(cand, sub) if sub else cand
            for dname, dst_d in [("sk0", sk0_dir), ("stages", st_dir)]:
                src_d = os.path.join(base_c, dname)
                if os.path.isdir(src_d) and not os.path.exists(dst_d):
                    os.symlink(src_d, dst_d)

    unique_stages, sched_pairs = parse_schedule(SK_SCHEDULE)
    sched_flat = [uidx for uidx, rep in sched_pairs for _ in range(rep)]
    n_stages = len(unique_stages)
    sk6_idx = n_stages
    n_disp = len(sched_flat)

    sk0_objs = sorted(o for o in glob.glob(os.path.join(sk0_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))
    if not sk0_objs:
        sk0_objs = compile_craft_sk0_module(lam_bin, n_cells, sk0_dir)["m_objs"]
    st_objs = sorted(o for o in glob.glob(os.path.join(st_dir, "**", "*.o"), recursive=True) if not o.endswith("_c.o"))
    if len(st_objs) < n_stages + 1:
        st_objs = compile_kernel_modules(lam_bin, SK_CORPUS, unique_stages + ["sk6_forces_moments"], n_cells, st_dir)["m_objs"]

    state_floats = n_cells * CELL_FLOATS
    in_floats = state_floats + TAIL_FLOATS
    m_init_decls = "\n".join(f"extern void lam_mod_m_init_{i}(id<MTLDevice>);" for i in range(n_stages + 1))
    m_enc_decls = "\n".join(
        f"extern void lam_mod_m_encode_{i}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);"
        for i in range(n_stages)
    )
    m_red_decl = f"extern void lam_mod_m_reduce_{sk6_idx}(id<MTLDevice>, id<MTLCommandQueue>, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, float*, uint32_t*);"
    m_stage_fns = ["lam_mod_craft_m_encode_0"] + [f"lam_mod_m_encode_{i}" for i in range(1, n_stages)]
    m_init_calls = "\n        ".join(f"lam_mod_m_init_{i}(dev);" for i in range(n_stages + 1))
    sched_str = ", ".join(str(x) for x in sched_flat)

    host_src = f"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

{m_init_decls}
{m_enc_decls}
extern void lam_mod_craft_m_init_0(id<MTLDevice>);
extern void lam_mod_craft_m_0_load(id<MTLDevice>, const char*);
extern void lam_mod_craft_m_encode_0(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
{m_red_decl}

typedef void (*StageFnM)(id<MTLDevice>, id<MTLCommandQueue>, id<MTLCommandBuffer>*, id<MTLComputeCommandEncoder>*, id<MTLBuffer>, int32_t, id<MTLBuffer>, const float*, id<MTLBuffer>, uint32_t*);
static StageFnM kMFns[{n_stages}] = {{ {", ".join(m_stage_fns)} }};
static const int kSchedule[{n_disp}] = {{ {sched_str} }};

// Args: in.bin craft.bin steps dof_mask mass I44 I55 omega_e fz_tare ramp_steps free_step gamma_r cap_start cap_stride eta_out.bin pose_out.csv
int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 17) {{ fprintf(stderr, "usage: cap in craft steps dof m I44 I55 ome fz ramp free gam cap_s cap_d eta.bin pose.csv\\n"); return 2; }}
        const char* in_path = argv[1];
        const char* craft_path = argv[2];
        int steps = atoi(argv[3]);
        int dof_mask = atoi(argv[4]);
        double mass_full = atof(argv[5]);
        double I44_full = atof(argv[6]);
        double I55_full = atof(argv[7]);
        double omega_e = atof(argv[8]);
        double fz_tare = atof(argv[9]);
        int ramp_steps = atoi(argv[10]);
        int free_step = atoi(argv[11]);
        double gamma_r = atof(argv[12]);
        int cap_start = atoi(argv[13]);
        int cap_stride = atoi(argv[14]);
        const char* eta_path = argv[15];
        const char* pose_path = argv[16];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 1;
        {m_init_calls}
        lam_mod_craft_m_init_0(dev);
        lam_mod_craft_m_0_load(dev, craft_path);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> fault_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t*)[fault_buf contents] = 0u;

        size_t bufBytes = (size_t){in_floats} * sizeof(float);
        id<MTLBuffer> bufA = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        float* bA = (float*)[bufA contents];
        float* bB = (float*)[bufB contents];
        FILE* fi = fopen(in_path, "rb");
        if (!fi || fread(bA, sizeof(float), {in_floats}, fi) != {in_floats}) return 3;
        fclose(fi);
        memcpy(bB + {state_floats}, bA + {state_floats}, {TAIL_FLOATS} * sizeof(float));

        float* tailA = bA + {state_floats};
        float* tailB = bB + {state_floats};
        double dt = (double)tailA[3];
        double dx = (double)tailA[4];
        double w_amp_target = (double)tailA[9];
        double water_depth = (double)tailA[14];
        double z_cg = (double)tailA[23], z_cg0 = z_cg;
        double qw0 = (double)tailA[24], qx0 = (double)tailA[25], qy0 = (double)tailA[26], qz0 = (double)tailA[27];
        double roll = 2.0 * atan2(qx0, qw0), pitch = 2.0 * atan2(qy0, qw0), yaw = 2.0 * atan2(qz0, qw0);
        double vz = 0.0, wx = 0.0, wy = 0.0, az_eff = 0.0, ax_eff = 0.0, ay_eff = 0.0;
        double z_lim = 0.45 * (double)tailA[15];
        if (z_lim < 0.25) z_lim = 0.25;

        FILE* fe = (strcmp(eta_path, "-") != 0) ? fopen(eta_path, "wb") : NULL;
        FILE* fp = fopen(pose_path, "w");
        if (!fp) return 4;
        fprintf(fp, "step,t_s,heave_m,roll_deg,pitch_deg,yaw_deg,fx_N,fz_N\\n");
        float* eta_buf = (float*)malloc((size_t)({nx} * {ny}) * sizeof(float));
        uint8_t* solid_col = (uint8_t*)malloc((size_t)({nx} * {ny}));
        float* eta_tmp = (float*)malloc((size_t)({nx} * {ny}) * sizeof(float));

        uint32_t flt = 0u;
        int n_cap = 0;
        for (int step = 0; step < steps; step++) {{
            double t_next = (step + 1) * dt;
            double ramp = (ramp_steps > 0 && step < ramp_steps) ? ((double)(step + 1) / (double)ramp_steps) : 1.0;

            id<MTLCommandBuffer> cmd = nil;
            id<MTLComputeCommandEncoder> enc = nil;
            id<MTLBuffer> src = bufA, dst = bufB;
            for (int d = 0; d < {n_disp}; d++) {{
                kMFns[kSchedule[d]](dev, q, &cmd, &enc, fault_buf, {n_cells}, src, tailA, dst, &flt);
                id<MTLBuffer> tmp = src; src = dst; dst = tmp;
            }}
            if (enc != nil) {{ [enc endEncoding]; enc = nil; }}
            if (cmd != nil) {{ [cmd commit]; [cmd waitUntilCompleted]; }}
            flt |= *(const uint32_t*)[fault_buf contents];
            if (src != bufA) {{
                id<MTLBuffer> tmp = bufA; bufA = bufB; bufB = tmp;
                bA = (float*)[bufA contents]; bB = (float*)[bufB contents];
                tailA = bA + {state_floats}; tailB = bB + {state_floats};
            }}

            float sk6[{SK6_OUT_FLOATS}] = {{0}};
            lam_mod_m_reduce_{sk6_idx}(dev, q, fault_buf, {n_cells}, bufA, tailA, sk6, &flt);
            if (flt != 0u) {{ fprintf(stderr, "FAULT step=%d flt=0x%x\\n", step + 1, flt); return 10; }}

            if (free_step >= 0 && step >= free_step) {{
                if (dof_mask & 4) {{
                    double az_raw = ((double)sk6[4] - fz_tare) / mass_full;
                    az_eff = gamma_r * az_raw + (1.0 - gamma_r) * az_eff;
                    double vz_new = vz + dt * az_eff;
                    z_cg += 0.5 * dt * (vz + vz_new);
                    vz = vz_new;
                    if (z_cg - z_cg0 > z_lim) {{ z_cg = z_cg0 + z_lim; if (vz > 0) vz = 0; }}
                    if (z_cg - z_cg0 < -z_lim) {{ z_cg = z_cg0 - z_lim; if (vz < 0) vz = 0; }}
                }}
                if (dof_mask & 8) {{
                    double ax_raw = (double)sk6[5] / I44_full;
                    ax_eff = gamma_r * ax_raw + (1.0 - gamma_r) * ax_eff;
                    double wx_new = wx + dt * ax_eff;
                    roll += 0.5 * dt * (wx + wx_new);
                    wx = wx_new;
                }}
                if (dof_mask & 16) {{
                    double ay_raw = (double)sk6[6] / I55_full;
                    ay_eff = gamma_r * ay_raw + (1.0 - gamma_r) * ay_eff;
                    double wy_new = wy + dt * ay_eff;
                    pitch += 0.5 * dt * (wy + wy_new);
                    wy = wy_new;
                    if (pitch > 0.65) {{ pitch = 0.65; if (wy > 0) wy = 0; }}
                    if (pitch < -0.65) {{ pitch = -0.65; if (wy < 0) wy = 0; }}
                }}
            }}

            double cr = cos(0.5 * roll), sr = sin(0.5 * roll);
            double cp = cos(0.5 * pitch), sp = sin(0.5 * pitch);
            double cy = cos(0.5 * yaw), sy = sin(0.5 * yaw);
            float vals[34];
            memcpy(vals, tailA, 34 * sizeof(float));
            vals[9]  = (float)(w_amp_target * ramp);
            vals[13] = (float)(omega_e * t_next);
            vals[23] = (float)z_cg;
            vals[24] = (float)(cr * cp * cy + sr * sp * sy);
            vals[25] = (float)(sr * cp * cy - cr * sp * sy);
            vals[26] = (float)(cr * sp * cy + sr * cp * sy);
            vals[27] = (float)(cr * cp * sy - sr * sp * cy);
            vals[30] = (float)vz;
            vals[31] = (float)wx;
            vals[32] = (float)wy;
            memcpy(tailA, vals, 34 * sizeof(float));
            memcpy(tailB, vals, 34 * sizeof(float));

            if (fe && step >= cap_start && ((step - cap_start) % cap_stride == 0)) {{
                // Extract 2D VOF free-surface heightfield eta(ix, iy) and harmonically inpaint solid-pierced columns
                for (int ix = 0; ix < {nx}; ix++) {{
                    for (int iy = 0; iy < {ny}; iy++) {{
                        float h_sum = 0.0f;
                        float max_chi = 0.0f;
                        for (int iz = 1; iz < {nz} - 1; iz++) {{
                            size_t cidx = ((size_t)(ix * {ny} + iy) * {nz} + iz) * {CELL_FLOATS};
                            float a = bA[cidx + 0];
                            float chi = bA[cidx + 4];
                            if (chi > max_chi) max_chi = chi;
                            h_sum += a;
                        }}
                        int idx2 = ix * {ny} + iy;
                        eta_buf[idx2] = (float)(-water_depth + (double)h_sum * dx);
                        solid_col[idx2] = (max_chi > 0.12f || ix == 0 || ix == {nx} - 1 || iy == 0 || iy == {ny} - 1) ? 1 : 0;
                    }}
                }}
                // Copy boundary columns from interior neighbors
                for (int ix = 0; ix < {nx}; ix++) {{
                    eta_buf[ix * {ny} + 0] = eta_buf[ix * {ny} + 1];
                    eta_buf[ix * {ny} + ({ny} - 1)] = eta_buf[ix * {ny} + ({ny} - 2)];
                }}
                for (int iy = 0; iy < {ny}; iy++) {{
                    eta_buf[0 * {ny} + iy] = eta_buf[1 * {ny} + iy];
                    eta_buf[({nx} - 1) * {ny} + iy] = eta_buf[({nx} - 2) * {ny} + iy];
                }}
                // 24 sweeps of harmonic inpainting inside hull footprint so waterline meniscus is artifact-free
                for (int sw = 0; sw < 24; sw++) {{
                    memcpy(eta_tmp, eta_buf, (size_t)({nx} * {ny}) * sizeof(float));
                    for (int ix = 1; ix < {nx} - 1; ix++) {{
                        for (int iy = 1; iy < {ny} - 1; iy++) {{
                            int idx2 = ix * {ny} + iy;
                            if (solid_col[idx2]) {{
                                eta_tmp[idx2] = 0.25f * (eta_buf[(ix - 1) * {ny} + iy] + eta_buf[(ix + 1) * {ny} + iy] +
                                                         eta_buf[ix * {ny} + (iy - 1)] + eta_buf[ix * {ny} + (iy + 1)]);
                            }}
                        }}
                    }}
                    memcpy(eta_buf, eta_tmp, (size_t)({nx} * {ny}) * sizeof(float));
                }}
                fwrite(eta_buf, sizeof(float), (size_t)({nx} * {ny}), fe);
                fprintf(fp, "%d,%.5f,%.6f,%.5f,%.5f,%.5f,%.4f,%.4f\\n",
                    step + 1, t_next, z_cg - z_cg0, roll * 57.2957795, pitch * 57.2957795, yaw * 57.2957795, sk6[2], sk6[4]);
                n_cap++;
            }} else if (!fe) {{
                fprintf(fp, "%d,%.5f,%.6f,%.5f,%.5f,%.5f,%.4f,%.4f\\n",
                    step + 1, t_next, z_cg - z_cg0, roll * 57.2957795, pitch * 57.2957795, yaw * 57.2957795, sk6[2], sk6[4]);
            }}
        }}
        if (fe) fclose(fe);
        fclose(fp);
        free(eta_buf); free(solid_col); free(eta_tmp);
        printf("Captured %d frames over %d steps (fault=0x%x)\\n", n_cap, steps, flt);
        return 0;
    }}
}}
"""
    host_m = os.path.join(bdir, "sk_cap.m")
    host_bin = os.path.join(bdir, "sk_cap")
    prev = open(host_m, encoding="utf-8").read() if os.path.isfile(host_m) else None
    if not os.path.isfile(host_bin) or prev != host_src:
        with open(host_m, "w", encoding="utf-8") as f:
            f.write(host_src)
        subprocess.run(
            [*_clang_cmd(), "-O3", "-ffp-contract=off", "-fobjc-arc", host_m, *sk0_objs, *st_objs,
             "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", host_bin],
            check=True,
        )
    return bdir, host_bin


def _pack_raymarch_and_encode(
    runner_bin: str,
    brick_base: str,
    out_mp4: str,
    preview_png: str,
    frames_meta: list[dict],
    wave_cfg: dict,
    wave_frames_f32: np.ndarray,
    dynamic_wave: bool,
    width: int = 640,
    height: int = 360,
    fps: int = 24,
    ssaa: int = 4,
    bitrate: int = 1600000,
):
    brick = read_two_level_brick_laminate(brick_base)
    pool = brick["pool_f32"]
    slots = brick["slots"].astype(np.int32)
    coarse = brick["coarse_f32"]
    fo, fs, fd = brick["fine_origin"], brick["fine_spacing"], brick["fine_dims"]
    bmin_b = [float(fo[0]), float(fo[1]), float(fo[2])]
    bmax_b = [float(fo[0] + (fd[0] - 1) * fs[0]), float(fo[1] + (fd[1] - 1) * fs[1]), float(fo[2] + (fd[2] - 1) * fs[2])]
    if brick["sym_axis"] == 1:
        bmin_b[1] = 2.0 * float(brick["sym_value"]) - bmax_b[1]
    elif brick["sym_axis"] == 0:
        bmin_b[0] = 2.0 * float(brick["sym_value"]) - bmax_b[0]
    b_len = max(bmax_b[0] - bmin_b[0], bmax_b[1] - bmin_b[1], bmax_b[2] - bmin_b[2])
    h_fine = max(fs)
    fine_band = float(brick.get("band", 0.0) or 4.0 * h_fine)

    tag = os.path.splitext(os.path.basename(out_mp4))[0]
    wdir = os.path.join(WORK_DIR, f"pack_{tag}")
    os.makedirs(wdir, exist_ok=True)
    pool_p = os.path.join(wdir, "pool.bin"); pool.tofile(pool_p)
    slots_p = os.path.join(wdir, "slots.bin"); slots.tofile(slots_p)
    coarse_p = os.path.join(wdir, "coarse.bin"); coarse.tofile(coarse_p)
    wave_p = os.path.join(wdir, "wave.bin"); wave_frames_f32.astype(np.float32).tofile(wave_p)

    # Pack frames.bin (24 float32 per frame)
    farr = np.zeros((len(frames_meta), 24), dtype=np.float32)
    for i, fm in enumerate(frames_meta):
        cg = fm["cg"]; pv = fm["pivot"]; q = fm["quat"]
        w_min, w_max = _rotated_world_aabb(bmin_b, bmax_b, pv, cg, q)
        pad = 0.08 * b_len
        farr[i, 0:3] = cg
        farr[i, 3:6] = pv
        farr[i, 6:10] = q
        farr[i, 10] = fm.get("demi", 0.0)
        farr[i, 11:14] = fm["eye"]
        farr[i, 14:17] = fm["look"]
        farr[i, 17] = fm.get("tan_half_fov", 0.34)
        farr[i, 18:21] = [w_min[0] - pad, w_min[1] - pad, w_min[2] - pad]
        farr[i, 21:24] = [w_max[0] + pad, w_max[1] + pad, w_max[2] + pad]
    frames_p = os.path.join(wdir, "frames.bin")
    farr.tofile(frames_p)

    cfg_p = os.path.join(wdir, "cfg.txt")
    with open(cfg_p, "w", encoding="utf-8") as f:
        vals = [
            *brick["fine_dims"], brick["block_size"], *brick["block_dims"], *brick["coarse_dims"], brick["sym_axis"],
            *brick["fine_origin"], *brick["fine_spacing"], *brick["coarse_origin"], *brick["coarse_spacing"], brick["sym_value"],
            wave_cfg["nx"], wave_cfg["ny"], wave_cfg["origin_x"], wave_cfg["origin_y"],
            wave_cfg["dx"], wave_cfg["dy"], wave_cfg["max_amp"], wave_cfg.get("amp_scale", 1.0),
            int(wave_cfg.get("sym_y", False)), int(wave_cfg.get("active", True)),
            width, height, fps, len(frames_meta), ssaa, bitrate, b_len, fine_band,
        ]
        f.write(" ".join(str(v) for v in vals) + "\n")

    prev_raw = os.path.join(wdir, "preview.raw")
    w_len = wave_cfg["nx"] * wave_cfg["ny"]
    cmd = [
        runner_bin, pool_p, str(len(pool)), slots_p, str(len(slots)), coarse_p, str(len(coarse)),
        cfg_p, frames_p, wave_p, str(w_len), "1" if dynamic_wave else "0", out_mp4, prev_raw,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(" ", r.stdout.strip())
    if os.path.isfile(prev_raw):
        rgb = np.fromfile(prev_raw, dtype=np.uint8).reshape(height, width, 3)
        write_png_rgb(preview_png, rgb)


# =============================================================================
# 3. Video Scenarios (100% live Metal GPU physics)
# =============================================================================

def render_seakeeping_video(
    lam_bin: str,
    rm_bin: str,
    name: str,
    brick_name: str,
    nx: int, ny: int, nz: int,
    L: float, B: float, T: float, F: float,
    lcg: float, vcg: float, mass_full: float, kxx: float, kyy: float,
    U: float, dof_mask: int,
    lam_over_L: float | None, amp_m: float,
    init_roll_deg: float, dx_override: float | None,
    gamma_r: float, free_step: int,
    n_video_frames: int, fps: int,
    n_periods_total: float, n_periods_capture: float,
    cam_az_start_deg: float, cam_az_end_deg: float, cam_el_deg: float, cam_dist_L: float,
    wave_amp_scale: float = 1.0,
    look_z_frac: float = 0.0,
):
    print(f"\n=== Rendering {name} ({brick_name}, {nx}x{ny}x{nz}) ===")
    bdir, sk_bin = compile_sk_capture_runner(lam_bin, nx, ny, nz)
    brick_base = os.path.join(BRICKS_DIR, brick_name)
    bk_raw = read_two_level_brick_laminate(brick_base)
    bk_sh = _shift_brick_origin(bk_raw, lcg, vcg)
    craft_path = os.path.join(bdir, f"craft_{name}.bin")
    write_craft_bin(craft_path, bk_sh, [INACTIVE_FOIL] * 4, demi_off=0.0)

    dx = dx_override if dx_override is not None else (L / 50.0)
    water_depth = (24.0 if nz >= 36 else 18.0) * dx
    x_min = -max(62.0 if nx >= 176 else 52.0, (lcg / dx) + 42.0) * dx
    y_min = -(0.5 * ny - 0.5) * dx
    z_min = -water_depth - 0.5 * dx
    eps_sdf = 0.85 * dx
    fn = U / math.sqrt(G * L)
    cfl_fac = 0.14 if fn > 0.6 else 0.24
    dt = min(cfl_fac * dx / max(U, 0.5), 0.012 * math.sqrt(L))

    if lam_over_L is not None and amp_m > 0:
        lam = lam_over_L * L
        w_kx = 2.0 * math.pi / lam
        w_om0 = math.sqrt(G * w_kx * math.tanh(w_kx * water_depth))
        w_ome = w_om0 + w_kx * U
        T_cycle = 2.0 * math.pi / w_ome
        steps_total = int(round(n_periods_total * T_cycle / dt))
        steps_cap = int(round(n_periods_capture * T_cycle / dt))
    else:
        w_kx = w_om0 = w_ome = 0.0
        T_cycle = 2.30  # roll decay cycle
        steps_total = int(round(n_periods_total * T_cycle / dt))
        steps_cap = int(round(n_periods_capture * T_cycle / dt))

    cap_stride = max(1, int(round(steps_cap / n_video_frames)))
    if lam_over_L is None:
        # Roll decay: start capturing immediately on release so the full damped oscillation from phi_0 is shown
        cap_start = free_step
    else:
        cap_start = max(free_step, steps_total - cap_stride * n_video_frames)
    steps_run = cap_start + cap_stride * n_video_frames

    def write_tank(path: str, w_a: float, u_val: float, r0_deg: float):
        ix = np.arange(nx, dtype=np.float64)[:, None, None]
        iy = np.arange(ny, dtype=np.float64)[None, :, None]
        iz = np.arange(nz, dtype=np.float64)[None, None, :]
        x = np.broadcast_to(x_min + ix * dx, (nx, ny, nz)).copy()
        y = np.broadcast_to(y_min + iy * dx, (nx, ny, nz)).copy()
        z = np.broadcast_to(z_min + iz * dx, (nx, ny, nz)).copy()
        bc_x = np.zeros(nx, dtype=np.float64)
        for i in range(nx):
            if i <= 3: bc_x[i] = 1.0
            elif i <= 35: bc_x[i] = ((36.0 - i) / 32.0) ** 2
            elif i >= nx - 4: bc_x[i] = -1.0
            elif i >= nx - 40: bc_x[i] = -(((i - (nx - 41.0)) / 37.0) ** 2)
        bc = np.broadcast_to(bc_x[:, None, None], (nx, ny, nz)).copy()
        bc[:, 0, :] = -1.25; bc[:, ny - 1, :] = -1.25; bc[:, :, 0] = -1.25; bc[:, :, nz - 1] = -2.00
        fl = (bc > -1.125).astype(np.float64)
        sp_out = fl * np.clip(-bc, 0.0, 1.0)
        k_safe = max(abs(w_kx), 1e-4)
        psi = w_kx * x
        cp, sp = np.cos(psi), np.sin(psi)
        eta = w_a * cp + 0.5 * k_safe * (w_a * w_a) * (2.0 * cp * cp - 1.0)
        a_wave = np.clip(0.5 + (eta - z) / dx, 0.0, 1.0)
        a_calm = np.clip(0.5 - z / dx, 0.0, 1.0)
        alpha = ((1.0 - sp_out) * a_wave + sp_out * a_calm) * fl
        zw = np.minimum(z - eta, 0.0)
        sz = np.clip(zw + water_depth, 0.0, water_depth)
        kh_safe = max(k_safe * water_depth, 0.05)
        ep = np.exp(k_safe * (sz - water_depth))
        em = np.exp(-k_safe * (sz + water_depth))
        e0 = math.exp(-2.0 * kh_safe)
        du_w = w_a * w_om0 * ((ep + em) / max(1.0 - e0, 1e-6)) * cp
        w_w = w_a * w_om0 * ((ep - em) / max(1.0 - e0, 1e-6)) * sp
        p_w = a_wave * eta * ((ep + em) / (1.0 + e0)) * (1000.0 * G)

        cells = np.zeros((nx, ny, nz, CELL_FLOATS), dtype=np.float32)
        cells[..., 0] = alpha; cells[..., 1] = 1e-5 * fl; cells[..., 2] = bc
        cells[..., 3] = 1.0; cells[..., 5] = x; cells[..., 6] = y; cells[..., 7] = z
        cells[..., 8] = (u_val + (1.0 - sp_out) * du_w) * fl
        cells[..., 10] = ((1.0 - sp_out) * w_w) * fl
        cells[..., 11] = ((1.0 - sp_out) * p_w) * fl
        cells[..., 12] = cells[..., 11]
        cells[..., 14] = 1.0; cells[..., 15] = 1.0; cells[..., 16] = 1.0
        cells[bc < -1.75, 8] = u_val
        r_rad = math.radians(r0_deg)
        qw, qx = math.cos(0.5 * r_rad), math.sin(0.5 * r_rad)
        cfg31 = [dt, dx, u_val, 1.0, 0.78, 0.42, w_a, w_kx, 0.0, w_om0, 0.0, water_depth, L, B, T, F, 0.0, eps_sdf, 0.0, 0.0, vcg, qw, qx, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        tail = np.array([float(nx), float(ny), float(nz)] + [float(v0) for v0 in cfg31] + irregular_sea.sea_tail_floats(None), dtype=np.float32)
        with open(path, "wb") as fh:
            cells.ravel().tofile(fh); tail.tofile(fh)

    # Rest buoyancy tare
    in_cal = os.path.join(bdir, f"cal_{name}.bin")
    tr_cal = os.path.join(bdir, f"cal_{name}.csv")
    write_tank(in_cal, 0.0, 0.0, 0.0)
    subprocess.run([sk_bin, in_cal, craft_path, "2", "0", str(mass_full), str(mass_full * kxx**2), str(mass_full * kyy**2), "0", "0", "0", "-1", str(gamma_r), "0", "1", "-", tr_cal], check=True, capture_output=True)
    import csv
    with open(tr_cal, encoding="utf-8") as fc:
        fz_tare = float(list(csv.DictReader(fc))[-1]["fz_N"])

    # Live physics + eta capture
    in_run = os.path.join(bdir, f"in_{name}.bin")
    eta_bin = os.path.join(bdir, f"eta_{name}.bin")
    pose_csv = os.path.join(bdir, f"pose_{name}.csv")
    write_tank(in_run, amp_m, U, init_roll_deg)
    t0 = time.time()
    r = subprocess.run(
        [sk_bin, in_run, craft_path, str(steps_run), str(dof_mask), str(mass_full), str(mass_full * kxx**2), str(mass_full * kyy**2),
         str(w_ome), str(fz_tare), "0", str(free_step), str(gamma_r), str(cap_start), str(cap_stride), eta_bin, pose_csv],
        check=True, capture_output=True, text=True,
    )
    print(f"  Sim ({time.time() - t0:.2f}s): {r.stdout.strip()}")

    with open(pose_csv, encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    n_got = len(rows)
    eta_all = np.fromfile(eta_bin, dtype=np.float32).reshape(n_got, nx, ny)
    # Trim inlet/outlet sponge edges
    i0, i1 = 16, nx - 16
    j0, j1 = 2, ny - 2
    eta_crop = eta_all[:, i0:i1, j0:j1].copy()
    # Slight 3x3 spatial smooth on eta for glossy ocean normals without voxel faceting
    for _ in range(2):
        e = eta_crop
        e[:, 1:-1, 1:-1] = (
            0.25 * e[:, 1:-1, 1:-1]
            + 0.125 * (e[:, :-2, 1:-1] + e[:, 2:, 1:-1] + e[:, 1:-1, :-2] + e[:, 1:-1, 2:])
            + 0.0625 * (e[:, :-2, :-2] + e[:, :-2, 2:] + e[:, 2:, :-2] + e[:, 2:, 2:])
        )
    nx_c, ny_c = eta_crop.shape[1], eta_crop.shape[2]
    x_c = x_min + (i0 + np.arange(nx_c, dtype=np.float64)) * dx
    y_c = y_min + (j0 + np.arange(ny_c, dtype=np.float64)) * dx

    # Embed live 3D VOF tank wave field seamlessly into a wide open-ocean patch so narrow tank walls
    # never produce artificial rectangular edges on the ocean surface.
    pad_y = max(0, int(round((3.4 * L - 0.5 * ny_c * dx) / dx)))
    pad_x = max(0, int(round(1.5 * L / dx)))
    nx_w = nx_c + 2 * pad_x
    ny_w = ny_c + 2 * pad_y
    x_w = (x_c[0] - pad_x * dx) + np.arange(nx_w, dtype=np.float64) * dx
    y_w = (y_c[0] - pad_y * dx) + np.arange(ny_w, dtype=np.float64) * dx

    def _cosine_mask(n: int, blend: int) -> np.ndarray:
        m = np.ones(n, dtype=np.float32)
        b = min(blend, n // 3)
        if b > 0:
            t = np.linspace(0.0, math.pi, b, dtype=np.float32)
            ramp = 0.5 * (1.0 - np.cos(t))
            m[:b] = ramp
            m[-b:] = ramp[::-1]
        return m

    wx_in = _cosine_mask(nx_c, 16)[:, None]
    wy_in = _cosine_mask(ny_c, 7)[None, :]
    w_tank_2d = wx_in * wy_in
    wx_out = _cosine_mask(nx_w, max(16, nx_w // 7))[:, None]
    wy_out = _cosine_mask(ny_w, max(16, ny_w // 7))[None, :]
    w_outer_2d = wx_out * wy_out

    eta_wide = np.zeros((n_got, nx_w, ny_w), dtype=np.float32)
    if w_kx > 0.0 and amp_m > 0.0:
        # Exact analytical finite-depth 2nd-order Stokes incident wave matching `seakeeping.lam` (`psi = kx*x - omega_e*t`)
        for k, row in enumerate(rows):
            t_k = float(row["t_s"])
            psi = w_kx * x_w - w_ome * t_k
            cp = np.cos(psi)
            eta_inc_x = (amp_m * cp + 0.5 * w_kx * (amp_m * amp_m) * (2.0 * cp * cp - 1.0)).astype(np.float32)
            field = np.broadcast_to(eta_inc_x[:, None], (nx_w, ny_w)).copy()
            sub_inc = field[pad_x : pad_x + nx_c, pad_y : pad_y + ny_c]
            field[pad_x : pad_x + nx_c, pad_y : pad_y + ny_c] = (
                w_tank_2d * eta_crop[k] + (1.0 - w_tank_2d) * sub_inc
            )
            eta_wide[k] = field * w_outer_2d
    else:
        # Calm water + radiated roll-decay ripples: smoothly fade tank edges into calm ocean
        for k in range(n_got):
            eta_wide[k, pad_x : pad_x + nx_c, pad_y : pad_y + ny_c] = eta_crop[k] * w_tank_2d

    max_amp = float(np.max(np.abs(eta_wide)))
    print(f"  Captured {n_got} frames, tank {nx_c}x{ny_c} -> open ocean {nx_w}x{ny_w}, max |eta| = {max_amp * 1e3:.1f} mm")

    # Build camera + pose trajectory in original brick frame (shifted by -lcg, -vcg so CG is at (0,0,vcg)!)
    frames_meta = []
    pivot = [lcg, 0.0, vcg]
    dist = cam_dist_L * L
    el = math.radians(cam_el_deg)
    for k, row in enumerate(rows):
        u_t = k / max(n_got - 1, 1)
        az = math.radians(cam_az_start_deg + (cam_az_end_deg - cam_az_start_deg) * u_t)
        heave = float(row["heave_m"])
        roll_d = float(row["roll_deg"])
        pitch_d = float(row["pitch_deg"])
        yaw_d = float(row["yaw_deg"])
        # Note: brick's fine_origin is in unshifted coordinates where bow is near x=0 and stern near x=L (or centered);
        # `_shift_brick_origin` shifted fine_origin.x by -lcg and fine_origin.z by -vcg, so in world tank coordinates,
        # the body pivot `pivot = [lcg, 0, vcg]` maps to world `cg = [0, 0, vcg + heave]`!
        cg_world = [0.0, 0.0, vcg + heave]
        look = [0.0, 0.0, look_z_frac * L]
        eye = [
            look[0] + dist * math.cos(el) * math.cos(az),
            look[1] + dist * math.cos(el) * math.sin(az),
            look[2] + dist * math.sin(el),
        ]
        frames_meta.append({
            "cg": cg_world,
            "pivot": pivot,
            "quat": _euler_to_quat(roll_d, pitch_d, yaw_d),
            "eye": eye,
            "look": look,
            "tan_half_fov": 0.34,
        })

    wave_cfg = {
        "nx": nx_w, "ny": ny_w,
        "origin_x": float(x_w[0]),
        "origin_y": float(y_w[0]),
        "dx": dx, "dy": dx,
        "max_amp": max(max_amp, 0.02 * L),
        "amp_scale": wave_amp_scale,
        "sym_y": False, "active": True,
    }
    out_mp4 = os.path.join(DOCS_DIR, f"video_{name}.mp4")
    prev_png = os.path.join(WORK_DIR, f"preview_{name}.png")
    _pack_raymarch_and_encode(rm_bin, brick_base, out_mp4, prev_png, frames_meta, wave_cfg, eta_wide.reshape(-1), dynamic_wave=True, fps=fps)
    print(f"  Wrote {out_mp4} ({os.path.getsize(out_mp4) / 1024:.1f} KB) + {prev_png}")


def _bilinear_resample_2d(xs: np.ndarray, ys: np.ndarray, Z: np.ndarray, xu: np.ndarray, yu: np.ndarray) -> np.ndarray:
    """Fast pure-numpy bilinear interpolation from stretched (xs, ys) to uniform (xu, yu)."""
    ix = np.clip(np.searchsorted(xs, xu) - 1, 0, len(xs) - 2)
    iy = np.clip(np.searchsorted(ys, yu) - 1, 0, len(ys) - 2)
    tx = np.clip((xu - xs[ix]) / np.maximum(xs[ix + 1] - xs[ix], 1e-12), 0.0, 1.0)[:, None]
    ty = np.clip((yu - ys[iy]) / np.maximum(ys[iy + 1] - ys[iy], 1e-12), 0.0, 1.0)[None, :]
    z00 = Z[np.ix_(ix, iy)]
    z10 = Z[np.ix_(ix + 1, iy)]
    z01 = Z[np.ix_(ix, iy + 1)]
    z11 = Z[np.ix_(ix + 1, iy + 1)]
    return ((1.0 - tx) * ((1.0 - ty) * z00 + ty * z01) + tx * ((1.0 - ty) * z10 + ty * z11)).astype(np.float32)


def render_hullwave_dtmb5415_video(lam_bin: str, rm_bin: str):
    """Render steady nonlinear M6 dry-transom Kelvin wake around DTMB 5415 (Fn=0.41) with smooth orbital camera."""
    print("\n=== Rendering hullwave_dtmb5415 (DTMB 5415 Fn=0.41 nonlinear M6 dry-transom Kelvin wake) ===")
    import validate_hullwave_surface as vhs
    import bake_cad_bricks as bcb
    from hull_sdf_baker import OffsetHull, bake_two_level_brick, write_two_level_brick_laminate

    lib = vhs.build_metal_surface_lib(lam_bin, "/tmp/hw_surface_metal_build")
    spec = bcb.HULLS["dtmb5415"]
    cad_path, _ = bcb.fetch_cad("dtmb5415", spec)
    T_raw = bcb.tessellate(cad_path, spec["sew_tol"], spec["deflection"])
    T_body = bcb.to_body_frame(T_raw, spec)
    h_tbl = 0.016
    x_lo, x_hi = float(T_body[..., 0].min()), float(T_body[..., 0].max())
    z_lo, z_hi = float(T_body[..., 2].min()), float(T_body[..., 2].max())
    xs = np.linspace(x_lo, x_hi, max(16, int(round((x_hi - x_lo) / h_tbl))) + 1)
    zs = np.linspace(z_lo, z_hi, max(16, int(round((z_hi - z_lo) / h_tbl))) + 1)
    hb, _ = bcb.fill_holes(bcb.sample_half_breadth(T_body, xs, zs))
    Lpp = spec["ref"]["lpp_m"]
    x_mid = 0.5 * (xs[0] + xs[-1])
    xs_hw = (x_mid - xs)[::-1].copy()
    hb_hw = hb[::-1, :].copy()
    hull = OffsetHull(xs_hw, zs, hb_hw)
    tris = vhs.make_offset_hull_tris(xs_hw, zs, hb_hw, x_shift=0.0, stride_x=4, stride_z=2)
    brick_hw = bake_two_level_brick(hull, h=0.020, coarse_factor=4)
    # Save HullWave-oriented brick for the raymarcher
    hw_brick_base = os.path.join(WORK_DIR, "dtmb5415_hw_brick")
    write_two_level_brick_laminate(brick_hw, hw_brick_base)

    x, y, sig, h_d, nu_sp = vhs.build_scaled_isotropic_grid(Lpp, delta_over_L=0.02)
    A_wp, _, I_L = vhs.compute_waterplane_props(xs_hw, zs, hb_hw)
    U = 0.41 * math.sqrt(G * Lpp)
    sol0 = vhs.MetalSurfaceSteadySolver(lib, x, y, sig, h_d, nu_sp, brick_hw, tris, U=U, use_surface_forces=True)
    sol0.eval_and_precond(np.zeros(sol0.NF), np.zeros(sol0.NF), do_forces=True, do_precond=False)
    mass = 1000.0 * float(sol0.last_hyd[6])
    LCB = float(-sol0.last_hyd[4] / max(sol0.last_hyd[2], 1e-12))
    sol0.close()

    sol = vhs.MetalSurfaceSteadySolver(
        lib, x, y, sig, h_d, nu_sp, brick_hw, tris, U=U,
        xG0=(LCB, 0.0, 0.0), pivot=(LCB, 0.0, 0.0), use_surface_forces=True,
    )
    res = vhs.solve_steady_active_set_anderson(
        sol, free_heave_pitch=True, mass=mass, A_wp=A_wp, I_L=I_L,
        transom_mode="auto", maxiter_inner=35, mixing=0.5,
    )
    sol.close()
    eta_st = res["eta"]
    z_eq, pitch_eq = float(res["z"]), float(res["pitch"])
    print(f"  Converged Fn=0.41: rms={res['rms']:.2e}, z={z_eq*1e2:+.2f}cm, pitch={math.degrees(pitch_eq):+.2f}deg, dry={res['dry_frac']:.2f}, max|eta|={np.max(np.abs(eta_st))*1e3:.1f}mm")

    # Resample stretched nonlinear Kelvin wake onto a crisp uniform grid, then flip X into the
    # high-resolution pre-baked CAD brick frame (`validation/bricks/dtmb5415`, bow at x=0, stern at x=Lpp)
    # so the raymarched hull has the exact silky-smooth CAD sonar dome & flared bow!
    xu_min, xu_max = float(max(x[0], -1.75 * Lpp)), float(min(x[-1], 0.95 * Lpp))
    yu_min, yu_max = float(max(y[0], -1.15 * Lpp)), float(min(y[-1], 1.15 * Lpp))
    nx_u, ny_u = 280, 200
    xu = np.linspace(xu_min, xu_max, nx_u)
    yu = np.linspace(yu_min, yu_max, ny_u)
    eta_u_hw = _bilinear_resample_2d(x, y, eta_st, xu, yu)
    # Flip X: x_world = -x_hw (bow at -Lpp/2, stern & Kelvin wake at +x)
    eta_u = eta_u_hw[::-1, :].copy()
    origin_x_world = -xu_max
    max_amp = float(np.max(np.abs(eta_u)))

    # Smooth 96-frame orbital sweep from starboard bow-quarter around to stern-quarter showing bow wave & Kelvin V
    n_frames = 96
    frames_meta = []
    # In flipped world frame: bow is at -Lpp/2, stern/transom is at +Lpp/2, Kelvin V trails in +x!
    # Unshifted brick `dtmb5415` has bow at ~0 and stern at ~Lpp; pivot=[x_mid - LCB, 0, 0] -> world cg=[-LCB, 0, z_eq]
    for k in range(n_frames):
        u_t = k / max(n_frames - 1, 1)
        s = 0.5 - 0.5 * math.cos(math.pi * u_t)
        # Sweep from azimuth -144 deg (bow-quarter) around to -32 deg (stern-quarter showing full Kelvin V wake!)
        az = math.radians(-144.0 + (-32.0 - (-144.0)) * u_t)
        el = math.radians(16.0 + 7.0 * math.sin(math.pi * u_t))
        dist = (1.26 + 0.16 * s) * Lpp
        look = [0.24 * Lpp * s, 0.0, 0.01 * Lpp]
        eye = [
            look[0] + dist * math.cos(el) * math.cos(az),
            look[1] + dist * math.cos(el) * math.sin(az),
            look[2] + dist * math.sin(el),
        ]
        frames_meta.append({
            "cg": [-LCB, 0.0, z_eq],
            "pivot": [x_mid - LCB, 0.0, 0.0],
            "quat": _euler_to_quat(0.0, -math.degrees(pitch_eq), 0.0),
            "eye": eye,
            "look": look,
            "tan_half_fov": 0.35,
        })

    wave_cfg = {
        "nx": nx_u, "ny": ny_u,
        "origin_x": origin_x_world, "origin_y": yu_min,
        "dx": float(xu[1] - xu[0]), "dy": float(yu[1] - yu[0]),
        "max_amp": max(max_amp, 0.05),
        "amp_scale": 1.65,
        "sym_y": False, "active": True,
    }
    out_mp4 = os.path.join(DOCS_DIR, "video_hullwave_dtmb5415.mp4")
    prev_png = os.path.join(WORK_DIR, "preview_hullwave_dtmb5415.png")
    cad_brick_base = os.path.join(BRICKS_DIR, "dtmb5415")
    _pack_raymarch_and_encode(rm_bin, cad_brick_base, out_mp4, prev_png, frames_meta, wave_cfg, eta_u.reshape(-1), dynamic_wave=False, fps=24)
    print(f"  Wrote {out_mp4} ({os.path.getsize(out_mp4) / 1024:.1f} KB) + {prev_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="kcs,fridsma,roll,dtmb_wake", help="Comma-separated: kcs,fridsma,roll,dtmb_wake")
    args = ap.parse_args()
    targets = {t.strip() for t in args.only.split(",") if t.strip()}
    try:
        lam_bin = find_lam_bin(ROOT)
    except RuntimeError:
        lam_bin = find_lam_bin(MAIN_ROOT)
    os.environ["LAM_BIN"] = lam_bin
    rm_bin = compile_mp4_raymarcher()
    print(f"Compiled Metal MP4 raymarcher: {rm_bin}")

    if "dtmb_wake" in targets:
        render_hullwave_dtmb5415_video(lam_bin, rm_bin)

    if "kcs" in targets:
        # Tokyo 2015 KCS Case 2.10 C4 (L=7.2786 m, lambda/L=1.37, Ak=0.05 -> amp=0.0794 m, Fn=0.261)
        L_k = 7.2786; U_k = 0.261 * math.sqrt(G * L_k)
        amp_k = 0.05 / (2.0 * math.pi / (1.37 * L_k))
        render_seakeeping_video(
            lam_bin, rm_bin, "seakeeping_kcs", "kcs", 176, 32, 36,
            L=L_k, B=1.0190, T=0.3418, F=0.25,
            lcg=0.5148 * L_k, vcg=0.0, mass_full=1649.0, kxx=0.35 * 1.0190, kyy=0.252 * L_k,
            U=U_k, dof_mask=20, lam_over_L=1.37, amp_m=amp_k,
            init_roll_deg=0.0, dx_override=None, gamma_r=1.0, free_step=20,
            n_video_frames=96, fps=24, n_periods_total=4.2, n_periods_capture=2.0,
            cam_az_start_deg=-142.0, cam_az_end_deg=-118.0, cam_el_deg=15.0, cam_dist_L=1.14,
            wave_amp_scale=1.15, look_z_frac=0.015,
        )

    if "fridsma" in targets:
        # Fridsma (1969) Model A high-speed planing (L=1.143 m, U=3.985 m/s, Fn=1.19, lambda/L=3.0)
        L_f = 1.143; B_f = 0.2286; U_f = 3.985
        mass_f = 1000.0 * 0.608 * (B_f ** 3)
        render_seakeeping_video(
            lam_bin, rm_bin, "seakeeping_fridsma", "fridsma_a", 176, 32, 36,
            L=L_f, B=B_f, T=0.0521, F=0.091,
            lcg=0.59 * L_f, vcg=0.02, mass_full=mass_f, kxx=0.35 * B_f, kyy=0.251 * L_f,
            U=U_f, dof_mask=20, lam_over_L=3.0, amp_m=0.5 * 0.111 * B_f,
            init_roll_deg=0.0, dx_override=None, gamma_r=0.25, free_step=20,
            n_video_frames=96, fps=24, n_periods_total=4.5, n_periods_capture=2.0,
            cam_az_start_deg=-145.0, cam_az_end_deg=-122.0, cam_el_deg=14.0, cam_dist_L=1.22,
            wave_amp_scale=1.6, look_z_frac=0.025,
        )

    if "roll" in targets:
        # DTMB 5415 Free Roll Decay (Irvine/Longo/Stern 2004, Lpp=5.720 m, Fr=0.138, phi0=-10 deg)
        L5 = 5.720; B5 = 0.769; T5 = 0.248; m5 = 554.0
        scale_r = L5 / 3.048
        GM_t = 0.043 * scale_r
        kxx_5 = 0.158 * scale_r
        vcg_r = (9.463 / 24.83 - T5) - GM_t
        U5 = 0.138 * math.sqrt(G * L5)
        render_seakeeping_video(
            lam_bin, rm_bin, "seakeeping_dtmb5415_roll", "dtmb5415", 144, 48, 30,
            L=L5, B=B5, T=T5, F=0.30,
            lcg=0.50 * L5, vcg=vcg_r, mass_full=m5, kxx=kxx_5, kyy=0.25 * L5,
            U=U5, dof_mask=8, lam_over_L=None, amp_m=0.0,
            init_roll_deg=-10.0, dx_override=L5 / 44.0, gamma_r=1.0, free_step=5,
            n_video_frames=96, fps=24, n_periods_total=2.6, n_periods_capture=2.55,
            cam_az_start_deg=-162.0, cam_az_end_deg=-144.0, cam_el_deg=13.0, cam_dist_L=1.22,
            wave_amp_scale=1.6, look_z_frac=0.02,
        )


if __name__ == "__main__":
    main()
