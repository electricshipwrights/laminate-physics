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
    digest = compute_source_digest(lam_bin, CORPUS_RM, "render_two_level_mp4_v2", extra_files=[os.path.abspath(__file__)])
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
// frames.bin layout: N_frames * 28 float32 per frame:
//   [0..2]   pose.cg (x,y,z)
//   [3..5]   pose.pivot (x,y,z)
//   [6..9]   pose.quat (qw,qx,qy,qz)
//   [10]     pose.demihullOffset
//   [11..13] eye (x,y,z)
//   [14..16] lookAt (x,y,z)
//   [17]     tanHalfFov
//   [18..20] boxMin (x,y,z)
//   [21..23] boxMax (x,y,z)
//   [24]     worldTravelX (= U * t_frame, meters traveled forward)
//   [25]     shipL (characteristic hull length L)
//   [26]     refDir (+1.0 when bow points -x so stationary world streams +x)
//   [27]     showRefs (1.0 = render distant coastline + lighthouse + bobbing channel buoys)

static NSString* const kWorldRefMsl = @R"(
#include <metal_stdlib>
using namespace metal;

struct WorldRefParams {{
    int width, height, wnx, wny;
    int cnx, cny, cnz, symAxis;
    float wOx, wOy, wDx, wDy;
    float wAmpScale, wActive, symVal, demiOff;
    float cOx, cOy, cOz, cSx;
    float cSy, cSz, tanHalfFov, worldTravelX;
    float shipL, refDir, showRefs, pad0;
    float eyeX, eyeY, eyeZ, pad1;
    float lookX, lookY, lookZ, pad2;
    float cgX, cgY, cgZ, pad3;
    float pivX, pivY, pivZ, pad4;
    float qw, qx, qy, qz;
    float bMinX, bMinY, bMinZ, pad5;
    float bMaxX, bMaxY, bMaxZ, pad6;
}};

static inline float sampleEta2D(device const float* wave, constant WorldRefParams& P, float x, float y) {{
    if (P.wActive < 0.5f || P.wnx < 2 || P.wny < 2) return 0.0f;
    float fx = (x - P.wOx) / P.wDx;
    float fy = (y - P.wOy) / P.wDy;
    if (fx < 0.0f || fy < 0.0f || fx > float(P.wnx - 1) || fy > float(P.wny - 1)) return 0.0f;
    int ix = min(int(floor(fx)), P.wnx - 2);
    int iy = min(int(floor(fy)), P.wny - 2);
    float tx = fx - float(ix), ty = fy - float(iy);
    float e00 = wave[ix * P.wny + iy];
    float e10 = wave[(ix + 1) * P.wny + iy];
    float e01 = wave[ix * P.wny + iy + 1];
    float e11 = wave[(ix + 1) * P.wny + iy + 1];
    return P.wAmpScale * mix(mix(e00, e01, ty), mix(e10, e11, ty), tx);
}}

static inline float sampleCoarsePhi(device const float* coarse, constant WorldRefParams& P, float3 pw) {{
    // Transform world point to body frame using pose.quat^T
    float3 d = pw - float3(P.cgX, P.cgY, P.cgZ);
    float qw = P.qw, qx = P.qx, qy = P.qy, qz = P.qz;
    // rotT * d (conjugate quaternion rotation)
    float3 qv = float3(-qx, -qy, -qz);
    float3 t = 2.0f * cross(qv, d);
    float3 bp = float3(P.pivX, P.pivY, P.pivZ) + d + qw * t + cross(qv, t);
    if (P.symAxis == 1) bp.y = P.symVal + abs(bp.y - P.symVal) - P.demiOff;
    float3 u = (bp - float3(P.cOx, P.cOy, P.cOz)) / float3(P.cSx, P.cSy, P.cSz);
    float3 uc = clamp(u, float3(0.0f), float3(float(P.cnx - 1), float(P.cny - 1), float(P.cnz - 1)) - 0.001f);
    int3 i0 = int3(floor(uc));
    float3 f = uc - float3(i0);
    int cpy = P.cny + 2, cpz = P.cnz + 2;
    int sx = cpy * cpz;
    // Coarse array is padded by +1 ghost cell on each side
    int b = (i0.x + 1) * sx + (i0.y + 1) * cpz + (i0.z + 1);
    float c000 = coarse[b], c001 = coarse[b + 1], c010 = coarse[b + cpz], c011 = coarse[b + cpz + 1];
    float c100 = coarse[b + sx], c101 = coarse[b + sx + 1], c110 = coarse[b + sx + cpz], c111 = coarse[b + sx + cpz + 1];
    float phi = mix(mix(mix(c000, c001, f.z), mix(c010, c011, f.z), f.y),
                    mix(mix(c100, c101, f.z), mix(c110, c111, f.z), f.y), f.x);
    float3 lo = float3(P.cOx, P.cOy, P.cOz);
    float3 hi = lo + float3(float(P.cnx - 1) * P.cSx, float(P.cny - 1) * P.cSy, float(P.cnz - 1) * P.cSz);
    float3 ex = max(max(lo - bp, bp - hi), float3(0.0f));
    return phi + length(ex);
}}

static inline bool occludesHull(device const float* coarse, constant WorldRefParams& P, float3 ro, float3 rd, float tMax) {{
    float3 inv = 1.0f / select(rd, float3(1e-7f), abs(rd) < 1e-7f);
    float3 t0 = (float3(P.bMinX, P.bMinY, P.bMinZ) - ro) * inv;
    float3 t1 = (float3(P.bMaxX, P.bMaxY, P.bMaxZ) - ro) * inv;
    float tA = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.001f));
    float tB = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), tMax));
    if (tB <= tA) return false;
    float t = tA;
    float eps = 0.004f * P.shipL;
    for (int k = 0; k < 28; k++) {{
        float phi = sampleCoarsePhi(coarse, P, ro + rd * t);
        if (phi < eps) return true;
        t += max(phi * 0.85f, 0.015f * P.shipL);
        if (t > tB) break;
    }}
    return false;
}}

static inline float coastHeight(float xw, float L) {{
    // Rolling coastal headlands & bays so parallax motion is unmistakable!
    float s = xw / L;
    float h = 0.58f + 0.34f * sin(s * 0.27f + 0.6f) + 0.22f * cos(s * 0.61f - 0.8f) + 0.10f * sin(s * 1.45f + 1.9f);
    // Occasional bays dipping close to water level
    float bay = 0.55f + 0.45f * cos(s * 0.19f + 1.1f);
    return max(0.0f, h * bay) * 1.05f * L;
}}

static inline float2 hitCylZ(float3 ro, float3 rd, float2 cen, float rad, float z0, float z1) {{
    float2 oc = ro.xy - cen;
    float a = dot(rd.xy, rd.xy);
    if (a < 1e-9f) return float2(1e9f, -1.0f);
    float b = dot(oc, rd.xy);
    float c = dot(oc, oc) - rad * rad;
    float disc = b * b - a * c;
    if (disc < 0.0f) return float2(1e9f, -1.0f);
    float t = (-b - sqrt(disc)) / a;
    if (t <= 0.001f) return float2(1e9f, -1.0f);
    float z = ro.z + rd.z * t;
    if (z < z0 || z > z1) return float2(1e9f, -1.0f);
    return float2(t, (z - z0) / max(z1 - z0, 1e-5f));
}}

static inline float hitSphere(float3 ro, float3 rd, float3 cen, float rad) {{
    float3 oc = ro - cen;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - rad * rad;
    float d = b * b - c;
    if (d < 0.0f) return 1e9f;
    float t = -b - sqrt(d);
    return (t > 0.001f) ? t : 1e9f;
}}

kernel void composite_world_refs(
    device float* accum [[buffer(0)]],
    device const float* wave [[buffer(1)]],
    device const float* coarse [[buffer(2)]],
    constant WorldRefParams& P [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {{
    if (int(gid.x) >= P.width || int(gid.y) >= P.height || P.showRefs < 0.5f) return;
    float3 eye = float3(P.eyeX, P.eyeY, P.eyeZ);
    float3 look = float3(P.lookX, P.lookY, P.lookZ);
    float3 fwd = normalize(look - eye);
    float3 right = normalize(cross(fwd, float3(0.0f, 0.0f, 1.0f)));
    float3 up = cross(right, fwd);
    float aspect = float(P.width) / float(P.height);
    float3 lSun = normalize(float3(-0.38f, -0.52f, 0.76f));
    float L = max(P.shipL, 0.5f);

    int pidx = (int(gid.y) * P.width + int(gid.x)) * 3;
    float3 baseLin = float3(accum[pidx], accum[pidx + 1], accum[pidx + 2]);
    float3 outLin = float3(0.0f);

    const float2 jit[4] = {{ float2(0.25f, 0.125f), float2(0.875f, 0.25f), float2(0.125f, 0.75f), float2(0.75f, 0.875f) }};
    // Coastline sits behind the ship on the +y horizon (flip sign if camera is on +y)
    float side = (eye.y < 0.0f) ? 1.0f : -1.0f;
    float yLand = side * 14.5f * L;
    float yBuoy = side * 1.38f * L;
    float buoySpacing = 1.45f * L;
    float lhPeriod = 10.0f * L;

    for (int s = 0; s < 4; s++) {{
        float u = (2.0f * (float(gid.x) + jit[s].x) / float(P.width) - 1.0f) * aspect * P.tanHalfFov;
        float v = (1.0f - 2.0f * (float(gid.y) + jit[s].y) / float(P.height)) * P.tanHalfFov;
        float3 rd = normalize(fwd + right * u + up * v);
        float3 ro = eye;
        float3 col = baseLin;

        // 1. Distant sunlit coastal headland + white/red lighthouse on horizon
        if (rd.y * side > 0.005f) {{
            float tLand = (yLand - ro.y) / rd.y;
            if (tLand > 0.0f) {{
                float3 pl = ro + rd * tLand;
                float xw = pl.x - P.refDir * P.worldTravelX;
                float hL = coastHeight(xw, L);
                // Check coastal lighthouse at periodic headland crests
                float lhIdx = round(xw / lhPeriod);
                float lhXw = lhIdx * lhPeriod;
                float lhH0 = coastHeight(lhXw, L);
                float lhDx = abs(xw - lhXw);
                bool hitLh = (lhDx < 0.055f * L && pl.z >= lhH0 - 0.04f * L && pl.z <= lhH0 + 0.42f * L);
                if ((pl.z >= -0.02f * L && pl.z <= hL) || hitLh) {{
                    if (!occludesHull(coarse, P, ro, rd, tLand)) {{
                        float3 landCol;
                        if (hitLh) {{
                            float uLh = clamp((pl.z - lhH0) / (0.42f * L), 0.0f, 1.0f);
                            // Crisp white tower with bright red maritime stripe + dark lantern top
                            bool isBand = (uLh > 0.45f && uLh < 0.68f);
                            bool isLantern = (uLh > 0.85f);
                            landCol = isLantern ? float3(0.95f, 0.80f, 0.35f) : (isBand ? float3(0.76f, 0.10f, 0.08f) : float3(0.92f, 0.93f, 0.94f));
                            landCol = mix(landCol, float3(0.70f, 0.78f, 0.87f), 0.24f);
                        }} else {{
                            // Natural hillside gradient: pale rocky shore -> sage-olive slopes -> distant ridge
                            float dh = (coastHeight(xw + 0.15f * L, L) - coastHeight(xw - 0.15f * L, L)) / (0.30f * L);
                            float3 nHill = normalize(float3(-dh, -side * 0.9f, 0.45f));
                            float diff = 0.45f + 0.55f * max(dot(nHill, lSun), 0.0f);
                            float shore = smoothstep(0.11f * L, 0.01f * L, pl.z);
                            float3 hill = mix(float3(0.16f, 0.24f, 0.17f), float3(0.46f, 0.44f, 0.38f), shore);
                            float3 haze = float3(0.68f, 0.78f, 0.88f);
                            landCol = mix(hill * diff, haze, 0.44f);
                        }}
                        // Crisp horizon anti-alias at top of ridge
                        float edgeA = hitLh ? 1.0f : smoothstep(hL + 0.02f * L, hL - 0.03f * L, pl.z);
                        col = mix(col, landCol, edgeA);
                    }}
                }}
            }}
        }}

        // 2. Subtle world-fixed drifting sunlit sea-surface texture on open water (so water speed is palpable!)
        float tWater = (rd.z < -0.002f) ? ((0.0f - ro.z) / rd.z) : 1e9f;
        if (tWater > 0.0f && tWater < 14.0f * L) {{
            float3 pw = ro + rd * tWater;
            if (!occludesHull(coarse, P, ro, rd, tWater)) {{
                float xw = pw.x - P.refDir * P.worldTravelX;
                float yw = pw.y;
                float fade = exp(-0.08f * tWater / L) * smoothstep(0.18f * L, 0.55f * L, abs(yw));
                float n1 = sin(xw * 7.5f / L + sin(yw * 5.2f / L) * 1.4f);
                float n2 = cos(xw * 13.0f / L - yw * 8.5f / L);
                float glint = pow(max(0.0f, 0.5f * (n1 * n2 + 1.0f)), 5.0f);
                col += float3(0.045f, 0.060f, 0.072f) * glint * fade;
            }}
        }}

        // 3. Midground red-and-white maritime channel spar buoys bobbing on live waveEta & streaming past at exact speed U!
        float xCenterW = look.x - P.refDir * P.worldTravelX;
        float kBase = round(xCenterW / buoySpacing);
        float bestT = 1e9f;
        float3 buoyCol = float3(0.0f);
        bool hitBuoy = false;

        for (int bi = -3; bi <= 3; bi++) {{
            float xbW = (kBase + float(bi)) * buoySpacing;
            float xb = xbW + P.refDir * P.worldTravelX;
            float etaB = sampleEta2D(wave, P, xb, yBuoy);

            // Float base collar + spar mast + spherical topmark
            float2 hCollar = hitCylZ(ro, rd, float2(xb, yBuoy), 0.036f * L, etaB - 0.015f * L, etaB + 0.032f * L);
            float2 hMast   = hitCylZ(ro, rd, float2(xb, yBuoy), 0.017f * L, etaB + 0.030f * L, etaB + 0.132f * L);
            float tTop     = hitSphere(ro, rd, float3(xb, yBuoy, etaB + 0.148f * L), 0.023f * L);

            float tHit = 1e9f;
            float3 nrm = float3(0.0f, 0.0f, 1.0f);
            float3 alb = float3(0.85f, 0.11f, 0.08f);
            if (hCollar.x < tHit) {{
                tHit = hCollar.x;
                float3 hp = ro + rd * tHit;
                nrm = normalize(float3(hp.x - xb, hp.y - yBuoy, 0.12f * L));
                alb = float3(0.82f, 0.10f, 0.08f); // bright maritime red base
            }}
            if (hMast.x < tHit) {{
                tHit = hMast.x;
                float3 hp = ro + rd * tHit;
                nrm = normalize(float3(hp.x - xb, hp.y - yBuoy, 0.0f));
                // Alternating crisp white & red stripes on spar mast
                alb = (hMast.y > 0.30f && hMast.y < 0.68f) ? float3(0.95f, 0.96f, 0.97f) : float3(0.82f, 0.10f, 0.08f);
            }}
            if (tTop < tHit) {{
                tHit = tTop;
                float3 hp = ro + rd * tHit;
                nrm = normalize(hp - float3(xb, yBuoy, etaB + 0.148f * L));
                alb = float3(0.94f, 0.95f, 0.96f); // crisp white spherical topmark
            }}

            if (tHit < bestT && tHit < tWater + 0.05f * L) {{
                bestT = tHit;
                float diff = 0.32f + 0.68f * max(dot(nrm, lSun), 0.0f);
                float3 hv = normalize(lSun - rd);
                float spec = pow(max(dot(nrm, hv), 0.0f), 42.0f) * 0.45f;
                buoyCol = alb * diff + float3(spec);
                hitBuoy = true;
            }}
        }}

        if (hitBuoy) {{
            if (!occludesHull(coarse, P, ro, rd, bestT)) {{
                col = buoyCol;
            }}
        }} else if (tWater < 10.0f * L) {{
            // Shimmering reflection of the channel buoy on the water surface right beneath it!
            float3 pw = ro + rd * tWater;
            if (!occludesHull(coarse, P, ro, rd, tWater)) {{
                float3 rdRef = float3(rd.x, rd.y, -rd.z);
                for (int bi = -3; bi <= 3; bi++) {{
                    float xb = (kBase + float(bi)) * buoySpacing + P.refDir * P.worldTravelX;
                    if (abs(pw.x - xb) > 0.35f * L || abs(pw.y - yBuoy) > 0.65f * L) continue;
                    float etaB = sampleEta2D(wave, P, xb, yBuoy);
                    float3 roRef = float3(pw.x, pw.y, etaB);
                    float2 hM = hitCylZ(roRef, rdRef, float2(xb, yBuoy), 0.032f * L, etaB, etaB + 0.14f * L);
                    if (hM.x < 1.5f * L) {{
                        float3 rAlb = (hM.y > 0.35f && hM.y < 0.72f) ? float3(0.85f, 0.87f, 0.90f) : float3(0.75f, 0.12f, 0.09f);
                        col = mix(col, rAlb * 0.75f, 0.38f * exp(-hM.x / (0.7f * L)));
                        break;
                    }}
                }}
            }}
        }}

        outLin += col * 0.25f;
    }}
    accum[pidx + 0] = outLin.x;
    accum[pidx + 1] = outLin.y;
    accum[pidx + 2] = outLin.z;
}}
)";

struct WorldRefParams {{
    int32_t width, height, wnx, wny;
    int32_t cnx, cny, cnz, symAxis;
    float wOx, wOy, wDx, wDy;
    float wAmpScale, wActive, symVal, demiOff;
    float cOx, cOy, cOz, cSx;
    float cSy, cSz, tanHalfFov, worldTravelX;
    float shipL, refDir, showRefs, pad0;
    float eyeX, eyeY, eyeZ, pad1;
    float lookX, lookY, lookZ, pad2;
    float cgX, cgY, cgZ, pad3;
    float pivX, pivY, pivZ, pad4;
    float qw, qx, qy, qz;
    float bMinX, bMinY, bMinZ, pad5;
    float bMaxX, bMaxY, bMaxZ, pad6;
}};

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
        id<MTLLibrary> refLib = [dev newLibraryWithSource:kWorldRefMsl options:nil error:&err];
        if (!refLib) {{ fprintf(stderr, "WorldRef MSL err: %s\\n", [[err localizedDescription] UTF8String]); return 51; }}
        id<MTLComputePipelineState> refPso = [dev newComputePipelineStateWithFunction:[refLib newFunctionWithName:@"composite_world_refs"] error:&err];
        if (!refPso) {{ fprintf(stderr, "WorldRef PSO err\\n"); return 52; }}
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

        float* frameParams = (float*)malloc((size_t)nFrames * 28u * sizeof(float));
        FILE* ff = fopen(argv[8], "rb");
        if (!ff || fread(frameParams, sizeof(float), (size_t)nFrames * 28u, ff) != (size_t)nFrames * 28u) {{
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
        id<MTLBuffer> accumBuf = [dev newBufferWithLength:(NSUInteger)Npix * 12u options:MTLResourceStorageModeShared];
        float* accum = (float*)[accumBuf contents];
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
            const float* fp = frameParams + (size_t)f * 28u;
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
            memset(accum, 0, (size_t)Npix * 3u * sizeof(float));
            rcfg.f_outputLinear = 1;
            if (nPasses == 1) {{
                rcfg.f_jitterX = 0.5f; rcfg.f_jitterY = 0.5f;
                lam_geom__sdf_raymarch__render_two_level_sdf_metal_run(
                    dev, q, psos, P, S, C, 1, 1, (W > 0 ? W : 1), Npix,
                    poolBuf, slotsBuf, coarseBuf, dPoolBuf, dCoarseBuf, waveBuf,
                    dims, geom, pose, wcfg, rcfg, outBuf, &flt);
                for (int32_t i = 0; i < Npix * 3; i++) accum[i] = srcRgb[i];
            }} else {{
                for (int p = 0; p < 4; p++) {{
                    rcfg.f_jitterX = kJitter4[p][0]; rcfg.f_jitterY = kJitter4[p][1];
                    lam_geom__sdf_raymarch__render_two_level_sdf_metal_run(
                        dev, q, psos, P, S, C, 1, 1, (W > 0 ? W : 1), Npix,
                        poolBuf, slotsBuf, coarseBuf, dPoolBuf, dCoarseBuf, waveBuf,
                        dims, geom, pose, wcfg, rcfg, outBuf, &flt);
                    for (int32_t i = 0; i < Npix * 3; i++) accum[i] += 0.25f * srcRgb[i];
                }}
            }}
            // Composite world-fixed coastal headland, lighthouse, and bobbing maritime channel buoys in linear HDR
            if (fp[27] > 0.5f) {{
                struct WorldRefParams wp; memset(&wp, 0, sizeof(wp));
                wp.width = width; wp.height = height; wp.wnx = wcfg.f_nx; wp.wny = wcfg.f_ny;
                wp.cnx = dims.f_cnx; wp.cny = dims.f_cny; wp.cnz = dims.f_cnz; wp.symAxis = dims.f_symAxis;
                wp.wOx = wcfg.f_originX; wp.wOy = wcfg.f_originY; wp.wDx = wcfg.f_dx; wp.wDy = wcfg.f_dy;
                wp.wAmpScale = wcfg.f_ampScale; wp.wActive = (float)wcfg.f_active; wp.symVal = geom.f_symValue; wp.demiOff = fp[10];
                wp.cOx = geom.f_coarseOrigin.f_x; wp.cOy = geom.f_coarseOrigin.f_y; wp.cOz = geom.f_coarseOrigin.f_z;
                wp.cSx = geom.f_coarseSpacing.f_x; wp.cSy = geom.f_coarseSpacing.f_y; wp.cSz = geom.f_coarseSpacing.f_z;
                wp.tanHalfFov = fp[17]; wp.worldTravelX = fp[24]; wp.shipL = fp[25]; wp.refDir = fp[26]; wp.showRefs = fp[27];
                wp.eyeX = fp[11]; wp.eyeY = fp[12]; wp.eyeZ = fp[13];
                wp.lookX = fp[14]; wp.lookY = fp[15]; wp.lookZ = fp[16];
                wp.cgX = fp[0]; wp.cgY = fp[1]; wp.cgZ = fp[2];
                wp.pivX = fp[3]; wp.pivY = fp[4]; wp.pivZ = fp[5];
                wp.qw = fp[6]; wp.qx = fp[7]; wp.qy = fp[8]; wp.qz = fp[9];
                wp.bMinX = fp[18]; wp.bMinY = fp[19]; wp.bMinZ = fp[20];
                wp.bMaxX = fp[21]; wp.bMaxY = fp[22]; wp.bMaxZ = fp[23];
                id<MTLCommandBuffer> rcmd = [q commandBuffer];
                id<MTLComputeCommandEncoder> renc = [rcmd computeCommandEncoder];
                [renc setComputePipelineState:refPso];
                [renc setBuffer:accumBuf offset:0 atIndex:0];
                [renc setBuffer:waveBuf offset:0 atIndex:1];
                [renc setBuffer:coarseBuf offset:0 atIndex:2];
                [renc setBytes:&wp length:sizeof(wp) atIndex:3];
                [renc dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [renc endEncoding];
                [rcmd commit];
                [rcmd waitUntilCompleted];
            }}
            for (int32_t i = 0; i < Npix * 3; i++) accum[i] = _lam_srgb1(_lam_aces1(accum[i]));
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

    # Pack frames.bin (28 float32 per frame: 24 pose/cam + 4 world reference parameters)
    farr = np.zeros((len(frames_meta), 28), dtype=np.float32)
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
        farr[i, 24] = float(fm.get("world_travel", 0.0))
        farr[i, 25] = float(fm.get("ship_L", b_len))
        farr[i, 26] = float(fm.get("ref_dir", 1.0))
        farr[i, 27] = float(1.0 if fm.get("show_refs", True) else 0.0)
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

    wx_in = _cosine_mask(nx_c, 18)[:, None]
    wy_in = _cosine_mask(ny_c, max(12, ny_c // 3))[None, :]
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
    t0_cap = float(rows[0]["t_s"]) if rows else 0.0
    for k, row in enumerate(rows):
        u_t = k / max(n_got - 1, 1)
        az = math.radians(cam_az_start_deg + (cam_az_end_deg - cam_az_start_deg) * u_t)
        heave = float(row["heave_m"])
        roll_d = float(row["roll_deg"])
        pitch_d = float(row["pitch_deg"])
        yaw_d = float(row["yaw_deg"])
        t_rel = float(row["t_s"]) - t0_cap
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
            "world_travel": U * t_rel,
            "ship_L": L,
            "ref_dir": 1.0,
            "show_refs": True,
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
    xu_min, xu_max = float(max(x[0], -2.1 * Lpp)), float(min(x[-1], 1.15 * Lpp))
    yu_min, yu_max = float(max(y[0], -1.85 * Lpp)), float(min(y[-1], 1.85 * Lpp))
    nx_u, ny_u = 300, 240
    xu = np.linspace(xu_min, xu_max, nx_u)
    yu = np.linspace(yu_min, yu_max, ny_u)
    eta_u_hw = _bilinear_resample_2d(x, y, eta_st, xu, yu)
    # Smooth outer cosine taper so Kelvin V arms decay seamlessly to calm water with zero boundary edge
    tx_m = np.ones(nx_u, dtype=np.float32); bx_m = 36
    rx = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, bx_m, dtype=np.float32)))
    tx_m[:bx_m] = rx; tx_m[-bx_m:] = rx[::-1]
    ty_m = np.ones(ny_u, dtype=np.float32); by_m = 36
    ry = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, by_m, dtype=np.float32)))
    ty_m[:by_m] = ry; ty_m[-by_m:] = ry[::-1]
    eta_u_hw *= tx_m[:, None] * ty_m[None, :]
    # Flip X: x_world = -x_hw (bow at -Lpp/2, stern & Kelvin wake at +x)
    eta_u = eta_u_hw[::-1, :].copy()
    origin_x_world = -xu_max
    max_amp = float(np.max(np.abs(eta_u)))

    # Smooth 96-frame (4.0 s) orbital sweep from starboard bow-quarter around to stern-quarter with live forward travel U * t!
    n_frames = 96
    frames_meta = []
    for k in range(n_frames):
        u_t = k / max(n_frames - 1, 1)
        t_s = k / 24.0
        s = 0.5 - 0.5 * math.cos(math.pi * u_t)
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
            "world_travel": U * t_s,
            "ship_L": Lpp,
            "ref_dir": 1.0,
            "show_refs": True,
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


# =============================================================================
# 4. Rung 1: Hydrostatic Free-Trim Heel Sweep (`dsyhs_sysser01` Sailing Yacht)
# =============================================================================

def render_hydro_heel_video(rm_bin: str):
    """Render live free-trim hydrostatic heel sweep (-38 deg <-> +38 deg) on DSYHS Sysser 01 sailing yacht."""
    print("\n=== Rendering hydro_heel (DSYHS Sysser 01 sailing yacht free-trim hydrostatic heel sweep) ===")
    brick_base = os.path.join(BRICKS_DIR, "dsyhs_sysser01")
    brick = read_two_level_brick_laminate(brick_base)

    # Extract full-beam interior volume points from the coarse SDF grid for fast exact Archimedes equilibrium
    cnx, cny, cnz = brick["coarse_dims"]
    cox, coy, coz = brick["coarse_origin"]
    chx, chy, chz = brick["coarse_spacing"]
    cgrid = brick["coarse_f32"].reshape(cnx + 2, cny + 2, cnz + 2)[1:-1, 1:-1, 1:-1]
    xs = cox + np.arange(cnx) * chx
    ys = coy + np.arange(cny) * chy
    zs = coz + np.arange(cnz) * chz
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    in_mask = cgrid < 0.0
    # Mirror starboard y > 0 to port y < 0 (symAxis == 1)
    px_s, py_s, pz_s = X[in_mask], Y[in_mask], Z[in_mask]
    m_pos = py_s > 1e-6
    px = np.concatenate([px_s, px_s[m_pos]])
    py = np.concatenate([py_s, -py_s[m_pos]])
    pz = np.concatenate([pz_s, pz_s[m_pos]])
    dV = chx * chy * chz

    # Upright equilibrium volume & LCB at z <= 0
    sub0 = pz <= 0.0
    V0 = float(np.sum(sub0) * dV)
    lcb0 = float(np.mean(px[sub0]))
    vcb0 = float(np.mean(pz[sub0]))
    L = 1.60
    print(f"  DSYHS Sysser 01 brick hydrostatics: V0={V0:.5f} m^3 (ref 0.03761), LCB={lcb0:.4f} m, VCB={vcb0:.4f} m")

    # Solve exact Archimedes (z_sink, pitch_rad) conserving V == V0 & x_B == lcb0 at any heel angle
    pts = np.stack([px - lcb0, py, pz], axis=1)

    def solve_eq(heel_deg: float):
        phi = math.radians(heel_deg)
        cr, sr = math.cos(phi), math.sin(phi)
        # Rotate around x (roll) first, then adjust heave dz and tiny trim theta
        y1 = cr * pts[:, 1] - sr * pts[:, 2]
        z1 = sr * pts[:, 1] + cr * pts[:, 2]
        x1 = pts[:, 0]
        dz, th = 0.0, 0.0
        for _ in range(12):
            ct, st = math.cos(th), math.sin(th)
            xw = ct * x1 + st * z1
            zw = -st * x1 + ct * z1 + dz
            # Smooth transition for clean root-finding
            w = np.clip(0.5 - zw / (0.6 * chz), 0.0, 1.0)
            V = float(np.sum(w) * dV)
            xB = float(np.sum(w * xw) / max(np.sum(w), 1e-9))
            # Numerical slopes
            dw = np.clip(0.5 - (zw + 0.002) / (0.6 * chz), 0.0, 1.0)
            dV_dz = (float(np.sum(dw) * dV) - V) / 0.002
            dz -= (V - V0) / (dV_dz if abs(dV_dz) > 1e-6 else -1.0)
            # Trim adjustment to keep xB == 0
            th_step = 0.004
            zw_t = -(st + th_step * ct) * x1 + (ct - th_step * st) * z1 + dz
            wt = np.clip(0.5 - zw_t / (0.6 * chz), 0.0, 1.0)
            xBt = float(np.sum(wt * xw) / max(np.sum(wt), 1e-9))
            dxB_dth = (xBt - xB) / th_step
            if abs(dxB_dth) > 1e-4:
                th -= 0.7 * xB / dxB_dth
        return dz, math.degrees(th)

    # Smooth 120-frame (5.0s) continuous sinusoidal heel sweep: 0 -> +40 -> 0 -> -40 -> 0 deg
    n_frames = 120
    frames_meta = []
    for k in range(n_frames):
        u_t = k / n_frames  # exact periodic loop!
        heel_deg = 40.0 * math.sin(2.0 * math.pi * u_t)
        dz, trim_deg = solve_eq(heel_deg)
        # Gentle subtle camera drift around bow-quarter so submerged canoe body & heeled waterline shine
        az = math.radians(-144.0 + 18.0 * math.sin(2.0 * math.pi * u_t))
        el = math.radians(17.0 + 3.0 * math.cos(2.0 * math.pi * u_t))
        dist = 1.48 * L
        look = [0.0, 0.0, 0.015 * L]
        eye = [
            look[0] + dist * math.cos(el) * math.cos(az),
            look[1] + dist * math.cos(el) * math.sin(az),
            look[2] + dist * math.sin(el),
        ]
        frames_meta.append({
            "cg": [0.0, 0.0, dz],
            "pivot": [lcb0, 0.0, 0.0],
            "quat": _euler_to_quat(heel_deg, trim_deg, 0.0),
            "eye": eye,
            "look": look,
            "tan_half_fov": 0.34,
            "world_travel": 0.0,
            "ship_L": L,
            "ref_dir": 1.0,
            "show_refs": True,
        })

    # Calm mirror-clear water (zero wave field)
    wave_cfg = {
        "nx": 2, "ny": 2, "origin_x": -2.0, "origin_y": -2.0,
        "dx": 4.0, "dy": 4.0, "max_amp": 0.01, "amp_scale": 1.0,
        "sym_y": False, "active": False,
    }
    out_mp4 = os.path.join(DOCS_DIR, "video_hydro_heel.mp4")
    prev_png = os.path.join(WORK_DIR, "preview_hydro_heel.png")
    _pack_raymarch_and_encode(rm_bin, brick_base, out_mp4, prev_png, frames_meta, wave_cfg, np.zeros(4, dtype=np.float32), dynamic_wave=False, fps=24, bitrate=1400000)
    print(f"  Wrote {out_mp4} ({os.path.getsize(out_mp4) / 1024:.1f} KB) + {prev_png}")


# =============================================================================
# 5. Rung 3: Live Metal GPU `lam_les` 3D Taylor-Green Vortex Breakdown Volume Video
# =============================================================================

def compile_tgv_vol_mp4_runner(force: bool = False) -> str:
    os.makedirs(WORK_DIR, mode=0o700, exist_ok=True)
    runner_bin = os.path.join(WORK_DIR, "render_tgv_vol_mp4_runner")
    runner_m = os.path.join(WORK_DIR, "render_tgv_vol_mp4_runner.m")
    src = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static NSString* const kVolMsl = @R"(
#include <metal_stdlib>
using namespace metal;

struct VolParams {
    int width, height, N, pad0;
    float eyeX, eyeY, eyeZ, tanHalfFov;
    float lookX, lookY, lookZ, vMax;
    float frameNorm, pad1, pad2, pad3;
};

static inline float sampleVol(device const float* vol, int N, float3 p) {
    // p in [0, 1]^3 -> periodic trilinear lookup
    float3 g = p * float(N) - 0.5f;
    int3 i0 = int3(floor(g));
    float3 f = g - float3(i0);
    int3 p0 = ((i0 % N) + N) % N;
    int3 p1 = (p0 + 1) % N;
    int N2 = N * N;
    float c000 = vol[p0.x * N2 + p0.y * N + p0.z];
    float c001 = vol[p0.x * N2 + p0.y * N + p1.z];
    float c010 = vol[p0.x * N2 + p1.y * N + p0.z];
    float c011 = vol[p0.x * N2 + p1.y * N + p1.z];
    float c100 = vol[p1.x * N2 + p0.y * N + p0.z];
    float c101 = vol[p1.x * N2 + p0.y * N + p1.z];
    float c110 = vol[p1.x * N2 + p1.y * N + p0.z];
    float c111 = vol[p1.x * N2 + p1.y * N + p1.z];
    float c00 = mix(c000, c001, f.z);
    float c01 = mix(c010, c011, f.z);
    float c10 = mix(c100, c101, f.z);
    float c11 = mix(c110, c111, f.z);
    return mix(mix(c00, c01, f.y), mix(c10, c11, f.y), f.x);
}

static inline float3 colorRamp(float t) {
    // Rich scientific vorticity ramp: deep navy -> electric cyan -> warm amber -> white core
    float3 c0 = float3(0.03f, 0.16f, 0.42f);
    float3 c1 = float3(0.06f, 0.68f, 0.92f);
    float3 c2 = float3(0.98f, 0.56f, 0.12f);
    float3 c3 = float3(1.00f, 0.96f, 0.88f);
    if (t < 0.35f) return mix(c0, c1, t / 0.35f);
    if (t < 0.72f) return mix(c1, c2, (t - 0.35f) / 0.37f);
    return mix(c2, c3, clamp((t - 0.72f) / 0.28f, 0.0f, 1.0f));
}

static inline float3 acesFilm(float3 x) {
    return clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
}

static inline float edgeGlow(float3 u) {
    float3 d = min(u, 1.0f - u);
    float e = min(max(d.x, d.y), min(max(d.y, d.z), max(d.x, d.z)));
    return smoothstep(0.008f, 0.0015f, e);
}

kernel void render_tgv_vol(
    device const float* vol [[buffer(0)]],
    constant VolParams& P [[buffer(1)]],
    device uchar4* outBgra [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (int(gid.x) >= P.width || int(gid.y) >= P.height) return;
    float3 eye = float3(P.eyeX, P.eyeY, P.eyeZ);
    float3 lookAt = float3(P.lookX, P.lookY, P.lookZ);
    float3 fwd = normalize(lookAt - eye);
    float3 right = normalize(cross(fwd, float3(0.0f, 0.0f, 1.0f)));
    float3 up = cross(right, fwd);
    float aspect = float(P.width) / float(P.height);

    // Dark slate studio radial backdrop
    float2 screenUv = float2(float(gid.x) / float(P.width), float(gid.y) / float(P.height));
    float2 cc = screenUv - 0.5f;
    float3 bgCol = mix(float3(0.045f, 0.072f, 0.125f), float3(0.016f, 0.024f, 0.045f), clamp(dot(cc, cc) * 2.6f, 0.0f, 1.0f));

    const float2 jit[4] = { float2(0.25f, 0.125f), float2(0.875f, 0.25f), float2(0.125f, 0.75f), float2(0.75f, 0.875f) };
    float3 lDir = normalize(float3(0.55f, -0.45f, 0.70f));
    float3 colSum = float3(0.0f);

    for (int s = 0; s < 4; s++) {
        float u = (2.0f * (float(gid.x) + jit[s].x) / float(P.width) - 1.0f) * aspect * P.tanHalfFov;
        float v = (1.0f - 2.0f * (float(gid.y) + jit[s].y) / float(P.height)) * P.tanHalfFov;
        float3 rd = normalize(fwd + right * u + up * v);
        float3 ro = eye;

        // Intersect cube [-0.5, +0.5]^3
        float3 invD = 1.0f / select(rd, float3(1e-7f), abs(rd) < 1e-7f);
        float3 t0v = (-0.5f - ro) * invD;
        float3 t1v = ( 0.5f - ro) * invD;
        float3 tminV = min(t0v, t1v);
        float3 tmaxV = max(t0v, t1v);
        float tEnter = max(max(tminV.x, tminV.y), max(tminV.z, 0.001f));
        float tExit  = min(min(tmaxV.x, tmaxV.y), tmaxV.z);

        float3 acc = float3(0.0f);
        float trans = 1.0f;

        if (tExit > tEnter) {
            // Subtle front/back glass cube edges
            float gFront = edgeGlow(ro + rd * tEnter + 0.5f);
            float gBack  = edgeGlow(ro + rd * tExit  + 0.5f);

            int steps = 112;
            float dt = (tExit - tEnter) / float(steps);
            float hash = fract(sin(dot(float2(gid) + float(s) * 13.7f, float2(12.9898f, 78.233f))) * 43758.5453f);
            float t = tEnter + hash * dt;
            float hGrad = 1.0f / float(P.N);

            for (int k = 0; k < steps; k++) {
                float3 p = ro + rd * t + 0.5f;
                float val = sampleVol(vol, P.N, p) / P.vMax;
                float d = smoothstep(0.24f, 0.96f, val);
                if (d > 0.004f) {
                    // Local gradient lighting on coherent vortex tubes for crisp 3D depth
                    float gx = sampleVol(vol, P.N, p + float3(hGrad, 0, 0)) - sampleVol(vol, P.N, p - float3(hGrad, 0, 0));
                    float gy = sampleVol(vol, P.N, p + float3(0, hGrad, 0)) - sampleVol(vol, P.N, p - float3(0, hGrad, 0));
                    float gz = sampleVol(vol, P.N, p + float3(0, 0, hGrad)) - sampleVol(vol, P.N, p - float3(0, 0, hGrad));
                    float3 g = float3(gx, gy, gz);
                    float glen = length(g);
                    float3 nrm = (glen > 1e-5f) ? (-g / glen) : -rd;
                    float diff = 0.45f + 0.55f * max(dot(nrm, lDir), 0.0f);
                    float rim = pow(1.0f - abs(dot(nrm, -rd)), 2.2f);
                    float3 hv = normalize(lDir - rd);
                    float spec = pow(max(dot(nrm, hv), 0.0f), 28.0f) * 0.45f;

                    float3 c = colorRamp(clamp((val - 0.22f) / 0.78f, 0.0f, 1.0f));
                    float3 lit = c * (diff * 1.45f + 0.35f * rim) + float3(spec);
                    float sigma = (d * d) * 13.5f;
                    float a = 1.0f - exp(-sigma * dt);
                    acc += trans * lit * a;
                    trans *= (1.0f - a);
                    if (trans < 0.015f) break;
                }
                t += dt;
            }
            // Composite subtle back-cube edge behind volume, and crisp front-cube edge over volume
            acc += trans * (bgCol + float3(0.18f, 0.32f, 0.48f) * gBack * 0.28f);
            acc = mix(acc, float3(0.45f, 0.72f, 0.95f), gFront * 0.35f);
        } else {
            acc = bgCol;
        }
        colSum += acc * 0.25f;
    }

    float3 srgb = pow(acesFilm(colSum), float3(1.0f / 2.2f));
    uchar r = uchar(clamp(srgb.x * 255.0f + 0.5f, 0.0f, 255.0f));
    uchar g = uchar(clamp(srgb.y * 255.0f + 0.5f, 0.0f, 255.0f));
    uchar b = uchar(clamp(srgb.z * 255.0f + 0.5f, 0.0f, 255.0f));
    outBgra[gid.y * P.width + gid.x] = uchar4(b, g, r, 255);
}
)";

struct VolParams {
    int32_t width, height, N, pad0;
    float eye[3], tanHalfFov;
    float lookAt[3], vMax;
    float frameNorm, pad1, pad2, pad3;
};

// Usage: runner <vols.bin> <N> <nFrames> <vMax> <out.mp4> <preview.raw>
int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 7) return 2;
        const char* volPath = argv[1];
        int N = atoi(argv[2]);
        int nFrames = atoi(argv[3]);
        float vMax = (float)atof(argv[4]);
        const char* outPath = argv[5];
        const char* prevPath = argv[6];
        int width = 640, height = 360, fps = 24, bitrate = 1600000;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 3;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kVolMsl options:nil error:&err];
        if (!lib) { fprintf(stderr, "MSL err: %s\n", [[err localizedDescription] UTF8String]); return 4; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"render_tgv_vol"] error:&err];
        if (!pso) return 5;
        id<MTLCommandQueue> q = [dev newCommandQueue];

        size_t volFloats = (size_t)N * N * N;
        id<MTLBuffer> volBuf = [dev newBufferWithLength:volFloats * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> outBuf = [dev newBufferWithLength:(size_t)width * height * 4u options:MTLResourceStorageModeShared];
        FILE* fv = fopen(volPath, "rb");
        if (!fv) return 6;

        NSString* nsOut = [NSString stringWithUTF8String:outPath];
        [[NSFileManager defaultManager] removeItemAtPath:nsOut error:nil];
        AVAssetWriter* writer = [[AVAssetWriter alloc] initWithURL:[NSURL fileURLWithPath:nsOut] fileType:AVFileTypeMPEG4 error:&err];
        writer.shouldOptimizeForNetworkUse = YES;
        NSDictionary* vset = @{
            AVVideoCodecKey: AVVideoCodecTypeH264,
            AVVideoWidthKey: @(width), AVVideoHeightKey: @(height),
            AVVideoCompressionPropertiesKey: @{ AVVideoAverageBitRateKey: @(bitrate), AVVideoProfileLevelKey: AVVideoProfileLevelH264MainAutoLevel, AVVideoMaxKeyFrameIntervalKey: @(fps) },
        };
        AVAssetWriterInput* input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:vset];
        input.expectsMediaDataInRealTime = NO;
        NSDictionary* battr = @{
            (NSString*)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (NSString*)kCVPixelBufferWidthKey: @(width), (NSString*)kCVPixelBufferHeightKey: @(height),
        };
        AVAssetWriterInputPixelBufferAdaptor* adaptor = [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input sourcePixelBufferAttributes:battr];
        [writer addInput:input];
        [writer startWriting];
        [writer startSessionAtSourceTime:kCMTimeZero];

        double t0 = CACurrentMediaTime();
        int prevIdx = (int)(nFrames * 0.62); // peak turbulent breakdown around t* ~ 8.7
        for (int f = 0; f < nFrames; f++) {
            if (fread([volBuf contents], sizeof(float), volFloats, fv) != volFloats) return 7;
            float u = (float)f / (float)(nFrames > 1 ? nFrames - 1 : 1);
            float az = (float)((34.0 + 48.0 * u) * M_PI / 180.0);
            float el = (float)((22.0 + 5.0 * sin(M_PI * u)) * M_PI / 180.0);
            float dist = 1.98f;
            struct VolParams P; memset(&P, 0, sizeof(P));
            P.width = width; P.height = height; P.N = N;
            P.eye[0] = dist * cosf(el) * cosf(az);
            P.eye[1] = dist * cosf(el) * sinf(az);
            P.eye[2] = dist * sinf(el);
            P.tanHalfFov = 0.36f;
            P.vMax = vMax;
            P.frameNorm = u;

            id<MTLCommandBuffer> cmd = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:volBuf offset:0 atIndex:0];
            [enc setBytes:&P length:sizeof(P) atIndex:1];
            [enc setBuffer:outBuf offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            const uint8_t* bgra = (const uint8_t*)[outBuf contents];
            if (f == prevIdx && strcmp(prevPath, "-") != 0) {
                FILE* fp = fopen(prevPath, "wb");
                if (fp) {
                    uint8_t* rgb = (uint8_t*)malloc((size_t)width * height * 3u);
                    for (int i = 0; i < width * height; i++) {
                        rgb[3*i+0] = bgra[4*i+2]; rgb[3*i+1] = bgra[4*i+1]; rgb[3*i+2] = bgra[4*i+0];
                    }
                    fwrite(rgb, 1, (size_t)width * height * 3u, fp);
                    fclose(fp); free(rgb);
                }
            }
            while (!input.readyForMoreMediaData) [NSThread sleepForTimeInterval:0.002];
            CVPixelBufferRef pb = NULL;
            CVPixelBufferPoolCreatePixelBuffer(NULL, adaptor.pixelBufferPool, &pb);
            CVPixelBufferLockBaseAddress(pb, 0);
            uint8_t* dst = (uint8_t*)CVPixelBufferGetBaseAddress(pb);
            size_t bpr = CVPixelBufferGetBytesPerRow(pb);
            for (int y = 0; y < height; y++) memcpy(dst + (size_t)y * bpr, bgra + (size_t)y * width * 4u, (size_t)width * 4u);
            CVPixelBufferUnlockBaseAddress(pb, 0);
            [adaptor appendPixelBuffer:pb withPresentationTime:CMTimeMake(f, fps)];
            CVPixelBufferRelease(pb);
        }
        fclose(fv);
        [input markAsFinished];
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        printf("Rendered %d TGV vol frames to %s in %.2fs\n", nFrames, outPath, CACurrentMediaTime() - t0);
        return (writer.status == AVAssetWriterStatusCompleted) ? 0 : 9;
    }
}
"""
    prev = open(runner_m, encoding="utf-8").read() if os.path.isfile(runner_m) else None
    if force or not os.path.isfile(runner_bin) or prev != src:
        with open(runner_m, "w", encoding="utf-8") as f:
            f.write(src)
        subprocess.run(
            [*_clang_cmd(), "-O3", "-fobjc-arc", runner_m,
             "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore",
             "-framework", "AVFoundation", "-framework", "CoreMedia", "-framework", "CoreVideo",
             "-lm", "-o", runner_bin],
            check=True,
        )
    return runner_bin


def render_les_tgv_video(lam_bin: str):
    """Run live Metal GPU 64^3 Vreman LES 3D Taylor-Green Vortex (Re=1600) and volumetrically raymarch |omega|."""
    print("\n=== Rendering les_tgv (Live Metal GPU 64^3 Vreman LES Taylor-Green Vortex, Re=1600) ===")
    from lam_cache import ensure_cached_kernel

    N = 64
    n_cells = N * N * N
    u0 = 0.08
    re_num = 1600.0
    step_dir = ensure_cached_kernel(
        lam_bin,
        os.path.join(ROOT, "lam_les", "les.lay"),
        "les4_d3q19_les_step",
        prefix=f"lam_tgv_les4_{N}",
        required_bins=("sim_metal",),
        dims=f"N={n_cells}",
        build_sim=True,
    )
    sim_metal = os.path.join(step_dir, "sim_metal")

    # Exact Chapman-Enskog D3Q19 initial state for 3D Taylor-Green Vortex on [0, 2*pi)^3
    L_ref = N / (2.0 * math.pi)
    nu0 = (u0 * L_ref) / re_num
    omega0 = 1.0 / (0.5 + 3.0 * nu0)
    gam0 = 1.0 - omega0
    idx = np.arange(N, dtype=np.float64)
    xg = (2.0 * math.pi * idx) / N
    X, Y, Z = np.meshgrid(xg, xg, xg, indexing="ij")
    ux = u0 * np.sin(X) * np.cos(Y) * np.cos(Z)
    uy = -u0 * np.cos(X) * np.sin(Y) * np.cos(Z)
    uz = np.zeros_like(ux)
    p0 = (u0 * u0 / 16.0) * (np.cos(2.0 * X) + np.cos(2.0 * Y)) * (np.cos(2.0 * Z) + 2.0)
    rho = 1.0 + 3.0 * p0
    inv_L = 1.0 / L_ref
    dux_dx = (u0 * inv_L) * np.cos(X) * np.cos(Y) * np.cos(Z)
    dux_dy = -(u0 * inv_L) * np.sin(X) * np.sin(Y) * np.cos(Z)
    dux_dz = -(u0 * inv_L) * np.sin(X) * np.cos(Y) * np.sin(Z)
    duy_dx = (u0 * inv_L) * np.sin(X) * np.sin(Y) * np.cos(Z)
    duy_dy = -(u0 * inv_L) * np.cos(X) * np.cos(Y) * np.cos(Z)
    duy_dz = (u0 * inv_L) * np.cos(X) * np.sin(Y) * np.sin(Z)
    fac = -rho / (3.0 * omega0)
    pxx, pyy, pzz = fac * (2.0 * dux_dx), fac * (2.0 * duy_dy), np.zeros_like(ux)
    pxy, pxz, pyz = fac * (dux_dy + duy_dx), fac * dux_dz, fac * duy_dz
    tr3 = (pxx + pyy + pzz) / 3.0
    b0 = 1.0 - 1.5 * (ux * ux + uy * uy + uz * uz)

    def ep(wr, cu, f1v):
        ev = wr * (b0 + 4.5 * cu * cu) + gam0 * f1v
        od = 3.0 * wr * cu
        return ev + od, ev - od

    f0 = (1.0 / 3.0) * rho * b0 + gam0 * (-1.5 * tr3)
    w_ax, w_ed = (1.0 / 18.0) * rho, (1.0 / 36.0) * rho
    fxp, fxm = ep(w_ax, ux, 0.25 * (pxx - tr3))
    fyp, fym = ep(w_ax, uy, 0.25 * (pyy - tr3))
    fzp, fzm = ep(w_ax, uz, 0.25 * (pzz - tr3))
    bxy, bxz, byz = pxx + pyy - tr3, pxx + pzz - tr3, pyy + pzz - tr3
    xy_pp, xy_mm = ep(w_ed, ux + uy, 0.125 * (bxy + 2.0 * pxy))
    xy_pm, xy_mp = ep(w_ed, ux - uy, 0.125 * (bxy - 2.0 * pxy))
    xz_pp, xz_mm = ep(w_ed, ux + uz, 0.125 * (bxz + 2.0 * pxz))
    xz_pm, xz_mp = ep(w_ed, ux - uz, 0.125 * (bxz - 2.0 * pxz))
    yz_pp, yz_mm = ep(w_ed, uy + uz, 0.125 * (byz + 2.0 * pyz))
    yz_pm, yz_mp = ep(w_ed, uy - uz, 0.125 * (byz - 2.0 * pyz))
    f19 = np.stack([f0, fxp, fxm, fyp, fym, fzp, fzm, xy_pp, xy_mm, xy_pm, xy_mp, xz_pp, xz_mm, xz_pm, xz_mp, yz_pp, yz_mm, yz_pm, yz_mp], axis=-1).astype(np.float32).reshape(-1, 19)
    u3 = np.stack([ux, uy, uz], axis=-1).astype(np.float32).reshape(-1, 3)

    nu_init = np.zeros((n_cells, 1), dtype=np.float32)
    cur_state = np.concatenate([f19, u3, nu_init], axis=1).reshape(-1)
    bc_arr = np.zeros(n_cells, dtype=np.float32)
    tail = np.array([N, N, N, nu0, 0.98, 0.036, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    static_bytes = bc_arr.tobytes() + tail.tobytes()

    wdir = os.path.join(WORK_DIR, "tgv_vol")
    os.makedirs(wdir, exist_ok=True)
    in_bin = os.path.join(wdir, "in.bin")
    out_bin = os.path.join(wdir, "out.bin")
    vols_bin = os.path.join(wdir, "vols.bin")

    # 96 snapshots spanning t* = 2.0 .. 14.0 (starting with vibrant curling vortex tubes -> peak breakdown -> cascade)
    n_frames = 96
    t_conv = L_ref / u0
    target_steps = [int(round((2.0 + (k / (n_frames - 1)) * 12.0) * t_conv)) for k in range(n_frames)]
    scale_w = L_ref / u0

    def compute_vort_mag(state_f32: np.ndarray) -> np.ndarray:
        c = state_f32.reshape(N, N, N, 23)
        f = c[..., :19]
        rho = np.maximum(np.sum(f, axis=-1), 1e-12)
        ux = ((f[..., 1] - f[..., 2]) + (f[..., 7] - f[..., 8] + f[..., 9] - f[..., 10]) + (f[..., 11] - f[..., 12] + f[..., 13] - f[..., 14])) / rho
        uy = ((f[..., 3] - f[..., 4]) + (f[..., 7] - f[..., 8] - f[..., 9] + f[..., 10]) + (f[..., 15] - f[..., 16] + f[..., 17] - f[..., 18])) / rho
        uz = ((f[..., 5] - f[..., 6]) + (f[..., 11] - f[..., 12] - f[..., 13] + f[..., 14]) + (f[..., 15] - f[..., 16] - f[..., 17] + f[..., 18])) / rho
        wx = 0.5 * (np.roll(uz, -1, axis=1) - np.roll(uz, 1, axis=1) - (np.roll(uy, -1, axis=2) - np.roll(uy, 1, axis=2)))
        wy = 0.5 * (np.roll(ux, -1, axis=2) - np.roll(ux, 1, axis=2) - (np.roll(uz, -1, axis=0) - np.roll(uz, 1, axis=0)))
        wz = 0.5 * (np.roll(uy, -1, axis=0) - np.roll(uy, 1, axis=0) - (np.roll(ux, -1, axis=1) - np.roll(ux, 1, axis=1)))
        return (np.sqrt(wx * wx + wy * wy + wz * wz) * scale_w).astype(np.float32)

    t0 = time.time()
    prev_step = 0
    vols = np.empty((n_frames, N, N, N), dtype=np.float32)
    for k, st_now in enumerate(target_steps):
        dsteps = st_now - prev_step
        if dsteps > 0:
            with open(in_bin, "wb") as fh:
                fh.write(cur_state.tobytes())
                fh.write(static_bytes)
            subprocess.run([sim_metal, in_bin, out_bin, str(dsteps)], check=True, capture_output=True)
            cur_state = np.fromfile(out_bin, dtype=np.float32)
            prev_step = st_now
        vols[k] = compute_vort_mag(cur_state)
    p995 = float(np.percentile(vols[n_frames // 2], 99.6))
    print(f"  Simulated 64^3 Vreman LES ({prev_step} steps, {n_frames} frames) in {time.time() - t0:.2f}s | p99.6 |omega| = {p995:.2f}")
    vols.tofile(vols_bin)

    vol_runner = compile_tgv_vol_mp4_runner()
    out_mp4 = os.path.join(DOCS_DIR, "video_les_tgv.mp4")
    prev_raw = os.path.join(wdir, "preview.raw")
    prev_png = os.path.join(WORK_DIR, "preview_les_tgv.png")
    r = subprocess.run([vol_runner, vols_bin, str(N), str(n_frames), f"{max(p995, 2.5):.3f}", out_mp4, prev_raw], check=True, capture_output=True, text=True)
    print(" ", r.stdout.strip())
    if os.path.isfile(prev_raw):
        write_png_rgb(prev_png, np.fromfile(prev_raw, dtype=np.uint8).reshape(360, 640, 3))
    print(f"  Wrote {out_mp4} ({os.path.getsize(out_mp4) / 1024:.1f} KB) + {prev_png}")


# =============================================================================
# 6. Rung 4: Live Metal GPU `lam_interfoam` 3D MARIN Dam-Break Isosurface Video
# =============================================================================

def compile_dambreak_mp4_runner(force: bool = False) -> str:
    os.makedirs(WORK_DIR, mode=0o700, exist_ok=True)
    runner_bin = os.path.join(WORK_DIR, "render_dambreak_mp4_runner")
    runner_m = os.path.join(WORK_DIR, "render_dambreak_mp4_runner.m")
    src = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static NSString* const kDbMsl = @R"(
#include <metal_stdlib>
using namespace metal;

struct DbParams {
    int width, height, nx, ny;
    int nz; float dx; float tanHalfFov; float pad0;
    float eyeX, eyeY, eyeZ, pad1;
    float lookX, lookY, lookZ, pad2;
    float tankMinX, tankMinY, tankMinZ, pad3;
    float tankMaxX, tankMaxY, tankMaxZ, pad4;
    float boxMinX, boxMinY, boxMinZ, pad5;
    float boxMaxX, boxMaxY, boxMaxZ, pad6;
};

static inline float sampleAlpha(device const float* alpha, constant DbParams& P, float3 p) {
    float3 g = float3(
        p.x / P.dx + 0.5f,
        p.y / P.dx + 0.5f * float(P.ny - 1),
        p.z / P.dx + 0.5f
    );
    float3 gc = clamp(g, float3(1.0f), float3(float(P.nx - 2), float(P.ny - 2), float(P.nz - 2)) - 0.001f);
    int3 i0 = int3(floor(gc));
    float3 f = gc - float3(i0);
    int3 i1 = min(i0 + 1, int3(P.nx - 1, P.ny - 1, P.nz - 1));
    int sy = P.nz, sx = P.ny * P.nz;
    float c000 = alpha[i0.x * sx + i0.y * sy + i0.z];
    float c001 = alpha[i0.x * sx + i0.y * sy + i1.z];
    float c010 = alpha[i0.x * sx + i1.y * sy + i0.z];
    float c011 = alpha[i0.x * sx + i1.y * sy + i1.z];
    float c100 = alpha[i1.x * sx + i0.y * sy + i0.z];
    float c101 = alpha[i1.x * sx + i0.y * sy + i1.z];
    float c110 = alpha[i1.x * sx + i1.y * sy + i0.z];
    float c111 = alpha[i1.x * sx + i1.y * sy + i1.z];
    float c00 = mix(c000, c001, f.z);
    float c01 = mix(c010, c011, f.z);
    float c10 = mix(c100, c101, f.z);
    float c11 = mix(c110, c111, f.z);
    return mix(mix(c00, c01, f.y), mix(c10, c11, f.y), f.x);
}

static inline float3 alphaNormal(device const float* alpha, constant DbParams& P, float3 p) {
    float e = 0.85f * P.dx;
    float gx = sampleAlpha(alpha, P, p + float3(e, 0, 0)) - sampleAlpha(alpha, P, p - float3(e, 0, 0));
    float gy = sampleAlpha(alpha, P, p + float3(0, e, 0)) - sampleAlpha(alpha, P, p - float3(0, e, 0));
    float gz = sampleAlpha(alpha, P, p + float3(0, 0, e)) - sampleAlpha(alpha, P, p - float3(0, 0, e));
    float3 g = float3(gx, gy, gz);
    float l = length(g);
    return (l > 1e-5f) ? (-g / l) : float3(0.0f, 0.0f, 1.0f);
}

static inline float2 hitBox(float3 ro, float3 rd, float3 bmin, float3 bmax) {
    float3 inv = 1.0f / select(rd, float3(1e-7f), abs(rd) < 1e-7f);
    float3 t0 = (bmin - ro) * inv;
    float3 t1 = (bmax - ro) * inv;
    float3 mn = min(t0, t1), mx = max(t0, t1);
    return float2(max(max(mn.x, mn.y), mn.z), min(min(mx.x, mx.y), mx.z));
}

static inline float3 boxNormal(float3 p, float3 bmin, float3 bmax) {
    float3 c = 0.5f * (bmin + bmax), h = 0.5f * (bmax - bmin);
    float3 d = (p - c) / h;
    float3 a = abs(d);
    if (a.x > a.y && a.x > a.z) return float3(sign(d.x), 0.0f, 0.0f);
    if (a.y > a.z) return float3(0.0f, sign(d.y), 0.0f);
    return float3(0.0f, 0.0f, sign(d.z));
}

static inline float3 skyCol(float3 rd, float3 lSun) {
    float h = clamp(rd.z, 0.0f, 1.0f);
    float3 hor = float3(0.84f, 0.90f, 0.96f);
    float3 zen = float3(0.24f, 0.46f, 0.78f);
    float3 sky = mix(hor, zen, pow(h, 0.55f));
    float sun = pow(max(dot(rd, lSun), 0.0f), 96.0f);
    return sky + float3(1.4f, 1.25f, 1.05f) * sun;
}

static inline float3 acesFilm(float3 x) {
    return clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
}

static inline float tankEdge(float3 p, float3 bmin, float3 bmax) {
    float3 u = (p - bmin) / (bmax - bmin);
    float3 d = min(u, 1.0f - u);
    float e = min(max(d.x, d.y), min(max(d.y, d.z), max(d.x, d.z)));
    return smoothstep(0.011f, 0.002f, e);
}

kernel void render_dambreak(
    device const float* alpha [[buffer(0)]],
    constant DbParams& P [[buffer(1)]],
    device uchar4* outBgra [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (int(gid.x) >= P.width || int(gid.y) >= P.height) return;
    float3 eye = float3(P.eyeX, P.eyeY, P.eyeZ);
    float3 lookAt = float3(P.lookX, P.lookY, P.lookZ);
    float3 tankMin = float3(P.tankMinX, P.tankMinY, P.tankMinZ);
    float3 tankMax = float3(P.tankMaxX, P.tankMaxY, P.tankMaxZ);
    float3 boxMin = float3(P.boxMinX, P.boxMinY, P.boxMinZ);
    float3 boxMax = float3(P.boxMaxX, P.boxMaxY, P.boxMaxZ);
    float3 fwd = normalize(lookAt - eye);
    float3 right = normalize(cross(fwd, float3(0.0f, 0.0f, 1.0f)));
    float3 up = cross(right, fwd);
    float aspect = float(P.width) / float(P.height);
    float3 lSun = normalize(float3(-0.42f, -0.55f, 0.72f));

    const float2 jit[4] = { float2(0.25f, 0.125f), float2(0.875f, 0.25f), float2(0.125f, 0.75f), float2(0.75f, 0.875f) };
    float3 colSum = float3(0.0f);

    for (int s = 0; s < 4; s++) {
        float u = (2.0f * (float(gid.x) + jit[s].x) / float(P.width) - 1.0f) * aspect * P.tanHalfFov;
        float v = (1.0f - 2.0f * (float(gid.y) + jit[s].y) / float(P.height)) * P.tanHalfFov;
        float3 rd = normalize(fwd + right * u + up * v);
        float3 ro = eye;

        // Clean light studio horizon backdrop
        float3 col = mix(float3(0.86f, 0.90f, 0.94f), float3(0.72f, 0.80f, 0.89f), clamp(0.5f + rd.z * 1.8f, 0.0f, 1.0f));
        // Subtle studio floor outside tank
        if (rd.z < -1e-4f) {
            float tf = -ro.z / rd.z;
            if (tf > 0.0f && tf < 30.0f) {
                float3 pf = ro + rd * tf;
                float fade = exp(-0.08f * length(pf.xy - float2(1.6f, 0.0f)));
                col = mix(col, float3(0.80f, 0.84f, 0.88f), fade * 0.85f);
            }
        }

        float2 tTank = hitBox(ro, rd, tankMin, tankMax);
        float2 tBox  = hitBox(ro, rd, boxMin, boxMax);
        bool hitBoxFlag = (tBox.y > max(tBox.x, 0.001f));
        float tBoxHit = hitBoxFlag ? max(tBox.x, 0.001f) : 1e9f;

        if (tTank.y > max(tTank.x, 0.001f)) {
            float tEnter = max(tTank.x, 0.001f);
            float tExit  = tTank.y;

            // Back interior tank floor & walls
            float3 pBack = ro + rd * tExit;
            float3 nBack = -boxNormal(pBack, tankMin, tankMax);
            float3 wallCol = float3(0.84f, 0.88f, 0.92f);
            if (nBack.z > 0.5f) {
                // Subtle 0.25 m floor grid inside MARIN tank
                float2 gr = abs(fract(pBack.xy * 4.0f - 0.5f) - 0.5f);
                float line = smoothstep(0.03f, 0.008f, min(gr.x, gr.y));
                wallCol = mix(float3(0.78f, 0.82f, 0.86f), float3(0.66f, 0.72f, 0.78f), line * 0.55f);
            } else {
                wallCol = mix(float3(0.82f, 0.87f, 0.93f), col, 0.55f); // translucent glass walls
            }
            float wDiff = 0.55f + 0.45f * max(dot(nBack, lSun), 0.0f);
            float3 bgIn = wallCol * wDiff;
            float gBack = tankEdge(pBack, tankMin, tankMax);
            bgIn = mix(bgIn, float3(0.32f, 0.42f, 0.54f), gBack * 0.55f);

            // Check solid MARIN deck box hit (crisp warm coral/orange engineering block!)
            float tLimit = tExit;
            float3 solidCol = bgIn;
            if (hitBoxFlag && tBoxHit < tExit) {
                tLimit = tBoxHit;
                float3 pb = ro + rd * tBoxHit;
                float3 nb = boxNormal(pb, boxMin, boxMax);
                float diff = 0.35f + 0.65f * max(dot(nb, lSun), 0.0f);
                float3 hv = normalize(lSun - rd);
                float spec = pow(max(dot(nb, hv), 0.0f), 32.0f) * 0.25f;
                float3 baseB = float3(0.88f, 0.34f, 0.14f);
                solidCol = baseB * diff + float3(spec);
            }

            // Raymarch alpha = 0.5 water isosurface from tEnter to tLimit
            float ds = 0.42f * P.dx;
            float t = tEnter;
            bool hitW = false;
            float tHit = tLimit;
            float aPrev = sampleAlpha(alpha, P, ro + rd * t);
            if (aPrev >= 0.5f) {
                hitW = true; tHit = tEnter;
            } else {
                for (int k = 0; k < 420; k++) {
                    float tNext = t + ds;
                    if (tNext > tLimit) break;
                    float aCur = sampleAlpha(alpha, P, ro + rd * tNext);
                    if (aCur >= 0.5f) {
                        // 5-step bisection for crisp sub-voxel water surface
                        float lo = t, hi = tNext;
                        for (int b = 0; b < 5; b++) {
                            float mid = 0.5f * (lo + hi);
                            if (sampleAlpha(alpha, P, ro + rd * mid) >= 0.5f) hi = mid; else lo = mid;
                        }
                        tHit = 0.5f * (lo + hi);
                        hitW = true;
                        break;
                    }
                    t = tNext;
                }
            }

            if (hitW) {
                float3 pw = ro + rd * tHit;
                // If hitting directly on tank glass boundary, use crisp outward glass normal
                float3 nw = (tHit <= tEnter + 0.002f) ? boxNormal(pw, tankMin, tankMax) : alphaNormal(alpha, P, pw);
                if (dot(nw, rd) > 0.0f) nw = -nw;

                // Estimate Beer-Lambert optical path length through water inside tank
                float pathLen = 0.0f;
                float tWalk = tHit + 0.6f * P.dx;
                for (int m = 0; m < 28; m++) {
                    if (tWalk >= tLimit) break;
                    float aw = sampleAlpha(alpha, P, ro + rd * tWalk);
                    pathLen += aw * (1.2f * P.dx);
                    tWalk += 1.2f * P.dx;
                }
                float3 absorb = exp(-float3(3.10f, 0.85f, 0.36f) * (pathLen + 0.16f));
                float3 deepTint = float3(0.015f, 0.18f, 0.38f);
                float3 refrCol = mix(deepTint, solidCol, absorb);

                // Fresnel reflection + crisp sun glint + subtle splash-crest scatter
                float ndv = clamp(dot(nw, -rd), 0.0f, 1.0f);
                float fres = 0.05f + 0.95f * pow(1.0f - ndv, 4.0f);
                float3 reflDir = reflect(rd, nw);
                float3 reflCol = skyCol(reflDir, lSun);
                float3 hv = normalize(lSun - rd);
                float spec = pow(max(dot(nw, hv), 0.0f), 96.0f) * 1.65f;
                float diffW = 0.55f + 0.45f * max(dot(nw, lSun), 0.0f);
                // Subsurface scatter glow on thin high splashes
                float thinGlow = exp(-pathLen * 2.8f) * max(dot(lSun, rd), 0.0f);
                float3 waterCol = mix(refrCol * diffW, reflCol, fres * 0.65f) + float3(0.08f, 0.42f, 0.54f) * thinGlow * 0.40f + float3(spec);
                col = waterCol;
            } else {
                col = solidCol;
            }

            // Crisp front glass wireframe edges
            float3 pFront = ro + rd * tEnter;
            float gFront = tankEdge(pFront, tankMin, tankMax);
            col = mix(col, float3(0.24f, 0.34f, 0.46f), gFront * 0.60f);
        }
        colSum += col * 0.25f;
    }

    float3 srgb = pow(acesFilm(colSum), float3(1.0f / 2.2f));
    uchar r = uchar(clamp(srgb.x * 255.0f + 0.5f, 0.0f, 255.0f));
    uchar g = uchar(clamp(srgb.y * 255.0f + 0.5f, 0.0f, 255.0f));
    uchar b = uchar(clamp(srgb.z * 255.0f + 0.5f, 0.0f, 255.0f));
    outBgra[gid.y * P.width + gid.x] = uchar4(b, g, r, 255);
}
)";

struct DbParams {
    int32_t width, height, nx, ny;
    int32_t nz; float dx; float tanHalfFov; float pad0;
    float eye[3]; float pad1;
    float lookAt[3]; float pad2;
    float tankMin[3]; float pad3;
    float tankMax[3]; float pad4;
    float boxMin[3]; float pad5;
    float boxMax[3]; float pad6;
};

// Usage: runner <alphas.bin> <nx> <ny> <nz> <dx> <nFrames> <out.mp4> <preview.raw>
int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 9) return 2;
        const char* alphaPath = argv[1];
        int nx = atoi(argv[2]), ny = atoi(argv[3]), nz = atoi(argv[4]);
        float dx = (float)atof(argv[5]);
        int nFrames = atoi(argv[6]);
        const char* outPath = argv[7];
        const char* prevPath = argv[8];
        int width = 640, height = 360, fps = 24, bitrate = 1600000;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 3;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kDbMsl options:nil error:&err];
        if (!lib) { fprintf(stderr, "MSL err: %s\n", [[err localizedDescription] UTF8String]); return 4; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"render_dambreak"] error:&err];
        if (!pso) return 5;
        id<MTLCommandQueue> q = [dev newCommandQueue];

        size_t nCells = (size_t)nx * ny * nz;
        id<MTLBuffer> alphaBuf = [dev newBufferWithLength:nCells * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> outBuf = [dev newBufferWithLength:(size_t)width * height * 4u options:MTLResourceStorageModeShared];
        FILE* fa = fopen(alphaPath, "rb");
        if (!fa) return 6;

        NSString* nsOut = [NSString stringWithUTF8String:outPath];
        [[NSFileManager defaultManager] removeItemAtPath:nsOut error:nil];
        AVAssetWriter* writer = [[AVAssetWriter alloc] initWithURL:[NSURL fileURLWithPath:nsOut] fileType:AVFileTypeMPEG4 error:&err];
        writer.shouldOptimizeForNetworkUse = YES;
        NSDictionary* vset = @{
            AVVideoCodecKey: AVVideoCodecTypeH264,
            AVVideoWidthKey: @(width), AVVideoHeightKey: @(height),
            AVVideoCompressionPropertiesKey: @{ AVVideoAverageBitRateKey: @(bitrate), AVVideoProfileLevelKey: AVVideoProfileLevelH264MainAutoLevel, AVVideoMaxKeyFrameIntervalKey: @(fps) },
        };
        AVAssetWriterInput* input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:vset];
        input.expectsMediaDataInRealTime = NO;
        NSDictionary* battr = @{
            (NSString*)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (NSString*)kCVPixelBufferWidthKey: @(width), (NSString*)kCVPixelBufferHeightKey: @(height),
        };
        AVAssetWriterInputPixelBufferAdaptor* adaptor = [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input sourcePixelBufferAttributes:battr];
        [writer addInput:input];
        [writer startWriting];
        [writer startSessionAtSourceTime:kCMTimeZero];

        double t0 = CACurrentMediaTime();
        int prevIdx = (int)(nFrames * 0.45); // mid-impact splash over the deck box!
        float yHalf = 0.5f * (ny - 4) * dx;
        for (int f = 0; f < nFrames; f++) {
            if (fread([alphaBuf contents], sizeof(float), nCells, fa) != nCells) return 7;
            float u = (float)f / (float)(nFrames > 1 ? nFrames - 1 : 1);
            float az = (float)((-108.0 + 36.0 * u) * M_PI / 180.0);
            float el = (float)((19.0 + 4.0 * sin(M_PI * u)) * M_PI / 180.0);
            float dist = 3.55f;
            struct DbParams P; memset(&P, 0, sizeof(P));
            P.width = width; P.height = height; P.nx = nx; P.ny = ny; P.nz = nz; P.dx = dx;
            P.tanHalfFov = 0.34f;
            P.lookAt[0] = 1.62f + 0.25f * u; P.lookAt[1] = 0.0f; P.lookAt[2] = 0.36f;
            P.eye[0] = P.lookAt[0] + dist * cosf(el) * cosf(az);
            P.eye[1] = P.lookAt[1] + dist * cosf(el) * sinf(az);
            P.eye[2] = P.lookAt[2] + dist * sinf(el);
            P.tankMin[0] = 0.0f;   P.tankMin[1] = -yHalf; P.tankMin[2] = 0.0f;
            P.tankMax[0] = 3.22f;  P.tankMax[1] =  yHalf; P.tankMax[2] = (nz - 2) * dx;
            P.boxMin[0]  = 2.3955f; P.boxMin[1]  = -0.2015f; P.boxMin[2]  = 0.0f;
            P.boxMax[0]  = 2.5565f; P.boxMax[1]  =  0.2015f; P.boxMax[2]  = 0.161f;

            id<MTLCommandBuffer> cmd = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:alphaBuf offset:0 atIndex:0];
            [enc setBytes:&P length:sizeof(P) atIndex:1];
            [enc setBuffer:outBuf offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            const uint8_t* bgra = (const uint8_t*)[outBuf contents];
            if (f == prevIdx && strcmp(prevPath, "-") != 0) {
                FILE* fp = fopen(prevPath, "wb");
                if (fp) {
                    uint8_t* rgb = (uint8_t*)malloc((size_t)width * height * 3u);
                    for (int i = 0; i < width * height; i++) {
                        rgb[3*i+0] = bgra[4*i+2]; rgb[3*i+1] = bgra[4*i+1]; rgb[3*i+2] = bgra[4*i+0];
                    }
                    fwrite(rgb, 1, (size_t)width * height * 3u, fp);
                    fclose(fp); free(rgb);
                }
            }
            while (!input.readyForMoreMediaData) [NSThread sleepForTimeInterval:0.002];
            CVPixelBufferRef pb = NULL;
            CVPixelBufferPoolCreatePixelBuffer(NULL, adaptor.pixelBufferPool, &pb);
            CVPixelBufferLockBaseAddress(pb, 0);
            uint8_t* dst = (uint8_t*)CVPixelBufferGetBaseAddress(pb);
            size_t bpr = CVPixelBufferGetBytesPerRow(pb);
            for (int y = 0; y < height; y++) memcpy(dst + (size_t)y * bpr, bgra + (size_t)y * width * 4u, (size_t)width * 4u);
            CVPixelBufferUnlockBaseAddress(pb, 0);
            [adaptor appendPixelBuffer:pb withPresentationTime:CMTimeMake(f, fps)];
            CVPixelBufferRelease(pb);
        }
        fclose(fa);
        [input markAsFinished];
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        printf("Rendered %d dam-break frames to %s in %.2fs\n", nFrames, outPath, CACurrentMediaTime() - t0);
        return (writer.status == AVAssetWriterStatusCompleted) ? 0 : 9;
    }
}
"""
    prev = open(runner_m, encoding="utf-8").read() if os.path.isfile(runner_m) else None
    if force or not os.path.isfile(runner_bin) or prev != src:
        with open(runner_m, "w", encoding="utf-8") as f:
            f.write(src)
        subprocess.run(
            [*_clang_cmd(), "-O3", "-fobjc-arc", runner_m,
             "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore",
             "-framework", "AVFoundation", "-framework", "CoreMedia", "-framework", "CoreVideo",
             "-lm", "-o", runner_bin],
            check=True,
        )
    return runner_bin


def render_interfoam_dambreak_video(lam_bin: str):
    """Run live Metal GPU 3D MARIN dam-break (Vreman LES, 112x40x46) and raymarch the 3D VOF isosurface."""
    print("\n=== Rendering interfoam_dambreak (Live Metal GPU 3D MARIN Dam-Break Vreman LES, 112x40x46) ===")
    from lam_sim import compile_pipeline
    from run_interfoam_marin import CORPUS as IF_CORPUS, build_marin_tank_state, pack_tail_bytes, write_full_input, read_state_tensor

    nx, ny, nz = 112, 40, 46
    n_cells = nx * ny * nz
    dt = 0.0009
    sched = "if2_mom_les_predict:1,if3_prgh_rhs_init:1,if4_prgh_poisson:18,if5_vof_vel_step:1"
    wdir = os.path.join(WORK_DIR, "marin_rm_112x40x46")
    pdir = os.path.join(wdir, "pipe_les")
    os.makedirs(wdir, exist_ok=True)
    compile_pipeline(lam_bin, IF_CORPUS, sched, n_cells, pdir)
    pipe_m = os.path.join(pdir, "pipe_metal")

    cells_np, dx, _, _, _, _ = build_marin_tank_state(nx, ny, nz)
    cfg = (dt, dx, 0.0, 1.0, 0.75, 0.45)
    tail = pack_tail_bytes((nx, ny, nz), cfg)
    in_b = os.path.join(wdir, "in.bin")
    out_b = os.path.join(wdir, "out.bin")
    alphas_bin = os.path.join(wdir, "alphas.bin")

    # 96 frames spanning t = 0.000 .. 1.425 s (16 steps/frame = 14.4 ms physical time/frame)
    n_frames = 96
    chunk = 16
    t0 = time.time()
    st = cells_np
    with open(alphas_bin, "wb") as fa:
        for k in range(n_frames):
            # Mild 1-pass 3D smoothing on alpha for silky-smooth raymarched water normals without voxel stairsteps
            a = st[..., 0].copy()
            a_sm = a.copy()
            a_sm[1:-1, 1:-1, 1:-1] = (
                0.50 * a[1:-1, 1:-1, 1:-1]
                + (0.50 / 6.0) * (
                    a[:-2, 1:-1, 1:-1] + a[2:, 1:-1, 1:-1]
                    + a[1:-1, :-2, 1:-1] + a[1:-1, 2:, 1:-1]
                    + a[1:-1, 1:-1, :-2] + a[1:-1, 1:-1, 2:]
                )
            )
            a_sm.astype(np.float32).tofile(fa)
            if k + 1 < n_frames:
                write_full_input(in_b, st, tail)
                subprocess.run([pipe_m, in_b, out_b, str(chunk)], check=True, capture_output=True)
                st = read_state_tensor(out_b, nx, ny, nz)
    print(f"  Simulated 3D MARIN Vreman LES ({(n_frames - 1) * chunk} steps, {n_frames} frames) in {time.time() - t0:.2f}s")

    db_runner = compile_dambreak_mp4_runner()
    out_mp4 = os.path.join(DOCS_DIR, "video_interfoam_dambreak.mp4")
    prev_raw = os.path.join(wdir, "preview.raw")
    prev_png = os.path.join(WORK_DIR, "preview_interfoam_dambreak.png")
    r = subprocess.run([db_runner, alphas_bin, str(nx), str(ny), str(nz), f"{dx:.7f}", str(n_frames), out_mp4, prev_raw], check=True, capture_output=True, text=True)
    print(" ", r.stdout.strip())
    if os.path.isfile(prev_raw):
        write_png_rgb(prev_png, np.fromfile(prev_raw, dtype=np.uint8).reshape(360, 640, 3))
    print(f"  Wrote {out_mp4} ({os.path.getsize(out_mp4) / 1024:.1f} KB) + {prev_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="hydro,dtmb_wake,tgv,dambreak,kcs,fridsma,roll", help="Comma-separated: hydro,dtmb_wake,tgv,dambreak,kcs,fridsma,roll")
    args = ap.parse_args()
    targets = {t.strip() for t in args.only.split(",") if t.strip()}
    try:
        lam_bin = find_lam_bin(ROOT)
    except RuntimeError:
        lam_bin = find_lam_bin(MAIN_ROOT)
    os.environ["LAM_BIN"] = lam_bin
    rm_bin = compile_mp4_raymarcher() if (targets & {"hydro", "dtmb_wake", "kcs", "fridsma", "roll"}) else ""
    if rm_bin:
        print(f"Compiled Metal MP4 raymarcher: {rm_bin}")

    if "hydro" in targets:
        render_hydro_heel_video(rm_bin)

    if "dtmb_wake" in targets:
        render_hullwave_dtmb5415_video(lam_bin, rm_bin)

    if "tgv" in targets:
        render_les_tgv_video(lam_bin)

    if "dambreak" in targets:
        render_interfoam_dambreak_video(lam_bin)

    if "kcs" in targets:
        # Tokyo 2015 KCS Case 2.10 C4 (L=7.2786 m, lambda/L=1.37, Ak=0.05 -> amp=0.0794 m, Fn=0.261) on wide 176x56x36 tank
        L_k = 7.2786; U_k = 0.261 * math.sqrt(G * L_k)
        amp_k = 0.05 / (2.0 * math.pi / (1.37 * L_k))
        render_seakeeping_video(
            lam_bin, rm_bin, "seakeeping_kcs", "kcs", 176, 56, 36,
            L=L_k, B=1.0190, T=0.3418, F=0.25,
            lcg=0.5148 * L_k, vcg=0.0, mass_full=1649.0, kxx=0.35 * 1.0190, kyy=0.252 * L_k,
            U=U_k, dof_mask=20, lam_over_L=1.37, amp_m=amp_k,
            init_roll_deg=0.0, dx_override=None, gamma_r=1.0, free_step=20,
            n_video_frames=96, fps=24, n_periods_total=4.2, n_periods_capture=2.0,
            cam_az_start_deg=-142.0, cam_az_end_deg=-118.0, cam_el_deg=15.0, cam_dist_L=1.18,
            wave_amp_scale=1.15, look_z_frac=0.015,
        )

    if "fridsma" in targets:
        # Fridsma (1969) Model A high-speed planing (L=1.143 m, U=3.985 m/s, Fn=1.19, lambda/L=3.0) on wide 176x56x36 tank
        L_f = 1.143; B_f = 0.2286; U_f = 3.985
        mass_f = 1000.0 * 0.608 * (B_f ** 3)
        render_seakeeping_video(
            lam_bin, rm_bin, "seakeeping_fridsma", "fridsma_a", 176, 56, 36,
            L=L_f, B=B_f, T=0.0521, F=0.091,
            lcg=0.59 * L_f, vcg=0.02, mass_full=mass_f, kxx=0.35 * B_f, kyy=0.251 * L_f,
            U=U_f, dof_mask=20, lam_over_L=3.0, amp_m=0.5 * 0.111 * B_f,
            init_roll_deg=0.0, dx_override=None, gamma_r=0.25, free_step=20,
            n_video_frames=96, fps=24, n_periods_total=4.5, n_periods_capture=2.0,
            cam_az_start_deg=-145.0, cam_az_end_deg=-122.0, cam_el_deg=14.0, cam_dist_L=1.24,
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
