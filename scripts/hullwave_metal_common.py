"""Shared ObjC/Metal driver preamble and dylib builder for HullWave Metal validation harnesses."""
from __future__ import annotations

import os
import subprocess
import time
from typing import Callable, Sequence

from lam_sim import _clang_cmd

HW_METAL_PREAMBLE_M = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HW_DECL_KERNEL(name) \
    extern int name##_init(void*); \
    extern int name##_run(void*, void*, const int32_t*, void**, const double*, double*)

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static int g_inited = 0;

static id<MTLBuffer> mk_buf(size_t nbytes) {
    return [g_dev newBufferWithLength:(nbytes > 0 ? nbytes : 4u) options:MTLResourceStorageModeShared];
}

#ifndef HW_CUSTOM_UNPACK_CUTCELL
// Packs HwCutCellOp[N] (10 floats) and HwMgCell[N] (9 floats) from HwCutCellData[N] (20 floats) on CPU shared mem.
static void unpack_cutcell_for_solve(const float* cd, float* op, float* mg0, int32_t N) {
    for (int32_t i = 0; i < N; i++) {
        const float* s = cd + (size_t)i * 20u;
        float* o = op + (size_t)i * 10u;
        float* m = mg0 + (size_t)i * 9u;
        float cx0 = s[0], cx1 = s[1], cy0 = s[2], cy1 = s[3], cz0 = s[4], cz1 = s[5];
        float cXs = s[6], cYs = s[7], dex = s[8], act = s[9];
        o[0] = cx0; o[1] = cx1; o[2] = cy0; o[3] = cy1; o[4] = cz0; o[5] = cz1;
        o[6] = cXs; o[7] = cYs; o[8] = dex; o[9] = act;
        float d = cx0 + cx1 + cy0 + cy1 + cz0 + cz1 + dex;
        float invD = (d > 0.0f) ? (1.0f / (d > 1e-24f ? d : 1e-24f)) : 0.0f;
        m[0] = cx0; m[1] = cx1; m[2] = cy0; m[3] = cy1; m[4] = cz0; m[5] = cz1;
        m[6] = invD; m[7] = dex; m[8] = act;
    }
}
#endif

static void extract_wp_fields(const void* wp_raw, float* eta, float* phiS, int32_t NF) {
    // HwWaterplaneNode[F32]: float eta, float phiS, int32 layer, float nh.re, float nh.im (20 bytes)
    const uint8_t* p = (const uint8_t*)wp_raw;
    for (int32_t i = 0; i < NF; i++) {
        const float* fp = (const float*)(p + (size_t)i * 20u);
        eta[i] = fp[0];
        phiS[i] = fp[1];
    }
}
"""


def build_hw_metal_dylib(
    lam_bin: str,
    build_dir: str,
    dylib_name: str,
    driver_m_name: str,
    driver_source: str,
    specs: Sequence[tuple[str, str, str]],
    src_files: Sequence[str],
    label: str,
    make_unit_fn: Callable[[str, str, str], str],
    *,
    rebuild: bool = False,
    check_driver_diff: bool = False,
    incremental_objs: bool = True,
) -> str:
    """Compile Laminate `.lay` Metal kernel units + an ObjC driver into a cached shared library.

    `specs` is a sequence of `(corpus_lay_path, entry_name, unit_tag)`.
    Returns the absolute path to the compiled `.dylib`.
    """
    os.makedirs(build_dir, exist_ok=True)
    dylib_path = os.path.join(build_dir, dylib_name)
    drv_m = os.path.join(build_dir, driver_m_name)
    drv_changed = False
    if check_driver_diff:
        drv_changed = True
        if os.path.exists(drv_m):
            with open(drv_m, "r", encoding="utf-8") as f_old:
                drv_changed = f_old.read() != driver_source
    all_srcs = (*src_files, os.path.abspath(__file__))
    newest_src = max(os.path.getmtime(p) for p in all_srcs)
    need_build = rebuild or drv_changed or (not os.path.exists(dylib_path)) or (os.path.getmtime(dylib_path) < newest_src)
    if need_build:
        t0 = time.perf_counter()
        objs = []
        for lay_p, entry, tag in specs:
            kdir = os.path.join(build_dir, tag)
            os.makedirs(kdir, exist_ok=True)
            o_path = os.path.join(kdir, f"{tag}.o")
            if rebuild or not incremental_objs or not os.path.exists(o_path) or os.path.getmtime(o_path) < os.path.getmtime(lay_p):
                subprocess.run(
                    [lam_bin, "compile", "-corpus", lay_p, "-entry", entry, "-out", kdir],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                m_path = make_unit_fn(kdir, entry, tag)
                subprocess.run(
                    _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-fPIC", "-c", m_path, "-o", o_path],
                    check=True,
                )
            objs.append(o_path)

        with open(drv_m, "w", encoding="utf-8") as f:
            f.write(driver_source)
        drv_o = os.path.splitext(drv_m)[0] + ".o"
        subprocess.run(
            _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", "-fPIC", "-c", drv_m, "-o", drv_o],
            check=True,
        )
        objs.append(drv_o)
        subprocess.run(
            _clang_cmd()
            + [
                "-dynamiclib", "-O3", "-fobjc-arc", *objs, "-o", dylib_path,
                "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm",
            ],
            check=True,
        )
        print(f"Built {label} in {time.perf_counter() - t0:.2f}s -> {dylib_path}")
    else:
        print(f"Loaded cached {label} -> {dylib_path}")
    return dylib_path
