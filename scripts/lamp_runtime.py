#!/usr/bin/env python3
"""
Generic `.lamp` Dynamic Plugin Runtime Host (C99 CPU + Apple Silicon Metal GPU)
===============================================================================

Builds, caches, loads, and dispatches any Laminate `.lamp` plugin bundle
(`libkernels.dylib` + `kernels.metallib`/`kernels.metal` + `manifest.json`)
via the standard `LamBundleDesc` ABI (`lam_bundle_descriptor()`).

Features:
  - Atomic, file-locked, source-digest-keyed `.lamp` bundle build & caching via
    `lam compile -target lamp` (hashing all `.lay`, `stdlib/*.{lam,lay}`, local
    imports, `laminate.toml`, compiler binary, and `metallib` mode)
  - Manifest-driven NumPy structured dtype builder (including nested structs &
    zero-sized types) for both C99 (`cOffset`/`cSize`) and Metal
    (`metalOffset`/`metalSize`) layouts
  - Native C99 dispatch (`desc->call_c`) and Apple Silicon Metal GPU dispatch
    (`desc->encode_metal` with `MTLMathModeSafe` / `fastMathEnabled = NO`,
    full `host_mtl_buf` scalar/struct `out_vals` readback, and strict
    `MTLCommandBufferStatusCompleted` error checking)
"""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import time
from typing import Any

import numpy as np

from lam_cache import user_work_dir
from lam_cli import find_lam_bin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_HOST_OBJC_SRC = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>

#define LAM_BUNDLE_ABI_VERSION 1u

typedef struct LamBundleDesc {
    uint32_t    abi_version;
    uint32_t    struct_size;
    const char* manifest_json;

    void*       (*create_scratch)(void* mtl_device);
    void        (*destroy_scratch)(void* scratch);

    int32_t     (*encode_metal)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals
    );

    int32_t     (*call_c)(
        uint32_t kernel_index,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        uint32_t* fault_bits
    );

    int32_t     (*encode_fwd)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        void** tape_out
    );

    int32_t     (*encode_bwd)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        void* tape,
        const void* const* cot_bufs, const void* const* cot_vals,
        void* const* grad_bufs, void* const* grad_vals
    );

    void        (*destroy_tape)(uint32_t kernel_index, void* tape);
} LamBundleDesc;

typedef const LamBundleDesc* (*LamBundleDescFn)(void);

typedef struct {
    void*                dl;
    const LamBundleDesc* desc;
    int                  has_metal;
    void*                dev;       // retained id<MTLDevice>
    void*                queue;     // retained id<MTLCommandQueue>
    void*                lib;       // retained id<MTLLibrary>
    void*                scratch;   // LamWebScratch*
    int                  n_psos;
    void**               psos;      // array of retained id<MTLComputePipelineState>
} LampHostHandle;

static void write_err(char* err_buf, size_t err_cap, const char* msg) {
    if (err_buf && err_cap > 0) {
        snprintf(err_buf, err_cap, "%s", msg ? msg : "");
    }
}

__attribute__((visibility("default")))
LampHostHandle* lamp_host_open(const char* bundle_dir, int want_metal, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        if (!bundle_dir) {
            write_err(err_buf, err_cap, "bundle_dir is NULL");
            return NULL;
        }
        LampHostHandle* h = (LampHostHandle*)calloc(1, sizeof(LampHostHandle));
        if (!h) {
            write_err(err_buf, err_cap, "calloc(LampHostHandle) failed");
            return NULL;
        }
        NSString* dir = [NSString stringWithUTF8String:bundle_dir];
        if (!dir) {
            write_err(err_buf, err_cap, "Invalid UTF-8 bundle_dir");
            free(h);
            return NULL;
        }
        NSString* dylibPath = [dir stringByAppendingPathComponent:@"libkernels.dylib"];
        h->dl = dlopen([dylibPath UTF8String], RTLD_NOW | RTLD_LOCAL);
        if (!h->dl) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "dlopen(%s): %s", [dylibPath UTF8String], dlerror());
            free(h);
            return NULL;
        }
        LamBundleDescFn fn = (LamBundleDescFn)dlsym(h->dl, "lam_bundle_descriptor");
        if (!fn) {
            write_err(err_buf, err_cap, "dlsym(lam_bundle_descriptor) failed");
            dlclose(h->dl);
            free(h);
            return NULL;
        }
        h->desc = fn();
        if (!h->desc || h->desc->abi_version != LAM_BUNDLE_ABI_VERSION || h->desc->struct_size < sizeof(LamBundleDesc)) {
            write_err(err_buf, err_cap, "ABI version or struct_size mismatch");
            dlclose(h->dl);
            free(h);
            return NULL;
        }
        if (!h->desc->manifest_json) {
            write_err(err_buf, err_cap, "Bundle descriptor manifest_json is NULL");
            dlclose(h->dl);
            free(h);
            return NULL;
        }

        if (want_metal) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                write_err(err_buf, err_cap, "MTLCreateSystemDefaultDevice() returned nil");
            } else {
                id<MTLCommandQueue> queue = [dev newCommandQueue];
                NSError* err = nil;
                id<MTLLibrary> lib = nil;
                NSString* metallibPath = [dir stringByAppendingPathComponent:@"kernels.metallib"];
                NSString* metalPath = [dir stringByAppendingPathComponent:@"kernels.metal"];
                if ([[NSFileManager defaultManager] fileExistsAtPath:metallibPath]) {
                    NSURL* url = [NSURL fileURLWithPath:metallibPath];
                    lib = [dev newLibraryWithURL:url error:&err];
                }
                if (!lib && [[NSFileManager defaultManager] fileExistsAtPath:metalPath]) {
                    NSString* src = [NSString stringWithContentsOfFile:metalPath encoding:NSUTF8StringEncoding error:&err];
                    if (src) {
                        MTLCompileOptions* opts = [MTLCompileOptions new];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
                        if (@available(macOS 15.0, *)) {
                            opts.mathMode = MTLMathModeSafe;
                            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
                        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
                        }
#else
                        opts.fastMathEnabled = NO;
#endif
                        lib = [dev newLibraryWithSource:src options:opts error:&err];
                    }
                }
                if (!lib || !queue) {
                    if (err && err_buf && err_cap > 0) {
                        snprintf(err_buf, err_cap, "Metal library/queue init failed: %s", [[err localizedDescription] UTF8String]);
                    } else {
                        write_err(err_buf, err_cap, "Metal library or command queue unavailable");
                    }
                } else {
                    NSData* mdata = [NSData dataWithBytes:h->desc->manifest_json length:strlen(h->desc->manifest_json)];
                    id parsed = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&err];
                    NSDictionary* manifest = [parsed isKindOfClass:[NSDictionary class]] ? (NSDictionary*)parsed : nil;
                    id stagesRaw = manifest ? manifest[@"allStageNames"] : nil;
                    NSArray* stages = [stagesRaw isKindOfClass:[NSArray class]] ? (NSArray*)stagesRaw : nil;
                    if (!manifest || !stages) {
                        write_err(err_buf, err_cap, "Malformed bundle manifest JSON or missing allStageNames array");
                    } else {
                        int n = (int)[stages count];
                        h->psos = (void**)calloc((size_t)(n > 0 ? n : 1), sizeof(void*));
                        if (!h->psos) {
                            write_err(err_buf, err_cap, "calloc(psos) failed");
                        } else {
                            h->n_psos = n;
                            int ok = 1;
                            for (int i = 0; i < n; i++) {
                                id item = stages[(NSUInteger)i];
                                if (![item isKindOfClass:[NSString class]]) {
                                    write_err(err_buf, err_cap, "Non-string entry in allStageNames");
                                    ok = 0;
                                    break;
                                }
                                NSString* stageName = (NSString*)item;
                                id<MTLFunction> f = [lib newFunctionWithName:stageName];
                                if (!f) {
                                    if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "Missing Metal stage: %s", [stageName UTF8String]);
                                    ok = 0;
                                    break;
                                }
                                id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&err];
                                if (!pso) {
                                    if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "PSO build failed (%s): %s", [stageName UTF8String], [[err localizedDescription] UTF8String]);
                                    ok = 0;
                                    break;
                                }
                                h->psos[i] = (__bridge_retained void*)pso;
                            }
                            if (ok) {
                                if (!h->desc->create_scratch) {
                                    write_err(err_buf, err_cap, "Bundle descriptor create_scratch is NULL");
                                    ok = 0;
                                } else {
                                    void* devPtr = (__bridge void*)dev;
                                    h->scratch = h->desc->create_scratch(devPtr);
                                    if (!h->scratch) {
                                        write_err(err_buf, err_cap, "create_scratch() returned NULL");
                                        ok = 0;
                                    }
                                }
                            }
                            if (ok) {
                                h->dev = (__bridge_retained void*)dev;
                                h->queue = (__bridge_retained void*)queue;
                                h->lib = (__bridge_retained void*)lib;
                                h->has_metal = 1;
                            } else {
                                for (int i = 0; i < n; i++) {
                                    if (h->psos[i]) { id obj = (__bridge_transfer id)h->psos[i]; (void)obj; }
                                }
                                free(h->psos);
                                h->psos = NULL;
                                h->n_psos = 0;
                            }
                        }
                    }
                }
            }
        }
        return h;
    }
}

__attribute__((visibility("default")))
const char* lamp_host_manifest(LampHostHandle* h) {
    return (h && h->desc) ? h->desc->manifest_json : NULL;
}

__attribute__((visibility("default")))
int lamp_host_has_metal(LampHostHandle* h) {
    return h ? h->has_metal : 0;
}

__attribute__((visibility("default")))
int32_t lamp_host_call_c(
    LampHostHandle* h,
    uint32_t kernel_index,
    const int32_t* dims,
    const void* const* in_bufs,
    const void* const* in_vals,
    void* const* out_bufs,
    void* const* out_vals,
    uint32_t* fault_bits
) {
    if (!h || !h->desc || !h->desc->call_c) return -1;
    uint32_t flt = 0u;
    int32_t rc = h->desc->call_c(kernel_index, dims, in_bufs, in_vals, out_bufs, out_vals, &flt);
    if (fault_bits) *fault_bits = flt;
    return rc;
}

__attribute__((visibility("default")))
int32_t lamp_host_call_metal(
    LampHostHandle* h,
    uint32_t kernel_index,
    const int32_t* dims,
    int32_t n_in_bufs,
    const void* const* in_buf_ptrs,
    const size_t* in_buf_bytes,
    const void* const* in_vals,
    int32_t n_out_bufs,
    void* const* out_buf_ptrs,
    const size_t* out_buf_bytes,
    size_t host_bytes,
    int32_t n_out_vals,
    void* const* out_vals,
    const size_t* out_val_offsets,
    const size_t* out_val_bytes,
    uint32_t* fault_bits,
    double* gpu_ms_out,
    char* err_buf,
    size_t err_cap
) {
    if (!h || !h->has_metal || !h->desc || !h->desc->encode_metal) {
        write_err(err_buf, err_cap, "Metal backend not initialized");
        return -1;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)h->dev;

        __attribute__((objc_precise_lifetime)) NSMutableArray<id<MTLBuffer>>* inArr =
            [NSMutableArray arrayWithCapacity:(NSUInteger)(n_in_bufs > 0 ? n_in_bufs : 1)];
        __attribute__((objc_precise_lifetime)) NSMutableArray<id<MTLBuffer>>* outArr =
            [NSMutableArray arrayWithCapacity:(NSUInteger)(n_out_bufs > 0 ? n_out_bufs : 1)];
        void** inMtl = (void**)calloc((size_t)(n_in_bufs > 0 ? n_in_bufs : 1), sizeof(void*));
        void** outMtl = (void**)calloc((size_t)(n_out_bufs > 0 ? n_out_bufs : 1), sizeof(void*));
        if (!inMtl || !outMtl) {
            free(inMtl);
            free(outMtl);
            write_err(err_buf, err_cap, "calloc(inMtl/outMtl) failed");
            return -2;
        }

        for (int32_t i = 0; i < n_in_bufs; i++) {
            size_t sz = in_buf_bytes[i] > 0 ? in_buf_bytes[i] : 16;
            id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
            if (!b) {
                free(inMtl);
                free(outMtl);
                write_err(err_buf, err_cap, "newBufferWithLength failed for input buffer");
                return -2;
            }
            if (in_buf_ptrs[i] && in_buf_bytes[i] > 0) {
                memcpy([b contents], in_buf_ptrs[i], in_buf_bytes[i]);
            } else {
                memset([b contents], 0, sz);
            }
            [inArr addObject:b];
            inMtl[i] = (__bridge void*)b;
        }

        for (int32_t i = 0; i < n_out_bufs; i++) {
            size_t sz = out_buf_bytes[i] > 0 ? out_buf_bytes[i] : 16;
            id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
            if (!b) {
                free(inMtl);
                free(outMtl);
                write_err(err_buf, err_cap, "newBufferWithLength failed for output buffer");
                return -2;
            }
            memset([b contents], 0, sz);
            [outArr addObject:b];
            outMtl[i] = (__bridge void*)b;
        }

        size_t hostAlloc = host_bytes > 16 ? host_bytes : 16;
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> hostBuf =
            [dev newBufferWithLength:hostAlloc options:MTLResourceStorageModeShared];
        __attribute__((objc_precise_lifetime)) id<MTLBuffer> faultBuf =
            [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if (!hostBuf || !faultBuf) {
            free(inMtl);
            free(outMtl);
            write_err(err_buf, err_cap, "newBufferWithLength failed for host/fault buffer");
            return -2;
        }
        memset([hostBuf contents], 0, hostAlloc);
        *(uint32_t*)[faultBuf contents] = 0u;

        void* cb_io = NULL;
        void* enc_io = NULL;

        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        uint64_t t0 = mach_absolute_time();

        int32_t rc = h->desc->encode_metal(
            kernel_index,
            h->dev, h->queue, &cb_io, &enc_io,
            (__bridge void*)hostBuf, 0,
            (__bridge void*)faultBuf, h->scratch, (const void* const*)h->psos,
            dims,
            (const void* const*)inMtl, in_vals,
            (void* const*)outMtl, out_vals
        );

        id<MTLComputeCommandEncoder> enc = enc_io ? (__bridge_transfer id<MTLComputeCommandEncoder>)enc_io : nil;
        id<MTLCommandBuffer> cb = cb_io ? (__bridge_transfer id<MTLCommandBuffer>)cb_io : nil;
        if (enc) {
            [enc endEncoding];
            enc = nil;
        }
        if (rc == 0 && cb) {
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                NSError* cbErr = cb.error;
                if (cbErr && err_buf && err_cap > 0) {
                    snprintf(err_buf, err_cap, "Metal command buffer failed (status=%ld): %s",
                             (long)cb.status, [[cbErr localizedDescription] UTF8String]);
                } else {
                    write_err(err_buf, err_cap, "Metal command buffer did not complete");
                }
                rc = -3;
            }
        }
        cb = nil;

        uint64_t t1 = mach_absolute_time();
        if (gpu_ms_out) {
            *gpu_ms_out = (double)(t1 - t0) * (double)tb.numer / (double)tb.denom / 1.0e6;
        }
        if (fault_bits) {
            *fault_bits = *(uint32_t*)[faultBuf contents];
        }
        if (rc == 0) {
            for (int32_t i = 0; i < n_out_bufs; i++) {
                if (out_buf_ptrs[i] && out_buf_bytes[i] > 0) {
                    memcpy(out_buf_ptrs[i], [outArr[(NSUInteger)i] contents], out_buf_bytes[i]);
                }
            }
            const uint8_t* hostPtr = (const uint8_t*)[hostBuf contents];
            for (int32_t i = 0; i < n_out_vals; i++) {
                size_t off = out_val_offsets ? out_val_offsets[i] : 0;
                size_t nb = out_val_bytes ? out_val_bytes[i] : 0;
                if (out_vals && out_vals[i] && nb > 0) {
                    if (off + nb <= hostAlloc) {
                        memcpy(out_vals[i], hostPtr + off, nb);
                    } else {
                        write_err(err_buf, err_cap, "out_val offset+size exceeds host_mtl_buf allocation");
                        rc = -4;
                        break;
                    }
                }
            }
        }
        free(inMtl);
        free(outMtl);
        return rc;
    }
}

__attribute__((visibility("default")))
void lamp_host_close(LampHostHandle* h) {
    if (!h) return;
    @autoreleasepool {
        if (h->scratch && h->desc && h->desc->destroy_scratch) {
            h->desc->destroy_scratch(h->scratch);
            h->scratch = NULL;
        }
        if (h->psos) {
            for (int i = 0; i < h->n_psos; i++) {
                if (h->psos[i]) { id obj = (__bridge_transfer id)h->psos[i]; (void)obj; }
            }
            free(h->psos);
            h->psos = NULL;
        }
        if (h->lib) { id obj = (__bridge_transfer id)h->lib; (void)obj; h->lib = NULL; }
        if (h->queue) { id obj = (__bridge_transfer id)h->queue; (void)obj; h->queue = NULL; }
        if (h->dev) { id obj = (__bridge_transfer id)h->dev; (void)obj; h->dev = NULL; }
        if (h->dl) { dlclose(h->dl); h->dl = NULL; }
        free(h);
    }
}
"""


def _ensure_host_dylib() -> ctypes.CDLL:
    """Compile and cache `liblamp_metal_host.dylib` atomically under a file lock."""
    if platform.system() != "Darwin":
        raise RuntimeError("lamp_runtime.py Metal/dylib host currently targets macOS (.lamp dylib)")
    h = hashlib.sha256(_HOST_OBJC_SRC.encode("utf-8")).hexdigest()[:16]
    work = user_work_dir("lamp_host")
    dylib_path = os.path.join(work, f"liblamp_metal_host_{h}.dylib")
    if not os.path.isfile(dylib_path):
        lock_path = os.path.join(work, f".lock_host_{h}")
        with open(lock_path, "w", encoding="utf-8") as lk:
            fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
            if not os.path.isfile(dylib_path):
                pid = os.getpid()
                src_path = os.path.join(work, f"lamp_metal_host_{h}.{pid}.m")
                tmp_out = dylib_path + f".tmp.{pid}"
                try:
                    with open(src_path, "w", encoding="utf-8") as f:
                        f.write(_HOST_OBJC_SRC)
                    cmd = [
                        "clang", "-dynamiclib", "-O3", "-fobjc-arc",
                        src_path,
                        "-framework", "Foundation",
                        "-framework", "Metal",
                        "-o", tmp_out,
                    ]
                    subprocess.run(cmd, check=True)
                    os.replace(tmp_out, dylib_path)
                finally:
                    for p in (src_path, tmp_out):
                        if os.path.exists(p):
                            try:
                                os.remove(p)
                            except OSError:
                                pass
    lib = ctypes.CDLL(dylib_path)
    lib.lamp_host_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.lamp_host_open.restype = ctypes.c_void_p
    lib.lamp_host_manifest.argtypes = [ctypes.c_void_p]
    lib.lamp_host_manifest.restype = ctypes.c_char_p
    lib.lamp_host_has_metal.argtypes = [ctypes.c_void_p]
    lib.lamp_host_has_metal.restype = ctypes.c_int
    lib.lamp_host_call_c.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.lamp_host_call_c.restype = ctypes.c_int32
    lib.lamp_host_call_metal.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.lamp_host_call_metal.restype = ctypes.c_int32
    lib.lamp_host_close.argtypes = [ctypes.c_void_p]
    lib.lamp_host_close.restype = None
    return lib


def _find_lamp_compiler_cmd(root: str = ROOT) -> list[str]:
    """Return a command prefix capable of `compile -target lamp`."""
    try:
        lam_bin = find_lam_bin(root)
        p = subprocess.run([lam_bin, "compile", "-h"], capture_output=True, text=True)
        help_txt = (p.stdout or "") + (p.stderr or "")
        if "lamp" in help_txt:
            return [lam_bin]
    except Exception:
        pass
    laminate_repo = os.path.join(os.path.dirname(os.path.abspath(root)), "laminate")
    if os.path.isdir(os.path.join(laminate_repo, "cmd", "lam")) and shutil.which("go"):
        return ["go", "-C", laminate_repo, "run", "./cmd/lam"]
    raise RuntimeError(
        "No `lam` compiler with `-target lamp` found. Build from ../laminate or set LAM_BIN."
    )


def _collect_local_lay_deps(lay_paths: list[str]) -> list[str]:
    """Collect requested `.lay` paths plus sibling `.lay`/`.lam` files and `stdlib/*.{lam,lay}`."""
    seen: set[str] = set()
    for p in lay_paths:
        ap = os.path.abspath(p)
        seen.add(ap)
        parent = os.path.dirname(ap)
        if os.path.isdir(parent):
            for fn in os.listdir(parent):
                if fn.endswith((".lay", ".lam")):
                    seen.add(os.path.join(parent, fn))
    stdlib_dir = os.path.join(ROOT, "stdlib")
    if os.path.isdir(stdlib_dir):
        for dirpath, _, filenames in os.walk(stdlib_dir):
            for fn in filenames:
                if fn.endswith((".lam", ".lay")):
                    seen.add(os.path.join(dirpath, fn))
    toml_path = os.path.join(ROOT, "laminate.toml")
    if os.path.isfile(toml_path):
        seen.add(toml_path)
    return sorted(seen)


def _source_digest(lay_paths: list[str], metallib: str, compiler_cmd: list[str]) -> str:
    h = hashlib.sha256()
    h.update(f"metallib={metallib}\n".encode("utf-8"))
    h.update(f"cmd={' '.join(compiler_cmd)}\n".encode("utf-8"))
    # Hash compiler binary identity (mtime + size + sha256 if single executable)
    if len(compiler_cmd) == 1 and os.path.isfile(compiler_cmd[0]):
        st = os.stat(compiler_cmd[0])
        h.update(f"lam_bin:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
        with open(compiler_cmd[0], "rb") as fb:
            while True:
                chunk = fb.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
    for p in _collect_local_lay_deps(lay_paths):
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def _bundle_is_complete(bundle_dir: str, expected_digest: str, metallib: str) -> bool:
    dylib = os.path.join(bundle_dir, "libkernels.dylib")
    manifest = os.path.join(bundle_dir, "manifest.json")
    metal_src = os.path.join(bundle_dir, "kernels.metal")
    metallib_file = os.path.join(bundle_dir, "kernels.metallib")
    digest_file = os.path.join(bundle_dir, ".lamp_digest")
    if not (os.path.isfile(dylib) and os.path.isfile(manifest) and os.path.isfile(digest_file)):
        return False
    if metallib == "require" and not os.path.isfile(metallib_file):
        return False
    if not (os.path.isfile(metal_src) or os.path.isfile(metallib_file)):
        return False
    try:
        with open(digest_file, "r", encoding="utf-8") as f:
            return f.read().strip() == expected_digest
    except OSError:
        return False


def compile_lamp_bundle(
    lay_paths: list[str],
    bundle_name: str,
    out_dir: str | None = None,
    metallib: str = "auto",
) -> str:
    """Atomically compile one or more `.lay` corpora into a cached `.lamp` plugin bundle directory."""
    abs_paths = [os.path.abspath(p) for p in lay_paths]
    compiler_cmd = _find_lamp_compiler_cmd()
    digest = _source_digest(abs_paths, metallib, compiler_cmd)
    if out_dir is None:
        base = user_work_dir("lamp_bundles")
        out_dir = os.path.join(base, f"{bundle_name}_{digest}.lamp")
    else:
        out_dir = os.path.abspath(out_dir)

    if _bundle_is_complete(out_dir, digest, metallib):
        return out_dir

    parent = os.path.dirname(out_dir)
    os.makedirs(parent, exist_ok=True)
    lock_path = os.path.join(parent, f".lock_{os.path.basename(out_dir)}")
    with open(lock_path, "w", encoding="utf-8") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        if _bundle_is_complete(out_dir, digest, metallib):
            return out_dir
        tmp_dir = f"{out_dir}.tmp.{os.getpid()}"
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)
        os.makedirs(tmp_dir, exist_ok=True)
        try:
            cmd = compiler_cmd + [
                "compile", "-target", "lamp",
                "-bundle", bundle_name,
                "-metallib", metallib,
                "-out", tmp_dir,
            ] + abs_paths
            subprocess.run(cmd, check=True)
            with open(os.path.join(tmp_dir, ".lamp_digest"), "w", encoding="utf-8") as f:
                f.write(digest + "\n")
            if os.path.exists(out_dir):
                old_dir = f"{out_dir}.old.{os.getpid()}"
                if os.path.exists(old_dir):
                    shutil.rmtree(old_dir)
                os.replace(out_dir, old_dir)
                try:
                    os.replace(tmp_dir, out_dir)
                finally:
                    shutil.rmtree(old_dir, ignore_errors=True)
            else:
                os.replace(tmp_dir, out_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
    return out_dir


_SCALAR_DTYPES_METAL: dict[str, np.dtype] = {
    "f32": np.dtype("<f4"),
    "f64": np.dtype("<f8"),
    "i32": np.dtype("<i4"),
    "u8": np.dtype("u1"),  # raw file bytes (native plugins such as cad_import.lamp)
    "bool": np.dtype("<?"),
    "zero": np.dtype("V0"),
}

# Laminate TargetC widens F32 leaves to 64-bit IEEE double (see LayElemLayout in lay_vm.go).
_SCALAR_DTYPES_C: dict[str, np.dtype] = {
    "f32": np.dtype("<f8"),
    "f64": np.dtype("<f8"),
    "i32": np.dtype("<i4"),
    "u8": np.dtype("u1"),
    "bool": np.dtype("<?"),
    "zero": np.dtype("V0"),
}


def _eval_dim_expr(expr: str, dim_map: dict[str, int]) -> int | None:
    """Safely evaluate simple manifest `dimExpr` expressions (identifiers, ints, `*`, `+`, `-`, `()`)."""
    s = (expr or "").strip()
    if not s:
        return None
    if s in dim_map:
        return int(dim_map[s])
    # Allow only identifier/int tokens and +, -, *, (, ), whitespace
    if not re.fullmatch(r"[A-Za-z0-9_+\-*()\s]+", s):
        return None
    try:
        val = eval(s, {"__builtins__": {}}, dim_map)  # noqa: S307
        if isinstance(val, int) and not isinstance(val, bool):
            return int(val)
    except Exception:
        return None
    return None


class LampPlugin:
    """Loaded `.lamp` plugin exposing both C99 CPU and Apple Silicon Metal GPU dispatch."""

    def __init__(self, bundle_dir: str, use_metal: bool = True):
        self.bundle_dir = os.path.abspath(bundle_dir)
        self._lib = _ensure_host_dylib()
        err_buf = ctypes.create_string_buffer(512)
        self._handle = self._lib.lamp_host_open(
            self.bundle_dir.encode("utf-8"),
            1 if use_metal else 0,
            err_buf,
            len(err_buf),
        )
        if not self._handle:
            raise RuntimeError(f"Failed to load .lamp bundle {self.bundle_dir}: {err_buf.value.decode('utf-8', 'replace')}")
        m_raw = self._lib.lamp_host_manifest(self._handle)
        if not m_raw:
            self.close()
            raise RuntimeError(f".lamp bundle {self.bundle_dir} returned NULL manifest")
        self.manifest: dict[str, Any] = json.loads(m_raw.decode("utf-8"))
        self.has_metal: bool = bool(self._lib.lamp_host_has_metal(self._handle))
        self.metal_init_error: str = (
            err_buf.value.decode("utf-8", "replace") if (use_metal and not self.has_metal) else ""
        )
        self.structs: dict[str, Any] = self.manifest.get("structs", {})
        self.kernels: dict[str, Any] = self.manifest.get("kernels", {})
        self._by_short: dict[str, dict[str, Any]] = {}
        self._ambiguous_short: set[str] = set()
        for fq, info in self.kernels.items():
            self._by_short[fq] = info
            sel = info["selector"]
            if sel in self._by_short and sel not in self.kernels:
                self._ambiguous_short.add(sel)
            elif sel not in self._ambiguous_short:
                self._by_short[sel] = info
        for sel in self._ambiguous_short:
            self._by_short.pop(sel, None)
        self._dtype_cache: dict[tuple[str, str], np.dtype] = {}

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.lamp_host_close(self._handle)
            self._handle = None

    def __enter__(self) -> "LampPlugin":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def kernel_info(self, name: str) -> dict[str, Any]:
        if name in self._ambiguous_short:
            raise KeyError(
                f"Ambiguous short kernel selector {name!r}; use a fully-qualified name from {list(self.kernels.keys())}"
            )
        if name not in self._by_short:
            raise KeyError(f"Unknown kernel {name!r}; available: {list(self.kernels.keys())}")
        return self._by_short[name]

    def dtype_for(self, type_name: str, backend: str = "c") -> np.dtype:
        """Build exact NumPy structured dtype for a manifest type in C99 or Metal ABI."""
        if backend not in ("c", "metal"):
            raise ValueError(f"Unknown backend {backend!r} (expected 'c' or 'metal')")
        key = (type_name, backend)
        if key in self._dtype_cache:
            return self._dtype_cache[key]
        scalars = _SCALAR_DTYPES_METAL if backend == "metal" else _SCALAR_DTYPES_C
        if type_name in scalars:
            dt = scalars[type_name]
            self._dtype_cache[key] = dt
            return dt
        if type_name not in self.structs:
            raise KeyError(f"Unknown manifest type {type_name!r}")
        st = self.structs[type_name]
        is_metal = (backend == "metal")
        itemsize = int(st["metalSize"] if is_metal else st["cSize"])
        kind = st["kind"]
        if kind in ("struct", "tuple"):
            fields = st.get("fields") or []
            if not fields:
                dt = np.dtype(f"V{itemsize}")
            else:
                names: list[str] = []
                formats: list[np.dtype] = []
                offsets: list[int] = []
                for fld in fields:
                    names.append(fld["name"])
                    formats.append(self.dtype_for(fld["type"], backend))
                    offsets.append(int(fld["metalOffset"] if is_metal else fld["cOffset"]))
                dt = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": itemsize})
        elif kind == "array":
            el_dt = self.dtype_for(st["elem"], backend)
            dt = np.dtype((el_dt, (int(st["len"]),)))
        elif kind == "zero":
            dt = np.dtype(f"V{itemsize}")
        else:
            raise ValueError(f"Unsupported struct kind {kind!r}")
        self._dtype_cache[key] = dt
        return dt

    def _assign_struct_value(self, target: Any, type_name: str, value: Any, backend: str) -> None:
        if isinstance(value, dict) and type_name in self.structs:
            st = self.structs[type_name]
            fld_types = {f["name"]: f["type"] for f in (st.get("fields") or [])}
            for k, v in value.items():
                if k not in fld_types:
                    raise KeyError(f"Unknown field {k!r} for struct {type_name!r}")
                ft = fld_types[k]
                if isinstance(v, dict) and ft in self.structs:
                    self._assign_struct_value(target[k], ft, v, backend)
                else:
                    target[k] = v
        else:
            raise TypeError(f"Expected dict for struct {type_name!r}, got {type(value).__name__}")

    def pack_struct(self, type_name: str, values: dict[str, Any], backend: str = "c") -> np.ndarray:
        """Pack a Python dict (including nested struct dicts) into a 1-element NumPy array with exact ABI layout."""
        dt = self.dtype_for(type_name, backend)
        arr = np.zeros(1, dtype=dt)
        self._assign_struct_value(arr[0], type_name, values, backend)
        return arr

    def call(
        self,
        kernel_name: str,
        dims: dict[str, int] | list[int],
        in_bufs: list[np.ndarray],
        in_vals: list[np.ndarray] | None = None,
        out_lengths: list[int] | None = None,
        backend: str = "c",
    ) -> tuple[list[np.ndarray], list[np.ndarray], int, float]:
        """
        Invoke a kernel in this `.lamp` bundle on `backend="c"` or `backend="metal"`.

        Returns `(out_bufs, out_vals, fault_bits, elapsed_ms)`.
        """
        if backend not in ("c", "metal"):
            raise ValueError(f"Unknown backend {backend!r} (expected 'c' or 'metal')")
        info = self.kernel_info(kernel_name)
        kidx = int(info["index"])
        dim_names: list[str] = info.get("dims", [])
        if isinstance(dims, dict):
            missing = [d for d in dim_names if d not in dims]
            if missing:
                raise ValueError(f"{kernel_name}: missing dims {missing}; expected {dim_names}")
            dim_vals = [int(dims[d]) for d in dim_names]
            dim_map = {d: int(dims[d]) for d in dim_names}
        else:
            if len(dims) != len(dim_names):
                raise ValueError(f"{kernel_name}: expected {len(dim_names)} dims ({dim_names}), got {len(dims)}")
            dim_vals = [int(x) for x in dims]
            dim_map = {d: v for d, v in zip(dim_names, dim_vals)}
        for d, v in dim_map.items():
            if v < 0:
                raise ValueError(f"{kernel_name}: dim {d}={v} must be non-negative")
        dims_arr = (ctypes.c_int32 * max(1, len(dim_vals)))(*dim_vals) if dim_vals else (ctypes.c_int32 * 1)(0)

        in_vals = in_vals or []
        in_buf_params = [p for p in info["inputs"] if p["kind"] == "buf"]
        in_val_params = [p for p in info["inputs"] if p["kind"] == "val"]
        if len(in_bufs) != len(in_buf_params):
            raise ValueError(f"{kernel_name}: expected {len(in_buf_params)} in_bufs, got {len(in_bufs)}")
        if len(in_vals) != len(in_val_params):
            raise ValueError(f"{kernel_name}: expected {len(in_val_params)} in_vals, got {len(in_vals)}")

        in_buf_arrs: list[np.ndarray] = []
        for p, raw in zip(in_buf_params, in_bufs):
            exp_dt = self.dtype_for(p["type"], "metal")
            arr = np.ascontiguousarray(raw)
            if arr.dtype.itemsize != exp_dt.itemsize:
                raise TypeError(
                    f"{kernel_name}: in_buf {p['name']!r} expected itemsize {exp_dt.itemsize} "
                    f"(Metal {p['type']}), got dtype {arr.dtype} (itemsize {arr.dtype.itemsize})"
                )
            exp_len = _eval_dim_expr(p.get("dimExpr", ""), dim_map)
            if exp_len is not None and arr.size != exp_len:
                raise ValueError(
                    f"{kernel_name}: in_buf {p['name']!r} expected {exp_len} elements ({p.get('dimExpr')}), got {arr.size}"
                )
            in_buf_arrs.append(arr)

        in_val_arrs: list[np.ndarray] = []
        for p, raw in zip(in_val_params, in_vals):
            exp_dt = self.dtype_for(p["type"], backend)
            arr = np.ascontiguousarray(raw)
            if arr.nbytes != exp_dt.itemsize:
                raise TypeError(
                    f"{kernel_name}: in_val {p['name']!r} expected {exp_dt.itemsize} bytes "
                    f"({backend} {p['type']}), got {arr.nbytes} bytes (dtype={arr.dtype})"
                )
            in_val_arrs.append(arr)

        # Allocate outputs according to manifest:
        # `.lamp` unifies ALL buffer ABIs (`in_bufs` / `out_bufs`) to Metal layout for both
        # `call_c` and `encode_metal`, while scalar/struct `in_vals` / `out_vals` use the
        # target backend layout (`call_c` writes `out_vals`, `encode_metal` writes `host_mtl_buf`).
        out_buf_params = [p for p in info["outputs"] if p["kind"] == "buf"]
        out_val_params = [p for p in info["outputs"] if p["kind"] == "val"]
        if out_lengths is None:
            out_lengths = []
            for p in out_buf_params:
                ev = _eval_dim_expr(p.get("dimExpr", ""), dim_map)
                if ev is not None:
                    out_lengths.append(ev)
                else:
                    raise ValueError(f"{kernel_name}: must pass out_lengths for output {p['name']} (dimExpr={p.get('dimExpr')!r})")
        if len(out_lengths) != len(out_buf_params):
            raise ValueError(f"{kernel_name}: expected {len(out_buf_params)} out_lengths, got {len(out_lengths)}")
        for p, n in zip(out_buf_params, out_lengths):
            if int(n) < 0:
                raise ValueError(f"{kernel_name}: out_length for {p['name']!r} must be >= 0, got {n}")
            ev = _eval_dim_expr(p.get("dimExpr", ""), dim_map)
            if ev is not None and int(n) != ev:
                raise ValueError(
                    f"{kernel_name}: out_length for {p['name']!r} is {n}, but manifest dimExpr {p.get('dimExpr')!r} evaluates to {ev}"
                )

        out_buf_arrs = [
            np.zeros(int(n), dtype=self.dtype_for(p["type"], "metal"))
            for p, n in zip(out_buf_params, out_lengths)
        ]
        out_val_arrs = [
            np.zeros(1, dtype=self.dtype_for(p["type"], backend))
            for p in out_val_params
        ]

        c_in_bufs = (ctypes.c_void_p * max(1, len(in_buf_arrs)))(*[b.ctypes.data for b in in_buf_arrs])
        c_in_vals = (ctypes.c_void_p * max(1, len(in_val_arrs)))(*[v.ctypes.data for v in in_val_arrs])
        c_out_bufs = (ctypes.c_void_p * max(1, len(out_buf_arrs)))(*[b.ctypes.data for b in out_buf_arrs])
        c_out_vals = (ctypes.c_void_p * max(1, len(out_val_arrs)))(*[v.ctypes.data for v in out_val_arrs])
        flt = ctypes.c_uint32(0)

        if backend == "metal":
            if not self.has_metal:
                raise RuntimeError(
                    f"Metal backend unavailable on this LampPlugin instance"
                    + (f" ({self.metal_init_error})" if self.metal_init_error else "")
                )
            c_in_sz = (ctypes.c_size_t * max(1, len(in_buf_arrs)))(*[b.nbytes for b in in_buf_arrs])
            c_out_sz = (ctypes.c_size_t * max(1, len(out_buf_arrs)))(*[b.nbytes for b in out_buf_arrs])
            host_bytes = int(info.get("hostBytes", 0))
            out_val_offsets = [int(p.get("hostOffset", 0)) for p in out_val_params]
            out_val_sizes = [int(v.nbytes) for v in out_val_arrs]
            for off, nb in zip(out_val_offsets, out_val_sizes):
                host_bytes = max(host_bytes, off + nb)
            c_ov_off = (ctypes.c_size_t * max(1, len(out_val_offsets)))(*out_val_offsets)
            c_ov_sz = (ctypes.c_size_t * max(1, len(out_val_sizes)))(*out_val_sizes)
            gpu_ms = ctypes.c_double(0.0)
            err_buf = ctypes.create_string_buffer(512)
            rc = self._lib.lamp_host_call_metal(
                self._handle, kidx, dims_arr,
                len(in_buf_arrs), c_in_bufs, c_in_sz, c_in_vals,
                len(out_buf_arrs), c_out_bufs, c_out_sz,
                host_bytes,
                len(out_val_arrs), c_out_vals, c_ov_off, c_ov_sz,
                ctypes.byref(flt), ctypes.byref(gpu_ms),
                err_buf, len(err_buf),
            )
            if rc != 0:
                detail = err_buf.value.decode("utf-8", "replace")
                raise RuntimeError(f"lamp_host_call_metal({kernel_name}) failed with rc={rc}" + (f": {detail}" if detail else ""))
            return out_buf_arrs, out_val_arrs, int(flt.value), float(gpu_ms.value)
        else:
            t0 = time.perf_counter()
            rc = self._lib.lamp_host_call_c(
                self._handle, kidx, dims_arr,
                c_in_bufs, c_in_vals, c_out_bufs, c_out_vals,
                ctypes.byref(flt),
            )
            ms = (time.perf_counter() - t0) * 1000.0
            if rc != 0:
                raise RuntimeError(f"lamp_host_call_c({kernel_name}) failed with rc={rc}")
            return out_buf_arrs, out_val_arrs, int(flt.value), ms
