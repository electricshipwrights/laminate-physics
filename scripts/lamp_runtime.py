#!/usr/bin/env python3
"""
Generic `.lamp` Dynamic Plugin Runtime Host (C99 CPU + Apple Silicon Metal GPU)
===============================================================================

Builds, caches, loads, and dispatches any Laminate `.lamp` plugin bundle
(`libkernels.dylib` + `kernels.metallib`/`kernels.metal` + `manifest.json`)
via the standard `LamBundleDesc` ABI (`lam_bundle_descriptor()`).

Features:
  - Automatic source-digest-keyed `.lamp` bundle build & caching via `lam compile -target lamp`
  - Manifest-driven NumPy structured dtype builder for both C99 (`cOffset`/`cSize`) and
    Metal (`metalOffset`/`metalSize`) layouts — zero hardcoded struct offsets
  - Native C99 dispatch (`desc->call_c`) and Apple Silicon Metal GPU dispatch
    (`desc->encode_metal` with `fastMathEnabled = NO` preserving exact IEEE-754 F64)
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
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
    char                 last_err[512];
} LampHostHandle;

static void set_err(LampHostHandle* h, const char* msg) {
    if (!h) return;
    snprintf(h->last_err, sizeof(h->last_err), "%s", msg ? msg : "");
}

__attribute__((visibility("default")))
LampHostHandle* lamp_host_open(const char* bundle_dir, int want_metal, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        LampHostHandle* h = (LampHostHandle*)calloc(1, sizeof(LampHostHandle));
        if (!h) return NULL;
        NSString* dir = [NSString stringWithUTF8String:bundle_dir];
        NSString* dylibPath = [dir stringByAppendingPathComponent:@"libkernels.dylib"];
        h->dl = dlopen([dylibPath UTF8String], RTLD_NOW | RTLD_LOCAL);
        if (!h->dl) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "dlopen(%s): %s", [dylibPath UTF8String], dlerror());
            free(h);
            return NULL;
        }
        LamBundleDescFn fn = (LamBundleDescFn)dlsym(h->dl, "lam_bundle_descriptor");
        if (!fn) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "dlsym(lam_bundle_descriptor) failed");
            dlclose(h->dl);
            free(h);
            return NULL;
        }
        h->desc = fn();
        if (!h->desc || h->desc->abi_version != LAM_BUNDLE_ABI_VERSION) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "ABI version mismatch");
            dlclose(h->dl);
            free(h);
            return NULL;
        }

        if (want_metal) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev) {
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
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
                        lib = [dev newLibraryWithSource:src options:opts error:&err];
                    }
                }
                if (lib && queue) {
                    NSData* mdata = [NSData dataWithBytes:h->desc->manifest_json length:strlen(h->desc->manifest_json)];
                    NSDictionary* manifest = [NSJSONSerialization JSONObjectWithData:mdata options:0 error:&err];
                    NSArray<NSString*>* stages = manifest[@"allStageNames"];
                    int n = (int)[stages count];
                    h->psos = (void**)calloc((size_t)(n > 0 ? n : 1), sizeof(void*));
                    h->n_psos = n;
                    int ok = 1;
                    for (int i = 0; i < n; i++) {
                        id<MTLFunction> f = [lib newFunctionWithName:stages[i]];
                        if (!f) {
                            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "Missing Metal stage: %s", [stages[i] UTF8String]);
                            ok = 0;
                            break;
                        }
                        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&err];
                        if (!pso) {
                            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "PSO build failed (%s): %s", [stages[i] UTF8String], [[err localizedDescription] UTF8String]);
                            ok = 0;
                            break;
                        }
                        h->psos[i] = (__bridge_retained void*)pso;
                    }
                    if (ok) {
                        h->dev = (__bridge_retained void*)dev;
                        h->queue = (__bridge_retained void*)queue;
                        h->lib = (__bridge_retained void*)lib;
                        h->scratch = h->desc->create_scratch(h->dev);
                        h->has_metal = 1;
                    } else {
                        for (int i = 0; i < n; i++) {
                            if (h->psos[i]) { id obj = (__bridge_transfer id)h->psos[i]; (void)obj; }
                        }
                        free(h->psos);
                        h->psos = NULL;
                        h->n_psos = 0;
                    }
                } else if (err && err_buf && err_cap > 0) {
                    snprintf(err_buf, err_cap, "Metal library load failed: %s", [[err localizedDescription] UTF8String]);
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
    void* const* out_vals,
    uint32_t* fault_bits,
    double* gpu_ms_out
) {
    if (!h || !h->has_metal || !h->desc || !h->desc->encode_metal) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)h->dev;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)h->queue;

        NSMutableArray<id<MTLBuffer>>* inArr = [NSMutableArray arrayWithCapacity:(NSUInteger)(n_in_bufs > 0 ? n_in_bufs : 1)];
        void** inMtl = (void**)calloc((size_t)(n_in_bufs > 0 ? n_in_bufs : 1), sizeof(void*));
        for (int32_t i = 0; i < n_in_bufs; i++) {
            size_t sz = in_buf_bytes[i] > 0 ? in_buf_bytes[i] : 16;
            id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
            if (in_buf_ptrs[i] && in_buf_bytes[i] > 0) memcpy([b contents], in_buf_ptrs[i], in_buf_bytes[i]);
            [inArr addObject:b];
            inMtl[i] = (__bridge void*)b;
        }

        NSMutableArray<id<MTLBuffer>>* outArr = [NSMutableArray arrayWithCapacity:(NSUInteger)(n_out_bufs > 0 ? n_out_bufs : 1)];
        void** outMtl = (void**)calloc((size_t)(n_out_bufs > 0 ? n_out_bufs : 1), sizeof(void*));
        for (int32_t i = 0; i < n_out_bufs; i++) {
            size_t sz = out_buf_bytes[i] > 0 ? out_buf_bytes[i] : 16;
            id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
            memset([b contents], 0, sz);
            [outArr addObject:b];
            outMtl[i] = (__bridge void*)b;
        }

        id<MTLBuffer> faultBuf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        *(uint32_t*)[faultBuf contents] = 0u;

        void* cb_io = NULL;
        void* enc_io = NULL;

        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        uint64_t t0 = mach_absolute_time();

        int32_t rc = h->desc->encode_metal(
            kernel_index,
            h->dev, h->queue, &cb_io, &enc_io,
            NULL, 0,
            (__bridge void*)faultBuf, h->scratch, (const void* const*)h->psos,
            dims,
            (const void* const*)inMtl, in_vals,
            (void* const*)outMtl, out_vals
        );

        id<MTLComputeCommandEncoder> enc = enc_io ? (__bridge_transfer id<MTLComputeCommandEncoder>)enc_io : nil;
        id<MTLCommandBuffer> cb = cb_io ? (__bridge_transfer id<MTLCommandBuffer>)cb_io : nil;
        if (enc) { [enc endEncoding]; enc = nil; }
        if (cb) { [cb commit]; [cb waitUntilCompleted]; cb = nil; }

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
    """Compile and cache `liblamp_metal_host.dylib` (macOS Objective-C Metal + C99 `.lamp` host)."""
    if platform.system() != "Darwin":
        raise RuntimeError("lamp_runtime.py Metal/dylib host currently targets macOS (.lamp dylib)")
    h = hashlib.sha256(_HOST_OBJC_SRC.encode("utf-8")).hexdigest()[:16]
    work = user_work_dir("lamp_host")
    dylib_path = os.path.join(work, f"liblamp_metal_host_{h}.dylib")
    if not os.path.isfile(dylib_path):
        src_path = os.path.join(work, f"lamp_metal_host_{h}.m")
        tmp_out = dylib_path + f".tmp.{os.getpid()}"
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
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double),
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


def _source_digest(lay_paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(os.path.abspath(x) for x in lay_paths):
        h.update(p.encode("utf-8"))
        with open(p, "rb") as f:
            h.update(f.read())
    stdlib_dir = os.path.join(ROOT, "stdlib")
    if os.path.isdir(stdlib_dir):
        for fn in sorted(os.listdir(stdlib_dir)):
            if fn.endswith(".lam"):
                h.update(fn.encode("utf-8"))
                with open(os.path.join(stdlib_dir, fn), "rb") as f:
                    h.update(f.read())
    return h.hexdigest()[:16]


def compile_lamp_bundle(
    lay_paths: list[str],
    bundle_name: str,
    out_dir: str | None = None,
    metallib: str = "auto",
) -> str:
    """Compile one or more `.lay` corpora into a cached `.lamp` plugin bundle directory."""
    abs_paths = [os.path.abspath(p) for p in lay_paths]
    digest = _source_digest(abs_paths)
    if out_dir is None:
        base = user_work_dir("lamp_bundles")
        out_dir = os.path.join(base, f"{bundle_name}_{digest}.lamp")
    dylib = os.path.join(out_dir, "libkernels.dylib")
    manifest = os.path.join(out_dir, "manifest.json")
    if os.path.isfile(dylib) and os.path.isfile(manifest):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    cmd = _find_lamp_compiler_cmd() + [
        "compile", "-target", "lamp",
        "-bundle", bundle_name,
        "-metallib", metallib,
        "-out", out_dir,
    ] + abs_paths
    subprocess.run(cmd, check=True)
    return out_dir


_SCALAR_DTYPES_METAL: dict[str, np.dtype] = {
    "f32": np.dtype("<f4"),
    "f64": np.dtype("<f8"),
    "i32": np.dtype("<i4"),
    "bool": np.dtype("<?"),
}

# Laminate TargetC widens F32 leaves to 64-bit IEEE double (see LayElemLayout in lay_vm.go).
_SCALAR_DTYPES_C: dict[str, np.dtype] = {
    "f32": np.dtype("<f8"),
    "f64": np.dtype("<f8"),
    "i32": np.dtype("<i4"),
    "bool": np.dtype("<?"),
}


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
        self.manifest: dict[str, Any] = json.loads(m_raw.decode("utf-8"))
        self.has_metal: bool = bool(self._lib.lamp_host_has_metal(self._handle))
        self.structs: dict[str, Any] = self.manifest.get("structs", {})
        self.kernels: dict[str, Any] = self.manifest.get("kernels", {})
        self._by_short: dict[str, dict[str, Any]] = {}
        for fq, info in self.kernels.items():
            self._by_short[fq] = info
            self._by_short[info["selector"]] = info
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
        if name not in self._by_short:
            raise KeyError(f"Unknown kernel {name!r}; available: {list(self.kernels.keys())}")
        return self._by_short[name]

    def dtype_for(self, type_name: str, backend: str = "c") -> np.dtype:
        """Build exact NumPy structured dtype for a manifest type in C99 or Metal ABI."""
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
            names: list[str] = []
            formats: list[np.dtype] = []
            offsets: list[int] = []
            for fld in st["fields"]:
                names.append(fld["name"])
                formats.append(self.dtype_for(fld["type"], backend))
                offsets.append(int(fld["metalOffset"] if is_metal else fld["cOffset"]))
            dt = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": itemsize})
        elif kind == "array":
            el_dt = self.dtype_for(st["elem"], backend)
            dt = np.dtype((el_dt, (int(st["len"]),)))
        else:
            raise ValueError(f"Unsupported struct kind {kind!r}")
        self._dtype_cache[key] = dt
        return dt

    def pack_struct(self, type_name: str, values: dict[str, Any], backend: str = "c") -> np.ndarray:
        """Pack a Python dict into a 1-element NumPy array with exact ABI layout."""
        dt = self.dtype_for(type_name, backend)
        arr = np.zeros(1, dtype=dt)
        for k, v in values.items():
            arr[0][k] = v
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
        info = self.kernel_info(kernel_name)
        kidx = int(info["index"])
        dim_names: list[str] = info.get("dims", [])
        if isinstance(dims, dict):
            dim_vals = [int(dims[d]) for d in dim_names]
        else:
            dim_vals = [int(x) for x in dims]
        dims_arr = (ctypes.c_int32 * max(1, len(dim_vals)))(*dim_vals) if dim_vals else (ctypes.c_int32 * 1)(0)

        in_vals = in_vals or []
        in_buf_arrs = [np.ascontiguousarray(b) for b in in_bufs]
        in_val_arrs = [np.ascontiguousarray(v) for v in in_vals]

        # Allocate outputs according to manifest
        out_buf_params = [p for p in info["outputs"] if p["kind"] == "buf"]
        out_val_params = [p for p in info["outputs"] if p["kind"] == "val"]
        if out_lengths is None:
            out_lengths = []
            for p in out_buf_params:
                de = p.get("dimExpr", "")
                if isinstance(dims, dict) and de in dims:
                    out_lengths.append(int(dims[de]))
                else:
                    raise ValueError(f"Must pass out_lengths for output {p['name']} (dimExpr={de!r})")
        if len(out_lengths) != len(out_buf_params):
            raise ValueError(f"Expected {len(out_buf_params)} out_lengths, got {len(out_lengths)}")

        # Allocate outputs according to manifest:
        # `.lamp` unifies ALL buffer ABIs (`in_bufs` / `out_bufs`) to Metal layout for both
        # `call_c` and `encode_metal` (see `emitShapeCopyMetalToC` / `narrows` in web_compile.go),
        # while scalar/struct `in_vals` / `out_vals` use the target backend layout.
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
                raise RuntimeError("Metal backend unavailable on this LampPlugin instance")
            c_in_sz = (ctypes.c_size_t * max(1, len(in_buf_arrs)))(*[b.nbytes for b in in_buf_arrs])
            c_out_sz = (ctypes.c_size_t * max(1, len(out_buf_arrs)))(*[b.nbytes for b in out_buf_arrs])
            gpu_ms = ctypes.c_double(0.0)
            rc = self._lib.lamp_host_call_metal(
                self._handle, kidx, dims_arr,
                len(in_buf_arrs), c_in_bufs, c_in_sz, c_in_vals,
                len(out_buf_arrs), c_out_bufs, c_out_sz, c_out_vals,
                ctypes.byref(flt), ctypes.byref(gpu_ms),
            )
            if rc != 0:
                raise RuntimeError(f"lamp_host_call_metal({kernel_name}) failed with rc={rc}")
            return out_buf_arrs, out_val_arrs, int(flt.value), float(gpu_ms.value)
        elif backend == "c":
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
        else:
            raise ValueError(f"Unknown backend {backend!r} (expected 'c' or 'metal')")
