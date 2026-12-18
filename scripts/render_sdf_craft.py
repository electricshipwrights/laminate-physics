#!/usr/bin/env python3
"""
Apple Silicon Metal GPU 3D Visualizer for Laminate C1 Quadratic B-Spline CSG SDF Bricks
(`lam_sdf_brick/sdf_raymarch.lay`).

Prerequisites:
  - Sibling `../network-surface` checkout built via `npm run build` (`dist/index.js`).

Bakes a 3-component `network-surface` variational B-spline catamaran:
  - Comp 0: `warped-planing` hard-chine demihull (`demiOff = 0.42 m`, 3.0 m scale)
  - Comp 1: Arched bridgedeck wetdeck tunnel (`csgOp = 1`, C2 smooth union `smoothK = 0.045 m`)
  - Comp 2: Recessed aft cockpit (`csgOp = 3`, C2 smooth subtract `smoothK = 0.025 m`)

Renders 4 high-resolution (960x600) PNGs directly on Apple Metal GPU via `render_sdf_craft`:
  1. `catamaran_tunnel_studio.png`  — Bow 3/4 view looking into the arched bridgedeck tunnel & waterline
  2. `catamaran_cutcells_3d.png`    — Split 3D CFD cut-cell voxel shell (`0.06 < chi < 0.94`, dx=5 cm)
  3. `catamaran_cutaway_slice.png`  — 3D CSG transverse cutaway showing SDF iso-contours & cut-cell band
  4. `catamaran_cockpit_aft.png`    — Elevated aft 3/4 view showing C2 smooth-subtracted cockpit & chines
"""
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
from lam_cli import find_lam_bin

CORPUS = os.path.join(ROOT, "lam_sdf_brick", "sdf_raymarch.lay")
BUILD_DIR = "/tmp/lam_sdf_raymarch_runner"
DEFAULT_OUT_DIR = os.path.join(ROOT, "lam_sdf_brick", "renders")


def _clang_cmd():
    clt = "/Library/Developer/CommandLineTools/usr/bin/clang"
    sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
    if os.path.isfile(clt) and os.path.isdir(sdk):
        return [clt, "-isysroot", sdk]
    return ["clang"]


def write_png_rgb(path: str, rgb_u8: np.ndarray):
    """Zero-dependency 24-bit RGB PNG writer using stdlib zlib."""
    h, w, _ = rgb_u8.shape
    raw = bytearray()
    for y in range(h):
        raw.append(0)  # filter type 0 (None)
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


def bake_3comp_catamaran_atlas(atlas_bin_path: str):
    """Bakes demihull + arched bridgedeck tunnel + recessed cockpit from `network-surface`."""
    js = f"""
import fs from "node:fs";
import * as ns from {json.dumps(os.path.join(NS_ROOT, "dist", "index.js"))};
import {{ HULL_ZOO }} from {json.dumps(os.path.join(NS_ROOT, "zoo.ts"))};

// 1. Demihull: `warped-planing` hard-chine hull scaled to ~2.7 m, centered in x, floating at ~42% depth at z=0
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

// 2. Cathedral-arched bridgedeck wetdeck tunnel (y >= 0, spans x in [-0.72, +1.08], y in [0, 0.56] overlapping demihull at demi=0.52)
function makeBoxyBridge(x0, x1, yMax, zBotCenter, zBotEdge, zTop, bowLiftMax = 0.018) {{
  const uVals = [0, 0.25, 0.5, 0.75, 1.0];
  const vVals = [0, 0.25, 0.5, 0.75, 1.0];
  const groups = uVals.map((u, idx) => {{
    const x = x0 + (x1 - x0) * u;
    const samples = [], targets = [];
    // Gentle leading-edge wave-piercing bow rise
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

// 3. Recessed aft cockpit cutout (C2 smooth-subtracted out of bridgedeck top, 4.0 cm solid sole above arch crown!)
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


def compile_raymarch_runner():
    os.makedirs(BUILD_DIR, exist_ok=True)
    lam_bin = find_lam_bin(ROOT)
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

// Args: <atlas.bin> <B> <comps.bin> <shots.json_like_bin> <out_dir>
// Actually takes: <atlas.bin> <B> <comps.txt> <shots.txt>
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

        FILE* fs = fopen(argv[4], "r");
        int nShots = 0;
        if (fscanf(fs, "%d", &nShots) != 1) return 8;
        for (int s = 0; s < nShots; s++) {{
            char outRaw[512];
            int w, h, mode, showW;
            float ex, ey, ez, lx, ly, lz, fov, dx, eps, sliceX;
            if (fscanf(fs, "%511s %d %d %d %f %f %f %f %f %f %f %f %f %f %d",
                       outRaw, &w, &h, &mode, &ex, &ey, &ez, &lx, &ly, &lz, &fov, &dx, &eps, &sliceX, &showW) != 15) return 9;
            int32_t P = w * h;
            id<MTLBuffer> outBuf = [dev newBufferWithLength:(NSUInteger)P * 12u options:MTLResourceStorageModeShared];
            {t_rcfg} rcfg; memset(&rcfg, 0, sizeof(rcfg));
            rcfg.f_width = w; rcfg.f_height = h; rcfg.f_mode = mode;
            rcfg.f_eye.f_x = ex; rcfg.f_eye.f_y = ey; rcfg.f_eye.f_z = ez;
            rcfg.f_lookAt.f_x = lx; rcfg.f_lookAt.f_y = ly; rcfg.f_lookAt.f_z = lz;
            rcfg.f_upHint.f_x = 0.0f; rcfg.f_upHint.f_y = 0.0f; rcfg.f_upHint.f_z = 1.0f;
            rcfg.f_tanHalfFov = fov;
            rcfg.f_boxMin.f_x = -1.65f; rcfg.f_boxMin.f_y = -1.10f; rcfg.f_boxMin.f_z = -0.40f;
            rcfg.f_boxMax.f_x =  1.65f; rcfg.f_boxMax.f_y =  1.10f; rcfg.f_boxMax.f_z =  0.50f;
            rcfg.f_dx = dx; rcfg.f_epsSdf = eps; rcfg.f_sliceX = sliceX; rcfg.f_showWater = (uint8_t)showW;
            uint32_t flt = 0u;
            double t0 = CACurrentMediaTime();
            lam_geom__sdf_raymarch__render_sdf_craft_metal_run(dev, q, psos, B, P, atlasBuf, comps, cg, quat, rcfg, outBuf, &flt);
            double ms = (CACurrentMediaTime() - t0) * 1e3;
            printf("shot %d (%s, %dx%d, mode=%d): %.2f ms (fault=0x%x)\\n", s, outRaw, w, h, mode, ms, flt);
            FILE* fo = fopen(outRaw, "wb");
            fwrite([outBuf contents], 12, (size_t)P, fo);
            fclose(fo);
        }}
        fclose(fs);
        return 0;
    }}
}}
"""
    open(runner_m, "w", encoding="utf-8").write(runner_src)
    runner_bin = os.path.join(BUILD_DIR, "render_runner")
    subprocess.run(
        _clang_cmd() + ["-O3", "-ffp-contract=off", "-fobjc-arc", runner_m,
                        "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", runner_bin],
        check=True,
    )
    return runner_bin


def main():
    build_only = "--build-only" in sys.argv
    run_only = "--run-only" in sys.argv
    out_dir = DEFAULT_OUT_DIR
    for i, arg in enumerate(sys.argv):
        if arg == "--out-dir" and i + 1 < len(sys.argv):
            out_dir = sys.argv[i + 1]

    meta_path = os.path.join(BUILD_DIR, "render_meta.json")
    W, H = 960, 600
    DX = 0.05
    EPS = 0.85 * DX
    FOV = math.tan(math.radians(24.0))

    shots = [
        # (filename, mode, eye, lookAt, sliceX, showWater)
        ("catamaran_tunnel_studio.png", 0, (-2.50, 0.92, 0.27), (0.02, 0.0, 0.05), 0.0, 1),
        ("catamaran_cutcells_3d.png",   1, (-2.38, 1.08, 0.42), (0.05, 0.0, 0.05), -0.15, 0),
        ("catamaran_cutaway_slice.png", 2, (-1.85, 1.18, 0.52), (0.15, 0.0, 0.05), 0.08, 0),
        ("catamaran_cockpit_aft.png",   0, (2.35, 1.10, 0.68), (0.05, 0.0, 0.06), 0.0, 1),
    ]

    if not run_only:
        runner_bin = compile_raymarch_runner()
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
                    f"{look[0]} {look[1]} {look[2]} {FOV} {DX} {EPS} {slx} {sw}\n"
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
        if build_only:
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

    os.makedirs(out_dir, exist_ok=True)
    for fname, *_ in shots:
        raw_p = os.path.join(BUILD_DIR, fname.replace(".png", ".raw"))
        arr = np.fromfile(raw_p, dtype=np.float32).reshape((H, W, 3))
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        out_png = os.path.join(out_dir, fname)
        write_png_rgb(out_png, u8)
        print(f"Saved {out_png} ({os.path.getsize(out_png)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
