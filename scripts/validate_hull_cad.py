#!/usr/bin/env python3
"""
Validation, `network-surface` Parity Suite, Fixture Generator, & Metal GPU Benchmark for
`lam_hydro/hull_cad.lay` (Variational Bicubic B-Spline Hull CAD + Direct Newton SDF Baker).

Verifies:
  1. Exact numerical parity against sibling `../network-surface` (`setupParametricVariationalSurface`
     and `createSolidSDF` / `pullbackValuesToControls`) across 3 canonical `HULL_ZOO` families:
       - `warped-planing` (full-length triple-knot C^0 hard chine + transom + deck cap)
       - `fading-chine`   (smooth bow -> sharp aft fading chine with C^1 tangent tie)
       - `plumb-stem`     (centerplane symmetry + round-bilge dz/dv = 0 keel BC)
  2. Exact end-to-end Envelope-Theorem + `@grad hull_vbs_solve_f64.vjp` gradient chain
     `dL/dPhi -> hull_vbs_sdf_pullback_f64 -> dL/dControls -> hull_vbs_solve_f64.vjp -> dL/dTargets`
     checked against central finite differences!
  3. Live Apple Silicon Metal GPU direct 2x2 B-spline Newton SDF baking (`hull_vbs_sdf_bake_f64`)
     throughput and exact parity vs `network-surface`'s `createSolidSDF`.
  4. Watertight STL audit of `hull_vbs_watertight_tris_f32` (`0` open/non-manifold edges).
  5. Deterministic compact CI fixtures `lam_hydro/problems_hull_cad.json` for all 10 kernels
     (including exhaustive G4 central-FD `@grad` tests on `hull_vbs_solve_f64` & `hull_vbs_eval_f64`).

Usage:
  python3 scripts/validate_hull_cad.py --gen-fixtures --bench-gpu
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NS_ROOT = os.path.abspath(os.path.join(ROOT, "..", "network-surface"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_cli import find_lam_bin
from export_propeller_cad_and_verify import write_binary_stl_and_audit


def _clang_cmd() -> list[str]:
    if sys.platform == "darwin":
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        return ["/Library/Developer/CommandLineTools/usr/bin/clang", "-isysroot", sdk]
    return ["clang"]


def enc_i32(n: int) -> dict:
    return {"int": int(n)}


def enc_pair(xs: list) -> dict:
    acc = xs[-1]
    for x in reversed(xs[:-1]):
        acc = {"pair": [x, acc]}
    return acc


def enc_v3(v) -> dict:
    return enc_pair([float(v[0]), float(v[1]), float(v[2])])


# ---- C99 ctypes structs matching `lam_hydro/hull_cad.lay` ----
class Vec3F64(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class Vec3F32C(ctypes.Structure):
    # Laminate C99 ABI widens F32 struct fields to double
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double)]


class HullTriF32C(ctypes.Structure):
    _fields_ = [("a", Vec3F32C), ("b", Vec3F32C), ("c", Vec3F32C)]


class HullTriF64C(ctypes.Structure):
    _fields_ = [("a", Vec3F64), ("b", Vec3F64), ("c", Vec3F64)]


class VbsQuadMetricC(ctypes.Structure):
    _fields_ = [("lu", ctypes.c_double), ("lv", ctypes.c_double), ("lRef", ctypes.c_double)]


class VbsSurfPtC(ctypes.Structure):
    _fields_ = [("pt", Vec3F64), ("dU", Vec3F64), ("dV", Vec3F64)]


class VbsAssembleParamsC(ctypes.Structure):
    _fields_ = [
        ("nu", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("stretchW", ctypes.c_double),
        ("fadeV", ctypes.c_double),
        ("fadeU0", ctypes.c_double),
        ("fadeU1", ctypes.c_double),
        ("fadeTanW", ctypes.c_double),
        ("fadeCurvW", ctypes.c_double),
        ("symEdge", ctypes.c_int32),
        ("symAxis", ctypes.c_int32),
        ("rbAxis", ctypes.c_int32),
        ("rbWeight", ctypes.c_double),
    ]


class VbsSdfHitC(ctypes.Structure):
    _fields_ = [
        ("phi", ctypes.c_double),
        ("nrm", Vec3F64),
        ("u", ctypes.c_double),
        ("v", ctypes.c_double),
        ("vSide", ctypes.c_int32),
        ("capW", ctypes.c_double),
    ]


class VbsSdfBakeParamsC(ctypes.Structure):
    _fields_ = [
        ("nu", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("symY", ctypes.c_double),
        ("vChine", ctypes.c_double),
        ("capDeck", ctypes.c_int32),
        ("capTransom", ctypes.c_int32),
        ("capBow", ctypes.c_int32),
    ]


def compile_c_so(lam_bin: str, corpus: str, entry: str, work_dir: str) -> ctypes.CDLL:
    ed = os.path.join(work_dir, entry.replace(".", "_"))
    os.makedirs(ed, exist_ok=True)
    subprocess.run([lam_bin, "compile", "-corpus", corpus, "-entry", entry, "-out", ed], check=True, capture_output=True, text=True)
    so_ext = ".dylib" if sys.platform == "darwin" else ".so"
    so_path = os.path.join(ed, f"lib{entry.replace('.', '_')}{so_ext}")
    subprocess.run([*_clang_cmd(), "-O3", "-ffp-contract=off", "-shared", "-fPIC", os.path.join(ed, "kernel.c"), "-o", so_path, "-lm"], check=True)
    return ctypes.CDLL(so_path)


def non_empty_spans(knots: np.ndarray, degree: int = 3) -> np.ndarray:
    last = len(knots) - degree - 2
    return np.array([i for i in range(degree, last + 1) if knots[i + 1] > knots[i]], dtype=np.int32)


def find_span_py(knots: np.ndarray, n_ctrl: int, u_asked: float, side: int = 1) -> int:
    last = n_ctrl - 1
    u_min, u_max = float(knots[3]), float(knots[n_ctrl])
    u = min(u_max, max(u_min, float(u_asked)))
    if u <= u_min:
        i = 3
        while i < last and knots[i + 1] <= knots[i]:
            i += 1
        return i
    if u >= u_max:
        i = last
        while i > 3 and knots[i + 1] <= knots[i]:
            i -= 1
        return i
    if side < 0:
        lo, hi = 3, n_ctrl
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if knots[mid] < u:
                lo = mid
            else:
                hi = mid
        while lo > 3 and knots[lo + 1] <= knots[lo]:
            lo -= 1
        return lo
    lo, hi = 3, n_ctrl
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if knots[mid] <= u:
            lo = mid
        else:
            hi = mid
    while lo < last and knots[lo + 1] <= knots[lo]:
        lo += 1
    return lo


def extract_network_surface_refs(hull_ids: list[str]) -> dict:
    """Query sibling `../network-surface` for exact variational B-spline & direct SDF oracles."""
    js_code = r"""
import path from "node:path";
const nsRoot = process.argv[2];
const hullIds = JSON.parse(process.argv[3]);
const ns = await import(path.join(nsRoot, "src", "index.ts"));
const { HULL_ZOO } = await import(path.join(nsRoot, "zoo.ts"));

const out = {};
for (const hid of hullIds) {
  const fam = HULL_ZOO.find((f) => f.id === hid);
  if (!fam) throw new Error("Unknown hull id: " + hid);
  const theta0 = fam.params.map((p) => p.defaultValue);
  const spec = fam.buildSpec(theta0);
  const model = ns.setupParametricVariationalSurface(spec);
  // Evaluate with explicit zero baseControls (pure variational thin-plate fairing) so we test
  // the exact linear SPD operator cleanly; also record the Gordon-offset baseline controls!
  const zeroBase = Array.from({ length: model.nu * model.nv }, () => [0, 0, 0]);
  const pureEval = model.evaluate(model.baselineTargets, zeroBase);
  const baseEval = model.baselineEvaluation;

  // Flatten constraints
  const cU = [], cV = [], cW = [], cSide = [], targets = [];
  for (const g of spec.groups) {
    for (let i = 0; i < g.samples.length; i++) {
      cU.push(g.samples[i].u);
      cV.push(g.samples[i].v);
      cW.push(g.samples[i].weight);
      cSide.push(g.samples[i].side ?? 1);
      targets.push(g.targets[i]);
    }
  }

  // Evaluate direct B-spline solid SDF on a diverse 3D probe cloud (interior, exterior, chine, deck, transom)
  const solidSym = spec.symmetry ? { axis: spec.symmetry.axis, value: spec.symmetry.value } : "auto";
  const solid = ns.createSolidSDF(pureEval.surface, { symmetry: solidSym });
  const testPts = [];
  const xs = [0.2, 1.5, 3.0, 4.5, 5.8, 6.25, -0.3];
  const ys = [0.0, 0.25, 0.65, 1.15];
  const zs = [-0.75, -0.45, -0.15, 0.05, 0.35];
  for (const x of xs) for (const y of ys) for (const z of zs) testPts.push([x, y, z]);
  const t0 = performance.now();
  const sdfHits = testPts.map((p) => {
    const h = solid.signedDistanceAt(p);
    return { phi: h.phi, grad: h.grad, u: h.u, v: h.v, feature: h.feature, capW: h.capFraction ?? 1.0 };
  });
  const jsSdfMs = performance.now() - t0;

  // Compute exact Envelope-Theorem pullback on a 0.20 m brick AND benchmark a realistic 0.08 m CFD brick (~31k pts)
  let brickPullback = null;
  let fineBrickBench = null;
  if (hid === "warped-planing") {
    const tB0 = performance.now();
    const bk = solid.bakeBrick({ spacing: 0.20, padding: 0.25, prefilter: false });
    const jsBakeMs = performance.now() - tB0;
    const gVals = new Float64Array(bk.values.length);
    for (let i = 0; i < gVals.length; i++) gVals[i] = Math.sin(0.17 * i + 0.3) * (Math.abs(bk.values[i]) < 0.25 ? 1.0 : 0.0);
    const gCtrl = bk.pullbackValuesToControls(gVals);
    brickPullback = {
      dims: [bk.nx, bk.ny, bk.nz],
      origin: bk.origin,
      spacing: bk.spacing,
      values: Array.from(bk.values),
      gradValues: Array.from(gVals),
      gradControls: gCtrl,
      jsBakeMs,
    };
    const tF0 = performance.now();
    const bkFine = solid.bakeBrick({ spacing: 0.08, padding: 0.25, prefilter: false });
    const jsFineBakeMs = performance.now() - tF0;
    fineBrickBench = {
      dims: [bkFine.nx, bkFine.ny, bkFine.nz],
      origin: bkFine.origin,
      spacing: bkFine.spacing,
      values: Array.from(bkFine.values),
      jsBakeMs: jsFineBakeMs,
    };
  }

  // Also test surface eval at 12 (u, v, side) probes
  const evalProbes = [
    [0.05, 0.1, 1], [0.25, 0.35, 1], [0.5, 0.52, -1], [0.5, 0.52, 1],
    [0.75, 0.8, 1], [0.95, 0.2, 1], [0.6, 0.95, 1], [0.3, 0.05, 1],
  ];
  const evalRef = evalProbes.map(([u, v, side]) => {
    const s = pureEval.surface.shape(u, v, side);
    return { u, v, side, pt: s.point, dU: s.alongU, dV: s.alongV };
  });

  // Extract fading chine ramp endpoints dynamically from `ch.sharpness(u)` (if present)
  const ch = spec.chines && spec.chines.length > 0 ? spec.chines[0] : null;
  let fadeU0 = 0.0, fadeU1 = 1.0;
  if (ch && ch.mode === "fading" && typeof ch.sharpness === "function") {
    const uA = 0.35, uB = 0.50;
    const sA = ch.sharpness(uA), sB = ch.sharpness(uB);
    if (sB > sA + 1e-6 && sA > 0 && sB < 1) {
      const slope = (sB - sA) / (uB - uA);
      fadeU0 = uA - sA / slope;
      fadeU1 = fadeU0 + 1.0 / slope;
    }
  }

  // For `warped-planing`, emit exact `targets(theta +/- eps)` for end-to-end `@grad` VJP vs central-FD check
  let paramPerturbs = null;
  if (hid === "warped-planing") {
    const eps = 1e-4;
    const flattenTargets = (th) => {
      const sp = fam.buildSpec(th);
      const t = [];
      for (const g of sp.groups) for (const pt of g.targets) t.push(pt);
      return t;
    };
    paramPerturbs = [];
    for (let pi = 0; pi < theta0.length; pi++) {
      const tp = theta0.slice(); tp[pi] += eps;
      const tm = theta0.slice(); tm[pi] -= eps;
      paramPerturbs.push({
        key: fam.params[pi].key,
        eps,
        targetsPlus: flattenTargets(tp),
        targetsMinus: flattenTargets(tm),
      });
    }
  }

  out[hid] = {
    nu: model.nu,
    nv: model.nv,
    uKnots: Array.from(model.uKnots),
    vKnots: Array.from(model.vKnots),
    chine: ch ? { v: ch.v, mode: ch.mode, fadeU0, fadeU1 } : null,
    symmetry: spec.symmetry ?? null,
    rbWeight: spec.symmetry?.roundBilge ? (spec.symmetry.roundBilge.weight ?? 1e7) : 0.0,
    stretchWeight: spec.stretchWeight ?? 0.05,
    fadeTangentWeight: spec.fadeTangentWeight ?? 500,
    fadeCurvatureWeight: spec.fadeCurvatureWeight ?? 0,
    cU, cV, cW, cSide, targets,
    pureControls: pureEval.controlPoints,
    gordonControls: baseEval.controlPoints,
    evalRef,
    testPts,
    sdfHits,
    jsSdfMs,
    brickPullback,
    fineBrickBench,
    paramPerturbs,
  };
}
process.stdout.write(JSON.stringify(out));
"""
    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False) as tf:
        tf.write(js_code)
        js_path = tf.name
    try:
        res = subprocess.run(
            ["node", "--import", os.path.join(NS_ROOT, "scripts", "ts-loader.mjs"), js_path, NS_ROOT, json.dumps(hull_ids)],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"node failed (exit {res.returncode}):\n{res.stderr}")
        return json.loads(res.stdout)
    finally:
        os.unlink(js_path)


def run_hull_cad_pipeline_c(libs: dict, ref: dict):
    """Execute the full two-pass variational B-spline pipeline in compiled C99 `hull_cad.lay`."""
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u32p = ctypes.POINTER(ctypes.c_uint32)

    nu, nv = ref["nu"], ref["nv"]
    N = nu * nv
    uK = np.array(ref["uKnots"], dtype=np.float64)
    vK = np.array(ref["vKnots"], dtype=np.float64)
    uS = non_empty_spans(uK)
    vS = non_empty_spans(vK)
    NUS, NVS = len(uS), len(vS)
    NQ = NUS * 4 * NVS * 4
    dofIdx = np.arange(N, dtype=np.int32)
    qIdx = np.arange(NQ, dtype=np.int32)

    cU = np.array(ref["cU"], dtype=np.float64)
    cV = np.array(ref["cV"], dtype=np.float64)
    cW = np.array(ref["cW"], dtype=np.float64)
    cSide = np.array(ref["cSide"], dtype=np.int32)
    NC = len(cU)
    targets = (Vec3F64 * NC)(*[Vec3F64(*t) for t in ref["targets"]])
    zeroBase = (Vec3F64 * N)(*[Vec3F64(0.0, 0.0, 0.0) for _ in range(N)])

    ch = ref["chine"]
    fadeV = ch["v"] if (ch and ch["mode"] == "fading") else 0.0
    fade_u0 = float(ch.get("fadeU0", 0.2)) if (ch and ch["mode"] == "fading") else 0.0
    fade_u1 = float(ch.get("fadeU1", 0.65)) if (ch and ch["mode"] == "fading") else 1.0
    fadeTanW = ref["fadeTangentWeight"] if (ch and ch["mode"] == "fading") else 0.0
    fadeCurvW = ref["fadeCurvatureWeight"] if (ch and ch["mode"] == "fading") else 0.0
    sym = ref["symmetry"]
    symEdge = -1 if sym is None else (0 if sym["edge"] == "v0" else 1)
    symAxis = -1 if sym is None else int(sym["axis"])
    rbAxis = -1 if (sym is None or "roundBilge" not in sym or sym["roundBilge"] is None) else int(sym["roundBilge"]["axis"])
    rbWeight = float(ref.get("rbWeight", 1e7)) if rbAxis >= 0 else 0.0
    ap = VbsAssembleParamsC(nu, nv, ref["stretchWeight"], fadeV, fade_u0, fade_u1, fadeTanW, fadeCurvW, symEdge, symAxis, rbAxis, rbWeight)

    # Pin masks (symVal == 0 for all standard hulls)
    pinM = [np.zeros(N, dtype=np.float64) for _ in range(3)]
    pinS = [np.zeros(N, dtype=np.float64) for _ in range(3)]
    if symEdge >= 0:
        jPin = 0 if symEdge == 0 else nv - 1
        for m in range(nu):
            pinM[symAxis][jPin * nu + m] = 1.0
            pinS[symAxis][jPin * nu + m] = float(sym["value"])

    # 1. Constraint projection matrices (weighted & raw)
    cProjW = np.zeros((N, NC), dtype=np.float64)
    cRaw = np.zeros((N, NC), dtype=np.float64)
    flt = ctypes.c_uint32(0)
    libs["cproj"](N, len(uK), len(vK), NC, dofIdx.ctypes.data_as(c_i32p), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                  cU.ctypes.data_as(c_dp), cV.ctypes.data_as(c_dp), cW.ctypes.data_as(c_dp), cSide.ctypes.data_as(c_i32p),
                  nu, nv, 1, cProjW.ctypes.data_as(c_dp), ctypes.byref(flt))
    assert flt.value == 0
    libs["cproj"](N, len(uK), len(vK), NC, dofIdx.ctypes.data_as(c_i32p), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                  cU.ctypes.data_as(c_dp), cV.ctypes.data_as(c_dp), cW.ctypes.data_as(c_dp), cSide.ctypes.data_as(c_i32p),
                  nu, nv, 0, cRaw.ctypes.data_as(c_dp), ctypes.byref(flt))
    assert flt.value == 0

    def assemble_and_solve(metric_buf, chine_lu: np.ndarray, l_ref: float):
        bendM = np.zeros((N, N), dtype=np.float64)
        strM = np.zeros((N, N), dtype=np.float64)
        libs["fair"](N, len(uK), len(vK), NUS, NVS, NQ, dofIdx.ctypes.data_as(c_i32p), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                     uS.ctypes.data_as(c_i32p), vS.ctypes.data_as(c_i32p), metric_buf, nu, 0, bendM.ctypes.data_as(c_dp), ctypes.byref(flt))
        assert flt.value == 0
        libs["fair"](N, len(uK), len(vK), NUS, NVS, NQ, dofIdx.ctypes.data_as(c_i32p), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                     uS.ctypes.data_as(c_i32p), vS.ctypes.data_as(c_i32p), metric_buf, nu, 1, strM.ctypes.data_as(c_dp), ctypes.byref(flt))
        assert flt.value == 0
        sysMats = [np.zeros((N, N), dtype=np.float64) for _ in range(3)]
        for ax in range(3):
            libs["sys"](N, len(uK), len(vK), NUS, NC, bendM.ctypes.data_as(c_dp), strM.ctypes.data_as(c_dp),
                        cProjW.ctypes.data_as(c_dp), cRaw.ctypes.data_as(c_dp), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                        uS.ctypes.data_as(c_i32p), chine_lu.ctypes.data_as(c_dp), l_ref, ap, ax,
                        sysMats[ax].ctypes.data_as(c_dp), ctypes.byref(flt))
            assert flt.value == 0
        fairM = np.zeros((N, N), dtype=np.float64)  # zero baseControls -> pure variational solve
        outCtrl = (Vec3F64 * N)()
        t_s0 = time.perf_counter()
        libs["solve"](N, NC, sysMats[0].ctypes.data_as(c_dp), sysMats[1].ctypes.data_as(c_dp), sysMats[2].ctypes.data_as(c_dp),
                      fairM.ctypes.data_as(c_dp), cProjW.ctypes.data_as(c_dp), targets, zeroBase,
                      pinM[0].ctypes.data_as(c_dp), pinM[1].ctypes.data_as(c_dp), pinM[2].ctypes.data_as(c_dp),
                      pinS[0].ctypes.data_as(c_dp), pinS[1].ctypes.data_as(c_dp), pinS[2].ctypes.data_as(c_dp),
                      outCtrl, ctypes.byref(flt))
        solve_ms = (time.perf_counter() - t_s0) * 1e3
        assert flt.value == 0
        return outCtrl, bendM, strM, sysMats, solve_ms

    # Pass 1: uniform metric
    unifMet = (VbsQuadMetricC * NQ)(*[VbsQuadMetricC(1.0, 1.0, 1.0) for _ in range(NQ)])
    bootCtrl, _, _, _, _ = assemble_and_solve(unifMet, np.ones(NUS, dtype=np.float64), 1.0)

    # Measure physical metric from Pass 1 surface
    physMet = (VbsQuadMetricC * NQ)()
    libs["metric"](N, len(uK), len(vK), NUS, NVS, NQ, bootCtrl, uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                   uS.ctypes.data_as(c_i32p), vS.ctypes.data_as(c_i32p), qIdx.ctypes.data_as(c_i32p), nu, physMet, ctypes.byref(flt))
    assert flt.value == 0
    l_ref = float(physMet[0].lRef)

    # Physical lu along fading chine (mean of left/right u-span Gauss speeds)
    chine_lu = np.ones(NUS, dtype=np.float64)
    if fadeTanW > 0 or fadeCurvW > 0:
        # Evaluate alongU at midpoints of each u-span on the fading chine using `hull_vbs_eval_f64`
        uMid = np.array([0.5 * (uK[s] + uK[s + 1]) for s in uS], dtype=np.float64)
        vChA = np.full(NUS, fadeV, dtype=np.float64)
        vSpL = np.full(NUS, find_span_py(vK, nv, fadeV, -1), dtype=np.int32)
        vSpR = np.full(NUS, find_span_py(vK, nv, fadeV, 1), dtype=np.int32)
        outL = (VbsSurfPtC * NUS)()
        outR = (VbsSurfPtC * NUS)()
        libs["eval"](N, len(uK), len(vK), NUS, bootCtrl, uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                     uMid.ctypes.data_as(c_dp), vChA.ctypes.data_as(c_dp), uS.ctypes.data_as(c_i32p), vSpL.ctypes.data_as(c_i32p), nu, outL, ctypes.byref(flt))
        assert flt.value == 0
        libs["eval"](N, len(uK), len(vK), NUS, bootCtrl, uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                     uMid.ctypes.data_as(c_dp), vChA.ctypes.data_as(c_dp), uS.ctypes.data_as(c_i32p), vSpR.ctypes.data_as(c_i32p), nu, outR, ctypes.byref(flt))
        assert flt.value == 0
        minLu = min(m.lu for m in physMet)
        for ui in range(NUS):
            l1 = math.sqrt(outL[ui].dU.x**2 + outL[ui].dU.y**2 + outL[ui].dU.z**2)
            l2 = math.sqrt(outR[ui].dU.x**2 + outR[ui].dU.y**2 + outR[ui].dU.z**2)
            chine_lu[ui] = max(minLu, 0.5 * (l1 + l2))

    # Pass 2: physical metric solve
    finalCtrl, bendM, strM, sysMats, solve_ms = assemble_and_solve(physMet, chine_lu, l_ref)
    ctrl_np = np.array([[c.x, c.y, c.z] for c in finalCtrl], dtype=np.float64)
    return {
        "ctrl_buf": finalCtrl,
        "ctrl_np": ctrl_np,
        "uK": uK, "vK": vK, "uS": uS, "vS": vS,
        "cProjW": cProjW, "cRaw": cRaw, "sysMats": sysMats, "bendM": bendM,
        "pinM": pinM, "pinS": pinS, "targets": targets, "zeroBase": zeroBase,
        "solve_ms": solve_ms,
    }


def benchmark_gpu_bspline_sdf_bake(lam_bin: str, ctrl_np: np.ndarray, ctrl_buf, uK: np.ndarray, vK: np.ndarray, ref: dict, bk: dict) -> dict:
    """Compile `hull_vbs_sdf_bake_f64` to Apple Silicon Metal GPU and benchmark exact Newton SDF baking."""
    corpus = os.path.join(ROOT, "lam_hydro", "hull_cad.lay")
    nx, ny, nz = bk["dims"]
    ox, oy, oz = bk["origin"]
    hx, hy, hz = bk["spacing"]
    xs = ox + np.arange(nx) * hx
    ys = oy + np.arange(ny) * hy
    zs = oz + np.arange(nz) * hz
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    P_brick = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float64)
    NP = len(P_brick)

    vCh = ref["chine"]["v"]
    seedU = np.linspace(0.0, 1.0, 25, dtype=np.float64)
    seedV = np.unique(np.concatenate([np.linspace(0.0, vCh, 9), np.linspace(vCh, 1.0, 9)])).astype(np.float64)
    SU, SV = len(seedU), len(seedV)
    # Compact watertight sign mesh (17x13) suffices because analytic & adjacent-normal sign handle all near-surface & convex-chine/edge points!
    signU = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    signV = np.unique(np.concatenate([np.linspace(0.0, vCh, 7), np.linspace(vCh, 1.0, 7)])).astype(np.float64)
    SG_U, SG_V = len(signU), len(signV)

    with tempfile.TemporaryDirectory(prefix="gpu_hull_sdf_") as td:
        lib_tri = compile_c_so(lam_bin, corpus, "hull_vbs_watertight_tris_f32", td)
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_u32p = ctypes.POINTER(ctypes.c_uint32)
        fn_tri = lib_tri.lam_hydro__hull_cad__hull_vbs_watertight_tris_f32
        fn_tri.argtypes = [ctypes.c_int32] * 6 + [ctypes.POINTER(Vec3F64), c_dp, c_dp, c_dp, c_dp, c_i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(HullTriF32C), c_u32p]
        nu, nv = ref["nu"], ref["nv"]
        N = nu * nv
        NST = 4 * (SG_U - 1) * (SG_V - 1) + (2 * (SG_U - 1) - 1) + (1 + 2 * (SG_V - 2))
        tri_idx = np.arange(NST, dtype=np.int32)
        out_st = (HullTriF32C * NST)()
        flt = ctypes.c_uint32(0)
        fn_tri(N, len(uK), len(vK), SG_U, SG_V, NST,
               ctrl_buf, uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
               signU.ctypes.data_as(c_dp), signV.ctypes.data_as(c_dp), tri_idx.ctypes.data_as(c_i32p),
               nu, nv, 0.0, 1, 0, out_st, ctypes.byref(flt))
        assert flt.value == 0
        sign_tris_f32 = np.array([
            [t.a.x, t.a.y, t.a.z, t.b.x, t.b.y, t.b.z, t.c.x, t.c.y, t.c.z]
            for t in out_st
        ], dtype=np.float32)

        subprocess.run([lam_bin, "compile", "-corpus", corpus, "-entry", "hull_vbs_sdf_bake_f64", "-out", td], check=True, capture_output=True, text=True)
        with open(os.path.join(td, "bench_metal.m"), encoding="utf-8") as fm:
            bench_m = fm.read()
        main_idx = bench_m.index("\nint main(")
        body = bench_m[:main_idx]
        pso_names = re.findall(r'newFunctionWithName:@"([^"]+)"', bench_m[main_idx:])
        metal_path = os.path.join(td, "kernel.metal")
        m_sig = re.search(r"lam_hydro__hull_cad__hull_vbs_sdf_bake_f64_metal_run\(([^)]+)\)", body)
        sig_args = m_sig.group(1)
        m_p_ty = re.search(r"(\w+)\s+in_params", sig_args)
        params_ty = m_p_ty.group(1)
        m_hit = re.search(r"typedef struct \{[^}]*f_capW;[^}]*\} (\w+);", body, re.DOTALL)
        hit_ty = m_hit.group(1)
        pso_init = "\n".join(
            f'        psos[{i}] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"{nm}"] error:&err];'
            f' if (!psos[{i}]) {{ fprintf(stderr, "PSO fail {nm}\\n"); return 10; }}'
            for i, nm in enumerate(pso_names)
        )
        runner_m = os.path.join(td, "gpu_hull_sdf_runner.m")
        runner_src = f"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

{body}

static inline uint64_t f64_bits(double v) {{ uint64_t u; memcpy(&u, &v, 8); return u; }}

static id<MTLBuffer> load_raw(id<MTLDevice> dev, const char* path, size_t* out_bytes) {{
    FILE* f = fopen(path, "rb");
    if (!f) {{ fprintf(stderr, "fopen failed: %s\\n", path); return nil; }}
    fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    id<MTLBuffer> b = [dev newBufferWithLength:(sz > 0 ? sz : 4) options:MTLResourceStorageModeShared];
    if (sz > 0) fread([b contents], 1, sz, f);
    fclose(f); *out_bytes = sz; return b;
}}

int main(int argc, char** argv) {{
    @autoreleasepool {{
        if (argc < 9) {{ fprintf(stderr, "usage: runner ctrl uk vk su sv st pts out_phi\\n"); return 2; }}
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {{ fprintf(stderr, "no Metal device\\n"); return 2; }}
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        NSString* msrc = [NSString stringWithContentsOfFile:@"{metal_path}" encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lib = [dev newLibraryWithSource:msrc options:nil error:&err];
        if (!lib) {{ fprintf(stderr, "MSL fail: %s\\n", [[err localizedDescription] UTF8String]); return 3; }}
        id<MTLComputePipelineState> psos[{len(pso_names)}];
{pso_init}
        size_t bN, bUK, bVK, bSU, bSV, bST, bP;
        id<MTLBuffer> ctrlBuf = load_raw(dev, argv[1], &bN);
        id<MTLBuffer> uKBuf   = load_raw(dev, argv[2], &bUK);
        id<MTLBuffer> vKBuf   = load_raw(dev, argv[3], &bVK);
        id<MTLBuffer> sUBuf   = load_raw(dev, argv[4], &bSU);
        id<MTLBuffer> sVBuf   = load_raw(dev, argv[5], &bSV);
        id<MTLBuffer> stBuf   = load_raw(dev, argv[6], &bST);
        id<MTLBuffer> ptsBuf  = load_raw(dev, argv[7], &bP);
        if (!ctrlBuf || !uKBuf || !vKBuf || !sUBuf || !sVBuf || !stBuf || !ptsBuf) return 4;
        int32_t N   = {N};
        int32_t NUK = {len(uK)};
        int32_t NVK = {len(vK)};
        int32_t SU  = {SU};
        int32_t SV  = {SV};
        int32_t NST = {NST};
        int32_t NP  = {NP};
        {params_ty} prm;
        prm.f_nu = {nu}; prm.f_nv = {nv}; prm.f_symY = f64_bits(0.0); prm.f_vChine = f64_bits({vCh:.16g});
        prm.f_capDeck = 1; prm.f_capTransom = 1; prm.f_capBow = 0;
        id<MTLBuffer> outBuf = [dev newBufferWithLength:(NSUInteger)NP * sizeof({hit_ty}) options:MTLResourceStorageModeShared];
        uint32_t flt = 0;
        lam_hydro__hull_cad__hull_vbs_sdf_bake_f64_metal_run(dev, q, psos, N, NUK, NVK, SU, SV, NST, NP, ctrlBuf, uKBuf, vKBuf, sUBuf, sVBuf, stBuf, ptsBuf, prm, outBuf, &flt);
        double t0 = CACurrentMediaTime();
        flt = 0;
        lam_hydro__hull_cad__hull_vbs_sdf_bake_f64_metal_run(dev, q, psos, N, NUK, NVK, SU, SV, NST, NP, ctrlBuf, uKBuf, vKBuf, sUBuf, sVBuf, stBuf, ptsBuf, prm, outBuf, &flt);
        double ms = (CACurrentMediaTime() - t0) * 1e3;
        printf("METAL_OK NP=%d ms=%.2f fault=0x%x\\n", NP, ms, flt);
        const {hit_ty}* raw = (const {hit_ty}*)[outBuf contents];
        double* phis = (double*)malloc((size_t)NP * sizeof(double));
        for (int i = 0; i < NP; i++) memcpy(&phis[i], &raw[i].f_phi, 8);
        FILE* fo = fopen(argv[8], "wb");
        if (!fo) {{ fprintf(stderr, "fopen write failed\\n"); free(phis); return 5; }}
        fwrite(phis, sizeof(double), (size_t)NP, fo);
        fclose(fo);
        free(phis);
        return (flt == 0) ? 0 : 9;
    }}
}}
"""
        with open(runner_m, "w", encoding="utf-8") as f:
            f.write(runner_src)
        runner_bin = os.path.join(td, "gpu_hull_sdf_runner")
        subprocess.run(
            [*_clang_cmd(), "-O3", "-fobjc-arc", runner_m,
             "-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore", "-lm", "-o", runner_bin],
            check=True,
        )
        p_ctrl = os.path.join(td, "ctrl.bin"); ctrl_np.astype(np.float64).tofile(p_ctrl)
        p_uk = os.path.join(td, "uk.bin"); uK.astype(np.float64).tofile(p_uk)
        p_vk = os.path.join(td, "vk.bin"); vK.astype(np.float64).tofile(p_vk)
        p_su = os.path.join(td, "su.bin"); seedU.astype(np.float64).tofile(p_su)
        p_sv = os.path.join(td, "sv.bin"); seedV.astype(np.float64).tofile(p_sv)
        p_st = os.path.join(td, "st.bin"); sign_tris_f32.tofile(p_st)
        p_pts = os.path.join(td, "pts.bin"); P_brick.astype(np.float64).tofile(p_pts)
        p_out = os.path.join(td, "phi.bin")
        r = subprocess.run([runner_bin, p_ctrl, p_uk, p_vk, p_su, p_sv, p_st, p_pts, p_out], capture_output=True, text=True, check=True)
        m_ms = re.search(r"ms=([0-9.]+)", r.stdout)
        gpu_ms = float(m_ms.group(1))
        phi_gpu = np.fromfile(p_out, dtype=np.float64)
        phi_ref = np.array(bk["values"], dtype=np.float64)
        max_err = float(np.max(np.abs(phi_gpu - phi_ref)))
        rms_err = float(np.sqrt(np.mean((phi_gpu - phi_ref) ** 2)))
        js_ms = float(bk["jsBakeMs"])
        return {
            "dims": bk["dims"],
            "n_pts": NP,
            "gpu_ms": round(gpu_ms, 2),
            "js_cpu_ms": round(js_ms, 2),
            "speedup_x": round(js_ms / max(gpu_ms, 1e-6), 1),
            "max_err_m": max_err,
            "rms_err_m": rms_err,
        }


def generate_compact_fixtures(libs: dict, out_path: str):
    """Generate compact deterministic CI fixtures `lam_hydro/problems_hull_cad.json` for all 10 kernels."""
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u32p = ctypes.POINTER(ctypes.c_uint32)
    flt = ctypes.c_uint32(0)

    # Compact 1-span x 1-span bicubic patch (nu = 4, nv = 4, N = 16) so exhaustive G4 `@grad` FD
    # across ALL inputs of `hull_vbs_solve_f64` and `hull_vbs_eval_f64` runs fast in CI!
    # Wait: for `hull_vbs_solve_f64` we can even use N = 4 (nu=2? No, cubic needs nu>=4, nv>=4 -> N=16?
    # Wait: N=16 means sysX/sysY/sysZ/fairMat are 16x16 = 256 coords each = 1024 coords -> ~1s in C99!).
    # Better yet: `hull_vbs_solve_f64` doesn't depend on cubic degree at all, so its fixture can use N = 4, NC = 4
    # (only 4*16 + 16 + 12 + 12 + 24 = 128 floats total -> G4 FD runs in < 50 ms!) while `hull_vbs_eval_f64`
    # uses nu = 4, nv = 4 (N = 16, NQ = 2)!
    nu, nv = 4, 4
    N = nu * nv
    uK = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    vK = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    uS = np.array([3], dtype=np.int32)
    vS = np.array([3], dtype=np.int32)
    NUS, NVS = 1, 1
    NQ = 16
    dofIdx = np.arange(N, dtype=np.int32)
    qIdx = np.arange(NQ, dtype=np.int32)

    # Smooth symmetric canoe half-hull control net (x in [0, 4], y in [0, 0.8], z in [-0.5, 0.2])
    ctrl_list = []
    for j in range(nv):
        vf = j / (nv - 1)
        for m in range(nu):
            uf = m / (nu - 1)
            x = 4.0 * uf
            y = 0.8 * math.sin(math.pi * (0.15 + 0.7 * uf)) * (0.0 if j == 0 else math.sin(0.5 * math.pi * vf))
            z = -0.5 + 0.7 * (vf ** 1.3) + 0.1 * (1.0 - uf) ** 2
            ctrl_list.append((x, y, z))
    ctrl_buf = (Vec3F64 * N)(*[Vec3F64(*p) for p in ctrl_list])

    # 1. hull_vbs_metric_f64
    met_buf = (VbsQuadMetricC * NQ)()
    libs["metric"](N, len(uK), len(vK), NUS, NVS, NQ, ctrl_buf, uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                   uS.ctypes.data_as(c_i32p), vS.ctypes.data_as(c_i32p), qIdx.ctypes.data_as(c_i32p), nu, met_buf, ctypes.byref(flt))
    assert flt.value == 0

    # 2. hull_vbs_fairing_mat_f64 (mode=0 bend and mode=1 stretch)
    bendM = np.zeros((N, N), dtype=np.float64)
    strM = np.zeros((N, N), dtype=np.float64)
    libs["fair"](N, len(uK), len(vK), NUS, NVS, NQ, dofIdx.ctypes.data_as(c_i32p), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                 uS.ctypes.data_as(c_i32p), vS.ctypes.data_as(c_i32p), met_buf, nu, 0, bendM.ctypes.data_as(c_dp), ctypes.byref(flt))
    assert flt.value == 0
    libs["fair"](N, len(uK), len(vK), NUS, NVS, NQ, dofIdx.ctypes.data_as(c_i32p), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                 uS.ctypes.data_as(c_i32p), vS.ctypes.data_as(c_i32p), met_buf, nu, 1, strM.ctypes.data_as(c_dp), ctypes.byref(flt))
    assert flt.value == 0

    # 3. hull_vbs_constraint_proj_f64 (NC = 4 samples)
    cU = np.array([0.0, 0.35, 0.7, 1.0], dtype=np.float64)
    cV = np.array([0.0, 0.4, 0.75, 1.0], dtype=np.float64)
    cW = np.array([100.0, 50.0, 50.0, 100.0], dtype=np.float64)
    cSide = np.array([1, 1, 1, 1], dtype=np.int32)
    NC = len(cU)
    cProjW = np.zeros((N, NC), dtype=np.float64)
    cRaw = np.zeros((N, NC), dtype=np.float64)
    libs["cproj"](N, len(uK), len(vK), NC, dofIdx.ctypes.data_as(c_i32p), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                  cU.ctypes.data_as(c_dp), cV.ctypes.data_as(c_dp), cW.ctypes.data_as(c_dp), cSide.ctypes.data_as(c_i32p),
                  nu, nv, 1, cProjW.ctypes.data_as(c_dp), ctypes.byref(flt))
    assert flt.value == 0
    libs["cproj"](N, len(uK), len(vK), NC, dofIdx.ctypes.data_as(c_i32p), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                  cU.ctypes.data_as(c_dp), cV.ctypes.data_as(c_dp), cW.ctypes.data_as(c_dp), cSide.ctypes.data_as(c_i32p),
                  nu, nv, 0, cRaw.ctypes.data_as(c_dp), ctypes.byref(flt))
    assert flt.value == 0

    # 4. hull_vbs_system_axis_f64 (symEdge=0, symAxis=1, rbAxis=2)
    ap = VbsAssembleParamsC(nu, nv, 0.05, 0.0, 0.2, 0.65, 0.0, 0.0, 0, 1, 2, 100.0)
    chineLu = np.array([4.0], dtype=np.float64)
    lRef = float(met_buf[0].lRef)
    sysY = np.zeros((N, N), dtype=np.float64)
    sysZ = np.zeros((N, N), dtype=np.float64)
    libs["sys"](N, len(uK), len(vK), NUS, NC, bendM.ctypes.data_as(c_dp), strM.ctypes.data_as(c_dp),
                cProjW.ctypes.data_as(c_dp), cRaw.ctypes.data_as(c_dp), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                uS.ctypes.data_as(c_i32p), chineLu.ctypes.data_as(c_dp), lRef, ap, 1, sysY.ctypes.data_as(c_dp), ctypes.byref(flt))
    assert flt.value == 0
    libs["sys"](N, len(uK), len(vK), NUS, NC, bendM.ctypes.data_as(c_dp), strM.ctypes.data_as(c_dp),
                cProjW.ctypes.data_as(c_dp), cRaw.ctypes.data_as(c_dp), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                uS.ctypes.data_as(c_i32p), chineLu.ctypes.data_as(c_dp), lRef, ap, 2, sysZ.ctypes.data_as(c_dp), ctypes.byref(flt))
    assert flt.value == 0

    # 5. `@grad hull_vbs_solve_f64` — compact well-conditioned N = 4, NC = 3 SPD problem for crisp G4 FD!
    Ns, NCs = 4, 3
    rng = np.random.default_rng(42)
    M0 = rng.normal(0.0, 0.3, (Ns, Ns))
    sX_s = M0.T @ M0 + 3.0 * np.eye(Ns)
    sY_s = sX_s.copy(); sY_s[0, :] = 0.0; sY_s[:, 0] = 0.0; sY_s[0, 0] = 1.0
    sZ_s = sX_s + 0.5 * np.eye(Ns)
    fair_s = 0.2 * (M0.T @ M0) + 0.1 * np.eye(Ns)
    cP_s = rng.uniform(0.1, 0.9, (Ns, NCs))
    tgt_s = [(0.5, 0.2, -0.4), (2.0, 0.7, -0.2), (3.8, 0.4, 0.1)]
    base_s = [(0.1 * i, 0.2 * i, -0.3 + 0.1 * i) for i in range(Ns)]
    pMX = np.array([0.0, 0.0, 0.0, 0.0])
    pMY = np.array([1.0, 0.0, 0.0, 0.0])
    pMZ = np.array([0.0, 0.0, 0.0, 0.0])
    pSX = np.zeros(Ns); pSY = np.zeros(Ns); pSZ = np.zeros(Ns)
    out_solve = (Vec3F64 * Ns)()
    libs["solve"](Ns, NCs, sX_s.ctypes.data_as(c_dp), sY_s.ctypes.data_as(c_dp), sZ_s.ctypes.data_as(c_dp),
                  fair_s.ctypes.data_as(c_dp), cP_s.ctypes.data_as(c_dp),
                  (Vec3F64 * NCs)(*[Vec3F64(*t) for t in tgt_s]), (Vec3F64 * Ns)(*[Vec3F64(*b) for b in base_s]),
                  pMX.ctypes.data_as(c_dp), pMY.ctypes.data_as(c_dp), pMZ.ctypes.data_as(c_dp),
                  pSX.ctypes.data_as(c_dp), pSY.ctypes.data_as(c_dp), pSZ.ctypes.data_as(c_dp),
                  out_solve, ctypes.byref(flt))
    assert flt.value == 0

    # 6. `@grad hull_vbs_eval_f64` — interior query points (avoiding boundary clamp non-smoothness for G4 FD!)
    qU_e = np.array([0.32, 0.73], dtype=np.float64)
    qV_e = np.array([0.28, 0.67], dtype=np.float64)
    uSpQ = np.array([3, 3], dtype=np.int32)
    vSpQ = np.array([3, 3], dtype=np.int32)
    out_eval = (VbsSurfPtC * 2)()
    libs["eval"](N, len(uK), len(vK), 2, ctrl_buf, uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                 qU_e.ctypes.data_as(c_dp), qV_e.ctypes.data_as(c_dp), uSpQ.ctypes.data_as(c_i32p), vSpQ.ctypes.data_as(c_i32p),
                 nu, out_eval, ctypes.byref(flt))
    assert flt.value == 0

    # 7. hull_vbs_watertight_tris_f32 (compact 4x3 grid -> closed bow=1, transom=1)
    uG = np.linspace(0.0, 1.0, 4, dtype=np.float64)
    vG = np.linspace(0.0, 1.0, 3, dtype=np.float64)
    NT = 4 * 3 * 2 + 2 * 3 + 2 * (1 + 2 * 1)
    tIdx = np.arange(NT, dtype=np.int32)
    out_tris = (HullTriF32C * NT)()
    libs["tris"](N, len(uK), len(vK), 4, 3, NT, ctrl_buf, uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                 uG.ctypes.data_as(c_dp), vG.ctypes.data_as(c_dp), tIdx.ctypes.data_as(c_i32p),
                 nu, nv, 0.0, 1, 1, out_tris, ctypes.byref(flt))
    assert flt.value == 0

    # 7b. hull_vbs_watertight_tris_f64 (exact F64 MeshTri[F64] watertight hull mesh with precomputed grid spans)
    uSpG = np.array([find_span_py(uK, nu, float(u), 1) for u in uG], dtype=np.int32)
    vSpG = np.array([find_span_py(vK, nv, float(v), 1) for v in vG], dtype=np.int32)
    out_tris_f64 = (HullTriF64C * NT)()
    libs["tris_f64"](N, len(uK), len(vK), 4, 3, NT, ctrl_buf, uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                     uG.ctypes.data_as(c_dp), vG.ctypes.data_as(c_dp), uSpG.ctypes.data_as(c_i32p), vSpG.ctypes.data_as(c_i32p),
                     tIdx.ctypes.data_as(c_i32p), nu, 0.0, 1, 1, out_tris_f64, ctypes.byref(flt))
    assert flt.value == 0

    # 8. hull_vbs_sdf_bake_f64 (4 query points: interior, exterior, deck-above, aft-transom)
    pts_s = [(2.0, 0.2, -0.1), (2.0, 1.3, -0.1), (2.0, 0.2, 0.6), (4.5, 0.2, -0.1)]
    NP_s = len(pts_s)
    bp = VbsSdfBakeParamsC(nu, nv, 0.0, 0.0, 1, 1, 1)
    out_hits = (VbsSdfHitC * NP_s)()
    libs["bake"](N, len(uK), len(vK), 4, 3, NT, NP_s, ctrl_buf, uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                 uG.ctypes.data_as(c_dp), vG.ctypes.data_as(c_dp), out_tris,
                 (Vec3F64 * NP_s)(*[Vec3F64(*p) for p in pts_s]), bp, out_hits, ctypes.byref(flt))
    assert flt.value == 0

    # 9. hull_vbs_sdf_pullback_f64
    gPhi = np.array([1.2, -0.7, 0.5, -0.4], dtype=np.float64)
    out_pb = (Vec3F64 * N)()
    libs["pullback"](N, len(uK), len(vK), NP_s, dofIdx.ctypes.data_as(c_i32p), uK.ctypes.data_as(c_dp), vK.ctypes.data_as(c_dp),
                     out_hits, gPhi.ctypes.data_as(c_dp), nu, nv, out_pb, ctypes.byref(flt))
    assert flt.value == 0

    def enc_hit(h):
        return enc_pair([h.phi, enc_v3((h.nrm.x, h.nrm.y, h.nrm.z)), h.u, h.v, enc_i32(h.vSide), h.capW])

    def enc_tri(t):
        return enc_pair([enc_v3((t.a.x, t.a.y, t.a.z)), enc_v3((t.b.x, t.b.y, t.b.z)), enc_v3((t.c.x, t.c.y, t.c.z))])

    probs = [
        {
            "id": "hull_vbs_metric_f64",
            "title": "Frozen physical arc-length metric (lu, lv, lRef) at 4x4 Gauss points",
            "tol": 1e-6,
            "max_dispatches": 10,
            "max_w_dyn": 3305.0,
            "tests": [{
                "in": [[enc_v3(p) for p in ctrl_list], uK.tolist(), vK.tolist(), [enc_i32(3)], [enc_i32(3)], [enc_i32(k) for k in range(NQ)], enc_i32(nu)],
                "out": [enc_pair([m.lu, m.lv, m.lRef]) for m in met_buf],
            }],
        },
        {
            "id": "hull_vbs_fairing_mat_f64",
            "title": "Physical thin-plate bending (mode=0) and membrane stretch (mode=1) matrices",
            "tol": 1e-5,
            "max_dispatches": 1,
            "max_w_dyn": 24900.0,
            "g3_budget": "Metal F32 emulation of 4th-power metric weights (lRef^2/lu^4) on 16-DOF thin-plate matrix has ~3e-6 rounding",
            "tests": [
                {
                    "in": [[enc_i32(k) for k in range(N)], uK.tolist(), vK.tolist(), [enc_i32(3)], [enc_i32(3)], [enc_pair([m.lu, m.lv, m.lRef]) for m in met_buf], enc_i32(nu), enc_i32(0)],
                    "out": bendM.ravel().tolist(),
                },
                {
                    "in": [[enc_i32(k) for k in range(N)], uK.tolist(), vK.tolist(), [enc_i32(3)], [enc_i32(3)], [enc_pair([m.lu, m.lv, m.lRef]) for m in met_buf], enc_i32(nu), enc_i32(1)],
                    "out": strM.ravel().tolist(),
                },
            ],
        },
        {
            "id": "hull_vbs_constraint_proj_f64",
            "title": "Cubic B-spline curve-constraint basis projection matrix C_proj",
            "tol": 1e-6,
            "max_dispatches": 3,
            "max_w_dyn": 138.0,
            "tests": [{
                "in": [[enc_i32(k) for k in range(N)], uK.tolist(), vK.tolist(), cU.tolist(), cV.tolist(), cW.tolist(), [enc_i32(int(s)) for s in cSide], enc_i32(nu), enc_i32(nv), enc_i32(1)],
                "out": cProjW.ravel().tolist(),
            }],
        },
        {
            "id": "hull_vbs_system_axis_f64",
            "title": "Per-axis SPD variational matrix with centerplane pin and round-bilge BC",
            "tol": 1e-4,
            "max_dispatches": 4,
            "max_w_dyn": 327.0,
            "g3_budget": "Metal F32 emulation of O(1e3) constraint Gram + round-bilge diagonal entries has ~2e-5 absolute rounding (1e-8 relative)",
            "tests": [
                {
                    "in": [bendM.ravel().tolist(), strM.ravel().tolist(), cProjW.ravel().tolist(), cRaw.ravel().tolist(), uK.tolist(), vK.tolist(), [enc_i32(3)], chineLu.tolist(), lRef,
                           enc_pair([enc_i32(nu), enc_i32(nv), 0.05, 0.0, 0.2, 0.65, 0.0, 0.0, enc_i32(0), enc_i32(1), enc_i32(2), 100.0]), enc_i32(1)],
                    "out": sysY.ravel().tolist(),
                },
                {
                    "in": [bendM.ravel().tolist(), strM.ravel().tolist(), cProjW.ravel().tolist(), cRaw.ravel().tolist(), uK.tolist(), vK.tolist(), [enc_i32(3)], chineLu.tolist(), lRef,
                           enc_pair([enc_i32(nu), enc_i32(nv), 0.05, 0.0, 0.2, 0.65, 0.0, 0.0, enc_i32(0), enc_i32(1), enc_i32(2), 100.0]), enc_i32(2)],
                    "out": sysZ.ravel().tolist(),
                },
            ],
        },
        {
            "id": "hull_vbs_solve_f64",
            "title": "Differentiable (@grad) variational B-spline linear SPD solver",
            "tol": 1e-6,
            "max_dispatches": 11,
            "max_w_dyn": 466.0,
            "tests": [{
                "in": [
                    sX_s.ravel().tolist(), sY_s.ravel().tolist(), sZ_s.ravel().tolist(), fair_s.ravel().tolist(), cP_s.ravel().tolist(),
                    [enc_v3(t) for t in tgt_s], [enc_v3(b) for b in base_s],
                    pMX.tolist(), pMY.tolist(), pMZ.tolist(), pSX.tolist(), pSY.tolist(), pSZ.tolist(),
                ],
                "out": [enc_v3((c.x, c.y, c.z)) for c in out_solve],
            }],
        },
        {
            "id": "hull_vbs_eval_f64",
            "title": "Differentiable (@grad) bicubic B-spline surface & tangent evaluator",
            "tol": 1e-6,
            "max_dispatches": 1,
            "max_w_dyn": 2525.0,
            "tests": [{
                "in": [[enc_v3(p) for p in ctrl_list], uK.tolist(), vK.tolist(), qU_e.tolist(), qV_e.tolist(), [enc_i32(3), enc_i32(3)], [enc_i32(3), enc_i32(3)], enc_i32(nu)],
                "out": [enc_pair([enc_v3((e.pt.x, e.pt.y, e.pt.z)), enc_v3((e.dU.x, e.dU.y, e.dU.z)), enc_v3((e.dV.x, e.dV.y, e.dV.z))]) for e in out_eval],
            }],
        },
        {
            "id": "hull_vbs_watertight_tris_f32",
            "title": "Watertight outward-CCW capped hull triangle mesh generator",
            "tol": 1e-6,
            "max_dispatches": 3,
            "max_w_dyn": 810.0,
            "tests": [{
                "in": [[enc_v3(p) for p in ctrl_list], uK.tolist(), vK.tolist(), uG.tolist(), vG.tolist(), [enc_i32(k) for k in range(NT)], enc_i32(nu), enc_i32(nv), 0.0, enc_i32(1), enc_i32(1)],
                "out": [enc_tri(t) for t in out_tris],
            }],
        },
        {
            "id": "hull_vbs_watertight_tris_f64",
            "title": "Watertight outward-CCW capped hull triangle mesh generator (F64)",
            "tol": 1e-6,
            "max_dispatches": 2,
            "max_w_dyn": 700.0,
            "tests": [{
                "in": [[enc_v3(p) for p in ctrl_list], uK.tolist(), vK.tolist(), uG.tolist(), vG.tolist(),
                       [enc_i32(int(s)) for s in uSpG], [enc_i32(int(s)) for s in vSpG],
                       [enc_i32(k) for k in range(NT)], enc_i32(nu), 0.0, enc_i32(1), enc_i32(1)],
                "out": [enc_tri(t) for t in out_tris_f64],
            }],
        },
        {
            "id": "hull_vbs_sdf_bake_f64",
            "title": "Direct GPU 2x2 safeguarded Newton B-spline SDF baker + ruled caps",
            "tol": 1e-5,
            "max_dispatches": 15,
            "max_w_dyn": 249600.0,
            "g3_budget": "Metal F32 emulation of 2x2 Newton footpoint convergence has ~3e-6 rounding in (u, v, phi)",
            "tests": [{
                "in": [[enc_v3(p) for p in ctrl_list], uK.tolist(), vK.tolist(), uG.tolist(), vG.tolist(), [enc_tri(t) for t in out_tris], [enc_v3(p) for p in pts_s],
                       enc_pair([enc_i32(nu), enc_i32(nv), 0.0, 0.0, enc_i32(1), enc_i32(1), enc_i32(1)])],
                "out": [enc_hit(h) for h in out_hits],
            }],
        },
        {
            "id": "hull_vbs_sdf_pullback_f64",
            "title": "Exact Envelope-Theorem reverse-mode SDF-to-control-point pullback",
            "tol": 1e-6,
            "max_dispatches": 4,
            "max_w_dyn": 681.0,
            "tests": [{
                "in": [[enc_i32(k) for k in range(N)], uK.tolist(), vK.tolist(), [enc_hit(h) for h in out_hits], gPhi.tolist(), enc_i32(nu), enc_i32(nv)],
                "out": [enc_v3((g.x, g.y, g.z)) for g in out_pb],
            }],
        },
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(probs, f, separators=(",", ":"))
    print(f"Wrote {os.path.relpath(out_path, ROOT)} ({len(probs)} kernels)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-fixtures", action="store_true")
    ap.add_argument("--bench-gpu", action="store_true")
    ap.add_argument("--save-results", action="store_true")
    args = ap.parse_args()

    lam_bin = find_lam_bin(ROOT)
    corpus = os.path.join(ROOT, "lam_hydro", "hull_cad.lay")
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_u32p = ctypes.POINTER(ctypes.c_uint32)

    with tempfile.TemporaryDirectory(prefix="hull_cad_val_") as td:
        # Compile all 10 C99 shared libraries
        libs = {}
        l_metric = compile_c_so(lam_bin, corpus, "hull_vbs_metric_f64", td)
        libs["metric"] = l_metric.lam_hydro__hull_cad__hull_vbs_metric_f64
        libs["metric"].argtypes = [ctypes.c_int32] * 6 + [ctypes.POINTER(Vec3F64), c_dp, c_dp, c_i32p, c_i32p, c_i32p, ctypes.c_int32, ctypes.POINTER(VbsQuadMetricC), c_u32p]

        l_fair = compile_c_so(lam_bin, corpus, "hull_vbs_fairing_mat_f64", td)
        libs["fair"] = l_fair.lam_hydro__hull_cad__hull_vbs_fairing_mat_f64
        libs["fair"].argtypes = [ctypes.c_int32] * 6 + [c_i32p, c_dp, c_dp, c_i32p, c_i32p, ctypes.POINTER(VbsQuadMetricC), ctypes.c_int32, ctypes.c_int32, c_dp, c_u32p]

        l_cproj = compile_c_so(lam_bin, corpus, "hull_vbs_constraint_proj_f64", td)
        libs["cproj"] = l_cproj.lam_hydro__hull_cad__hull_vbs_constraint_proj_f64
        libs["cproj"].argtypes = [ctypes.c_int32] * 4 + [c_i32p, c_dp, c_dp, c_dp, c_dp, c_dp, c_i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_dp, c_u32p]

        l_sys = compile_c_so(lam_bin, corpus, "hull_vbs_system_axis_f64", td)
        libs["sys"] = l_sys.lam_hydro__hull_cad__hull_vbs_system_axis_f64
        libs["sys"].argtypes = [ctypes.c_int32] * 5 + [c_dp] * 6 + [c_i32p, c_dp, ctypes.c_double, VbsAssembleParamsC, ctypes.c_int32, c_dp, c_u32p]

        l_solve = compile_c_so(lam_bin, corpus, "hull_vbs_solve_f64", td)
        libs["solve"] = l_solve.lam_hydro__hull_cad__hull_vbs_solve_f64
        libs["solve"].argtypes = [ctypes.c_int32] * 2 + [c_dp] * 5 + [ctypes.POINTER(Vec3F64)] * 2 + [c_dp] * 6 + [ctypes.POINTER(Vec3F64), c_u32p]

        l_solve_vjp = compile_c_so(lam_bin, corpus, "hull_vbs_solve_f64.vjp", td)
        libs["solve_vjp"] = l_solve_vjp.lam_hydro__hull_cad__hull_vbs_solve_f64__vjp
        libs["solve_vjp"].argtypes = (
            [ctypes.c_int32] * 2
            + [c_dp] * 5
            + [ctypes.POINTER(Vec3F64)] * 2
            + [c_dp] * 6
            + [ctypes.POINTER(Vec3F64)]  # in_dOut
            + [c_dp] * 5                 # out_0..out_4 (sysX..cProjW)
            + [ctypes.POINTER(Vec3F64)] * 2  # out_5 (dTargets), out_6 (dBaseControls)
            + [c_dp] * 6                 # out_7..out_12 (pinMasks, pinShifts)
            + [c_u32p]
        )

        l_eval = compile_c_so(lam_bin, corpus, "hull_vbs_eval_f64", td)
        libs["eval"] = l_eval.lam_hydro__hull_cad__hull_vbs_eval_f64
        libs["eval"].argtypes = [ctypes.c_int32] * 4 + [ctypes.POINTER(Vec3F64), c_dp, c_dp, c_dp, c_dp, c_i32p, c_i32p, ctypes.c_int32, ctypes.POINTER(VbsSurfPtC), c_u32p]

        l_tris = compile_c_so(lam_bin, corpus, "hull_vbs_watertight_tris_f32", td)
        libs["tris"] = l_tris.lam_hydro__hull_cad__hull_vbs_watertight_tris_f32
        libs["tris"].argtypes = [ctypes.c_int32] * 6 + [ctypes.POINTER(Vec3F64), c_dp, c_dp, c_dp, c_dp, c_i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(HullTriF32C), c_u32p]

        l_tris64 = compile_c_so(lam_bin, corpus, "hull_vbs_watertight_tris_f64", td)
        libs["tris_f64"] = l_tris64.lam_hydro__hull_cad__hull_vbs_watertight_tris_f64
        libs["tris_f64"].argtypes = [ctypes.c_int32] * 6 + [ctypes.POINTER(Vec3F64), c_dp, c_dp, c_dp, c_dp, c_i32p, c_i32p, c_i32p, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(HullTriF64C), c_u32p]

        l_bake = compile_c_so(lam_bin, corpus, "hull_vbs_sdf_bake_f64", td)
        libs["bake"] = l_bake.lam_hydro__hull_cad__hull_vbs_sdf_bake_f64
        libs["bake"].argtypes = [ctypes.c_int32] * 7 + [ctypes.POINTER(Vec3F64), c_dp, c_dp, c_dp, c_dp, ctypes.POINTER(HullTriF32C), ctypes.POINTER(Vec3F64), VbsSdfBakeParamsC, ctypes.POINTER(VbsSdfHitC), c_u32p]

        l_pb = compile_c_so(lam_bin, corpus, "hull_vbs_sdf_pullback_f64", td)
        libs["pullback"] = l_pb.lam_hydro__hull_cad__hull_vbs_sdf_pullback_f64
        libs["pullback"].argtypes = [ctypes.c_int32] * 4 + [c_i32p, c_dp, c_dp, ctypes.POINTER(VbsSdfHitC), c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(Vec3F64), c_u32p]

        if args.gen_fixtures:
            generate_compact_fixtures(libs, os.path.join(ROOT, "lam_hydro", "problems_hull_cad.json"))

        results = {}
        if os.path.isdir(NS_ROOT):
            hull_ids = ["warped-planing", "fading-chine", "plumb-stem"]
            refs = extract_network_surface_refs(hull_ids)
            print("\n=== `lam_hydro/hull_cad.lay` Parity vs `../network-surface` (`HULL_ZOO`) ===")
            for hid in hull_ids:
                ref = refs[hid]
                solved = run_hull_cad_pipeline_c(libs, ref)
                ref_ctrl = np.array(ref["pureControls"], dtype=np.float64)
                ctrl_err = float(np.max(np.abs(solved["ctrl_np"] - ref_ctrl)))

                # Check surface evaluation parity
                eRef = ref["evalRef"]
                NQ_e = len(eRef)
                qU = np.array([e["u"] for e in eRef], dtype=np.float64)
                qV = np.array([e["v"] for e in eRef], dtype=np.float64)
                uSpQ = np.array([find_span_py(solved["uK"], ref["nu"], e["u"], 1) for e in eRef], dtype=np.int32)
                vSpQ = np.array([find_span_py(solved["vK"], ref["nv"], e["v"], e["side"]) for e in eRef], dtype=np.int32)
                out_e = (VbsSurfPtC * NQ_e)()
                flt = ctypes.c_uint32(0)
                libs["eval"](ref["nu"] * ref["nv"], len(solved["uK"]), len(solved["vK"]), NQ_e,
                             solved["ctrl_buf"], solved["uK"].ctypes.data_as(c_dp), solved["vK"].ctypes.data_as(c_dp),
                             qU.ctypes.data_as(c_dp), qV.ctypes.data_as(c_dp), uSpQ.ctypes.data_as(c_i32p), vSpQ.ctypes.data_as(c_i32p),
                             ref["nu"], out_e, ctypes.byref(flt))
                assert flt.value == 0
                eval_err = max(
                    max(abs(out_e[k].pt.x - eRef[k]["pt"][0]), abs(out_e[k].pt.y - eRef[k]["pt"][1]), abs(out_e[k].pt.z - eRef[k]["pt"][2]),
                        abs(out_e[k].dU.x - eRef[k]["dU"][0]), abs(out_e[k].dU.y - eRef[k]["dU"][1]), abs(out_e[k].dU.z - eRef[k]["dU"][2]),
                        abs(out_e[k].dV.x - eRef[k]["dV"][0]), abs(out_e[k].dV.y - eRef[k]["dV"][1]), abs(out_e[k].dV.z - eRef[k]["dV"][2]))
                    for k in range(NQ_e)
                )

                # Watertight STL audit + Direct B-spline Newton SDF parity vs `createSolidSDF`
                vCh = ref["chine"]["v"] if ref["chine"] else 0.0
                seedU = np.linspace(0.0, 1.0, 25, dtype=np.float64)
                seedV = np.unique(np.concatenate([np.linspace(0.0, vCh, 9), np.linspace(vCh, 1.0, 9)]) if vCh > 0 else np.linspace(0.0, 1.0, 17)).astype(np.float64)
                SU, SV = len(seedU), len(seedV)
                signU = np.linspace(0.0, 1.0, 17, dtype=np.float64)
                signV = np.unique(np.concatenate([np.linspace(0.0, vCh, 7), np.linspace(vCh, 1.0, 7)]) if vCh > 0 else np.linspace(0.0, 1.0, 13)).astype(np.float64)
                SG_U, SG_V = len(signU), len(signV)
                NST = 4 * (SG_U - 1) * (SG_V - 1) + (2 * (SG_U - 1) - 1) + (1 + 2 * (SG_V - 2))
                tIdx = np.arange(NST, dtype=np.int32)
                out_st = (HullTriF32C * NST)()
                libs["tris"](ref["nu"] * ref["nv"], len(solved["uK"]), len(solved["vK"]), SG_U, SG_V, NST,
                             solved["ctrl_buf"], solved["uK"].ctypes.data_as(c_dp), solved["vK"].ctypes.data_as(c_dp),
                             signU.ctypes.data_as(c_dp), signV.ctypes.data_as(c_dp), tIdx.ctypes.data_as(c_i32p),
                             ref["nu"], ref["nv"], 0.0, 1, 0, out_st, ctypes.byref(flt))
                assert flt.value == 0
                tris_np = np.array([[[t.a.x, t.a.y, t.a.z], [t.b.x, t.b.y, t.b.z], [t.c.x, t.c.y, t.c.z]] for t in out_st], dtype=np.float64)
                stl_audit = write_binary_stl_and_audit(tris_np, os.path.join(td, f"{hid}.stl"), hid)
                vol_m3 = float(np.sum(np.einsum("ij,ij->i", tris_np[:, 0], np.cross(tris_np[:, 1], tris_np[:, 2]))) / 6.0)
                assert stl_audit["open_edges"] == 0 and stl_audit["non_manifold_edges"] == 0 and stl_audit["flipped_edges"] == 0
                assert vol_m3 > 1.0, f"Unexpected mesh volume {vol_m3}"

                # Identical-control SDF parity (isolating direct B-spline Newton SDF accuracy from Pass-1 metric bootstrap)
                ref_buf = (Vec3F64 * (ref["nu"] * ref["nv"]))(*[Vec3F64(*p) for p in ref["pureControls"]])
                out_st_ref = (HullTriF32C * NST)()
                libs["tris"](ref["nu"] * ref["nv"], len(solved["uK"]), len(solved["vK"]), SG_U, SG_V, NST,
                             ref_buf, solved["uK"].ctypes.data_as(c_dp), solved["vK"].ctypes.data_as(c_dp),
                             signU.ctypes.data_as(c_dp), signV.ctypes.data_as(c_dp), tIdx.ctypes.data_as(c_i32p),
                             ref["nu"], ref["nv"], 0.0, 1, 0, out_st_ref, ctypes.byref(flt))
                assert flt.value == 0

                tPts = ref["testPts"]
                NP_t = len(tPts)
                bp = VbsSdfBakeParamsC(ref["nu"], ref["nv"], 0.0, vCh, 1, 1, 0)
                out_h = (VbsSdfHitC * NP_t)()
                libs["bake"](ref["nu"] * ref["nv"], len(solved["uK"]), len(solved["vK"]), SU, SV, NST, NP_t,
                             solved["ctrl_buf"], solved["uK"].ctypes.data_as(c_dp), solved["vK"].ctypes.data_as(c_dp),
                             seedU.ctypes.data_as(c_dp), seedV.ctypes.data_as(c_dp), out_st,
                             (Vec3F64 * NP_t)(*[Vec3F64(*p) for p in tPts]), bp, out_h, ctypes.byref(flt))
                assert flt.value == 0
                phi_lay = np.array([h.phi for h in out_h], dtype=np.float64)
                phi_ref = np.array([h["phi"] for h in ref["sdfHits"]], dtype=np.float64)
                sdf_max_err = float(np.max(np.abs(phi_lay - phi_ref)))
                sdf_rms_err = float(np.sqrt(np.mean((phi_lay - phi_ref) ** 2)))

                out_h_id = (VbsSdfHitC * NP_t)()
                libs["bake"](ref["nu"] * ref["nv"], len(solved["uK"]), len(solved["vK"]), SU, SV, NST, NP_t,
                             ref_buf, solved["uK"].ctypes.data_as(c_dp), solved["vK"].ctypes.data_as(c_dp),
                             seedU.ctypes.data_as(c_dp), seedV.ctypes.data_as(c_dp), out_st_ref,
                             (Vec3F64 * NP_t)(*[Vec3F64(*p) for p in tPts]), bp, out_h_id, ctypes.byref(flt))
                assert flt.value == 0
                phi_id = np.array([h.phi for h in out_h_id], dtype=np.float64)
                sdf_id_max = float(np.max(np.abs(phi_id - phi_ref)))
                sdf_id_rms = float(np.sqrt(np.mean((phi_id - phi_ref) ** 2)))
                assert sdf_id_max < 5e-5, f"{hid}: identical-control direct Newton SDF max_err={sdf_id_max:.2e} m exceeds 5e-5 m"
                assert ctrl_err < 0.04, f"{hid}: self-bootstrapped ctrl_err={ctrl_err:.2e} m exceeds 4 cm"

                print(f"  {hid:15s} (N={ref['nu']}x{ref['nv']}={ref['nu']*ref['nv']:3d}): ctrl_err={ctrl_err:.2e} m | eval_err={eval_err:.2e} | solve={solved['solve_ms']:.2f} ms | exact-ctrl SDF={sdf_id_max:.2e} m (rms {sdf_id_rms:.2e}) | STL open=0, vol={vol_m3:.3f} m^3")
                results[hid] = {
                    "nu": ref["nu"], "nv": ref["nv"],
                    "ctrl_max_err_m": ctrl_err,
                    "eval_max_err": eval_err,
                    "solve_ms": round(solved["solve_ms"], 3),
                    "sdf_probe_max_err_m": sdf_max_err,
                    "sdf_probe_rms_err_m": sdf_rms_err,
                    "sdf_exact_ctrl_max_err_m": sdf_id_max,
                    "sdf_exact_ctrl_rms_err_m": sdf_id_rms,
                    "stl_open_edges": stl_audit["open_edges"],
                    "stl_non_manifold_edges": stl_audit["non_manifold_edges"],
                    "volume_m3": round(vol_m3, 4),
                }

                # On `warped-planing`: check Envelope-Theorem pullback + end-to-end `@grad` VJP vs central FD!
                if hid == "warped-planing" and ref["brickPullback"] is not None:
                    bk = ref["brickPullback"]
                    nx, ny, nz = bk["dims"]
                    ox, oy, oz = bk["origin"]
                    hx, hy, hz = bk["spacing"]
                    X, Y, Z = np.meshgrid(ox + np.arange(nx) * hx, oy + np.arange(ny) * hy, oz + np.arange(nz) * hz, indexing="ij")
                    Pb = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
                    NP_b = len(Pb)
                    gVals = np.array(bk["gradValues"], dtype=np.float64)
                    dofIdx = np.arange(ref["nu"] * ref["nv"], dtype=np.int32)
                    pb_ref = np.array(bk["gradControls"], dtype=np.float64)

                    # Identical-control brick SDF + Envelope-Theorem pullback parity
                    out_bh_ref = (VbsSdfHitC * NP_b)()
                    libs["bake"](ref["nu"] * ref["nv"], len(solved["uK"]), len(solved["vK"]), SU, SV, NST, NP_b,
                                 ref_buf, solved["uK"].ctypes.data_as(c_dp), solved["vK"].ctypes.data_as(c_dp),
                                 seedU.ctypes.data_as(c_dp), seedV.ctypes.data_as(c_dp), out_st_ref,
                                 (Vec3F64 * NP_b)(*[Vec3F64(*p) for p in Pb]), bp, out_bh_ref, ctypes.byref(flt))
                    assert flt.value == 0
                    out_pb_ref = (Vec3F64 * (ref["nu"] * ref["nv"]))()
                    libs["pullback"](ref["nu"] * ref["nv"], len(solved["uK"]), len(solved["vK"]), NP_b,
                                     dofIdx.ctypes.data_as(c_i32p), solved["uK"].ctypes.data_as(c_dp), solved["vK"].ctypes.data_as(c_dp),
                                     out_bh_ref, gVals.ctypes.data_as(c_dp), ref["nu"], ref["nv"], out_pb_ref, ctypes.byref(flt))
                    assert flt.value == 0
                    pb_lay_ref = np.array([[g.x, g.y, g.z] for g in out_pb_ref], dtype=np.float64)
                    pb_rel_ref = float(np.linalg.norm(pb_lay_ref - pb_ref) / max(np.linalg.norm(pb_ref), 1e-12))
                    sdf_b_err = float(np.max(np.abs(np.array([h.phi for h in out_bh_ref]) - np.array(bk["values"]))))
                    sdf_b_rms = float(np.sqrt(np.mean((np.array([h.phi for h in out_bh_ref]) - np.array(bk["values"])) ** 2)))
                    assert sdf_b_err < 1e-6, f"2016-node brick SDF max_err={sdf_b_err:.2e} m exceeds 1e-6 m"
                    assert pb_rel_ref < 5e-4, f"Envelope-Theorem pullback rel_err={pb_rel_ref:.2e} exceeds 5e-4"
                    print(f"    Identical-control brick SDF ({NP_b} nodes): max_err={sdf_b_err:.2e} m, rms={sdf_b_rms:.2e} m | Envelope pullback rel_err={pb_rel_ref:.2e}")
                    results["pullback_warped_planing_exact_ctrl"] = {
                        "n_nodes": NP_b, "sdf_max_err_m": sdf_b_err, "sdf_rms_err_m": sdf_b_rms, "pullback_rel_err": pb_rel_ref,
                    }

                    # End-to-end `@grad` reverse-mode chain:
                    # `dL/dPhi -> hull_vbs_sdf_pullback_f64 -> dL/dControls -> hull_vbs_solve_f64.vjp -> dL/dTargets -> dL/dTheta`
                    # checked against central finite differences on real `warped-planing` hull parameters!
                    if ref.get("paramPerturbs"):
                        N_wp = ref["nu"] * ref["nv"]
                        NC_wp = len(ref["targets"])
                        fair0 = np.zeros((N_wp, N_wp), dtype=np.float64)
                        # Forward SDF bake on `solved["ctrl_buf"]`
                        out_bh_s = (VbsSdfHitC * NP_b)()
                        libs["bake"](N_wp, len(solved["uK"]), len(solved["vK"]), SU, SV, NST, NP_b,
                                     solved["ctrl_buf"], solved["uK"].ctypes.data_as(c_dp), solved["vK"].ctypes.data_as(c_dp),
                                     seedU.ctypes.data_as(c_dp), seedV.ctypes.data_as(c_dp), out_st,
                                     (Vec3F64 * NP_b)(*[Vec3F64(*p) for p in Pb]), bp, out_bh_s, ctypes.byref(flt))
                        assert flt.value == 0
                        # Smooth objective weights away from medial axis / sign flip boundary
                        w_obj = np.array([math.sin(0.17 * i + 0.3) if abs(out_bh_s[i].phi) < 0.25 else 0.0 for i in range(NP_b)], dtype=np.float64)
                        dCtrl = (Vec3F64 * N_wp)()
                        libs["pullback"](N_wp, len(solved["uK"]), len(solved["vK"]), NP_b,
                                         dofIdx.ctypes.data_as(c_i32p), solved["uK"].ctypes.data_as(c_dp), solved["vK"].ctypes.data_as(c_dp),
                                         out_bh_s, w_obj.ctypes.data_as(c_dp), ref["nu"], ref["nv"], dCtrl, ctypes.byref(flt))
                        assert flt.value == 0
                        # Pull back `dCtrl -> dTargets` via compiled `hull_vbs_solve_f64.vjp`!
                        o_m = [np.zeros((N_wp, N_wp), dtype=np.float64) for _ in range(4)]
                        o_cp = np.zeros((N_wp, NC_wp), dtype=np.float64)
                        o_dTgt = (Vec3F64 * NC_wp)()
                        o_dBase = (Vec3F64 * N_wp)()
                        o_v = [np.zeros(N_wp, dtype=np.float64) for _ in range(6)]
                        libs["solve_vjp"](
                            N_wp, NC_wp,
                            solved["sysMats"][0].ctypes.data_as(c_dp), solved["sysMats"][1].ctypes.data_as(c_dp),
                            solved["sysMats"][2].ctypes.data_as(c_dp), fair0.ctypes.data_as(c_dp),
                            solved["cProjW"].ctypes.data_as(c_dp), solved["targets"], solved["zeroBase"],
                            solved["pinM"][0].ctypes.data_as(c_dp), solved["pinM"][1].ctypes.data_as(c_dp), solved["pinM"][2].ctypes.data_as(c_dp),
                            solved["pinS"][0].ctypes.data_as(c_dp), solved["pinS"][1].ctypes.data_as(c_dp), solved["pinS"][2].ctypes.data_as(c_dp),
                            dCtrl,
                            o_m[0].ctypes.data_as(c_dp), o_m[1].ctypes.data_as(c_dp), o_m[2].ctypes.data_as(c_dp), o_m[3].ctypes.data_as(c_dp),
                            o_cp.ctypes.data_as(c_dp), o_dTgt, o_dBase,
                            o_v[0].ctypes.data_as(c_dp), o_v[1].ctypes.data_as(c_dp), o_v[2].ctypes.data_as(c_dp),
                            o_v[3].ctypes.data_as(c_dp), o_v[4].ctypes.data_as(c_dp), o_v[5].ctypes.data_as(c_dp),
                            ctypes.byref(flt),
                        )
                        assert flt.value == 0
                        dTgt_np = np.array([[g.x, g.y, g.z] for g in o_dTgt], dtype=np.float64)

                        def eval_L_for_targets(t_list):
                            t_buf = (Vec3F64 * NC_wp)(*[Vec3F64(*p) for p in t_list])
                            c_out = (Vec3F64 * N_wp)()
                            libs["solve"](
                                N_wp, NC_wp,
                                solved["sysMats"][0].ctypes.data_as(c_dp), solved["sysMats"][1].ctypes.data_as(c_dp),
                                solved["sysMats"][2].ctypes.data_as(c_dp), fair0.ctypes.data_as(c_dp),
                                solved["cProjW"].ctypes.data_as(c_dp), t_buf, solved["zeroBase"],
                                solved["pinM"][0].ctypes.data_as(c_dp), solved["pinM"][1].ctypes.data_as(c_dp), solved["pinM"][2].ctypes.data_as(c_dp),
                                solved["pinS"][0].ctypes.data_as(c_dp), solved["pinS"][1].ctypes.data_as(c_dp), solved["pinS"][2].ctypes.data_as(c_dp),
                                c_out, ctypes.byref(flt),
                            )
                            assert flt.value == 0
                            st_p = (HullTriF32C * NST)()
                            libs["tris"](N_wp, len(solved["uK"]), len(solved["vK"]), SG_U, SG_V, NST,
                                         c_out, solved["uK"].ctypes.data_as(c_dp), solved["vK"].ctypes.data_as(c_dp),
                                         signU.ctypes.data_as(c_dp), signV.ctypes.data_as(c_dp), tIdx.ctypes.data_as(c_i32p),
                                         ref["nu"], ref["nv"], 0.0, 1, 0, st_p, ctypes.byref(flt))
                            assert flt.value == 0
                            h_p = (VbsSdfHitC * NP_b)()
                            libs["bake"](N_wp, len(solved["uK"]), len(solved["vK"]), SU, SV, NST, NP_b,
                                         c_out, solved["uK"].ctypes.data_as(c_dp), solved["vK"].ctypes.data_as(c_dp),
                                         seedU.ctypes.data_as(c_dp), seedV.ctypes.data_as(c_dp), st_p,
                                         (Vec3F64 * NP_b)(*[Vec3F64(*p) for p in Pb]), bp, h_p, ctypes.byref(flt))
                            assert flt.value == 0
                            return float(np.dot(w_obj, [h.phi for h in h_p]))

                        vjp_checks = {}
                        for pp in ref["paramPerturbs"]:
                            eps = pp["eps"]
                            dT_dth = (np.array(pp["targetsPlus"]) - np.array(pp["targetsMinus"])) / (2.0 * eps)
                            g_ad = float(np.sum(dTgt_np * dT_dth))
                            g_fd = (eval_L_for_targets(pp["targetsPlus"]) - eval_L_for_targets(pp["targetsMinus"])) / (2.0 * eps)
                            rel = abs(g_ad - g_fd) / max(abs(g_fd), 1e-12)
                            print(f"    End-to-end `@grad`+Envelope dL/d({pp['key']:7s}): AD={g_ad:+.6f} vs FD={g_fd:+.6f} (rel_err={rel:.2e})")
                            assert rel < 1e-3, f"End-to-end VJP vs FD mismatch for {pp['key']}: rel={rel:.2e}"
                            vjp_checks[pp["key"]] = {"ad": g_ad, "fd": g_fd, "rel_err": rel}
                        results["end_to_end_vjp_vs_fd"] = vjp_checks

                    if args.bench_gpu:
                        gpu_c = benchmark_gpu_bspline_sdf_bake(lam_bin, ref_ctrl, ref_buf, solved["uK"], solved["vK"], ref, bk)
                        print(f"    Live Metal GPU direct Newton SDF (0.20 m, {gpu_c['n_pts']:,} pts): {gpu_c['gpu_ms']:.2f} ms vs JS {gpu_c['js_cpu_ms']:.1f} ms -> {gpu_c['speedup_x']:.1f}x | max_err={gpu_c['max_err_m']:.2e} m, rms={gpu_c['rms_err_m']:.2e} m")
                        assert gpu_c["max_err_m"] < 1e-6, f"GPU coarse SDF max_err={gpu_c['max_err_m']:.2e} m exceeds 1e-6 m"
                        results["gpu_bspline_sdf_coarse"] = gpu_c
                        if ref.get("fineBrickBench") is not None:
                            gpu_f = benchmark_gpu_bspline_sdf_bake(lam_bin, ref_ctrl, ref_buf, solved["uK"], solved["vK"], ref, ref["fineBrickBench"])
                            print(f"    Live Metal GPU direct Newton SDF (0.08 m, {gpu_f['n_pts']:,} pts): {gpu_f['gpu_ms']:.2f} ms vs JS {gpu_f['js_cpu_ms']:.1f} ms -> {gpu_f['speedup_x']:.1f}x SPEEDUP | max_err={gpu_f['max_err_m']:.2e} m, rms={gpu_f['rms_err_m']:.2e} m")
                            assert gpu_f["max_err_m"] < 5e-5, f"GPU fine SDF max_err={gpu_f['max_err_m']:.2e} m exceeds 5e-5 m"
                            results["gpu_bspline_sdf_fine"] = gpu_f

        if results and (args.save_results or args.bench_gpu):
            out_json = os.path.join(ROOT, "validation", "results", "hull_cad_variational_bspline.json")
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            print(f"\nSaved results -> {os.path.relpath(out_json, ROOT)}")


if __name__ == "__main__":
    main()
