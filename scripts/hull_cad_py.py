"""Shared ctypes ABI structs and B-spline knot/oracle helpers for `lam_cad/hull_cad.lay` callers."""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NS_ROOT = os.path.abspath(os.path.join(ROOT, "..", "network-surface"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lam_sim import Vec3F64, compile_c_so  # noqa: F401 (re-exported for callers)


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
  const zeroBase = Array.from({ length: model.nu * model.nv }, () => [0, 0, 0]);
  const pureEval = model.evaluate(model.baselineTargets, zeroBase);
  const baseEval = model.baselineEvaluation;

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

  const evalProbes = [
    [0.05, 0.1, 1], [0.25, 0.35, 1], [0.5, 0.52, -1], [0.5, 0.52, 1],
    [0.75, 0.8, 1], [0.95, 0.2, 1], [0.6, 0.95, 1], [0.3, 0.05, 1],
  ];
  const evalRef = evalProbes.map(([u, v, side]) => {
    const s = pureEval.surface.shape(u, v, side);
    return { u, v, side, pt: s.point, dU: s.alongU, dV: s.alongV };
  });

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
