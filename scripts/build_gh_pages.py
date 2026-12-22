#!/usr/bin/env python3
"""
Builds the self-contained GitHub Pages report (`docs/index.html` + `docs/.nojekyll`)
for Laminate — an agent-native concatenative array language and symbolic pull-array compiler
for differentiable 3D GPU physics (C99 SIMD + Apple Metal compute shaders).

Embeds real Apple M1 GPU outputs (2D Kelvin ship wake, 1,024-mode Kochin spectrum,
reverse-mode AD 3D wave-cancellation hull optimization, 3D D3Q19-SA URANS slices,
and 3D two-phase 833:1 interFoam dam-break & towing-tank fields) alongside side-by-side
Swift / MLX-Metal / Laminate / compiled Metal shader comparisons.
"""
import html
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
SHARED_SITE_BANNER_CSS = """
  .site-bar {
    background: #050b16;
    border-bottom: 1px solid #1e293b;
    padding: 0.55rem 1.5rem;
    font-size: 0.84rem;
  }
  .site-bar .container {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
  }
  .site-brand {
    font-family: var(--font-mono);
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: 0.02em;
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
  }
  .site-brand span.tag {
    font-size: 0.72rem;
    font-weight: 600;
    color: #7dd3fc;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.28);
    padding: 0.1rem 0.48rem;
    border-radius: 999px;
  }
  .site-switch {
    display: inline-flex;
    gap: 0.4rem;
    background: rgba(30, 41, 59, 0.75);
    padding: 0.24rem;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.2);
  }
  .site-switch a {
    text-decoration: none;
    font-weight: 600;
    font-size: 0.8rem;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    color: #cbd5e1;
    transition: background 0.15s ease, color 0.15s ease;
  }
  .site-switch a:hover { color: #ffffff; }
  .site-switch a.active {
    background: #0284c7;
    color: #ffffff;
    box-shadow: 0 1px 3px rgba(2, 132, 199, 0.4);
  }
  .doc-bridge {
    background: linear-gradient(145deg, #07101f 0%, #0c2340 60%, #0a3652 100%);
    color: #f8fafc;
    border-radius: 16px;
    padding: 1.8rem 2rem;
    border: 1px solid #1e3a5f;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1.25rem;
    margin-top: 2rem;
  }
  .doc-bridge h3 { margin: 0 0 0.4rem; color: #f8fafc; font-size: 1.28rem; }
  .doc-bridge p { margin: 0; color: #cbd5e1; max-width: 680px; font-size: 0.95rem; }
  .cta-btn {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: #10b981;
    color: #052e16;
    font-weight: 700;
    font-size: 0.9rem;
    text-decoration: none;
    padding: 0.72rem 1.25rem;
    border-radius: 10px;
    white-space: nowrap;
    box-shadow: 0 2px 8px rgba(16, 185, 129, 0.3);
  }
  .cta-btn:hover { background: #34d399; }
"""

def render_site_bar(_active_page: str = "cfd") -> str:
    return """<div class="site-bar">
  <div class="container">
    <div class="site-brand">Laminate Physics <span class="tag">3D Hydrodynamics &amp; CFD in .lam</span></div>
    <div class="site-switch" role="navigation" aria-label="Documentation sections">
      <a href="https://github.com/electricshipwrights/laminate">Laminate Language &amp; Compiler &nearr;</a>
      <a href="index.html" class="active">3D CFD &amp; Hydrodynamics Experiments</a>
      <a href="solvers.html">Solver Feature Matrix</a>
    </div>
  </div>
</div>"""

from gh_pages_cfd_intro import (
    CFD_EXTRA_CSS,
    CFD_HERO_AND_INTRO_HTML,
    DB3D_PLAYER_HTML,
    OPENFOAM_SECTION_HTML,
    DB3D_PLAYER_JS,
)
from gh_pages_suite_demos import build_suite_demos

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KOCHIN_DIR = os.path.join(ROOT, "lam_kochin")
AD_DIR = os.path.join(ROOT, "lam_ad")
URANS_DIR = os.path.join(ROOT, "lam_urans")
IF_DIR = os.path.join(ROOT, "lam_interfoam")
VOF_DIR = os.path.join(ROOT, "lam_vof")
SK_DIR = os.path.join(ROOT, "lam_seakeeping")
DOCS_DIR = os.path.join(ROOT, "docs")

# ---------------------------------------------------------------------------
# 1. Load Real Physics Data & Laminate / Metal Sources
# ---------------------------------------------------------------------------
with open(os.path.join(KOCHIN_DIR, "chine_fixture.json")) as f:
    fx = json.load(f)
with open(os.path.join(KOCHIN_DIR, "bench_k3_1024.json")) as f:
    b3 = json.load(f)
with open(os.path.join(KOCHIN_DIR, "bench_k5_4096.json")) as f:
    b5 = json.load(f)
with open(os.path.join(KOCHIN_DIR, "kochin.lay")) as f:
    _kochin_lay_src = f.read().strip()
with open(os.path.join(KOCHIN_DIR, "kochin_core.lam")) as f:
    _kochin_core_src = f.read().strip()
with open(os.path.join(KOCHIN_DIR, "problems.json")) as f:
    n_kochin_kernels = len(json.load(f))
kochin_lam_src = f"{_kochin_lay_src}\n\n// --- lam_kochin/kochin_core.lam ---\n{_kochin_core_src}"
with open(os.path.join(KOCHIN_DIR, "generated_k3_kochin.metal")) as f:
    k3_metal_lines = f.read().splitlines()
with open(os.path.join(KOCHIN_DIR, "generated_k5_kelvin.metal")) as f:
    k5_metal_lines = f.read().splitlines()

with open(os.path.join(AD_DIR, "opt_results.json")) as f:
    ad_opt = json.load(f)
with open(os.path.join(AD_DIR, "kochin_ad.lam")) as f:
    kochin_ad_src = f.read().strip()
with open(os.path.join(AD_DIR, "generated_ad2_vertex_grad.metal")) as f:
    ad2_metal_lines = f.read().splitlines()

with open(os.path.join(URANS_DIR, "urans_sim_results.json")) as f:
    urans_sim = json.load(f)
with open(os.path.join(URANS_DIR, "urans.lam")) as f:
    urans_lam_src = f.read().strip()
with open(os.path.join(URANS_DIR, "generated_u4_urans.metal")) as f:
    u4_metal_lines = f.read().splitlines()

with open(os.path.join(IF_DIR, "dambreak_results.json")) as f:
    if_dambreak_raw = json.load(f)
with open(os.path.join(IF_DIR, "towing_results.json")) as f:
    if_towing_raw = json.load(f)
with open(os.environ.get("IF_LAM_PATH", os.path.join(IF_DIR, "interfoam.lam"))) as f:
    interfoam_lam_src = f.read().strip()
with open(os.path.join(IF_DIR, "generated_interfoam_pipeline.metal")) as f:
    if_metal_lines = f.read().splitlines()
with open(os.path.join(IF_DIR, "marin_highres_results.json")) as f:
    if_marin_raw = json.load(f)
with open(os.path.join(IF_DIR, "ventilation_1m_results.json")) as f:
    if_vent1m_raw = json.load(f)

with open(os.path.join(VOF_DIR, "vof3d.lam")) as f:
    vof3d_lam_src = f.read().strip()
with open(os.path.join(VOF_DIR, "convergence_results.json")) as f:
    vof_conv_raw = json.load(f)
with open(os.path.join(VOF_DIR, "generated_vof3d_pipeline.metal")) as f:
    vof_metal_lines = f.read().splitlines()

with open(os.path.join(SK_DIR, "seakeeping.lam")) as f:
    sk_lam_src = f.read().strip()
with open(os.path.join(SK_DIR, "problems.json")) as f:
    n_sk_kernels = len(json.load(f))
with open(os.path.join(SK_DIR, "seakeeping_results.json")) as f:
    sk_results_raw = json.load(f)
with open(os.path.join(SK_DIR, "generated_seakeeping_pipeline.metal")) as f:
    sk_metal_lines = f.read().splitlines()

vof_conv_viz = {
    "grids": vof_conv_raw["grids"],
    "runs": vof_conv_raw["runs"],
    "convergence": vof_conv_raw["convergence"],
    "iz_equator": vof_conv_raw["slices_128"]["iz_equator"],
    "z_equator": vof_conv_raw["slices_128"]["z_equator"],
    "diag_mid": {
        k: [[round(x, 2) for x in row] for row in mat]
        for k, mat in vof_conv_raw["slices_128"]["diag_mid_y_eq_z"].items()
    },
    "equator_end": {
        k: [[round(x, 2) for x in row] for row in mat]
        for k, mat in vof_conv_raw["slices_128"]["equator_end_z035"].items()
    },
}

if_marin_viz = {
    "grid": if_marin_raw["grid"],
    "peaks": if_marin_raw["peaks"],
    "exp": if_marin_raw["marin_experiment"],
    "history": if_marin_raw["history"],
    "slices": {
        k: {
            "t_sec": v["t_sec"],
            "alpha": [[round(x, 2) for x in row] for row in v["alpha"]],
            "speed": [[round(x, 2) for x in row] for row in v["speed"]],
            "solid": v["solid"],
        }
        for k, v in if_marin_raw["centerline_xz_slices"].items()
    },
}

if_vent1m_viz = {
    "grid": if_vent1m_raw["grid"],
    "cases": {
        ck: {
            "label": cv["label"],
            "h_over_c": cv["h_over_c"],
            "froude_submergence": cv["froude_submergence"],
            "final_drag_fx_N": cv["final_drag_fx_N"],
            "final_lift_fz_N": cv["final_lift_fz_N"],
            "eta_trough_mm": cv["eta_trough_mm"],
            "eta_crest_mm": cv["eta_crest_mm"],
            "max_wave_slope_deta_dx": cv["max_wave_slope_deta_dx"],
            "strut_ventilation_depth_mm": cv["strut_ventilation_depth_mm"],
            "eff_interface_thickness_cells": cv["eff_interface_thickness_cells"],
            "diffuse_cells_active": cv["diffuse_cells_active"],
            "mdups": cv["mdups"],
            "free_surface_xy": cv["free_surface_xy_96x72"],
            "semispan_xz": {
                "nx": cv["semispan_xz_96x80"]["nx"],
                "nz": cv["semispan_xz_96x80"]["nz"],
                "z_ref_cell": cv["semispan_xz_96x80"]["z_ref_cell"],
                "alpha": [[round(x, 2) for x in row] for row in cv["semispan_xz_96x80"]["alpha"]],
                "speed_ratio": [[round(x, 2) for x in row] for row in cv["semispan_xz_96x80"]["speed_ratio"]],
                "solid": cv["semispan_xz_96x80"]["solid"],
            },
            "subsurface_vent_xy": {
                "z_below_surface_mm": cv["subsurface_vent_xy_96x72"]["z_below_surface_mm"],
                "alpha": [[round(x, 2) for x in row] for row in cv["subsurface_vent_xy_96x72"]["alpha"]],
                "solid": cv["subsurface_vent_xy_96x72"]["solid"],
            },
        }
        for ck, cv in if_vent1m_raw["cases"].items()
    },
}

# Compact slice payloads for instant browser rendering
if_dambreak_viz = {
    "grid": if_dambreak_raw["grid"],
    "martin_moyce": if_dambreak_raw["martin_moyce_experiment"],
    "history": if_dambreak_raw["history"],
    "slices": {
        k: {
            "t_sec": v["t_sec"],
            "alpha": [[round(x, 2) for x in row] for row in v["alpha"]],
            "speed": [[round(x, 2) for x in row] for row in v["speed"]],
            "solid": v["solid"],
        }
        for k, v in if_dambreak_raw["centerline_xz_slices"].items()
    },
}
if_towing_viz = {
    "grid": if_towing_raw["grid"],
    "physics": if_towing_raw["physics"],
    "history": if_towing_raw["history"],
    "free_surface_xy": if_towing_raw["free_surface_xy"],
    "semispan_xz": {
        "nx": if_towing_raw["semispan_xz_slice"]["nx"],
        "nz": if_towing_raw["semispan_xz_slice"]["nz"],
        "z_ref_cell": if_towing_raw["semispan_xz_slice"]["z_ref_cell"],
        "alpha": [[round(x, 2) for x in row] for row in if_towing_raw["semispan_xz_slice"]["alpha"]],
        "speed_ratio": [[round(x, 2) for x in row] for row in if_towing_raw["semispan_xz_slice"]["speed_ratio"]],
        "solid": if_towing_raw["semispan_xz_slice"]["solid"],
    },
}

zeta_4096 = [round(v * 1000.0, 3) for v in b5[0]["tests"][0]["out"]]  # millimeters

vel, rho, grav = fx["velocity"], fx["density"], fx["gravity"]
nu = grav / (vel * vel)
pref_rw = rho * (grav ** 2) / (math.pi * (vel ** 4) * math.sqrt(nu))

spec_items = b3[0]["tests"][0]["out"]
spec_sigmas = []
spec_drw = []
for m in range(0, len(spec_items), 2):
    sig, w = fx["sigma_weights"][m]
    bp, bm = spec_items[m]["pair"]
    bt_re = bp["pair"][0] + bm["pair"][0]
    bt_im = bp["pair"][1] + bm["pair"][1]
    lam = math.sqrt((nu + sig * sig) / nu)
    drw = pref_rw * (bt_re * bt_re + bt_im * bt_im) * lam
    spec_sigmas.append(round(sig, 4))
    spec_drw.append(round(drw, 4))


# ---------------------------------------------------------------------------
# 2. Lightweight Deterministic Syntax Highlighters (Swift, Metal C++, Laminate, CLI)
# ---------------------------------------------------------------------------
LAM_PRIMS = {
    "^", "_", "~", "\\", ",", ".", "'", "i",
    "+", "-", "*", "/", "%", "sin", "cos", "exp", "sqrt",
    "=", "<", ">", "select", "not", "and", "or", "branch", "scan",
    "map", "zip", "reduce", "rotate", "shift3d", "slice", "at", "length", "iota",
}

NUM_RE = re.compile(r"^-?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?f?$", re.IGNORECASE)


LAM_V2_KW = {
    "package", "import", "case", "class", "type", "kernel", "def", "val",
    "true", "false", "until", "if", "else", "match",
}
LAM_V2_TYPES = {
    "F64", "F32", "I32", "Bool", "Buf", "Buf2D", "Arr", "Vec3",
    "Complex", "ComplexPair", "Quad", "Dual2", "Halo", "Solver",
}


def _hl_lam_v2(code: str) -> str:
    token_re = re.compile(
        r'(//[^\n]*|"(?:\\.|[^"\\])*"|@[A-Za-z_]\w*|\b[A-Za-z_]\w*\b|-?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?f?)'
    )
    out = []
    last = 0
    for m in token_re.finditer(code):
        if m.start() > last:
            out.append(html.escape(code[last:m.start()]))
        tok = m.group(0)
        esc = html.escape(tok)
        if tok.startswith("//"):
            out.append(f'<span class="hl-cmt">{esc}</span>')
        elif tok.startswith('"'):
            out.append(f'<span class="hl-str">{esc}</span>')
        elif tok.startswith("@"):
            out.append(f'<span class="hl-entry">{esc}</span>')
        elif tok in LAM_V2_KW:
            out.append(f'<span class="hl-kw">{esc}</span>')
        elif tok in LAM_V2_TYPES:
            out.append(f'<span class="hl-prim">{esc}</span>')
        elif NUM_RE.match(tok):
            out.append(f'<span class="hl-num">{esc}</span>')
        else:
            out.append(esc)
        last = m.end()
    if last < len(code):
        out.append(html.escape(code[last:]))
    return "".join(out)


def hl_lam(code: str) -> str:
    if any(
        ln.lstrip().startswith(("//", "package ", "def ", "kernel def ", "case class ", "type "))
        for ln in code.splitlines()
    ):
        return _hl_lam_v2(code)

    out_lines = []
    for raw_line in code.splitlines():
        comment = ""
        line = raw_line
        if "#" in raw_line:
            idx = raw_line.index("#")
            line = raw_line[:idx]
            comment = f'<span class="hl-cmt">{html.escape(raw_line[idx:])}</span>'

        parts = re.split(r"(\s+|\[|\]|:|;)", line)
        buf = []
        expect_def_name = False
        for p in parts:
            if not p:
                continue
            if p.isspace():
                buf.append(p)
                continue
            esc = html.escape(p)
            if p == ":":
                buf.append(f'<span class="hl-kw">{esc}</span>')
                expect_def_name = True
            elif p == ";":
                buf.append(f'<span class="hl-kw">{esc}</span>')
                expect_def_name = False
            elif p == "import":
                buf.append(f'<span class="hl-kw">{esc}</span>')
            elif p.startswith('"') and p.endswith('"'):
                buf.append(f'<span class="hl-num">{esc}</span>')
            elif expect_def_name:
                buf.append(f'<span class="hl-def">{esc}</span>')
                expect_def_name = False
            elif p.startswith("@"):
                buf.append(f'<span class="hl-entry">{esc}</span>')
            elif p in ("[", "]"):
                buf.append(f'<span class="hl-brk">{esc}</span>')
            elif p in ("true", "false") or NUM_RE.match(p):
                buf.append(f'<span class="hl-num">{esc}</span>')
            elif p in LAM_PRIMS:
                buf.append(f'<span class="hl-prim">{esc}</span>')
            else:
                buf.append(f'<span class="hl-word">{esc}</span>')
        out_lines.append("".join(buf) + comment)
    return "\n".join(out_lines)


SWIFT_KW = {
    "public", "private", "internal", "func", "let", "var", "for", "in", "if",
    "else", "while", "continue", "break", "return", "struct", "init", "defer",
    "guard", "import", "lazy", "true", "false", "nil", "self",
}
SWIFT_TYPES = {
    "Double", "Float", "Int", "Int32", "Bool", "Vec3", "Quad", "PanelMesh",
    "MorinoSolution", "MLXArray", "MLXFast", "Device", "DispatchQueue",
    "Foundation", "MetalKernelHolder", "PreparedKochinPanels", "KernelBackend",
    "ADScalar", "Dual3", "DualD", "ADVec3", "ADQuad", "ADPanelMesh",
}
METAL_KW = {
    "kernel", "void", "device", "const", "uint", "int", "float", "bool",
    "for", "if", "else", "return", "inline", "using", "namespace", "metal",
}
METAL_FN = {
    "sqrt", "sin", "cos", "exp", "max", "min", "fabs",
    "thread_position_in_grid", "buffer",
}


def hl_c_like(code: str, keywords: set, types_or_fns: set) -> str:
    token_re = re.compile(
        r'(//[^\n]*|#[a-zA-Z_][^\n]*|"(?:\\.|[^"\\])*"|@[a-zA-Z_]\w*|\b[A-Za-z_]\w*\b|-?\d+(?:\.\d+)?(?:e[+-]?\d+)?f?)'
    )
    out = []
    last = 0
    for m in token_re.finditer(code):
        if m.start() > last:
            out.append(html.escape(code[last:m.start()]))
        tok = m.group(0)
        esc = html.escape(tok)
        if tok.startswith("//"):
            out.append(f'<span class="hl-cmt">{esc}</span>')
        elif tok.startswith("#"):
            out.append(f'<span class="hl-kw">{esc}</span>')
        elif tok.startswith('"'):
            out.append(f'<span class="hl-str">{esc}</span>')
        elif tok.startswith("@"):
            out.append(f'<span class="hl-kw">{esc}</span>')
        elif tok in keywords:
            out.append(f'<span class="hl-kw">{esc}</span>')
        elif tok in types_or_fns:
            out.append(f'<span class="hl-prim">{esc}</span>')
        elif NUM_RE.match(tok):
            out.append(f'<span class="hl-num">{esc}</span>')
        else:
            out.append(esc)
        last = m.end()
    if last < len(code):
        out.append(html.escape(code[last:]))
    return "".join(out)


def hl_cli(text: str) -> str:
    out = []
    for raw in text.splitlines():
        esc = html.escape(raw)
        if raw.startswith("$ "):
            out.append(f'<span class="hl-entry">{esc}</span>')
        elif raw.startswith("#"):
            out.append(f'<span class="hl-cmt">{esc}</span>')
        elif "PASS" in raw or raw.startswith("Compiled ") or raw.startswith("Wrote "):
            out.append(f'<span class="hl-def">{esc}</span>')
        elif "W_dyn" in raw or "L_static:" in raw or "Combined Score:" in raw or "Summary:" in raw:
            out.append(f'<span class="hl-prim">{esc}</span>')
        else:
            out.append(esc)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 3. Code Excerpts From Chine & Laminate
# ---------------------------------------------------------------------------
EX5_CHINE_AD = """// Chine: Sources/ChineKernels/KochinAD.swift (951 SLOC + 1,193 SLOC ADPrimitives)
// Hand-duplicated generic forward-mode Dual3 (only 3 derivatives per pass -> 1,024 passes for 3,072 vertices!)
@_specialize(exported: true, where T == Dual3)
public func quadGauss3x3AD<T: ADScalar>(
    _ vertices: [ADQuad<T>], panelIsMoving: [Bool]? = nil
) -> (pts: [[ADVec3<T>]], weights: [[T]]) {
    ...
    for p in 0..<n {
        let q = vertices[p]
        var rawW = [T](repeating: .zero, count: 9)
        var sumW = T.zero
        for g in 0..<9 {
            ptsOut[p][g] = n0Arr[g]*q.p0 + n1Arr[g]*q.p1 + n2Arr[g]*q.p2 + n3Arr[g]*q.p3
            let dXi  = dxi0[g]*q.p0  + dxi1[g]*q.p1  + dxi2[g]*q.p2  + dxi3[g]*q.p3
            let dEta = deta0[g]*q.p0 + deta1[g]*q.p1 + deta2[g]*q.p2 + deta3[g]*q.p3
            let crSq = dXi.cross(dEta).normSq
            let jac  = (crSq.primal > 1e-26) ? (crSq + 1e-32).sqrt() : T(1e-16)
            rawW[g]  = jac * w2d[g]
            sumW     = sumW + rawW[g]
        }
        let invSum = T.one / ((sumW.primal >= 1e-24) ? sumW : T(1e-24))
        for g in 0..<9 { wOut[p][g] = rawW[g] * invSum }
    }
    return (ptsOut, wOut)
}"""

EX5_LAM_AD = r"""# Archived Laminate v1 concatenative AD excerpt (superseded by Laminate v2 `@grad` in `lam_ad/kochin_ad.lay`)
# `./lam grad` differentiated v1 .lam -> .lam via stack duality:
#   (f g)† = g† f†,  ^† = +,  +† = ^,  _† = 0,  ~† = ~,  ,† = .,  ([Q] \)† = [Q†] \
# Auto-synthesized primal + VJP rules run over unboxed SymVal register-tuple tapes (0 heap, 0 atomics):
: mul_fwd_tape     , ^ . * ~ ;                              # Saves (a, b) on unboxed register tape
: mul_bwd_pair     . [ \^~ * ] ~\ muld ;                    # Product rule: dy -> (b*dy, a*dy)
: accum_adj        \~ + \, ;                                # Fan-out adjoint: ^† = +
: select_fwd_tape  [ \^ ] \ select ~ ;                      # Saves branch mask on register tape
: safe_sqrt_bwd    ^ 1e-18 > ^ [ ~ 1.0 select / ] ~\ 0.0 select ^ _ ^ ;
: zip_unzip_bwd    zip ^ [ ._ ] map ~ [ .~_ ] map ;         # Reverse-mode SOAC map unzipper
: cross_det_fwd    ~6 \ .~_ ~2 ~\~ mul_fwd_tape ;
: quad_add_adj     ~2 pair_v3_add_adj [ pair_v3_add_adj ] ~3 ;

# Pass 0 (256 GPU threads, 0.008 ms) + Pass 1 (1,024 mode threads, 1.04 ms)
# + Pass 2 (256 panel threads streaming 1,024 modes in registers -> all 3,072 3D vertex partials in 9.05 ms!)
@ad0_prep_panels      [ \. , panel_prep ] curry_map ;
@ad1_mode_adjoints    ... ; # 1,024 wave modes -> R_W + dR_W/d(B+, B-) via auto-synthesized havelock_mode_vjp
@ad2_mesh_vertex_grad ... ; # 256 curved 3D panels -> 3,072 exact 3D vertex partials (10.10 ms total GPU!)"""

def _metal_kernel_excerpt(lines, match_substr, ellipsis, head=48, tail=18):
    start = next(
        (i for i, ln in enumerate(lines) if ln.startswith("kernel void ") and match_substr in ln),
        next((i for i, ln in enumerate(lines) if ln.startswith("kernel void ")), 0),
    )
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("}")),
        min(start + head + tail, len(lines) - 1),
    )
    body = lines[start:end + 1]
    if len(body) <= head + tail + 2:
        return "\n".join(body)
    return "\n".join(body[:head] + [ellipsis] + body[-tail:])


EX5_METAL_AD2 = _metal_kernel_excerpt(
    ad2_metal_lines,
    "ad2_mesh_vertex_grad",
    "    // ... streams 1,024 modes in registers + runs panel_prep_vjp -> 12 vertex partials ...",
    head=50,
    tail=18,
)

EX6_METAL_U4 = _metal_kernel_excerpt(
    u4_metal_lines,
    "u4_d3q19_sa_urans_step",
    "    // ... 19 zero-copy shift3d D3Q19 pulls + Hermite RLBM collision + 3D Spalart-Allmaras PDE ...",
    head=50,
    tail=20,
)

EX7_METAL_IF = _metal_kernel_excerpt(
    if_metal_lines,
    "if4_prgh_poisson",
    "    // ... 6-face 833:1 variable-density beta_f = 2/(rho_P + rho_N) + Heavy-Ball relaxation ...",
    head=52,
    tail=22,
)

EX0_LAM_HYDRO = r"""# Archived Laminate v1 concatenative excerpt (superseded by Laminate v2 `lam_hydro/hydrostatics.lam` below)
: unit-vec   ^ cos ~ sin , ;
: cross      \. . ~ \~ * mul-under - ;
: clamp-pt   [ ^ .~_ pos? ] \ \~ ~ select ;
: adj-pairs  ^ 0 1 slice ~ 1 0 slice ;

: section-hydro
  [ ~ unit-vec ~, [ . [ rot-cw . ] \ - , ] ' map
    ^ 1 rotate [ x-intercept 0.0 , \.
      ^ [ clamp-pt ] ~\ [ clamp-pt ] \
      ,^. ~1 + add-pair [ . cross ] \
      \^ scale-head * ,, ] zip
    zero3 [ vadd3 ] reduce ] \^\
  ~. [ 0.5 * ^ mul-under ~ ] \
  . [ 6.0 / ] \ 6.0 / \~ + ,
  ,^. _ pos? ~ zero3 select ;"""

EX1_CHINE_K1 = """// Chine: Sources/ChineKernels/Kochin.swift (quadGauss3x3, 55 lines)
public func quadGauss3x3(_ vertices: [Quad]) -> (pts: [[Vec3]], weights: [[Double]]) {
    let sqrt35 = Foundation.sqrt(3.0 / 5.0)
    let g1d = [-sqrt35, 0.0, sqrt35], w1d = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
    var xis: [Double] = [], etas: [Double] = [], w2d: [Double] = []
    for i in 0..<3 {
        for j in 0..<3 {
            xis.append(g1d[i]); etas.append(g1d[j]); w2d.append(w1d[i] * w1d[j])
        }
    }
    let n = vertices.count
    var ptsOut = Array(repeating: Array(repeating: Vec3.zero, count: 9), count: n)
    var wOut = Array(repeating: [Double](repeating: 0.0, count: 9), count: n)

    for p in 0..<n {
        let q = vertices[p]
        var rawW = [Double](repeating: 0.0, count: 9)
        var sumW = 0.0
        for g in 0..<9 {
            let xi = xis[g], eta = etas[g]
            let n0 = 0.25 * (1.0 - xi) * (1.0 - eta)
            let n1 = 0.25 * (1.0 + xi) * (1.0 - eta)
            let n2 = 0.25 * (1.0 + xi) * (1.0 + eta)
            let n3 = 0.25 * (1.0 - xi) * (1.0 + eta)
            ptsOut[p][g] = n0 * q.p0 + n1 * q.p1 + n2 * q.p2 + n3 * q.p3

            let dXi  = -0.25*(1.0 - eta)*q.p0 + 0.25*(1.0 - eta)*q.p1
                      + 0.25*(1.0 + eta)*q.p2 - 0.25*(1.0 + eta)*q.p3
            let dEta = -0.25*(1.0 - xi)*q.p0  - 0.25*(1.0 + xi)*q.p1
                      + 0.25*(1.0 + xi)*q.p2  + 0.25*(1.0 - xi)*q.p3
            let jac = Foundation.sqrt(dXi.cross(dEta).normSq + 1e-32)
            let rw = jac * w2d[g]
            rawW[g] = rw; sumW += rw
        }
        let invSum = 1.0 / max(sumW, 1e-24)
        for g in 0..<9 { wOut[p][g] = rawW[g] * invSum }
    }
    return (ptsOut, wOut)
}"""

EX1_LAM_K1 = r"""# Archived Laminate v1 concatenative excerpt (superseded by Laminate v2 `lam_kochin/kochin.lay` below)
: pair_map      \. ^ \~ i [ i ] ~2 ;
: pair_with     ' pair_map ;
: v3_add        ~1 c_add [ + ] ~2 ;
: v3_scale      \. ^ \~ c_scale muld , ;
: v3_fma2       [ \. v3_scale v3_add ] pair_with ;
: v3_sum_diff   . ^2 v3_add ~\~ ~ -1.0 v3_scale v3_add , ;
: v3_det_yz     [ .~_ ] \ .~_ ~1 ~\~ * muld - ;
: v3_cross_step ^2 v3_det_yz ~\~ [ .. \~ ~, , ] \ .. \~ ~, , ;

# 2D Walsh-Hadamard bilinear basis per quad -> 4 paired v3_fma2 ops per Gauss point!
@k1_quad_gauss9
  , [
    [ [ .. \, . ~, , [ v3_sum_diff ] pair_map
        . ~1 , \, ,
        [ v3_sum_diff [ 0.25 v3_scale ] pair_map ] pair_map ] ~\ ] .\\
    [ [ [ .. ~\~ ] \ ^ [ .~_ ] pair_map ~\~ ~ v3_fma2
        ^ .~_ [ ~, ~ v3_fma2 ] \ \.
        v3_cross_step v3_cross_step v3_det_yz sum_sq2 ~ sq + 1e-30 + sqrt
        \~~ * , ] curry_map ] \
    [ ^ 0.0 [ .~_ + ] reduce 1e-20 max ] \ ~,
    [ ~1 / [ ..\ - 0.0 ^2 < ~\~ select ] ~2 ,, ] curry_map
  ] curry_map ;"""

EX2_CHINE_K2 = """// Chine: Sources/ChineKernels/Kochin.swift (hollowTransfer & segmentPhaseTransform)
public func hollowTransfer(kx: Double, hollowLength: Double) -> (amp: Double, phaseShift: Double) {
    let beta = 0.5 * kx * hollowLength
    let amp: Double
    if abs(beta) < 1e-3 {
        let b2 = beta * beta
        amp = 1.0 - 0.1 * b2 + (b2 * b2) / 280.0
    } else {
        amp = 3.0 * (Foundation.sin(beta) - beta * Foundation.cos(beta)) / (beta * beta * beta)
    }
    return (amp, -beta)
}

public func segmentPhaseTransform(
    xa: Double, ya: Double, za: Double, xb: Double, yb: Double, zb: Double,
    kx: Double, ky: Double, kappa: Double, sign: Double
) -> (re: Double, im: Double) {
    let reA = za * kappa, reB = zb * kappa, dRe = reB - reA
    let imA = -(xa * kx + sign * ya * ky), imB = -(xb * kx + sign * yb * ky), dIm = imB - imA
    let mag2 = dRe * dRe + dIm * dIm
    if mag2 < 1e-8 {
        let expMid = Foundation.exp(0.5 * (reA + reB)), imMid = 0.5 * (imA + imB)
        return (expMid * Foundation.cos(imMid), expMid * Foundation.sin(imMid))
    }
    let expA = Foundation.exp(reA), expB = Foundation.exp(reB)
    let numRe = expB * Foundation.cos(imB) - expA * Foundation.cos(imA)
    let numIm = expB * Foundation.sin(imB) - expA * Foundation.sin(imA)
    return ((numRe * dRe + numIm * dIm) / mag2, (numIm * dRe - numRe * dIm) / mag2)
}"""

EX2_LAM_K2 = r"""# Archived Laminate v1 concatenative excerpt (superseded by Laminate v2 `lam_kochin/kochin.lay` below)
: cis        ^ cos ~ sin , ;
: c_exp      [ exp ] .\\ cis ~ c_scale ;
: c_mul      ^2 ~1 * muld - ~\~ ~1 ~\~ * muld + , ;
: pair_diff  . ~ [ - ] pair_zip ;

: hollow_transfer
  * 0.5 * ^ -1.0 * ~ ^ sq ^ 0.04 < ~
  ^ -1.0 15120.0 / * 1.0 280.0 / + ~^ * -0.1 + * 1.0 + \~
  [ ^ ^ cis . ~\~ * - 3.0 * ~ ^ sq * [ ~^ ] \ 1.0 ~ select / ]
  ~\ select ~, ;

: seg_phase
  \, [ ~1 ~1 * muld , muld , ] pair_with
  1.0 -1.0 , ~ [
    ~ [ ..\ ~ [ * + -1.0 * ] \ ~, ] pair_with
    ^ pair_diff [ ^ . c_add 0.5 c_scale c_exp ~ [ c_exp ] pair_map pair_diff ] \
    ^ [ . -1.0 * , c_mul ] \ . sum_sq2
    ^ 0.0001 < ^ \~~ 1.0 ~ select \~ [ / ] pair_with \~ select
  ] pair_with ;

@k2_hollow_and_segment  ~^ . _ ~ hollow_transfer [ seg_phase ] ~\ , ;"""

EX3_CHINE_K3 = """// Chine: Sources/ChineKernels/MetalPanelKernels.swift (Hybrid MLX GPU panels + CPU GCD wakes)
lazy var kochinPanelKernel = MLXFast.metalKernel(
    name: "hp_kochin_gl9",
    inputNames: ["sigmaNodes", "panelVecs", "quadData", "iParams", "fParams"],
    outputNames: ["bpReOut", "bpImOut", "bmReOut", "bmImOut"],
    source: \"\"\"
        uint m = thread_position_in_grid.x;
        if ((int)m >= iParams[0]) return;
        float sig = sigmaNodes[m], nu = fParams[0], kappa = nu + sig * sig;
        float kx = sqrt(nu * kappa), ky = sig * sqrt(kappa);
        // ... 75 lines of embedded MSL string for body panels ONLY ...
        bpReOut[m] = accPRe; bpImOut[m] = accPIm; bmReOut[m] = accMRe; bmImOut[m] = accMIm;
    \"\"\"
)

// Host dispatch: allocate 5 MLXArrays -> GPU body panels -> copy 4 arrays to CPU -> GCD wake loop
(bpReF, bpImF, bmReF, bmImF) = Device.withDefaultDevice(.gpu) {
    let outs = holder.kochinPanelKernel(
        [MLXArray(sigF32, [mCount]), MLXArray(panelVecs, [nB, 6]),
         MLXArray(quadData, [nB, 36]), MLXArray(iParams, [2]), MLXArray(fParams, [3])],
        grid: (gridX, 1, 1), threadGroup: (64, 1, 1),
        outputShapes: [[mCount], [mCount], [mCount], [mCount]],
        outputDTypes: [.float32, .float32, .float32, .float32]
    )
    eval(outs)
    return (outs[0].asArray(Float.self), outs[1].asArray(Float.self),
            outs[2].asArray(Float.self), outs[3].asArray(Float.self))
}
// Lifting-foil wake segments fall back to 8-core CPU DispatchQueue.concurrentPerform:
if nw > 0 {
    DispatchQueue.concurrentPerform(iterations: mCount) { m in
        for k in 0..<nw {
            if prep.zMaxW[k] <= zCut { continue }
            let wc = prep.wakeContribution(k: k, kx: kx, ky: ky, kappa: kappa, lam: lam, sTan: sTan)
            pRePtr[m] += wc.dpRe; pImPtr[m] += wc.dpIm; mRePtr[m] += wc.dmRe; mImPtr[m] += wc.dmIm
        }
    }
}"""

EX3_LAM_K3 = r"""# Archived Laminate v1 concatenative excerpt (superseded by Laminate v2 `lam_kochin/kochin.lay` below)
: cp_add     [ c_add ] pair_zip ;
: sum_cp     [ [ 0.0 ^ , ^ , ] \ ] \ ' reduce ;
: wave_disp  ~^ sq ~^ + ~ sqrt \~~ , ~^ sqrt c_scale ^2 . _ / \~~ ;

: kochin_mode
  ~ [ .. \~ . ~ ] \ ~ wave_disp \~ ~^ . ~ /
  [ \. ,, ] \ \~~ , [ ^ ] ~2 ~\~
  \. ^ . _ \~~ hollow_transfer \~ . muld ,, \~
  # 1. Stream across 256 curved body panels x 9 Gauss-Legendre points in GPU registers:
  [ \. \~ . \~ [ .. .. [ \, \~ , ] \ ] \
    ~ 0.5 > ~ 1.0 0.0 , select \, [ \~~ ^ ] .\\ , ~ ~\~\
    . . \, \~~ ~ , \~~ . \~~ ~1 * muld -
    [ pmul_sum_diff ] \ [ ~, ] pair_with
    [ [ . ~\~ ~1 ~1 \. \~ * ^ -45.0 > ~\~ exp * 0.0 select
        muld [ [ * ~ - ] \ ] \ [ ^2 + ~\~ - , -1.0 c_scale ] \
        [ [ cis ] \ c_scale ] pair_with cp_add ] sum_cp ] ~\
    [ c_mul ] pair_zip cp_add ] sum_cp
  # 2. Stream across all 32 3D lifting-wake segments in the SAME GPU thread:
  ~ ^ .~_ .~_ [
    [ ..\ . \~ [ * ] pair_zip ^ . -1.0 ~ muld ,,
      [ ^ .~_ .~_ [ [ ~^ .~_ .~_ ~^ .~_ .~_ max ] ~\ ] \ * -45.0 >
        [ seg_phase ] \ ] \ \~ [ c_mul ] pair_zip [ ~^ ] \ cp_add \~~ select
    ] ' reduce
  ] ~2 ;

# Entire 1,024-thread GPU spectrum entrypoint = 1 line:
@k3_kochin_spectrum  ,,\ ~ [ kochin_mode . _ ] curry_map ;"""

EX3_METAL_K3 = _metal_kernel_excerpt(
    k3_metal_lines,
    "k3_kochin_spectrum",
    "    // ... [3x3 Gauss-Legendre curved panels + 32 3D wake segments fused in registers] ...",
    head=52,
    tail=20,
)

EX4_CHINE_K5 = """// Chine: Sources/ChineKernels/Kochin.swift (computeFreeSurfaceElevation, CPU 8-core GCD)
let pref = -gravity / (Double.pi * velocity * velocity * velocity * sqrtNu)
var zetaOut = [Double](repeating: 0.0, count: nPts)

zetaOut.withUnsafeMutableBufferPointer { zBuf in
    let zPtr = zBuf.baseAddress!
    DispatchQueue.concurrentPerform(iterations: nPts) { idx in
        let x = xPts[idx], y = yPts[idx]
        let env = 0.5 * (1.0 + Foundation.tanh((x - xSrcMean) / 0.5))
        var sum = 0.0
        for m in 0..<mCount {
            let px = x * kxs[m], py = y * kys[m]
            let pPlus = px + py, pMinus = px - py
            let tPlus  = -(bpRe[m] * Foundation.sin(pPlus)  + bpIm[m] * Foundation.cos(pPlus))
            let tMinus = -(bmRe[m] * Foundation.sin(pMinus) + bmIm[m] * Foundation.cos(pMinus))
            sum += 0.5 * (tPlus + tMinus) * lams[m] * weights[m]
        }
        zPtr[idx] = env * pref * sum
    }
}"""

EX4_LAM_K5 = r"""# Archived Laminate v1 concatenative excerpt (superseded by Laminate v2 `lam_kochin/kochin.lay` below)
: pmul_sum_diff  [ * ] pair_zip . ^2 + ~\~ - , ;
: sym_fold       ~^ . c_add ^ , \~~ select ;

@k5_kelvin_wake
  [ [ . ~^ sq / ^ sqrt \~~ 3.14159265 * / 0.5 * ~ ] .\\
    .. ~ ~\~\ ,,\ \~~ ,
    [ [ [ \~~ ~ sym_fold ~ . ~ ] .\\
        [ wave_disp ] .\\ / sq sq -1.0 * exp * \~~ *
        ~ [ [ c_scale ] pair_with ] ~2 ] ' zip ] \ ] \
  \, ~ [
    [ ~ ] .\\
    [ ~^ . _ - 4.0 * 40.0 ^2 < ~\~ select -40.0 max exp 1.0 + 1.0 ~ / ] .\\ *
    [ 0.0 ~ [ \. pmul_sum_diff [ cis ] pair_map [ c_mul .~_ ] pair_zip . + + ] ' reduce ] \ *
  ] curry_map ;"""

EX4_METAL_K5 = _metal_kernel_excerpt(
    k5_metal_lines,
    "k5_kelvin_wake",
    "    // ... [super-Gaussian filter & complex phasor dot product in registers] ...",
    head=48,
    tail=18,
)

WORKED_DRAFT_LAM = """# Draft: Three 2D wave/geometry kernels written independently with routing sigils
#   ^ = dup, _ = drop, ~ = swap, \\ = dip, , = pair, . = unpair, ' = curry

# @w1: Recomputes cos/sin inside per-vertex map instead of hoisting cis(phi)
@w1_heel_pts
  [ ^ cos ~ sin ,
    [ ^ ] \\ ~ [ ^ ] \\ ~
    [ . ] \\ . [ ~ ] \\ * [ * ] \\ -
    [ [ . ] \\ . ~ [ ~ ] \\ * [ * ] \\ + ] \\
    ~ , ] ' map ;

# @w2: Materializes modulated complex array, then runs TWO separate map+reduce passes
@w2_wave_energy
  [ ^ sin ~ cos ,
    [ ^ ] \\ ~ [ ^ ] \\ ~
    [ . ] \\ . ~ [ ~ ] \\ * [ * ] \\ -
    [ [ . ] \\ . [ ~ ] \\ * [ * ] \\ + ] \\
    ~ , ] zip
  ^ [ . _ ] map 0.0 [ + ] reduce ^ *
  ~ [ . ~ _ ] map 0.0 [ + ] reduce ^ * + ;

# @w3: Reconstructs 2D wake elevation zeta(x,y) = sum_m Re(A_m * exp(i*(kx*x + ky*y)))
@w3_wake_field
  ~ [ ~ [ 0.0 ] \\
    [ [ . ] \\ [ . ] \\ . [ ~ ] \\ * [ * ] \\ +
      [ . ] \\ ^ cos [ sin * ] \\ ~ [ * ] \\ - +
    ] ' reduce ] ' map ;"""

WORKED_DRAFT_CLI = """$ ./lam check -corpus draft.lam -problems problems.json -all -backend both
  PASS  @w1_heel_pts              2/2 tests  [both]
  PASS  @w2_wave_energy           2/2 tests  [both]
  PASS  @w3_wake_field            1/1 tests  [both]

Summary: 3/3 passed

$ ./lam stats -corpus draft.lam -problems problems.json
=== Laminate Static & Dynamic Cost Ledger ===
  L_compute:             46.00  (ALU=1.0, SFU [cos/sin]=3.0)
  L_plumbing:             7.10  (142 zero-SSA routing sigils * 0.05)
  L_static:              53.10

=== Dynamic Op Cost (W_dyn, Hardware-Aligned) ===
  @w1_heel_pts            W_dyn =     14.00  (cos + sin evaluated per vertex!)
  @w2_wave_energy         W_dyn =     16.75  (2 separate map+reduce passes!)
  @w3_wake_field          W_dyn =     48.00  (3 modes per field point)
  W_dyn_total:            78.75
# ^ Instant VM feedback: @w1 pays 8.0 SFU ops/vertex for loop-invariant cos/sin,
#   and @w2 traverses the modulated wave array twice instead of reducing a tuple."""

WORKED_OPT_LAM = """# Hoisted & Factored Corpus: SO(2) hull rotation == U(1) complex phasor multiplication
# Pure-plumbing words ([plumb]) use sigils+digits only (0 emitted SSA instructions):
: ~1  [ . ] \\ . [ ~ ] \\ ;

# Domain compute words ([comp]) share complex phasor arithmetic across all 3 kernels:
: pmul2  ~1 * [ * ] \\ ;
: cis    ^ cos ~ sin , ;
: c_mul  [ ^ ] \\ ~ [ ^ ] \\ ~ pmul2 -
         [ . ~ , pmul2 + ] \\ ~ , ;

# 1. Hoists cis(phi) outside the vertex map (2 SFU ops total instead of 2*N!)
@w1_heel_pts
  cis [ c_mul ] ' map ;

# 2. Single-pass complex tuple reduction (0 intermediate array allocations)
@w2_wave_energy
  [ cis c_mul ] zip
  0.0 ^ , [ ~1 + [ + ] \\ , ] reduce
  ^ pmul2 + ;

# 3. Reuses the exact same 2D dot-product + cis + c_mul operator in registers
@w3_wake_field
  ~ [ ~ [ 0.0 ] \\
    [ [ . ] \\ pmul2 + cis c_mul . _ + ] ' reduce
  ] ' map ;"""

WORKED_OPT_CLI = """$ ./lam check -corpus corpus.lam -problems problems.json -all -backend both
  PASS  @w1_heel_pts              2/2 tests  [both]
  PASS  @w2_wave_energy           2/2 tests  [both]
  PASS  @w3_wake_field            1/1 tests  [both]

$ ./lam stats -corpus corpus.lam -problems problems.json
=== Laminate Static & Dynamic Cost Ledger ===
  Dictionary:            24.45  (4 words: 1 [plumb], 3 [comp])
  L_compute:             38.00  |  L_plumbing: 3.15
  L_static:              41.15  (-22.5% static cost)

=== Dynamic Op Cost (W_dyn, Hardware-Aligned) ===
  @w1_heel_pts            W_dyn =      8.00  (-42.9%: cos/sin hoisted once!)
  @w2_wave_energy         W_dyn =     15.25  (fused 1-pass tuple reduction!)
  @w3_wake_field          W_dyn =     48.00  (0 B intermediate buffers)
  W_dyn_total:            71.25

# Benchmarked at scale (65k vertices + 65k modes + 256x4,096 wake on Apple M1):
#   1-Core C99 (-O3):   0.729 ms -> 0.390 ms  (1.87x faster)
#   Apple M1 Metal GPU: 4.345 ms -> 2.458 ms  (1.77x faster)"""

WORKED_S4_METAL_W1 = """// Generated by: ./lam compile -corpus corpus.lam -entry w1_heel_pts
// Notice: ALL `,`, `.`, `\\`, `'`, `~1`, `pmul2`, `cis`, `c_mul` vanished on the
// compile-time SymVal stack -> 9 flat SSA float/int registers, hoisted cos/sin!
kernel void lam_kernel(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 4u) return;
    const float v_1 = cos(in_buf[8]);
    const float v_2 = sin(in_buf[8]);
    const int   v_3 = (0 + (((int)gid)) * 2);
    const float v_4 = (in_buf[(v_3 + 1)] * v_2);
    const float v_5 = (in_buf[v_3] * v_1);
    const float v_6 = (v_5 - v_4);
    const float v_7 = (in_buf[(v_3 + 1)] * v_1);
    const float v_8 = (in_buf[v_3] * v_2);
    const float v_9 = (v_8 + v_7);
    out_buf[(((int)gid) * 2)]     = v_6;
    out_buf[((((int)gid) * 2) + 1)] = v_9;
}"""

WORKED_S4_METAL_W3 = """// Generated by: ./lam compile -corpus corpus.lam -entry w3_wake_field
// Outer `' map` -> Metal GPU grid (`gid`); inner `' reduce` -> zero-spill
// register loop (`acc_2`), dead-code-eliminating even the unused Im(c_mul)!
kernel void lam_kernel(
    device const float* in_buf [[buffer(0)]],
    device float* out_buf [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 4u) return;
    const int v_1 = (12 + (((int)gid)) * 2);
    float acc_2 = 0.0f;
    for (int ri_3 = 0; ri_3 < 3; ri_3++) {
        const int   v_4  = (0 + (ri_3) * 4);
        const float v_5  = (in_buf[((v_4 + 2) + 1)] * in_buf[(v_1 + 1)]);
        const float v_6  = (in_buf[(v_4 + 2)] * in_buf[v_1]);
        const float v_7  = (v_6 + v_5);
        const float v_8  = cos(v_7);
        const float v_9  = sin(v_7);
        const float v_10 = (in_buf[(v_4 + 1)] * v_9);
        const float v_11 = (in_buf[v_4] * v_8);
        const float v_12 = (v_11 - v_10);
        acc_2 = (acc_2 + v_12);
    }
    out_buf[(((int)gid) * 1)] = acc_2;
}"""

SVG_COMPILER_ARCH = """<svg class="diagram-svg" viewBox="0 0 1120 330" role="img" aria-label="Laminate compilation pipeline from point-free concatenative source through SymVal SROA unboxing, target-aware pull-array fusion, and stack-duality reverse AD to C99 and Apple Metal">
  <defs>
    <linearGradient id="archDark" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#0c4a6e"/>
    </linearGradient>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#0284c7"/>
    </marker>
    <marker id="arrEmerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#059669"/>
    </marker>
    <marker id="arrPurple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#7c3aed"/>
    </marker>
  </defs>

  <!-- Stage 1: .lam Source -->
  <rect x="16" y="34" width="238" height="264" rx="13" fill="url(#archDark)" stroke="#0284c7" stroke-width="1.6"/>
  <text x="135" y="64" text-anchor="middle" font-size="11" font-weight="700" fill="#38bdf8" letter-spacing="0.06em">1 &middot; .LAM SPECIFICATION</text>
  <text x="135" y="88" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="700" fill="#f8fafc">35 Primitives (7 Sigils)</text>
  <line x1="34" y1="104" x2="236" y2="104" stroke="#1e3a5f" stroke-width="1"/>
  <text x="32" y="128" font-size="11.5" fill="#e2e8f0" font-weight="600">&bull; Routing Sigils (0 SSA ops)</text>
  <text x="42" y="146" font-family="JetBrains Mono, monospace" font-size="10.8" fill="#7dd3fc">^ _ ~ \\ , . &apos;  [plumb]</text>
  <text x="32" y="174" font-size="11.5" fill="#e2e8f0" font-weight="600">&bull; Parallel Array SOACs</text>
  <text x="42" y="192" font-family="JetBrains Mono, monospace" font-size="10.6" fill="#7dd3fc">map zip reduce shift3d</text>
  <text x="32" y="220" font-size="11.5" fill="#e2e8f0" font-weight="600">&bull; Acyclic Helper DAG</text>
  <text x="42" y="238" font-size="10.8" fill="#94a3b8">876&ndash;2,501 tok (36&ndash;89 SLOC)</text>
  <rect x="30" y="256" width="210" height="28" rx="7" fill="rgba(52,211,153,0.14)" stroke="rgba(52,211,153,0.4)"/>
  <text x="135" y="274" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.2" font-weight="700" fill="#6ee7b7">0 Pointer / Index Boilerplate</text>

  <!-- Arrow 1 -> 2 (Primal) & 1 -> 2b (lam grad) -->
  <path d="M 254 128 L 296 106" fill="none" stroke="#0284c7" stroke-width="1.9" marker-end="url(#arrBlue)"/>
  <path d="M 254 214 L 296 236" fill="none" stroke="#7c3aed" stroke-width="1.9" marker-end="url(#arrPurple)"/>

  <!-- Stage 2a: SymVal Symbolic Abstract Interpreter -->
  <rect x="302" y="34" width="268" height="122" rx="11" fill="#f0f9ff" stroke="#38bdf8" stroke-width="1.5"/>
  <text x="318" y="57" font-size="11" font-weight="700" fill="#0369a1" letter-spacing="0.05em">2A &middot; SYMVAL ABSTRACT STACK (SROA)</text>
  <text x="318" y="79" font-size="12" font-weight="700" fill="#0f172a">Compile-Time Tuple &amp; Closure Elimination</text>
  <text x="318" y="99" font-size="10.8" fill="#334155">Executes <tspan font-family="JetBrains Mono, monospace">^ _ ~ \\ , . &apos;</tspan> and word boundaries</text>
  <text x="318" y="116" font-size="10.8" fill="#334155">symbolically; unboxes nested <tspan font-family="JetBrains Mono, monospace">SymPair</tspan> trees</text>
  <text x="318" y="136" font-family="JetBrains Mono, monospace" font-size="10.4" font-weight="700" fill="#0284c7">&rarr; Flat SSA scalar registers (0 heap/boxing)</text>

  <!-- Stage 2b: lam grad Stack-Duality AD -->
  <rect x="302" y="176" width="268" height="122" rx="11" fill="#faf5ff" stroke="#a855f7" stroke-width="1.5"/>
  <text x="318" y="199" font-size="11" font-weight="700" fill="#6d28d9" letter-spacing="0.05em">2B &middot; ./LAM GRAD STACK DUALITY</text>
  <text x="318" y="221" font-size="12" font-weight="700" fill="#1e1b4b">Source-to-Source Reverse-Mode AD</text>
  <text x="318" y="241" font-family="JetBrains Mono, monospace" font-size="10.5" fill="#4c1d95">(f g)&dagger;=g&dagger;f&dagger;  ^&dagger;=+  +&dagger;=^  ,&dagger;=.  shift&dagger;=&minus;d</text>
  <text x="318" y="260" font-size="10.8" fill="#334155">Emits pure <tspan font-family="JetBrains Mono, monospace">.lam</tspan> VJP with register tapes</text>
  <text x="318" y="280" font-family="JetBrains Mono, monospace" font-size="10.4" font-weight="700" fill="#6d28d9">&rarr; Feeds directly back into SymVal SROA</text>

  <!-- Loop arrow from 2b -> 2a & arrows -> Stage 3 -->
  <path d="M 436 176 L 436 160" fill="none" stroke="#7c3aed" stroke-width="1.7" stroke-dasharray="4,2" marker-end="url(#arrPurple)"/>
  <line x1="570" y1="95" x2="612" y2="142" stroke="#0284c7" stroke-width="1.9" marker-end="url(#arrBlue)"/>
  <line x1="570" y1="237" x2="612" y2="190" stroke="#7c3aed" stroke-width="1.9" marker-end="url(#arrPurple)"/>

  <!-- Stage 3: Target-Aware Pull-Array Lowering -->
  <rect x="618" y="76" width="224" height="180" rx="11" fill="#f8fafc" stroke="#64748b" stroke-width="1.5"/>
  <text x="632" y="100" font-size="11" font-weight="700" fill="#334155" letter-spacing="0.05em">3 &middot; PULL-ARRAY FUSION</text>
  <text x="632" y="122" font-size="12" font-weight="700" fill="#0f172a">Target-Aware SOAC Lowering</text>
  <text x="632" y="144" font-size="10.8" fill="#334155">&bull; <tspan font-weight="700">TargetC:</tspan> hoists curried</text>
  <text x="642" y="160" font-size="10.6" fill="#475569">tables into CPU L1 cache</text>
  <text x="632" y="182" font-size="10.8" fill="#334155">&bull; <tspan font-weight="700">TargetMetal:</tspan> streams lazy</text>
  <text x="642" y="198" font-size="10.6" fill="#475569">pull-arrays (&gt;64f) in regs</text>
  <text x="632" y="220" font-size="10.8" fill="#334155">&bull; <tspan font-weight="700">shift3d:</tspan> 1-float stencil</text>
  <text x="642" y="236" font-size="10.6" fill="#047857" font-weight="600">0 B per-thread DRAM spills</text>

  <!-- Arrows 3 -> 4a / 4b -->
  <path d="M 842 136 L 882 96" fill="none" stroke="#059669" stroke-width="1.9" marker-end="url(#arrEmerald)"/>
  <path d="M 842 196 L 882 234" fill="none" stroke="#059669" stroke-width="1.9" marker-end="url(#arrEmerald)"/>

  <!-- Stage 4a: Apple Metal GPU -->
  <rect x="888" y="34" width="216" height="122" rx="11" fill="#ecfdf5" stroke="#10b981" stroke-width="1.6"/>
  <text x="902" y="57" font-size="11" font-weight="700" fill="#047857" letter-spacing="0.05em">4A &middot; APPLE METAL GPU</text>
  <text x="902" y="79" font-size="12" font-weight="700" fill="#064e3b">Fused .metal &amp; Pipelines</text>
  <text x="902" y="99" font-size="10.7" fill="#065f46">&bull; 8.4&ndash;25.2&times; vs Swift+MLX</text>
  <text x="902" y="117" font-size="10.7" fill="#065f46">&bull; 10.4&times; GPU vs C99 Rev. AD</text>
  <text x="902" y="135" font-size="10.7" font-weight="700" fill="#047857">&bull; 60.4 MCUPS (45&ndash;84% DRAM)</text>

  <!-- Stage 4b: Vectorized C99 -->
  <rect x="888" y="176" width="216" height="122" rx="11" fill="#f0fdf4" stroke="#34d399" stroke-width="1.5"/>
  <text x="902" y="199" font-size="11" font-weight="700" fill="#047857" letter-spacing="0.05em">4B &middot; VECTORIZED C99 CPU</text>
  <text x="902" y="221" font-size="12" font-weight="700" fill="#064e3b">clang -O3 (IEEE parity)</text>
  <text x="902" y="241" font-size="10.7" fill="#065f46">&bull; 11.7&times; 1-core GL9 vs Swift</text>
  <text x="902" y="259" font-size="10.7" fill="#065f46">&bull; 50.5k 2-DOF solves/s (1c)</text>
  <text x="902" y="277" font-size="10.7" font-weight="700" fill="#047857">&bull; ~4e-7 parity vs Metal GPU</text>
</svg>"""

SVG_AGENT_WORKFLOW = """<svg class="diagram-svg" viewBox="0 0 1080 286" role="img" aria-label="Agent-native Laminate co-design loop combining LLM algebraic synthesis with deterministic lam check verification, W_dyn dynamic op costing, lam grad AD, and Metal GPU compilation">
  <defs>
    <marker id="wfArr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#0284c7"/>
    </marker>
    <marker id="wfFeedback" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#7c3aed"/>
    </marker>
    <marker id="wfGreen" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#059669"/>
    </marker>
  </defs>

  <!-- Swimlane background -->
  <rect x="14" y="16" width="1052" height="254" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>

  <!-- Box 1: Agent Draft & Algebraic Factoring -->
  <rect x="32" y="64" width="234" height="146" rx="11" fill="#faf5ff" stroke="#8b5cf6" stroke-width="1.9"/>
  <rect x="46" y="76" width="112" height="20" rx="9" fill="#ede9fe"/>
  <text x="102" y="90" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="700" fill="#6d28d9">1 &middot; AGENT-DRIVEN</text>
  <text x="46" y="114" font-size="12.5" font-weight="700" fill="#1e1b4b">SOAC &amp; Algebra Synthesis</text>
  <text x="46" y="135" font-size="10.8" fill="#475569">&bull; Express physics with <tspan font-family="JetBrains Mono, monospace">map/zip/</tspan></text>
  <text x="54" y="151" font-size="10.8" fill="#475569"><tspan font-family="JetBrains Mono, monospace">reduce/shift3d</tspan> &amp; sigils</text>
  <text x="46" y="171" font-size="10.8" fill="#475569">&bull; Hoist loop invariants, power/</text>
  <text x="54" y="187" font-size="10.8" fill="#475569">Horner bases &amp; recurrences</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="266" y1="137" x2="304" y2="137" stroke="#0284c7" stroke-width="2.0" marker-end="url(#wfArr)"/>

  <!-- Box 2: Deterministic DAG, Shape & VM Gate -->
  <rect x="310" y="64" width="224" height="146" rx="11" fill="#ffffff" stroke="#0284c7" stroke-width="1.9"/>
  <rect x="324" y="76" width="128" height="20" rx="9" fill="#e0f2fe"/>
  <text x="388" y="90" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="700" fill="#0369a1">2 &middot; DETERMINISTIC</text>
  <text x="324" y="114" font-size="12.5" font-weight="700" fill="#0f172a">./lam check</text>
  <text x="324" y="135" font-size="10.8" fill="#334155">&bull; Acyclic DAG &amp; bidirectional</text>
  <text x="332" y="151" font-size="10.8" fill="#334155"><tspan font-family="JetBrains Mono, monospace">[plumb]</tspan>/<tspan font-family="JetBrains Mono, monospace">[comp]</tspan> naming check</text>
  <text x="324" y="171" font-size="10.8" fill="#334155">&bull; Static GPU tensor shapes</text>
  <text x="324" y="187" font-size="10.8" fill="#0369a1" font-weight="600">&bull; Exact float fixtures (&lt;5 ms)</text>

  <!-- Arrow 2 -> 3 -->
  <line x1="534" y1="137" x2="572" y2="137" stroke="#0284c7" stroke-width="2.0" marker-end="url(#wfArr)"/>

  <!-- Box 3: Hardware-Aligned Static + Dynamic Cost Ledger -->
  <rect x="578" y="64" width="236" height="146" rx="11" fill="#ffffff" stroke="#0284c7" stroke-width="1.9"/>
  <rect x="592" y="76" width="128" height="20" rx="9" fill="#e0f2fe"/>
  <text x="656" y="90" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.8" font-weight="700" fill="#0369a1">3 &middot; DETERMINISTIC</text>
  <text x="592" y="114" font-size="12.5" font-weight="700" fill="#0f172a">./lam stats -problems</text>
  <text x="592" y="135" font-size="10.8" fill="#334155">&bull; <tspan font-family="JetBrains Mono, monospace" font-weight="700">L_plumbing:</tspan> <tspan font-family="JetBrains Mono, monospace">0.05</tspan> per sigil</text>
  <text x="592" y="153" font-size="10.8" fill="#334155">&bull; <tspan font-family="JetBrains Mono, monospace" font-weight="700">W_dyn:</tspan> VM dynamic ops/elem</text>
  <text x="602" y="169" font-family="JetBrains Mono, monospace" font-size="10.1" fill="#0369a1">ALU=1.0, at=1.5, SFU=4.0</text>
  <text x="592" y="187" font-size="10.6" fill="#475569">Exposes unhoisted work instantly</text>

  <!-- Feedback arc 3 -> 1 -->
  <path d="M 696 64 C 696 28, 148 28, 148 58" fill="none" stroke="#7c3aed" stroke-width="1.9" stroke-dasharray="5,3" marker-end="url(#wfFeedback)"/>
  <text x="422" y="34" text-anchor="middle" font-size="10.5" font-weight="700" fill="#5b21b6">Target-portable algorithmic iteration (no live GPU timer needed &middot; zero host-CPU overfitting)</text>

  <!-- Arrow 3 -> 4 -->
  <line x1="814" y1="137" x2="852" y2="137" stroke="#059669" stroke-width="2.1" marker-end="url(#wfGreen)"/>

  <!-- Box 4: Deterministic AD & Native GPU Compilation -->
  <rect x="858" y="64" width="190" height="146" rx="11" fill="#ecfdf5" stroke="#059669" stroke-width="1.9"/>
  <rect x="872" y="76" width="136" height="20" rx="9" fill="#d1fae5"/>
  <text x="940" y="90" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.6" font-weight="700" fill="#065f46">4 &middot; 100% AUTOMATIC</text>
  <text x="872" y="114" font-size="12.4" font-weight="700" fill="#064e3b">grad / compile / pipeline</text>
  <text x="872" y="135" font-size="10.8" fill="#065f46">&bull; Auto-synthesized VJPs</text>
  <text x="872" y="153" font-size="10.8" fill="#065f46">&bull; Standalone C99 (<tspan font-family="JetBrains Mono, monospace">-O3</tspan>)</text>
  <text x="872" y="171" font-size="10.8" fill="#065f46">&bull; Fused <tspan font-family="JetBrains Mono, monospace">.metal</tspan> shaders &amp;</text>
  <text x="880" y="187" font-size="10.8" fill="#065f46">multi-kernel CFD loops</text>

  <text x="540" y="248" text-anchor="middle" font-size="10.8" fill="#475569">Because <tspan font-family="JetBrains Mono, monospace" font-weight="600">check</tspan> and <tspan font-family="JetBrains Mono, monospace" font-weight="600">W_dyn</tspan> run deterministically on tiny unit-test tensors in milliseconds, even fast lightweight models author roofline GPU kernels.</text>
</svg>"""


# ---------------------------------------------------------------------------
# 4. Assemble Part I (`docs/index.html`) & Part II (`docs/cfd.html`)
# ---------------------------------------------------------------------------
BASE_CSS = f"""  :root {{
    --bg: #f8fafc;
    --surface: #ffffff;
    --ink: #0f172a;
    --ink-muted: #475569;
    --ink-subtle: #64748b;
    --border: #e2e8f0;
    --accent: #0284c7;
    --accent-dark: #0369a1;
    --teal: #0d9488;
    --emerald: #059669;
    --amber: #d97706;
    --rose: #e11d48;
    --code-bg: #0b1120;
    --code-header: #131c31;
    --code-border: #1e293b;
    --font-sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --font-serif: "Charter", "Bitstream Charter", "Sitka Text", Cambria, Georgia, serif;
    --font-mono: "JetBrains Mono", "SF Mono", "Fira Code", Menlo, Consolas, monospace;
  }}

  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--font-sans);
    line-height: 1.65;
    -webkit-font-smoothing: antialiased;
  }}

  .hero {{
    background: linear-gradient(155deg, #07101f 0%, #0c2340 55%, #0a3652 100%);
    color: #f8fafc;
    padding: 4.5rem 1.5rem 3.75rem;
    border-bottom: 1px solid #1e3a5f;
  }}
  .container {{
    max-width: 1120px;
    margin: 0 auto;
  }}
  .eyebrow {{
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    margin-bottom: 1.1rem;
  }}
  .hero h1 {{
    font-size: clamp(1.95rem, 3.6vw, 2.95rem);
    line-height: 1.16;
    letter-spacing: -0.025em;
    margin: 0 0 1.1rem;
    max-width: 960px;
  }}
  .hero p.lead {{
    font-size: 1.12rem;
    line-height: 1.65;
    color: #cbd5e1;
    max-width: 890px;
    margin: 0 0 2rem;
  }}

  .stat-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 1rem;
  }}
  .stat-card {{
    background: rgba(15, 23, 42, 0.62);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    backdrop-filter: blur(8px);
  }}
  .stat-card .val {{
    font-family: var(--font-mono);
    font-size: 1.85rem;
    font-weight: 700;
    color: #38bdf8;
    line-height: 1.15;
  }}
  .stat-card .val.emerald {{ color: #34d399; }}
  .stat-card .val.amber {{ color: #fbbf24; }}
  .stat-card .lbl {{
    font-size: 0.88rem;
    font-weight: 600;
    color: #f1f5f9;
    margin-top: 0.35rem;
  }}
  .stat-card .sub {{
    font-size: 0.78rem;
    color: #94a3b8;
    margin-top: 0.2rem;
  }}

  nav.toc {{
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 30;
  }}
  nav.toc .container {{
    display: flex;
    gap: 1.4rem;
    overflow-x: auto;
    padding: 0.7rem 1.5rem;
    font-size: 0.86rem;
    font-weight: 600;
    white-space: nowrap;
  }}
  nav.toc a {{
    color: var(--ink-muted);
    text-decoration: none;
  }}
  nav.toc a:hover {{ color: var(--accent); }}

  main.container {{
    padding: 2.75rem 1.5rem 5rem;
  }}
  section {{
    margin-bottom: 3.75rem;
  }}
  h2 {{
    font-size: 1.65rem;
    letter-spacing: -0.02em;
    margin: 0 0 0.75rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--border);
  }}
  h3 {{
    font-size: 1.2rem;
    letter-spacing: -0.01em;
    margin: 1.9rem 0 0.6rem;
  }}
  p {{
    margin: 0 0 1rem;
    color: #1e293b;
  }}
  code.inline {{
    font-family: var(--font-mono);
    font-size: 0.86em;
    background: #e2e8f0;
    color: #0f172a;
    padding: 0.14em 0.42em;
    border-radius: 5px;
  }}

  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.5rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  }}

  .viz-grid {{
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 1.25rem;
    align-items: stretch;
  }}
  @media (max-width: 920px) {{
    .viz-grid {{ grid-template-columns: 1fr; }}
  }}
  .viz-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.7rem;
  }}
  .viz-title {{
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--ink);
  }}
  .viz-controls {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    font-size: 0.8rem;
    color: var(--ink-muted);
  }}
  .viz-controls label {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    cursor: pointer;
    user-select: none;
  }}
  canvas.physics-canvas {{
    width: 100%;
    height: auto;
    border-radius: 9px;
    border: 1px solid #cbd5e1;
    display: block;
    background: #071324;
    cursor: crosshair;
  }}
  .viz-footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.6rem;
    font-family: var(--font-mono);
    font-size: 0.76rem;
    color: var(--ink-subtle);
  }}
  .colorbar {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
  }}
  .colorbar-grad {{
    width: 110px;
    height: 10px;
    border-radius: 4px;
    background: linear-gradient(90deg, #0c4a6e 0%, #0284c7 28%, #f8fafc 46%, #f59e0b 74%, #b91c1c 100%);
    border: 1px solid #cbd5e1;
  }}

  .table-wrap {{
    overflow-x: auto;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin: 1.1rem 0 1.5rem;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.89rem;
  }}
  th, td {{
    padding: 0.72rem 0.95rem;
    text-align: left;
    border-bottom: 1px solid var(--border);
  }}
  th {{
    background: #f1f5f9;
    font-weight: 700;
    color: #334155;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  tr:last-child td {{ border-bottom: none; }}
  td.num, th.num {{
    text-align: right;
    font-family: var(--font-mono);
    font-size: 0.85rem;
  }}
  tr.highlight-row {{
    background: #f0f9ff;
    font-weight: 600;
  }}
  .badge {{
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-weight: 700;
    padding: 0.15rem 0.5rem;
    border-radius: 999px;
  }}
  .badge-fast {{ background: #dcfce7; color: #166534; }}
  .badge-blue {{ background: #e0f2fe; color: #075985; }}
  .badge-amber {{ background: #fef3c7; color: #92400e; }}
  .badge-purple {{ background: #ede9fe; color: #5b21b6; }}
  .badge-win {{
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-weight: 700;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    background: #dcfce7;
    color: #166534;
  }}

  .diagram-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.15rem 1.25rem 1rem;
    margin: 1.2rem 0 1.6rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    overflow-x: auto;
  }}
  .diagram-svg {{
    width: 100%;
    min-width: 760px;
    height: auto;
    display: block;
    font-family: var(--font-sans);
  }}
  .diagram-caption {{
    font-size: 0.81rem;
    color: var(--ink-subtle);
    margin-top: 0.65rem;
    padding-top: 0.55rem;
    border-top: 1px solid var(--border);
  }}

  .bar-group {{
    margin: 1.1rem 0 1.5rem;
  }}
  .bar-row {{
    display: grid;
    grid-template-columns: 245px 1fr 115px;
    align-items: center;
    gap: 0.85rem;
    margin-bottom: 0.55rem;
    font-size: 0.85rem;
  }}
  @media (max-width: 680px) {{
    .bar-row {{ grid-template-columns: 1fr; gap: 0.25rem; margin-bottom: 0.85rem; }}
  }}
  .bar-label {{
    font-weight: 600;
    color: #334155;
  }}
  .bar-track {{
    background: #f1f5f9;
    height: 22px;
    border-radius: 6px;
    overflow: hidden;
    position: relative;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 6px;
    transition: width 0.4s ease;
  }}
  .bar-fill.chine-cpu {{ background: #94a3b8; }}
  .bar-fill.chine-mlx {{ background: #f59e0b; }}
  .bar-fill.lam-sync {{ background: #0ea5e9; }}
  .bar-fill.lam-gpu  {{ background: linear-gradient(90deg, #059669, #10b981); }}
  .bar-val {{
    font-family: var(--font-mono);
    font-size: 0.82rem;
    text-align: right;
    font-weight: 600;
    color: #0f172a;
  }}

  .code-compare {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
    margin: 1rem 0 1.75rem;
  }}
  @media (max-width: 980px) {{
    .code-compare {{ grid-template-columns: 1fr; }}
  }}
  .code-pane {{
    background: var(--code-bg);
    border: 1px solid var(--code-border);
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .code-head {{
    background: var(--code-header);
    border-bottom: 1px solid var(--code-border);
    padding: 0.6rem 0.95rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.79rem;
    color: #cbd5e1;
  }}
  .code-head .lang-tag {{
    font-family: var(--font-mono);
    font-weight: 700;
    color: #f8fafc;
  }}
  .code-head .meta-tag {{
    font-family: var(--font-mono);
    font-size: 0.73rem;
    padding: 0.14rem 0.48rem;
    border-radius: 6px;
    background: rgba(56, 189, 248, 0.14);
    color: #7dd3fc;
  }}
  .code-head .meta-tag.emerald {{
    background: rgba(52, 211, 153, 0.15);
    color: #6ee7b7;
  }}
  .code-head .meta-tag.amber {{
    background: rgba(251, 191, 36, 0.15);
    color: #fcd34d;
  }}
  pre.code-body {{
    margin: 0;
    padding: 0.95rem 1.05rem;
    overflow-x: auto;
    font-family: var(--font-mono);
    font-size: 0.77rem;
    line-height: 1.55;
    color: #e2e8f0;
    flex: 1;
  }}

  .tab-bar {{
    display: flex;
    gap: 0.4rem;
    background: #e2e8f0;
    padding: 0.3rem;
    border-radius: 9px;
    width: fit-content;
    margin-bottom: 0.75rem;
    flex-wrap: wrap;
  }}
  .tab-btn {{
    border: none;
    background: transparent;
    padding: 0.42rem 0.85rem;
    border-radius: 7px;
    font-family: var(--font-sans);
    font-size: 0.82rem;
    font-weight: 600;
    color: #475569;
    cursor: pointer;
  }}
  .tab-btn.active {{
    background: #ffffff;
    color: #0f172a;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
  }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}

  .hl-cmt   {{ color: #64748b; font-style: italic; }}
  .hl-kw    {{ color: #f472b6; font-weight: 600; }}
  .hl-def   {{ color: #34d399; font-weight: 700; }}
  .hl-entry {{ color: #fbbf24; font-weight: 700; }}
  .hl-brk   {{ color: #fb7185; font-weight: 700; }}
  .hl-prim  {{ color: #38bdf8; }}
  .hl-word  {{ color: #c4b5fd; }}
  .hl-num   {{ color: #fb923c; }}
  .hl-str   {{ color: #a7f3d0; }}

  .callout {{
    background: #f0f9ff;
    border-left: 4px solid var(--accent);
    padding: 0.95rem 1.2rem;
    border-radius: 0 10px 10px 0;
    margin: 1.15rem 0;
    font-size: 0.93rem;
  }}
  .callout.emerald {{
    background: #ecfdf5;
    border-left-color: var(--emerald);
  }}

  .phase-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 1.1rem;
    margin: 1.2rem 0;
  }}
  .phase-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.3rem;
  }}
  .phase-card .step-tag {{
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--accent);
    letter-spacing: 0.05em;
  }}
  .phase-card h4 {{
    margin: 0.3rem 0 0.55rem;
    font-size: 1.05rem;
  }}
  .phase-card p {{
    font-size: 0.88rem;
    color: var(--ink-muted);
    margin: 0;
  }}

  footer {{
    border-top: 1px solid var(--border);
    padding: 2rem 1.5rem;
    text-align: center;
    font-size: 0.84rem;
    color: var(--ink-subtle);
  }}
"""

SUITE_DEMOS_HTML, SUITE_DEMOS_JS = build_suite_demos(hl_lam)

CFD_HTML_PAGE = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Laminate Part II — 3D Hydrodynamics &amp; CFD Experiments (Layman&rsquo;s Guide, Speed &amp; Quality)</title>
<style>
{BASE_CSS}
{SHARED_SITE_BANNER_CSS}
{CFD_EXTRA_CSS}
</style>
</head>
<body>

{render_site_bar("cfd")}
{CFD_HERO_AND_INTRO_HTML}

  <!-- ===================================================================== -->
  <!-- SECTION 1: LIVE GPU KELVIN SHIP-WAKE & KOCHIN SPECTRUM VISUALIZATION  -->
  <!-- ===================================================================== -->
  <section id="wake-viz">
    <h2>3. Real Apple M1 Metal Output: 3D Hydrofoil-Craft Kelvin Wake &amp; Kochin Spectrum</h2>
    <p>
      To test Laminate against production numerical code, we benchmarked it head-to-head against the external <strong>Chine</strong>
      Swift, GCD, and <code class="inline">MLXFast.metalKernel</code> hydrodynamics codebase (measured on the same M1 machine; <code class="inline">Chine</code>
      itself is an external reference project not bundled in this repository, while <code class="inline">lam_kochin/chine_fixture.json</code> captures the shared
      3D craft fixture) cruising at <strong>V = 7.5 m/s</strong> (14.6 knots, length Froude number <em>Fr</em> = 0.847):
      <strong>256 curved 3D quadrilateral body panels</strong> (160 demihull panels with 10 stern-transom hollow panels +
      96 submerged cambered main &amp; aft lifting-hydrofoil panels = <strong>2,304 Gauss&ndash;Legendre 3D surface nodes</strong>)
      and <strong>32 trailing-edge horseshoe wake segments</strong>, integrated across <strong>1,024 wave modes</strong>
      and reconstructed over <strong>4,096 free-surface field points</strong>.
    </p>

    <div class="viz-grid">
      <div class="card">
        <div class="viz-header">
          <div class="viz-title">2D Kelvin Free-Surface Elevation &zeta;(x, y) &mdash; Computed by <code class="inline">@k5_kelvin_wake</code> (0.61 ms GPU)</div>
          <div class="viz-controls">
            <label><input type="checkbox" id="toggle-cusp" checked> &plusmn;19.47&deg; Kelvin Cusp Wedge</label>
            <label><input type="checkbox" id="toggle-hull" checked> Hull &amp; Hydrofoils</label>
          </div>
        </div>
        <canvas id="wake-canvas" class="physics-canvas" width="680" height="390"></canvas>
        <div class="viz-footer">
          <div class="colorbar">
            <span>&minus;20.5 mm</span>
            <span class="colorbar-grad"></span>
            <span>+36.5 mm</span>
          </div>
          <span id="wake-readout">Hover wake field to inspect (x, y, &zeta;)</span>
        </div>
      </div>

      <div class="card">
        <div class="viz-header">
          <div class="viz-title">Havelock Wave-Resistance Spectrum dR<sub>W</sub>/d&sigma; &mdash; <code class="inline">@k3_kochin_spectrum</code></div>
          <div class="viz-controls">
            <span>&int; dR<sub>W</sub> = <strong>40.1927 N</strong></span>
          </div>
        </div>
        <canvas id="spec-canvas" class="physics-canvas" width="500" height="390"></canvas>
        <div class="viz-footer">
          <span>1,024 wave modes (&sigma; &isin; [0.01, 18.01])</span>
          <span id="spec-readout">Transverse + diverging foil/hull interference</span>
        </div>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 4: HEAD-TO-HEAD PERFORMANCE & PARITY BENCHMARKS               -->
  <!-- ===================================================================== -->
  <section id="benchmarks">
    <h2>4. Head-to-Head Benchmark: <code class="inline">Chine</code> (Swift / GCD / MLX-Metal) vs. <code class="inline">Laminate</code></h2>
    <p>
      In <code class="inline">Chine</code>, accelerating body panels on Metal required maintaining two separate implementations
      of the physics: 608 lines of 64-bit Swift/GCD in <code class="inline">Kochin.swift</code> plus 230 lines of MLX host tensor
      packing and an embedded Metal C++ kernel string in <code class="inline">MetalPanelKernels.swift</code>. In
      <code class="inline">Laminate</code>, a <strong>single 51-line (1,029-token) <code class="inline">.lam</code> file</strong> compiles to both C99
      and Apple Metal. For complete fairness on GPU dispatch overhead, we report <strong>both</strong> Laminate&rsquo;s unbatched synchronous
      host-to-GPU round-trip time (<code class="inline">[cb commit]; [cb waitUntilCompleted];</code> + buffer readback inside the loop,
      matching MLX&rsquo;s synchronous <code class="inline">eval(outs)</code>) and pipelined command-buffer GPU kernel time on the same
      <strong>Apple M1</strong>.
    </p>

    <div class="card">
      <div class="viz-title" style="margin-bottom:0.35rem;">End-to-End Pipeline Wall Time (<code class="inline">k1</code> Quadrature + <code class="inline">k3</code> 1,024-Mode Spectrum + <code class="inline">k5</code> 4,096-Point Kelvin Wake)</div>
      <div style="font-size:0.8rem; color:var(--ink-subtle); margin-bottom:0.9rem;">Lower is better (milliseconds per full hydrofoil-craft evaluation on Apple M1)</div>
      <div class="bar-group">
        <div class="bar-row">
          <div class="bar-label">Chine 8-Core GCD CPU (f64)</div>
          <div class="bar-track"><div class="bar-fill chine-cpu" style="width:100%;"></div></div>
          <div class="bar-val">24.96 ms</div>
        </div>
        <div class="bar-row">
          <div class="bar-label">Chine MLX-Metal Hybrid + GCD</div>
          <div class="bar-track"><div class="bar-fill chine-mlx" style="width:75.9%;"></div></div>
          <div class="bar-val">18.95 ms</div>
        </div>
        <div class="bar-row">
          <div class="bar-label">Laminate Metal GPU (Sync Round-Trip)</div>
          <div class="bar-track"><div class="bar-fill lam-sync" style="width:9.0%;"></div></div>
          <div class="bar-val">2.25 ms</div>
        </div>
        <div class="bar-row">
          <div class="bar-label">Laminate Metal GPU (Pipelined Kernel)</div>
          <div class="bar-track"><div class="bar-fill lam-gpu" style="width:7.2%;"></div></div>
          <div class="bar-val">1.80 ms</div>
        </div>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Workload (256 Panels, 32 Wakes, 1,024 Modes, 4,096 Pts)</th>
            <th class="num">Chine 8-Core GCD<br>(Swift -O, f64)</th>
            <th class="num">Chine MLX-Metal<br>(GPU + GCD)</th>
            <th class="num">Laminate 1-Core C99<br>(clang -O3, f32)</th>
            <th class="num">Laminate Metal Sync<br>(commit + wait)</th>
            <th class="num">Laminate Metal GPU<br>(Kernel Time)</th>
            <th class="num">Laminate Speedup<br>vs. Best Chine</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>k1: 3D Quad 3&times;3 GL Quadrature</strong><br><span style="font-size:0.78rem;color:var(--ink-subtle);">256 curved panels &rarr; 2,304 surface nodes &amp; Jacobians</span></td>
            <td class="num">0.0927 ms<br><span style="font-size:0.75rem;color:var(--ink-subtle);">1-core Swift</span></td>
            <td class="num">&mdash;<br><span style="font-size:0.75rem;color:var(--ink-subtle);">CPU in Chine</span></td>
            <td class="num"><strong>0.0079 ms</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">32.2M panels/s</span></td>
            <td class="num">0.160 ms</td>
            <td class="num"><strong>0.0053 ms</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">48.4M panels/s</span></td>
            <td class="num"><span class="badge badge-fast">11.7&times; (1-core C99)</span><br><span class="badge badge-blue">17.5&times; (GPU)</span></td>
          </tr>
          <tr>
            <td><strong>k3: 3D Body + Lifting-Wake Kochin Spectrum</strong><br><span style="font-size:0.78rem;color:var(--ink-subtle);">2,304 GL nodes + 32 wakes &times; 1,024 wave modes</span></td>
            <td class="num">9.653 ms<br><span style="font-size:0.75rem;color:var(--ink-subtle);">106k modes/s</span></td>
            <td class="num">3.640 ms<br><span style="font-size:0.75rem;color:var(--ink-subtle);">281k modes/s</span></td>
            <td class="num">33.876 ms<br><span style="font-size:0.75rem;color:var(--ink-subtle);">1 CPU core</span></td>
            <td class="num"><strong>1.345 ms</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">761k modes/s</span></td>
            <td class="num"><strong>1.181 ms</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">867k modes/s</span></td>
            <td class="num"><span class="badge badge-fast">3.08&times; vs. MLX</span><br><span class="badge badge-blue">8.17&times; vs. CPU</span></td>
          </tr>
          <tr>
            <td><strong>k5: 2D Kelvin Ship-Wake Elevation Field</strong><br><span style="font-size:0.78rem;color:var(--ink-subtle);">1,024 modes &times; 4,096 pts = 4.19M wave phasors</span></td>
            <td class="num">15.309 ms<br><span style="font-size:0.75rem;color:var(--ink-subtle);">274M phasors/s</span></td>
            <td class="num">&mdash;<br><span style="font-size:0.75rem;color:var(--ink-subtle);">CPU in Chine</span></td>
            <td class="num">69.405 ms<br><span style="font-size:0.75rem;color:var(--ink-subtle);">1 CPU core</span></td>
            <td class="num"><strong>0.900 ms</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">4.66B phasors/s</span></td>
            <td class="num"><strong>0.609 ms</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">6.89B phasors/s</span></td>
            <td class="num"><span class="badge badge-fast">17.0&times; (sync)</span><br><span class="badge badge-blue">25.2&times; (GPU)</span></td>
          </tr>
          <tr class="highlight-row">
            <td><strong>End-to-End Total (k1 + k3 + k5)</strong></td>
            <td class="num">24.963 ms</td>
            <td class="num">18.949 ms</td>
            <td class="num">103.289 ms</td>
            <td class="num">2.253 ms</td>
            <td class="num">1.795 ms</td>
            <td class="num"><span class="badge badge-fast">8.4&times; &ndash; 10.6&times;</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="callout emerald">
      <strong>32-Bit GPU Numerical Accuracy:</strong> Across all 1,024 complex wave modes and 4,096 free-surface elevation points,
      Laminate&rsquo;s compiled Metal shaders agree with the 64-bit reference oracle to <strong>1.18&times;10<sup>&minus;6</sup></strong>
      relative spectrum error, <strong>4.89&times;10<sup>&minus;9</sup> m</strong> RMS free-surface elevation error, and
      <strong>40.192662 N vs. 40.192648 N</strong> Havelock wave-making resistance against external <code class="inline">Chine</code> <code class="inline">f64</code>
      (<strong>3.49&times;10<sup>&minus;7</sup></strong> relative difference; standalone Python <code class="inline">f64</code> in <code class="inline">lam_ad</code> gives 40.192671 N,
      6.38&times;10<sup>&minus;7</sup> vs. <code class="inline">@ad1</code>&rsquo;s 40.192645 N).
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 5: SIDE-BY-SIDE SOURCE CODE EXAMPLES & COMPILED SHADERS       -->
  <!-- ===================================================================== -->
  <section id="code-examples">
    <h2>5. Side-by-Side Source Code &amp; Compiled Shaders</h2>

    <h3>Example A &mdash; 3D Curved Quad 3&times;3 Gauss&ndash;Legendre Quadrature (<code class="inline">k1</code>: 11.7&times; Single-Core Speedup)</h3>
    <p>
      Laminate&rsquo;s single-core C99 code evaluates 256 curved 3D quadrilateral panels in <strong>7.9 &mu;s</strong> compared to
      Chine&rsquo;s <strong>92.7 &mu;s</strong> in optimized Swift (<code class="inline">-O</code>) for two reasons: first,
      <code class="inline">SymVal</code> SROA eliminates heap-allocated nested <code class="inline">[[Vec3]]</code> arrays; second,
      instead of evaluating four bilinear shape functions <code class="inline">n0..n3</code> and eight tangent derivatives at every
      Gauss point (12 vector scales + 9 vector adds per point), the Laminate formulation transforms the 4 quad corners once into a
      <strong>2D Walsh&ndash;Hadamard bilinear basis</strong> (<code class="inline">v3_sum_diff</code> + <code class="inline">pair_map</code>),
      reducing each of the 9 Gauss points to four register fused multiply-adds (<code class="inline">v3_fma2</code>).
    </p>
    <div class="code-compare">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">Chine &middot; Swift (Kochin.swift)</span>
          <span class="meta-tag amber">55 lines &middot; 92.7 &mu;s (CPU)</span>
        </div>
        <pre class="code-body">{hl_c_like(EX1_CHINE_K1, SWIFT_KW, SWIFT_TYPES)}</pre>
      </div>
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">Archived Laminate v1 &middot; Concatenative SOACs (see v2 source in &sect;6)</span>
          <span class="meta-tag emerald">2D Walsh&ndash;Hadamard basis &middot; 7.9 &mu;s C99 / 5.3 &mu;s Metal</span>
        </div>
        <pre class="code-body">{hl_lam(EX1_LAM_K1)}</pre>
      </div>
    </div>

    <h3>Example B &mdash; Transom Hollow &amp; Removable-Singularity 3D Wake-Segment Transform (<code class="inline">k2</code>)</h3>
    <p>
      A lifting hydrofoil&rsquo;s trailing-edge wake sheet contributes a singular Fourier&ndash;Laplace segment integral
      <code class="inline">(exp(w_B) - exp(w_A)) / (w_B - w_A)</code> that switches smoothly to a midpoint Taylor expansion
      when <code class="inline">|w_B - w_A|&sup2; &lt; 10&#8315;&#8308;</code>, evaluated at both starboard/port conjugate wave angles
      (<code class="inline">sign = +1</code> and <code class="inline">sign = &minus;1</code>). Where Swift calls
      <code class="inline">segmentPhaseTransform</code> twice with named scalar coordinates, Laminate lifts complex arithmetic onto
      unboxed register pairs (<code class="inline">cis</code>, <code class="inline">c_exp</code>, <code class="inline">c_mul</code>)
      and maps simultaneously across <code class="inline">1.0 -1.0 pair</code> via <code class="inline">pair_with</code>.
    </p>
    <div class="code-compare">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">Chine &middot; Swift (Kochin.swift)</span>
          <span class="meta-tag amber">43 lines &middot; Imperative branches</span>
        </div>
        <pre class="code-body">{hl_c_like(EX2_CHINE_K2, SWIFT_KW, SWIFT_TYPES)}</pre>
      </div>
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">Archived Laminate v1 &middot; Point-Free Complex Pairs (see v2 source in &sect;6)</span>
          <span class="meta-tag emerald">Branchless tuple select &middot; Simultaneous &plusmn;sign</span>
        </div>
        <pre class="code-body">{hl_lam(EX2_LAM_K2)}</pre>
      </div>
    </div>

    <h3>Example C &mdash; 3D Body + Lifting-Wake Kochin Spectrum (<code class="inline">k3</code>: 3.08&times; Faster Than Chine MLX-Metal)</h3>
    <p>
      In <code class="inline">Chine</code>, <code class="inline">kochinSpectrumHybrid</code> only ported body panels to an
      <code class="inline">MLXFast.metalKernel</code> string, allocating 5 <code class="inline">MLXArray</code> tensors per call,
      copying 4 output arrays back to Swift, and falling back to CPU <code class="inline">DispatchQueue.concurrentPerform</code>
      for the 32 lifting-foil wake segments (<strong>3.64 ms</strong>). In <code class="inline">Laminate</code>,
      <code class="inline">@k3_kochin_spectrum</code> compiles <em>both</em> the 2,304 body-panel GL nodes and all 32 lifting wakes
      into a <strong>zero-allocation {len(k3_metal_lines):,}-line Apple Metal compute shader</strong> running in <strong>1.18 ms</strong>.
    </p>

    <div class="tab-bar" data-tab-group="k3">
      <button class="tab-btn active" onclick="switchTab('k3', 'compare', this)">Side-by-Side: Chine MLX vs. Laminate v1 (Archived)</button>
      <button class="tab-btn" onclick="switchTab('k3', 'metal', this)">Compiled Metal Shader: generated_k3_kochin.metal ({len(k3_metal_lines):,} lines)</button>
    </div>

    <div class="tab-panel active" data-tab-panel="k3:compare">
      <div class="code-compare">
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Chine &middot; Swift + Embedded MSL (MetalPanelKernels.swift)</span>
            <span class="meta-tag amber">230 lines &middot; 3.64 ms (GPU panels + CPU wakes)</span>
          </div>
          <pre class="code-body">{hl_c_like(EX3_CHINE_K3, SWIFT_KW, SWIFT_TYPES)}</pre>
        </div>
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Archived Laminate v1 &middot; Unified Body + Wake Source (see v2 in &sect;6)</span>
            <span class="meta-tag emerald">Single fused kernel &middot; 1.18 ms Metal GPU</span>
          </div>
          <pre class="code-body">{hl_lam(EX3_LAM_K3)}</pre>
        </div>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="k3:metal">
      <div class="code-pane" style="margin-bottom:1.75rem;">
        <div class="code-head">
          <span class="lang-tag">Compiled Apple Metal Shader (Current Source) &middot; lam_kochin/generated_k3_kochin.metal ({len(k3_metal_lines):,} lines, Excerpt)</span>
          <span class="meta-tag">0 heap/stack arrays &middot; Pure SSA registers &middot; 1,024 GPU threads</span>
        </div>
        <pre class="code-body">{hl_c_like(EX3_METAL_K3, METAL_KW, METAL_FN)}</pre>
      </div>
    </div>

    <h3>Example D &mdash; 2D Kelvin Ship-Wake Field &amp; Target-Aware Pull-Array Fusion (<code class="inline">k5</code>: 25.2&times; Faster)</h3>
    <p>
      In <code class="inline">@k5_kelvin_wake</code>, the program zips <code class="inline">spectrum</code> and
      <code class="inline">sigma_weights</code> through <code class="inline">wave_disp</code> and <code class="inline">sym_fold</code>
      before mapping across the 4,096 <code class="inline">xy_points</code>. When compiling to <strong>C99 (<code class="inline">TargetC</code>)</strong>,
      Laminate materializes that 1,024-mode table once in L1 cache outside the 4,096-point loop (hoisting 1,024 <code class="inline">sqrt</code>/<code class="inline">exp</code>
      calls). When compiling to <strong>Apple Metal (<code class="inline">TargetMetal</code>)</strong>, materializing 6,144 floats inside
      every GPU thread would spill 24 KB/thread to DRAM (3.42 ms); Laminate&rsquo;s target-aware pull-array rule keeps curried arrays
      <code class="inline">&gt; 64</code> floats lazy on GPU, streaming mode dispersion directly inside the per-point register reduction loop
      and cutting GPU execution to <strong>0.609 ms</strong> (<strong>6.89 billion complex wave-phasors/sec</strong>).
    </p>

    <div class="tab-bar" data-tab-group="k5">
      <button class="tab-btn active" onclick="switchTab('k5', 'compare', this)">Side-by-Side: Chine GCD vs. Laminate v1 (Archived)</button>
      <button class="tab-btn" onclick="switchTab('k5', 'metal', this)">Compiled Metal Shader: generated_k5_kelvin.metal ({len(k5_metal_lines):,} lines)</button>
      <button class="tab-btn" onclick="switchTab('k5', 'hydro', this)">Bonus: Zero-Copy Views in 2-DOF Hydrostatics (Archived v1)</button>
    </div>

    <div class="tab-panel active" data-tab-panel="k5:compare">
      <div class="code-compare">
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Chine &middot; 8-Core GCD CPU (Kochin.swift)</span>
            <span class="meta-tag amber">15.31 ms &middot; 268k field pts/sec</span>
          </div>
          <pre class="code-body">{hl_c_like(EX4_CHINE_K5, SWIFT_KW, SWIFT_TYPES)}</pre>
        </div>
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Archived Laminate v1 &middot; Pull-Array GPU Kernel (see v2 in &sect;6)</span>
            <span class="meta-tag emerald">0.61 ms Metal GPU &middot; 6.89B phasors/sec</span>
          </div>
          <pre class="code-body">{hl_lam(EX4_LAM_K5)}</pre>
        </div>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="k5:metal">
      <div class="code-pane" style="margin-bottom:1.75rem;">
        <div class="code-head">
          <span class="lang-tag">Compiled Apple Metal Shader (Current Source) &middot; lam_kochin/generated_k5_kelvin.metal ({len(k5_metal_lines):,} lines, Excerpt)</span>
          <span class="meta-tag">Zero per-thread array spills &middot; 5.6&times; faster than materialized local array</span>
        </div>
        <pre class="code-body">{hl_c_like(EX4_METAL_K5, METAL_KW, METAL_FN)}</pre>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="k5:hydro">
      <div class="code-pane" style="margin-bottom:1.75rem;">
        <div class="code-head">
          <span class="lang-tag">Archived Laminate v1 2-DOF Hydrostatics (see current Laminate v2 source in &sect;13)</span>
          <span class="meta-tag emerald">Zero-copy cyclic views &middot; 3.28M 2-DOF equilibrium solves/sec on Apple M1</span>
        </div>
        <pre class="code-body">{hl_lam(EX0_LAM_HYDRO)}</pre>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 6: COMPLETE KOCHIN SOURCE (LAMINATE V2)                       -->
  <!-- ===================================================================== -->
  <section id="full-source">
    <h2>6. Complete <code class="inline">lam_kochin</code> Hydrodynamics Engine (Laminate v2)</h2>
    <p>
      Below is the current Laminate v2 source (<code class="inline">lam_kochin/kochin.lay</code> +
      <code class="inline">lam_kochin/kochin_core.lam</code>) implementing all five 3D hydrodynamics kernels
      (<code class="inline">k1_quad_gauss9</code>, <code class="inline">k2_hollow_and_segment</code>,
      <code class="inline">k3_kochin_spectrum</code>, <code class="inline">k4_wave_resistance</code>, and
      <code class="inline">k5_kelvin_wake</code>).
    </p>
    <div class="code-pane">
      <div class="code-head">
        <span class="lang-tag">lam_kochin/kochin.lay + kochin_core.lam &mdash; Current Laminate v2 Source ({n_kochin_kernels} Kernels)</span>
        <span class="meta-tag emerald">{len(kochin_lam_src.splitlines())} Lines &middot; Compiles to C99 &amp; Apple Metal</span>
      </div>
      <pre class="code-body">{hl_lam(kochin_lam_src)}</pre>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 7: REVERSE-MODE DIFFERENTIABLE LAMINATE & 3D HULL OPTIMIZATION    -->
  <!-- ===================================================================== -->
  <section id="adjoint-opt">
    <h2>7. Algebraic Reverse-Mode Differentiation (<code class="inline">./lam grad</code>) &amp; 3D Wave-Cancellation Hull Optimization</h2>
    <p>
      Because concatenative programs have no named variables or mutable aliasing, across Laminate&rsquo;s <strong>static-control
      differentiable subset</strong>, <strong>Reverse-Mode Automatic Differentiation
      acts as a word-by-word algebraic involution</strong>: composition reverses <code class="inline">(f g)&dagger; = g&dagger; f&dagger;</code>,
      fan-out becomes addition <code class="inline">^&dagger; = +</code>, addition becomes
      fan-out <code class="inline">+&dagger; = ^</code>, discarding becomes zero
      <code class="inline">_&dagger; = 0</code>, <code class="inline">~&dagger; = ~</code>,
      <code class="inline">,&dagger; = .</code>,
      <code class="inline">([Q] &#92;)&dagger; = [Q&dagger;] &#92;</code>, and
      <code class="inline">shift3d(d)&dagger; = shift3d(&minus;d)</code>. <code class="inline">./lam grad</code>
      (<code class="inline">pkg/lam/grad.go</code>) defunctionalizes higher-order quotations and differentiates
      <code class="inline">.lam</code> programs <em>into pure <code class="inline">.lam</code> programs</em> with unboxed
      register-tuple tapes (<code class="inline">SROA</code>)&mdash;<strong>zero lines of hand-written derivative code</strong>.
    </p>
    <div class="callout emerald">
      <strong>Zero-Atomic GPU Mesh Gradients via Unboxed Register-Tuple Tapes:</strong>
      Differentiating the full 3D curved-quad Gauss&ndash;Legendre quadrature, cross-product normal/area source/doublet
      projection, 1,024-mode Kochin spectrum, and Havelock wave-drag integral yields a 3-pass Metal GPU adjoint pipeline:
      Pass 0 prepares 256 panels (<code class="inline">0.008 ms</code>), Pass 1 evaluates mode cotangents across 1,024 wave threads
      (<code class="inline">1.04 ms</code>), and Pass 2 streams all 1,024 mode cotangents inside 256 per-panel GPU threads with a
      register-resident 41-float accumulator (<code class="inline">9.05 ms</code>, <strong>zero global memory atomics</strong>)&mdash;returning
      all <strong>3,072 exact 3D vertex partials in 10.10 ms</strong>.
    </div>

    <div class="card" style="margin-bottom:1.25rem; overflow-x:auto;">
      <div class="viz-title" style="margin-bottom:0.35rem;">Head-to-Head 3D Mesh Gradient Benchmark: External <code class="inline">Chine</code> Forward-Mode <code class="inline">Dual3</code> vs. <code class="inline">Laminate</code> Reverse-Mode Metal GPU (256 Curved Panels = 3,072 3D Vertex Coordinates, ~1,024 Modes)</div>
      <div style="font-size:0.8rem; color:var(--ink-subtle); margin-bottom:0.65rem;">Note: The 763&times;&ndash;1,512&times; full-mesh speedup combines the <strong>O(1) vs. O(N<sub>DOF</sub>) algorithmic advantage</strong> of 1 reverse-mode pass over 1,024 3-lane forward-mode <code class="inline">Dual3</code> passes (73.3&times;&ndash;145.1&times; even on 1-core C99 at 105.29 ms) with a <strong>10.4&times; M1 Metal GPU speedup</strong> (10.104 ms).</div>
      <table class="bench-table">
        <thead>
          <tr>
            <th>Gradient Workload / Metric</th>
            <th>External Chine <code class="inline">KochinAD.swift</code> (<code class="inline">Dual3</code>)</th>
            <th>Laminate <code class="inline">kochin_ad.lam</code> (Reverse AD)</th>
            <th>Speedup / Advantage</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Hand-Written AD Source Code</strong></td>
            <td>2,144 SLOC (<code class="inline">KochinAD</code> + <code class="inline">ADPrimitives</code>)</td>
            <td><strong>0 SLOC</strong> (<code class="inline">./lam grad</code> auto-synthesized)</td>
            <td><span class="badge-win">Zero manual AD</span></td>
          </tr>
          <tr>
            <td><strong>Combined Primal + AD Source</strong></td>
            <td>2,913 SLOC (~24,000 tokens)</td>
            <td><strong>155 SLOC (2,986 tokens)</strong> (auto-generated <code class="inline">.lam</code>)</td>
            <td><span class="badge-win">~8.0&times; fewer tokens</span></td>
          </tr>
          <tr>
            <td><strong>3 Global Shape DOFs</strong> (1 <code class="inline">Dual3</code> pass, 8-core GCD)</td>
            <td>14.919 ms (1-core: 62.70 ms)</td>
            <td><strong>10.104 ms</strong> (returns all 3,072 DOFs!)</td>
            <td><span class="badge-win">1.48&times; faster</span></td>
          </tr>
          <tr>
            <td><strong>66 Global Hull+Foil Shape DOFs</strong> (22 <code class="inline">Dual3</code> passes, 8c)</td>
            <td>328.227 ms (1-core: 1,379.4 ms)</td>
            <td><strong>10.104 ms</strong> (Apple M1 Metal GPU)</td>
            <td><span class="badge-win">32.5&times; faster</span></td>
          </tr>
          <tr>
            <td><strong>All 3,072 3D Vertex Partials</strong> (8-core sparse <code class="inline">panelIsMoving</code>)</td>
            <td>7,712.9 ms (1,024 <code class="inline">Dual3</code> passes)</td>
            <td><strong>10.104 ms GPU</strong> (1-core C99: 105.29 ms, 10.4&times;)</td>
            <td><span class="badge-win">763&times; combined (73.3&times; 1c C99)</span></td>
          </tr>
          <tr>
            <td><strong>All 3,072 3D Vertex Partials</strong> (8-core dense tangent basis)</td>
            <td>15,277.5 ms (1,024 <code class="inline">Dual3</code> passes)</td>
            <td><strong>10.104 ms GPU</strong> (FD64 err on 9 samples: 2.55&times;10<sup>&minus;7</sup>; C/GPU all 3,072: 9.54&times;10<sup>&minus;7</sup>)</td>
            <td><span class="badge-win">1,512&times; combined (145&times; 1c C99)</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="viz-grid">
      <div class="card">
        <div class="viz-header">
          <div class="viz-title">Wave-Cancellation Kelvin Wake Comparison &mdash; Baseline (40.19 N) vs. Optimized (28.80 N)</div>
          <div class="viz-controls">
            <select id="ad-wake-mode" style="font-size:0.8rem; padding:0.2rem 0.45rem; border-radius:6px; border:1px solid #cbd5e1;">
              <option value="opt" selected>Optimized Craft Wake (28.80 N, &minus;28.35%)</option>
              <option value="init">Baseline Craft Wake (40.19 N)</option>
              <option value="diff">Wave Cancellation &Delta;&zeta; = &zeta;_opt &minus; &zeta;_base</option>
            </select>
          </div>
        </div>
        <canvas id="ad-wake-canvas" class="physics-canvas" width="680" height="360"></canvas>
        <div class="viz-footer">
          <span>Cyan dashed: baseline WL &middot; Emerald solid: wave-cancelled WL</span>
          <span id="ad-wake-readout">Hover wake to compare &zeta;_base vs. &zeta;_opt</span>
        </div>
      </div>

      <div class="card">
        <div class="viz-header">
          <div class="viz-title">Constant-Volume Adjoint L-BFGS (&nabla; &equiv; 1.777506 m&sup3;) &amp; Hull Beam y(x)</div>
          <div class="viz-controls">
            <span><strong>&minus;28.35% R<sub>W</sub></strong> &middot; |&Delta;&nabla;| = 6.7&times;10<sup>&minus;16</sup> m&sup3;</span>
          </div>
        </div>
        <canvas id="ad-opt-canvas" class="physics-canvas" width="500" height="360"></canvas>
        <div class="viz-footer">
          <span>Top: R<sub>W</sub> L-BFGS descent (40 shape modes)</span>
          <span>Bottom: Waterline &amp; bow-cheek beam y(x)</span>
        </div>
      </div>
    </div>

    <div class="tab-bar" data-tab-group="ad" style="margin-top:1.25rem;">
      <button class="tab-btn active" onclick="switchTab('ad', 'compare', this)">Chine Forward Dual3 vs. Laminate v1 Auto-Adjoint (Archived)</button>
      <button class="tab-btn" onclick="switchTab('ad', 'metal', this)">Compiled Metal Shader: generated_ad2_vertex_grad.metal ({len(ad2_metal_lines):,} lines)</button>
      <button class="tab-btn" onclick="switchTab('ad', 'full', this)">Current kochin_ad.lam ({len(kochin_ad_src.splitlines())} Lines, Laminate v2)</button>
    </div>

    <div class="tab-panel active" data-tab-panel="ad:compare">
      <div class="code-compare">
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Chine &middot; Hand-Written Generic Forward AD (KochinAD.swift)</span>
            <span class="meta-tag amber">2,144 AD SLOC &middot; 7.71s&ndash;15.28s for 3,072 partials</span>
          </div>
          <pre class="code-body">{hl_c_like(EX5_CHINE_AD, SWIFT_KW, SWIFT_TYPES)}</pre>
        </div>
        <div class="code-pane">
          <div class="code-head">
            <span class="lang-tag">Archived Laminate v1 &middot; Source-to-Source Reverse AD (./lam grad)</span>
            <span class="meta-tag emerald">0 manual AD lines &middot; 10.10 ms GPU for all 3,072 partials</span>
          </div>
          <pre class="code-body">{hl_lam(EX5_LAM_AD)}</pre>
        </div>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="ad:metal">
      <div class="code-pane" style="margin-bottom:1.5rem;">
        <div class="code-head">
          <span class="lang-tag">Compiled Apple Metal Shader (Current Source) &middot; lam_ad/generated_ad2_vertex_grad.metal ({len(ad2_metal_lines):,} lines, Excerpt)</span>
          <span class="meta-tag">256 GPU threads &middot; Zero global atomics &middot; Register-resident cotangent accumulator</span>
        </div>
        <pre class="code-body">{hl_c_like(EX5_METAL_AD2, METAL_KW, METAL_FN)}</pre>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="ad:full">
      <div class="code-pane" style="margin-bottom:1.5rem;">
        <div class="code-head">
          <span class="lang-tag">lam_ad/kochin_ad.lam &mdash; Complete Primal + Auto-Differentiated Adjoint Corpus</span>
          <span class="meta-tag emerald">155 SLOC &middot; 2,986 Tokens &middot; 2.55&times;10&#8315;&#8311; vs. f64 FD (9 samples) &middot; 9.54&times;10&#8315;&#8311; C/GPU (all 3,072)</span>
        </div>
        <pre class="code-body" style="max-height:440px; overflow-y:auto;">{hl_lam(kochin_ad_src)}</pre>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 8: 3D GPU LBM D3Q19 + SPALART-ALLMARAS URANS (Re = 10^6)      -->
  <!-- ===================================================================== -->
  <section id="urans-3d">
    <h2>8. 3D GPU Lattice&ndash;Boltzmann D3Q19 + Spalart&ndash;Allmaras Unsteady RANS (<em>Re</em> = 10<sup>6</sup>, 321.7 MLUPS in 63 SLOC / 1,448 Tokens)</h2>
    <p>
      To scale Laminate from boundary-integral potential flow into <strong>3D viscous turbulent CFD</strong>, we added one
      stencil primitive&mdash;<code class="inline">shift3d</code> (a zero-copy 3D cyclic pull-array view with lazy single-component
      immutable buffer loads)&mdash;plus a device-resident <code class="inline">MTLBuffer</code> ping-pong time-stepper
      (<code class="inline">sim_metal</code>), and wrote a complete <strong>3D Regularized D3Q19 Lattice&ndash;Boltzmann +
      Spalart&ndash;Allmaras One-Equation Eddy-Viscosity Unsteady RANS</strong> solver (<code class="inline">lam_urans/urans.lam</code>).
    </p>
    <p>
      Grouping opposite D3Q19 lattice velocities into pairs <code class="inline">(f_plus, f_minus)</code> inside a nested
      compile-time register tuple <code class="inline">(f0, (Axis6, Edge12))</code> lets <strong>3D kinetic streaming, solid-wall
      no-slip bounce-back, 2nd-order Hermite ghost-mode regularization (<code class="inline">&Pi;<sup>neq</sup></code>), and 3D
      6-neighbor Spalart&ndash;Allmaras upwind/diffusion PDE stencils all share the exact same 3-tuple combinators</strong>
      (<code class="inline">tuple3_map</code>, <code class="inline">tuple3_zip</code>, <code class="inline">split_mass_mom3</code>).
      The entire 3D turbulent CFD solver fits in <strong>63 non-blank lines (1,448 syntactic tokens)</strong> and sustains <strong>321.71 MLUPS</strong>
      (<strong>54.05 GB/s = 79.2% of the Apple M1&rsquo;s 68.25 GB/s DRAM bandwidth</strong>) across a
      <strong>96 &times; 48 &times; 48 = 221,184-cell</strong> (4.42M DOFs/step) 3D pitched NACA-4415 cambered hydrofoil
      (&alpha; = 14&deg;) + vertical surface-piercing NACA-0012 T-strut at <strong><em>Re</em> = 1.0 &times; 10<sup>6</sup></strong>.
    </p>

    <div class="card" style="margin-bottom:1.25rem; overflow-x:auto;">
      <div class="viz-title" style="margin-bottom:0.65rem;">Apple M1 3D D3Q19 + Spalart&ndash;Allmaras URANS Throughput &amp; Conservation (96&times;48&times;48 = 221,184 Cells, 4,423,680 DOFs/Step, <em>Re</em> = 10<sup>6</sup>)</div>
      <table class="bench-table">
        <thead>
          <tr>
            <th>Backend / Verification Metric</th>
            <th>Latency / Step</th>
            <th>Throughput (MLUPS)</th>
            <th>Sustained DRAM BW / Accuracy</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Laminate Single-Core C99 (<code class="inline">clang -O3</code>)</strong></td>
            <td>11.4254 ms</td>
            <td>19.36 MLUPS</td>
            <td>3.25 GB/s (1.00&times; baseline)</td>
          </tr>
          <tr>
            <td><strong>Laminate Apple M1 Metal GPU (<code class="inline">sim_metal</code>, 1,800 steps in 1.24 s)</strong></td>
            <td><strong>0.6875 ms</strong></td>
            <td><strong>321.71 MLUPS</strong></td>
            <td><span class="badge-win">54.05 GB/s (79.2% M1 roofline &middot; 16.62&times; CPU)</span></td>
          </tr>
          <tr>
            <td><strong>25-Step C99 vs. Metal GPU Trajectory Parity (4.42M floats)</strong></td>
            <td colspan="2">Max |f<sub>C99</sub> &minus; f<sub>Metal</sub>| = <strong>4.172 &times; 10<sup>&minus;7</sup></strong></td>
            <td><span class="badge-win">Mass drift &lt; 0.030% &middot; Peak &nu;<sub>t</sub>/&nu;<sub>0</sub> = 7,993&times;</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="viz-grid">
      <div class="card">
        <div class="viz-header">
          <div class="viz-title">Mid-Semispan Plane (x&ndash;z, y=17) &mdash; Stalled &alpha;=14&deg; NACA-4415 Hydrofoil at t=1,800</div>
          <div class="viz-controls">
            <select id="urans-field-mode" style="font-size:0.8rem; padding:0.2rem 0.45rem; border-radius:6px; border:1px solid #cbd5e1;">
              <option value="speed" selected>Velocity Magnitude |u| / U&infin;</option>
              <option value="eddy">SA Turbulent Eddy Viscosity log10(1 + &nu;_t / &nu;_0)</option>
              <option value="vort">Vorticity &omega; &middot; (C / U&infin;)</option>
            </select>
          </div>
        </div>
        <canvas id="urans-mid-canvas" class="physics-canvas" width="680" height="360"></canvas>
        <div class="viz-footer">
          <span>Suction-side acceleration, separated shear layer &amp; turbulent wake</span>
          <span id="urans-mid-readout">Hover x&ndash;z slice to inspect flow</span>
        </div>
      </div>

      <div class="card">
        <div class="viz-header">
          <div class="viz-title">Downstream Cross-Wake Plane (y&ndash;z, x=50) &mdash; Twin Wingtip Vortices + T-Strut</div>
          <div class="viz-controls">
            <span>0.5C aft of TE &middot; 3D Tip Rollup</span>
          </div>
        </div>
        <canvas id="urans-wake-canvas" class="physics-canvas" width="500" height="360"></canvas>
        <div class="viz-footer">
          <span>Dashed outline: projected foil + vertical T-strut</span>
          <span id="urans-wake-readout">Hover y&ndash;z wake plane</span>
        </div>
      </div>
    </div>

    <div class="tab-bar" data-tab-group="urans" style="margin-top:1.25rem;">
      <button class="tab-btn active" onclick="switchTab('urans', 'lam', this)">Current urans.lam ({len(urans_lam_src.splitlines())} Lines, Laminate v2)</button>
      <button class="tab-btn" onclick="switchTab('urans', 'metal', this)">Compiled Metal Shader: generated_u4_urans.metal ({len(u4_metal_lines):,} lines)</button>
    </div>

    <div class="tab-panel active" data-tab-panel="urans:lam">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">lam_urans/urans.lam &mdash; Current Laminate v2 3D D3Q19 Regularized LBM + Spalart&ndash;Allmaras URANS</span>
          <span class="meta-tag emerald">{len(urans_lam_src.splitlines())} Lines &middot; 79.2% M1 DRAM Bandwidth</span>
        </div>
        <pre class="code-body">{hl_lam(urans_lam_src)}</pre>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="urans:metal">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">Compiled Apple Metal Shader (Current Source) &middot; lam_urans/generated_u4_urans.metal ({len(u4_metal_lines):,} lines, Excerpt)</span>
          <span class="meta-tag">221,184 GPU threads &middot; Single-component immutable shift3d loads &middot; 321.71 MLUPS</span>
        </div>
        <pre class="code-body">{hl_c_like(EX6_METAL_U4, METAL_KW, METAL_FN)}</pre>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 9: 3D TWO-PHASE FREE-SURFACE INTERFOAM (833:1 VOF + P_RGH)    -->
  <!-- ===================================================================== -->
  <section id="interfoam-3d">
    <h2>9. 3D Two-Phase Free-Surface <code class="inline">interFoam</code> (833:1 Air&ndash;Water MULES VOF + Balanced-Force <code class="inline">p_rgh</code> + SA-URANS in 89 SLOC / 2,501 Tokens)</h2>
    <p>
      Sustaining an <strong>833:1 water-to-air density jump</strong> (&rho;<sub>w</sub> = 1,000 kg/m&sup3;, &rho;<sub>a</sub> = 1.2 kg/m&sup3;)
      across a violently overturning gravitational free surface requires OpenFOAM&rsquo;s finite-volume
      <strong><code class="inline">interFoam</code></strong> architecture: multidimensional bounded <strong>MULES Volume-of-Fluid</strong>
      (<code class="inline">&alpha; &isin; [0, 1]</code>) with Weller algebraic interface compression, <strong>balanced-force
      hydrostatic-shifted pressure</strong> (<code class="inline">p_rgh = p + &rho;g(z &minus; hRef)</code> so the 833&times; density jump
      produces <em>exact zero</em> parasitic hydrostatic currents), a <strong>variable-density elliptic Pressure-Poisson solve</strong>
      <code class="inline">&nabla;&middot;((1/&rho;_f)&nabla;p_rgh) = rhs</code> every time step, and <strong>Egorov free-surface-damped
      Spalart&ndash;Allmaras</strong> turbulence.
    </p>
    <div class="callout emerald">
      <strong>Multi-Kernel GPU PIMPLE Layup Pipeline (<code class="inline">./lam pipeline</code>) in 89 SLOC (2,501 Tokens):</strong>
      All six <code class="inline">interFoam</code> stages (<code class="inline">@if1a_cicsam_limiters</code> / <code class="inline">@if1b_cicsam_advance</code> &times;2 subcycles,
      <code class="inline">@if2_mom_sa_predict</code>, <code class="inline">@if3_prgh_rhs_init</code>,
      <code class="inline">@if4_prgh_poisson</code> &times;12&ndash;20 Heavy-Ball sweeps, <code class="inline">@if5_vel_correct</code>, and
      <code class="inline">@if6_two_phase_forces</code>) operate over a shared unboxed 10-float cell tuple using reusable 3D 6-neighbor
      finite-volume combinators (<code class="inline">map_nbr6</code>, <code class="inline">upwind_mux</code>,
      <code class="inline">map3_with_sum6</code>, <code class="inline">dp_bf_lr</code>)&mdash;compiling into a device-resident Metal pipeline sustaining
      <strong>60.43 MCUPS (1.03 GDUPS across 17 dispatches/step)</strong> at 102k cells and <strong>44.8%&ndash;84.1% of Apple M1 DRAM bandwidth</strong> across 0.22M&ndash;1.11M-cell grids.
    </div>

{DB3D_PLAYER_HTML}

    <div class="card" style="margin-bottom:1.25rem; overflow-x:auto;">
      <div class="viz-title" style="margin-bottom:0.65rem;">Apple M1 3D Two-Phase <code class="inline">interFoam</code> Benchmarks (833.3:1 Water/Air Density Ratio, 17 GPU PIMPLE/MULES/Poisson Dispatches per Physical Step)</div>
      <table class="bench-table">
        <thead>
          <tr>
            <th>3D Two-Phase Case &amp; Backend</th>
            <th>Latency / Step</th>
            <th>Throughput</th>
            <th>Conservation, Roofline &amp; Validation</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>3D Dam-Break + Column Obstacle</strong> (80&times;32&times;40 = 102,400 cells) &middot; 1-Core C99 <code class="inline">-O3</code></td>
            <td>52.0697 ms</td>
            <td>1.97 MCUPS (33.43 MDUPS)</td>
            <td>20-step (340 disp.) C/GPU parity: <strong>4.17&times;10<sup>&minus;7</sup></strong> (<code class="inline">&alpha;</code>) / <strong>0.0094</strong> (all 10 fields)</td>
          </tr>
          <tr>
            <td><strong>3D Dam-Break + Column Obstacle</strong> &middot; <strong>Apple M1 Metal GPU</strong> (480 steps = 8,160 disp. in 0.81 s)</td>
            <td><strong>1.6944 ms</strong></td>
            <td><strong>60.43 MCUPS (1,027.39 MDUPS)</strong></td>
            <td><span class="badge-win">30.73&times; CPU &middot; 82.2 GB/s logical BW (SLC-assisted) &middot; &Delta;V/V<sub>0</sub> = &minus;1.18&times;10<sup>&minus;5</sup> &middot; Matches Martin &amp; Moyce</span></td>
          </tr>
          <tr>
            <td><strong>3D Free-Surface Cambered Hydrofoil + Piercing T-Strut</strong> (96&times;48&times;48 = 221,184 cells) &middot; 1-Core C99</td>
            <td>99.5978 ms</td>
            <td>2.22 MCUPS (37.75 MDUPS)</td>
            <td>15-step (255 disp.) C/GPU parity: <strong>4.77&times;10<sup>&minus;6</sup></strong> (<code class="inline">&alpha;</code>) / <strong>0.0151</strong> (all 10 fields)</td>
          </tr>
          <tr>
            <td><strong>3D Free-Surface Hydrofoil + T-Strut</strong> &middot; <strong>Apple M1 Metal GPU</strong> (320 steps = 5,440 disp. in 1.68 s)</td>
            <td><strong>5.2437 ms</strong></td>
            <td><strong>42.18 MCUPS (717.08 MDUPS)</strong></td>
            <td><span class="badge-win">18.99&times; CPU &middot; 57.4 GB/s (84.1% M1 DRAM) &middot; C<sub>L</sub> = 0.907</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="viz-grid">
      <div class="card">
        <div class="viz-header">
          <div class="viz-title">3D Dam-Break With Obstacle (833:1 &rho;) &amp; Martin&ndash;Moyce Surge Validation</div>
          <div class="viz-controls">
            <select id="if-db-snap" style="font-size:0.8rem; padding:0.2rem 0.45rem; border-radius:6px; border:1px solid #cbd5e1;">
              <option value="pre_impact">t = 0.180 s &middot; Gravity Collapse Surge</option>
              <option value="slamming_jet" selected>t = 0.405 s &middot; 3D Obstacle Slamming (37.5 N)</option>
              <option value="overturning_wave">t = 0.675 s &middot; Vertical Green-Water Splash (40.8 N)</option>
            </select>
          </div>
        </div>
        <canvas id="if-dambreak-canvas" class="physics-canvas" width="600" height="370"></canvas>
        <div class="viz-footer">
          <span>Top: Centerline VOF &alpha; &amp; |U| &middot; Bottom: Martin &amp; Moyce X/a(T*) + Force F<sub>x</sub>(t)</span>
          <span id="if-db-readout">Hover dam-break slice to inspect &alpha; &amp; |U|</span>
        </div>
      </div>

      <div class="card">
        <div class="viz-header">
          <div class="viz-title">3D Free-Surface Hydrofoil + Piercing T-Strut (<em>Fr<sub>h</sub></em>=1.27, L=1,059 N)</div>
          <div class="viz-controls">
            <select id="if-tow-mode" style="font-size:0.8rem; padding:0.2rem 0.45rem; border-radius:6px; border:1px solid #cbd5e1;">
              <option value="xz" selected>Semispan x&ndash;z Slice: Two-Phase VOF &alpha; + Speed |U|/U&infin;</option>
              <option value="xy">Top-Down 2D Free-Surface Wave Elevation &eta;(x, y) [mm]</option>
            </select>
          </div>
        </div>
        <canvas id="if-towing-canvas" class="physics-canvas" width="580" height="370"></canvas>
        <div class="viz-footer">
          <span>Drawdown trough &minus;93 mm over foil &middot; +260 mm nonlinear wave crest</span>
          <span id="if-tow-readout">Hover towing tank to inspect two-phase flow</span>
        </div>
      </div>
    </div>

    <div class="tab-bar" data-tab-group="interfoam" style="margin-top:1.25rem;">
      <button class="tab-btn active" onclick="switchTab('interfoam', 'lam', this)">Current interfoam.lam ({len(interfoam_lam_src.splitlines())} Lines, Laminate v2)</button>
      <button class="tab-btn" onclick="switchTab('interfoam', 'metal', this)">Compiled Metal Shader: generated_interfoam_pipeline.metal ({len(if_metal_lines):,} lines)</button>
    </div>

    <div class="tab-panel active" data-tab-panel="interfoam:lam">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">lam_interfoam/interfoam.lam &mdash; Current Laminate v2 2-Pass Zalesak-MULES + 3D CICSAM + p_rgh + SA/LES</span>
          <span class="meta-tag emerald">{len(interfoam_lam_src.splitlines())} Lines &middot; 60.4 MCUPS</span>
        </div>
        <pre class="code-body" style="max-height:460px; overflow-y:auto;">{hl_lam(interfoam_lam_src)}</pre>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="interfoam:metal">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">Compiled Apple Metal Shader (Current Source) &middot; lam_interfoam/generated_interfoam_pipeline.metal ({len(if_metal_lines):,} lines, if4_prgh_poisson Excerpt)</span>
          <span class="meta-tag">Zero array spills &middot; Device-resident multi-kernel Metal pipeline</span>
        </div>
        <pre class="code-body">{hl_c_like(EX7_METAL_IF, METAL_KW, METAL_FN)}</pre>
      </div>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 10: HIGH-RESOLUTION 3D VOF & 1.11M-CELL COUPLED VALIDATION    -->
  <!-- ===================================================================== -->
  <section id="vof-highres">
    <h2>10. High-Resolution 3D VOF Refinement &amp; Million-Cell Free-Surface Validation (Laminate: 2-Pass Zalesak-MULES + 3D Isotropic CICSAM up to 128&sup3; = 2.10M Cells)</h2>
    <p>
      Coarse single-pass algebraic VOF limiters clamp per-face fluxes by a conservative <code class="inline">1/6</code> cell-drainage
      ceiling and compute 1D axis-aligned interface normals, clipping advective velocities whenever a single face exceeds
      <code class="inline">CFL &gt; 1/6</code> and staircasing oblique 3D interfaces. To push Laminate&rsquo;s free-surface numerics to
      research-grade resolution, we authored a standalone <strong>36-SLOC (1,122-token) Laminate 5-scheme 3D VOF engine</strong>
      (<code class="inline">lam_vof/vof3d.lam</code>, <code class="inline">L_static = 336.10</code>) and upgraded
      <code class="inline">lam_interfoam/interfoam.lam</code> (<strong>89 SLOC / 2,501 tokens</strong>, <strong>zero extra memory</strong> by
      reusing <code class="inline">(p_prev, rhs)</code> in the 10-float cell tuple during VOF sub-cycles) with three refinements:
    </p>
    <ul>
      <li><strong>Exact 2-Pass Multidimensional Zalesak / OpenFOAM MULES FCT:</strong> Pass 1 evaluates the donor-upwind base state
        <code class="inline">a_low = &alpha; &minus; div(f_upw)</code> and exact cell inflow/outflow allowances
        <code class="inline">(R+, R&minus;)</code>; Pass 2 applies symmetric face limiters
        <code class="inline">&lambda;_f = min(R&minus;_donor, R+_acceptor)</code>, permitting full 3D Courant numbers with
        <strong>zero VOF flux-limiter clipping</strong>, machine-precision telescoping mass conservation, and strict
        <code class="inline">&alpha; &isin; [0, 1]</code>.</li>
      <li><strong>Laminate <code class="inline">W_dyn</code>-Derived Zero-Division / Zero-<code class="inline">sqrt</code> 3D CICSAM Law:</strong>
        Guided by <code class="inline">./lam stats -problems</code>, multiplying Ubbink &amp; Issa&rsquo;s (1999)
        normalized variable diagram (Hyper-C / ULTIMATE-QUICKEST) by <code class="inline">|&phi;_lam| = c</code> cancels
        <code class="inline">(1 &minus; &alpha;&#771;_D)</code>, <code class="inline">&Delta;&alpha;_tot</code>, and
        <code class="inline">1 / c</code> identically&mdash;yielding a closed-form branchless ALU law
        <code class="inline">c_hi = min(c&middot;d, (1&minus;c)&middot;u)</code> blended by 3D isotropic orientation
        <code class="inline">&gamma;_f = min(1, 1.5&middot;&Delta;&alpha;&sup2; / max(&Delta;&alpha;&sup2;, g&#772;&sup2;))</code> with
        <strong>0 NVD divisions and 0 <code class="inline">sqrt</code> calls</strong>, while hoisting East-only face fluxes via
        <code class="inline">shift3d(&minus;&delta;)</code> cut dynamic hardware cost <code class="inline">W_dyn</code> by
        <strong>&minus;39.7%</strong> (<code class="inline">3,526.8 &rarr; 2,126.0</code>).</li>
      <li><strong><code class="inline">pEqn.H</code> Divergence-Free Flux Ordering &amp; Sub-Cycled Corner Transport:</strong>
        Advecting VOF immediately after <code class="inline">@if4_prgh_poisson</code> (using predicted <code class="inline">U*</code> +
        converged <code class="inline">p_rgh</code>) supplies discrete solenoidality to <code class="inline">8.88&times;10<sup>&minus;11</sup></code>,
        while sub-cycling (<code class="inline">nAlphaSubCycles = 2&ndash;3</code>) suppresses <code class="inline">O(CFL)</code>
        unsplit transverse corner-transport phase error.</li>
    </ul>

    <h3>A. 3D LeVeque (1996) Time-Reversing Swirling Sphere Convergence &amp; 6-Configuration Ablation (64&sup3; &rarr; 96&sup3; &rarr; 128&sup3; = 2,097,152 Cells)</h3>
    <div class="card" style="margin-bottom:1.25rem; overflow-x:auto;">
      <div class="viz-title" style="margin-bottom:0.65rem;">Apple M1 Metal GPU 3D LeVeque Swirling-Sphere Grid Convergence (R = 0.15 at (0.35, 0.35, 0.35), T = 1.5, Exact Stokes Edge-Streamfunction &nabla;<sub>h</sub>&middot;&phi;<sub>0</sub> = 0, Up to 3,840 Dispatches = 8.05B Cell Updates/Run)</div>
      <table class="bench-table">
        <thead>
          <tr>
            <th>3D VOF Advection Scheme (Compiled From Single 36-SLOC <code class="inline">vof3d.lam</code>)</th>
            <th class="num">E<sub>1</sub> (64&sup3; = 262k)</th>
            <th class="num">E<sub>1</sub> (96&sup3; = 885k)</th>
            <th class="num">E<sub>1</sub> (128&sup3; = 2.10M)</th>
            <th class="num">Rel. E<sub>1</sub> (128&sup3;)</th>
            <th class="num">Order p</th>
            <th class="num">128&sup3; Interface Thickness</th>
            <th class="num">128&sup3; &Delta;V / V<sub>0</sub> &amp; Speed</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>1. 1st-Order Donor Upwind</strong></td>
            <td class="num">1.559&times;10<sup>&minus;2</sup></td>
            <td class="num">1.346&times;10<sup>&minus;2</sup></td>
            <td class="num">1.202&times;10<sup>&minus;2</sup></td>
            <td class="num">85.00%</td>
            <td class="num">0.37</td>
            <td class="num">16.30 cells (75,497 blur)</td>
            <td class="num">&minus;7.5&times;10<sup>&minus;8</sup> &middot; 235.5 MDUPS</td>
          </tr>
          <tr>
            <td><strong>2. 2nd-Order Van Leer TVD + 2-Pass MULES</strong></td>
            <td class="num">5.940&times;10<sup>&minus;3</sup></td>
            <td class="num">4.461&times;10<sup>&minus;3</sup></td>
            <td class="num">3.686&times;10<sup>&minus;3</sup></td>
            <td class="num">26.07%</td>
            <td class="num">0.69</td>
            <td class="num">5.88 cells (27,262 blur)</td>
            <td class="num">&minus;4.2&times;10<sup>&minus;7</sup> &middot; 235.8 MDUPS</td>
          </tr>
          <tr>
            <td><strong>3. 1D-Axis Weller Compression + 2-Pass MULES</strong></td>
            <td class="num">2.697&times;10<sup>&minus;3</sup></td>
            <td class="num">2.159&times;10<sup>&minus;3</sup></td>
            <td class="num">1.739&times;10<sup>&minus;3</sup></td>
            <td class="num">12.30%</td>
            <td class="num">0.63</td>
            <td class="num">1.14 cells (5,284 blur)</td>
            <td class="num">&minus;2.0&times;10<sup>&minus;6</sup> &middot; 235.8 MDUPS</td>
          </tr>
          <tr>
            <td><strong>4. 3D Isotropic-Normal Weller + 2-Pass MULES</strong></td>
            <td class="num">2.034&times;10<sup>&minus;3</sup></td>
            <td class="num">1.751&times;10<sup>&minus;3</sup></td>
            <td class="num">1.678&times;10<sup>&minus;3</sup></td>
            <td class="num">11.87%</td>
            <td class="num">0.28</td>
            <td class="num">1.22 cells (5,663 blur)</td>
            <td class="num">&minus;1.7&times;10<sup>&minus;6</sup> &middot; 235.5 MDUPS</td>
          </tr>
          <tr>
            <td><strong>5. 3D CICSAM (Hyper-C / UQ) + 2-Pass MULES</strong> (CFL = 0.60)</td>
            <td class="num">1.555&times;10<sup>&minus;3</sup></td>
            <td class="num">1.298&times;10<sup>&minus;3</sup></td>
            <td class="num">1.216&times;10<sup>&minus;3</sup></td>
            <td class="num">8.60%</td>
            <td class="num">0.36</td>
            <td class="num">1.08 cells (5,016 blur)</td>
            <td class="num">&minus;5.4&times;10<sup>&minus;7</sup> &middot; 235.9 MDUPS</td>
          </tr>
          <tr class="highlight-row">
            <td><strong>6. 3D CICSAM + 2-Pass MULES (3&times; Sub-Cycled, CFL = 0.20)</strong></td>
            <td class="num"><strong>1.014&times;10<sup>&minus;3</sup></strong></td>
            <td class="num"><strong>7.473&times;10<sup>&minus;4</sup></strong></td>
            <td class="num"><strong>6.104&times;10<sup>&minus;4</sup></strong></td>
            <td class="num"><span class="badge-win">4.32% (19.7&times; &lt; Upw)</span></td>
            <td class="num"><strong>0.73</strong></td>
            <td class="num"><span class="badge-win">0.64 cells (2,958 / 2.1M)</span></td>
            <td class="num">&minus;1.9&times;10<sup>&minus;6</sup> &middot; 235.1 MDUPS</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="card" style="margin-bottom:1.5rem;">
      <div class="viz-header">
        <div class="viz-title">128&sup3; (2,097,152-Cell) 3D LeVeque Swirling Sphere &mdash; Max-Deformation Spiral Sheet (t = T/2), Shape Recovery (t = T) &amp; Convergence</div>
        <div class="viz-controls">
          <select id="vof-lev-scheme" style="font-size:0.8rem; padding:0.2rem 0.45rem; border-radius:6px; border:1px solid #cbd5e1;">
            <option value="cicsam_3d_sub3" selected>3&times; Sub-Cycled 3D CICSAM + 2-Pass MULES (Rel. L1 = 4.32%, 0.64 cells)</option>
            <option value="cicsam_3d">3D CICSAM + 2-Pass MULES, CFL=0.60 (Rel. L1 = 8.60%, 1.08 cells)</option>
            <option value="weller_3d">3D Iso-Normal Weller + 2-Pass MULES (Rel. L1 = 11.87%, 1.22 cells)</option>
            <option value="van_leer">2nd-Order Van Leer TVD + 2-Pass MULES (Rel. L1 = 26.07%, 5.88 cells)</option>
            <option value="upwind">1st-Order Donor Upwind (Rel. L1 = 85.00%, 16.30 cells)</option>
          </select>
        </div>
      </div>
      <canvas id="vof-leveque-canvas" class="physics-canvas" width="1040" height="340"></canvas>
      <div class="viz-footer">
        <span>Left: Invariant y=z plane at t=T/2 (stretched 3D filament) &middot; Center: Equatorial z=0.35 recovery at t=T (amber dashed = exact R=0.15) &middot; Right: Log&ndash;log E<sub>1</sub>(N)</span>
        <span id="vof-lev-readout">Hover 128&times;128 slices to inspect &alpha;(x, y, z)</span>
      </div>
    </div>

    <h3>B. 573,440-Cell MARIN / Kleefsman (2005) 3D Dam-Break Sensor Comparison &amp; 1,105,920-Cell Hydrofoil Wave-Breaking / T-Strut Ventilation</h3>
    <div class="callout">
      <strong>MARIN 3D Dam-Break Findings vs. Official SPHERIC Test 2 Dataset (573,440 Cells, 2,000 Steps = 54,000 GPU Dispatches, 15.46 MCUPS / 417.5 MDUPS, 33.4 GB/s = 48.9% M1 DRAM, 20.5&times; 1-Core C99):</strong>
      Water volume is conserved to <code class="inline">&Delta;V/V<sub>0</sub> = &minus;0.023%</code> (10-step C99/Metal parity:
      <code class="inline">5.96&times;10<sup>&minus;7</sup></code> on <code class="inline">&alpha;</code>, <code class="inline">1.0 Pa</code> across all 10 fields).
      Compared against the official 1,000 Hz <strong>SPHERIC Test 2 / MARIN</strong> telemetry (<code class="inline">test_case_2_exp_data.xls</code>, Kleefsman et al., 2005),
      reservoir wave probe <strong><code class="inline">H4</code></strong> (<code class="inline">x = 0.582 m</code>) achieves <strong>4.9 mm RMSE</strong>
      (<code class="inline">0.465 vs. 0.460 m</code> at <code class="inline">0.40 s</code>; <code class="inline">0.335 vs. 0.332 m</code> at <code class="inline">0.80 s</code>;
      <code class="inline">0.230 vs. 0.233 m</code> at <code class="inline">1.20 s</code>) and upstream probe <strong><code class="inline">H2</code></strong>
      (<code class="inline">x = 2.228 m</code>) achieves <strong>12.2 mm RMSE</strong> (surge arrival at <code class="inline">t = 0.425 s</code>;
      <code class="inline">0.153 vs. 0.162 m</code> at <code class="inline">0.875 s</code>; <code class="inline">0.198 vs. 0.195 m</code> at <code class="inline">1.20 s</code>).
      On front-face box pressure sensor <strong><code class="inline">P1</code></strong> (<code class="inline">x = 2.3955 m, y = &minus;0.0255 m, z = 0.021 m</code>),
      simulated slamming peaks at <strong>9.21 kPa</strong> at <code class="inline">t = 0.475 s</code> (<code class="inline">F<sub>x</sub> = 303.05 N</code>) vs.
      MARIN&rsquo;s <strong>9.76 kPa</strong> 25 ms-averaged peak and <strong>11.24 kPa</strong> raw 1,000 Hz spike at <code class="inline">t = 0.415 s</code> (~60 ms arrival lag),
      and tracks the post-impact quasi-hydrostatic plateau (<code class="inline">5.17 &rarr; 4.14 &rarr; 3.36 kPa</code> vs. <code class="inline">4.82 &rarr; 3.61 &rarr; 3.00 kPa</code>
      at <code class="inline">0.60, 0.80, 1.25 s</code>; <strong>0.58 kPa RMSE</strong>) using 20 Heavy-Ball Jacobi <code class="inline">p_rgh</code> sweeps/step and a
      <code class="inline">&plusmn;7.5 m/s</code> per-axis air-phase CFL clamp (<code class="inline">u<sub>max</sub> = 12.99 m/s</code>).
    </div>
    <div class="card" style="margin-bottom:1.25rem; overflow-x:auto;">
      <div class="viz-title" style="margin-bottom:0.65rem;">1,105,920-Cell (192&times;72&times;80 = 11.06M Floats, &Delta;x = 2.0 cm) 3D Free-Surface Hydrofoil Wave-Breaking &amp; 7&deg;-Yawed Piercing T-Strut Air-Ventilation Ablation (480 Steps &times; 21 Disp = 11.15B Dispatches/Case, 18.20 MCUPS / 382.1 MDUPS, 30.6 GB/s = 44.8% M1 DRAM)</div>
      <table class="bench-table">
        <thead>
          <tr>
            <th>1.11M-Cell Coupled 3D Two-Phase Case</th>
            <th class="num">h / C (<em>Fr<sub>h</sub></em>)</th>
            <th class="num">Lift F<sub>z</sub> (N)</th>
            <th class="num">Drag F<sub>x</sub> (N)</th>
            <th class="num">Wave [&eta;<sub>min</sub>, &eta;<sub>max</sub>]</th>
            <th class="num">Breaking Slope |&part;<sub>x</sub>&eta;|<sub>max</sub></th>
            <th class="num">Strut Ventilation Pocket</th>
            <th class="num">Interface Sharpness (Diffuse Cells)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>1. Deep Submergence + 3D CICSAM</strong> (<code class="inline">c_alpha = 1.0</code>)</td>
            <td class="num">0.75 (0.91)</td>
            <td class="num"><strong>763.08 N</strong></td>
            <td class="num">313.11 N</td>
            <td class="num">[&minus;147.0, +142.5] mm</td>
            <td class="num">0.710 (35.4&deg;)</td>
            <td class="num">130.0 mm below WL</td>
            <td class="num"><strong>0.85 cells</strong> (9,255 / 1.11M)</td>
          </tr>
          <tr class="highlight-row">
            <td><strong>2. Shallow Breaking (Duncan Regime) + 3D CICSAM</strong> (<code class="inline">c_alpha = 1.0</code>)</td>
            <td class="num">0.28 (1.49)</td>
            <td class="num"><strong>413.75 N (&minus;45.8%)</strong></td>
            <td class="num">239.54 N</td>
            <td class="num">[&minus;115.6, <strong>+173.8</strong>] mm</td>
            <td class="num"><span class="badge-win">0.927 (42.8&deg; breaking)</span></td>
            <td class="num"><strong>90.0 mm</strong> (57% of h)</td>
            <td class="num"><span class="badge-win">0.66 cells (7,124 / 1.11M)</span></td>
          </tr>
          <tr>
            <td><strong>3. Shallow Breaking + Unsharpened Van Leer TVD</strong> (<code class="inline">c_alpha = 0.0</code>)</td>
            <td class="num">0.28 (1.49)</td>
            <td class="num">413.46 N (&minus;45.8%)</td>
            <td class="num">240.20 N</td>
            <td class="num">[&minus;119.3, +170.0] mm</td>
            <td class="num">0.477 (25.5&deg;, &minus;48.5%)</td>
            <td class="num">90.0 mm (smeared)</td>
            <td class="num">1.78 cells (19,370 &middot; 2.72&times; blur)</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="viz-grid">
      <div class="card">
        <div class="viz-header">
          <div class="viz-title">573k-Cell MARIN / Kleefsman (2005) 3D Dam-Break &mdash; Probes H4, H2 &amp; Slamming Pressure P1</div>
          <div class="viz-controls">
            <select id="vof-marin-snap" style="font-size:0.78rem; padding:0.2rem 0.4rem; border-radius:6px; border:1px solid #cbd5e1;">
              <option value="impact_t042">t = 0.425 s &middot; Surge Front Arrival at Box</option>
              <option value="vertical_jet_t060" selected>t = 0.650 s &middot; 3D Box Slamming &amp; Vertical Splash</option>
              <option value="overturning_t105">t = 1.100 s &middot; Overturning Wave &amp; Roof Collapse</option>
            </select>
          </div>
        </div>
        <canvas id="vof-marin-canvas" class="physics-canvas" width="590" height="390"></canvas>
        <div class="viz-footer">
          <span>54,000 GPU dispatches (30.97B updates) &middot; &Delta;V/V<sub>0</sub> = &minus;0.023% &middot; Dots: Official SPHERIC Test 2 MARIN Exp.</span>
          <span id="vof-marin-readout">Hover MARIN tank slice to inspect &alpha; &amp; |U|</span>
        </div>
      </div>

      <div class="card">
        <div class="viz-header">
          <div class="viz-title">1.11M-Cell 3D Hydrofoil Breaking Wave &amp; Yawed T-Strut Air-Ventilation</div>
          <div class="viz-controls" style="display:flex; gap:0.35rem; flex-wrap:wrap;">
            <select id="vof-vent-case" style="font-size:0.76rem; padding:0.18rem 0.35rem; border-radius:6px; border:1px solid #cbd5e1;">
              <option value="shallow_cicsam" selected>Shallow h/C=0.28 &middot; 3D CICSAM (0.66c)</option>
              <option value="shallow_tvd">Shallow h/C=0.28 &middot; Van Leer TVD (1.78c)</option>
              <option value="deep_cicsam">Deep h/C=0.75 &middot; 3D CICSAM (Lift 763 N)</option>
            </select>
            <select id="vof-vent-view" style="font-size:0.76rem; padding:0.18rem 0.35rem; border-radius:6px; border:1px solid #cbd5e1;">
              <option value="xz" selected>Semispan x&ndash;z Breaking Wave</option>
              <option value="vent_xy">Subsurface z=&minus;50mm Vent Pocket &alpha;</option>
              <option value="eta_xy">Top-Down Wave &eta;(x,y) [mm]</option>
            </select>
          </div>
        </div>
        <canvas id="vof-vent1m-canvas" class="physics-canvas" width="590" height="390"></canvas>
        <div class="viz-footer">
          <span>2.0 cm mesh &middot; 42.8&deg; breaking stern wave &amp; 7&deg;-yawed T-strut suction ventilation</span>
          <span id="vof-vent-readout">Hover 1.11M-cell field to inspect flow</span>
        </div>
      </div>
    </div>

    <div class="tab-bar" data-tab-group="vof3d" style="margin-top:1.25rem;">
      <button class="tab-btn active" onclick="switchTab('vof3d', 'lam', this)">Current vof3d.lam ({len(vof3d_lam_src.splitlines())} Lines, Laminate v2)</button>
      <button class="tab-btn" onclick="switchTab('vof3d', 'metal', this)">Compiled Metal Shader: generated_vof3d_pipeline.metal ({len(vof_metal_lines):,} lines)</button>
    </div>

    <div class="tab-panel active" data-tab-panel="vof3d:lam">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">lam_vof/vof3d.lam &mdash; Current Laminate v2 2-Pass Zalesak-MULES + 3D Iso-Weller + 3D CICSAM</span>
          <span class="meta-tag emerald">{len(vof3d_lam_src.splitlines())} Lines &middot; 4.32% Rel. L1 on 128&sup3; (2.10M Cells)</span>
        </div>
        <pre class="code-body" style="max-height:420px; overflow-y:auto;">{hl_lam(vof3d_lam_src)}</pre>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="vof3d:metal">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">Compiled Apple Metal Shader (Current Source) &middot; lam_vof/generated_vof3d_pipeline.metal ({len(vof_metal_lines):,} lines, Excerpt)</span>
          <span class="meta-tag">2,097,152 GPU threads at 128&sup3; &middot; Zero per-thread stack spills &middot; 34.6&times; 1-core C99</span>
        </div>
        <pre class="code-body">{hl_c_like(_metal_kernel_excerpt(vof_metal_lines, "vof1_mules_limiters", "    // ... [3D isotropic |grad alpha|, branchless NVD Hyper-C/UQ & symmetric Zalesak R+/R-] ...", head=52, tail=22), METAL_KW, METAL_FN)}</pre>
      </div>
    </div>
  </section>

{OPENFOAM_SECTION_HTML}

  <!-- ===================================================================== -->
  <!-- SECTION 12: 3D 6-DOF VESSEL-IN-WAVES SEAKEEPING & SE(3) SDF CUT-CELLS -->
  <!-- ===================================================================== -->
  <section id="seakeeping-3d">
    <h2>12. 3D 6-DOF Vessel-in-Waves Seakeeping VOF &amp; Analytic <code class="inline">SE(3)</code> SDF Smooth Cut-Cells (<code class="inline">seakeeping.lam</code>, 556 SLOC)</h2>
    <p>
      To simulate a vessel surging, swaying, heaving, rolling, pitching, and yawing in directional ocean waves on a structured GPU grid without
      binary voxel &ldquo;layer-popping&rdquo; or staircase roll-stability loss, <code class="inline">lam_seakeeping/seakeeping.lam</code> hoists
      a unit quaternion <strong>q</strong> = (<em>q<sub>w</sub>, q<sub>x</sub>, q<sub>y</sub>, q<sub>z</sub></em>) &mapsto; <em>R<sup>T</sup></em>(<strong>q</strong>) &isin; <em>SO</em>(3)
      once per dispatch (<code class="inline">0</code> per-cell trig ops!) and evaluates an <strong>analytic Sampson-gradient-normalized 3D Wigley / hard-chine
      hull Signed Distance Function</strong> &phi;(<em>R<sup>T</sup></em>(<strong>x</strong> &minus; <strong>x</strong><sub>cg</sub>)) directly in <code class="inline">.lam</code>
      every step (<code class="inline">@sk0_sdf_hull</code>, <code class="inline">W<sub>dyn</sub> = 132.5</code>, total <code class="inline">W<sub>dyn</sub> = 2,907.44</code>).
      Mapping &phi; through a <em>C</em><sup>1</sup> cubic smoothstep (&epsilon; = 0.85&Delta;x) recovers 5&deg;-roll metacentric stiffness <em>C</em><sub>44</sub> to
      <strong>&minus;4.8%</strong> (<code class="inline">131.98</code> vs. exact <code class="inline">138.70 N&middot;m/rad</code>, vs. <code class="inline">&minus;22.0%</code> binary voxel error)
      while cutting spurious pitch/roll hydrostatic forces <strong>3.3&times;&ndash;8.0&times;</strong>. Coupled in zero-copy Apple Metal unified memory to a quaternion
      Newton&ndash;Euler 6-DOF integrator (<code class="inline">@sk6_forces_moments</code> 8-scalar wrench reducer) and a 4-wall directional <code class="inline">waves2Foam</code>
      2nd-order Stokes basin, all <strong>15 coupled 2-DOF + 6-DOF runs</strong> (<strong>343,174 3D Metal dispatches</strong> across <code class="inline">102,400</code> &amp;
      <code class="inline">163,840</code> cells) complete in <strong>159.21 seconds</strong> on a fanless M1 laptop (<strong>9.81 ms/step</strong> at 102k,
      <strong>15.10 ms/step</strong> at 164k = <strong>277.1&ndash;282.1 MDUPS</strong>, <strong>12.5&times;</strong> optimized 1-core C99).
    </p>

    <div class="card" style="margin-bottom:1.25rem; overflow-x:auto;">
      <div class="viz-title" style="margin-bottom:0.65rem;">6-DOF Wide-Basin Benchmarks (128&times;64&times;20 = 163,840 Cells, 6.4 m &times; 3.2 m &times; 1.0 m, 4-Wall Directional Stokes / Absorbing Basin, M = 150.0 kg)</div>
      <table class="bench-table">
        <thead>
          <tr>
            <th>6-DOF Basin Experiment &amp; Hull Form</th>
            <th class="num">Heading &beta; (<em>Fr</em>)</th>
            <th class="num">Surge / Sway RAO</th>
            <th class="num">Heave RAO (VOF / STF)</th>
            <th class="num">Roll RAO |&phi;<sub>a</sub>|/(kA)</th>
            <th class="num">Pitch / Yaw RAO</th>
            <th class="num">Roll Decay / Wave Drift (&Delta;F<sub>x</sub>, &Delta;F<sub>y</sub>)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Free Roll Decay &middot; Round-Bilge Wigley IV</strong> (<code class="inline">chine=0.00</code>, &phi;<sub>0</sub>=10&deg;)</td>
            <td class="num">Calm (0.00)</td>
            <td class="num">Locked</td>
            <td class="num">Coupled free</td>
            <td class="num">10.0&deg; &rarr; 5.87&deg;</td>
            <td class="num">Coupled free</td>
            <td class="num"><strong>T<sub>n</sub> = 1.476 s</strong> (est 1.503 s, &minus;1.8%) &middot; <strong>&zeta; = 0.0429</strong></td>
          </tr>
          <tr class="highlight-row">
            <td><strong>Free Roll Decay &middot; Flared Hard-Chine V-Hull</strong> (<code class="inline">chine=0.75</code>, &phi;<sub>0</sub>=10&deg;)</td>
            <td class="num">Calm (0.00)</td>
            <td class="num">Locked</td>
            <td class="num">Coupled free</td>
            <td class="num">10.0&deg; &rarr; <strong>2.83&deg;</strong></td>
            <td class="num">Coupled free</td>
            <td class="num"><span class="badge-win">T<sub>n</sub> = 1.230 s (GM<sub>T</sub> 0.242 m) &middot; &zeta; = 0.0818 (1.91&times; damping)</span></td>
          </tr>
          <tr>
            <td><strong>Unlocked 6-DOF &middot; Wigley IV Head Waves</strong> (&lambda;/L = 1.25)</td>
            <td class="num">180&deg; (0.20)</td>
            <td class="num"><strong>0.175</strong> / 0.000</td>
            <td class="num"><strong>0.679</strong> / 0.801</td>
            <td class="num"><strong>0.000</strong> (exact sym)</td>
            <td class="num"><strong>1.036</strong> / 0.000</td>
            <td class="num">(<strong>+3.18 N</strong>, &minus;0.00 N)</td>
          </tr>
          <tr class="highlight-row">
            <td><strong>Unlocked 6-DOF &middot; Wigley IV Bow-Quartering Waves</strong> (&lambda;/L = 1.25)</td>
            <td class="num">135&deg; (0.20)</td>
            <td class="num"><strong>0.280 / 0.286</strong></td>
            <td class="num"><strong>0.796</strong> / 0.877</td>
            <td class="num"><strong>3.469</strong> (all 6 DOFs!)</td>
            <td class="num"><strong>0.702 / 0.391</strong></td>
            <td class="num"><span class="badge-win">(+2.11 N surge, +6.30 N lateral drift)</span></td>
          </tr>
          <tr>
            <td><strong>Unlocked 6-DOF &middot; Wigley IV Beam Waves</strong> (&lambda;/L = 1.25)</td>
            <td class="num">90&deg; (0.00)</td>
            <td class="num">0.003 / <strong>1.838</strong></td>
            <td class="num"><strong>0.999</strong> / 0.988</td>
            <td class="num"><strong>3.405</strong> (&phi;<sub>a</sub>&approx;11.5&deg;)</td>
            <td class="num">0.003 / 0.002</td>
            <td class="num">(&minus;0.01 N, <strong>+7.04 N</strong> beam drift)</td>
          </tr>
          <tr class="highlight-row">
            <td><strong>Unlocked 6-DOF &middot; Flared Hard-Chine Beam Waves</strong> (&lambda;/L = 1.25)</td>
            <td class="num">90&deg; (0.00)</td>
            <td class="num">0.004 / <strong>1.581</strong></td>
            <td class="num"><strong>0.968</strong> / 0.952</td>
            <td class="num"><span class="badge-win">1.306 (&minus;61.6% roll!)</span></td>
            <td class="num">0.002 / 0.002</td>
            <td class="num">(&minus;0.01 N, <strong>+6.33 N</strong> beam drift)</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="viz-grid">
      <div class="card">
        <div class="viz-header">
          <div class="viz-title">6-DOF Directional RAOs, Roll Decay, Journ&eacute;e Head-Wave RAOs &amp; Cut-Cells</div>
          <div class="viz-controls">
            <select id="sk-chart-mode" style="font-size:0.78rem; padding:0.2rem 0.4rem; border-radius:6px; border:1px solid #cbd5e1;">
              <option value="rao6" selected>6-DOF Directional RAOs (&beta; = 90&deg;..180&deg;, &lambda;/L=1.25)</option>
              <option value="rolldecay">6-DOF Free Roll Decay &phi;(t): Wigley vs. Hard-Chine</option>
              <option value="rao">Head-Wave Heave &amp; Pitch RAOs (Journ&eacute;e 1992)</option>
              <option value="aw">Added Resistance &sigma;_AW vs. Strip Theory</option>
              <option value="cutcell">Sub-Cell Stiffness: SE(3) Cut-Cell vs. Voxels</option>
            </select>
          </div>
        </div>
        <canvas id="sk-rao-canvas" class="physics-canvas" width="590" height="390"></canvas>
        <div class="viz-footer">
          <span>Lines: 6-DOF Salvesen&ndash;Tuck&ndash;Faltinsen (1970) &middot; Markers/Traces: 3D VOF + SE(3) SDF Cut-Cells</span>
          <span>M = 150.0 kg</span>
        </div>
      </div>

      <div class="card">
        <div class="viz-header">
          <div class="viz-title">3D 6-DOF Basin / Wave-Tank VOF + Rotated Hull &chi; &amp; 50 Hz Motion Traces</div>
          <div class="viz-controls" style="display:flex; gap:0.35rem; flex-wrap:wrap;">
            <select id="sk-case-sel" style="font-size:0.76rem; padding:0.18rem 0.35rem; border-radius:6px; border:1px solid #cbd5e1;">
              <option value="6dof_wigley_quartering_135" selected>6-DOF Quartering &beta;=135&deg; &middot; Wigley IV (All 6 DOFs)</option>
              <option value="6dof_wigley_beam_90">6-DOF Beam &beta;=90&deg; &middot; Wigley IV (Roll RAO 3.41)</option>
              <option value="6dof_chine_beam_90">6-DOF Beam &beta;=90&deg; &middot; Hard-Chine (&minus;61.6% Roll)</option>
              <option value="6dof_wigley_head_180">6-DOF Head &beta;=180&deg; &middot; Wigley IV (Basin)</option>
              <option value="roll_decay_wigley">6-DOF Roll Decay &phi;&#8320;=10&deg; &middot; Wigley IV (&zeta;=4.3%)</option>
              <option value="roll_decay_chine">6-DOF Roll Decay &phi;&#8320;=10&deg; &middot; Hard-Chine (&zeta;=8.2%)</option>
              <option value="wigley_1.00">2-DOF Head &middot; Wigley IV &lambda;/L=1.00 (Peak &sigma;_AW)</option>
              <option value="wigley_1.25">2-DOF Head &middot; Wigley IV &lambda;/L=1.25</option>
              <option value="chine_1.25">2-DOF Head &middot; Hard-Chine &lambda;/L=1.25 (&minus;44% &Delta;R)</option>
            </select>
            <select id="sk-view-sel" style="font-size:0.76rem; padding:0.18rem 0.35rem; border-radius:6px; border:1px solid #cbd5e1;">
              <option value="xy" selected>Top-Down Wave &eta;(x,y) &amp; 6-DOF Waterline</option>
              <option value="yz">Transverse Midship y&ndash;z Roll &amp; Beam Waves</option>
              <option value="xz">Centerplane x&ndash;z VOF &amp; Cut-Cell Hull</option>
              <option value="trace">50 Hz 6-DOF / Roll-Decay Time Traces</option>
            </select>
          </div>
        </div>
        <canvas id="sk-wave-canvas" class="physics-canvas" width="590" height="390"></canvas>
        <div class="viz-footer">
          <span>6.4&times;3.2 m 6-DOF basin (163,840 cells) &amp; 8.0&times;1.6 m tank &middot; 6-DOF C99/Metal parity: 3.99&times;10<sup>&minus;3</sup> Pa</span>
          <span id="sk-wave-readout">Hover wave basin to inspect (&eta;, &alpha;, &chi;, |U|)</span>
        </div>
      </div>
    </div>

    <div class="tab-bar" data-tab-group="seakeeping" style="margin-top:1.25rem;">
      <button class="tab-btn active" onclick="switchTab('seakeeping', 'lam', this)">Current seakeeping.lam ({len(sk_lam_src.splitlines())} Lines, Laminate v2)</button>
      <button class="tab-btn" onclick="switchTab('seakeeping', 'metal', this)">Compiled Metal Shader: generated_seakeeping_pipeline.metal ({len(sk_metal_lines):,} lines)</button>
    </div>

    <div class="tab-panel active" data-tab-panel="seakeeping:lam">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">lam_seakeeping/seakeeping.lam &mdash; Current Laminate v2 SE(3) Hull SDF Cut-Cells + 3D CICSAM VOF + 6-DOF Brinkman FSI</span>
          <span class="meta-tag emerald">{len(sk_lam_src.splitlines())} Lines &middot; {n_sk_kernels}/{n_sk_kernels} Kernels Pass VM + C99</span>
        </div>
        <pre class="code-body" style="max-height:420px; overflow-y:auto;">{hl_lam(sk_lam_src)}</pre>
      </div>
    </div>

    <div class="tab-panel" data-tab-panel="seakeeping:metal">
      <div class="code-pane">
        <div class="code-head">
          <span class="lang-tag">Compiled Apple Metal Shader (Current Source) &middot; lam_seakeeping/generated_seakeeping_pipeline.metal ({len(sk_metal_lines):,} lines, Excerpt)</span>
          <span class="meta-tag">102k&ndash;164k GPU threads &times; 26 dispatches/step &middot; 9.81&ndash;15.10 ms/step on Apple M1 GPU (277&ndash;282 MDUPS)</span>
        </div>
        <pre class="code-body">{hl_c_like(_metal_kernel_excerpt(sk_metal_lines, "sk0_sdf_hull", "    // ... [Hoisted SO(3) quaternion SDF smoothstep, 3D CICSAM-MULES, 18 Heavy-Ball p_rgh sweeps & 6-DOF Brinkman FSI] ...", head=56, tail=24), METAL_KW, METAL_FN)}</pre>
      </div>
    </div>
  </section>
{SUITE_DEMOS_HTML}

  <div class="doc-bridge">
    <div>
      <div class="eyebrow" style="margin-bottom:0.55rem;">Back to Part I &middot; Language &amp; Symbolic Compiler</div>
      <h3>How Do Compact Point-Free Corpora (876&ndash;2,501 Tokens) Compile Into Zero-Spill Metal Kernels?</h3>
      <p>
        Explore <strong>Part I</strong> for a ground-up tour of Laminate&rsquo;s 7 zero-SSA routing sigils,
        <code style="color:#7dd3fc;">SymVal</code> compile-time tuple unboxing, algebraic source-to-source reverse-mode AD
        (<code style="color:#6ee7b7;">./lam grad</code>), and the deterministic <code style="color:#fcd34d;">W<sub>dyn</sub></code>
        agent co-design loop.
      </p>
    </div>
    <a class="cta-btn" href="https://github.com/electricshipwrights/laminate">&larr; Laminate Language &amp; Compiler Repo</a>
  </div>

</main>

<footer>
  <div class="container">
    <strong>Laminate</strong> (<code class="inline">.lam</code>) &mdash; Part II: 3D Hydrodynamics &amp; CFD Experiments &middot;
    <a href="https://github.com/electricshipwrights/laminate" style="color:var(--accent); font-weight:600; text-decoration:none;">&larr; Laminate Language, Symbolic Compiler &amp; Reverse-Mode AD</a>
  </div>
</footer>

<script src="dambreak_3d_meshes.js"></script>
<script>
// Tab switcher for code showcases
function switchTab(group, name, btn) {{
  document.querySelectorAll('[data-tab-group="' + group + '"] .tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('[data-tab-panel^="' + group + ':"]').forEach(p => {{
    p.classList.toggle('active', p.getAttribute('data-tab-panel') === group + ':' + name);
  }});
}}

// Real Apple M1 Metal GPU 64x64 Kelvin Wake Field (zeta in mm, x in [-4, 24] m, y in [0, 10] m)
const WAKE_NX = 64, WAKE_NY = 64;
const WAKE_X0 = -4.0, WAKE_X1 = 24.0;
const WAKE_Y_MAX = 10.0;
const ZETA_MM = {json.dumps(zeta_4096, separators=(",", ":"))};

// Real 1,024-mode Havelock Wave-Resistance Spectrum (subsampled 2x -> 512 points)
const SPEC_SIGMA = {json.dumps(spec_sigmas, separators=(",", ":"))};
const SPEC_DRW   = {json.dumps(spec_drw, separators=(",", ":"))};

function sampleWakeMM(x, absY) {{
  const fx = Math.max(0, Math.min(WAKE_NX - 1.0001, ((x - WAKE_X0) / (WAKE_X1 - WAKE_X0)) * (WAKE_NX - 1)));
  const fy = Math.max(0, Math.min(WAKE_NY - 1.0001, (absY / WAKE_Y_MAX) * (WAKE_NY - 1)));
  const ix = Math.floor(fx), iy = Math.floor(fy);
  const tx = fx - ix, ty = fy - iy;
  const i00 = ZETA_MM[ix * WAKE_NY + iy];
  const i10 = ZETA_MM[(ix + 1) * WAKE_NY + iy];
  const i01 = ZETA_MM[ix * WAKE_NY + (iy + 1)];
  const i11 = ZETA_MM[(ix + 1) * WAKE_NY + (iy + 1)];
  return (1 - tx) * ((1 - ty) * i00 + ty * i01) + tx * ((1 - ty) * i10 + ty * i11);
}}

// Diverging ocean-wave colormap (-20.5 mm -> +36.5 mm, centered at 0 mm)
function wakeColorRGB(zmm) {{
  if (zmm < 0) {{
    const t = Math.min(1, Math.max(0, -zmm / 20.5));
    if (t < 0.45) {{
      const u = t / 0.45;
      return [
        Math.round(241 + u * (14 - 241)),
        Math.round(245 + u * (145 - 245)),
        Math.round(249 + u * (212 - 249))
      ];
    }} else {{
      const u = (t - 0.45) / 0.55;
      return [
        Math.round(14 + u * (8 - 14)),
        Math.round(145 + u * (47 - 145)),
        Math.round(212 + u * (73 - 212))
      ];
    }}
  }} else {{
    const t = Math.min(1, Math.max(0, zmm / 36.5));
    if (t < 0.45) {{
      const u = t / 0.45;
      return [
        Math.round(241 + u * (245 - 241)),
        Math.round(245 + u * (158 - 245)),
        Math.round(249 + u * (11 - 249))
      ];
    }} else {{
      const u = (t - 0.45) / 0.55;
      return [
        Math.round(245 + u * (185 - 245)),
        Math.round(158 + u * (28 - 158)),
        Math.round(11 + u * (28 - 11))
      ];
    }}
  }}
}}

function renderWakeCanvas() {{
  const canvas = document.getElementById('wake-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const padL = 46, padR = 16, padT = 16, padB = 34;
  const pw = W - padL - padR, ph = H - padT - padB;

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);

  const img = ctx.createImageData(pw, ph);
  const data = img.data;
  for (let py = 0; py < ph; py++) {{
    const yPhys = WAKE_Y_MAX * (1 - 2 * (py / (ph - 1)));
    const absY = Math.abs(yPhys);
    for (let px = 0; px < pw; px++) {{
      const xPhys = WAKE_X0 + (WAKE_X1 - WAKE_X0) * (px / (pw - 1));
      const z = sampleWakeMM(xPhys, absY);
      const rgb = wakeColorRGB(z);
      const off = (py * pw + px) * 4;
      data[off] = rgb[0];
      data[off + 1] = rgb[1];
      data[off + 2] = rgb[2];
      data[off + 3] = 255;
    }}
  }}
  ctx.putImageData(img, padL, padT);

  const xToPx = x => padL + ((x - WAKE_X0) / (WAKE_X1 - WAKE_X0)) * pw;
  const yToPy = y => padT + ((WAKE_Y_MAX - y) / (2 * WAKE_Y_MAX)) * ph;

  ctx.save();
  ctx.strokeStyle = 'rgba(15, 23, 42, 0.25)';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(padL, yToPy(0));
  ctx.lineTo(padL + pw, yToPy(0));
  ctx.stroke();
  ctx.restore();

  if (document.getElementById('toggle-cusp').checked) {{
    const tanKelvin = 1.0 / Math.sqrt(8.0);
    const xOrigin = 0.5;
    const dxMax = WAKE_X1 - xOrigin;
    ctx.save();
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.72)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    [-1, 1].forEach(sgn => {{
      ctx.beginPath();
      ctx.moveTo(xToPx(xOrigin), yToPy(0));
      ctx.lineTo(xToPx(WAKE_X1), yToPy(sgn * dxMax * tanKelvin));
      ctx.stroke();
    }});
    ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
    ctx.font = '600 11px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.fillText('19.47° Kelvin cusp', xToPx(15.2), yToPy(5.8));
    ctx.restore();
  }}

  if (document.getElementById('toggle-hull').checked) {{
    ctx.save();
    ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i <= 32; i++) {{
      const u = i / 32;
      const x = u * 8.0;
      const b = 0.95 * Math.sin(0.5 * Math.PI * (1.0 - 0.82 * u * u));
      const px = xToPx(x), py = yToPy(b);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    for (let i = 32; i >= 0; i--) {{
      const u = i / 32;
      const x = u * 8.0;
      const b = -0.95 * Math.sin(0.5 * Math.PI * (1.0 - 0.82 * u * u));
      ctx.lineTo(xToPx(x), yToPy(b));
    }}
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2.4;
    [2.76, 6.26].forEach(xf => {{
      ctx.beginPath();
      ctx.moveTo(xToPx(xf), yToPy(-0.85));
      ctx.lineTo(xToPx(xf), yToPy(0.85));
      ctx.stroke();
    }});
    ctx.restore();
  }}

  ctx.strokeStyle = '#475569';
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, pw, ph);

  ctx.fillStyle = '#cbd5e1';
  ctx.font = '11px "JetBrains Mono", Menlo, monospace';
  ctx.textAlign = 'center';
  for (let x = -4; x <= 24; x += 4) {{
    const px = xToPx(x);
    ctx.fillText(x + 'm', px, H - 12);
  }}
  ctx.textAlign = 'right';
  for (let y = -10; y <= 10; y += 5) {{
    const py = yToPy(y);
    ctx.fillText((y > 0 ? '+' : '') + y + 'm', padL - 6, py + 4);
  }}
}}

function renderSpectrumCanvas() {{
  const canvas = document.getElementById('spec-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const padL = 50, padR = 16, padT = 20, padB = 34;
  const pw = W - padL - padR, ph = H - padT - padB;

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);

  const maxSig = 8.0;
  let maxY = 0;
  for (let i = 0; i < SPEC_DRW.length; i++) {{
    if (SPEC_SIGMA[i] <= maxSig && SPEC_DRW[i] > maxY) maxY = SPEC_DRW[i];
  }}
  maxY *= 1.08;

  const sToPx = s => padL + (s / maxSig) * pw;
  const vToPy = v => padT + ph - (v / maxY) * ph;

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {{
    const py = padT + (g / 4) * ph;
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
  }}

  const grad = ctx.createLinearGradient(0, padT, 0, padT + ph);
  grad.addColorStop(0, 'rgba(56, 189, 248, 0.50)');
  grad.addColorStop(1, 'rgba(56, 189, 248, 0.02)');

  ctx.beginPath();
  ctx.moveTo(sToPx(0), vToPy(0));
  for (let i = 0; i < SPEC_SIGMA.length; i++) {{
    if (SPEC_SIGMA[i] > maxSig) break;
    ctx.lineTo(sToPx(SPEC_SIGMA[i]), vToPy(SPEC_DRW[i]));
  }}
  ctx.lineTo(sToPx(maxSig), vToPy(0));
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  for (let i = 0; i < SPEC_SIGMA.length; i++) {{
    if (SPEC_SIGMA[i] > maxSig) break;
    const px = sToPx(SPEC_SIGMA[i]), py = vToPy(SPEC_DRW[i]);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }}
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.strokeStyle = '#475569';
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, pw, ph);

  ctx.fillStyle = '#cbd5e1';
  ctx.font = '11px "JetBrains Mono", Menlo, monospace';
  ctx.textAlign = 'center';
  for (let s = 0; s <= 8; s += 2) {{
    ctx.fillText('σ=' + s, sToPx(s), H - 12);
  }}
  ctx.textAlign = 'right';
  for (let g = 0; g <= 4; g++) {{
    const val = maxY * (1 - g / 4);
    ctx.fillText(val.toFixed(0) + ' N', padL - 6, padT + (g / 4) * ph + 4);
  }}
}}

document.getElementById('toggle-cusp').addEventListener('change', renderWakeCanvas);
document.getElementById('toggle-hull').addEventListener('change', renderWakeCanvas);

const wakeCanvas = document.getElementById('wake-canvas');
wakeCanvas.addEventListener('mousemove', e => {{
  const rect = wakeCanvas.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (wakeCanvas.width / rect.width);
  const cy = (e.clientY - rect.top) * (wakeCanvas.height / rect.height);
  const padL = 46, padR = 16, padT = 16, padB = 34;
  const pw = wakeCanvas.width - padL - padR, ph = wakeCanvas.height - padT - padB;
  if (cx < padL || cx > padL + pw || cy < padT || cy > padT + ph) return;
  const x = WAKE_X0 + ((cx - padL) / pw) * (WAKE_X1 - WAKE_X0);
  const y = WAKE_Y_MAX * (1 - 2 * ((cy - padT) / ph));
  const z = sampleWakeMM(x, Math.abs(y));
  document.getElementById('wake-readout').textContent =
    'x = ' + x.toFixed(2) + ' m, y = ' + (y >= 0 ? '+' : '') + y.toFixed(2) + ' m → ζ = ' + (z >= 0 ? '+' : '') + z.toFixed(2) + ' mm';
}});

renderWakeCanvas();
renderSpectrumCanvas();

// =========================================================================
// Section 7: Reverse-Mode AD & 3D Wave-Cancellation Hull Optimization Plots
// =========================================================================
const AD_OPT = {json.dumps(ad_opt, separators=(",", ":"))};

function sampleADWakeMM(grid2d, xs, ys, x, absY) {{
  const nx = xs.length, ny = ys.length;
  const x0 = xs[0], x1 = xs[nx - 1], yMax = ys[ny - 1];
  const fx = Math.max(0, Math.min(nx - 1.0001, ((x - x0) / (x1 - x0)) * (nx - 1)));
  const fy = Math.max(0, Math.min(ny - 1.0001, (absY / yMax) * (ny - 1)));
  const ix = Math.floor(fx), iy = Math.floor(fy);
  const tx = fx - ix, ty = fy - iy;
  const v00 = grid2d[ix][iy] * 1000.0;
  const v10 = grid2d[ix + 1][iy] * 1000.0;
  const v01 = grid2d[ix][iy + 1] * 1000.0;
  const v11 = grid2d[ix + 1][iy + 1] * 1000.0;
  return (1 - tx) * ((1 - ty) * v00 + ty * v01) + tx * ((1 - ty) * v10 + ty * v11);
}}

function renderADWakeCanvas() {{
  const canvas = document.getElementById('ad-wake-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const padL = 46, padR = 16, padT = 16, padB = 32;
  const pw = W - padL - padR, ph = H - padT - padB;
  const mode = document.getElementById('ad-wake-mode').value;
  const xs = AD_OPT.wake_initial.xs, ys = AD_OPT.wake_initial.ys;
  const x0 = xs[0], x1 = xs[xs.length - 1], yMax = ys[ys.length - 1];

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);
  const img = ctx.createImageData(pw, ph);
  const data = img.data;
  for (let py = 0; py < ph; py++) {{
    const yPhys = yMax * (1 - 2 * (py / (ph - 1)));
    const absY = Math.abs(yPhys);
    for (let px = 0; px < pw; px++) {{
      const xPhys = x0 + (x1 - x0) * (px / (pw - 1));
      const zInit = sampleADWakeMM(AD_OPT.wake_initial.zeta, xs, ys, xPhys, absY);
      const zOpt  = sampleADWakeMM(AD_OPT.wake_optimized.zeta, xs, ys, xPhys, absY);
      const val = (mode === 'init') ? zInit : ((mode === 'opt') ? zOpt : (zOpt - zInit) * 1.8);
      const rgb = wakeColorRGB(val);
      const off = (py * pw + px) * 4;
      data[off] = rgb[0]; data[off + 1] = rgb[1]; data[off + 2] = rgb[2]; data[off + 3] = 255;
    }}
  }}
  ctx.putImageData(img, padL, padT);

  const xToPx = x => padL + ((x - x0) / (x1 - x0)) * pw;
  const yToPy = y => padT + ((yMax - y) / (2 * yMax)) * ph;

  const hx = AD_OPT.hull_curves.x;
  const wl0 = AD_OPT.hull_curves.waterline_y_init;
  const wl1 = AD_OPT.hull_curves.waterline_y_opt;

  function drawHullWL(wlArr, stroke, dash, fill) {{
    ctx.save();
    if (dash) ctx.setLineDash(dash);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < hx.length; i++) {{
      const px = xToPx(hx[i]), py = yToPy(wlArr[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    for (let i = hx.length - 1; i >= 0; i--) {{
      ctx.lineTo(xToPx(hx[i]), yToPy(-wlArr[i]));
    }}
    ctx.closePath();
    if (fill) {{ ctx.fillStyle = fill; ctx.fill(); }}
    ctx.stroke();
    ctx.restore();
  }}
  drawHullWL(wl1, '#10b981', null, 'rgba(15, 23, 42, 0.80)');
  drawHullWL(wl0, '#38bdf8', [4, 3], null);

  ctx.strokeStyle = '#475569';
  ctx.strokeRect(padL, padT, pw, ph);
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '11px "JetBrains Mono", Menlo, monospace';
  ctx.textAlign = 'center';
  for (let x = 0; x <= 20; x += 4) ctx.fillText(x + 'm', xToPx(x), H - 10);
  ctx.textAlign = 'right';
  [-8, -4, 0, 4, 8].forEach(y => ctx.fillText((y > 0 ? '+' : '') + y + 'm', padL - 6, yToPy(y) + 4));
}}

function renderADOptCanvas() {{
  const canvas = document.getElementById('ad-opt-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);

  const padL = 52, padR = 16;
  const tTop = 18, hTop = 135;
  const pw = W - padL - padR;
  const hist = AD_OPT.history;
  const maxIt = hist[hist.length - 1].iter;
  const rwMin = 25.0, rwMax = 42.0;

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
  for (let g = 0; g <= 3; g++) {{
    const py = tTop + (g / 3) * hTop;
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
  }}
  ctx.beginPath();
  hist.forEach((pt, idx) => {{
    const px = padL + (pt.iter / Math.max(1, maxIt)) * pw;
    const py = tTop + hTop - ((pt.r_wave - rwMin) / (rwMax - rwMin)) * hTop;
    if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }});
  ctx.strokeStyle = '#34d399';
  ctx.lineWidth = 2.4;
  ctx.stroke();

  hist.forEach(pt => {{
    const px = padL + (pt.iter / Math.max(1, maxIt)) * pw;
    const py = tTop + hTop - ((pt.r_wave - rwMin) / (rwMax - rwMin)) * hTop;
    ctx.fillStyle = '#6ee7b7';
    ctx.beginPath(); ctx.arc(px, py, 3.0, 0, 2 * Math.PI); ctx.fill();
  }});
  ctx.strokeStyle = '#475569';
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, tTop, pw, hTop);
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '10.5px "JetBrains Mono", Menlo, monospace';
  ctx.textAlign = 'right';
  [40, 34, 28].forEach(v => {{
    const py = tTop + hTop - ((v - rwMin) / (rwMax - rwMin)) * hTop;
    ctx.fillText(v + ' N', padL - 6, py + 3);
  }});
  ctx.textAlign = 'left';
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('R_W: 40.19 N → 28.80 N (-28.35%, exact V_half = 1.7775 m³)', padL + 8, tTop + 15);

  const tBot = 186, hBot = 142;
  const hx = AD_OPT.hull_curves.x;
  const wl0 = AD_OPT.hull_curves.waterline_y_init;
  const wl1 = AD_OPT.hull_curves.waterline_y_opt;
  const ch0 = AD_OPT.hull_curves.submerged_cheek_y_init;
  const ch1 = AD_OPT.hull_curves.submerged_cheek_y_opt;
  const yMaxB = 1.22;

  for (let g = 0; g <= 3; g++) {{
    const py = tBot + (g / 3) * hBot;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
  }}
  function plotBeam(arr, color, dash) {{
    ctx.save();
    if (dash) ctx.setLineDash(dash);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    for (let i = 0; i < hx.length; i++) {{
      const px = padL + (hx[i] / 8.0) * pw;
      const py = tBot + hBot - (arr[i] / yMaxB) * hBot;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.stroke();
    ctx.restore();
  }}
  plotBeam(wl0, '#38bdf8', [5, 4]);
  plotBeam(wl1, '#34d399', null);
  plotBeam(ch0, '#94a3b8', [3, 3]);
  plotBeam(ch1, '#fbbf24', null);

  ctx.strokeStyle = '#475569';
  ctx.strokeRect(padL, tBot, pw, hBot);
  ctx.fillStyle = '#cbd5e1';
  ctx.textAlign = 'right';
  [1.0, 0.5, 0.0].forEach(v => {{
    const py = tBot + hBot - (v / yMaxB) * hBot;
    ctx.fillText(v.toFixed(1) + 'm', padL - 6, py + 3);
  }});
  ctx.textAlign = 'center';
  [0, 2, 4, 6, 8].forEach(x => ctx.fillText('x=' + x + 'm', padL + (x / 8.0) * pw, H - 10));
  ctx.textAlign = 'left';
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('WL y(x): base (cyan) vs opt (green) · Bilge: opt (amber)', padL + 8, tBot + 15);
}}

document.getElementById('ad-wake-mode').addEventListener('change', renderADWakeCanvas);
const adWakeCanvas = document.getElementById('ad-wake-canvas');
adWakeCanvas.addEventListener('mousemove', e => {{
  const rect = adWakeCanvas.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (adWakeCanvas.width / rect.width);
  const cy = (e.clientY - rect.top) * (adWakeCanvas.height / rect.height);
  const padL = 46, padR = 16, padT = 16, padB = 32;
  const pw = adWakeCanvas.width - padL - padR, ph = adWakeCanvas.height - padT - padB;
  if (cx < padL || cx > padL + pw || cy < padT || cy > padT + ph) return;
  const xs = AD_OPT.wake_initial.xs, ys = AD_OPT.wake_initial.ys;
  const x = xs[0] + ((cx - padL) / pw) * (xs[xs.length - 1] - xs[0]);
  const y = ys[ys.length - 1] * (1 - 2 * ((cy - padT) / ph));
  const z0 = sampleADWakeMM(AD_OPT.wake_initial.zeta, xs, ys, x, Math.abs(y));
  const z1 = sampleADWakeMM(AD_OPT.wake_optimized.zeta, xs, ys, x, Math.abs(y));
  document.getElementById('ad-wake-readout').textContent =
    'x=' + x.toFixed(1) + 'm, y=' + y.toFixed(1) + 'm → ζ_base=' + z0.toFixed(1) + 'mm, ζ_opt=' + z1.toFixed(1) + 'mm';
}});
renderADWakeCanvas();
renderADOptCanvas();

// =========================================================================
// Section 8: 3D GPU LBM D3Q19 + Spalart-Allmaras URANS Interactive Slices
// =========================================================================
const URANS = {json.dumps(urans_sim, separators=(",", ":"))};

function viridisLikeRGB(t) {{
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.33) {{
    const u = c / 0.33;
    return [Math.round(15 + u * (30 - 15)), Math.round(23 + u * (115 - 23)), Math.round(52 + u * (165 - 52))];
  }} else if (c < 0.66) {{
    const u = (c - 0.33) / 0.33;
    return [Math.round(30 + u * (52 - 30)), Math.round(115 + u * (205 - 115)), Math.round(165 + u * (135 - 165))];
  }} else {{
    const u = (c - 0.66) / 0.34;
    return [Math.round(52 + u * (251 - 52)), Math.round(205 + u * (191 - 205)), Math.round(135 + u * (36 - 135))];
  }}
}}

function vortColorRGB(v, vmax) {{
  const t = Math.max(-1, Math.min(1, v / vmax));
  if (t < 0) {{
    const u = -t;
    return [Math.round(241 * (1 - u) + 14 * u), Math.round(245 * (1 - u) + 116 * u), Math.round(249 * (1 - u) + 214 * u)];
  }} else {{
    const u = t;
    return [Math.round(241 * (1 - u) + 220 * u), Math.round(245 * (1 - u) + 38 * u), Math.round(249 * (1 - u) + 38 * u)];
  }}
}}

function bilerpGrid(grid, n1, n2, f1, f2) {{
  const c1 = Math.max(0, Math.min(n1 - 1.0001, f1));
  const c2 = Math.max(0, Math.min(n2 - 1.0001, f2));
  const i1 = Math.floor(c1), i2 = Math.floor(c2);
  const t1 = c1 - i1, t2 = c2 - i2;
  return (1 - t1) * ((1 - t2) * grid[i1][i2] + t2 * grid[i1][i2 + 1]) +
         t1 * ((1 - t2) * grid[i1 + 1][i2] + t2 * grid[i1 + 1][i2 + 1]);
}}

function renderURANSCanvases() {{
  const mode = document.getElementById('urans-field-mode').value;

  const midC = document.getElementById('urans-mid-canvas');
  if (midC) {{
    const ctx = midC.getContext('2d');
    const W = midC.width, H = midC.height;
    const padL = 44, padR = 16, padT = 16, padB = 32;
    const pw = W - padL - padR, ph = H - padT - padB;
    ctx.fillStyle = '#0b1120'; ctx.fillRect(0, 0, W, H);

    const ms = URANS.midspan_slice;
    const grid = (mode === 'speed') ? ms.speed_ratio : ((mode === 'eddy') ? ms.eddy_visc_ratio : ms.vorticity_y);
    const img = ctx.createImageData(pw, ph);
    const data = img.data;
    for (let py = 0; py < ph; py++) {{
      const fz = (1 - py / (ph - 1)) * (ms.nz - 1);
      const izNear = Math.round(fz);
      for (let px = 0; px < pw; px++) {{
        const fx = (px / (pw - 1)) * (ms.nx - 1);
        const ixNear = Math.round(fx);
        let rgb;
        if (ms.solid[ixNear][izNear]) {{
          rgb = [226, 232, 240];
        }} else {{
          const val = bilerpGrid(grid, ms.nx, ms.nz, fx, fz);
          if (mode === 'speed') rgb = viridisLikeRGB(val / 1.35);
          else if (mode === 'eddy') rgb = viridisLikeRGB(Math.log10(1 + Math.max(0, val)) / 3.85);
          else rgb = vortColorRGB(val, 12.0);
        }}
        const off = (py * pw + px) * 4;
        data[off] = rgb[0]; data[off + 1] = rgb[1]; data[off + 2] = rgb[2]; data[off + 3] = 255;
      }}
    }}
    ctx.putImageData(img, padL, padT);
    ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#cbd5e1'; ctx.font = '11px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    [0, 24, 48, 72, 95].forEach(x => ctx.fillText('x=' + x, padL + (x / 95) * pw, H - 10));
    ctx.textAlign = 'right';
    [0, 16, 32, 47].forEach(z => ctx.fillText('z=' + z, padL - 6, padT + (1 - z / 47) * ph + 4));
  }}

  const wkC = document.getElementById('urans-wake-canvas');
  if (wkC) {{
    const ctx = wkC.getContext('2d');
    const W = wkC.width, H = wkC.height;
    const padL = 44, padR = 16, padT = 16, padB = 32;
    const pw = W - padL - padR, ph = H - padT - padB;
    ctx.fillStyle = '#0b1120'; ctx.fillRect(0, 0, W, H);

    const cs = URANS.crosswake_slice;
    const grid = (mode === 'speed') ? cs.speed_ratio : ((mode === 'eddy') ? cs.eddy_visc_ratio : cs.vorticity_x);
    const img = ctx.createImageData(pw, ph);
    const data = img.data;
    for (let py = 0; py < ph; py++) {{
      const fz = (1 - py / (ph - 1)) * (cs.nz - 1);
      const izN = Math.round(fz);
      for (let px = 0; px < pw; px++) {{
        const fy = (px / (pw - 1)) * (cs.ny - 1);
        const iyN = Math.round(fy);
        const val = bilerpGrid(grid, cs.ny, cs.nz, fy, fz);
        let rgb;
        if (mode === 'speed') rgb = viridisLikeRGB(val / 1.35);
        else if (mode === 'eddy') rgb = viridisLikeRGB(Math.log10(1 + Math.max(0, val)) / 3.85);
        else rgb = vortColorRGB(val, 6.0);
        if (cs.foil_strut_silhouette[iyN][izN]) {{
          rgb = [Math.round(rgb[0] * 0.72 + 70), Math.round(rgb[1] * 0.72 + 70), Math.round(rgb[2] * 0.72 + 70)];
        }}
        const off = (py * pw + px) * 4;
        data[off] = rgb[0]; data[off + 1] = rgb[1]; data[off + 2] = rgb[2]; data[off + 3] = 255;
      }}
    }}
    ctx.putImageData(img, padL, padT);
    ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#cbd5e1'; ctx.font = '11px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    [0, 12, 24, 36, 47].forEach(y => ctx.fillText('y=' + y, padL + (y / 47) * pw, H - 10));
    ctx.textAlign = 'right';
    [0, 16, 32, 47].forEach(z => ctx.fillText('z=' + z, padL - 6, padT + (1 - z / 47) * ph + 4));
  }}
}}

document.getElementById('urans-field-mode').addEventListener('change', renderURANSCanvases);
const uMidC = document.getElementById('urans-mid-canvas');
uMidC.addEventListener('mousemove', e => {{
  const rect = uMidC.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (uMidC.width / rect.width);
  const cy = (e.clientY - rect.top) * (uMidC.height / rect.height);
  const padL = 44, padR = 16, padT = 16, padB = 32;
  const pw = uMidC.width - padL - padR, ph = uMidC.height - padT - padB;
  if (cx < padL || cx > padL + pw || cy < padT || cy > padT + ph) return;
  const ms = URANS.midspan_slice;
  const ix = Math.min(ms.nx - 1, Math.max(0, Math.round(((cx - padL) / pw) * (ms.nx - 1))));
  const iz = Math.min(ms.nz - 1, Math.max(0, Math.round((1 - (cy - padT) / ph) * (ms.nz - 1))));
  if (ms.solid[ix][iz]) {{
    document.getElementById('urans-mid-readout').textContent = '(x=' + ix + ', z=' + iz + ') → Solid NACA-4415 Hydrofoil';
  }} else {{
    document.getElementById('urans-mid-readout').textContent =
      '(x=' + ix + ', z=' + iz + ') → |u|/U∞=' + ms.speed_ratio[ix][iz].toFixed(2) +
      ', ω_y=' + ms.vorticity_y[ix][iz].toFixed(1) + ', ν_t/ν_0=' + ms.eddy_visc_ratio[ix][iz].toFixed(0) + '×';
  }}
}});
const uWkC = document.getElementById('urans-wake-canvas');
uWkC.addEventListener('mousemove', e => {{
  const rect = uWkC.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (uWkC.width / rect.width);
  const cy = (e.clientY - rect.top) * (uWkC.height / rect.height);
  const padL = 44, padR = 16, padT = 16, padB = 32;
  const pw = uWkC.width - padL - padR, ph = uWkC.height - padT - padB;
  if (cx < padL || cx > padL + pw || cy < padT || cy > padT + ph) return;
  const cs = URANS.crosswake_slice;
  const iy = Math.min(cs.ny - 1, Math.max(0, Math.round(((cx - padL) / pw) * (cs.ny - 1))));
  const iz = Math.min(cs.nz - 1, Math.max(0, Math.round((1 - (cy - padT) / ph) * (cs.nz - 1))));
  document.getElementById('urans-wake-readout').textContent =
    '(y=' + iy + ', z=' + iz + ') → |u|/U∞=' + cs.speed_ratio[iy][iz].toFixed(2) +
    ', ω_x=' + cs.vorticity_x[iy][iz].toFixed(1) + ', ν_t/ν_0=' + cs.eddy_visc_ratio[iy][iz].toFixed(0) + '×';
}});
renderURANSCanvases();

// =========================================================================
// Section 9: 3D Two-Phase Free-Surface interFoam Interactive Visualizations
// =========================================================================
const IF_DB  = {json.dumps(if_dambreak_viz, separators=(",", ":"))};
const IF_TOW = {json.dumps(if_towing_viz, separators=(",", ":"))};

function twoPhaseRGB(alpha, spdNorm) {{
  const a = Math.max(0, Math.min(1, alpha));
  const s = Math.max(0, Math.min(1, spdNorm));
  const airR = 13 + s * 35,  airG = 20 + s * 42,  airB = 38 + s * 58;
  const watR = 10 + s * 65,  watG = 105 + s * 130, watB = 185 + s * 68;
  const foam = Math.max(0, 1.0 - Math.abs(a - 0.5) / 0.22) * 0.55;
  const r = airR * (1 - a) + watR * a;
  const g = airG * (1 - a) + watG * a;
  const b = airB * (1 - a) + watB * a;
  return [
    Math.min(255, Math.round(r * (1 - foam) + 248 * foam)),
    Math.min(255, Math.round(g * (1 - foam) + 250 * foam)),
    Math.min(255, Math.round(b * (1 - foam) + 252 * foam)),
  ];
}}

function renderInterFoamDamBreak() {{
  const canvas = document.getElementById('if-dambreak-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);

  const snapKey = document.getElementById('if-db-snap').value;
  const sl = IF_DB.slices[snapKey];
  const nx = IF_DB.grid.nx, nz = IF_DB.grid.nz;

  const padL = 46, padR = 16, topT = 14, topH = 178;
  const pw = W - padL - padR;
  const img = ctx.createImageData(pw, topH);
  const data = img.data;
  for (let py = 0; py < topH; py++) {{
    const fz = (1 - py / (topH - 1)) * (nz - 1);
    const izN = Math.round(fz);
    for (let px = 0; px < pw; px++) {{
      const fx = (px / (pw - 1)) * (nx - 1);
      const ixN = Math.round(fx);
      let rgb;
      if (sl.solid[ixN][izN]) {{
        rgb = [203, 213, 225];
      }} else {{
        const a = bilerpGrid(sl.alpha, nx, nz, fx, fz);
        const spd = bilerpGrid(sl.speed, nx, nz, fx, fz);
        rgb = twoPhaseRGB(a, spd / 3.8);
      }}
      const off = (py * pw + px) * 4;
      data[off] = rgb[0]; data[off + 1] = rgb[1]; data[off + 2] = rgb[2]; data[off + 3] = 255;
    }}
  }}
  ctx.putImageData(img, padL, topT);
  ctx.strokeStyle = '#475569';
  ctx.strokeRect(padL, topT, pw, topH);
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '10.5px "JetBrains Mono", Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('y=0.32m centerline (t=' + sl.t_sec.toFixed(3) + 's) · 3D Obstacle [0.90..1.06m]', padL + 8, topT + 14);
  ctx.textAlign = 'right';
  [0.0, 0.4, 0.8].forEach(zm => {{
    const py = topT + (1 - zm / 0.8) * topH;
    ctx.fillText(zm.toFixed(1) + 'm', padL - 5, py + 3);
  }});

  const botT = 216, botH = 124;
  const subW = Math.floor((pw - 38) / 2);

  const lx0 = padL;
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.15)';
  for (let g = 0; g <= 3; g++) {{
    const py = botT + (g / 3) * botH;
    ctx.beginPath(); ctx.moveTo(lx0, py); ctx.lineTo(lx0 + subW, py); ctx.stroke();
  }}
  const tMax = 2.2, xMin = 1.0, xMax = 2.9;
  const tToPx = ts => lx0 + (ts / tMax) * subW;
  const xToPy = xa => botT + botH - ((xa - xMin) / (xMax - xMin)) * botH;

  ctx.beginPath();
  let started = false;
  IF_DB.history.forEach(h => {{
    if (h.T_star > tMax) return;
    const px = tToPx(h.T_star), py = xToPy(h.X_front_over_a);
    if (!started) {{ ctx.moveTo(px, py); started = true; }} else ctx.lineTo(px, py);
  }});
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.2; ctx.stroke();

  IF_DB.martin_moyce.forEach(pt => {{
    if (pt.T_star > tMax) return;
    ctx.fillStyle = '#fbbf24';
    ctx.beginPath(); ctx.arc(tToPx(pt.T_star), xToPy(pt.X_over_a), 3.6, 0, 2 * Math.PI); ctx.fill();
  }});
  ctx.strokeStyle = '#475569'; ctx.lineWidth = 1; ctx.strokeRect(lx0, botT, subW, botH);
  ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'left';
  ctx.fillText('Surge X/a: Laminate (cyan) vs Exp (●)', lx0 + 6, botT + 14);
  ctx.textAlign = 'center';
  [0, 1, 2].forEach(ts => ctx.fillText('T*=' + ts, tToPx(ts), H - 10));

  const rx0 = padL + subW + 38;
  for (let g = 0; g <= 3; g++) {{
    const py = botT + (g / 3) * botH;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.15)';
    ctx.beginPath(); ctx.moveTo(rx0, py); ctx.lineTo(rx0 + subW, py); ctx.stroke();
  }}
  const fMax = 46.0, tEnd = 0.72;
  ctx.beginPath();
  IF_DB.history.forEach((h, i) => {{
    const px = rx0 + (h.t_sec / tEnd) * subW;
    const py = botT + botH - (Math.max(0, h.obstacle_fx_N) / fMax) * botH;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }});
  ctx.strokeStyle = '#34d399'; ctx.lineWidth = 2.2; ctx.stroke();
  const markX = rx0 + (sl.t_sec / tEnd) * subW;
  ctx.save(); ctx.strokeStyle = '#fbbf24'; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(markX, botT); ctx.lineTo(markX, botT + botH); ctx.stroke(); ctx.restore();

  ctx.strokeStyle = '#475569'; ctx.strokeRect(rx0, botT, subW, botH);
  ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'left';
  ctx.fillText('3D Obstacle Slamming Fx(t) [0..42 N]', rx0 + 6, botT + 14);
  ctx.textAlign = 'center';
  [0.0, 0.36, 0.72].forEach(tm => ctx.fillText(tm.toFixed(2) + 's', rx0 + (tm / tEnd) * subW, H - 10));
}}

function renderInterFoamTowing() {{
  const canvas = document.getElementById('if-towing-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const padL = 48, padR = 16, padT = 16, padB = 34;
  const pw = W - padL - padR, ph = H - padT - padB;
  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);

  const mode = document.getElementById('if-tow-mode').value;
  const dx = IF_TOW.grid.dx_m;

  if (mode === 'xz') {{
    const sl = IF_TOW.semispan_xz;
    const nx = sl.nx, nz = sl.nz;
    const img = ctx.createImageData(pw, ph);
    const data = img.data;
    for (let py = 0; py < ph; py++) {{
      const fz = (1 - py / (ph - 1)) * (nz - 1);
      const izN = Math.round(fz);
      for (let px = 0; px < pw; px++) {{
        const fx = (px / (pw - 1)) * (nx - 1);
        const ixN = Math.round(fx);
        let rgb;
        if (sl.solid[ixN][izN]) {{
          rgb = [226, 232, 240];
        }} else {{
          const a = bilerpGrid(sl.alpha, nx, nz, fx, fz);
          const sr = bilerpGrid(sl.speed_ratio, nx, nz, fx, fz);
          rgb = twoPhaseRGB(a, sr / 1.50);
        }}
        const off = (py * pw + px) * 4;
        data[off] = rgb[0]; data[off + 1] = rgb[1]; data[off + 2] = rgb[2]; data[off + 3] = 255;
      }}
    }}
    ctx.putImageData(img, padL, padT);
    const pyRef = padT + (1 - sl.z_ref_cell / (nz - 1)) * ph;
    ctx.save(); ctx.strokeStyle = 'rgba(251, 191, 36, 0.75)'; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(padL, pyRef); ctx.lineTo(padL + pw, pyRef); ctx.stroke(); ctx.restore();

    ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#e2e8f0'; ctx.font = '10.5px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillText('Semispan y=+0.26m · Amber dashed: undisturbed waterplane z=1.04m', padL + 8, padT + 15);
    ctx.textAlign = 'center';
    [0, 1, 2, 3, 3.8].forEach(xm => ctx.fillText(xm.toFixed(1) + 'm', padL + (xm / (nx * dx)) * pw, H - 11));
    ctx.textAlign = 'right';
    [0.0, 0.5, 1.0, 1.5, 1.9].forEach(zm => ctx.fillText(zm.toFixed(1) + 'm', padL - 5, padT + (1 - zm / (nz * dx)) * ph + 3));
  }} else {{
    const fs = IF_TOW.free_surface_xy;
    const nx = fs.nx, ny = fs.ny;
    const img = ctx.createImageData(pw, ph);
    const data = img.data;
    for (let py = 0; py < ph; py++) {{
      const fy = (1 - py / (ph - 1)) * (ny - 1);
      const iyN = Math.round(fy);
      for (let px = 0; px < pw; px++) {{
        const fx = (px / (pw - 1)) * (nx - 1);
        const ixN = Math.round(fx);
        let rgb;
        if (fs.strut_mask[ixN][iyN]) {{
          rgb = [226, 232, 240];
        }} else {{
          const eta = bilerpGrid(fs.eta_mm, nx, ny, fx, fy);
          rgb = wakeColorRGB(eta * 0.16);
          if (fs.foil_mask[ixN][iyN]) {{
            rgb = [Math.round(rgb[0] * 0.80 + 15), Math.round(rgb[1] * 0.80 + 45), Math.round(rgb[2] * 0.80 + 35)];
          }}
        }}
        const off = (py * pw + px) * 4;
        data[off] = rgb[0]; data[off + 1] = rgb[1]; data[off + 2] = rgb[2]; data[off + 3] = 255;
      }}
    }}
    ctx.putImageData(img, padL, padT);
    ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#0f172a'; ctx.font = '600 10.5px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillText('2D Free-Surface Elevation η(x,y) · White: piercing T-strut · Shaded: submerged foil', padL + 8, padT + 15);
    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'center';
    [0, 1, 2, 3, 3.8].forEach(xm => ctx.fillText(xm.toFixed(1) + 'm', padL + (xm / (nx * dx)) * pw, H - 11));
    ctx.textAlign = 'right';
    [-0.9, -0.45, 0.0, 0.45, 0.9].forEach(ym => {{
      const py = padT + (0.5 - ym / (ny * dx)) * ph;
      ctx.fillText((ym >= 0 ? '+' : '') + ym.toFixed(1) + 'm', padL - 5, py + 3);
    }});
  }}
}}

document.getElementById('if-db-snap').addEventListener('change', renderInterFoamDamBreak);
document.getElementById('if-tow-mode').addEventListener('change', renderInterFoamTowing);

const ifDbC = document.getElementById('if-dambreak-canvas');
ifDbC.addEventListener('mousemove', e => {{
  const rect = ifDbC.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (ifDbC.width / rect.width);
  const cy = (e.clientY - rect.top) * (ifDbC.height / rect.height);
  const padL = 46, padR = 16, topT = 14, topH = 178;
  const pw = ifDbC.width - padL - padR;
  if (cx < padL || cx > padL + pw || cy < topT || cy > topT + topH) return;
  const sl = IF_DB.slices[document.getElementById('if-db-snap').value];
  const ix = Math.min(IF_DB.grid.nx - 1, Math.max(0, Math.round(((cx - padL) / pw) * (IF_DB.grid.nx - 1))));
  const iz = Math.min(IF_DB.grid.nz - 1, Math.max(0, Math.round((1 - (cy - topT) / topH) * (IF_DB.grid.nz - 1))));
  const xm = ((ix + 0.5) * IF_DB.grid.dx_m).toFixed(2), zm = ((iz + 0.5) * IF_DB.grid.dx_m).toFixed(2);
  document.getElementById('if-db-readout').textContent = sl.solid[ix][iz]
    ? '(x=' + xm + 'm, z=' + zm + 'm) → Solid 3D Obstacle / Wall'
    : '(x=' + xm + 'm, z=' + zm + 'm) → α_water=' + sl.alpha[ix][iz].toFixed(2) + ', |U|=' + sl.speed[ix][iz].toFixed(2) + ' m/s';
}});

const ifTowC = document.getElementById('if-towing-canvas');
ifTowC.addEventListener('mousemove', e => {{
  const rect = ifTowC.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (ifTowC.width / rect.width);
  const cy = (e.clientY - rect.top) * (ifTowC.height / rect.height);
  const padL = 48, padR = 16, padT = 16, padB = 34;
  const pw = ifTowC.width - padL - padR, ph = ifTowC.height - padT - padB;
  if (cx < padL || cx > padL + pw || cy < padT || cy > padT + ph) return;
  const mode = document.getElementById('if-tow-mode').value;
  const dx = IF_TOW.grid.dx_m;
  if (mode === 'xz') {{
    const sl = IF_TOW.semispan_xz;
    const ix = Math.min(sl.nx - 1, Math.max(0, Math.round(((cx - padL) / pw) * (sl.nx - 1))));
    const iz = Math.min(sl.nz - 1, Math.max(0, Math.round((1 - (cy - padT) / ph) * (sl.nz - 1))));
    document.getElementById('if-tow-readout').textContent = sl.solid[ix][iz]
      ? '(x=' + (ix * dx).toFixed(2) + 'm, z=' + (iz * dx).toFixed(2) + 'm) → Submerged NACA-4415 Foil'
      : '(x=' + (ix * dx).toFixed(2) + 'm, z=' + (iz * dx).toFixed(2) + 'm) → α=' + sl.alpha[ix][iz].toFixed(2) + ', |U|/U∞=' + sl.speed_ratio[ix][iz].toFixed(2);
  }} else {{
    const fs = IF_TOW.free_surface_xy;
    const ix = Math.min(fs.nx - 1, Math.max(0, Math.round(((cx - padL) / pw) * (fs.nx - 1))));
    const iy = Math.min(fs.ny - 1, Math.max(0, Math.round((1 - (cy - padT) / ph) * (fs.ny - 1))));
    const ym = ((iy + 0.5 - 0.5 * fs.ny) * dx).toFixed(2);
    document.getElementById('if-tow-readout').textContent =
      '(x=' + (ix * dx).toFixed(2) + 'm, y=' + ym + 'm) → Free-surface η = ' + (fs.eta_mm[ix][iy] >= 0 ? '+' : '') + fs.eta_mm[ix][iy].toFixed(1) + ' mm';
  }}
}});

renderInterFoamDamBreak();
renderInterFoamTowing();

// =========================================================================
// Section 10 High-Resolution 3D VOF & Million-Cell Interactive Visualizations
// =========================================================================
const VOF_CONV = {json.dumps(vof_conv_viz, separators=(",", ":"))};
const IF_MARIN = {json.dumps(if_marin_viz, separators=(",", ":"))};
const IF_VENT1M = {json.dumps(if_vent1m_viz, separators=(",", ":"))};

function vofHeatRGB(a) {{
  const v = Math.max(0, Math.min(1, a));
  if (v < 0.08) {{
    const t = v / 0.08;
    return [Math.round(11 + 8 * t), Math.round(17 + 22 * t), Math.round(32 + 48 * t)];
  }} else if (v < 0.5) {{
    const t = (v - 0.08) / 0.42;
    return [Math.round(19 + 18 * t), Math.round(39 + 135 * t), Math.round(80 + 145 * t)];
  }} else if (v < 0.9) {{
    const t = (v - 0.5) / 0.4;
    return [Math.round(37 + 165 * t), Math.round(174 + 65 * t), Math.round(225 - 45 * t)];
  }} else {{
    const t = (v - 0.9) / 0.1;
    return [Math.round(202 + 46 * t), Math.round(239 + 14 * t), Math.round(180 + 68 * t)];
  }}
}}

function renderVofLeveque() {{
  const canvas = document.getElementById('vof-leveque-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);

  const sc = document.getElementById('vof-lev-scheme').value;
  const padT = 26, padB = 34;
  const boxS = H - padT - padB; // 280x280 square panels
  const x1 = 38, x2 = x1 + boxS + 34, x3 = x2 + boxS + 48;
  const w3 = W - x3 - 18;
  const N = 128;

  // Panel 1: t = T/2 Diagonal Symmetry Plane (y == z) 128x128
  const midMat = VOF_CONV.diag_mid[sc] || VOF_CONV.diag_mid['cicsam_3d'];
  const img1 = ctx.createImageData(boxS, boxS);
  for (let py = 0; py < boxS; py++) {{
    const fy = (1 - py / (boxS - 1)) * (N - 1);
    for (let px = 0; px < boxS; px++) {{
      const fx = (px / (boxS - 1)) * (N - 1);
      const a = bilerpGrid(midMat, N, N, fx, fy);
      const rgb = vofHeatRGB(a);
      const off = (py * boxS + px) * 4;
      img1.data[off] = rgb[0]; img1.data[off + 1] = rgb[1]; img1.data[off + 2] = rgb[2]; img1.data[off + 3] = 255;
    }}
  }}
  ctx.putImageData(img1, x1, padT);
  ctx.strokeStyle = '#475569'; ctx.strokeRect(x1, padT, boxS, boxS);

  // Panel 2: t = T Equatorial Plane (z = 0.35) 128x128 + Analytical R = 0.15 Circle
  const endMat = VOF_CONV.equator_end[sc] || VOF_CONV.equator_end['cicsam_3d'];
  const img2 = ctx.createImageData(boxS, boxS);
  for (let py = 0; py < boxS; py++) {{
    const fy = (1 - py / (boxS - 1)) * (N - 1);
    for (let px = 0; px < boxS; px++) {{
      const fx = (px / (boxS - 1)) * (N - 1);
      const a = bilerpGrid(endMat, N, N, fx, fy);
      const rgb = vofHeatRGB(a);
      const off = (py * boxS + px) * 4;
      img2.data[off] = rgb[0]; img2.data[off + 1] = rgb[1]; img2.data[off + 2] = rgb[2]; img2.data[off + 3] = 255;
    }}
  }}
  ctx.putImageData(img2, x2, padT);
  // Exact sphere cross-section circle at z_equator
  const dzEq = VOF_CONV.z_equator - 0.35;
  const rEq = Math.sqrt(Math.max(0, 0.15 * 0.15 - dzEq * dzEq));
  ctx.save();
  ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 1.7; ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.arc(x2 + 0.35 * boxS, padT + (1 - 0.35) * boxS, rEq * boxS, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.restore();
  ctx.strokeStyle = '#475569'; ctx.strokeRect(x2, padT, boxS, boxS);

  ctx.fillStyle = '#e2e8f0'; ctx.font = '600 10.5px "JetBrains Mono", Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText('t = T/2 Max Spiral Stretch (y=z, 128²)', x1 + 4, padT - 8);
  ctx.fillText('t = T Recovered Sphere (z=0.35, 128²)', x2 + 4, padT - 8);
  ctx.fillText('Grid Convergence E₁(N): 64³→128³', x3 + 2, padT - 8);

  const r128 = VOF_CONV.runs['128'][sc];
  ctx.fillStyle = '#94a3b8'; ctx.font = '10px "JetBrains Mono", Menlo, monospace';
  ctx.fillText('mid blur: ' + r128.mid_diffuse_cells.toLocaleString() + ' cells', x1 + 8, padT + 15);
  ctx.fillText('rel L1: ' + r128.rel_l1_pct.toFixed(2) + '% · thick: ' + r128.end_thickness_cells.toFixed(2) + 'c', x2 + 8, padT + 15);

  // Panel 3: Log-Log Grid Convergence E1(N) across N = [64, 96, 128]
  ctx.fillStyle = '#0f172a'; ctx.fillRect(x3, padT, w3, boxS);
  ctx.strokeStyle = '#475569'; ctx.strokeRect(x3, padT, w3, boxS);
  const ns = [64, 96, 128];
  const lxMin = Math.log(58), lxMax = Math.log(138);
  const lyMin = Math.log(4.5e-4), lyMax = Math.log(2.0e-2);
  const mapX = n => x3 + ((Math.log(n) - lxMin) / (lxMax - lxMin)) * w3;
  const mapY = e => padT + (1 - (Math.log(e) - lyMin) / (lyMax - lyMin)) * boxS;

  ctx.strokeStyle = 'rgba(148,163,184,0.16)'; ctx.lineWidth = 1;
  [1e-3, 3e-3, 1e-2].forEach(ev => {{
    const py = mapY(ev);
    ctx.beginPath(); ctx.moveTo(x3, py); ctx.lineTo(x3 + w3, py); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'right';
    ctx.fillText(ev.toExponential(0), x3 - 4, py + 3);
  }});
  ns.forEach(n => {{
    const px = mapX(n);
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + boxS); ctx.stroke();
    ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'center';
    ctx.fillText(n + '³', px, H - 12);
  }});

  const curveSpecs = [
    ['upwind', '#ef4444', 'Upwind'],
    ['van_leer', '#f59e0b', 'Van Leer'],
    ['weller_1d', '#a855f7', '1D Weller'],
    ['weller_3d', '#38bdf8', '3D Weller'],
    ['cicsam_3d', '#2dd4bf', '3D CICSAM'],
    ['cicsam_3d_sub3', '#34d399', 'CICSAM Sub3'],
  ];
  curveSpecs.forEach(([key, col, lbl]) => {{
    if (!VOF_CONV.runs['64'][key]) return;
    const isSel = (key === sc);
    ctx.strokeStyle = col;
    ctx.lineWidth = isSel ? 2.8 : 1.35;
    ctx.globalAlpha = isSel ? 1.0 : 0.55;
    ctx.beginPath();
    ns.forEach((n, idx) => {{
      const px = mapX(n), py = mapY(VOF_CONV.runs[String(n)][key].l1_error);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }});
    ctx.stroke();
    ns.forEach(n => {{
      const px = mapX(n), py = mapY(VOF_CONV.runs[String(n)][key].l1_error);
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(px, py, isSel ? 4.2 : 2.5, 0, 2 * Math.PI); ctx.fill();
    }});
    const pyEnd = mapY(VOF_CONV.runs['128'][key].l1_error);
    ctx.fillStyle = col; ctx.textAlign = 'left';
    ctx.fillText(lbl, mapX(128) + 6, pyEnd + 3);
  }});
  ctx.globalAlpha = 1.0;
}}

function renderVofMarin() {{
  const canvas = document.getElementById('vof-marin-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);

  const snapKey = document.getElementById('vof-marin-snap').value;
  const sl = IF_MARIN.slices[snapKey];
  const nx = IF_MARIN.grid.nx, nz = IF_MARIN.grid.nz, dx = IF_MARIN.grid.dx_m;
  const padL = 44, padR = 14, topT = 14, topH = 174;
  const pw = W - padL - padR;

  const img = ctx.createImageData(pw, topH);
  for (let py = 0; py < topH; py++) {{
    const fz = (1 - py / (topH - 1)) * (nz - 1);
    const izN = Math.round(fz);
    for (let px = 0; px < pw; px++) {{
      const fx = (px / (pw - 1)) * (nx - 1);
      const ixN = Math.round(fx);
      let rgb;
      if (sl.solid[ixN][izN]) {{
        rgb = [203, 213, 225];
      }} else {{
        const a = bilerpGrid(sl.alpha, nx, nz, fx, fz);
        const spd = bilerpGrid(sl.speed, nx, nz, fx, fz);
        rgb = twoPhaseRGB(a, spd / 4.2);
      }}
      const off = (py * pw + px) * 4;
      img.data[off] = rgb[0]; img.data[off + 1] = rgb[1]; img.data[off + 2] = rgb[2]; img.data[off + 3] = 255;
    }}
  }}
  ctx.putImageData(img, padL, topT);
  ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, topT, pw, topH);

  // Mark H4 (0.582m), H2 (2.228m), and P1 (2.3955m, z=0.021m)
  ctx.font = '10px "JetBrains Mono", Menlo, monospace';
  [['H4', 0.582, '#38bdf8'], ['H2', 2.228, '#34d399']].forEach(([lbl, xm, col]) => {{
    const px = padL + (xm / 3.22) * pw;
    ctx.save(); ctx.strokeStyle = col; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(px, topT); ctx.lineTo(px, topT + topH); ctx.stroke(); ctx.restore();
    ctx.fillStyle = col; ctx.textAlign = 'center'; ctx.fillText(lbl, px, topT + 12);
  }});
  const p1x = padL + (2.3955 / 3.22) * pw, p1y = topT + (1 - 0.021 / 1.26) * topH;
  ctx.fillStyle = '#fbbf24'; ctx.beginPath(); ctx.arc(p1x, p1y, 3.8, 0, 2 * Math.PI); ctx.fill();
  ctx.textAlign = 'right'; ctx.fillText('P1', p1x - 5, p1y - 3);
  ctx.fillStyle = '#e2e8f0'; ctx.textAlign = 'left';
  ctx.fillText('Centerline y=0 · t = ' + sl.t_sec.toFixed(3) + ' s (573,440 cells)', padL + 8, topT + 25);

  // Bottom Left: Wave Probes H4(t) & H2(t) vs. Official SPHERIC Test 2 MARIN Experiment
  const botT = topT + topH + 26, botH = H - botT - 26;
  const subW = Math.floor((pw - 26) / 2);
  const lx0 = padL, rx0 = padL + subW + 26;
  const tEnd = 1.25;
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(lx0, botT, subW, botH);
  ctx.fillRect(rx0, botT, subW, botH);

  const plotSeries = (x0, yMax, arr, tKey, vKey, col, isDots) => {{
    ctx.fillStyle = col; ctx.strokeStyle = col; ctx.lineWidth = 1.9;
    if (isDots) {{
      arr.forEach(pt => {{
        if (pt[tKey] > tEnd) return;
        const px = x0 + (pt[tKey] / tEnd) * subW;
        const py = botT + (1 - Math.max(0, Math.min(yMax, pt[vKey])) / yMax) * botH;
        ctx.beginPath(); ctx.arc(px, py, 2.2, 0, 2 * Math.PI); ctx.fill();
      }});
    }} else {{
      ctx.beginPath();
      arr.forEach((pt, idx) => {{
        const px = x0 + (pt[tKey] / tEnd) * subW;
        const py = botT + (1 - Math.max(0, Math.min(yMax, pt[vKey])) / yMax) * botH;
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }});
      ctx.stroke();
    }}
  }};

  plotSeries(lx0, 0.60, IF_MARIN.history, 't_sec', 'H4_m', '#38bdf8', false);
  plotSeries(lx0, 0.60, IF_MARIN.exp.H4, 't', 'h_m', '#7dd3fc', true);
  plotSeries(lx0, 0.60, IF_MARIN.history, 't_sec', 'H2_m', '#34d399', false);
  plotSeries(lx0, 0.60, IF_MARIN.exp.H2, 't', 'h_m', '#6ee7b7', true);

  plotSeries(rx0, 12.0, IF_MARIN.history, 't_sec', 'P1_kPa', '#fbbf24', false);
  plotSeries(rx0, 12.0, IF_MARIN.exp.P1, 't', 'p_kpa', '#fde68a', true);

  // Snapshot time marker on both plots
  [lx0, rx0].forEach(x0 => {{
    const mx = x0 + (sl.t_sec / tEnd) * subW;
    ctx.save(); ctx.strokeStyle = 'rgba(248,250,252,0.45)'; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(mx, botT); ctx.lineTo(mx, botT + botH); ctx.stroke(); ctx.restore();
    ctx.strokeStyle = '#475569'; ctx.strokeRect(x0, botT, subW, botH);
    ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'center';
    [0.0, 0.6, 1.2].forEach(tm => ctx.fillText(tm.toFixed(1) + 's', x0 + (tm / tEnd) * subW, H - 9));
  }});
  ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'left';
  ctx.fillText('Wave Probes H4 (cyan) & H2 (emerald) [0..0.6m]', lx0 + 5, botT + 13);
  ctx.fillText('Box Impact Pressure P1(t) [0..12 kPa] vs MARIN', rx0 + 5, botT + 13);
}}

function renderVofVent1M() {{
  const canvas = document.getElementById('vof-vent1m-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);

  const cKey = document.getElementById('vof-vent-case').value;
  const vMode = document.getElementById('vof-vent-view').value;
  const cs = IF_VENT1M.cases[cKey];
  const padL = 46, padR = 14, padT = 18, padB = 34;
  const pw = W - padL - padR, ph = H - padT - padB;

  if (vMode === 'xz') {{
    const sl = cs.semispan_xz;
    const nx = sl.nx, nz = sl.nz;
    const img = ctx.createImageData(pw, ph);
    for (let py = 0; py < ph; py++) {{
      const fz = (1 - py / (ph - 1)) * (nz - 1);
      const izN = Math.round(fz);
      for (let px = 0; px < pw; px++) {{
        const fx = (px / (pw - 1)) * (nx - 1);
        const ixN = Math.round(fx);
        let rgb;
        if (sl.solid[ixN][izN]) {{
          rgb = [226, 232, 240];
        }} else {{
          const a = bilerpGrid(sl.alpha, nx, nz, fx, fz);
          const sr = bilerpGrid(sl.speed_ratio, nx, nz, fx, fz);
          rgb = twoPhaseRGB(a, sr / 1.55);
        }}
        const off = (py * pw + px) * 4;
        img.data[off] = rgb[0]; img.data[off + 1] = rgb[1]; img.data[off + 2] = rgb[2]; img.data[off + 3] = 255;
      }}
    }}
    ctx.putImageData(img, padL, padT);
    const pyRef = padT + (1 - sl.z_ref_cell / (nz - 1)) * ph;
    ctx.save(); ctx.strokeStyle = 'rgba(251,191,36,0.75)'; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(padL, pyRef); ctx.lineTo(padL + pw, pyRef); ctx.stroke(); ctx.restore();
    ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#e2e8f0'; ctx.font = '10.5px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillText('1.11M-Cell Semispan x–z · Lift=' + cs.final_lift_fz_N.toFixed(0) + 'N · max |∂xη|=' + cs.max_wave_slope_deta_dx.toFixed(3) + ' · thick=' + cs.eff_interface_thickness_cells.toFixed(2) + 'c', padL + 8, padT + 15);
    ctx.textAlign = 'center';
    [0, 1, 2, 3, 3.8].forEach(xm => ctx.fillText(xm.toFixed(1) + 'm', padL + (xm / 3.84) * pw, H - 11));
    ctx.textAlign = 'right';
    [0.0, 0.5, 1.0, 1.5].forEach(zm => ctx.fillText(zm.toFixed(1) + 'm', padL - 5, padT + (1 - zm / 1.60) * ph + 3));
  }} else if (vMode === 'vent_xy') {{
    const vp = cs.subsurface_vent_xy;
    const nx = vp.alpha.length, ny = vp.alpha[0].length;
    const img = ctx.createImageData(pw, ph);
    for (let py = 0; py < ph; py++) {{
      const fy = (1 - py / (ph - 1)) * (ny - 1);
      const iyN = Math.round(fy);
      for (let px = 0; px < pw; px++) {{
        const fx = (px / (pw - 1)) * (nx - 1);
        const ixN = Math.round(fx);
        let rgb;
        if (vp.solid[ixN][iyN]) {{
          rgb = [241, 245, 249];
        }} else {{
          const a = bilerpGrid(vp.alpha, nx, ny, fx, fy);
          // Highlight entrained air ventilation pocket (alpha < 1) in bright amber/rose against deep ocean blue water (alpha == 1)!
          const air = Math.max(0, Math.min(1, 1 - a));
          rgb = [
            Math.round(14 + 238 * air),
            Math.round(78 + 110 * air * (1 - 0.4 * air)),
            Math.round(145 - 105 * air),
          ];
        }}
        const off = (py * pw + px) * 4;
        img.data[off] = rgb[0]; img.data[off + 1] = rgb[1]; img.data[off + 2] = rgb[2]; img.data[off + 3] = 255;
      }}
    }}
    ctx.putImageData(img, padL, padT);
    ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#f8fafc'; ctx.font = '600 10.5px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillText('Subsurface Plane z = −' + vp.z_below_surface_mm.toFixed(0) + ' mm · Amber: Entrained Air Pocket (1−α) · White: 7°-Yawed T-Strut', padL + 8, padT + 15);
    ctx.textAlign = 'center';
    [0, 1, 2, 3, 3.8].forEach(xm => ctx.fillText(xm.toFixed(1) + 'm', padL + (xm / 3.84) * pw, H - 11));
  }} else {{
    const fs = cs.free_surface_xy;
    const nx = fs.nx, ny = fs.ny;
    const img = ctx.createImageData(pw, ph);
    for (let py = 0; py < ph; py++) {{
      const fy = (1 - py / (ph - 1)) * (ny - 1);
      const iyN = Math.round(fy);
      for (let px = 0; px < pw; px++) {{
        const fx = (px / (pw - 1)) * (nx - 1);
        const ixN = Math.round(fx);
        let rgb;
        if (fs.strut_mask[ixN][iyN]) {{
          rgb = [226, 232, 240];
        }} else {{
          const eta = bilerpGrid(fs.eta_mm, nx, ny, fx, fy);
          rgb = wakeColorRGB(eta * 0.22);
          if (fs.foil_mask[ixN][iyN]) {{
            rgb = [Math.round(rgb[0] * 0.80 + 15), Math.round(rgb[1] * 0.80 + 45), Math.round(rgb[2] * 0.80 + 35)];
          }}
        }}
        const off = (py * pw + px) * 4;
        img.data[off] = rgb[0]; img.data[off + 1] = rgb[1]; img.data[off + 2] = rgb[2]; img.data[off + 3] = 255;
      }}
    }}
    ctx.putImageData(img, padL, padT);
    ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#0f172a'; ctx.font = '600 10.5px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillText('1.11M-Cell Wave Elevation η(x,y) [' + cs.eta_trough_mm.toFixed(0) + ' .. +' + cs.eta_crest_mm.toFixed(0) + ' mm]', padL + 8, padT + 15);
    ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'center';
    [0, 1, 2, 3, 3.8].forEach(xm => ctx.fillText(xm.toFixed(1) + 'm', padL + (xm / 3.84) * pw, H - 11));
  }}
}}

document.getElementById('vof-lev-scheme').addEventListener('change', renderVofLeveque);
document.getElementById('vof-marin-snap').addEventListener('change', renderVofMarin);
document.getElementById('vof-vent-case').addEventListener('change', renderVofVent1M);
document.getElementById('vof-vent-view').addEventListener('change', renderVofVent1M);

const vofLevC = document.getElementById('vof-leveque-canvas');
vofLevC.addEventListener('mousemove', e => {{
  const rect = vofLevC.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (vofLevC.width / rect.width);
  const cy = (e.clientY - rect.top) * (vofLevC.height / rect.height);
  const padT = 26, boxS = vofLevC.height - 60, x1 = 38, x2 = x1 + boxS + 34;
  const sc = document.getElementById('vof-lev-scheme').value;
  if (cy >= padT && cy <= padT + boxS) {{
    if (cx >= x1 && cx <= x1 + boxS) {{
      const ix = Math.min(127, Math.max(0, Math.round(((cx - x1) / boxS) * 127)));
      const iy = Math.min(127, Math.max(0, Math.round((1 - (cy - padT) / boxS) * 127)));
      const mat = VOF_CONV.diag_mid[sc] || VOF_CONV.diag_mid['cicsam_3d'];
      document.getElementById('vof-lev-readout').textContent =
        't=T/2 (x=' + (ix / 128).toFixed(3) + ', y=z=' + (iy / 128).toFixed(3) + ') → α = ' + mat[ix][iy].toFixed(2);
    }} else if (cx >= x2 && cx <= x2 + boxS) {{
      const ix = Math.min(127, Math.max(0, Math.round(((cx - x2) / boxS) * 127)));
      const iy = Math.min(127, Math.max(0, Math.round((1 - (cy - padT) / boxS) * 127)));
      const mat = VOF_CONV.equator_end[sc] || VOF_CONV.equator_end['cicsam_3d'];
      document.getElementById('vof-lev-readout').textContent =
        't=T (x=' + (ix / 128).toFixed(3) + ', y=' + (iy / 128).toFixed(3) + ', z=0.35) → α = ' + mat[ix][iy].toFixed(2);
    }}
  }}
}});

const vofMarinC = document.getElementById('vof-marin-canvas');
vofMarinC.addEventListener('mousemove', e => {{
  const rect = vofMarinC.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (vofMarinC.width / rect.width);
  const cy = (e.clientY - rect.top) * (vofMarinC.height / rect.height);
  const padL = 44, padR = 14, topT = 14, topH = 174, pw = vofMarinC.width - padL - padR;
  if (cx < padL || cx > padL + pw || cy < topT || cy > topT + topH) return;
  const sl = IF_MARIN.slices[document.getElementById('vof-marin-snap').value];
  const ix = Math.min(IF_MARIN.grid.nx - 1, Math.max(0, Math.round(((cx - padL) / pw) * (IF_MARIN.grid.nx - 1))));
  const iz = Math.min(IF_MARIN.grid.nz - 1, Math.max(0, Math.round((1 - (cy - topT) / topH) * (IF_MARIN.grid.nz - 1))));
  const xm = ((ix - 0.5) * IF_MARIN.grid.dx_m).toFixed(2), zm = ((iz - 0.5) * IF_MARIN.grid.dx_m).toFixed(2);
  document.getElementById('vof-marin-readout').textContent = sl.solid[ix][iz]
    ? '(x=' + xm + 'm, z=' + zm + 'm) → Solid MARIN Box / Tank Wall'
    : '(x=' + xm + 'm, z=' + zm + 'm) → α=' + sl.alpha[ix][iz].toFixed(2) + ', |U|=' + sl.speed[ix][iz].toFixed(2) + ' m/s';
}});

const vofVentC = document.getElementById('vof-vent1m-canvas');
vofVentC.addEventListener('mousemove', e => {{
  const rect = vofVentC.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (vofVentC.width / rect.width);
  const cy = (e.clientY - rect.top) * (vofVentC.height / rect.height);
  const padL = 46, padR = 14, padT = 18, padB = 34;
  const pw = vofVentC.width - padL - padR, ph = vofVentC.height - padT - padB;
  if (cx < padL || cx > padL + pw || cy < padT || cy > padT + ph) return;
  const cs = IF_VENT1M.cases[document.getElementById('vof-vent-case').value];
  const vm = document.getElementById('vof-vent-view').value;
  if (vm === 'xz') {{
    const sl = cs.semispan_xz;
    const ix = Math.min(sl.nx - 1, Math.max(0, Math.round(((cx - padL) / pw) * (sl.nx - 1))));
    const iz = Math.min(sl.nz - 1, Math.max(0, Math.round((1 - (cy - padT) / ph) * (sl.nz - 1))));
    document.getElementById('vof-vent-readout').textContent = sl.solid[ix][iz]
      ? '(x=' + (ix * 0.04).toFixed(2) + 'm, z=' + (iz * 0.02).toFixed(2) + 'm) → Submerged NACA-4415 Hydrofoil'
      : '(x=' + (ix * 0.04).toFixed(2) + 'm, z=' + (iz * 0.02).toFixed(2) + 'm) → α=' + sl.alpha[ix][iz].toFixed(2) + ', |U|/U∞=' + sl.speed_ratio[ix][iz].toFixed(2);
  }} else if (vm === 'vent_xy') {{
    const vp = cs.subsurface_vent_xy;
    const ix = Math.min(vp.alpha.length - 1, Math.max(0, Math.round(((cx - padL) / pw) * (vp.alpha.length - 1))));
    const iy = Math.min(vp.alpha[0].length - 1, Math.max(0, Math.round((1 - (cy - padT) / ph) * (vp.alpha[0].length - 1))));
    document.getElementById('vof-vent-readout').textContent = vp.solid[ix][iy]
      ? '7°-Yawed Surface-Piercing NACA-0015 T-Strut'
      : '(x=' + (ix * 0.04).toFixed(2) + 'm, y=' + ((iy - 36) * 0.02).toFixed(2) + 'm, z=−50mm) → α_water=' + vp.alpha[ix][iy].toFixed(2) + ' (air=' + ((1 - vp.alpha[ix][iy]) * 100).toFixed(0) + '%)';
  }} else {{
    const fs = cs.free_surface_xy;
    const ix = Math.min(fs.nx - 1, Math.max(0, Math.round(((cx - padL) / pw) * (fs.nx - 1))));
    const iy = Math.min(fs.ny - 1, Math.max(0, Math.round((1 - (cy - padT) / ph) * (fs.ny - 1))));
    document.getElementById('vof-vent-readout').textContent =
      '(x=' + (ix * 0.04).toFixed(2) + 'm, y=' + ((iy - 36) * 0.02).toFixed(2) + 'm) → η = ' + (fs.eta_mm[ix][iy] >= 0 ? '+' : '') + fs.eta_mm[ix][iy].toFixed(1) + ' mm';
  }}
}});

renderVofLeveque();
renderVofMarin();
renderVofVent1M();

// =========================================================================
// Section 12: 3D 6-DOF Vessel-in-Waves Seakeeping RAO, Roll-Decay & Basin Views
// =========================================================================
const SK_DATA = {json.dumps(sk_results_raw, separators=(",", ":"))};

function renderSkRaoCanvas() {{
  const canvas = document.getElementById('sk-rao-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const padL = 54, padR = 18, padT = 24, padB = 38;
  const pw = W - padL - padR, ph = H - padT - padB;
  const mode = document.getElementById('sk-chart-mode').value;

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);

  if (mode === 'rolldecay' && SK_DATA.roll_decay_6dof) {{
    const rdW = SK_DATA.roll_decay_6dof.wigley.decay;
    const rdC = SK_DATA.roll_decay_6dof.flared_chine.decay;
    const tMax = 3.50, yLim = 11.2;
    const xToPx = t => padL + (t / tMax) * pw;
    const yToPy = y => padT + ph * 0.5 - (y / yLim) * (ph * 0.46);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    [-10, -5, 0, 5, 10].forEach(v => {{
      const py = yToPy(v);
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
    }});
    function plotDecay(tr, col, dash, w) {{
      ctx.save();
      if (dash) ctx.setLineDash(dash);
      ctx.strokeStyle = col; ctx.lineWidth = w;
      ctx.beginPath();
      for (let i = 0; i < tr.t.length; i++) {{
        const px = xToPx(tr.t[i]), py = yToPy(tr.roll_deg[i]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }}
      ctx.stroke();
      ctx.restore();
    }}
    plotDecay(rdW.trace_50hz, '#38bdf8', null, 2.4);
    plotDecay(rdC.trace_50hz, '#34d399', null, 2.4);
    rdW.extrema_t_s.forEach((t, idx) => {{
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath(); ctx.arc(xToPx(t), yToPy(rdW.extrema_roll_deg[idx]), 4.0, 0, 2 * Math.PI); ctx.fill();
    }});
    rdC.extrema_t_s.forEach((t, idx) => {{
      ctx.fillStyle = '#34d399';
      ctx.beginPath(); ctx.arc(xToPx(t), yToPy(rdC.extrema_roll_deg[idx]), 4.0, 0, 2 * Math.PI); ctx.fill();
    }});

    ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#cbd5e1'; ctx.font = '10.8px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5].forEach(t => ctx.fillText(t.toFixed(1) + 's', xToPx(t), H - 12));
    ctx.textAlign = 'right';
    [-10, -5, 0, 5, 10].forEach(v => ctx.fillText((v > 0 ? '+' : '') + v + '°', padL - 6, yToPy(v) + 4));
    ctx.textAlign = 'left';
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('● Wigley IV (chine=0.0): Tn=' + rdW.natural_period_Tn_s.toFixed(3) + 's (est 1.503s), ζ=' + rdW.damping_ratio_zeta.toFixed(4), padL + 10, padT + 17);
    ctx.fillStyle = '#34d399';
    ctx.fillText('● Flared Hard-Chine (0.75): Tn=' + rdC.natural_period_Tn_s.toFixed(3) + 's, ζ=' + rdC.damping_ratio_zeta.toFixed(4) + ' (1.91× damping!)', padL + 10, padT + 34);
    return;
  }}

  if (mode === 'rao6' && SK_DATA.directional_6dof_sweep) {{
    const ds = SK_DATA.directional_6dof_sweep;
    const hc = ds.strip_theory_heading_curves;
    const bs = hc.beta_deg;
    const yMax = 3.85;
    const xToPx = b => padL + ((b - 90.0) / 90.0) * pw;
    const yToPy = y => padT + ph - (Math.min(yMax, Math.max(0, y)) / yMax) * ph;

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    for (let g = 0; g <= 5; g++) {{
      const py = padT + (g / 5) * ph;
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
    }}
    function drawHCurve(ys, col, dash, w) {{
      ctx.save();
      if (dash) ctx.setLineDash(dash);
      ctx.strokeStyle = col; ctx.lineWidth = w;
      ctx.beginPath();
      for (let i = 0; i < bs.length; i++) {{
        const px = xToPx(bs[i]), py = yToPy(ys[i]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }}
      ctx.stroke();
      ctx.restore();
    }}
    drawHCurve(hc.fr020_roll_rao, '#f43f5e', [5, 3], 2.0);
    drawHCurve(hc.fr020_heave_rao, '#38bdf8', null, 2.1);
    drawHCurve(hc.fr020_pitch_rao, '#fbbf24', [4, 3], 2.0);
    drawHCurve(hc.fr020_sway_rao, '#a78bfa', [2, 3], 1.8);
    drawHCurve(hc.fr020_yaw_rao, '#2dd4bf', [6, 3], 1.7);

    ds.cases.forEach(c => {{
      const px = xToPx(c.beta_deg), m = c.vof_6dof_cfd;
      if (c.hull === 'wigley') {{
        ctx.fillStyle = '#f43f5e';
        ctx.beginPath(); ctx.arc(px, yToPy(m.roll_rao), 5.0, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = '#38bdf8';
        ctx.beginPath(); ctx.arc(px, yToPy(m.heave_rao), 4.4, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = '#fbbf24';
        ctx.fillRect(px - 3.8, yToPy(m.pitch_rao) - 3.8, 7.6, 7.6);
        ctx.fillStyle = '#a78bfa';
        ctx.beginPath(); ctx.arc(px, yToPy(m.sway_rao), 4.0, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = '#2dd4bf';
        ctx.fillRect(px - 3.2, yToPy(m.yaw_rao) - 3.2, 6.4, 6.4);
      }} else {{
        ctx.fillStyle = '#34d399';
        ctx.beginPath(); ctx.arc(px, yToPy(m.roll_rao), 6.0, 0, 2 * Math.PI); ctx.fill();
        ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5; ctx.stroke();
      }}
    }});

    ctx.strokeStyle = '#475569'; ctx.lineWidth = 1; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#cbd5e1'; ctx.font = '10.6px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    [[90, '90° Beam'], [112.5, '112.5°'], [135, '135° Quartering'], [157.5, '157.5°'], [180, '180° Head']].forEach(([b, lbl]) => {{
      ctx.fillText(lbl, xToPx(b), H - 12);
    }});
    ctx.textAlign = 'right';
    for (let g = 0; g <= 5; g++) {{
      ctx.fillText((yMax * (1 - g / 5)).toFixed(2), padL - 6, padT + (g / 5) * ph + 4);
    }}
    ctx.textAlign = 'left';
    ctx.fillStyle = '#f43f5e'; ctx.fillText('● Wigley Roll RAO |φ|/(kA): 3.41 (90°), 3.47 (135°), 0.00 (180°)', padL + 10, padT + 17);
    ctx.fillStyle = '#34d399'; ctx.fillText('● Hard-Chine Beam Roll RAO: 1.31 (−61.6% resonant roll reduction!)', padL + 10, padT + 33);
    ctx.fillStyle = '#38bdf8'; ctx.fillText('● Heave   ■ Pitch (gold)   ● Sway (violet)   ■ Yaw (teal)', padL + 10, padT + 49);
    return;
  }}

  if (mode === 'cutcell') {{
    const cb = SK_DATA.cutcell_vs_voxel_benchmark;
    const dz = cb.subcell_dz_mm;
    const fSdf = cb.sdf_cutcell.subcell_fz_N;
    const fVox = cb.binary_voxel.subcell_fz_N;
    const yMin = 1120, yMax = 1820;
    const xToPx = x => padL + ((x - dz[0]) / (dz[dz.length - 1] - dz[0])) * pw;
    const yToPy = y => padT + ph - ((y - yMin) / (yMax - yMin)) * ph;

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    for (let g = 0; g <= 4; g++) {{
      const py = padT + (g / 4) * ph;
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
    }}
    function drawCurve(arr, col, dash, w) {{
      ctx.save();
      if (dash) ctx.setLineDash(dash);
      ctx.strokeStyle = col; ctx.lineWidth = w;
      ctx.beginPath();
      for (let i = 0; i < dz.length; i++) {{
        const px = xToPx(dz[i]), py = yToPy(arr[i]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }}
      ctx.stroke();
      ctx.restore();
    }}
    drawCurve(fVox, '#f59e0b', [5, 3], 2.0);
    drawCurve(fSdf, '#34d399', null, 2.6);

    ctx.strokeStyle = '#475569';
    ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '10.6px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    [-25, -12.5, 0, 12.5, 25].forEach(x => ctx.fillText((x > 0 ? '+' : '') + x + 'mm', xToPx(x), H - 12));
    ctx.textAlign = 'right';
    [1200, 1350, 1500, 1650, 1800].forEach(v => ctx.fillText(v + 'N', padL - 6, yToPy(v) + 4));
    ctx.textAlign = 'left';
    ctx.fillStyle = '#34d399';
    ctx.fillText('SE(3) SDF Cut-Cell: C33 [8.95, 12.68] kN/m · Roll C44=132.0 vs 138.7 N·m/rad (-4.8%)', padL + 10, padT + 18);
    ctx.fillStyle = '#f59e0b';
    ctx.fillText('Binary Voxel: C33 [5.89, 31.15] kN/m (5.3x spike) · Roll C44=108.2 (-22.0% error!)', padL + 10, padT + 35);
    return;
  }}

  const stf = SK_DATA.strip_theory_curves;
  const xs = stf.lambda_over_L;
  const xMin = 0.60, xMax = 2.20;
  const yMax = (mode === 'rao') ? 1.25 : 7.5;
  const xToPx = x => padL + ((x - xMin) / (xMax - xMin)) * pw;
  const yToPy = y => padT + ph - (Math.min(yMax, Math.max(0, y)) / yMax) * ph;

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
  for (let g = 0; g <= 5; g++) {{
    const py = padT + (g / 5) * ph;
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
  }}

  function plotLine(ys, col, dash, w) {{
    ctx.save();
    if (dash) ctx.setLineDash(dash);
    ctx.strokeStyle = col; ctx.lineWidth = w;
    ctx.beginPath();
    for (let i = 0; i < xs.length; i++) {{
      const px = xToPx(xs[i]), py = yToPy(ys[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.stroke();
    ctx.restore();
  }}

  const wigPts = SK_DATA.wigley_head_wave_sweep;
  const chPt = SK_DATA.flared_chine_comparison_lam_1p25;

  if (mode === 'rao') {{
    plotLine(stf.wigley_heave_rao, '#38bdf8', null, 2.2);
    plotLine(stf.wigley_pitch_rao, '#fbbf24', [5, 4], 2.2);
    plotLine(stf.chine_heave_rao, '#34d399', [2, 3], 1.7);

    wigPts.forEach(c => {{
      const px = xToPx(c.lambda_over_L);
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath(); ctx.arc(px, yToPy(c.vof_cfd.heave_rao_probe), 4.5, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = '#fbbf24';
      ctx.fillRect(px - 4, yToPy(c.vof_cfd.pitch_rao_probe) - 4, 8, 8);
    }});
    const pxC = xToPx(1.25);
    ctx.fillStyle = '#34d399';
    ctx.beginPath(); ctx.arc(pxC, yToPy(chPt.vof_cfd.heave_rao_probe), 5.5, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.3; ctx.stroke();

    ctx.textAlign = 'left';
    ctx.font = '10.8px "JetBrains Mono", Menlo, monospace';
    ctx.fillStyle = '#38bdf8'; ctx.fillText('● Wigley Heave RAO |z_a|/A (VOF vs STF line)', padL + 10, padT + 17);
    ctx.fillStyle = '#fbbf24'; ctx.fillText('■ Wigley Pitch RAO |θ_a|/(kA) (VOF vs STF dash)', padL + 10, padT + 33);
    ctx.fillStyle = '#34d399'; ctx.fillText('● Flared V-Chine Heave RAO at λ/L=1.25 (0.683 vs 0.692)', padL + 10, padT + 49);
  }} else {{
    plotLine(stf.wigley_sigma_aw, '#f43f5e', null, 2.3);
    plotLine(stf.chine_sigma_aw, '#34d399', [5, 4], 2.0);
    wigPts.forEach(c => {{
      const px = xToPx(c.lambda_over_L), py = yToPy(c.vof_cfd.sigma_aw);
      ctx.fillStyle = '#f43f5e';
      ctx.beginPath(); ctx.arc(px, py, 4.8, 0, 2 * Math.PI); ctx.fill();
    }});
    ctx.fillStyle = '#34d399';
    ctx.beginPath(); ctx.arc(xToPx(1.25), yToPy(chPt.vof_cfd.sigma_aw), 5.5, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.3; ctx.stroke();

    ctx.textAlign = 'left';
    ctx.font = '10.8px "JetBrains Mono", Menlo, monospace';
    ctx.fillStyle = '#f43f5e'; ctx.fillText('● Wigley IV Added Drag σ_AW (peak +12.1 N at λ/L=1.00)', padL + 10, padT + 17);
    ctx.fillStyle = '#34d399'; ctx.fillText('● Equal-Disp. V-Chine σ_AW (-44.3% ΔR_AW: 1.31 vs STF 1.38)', padL + 10, padT + 33);
  }}

  ctx.strokeStyle = '#475569';
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, pw, ph);
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '11px "JetBrains Mono", Menlo, monospace';
  ctx.textAlign = 'center';
  [0.75, 1.0, 1.25, 1.5, 1.75, 2.0].forEach(x => ctx.fillText('λ/L=' + x.toFixed(2), xToPx(x), H - 12));
  ctx.textAlign = 'right';
  for (let g = 0; g <= 5; g++) {{
    const val = yMax * (1 - g / 5);
    ctx.fillText(val.toFixed(mode === 'rao' ? 2 : 1), padL - 6, padT + (g / 5) * ph + 4);
  }}
}}

function getSkCaseTrace(key) {{
  if (key === 'roll_decay_wigley') return {{ kind: 'roll', tr: SK_DATA.roll_decay_6dof.wigley.decay.trace_50hz }};
  if (key === 'roll_decay_chine') return {{ kind: 'roll', tr: SK_DATA.roll_decay_6dof.flared_chine.decay.trace_50hz }};
  if (key.startsWith('6dof_')) {{
    const subKey = key.slice(5);
    const found6 = SK_DATA.directional_6dof_sweep.cases.find(c => c.key === subKey);
    if (found6) return {{ kind: '6dof', tr: found6.vof_6dof_cfd.trace_50hz }};
  }}
  if (key === 'chine_1.25') return {{ kind: '2dof', tr: SK_DATA.flared_chine_comparison_lam_1p25.vof_cfd.trace_50hz }};
  const r = parseFloat(key.split('_')[1]);
  const found = SK_DATA.wigley_head_wave_sweep.find(c => Math.abs(c.lambda_over_L - r) < 0.01);
  return {{ kind: '2dof', tr: found ? found.vof_cfd.trace_50hz : SK_DATA.wigley_head_wave_sweep[2].vof_cfd.trace_50hz }};
}}

function renderSkWaveCanvas() {{
  const canvas = document.getElementById('sk-wave-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const padL = 48, padR = 16, padT = 20, padB = 36;
  const pw = W - padL - padR, ph = H - padT - padB;
  const caseKey = document.getElementById('sk-case-sel').value;
  let view = document.getElementById('sk-view-sel').value;
  const sl = SK_DATA.featured_2d_slices[caseKey];
  if (view === 'yz' && !sl.midship_yz) view = 'xz';

  ctx.fillStyle = '#0b1120';
  ctx.fillRect(0, 0, W, H);

  if (view === 'trace') {{
    const info = getSkCaseTrace(caseKey);
    const tr = info.tr, ts = tr.t;
    const tMax = ts[ts.length - 1];
    const yLim = (info.kind === 'roll') ? 44.0 : 65.0;
    const xToPx = t => padL + (t / tMax) * pw;
    const yToPy = y => padT + ph * 0.5 - (Math.max(-yLim, Math.min(yLim, y)) / yLim) * (ph * 0.46);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    [-40, -20, 0, 20, 40].forEach(v => {{
      const py = yToPy(v);
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(padL + pw, py); ctx.stroke();
    }});
    function drawTr(arr, scale, col, dash, w) {{
      if (!arr) return;
      ctx.save();
      if (dash) ctx.setLineDash(dash);
      ctx.strokeStyle = col; ctx.lineWidth = w;
      ctx.beginPath();
      for (let i = 0; i < ts.length; i++) {{
        const px = xToPx(ts[i]), py = yToPy(arr[i] * scale);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }}
      ctx.stroke();
      ctx.restore();
    }}
    if (info.kind === 'roll') {{
      drawTr(tr.roll_deg, 4.0, '#f43f5e', null, 2.4);
      drawTr(tr.z_mm, 1.5, '#38bdf8', null, 1.9);
      drawTr(tr.eta_mid_mm, 3.0, '#34d399', [3, 3], 1.7);
    }} else if (info.kind === '6dof') {{
      drawTr(tr.eta_mid_mm, 1.0, 'rgba(148, 163, 184, 0.45)', [3, 3], 1.4);
      drawTr(tr.z_mm, 1.0, '#38bdf8', null, 2.2);
      drawTr(tr.y_mm, 0.45, '#a78bfa', null, 1.9);
      drawTr(tr.roll_deg, 4.5, '#f43f5e', null, 2.3);
      drawTr(tr.pitch_deg, 10.0, '#fbbf24', null, 1.9);
    }} else {{
      drawTr(tr.eta_mid_mm, 1.0, 'rgba(148, 163, 184, 0.55)', [3, 3], 1.5);
      drawTr(tr.z_mm, 1.0, '#38bdf8', null, 2.3);
      drawTr(tr.pitch_deg, 12.0, '#fbbf24', null, 2.1);
    }}

    ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#cbd5e1'; ctx.font = '10.6px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    for (let s = 0; s <= Math.floor(tMax); s++) ctx.fillText(s + '.0s', xToPx(s), H - 11);
    ctx.textAlign = 'right';
    [-40, -20, 0, 20, 40].forEach(v => ctx.fillText((v > 0 ? '+' : '') + v, padL - 5, yToPy(v) + 4));
    ctx.textAlign = 'left';
    if (info.kind === 'roll') {{
      ctx.fillStyle = '#f43f5e'; ctx.fillText('Roll φ(t) [×4/deg]', padL + 10, padT + 16);
      ctx.fillStyle = '#38bdf8'; ctx.fillText('Heave z(t) [×1.5 mm]', padL + 165, padT + 16);
      ctx.fillStyle = '#34d399'; ctx.fillText('Radiated Beam Wave η [×3 mm]', padL + 335, padT + 16);
    }} else if (info.kind === '6dof') {{
      ctx.fillStyle = '#f43f5e'; ctx.fillText('Roll φ [×4.5]', padL + 10, padT + 16);
      ctx.fillStyle = '#38bdf8'; ctx.fillText('Heave z [mm]', padL + 125, padT + 16);
      ctx.fillStyle = '#a78bfa'; ctx.fillText('Sway y [×0.45]', padL + 240, padT + 16);
      ctx.fillStyle = '#fbbf24'; ctx.fillText('Pitch θ [×10]', padL + 370, padT + 16);
    }} else {{
      ctx.fillStyle = '#38bdf8'; ctx.fillText('Heave z_cg(t) [mm]', padL + 10, padT + 16);
      ctx.fillStyle = '#fbbf24'; ctx.fillText('Pitch θ(t) [×12 mm/deg]', padL + 165, padT + 16);
      ctx.fillStyle = '#94a3b8'; ctx.fillText('Wave η(t)', padL + 360, padT + 16);
    }}
    return;
  }}

  const img = ctx.createImageData(pw, ph);
  const data = img.data;
  if (view === 'xz' || view === 'yz') {{
    const sec = (view === 'yz') ? sl.midship_yz : sl.midplane_xz;
    const nH = (view === 'yz') ? sec.ny : sec.nx;
    const nV = sec.nz_fluid;
    const hMin = (view === 'yz') ? sec.y_min_m : sec.x_min_m;
    const hSpan = (nH - 1) * sec.dx_m;
    for (let py = 0; py < ph; py++) {{
      const fz = (1 - py / (ph - 1)) * (nV - 1);
      const iz0 = Math.min(nV - 2, Math.max(0, Math.floor(fz))), tz = fz - iz0;
      for (let px = 0; px < pw; px++) {{
        const fh = (px / (pw - 1)) * (nH - 1);
        const ih0 = Math.min(nH - 2, Math.max(0, Math.floor(fh))), th = fh - ih0;
        const bilerp = mat => (1 - th) * ((1 - tz) * mat[ih0][iz0] + tz * mat[ih0][iz0 + 1]) + th * ((1 - tz) * mat[ih0 + 1][iz0] + tz * mat[ih0 + 1][iz0 + 1]);
        const alp = bilerp(sec.alpha), chi = bilerp(sec.chi), spd = bilerp(sec.speed_mps);
        let r, g, b;
        if (chi > 0.45) {{
          const s = Math.min(1, (chi - 0.45) / 0.55);
          r = Math.round(190 + 55 * s); g = Math.round(145 + 45 * s); b = Math.round(65 + 30 * s);
        }} else {{
          const uN = Math.min(1, spd / 1.6);
          const wR = Math.round(14 + 52 * uN), wG = Math.round(95 + 115 * uN), wB = Math.round(175 + 75 * uN);
          const aR = 13, aG = 22, aB = 40;
          r = Math.round(aR + alp * (wR - aR));
          g = Math.round(aG + alp * (wG - aG));
          b = Math.round(aB + alp * (wB - aB));
        }}
        const off = (py * pw + px) * 4;
        data[off] = r; data[off + 1] = g; data[off + 2] = b; data[off + 3] = 255;
      }}
    }}
    ctx.putImageData(img, padL, padT);
    ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#cbd5e1'; ctx.font = '10.6px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    const ticksH = (view === 'yz') ? [-1.5, -0.75, 0, 0.75, 1.5] : [-3, -1.5, 0, 1.5, 3];
    ticksH.forEach(hm => {{
      const px = padL + ((hm - hMin) / Math.max(hSpan, 1e-3)) * pw;
      if (px >= padL - 5 && px <= padL + pw + 5) {{
        ctx.fillText((view === 'yz' ? 'y=' : 'x=') + (hm > 0 ? '+' : '') + hm.toFixed(1) + 'm', px, H - 11);
      }}
    }});
    ctx.textAlign = 'right';
    [-0.5, -0.25, 0.0, 0.25].forEach(zm => {{
      const py = padT + (1 - (zm - sec.z_min_m) / ((nV - 1) * sec.dx_m)) * ph;
      ctx.fillText((zm > 0 ? '+' : '') + zm.toFixed(2) + 'm', padL - 5, py + 4);
    }});
    const pf = sl.pose_final;
    const rollStr = (pf.roll_deg !== undefined) ? ('φ=' + pf.roll_deg.toFixed(2) + '°, ') : '';
    ctx.textAlign = 'left'; ctx.fillStyle = '#fde68a';
    ctx.fillText((view === 'yz' ? 'Midship y–z · ' : 'Centerplane x–z · ') + rollStr + 'θ=' + pf.pitch_deg.toFixed(2) + '°, z=' + pf.z_cg_mm.toFixed(1) + 'mm', padL + 8, padT + 16);
  }} else {{
    const fs = sl.free_surface_xy;
    const nx = fs.nx, ny = fs.ny;
    const xSpan = (nx - 1) * fs.dx_m, ySpan = (ny - 1) * fs.dx_m;
    for (let py = 0; py < ph; py++) {{
      const fy = (1 - py / (ph - 1)) * (ny - 1);
      const iy0 = Math.min(ny - 2, Math.max(0, Math.floor(fy))), ty = fy - iy0;
      for (let px = 0; px < pw; px++) {{
        const fx = (px / (pw - 1)) * (nx - 1);
        const ix0 = Math.min(nx - 2, Math.max(0, Math.floor(fx))), tx = fx - ix0;
        const bilerp = mat => (1 - tx) * ((1 - ty) * mat[ix0][iy0] + ty * mat[ix0][iy0 + 1]) + tx * ((1 - ty) * mat[ix0 + 1][iy0] + ty * mat[ix0 + 1][iy0 + 1]);
        const eta = bilerp(fs.eta_mm), chi = bilerp(fs.hull_chi);
        const rgb = (chi > 0.45) ? [234, 179, 8] : wakeColorRGB(eta * 0.68);
        const off = (py * pw + px) * 4;
        data[off] = rgb[0]; data[off + 1] = rgb[1]; data[off + 2] = rgb[2]; data[off + 3] = 255;
      }}
    }}
    ctx.putImageData(img, padL, padT);
    ctx.strokeStyle = '#475569'; ctx.strokeRect(padL, padT, pw, ph);
    ctx.fillStyle = '#cbd5e1'; ctx.font = '10.6px "JetBrains Mono", Menlo, monospace';
    ctx.textAlign = 'center';
    [-3, -1.5, 0, 1.5, 3, 4.5].forEach(xm => {{
      const px = padL + ((xm - fs.x_min_m) / xSpan) * pw;
      if (px >= padL + 8 && px <= padL + pw - 8) {{
        ctx.fillText((xm > 0 ? '+' : '') + xm.toFixed(1) + 'm', px, H - 11);
      }}
    }});
    ctx.textAlign = 'right';
    const yTicks = (ySpan > 2.2) ? [-1.2, -0.6, 0.0, 0.6, 1.2] : [-0.6, 0.0, 0.6];
    yTicks.forEach(ym => {{
      const py = padT + (1 - (ym - fs.y_min_m) / ySpan) * ph;
      ctx.fillText((ym > 0 ? '+' : '') + ym.toFixed(1) + 'm', padL - 5, py + 4);
    }});
    const pf = sl.pose_final;
    ctx.textAlign = 'left'; ctx.fillStyle = '#0f172a';
    if (pf.roll_deg !== undefined) {{
      ctx.fillStyle = '#f8fafc';
      ctx.fillText('Planform η(x,y) · φ=' + pf.roll_deg.toFixed(2) + '°, θ=' + pf.pitch_deg.toFixed(2) + '°, ψ=' + pf.yaw_deg.toFixed(2) + '°', padL + 8, padT + 16);
    }}
  }}
}}

document.getElementById('sk-chart-mode').addEventListener('change', renderSkRaoCanvas);
document.getElementById('sk-case-sel').addEventListener('change', renderSkWaveCanvas);
document.getElementById('sk-view-sel').addEventListener('change', renderSkWaveCanvas);

const skWaveC = document.getElementById('sk-wave-canvas');
skWaveC.addEventListener('mousemove', e => {{
  const sl = SK_DATA.featured_2d_slices[document.getElementById('sk-case-sel').value];
  let view = document.getElementById('sk-view-sel').value;
  if (view === 'trace') return;
  if (view === 'yz' && !sl.midship_yz) view = 'xz';
  const rect = skWaveC.getBoundingClientRect();
  const cx = (e.clientX - rect.left) * (skWaveC.width / rect.width);
  const cy = (e.clientY - rect.top) * (skWaveC.height / rect.height);
  const padL = 48, padR = 16, padT = 20, padB = 36;
  const pw = skWaveC.width - padL - padR, ph = skWaveC.height - padT - padB;
  if (cx < padL || cx > padL + pw || cy < padT || cy > padT + ph) return;
  if (view === 'xz' || view === 'yz') {{
    const sec = (view === 'yz') ? sl.midship_yz : sl.midplane_xz;
    const nH = (view === 'yz') ? sec.ny : sec.nx;
    const ih = Math.min(nH - 1, Math.max(0, Math.round(((cx - padL) / pw) * (nH - 1))));
    const iz = Math.min(sec.nz_fluid - 1, Math.max(0, Math.round((1 - (cy - padT) / ph) * (sec.nz_fluid - 1))));
    const hCoord = ((view === 'yz' ? sec.y_min_m : sec.x_min_m) + ih * sec.dx_m).toFixed(2);
    const zm = (sec.z_min_m + iz * sec.dx_m).toFixed(2);
    document.getElementById('sk-wave-readout').textContent =
      '(' + (view === 'yz' ? 'y=' : 'x=') + hCoord + 'm, z=' + zm + 'm) → α=' + sec.alpha[ih][iz].toFixed(2) + ', χ_hull=' + sec.chi[ih][iz].toFixed(2) + ', |U|=' + sec.speed_mps[ih][iz].toFixed(2) + ' m/s';
  }} else {{
    const fs = sl.free_surface_xy;
    const ix = Math.min(fs.nx - 1, Math.max(0, Math.round(((cx - padL) / pw) * (fs.nx - 1))));
    const iy = Math.min(fs.ny - 1, Math.max(0, Math.round((1 - (cy - padT) / ph) * (fs.ny - 1))));
    const xm = (fs.x_min_m + ix * fs.dx_m).toFixed(2), ym = (fs.y_min_m + iy * fs.dx_m).toFixed(2);
    document.getElementById('sk-wave-readout').textContent =
      '(x=' + xm + 'm, y=' + ym + 'm) → η=' + (fs.eta_mm[ix][iy] >= 0 ? '+' : '') + fs.eta_mm[ix][iy].toFixed(1) + ' mm, χ=' + fs.hull_chi[ix][iy].toFixed(2);
  }}
}});

renderSkRaoCanvas();
renderSkWaveCanvas();

{SUITE_DEMOS_JS}

{DB3D_PLAYER_JS}
</script>
</body>
</html>
"""

os.makedirs(DOCS_DIR, exist_ok=True)
out_html = os.path.join(DOCS_DIR, "index.html")
with open(out_html, "w", encoding="utf-8") as f:
    f.write(CFD_HTML_PAGE)

with open(os.path.join(DOCS_DIR, ".nojekyll"), "w", encoding="utf-8") as f:
    f.write("")

print(f"Generated {out_html} ({len(CFD_HTML_PAGE):,} bytes)")
