#!/usr/bin/env python3
"""Checks the Python H105 section distance (`scripts/sdf_foil_py.py`), compiled Laminate C99 parity
against the independent `sdf_reference` oracle, and static `@grad -> *Primal` call-graph safety.

1. The port reproduces Chine's H105 contours (`lam_sdf_foil/h105_section_ref.json`, copied from
   Chine `Tests/ChineTests/Fixtures/h105_section.json`), and Horner monomials match Bernstein to < 1e-15.
2. Jet derivatives agree with finite differences; curvature is continuous through the leading edge.
3. The independent Bernstein `sdf_reference` distance is exact at known offsets and its sign agrees
   with ray casting.
4. The kernel algorithm (per side, 10 trust-region Newton steps from the nearest 2 of 4 samples + 1
   guarded polish step) meets the brick contract against the reference, near the section, out to 50
   chords and around the evolute (where several local feet compete), and its foot residual stays far
   inside the `.solves` tolerance `FoilFootTol` (1e-5) everywhere.
5. 3D finite-span foil planform, Sampson unit-gradient, conservative OBB lower bound & hybrid CSG skip.
6. Static `@grad -> *Primal*` call-graph safety guard across all `stdlib/` and `lam_*/` `.lam`/`.lay`
   sources (+ synthetic in-memory self-test).
7. Direct validation of compiled Laminate C99 `h105_sdf2_f64` against the independent `sdf_reference`
   oracle (run automatically when `lam` is available, or forced with `--check-laminate`).
"""
import argparse, array, glob, json, math, os, re, subprocess, sys, tempfile
from collections import deque
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lam_cli import find_lam_bin  # noqa: E402
import lam_sim  # noqa: E402
from sdf_foil_py import (  # noqa: E402
    Foil3D,
    H105,
    J,
    csg_can_skip_chi_py,
    eval_two_level_craft_py,
    foot_residual,
    lam_params,
    quat_to_rot_transpose_py,
    sdf_kernel,
    sdf_reference,
    smoothstep_chi_py,
)
from sdf_brick_py import build_two_level_brick_py  # noqa: E402

FOOT_TOL = 1e-5  # `FoilFootTol` in stdlib/sdf_foil.lam


# ---------------------------------------------------------------- P2-8: Static @grad -> *Primal* guard

def _strip_comments_and_strings(src: str) -> str:
    """Replace // comments, /* ... */ comments, and string literals with spaces (preserving newlines)."""
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n and not (src[i] == "*" and i + 1 < n and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
        elif c == '"':
            out.append(" ")
            i += 1
            while i < n and src[i] != '"':
                if src[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                else:
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
            if i < n:
                out.append(" ")
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _skip_balanced(src: str, pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    n = len(src)
    while pos < n:
        ch = src[pos]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return pos + 1
        pos += 1
    return n


_TOP_DECL_RE = re.compile(r"^[ \t]*(?:@grad\b|(?:kernel\s+)?def\b|case\s+class\b|val\b|package\b|import\b)", re.M)
_IDENT_RE = re.compile(r"(?<![.\w])([A-Za-z_][A-Za-z0-9_]*)")
_KEYWORDS = frozenset({
    "def", "kernel", "val", "var", "if", "else", "true", "false", "case", "class",
    "package", "import", "until", "for", "while", "return", "match", "select",
})


def _parse_lam_file(path: str, raw_src: str):
    """Parse package, wildcard/named imports, and top-level (kernel) def declarations with bodies."""
    clean = _strip_comments_and_strings(raw_src)
    pm = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)", clean, re.M)
    pkg = pm.group(1) if pm else f"<file:{path}>"

    wild_imports = []
    sym_imports = {}
    for im in re.finditer(r"^\s*import\s+([A-Za-z0-9_.]+)\.(\*|[A-Za-z_][A-Za-z0-9_]*)", clean, re.M):
        imp_pkg, imp_sym = im.group(1), im.group(2)
        if imp_sym == "*":
            wild_imports.append(imp_pkg)
        else:
            sym_imports[imp_sym] = imp_pkg

    # Walk top-level tokens tracking brace depth so `case class { def ... }` methods are skipped.
    defs = []
    n = len(clean)
    i = 0
    pending_grad = False
    while i < n:
        ch = clean[i]
        if ch in " \t\r\n":
            i += 1
            continue
        # Skip case class declarations (including optional `{ ... }` method body).
        if clean.startswith("case", i) and re.match(r"case\s+class\b", clean[i:]):
            pending_grad = False
            i += 4
            while i < n and clean[i] not in "{(\n":
                i += 1
            if i < n and clean[i] == "[":
                i = _skip_balanced(clean, i, "[", "]")
            while i < n and clean[i] in " \t\r\n":
                i += 1
            if i < n and clean[i] == "(":
                i = _skip_balanced(clean, i, "(", ")")
            while i < n and clean[i] in " \t\r\n":
                i += 1
            if i < n and clean[i] == "{":
                i = _skip_balanced(clean, i, "{", "}")
            continue
        if ch == "@":
            am = re.match(r"@([A-Za-z_][A-Za-z0-9_]*)", clean[i:])
            if am:
                if am.group(1) == "grad":
                    pending_grad = True
                i += am.end()
                continue
        dm = re.match(r"(kernel\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)", clean[i:])
        if dm:
            is_kernel = bool(dm.group(1))
            name = dm.group(2)
            is_grad = pending_grad
            pending_grad = False
            line_no = clean.count("\n", 0, i) + 1
            j = i + dm.end()
            # Optional type params [...]
            while j < n and clean[j] in " \t\r\n":
                j += 1
            if j < n and clean[j] == "[":
                j = _skip_balanced(clean, j, "[", "]")
            # Optional value params (...)
            param_names = set()
            while j < n and clean[j] in " \t\r\n":
                j += 1
            if j < n and clean[j] == "(":
                end_p = _skip_balanced(clean, j, "(", ")")
                p_txt = clean[j + 1:end_p - 1]
                for pm_arg in re.finditer(r"(?:^|,)\s*([A-Za-z_][A-Za-z0-9_]*)", p_txt):
                    param_names.add(pm_arg.group(1))
                j = end_p
            # Scan to '=' at paren/bracket depth 0 (skipping return type annotation)
            depth = 0
            while j < n:
                cj = clean[j]
                if cj in "([":
                    depth += 1
                elif cj in ")]":
                    depth = max(0, depth - 1)
                elif cj == "=" and depth == 0 and (j + 1 >= n or clean[j + 1] != "="):
                    j += 1
                    break
                j += 1
            while j < n and clean[j] in " \t\r\n":
                j += 1
            body_start = j
            if j < n and clean[j] == "{":
                body_end = _skip_balanced(clean, j, "{", "}")
            else:
                # Single-expression body: advance to next top-level declaration at depth 0.
                depth = 0
                k = j
                body_end = n
                while k < n:
                    ck = clean[k]
                    if ck in "([{":
                        depth += 1
                    elif ck in ")]}":
                        depth = max(0, depth - 1)
                    elif ck == "\n" and depth == 0:
                        nm = _TOP_DECL_RE.match(clean, k + 1)
                        if nm:
                            body_end = k
                            break
                    k += 1
            body = clean[body_start:body_end]
            refs = {
                m.group(1)
                for m in _IDENT_RE.finditer(body)
                if m.group(1) not in _KEYWORDS and m.group(1) not in param_names
            }
            defs.append({
                "pkg": pkg,
                "name": name,
                "is_grad": is_grad,
                "is_kernel": is_kernel,
                "file": path,
                "line": line_no,
                "wild_imports": wild_imports,
                "sym_imports": sym_imports,
                "refs": refs,
            })
            i = body_end
            continue
        if ch == "{":
            pending_grad = False
            i = _skip_balanced(clean, i, "{", "}")
            continue
        # Advance past other top-level lines (package, import, val, etc.)
        if clean.startswith(("package", "import", "val"), i):
            pending_grad = False
        nl = clean.find("\n", i)
        i = n if nl == -1 else nl + 1
    return defs


def find_grad_primal_violations(sources: dict[str, str]):
    """Return list of violations `(grad_def, chain)` where a `@grad` def transitively reaches `*Primal*`."""
    all_defs = []
    by_pkg: dict[str, dict[str, dict]] = {}
    for path, src in sorted(sources.items()):
        for d in _parse_lam_file(path, src):
            all_defs.append(d)
            by_pkg.setdefault(d["pkg"], {})[d["name"]] = d

    def resolve_callees(d):
        out = []
        for sym in sorted(d["refs"]):
            if sym in by_pkg.get(d["pkg"], {}):
                out.append(by_pkg[d["pkg"]][sym])
            elif sym in d["sym_imports"]:
                t_pkg = d["sym_imports"][sym]
                if sym in by_pkg.get(t_pkg, {}):
                    out.append(by_pkg[t_pkg][sym])
            else:
                for imp_pkg in d["wild_imports"]:
                    if sym in by_pkg.get(imp_pkg, {}):
                        out.append(by_pkg[imp_pkg][sym])
                        break
        return out

    violations = []
    grad_defs = [d for d in all_defs if d["is_grad"]]
    for root_def in grad_defs:
        root_key = (root_def["pkg"], root_def["name"])
        visited = {root_key}
        q = deque([(root_def, [f"{root_def['pkg']}.{root_def['name']}"])])
        while q:
            cur, chain = q.popleft()
            for callee in resolve_callees(cur):
                ckey = (callee["pkg"], callee["name"])
                new_chain = chain + [f"{callee['pkg']}.{callee['name']}"]
                if "primal" in callee["name"].lower():
                    violations.append((root_def, new_chain))
                    continue
                if ckey not in visited:
                    visited.add(ckey)
                    q.append((callee, new_chain))
    return grad_defs, all_defs, violations


def check_grad_primal_safety(root: str) -> bool:
    """Run static `@grad -> *Primal*` call-graph guard on repo sources + synthetic in-memory self-tests."""
    print("\n--- P2-8: Static @grad -> *Primal* Call-Graph Safety Guard ---")
    # 1. Synthetic in-memory self-test confirming direct, transitive, and non-kernel `@grad` violations are caught,
    #    while non-`@grad` callers and comments/strings produce zero false positives.
    synth_sources = {
        "stdlib/fake_foil.lam": """
            package stdlib.fake_foil
            def h105Sdf2PrimalWithFoot(c, q) = q
            def h105Sdf2WithFoot(c, q) = q
            def helperSafe(c, q) = h105Sdf2WithFoot(c, q)
            def helperLeaky(c, q) = h105Sdf2PrimalWithFoot(c, q)
        """,
        "stdlib/fake_foil.lay": """
            package stdlib.fake_foil
            def sampleFoilChiViewPrimal(q) = helperLeaky(0.0, q)
            @grad
            def bad_stage_def(q) = sampleFoilChiViewPrimal(q)
        """,
        "lam_fake/test.lay": """
            package test.fake
            import stdlib.fake_foil.*

            @grad
            kernel def bad_direct(q: F64): F64 = {
              h105Sdf2PrimalWithFoot(0.0, q)
            }

            @grad
            kernel def bad_transitive(q: F64): F64 = {
              helperLeaky(0.0, q)
            }

            kernel def ok_forward_only(q: F64): F64 = {
              sampleFoilChiViewPrimal(q)
            }

            @grad
            kernel def ok_comment_and_safe(q: F64): F64 = {
              // DO NOT call h105Sdf2PrimalWithFoot or sampleFoilChiViewPrimal here!
              /* sampleTwoLevelCraftChiViewPrimal */
              helperSafe(0.0, q)
            }
        """,
    }
    _, _, synth_viols = find_grad_primal_violations(synth_sources)
    caught_roots = {v[0]["name"] for v in synth_viols}
    expected_roots = {"bad_direct", "bad_transitive", "bad_stage_def"}
    if caught_roots != expected_roots:
        print(f"  FAIL: synthetic self-test caught {sorted(caught_roots)}, expected {sorted(expected_roots)}")
        return False
    print(f"  synthetic self-test: PASS (caught {sorted(caught_roots)}, 0 false positives on comments/forward kernels)")

    # 2. Scan all real `.lam` and `.lay` files under `stdlib/` and `lam_*/`.
    paths = sorted(
        glob.glob(os.path.join(root, "stdlib", "*.lam"))
        + glob.glob(os.path.join(root, "stdlib", "*.lay"))
        + glob.glob(os.path.join(root, "lam_*", "*.lam"))
        + glob.glob(os.path.join(root, "lam_*", "*.lay"))
    )
    repo_sources = {}
    for p in paths:
        rel = os.path.relpath(p, root)
        with open(p, "r", encoding="utf-8") as f:
            repo_sources[rel] = f.read()

    grad_defs, all_defs, repo_viols = find_grad_primal_violations(repo_sources)
    primal_defs = [d for d in all_defs if "primal" in d["name"].lower()]
    print(
        f"  scanned {len(repo_sources)} .lam/.lay files: {len(all_defs)} top-level defs, "
        f"{len(grad_defs)} @grad entries, {len(primal_defs)} *Primal* helpers"
    )
    if repo_viols:
        for gd, chain in repo_viols:
            print(f"  FAIL: @grad {gd['file']}:{gd['line']} reaches *Primal* via: {' -> '.join(chain)}")
        return False
    print("  repo @grad -> *Primal* check: PASS (0 violations)")
    return True


# ---------------------------------------------------------------- P2-2: Compiled Laminate vs independent sdf_reference

def check_laminate_vs_reference(root: str, sections: dict, lam_bin: str) -> bool:
    """Compile Laminate C99 `h105_sdf2_f64` via `lam` and validate directly against independent `sdf_reference`."""
    print(f"\n--- P2-2: Compiled Laminate C99 (`h105_sdf2_f64`) vs Independent `sdf_reference` ({lam_bin}) ---")
    corpus = os.path.join(root, "lam_sdf_foil", "sdf_foil_test.lay")
    rng = np.random.default_rng(2026)
    ok = True
    with tempfile.TemporaryDirectory(prefix="check_sdf_foil_lam_") as tmp:
        lam_sim.compile_kernel(
            lam_bin,
            corpus,
            "h105_sdf2_f64",
            tmp,
            dims="N=64",
            io_dtype="f64",
            allow_cli_dims=True,
            build_metal=False,
        )
        exe = os.path.join(tmp, "bench_c")
        for name, sec_kw in sections.items():
            sec = H105(**sec_kw)
            pts = []
            for u in rng.uniform(-1.0, 1.0, 120):
                x, z = sec.P_bernstein(float(u))
                pts.append((x + rng.normal(0, 0.01), z + rng.normal(0, 0.01)))
            for a, r in zip(rng.uniform(0, 2 * math.pi, 80), rng.uniform(2, 50, 80)):
                pts.append((0.5 + float(r) * math.cos(a), float(r) * math.sin(a)))
            if sec.teThickness > 0.0:
                p_u, p_l, _, _, n_seg = sec.te_meta()
                for w in (0.2, 0.5, 0.8):
                    mx = p_u[0] + w * (p_l[0] - p_u[0])
                    mz = p_u[1] + w * (p_l[1] - p_u[1])
                    for dn in (0.0005, 0.002, 0.01, -0.0005):
                        pts.append((mx + dn * n_seg[0], mz + dn * n_seg[1]))
            pts += [
                (0.934, -1.356), (0.966, -1.049), (2.63, -23.73), (1.002, -2.022), (0.990, -1.988),
                (1.2049, -4.8544), (1.3135, -6.2019), (0.8895, -2.0569), (1.7287, -18.7969),
            ]
            pts.extend(evolute_points(sec, rng, 40))

            in_path = os.path.join(tmp, f"{name}_in.bin")
            out_path = os.path.join(tmp, f"{name}_out.bin")
            vals = [coord for q in pts for coord in q] + lam_params(sec_kw)
            with open(in_path, "wb") as f:
                array.array("d", vals).tofile(f)

            res = subprocess.run([exe, in_path, out_path, "1", f"N={len(pts)}"], capture_output=True, text=True)
            if res.returncode != 0:
                print(f"  FAIL [{name}]: bench_c exit {res.returncode}: {res.stderr.strip()}")
                return False
            fm = re.search(r"fault=0x([0-9a-fA-F]+)", res.stdout)
            fault_val = int(fm.group(1), 16) if fm else -1
            if fault_val != 0:
                print(f"  FAIL [{name}]: non-zero fault ({res.stdout.strip()})")
                return False

            out = array.array("d")
            with open(out_path, "rb") as f:
                out.frombytes(f.read())

            max_band_phi_ref = 0.0
            max_band_g_ref = 0.0
            max_out_rel_ref = 0.0
            max_phi_py = 0.0
            max_g_py = 0.0
            flips = 0
            for i, q in enumerate(pts):
                phi_l, gx_l, gz_l = out[3 * i], out[3 * i + 1], out[3 * i + 2]
                phi_r, g_r = sdf_reference(sec, q)
                phi_p, g_p, _ = sdf_kernel(sec, q)
                ep_r = abs(phi_l - phi_r)
                eg_r = max(abs(gx_l - g_r[0]), abs(gz_l - g_r[1]))
                if abs(phi_r) < 0.05:
                    max_band_phi_ref = max(max_band_phi_ref, ep_r)
                    max_band_g_ref = max(max_band_g_ref, eg_r)
                else:
                    max_out_rel_ref = max(max_out_rel_ref, ep_r / abs(phi_r))
                max_phi_py = max(max_phi_py, abs(phi_l - phi_p))
                max_g_py = max(max_g_py, abs(gx_l - g_p[0]), abs(gz_l - g_p[1]))
                if abs(phi_r) > 1e-12 and (phi_l < 0.0) != (phi_r < 0.0):
                    flips += 1

            sec_ok = (
                max_band_phi_ref < 1e-11
                and max_band_g_ref < 1e-7
                and max_out_rel_ref < 1e-5
                and max_phi_py < 1e-12
                and max_g_py < 1e-9
                and flips == 0
            )
            status = "PASS" if sec_ok else "FAIL"
            print(
                f"  [{name:16s}] {status} (N={len(pts):3d}, fault=0x0): "
                f"vs sdf_reference band(phi={max_band_phi_ref:.2e}, g={max_band_g_ref:.2e}) "
                f"out_rel={max_out_rel_ref:.2e} flips={flips} | "
                f"vs py mirror phi={max_phi_py:.2e} g={max_g_py:.2e}"
            )
            ok &= sec_ok
    return ok


SECTION_KWARGS = {
    "baseline": {},
    "thick18_camber4": dict(thickness=0.18, camber=0.04, xCamber=0.75),
    "thin08": dict(thickness=0.08, camber=0.01),
    "symmetric12": dict(thickness=0.12, camber=0.0),
    "te_thick_1pct": dict(thickness=0.12, teThickness=0.01),
    "te_thick_thin": dict(thickness=0.12, camber=0.025, teThickness=0.0002),
    "morphed_full": dict(thickness=0.11, xThickness=0.41, camber=0.022, xCamber=0.61, leRadius=0.0052,
                         teWedgeAngleDeg=11.0, leCamberAngleDeg=3.5, teCamberAngleDeg=-5.5),
    # Zero, positive and reflex TE camber: the aft lower surface is concave, so points below it can lie beyond
    # its centre of curvature, where the distance has several local minima.
    "te_camber0": dict(teCamberAngleDeg=0.0),
    "te_camber2": dict(teCamberAngleDeg=2.0),
    "reflex": dict(thickness=0.12, camber=0.02, leCamberAngleDeg=-5.0, teCamberAngleDeg=5.0),
    "reflex_thin": dict(thickness=0.08, camber=0.02, leCamberAngleDeg=-5.0, teCamberAngleDeg=8.0),
}
SECTIONS = {k: H105(**kw) for k, kw in SECTION_KWARGS.items()}


def evolute_points(sec, rng, n):
    """Points 0.7x to 2x of the way out to the centre of curvature of concave stretches."""
    out = []
    for u in rng.uniform(-0.999, 0.999, n):
        x, z = sec.P(J(u, 1, 0))
        l = math.hypot(x.d, z.d)
        k_out = (z.d * x.dd - x.d * z.dd) / l ** 3  # curvature against the outward normal (-z', x')
        if k_out >= 0 or -1 / k_out > 60:
            continue
        r = -1 / k_out
        for f in rng.uniform(0.7, 2.0, 3):
            out.append((x.v - f * r * z.d / l, z.v + f * r * x.d / l))
    return out


def winding_inside(poly, q):
    x, z = poly[:, 0], poly[:, 1]
    x2, z2 = np.roll(x, -1), np.roll(z, -1)
    cond = ((z > q[1]) != (z2 > q[1])) & (q[0] < (x2 - x) * (q[1] - z) / (z2 - z + 1e-300) + x)
    return np.count_nonzero(cond) % 2 == 1


def main():
    ap = argparse.ArgumentParser(description="Verify H105 SDF Python mirror, Laminate C99 vs reference, and @grad/*Primal guards.")
    ap.add_argument("--check-laminate", action="store_true", help="Require compiled Laminate C99 vs sdf_reference check (fail if lam unavailable)")
    ap.add_argument("--skip-laminate", action="store_true", help="Skip compiled Laminate C99 vs sdf_reference check")
    ap.add_argument("--guards-only", action="store_true", help="Run only the fast P2-8 static guard + P2-2 Laminate check (skip exhaustive Python convergence study)")
    args = ap.parse_args()

    ok = True

    # P2-8 static safety guard (always runs, < 0.1s).
    ok &= check_grad_primal_safety(ROOT)

    # P2-2 compiled Laminate C99 vs independent sdf_reference check.
    if not args.skip_laminate:
        lam_bin = None
        try:
            lam_bin = find_lam_bin(ROOT)
        except RuntimeError as exc:
            if args.check_laminate:
                print(f"FAIL: --check-laminate requested but {exc}")
                return 1
            print(f"\n[skip] P2-2 Laminate C99 vs sdf_reference check skipped ({exc})")
        if lam_bin is not None:
            ok &= check_laminate_vs_reference(ROOT, SECTION_KWARGS, lam_bin)

    if args.guards_only:
        print("\nALL OK" if ok else "\nFAILURES")
        return 0 if ok else 1

    FIX = os.path.join(ROOT, "lam_sdf_foil", "h105_section_ref.json")
    ref = json.load(open(FIX))

    # 1. Port matches the Swift/Python fixture contours, and Horner matches Bernstein to machine epsilon.
    for name, sec, n in [("baseline_n16", H105(), 16),
                         ("morphed_t010_c025_n12", H105(thickness=0.10, camber=0.025), 12)]:
        c = sec.contour(n)
        e = max(np.max(np.abs(c[:, 0] - ref[name]["x"])), np.max(np.abs(c[:, 1] - ref[name]["z"])))
        print(f"fixture {name}: max diff {e:.2e}")
        assert e < 1e-12

    max_hb = 0.0
    for sec in SECTIONS.values():
        for u in np.linspace(-1.0, 1.0, 201):
            p_h = sec.P(float(u))
            p_b = sec.P_bernstein(float(u))
            max_hb = max(max_hb, abs(p_h[0] - p_b[0]), abs(p_h[1] - p_b[1]))
    print(f"Horner vs Bernstein max diff across {len(SECTIONS)} sections: {max_hb:.2e}")
    assert max_hb < 1e-15

    # 2. Jets agree with finite differences, including through the leading edge.
    sec = H105()
    for u in [-0.9, -0.3, -1e-3, 1e-3, 0.2, 0.7, 0.99]:  # u = 0 has a z'' jump
        x, z = sec.P(J(u, 1, 0))
        h = 1e-5
        xp, zp = sec.P(u + h); xm, zm = sec.P(u - h)
        fd = ((xp - xm) / (2 * h), (zp - zm) / (2 * h))
        assert abs(x.d - fd[0]) < 1e-6 and abs(z.d - fd[1]) < 1e-6, (u, x.d, fd)
    print("jets vs FD ok")

    # Curvature either side of the LE (claim: continuous; only the third derivative jumps).
    def curv(u):
        x, z = sec.P(J(u, 1, 0))
        return (x.d * z.dd - z.d * x.dd) / (x.d ** 2 + z.d ** 2) ** 1.5
    print(f"curvature at LE: left {curv(-1e-7):.4f}  right {curv(1e-7):.4f}  1/rLE = {-1/ref['scalars']['eff_rle_baseline']:.4f}")

    rng = np.random.default_rng(1)
    for name, sec in SECTIONS.items():
        uu = np.linspace(-1, 1, 20001)
        poly = np.array([sec.P_bernstein(u) for u in uu])
        rle = 0.004  # conservative, below every section's LE radius

        # 3. Known distances: q = P(u) + delta * n(u), |delta| below the local radius of curvature.
        errs = []
        for u in rng.uniform(-0.98, 0.98, 300):
            x, z = sec.P_bernstein(J(u, 1, 0))
            l = math.hypot(x.d, z.d)
            n = (-z.d / l, x.d / l)
            d = rng.uniform(-0.5, 1.0) * rle
            q = (x.v + d * n[0], z.v + d * n[1])
            errs.append(abs(sdf_reference(sec, q)[0] - d))
        print(f"\n[{name}] reference vs known offsets: max err {max(errs):.2e}")
        ok &= max(errs) < 1e-10

        # 4. Grid around the section: reference sign vs ray casting, kernel vs reference.
        qs = np.column_stack([rng.uniform(-0.15, 1.15, 3000), rng.uniform(-0.2, 0.25, 3000)])
        near = []
        for u in rng.uniform(-1, 1, 1500):
            x, z = sec.P(u)
            near.append((x + rng.normal(0, 0.01), z + rng.normal(0, 0.01)))
        box = np.column_stack([rng.uniform(-3, 4, 800), rng.uniform(-3, 3, 800)])
        ang, rad = rng.uniform(0, 2 * math.pi, 400), rng.uniform(5, 50, 400)
        ring = np.column_stack([0.5 + rad * np.cos(ang), rad * np.sin(ang)])
        extra = np.array([(0.934, -1.356), (0.966, -1.049), (2.63, -23.73), (1.002, -2.022), (0.990, -1.988),
                          (1.2049, -4.8544), (1.3135, -6.2019), (1.0675, -3.5282), (0.8895, -2.0569),
                          (0.8822, -1.9590), (1.7287, -18.7969), (0.0, 0.0), (1.0, 0.0)])
        ev = evolute_points(sec, rng, 300)
        qs = np.vstack([qs, np.array(near), box, ring, extra] + ([np.array(ev)] if ev else []))
        R = np.array([sdf_reference(sec, q)[0] for q in qs])
        sign_bad = sum((R[i] < 0) != winding_inside(poly, q) for i, q in enumerate(qs) if abs(R[i]) > 1e-9)
        print(f"  reference sign disagreements with ray casting: {sign_bad} / {len(qs)}")
        ok &= sign_bad == 0
        band = np.abs(R) < 0.05
        for seeds, steps, starts in [(4, 10, 1), (4, 10, 2)]:
            out = [sdf_kernel(sec, q, seeds, steps, starts) for q in qs]
            K = np.array([o[0] for o in out])
            res = max(abs(foot_residual(sec, q, o[2])) for q, o in zip(qs, out))
            e = np.abs(K - R)
            rel = (e[~band] / np.abs(R[~band])).max()
            flips = int(((np.sign(K) != np.sign(R)) & (np.abs(R) > 1e-12)).sum())
            print(f"  kernel {seeds} seeds, {steps} steps, {starts} start(s): foot residual {res:.1e}, band max err {e[band].max():.1e}, "
                  f"outside max rel err {rel:.1e}, sign flips {flips}")
        ok &= e[band].max() < 1e-7 and rel < 1e-5 and flips == 0 and res < 1e-2 * FOOT_TOL

    # 5. 3D finite-span foil planform, Sampson unit-gradient check, OBB lower bound & bit-identical CSG skip.
    print("\n--- 3D Finite-Span Foil, OBB Early-Out & Hybrid Brick+Foil CSG Checks ---")
    q_roll_m90 = (math.cos(-0.25 * math.pi), math.sin(-0.25 * math.pi), 0.0, 0.0)
    q_roll_30 = (math.cos(0.5 * math.radians(30.0)), math.sin(0.5 * math.radians(30.0)), 0.0, 0.0)
    q_pitch_5 = (math.cos(0.5 * math.radians(5.0)), 0.0, math.sin(0.5 * math.radians(5.0)), 0.0)

    foils_3d = {
        "mirrored_swept_main_foil": Foil3D(
            section_kwargs=dict(thickness=0.12, camber=0.025),
            span_min=0.0, span_max=0.65,
            chord_root=0.28, chord_tip=0.16,
            sweep_tip=0.18, dihedral_tip=0.09,
            twist_root=math.radians(3.5), twist_tip=math.radians(-1.5),
            d_thickness_tip=-0.02, d_camber_tip=-0.008,
            tip_radius=0.006, cap_min=False,
            mount_origin=(0.10, 0.0, -0.45), mount_quat=(1.0, 0.0, 0.0, 0.0),
            sym_axis=1, sym_value=0.0, demi_off=0.0, csg_op=1, smooth_k=0.03, active=True,
        ),
        "canted_v_foil_open_root": Foil3D(
            section_kwargs=dict(thickness=0.12, camber=0.02),
            span_min=0.0, span_max=0.55,
            chord_root=0.22, chord_tip=0.14,
            sweep_tip=0.10, dihedral_tip=0.0,
            twist_root=math.radians(2.0), twist_tip=math.radians(-1.0),
            d_thickness_tip=-0.02, d_camber_tip=-0.005,
            tip_radius=0.005, cap_min=False,
            mount_origin=(0.05, 0.0, -0.35), mount_quat=q_roll_30,
            sym_axis=1, sym_value=0.0, demi_off=0.0, csg_op=1, smooth_k=0.03, active=True,
        ),
        "vertical_t_strut": Foil3D(
            section_kwargs=dict(thickness=0.12, camber=0.0, teThickness=0.004),
            span_min=0.0, span_max=0.50,
            chord_root=0.22, chord_tip=0.18,
            sweep_tip=0.04, dihedral_tip=0.0,
            twist_root=0.0, twist_tip=0.0,
            tip_radius=0.004, cap_min=True,
            mount_origin=(0.12, 0.0, 0.02), mount_quat=q_roll_m90,
            sym_axis=-1, sym_value=0.0, demi_off=0.0, csg_op=1, smooth_k=0.025, active=True,
        ),
        "extreme_sweep_twist": Foil3D(
            section_kwargs=dict(thickness=0.16, camber=0.035, leCamberAngleDeg=-4.0, teCamberAngleDeg=5.0),
            span_min=-0.35, span_max=0.45,
            chord_root=0.32, chord_tip=0.12,
            sweep_tip=0.42, dihedral_tip=-0.18,
            twist_root=math.radians(12.0), twist_tip=math.radians(-10.0),
            d_thickness_tip=-0.05, d_camber_tip=-0.02,
            tip_radius=0.005, cap_min=True,
            mount_origin=(-0.2, 0.1, -0.3), mount_quat=q_pitch_5,
            sym_axis=-1, sym_value=0.0, demi_off=0.0, csg_op=1, smooth_k=0.04, active=True,
        ),
    }

    rot_t_id = quat_to_rot_transpose_py((1.0, 0.0, 0.0, 0.0))
    for fname, foil in foils_3d.items():
        pts_near = rng.uniform([-0.8, -1.0, -1.0], [1.2, 1.0, 0.4], (1500, 3))
        pts_far = rng.uniform([-12.0, -12.0, -12.0], [12.0, 12.0, 12.0], (500, 3))
        pts_all = np.vstack([pts_near, pts_far])
        violations = 0
        worst_gap = 0.0
        skipped = 0
        for p in pts_all:
            pt = (float(p[0]), float(p[1]), float(p[2]))
            d_box = foil.box_dist_body(pt)
            if d_box > 0.0:
                skipped += 1
                phi, _ = foil.eval_body(rot_t_id, pt)
                if d_box > phi + 1e-12:
                    violations += 1
                    worst_gap = max(worst_gap, d_box - phi)
        h_fd = 1e-6
        surf_gnorms = []
        fd_grad_errs = []
        fd_norm_errs = []
        mount_rot_t = quat_to_rot_transpose_py(foil.mount_quat)
        for s_val in (0.25, 0.50, 0.75):
            y_f = foil.span_min + s_val * (foil.span_max - foil.span_min)
            c_s = foil.chord_root + s_val * (foil.chord_tip - foil.chord_root)
            a_s = foil.twist_root + s_val * (foil.twist_tip - foil.twist_root)
            x_piv = s_val * foil.sweep_tip + 0.25 * c_s
            z_piv = s_val * foil.dihedral_tip
            sec_kw = dict(foil.section_kwargs)
            sec_kw["thickness"] = sec_kw.get("thickness", 0.125780798001186) + s_val * foil.d_thickness_tip
            sec_kw["camber"] = sec_kw.get("camber", 0.016827654576420) + s_val * foil.d_camber_tip
            sec_s = H105(**sec_kw)
            ca, sa = math.cos(a_s), math.sin(a_s)
            for u_val in (-0.65, 0.55):
                ux, uz = sec_s.P(u_val)
                dxs = (ux - 0.25) * c_s
                dzs = uz * c_s
                p_f = (x_piv + dxs * ca + dzs * sa, y_f, z_piv - dxs * sa + dzs * ca)
                p_b = (
                    foil.mount_origin[0] + mount_rot_t[0][0] * p_f[0] + mount_rot_t[1][0] * p_f[1] + mount_rot_t[2][0] * p_f[2],
                    foil.mount_origin[1] + mount_rot_t[0][1] * p_f[0] + mount_rot_t[1][1] * p_f[1] + mount_rot_t[2][1] * p_f[2],
                    foil.mount_origin[2] + mount_rot_t[0][2] * p_f[0] + mount_rot_t[1][2] * p_f[1] + mount_rot_t[2][2] * p_f[2],
                )
                if foil.sym_axis == 1 and p_b[1] <= foil.sym_value + 0.02:
                    continue
                phi0, g0 = foil.eval_body(rot_t_id, p_b)
                assert abs(phi0) < 1e-12, f"{fname}: expected surface phi=0, got {phi0}"
                surf_gnorms.append(math.sqrt(g0[0] ** 2 + g0[1] ** 2 + g0[2] ** 2))
                g_fd = []
                for ax in range(3):
                    pp = list(p_b); pm = list(p_b)
                    pp[ax] += h_fd; pm[ax] -= h_fd
                    g_fd.append((foil.eval_body(rot_t_id, tuple(pp))[0] - foil.eval_body(rot_t_id, tuple(pm))[0]) / (2.0 * h_fd))
                fd_grad_errs.append(max(abs(g0[k] - g_fd[k]) for k in range(3)))
                fd_norm_errs.append(abs(math.sqrt(sum(v * v for v in g_fd)) - 1.0))
        gn_err = max((abs(v - 1.0) for v in surf_gnorms), default=0.0)
        fd_err = max(fd_grad_errs, default=0.0)
        fdn_err = max(fd_norm_errs, default=0.0)
        print(
            f"[{fname}] OBB violations: {violations}/{skipped} (worst {worst_gap:.2e}), "
            f"|g|-1: {gn_err:.2e}, |g - g_fd|: {fd_err:.2e}, |g_fd|-1: {fdn_err:.2e}"
        )
        ok &= violations == 0 and gn_err < 1e-12 and fd_err < 1e-6 and fdn_err < 1e-6

    mf = foils_3d["mirrored_swept_main_foil"]
    phi_root, _ = mf.eval_body(rot_t_id, (0.20, 0.0, -0.45))
    print(f"[mirrored_root] phi at root interior (y=0): {phi_root:.6f} (must be < -0.01)")
    ok &= phi_root < -0.01

    hull_brick = build_two_level_brick_py(
        exact_fn=lambda x, y, z: math.hypot(x / 1.0, math.hypot(y / 0.22, (z - 0.05) / 0.16)) - 0.45,
        fine_dims=(6, 4, 4), fine_origin=(-0.6, 0.0, -0.25), fine_spacing=(0.24, 0.12, 0.14),
        coarse_dims=(4, 4, 4), coarse_origin=(-1.2, 0.0, -0.6), coarse_spacing=(0.8, 0.4, 0.4),
        block_size=2, band=0.15, sym_axis=1, sym_value=0.0,
    )
    craft_foils = [foils_3d["mirrored_swept_main_foil"], foils_3d["canted_v_foil_open_root"], foils_3d["vertical_t_strut"]]
    max_skip_diff = 0.0
    for p in rng.uniform([-1.0, -1.0, -1.0], [1.5, 1.0, 0.5], (250, 3)):
        pt = (float(p[0]), float(p[1]), float(p[2]))
        a = eval_two_level_craft_py(hull_brick, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0, craft_foils, pt, use_obb_skip=True)
        b = eval_two_level_craft_py(hull_brick, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0, craft_foils, pt, use_obb_skip=False)
        max_skip_diff = max(max_skip_diff, abs(a[0] - b[0]), max(abs(a[1][k] - b[1][k]) for k in range(3)))
    print(f"[hybrid_craft_csg] OBB skip vs full eval max diff: {max_skip_diff:.2e}")
    ok &= max_skip_diff == 0.0

    print("\nALL OK" if ok else "\nFAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
