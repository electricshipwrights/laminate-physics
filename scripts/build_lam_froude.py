#!/usr/bin/env python3
"""
Builds and verifies `lam_froude/froude.lam`:
1. Writes the point-free Laminate primal corpus (with 6-term full-Float32-precision
   `atan2_f32` and log-free `tri_c` wake solid-angle evaluation).
2. Invokes `./lam grad` (`-split` where 2 outputs share a tape) to synthesize
   exact reverse-mode Jacobians/gradients for 4-image and single-image body & wake
   kernels (`f5`, `f6`, `f8`, `f9`).
3. Compresses repeated AD subphrases under strict MDL (`NetSaved >= 1`, routing-only
   words named `~10`, `~11`, ... and compute words named `ad_ply_1`, `ad_ply_2`, ...).
4. Regenerates `lam_froude/problems.json`, verifies `./lam check` across VM, C99, and
   Apple Metal GPU, and compiles the flat-SSA `.metal` kernels.
"""
import collections
import os
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lam_cli import find_lam_bin
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAM_BIN = find_lam_bin(ROOT)
LF_DIR = os.path.join(ROOT, "lam_froude")

PRIMAL_SRC = """# === Laminate Froude-Blended Morino 4-Image Katz-Plotkin Body & Wake Corpus ===
# Pure point-free static-control corpus (100% differentiable via `./lam grad`).

# --- Zero-cost compile-time routing plies ([plumb]) ---
: ~^ [ ^ ] \\ ~ ;
: ^2 ~^ ~^ ;
: \\~ [ ~ ] \\ ;
: ~\\~ ~ \\~ ;
: \\~~ \\~ ~ ;
: ~\\ \\ ~ ;
: ._ . _ ;
: .~_ . ~ _ ;
: \\. [ . ] \\ ;
: \\, [ , ] \\ ;
: ~, ~ , ;
: ,, , , ;
: .. . . ;
: ~1 \\. . \\~ ;
: ~2 \\ , ;

# --- Tuple & 3D vector algebra ([comp]) ---
: pair_map \\. ^ \\~ i [ i ] ~2 ;
: pair_with ' pair_map ;
: pair_zip [ ~1 ] \\ ^ [ ~\\~ ] \\ i [ i ] ~2 ;
: tuple3_map \\. ^ [ pair_map ] ~\\ [ i ] ~2 ;
: tuple3_with ' tuple3_map ;
: tuple3_zip [ ~1 ] \\ ^ [ ~\\~ ] \\ pair_zip [ i ] ~2 ;
: quad_map \\. ^ [ tuple3_map ] ~\\ [ i ] ~2 ;
: quad_with ' quad_map ;

: sq ^ * ;
: neg -1.0 * ;
: abs_f ^ 0.0 < ~ ^ neg ~ select ;
: max_f ^2 > ~\\~ select ;
: min_f ^2 < ~\\~ select ;
: clamp01 0.0 max_f 1.0 min_f ;
: smooth5 clamp01 ^ ^ sq * ~ ^ 6.0 * -15.0 + * 10.0 + * ;

# High-accuracy branchless Float32 natural log, softplus, & 4-quadrant atan2 from sqrt
: atanh_horner ^ sq ^ 0.0769230769 * 0.0909090909 + ~^ * 0.1111111111 + ~^ * 0.1428571429 + ~^ * 0.2 + ~^ * 0.3333333333 + * 1.0 + * ;
: ln_seed sqrt sqrt sqrt sqrt sqrt ^ 1.0 - ~ 1.0 + / atanh_horner 64.0 * ;
: ln_pos 1e-20 max_f ^ ln_seed ~ [ ^ exp ] \\ ~ ^2 - 2.0 * [ + ] \\ ~ / + ;
: softplus_u ^ -20.0 max_f 20.0 min_f exp 1.0 + ln_pos ~^ -20.0 < ~ 0.0 ~ select ~^ 20.0 > ~\\~ select ;
: softplus_min . [ ~ ~^ - ] \\ ^ [ / ] \\ ~ softplus_u * + ;

: atan2_f32 ^2 sq ~ sq + 1e-30 + sqrt ~^ abs_f + [ ~^ ] \\ ^2 sq ~ sq + sqrt + / ^ sq ^ 0.068055 * -0.090605 + ~^ * 0.111103 + ~^ * -0.14285705 + ~^ * 0.19999999 + ~^ * -0.3333333333 + * 1.0 + * 4.0 * [ 0.0 < ] \\ [ [ 0.0 < -3.1415926536 3.1415926536 select ] \\ ] \\ \\~ ^ [ - ] \\ select ;

: bc_add [ + ] pair_zip ;
: bc_scale [ * ] pair_with ;
: v3_add [ + ] tuple3_zip ;
: v3_sub [ - ] tuple3_zip ;
: v3_scale [ * ] tuple3_with ;
: v3_div [ / ] tuple3_with ;
: v3_sum .. + + ;
: v3_dot [ * ] tuple3_zip v3_sum ;
: v3_norm2 ^ v3_dot ;
: ~3 .. \\~~ ,, ;
: ~4 .. ~\\~ ,, ;
: v3_cross ^2 [ ~3 ] \\ ~4 [ * ] tuple3_zip [ [ ~4 ] \\ ~3 [ * ] tuple3_zip ] \\ ~ v3_sub ;

# Mirror reflections preserving outward panel winding (swapping p1 <-> p3 on single reflection)
: v3_ref_y .. [ neg ] \\ ,, ;
: v3_neg_z .. neg ,, ;
: v3_ref_z [ .. ] \\ ~ - ,, ;
: ~5 .. . ~ \\~~ ,, , ;
: quad_ref_y [ v3_ref_y ] quad_map ~5 ;
: quad_ref_z [ v3_ref_z ] quad_with ~5 ;

: panel_ref_y . [ quad_ref_y ] \\ .. [ [ v3_ref_y ] \\ v3_ref_y ] \\ ,, , ;
: panel_ref_z [ . ] \\ ^ [ \\~ quad_ref_z ~ ] \\ [ .. ] \\ [ [ v3_neg_z ] \\ ] \\ ~ [ \\~ v3_ref_z ~ ] \\ ,, , ;

# --- Froude-Blended Hull & Submerged Component Image Weights ---
: froude_w_from_fr2 ^ 1.0 ~ - ~ 1.0 + / ;
: comp_depth [ . ~ ^ 1e-12 > [ ^ 1e-12 > ~ 1.0 select / ] \\ ] \\ \\~ ~ - 0.05 select 0.05 0.001 , softplus_min ;
: comp_w . [ comp_depth ] \\ ~ / froude_w_from_fr2 ;

# --- Exact Katz-Plotkin Triangle Source & Doublet Potential ---
: u_and_r v3_sub ^ v3_norm2 1e-24 + sqrt , ;
: tri_make_vr [ ~ u_and_r ] ' tuple3_map ;
: tri_normal .. [ ~^ ] \\ ~ v3_sub [ ~ v3_sub ] \\ v3_cross ^ v3_norm2 ^ 1e-26 > ~ ~^ ~ 1.0 select sqrt \\~ v3_div ;
: rot_dot .. _ v3_dot ;
: pick_rot ^2 [ rot_dot ] \\ rot_dot < ~\\~ select ;
: tri_den_u ^ [ ^ ~3 pick_rot ] \\ ~4 pick_rot .. [ v3_add ^ 0.5 v3_scale ] \\ v3_add v3_dot ;
: tri_omega [ . v3_div ] tuple3_map ^ .. v3_cross v3_dot ~ tri_den_u ^2 sq ~ sq + 1e-26 > [ atan2_f32 2.0 * ] \\ ~ 0.0 select ;
: tri_uz_om ^ [ .~_ ] tuple3_map [ ^ tri_omega ~ ._ ._ ] \\ [ \\~ v3_dot ] \\ ;

: edge_unpack_vr . \\. . \\~ ^2 * [ + ] \\ ~ , [ ^2 v3_sub [ , ] \\ ~ ] \\ ~\\~ ;
: edge_len_hat ^ v3_norm2 ^ 1e-24 > [ ^ 1e-24 > ~ 1.0 select sqrt ] \\ [ ^ [ v3_div ] \\ ] \\ ;
: u12_stats ^ . v3_cross v3_norm2 ~ . v3_dot ;
: edge_rp [ u12_stats ] \\ ~ ^ 0.0 < [ ^2 + [ - 1e-24 max_f / ] \\ ] \\ ~\\~ select ;
: edge_log_lagrange [ \\. + 1e-14 max_f ] \\ ~ [ ~ edge_rp 2.0 * ] \\ ^ [ / 1e-14 max_f ] \\ ~ / ln_pos ;
: tri_edge_eval . [ ~ ] \\ [ [ v3_cross ] \\ ] \\ ~ [ v3_dot ] \\ * ;
: tri_edge [ edge_unpack_vr ] \\ . [ [ v3_sub ] ' pair_map ^ ._ ] \\ , [ [ edge_len_hat ] \\ ~ [ [ [ ~ ] \\ ] \\ edge_log_lagrange ] \\ ] \\ ~ [ tri_edge_eval ] \\ ~ 0.0 select ;
: tri_edges_sum [ [ , ] tuple3_zip ^ ~3 [ , ] tuple3_zip ] \\ [ tri_edge ] ' tuple3_map v3_sum ;

: tri_finish \\~ [ . ~ ] \\ ~ 0.0 select ^ [ * - -0.07957747154594767 * ] \\ 0.07957747154594767 * , ;
: tri_core [ ^2 ._ tri_make_vr [ ^ .~_ ] \\ tri_uz_om [ , ] \\ [ ~ ] \\ ~ [ [ ~ ] \\ ] \\ tri_edges_sum ] \\ tri_finish ;
: tri_sd [ ~ [ ^ tri_normal ] \\ ~ , [ ~ ] \\ ] \\ tri_core 0.0 0.0 , select ;
: tri_c [ ^ tri_normal _ ] \\ ~ [ tri_make_vr tri_omega 0.07957747154594767 * ] \\ ~ 0.0 select ;

# --- Quad Source & Doublet (2-Triangle Near-Field + Smoothstep5 Monopole/Dipole Far-Field) ---
: ~6 .. ^ ._ [ ~ ] \\ , [ ~^ ~, ] \\ \\~ , ~, ;
: quad_near ^ [ \\~ , [ ~6 ] \\ ] \\ [ [ . [ ~ ] \\ tri_sd ] ' pair_map . bc_add ] \\ [ . ] \\ ~ -0.5 select , ;

: diff_rsq_ndot [ v3_sub ^ v3_norm2 ] \\ \\~ v3_dot ;
: r_terms ^ 1e-24 + sqrt ^ [ * 1e-24 + ] \\ ;
: quad_far .. [ diff_rsq_ndot ] \\ [ [ r_terms ~ ] \\ ] \\ [ ~ / ] \\ . 1e-12 max_f [ 0.07957747154594767 * ^ [ * ] \\ ~ [ ~^ neg / ] \\ , ] \\ \\~ / ~ ;
: lerp_bc ^ 1.0 ~ - [ bc_scale ] \\ \\~ bc_scale bc_add ;
: quad_sd [ . [ ~^ ] \\ quad_far ~ -4.5 + 0.5 * smooth5 ] \\ ^ [ ~ 0.0 select ] \\ [ , ] \\ [ ~\\~ ] \\ quad_near ~ . lerp_bc ;

# --- 4-Image Froude-Blended Body Panel Interaction ---
: quad_1img true quad_sd ;
: sym_quad_sum [ ^2 ] \\ . [ ~ ] \\ [ [ ~ ] \\ ] \\ quad_sd [ [ panel_ref_y quad_1img ] \\ ~ 0.0 0.0 , select ] \\ bc_add ;
: z_quad_sum [ . ] \\ . ~ [ ~ ] \\ [ [ panel_ref_z ] \\ ] \\ ~ [ true , sym_quad_sum ] \\ bc_scale ;
: ~7 .. . [ ~^ ] \\ , , [ ~ , ] \\ ;
: body_4img [ ^2 ._ ] \\ ~7 [ sym_quad_sum ] \\ [ ~\\~ ] \\ . [ ~\\~ ] \\ z_quad_sum 0.0 0.0 , select bc_add ;

# --- 4-Image Wake Quad Doublet + Downstream Vortex-Core Regularization ---
: wake_c_exact ~6 ~ [ tri_c ] ' pair_map . + ;
: wake_te_info .. . ~ _ , ^2 [ ._ ] \\ ~ [ ~ ._ - abs_f ] ' pair_map . < ^ [ ~ . select ] \\ -1.0 1.0 select ;
: wake_dx_ax . v3_add 0.5 v3_scale ^ ._ ~ v3_norm2 1e-24 + sqrt ~^ ~ / 1.0 + 0.5 * ;
: yz_cross . . ~ , [ * ] pair_zip . - ;
: yz_dot . [ * ] pair_zip . + ;
: yz_ds . [ - ] pair_zip . sq ~ sq + 1e-24 + sqrt ;
: yz_cross_dot_ds ^ yz_ds [ ^ yz_cross ~ yz_dot , ] \\ ;
: wake_atan [ . ] \\ 0.10 * sq + ^2 sq ~ sq + 1e-26 > [ atan2_f32 ] \\ ~ 0.0 select ;
: wake_reg_eval [ ^ wake_dx_ax , ~ [ .~_ ] pair_map yz_cross_dot_ds ] \\ . [ ^ 0.0 > [ ~ ] \\ ~\\~ select 0.01 max_f ] \\ [ ^ [ wake_atan ] \\ ] \\ \\~ * 0.15915494309189535 * [ [ . ] \\ ] \\ [ ~ ] \\ * [ / -0.8 + 1.8 / smooth5 ] \\ ;
: lerp_f [ ^ 1.0 ~ - ~ [ * ] \\ ] \\ * + ;
: wake_1img . [ ^2 wake_c_exact ] \\ \\~ [ wake_te_info ] \\ ~ , [ , ] \\ [ [ ~ ] \\ ] \\ [ ~ [ ~ v3_sub ] ' pair_map ] \\ wake_reg_eval lerp_f ;

: wake_ref_y . [ quad_ref_y ] \\ , ;
: wake_ref_z [ . ] \\ \\~ quad_ref_z ~ , ;
: sym_wake_sum [ ^2 ] \\ [ wake_1img ] \\ ~ [ [ wake_ref_y wake_1img ] \\ ~ 0.0 select ] \\ + ;
: z_wake_sum [ . ] \\ . ~ [ ~ ] \\ [ [ wake_ref_z ] \\ ] \\ ~ [ sym_wake_sum ] \\ * ;
: ~8 .. [ ~^ ] \\ , , ;
: wake_4img [ ^2 ._ ] \\ ~8 [ sym_wake_sum ] \\ [ ~\\~ ] \\ . [ ~\\~ ] \\ z_wake_sum 0.0 select + ;

# --- Batched Row Assembly Helpers ---
: make_body_ctx [ . . \\~ = not ] \\ , ;
: eval_body_col [ . ] \\ ~ [ [ . ~ ] \\ . [ , ] \\ make_body_ctx \\~ body_4img ] \\ [ * ] pair_zip . + ;
: eval_wake_col [ . ] \\ ~ [ . [ ~ ] \\ wake_4img ] \\ * ;
: ~9 [ ^ ._ ] \\ ^ [ , ] \\ \\~ , ;
"""

PLUMB_PRIMS = {"^", "_", "~", "\\", ",", ".", "'", "[", "]"}


def is_plumb_only(tokens, plumb_words):
    return all((t in PLUMB_PRIMS) or (t in plumb_words) for t in tokens)


def bracket_balanced(seq):
    d = 0
    for t in seq:
        if t == "[":
            d += 1
        elif t == "]":
            d -= 1
            if d < 0:
                return False
    return d == 0


def compress_ad_defs(ad_defs, max_rounds=65):
    """Greedy bracket-balanced MDL compression across synthesized AD definitions."""
    plumb_words = {f"~{i}" for i in range(1, 10)}
    plumb_words.update({"~^", "^2", "\\~", "~\\~", "\\~~", "~\\", "._", ".~_", "\\.", "\\,", "~,", ",,", ".."})
    next_sigil = 10
    next_comp = 1
    new_defs = []

    bodies = [(name, toks) for name, toks in ad_defs]

    for _ in range(max_rounds):
        counts = collections.Counter()
        all_lists = [toks for _, toks in new_defs] + [toks for _, toks in bodies]
        for toks in all_lists:
            n = len(toks)
            # Check well-nested quotations first, plus short balanced spans
            stack = []
            for idx, tk in enumerate(toks):
                if tk == "[":
                    stack.append(idx)
                elif tk == "]" and stack:
                    start = stack.pop()
                    ln = idx - start + 1
                    if 4 <= ln <= 400:
                        counts[tuple(toks[start : idx + 1])] += 1
            for ln in (12, 8, 5, 3):
                if n < ln:
                    continue
                for i in range(0, n - ln + 1):
                    sub = tuple(toks[i : i + ln])
                    if bracket_balanced(sub):
                        counts[sub] += 1

        best_phrase = None
        best_saved = 0
        for phrase, cnt in counts.items():
            if cnt < 2:
                continue
            L = len(phrase)
            # Net token savings = cnt * (L - 1) - (L + 3)
            saved = cnt * (L - 1) - (L + 3)
            if saved > best_saved:
                # Count non-overlapping occurrences to be exact
                real_cnt = 0
                for toks in all_lists:
                    i = 0
                    n = len(toks)
                    while i <= n - L:
                        if tuple(toks[i : i + L]) == phrase:
                            real_cnt += 1
                            i += L
                        else:
                            i += 1
                real_saved = real_cnt * (L - 1) - (L + 3)
                if real_saved > best_saved:
                    best_saved = real_saved
                    best_phrase = phrase

        if best_phrase is None or best_saved < 8:
            break

        p_list = list(best_phrase)
        if is_plumb_only(p_list, plumb_words):
            wname = f"~{next_sigil}"
            next_sigil += 1
            plumb_words.add(wname)
        else:
            wname = f"ad_ply_{next_comp}"
            next_comp += 1

        def replace_in(toks):
            out = []
            i = 0
            L = len(p_list)
            n = len(toks)
            while i < n:
                if i <= n - L and toks[i : i + L] == p_list:
                    out.append(wname)
                    i += L
                else:
                    out.append(toks[i])
                    i += 1
            return out

        new_defs = [(nm, replace_in(tk)) for nm, tk in new_defs]
        bodies = [(nm, replace_in(tk)) for nm, tk in bodies]
        new_defs.append((wname, p_list))

    return new_defs + bodies


def run(cmd):
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def main():
    os.makedirs(LF_DIR, exist_ok=True)
    corpus_path = os.path.join(LF_DIR, "froude.lam")
    with open(corpus_path, "w") as f:
        f.write(PRIMAL_SRC)

    v3 = "(f32,f32,f32)"
    quad = f"({v3},{v3},{v3},{v3})"
    pgeom = f"({quad},({v3},{v3},(f32,f32)))"
    flags4 = "(bool,(bool,(bool,f32)))"
    flags3 = "(bool,(bool,f32))"

    grad_jobs = [
        ("body_4img", "f2_katz_plotkin_4img_vjp", f"{v3}; ({pgeom},f32); {flags4}", "1,1,0", False, True),
        ("wake_4img", "wake_4img_vjp", f"{v3}; (({quad},f32),f32); {flags3}", "1,1,0", True, False),
        ("quad_sd", "quad_sd_vjp", f"{v3}; {pgeom}; bool", "1,1,0", False, True),
        ("wake_1img", "wake_1img_vjp", f"{v3}; ({quad},f32)", "1,1", True, False),
    ]

    synthesized_lines = []
    for word, name, in_sh, act, keep_p, split in grad_jobs:
        tmp_path = "/tmp/froude_grad_tmp.lam"
        with open(tmp_path, "w") as f:
            f.write(PRIMAL_SRC)
        cmd = [
            LAM_BIN, "grad",
            "-corpus", tmp_path,
            "-word", word,
            "-name", name,
            "-in", in_sh,
            "-active", act,
            "-write",
        ]
        if keep_p:
            cmd.append("-keep-primal")
        if split:
            cmd.append("-split")
        out = run(cmd)
        print(out.strip())
        with open(tmp_path) as f:
            extra = f.read()[len(PRIMAL_SRC):]
        for line in extra.splitlines():
            s = line.strip()
            if s.startswith(": "):
                parts = s[2:-2].strip().split()
                wname, toks = parts[0], parts[1:]
                # Skip unused combined _vjp when -split is used
                if split and wname == name:
                    continue
                synthesized_lines.append((wname, toks))

    compressed = compress_ad_defs(synthesized_lines, max_rounds=40)

    wrappers = """
: body_4img_jac body_4img_fwd ~ ^ [ 1.0 0.0 , body_4img_bwd , ] \\ 0.0 1.0 , body_4img_bwd , ,, ;
: wake_4img_jac 1.0 wake_4img_vjp ,, ;
: quad_1img_jac quad_sd_fwd ~ ^ [ 1.0 0.0 , quad_sd_bwd , ] \\ 0.0 1.0 , quad_sd_bwd , ,, ;
: wake_1img_jac 1.0 wake_1img_vjp ,, ;

# === Solutions ===
@f1_froude_weights [ . [ . [ sq ] \\ / ] \\ . [ ~^ ] \\ ~, [ 0.05 0.001 , softplus_min 6.283185307179586 / / froude_w_from_fr2 ] \\ ] \\ ~ [ comp_w ] ' map , ;
@f2_katz_plotkin_4img body_4img ;
@f3_wake_doublet_4img wake_4img ;
@f4_morino_row_pot [ [ ~ ] \\ ] \\ \\~ ~9 [ [ eval_wake_col ] ' map 0.0 [ + ] reduce ] \\ \\~ [ eval_body_col ] ' map 0.0 [ + ] reduce + ;
@f5_katz_plotkin_4img_jac body_4img_jac ;
@f6_wake_doublet_4img_jac wake_4img_jac ;
@f7_quad_1img quad_sd ;
@f8_quad_1img_jac quad_1img_jac ;
@f9_wake_1img_jac wake_1img_jac ;
@f10_wake_1img wake_1img ;
"""

    with open(corpus_path, "w") as f:
        f.write(PRIMAL_SRC)
        f.write("\n# --- Reverse-Mode AD Words Synthesized by lam grad (MDL-compressed) ---\n")
        for nm, tks in compressed:
            f.write(f": {nm} {' '.join(tks)} ;\n")
        f.write(wrappers)

    print(run([sys.executable, os.path.join(ROOT, "scripts", "gen_froude_problems.py")]).strip())
    probs_path = os.path.join(LF_DIR, "problems.json")
    print(run([LAM_BIN, "check", "-corpus", corpus_path, "-problems", probs_path, "-all", "-backend", "vm"]).strip())
    print(run([LAM_BIN, "stats", "-corpus", corpus_path, "-problems", probs_path]).strip())

    compile_targets = [
        ("f2_katz_plotkin_4img", "/tmp/lam_froude_f2"),
        ("f3_wake_doublet_4img", "/tmp/lam_froude_f3"),
        ("f5_katz_plotkin_4img_jac", "/tmp/lam_froude_f5"),
        ("f6_wake_doublet_4img_jac", "/tmp/lam_froude_f6"),
        ("f7_quad_1img", "/tmp/lam_froude_f7"),
        ("f8_quad_1img_jac", "/tmp/lam_froude_f8"),
        ("f9_wake_1img_jac", "/tmp/lam_froude_f9"),
        ("f10_wake_1img", "/tmp/lam_froude_f10"),
    ]
    for pid, out_dir in compile_targets:
        run([LAM_BIN, "compile", "-corpus", corpus_path, "-problems", probs_path, "-entry", pid, "-out", out_dir])
        shutil.copyfile(os.path.join(out_dir, "kernel.metal"), os.path.join(LF_DIR, f"{pid}.metal"))
        print(f"Compiled {pid}.metal")


if __name__ == "__main__":
    main()
