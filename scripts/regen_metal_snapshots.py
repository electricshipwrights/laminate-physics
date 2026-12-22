#!/usr/bin/env python3
"""
Deterministic generator and staleness checker for all 9 checked-in Apple Metal
shader snapshots (`*/generated_*.metal`) from current Laminate v2 `.lay` sources.

Usage:
  # Regenerate all 9 checked-in Metal snapshots and verify Source-Closure hashes:
  LAM_BIN=/path/to/lam python3 scripts/regen_metal_snapshots.py

  # Verify all checked-in generated_*.metal files match current .lam/.lay sources:
  python3 scripts/regen_metal_snapshots.py --check
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from lam_cli import find_lam_bin


@dataclass(frozen=True)
class SnapshotSpec:
    output_rel: str
    corpus_rel: str
    entries: tuple[str, ...]

    @property
    def is_pipeline(self) -> bool:
        return len(self.entries) > 1


# Authoritative manifest of all 9 checked-in Metal shader snapshots.
SNAPSHOT_SPECS: tuple[SnapshotSpec, ...] = (
    SnapshotSpec(
        output_rel="lam_ad/generated_ad2_vertex_grad.metal",
        corpus_rel="lam_ad/kochin_ad.lay",
        entries=("ad2_mesh_vertex_grad",),
    ),
    SnapshotSpec(
        output_rel="lam_hydro/generated_2dof.metal",
        corpus_rel="lam_hydro/hydrostatics.lay",
        entries=("g5_batch_2dof_eq",),
    ),
    SnapshotSpec(
        output_rel="lam_interfoam/generated_interfoam_pipeline.metal",
        corpus_rel="lam_interfoam/interfoam.lay",
        entries=(
            "if1a_cicsam_limiters",
            "if1b_cicsam_advance",
            "if2_mom_sa_predict",
            "if2_mom_les_predict",
            "if3_prgh_rhs_init",
            "if4_prgh_poisson",
            "if5_vel_correct",
        ),
    ),
    SnapshotSpec(
        output_rel="lam_kochin/generated_k3_kochin.metal",
        corpus_rel="lam_kochin/kochin.lay",
        entries=("k3_kochin_spectrum",),
    ),
    SnapshotSpec(
        output_rel="lam_kochin/generated_k5_kelvin.metal",
        corpus_rel="lam_kochin/kochin.lay",
        entries=("k5_kelvin_wake",),
    ),
    SnapshotSpec(
        output_rel="lam_les/generated_les4_step.metal",
        corpus_rel="lam_les/les.lay",
        entries=("les4_d3q19_les_step",),
    ),
    SnapshotSpec(
        output_rel="lam_seakeeping/generated_seakeeping_pipeline.metal",
        corpus_rel="lam_seakeeping/seakeeping.lay",
        entries=(
            "sk0_sdf_hull",
            "sk2_mom_sa_predict",
            "sk3_prgh_rhs_init",
            "sk4_prgh_poisson",
            "sk1a_cicsam_limiters",
            "sk1b_cicsam_advance",
            "sk5_vel_correct",
            "sk6_forces_moments",
        ),
    ),
    SnapshotSpec(
        output_rel="lam_urans/generated_u4_urans.metal",
        corpus_rel="lam_urans/urans.lay",
        entries=("u4_d3q19_sa_urans_step",),
    ),
    SnapshotSpec(
        output_rel="lam_vof/generated_vof3d_pipeline.metal",
        corpus_rel="lam_vof/vof3d.lay",
        entries=(
            "vof1_mules_limiters",
            "vof2_mules_advance",
        ),
    ),
)

_PKG_RE = re.compile(r"^\s*package\s+([A-Za-z0-9_.]+)\s*$", re.MULTILINE)
_CLOSURE_LINE_RE = re.compile(r"^//\s{2,}([A-Za-z0-9_./-]+):\s*([0-9a-f]{64})\s*$")
_KERNEL_MARKER_RE = re.compile(r"^// === Kernel: ([A-Za-z0-9_]+) ===$")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_source_index(root: str) -> dict[str, tuple[str, str]]:
    """
    Maps `<package>/<filename>` -> `(rel_path, sha256_hex)` across all repo `.lam`/`.lay` files.
    """
    index: dict[str, tuple[str, str]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in {".git", ".worktrees", "docs", "__pycache__"} and not d.startswith(".")
        )
        for fn in sorted(filenames):
            if not (fn.endswith(".lam") or fn.endswith(".lay")):
                continue
            abs_p = os.path.join(dirpath, fn)
            rel_p = os.path.relpath(abs_p, root).replace(os.sep, "/")
            with open(abs_p, "r", encoding="utf-8") as f:
                text = f.read()
            m = _PKG_RE.search(text)
            if not m:
                continue
            key = f"{m.group(1)}/{fn}"
            if key in index:
                raise RuntimeError(f"Duplicate package/file key {key!r}: {index[key][0]} vs {rel_p}")
            index[key] = (rel_p, sha256_file(abs_p))
    return index


def discover_repo_metal_snapshots(root: str) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in {".git", ".worktrees", "__pycache__"} and not d.startswith(".")
        )
        for fn in sorted(filenames):
            if fn.startswith("generated_") and fn.endswith(".metal"):
                abs_p = os.path.join(dirpath, fn)
                found.append(os.path.relpath(abs_p, root).replace(os.sep, "/"))
    return sorted(found)


def _split_sections(spec: SnapshotSpec, text: str) -> tuple[list[tuple[str, str]], list[str]]:
    errors: list[str] = []
    lines = text.splitlines()
    if not spec.is_pipeline:
        return [(spec.entries[0], text)], errors

    markers: list[tuple[int, str]] = []
    for idx, line in enumerate(lines):
        m = _KERNEL_MARKER_RE.match(line)
        if m:
            markers.append((idx, m.group(1)))

    found_names = tuple(name for _, name in markers)
    if found_names != spec.entries:
        errors.append(
            f"kernel section markers mismatch: expected {list(spec.entries)}, found {list(found_names)}"
        )

    sections: list[tuple[str, str]] = []
    for i, (start_idx, name) in enumerate(markers):
        end_idx = markers[i + 1][0] if i + 1 < len(markers) else len(lines)
        sections.append((name, "\n".join(lines[start_idx + 1 : end_idx])))
    return sections, errors


def check_snapshot(spec: SnapshotSpec, root: str, src_index: dict[str, tuple[str, str]]) -> tuple[bool, list[str], int]:
    path = os.path.join(root, spec.output_rel)
    if not os.path.isfile(path):
        return False, [f"missing file: {spec.output_rel}"], 0

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    line_count = len(text.splitlines())
    sections, errors = _split_sections(spec, text)

    for entry_name, sec_text in sections:
        sec_lines = sec_text.splitlines()
        in_closure = False
        closure_entries: list[tuple[str, str]] = []
        for ln in sec_lines:
            if ln.strip() == "// Source-Closure:":
                in_closure = True
                continue
            if in_closure:
                m = _CLOSURE_LINE_RE.match(ln)
                if m:
                    closure_entries.append((m.group(1), m.group(2)))
                else:
                    in_closure = False
                    break

        if not closure_entries:
            errors.append(f"[{entry_name}] missing or empty `// Source-Closure:` header")
            continue

        for key, recorded_sha in closure_entries:
            if key not in src_index:
                errors.append(f"[{entry_name}] Source-Closure references unknown source {key!r}")
                continue
            rel_p, cur_sha = src_index[key]
            if recorded_sha != cur_sha:
                errors.append(
                    f"[{entry_name}] stale {rel_p}: snapshot={recorded_sha[:12]} current={cur_sha[:12]}"
                )

        if not re.search(rf"^kernel\s+void\s+\S*__{re.escape(entry_name)}_\w+\s*\(", sec_text, re.MULTILINE):
            errors.append(f"[{entry_name}] missing `kernel void ...__{entry_name}_*(` definition")

    return len(errors) == 0, errors, line_count


def _compile_entry_metal(lam_bin: str, corpus_abs: str, entry: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    cmd = [lam_bin, "compile", "-corpus", corpus_abs, "-entry", entry, "-out", out_dir]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"`lam compile` failed for {os.path.relpath(corpus_abs, ROOT)}:{entry} (exit {res.returncode}):\n"
            f"{res.stdout}\n{res.stderr}"
        )
    metal_path = os.path.join(out_dir, "kernel.metal")
    if not os.path.isfile(metal_path):
        raise RuntimeError(f"`lam compile` did not emit {metal_path}")
    with open(metal_path, "r", encoding="utf-8") as f:
        return f.read()


def regen_snapshot(lam_bin: str, spec: SnapshotSpec, root: str, work_root: str) -> tuple[str, int]:
    corpus_abs = os.path.join(root, spec.corpus_rel)
    if not os.path.isfile(corpus_abs):
        raise RuntimeError(f"Corpus not found: {spec.corpus_rel}")

    if not spec.is_pipeline:
        entry = spec.entries[0]
        kdir = os.path.join(work_root, spec.output_rel.replace("/", "_") + "__" + entry)
        msl = _compile_entry_metal(lam_bin, corpus_abs, entry, kdir)
        out_text = msl if msl.endswith("\n") else msl + "\n"
    else:
        parts: list[str] = []
        for idx, entry in enumerate(spec.entries):
            kdir = os.path.join(work_root, f"{spec.output_rel.replace('/', '_')}__{idx}_{entry}")
            msl = _compile_entry_metal(lam_bin, corpus_abs, entry, kdir)
            parts.append(f"// === Kernel: {entry} ===\n" + msl)
        out_text = "\n\n".join(parts) + "\n"

    out_abs = os.path.join(root, spec.output_rel)
    with open(out_abs, "w", encoding="utf-8") as f:
        f.write(out_text)
    return spec.output_rel, len(out_text.splitlines())


def run_check(root: str, specs: tuple[SnapshotSpec, ...], full_repo_coverage: bool) -> int:
    src_index = build_source_index(root)
    failures = 0

    if full_repo_coverage:
        expected = sorted(s.output_rel for s in SNAPSHOT_SPECS)
        actual = discover_repo_metal_snapshots(root)
        if actual != expected:
            extra = sorted(set(actual) - set(expected))
            missing = sorted(set(expected) - set(actual))
            if extra:
                print(f"[FAIL] Unmanaged generated_*.metal files in repo: {extra}")
            if missing:
                print(f"[FAIL] Missing expected generated_*.metal files: {missing}")
            failures += 1

    for spec in specs:
        ok, errs, nlines = check_snapshot(spec, root, src_index)
        if ok:
            print(f"[PASS] {spec.output_rel} ({nlines:,} lines, {len(spec.entries)} kernel(s))")
        else:
            failures += 1
            print(f"[FAIL] {spec.output_rel}")
            for e in errs:
                print(f"       {e}")

    if failures:
        print(f"\nMetal snapshot check FAILED ({failures} issue(s)). Run `python3 scripts/regen_metal_snapshots.py` to regenerate.")
        return 1
    print(f"\nAll {len(specs)} Metal snapshot(s) match current Laminate sources.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Regenerate or verify all 9 checked-in Laminate Apple Metal shader snapshots."
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Verify Source-Closure SHA-256 hashes and kernel markers without writing files.",
    )
    ap.add_argument(
        "--only",
        default="",
        help="Optional substring filter on snapshot path (e.g. 'kochin' or 'interfoam').",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="Parallel `lam compile` workers during regeneration (default: 4).",
    )
    args = ap.parse_args()

    specs = tuple(s for s in SNAPSHOT_SPECS if not args.only or args.only in s.output_rel)
    if not specs:
        print(f"No snapshots matched --only={args.only!r}", file=sys.stderr)
        return 2

    if args.check:
        return run_check(ROOT, specs, full_repo_coverage=(not args.only))

    lam_bin = find_lam_bin(ROOT)
    print(f"Using Laminate compiler: {lam_bin}")
    print(f"Regenerating {len(specs)} Metal snapshot(s) ({sum(len(s.entries) for s in specs)} kernel compilations)...")

    with tempfile.TemporaryDirectory(prefix="lam_regen_metal_") as tmpdir:
        jobs = max(1, min(args.jobs, len(specs)))
        if jobs == 1:
            results = [regen_snapshot(lam_bin, spec, ROOT, tmpdir) for spec in specs]
        else:
            results_map: dict[str, int] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
                futs = {
                    pool.submit(regen_snapshot, lam_bin, spec, ROOT, tmpdir): spec
                    for spec in specs
                }
                for fut in concurrent.futures.as_completed(futs):
                    rel_path, nlines = fut.result()
                    results_map[rel_path] = nlines
            results = [(s.output_rel, results_map[s.output_rel]) for s in specs]

    for rel_path, nlines in results:
        print(f"  wrote {rel_path} ({nlines:,} lines)")

    print("\nVerifying regenerated Source-Closure SHA-256 hashes...")
    return run_check(ROOT, specs, full_repo_coverage=(not args.only))


if __name__ == "__main__":
    raise SystemExit(main())
