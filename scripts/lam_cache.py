#!/usr/bin/env python3
"""
Source-digest-keyed, per-user compilation cache and scratch directory helpers.

Prevents stale binary reuse across `.lam`/`.lay`/stdlib/compiler edits and avoids
executing binaries from predictable world-writable `/tmp/lam_*` paths (REVIEW P2-7).
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
import stat
import tempfile
from typing import Iterable

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
STDLIB_DIR = os.path.join(ROOT, "stdlib")

_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)")


def user_cache_root(env_var: str = "LAMINATE_CACHE_DIR") -> str:
    """Return a private (0700) per-user cache root owned by the current UID."""
    override = os.environ.get(env_var, "").strip()
    if override:
        root = os.path.abspath(override)
    else:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        root = os.path.join(tempfile.gettempdir(), f"laminate-physics-cache-{uid}")

    if os.path.lexists(root):
        st = os.lstat(root)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f"Refusing to use non-directory or symlink cache root: {root}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError(
                f"Refusing to use cache root {root} owned by uid {st.st_uid} (expected {os.getuid()})"
            )
        if st.st_mode & 0o077:
            os.chmod(root, 0o700)
    else:
        os.makedirs(root, mode=0o700, exist_ok=True)
        os.chmod(root, 0o700)
    return root


def user_work_dir(name: str, env_var: str = "LAMINATE_CACHE_DIR") -> str:
    """Return a private (0700) per-user scratch/work directory for intermediate buffers."""
    work_root = os.path.join(user_cache_root(env_var), "work")
    os.makedirs(work_root, mode=0o700, exist_ok=True)
    path = os.path.join(work_root, name)
    os.makedirs(path, mode=0o700, exist_ok=True)
    return path


def _discover_local_imports(seed_files: Iterable[str], repo_root: str = ROOT) -> list[str]:
    """Follow `import pkg.mod.*` statements to include cross-corpus local `.lam`/`.lay` deps."""
    queue = [os.path.abspath(p) for p in seed_files if os.path.isfile(p)]
    visited: set[str] = set()
    discovered: list[str] = []

    while queue:
        cur = queue.pop()
        if cur in visited:
            continue
        visited.add(cur)
        discovered.append(cur)
        try:
            with open(cur, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    m = _IMPORT_RE.match(line)
                    if not m:
                        continue
                    pkg, mod = m.group(1), m.group(2)
                    for ext in (".lam", ".lay"):
                        cand = os.path.abspath(os.path.join(repo_root, pkg, mod + ext))
                        if os.path.isfile(cand) and cand not in visited:
                            queue.append(cand)
        except OSError:
            continue

    return sorted(discovered)


def compute_source_digest(
    lam_bin: str,
    corpus_lay: str,
    key: str,
    extra_files: Iterable[str] = (),
) -> str:
    """
    Compute a content SHA-256 fingerprint over:
      - the compiler binary (`lam_bin`, resolved through symlinks),
      - the corpus `.lay`/`.lam` files and sibling files in its directory,
      - all `stdlib/*.lam` and `stdlib/*.lay` files,
      - any transitively imported local `.lam`/`.lay` modules (e.g. `lam_kochin.kochin_core`),
      - `scripts/lam_sim.py` (host driver codegen) and any caller-supplied `extra_files`.
    """
    lam_real = os.path.realpath(lam_bin)
    if not os.path.isfile(lam_real):
        raise FileNotFoundError(f"Laminate compiler binary not found: {lam_bin}")

    corpus_abs = os.path.abspath(corpus_lay)
    corpus_dir = os.path.dirname(corpus_abs)

    seed_sources = (
        [corpus_abs]
        + sorted(glob.glob(os.path.join(corpus_dir, "*.lam")))
        + sorted(glob.glob(os.path.join(corpus_dir, "*.lay")))
        + sorted(glob.glob(os.path.join(STDLIB_DIR, "*.lam")))
        + sorted(glob.glob(os.path.join(STDLIB_DIR, "*.lay")))
    )
    all_sources = _discover_local_imports(seed_sources, repo_root=ROOT)

    lam_sim_py = os.path.join(SCRIPT_DIR, "lam_sim.py")
    ordered_files: list[str] = [lam_real] + all_sources
    if os.path.isfile(lam_sim_py):
        ordered_files.append(lam_sim_py)
    for ef in extra_files:
        if ef and os.path.isfile(ef):
            ordered_files.append(os.path.abspath(ef))

    h = hashlib.sha256()
    h.update(f"lam_cache_v1:{key}\n".encode("utf-8"))

    seen: set[str] = set()
    for p in ordered_files:
        ap = os.path.abspath(p)
        if ap in seen or not os.path.isfile(ap):
            continue
        seen.add(ap)
        try:
            label = os.path.relpath(ap, ROOT)
        except ValueError:
            label = os.path.basename(ap)
        h.update(label.encode("utf-8"))
        h.update(b"\0")
        with open(ap, "rb") as f:
            while True:
                chunk = f.read(1 << 16)
                if not chunk:
                    break
                h.update(chunk)
        h.update(b"\0")

    return h.hexdigest()[:16]


def _is_trusted_exec(path: str) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return False
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return False
    return os.access(path, os.X_OK)


def ensure_cached_kernel(
    lam_bin: str,
    corpus_path: str,
    entry: str,
    prefix: str,
    required_bins: tuple[str, ...],
    dims: str = "",
    build_sim: bool = False,
    extra_files: Iterable[str] = (),
    cache_root: str | None = None,
    **compile_kwargs,
) -> str:
    """
    Compile `entry` from `corpus_path` into a digest-keyed, per-user cache directory,
    reusing existing binaries only when `.build_stamp` matches the current source+compiler digest.
    """
    from lam_sim import compile_kernel

    corpus_lay = corpus_path[:-4] + ".lay" if corpus_path.endswith(".lam") and os.path.isfile(corpus_path[:-4] + ".lay") else corpus_path
    key_parts = [entry, dims, f"sim={int(build_sim)}"] + [f"{k}={compile_kwargs[k]}" for k in sorted(compile_kwargs)]
    digest = compute_source_digest(lam_bin, corpus_lay, ":".join(key_parts), extra_files=extra_files)

    base = cache_root if cache_root is not None else user_cache_root()
    out_dir = os.path.join(base, f"{prefix}_{digest}")
    stamp_path = os.path.join(out_dir, ".build_stamp")

    if os.path.isfile(stamp_path) and all(_is_trusted_exec(os.path.join(out_dir, b)) for b in required_bins):
        try:
            with open(stamp_path, "r", encoding="utf-8") as f:
                if f.read().strip() == digest:
                    return out_dir
        except OSError:
            pass

    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    if os.path.exists(stamp_path):
        try:
            os.unlink(stamp_path)
        except OSError:
            pass

    compile_kernel(lam_bin, corpus_lay, entry, out_dir, dims=dims, build_sim=build_sim, **compile_kwargs)

    missing = [b for b in required_bins if not _is_trusted_exec(os.path.join(out_dir, b))]
    if missing:
        raise RuntimeError(f"lam compile into {out_dir} did not emit expected executable binaries: {missing}")

    tmp_stamp = stamp_path + f".tmp.{os.getpid()}"
    with open(tmp_stamp, "w", encoding="utf-8") as f:
        f.write(digest + "\n")
    os.replace(tmp_stamp, stamp_path)
    return out_dir
