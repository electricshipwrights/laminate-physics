#!/usr/bin/env python3
"""
Source-digest-keyed, per-user compilation cache and scratch directory helpers.

Prevents stale binary reuse across `.lam`/`.lay`/stdlib/compiler edits and avoids
executing binaries from predictable world-writable `/tmp/lam_*` paths (REVIEW P2-7).
"""
from __future__ import annotations

import contextlib
import fcntl
import glob
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
from typing import Callable, Iterable

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
STDLIB_DIR = os.path.join(ROOT, "stdlib")

_IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)")


def _ensure_private_dir(path: str) -> str:
    """
    Create or validate a private (0700), non-symlink directory owned by the current UID.

    Uses `os.mkdir(..., 0o700)` (never `makedirs(exist_ok=True)` on the leaf) and always
    validates `os.lstat` afterward so a pre-existing symlink or foreign-owned directory
    cannot win a TOCTOU race.
    """
    root = os.path.abspath(path)
    parent = os.path.dirname(root)
    if parent and parent != root and not os.path.exists(parent):
        os.makedirs(parent, mode=0o700, exist_ok=True)
    try:
        os.mkdir(root, 0o700)
    except FileExistsError:
        pass
    st = os.lstat(root)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Refusing to use non-directory or symlink cache root: {root}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise PermissionError(
            f"Refusing to use cache root {root} owned by uid {st.st_uid} (expected {os.getuid()})"
        )
    if st.st_mode & 0o077:
        os.chmod(root, 0o700)
    return root


def user_cache_root(env_var: str = "LAMINATE_CACHE_DIR") -> str:
    """Return a private (0700) per-user cache root owned by the current UID."""
    override = os.environ.get(env_var, "").strip()
    if override:
        root = os.path.abspath(override)
    else:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        root = os.path.join(tempfile.gettempdir(), f"laminate-physics-cache-{uid}")
    return _ensure_private_dir(root)


def user_work_dir(name: str, env_var: str = "LAMINATE_CACHE_DIR") -> str:
    """Return a private (0700) per-user scratch/work directory for intermediate buffers."""
    work_root = _ensure_private_dir(os.path.join(user_cache_root(env_var), "work"))
    return _ensure_private_dir(os.path.join(work_root, name))


def write_work_digest(work_dir: str, digest: str, context: str = "") -> str:
    """Record the source digest alongside generated work-dir outputs (atomic replace)."""
    stamp_path = os.path.join(work_dir, ".source_digest")
    payload = json.dumps({"digest": digest, "context": context}, sort_keys=True) + "\n"
    tmp_path = f"{stamp_path}.tmp.{os.getpid()}.{time.time_ns()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(payload)
    os.replace(tmp_path, stamp_path)
    return stamp_path


def invalidate_work_digest(work_dir: str) -> None:
    """Remove `.source_digest` before overwriting work-dir files so an interrupted refresh cannot be treated as fresh."""
    stamp_path = os.path.join(work_dir, ".source_digest")
    try:
        os.unlink(stamp_path)
    except FileNotFoundError:
        pass


def verify_work_digest(work_dir: str, expected_digest: str, context: str = "") -> None:
    """Verify that work-dir outputs were produced for `expected_digest` (no stale-state mixing)."""
    stamp_path = os.path.join(work_dir, ".source_digest")
    if not os.path.isfile(stamp_path):
        raise RuntimeError(
            f"Missing {stamp_path} ({context}); re-run --prep to regenerate outputs matching current sources"
        )
    with open(stamp_path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    try:
        parsed = json.loads(raw)
        got = parsed.get("digest", "") if isinstance(parsed, dict) else ""
    except json.JSONDecodeError:
        got = raw
    if got != expected_digest:
        raise RuntimeError(
            f"Source digest mismatch in {work_dir} ({context}): outputs match digest {got!r}, "
            f"but current sources have digest {expected_digest!r}. Re-run --prep before continuing."
        )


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
                        for root_dir in (repo_root, os.path.join(repo_root, "archive")):
                            cand = os.path.abspath(os.path.join(root_dir, pkg, mod + ext))
                            if os.path.isfile(cand):
                                if cand not in visited:
                                    queue.append(cand)
                                break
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
      - any transitively imported local `.lam`/`.lay` modules (e.g. `lam_hullwave.hullwave_grad_ops`),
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


def _validate_cache_dir(out_dir: str, digest: str, required_bins: tuple[str, ...]) -> bool:
    try:
        st = os.lstat(out_dir)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return False
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return False
    stamp_path = os.path.join(out_dir, ".build_stamp")
    try:
        st_s = os.lstat(stamp_path)
        if stat.S_ISLNK(st_s.st_mode) or not stat.S_ISREG(st_s.st_mode):
            return False
        with open(stamp_path, "r", encoding="utf-8") as f:
            if f.read().strip() != digest:
                return False
    except OSError:
        return False
    return all(_is_trusted_exec(os.path.join(out_dir, b)) for b in required_bins)


@contextlib.contextmanager
def _build_lock(lock_path: str):
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _publish_cached_build(
    base: str,
    prefix: str,
    digest: str,
    required_bins: tuple[str, ...],
    build_fn: Callable[[str], None],
    *,
    embeds_out_dir_path: bool,
    force: bool = False,
) -> str:
    """
    Concurrency-safe cached build into `<base>/<prefix>_<digest>`.

    - For C-only builds (`embeds_out_dir_path=False`), builds into a private temporary
      directory (`<out_dir>.tmp.<pid>.<ns>`), writes `.build_stamp` inside it, and
      publishes atomically via `os.rename(tmp_dir, out_dir)`.
    - For Metal builds (`embeds_out_dir_path=True`), `lam_sim.py` embeds the literal
      `<out_dir>/kernel.metal` path inside the compiled Obj-C binary, so compiling in a
      temporary path and renaming would break runtime MSL loading. Instead we hold an
      exclusive `flock` on `<out_dir>.lock`, clear any stale partial directory, build in
      `out_dir`, verify all binaries, and atomically write `.build_stamp` last (cleaning up
      `out_dir` on failure).
    """
    out_dir = os.path.join(base, f"{prefix}_{digest}")
    if not force and _validate_cache_dir(out_dir, digest, required_bins):
        return out_dir

    lock_path = os.path.join(base, f".{prefix}_{digest}.lock")
    with _build_lock(lock_path):
        if not force and _validate_cache_dir(out_dir, digest, required_bins):
            return out_dir

        if not embeds_out_dir_path:
            tmp_dir = f"{out_dir}.tmp.{os.getpid()}.{time.time_ns()}"
            os.mkdir(tmp_dir, 0o700)
            try:
                build_fn(tmp_dir)
                missing = [b for b in required_bins if not _is_trusted_exec(os.path.join(tmp_dir, b))]
                if missing:
                    raise RuntimeError(
                        f"lam build into {tmp_dir} did not emit expected executable binaries: {missing}"
                    )
                with open(os.path.join(tmp_dir, ".build_stamp"), "w", encoding="utf-8") as f:
                    f.write(digest + "\n")

                stale_dir = None
                if os.path.lexists(out_dir):
                    stale_dir = f"{out_dir}.stale.{os.getpid()}.{time.time_ns()}"
                    os.rename(out_dir, stale_dir)
                try:
                    os.rename(tmp_dir, out_dir)
                except OSError:
                    if _validate_cache_dir(out_dir, digest, required_bins):
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                        return out_dir
                    raise
                finally:
                    if stale_dir and os.path.exists(stale_dir):
                        shutil.rmtree(stale_dir, ignore_errors=True)
            except Exception:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise
            return out_dir

        # Metal-enabled build: serialize via flock, build cleanly into out_dir, stamp last.
        if os.path.lexists(out_dir):
            stale_dir = f"{out_dir}.stale.{os.getpid()}.{time.time_ns()}"
            os.rename(out_dir, stale_dir)
            shutil.rmtree(stale_dir, ignore_errors=True)
        os.mkdir(out_dir, 0o700)
        try:
            build_fn(out_dir)
            missing = [b for b in required_bins if not _is_trusted_exec(os.path.join(out_dir, b))]
            if missing:
                raise RuntimeError(
                    f"lam build into {out_dir} did not emit expected executable binaries: {missing}"
                )
            stamp_path = os.path.join(out_dir, ".build_stamp")
            tmp_stamp = f"{stamp_path}.tmp.{os.getpid()}.{time.time_ns()}"
            with open(tmp_stamp, "w", encoding="utf-8") as f:
                f.write(digest + "\n")
            os.replace(tmp_stamp, stamp_path)
        except Exception:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
        return out_dir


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
    force: bool = False,
    **compile_kwargs,
) -> str:
    """
    Compile `entry` from `corpus_path` into a digest-keyed, per-user cache directory,
    reusing existing binaries only when `.build_stamp` matches the current source+compiler digest.
    """
    from lam_sim import compile_kernel

    corpus_lay = (
        corpus_path[:-4] + ".lay"
        if corpus_path.endswith(".lam") and os.path.isfile(corpus_path[:-4] + ".lay")
        else corpus_path
    )
    key_parts = [entry, dims, f"sim={int(build_sim)}"] + [f"{k}={compile_kwargs[k]}" for k in sorted(compile_kwargs)]
    digest = compute_source_digest(lam_bin, corpus_lay, ":".join(key_parts), extra_files=extra_files)

    base = _ensure_private_dir(cache_root) if cache_root is not None else user_cache_root()
    embeds_metal_path = bool(compile_kwargs.get("build_metal", True)) or any(
        b.endswith("_metal") for b in required_bins
    )
    return _publish_cached_build(
        base,
        prefix,
        digest,
        required_bins,
        lambda d: compile_kernel(lam_bin, corpus_lay, entry, d, dims=dims, build_sim=build_sim, **compile_kwargs),
        embeds_out_dir_path=embeds_metal_path,
        force=force,
    )


def ensure_cached_pipeline(
    lam_bin: str,
    corpus_path: str,
    schedule: str,
    n_cells: int,
    prefix: str,
    required_bins: tuple[str, ...] = ("pipe_c", "pipe_metal"),
    extra_files: Iterable[str] = (),
    cache_root: str | None = None,
    force: bool = False,
) -> tuple[str, str]:
    """
    Compile a multi-stage Laminate pipeline into a digest-keyed, per-user cache directory.
    Returns `(out_dir, digest)`.
    """
    from lam_sim import compile_pipeline

    corpus_lay = (
        corpus_path[:-4] + ".lay"
        if corpus_path.endswith(".lam") and os.path.isfile(corpus_path[:-4] + ".lay")
        else corpus_path
    )
    digest = compute_source_digest(lam_bin, corpus_lay, f"pipeline:{schedule}:N={n_cells}", extra_files=extra_files)
    base = _ensure_private_dir(cache_root) if cache_root is not None else user_cache_root()
    out_dir = _publish_cached_build(
        base,
        prefix,
        digest,
        required_bins,
        lambda d: compile_pipeline(lam_bin, corpus_lay, schedule, n_cells, d),
        embeds_out_dir_path=True,
        force=force,
    )
    return out_dir, digest
