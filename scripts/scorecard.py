#!/usr/bin/env python3
"""Validation scorecard: re-run the validation suites, score them, and render the result.

  python3 scripts/scorecard.py all                  # run every suite, score, render (hours, needs Metal)
  python3 scripts/scorecard.py all --tier fast      # the suites that need no GPU (minutes)
  python3 scripts/scorecard.py run --only journee,lit_viscous
  python3 scripts/scorecard.py all --stale          # only what changed since it was last measured
  python3 scripts/scorecard.py score                # recorded results -> validation/scorecard.json
  python3 scripts/scorecard.py render               # validation/scorecard.json -> validation/SCORECARD.md
  python3 scripts/scorecard.py check                # CI: both files match the recorded results and the registry
  python3 scripts/scorecard.py stale                # suites whose solver sources changed since they were run
  python3 scripts/scorecard.py diff OLD.json        # what moved between two scorecards
  python3 scripts/scorecard.py list

`run` is the only command that executes a solver. It records, per suite, the exit code, wall
time, commit, compiler pin and the `[PASS]`/`[FAIL]` lines of the log under
`validation/results/scorecard/runs/`, next to the runner's own result JSON. `score` and `render`
are pure functions of those recorded files, so they (and `check`) run anywhere.

Suites are declared in `scripts/scorecard_suites.py`.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import glob
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import scorecard_suites as reg  # noqa: E402
from scorecard_suites import REPO, Check, Ctx, Suite  # noqa: E402
import vv_metrics as vvm  # noqa: E402

SC_DIR = "validation/results/scorecard"
RUNS_DIR = f"{SC_DIR}/runs"
RAW_DIR = f"{SC_DIR}/raw"
LOGS_DIR = f"{SC_DIR}/logs"  # not committed
SCORECARD_JSON = "validation/scorecard.json"
SCORECARD_MD = "validation/SCORECARD.md"
BASELINES = "validation/baselines.json"
SCHEMA = 7
CALIBRATION_MANIFEST = "validation/CALIBRATION_MANIFEST.json"

_STATUS_RE = re.compile(r"\[\s*(PASS|FAIL|MET|MISS|GAP|SKIP)\s*\]\s*(.*)")
_ARROW_RE = re.compile(r"\s*(?:->|>>)\s*(\S.*?)\s+(PASSED|FAILED)\b(.*)")
_WORD_RE = re.compile(r"\s*(?:(?:->|>>)\s*)?(PASS|FAIL)(?!\s+\d+\s+SUITE\b):?\s+(\S.*)")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_GOOD = {"PASS", "MET"}
_BAD = {"FAIL", "MISS", "GAP"}
MAX_STATUS_LINES = 400
RUN_FAILED = reg.RUN_FAILED  # label suffix of a check whose pipeline produced no number
MAX_GAP_ROWS = 60  # rows in the "Missed targets" table; the per-suite tables always list every check


def _abs(rel_path: str) -> str:
    return os.path.join(REPO, rel_path)


def _load(rel_path: str):
    with open(_abs(rel_path), encoding="utf-8") as f:
        return json.load(f)


def _write_text_atomic(rel_path: str, text: str) -> None:
    dst = _abs(rel_path)
    parent = os.path.dirname(dst)
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_path, dst)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _dump(rel_path: str, obj) -> None:
    _write_text_atomic(rel_path, json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def _has_metal() -> bool:
    return sys.platform == "darwin"


# ---------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------


def lam_pin() -> str:
    with open(_abs("laminate.toml"), encoding="utf-8") as f:
        m = re.search(r"laminate\s*@\s*([0-9a-f]{40})", f.read())
    return m.group(1) if m else ""


def resolve_lam_bin() -> tuple[str, bool]:
    """Return (path, is_pinned). Prefer $LAM_BIN, then the pinned binary Bazel caches, then lam_cli's search."""
    pin = lam_pin()
    env = os.environ.get("LAM_BIN", "")
    if env:
        return env, bool(pin) and pin in os.path.basename(env)
    bin_cache = os.environ.get("LAM_BAZEL_BIN_CACHE", "").strip() or os.path.expanduser("~/.cache/laminate-physics-bazel/lam-bin")
    cached = sorted(glob.glob(os.path.join(bin_cache, f"lam-*-{pin}"))) if pin else []
    if cached:
        return cached[0], True
    from lam_cli import find_lam_bin

    return find_lam_bin(REPO), False


def cache_dir() -> str:
    """Compile cache and work directories for scorecard runs. Runners keep their scratch buffers under
    fixed names in the per-user cache, so a scorecard run sharing it with an ad-hoc run of the same
    runner would overwrite that run's buffers; a root of its own keeps the two apart."""
    if os.environ.get("LAMINATE_CACHE_DIR", "").strip():
        return os.environ["LAMINATE_CACHE_DIR"]
    from lam_cache import user_cache_root

    return os.path.join(user_cache_root(), "scorecard")


def host_info() -> dict:
    info = {"os": f"{platform.system()} {platform.release()}", "machine": platform.machine()}
    if sys.platform == "darwin":
        for key, name in (("cpu", "machdep.cpu.brand_string"), ("mem_bytes", "hw.memsize")):
            out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()
            if out:
                info[key] = out
        if "mem_bytes" in info:
            info["mem_gb"] = round(int(info.pop("mem_bytes")) / 2**30)
    return info


def script_closure(script: str) -> list[str]:
    """`scripts/<script>` plus every module under scripts/ it imports, transitively (function-level imports included)."""
    seen: dict[str, None] = {}
    todo = [script]
    while todo:
        name = todo.pop()
        path = f"scripts/{name}"
        if path in seen or not os.path.isfile(_abs(path)):
            continue
        seen[path] = None
        with open(_abs(path), encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                todo += [f"{a.name.split('.')[0]}.py" for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                todo.append(f"{node.module.split('.')[0]}.py")
    return sorted(seen)


_SOLVER_EXTS = (".lam", ".lay")
_RUST_SOLVER_DIRS: dict[str, tuple[str, ...]] = {
    "hydro": ("crates/lam-hydro/src", "crates/lam-opt/src", "crates/lam-artifacts/src"),
    "froude": ("crates/lam-hydro/src", "crates/lam-artifacts/src"),
    "hullwave": ("crates/lam-hullwave/src",),
    "hw_ad": ("crates/lam-hullwave/src", "crates/lam-hydro/src", "crates/lam-opt/src"),
    "prop": ("crates/lam-hullwave/src", "crates/lam-opt/src"),
    "strip": ("crates/lam-seakeeping/src", "crates/lam-opt/src"),
    "les": ("crates/lam-cfd/src",),
    "interfoam": ("crates/lam-cfd/src",),
    "seakeeping": ("crates/lam-seakeeping/src",),
    "sk_ad": ("crates/lam-seakeeping/src", "crates/lam-opt/src"),
    "geometry": ("crates/lam-hydro/src", "crates/lam-hullwave/src", "crates/lam-sdf/src", "crates/lam-cad/src"),
    "multi": ("crates/lam-cfd/src", "crates/lam-hullwave/src", "crates/lam-hydro/src", "crates/lam-seakeeping/src"),
}
_RUST_VALIDATE_EXTRA: dict[str, tuple[str, ...]] = {
    "m1": ("crates/lam-validate/src/hydro_m1.rs",),
    "solution_verification": ("crates/lam-validate/src/vv_convergence.rs",),
    "mms_consistency": (
        "crates/lam-validate/src/vv_convergence.rs",
        "crates/lam-validate/src/solution_verification.rs",
    ),
}


def rust_source_files(suite: Suite) -> list[str]:
    """Repo-relative Rust sources that affect a `rust_suite` run via `lamx validate`."""
    if not suite.rust_suite:
        return []
    files: set[str] = set()
    for candidate in (
        "crates/lam-validate/src/lib.rs",
        f"crates/lam-validate/src/{suite.rust_suite}.rs",
        *_RUST_VALIDATE_EXTRA.get(suite.rust_suite, ()),
        "crates/lamx/src/main.rs",
    ):
        if os.path.isfile(_abs(candidate)):
            files.add(candidate)
    for rel_dir in _RUST_SOLVER_DIRS.get(suite.solver, ()):
        full_dir = _abs(rel_dir)
        if os.path.isdir(full_dir):
            for root, dirs, names in os.walk(full_dir):
                dirs[:] = sorted(d for d in dirs if not d.startswith((".", "_")))
                files.update(os.path.relpath(os.path.join(root, n), REPO) for n in names if n.endswith(".rs"))
    return sorted(f.replace(os.sep, "/") for f in files)


def source_files(suite: Suite, runner: str = "python") -> list[str]:
    """Repo-relative files a suite's numbers depend on: solver sources, the runner and the modules it
    imports, the compiler pin, and the literature files the runner names."""
    files: set[str] = set()
    for src in suite.sources:
        if os.path.isdir(_abs(src)):
            for root, dirs, names in os.walk(_abs(src)):
                dirs[:] = sorted(d for d in dirs if not d.startswith((".", "_")))
                files.update(os.path.relpath(os.path.join(root, n), REPO) for n in names if n.endswith(_SOLVER_EXTS))
        elif os.path.isfile(_abs(src)):
            files.add(src)
    closure = script_closure(suite.script)
    files.update(closure)
    if runner == "rust":
        files.update(rust_source_files(suite))
    chunks = []
    for p in closure:
        with open(_abs(p), encoding="utf-8") as f:
            chunks.append(f.read())
    text = "".join(chunks)
    for pat in ("validation/literature/*.json", "lam_*/*_ref.json", "lam_*/*_exp.json"):
        for ref_file in sorted(glob.glob(_abs(pat))):
            bname = os.path.basename(ref_file)
            if f'"{bname}"' in text or f"'{bname}'" in text:
                files.add(os.path.relpath(ref_file, REPO))
    return sorted(f.replace(os.sep, "/") for f in files)


def lamx_stale_sources(lamx_bin: str, suite: Suite) -> list[str]:
    """Return tracked solver/Rust sources newer than `lamx_bin` (following symlinks)."""
    try:
        bin_mtime = os.path.getmtime(os.path.realpath(lamx_bin))
    except OSError:
        return []
    stale: list[str] = []
    for rel in source_files(suite, runner="rust"):
        # Only kernel sources, crate sources, and the compiler pin are compiled into `lamx`.
        if not (rel.endswith((".lam", ".lay", ".rs")) or rel == "laminate.toml"):
            continue
        try:
            if os.path.getmtime(_abs(rel)) > bin_mtime + 1e-6:
                stale.append(rel)
        except OSError:
            continue
    return stale


def _sha256(rel_path: str) -> str:
    h = hashlib.sha256()
    with open(_abs(rel_path), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def baseline_sections(suite: Suite) -> list[str]:
    """Top-level sections of validation/baselines.json the runner (or its imported helpers) names.
    Hashing only these keeps an unrelated edit to that file from marking every suite stale."""
    chunks = []
    for p in script_closure(suite.script):
        with open(_abs(p), encoding="utf-8") as f:
            chunks.append(f.read())
    text = "".join(chunks)
    return sorted(k for k, v in _load(BASELINES).items() if isinstance(v, dict) and k != "scorecard_targets" and (f'"{k}"' in text or f"'{k}'" in text))


def sources_digest(suite: Suite, runner: str = "python") -> str:
    """One hash over the content of `source_files(suite)` and `baseline_sections(suite)`. It, not the
    commit, says what a run measured, so it holds for uncommitted edits and in shallow clones."""
    h = hashlib.sha256()
    for path in source_files(suite, runner=runner):
        h.update(f"{path}\0{_sha256(path)}\n".encode())
    sections = baseline_sections(suite)
    if sections:
        baselines = _load(BASELINES)
        for key in sections:
            h.update(f"{BASELINES}#{key}\0{json.dumps(baselines[key], sort_keys=True)}\n".encode())
    return h.hexdigest()[:20]


def sources_dirty(suite: Suite, runner: str = "python") -> bool:
    """Whether what the suite measures differs from the commit in `git_sha`: an uncommitted edit to one of
    its source files, or to one of the baselines.json sections it reads."""
    if _git("rev-parse", "--is-inside-work-tree") != "true":
        return False
    if _git("status", "--porcelain", "--", *source_files(suite, runner=runner)):
        return True
    sections = baseline_sections(suite)
    if not sections:
        return False
    try:
        committed = json.loads(_git("show", f"HEAD:{BASELINES}"))
    except ValueError:
        return True
    now = _load(BASELINES)
    return any(committed.get(k) != now.get(k) for k in sections)


def parse_status_lines(log_text: str) -> list[dict]:
    """Per-check verdict lines in the three forms the runners print:
    `[PASS] text`, `-> Test 6.1 PASSED` / `>> TEST 4.1 PASSED (...)`, and `PASS Test 7.1 (...)` / `-> PASS text`.
    Closing banners ("ALL ... TESTS PASSED") are not checks and are skipped."""
    lines = []
    for raw in log_text.splitlines():
        line = _ANSI_RE.sub("", raw)
        m = _STATUS_RE.search(line)
        if m:
            status, text = m.group(1), m.group(2)
        else:
            m = _WORD_RE.match(line)
            if m:
                status, text = m.group(1), m.group(2)
            else:
                m = _ARROW_RE.match(line)
                if not m:
                    continue
                status, text = m.group(2)[:4], f"{m.group(1)} {m.group(3)}"
        text = " ".join(text.split()).strip(" !")
        if text.upper().startswith("ALL "):
            continue
        lines.append({"status": status.lower(), "text": text[:300]})
    return lines[:MAX_STATUS_LINES]


_LOCAL_PATH_RE = re.compile(r"^(/var/|/private/|/tmp/|/Users/|/home/|[A-Za-z]:\\)")


def scrub(obj):
    """Drop machine-local paths and raw runner stdout from a result before it is committed."""
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items() if k != "stdout" and not (isinstance(v, str) and _LOCAL_PATH_RE.match(v))}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    return obj


_NOISE_RE = re.compile(r"\s*(lam:|Compiled runtime|Runtime Dims|C99 header|C99 source|Metal source)")
_ANY_LOCAL_PATH_RE = re.compile(r"(/var/|/private/|/tmp/|/Users/|/home/|[A-Za-z]:\\)")
MAX_TAIL_LINES = 12


def failure_tail(log_text: str) -> list[str]:
    """The end of a failed run's log, fit to commit: compiler chatter dropped, repo paths made relative,
    and any line still naming a machine-local path left out."""
    kept = []
    for raw in log_text.splitlines():
        line = _ANSI_RE.sub("", raw).rstrip().replace(REPO + os.sep, "")
        if not line.strip() or _NOISE_RE.match(line) or _ANY_LOCAL_PATH_RE.search(line):
            continue
        kept.append(line[:300])
    return kept[-MAX_TAIL_LINES:]


def resolve_lamx_bin() -> str | None:
    """Locate the compiled Rust `lamx` CLI binary (`$LAMX_BIN`, `bazel-bin/crates/lamx/lamx`, or PATH)."""
    env = os.environ.get("LAMX_BIN", "").strip()
    if env and os.path.isfile(env) and os.access(env, os.X_OK):
        return env
    local = _abs("bazel-bin/crates/lamx/lamx")
    if os.path.isfile(local) and os.access(local, os.X_OK):
        return local
    return shutil.which("lamx")


def suite_command(suite: Suite, runner: str = "python", lamx_bin: str | None = None) -> list[str] | None:
    """argv relative to the repo root, or None when the suite cannot run on this machine."""
    use_rust = bool(suite.rust_suite) and (runner == "rust" or (runner == "auto" and lamx_bin))
    if use_rust:
        if not lamx_bin:
            return None
        cmd = [lamx_bin, "validate", "run", suite.rust_suite]
        if _has_metal() and (
            "--bench-gpu" in suite.args
            or (suite.no_metal_args is not None and suite.no_metal_args != suite.args)
        ):
            cmd.append("--bench-gpu")
        if suite.raw_path:
            cmd += ["--json-out", suite.raw_path]
        return cmd
    if _has_metal():
        args = suite.args
    elif suite.no_metal_args is not None:
        args = suite.no_metal_args
    else:
        return None
    cmd = [sys.executable, f"scripts/{suite.script}", *args]
    if suite.json_flag:
        cmd += [suite.json_flag, suite.raw_path]
    return cmd


def missing_bricks(suite: Suite) -> list[str]:
    return [b for b in suite.bricks if not os.path.isfile(_abs(f"validation/bricks/{b}.json"))]


def run_suite(
    suite: Suite,
    lam_bin: str,
    pinned: bool,
    host: dict,
    runner: str = "python",
    lamx_bin: str | None = None,
) -> dict:
    effective_runner = runner
    if suite.rust_suite and lamx_bin and runner in ("rust", "auto"):
        stale = lamx_stale_sources(lamx_bin, suite)
        if stale:
            shown = ", ".join(stale[:3]) + (f" (+{len(stale) - 3} more)" if len(stale) > 3 else "")
            if runner == "rust":
                raise RuntimeError(
                    f"lamx binary `{lamx_bin}` is older than modified source(s) for `{suite.id}`: {shown}. "
                    "Rebuild with `bazel build --compilation_mode=opt //crates/lamx:lamx` before running `--runner rust`."
                )
            print(
                f"      note: lamx binary is older than {shown}; falling back to Python for {suite.id} "
                "(rebuild `//crates/lamx:lamx` to use Rust)",
                file=sys.stderr,
            )
            effective_runner = "python"

    cmd = suite_command(suite, runner=effective_runner, lamx_bin=lamx_bin)
    used_rust = bool(cmd and lamx_bin and cmd[0] == lamx_bin)
    source_runner = "rust" if used_rust else "python"
    meta = {
        "suite": suite.id,
        "started_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git("rev-parse", "HEAD"),
        "sources_dirty": sources_dirty(suite, runner=source_runner),
        "sources_digest": sources_digest(suite, runner=source_runner),
        "lam_pin": lam_pin(),
        "lam_bin_pinned": False if used_rust else pinned,
        "host": host,
    }
    if used_rust:
        meta["runner"] = "rust"
    if cmd is None:
        reason = "missing lamx binary (build //crates/lamx:lamx or set LAMX_BIN)" if (runner == "rust" and suite.rust_suite) else "needs Apple Metal"
        return {**meta, "status": "skipped", "skip_reason": reason}
    lacking = missing_bricks(suite)
    if lacking:
        return {**meta, "status": "skipped", "skip_reason": f"missing baked bricks: {', '.join(lacking)} (see validation/bricks/README.md)"}

    meta["command"] = " ".join(["lamx" if used_rust else "python3", *cmd[1:]])
    os.makedirs(_abs(LOGS_DIR), exist_ok=True)
    os.makedirs(_abs(RAW_DIR), exist_ok=True)
    if suite.json_flag and os.path.exists(_abs(suite.raw_path)):
        os.remove(_abs(suite.raw_path))  # a failed run must not be scored from the previous run's file
    wall_start = time.time()
    log_path = _abs(f"{LOGS_DIR}/{suite.id}.log")
    env = {**os.environ, "LAM_BIN": lam_bin, "PYTHONUNBUFFERED": "1", "LAMINATE_CACHE_DIR": cache_dir()}
    t0 = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as log:
        try:
            rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=suite.timeout_s).returncode
            status = "ok" if rc == 0 else "failed"
        except subprocess.TimeoutExpired:
            rc, status = None, "timeout"
    meta["wall_s"] = round(time.monotonic() - t0, 1)
    meta["exit_code"] = rc
    meta["status"] = status
    with open(log_path, encoding="utf-8", errors="replace") as log:
        text = log.read()
    meta["status_lines"] = parse_status_lines(text)
    if suite.json_flag and os.path.isfile(_abs(suite.raw_path)):
        try:
            _dump(suite.raw_path, scrub(_load(suite.raw_path)))
        except ValueError as e:
            meta["raw_error"] = f"result file is not valid JSON: {e}"
    if suite.raw_path and os.path.isfile(_abs(suite.raw_path)):
        if os.path.getmtime(_abs(suite.raw_path)) < wall_start - 2.0:
            meta["result_unwritten"] = True  # the file on disk is from an earlier run, so it is not this run's result
        else:
            meta["result_sha256"] = _sha256(suite.raw_path)
    if status != "ok":
        meta["log_tail"] = failure_tail(text)
    return meta


def _log_is_from(meta: dict, log_path: str) -> bool:
    """Whether the kept log is the one this record's run wrote: it was last written when that run ended."""
    try:
        started = dt.datetime.strptime(meta["started_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    except (KeyError, ValueError):
        return False
    return abs(os.path.getmtime(log_path) - (started + meta.get("wall_s", 0.0))) <= 60.0


def cmd_rescan(_args) -> int:
    """Re-read each recorded run's verdict lines, and a failed run's closing lines, from its kept log.
    For use after a change to the scraper; a log that is not from the recorded run is left alone."""
    for suite in reg.SUITES:
        run_path, log_path = f"{RUNS_DIR}/{suite.id}.json", _abs(f"{LOGS_DIR}/{suite.id}.log")
        if not (os.path.isfile(_abs(run_path)) and os.path.isfile(log_path)):
            continue
        meta = _load(run_path)
        if "status_lines" not in meta:
            continue  # the suite was skipped
        if not _log_is_from(meta, log_path):
            print(f"{suite.id}: kept log is not from the recorded run; left as recorded")
            continue
        with open(log_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        update = {"status_lines": parse_status_lines(text)}
        if meta.get("status") != "ok":
            update["log_tail"] = failure_tail(text)
        if any(meta.get(k) != v for k, v in update.items()):
            print(f"{suite.id}: {len(meta['status_lines'])} -> {len(update['status_lines'])} verdict lines" + ("; closing lines refreshed" if "log_tail" in update else ""))
            _dump(run_path, {**meta, **update})
    return 0


def select_suites(only: str, tier: str, stale_only: bool = False) -> list[Suite]:
    suites = list(reg.SUITES)
    if stale_only:
        stale = {sid for sid, _ in stale_suites()}
        suites = [s for s in suites if s.id in stale]
    if only:
        wanted = [s.strip() for s in only.split(",") if s.strip()]
        known = reg.by_id()
        unknown = [w for w in wanted if w not in known]
        if unknown:
            raise SystemExit(f"unknown suite(s): {', '.join(unknown)}; see `scorecard.py list`")
        suites = [known[w] for w in wanted]
    if tier == "fast":
        suites = [s for s in suites if s.tier == "fast"]
    return suites


def cmd_run(args) -> int:
    suites = select_suites(args.only, args.tier, args.stale)
    if not suites:
        print("nothing to run")
        return 0
    runner = getattr(args, "runner", "python")
    lamx_bin = resolve_lamx_bin() if runner in ("rust", "auto") else None
    if runner == "rust" and any(s.rust_suite for s in suites):
        if not lamx_bin:
            raise SystemExit("`--runner rust` requested, but `lamx` binary was not found (build //crates/lamx:lamx or set LAMX_BIN)")
        for s in suites:
            if s.rust_suite:
                stale = lamx_stale_sources(lamx_bin, s)
                if stale:
                    shown = ", ".join(stale[:3]) + (f" (+{len(stale) - 3} more)" if len(stale) > 3 else "")
                    raise SystemExit(
                        f"lamx binary `{lamx_bin}` is stale for suite `{s.id}` (newer sources: {shown}). "
                        "Rebuild with `bazel build --compilation_mode=opt //crates/lamx:lamx` first."
                    )
    need_python = any(
        not (s.rust_suite and lamx_bin and (runner == "rust" or (runner == "auto" and not lamx_stale_sources(lamx_bin, s))))
        for s in suites
    )
    if need_python:
        lam_bin, pinned = resolve_lam_bin()
    else:
        lam_bin, pinned = "", False
    host = host_info()
    if lamx_bin and runner in ("rust", "auto"):
        print(f"lamx: {lamx_bin} (runner={runner})")
    if need_python:
        print(f"lam: {lam_bin}{'' if pinned else '  (WARNING: not the commit pinned in laminate.toml)'}")
    failed = 0
    for i, suite in enumerate(suites, 1):
        print(f"[{i}/{len(suites)}] {suite.id}: {suite.title} ...", flush=True)
        meta = run_suite(suite, lam_bin, pinned, host, runner=runner, lamx_bin=lamx_bin)
        _dump(f"{RUNS_DIR}/{suite.id}.json", meta)
        if meta["status"] == "skipped":
            print(f"      skipped: {meta['skip_reason']}")
            continue
        lines = meta["status_lines"]
        good = sum(ln["status"].upper() in _GOOD for ln in lines)
        bad = sum(ln["status"].upper() in _BAD for ln in lines)
        print(f"      {meta['status']} in {meta['wall_s']:.0f} s; status lines: {good} pass, {bad} fail/gap")
        if meta["status"] != "ok":
            failed += 1
            for ln in meta.get("log_tail", [])[-8:]:
                print(f"      | {ln}")
            if args.fail_fast:
                break
    return 1 if failed else 0


# ---------------------------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------------------------


def make_ctx() -> Ctx:
    baselines = _load(BASELINES)
    return Ctx(gates=baselines["future_phase_gates"], targets=baselines.get("scorecard_targets", {}), baselines=baselines, root=REPO)


def result_problem(suite: Suite, meta: dict) -> str:
    """Why this suite's result file cannot be scored as the recorded run's output ("" if it can)."""
    if not suite.raw_path or meta["status"] not in ("ok", "failed"):
        return ""
    if meta.get("result_unwritten") or not os.path.isfile(_abs(suite.raw_path)):
        return f"the run did not write {suite.raw_path}" if meta["status"] == "ok" else ""
    if meta.get("result_sha256") and _sha256(suite.raw_path) != meta["result_sha256"]:
        return f"{suite.raw_path} has changed since this suite was recorded; re-run it with `python3 scripts/scorecard.py run --only {suite.id}`"
    return ""


def score_suite(suite: Suite, ctx: Ctx) -> dict:
    entry = {"id": suite.id, "title": suite.title, "solver": suite.solver, "vv": suite.vv, "script": f"scripts/{suite.script}"}
    if suite.val_tier:
        entry["val_tier"] = suite.val_tier
    if suite.val_split:
        entry["val_split"] = suite.val_split
    if suite.measurement_level:
        entry["measurement_level"] = suite.measurement_level
    if suite.applications:
        entry["applications"] = list(suite.applications)
    run_path = f"{RUNS_DIR}/{suite.id}.json"
    if not os.path.isfile(_abs(run_path)):
        return {**entry, "run": {"status": "not_run"}, "status_lines": {}, "checks": []}
    meta = _load(run_path)
    run = {k: meta[k] for k in ("status", "started_utc", "git_sha", "sources_dirty", "sources_digest", "lam_pin", "lam_bin_pinned", "wall_s", "exit_code", "command", "skip_reason") if k in meta}
    if "host" in meta and meta["host"].get("cpu"):
        run["host"] = meta["host"]["cpu"]
    lines = meta.get("status_lines", [])
    entry["run"] = run
    entry["status_lines"] = {
        "pass": sum(ln["status"].upper() in _GOOD for ln in lines),
        "fail": sum(ln["status"].upper() in _BAD for ln in lines),
        "failing": [ln["text"] for ln in lines if ln["status"].upper() in _BAD],
    }
    if run["status"] != "ok" and meta.get("log_tail"):
        entry["log_tail"] = meta["log_tail"]
    checks: list[Check] = []
    problem = result_problem(suite, meta)
    if problem:
        entry["extract_error"] = problem
    elif suite.extract and run["status"] in ("ok", "failed") and not meta.get("result_unwritten") and os.path.isfile(_abs(suite.raw_path)):
        try:
            checks = list(suite.extract(_load(suite.raw_path), ctx))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            entry["extract_error"] = f"{type(e).__name__}: {e}"
    ids = [c.id for c in checks]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    errors: list[str] = []
    if dupes:
        errors.append(f"duplicate check ids: {', '.join(dupes[:5])}")
    bad_vv = sorted({c.vv_category for c in checks if c.vv_category not in reg.VV_KINDS})
    if bad_vv:
        errors.append(f"unknown vv category: {', '.join(bad_vv)}")
    bad_tier = sorted({c.val_tier for c in checks if c.val_tier and c.val_tier not in reg.VAL_TIERS})
    if bad_tier:
        errors.append(f"unknown val_tier: {', '.join(bad_tier)}")
    missing_tier = sorted({c.id for c in checks if c.vv_category == reg.VV_VALIDATION and not (c.val_tier or suite.val_tier)})
    if missing_tier:
        errors.append(f"missing val_tier on empirical validation checks: {', '.join(missing_tier[:5])}")
    stray_tier = sorted({c.id for c in checks if c.vv_category != reg.VV_VALIDATION and c.val_tier})
    if stray_tier:
        errors.append(f"val_tier set on non-empirical checks: {', '.join(stray_tier[:5])}")
    bad_split = sorted({c.val_split for c in checks if c.val_split and c.val_split not in reg.VAL_SPLITS})
    if bad_split:
        errors.append(f"unknown val_split: {', '.join(bad_split)}")
    missing_split = sorted({c.id for c in checks if c.vv_category == reg.VV_VALIDATION and not (c.val_split or suite.val_split)})
    if missing_split:
        errors.append(f"missing val_split on empirical validation checks: {', '.join(missing_split[:5])}")
    stray_split = sorted({c.id for c in checks if c.vv_category != reg.VV_VALIDATION and c.val_split})
    if stray_split:
        errors.append(f"val_split set on non-empirical checks: {', '.join(stray_split[:5])}")
    bad_meas = sorted({c.measurement_level for c in checks if c.measurement_level and c.measurement_level not in reg.MEAS_LEVELS})
    if bad_meas:
        errors.append(f"unknown measurement_level: {', '.join(bad_meas)}")
    missing_meas = sorted({c.id for c in checks if c.vv_category == reg.VV_VALIDATION and not (c.measurement_level or suite.measurement_level)})
    if missing_meas:
        errors.append(f"missing measurement_level on empirical validation checks: {', '.join(missing_meas[:5])}")
    stray_meas = sorted({c.id for c in checks if c.vv_category != reg.VV_VALIDATION and c.measurement_level})
    if stray_meas:
        errors.append(f"measurement_level set on non-empirical checks: {', '.join(stray_meas[:5])}")
    if errors:
        prev = entry.get("extract_error")
        joined = "; ".join(errors)
        entry["extract_error"] = f"{prev}; {joined}" if prev else joined
    serialized: list[dict] = []
    for c in checks:
        d = c.to_json()
        if d["vv"] == reg.VV_VALIDATION and not d.get("val_tier") and suite.val_tier:
            d["val_tier"] = suite.val_tier
        if d["vv"] == reg.VV_VALIDATION and not d.get("val_split") and suite.val_split:
            d["val_split"] = suite.val_split
        if d["vv"] == reg.VV_VALIDATION and not d.get("measurement_level") and suite.measurement_level:
            d["measurement_level"] = suite.measurement_level
        vm = vvm.check_validation_metric(d)
        if vm is not None:
            d["v_metric"] = reg._round(vm)
        serialized.append(d)
    entry["checks"] = serialized
    vm_sum = vvm.suite_validation_summary(serialized)
    if vm_sum.get("n_v", 0) > 0:
        entry["validation_metrics"] = vm_sum
    return entry


_VERIF_BUCKETS = ("code_analytic", "code_cross", "solution")


def _check_vv(c: dict) -> str:
    return c.get("vv") or reg.vv_for_ref(c.get("ref", reg.REF_EFD))


def _verif_bucket(c: dict) -> str | None:
    vv = _check_vv(c)
    if vv == reg.VV_SOLUTION:
        return "solution"
    if vv == reg.VV_CODE:
        return "code_cross" if c.get("ref") == reg.REF_CROSS else "code_analytic"
    return None


def summarize(suites: list[dict]) -> dict:
    by_solver: dict[str, dict] = {}
    vv_by_solver: dict[str, dict] = {}
    verif_by_solver: dict[str, dict] = {}
    val_by_solver: dict[str, dict] = {}
    val_by_tier: dict[str, dict] = {t: {"met": 0, "total": 0} for t in reg.VAL_TIERS}
    val_by_split: dict[str, dict] = {sp: {"met": 0, "total": 0} for sp in reg.VAL_SPLITS}
    val_by_solver_split: dict[str, dict] = {}
    val_by_meas: dict[str, dict] = {m: {"met": 0, "total": 0} for m in reg.MEAS_LEVELS}
    val_by_solver_meas: dict[str, dict] = {}
    val_v_all: list[float] = []
    val_v_by_split: dict[str, list[float]] = {sp: [] for sp in reg.VAL_SPLITS}
    val_v_by_solver: dict[str, list[float]] = {}
    val_v_by_solver_split: dict[str, dict[str, list[float]]] = {}
    for s in suites:
        for c in s["checks"]:
            solver = c.get("solver", s["solver"])
            vv = _check_vv(c)
            if vv == reg.VV_VALIDATION:
                vm = c.get("v_metric")
                if vm is None:
                    vm = vvm.check_validation_metric(c)
                if isinstance(vm, (int, float)) and not isinstance(vm, bool) and math.isfinite(vm):
                    val_v_all.append(float(vm))
                    val_v_by_solver.setdefault(solver, []).append(float(vm))
                    split_v = c.get("val_split") or s.get("val_split", "")
                    if split_v in val_v_by_split:
                        val_v_by_split[split_v].append(float(vm))
                        val_v_by_solver_split.setdefault(solver, {}).setdefault(split_v, []).append(float(vm))
            if c["status"] == "info":
                continue
            met = c["status"] == "met"
            cell = by_solver.setdefault(solver, {}).setdefault(c["ref"], {"met": 0, "total": 0})
            cell["total"] += 1
            cell["met"] += met

            if vv not in reg.VV_KINDS:
                continue
            vcell = vv_by_solver.setdefault(solver, {}).setdefault(vv, {"met": 0, "total": 0})
            vcell["total"] += 1
            vcell["met"] += met

            vb = _verif_bucket(c)
            if vb is not None:
                bcell = verif_by_solver.setdefault(solver, {}).setdefault(vb, {"met": 0, "total": 0})
                bcell["total"] += 1
                bcell["met"] += met
            elif vv == reg.VV_VALIDATION:
                ecell = val_by_solver.setdefault(solver, {"met": 0, "total": 0})
                ecell["total"] += 1
                ecell["met"] += met
                tier = c.get("val_tier") or s.get("val_tier", "")
                if tier in val_by_tier:
                    val_by_tier[tier]["total"] += 1
                    val_by_tier[tier]["met"] += met
                split = c.get("val_split") or s.get("val_split", "")
                if split in val_by_split:
                    val_by_split[split]["total"] += 1
                    val_by_split[split]["met"] += met
                    scell = val_by_solver_split.setdefault(solver, {}).setdefault(split, {"met": 0, "total": 0})
                    scell["total"] += 1
                    scell["met"] += met
                mlevel = c.get("measurement_level") or s.get("measurement_level", "")
                if mlevel in val_by_meas:
                    val_by_meas[mlevel]["total"] += 1
                    val_by_meas[mlevel]["met"] += met
                    mcell = val_by_solver_meas.setdefault(solver, {}).setdefault(mlevel, {"met": 0, "total": 0})
                    mcell["total"] += 1
                    mcell["met"] += met

    totals = {ref: {"met": 0, "total": 0} for ref in reg.REF_KINDS}
    for cells in by_solver.values():
        for ref, cell in cells.items():
            totals[ref]["met"] += cell["met"]
            totals[ref]["total"] += cell["total"]

    totals_by_vv = {vv: {"met": 0, "total": 0} for vv in reg.VV_KINDS}
    for cells in vv_by_solver.values():
        for vv, cell in cells.items():
            totals_by_vv[vv]["met"] += cell["met"]
            totals_by_vv[vv]["total"] += cell["total"]

    verif_totals = {b: {"met": 0, "total": 0} for b in _VERIF_BUCKETS}
    for cells in verif_by_solver.values():
        for b, cell in cells.items():
            verif_totals[b]["met"] += cell["met"]
            verif_totals[b]["total"] += cell["total"]

    runs = [s["run"]["status"] for s in suites]
    statuses = ("ok", "failed", "timeout", "skipped", "not_run")
    suites_by_vv = {vv: {st: 0 for st in statuses} for vv in reg.VV_KINDS}
    suites_by_val_tier = {t: {st: 0 for st in statuses} for t in reg.VAL_TIERS}
    for s in suites:
        svv = s.get("vv", reg.VV_CODE)
        st = s["run"]["status"]
        if svv in suites_by_vv and st in suites_by_vv[svv]:
            suites_by_vv[svv][st] += 1
        stier = s.get("val_tier", "")
        if svv == reg.VV_VALIDATION and stier in suites_by_val_tier and st in suites_by_val_tier[stier]:
            suites_by_val_tier[stier][st] += 1

    def _v_agg(vals: list[float]) -> dict:
        if not vals:
            return {"mean": None, "n": 0}
        return {"mean": reg._round(sum(vals) / len(vals)), "n": len(vals)}

    v_by_solver_summary: dict[str, dict] = {}
    for solver, vals in val_v_by_solver.items():
        sp_map = val_v_by_solver_split.get(solver, {})
        v_by_solver_summary[solver] = {
            **_v_agg(vals),
            "blind": _v_agg(sp_map.get(reg.SPLIT_BLIND, [])),
            "calibration": _v_agg(sp_map.get(reg.SPLIT_CALIBRATION, [])),
        }

    return {
        "targets": totals,
        "targets_by_solver": by_solver,
        "targets_by_vv": totals_by_vv,
        "targets_by_vv_and_solver": vv_by_solver,
        "verification": {"totals": verif_totals, "by_solver": verif_by_solver},
        "validation": {
            "total": totals_by_vv[reg.VV_VALIDATION],
            "by_solver": val_by_solver,
            "by_tier": val_by_tier,
            "by_split": val_by_split,
            "by_solver_split": val_by_solver_split,
            "by_measurement_level": val_by_meas,
            "by_solver_measurement_level": val_by_solver_meas,
            "v_metric": {
                **_v_agg(val_v_all),
                "by_split": {sp: _v_agg(val_v_by_split[sp]) for sp in reg.VAL_SPLITS},
                "by_solver": v_by_solver_summary,
            },
        },
        "suites": {st: runs.count(st) for st in statuses},
        "suites_by_vv": suites_by_vv,
        "suites_by_val_tier": suites_by_val_tier,
    }


def build_scorecard() -> dict:
    ctx = make_ctx()
    suites = [score_suite(s, ctx) for s in reg.SUITES]
    return {"schema": SCHEMA, "summary": summarize(suites), "suites": suites}


def cmd_score(_args) -> int:
    card = build_scorecard()
    _dump(SCORECARD_JSON, card)
    tv = card["summary"]["targets_by_vv"]
    print("targets met: " + ", ".join(f"{reg.VV_LABEL[v]} {tv[v]['met']}/{tv[v]['total']}" for v in reg.VV_KINDS))
    print("suites: " + ", ".join(f"{n} {st}" for st, n in card["summary"]["suites"].items() if n))
    errors = [(s["id"], s["extract_error"]) for s in card["suites"] if "extract_error" in s]
    for sid, err in errors:
        print(f"  extract error in {sid}: {err}", file=sys.stderr)
    print(f"wrote {SCORECARD_JSON}")
    return 2 if errors else 0


# ---------------------------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------------------------


def _num(x) -> str:
    if x is None:
        return ""
    if x == 0:
        return "0"
    ax = abs(x)
    if ax >= 1e5 or ax < 1e-3:
        return f"{x:.3g}"
    return f"{x:.4g}"


def _err(c: dict) -> str:
    e = c.get("error")
    if e is None:
        return ""
    if c["kind"] == "abs":
        return f"{e:+.3g}"
    # A miss that rounds onto its target is shown with one more digit, so the row does not read as met.
    digits = 2 if c["status"] == "miss" and "target" in c and round(abs(100 * e), 1) <= 100 * c["target"] else 1
    return f"{100 * e:+.{digits}f}%"


def _target(c: dict) -> str:
    if "target" not in c:
        return ""
    t = c["target"]
    if c["kind"] == "rel":
        return f"±{100 * t:g}%"
    if c["kind"] == "abs":
        return f"±{t:g}"
    return f"{'≤' if c['op'] == '<=' else '≥'} {t:g}"


_MARK = {"met": "met", "miss": "**miss**", "info": "—"}
_RUN_MARK = {"ok": "ran", "failed": "**failed**", "timeout": "**timed out**", "skipped": "skipped", "not_run": "not run"}


def _case_key(c: dict) -> tuple:
    """Checks that are the same case run by different pipelines share this key."""
    return (c["label"].split(RUN_FAILED)[0], c.get("reference"), c.get("units", ""), c.get("target"), c["kind"])


def _variant_groups(checks: list[dict]) -> list[list[dict]]:
    """Checks carrying a `variant`, grouped by case, in first-seen order."""
    groups: dict[tuple, list[dict]] = {}
    for c in checks:
        if c.get("variant"):
            groups.setdefault(_case_key(c), []).append(c)
    return list(groups.values())


def _md_cell(text: str) -> str:
    return " ".join(text.splitlines()).replace("|", r"\|")


def _e4_bound(c: dict) -> str:
    """Format deterministic numerical bias bounds E4 (Roache GCI / grid-shift spread)."""
    parts: list[str] = []
    units = c.get("units", "")
    for key, tag in (("e4_gci", "GCI"), ("e4_shift_spread", "shift")):
        val = c.get(key)
        if val is None:
            continue
        if c["kind"] == "rel":
            parts.append(f"{tag} ±{_num(100 * val)}%")
        elif units == "%":
            parts.append(f"{tag} ±{_num(val)}%")
        elif c["kind"] == "abs" and units:
            parts.append(f"{tag} ±{_num(val)} {units}")
        else:
            parts.append(f"{tag} ±{_num(val)}")
    return "; ".join(parts)


def _uncert_cell(c: dict, key: str) -> str:
    """Format 95% experimental (E1) or input-UQ uncertainty matching the check's scale/units."""
    val = c.get(key)
    if val is None:
        return ""
    units = c.get("units", "")
    if c["kind"] == "rel":
        return f"±{_num(100 * val)}%"
    if units == "%":
        return f"±{_num(val)}%"
    if units:
        return f"±{_num(val)} {units}"
    return f"±{_num(val)}"


def _v_cell(c: dict) -> str:
    vm = c.get("v_metric")
    if vm is None:
        return ""
    return f"{vm:.3f}"


def _check_table(checks: list[dict]) -> list[str]:
    out: list[str] = []
    mixed_vv = len({_check_vv(c) for c in checks}) > 1
    plain = [c for c in checks if not c.get("variant")]
    if plain:
        has_e1 = any(c.get("e1_uncert") is not None for c in plain)
        has_uq = any(c.get("uq_input_ci") is not None for c in plain)
        has_v = any(c.get("v_metric") is not None for c in plain)
        has_e4 = any(c.get("e4_gci") is not None or c.get("e4_shift_spread") is not None for c in plain)
        cols = (
            ["Check"]
            + (["V&V"] if mixed_vv else [])
            + ["Measured", "Reference"]
            + (["E1 (±)"] if has_e1 else [])
            + (["UQ (±)"] if has_uq else [])
            + ["Error"]
            + (["V"] if has_v else [])
            + ["Target"]
            + (["E4 bound"] if has_e4 else [])
            + [""]
        )
        align = (
            ["---"]
            + (["---"] if mixed_vv else [])
            + ["---:", "---:"]
            + (["---:"] if has_e1 else [])
            + (["---:"] if has_uq else [])
            + ["---:"]
            + (["---:"] if has_v else [])
            + ["---:"]
            + (["---:"] if has_e4 else [])
            + ["---"]
        )
        out += ["| " + " | ".join(cols) + " |", "|" + "|".join(align) + "|"]
        for c in plain:
            units = f" {c['units']}" if c.get("units") else ""
            row = [_md_cell(c["label"])]
            if mixed_vv:
                row.append(reg.VV_SHORT[_check_vv(c)])
            row += [f"{_num(c.get('measured'))}{units}", _num(c.get("reference"))]
            if has_e1:
                row.append(_uncert_cell(c, "e1_uncert"))
            if has_uq:
                row.append(_uncert_cell(c, "uq_input_ci"))
            row.append(_err(c))
            if has_v:
                row.append(_v_cell(c))
            row.append(_target(c))
            if has_e4:
                row.append(_e4_bound(c))
            row.append(_MARK[c["status"]])
            out.append("| " + " | ".join(row) + " |")
    groups = _variant_groups(checks)
    if groups:
        variants = list(dict.fromkeys(c["variant"] for g in groups for c in g))
        has_e1_v = any(c.get("e1_uncert") is not None for g in groups for c in g)
        if out:
            out.append("")
        out.append("One row per case, one column per pipeline: measured value, error, and continuous metric V against the reference. Bold misses the qualification gate.")
        out.append("")
        v_cols = ["Case"] + (["V&V"] if mixed_vv else []) + ["Reference"] + (["E1 (±)"] if has_e1_v else []) + ["Target"] + [_md_cell(v) for v in variants]
        v_align = ["---"] + (["---"] if mixed_vv else []) + ["---:"] + (["---:"] if has_e1_v else []) + ["---:"] + ["---:"] * len(variants)
        out.append("| " + " | ".join(v_cols) + " |")
        out.append("|" + "|".join(v_align) + "|")
        for g in groups:
            by_variant = {c["variant"]: c for c in g}
            first = g[0]
            units = f" {first['units']}" if first.get("units") else ""
            cells = []
            for v in variants:
                c = by_variant.get(v)
                if c is None:
                    cells.append("")
                elif c.get("measured") is None:
                    cells.append("**failed**")
                else:
                    e4 = _e4_bound(c)
                    v_str = f"V={c['v_metric']:.3f}" if c.get("v_metric") is not None else ""
                    meta = ", ".join(p for p in (_err(c), v_str, e4) if p)
                    text = f"{_num(c['measured'])} ({meta})" if meta else _num(c["measured"])
                    cells.append(f"**{text}**" if c["status"] == "miss" else text)
            label = first["label"].split(RUN_FAILED)[0]
            row = [_md_cell(label)]
            if mixed_vv:
                row.append(reg.VV_SHORT[_check_vv(first)])
            row.append(f"{_num(first.get('reference'))}{units}")
            if has_e1_v:
                e1_src = next((c for c in g if c.get("e1_uncert") is not None), first)
                row.append(_uncert_cell(e1_src, "e1_uncert"))
            row.append(_target(first))
            row.extend(cells)
            out.append("| " + " | ".join(row) + " |")
    return out


_PIPELINE_ORDER = ("SA", "LES", "SST", "SST + PLIC")


def _pipeline_rank(variant: str) -> tuple:
    return (_PIPELINE_ORDER.index(variant) if variant in _PIPELINE_ORDER else len(_PIPELINE_ORDER), variant)


def closure_comparison(suites: list[dict]) -> list[dict]:
    """Per suite, V&V category, and set of pipelines run on the same cases: how many cases each
    pipeline brings within target, and its median absolute error over the cases every pipeline of
    the set produced a number for. Like for like, so a pipeline that only finished the easy cases
    cannot look better, and verification cases are not pooled with empirical validation."""
    rows = []
    for s in suites:
        sets: dict[tuple, list[list[dict]]] = {}
        for g in _variant_groups(s["checks"]):
            if len(g) > 1 and all(c["kind"] == "rel" and "target" in c for c in g):
                vv = _check_vv(g[0])
                key = (vv, tuple(sorted({c["variant"] for c in g}, key=_pipeline_rank)))
                sets.setdefault(key, []).append(g)
        for (vv, variants), groups in sets.items():
            complete = [g for g in groups if all(c.get("error") is not None for c in g)]
            by_variant = {}
            for v in variants:
                errs = sorted(abs(c["error"]) for g in complete for c in g if c["variant"] == v)
                mid = len(errs) // 2
                by_variant[v] = {
                    "met": sum(1 for g in groups for c in g if c["variant"] == v and c["status"] == "met"),
                    "failed": sum(1 for g in groups for c in g if c["variant"] == v and c.get("error") is None),
                    "median_abs_error": (errs[mid] if len(errs) % 2 else 0.5 * (errs[mid - 1] + errs[mid])) if errs else None,
                }
            rows.append({"suite": s["id"], "vv": vv, "variants": list(variants), "cases": len(groups), "compared": len(complete), "by_variant": by_variant})
    return rows


def _miss_size(c: dict) -> float:
    """How far past its target a missed check is, as a ratio, for sorting the gap list."""
    got = c.get("measured") if c["kind"] == "bound" else abs(c.get("error") or 0.0)
    t = c["target"]
    if got is None or not t:
        return float("inf")
    return got / t if c["op"] == "<=" else t / max(got, 1e-300)


def _format_run_counts(counts: dict) -> str:
    parts = [
        f"{counts[st]} {label}"
        for st, label in (("ok", "ran clean"), ("failed", "failed"), ("timeout", "timed out"), ("skipped", "skipped"), ("not_run", "not yet run"))
        if counts.get(st)
    ]
    return ", ".join(parts) or "none"


def render(card: dict) -> str:
    schema_ver = card.get("schema", 1)
    if schema_ver < SCHEMA:
        raise ValueError(
            f"validation/scorecard.json has schema {schema_ver} (< {SCHEMA}); "
            "run `python3 scripts/scorecard.py score` to regenerate it before rendering."
        )
    L: list[str] = []
    add = L.append
    add("# Verification & validation scorecard")
    add("")
    add("<!-- Generated by `python3 scripts/scorecard.py render` from validation/scorecard.json. Do not edit by hand. -->")
    add("")
    add(
        "Every number here was measured by a runner under `scripts/` and scored against a reference. "
        "Re-run with `python3 scripts/scorecard.py all` (see [README](README.md#scorecard)); "
        "`python3 scripts/scorecard.py stale` lists suites whose solver sources have changed since they were measured."
    )
    add("")
    add(
        "Following Oberkampf & Trucano (2002, SAND2002-0529 / AIAA G-077-1998), discrepancy against nature decomposes as "
        "$\\Delta = E_1 + E_2 + E_3 + E_4$. **Verification** (*solving the equations right*) bounds discrete formulation, code, "
        "and numerical solution errors ($E_3, E_4$) via exact analytical solutions, DNS, grid convergence, parity, and cross-code "
        "comparisons (OpenFOAM, Capytaine, strip theory). **Empirical validation** (*solving the right equations*) compares against "
        "**physical experiments only** ($E_1$) to assess physical model fidelity ($E_2$)."
    )
    add("")
    add(
        "**Validation metrics vs. qualification gates (Oberkampf & Trucano §§4.6–4.7):** "
        "The **continuous validation metric $V \\in [0, 1]$** (`scripts/vv_metrics.py`, Eq. 16/18/22: $V = 1 - \\tanh(|e|)$ averaged without "
        "sign cancellation; $V = 1$ perfect match, $V \\to 0$ large discrepancy) measures quantitative model-vs-reference agreement alongside "
        "deterministic numerical bounds ($E_4$) and experimental uncertainty ($E_1$) as the 3-part `(E4, E1, V)` tuple. "
        "A **target / qualification gate** (`validation/baselines.json`) is a separate binary engineering-adequacy goal (`met` / `miss`), "
        "not a regression bound. Runner exit codes and `Regression log pass / fail` lines enforce stability against recorded regression bounds. "
        "Rows marked — are reported without a qualification gate."
    )
    add("")

    # --- summary ---
    summary = card["summary"]
    add("## Summary")
    add("")
    add("### Verification (Code & Solution Verification — $E_3, E_4$)")
    add("")
    add(
        "Checks against exact analytical solutions, spectral DNS, cross-code references (OpenFOAM v2512, Capytaine, strip theory), "
        "and spatial/temporal grid-convergence order. Cross-code comparisons test consistency between implementations and are counted "
        "under verification, not empirical validation."
    )
    add("")
    verif = summary["verification"]
    add("| Solver | Analytic / DNS (Code) | Cross-code (Code) | Convergence (Solution) |")
    add("|---|---:|---:|---:|")
    for solver in reg.SOLVER_TITLE:
        cells = verif["by_solver"].get(solver)
        if not cells or solver == "multi":
            continue
        row = [f"{cells[b]['met']} / {cells[b]['total']}" if b in cells else "" for b in _VERIF_BUCKETS]
        add(f"| {reg.SOLVER_TITLE[solver]} | " + " | ".join(row) + " |")
    vt = verif["totals"]
    add("| **All verification** | " + " | ".join(f"**{vt[b]['met']} / {vt[b]['total']}**" for b in _VERIF_BUCKETS) + " |")
    add("")
    sbv = summary["suites_by_vv"]
    add(
        f"Verification suites — Code verification: {_format_run_counts(sbv[reg.VV_CODE])}; "
        f"Solution verification: {_format_run_counts(sbv[reg.VV_SOLUTION])}."
    )
    add("")

    add("### Empirical Validation (Physical Experiments — $E_1, E_2$)")
    add("")
    add(
        "Checks against physical towing-tank, water-tunnel, wind-tunnel, drop-test, and sea-trial measurements only, "
        "separated into **Blind validation (held-out)** (frozen parameters never tuned to the dataset) and **Calibration / dev** "
        "(used during model/closure development; see [`CALIBRATION_MANIFEST.md`](CALIBRATION_MANIFEST.md)). "
        "`Mean V (n)` averages continuous Eq. (16) $V$ across all measured-vs-reference empirical checks with a physical scale "
        "(excluding bound-only diagnostics and unscaled absolute `info` rows; multi-variant closures contribute one row per pipeline)."
    )
    add("")
    val = summary["validation"]
    by_ss = val.get("by_solver_split", {})
    by_sp = val.get("by_split", {})
    v_meta = val.get("v_metric", {})
    v_by_solver = v_meta.get("by_solver", {})
    add("| Solver | Blind validation (held-out) | Calibration / dev | All Lab / EFD | Mean V (n) |")
    add("|---|---:|---:|---:|---:|")
    for solver in reg.SOLVER_TITLE:
        cell = val["by_solver"].get(solver)
        if not cell or solver == "multi":
            continue
        scells = by_ss.get(solver, {})
        b_str = f"{scells[reg.SPLIT_BLIND]['met']} / {scells[reg.SPLIT_BLIND]['total']}" if reg.SPLIT_BLIND in scells else ""
        c_str = f"{scells[reg.SPLIT_CALIBRATION]['met']} / {scells[reg.SPLIT_CALIBRATION]['total']}" if reg.SPLIT_CALIBRATION in scells else ""
        vs_info = v_by_solver.get(solver) or {}
        vs_mean = vs_info.get("mean")
        v_str = f"{vs_mean:.3f} ({vs_info['n']})" if vs_mean is not None else ""
        add(f"| {reg.SOLVER_TITLE[solver]} | {b_str} | {c_str} | {cell['met']} / {cell['total']} | {v_str} |")
    bt = by_sp.get(reg.SPLIT_BLIND, {"met": 0, "total": 0})
    ct = by_sp.get(reg.SPLIT_CALIBRATION, {"met": 0, "total": 0})
    v_all_mean = v_meta.get("mean")
    v_all_str = f"**{v_all_mean:.3f} ({v_meta['n']})**" if v_all_mean is not None else ""
    add(
        f"| **All empirical validation** | **{bt['met']} / {bt['total']}** | **{ct['met']} / {ct['total']}** | "
        f"**{val['total']['met']} / {val['total']['total']}** | {v_all_str} |"
    )
    add("")
    by_tier = val.get("by_tier", {})
    svt = summary.get("suites_by_val_tier", {})
    add("#### Empirical validation by Oberkampf & Trucano 4-tier hierarchy ([`VV_HIERARCHY.md`](VV_HIERARCHY.md))")
    add("")
    add("| Validation tier | Suites | Lab / EFD targets met |")
    add("|---|---|---:|")
    for tier in reg.VAL_TIERS:
        tcell = by_tier.get(tier, {"met": 0, "total": 0})
        t_suites = _format_run_counts(svt.get(tier, {}))
        add(f"| {reg.VAL_TIER_LABEL[tier]} | {t_suites} | {tcell['met']} / {tcell['total']} |")
    add("")
    by_meas = val.get("by_measurement_level", {})
    by_sm = val.get("by_solver_measurement_level", {})
    add("#### Empirical validation by measurement specificity (Oberkampf & Trucano §4.3 Guideline 5)")
    add("")
    add("| Solver | " + " | ".join(reg.MEAS_LEVEL_SHORT[m] for m in reg.MEAS_LEVELS) + " |")
    add("|---|" + "---:|" * len(reg.MEAS_LEVELS))
    for solver in reg.SOLVER_TITLE:
        mcells = by_sm.get(solver)
        if not mcells or solver == "multi":
            continue
        row = [f"{mcells[m]['met']} / {mcells[m]['total']}" if m in mcells else "" for m in reg.MEAS_LEVELS]
        add(f"| {reg.SOLVER_TITLE[solver]} | " + " | ".join(row) + " |")
    add("| **All empirical validation** | " + " | ".join(f"**{by_meas.get(m, {'met': 0, 'total': 0})['met']} / {by_meas.get(m, {'met': 0, 'total': 0})['total']}**" for m in reg.MEAS_LEVELS) + " |")
    add("")
    add(f"Empirical validation suites: {_format_run_counts(sbv[reg.VV_VALIDATION])}.")
    add("")
    add(f"All suites combined: {_format_run_counts(summary['suites'])}.")
    add("")

    # --- suite status ---
    add("## Suites")
    add("")
    add(
        "`+` after a commit: the suite's runner or solver sources had edits not yet in that commit when it was measured. "
        "`scorecard.py stale` compares content, not commits, so it stays correct either way. "
        "`Regression log pass / fail` reflects runner stability checks; `Qualification gates` reflects binary accuracy goals; "
        "`Mean V` reports the empirical-only continuous metric for empirical validation suites and the verification metric for verification suites."
    )
    add("")
    add("| Suite | V&V | Runner | Run | Wall time | Regression log pass / fail | Qualification gates | Mean V | Measured at |")
    add("|---|---|---|---|---:|---:|---:|---:|---|")
    for s in card["suites"]:
        run = s["run"]
        scored = [c for c in s["checks"] if c["status"] != "info"]
        met = sum(c["status"] == "met" for c in scored)
        when = ""
        if run.get("git_sha"):
            when = f"{run.get('started_utc', '')[:10]} at `{run['git_sha'][:7]}`{'+' if run.get('sources_dirty') else ''}"
        wall = f"{run['wall_s']:.0f} s" if "wall_s" in run else ""
        lines = s.get("status_lines") or {}
        line_cell = f"{lines.get('pass', 0)} / {lines.get('fail', 0)}" if lines.get("pass") or lines.get("fail") else ""
        vv_cell = reg.VV_SHORT.get(s.get("vv", reg.VV_CODE), "")
        vm_d = s.get("validation_metrics") or {}
        vm_s = vm_d.get("v_emp_mean") if s.get("vv") == reg.VV_VALIDATION and vm_d.get("v_emp_mean") is not None else vm_d.get("v_mean")
        v_cell = f"{vm_s:.3f}" if vm_s is not None else ""
        add(f"| [{s['id']}](#{s['id']}) | {vv_cell} | `{s['script']}` | {_RUN_MARK[run['status']]} | {wall} | {line_cell} | {f'{met} / {len(scored)}' if scored else ''} | {v_cell} | {when} |")
    add("")

    # --- pipelines side by side ---
    comparison = closure_comparison(card["suites"])
    if comparison:
        add("## Pipelines compared")
        add("")
        add("Cases a suite ran with more than one turbulence closure or interface scheme. Each cell is targets met out of the cases run, "
            "then the median absolute error over the cases where every pipeline in that row produced a number.")
        add("")
        columns = sorted({v for r in comparison for v in r["variants"]}, key=_pipeline_rank)
        add(f"| Suite | V&V | Cases | {' | '.join(columns)} |")
        add(f"|---|---|---:|{'---:|' * len(columns)}")
        for r in comparison:
            cells = []
            for v in columns:
                b = r["by_variant"].get(v)
                if b is None:
                    cells.append("")
                    continue
                cell = f"{b['met']} / {r['cases']}"
                if b["median_abs_error"] is not None:
                    cell += f" · {100 * b['median_abs_error']:.1f}%"
                if b["failed"]:
                    cell += f" · {b['failed']} failed"
                cells.append(cell)
            vv_cell = reg.VV_SHORT.get(r.get("vv", reg.VV_VALIDATION), "")
            add(f"| [{r['suite']}](#{r['suite']}) | {vv_cell} | {r['cases']} | {' | '.join(cells)} |")
        add("")

    # --- gap list ---
    misses = [(s, c) for s in card["suites"] for c in s["checks"] if c["status"] == "miss"]
    add("## Missed targets")
    add("")
    if misses:
        add(f"{len(misses)} in all, largest overshoot first. The ratio is how many times past its target the measurement is.")
        add("")
        add("| Suite | V&V | Check | Measured | Reference | Error | Target | × target |")
        add("|---|---|---|---:|---:|---:|---:|---:|")
        ranked = sorted(misses, key=lambda sc: -_miss_size(sc[1]))
        for s, c in ranked[:MAX_GAP_ROWS]:
            label = _md_cell(c["label"] + (f" ({c['variant']})" if c.get("variant") else ""))
            vv_cell = reg.VV_SHORT[_check_vv(c)]
            add(f"| [{s['id']}](#{s['id']}) | {vv_cell} | {label} | {_num(c.get('measured'))} | {_num(c.get('reference'))} | {_err(c)} | {_target(c)} | {_miss_size(c):.1f} |")
        if len(ranked) > MAX_GAP_ROWS:
            add("")
            add(f"{len(ranked) - MAX_GAP_ROWS} smaller misses are not listed here; each is marked in its suite's table below.")
    else:
        add("None.")
    add("")

    # --- per suite ---
    add("## Results by suite")
    for s in card["suites"]:
        run = s["run"]
        add("")
        add(f"### {s['id']}")
        add("")
        vv_label = reg.VV_LABEL.get(s.get("vv", reg.VV_CODE), "")
        add(f"{s['title']}. *(Primary category: **{vv_label}**)*")
        add("")
        vm = s.get("validation_metrics") or {}
        if vm.get("v_mean") is not None:
            if s.get("vv") == reg.VV_VALIDATION and vm.get("v_emp_mean") is not None:
                tuple_parts = [f"V_emp = **{vm['v_emp_mean']:.3f}** (min {vm['v_emp_min']:.3f}, n = {vm['n_emp_v']})"]
                if vm.get("v_verif_mean") is not None:
                    tuple_parts.append(f"V_verif = {vm['v_verif_mean']:.3f} (n = {vm['n_verif_v']})")
            else:
                tuple_parts = [f"V = **{vm['v_mean']:.3f}** (min {vm['v_min']:.3f}, n = {vm['n_v']})"]
            if vm.get("e1_max_rel") is not None:
                tuple_parts.append(f"E1 max ±{_num(100 * vm['e1_max_rel'])}%")
            if vm.get("e4_max_rel") is not None:
                tuple_parts.append(f"E4 max ±{_num(100 * vm['e4_max_rel'])}%")
            add("Validation metric & error tuple `(E4, E1, V)`: " + " · ".join(tuple_parts) + ".")
            add("")
        if run["status"] == "not_run":
            add("Not yet run.")
            continue
        if run["status"] == "skipped":
            add(f"Skipped: {run.get('skip_reason', '')}.")
            continue
        add(f"`{run.get('command', '')}`")
        add("")
        if run["status"] != "ok":
            add(f"**The runner {_RUN_MARK[run['status']].strip('*')}** (exit code {run.get('exit_code')}), so the numbers below may be incomplete.")
            add("")
            if s.get("log_tail"):
                add("```text")
                L.extend(s["log_tail"])
                add("```")
                add("")
        if "extract_error" in s:
            add(f"**Results could not be read:** {s['extract_error']}")
            add("")
        failing = (s.get("status_lines") or {}).get("failing") or []
        if failing:
            add("Log lines the runner marked as failing:")
            add("")
            for text in failing:
                add(f"- {text}")
            add("")
        lines = s.get("status_lines") or {}
        if s["checks"]:
            L.extend(_check_table(s["checks"]))
        elif lines.get("pass") or lines.get("fail"):
            add(f"No structured results yet; this suite is tracked by its exit code and its log: {lines.get('pass', 0)} checks passed, {lines.get('fail', 0)} failed.")
        else:
            add("No structured results yet; this suite is tracked by its exit code only.")
    add("")
    return "\n".join(L)


def cmd_render(_args) -> int:
    text = render(_load(SCORECARD_JSON))
    _write_text_atomic(SCORECARD_MD, text)
    print(f"wrote {SCORECARD_MD}")
    return 0


# ---------------------------------------------------------------------------------------------
# check, stale, diff, list
# ---------------------------------------------------------------------------------------------


def registry_problems() -> list[str]:
    problems = []
    registered = {s.script for s in reg.SUITES}
    on_disk = {os.path.basename(p) for pat in ("validate_*.py", "run_*.py") for p in glob.glob(_abs(f"scripts/{pat}"))}
    for script in sorted(on_disk - registered - set(reg.EXCLUDED)):
        problems.append(f"scripts/{script} is neither a suite in scorecard_suites.SUITES nor listed in EXCLUDED")
    for script in sorted(registered | set(reg.EXCLUDED)):
        if not os.path.isfile(_abs(f"scripts/{script}")):
            problems.append(f"scorecard_suites.py names scripts/{script}, which does not exist")
    ids = [s.id for s in reg.SUITES]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"duplicate suite id {dup}")
    for s in reg.SUITES:
        if s.solver not in reg.SOLVER_SOURCES or s.solver not in reg.SOLVER_TITLE:
            problems.append(f"suite {s.id} has unknown solver group {s.solver}")
        if s.vv not in reg.VV_KINDS:
            problems.append(f"suite {s.id} has unknown vv category {s.vv}")
        if s.vv == reg.VV_VALIDATION:
            if s.val_tier not in reg.VAL_TIERS:
                problems.append(f"empirical validation suite {s.id} must declare val_tier in {reg.VAL_TIERS}")
            if s.val_split not in reg.VAL_SPLITS:
                problems.append(f"empirical validation suite {s.id} must declare val_split in {reg.VAL_SPLITS}")
            if s.measurement_level not in reg.MEAS_LEVELS:
                problems.append(f"empirical validation suite {s.id} must declare measurement_level in {reg.MEAS_LEVELS}")
            if not s.applications:
                problems.append(f"empirical validation suite {s.id} must declare at least one application pyramid in applications")
        else:
            if s.val_tier and s.val_tier not in reg.VAL_TIERS:
                problems.append(f"suite {s.id} has unknown val_tier {s.val_tier}")
            if s.val_split and s.val_split not in reg.VAL_SPLITS:
                problems.append(f"suite {s.id} has unknown val_split {s.val_split}")
            if s.measurement_level and s.measurement_level not in reg.MEAS_LEVELS:
                problems.append(f"suite {s.id} has unknown measurement_level {s.measurement_level}")
        for app in s.applications:
            if app not in reg.APP_PYRAMIDS:
                problems.append(f"suite {s.id} has unknown application pyramid {app}")
        if s.test_role not in reg.ROLE_KINDS:
            problems.append(f"suite {s.id} has unknown test_role {s.test_role}")
        if s.extract and not s.raw_path:
            problems.append(f"suite {s.id} has an extractor but no result file")
    manifest_path = _abs(CALIBRATION_MANIFEST)
    lit_files = sorted(os.path.basename(p) for p in glob.glob(_abs("validation/literature/*.json")))
    if lit_files:
        if not os.path.isfile(manifest_path):
            problems.append(f"{CALIBRATION_MANIFEST} is missing (required to classify {len(lit_files)} validation/literature/*.json datasets)")
        else:
            try:
                manifest = _load(CALIBRATION_MANIFEST)
            except (OSError, ValueError) as e:
                problems.append(f"{CALIBRATION_MANIFEST} could not be parsed: {e}")
                manifest = None
            if isinstance(manifest, dict):
                valid_splits = {*reg.VAL_SPLITS, "verification_or_forcing"}
                entries = manifest.get("datasets")
                if not isinstance(entries, list):
                    problems.append(f"{CALIBRATION_MANIFEST} must contain a `datasets` list")
                    entries = []
                listed: dict[str, str] = {}
                for idx, e in enumerate(entries):
                    if not isinstance(e, dict):
                        problems.append(f"{CALIBRATION_MANIFEST} datasets[{idx}] must be an object")
                        continue
                    fname = e.get("file")
                    split = e.get("split")
                    if not isinstance(fname, str) or not fname.strip():
                        problems.append(f"{CALIBRATION_MANIFEST} datasets[{idx}] missing non-empty string `file`")
                        continue
                    if fname in listed:
                        problems.append(f"{CALIBRATION_MANIFEST} has duplicate dataset entry `{fname}`")
                        continue
                    if not isinstance(split, str) or split not in valid_splits:
                        problems.append(f"{CALIBRATION_MANIFEST} dataset `{fname}` has invalid split {split!r}")
                    if not isinstance(e.get("solvers"), list) or not e["solvers"]:
                        problems.append(f"{CALIBRATION_MANIFEST} dataset `{fname}` missing non-empty `solvers` list")
                    if not isinstance(e.get("rationale"), str) or not e["rationale"].strip():
                        problems.append(f"{CALIBRATION_MANIFEST} dataset `{fname}` missing non-empty `rationale`")
                    listed[fname] = split if isinstance(split, str) else ""
                for f in sorted(set(lit_files) - set(listed)):
                    problems.append(f"validation/literature/{f} is missing from {CALIBRATION_MANIFEST}")
                for f in sorted(set(listed) - set(lit_files)):
                    problems.append(f"{CALIBRATION_MANIFEST} lists nonexistent dataset validation/literature/{f}")
                ledger = manifest.get("model_parameter_ledger")
                if isinstance(ledger, list):
                    for idx, item in enumerate(ledger):
                        if not isinstance(item, dict):
                            problems.append(f"{CALIBRATION_MANIFEST} model_parameter_ledger[{idx}] must be an object")
                            continue
                        lid = item.get("id", f"index_{idx}")
                        for rel_f in item.get("files") or []:
                            if not isinstance(rel_f, str) or not os.path.isfile(_abs(rel_f)):
                                problems.append(f"{CALIBRATION_MANIFEST} ledger `{lid}` references missing file `{rel_f}`")
                        for ds in item.get("informed_by_datasets") or []:
                            if ds not in listed:
                                problems.append(f"{CALIBRATION_MANIFEST} ledger `{lid}` informed_by_datasets references unknown dataset `{ds}`")
                            elif listed[ds] == reg.SPLIT_BLIND:
                                problems.append(
                                    f"{CALIBRATION_MANIFEST} ledger `{lid}` lists `{ds}` in informed_by_datasets, "
                                    f"which is classified as `{reg.SPLIT_BLIND}` (must be reclassified to `{reg.SPLIT_CALIBRATION}`)"
                                )
            elif manifest is not None:
                problems.append(f"{CALIBRATION_MANIFEST} root must be a JSON object")
        # Validate any experimental_uncertainty (E1) blocks present in validation/literature/*.json (pure stdlib)
        for fname in lit_files:
            rel_lit = f"validation/literature/{fname}"
            try:
                lit_obj = _load(rel_lit)
            except (OSError, ValueError) as e:
                problems.append(f"{rel_lit} could not be parsed: {e}")
                continue
            if isinstance(lit_obj, dict) and "experimental_uncertainty" in lit_obj:
                problems.extend(reg.validate_e1_block(lit_obj, rel_lit))
    return problems


def cmd_check(_args) -> int:
    problems = registry_problems()
    if os.path.isfile(_abs(SCORECARD_JSON)):
        recorded = _load(SCORECARD_JSON)
        fresh = build_scorecard()
        if recorded != json.loads(json.dumps(fresh)):
            problems.append(f"{SCORECARD_JSON} does not match the recorded results; run `python3 scripts/scorecard.py score render`")
        if os.path.isfile(_abs(SCORECARD_MD)):
            with open(_abs(SCORECARD_MD), encoding="utf-8") as f:
                md = f.read()
        else:
            md = ""
        if md != render(recorded):
            problems.append(f"{SCORECARD_MD} does not match {SCORECARD_JSON}; run `python3 scripts/scorecard.py render`")
        for s in fresh["suites"]:
            if "extract_error" in s:
                problems.append(f"suite {s['id']}: {s['extract_error']}")
    else:
        problems.append(f"{SCORECARD_JSON} is missing; run `python3 scripts/scorecard.py score render`")
    for p in problems:
        print(f"ERROR: {p}", file=sys.stderr)
    if not problems:
        print(f"scorecard OK: {len(reg.SUITES)} suites registered, {len(reg.EXCLUDED)} runners excluded, {SCORECARD_JSON} and {SCORECARD_MD} in sync.")
    return 1 if problems else 0


def _recorded_runner(meta: dict) -> str:
    if meta.get("runner") == "rust" or meta.get("command", "").startswith("lamx "):
        return "rust"
    return "python"


def stale_suites() -> list[tuple[str, str]]:
    """(suite id, reason) for every suite whose recorded run no longer describes the current sources."""
    out = []
    for suite in reg.SUITES:
        run_path = f"{RUNS_DIR}/{suite.id}.json"
        if not os.path.isfile(_abs(run_path)):
            out.append((suite.id, "never run"))
            continue
        meta = _load(run_path)
        if meta["status"] == "skipped":
            out.append((suite.id, f"skipped ({meta.get('skip_reason', '')})"))
            continue
        rec_runner = _recorded_runner(meta)
        if meta.get("sources_digest") == sources_digest(suite, runner=rec_runner):
            continue
        # The digest decides; git, where the recorded commit is available, names the files.
        sha = meta.get("git_sha", "")
        changed = _git("diff", "--name-only", sha, "--", *source_files(suite, runner=rec_runner)).splitlines() if sha else []
        if changed:
            shown = ", ".join(changed[:3]) + (f" and {len(changed) - 3} more" if len(changed) > 3 else "")
            out.append((suite.id, f"sources changed since it was measured at {sha[:7]}: {shown}"))
        else:
            out.append((suite.id, f"sources changed since it was measured ({meta.get('started_utc', '')[:10]})"))
    return out


def cmd_stale(args) -> int:
    stale = stale_suites()
    for sid, why in stale:
        print(f"{sid}: {why}")
    if not stale:
        print("every suite was measured on the current solver sources")
    if args.ids:
        print(",".join(sid for sid, _ in stale))
    return 1 if stale and args.strict else 0


def cmd_diff(args) -> int:
    with open(args.old, encoding="utf-8") as f:
        old = json.load(f)
    if args.new:
        with open(args.new, encoding="utf-8") as f:
            new = json.load(f)
    else:
        new = _load(SCORECARD_JSON)
    min_v_move = getattr(args, "min_v_move", 0.005)
    # Check ids are unique within a suite only (two suites may both report `suboff.rest_buoyancy`).
    old_checks = {f"{s['id']}/{c['id']}": c for s in old["suites"] for c in s["checks"]}
    new_checks = {f"{s['id']}/{c['id']}": c for s in new["suites"] for c in s["checks"]}
    flips, moves, v_moves = [], [], []
    for cid, c in new_checks.items():
        o = old_checks.get(cid)
        if o is None:
            continue
        if o["status"] != c["status"]:
            flips.append((cid, o, c))
        a, b = o.get("error", o.get("measured")), c.get("error", c.get("measured"))
        if a is not None and b is not None and abs(b - a) > args.min_move * max(abs(a), abs(b), 1e-12):
            moves.append((cid, a, b, c))
        vo = o.get("v_metric") if o.get("v_metric") is not None else vvm.check_validation_metric(o)
        vn = c.get("v_metric") if c.get("v_metric") is not None else vvm.check_validation_metric(c)
        if vo is not None and vn is not None and abs(vn - vo) >= min_v_move:
            v_moves.append((cid, vo, vn))
    print(f"checks: {len(old_checks)} -> {len(new_checks)}; added {len(new_checks.keys() - old_checks.keys())}, removed {len(old_checks.keys() - new_checks.keys())}")
    for cid, o, c in flips:
        print(f"  {o['status']:>4} -> {c['status']:<4} {cid}  ({_err(o) or _num(o.get('measured'))} -> {_err(c) or _num(c.get('measured'))})")
    if not args.flips_only:
        for cid, a, b, c in sorted(moves, key=lambda m: -abs(m[2] - m[1])):
            if c["kind"] == "rel" and "error" in c:
                print(f"  moved {cid}: {100 * a:+.1f}% -> {100 * b:+.1f}%")
            else:
                print(f"  moved {cid}: {_num(a)} -> {_num(b)}")
        for cid, vo, vn in sorted(v_moves, key=lambda m: -abs(m[2] - m[1])):
            print(f"  moved V {cid}: {vo:.3f} -> {vn:.3f} ({vn - vo:+.3f})")
    for sid in sorted({s["id"] for s in new["suites"]}):
        o = next((s for s in old["suites"] if s["id"] == sid), None)
        n = next(s for s in new["suites"] if s["id"] == sid)
        if o and o["run"]["status"] != n["run"]["status"]:
            print(f"  suite {sid}: {o['run']['status']} -> {n['run']['status']}")
        if o and not args.flips_only:
            om = o.get("validation_metrics") or vvm.suite_validation_summary(o.get("checks") or [])
            nm = n.get("validation_metrics") or vvm.suite_validation_summary(n.get("checks") or [])
            is_emp = n.get("vv") == reg.VV_VALIDATION
            vo_s = om.get("v_emp_mean") if is_emp and om.get("v_emp_mean") is not None else om.get("v_mean")
            vn_s = nm.get("v_emp_mean") if is_emp and nm.get("v_emp_mean") is not None else nm.get("v_mean")
            if vo_s is not None and vn_s is not None and abs(vn_s - vo_s) >= min_v_move:
                print(f"  suite {sid} V: {vo_s:.3f} -> {vn_s:.3f} ({vn_s - vo_s:+.3f})")
    return 0


def cmd_list(args) -> int:
    vv_filter = getattr(args, "vv", "")
    role_filter = getattr(args, "role", "")
    shown = [
        s for s in reg.SUITES
        if (not vv_filter or s.vv == vv_filter) and (not role_filter or s.test_role == role_filter)
    ]
    for s in shown:
        needs = []
        if s.no_metal_args is None:
            needs.append("Metal")
        if s.bricks:
            needs.append(f"bricks: {', '.join(s.bricks)}")
        if s.rust_suite:
            needs.append(f"lamx validate {s.rust_suite}")
        scored = "scored" if s.extract else "status only"
        vtier = reg.VAL_TIER_SHORT.get(s.val_tier, "-")
        vsplit = reg.VAL_SPLIT_SHORT.get(s.val_split, "-")
        print(
            f"{s.id:24s} {reg.VV_SHORT[s.vv]:16s} {reg.ROLE_SHORT[s.test_role]:11s} {vtier:10s} {vsplit:10s} {s.tier:5s} {scored:12s} "
            f"scripts/{s.script} {' '.join(s.args)}" + (f"   [{'; '.join(needs)}]" if needs else "")
        )
    print(f"\n{len(shown)}/{len(reg.SUITES)} suites shown; {len(reg.EXCLUDED)} runners excluded:")
    for script, why in reg.EXCLUDED.items():
        print(f"  scripts/{script}: {why}")
    return 0


def scorecard_files() -> list[str]:
    """Everything a refreshed scorecard consists of, as repo-relative paths to commit together."""
    fixed = sorted({s.result_path for s in reg.SUITES if s.result_path and os.path.isfile(_abs(s.result_path))})
    return [SCORECARD_JSON, SCORECARD_MD, RUNS_DIR, RAW_DIR, *fixed]


def cmd_files(_args) -> int:
    print("\n".join(scorecard_files()))
    return 0


def cmd_all(args) -> int:
    rc = cmd_run(args)
    return max(rc, cmd_score(args), cmd_render(args))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_run_args(p):
        p.add_argument("--only", default="", help="comma-separated suite ids (default: all)")
        p.add_argument("--tier", choices=("fast", "full"), default="full", help="`fast` keeps to suites that need no GPU")
        p.add_argument("--stale", action="store_true", help="only suites that `stale` lists: never run, skipped, or measured on different sources")
        p.add_argument("--fail-fast", action="store_true", help="stop at the first suite that fails")
        p.add_argument("--runner", choices=("python", "rust", "auto"), default="python", help="use native Rust `lamx validate` for ported suites (`rust` or `auto` when `lamx` is built)")

    add_run_args(sub.add_parser("run", help="run suites and record their results"))
    add_run_args(sub.add_parser("all", help="run, then score, then render"))
    sub.add_parser("score", help="score recorded results into validation/scorecard.json")
    sub.add_parser("render", help="render validation/SCORECARD.md")
    sub.add_parser("check", help="verify the registry, scorecard.json and SCORECARD.md are consistent")
    p = sub.add_parser("stale", help="list suites whose solver sources changed since they were run")
    p.add_argument("--strict", action="store_true", help="exit 1 if any suite is stale")
    p.add_argument("--ids", action="store_true", help="also print the stale ids as one comma-separated line, for `run --only`")
    p = sub.add_parser("diff", help="compare two scorecards")
    p.add_argument("old")
    p.add_argument("new", nargs="?", default="")
    p.add_argument("--min-move", type=float, default=0.05, help="report checks whose error moved by more than this fraction")
    p.add_argument("--min-v-move", type=float, default=0.005, help="report checks/suites whose continuous metric V moved by at least this amount")
    p.add_argument("--flips-only", action="store_true")
    p_list = sub.add_parser("list", help="list registered suites")
    p_list.add_argument("--vv", choices=reg.VV_KINDS, default="", help="filter by V&V category")
    p_list.add_argument("--role", choices=reg.ROLE_KINDS, default="", help="filter by test purpose (regression_stability, algorithm_verification, empirical_validation)")
    sub.add_parser("files", help="list the files a refreshed scorecard consists of, to stage after a run")
    sub.add_parser("rescan", help="re-read verdict lines from the logs kept under validation/results/scorecard/logs/")
    args = ap.parse_args()
    return globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    sys.exit(main())
