#!/usr/bin/env python3
"""
Checks the agent-facing guides that ship inside Lam Studio `.lamp` plugins.

Every bundle in `//:studio_lamps` must have a guide beside its source. A bundle compiled from
`<pkg>/<name>.lay` by `lam_corpus` has `<pkg>/<name>.guide.md`, which `lam_corpus` copies into the
built bundle as `guide.md`. A plugin built another way (a rule with `bundle_name`, such as a native
Swift plugin) has `<pkg>/<bundle_name>.guide.md` and packs it itself. Lam Studio serves the guide
to MCP agents through `describe_solver`. It is the only place an agent learns what each kernel
means, which order to call them in, and what a correct call looks like, so it has to stay in step
with the source.

Static checks (default; needs no compiler, GPU or Lam Studio):
  1. Every studio bundle has a guide with `title`, `category` and `summary` front matter.
  2. The guide has every required section.
  3. Its `## Kernels` table lists exactly the kernels that the `.lay` defines. A plugin with no
     `.lay` has no list to compare with, so its table must name at least one kernel.
  4. Every worked example is a well-formed list of MCP tool calls: known tools, bundles and
     kernels that exist, no `$name` used before an earlier step saved it, and `expect` values
     that are a literal, `{"approx", "rel", "abs"}` or `{"min", "max"}`.
  5. The guide stays small enough to read in one tool result: at most 48 KB, and no inline array
     of more than 512 numbers. Bulk example data goes in a sibling `<name>.guide.data.json`
     (`{"grid": [...], ...}`) and a step refers to it as `"values": "@data:grid"`. The data file
     is not shipped in the plugin, so the guide must say how the array is built.

Execution (`--run`): also runs each worked example against a headless Lam Studio
(`lam-stage mcp --headless`) with the built plugins loaded, and checks its `expect` values:

    bazel build //:studio_lamps
    python3 bazel/check_lamp_guides.py --run --lam-stage /path/to/lam-stage --plugins bazel-bin [bundle ...]

Guide format, by example: `lam_hydro/hydrostatics.guide.md`.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import select
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FRONT_MATTER_KEYS = ("title", "category", "summary")
SUMMARY_MAX_CHARS = 240
REQUIRED_SECTIONS = ("Conventions", "Kernels", "Pipeline", "Worked example", "Viewing results", "Pitfalls")
EXAMPLE_FENCE = "json lamp-example"
# A guide is returned whole by `describe_solver`, next to the kernel signatures. Keep it readable in one result.
GUIDE_MAX_BYTES = 48 * 1024
INLINE_ARRAY_MAX = 512
DATA_PREFIX = "@data:"

# Tools a worked example may call. Examples compute; they do not open windows or write files.
EXAMPLE_TOOLS = {
    "alloc_buffer", "write_buffer", "read_buffer", "buffer_stats", "dispose_buffer", "list_buffers",
    "run_kernel", "run_batch", "run_grad", "destroy_tape", "step_optimizer", "reset_optimizer",
    "describe_solver",
}
KERNEL_TOOLS = {"run_kernel", "run_grad"}
STEP_KEYS = {"tool", "arguments", "save", "expect", "note"}
EXPECT_KEYS = {"approx", "rel", "abs", "min", "max"}

# One pass over a `.lay`: a string literal or a comment, whichever starts first, so that `/*` inside a
# line comment (or `//` inside a string) cannot hide the kernels that follow it.
_LAY_NOISE_RE = re.compile(r'"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/', re.DOTALL)
_KERNEL_DEF_RE = re.compile(r"\bkernel\s+def\s+(\w+)")
_LABEL_RE = re.compile(r"^//([A-Za-z0-9_/]+):([A-Za-z0-9_]+)$")
_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_KERNEL_ROW_RE = re.compile(r"^\|\s*`([A-Za-z_][A-Za-z0-9_]*)`\s*\|", re.MULTILINE)
_FENCE_RE = re.compile(r"^```([^\n]*)\n(.*?)^```\s*$", re.MULTILINE | re.DOTALL)
_VAR_RE = re.compile(r"^\$([A-Za-z_][A-Za-z0-9_]*)$")


# ---------------------------------------------------------------------------
# Bundles and kernels
# ---------------------------------------------------------------------------

def read_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def build_calls(build_path: str):
    """(rule name, literal keyword arguments) of each top-level call in a BUILD file."""
    tree = ast.parse(read_text(build_path), filename=build_path)
    for node in tree.body:
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
            continue
        kw = {}
        for k in node.value.keywords:
            try:
                kw[k.arg] = ast.literal_eval(k.value)
            except Exception:
                pass  # not a literal (a glob, a select); nothing here needs it
        yield getattr(node.value.func, "id", ""), kw


def studio_bundles() -> list[dict]:
    """Bundles listed in `//:studio_lamps`, each with its package, guide path and `.lay` path (None if it has none)."""
    labels = next(
        (kw.get("srcs") for rule, kw in build_calls(os.path.join(ROOT, "BUILD.bazel"))
         if rule == "filegroup" and kw.get("name") == "studio_lamps"),
        None,
    )
    if not isinstance(labels, list):
        raise SystemExit('BUILD.bazel: filegroup(name = "studio_lamps") must list its srcs as plain string labels')
    bundles = []
    for label in labels:
        m = _LABEL_RE.match(label) if isinstance(label, str) else None
        if not m or not m.group(2).endswith("_lamp"):
            raise SystemExit(f"BUILD.bazel: //:studio_lamps entry {label!r} is not a `//pkg:name_lamp` label")
        pkg, target = m.groups()
        build_path = os.path.join(ROOT, pkg, "BUILD.bazel")
        if not os.path.isfile(build_path):
            raise SystemExit(
                f"{pkg}/BUILD.bazel is not readable. Under Bazel, add //{pkg}:build_sync_srcs "
                f"(with the package's *.guide.md files) to the data of //bazel:lamp_guides_test"
            )
        name = stem = lay = None
        for rule, kw in build_calls(build_path):
            if rule == "lam_corpus" and kw.get("name") == target[:-len("_lamp")] and isinstance(kw.get("lay"), str):
                # lam_corpus(name = "x", lay = "x.lay") defines //pkg:x_lamp, compiled from the .lay.
                lay = kw["lay"][1:] if kw["lay"].startswith(":") else kw["lay"]
                name, stem = kw["name"], lay[:-len(".lay")]
            elif rule != "lam_corpus" and kw.get("name") == target and isinstance(kw.get("bundle_name"), str):
                # A plugin built another way, such as swift_lamp: no .lay, and the guide is named after the bundle.
                name = stem = kw["bundle_name"]
        if name is None:
            raise SystemExit(
                f"//{pkg}:{target} is in //:studio_lamps but {pkg}/BUILD.bazel has neither "
                f"lam_corpus(name = {target[:-len('_lamp')]!r}, lay = ...) nor a rule named {target!r} with bundle_name"
            )
        bundles.append({
            "name": name,
            "pkg": pkg,
            "lay": os.path.join(ROOT, pkg, lay) if lay else None,
            "lay_rel": f"{pkg}/{lay}" if lay else None,
            "guide": os.path.join(ROOT, pkg, stem + ".guide.md"),
            "guide_rel": f"{pkg}/{stem}.guide.md",
            "data": os.path.join(ROOT, pkg, stem + ".guide.data.json"),
            "data_rel": f"{pkg}/{stem}.guide.data.json",
        })
    return bundles


def lay_kernels(lay_path: str) -> set[str]:
    return set(_KERNEL_DEF_RE.findall(_LAY_NOISE_RE.sub(" ", read_text(lay_path))))


def bundle_kernels(bundle: dict) -> set[str]:
    """The kernels a bundle defines: from its `.lay`, or for a plugin without one, from its guide's own table."""
    if bundle["lay"]:
        return lay_kernels(bundle["lay"])
    if not os.path.isfile(bundle["guide"]):
        return set()
    _, body = parse_front_matter(read_text(bundle["guide"]))
    return set(_KERNEL_ROW_RE.findall(sections(body).get("Kernels", "")))


# ---------------------------------------------------------------------------
# Guide parsing
# ---------------------------------------------------------------------------

def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Returns (`key: value` front matter, body), read the way Lam Studio's StagePluginGuide reads it:
    keys in lower case, outer quotes removed, CRLF and a leading byte-order mark ignored."""
    text = text.replace("\r\n", "\n").lstrip("\ufeff")
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 3)
    if end < 0:
        return {}, text
    meta = {}
    for line in text[4:end].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                quote, value = value[0], value[1:-1]
                if quote == '"':
                    value = value.replace('\\"', '"').replace("\\\\", "\\")
            meta[key.strip().lower()] = value.strip()
    return meta, text[end + len("\n---\n"):]


def sections(body: str) -> dict[str, str]:
    """Maps each `## Heading` to the text below it, up to the next `## ` heading. Fenced code is not scanned."""
    fenced = [(m.start(), m.end()) for m in _FENCE_RE.finditer(body)]
    matches = [m for m in _HEADING_RE.finditer(body) if not any(a <= m.start() < b for a, b in fenced)]
    out = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        out[m.group(1)] = body[m.end():end]
    return out


def examples(body: str) -> list[tuple[int, str]]:
    """Worked examples as (line number, JSON source) for every ```json lamp-example fence."""
    out = []
    for m in _FENCE_RE.finditer(body):
        if m.group(1).strip() == EXAMPLE_FENCE:
            out.append((body.count("\n", 0, m.start()) + 1, m.group(2)))
    return out


def walk_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from walk_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk_strings(v)


def number_arrays(value):
    """Lengths of the arrays of plain numbers anywhere inside a step's arguments."""
    if isinstance(value, list):
        if value and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            yield len(value)
        else:
            for v in value:
                yield from number_arrays(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from number_arrays(v)


def load_data(bundle: dict) -> tuple[dict, list[str]]:
    """Bulk example data from `<name>.guide.data.json`: a JSON object of named number arrays."""
    if not os.path.isfile(bundle["data"]):
        return {}, []
    rel = bundle["data_rel"]
    try:
        data = json.loads(read_text(bundle["data"]))
    except json.JSONDecodeError as e:
        return {}, [f"{rel}: not valid JSON ({e})"]
    if not isinstance(data, dict):
        return {}, [f"{rel}: must be a JSON object of named arrays"]
    failures = []
    for name, values in data.items():
        if not isinstance(values, list) or list(number_arrays(values)) != [len(values)]:
            failures.append(f"{rel}: `{name}` must be a non-empty flat array of numbers")
    return data, failures


def kernel_calls(step: dict):
    """(bundle, kernel) for each kernel a step runs. Only a backward `run_grad`, which replays a tape, may name neither."""
    args = step.get("arguments") or {}
    tool = step.get("tool")
    if tool in KERNEL_TOOLS:
        replay = tool == "run_grad" and args.get("mode") == "bwd" and "bundle" not in args and "kernel" not in args
        if not replay:
            yield args.get("bundle"), args.get("kernel")
    elif tool == "run_batch":
        for call in args.get("calls") or []:
            if isinstance(call, dict):
                yield call.get("bundle"), call.get("kernel")


def expectation_shape_problem(want) -> str | None:
    """Catches a mistyped numeric expectation; any other value is a literal to compare for equality."""
    if not isinstance(want, dict) or not (set(want) & EXPECT_KEYS):
        return None
    unknown = set(want) - EXPECT_KEYS
    if unknown:
        return f"unknown key(s) {sorted(unknown)}; allowed: {sorted(EXPECT_KEYS)}"
    if ("rel" in want or "abs" in want) and "approx" not in want:
        return "`rel` and `abs` only apply with `approx`"
    for key, value in want.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return f"`{key}` must be a finite number"
    return None


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------

def check_guide(bundle: dict, kernels_by_bundle: dict[str, set[str]]) -> tuple[list[str], list[list[dict]], dict]:
    """Returns (failures, worked examples that are fit to run, bulk data for their `@data:` references)."""
    rel = bundle["guide_rel"]
    if not os.path.isfile(bundle["guide"]):
        return [f"{rel}: missing. //:studio_lamps ships `{bundle['name']}`, so it needs a guide (see lam_hydro/hydrostatics.guide.md)"], [], {}

    text = read_text(bundle["guide"])
    data, failures = load_data(bundle)
    size = len(text.encode("utf-8"))
    if size > GUIDE_MAX_BYTES:
        failures.append(
            f"{rel}: {size} bytes; keep a guide under {GUIDE_MAX_BYTES} so `describe_solver` can return it whole "
            f"(move bulk example data to {os.path.basename(bundle['data'])}, cut what the agent does not need)"
        )
    meta, body = parse_front_matter(text)
    for key in FRONT_MATTER_KEYS:
        if not meta.get(key):
            failures.append(f"{rel}: front matter is missing `{key}:`")
    if len(meta.get("summary", "")) > SUMMARY_MAX_CHARS:
        failures.append(f"{rel}: `summary:` is {len(meta['summary'])} chars; keep it to one sentence under {SUMMARY_MAX_CHARS}")

    secs = sections(body)
    for name in REQUIRED_SECTIONS:
        if name not in secs:
            failures.append(f"{rel}: missing section `## {name}`")

    # The kernel table must match the source exactly, so a new or renamed kernel cannot ship undocumented.
    listed = _KERNEL_ROW_RE.findall(secs.get("Kernels", ""))
    if bundle["lay"]:
        defined = kernels_by_bundle[bundle["name"]]
        for k in sorted(defined - set(listed)):
            failures.append(f"{rel}: `## Kernels` does not list `{k}`, which {bundle['lay_rel']} defines")
        for k in sorted(set(listed) - defined):
            failures.append(f"{rel}: `## Kernels` lists `{k}`, which {bundle['lay_rel']} does not define")
    elif not listed:
        failures.append(f"{rel}: `## Kernels` names no kernel (each table row starts with the kernel name in backticks)")
    for k in sorted({k for k in listed if listed.count(k) > 1}):
        failures.append(f"{rel}: `## Kernels` lists `{k}` more than once")

    parsed_examples: list[list[dict]] = []
    all_used_data: set[str] = set()
    found = examples(body)
    if not found:
        failures.append(f"{rel}: no worked example (a ```{EXAMPLE_FENCE} block under `## Worked example`)")
    runs_own_kernel = False
    for line, src in found:
        where = f"{rel}:{line}"
        try:
            steps = json.loads(src)
        except json.JSONDecodeError as e:
            failures.append(f"{where}: worked example is not valid JSON ({e})")
            continue
        if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps) or not steps:
            failures.append(f"{where}: worked example must be a non-empty JSON array of steps")
            continue
        saved: set[str] = set()
        ok = True
        used_data: set[str] = set()
        for i, step in enumerate(steps):
            at = f"{where}: step {i + 1}"
            unknown = set(step) - STEP_KEYS
            if unknown:
                failures.append(f"{at} has unknown key(s) {sorted(unknown)}; allowed: {sorted(STEP_KEYS)}")
                ok = False
            tool = step.get("tool")
            if tool not in EXAMPLE_TOOLS:
                failures.append(f"{at} calls `{tool}`; worked examples may only call {sorted(EXAMPLE_TOOLS)}")
                ok = False
            if not isinstance(step.get("arguments", {}), dict):
                failures.append(f"{at}: `arguments` must be an object")
                ok = False
                continue
            for s in walk_strings(step.get("arguments", {})):
                m = _VAR_RE.match(s)
                if m and m.group(1) not in saved:
                    failures.append(f"{at} uses `{s}` before any earlier step saved it")
                    ok = False
                if s.startswith(DATA_PREFIX):
                    name = s[len(DATA_PREFIX):]
                    used_data.add(name)
                    if name not in data:
                        failures.append(f"{at} uses `{s}`, but {bundle['data_rel']} has no `{name}`")
                        ok = False
            for n in number_arrays(step.get("arguments", {})):
                if n > INLINE_ARRAY_MAX:
                    failures.append(
                        f"{at} writes {n} numbers inline; put arrays over {INLINE_ARRAY_MAX} values in "
                        f"{bundle['data_rel']} and refer to them as \"{DATA_PREFIX}<name>\""
                    )
                    ok = False
            for b, k in kernel_calls(step):
                if not isinstance(b, str) or not isinstance(k, str):
                    failures.append(f"{at}: a kernel call needs both `bundle` and `kernel`")
                    ok = False
                    continue
                if b not in kernels_by_bundle:
                    failures.append(f"{at} runs bundle `{b}`, which is not in //:studio_lamps")
                    ok = False
                    continue
                short = k.rsplit(".", 1)[-1]
                if short not in kernels_by_bundle[b]:
                    failures.append(f"{at} runs `{k}`, which bundle `{b}` does not define")
                    ok = False
                if b == bundle["name"]:
                    runs_own_kernel = True
            for group in ("save", "expect"):
                if not isinstance(step.get(group, {}), dict):
                    failures.append(f"{at}: `{group}` must be an object")
                    ok = False
            if isinstance(step.get("expect"), dict):
                for path, want in step["expect"].items():
                    problem = expectation_shape_problem(want)
                    if problem:
                        failures.append(f"{at}: expect `{path}`: {problem}")
                        ok = False
            saved.update((step.get("save") or {}).keys())
        all_used_data |= used_data
        if ok:
            parsed_examples.append(steps)
    if found and not runs_own_kernel:
        failures.append(f"{rel}: no worked example runs a kernel of `{bundle['name']}`")
    for name in sorted(set(data) - all_used_data):
        failures.append(f"{bundle['data_rel']}: `{name}` is not used by any worked example in {rel}")
    return failures, parsed_examples, data


# ---------------------------------------------------------------------------
# Execution against headless Lam Studio
# ---------------------------------------------------------------------------

class StageError(Exception):
    pass


class HeadlessStage:
    """`lam-stage mcp --headless` driven over newline-delimited JSON-RPC on stdio."""

    def __init__(self, lam_stage: str, plugin_dirs: list[str], allow_root: str, step_timeout: float):
        argv = [lam_stage, "mcp", "--headless", "--allow-root", allow_root]
        for d in plugin_dirs:
            argv += ["--plugin", d]
        self.step_timeout = step_timeout
        self.next_id = 0
        self.buf = b""
        # stderr goes to a file, so start-up and plugin-load errors can be quoted when a call fails.
        fd, self.stderr_path = tempfile.mkstemp(prefix="lam_stage_stderr_")
        try:
            self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=fd)
        except OSError as e:
            os.close(fd)
            os.unlink(self.stderr_path)
            raise StageError(f"cannot start {lam_stage}: {e}")
        os.close(fd)
        try:
            self.request("initialize", {"protocolVersion": "2024-11-05", "clientInfo": {"name": "check_lamp_guides"}})
            self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except StageError:
            self.close()
            raise

    def diagnostics(self) -> str:
        """The end of what lam-stage wrote to stderr, as a suffix for an error message."""
        try:
            with open(self.stderr_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - 1500))
                tail = f.read().decode("utf-8", "replace").strip()
        except OSError:
            return ""
        return f" (lam-stage stderr: {tail})" if tail else ""

    def send(self, msg: dict):
        try:
            self.proc.stdin.write(json.dumps(msg).encode() + b"\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as e:
            raise StageError(f"lam-stage is not reading (status {self.proc.poll()}): {e}{self.diagnostics()}")

    def request(self, method: str, params: dict) -> dict:
        self.next_id += 1
        self.send({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params})
        deadline = time.time() + self.step_timeout
        while True:
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    reply = json.loads(line)
                except ValueError:
                    raise StageError(f"lam-stage wrote a line that is not JSON during {method}: {line[:200]!r}")
                if isinstance(reply, dict) and reply.get("id") == self.next_id:
                    if "error" in reply:
                        raise StageError(f"{method}: {reply['error'].get('message')}")
                    return reply["result"]
            remaining = deadline - time.time()
            if remaining <= 0:
                raise StageError(f"{method} timed out after {self.step_timeout:.0f}s{self.diagnostics()}")
            ready, _, _ = select.select([self.proc.stdout], [], [], remaining)
            if ready:
                chunk = os.read(self.proc.stdout.fileno(), 1 << 16)
                if not chunk:
                    raise StageError(f"lam-stage exited (status {self.proc.poll()}) during {method}{self.diagnostics()}")
                self.buf += chunk

    def call(self, tool: str, arguments: dict):
        result = self.request("tools/call", {"name": tool, "arguments": arguments})
        text = next((c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"), "")
        if result.get("isError"):
            raise StageError(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    def close(self):
        """Stops lam-stage and reaps it; safe to call more than once."""
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        try:
            self.proc.stdout.close()
        except OSError:
            pass
        try:
            os.unlink(self.stderr_path)
        except OSError:
            pass


def substitute(value, env: dict, data: dict | None = None):
    """Replaces `"$name"` by the value an earlier step saved and `"@data:name"` by that bulk array."""
    if isinstance(value, str):
        if data is not None and value.startswith(DATA_PREFIX):
            return data[value[len(DATA_PREFIX):]]
        m = _VAR_RE.match(value)
        return env[m.group(1)] if m else value
    if isinstance(value, dict):
        return {k: substitute(v, env, data) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute(v, env, data) for v in value]
    return value


def lookup(result, path: str):
    """Follows a dotted path (`outputs.drag`, `values.0`) into a tool result."""
    cur = result
    for part in path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            cur = cur[part]
        else:
            raise KeyError(path)
    return cur


def expectation_failure(actual, want) -> str | None:
    """`want` is a literal, or {"approx": x, "rel": r, "abs": a}, or {"min": lo, "max": hi}."""
    if isinstance(want, dict) and (set(want) & EXPECT_KEYS):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return f"expected a number, got {actual!r}"
        if not math.isfinite(actual):
            # Every comparison with NaN is false, so it would pass each test below.
            return f"expected a finite number, got {actual!r}"
        if "approx" in want:
            tol = max(want.get("abs", 0.0), abs(want["approx"]) * want.get("rel", 1e-6))
            if abs(actual - want["approx"]) > tol:
                return f"expected {want['approx']} within {tol:g}, got {actual!r}"
        if "min" in want and actual < want["min"]:
            return f"expected >= {want['min']}, got {actual!r}"
        if "max" in want and actual > want["max"]:
            return f"expected <= {want['max']}, got {actual!r}"
        return None
    if isinstance(actual, bool) != isinstance(want, bool):
        return f"expected {want!r}, got {actual!r}"  # in Python False == 0 and True == 1
    return None if actual == want else f"expected {want!r}, got {actual!r}"


def find_plugin_dirs(plugins_root: str) -> dict[str, str]:
    """Maps bundle name to its built `<name>.lamp` directory, preferring one that contains `guide.md`."""
    found: dict[str, str] = {}
    for dirpath, dirnames, _ in os.walk(plugins_root, followlinks=True):
        for d in list(dirnames):
            if d.endswith(".lamp"):
                dirnames.remove(d)
                full = os.path.join(dirpath, d)
                name = d[:-len(".lamp")]
                has_guide = os.path.isfile(os.path.join(full, "guide.md"))
                if name not in found or (has_guide and not os.path.isfile(os.path.join(found[name], "guide.md"))):
                    found[name] = full
    return found


def run_example(
    steps: list[dict], lam_stage: str, plugin_dirs: dict[str, str], step_timeout: float, data: dict | None = None
) -> list[str]:
    needed = sorted({b for step in steps for b, _ in kernel_calls(step) if b})
    missing = [b for b in needed if b not in plugin_dirs]
    if missing:
        return [f"built plugin(s) not found under --plugins: {', '.join(missing)} (run `bazel build //:studio_lamps`)"]
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="lamp_guide_") as tmp:
        stage = None
        at = "starting lam-stage"
        try:
            stage = HeadlessStage(lam_stage, [plugin_dirs[b] for b in needed], tmp, step_timeout)
            env: dict = {}
            for i, step in enumerate(steps):
                at = f"step {i + 1} ({step['tool']})"
                result = stage.call(step["tool"], substitute(step.get("arguments", {}), env, data))
                for name, path in (step.get("save") or {}).items():
                    try:
                        env[name] = lookup(result, path)
                    except (KeyError, IndexError, ValueError):
                        return failures + [f"{at}: cannot save `{name}`: result has no `{path}` (result: {json.dumps(result)[:300]})"]
                for path, want in (step.get("expect") or {}).items():
                    try:
                        problem = expectation_failure(lookup(result, path), want)
                    except (KeyError, IndexError, ValueError):
                        problem = f"result has no such value (result: {json.dumps(result)[:300]})"
                    if problem:
                        failures.append(f"{at}: `{path}`: {problem}")
        except StageError as e:
            failures.append(f"{at}: {e}")
        finally:
            if stage is not None:
                stage.close()
    return failures


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundles", nargs="*", help="bundle names to check (default: every bundle in //:studio_lamps)")
    ap.add_argument("--run", action="store_true", help="also execute the worked examples in headless Lam Studio")
    ap.add_argument("--lam-stage", default=os.environ.get("LAM_STAGE_BIN", "lam-stage"), help="lam-stage binary (default: $LAM_STAGE_BIN or lam-stage on PATH)")
    ap.add_argument("--plugins", default=os.path.join(ROOT, "bazel-bin"), help="directory searched recursively for built <bundle>.lamp directories (default: bazel-bin)")
    ap.add_argument("--step-timeout", type=float, default=900.0, help="seconds allowed per tool call; the first call into a large bundle compiles its Metal shaders (default: 900)")
    args = ap.parse_args()

    bundles = studio_bundles()
    known = {b["name"] for b in bundles}
    unknown = sorted(set(args.bundles) - known)
    if unknown:
        print(f"Not in //:studio_lamps: {', '.join(unknown)}", file=sys.stderr)
        return 2
    kernels_by_bundle = {b["name"]: bundle_kernels(b) for b in bundles}
    selected = [b for b in bundles if not args.bundles or b["name"] in args.bundles]

    failures: list[str] = []
    runnable: list[tuple[dict, list[list[dict]], dict]] = []
    for b in selected:
        f, parsed, data = check_guide(b, kernels_by_bundle)
        failures += f
        if not f:
            runnable.append((b, parsed, data))

    ran = 0
    if args.run and runnable:
        plugin_dirs = find_plugin_dirs(args.plugins)
        for b, parsed, data in runnable:
            for n, steps in enumerate(parsed, 1):
                t0 = time.time()
                problems = run_example(steps, args.lam_stage, plugin_dirs, args.step_timeout, data)
                ran += 1
                label = f"{b['guide_rel']} example {n}"
                print(f"  {'FAIL' if problems else 'ok  '} {label} ({time.time() - t0:.1f}s)", flush=True)
                failures += [f"{label}: {p}" for p in problems]

    if failures:
        print(f"FAILED .lamp guide check ({len(failures)} issue(s)):", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    total_kernels = sum(len(kernels_by_bundle[b["name"]]) for b in selected)
    ran_note = f"; ran {ran} worked example(s) in headless Lam Studio" if args.run else ""
    print(f"PASS: {len(selected)} .lamp guide(s) document all {total_kernels} kernel(s) with well-formed worked examples{ran_note}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
