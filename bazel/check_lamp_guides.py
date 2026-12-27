#!/usr/bin/env python3
"""
Checks the agent-facing guides that ship inside Lam Studio `.lamp` plugins.

Every bundle in `//:studio_lamps` is compiled from `<pkg>/<name>.lay` and must have a sibling
`<pkg>/<name>.guide.md`. `lam_corpus` copies that file into the built bundle as `guide.md`, and
Lam Studio serves it to MCP agents through `describe_solver`. The guide is the only place an agent
learns what each kernel means, which order to call them in, and what a correct call looks like, so
it has to stay in step with the source.

Static checks (default; needs no compiler, GPU or Lam Studio):
  1. Every studio bundle has a guide with `title`, `category` and `summary` front matter.
  2. The guide has every required section.
  3. Its `## Kernels` table lists exactly the kernels that the `.lay` defines.
  4. Every worked example is a well-formed list of MCP tool calls: known tools, bundles and
     kernels that exist, and no `$name` used before an earlier step saved it.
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

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_KERNEL_DEF_RE = re.compile(r"\bkernel\s+def\s+(\w+)")
_STUDIO_LAMP_RE = re.compile(r'"//([A-Za-z0-9_/]+):([A-Za-z0-9_]+)_lamp"')
_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_KERNEL_ROW_RE = re.compile(r"^\|\s*`([A-Za-z_][A-Za-z0-9_]*)`\s*\|", re.MULTILINE)
_FENCE_RE = re.compile(r"^```([^\n]*)\n(.*?)^```\s*$", re.MULTILINE | re.DOTALL)
_VAR_RE = re.compile(r"^\$([A-Za-z_][A-Za-z0-9_]*)$")


# ---------------------------------------------------------------------------
# Bundles and kernels
# ---------------------------------------------------------------------------

def studio_bundles() -> list[dict]:
    """Bundles listed in `//:studio_lamps`, each with its package, `.lay` path and guide path."""
    root_build = open(os.path.join(ROOT, "BUILD.bazel"), encoding="utf-8").read()
    bundles = []
    for pkg, name in _STUDIO_LAMP_RE.findall(root_build):
        build_path = os.path.join(ROOT, pkg, "BUILD.bazel")
        tree = ast.parse(open(build_path, encoding="utf-8").read(), filename=build_path)
        lay = None
        for node in tree.body:
            if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
                continue
            if getattr(node.value.func, "id", "") != "lam_corpus":
                continue
            kw = {}
            for k in node.value.keywords:
                try:
                    kw[k.arg] = ast.literal_eval(k.value)
                except Exception:
                    pass
            if kw.get("name") == name:
                lay = kw.get("lay")
        if not isinstance(lay, str):
            raise SystemExit(f"//{pkg}:{name}_lamp is in //:studio_lamps but {pkg}/BUILD.bazel has no lam_corpus(name = {name!r})")
        stem = lay[:-len(".lay")]
        bundles.append({
            "name": name,
            "pkg": pkg,
            "lay": os.path.join(ROOT, pkg, lay),
            "guide": os.path.join(ROOT, pkg, stem + ".guide.md"),
            "guide_rel": f"{pkg}/{stem}.guide.md",
            "data": os.path.join(ROOT, pkg, stem + ".guide.data.json"),
            "data_rel": f"{pkg}/{stem}.guide.data.json",
        })
    return bundles


def lay_kernels(lay_path: str) -> set[str]:
    src = open(lay_path, encoding="utf-8").read()
    return set(_KERNEL_DEF_RE.findall(_LINE_COMMENT_RE.sub("", _BLOCK_COMMENT_RE.sub("", src))))


# ---------------------------------------------------------------------------
# Guide parsing
# ---------------------------------------------------------------------------

def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Returns (`key: value` front matter, body). Front matter is the block between leading `---` lines."""
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end < 0:
        return {}, text
    meta = {}
    for line in text[4:end].splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, text[end + len("\n---\n"):]


def sections(body: str) -> dict[str, str]:
    """Maps each `## Heading` to the text below it, up to the next `## ` heading."""
    out = {}
    matches = list(_HEADING_RE.finditer(body))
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
        data = json.load(open(bundle["data"], encoding="utf-8"))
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
    """(bundle, kernel) for each kernel a step runs."""
    args = step.get("arguments") or {}
    if step.get("tool") in KERNEL_TOOLS:
        if "bundle" in args or "kernel" in args:
            yield args.get("bundle"), args.get("kernel")
    elif step.get("tool") == "run_batch":
        for call in args.get("calls") or []:
            if isinstance(call, dict):
                yield call.get("bundle"), call.get("kernel")


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------

def check_guide(bundle: dict, kernels_by_bundle: dict[str, set[str]]) -> tuple[list[str], list[list[dict]], dict]:
    """Returns (failures, worked examples that are fit to run, bulk data for their `@data:` references)."""
    rel = bundle["guide_rel"]
    if not os.path.isfile(bundle["guide"]):
        return [f"{rel}: missing. //:studio_lamps ships `{bundle['name']}`, so it needs a guide (see lam_hydro/hydrostatics.guide.md)"], [], {}

    text = open(bundle["guide"], encoding="utf-8").read()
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
    defined = kernels_by_bundle[bundle["name"]]
    listed = _KERNEL_ROW_RE.findall(secs.get("Kernels", ""))
    for k in sorted(defined - set(listed)):
        failures.append(f"{rel}: `## Kernels` does not list `{k}`, which {bundle['pkg']}/{os.path.basename(bundle['lay'])} defines")
    for k in sorted(set(listed) - defined):
        failures.append(f"{rel}: `## Kernels` lists `{k}`, which {bundle['pkg']}/{os.path.basename(bundle['lay'])} does not define")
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
                if b not in kernels_by_bundle:
                    failures.append(f"{at} runs bundle `{b}`, which is not in //:studio_lamps")
                    ok = False
                    continue
                short = (k or "").rsplit(".", 1)[-1]
                if short not in kernels_by_bundle[b]:
                    failures.append(f"{at} runs `{k}`, which bundle `{b}` does not define")
                    ok = False
                if b == bundle["name"]:
                    runs_own_kernel = True
            for group in ("save", "expect"):
                if not isinstance(step.get(group, {}), dict):
                    failures.append(f"{at}: `{group}` must be an object")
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
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.next_id = 0
        self.buf = b""
        self.request("initialize", {"protocolVersion": "2024-11-05", "clientInfo": {"name": "check_lamp_guides"}})

    def request(self, method: str, params: dict) -> dict:
        self.next_id += 1
        msg = {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params}
        self.proc.stdin.write(json.dumps(msg).encode() + b"\n")
        self.proc.stdin.flush()
        deadline = time.time() + self.step_timeout
        while True:
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                if not line.strip():
                    continue
                reply = json.loads(line)
                if reply.get("id") == self.next_id:
                    if "error" in reply:
                        raise StageError(f"{method}: {reply['error'].get('message')}")
                    return reply["result"]
            remaining = deadline - time.time()
            if remaining <= 0:
                raise StageError(f"{method} timed out after {self.step_timeout:.0f}s")
            ready, _, _ = select.select([self.proc.stdout], [], [], remaining)
            if ready:
                chunk = os.read(self.proc.stdout.fileno(), 1 << 16)
                if not chunk:
                    raise StageError(f"lam-stage exited (status {self.proc.poll()}) during {method}")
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
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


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
    if isinstance(want, dict) and ("approx" in want or "min" in want or "max" in want):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return f"expected a number, got {actual!r}"
        if "approx" in want:
            tol = max(want.get("abs", 0.0), abs(want["approx"]) * want.get("rel", 1e-6))
            if abs(actual - want["approx"]) > tol:
                return f"expected {want['approx']} within {tol:g}, got {actual!r}"
        if "min" in want and actual < want["min"]:
            return f"expected >= {want['min']}, got {actual!r}"
        if "max" in want and actual > want["max"]:
            return f"expected <= {want['max']}, got {actual!r}"
        return None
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
    kernels_by_bundle = {b["name"]: lay_kernels(b["lay"]) for b in bundles}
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
