# Building and Testing with Bazel

Laminate Physics includes a Bazel 8 (Bzlmod) build and test graph designed to eliminate redundant recompilation and share build and test artifacts across multiple `git worktree` checkouts.

## Prerequisites

- **Bazelisk** (`brew install bazelisk` on macOS) — automatically fetches the pinned Bazel version in [`.bazelversion`](../.bazelversion).
- **Go 1.23+** — only needed once per pinned Laminate compiler commit in [`laminate.toml`](../laminate.toml) (unless overriding with `--repo_env=LAM_BIN=...`).
- **Clang** and **Python 3** with `numpy` (`pip install -r requirements.txt`).
- **Apple Xcode / Command Line Tools** (macOS only) for live Metal GPU tests (`--config=metal`).

## How Cross-Worktree Caching Works

[`.bazelrc`](../.bazelrc) configures three shared caches under `~/.cache/laminate-physics-bazel/`:

1. **`--disk_cache=~/.cache/laminate-physics-bazel/disk-cache`** — content-addressed cache of all build outputs (`lam_swift_compile`, prebuilt `lam_kernel` / `lam_pipeline` binaries) and test verdicts (`vm`, `c99`, `metal`, `grad`, `swift`, focused tests, validations).
2. **`--repository_cache=~/.cache/laminate-physics-bazel/repo-cache`** — shared download cache for external repositories and the SHA-256–pinned Laminate compiler source tarball (pinned in [`laminate.toml`](../laminate.toml)).
3. **`lam-bin/`** — compiled pinned `lam` CLI binary keyed by `<os>-<arch>-<commit>` so new worktrees skip `go build`.

Each git worktree keeps its own Bazel output base (so concurrent worktrees never contend on Bazel server locks), while hitting the shared disk cache for every unmodified package.

### Host Toolchain Fingerprinting

`@lam_host_toolchain//:fingerprint.txt` records the host OS / macOS SDK version, `clang --version`, `python3` version, and `numpy` version (watching the system version plist, SDK plist, `clang`, `python3`, and `numpy` files) and is wired as an input to every C99, Metal, and Python build/test action. Upgrading Xcode, macOS, `clang`, `python3`, or `numpy` automatically invalidates affected disk-cache entries without requiring a manual cache wipe.

`.bazelrc` pins `PATH`, so an activated venv or conda environment is ignored. To choose the interpreter, set `PYTHON_BIN` (it needs `numpy` installed):

```bash
PYTHON_BIN="$(command -v python3)" bazel test --config=fast //...
```

Keep it set for every command in that shell; changing it reruns the affected actions.

### Fine-Grained Dependency Graph

Every module in `stdlib/` and `lam_*/` is declared as a `lam_library` mirroring its exact `import` statements. Editing e.g. `stdlib/vof.lam` only invalidates `lam_vof`, `lam_interfoam`, `lam_seakeeping`, and `stdlib/tests` — leaving `lam_cad`, `lam_hydro`, `lam_hullwave`, `lam_les`, `lam_sdf_brick`, and `lam_sdf_foil` cached. (Archived solvers `lam_urans`, `lam_wave_ib`, `lam_rankine`, `lam_kochin`, `lam_ad`, and `lam_froude` — plus `stdlib/panels.{lam,lay}` — live under `archive/` and are excluded via `.bazelignore`.)

Three fast repo-audit targets run under `--config=fast` / `--config=regression`:
- `//bazel:build_graph_sync_test` — verifies that `BUILD.bazel` dependencies, `lam_corpus` registrations, `has_grad` flags, and `scripts/test_*.py` targets never drift out of sync with the repository.
- `//bazel:lamp_guides_test` — verifies that every bundle in `//:studio_lamps` ships a matching `<name>.guide.md` aligned with its `.lay` corpus.
- `//bazel:verification_coverage_test` — audits the code-verification SQE coverage matrix and verification benchmark specs across corpora and crates.

## Common Commands

```bash
# Fast regression-stability gate (VM checks + fast focused tests + build-graph/guide/coverage audits; no GPU)
bazel test --config=fast //...
bazel test --config=regression //...    # equivalent regression-stability CI tier (`fast,-slow,-metal`)

# All 27 active lam_corpus targets (26 runnable + 1 compile-only sdf_raymarch): VM checks
bazel test --config=vm //...

# All 27 active lam_corpus targets: primal VM + C99 tests (excludes Metal)
bazel test --config=primal //...

# C99 parity + C99 suites: *_c_test (`backend="both"` VM/C99 parity on the 26 runnable corpora,
# compile-only C99 on sdf_raymarch) + *_c_emu_test + C99-tagged focused & validation suites
bazel test --config=c99 //...

# All 27 active lam_corpus targets: Swift 6 Metal bindings codegen
bazel test --config=swift //...

# Exhaustive @grad central-FD + VJP parity (excludes slow seakeeping grad & revolve)
bazel test --config=grad //...

# Rust workspace crate tests & CPU e2e workflows (`rules_rust`, excludes Metal GPU tests)
bazel test -c opt --config=rust //...

# Live Apple Silicon Metal GPU checks (macOS only; includes Metal corpus, crate & `test_cad_import_lamp` tests)
bazel test --config=metal //...

# Focused Python tests (`scripts/test_*.py`; excludes slow `test_seakeeping_revolve_f32` and macOS-only `test_cad_import_lamp`)
bazel test --config=focused //...

# Validation suites in `scripts/BUILD.bazel` (M1 hydro, H105 SDF oracle, reference bricks,
# HullWave @grad / VLM / VLM @grad / Wadlin EFD, and CAD foiling co-design STEP)
bazel test --config=validation //...

# Fixture generator reproducibility (`scripts/check_fixtures.py`)
bazel test --config=fixtures //...

# Everything GitHub Actions CI runs (excludes macOS-only Metal, `//scripts:test_cad_import_lamp`,
# and local-only `hullwave_grad_td_grad_test`)
bazel test --config=ci //...

# Fast CI subset
bazel test --config=ci-fast //...

# Single package (only tests affected targets in that solver)
bazel test //lam_hydro/...
bazel test //lam_hydro:hydrostatics_c_test //scripts:test_hydro_p1_9
```

## Rust Workspace (`lamx`) & Lam Studio `.lamp` Plugins

Every `lam_corpus(...)` rule automatically declares a `:<name>_rust` (`rust_library`) target compiled hermetically via `rules_rust` (`rustc 1.91.0`, edition 2024) against `//bazel:lam_rt`. All Rust crates under `crates/` (including the standalone `lamx` CLI and native validation runners) build and test through Bazel with full cross-worktree disk caching:

```bash
# Build or run the unified Rust CLI (`//crates/lamx:lamx`)
bazel build -c opt //:lamx
bazel run -c opt //:lamx -- doctor --strict

# Install standalone `lamx` + relocatable validation data to ~/.local/bin/lamx
bazel run -c opt //:install_lamx -- --install-skill agents

# Build a deterministic relocatable distribution tarball (bin/lamx + share/lamx/)
bazel build -c opt //:lamx_dist

# Run all Rust unit & CPU e2e tests (use `--config=metal` on macOS for Metal GPU crate tests)
bazel test -c opt --config=rust //...

# Build all 25 Lam Studio `.lamp` plugins (macOS only, `manual`)
bazel build //:studio_lamps
bazel test //bazel:lamp_guides_test
```

## Prebuilt Kernels, Pipelines, and Interactive Runs

Kernels and multi-stage pipelines declared with `lam_kernel` / `lam_pipeline` compile in parallel as Bazel build actions and are cached across worktrees. Metal binaries embed their MSL source directly (no hardcoded build paths), making them fully relocatable across the disk cache.

Python tests and runnable targets declared with `lam_py_test` / `lam_py_binary` automatically receive `LAM_PREBUILT_MANIFEST`, which [`scripts/lam_sim.py`](../scripts/lam_sim.py) uses to stage prebuilt binaries instead of invoking `lam compile` + `clang` at runtime:

```bash
# Build prebuilt kernels or Swift 6 bindings directly
bazel build //lam_hydro:hydrostatics_swift
bazel build //lam_hydro:hydro_mesh_eq_2dof_f64

# Run M1 validation interactively using cached prebuilt kernels
bazel run //scripts:run_validation -- --backend c --only hydro
```

## Developing Against a Local `lam` Compiler

To test against an uncommitted local build of `electricshipwrights/laminate`, pass `--repo_env=LAM_BIN`:

```bash
bazel test --repo_env=LAM_BIN=/path/to/laminate/lam //lam_hydro/...
```

Because Bazel hashes the `lam` binary content as an action input, cache entries stay strictly segregated between the pinned compiler and your local build.

## Customizing Local Settings & BuildBuddy Remote Cache

Create an untracked `.bazelrc.user` in the workspace root (automatically loaded via `try-import`) to customize cache paths, job concurrency, or enable [BuildBuddy](https://www.buildbuddy.io/) remote caching and Build Event Service (BES) alongside your local disk cache:

```ini
# Optional: enable BuildBuddy remote cache & BES UI
build --config=buildbuddy
build:buildbuddy --remote_header=x-buildbuddy-api-key=<YOUR_BUILDBUDDY_API_KEY>
build:buildbuddy --bes_header=x-buildbuddy-api-key=<YOUR_BUILDBUDDY_API_KEY>

# Optional: custom local disk cache or concurrency
# common --disk_cache=/Volumes/FastSSD/bazel-cache
# build --jobs=12
```

In GitHub Actions CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)), setting the `BUILDBUDDY_API_KEY` repository secret automatically enables `--config=buildbuddy` (with `--remote_download_outputs=toplevel` to avoid downloading intermediate build trees on cache hits) across all CI jobs while falling back to `actions/cache` + `--disk_cache` on forks or when the secret is unset.

CI runs on `main` and same-repo (non-fork) PRs upload results so the first PR warms the remote cache for subsequent rebases and merges (`main` runs are never cancelled on concurrent merges); fork PRs and local builds remain read-only by default. To enforce stricter isolation on untrusted branches, use a read-only BuildBuddy key. Metal test results are never shared remotely, because the cache key doesn't identify the GPU.
