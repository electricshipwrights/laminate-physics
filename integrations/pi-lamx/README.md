# `pi-lamx` — Local Agent Harness for `lamx`

A Pi (`@earendil-works/pi-coding-agent`) package and setup script for running a local multimodal Qwen model (`llama.cpp` router + `Qwen3.5`) as a full run-and-iterate harness for `lamx`.

## Quickstart (local Qwen3.5 + Pi)

From a checkout of this repository (or via `curl`):

```bash
./scripts/setup_local_agent.sh
```

Or without cloning the repo (after installing `lamx`):

```bash
curl -fsSL https://raw.githubusercontent.com/electricshipwrights/laminate-physics/main/scripts/setup_local_agent.sh | bash
```

Then start chatting:

```bash
pi
```

`setup_local_agent.sh` installs `llama.cpp` and `@earendil-works/pi-coding-agent` if missing, downloads a multimodal Qwen3.5 GGUF + `mmproj` vision projector, writes `~/models/presets.ini` and `~/.local/bin/lamx-llama-server`, installs the Pi extension and skills, starts `lamx-llama-server` on `127.0.0.1:9931`, and syncs Pi's `llama.cpp` model catalog automatically.

### Model presets (`--model`)

| Preset | Model | Disk / RAM | Recommended Hardware |
|---|---|---|---|
| `iq4xs` (default) | `Qwen3.5-35B-A3B-UD-IQ4_XS` + `mmproj-F16` | ~18.4 GB | 36 GB Apple Silicon (e.g. M4 Max) — leaves headroom for `lamx` Metal runs |
| `q4km` | `Qwen3.5-35B-A3B-Q4_K_M` + `mmproj-F16` | ~22.9 GB | 48 GB+ unified memory |
| `9b` | `Qwen3.5-9B-IQ4_XS` + `mmproj-F16` | ~6.1 GB | 16–24 GB unified memory |

### Using only the Pi extension (bring your own model)

If you already use Pi with another local or cloud model:

```bash
lamx skill --install --target agents
pi install ./integrations/pi-lamx
```

Or run `./scripts/setup_local_agent.sh --pi-only`.

## Included tools & skills

- **`lamx_op_schema`** — queries `lamx schema workflow --op <op>` / `--list-ops` (~1 KB per op instead of the full 113 KB workflow schema).
- **`lamx_guide`** — loads concise per-domain `lamx guide <topic>` references on demand.
- **`lamx_workflow`** — writes `workflow.toml`, validates with `lamx run --dry-run` before running kernels, executes `lamx --json run`, compacts large arrays, and surfaces generated `.png` paths so a vision-capable model can inspect renders via `read`.
- **`lamx-local-harness` skill** — complements `laminate-physics-cli` with a geometry-first, dry-run-first, render-and-inspect iteration loop.

## Day-to-day commands

- Start the local model server after a reboot: `lamx-llama-server`
- Unload or switch models inside Pi (e.g. before a large VOF tank run): `/llama`
- Toggle reasoning effort inside Pi: `/thinking`
