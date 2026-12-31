#!/usr/bin/env bash
set -euo pipefail

# One-command setup for a local multimodal Qwen3.5 + Pi coding agent harness for `lamx`.
#
# Installs/verifies:
#   - `lamx` skill (`lamx skill --install --target agents`)
#   - `llama.cpp` (`llama-server` router) and `@earendil-works/pi-coding-agent` (`pi`)
#   - Qwen3.5 GGUF + `mmproj-F16.gguf` vision projector (resumable download)
#   - `~/models/presets.ini` and `~/.local/bin/lamx-llama-server`
#   - Pi extension (`~/.pi/agent/extensions/lamx.ts`) & skill (`~/.pi/agent/skills/lamx-local-harness/SKILL.md`)
#   - Safe JSON merge into `~/.pi/agent/auth.json` and `~/.pi/agent/settings.json`
#   - Starts `lamx-llama-server` on 127.0.0.1:<port> and syncs Pi's `llama.cpp` catalog
#
# Examples:
#   ./scripts/setup_local_agent.sh
#   ./scripts/setup_local_agent.sh --model q4km
#   ./scripts/setup_local_agent.sh --model 9b --ctx-size 32768
#   ./scripts/setup_local_agent.sh --pi-only

MODEL_PRESET="iq4xs"
MODELS_DIR="${LAMX_MODELS_DIR:-$HOME/models}"
PORT="${LAMX_LLAMA_PORT:-9931}"
HOST="${LAMX_LLAMA_HOST:-127.0.0.1}"
CTX_SIZE="${LAMX_LLAMA_CTX:-32768}"
SLEEP_IDLE_SECONDS="${LAMX_LLAMA_SLEEP_IDLE:-600}"
PREFIX="${LAMX_PREFIX:-$HOME/.local}"
RAW_BASE="${LAMX_AGENT_RAW_BASE:-https://raw.githubusercontent.com/electricshipwrights/laminate-physics/main}"
PI_ONLY=0
SKIP_DOWNLOAD=0
SKIP_START=0
NO_DEFAULT=0

usage() {
    cat <<'EOF'
Usage: setup_local_agent.sh [options]

Set up Pi (`@earendil-works/pi-coding-agent`) + `llama-server` + multimodal Qwen3.5
as a local run-and-iterate harness for `lamx`.

Options:
  --model <preset>     Model preset to configure/download (default: iq4xs):
                         iq4xs  Qwen3.5-35B-A3B UD-IQ4_XS + mmproj (~18.4 GB; 36 GB Macs)
                         q4km   Qwen3.5-35B-A3B Q4_K_M + mmproj    (~22.9 GB; 48 GB+ Macs)
                         9b     Qwen3.5-9B IQ4_XS + mmproj         (~6.1 GB;  16-24 GB Macs)
  --models-dir <dir>   Directory for GGUF weights and presets.ini (default: ~/models)
  --prefix <dir>       Install prefix for lamx-llama-server helper (default: ~/.local)
  --port <port>        Localhost port for llama-server router (default: 9931)
  --ctx-size <n>       Context window size in tokens (default: 32768)
  --pi-only            Only install Pi, the lamx extension, and skills (skip llama.cpp/model)
  --skip-download      Configure presets/Pi without downloading GGUF files
  --skip-start         Do not start lamx-llama-server or sync the live catalog
  --no-default         Do not overwrite defaultProvider/defaultModel in ~/.pi/agent/settings.json
  -h, --help           Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --model)
            [ $# -ge 2 ] || { echo "ERROR: --model requires a preset (iq4xs|q4km|9b)." >&2; exit 2; }
            MODEL_PRESET="$2"
            shift 2
            ;;
        --models-dir)
            [ $# -ge 2 ] || { echo "ERROR: --models-dir requires a directory." >&2; exit 2; }
            MODELS_DIR="$2"
            shift 2
            ;;
        --prefix)
            [ $# -ge 2 ] || { echo "ERROR: --prefix requires a directory." >&2; exit 2; }
            PREFIX="$2"
            shift 2
            ;;
        --port)
            [ $# -ge 2 ] || { echo "ERROR: --port requires a port number." >&2; exit 2; }
            PORT="$2"
            shift 2
            ;;
        --ctx-size)
            [ $# -ge 2 ] || { echo "ERROR: --ctx-size requires a token count." >&2; exit 2; }
            CTX_SIZE="$2"
            shift 2
            ;;
        --pi-only)
            PI_ONLY=1
            shift
            ;;
        --skip-download)
            SKIP_DOWNLOAD=1
            shift
            ;;
        --skip-start)
            SKIP_START=1
            shift
            ;;
        --no-default)
            NO_DEFAULT=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

is_pos_int() {
    case "$1" in
        ""|0|*[!0-9]*) return 1 ;;
        *) return 0 ;;
    esac
}

is_signed_int() {
    local v="$1"
    case "$v" in
        -*) v="${v#-}" ;;
    esac
    case "$v" in
        ""|*[!0-9]*) return 1 ;;
        *) return 0 ;;
    esac
}

if ! is_pos_int "$PORT" || [ "$PORT" -gt 65535 ]; then
    echo "ERROR: --port must be an integer between 1 and 65535 (got '$PORT')." >&2
    exit 2
fi
if ! is_pos_int "$CTX_SIZE"; then
    echo "ERROR: --ctx-size must be a positive integer (got '$CTX_SIZE')." >&2
    exit 2
fi
if ! is_signed_int "$SLEEP_IDLE_SECONDS"; then
    echo "ERROR: LAMX_LLAMA_SLEEP_IDLE must be an integer (got '$SLEEP_IDLE_SECONDS')." >&2
    exit 2
fi

expand_tilde() {
    case "$1" in
        "~") printf '%s\n' "$HOME" ;;
        "~/"*) printf '%s\n' "$HOME/${1#~/}" ;;
        *) printf '%s\n' "$1" ;;
    esac
}

canonicalize_dir() {
    local dir
    dir="$(expand_tilde "$1")"
    mkdir -p "$dir"
    (cd "$dir" && pwd)
}

PI_AGENT_DIR="$(canonicalize_dir "${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}")"

case "$MODEL_PRESET" in
    iq4xs)
        PRESET_ID="qwen3.5-35b-a3b-iq4xs"
        MODEL_SUBDIR="qwen3.5-35b-a3b"
        HF_REPO="unsloth/Qwen3.5-35B-A3B-GGUF"
        GGUF_FILE="Qwen3.5-35B-A3B-UD-IQ4_XS.gguf"
        MMPROJ_FILE="mmproj-F16.gguf"
        ;;
    q4km)
        PRESET_ID="qwen3.5-35b-a3b-q4km"
        MODEL_SUBDIR="qwen3.5-35b-a3b"
        HF_REPO="unsloth/Qwen3.5-35B-A3B-GGUF"
        GGUF_FILE="Qwen3.5-35B-A3B-Q4_K_M.gguf"
        MMPROJ_FILE="mmproj-F16.gguf"
        ;;
    9b)
        PRESET_ID="qwen3.5-9b-iq4xs"
        MODEL_SUBDIR="qwen3.5-9b"
        HF_REPO="unsloth/Qwen3.5-9B-GGUF"
        GGUF_FILE="Qwen3.5-9B-IQ4_XS.gguf"
        MMPROJ_FILE="mmproj-F16.gguf"
        ;;
    *)
        echo "ERROR: Unknown --model preset '$MODEL_PRESET' (expected iq4xs | q4km | 9b)." >&2
        exit 2
        ;;
esac

# Locate sibling integrations/pi-lamx when invoked from a repo checkout.
REPO_PI_DIR=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    CANDIDATE="$(cd "$SCRIPT_DIR/.." && pwd)/integrations/pi-lamx"
    if [ -f "$CANDIDATE/extensions/lamx.ts" ]; then
        REPO_PI_DIR="$CANDIDATE"
    fi
fi

require_curl() {
    if ! command -v curl >/dev/null 2>&1; then
        echo "ERROR: 'curl' is required but was not found on \$PATH." >&2
        exit 1
    fi
}

# 1. Verify lamx and install its embedded skill.
if ! command -v lamx >/dev/null 2>&1; then
    echo "ERROR: 'lamx' was not found on \$PATH." >&2
    echo "Install it first with:" >&2
    echo "  curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash -s -- --install-skill agents" >&2
    echo "Or from a repo checkout:" >&2
    echo "  bazel run -c opt //:install_lamx -- --install-skill agents" >&2
    exit 1
fi

echo "==> Installing embedded lamx skill to ~/.agents/skills/"
lamx skill --install --target agents

# 2. Ensure Node/npm and Pi coding agent are installed.
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
    echo "ERROR: Node.js and npm are required for Pi (@earendil-works/pi-coding-agent)." >&2
    echo "Install Node.js (e.g. 'brew install node') and re-run this script." >&2
    exit 1
fi

if ! command -v pi >/dev/null 2>&1; then
    echo "==> Installing Pi (@earendil-works/pi-coding-agent)..."
    npm install -g @earendil-works/pi-coding-agent
else
    echo "==> Found Pi: $(command -v pi)"
fi

# 3. Install Pi extension + local-harness skill atomically into ~/.pi/agent/.
mkdir -p "$PI_AGENT_DIR/extensions" "$PI_AGENT_DIR/skills/lamx-local-harness"

install_pi_file() {
    local rel_path="$1"
    local dest_path="$2"
    local tmp_path="${dest_path}.tmp.$$"
    if [ -n "$REPO_PI_DIR" ]; then
        cp "$REPO_PI_DIR/$rel_path" "$tmp_path"
    else
        require_curl
        curl --proto '=https' --tlsv1.2 -fsSL "${RAW_BASE%/}/integrations/pi-lamx/${rel_path}" -o "$tmp_path"
    fi
    mv -f "$tmp_path" "$dest_path"
}

echo "==> Installing Pi lamx extension and local-harness skill into $PI_AGENT_DIR"
install_pi_file "extensions/lamx.ts" "$PI_AGENT_DIR/extensions/lamx.ts"
install_pi_file "skills/lamx-local-harness/SKILL.md" "$PI_AGENT_DIR/skills/lamx-local-harness/SKILL.md"

if [ "$PI_ONLY" -eq 1 ]; then
    echo ""
    echo "Done (--pi-only). Installed:"
    echo "  - ~/.agents/skills/laminate-physics-cli/SKILL.md"
    echo "  - $PI_AGENT_DIR/extensions/lamx.ts"
    echo "  - $PI_AGENT_DIR/skills/lamx-local-harness/SKILL.md"
    echo "Run 'pi' to start using lamx with your configured model."
    exit 0
fi

# Canonicalize absolute paths now that we are configuring llama-server.
MODELS_DIR="$(canonicalize_dir "$MODELS_DIR")"
PREFIX="$(canonicalize_dir "$PREFIX")"

# 4. Ensure llama-server (llama.cpp) is installed.
if ! command -v llama-server >/dev/null 2>&1; then
    if [ "$(uname -s)" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
        echo "==> Installing llama.cpp via Homebrew..."
        brew install llama.cpp
    else
        echo "ERROR: 'llama-server' was not found on \$PATH." >&2
        echo "Install llama.cpp first (macOS: 'brew install llama.cpp'; Linux: https://llama.app/docs/installation) and re-run." >&2
        exit 1
    fi
else
    echo "==> Found llama-server: $(command -v llama-server)"
fi

# 5. Download GGUF weights + multimodal vision projector (safe resumable download).
MODEL_DIR="$MODELS_DIR/$MODEL_SUBDIR"
GGUF_PATH="$MODEL_DIR/$GGUF_FILE"
MMPROJ_PATH="$MODEL_DIR/$MMPROJ_FILE"
mkdir -p "$MODEL_DIR"

download_file() {
    local url="$1"
    local out_dir="$2"
    local out_name="$3"
    local dest="$out_dir/$out_name"
    local part="${dest}.part"
    if [ -f "$dest" ] && [ ! -f "${dest}.aria2" ] && [ ! -f "$part" ] && [ -s "$dest" ]; then
        echo "    [skip] $dest already exists"
        return 0
    fi
    echo "    Downloading $out_name from $HF_REPO..."
    if command -v aria2c >/dev/null 2>&1; then
        aria2c -c -x 8 -s 8 -d "$out_dir" -o "$out_name" "$url"
    else
        require_curl
        curl --proto '=https' --tlsv1.2 -fL -C - "$url" -o "$part"
        mv -f "$part" "$dest"
    fi
}

if [ "$SKIP_DOWNLOAD" -eq 0 ]; then
    echo "==> Downloading model files for preset '$PRESET_ID' into $MODEL_DIR"
    download_file "https://huggingface.co/${HF_REPO}/resolve/main/${MMPROJ_FILE}" "$MODEL_DIR" "$MMPROJ_FILE"
    download_file "https://huggingface.co/${HF_REPO}/resolve/main/${GGUF_FILE}" "$MODEL_DIR" "$GGUF_FILE"
else
    echo "==> Skipping model download (--skip-download)"
fi

# 6. Write/update presets.ini (line-anchored section parser) and install lamx-llama-server.
PRESETS_FILE="$MODELS_DIR/presets.ini"
echo "==> Updating $PRESETS_FILE for [$PRESET_ID]"
node - "$PRESETS_FILE" "$PRESET_ID" "$GGUF_PATH" "$MMPROJ_PATH" "$CTX_SIZE" "$SLEEP_IDLE_SECONDS" <<'NODE'
const fs = require("node:fs");
const [presetsPath, presetId, ggufPath, mmprojPath, ctxSize, sleepIdle] = process.argv.slice(2);

const defaultHeader = [
  "version = 1",
  "",
  "[*]",
  "flash-attn = on",
  "cache-type-k = q8_0",
  "cache-type-v = q8_0",
  "ctx-checkpoints = 32",
  `sleep-idle-seconds = ${sleepIdle}`,
];

const sectionLines = [
  `[${presetId}]`,
  `model = ${ggufPath}`,
  `mmproj = ${mmprojPath}`,
  `ctx-size = ${ctxSize}`,
  "n-gpu-layers = 999",
  "parallel = 1",
  "temp = 0.6",
  "top-p = 0.95",
  "top-k = 20",
  "min-p = 0.0",
];

const existing = fs.existsSync(presetsPath) ? fs.readFileSync(presetsPath, "utf8") : "";
if (!existing.trim()) {
  const out = [...defaultHeader, "", ...sectionLines, ""].join("\n");
  fs.writeFileSync(presetsPath, out, "utf8");
  process.exit(0);
}

const lines = existing.replace(/\r\n/g, "\n").split("\n");
const headerRe = /^\s*\[([^\]]+)\]\s*$/;
const outLines = [];
let replaced = false;
let inTargetSection = false;

for (const line of lines) {
  const m = line.match(headerRe);
  if (m) {
    if (inTargetSection) {
      inTargetSection = false;
    }
    if (m[1].trim() === presetId) {
      inTargetSection = true;
      if (!replaced) {
        if (outLines.length > 0 && outLines[outLines.length - 1].trim() !== "") {
          outLines.push("");
        }
        outLines.push(...sectionLines, "");
        replaced = true;
      }
      continue;
    }
  }
  if (!inTargetSection) {
    outLines.push(line);
  }
}

if (!replaced) {
  while (outLines.length > 0 && outLines[outLines.length - 1].trim() === "") {
    outLines.pop();
  }
  outLines.push("", ...sectionLines);
}

const finalText = `${outLines.join("\n").replace(/\n{3,}/g, "\n\n").trimEnd()}\n`;
fs.writeFileSync(presetsPath, finalText, "utf8");
NODE

mkdir -p "$PREFIX/bin"
HELPER_BIN="$PREFIX/bin/lamx-llama-server"
HELPER_TMP="${HELPER_BIN}.tmp.$$"
Q_PRESETS="$(printf '%q' "$PRESETS_FILE")"
Q_HOST="$(printf '%q' "$HOST")"
Q_PORT="$(printf '%q' "$PORT")"
cat > "$HELPER_TMP" <<EOF
#!/usr/bin/env bash
set -euo pipefail

DEFAULT_PRESETS=${Q_PRESETS}
DEFAULT_HOST=${Q_HOST}
DEFAULT_PORT=${Q_PORT}

PRESETS="\${LAMX_LLAMA_PRESETS:-\$DEFAULT_PRESETS}"
HOST="\${LAMX_LLAMA_HOST:-\$DEFAULT_HOST}"
PORT="\${LAMX_LLAMA_PORT:-\$DEFAULT_PORT}"

exec llama-server \\
  --models-preset "\$PRESETS" \\
  --models-max 1 \\
  --host "\$HOST" \\
  --port "\$PORT" \\
  "\$@"
EOF
chmod 755 "$HELPER_TMP"
mv -f "$HELPER_TMP" "$HELPER_BIN"
echo "==> Installed launcher: $HELPER_BIN"

# 7. Safely merge Pi auth.json and settings.json (preserving existing user config).
SERVER_URL="http://${HOST}:${PORT}"
echo "==> Configuring Pi ($PI_AGENT_DIR/auth.json & settings.json)"
node - "$PI_AGENT_DIR" "$SERVER_URL" "$PRESET_ID" "$CTX_SIZE" "$NO_DEFAULT" <<'NODE'
const fs = require("node:fs");
const path = require("node:path");
const [agentDir, serverUrl, presetId, ctxSizeStr, noDefaultStr] = process.argv.slice(2);
const ctxSize = Number(ctxSizeStr) || 32768;
const noDefault = noDefaultStr === "1";

function readJson(filePath) {
  if (!fs.existsSync(filePath)) return {};
  const raw = fs.readFileSync(filePath, "utf8").trim();
  if (!raw) return {};
  return JSON.parse(raw);
}

const authPath = path.join(agentDir, "auth.json");
const auth = readJson(authPath);
const prevLlama =
  auth["llama.cpp"] && typeof auth["llama.cpp"] === "object" && !Array.isArray(auth["llama.cpp"])
    ? auth["llama.cpp"]
    : {};
const prevEnv =
  prevLlama.env && typeof prevLlama.env === "object" && !Array.isArray(prevLlama.env)
    ? prevLlama.env
    : {};
auth["llama.cpp"] = {
  ...prevLlama,
  type: "api_key",
  env: {
    ...prevEnv,
    LLAMA_BASE_URL: serverUrl,
  },
};
fs.writeFileSync(authPath, `${JSON.stringify(auth, null, 2)}\n`, { mode: 0o600 });
fs.chmodSync(authPath, 0o600);

const settingsPath = path.join(agentDir, "settings.json");
const settings = readJson(settingsPath);
if (!settings.$schema) {
  settings.$schema = "https://pi.dev/schemas/settings.schema.json";
}
if (!noDefault) {
  settings.defaultProvider = "llama.cpp";
  settings.defaultModel = presetId;
  if (!settings.defaultThinkingLevel) {
    settings.defaultThinkingLevel = "medium";
  }
}
settings.compaction = settings.compaction && typeof settings.compaction === "object" ? settings.compaction : {};
if (settings.compaction.enabled === undefined) {
  settings.compaction.enabled = true;
}
settings.compaction.modelOverrides =
  settings.compaction.modelOverrides && typeof settings.compaction.modelOverrides === "object"
    ? settings.compaction.modelOverrides
    : {};
const reserveTokens = Math.min(16384, Math.max(4096, Math.floor(ctxSize * 0.1875)));
const keepRecentTokens = Math.min(20000, Math.max(6144, Math.floor(ctxSize * 0.25)));
settings.compaction.modelOverrides[`llama.cpp/${presetId}`] = {
  reserveTokens,
  keepRecentTokens,
};
fs.writeFileSync(settingsPath, `${JSON.stringify(settings, null, 2)}\n`, "utf8");
NODE

# 8. Optionally start lamx-llama-server, load the preset, and sync Pi's llama.cpp catalog.
if [ "$SKIP_START" -eq 0 ]; then
    require_curl
    if ! curl -fsS "${SERVER_URL}/models" >/dev/null 2>&1; then
        STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}"
        mkdir -p "$STATE_DIR"
        LOG_FILE="$STATE_DIR/lamx-llama-server.log"
        echo "==> Starting lamx-llama-server in background (log: $LOG_FILE)"
        nohup "$HELPER_BIN" > "$LOG_FILE" 2>&1 < /dev/null &
        for _ in $(seq 1 20); do
            if curl -fsS "${SERVER_URL}/models" >/dev/null 2>&1; then
                break
            fi
            sleep 1
        done
    else
        echo "==> llama-server router already reachable at ${SERVER_URL}"
    fi

    if curl -fsS "${SERVER_URL}/models" >/dev/null 2>&1; then
        if [ -f "$GGUF_PATH" ]; then
            get_model_status() {
                curl -fsS "${SERVER_URL}/models" | node -e '
                    const fs = require("node:fs");
                    const id = process.argv[1];
                    const data = JSON.parse(fs.readFileSync(0, "utf8")).data || [];
                    const m = data.find((x) => x.id === id);
                    console.log(m?.status?.value || "missing");
                ' "$PRESET_ID"
            }
            STATUS="$(get_model_status)"
            if [ "$STATUS" = "loaded" ] || [ "$STATUS" = "sleeping" ]; then
                echo "==> Preset '$PRESET_ID' already ready (status: $STATUS)"
            elif [ "$STATUS" = "missing" ]; then
                echo "WARNING: Running llama-server at ${SERVER_URL} does not list preset '${PRESET_ID}'." >&2
                echo "         Restart your llama-server process (using '${HELPER_BIN}') to reload ${PRESETS_FILE}." >&2
            else
                echo "==> Loading preset '$PRESET_ID' so Pi detects thinking and vision capabilities..."
                if curl -fsS -X POST "${SERVER_URL}/models/load" \
                    -H "Content-Type: application/json" \
                    -d "{\"model\":\"${PRESET_ID}\"}" >/dev/null; then
                    for _ in $(seq 1 60); do
                        STATUS="$(get_model_status)"
                        if [ "$STATUS" = "loaded" ] || [ "$STATUS" = "sleeping" ] || [ "$STATUS" = "failed" ]; then
                            echo "    model status: $STATUS"
                            break
                        fi
                        sleep 2
                    done
                else
                    echo "WARNING: Failed to request load for preset '${PRESET_ID}'; check llama-server logs." >&2
                fi
            fi
        fi

        PI_BIN="$(command -v pi)"
        PI_PKG_ROOT="$(node -e '
            const fs = require("node:fs");
            const path = require("node:path");
            let dir = path.dirname(fs.realpathSync(process.argv[1]));
            for (let i = 0; i < 6; i++) {
                const pkg = path.join(dir, "package.json");
                if (fs.existsSync(pkg)) {
                    try {
                        const meta = JSON.parse(fs.readFileSync(pkg, "utf8"));
                        if (meta.name === "@earendil-works/pi-coding-agent") {
                            console.log(dir);
                            process.exit(0);
                        }
                    } catch {}
                }
                const parent = path.dirname(dir);
                if (parent === dir) break;
                dir = parent;
            }
        ' "$PI_BIN" 2>/dev/null || true)"

        if [ -n "$PI_PKG_ROOT" ] && [ -d "$PI_PKG_ROOT/dist" ]; then
            echo "==> Syncing Pi's llama.cpp model catalog..."
            if node --input-type=module - "$PI_PKG_ROOT" <<'NODE'
import path from "node:path";
import { pathToFileURL } from "node:url";

const pkgRoot = process.argv[2];
const { builtInExtensions } = await import(pathToFileURL(path.join(pkgRoot, "dist/extensions/index.js")).href);
const { createAgentSessionServices } = await import(
  pathToFileURL(path.join(pkgRoot, "dist/core/agent-session-services.js")).href
);
const services = await createAgentSessionServices({
  cwd: process.cwd(),
  resourceLoaderOptions: { extensionFactories: builtInExtensions },
});
const res = await services.modelRuntime.refresh({
  providers: ["llama.cpp"],
  allowNetwork: true,
  signal: AbortSignal.timeout(15000),
});
if (res.aborted) {
  console.error("Catalog refresh timed out.");
  process.exit(1);
}
if (res.errors.size > 0) {
  console.error("Catalog refresh errors:", [...res.errors.entries()]);
  process.exit(1);
}
NODE
            then
                echo "==> Available Pi models:"
                pi --list-models
            else
                echo "WARNING: Could not pre-sync Pi's llama.cpp catalog; open Pi and run '/llama' to refresh." >&2
            fi
        else
            echo "Note: Skipping automatic catalog pre-sync; open Pi and run '/llama' to refresh."
        fi
    else
        echo "WARNING: llama-server did not come up at ${SERVER_URL}; check logs or run '$HELPER_BIN' manually." >&2
    fi
fi

case ":${PATH:-}:" in
    *":${PREFIX}/bin:"*) ;;
    *)
        echo ""
        echo "Note: ${PREFIX}/bin is not currently on your \$PATH. Add it with:"
        echo "  export PATH=\"${PREFIX}/bin:\$PATH\""
        ;;
esac

echo ""
echo "Setup complete."
echo "  Start server anytime: $HELPER_BIN"
echo "  Start Pi agent:       pi"
echo "  Manage local models:  /llama  (inside Pi)"
