#!/usr/bin/env bash
set -euo pipefail

# Standalone installer for `lamx` (Laminate Physics Rust CLI + validation baselines).
# Downloads the platform tarball from the rolling `lamx-latest` GitHub Release,
# verifies its SHA-256 against SHA256SUMS.txt, and installs atomically into $PREFIX.
#
# Examples:
#   curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash
#   curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash -s -- --install-skill agents
#   curl -fsSL https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest/install.sh | bash -s -- --prefix "$HOME/.local" --install-skill claude

RELEASE_BASE_URL="${LAMX_RELEASE_BASE_URL:-https://github.com/electricshipwrights/laminate-physics/releases/download/lamx-latest}"
PREFIX="${LAMX_PREFIX:-$HOME/.local}"
PLATFORM="${LAMX_PLATFORM:-}"
INSTALL_SKILL=""
SKIP_DOCTOR=0
FROM_DIR=""

usage() {
    cat <<'EOF'
Usage: install_lamx.sh [options]

Options:
  --prefix <dir>           Install prefix (default: $LAMX_PREFIX or ~/.local;
                           installs <prefix>/bin/lamx and <prefix>/share/lamx)
  --install-skill <target> Also install SKILL.md via `lamx skill --install --target <target>`
                           (target: agents | claude | gemini | all)
  --from-dir <dir>         Install from a local directory containing SHA256SUMS.txt
                           and lamx-<ver>-<platform>.tar.gz (skips network download)
  --skip-doctor            Skip running `lamx doctor --strict` after installation
  -h, --help               Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --prefix)
            [ $# -ge 2 ] || { echo "ERROR: --prefix requires a directory argument." >&2; exit 2; }
            PREFIX="$2"
            shift 2
            ;;
        --install-skill)
            [ $# -ge 2 ] || { echo "ERROR: --install-skill requires a target (agents|claude|gemini|all)." >&2; exit 2; }
            INSTALL_SKILL="$2"
            case "$INSTALL_SKILL" in
                agents|claude|gemini|all) ;;
                *) echo "ERROR: Invalid --install-skill target '$INSTALL_SKILL' (expected agents|claude|gemini|all)." >&2; exit 2 ;;
            esac
            shift 2
            ;;
        --from-dir)
            [ $# -ge 2 ] || { echo "ERROR: --from-dir requires a directory argument." >&2; exit 2; }
            FROM_DIR="$2"
            shift 2
            ;;
        --skip-doctor)
            SKIP_DOCTOR=1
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

detect_platform() {
    local os arch plat
    os="$(uname -s)"
    arch="$(uname -m)"
    case "$os" in
        Darwin) os="darwin" ;;
        Linux)  os="linux" ;;
        *)
            echo "ERROR: Unsupported operating system '$os'." >&2
            echo "Build from source with: bazel run -c opt //:install_lamx" >&2
            exit 1
            ;;
    esac
    case "$arch" in
        arm64|aarch64) arch="arm64" ;;
        x86_64|amd64)  arch="x86_64" ;;
        *)
            echo "ERROR: Unsupported CPU architecture '$arch'." >&2
            echo "Build from source with: bazel run -c opt //:install_lamx" >&2
            exit 1
            ;;
    esac
    plat="${os}-${arch}"
    case "$plat" in
        darwin-arm64|linux-x86_64)
            printf '%s\n' "$plat"
            ;;
        *)
            echo "ERROR: No prebuilt lamx binary for '${plat}' (prebuilt releases cover darwin-arm64 and linux-x86_64)." >&2
            echo "Build from source with: bazel run -c opt //:install_lamx" >&2
            exit 1
            ;;
    esac
}

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print tolower($1)}'
    elif command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print tolower($1)}'
    else
        echo "ERROR: Neither shasum nor sha256sum is available in PATH." >&2
        exit 1
    fi
}

if [ -z "$PLATFORM" ]; then
    PLATFORM="$(detect_platform)"
fi

if [ -z "$FROM_DIR" ]; then
    if ! command -v curl >/dev/null 2>&1; then
        echo "ERROR: curl is required to download lamx." >&2
        exit 1
    fi
    case "$RELEASE_BASE_URL" in
        https://github.com/*|https://objects.githubusercontent.com/*|https://release-assets.githubusercontent.com/*|https://github-releases.githubusercontent.com/*) ;;
        *)
            echo "ERROR: Refusing untrusted release URL: $RELEASE_BASE_URL" >&2
            exit 1
            ;;
    esac
fi

# Normalize PREFIX (expand leading ~ if passed via env var)
case "$PREFIX" in
    "~") PREFIX="$HOME" ;;
    "~/"*) PREFIX="$HOME/${PREFIX#~/}" ;;
esac

TMP_DIR="$(mktemp -d)"
TMP_BIN=""
TMP_VAL=""
cleanup() {
    rm -rf "$TMP_DIR"
    if [ -n "$TMP_BIN" ]; then rm -f "$TMP_BIN"; fi
    if [ -n "$TMP_VAL" ]; then rm -rf "$TMP_VAL"; fi
}
trap cleanup EXIT

SUMS_FILE="$TMP_DIR/SHA256SUMS.txt"
if [ -n "$FROM_DIR" ]; then
    if [ ! -f "$FROM_DIR/SHA256SUMS.txt" ]; then
        echo "ERROR: Missing $FROM_DIR/SHA256SUMS.txt" >&2
        exit 1
    fi
    cp "$FROM_DIR/SHA256SUMS.txt" "$SUMS_FILE"
else
    echo "Fetching lamx checksums (${PLATFORM})..."
    curl --proto '=https' --tlsv1.2 -fsSL "${RELEASE_BASE_URL%/}/SHA256SUMS.txt" -o "$SUMS_FILE"
fi

MATCH_LINE="$(awk -v suffix="-${PLATFORM}.tar.gz" '
    NF >= 2 {
        name = $2
        sub(/^\*/, "", name)
        if (length(name) > length(suffix) && substr(name, length(name) - length(suffix) + 1) == suffix) {
            print tolower($1), name
            exit 0
        }
    }
' "$SUMS_FILE")"

if [ -z "$MATCH_LINE" ]; then
    echo "ERROR: No archive entry for '${PLATFORM}' found in SHA256SUMS.txt." >&2
    exit 1
fi

EXPECTED_SHA="$(printf '%s\n' "$MATCH_LINE" | awk '{print $1}')"
TAR_NAME="$(printf '%s\n' "$MATCH_LINE" | awk '{print $2}')"

case "$EXPECTED_SHA" in
    *[!0-9a-f]*|"")
        echo "ERROR: Invalid SHA-256 value in SHA256SUMS.txt: $EXPECTED_SHA" >&2
        exit 1
        ;;
esac
if [ "${#EXPECTED_SHA}" -ne 64 ]; then
    echo "ERROR: Invalid SHA-256 length in SHA256SUMS.txt: $EXPECTED_SHA" >&2
    exit 1
fi

if ! printf '%s\n' "$TAR_NAME" | grep -Eq '^lamx-[A-Za-z0-9._-]+-(darwin-arm64|linux-x86_64)\.tar\.gz$'; then
    echo "ERROR: Refusing unexpected archive filename in SHA256SUMS.txt: $TAR_NAME" >&2
    exit 1
fi

TAR_PATH="$TMP_DIR/$TAR_NAME"
if [ -n "$FROM_DIR" ]; then
    if [ ! -f "$FROM_DIR/$TAR_NAME" ]; then
        echo "ERROR: Archive not found in local directory: $FROM_DIR/$TAR_NAME" >&2
        exit 1
    fi
    cp "$FROM_DIR/$TAR_NAME" "$TAR_PATH"
else
    echo "Downloading ${TAR_NAME}..."
    curl --proto '=https' --tlsv1.2 -fsSL "${RELEASE_BASE_URL%/}/${TAR_NAME}" -o "$TAR_PATH"
fi

ACTUAL_SHA="$(sha256_file "$TAR_PATH")"
if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    echo "ERROR: SHA-256 mismatch for ${TAR_NAME} (expected ${EXPECTED_SHA}, got ${ACTUAL_SHA})." >&2
    exit 1
fi

# Validate archive entries BEFORE modifying $PREFIX (allow only regular files and directories).
if tar -tvzf "$TAR_PATH" | awk '!/^[-d]/ { exit 1 }'; then
    :
else
    echo "ERROR: Archive contains unsupported non-file/non-directory entries (e.g. symlinks, hardlinks, FIFOs, or devices)." >&2
    exit 1
fi

HAS_BIN=0
HAS_BASELINES=0
while IFS= read -r entry; do
    case "$entry" in
        /*|..|../*|*/..|*/../*)
            echo "ERROR: Unsafe archive entry path: $entry" >&2
            exit 1
            ;;
        bin/lamx|./bin/lamx)
            HAS_BIN=1
            ;;
        share/lamx/validation/baselines.json|./share/lamx/validation/baselines.json)
            HAS_BASELINES=1
            ;;
    esac
done < <(tar -tzf "$TAR_PATH")

if [ "$HAS_BIN" -ne 1 ] || [ "$HAS_BASELINES" -ne 1 ]; then
    echo "ERROR: Archive ${TAR_NAME} is missing bin/lamx or share/lamx/validation/baselines.json." >&2
    exit 1
fi

UNPACK_DIR="$TMP_DIR/unpacked"
mkdir -p "$UNPACK_DIR"
tar -xzf "$TAR_PATH" -C "$UNPACK_DIR"

if [ ! -f "$UNPACK_DIR/bin/lamx" ] || [ ! -f "$UNPACK_DIR/share/lamx/validation/baselines.json" ]; then
    echo "ERROR: Unpacked archive did not contain expected regular files." >&2
    exit 1
fi

mkdir -p "$PREFIX/bin" "$PREFIX/share/lamx"
# Canonicalize PREFIX so relative --prefix paths still work after `cd /tmp`.
PREFIX="$(cd "$PREFIX" && pwd)"

# Replace validation data directory cleanly.
TMP_VAL="$PREFIX/share/lamx/.validation.tmp.$$"
rm -rf "$TMP_VAL"
cp -R "$UNPACK_DIR/share/lamx/validation" "$TMP_VAL"
rm -rf "$PREFIX/share/lamx/validation"
mv "$TMP_VAL" "$PREFIX/share/lamx/validation"
TMP_VAL=""

for extra in SKILL.md README.txt; do
    if [ -f "$UNPACK_DIR/share/lamx/$extra" ]; then
        cp "$UNPACK_DIR/share/lamx/$extra" "$PREFIX/share/lamx/.${extra}.tmp.$$"
        chmod 644 "$PREFIX/share/lamx/.${extra}.tmp.$$"
        mv -f "$PREFIX/share/lamx/.${extra}.tmp.$$" "$PREFIX/share/lamx/$extra"
    fi
done

# Atomic binary install (fresh inode avoids macOS arm64 AMFI vnode-cache SIGKILLs).
TMP_BIN="$PREFIX/bin/.lamx.tmp.$$"
cp "$UNPACK_DIR/bin/lamx" "$TMP_BIN"
chmod 755 "$TMP_BIN"
if [ "$(uname -s)" = "Darwin" ] && command -v xattr >/dev/null 2>&1; then
    xattr -dr com.apple.quarantine "$TMP_BIN" 2>/dev/null || true
    xattr -dr com.apple.quarantine "$PREFIX/share/lamx" 2>/dev/null || true
fi
mv -f "$TMP_BIN" "$PREFIX/bin/lamx"
TMP_BIN=""

LAMX_BIN="$PREFIX/bin/lamx"
echo "Installed ${TAR_NAME} into ${PREFIX}"
echo "  binary:     ${LAMX_BIN}"
echo "  data/skill: ${PREFIX}/share/lamx"

if [ -n "$INSTALL_SKILL" ]; then
    "$LAMX_BIN" skill --install --target "$INSTALL_SKILL"
fi

case ":${PATH:-}:" in
    *":${PREFIX}/bin:"*) ;;
    *)
        echo ""
        echo "Note: ${PREFIX}/bin is not currently on your \$PATH. Add it with:"
        echo "  export PATH=\"${PREFIX}/bin:\$PATH\""
        ;;
esac

if [ "$SKIP_DOCTOR" -eq 0 ]; then
    echo ""
    echo "Verifying standalone installation from /tmp (lamx doctor --strict):"
    (
        cd /tmp
        env -u BUILD_WORKSPACE_DIRECTORY -u BUILD_WORKING_DIRECTORY -u TEST_SRCDIR -u RUNFILES_DIR -u LAMX_DATA_DIR \
            "$LAMX_BIN" doctor --strict
    )
fi
