#!/usr/bin/env python3
"""Install standalone `lamx` + validation data onto `$PATH` (macOS & Linux).

Usage:
  # Recommended via Bazel (builds optimized `-c opt` bundle and installs to ~/.local):
  bazel run -c opt //:install_lamx
  bazel run -c opt //:install_lamx -- --prefix ~/.local --install-skill agents

  # Or directly from a repository checkout (invokes `bazel build -c opt //:lamx_dist`):
  python3 scripts/install_lamx.py --prefix ~/.local --install-skill claude

  # Or from a prebuilt release tarball (no Bazel needed):
  python3 scripts/install_lamx.py --dist-tar /path/to/lamx-dist.tar.gz --prefix ~/.local
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def _find_runfiles_tar() -> Path | None:
    env_tar = os.environ.get("LAMX_DIST_TAR")
    if env_tar:
        p = Path(env_tar)
        if p.is_file():
            return p
    here = Path(__file__).resolve()
    for base in [here.parent.parent, Path.cwd()]:
        cand = base / "crates" / "lamx" / "lamx-dist.tar.gz"
        if cand.is_file():
            return cand
    return None


def _build_dist_tar() -> Path:
    ws = Path(os.environ.get("BUILD_WORKSPACE_DIRECTORY") or Path(__file__).resolve().parent.parent)
    cmd = ["bazel", "build", "-c", "opt", "//crates/lamx:lamx_dist"]
    print(f"Building optimized lamx distribution: {' '.join(cmd)}", file=sys.stderr)
    subprocess.run(cmd, cwd=str(ws), check=True)
    tar_path = ws / "bazel-bin" / "crates" / "lamx" / "lamx-dist.tar.gz"
    if not tar_path.is_file():
        raise FileNotFoundError(f"Expected built distribution archive at {tar_path}")
    return tar_path


def _atomic_write_file(dest: Path, data: bytes, mode: int) -> None:
    """Write via a fresh sibling temp file + os.replace.

    Creating a new inode avoids corrupting running processes and avoids macOS arm64
    AMFI code-signature vnode cache SIGKILLs when replacing an already-run binary.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.tmp.", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _install_from_tar(tar_path: Path, prefix: Path) -> tuple[Path, int]:
    prefix = prefix.expanduser().resolve()

    # Validate the entire archive and read all entries BEFORE mutating `prefix`
    # so a corrupt or malformed tarball never destroys an existing working install.
    staged: list[tuple[Path, bytes, int]] = []
    seen_rel: set[str] = set()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise ValueError(f"Unsupported link entry in archive: {member.name!r}")
            if not member.isfile():
                continue
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe archive entry path: {member.name!r}")
            dest = (prefix / rel).resolve()
            try:
                dest.relative_to(prefix)
            except ValueError as exc:
                raise ValueError(f"Archive entry escapes prefix: {member.name!r}") from exc
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            data = extracted.read()
            rel_posix = rel.as_posix()
            mode = 0o755 if rel_posix == "bin/lamx" else 0o644
            staged.append((dest, data, mode))
            seen_rel.add(rel_posix)

    if "bin/lamx" not in seen_rel:
        raise RuntimeError(f"Archive {tar_path} did not contain bin/lamx")
    if "share/lamx/validation/baselines.json" not in seen_rel:
        raise RuntimeError(
            f"Archive {tar_path} did not contain share/lamx/validation/baselines.json"
        )

    validation_dir = prefix / "share" / "lamx" / "validation"
    if validation_dir.is_symlink() or validation_dir.is_file():
        validation_dir.unlink()
    elif validation_dir.is_dir():
        shutil.rmtree(validation_dir)

    for dest, data, mode in staged:
        _atomic_write_file(dest, data, mode)

    lamx_bin = prefix / "bin" / "lamx"
    return lamx_bin, len(staged)


def _is_on_path(bin_dir: Path) -> bool:
    bin_real = os.path.realpath(str(bin_dir))
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry and os.path.realpath(os.path.expanduser(entry)) == bin_real:
            return True
    return False


def _resolve_user_path(raw: str) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    base = Path(os.environ.get("BUILD_WORKING_DIRECTORY") or Path.cwd())
    return (base / p).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Install standalone lamx CLI and validation data")
    parser.add_argument(
        "--prefix",
        default=None,
        help="Install prefix (default: $LAMX_PREFIX or ~/.local; installs <prefix>/bin/lamx and <prefix>/share/lamx)",
    )
    parser.add_argument(
        "--dist-tar",
        default=None,
        help="Path to a prebuilt lamx-dist.tar.gz (skips Bazel build)",
    )
    parser.add_argument(
        "--install-skill",
        choices=["agents", "claude", "gemini", "all"],
        default=None,
        help="Also install the embedded SKILL.md into agent skill directories",
    )
    parser.add_argument(
        "--skip-doctor",
        action="store_true",
        help="Skip running `lamx doctor` after installation",
    )
    args = parser.parse_args()

    if args.dist_tar:
        tar_path = _resolve_user_path(args.dist_tar)
        if not tar_path.is_file():
            print(f"error: distribution archive not found: {tar_path}", file=sys.stderr)
            return 1
    else:
        tar_path = _find_runfiles_tar() or _build_dist_tar()

    env_prefix = os.environ.get("LAMX_PREFIX", "").strip()
    raw_prefix = (args.prefix or "").strip() or env_prefix or str(Path.home() / ".local")
    prefix = _resolve_user_path(raw_prefix)
    lamx_bin, count = _install_from_tar(tar_path, prefix)
    print(f"Installed lamx ({count} files) into {prefix}")
    print(f"  binary:     {lamx_bin}")
    print(f"  data/skill: {prefix / 'share' / 'lamx'}")

    if args.install_skill:
        subprocess.run(
            [str(lamx_bin), "skill", "--install", "--target", args.install_skill],
            check=True,
        )

    bin_dir = prefix / "bin"
    if not _is_on_path(bin_dir):
        print(f"\nNote: {bin_dir} is not currently on your $PATH. Add it with:")
        print(f'  export PATH="{bin_dir}:$PATH"')

    if not args.skip_doctor:
        print("\nRunning `lamx doctor --strict` from /tmp to verify standalone installation:")
        doctor_env = {
            k: v
            for k, v in os.environ.items()
            if k not in (
                "BUILD_WORKSPACE_DIRECTORY",
                "BUILD_WORKING_DIRECTORY",
                "TEST_SRCDIR",
                "RUNFILES_DIR",
                "LAMX_DATA_DIR",
            )
        }
        subprocess.run(
            [str(lamx_bin), "doctor", "--strict"],
            cwd=tempfile.gettempdir(),
            env=doctor_env,
            check=True,
        )
        chk = subprocess.run(
            [str(lamx_bin), "--json", "doctor", "--strict"],
            cwd=tempfile.gettempdir(),
            env=doctor_env,
            check=True,
            capture_output=True,
            text=True,
        )
        doc = json.loads(chk.stdout)
        expected_share = os.path.realpath(str(prefix / "share" / "lamx"))
        actual_share = os.path.realpath(str(doc.get("validation_data_root") or ""))
        if actual_share != expected_share:
            raise RuntimeError(
                f"Installed lamx resolved validation data to {actual_share!r}, expected {expected_share!r}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
