#!/usr/bin/env python3
"""Pack a deterministic, relocatable `lamx-dist.tar.gz` bundle.

Archive layout:
  bin/lamx
  share/lamx/SKILL.md
  share/lamx/README.txt
  share/lamx/validation/...
"""
from __future__ import annotations

import argparse
import gzip
import io
import os
import tarfile
from pathlib import Path

README_TEXT = """Laminate Physics — Standalone `lamx` CLI Distribution
=====================================================

Layout:
  bin/lamx                 Self-contained native CLI binary (C99 + Apple Metal on macOS)
  share/lamx/SKILL.md      Embedded agent skill definition
  share/lamx/validation/   Empirical & analytical validation baselines for `lamx validate`

Quick install (unpack into ~/.local or any prefix on $PATH):
  tar -xzf lamx-dist.tar.gz -C ~/.local
  export PATH="$HOME/.local/bin:$PATH"

Verify installation & active GPU/CPU backend:
  lamx doctor
  lamx list

Install the agent skill into ~/.agents/skills, ~/.claude/skills, or ~/.gemini/config/skills:
  lamx skill --install --target agents
"""


def _add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = mode
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    tf.addfile(info, io.BytesIO(data))


def _add_file(tf: tarfile.TarFile, src: Path, arcname: str, mode: int) -> None:
    data = src.read_bytes()
    _add_bytes(tf, arcname, data, mode)


def _validation_arcname(path_str: str) -> str:
    norm = path_str.replace("\\", "/")
    marker = "/validation/"
    if marker in norm:
        rel = norm.split(marker, 1)[1]
    elif norm.startswith("validation/"):
        rel = norm[len("validation/"):]
    else:
        rel = os.path.basename(norm)
    return f"share/lamx/validation/{rel}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build relocatable lamx-dist.tar.gz")
    parser.add_argument("--lamx-bin", required=True, help="Path to compiled lamx binary")
    parser.add_argument("--skill-md", required=True, help="Path to crates/lamx/SKILL.md")
    parser.add_argument("--out", required=True, help="Output .tar.gz path")
    parser.add_argument(
        "validation_files",
        nargs="*",
        help="Validation data files (under validation/...)",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    entries: list[tuple[str, Path, int]] = [
        ("bin/lamx", Path(args.lamx_bin), 0o755),
        ("share/lamx/SKILL.md", Path(args.skill_md), 0o644),
    ]
    seen = {e[0] for e in entries}
    for vf in sorted(args.validation_files):
        p = Path(vf)
        if not p.is_file():
            raise FileNotFoundError(f"Missing validation input file: {vf}")
        arc = _validation_arcname(vf)
        if arc in seen:
            continue
        seen.add(arc)
        entries.append((arc, p, 0o644))

    if "share/lamx/validation/baselines.json" not in seen:
        raise RuntimeError(
            "Validation inputs must include validation/baselines.json for standalone `lamx validate`"
        )

    entries.sort(key=lambda item: item[0])

    with open(out_path, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
            with tarfile.open(fileobj=gz_f, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for arcname, src, mode in entries:
                    _add_file(tf, src, arcname, mode)
                _add_bytes(
                    tf,
                    "share/lamx/README.txt",
                    README_TEXT.encode("utf-8"),
                    0o644,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
