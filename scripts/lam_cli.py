#!/usr/bin/env python3
"""Locates the `lam` Laminate compiler CLI binary across $LAM_BIN, ./lam, PATH, and GOPATH/bin."""
from __future__ import annotations

import os
import shutil
import subprocess


def find_lam_bin(root: str | None = None) -> str:
    env_bin = os.environ.get("LAM_BIN")
    if env_bin:
        if os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
            return env_bin
        raise RuntimeError(f"LAM_BIN={env_bin!r} is not an executable file")

    if root:
        local_bin = os.path.join(root, "lam")
        if os.path.isfile(local_bin) and os.access(local_bin, os.X_OK):
            return local_bin

    candidates = []
    if root:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(root)), "laminate", "lam"))
    candidates.append(os.path.expanduser("~/go/bin/lam"))
    try:
        gopath = subprocess.check_output(["go", "env", "GOPATH"], text=True, stderr=subprocess.DEVNULL).strip()
        if gopath:
            for gp in gopath.split(os.pathsep):
                candidates.append(os.path.join(gp, "bin", "lam"))
    except Exception:
        pass

    # Ignore macOS's built-in BSD `/usr/bin/lam` text-column utility when searching PATH:
    path_bin = shutil.which("lam")
    if path_bin and os.path.abspath(path_bin) != "/usr/bin/lam":
        candidates.insert(0, path_bin)

    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c

    raise RuntimeError(
        "Could not locate the `lam` compiler CLI.\n"
        "Install it from github.com/electricshipwrights/laminate:\n"
        "  go install github.com/electricshipwrights/laminate/cmd/lam@latest\n"
        "or pass LAM_BIN=/path/to/lam."
    )
