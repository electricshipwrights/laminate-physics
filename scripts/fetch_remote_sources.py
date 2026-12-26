#!/usr/bin/env python3
"""
Checksum-verified upstream validation archive fetcher for `validation/remote_sources.json`.

Fetches open-licensed external hydrodynamic datasets directly from their canonical upstream
repositories (4TU.ResearchData, Mendeley Data, Zenodo, Edinburgh DataShare, Southampton ePrints,
MHKDR, Wayback Machine IIHR, LHEEA GitLab) and verifies exact byte size and SHA-256 (or MD5).

Usage:
  python3 scripts/fetch_remote_sources.py --list
  python3 scripts/fetch_remote_sources.py --dataset dsyhs_raw --to-repo
  python3 scripts/fetch_remote_sources.py --dataset dtmb5512_iihr_roll_decay --dest /tmp/cache
  python3 scripts/fetch_remote_sources.py --verify-repo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "validation", "remote_sources.json")
DEFAULT_CACHE = os.environ.get(
    "LAMINATE_REMOTE_CACHE",
    os.path.join(os.path.expanduser("~"), ".cache", "laminate-physics", "remote"),
)


def _hash_file(path: str, algo: str = "sha256") -> tuple[int, str]:
    h = hashlib.new(algo)
    total = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return total, h.hexdigest()


def verify_entry(path: str, entry: dict) -> tuple[bool, str]:
    if not os.path.isfile(path):
        return False, f"missing: {path}"
    expected_size = entry.get("size")
    if "sha256" in entry:
        sz, digest = _hash_file(path, "sha256")
        if expected_size is not None and sz != expected_size:
            return False, f"size mismatch for {path}: got {sz}, expected {expected_size}"
        if digest != entry["sha256"]:
            return False, f"sha256 mismatch for {path}: got {digest}, expected {entry['sha256']}"
        return True, f"ok ({sz:,} B, sha256={digest[:12]}...)"
    if "md5" in entry:
        sz, digest = _hash_file(path, "md5")
        if expected_size is not None and sz != expected_size:
            return False, f"size mismatch for {path}: got {sz}, expected {expected_size}"
        if digest != entry["md5"]:
            return False, f"md5 mismatch for {path}: got {digest}, expected {entry['md5']}"
        return True, f"ok ({sz:,} B, md5={digest[:12]}...)"
    sz = os.path.getsize(path)
    return True, f"present ({sz:,} B, no checksum pinned)"


def download_verified(entry: dict, dest_path: str, force: bool = False) -> None:
    if os.path.isfile(dest_path) and not force:
        ok, msg = verify_entry(dest_path, entry)
        if ok:
            print(f"  [cached] {dest_path}: {msg}")
            return
        raise RuntimeError(f"Existing file failed verification ({msg}); pass --force to re-download")

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    url = entry["url"]
    print(f"  [fetch]  {entry['name']} <- {url}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "laminate-physics-fetcher/1.0 (+https://github.com/electricshipwrights/laminate-physics)"},
    )
    last_err = None
    for attempt in range(1, 4):
        fd, tmp_path = tempfile.mkstemp(prefix=".fetch_", dir=os.path.dirname(dest_path))
        os.close(fd)
        try:
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk)
            ok, msg = verify_entry(tmp_path, entry)
            if not ok:
                raise RuntimeError(f"Verification failed after download: {msg}")
            os.replace(tmp_path, dest_path)
            print(f"  [saved]  {dest_path}: {msg}")
            return
        except urllib.error.HTTPError as exc:
            last_err = exc
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                wait_s = 3 * attempt
                print(f"  [retry {attempt}/3] HTTP {exc.code}, sleeping {wait_s}s...")
                time.sleep(wait_s)
                continue
            raise
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
    if last_err is not None:
        raise last_err


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch & verify upstream validation archives")
    ap.add_argument("--list", action="store_true", help="List all registered upstream datasets")
    ap.add_argument("--dataset", action="append", default=[], help="Dataset ID(s) to fetch")
    ap.add_argument("--all-repo", action="store_true", help="Fetch all archive_in_repo datasets into validation/sources/")
    ap.add_argument("--verify-repo", action="store_true", help="Verify all archive_in_repo datasets on disk")
    ap.add_argument("--include-docs", action="store_true", help="Also download external_docs (into --dest)")
    ap.add_argument("--to-repo", action="store_true", help="Write archive_in_repo datasets into their repo_dir")
    ap.add_argument("--dest", default=DEFAULT_CACHE, help="Destination root for external archives")
    ap.add_argument("--force", action="store_true", help="Overwrite existing mismatched files")
    ap.add_argument("--continue-on-error", action="store_true", help="Continue remaining datasets if one fails")
    args = ap.parse_args()

    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    datasets = manifest["datasets"]

    if args.list:
        for ds_id, ds in datasets.items():
            tot = sum(f.get("size", 0) for f in ds.get("files", []))
            loc = ds.get("repo_dir", "external") if ds.get("archive_in_repo") else "external"
            print(f"{ds_id:26s}  {tot/1e6:9.2f} MB  {ds['license']:14s}  [{loc}]  {ds['title']}")
        return 0

    if args.verify_repo:
        failures = 0
        for ds_id, ds in datasets.items():
            if not ds.get("archive_in_repo"):
                continue
            repo_dir = os.path.join(ROOT, ds["repo_dir"])
            for f in ds.get("files", []):
                ok, msg = verify_entry(os.path.join(repo_dir, f["name"]), f)
                status = "PASS" if ok else "FAIL"
                print(f"[{status}] {ds_id}/{f['name']}: {msg}")
                if not ok:
                    failures += 1
        return 1 if failures else 0

    targets = list(args.dataset)
    if args.all_repo:
        for k, v in datasets.items():
            if v.get("archive_in_repo") and k not in targets:
                targets.append(k)
    if not targets:
        ap.error("Specify --list, --verify-repo, --all-repo, or --dataset <id>")

    failures = 0
    for ds_id in targets:
        if ds_id not in datasets:
            print(f"Unknown dataset: {ds_id}", file=sys.stderr)
            return 2
        ds = datasets[ds_id]
        print(f"=== {ds_id}: {ds['title']} ({ds['license']}) ===")
        if (args.to_repo or args.all_repo) and ds.get("archive_in_repo"):
            base_dir = os.path.join(ROOT, ds["repo_dir"])
        else:
            base_dir = os.path.join(args.dest, ds_id)
        for f in ds.get("files", []):
            try:
                download_verified(f, os.path.join(base_dir, f["name"]), force=args.force)
            except Exception as exc:
                failures += 1
                print(f"  [ERROR]  {ds_id}/{f['name']}: {exc}", file=sys.stderr)
                if not args.continue_on_error:
                    raise
        if args.include_docs:
            doc_dir = os.path.join(args.dest, ds_id)
            for f in ds.get("external_docs", []):
                try:
                    download_verified(f, os.path.join(doc_dir, f["name"]), force=args.force)
                except Exception as exc:
                    failures += 1
                    print(f"  [ERROR]  {ds_id}/{f['name']}: {exc}", file=sys.stderr)
                    if not args.continue_on_error:
                        raise
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
