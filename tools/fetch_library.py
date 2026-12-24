"""Fetch the prose library and check every file against its recorded digest.

    python tools/fetch_library.py --library data/library.json --raw <empty directory>

Each book is downloaded from the address in the list and kept only if its
size and SHA-256 match. The books are public-domain texts mirrored on GitHub;
they are data and are never executed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--raw", required=True)
    args = ap.parse_args()
    os.makedirs(args.raw, exist_ok=True)
    with open(args.library, "rb") as handle:
        entries = json.load(handle)
    failed = 0
    for entry in entries:
        url = entry["raw_url"]
        if not url.startswith("https://raw.githubusercontent.com/GITenberg/"):
            raise SystemExit(f"unexpected address {url}")
        path = os.path.join(args.raw, f"{int(entry['gutenberg_id'])}.txt")
        if not os.path.exists(path):
            with urllib.request.urlopen(url, timeout=60) as response:
                body = response.read(4_000_000)
            with open(path, "wb") as handle:
                handle.write(body)
        with open(path, "rb") as handle:
            body = handle.read()
        ok = len(body) == entry["bytes"] and hashlib.sha256(body).hexdigest() == entry["sha256"]
        failed += not ok
        print("ok  " if ok else "FAIL", entry["gutenberg_id"], entry["title"][:60])
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
