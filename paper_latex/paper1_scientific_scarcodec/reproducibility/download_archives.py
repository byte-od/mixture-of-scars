#!/usr/bin/env python3
"""
Download and FIPS 180-4 SHA-256 verify all 25 public physical archives (82.85 MB)
referenced in Paper 1 across manifest_expanded_v2_sha256.json (16 Legacy v2 files)
and manifest_modern_v3_sha256.json (9 Modern Era v3 files).
"""
import hashlib
import json
import os
import sys
import urllib.request

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DATA_DIR = os.path.join(REPO_ROOT, "data", "public_physical_benchmarks")
MANIFESTS = [
    os.path.join(DATA_DIR, "manifest_expanded_v2_sha256.json"),
    os.path.join(DATA_DIR, "manifest_modern_v3_sha256.json"),
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    os.makedirs(DATA_DIR, exist_ok=True)
    verify_only = "--verify-only" in sys.argv
    total_files = 0
    total_bytes = 0
    failed = 0

    for mpath in MANIFESTS:
        with open(mpath, "r", encoding="utf-8") as f:
            entries = json.load(f)
        print(f"=== Manifest: {os.path.basename(mpath)} ({len(entries)} archives) ===")
        for e in entries:
            total_files += 1
            fname = e["filename"]
            expected_sha = e["sha256"].lower()
            expected_bytes = int(e["bytes"])
            dst = os.path.join(DATA_DIR, fname)

            if not os.path.exists(dst):
                if verify_only:
                    print(f"  [MISSING] {fname}")
                    failed += 1
                    continue
                url = e["url"]
                print(f"  [DOWNLOAD] {fname} <- {url}")
                req = urllib.request.Request(url, headers={"User-Agent": "ScarCodec-AE/1.0"})
                tmp = dst + ".tmp"
                with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                    while True:
                        buf = resp.read(1 << 18)
                        if not buf:
                            break
                        out.write(buf)
                os.replace(tmp, dst)

            actual_bytes = os.path.getsize(dst)
            actual_sha = sha256_file(dst)
            if actual_bytes != expected_bytes or actual_sha != expected_sha:
                print(
                    f"  [MISMATCH] {fname}: bytes {actual_bytes} vs {expected_bytes}, "
                    f"sha256 {actual_sha[:12]} vs {expected_sha[:12]}"
                )
                failed += 1
            else:
                total_bytes += actual_bytes
                print(f"  [OK] {fname:38s} ({actual_bytes:10d} B, sha256={actual_sha[:12]}...)")

    print(f"\nVerified {total_files - failed}/{total_files} archives ({total_bytes:,} B = {total_bytes / 1e6:.2f} MB SI).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
