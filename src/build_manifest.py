#!/usr/bin/env python3
"""Build deterministic SHA-256 manifest data/manifest.json for the PC-15338 repo."""

if not __debug__:
    raise SystemExit("REFUSED: python3 -O disables assertions")

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

TRACKED = [
    "README.md",
    "LICENSE",
    "proof.md",
    "log.md",
    "verify.sh",
    "src/sympy_pipi_theorems.py",
    "src/arb_sigma_trajectory.py",
    "src/pipi_sigma_crosscheck.cpp",
    "src/audit_prior_hpc.py",
    "src/tamper_tests.py",
    "src/build_manifest.py",
    "data/sympy_theorems.json",
    "data/arb_trajectory.json",
    "data/cpp17_crosscheck.json",
    "data/prior_audit_summary.json",
    "trace/events.jsonl",
    "trace/manifest.json",
]


def main() -> None:
    files = {}
    for rel in sorted(TRACKED):
        p = REPO_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing tracked file: {rel}")
        raw = p.read_bytes()
        files[rel] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    manifest = {
        "schema": "pc-manifest/1",
        "problem_id": "PC-015338",
        "title": "Light-quark-mass trajectory of the f0(500) pole",
        "hash_algorithm": "sha256",
        "file_count": len(files),
        "files": files,
    }
    out = REPO_ROOT / "data" / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"WROTE {out} ({len(files)} files)")


if __name__ == "__main__":
    main()
