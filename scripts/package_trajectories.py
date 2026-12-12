#!/usr/bin/env python3
"""Copies project-scoped coding agent trajectories, redacts common secret patterns,
runs trufflehog if installed, and writes trajectories.tar.gz (gitignored).
"""
import argparse
import pathlib
import re
import shutil
import subprocess
import tarfile

SECRET_PATTERNS = [
    re.compile(r"(sk-[A-Za-z0-9_\-]{20,})"),
    re.compile(r"(hf_[A-Za-z0-9]{20,})"),
    re.compile(r"(fc-[A-Za-z0-9_\-]{20,})"),
    re.compile(r"(wc-[A-Za-z0-9_\-]{16,})"),
    re.compile(r"(b10_[A-Za-z0-9_\-]{16,})"),
    re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    re.compile(r"(AIza[0-9A-Za-z\-_]{30,})"),
    re.compile(r"((?:ak|as)-[A-Za-z0-9]{16,})"),
    re.compile(r"(?i)(Bearer\s+[A-Za-z0-9_\-\.]{20,})"),
    re.compile(r"(?i)(api[_-]?key|token|secret)\s*[:=]\s*['\"]?([A-Za-z0-9_\-\.]{16,})['\"]?"),
]


def redact_text(text: str) -> str:
    for pat in SECRET_PATTERNS:
        text = pat.sub("[REDACTED_SECRET]", text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=pathlib.Path, required=True, help="Folder of session logs for THIS repo only")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("trajectories.tar.gz"))
    args = parser.parse_args()

    staging = pathlib.Path("/tmp/halo_trajectories_staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    count = 0
    for p in args.src.rglob("*"):
        if p.is_file() and p.suffix in {".json", ".jsonl", ".md", ".txt"}:
            rel = p.relative_to(args.src)
            dest = staging / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            content = p.read_text(encoding="utf-8", errors="replace")
            dest.write_text(redact_text(content), encoding="utf-8")
            count += 1

    print(f"Staged and regex-redacted {count} session files into {staging}")

    if shutil.which("trufflehog"):
        res = subprocess.run(["trufflehog", "filesystem", str(staging)], check=False)
        if res.returncode != 0:
            raise SystemExit("trufflehog flagged potential secrets! Inspect and scrub before uploading.")
    else:
        print("WARNING: trufflehog not installed. Install trufflehog and scan staging before uploading to HF Hub.")

    with tarfile.open(args.out, "w:gz") as tar:
        tar.add(staging, arcname="trajectories")

    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Wrote {args.out} ({size_mb:.2f} MB). Upload to public HF repo if >10 MB (never commit >10 MB).")


if __name__ == "__main__":
    main()
