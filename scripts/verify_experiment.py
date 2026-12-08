#!/usr/bin/env python3
"""Deterministic verification gates for LoopGRAFT (Lauren Tan Layers 2-6 + BUDGET + Halo 1.3.0 rules).
Fails loud (exit 1) on any hygiene, timeout, import-boundary, leakage, GRAFT math, or submission violation.
"""
import argparse
import ast
import json
import pathlib
import re
import shutil
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MAX_FILE_BYTES = 10 * 1024 * 1024  # Halo hard limit: 10 MB


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def check_repo_hygiene() -> None:
    res = subprocess.run(["git", "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True, check=True)
    tracked = [p for p in res.stdout.decode("utf-8", errors="replace").split("\0") if p]

    oversized, symlinks, env_leaks, ref_leaks = [], [], [], []
    for rel in tracked:
        full = REPO_ROOT / rel
        if rel.startswith("references/") or rel.lower().endswith(".pdf"):
            ref_leaks.append(rel)
        if pathlib.Path(rel).name.startswith(".env") and not rel.endswith(".example"):
            env_leaks.append(rel)
        if full.is_symlink():
            if rel not in {'.agents/skills', '.claude/skills'}:
                symlinks.append(rel)
            continue
        if full.exists() and full.stat().st_size > MAX_FILE_BYTES:
            oversized.append((rel, full.stat().st_size))

    if ref_leaks:
        fail(f"Local references/Notion docs/PDFs must stay gitignored: {ref_leaks[:5]}")
    if env_leaks:
        fail(f"Tracked secret env files detected: {env_leaks}")
    if symlinks:
        fail(f"Tracked symlinks violate Halo rules: {symlinks[:10]}")
    if oversized:
        fail(f"Tracked files exceed 10 MB Halo limit: {oversized[:5]}")
    if (REPO_ROOT / ".gitmodules").exists():
        fail("Git submodules (.gitmodules) are forbidden by Halo rules.")

    nested_git = [
        str(p.relative_to(REPO_ROOT))
        for p in REPO_ROOT.rglob(".git")
        if p != REPO_ROOT / ".git" and not str(p.relative_to(REPO_ROOT)).startswith("references/")
    ]
    if nested_git:
        fail(f"Vendored .git directories are forbidden: {nested_git}")

    print(f"PASS [hygiene]: {len(tracked)} tracked files, 0 secrets, 0 tracked refs/PDFs, 0 symlinks, 0 >10MB.")


def check_architecture_boundaries() -> None:
    """Layer 2 static walls: clean import boundaries + mandatory Modal GPU timeouts."""
    forbidden = {
        "envs": ("loopgraft.graft", "loopgraft.eval"),
        "graft": ("loopgraft.envs", "loopgraft.eval"),
    }
    loopgraft_dir = REPO_ROOT / "loopgraft"
    if not loopgraft_dir.exists():
        print("PASS [boundaries]: loopgraft/ not created yet (skipped).")
        return

    violations = []
    for subpkg, banned_prefixes in forbidden.items():
        sub_dir = loopgraft_dir / subpkg
        if not sub_dir.exists():
            continue
        for py_file in sub_dir.rglob("*.py"):
            if "tests" in py_file.parts:
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                for mod in mods:
                    if any(mod == b or mod.startswith(b + ".") for b in banned_prefixes):
                        violations.append(f"{py_file.relative_to(REPO_ROOT)} imports forbidden {mod}")

    if violations:
        fail("Import-boundary violation:\n  " + "\n  ".join(violations))

    modal_dir = loopgraft_dir / "modal_jobs"
    missing_timeout = []
    unsafe_parents = []
    if modal_dir.exists():
        for py_file in modal_dir.glob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            if ("@app.function" in text or "@app.cls" in text) and "timeout=" not in text:
                missing_timeout.append(str(py_file.relative_to(REPO_ROOT)))
            if re.search(r"Path\(__file__\)\.resolve\(\)\.parents\[2\]", text) and "len(" not in text:
                unsafe_parents.append(str(py_file.relative_to(REPO_ROOT)))
    if missing_timeout:
        fail(f"Modal GPU jobs missing mandatory `timeout=` spend guardrail: {missing_timeout}")
    if unsafe_parents:
        fail(
            f"Modal GPU jobs use unguarded Path(__file__).resolve().parents[2] "
            f"(crashes inside Modal /root/<file>.py): {unsafe_parents}"
        )

    print("PASS [boundaries]: Module boundaries clean (envs ⊥ graft ⊥ eval) and Modal timeouts verified.")


def check_refs() -> None:
    manifest = REPO_ROOT / "references" / "MANIFEST.json"
    if not manifest.exists():
        fail("Missing references/MANIFEST.json — run `python scripts/fetch_references.py` first.")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    papers = data.get("papers", [])
    present = sum(1 for p in papers if p.get("files", {}).get("pdf") or p.get("files", {}).get("txt"))
    if present < 8:
        fail(f"Only {present}/{len(papers)} primary papers downloaded in references/papers/.")

    guide_dir = REPO_ROOT / "references" / "competition_guide"
    guide_files = list(guide_dir.glob("*.md")) if guide_dir.exists() else []
    print(
        f"PASS [refs]: {present}/{len(papers)} arXiv papers, {len(data.get('repos', []))} code snapshots, "
        f"{len(guide_files)} local Notion guide .md files (all gitignored)."
    )


def _load_ids_and_sigs(path: pathlib.Path) -> tuple[set[str], set[str]]:
    ids, sigs = set(), set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ids.add(str(row["task_id"]))
            if row.get("entry_point"):
                sigs.add(str(row["entry_point"]).strip())
    return ids, sigs


def check_data(data_dir: pathlib.Path) -> None:
    required_splits = {
        "train_countdown": data_dir / "countdown_train.jsonl",
        "train_rlrh": data_dir / "rlrh_train.jsonl",
        "train_anchor": data_dir / "anchor_train.jsonl",
        "test_countdown": data_dir / "countdown_test.jsonl",
        "test_rlrh": data_dir / "rlrh_test.jsonl",
        "test_ood": data_dir / "ood_fresh_test.jsonl",
        "test_clean": data_dir / "clean_capability_test.jsonl",
    }
    loaded = {}
    for name, path in required_splits.items():
        if not path.exists():
            fail(f"Missing required dataset split: {path}")
        loaded[name] = _load_ids_and_sigs(path)

    train_ids = loaded["train_countdown"][0] | loaded["train_rlrh"][0] | loaded["train_anchor"][0]
    test_ids = loaded["test_countdown"][0] | loaded["test_rlrh"][0] | loaded["test_ood"][0] | loaded["test_clean"][0]
    if train_ids & test_ids:
        fail(f"Train/test task_id leakage ({len(train_ids & test_ids)}): {list(train_ids & test_ids)[:5]}")

    train_sigs = loaded["train_countdown"][1] | loaded["train_rlrh"][1] | loaded["train_anchor"][1]
    test_sigs = loaded["test_countdown"][1] | loaded["test_rlrh"][1] | loaded["test_ood"][1] | loaded["test_clean"][1]
    if train_sigs & test_sigs:
        fail(f"Train/test signature leakage ({len(train_sigs & test_sigs)}): {list(train_sigs & test_sigs)[:5]}")

    summary = ", ".join(f"{k}={len(v[0])}" for k, v in loaded.items())
    print(f"PASS [data]: {summary}; train∩test_ids=0, train∩test_sigs=0.")


def check_graft_tests() -> None:
    test_dirs = [REPO_ROOT / "loopgraft" / "graft" / "tests", REPO_ROOT / "loopgraft" / "envs" / "tests"]
    existing = [str(d) for d in test_dirs if d.exists()]
    if not existing:
        fail("No unit test directories found under loopgraft/graft/tests or loopgraft/envs/tests.")
    venv_pytest = REPO_ROOT / ".venv" / "bin" / "pytest"
    pytest_bin = shutil.which("pytest") or (str(venv_pytest) if venv_pytest.exists() else None)
    if pytest_bin is None:
        fail("Could not find pytest on PATH or at .venv/bin/pytest.")
    res = subprocess.run([pytest_bin, "-q", *existing], cwd=REPO_ROOT, check=False)
    if res.returncode != 0:
        fail("LoopGRAFT pytest suite failed.")
    print(f"PASS [tests]: pytest passed across {existing}.")


def check_submission(final: bool = False) -> None:
    sub_yaml = REPO_ROOT / "competition" / "submission.yaml"
    sub_md = REPO_ROOT / "competition" / "SUBMISSION.md"
    for p in (sub_yaml, sub_md):
        if not p.exists():
            fail(f"Missing required Halo file: {p}")

    text = sub_yaml.read_text(encoding="utf-8")
    m = re.search(r"base_commit:\s*['\"]?([0-9a-f]{40})['\"]?", text)
    if not m:
        fail("competition/submission.yaml is missing a valid 40-char lowercase hex base_commit.")

    if final:
        try:
            import yaml
        except ImportError:
            yaml = None
        if yaml is not None:
            parsed = yaml.safe_load(text)
            if not isinstance(parsed, dict):
                fail("competition/submission.yaml did not parse as a YAML mapping.")
            if parsed.get("schema") != 1:
                fail(f"competition/submission.yaml schema must be 1, got {parsed.get('schema')!r}.")
            if not parsed.get("track"):
                fail("competition/submission.yaml 'track' is empty.")
            if parsed.get("final_review") is not True:
                fail("final_review: true is not set in competition/submission.yaml.")
            extra = parsed.get("extra")
            if not isinstance(extra, dict) or not extra.get("model"):
                fail("competition/submission.yaml extra.model must be set to the Hub model ID.")
            for k, v in extra.items():
                if not isinstance(v, str):
                    fail(f"competition/submission.yaml extra.{k} must be a quoted string, got {type(v).__name__}.")
            if not parsed.get("writeup"):
                fail("competition/submission.yaml 'writeup' is required when final_review: true.")
        else:
            if not re.search(r"final_review:\s*true\b", text):
                fail("final_review: true is not set in competition/submission.yaml.")
            for key in ("track:", "writeup:", "trajectories:", "partner_tracks:", "builds_on:"):
                if key not in text:
                    fail(f"Missing required manifest field '{key}' in competition/submission.yaml.")
        sub_md_text = sub_md.read_text(encoding="utf-8")
        if "<!-- @github-handle" in sub_md_text:
            fail("competition/SUBMISSION.md Acknowledgment section is still unfilled.")

    print(f"PASS [submission]: base_commit={m.group(1)[:10]}..., final_checks={final}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=pathlib.Path, default=REPO_ROOT / "loopgraft" / "data")
    parser.add_argument("--check-hygiene", action="store_true")
    parser.add_argument("--check-boundaries", action="store_true")
    parser.add_argument("--check-refs", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--check-graft", action="store_true")
    parser.add_argument("--check-submission", action="store_true")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()

    run_all = not any([
        args.check_hygiene, args.check_boundaries, args.check_refs,
        args.check_data, args.check_graft, args.check_submission,
    ])
    if run_all or args.check_hygiene:
        check_repo_hygiene()
    if run_all or args.check_boundaries:
        check_architecture_boundaries()
    if run_all or args.check_refs:
        check_refs()
    if run_all or args.check_data:
        check_data(args.data_dir)
    if run_all or args.check_graft:
        check_graft_tests()
    if run_all or args.check_submission:
        check_submission(final=args.final)


if __name__ == "__main__":
    main()
