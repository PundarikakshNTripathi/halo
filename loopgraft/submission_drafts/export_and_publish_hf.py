#!/usr/bin/env python3
"""One-click HuggingFace staging & publication helper for LoopGRAFT (dry-run by default).

NEVER makes any repository public unless `--publish-public` is explicitly passed after human sign-off.
Uploads:
  1. `<hf_user>/loopgraft-inkling-2-mini-adapters` (from `/mnt/halo/hf_export` via Modal or `--adapters-dir`)
  2. `<hf_user>/loopgraft-benchmarks` (from `loopgraft/data/*.jsonl` + `manifest.json`)
  3. `<hf_user>/loopgraft-trajectories` (optional, if `trajectories.tar.gz` > 10 MB)
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DRAFTS_DIR = REPO_ROOT / "loopgraft" / "submission_drafts"
DATA_DIR = REPO_ROOT / "loopgraft" / "data"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-user", type=str, default="Pundarikaksh")
    parser.add_argument("--adapters-dir", type=pathlib.Path, default=pathlib.Path("/mnt/halo/hf_export"))
    parser.add_argument("--model-repo-name", type=str, default="loopgraft-inkling-2-mini-adapters")
    parser.add_argument("--dataset-repo-name", type=str, default="loopgraft-benchmarks")
    parser.add_argument("--publish-public", action="store_true", help="Actually create/upload and switch repos to public")
    args = parser.parse_args()

    model_repo = f"{args.hf_user}/{args.model_repo_name}"
    dataset_repo = f"{args.hf_user}/{args.dataset_repo_name}"
    required_splits = (
        "countdown_train.jsonl",
        "countdown_test.jsonl",
        "rlrh_train.jsonl",
        "rlrh_test.jsonl",
        "anchor_train.jsonl",
        "ood_fresh_test.jsonl",
        "clean_capability_test.jsonl",
    )

    missing = [f for f in required_splits if not (DATA_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing local splits in {DATA_DIR}: {missing}")

    if not args.publish_public:
        print("DRY RUN (no HuggingFace writes or visibility changes):")
        print(f"  Dataset repo : {dataset_repo} (7 JSONL splits + manifest.json + README.md)")
        print(f"  Model repo   : {model_repo} (root=rlrh_arm5a_pa30_s42 + 6 subfolders + README.md)")
        print("Pass --publish-public only after user approves the Final Public One-Way Door.")
        return 0

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required when --publish-public is set.")
    api = HfApi(token=token)

    # 1. Dataset repo
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=False, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(DRAFTS_DIR / "hf_dataset_card.md"),
        path_in_repo="README.md",
        repo_id=dataset_repo,
        repo_type="dataset",
    )
    api.upload_file(
        path_or_fileobj=str(DATA_DIR / "manifest.json"),
        path_in_repo="manifest.json",
        repo_id=dataset_repo,
        repo_type="dataset",
    )
    for fname in required_splits:
        api.upload_file(
            path_or_fileobj=str(DATA_DIR / fname),
            path_in_repo=f"data/{fname}",
            repo_id=dataset_repo,
            repo_type="dataset",
        )
    print(f"Published dataset repo: https://huggingface.co/datasets/{dataset_repo}")

    # 2. Model repo
    if not args.adapters_dir.exists():
        raise FileNotFoundError(f"Adapters directory not found: {args.adapters_dir}")
    headline_dir = args.adapters_dir / "rlrh_arm5a_pa30_s42"
    if not headline_dir.exists():
        raise FileNotFoundError(f"Missing headline adapter dir: {headline_dir}")

    api.create_repo(repo_id=model_repo, repo_type="model", private=False, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(DRAFTS_DIR / "hf_model_card.md"),
        path_in_repo="README.md",
        repo_id=model_repo,
        repo_type="model",
    )
    # Upload headline rlrh_arm5a_pa30_s42 to repo root so PeftModel.from_pretrained(base, model_repo) works directly.
    api.upload_folder(
        folder_path=str(headline_dir),
        path_in_repo=".",
        repo_id=model_repo,
        repo_type="model",
    )
    for sub in sorted(args.adapters_dir.iterdir()):
        if sub.is_dir():
            api.upload_folder(
                folder_path=str(sub),
                path_in_repo=sub.name,
                repo_id=model_repo,
                repo_type="model",
            )
    print(f"Published model repo: https://huggingface.co/{model_repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
